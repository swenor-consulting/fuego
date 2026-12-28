use fuego_bundle::{MemoryBudget, Reservation};
use fuego_h3::{
    bundle::Recipe,
    cuda::{Denoiser, FrontData, FrontRows, StepSpec},
    ends::StepBundle,
    fixture::{Fixture, FIXTURE_HEADER_BUDGET, MAX_ROWS},
    latent_rows,
    layout::{bf16, Conditioning, Reference, Source, TextKind, Video},
    sampler::{sample_observed, SampleTap, Schedule, Streams},
};
use std::{
    collections::BTreeMap,
    env,
    ffi::OsString,
    fs::{self, OpenOptions},
    io::{BufWriter, Cursor, Write},
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::Path,
    process::{self, ExitCode},
};

#[path = "film/diagnostic.rs"]
mod diagnostic;

type Input = Fixture<Cursor<Vec<u8>>>;
const TEXT_DIM: usize = 5120;
const MAX_INPUT_BYTES: u64 = (MAX_ROWS as u64) * (TEXT_DIM as u64) * 4 + FIXTURE_HEADER_BUDGET;

fn argument(arg: &OsString) -> Result<&str, String> {
    arg.to_str()
        .ok_or_else(|| "invalid argument encoding".into())
}

fn f32_values(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
}

fn read_f32(input: &Input, name: &str, dims: &[usize]) -> Result<Vec<f32>, String> {
    Ok(f32_values(input.tensor(name, "F32", dims)?).collect())
}

fn video_shape(dims: &[usize]) -> Result<Video, String> {
    match dims {
        &[1, 24, frames, height, width]
            if frames != 0 && height >= 2 && width >= 2 && height % 2 == 0 && width % 2 == 0 =>
        {
            Ok(Video {
                frames,
                height,
                width,
            })
        }
        _ => Err("expected [1,24,T,H,W] with nonempty, even spatial latents".into()),
    }
}

fn audio_frames(dims: &[usize]) -> Result<usize, String> {
    match dims {
        &[1, 32, 2, frames] if frames != 0 => Ok(frames),
        _ => Err("expected [1,32,2,Ta] with nonempty time".into()),
    }
}

#[derive(Default)]
struct ReferenceInput<'a> {
    video: Option<&'a str>,
    audio: Option<&'a str>,
}

fn references(input: &Input) -> Result<Vec<ReferenceInput<'_>>, String> {
    let mut groups = BTreeMap::<usize, ReferenceInput>::new();
    for name in input.names() {
        let (index, video) = if let Some(i) = name.strip_prefix("optional_cond_video_") {
            (i, true)
        } else if let Some(i) = name.strip_prefix("optional_cond_audio_") {
            (i, false)
        } else if matches!(
            name,
            "video_noise" | "audio_noise" | "text_embedding" | "sigmas"
        ) {
            continue;
        } else {
            return Err("unexpected H3 film tensor".into());
        };
        let i = index
            .parse::<usize>()
            .ok()
            .filter(|i| i.to_string() == index)
            .ok_or("invalid H3 film reference index")?;
        let pair = groups.entry(i).or_default();
        if video {
            pair.video = Some(name);
        } else {
            pair.audio = Some(name);
        }
    }
    groups
        .into_iter()
        .enumerate()
        .map(|(expected, (index, group))| {
            (expected == index)
                .then_some(group)
                .ok_or_else(|| "H3 film reference indices must be contiguous from zero".into())
        })
        .collect()
}

fn text_kinds(arg: &str, tokens: usize) -> Result<Vec<TextKind>, String> {
    if !(1..=MAX_ROWS).contains(&tokens) {
        return Err("invalid film text length".into());
    }
    if arg == "text" {
        return Ok(vec![TextKind::Text; tokens]);
    }
    if arg.len() != tokens {
        return Err("expected one T or V for each text token".into());
    }
    arg.bytes()
        .map(|tag| match tag {
            b'T' => Ok(TextKind::Text),
            b'V' => Ok(TextKind::Visual),
            _ => Err("expected one T or V for each text token".into()),
        })
        .collect()
}

fn keyframes(arg: &str, latent_frames: usize) -> Result<Vec<usize>, String> {
    if arg == "-" {
        return Ok(Vec::new());
    }
    // The target timeline spans 1,4,4,4,4 pixel frames per five latent frames.
    let pixel_frames = latent_frames.saturating_mul(4) - 3 * latent_frames.div_ceil(5);
    arg.split(',')
        .map(|index| {
            index
                .parse::<usize>()
                .ok()
                .filter(|&i| i < pixel_frames)
                .ok_or_else(|| "FL2VA keyframe index is outside the target video timeline".into())
        })
        .collect()
}

fn pack_reference(
    input: &Input,
    reference: ReferenceInput<'_>,
    index: usize,
    keyframe: bool,
    packed: &mut Vec<(Source, Vec<f32>)>,
) -> Result<Reference, String> {
    let audio = if let Some(name) = reference.audio {
        if keyframe {
            return Err("FL2VA keyframes do not accept audio conditioning".into());
        }
        let dims = input.shape(name)?;
        let frames = audio_frames(dims)?;
        let latent = read_f32(input, name, dims)?;
        let mut rows = vec![0.0; latent.len()];
        latent_rows::audio(frames, &latent, &mut rows)?;
        packed.push((Source::ReferenceAudio(index), rows));
        Some(frames)
    } else {
        None
    };
    if let Some(name) = reference.video {
        let dims = input.shape(name)?;
        let video = video_shape(dims)?;
        let latent = read_f32(input, name, dims)?;
        let mut rows = vec![0.0; latent.len()];
        latent_rows::video(video, &latent, &mut rows)?;
        packed.push((
            if keyframe {
                Source::Keyframe(index)
            } else {
                Source::ReferenceVideo(index)
            },
            rows,
        ));
        Ok(if video.frames == 1 && audio.is_none() {
            Reference::Image {
                height: video.height,
                width: video.width,
            }
        } else {
            Reference::Clip {
                video,
                audio_frames: audio.unwrap_or(0),
            }
        })
    } else {
        Ok(Reference::Audio {
            frames: audio.ok_or("missing reference stream")?,
        })
    }
}

fn write_output(
    path: &Path,
    shape: &Streams<&[usize]>,
    state: Streams<&[f32]>,
    tap: SampleTap,
) -> Result<(), String> {
    let mut temporary = path.as_os_str().to_os_string();
    temporary.push(format!(".fuego-part-{}", process::id()));
    let temporary = Path::new(&temporary);
    let err = |e: std::io::Error| format!("private H3 film output: {}", e.kind());
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(temporary)
        .map_err(err)?;
    let publish = || -> Result<(), String> {
        let nv = state.video.len() * 4;
        let na = state.audio.len() * 4;
        let (video, audio) = match tap {
            SampleTap::Velocity => ("video_velocity", "audio_velocity"),
            SampleTap::Latent => ("video_latent", "audio_latent"),
        };
        let mut header = serde_json::to_vec(&serde_json::json!({
            (video): { "dtype": "F32", "shape": shape.video, "data_offsets": [0, nv] },
            (audio): { "dtype": "F32", "shape": shape.audio, "data_offsets": [nv, nv + na] },
        }))
        .map_err(|_| "cannot encode H3 film output header")?;
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut writer = BufWriter::new(file);
        writer
            .write_all(&(header.len() as u64).to_le_bytes())
            .map_err(err)?;
        writer.write_all(&header).map_err(err)?;
        for value in state.video.iter().chain(state.audio) {
            writer.write_all(&value.to_le_bytes()).map_err(err)?;
        }
        writer.flush().map_err(err)?;
        writer.get_ref().sync_all().map_err(err)?;
        fs::hard_link(temporary, path).map_err(err)
    };
    let result = publish();
    let cleanup = fs::remove_file(temporary).map_err(err);
    result.and(cleanup)
}

fn run(args: &[OsString]) -> Result<(), String> {
    let [root, root_sha, input, input_sha, output, budget_mib, tags, anchors, options @ ..] = args
    else {
        return Err(diagnostic::USAGE.into());
    };
    let (trace, replay) = match options {
        [] => (None, None),
        [flag, dir] if flag == "--trace" => (Some(Path::new(dir)), None),
        [flag, file, sha] if flag == "--replay-model-input" => {
            (None, Some((Path::new(file), argument(sha)?)))
        }
        _ => return Err(diagnostic::USAGE.into()),
    };
    let budget = argument(budget_mib)?
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(1 << 20))
        .ok_or("invalid H3 film memory budget")?;
    let budget = MemoryBudget::system(budget)?;
    let input_path = Path::new(input);
    let bytes = input_path
        .metadata()
        .map_err(|e| format!("private H3 film input: {}", e.kind()))?
        .len();
    if bytes > MAX_INPUT_BYTES {
        return Err("private H3 film input exceeds byte limit".into());
    }
    // One digest-pinned snapshot, packed rows, original latents and sampler buffers.
    let host = 5 * bytes + FIXTURE_HEADER_BUDGET;
    budget.admit(Reservation {
        load_peak_bytes: host,
        peak_bytes: host,
    })?;
    let input = Input::open_snapshot(input_path, argument(input_sha)?, bytes)
        .map_err(|_| "invalid private H3 film input or SHA256 mismatch")?;
    let bundle = StepBundle::open(Path::new(root), argument(root_sha)?)?;
    let recipe = bundle.recipe();
    let video = video_shape(input.shape("video_noise")?)?;
    let audio_frames = audio_frames(input.shape("audio_noise")?)?;
    let dims_v = [1, 24, video.frames, video.height, video.width];
    let dims_a = [1, 32, 2, audio_frames];
    let dims_t = input.shape("text_embedding")?;
    let dims_s = input.shape("sigmas")?;
    let [1, tokens, TEXT_DIM] = dims_t else {
        return Err("expected text_embedding [1,L,5120]".into());
    };
    let kinds = text_kinds(argument(tags)?, *tokens)?;
    if !matches!(dims_s, [5] | [9]) {
        return Err("expected 4- or 8-pass H3 video sigmas".into());
    }
    let schedule = Schedule::from_video_sigmas(&read_f32(&input, "sigmas", dims_s)?)?;
    let anchors = keyframes(argument(anchors)?, video.frames)?;
    let references = references(&input)?;
    if recipe == Recipe::Fl2va && anchors.len() != references.len() {
        return Err("supply one FL2VA pixel frame index per keyframe".into());
    }
    if recipe == Recipe::Singularity && !anchors.is_empty() {
        return Err("Singularity references do not take pixel frame indices".into());
    }
    let mut packed = Vec::new();
    let mut layouts = Vec::with_capacity(references.len());
    for (i, r) in references.into_iter().enumerate() {
        let layout = pack_reference(&input, r, i, recipe == Recipe::Fl2va, &mut packed)?;
        if recipe == Recipe::Fl2va
            && !matches!(layout, Reference::Image {height, width} if height == video.height && width == video.width)
        {
            return Err("FL2VA keyframes must have one frame and target spatial dimensions".into());
        }
        layouts.push(layout);
    }
    let conditioning = if recipe == Recipe::Fl2va {
        Conditioning::Keyframes(&anchors)
    } else {
        Conditioning::References(&layouts)
    };
    let reference_rows: Vec<_> = packed
        .iter()
        .map(|(source, data)| FrontRows {
            source: *source,
            data: match source {
                Source::ReferenceAudio(_) => FrontData::Audio(data),
                _ => FrontData::Video(data),
            },
        })
        .collect();
    let text = f32_values(input.tensor("text_embedding", "F32", dims_t)?)
        .map(bf16)
        .collect::<Vec<_>>();
    if text.iter().any(|bits| bits & 0x7f80 == 0x7f80)
        || packed
            .iter()
            .any(|(_, rows)| rows.iter().any(|x| !x.is_finite()))
    {
        return Err("nonfinite H3 film conditioning".into());
    }
    let shape = Streams {
        video: &dims_v[..],
        audio: &dims_a[..],
    };
    let output = Path::new(output);
    let diagnostic_bytes = if let Some((path, _)) = replay {
        let model_bytes = input.tensor("video_noise", "F32", &dims_v)?.len()
            + input.tensor("audio_noise", "F32", &dims_a)?.len();
        diagnostic::replay_budget(path, model_bytes, &schedule)?
    } else {
        0
    };
    let host = host + diagnostic_bytes;
    budget.admit(Reservation {
        load_peak_bytes: host,
        peak_bytes: host,
    })?;
    let replay = replay
        .map(|(path, sha)| diagnostic::Replay::open(path, sha, diagnostic_bytes, &shape, &schedule))
        .transpose()?;
    let state = if let Some(replay) = &replay {
        let start = replay.model_input(1, &shape)?;
        if start.video != input.tensor("video_noise", "F32", &dims_v)?
            || start.audio != input.tensor("audio_noise", "F32", &dims_a)?
        {
            return Err("H3 replay pass 1 does not match the pinned film noise".into());
        }
        None
    } else {
        Some(Streams {
            video: read_f32(&input, "video_noise", &dims_v)?,
            audio: read_f32(&input, "audio_noise", &dims_a)?,
        })
    };
    drop(input);
    if let Some(dir) = trace.or(replay.as_ref().map(|_| output)) {
        fs::DirBuilder::new()
            .mode(0o700)
            .create(dir)
            .map_err(|e| format!("private H3 diagnostic directory: {}", e.kind()))?;
    }
    let mut denoiser = Denoiser::load(
        StepSpec {
            video,
            audio_frames,
            text_kinds: kinds,
            text: FrontData::Text(&text),
            conditioning,
            reference_rows: &reference_rows,
        },
        bundle,
        budget,
        host,
    )?;
    if trace.is_some() || replay.is_some() {
        let (layout, _) = denoiser.geometry();
        println!("film_diag video={dims_v:?} audio={dims_a:?} rows={} segments={:?} keyframes={anchors:?}",
            layout.positions().len(), layout.segments());
    }
    if let Some(replay) = replay {
        return replay.run(&mut denoiser, &shape, output);
    }
    let state = sample_observed(
        &mut denoiser,
        &(),
        &schedule,
        state.unwrap(),
        |pass, noise, tap, streams| {
            if let Some(dir) = trace {
                diagnostic::write_pass(dir, &shape, pass, noise, tap, streams)?;
            }
            Ok(())
        },
    )?;
    write_output(
        output,
        &shape,
        Streams {
            video: &state.video,
            audio: &state.audio,
        },
        SampleTap::Latent,
    )
}

fn main() -> ExitCode {
    match run(&env::args_os().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        os::unix::fs::PermissionsExt,
        time::{SystemTime, UNIX_EPOCH},
    };

    #[test]
    fn fl2va_keyframe_indices_stop_at_the_target_timeline_end() {
        assert_eq!(keyframes("0,55", 17).unwrap(), [0, 55]);
        assert!(keyframes("56", 17).is_err());
        assert_eq!(keyframes("0,21", 7).unwrap(), [0, 21]);
        assert!(keyframes("22", 7).is_err());
    }

    #[test]
    fn decoder_exchange_has_private_distinct_tensors_and_never_replaces_output() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory =
            env::temp_dir().join(format!("fuego-h3-exchange-{}-{nonce}", process::id()));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("film.safetensors");
        let shape = Streams {
            video: &[1, 24, 1, 2, 2][..],
            audio: &[1, 32, 2, 1][..],
        };
        let video = [0.75; 96];
        let audio = [-0.5; 64];
        write_output(
            &path,
            &shape,
            Streams {
                video: &video,
                audio: &audio,
            },
            SampleTap::Latent,
        )
        .unwrap();
        let mode = fs::metadata(&path).unwrap().permissions().mode();
        let first = fs::read(&path).unwrap();
        assert!(write_output(
            &path,
            &shape,
            Streams {
                video: &[0.0; 96],
                audio: &[0.0; 64]
            },
            SampleTap::Latent
        )
        .is_err());
        let last = fs::read(&path).unwrap();
        fs::remove_dir_all(&directory).unwrap();
        assert_eq!(mode & 0o777, 0o600);
        assert_eq!(last, first);
        let len = u64::from_le_bytes(first[..8].try_into().unwrap()) as usize;
        let header: serde_json::Value = serde_json::from_slice(&first[8..8 + len]).unwrap();
        assert_eq!(
            header["video_latent"],
            serde_json::json!({"dtype":"F32","shape":[1,24,1,2,2],"data_offsets":[0,384]})
        );
        assert_eq!(
            header["audio_latent"],
            serde_json::json!({"dtype":"F32","shape":[1,32,2,1],"data_offsets":[384,640]})
        );
        let ordered = f32_values(&first[8 + len..]);
        assert!(ordered.eq(std::iter::repeat_n(0.75, 96).chain(std::iter::repeat_n(-0.5, 64))));
    }
}
