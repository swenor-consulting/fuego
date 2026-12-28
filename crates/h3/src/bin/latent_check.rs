use fuego_bundle::{Dtype, MemoryBudget, Reservation};
use fuego_h3::{
    bundle::Recipe,
    case::LatentCase,
    cuda::{bf16_values, Capture, CaptureView, Denoiser, FrontData, FrontRows, StepSpec},
    ends::StepBundle,
    fixture::{rope_pairs, Fixture, FIXTURE_HEADER_BUDGET},
    latent_rows::{self, AUDIO_ROW, VIDEO_ROW},
    layout::{Conditioning, Reference, Source, TextKind, Times, Video},
    metrics::{difference, Difference},
    sampler::{NoiseLevels, Passes, Schedule, Streams},
};
use std::{env, ffi::OsString, path::Path, process::ExitCode};

#[path = "latent_check/audio_diag.rs"]
mod audio_diag;

const WIDTH: usize = 5376;

struct Geometry {
    text: usize,
    frames: usize,
    audio: usize,
    rows: usize,
    video_limit: VelocityLimit,
    audio_limit: VelocityLimit,
}

struct VelocityLimit(f64);

impl VelocityLimit {
    fn accepts(&self, relative_l2: f64) -> bool {
        relative_l2 <= self.0
    }
}

impl Geometry {
    fn real(recipe: Recipe, sigma: f32) -> Result<Self, String> {
        let (passes, late) = match recipe {
            Recipe::Fl2va => (Passes::Eight, 7),
            Recipe::Singularity => (Passes::Four, 3),
        };
        let schedule = Schedule::new(passes);
        let levels = schedule.levels();
        let early = if sigma == levels[1].video {
            true
        } else if sigma == levels[late].video {
            false
        } else {
            return Err(
                "H3 capture video sigma is not an exact pinned early or late level for this recipe"
                    .into(),
            );
        };
        let (text, frames, audio, rows, video_limit, audio_limit) = match (recipe, early) {
            (Recipe::Fl2va, true) => (335, 17, 93, 2649, 0.052, 0.035),
            (Recipe::Fl2va, false) => (335, 17, 93, 2649, 0.031, 0.034),
            (Recipe::Singularity, true) => (844, 12, 65, 2654, 0.145, 0.069),
            (Recipe::Singularity, false) => (844, 12, 65, 2654, 0.067, 0.045),
        };
        Ok(Self {
            text,
            frames,
            audio,
            rows,
            video_limit: VelocityLimit(video_limit),
            audio_limit: VelocityLimit(audio_limit),
        })
    }
}

fn text(value: &OsString) -> Result<&str, String> {
    value
        .to_str()
        .ok_or_else(|| "invalid argument encoding".into())
}

fn values(raw: &[u8], dtype: Dtype) -> Vec<f32> {
    match dtype {
        Dtype::F32 => raw
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
            .collect(),
        Dtype::BF16 => bf16_values(raw).collect(),
        _ => unreachable!(),
    }
}

fn tensor(
    fixture: &mut Fixture,
    name: &str,
    dtype: Dtype,
    shape: &[usize],
) -> Result<Vec<f32>, String> {
    Ok(values(
        &fixture.read(
            name,
            if dtype == Dtype::F32 { "F32" } else { "BF16" },
            shape,
        )?,
        dtype,
    ))
}

fn report(name: &str, against_original: Difference, against_fp32: Difference) {
    println!(
        "{name} relative_l2 original={:.8} fp32={:.8} fp32_max_abs={:.8}",
        against_original.relative_l2, against_fp32.relative_l2, against_fp32.max_absolute
    );
}

fn open_captures(
    case: &LatentCase,
    original: &Path,
    fp32: &Path,
) -> Result<(Fixture, Fixture), String> {
    Ok((
        Fixture::open(original, &case.bf16_sha256, "H3 original BF16 capture")?,
        Fixture::open(fp32, &case.fp32_sha256, "H3 FP32 capture")?,
    ))
}

fn run(args: &[OsString]) -> Result<(), String> {
    let (args, diagnose_audio) = match args.split_last() {
        Some((arg, rest)) if arg == "--audio-diag" => (rest, true),
        _ => (args, false),
    };
    let [root, case_file, case_sha, original_file, fp32_file, mib] = args else {
        return Err(
            "usage: h3-latent-check STEP_ROOT CASE_JSON CASE_SHA256 ORIGINAL_BF16 FP32 BUDGET_MIB [--audio-diag]"
                .into(),
        );
    };
    let case = LatentCase::open(Path::new(case_file), text(case_sha)?)?;
    let geo = Geometry::real(case.recipe, case.video_sigma)?;
    let times = Times::from_noise(NoiseLevels {
        video: case.video_sigma,
        audio: case.audio_sigma,
    })?;
    let mib = text(mib)?
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(1 << 20))
        .ok_or("invalid capture memory budget")?;
    let budget = MemoryBudget::system(mib)?;
    let bundle = StepBundle::open(Path::new(root), &case.step_sha256)?;
    let recipe = bundle.recipe();
    if recipe != case.recipe {
        return Err("H3 latent case recipe does not match the step bundle".into());
    }
    // Two parsed headers, reference witnesses, typed arrays and readback.
    let diag_bytes = if diagnose_audio {
        (2 * geo.audio * WIDTH * 32) as u64
    } else {
        0
    };
    let host = 2 * FIXTURE_HEADER_BUDGET + geo.rows as u64 * WIDTH as u64 * 24 + diag_bytes;
    budget.admit(Reservation {
        load_peak_bytes: host,
        peak_bytes: host,
    })?;
    let (mut original, mut fp32) =
        open_captures(&case, Path::new(original_file), Path::new(fp32_file))?;
    println!(
        "{recipe:?} video_sigma={} audio_sigma={} velocity_relative_l2_limit video={:.4} audio={:.4}",
        case.video_sigma, case.audio_sigma, geo.video_limit.0, geo.audio_limit.0,
    );
    let video_shape = Video {
        frames: geo.frames,
        height: 28,
        width: 16,
    };
    let video = tensor(
        &mut original,
        "input.video_latent",
        Dtype::BF16,
        &[1, 24, geo.frames, 28, 16],
    )?;
    let audio = tensor(
        &mut original,
        "input.audio_latent",
        Dtype::BF16,
        &[1, 32, 2, geo.audio],
    )?;
    let text_input = original.read("input.text_raw", "BF16", &[1, geo.text, 5120])?;
    let text_input: Vec<_> = text_input
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect();
    let tags = original.read("input.text_token_tags", "I64", &[geo.text])?;
    let kinds = tags
        .chunks_exact(8)
        .map(|x| match i64::from_le_bytes(x.try_into().unwrap()) {
            0 => Ok(TextKind::Visual),
            1 => Ok(TextKind::Text),
            _ => Err("invalid capture text kind"),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let images = [Reference::Image {
        height: 28,
        width: 16,
    }; 3];
    let (conditioning, prefix, nrefs) = match recipe {
        Recipe::Fl2va => (
            Conditioning::Keyframes(&[0, 55]),
            "input.prepared_cond_video_",
            2,
        ),
        Recipe::Singularity => (
            Conditioning::References(&images),
            "input.prepared_ref_img_",
            3,
        ),
    };
    let mut prepared = Vec::with_capacity(nrefs);
    let ref_shape = Video {
        frames: 1,
        ..video_shape
    };
    for i in 0..nrefs {
        let input = tensor(
            &mut original,
            &format!("{prefix}{i}"),
            Dtype::F32,
            &[1, 24, 1, 28, 16],
        )?;
        let mut packed = vec![0.0; input.len()];
        latent_rows::video(ref_shape, &input, &mut packed)?;
        prepared.push(packed);
    }
    let refs: Vec<_> = prepared
        .iter()
        .enumerate()
        .map(|(i, data)| FrontRows {
            source: if recipe == Recipe::Fl2va {
                Source::Keyframe(i)
            } else {
                Source::ReferenceVideo(i)
            },
            data: FrontData::Video(data),
        })
        .collect();
    let mut denoiser = Denoiser::load(
        StepSpec {
            video: video_shape,
            audio_frames: geo.audio,
            text_kinds: kinds,
            text: FrontData::Text(&text_input),
            conditioning,
            reference_rows: &refs,
        },
        bundle,
        budget,
        host,
    )?;
    let (layout, rope) = denoiser.geometry();
    let captured = original.read("input.position_ids", "F64", &[geo.rows, 3])?;
    if captured
        .chunks_exact(8)
        .map(|x| u64::from_le_bytes(x.try_into().unwrap()))
        .ne(layout.positions().iter().flatten().map(|x| x.to_bits()))
    {
        return Err("H3 capture FP64 positions differ".into());
    }
    let captured_rope =
        rope_pairs(original.read("input.rope_freqs", "BF16", &[1, geo.rows, 1, 48, 2, 2])?)?;
    let captured_rope = difference(
        &values(rope, Dtype::BF16),
        &values(&captured_rope, Dtype::BF16),
        None,
    )?;
    println!(
        "positions exact; rotary relative_l2 {:.8} max_abs {:.8}",
        captured_rope.relative_l2, captured_rope.max_absolute
    );
    let routing = layout.routing(times)?;
    let nlevels = routing.levels.len();
    let audio_range = layout
        .segments()
        .iter()
        .find(|s| s.source == Source::TargetAudio)
        .ok_or("missing H3 target audio segment")?
        .rows
        .clone();
    if diagnose_audio {
        let tags = &routing.tags[audio_range.clone()];
        let tag = tags[0];
        if tags.iter().any(|&observed| observed != tag)
            || tag % 3 != 2
            || routing.levels[usize::from(tag / 3)] != times.audio
        {
            return Err("target audio routing differs from the case's audio time/modality".into());
        }
        println!(
            "audio_diag rows={audio_range:?} rows_per_side={} tag={tag} levels={:?}",
            geo.audio, routing.levels
        );
    }
    let (timedtype, timedim) = recipe.modulation_input();
    let (video_rows, audio_rows) = (video.len() / VIDEO_ROW, audio.len() / AUDIO_ROW);
    let mut video_result = vec![0.0; video.len()];
    let mut audio_result = vec![0.0; audio.len()];
    let diagnostic = diagnose_audio
        .then(|| audio_diag::StockAudio::load(&mut original, geo.rows, &audio_range))
        .transpose()?;
    let mut pass = true;
    let mut readback = Vec::new();
    denoiser.predict_with_taps(
        Streams {
            video: &video,
            audio: &audio,
        },
        times,
        Streams {
            video: &mut video_result,
            audio: &mut audio_result,
        },
        diagnose_audio,
        |tap, view: CaptureView<'_>| {
            if let Some(stock) = &diagnostic {
                match tap {
                    Capture::Front | Capture::Block(0 | 25 | 49) => {
                        let name = match tap {
                            Capture::Front => "state.b0.in",
                            Capture::Block(0) => "state.b0.out",
                            Capture::Block(25) => "state.b25.out",
                            _ => "state.b49.out",
                        };
                        let bytes = audio_diag::audio_bytes(&audio_range, 2);
                        readback.resize(bytes.len(), 0);
                        view.read(bytes.start, &mut readback)?;
                        let original_bytes = if matches!(tap, Capture::Block(49)) {
                            &stock.hidden
                        } else {
                            &original.read_slice(name, "BF16", &[geo.rows, WIDTH], bytes)?
                        };
                        audio_diag::report_audio(
                            name,
                            &values(&readback, Dtype::BF16),
                            &values(original_bytes, Dtype::BF16),
                            WIDTH,
                        )?;
                    }
                    Capture::AudioPostMod | Capture::AudioVelocity => {
                        let (name, reference, cols) = if matches!(tap, Capture::AudioPostMod) {
                            ("state.final.post_mod_audio", &stock.post, WIDTH)
                        } else {
                            ("output.audio_vel", &stock.raw, AUDIO_ROW)
                        };
                        readback.resize(view.len(), 0);
                        view.read(0, &mut readback)?;
                        let actual = values(&readback, Dtype::F32);
                        audio_diag::report_audio(name, &actual, reference, cols)?;
                        if matches!(tap, Capture::AudioVelocity) {
                            audio_diag::compare_rounded(&actual, reference)?;
                        }
                    }
                    _ => {}
                }
            }
            let mut shape = [geo.rows, WIDTH];
            let (name, dtype, limit) = match tap {
                Capture::Front => ("state.b0.in", Dtype::BF16, None),
                Capture::Block(0) => ("state.b0.out", Dtype::BF16, None),
                Capture::Block(25) => ("state.b25.out", Dtype::BF16, None),
                Capture::Block(_) | Capture::AudioPostMod => return Ok(()),
                Capture::Time => {
                    shape = [nlevels, timedim];
                    ("proof.t_emb", timedtype, None)
                }
                Capture::VideoVelocity => {
                    shape = [video_rows, VIDEO_ROW];
                    ("output.video_vel", Dtype::F32, Some(&geo.video_limit))
                }
                Capture::AudioVelocity => {
                    shape = [audio_rows, AUDIO_ROW];
                    ("output.audio_vel", Dtype::F32, Some(&geo.audio_limit))
                }
            };
            readback.resize(view.len(), 0);
            view.read(0, &mut readback)?;
            let actual = values(&readback, dtype);
            let reference_bf16 = tensor(&mut original, name, dtype, &shape)?;
            let reference_fp32 = tensor(&mut fp32, name, Dtype::F32, &shape)?;
            let a = difference(&actual, &reference_bf16, None)?;
            let b = difference(&actual, &reference_fp32, None)?;
            report(name, a, b);
            if matches!(tap, Capture::Block(0 | 25)) {
                let baseline = difference(&reference_bf16, &reference_fp32, None)?;
                pass &= b.passes_output(1.10 * baseline.relative_l2, -1.0);
                println!(
                    "{name} original_fp32_relative_l2 {:.8}",
                    baseline.relative_l2
                );
            }
            if let Some(limit) = limit {
                pass &= limit.accepts(a.relative_l2);
            }
            Ok(())
        },
    )?;
    if !video_result
        .iter()
        .chain(&audio_result)
        .all(|x| x.is_finite())
    {
        return Err("nonfinite H3 model-exit velocity".into());
    }
    if let Some(stock) = &diagnostic {
        stock.replay(&denoiser, times)?;
    }
    if !pass {
        return Err("H3 capture parity exceeds fixed acceptance bounds".into());
    }
    Ok(())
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
    use sha2::{Digest, Sha256};
    use std::{
        fs,
        time::{SystemTime, UNIX_EPOCH},
    };

    #[test]
    fn four_percent_video_error_passes_only_the_early_fl2va_limit() {
        let late = Geometry::real(Recipe::Fl2va, 0.63157895).unwrap();
        let early = Geometry::real(Recipe::Fl2va, 0.98823529).unwrap();
        let error = difference(&[1.04], &[1.0], None).unwrap().relative_l2;
        assert!(!late.video_limit.accepts(error));
        assert!(early.video_limit.accepts(error));
    }

    #[test]
    fn neighbouring_and_other_recipe_sigmas_are_refused() {
        for (recipe, sigma) in [
            (Recipe::Fl2va, 0.98823529f32),
            (Recipe::Fl2va, 0.63157895f32),
            (Recipe::Singularity, 0.97297297f32),
            (Recipe::Singularity, 0.8f32),
        ] {
            assert!(Geometry::real(recipe, sigma).is_ok());
            for offset in [-1, 1] {
                assert!(Geometry::real(
                    recipe,
                    f32::from_bits(sigma.to_bits().wrapping_add_signed(offset))
                )
                .is_err());
            }
        }
        assert!(Geometry::real(Recipe::Fl2va, 0.8).is_err());
    }

    #[test]
    fn case_rejects_exchanged_bf16_and_fp32_files() {
        let digest = |bytes| {
            String::from_utf8(fuego_bundle::digest_hex(Sha256::digest(bytes).as_ref()).to_vec())
                .unwrap()
        };
        let snapshot = |label| {
            let header = format!(r#"{{"__metadata__":{{"precision":"{label}"}}}}"#);
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(header.as_bytes());
            bytes
        };
        let bf16 = snapshot("BF16");
        let fp32 = snapshot("FP32");
        let json = serde_json::to_vec(&serde_json::json!({
            "recipe": "fl2va", "step_sha256": "a".repeat(64),
            "bf16_sha256": digest(&bf16), "fp32_sha256": digest(&fp32),
            "video_sigma": 0.63157895, "audio_sigma": 0.3,
        }))
        .unwrap();
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = env::temp_dir().join(format!(
            "fuego-h3-latent-check-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&directory).unwrap();
        let original = directory.join("original.safetensors");
        let comparator = directory.join("fp32.safetensors");
        let case_file = directory.join("case.json");
        fs::write(&original, &bf16).unwrap();
        fs::write(&comparator, &fp32).unwrap();
        fs::write(&case_file, &json).unwrap();
        let case = LatentCase::open(&case_file, &digest(&json)).unwrap();
        let correct = open_captures(&case, &original, &comparator);
        let exchanged = open_captures(&case, &comparator, &original);
        fs::remove_dir_all(&directory).unwrap();
        assert!(correct.is_ok());
        assert_eq!(
            exchanged.err().as_deref(),
            Some("H3 original BF16 capture: safetensors file: SHA-256 mismatch")
        );
    }
}
