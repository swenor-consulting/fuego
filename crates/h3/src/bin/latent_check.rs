use fuego_bundle::{Dtype, MemoryBudget, Reservation};
use fuego_h3::{
    bundle::Recipe,
    cuda::{bf16_values, Capture, CaptureView, Denoiser, FrontData, FrontRows, StepSpec},
    ends::StepBundle,
    fixture::{rope_pairs, Fixture, FIXTURE_HEADER_BUDGET},
    latent_rows::{self, AUDIO_ROW, VIDEO_ROW},
    layout::{Conditioning, Reference, Source, TextKind, Times, Video},
    metrics::{difference, Difference},
    sampler::{NoiseLevels, Streams},
};
use std::{env, ffi::OsString, path::Path, process::ExitCode};

const WIDTH: usize = 5376;

struct Geometry {
    text: usize,
    frames: usize,
    audio: usize,
    rows: usize,
    video_limit: f64,
    audio_limit: f64,
}

impl Geometry {
    fn real(recipe: Recipe, early: bool) -> Self {
        let (text, frames, audio, rows, video_limit, audio_limit) = match (recipe, early) {
            (Recipe::Fl2va, true) => (335, 17, 93, 2649, 0.052, 0.035),
            (Recipe::Fl2va, false) => (335, 17, 93, 2649, 0.031, 0.034),
            (Recipe::Singularity, true) => (844, 12, 65, 2654, 0.145, 0.069),
            (Recipe::Singularity, false) => (844, 12, 65, 2654, 0.067, 0.045),
        };
        Self {
            text,
            frames,
            audio,
            rows,
            video_limit,
            audio_limit,
        }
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

fn run(args: &[OsString]) -> Result<(), String> {
    let [root, step, original_file, original_sha, fp32_file, fp32_sha, phase, sv, sa, mib] = args
    else {
        return Err("usage: h3-latent-check STEP_ROOT STEP_SHA256 ORIGINAL_BF16 SHA256 FP32 SHA256 early|late VIDEO_SIGMA AUDIO_SIGMA BUDGET_MIB".into());
    };
    let early = match text(phase)? {
        "early" => true,
        "late" => false,
        _ => return Err("capture phase must be early or late".into()),
    };
    let sigma = |value| -> Result<f32, String> {
        text(value)?
            .parse::<f32>()
            .map_err(|_| "invalid capture sigma".into())
    };
    let times = Times::from_noise(NoiseLevels {
        video: sigma(sv)?,
        audio: sigma(sa)?,
    })?;
    let mib = text(mib)?
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(1 << 20))
        .ok_or("invalid capture memory budget")?;
    let budget = MemoryBudget::system(mib)?;
    let bundle = StepBundle::open(Path::new(root), text(step)?)?;
    let recipe = bundle.recipe();
    let geo = Geometry::real(recipe, early);
    // Two parsed headers, reference witnesses, typed arrays and readback.
    let host = 2 * FIXTURE_HEADER_BUDGET + geo.rows as u64 * WIDTH as u64 * 24;
    budget.admit(Reservation {
        load_peak_bytes: host,
        peak_bytes: host,
    })?;
    let mut original = Fixture::open(
        Path::new(original_file),
        text(original_sha)?,
        "H3 original BF16 capture",
    )?;
    let mut fp32 = Fixture::open(Path::new(fp32_file), text(fp32_sha)?, "H3 FP32 capture")?;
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
    let nlevels = layout.routing(times)?.levels.len();
    let (timedtype, timedim) = recipe.modulation_input();
    let (video_rows, audio_rows) = (video.len() / VIDEO_ROW, audio.len() / AUDIO_ROW);
    let mut video_result = vec![0.0; video.len()];
    let mut audio_result = vec![0.0; audio.len()];
    let mut pass = true;
    let mut readback = Vec::new();
    denoiser.predict_observed(
        Streams {
            video: &video,
            audio: &audio,
        },
        times,
        Streams {
            video: &mut video_result,
            audio: &mut audio_result,
        },
        |tap, view: CaptureView<'_>| {
            let mut shape = [geo.rows, WIDTH];
            let (name, dtype, limit) = match tap {
                Capture::Front => ("state.b0.in", Dtype::BF16, None),
                Capture::Block(0) => ("state.b0.out", Dtype::BF16, None),
                Capture::Block(25) => ("state.b25.out", Dtype::BF16, None),
                Capture::Block(_) => return Ok(()),
                Capture::Time => {
                    shape = [nlevels, timedim];
                    ("proof.t_emb", timedtype, None)
                }
                Capture::VideoVelocity => {
                    shape = [video_rows, VIDEO_ROW];
                    ("output.video_vel", Dtype::F32, Some(geo.video_limit))
                }
                Capture::AudioVelocity => {
                    shape = [audio_rows, AUDIO_ROW];
                    ("output.audio_vel", Dtype::F32, Some(geo.audio_limit))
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
            if let Some(max) = limit {
                pass &= a.relative_l2 <= max;
                println!("{name} original_relative_l2_limit {max:.4}");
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
