// Copyright Fuego contributors. SPDX-License-Identifier: Apache-2.0
// Operator-only diagnostic; never use this binary for the film acceptance gate.
use fuego_bundle::{Dtype, MemoryBudget, Reservation};
use fuego_h3::{
    bundle::Recipe,
    cuda::{bf16_values, Capture, CaptureView, Denoiser, FrontData, FrontRows, StepSpec},
    ends::StepBundle,
    fixture::{rope_pairs, Fixture, FIXTURE_HEADER_BUDGET},
    latent_rows::{self, AUDIO_ROW, VIDEO_ROW},
    layout::{Conditioning, Reference, Source, TextKind, Times, Video},
    metrics::difference,
    sampler::{NoiseLevels, Passes, Schedule, Streams},
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{env, ffi::OsString, fs::File, io::Read, path::Path, process::ExitCode};

const WIDTH: usize = 5376;
const CASE_MAX_BYTES: u64 = 8192;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CalibrationCase {
    recipe: Recipe,
    seed: u64,
    step_sha256: String,
    video_sigma: f32,
    audio_sigma: f32,
    bf16_sha256: String,
    attention_sha256: String,
}

fn digest(bytes: &[u8]) -> String {
    String::from_utf8(fuego_bundle::digest_hex(Sha256::digest(bytes).as_ref()).to_vec())
        .expect("hex encoding is ASCII")
}

fn case_record(bytes: &[u8], pinned: &str) -> Result<CalibrationCase, String> {
    if bytes.len() as u64 > CASE_MAX_BYTES || digest(bytes) != pinned {
        return Err("H3 calibration case too large or does not match pinned SHA-256".into());
    }
    let case: CalibrationCase = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    if !matches!(case.seed, 8861 | 8871..=8875) {
        return Err("H3 calibration accepts only seed 8861 or 8871–8875; no captures opened".into());
    }
    if case.bf16_sha256 == case.attention_sha256 {
        return Err("H3 calibration requires distinct A and B files".into());
    }
    Ok(case)
}

struct Geometry {
    text: usize,
    frames: usize,
    audio: usize,
    rows: usize,
}

impl Geometry {
    fn real(recipe: Recipe, sigma: f32) -> Result<Self, String> {
        let (passes, late) = match recipe {
            Recipe::Fl2va => (Passes::Eight, 7),
            Recipe::Singularity => (Passes::Four, 3),
        };
        let schedule = Schedule::new(passes);
        let levels = schedule.levels();
        if sigma != levels[1].video && sigma != levels[late].video {
            return Err(
                "H3 capture video sigma is not an exact pinned early or late level for this recipe"
                    .into(),
            );
        }
        let (text, frames, audio, rows) = match recipe {
            Recipe::Fl2va => (335, 17, 93, 2649),
            Recipe::Singularity => (844, 12, 65, 2654),
        };
        Ok(Self {
            text,
            frames,
            audio,
            rows,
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

fn shared(
    a: &mut Fixture,
    b: &mut Fixture,
    name: &str,
    dtype: &str,
    shape: &[usize],
) -> Result<Vec<u8>, String> {
    let input = a.read(name, dtype, shape)?;
    if input != b.read(name, dtype, shape)? {
        return Err(format!("H3 attention control has different {name}"));
    }
    Ok(input)
}

fn run(args: &[OsString]) -> Result<(), String> {
    let [root, case_file, case_sha, original_file, attention_file, mib] = args else {
        return Err("usage: h3-calibration-check STEP_ROOT CASE_JSON CASE_SHA256 ORIGINAL_BF16 ATTENTION_CONTROL BUDGET_MIB".into());
    };
    let mut record = Vec::new();
    File::open(case_file)
        .map_err(|e| e.to_string())?
        .take(CASE_MAX_BYTES + 1)
        .read_to_end(&mut record)
        .map_err(|e| e.to_string())?;
    let case = case_record(&record, text(case_sha)?)?;
    let recipe = case.recipe;
    let geo = Geometry::real(recipe, case.video_sigma)?;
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
    if bundle.recipe() != recipe {
        return Err("H3 calibration recipe does not match the step bundle".into());
    }
    let host = 2 * FIXTURE_HEADER_BUDGET + geo.rows as u64 * WIDTH as u64 * 24;
    budget.admit(Reservation {
        load_peak_bytes: host,
        peak_bytes: host,
    })?;
    let mut original = Fixture::open(
        Path::new(original_file),
        &case.bf16_sha256,
        "H3 calibration A",
    )?;
    let mut attention = Fixture::open(
        Path::new(attention_file),
        &case.attention_sha256,
        "H3 calibration B",
    )?;
    println!("{recipe:?} seed={} sigma_bits={:08x},{:08x} case_sha256={} step_sha256={} input_a_capture_sha256={} input_b_capture_sha256={}",
        case.seed, case.video_sigma.to_bits(), case.audio_sigma.to_bits(), text(case_sha)?,
        case.step_sha256, case.bf16_sha256, case.attention_sha256);
    let sigmas = shared(&mut original, &mut attention, "input.sigmas", "F32", &[2])?;
    if sigmas
        .chunks_exact(4)
        .map(|p| u32::from_le_bytes(p.try_into().unwrap()))
        .ne([case.video_sigma.to_bits(), case.audio_sigma.to_bits()])
    {
        return Err("H3 capture sigma bits differ from the pinned case".into());
    }
    let video_shape = Video {
        frames: geo.frames,
        height: 28,
        width: 16,
    };
    let video = values(
        &shared(
            &mut original,
            &mut attention,
            "input.video_latent",
            "BF16",
            &[1, 24, geo.frames, 28, 16],
        )?,
        Dtype::BF16,
    );
    let audio = values(
        &shared(
            &mut original,
            &mut attention,
            "input.audio_latent",
            "BF16",
            &[1, 32, 2, geo.audio],
        )?,
        Dtype::BF16,
    );
    let text_input = shared(
        &mut original,
        &mut attention,
        "input.text_raw",
        "BF16",
        &[1, geo.text, 5120],
    )?;
    let text_input: Vec<_> = text_input
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect();
    let tags = shared(
        &mut original,
        &mut attention,
        "input.text_token_tags",
        "I64",
        &[geo.text],
    )?;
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
        let input = values(
            &shared(
                &mut original,
                &mut attention,
                &format!("{prefix}{i}"),
                "F32",
                &[1, 24, 1, 28, 16],
            )?,
            Dtype::F32,
        );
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
    let (video_rows, audio_rows) = (video.len() / VIDEO_ROW, audio.len() / AUDIO_ROW);
    let captured = shared(
        &mut original,
        &mut attention,
        "input.position_ids",
        "F64",
        &[geo.rows, 3],
    )?;
    let captured_rope = rope_pairs(shared(
        &mut original,
        &mut attention,
        "input.rope_freqs",
        "BF16",
        &[1, geo.rows, 1, 48, 2, 2],
    )?)?;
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
    if captured
        .chunks_exact(8)
        .map(|x| u64::from_le_bytes(x.try_into().unwrap()))
        .ne(layout.positions().iter().flatten().map(|x| x.to_bits()))
    {
        return Err("H3 capture FP64 positions differ".into());
    }
    let captured_rope = difference(
        &values(rope, Dtype::BF16),
        &values(&captured_rope, Dtype::BF16),
        None,
    )?;
    println!(
        "positions exact; rotary relative_l2 {:.8} max_abs {:.8}",
        captured_rope.relative_l2, captured_rope.max_absolute
    );
    let mut video_result = vec![0.0; video.len()];
    let mut audio_result = vec![0.0; audio.len()];
    denoiser.predict_observed(
        Streams { video: &video, audio: &audio },
        times,
        Streams { video: &mut video_result, audio: &mut audio_result },
        |tap, view: CaptureView<'_>| {
            let (stream, shape) = match tap {
                Capture::VideoVelocity => ("video", [video_rows, VIDEO_ROW]),
                Capture::AudioVelocity => ("audio", [audio_rows, AUDIO_ROW]),
                _ => return Ok(()),
            };
            let name = format!("output.{stream}_vel");
            let a = original.read(&name, "F32", &shape)?;
            let b = attention.read(&name, "F32", &shape)?;
            let repeat_a = attention.read(&format!("repeat_a.{stream}_vel"), "F32", &shape)?;
            if a != repeat_a { return Err(format!("calibration {stream} A did not repeat bitwise")); }
            let mut candidate = vec![0; view.len()];
            view.read(0, &mut candidate)?;
            let reference = values(&a, Dtype::F32);
            let fa = difference(&values(&candidate, Dtype::F32), &reference, None)?.relative_l2;
            let ba = difference(&values(&b, Dtype::F32), &reference, None)?.relative_l2;
            println!("{stream} relative_l2_fuego_vs_a={fa:.17e} relative_l2_b_vs_a={ba:.17e} a_sha256={} b_sha256={} fuego_sha256={}",
                digest(&a), digest(&b), digest(&candidate));
            Ok(())
        },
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

    #[test]
    fn restricts_admission_to_the_pinned_calibration_seeds() {
        for seed in 8860..=8876 {
            let bytes = format!(
                r#"{{"recipe":"fl2va","seed":{seed},"step_sha256":"step","video_sigma":0.9,"audio_sigma":0.7,"bf16_sha256":"a","attention_sha256":"b"}}"#
            );
            let bytes = bytes.as_bytes();
            let result = case_record(bytes, &digest(bytes));
            if [8861, 8871, 8872, 8873, 8874, 8875].contains(&seed) {
                assert_eq!(result.unwrap().seed, seed);
            } else {
                assert_eq!(
                    result.err().unwrap(),
                    "H3 calibration accepts only seed 8861 or 8871–8875; no captures opened",
                    "unexpected seed {seed}"
                );
            }
        }
    }
}
