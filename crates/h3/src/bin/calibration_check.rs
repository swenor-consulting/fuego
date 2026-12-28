// Copyright Fuego contributors. SPDX-License-Identifier: Apache-2.0
// Operator-only diagnostic; never use this binary to judge free-running film parity.
#[path = "calibration_check/block.rs"]
mod block;
use block::{BLOCKS, ROWS, SEEDS};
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
use std::{
    collections::BTreeSet,
    env,
    ffi::OsString,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    process::ExitCode,
};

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

fn case_record(bytes: &[u8], pinned: &str, block_mode: bool) -> Result<CalibrationCase, String> {
    if bytes.len() as u64 > CASE_MAX_BYTES || digest(bytes) != pinned {
        return Err("H3 calibration case too large or does not match pinned SHA-256".into());
    }
    let case: CalibrationCase = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    if !block_mode && !matches!(case.seed, 8861 | 8871..=8875) {
        return Err(
            "H3 calibration accepts only seed 8861 or 8871–8875; no captures opened".into(),
        );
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
    b: &mut Option<Fixture>,
    name: &str,
    dtype: &str,
    shape: &[usize],
) -> Result<Vec<u8>, String> {
    let input = a.read(name, dtype, shape)?;
    if let Some(b) = b {
        if input != b.read(name, dtype, shape)? {
            return Err(format!("H3 attention control has different {name}"));
        }
    }
    Ok(input)
}

fn read_record(path: &Path, max: u64) -> Result<Vec<u8>, String> {
    let mut record = Vec::new();
    File::open(path)
        .map_err(|e| e.to_string())?
        .take(max + 1)
        .read_to_end(&mut record)
        .map_err(|e| e.to_string())?;
    if record.len() as u64 > max {
        return Err("H3 calibration record is too large".into());
    }
    Ok(record)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BlockCase {
    case: PathBuf,
    case_sha256: String,
    original_bf16: PathBuf,
    attention_control: Option<PathBuf>,
    repeat_a: Option<PathBuf>,
    repeat_a_sha256: Option<String>,
    fp32: PathBuf,
    fp32_sha256: String,
}

struct CaseFiles<'a> {
    case_sha: &'a str,
    original: &'a Path,
    attention: Option<&'a Path>,
    repeat_a: Option<(&'a Path, &'a str)>,
    fp32: Option<(&'a Path, &'a str)>,
}

#[derive(Default)]
struct CaseReport {
    blocks: [Option<block::Scores>; 2],
    velocities: [Option<f64>; 2],
}

fn fp32_inputs(a: &mut Fixture, fp32: &mut Fixture) -> Result<(), String> {
    a.require_matching_inputs(fp32)
        .map_err(|e| format!("H3 calibration FP32 witness {e}"))
}

fn phase(case: &CalibrationCase) -> Result<usize, String> {
    let (passes, late) = match case.recipe {
        Recipe::Fl2va => (Passes::Eight, 7),
        Recipe::Singularity => (Passes::Four, 3),
    };
    let schedule = Schedule::new(passes);
    [1, late]
        .into_iter()
        .find(|&i| {
            let n = schedule.levels()[i];
            n.video.to_bits() == case.video_sigma.to_bits()
                && n.audio.to_bits() == case.audio_sigma.to_bits()
        })
        .ok_or_else(|| "block campaign requires the exact paired early or late sigma bits".into())
}

fn check_sigmas(
    a: &mut Fixture,
    b: &mut Option<Fixture>,
    case: &CalibrationCase,
) -> Result<(), String> {
    let sigmas = shared(a, b, "input.sigmas", "F32", &[2])?;
    if sigmas
        .chunks_exact(4)
        .map(|p| u32::from_le_bytes(p.try_into().unwrap()))
        .ne([case.video_sigma.to_bits(), case.audio_sigma.to_bits()])
    {
        return Err("H3 capture sigma bits differ from the pinned case".into());
    }
    Ok(())
}

fn block_result(
    a: &mut Fixture,
    b: &mut Option<Fixture>,
    w: &mut Fixture,
    shape: &[usize],
    name: &str,
    candidate: Option<&[f32]>,
) -> Result<block::Scores, String> {
    let a = values(&a.read(name, "BF16", shape)?, Dtype::BF16);
    let b = b
        .as_mut()
        .map(|b| {
            b.read(name, "BF16", shape)
                .map(|raw| values(&raw, Dtype::BF16))
        })
        .transpose()?;
    let w = values(&w.read(name, "F32", shape)?, Dtype::F32);
    block::scores(&a, b.as_deref(), candidate, &w).map_err(|e| format!("{name}: {e}"))
}

fn print_scores(case: &CalibrationCase, name: &str, s: block::Scores) {
    for (i, row) in ROWS.into_iter().enumerate() {
        print!(
            "{:?} seed={} sigma_bits={:08x},{:08x} {name} {row} a_error={:.17e}",
            case.recipe,
            case.seed,
            case.video_sigma.to_bits(),
            case.audio_sigma.to_bits(),
            s.a[i]
        );
        if let Some(b) = s.b {
            print!(" b_error={:.17e} b_over_a={:.17e}", b[i], b[i] / s.a[i]);
        }
        if let Some(f) = s.candidate {
            print!(
                " fuego_error={:.17e} fuego_over_a={:.17e}",
                f[i],
                f[i] / s.a[i]
            );
        }
        println!();
    }
}

fn campaign(
    mode: &str,
    root: &Path,
    batch: &Path,
    pin: &OsString,
    mib: &OsString,
) -> Result<(), String> {
    let raw = read_record(batch, 64 * 1024)?;
    if digest(&raw) != text(pin)? {
        return Err("block batch does not match pinned SHA-256".into());
    }
    let entries: Vec<BlockCase> = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
    let diagnosis = mode == "diagnose";
    if entries.len() != if diagnosis { 1 } else { SEEDS } {
        return Err("expected exactly five cases (or one for diagnosis)".into());
    }
    let dir = batch.parent().unwrap_or_else(|| Path::new("."));
    let mut seen = BTreeSet::new();
    let mut cases = Vec::with_capacity(entries.len());
    for entry in &entries {
        let record = read_record(&dir.join(&entry.case), CASE_MAX_BYTES)?;
        let case = case_record(&record, &entry.case_sha256, true)?;
        let phase = phase(&case)?;
        if diagnosis {
            if case.recipe != Recipe::Singularity
                || case.seed != 8863
                || phase != 1
                || entry.attention_control.is_some()
            {
                return Err("diagnosis is only for Singularity early 8863 without B".into());
            }
        } else {
            let allowed = match case.recipe {
                Recipe::Fl2va => 8871..=8875,
                Recipe::Singularity => 8881..=8885,
            };
            if !allowed.contains(&case.seed)
                || !seen.insert(case.seed)
                || entry.attention_control.is_none()
            {
                return Err(format!(
                    "unexpected or duplicate seed {} or missing B",
                    case.seed
                ));
            }
        }
        if cases.first().is_some_and(|first: &CalibrationCase| {
            first.recipe != case.recipe
                || first.step_sha256 != case.step_sha256
                || first.video_sigma.to_bits() != case.video_sigma.to_bits()
                || first.audio_sigma.to_bits() != case.audio_sigma.to_bits()
        }) {
            return Err("block batch must use one recipe, step bundle and exact phase".into());
        }
        cases.push(case);
    }
    if !diagnosis {
        fit_campaign(dir, &cases, &entries)?;
        if mode == "fitness" {
            return Ok(());
        }
    }
    let mut candidate = [[[0.0; SEEDS]; 3]; 2];
    let mut control = candidate;
    let mut velocity = [[0.0; SEEDS]; 2];
    for (seed_index, (case, entry)) in cases.iter().zip(&entries).enumerate() {
        let mut report = CaseReport::default();
        let original = dir.join(&entry.original_bf16);
        let b = entry.attention_control.as_ref().map(|path| dir.join(path));
        let repeat = entry.repeat_a.as_ref().map(|path| dir.join(path));
        let repeat_a = repeat.as_deref().zip(entry.repeat_a_sha256.as_deref());
        if !diagnosis && repeat_a.is_none() {
            return Err("block scoring requires a separately pinned A-repeat capture".into());
        }
        run_case(
            root,
            case,
            CaseFiles {
                case_sha: &entry.case_sha256,
                original: &original,
                attention: b.as_deref(),
                repeat_a,
                fp32: Some((&dir.join(&entry.fp32), &entry.fp32_sha256)),
            },
            mib,
            &mut report,
        )?;
        for (i, s) in report.blocks.into_iter().enumerate() {
            let s = s.ok_or_else(|| format!("missing candidate tap {}", BLOCKS[i]))?;
            print_scores(case, BLOCKS[i], s);
            if let Some(b) = s.b {
                let b_ratios = block::ratios(b, s.a);
                let ratios = block::ratios(s.candidate.ok_or("missing candidate values")?, s.a);
                for row in 0..3 {
                    candidate[i][row][seed_index] = ratios[row];
                    control[i][row][seed_index] = b_ratios[row];
                }
            }
        }
        if !diagnosis {
            for (dest, observed) in velocity.iter_mut().zip(report.velocities) {
                dest[seed_index] = observed.ok_or("missing candidate velocity")?;
            }
        }
    }
    if diagnosis {
        println!("diagnosis only: primary Singularity early 8863 remains inconclusive; prior supplementary result remains exceeded");
        return Ok(());
    }
    let mut pass = true;
    for (i, name) in BLOCKS.into_iter().enumerate() {
        for (row, label) in ROWS.into_iter().enumerate() {
            let f = block::geometric_mean(candidate[i][row]);
            let b = block::geometric_mean(control[i][row]);
            println!("{name} {label} geometric_mean fuego_over_a={f:.17e} b_over_a={b:.17e}");
            if row < 2 {
                let accepted = block::passes(row, f, b);
                println!(
                    "{name} {label} limit={:.17e} pass={accepted}",
                    block::row_limit(row, b)
                );
                pass &= accepted;
            }
        }
    }
    for (stream, ratios) in ["video", "audio"].into_iter().zip(velocity) {
        let mean = block::geometric_mean(ratios);
        println!("{stream} geometric_mean fuego_over_b_scatter={mean:.17e} limit=1.25");
        pass &= mean.is_finite() && mean <= 1.25;
    }
    if !pass {
        return Err("predeclared multi-seed block/output bounds exceeded".into());
    }
    Ok(())
}

fn fit_campaign(
    dir: &Path,
    cases: &[CalibrationCase],
    entries: &[BlockCase],
) -> Result<(), String> {
    let mut broad = [[0.0; SEEDS]; 2];
    for (seed, (case, entry)) in cases.iter().zip(entries).enumerate() {
        let shape = [Geometry::real(case.recipe, case.video_sigma)?.rows, WIDTH];
        let mut a = Fixture::open(
            &dir.join(&entry.original_bf16),
            &case.bf16_sha256,
            "H3 calibration A",
        )?;
        let path = entry.attention_control.as_ref().ok_or("missing B")?;
        let mut b = Fixture::open(&dir.join(path), &case.attention_sha256, "H3 calibration B")?;
        let mut w = Fixture::open(
            &dir.join(&entry.fp32),
            &entry.fp32_sha256,
            "H3 calibration FP32",
        )?;
        fp32_inputs(&mut a, &mut w)?;
        a.require_matching_inputs(&mut b)
            .map_err(|e| format!("H3 calibration B {e}"))?;
        let mut b = Some(b);
        check_sigmas(&mut a, &mut b, case)?;
        for (i, name) in BLOCKS.into_iter().enumerate() {
            let s = block_result(&mut a, &mut b, &mut w, &shape, name, None)?;
            broad[i][seed] = s.b.ok_or("missing B scores")?[0] / s.a[0];
            print_scores(case, name, s);
        }
    }
    for (name, b) in BLOCKS.into_iter().zip(broad) {
        if !block::fitness(b) {
            return Err(format!("{name}: unfit broad-mass ruler (B/A spread exceeds 1.25 or is undefined); candidate not run"));
        }
    }
    println!("original-only broad-mass ruler fit");
    Ok(())
}

fn run(args: &[OsString]) -> Result<(), String> {
    match args {
        [mode, batch, pin] if mode == "fitness" => {
            campaign("fitness", Path::new(""), Path::new(batch), pin, &OsString::new())
        }
        [mode, root, batch, pin, mib] if mode == "blocks" || mode == "diagnose" => {
            campaign(text(mode)?, Path::new(root), Path::new(batch), pin, mib)
        }
        [root, case_file, case_sha, original_file, attention_file, mib] => {
            let record = read_record(Path::new(case_file), CASE_MAX_BYTES)?;
            let case = case_record(&record, text(case_sha)?, false)?;
            run_case(Path::new(root), &case, CaseFiles {
                case_sha: text(case_sha)?,
                original: Path::new(original_file),
                attention: Some(Path::new(attention_file)),
                repeat_a: None,
                fp32: None,
            }, mib, &mut CaseReport::default())
        }
        _ => Err("usage: h3-calibration-check fitness BATCH_JSON BATCH_SHA256 | (blocks|diagnose) STEP_ROOT BATCH_JSON BATCH_SHA256 BUDGET_MIB | STEP_ROOT CASE_JSON CASE_SHA256 A B BUDGET_MIB".into()),
    }
}

fn run_case(
    root: &Path,
    case: &CalibrationCase,
    files: CaseFiles<'_>,
    mib: &OsString,
    report: &mut CaseReport,
) -> Result<(), String> {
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
    let bundle = StepBundle::open(root, &case.step_sha256)?;
    if bundle.recipe() != recipe {
        return Err("H3 calibration recipe does not match the step bundle".into());
    }
    let host = (2 + u64::from(files.fp32.is_some())) * FIXTURE_HEADER_BUDGET
        + geo.rows as u64 * WIDTH as u64 * 24;
    budget.admit(Reservation {
        load_peak_bytes: host,
        peak_bytes: host,
    })?;
    let mut original = Fixture::open(files.original, &case.bf16_sha256, "H3 calibration A")?;
    let mut attention = files
        .attention
        .map(|path| Fixture::open(path, &case.attention_sha256, "H3 calibration B"))
        .transpose()?;
    let mut fp32 = files
        .fp32
        .map(|(path, pin)| Fixture::open(path, pin, "H3 calibration FP32"))
        .transpose()?;
    if let Some(witness) = &mut fp32 {
        fp32_inputs(&mut original, witness)?;
    }
    println!("{recipe:?} seed={} sigma_bits={:08x},{:08x} case_sha256={} step_sha256={} input_a_capture_sha256={} input_b_capture_sha256={}",
        case.seed, case.video_sigma.to_bits(), case.audio_sigma.to_bits(), files.case_sha,
        case.step_sha256, case.bf16_sha256, case.attention_sha256);
    check_sigmas(&mut original, &mut attention, case)?;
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
    if let Some((path, pin)) = files.repeat_a {
        let mut repeat = Fixture::open(path, pin, "H3 calibration A-repeat")?;
        original
            .require_matching_inputs(&mut repeat)
            .map_err(|e| format!("H3 calibration A-repeat {e}"))?;
        for name in BLOCKS {
            let shape = [geo.rows, WIDTH];
            if original.read(name, "BF16", &shape)? != repeat.read(name, "BF16", &shape)? {
                return Err(format!("calibration A did not repeat bitwise at {name}"));
            }
        }
        for (stream, shape) in [
            ("video", [video_rows, VIDEO_ROW]),
            ("audio", [audio_rows, AUDIO_ROW]),
        ] {
            let name = format!("output.{stream}_vel");
            if original.read(&name, "F32", &shape)? != repeat.read(&name, "F32", &shape)? {
                return Err(format!("calibration {stream} A did not repeat bitwise"));
            }
        }
    }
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
            if let Some(witness) = &mut fp32 {
                if let Capture::Block(block @ (0 | 25)) = tap {
                    let i = usize::from(block == 25);
                    let name = BLOCKS[i];
                    let shape = [geo.rows, WIDTH];
                    let mut raw = vec![0; view.len()];
                    view.read(0, &mut raw)?;
                    let candidate = values(&raw, Dtype::BF16);
                    drop(raw);
                    report.blocks[i] = Some(block_result(&mut original, &mut attention, witness, &shape, name, Some(&candidate))?);
                }
            }
            let (stream, shape) = match tap {
                Capture::VideoVelocity => ("video", [video_rows, VIDEO_ROW]),
                Capture::AudioVelocity => ("audio", [audio_rows, AUDIO_ROW]),
                _ => return Ok(()),
            };
            let Some(attention) = &mut attention else {
                return Ok(());
            };
            let name = format!("output.{stream}_vel");
            let a = original.read(&name, "F32", &shape)?;
            let b = attention.read(&name, "F32", &shape)?;
            if fp32.is_none() {
                let repeat_a = attention.read(&format!("repeat_a.{stream}_vel"), "F32", &shape)?;
                if a != repeat_a { return Err(format!("calibration {stream} A did not repeat bitwise")); }
            }
            let mut candidate = vec![0; view.len()];
            view.read(0, &mut candidate)?;
            let reference = values(&a, Dtype::F32);
            let fa = difference(&values(&candidate, Dtype::F32), &reference, None)?.relative_l2;
            let ba = difference(&values(&b, Dtype::F32), &reference, None)?.relative_l2;
            if fp32.is_some() {
                report.velocities[usize::from(stream == "audio")] = Some(fa / ba);
            }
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
    use std::{
        fs,
        time::{SystemTime, UNIX_EPOCH},
    };

    #[test]
    fn wrong_pinned_fp32_capture_has_same_shape_but_different_phase() {
        let dir = env::temp_dir().join(format!(
            "h3-block-fp32-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        let fixture = |name, video: f32, with_input| {
            let header = if with_input {
                br#"{"input.sigmas":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#.as_slice()
            } else {
                b"{}"
            };
            let mut raw = (header.len() as u64).to_le_bytes().to_vec();
            raw.extend(header);
            if with_input {
                raw.extend(video.to_le_bytes());
                raw.extend(0.7f32.to_le_bytes());
            }
            let path = dir.join(name);
            fs::write(&path, &raw).unwrap();
            Fixture::open(&path, &digest(&raw), "synthetic").unwrap()
        };
        let mut a = fixture("a", 0.9, true);
        let mut correct = fixture("correct", 0.9, true);
        fp32_inputs(&mut a, &mut correct).unwrap();
        let mut wrong = fixture("wrong", 0.8, true);
        assert!(fp32_inputs(&mut a, &mut wrong)
            .unwrap_err()
            .contains("different tensor input.sigmas"));
        let mut missing = fixture("missing", 0.8, false);
        assert!(fp32_inputs(&mut a, &mut missing)
            .unwrap_err()
            .contains("missing tensor input.sigmas"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn restricts_admission_to_the_pinned_calibration_seeds() {
        for seed in 8860..=8876 {
            let bytes = format!(
                r#"{{"recipe":"fl2va","seed":{seed},"step_sha256":"step","video_sigma":0.9,"audio_sigma":0.7,"bf16_sha256":"a","attention_sha256":"b"}}"#
            );
            let bytes = bytes.as_bytes();
            let result = case_record(bytes, &digest(bytes), false);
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
