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

const WIDTH: usize = 5376;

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
    attention: &Path,
    fp32: &Path,
) -> Result<(Fixture, Fixture, Fixture), String> {
    Ok((
        Fixture::open(original, &case.bf16_sha256, "H3 original BF16 capture")?,
        Fixture::open(
            attention,
            &case.attention_sha256,
            "H3 attention control capture",
        )?,
        Fixture::open(fp32, &case.fp32_sha256, "H3 FP32 capture")?,
    ))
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

struct VelocityControl {
    reference: Vec<f32>,
    limit: f64,
    capped: bool,
}

impl VelocityControl {
    fn load(
        a: &mut Fixture,
        b: &mut Fixture,
        stream: &str,
        shape: &[usize],
        ceiling: f64,
    ) -> Result<Self, String> {
        let name = format!("output.{stream}_vel");
        let before = a.read(&name, "F32", shape)?;
        let after = b.read(&format!("repeat_a.{stream}_vel"), "F32", shape)?;
        if before != after {
            return Err(format!(
                "H3 attention control is inconclusive: {stream} A before and after differ"
            ));
        }
        let reference = values(&before, Dtype::F32);
        let alternate = tensor(b, &name, Dtype::F32, shape)?;
        let scatter = difference(&alternate, &reference, None)?.relative_l2;
        if !scatter.is_finite() {
            return Err(format!(
                "H3 attention control is inconclusive: {stream} scatter is nonfinite"
            ));
        }
        let capped = scatter > ceiling;
        let limit = 1.25 * scatter.min(ceiling);
        let status = if capped { " capped" } else { "" };
        println!("{name} stock_attention_scatter={scatter:.10} calibration_ceiling={ceiling:.10} candidate_limit={limit:.10}{status}");
        Ok(Self {
            reference,
            limit,
            capped,
        })
    }

    fn accepts(&self, relative_l2: f64) -> bool {
        relative_l2 <= self.limit
    }
}

fn run(args: &[OsString]) -> Result<(), String> {
    let [root, case_file, case_sha, calibration, original_file, attention_file, fp32_file, mib] =
        args
    else {
        return Err(
            "usage: h3-latent-check STEP_ROOT CASE_JSON CASE_SHA256 CALIBRATION_JSON ORIGINAL_BF16 ATTENTION_CONTROL FP32 BUDGET_MIB"
                .into(),
        );
    };
    let case = LatentCase::open(Path::new(case_file), text(case_sha)?)?;
    let [video_ceiling, audio_ceiling] = case.scatter_ceilings(Path::new(calibration))?;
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
    // Three parsed headers, reference witnesses, typed arrays and readback.
    let host = 3 * FIXTURE_HEADER_BUDGET + geo.rows as u64 * WIDTH as u64 * 24;
    budget.admit(Reservation {
        load_peak_bytes: host,
        peak_bytes: host,
    })?;
    let (mut original, mut attention, mut fp32) = open_captures(
        &case,
        Path::new(original_file),
        Path::new(attention_file),
        Path::new(fp32_file),
    )?;
    println!(
        "{recipe:?} seed={} video_sigma={} audio_sigma={}",
        case.seed, case.video_sigma, case.audio_sigma,
    );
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
    let video_control = VelocityControl::load(
        &mut original,
        &mut attention,
        "video",
        &[video_rows, VIDEO_ROW],
        video_ceiling,
    )?;
    let audio_control = VelocityControl::load(
        &mut original,
        &mut attention,
        "audio",
        &[audio_rows, AUDIO_ROW],
        audio_ceiling,
    )?;
    drop(attention);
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
    let nlevels = layout.routing(times)?.levels.len();
    let (timedtype, timedim) = recipe.modulation_input();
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
                    ("output.video_vel", Dtype::F32, Some(&video_control))
                }
                Capture::AudioVelocity => {
                    shape = [audio_rows, AUDIO_ROW];
                    ("output.audio_vel", Dtype::F32, Some(&audio_control))
                }
            };
            readback.resize(view.len(), 0);
            view.read(0, &mut readback)?;
            let actual = values(&readback, dtype);
            let loaded;
            let reference_bf16 = if let Some(control) = limit {
                &control.reference
            } else {
                loaded = tensor(&mut original, name, dtype, &shape)?;
                &loaded
            };
            let reference_fp32 = tensor(&mut fp32, name, Dtype::F32, &shape)?;
            let a = difference(&actual, reference_bf16, None)?;
            let b = difference(&actual, &reference_fp32, None)?;
            report(name, a, b);
            if matches!(tap, Capture::Block(0 | 25)) {
                let baseline = difference(reference_bf16, &reference_fp32, None)?;
                pass &= b.passes_output(1.10 * baseline.relative_l2, -1.0);
                println!(
                    "{name} original_fp32_relative_l2 {:.8}",
                    baseline.relative_l2
                );
            }
            if let Some(control) = limit {
                pass &= control.accepts(a.relative_l2);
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
    if video_control.capped || audio_control.capped {
        if !pass {
            return Err("H3 supplementary, control inconclusive: bounds exceeded".into());
        }
        println!("H3 supplementary, control inconclusive: bounds met");
    } else if !pass {
        return Err("H3 capture parity exceeds the witnessed acceptance bounds".into());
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

    fn digest(bytes: &[u8]) -> String {
        String::from_utf8(fuego_bundle::digest_hex(Sha256::digest(bytes).as_ref()).to_vec())
            .unwrap()
    }

    fn directory(label: &str) -> std::path::PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = env::temp_dir().join(format!(
            "fuego-h3-latent-check-{label}-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        path
    }

    fn snapshot(tensors: &[(&str, f32)]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        for (i, (name, _)) in tensors.iter().enumerate() {
            header.insert(
                (*name).into(),
                serde_json::json!({"dtype":"F32", "shape":[1], "data_offsets":[4*i,4*(i+1)]}),
            );
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(tensors.iter().flat_map(|(_, x)| x.to_le_bytes()));
        file
    }

    #[test]
    fn attention_gate_caps_scatter_and_refuses_unstable_or_nonfinite_controls() {
        let dir = directory("scatter");
        let a_file = dir.join("a");
        let b_file = dir.join("b");
        let name = "output.video_vel";
        let repeat = "repeat_a.video_vel";
        let a = snapshot(&[(name, 1.0)]);
        fs::write(&a_file, &a).unwrap();
        let read = |b_val, repeated, ceiling| {
            let b = snapshot(&[(name, b_val), (repeat, repeated)]);
            fs::write(&b_file, &b).unwrap();
            let mut a = Fixture::open(&a_file, &digest(&a), "a").unwrap();
            let mut b = Fixture::open(&b_file, &digest(&b), "b").unwrap();
            VelocityControl::load(&mut a, &mut b, "video", &[1], ceiling)
        };
        let ray = |candidate| difference(&[candidate], &[1.0], None).unwrap().relative_l2;
        let gate = read(1.125, 1.0, 0.24).unwrap();
        assert!(!gate.capped);
        assert!(gate.accepts(ray(1.15625)));
        assert!(!gate.accepts(ray(1.1562501)));
        let capped = read(1.125, 1.0, 0.1).unwrap();
        assert!(capped.capped);
        assert!(capped.accepts(ray(1.125)));
        assert!(!capped.accepts(ray(1.126)));
        assert!(gate.accepts(ray(1.126)));
        assert!(read(1.125, 1.0000001, 0.24)
            .err()
            .unwrap()
            .contains("A before and after differ"));
        assert!(read(f32::NAN, 1.0, 0.24)
            .err()
            .unwrap()
            .contains("nonfinite"));
        let zero = read(1.0, 1.0, 0.1).unwrap();
        assert!(zero.accepts(ray(1.0)));
        assert!(!zero.accepts(ray(1.0000001)));
        fs::remove_dir_all(&dir).unwrap();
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
    fn holdout_pins_capture_roles_and_independent_calibration() {
        let dir = directory("roles");
        let a = snapshot(&[("input.audio_latent", 1.0)]);
        let b = snapshot(&[("input.audio_latent", 1.01)]);
        let fp32 = snapshot(&[("input.audio_latent", 3.0)]);
        let mut calibration = serde_json::json!({
            "recipe": "fl2va", "step_sha256": "a".repeat(64), "video_sigma": 0.63157895,
            "holdout_seed": 63, "samples": [
                {"seed": 61, "video": 0.04, "audio": 0.02},
                {"seed": 62, "video": 0.03, "audio": 0.05},
            ],
        });
        let calibration_file = dir.join("cal");
        let case_file = dir.join("case");
        let original = dir.join("a");
        let attention = dir.join("b");
        let comparator = dir.join("fp32");
        let pin = |cal: &serde_json::Value| {
            let bytes = serde_json::to_vec(cal).unwrap();
            fs::write(&calibration_file, &bytes).unwrap();
            let json = serde_json::to_vec(&serde_json::json!({
                "recipe": "fl2va", "step_sha256": "a".repeat(64),
                "bf16_sha256": digest(&a), "attention_sha256": digest(&b), "fp32_sha256": digest(&fp32),
                "calibration_sha256": digest(&bytes), "seed": 63, "video_sigma": 0.63157895, "audio_sigma": 0.3,
            })).unwrap();
            fs::write(&case_file, &json).unwrap();
            LatentCase::open(&case_file, &digest(&json)).unwrap()
        };
        for (path, content) in [(&original, &a), (&attention, &b), (&comparator, &fp32)] {
            fs::write(path, content).unwrap();
        }
        let case = pin(&calibration);
        let [v, a] = case.scatter_ceilings(&calibration_file).unwrap();
        assert!((v - 0.08).abs() < 1e-14);
        assert!((a - 0.10).abs() < 1e-14);
        let (mut original_f, mut attention_f, _) =
            open_captures(&case, &original, &attention, &comparator).unwrap();
        assert_eq!(
            shared(
                &mut original_f,
                &mut attention_f,
                "input.audio_latent",
                "F32",
                &[1]
            )
            .unwrap_err(),
            "H3 attention control has different input.audio_latent"
        );
        assert!(open_captures(&case, &original, &comparator, &attention).is_err());
        assert!(open_captures(&case, &attention, &original, &comparator).is_err());
        calibration["samples"][0]["seed"] = serde_json::json!(63);
        let changed_case = pin(&calibration);
        assert!(case
            .scatter_ceilings(&calibration_file)
            .unwrap_err()
            .contains("SHA-256 mismatch"));
        assert!(changed_case
            .scatter_ceilings(&calibration_file)
            .unwrap_err()
            .contains("distinct seeds"));
        fs::remove_dir_all(&dir).unwrap();
    }
}
