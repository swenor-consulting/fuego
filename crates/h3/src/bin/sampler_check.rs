use fuego_h3::{
    fixture::{Fixture, FIXTURE_HEADER_BUDGET, MAX_ROWS},
    sampler::{round_model_input, sample, NoiseLevels, Passes, Schedule, Step, StepInput, Streams},
};
use std::{env, ffi::OsString, io::Cursor, path::Path, process::ExitCode};

type Snapshot = Fixture<Cursor<Vec<u8>>>;

fn floats(fixture: &Snapshot, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
    Ok(fixture
        .tensor(name, "F32", shape)?
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect())
}

fn values(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
}

fn tensor<'a>(
    fixture: &'a Snapshot,
    pass: usize,
    stream: &str,
    phase: &str,
    len: usize,
) -> Result<&'a [u8], String> {
    fixture.tensor(&format!("step.{pass}.{stream}.{phase}"), "F32", &[len])
}

fn load(dest: &mut [f32], source: &[u8]) -> Result<(), &'static str> {
    for (out, x) in dest.iter_mut().zip(values(source)) {
        if !x.is_finite() {
            return Err("nonfinite sampler trace state");
        }
        *out = x;
    }
    Ok(())
}

#[derive(Default)]
struct Difference {
    exact: usize,
    max_abs: f64,
}

fn difference(
    actual: impl Iterator<Item = f32>,
    expected: impl Iterator<Item = f32>,
) -> Difference {
    let mut result = Difference::default();
    for (a, b) in actual.zip(expected) {
        if a.is_finite() && b.is_finite() {
            result.exact += usize::from(a.to_bits() == b.to_bits());
            result.max_abs = result.max_abs.max((f64::from(a) - f64::from(b)).abs());
        } else {
            result.max_abs = f64::INFINITY;
        }
    }
    result
}

fn trace_velocity(
    fixture: &Snapshot,
    pass: usize,
    stream: &str,
    out: &mut [f32],
) -> Result<(), String> {
    let rounded = tensor(fixture, pass, stream, "velocity", out.len())?;
    let raw = tensor(fixture, pass, stream, "velocity_raw", out.len())?;
    read_velocity(out, rounded, raw)
        .map_err(|e| format!("sampler trace pass {pass}, {stream}: {e}"))
}

struct Replay<'a> {
    fixture: &'a Snapshot,
    pass: usize,
}

impl Step for Replay<'_> {
    type Conditioning = ();

    fn predict(
        &mut self,
        _: StepInput<'_>,
        _: &(),
        _: NoiseLevels,
        velocities: Streams<&mut [f32]>,
    ) -> Result<(), String> {
        trace_velocity(self.fixture, self.pass, "video", velocities.video)?;
        trace_velocity(self.fixture, self.pass, "audio", velocities.audio)?;
        self.pass += 1;
        Ok(())
    }
}

fn verify_trajectory(
    fixture: &Snapshot,
    schedule: &Schedule,
    video_len: usize,
    audio_len: usize,
) -> Result<(), String> {
    let recorded = [
        (
            "returned.video",
            fixture.tensor("returned.video", "F32", &[video_len])?,
        ),
        (
            "returned.audio",
            fixture.tensor("returned.audio", "F32", &[audio_len])?,
        ),
    ];
    for (name, bytes) in recorded {
        if values(bytes).any(|x| !x.is_finite()) {
            return Err(format!("nonfinite sampler trace recording {name}"));
        }
    }
    let pair = || Streams {
        video: vec![0.0; video_len],
        audio: vec![0.0; audio_len],
    };
    let mut state = pair();
    let mut velocity = pair();
    let mut previous = pair();
    let mut model_audio = vec![0.0; audio_len];
    let last = schedule.sampler_video().len() - 2;
    let mut first_after_mismatch = None;
    for i in 0..=last {
        let pass = schedule.pass(i).unwrap();
        for (stream, current, previous, velocity) in [
            (
                "video",
                &mut state.video,
                &mut previous.video,
                &mut velocity.video,
            ),
            (
                "audio",
                &mut state.audio,
                &mut previous.audio,
                &mut velocity.audio,
            ),
        ] {
            let len = current.len();
            let before = tensor(fixture, i, stream, "before", len)?;
            load(current, before).map_err(|e| format!("pass {i}, {stream} before: {e}"))?;
            if i != 0 {
                if tensor(fixture, i - 1, stream, "after", len)? != before {
                    return Err(format!("sampler handoff mismatch at pass {i}, {stream}"));
                }
                load(previous, tensor(fixture, i - 1, stream, "clean", len)?)
                    .map_err(|e| format!("pass {i}, {stream} prior clean: {e}"))?;
            }
            trace_velocity(fixture, i, stream, velocity)?;
        }
        pass.prepare_audio(&state.audio, &mut model_audio)
            .map_err(|e| format!("pass {i}: {e}"))?;
        let video = difference(
            state.video.iter().copied().map(round_model_input),
            values(tensor(fixture, i, "video", "model_input", video_len)?),
        );
        let audio = difference(
            model_audio.iter().copied(),
            values(tensor(fixture, i, "audio", "model_input", audio_len)?),
        );
        if video.exact != video_len {
            return Err(format!(
                "sampler model input bits mismatch at pass {i}, video"
            ));
        }
        if audio.exact != audio_len {
            return Err(format!(
                "sampler model input bits mismatch at pass {i}, audio"
            ));
        }
        pass.advance(
            Streams {
                video: &mut state.video,
                audio: &mut state.audio,
            },
            &model_audio,
            Streams {
                video: &mut velocity.video,
                audio: &mut velocity.audio,
            },
            Streams {
                video: &previous.video,
                audio: &previous.audio,
            },
        )
        .map_err(|e| format!("pass {i}: {e}"))?;
        for (stream, clean, after) in [
            ("video", &velocity.video, &state.video),
            ("audio", &velocity.audio, &state.audio),
        ] {
            let len = after.len();
            let expected = values(tensor(fixture, i, stream, "clean", len)?);
            if difference(clean.iter().copied(), expected).exact != len {
                return Err(format!("sampler clean bits mismatch at pass {i}, {stream}"));
            }
            let expected = values(tensor(fixture, i, stream, "after", len)?);
            let d = difference(after.iter().copied(), expected);
            println!(
                "pass {i} {stream} after: {}/{len} exact, max abs diff {:.9e}",
                d.exact, d.max_abs
            );
            if d.exact != len {
                if i == 0 || i == last {
                    return Err(format!("sampler Euler bits mismatch at pass {i}, {stream}"));
                }
                first_after_mismatch.get_or_insert((i, stream));
            }
        }
    }
    if let Some((i, stream)) = first_after_mismatch {
        return Err(format!(
            "sampler history bits mismatch starting at pass {i}, {stream}"
        ));
    }

    // Compare the free run's outputs with the original sampler's independent
    // recording, not with the terminal carried state used for pass checks.
    for (stream, current) in [("video", &mut state.video), ("audio", &mut state.audio)] {
        let first = tensor(fixture, 0, stream, "before", current.len())?;
        load(current, first)?;
    }
    let mut replay = Replay { fixture, pass: 0 };
    let returned = sample(&mut replay, &(), schedule, state)?;
    let mut mismatch = None;
    for ((name, expected), actual) in recorded.into_iter().zip([&returned.video, &returned.audio]) {
        let len = actual.len();
        let d = difference(actual.iter().copied(), values(expected));
        println!(
            "free run vs {name}: {}/{len} exact, max abs diff {:.9e}",
            d.exact, d.max_abs
        );
        if d.exact != len {
            mismatch.get_or_insert(name);
        }
    }
    if let Some(name) = mismatch {
        return Err(format!(
            "sampler free-run output bits mismatch against recorded {name}"
        ));
    }
    println!(
        "matched {} passes and free-run output bit for bit",
        last + 1
    );
    Ok(())
}

fn read_velocity(output: &mut [f32], rounded: &[u8], raw: &[u8]) -> Result<(), &'static str> {
    for ((dest, rounded), raw) in output
        .iter_mut()
        .zip(rounded.chunks_exact(4))
        .zip(raw.chunks_exact(4))
    {
        let rounded = u32::from_le_bytes(rounded.try_into().unwrap());
        let raw = f32::from_le_bytes(raw.try_into().unwrap());
        let bits = raw.to_bits();
        // Round the discarded low bits to nearest; a midpoint increments
        // only when the retained least significant bit is odd.
        let expected = (bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) & 0xffff_0000;
        if !raw.is_finite() || !f32::from_bits(rounded).is_finite() || rounded != expected {
            return Err("sampler velocity is not the BF16 model-exit value");
        }
        *dest = f32::from_bits(rounded);
    }
    Ok(())
}

fn elements(text: &OsString, limit: usize) -> Result<usize, String> {
    text.to_str()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| (1..=limit).contains(n))
        .ok_or_else(|| "invalid stream element count".into())
}

fn run(args: &[OsString]) -> Result<(), String> {
    let [path, digest, passes, video_len, audio_len] = args else {
        return Err(
            "usage: h3-sampler-check TRACE SHA256 4|8 VIDEO_ELEMENTS AUDIO_ELEMENTS".into(),
        );
    };
    let schedule = Schedule::new(match passes.to_str() {
        Some("4") => Passes::Four,
        Some("8") => Passes::Eight,
        _ => return Err("trace passes must be 4 or 8".into()),
    });
    let (video_len, audio_len) = (
        elements(video_len, MAX_ROWS * 96)?,
        elements(audio_len, MAX_ROWS * 32)?,
    );
    let levels = schedule.sampler_video().len();
    let payload = 4 * (levels * 3 + ((levels - 1) * 6 + 1) * (video_len + audio_len));
    let fixture = Snapshot::open_sampler_snapshot(
        Path::new(path),
        digest.to_str().ok_or("invalid trace SHA-256")?,
        FIXTURE_HEADER_BUDGET + payload as u64,
    )
    .map_err(|e| format!("private H3 sampler trace: {e}"))?;
    let sampler_video = floats(&fixture, "sampler_video", &[levels])?;
    for (i, (&actual, &expected)) in sampler_video
        .iter()
        .zip(schedule.sampler_video())
        .enumerate()
    {
        if actual.to_bits() != expected.to_bits() {
            return Err(format!("sampler video sigma mismatch at index {i}"));
        }
    }
    let model_noise = floats(&fixture, "model_noise", &[levels, 2])?;
    for (i, actual) in model_noise.chunks_exact(2).enumerate() {
        if !schedule.matches_model_noise(
            i,
            NoiseLevels {
                video: actual[0],
                audio: actual[1],
            },
        ) {
            return Err(format!("model noise level mismatch at index {i}"));
        }
    }
    verify_trajectory(&fixture, &schedule, video_len, audio_len)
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
    fn trace_replays_rounded_velocity_and_rejects_raw_substitution() {
        let raw = [1.0f32 + 1.0 / 256.0, -1.0 - 3.0 / 256.0, -0.0];
        let rounded = [1.0f32, -1.0 - 1.0 / 64.0, -0.0];
        let bytes = |values: [f32; 3]| {
            values
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        };
        let mut output = [0.0; 3];
        read_velocity(&mut output, &bytes(rounded), &bytes(raw)).unwrap();
        assert_eq!(output.map(f32::to_bits), rounded.map(f32::to_bits));
        assert!(read_velocity(&mut output, &bytes(raw), &bytes(raw)).is_err());
    }
}
