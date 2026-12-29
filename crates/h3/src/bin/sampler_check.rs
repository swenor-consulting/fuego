use fuego_h3::{
    fixture::{Fixture, FIXTURE_HEADER_BUDGET, MAX_ROWS},
    sampler::{
        round_model_input, sample, AudioInputScale, NoiseLevels, Passes, Schedule, Step, StepInput,
        Streams,
    },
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

fn trajectory_tensor(
    fixture: &Snapshot,
    i: usize,
    stream: &str,
    phase: &str,
    elements: usize,
) -> Result<Vec<f32>, String> {
    floats(fixture, &format!("step.{i}.{stream}.{phase}"), &[elements])
}

struct Trace {
    fixture: Snapshot,
    pass: usize,
    worst: f32,
}

impl Trace {
    fn compare(
        &mut self,
        pass: usize,
        stream: &str,
        phase: &str,
        actual: &[f32],
    ) -> Result<(), String> {
        let expected = self.fixture.tensor(
            &format!("step.{pass}.{stream}.{phase}"),
            "F32",
            &[actual.len()],
        )?;
        for (&a, bytes) in actual.iter().zip(expected.chunks_exact(4)) {
            let b = f32::from_le_bytes(bytes.try_into().unwrap());
            let ratio = (a - b).abs() / (1e-5 + 2e-5 * b.abs());
            if !ratio.is_finite() || ratio > 1.0 {
                return Err(format!(
                    "sampler trace mismatch: pass {pass}, {stream} {phase}"
                ));
            }
            self.worst = self.worst.max(ratio);
        }
        Ok(())
    }
}

fn check_model_input(
    carried: &[u8],
    model_input: &[u8],
    project: impl Fn(f32) -> f32,
) -> Result<(), &'static str> {
    for (before, received) in carried.chunks_exact(4).zip(model_input.chunks_exact(4)) {
        let before = f32::from_le_bytes(before.try_into().unwrap());
        let received = f32::from_le_bytes(received.try_into().unwrap());
        if !before.is_finite()
            || !received.is_finite()
            || project(before).to_bits() != received.to_bits()
        {
            return Err("model input bits do not match the BF16 projection of recorded before");
        }
    }
    Ok(())
}

impl Step for Trace {
    type Conditioning = ();

    fn predict(
        &mut self,
        input: StepInput<'_>,
        _: &(),
        noise: NoiseLevels,
        velocities: Streams<&mut [f32]>,
    ) -> Result<(), String> {
        let scale = AudioInputScale::new(noise);
        for (stream, actual, output) in [
            ("video", input.carried.video, velocities.video),
            ("audio", input.carried.audio, velocities.audio),
        ] {
            self.compare(self.pass, stream, "before", actual)?;
            if self.pass != 0 {
                self.compare(self.pass - 1, stream, "after", actual)?;
            }
            let prefix = format!("step.{}.{stream}.", self.pass);
            let shape = [actual.len()];
            let before = self
                .fixture
                .tensor(&format!("{prefix}before"), "F32", &shape)?;
            let received = self
                .fixture
                .tensor(&format!("{prefix}model_input"), "F32", &shape)?;
            let model_input = if stream == "video" {
                check_model_input(before, received, round_model_input)
            } else {
                check_model_input(before, received, |x| scale.apply(x))
            };
            model_input.map_err(|e| format!("sampler trace pass {}, {stream}: {e}", self.pass))?;
            let name = format!("step.{}.{stream}.velocity", self.pass);
            let rounded = self.fixture.tensor(&name, "F32", &[output.len()])?;
            let raw = self
                .fixture
                .tensor(&(name + "_raw"), "F32", &[output.len()])?;
            read_velocity(output, rounded, raw)
                .map_err(|e| format!("sampler trace pass {}, {stream}: {e}", self.pass))?;
        }
        self.pass += 1;
        Ok(())
    }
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
    let payload = 4 * (levels * 3 + (levels - 1) * 5 * (video_len + audio_len));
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
    let state = Streams {
        video: trajectory_tensor(&fixture, 0, "video", "before", video_len)?,
        audio: trajectory_tensor(&fixture, 0, "audio", "before", audio_len)?,
    };
    let mut trace = Trace {
        fixture,
        pass: 0,
        worst: 0.0,
    };
    let last = levels - 2;
    let result = sample(&mut trace, &(), &schedule, state)?;
    trace.compare(last, "video", "after", &result.video)?;
    trace.compare(last, "audio", "after", &result.audio)?;
    println!(
        "matched {} passes; worst tolerance fraction {:.6}",
        trace.pass, trace.worst
    );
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
