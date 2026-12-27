use fuego_h3::{
    fixture::{Fixture, FIXTURE_HEADER_BUDGET, MAX_ROWS},
    sampler::{sample, NoiseLevels, Passes, Schedule, Step, Streams},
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

impl Step for Trace {
    type Conditioning = ();

    fn predict(
        &mut self,
        latents: Streams<&[f32]>,
        _: &(),
        _: NoiseLevels,
        velocities: Streams<&mut [f32]>,
    ) -> Result<(), String> {
        for (stream, actual, output) in [
            ("video", latents.video, velocities.video),
            ("audio", latents.audio, velocities.audio),
        ] {
            self.compare(self.pass, stream, "before", actual)?;
            if self.pass != 0 {
                self.compare(self.pass - 1, stream, "after", actual)?;
            }
            let name = format!("step.{}.{stream}.velocity", self.pass);
            let bytes = self.fixture.tensor(&name, "F32", &[output.len()])?;
            for (dest, bytes) in output.iter_mut().zip(bytes.chunks_exact(4)) {
                *dest = f32::from_le_bytes(bytes.try_into().unwrap());
            }
        }
        self.pass += 1;
        Ok(())
    }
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
    let levels = schedule.levels();
    let payload = 4 * (levels.len() * 2 + (levels.len() - 1) * 3 * (video_len + audio_len));
    let fixture = Snapshot::open_snapshot(
        Path::new(path),
        digest.to_str().ok_or("invalid trace SHA-256")?,
        FIXTURE_HEADER_BUDGET + payload as u64,
    )
    .map_err(|e| format!("private H3 sampler trace: {e}"))?;
    let captured = floats(&fixture, "schedule", &[levels.len(), 2])?;
    for (i, (actual, expected)) in captured.chunks_exact(2).zip(levels).enumerate() {
        // The reference maps video to audio in FP32; the live recipe maps both
        // from the unshifted sigma in FP64 before rounding once.
        if actual[0] != expected.video
            || !actual[1].is_finite()
            || (actual[1] - expected.audio).abs() > 5e-7
            || (expected.audio == 0.0 && actual[1] != 0.0)
        {
            return Err(format!("sampler noise level mismatch at index {i}"));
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
    let last = levels.len() - 2;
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
