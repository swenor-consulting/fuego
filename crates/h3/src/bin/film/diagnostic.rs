use super::{f32_values, write_output, Input, FIXTURE_HEADER_BUDGET};
use fuego_h3::sampler::{NoiseLevels, SampleTap, Schedule, Step, Streams};
use std::{fs, path::Path};

pub(super) const USAGE: &str = "usage: h3-film STEP_ROOT STEP_SHA256 INPUT SHA256 OUTPUT BUDGET_MIB TEXT_KINDS KEYFRAME_PIXELS [--trace NEW_DIR | --replay-model-input REFERENCE_BEFORE SHA256 (OUTPUT is a new directory)]";

pub(super) fn write_pass(
    dir: &Path,
    shape: &Streams<&[usize]>,
    pass: usize,
    noise: NoiseLevels,
    tap: SampleTap,
    streams: Streams<&[f32]>,
) -> Result<(), String> {
    let label = match tap {
        SampleTap::Velocity => "velocity",
        SampleTap::Latent => "latent",
    };
    if streams
        .video
        .iter()
        .chain(streams.audio)
        .any(|x| !x.is_finite())
    {
        return Err(format!("nonfinite H3 diagnostic {label} in pass {pass}"));
    }
    write_output(
        &dir.join(format!("step-{pass:02}-{label}.safetensors")),
        shape,
        streams,
        tap,
    )?;
    println!(
        "film_diag pass={pass} {label} sigma_video={:08x} sigma_audio={:08x}",
        noise.video.to_bits(),
        noise.audio.to_bits()
    );
    Ok(())
}

pub(super) fn replay_budget(
    path: &Path,
    model_bytes: usize,
    schedule: &Schedule,
) -> Result<u64, String> {
    let levels = schedule.levels().len() as u64;
    let payload = (levels - 1) * model_bytes as u64 + levels * 8;
    let file = fs::metadata(path).map_err(|e| format!("private H3 replay input: {}", e.kind()))?;
    if !file.is_file() || file.len() > payload + FIXTURE_HEADER_BUDGET {
        return Err("invalid private H3 replay file or byte limit".into());
    }
    // Snapshot with header, decoded input and velocity, all live during replay.
    Ok(payload + 2 * FIXTURE_HEADER_BUDGET + 2 * model_bytes as u64)
}

pub(super) struct Replay {
    fixture: Input,
    grid: Vec<[f32; 2]>,
}

impl Replay {
    pub(super) fn open(
        path: &Path,
        sha: &str,
        limit: u64,
        shape: &Streams<&[usize]>,
        schedule: &Schedule,
    ) -> Result<Self, String> {
        let fixture = Input::open_snapshot(path, sha, limit)
            .map_err(|_| "invalid private H3 replay file or SHA256 mismatch")?;
        let len = schedule.levels().len();
        let values = fixture.tensor("schedule", "F32", &[len, 2])?;
        let grid = values
            .chunks_exact(8)
            .map(|pair| {
                [
                    f32::from_le_bytes(pair[..4].try_into().unwrap()),
                    f32::from_le_bytes(pair[4..].try_into().unwrap()),
                ]
            })
            .collect::<Vec<_>>();
        schedule.check_captured_grid(&grid)?;
        let replay = Self { fixture, grid };
        if replay.fixture.names().count() != 1 + 2 * (len - 1) {
            return Err(
                "H3 replay requires exactly one input pair per pass and its schedule".into(),
            );
        }
        for pass in 1..len {
            let input = replay.model_input(pass, shape)?;
            if f32_values(input.video)
                .chain(f32_values(input.audio))
                .any(|x| !x.is_finite())
            {
                return Err(format!("nonfinite H3 replay model input in pass {pass}"));
            }
        }
        Ok(replay)
    }

    pub(super) fn model_input(
        &self,
        pass: usize,
        shape: &Streams<&[usize]>,
    ) -> Result<Streams<&[u8]>, String> {
        Ok(Streams {
            video: self
                .fixture
                .tensor(&format!("step.{pass}.video.before"), "F32", shape.video)?,
            audio: self
                .fixture
                .tensor(&format!("step.{pass}.audio.before"), "F32", shape.audio)?,
        })
    }

    pub(super) fn run<S: Step<Conditioning = ()>>(
        &self,
        step: &mut S,
        shape: &Streams<&[usize]>,
        dir: &Path,
    ) -> Result<(), String> {
        self.predict(step, shape, |pass, noise, values| {
            write_pass(dir, shape, pass, noise, SampleTap::Velocity, values)
        })
    }

    fn predict<S: Step<Conditioning = ()>>(
        &self,
        step: &mut S,
        shape: &Streams<&[usize]>,
        mut emit: impl FnMut(usize, NoiseLevels, Streams<&[f32]>) -> Result<(), String>,
    ) -> Result<(), String> {
        let first = self.model_input(1, shape)?;
        let mut input = Streams {
            video: vec![0.0; first.video.len() / 4],
            audio: vec![0.0; first.audio.len() / 4],
        };
        let mut velocity = Streams {
            video: vec![0.0; input.video.len()],
            audio: vec![0.0; input.audio.len()],
        };
        for (i, &[video, audio]) in self.grid[..self.grid.len() - 1].iter().enumerate() {
            let pass = i + 1;
            let captured = self.model_input(pass, shape)?;
            for (dst, src) in [
                (&mut input.video, captured.video),
                (&mut input.audio, captured.audio),
            ] {
                for (value, captured) in dst.iter_mut().zip(f32_values(src)) {
                    *value = captured;
                }
            }
            let noise = NoiseLevels { video, audio };
            step.predict(
                Streams {
                    video: &input.video,
                    audio: &input.audio,
                },
                &(),
                noise,
                Streams {
                    video: &mut velocity.video,
                    audio: &mut velocity.audio,
                },
            )
            .map_err(|e| format!("H3 replay pass {pass}: {e}"))?;
            emit(
                pass,
                noise,
                Streams {
                    video: &velocity.video,
                    audio: &velocity.audio,
                },
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "diagnostic/tests.rs"]
mod tests;
