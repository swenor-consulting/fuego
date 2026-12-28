//! Deterministic H3 sampling around one exact velocity-model call per step.

const VIDEO_SHIFT: f64 = 12.0;
const AUDIO_SHIFT: f64 = 3.0;
const AUDIO_CARRY: f32 = (VIDEO_SHIFT / AUDIO_SHIFT) as f32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseLevels {
    pub video: f32,
    pub audio: f32,
}

#[derive(Clone, Copy, Debug)]
pub enum Passes {
    Four,
    Eight,
}

pub struct Schedule {
    passes: Passes,
    levels: [NoiseLevels; 9],
}

impl Schedule {
    pub fn new(passes: Passes) -> Self {
        let count = match passes {
            Passes::Four => 4,
            Passes::Eight => 8,
        };
        let mut levels = [NoiseLevels {
            video: 0.0,
            audio: 0.0,
        }; 9];
        for (i, level) in levels[..count].iter_mut().enumerate() {
            let base = (1000 - 1000 * i / count) as f64 / 1000.0;
            let shift = |s: f64| (s * base / (1.0 + (s - 1.0) * base)) as f32;
            *level = NoiseLevels {
                video: shift(VIDEO_SHIFT),
                audio: shift(AUDIO_SHIFT),
            };
        }
        Self { passes, levels }
    }

    /// Accept only the captured recipe grids, including their terminal zero.
    /// A differently shifted or rounded input is not a supported H3 schedule.
    pub fn from_video_sigmas(sigmas: &[f32]) -> Result<Self, String> {
        let schedule = Self::new(match sigmas.len() {
            5 => Passes::Four,
            9 => Passes::Eight,
            _ => return Err("H3 sampling requires 4 or 8 passes and a terminal sigma".into()),
        });
        for (i, (&given, expected)) in sigmas.iter().zip(schedule.levels()).enumerate() {
            if given != expected.video {
                return Err(format!(
                    "invalid H3 video sigma at index {i}: expected {}, got {given}",
                    expected.video
                ));
            }
        }
        Ok(schedule)
    }

    pub fn check_captured_grid(&self, pairs: &[[f32; 2]]) -> Result<(), String> {
        if pairs.len() != self.levels().len() {
            return Err("H3 captured schedule has a different pass count".into());
        }
        for (i, (&[video, audio], expected)) in pairs.iter().zip(self.levels()).enumerate() {
            // The original maps video to audio in FP32, not from the unshifted
            // schedule in FP64. The video bits and terminal zero must match.
            if video != expected.video
                || !audio.is_finite()
                || (audio - expected.audio).abs() > 5e-7
                || (expected.audio == 0.0 && audio != 0.0)
            {
                return Err(format!("sampler noise level mismatch at index {i}"));
            }
        }
        Ok(())
    }

    pub fn levels(&self) -> &[NoiseLevels] {
        let end = match self.passes {
            Passes::Four => 5,
            Passes::Eight => 9,
        };
        &self.levels[..end]
    }
}

#[derive(Debug, PartialEq)]
pub struct Streams<T> {
    pub video: T,
    pub audio: T,
}

/// The exact denoiser fills both velocity buffers in the input order, using
/// the model's `clean − noise` sign. Prepared conditioning is reused unchanged.
/// The backend owns shape checks and the BF16 entry and exit casts; the
/// sampler receives the rounded model velocity as FP32.
pub trait Step {
    type Conditioning: ?Sized;

    fn predict(
        &mut self,
        latents: Streams<&[f32]>,
        conditioning: &Self::Conditioning,
        noise: NoiseLevels,
        velocities: Streams<&mut [f32]>,
    ) -> Result<(), String>;
}

/// Start from unit noise, consume the input storage, and return the final FP32
/// latents. A failed model call or nonfinite state returns no partial latents.
pub fn sample<S: Step>(
    step: &mut S,
    conditioning: &S::Conditioning,
    schedule: &Schedule,
    state: Streams<Vec<f32>>,
) -> Result<Streams<Vec<f32>>, String> {
    sample_observed(step, conditioning, schedule, state, |_, _, _, _| Ok(()))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SampleTap {
    Velocity,
    Latent,
}

/// Observe the rounded sampler velocity before it is reused for history, and
/// the FP32 carried state after the update. Final audio is in original coordinates.
pub fn sample_observed<S: Step>(
    step: &mut S,
    conditioning: &S::Conditioning,
    schedule: &Schedule,
    mut state: Streams<Vec<f32>>,
    mut observe: impl FnMut(usize, NoiseLevels, SampleTap, Streams<&[f32]>) -> Result<(), String>,
) -> Result<Streams<Vec<f32>>, String> {
    if state.video.is_empty() || state.audio.is_empty() {
        return Err("H3 sampling requires nonempty video and audio latents".into());
    }
    if !state
        .video
        .iter()
        .chain(&state.audio)
        .all(|x| x.is_finite())
    {
        return Err("nonfinite H3 input latent".into());
    }
    let buffer_pair = || Streams {
        video: vec![0.0; state.video.len()],
        audio: vec![0.0; state.audio.len()],
    };
    let mut velocity = buffer_pair();
    let mut previous = buffer_pair();
    let mut audio_input = vec![0.0; state.audio.len()];
    let levels = schedule.levels();
    for (i, pair) in levels.windows(2).enumerate() {
        let [now, next] = [pair[0], pair[1]];
        // Both samplers advance on video sigma. Only this view of the carried
        // audio state uses the audio trajectory's original coordinate.
        let input_ratio = now.audio / now.video;
        for (input, &carried) in audio_input.iter_mut().zip(&state.audio) {
            *input = carried * input_ratio;
        }
        step.predict(
            Streams {
                video: &state.video,
                audio: &audio_input,
            },
            conditioning,
            now,
            Streams {
                video: &mut velocity.video,
                audio: &mut velocity.audio,
            },
        )
        .map_err(|e| format!("H3 denoiser pass {}: {e}", i + 1))?;
        observe(
            i + 1,
            now,
            SampleTap::Velocity,
            Streams {
                video: &velocity.video,
                audio: &velocity.audio,
            },
        )?;
        let prior = i.checked_sub(1).map(|p| levels[p].video);
        let update = Update::new(prior, now.video, next.video);
        if !advance(
            update,
            &mut state.video,
            None,
            now.video,
            &mut velocity.video,
            &previous.video,
        ) {
            return Err(format!("nonfinite H3 video estimate in pass {}", i + 1));
        }
        if !advance(
            update,
            &mut state.audio,
            Some(&audio_input),
            now.audio,
            &mut velocity.audio,
            &previous.audio,
        ) {
            return Err(format!("nonfinite H3 audio estimate in pass {}", i + 1));
        }
        observe(
            i + 1,
            now,
            SampleTap::Latent,
            Streams {
                video: &state.video,
                audio: &state.audio,
            },
        )?;
        // Only estimates survive into the next iteration. Recycle the two
        // allocations rather than copying the previous denoised tensors.
        if next.video != 0.0 {
            std::mem::swap(&mut previous, &mut velocity);
        }
    }
    Ok(state)
}

#[derive(Clone, Copy)]
enum Update {
    First {
        sigma: f32,
        delta: f32,
    },
    History {
        step: f32,
        decay: f32,
        current: f32,
        prior: f32,
    },
    Finish,
}

impl Update {
    fn new(previous: Option<f32>, sigma: f32, next: f32) -> Self {
        if next == 0.0 {
            return Self::Finish;
        }
        if let Some(previous) = previous {
            let log_sigma = sigma.ln();
            let step = log_sigma - next.ln();
            let spacing = (log_sigma - previous.ln()) / step;
            let phi1 = (-step).exp_m1() / -step;
            let phi2 = (phi1 - 1.0) / -step;
            let prior = phi2 / spacing;
            Self::History {
                step,
                decay: (-step).exp(),
                current: phi1 - prior,
                prior,
            }
        } else {
            Self::First {
                sigma,
                delta: next - sigma,
            }
        }
    }

    fn apply(self, x: f32, clean: f32, previous: f32) -> f32 {
        match self {
            Self::First { sigma, delta } => x + (x - clean) / sigma * delta,
            Self::History {
                step,
                decay,
                current,
                prior,
            } => decay * x + step * (current * clean + prior * previous),
            Self::Finish => clean,
        }
    }
}

fn advance(
    update: Update,
    state: &mut [f32],
    audio_input: Option<&[f32]>,
    sigma: f32,
    velocity: &mut [f32],
    previous: &[f32],
) -> bool {
    for (i, ((x, u), &old)) in state.iter_mut().zip(velocity).zip(previous).enumerate() {
        let input = audio_input.map_or(*x, |a| a[i]);
        let clean = input + sigma * *u;
        // The last update assigns the estimate directly. For audio, this is
        // the uncarried estimate, avoiding a redundant multiply/divide by 4.
        let estimate = if audio_input.is_some() && !matches!(update, Update::Finish) {
            AUDIO_CARRY * clean
        } else {
            clean
        };
        let next = update.apply(*x, estimate, old);
        if !estimate.is_finite() || !next.is_finite() {
            return false;
        }
        *u = estimate;
        *x = next;
    }
    true
}

#[cfg(test)]
mod tests;
