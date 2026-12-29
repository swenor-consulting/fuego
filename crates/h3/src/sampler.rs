//! Deterministic H3 sampling around one exact velocity-model call per step.

const AUDIO_RETURN_SCALE: f32 = 0.25;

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

// Measured F32 bits from independent original-only four- and eight-pass
// operator captures. The sampler advances both streams on its video grid;
// the denoiser sees separately rounded video and audio conditioning levels.
const FOUR_SAMPLER_VIDEO: [f32; 5] = [
    f32::from_bits(0x3f800000),
    f32::from_bits(0x3f7914c2),
    f32::from_bits(0x3f6c4ec5),
    f32::from_bits(0x3f4ccccd),
    0.0,
];
const EIGHT_SAMPLER_VIDEO: [f32; 9] = [
    f32::from_bits(0x3f800000),
    f32::from_bits(0x3f7cfcfd),
    f32::from_bits(0x3f7914c2),
    f32::from_bits(0x3f73cf3d),
    f32::from_bits(0x3f6c4ec5),
    f32::from_bits(0x3f60c7ce),
    f32::from_bits(0x3f4ccccd),
    f32::from_bits(0x3f21af28),
    0.0,
];
const FOUR_MODEL_NOISE: [NoiseLevels; 5] = [
    noise(0x3f800000, 0x3f800000),
    noise(0x3f7914c2, 0x3f666665),
    noise(0x3f6c4ec5, 0x3f3fffff),
    noise(0x3f4ccccd, 0x3f000001),
    noise(0, 0),
];
const EIGHT_MODEL_NOISE: [NoiseLevels; 9] = [
    noise(0x3f800000, 0x3f800000),
    noise(0x3f7cfcfe, 0x3f745d1c),
    noise(0x3f7914c2, 0x3f666665),
    noise(0x3f73cf3e, 0x3f55555a),
    noise(0x3f6c4ec5, 0x3f3fffff),
    noise(0x3f60c7cf, 0x3f24924a),
    noise(0x3f4ccccd, 0x3f000001),
    noise(0x3f21af28, 0x3e999998),
    noise(0, 0),
];

const fn noise(video: u32, audio: u32) -> NoiseLevels {
    NoiseLevels {
        video: f32::from_bits(video),
        audio: f32::from_bits(audio),
    }
}

// Measured FP32 factors from the original GPU for interior passes, in order
// (state weight, step, current clean weight, previous clean weight).
// Recomputing on the CPU changes bits in the transcendental results and
// consequently in the state update.
const FOUR_HISTORY: [History; 2] = [
    history_bits(0x3f72df2d, 0x3d57a0f8, 0x3ff5870a, 0xbf71ad3a),
    history_bits(0x3f5dddde, 0x3e128906, 0x400e9ca9, 0xbfa5f5f1),
];
const EIGHT_HISTORY: [History; 6] = [
    history_bits(0x3f7c0bdd, 0x3c7f023f, 0x3fd2befc, 0xbf27795a),
    history_bits(0x3f7a94fe, 0x3caf3c9b, 0x3fd5f9b5, 0xbf2eab63),
    history_bits(0x3f781f82, 0x3d0002ab, 0x3fda8ee5, 0xbf39134a),
    history_bits(0x3f73831e, 0x3d4cd7bc, 0x3fe19436, 0xbf49742e),
    history_bits(0x3f693e95, 0x3dbea62e, 0x3fedbdd4, 0xbf67098e),
    history_bits(0x3f4a1af2, 0x3e720feb, 0x40043723, 0xbf966f4f),
];

const fn history_bits(state: u32, step: u32, current: u32, prior: u32) -> History {
    History {
        state: f32::from_bits(state),
        step: f32::from_bits(step),
        current: f32::from_bits(current),
        prior: f32::from_bits(prior),
    }
}

pub struct Schedule {
    sampler_video: &'static [f32],
    model_noise: &'static [NoiseLevels],
    history: &'static [History],
}

impl Schedule {
    pub fn new(passes: Passes) -> Self {
        let (sampler_video, model_noise, history): (&[f32], &[NoiseLevels], &[History]) =
            match passes {
                Passes::Four => (&FOUR_SAMPLER_VIDEO, &FOUR_MODEL_NOISE, &FOUR_HISTORY),
                Passes::Eight => (&EIGHT_SAMPLER_VIDEO, &EIGHT_MODEL_NOISE, &EIGHT_HISTORY),
            };
        Self {
            sampler_video,
            model_noise,
            history,
        }
    }

    /// Accept only the captured sampler video grid, including its positive
    /// terminal zero. Model conditioning values are not accepted here.
    pub fn from_video_sigmas(sigmas: &[f32]) -> Result<Self, String> {
        let schedule = Self::new(match sigmas.len() {
            5 => Passes::Four,
            9 => Passes::Eight,
            _ => return Err("H3 sampling requires 4 or 8 passes and a terminal sigma".into()),
        });
        for (i, (&given, &expected)) in sigmas.iter().zip(schedule.sampler_video()).enumerate() {
            if given.to_bits() != expected.to_bits() {
                return Err(format!(
                    "invalid H3 video sigma at index {i}: expected {expected}, got {given}"
                ));
            }
        }
        Ok(schedule)
    }

    pub fn matches_model_noise(&self, index: usize, actual: NoiseLevels) -> bool {
        self.model_noise().get(index).is_some_and(|expected| {
            actual.video.to_bits() == expected.video.to_bits()
                && actual.audio.to_bits() == expected.audio.to_bits()
        })
    }

    pub fn sampler_video(&self) -> &[f32] {
        self.sampler_video
    }

    pub fn model_noise(&self) -> &[NoiseLevels] {
        self.model_noise
    }

    pub fn pass(&self, index: usize) -> Option<Pass> {
        let pair = self.sampler_video.get(index..)?.windows(2).next()?;
        let (sigma, next) = (pair[0], pair[1]);
        let update = match index.checked_sub(1).and_then(|i| self.history.get(i)) {
            Some(&factors) => Update::History(factors),
            // Retain the divide and multiply at terminal zero: assigning
            // clean would change the last bits of some elements.
            None => Update::Euler {
                sigma,
                delta: next - sigma,
            },
        };
        Some(Pass {
            sigma,
            noise: self.model_noise[index],
            update,
        })
    }
}

#[derive(Debug, PartialEq)]
pub struct Streams<T> {
    pub video: T,
    pub audio: T,
}

/// FP32 sampler state and the audio input after BF16 scaling, widened to FP32.
pub struct StepInput<'a> {
    pub carried: Streams<&'a [f32]>,
    model_audio: &'a [f32],
}

impl<'a> StepInput<'a> {
    /// The backend casts video to BF16 at entry. Audio is already rounded.
    pub fn model_latents(&self) -> Streams<&'a [f32]> {
        Streams {
            video: self.carried.video,
            audio: self.model_audio,
        }
    }
}

/// BF16 round-to-nearest-even, widened back to FP32 without a second rounding.
pub fn round_model_input(value: f32) -> f32 {
    f32::from_bits(u32::from(crate::layout::bf16(value)) << 16)
}

pub struct Pass {
    sigma: f32,
    noise: NoiseLevels,
    update: Update,
}

impl Pass {
    pub fn noise(&self) -> NoiseLevels {
        self.noise
    }

    /// Prepare audio model inputs, leaving the destination unchanged on a length mismatch.
    pub fn prepare_audio(&self, carried: &[f32], model_input: &mut [f32]) -> Result<(), String> {
        if carried.len() != model_input.len() {
            return Err(format!(
                "H3 audio source length mismatch: expected {}, found {}",
                model_input.len(),
                carried.len()
            ));
        }
        let scale = round_model_input(self.noise.audio / self.noise.video);
        for (input, &x) in model_input.iter_mut().zip(carried) {
            *input = round_model_input(round_model_input(x) * scale);
        }
        Ok(())
    }

    /// Advance the carried FP32 state and replace each velocity with its
    /// clean estimate for the next update's history. A length mismatch leaves
    /// both state and velocity buffers unchanged.
    pub fn advance(
        &self,
        state: Streams<&mut [f32]>,
        model_audio: &[f32],
        velocity: Streams<&mut [f32]>,
        previous: Streams<&[f32]>,
    ) -> Result<(), String> {
        let video = state.video.len();
        let audio = state.audio.len();
        for (slice, expected, actual) in [
            ("video velocity", video, velocity.video.len()),
            ("video previous estimate", video, previous.video.len()),
            ("audio velocity", audio, velocity.audio.len()),
            ("audio previous estimate", audio, previous.audio.len()),
            ("prepared audio", audio, model_audio.len()),
        ] {
            if actual != expected {
                return Err(format!(
                    "H3 {slice} length mismatch: expected {expected}, found {actual}"
                ));
            }
        }

        let sigma = self.sigma;
        if !advance(
            self.update,
            state.video,
            velocity.video,
            previous.video,
            |x, u, _| x + sigma * u,
        ) {
            return Err("nonfinite H3 video estimate".into());
        }
        let audio_velocity_scale = round_model_input(1.0 + 3.0 * self.noise.audio);
        if !advance(
            self.update,
            state.audio,
            velocity.audio,
            previous.audio,
            |x, u, i| {
                // Convert the signed model velocity to the carried coordinate
                // in BF16: round each product, then round the sum before widening.
                let p1 = round_model_input(-3.0 * model_audio[i]);
                let p2 = round_model_input(audio_velocity_scale * -u);
                let carried_velocity = round_model_input(p1 + p2);
                x - carried_velocity * sigma
            },
        ) {
            return Err("nonfinite H3 audio estimate".into());
        }
        Ok(())
    }
}

/// The denoiser fills both velocity buffers in input order with BF16-rounded
/// `clean − noise` widened to FP32. Prepared conditioning is reused unchanged.
pub trait Step {
    type Conditioning: ?Sized;

    fn predict(
        &mut self,
        input: StepInput<'_>,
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
    mut state: Streams<Vec<f32>>,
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
    let mut model_audio = vec![0.0; state.audio.len()];
    let passes = schedule.sampler_video().len() - 1;
    for i in 0..passes {
        let pass = schedule.pass(i).unwrap();
        pass.prepare_audio(&state.audio, &mut model_audio)?;
        step.predict(
            StepInput {
                carried: Streams {
                    video: &state.video,
                    audio: &state.audio,
                },
                model_audio: &model_audio,
            },
            conditioning,
            pass.noise(),
            Streams {
                video: &mut velocity.video,
                audio: &mut velocity.audio,
            },
        )
        .map_err(|e| format!("H3 denoiser pass {}: {e}", i + 1))?;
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
        .map_err(|e| format!("{e} in pass {}", i + 1))?;
        std::mem::swap(&mut previous, &mut velocity);
    }
    // Return audio from the carried coordinate to its original coordinate.
    for audio in &mut state.audio {
        *audio *= AUDIO_RETURN_SCALE;
    }
    Ok(state)
}

#[derive(Clone, Copy)]
struct History {
    state: f32,
    step: f32,
    current: f32,
    prior: f32,
}

#[derive(Clone, Copy)]
enum Update {
    Euler { sigma: f32, delta: f32 },
    History(History),
}

impl Update {
    fn apply(self, x: f32, clean: f32, previous: f32) -> f32 {
        match self {
            Self::Euler { sigma, delta } => x + (x - clean) / sigma * delta,
            Self::History(factors) => {
                // Keep each FP32 operation separate: sum the two clean
                // products before multiplying by the step. No fused multiply-add.
                let carried = factors.state * x;
                let current = factors.current * clean;
                let prior = factors.prior * previous;
                let correction = factors.step * (current + prior);
                carried + correction
            }
        }
    }
}

fn advance(
    update: Update,
    state: &mut [f32],
    velocity: &mut [f32],
    previous: &[f32],
    clean: impl Fn(f32, f32, usize) -> f32,
) -> bool {
    for (i, ((x, u), &old)) in state.iter_mut().zip(velocity).zip(previous).enumerate() {
        let estimate = clean(*x, *u, i);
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
