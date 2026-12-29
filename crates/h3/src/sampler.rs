//! Deterministic H3 sampling around one exact velocity-model call per step.

const AUDIO_CARRY: f32 = 4.0;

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

pub struct Schedule {
    sampler_video: &'static [f32],
    model_noise: &'static [NoiseLevels],
}

impl Schedule {
    pub fn new(passes: Passes) -> Self {
        let (sampler_video, model_noise): (&[f32], &[NoiseLevels]) = match passes {
            Passes::Four => (&FOUR_SAMPLER_VIDEO, &FOUR_MODEL_NOISE),
            Passes::Eight => (&EIGHT_SAMPLER_VIDEO, &EIGHT_MODEL_NOISE),
        };
        Self {
            sampler_video,
            model_noise,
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

pub struct AudioInputScale(f32);

impl AudioInputScale {
    pub fn new(noise: NoiseLevels) -> Self {
        Self(round_model_input(noise.audio / noise.video))
    }

    pub fn apply(&self, carried: f32) -> f32 {
        round_model_input(round_model_input(carried) * self.0)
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
    let mut audio_input = vec![0.0; state.audio.len()];
    let mut model_audio = vec![0.0; state.audio.len()];
    let sampler_video = schedule.sampler_video();
    let model_noise = schedule.model_noise();
    for (i, pair) in sampler_video.windows(2).enumerate() {
        let [sigma, next] = [pair[0], pair[1]];
        let now = model_noise[i];
        // Both streams advance on sampler video sigma. The unrounded audio
        // view below is for update arithmetic, not model input.
        let input_ratio = now.audio / now.video;
        let scale = AudioInputScale::new(now);
        for ((input, model), &carried) in audio_input
            .iter_mut()
            .zip(&mut model_audio)
            .zip(&state.audio)
        {
            *input = carried * input_ratio;
            *model = scale.apply(carried);
        }
        step.predict(
            StepInput {
                carried: Streams {
                    video: &state.video,
                    audio: &state.audio,
                },
                model_audio: &model_audio,
            },
            conditioning,
            now,
            Streams {
                video: &mut velocity.video,
                audio: &mut velocity.audio,
            },
        )
        .map_err(|e| format!("H3 denoiser pass {}: {e}", i + 1))?;
        let prior = i.checked_sub(1).map(|p| sampler_video[p]);
        let update = Update::new(prior, sigma, next);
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
        // Only estimates survive into the next iteration. Recycle the two
        // allocations rather than copying the previous denoised tensors.
        if next != 0.0 {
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
