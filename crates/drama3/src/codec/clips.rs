//! Voice clips to codes on a thread and CUDA stream of their own, beside the engine and the decoder.

use super::{bf16::{Bf16Encoder, SglangSamples}, encoder::Encoder, Clip, CodecFile, ops, FRAME_SAMPLES, MAX_CLIP_SECONDS, SAMPLE_RATE};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

/// Codes of a clip, one row per started frame.
pub type ClipCodes = Vec<[u16; 10]>;

type Done = Box<dyn FnOnce(Result<ClipCodes, String>) + Send>;

/// How clips become codes. The samples of a clip and the encoder belong to one mode, and each refuses the other's.
#[derive(Clone)]
pub enum ClipMode {
    /// Float32, the codes `Codec::encode` gives.
    Exact,
    /// The codes SGLang-Omni 4370faa gives as it serves, which computes in BF16.
    Sglang(Arc<SglangSamples>),
}

/// Samples of a clip for a `ClipEncoder`. Those for SGLang's mode come from `ClipMode::samples` alone.
#[derive(Clone)]
pub struct ClipSamples { samples: Vec<f32>, as_sglang: bool }

impl ClipMode {
    /// The exact mode, or SGLang's with the directory that `scripts/build_bf16_encoder.sh` writes.
    pub fn open(bf16_encoder: Option<&Path>) -> Result<Self, String> {
        Ok(match bf16_encoder {
            Some(library) => Self::Sglang(Arc::new(SglangSamples::open(library)?)),
            None => Self::Exact,
        })
    }

    /// For records and messages.
    pub fn name(&self) -> &'static str {
        if self.is_exact() { "exact" } else { "sglang-omni-4370faa-bf16" }
    }

    pub fn is_exact(&self) -> bool {
        matches!(self, Self::Exact)
    }

    /// Fails for a clip that the mode does not take.
    pub fn samples(&self, clip: &Clip) -> Result<ClipSamples, String> {
        Ok(match self {
            Self::Exact => ClipSamples::exact(clip.to_mono_44k()),
            Self::Sglang(maker) => ClipSamples { samples: maker.of(clip)?, as_sglang: true },
        })
    }

    /// How many frames of codes the clip gives, without the work of making its samples.
    pub fn frames(&self, clip: &Clip) -> usize {
        let samples = match self {
            Self::Exact => clip.len_44k(),
            Self::Sglang(maker) => maker.length(clip),
        };
        samples.div_ceil(FRAME_SAMPLES)
    }
}

impl ClipSamples {
    /// Samples for the exact mode as they are, as `Codec::encode` takes them.
    pub fn exact(samples: Vec<f32>) -> Self {
        Self { samples, as_sglang: false }
    }
}

impl std::ops::Deref for ClipSamples {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.samples
    }
}

/// Encodes clips one after another in the order they come. It keeps about
/// 240 MB of buffers for clips of `MAX_CLIP_SECONDS` besides the weights, and more after a longer clip.
///
/// - Start it after `Drama3Batch::new`: while that captures its passes, no other thread may use CUDA.
/// - Any number of clips can wait; the caller sets a limit if there should be one.
/// - Dropping it drops the clips that have not begun, without calling their functions, and waits for the one that
///   has. The function of that one still runs, so the caller must not hold a lock it needs.
/// - It must not be dropped by a function passed to `encode`: the thread would wait for itself.
pub struct ClipEncoder { as_sglang: bool, clips: Option<Sender<(Vec<f32>, Done)>>, stop: Arc<AtomicBool>, worker: Option<JoinHandle<()>> }

impl ClipEncoder {
    /// Loads the encoder from the directory that `Codec::load` takes, with room for clips of
    /// `MAX_CLIP_SECONDS`. A longer one takes more memory once, for which the engine may have to wait.
    /// If anything the mode needs is missing or of another version, this fails; it never takes the other mode.
    pub fn start(path: &str, mode: &ClipMode) -> Result<Self, String> {
        Self::start_with(&CodecFile::open(path)?, mode)
    }

    pub fn start_with(file: &CodecFile, mode: &ClipMode) -> Result<Self, String> {
        let gpu = ops::Gpu::new()?;
        if let ClipMode::Sglang(samples) = mode {
            let mut encoder = Bf16Encoder::load(&file.0, samples.dir(), gpu)?;
            return Self::run(true, move |samples| encoder.encode(samples));
        }
        let mut encoder = Encoder::load(&file.0)?;
        encoder.reserve(&gpu, (MAX_CLIP_SECONDS * SAMPLE_RATE as usize).div_ceil(FRAME_SAMPLES))?;
        gpu.wait()?;
        Self::run(false, move |samples| encoder.encode(&gpu, samples, &mut None))
    }

    fn run(as_sglang: bool, mut encode: impl FnMut(&[f32]) -> Result<ClipCodes, String> + Send + 'static) -> Result<Self, String> {
        let (clips, next) = channel::<(Vec<f32>, Done)>();
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let worker = std::thread::Builder::new().name("drama3-clips".into()).spawn(move || {
            for (samples, done) in next {
                if stopped.load(Ordering::Relaxed) {
                    break;
                }
                done(encode(&samples));
            }
        }).map_err(|e| format!("starting the thread for clips: {e}"))?;
        Ok(Self { as_sglang, clips: Some(clips), stop, worker: Some(worker) })
    }

    /// `done` gets the codes on the thread of the encoder and should only pass
    /// them on: the next clip waits for it.
    pub fn encode(&self, samples: ClipSamples, done: impl FnOnce(Result<ClipCodes, String>) + Send + 'static) -> Result<(), String> {
        if samples.as_sglang != self.as_sglang {
            return Err("the samples of a clip were made for the other mode of the clip encoder".into());
        }
        let clips = self.clips.as_ref().expect("open until dropped");
        clips.send((samples.samples, Box::new(done))).map_err(|_| "the thread for clips has ended".into())
    }
}

impl Drop for ClipEncoder {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.clips = None; // ends the loop of the thread
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_of_the_other_mode_are_refused() {
        for as_sglang in [false, true] {
            let encoder = ClipEncoder::run(as_sglang, |_| Ok(Vec::new())).unwrap();
            assert!(encoder.encode(ClipSamples { samples: vec![0.0], as_sglang: !as_sglang }, |_| ()).is_err());
            let (sent, made) = channel();
            encoder.encode(ClipSamples { samples: vec![0.0], as_sglang }, move |c| sent.send(c).unwrap()).unwrap();
            assert!(made.recv().unwrap().is_ok());
        }
    }
}
