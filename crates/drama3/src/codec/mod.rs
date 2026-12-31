//! The Drama 3 sound codec: ten codes per frame to mono 44.1 kHz samples, and voice clips to codes.

mod audio_in;
mod bf16;
mod clips;
mod decoder;
mod encoder;
mod ops;
mod stream;

pub use audio_in::{read_wav, Clip, MAX_CLIP_BYTES, MAX_CLIP_SECONDS};
pub use bf16::SglangSamples;
pub use clips::{ClipCodes, ClipEncoder, ClipMode, ClipSamples};
pub use decoder::WINDOW as DECODER_WINDOW;
pub use ops::MAX_STREAMS;
pub use stream::StreamState;

use crate::files::{check, Listed};
use fuego_model::safetensors::SafetensorsStore;
use std::collections::BTreeMap;
use std::sync::Arc;

pub const SAMPLE_RATE: u32 = 44_100;
pub const FRAME_SAMPLES: usize = 2048;
/// Positions in the checkpoint's rotary table: 190 s of sound.
pub const MAX_FRAMES: usize = 4096;

/// Hash of `codec.pth` at the model revision, and size and hash of what the converter makes of it.
pub const SOURCE_SHA256: &str = "74fc41c5a7151c6f350af8bd7e5d6e3accfcc7f3dfbfac23afd35af07052bb2f";
const SIZE: u64 = 1_568_793_652;
pub const SHA256: &str = "a443a1eb578c936574aa64c4e123757256e82f49b04093494ab4c6ef19c439c6";

const CONVERTER: &str = "crates/drama3/scripts/drama3_codec_to_safetensors.py";

const FILE: Listed = Listed { name: "model.safetensors", size: SIZE, sha256: SHA256 };

fn or_convert(e: String) -> String {
    format!("{e}; write it from codec.pth with {CONVERTER}")
}

/// The codec's file, open and with its content checked. The check reads all of it, so a program that needs more than one
/// part of the codec does it once, and one that also needs the model does it before it reads those weights, which takes longer.
#[derive(Clone)]
pub struct CodecFile(Arc<SafetensorsStore>);

impl CodecFile {
    /// `path` is the directory written by `crates/drama3/scripts/drama3_codec_to_safetensors.py`.
    pub fn open(path: &str) -> Result<Self, String> {
        Self::open_as(path, FILE)
    }

    fn open_as(path: &str, file: Listed) -> Result<Self, String> {
        check(std::path::Path::new(path), &[file]).map_err(or_convert)?;
        SafetensorsStore::open(path).map(|store| Self(Arc::new(store)))
    }
}

pub struct Codec {
    gpu: ops::Gpu,
    file: CodecFile,
    decoder: decoder::Decoder,
    /// Loaded by the first `encode`: it takes about as much memory as the decoder.
    encoder: Option<encoder::Encoder>,
    /// When set, the output of every block is stored here by name, [rows, channels] row by row.
    /// For comparison runs only: every entry is a blocking copy.
    pub trace: Option<BTreeMap<String, Vec<f32>>>,
}

impl Codec {
    /// `path` is the directory written by `crates/drama3/scripts/drama3_codec_to_safetensors.py`.
    pub fn load(path: &str) -> Result<Self, String> {
        Self::of(CodecFile::open(path)?)
    }

    pub fn of(file: CodecFile) -> Result<Self, String> {
        Self::load_as(file, ops::Precision::F16)
    }

    /// With the decoder's convolution stack in float32 instead of FP16: slower, for comparison runs.
    pub fn load_float32(path: &str) -> Result<Self, String> {
        Self::load_as(CodecFile::open(path)?, ops::Precision::F32)
    }

    fn load_as(file: CodecFile, precision: ops::Precision) -> Result<Self, String> {
        let gpu = ops::Gpu::new()?;
        let decoder = decoder::Decoder::load(&gpu, &file.0, precision)?;
        Ok(Self { gpu, decoder, encoder: None, file, trace: None })
    }

    /// `frames.len() * FRAME_SAMPLES` samples in [-1, 1]. Every call starts from silence. As in the
    /// reference, a code beyond its codebook counts as the last entry.
    pub fn decode(&mut self, frames: &[[u16; 10]]) -> Result<Vec<f32>, String> {
        self.decode_with(frames, |_| {})
    }

    /// `decode`, with the same bytes, and pauses in which `between` can use the codec for something that must not
    /// wait for the whole line, such as the next piece of a stream. A pause comes before every CHUNK frames of the
    /// convolution stack, and in a line longer than that also after every layer before it. Nothing done in a
    /// pause changes the line, and no error in it ends the line. Streams are what pauses are for: another whole
    /// line in one takes and frees GPU memory, for which the engine may have to wait.
    pub fn decode_with(&mut self, frames: &[[u16; 10]], mut between: impl FnMut(&mut Codec)) -> Result<Vec<f32>, String> {
        if frames.len() > MAX_FRAMES {
            return Err(format!("{} frames; the codec takes at most {MAX_FRAMES}", frames.len()));
        }
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let whole = self.decoder.take_whole(&self.gpu, frames.len())?;
        let mut trace = self.trace.take(); // of this line, not of what comes between
        let made = self.decode_parts(&whole, frames, &mut trace, &mut between);
        if made.is_err() {
            let _ = self.gpu.wait(); // the buffers may still be in use
        }
        self.trace = trace;
        self.decoder.give_back(whole);
        made
    }

    fn decode_parts(
        &mut self, whole: &decoder::Scratch, frames: &[[u16; 10]], trace: &mut Option<BTreeMap<String, Vec<f32>>>, between: &mut impl FnMut(&mut Codec),
    ) -> Result<Vec<f32>, String> {
        let mut samples = Vec::with_capacity(frames.len() * FRAME_SAMPLES);
        let chunks = ops::chunks(frames.len()).len();
        for part in 0..decoder::BEFORE_CHUNKS + chunks {
            // Up to CHUNK frames, all layers together take less time than one part of the convolution stack.
            if part >= decoder::BEFORE_CHUNKS || (part > 0 && chunks > 1) {
                self.gpu.wait()?; // else `between` would wait for parts that are only queued
                between(self);
            }
            self.decoder.decode_part(&self.gpu, whole, frames, part, &mut samples, trace)?;
        }
        Ok(samples)
    }

    /// Codes of mono samples at `SAMPLE_RATE`, one row per started frame.
    pub fn encode(&mut self, samples: &[f32]) -> Result<Vec<[u16; 10]>, String> {
        if self.encoder.is_none() {
            self.encoder = Some(encoder::Encoder::load(&self.file.0)?);
        }
        self.encoder.as_mut().unwrap().encode(&self.gpu, samples, &mut self.trace)
    }
}

/// The ten codes of a frame the model made, for the codec. The model draws from 4096 codes for every codebook, and
/// nine of them have fewer entries. The reference takes a code beyond its codebook as the last entry, so that is
/// what the codec gets; the model hears the code it drew. A code that the model cannot draw is an error.
pub fn frame_codes(frame: &crate::Frame) -> Result<[u16; 10], String> {
    for (book, code) in frame[1..].iter().enumerate() {
        if !(0..crate::CODEBOOK_SIZE as i32).contains(code) {
            return Err(format!("code {code} for codebook {book} is not one the model can draw"));
        }
    }
    Ok(std::array::from_fn(|c| (frame[c + 1] as usize).min(decoder::BOOK_SIZES[c] - 1) as u16))
}

/// How many codes of these frames are beyond their codebook, so that the codec takes its last entry.
pub fn limited_codes(frames: &[crate::Frame]) -> usize {
    frames.iter().flat_map(|f| f[1..].iter().zip(decoder::BOOK_SIZES)).filter(|&(&code, size)| code >= size as i32).count()
}

/// 16-bit little-endian samples.
pub fn pcm16(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect()
}

/// A mono 16-bit WAV file.
pub fn wav_pcm16(samples: &[f32], rate: u32) -> Vec<u8> {
    let mut out = wav_header(samples.len(), rate);
    out.reserve_exact(samples.len() * 2);
    out.extend(pcm16(samples));
    out
}

/// What stands before the samples of a mono 16-bit WAV file.
pub fn wav_header(samples: usize, rate: u32) -> Vec<u8> {
    let bytes = samples as u32 * 2;
    let mut out = Vec::with_capacity(44);
    out.extend(b"RIFF");
    out.extend((36 + bytes).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes()); // PCM
    out.extend(1u16.to_le_bytes()); // channels
    out.extend(rate.to_le_bytes());
    out.extend((rate * 2).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(bytes.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_or_other_file_is_refused_with_the_converter_named() {
        let dir = std::env::temp_dir().join(format!("fuego-codec-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let refused = || CodecFile::open(dir.to_str().unwrap()).err().unwrap();
        let missing = refused();
        std::fs::write(dir.join("model.safetensors"), "something else").unwrap();
        let other = refused();
        let content = CodecFile::open_as(dir.to_str().unwrap(), Listed { size: 14, ..FILE }).err().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(other.contains("found 14 bytes"), "{other}");
        assert!(content.contains("found SHA-256 ") && content.contains(CONVERTER), "{content}");
        for error in [missing, other] {
            for want in ["model.safetensors: ", "expected 1568793652 bytes", SHA256, crate::files::REVISION, CONVERTER] {
                assert!(error.contains(want), "{want} is not in {error}");
            }
        }
    }

    #[test]
    fn the_converter_names_the_hashes_of_the_accepted_files() {
        let script = include_str!("../../scripts/drama3_codec_to_safetensors.py");
        for hash in [SOURCE_SHA256, SHA256] {
            assert!(script.contains(hash), "{hash}");
        }
    }

    #[test]
    fn codes_beyond_their_codebook_are_limited_and_others_refused() {
        let mut frame = [1023; 11];
        frame[1] = 4095;
        assert_eq!(frame_codes(&frame).unwrap()[..2], [4095, 1023]);
        assert_eq!(limited_codes(&[frame]), 0);
        (frame[2], frame[7], frame[10]) = (1024, 1706, 4095);
        assert_eq!(frame_codes(&frame).unwrap(), [4095, 1023, 1023, 1023, 1023, 1023, 1023, 1023, 1023, 1023]);
        assert_eq!(limited_codes(&[[0; 11], frame]), 3);
        for (at, code) in [(1, 4096), (1, -1), (2, 4096), (10, 4096), (10, -1)] {
            let mut bad = frame;
            bad[at] = code;
            assert!(frame_codes(&bad).is_err(), "{at} {code}");
        }
    }

    #[test]
    fn wav_header_and_samples() {
        let w = wav_pcm16(&[0.0, 1.0, -1.0, 2.0, 0.5], 44_100);
        assert_eq!(w.len(), 54);
        assert_eq!(&w[..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(w[4..8].try_into().unwrap()), 46);
        assert_eq!(&w[8..16], b"WAVEfmt ");
        assert_eq!(u32::from_le_bytes(w[24..28].try_into().unwrap()), 44_100);
        assert_eq!(u32::from_le_bytes(w[28..32].try_into().unwrap()), 88_200);
        assert_eq!(&w[36..40], b"data");
        assert_eq!(u32::from_le_bytes(w[40..44].try_into().unwrap()), 10);
        let pcm: Vec<i16> = w[44..].chunks(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
        assert_eq!(pcm, [0, 32767, -32767, 32767, 16384]);
    }
}
