//! Voice clips: WAV bytes to mono samples at the codec's rate. The resampling filter is torchaudio's,
//! rewritten in Rust (BSD-2-Clause, LICENSES/torchaudio.txt).

use super::SAMPLE_RATE;

/// Longest clip accepted.
pub const MAX_CLIP_SECONDS: usize = 30;
/// Largest file accepted: the longest clip in stereo float32 at 192 kHz, and room for other chunks.
/// Whoever receives a clip should stop reading there.
pub const MAX_CLIP_BYTES: usize = 64 << 20;
/// Sample rates accepted. The bounds also keep the resampler's table small.
const RATES: std::ops::RangeInclusive<u32> = 8_000..=192_000;

const PCM: u16 = 1;
const FLOAT: u16 = 3;
const EXTENSIBLE: u16 = 0xFFFE;
/// The rest of an extensible format's id, after the two bytes that name the format.
const SUBFORMAT_TAIL: [u8; 14] = [0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71];

/// Zero crossings of the resampling filter on each side, and its cutoff as a share of the lower
/// Nyquist frequency: torchaudio's defaults, which the reference uses.
const ZERO_CROSSINGS: f64 = 6.0;
const ROLLOFF: f64 = 0.99;

#[derive(Debug, PartialEq)]
pub struct Clip {
    pub rate: u32,
    pub channels: usize,
    /// Interleaved, full scale is 1.
    pub samples: Vec<f32>,
}

#[derive(Clone, Copy)]
enum Encoding { Pcm16, Pcm24, Float32 }

struct Format { encoding: Encoding, channels: usize, rate: u32 }

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(b[at..at + 2].try_into().unwrap())
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn read_format(b: &[u8]) -> Result<Format, String> {
    if b.len() < 16 {
        return Err("the WAV format chunk is too short".into());
    }
    let (mut tag, channels, rate, block, bits) = (u16_at(b, 0), u16_at(b, 2) as usize, u32_at(b, 4), u16_at(b, 12) as usize, u16_at(b, 14));
    if tag == EXTENSIBLE {
        if b.len() < 40 || b[26..40] != SUBFORMAT_TAIL {
            return Err("unsupported WAV format: unknown extensible format".into());
        }
        tag = u16_at(b, 24);
    }
    let (encoding, bytes) = match (tag, bits) {
        (PCM, 16) => (Encoding::Pcm16, 2),
        (PCM, 24) => (Encoding::Pcm24, 3),
        (FLOAT, 32) => (Encoding::Float32, 4),
        _ => return Err(format!("unsupported WAV format {tag} with {bits} bits; use PCM16, PCM24 or float32")),
    };
    if !(1..=2).contains(&channels) {
        return Err(format!("unsupported WAV: {channels} channels; use mono or stereo"));
    }
    if !RATES.contains(&rate) {
        return Err(format!("unsupported WAV sample rate {rate}; use {} to {} Hz", RATES.start(), RATES.end()));
    }
    if block != channels * bytes {
        return Err(format!("invalid WAV: {block} bytes per frame for {channels} channels of {bits} bits"));
    }
    Ok(Format { encoding, channels, rate })
}

/// Reads a PCM16, PCM24 or float32 WAV file, mono or stereo, of at most `MAX_CLIP_SECONDS` and
/// `MAX_CLIP_BYTES`.
/// The sizes in the file are checked against the bytes that are there before anything is copied.
pub fn read_wav(bytes: &[u8]) -> Result<Clip, String> {
    if bytes.is_empty() {
        return Err("the clip is empty".into());
    }
    if bytes.len() > MAX_CLIP_BYTES {
        return Err(format!("the clip has {} bytes; at most {MAX_CLIP_BYTES} are accepted", bytes.len()));
    }
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("the clip is not a WAV file".into());
    }
    let mut format = None;
    let mut rest = &bytes[12..];
    // Added to later errors when an odd chunk is followed by something else than its padding byte.
    let mut hint = "";
    let (data, after) = loop {
        if rest.is_empty() {
            return Err(format!("invalid WAV: no data chunk{hint}"));
        }
        if rest.len() < 8 {
            return Err(format!("truncated WAV: it ends inside a chunk header{hint}"));
        }
        let (id, size) = (&rest[..4], u32_at(rest, 4) as usize);
        let body = &rest[8..];
        if id == b"data" && size == u32::MAX as usize {
            return Err("unsupported WAV: its length was left open (0xFFFFFFFF), as when a program writes it to a pipe; save it as a finished file".into());
        }
        if size > body.len() {
            return Err(format!("truncated WAV: a chunk of {size} bytes has only {}{hint}", body.len()));
        }
        match id {
            b"fmt " => format = Some(read_format(&body[..size])?),
            b"data" => break body.split_at(size),
            _ => {}
        }
        if size % 2 == 1 && body.get(size).is_some_and(|&b| b != 0) {
            hint = "; a chunk of odd size before it lacks its padding byte";
        }
        // Chunks start at even offsets.
        rest = &body[(size + size % 2).min(body.len())..];
    };
    let Format { encoding, channels, rate } = format.ok_or("invalid WAV: no format chunk before the data")?;
    let width = match encoding { Encoding::Pcm16 => 2, Encoding::Pcm24 => 3, Encoding::Float32 => 4 };
    if data.is_empty() {
        return Err(match after.len() {
            0 => "the clip is empty: no samples".into(),
            n => format!("the clip is empty: its data chunk states 0 bytes, though {n} more follow; the program that wrote it may not have finished"),
        });
    }
    if data.len() % (width * channels) != 0 {
        return Err("truncated WAV: the data ends inside a frame".into());
    }
    let frames = data.len() / (width * channels);
    if frames > MAX_CLIP_SECONDS * rate as usize {
        let most = MAX_CLIP_SECONDS * rate as usize;
        return Err(format!("the clip lasts {:.2} s, {} samples more than the {MAX_CLIP_SECONDS} s accepted", frames as f64 / rate as f64, frames - most));
    }
    let samples: Vec<f32> = match encoding {
        Encoding::Pcm16 => data.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect(),
        Encoding::Pcm24 => data.chunks_exact(3).map(|b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8_388_608.0).collect(),
        Encoding::Float32 => data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
    };
    if samples.iter().any(|s| !s.is_finite()) {
        return Err("invalid WAV: a sample is not a finite number".into());
    }
    Ok(Clip { rate, channels, samples })
}

impl Clip {
    /// The mean of the channels, as SGLang-Omni takes it too.
    pub(super) fn mono(&self) -> Vec<f32> {
        let scale = 1.0 / self.channels as f32;
        self.samples.chunks_exact(self.channels).map(|f| f.iter().map(|s| s * scale).sum()).collect()
    }

    /// The mean of the channels at `SAMPLE_RATE`, limited to [-1, 1] after resampling as in the
    /// reference. Loudness and silence are left as they are, also as in the reference.
    pub fn to_mono_44k(&self) -> Vec<f32> {
        let mono = self.mono();
        let mut out = if self.rate == SAMPLE_RATE { mono } else { resample(&mono, self.rate, SAMPLE_RATE) };
        out.iter_mut().for_each(|s| *s = s.clamp(-1.0, 1.0));
        out
    }

    /// How many samples `to_mono_44k` gives.
    pub(super) fn len_44k(&self) -> usize {
        (self.samples.len() / self.channels * SAMPLE_RATE as usize).div_ceil(self.rate as usize)
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Windowed-sinc resampling with torchaudio's default filter (Hann window); zeros around the input.
fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    let g = gcd(from as usize, to as usize);
    // `new` output samples span `old` input samples, then the filter weights repeat.
    let (old, new) = (from as usize / g, to as usize / g);
    let cutoff = old.min(new) as f64 * ROLLOFF;
    let half_width = ZERO_CROSSINGS * old as f64 / cutoff;
    // Per output phase: the first input sample used, relative to the span, and the weights.
    let filters: Vec<(isize, Vec<f32>)> = (0..new).map(|phase| {
        let center = (phase * old) as f64 / new as f64;
        let (first, last) = ((center - half_width).ceil() as isize, (center + half_width).floor() as isize);
        let weights = (first..=last).map(|i| {
            let t = (i as f64 - center) / old as f64 * cutoff * std::f64::consts::PI;
            let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
            (sinc * (t / ZERO_CROSSINGS / 2.0).cos().powi(2) * cutoff / old as f64) as f32
        }).collect();
        (first, weights)
    }).collect();
    (0..(x.len() * new).div_ceil(old)).map(|n| {
        let (first, weights) = &filters[n % new];
        let start = (n / new * old) as isize + first;
        let skip = (-start).max(0) as usize;
        let from = (start + skip as isize) as usize;
        x.iter().skip(from).zip(weights.iter().skip(skip)).map(|(&s, &w)| s as f64 * w as f64).sum::<f64>() as f32
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::wav_pcm16;

    fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut c = [&id[..], &(body.len() as u32).to_le_bytes(), body].concat();
        c.resize(c.len().next_multiple_of(2), 0);
        c
    }

    fn fmt(tag: u16, channels: u16, rate: u32, bits: u16) -> Vec<u8> {
        let block = channels * (bits / 8);
        let mut b = Vec::new();
        b.extend(tag.to_le_bytes());
        b.extend(channels.to_le_bytes());
        b.extend(rate.to_le_bytes());
        b.extend((rate.wrapping_mul(block as u32)).to_le_bytes());
        b.extend(block.to_le_bytes());
        b.extend(bits.to_le_bytes());
        b
    }

    fn file(chunks: &[Vec<u8>]) -> Vec<u8> {
        // A wrong total size, which must not matter.
        [&b"RIFF\x01\x00\x00\x00WAVE"[..], &chunks.concat()].concat()
    }

    fn wav(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        file(&[chunk(b"fmt ", &fmt(tag, channels, rate, bits)), chunk(b"data", data)])
    }

    fn error(bytes: &[u8]) -> String {
        read_wav(bytes).unwrap_err()
    }

    #[test]
    fn sample_formats() {
        let c = read_wav(&wav(1, 1, 16_000, 16, &[0, 0x80, 0xFF, 0x7F, 0, 0x40])).unwrap();
        assert_eq!(c, Clip { rate: 16_000, channels: 1, samples: vec![-1.0, 32767.0 / 32768.0, 0.5] });
        let c = read_wav(&wav(1, 1, 48_000, 24, &[0, 0, 0x80, 0xFF, 0xFF, 0x7F, 0xFF, 0xFF, 0xFF])).unwrap();
        assert_eq!(c.samples, [-1.0, 8_388_607.0 / 8_388_608.0, -1.0 / 8_388_608.0]);
        let data: Vec<u8> = [0.25f32, -1.5].iter().flat_map(|x| x.to_le_bytes()).collect();
        let c = read_wav(&wav(3, 2, 44_100, 32, &data)).unwrap();
        assert_eq!((c.channels, &c.samples[..]), (2, &[0.25, -1.5][..]));
        assert_eq!(c.to_mono_44k(), [-0.625]);
        assert_eq!(Clip { samples: vec![-1.5, 1.25], channels: 1, rate: 44_100 }.to_mono_44k(), [-1.0, 1.0]);
    }

    #[test]
    fn extensible_format_and_other_chunks() {
        let mut f = fmt(0xFFFE, 1, 24_000, 24);
        f.extend([22, 0, 24, 0, 4, 0, 0, 0, 1, 0]);
        f.extend(SUBFORMAT_TAIL);
        // An odd chunk before the data and a cut one after it.
        let mut w = file(&[chunk(b"LIST", b"odd"), chunk(b"fmt ", &f), chunk(b"data", &[0, 0, 0x40])]);
        w.extend(b"LIST\xFF\xFF\xFF\xFF");
        assert_eq!(read_wav(&w).unwrap().samples, [0.5]);
        *f.last_mut().unwrap() = 0;
        assert!(error(&file(&[chunk(b"fmt ", &f), chunk(b"data", &[0, 0, 0])])).contains("unsupported"));
    }

    #[test]
    fn errors_name_the_reason() {
        assert!(error(&[]).contains("empty"));
        assert!(error(&wav(1, 1, 24_000, 16, &[])).contains("empty"));
        assert!(error(b"ID3 something else").contains("not a WAV"));
        assert!(error(b"RIFF").contains("not a WAV"));
        assert!(error(&wav(1, 1, 24_000, 8, &[0; 4])).contains("unsupported WAV format 1 with 8 bits"));
        assert!(error(&wav(2, 1, 24_000, 4, &[0; 4])).contains("unsupported WAV format 2"));
        assert!(error(&wav(3, 1, 24_000, 64, &[0; 8])).contains("unsupported"));
        for channels in [0, 3, 6] {
            assert!(error(&wav(1, channels, 24_000, 16, &[0; 12])).contains("channels"));
        }
        for rate in [0, 1, 7_999, 192_001, u32::MAX] {
            assert!(error(&wav(1, 1, rate, 16, &[0; 4])).contains("sample rate"));
        }
        let mut f = fmt(1, 1, 24_000, 16);
        f[12] = 1;
        assert!(error(&file(&[chunk(b"fmt ", &f), chunk(b"data", &[0; 4])])).contains("bytes per frame"));
        assert!(error(&file(&[chunk(b"fmt ", &fmt(1, 1, 24_000, 16)[..8]), chunk(b"data", &[0; 4])])).contains("too short"));
        assert!(error(&file(&[chunk(b"data", &[0; 4])])).contains("no format chunk"));
        assert!(error(&file(&[chunk(b"fmt ", &fmt(1, 1, 24_000, 16))])).contains("no data chunk"));
        assert!(error(&wav(3, 1, 24_000, 32, &f32::NAN.to_le_bytes())).contains("finite"));
    }

    #[test]
    fn every_cut_is_an_error() {
        let whole = wav_pcm16(&[0.5; 10], 24_000);
        assert!(read_wav(&whole).is_ok());
        for n in 0..whole.len() {
            assert!(read_wav(&whole[..n]).is_err(), "cut at {n}");
        }
        assert!(error(&whole[..50]).contains("truncated"));
        assert!(error(&wav(1, 2, 24_000, 16, &[0; 6])).contains("inside a frame"));
    }

    #[test]
    fn odd_files_get_the_true_reason() {
        let whole = wav_pcm16(&[0.5; 10], 24_000);
        let stated = |size: u32| [&whole[..40], &size.to_le_bytes(), &whole[44..]].concat();
        // As programs leave it that write to a pipe or are stopped.
        assert!(error(&stated(u32::MAX)).contains("length was left open"));
        assert!(error(&stated(0)).contains("states 0 bytes, though 20 more follow"));
        assert!(error(&stated(1000)).contains("a chunk of 1000 bytes has only 20"));
        // An odd chunk without its padding byte moves every later chunk by one.
        let mut tight = chunk(b"LIST", b"odd");
        tight.pop();
        let (f, d) = (chunk(b"fmt ", &fmt(1, 1, 24_000, 16)), chunk(b"data", &[0; 4]));
        for bytes in [file(&[tight.clone(), f.clone(), d.clone()]), file(&[f, tight, d])] {
            assert!(error(&bytes).ends_with("lacks its padding byte"), "{}", error(&bytes));
        }
        assert!(error(&vec![0; MAX_CLIP_BYTES + 1]).contains("at most 67108864 are accepted"));
        assert!(error(&vec![0; MAX_CLIP_BYTES]).contains("not a WAV"));
    }

    #[test]
    fn the_total_size_and_what_follows_the_data_do_not_matter() {
        let whole = file(&[chunk(b"fmt ", &fmt(1, 1, 24_000, 16)), chunk(b"data", &[0, 0x40, 0, 0xC0])]);
        let right = whole.len() as u32 - 8;
        for total in [0, 1, right, right + 2, 1 << 30, u32::MAX] {
            for more in [&b""[..], b"x", b"LIST", b"LIST\xFF\xFF\xFF\xFF", b"LIST\x02\x00\x00\x00ab"] {
                let clip = [&b"RIFF"[..], &total.to_le_bytes(), &whole[8..], more].concat();
                assert_eq!(read_wav(&clip).unwrap().samples, [0.5, -0.5], "{total} {more:?}");
            }
        }
    }

    #[test]
    fn thirty_seconds_is_the_limit() {
        for channels in [1u16, 2] {
            let full = 30 * 8_000 * 2 * channels as usize;
            assert!(read_wav(&wav(1, channels, 8_000, 16, &vec![0; full])).is_ok());
            let long = error(&wav(1, channels, 8_000, 16, &vec![0; full + 2 * channels as usize]));
            assert!(long.contains("30.00 s, 1 samples more than the 30 s"), "{long}");
        }
    }

    #[test]
    fn resampled_tones_keep_time_level_and_pitch() {
        for from in [8_000u32, 16_000, 24_000, 44_099, 48_000, 192_000] {
            let tone = |rate: u32, n: usize| (0..n).map(|i| (i as f64 * 1000.0 * std::f64::consts::TAU / rate as f64).sin() as f32 * 0.5).collect::<Vec<_>>();
            let y = resample(&tone(from, from as usize / 5), from, 44_100);
            assert_eq!(y.len(), (from as usize / 5 * 44_100).div_ceil(from as usize));
            let want = tone(44_100, y.len());
            // Away from the ends, where the filter reaches into the zeros around the clip.
            let worst = (100..y.len() - 100).map(|i| (y[i] - want[i]).abs()).fold(0.0, f32::max);
            assert!(worst < 2e-3, "{from} Hz: off by {worst}");
        }
    }

    #[test]
    fn frequencies_above_the_new_limit_are_removed() {
        // Well above, because the short filter is not steep: it lets part of 23 kHz through.
        let x: Vec<f32> = (0..38_400).map(|i| (i as f64 * 40_000.0 * std::f64::consts::TAU / 192_000.0).sin() as f32).collect();
        let y = resample(&x, 192_000, 44_100);
        assert!(y[100..y.len() - 100].iter().all(|s| s.abs() < 0.01));
    }

    #[test]
    fn one_sample_is_enough() {
        for rate in [8_000, 24_000, 192_000] {
            assert!(!Clip { rate, channels: 1, samples: vec![0.5] }.to_mono_44k().is_empty());
        }
    }
}
