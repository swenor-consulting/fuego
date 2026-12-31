//! The second mode of the clip encoder: the rounding of SGLang-Omni 4370faa, which encodes clips in BF16.
//!
//! It is a library of its own (`csrc/bf16`, built by `scripts/build_bf16_encoder.sh`) with cuDNN 9.24.0, and nothing of it is
//! opened or needed before this mode is chosen. If a file is missing or of another version, starting fails: there is no fallback to
//! the exact encoder, because a listener could not tell which codes a voice was made with.

use super::{clips::ClipCodes, audio_in::Clip, ops::Gpu, FRAME_SAMPLES, MAX_CLIP_SECONDS, SAMPLE_RATE};
use crate::files::{check, Listed};
use crate::record::sha256;
use fuego_model::safetensors::SafetensorsStore;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

/// The parts of cuDNN 9.24.0 with their sizes, as in NVIDIA's package nvidia-cudnn-cu13 9.24.0.43 for aarch64. One of another version
/// among them would be opened without an error.
const CUDNN: [(&str, u64); 10] = [
    ("libcudnn.so.9", 6_329_600), ("libcudnn_adv.so.9", 142_724_728), ("libcudnn_cnn.so.9", 2_501_760), ("libcudnn_engines_precompiled.so.9", 322_978_656),
    ("libcudnn_engines_runtime_compiled.so.9", 37_770_664), ("libcudnn_engines_tensor_ir.so.9", 197_142_312), ("libcudnn_ext.so.9", 114_633_016),
    ("libcudnn_graph.so.9", 123_953_016), ("libcudnn_heuristic.so.9", 65_015_144), ("libcudnn_ops.so.9", 54_537_008),
];
const LIBRARY: &str = "libfuego_drama3_bf16.so";
/// What the library is made from, in the order in which `scripts/build_bf16_encoder.sh` hashes it.
const SOURCES: [&[u8]; 5] = [
    include_bytes!("../../csrc/bf16/encoder.cu"), include_bytes!("../../csrc/bf16/bf16_lib.h"), include_bytes!("../../csrc/bf16/stub/ATen/cuda/PhiloxUtils.cuh"),
    include_bytes!("../../csrc/bf16/stub/c10/util/Exception.h"), include_bytes!("../../scripts/build_bf16_encoder.sh"),
];
/// Size and hash of what `scripts/drama3_fold_bf16.py` makes of `codec.pth`.
const FOLDED_SIZE: u64 = 44_898_896;
const FOLDED_SHA256: &str = "f71758fed7df2fffbecd7d8748bd7495c3519e9cb6713bbde0782da1e11d8396";
/// SGLang fills a clip of up to 20 s up to whole steps of about one second, because it replays a recorded graph per length.
const STEP: usize = (SAMPLE_RATE as usize).div_ceil(FRAME_SAMPLES);
const LONGEST_FILLED: usize = (20 * SAMPLE_RATE as usize).div_ceil(FRAME_SAMPLES).next_multiple_of(STEP);

extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;

/// Size and hash of what `scripts/drama3_bf16_filters.py` writes.
const FILTERS_SIZE: u64 = 1_456_896;
const FILTERS_SHA256: &str = "f15973a9e071d122a8d0a008a688a59490d84dbacc040741c765af0622f2c2fa";

/// Sample rates it has a filter for.
const RATES: [u32; 9] = [8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 48_000, 96_000];

type Build = unsafe extern "C" fn() -> *const c_char;
type Open = unsafe extern "C" fn(*const c_char, c_int, *const *const c_char, *const *const c_void, *const i64, *const u8, *mut c_void, *mut *mut c_void, *mut c_char, usize) -> c_int;
type Encode = unsafe extern "C" fn(*mut c_void, *const f32, i64, *mut i32, *mut c_char, usize) -> c_int;
type Close = unsafe extern "C" fn(*mut c_void);

/// Closed before the stream it runs on.
pub(super) struct Bf16Encoder { handle: *mut c_void, encode: Encode, close: Close, gpu: Gpu }

// One thread uses it at a time: every call takes `&mut self`.
unsafe impl Send for Bf16Encoder {}

/// Frames the encoder runs for a clip of `n` frames.
fn filled(n: usize) -> usize {
    if n <= LONGEST_FILLED { n.next_multiple_of(STEP) } else { n }
}

fn load_error() -> String {
    let e = unsafe { dlerror() };
    if e.is_null() { "unknown error".into() } else { unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned() }
}

fn call(run: impl FnOnce(*mut c_char, usize) -> c_int) -> Result<(), String> {
    let mut error = [0u8; 512];
    match run(error.as_mut_ptr() as *mut c_char, error.len()) {
        0 => Ok(()),
        _ => Err(CStr::from_bytes_until_nul(&error).map_or("unknown error".into(), |e| e.to_string_lossy().into_owned())),
    }
}

impl Bf16Encoder {
    /// `dir` holds the library, `folded/model.safetensors` and cuDNN 9.24.0 in `cudnn`. `store` is the codec's file.
    pub fn load(store: &SafetensorsStore, dir: &Path, gpu: Gpu) -> Result<Self, String> {
        let text = |p: &Path| CString::new(p.to_string_lossy().as_bytes()).map_err(|e| e.to_string());
        let path = dir.join(LIBRARY);
        let library = unsafe { dlopen(text(&path)?.as_ptr(), RTLD_NOW) };
        if library.is_null() {
            return Err(format!("the BF16 clip encoder needs {}; build it with crates/drama3/scripts/build_bf16_encoder.sh: {}", path.display(), load_error()));
        }
        let symbol = |name: &CStr| match unsafe { dlsym(library, name.as_ptr()) } {
            p if p.is_null() => Err(format!("{}: {}", path.display(), load_error())),
            p => Ok(p),
        };
        // A library of other sources opens as well, and would give other codes without an error.
        let rebuild = "build it again with crates/drama3/scripts/build_bf16_encoder.sh";
        let build = symbol(c"fuego_bf16_build").map_err(|_| format!("{} is older than this program; {rebuild}", path.display()))?;
        let found = unsafe { CStr::from_ptr(std::mem::transmute::<*mut c_void, Build>(build)()) }.to_string_lossy().into_owned();
        let own = sha256(&SOURCES.concat());
        if found != own {
            return Err(format!("{} is made from other sources ({:.12}) than this program ({own:.12}); {rebuild}", path.display(), found));
        }
        let (open, encode, close) = unsafe {
            (
                std::mem::transmute::<*mut c_void, Open>(symbol(c"fuego_bf16_open")?), std::mem::transmute::<*mut c_void, Encode>(symbol(c"fuego_bf16_encode")?),
                std::mem::transmute::<*mut c_void, Close>(symbol(c"fuego_bf16_close")?),
            )
        };
        for (name, size) in CUDNN {
            let part = dir.join("cudnn").join(name);
            let found = std::fs::metadata(&part).map_err(|e| format!("the BF16 clip encoder needs cuDNN 9.24.0: {}: {e}", part.display()))?.len();
            if found != size {
                return Err(format!("the BF16 clip encoder needs cuDNN 9.24.0: {} has {found} bytes, not {size}", part.display()));
            }
        }
        let folded = dir.join("folded");
        check(&folded, &[Listed { name: "model.safetensors", size: FOLDED_SIZE, sha256: FOLDED_SHA256 }])
            .map_err(|e| format!("{e}; write it with crates/drama3/scripts/drama3_fold_bf16.py"))?;
        let folded = SafetensorsStore::open(folded)?;
        let (mut names, mut data, mut values, mut halves) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for name in tensor_names() {
            // PyTorch folds the weight norm differently on a GPU than the converter does on the CPU.
            let from = if folded.has(&name) { &folded } else { store };
            let half = from.meta(&name)?.dtype == "BF16";
            let bytes = from.read_bytes(&name)?;
            names.push(CString::new(name).map_err(|e| e.to_string())?);
            values.push((bytes.len() / if half { 2 } else { 4 }) as i64);
            halves.push(half as u8);
            data.push(bytes);
        }
        let name_ptrs: Vec<_> = names.iter().map(|n| n.as_ptr()).collect();
        let data_ptrs: Vec<_> = data.iter().map(|d| d.as_ptr() as *const c_void).collect();
        let cudnn = text(&dir.join("cudnn"))?;
        let mut handle = std::ptr::null_mut();
        call(|e, room| unsafe {
            open(cudnn.as_ptr(), names.len() as c_int, name_ptrs.as_ptr(), data_ptrs.as_ptr(), values.as_ptr(), halves.as_ptr(), gpu.stream as *mut _, &mut handle, e, room)
        })?;
        let mut encoder = Self { handle, encode, close, gpu };
        // Every length a filled clip can have, so that no clip waits for cuDNN's plans, and room for the longest.
        let most = MAX_CLIP_SECONDS * SAMPLE_RATE as usize;
        for samples in (1..=LONGEST_FILLED / STEP).map(|steps| steps * STEP * FRAME_SAMPLES).chain([most]) {
            encoder.encode(&vec![0.0; samples])?;
        }
        Ok(encoder)
    }

    /// The codes SGLang-Omni gives for these samples, one row per started frame.
    pub fn encode(&mut self, samples: &[f32]) -> Result<ClipCodes, String> {
        let most = MAX_CLIP_SECONDS * SAMPLE_RATE as usize; // longer ones were not compared with SGLang
        if samples.is_empty() || samples.len() > most {
            return Err(format!("{} samples; the BF16 clip encoder takes 1 to {most}", samples.len()));
        }
        let n = samples.len().div_ceil(FRAME_SAMPLES);
        let frames = filled(n);
        let mut whole = samples.to_vec();
        whole.resize(frames * FRAME_SAMPLES, 0.0);
        let mut codes = vec![0i32; frames * 10];
        // As the exact encoder does: nothing of a clip that failed may reach the next one.
        self.gpu.forget_error();
        let _idle = self.gpu.idle_at_end();
        call(|e, room| unsafe { (self.encode)(self.handle, whole.as_ptr(), frames as i64, codes.as_mut_ptr(), e, room) })?;
        if codes.chunks_exact(frames).enumerate().any(|(c, book)| book.iter().any(|&code| !(0..if c == 0 { 4096 } else { 1024 }).contains(&code))) {
            return Err("the BF16 clip encoder gave a code outside its codebook".into());
        }
        Ok((0..n).map(|t| std::array::from_fn(|c| codes[c * frames + t] as u16)).collect())
    }
}

/// Makes the samples SGLang-Omni makes of a clip: torchaudio's filter, computed in float32 and read from a file, and a sum in float32
/// of one product after another with fused multiply-adds.
pub struct SglangSamples { dir: PathBuf, filters: Vec<(u32, Filter)> }

/// `taps` rows with one weight per output sample of a period: `period` samples at `SAMPLE_RATE`.
struct Filter { taps: usize, period: usize, weights: Vec<f32> }

impl SglangSamples {
    /// `library` is the directory of the mode.
    pub(super) fn open(library: &Path) -> Result<Self, String> {
        let dir = library.join("filters");
        check(&dir, &[Listed { name: "model.safetensors", size: FILTERS_SIZE, sha256: FILTERS_SHA256 }])
            .map_err(|e| format!("{e}; write it with crates/drama3/scripts/drama3_bf16_filters.py"))?;
        let store = SafetensorsStore::open(dir)?;
        let mut filters = Vec::new();
        for rate in RATES {
            let name = rate.to_string();
            let shape = store.meta(&name)?.shape.clone();
            let values: Vec<f32> = store.read_bytes(&name)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            filters.push((rate, Filter::new(&values, shape[1])));
        }
        Ok(Self { dir: library.into(), filters })
    }

    pub(super) fn dir(&self) -> &Path {
        &self.dir
    }

    /// Mono samples at `SAMPLE_RATE`. A sample rate without a filter was not compared with SGLang and is refused.
    pub(super) fn of(&self, clip: &Clip) -> Result<Vec<f32>, String> {
        if clip.samples.iter().any(|s| !s.is_finite()) {
            return Err("a sample of the clip is not a finite number".into());
        }
        let mono = clip.mono();
        let mut out = match self.filters.iter().find(|(rate, _)| *rate == clip.rate) {
            _ if clip.rate == SAMPLE_RATE => mono,
            Some((rate, filter)) => filter.run(&mono, *rate as usize),
            None => return Err(format!("the BF16 clip encoder has no resampling filter for {} Hz; use {}", clip.rate, RATES.map(|r| r.to_string()).join(", ") + " or 44100")),
        };
        out.iter_mut().for_each(|s| *s = s.clamp(-1.0, 1.0));
        Ok(out)
    }

    /// How many samples `of` gives. For a sample rate that it refuses, as many as the exact mode has.
    pub(super) fn length(&self, clip: &Clip) -> usize {
        match self.filters.iter().find(|(rate, _)| *rate == clip.rate) {
            Some((rate, filter)) => filter.length(clip.samples.len() / clip.channels, filter.step(*rate as usize)),
            None => clip.len_44k(),
        }
    }
}

impl Filter {
    /// `rows` holds `taps` weights for each output sample.
    fn new(rows: &[f32], taps: usize) -> Self {
        let period = rows.len() / taps;
        Self { taps, period, weights: (0..taps).flat_map(|i| (0..period).map(move |p| rows[p * taps + i])).collect() }
    }

    /// Input samples per period.
    fn step(&self, rate: usize) -> usize {
        self.period * rate / SAMPLE_RATE as usize
    }

    /// Samples that `n` give. torchaudio rounds the length to float32 before it rounds up, which makes 2 to 3 of 100 clips a
    /// sample shorter.
    fn length(&self, n: usize, step: usize) -> usize {
        let length = ((n * self.period) as f64 / step as f64) as f32;
        (length.ceil() as usize).min((n / step + 1) * self.period)
    }

    fn run(&self, x: &[f32], rate: usize) -> Vec<f32> {
        let step = self.step(rate);
        let width = (self.taps - step) / 2; // zeros before the first sample
        let mut out = vec![0.0f32; self.length(x.len(), step)];
        for (block, sums) in out.chunks_mut(self.period).enumerate() {
            // All sums of a period run over the same input, so they can advance side by side; each keeps its own order.
            for (i, weights) in self.weights.chunks_exact(self.period).enumerate() {
                if let Some(&s) = (block * step + i).checked_sub(width).and_then(|at| x.get(at)) {
                    sums.iter_mut().zip(weights).for_each(|(sum, &w)| *sum = s.mul_add(w, *sum));
                }
            }
        }
        out
    }
}

impl Drop for Bf16Encoder {
    fn drop(&mut self) {
        unsafe { (self.close)(self.handle) }
    }
}

/// Every tensor of the encoder and its quantizers.
fn tensor_names() -> Vec<String> {
    let mut names = Vec::new();
    let mut conv = |p: String| names.extend([format!("{p}.weight"), format!("{p}.bias")]);
    conv("encoder.block.0.conv".into());
    conv("encoder.block.6.conv".into());
    for block in 1..=4 {
        conv(format!("encoder.block.{block}.block.4.conv"));
        for unit in 0..3 {
            for layer in [1, 3] {
                conv(format!("encoder.block.{block}.block.{unit}.block.{layer}.conv"));
            }
        }
    }
    for step in 0..2 {
        for part in ["0.conv", "1.dwconv.conv", "1.norm", "1.pwconv1", "1.pwconv2"] {
            conv(format!("quantizer.downsample.{step}.{part}"));
        }
    }
    let books = std::iter::once("quantizer.semantic_quantizer.quantizers.0".to_string()).chain((0..9).map(|i| format!("quantizer.quantizer.quantizers.{i}")));
    let books: Vec<String> = books.collect();
    for book in &books {
        conv(format!("{book}.in_proj"));
        conv(format!("{book}.out_proj"));
    }
    names.extend(books.iter().map(|b| format!("{b}.codebook.weight")));
    names.extend((0..2).map(|i| format!("quantizer.downsample.{i}.1.gamma")));
    names.push("encoder.block.5.alpha".into());
    for block in 1..=4 {
        names.push(format!("encoder.block.{block}.block.3.alpha"));
        names.extend((0..3).flat_map(|u| [0, 2].map(|l| format!("encoder.block.{block}.block.{u}.block.{l}.alpha"))));
    }
    for (p, layers) in [("encoder.block.4.block.5", 4), ("quantizer.pre_module", 8)] {
        names.extend([format!("{p}.freqs_cis"), format!("{p}.norm.weight")]);
        for l in 0..layers {
            names.extend([
                "attention.wqkv.weight", "attention.wo.weight", "attention_norm.weight", "attention_layer_scale.gamma", "feed_forward.w1.weight",
                "feed_forward.w2.weight", "feed_forward.w3.weight", "ffn_norm.weight", "ffn_layer_scale.gamma",
            ].map(|n| format!("{p}.layers.{l}.{n}")));
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{read_wav, ClipEncoder, ClipMode};
    use std::sync::Arc;

    /// Every output sample by itself: the products one after another, `fused` with the sum or rounded before it, or from the end.
    fn one_by_one(x: &[f32], rows: &[f32], taps: usize, step: usize, count: usize, order: impl Fn(f32, f32, f32) -> f32, backwards: bool) -> Vec<f32> {
        let (period, width) = (rows.len() / taps, (taps - step) / 2);
        (0..count).map(|n| {
            let add = |sum: f32, i: usize| (n / period * step + i).checked_sub(width).and_then(|at| x.get(at)).map_or(sum, |&s| order(s, rows[n % period * taps + i], sum));
            if backwards { (0..taps).rev().fold(0.0, add) } else { (0..taps).fold(0.0, add) }
        }).collect()
    }

    #[test]
    fn a_filter_adds_one_product_after_another_and_fuses_each() {
        // 24 kHz: 147 output samples for 80. The weights only have to be uneven.
        let (taps, step, period) = (94, 80, 147);
        let uneven = |i: usize| ((i as u32).wrapping_mul(2_654_435_761) >> 8) as f32 / (1 << 24) as f32 - 0.5;
        let (rows, x): (Vec<f32>, Vec<f32>) = ((0..taps * period).map(uneven).collect(), (0..1000).map(|i| uneven(i + 77)).collect());
        let got = Filter::new(&rows, taps).run(&x, 24_000);
        let all = |order: fn(f32, f32, f32) -> f32, backwards| one_by_one(&x, &rows, taps, step, got.len(), order, backwards);
        assert_eq!(got.len(), 1838);
        assert!(got == all(|s, w, sum| s.mul_add(w, sum), false));
        assert!(got != all(|s, w, sum| s.mul_add(w, sum), true), "the order matters");
        assert!(got != all(|s, w, sum| s * w + sum, false), "the fusing matters");
    }

    #[test]
    fn a_clip_gets_as_many_samples_as_torchaudio_gives() {
        let filter = Filter::new(&[0.0; 94 * 147], 94);
        // Exactly 262,180.01 and 495,616.01, so an exact calculation would give one more.
        assert_eq!([142_683, 269_723, 80, 81, 720_000].map(|n| filter.length(n, 80)), [262_180, 495_616, 147, 149, 1_323_000]);
    }

    #[test]
    fn the_frames_of_a_clip_are_counted_as_its_samples_are_made() {
        let filters = vec![(24_000, Filter::new(&[0.0; 94 * 147], 94))];
        let sglang = ClipMode::Sglang(Arc::new(SglangSamples { dir: PathBuf::new(), filters }));
        // The clip at 24 kHz gives 495,616 samples, 242 whole frames; an exact calculation gives one sample more.
        for (mode, rate, samples, frames) in [
            (&sglang, 44_100, 2048, 1), (&sglang, 44_100, 2049, 2), (&sglang, 24_000, 269_723, 242),
            (&ClipMode::Exact, 44_100, 2048, 1), (&ClipMode::Exact, 44_100, 2049, 2), (&ClipMode::Exact, 24_000, 269_723, 243),
        ] {
            let clip = Clip { rate, channels: 2, samples: vec![0.0; 2 * samples] };
            let made = mode.samples(&clip).unwrap().len().div_ceil(FRAME_SAMPLES);
            assert_eq!((mode.frames(&clip), made), (frames, frames), "{}: {samples} samples at {rate} Hz", mode.name());
        }
    }

    #[test]
    fn a_clip_of_30_s_passes_at_every_rate() {
        for rate in RATES {
            let common = (1..=rate).rev().find(|d| rate % d == 0 && SAMPLE_RATE % d == 0).unwrap();
            let (step, period) = ((rate / common) as usize, (SAMPLE_RATE / common) as usize);
            let made = Filter::new(&vec![0.0; step * period], step).length(MAX_CLIP_SECONDS * rate as usize, step);
            assert_eq!(made, MAX_CLIP_SECONDS * SAMPLE_RATE as usize, "{rate}");
        }
    }

    #[test]
    fn the_default_build_does_not_link_cudnn() {
        let open = std::fs::read_to_string("/proc/self/maps").unwrap();
        assert!(!open.contains("libcudnn"), "only the BF16 clip encoder opens cuDNN, by itself");
    }

    /// FUEGO_BF16_CLIPS holds clips, NAME.wav, and codes.json: the ten lists of codes SGLang-Omni 4370faa gave for each NAME. The encoder starts more than once, because what went wrong
    /// at a start stays wrong until the next one.
    #[test]
    #[ignore = "needs a GPU, FUEGO_CODEC_DIR, FUEGO_BF16_DIR with the parts of the mode, and FUEGO_BF16_CLIPS"]
    fn clips_get_the_codes_of_sglang() {
        let dir = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
        let (codec, mode) = (dir("FUEGO_CODEC_DIR"), ClipMode::open(Some(Path::new(&dir("FUEGO_BF16_DIR")))).unwrap());
        let codes: serde_json::Value = serde_json::from_slice(&std::fs::read(Path::new(&dir("FUEGO_BF16_CLIPS")).join("codes.json")).unwrap()).unwrap();
        assert!(!codes.as_object().unwrap().is_empty());
        for _ in 0..3 {
            let encoder = ClipEncoder::start(&codec, &mode).unwrap();
            for (name, want) in codes.as_object().unwrap() {
                let clip = read_wav(&std::fs::read(Path::new(&dir("FUEGO_BF16_CLIPS")).join(format!("{name}.wav"))).unwrap()).unwrap();
                assert!(encoder.encode(ClipMode::Exact.samples(&clip).unwrap(), |_| ()).is_err(), "samples of the other mode");
                let (sent, made) = std::sync::mpsc::channel();
                encoder.encode(mode.samples(&clip).unwrap(), move |c| sent.send(c).unwrap()).unwrap();
                let made = made.recv().unwrap().unwrap();
                let lists: Vec<Vec<u16>> = (0..10).map(|c| made.iter().map(|f| f[c]).collect()).collect();
                assert!(&serde_json::json!(lists) == want, "{name}");
            }
        }
    }

    #[test]
    fn clips_are_filled_up_as_sglang_does() {
        assert_eq!((STEP, LONGEST_FILLED), (22, 440));
        assert_eq!([1, 22, 23, 85, 431, 440, 441, 646].map(filled), [22, 22, 44, 88, 440, 440, 441, 646]);
    }
}
