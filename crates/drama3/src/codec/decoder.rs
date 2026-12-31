//! Codes to samples: codebook sum, windowed transformer, two upsampling blocks, convolution stack.
//!
//! Every operation is causal. `decode` starts from silence. A stream carries over the last
//! (taps - 1) * dilation input rows of each convolution, one input row of each transposed one, the last
//! 127 key and value rows of each transformer layer, and the position in the rotary table.

use super::ops::{Precision::*, *};
use super::{FRAME_SAMPLES, MAX_FRAMES};
use fuego_model::safetensors::SafetensorsStore;
use crate::ffi::*;
use fuego_kernels::*;
use std::collections::BTreeMap;
use std::ffi::c_void;

const LAYERS: usize = 8;
/// Parts of a whole line before the chunks of its convolution stack: the layers and the upsampling blocks.
pub(super) const BEFORE_CHUNKS: usize = LAYERS + 2;
/// Rows an attention query sees, itself included.
pub const WINDOW: usize = 128;
/// Entries of the main codebook, then of each of the nine residual ones.
pub(super) const BOOK_SIZES: [usize; 10] = [4096, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024];
const UPSAMPLE: usize = 2;
/// Rows of the convolution stack's input per frame.
const HOPS: usize = UPSAMPLE * UPSAMPLE;
const WIDTH: usize = 1536;
const STRIDES: [usize; 4] = [8, 8, 4, 2];

/// Largest activation of the convolution stack per frame, in values.
const VALUES_PER_FRAME: usize = FRAME_SAMPLES * (WIDTH >> STRIDES.len());

type Trace = Option<BTreeMap<String, Vec<f32>>>;

/// Rows of the joined codebooks, ten per frame. Codes beyond a codebook count as its last entry.
fn table_rows(frames: &[[u16; 10]]) -> Vec<i32> {
    let mut starts = [0; 10];
    for c in 1..10 {
        starts[c] = starts[c - 1] + BOOK_SIZES[c - 1];
    }
    frames.iter().flat_map(|f| (0..10).map(move |c| (starts[c] + (f[c] as usize).min(BOOK_SIZES[c] - 1)) as i32)).collect()
}

/// Doubles the rows, then a ConvNeXt block.
struct Upsample { up: DeviceBuf, bias: DeviceBuf, mix: ConvNext }

impl Upsample {
    fn load(store: &SafetensorsStore, i: usize) -> Result<Self, String> {
        let p = format!("quantizer.upsample.{i}");
        Ok(Self {
            up: upload(&by_tap(&read(store, &format!("{p}.0.conv.weight"), &[DIM, DIM, UPSAMPLE])?, DIM, DIM, UPSAMPLE, true))?,
            bias: load(store, &format!("{p}.0.conv.bias"), &[DIM])?,
            mix: ConvNext::load(store, &format!("{p}.1"))?,
        })
    }

    /// `t` rows of each line of `x`, `from` rows after the line's start, to `2 t` rows of `y`, in a stream
    /// after LEAD rows of each line; `x` is overwritten.
    fn run(&self, gpu: &Gpu, x: &Buf, from: usize, y: &Buf, wide: &Buf, t: usize, carry: &mut Option<Carry>) -> Result<(), String> {
        // A transposed convolution whose taps do not overlap: each input row writes its two rows.
        let (lines, lead) = (lines_of(carry), if carry.is_some() { LEAD } else { 0 });
        let (total, rows) = (lines * t, t * UPSAMPLE);
        let mut input = x.lines_as(F32, from, lines, t, DIM) as *const f32;
        let to = y.lines_as(F32, lead, lines, rows, DIM) as *mut f32;
        // The product needs rows without gaps.
        let out = if lines == 1 { to } else { wide.rows(total, lines * rows, DIM) };
        if lines > 1 && from > 0 {
            let joined = wide.rows(0, total, DIM);
            gpu.move_rows((input, from + t), (joined, t), DIM, lines, t)?;
            input = joined;
        }
        gpu.gemm(f32s(&self.up), input, out, UPSAMPLE * DIM, DIM, total, 0.0)?;
        ok("adding the bias", unsafe { fuego_codec_add_bias(out, f32s(&self.bias), DIM as i32, (lines * rows) as i32, gpu.stream) })?;
        if lines > 1 {
            gpu.move_rows((out, rows), (to, lead + rows), DIM, lines, rows)?;
        }
        self.mix.run(gpu, y, x, wide, t * UPSAMPLE, carry)
    }
}

struct Block { up: Conv, residuals: Vec<Residual>, stride: usize, out: usize, precision: Precision }

impl Block {
    fn load(store: &SafetensorsStore, i: usize, precision: Precision) -> Result<Self, String> {
        let (p, input, stride) = (format!("decoder.model.{}.block", i + 1), WIDTH >> i, STRIDES[i]);
        let out = input / 2;
        let residuals = DILATIONS.iter().enumerate()
            .map(|(r, &dilation)| Residual::load(store, &format!("{p}.{}.block", r + 2), out, dilation, precision))
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self { up: Conv::load_transposed(store, &p, 0, input, out, stride, precision)?, residuals, stride, out, precision })
    }

    /// `t` rows of each line of `x`, `skip` rows after the line's start, to `t * stride` rows of `y`, in a
    /// stream after LEAD rows of each line. `x` is overwritten.
    fn run(&self, gpu: &Gpu, x: &Buf, skip: usize, y: &Buf, t: usize, carry: &mut Option<Carry>) -> Result<(), String> {
        let p = self.precision;
        let (lead, history) = if carry.is_some() { (LEAD, self.up.history()) } else { (0, 0) };
        let lines = lines_of(carry);
        let x_rows = x.lines_as(p, skip, lines, t, self.up.input);
        if let Some(c) = carry {
            c.swap(gpu, x_rows, history, t, self.up.input * p.bytes())?;
        }
        self.up.apply_joined(gpu, (x_rows, skip), (y.lines_as(p, lead, lines, t * self.stride, self.out), lead), self.stride, lines, t, history)?;
        for r in &self.residuals {
            r.run(gpu, y, x, t * self.stride, carry)?;
        }
        Ok(())
    }
}

/// Earlier rows that the input of each block, and of the last convolution, must have for exact output
/// after them. The transposed convolution reads one more row than its outputs cover.
fn margins() -> [usize; STRIDES.len() + 1] {
    let mut rows = [TAPS - 1; STRIDES.len() + 1];
    for i in (0..STRIDES.len()).rev() {
        let after = rows[i + 1] + DILATIONS.iter().map(|d| (TAPS - 1) * d).sum::<usize>();
        rows[i] = after.div_ceil(STRIDES[i]) + 1;
    }
    rows
}

/// Bytes one stream carries over: keys and values per layer, then the rows before every convolution.
pub(super) fn stream_bytes(p: Precision) -> usize {
    let float32 = LAYERS * (WINDOW - 1) * 2 * DIM + 2 * (TAPS - 1) * DIM;
    let residuals = DILATIONS.iter().map(|d| (TAPS - 1) * d).sum::<usize>();
    let blocks = (0..STRIDES.len()).map(|i| (WIDTH >> i) + residuals * (WIDTH >> (i + 1))).sum::<usize>();
    float32 * 4 + ((TAPS - 1) * DIM + blocks + (TAPS - 1) * (WIDTH >> STRIDES.len())) * p.bytes()
}

/// Stores `rows` rows of `b` from row `from` on under `name`, after those already there.
fn record(trace: &mut Trace, gpu: &Gpu, name: &str, p: Precision, b: &Buf, from: usize, rows: usize, c: usize) -> Result<(), String> {
    let Some(t) = trace else { return Ok(()) };
    let (n, src) = (rows * c, b.rows_as(p, from, rows, c));
    let values = match p {
        F32 => gpu.download(src as *const f32, n)?,
        F16 => {
            let full = gpu.alloc(n * 4)?;
            let _idle = gpu.idle_at_end();
            ok("converting to FP32", unsafe { fuego_codec_to_float(src, full.ptr as *mut f32, n as i64, gpu.stream) })?;
            gpu.download(f32s(&full), n)?
        }
    };
    t.entry(name.to_string()).or_default().extend(values);
    Ok(())
}

/// Buffers for up to `frames` frames of the transformer and the upsampling: of one line, or of up to `lines`
/// streams together.
pub(super) struct Scratch { frames: usize, ids: DeviceBuf, x: Buf, y: Buf, wide: Buf, wide2: Buf }

impl Scratch {
    fn new(gpu: &Gpu, frames: usize, lines: usize) -> Result<Self, String> {
        // Each line has its own earlier rows before its new ones.
        let rows = lines * LEAD + frames * HOPS;
        let wide = (frames * HOPS * CONVNEXT).max((lines * (WINDOW - 1) + frames) * 3 * DIM);
        Ok(Self {
            frames,
            ids: gpu.alloc(frames * 40)?,
            x: Buf::new(gpu, rows * DIM)?,
            y: Buf::new(gpu, rows * DIM)?,
            wide: Buf::new(gpu, wide)?,
            wide2: Buf::new(gpu, frames * FFN)?,
        })
    }
}

pub(super) struct Decoder {
    books: DeviceBuf,
    rope: DeviceBuf,
    layers: Vec<Layer>,
    norm: DeviceBuf,
    upsample: Vec<Upsample>,
    first: Conv,
    blocks: Vec<Block>,
    last: Tail,
    /// For streams.
    scratch: Scratch,
    /// For whole lines, sized for the longest so far. Apart from `scratch`, so that streams can go on between the
    /// parts of a line.
    whole: Option<Scratch>,
    /// Hold nothing between two calls, or between two parts of a line.
    conv: [Buf; 2],
    precision: Precision,
}

impl Decoder {
    /// The transformer and the upsampling are always float32; `precision` is that of the convolution stack.
    pub fn load(gpu: &Gpu, store: &SafetensorsStore, precision: Precision) -> Result<Self, String> {
        let mut books = Vec::new();
        for (c, &size) in BOOK_SIZES.iter().enumerate() {
            let p = match c {
                0 => "quantizer.semantic_quantizer.quantizers.0".to_string(),
                _ => format!("quantizer.quantizer.quantizers.{}", c - 1),
            };
            books.extend(project_book(
                &read(store, &format!("{p}.codebook.weight"), &[size, CODE_DIM])?,
                &read(store, &format!("{p}.out_proj.weight"), &[DIM, CODE_DIM, 1])?,
                &read(store, &format!("{p}.out_proj.bias"), &[DIM])?,
            ));
        }
        let name = "quantizer.post_module.freqs_cis";
        let rope = upload_bytes(&read_as(store, name, "BF16", 2, &[MAX_FRAMES, 32, 2])?)?;
        let conv = || Buf::new(gpu, (CHUNK + MARGIN) * VALUES_PER_FRAME * precision.bytes() / 4);
        Ok(Self {
            books: upload(&books)?,
            rope,
            layers: (0..LAYERS).map(|i| Layer::load(store, &format!("quantizer.post_module.layers.{i}"))).collect::<Result<_, _>>()?,
            norm: load(store, "quantizer.post_module.norm.weight", &[DIM])?,
            upsample: (0..2).map(|i| Upsample::load(store, i)).collect::<Result<_, _>>()?,
            first: Conv::load_as(store, "decoder.model.0", WIDTH, DIM, TAPS, 1, precision)?,
            blocks: (0..STRIDES.len()).map(|i| Block::load(store, i, precision)).collect::<Result<_, _>>()?,
            last: Tail::load(store, "decoder.model.5", "decoder.model.6", WIDTH >> STRIDES.len(), precision)?,
            scratch: Scratch::new(gpu, CHUNK, MAX_STREAMS)?,
            whole: Some(Scratch::new(gpu, CHUNK, 1)?),
            conv: [conv()?, conv()?],
            precision,
        })
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Takes the buffers for a whole line of `frames` frames; `give_back` keeps them for the next one. The GPU
    /// must not be using them.
    pub fn take_whole(&mut self, gpu: &Gpu, frames: usize) -> Result<Scratch, String> {
        match self.whole.take().filter(|s| s.frames >= frames) {
            Some(s) => Ok(s),
            None => Scratch::new(gpu, frames.next_multiple_of(CHUNK), 1),
        }
    }

    /// Keeps the larger ones if a line in a pause of this one has left its own. The GPU must not be using them.
    pub fn give_back(&mut self, whole: Scratch) {
        if self.whole.as_ref().is_none_or(|s| s.frames < whole.frames) {
            self.whole = Some(whole);
        }
    }

    /// Part `part` of `BEFORE_CHUNKS + chunks(frames.len()).len()` of a whole line; appends the samples it makes.
    /// What one part leaves for the next is in `whole` only.
    pub fn decode_part(
        &self, gpu: &Gpu, whole: &Scratch, frames: &[[u16; 10]], part: usize, samples: &mut Vec<f32>, trace: &mut Trace,
    ) -> Result<(), String> {
        gpu.forget_error();
        let n = frames.len();
        let Scratch { ids, x, y, wide, wide2, .. } = whole;
        let mut keep = |name: &str, p, b: &Buf, from, rows, c| record(trace, gpu, name, p, b, from, rows, c);
        if part == 0 {
            gpu.fill(ids, &to_bytes(&table_rows(frames), i32::to_ne_bytes))?;
            ok("looking up the codes", unsafe { fuego_codec_embed(ids.ptr as *const i32, f32s(&self.books), x.rows(0, n, DIM), n as i32, gpu.stream) })?;
            keep("latent", F32, x, 0, n, DIM)?;
        }
        if part < LAYERS {
            self.layers[part].run(gpu, x, y, wide, wide2, &self.rope, WINDOW, n, &mut None)?;
            keep(&format!("layer.{part}"), F32, x, 0, n, DIM)?;
        } else if part == LAYERS {
            let p = x.rows(0, n, DIM);
            ok("the norm", unsafe { fuego_codec_norm(p, f32s(&self.norm), std::ptr::null(), p, n as i32, 0, RMS_EPS, gpu.stream) })?;
            keep("transformer", F32, x, 0, n, DIM)?;
            self.upsample[0].run(gpu, x, 0, y, wide, n, &mut None)?;
            keep("upsample.0", F32, y, 0, n * UPSAMPLE, DIM)?;
        } else if part == LAYERS + 1 {
            self.upsample[1].run(gpu, y, 0, x, wide, n * UPSAMPLE, &mut None)?;
            keep("upsample.1", F32, x, 0, n * HOPS, DIM)?;
        } else {
            let p = self.precision;
            let [mut a, mut b] = self.conv.each_ref();
            let (from, start, end) = chunks(n)[part - BEFORE_CHUNKS];
            // `lead` of the `t` rows come before the kept ones.
            let (mut t, mut lead) = ((end - from) * HOPS, (start - from) * HOPS);
            let history = self.first.history().min(from * HOPS);
            let (before, rows) = (from * HOPS - history, history + t);
            let mut input = x.rows(before, rows, DIM) as *const c_void;
            if p == F16 {
                let half = b.rows_as(p, 0, rows, DIM);
                ok("converting to FP16", unsafe { fuego_codec_to_half(input as *const f32, half, (rows * DIM) as i64, gpu.stream) })?;
                input = half;
            }
            let input = unsafe { (input as *const u8).add(history * DIM * p.bytes()) } as *const c_void;
            self.first.apply(gpu, input, a.rows_as(p, 0, t, WIDTH), t, history, false)?;
            keep("decoder.0", p, a, lead, t - lead, WIDTH)?;
            let margins = margins();
            for (i, block) in self.blocks.iter().enumerate() {
                let skip = lead.saturating_sub(margins[i]);
                block.run(gpu, a, skip, b, t - skip, &mut None)?;
                (a, b) = (b, a);
                (t, lead) = ((t - skip) * STRIDES[i], (lead - skip) * STRIDES[i]);
                keep(&format!("decoder.{}", i + 1), p, a, lead, t - lead, block.out)?;
            }
            let skip = lead.saturating_sub(margins[STRIDES.len()]);
            (t, lead) = (t - skip, lead - skip);
            self.last.run(gpu, a.rows_as(p, skip, t, self.last.input), 0, b.rows(0, t, 1), 1, t, 0)?;
            samples.extend(gpu.download(b.rows(lead, t - lead, 1), t - lead)?);
        }
        // Read here, so that the error of a stream in the next pause is not taken for one of this line.
        ok("a kernel launch", unsafe { fuego_cuda_last_error() })
    }

    /// The samples that follow what each stream has had: `frames` holds the same number of frames for
    /// every line, at most CHUNK in all, and the samples come line after line. A line is its memory,
    /// `stream_bytes` that are zeros before its first frame, and the frames it has had. The trace is for a
    /// single line only.
    pub fn decode_next(
        &mut self, gpu: &Gpu, lines: Vec<(&DeviceBuf, usize)>, frames: &[[u16; 10]], trace: &mut Trace,
    ) -> Result<Vec<f32>, String> {
        gpu.forget_error();
        let (count, total, p) = (lines.len(), frames.len(), self.precision);
        let n = total / count;
        assert!(total <= CHUNK && n * count == total && count <= MAX_STREAMS, "{total} frames for {count} streams in one step");
        let bytes = lines[0].0.bytes;
        let mut carry = Some(Carry::new(lines));
        let Scratch { ids, x, y, wide, wide2, .. } = &self.scratch;
        let mut keep = |name: &str, p, b: &Buf, from, rows, c| if count == 1 { record(trace, gpu, name, p, b, from, rows, c) } else { Ok(()) };
        gpu.fill(ids, &to_bytes(&table_rows(frames), i32::to_ne_bytes))?;
        ok("looking up the codes", unsafe { fuego_codec_embed(ids.ptr as *const i32, f32s(&self.books), x.rows(0, total, DIM), total as i32, gpu.stream) })?;
        keep("latent", F32, x, 0, n, DIM)?;
        for (i, layer) in self.layers.iter().enumerate() {
            layer.run(gpu, x, y, wide, wide2, &self.rope, WINDOW, n, &mut carry)?;
            keep(&format!("layer.{i}"), F32, x, 0, n, DIM)?;
        }
        let latent = x.rows(0, total, DIM);
        ok("the norm", unsafe { fuego_codec_norm(latent, f32s(&self.norm), std::ptr::null(), latent, total as i32, 0, RMS_EPS, gpu.stream) })?;
        keep("transformer", F32, x, 0, n, DIM)?;
        self.upsample[0].run(gpu, x, 0, y, wide, n, &mut carry)?;
        keep("upsample.0", F32, y, LEAD, n * UPSAMPLE, DIM)?;
        self.upsample[1].run(gpu, y, LEAD, x, wide, n * UPSAMPLE, &mut carry)?;
        keep("upsample.1", F32, x, LEAD, n * HOPS, DIM)?;

        // From here on every line of an activation starts with LEAD rows for its history.
        let [mut a, mut b] = self.conv.each_ref();
        let mut t = n * HOPS;
        let mut input = x.lines_as(F32, LEAD, count, t, DIM);
        if p == F16 {
            let half = b.lines_as(p, LEAD, count, t, DIM);
            // All rows from the first new one on; the gaps are filled below.
            let values = (count * (LEAD + t) - LEAD) * DIM;
            ok("converting to FP16", unsafe { fuego_codec_to_half(input as *const f32, half, values as i64, gpu.stream) })?;
            input = half;
        }
        let history = self.first.history();
        carry.as_mut().unwrap().swap(gpu, input, history, t, DIM * p.bytes())?;
        self.first.apply_lines(gpu, (input, LEAD), (a.lines_as(p, LEAD, count, t, WIDTH), LEAD), count, t, history, false)?;
        keep("decoder.0", p, a, LEAD, t, WIDTH)?;
        for (i, block) in self.blocks.iter().enumerate() {
            block.run(gpu, a, LEAD, b, t, &mut carry)?;
            (a, b) = (b, a);
            t *= STRIDES[i];
            keep(&format!("decoder.{}", i + 1), p, a, LEAD, t, block.out)?;
        }
        let (rows, c) = (a.lines_as(p, LEAD, count, t, self.last.input), carry.as_mut().unwrap());
        c.swap(gpu, rows, TAPS - 1, t, self.last.input * p.bytes())?;
        assert_eq!(c.used, bytes, "a stream carries all of its memory over");
        let out = b.rows(0, count * t, 1);
        self.last.run(gpu, rows, LEAD, out, count, t, TAPS - 1)?;
        let samples = gpu.download(out, count * t)?;
        ok("a kernel launch", unsafe { fuego_cuda_last_error() })?;
        Ok(samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_select_rows_and_saturate() {
        let mut f = [0u16; 10];
        assert_eq!(table_rows(&[f]), [0, 4096, 5120, 6144, 7168, 8192, 9216, 10240, 11264, 12288]);
        f[0] = 4095;
        f[1] = 1024;
        f[9] = u16::MAX;
        let rows = table_rows(&[[0; 10], f]);
        assert_eq!((rows[10], rows[11], rows[19]), (4095, 5119, 13311));
    }

    /// The first convolution reads the real earlier rows, so it needs no margin.
    #[test]
    fn margin_covers_the_receptive_field() {
        assert_eq!(margins(), [13, 15, 32, 43, 6]);
        assert!(margins()[0] <= MARGIN * HOPS);
    }

    #[test]
    fn head_holds_every_convolution_history() {
        let residual = (0..STRIDES.len()).map(|i| (TAPS - 1) * DILATIONS[2] * (WIDTH >> (i + 1)));
        let transposed = (0..STRIDES.len()).map(|i| WIDTH >> i);
        let first_and_depthwise = [(TAPS - 1) * DIM];
        assert_eq!(residual.chain(transposed).chain(first_and_depthwise).max(), Some(HEAD));
        // The attention's history does not fit there; a stream leaves room for it in `wide`.
        assert!((WINDOW - 1) * 2 * DIM > HEAD && (WINDOW - 1 + CHUNK) * 3 * DIM <= CHUNK * HOPS * CONVNEXT);
    }

    #[test]
    fn a_stream_and_its_history_fit() {
        assert_eq!((stream_bytes(F16), stream_bytes(F32)), (8_616_064, 8_859_904));
        // The margin that `decode` runs again leaves room for LEAD rows before a whole step.
        let mut rows = HOPS;
        for (i, stride) in STRIDES.iter().enumerate() {
            rows *= stride;
            assert!((MAX_STREAMS * LEAD + CHUNK * rows) * (WIDTH >> (i + 1)) <= (CHUNK + MARGIN) * VALUES_PER_FRAME);
        }
        assert!((MAX_STREAMS * LEAD + CHUNK * HOPS) * WIDTH <= (CHUNK + MARGIN) * VALUES_PER_FRAME);
    }

    #[test]
    fn activations_fit_the_convolution_buffers() {
        let mut rows = HOPS;
        // The last convolution writes float32 samples, also into FP16 buffers.
        assert!(rows * WIDTH <= VALUES_PER_FRAME && FRAME_SAMPLES * 4 <= VALUES_PER_FRAME * 2);
        for (i, stride) in STRIDES.iter().enumerate() {
            rows *= stride;
            assert!(rows * (WIDTH >> (i + 1)) <= VALUES_PER_FRAME);
        }
        assert_eq!(rows, FRAME_SAMPLES);
    }
}
