//! Buffers, weights and layers the codec's decoder and encoder share.

use fuego_model::safetensors::SafetensorsStore;
use crate::ffi::*;
use crate::spark::{CONV_COLS, CONV_PANEL, SLICE_BYTES};
use fuego_kernels::*;
use std::ffi::c_void;

/// Width of the transformers and of the ConvNeXt blocks.
pub(super) const DIM: usize = 1024;
pub(super) const FFN: usize = 3072;
pub(super) const CONVNEXT: usize = 4096;
pub(super) const CODE_DIM: usize = 8;
pub(super) const TAPS: usize = 7;
pub(super) const DILATIONS: [usize; 3] = [1, 3, 9];
pub(super) const RMS_EPS: f32 = 1e-5;
pub(super) const LAYER_NORM_EPS: f32 = 1e-6;

/// Frames the convolution stack handles at once; bounds its memory.
pub(super) const CHUNK: usize = crate::spark::CODEC_FRAMES;
/// Earlier frames each chunk runs again, enough to cover what its samples depend on.
pub(super) const MARGIN: usize = 4;
/// Values before row 0 of every buffer: the longest history of a convolution, 54 rows of 768.
pub(super) const HEAD: usize = (TAPS - 1) * DILATIONS[2] * 768;

/// Rows kept free before the new ones of each line in the buffers of a stream: the longest history of a
/// convolution, in whole steps of every transposed one (`Conv::apply_joined`).
pub(super) const LEAD: usize = ((TAPS - 1) * DILATIONS[2]).next_multiple_of(8);
/// Bytes of a rotary table row: cos and sin in BF16 for the 32 pairs of a head.
const ROPE_ROW: usize = 32 * 2 * 2;

/// Lines one call of a stream takes at most.
pub const MAX_STREAMS: usize = crate::spark::MAX_LINES;

/// What the streams of a call carry from call to call, during one call. Every operation takes its part in
/// the order the operations run, which is the same in every call.
pub(super) struct Carry<'a> {
    /// Memory and position of each line.
    lines: Vec<(&'a DeviceBuf, usize)>,
    pub used: usize,
}

impl<'a> Carry<'a> {
    pub fn new(lines: Vec<(&'a DeviceBuf, usize)>) -> Self {
        assert!((1..=MAX_STREAMS).contains(&lines.len()), "{} streams in one call", lines.len());
        Self { lines, used: 0 }
    }

    /// Puts the `rows` rows that came before the `t` rows at `x` in front of them, and keeps the last
    /// `rows` of them all for the next call. Of several lines, `x` is the first new row of the first, and
    /// each has LEAD rows before its new ones.
    pub fn swap(&mut self, gpu: &Gpu, x: *mut c_void, rows: usize, t: usize, width: usize) -> Result<(), String> {
        self.swap_part(gpu, x, rows, t, width, width, LEAD)
    }

    /// The same for `width` bytes of rows that are `pitch` bytes apart, and `lead` rows before each line.
    #[allow(clippy::too_many_arguments)]
    fn swap_part(&mut self, gpu: &Gpu, x: *mut c_void, rows: usize, t: usize, width: usize, pitch: usize, lead: usize) -> Result<(), String> {
        let from = self.used;
        self.used += rows * width;
        let kept: Vec<_> = self.lines.iter().map(|(memory, _)| {
            assert!(self.used <= memory.bytes, "a stream's memory holds {} bytes, not {}", memory.bytes, self.used);
            unsafe { (memory.ptr as *mut u8).add(from) as *mut c_void }
        }).collect();
        let (r, n, w, p) = (rows as i32, t as i32, width as i64, pitch as i64);
        ok("carrying rows over", match kept[..] {
            [one] => unsafe { fuego_codec_carry(x, one, r, n, w, p, gpu.stream) },
            _ => unsafe { fuego_codec_lines_carry(x, kept.as_ptr(), kept.len() as i32, ((lead + t) * pitch) as i64, r, n, w, p, gpu.stream) },
        })
    }
}

/// Lines of a call: one, unless streams are decoded together.
pub(super) fn lines_of(carry: &Option<Carry>) -> usize {
    carry.as_ref().map_or(1, |c| c.lines.len())
}

/// The stream and cuBLAS handle of one loaded codec; its decoder and encoder share them. The stream is apart from
/// the default one, so that kernels and copies of the codec and the engine do not wait for each other: after loading,
/// everything the codec copies or clears goes through this. They still wait where GPU memory is taken or freed, which
/// may wait for all streams: in the first call of a stream, and when a buffer has to grow. The
/// first `encode` also loads the encoder's weights through the default stream.
pub(super) struct Gpu { pub stream: CudaStream, blas: *mut c_void }

unsafe impl Send for Gpu {}

impl Gpu {
    pub fn new() -> Result<Self, String> {
        let (mut stream, mut blas) = (std::ptr::null_mut(), std::ptr::null_mut());
        ok("creating a stream", unsafe { fuego_codec_open(&mut stream, &mut blas) })?;
        Ok(Self { stream, blas })
    }

    /// Host bytes to the device; they are read when this returns. Unlike `DeviceBuf::copy_from_slice` it does not
    /// panic: a failed copy must not end the thread that serves every line.
    pub fn send(&self, to: *mut c_void, v: &[u8]) -> Result<(), String> {
        let _idle = self.idle_at_end();
        ok("copy to device", unsafe { fuego_codec_copy(to, v.as_ptr() as *const c_void, v.len() as i64, self.stream) })?;
        self.wait()
    }

    /// The same to the start of a buffer, if they fit.
    pub fn fill(&self, b: &DeviceBuf, v: &[u8]) -> Result<(), String> {
        if v.len() > b.bytes {
            return Err(format!("codec: {} bytes do not fit a buffer of {}", v.len(), b.bytes));
        }
        self.send(b.ptr, v)
    }

    /// GPU memory. If there is none, the caller's other new buffers go next, so the stream is waited for.
    pub fn alloc(&self, bytes: usize) -> Result<DeviceBuf, String> {
        try_alloc(bytes).inspect_err(|_| drop(self.idle_at_end()))
    }

    pub fn clear(&self, b: &DeviceBuf) -> Result<(), String> {
        ok("clearing a buffer", unsafe { fuego_codec_clear(b.ptr, b.bytes as i64, self.stream) })
    }

    /// `n` values on the host, once everything launched so far is done.
    pub fn download<T: Copy + Default>(&self, src: *const T, n: usize) -> Result<Vec<T>, String> {
        let mut out = vec![T::default(); n];
        let _idle = self.idle_at_end();
        ok("copy to host", unsafe { fuego_codec_copy(out.as_mut_ptr() as *mut c_void, src as *const c_void, std::mem::size_of_val(&out[..]) as i64, self.stream) })?;
        self.wait()?;
        Ok(out)
    }

    pub fn wait(&self) -> Result<(), String> {
        ok("waiting for the GPU", unsafe { fuego_codec_wait(self.stream) })
    }

    /// Waits for the stream when it is dropped. Declared after buffers, it goes before them: an early return with an
    /// error then frees nothing that a kernel still uses.
    pub fn idle_at_end(&self) -> Idle<'_> {
        Idle(self)
    }

    /// Drops an error that an earlier call on this thread left: CUDA keeps it until it is read, and a
    /// call that ended early did not. Without this the next good call would report it as its own.
    pub fn forget_error(&self) {
        unsafe { fuego_cuda_last_error() };
    }

    /// Copies `t` rows of `c` values of each line; `from` and `to` are (first row of the first line, rows
    /// from one line to the next).
    pub fn move_rows(&self, from: (*const f32, usize), to: (*mut f32, usize), c: usize, lines: usize, t: usize) -> Result<(), String> {
        ok("moving rows", unsafe { fuego_codec_move_rows(from.0, from.1 as i32, to.0, to.1 as i32, c as i32, lines as i32, t as i32, self.stream) })
    }

    /// y = beta * y + x W^T for `t` rows, W being [m, k].
    pub fn gemm(&self, w: *const f32, x: *const f32, y: *mut f32, m: usize, k: usize, t: usize, beta: f32) -> Result<(), String> {
        ok("matrix product", unsafe { fuego_codec_gemm(w, x, y, m as i32, k as i32, t as i32, beta, self.blas) })
    }
}

pub(super) struct Idle<'a>(&'a Gpu);

impl Drop for Idle<'_> {
    fn drop(&mut self) {
        let _ = self.0.wait(); // the call already has its error, or everything is done
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe { fuego_codec_close(self.stream, self.blas) }
    }
}

/// Number format of the decoder's convolution stack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Precision { F32, F16 }

impl Precision {
    pub fn bytes(self) -> usize {
        match self { Self::F32 => 4, Self::F16 => 2 }
    }

    /// Outputs that the convolution kernel's weights are grouped by.
    fn panel(self) -> usize {
        match self { Self::F32 => CONV_COLS, Self::F16 => CONV_PANEL }
    }
}

/// float32 rows with zeros before row 0. No operation writes the head.
pub(super) struct Buf { mem: DeviceBuf, values: usize }

impl Buf {
    pub fn new(gpu: &Gpu, values: usize) -> Result<Self, String> {
        let mem = gpu.alloc((HEAD + values) * 4)?;
        gpu.clear(&mem).inspect_err(|_| drop(gpu.idle_at_end()))?;
        Ok(Self { mem, values })
    }

    /// Pointer to `count` rows of `c` values from row `first` on.
    pub fn rows(&self, first: usize, count: usize, c: usize) -> *mut f32 {
        assert!((first + count) * c <= self.values, "rows {first}+{count} of {c} do not fit {} values", self.values);
        unsafe { (self.mem.ptr as *mut f32).add(HEAD + first * c) }
    }

    /// Like `rows`, for a buffer that holds values of precision `p` from row 0 on.
    pub fn rows_as(&self, p: Precision, first: usize, count: usize, c: usize) -> *mut c_void {
        assert!((first + count) * c * p.bytes() <= self.values * 4, "rows {first}+{count} of {c} do not fit");
        unsafe { (self.mem.ptr as *mut u8).add(HEAD * 4 + first * c * p.bytes()) as *mut c_void }
    }
}

impl Buf {
    /// Row `lead` of a buffer that holds `lead + t` rows of each of `lines` lines, one after another.
    pub fn lines_as(&self, p: Precision, lead: usize, lines: usize, t: usize, c: usize) -> *mut c_void {
        self.rows_as(p, 0, lines * (lead + t), c);
        self.rows_as(p, lead, t, c)
    }
}

pub(super) fn to_bytes<T: Copy, const N: usize>(v: &[T], bytes: fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|&x| bytes(x)).collect()
}

/// For loading: on the default stream, and there when this returns, so any stream may read it.
pub(super) fn upload_bytes(v: &[u8]) -> Result<DeviceBuf, String> {
    let b = try_alloc(v.len())?;
    ok("copy to device", unsafe { spark_cuda_memcpy_h2d(b.ptr, v.as_ptr() as *const c_void, v.len()) })?;
    ok("loading", unsafe { spark_cuda_sync() })?;
    Ok(b)
}

pub(super) fn upload(v: &[f32]) -> Result<DeviceBuf, String> {
    upload_bytes(&to_bytes(v, f32::to_ne_bytes))
}

pub(super) fn ok(what: &str, rc: i32) -> Result<(), String> {
    if rc == 0 { Ok(()) } else { Err(format!("codec: {what} failed with status {rc}")) }
}

pub(super) fn read_as(store: &SafetensorsStore, name: &str, dtype: &str, size: usize, shape: &[usize]) -> Result<Vec<u8>, String> {
    let m = store.meta(name)?;
    if m.dtype != dtype || m.shape != shape {
        return Err(format!("{name}: expected {dtype} {shape:?}, found {} {:?}", m.dtype, m.shape));
    }
    let (want, [from, to]) = (shape.iter().product::<usize>() * size, m.data_offsets);
    if to.checked_sub(from) != Some(want) {
        return Err(format!("{name}: {dtype} {shape:?} needs {want} bytes, the file gives {from}..{to}"));
    }
    store.read_bytes(name)
}

pub(super) fn read(store: &SafetensorsStore, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
    Ok(read_as(store, name, "F32", 4, shape)?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}

pub(super) fn load(store: &SafetensorsStore, name: &str, shape: &[usize]) -> Result<DeviceBuf, String> {
    upload(&read(store, name, shape)?)
}

pub(super) fn f32s(b: &DeviceBuf) -> *const f32 {
    b.ptr as *const f32
}

/// [a, b, taps] to [taps, out, in]. A convolution's weight has the output channels first, a
/// transposed one's the input channels.
pub(super) fn by_tap(w: &[f32], a: usize, b: usize, taps: usize, transposed: bool) -> Vec<f32> {
    let (out, input) = if transposed { (b, a) } else { (a, b) };
    let mut r = Vec::with_capacity(w.len());
    for k in 0..taps {
        for o in 0..out {
            r.extend((0..input).map(|i| {
                let (x, y) = if transposed { (i, o) } else { (o, i) };
                w[(x * b + y) * taps + k]
            }));
        }
    }
    r
}

/// [out, input, taps] to [taps / stride, out, stride, input]: one matrix per step, from its joined
/// rows, the oldest step first.
fn by_stride(w: &[f32], out: usize, input: usize, taps: usize, stride: usize) -> Vec<f32> {
    let mut r = Vec::with_capacity(w.len());
    for step in 0..taps / stride {
        for o in 0..out {
            for k in 0..stride {
                r.extend((0..input).map(|i| w[(o * input + i) * taps + step * stride + k]));
            }
        }
    }
    r
}

/// Every codebook entry after its output projection: [entries, DIM].
pub(super) fn project_book(book: &[f32], w: &[f32], bias: &[f32]) -> Vec<f32> {
    book.chunks_exact(CODE_DIM)
        .flat_map(|e| w.chunks_exact(CODE_DIM).zip(bias).map(move |(w, b)| w.iter().zip(e).map(|(x, y)| x * y).sum::<f32>() + b))
        .collect()
}

/// (first frame to run, first frame to keep, end) of each pass of the convolution stack.
pub(super) fn chunks(frames: usize) -> Vec<(usize, usize, usize)> {
    (0..frames).step_by(CHUNK).map(|s| (s.saturating_sub(MARGIN), s, (s + CHUNK).min(frames))).collect()
}

/// [taps, out, in] to the order the kernel reads: [panel of outputs, slice, tap], then [channel, output]
/// for float32 and [output, channel] for FP16, with zeros where the last panel or slice is not full.
fn pack(w: &[f32], out: usize, input: usize, taps: usize, p: Precision) -> Vec<f32> {
    let (slice, panel) = (SLICE_BYTES / p.bytes(), p.panel());
    let (blocks, slices) = (out.div_ceil(panel), input.div_ceil(slice));
    let mut r = Vec::with_capacity(blocks * slices * taps * slice * panel);
    for b in 0..blocks {
        for s in 0..slices {
            for k in 0..taps {
                let at = |o: usize, i: usize| {
                    let (o, i) = (b * panel + o, s * slice + i);
                    if o < out && i < input { w[(k * out + o) * input + i] } else { 0.0 }
                };
                match p {
                    Precision::F32 => (0..slice).for_each(|i| r.extend((0..panel).map(|o| at(o, i)))),
                    Precision::F16 => (0..panel).for_each(|o| r.extend((0..slice).map(|i| at(o, i)))),
                }
            }
        }
    }
    r
}

fn upload_as(v: &[f32], p: Precision) -> Result<DeviceBuf, String> {
    let full = upload(v)?;
    if p == Precision::F32 {
        return Ok(full);
    }
    let half = try_alloc(v.len() * 2)?;
    // At load, on the default stream, and waited for.
    ok("converting to FP16", unsafe { fuego_codec_to_half(f32s(&full), half.ptr, v.len() as i64, std::ptr::null_mut()) })?;
    ok("conversion to FP16", unsafe { spark_cuda_sync() })?;
    Ok(half)
}

/// The kernels do not know what lies before the one line they get. Whatever row it starts at, HEAD
/// values of its buffer come before it.
fn history_fits(history: usize, input: usize) -> Result<(), String> {
    if history * input <= HEAD { Ok(()) } else { Err(format!("codec: {history} earlier rows of {input} values; a buffer has room for {HEAD} values")) }
}

/// A causal convolution, optionally with the Snake that precedes it.
pub(super) struct Conv {
    w: DeviceBuf, bias: DeviceBuf, alpha: Option<DeviceBuf>, taps: usize, dilation: usize, pub out: usize, pub input: usize,
    precision: Precision,
}

impl Conv {
    pub fn load_as(
        store: &SafetensorsStore, name: &str, out: usize, input: usize, taps: usize, dilation: usize, precision: Precision,
    ) -> Result<Self, String> {
        let w = read(store, &format!("{name}.conv.weight"), &[out, input, taps])?;
        Ok(Self {
            w: upload_as(&pack(&by_tap(&w, out, input, taps, false), out, input, taps, precision), precision)?,
            bias: load(store, &format!("{name}.conv.bias"), &[out])?,
            alpha: None, taps, dilation, out, input, precision,
        })
    }

    /// The Snake `{prefix}.{index}` and the convolution after it.
    pub fn load_with_snake(
        store: &SafetensorsStore, prefix: &str, index: usize, out: usize, input: usize, taps: usize, dilation: usize, precision: Precision,
    ) -> Result<Self, String> {
        let alpha = Some(load_snake(store, &format!("{prefix}.{index}"), input)?);
        Ok(Self { alpha, ..Self::load_as(store, &format!("{prefix}.{}", index + 1), out, input, taps, dilation, precision)? })
    }

    /// The Snake `{prefix}.{index}` and the transposed convolution of 2 * `stride` taps after it, as a
    /// convolution to `stride * out` channels: input row i writes the output rows of steps i and
    /// i + 1, and the part beyond the last input row is dropped.
    pub fn load_transposed(
        store: &SafetensorsStore, prefix: &str, index: usize, input: usize, out: usize, stride: usize, precision: Precision,
    ) -> Result<Self, String> {
        let name = format!("{prefix}.{}", index + 1);
        let w = by_tap(&read(store, &format!("{name}.conv.weight"), &[input, out, 2 * stride])?, input, out, 2 * stride, true);
        // Tap 0 of the kernel is the oldest row.
        let (new, old) = w.split_at(stride * out * input);
        Ok(Self {
            w: upload_as(&pack(&[old, new].concat(), stride * out, input, 2, precision), precision)?,
            bias: upload(&read(store, &format!("{name}.conv.bias"), &[out])?.repeat(stride))?,
            alpha: Some(load_snake(store, &format!("{prefix}.{index}"), input)?),
            taps: 2, dilation: 1, out: stride * out, input, precision,
        })
    }

    /// A convolution of `taps` = `stride` or twice that, optionally with the Snake `snake` before it, as
    /// a convolution over joined rows of `stride * input` channels: output row i reads the input rows
    /// of step i and, with the longer kernel, those of step i - 1.
    pub fn load_strided(
        store: &SafetensorsStore, snake: Option<&str>, name: &str, out: usize, input: usize, taps: usize, stride: usize, precision: Precision,
    ) -> Result<Self, String> {
        let w = by_stride(&read(store, &format!("{name}.conv.weight"), &[out, input, taps])?, out, input, taps, stride);
        let alpha = |snake| upload(&read(store, &format!("{snake}.alpha"), &[1, input, 1])?.repeat(stride));
        let (steps, joined) = (taps / stride, stride * input);
        Ok(Self {
            w: upload_as(&pack(&w, out, joined, steps, precision), precision)?,
            bias: load(store, &format!("{name}.conv.bias"), &[out])?,
            alpha: snake.map(alpha).transpose()?,
            taps: steps, dilation: 1, out, input: joined, precision,
        })
    }

    pub fn history(&self) -> usize {
        (self.taps - 1) * self.dilation
    }

    /// `x` and `y` are (first new row of the first line, rows that each line has before its new ones).
    fn args(&self, x: (*const c_void, usize), y: (*mut c_void, usize), lines: usize, t: usize, history: usize) -> CodecConvArgs {
        let b = self.precision.bytes();
        // A single line may read its history from before its rows; it has no neighbor there.
        let (x_lead, y_lead) = if lines == 1 { (0, 0) } else { (x.1, y.1) };
        let (x, y) = unsafe { ((x.0 as *const u8).sub(x_lead * self.input * b), (y.0 as *mut u8).sub(y_lead * self.out * b)) };
        CodecConvArgs {
            x: x as *const c_void, w: self.w.ptr, alpha: self.alpha.as_ref().map_or(std::ptr::null(), f32s), bias: f32s(&self.bias),
            y: y as *mut c_void, lines: lines as i32, t: t as i32, input: self.input as i32, out: self.out as i32,
            taps: self.taps as i32, dilation: self.dilation as i32, history: history as i32, add: 0,
            x_rows: (x_lead + t) as i32, x_start: x_lead as i32, y_rows: (y_lead + t) as i32, y_start: y_lead as i32,
            half: (self.precision == Precision::F16) as i32,
        }
    }

    /// y = conv(snake(x)) + bias in the convolution's precision; with `add`, on top of what is in y.
    /// `history` rows before x are read, earlier ones count as silence.
    pub fn apply(&self, gpu: &Gpu, x: *const c_void, y: *mut c_void, t: usize, history: usize, add: bool) -> Result<(), String> {
        self.apply_lines(gpu, (x, 0), (y, 0), 1, t, history, add)
    }

    /// `apply_lines` for a transposed convolution: `y` has `stride` rows for each output row here, and its
    /// lead counts those rows.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_joined(
        &self, gpu: &Gpu, x: (*const c_void, usize), y: (*mut c_void, usize), stride: usize, lines: usize, t: usize, history: usize,
    ) -> Result<(), String> {
        history_fits(history, self.input)?;
        let mut args = self.args(x, (y.0, 0), lines, t, history);
        if lines > 1 {
            // The gap before each line has to be whole output rows; the first line's first row stays where it is.
            if y.1 % stride != 0 {
                return Err(format!("codec: {} rows before a line are no multiple of the stride {stride}", y.1));
            }
            args.y_rows = (y.1 / stride + t) as i32;
        }
        ok("convolution", unsafe { fuego_codec_conv(&args, gpu.stream) })
    }

    /// `apply` for `t` rows of each of several lines; `x` and `y` as in `args`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_lines(
        &self, gpu: &Gpu, x: (*const c_void, usize), y: (*mut c_void, usize), lines: usize, t: usize, history: usize, add: bool,
    ) -> Result<(), String> {
        history_fits(history, self.input)?;
        let args = CodecConvArgs { add: add as i32, ..self.args(x, y, lines, t, history) };
        ok("convolution", unsafe { fuego_codec_conv(&args, gpu.stream) })
    }
}

/// tanh(conv(snake(x)) + bias) onto the one output channel.
pub(super) struct Tail { w: DeviceBuf, bias: DeviceBuf, alpha: DeviceBuf, pub input: usize, precision: Precision }

impl Tail {
    pub fn load(store: &SafetensorsStore, snake: &str, conv: &str, input: usize, precision: Precision) -> Result<Self, String> {
        let w = read(store, &format!("{conv}.conv.weight"), &[1, input, TAPS])?;
        Ok(Self {
            w: upload(&by_tap(&w, 1, input, TAPS, false))?,
            bias: load(store, &format!("{conv}.conv.bias"), &[1])?,
            alpha: load_snake(store, snake, input)?,
            input, precision,
        })
    }

    /// `t` rows of each line of `x`, with `history` rows before them, to `t` float32 samples of each.
    /// `x` is the first new row of the first line; each has `lead` rows before its new ones.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, gpu: &Gpu, x: *const c_void, lead: usize, y: *mut f32, lines: usize, t: usize, history: usize) -> Result<(), String> {
        history_fits(history, self.input)?;
        let lead = if lines == 1 { 0 } else { lead };
        let x = unsafe { (x as *const u8).sub(lead * self.input * self.precision.bytes()) } as *const c_void;
        let rows = t as i32;
        let args = CodecConvArgs {
            x, w: self.w.ptr, alpha: f32s(&self.alpha), bias: f32s(&self.bias), y: y as *mut c_void,
            lines: lines as i32, t: rows, input: self.input as i32, out: 1, taps: TAPS as i32, dilation: 1,
            x_rows: lead as i32 + rows, x_start: lead as i32, history: history as i32, y_rows: rows, y_start: 0, add: 0,
            half: (self.precision == Precision::F16) as i32,
        };
        ok("last convolution", unsafe { fuego_codec_tail(&args, gpu.stream) })
    }
}

fn load_snake(store: &SafetensorsStore, name: &str, c: usize) -> Result<DeviceBuf, String> {
    load(store, &format!("{name}.alpha"), &[1, c, 1])
}

pub(super) struct Layer {
    attn_norm: DeviceBuf, qkv: DeviceBuf, o: DeviceBuf, attn_scale: DeviceBuf,
    ffn_norm: DeviceBuf, gate: DeviceBuf, up: DeviceBuf, down: DeviceBuf, ffn_scale: DeviceBuf,
}

impl Layer {
    pub fn load(store: &SafetensorsStore, prefix: &str) -> Result<Self, String> {
        let get = |n: &str, shape: &[usize]| load(store, &format!("{prefix}.{n}"), shape);
        Ok(Self {
            attn_norm: get("attention_norm.weight", &[DIM])?,
            qkv: get("attention.wqkv.weight", &[3 * DIM, DIM])?,
            o: get("attention.wo.weight", &[DIM, DIM])?,
            attn_scale: get("attention_layer_scale.gamma", &[DIM])?,
            ffn_norm: get("ffn_norm.weight", &[DIM])?,
            gate: get("feed_forward.w1.weight", &[FFN, DIM])?,
            up: get("feed_forward.w3.weight", &[FFN, DIM])?,
            down: get("feed_forward.w2.weight", &[DIM, FFN])?,
            ffn_scale: get("ffn_layer_scale.gamma", &[DIM])?,
        })
    }

    /// Updates `t` rows of each line of `x` in place, without gaps between the lines. `a` [t, DIM], `wide`
    /// and `wide2` [t, FFN] are scratch; a query sees `window` rows, itself included. A stream carries the
    /// keys and values of `window - 1` rows, which need as many more rows of `wide` per line.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self, gpu: &Gpu, x: &Buf, a: &Buf, wide: &Buf, wide2: &Buf, rope: &DeviceBuf, window: usize, t: usize, carry: &mut Option<Carry>,
    ) -> Result<(), String> {
        let start: Vec<i32> = carry.as_ref().map_or(vec![0], |c| c.lines.iter().map(|l| l.1 as i32).collect());
        let last = *start.iter().max().unwrap() as usize + t;
        assert!(last * ROPE_ROW <= rope.bytes, "position {last} is beyond the rotary table");
        let (lines, lead, each) = (start.len(), if carry.is_some() { window - 1 } else { 0 }, t);
        let qkv = wide.lines_as(Precision::F32, lead, lines, t, 3 * DIM) as *mut f32;
        // The product needs rows without gaps.
        let t = lines * t;
        let joined = if lines == 1 { qkv } else { wide2.rows(0, t, 3 * DIM) };
        let (x, a, wide, wide2) = (x.rows(0, t, DIM), a.rows(0, t, DIM), wide.rows(0, t, FFN), wide2.rows(0, t, FFN));
        let (n, null) = (t as i32, std::ptr::null());
        unsafe {
            ok("the norm", fuego_codec_norm(x, f32s(&self.attn_norm), null, a, n, 0, RMS_EPS, gpu.stream))?;
            gpu.gemm(f32s(&self.qkv), a, joined, 3 * DIM, DIM, t, 0.0)?;
            ok("rotary table", fuego_codec_rope(joined, rope.ptr, start.as_ptr(), lines as i32, each as i32, gpu.stream))?;
            if lines > 1 {
                gpu.move_rows((joined, each), (qkv, lead + each), 3 * DIM, lines, each)?;
            }
            if let Some(c) = carry {
                c.swap_part(gpu, qkv.add(DIM) as *mut c_void, window - 1, each, 2 * DIM * 4, 3 * DIM * 4, lead)?;
            }
            let history: Vec<i32> = start.iter().map(|&s| s.min(window as i32 - 1)).collect();
            ok("attention", fuego_codec_lines_attention(
                qkv, a, lines as i32, each as i32, (lead + each) as i32, window as i32, history.as_ptr(), gpu.stream,
            ))?;
            gpu.gemm(f32s(&self.o), a, wide, DIM, DIM, t, 0.0)?;
            ok("the residual sum", fuego_codec_scaled_add(x, wide, null, f32s(&self.attn_scale), DIM as i32, n, gpu.stream))?;

            ok("the norm", fuego_codec_norm(x, f32s(&self.ffn_norm), null, a, n, 0, RMS_EPS, gpu.stream))?;
            gpu.gemm(f32s(&self.gate), a, wide, FFN, DIM, t, 0.0)?;
            gpu.gemm(f32s(&self.up), a, wide2, FFN, DIM, t, 0.0)?;
            ok("the gate", fuego_codec_silu_mul(wide, wide2, FFN as i32, n, gpu.stream))?;
            gpu.gemm(f32s(&self.down), wide, a, DIM, FFN, t, 0.0)?;
            ok("the residual sum", fuego_codec_scaled_add(x, a, null, f32s(&self.ffn_scale), DIM as i32, n, gpu.stream))?;
        }
        Ok(())
    }
}

/// x + gamma * narrow(gelu(wide(norm(depthwise(x))))).
pub(super) struct ConvNext {
    depthwise: DeviceBuf, depthwise_bias: DeviceBuf, norm: DeviceBuf, norm_bias: DeviceBuf,
    wide: DeviceBuf, wide_bias: DeviceBuf, narrow: DeviceBuf, narrow_bias: DeviceBuf, gamma: DeviceBuf,
}

impl ConvNext {
    pub fn load(store: &SafetensorsStore, prefix: &str) -> Result<Self, String> {
        let get = |n: &str, shape: &[usize]| load(store, &format!("{prefix}.{n}"), shape);
        Ok(Self {
            depthwise: get("dwconv.conv.weight", &[DIM, 1, TAPS])?,
            depthwise_bias: get("dwconv.conv.bias", &[DIM])?,
            norm: get("norm.weight", &[DIM])?,
            norm_bias: get("norm.bias", &[DIM])?,
            wide: get("pwconv1.weight", &[CONVNEXT, DIM])?,
            wide_bias: get("pwconv1.bias", &[CONVNEXT])?,
            narrow: get("pwconv2.weight", &[DIM, CONVNEXT])?,
            narrow_bias: get("pwconv2.bias", &[DIM])?,
            gamma: get("gamma", &[DIM])?,
        })
    }

    /// Updates `t` rows of each line of `y` in place, in a stream after LEAD rows of each line; `x`
    /// [t, DIM] and `wide` [t, CONVNEXT] are scratch.
    pub fn run(&self, gpu: &Gpu, y: &Buf, x: &Buf, wide: &Buf, t: usize, carry: &mut Option<Carry>) -> Result<(), String> {
        let lead = if carry.is_some() { LEAD } else { 0 };
        let (lines, each) = (lines_of(carry), t);
        let y = y.lines_as(Precision::F32, lead, lines, t, DIM) as *mut f32;
        let t = lines * t;
        let (x, wide) = (x.rows(0, t, DIM), wide.rows(0, t, CONVNEXT));
        if let Some(c) = carry {
            c.swap(gpu, y as *mut c_void, TAPS - 1, each, DIM * 4)?;
        }
        let (n, d) = (t as i32, DIM as i32);
        let (l, e, pitch) = (lines as i32, each as i32, (lead + each) as i32);
        unsafe {
            ok("the depthwise convolution", fuego_codec_depthwise(y, f32s(&self.depthwise), f32s(&self.depthwise_bias), x, d, l, e, pitch, gpu.stream))?;
            ok("the norm", fuego_codec_norm(x, f32s(&self.norm), f32s(&self.norm_bias), x, n, 1, LAYER_NORM_EPS, gpu.stream))?;
            gpu.gemm(f32s(&self.wide), x, wide, CONVNEXT, DIM, t, 0.0)?;
            ok("the GELU", fuego_codec_gelu(wide, f32s(&self.wide_bias), CONVNEXT as i32, n, gpu.stream))?;
            gpu.gemm(f32s(&self.narrow), wide, x, DIM, CONVNEXT, t, 0.0)?;
            ok("the residual sum", fuego_codec_lines_scaled_add(y, x, f32s(&self.narrow_bias), f32s(&self.gamma), d, l, e, pitch, gpu.stream))?;
        }
        Ok(())
    }
}

/// x + conv1(snake(conv7(snake(x)))) on `c` channels.
pub(super) struct Residual { conv: Conv, mix: Conv, c: usize }

impl Residual {
    pub fn load(store: &SafetensorsStore, prefix: &str, c: usize, dilation: usize, precision: Precision) -> Result<Self, String> {
        Ok(Self {
            conv: Conv::load_with_snake(store, prefix, 0, c, c, TAPS, dilation, precision)?,
            mix: Conv::load_with_snake(store, prefix, 2, c, c, 1, 1, precision)?,
            c,
        })
    }

    /// Updates `t` rows of each line of `y` in place, in a stream after LEAD rows of each line; `x` is
    /// scratch of the same size.
    pub fn run(&self, gpu: &Gpu, y: &Buf, x: &Buf, t: usize, carry: &mut Option<Carry>) -> Result<(), String> {
        let p = self.conv.precision;
        let (lead, history) = if carry.is_some() { (LEAD, self.conv.history()) } else { (0, 0) };
        let lines = lines_of(carry);
        let (x, y) = (x.rows_as(p, 0, lines * t, self.c), y.lines_as(p, lead, lines, t, self.c));
        if let Some(c) = carry {
            c.swap(gpu, y, history, t, self.c * p.bytes())?;
        }
        self.conv.apply_lines(gpu, (y, lead), (x, 0), lines, t, history, false)?;
        self.mix.apply_lines(gpu, (x, 0), (y, lead), lines, t, 0, true)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn taps_come_first() {
        // [a = 2, b = 3, taps = 2], value = 100 a + 10 b + tap.
        let w: Vec<f32> = (0..2).flat_map(|a| (0..3).flat_map(move |b| (0..2).map(move |k| (100 * a + 10 * b + k) as f32))).collect();
        assert_eq!(by_tap(&w, 2, 3, 2, false), [0., 10., 20., 100., 110., 120., 1., 11., 21., 101., 111., 121.]);
        assert_eq!(by_tap(&w, 2, 3, 2, true), [0., 100., 10., 110., 20., 120., 1., 101., 11., 111., 21., 121.]);
    }

    #[test]
    fn strides_become_matrices() {
        // [out = 2, in = 2, taps = 4], stride 2, value = 100 out + 10 in + tap.
        let w: Vec<f32> = (0..2).flat_map(|o| (0..2).flat_map(move |i| (0..4).map(move |k| (100 * o + 10 * i + k) as f32))).collect();
        assert_eq!(by_stride(&w, 2, 2, 4, 2), [0., 10., 1., 11., 100., 110., 101., 111., 2., 12., 3., 13., 102., 112., 103., 113.]);
        assert_eq!(by_stride(&w, 2, 2, 4, 4)[..8], [0., 10., 1., 11., 2., 12., 3., 13.]);
    }

    #[test]
    fn weights_are_packed_in_blocks() {
        let (out, input, taps) = (98, 17, 2);
        let w: Vec<f32> = (0..out * input * taps).map(|v| v as f32 + 1.0).collect();
        for (p, slice) in [(Precision::F32, 8), (Precision::F16, 16)] {
            let packed = pack(&w, out, input, taps, p);
            let (slices, panel) = (input.div_ceil(slice), p.panel());
            assert_eq!(packed.len(), out.div_ceil(panel) * slices * taps * slice * panel);
            let at = |o: usize, i: usize, k: usize| {
                let (row, col) = (i % slice, o % panel);
                let inner = if p == Precision::F32 { row * panel + col } else { col * slice + row };
                packed[(((o / panel) * slices + i / slice) * taps + k) * slice * panel + inner]
            };
            for (o, i, k) in [(0, 0, 0), (95, 7, 1), (96, 0, 0), (97, 16, 1), (50, 8, 0)] {
                assert_eq!(at(o, i, k), w[(k * out + o) * input + i]);
            }
            assert_eq!((at(98, 0, 0), at(0, 17, 1)), (0.0, 0.0));
            assert_eq!(packed.iter().filter(|v| **v != 0.0).count(), w.len());
        }
    }

    /// Repeatable values in [-1, 1).
    pub fn noise(n: usize, mut seed: u32) -> Vec<f32> {
        (0..n).map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 23) as f32 - 1.0
        }).collect()
    }

    fn floats(gpu: &Gpu, b: &DeviceBuf, p: Precision, n: usize) -> Vec<f32> {
        let full = DeviceBuf::alloc(n * 4);
        match p {
            Precision::F32 => return gpu.download(f32s(b), n).unwrap(),
            Precision::F16 => assert_eq!(unsafe { fuego_codec_to_float(b.ptr, full.ptr as *mut f32, n as i64, gpu.stream) }, 0),
        }
        gpu.download(f32s(&full), n).unwrap()
    }

    /// The pointers are null: a call that is not refused would fail on the GPU.
    #[test]
    #[ignore = "calls the CUDA library"]
    fn rows_of_another_line_are_refused() {
        let good = CodecConvArgs {
            x: std::ptr::null(), w: std::ptr::null(), alpha: std::ptr::null(), bias: std::ptr::null(), y: std::ptr::null_mut(),
            lines: 2, t: 4, input: 96, out: 96, taps: 7, dilation: 1, x_rows: 10, x_start: 6, history: 6, y_rows: 5, y_start: 1, add: 0, half: 0,
        };
        // The last convolution also needs its Snake and bias; those pointers are never read here.
        let some = std::ptr::NonNull::<f32>::dangling().as_ptr() as *const f32;
        for (what, bad) in [
            ("history into the line before", CodecConvArgs { history: 7, ..good }),
            ("input rows of the next line", CodecConvArgs { x_rows: 9, ..good }),
            ("output rows of the next line", CodecConvArgs { y_rows: 4, ..good }),
            ("negative input start", CodecConvArgs { x_start: -1, history: 0, ..good }),
            ("negative output start", CodecConvArgs { y_start: -1, ..good }),
            ("negative history", CodecConvArgs { history: -1, ..good }),
            ("negative rows", CodecConvArgs { t: -1, ..good }),
            ("sum beyond 32 bits", CodecConvArgs { x_start: i32::MAX, ..good }),
        ] {
            for half in [0, 1] {
                assert_ne!(unsafe { fuego_codec_conv(&CodecConvArgs { half, ..bad }, std::ptr::null_mut()) }, 0, "convolution: {what}");
                let tail = CodecConvArgs { half, out: 1, alpha: some, bias: some, ..bad };
                assert_ne!(unsafe { fuego_codec_tail(&tail, std::ptr::null_mut()) }, 0, "last convolution: {what}");
            }
        }
    }

    /// Two lines from a start row with history, against the same sums on the CPU.
    #[test]
    #[ignore = "needs a GPU"]
    fn convolution_kernels_continue_every_line_from_its_history() {
        let gpu = Gpu::new().unwrap();
        let mut all = Vec::new();
        let (lines, x_rows, x_start, y_rows, y_start) = (2, 360, 60, 300, 7);
        for (out, input, taps, dilation, precision, limit) in [
            (100, 24, 7, 9, Precision::F32, 1e-5), (100, 24, 7, 9, Precision::F16, 4e-3),
            // Enough blocks for the kernel's large shape; the others use the small one.
            (1200, 24, 7, 9, Precision::F16, 4e-3), (1200, 48, 2, 1, Precision::F16, 4e-3), (96, 32, 7, 3, Precision::F16, 4e-3),
            (200, 48, 2, 1, Precision::F16, 4e-3), (64, 1, 7, 1, Precision::F32, 1e-5), (1, 96, 7, 1, Precision::F32, 1e-5),
            (1, 96, 7, 1, Precision::F16, 4e-3),
        ] {
            let tail = out == 1;
            let (x, w, bias) = (noise(lines * x_rows * input, 1), noise(taps * out * input, 2), noise(out, 3));
            let alpha: Vec<f32> = noise(input, 4).iter().map(|v| 2.0 + v).collect();
            let (dx, dw) = (upload_as(&x, precision).unwrap(), if tail { upload(&w) } else { upload_as(&pack(&w, out, input, taps, precision), precision) }.unwrap());
            let (dbias, dalpha) = (upload(&bias).unwrap(), upload(&alpha).unwrap());
            // 4 rows are one frame at the first convolution: fewer than the history before them.
            for (t, history, add) in [290, 4].into_iter().flat_map(|t| [(t, (taps - 1) * dilation, 0), (t, 5, 0), (t, 0, !tail as i32)]) {
                let before = vec![0.25f32; lines * y_rows * out];
                let y_as = if tail { Precision::F32 } else { precision };
                let dy = upload_as(&before, y_as).unwrap();
                let args = CodecConvArgs {
                    x: dx.ptr, w: dw.ptr, alpha: f32s(&dalpha), bias: f32s(&dbias), y: dy.ptr, lines: lines as i32, t: t as i32,
                    input: input as i32, out: out as i32, taps: taps as i32, dilation: dilation as i32, x_rows: x_rows as i32,
                    x_start: x_start as i32, history: history as i32, y_rows: y_rows as i32, y_start: y_start as i32, add,
                    half: (precision == Precision::F16) as i32,
                };
                assert_eq!(unsafe { if tail { fuego_codec_tail(&args, gpu.stream) } else { fuego_codec_conv(&args, gpu.stream) } }, 0);
                let got = floats(&gpu, &dy, y_as, before.len());
                all.extend(got.iter().flat_map(|v| v.to_ne_bytes()));
                let snake = |line: usize, r: usize, i: usize| {
                    let (v, a) = (x[(line * x_rows + r) * input + i] as f64, alpha[i] as f64);
                    v + (a * v).sin().powi(2) / a
                };
                for line in 0..lines {
                    for r in 0..y_rows {
                        for o in (0..out).step_by(13).chain([out - 1]) {
                            let value = got[(line * y_rows + r) * out + o] as f64;
                            if r < y_start || r >= y_start + t {
                                assert_eq!(value, 0.25, "row {r} was not to be written");
                                continue;
                            }
                            let (mut sum, mut size) = (bias[o] as f64 + 0.25 * add as f64, 1.0);
                            for k in 0..taps {
                                let lag = (taps - 1 - k) * dilation;
                                let row = x_start + r - y_start;
                                if row >= lag && row - lag + history >= x_start {
                                    for i in 0..input {
                                        let v = w[(k * out + o) * input + i] as f64 * snake(line, row - lag, i);
                                        (sum, size) = (sum + v, size + v.abs());
                                    }
                                }
                            }
                            let want = if tail { sum.tanh() } else { sum };
                            assert!((value - want).abs() <= limit * size, "{precision:?} {out}x{input} taps {taps} rows {t} history {history} line {line} row {r} out {o}: {value} {want}");
                        }
                    }
                }
            }
        }
        same_as_before(&all, "8a056f8436b409bc");
    }

    /// Compares with the bytes of the kernels before they were made faster.
    fn same_as_before(all: &[u8], hash: &str) {
        assert_eq!(crate::record::sha256(all)[..16], *hash);
    }

    /// Compares row `row` of the attention, all heads, with its definition in float64: every head weighs the values of the last
    /// `window` rows, itself included, by the softmax of query times key over 8. `qkv` holds the line up to that row or further,
    /// and row 0 is the first there is. A row that the kernel left as it was (NaN) fails.
    fn attention_is_right(got: &[f32], qkv: &[f32], row: usize, window: usize, what: &str) {
        const HEAD_DIM: usize = 64;
        for h in 0..DIM / HEAD_DIM {
            // part 0, 1, 2: query, key, value
            let of = |row: usize, part: usize| &qkv[(row * 3 + part) * DIM + h * HEAD_DIM..][..HEAD_DIM];
            let keys = (row + 1).saturating_sub(window)..row + 1;
            let weights: Vec<f64> = keys.clone().map(|k| (of(row, 0).iter().zip(of(k, 1)).map(|(q, k)| *q as f64 * *k as f64).sum::<f64>() / 8.0).exp()).collect();
            let total: f64 = weights.iter().sum();
            for d in 0..HEAD_DIM {
                let want = keys.clone().zip(&weights).map(|(k, w)| w / total * of(k, 2)[d] as f64).sum::<f64>();
                let got = got[h * HEAD_DIM + d] as f64;
                assert!((got - want).abs() <= 1e-6, "{what}, row {row}, head {h}, value {d}: {got} {want}");
            }
        }
    }

    /// Lines with histories of different length, both windows, more rows than share their keys and values: each
    /// line has the bytes it has alone, and they are right.
    #[test]
    #[ignore = "needs a GPU"]
    fn attention_does_not_mix_lines() {
        let gpu = Gpu::new().unwrap();
        let (lines, rows, before, width) = (3, 70, 511, 3 * DIM);
        let per_line = before + rows;
        let qkv = noise(lines * per_line * width, 6);
        for window in [128, 512] {
            let run = |x: &[f32], history: &[i32]| {
                let (x, out) = (upload(x).unwrap(), upload(&vec![f32::NAN; history.len() * rows * DIM]).unwrap());
                let from = unsafe { f32s(&x).add(before * width) };
                let rc = unsafe { fuego_codec_lines_attention(from, out.ptr as *mut f32, history.len() as i32, rows as i32, per_line as i32, window as i32, history.as_ptr(), gpu.stream) };
                assert_eq!(rc, 0);
                let got = gpu.download(f32s(&out), history.len() * rows * DIM).unwrap();
                assert!(got.iter().all(|v| v.is_finite()), "window {window}: a value was not written");
                got
            };
            let history = [0, 5, window as i32 - 1];
            let together = run(&qkv, &history);
            for (i, h) in history.iter().enumerate() {
                let alone = run(&qkv[i * per_line * width..][..per_line * width], &[*h]);
                let same = alone.iter().zip(&together[i * rows * DIM..]).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "window {window}: line {i} has other bytes than alone");
                // The line from its first row on. With the longest history, the window is full at row 0 and leaves rows behind after it.
                let line = &qkv[(i * per_line + before - *h as usize) * width..(i + 1) * per_line * width];
                for r in [0, 1, 2, rows / 2, rows - 1] {
                    attention_is_right(&alone[r * DIM..][..DIM], line, *h as usize + r, window, &format!("window {window}, line {i}"));
                }
            }
        }
    }

    /// One tap that copies each channel, so nothing averages out: only the Snake and its rounding.
    #[test]
    #[ignore = "needs a GPU"]
    fn snake_is_exact_alone() {
        let gpu = Gpu::new().unwrap();
        // Enough channels for the large FP16 shape at 300 rows; 20 rows use the small one.
        let c = 2304;
        let identity: Vec<f32> = (0..c * c).map(|i| (i % (c + 1) == 0) as u8 as f32).collect();
        let alpha: Vec<f32> = noise(c, 4).iter().map(|v| 2.0 + v).collect();
        for (precision, limit) in [(Precision::F32, 2e-6), (Precision::F16, 2e-3)] {
            for t in [300, 20] {
                let x = noise(t * c, 1);
                let conv = Conv {
                    w: upload_as(&pack(&identity, c, c, 1, precision), precision).unwrap(), bias: upload(&vec![0.0; c]).unwrap(),
                    alpha: Some(upload(&alpha).unwrap()), taps: 1, dilation: 1, out: c, input: c, precision,
                };
                let (dx, dy) = (upload_as(&x, precision).unwrap(), DeviceBuf::alloc(t * c * precision.bytes()));
                conv.apply(&gpu, dx.ptr, dy.ptr, t, 0, false).unwrap();
                for (i, (&got, &x)) in floats(&gpu, &dy, precision, t * c).iter().zip(&x).enumerate() {
                    let (x, a) = (x as f64, alpha[i % c] as f64);
                    let want = x + (a * x).sin().powi(2) / a;
                    assert!((got as f64 - want).abs() <= limit, "{precision:?}, {t} rows, value {i}: {got} {want}");
                }
            }
        }
    }

    /// A single line's history is not checked by the kernels.
    #[test]
    fn history_beyond_the_head_is_refused() {
        assert_eq!(history_fits(54, 768), Ok(()));
        assert_eq!(history_fits(6, DIM), Ok(()));
        assert!(history_fits(55, 768).unwrap_err().contains("55 earlier rows of 768"));
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn an_error_left_behind_is_dropped() {
        let gpu = Gpu::new().unwrap();
        let b = Buf::new(&gpu, 8).unwrap();
        // Rows wider than their distance.
        let fail = || assert_ne!(unsafe { fuego_codec_carry(b.rows(0, 1, 1) as *mut _, b.rows(4, 1, 1) as *mut _, 1, 1, 8, 4, gpu.stream) }, 0);
        fail();
        assert_ne!(unsafe { fuego_cuda_last_error() }, 0, "CUDA keeps the error");
        fail();
        gpu.forget_error();
        assert_eq!(unsafe { fuego_cuda_last_error() }, 0);
    }

    /// CUDA keeps the error of a launch until it is read, so an error left there shows which wrappers read it.
    #[test]
    #[ignore = "needs a GPU"]
    fn every_kernel_reports_a_failed_launch() {
        let gpu = Gpu::new().unwrap();
        // Zeros for all arguments; the kernels start in the middle, so there is room before each. Cleared on the codec's
        // stream, which does not wait for the default one, where `alloc_zeroed` clears.
        let b = DeviceBuf::alloc(64 << 20);
        gpu.clear(&b).unwrap();
        let p = unsafe { (b.ptr as *mut u8).add(32 << 20) } as *mut f32;
        let (v, s, c) = (p as *mut c_void, gpu.stream, DIM as i32);
        let conv = |half, out| CodecConvArgs {
            x: v, w: v, alpha: p, bias: p, y: v, lines: 1, t: 1, input: 32, out, taps: TAPS as i32, dilation: 1, x_rows: 1, x_start: 0,
            history: 0, y_rows: 1, y_start: 0, add: 0, half,
        };
        let attention = |window| unsafe { fuego_codec_lines_attention(p, p, 1, 1, 1, window, &0, s) };
        type Launch<'a> = (&'a str, Box<dyn Fn() -> i32 + 'a>);
        let launches: Vec<Launch> = unsafe { vec![
            ("convolution, FP32", Box::new(|| fuego_codec_conv(&conv(0, 64), s))),
            ("convolution, FP16", Box::new(|| fuego_codec_conv(&conv(1, 64), s))),
            ("last convolution, FP32", Box::new(|| fuego_codec_tail(&conv(0, 1), s))),
            ("last convolution, FP16", Box::new(|| fuego_codec_tail(&conv(1, 1), s))),
            ("to_half", Box::new(|| fuego_codec_to_half(p, v, 8, s))),
            ("to_float", Box::new(|| fuego_codec_to_float(v, p, 8, s))),
            ("embed", Box::new(|| fuego_codec_embed(v as *const i32, p, p, 1, s))),
            ("add_bias", Box::new(|| fuego_codec_add_bias(p, p, c, 1, s))),
            ("gelu", Box::new(|| fuego_codec_gelu(p, p, c, 1, s))),
            ("silu_mul", Box::new(|| fuego_codec_silu_mul(p, p, c, 1, s))),
            ("scaled_add", Box::new(|| fuego_codec_scaled_add(p, p, p, p, c, 1, s))),
            ("lines_scaled_add", Box::new(|| fuego_codec_lines_scaled_add(p, p, p, p, c, 1, 1, 1, s))),
            ("depthwise", Box::new(|| fuego_codec_depthwise(p, p, p, p, c, 1, 1, 1, s))),
            ("rope", Box::new(|| fuego_codec_rope(p, v, &0, 1, 1, s))),
            ("move_rows", Box::new(|| fuego_codec_move_rows(p, 1, p, 1, c, 1, 1, s))),
            ("lines_carry", Box::new(|| fuego_codec_lines_carry(v, &v, 1, 64, 1, 1, 8, 8, s))),
            ("norm", Box::new(|| fuego_codec_norm(p, p, p, p, 1, 0, 1e-5, s))),
            ("attention, 128 rows", Box::new(|| attention(128))),
            ("attention, 512 rows", Box::new(|| attention(512))),
            ("quantize", Box::new(|| fuego_codec_quantize(p, p, p, p, 1, p, p, p, v as *mut i32, 1, s))),
        ] };
        let silent: Vec<_> = launches.iter().filter(|(name, launch)| {
            gpu.forget_error();
            assert_eq!(launch(), 0, "{name}: the call itself is good");
            // Rows wider than their distance: an error that nobody reads.
            assert_ne!(unsafe { fuego_codec_carry(v, v, 1, 1, 8, 4, s) }, 0);
            launch() == 0
        }).map(|(name, _)| name).collect();
        gpu.forget_error();
        gpu.wait().unwrap();
        assert!(silent.is_empty(), "no error from {silent:?}");
        // And an error of the launch itself: more blocks than there can be.
        assert_ne!(unsafe { fuego_codec_norm(p, p, p, p, -1, 0, 1e-5, s) }, 0);
        assert_eq!(unsafe { fuego_cuda_last_error() }, 0, "it is read once");
    }

    /// A float32 convolution on `c` channels with weights that repeat.
    pub fn noise_conv(c: usize, taps: usize, dilation: usize) -> Conv {
        let w: Vec<f32> = noise(taps * c * c, 2).iter().map(|v| v / (taps * c) as f32).collect();
        let p = Precision::F32;
        Conv {
            w: upload_as(&pack(&w, c, c, taps, p), p).unwrap(), bias: upload(&noise(c, 3)).unwrap(), alpha: None,
            taps, dilation, out: c, input: c, precision: p,
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_failed_copy_to_the_device_is_an_error() {
        let gpu = Gpu::new().unwrap();
        let b = DeviceBuf::alloc(16);
        assert!(gpu.fill(&b, &[0; 17]).unwrap_err().contains("17 bytes do not fit a buffer of 16"));
        let nowhere = std::mem::ManuallyDrop::new(DeviceBuf { ptr: std::ptr::null_mut(), bytes: 16 });
        assert!(gpu.fill(&nowhere, &[0; 16]).unwrap_err().contains("copy to device failed with status"));
        unsafe { fuego_cuda_last_error() };
        gpu.fill(&b, &[7; 16]).unwrap();
        let mut back = [0; 16];
        b.copy_to_slice(&mut back);
        assert_eq!(back, [7; 16]);
    }

    /// Rows are carried right when fewer, as many and more new ones come than are kept.
    #[test]
    #[ignore = "needs a GPU"]
    fn few_new_rows_push_the_kept_ones_up() {
        let gpu = Gpu::new().unwrap();
        let (kept, c, most) = (LEAD, 5, 60);
        let memory = DeviceBuf::alloc(kept * c * 4);
        gpu.clear(&memory).unwrap();
        // All rows so far, after the silence before the first.
        let mut all = vec![0.0; kept * c];
        for (i, t) in [1, 4, kept - 1, 1, kept, most, 3].into_iter().enumerate() {
            let new = noise(t * c, 10 + i as u32);
            // Two rows more in front, which must stay as they are.
            let x = upload(&[vec![f32::NAN; (kept + 2) * c], new.clone()].concat()).unwrap();
            let mut carry = Carry::new(vec![(&memory, 0)]);
            let at = unsafe { (x.ptr as *mut f32).add((kept + 2) * c) } as *mut c_void;
            carry.swap(&gpu, at, kept, t, c * 4).unwrap();
            let got = gpu.download(f32s(&x), (kept + 2 + t) * c).unwrap();
            assert!(got[..2 * c].iter().all(|v| v.is_nan()), "{t} rows: written before the kept rows");
            let before = all[all.len() - kept * c..].to_vec();
            all.extend(&new);
            assert_eq!(got[2 * c..], [before, new].concat(), "{t} new rows after the kept ones");
            assert_eq!(gpu.download(f32s(&memory), kept * c).unwrap(), all[all.len() - kept * c..], "kept after {t} new rows");
        }
    }

    /// Pieces give the bytes of the whole, which are right, also past the window, and what lies before the history is not read.
    #[test]
    #[ignore = "needs a GPU"]
    fn attention_continues_from_carried_rows() {
        let gpu = Gpu::new().unwrap();
        let (rows, window, width) = (300, 128, 3 * DIM);
        let qkv = noise(rows * width, 5);
        let run = |x: &DeviceBuf, first: usize, t: usize, history: usize| {
            let out = upload(&vec![f32::NAN; t * DIM]).unwrap();
            let from = unsafe { f32s(x).add(first * width) };
            assert_eq!(unsafe { fuego_codec_lines_attention(from, out.ptr as *mut f32, 1, t as i32, t as i32, window as i32, &(history as i32), gpu.stream) }, 0);
            let got = gpu.download(f32s(&out), t * DIM).unwrap();
            assert!(got.iter().all(|v| v.is_finite()), "{t} rows from row {first}: a value was not written");
            got
        };
        let whole = run(&upload(&qkv).unwrap(), 0, rows, 0);
        // The first rows, those around the end of the first full window, and the last.
        for r in [0, 1, 2, window - 2, window - 1, window, window + 1, rows - 1] {
            attention_is_right(&whole[r * DIM..][..DIM], &qkv, r, window, "whole");
        }
        let memory = DeviceBuf::alloc((window - 1) * 2 * DIM * 4);
        gpu.clear(&memory).unwrap();
        let mut start = 0;
        for t in [1, 4, 150, 1, 17, 127] {
            // NaN before the new rows and in the queries before them: only what is carried may be read.
            let mut piece = vec![f32::NAN; (window - 1) * width];
            piece.extend(&qkv[start * width..(start + t) * width]);
            let x = upload(&piece).unwrap();
            let kv = unsafe { (x.ptr as *mut f32).add((window - 1) * width + DIM) } as *mut c_void;
            let mut carry = Carry::new(vec![(&memory, start)]);
            carry.swap_part(&gpu, kv, window - 1, t, 2 * DIM * 4, 3 * DIM * 4, window - 1).unwrap();
            assert_eq!(carry.used, memory.bytes);
            let got = run(&x, window - 1, t, start.min(window - 1));
            let same = got.iter().zip(&whole[start * DIM..]).all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "{t} rows from row {start} differ from the whole");
            for r in [0, t - 1] {
                attention_is_right(&got[r * DIM..][..DIM], &qkv, start + r, window, "piece");
            }
            if start > 0 {
                assert_ne!(run(&x, window - 1, t, 0)[..DIM], got[..DIM], "the rows carried to row {start} change nothing");
            }
            start += t;
        }
        assert_eq!(start, rows);
        assert_ne!(unsafe { fuego_codec_lines_attention(std::ptr::null(), std::ptr::null_mut(), 1, 1, 1, 128, &-1, gpu.stream) }, 0);
    }

    #[test]
    fn books_are_projected() {
        let book: Vec<f32> = (0..2).flat_map(|e| (0..8).map(move |d| if d == e { 2.0 } else { 0.0 })).collect();
        let w: Vec<f32> = (0..24).map(|x| x as f32).collect();
        assert_eq!(project_book(&book, &w, &[0.5, 0.0, 1.0]), [0.5, 16.0, 33.0, 2.5, 18.0, 35.0]);
    }

    #[test]
    fn chunks_cover_every_frame_once() {
        assert_eq!(chunks(1), [(0, 0, 1)]);
        assert_eq!(chunks(128), [(0, 0, 128)]);
        assert_eq!(chunks(129), [(0, 0, 128), (124, 128, 129)]);
        assert_eq!(chunks(300), [(0, 0, 128), (124, 128, 256), (252, 256, 300)]);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn running_out_of_memory_is_an_error() {
        let gpu = Gpu::new().unwrap();
        assert!(Buf::new(&gpu, 1 << 46).err().unwrap().contains("no GPU memory"));
        assert_eq!(unsafe { fuego_cuda_last_error() }, 0);
        let b = Buf::new(&gpu, 8).unwrap();
        assert!(std::panic::catch_unwind(|| b.rows(1, 2, 4)).is_err());
    }

    #[test]
    fn byte_count_must_match_the_shape() {
        let dir = std::env::temp_dir().join(format!("fuego-codec-bytes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let h = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#;
        std::fs::write(dir.join("model.safetensors"), [&(h.len() as u64).to_le_bytes()[..], h.as_bytes(), &[0; 8]].concat()).unwrap();
        let store = SafetensorsStore::open(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(read(&store, "a", &[2]).unwrap(), [0.0, 0.0]);
        assert!(read(&store, "b", &[2]).unwrap_err().contains("needs 8 bytes"));
        assert!(read(&store, "a", &[1, 2]).unwrap_err().contains("expected F32 [1, 2]"));
    }
}
