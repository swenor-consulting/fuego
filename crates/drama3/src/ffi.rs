//! The CUDA kernels of this crate (csrc/).

use fuego_kernels::{spark_cuda_malloc, CudaStream, DeviceBuf};
use std::ffi::c_void;

extern "C" {
    /// The first CUDA error since the last call.
    #[link_name = "cudaGetLastError"]
    pub fn fuego_cuda_last_error() -> i32;
    // Drama 3 (drama3_kernels.cu). Positions, the sampling step and the RAS window are read from device memory.
    pub fn fuego_launch_d3_embed(frames: *const i32, text: *const c_void, books: *const c_void, out: *mut c_void, t: i32, sem_begin: i32, stream: CudaStream);
    pub fn fuego_launch_d3_shared_input(frames: *const i32, books: *const c_void, out: *mut c_void, t: i32, sem_begin: i32, stream: CudaStream);
    pub fn fuego_launch_d3_tower_embed(
        labels: *const i32, table: *const c_void, extra: *const c_void, out: *mut c_void, t: i32, col: i32, sem_begin: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_concat(a: *const c_void, b: *const c_void, out: *mut c_void, t: i32, stream: CudaStream);
    pub fn fuego_launch_d3_conv(x: *const c_void, w: *const c_void, state: *mut c_void, y: *mut c_void, t: i32, stream: CudaStream);
    pub fn fuego_launch_d3_gdn(
        qkv: *const c_void, b: *const c_void, a: *const c_void, a_log: *const c_void, dt_bias: *const c_void,
        state: *mut f32, y: *mut c_void, t: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_gated_norm(x: *const c_void, z: *const c_void, w: *const c_void, y: *mut c_void, t: i32, eps: f32, stream: CudaStream);
    pub fn fuego_launch_d3_qk_norm_rope(
        proj: *mut c_void, w_q: *const c_void, w_k: *const c_void, cos_sin: *const f32, k_cache: *mut c_void, v_cache: *mut c_void,
        d_pos: *const i32, t: i32, q_stride: i32, interleaved: i32, eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_attention(
        proj: *const c_void, k_cache: *const c_void, v_cache: *const c_void, out: *mut c_void,
        d_pos: *const i32, t: i32, q_stride: i32, gate_offset: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_experts(
        router_logits: *const f32, x: *const c_void, w13: *const u8, s13: *const f32, w2: *const u8, s2: *const f32,
        ids: *mut i32, route: *mut f32, perm: *mut i32, items: *mut i32, xq: *mut u8, xs: *mut f32,
        act: *mut c_void, pair_out: *mut c_void, fault: *mut i32, t: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_expert_sum(
        pair_out: *const c_void, shared: *const c_void, gate: *const f32, out: *mut c_void, t: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_row(
        w: *const u8, base: *const u8, first: *const i32, esc: *const u32, x: *const c_void, y: *mut c_void, y2: *mut f32, y3: *mut f32,
        m: i32, k: i32, kind: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_experts_row(
        router_logits: *const f32, x: *const c_void, w13: *const u8, s13: *const f32, w2: *const u8, s2: *const f32,
        shared_w: *const u8, shared_base: *const u8, shared_first: *const i32, shared_esc: *const u32, shared_act: *const c_void,
        gate: *const f32, ids: *mut i32, route: *mut f32, act: *mut c_void, h: *mut c_void, fault: *mut i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_tower_input(
        label: *const i32, table: *const c_void, extra: *const c_void, code_norm: *const c_void, x: *const c_void,
        hidden_norm: *const c_void, out: *mut c_void, col: i32, sem_begin: i32, eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_sample(
        logits: *const f32, params: *const c_void, d_step: *const i32, window: *const i32, mass: *mut c_void, frame: *mut i32, top2: *mut f32, fault: *mut i32,
        col: i32, eos: i32, sem_begin: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_d3_stream_close(stream: CudaStream) -> i32;
    // Products that are rounded once (drama3_once.cu).
    #[cfg(test)]
    pub fn cublasLtGetVersion() -> usize;
    pub fn fuego_d3_rounds_between(m: i32, k: i32, t: i32) -> i32;
    pub fn fuego_launch_d3_round(x: *const f32, y: *mut c_void, n: i32, stream: CudaStream);
    // Joined prompt passes (drama3_join.cu).
    pub fn fuego_d3_join_prepare(m: i32, k: i32, most: i32, version: *mut i32, algorithm: *mut i32, rows: *mut i32) -> i32;
    pub fn fuego_d3_join_product(w: *const c_void, x: *const c_void, y: *mut c_void, m: i32, k: i32, t: i32, stream: CudaStream) -> i32;
    // Several lines at once, one row each.
    pub fn fuego_launch_d3_lines_move(from: *const c_void, to: *mut c_void, slots: *const i32, gather: i32, n: i32, stream: CudaStream);
    pub fn fuego_launch_d3_lines_linear_attention(
        input: *const c_void, conv_w: *const c_void, conv_state: *mut c_void, conv_stride: usize, a_log: *const c_void, dt_bias: *const c_void,
        state: *mut f32, state_stride: usize, norm: *const c_void, slots: *const i32, convolved: *mut c_void, mixed: *mut c_void,
        out: *mut c_void, eps: f32, n: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_lines_full_attention(
        proj: *mut c_void, w_q: *const c_void, w_k: *const c_void, cos_sin: *const f32, k_cache: *mut c_void, v_cache: *mut c_void,
        cache_stride: usize, slots: *const i32, d_pos: *const i32, out: *mut c_void, q_stride: i32, gate_offset: i32, interleaved: i32,
        eps: f32, n: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_lines_tower_input(
        labels: *const i32, table: *const c_void, extra: *const c_void, code_norm: *const c_void, x: *const c_void,
        hidden_norm: *const c_void, out: *mut c_void, col: i32, sem_begin: i32, eps: f32, n: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_lines_row(
        w: *const u8, base: *const u8, first: *const i32, esc: *const u32, x: *const c_void, y: *mut c_void, y2: *mut f32, y3: *mut f32,
        m: i32, k: i32, kind: i32, n: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_d3_lines_experts(
        router_logits: *const f32, x: *const c_void, w13: *const u8, s13: *const f32, w2: *const u8, s2: *const f32,
        shared_w: *const u8, shared_base: *const u8, shared_first: *const i32, shared_esc: *const u32, shared_act: *const c_void,
        gate: *const f32, ids: *mut i32, route: *mut f32, perm: *mut i32, items: *mut i32, xq: *mut f32, act: *mut c_void, actq: *mut f32,
        routed: *mut c_void, shared: *mut c_void, h: *mut c_void, fault: *mut i32, n: i32, stream: CudaStream,
    );
    pub fn fuego_launch_d3_not_finite(x: *const c_void, fault: *mut i32, stride: i32, n: i32, stream: CudaStream);
    pub fn fuego_launch_d3_lines_sample(
        logits: *const f32, lines: *const c_void, mass: *mut c_void, frames: *mut i32, top2: *mut f32, fault: *mut i32,
        col: i32, eos: i32, sem_begin: i32, n: i32, stream: CudaStream,
    ) -> i32;
    // Drama 3 sound codec (drama3_codec.cu): float32, [rows, channels].
    pub fn fuego_codec_open(stream: *mut CudaStream, blas: *mut *mut c_void) -> i32;
    pub fn fuego_codec_copy(to: *mut c_void, from: *const c_void, bytes: i64, stream: CudaStream) -> i32;
    pub fn fuego_codec_clear(p: *mut c_void, bytes: i64, stream: CudaStream) -> i32;
    pub fn fuego_codec_wait(stream: CudaStream) -> i32;
    pub fn fuego_codec_close(stream: CudaStream, blas: *mut c_void);
    pub fn fuego_codec_gemm(w: *const f32, x: *const f32, y: *mut f32, m: i32, k: i32, t: i32, beta: f32, blas: *mut c_void) -> i32;
    pub fn fuego_codec_conv(args: *const CodecConvArgs, stream: CudaStream) -> i32;
    pub fn fuego_codec_tail(args: *const CodecConvArgs, stream: CudaStream) -> i32;
    pub fn fuego_codec_to_half(x: *const f32, y: *mut c_void, n: i64, stream: CudaStream) -> i32;
    pub fn fuego_codec_to_float(x: *const c_void, y: *mut f32, n: i64, stream: CudaStream) -> i32;
    pub fn fuego_codec_embed(rows: *const i32, table: *const f32, out: *mut f32, t: i32, stream: CudaStream) -> i32;
    pub fn fuego_codec_add_bias(x: *mut f32, bias: *const f32, c: i32, t: i32, stream: CudaStream) -> i32;
    pub fn fuego_codec_gelu(x: *mut f32, bias: *const f32, c: i32, t: i32, stream: CudaStream) -> i32;
    pub fn fuego_codec_silu_mul(gate: *mut f32, up: *const f32, c: i32, t: i32, stream: CudaStream) -> i32;
    pub fn fuego_codec_scaled_add(x: *mut f32, y: *const f32, bias: *const f32, gamma: *const f32, c: i32, t: i32, stream: CudaStream) -> i32;
    // Several lines: `t` rows of each, `pitch` rows from one line to the next.
    pub fn fuego_codec_lines_scaled_add(
        x: *mut f32, y: *const f32, bias: *const f32, gamma: *const f32, c: i32, lines: i32, t: i32, pitch: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_codec_depthwise(
        x: *const f32, w: *const f32, bias: *const f32, y: *mut f32, c: i32, lines: i32, t: i32, pitch: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_codec_rope(qkv: *mut f32, table: *const c_void, start: *const i32, lines: i32, t: i32, stream: CudaStream) -> i32;
    pub fn fuego_codec_move_rows(
        from: *const f32, from_pitch: i32, to: *mut f32, to_pitch: i32, c: i32, lines: i32, t: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_codec_lines_carry(
        x: *mut c_void, kept: *const *mut c_void, lines: i32, line_pitch: i64, rows: i32, t: i32, width: i64, pitch: i64, stream: CudaStream,
    ) -> i32;
    pub fn fuego_codec_lines_attention(
        qkv: *const f32, out: *mut f32, lines: i32, t: i32, pitch: i32, window: i32, history: *const i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_codec_norm(x: *const f32, w: *const f32, bias: *const f32, y: *mut f32, t: i32, center: i32, eps: f32, stream: CudaStream) -> i32;
    pub fn fuego_codec_carry(x: *mut c_void, kept: *mut c_void, rows: i32, t: i32, width: i64, pitch: i64, stream: CudaStream) -> i32;
    // Drama 3 clip encoder (drama3_encoder.cu).
    pub fn fuego_codec_quantize(
        projected: *const f32, in_bias: *const f32, unit_book: *const f32, book: *const f32, entries: i32,
        out_w: *const f32, out_bias: *const f32, x: *mut f32, codes: *mut i32, t: i32, stream: CudaStream,
    ) -> i32;
}

/// Arguments of the codec's convolution kernels (`ConvArgs` in drama3_codec.cu): `t` rows of each
/// line of `x` [lines, x_rows, input] from row `x_start`, to `y` [lines, y_rows, out] from row
/// `y_start`. `history` rows before `x_start` are read; earlier ones count as silence. `alpha` (the
/// Snake) and `bias` may be null; `add` keeps what is in `y`. Rows outside `x_rows` or `y_rows`, and
/// with several lines a `history` longer than `x_start`, are refused.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CodecConvArgs {
    pub x: *const c_void,
    pub w: *const c_void,
    pub alpha: *const f32,
    pub bias: *const f32,
    pub y: *mut c_void,
    pub lines: i32,
    pub t: i32,
    pub input: i32,
    pub out: i32,
    pub taps: i32,
    pub dilation: i32,
    pub x_rows: i32,
    pub x_start: i32,
    pub history: i32,
    pub y_rows: i32,
    pub y_start: i32,
    pub add: i32,
    /// `x`, `w` and `y` are FP16 (the last convolution: only `x`), else float32.
    pub half: i32,
}

/// Like `DeviceBuf::alloc`, but running out of memory is an error the caller can handle.
pub fn try_alloc(bytes: usize) -> Result<DeviceBuf, String> {
    #[cfg(test)]
    failing::next(bytes)?;
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { spark_cuda_malloc(&mut ptr, bytes.max(16)) };
    if rc != 0 {
        unsafe { fuego_cuda_last_error() }; // reported here; a later check must not see it again
        return Err(format!("no GPU memory for {bytes} bytes (CUDA error {rc})"));
    }
    Ok(DeviceBuf { ptr, bytes })
}

/// Lets an allocation of this thread fail, for tests of what is left behind then.
#[cfg(test)]
pub mod failing {
    use std::cell::Cell;

    thread_local! { static LEFT: Cell<Option<usize>> = const { Cell::new(None) }; }

    /// Of the next allocations, `good` succeed and one fails; None: all succeed.
    pub fn after(good: Option<usize>) {
        LEFT.set(good);
    }

    pub fn next(bytes: usize) -> Result<(), String> {
        match LEFT.get() {
            Some(0) => { LEFT.set(None); Err(format!("no GPU memory for {bytes} bytes (a test)")) }
            left => { LEFT.set(left.map(|n| n - 1)); Ok(()) }
        }
    }
}
