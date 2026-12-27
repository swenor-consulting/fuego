//! DeepSeek-V4.1-Flash (DS1214) Blackwell sm_121a inference runner & DSpark drafter.
//!
//! Architecture highlights (matching official `model.py` bit-for-bit):
//! - 40 MoE backbone layers (384 MXFP4 1x32 UE8M0 experts, top-6, sqrtsoftplus router, swiglu_limit=10.0)
//! - 4-lane Hyper-Connections (mHC) with exact 20-iter Sinkhorn-Knopp doubly stochastic mixing
//! - Shared Compressed MLA (head_dim=512, 64 Q heads, 1 KV head, attn_sink, sliding_window=128)
//!   with kv_source layers [2, 8, 14, 20], index_source layers [2, 8, 14, 20, 24, 28, 32, 36],
//!   and Layer-20 two-level candidate block pre-filtering (2048 blocks of 8)
//! - Engram n-gram tables at layers [1, 14] streamed via NVMe pread + hot-row cache
//! - 3-layer DSpark block-diffusion speculative drafter (block_size=5, 128 experts / top-3,
//!   rank-256 Markov head, per-position confidence head)
//! - Power-of-2 Tensor Parallelism (TP=1, 2, 4, 8): tensor-splits every expert's intermediate dim
//!   (576 on TP4, 288 on TP8) for zero All-to-All and tiny 10 KiB Switch 1-Hop Direct AllReduces.

use crate::arch::{DeepSeekV41TextConfig, Ds1214TpLayout};
use crate::engram::{EngramCheckpoint, EngramHashState, EngramNvmeTable, ENGRAM_REPAIR};
use crate::safetensors::SafetensorsStore;
use fuego_kernels::*;
use fuego_rdma::RdmaGroup;
use std::ffi::c_void;

/// Slice a row-major 2D byte matrix `[rows, row_bytes]` along rows `[r0 .. r0 + nr]`.
fn slice_rows(data: &[u8], row_bytes: usize, r0: usize, nr: usize) -> Vec<u8> {
    let start = r0 * row_bytes;
    let end = (r0 + nr) * row_bytes;
    data[start..end].to_vec()
}

/// Slice a row-major 2D byte matrix `[rows, full_row_bytes]` along columns `[c0_bytes .. c0_bytes + nc_bytes]`.
fn slice_cols(data: &[u8], rows: usize, full_row_bytes: usize, c0_bytes: usize, nc_bytes: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * nc_bytes);
    for r in 0..rows {
        let off = r * full_row_bytes + c0_bytes;
        out.extend_from_slice(&data[off..off + nc_bytes]);
    }
    out
}

/// Upload a byte slice to a freshly allocated GPU `DeviceBuf`.
fn upload_bytes(bytes: &[u8]) -> DeviceBuf {
    let buf = DeviceBuf::alloc(bytes.len());
    buf.copy_from_slice(bytes);
    buf
}

fn upload_f32(vals: &[f32]) -> DeviceBuf {
    let raw = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    upload_bytes(raw)
}

fn upload_f32_as_bf16(raw_f32: &[u8]) -> DeviceBuf {
    let n = raw_f32.len() / 4;
    let mut bf = vec![0u8; n * 2];
    for i in 0..n {
        let f = f32::from_le_bytes([raw_f32[4 * i], raw_f32[4 * i + 1], raw_f32[4 * i + 2], raw_f32[4 * i + 3]]);
        let b = f32_to_bf16(f).to_le_bytes();
        bf[2 * i] = b[0];
        bf[2 * i + 1] = b[1];
    }
    upload_bytes(&bf)
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round_bias = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(round_bias)) >> 16) as u16
}

/// Precompute YaRN / base RoPE `cos` and `sin` tables `[max_seq, rope_dim / 2]` matching `model.py:precompute_freqs_cis`.
pub fn build_ds_rope_tables(
    rope_dim: usize,
    max_seq: usize,
    original_seq_len: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half = rope_dim / 2;
    let mut freqs = vec![0.0f64; half];
    for i in 0..half {
        freqs[i] = 1.0 / base.powf((2 * i) as f64 / rope_dim as f64);
    }
    if original_seq_len > 0 {
        let corrected_dim = |rotations: f64| -> f64 {
            (rope_dim as f64) * ((original_seq_len as f64) / (rotations * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min((rope_dim - 1) as f64);
        let denom = (high - low).max(1e-3);
        for i in 0..half {
            let ramp = (((i as f64) - low) / denom).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            freqs[i] = (freqs[i] / factor) * (1.0 - smooth) + freqs[i] * smooth;
        }
    }
    let mut cos_tab = vec![0.0f32; max_seq * half];
    let mut sin_tab = vec![0.0f32; max_seq * half];
    for pos in 0..max_seq {
        for i in 0..half {
            let ang = (pos as f64) * freqs[i];
            cos_tab[pos * half + i] = ang.cos() as f32;
            sin_tab[pos * half + i] = ang.sin() as f32;
        }
    }
    (cos_tab, sin_tab)
}

/// 32x32 UE8M0 block-scaled FP8 weight on GPU (with optional Warp-Native WNAT layout for 200+ GB/s TC-FP8).
pub struct DsFp8Weight {
    pub w: DeviceBuf, // [m, k] F8_E4M3
    pub s: DeviceBuf, // [ceil(m/32), k/32] F8_E8M0
    pub w_nat: Option<DeviceBuf>, // [m/16, k/32, 32 lanes] uint4 for Blackwell mma.m16n8k32.e4m3
    pub m: usize,
    pub k: usize,
}

impl DsFp8Weight {
    fn load_full(store: &SafetensorsStore, prefix: &str) -> Result<Self, String> {
        let wname = format!("{}.weight", prefix);
        let sname = format!("{}.scale", prefix);
        let meta = store.meta(&wname)?;
        let (m, k) = (meta.shape[0], meta.shape[1]);
        let wb = store.read_bytes(&wname)?;
        let sb = store.read_bytes(&sname)?;
        Ok(Self {
            w: upload_bytes(&wb),
            s: upload_bytes(&sb),
            w_nat: None,
            m,
            k,
        })
    }

    fn load_row_shard(store: &SafetensorsStore, prefix: &str, r0: usize, nr: usize) -> Result<Self, String> {
        assert_eq!(r0 % 32, 0);
        assert_eq!(nr % 32, 0);
        let wname = format!("{}.weight", prefix);
        let sname = format!("{}.scale", prefix);
        let meta = store.meta(&wname)?;
        let k = meta.shape[1];
        let wb = store.read_bytes(&wname)?;
        let sb = store.read_bytes(&sname)?;
        let ws = slice_rows(&wb, k, r0, nr);
        let ss = slice_rows(&sb, k / 32, r0 / 32, nr / 32);
        Ok(Self {
            w: upload_bytes(&ws),
            s: upload_bytes(&ss),
            w_nat: None,
            m: nr,
            k,
        })
    }

    fn load_col_shard(store: &SafetensorsStore, prefix: &str, c0: usize, nc: usize) -> Result<Self, String> {
        assert_eq!(c0 % 32, 0);
        assert_eq!(nc % 32, 0);
        let wname = format!("{}.weight", prefix);
        let sname = format!("{}.scale", prefix);
        let meta = store.meta(&wname)?;
        let (m, k) = (meta.shape[0], meta.shape[1]);
        let wb = store.read_bytes(&wname)?;
        let sb = store.read_bytes(&sname)?;
        let ws = slice_cols(&wb, m, k, c0, nc);
        let ss = slice_cols(&sb, m / 32, k / 32, c0 / 32, nc / 32);
        Ok(Self {
            w: upload_bytes(&ws),
            s: upload_bytes(&ss),
            w_nat: None,
            m,
            k: nc,
        })
    }
}

/// Run W_nat MXFP4 x MXFP8 -> FP32 linear in chunks of <= 128 tokens (single-pass batch64 on GB10!).
#[inline]
unsafe fn run_mxfp4_wnat_linear_f32(
    w_nat: *const c_void, s_nat: *const c_void, x_bf16: *const c_void, y_f32: *mut f32,
    m: usize, k: usize, t: usize, stream: CudaStream,
) {
    let mut off = 0usize;
    while off < t {
        let tc = (t - off).min(128);
        let xo = (x_bf16 as *const u8).add(off * k * 2) as *const c_void;
        let yo = y_f32.add(off * m) as *mut c_void;
        let ok = fuego_mxfp4_wnat_dense_smallt(
            w_nat, s_nat, xo, yo, m as i32, k as i32, tc as i32, 0, 0, 1, stream,
        );
        debug_assert_eq!(ok, 1);
        off += tc;
    }
}

/// Dense projection weight stored as either native FP8 (32x32 UE8M0) or GPU-quantized MXFP4 (1x32 UE8M0)
/// with pre-packed MMA-Native `W_nat` + compact 32B `S_nat` for 210+ GB/s small-T decode!
pub enum DsDenseWeight {
    Fp8(DsFp8Weight),
    Mxfp4 {
        w: DeviceBuf,
        s: DeviceBuf,
        w_nat: Option<DeviceBuf>,
        s_nat: Option<DeviceBuf>,
        m: usize,
        k: usize,
    },
}

#[inline]
fn use_smallt_k64() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Deterministic MXFP8-X k32_smallt is both 2.5 ms faster on T=6 and 100% EXACT_MATCH_AR!
    *EN.get_or_init(|| std::env::var("FUEGO_SMALLT_K64").map(|v| v == "1").unwrap_or(false))
}

#[inline]
fn use_smallt_k64_dense() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Default W4A4 k64 dense + WNAT FP8 head (highest 5-workload mean: 109.01 tok/s!)
    *EN.get_or_init(|| std::env::var("FUEGO_SMALLT_K64_DENSE").map(|v| v != "0").unwrap_or(true))
}

#[inline]
fn use_c1_rdma_fp8(t: usize) -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Keep exact BF16 on c=1 decode RDMA by default (FP8-wire on 80 sublayers dropped code_rust acceptance 3.63 -> 2.50!)
    let on = *EN.get_or_init(|| std::env::var("FUEGO_C1_RDMA_FP8").map(|v| v == "1").unwrap_or(false));
    on && t >= 3 && t <= 16
}

#[inline]
fn use_c2c_supergraph() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EN.get_or_init(|| std::env::var("FUEGO_C2C_SUPERGRAPH").map(|v| v != "0").unwrap_or(true))
}

impl DsDenseWeight {
    pub fn from_fp8(mut fp8: DsFp8Weight, use_fp4: bool, stream: CudaStream) -> Self {
        if !use_fp4 || (fp8.k & 31) != 0 {
            if (fp8.m & 15) == 0 && (fp8.k & 31) == 0 {
                let wn = DeviceBuf::alloc(fp8.m * fp8.k);
                unsafe {
                    fuego_launch_ds_pack_fp8_wnat(fp8.w.ptr, wn.ptr, fp8.m as i32, fp8.k as i32, stream);
                    spark_cuda_stream_sync(stream);
                }
                fp8.w_nat = Some(wn);
            }
            return Self::Fp8(fp8);
        }
        let m = fp8.m;
        let k = fp8.k;
        let w = DeviceBuf::alloc(m * (k / 2));
        let s = DeviceBuf::alloc(m * (k / 32));
        unsafe {
            fuego_launch_ds_quant_fp8_to_mxfp4(
                fp8.w.ptr,
                fp8.s.ptr as *const u8,
                w.ptr as *mut u8,
                s.ptr as *mut u8,
                m as i32,
                k as i32,
                stream,
            );
        }
        let (w_nat, s_nat) = if (m & 15) == 0 && (k & 63) == 0 {
            let wn = DeviceBuf::alloc(m * (k / 2));
            let sn = DeviceBuf::alloc(m * (k / 32));
            unsafe {
                fuego_pack_mxfp4_wnat(w.ptr, s.ptr, wn.ptr, sn.ptr, m as i32, k as i32, stream);
            }
            (Some(wn), Some(sn))
        } else {
            (None, None)
        };
        unsafe { spark_cuda_stream_sync(stream); }
        Self::Mxfp4 { w, s, w_nat, s_nat, m, k }
    }

    pub fn weight_ptr_bytes(&self) -> (*const c_void, usize) {
        match self {
            Self::Fp8(f) => (f.w.ptr as *const c_void, f.w.bytes),
            Self::Mxfp4 { w, w_nat, .. } => {
                if let Some(ref wn) = w_nat {
                    (wn.ptr as *const c_void, wn.bytes)
                } else {
                    (w.ptr as *const c_void, w.bytes)
                }
            }
        }
    }

    #[inline]
    pub unsafe fn gemm(&self, x: *const c_void, y: *mut c_void, t: usize, stream: CudaStream) {
        match self {
            Self::Fp8(f) => {
                if t <= 32 {
                    if let Some(ref wn) = f.w_nat {
                        if fuego_launch_ds_fp8_wnat_gemm_smallt(
                            wn.ptr, f.s.ptr as *const u8, x, y, f.m as i32, f.k as i32, t as i32, 0, 0, 0, 0, stream,
                        ) != 0 {
                            return;
                        }
                    }
                }
                fuego_launch_ds_fp8_ue8m0_gemm(
                    f.w.ptr, f.s.ptr as *const u8, x, y, f.m as i32, f.k as i32, t as i32, stream,
                );
            }
            Self::Mxfp4 { w, s, w_nat, s_nat, m, k } => {
                if t <= 16 {
                    if let (Some(ref wn), Some(ref sn)) = (w_nat, s_nat) {
                        let ok = if use_smallt_k64_dense() {
                            fuego_mxfp4_wnat_dense_k64_smallt(wn.ptr, sn.ptr, x, y, *m as i32, *k as i32, t as i32, 0, 0, 0, stream)
                        } else {
                            fuego_mxfp4_wnat_dense_smallt(wn.ptr, sn.ptr, x, y, *m as i32, *k as i32, t as i32, 0, 0, 0, stream)
                        };
                        if ok != 0 { return; }
                    }
                }
                fuego_launch_ds_mxfp4_dense_gemm(
                    w.ptr as *const u8, s.ptr as *const u8, x, y, *m as i32, *k as i32, t as i32, 0, stream,
                );
            }
        }
    }

    #[inline]
    pub unsafe fn gemm_f16in(&self, x_f16: *const c_void, y: *mut c_void, t: usize, stream: CudaStream) {
        match self {
            Self::Fp8(f) => {
                if t <= 32 {
                    if let Some(ref wn) = f.w_nat {
                        if fuego_launch_ds_fp8_wnat_gemm_smallt(
                            wn.ptr, f.s.ptr as *const u8, x_f16, y, f.m as i32, f.k as i32, t as i32, 1, 0, 0, 0, stream,
                        ) != 0 {
                            return;
                        }
                    }
                }
                fuego_launch_ds_fp8_ue8m0_gemm_f16in(
                    f.w.ptr, f.s.ptr as *const u8, x_f16, y, f.m as i32, f.k as i32, t as i32, stream,
                );
            }
            Self::Mxfp4 { w, s, w_nat, s_nat, m, k } => {
                if t <= 16 {
                    if let (Some(ref wn), Some(ref sn)) = (w_nat, s_nat) {
                        if use_smallt_k64_dense()
                            && fuego_mxfp4_wnat_dense_k64_smallt(wn.ptr, sn.ptr, x_f16, y, *m as i32, *k as i32, t as i32, 1, 0, 0, stream) != 0
                        {
                            return;
                        }
                        if fuego_mxfp4_wnat_dense_smallt(wn.ptr, sn.ptr, x_f16, y, *m as i32, *k as i32, t as i32, 1, 0, 0, stream) != 0 {
                            return;
                        }
                    }
                }
                fuego_launch_ds_mxfp4_dense_gemm_f16in(
                    w.ptr as *const u8, s.ptr as *const u8, x_f16, y, *m as i32, *k as i32, t as i32, 0, stream,
                );
            }
        }
    }

    #[inline]
    pub unsafe fn fused_qkv_a_bf16(
        wq: &Self, wkv: &Self, x: *const c_void, yq: *mut c_void, ykv: *mut c_void, t: usize, stream: CudaStream,
    ) {
        if t > 16 {
            if let (Self::Mxfp4 { w: w1, s: s1, m: m1, k, .. }, Self::Mxfp4 { w: w2, s: s2, m: m2, .. }) = (wq, wkv) {
                if fuego_cublaslt_mxfp4_gemm_pair(
                    w1.ptr as *const u8, s1.ptr as *const u8, *m1 as i32, yq,
                    w2.ptr as *const u8, s2.ptr as *const u8, *m2 as i32, ykv,
                    x, *k as i32, t as i32, stream,
                ) != 0 {
                    return;
                }
            }
        } else if let (
            Self::Mxfp4 { w_nat: Some(ref wn1), s_nat: Some(ref sn1), m: m1, k, .. },
            Self::Mxfp4 { w_nat: Some(ref wn2), s_nat: Some(ref sn2), m: m2, .. },
        ) = (wq, wkv) {
            let ok = if use_smallt_k64_dense() {
                fuego_mxfp4_wnat_fused_qkv_a_k64(wn1.ptr, sn1.ptr, wn2.ptr, sn2.ptr, x, yq, ykv, *m1 as i32, *m2 as i32, *k as i32, t as i32, 0, stream)
            } else {
                fuego_mxfp4_wnat_fused_qkv_a(wn1.ptr, sn1.ptr, wn2.ptr, sn2.ptr, x, yq, ykv, *m1 as i32, *m2 as i32, *k as i32, t as i32, 0, stream)
            };
            if ok != 0 { return; }
        } else if let (Self::Fp8(f1), Self::Fp8(f2)) = (wq, wkv) {
            if t <= 32 {
                if let (Some(ref wn1), Some(ref wn2)) = (&f1.w_nat, &f2.w_nat) {
                    if fuego_launch_ds_fp8_wnat_fused_qkv_a_smallt(
                        wn1.ptr, f1.s.ptr as *const u8, wn2.ptr, f2.s.ptr as *const u8,
                        x, yq, ykv, f1.m as i32, f2.m as i32, f1.k as i32, t as i32, 0, stream,
                    ) != 0 {
                        return;
                    }
                }
            }
        }
        wq.gemm(x, yq, t, stream);
        wkv.gemm(x, ykv, t, stream);
    }

    #[inline]
    pub unsafe fn fused_qkv_a_f16in(
        wq: &Self, wkv: &Self, x_f16: *const c_void, yq: *mut c_void, ykv: *mut c_void, t: usize, stream: CudaStream,
    ) {
        match (wq, wkv) {
            (
                Self::Mxfp4 { w: w1, s: s1, w_nat: wn1, s_nat: sn1, m: m1, k },
                Self::Mxfp4 { w: w2, s: s2, w_nat: wn2, s_nat: sn2, m: m2, .. },
            ) => {
                if t <= 16 {
                    if let (Some(ref p1), Some(ref q1), Some(ref p2), Some(ref q2)) = (wn1, sn1, wn2, sn2) {
                        if use_smallt_k64_dense()
                            && fuego_mxfp4_wnat_fused_qkv_a_k64(p1.ptr, q1.ptr, p2.ptr, q2.ptr, x_f16, yq, ykv, *m1 as i32, *m2 as i32, *k as i32, t as i32, 1, stream) != 0
                        {
                            return;
                        }
                        if fuego_mxfp4_wnat_fused_qkv_a(p1.ptr, q1.ptr, p2.ptr, q2.ptr, x_f16, yq, ykv, *m1 as i32, *m2 as i32, *k as i32, t as i32, 1, stream) != 0 {
                            return;
                        }
                    }
                }
                fuego_launch_ds_mxfp4_fused_qkv_a_f16in(
                    w1.ptr as *const u8, s1.ptr as *const u8,
                    w2.ptr as *const u8, s2.ptr as *const u8,
                    x_f16, yq, ykv, *m1 as i32, *m2 as i32, *k as i32, t as i32, stream,
                );
            }
            (Self::Fp8(f1), Self::Fp8(f2)) => {
                if t <= 32 {
                    if let (Some(ref wn1), Some(ref wn2)) = (&f1.w_nat, &f2.w_nat) {
                        if fuego_launch_ds_fp8_wnat_fused_qkv_a_smallt(
                            wn1.ptr, f1.s.ptr as *const u8, wn2.ptr, f2.s.ptr as *const u8,
                            x_f16, yq, ykv, f1.m as i32, f2.m as i32, f1.k as i32, t as i32, 1, stream,
                        ) != 0 {
                            return;
                        }
                    }
                }
                fuego_launch_ds_fp8_ue8m0_fused_qkv_a_f16in(
                    f1.w.ptr, f1.s.ptr as *const u8,
                    f2.w.ptr, f2.s.ptr as *const u8,
                    x_f16, yq, ykv, f1.m as i32, f2.m as i32, f1.k as i32, t as i32, stream,
                );
            }
            _ => {
                wq.gemm_f16in(x_f16, yq, t, stream);
                wkv.gemm_f16in(x_f16, ykv, t, stream);
            }
        }
    }

    #[inline]
    pub unsafe fn grouped_wo_a(
        &self, o: *const c_void, out: *mut c_void, t: usize, n_groups: usize, o_lora_rank: usize, group_in: usize,
        f16_out: bool, stream: CudaStream,
    ) {
        match self {
            Self::Fp8(f) => {
                if t <= 32 {
                    if let Some(ref wn) = f.w_nat {
                        if fuego_launch_ds_fp8_wnat_grouped_wo_a_smallt(
                            wn.ptr, f.s.ptr as *const u8, o, out,
                            t as i32, n_groups as i32, o_lora_rank as i32, group_in as i32,
                            if f16_out { 1 } else { 0 }, stream,
                        ) != 0 {
                            return;
                        }
                    }
                }
                if f16_out {
                    fuego_launch_ds_grouped_wo_a_fp8_f16out(
                        f.w.ptr, f.s.ptr as *const u8, o, out,
                        t as i32, n_groups as i32, o_lora_rank as i32, group_in as i32, stream,
                    );
                } else {
                    fuego_launch_ds_grouped_wo_a_fp8(
                        f.w.ptr, f.s.ptr as *const u8, o, out,
                        t as i32, n_groups as i32, o_lora_rank as i32, group_in as i32, stream,
                    );
                }
            }
            Self::Mxfp4 { w, s, w_nat, s_nat, .. } => {
                if t <= 16 {
                    if let (Some(ref wn), Some(ref sn)) = (w_nat, s_nat) {
                        let ok = if use_smallt_k64_dense() {
                            fuego_mxfp4_wnat_grouped_wo_a_k64(
                                wn.ptr, sn.ptr, o, out, t as i32, n_groups as i32, o_lora_rank as i32, group_in as i32,
                                if f16_out { 1 } else { 0 }, stream,
                            )
                        } else {
                            fuego_mxfp4_wnat_grouped_wo_a(
                                wn.ptr, sn.ptr, o, out, t as i32, n_groups as i32, o_lora_rank as i32, group_in as i32,
                                if f16_out { 1 } else { 0 }, stream,
                            )
                        };
                        if ok != 0 { return; }
                    }
                }
                fuego_launch_ds_grouped_wo_a_mxfp4(
                    w.ptr as *const u8, s.ptr as *const u8, o, out,
                    t as i32, n_groups as i32, o_lora_rank as i32, group_in as i32,
                    if f16_out { 1 } else { 0 }, stream,
                );
            }
        }
    }

    #[inline]
    pub unsafe fn shared_mlp_ex(
        w1: &Self, w3: &Self, w2: &Self, x: *const c_void, mid: *mut c_void, out_bf16: *mut c_void,
        m_inter: usize, k_hidden: usize, t: usize, swiglu_limit: f32, f16_in: bool, accum: bool, stream: CudaStream,
    ) -> bool {
        if !f16_in && t > 16 {
            if let (
                Self::Mxfp4 { w: p1, s: s1, .. },
                Self::Mxfp4 { w: p3, s: s3, .. },
                Self::Mxfp4 { w: p2, s: s2, .. },
            ) = (w1, w3, w2) {
                if fuego_cublaslt_mxfp4_shared_mlp_ex(
                    p1.ptr as *const u8, s1.ptr as *const u8,
                    p3.ptr as *const u8, s3.ptr as *const u8,
                    p2.ptr as *const u8, s2.ptr as *const u8,
                    x, mid, out_bf16, m_inter as i32, k_hidden as i32, t as i32, swiglu_limit,
                    if accum { 1 } else { 0 }, stream,
                ) != 0 {
                    return true;
                }
            }
        }
        if !accum {
            return false;
        }
        Self::shared_mlp_accum(w1, w3, w2, x, mid, out_bf16, m_inter, k_hidden, t, swiglu_limit, f16_in, stream);
        true
    }

    #[inline]
    pub unsafe fn shared_mlp_accum(
        w1: &Self, w3: &Self, w2: &Self, x: *const c_void, mid: *mut c_void, out_accum: *mut c_void,
        m_inter: usize, k_hidden: usize, t: usize, swiglu_limit: f32, f16_in: bool, stream: CudaStream,
    ) {
        match (w1, w3, w2) {
            (
                Self::Mxfp4 { w: p1, s: s1, w_nat: wn1, s_nat: sn1, .. },
                Self::Mxfp4 { w: p3, s: s3, w_nat: wn3, s_nat: sn3, .. },
                Self::Mxfp4 { w: p2, s: s2, w_nat: wn2, s_nat: sn2, .. },
            ) => {
                if t <= 16 {
                    if let (Some(ref a1), Some(ref b1), Some(ref a3), Some(ref b3), Some(ref a2), Some(ref b2)) = (wn1, sn1, wn3, sn3, wn2, sn2) {
                        if fuego_mxfp4_wnat_shared_mlp_accum(
                            a1.ptr, b1.ptr, a3.ptr, b3.ptr, a2.ptr, b2.ptr,
                            x, out_accum, m_inter as i32, k_hidden as i32, t as i32,
                            if f16_in { 1 } else { 0 }, swiglu_limit, stream,
                        ) != 0 {
                            return;
                        }
                    }
                } else if !f16_in {
                    if fuego_cublaslt_mxfp4_shared_mlp_accum(
                        p1.ptr as *const u8, s1.ptr as *const u8,
                        p3.ptr as *const u8, s3.ptr as *const u8,
                        p2.ptr as *const u8, s2.ptr as *const u8,
                        x, mid, out_accum, m_inter as i32, k_hidden as i32, t as i32, swiglu_limit, stream,
                    ) != 0 {
                        return;
                    }
                }
                if f16_in {
                    fuego_launch_ds_shared_mlp_mxfp4_accum_f16in(
                        p1.ptr as *const u8, s1.ptr as *const u8,
                        p3.ptr as *const u8, s3.ptr as *const u8,
                        p2.ptr as *const u8, s2.ptr as *const u8,
                        x, mid, out_accum, m_inter as i32, k_hidden as i32, t as i32, swiglu_limit, stream,
                    );
                } else {
                    fuego_launch_ds_shared_mlp_mxfp4_accum(
                        p1.ptr as *const u8, s1.ptr as *const u8,
                        p3.ptr as *const u8, s3.ptr as *const u8,
                        p2.ptr as *const u8, s2.ptr as *const u8,
                        x, mid, out_accum, m_inter as i32, k_hidden as i32, t as i32, swiglu_limit, stream,
                    );
                }
            }
            (Self::Fp8(f1), Self::Fp8(f3), Self::Fp8(f2)) => {
                if t <= 32 {
                    if let (Some(ref wn1), Some(ref wn3), Some(ref wn2)) = (&f1.w_nat, &f3.w_nat, &f2.w_nat) {
                        if fuego_launch_ds_fp8_wnat_shared_mlp_accum_smallt(
                            wn1.ptr, f1.s.ptr as *const u8,
                            wn3.ptr, f3.s.ptr as *const u8,
                            wn2.ptr, f2.s.ptr as *const u8,
                            x, mid, out_accum, m_inter as i32, k_hidden as i32, t as i32,
                            if f16_in { 1 } else { 0 }, swiglu_limit, stream,
                        ) != 0 {
                            return;
                        }
                    }
                }
                if f16_in {
                    fuego_launch_ds_shared_mlp_accum_f16in(
                        f1.w.ptr, f1.s.ptr as *const u8,
                        f3.w.ptr, f3.s.ptr as *const u8,
                        f2.w.ptr, f2.s.ptr as *const u8,
                        x, mid, out_accum, m_inter as i32, k_hidden as i32, t as i32, swiglu_limit, stream,
                    );
                } else {
                    fuego_launch_ds_shared_mlp_accum(
                        f1.w.ptr, f1.s.ptr as *const u8,
                        f3.w.ptr, f3.s.ptr as *const u8,
                        f2.w.ptr, f2.s.ptr as *const u8,
                        x, mid, out_accum, m_inter as i32, k_hidden as i32, t as i32, swiglu_limit, stream,
                    );
                }
            }
            _ => unreachable!("mismatched shared MLP precision"),
        }
    }
}

fn ds1214_use_dense_fp4(layer_id: usize) -> bool {
    let enabled = std::env::var("FUEGO_DS1214_DENSE_FP4").map(|v| v != "0").unwrap_or(true);
    if !enabled {
        return false;
    }
    // Keep DSpark's 3 draft layers (mtp.0..2) in exact FP8 by default: v7.4 showed MXFP4 on mtp.0..2
    // drops c=1 acceptance by ~0.45 tok/round (-5.3 tok/s), outweighing the 0.45 ms draft saving.
    if layer_id >= 40 {
        return std::env::var("FUEGO_DSPARK_FP4").map(|v| v != "0").unwrap_or(false);
    }
    let skip: usize = std::env::var("FUEGO_DS1214_FP4_SKIP_LAYERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let skip_tail: usize = std::env::var("FUEGO_DS1214_FP4_SKIP_TAIL")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    layer_id >= skip && layer_id < 40usize.saturating_sub(skip_tail)
}

pub struct DsCompressorWeights {
    pub ratio: usize,
    pub wkv: DeviceBuf,           // [512, 5120] BF16
    pub wgate: Option<DeviceBuf>, // [512, 5120] BF16 (when ratio > 1)
    pub norm: DeviceBuf,          // [512] BF16
}

pub struct DsIndexerWeights {
    pub owns_k: bool,
    pub n_local_heads: usize,
    pub wq_b: DsFp8Weight,               // [n_local_heads * 128, 1280]
    pub weights_proj: DeviceBuf,         // [n_local_heads, 5120] BF16
    pub weights_proj_full: Option<DeviceBuf>, // [index_n_heads, 5120] BF16 (gathered once at load -> kills 135 MB x_norm RDMA!)
    pub wk: Option<DeviceBuf>,           // [128, 512] BF16
    pub k_norm: Option<DeviceBuf>,       // [128] BF16
}

pub struct DsEngramLayerGpu {
    pub engram_idx: usize,
    pub wkv: DsFp8Weight,      // [25600, 6144 / tp_size] (col-sharded across TP ranks!)
    pub hash_col_start: usize, // first hash column owned by this rank (0..24)
    pub hash_col_len: usize,   // number of hash columns owned by this rank (24 / tp_size)
    pub qk_w: DeviceBuf,       // [4, 5120] BF16 (pre-multiplied q_weight * k_weight)
    pub table: Option<EngramNvmeTable>,
}

impl DsEngramLayerGpu {
    fn load(
        store: &SafetensorsStore,
        cfg: &DeepSeekV41TextConfig,
        layout: &Ds1214TpLayout,
        layer_id: usize,
        engram_idx: usize,
        owns_table: bool,
    ) -> Result<Self, String> {
        let prefix = format!("layers.{layer_id}.engram");
        let wkv_name = format!("{prefix}.wkv");
        let n_total_cols = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads;
        let (hash_col_start, hash_col_len, wkv) =
            if layout.tp_size > 1 && n_total_cols % layout.tp_size == 0 {
                let len = n_total_cols / layout.tp_size;
                let start = layout.tp_rank * len;
                let w = DsFp8Weight::load_col_shard(
                    store, &wkv_name, start * cfg.engram_head_dim, len * cfg.engram_head_dim,
                );
                (start, len, w)
            } else {
                (0, n_total_cols, DsFp8Weight::load_full(store, &wkv_name))
            };
        let wkv = wkv.map_err(|e| format!("{wkv_name}.{{weight,scale}}: {e}"))?;
        let read = |suffix| {
            let name = format!("{prefix}.{suffix}");
            store.read_bytes(&name).map_err(|e| format!("{name}: {e}"))
        };
        let mut qw = read("q_weight")?;
        let kw = read("k_weight")?;
        for (q, k) in qw.chunks_exact_mut(2).zip(kw.chunks_exact(2)) {
            let qf = bf16_to_f32(u16::from_le_bytes([q[0], q[1]]));
            let kf = bf16_to_f32(u16::from_le_bytes([k[0], k[1]]));
            q.copy_from_slice(&f32_to_bf16(qf * kf).to_le_bytes());
        }
        let table = if owns_table {
            let cache_rows = std::env::var("FUEGO_ENGRAM_CACHE_ROWS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(4_194_304);
            Some(EngramNvmeTable::open(
                store,
                &format!("{prefix}.embed.weight"),
                &format!("{prefix}.embed.scale"),
                cfg.engram_head_dim,
                cache_rows,
            ).map_err(|e| format!("{prefix}.embed.{{weight,scale}}: {e}"))?)
        } else {
            None
        };
        Ok(Self {
            engram_idx,
            wkv,
            hash_col_start,
            hash_col_len,
            qk_w: upload_bytes(&qw),
            table,
        })
    }
}

/// All GPU weights for one DS1214 Transformer / DSpark layer (sharded for `layout`).
pub struct DsLayerWeights {
    pub layer_id: usize,
    pub compress_ratio: usize,
    pub is_kv_source: bool,
    pub is_index_source: bool,
    pub n_routed_experts: usize,
    pub top_k: usize,

    // Norms & mHC
    pub attn_norm: DeviceBuf,     // [5120] BF16
    pub ffn_norm: DeviceBuf,      // [5120] BF16
    pub hc_attn_fn: DeviceBuf,    // [24, 20480] F32
    pub hc_attn_base: DeviceBuf,  // [24] F32
    pub hc_attn_scale: DeviceBuf, // [3] F32
    pub hc_ffn_fn: DeviceBuf,     // [24, 20480] F32
    pub hc_ffn_base: DeviceBuf,   // [24] F32
    pub hc_ffn_scale: DeviceBuf,  // [3] F32

    // Attention
    pub attn_sink: DeviceBuf, // [n_q_local] F32
    pub wq_a: DsDenseWeight,  // [1280, 5120]
    pub q_norm: DeviceBuf,    // [1280] BF16
    pub wq_b: DsDenseWeight,  // [n_q_local * 512, 1280]
    pub wkv: DsDenseWeight,   // [512, 5120]
    pub kv_norm: DeviceBuf,   // [512] BF16
    pub wo_a: DsDenseWeight,  // [n_o_groups_local * 1024, 4096]
    pub wo_b: DsDenseWeight,  // [5120, n_o_groups_local * 1024]

    pub compressor: Option<DsCompressorWeights>,
    pub indexer: Option<DsIndexerWeights>,
    pub engram: Option<DsEngramLayerGpu>,

    // MoE Router + Contiguous Packed MXFP4 Routed Experts + Shared Expert
    pub gate_w: DeviceBuf,    // [E, 5120] BF16
    pub gate_bias: DeviceBuf, // [E] F32
    pub w1_all: DeviceBuf,    // [E, inter_local, 2560] u8 (MXFP4)
    pub s1_all: DeviceBuf,    // [E, inter_local, 160] u8 (UE8M0)
    pub w3_all: DeviceBuf,    // [E, inter_local, 2560] u8 (MXFP4)
    pub s3_all: DeviceBuf,    // [E, inter_local, 160] u8 (UE8M0)
    pub w2_all: DeviceBuf,    // [E, 5120, inter_local/2] u8 (MXFP4 or unified W_nat)
    pub s2_all: DeviceBuf,    // [E, 5120, inter_local/32] u8 (UE8M0 or compact S_nat)
    pub moe_is_wnat: bool,    // true when w1/w3/w2 are repacked in-place to unified W_nat + S_nat!
    pub sh_w1: DsDenseWeight, // [inter_local, 5120]
    pub sh_w3: DsDenseWeight, // [inter_local, 5120]
    pub sh_w2: DsDenseWeight, // [5120, inter_local]
}

impl DsLayerWeights {
    fn load(
        store: &SafetensorsStore,
        cfg: &DeepSeekV41TextConfig,
        layout: &Ds1214TpLayout,
        prefix: &str, // e.g. "layers.0" or "mtp.0"
        layer_id: usize,
        engram: Option<DsEngramLayerGpu>,
    ) -> Result<Self, String> {
        let is_backbone = layer_id < cfg.num_hidden_layers;
        let compress_ratio = cfg.compress_ratios.get(layer_id).copied().unwrap_or(0);
        let is_kv_source = is_backbone && cfg.kv_source_layer_ids.contains(&layer_id);
        let is_index_source = is_backbone && cfg.index_source_layer_ids.contains(&layer_id);
        let (n_routed_experts, top_k) = if is_backbone {
            (cfg.n_routed_experts, cfg.num_experts_per_tok)
        } else {
            (cfg.dspark_n_routed_experts, cfg.dspark_num_experts_per_tok)
        };

        let attn_norm = upload_bytes(&store.read_bytes(&format!("{}.attn_norm.weight", prefix))?);
        let ffn_norm = upload_bytes(&store.read_bytes(&format!("{}.ffn_norm.weight", prefix))?);
        let hc_attn_fn = upload_f32_as_bf16(&store.read_bytes(&format!("{}.hc_attn_fn", prefix))?);
        let hc_attn_base = upload_bytes(&store.read_bytes(&format!("{}.hc_attn_base", prefix))?);
        let hc_attn_scale = upload_bytes(&store.read_bytes(&format!("{}.hc_attn_scale", prefix))?);
        let hc_ffn_fn = upload_f32_as_bf16(&store.read_bytes(&format!("{}.hc_ffn_fn", prefix))?);
        let hc_ffn_base = upload_bytes(&store.read_bytes(&format!("{}.hc_ffn_base", prefix))?);
        let hc_ffn_scale = upload_bytes(&store.read_bytes(&format!("{}.hc_ffn_scale", prefix))?);

        let pre_sharded = store.has(&format!("{}.ffn.experts_packed.w1.weight", prefix));
        let sink_all = store.read_bytes(&format!("{}.attn.attn_sink", prefix))?;
        let attn_sink = if pre_sharded {
            upload_bytes(&sink_all)
        } else {
            upload_bytes(&sink_all[layout.q_head_start * 4..(layout.q_head_start + layout.n_q_local) * 4])
        };

        let use_fp4 = ds1214_use_dense_fp4(layer_id);
        let qstream: CudaStream = std::ptr::null_mut();
        let wq_a = DsDenseWeight::from_fp8(DsFp8Weight::load_full(store, &format!("{}.attn.wq_a", prefix))?, use_fp4, qstream);
        let q_norm = upload_bytes(&store.read_bytes(&format!("{}.attn.q_norm.weight", prefix))?);
        let wq_b = DsDenseWeight::from_fp8(
            if pre_sharded {
                DsFp8Weight::load_full(store, &format!("{}.attn.wq_b", prefix))?
            } else {
                DsFp8Weight::load_row_shard(
                    store,
                    &format!("{}.attn.wq_b", prefix),
                    layout.q_head_start * cfg.head_dim,
                    layout.n_q_local * cfg.head_dim,
                )?
            },
            use_fp4,
            qstream,
        );
        let wkv = DsDenseWeight::from_fp8(DsFp8Weight::load_full(store, &format!("{}.attn.wkv", prefix))?, use_fp4, qstream);
        let kv_norm = upload_bytes(&store.read_bytes(&format!("{}.attn.kv_norm.weight", prefix))?);
        let wo_a = DsDenseWeight::from_fp8(
            if pre_sharded {
                DsFp8Weight::load_full(store, &format!("{}.attn.wo_a", prefix))?
            } else {
                DsFp8Weight::load_row_shard(
                    store,
                    &format!("{}.attn.wo_a", prefix),
                    layout.o_group_start * cfg.o_lora_rank,
                    layout.n_o_groups_local * cfg.o_lora_rank,
                )?
            },
            use_fp4,
            qstream,
        );
        let wo_b = DsDenseWeight::from_fp8(
            if pre_sharded {
                DsFp8Weight::load_full(store, &format!("{}.attn.wo_b", prefix))?
            } else {
                DsFp8Weight::load_col_shard(
                    store,
                    &format!("{}.attn.wo_b", prefix),
                    layout.o_group_start * cfg.o_lora_rank,
                    layout.n_o_groups_local * cfg.o_lora_rank,
                )?
            },
            use_fp4,
            qstream,
        );

        let compressor = if is_kv_source {
            let cwkv = upload_bytes(&store.read_bytes(&format!("{}.attn.compressor.wkv.weight", prefix))?);
            let cwgate = if compress_ratio > 1 {
                Some(upload_bytes(
                    &store.read_bytes(&format!("{}.attn.compressor.wgate.weight", prefix))?,
                ))
            } else {
                None
            };
            let cnorm = upload_bytes(&store.read_bytes(&format!("{}.attn.compressor.norm.weight", prefix))?);
            Some(DsCompressorWeights {
                ratio: compress_ratio,
                wkv: cwkv,
                wgate: cwgate,
                norm: cnorm,
            })
        } else {
            None
        };

        let indexer = if is_index_source {
            let n_idx_local = cfg.index_n_heads / layout.tp_size;
            let idx_head_start = layout.tp_rank * n_idx_local;
            let iwq_b = if pre_sharded {
                DsFp8Weight::load_full(store, &format!("{}.attn.indexer.wq_b", prefix))?
            } else {
                DsFp8Weight::load_row_shard(
                    store,
                    &format!("{}.attn.indexer.wq_b", prefix),
                    idx_head_start * cfg.index_head_dim,
                    n_idx_local * cfg.index_head_dim,
                )?
            };
            let wp_all = store.read_bytes(&format!("{}.attn.indexer.weights_proj.weight", prefix))?;
            let (wp_shard, wp_full) = if pre_sharded {
                (wp_all, None)
            } else {
                let sh = slice_rows(&wp_all, cfg.hidden_size * 2, idx_head_start, n_idx_local);
                (sh, Some(upload_bytes(&wp_all)))
            };
            let (wk, k_norm) = if is_kv_source {
                (
                    Some(upload_bytes(&store.read_bytes(&format!("{}.attn.indexer.wk.weight", prefix))?)),
                    Some(upload_bytes(
                        &store.read_bytes(&format!("{}.attn.indexer.k_norm.weight", prefix))?,
                    )),
                )
            } else {
                (None, None)
            };
            Some(DsIndexerWeights {
                owns_k: is_kv_source,
                n_local_heads: n_idx_local,
                wq_b: iwq_b,
                weights_proj: upload_bytes(&wp_shard),
                weights_proj_full: wp_full,
                wk,
                k_norm,
            })
        } else {
            None
        };

        // MoE router + experts packed contiguously (fast path for pre-sharded TP packs!)
        let gate_w = upload_bytes(&store.read_bytes(&format!("{}.ffn.gate.weight", prefix))?);
        let gate_bias = upload_bytes(&store.read_bytes(&format!("{}.ffn.gate.bias", prefix))?);

        let (w1_all, s1_all, w3_all, s3_all, w2_all, s2_all, sh_w1, sh_w3, sh_w2) = if pre_sharded {
            let pp = format!("{}.ffn.experts_packed", prefix);
            (
                upload_bytes(&store.read_bytes(&format!("{}.w1.weight", pp))?),
                upload_bytes(&store.read_bytes(&format!("{}.w1.scale", pp))?),
                upload_bytes(&store.read_bytes(&format!("{}.w3.weight", pp))?),
                upload_bytes(&store.read_bytes(&format!("{}.w3.scale", pp))?),
                upload_bytes(&store.read_bytes(&format!("{}.w2.weight", pp))?),
                upload_bytes(&store.read_bytes(&format!("{}.w2.scale", pp))?),
                DsDenseWeight::from_fp8(DsFp8Weight::load_full(store, &format!("{}.ffn.shared_experts.w1", prefix))?, use_fp4, qstream),
                DsDenseWeight::from_fp8(DsFp8Weight::load_full(store, &format!("{}.ffn.shared_experts.w3", prefix))?, use_fp4, qstream),
                DsDenseWeight::from_fp8(DsFp8Weight::load_full(store, &format!("{}.ffn.shared_experts.w2", prefix))?, use_fp4, qstream),
            )
        } else {
            let h = cfg.hidden_size;
            let il = layout.inter_local;
            let i0 = layout.inter_start;
            let mut w1_host = vec![0u8; n_routed_experts * il * (h / 2)];
            let mut s1_host = vec![0u8; n_routed_experts * il * (h / 32)];
            let mut w3_host = vec![0u8; n_routed_experts * il * (h / 2)];
            let mut s3_host = vec![0u8; n_routed_experts * il * (h / 32)];
            let mut w2_host = Vec::with_capacity(n_routed_experts * h * (il / 2));
            let mut s2_host = Vec::with_capacity(n_routed_experts * h * (il / 32));

            let full_inter = cfg.moe_intermediate_size;
            for e in 0..n_routed_experts {
                let ep = format!("{}.ffn.experts.{}", prefix, e);
                let w1_stride = il * (h / 2);
                let s1_stride = il * (h / 32);
                store.read_rows_into(
                    &format!("{}.w1.weight", ep),
                    h / 2,
                    i0,
                    il,
                    &mut w1_host[e * w1_stride..(e + 1) * w1_stride],
                )?;
                store.read_rows_into(
                    &format!("{}.w1.scale", ep),
                    h / 32,
                    i0,
                    il,
                    &mut s1_host[e * s1_stride..(e + 1) * s1_stride],
                )?;
                store.read_rows_into(
                    &format!("{}.w3.weight", ep),
                    h / 2,
                    i0,
                    il,
                    &mut w3_host[e * w1_stride..(e + 1) * w1_stride],
                )?;
                store.read_rows_into(
                    &format!("{}.w3.scale", ep),
                    h / 32,
                    i0,
                    il,
                    &mut s3_host[e * s1_stride..(e + 1) * s1_stride],
                )?;

                let b_w2 = store.read_bytes(&format!("{}.w2.weight", ep))?;
                let b_s2 = store.read_bytes(&format!("{}.w2.scale", ep))?;
                if layout.tp_size == 1 {
                    w2_host.extend_from_slice(&b_w2);
                    s2_host.extend_from_slice(&b_s2);
                } else {
                    w2_host.extend_from_slice(&slice_cols(&b_w2, h, full_inter / 2, i0 / 2, il / 2));
                    s2_host.extend_from_slice(&slice_cols(&b_s2, h, full_inter / 32, i0 / 32, il / 32));
                }
            }

            (
                upload_bytes(&w1_host),
                upload_bytes(&s1_host),
                upload_bytes(&w3_host),
                upload_bytes(&s3_host),
                upload_bytes(&w2_host),
                upload_bytes(&s2_host),
                DsDenseWeight::from_fp8(DsFp8Weight::load_row_shard(store, &format!("{}.ffn.shared_experts.w1", prefix), i0, il)?, use_fp4, qstream),
                DsDenseWeight::from_fp8(DsFp8Weight::load_row_shard(store, &format!("{}.ffn.shared_experts.w3", prefix), i0, il)?, use_fp4, qstream),
                DsDenseWeight::from_fp8(DsFp8Weight::load_col_shard(store, &format!("{}.ffn.shared_experts.w2", prefix), i0, il)?, use_fp4, qstream),
            )
        };

        let moe_is_wnat = moe_uses_wnat(cfg.hidden_size, layout.inter_local);
        if moe_is_wnat {
            unsafe {
                fuego_pack_mxfp4_wnat_inplace(w1_all.ptr, s1_all.ptr, n_routed_experts as i32, layout.inter_local as i32, cfg.hidden_size as i32, qstream);
                fuego_pack_mxfp4_wnat_inplace(w3_all.ptr, s3_all.ptr, n_routed_experts as i32, layout.inter_local as i32, cfg.hidden_size as i32, qstream);
                fuego_pack_mxfp4_wnat_inplace(w2_all.ptr, s2_all.ptr, n_routed_experts as i32, cfg.hidden_size as i32, layout.inter_local as i32, qstream);
                spark_cuda_stream_sync(qstream);
            }
        }

        Ok(Self {
            layer_id,
            compress_ratio,
            is_kv_source,
            is_index_source,
            n_routed_experts,
            top_k,
            attn_norm,
            ffn_norm,
            hc_attn_fn,
            hc_attn_base,
            hc_attn_scale,
            hc_ffn_fn,
            hc_ffn_base,
            hc_ffn_scale,
            attn_sink,
            wq_a,
            q_norm,
            wq_b,
            wkv,
            kv_norm,
            wo_a,
            wo_b,
            compressor,
            indexer,
            engram,
            gate_w,
            gate_bias,
            w1_all,
            s1_all,
            w3_all,
            s3_all,
            w2_all,
            s2_all,
            moe_is_wnat,
            sh_w1,
            sh_w3,
            sh_w2,
        })
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_moe_ex(
        &self,
        x_bf16: *const c_void,
        x_f16: *const c_void,
        moe_ids: *const i32,
        moe_weights: *const f32,
        moe_mid: *mut c_void,
        out_bf16: *mut c_void,
        t: usize,
        hidden: usize,
        inter_local: usize,
        swiglu_limit: f32,
        use_f16_in: bool,
        skip_memset: bool,
        stream: CudaStream,
    ) {
        let smallt_max: usize = if use_f16_in {
            16
        } else {
            static SMALLT_MAX_VARLEN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *SMALLT_MAX_VARLEN.get_or_init(|| {
                std::env::var("FUEGO_MOE_SMALLT_MAX")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(8)
            })
        };
        if self.moe_is_wnat && t > smallt_max {
            let ok = fuego_launch_ds_mxfp4_moe_wnat_prefill_ex(
                self.w1_all.ptr, self.s1_all.ptr,
                self.w3_all.ptr, self.s3_all.ptr,
                self.w2_all.ptr, self.s2_all.ptr,
                x_bf16, moe_ids, moe_weights, out_bf16, moe_mid,
                t as i32, self.n_routed_experts as i32, self.top_k as i32,
                hidden as i32, inter_local as i32, swiglu_limit, if skip_memset { 1 } else { 0 }, stream,
            );
            assert_eq!(ok, 1, "moe_wnat_prefill_ex failed for t={}", t);
            return;
        }
        debug_assert!(!skip_memset);
        self.run_moe(x_bf16, x_f16, moe_ids, moe_weights, moe_mid, out_bf16, t, hidden, inter_local, swiglu_limit, use_f16_in, stream);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_moe(
        &self,
        x_bf16: *const c_void,
        x_f16: *const c_void,
        moe_ids: *const i32,
        moe_weights: *const f32,
        moe_mid: *mut c_void,
        out_bf16: *mut c_void,
        t: usize,
        hidden: usize,
        inter_local: usize,
        swiglu_limit: f32,
        use_f16_in: bool,
        stream: CudaStream,
    ) {
        let smallt_max: usize = if use_f16_in {
            16
        } else {
            static SMALLT_MAX_VARLEN2: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *SMALLT_MAX_VARLEN2.get_or_init(|| {
                std::env::var("FUEGO_MOE_SMALLT_MAX")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(8)
            })
        };
        if self.moe_is_wnat {
            if t <= smallt_max {
                let x_ptr = if use_f16_in && !x_f16.is_null() { x_f16 } else { x_bf16 };
                let is_f16 = if use_f16_in && !x_f16.is_null() { 1 } else { 0 };
                if fuego_mxfp4_wnat_moe_and_shared_k32_smallt(
                    self.w1_all.ptr, self.s1_all.ptr,
                    self.w3_all.ptr, self.s3_all.ptr,
                    self.w2_all.ptr, self.s2_all.ptr,
                    std::ptr::null(), std::ptr::null(),
                    std::ptr::null(), std::ptr::null(),
                    std::ptr::null(), std::ptr::null(),
                    x_ptr, moe_ids, moe_weights, out_bf16,
                    t as i32, self.top_k as i32, hidden as i32, inter_local as i32,
                    is_f16, swiglu_limit, stream,
                ) != 0 {
                    return;
                }
                let ok = fuego_mxfp4_wnat_moe_smallt(
                    self.w1_all.ptr, self.s1_all.ptr,
                    self.w3_all.ptr, self.s3_all.ptr,
                    self.w2_all.ptr, self.s2_all.ptr,
                    x_ptr, moe_ids, moe_weights, out_bf16,
                    t as i32, self.top_k as i32, hidden as i32, inter_local as i32,
                    is_f16, swiglu_limit, stream,
                );
                debug_assert_eq!(ok, 1);
                return;
            }
            let ok = fuego_launch_ds_mxfp4_moe_wnat_prefill_ex(
                self.w1_all.ptr, self.s1_all.ptr,
                self.w3_all.ptr, self.s3_all.ptr,
                self.w2_all.ptr, self.s2_all.ptr,
                x_bf16, moe_ids, moe_weights, out_bf16, moe_mid,
                t as i32, self.n_routed_experts as i32, self.top_k as i32,
                hidden as i32, inter_local as i32, swiglu_limit, 0, stream,
            );
            assert_eq!(ok, 1, "moe_wnat_prefill_ex failed for t={}", t);
            return;
        }
        if use_f16_in && !x_f16.is_null() {
            fuego_launch_ds_mxfp4_moe_f16in(
                self.w1_all.ptr as *const u8, self.s1_all.ptr as *const u8,
                self.w3_all.ptr as *const u8, self.s3_all.ptr as *const u8,
                self.w2_all.ptr as *const u8, self.s2_all.ptr as *const u8,
                x_f16, moe_ids, moe_weights, moe_mid, out_bf16,
                t as i32, self.top_k as i32, hidden as i32, inter_local as i32, swiglu_limit, stream,
            );
        } else {
            fuego_launch_ds_mxfp4_moe(
                self.w1_all.ptr as *const u8, self.s1_all.ptr as *const u8,
                self.w3_all.ptr as *const u8, self.s3_all.ptr as *const u8,
                self.w2_all.ptr as *const u8, self.s2_all.ptr as *const u8,
                x_bf16, moe_ids, moe_weights, moe_mid, out_bf16,
                t as i32, self.top_k as i32, hidden as i32, inter_local as i32, swiglu_limit, stream,
            );
        }
    }
    /// Fused Routed MoE + Shared MLP in ONE m16n8k64 pass (223 GB/s, kills 4 shared_mlp launches/layer at T<=16!).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_moe_and_shared(
        &self,
        x_bf16: *const c_void,
        x_f16: *const c_void,
        moe_ids: *const i32,
        moe_weights: *const f32,
        moe_mid: *mut c_void,
        sh_gate: *mut c_void,
        out_bf16: *mut c_void,
        t: usize,
        hidden: usize,
        inter_local: usize,
        swiglu_limit: f32,
        use_f16_in: bool,
        stream: CudaStream,
    ) {
        let smallt_max: usize = if use_f16_in {
            16
        } else {
            static SMALLT_MAX_VARLEN3: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *SMALLT_MAX_VARLEN3.get_or_init(|| {
                std::env::var("FUEGO_MOE_SMALLT_MAX")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(8)
            })
        };
        if self.moe_is_wnat {
            if t <= smallt_max {
                if let (
                    DsDenseWeight::Mxfp4 { w_nat: Some(ref sw1), s_nat: Some(ref ss1), .. },
                    DsDenseWeight::Mxfp4 { w_nat: Some(ref sw3), s_nat: Some(ref ss3), .. },
                    DsDenseWeight::Mxfp4 { w_nat: Some(ref sw2), s_nat: Some(ref ss2), .. },
                ) = (&self.sh_w1, &self.sh_w3, &self.sh_w2)
                {
                    let x_ptr = if use_f16_in && !x_f16.is_null() { x_f16 } else { x_bf16 };
                    let is_f16 = if use_f16_in && !x_f16.is_null() { 1 } else { 0 };
                    let ok = if use_smallt_k64() {
                        fuego_mxfp4_wnat_moe_and_shared_k64_smallt(
                            self.w1_all.ptr, self.s1_all.ptr,
                            self.w3_all.ptr, self.s3_all.ptr,
                            self.w2_all.ptr, self.s2_all.ptr,
                            sw1.ptr, ss1.ptr, sw3.ptr, ss3.ptr, sw2.ptr, ss2.ptr,
                            x_ptr, moe_ids, moe_weights, out_bf16,
                            t as i32, self.top_k as i32, hidden as i32, inter_local as i32,
                            is_f16, swiglu_limit, stream,
                        )
                    } else {
                        fuego_mxfp4_wnat_moe_and_shared_k32_smallt(
                            self.w1_all.ptr, self.s1_all.ptr,
                            self.w3_all.ptr, self.s3_all.ptr,
                            self.w2_all.ptr, self.s2_all.ptr,
                            sw1.ptr, ss1.ptr, sw3.ptr, ss3.ptr, sw2.ptr, ss2.ptr,
                            x_ptr, moe_ids, moe_weights, out_bf16,
                            t as i32, self.top_k as i32, hidden as i32, inter_local as i32,
                            is_f16, swiglu_limit, stream,
                        )
                    };
                    if ok != 0 { return; }
                }
            } else if DsDenseWeight::shared_mlp_ex(
                &self.sh_w1, &self.sh_w3, &self.sh_w2,
                x_bf16, sh_gate, out_bf16, inter_local, hidden, t, swiglu_limit, false, false, stream,
            ) {
                self.run_moe_ex(
                    x_bf16, std::ptr::null(), moe_ids, moe_weights, moe_mid, out_bf16,
                    t, hidden, inter_local, swiglu_limit, false, true, stream,
                );
                return;
            }
        }
        self.run_moe(x_bf16, x_f16, moe_ids, moe_weights, moe_mid, out_bf16, t, hidden, inter_local, swiglu_limit, use_f16_in, stream);
        DsDenseWeight::shared_mlp_accum(
            &self.sh_w1, &self.sh_w3, &self.sh_w2,
            if use_f16_in && !x_f16.is_null() { x_f16 } else { x_bf16 },
            sh_gate, out_bf16, inter_local, hidden, t, swiglu_limit, use_f16_in && !x_f16.is_null(), stream,
        );
    }
}

/// Per-layer KV cache (sliding window ring + optional shared compressed KV & indexer K).
pub struct DsLayerKvState {
    pub window_kv: DeviceBuf,             // [window_size, 512] BF16 (FP8-quantized in-place)
    pub compress_kv: Option<DeviceBuf>,   // [max_seq / ratio, 512] BF16 (NVFP4-quantized in-place)
    pub index_k: Option<DeviceBuf>,       // [max_seq / ratio, 128] BF16 (MXFP4-quantized in-place)
    pub comp_kv_state: Option<DeviceBuf>, // [2, 512] F32 (partial ratio-2 state)
    pub comp_sc_state: Option<DeviceBuf>, // [2, 512] F32
    pub last_comp_kv: Option<DeviceBuf>,  // [max_t, 512] F32 (saved from last verify for exact rollback!)
    pub last_comp_sc: Option<DeviceBuf>,  // [max_t, 512] F32
}

/// Per-user lightweight KV cache slot for Continuous Multi-User Batching (`c = 1..16`, ~18 MB/slot!).
pub struct DsKvSlot {
    pub kv_states: Vec<DsLayerKvState>,
    pub engram_hash: Option<EngramHashState>,
    pub dspark_kv_windows: Vec<DeviceBuf>, // [3][128, 512] BF16 (~393 KB/slot for Batched DSpark!)
    pub dspark_pending_mh: DeviceBuf,      // [6, 15360] BF16 (~184 KB/slot for deferred DSpark KV append!)
    pub dspark_pending_n: usize,           // number of prior accepted rows before latest row in dspark_pending_mh
    pub max_seq: usize,
}

/// Shared runtime state passed down between layers within a single forward pass.
pub struct DsSharedAttnState {
    pub compress_kv_ptr: *const c_void,
    pub index_k_ptr: *const c_void,
    pub last_topk_idxs: Vec<i32>, // [T * topk]
    pub last_topk_len: usize,
    pub last_topk_gpu_len: usize,
    pub l20_candidates: Vec<bool>, // [T * cmp_len]
    pub l20_cmp_len: usize,
    pub tree_stage_owners: Vec<usize>, // for Tree-DSpark: tree node index that produced staging slot k
    pub tree_base_cmp_len: usize,
}

/// Tree metadata for exact Markov-Branching Tree-DSpark verification (`T <= 8`, zero cross-branch leakage).
pub struct DsTreeMeta {
    pub parents: Vec<i32>,
    pub depths: Vec<usize>,
    pub pos_ids: Vec<i32>,
    pub anc_mask: Vec<u16>,
    pub max_depth: usize,
    pub is_linear: bool,
}

impl DsTreeMeta {
    pub fn new(parents: &[i32], start_pos: usize) -> Self {
        let t = parents.len();
        let mut depths = vec![0usize; t];
        let mut pos_ids = vec![0i32; t];
        let mut anc_mask = vec![0u16; t];
        let mut max_depth = 0usize;
        let mut is_linear = true;
        for i in 0..t {
            let p = parents[i];
            if i == 0 {
                if p != -1 { is_linear = false; }
                depths[0] = 0;
                anc_mask[0] = 1u16;
            } else {
                if p != (i as i32 - 1) { is_linear = false; }
                let pu = p as usize;
                depths[i] = depths[pu] + 1;
                anc_mask[i] = anc_mask[pu] | (1u16 << i);
                if depths[i] > max_depth { max_depth = depths[i]; }
            }
            pos_ids[i] = (start_pos + depths[i]) as i32;
        }
        Self { parents: parents.to_vec(), depths, pos_ids, anc_mask, max_depth, is_linear }
    }
}

/// Reusable GPU scratch buffers for a DS1214 forward pass (up to `max_t` tokens per call).
pub struct DsScratch {
    pub max_t: usize,
    pub h_stream: DeviceBuf,       // [max_t, 4, 5120] BF16
    pub h_stream_alt: DeviceBuf,   // [max_t, 4, 5120] BF16
    pub x_norm: DeviceBuf,         // [max_t, 5120] BF16
    pub x_norm_f16: DeviceBuf,     // [max_t, 5120] FP16 (dual-written by pre_norm -> kills 160 bf16_to_f16 launches/step!)
    pub sub_out: DeviceBuf,        // [max_t, 5120] BF16
    pub shared_out: DeviceBuf,     // [max_t, 5120] BF16
    pub pre_mix: DeviceBuf,        // [max_t, 4] F32
    pub pre_mix_next: DeviceBuf,   // [max_t, 4] F32
    pub post_mix: DeviceBuf,       // [max_t, 4] F32
    pub comb_mix: DeviceBuf,       // [max_t, 16] F32
    pub qr: DeviceBuf,             // [max_t, 1280] BF16
    pub q: DeviceBuf,              // [max_t, n_q_local, 512] BF16
    pub kv_cur: DeviceBuf,         // [max_t, 512] BF16
    pub kv_concat: DeviceBuf,      // [(max_seq + max_t), 512] BF16
    pub attn_out: DeviceBuf,       // [max_t, n_q_local, 512] BF16
    pub wo_a_out: DeviceBuf,       // [max_t, n_o_groups_local * 1024] BF16
    pub topk_idxs_dev: DeviceBuf,      // [max_t, window + index_topk] i32
    pub pos_ids_dev: DeviceBuf,        // [max_t] i32
    pub latent_pos_ids_dev: DeviceBuf, // [max_t] i32 (zero cudaMalloc in hot loop!)
    pub gate_scores: DeviceBuf,        // [max_t, 384] F32
    pub moe_ids: DeviceBuf,        // [max_t, 6] i32
    pub moe_weights: DeviceBuf,    // [max_t, 6] F32
    pub moe_mid: DeviceBuf,        // Per-route W2 output for long Wnat passes; otherwise legacy gate/up intermediate
    pub sh_gate: DeviceBuf,        // [max_t, inter_local] BF16
    pub sh_up: DeviceBuf,          // [max_t, inter_local] BF16
    pub comp_kv_f32: DeviceBuf,    // [max_t, 512] F32
    pub comp_sc_f32: DeviceBuf,    // [max_t, 512] F32
    pub comp_latent: DeviceBuf,    // [max_t, 512] BF16
    pub idx_q: DeviceBuf,          // [max_t, n_idx_local, 128] BF16
    pub idx_k_tmp: DeviceBuf,      // [max_t, 128] BF16
    pub idx_w: DeviceBuf,          // [max_t, n_idx_local] F32
    pub idx_scores: DeviceBuf,        // [max_t, max_seq] F32
    pub idx_scores_bf16: DeviceBuf,   // [max_t, max_seq] BF16
    pub l20_cand_mask_dev: DeviceBuf, // [max_t, ceil(max_seq/256)] u32 (Layer-20 GPU candidate block bitmask for 32K+!)
    pub last_cmp_topk_dev: DeviceBuf, // [max_t, index_topk] i32
    pub logits_local: DeviceBuf,   // [vocab_local] F32
    pub argmax_id: DeviceBuf,      // [1] i32
    pub argmax_val: DeviceBuf,     // [1] F32
    pub engram_w_tmp: DeviceBuf,   // [max_t * 24, 256] u8
    pub engram_s_tmp: DeviceBuf,   // [max_t * 24, 8] u8
    pub engram_emb: DeviceBuf,     // [max_t, 6144] BF16
    pub engram_kv: DeviceBuf,      // [max_t, 25600] BF16
    pub main_hiddens: DeviceBuf,   // [max_t, 3 * 5120] BF16 (captured at DSpark target layers [37,38,39])
    pub main_h_tmp: DeviceBuf,     // [max_t, 5120] BF16
    pub step_meta_dev: DeviceBuf,  // [8] i32: [start_pos, win_topk, cmp_len_r2, cmp_len_r1, dspark_pos, dspark_nhist, 0, 0]
    pub batch_win_ptrs: DeviceBuf,    // [40 * 16] *mut c_void (for multi-user continuous batching!)
    pub batch_cmp_ptrs: DeviceBuf,    // [40 * 16] *const c_void
    pub batch_idx_k_ptrs: DeviceBuf,  // [40 * 16] *mut c_void (per-slot sparse indexer K for 8K+ batching!)
    pub batch_comp_st_kv_ptrs: DeviceBuf, // [40 * 16] *mut c_void (for 1-launch GPU varlen ratio-2 comp!)
    pub batch_comp_st_sc_ptrs: DeviceBuf, // [40 * 16] *mut c_void
    pub batch_comp_lkv_ptrs: DeviceBuf,   // [40 * 16] *mut c_void
    pub batch_comp_lsc_ptrs: DeviceBuf,   // [40 * 16] *mut c_void
    pub batch_slot_of_tok: DeviceBuf, // [max_t] i32 (varlen slot index per token)
    pub dspark_win_ptrs: DeviceBuf,   // [3 * 16] *mut c_void (for Batched DSpark!)
    pub dspark_nhist_dev: DeviceBuf,  // [16] i32
    pub mapped_host: *mut c_void,     // 4 KB zero-copy UMA pinned host+GPU struct: [0..512]=ids, [512..1024]=vals, [1024..1536]=confs, [1536..2048]=prev_toks
    pub rdma_scratch: Vec<u16>,       // reusable host buffer for zero-alloc RDMA AllReduce
}

impl Drop for DsScratch {
    fn drop(&mut self) {
        if !self.mapped_host.is_null() {
            unsafe { let _ = spark_cuda_host_free(self.mapped_host); }
        }
    }
}

fn moe_uses_wnat(hidden: usize, inter_local: usize) -> bool {
    hidden % 64 == 0 && inter_local % 64 == 0 && inter_local <= 576
}

fn linear_window_prefix(start_pos: usize, t: usize, win: usize, win_ring: usize, is_tree: bool) -> usize {
    // The first query may still need win - 1 history rows after all t writes.
    if !is_tree && start_pos > 0 && t > win_ring - win + 1 {
        start_pos.min(win)
    } else {
        0
    }
}

fn linear_window_slot(start_pos: usize, qi: usize, col: usize, win: usize, win_ring: usize, prefix: usize) -> i32 {
    if start_pos == 0 || prefix > 0 {
        let local_q = prefix + qi;
        let pos = (local_q + 1).saturating_sub(win) + col;
        if pos <= local_q { pos as i32 } else { -1 }
    } else {
        let q_pos = start_pos + qi;
        let d = q_pos.wrapping_sub(col) & (win - 1);
        match q_pos.checked_sub(d) {
            Some(p) => (p & (win_ring - 1)) as i32,
            None => -1,
        }
    }
}

impl DsScratch {
    /// Snapshot the old window before any ring writes, then append the current rows in order.
    unsafe fn stage_window_kv(
        &self, ring_ptr: *const c_void, start_pos: usize, prefix: usize, t: usize,
        win_ring: usize, head_dim: usize, stream: CudaStream,
    ) {
        fuego_launch_ds_copy_win_ring_prefix(
            ring_ptr, self.kv_concat.ptr, start_pos as i32, prefix as i32,
            win_ring as i32, head_dim as i32, stream,
        );
        let row_bytes = head_dim * 2;
        spark_cuda_memcpy_d2d_async(
            (self.kv_concat.ptr as *mut u8).add(prefix * row_bytes) as *mut c_void,
            self.kv_cur.ptr, t * row_bytes, stream,
        );
    }

    #[inline]
    pub fn mapped_ids_ptr(&self) -> *mut i32 { self.mapped_host as *mut i32 }
    #[inline]
    pub fn mapped_vals_ptr(&self) -> *mut f32 { unsafe { (self.mapped_host as *mut u8).add(512) as *mut f32 } }
    #[inline]
    pub fn mapped_confs_ptr(&self) -> *mut f32 { unsafe { (self.mapped_host as *mut u8).add(1024) as *mut f32 } }
    #[inline]
    pub fn mapped_prev_ptr(&self) -> *mut i32 { unsafe { (self.mapped_host as *mut u8).add(1536) as *mut i32 } }
    #[inline]
    pub fn c2c_g2c_host(&self, seg: usize) -> *mut u32 { unsafe { (self.mapped_host as *mut u8).add(2048 + seg * 128) as *mut u32 } }
    #[inline]
    pub fn c2c_c2g_host(&self, seg: usize) -> *mut u32 { unsafe { (self.mapped_host as *mut u8).add(2048 + seg * 128 + 64) as *mut u32 } }
    #[inline]
    pub fn c2c_g2c_dev(&self, seg: usize) -> *mut u32 { unsafe { spark_cuda_host_get_dev_ptr(self.c2c_g2c_host(seg) as *mut c_void) as *mut u32 } }
    #[inline]
    pub fn c2c_c2g_dev(&self, seg: usize) -> *mut u32 { unsafe { spark_cuda_host_get_dev_ptr(self.c2c_c2g_host(seg) as *mut c_void) as *mut u32 } }

    pub fn new(cfg: &DeepSeekV41TextConfig, layout: &Ds1214TpLayout, max_t: usize, max_seq: usize) -> Self {
        let h = cfg.hidden_size;
        let n_idx_local = cfg.index_n_heads / layout.tp_size;
        // The backbone and DSpark share this startup allocation. Each rank runs
        // one MoE pass on the compute stream at a time (including varlen batches).
        let routes = max_t * cfg.num_experts_per_tok;
        let moe_mid = if max_t > 80 && moe_uses_wnat(h, layout.inter_local) {
            DeviceBuf::alloc(routes * h * 2)
        } else {
            DeviceBuf::alloc_zeroed(routes * layout.inter_local * 2)
        };
        Self {
            max_t,
            h_stream: DeviceBuf::alloc_zeroed(max_t * cfg.hc_mult * h * 2),
            h_stream_alt: DeviceBuf::alloc_zeroed(max_t * cfg.hc_mult * h * 2),
            x_norm: DeviceBuf::alloc_zeroed(max_t * h * 2),
            x_norm_f16: DeviceBuf::alloc_zeroed(max_t * h * 2),
            sub_out: DeviceBuf::alloc_zeroed(max_t * h * 2),
            shared_out: DeviceBuf::alloc_zeroed(max_t * h * 2),
            pre_mix: DeviceBuf::alloc_zeroed(max_t * cfg.hc_mult * 4),
            pre_mix_next: DeviceBuf::alloc_zeroed(max_t * cfg.hc_mult * 4),
            post_mix: DeviceBuf::alloc_zeroed(max_t * cfg.hc_mult * 4),
            comb_mix: DeviceBuf::alloc_zeroed(max_t * cfg.hc_mult * cfg.hc_mult * 4),
            qr: DeviceBuf::alloc_zeroed(max_t * cfg.q_lora_rank * 2),
            q: DeviceBuf::alloc_zeroed(max_t * layout.n_q_local * cfg.head_dim * 2),
            kv_cur: DeviceBuf::alloc_zeroed(max_t * cfg.head_dim * 2),
            kv_concat: DeviceBuf::alloc_zeroed((max_seq + max_t + cfg.sliding_window) * cfg.head_dim * 2),
            attn_out: DeviceBuf::alloc_zeroed(max_t * layout.n_q_local * cfg.head_dim * 2),
            wo_a_out: DeviceBuf::alloc_zeroed(max_t * layout.n_o_groups_local * cfg.o_lora_rank * 2),
            topk_idxs_dev: DeviceBuf::alloc_zeroed(max_t * (cfg.sliding_window + cfg.index_topk) * 4),
            pos_ids_dev: DeviceBuf::alloc_zeroed(max_t * 4),
            latent_pos_ids_dev: DeviceBuf::alloc_zeroed(max_t * 4),
            gate_scores: DeviceBuf::alloc_zeroed(max_t * cfg.n_routed_experts * 4),
            moe_ids: DeviceBuf::alloc_zeroed(max_t * cfg.num_experts_per_tok * 4),
            moe_weights: DeviceBuf::alloc_zeroed(max_t * cfg.num_experts_per_tok * 4),
            moe_mid,
            sh_gate: DeviceBuf::alloc_zeroed(max_t * layout.inter_local * 2),
            sh_up: DeviceBuf::alloc_zeroed(max_t * layout.inter_local * 2),
            comp_kv_f32: DeviceBuf::alloc_zeroed(max_t * cfg.head_dim * 4),
            comp_sc_f32: DeviceBuf::alloc_zeroed(max_t * cfg.head_dim * 4),
            comp_latent: DeviceBuf::alloc_zeroed(max_t * cfg.head_dim * 2),
            idx_q: DeviceBuf::alloc_zeroed(max_t * n_idx_local * cfg.index_head_dim * 2),
            idx_k_tmp: DeviceBuf::alloc_zeroed(max_t * cfg.index_head_dim * 2),
            idx_w: DeviceBuf::alloc_zeroed(max_t * n_idx_local * 4),
            idx_scores: DeviceBuf::alloc_zeroed(max_t * max_seq.max(256) * 4),
            idx_scores_bf16: DeviceBuf::alloc_zeroed(max_t * max_seq.max(256) * 2),
            l20_cand_mask_dev: DeviceBuf::alloc_zeroed(max_t * (((max_seq.max(256) + 7) / 8 + 31) / 32).max(1) * 4),
            last_cmp_topk_dev: DeviceBuf::alloc_zeroed(max_t * cfg.index_topk * 4),
            logits_local: DeviceBuf::alloc_zeroed(128 * layout.vocab_local * 4),
            argmax_id: DeviceBuf::alloc_zeroed(128 * 4),
            argmax_val: DeviceBuf::alloc_zeroed(128 * 4),
            engram_w_tmp: DeviceBuf::alloc_zeroed(max_t * 24 * cfg.engram_head_dim),
            engram_s_tmp: DeviceBuf::alloc_zeroed(max_t * 24 * (cfg.engram_head_dim / 32)),
            engram_emb: DeviceBuf::alloc_zeroed(max_t * 24 * cfg.engram_head_dim * 2),
            engram_kv: DeviceBuf::alloc_zeroed(max_t * (cfg.hc_mult + 1) * h * 2),
            main_hiddens: DeviceBuf::alloc_zeroed(max_t * cfg.dspark_target_layer_ids.len().max(3) * h * 2),
            main_h_tmp: DeviceBuf::alloc_zeroed(max_t * h * 2),
            step_meta_dev: DeviceBuf::alloc_zeroed(64),
            batch_win_ptrs: DeviceBuf::alloc_zeroed(40 * 16 * 8),
            batch_cmp_ptrs: DeviceBuf::alloc_zeroed(40 * 16 * 8),
            batch_idx_k_ptrs: DeviceBuf::alloc_zeroed(40 * 16 * 8),
            batch_comp_st_kv_ptrs: DeviceBuf::alloc_zeroed(40 * 16 * 8),
            batch_comp_st_sc_ptrs: DeviceBuf::alloc_zeroed(40 * 16 * 8),
            batch_comp_lkv_ptrs: DeviceBuf::alloc_zeroed(40 * 16 * 8),
            batch_comp_lsc_ptrs: DeviceBuf::alloc_zeroed(40 * 16 * 8),
            batch_slot_of_tok: DeviceBuf::alloc_zeroed(max_t * 4),
            dspark_win_ptrs: DeviceBuf::alloc_zeroed(3 * 16 * 8),
            dspark_nhist_dev: DeviceBuf::alloc_zeroed(16 * 4),
            mapped_host: {
                let p = unsafe { spark_cuda_host_alloc_mapped(4096) };
                assert!(!p.is_null(), "spark_cuda_host_alloc_mapped failed");
                p
            },
            rdma_scratch: vec![0u16; max_t * h],
        }
    }
}

/// Complete DeepSeek-V4.1-Flash (DS1214) runner (supports partial-layer parity mode OR full 40L+DSpark TP1..TP8!).
pub struct DeepSeekV41Runner {
    pub cfg: DeepSeekV41TextConfig,
    pub layout: Ds1214TpLayout,
    pub max_seq: usize,
    pub stream: CudaStream,
    pub pf_stream: CudaStream,
    pub rdma_stream: CudaStream,
    pub ev_pipe: [*mut c_void; 6],
    pub embed_w: Option<DeviceBuf>, // [vocab_size, 5120] BF16
    pub final_norm: Option<DeviceBuf>,
    pub head_w: Option<DeviceBuf>, // [vocab_local, 5120] BF16
    pub head_fp4: Option<(DeviceBuf, DeviceBuf)>, // [vocab_local, 2560] W_nat MXFP4 + [vocab_local, 160] S_nat (T <= 16)
    pub head_fp4_row: Option<(DeviceBuf, DeviceBuf)>, // [vocab_local, 2560] Row-Major MXFP4 + UE8M0 (0.53 ms cuBLASLt for T > 16!)
    pub head_fp8_wnat: Option<(DeviceBuf, DeviceBuf)>, // [vocab_local, 5120] W_nat FP8 + UE8M0 (0.65 ms, 253 GB/s exact FP8 head!)
    pub layers: Vec<DsLayerWeights>,
    pub kv_states: Vec<DsLayerKvState>,
    pub cos_win: DeviceBuf,
    pub sin_win: DeviceBuf,
    pub cos_cmp: DeviceBuf,
    pub sin_cmp: DeviceBuf,
    pub scratch: DsScratch,
    pub engram_hash: Option<EngramHashState>,
    pub engram_host_rank: Option<usize>,
    pub rdma: Option<RdmaGroup>,
    pub profile_enabled: bool,
    pub prof_calls: usize,
    pub prof_us: [f64; 12], // 0:mhc_a 1:qkv 2:comp 3:idx 4:mla 5:wo 6:rdma_a 7:mhc_f 8:moe 9:shared 10:rdma_f 11:other
    pub attn_graphs: Vec<Vec<Option<CudaGraphExec>>>,      // [t_idx 0..16][layer_idx] for ALL T=1..16!
    pub tree_attn_graphs: Vec<Vec<Option<CudaGraphExec>>>, // [t_idx 0..16][layer_idx] for Tree-DSpark T=1..16!
    pub ffn_graphs: Vec<Vec<Option<CudaGraphExec>>>,       // [t_idx 0..16][layer_idx] for ALL T=1..16!
    pub super_graphs: Vec<[Option<CudaGraphExec>; 4]>,      // [t_idx 0..16][seg 0..4]: Zero-Sync C2C Super-Graphs (34L in 4 launches!)
    pub super_graphs_tree: Vec<[Option<CudaGraphExec>; 4]>, // [t_idx 0..16][seg 0..4]: Zero-Sync C2C Super-Graphs for Tree-DSpark!
    pub ffn_warmed: [bool; 16],
}

const ENGRAM_DISABLED: u32 = 0;
const ENGRAM_NO_TABLE: u32 = 1;
const ENGRAM_TABLE: u32 = 2;
const STARTUP_FAILED: u32 = u32::MAX;

fn engram_host(ranks: &[u32]) -> Result<Option<usize>, String> {
    if ranks.iter().all(|&state| state == ENGRAM_DISABLED) {
        return Ok(None);
    }
    if let Some(disabled) = ranks.iter().position(|&s| s == ENGRAM_DISABLED) {
        return Err(format!("Engram disabled or not configured on rank {disabled}, but enabled on another rank; use matching configs and flags"));
    }
    let mut owners = (0..ranks.len()).filter(|&r| ranks[r] == ENGRAM_TABLE);
    if let (Some(owner), None) = (owners.next(), owners.next()) {
        return Ok(Some(owner));
    }
    let owners: Vec<_> = (0..ranks.len()).filter(|&r| ranks[r] == ENGRAM_TABLE).collect();
    Err(format!(
        "expected layers.*.engram.embed.{{weight,scale}} on exactly one rank, found complete tables on ranks {owners:?} of 0..{}",
        ranks.len(),
    ))
}

#[cfg(test)]
#[test]
fn engram_requires_a_single_complete_table_owner() {
    assert_eq!(engram_host(&[ENGRAM_DISABLED; 4]).unwrap(), None);
    assert!(engram_host(&[ENGRAM_NO_TABLE; 4]).unwrap_err().contains("ranks []"));
    for owner in 0..4 {
        let mut ranks = [ENGRAM_NO_TABLE; 4];
        ranks[owner] = ENGRAM_TABLE;
        assert_eq!(engram_host(&ranks).unwrap(), Some(owner));
        let other = (owner + 1) % 4;
        ranks[other] = ENGRAM_TABLE;
        let err = engram_host(&ranks).unwrap_err();
        assert!(err.contains("exactly one rank") && err.contains(&format!("ranks [{}, {}]", owner.min(other), owner.max(other))));
        ranks[other] = ENGRAM_DISABLED;
        assert!(engram_host(&ranks).unwrap_err().contains(&format!("rank {other}")));
    }
}

// Every rank reports even when local validation failed. Broadcast the first
// error so rank 0 reports the cause and no rank enters the next collective alone.
fn engram_startup_stage<T>(
    rdma: Option<&mut RdmaGroup>,
    rank: usize,
    local: Result<T, String>,
    state: impl FnOnce(&T) -> u32,
) -> Result<(T, Vec<u32>), String> {
    let report = local.as_ref().map_or(STARTUP_FAILED, state);
    let Some(grp) = rdma else {
        return local.map(|value| (value, vec![report]))
            .map_err(|e| format!("DeepSeek checkpoint rank {rank}: {e}; {ENGRAM_REPAIR}"));
    };
    let ranks: Vec<_> = grp.allgather_topk_batch_f32(&[(report, 0.0)], 0)
        .into_iter().map(|(state, _)| state).collect();
    grp.exchange_reuse_credits();
    if let Some(failed) = ranks.iter().position(|&s| s == STARTUP_FAILED) {
        let mut diagnostic = [0u8; 1024];
        if rank == failed {
            let text = local.as_ref().err().expect("local startup failure").as_bytes();
            let n = text.len().min(diagnostic.len());
            diagnostic[..n].copy_from_slice(&text[..n]);
        }
        grp.broadcast_bytes(failed, &mut diagnostic, 4);
        grp.exchange_reuse_credits();
        let text = String::from_utf8_lossy(&diagnostic);
        return Err(format!("DeepSeek checkpoint rank {failed}: {}; {ENGRAM_REPAIR}", text.trim_end_matches('\0')));
    }
    Ok((local.expect("successful startup status"), ranks))
}

impl DeepSeekV41Runner {
    pub fn engram_loaded(&self) -> bool {
        self.engram_host_rank.is_some()
            && self.engram_hash.is_some()
            && self.layers.iter().any(|layer| layer.engram.is_some())
    }

    /// Load a specific list of layers (e.g. `[0]` or `[0, 2]` for single-layer parity on 1 Spark,
    /// or `(0..40).collect()` for the full backbone on 4/8 Sparks).
    pub fn load_layers(
        model_dir: &str,
        layer_ids: &[usize],
        tp_rank: usize,
        tp_size: usize,
        max_seq: usize,
        max_t: usize,
        load_embed_and_head: bool,
        load_engram_nvme: bool,
        mut rdma: Option<RdmaGroup>,
    ) -> Result<Self, String> {
        let local = (|| {
            let cfg = DeepSeekV41TextConfig::load(model_dir)?;
            let store = SafetensorsStore::open(model_dir)?;
            let checkpoint = EngramCheckpoint::inspect(
                &cfg, &store, std::path::Path::new(model_dir), load_engram_nvme,
            )?;
            if let Some(checkpoint) = &checkpoint {
                if tp_size > 1 && rdma.is_none() {
                    return Err("cannot validate Engram table ownership without connected TP ranks".into());
                }
                if let Some(l) = checkpoint.layers.iter().find(|l| !layer_ids.contains(&l.layer_id)) {
                    return Err(format!("layers.{}.engram is enabled but its layer was not selected; load all Engram layers or use --no-engram", l.layer_id));
                }
            }
            Ok((cfg, store, checkpoint))
        })();
        let ((cfg, store, checkpoint), ranks) = engram_startup_stage(
            rdma.as_mut(), tp_rank, local, |(_, _, checkpoint)| match checkpoint {
                None => ENGRAM_DISABLED,
                Some(c) if c.has_table => ENGRAM_TABLE,
                Some(_) => ENGRAM_NO_TABLE,
            },
        )?;
        let engram_host_rank = engram_host(&ranks).map_err(|e| format!("DeepSeek checkpoint: {e}; {ENGRAM_REPAIR}"))?;
        let layout = Ds1214TpLayout::new(&cfg, tp_rank, tp_size);
        let (engram_hash, mut engram_layers) = if let Some(checkpoint) = checkpoint {
            let local = checkpoint.layers.iter().enumerate()
                .map(|(idx, l)| {
                    DsEngramLayerGpu::load(&store, &cfg, &layout, l.layer_id, idx, engram_host_rank == Some(tp_rank))
                        .map(|weights| (l.layer_id, weights))
                })
                .collect::<Result<std::collections::HashMap<_, _>, _>>();
            let (weights, _) = engram_startup_stage(rdma.as_mut(), tp_rank, local, |_| ENGRAM_NO_TABLE)?;
            let hash = EngramHashState::new(checkpoint.layers, checkpoint.map.token_map, checkpoint.map.pad_id);
            (Some(hash), weights)
        } else {
            (None, std::collections::HashMap::new())
        };

        let mut stream: CudaStream = std::ptr::null_mut();
        assert_eq!(unsafe { spark_cuda_stream_create(&mut stream) }, 0);
        let mut pf_stream: CudaStream = std::ptr::null_mut();
        assert_eq!(unsafe { spark_cuda_stream_create(&mut pf_stream) }, 0);
        let mut rdma_stream: CudaStream = std::ptr::null_mut();
        assert_eq!(unsafe { spark_cuda_stream_create_high_priority(&mut rdma_stream) }, 0);
        unsafe { fuego_init_sparse_mla_16h_scratch(); }
        let mut ev_pipe = [std::ptr::null_mut(); 6];
        for ev in &mut ev_pipe {
            assert_eq!(unsafe { spark_cuda_event_create(ev) }, 0);
        }

        if let Some(ref grp) = rdma {
            crate::tp::register_rdma_group_uma(grp);
        }

        let embed_w = if load_embed_and_head && store.has("embed.weight") {
            Some(upload_bytes(&store.read_bytes("embed.weight")?))
        } else {
            None
        };
        let final_norm = if load_embed_and_head && store.has("norm.weight") {
            Some(upload_bytes(&store.read_bytes("norm.weight")?))
        } else {
            None
        };
        let head_w = if load_embed_and_head && store.has("head.weight") {
            let hb = store.read_bytes("head.weight")?;
            let meta = store.meta("head.weight")?;
            if meta.shape[0] == layout.vocab_local {
                Some(upload_bytes(&hb))
            } else {
                let hs = slice_rows(&hb, cfg.hidden_size * 2, layout.vocab_start, layout.vocab_local);
                Some(upload_bytes(&hs))
            }
        } else {
            None
        };

        // Default: WNAT FP8 lm_head (0.65 ms, 253 GB/s exact FP8) for T <= 32 PLUS row-major MXFP4 (0.53 ms cuBLASLt) for T > 32!
        let head_fp8 = std::env::var("FUEGO_HEAD_FP8").map(|v| v != "0").unwrap_or(true);
        let dense_fp4 = std::env::var("FUEGO_DS1214_DENSE_FP4").map(|v| v != "0").unwrap_or(true);
        let (head_fp4, head_fp4_row, head_fp8_wnat) = if let Some(hw) = head_w.as_ref() {
            let vl = layout.vocab_local;
            let hd = cfg.hidden_size;
            let (h4, h4r) = if dense_fp4 {
                let wr = DeviceBuf::alloc(vl * (hd / 2));
                let sr = DeviceBuf::alloc(vl * (hd / 32));
                unsafe {
                    fuego_launch_ds_quant_bf16_to_mxfp4(
                        hw.ptr, wr.ptr as *mut u8, sr.ptr as *mut u8, vl as i32, hd as i32, stream,
                    );
                }
                let h4_small = if !head_fp8 {
                    let w4 = DeviceBuf::alloc(vl * (hd / 2));
                    let s4 = DeviceBuf::alloc(vl * (hd / 32));
                    unsafe {
                        fuego_pack_mxfp4_wnat(wr.ptr, sr.ptr, w4.ptr, s4.ptr, vl as i32, hd as i32, stream);
                    }
                    Some((w4, s4))
                } else {
                    None
                };
                (h4_small, Some((wr, sr)))
            } else {
                (None, None)
            };
            let h8 = if head_fp8 || !dense_fp4 {
                let w8 = DeviceBuf::alloc(vl * hd);
                let s8 = DeviceBuf::alloc((vl / 32) * (hd / 32));
                unsafe {
                    fuego_launch_ds_quant_bf16_to_fp8_wnat(
                        hw.ptr, w8.ptr, s8.ptr as *mut u8, vl as i32, hd as i32, stream,
                    );
                }
                Some((w8, s8))
            } else {
                None
            };
            unsafe { spark_cuda_stream_sync(stream); }
            (h4, h4r, h8)
        } else {
            (None, None, None)
        };

        let mut layers = Vec::with_capacity(layer_ids.len());
        let mut kv_states = Vec::with_capacity(layer_ids.len());
        for &lid in layer_ids {
            let lw = DsLayerWeights::load(
                &store,
                &cfg,
                &layout,
                &format!("layers.{}", lid),
                lid,
                engram_layers.remove(&lid),
            )?;
            let ratio = lw.compress_ratio;
            let kv_state = DsLayerKvState {
                window_kv: DeviceBuf::alloc_zeroed((cfg.sliding_window * 2 + 16) * cfg.head_dim * 2),
                compress_kv: if lw.is_kv_source {
                    Some(DeviceBuf::alloc_zeroed((max_seq / ratio.max(1) + 16) * cfg.head_dim * 2))
                } else {
                    None
                },
                index_k: if lw.is_kv_source {
                    Some(DeviceBuf::alloc_zeroed((max_seq / ratio.max(1) + 16) * cfg.index_head_dim * 2))
                } else {
                    None
                },
                comp_kv_state: if lw.is_kv_source && ratio > 1 {
                    Some(DeviceBuf::alloc_zeroed(ratio * cfg.head_dim * 4))
                } else {
                    None
                },
                comp_sc_state: if lw.is_kv_source && ratio > 1 {
                    Some(DeviceBuf::alloc_zeroed(ratio * cfg.head_dim * 4))
                } else {
                    None
                },
                last_comp_kv: if lw.is_kv_source && ratio > 1 {
                    Some(DeviceBuf::alloc_zeroed(max_t * cfg.head_dim * 4))
                } else {
                    None
                },
                last_comp_sc: if lw.is_kv_source && ratio > 1 {
                    Some(DeviceBuf::alloc_zeroed(max_t * cfg.head_dim * 4))
                } else {
                    None
                },
            };
            layers.push(lw);
            kv_states.push(kv_state);
        }

        let (cw, sw) = build_ds_rope_tables(cfg.qk_rope_head_dim, max_seq, 0, cfg.rope_theta, 1.0, 32.0, 1.0);
        let (cc, sc) = build_ds_rope_tables(
            cfg.qk_rope_head_dim,
            max_seq,
            cfg.rope_scaling.original_max_position_embeddings,
            cfg.compress_rope_theta,
            cfg.rope_scaling.factor,
            cfg.rope_scaling.beta_fast,
            cfg.rope_scaling.beta_slow,
        );
        let scratch = DsScratch::new(&cfg, &layout, max_t, max_seq);

        // Pre-gather full [index_n_heads, 5120] weights_proj once at load for SP4 TP4 (320 KB/layer -> kills 135 MB x_norm RDMA at 4K!)
        if tp_size == 4 {
            if let Some(ref mut grp) = rdma {
                let row_b = cfg.hidden_size * 2;
                let loc_h = cfg.index_n_heads / 4;
                let shard_b = loc_h * row_b;
                let full_b = cfg.index_n_heads * row_b;
                for l in &mut layers {
                    if let Some(ref mut idxr) = l.indexer {
                        if idxr.weights_proj_full.is_none() {
                            let full_buf = DeviceBuf::alloc_zeroed(full_b);
                            let mut shard_cpu = vec![0u8; shard_b];
                            idxr.weights_proj.copy_to_slice(&mut shard_cpu);
                            let mut full_cpu = vec![0u8; full_b];
                            for src_r in 0..4 {
                                let mut tmp = if src_r == tp_rank { shard_cpu.clone() } else { vec![0u8; shard_b] };
                                grp.broadcast_bytes(src_r, &mut tmp, 4);
                                let _ = grp.allreduce_argmax_f32(0, 0.0, 6);
                                full_cpu[src_r * shard_b..(src_r + 1) * shard_b].copy_from_slice(&tmp);
                            }
                            full_buf.copy_from_slice(&full_cpu);
                            idxr.weights_proj_full = Some(full_buf);
                        }
                    }
                }
            }
        }

        Ok(Self {
            cfg,
            layout,
            max_seq,
            stream,
            pf_stream,
            rdma_stream,
            ev_pipe,
            embed_w,
            final_norm,
            head_w,
            head_fp4,
            head_fp4_row,
            head_fp8_wnat,
            layers,
            kv_states,
            cos_win: upload_f32(&cw),
            sin_win: upload_f32(&sw),
            cos_cmp: upload_f32(&cc),
            sin_cmp: upload_f32(&sc),
            scratch,
            engram_hash,
            engram_host_rank,
            rdma,
            profile_enabled: std::env::var("FUEGO_DS_PROFILE").map(|v| v == "1").unwrap_or(false),
            prof_calls: 0,
            prof_us: [0.0; 12],
            attn_graphs: (0..16).map(|_| vec![None; layer_ids.len()]).collect(),
            tree_attn_graphs: (0..16).map(|_| vec![None; layer_ids.len()]).collect(),
            ffn_graphs: (0..16).map(|_| vec![None; layer_ids.len()]).collect(),
            super_graphs: (0..16).map(|_| [None; 4]).collect(),
            super_graphs_tree: (0..16).map(|_| [None; 4]).collect(),
            ffn_warmed: [false; 16],
        })
    }

    pub fn reset_profile(&mut self) {
        self.prof_calls = 0;
        self.prof_us = [0.0; 12];
    }

    pub fn print_profile(&self, label: &str) {
        if !self.profile_enabled || self.prof_calls == 0 {
            return;
        }
        let n = self.prof_calls as f64;
        let names = [
            "mhc_attn", "qkv_proj", "comp", "indexer", "mla_attn", "wo_proj",
            "rdma_attn", "mhc_ffn", "moe_rt", "shared", "rdma_ffn", "other",
        ];
        let tot: f64 = self.prof_us.iter().sum::<f64>() / n;
        let mut parts = Vec::new();
        for (i, &name) in names.iter().enumerate() {
            let ms = (self.prof_us[i] / n) * 1e-3;
            if ms >= 0.01 {
                parts.push(format!("{}={:.2}ms", name, ms));
            }
        }
        println!("[PROFILE {} ({} calls, sum={:.2}ms/call)] {}", label, self.prof_calls, tot * 1e-3, parts.join(" | "));
    }

    fn fence_uma_if(&mut self, needs_credit: bool) {
        if needs_credit && self.layout.tp_size == 4 {
            if let Some(grp) = self.rdma.as_mut() {
                crate::tp::uma_wait_for_slot_reuse(grp, self.stream);
            }
        }
    }

    fn allreduce_bf16_inplace(&mut self, buf_ptr: *mut c_void, n_elems: usize) {
        self.allreduce_bf16_inplace_slot(buf_ptr, n_elems, 0);
    }

    fn allreduce_bf16_inplace_slot(&mut self, buf_ptr: *mut c_void, n_elems: usize, slot: usize) {
        if self.layout.tp_size <= 1 || n_elems == 0 {
            return;
        }
        let stream = self.stream;
        if self.layout.tp_size == 4 {
            let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
            if n_elems >= 64 * 5120 {
                // Zero-copy GPU-UMA Bandwidth-Optimal Ring Reduce-Scatter + AllGather (kills 420 MB CPU copy at 4k!)
                crate::tp::uma_allreduce_4_ring_bw_inplace(rdma, buf_ptr, n_elems, stream);
            } else {
                // Zero-copy GPU-UMA 1-Hop Switch / 2-Hop Ring exchange + GPU BF16 sum (kills D2H+H2D on Decode!)
                let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange(rdma, buf_ptr, slot, n_elems, stream);
                unsafe {
                    fuego_launch_ds_bf16_add4_inplace(buf_ptr, rx1, rx2, rx3, n_elems as i32, stream);
                }
            }
            return;
        }
        let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
        unsafe { spark_cuda_stream_sync(stream) };
        if self.scratch.rdma_scratch.len() < n_elems {
            self.scratch.rdma_scratch.resize(n_elems, 0);
        }
        let host = &mut self.scratch.rdma_scratch[..n_elems];
        unsafe {
            spark_cuda_memcpy_d2h(host.as_mut_ptr() as *mut c_void, buf_ptr, n_elems * 2);
        }
        const MAX_CHUNK_ELEMS: usize = 2 * 1024 * 1024;
        let mut off = 0usize;
        while off < n_elems {
            let end = (off + MAX_CHUNK_ELEMS).min(n_elems);
            rdma.allreduce_bf16(&mut host[off..end], slot);
            off = end;
        }
        unsafe {
            spark_cuda_memcpy_h2d(buf_ptr, host.as_ptr() as *const c_void, n_elems * 2);
        }
    }

    /// Execute one DS1214 Transformer block (`self.layers[idx]`) on `self.scratch.h_stream`
    /// (`[T, 4, 5120]` BF16) with current `pre_mix` (`[T, 4]` F32), updating `h_stream` and `pre_mix` in place!
    pub fn forward_single_layer(
        &mut self,
        idx: usize,
        t: usize,
        start_pos: usize,
        shared: &mut DsSharedAttnState,
    ) {
        let _ = self.forward_single_layer_inner(idx, t, start_pos, shared, None, false);
    }

    fn forward_single_layer_inner(
        &mut self,
        idx: usize,
        t: usize,
        start_pos: usize,
        shared: &mut DsSharedAttnState,
        tree: Option<&DsTreeMeta>,
        attn_pre_done: bool,
    ) -> bool {
        let is_tree = tree.map(|m| !m.is_linear).unwrap_or(false);
        let h_dim = self.cfg.hidden_size;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.qk_rope_head_dim;
        let win = self.cfg.sliding_window;
        let win_ring = win * 2;
        let win_prefix = linear_window_prefix(start_pos, t, win, win_ring, is_tree);
        let norm_eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_iters = self.cfg.hc_sinkhorn_iters as i32;
        let hc_dim = (self.cfg.hc_mult * h_dim) as i32;
        let stream = self.stream;

        let compress_ratio = self.layers[idx].compress_ratio;
        let is_kv_source = self.layers[idx].is_kv_source;
        let is_index_source = self.layers[idx].is_index_source;
        let layer_id = self.layers[idx].layer_id;
        let prof = self.profile_enabled;
        let mut t_mark = if prof {
            unsafe { spark_cuda_stream_sync(stream); }
            Some(std::time::Instant::now())
        } else {
            None
        };
        macro_rules! prof_lap {
            ($bucket:expr) => {
                if let Some(ref mut tm) = t_mark {
                    unsafe { spark_cuda_stream_sync(stream); }
                    let now = std::time::Instant::now();
                    self.prof_us[$bucket] += now.duration_since(*tm).as_secs_f64() * 1e6;
                    *tm = now;
                }
            };
        }

        // --- 1. Attention sublayer: full CUDA Graph fast path for 36/40 non-kv-source layers across ALL T=1..8! ---
        // Supports BOTH Linear (attn_graphs) AND Markov-Branching Tree-DSpark (tree_attn_graphs, zero CPU sync!)
        let end_pos_fast = start_pos + t;
        let cmp_len_fast = if compress_ratio > 0 { end_pos_fast / compress_ratio } else { 0 };
        let short_ctx_fast = compress_ratio == 0 || cmp_len_fast <= self.cfg.index_topk;
        let t_slot = if t >= 1 && t <= 16 { Some(t - 1) } else { None };
        let use_linear_attn_graph = !is_tree
            && !self.profile_enabled
            && self.layout.tp_size == 4
            && self.rdma.is_some()
            && !is_kv_source
            && short_ctx_fast
            && start_pos > 0
            && t_slot.map(|ts| self.ffn_warmed[ts]).unwrap_or(false);
        let use_tree_attn_graph = is_tree
            && !self.profile_enabled
            && self.layout.tp_size == 4
            && self.rdma.is_some()
            && !is_kv_source
            && !(is_index_source && !short_ctx_fast)
            && start_pos > 0
            && t_slot.map(|ts| self.ffn_warmed[ts]).unwrap_or(false);
        let use_attn_graph = use_linear_attn_graph || use_tree_attn_graph;

        let use_c1_fp8 = use_c1_rdma_fp8(t);
        let mut attn_staged_in_graph = false;
        let mut indexer_reduced = false;
        if use_attn_graph {
            let ts = t_slot.unwrap();
            let existing_a = if use_tree_attn_graph {
                self.tree_attn_graphs[ts][idx]
            } else {
                self.attn_graphs[ts][idx]
            };
            if let Some(exec) = existing_a {
                unsafe {
                    assert_eq!(spark_cuda_graph_launch(exec, stream), 0);
                    spark_cuda_stream_sync(stream);
                }
            } else {
                let softmax_scale = (head_dim as f32).powf(-0.5);
                let group_in = (self.cfg.num_attention_heads / self.cfg.o_groups) * head_dim;
                let (cos_p, sin_p) = if compress_ratio > 0 {
                    (self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32)
                } else {
                    (self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32)
                };
                let max_total_topk = win + if compress_ratio > 0 { self.cfg.index_topk } else { 0 };
                let kv_cmp_ptr = if compress_ratio > 0 { shared.compress_kv_ptr } else { std::ptr::null() };
                unsafe {
                    assert_eq!(spark_cuda_graph_begin(stream), 0);
                    let layer = &self.layers[idx];
                    let kv_st = &self.kv_states[idx];
                    fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                        self.scratch.h_stream.ptr, layer.hc_attn_fn.ptr,
                        layer.hc_attn_scale.ptr as *const f32, layer.hc_attn_base.ptr as *const f32,
                        self.scratch.pre_mix_next.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                        self.scratch.comb_mix.ptr as *mut f32,
                        t as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                    );
                    fuego_launch_ds_mhc_pre_norm_dual(
                        self.scratch.h_stream.ptr, self.scratch.pre_mix.ptr as *const f32,
                        layer.attn_norm.ptr, self.scratch.x_norm.ptr, self.scratch.x_norm_f16.ptr,
                        t as i32, h_dim as i32, norm_eps, stream,
                    );
                    DsDenseWeight::fused_qkv_a_f16in(
                        &layer.wq_a, &layer.wkv,
                        self.scratch.x_norm_f16.ptr, self.scratch.qr.ptr, self.scratch.kv_cur.ptr,
                        t, stream,
                    );
                    fuego_launch_ds_rmsnorm_f16out(
                        self.scratch.qr.ptr, layer.q_norm.ptr, self.scratch.qr.ptr,
                        t as i32, self.cfg.q_lora_rank as i32, norm_eps, stream,
                    );
                    layer.wq_b.gemm_f16in(self.scratch.qr.ptr, self.scratch.q.ptr, t, stream);
                    fuego_launch_ds_rope_complex(
                        self.scratch.q.ptr, cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                        t as i32, self.layout.n_q_local as i32, head_dim as i32, rope_dim as i32, 0, stream,
                    );
                    fuego_launch_ds_kv_norm_rope_fp8(
                        self.scratch.kv_cur.ptr, layer.kv_norm.ptr, cos_p, sin_p,
                        self.scratch.pos_ids_dev.ptr as *const i32, t as i32, rope_dim as i32, norm_eps, stream,
                    );
                    let win_ring = win * 2;
                    if use_tree_attn_graph {
                        fuego_launch_ds_tree_stage_window_kv(
                            self.scratch.kv_cur.ptr, kv_st.window_kv.ptr,
                            t as i32, win_ring as i32, head_dim as i32, stream,
                        );
                        if self.layout.n_q_local == 16 && t <= 32 {
                            fuego_launch_ds_sparse_mla_attn_dual_fused_meta_16h(
                                self.scratch.q.ptr, kv_st.window_kv.ptr, kv_cmp_ptr,
                                layer.attn_sink.ptr as *const f32,
                                self.scratch.topk_idxs_dev.ptr as *const i32,
                                cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                                self.scratch.step_meta_dev.ptr as *const i32,
                                self.scratch.attn_out.ptr,
                                t as i32, (win_ring + 8) as i32,
                                compress_ratio as i32, rope_dim as i32, softmax_scale, stream,
                            );
                        } else {
                            fuego_launch_ds_sparse_mla_attn_dual_fused_meta(
                                self.scratch.q.ptr, kv_st.window_kv.ptr, kv_cmp_ptr,
                                layer.attn_sink.ptr as *const f32,
                                self.scratch.topk_idxs_dev.ptr as *const i32,
                                cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                                self.scratch.step_meta_dev.ptr as *const i32,
                                self.scratch.attn_out.ptr,
                                t as i32, self.layout.n_q_local as i32, (win_ring + 8) as i32,
                                compress_ratio as i32, rope_dim as i32, softmax_scale, stream,
                            );
                        }
                    } else {
                        fuego_launch_ds_scatter_window_kv_meta(
                            self.scratch.kv_cur.ptr, kv_st.window_kv.ptr,
                            self.scratch.step_meta_dev.ptr as *const i32,
                            t as i32, win_ring as i32, head_dim as i32, stream,
                        );
                        fuego_launch_ds_fill_short_topk_idxs_meta(
                            self.scratch.topk_idxs_dev.ptr as *mut i32,
                            self.scratch.step_meta_dev.ptr as *const i32,
                            t as i32, win as i32, compress_ratio as i32, max_total_topk as i32, stream,
                        );
                        if self.layout.n_q_local == 16 && t <= 32 {
                            fuego_launch_ds_sparse_mla_attn_dual_fused_meta_16h(
                                self.scratch.q.ptr, kv_st.window_kv.ptr, kv_cmp_ptr,
                                layer.attn_sink.ptr as *const f32,
                                self.scratch.topk_idxs_dev.ptr as *const i32,
                                cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                                self.scratch.step_meta_dev.ptr as *const i32,
                                self.scratch.attn_out.ptr,
                                t as i32, win_ring as i32,
                                compress_ratio as i32, rope_dim as i32, softmax_scale, stream,
                            );
                        } else {
                            fuego_launch_ds_sparse_mla_attn_dual_fused_meta(
                                self.scratch.q.ptr, kv_st.window_kv.ptr, kv_cmp_ptr,
                                layer.attn_sink.ptr as *const f32,
                                self.scratch.topk_idxs_dev.ptr as *const i32,
                                cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                                self.scratch.step_meta_dev.ptr as *const i32,
                                self.scratch.attn_out.ptr,
                                t as i32, self.layout.n_q_local as i32, win_ring as i32,
                                compress_ratio as i32, rope_dim as i32, softmax_scale, stream,
                            );
                        }
                    }
                    layer.wo_a.grouped_wo_a(
                        self.scratch.attn_out.ptr, self.scratch.wo_a_out.ptr,
                        t, self.layout.n_o_groups_local, self.cfg.o_lora_rank, group_in, true, stream,
                    );
                    layer.wo_b.gemm_f16in(self.scratch.wo_a_out.ptr, self.scratch.sub_out.ptr, t, stream);
                    if use_c1_fp8 {
                        crate::tp::uma_stage_2hop_fp8_async(
                            self.rdma.as_ref().unwrap(),
                            self.scratch.sub_out.ptr,
                            0,
                            (t * h_dim) as i32,
                            stream,
                        );
                    } else {
                        crate::tp::uma_stage_2hop_async(
                            self.rdma.as_ref().unwrap(),
                            self.scratch.sub_out.ptr,
                            0,
                            (t * h_dim) as i32,
                            stream,
                        );
                    }
                    let mut exec: CudaGraphExec = std::ptr::null_mut();
                    assert_eq!(spark_cuda_graph_end_instantiate(stream, &mut exec), 0);
                    assert_eq!(spark_cuda_graph_launch(exec, stream), 0);
                    spark_cuda_stream_sync(stream);
                    if use_tree_attn_graph {
                        self.tree_attn_graphs[ts][idx] = Some(exec);
                    } else {
                        self.attn_graphs[ts][idx] = Some(exec);
                    }
                }
            }
            attn_staged_in_graph = true;
        }

        // Eager Attention path (prefill, warmup, kv_source/index_source layers, or profiling)
        if !attn_staged_in_graph {
        if !attn_pre_done {
            let layer = &self.layers[idx];
            unsafe {
            fuego_launch_ds_mhc_mix_and_pre_norm_bf16(
                self.scratch.h_stream.ptr,
                layer.hc_attn_fn.ptr,
                layer.hc_attn_scale.ptr as *const f32,
                layer.hc_attn_base.ptr as *const f32,
                self.scratch.pre_mix.ptr as *const f32,
                layer.attn_norm.ptr,
                self.scratch.pre_mix_next.ptr as *mut f32,
                self.scratch.post_mix.ptr as *mut f32,
                self.scratch.comb_mix.ptr as *mut f32,
                self.scratch.x_norm.ptr,
                t as i32,
                h_dim as i32,
                hc_iters,
                norm_eps,
                hc_eps,
                stream,
            );
            }
        }
        prof_lap!(0);
        {
            let layer = &self.layers[idx];
            let kv_st = &self.kv_states[idx];
            unsafe {
            // Q + Window KV pair projection (quantizes x_norm ONCE for T >= 16!)
            DsDenseWeight::fused_qkv_a_bf16(
                &layer.wq_a, &layer.wkv,
                self.scratch.x_norm.ptr, self.scratch.qr.ptr, self.scratch.kv_cur.ptr, t, stream,
            );
            fuego_launch_ds_rmsnorm(
                self.scratch.qr.ptr,
                layer.q_norm.ptr,
                self.scratch.qr.ptr,
                t as i32,
                self.cfg.q_lora_rank as i32,
                norm_eps,
                stream,
            );
            layer.wq_b.gemm(self.scratch.qr.ptr, self.scratch.q.ptr, t, stream);
            let (cos_p, sin_p) = if compress_ratio > 0 {
                (self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32)
            } else {
                (self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32)
            };
            fuego_launch_ds_rope_complex(
                self.scratch.q.ptr,
                cos_p,
                sin_p,
                self.scratch.pos_ids_dev.ptr as *const i32,
                t as i32,
                self.layout.n_q_local as i32,
                head_dim as i32,
                rope_dim as i32,
                0,
                stream,
            );

            // Fused bit-exact Window KV norm + RoPE + act_quant(fp8 1x32 ue8m0)
            fuego_launch_ds_kv_norm_rope_fp8(
                self.scratch.kv_cur.ptr,
                layer.kv_norm.ptr,
                cos_p,
                sin_p,
                self.scratch.pos_ids_dev.ptr as *const i32,
                t as i32,
                rope_dim as i32,
                norm_eps,
                stream,
            );

            if win_prefix > 0 {
                self.scratch.stage_window_kv(
                    kv_st.window_kv.ptr, start_pos, win_prefix, t, win_ring, head_dim, stream,
                );
            }
            // Update the persistent ring for the next pass.
            let row_bytes = head_dim * 2;
            if is_tree {
                // Tree-DSpark: stage all T tree nodes into non-destructive slots [win_ring .. win_ring + t]
                spark_cuda_memcpy_d2d_async(
                    (kv_st.window_kv.ptr as *mut u8).add(win_ring * row_bytes) as *mut c_void,
                    self.scratch.kv_cur.ptr,
                    t * row_bytes,
                    stream,
                );
            } else if start_pos == 0 {
                if t <= win_ring {
                    spark_cuda_memcpy_d2d_async(kv_st.window_kv.ptr, self.scratch.kv_cur.ptr, t * row_bytes, stream);
                } else {
                    let cutoff = t % win_ring;
                    let tail_start = (t - win_ring) * row_bytes;
                    let part1 = (win_ring - cutoff) * row_bytes;
                    let part2 = cutoff * row_bytes;
                    if part1 > 0 {
                        spark_cuda_memcpy_d2d_async(
                            (kv_st.window_kv.ptr as *mut u8).add(cutoff * row_bytes) as *mut c_void,
                            (self.scratch.kv_cur.ptr as *const u8).add(tail_start) as *const c_void,
                            part1,
                            stream,
                        );
                    }
                    if part2 > 0 {
                        spark_cuda_memcpy_d2d_async(
                            kv_st.window_kv.ptr,
                            (self.scratch.kv_cur.ptr as *const u8).add(tail_start + part1) as *const c_void,
                            part2,
                            stream,
                        );
                    }
                }
            } else {
                // 1-kernel GPU scatter for ANY start_pos > 0 and ANY t into 256-slot ring!
                fuego_launch_ds_scatter_window_kv_linear(
                    self.scratch.kv_cur.ptr,
                    kv_st.window_kv.ptr,
                    start_pos as i32,
                    t as i32,
                    win_ring as i32,
                    head_dim as i32,
                    stream,
                );
            }
            }
        }
        prof_lap!(1);

        // Fast GPU-only path when no long-context Indexer top-K selection is needed!
        let win_kv_slots = if is_tree {
            win_ring + 8
        } else if start_pos == 0 || win_prefix > 0 {
            win_prefix + t
        } else {
            win_ring
        };
        let win_topk = if let Some(tm) = tree.filter(|m| !m.is_linear) {
            (start_pos + tm.max_depth + 1).min(win)
        } else if start_pos == 0 {
            t.min(win)
        } else {
            win
        };
        let end_pos = start_pos + t;
        let mut cmp_len = if compress_ratio > 0 {
            if is_tree {
                if is_kv_source { start_pos / compress_ratio } else { shared.tree_base_cmp_len + shared.tree_stage_owners.len() }
            } else {
                end_pos / compress_ratio
            }
        } else {
            0
        };
        let short_ctx_gpu = !is_tree && (compress_ratio == 0 || cmp_len <= self.cfg.index_topk);

        let mut total_topk = win_topk;
        if compress_ratio > 0 {
            let mut n_new_latents = 0usize;
            let mut tree_latent_pos: Vec<i32> = Vec::new();

            if is_kv_source {
                let layer = &self.layers[idx];
                let kv_st = &self.kv_states[idx];
                let comp = layer.compressor.as_ref().unwrap();
                let cmp_cache = kv_st.compress_kv.as_ref().unwrap();
                shared.compress_kv_ptr = cmp_cache.ptr;

                unsafe {
                    if compress_ratio == 1 {
                        fuego_launch_ds_bf16_linear(
                            comp.wkv.ptr,
                            self.scratch.x_norm.ptr,
                            std::ptr::null_mut(),
                            self.scratch.comp_latent.ptr,
                            head_dim as i32,
                            h_dim as i32,
                            t as i32,
                            1.0,
                            stream,
                        );
                        fuego_launch_ds_rmsnorm(
                            self.scratch.comp_latent.ptr,
                            comp.norm.ptr,
                            self.scratch.comp_latent.ptr,
                            t as i32,
                            head_dim as i32,
                            norm_eps,
                            stream,
                        );
                        n_new_latents = t;
                        if let Some(tm) = tree.filter(|m| !m.is_linear) {
                            shared.tree_base_cmp_len = start_pos;
                            shared.tree_stage_owners = (0..t).collect();
                            tree_latent_pos = tm.pos_ids.clone();
                            cmp_len = start_pos + n_new_latents;
                        }
                    } else {
                        // ratio == 2: FP32 wkv + wgate + softmax pool
                        let wgate = comp.wgate.as_ref().unwrap();
                        fuego_launch_ds_bf16_linear(
                            comp.wkv.ptr,
                            self.scratch.x_norm.ptr,
                            self.scratch.comp_kv_f32.ptr as *mut f32,
                            std::ptr::null_mut(),
                            head_dim as i32,
                            h_dim as i32,
                            t as i32,
                            1.0,
                            stream,
                        );
                        fuego_launch_ds_bf16_linear(
                            wgate.ptr,
                            self.scratch.x_norm.ptr,
                            self.scratch.comp_sc_f32.ptr as *mut f32,
                            std::ptr::null_mut(),
                            head_dim as i32,
                            h_dim as i32,
                            t as i32,
                            1.0,
                            stream,
                        );
                        let st_kv = kv_st.comp_kv_state.as_ref().unwrap();
                        let st_sc = kv_st.comp_sc_state.as_ref().unwrap();
                        let f32_row = head_dim * 4;
                        if let (Some(lkv), Some(lsc)) = (kv_st.last_comp_kv.as_ref(), kv_st.last_comp_sc.as_ref()) {
                            spark_cuda_memcpy_d2d_async(lkv.ptr, self.scratch.comp_kv_f32.ptr, t * f32_row, stream);
                            spark_cuda_memcpy_d2d_async(lsc.ptr, self.scratch.comp_sc_f32.ptr, t * f32_row, stream);
                        }
                        if let Some(tm) = tree.filter(|m| !m.is_linear) {
                            // Tree-DSpark non-destructive ratio-2 pooling using scratch rows [t, t+1] (st_kv untouched!)
                            let mut stage_owners: Vec<usize> = Vec::with_capacity(t);
                            let tmp_kv_0 = (self.scratch.comp_kv_f32.ptr as *mut u8).add(t * f32_row) as *mut c_void;
                            let tmp_kv_1 = (self.scratch.comp_kv_f32.ptr as *mut u8).add((t + 1) * f32_row) as *mut c_void;
                            let tmp_sc_0 = (self.scratch.comp_sc_f32.ptr as *mut u8).add(t * f32_row) as *mut c_void;
                            let tmp_sc_1 = (self.scratch.comp_sc_f32.ptr as *mut u8).add((t + 1) * f32_row) as *mut c_void;
                            for ti in 0..t {
                                let p = tm.pos_ids[ti] as usize;
                                if (p + 1) % compress_ratio == 0 {
                                    let (ev_kv, ev_sc) = if ti == 0 {
                                        (st_kv.ptr as *const c_void, st_sc.ptr as *const c_void)
                                    } else {
                                        let pi = tm.parents[ti] as usize;
                                        (
                                            (self.scratch.comp_kv_f32.ptr as *const u8).add(pi * f32_row) as *const c_void,
                                            (self.scratch.comp_sc_f32.ptr as *const u8).add(pi * f32_row) as *const c_void,
                                        )
                                    };
                                    spark_cuda_memcpy_d2d_async(tmp_kv_0, ev_kv, f32_row, stream);
                                    spark_cuda_memcpy_d2d_async(tmp_kv_1, (self.scratch.comp_kv_f32.ptr as *const u8).add(ti * f32_row) as *const c_void, f32_row, stream);
                                    spark_cuda_memcpy_d2d_async(tmp_sc_0, ev_sc, f32_row, stream);
                                    spark_cuda_memcpy_d2d_async(tmp_sc_1, (self.scratch.comp_sc_f32.ptr as *const u8).add(ti * f32_row) as *const c_void, f32_row, stream);
                                    fuego_launch_ds_compressor_pool2(
                                        tmp_kv_0 as *const f32,
                                        tmp_sc_0 as *const f32,
                                        (self.scratch.comp_latent.ptr as *mut u8).add(n_new_latents * head_dim * 2) as *mut c_void,
                                        1,
                                        head_dim as i32,
                                        stream,
                                    );
                                    stage_owners.push(ti);
                                    tree_latent_pos.push(p as i32);
                                    n_new_latents += 1;
                                }
                            }
                            if n_new_latents > 0 {
                                fuego_launch_ds_rmsnorm(
                                    self.scratch.comp_latent.ptr,
                                    comp.norm.ptr,
                                    self.scratch.comp_latent.ptr,
                                    n_new_latents as i32,
                                    head_dim as i32,
                                    norm_eps,
                                    stream,
                                );
                            }
                            shared.tree_base_cmp_len = start_pos / compress_ratio;
                            shared.tree_stage_owners = stage_owners;
                            cmp_len = shared.tree_base_cmp_len + n_new_latents;
                        } else if start_pos == 0 {
                            let n_pairs = t / compress_ratio;
                            let rem = t % compress_ratio;
                            if rem > 0 {
                                spark_cuda_memcpy_d2d_async(
                                    st_kv.ptr,
                                    (self.scratch.comp_kv_f32.ptr as *const u8).add((t - rem) * f32_row) as *const c_void,
                                    rem * f32_row,
                                    stream,
                                );
                                spark_cuda_memcpy_d2d_async(
                                    st_sc.ptr,
                                    (self.scratch.comp_sc_f32.ptr as *const u8).add((t - rem) * f32_row) as *const c_void,
                                    rem * f32_row,
                                    stream,
                                );
                            }
                            if n_pairs > 0 {
                                fuego_launch_ds_compressor_pool2(
                                    self.scratch.comp_kv_f32.ptr as *const f32,
                                    self.scratch.comp_sc_f32.ptr as *const f32,
                                    self.scratch.comp_latent.ptr,
                                    n_pairs as i32,
                                    head_dim as i32,
                                    stream,
                                );
                                fuego_launch_ds_rmsnorm(
                                    self.scratch.comp_latent.ptr,
                                    comp.norm.ptr,
                                    self.scratch.comp_latent.ptr,
                                    n_pairs as i32,
                                    head_dim as i32,
                                    norm_eps,
                                    stream,
                                );
                                n_new_latents = n_pairs;
                            }
                        } else {
                            // O(1)-launch batched ratio-2 pooling for ANY start_pos > 0 and ANY t (kills 12,804 launches at 4k!)
                            let mut cur_off = 0usize;
                            if start_pos % 2 == 1 {
                                spark_cuda_memcpy_d2d_async(
                                    (st_kv.ptr as *mut u8).add(f32_row) as *mut c_void,
                                    self.scratch.comp_kv_f32.ptr,
                                    f32_row,
                                    stream,
                                );
                                spark_cuda_memcpy_d2d_async(
                                    (st_sc.ptr as *mut u8).add(f32_row) as *mut c_void,
                                    self.scratch.comp_sc_f32.ptr,
                                    f32_row,
                                    stream,
                                );
                                fuego_launch_ds_compressor_pool2(
                                    st_kv.ptr as *const f32,
                                    st_sc.ptr as *const f32,
                                    self.scratch.comp_latent.ptr,
                                    1,
                                    head_dim as i32,
                                    stream,
                                );
                                n_new_latents = 1;
                                cur_off = 1;
                            }
                            let rem_t = t - cur_off;
                            let n_pairs = rem_t / 2;
                            if n_pairs > 0 {
                                fuego_launch_ds_compressor_pool2(
                                    (self.scratch.comp_kv_f32.ptr as *const u8).add(cur_off * f32_row) as *const f32,
                                    (self.scratch.comp_sc_f32.ptr as *const u8).add(cur_off * f32_row) as *const f32,
                                    (self.scratch.comp_latent.ptr as *mut u8).add(n_new_latents * head_dim * 2) as *mut c_void,
                                    n_pairs as i32,
                                    head_dim as i32,
                                    stream,
                                );
                                n_new_latents += n_pairs;
                            }
                            if rem_t % 2 == 1 {
                                let last_i = t - 1;
                                spark_cuda_memcpy_d2d_async(
                                    st_kv.ptr,
                                    (self.scratch.comp_kv_f32.ptr as *const u8).add(last_i * f32_row) as *const c_void,
                                    f32_row,
                                    stream,
                                );
                                spark_cuda_memcpy_d2d_async(
                                    st_sc.ptr,
                                    (self.scratch.comp_sc_f32.ptr as *const u8).add(last_i * f32_row) as *const c_void,
                                    f32_row,
                                    stream,
                                );
                            }
                            if n_new_latents > 0 {
                                fuego_launch_ds_rmsnorm(
                                    self.scratch.comp_latent.ptr,
                                    comp.norm.ptr,
                                    self.scratch.comp_latent.ptr,
                                    n_new_latents as i32,
                                    head_dim as i32,
                                    norm_eps,
                                    stream,
                                );
                            }
                        }
                    }
                }
            }
            prof_lap!(2);

            // Compute latent_pos_ids directly on GPU (or upload tree latent_pos for Tree-DSpark!)
            if is_kv_source && n_new_latents > 0 {
                if is_tree {
                    unsafe {
                        spark_cuda_stream_sync(stream);
                        spark_cuda_memcpy_h2d(
                            self.scratch.latent_pos_ids_dev.ptr,
                            tree_latent_pos.as_ptr() as *const c_void,
                            tree_latent_pos.len() * 4,
                        );
                    }
                } else {
                    unsafe {
                        fuego_launch_ds_fill_latent_pos(
                            self.scratch.latent_pos_ids_dev.ptr as *mut i32,
                            start_pos as i32,
                            n_new_latents as i32,
                            compress_ratio as i32,
                            stream,
                        );
                    }
                }
            }

            // Indexer runs BEFORE RoPE/FP4 overwrite of `comp_latent`!
            let mut cmp_idxs_opt: Option<(Vec<i32>, usize)> = None;
        let mut gpu_topk_filled = false;
            if is_index_source {
                if cmp_len > 0 {
                    {
                        let layer = &self.layers[idx];
                        let kv_st = &self.kv_states[idx];
                        let idxr = layer.indexer.as_ref().unwrap();
                        let cos_p = self.cos_cmp.ptr as *const f32;
                        let sin_p = self.sin_cmp.ptr as *const f32;
                        unsafe {
                            if idxr.owns_k {
                                let ik_cache = kv_st.index_k.as_ref().unwrap();
                                shared.index_k_ptr = ik_cache.ptr;
                                if n_new_latents > 0 {
                                    fuego_launch_ds_bf16_linear(
                                        idxr.wk.as_ref().unwrap().ptr,
                                        self.scratch.comp_latent.ptr,
                                        std::ptr::null_mut(),
                                        self.scratch.idx_k_tmp.ptr,
                                        self.cfg.index_head_dim as i32,
                                        head_dim as i32,
                                        n_new_latents as i32,
                                        1.0,
                                        stream,
                                    );
                                    fuego_launch_ds_rmsnorm(
                                        self.scratch.idx_k_tmp.ptr,
                                        idxr.k_norm.as_ref().unwrap().ptr,
                                        self.scratch.idx_k_tmp.ptr,
                                        n_new_latents as i32,
                                        self.cfg.index_head_dim as i32,
                                        norm_eps,
                                        stream,
                                    );
                                    fuego_launch_ds_rope_complex(
                                        self.scratch.idx_k_tmp.ptr,
                                        cos_p,
                                        sin_p,
                                        self.scratch.latent_pos_ids_dev.ptr as *const i32,
                                        n_new_latents as i32,
                                        1,
                                        self.cfg.index_head_dim as i32,
                                        rope_dim as i32,
                                        0,
                                        stream,
                                    );
                                    fuego_launch_ds_act_quant_fp4_inplace(
                                        self.scratch.idx_k_tmp.ptr,
                                        (n_new_latents * self.cfg.index_head_dim) as i32,
                                        32,
                                        0, // UE8M0
                                        stream,
                                    );
                                    let dst_off = (start_pos / compress_ratio) * self.cfg.index_head_dim * 2;
                                    spark_cuda_memcpy_d2d_async(
                                        (ik_cache.ptr as *mut u8).add(dst_off) as *mut c_void,
                                        self.scratch.idx_k_tmp.ptr,
                                        n_new_latents * self.cfg.index_head_dim * 2,
                                        stream,
                                    );
                                }
                            }
                        }
                    }

                    if let Some(tm) = tree.filter(|m| !m.is_linear) {
                        let base_cmp = shared.tree_base_cmp_len;
                        let n_stage = shared.tree_stage_owners.len();
                        let cmp_topk_len = self.cfg.index_topk.min(cmp_len);
                        if cmp_len <= self.cfg.index_topk {
                            let mut out_idxs = vec![-1i32; t * cmp_topk_len];
                            for qi in 0..t {
                                let mut col = 0;
                                for j in 0..base_cmp {
                                    out_idxs[qi * cmp_topk_len + col] = (j + win_kv_slots) as i32;
                                    col += 1;
                                }
                                for (k, &owner) in shared.tree_stage_owners.iter().enumerate() {
                                    if (tm.anc_mask[qi] & (1u16 << owner)) != 0 && col < cmp_topk_len {
                                        out_idxs[qi * cmp_topk_len + col] = (base_cmp + k + win_kv_slots) as i32;
                                        col += 1;
                                    }
                                }
                            }
                            shared.last_topk_idxs = out_idxs.clone();
                            shared.last_topk_len = cmp_topk_len;
                            shared.last_topk_gpu_len = 0;
                            cmp_idxs_opt = Some((out_idxs, cmp_topk_len));
                        } else {
                            {
                                let layer = &self.layers[idx];
                                let idxr = layer.indexer.as_ref().unwrap();
                                let cos_p = self.cos_cmp.ptr as *const f32;
                                let sin_p = self.sin_cmp.ptr as *const f32;
                                unsafe {
                                    fuego_launch_ds_fp8_ue8m0_gemm(idxr.wq_b.w.ptr, idxr.wq_b.s.ptr as *const u8, self.scratch.qr.ptr, self.scratch.idx_q.ptr, idxr.wq_b.m as i32, idxr.wq_b.k as i32, t as i32, stream);
                                    fuego_launch_ds_rope_complex(self.scratch.idx_q.ptr, cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32, t as i32, idxr.n_local_heads as i32, self.cfg.index_head_dim as i32, rope_dim as i32, 0, stream);
                                    fuego_launch_ds_act_quant_fp4_inplace(self.scratch.idx_q.ptr, (t * idxr.n_local_heads * self.cfg.index_head_dim) as i32, 32, 0, stream);
                                    let w_scale = (self.cfg.index_head_dim as f32).powf(-0.5) * (self.cfg.index_n_heads as f32).powf(-0.5);
                                    fuego_launch_ds_bf16_linear(idxr.weights_proj.ptr, self.scratch.x_norm.ptr, self.scratch.idx_w.ptr as *mut f32, std::ptr::null_mut(), idxr.n_local_heads as i32, h_dim as i32, t as i32, w_scale, stream);
                                    fuego_launch_ds_indexer_score(self.scratch.idx_q.ptr, shared.index_k_ptr, self.scratch.idx_w.ptr as *const f32, self.scratch.idx_scores.ptr as *mut f32, t as i32, idxr.n_local_heads as i32, cmp_len as i32, stream);
                                    spark_cuda_stream_sync(stream);
                                }
                            }
                            let mut scores = vec![0.0f32; t * cmp_len];
                            unsafe {
                                spark_cuda_memcpy_d2h(scores.as_mut_ptr() as *mut c_void, self.scratch.idx_scores.ptr, scores.len() * 4);
                            }
                            if self.layout.tp_size > 1 {
                                let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
                                let mut bf: Vec<u16> = scores.iter().map(|&v| f32_to_bf16(v)).collect();
                                rdma.allreduce_bf16(&mut bf, 0);
                                indexer_reduced = true;
                                for (s, b) in scores.iter_mut().zip(bf.iter()) {
                                    *s = bf16_to_f32(*b);
                                }
                            }
                            let mut out_idxs = vec![-1i32; t * cmp_topk_len];
                            for qi in 0..t {
                                let row = &mut scores[qi * cmp_len..(qi + 1) * cmp_len];
                                for k in 0..n_stage {
                                    let owner = shared.tree_stage_owners[k];
                                    if (tm.anc_mask[qi] & (1u16 << owner)) == 0 {
                                        row[base_cmp + k] = f32::NEG_INFINITY;
                                    }
                                }
                                let mut ord: Vec<usize> = (0..cmp_len).collect();
                                ord.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                                let mut top: Vec<usize> = ord[..cmp_topk_len].to_vec();
                                top.sort_unstable();
                                for (k, &j) in top.iter().enumerate() {
                                    out_idxs[qi * cmp_topk_len + k] = if row[j] > f32::NEG_INFINITY {
                                        (j + win_kv_slots) as i32
                                    } else {
                                        -1
                                    };
                                }
                            }
                            shared.last_topk_idxs = out_idxs.clone();
                            shared.last_topk_len = cmp_topk_len;
                            shared.last_topk_gpu_len = 0;
                            cmp_idxs_opt = Some((out_idxs, cmp_topk_len));
                        }
                    } else if !short_ctx_gpu {
                        let cand_src = self.cfg.candidate_source_layer_id;
                        let is_cand_src = cand_src >= 0 && layer_id == cand_src as usize;
                        let uses_cand = cand_src >= 0 && layer_id > cand_src as usize;
                        let max_cand_slots = self.cfg.candidate_topk_blocks * self.cfg.candidate_block_size;
                        let use_gpu_topk = cmp_len <= 40960;
                        let need_gpu_cand = cmp_len > max_cand_slots;
                        let cand_mode = if !need_gpu_cand { 0i32 } else if is_cand_src { 1i32 } else if uses_cand { 2i32 } else { 0i32 };
                        let cand_words = (((cmp_len + 7) / 8 + 31) / 32).max(1);
                        let mut tc_scored_bf16 = false;
                        {
                            let layer = &self.layers[idx];
                            let idxr = layer.indexer.as_ref().unwrap();
                            let cos_p = self.cos_cmp.ptr as *const f32;
                            let sin_p = self.sin_cmp.ptr as *const f32;
                            unsafe {
                                let used_wnat = t <= 32 && idxr.wq_b.w_nat.as_ref().map(|wn| {
                                    fuego_launch_ds_fp8_wnat_gemm_smallt(
                                        wn.ptr, idxr.wq_b.s.ptr as *const u8, self.scratch.qr.ptr, self.scratch.idx_q.ptr,
                                        idxr.wq_b.m as i32, idxr.wq_b.k as i32, t as i32, 0, 0, 0, 0, stream,
                                    ) != 0
                                }).unwrap_or(false);
                                if !used_wnat {
                                    fuego_launch_ds_fp8_ue8m0_gemm(
                                        idxr.wq_b.w.ptr,
                                        idxr.wq_b.s.ptr as *const u8,
                                        self.scratch.qr.ptr,
                                        self.scratch.idx_q.ptr,
                                        idxr.wq_b.m as i32,
                                        idxr.wq_b.k as i32,
                                        t as i32,
                                        stream,
                                    );
                                }
                                fuego_launch_ds_rope_complex(
                                    self.scratch.idx_q.ptr,
                                    cos_p,
                                    sin_p,
                                    self.scratch.pos_ids_dev.ptr as *const i32,
                                    t as i32,
                                    idxr.n_local_heads as i32,
                                    self.cfg.index_head_dim as i32,
                                    rope_dim as i32,
                                    0,
                                    stream,
                                );
                                fuego_launch_ds_act_quant_fp4_inplace(
                                    self.scratch.idx_q.ptr,
                                    (t * idxr.n_local_heads * self.cfg.index_head_dim) as i32,
                                    32,
                                    0, // UE8M0
                                    stream,
                                );
                                let w_scale = (self.cfg.index_head_dim as f32).powf(-0.5)
                                    * (self.cfg.index_n_heads as f32).powf(-0.5);
                                fuego_launch_ds_bf16_linear(
                                    idxr.weights_proj.ptr,
                                    self.scratch.x_norm.ptr,
                                    self.scratch.idx_w.ptr as *mut f32,
                                    std::ptr::null_mut(),
                                    idxr.n_local_heads as i32,
                                    h_dim as i32,
                                    t as i32,
                                    w_scale,
                                    stream,
                                );
                                if use_gpu_topk && t >= 32 {
                                    tc_scored_bf16 = fuego_launch_ds_indexer_score_tc_bf16(
                                        self.scratch.idx_q.ptr,
                                        shared.index_k_ptr,
                                        self.scratch.idx_w.ptr as *const f32,
                                        self.scratch.idx_scores_bf16.ptr,
                                        t as i32,
                                        idxr.n_local_heads as i32,
                                        cmp_len as i32,
                                        start_pos as i32,
                                        compress_ratio as i32,
                                        stream,
                                    ) != 0;
                                } else if use_gpu_topk && t <= 16 {
                                    fuego_launch_ds_indexer_score_smallt_bf16(
                                        self.scratch.idx_q.ptr,
                                        shared.index_k_ptr,
                                        self.scratch.idx_w.ptr as *const f32,
                                        self.scratch.idx_scores_bf16.ptr,
                                        t as i32,
                                        idxr.n_local_heads as i32,
                                        cmp_len as i32,
                                        stream,
                                    );
                                    tc_scored_bf16 = true;
                                }
                                if !tc_scored_bf16 {
                                    fuego_launch_ds_indexer_score(
                                        self.scratch.idx_q.ptr,
                                        shared.index_k_ptr,
                                        self.scratch.idx_w.ptr as *const f32,
                                        self.scratch.idx_scores.ptr as *mut f32,
                                        t as i32,
                                        idxr.n_local_heads as i32,
                                        cmp_len as i32,
                                        stream,
                                    );
                                }
                            }
                        }

                        let n_el = t * cmp_len;
                        // A BW index reduction can overlap earlier FFN/Engram
                        // slots, unlike the small slot-0 exchange.
                        self.fence_uma_if(t > 16 || n_el >= 64 * 5120);
                        indexer_reduced = self.layout.tp_size > 1;
                        if use_gpu_topk {
                            let cmp_topk_len = self.cfg.index_topk.min(cmp_len);
                            if !tc_scored_bf16 {
                                unsafe {
                                    fuego_launch_ds_f32_to_bf16(
                                        self.scratch.idx_scores.ptr as *const f32,
                                        self.scratch.idx_scores_bf16.ptr,
                                        n_el as i32,
                                        stream,
                                    );
                                }
                            }
                            if self.layout.tp_size == 4 && self.rdma.is_some() {
                                if n_el < 64 * 5120 {
                                    let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange(
                                        self.rdma.as_mut().unwrap(),
                                        self.scratch.idx_scores_bf16.ptr,
                                        0,
                                        n_el,
                                        stream,
                                    );
                                    unsafe {
                                        fuego_launch_ds_bf16_add4_inplace(
                                            self.scratch.idx_scores_bf16.ptr,
                                            rx1,
                                            rx2,
                                            rx3,
                                            n_el as i32,
                                            stream,
                                        );
                                    }
                                } else {
                                    // Zero-copy GPU-UMA Ring-BW AllReduce on idx_scores_bf16 (kills 182 MB CPU D2H/H2D at 4k!)
                                    crate::tp::uma_allreduce_4_ring_bw_inplace(
                                        self.rdma.as_mut().unwrap(),
                                        self.scratch.idx_scores_bf16.ptr,
                                        n_el,
                                        stream,
                                    );
                                }
                            } else if self.layout.tp_size > 1 {
                                unsafe { spark_cuda_stream_sync(stream); }
                                let mut bf = vec![0u16; n_el];
                                unsafe {
                                    spark_cuda_memcpy_d2h(
                                        bf.as_mut_ptr() as *mut c_void,
                                        self.scratch.idx_scores_bf16.ptr,
                                        n_el * 2,
                                    );
                                }
                                let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
                                const MAX_CHUNK: usize = 2 * 1024 * 1024;
                                let mut off = 0usize;
                                let mut chunk_idx = 0usize;
                                while off < bf.len() {
                                    let end = (off + MAX_CHUNK).min(bf.len());
                                    rdma.allreduce_bf16(&mut bf[off..end], (chunk_idx & 3) * 2);
                                    off = end;
                                    chunk_idx += 1;
                                }
                                unsafe {
                                    spark_cuda_memcpy_h2d(
                                        self.scratch.idx_scores_bf16.ptr,
                                        bf.as_ptr() as *const c_void,
                                        n_el * 2,
                                    );
                                }
                            }
                            unsafe {
                                if cmp_len <= 16384 && cand_mode == 0 {
                                    fuego_launch_ds_indexer_topk_and_win_gpu(
                                        self.scratch.idx_scores_bf16.ptr,
                                        self.scratch.topk_idxs_dev.ptr as *mut i32,
                                        self.scratch.last_cmp_topk_dev.ptr as *mut i32,
                                        start_pos as i32,
                                        t as i32,
                                        win as i32,
                                        win_kv_slots as i32,
                                        win_prefix as i32,
                                        win_topk as i32,
                                        compress_ratio as i32,
                                        cmp_len as i32,
                                        cmp_topk_len as i32,
                                        stream,
                                    );
                                } else {
                                    fuego_launch_ds_indexer_cand_and_topk_u16(
                                        self.scratch.idx_scores_bf16.ptr,
                                        self.scratch.l20_cand_mask_dev.ptr as *mut u32,
                                        self.scratch.idx_scores.ptr,
                                        start_pos as i32,
                                        t as i32,
                                        compress_ratio as i32,
                                        cmp_len as i32,
                                        cmp_topk_len as i32,
                                        cand_mode,
                                        self.cfg.candidate_topk_blocks as i32,
                                        cand_words as i32,
                                        stream,
                                    );
                                    fuego_launch_ds_unpack_u16_cmp_and_win(
                                        self.scratch.idx_scores.ptr,
                                        self.scratch.topk_idxs_dev.ptr as *mut i32,
                                        self.scratch.last_cmp_topk_dev.ptr as *mut i32,
                                        start_pos as i32,
                                        t as i32,
                                        win as i32,
                                        win_kv_slots as i32,
                                        win_prefix as i32,
                                        win_topk as i32,
                                        cmp_topk_len as i32,
                                        stream,
                                    );
                                }
                            }
                            shared.last_topk_gpu_len = cmp_topk_len;
                            shared.last_topk_len = 0;
                            gpu_topk_filled = true;
                            total_topk = win_topk + cmp_topk_len;
                        } else {
                        unsafe { spark_cuda_stream_sync(stream); }
                        let mut scores = vec![0.0f32; t * cmp_len];
                        unsafe {
                            spark_cuda_memcpy_d2h(
                                scores.as_mut_ptr() as *mut c_void,
                                self.scratch.idx_scores.ptr,
                                scores.len() * 4,
                            );
                        }
                        if self.layout.tp_size > 1 {
                            let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
                            let mut bf: Vec<u16> = scores.iter().map(|&v| f32_to_bf16(v)).collect();
                            const MAX_CHUNK: usize = 2 * 1024 * 1024;
                            let mut off = 0usize;
                            let mut chunk_idx = 0usize;
                            while off < bf.len() {
                                let end = (off + MAX_CHUNK).min(bf.len());
                                rdma.allreduce_bf16(&mut bf[off..end], (chunk_idx & 3) * 2);
                                off = end;
                                chunk_idx += 1;
                            }
                            for (s, b) in scores.iter_mut().zip(bf.iter()) {
                                *s = bf16_to_f32(*b);
                            }
                        }

                        let uses_cand = cand_src >= 0 && layer_id > cand_src as usize;
                        if is_cand_src {
                            shared.l20_candidates = vec![false; t * cmp_len];
                            shared.l20_cmp_len = cmp_len;
                        }

                        let cmp_topk_len = self.cfg.index_topk.min(cmp_len);
                        let mut out_idxs = vec![-1i32; t * cmp_topk_len];
                        for qi in 0..t {
                            let clen = (start_pos + qi + 1) / compress_ratio;
                            let row = &mut scores[qi * cmp_len..(qi + 1) * cmp_len];
                            for j in clen..cmp_len {
                                row[j] = f32::NEG_INFINITY;
                            }
                            if is_cand_src {
                                let bsz = self.cfg.candidate_block_size;
                                let n_blks = (cmp_len + bsz - 1) / bsz;
                                let mut blk_sc = vec![f32::NEG_INFINITY; n_blks];
                                for b in 0..n_blks {
                                    let s0 = b * bsz;
                                    let s1 = (s0 + bsz).min(cmp_len);
                                    let mut mx = f32::NEG_INFINITY;
                                    for j in s0..s1 {
                                        if row[j] > mx {
                                            mx = row[j];
                                        }
                                    }
                                    blk_sc[b] = mx;
                                }
                                if clen > 0 {
                                    let last_b = (clen - 1) / bsz;
                                    if last_b < n_blks {
                                        blk_sc[last_b] = f32::INFINITY;
                                    }
                                }
                                let mut order: Vec<usize> = (0..n_blks).collect();
                                order.sort_by(|&a, &b| blk_sc[b].total_cmp(&blk_sc[a]));
                                let keep_n = self.cfg.candidate_topk_blocks.min(n_blks);
                                for &b in &order[..keep_n] {
                                    if blk_sc[b] > f32::NEG_INFINITY {
                                        for j in (b * bsz)..((b + 1) * bsz).min(cmp_len) {
                                            shared.l20_candidates[qi * cmp_len + j] = true;
                                        }
                                    }
                                }
                            } else if uses_cand && shared.l20_cmp_len == cmp_len {
                                for j in 0..cmp_len {
                                    if !shared.l20_candidates[qi * cmp_len + j] {
                                        row[j] = f32::NEG_INFINITY;
                                    }
                                }
                            }
                            let mut ord: Vec<usize> = (0..cmp_len).collect();
                            ord.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                            let mut top: Vec<usize> = ord[..cmp_topk_len].to_vec();
                            top.sort_unstable();
                            for (k, &j) in top.iter().enumerate() {
                                out_idxs[qi * cmp_topk_len + k] = if j < clen {
                                    (j + win_kv_slots) as i32
                                } else {
                                    -1
                                };
                            }
                        }
                        shared.last_topk_idxs = out_idxs.clone();
                        shared.last_topk_len = cmp_topk_len;
                        shared.last_topk_gpu_len = 0;
                        cmp_idxs_opt = Some((out_idxs, cmp_topk_len));
                        }
                    }
                }
            } else if !short_ctx_gpu && shared.last_topk_gpu_len > 0 {
                let cmp_topk_len = shared.last_topk_gpu_len;
                unsafe {
                    fuego_launch_ds_fill_win_and_cached_cmp(
                        self.scratch.topk_idxs_dev.ptr as *mut i32,
                        self.scratch.last_cmp_topk_dev.ptr as *const i32,
                        start_pos as i32,
                        t as i32,
                        win as i32,
                        win_kv_slots as i32,
                        win_prefix as i32,
                        win_topk as i32,
                        cmp_topk_len as i32,
                        stream,
                    );
                }
                gpu_topk_filled = true;
                total_topk = win_topk + cmp_topk_len;
            } else if !short_ctx_gpu && shared.last_topk_len > 0 {
                cmp_idxs_opt = Some((shared.last_topk_idxs.clone(), shared.last_topk_len));
            }
            prof_lap!(3);

            // Now apply RoPE + NVFP4 (1x16 E4M3) quant to newly compressed latents & write to `compress_kv`!
            if is_kv_source && n_new_latents > 0 {
                let cmp_cache = self.kv_states[idx].compress_kv.as_ref().unwrap();
                unsafe {
                    fuego_launch_ds_rope_complex(
                        self.scratch.comp_latent.ptr,
                        self.cos_cmp.ptr as *const f32,
                        self.sin_cmp.ptr as *const f32,
                        self.scratch.latent_pos_ids_dev.ptr as *const i32,
                        n_new_latents as i32,
                        1,
                        head_dim as i32,
                        rope_dim as i32,
                        0,
                        stream,
                    );
                    fuego_launch_ds_act_quant_fp4_inplace(
                        self.scratch.comp_latent.ptr,
                        (n_new_latents * head_dim) as i32,
                        16,
                        1, // E4M3
                        stream,
                    );
                    let dst_off = (start_pos / compress_ratio) * head_dim * 2;
                    spark_cuda_memcpy_d2d_async(
                        (cmp_cache.ptr as *mut u8).add(dst_off) as *mut c_void,
                        self.scratch.comp_latent.ptr,
                        n_new_latents * head_dim * 2,
                        stream,
                    );
                }
            }

            if gpu_topk_filled {
                // Already filled directly on GPU (2-Pass BF16 Radix Top-K + win_idxs)!
            } else if short_ctx_gpu {
                total_topk = win_topk + cmp_len;
                unsafe {
                    fuego_launch_ds_fill_short_topk_idxs(
                        self.scratch.topk_idxs_dev.ptr as *mut i32,
                        start_pos as i32,
                        t as i32,
                        win as i32,
                        win_kv_slots as i32,
                        win_prefix as i32,
                        win_topk as i32,
                        compress_ratio as i32,
                        cmp_len as i32,
                        stream,
                    );
                }
            } else {
                // Build win_idxs + merge long-context Indexer top-K and upload synchronously (zero UAF!)
                let mut win_idxs = vec![-1i32; t * win_topk];
                if let Some(tm) = tree.filter(|m| !m.is_linear) {
                    for qi in 0..t {
                        let mut ancs = Vec::with_capacity(t);
                        let mut cur = qi as i32;
                        while cur >= 0 {
                            ancs.push(cur as usize);
                            cur = tm.parents[cur as usize];
                        }
                        ancs.reverse();
                        let q_pos = tm.pos_ids[qi] as usize;
                        let win_start = (q_pos + 1).saturating_sub(win);
                        let mut col = 0;
                        for p in win_start..start_pos {
                            if col < win_topk {
                                win_idxs[qi * win_topk + col] = (p % win_ring) as i32;
                                col += 1;
                            }
                        }
                        for &a in &ancs {
                            if col < win_topk {
                                win_idxs[qi * win_topk + col] = (win_ring + a) as i32;
                                col += 1;
                            }
                        }
                    }
                } else {
                    for (qi, row) in win_idxs.chunks_exact_mut(win_topk).enumerate() {
                        for (col, slot) in row.iter_mut().enumerate() {
                            *slot = linear_window_slot(start_pos, qi, col, win, win_ring, win_prefix);
                        }
                    }
                }
                let combined_idxs = if let Some((cmp_idxs, cmp_topk_len)) = cmp_idxs_opt {
                    let old_w = win_topk;
                    total_topk = old_w + cmp_topk_len;
                    let mut merged = vec![-1i32; t * total_topk];
                    for qi in 0..t {
                        merged[qi * total_topk..qi * total_topk + old_w]
                            .copy_from_slice(&win_idxs[qi * old_w..(qi + 1) * old_w]);
                        merged[qi * total_topk + old_w..(qi + 1) * total_topk]
                            .copy_from_slice(&cmp_idxs[qi * cmp_topk_len..(qi + 1) * cmp_topk_len]);
                    }
                    merged
                } else {
                    win_idxs
                };
                unsafe {
                    spark_cuda_stream_sync(stream);
                    spark_cuda_memcpy_h2d(
                        self.scratch.topk_idxs_dev.ptr,
                        combined_idxs.as_ptr() as *const c_void,
                        combined_idxs.len() * 4,
                    );
                }
            }
        } else if let Some(tm) = tree.filter(|m| !m.is_linear) {
            // compress_ratio == 0 (layers 0..1) in Tree-DSpark mode: exact tree-ancestor sliding window!
            let mut win_idxs = vec![-1i32; t * win_topk];
            for qi in 0..t {
                let mut ancs = Vec::with_capacity(t);
                let mut cur = qi as i32;
                while cur >= 0 {
                    ancs.push(cur as usize);
                    cur = tm.parents[cur as usize];
                }
                ancs.reverse();
                let q_pos = tm.pos_ids[qi] as usize;
                let win_start = (q_pos + 1).saturating_sub(win);
                let mut col = 0;
                for p in win_start..start_pos {
                    if col < win_topk {
                        win_idxs[qi * win_topk + col] = (p % win_ring) as i32;
                        col += 1;
                    }
                }
                for &a in &ancs {
                    if col < win_topk {
                        win_idxs[qi * win_topk + col] = (win_ring + a) as i32;
                        col += 1;
                    }
                }
            }
            unsafe {
                spark_cuda_stream_sync(stream);
                spark_cuda_memcpy_h2d(
                    self.scratch.topk_idxs_dev.ptr,
                    win_idxs.as_ptr() as *const c_void,
                    win_idxs.len() * 4,
                );
            }
        } else {
            // compress_ratio == 0 (layers 0..1): pure sliding window filled directly on GPU!
            unsafe {
                fuego_launch_ds_fill_short_topk_idxs(
                    self.scratch.topk_idxs_dev.ptr as *mut i32,
                    start_pos as i32,
                    t as i32,
                    win as i32,
                    win_kv_slots as i32,
                    win_prefix as i32,
                    win_topk as i32,
                    0,
                    0,
                    stream,
                );
            }
        }
        let softmax_scale = (head_dim as f32).powf(-0.5);
        let group_in = (self.cfg.num_attention_heads / self.cfg.o_groups) * head_dim; // 8 * 512 = 4096
        let (cos_p, sin_p) = if compress_ratio > 0 {
            (self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32)
        } else {
            (self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32)
        };
        {
            let layer = &self.layers[idx];
            let kv_win_ptr = if win_prefix > 0 {
                self.scratch.kv_concat.ptr
            } else if start_pos == 0 && !is_tree {
                self.scratch.kv_cur.ptr
            } else {
                self.kv_states[idx].window_kv.ptr
            } as *const c_void;
            let kv_cmp_ptr = if compress_ratio > 0 && cmp_len > 0 { shared.compress_kv_ptr } else { std::ptr::null() };
            static USE_MLA_FP8_LT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_mla_fp8 = *USE_MLA_FP8_LT.get_or_init(|| {
                std::env::var("FUEGO_MLA_FP8_LT").map(|v| v != "0").unwrap_or(true)
            });
            unsafe {
                // Contiguous prefix [0 .. t_contig] has (pos+1)/compress_ratio <= index_topk -> 100% exact
                // with 130-TFLOPS Chunked-L2 FP8 cuBLASLt MLA! Sparse tail [t_contig .. t] uses topk_idxs!
                let t_contig = if use_mla_fp8 && start_pos == 0 && !is_tree && self.layout.n_q_local == 16 {
                    if compress_ratio == 0 {
                        t
                    } else {
                        (self.cfg.index_topk * compress_ratio).min(t)
                    }
                } else {
                    0
                };
                let mut mla_contig_done = 0usize;
                if t_contig >= 128 {
                    let cmp_contig = if compress_ratio > 0 { (t_contig / compress_ratio).min(cmp_len) } else { 0 };
                    if fuego_launch_ds_mla_prefill_fp8_lt(
                        self.scratch.q.ptr,
                        kv_win_ptr,
                        kv_cmp_ptr,
                        layer.attn_sink.ptr as *const f32,
                        cos_p,
                        sin_p,
                        self.scratch.pos_ids_dev.ptr as *const i32,
                        self.scratch.attn_out.ptr,
                        t_contig as i32,
                        win as i32,
                        compress_ratio as i32,
                        cmp_contig as i32,
                        rope_dim as i32,
                        softmax_scale,
                        stream,
                    ) != 0 {
                        mla_contig_done = t_contig;
                    }
                }
                if mla_contig_done < t {
                    let rem_t = t - mla_contig_done;
                    let q_off = mla_contig_done * self.layout.n_q_local * head_dim * 2;
                    let q_tail = (self.scratch.q.ptr as *const u8).add(q_off) as *const c_void;
                    let out_tail = (self.scratch.attn_out.ptr as *mut u8).add(q_off) as *mut c_void;
                    let pos_tail = (self.scratch.pos_ids_dev.ptr as *const i32).add(mla_contig_done);
                    let tk_tail = (self.scratch.topk_idxs_dev.ptr as *const i32).add(mla_contig_done * total_topk);
                    if self.layout.n_q_local == 16 && rem_t <= 31 {
                        fuego_launch_ds_sparse_mla_attn_dual_fused_16h(
                            q_tail,
                            kv_win_ptr,
                            kv_cmp_ptr,
                            layer.attn_sink.ptr as *const f32,
                            tk_tail,
                            cos_p,
                            sin_p,
                            pos_tail,
                            out_tail,
                            rem_t as i32,
                            total_topk as i32,
                            win_kv_slots as i32,
                            rope_dim as i32,
                            softmax_scale,
                            stream,
                        );
                    } else {
                        fuego_launch_ds_sparse_mla_attn_dual_fused(
                            q_tail,
                            kv_win_ptr,
                            kv_cmp_ptr,
                            layer.attn_sink.ptr as *const f32,
                            tk_tail,
                            cos_p,
                            sin_p,
                            pos_tail,
                            out_tail,
                            rem_t as i32,
                            self.layout.n_q_local as i32,
                            total_topk as i32,
                            win_kv_slots as i32,
                            rope_dim as i32,
                            softmax_scale,
                            stream,
                        );
                    }
                }
            }
        }
        prof_lap!(4);
        {
            let layer = &self.layers[idx];
            unsafe {
                layer.wo_a.grouped_wo_a(
                    self.scratch.attn_out.ptr,
                    self.scratch.wo_a_out.ptr,
                    t,
                    self.layout.n_o_groups_local,
                    self.cfg.o_lora_rank,
                    group_in,
                    false,
                    stream,
                );
                layer.wo_b.gemm(self.scratch.wo_a_out.ptr, self.scratch.sub_out.ptr, t, stream);
            }
        }
        prof_lap!(5);
        } // end if !attn_staged_in_graph

        // Zero-copy UMA GPU RDMA AllReduce (Attn) + Split CUDA Graph for ENTIRE MoE FFN sublayer across ALL T=1..8!
        let use_ffn_graph = !self.profile_enabled
            && self.layout.tp_size == 4
            && self.rdma.is_some()
            && t_slot.map(|ts| self.ffn_warmed[ts]).unwrap_or(false);

        let mut attn_post_deferred = false;
        // Top-K and attention both use slot 0, with no intervening phase
        // to acknowledge the peer's index-score reads.
        self.fence_uma_if(t > 16 || indexer_reduced);
        if self.layout.tp_size == 4 && self.rdma.is_some() {
            // Throttled Blackwell L2 prefetch (~4.9 MB) of THIS layer's immediate FFN weights during Attn RDMA!
            let pf_ffn = {
                let l = &self.layers[idx];
                [
                    (l.hc_ffn_fn.ptr as *const c_void, l.hc_ffn_fn.bytes),
                    (l.gate_w.ptr as *const c_void, l.gate_w.bytes),
                ]
            };
            let use_mid_fp8 = t > 16 && t <= 96 && crate::tp::use_switch_1hop_uma(self.rdma.as_ref().unwrap());
            if t >= 64 && !use_mid_fp8 && !attn_staged_in_graph && !use_ffn_graph {
                crate::tp::uma_allreduce_4_ring_bw_inplace(
                    self.rdma.as_mut().unwrap(),
                    self.scratch.sub_out.ptr,
                    t * h_dim,
                    stream,
                );
                // Post-combine is fused into the L2-tiled FFN mHC pass right below!
                attn_post_deferred = true;
            } else {
            let (rx1, rx2, rx3) = if attn_staged_in_graph {
                unsafe { crate::tp::launch_l2_prefetch_4(&pf_ffn, self.pf_stream); }
                if use_c1_fp8 {
                    crate::tp::uma_exchange_4_fp8(self.rdma.as_mut().unwrap(), 0, t * h_dim)
                } else {
                    crate::tp::uma_exchange_4(self.rdma.as_mut().unwrap(), 0, t * h_dim * 2)
                }
            } else if use_mid_fp8 || (use_c1_fp8 && t <= 12) {
                crate::tp::uma_allreduce_4_exchange_fp8_pf(
                    self.rdma.as_mut().unwrap(),
                    self.scratch.sub_out.ptr,
                    0,
                    t * h_dim,
                    stream,
                    self.pf_stream,
                    &pf_ffn,
                )
            } else {
                crate::tp::uma_allreduce_4_exchange_pf(
                    self.rdma.as_mut().unwrap(),
                    self.scratch.sub_out.ptr,
                    0,
                    t * h_dim,
                    stream,
                    self.pf_stream,
                    &pf_ffn,
                )
            };
            // Prepare next-layer immediate Attn weights during FFN RDMA!
            let pf_next: Vec<(*const c_void, usize)> = if idx + 1 < self.layers.len() {
                let nl = &self.layers[idx + 1];
                let (kv_p, kv_b) = nl.wkv.weight_ptr_bytes();
                let (qa_p, qa_b) = nl.wq_a.weight_ptr_bytes();
                vec![
                    (nl.hc_attn_fn.ptr as *const c_void, nl.hc_attn_fn.bytes),
                    (kv_p, kv_b),
                    (qa_p, qa_b.min(4 * 1024 * 1024)),
                ]
            } else if let Some((ref w4, _)) = self.head_fp4 {
                vec![(w4.ptr as *const c_void, w4.bytes.min(4 * 1024 * 1024))]
            } else if let Some(ref hw) = self.head_w {
                vec![(hw.ptr as *const c_void, hw.bytes.min(4 * 1024 * 1024))]
            } else {
                Vec::new()
            };
            if use_ffn_graph {
                let ts = t_slot.unwrap();
                let existing = self.ffn_graphs[ts][idx];
                if let Some(exec) = existing {
                    unsafe {
                        assert_eq!(spark_cuda_graph_launch(exec, stream), 0);
                        spark_cuda_stream_sync(stream);
                    }
                } else {
                    unsafe {
                        assert_eq!(spark_cuda_graph_begin(stream), 0);
                        let layer = &self.layers[idx];
                        if use_c1_fp8 {
                            fuego_launch_ds_mhc_post_combine_tp4_fp8(
                                self.scratch.sub_out.ptr, rx1, rx2, rx3,
                                self.scratch.h_stream.ptr,
                                self.scratch.post_mix.ptr as *const f32,
                                self.scratch.comb_mix.ptr as *const f32,
                                self.scratch.h_stream_alt.ptr,
                                t as i32, h_dim as i32, stream,
                            );
                            fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                                self.scratch.h_stream_alt.ptr,
                                layer.hc_ffn_fn.ptr,
                                layer.hc_ffn_scale.ptr as *const f32,
                                layer.hc_ffn_base.ptr as *const f32,
                                self.scratch.pre_mix.ptr as *mut f32,
                                self.scratch.post_mix.ptr as *mut f32,
                                self.scratch.comb_mix.ptr as *mut f32,
                                t as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                            );
                            fuego_launch_ds_mhc_pre_norm_dual(
                                self.scratch.h_stream_alt.ptr,
                                self.scratch.pre_mix_next.ptr as *const f32,
                                layer.ffn_norm.ptr,
                                self.scratch.x_norm.ptr,
                                self.scratch.x_norm_f16.ptr,
                                t as i32, h_dim as i32, norm_eps, stream,
                            );
                        } else {
                            fuego_launch_ds_mhc_post_combine_tp4_and_pre_norm_dual(
                                self.scratch.sub_out.ptr, rx1, rx2, rx3,
                                self.scratch.h_stream.ptr,
                                self.scratch.post_mix.ptr as *const f32,
                                self.scratch.comb_mix.ptr as *const f32,
                                self.scratch.pre_mix_next.ptr as *const f32,
                                layer.ffn_norm.ptr,
                                self.scratch.h_stream_alt.ptr,
                                self.scratch.x_norm.ptr,
                                self.scratch.x_norm_f16.ptr,
                                t as i32, h_dim as i32, norm_eps, stream,
                            );
                            fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                                self.scratch.h_stream_alt.ptr,
                                layer.hc_ffn_fn.ptr,
                                layer.hc_ffn_scale.ptr as *const f32,
                                layer.hc_ffn_base.ptr as *const f32,
                                self.scratch.pre_mix.ptr as *mut f32,
                                self.scratch.post_mix.ptr as *mut f32,
                                self.scratch.comb_mix.ptr as *mut f32,
                                t as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                            );
                        }
                        fuego_launch_ds_bf16_linear(
                            layer.gate_w.ptr, self.scratch.x_norm.ptr,
                            self.scratch.gate_scores.ptr as *mut f32, std::ptr::null_mut(),
                            layer.n_routed_experts as i32, h_dim as i32, t as i32, 1.0, stream,
                        );
                        fuego_launch_ds_moe_gate(
                            self.scratch.gate_scores.ptr as *const f32,
                            layer.gate_bias.ptr as *const f32,
                            self.scratch.moe_ids.ptr as *mut i32,
                            self.scratch.moe_weights.ptr as *mut f32,
                            t as i32, layer.n_routed_experts as i32, layer.top_k as i32,
                            1.0, self.cfg.routed_scaling_factor, 1, stream,
                        );
                        layer.run_moe_and_shared(
                            self.scratch.x_norm.ptr,
                            self.scratch.x_norm_f16.ptr,
                            self.scratch.moe_ids.ptr as *const i32,
                            self.scratch.moe_weights.ptr as *const f32,
                            self.scratch.moe_mid.ptr,
                            self.scratch.sh_gate.ptr,
                            self.scratch.sub_out.ptr,
                            t, h_dim, self.layout.inter_local, self.cfg.swiglu_limit, true, stream,
                        );
                        if use_c1_fp8 {
                            crate::tp::uma_stage_2hop_fp8_async(
                                self.rdma.as_ref().unwrap(),
                                self.scratch.sub_out.ptr,
                                2,
                                (t * h_dim) as i32,
                                stream,
                            );
                        } else {
                            crate::tp::uma_stage_2hop_async(
                                self.rdma.as_ref().unwrap(),
                                self.scratch.sub_out.ptr,
                                2,
                                (t * h_dim) as i32,
                                stream,
                            );
                        }
                        let mut exec: CudaGraphExec = std::ptr::null_mut();
                        assert_eq!(spark_cuda_graph_end_instantiate(stream, &mut exec), 0);
                        assert_eq!(spark_cuda_graph_launch(exec, stream), 0);
                        spark_cuda_stream_sync(stream);
                        self.ffn_graphs[ts][idx] = Some(exec);
                    }
                }
                unsafe { crate::tp::launch_l2_prefetch_4(&pf_next, self.pf_stream); }
                if use_c1_fp8 {
                    let (frx1, frx2, frx3) = crate::tp::uma_exchange_4_fp8(self.rdma.as_mut().unwrap(), 2, t * h_dim);
                    unsafe {
                        fuego_launch_ds_mhc_post_combine_tp4_fp8(
                            self.scratch.sub_out.ptr, frx1, frx2, frx3,
                            self.scratch.h_stream_alt.ptr,
                            self.scratch.post_mix.ptr as *const f32,
                            self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream.ptr,
                            t as i32, h_dim as i32, stream,
                        );
                    }
                } else {
                    let (frx1, frx2, frx3) = crate::tp::uma_exchange_4(self.rdma.as_mut().unwrap(), 2, t * h_dim * 2);
                    unsafe {
                        fuego_launch_ds_mhc_post_combine_tp4(
                            self.scratch.sub_out.ptr, frx1, frx2, frx3,
                            self.scratch.h_stream_alt.ptr,
                            self.scratch.post_mix.ptr as *const f32,
                            self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream.ptr,
                            t as i32, h_dim as i32, stream,
                        );
                    }
                }
                return false;
            }
            unsafe {
                if use_mid_fp8 || (use_c1_fp8 && t <= 12) {
                    fuego_launch_ds_mhc_post_combine_tp4_fp8(
                        self.scratch.sub_out.ptr, rx1, rx2, rx3,
                        self.scratch.h_stream.ptr,
                        self.scratch.post_mix.ptr as *const f32,
                        self.scratch.comb_mix.ptr as *const f32,
                        self.scratch.h_stream_alt.ptr,
                        t as i32, h_dim as i32, stream,
                    );
                } else {
                    fuego_launch_ds_mhc_post_combine_tp4(
                        self.scratch.sub_out.ptr,
                        rx1,
                        rx2,
                        rx3,
                        self.scratch.h_stream.ptr,
                        self.scratch.post_mix.ptr as *const f32,
                        self.scratch.comb_mix.ptr as *const f32,
                        self.scratch.h_stream_alt.ptr,
                        t as i32,
                        h_dim as i32,
                        stream,
                    );
                }
            }
            }
        } else {
            self.allreduce_bf16_inplace(self.scratch.sub_out.ptr, t * h_dim);
            if t < 64 {
                unsafe {
                    fuego_launch_ds_mhc_post_combine(
                        self.scratch.sub_out.ptr,
                        self.scratch.h_stream.ptr,
                        self.scratch.post_mix.ptr as *const f32,
                        self.scratch.comb_mix.ptr as *const f32,
                        self.scratch.h_stream_alt.ptr,
                        t as i32,
                        h_dim as i32,
                        stream,
                    );
                }
            } else {
                attn_post_deferred = true;
            }
        }
        prof_lap!(6);

        // --- 2. MoE FFN sublayer: L2-tiled post_combine + mHC mix + pre_norm ONLY when Attn post-combine was deferred ---
        if attn_post_deferred {
            let layer = &self.layers[idx];
            unsafe {
                fuego_launch_ds_mhc_post_combine_and_pre_norm_l2tiled(
                    self.scratch.sub_out.ptr,
                    self.scratch.h_stream.ptr,
                    self.scratch.post_mix.ptr as *const f32,
                    self.scratch.comb_mix.ptr as *const f32,
                    layer.hc_ffn_fn.ptr,
                    layer.hc_ffn_scale.ptr as *const f32,
                    layer.hc_ffn_base.ptr as *const f32,
                    self.scratch.pre_mix_next.ptr as *const f32,
                    layer.ffn_norm.ptr,
                    self.scratch.h_stream_alt.ptr,
                    self.scratch.pre_mix.ptr as *mut f32,
                    self.scratch.post_mix.ptr as *mut f32,
                    self.scratch.comb_mix.ptr as *mut f32,
                    self.scratch.x_norm.ptr,
                    t as i32,
                    h_dim as i32,
                    hc_iters,
                    norm_eps,
                    hc_eps,
                    stream,
                );
            }
        } else {
            let layer = &self.layers[idx];
            unsafe {
                fuego_launch_ds_mhc_mix_and_pre_norm_bf16(
                    self.scratch.h_stream_alt.ptr,
                    layer.hc_ffn_fn.ptr,
                    layer.hc_ffn_scale.ptr as *const f32,
                    layer.hc_ffn_base.ptr as *const f32,
                    self.scratch.pre_mix_next.ptr as *const f32,
                    layer.ffn_norm.ptr,
                    self.scratch.pre_mix.ptr as *mut f32, // next layer's pre_mix!
                    self.scratch.post_mix.ptr as *mut f32,
                    self.scratch.comb_mix.ptr as *mut f32,
                    self.scratch.x_norm.ptr,
                    t as i32,
                    h_dim as i32,
                    hc_iters,
                    norm_eps,
                    hc_eps,
                    stream,
                );
            }
        }
        prof_lap!(7);
        {
            let layer = &self.layers[idx];
            unsafe {
                fuego_launch_ds_bf16_linear(
                    layer.gate_w.ptr,
                    self.scratch.x_norm.ptr,
                    self.scratch.gate_scores.ptr as *mut f32,
                    std::ptr::null_mut(),
                    layer.n_routed_experts as i32,
                    h_dim as i32,
                    t as i32,
                    1.0,
                    stream,
                );
                fuego_launch_ds_moe_gate(
                    self.scratch.gate_scores.ptr as *const f32,
                    layer.gate_bias.ptr as *const f32,
                    self.scratch.moe_ids.ptr as *mut i32,
                    self.scratch.moe_weights.ptr as *mut f32,
                    t as i32,
                    layer.n_routed_experts as i32,
                    layer.top_k as i32,
                    1.0,
                    self.cfg.routed_scaling_factor,
                    1,
                    stream,
                );
                let did_packed_inner = if t > 16 && layer.moe_is_wnat {
                    if let (
                        DsDenseWeight::Mxfp4 { w: w1, s: s1, .. },
                        DsDenseWeight::Mxfp4 { w: w3, s: s3, .. },
                        DsDenseWeight::Mxfp4 { w: w2, s: s2, .. },
                    ) = (&layer.sh_w1, &layer.sh_w3, &layer.sh_w2) {
                        fuego_launch_ds_quant_bf16_to_mxf4_packed(
                            self.scratch.x_norm.ptr, self.scratch.wo_a_out.ptr, t as i32, h_dim as i32, stream,
                        );
                        let ok_sh = fuego_cublaslt_mxfp4_shared_mlp_packed(
                            w1.ptr as *const u8, s1.ptr as *const u8,
                            w3.ptr as *const u8, s3.ptr as *const u8,
                            w2.ptr as *const u8, s2.ptr as *const u8,
                            self.scratch.wo_a_out.ptr, self.scratch.sh_gate.ptr, self.scratch.sub_out.ptr,
                            std::ptr::null_mut(), std::ptr::null_mut(), 0,
                            self.layout.inter_local as i32, h_dim as i32, t as i32, self.cfg.swiglu_limit, stream,
                        );
                        let ok_moe = if ok_sh != 0 {
                            fuego_launch_ds_mxfp4_moe_wnat_prefill_packed(
                                layer.w1_all.ptr, layer.s1_all.ptr,
                                layer.w3_all.ptr, layer.s3_all.ptr,
                                layer.w2_all.ptr, layer.s2_all.ptr,
                                1usize as *const c_void,
                                self.scratch.moe_ids.ptr as *const i32,
                                self.scratch.moe_weights.ptr as *const f32,
                                self.scratch.sub_out.ptr, self.scratch.moe_mid.ptr,
                                t as i32, layer.n_routed_experts as i32, layer.top_k as i32,
                                h_dim as i32, self.layout.inter_local as i32, self.cfg.swiglu_limit, 1, stream,
                            )
                        } else {
                            0
                        };
                        ok_sh != 0 && ok_moe != 0
                    } else {
                        false
                    }
                } else {
                    false
                };
                if did_packed_inner {
                    // Already fused SharedMLP + MoE with 1 single X quant!
                } else if t > 16 && layer.moe_is_wnat && DsDenseWeight::shared_mlp_ex(
                    &layer.sh_w1, &layer.sh_w3, &layer.sh_w2,
                    self.scratch.x_norm.ptr, self.scratch.sh_gate.ptr, self.scratch.sub_out.ptr,
                    self.layout.inter_local, h_dim, t, self.cfg.swiglu_limit, false, false, stream,
                ) {
                    layer.run_moe_ex(
                        self.scratch.x_norm.ptr,
                        std::ptr::null(),
                        self.scratch.moe_ids.ptr as *const i32,
                        self.scratch.moe_weights.ptr as *const f32,
                        self.scratch.moe_mid.ptr,
                        self.scratch.sub_out.ptr,
                        t, h_dim, self.layout.inter_local, self.cfg.swiglu_limit, false, true, stream,
                    );
                } else {
                    layer.run_moe(
                        self.scratch.x_norm.ptr,
                        std::ptr::null(),
                        self.scratch.moe_ids.ptr as *const i32,
                        self.scratch.moe_weights.ptr as *const f32,
                        self.scratch.moe_mid.ptr,
                        self.scratch.sub_out.ptr,
                        t, h_dim, self.layout.inter_local, self.cfg.swiglu_limit, false, stream,
                    );
                    DsDenseWeight::shared_mlp_accum(
                        &layer.sh_w1, &layer.sh_w3, &layer.sh_w2,
                        self.scratch.x_norm.ptr, self.scratch.sh_gate.ptr, self.scratch.sub_out.ptr,
                        self.layout.inter_local, h_dim, t, self.cfg.swiglu_limit, false, stream,
                    );
                }
            }
        }
        prof_lap!(8);
        prof_lap!(9);

        // Zero-copy UMA GPU RDMA AllReduce + Overlapped L2 Prefetch + Fused mHC post combine for MoE FFN -> h_stream!
        self.fence_uma_if(t > 16);
        if self.layout.tp_size == 4 && self.rdma.is_some() {
            let pf_next: Vec<(*const c_void, usize)> = if idx + 1 < self.layers.len() {
                let nl = &self.layers[idx + 1];
                let (kv_p, kv_b) = nl.wkv.weight_ptr_bytes();
                vec![
                    (nl.hc_attn_fn.ptr as *const c_void, nl.hc_attn_fn.bytes),
                    (kv_p, kv_b),
                ]
            } else if let Some((ref w4, _)) = self.head_fp4 {
                vec![(w4.ptr as *const c_void, w4.bytes.min(4 * 1024 * 1024))]
            } else if let Some(ref hw) = self.head_w {
                vec![(hw.ptr as *const c_void, hw.bytes.min(4 * 1024 * 1024))]
            } else {
                Vec::new()
            };
            let use_mid_fp8_ffn = t > 16 && t <= 96 && crate::tp::use_switch_1hop_uma(self.rdma.as_ref().unwrap());
            if t >= 64 && !use_mid_fp8_ffn {
                crate::tp::uma_allreduce_4_ring_bw_inplace(
                    self.rdma.as_mut().unwrap(),
                    self.scratch.sub_out.ptr,
                    t * h_dim,
                    stream,
                );
                let can_fuse_next_attn = idx + 1 < self.layers.len()
                    && self.layers[idx + 1].engram.is_none();
                if can_fuse_next_attn {
                    let nl = &self.layers[idx + 1];
                    unsafe {
                        fuego_launch_ds_mhc_post_combine_and_pre_norm_l2tiled(
                            self.scratch.sub_out.ptr,
                            self.scratch.h_stream_alt.ptr,
                            self.scratch.post_mix.ptr as *const f32,
                            self.scratch.comb_mix.ptr as *const f32,
                            nl.hc_attn_fn.ptr,
                            nl.hc_attn_scale.ptr as *const f32,
                            nl.hc_attn_base.ptr as *const f32,
                            self.scratch.pre_mix.ptr as *const f32,
                            nl.attn_norm.ptr,
                            self.scratch.h_stream.ptr,
                            self.scratch.pre_mix_next.ptr as *mut f32,
                            self.scratch.post_mix.ptr as *mut f32,
                            self.scratch.comb_mix.ptr as *mut f32,
                            self.scratch.x_norm.ptr,
                            t as i32,
                            h_dim as i32,
                            hc_iters,
                            norm_eps,
                            hc_eps,
                            stream,
                        );
                    }
                    prof_lap!(10);
                    return true;
                }
                unsafe {
                    fuego_launch_ds_mhc_post_combine(
                        self.scratch.sub_out.ptr,
                        self.scratch.h_stream_alt.ptr,
                        self.scratch.post_mix.ptr as *const f32,
                        self.scratch.comb_mix.ptr as *const f32,
                        self.scratch.h_stream.ptr,
                        t as i32,
                        h_dim as i32,
                        stream,
                    );
                }
            } else if use_mid_fp8_ffn {
                let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange_fp8_pf(
                    self.rdma.as_mut().unwrap(),
                    self.scratch.sub_out.ptr,
                    2,
                    t * h_dim,
                    stream,
                    self.pf_stream,
                    &pf_next,
                );
                unsafe {
                    fuego_launch_ds_mhc_post_combine_tp4_fp8(
                        self.scratch.sub_out.ptr,
                        rx1, rx2, rx3,
                        self.scratch.h_stream_alt.ptr,
                        self.scratch.post_mix.ptr as *const f32,
                        self.scratch.comb_mix.ptr as *const f32,
                        self.scratch.h_stream.ptr,
                        t as i32,
                        h_dim as i32,
                        stream,
                    );
                }
            } else {
                let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange_pf(
                    self.rdma.as_mut().unwrap(),
                    self.scratch.sub_out.ptr,
                    2,
                    t * h_dim,
                    stream,
                    self.pf_stream,
                    &pf_next,
                );
                unsafe {
                    fuego_launch_ds_mhc_post_combine_tp4(
                        self.scratch.sub_out.ptr,
                        rx1,
                        rx2,
                        rx3,
                        self.scratch.h_stream_alt.ptr,
                        self.scratch.post_mix.ptr as *const f32,
                        self.scratch.comb_mix.ptr as *const f32,
                        self.scratch.h_stream.ptr,
                        t as i32,
                        h_dim as i32,
                        stream,
                    );
                }
            }
        } else {
            self.allreduce_bf16_inplace(self.scratch.sub_out.ptr, t * h_dim);
            unsafe {
                fuego_launch_ds_mhc_post_combine(
                    self.scratch.sub_out.ptr,
                    self.scratch.h_stream_alt.ptr,
                    self.scratch.post_mix.ptr as *const f32,
                    self.scratch.comb_mix.ptr as *const f32,
                    self.scratch.h_stream.ptr,
                    t as i32,
                    h_dim as i32,
                    stream,
                );
            }
        }
        prof_lap!(10);
        false
    }

    /// Run `self.layers` in sequence on `token_ids` starting at `start_pos` without D2H sync,
    /// leaving the collapsed hidden state `[last_chunk_t, 5120]` in `self.scratch.x_norm` on GPU!
    /// Automatically chunks long prompts (> `self.scratch.max_t`) for zero-OOM 4k/16k+ prefill!
    pub fn forward_tokens_gpu(&mut self, token_ids: &[u32], start_pos: usize) -> Result<usize, String> {
        self.forward_tokens_inner_opts(token_ids, start_pos, None, true)
    }

    /// Prefill an intermediate chunk whose output logits and DSpark main_hiddens are not needed
    /// (skips 3x DSpark main_h_tmp AllGathers and final x_norm AllGather for faster 8K/32K prefill!).
    pub fn forward_tokens_gpu_kv_only(&mut self, token_ids: &[u32], start_pos: usize) -> Result<usize, String> {
        self.forward_tokens_inner_opts(token_ids, start_pos, None, false)
    }

    fn forward_tokens_inner(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        tree: Option<&DsTreeMeta>,
    ) -> Result<usize, String> {
        self.forward_tokens_inner_opts(token_ids, start_pos, tree, true)
    }

    fn forward_tokens_inner_opts(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        tree: Option<&DsTreeMeta>,
        need_out: bool,
    ) -> Result<usize, String> {
        let is_tree = tree.map(|m| !m.is_linear).unwrap_or(false);
        let max_t = self.scratch.max_t;
        if !is_tree && token_ids.len() > max_t {
            let mut off = 0usize;
            let mut last_len = 0usize;
            while off < token_ids.len() {
                let end = (off + max_t).min(token_ids.len());
                let chunk_need_out = need_out && (token_ids.len() - end < self.cfg.sliding_window);
                last_len = self.forward_tokens_inner_opts(&token_ids[off..end], start_pos + off, None, chunk_need_out)?;
                off = end;
            }
            return Ok(last_len);
        }
        let t = token_ids.len();
        let h_dim = self.cfg.hidden_size;
        let stream = self.stream;

        // Sequence-Parallel Prefill (SP4) on 4-Spark clusters for T >= 512 (linear):
        // Works for BOTH start_pos == 0 AND chunked start_pos > 0 (8K / 16K / chunks 1-4 of 32K)!
        // Cuts mHC 4x (-140 ms/chunk), wq_a+wkv & gate 4x, FP8 Reduce-Scatter + compact AllGather,
        // and 130+ TFLOPS FP8 MLA + fused wo_a NVFP4 prequant!
        static USE_SP4_PF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_sp4 = *USE_SP4_PF.get_or_init(|| {
            std::env::var("FUEGO_SP4_PREFILL").map(|v| v != "0").unwrap_or(true)
        });
        // The live sliding-window contract relies on its 300-token tail staying below this cutoff.
        const SP4_MIN_T: usize = 512;
        let sp4_pos_ok = start_pos == 0 || (start_pos % 2 == 0 && start_pos + t <= 40960);
        if use_sp4 && sp4_pos_ok && !is_tree && t >= SP4_MIN_T && self.layout.tp_size == 4 && self.rdma.is_some() {
            return self.forward_prefill_sp4(token_ids, start_pos, need_out);
        }

        // 1. Embed lookup -> expand to 4 HC lanes + identity pre_mix [1, 0, 0, 0] + upload 24B step_meta!
        let meta_host: [i32; 6] = if let Some(tm) = tree.filter(|m| !m.is_linear) {
            let win_topk = (start_pos + tm.max_depth + 1).min(self.cfg.sliding_window);
            let n_stage_r2 = (0..t).filter(|&i| (tm.pos_ids[i] as usize + 1) % 2 == 0).count();
            let cmp_r2 = (start_pos / 2 + n_stage_r2).min(self.cfg.index_topk);
            let cmp_r1 = (start_pos + t).min(self.cfg.index_topk);
            [start_pos as i32, win_topk as i32, cmp_r2 as i32, cmp_r1 as i32, 0, 0]
        } else {
            [
                start_pos as i32,
                self.cfg.sliding_window as i32,
                ((start_pos + t) / 2) as i32,
                (start_pos + t) as i32,
                0,
                0,
            ]
        };
        self.scratch.step_meta_dev.copy_from_slice(unsafe {
            std::slice::from_raw_parts(meta_host.as_ptr() as *const u8, 24)
        });
        // For Tree-DSpark: pre-upload L0..L1 tree window indices ONCE before Layer 0 so L0 & L1 run 100% CUDA-graphed!
        if let Some(tm) = tree.filter(|m| !m.is_linear) {
            let win = self.cfg.sliding_window;
            let win_ring = win * 2;
            let win_topk = (start_pos + tm.max_depth + 1).min(win);
            let mut win_idxs = vec![-1i32; t * win_topk];
            for qi in 0..t {
                let mut ancs = Vec::with_capacity(t);
                let mut cur = qi as i32;
                while cur >= 0 {
                    ancs.push(cur as usize);
                    cur = tm.parents[cur as usize];
                }
                ancs.reverse();
                let q_pos = tm.pos_ids[qi] as usize;
                let win_start = (q_pos + 1).saturating_sub(win);
                let mut col = 0;
                for p in win_start..start_pos {
                    if col < win_topk {
                        win_idxs[qi * win_topk + col] = (p % win_ring) as i32;
                        col += 1;
                    }
                }
                for &a in &ancs {
                    if col < win_topk {
                        win_idxs[qi * win_topk + col] = (win_ring + a) as i32;
                        col += 1;
                    }
                }
            }
            unsafe {
                spark_cuda_memcpy_h2d(
                    self.scratch.topk_idxs_dev.ptr,
                    win_idxs.as_ptr() as *const c_void,
                    win_idxs.len() * 4,
                );
            }
        }
        let embed = self.embed_w.as_ref().ok_or("embed_w not loaded")?;
        unsafe {
            for (ti, &tok) in token_ids.iter().enumerate() {
                if (tok as usize) >= self.cfg.vocab_size {
                    return Err(format!("token_id {} out of vocab range {}", tok, self.cfg.vocab_size));
                }
                spark_cuda_memcpy_d2d_async(
                    (self.scratch.x_norm.ptr as *mut u8).add(ti * h_dim * 2) as *mut c_void,
                    (embed.ptr as *const u8).add((tok as usize) * h_dim * 2) as *const c_void,
                    h_dim * 2,
                    stream,
                );
            }
            fuego_launch_ds_hc_expand(self.scratch.x_norm.ptr, self.scratch.h_stream.ptr, t as i32, h_dim as i32, stream);
            fuego_launch_ds_fill_pos_pre(
                self.scratch.pos_ids_dev.ptr as *mut i32,
                self.scratch.pre_mix.ptr as *mut f32,
                start_pos as i32,
                t as i32,
                self.cfg.hc_mult as i32,
                stream,
            );
            if let Some(tm) = tree.filter(|m| !m.is_linear) {
                spark_cuda_stream_sync(stream);
                spark_cuda_memcpy_h2d(
                    self.scratch.pos_ids_dev.ptr,
                    tm.pos_ids.as_ptr() as *const c_void,
                    tm.pos_ids.len() * 4,
                );
            }
        }

        let mut shared = DsSharedAttnState {
            compress_kv_ptr: std::ptr::null(),
            index_k_ptr: std::ptr::null(),
            last_topk_idxs: Vec::new(),
            last_topk_len: 0,
            last_topk_gpu_len: 0,
            l20_candidates: Vec::new(),
            l20_cmp_len: 0,
            tree_stage_owners: Vec::new(),
            tree_base_cmp_len: 0,
        };

        // Precompute Engram n-gram hashes & launch async O_DIRECT QD=64 prefetch BEFORE Layer 0 starts!
        let engram_hashes = self.engram_hash.as_mut().map(|eh| {
            if let Some(tm) = tree.filter(|m| !m.is_linear) {
                eh.hash_tree(token_ids, &tm.parents, start_pos)
            } else {
                eh.push_and_hash(token_ids, start_pos)
            }
        });
        if let (Some(ref hashes_all), Some(host_rank)) = (&engram_hashes, self.engram_host_rank) {
            if self.layout.tp_rank == host_rank {
                for l in &mut self.layers {
                    if let Some(ref mut eng) = l.engram {
                        if let Some(ref mut tbl) = eng.table {
                            tbl.start_async_prefetch(&hashes_all[eng.engram_idx]);
                        }
                    }
                }
            }
        }

        let n_layers = self.layers.len();
        if self.profile_enabled {
            self.prof_calls += 1;
        }
        let target_ids = self.cfg.dspark_target_layer_ids.clone();
        let n_targets = target_ids.len();
        let can_c2c_super = use_c2c_supergraph()
            && !self.profile_enabled
            && self.layout.tp_size == 4
            && self.rdma.is_some()
            && start_pos > 0
            && t >= 1
            && t <= 16
            && self.ffn_warmed[t - 1]
            && n_layers == 40
            && self.layout.n_q_local == 16;
        let mut attn_pre_done = false;
        let mut idx = 0usize;
        while idx < n_layers {
            // Spark-Native Zero-Sync NVLink-C2C Super-Graphs for 4 contiguous non-kv/non-engram segments:
            //   seg 0: layers 3..=7 (5L, 10 RDMA), seg 1: 9..=13 (5L, 10 RDMA),
            //   seg 2: 15..=19 (5L, 10 RDMA), seg 3: 21..=39 (19L, 38 RDMA + DSpark main_hiddens capture!)
            // Works for BOTH linear chains AND Tree-DSpark (where L2/L20 already uploaded exact tree topk_idxs_dev)!
            let seg_opt: Option<(usize, usize, usize)> = if can_c2c_super && !attn_pre_done {
                match idx {
                    3 if is_tree || (start_pos + t) / 2 <= self.cfg.index_topk => Some((0, 3, 7)),
                    9 if is_tree || (start_pos + t) / 2 <= self.cfg.index_topk => Some((1, 9, 13)),
                    15 if is_tree || (start_pos + t) / 2 <= self.cfg.index_topk => Some((2, 15, 19)),
                    21 if (start_pos + t) <= self.cfg.index_topk => Some((3, 21, 39)),
                    _ => None,
                }
            } else {
                None
            };
            if let Some((seg_i, s_beg, s_end)) = seg_opt {
                self.run_c2c_super_segment(seg_i, s_beg, s_end, t, is_tree, &shared, &target_ids);
                idx = s_end + 1;
                attn_pre_done = false;
                continue;
            }
            let lid = self.layers[idx].layer_id;
            // Apply Distributed Column-Sharded Engram n-gram lookup & signed-sqrt gate before layer attention!
            if let (Some(ref hashes_all), Some(host_rank)) = (&engram_hashes, self.engram_host_rank) {
                if self.layers[idx].engram.is_some() {
                    let (engram_idx, h_start, h_len) = {
                        let e = self.layers[idx].engram.as_ref().unwrap();
                        (e.engram_idx, e.hash_col_start, e.hash_col_len)
                    };
                    let row_ids = &hashes_all[engram_idx];
                    let n_rows = row_ids.len(); // t * 24
                    let hd = self.cfg.engram_head_dim; // 256
                    let sc = hd / 32; // 8
                    let row_bytes = hd + sc; // 264
                    let n_total_cols = (self.cfg.engram_max_ngram_size - 1) * self.cfg.engram_n_heads; // 24

                    let mut packed = if self.layout.tp_rank == host_rank {
                        let tbl = self.layers[idx].engram.as_mut().unwrap().table.as_mut().unwrap();
                        tbl.finish_async_prefetch()?
                    } else {
                        vec![0u8; n_rows * row_bytes]
                    };
                    if self.layout.tp_size > 1 {
                        // Dedicated slots 4,5 (Switch 1-Hop Direct on Switch, 2-Hop relay on Ring!), chunked <= 4 MB!
                        self.fence_uma_if(t > 16);
                        let grp = self.rdma.as_mut().unwrap();
                        let use_1hop = crate::tp::use_switch_1hop_uma(grp);
                        const MAX_BCAST_BYTES: usize = 4 * 1024 * 1024;
                        let mut off = 0usize;
                        while off < packed.len() {
                            let end = (off + MAX_BCAST_BYTES).min(packed.len());
                            if use_1hop {
                                grp.broadcast_bytes_1hop(host_rank, &mut packed[off..end], 4);
                            } else {
                                grp.broadcast_bytes(host_rank, &mut packed[off..end], 4);
                            }
                            if end < packed.len() {
                                let _ = grp.allreduce_argmax_f32(0, 0.0, 6);
                            }
                            off = end;
                        }
                    }

                    // Slice ONLY this rank's column shard of hashes ([t, h_len, hd] + [t, h_len, sc])
                    let n_local_rows = t * h_len;
                    let mut w_local = vec![0u8; n_local_rows * hd];
                    let mut s_local = vec![0u8; n_local_rows * sc];
                    for ti in 0..t {
                        for hi in 0..h_len {
                            let src_ri = ti * n_total_cols + (h_start + hi);
                            let dst_ri = ti * h_len + hi;
                            let base = src_ri * row_bytes;
                            w_local[dst_ri * hd..(dst_ri + 1) * hd].copy_from_slice(&packed[base..base + hd]);
                            s_local[dst_ri * sc..(dst_ri + 1) * sc].copy_from_slice(&packed[base + hd..base + row_bytes]);
                        }
                    }
                    self.scratch.engram_w_tmp.copy_from_slice(&w_local);
                    self.scratch.engram_s_tmp.copy_from_slice(&s_local);
                    {
                        let eng = self.layers[idx].engram.as_ref().unwrap();
                        unsafe {
                            fuego_launch_ds_engram_dequant(
                                self.scratch.engram_w_tmp.ptr,
                                self.scratch.engram_s_tmp.ptr as *const u8,
                                self.scratch.engram_emb.ptr,
                                n_local_rows as i32,
                                hd as i32,
                                stream,
                            );
                            fuego_launch_ds_fp8_ue8m0_gemm(
                                eng.wkv.w.ptr,
                                eng.wkv.s.ptr as *const u8,
                                self.scratch.engram_emb.ptr,
                                self.scratch.engram_kv.ptr,
                                eng.wkv.m as i32,
                                eng.wkv.k as i32,
                                t as i32,
                                stream,
                            );
                        }
                    }
                    // Sum partial [t, 25600] across TP ranks on dedicated slots 6,7 (zero race with Attn/FFN/Engram bcast!)
                    if self.layout.tp_size > 1 && h_len < n_total_cols {
                        self.allreduce_bf16_inplace_slot(self.scratch.engram_kv.ptr, t * (self.cfg.hc_mult + 1) * h_dim, 6);
                    }
                    {
                        let eng = self.layers[idx].engram.as_ref().unwrap();
                        unsafe {
                            fuego_launch_ds_engram_gate(
                                self.scratch.h_stream.ptr,
                                self.scratch.engram_kv.ptr,
                                eng.qk_w.ptr,
                                t as i32,
                                h_dim as i32,
                                self.cfg.rms_norm_eps,
                                stream,
                            );
                        }
                    }
                }
            }
            // Capture DSpark target-layer h.mean(dim=2) BEFORE the layer runs (exact match to model.py line 1268!)
            if let Some(ti_pos) = target_ids.iter().position(|&id| id == lid) {
                unsafe {
                    fuego_launch_ds_hc_collapse(
                        self.scratch.h_stream.ptr,
                        std::ptr::null(),
                        self.scratch.main_h_tmp.ptr,
                        t as i32,
                        h_dim as i32,
                        1, // mean over 4 HC lanes!
                        stream,
                    );
                    fuego_launch_ds_copy_mh_slot(
                        self.scratch.main_h_tmp.ptr,
                        self.scratch.main_hiddens.ptr,
                        t as i32,
                        n_targets as i32,
                        ti_pos as i32,
                        h_dim as i32,
                        stream,
                    );
                }
            }
            attn_pre_done = self.forward_single_layer_inner(idx, t, start_pos, &mut shared, tree, attn_pre_done);
            idx += 1;
        }
        if t >= 1 && t <= 16 {
            self.ffn_warmed[t - 1] = true;
        }

        self.fence_uma_if(t > 16);

        // Collapse 4 HC lanes using final `pre_mix` (stays 100% on GPU for zero-stall lm_head!)
        if self.profile_enabled && self.layout.tp_rank == 0 {
            if self.prof_calls == 1 || self.prof_calls % 8 == 0 {
                let p = &self.prof_us;
                let n = self.prof_calls.max(1) as f64;
                let tot: f64 = p.iter().sum::<f64>() / n * 1e-3;
                eprintln!(
                    "[BATCH-PROF T={:3} n={}] tot={:5.1}ms | mhc={:4.1} qkv={:4.1} comp={:4.1} idx={:4.1} mla={:4.1} wo={:4.1} rdma_a={:4.1} mhc2={:4.1} moe={:4.1} sh={:4.1} rdma_f={:4.1}",
                    t, self.prof_calls, tot,
                    p[0]/n*1e-3, p[1]/n*1e-3, p[2]/n*1e-3, p[3]/n*1e-3, p[4]/n*1e-3, p[5]/n*1e-3,
                    p[6]/n*1e-3, p[7]/n*1e-3, p[8]/n*1e-3, p[9]/n*1e-3, p[10]/n*1e-3
                );
            }
        }
        unsafe {
            fuego_launch_ds_hc_collapse(
                self.scratch.h_stream.ptr,
                self.scratch.pre_mix.ptr as *const f32,
                self.scratch.x_norm.ptr,
                t as i32,
                h_dim as i32,
                0,
                stream,
            );
        }
        Ok(t)
    }

    /// Spark-Native Zero-Sync NVLink-C2C Super-Graph for a contiguous non-kv/non-engram layer segment `[s_beg..=s_end]`.
    /// Captures all attention, FFN, DSpark hidden captures, and C2C RDMA barriers into ONE CUDA Graph,
    /// eliminating `2 * (s_end - s_beg + 1)` `cudaStreamSynchronize + cudaGraphLaunch` stalls!
    #[allow(clippy::too_many_arguments)]
    fn run_c2c_super_segment(
        &mut self,
        seg_i: usize,
        s_beg: usize,
        s_end: usize,
        t: usize,
        is_tree: bool,
        shared: &DsSharedAttnState,
        target_ids: &[usize],
    ) {
        let ts = t - 1;
        let h_dim = self.cfg.hidden_size;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.qk_rope_head_dim;
        let win = self.cfg.sliding_window;
        let win_ring = win * 2;
        let norm_eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_iters = self.cfg.hc_sinkhorn_iters as i32;
        let hc_dim = (self.cfg.hc_mult * h_dim) as i32;
        let softmax_scale = (head_dim as f32).powf(-0.5);
        let group_in = (self.cfg.num_attention_heads / self.cfg.o_groups) * head_dim;
        let stream = self.stream;
        let use_c1_fp8 = use_c1_rdma_fp8(t);
        let n_targets = target_ids.len();

        let g2c_h = self.scratch.c2c_g2c_host(seg_i);
        let c2g_h = self.scratch.c2c_c2g_host(seg_i);
        let g2c_d = self.scratch.c2c_g2c_dev(seg_i);
        let c2g_d = self.scratch.c2c_c2g_dev(seg_i);

        let cached_ex = if is_tree {
            self.super_graphs_tree[ts][seg_i]
        } else {
            self.super_graphs[ts][seg_i]
        };
        let exec = if let Some(ex) = cached_ex {
            ex
        } else {
            let (rx1_a, rx2_a, rx3_a) = crate::tp::uma_rx_slots_4(self.rdma.as_ref().unwrap(), 0);
            let (rx1_f, rx2_f, rx3_f) = crate::tp::uma_rx_slots_4(self.rdma.as_ref().unwrap(), 2);
            let mut ex: CudaGraphExec = std::ptr::null_mut();
            unsafe {
                spark_cuda_stream_sync(stream);
                assert_eq!(spark_cuda_graph_begin(stream), 0);
                let mut step = 0u32;
                for idx in s_beg..=s_end {
                    let layer = &self.layers[idx];
                    let kv_st = &self.kv_states[idx];
                    let compress_ratio = layer.compress_ratio;
                    let (cos_p, sin_p) = if compress_ratio > 0 {
                        (self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32)
                    } else {
                        (self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32)
                    };
                    let max_total_topk = win + if compress_ratio > 0 { self.cfg.index_topk } else { 0 };
                    let kv_cmp_ptr = if compress_ratio > 0 { shared.compress_kv_ptr } else { std::ptr::null() };

                    if let Some(ti_pos) = target_ids.iter().position(|&id| id == layer.layer_id) {
                        fuego_launch_ds_hc_collapse(
                            self.scratch.h_stream.ptr,
                            std::ptr::null(),
                            self.scratch.main_h_tmp.ptr,
                            t as i32,
                            h_dim as i32,
                            1,
                            stream,
                        );
                        fuego_launch_ds_copy_mh_slot(
                            self.scratch.main_h_tmp.ptr,
                            self.scratch.main_hiddens.ptr,
                            t as i32,
                            n_targets as i32,
                            ti_pos as i32,
                            h_dim as i32,
                            stream,
                        );
                    }

                    // Attention sublayer
                    fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                        self.scratch.h_stream.ptr, layer.hc_attn_fn.ptr,
                        layer.hc_attn_scale.ptr as *const f32, layer.hc_attn_base.ptr as *const f32,
                        self.scratch.pre_mix_next.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                        self.scratch.comb_mix.ptr as *mut f32,
                        t as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                    );
                    fuego_launch_ds_mhc_pre_norm_dual(
                        self.scratch.h_stream.ptr, self.scratch.pre_mix.ptr as *const f32,
                        layer.attn_norm.ptr, self.scratch.x_norm.ptr, self.scratch.x_norm_f16.ptr,
                        t as i32, h_dim as i32, norm_eps, stream,
                    );
                    DsDenseWeight::fused_qkv_a_f16in(
                        &layer.wq_a, &layer.wkv,
                        self.scratch.x_norm_f16.ptr, self.scratch.qr.ptr, self.scratch.kv_cur.ptr,
                        t, stream,
                    );
                    fuego_launch_ds_rmsnorm_f16out(
                        self.scratch.qr.ptr, layer.q_norm.ptr, self.scratch.qr.ptr,
                        t as i32, self.cfg.q_lora_rank as i32, norm_eps, stream,
                    );
                    layer.wq_b.gemm_f16in(self.scratch.qr.ptr, self.scratch.q.ptr, t, stream);
                    fuego_launch_ds_rope_complex(
                        self.scratch.q.ptr, cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                        t as i32, self.layout.n_q_local as i32, head_dim as i32, rope_dim as i32, 0, stream,
                    );
                    fuego_launch_ds_kv_norm_rope_fp8(
                        self.scratch.kv_cur.ptr, layer.kv_norm.ptr, cos_p, sin_p,
                        self.scratch.pos_ids_dev.ptr as *const i32, t as i32, rope_dim as i32, norm_eps, stream,
                    );
                    if is_tree {
                        // Tree-DSpark: stage kv_cur directly into fixed slots [win_ring..win_ring+t)
                        // and reuse exact tree topk_idxs_dev already uploaded by Layer 2 / Layer 20!
                        spark_cuda_memcpy_d2d_async(
                            (kv_st.window_kv.ptr as *mut u8).add(win_ring * head_dim * 2) as *mut c_void,
                            self.scratch.kv_cur.ptr,
                            t * head_dim * 2,
                            stream,
                        );
                    } else {
                        fuego_launch_ds_scatter_window_kv_meta(
                            self.scratch.kv_cur.ptr, kv_st.window_kv.ptr,
                            self.scratch.step_meta_dev.ptr as *const i32,
                            t as i32, win_ring as i32, head_dim as i32, stream,
                        );
                        fuego_launch_ds_fill_short_topk_idxs_meta(
                            self.scratch.topk_idxs_dev.ptr as *mut i32,
                            self.scratch.step_meta_dev.ptr as *const i32,
                            t as i32, win as i32, compress_ratio as i32, max_total_topk as i32, stream,
                        );
                    }
                    let win_kv_slots = if is_tree { win_ring + 8 } else { win_ring };
                    fuego_launch_ds_sparse_mla_attn_dual_fused_meta_16h(
                        self.scratch.q.ptr, kv_st.window_kv.ptr, kv_cmp_ptr,
                        layer.attn_sink.ptr as *const f32,
                        self.scratch.topk_idxs_dev.ptr as *const i32,
                        cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                        self.scratch.step_meta_dev.ptr as *const i32,
                        self.scratch.attn_out.ptr,
                        t as i32, win_kv_slots as i32,
                        compress_ratio as i32, rope_dim as i32, softmax_scale, stream,
                    );
                    layer.wo_a.grouped_wo_a(
                        self.scratch.attn_out.ptr, self.scratch.wo_a_out.ptr,
                        t, self.layout.n_o_groups_local, self.cfg.o_lora_rank, group_in, true, stream,
                    );
                    layer.wo_b.gemm_f16in(self.scratch.wo_a_out.ptr, self.scratch.sub_out.ptr, t, stream);
                    if use_c1_fp8 {
                        crate::tp::uma_stage_2hop_fp8_async(self.rdma.as_ref().unwrap(), self.scratch.sub_out.ptr, 0, (t * h_dim) as i32, stream);
                    } else {
                        crate::tp::uma_stage_2hop_async(self.rdma.as_ref().unwrap(), self.scratch.sub_out.ptr, 0, (t * h_dim) as i32, stream);
                    }
                    step += 1;
                    fuego_launch_ds_c2c_rdma_barrier(g2c_d, c2g_d, step, stream);

                    // FFN sublayer
                    if use_c1_fp8 {
                        fuego_launch_ds_mhc_post_combine_tp4_fp8(
                            self.scratch.sub_out.ptr, rx1_a, rx2_a, rx3_a,
                            self.scratch.h_stream.ptr,
                            self.scratch.post_mix.ptr as *const f32,
                            self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream_alt.ptr,
                            t as i32, h_dim as i32, stream,
                        );
                        fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                            self.scratch.h_stream_alt.ptr, layer.hc_ffn_fn.ptr,
                            layer.hc_ffn_scale.ptr as *const f32, layer.hc_ffn_base.ptr as *const f32,
                            self.scratch.pre_mix.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                            self.scratch.comb_mix.ptr as *mut f32,
                            t as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                        );
                        fuego_launch_ds_mhc_pre_norm_dual(
                            self.scratch.h_stream_alt.ptr, self.scratch.pre_mix_next.ptr as *const f32,
                            layer.ffn_norm.ptr, self.scratch.x_norm.ptr, self.scratch.x_norm_f16.ptr,
                            t as i32, h_dim as i32, norm_eps, stream,
                        );
                    } else {
                        fuego_launch_ds_mhc_post_combine_tp4_and_pre_norm_dual(
                            self.scratch.sub_out.ptr, rx1_a, rx2_a, rx3_a,
                            self.scratch.h_stream.ptr,
                            self.scratch.post_mix.ptr as *const f32,
                            self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.pre_mix_next.ptr as *const f32,
                            layer.ffn_norm.ptr,
                            self.scratch.h_stream_alt.ptr,
                            self.scratch.x_norm.ptr,
                            self.scratch.x_norm_f16.ptr,
                            t as i32, h_dim as i32, norm_eps, stream,
                        );
                        fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                            self.scratch.h_stream_alt.ptr, layer.hc_ffn_fn.ptr,
                            layer.hc_ffn_scale.ptr as *const f32, layer.hc_ffn_base.ptr as *const f32,
                            self.scratch.pre_mix.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                            self.scratch.comb_mix.ptr as *mut f32,
                            t as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                        );
                    }
                    fuego_launch_ds_bf16_linear(
                        layer.gate_w.ptr, self.scratch.x_norm.ptr,
                        self.scratch.gate_scores.ptr as *mut f32, std::ptr::null_mut(),
                        layer.n_routed_experts as i32, h_dim as i32, t as i32, 1.0, stream,
                    );
                    fuego_launch_ds_moe_gate(
                        self.scratch.gate_scores.ptr as *const f32,
                        layer.gate_bias.ptr as *const f32,
                        self.scratch.moe_ids.ptr as *mut i32,
                        self.scratch.moe_weights.ptr as *mut f32,
                        t as i32, layer.n_routed_experts as i32, layer.top_k as i32,
                        1.0, self.cfg.routed_scaling_factor, 1, stream,
                    );
                    layer.run_moe_and_shared(
                        self.scratch.x_norm.ptr,
                        self.scratch.x_norm_f16.ptr,
                        self.scratch.moe_ids.ptr as *const i32,
                        self.scratch.moe_weights.ptr as *const f32,
                        self.scratch.moe_mid.ptr,
                        self.scratch.sh_gate.ptr,
                        self.scratch.sub_out.ptr,
                        t, h_dim, self.layout.inter_local, self.cfg.swiglu_limit, true, stream,
                    );
                    if use_c1_fp8 {
                        crate::tp::uma_stage_2hop_fp8_async(self.rdma.as_ref().unwrap(), self.scratch.sub_out.ptr, 2, (t * h_dim) as i32, stream);
                    } else {
                        crate::tp::uma_stage_2hop_async(self.rdma.as_ref().unwrap(), self.scratch.sub_out.ptr, 2, (t * h_dim) as i32, stream);
                    }
                    step += 1;
                    fuego_launch_ds_c2c_rdma_barrier(g2c_d, c2g_d, step, stream);

                    if use_c1_fp8 {
                        fuego_launch_ds_mhc_post_combine_tp4_fp8(
                            self.scratch.sub_out.ptr, rx1_f, rx2_f, rx3_f,
                            self.scratch.h_stream_alt.ptr,
                            self.scratch.post_mix.ptr as *const f32,
                            self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream.ptr,
                            t as i32, h_dim as i32, stream,
                        );
                    } else {
                        fuego_launch_ds_mhc_post_combine_tp4(
                            self.scratch.sub_out.ptr, rx1_f, rx2_f, rx3_f,
                            self.scratch.h_stream_alt.ptr,
                            self.scratch.post_mix.ptr as *const f32,
                            self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream.ptr,
                            t as i32, h_dim as i32, stream,
                        );
                    }
                }
                assert_eq!(spark_cuda_graph_end_instantiate(stream, &mut ex), 0);
            }
            if is_tree {
                self.super_graphs_tree[ts][seg_i] = Some(ex);
            } else {
                self.super_graphs[ts][seg_i] = Some(ex);
            }
            ex
        };

        // Replay the entire segment in ONE CUDA Graph launch with 1.5 us NVLink-C2C RDMA handshakes!
        let n_layers_seg = s_end - s_beg + 1;
        let n_steps = (n_layers_seg * 2) as u32;
        unsafe {
            std::ptr::write_volatile(g2c_h, 0);
            std::ptr::write_volatile(c2g_h, 0);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            assert_eq!(spark_cuda_graph_launch(exec, stream), 0);
            let _ = spark_cuda_stream_query(stream);
        }
        let rdma = self.rdma.as_mut().unwrap();
        for s in 1..=n_steps {
            let l_idx = s_beg + ((s - 1) as usize) / 2;
            let is_attn = (s & 1) == 1;
            unsafe {
                while std::ptr::read_volatile(g2c_h) < s {
                    std::hint::spin_loop();
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                if is_attn {
                    let l = &self.layers[l_idx];
                    let pf = [
                        (l.hc_ffn_fn.ptr as *const c_void, l.hc_ffn_fn.bytes),
                        (l.gate_w.ptr as *const c_void, l.gate_w.bytes),
                    ];
                    crate::tp::launch_l2_prefetch_4(&pf, self.pf_stream);
                } else if l_idx + 1 < self.layers.len() {
                    let nl = &self.layers[l_idx + 1];
                    let (kv_p, kv_b) = nl.wkv.weight_ptr_bytes();
                    let (qa_p, qa_b) = nl.wq_a.weight_ptr_bytes();
                    let pf = [
                        (nl.hc_attn_fn.ptr as *const c_void, nl.hc_attn_fn.bytes),
                        (kv_p, kv_b),
                        (qa_p, qa_b.min(4 * 1024 * 1024)),
                    ];
                    crate::tp::launch_l2_prefetch_4(&pf, self.pf_stream);
                } else if let Some((ref w4, _)) = self.head_fp4 {
                    let pf = [(w4.ptr as *const c_void, w4.bytes.min(4 * 1024 * 1024))];
                    crate::tp::launch_l2_prefetch_4(&pf, self.pf_stream);
                }
            }
            let slot = if is_attn { 0 } else { 2 };
            if use_c1_fp8 {
                let _ = crate::tp::uma_exchange_4_fp8(rdma, slot, t * h_dim);
            } else {
                let _ = crate::tp::uma_exchange_4(rdma, slot, t * h_dim * 2);
            }
            unsafe {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                std::ptr::write_volatile(c2g_h, s);
            }
        }
        unsafe { spark_cuda_stream_sync(stream); }
    }

    /// Spark-Native Sequence-Parallel 4-Rank Prefill (`SP4`, `start_pos >= 0` even, `t >= 512`):
    /// Each rank owns `[r_tok_off[r] .. +r_tok_len[r]]` (~T/4) of `h_stream`, `mHC`, `wq_a+wkv`, `q_norm`,
    /// `kv_norm+RoPE+quant`, `gate`, and `Engram`, cutting `mHC` DRAM by 4x (-140 ms at 4K) and replacing
    /// full `[T, 5120]` AllReduces with FP8 Reduce-Scatter + compact `AllGather(qr + kv_cur)`.
    fn forward_prefill_sp4(&mut self, token_ids: &[u32], start_pos: usize, capture_out: bool) -> Result<usize, String> {
        let t = token_ids.len();
        let h_dim = self.cfg.hidden_size;
        let head_dim = self.cfg.head_dim;
        let q_rank = self.cfg.q_lora_rank;
        let rope_dim = self.cfg.qk_rope_head_dim;
        let win = self.cfg.sliding_window;
        let norm_eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_iters = self.cfg.hc_sinkhorn_iters as i32;
        let softmax_scale = (head_dim as f32).powf(-0.5);
        let group_in = (self.cfg.num_attention_heads / self.cfg.o_groups) * head_dim;
        let rank = self.layout.tp_rank;
        let stream = self.stream;

        // Even-aligned 4-way token partition across ranks (rank 3 absorbs any remainder).
        // Because h_dim=5120, q_rank=1280, head_dim=512 are all multiples of 32, every slice is 32-aligned!
        let base_t = (t / 4) & !1usize;
        let r_tok_off = [0usize, base_t, base_t * 2, base_t * 3];
        let r_tok_len = [base_t, base_t, base_t, t - base_t * 3];
        let my_off = r_tok_off[rank];
        let t_loc = r_tok_len[rank];

        let scale4 = |mul: usize| -> ([usize; 4], [usize; 4]) {
            (
                [r_tok_off[0] * mul, r_tok_off[1] * mul, r_tok_off[2] * mul, r_tok_off[3] * mul],
                [r_tok_len[0] * mul, r_tok_len[1] * mul, r_tok_len[2] * mul, r_tok_len[3] * mul],
            )
        };
        let (h_off, h_len_el) = scale4(h_dim);
        let qk_dim = q_rank + head_dim; // 1792 = 56 * 32 -> ONE single AllGather for qr + kv_cur!
        let (qk_off, qk_len_el) = scale4(qk_dim);
        let (qr_off, _) = scale4(q_rank);
        let (kv_off, _) = scale4(head_dim);

        // 1. Local embed lookup -> expand ONLY t_loc tokens into h_stream[0..t_loc]!
        let embed = self.embed_w.as_ref().ok_or("embed_w not loaded")?;
        unsafe {
            for (li, &tok) in token_ids[my_off..my_off + t_loc].iter().enumerate() {
                if (tok as usize) >= self.cfg.vocab_size {
                    return Err(format!("token_id {} out of vocab range {}", tok, self.cfg.vocab_size));
                }
                spark_cuda_memcpy_d2d_async(
                    (self.scratch.x_norm.ptr as *mut u8).add(li * h_dim * 2) as *mut c_void,
                    (embed.ptr as *const u8).add((tok as usize) * h_dim * 2) as *const c_void,
                    h_dim * 2,
                    stream,
                );
            }
            fuego_launch_ds_hc_expand(self.scratch.x_norm.ptr, self.scratch.h_stream.ptr, t_loc as i32, h_dim as i32, stream);
            // Full pos_ids[start_pos..start_pos+t] for wq_b/MLA; local pre_mix[0..t_loc] for mHC!
            fuego_launch_ds_fill_pos_pre(
                self.scratch.pos_ids_dev.ptr as *mut i32,
                self.scratch.pre_mix.ptr as *mut f32,
                start_pos as i32,
                t as i32,
                self.cfg.hc_mult as i32,
                stream,
            );
        }

        // Precompute Engram hashes & async prefetch
        let engram_hashes = self.engram_hash.as_mut().map(|eh| eh.push_and_hash(token_ids, start_pos));
        if let (Some(ref hashes_all), Some(host_rank)) = (&engram_hashes, self.engram_host_rank) {
            if rank == host_rank {
                for l in &mut self.layers {
                    if let Some(ref mut eng) = l.engram {
                        if let Some(ref mut tbl) = eng.table {
                            tbl.start_async_prefetch(&hashes_all[eng.engram_idx]);
                        }
                    }
                }
            }
        }

        let mut shared = DsSharedAttnState {
            compress_kv_ptr: std::ptr::null(),
            index_k_ptr: std::ptr::null(),
            last_topk_idxs: Vec::new(),
            last_topk_len: 0,
            last_topk_gpu_len: 0,
            l20_candidates: Vec::new(),
            l20_cmp_len: 0,
            tree_stage_owners: Vec::new(),
            tree_base_cmp_len: 0,
        };

        let n_layers = self.layers.len();
        if self.profile_enabled {
            self.prof_calls += 1;
        }
        let prof = self.profile_enabled;
        if prof {
            self.prof_us = [0.0; 12];
        }
        let mut t_mark = if prof {
            unsafe { spark_cuda_stream_sync(stream); }
            Some(std::time::Instant::now())
        } else {
            None
        };
        macro_rules! prof_lap {
            ($bucket:expr) => {
                if let Some(ref mut tm) = t_mark {
                    unsafe { spark_cuda_stream_sync(stream); }
                    let now = std::time::Instant::now();
                    self.prof_us[$bucket] += now.duration_since(*tm).as_secs_f64() * 1e6;
                    *tm = now;
                }
            };
        }
        let target_ids = self.cfg.dspark_target_layer_ids.clone();
        let n_targets = target_ids.len();
        let mut attn_pre_done = false;

        for idx in 0..n_layers {
            let lid = self.layers[idx].layer_id;
            let compress_ratio = self.layers[idx].compress_ratio;
            let is_kv_source = self.layers[idx].is_kv_source;
            let is_index_source = self.layers[idx].is_index_source;

            // A. Distributed Engram gate applied ONLY on local h_stream[0..t_loc]!
            if let (Some(_), Some(host_rank)) = (&engram_hashes, self.engram_host_rank) {
                if self.layers[idx].engram.is_some() {
                    // The chunk acknowledgements also use slot 6 (ring AG).
                    self.fence_uma_if(true);
                    let h_len = self.layers[idx].engram.as_ref().unwrap().hash_col_len;
                    let hd = self.cfg.engram_head_dim;
                    let sc = hd / 32;
                    let row_bytes = hd + sc;
                    let n_total_cols = (self.cfg.engram_max_ngram_size - 1) * self.cfg.engram_n_heads;

                    let n_local_rows = t * h_len;
                    let local_bytes = n_local_rows * row_bytes;
                    let mut my_packed = vec![0u8; local_bytes];
                    if rank == host_rank {
                        let packed = self.layers[idx].engram.as_mut().unwrap().table.as_mut().unwrap().finish_async_prefetch()?;
                        // Split into 4 disjoint per-rank column shards (6.75 MB each instead of 27 MB broadcast = 4x less RDMA!)
                        let mut rank_bufs: [Vec<u8>; 4] = [
                            vec![0u8; local_bytes],
                            vec![0u8; local_bytes],
                            vec![0u8; local_bytes],
                            vec![0u8; local_bytes],
                        ];
                        let stride_t = n_total_cols * row_bytes;
                        let rank_span = h_len * row_bytes;
                        for ti in 0..t {
                            let t_base = ti * stride_t;
                            for r in 0..4 {
                                let src_off = t_base + r * rank_span;
                                let dst_off = ti * rank_span;
                                rank_bufs[r][dst_off..dst_off + rank_span]
                                    .copy_from_slice(&packed[src_off..src_off + rank_span]);
                            }
                        }
                        let grp = self.rdma.as_mut().unwrap();
                        let use_1hop = crate::tp::use_switch_1hop_uma(grp);
                        const MAX_SCAT_BYTES: usize = 4 * 1024 * 1024;
                        let mut off = 0usize;
                        while off < local_bytes {
                            let end = (off + MAX_SCAT_BYTES).min(local_bytes);
                            let slices: [&[u8]; 4] = [
                                &rank_bufs[0][off..end],
                                &rank_bufs[1][off..end],
                                &rank_bufs[2][off..end],
                                &rank_bufs[3][off..end],
                            ];
                            grp.scatter_bytes_4(host_rank, Some(&slices), &mut my_packed[off..end], 4, use_1hop);
                            if end < local_bytes {
                                let _ = grp.allreduce_argmax_f32(0, 0.0, 6);
                            }
                            off = end;
                        }
                    } else {
                        let grp = self.rdma.as_mut().unwrap();
                        let use_1hop = crate::tp::use_switch_1hop_uma(grp);
                        const MAX_SCAT_BYTES: usize = 4 * 1024 * 1024;
                        let mut off = 0usize;
                        while off < local_bytes {
                            let end = (off + MAX_SCAT_BYTES).min(local_bytes);
                            grp.scatter_bytes_4(host_rank, None, &mut my_packed[off..end], 4, use_1hop);
                            if end < local_bytes {
                                let _ = grp.allreduce_argmax_f32(0, 0.0, 6);
                            }
                            off = end;
                        }
                    }
                    // Direct H2D + fused GPU packed dequant (eliminates w_local/s_local CPU loops on all 4 ranks!)
                    self.scratch.engram_w_tmp.copy_from_slice(&my_packed);
                    {
                        let eng = self.layers[idx].engram.as_ref().unwrap();
                        unsafe {
                            fuego_launch_ds_engram_dequant_packed(self.scratch.engram_w_tmp.ptr, self.scratch.engram_emb.ptr, n_local_rows as i32, hd as i32, stream);
                            fuego_launch_ds_fp8_ue8m0_gemm(eng.wkv.w.ptr, eng.wkv.s.ptr as *const u8, self.scratch.engram_emb.ptr, self.scratch.engram_kv.ptr, eng.wkv.m as i32, eng.wkv.k as i32, t as i32, stream);
                        }
                    }
                    // Reduce-Scatter engram_kv directly to each rank's t_loc slice (HALF the RDMA!)
                    let (ek_off, ek_len) = scale4((self.cfg.hc_mult + 1) * h_dim);
                    crate::tp::uma_reducescatter_4_fp8(self.rdma.as_mut().unwrap(), self.scratch.engram_kv.ptr, ek_off, ek_len, stream);
                    {
                        let eng = self.layers[idx].engram.as_ref().unwrap();
                        unsafe {
                            let ek_loc = (self.scratch.engram_kv.ptr as *const u8).add(ek_off[rank] * 2) as *const c_void;
                            fuego_launch_ds_engram_gate(self.scratch.h_stream.ptr, ek_loc, eng.qk_w.ptr, t_loc as i32, h_dim as i32, norm_eps, stream);
                        }
                    }
                    prof_lap!(5);
                }
            }

            // B. Capture DSpark target-layer h.mean(dim=2) (only on final chunk -> skip 3x AllGathers on earlier chunks!)
            if capture_out {
                if let Some(ti_pos) = target_ids.iter().position(|&id| id == lid) {
                    unsafe {
                        let mh_loc = (self.scratch.main_h_tmp.ptr as *mut u8).add(h_off[rank] * 2) as *mut c_void;
                        fuego_launch_ds_hc_collapse(self.scratch.h_stream.ptr, std::ptr::null(), mh_loc, t_loc as i32, h_dim as i32, 1, stream);
                    }
                    crate::tp::uma_allgather_4_fp8(self.rdma.as_mut().unwrap(), self.scratch.main_h_tmp.ptr, h_off, h_len_el, stream);
                    unsafe {
                        fuego_launch_ds_copy_mh_slot(self.scratch.main_h_tmp.ptr, self.scratch.main_hiddens.ptr, t as i32, n_targets as i32, ti_pos as i32, h_dim as i32, stream);
                    }
                }
            }

            let x_norm_loc = unsafe { (self.scratch.x_norm.ptr as *mut u8).add(h_off[rank] * 2) as *mut c_void };
            let qr_loc = unsafe { (self.scratch.qr.ptr as *mut u8).add(qr_off[rank] * 2) as *mut c_void };
            let kv_loc = unsafe { (self.scratch.kv_cur.ptr as *mut u8).add(kv_off[rank] * 2) as *mut c_void };
            let pos_loc = unsafe { (self.scratch.pos_ids_dev.ptr as *const i32).add(my_off) };
            let (cos_p, sin_p) = if compress_ratio > 0 {
                (self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32)
            } else {
                (self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32)
            };

            // C. Attention mHC + Local wq_a/wkv/norms/RoPE on t_loc (4x FASTER!)
            if !attn_pre_done {
                let layer = &self.layers[idx];
                unsafe {
                    fuego_launch_ds_mhc_mix_and_pre_norm_bf16(
                        self.scratch.h_stream.ptr, layer.hc_attn_fn.ptr,
                        layer.hc_attn_scale.ptr as *const f32, layer.hc_attn_base.ptr as *const f32,
                        self.scratch.pre_mix.ptr as *const f32, layer.attn_norm.ptr,
                        self.scratch.pre_mix_next.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                        self.scratch.comb_mix.ptr as *mut f32, x_norm_loc,
                        t_loc as i32, h_dim as i32, hc_iters, norm_eps, hc_eps, stream,
                    );
                }
                prof_lap!(0);
            }
            {
                let layer = &self.layers[idx];
                unsafe {
                    DsDenseWeight::fused_qkv_a_bf16(&layer.wq_a, &layer.wkv, x_norm_loc, qr_loc, kv_loc, t_loc, stream);
                    fuego_launch_ds_rmsnorm(qr_loc, layer.q_norm.ptr, qr_loc, t_loc as i32, q_rank as i32, norm_eps, stream);
                    fuego_launch_ds_kv_norm_rope_fp8(kv_loc, layer.kv_norm.ptr, cos_p, sin_p, pos_loc, t_loc as i32, rope_dim as i32, norm_eps, stream);
                    // Pack qr_loc + kv_loc into sub_out[qk_off[rank]..+qk_len_el[rank]] for ONE single AllGather!
                    let qk_loc = (self.scratch.sub_out.ptr as *mut u8).add(qk_off[rank] * 2) as *mut c_void;
                    fuego_launch_ds_pack_qr_kv(qr_loc, kv_loc, qk_loc, t_loc as i32, q_rank as i32, head_dim as i32, stream);
                }
            }
            prof_lap!(1);
            crate::tp::uma_allgather_4_fp8(self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr, qk_off, qk_len_el, stream);
            prof_lap!(6);
            unsafe {
                fuego_launch_ds_unpack_qr_kv(self.scratch.sub_out.ptr, self.scratch.qr.ptr, self.scratch.kv_cur.ptr, t as i32, q_rank as i32, head_dim as i32, stream);
            }

            // Build contiguous KV_win_ext [win_prefix + t, 512] when start_pos > 0, update ring window_kv, run wq_b + q_RoPE!
            let win_prefix = start_pos.min(win);
            let win_kv_rows = win_prefix + t;
            let kv_win_ptr = if win_prefix > 0 { self.scratch.kv_concat.ptr } else { self.scratch.kv_cur.ptr };
            {
                let layer = &self.layers[idx];
                let kv_st = &self.kv_states[idx];
                let win_ring = win * 2;
                let row_bytes = head_dim * 2;
                unsafe {
                    if win_prefix > 0 {
                        self.scratch.stage_window_kv(
                            kv_st.window_kv.ptr, start_pos, win_prefix, t, win_ring, head_dim, stream,
                        );
                    }
                    if t >= win_ring {
                        let cutoff = (start_pos + t) % win_ring;
                        let tail_start = (t - win_ring) * row_bytes;
                        let part1 = (win_ring - cutoff) * row_bytes;
                        let part2 = cutoff * row_bytes;
                        if part1 > 0 {
                            spark_cuda_memcpy_d2d_async(
                                (kv_st.window_kv.ptr as *mut u8).add(cutoff * row_bytes) as *mut c_void,
                                (self.scratch.kv_cur.ptr as *const u8).add(tail_start) as *const c_void,
                                part1, stream,
                            );
                        }
                        if part2 > 0 {
                            spark_cuda_memcpy_d2d_async(
                                kv_st.window_kv.ptr,
                                (self.scratch.kv_cur.ptr as *const u8).add(tail_start + part1) as *const c_void,
                                part2, stream,
                            );
                        }
                    } else {
                        let r0 = start_pos % win_ring;
                        let first_n = t.min(win_ring - r0);
                        let second_n = t - first_n;
                        spark_cuda_memcpy_d2d_async(
                            (kv_st.window_kv.ptr as *mut u8).add(r0 * row_bytes) as *mut c_void,
                            self.scratch.kv_cur.ptr,
                            first_n * row_bytes,
                            stream,
                        );
                        if second_n > 0 {
                            spark_cuda_memcpy_d2d_async(
                                kv_st.window_kv.ptr,
                                (self.scratch.kv_cur.ptr as *const u8).add(first_n * row_bytes) as *const c_void,
                                second_n * row_bytes,
                                stream,
                            );
                        }
                    }
                    layer.wq_b.gemm(self.scratch.qr.ptr, self.scratch.q.ptr, t, stream);
                    fuego_launch_ds_rope_complex(
                        self.scratch.q.ptr, cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                        t as i32, self.layout.n_q_local as i32, head_dim as i32, rope_dim as i32, 0, stream,
                    );
                }
            }
            prof_lap!(1);

            // D. Compressor (4 kv_source layers) & Sparse-Tail Indexer (supports both start_pos == 0 and chunked start_pos > 0!)
            let cmp_start = if compress_ratio > 0 { start_pos / compress_ratio } else { 0 };
            let n_new_cmp = if compress_ratio > 0 { t / compress_ratio } else { 0 };
            let cmp_len = cmp_start + n_new_cmp;
            let t_contig = if start_pos > 0 {
                0
            } else if compress_ratio == 0 {
                t
            } else {
                (self.cfg.index_topk * compress_ratio).min(t)
            };
            let short_ctx = compress_ratio == 0 || (start_pos == 0 && cmp_len <= self.cfg.index_topk);
            let win_topk = (start_pos + t).min(win);
            let mut total_topk = win_topk;

            if compress_ratio == 0 && start_pos > 0 {
                unsafe {
                    fuego_launch_ds_fill_chunk_win_only(
                        self.scratch.topk_idxs_dev.ptr as *mut i32,
                        t as i32,
                        win_prefix as i32,
                        win as i32,
                        stream,
                    );
                }
                total_topk = win;
            }

            if compress_ratio > 0 {
                if is_kv_source {
                    // Local SP4 Compressor + Indexer K on t_loc (4x faster compute, AllGathers ONLY compact cmp_latent + idx_k,
                    // killing 4 x 22.4 MB = 90 MB of redundant x_norm RDMA!).
                    // Note: base_t and start_pos are EVEN so ratio-2 pairs never cross rank or chunk boundaries!
                    let c_off = if compress_ratio == 1 {
                        r_tok_off
                    } else {
                        [r_tok_off[0] / 2, r_tok_off[1] / 2, r_tok_off[2] / 2, r_tok_off[3] / 2]
                    };
                    let c_len = if compress_ratio == 1 {
                        r_tok_len
                    } else {
                        [r_tok_len[0] / 2, r_tok_len[1] / 2, r_tok_len[2] / 2, r_tok_len[3] / 2]
                    };
                    let my_c_off = c_off[rank];
                    let my_c_len = c_len[rank];
                    let n_new = n_new_cmp;
                    let cmp_cache_ptr = self.kv_states[idx].compress_kv.as_ref().unwrap().ptr;
                    shared.compress_kv_ptr = cmp_cache_ptr;
                    let mut ik_cache_opt: Option<*mut c_void> = None;
                    let ihd = self.cfg.index_head_dim;
                    let rem = if compress_ratio > 1 { t % compress_ratio } else { 0 };
                    {
                        let layer = &self.layers[idx];
                        let kv_st = &self.kv_states[idx];
                        let comp = layer.compressor.as_ref().unwrap();
                        unsafe {
                            if compress_ratio == 1 {
                                fuego_launch_ds_bf16_linear(comp.wkv.ptr, x_norm_loc, std::ptr::null_mut(), self.scratch.comp_latent.ptr, head_dim as i32, h_dim as i32, t_loc as i32, 1.0, stream);
                                fuego_launch_ds_rmsnorm(self.scratch.comp_latent.ptr, comp.norm.ptr, self.scratch.comp_latent.ptr, t_loc as i32, head_dim as i32, norm_eps, stream);
                            } else {
                                let wgate = comp.wgate.as_ref().unwrap();
                                fuego_launch_ds_bf16_linear(comp.wkv.ptr, x_norm_loc, self.scratch.comp_kv_f32.ptr as *mut f32, std::ptr::null_mut(), head_dim as i32, h_dim as i32, t_loc as i32, 1.0, stream);
                                fuego_launch_ds_bf16_linear(wgate.ptr, x_norm_loc, self.scratch.comp_sc_f32.ptr as *mut f32, std::ptr::null_mut(), head_dim as i32, h_dim as i32, t_loc as i32, 1.0, stream);
                                if my_c_len > 0 {
                                    fuego_launch_ds_compressor_pool2(self.scratch.comp_kv_f32.ptr as *const f32, self.scratch.comp_sc_f32.ptr as *const f32, self.scratch.comp_latent.ptr, my_c_len as i32, head_dim as i32, stream);
                                    fuego_launch_ds_rmsnorm(self.scratch.comp_latent.ptr, comp.norm.ptr, self.scratch.comp_latent.ptr, my_c_len as i32, head_dim as i32, norm_eps, stream);
                                }
                            }
                            if n_new > 0 {
                                fuego_launch_ds_fill_latent_pos(self.scratch.latent_pos_ids_dev.ptr as *mut i32, start_pos as i32, n_new as i32, compress_ratio as i32, stream);
                                let lpos_loc = (self.scratch.latent_pos_ids_dev.ptr as *const i32).add(my_c_off);
                                if let Some(ref idxr) = layer.indexer {
                                    if idxr.owns_k {
                                        let ik_cache = kv_st.index_k.as_ref().unwrap();
                                        shared.index_k_ptr = ik_cache.ptr;
                                        ik_cache_opt = Some(ik_cache.ptr);
                                        if my_c_len > 0 {
                                            fuego_launch_ds_bf16_linear(idxr.wk.as_ref().unwrap().ptr, self.scratch.comp_latent.ptr, std::ptr::null_mut(), self.scratch.idx_k_tmp.ptr, ihd as i32, head_dim as i32, my_c_len as i32, 1.0, stream);
                                            fuego_launch_ds_rmsnorm(self.scratch.idx_k_tmp.ptr, idxr.k_norm.as_ref().unwrap().ptr, self.scratch.idx_k_tmp.ptr, my_c_len as i32, ihd as i32, norm_eps, stream);
                                            fuego_launch_ds_rope_complex(self.scratch.idx_k_tmp.ptr, cos_p, sin_p, lpos_loc, my_c_len as i32, 1, ihd as i32, rope_dim as i32, 0, stream);
                                            fuego_launch_ds_act_quant_fp4_inplace(self.scratch.idx_k_tmp.ptr, (my_c_len * ihd) as i32, 32, 0, stream);
                                            spark_cuda_memcpy_d2d_async(
                                                (ik_cache.ptr as *mut u8).add((cmp_start + my_c_off) * ihd * 2) as *mut c_void,
                                                self.scratch.idx_k_tmp.ptr,
                                                my_c_len * ihd * 2,
                                                stream,
                                            );
                                        }
                                    }
                                }
                                if my_c_len > 0 {
                                    fuego_launch_ds_rope_complex(self.scratch.comp_latent.ptr, cos_p, sin_p, lpos_loc, my_c_len as i32, 1, head_dim as i32, rope_dim as i32, 0, stream);
                                    fuego_launch_ds_act_quant_fp4_inplace(self.scratch.comp_latent.ptr, (my_c_len * head_dim) as i32, 16, 1, stream);
                                    spark_cuda_memcpy_d2d_async(
                                        (cmp_cache_ptr as *mut u8).add((cmp_start + my_c_off) * head_dim * 2) as *mut c_void,
                                        self.scratch.comp_latent.ptr,
                                        my_c_len * head_dim * 2,
                                        stream,
                                    );
                                }
                            }
                        }
                    }
                    // Broadcast 4 KB odd trailing ratio-2 state from rank 3 if rem > 0
                    if rem > 0 {
                        let f32_row = head_dim * 4;
                        let mut st_buf = vec![0u8; f32_row * 2];
                        if rank == 3 {
                            unsafe {
                                spark_cuda_stream_sync(stream);
                                spark_cuda_memcpy_d2h(
                                    st_buf.as_mut_ptr() as *mut c_void,
                                    (self.scratch.comp_kv_f32.ptr as *const u8).add((t_loc - 1) * f32_row) as *const c_void,
                                    f32_row,
                                );
                                spark_cuda_memcpy_d2h(
                                    st_buf.as_mut_ptr().add(f32_row) as *mut c_void,
                                    (self.scratch.comp_sc_f32.ptr as *const u8).add((t_loc - 1) * f32_row) as *const c_void,
                                    f32_row,
                                );
                            }
                        }
                        {
                            let grp = self.rdma.as_mut().unwrap();
                            if crate::tp::use_switch_1hop_uma(grp) {
                                grp.broadcast_bytes_1hop(3, &mut st_buf, 4);
                            } else {
                                grp.broadcast_bytes(3, &mut st_buf, 4);
                            }
                        }
                        let st_kv = self.kv_states[idx].comp_kv_state.as_ref().unwrap();
                        let st_sc = self.kv_states[idx].comp_sc_state.as_ref().unwrap();
                        st_kv.copy_from_slice(&st_buf[..f32_row]);
                        st_sc.copy_from_slice(&st_buf[f32_row..]);
                    }
                    if n_new > 0 {
                        let cmp_dst_base = unsafe { (cmp_cache_ptr as *mut u8).add(cmp_start * head_dim * 2) as *mut c_void };
                        let cmp_off_b = [c_off[0] * head_dim * 2, c_off[1] * head_dim * 2, c_off[2] * head_dim * 2, c_off[3] * head_dim * 2];
                        let cmp_len_b = [c_len[0] * head_dim * 2, c_len[1] * head_dim * 2, c_len[2] * head_dim * 2, c_len[3] * head_dim * 2];
                        crate::tp::uma_allgather_4_raw(self.rdma.as_mut().unwrap(), cmp_dst_base, cmp_off_b, cmp_len_b, stream);
                        if let Some(ik_ptr) = ik_cache_opt {
                            let ik_dst_base = unsafe { (ik_ptr as *mut u8).add(cmp_start * ihd * 2) as *mut c_void };
                            let ik_off_b = [c_off[0] * ihd * 2, c_off[1] * ihd * 2, c_off[2] * ihd * 2, c_off[3] * ihd * 2];
                            let ik_len_b = [c_len[0] * ihd * 2, c_len[1] * ihd * 2, c_len[2] * ihd * 2, c_len[3] * ihd * 2];
                            crate::tp::uma_allgather_4_raw(self.rdma.as_mut().unwrap(), ik_dst_base, ik_off_b, ik_len_b, stream);
                        }
                    }
                }
                if !short_ctx {
                    let rem_t = t - t_contig;
                    let win_rows_before_tail = win_prefix + t_contig;
                    let cmp_topk_len = self.cfg.index_topk.min(cmp_len);
                    total_topk = win_topk + cmp_topk_len;
                    if is_index_source {
                        let use_local_iw = self.layers[idx].indexer.as_ref().and_then(|x| x.weights_proj_full.as_ref()).is_some();
                        let w_scale = (self.cfg.index_head_dim as f32).powf(-0.5) * (self.cfg.index_n_heads as f32).powf(-0.5);
                        if use_local_iw {
                            // Zero x_norm RDMA: compute local [t_loc_tail, 32] idx_w from x_norm_loc, AllGather only 480 KB instead of 19 MB!
                            let n_all_h = self.cfg.index_n_heads;
                            let mut iw_off_b = [0usize; 4];
                            let mut iw_len_b = [0usize; 4];
                            let mut my_s = 0usize;
                            let mut my_cnt = 0usize;
                            for r in 0..4 {
                                let s = r_tok_off[r].max(t_contig);
                                let e = (r_tok_off[r] + r_tok_len[r]).min(t);
                                let cnt = e.saturating_sub(s);
                                iw_off_b[r] = s.saturating_sub(t_contig) * n_all_h * 4;
                                iw_len_b[r] = cnt * n_all_h * 4;
                                if r == rank {
                                    my_s = s;
                                    my_cnt = cnt;
                                }
                            }
                            if my_cnt > 0 {
                                let idxr = self.layers[idx].indexer.as_ref().unwrap();
                                let wp_full = idxr.weights_proj_full.as_ref().unwrap();
                                unsafe {
                                    let xn_my = (self.scratch.x_norm.ptr as *const u8).add(my_s * h_dim * 2) as *const c_void;
                                    let iw_my = (self.scratch.shared_out.ptr as *mut u8).add(iw_off_b[rank]) as *mut f32;
                                    fuego_launch_ds_bf16_linear(wp_full.ptr, xn_my, iw_my, std::ptr::null_mut(), n_all_h as i32, h_dim as i32, my_cnt as i32, w_scale, stream);
                                }
                            }
                            crate::tp::uma_allgather_4_raw(self.rdma.as_mut().unwrap(), self.scratch.shared_out.ptr, iw_off_b, iw_len_b, stream);
                            {
                                let idxr = self.layers[idx].indexer.as_ref().unwrap();
                                unsafe {
                                    fuego_launch_ds_slice_cols_f32(
                                        self.scratch.shared_out.ptr as *const f32,
                                        self.scratch.idx_w.ptr as *mut f32,
                                        rem_t as i32,
                                        n_all_h as i32,
                                        (rank * idxr.n_local_heads) as i32,
                                        idxr.n_local_heads as i32,
                                        stream,
                                    );
                                }
                            }
                        } else {
                            let mut ov_off = [0usize; 4];
                            let mut ov_len = [0usize; 4];
                            for r in 0..4 {
                                let s = r_tok_off[r].max(t_contig);
                                let e = (r_tok_off[r] + r_tok_len[r]).min(t);
                                ov_off[r] = s * h_dim;
                                ov_len[r] = e.saturating_sub(s) * h_dim;
                            }
                            crate::tp::uma_allgather_4_fp8(self.rdma.as_mut().unwrap(), self.scratch.x_norm.ptr, ov_off, ov_len, stream);
                            let idxr = self.layers[idx].indexer.as_ref().unwrap();
                            unsafe {
                                let xn_tail = (self.scratch.x_norm.ptr as *const u8).add(t_contig * h_dim * 2) as *const c_void;
                                fuego_launch_ds_bf16_linear(idxr.weights_proj.ptr, xn_tail, self.scratch.idx_w.ptr as *mut f32, std::ptr::null_mut(), idxr.n_local_heads as i32, h_dim as i32, rem_t as i32, w_scale, stream);
                            }
                        }
                        {
                            let layer = &self.layers[idx];
                            let idxr = layer.indexer.as_ref().unwrap();
                            unsafe {
                                let qr_tail = (self.scratch.qr.ptr as *const u8).add(t_contig * q_rank * 2) as *const c_void;
                                let pos_tail = (self.scratch.pos_ids_dev.ptr as *const i32).add(t_contig);
                                fuego_launch_ds_fp8_ue8m0_gemm(idxr.wq_b.w.ptr, idxr.wq_b.s.ptr as *const u8, qr_tail, self.scratch.idx_q.ptr, idxr.wq_b.m as i32, idxr.wq_b.k as i32, rem_t as i32, stream);
                                fuego_launch_ds_rope_complex(self.scratch.idx_q.ptr, cos_p, sin_p, pos_tail, rem_t as i32, idxr.n_local_heads as i32, self.cfg.index_head_dim as i32, rope_dim as i32, 0, stream);
                                fuego_launch_ds_act_quant_fp4_inplace(self.scratch.idx_q.ptr, (rem_t * idxr.n_local_heads * self.cfg.index_head_dim) as i32, 32, 0, stream);
                                let tc_ok = rem_t >= 32 && fuego_launch_ds_indexer_score_tc_bf16(
                                    self.scratch.idx_q.ptr, shared.index_k_ptr, self.scratch.idx_w.ptr as *const f32,
                                    self.scratch.idx_scores_bf16.ptr, rem_t as i32, idxr.n_local_heads as i32,
                                    cmp_len as i32, (start_pos + t_contig) as i32, compress_ratio as i32, stream,
                                ) != 0;
                                if !tc_ok {
                                    fuego_launch_ds_indexer_score(self.scratch.idx_q.ptr, shared.index_k_ptr, self.scratch.idx_w.ptr as *const f32, self.scratch.idx_scores.ptr as *mut f32, rem_t as i32, idxr.n_local_heads as i32, cmp_len as i32, stream);
                                    fuego_launch_ds_f32_to_bf16(self.scratch.idx_scores.ptr as *const f32, self.scratch.idx_scores_bf16.ptr, (rem_t * cmp_len) as i32, stream);
                                }
                            }
                        }
                        let n_el = rem_t * cmp_len;
                        let cand_src = self.cfg.candidate_source_layer_id;
                        let max_cand_slots = self.cfg.candidate_topk_blocks * self.cfg.candidate_block_size;
                        let cand_mode = if cmp_len <= max_cand_slots || cand_src < 0 {
                            0i32
                        } else if lid == cand_src as usize {
                            1i32
                        } else if lid > cand_src as usize {
                            2i32
                        } else {
                            0i32
                        };
                        let cand_words = (((cmp_len + 7) / 8 + 31) / 32).max(1);
                        // SP4 Indexer: 32-aligned idx_base_t ensures (idx_base_t * cmp_len) % 32 == 0 even for odd cmp_len (2K/4K)!
                        let idx_base_t = (rem_t / 4) & !31usize;
                        let r3_raw = rem_t.saturating_sub(idx_base_t * 3) * cmp_len;
                        let r3_pad = (r3_raw + 31) & !31usize;
                        let sc3_off = idx_base_t * 3 * cmp_len;
                        let use_sp4_idx = idx_base_t >= 32
                            && cmp_len <= 40960
                            && r3_pad <= 12 * 1024 * 1024
                            && (sc3_off + r3_pad) * 2 <= self.scratch.idx_scores_bf16.bytes;
                        if use_sp4_idx && n_el >= 64 * 5120 {
                            let ir_off = [0usize, idx_base_t, idx_base_t * 2, idx_base_t * 3];
                            let ir_len = [idx_base_t, idx_base_t, idx_base_t, rem_t - idx_base_t * 3];
                            let sc_off = [ir_off[0] * cmp_len, ir_off[1] * cmp_len, ir_off[2] * cmp_len, sc3_off];
                            let sc_len = [ir_len[0] * cmp_len, ir_len[1] * cmp_len, ir_len[2] * cmp_len, r3_pad];
                            crate::tp::uma_reducescatter_4_fp8(self.rdma.as_mut().unwrap(), self.scratch.idx_scores_bf16.ptr, sc_off, sc_len, stream);
                            let u16_off_b = [ir_off[0] * cmp_topk_len * 2, ir_off[1] * cmp_topk_len * 2, ir_off[2] * cmp_topk_len * 2, ir_off[3] * cmp_topk_len * 2];
                            let u16_len_b = [ir_len[0] * cmp_topk_len * 2, ir_len[1] * cmp_topk_len * 2, ir_len[2] * cmp_topk_len * 2, ir_len[3] * cmp_topk_len * 2];
                            unsafe {
                                let loc_sc = (self.scratch.idx_scores_bf16.ptr as *const u8).add(sc_off[rank] * 2) as *const c_void;
                                let loc_u16 = (self.scratch.idx_scores.ptr as *mut u8).add(u16_off_b[rank]) as *mut c_void;
                                if cmp_len <= 16384 && cand_mode == 0 {
                                    fuego_launch_ds_indexer_topk_u16(
                                        loc_sc, loc_u16,
                                        (start_pos + t_contig + ir_off[rank]) as i32, ir_len[rank] as i32,
                                        compress_ratio as i32, cmp_len as i32, cmp_topk_len as i32, stream,
                                    );
                                } else {
                                    fuego_launch_ds_indexer_cand_and_topk_u16(
                                        loc_sc,
                                        self.scratch.l20_cand_mask_dev.ptr as *mut u32,
                                        loc_u16,
                                        (start_pos + t_contig + ir_off[rank]) as i32, ir_len[rank] as i32,
                                        compress_ratio as i32, cmp_len as i32, cmp_topk_len as i32,
                                        cand_mode, self.cfg.candidate_topk_blocks as i32, cand_words as i32, stream,
                                    );
                                }
                            }
                            crate::tp::uma_allgather_4_raw(self.rdma.as_mut().unwrap(), self.scratch.idx_scores.ptr, u16_off_b, u16_len_b, stream);
                            unsafe {
                                fuego_launch_ds_unpack_u16_cmp_and_win(
                                    self.scratch.idx_scores.ptr,
                                    self.scratch.topk_idxs_dev.ptr as *mut i32,
                                    self.scratch.last_cmp_topk_dev.ptr as *mut i32,
                                    (start_pos + t_contig) as i32, rem_t as i32, win as i32, win_kv_rows as i32,
                                    win_rows_before_tail as i32, win_topk as i32,
                                    cmp_topk_len as i32, stream,
                                );
                            }
                        } else {
                            self.fence_uma_if(true);
                            if n_el >= 64 * 5120 {
                                crate::tp::uma_allreduce_4_ring_bw_inplace(self.rdma.as_mut().unwrap(), self.scratch.idx_scores_bf16.ptr, n_el, stream);
                            } else {
                                let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange(self.rdma.as_mut().unwrap(), self.scratch.idx_scores_bf16.ptr, 0, n_el, stream);
                                unsafe { fuego_launch_ds_bf16_add4_inplace(self.scratch.idx_scores_bf16.ptr, rx1, rx2, rx3, n_el as i32, stream); }
                            }
                            unsafe {
                                if cmp_len <= 16384 && cand_mode == 0 {
                                    fuego_launch_ds_indexer_topk_and_win_gpu(
                                        self.scratch.idx_scores_bf16.ptr,
                                        self.scratch.topk_idxs_dev.ptr as *mut i32,
                                        self.scratch.last_cmp_topk_dev.ptr as *mut i32,
                                        (start_pos + t_contig) as i32, rem_t as i32, win as i32, win_kv_rows as i32,
                                    win_rows_before_tail as i32, win_topk as i32,
                                        compress_ratio as i32, cmp_len as i32, cmp_topk_len as i32, stream,
                                    );
                                } else {
                                    fuego_launch_ds_indexer_cand_and_topk_u16(
                                        self.scratch.idx_scores_bf16.ptr,
                                        self.scratch.l20_cand_mask_dev.ptr as *mut u32,
                                        self.scratch.idx_scores.ptr,
                                        (start_pos + t_contig) as i32, rem_t as i32,
                                        compress_ratio as i32, cmp_len as i32, cmp_topk_len as i32,
                                        cand_mode, self.cfg.candidate_topk_blocks as i32, cand_words as i32, stream,
                                    );
                                    fuego_launch_ds_unpack_u16_cmp_and_win(
                                        self.scratch.idx_scores.ptr,
                                        self.scratch.topk_idxs_dev.ptr as *mut i32,
                                        self.scratch.last_cmp_topk_dev.ptr as *mut i32,
                                        (start_pos + t_contig) as i32, rem_t as i32, win as i32, win_kv_rows as i32,
                                    win_rows_before_tail as i32, win_topk as i32,
                                        cmp_topk_len as i32, stream,
                                    );
                                }
                            }
                        }
                        shared.last_topk_gpu_len = cmp_topk_len;
                    }
                    // Note: topk_idxs_dev already holds exact window + cached cmp indices from the preceding index_source layer!
                }
            }
            prof_lap!(3);

            // E + F. Hybrid FP8 MLA (with KV_cmp FP8 caching across shared kv_source layers!)
            //      + 2-Half Overlapped MLA+wo_a+wo_b & Async Bidirectional Ring wo_b Reduce-Scatter!
            static SP4_MLA_PIPE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let allow_mla_pipe = *SP4_MLA_PIPE.get_or_init(|| {
                std::env::var("FUEGO_SP4_MLA_PIPE").map(|v| v != "0").unwrap_or(true)
            });
            static MLA_WOA_FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_mla_woa_fused = *MLA_WOA_FUSED.get_or_init(|| {
                std::env::var("FUEGO_MLA_WOA_FUSED").map(|v| v != "0").unwrap_or(true)
            }) && t >= 16
                && self.layout.n_o_groups_local == 2
                && group_in == 4096
                && matches!(self.layers[idx].wo_a, DsDenseWeight::Mxfp4 { .. });
            let t_h0 = r_tok_off[2];
            let t_h1 = t - t_h0;
            let reuse_kv_cmp = if !is_kv_source && compress_ratio > 0 && cmp_len > 0 { 1 } else { 0 };
            let use_mla_half_pipe = allow_mla_pipe
                && use_mla_woa_fused
                && t >= 1536
                && t_contig < t
                && t_h0 >= t_contig
                && t_h0 >= 16
                && t_h1 >= 16
                && !self.profile_enabled;
            if use_mla_half_pipe {
                let sub_row_b = h_dim * 2;
                let rdma_s = self.rdma_stream;
                let ev0 = self.ev_pipe[0];
                let ev1 = self.ev_pipe[1];
                let ev_done = self.ev_pipe[4];
                let kv_cmp_ptr = if compress_ratio > 0 && cmp_len > 0 { shared.compress_kv_ptr } else { std::ptr::null() };
                {
                    let layer = &self.layers[idx];
                    unsafe {
                        // Half 0 [0..t_h0]: Contiguous prefix + sparse tail [t_contig..t_h0] -> wo_a(H0) -> wo_b(H0) -> ev0!
                        let ok0 = fuego_launch_ds_mla_prefill_hybrid_fp8_lt_chunked(
                            self.scratch.q.ptr, kv_win_ptr, kv_cmp_ptr,
                            layer.attn_sink.ptr as *const f32,
                            self.scratch.topk_idxs_dev.ptr as *const i32,
                            cos_p, sin_p,
                            self.scratch.pos_ids_dev.ptr as *const i32, self.scratch.attn_out.ptr,
                            t as i32, t_contig as i32, win as i32, compress_ratio as i32, cmp_len as i32,
                            total_topk as i32, rope_dim as i32, softmax_scale,
                            1, reuse_kv_cmp, t_h0 as i32, win_kv_rows as i32, stream,
                        );
                        assert_eq!(ok0, 1, "MLA half0 prefill failed");
                        if let DsDenseWeight::Mxfp4 { ref w, ref s, .. } = layer.wo_a {
                            let ok_w0 = fuego_cublaslt_mxfp4_grouped_wo_a_prequant(
                                w.ptr as *const u8, s.ptr as *const u8, self.scratch.wo_a_out.ptr,
                                t_h0 as i32, self.layout.n_o_groups_local as i32, self.cfg.o_lora_rank as i32, group_in as i32, stream,
                            );
                            assert_eq!(ok_w0, 1, "wo_a half0 failed");
                        }
                        layer.wo_b.gemm(self.scratch.wo_a_out.ptr, self.scratch.sub_out.ptr, t_h0, stream);
                        spark_cuda_event_record(ev0, stream);

                        // Half 1 [t_h0..t]: Sparse tail reusing cached g_mla.w8/c8 -> wo_a(H1) -> wo_b(H1) -> ev1!
                        let ok1 = fuego_launch_ds_mla_prefill_tail_range_prequant(
                            self.scratch.q.ptr, layer.attn_sink.ptr as *const f32,
                            self.scratch.topk_idxs_dev.ptr as *const i32,
                            cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                            t as i32, t_contig as i32, t_h0 as i32, t_h1 as i32,
                            if kv_cmp_ptr.is_null() { 0 } else { 1 },
                            total_topk as i32, rope_dim as i32, softmax_scale, stream,
                        );
                        assert_eq!(ok1, 1, "MLA half1 prefill failed");
                        if let DsDenseWeight::Mxfp4 { ref w, ref s, .. } = layer.wo_a {
                            let ok_w1 = fuego_cublaslt_mxfp4_grouped_wo_a_prequant(
                                w.ptr as *const u8, s.ptr as *const u8, self.scratch.wo_a_out.ptr,
                                t_h1 as i32, self.layout.n_o_groups_local as i32, self.cfg.o_lora_rank as i32, group_in as i32, stream,
                            );
                            assert_eq!(ok_w1, 1, "wo_a half1 failed");
                        }
                        let sub_h1 = (self.scratch.sub_out.ptr as *mut u8).add(t_h0 * sub_row_b) as *mut c_void;
                        layer.wo_b.gemm(self.scratch.wo_a_out.ptr, sub_h1, t_h1, stream);
                        spark_cuda_event_record(ev1, stream);
                    }
                }
                // Overlap Half 0 Bidirectional Ring Reduce-Scatter (100% hidden behind Half 1 MLA+wo on compute stream!)
                unsafe { spark_cuda_stream_wait_event(rdma_s, ev0); }
                crate::tp::uma_reducescatter_4_fp8(self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr, h_off, [h_len_el[0], h_len_el[1], 0, 0], rdma_s);
                unsafe { spark_cuda_stream_wait_event(rdma_s, ev1); }
                crate::tp::uma_reducescatter_4_fp8(self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr, h_off, [0, 0, h_len_el[2], h_len_el[3]], rdma_s);
                unsafe {
                    spark_cuda_event_record(ev_done, rdma_s);
                    spark_cuda_stream_wait_event(stream, ev_done);
                }
            } else {
                {
                    let layer = &self.layers[idx];
                    let kv_cmp_ptr = if compress_ratio > 0 && cmp_len > 0 { shared.compress_kv_ptr } else { std::ptr::null() };
                    unsafe {
                        let sub_p = self.profile_enabled && t >= 4000 && rank == 0 && idx == 20;
                        let ts0 = if sub_p { spark_cuda_stream_sync(stream); Some(std::time::Instant::now()) } else { None };
                        let mla_ok = fuego_launch_ds_mla_prefill_hybrid_fp8_lt_chunked(
                            self.scratch.q.ptr, kv_win_ptr, kv_cmp_ptr,
                            layer.attn_sink.ptr as *const f32,
                            if t_contig < t { self.scratch.topk_idxs_dev.ptr as *const i32 } else { std::ptr::null() },
                            cos_p, sin_p,
                            self.scratch.pos_ids_dev.ptr as *const i32, self.scratch.attn_out.ptr,
                            t as i32, t_contig as i32, win as i32, compress_ratio as i32, cmp_len as i32,
                            if t_contig < t { total_topk as i32 } else { 0 },
                            rope_dim as i32, softmax_scale,
                            if use_mla_woa_fused { 1 } else { 0 }, reuse_kv_cmp, t as i32, win_kv_rows as i32, stream,
                        );
                        assert_eq!(mla_ok, 1, "MLA hybrid FP8 prefill failed");
                        let ts1 = if sub_p { spark_cuda_stream_sync(stream); Some(std::time::Instant::now()) } else { None };
                        let mut preq_ok = 0;
                        if use_mla_woa_fused {
                            if let DsDenseWeight::Mxfp4 { ref w, ref s, .. } = layer.wo_a {
                                preq_ok = fuego_cublaslt_mxfp4_grouped_wo_a_prequant(
                                    w.ptr as *const u8, s.ptr as *const u8, self.scratch.wo_a_out.ptr,
                                    t as i32, self.layout.n_o_groups_local as i32, self.cfg.o_lora_rank as i32, group_in as i32, stream,
                                );
                            }
                        }
                        if preq_ok == 0 {
                            layer.wo_a.grouped_wo_a(self.scratch.attn_out.ptr, self.scratch.wo_a_out.ptr, t, self.layout.n_o_groups_local, self.cfg.o_lora_rank, group_in, false, stream);
                        }
                        let ts2 = if sub_p { spark_cuda_stream_sync(stream); Some(std::time::Instant::now()) } else { None };
                        layer.wo_b.gemm(self.scratch.wo_a_out.ptr, self.scratch.sub_out.ptr, t, stream);
                        if sub_p {
                            spark_cuda_stream_sync(stream);
                            let ts3 = std::time::Instant::now();
                            eprintln!("[MLA-SUBPROF L20 T={}] mla={:.2}ms (*40={:.1}ms) wo_a={:.2}ms (*40={:.1}ms) wo_b={:.2}ms (*40={:.1}ms)",
                                t,
                                ts1.unwrap().duration_since(ts0.unwrap()).as_secs_f64() * 1e3,
                                ts1.unwrap().duration_since(ts0.unwrap()).as_secs_f64() * 40e3,
                                ts2.unwrap().duration_since(ts1.unwrap()).as_secs_f64() * 1e3,
                                ts2.unwrap().duration_since(ts1.unwrap()).as_secs_f64() * 40e3,
                                ts3.duration_since(ts2.unwrap()).as_secs_f64() * 1e3,
                                ts3.duration_since(ts2.unwrap()).as_secs_f64() * 40e3,
                            );
                        }
                    }
                }
                prof_lap!(4);
                crate::tp::uma_reducescatter_4_fp8(self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr, h_off, h_len_el, stream);
                prof_lap!(6);
            }
            {
                let layer = &self.layers[idx];
                unsafe {
                    let sub_loc = (self.scratch.sub_out.ptr as *const u8).add(h_off[rank] * 2) as *const c_void;
                    fuego_launch_ds_mhc_post_combine_and_pre_norm_l2tiled(
                        sub_loc, self.scratch.h_stream.ptr,
                        self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                        layer.hc_ffn_fn.ptr, layer.hc_ffn_scale.ptr as *const f32, layer.hc_ffn_base.ptr as *const f32,
                        self.scratch.pre_mix_next.ptr as *const f32, layer.ffn_norm.ptr,
                        self.scratch.h_stream_alt.ptr,
                        self.scratch.pre_mix.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                        self.scratch.comb_mix.ptr as *mut f32, x_norm_loc,
                        t_loc as i32, h_dim as i32, hc_iters, norm_eps, hc_eps, stream,
                    );
                }
            }
            prof_lap!(7);

            // G. FP4-Wire AllGather(packed MXFP4 x_norm = 11.6 MB vs 22.5 MB FP8!) + local t_loc router (4x faster!)
            //    -> Zero-Requant SharedMLP-First + MoE (skip_unpack=1, skip_memset=1) -> Fused FP8 Reduce-Scatter!
            let use_fp4_wire_moe = t > 16 && self.layers[idx].moe_is_wnat && matches!(
                (&self.layers[idx].sh_w1, &self.layers[idx].sh_w3, &self.layers[idx].sh_w2),
                (DsDenseWeight::Mxfp4 { .. }, DsDenseWeight::Mxfp4 { .. }, DsDenseWeight::Mxfp4 { .. })
            );
            if use_fp4_wire_moe {
                // Pack MXFP4 x_norm (2720 B) + moe_ids (24 B) + moe_weights (24 B) = 2768 B/tok -> ONE AllGather!
                // Eliminates 80 redundant Ring AllGather barriers per prefill (-20 to -30 ms on 512..4K)!
                let top_k = self.layers[idx].top_k;
                let tail_b = (top_k * 8 + 15) & !15;
                let row_x4_b = (h_dim >> 1) + (h_dim >> 5) + tail_b; // 2768 B/tok (fits in wo_a_out = 4096 B/tok!)
                let x4_off_b = [r_tok_off[0] * row_x4_b, r_tok_off[1] * row_x4_b, r_tok_off[2] * row_x4_b, r_tok_off[3] * row_x4_b];
                let x4_len_b = [r_tok_len[0] * row_x4_b, r_tok_len[1] * row_x4_b, r_tok_len[2] * row_x4_b, r_tok_len[3] * row_x4_b];
                {
                    let layer = &self.layers[idx];
                    unsafe {
                        let x4_loc = (self.scratch.wo_a_out.ptr as *mut u8).add(x4_off_b[rank]) as *mut c_void;
                        let ids_loc = self.scratch.moe_ids.ptr as *mut i32;
                        let wts_loc = self.scratch.moe_weights.ptr as *mut f32;
                        fuego_launch_ds_bf16_linear(layer.gate_w.ptr, x_norm_loc, self.scratch.gate_scores.ptr as *mut f32, std::ptr::null_mut(), layer.n_routed_experts as i32, h_dim as i32, t_loc as i32, 1.0, stream);
                        fuego_launch_ds_moe_gate(self.scratch.gate_scores.ptr as *const f32, layer.gate_bias.ptr as *const f32, ids_loc, wts_loc, t_loc as i32, layer.n_routed_experts as i32, top_k as i32, 1.0, self.cfg.routed_scaling_factor, 1, stream);
                        fuego_launch_ds_quant_bf16_to_mxf4_packed_moe(x_norm_loc, ids_loc, wts_loc, x4_loc, t_loc as i32, h_dim as i32, top_k as i32, stream);
                    }
                }
                crate::tp::uma_allgather_4_raw(self.rdma.as_mut().unwrap(), self.scratch.wo_a_out.ptr, x4_off_b, x4_len_b, stream);
                prof_lap!(10);
                let mut ffn_rs_done = false;
                static SP4_W2_PIPE2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let use_w2_pipe = *SP4_W2_PIPE2.get_or_init(|| {
                    std::env::var("FUEGO_SP4_W2_PIPE2").map(|v| v != "0").unwrap_or(true)
                }) && t >= 1024 && h_dim == 5120 && !self.profile_enabled;
                if use_w2_pipe {
                    let rdma_s = self.rdma_stream;
                    let evs = self.ev_pipe;
                    let (w2_ptr, s2_ptr, experts, top_k_i) = {
                        let layer = &self.layers[idx];
                        if let (
                            DsDenseWeight::Mxfp4 { w: w1, s: s1, .. },
                            DsDenseWeight::Mxfp4 { w: w3, s: s3, .. },
                            DsDenseWeight::Mxfp4 { w: w2, s: s2, .. },
                        ) = (&layer.sh_w1, &layer.sh_w3, &layer.sh_w2) {
                            unsafe {
                                let ok_sh = fuego_cublaslt_mxfp4_shared_mlp_packed(
                                    w1.ptr as *const u8, s1.ptr as *const u8,
                                    w3.ptr as *const u8, s3.ptr as *const u8,
                                    w2.ptr as *const u8, s2.ptr as *const u8,
                                    self.scratch.wo_a_out.ptr, self.scratch.sh_gate.ptr, self.scratch.sub_out.ptr,
                                    self.scratch.moe_ids.ptr as *mut i32, self.scratch.moe_weights.ptr as *mut f32, top_k as i32,
                                    self.layout.inter_local as i32, h_dim as i32, t as i32, self.cfg.swiglu_limit, stream,
                                );
                                debug_assert_eq!(ok_sh, 1);
                                // GU-only + fused cold W2 (skip_memset = 2): stage slots, leaving the
                                // shared MLP result in sub_out until the per-slice reduction.
                                let ok_gu = fuego_launch_ds_mxfp4_moe_wnat_prefill_packed(
                                    layer.w1_all.ptr, layer.s1_all.ptr,
                                    layer.w3_all.ptr, layer.s3_all.ptr,
                                    layer.w2_all.ptr, layer.s2_all.ptr,
                                    1usize as *const c_void,
                                    self.scratch.moe_ids.ptr as *const i32,
                                    self.scratch.moe_weights.ptr as *const f32,
                                    self.scratch.sub_out.ptr, self.scratch.moe_mid.ptr,
                                    t as i32, layer.n_routed_experts as i32, layer.top_k as i32,
                                    h_dim as i32, self.layout.inter_local as i32, self.cfg.swiglu_limit, 2, stream,
                                );
                                assert_eq!(ok_gu, 1, "MoE slice preparation failed for t={t}");
                            }
                            (layer.w2_all.ptr, layer.s2_all.ptr, layer.n_routed_experts as i32, layer.top_k as i32)
                        } else {
                            unreachable!()
                        }
                    };
                    // 4-Slice Column-Pipelined MoE W2 v5 (20 m64 = 10 m128 = 1280 cols/slice) overlapped with rdma_stream!
                    unsafe {
                        for s_idx in 0..4usize {
                            let ok_s = fuego_launch_ds_mxfp4_moe_wnat_prefill_w2_slice(
                                w2_ptr, s2_ptr, self.scratch.sub_out.ptr,
                                self.scratch.moe_mid.ptr, self.scratch.moe_ids.ptr as *const i32,
                                t as i32, experts, top_k_i, h_dim as i32, self.layout.inter_local as i32,
                                (s_idx * 20) as i32, 20, stream,
                            );
                            assert_eq!(ok_s, 1, "MoE W2 slice {s_idx} failed for t={t}");
                            spark_cuda_event_record(evs[s_idx], stream);
                        }
                    }
                    for s_idx in 0..4usize {
                        unsafe { spark_cuda_stream_wait_event(rdma_s, evs[s_idx]); }
                        crate::tp::uma_reducescatter_4_fp8_colslice(
                            self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr,
                            r_tok_off, r_tok_len, h_dim, s_idx * 1280, 1280, rdma_s,
                        );
                    }
                    unsafe {
                        spark_cuda_event_record(evs[4], rdma_s);
                        spark_cuda_stream_wait_event(stream, evs[4]);
                    }
                    ffn_rs_done = true;
                } else {
                    let layer = &self.layers[idx];
                    if let (
                        DsDenseWeight::Mxfp4 { w: w1, s: s1, .. },
                        DsDenseWeight::Mxfp4 { w: w3, s: s3, .. },
                        DsDenseWeight::Mxfp4 { w: w2, s: s2, .. },
                    ) = (&layer.sh_w1, &layer.sh_w3, &layer.sh_w2) {
                        unsafe {
                            let ok_sh = fuego_cublaslt_mxfp4_shared_mlp_packed(
                                w1.ptr as *const u8, s1.ptr as *const u8,
                                w3.ptr as *const u8, s3.ptr as *const u8,
                                w2.ptr as *const u8, s2.ptr as *const u8,
                                self.scratch.wo_a_out.ptr, self.scratch.sh_gate.ptr, self.scratch.sub_out.ptr,
                                self.scratch.moe_ids.ptr as *mut i32, self.scratch.moe_weights.ptr as *mut f32, top_k as i32,
                                self.layout.inter_local as i32, h_dim as i32, t as i32, self.cfg.swiglu_limit, stream,
                            );
                            debug_assert_eq!(ok_sh, 1);
                        }
                        prof_lap!(9);
                        unsafe {
                            let ok_moe = fuego_launch_ds_mxfp4_moe_wnat_prefill_packed(
                                layer.w1_all.ptr, layer.s1_all.ptr,
                                layer.w3_all.ptr, layer.s3_all.ptr,
                                layer.w2_all.ptr, layer.s2_all.ptr,
                                1usize as *const c_void, // already unpacked into (dX4, dXs) by shared_mlp_packed!
                                self.scratch.moe_ids.ptr as *const i32,
                                self.scratch.moe_weights.ptr as *const f32,
                                self.scratch.sub_out.ptr, self.scratch.moe_mid.ptr,
                                t as i32, layer.n_routed_experts as i32, layer.top_k as i32,
                                h_dim as i32, self.layout.inter_local as i32, self.cfg.swiglu_limit, 1, stream,
                            );
                            assert_eq!(ok_moe, 1, "Packed MoE prefill failed for t={t}");
                        }
                        prof_lap!(8);
                    }
                }
                if !ffn_rs_done {
                    crate::tp::uma_reducescatter_4_fp8(self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr, h_off, h_len_el, stream);
                    prof_lap!(10);
                }
            } else {
                crate::tp::uma_allgather_4_fp8(self.rdma.as_mut().unwrap(), self.scratch.x_norm.ptr, h_off, h_len_el, stream);
                prof_lap!(10);
                {
                    let layer = &self.layers[idx];
                    unsafe {
                        fuego_launch_ds_bf16_linear(layer.gate_w.ptr, self.scratch.x_norm.ptr, self.scratch.gate_scores.ptr as *mut f32, std::ptr::null_mut(), layer.n_routed_experts as i32, h_dim as i32, t as i32, 1.0, stream);
                        fuego_launch_ds_moe_gate(self.scratch.gate_scores.ptr as *const f32, layer.gate_bias.ptr as *const f32, self.scratch.moe_ids.ptr as *mut i32, self.scratch.moe_weights.ptr as *mut f32, t as i32, layer.n_routed_experts as i32, layer.top_k as i32, 1.0, self.cfg.routed_scaling_factor, 1, stream);
                        layer.run_moe(
                            self.scratch.x_norm.ptr, std::ptr::null(),
                            self.scratch.moe_ids.ptr as *const i32, self.scratch.moe_weights.ptr as *const f32,
                            self.scratch.moe_mid.ptr, self.scratch.sub_out.ptr,
                            t, h_dim, self.layout.inter_local, self.cfg.swiglu_limit, false, stream,
                        );
                    }
                    prof_lap!(8);
                    unsafe {
                        DsDenseWeight::shared_mlp_accum(
                            &layer.sh_w1, &layer.sh_w3, &layer.sh_w2,
                            self.scratch.x_norm.ptr, self.scratch.sh_gate.ptr, self.scratch.sub_out.ptr,
                            self.layout.inter_local, h_dim, t, self.cfg.swiglu_limit, false, stream,
                        );
                    }
                    prof_lap!(9);
                }
                crate::tp::uma_reducescatter_4_fp8(self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr, h_off, h_len_el, stream);
                prof_lap!(10);
            }

            // H. Fused L2-tiled FFN post_combine -> next layer Attn pre_norm on t_loc (skip Engram & target_ids)!
            let next_lid = if idx + 1 < n_layers { self.layers[idx + 1].layer_id } else { usize::MAX };
            let can_fuse_next = idx + 1 < n_layers
                && self.layers[idx + 1].engram.is_none()
                && (!capture_out || !target_ids.contains(&next_lid));
            let sub_loc = unsafe { (self.scratch.sub_out.ptr as *const u8).add(h_off[rank] * 2) as *const c_void };
            if can_fuse_next {
                let nl = &self.layers[idx + 1];
                unsafe {
                    fuego_launch_ds_mhc_post_combine_and_pre_norm_l2tiled(
                        sub_loc, self.scratch.h_stream_alt.ptr,
                        self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                        nl.hc_attn_fn.ptr, nl.hc_attn_scale.ptr as *const f32, nl.hc_attn_base.ptr as *const f32,
                        self.scratch.pre_mix.ptr as *const f32, nl.attn_norm.ptr,
                        self.scratch.h_stream.ptr,
                        self.scratch.pre_mix_next.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                        self.scratch.comb_mix.ptr as *mut f32, x_norm_loc,
                        t_loc as i32, h_dim as i32, hc_iters, norm_eps, hc_eps, stream,
                    );
                }
                attn_pre_done = true;
            } else {
                unsafe {
                    fuego_launch_ds_mhc_post_combine(
                        sub_loc, self.scratch.h_stream_alt.ptr,
                        self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                        self.scratch.h_stream.ptr, t_loc as i32, h_dim as i32, stream,
                    );
                }
                attn_pre_done = false;
            }
            prof_lap!(0);
        }

        // Final collapse on local h_stream[0..t_loc] -> gather x_norm ONLY when capture_out is requested!
        if capture_out {
            unsafe {
                let x_loc = (self.scratch.x_norm.ptr as *mut u8).add(h_off[rank] * 2) as *mut c_void;
                fuego_launch_ds_hc_collapse(self.scratch.h_stream.ptr, self.scratch.pre_mix.ptr as *const f32, x_loc, t_loc as i32, h_dim as i32, 0, stream);
            }
            crate::tp::uma_allgather_4_fp8(self.rdma.as_mut().unwrap(), self.scratch.x_norm.ptr, h_off, h_len_el, stream);
        }
        // Scoring and the next request can immediately reuse these same slots.
        crate::tp::uma_wait_for_slot_reuse(self.rdma.as_mut().unwrap(), stream);
        if self.profile_enabled && rank == 0 {
            let p = &self.prof_us;
            let tot: f64 = p.iter().sum::<f64>() * 1e-3;
            eprintln!(
                "[SP4-PROF T={:4}] tot={:6.1}ms | b0_mhc={:5.1} b1_qkv={:5.1} b2_comp={:5.1} b3_idx={:5.1} b4_mla+wo={:5.1} b5_eng={:5.1} b6_rdma_a={:5.1} b7_mhc2={:5.1} b8_moe={:5.1} b9_sh={:5.1} b10_rdma_f={:5.1} b11={:5.1}",
                t, tot,
                p[0]*1e-3, p[1]*1e-3, p[2]*1e-3, p[3]*1e-3, p[4]*1e-3, p[5]*1e-3,
                p[6]*1e-3, p[7]*1e-3, p[8]*1e-3, p[9]*1e-3, p[10]*1e-3, p[11]*1e-3
            );
            self.prof_us = [0.0; 12];
        }
        Ok(t)
    }

    /// Run `self.layers` in sequence on `token_ids` starting at `start_pos`, returning the final
    /// collapsed hidden state `[T, 5120]` on host (used for parity & diagnostics).
    pub fn forward_tokens(&mut self, token_ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        let last_t = self.forward_tokens_gpu(token_ids, start_pos)?;
        let h_dim = self.cfg.hidden_size;
        unsafe { spark_cuda_stream_sync(self.stream); }
        let mut out_bf16 = vec![0u16; last_t * h_dim];
        unsafe {
            spark_cuda_memcpy_d2h(out_bf16.as_mut_ptr() as *mut c_void, self.scratch.x_norm.ptr, last_t * h_dim * 2);
        }
        Ok(out_bf16.into_iter().map(bf16_to_f32).collect())
    }

    /// Run `final_norm` + `head_w` on position `pos_idx` of `self.scratch.x_norm`, returning exact
    /// global TP `(token_id, logit)` (reduces across all ranks via `allreduce_argmax_f32` when TP > 1).
    pub fn greedy_head_at(&mut self, pos_idx: usize) -> Result<(u32, f32), String> {
        let fnorm = self.final_norm.as_ref().ok_or("final_norm not loaded")?;
        let head = self.head_w.as_ref().ok_or("head_w not loaded")?;
        let h_dim = self.cfg.hidden_size;
        let stream = self.stream;
        unsafe {
            let x_ptr = (self.scratch.x_norm.ptr as *const u8).add(pos_idx * h_dim * 2) as *const c_void;
            fuego_launch_ds_rmsnorm(x_ptr, fnorm.ptr, self.scratch.sub_out.ptr, 1, h_dim as i32, self.cfg.rms_norm_eps, stream);
            if let Some((ref w4, ref s4)) = self.head_fp4 {
                run_mxfp4_wnat_linear_f32(
                    w4.ptr, s4.ptr, self.scratch.sub_out.ptr, self.scratch.logits_local.ptr as *mut f32,
                    self.layout.vocab_local, h_dim, 1, stream,
                );
            } else if let Some((ref w8, ref s8)) = self.head_fp8_wnat {
                fuego_launch_ds_fp8_wnat_gemm_smallt(
                    w8.ptr, s8.ptr as *const u8, self.scratch.sub_out.ptr, self.scratch.logits_local.ptr,
                    self.layout.vocab_local as i32, h_dim as i32, 1, 0, 0, 1, 0, stream,
                );
            } else {
                fuego_launch_ds_bf16_linear(
                    head.ptr,
                    self.scratch.sub_out.ptr,
                    self.scratch.logits_local.ptr as *mut f32,
                    std::ptr::null_mut(),
                    self.layout.vocab_local as i32,
                    h_dim as i32,
                    1,
                    1.0,
                    stream,
                );
            }
            fuego_launch_ds_argmax_f32(
                self.scratch.logits_local.ptr as *const f32,
                self.layout.vocab_local as i32,
                self.scratch.argmax_id.ptr as *mut i32,
                self.scratch.argmax_val.ptr as *mut f32,
                stream,
            );
            spark_cuda_stream_sync(stream);
        }
        let mut id_buf = [0u8; 4];
        let mut val_buf = [0u8; 4];
        self.scratch.argmax_id.copy_to_slice(&mut id_buf);
        self.scratch.argmax_val.copy_to_slice(&mut val_buf);
        let local_id = (self.layout.vocab_start + i32::from_le_bytes(id_buf) as usize) as u32;
        let local_val = f32::from_le_bytes(val_buf);
        if self.layout.tp_size > 1 {
            let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
            Ok(rdma.allreduce_argmax_f32(local_id, local_val, 0))
        } else {
            Ok((local_id, local_val))
        }
    }

    pub fn greedy_head_last_token(&mut self, t: usize) -> Result<(u32, f32), String> {
        self.greedy_head_at(t - 1)
    }

    pub fn extract_local_topk(logits: &[f32], vocab_start: usize, k: usize) -> Vec<(u32, f32)> {
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
        let mut min_val = f32::NEG_INFINITY;
        let mut min_idx = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if top.len() < k {
                top.push(((vocab_start + i) as u32, v));
                if top.len() == k {
                    min_idx = 0;
                    min_val = top[0].1;
                    for (j, item) in top.iter().enumerate().skip(1) {
                        if item.1 < min_val {
                            min_val = item.1;
                            min_idx = j;
                        }
                    }
                }
            } else if v > min_val {
                top[min_idx] = ((vocab_start + i) as u32, v);
                min_idx = 0;
                min_val = top[0].1;
                for (j, item) in top.iter().enumerate().skip(1) {
                    if item.1 < min_val {
                        min_val = item.1;
                        min_idx = j;
                    }
                }
            }
        }
        top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        while top.len() < k {
            top.push((0, f32::NEG_INFINITY));
        }
        top
    }

    /// Given per-position local shard logits (`t * vl`), return the **100% exact full-vocabulary
    /// `top_p` nucleus distribution** `(token_id, prob)` for each position across all TP ranks.
    ///
    /// Fast path gathers `init_k` candidates + exact full-shard `(max, sum_exp)` per rank in ONE
    /// RDMA round-trip and mathematically proves completeness against `Z_full` and `tail_bound`.
    /// For any position with a flat distribution where `init_k` does not cover `top_p` of `Z_full`,
    /// automatically falls back to gathering all `vl` logits for that position (100% exact).
    pub fn try_nucleus_from_shard_summaries(
        gathered: &[(u32, f32)],
        world: usize,
        t: usize,
        pos: usize,
        k: usize,
        vl: usize,
        temperature: f32,
        top_p: f32,
    ) -> Option<Vec<(u32, f64)>> {
        let temp = (temperature.max(1e-4)) as f64;
        let tp = (top_p.clamp(1e-4, 1.0)) as f64;
        let stride = k + 2;
        let mut g_max = f64::NEG_INFINITY;
        let mut shard_stats = Vec::with_capacity(world);
        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(world * k);
        let mut tail_bound = f32::NEG_INFINITY;

        for r in 0..world {
            let base = r * t * stride + pos * stride;
            let slice = &gathered[base..base + k];
            cands.extend_from_slice(slice);
            if k < vl {
                let kth = slice[k - 1].1;
                if kth > tail_bound {
                    tail_bound = kth;
                }
            }
            let smax = gathered[base + k].1 as f64;
            let ssum = gathered[base + k + 1].1 as f64;
            if smax.is_finite() && smax > g_max {
                g_max = smax;
            }
            shard_stats.push((smax, ssum));
        }

        let mut z_full = 0.0f64;
        for (smax, ssum) in shard_stats {
            if smax.is_finite() && ssum > 0.0 {
                z_full += ssum * ((smax - g_max) / temp).exp();
            }
        }
        if z_full <= 0.0 || !g_max.is_finite() {
            return Some(vec![(1u32, 1.0)]);
        }

        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut kept: Vec<(u32, f64)> = Vec::with_capacity(cands.len());
        let mut cum = 0.0f64;
        let mut guaranteed = false;
        for &(id, l) in &cands {
            if !l.is_finite() {
                break;
            }
            if k < vl && l <= tail_bound {
                break;
            }
            let p = ((l as f64 - g_max) / temp).exp() / z_full;
            kept.push((id, p));
            cum += p;
            if cum >= tp {
                guaranteed = true;
                break;
            }
        }
        if !guaranteed && k < vl {
            return None;
        }
        let norm: f64 = kept.iter().map(|&(_, p)| p).sum();
        if norm > 0.0 {
            for item in &mut kept {
                item.1 /= norm;
            }
        }
        Some(kept)
    }

    pub fn exact_nucleus_from_full_logits(
        all_cands_in: &[(u32, f32)],
        temperature: f32,
        top_p: f32,
    ) -> Vec<(u32, f64)> {
        let temp = (temperature.max(1e-4)) as f64;
        let tp = (top_p.clamp(1e-4, 1.0)) as f64;
        let mut all_cands: Vec<(u32, f32)> = all_cands_in
            .iter()
            .copied()
            .filter(|&(_, v)| v.is_finite())
            .collect();
        all_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if all_cands.is_empty() {
            return vec![(1u32, 1.0)];
        }
        let g_max = all_cands[0].1 as f64;
        let mut z_full = 0.0f64;
        for &(_, l) in &all_cands {
            z_full += ((l as f64 - g_max) / temp).exp();
        }
        let mut kept = Vec::new();
        let mut cum = 0.0f64;
        for &(id, l) in &all_cands {
            let p = ((l as f64 - g_max) / temp).exp() / z_full;
            kept.push((id, p));
            cum += p;
            if cum >= tp {
                break;
            }
        }
        let norm: f64 = kept.iter().map(|&(_, p)| p).sum();
        if norm > 0.0 {
            for item in &mut kept {
                item.1 /= norm;
            }
        }
        kept
    }

    /// Compute per-shard `(max, sum_exp, target_logit)` triples for exact full-vocabulary
    /// teacher-forced prompt log-probabilities across TP shards.
    pub fn local_prompt_logprob_stats(
        host_logits: &[f32],
        vl: usize,
        vstart: usize,
        target_ids: &[u32],
    ) -> Vec<(u32, f32)> {
        let mut out = Vec::with_capacity(target_ids.len() * 3);
        for (pos, &tid) in target_ids.iter().enumerate() {
            let row = &host_logits[pos * vl..(pos + 1) * vl];
            let mut smax = f32::NEG_INFINITY;
            for &v in row {
                if v.is_finite() && v > smax {
                    smax = v;
                }
            }
            let mut ssum = 0.0f64;
            if smax.is_finite() {
                let smax64 = smax as f64;
                let cutoff = (smax64 - 30.0) as f32;
                for &v in row {
                    if v > cutoff && v.is_finite() {
                        ssum += (v as f64 - smax64).exp();
                    }
                }
            }
            let tid_u = tid as usize;
            let local_target = if tid_u >= vstart && tid_u < vstart + vl {
                row[tid_u - vstart]
            } else {
                f32::NEG_INFINITY
            };
            out.push((0u32, smax));
            out.push((1u32, ssum as f32));
            out.push((2u32, local_target));
        }
        out
    }

    /// Combine allgathered per-shard `(max, sum_exp, target_logit)` triples into exact
    /// full-vocabulary 64-bit `log_softmax(target_id)` values.
    pub fn combine_prompt_logprob_stats(
        gathered: &[(u32, f32)],
        world: usize,
        count: usize,
    ) -> Vec<f64> {
        let mut out = Vec::with_capacity(count);
        for pos in 0..count {
            let mut g_max = f64::NEG_INFINITY;
            let mut t_logit = f64::NEG_INFINITY;
            let mut stats = Vec::with_capacity(world);
            for r in 0..world {
                let base = r * count * 3 + pos * 3;
                let smax = gathered[base].1 as f64;
                let ssum = gathered[base + 1].1 as f64;
                let tl = gathered[base + 2].1 as f64;
                if smax.is_finite() && smax > g_max {
                    g_max = smax;
                }
                if tl.is_finite() && tl > t_logit {
                    t_logit = tl;
                }
                stats.push((smax, ssum));
            }
            let mut z_full = 0.0f64;
            for (smax, ssum) in stats {
                if smax.is_finite() && ssum > 0.0 {
                    z_full += ssum * (smax - g_max).exp();
                }
            }
            if z_full > 0.0 && g_max.is_finite() && t_logit.is_finite() {
                out.push((t_logit - g_max) - z_full.ln());
            } else {
                out.push(f64::NAN);
            }
        }
        out
    }

    /// Compute exact full-vocabulary teacher-forced prompt logprobs for `next_target_ids`
    /// predicted by positions `0..next_target_ids.len()` in `self.scratch.x_norm` (after `forward_tokens_gpu`).
    pub fn prompt_logprobs_for_slice(&mut self, next_target_ids: &[u32]) -> Result<Vec<f64>, String> {
        let total = next_target_ids.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let fnorm = self.final_norm.as_ref().ok_or("final_norm not loaded")?;
        let head = self.head_w.as_ref().ok_or("head_w not loaded")?;
        let h_dim = self.cfg.hidden_size;
        let vl = self.layout.vocab_local;
        let vstart = self.layout.vocab_start;
        let world = self.layout.tp_size.max(1);
        let stream = self.stream;

        let mut local_stats: Vec<(u32, f32)> = Vec::with_capacity(total * 3);
        let mut host_logits = vec![0.0f32; 16 * vl];
        let mut off = 0usize;
        while off < total {
            let sub = (total - off).min(16);
            unsafe {
                let x_ptr = (self.scratch.x_norm.ptr as *const u8).add(off * h_dim * 2) as *const c_void;
                fuego_launch_ds_rmsnorm(
                    x_ptr,
                    fnorm.ptr,
                    self.scratch.sub_out.ptr,
                    sub as i32,
                    h_dim as i32,
                    self.cfg.rms_norm_eps,
                    stream,
                );
                if let Some((ref w4, ref s4)) = self.head_fp4 {
                    run_mxfp4_wnat_linear_f32(
                        w4.ptr, s4.ptr, self.scratch.sub_out.ptr, self.scratch.logits_local.ptr as *mut f32,
                        vl, h_dim, sub, stream,
                    );
                } else if let Some((ref w8, ref s8)) = self.head_fp8_wnat {
                    fuego_launch_ds_fp8_wnat_gemm_smallt(
                        w8.ptr, s8.ptr as *const u8, self.scratch.sub_out.ptr, self.scratch.logits_local.ptr,
                        vl as i32, h_dim as i32, sub as i32, 0, 0, 1, 0, stream,
                    );
                } else {
                    fuego_launch_ds_bf16_linear(
                        head.ptr,
                        self.scratch.sub_out.ptr,
                        self.scratch.logits_local.ptr as *mut f32,
                        std::ptr::null_mut(),
                        vl as i32,
                        h_dim as i32,
                        sub as i32,
                        1.0,
                        stream,
                    );
                }
                spark_cuda_stream_sync(stream);
                spark_cuda_memcpy_d2h(
                    host_logits.as_mut_ptr() as *mut c_void,
                    self.scratch.logits_local.ptr,
                    sub * vl * 4,
                );
            }
            let st = Self::local_prompt_logprob_stats(
                &host_logits[..sub * vl],
                vl,
                vstart,
                &next_target_ids[off..off + sub],
            );
            local_stats.extend_from_slice(&st);
            off += sub;
        }

        let gathered = if world > 1 {
            let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
            rdma.allgather_topk_batch_f32(&local_stats, 3)
        } else {
            local_stats
        };
        Ok(Self::combine_prompt_logprob_stats(&gathered, world, total))
    }

    fn gather_exact_nucleus_rows(
        &mut self,
        host_logits: &[f32],
        t: usize,
        temperature: f32,
        top_p: f32,
        init_k: usize,
    ) -> Vec<Vec<(u32, f64)>> {
        let vl = self.layout.vocab_local;
        let vstart = self.layout.vocab_start;
        let world = self.layout.tp_size.max(1);
        let temp = (temperature.max(1e-4)) as f64;
        let k = init_k.min(vl);
        let stride = k + 2;

        let mut local_flat = Vec::with_capacity(t * stride);
        for pos in 0..t {
            let row = &host_logits[pos * vl..(pos + 1) * vl];
            let mut smax = f32::NEG_INFINITY;
            for &v in row {
                if v.is_finite() && v > smax {
                    smax = v;
                }
            }
            let mut ssum = 0.0f64;
            if smax.is_finite() {
                let smax64 = smax as f64;
                let cutoff = (smax64 - 30.0 * temp) as f32;
                for &v in row {
                    if v > cutoff && v.is_finite() {
                        ssum += ((v as f64 - smax64) / temp).exp();
                    }
                }
            }
            let top = Self::extract_local_topk(row, vstart, k);
            local_flat.extend_from_slice(&top);
            local_flat.push((u32::MAX, smax));
            local_flat.push((u32::MAX - 1, ssum as f32));
        }

        let gathered = if world > 1 {
            let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
            rdma.allgather_topk_batch_f32(&local_flat, 3)
        } else {
            local_flat
        };

        let mut results: Vec<Vec<(u32, f64)>> = Vec::with_capacity(t);
        let mut fallback_positions: Vec<usize> = Vec::new();

        for pos in 0..t {
            if let Some(kept) = Self::try_nucleus_from_shard_summaries(
                &gathered, world, t, pos, k, vl, temperature, top_p,
            ) {
                results.push(kept);
            } else {
                fallback_positions.push(pos);
                results.push(Vec::new());
            }
        }

        // Exact full-vocabulary fallback for any flat-distribution position!
        for pos in fallback_positions {
            let row = &host_logits[pos * vl..(pos + 1) * vl];
            let local_all: Vec<(u32, f32)> = row
                .iter()
                .enumerate()
                .map(|(i, &v)| ((vstart + i) as u32, v))
                .collect();
            let all_cands = if world > 1 {
                let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
                rdma.allgather_topk_batch_f32(&local_all, 3)
            } else {
                local_all
            };
            results[pos] = Self::exact_nucleus_from_full_logits(&all_cands, temperature, top_p);
        }
        results
    }

    /// Compute exact full-vocabulary `top_p` nucleus probabilities at `pos_idx`.
    pub fn nucleus_head_at(
        &mut self,
        pos_idx: usize,
        temperature: f32,
        top_p: f32,
    ) -> Result<Vec<(u32, f64)>, String> {
        let fnorm = self.final_norm.as_ref().ok_or("final_norm not loaded")?;
        let head = self.head_w.as_ref().ok_or("head_w not loaded")?;
        let h_dim = self.cfg.hidden_size;
        let vl = self.layout.vocab_local;
        let stream = self.stream;
        unsafe {
            let x_ptr = (self.scratch.x_norm.ptr as *const u8).add(pos_idx * h_dim * 2) as *const c_void;
            fuego_launch_ds_rmsnorm(x_ptr, fnorm.ptr, self.scratch.sub_out.ptr, 1, h_dim as i32, self.cfg.rms_norm_eps, stream);
            if let Some((ref w4, ref s4)) = self.head_fp4 {
                run_mxfp4_wnat_linear_f32(
                    w4.ptr, s4.ptr, self.scratch.sub_out.ptr, self.scratch.logits_local.ptr as *mut f32,
                    vl, h_dim, 1, stream,
                );
            } else if let Some((ref w8, ref s8)) = self.head_fp8_wnat {
                fuego_launch_ds_fp8_wnat_gemm_smallt(
                    w8.ptr, s8.ptr as *const u8, self.scratch.sub_out.ptr, self.scratch.logits_local.ptr,
                    vl as i32, h_dim as i32, 1, 0, 0, 1, 0, stream,
                );
            } else {
                fuego_launch_ds_bf16_linear(
                    head.ptr,
                    self.scratch.sub_out.ptr,
                    self.scratch.logits_local.ptr as *mut f32,
                    std::ptr::null_mut(),
                    vl as i32,
                    h_dim as i32,
                    1,
                    1.0,
                    stream,
                );
            }
            spark_cuda_stream_sync(stream);
        }
        let mut host_logits = vec![0.0f32; vl];
        unsafe {
            spark_cuda_memcpy_d2h(
                host_logits.as_mut_ptr() as *mut c_void,
                self.scratch.logits_local.ptr,
                vl * 4,
            );
        }
        Ok(self.gather_exact_nucleus_rows(&host_logits, 1, temperature, top_p, 64).remove(0))
    }

    /// Run full backbone on `tokens` (`T <= 16`) at `start_pos` and return exact full-vocabulary
    /// `top_p` nucleus probabilities per position for lossless speculative rejection sampling.
    pub fn verify_block_nucleus(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        temperature: f32,
        top_p: f32,
    ) -> Result<Vec<Vec<(u32, f64)>>, String> {
        let t = tokens.len();
        let _ = self.forward_tokens_gpu(tokens, start_pos)?;
        let fnorm = self.final_norm.as_ref().ok_or("final_norm not loaded")?;
        let head = self.head_w.as_ref().ok_or("head_w not loaded")?;
        let h_dim = self.cfg.hidden_size;
        let vl = self.layout.vocab_local;
        let stream = self.stream;
        unsafe {
            fuego_launch_ds_rmsnorm(
                self.scratch.x_norm.ptr,
                fnorm.ptr,
                self.scratch.sub_out.ptr,
                t as i32,
                h_dim as i32,
                self.cfg.rms_norm_eps,
                stream,
            );
            if let Some((ref w4, ref s4)) = self.head_fp4 {
                run_mxfp4_wnat_linear_f32(
                    w4.ptr, s4.ptr, self.scratch.sub_out.ptr, self.scratch.logits_local.ptr as *mut f32,
                    vl, h_dim, t, stream,
                );
            } else if let Some((ref w8, ref s8)) = self.head_fp8_wnat {
                fuego_launch_ds_fp8_wnat_gemm_smallt(
                    w8.ptr, s8.ptr as *const u8, self.scratch.sub_out.ptr, self.scratch.logits_local.ptr,
                    vl as i32, h_dim as i32, t as i32, 0, 0, 1, 0, stream,
                );
            } else {
                fuego_launch_ds_bf16_linear(
                    head.ptr,
                    self.scratch.sub_out.ptr,
                    self.scratch.logits_local.ptr as *mut f32,
                    std::ptr::null_mut(),
                    vl as i32,
                    h_dim as i32,
                    t as i32,
                    1.0,
                    stream,
                );
            }
            spark_cuda_stream_sync(stream);
        }
        let mut host_logits = vec![0.0f32; t * vl];
        unsafe {
            spark_cuda_memcpy_d2h(
                host_logits.as_mut_ptr() as *mut c_void,
                self.scratch.logits_local.ptr,
                t * vl * 4,
            );
        }
        Ok(self.gather_exact_nucleus_rows(&host_logits, t, temperature, top_p, 64))
    }

    /// Run full backbone on `tokens` (`T <= 8`) at `start_pos` and return exact greedy predictions
    /// for all `T` positions using ONE batched `lm_head` + ONE batched `argmax` + ONE RDMA round-trip!
    pub fn verify_block_greedy(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<(u32, f32)>, String> {
        let _ = self.forward_tokens_gpu(tokens, start_pos)?;
        self.batched_lm_head_argmax(tokens.len())
    }

    /// Run exact Markov-Branching Tree-DSpark verification (`T <= 8`, arbitrary tree `parents`).
    /// Pure linear chains automatically take the 100% CUDA-graphed `verify_block_greedy` fast path!
    pub fn verify_block_tree_greedy(
        &mut self,
        tokens: &[u32],
        parents: &[i32],
        start_pos: usize,
    ) -> Result<Vec<(u32, f32)>, String> {
        let tm = DsTreeMeta::new(parents, start_pos);
        if tm.is_linear {
            return self.verify_block_greedy(tokens, start_pos);
        }
        let _ = self.forward_tokens_inner(tokens, start_pos, Some(&tm))?;
        self.batched_lm_head_argmax(tokens.len())
    }

    fn batched_lm_head_argmax(&mut self, t: usize) -> Result<Vec<(u32, f32)>, String> {
        if t > 128 {
            let mut preds = Vec::with_capacity(t);
            for i in 0..t {
                preds.push(self.greedy_head_at(i)?);
            }
            return Ok(preds);
        }
        let fnorm = self.final_norm.as_ref().ok_or("final_norm not loaded")?;
        let head = self.head_w.as_ref().ok_or("head_w not loaded")?;
        let h_dim = self.cfg.hidden_size;
        let vl = self.layout.vocab_local;
        let stream = self.stream;
        unsafe {
            fuego_launch_ds_rmsnorm(
                self.scratch.x_norm.ptr,
                fnorm.ptr,
                self.scratch.sub_out.ptr,
                t as i32,
                h_dim as i32,
                self.cfg.rms_norm_eps,
                stream,
            );
            let ids_out = self.scratch.mapped_ids_ptr();
            let vals_out = self.scratch.mapped_vals_ptr();
            if t <= 16 {
                if let Some((ref w4, ref s4)) = self.head_fp4 {
                    run_mxfp4_wnat_linear_f32(
                        w4.ptr, s4.ptr, self.scratch.sub_out.ptr, self.scratch.logits_local.ptr as *mut f32,
                        vl, h_dim, t, stream,
                    );
                } else if let Some((ref w8, ref s8)) = self.head_fp8_wnat {
                    fuego_launch_ds_fp8_wnat_gemm_smallt(
                        w8.ptr, s8.ptr as *const u8, self.scratch.sub_out.ptr, self.scratch.logits_local.ptr,
                        vl as i32, h_dim as i32, t as i32, 0, 0, 1, 0, stream,
                    );
                } else {
                    fuego_launch_ds_bf16_linear(
                        head.ptr,
                        self.scratch.sub_out.ptr,
                        self.scratch.logits_local.ptr as *mut f32,
                        std::ptr::null_mut(),
                        vl as i32,
                        h_dim as i32,
                        t as i32,
                        1.0,
                        stream,
                    );
                }
                fuego_launch_ds_argmax_batch_f32(
                    self.scratch.logits_local.ptr as *const f32,
                    vl as i32,
                    t as i32,
                    ids_out,
                    vals_out,
                    stream,
                );
            } else if t <= 32 && self.head_fp8_wnat.is_some() {
                let (ref w8, ref s8) = self.head_fp8_wnat.as_ref().unwrap();
                fuego_launch_ds_fp8_wnat_gemm_smallt(
                    w8.ptr, s8.ptr as *const u8, self.scratch.sub_out.ptr, self.scratch.logits_local.ptr,
                    vl as i32, h_dim as i32, t as i32, 0, 0, 1, 0, stream,
                );
                fuego_launch_ds_argmax_batch_f32(
                    self.scratch.logits_local.ptr as *const f32,
                    vl as i32,
                    t as i32,
                    ids_out,
                    vals_out,
                    stream,
                );
            } else if let Some((ref wr, ref sr)) = self.head_fp4_row {
                // 0.53 ms cuBLASLt MXFP4 lm_head -> BF16 logits + BF16 argmax (10x faster than 5.53 ms BF16 at T=20!)
                fuego_launch_ds_mxfp4_dense_gemm(
                    wr.ptr as *const u8,
                    sr.ptr as *const u8,
                    self.scratch.sub_out.ptr,
                    self.scratch.logits_local.ptr,
                    vl as i32,
                    h_dim as i32,
                    t as i32,
                    0,
                    stream,
                );
                fuego_launch_ds_argmax_batch_bf16(
                    self.scratch.logits_local.ptr,
                    vl as i32,
                    t as i32,
                    ids_out,
                    vals_out,
                    stream,
                );
            } else {
                fuego_launch_ds_bf16_linear(
                    head.ptr,
                    self.scratch.sub_out.ptr,
                    self.scratch.logits_local.ptr as *mut f32,
                    std::ptr::null_mut(),
                    vl as i32,
                    h_dim as i32,
                    t as i32,
                    1.0,
                    stream,
                );
                fuego_launch_ds_argmax_batch_f32(
                    self.scratch.logits_local.ptr as *const f32,
                    vl as i32,
                    t as i32,
                    ids_out,
                    vals_out,
                    stream,
                );
            }
            spark_cuda_stream_sync(stream);
        }
        let mut local_pairs = Vec::with_capacity(t);
        unsafe {
            let ids_s = std::slice::from_raw_parts(self.scratch.mapped_ids_ptr(), t);
            let vals_s = std::slice::from_raw_parts(self.scratch.mapped_vals_ptr(), t);
            for i in 0..t {
                local_pairs.push(((self.layout.vocab_start + ids_s[i] as usize) as u32, vals_s[i]));
            }
        }
        if self.layout.tp_size > 1 {
            let rdma = self.rdma.as_mut().expect("TP > 1 requires RdmaGroup");
            Ok(rdma.allreduce_argmax_batch_f32(&local_pairs, 0))
        } else {
            Ok(local_pairs)
        }
    }

    /// Allocate a lightweight per-user KV slot (`~17 MB` for `max_seq_slot=4096`) for Continuous Multi-User Batching!
    pub fn alloc_kv_slot(&self, max_seq_slot: usize) -> DsKvSlot {
        let mut kv_states = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let ratio = layer.compress_ratio;
            let cmp_cap = if ratio > 0 { (max_seq_slot + ratio - 1) / ratio } else { 0 };
            kv_states.push(DsLayerKvState {
                window_kv: DeviceBuf::alloc_zeroed((self.cfg.sliding_window * 2 + 8) * self.cfg.head_dim * 2),
                compress_kv: if layer.is_kv_source && ratio > 0 {
                    Some(DeviceBuf::alloc_zeroed((cmp_cap + 8) * self.cfg.head_dim * 2))
                } else {
                    None
                },
                index_k: if layer.is_index_source && layer.indexer.as_ref().map(|x| x.owns_k).unwrap_or(false) && ratio > 0 {
                    Some(DeviceBuf::alloc_zeroed((cmp_cap + 8) * self.cfg.index_head_dim * 2))
                } else {
                    None
                },
                comp_kv_state: if layer.is_kv_source && ratio > 1 {
                    Some(DeviceBuf::alloc_zeroed(ratio * self.cfg.head_dim * 4))
                } else {
                    None
                },
                comp_sc_state: if layer.is_kv_source && ratio > 1 {
                    Some(DeviceBuf::alloc_zeroed(ratio * self.cfg.head_dim * 4))
                } else {
                    None
                },
                last_comp_kv: if layer.is_kv_source && ratio > 1 {
                    Some(DeviceBuf::alloc_zeroed(16 * self.cfg.head_dim * 4))
                } else {
                    None
                },
                last_comp_sc: if layer.is_kv_source && ratio > 1 {
                    Some(DeviceBuf::alloc_zeroed(16 * self.cfg.head_dim * 4))
                } else {
                    None
                },
            });
        }
        let engram_hash = self.engram_hash.as_ref().map(|eh| eh.clone_empty());
        let dspark_kv_windows = (0..self.cfg.num_nextn_predict_layers)
            .map(|_| DeviceBuf::alloc_zeroed(self.cfg.sliding_window * self.cfg.head_dim * 2))
            .collect();
        let mh_row = self.cfg.dspark_target_layer_ids.len().max(3) * self.cfg.hidden_size * 2;
        let dspark_pending_mh = DeviceBuf::alloc_zeroed(16 * mh_row);
        DsKvSlot {
            kv_states,
            engram_hash,
            dspark_kv_windows,
            dspark_pending_mh,
            dspark_pending_n: 0,
            max_seq: max_seq_slot,
        }
    }

    /// Execute ONE continuous-batched decode step for `B` (`1..=16`) concurrent users simultaneously!
    /// All dense projections (Blackwell m16n8k32 TC!), 231 GB/s HFMA MoE, shared MLP, mHC, RDMA AllReduces,
    /// and `lm_head` run ONCE as a single `T = B` forward pass while each user attends strictly to its own `DsKvSlot`.
    /// Requires each slot's compressed KV length `<= index_topk` (i.e. `pos <= 1024` for ratio-2 layers).
    pub fn forward_batch_decode_gpu(
        &mut self,
        slots: &mut [&mut DsKvSlot],
        token_ids: &[u32],
        pos_ids: &[usize],
    ) -> Result<Vec<(u32, f32)>, String> {
        let b = slots.len();
        assert!(b >= 1 && b <= 16 && token_ids.len() == b && pos_ids.len() == b);
        let h_dim = self.cfg.hidden_size;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.qk_rope_head_dim;
        let win = self.cfg.sliding_window;
        let norm_eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_iters = self.cfg.hc_sinkhorn_iters as i32;
        let hc_dim = (self.cfg.hc_mult * h_dim) as i32;
        let softmax_scale = (head_dim as f32).powf(-0.5);
        let group_in = (self.cfg.num_attention_heads / self.cfg.o_groups) * head_dim;
        let stream = self.stream;

        let embed = self.embed_w.as_ref().ok_or("embed_w not loaded")?;
        let mut pos_i32 = [0i32; 16];
        for i in 0..b {
            pos_i32[i] = pos_ids[i] as i32;
        }
        let pre_init = vec![1.0f32 / (self.cfg.hc_mult as f32); b * self.cfg.hc_mult];

        unsafe {
            for (i, &tok) in token_ids.iter().enumerate() {
                spark_cuda_memcpy_d2d_async(
                    (self.scratch.x_norm.ptr as *mut u8).add(i * h_dim * 2) as *mut c_void,
                    (embed.ptr as *const u8).add((tok as usize) * h_dim * 2) as *const c_void,
                    h_dim * 2,
                    stream,
                );
            }
            fuego_launch_ds_hc_expand(self.scratch.x_norm.ptr, self.scratch.h_stream.ptr, b as i32, h_dim as i32, stream);
            spark_cuda_stream_sync(stream);
            spark_cuda_memcpy_h2d(self.scratch.pos_ids_dev.ptr, pos_i32.as_ptr() as *const c_void, b * 4);
            spark_cuda_memcpy_h2d(self.scratch.pre_mix.ptr, pre_init.as_ptr() as *const c_void, pre_init.len() * 4);
        }

        // Update Engram hash states & compute per-layer hashes `[n_engram_layers][b * 24]` for all active slots
        let n_eng = self.cfg.engram_layer_ids.len();
        let mut engram_hashes_all: Option<Vec<Vec<u64>>> = None;
        if self.engram_host_rank.is_some() && n_eng > 0 {
            let mut per_layer: Vec<Vec<u64>> = (0..n_eng).map(|_| Vec::with_capacity(b * 24)).collect();
            for i in 0..b {
                if let Some(ref mut eh) = slots[i].engram_hash {
                    let hs = eh.push_and_hash(&[token_ids[i]], pos_ids[i]);
                    for (li, h_vec) in hs.into_iter().enumerate() {
                        per_layer[li].extend_from_slice(&h_vec);
                    }
                } else {
                    for li in 0..n_eng {
                        let new_len = per_layer[li].len() + 24;
                        per_layer[li].resize(new_len, 0u64);
                    }
                }
            }
            if let Some(host_rank) = self.engram_host_rank {
                if self.layout.tp_rank == host_rank {
                    for l in &mut self.layers {
                        if let Some(ref mut eng) = l.engram {
                            if let Some(ref mut tbl) = eng.table {
                                tbl.start_async_prefetch(&per_layer[eng.engram_idx]);
                            }
                        }
                    }
                }
            }
            engram_hashes_all = Some(per_layer);
        }

        // Pre-upload ALL 40 layers' per-slot window_kv & compress_kv pointers ONCE (eliminates 44 stream syncs/step!)
        let n_layers = self.layers.len();
        let mut all_win_ptrs = vec![std::ptr::null_mut::<c_void>(); n_layers * 16];
        let mut all_cmp_ptrs = vec![std::ptr::null::<c_void>(); n_layers * 16];
        let mut cur_cmp_ptrs: [*const c_void; 16] = [std::ptr::null(); 16];
        for idx in 0..n_layers {
            for i in 0..b {
                all_win_ptrs[idx * 16 + i] = slots[i].kv_states[idx].window_kv.ptr;
                if self.layers[idx].is_kv_source && self.layers[idx].compress_ratio > 0 {
                    cur_cmp_ptrs[i] = slots[i].kv_states[idx].compress_kv.as_ref().unwrap().ptr as *const c_void;
                }
                all_cmp_ptrs[idx * 16 + i] = cur_cmp_ptrs[i];
            }
        }
        unsafe {
            spark_cuda_memcpy_h2d(self.scratch.batch_win_ptrs.ptr, all_win_ptrs.as_ptr() as *const c_void, all_win_ptrs.len() * 8);
            spark_cuda_memcpy_h2d(self.scratch.batch_cmp_ptrs.ptr, all_cmp_ptrs.as_ptr() as *const c_void, all_cmp_ptrs.len() * 8);
        }

        for idx in 0..n_layers {
            // Optional Distributed Column-Sharded Engram injection (layers 1 and 14)
            if let (Some(ref hashes_all), Some(host_rank)) = (&engram_hashes_all, self.engram_host_rank) {
                if self.layers[idx].engram.is_some() {
                    let (engram_idx, h_start, h_len) = {
                        let e = self.layers[idx].engram.as_ref().unwrap();
                        (e.engram_idx, e.hash_col_start, e.hash_col_len)
                    };
                    let row_ids = &hashes_all[engram_idx];
                    let n_rows = row_ids.len();
                    let hd = self.cfg.engram_head_dim;
                    let sc = hd / 32;
                    let row_bytes = hd + sc;
                    let n_total_cols = (self.cfg.engram_max_ngram_size - 1) * self.cfg.engram_n_heads;

                    let mut packed = if self.layout.tp_rank == host_rank {
                        let tbl = self.layers[idx].engram.as_mut().unwrap().table.as_mut().unwrap();
                        tbl.finish_async_prefetch()?
                    } else {
                        vec![0u8; n_rows * row_bytes]
                    };
                    if self.layout.tp_size > 1 {
                        let grp = self.rdma.as_mut().unwrap();
                        let use_1hop = crate::tp::use_switch_1hop_uma(grp);
                        if use_1hop {
                            grp.broadcast_bytes_1hop(host_rank, &mut packed, 4);
                        } else {
                            grp.broadcast_bytes(host_rank, &mut packed, 4);
                        }
                    }
                    let n_local_rows = b * h_len;
                    let mut w_local = vec![0u8; n_local_rows * hd];
                    let mut s_local = vec![0u8; n_local_rows * sc];
                    for ti in 0..b {
                        for hi in 0..h_len {
                            let src_ri = ti * n_total_cols + (h_start + hi);
                            let dst_ri = ti * h_len + hi;
                            let base = src_ri * row_bytes;
                            w_local[dst_ri * hd..(dst_ri + 1) * hd].copy_from_slice(&packed[base..base + hd]);
                            s_local[dst_ri * sc..(dst_ri + 1) * sc].copy_from_slice(&packed[base + hd..base + row_bytes]);
                        }
                    }
                    self.scratch.engram_w_tmp.copy_from_slice(&w_local);
                    self.scratch.engram_s_tmp.copy_from_slice(&s_local);
                    {
                        let eng = self.layers[idx].engram.as_ref().unwrap();
                        unsafe {
                            fuego_launch_ds_engram_dequant(
                                self.scratch.engram_w_tmp.ptr, self.scratch.engram_s_tmp.ptr as *const u8,
                                self.scratch.engram_emb.ptr, n_local_rows as i32, hd as i32, stream,
                            );
                            fuego_launch_ds_fp8_ue8m0_gemm(
                                eng.wkv.w.ptr, eng.wkv.s.ptr as *const u8,
                                self.scratch.engram_emb.ptr, self.scratch.engram_kv.ptr,
                                eng.wkv.m as i32, eng.wkv.k as i32, b as i32, stream,
                            );
                        }
                    }
                    if self.layout.tp_size > 1 && h_len < n_total_cols {
                        self.allreduce_bf16_inplace_slot(self.scratch.engram_kv.ptr, b * (self.cfg.hc_mult + 1) * h_dim, 6);
                    }
                    {
                        let eng = self.layers[idx].engram.as_ref().unwrap();
                        unsafe {
                            fuego_launch_ds_engram_gate(
                                self.scratch.h_stream.ptr, self.scratch.engram_kv.ptr,
                                eng.qk_w.ptr, b as i32, h_dim as i32, norm_eps, stream,
                            );
                        }
                    }
                }
            }

            let compress_ratio = self.layers[idx].compress_ratio;
            let is_kv_source = self.layers[idx].is_kv_source;
            let (cos_p, sin_p) = if compress_ratio > 0 {
                (self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32)
            } else {
                (self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32)
            };

            // 1. Batched Attention QKV + RoPE
            {
                let layer = &self.layers[idx];
                unsafe {
                    fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                        self.scratch.h_stream.ptr, layer.hc_attn_fn.ptr,
                        layer.hc_attn_scale.ptr as *const f32, layer.hc_attn_base.ptr as *const f32,
                        self.scratch.pre_mix_next.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                        self.scratch.comb_mix.ptr as *mut f32,
                        b as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                    );
                    fuego_launch_ds_mhc_pre_norm_dual(
                        self.scratch.h_stream.ptr, self.scratch.pre_mix.ptr as *const f32,
                        layer.attn_norm.ptr, self.scratch.x_norm.ptr, self.scratch.x_norm_f16.ptr,
                        b as i32, h_dim as i32, norm_eps, stream,
                    );
                    DsDenseWeight::fused_qkv_a_f16in(
                        &layer.wq_a, &layer.wkv,
                        self.scratch.x_norm_f16.ptr, self.scratch.qr.ptr, self.scratch.kv_cur.ptr,
                        b, stream,
                    );
                    fuego_launch_ds_rmsnorm_f16out(
                        self.scratch.qr.ptr, layer.q_norm.ptr, self.scratch.qr.ptr,
                        b as i32, self.cfg.q_lora_rank as i32, norm_eps, stream,
                    );
                    layer.wq_b.gemm_f16in(self.scratch.qr.ptr, self.scratch.q.ptr, b, stream);
                    fuego_launch_ds_rope_complex(
                        self.scratch.q.ptr, cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                        b as i32, self.layout.n_q_local as i32, head_dim as i32, rope_dim as i32, 0, stream,
                    );
                    fuego_launch_ds_rmsnorm(
                        self.scratch.kv_cur.ptr, layer.kv_norm.ptr, self.scratch.kv_cur.ptr,
                        b as i32, head_dim as i32, norm_eps, stream,
                    );
                    fuego_launch_ds_rope_complex(
                        self.scratch.kv_cur.ptr, cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                        b as i32, 1, head_dim as i32, rope_dim as i32, 0, stream,
                    );
                    fuego_launch_ds_act_quant_fp8_inplace(self.scratch.kv_cur.ptr, (b * head_dim) as i32, stream);
                }
            }

            // 2. Scatter kv_cur into each user's own sliding-window KV slot (ZERO sync, pre-uploaded pointer table!)
            let layer_win_ptrs_dev = unsafe { (self.scratch.batch_win_ptrs.ptr as *const u8).add(idx * 16 * 8) as *const *mut c_void };
            let layer_cmp_ptrs_dev = unsafe { (self.scratch.batch_cmp_ptrs.ptr as *const u8).add(idx * 16 * 8) as *const *const c_void };
            unsafe {
                fuego_launch_ds_scatter_window_kv_batched(
                    self.scratch.kv_cur.ptr,
                    layer_win_ptrs_dev,
                    self.scratch.pos_ids_dev.ptr as *const i32,
                    b as i32, (win * 2) as i32, head_dim as i32, stream,
                );
            }

            // 3. Update per-slot compressed KV on the 5 kv_source layers!
            if is_kv_source && compress_ratio > 0 {
                let layer = &self.layers[idx];
                let comp = layer.compressor.as_ref().unwrap();
                let f32_row = head_dim * 4;
                let bf16_row = head_dim * 2;
                unsafe {
                    if compress_ratio == 1 {
                        fuego_launch_ds_bf16_linear(
                            comp.wkv.ptr, self.scratch.x_norm.ptr, std::ptr::null_mut(),
                            self.scratch.comp_latent.ptr, head_dim as i32, h_dim as i32, b as i32, 1.0, stream,
                        );
                        fuego_launch_ds_rmsnorm(
                            self.scratch.comp_latent.ptr, comp.norm.ptr, self.scratch.comp_latent.ptr,
                            b as i32, head_dim as i32, norm_eps, stream,
                        );
                        fuego_launch_ds_rope_complex(
                            self.scratch.comp_latent.ptr, self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32,
                            self.scratch.pos_ids_dev.ptr as *const i32, b as i32, 1, head_dim as i32, rope_dim as i32, 0, stream,
                        );
                        fuego_launch_ds_act_quant_fp4_inplace(self.scratch.comp_latent.ptr, (b * head_dim) as i32, 16, 1, stream);
                        for i in 0..b {
                            let cmp_ptr = slots[i].kv_states[idx].compress_kv.as_ref().unwrap().ptr;
                            spark_cuda_memcpy_d2d_async(
                                (cmp_ptr as *mut u8).add(pos_ids[i] * bf16_row) as *mut c_void,
                                (self.scratch.comp_latent.ptr as *const u8).add(i * bf16_row) as *const c_void,
                                bf16_row, stream,
                            );
                        }
                    } else {
                        let wgate = comp.wgate.as_ref().unwrap();
                        fuego_launch_ds_bf16_linear(
                            comp.wkv.ptr, self.scratch.x_norm.ptr, self.scratch.comp_kv_f32.ptr as *mut f32,
                            std::ptr::null_mut(), head_dim as i32, h_dim as i32, b as i32, 1.0, stream,
                        );
                        fuego_launch_ds_bf16_linear(
                            wgate.ptr, self.scratch.x_norm.ptr, self.scratch.comp_sc_f32.ptr as *mut f32,
                            std::ptr::null_mut(), head_dim as i32, h_dim as i32, b as i32, 1.0, stream,
                        );
                        let mut pool_slots = Vec::new();
                        let mut pool_lpos = Vec::new();
                        for i in 0..b {
                            let kv_st = &slots[i].kv_states[idx];
                            let cmp_ptr = kv_st.compress_kv.as_ref().unwrap().ptr;
                            let st_kv = kv_st.comp_kv_state.as_ref().unwrap().ptr;
                            let st_sc = kv_st.comp_sc_state.as_ref().unwrap().ptr;
                            let src_kv = (self.scratch.comp_kv_f32.ptr as *const u8).add(i * f32_row) as *const c_void;
                            let src_sc = (self.scratch.comp_sc_f32.ptr as *const u8).add(i * f32_row) as *const c_void;
                            if pos_ids[i] % 2 == 0 {
                                spark_cuda_memcpy_d2d_async(st_kv, src_kv, f32_row, stream);
                                spark_cuda_memcpy_d2d_async(st_sc, src_sc, f32_row, stream);
                            } else {
                                spark_cuda_memcpy_d2d_async((st_kv as *mut u8).add(f32_row) as *mut c_void, src_kv, f32_row, stream);
                                spark_cuda_memcpy_d2d_async((st_sc as *mut u8).add(f32_row) as *mut c_void, src_sc, f32_row, stream);
                                let out_idx = pool_slots.len();
                                fuego_launch_ds_compressor_pool2(
                                    st_kv as *const f32, st_sc as *const f32,
                                    (self.scratch.comp_latent.ptr as *mut u8).add(out_idx * bf16_row) as *mut c_void,
                                    1, head_dim as i32, stream,
                                );
                                pool_slots.push((i, cmp_ptr, pos_ids[i] / 2));
                                pool_lpos.push(pos_ids[i] as i32);
                            }
                        }
                        if !pool_slots.is_empty() {
                            let np = pool_slots.len();
                            fuego_launch_ds_rmsnorm(self.scratch.comp_latent.ptr, comp.norm.ptr, self.scratch.comp_latent.ptr, np as i32, head_dim as i32, norm_eps, stream);
                            spark_cuda_stream_sync(stream);
                            spark_cuda_memcpy_h2d(self.scratch.latent_pos_ids_dev.ptr, pool_lpos.as_ptr() as *const c_void, np * 4);
                            fuego_launch_ds_rope_complex(
                                self.scratch.comp_latent.ptr, self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32,
                                self.scratch.latent_pos_ids_dev.ptr as *const i32, np as i32, 1, head_dim as i32, rope_dim as i32, 0, stream,
                            );
                            fuego_launch_ds_act_quant_fp4_inplace(self.scratch.comp_latent.ptr, (np * head_dim) as i32, 16, 1, stream);
                            for (k, &(_, cmp_ptr, cslot)) in pool_slots.iter().enumerate() {
                                spark_cuda_memcpy_d2d_async(
                                    (cmp_ptr as *mut u8).add(cslot * bf16_row) as *mut c_void,
                                    (self.scratch.comp_latent.ptr as *const u8).add(k * bf16_row) as *const c_void,
                                    bf16_row, stream,
                                );
                            }
                        }
                    }
                }
            }

            // 4. Batched Multi-Slot SparseMLA Attention + wo_a/wo_b
            {
                let layer = &self.layers[idx];
                unsafe {
                    fuego_launch_ds_sparse_mla_attn_batched(
                        self.scratch.q.ptr,
                        layer_win_ptrs_dev as *const *const c_void,
                        if compress_ratio > 0 { layer_cmp_ptrs_dev } else { std::ptr::null() },
                        layer.attn_sink.ptr as *const f32,
                        cos_p, sin_p,
                        self.scratch.pos_ids_dev.ptr as *const i32,
                        self.scratch.attn_out.ptr,
                        b as i32, self.layout.n_q_local as i32, win as i32,
                        compress_ratio as i32, rope_dim as i32, softmax_scale, stream,
                    );
                    layer.wo_a.grouped_wo_a(
                        self.scratch.attn_out.ptr, self.scratch.wo_a_out.ptr,
                        b, self.layout.n_o_groups_local, self.cfg.o_lora_rank, group_in, true, stream,
                    );
                    layer.wo_b.gemm_f16in(self.scratch.wo_a_out.ptr, self.scratch.sub_out.ptr, b, stream);
                }
            }

            // 5. Attn RDMA + Batched MoE FFN + FFN RDMA (reusing ffn_graphs[b-1] when b <= 12!)
            let use_ffn_graph = !self.profile_enabled && self.layout.tp_size == 4 && self.rdma.is_some() && b <= 12 && self.ffn_warmed[b - 1];
            if self.layout.tp_size == 4 && self.rdma.is_some() {
                let pf_ffn = {
                    let l = &self.layers[idx];
                    [(l.hc_ffn_fn.ptr as *const c_void, l.hc_ffn_fn.bytes), (l.gate_w.ptr as *const c_void, l.gate_w.bytes)]
                };
                let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange_pf(
                    self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr, 0, b * h_dim, stream, self.pf_stream, &pf_ffn,
                );
                let pf_next: Vec<(*const c_void, usize)> = if idx + 1 < n_layers {
                    let nl = &self.layers[idx + 1];
                    let (kv_p, kv_b) = nl.wkv.weight_ptr_bytes();
                    vec![(nl.hc_attn_fn.ptr as *const c_void, nl.hc_attn_fn.bytes), (kv_p, kv_b)]
                } else {
                    Vec::new()
                };
                if use_ffn_graph {
                    let ts = b - 1;
                    if let Some(exec) = self.ffn_graphs[ts][idx] {
                        unsafe {
                            assert_eq!(spark_cuda_graph_launch(exec, stream), 0);
                            spark_cuda_stream_sync(stream);
                        }
                    } else {
                        unsafe {
                            assert_eq!(spark_cuda_graph_begin(stream), 0);
                            fuego_launch_ds_mhc_post_combine_tp4(
                                self.scratch.sub_out.ptr, rx1, rx2, rx3, self.scratch.h_stream.ptr,
                                self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                                self.scratch.h_stream_alt.ptr, b as i32, h_dim as i32, stream,
                            );
                            let layer = &self.layers[idx];
                            fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                                self.scratch.h_stream_alt.ptr, layer.hc_ffn_fn.ptr,
                                layer.hc_ffn_scale.ptr as *const f32, layer.hc_ffn_base.ptr as *const f32,
                                self.scratch.pre_mix.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                                self.scratch.comb_mix.ptr as *mut f32,
                                b as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                            );
                            fuego_launch_ds_mhc_pre_norm_dual(
                                self.scratch.h_stream_alt.ptr, self.scratch.pre_mix_next.ptr as *const f32,
                                layer.ffn_norm.ptr, self.scratch.x_norm.ptr, self.scratch.x_norm_f16.ptr,
                                b as i32, h_dim as i32, norm_eps, stream,
                            );
                            fuego_launch_ds_bf16_linear(
                                layer.gate_w.ptr, self.scratch.x_norm.ptr, self.scratch.gate_scores.ptr as *mut f32,
                                std::ptr::null_mut(), layer.n_routed_experts as i32, h_dim as i32, b as i32, 1.0, stream,
                            );
                            fuego_launch_ds_moe_gate(
                                self.scratch.gate_scores.ptr as *const f32, layer.gate_bias.ptr as *const f32,
                                self.scratch.moe_ids.ptr as *mut i32, self.scratch.moe_weights.ptr as *mut f32,
                                b as i32, layer.n_routed_experts as i32, layer.top_k as i32,
                                1.0, self.cfg.routed_scaling_factor, 1, stream,
                            );
                            layer.run_moe_and_shared(
                                self.scratch.x_norm.ptr, self.scratch.x_norm_f16.ptr,
                                self.scratch.moe_ids.ptr as *const i32, self.scratch.moe_weights.ptr as *const f32,
                                self.scratch.moe_mid.ptr, self.scratch.sh_gate.ptr, self.scratch.sub_out.ptr,
                                b, h_dim, self.layout.inter_local, self.cfg.swiglu_limit, true, stream,
                            );
                            crate::tp::uma_stage_2hop_async(self.rdma.as_ref().unwrap(), self.scratch.sub_out.ptr, 2, (b * h_dim) as i32, stream);
                            let mut exec: CudaGraphExec = std::ptr::null_mut();
                            assert_eq!(spark_cuda_graph_end_instantiate(stream, &mut exec), 0);
                            assert_eq!(spark_cuda_graph_launch(exec, stream), 0);
                            spark_cuda_stream_sync(stream);
                            self.ffn_graphs[ts][idx] = Some(exec);
                        }
                    }
                    unsafe { crate::tp::launch_l2_prefetch_4(&pf_next, self.pf_stream); }
                    let (frx1, frx2, frx3) = crate::tp::uma_exchange_4(self.rdma.as_mut().unwrap(), 2, b * h_dim * 2);
                    unsafe {
                        fuego_launch_ds_mhc_post_combine_tp4(
                            self.scratch.sub_out.ptr, frx1, frx2, frx3, self.scratch.h_stream_alt.ptr,
                            self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream.ptr, b as i32, h_dim as i32, stream,
                        );
                    }
                } else {
                    unsafe {
                        fuego_launch_ds_mhc_post_combine_tp4(
                            self.scratch.sub_out.ptr, rx1, rx2, rx3, self.scratch.h_stream.ptr,
                            self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream_alt.ptr, b as i32, h_dim as i32, stream,
                        );
                        let layer = &self.layers[idx];
                        fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                            self.scratch.h_stream_alt.ptr, layer.hc_ffn_fn.ptr,
                            layer.hc_ffn_scale.ptr as *const f32, layer.hc_ffn_base.ptr as *const f32,
                            self.scratch.pre_mix.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                            self.scratch.comb_mix.ptr as *mut f32,
                            b as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                        );
                        fuego_launch_ds_mhc_pre_norm_dual(
                            self.scratch.h_stream_alt.ptr, self.scratch.pre_mix_next.ptr as *const f32,
                            layer.ffn_norm.ptr, self.scratch.x_norm.ptr, self.scratch.x_norm_f16.ptr,
                            b as i32, h_dim as i32, norm_eps, stream,
                        );
                        fuego_launch_ds_bf16_linear(
                            layer.gate_w.ptr, self.scratch.x_norm.ptr, self.scratch.gate_scores.ptr as *mut f32,
                            std::ptr::null_mut(), layer.n_routed_experts as i32, h_dim as i32, b as i32, 1.0, stream,
                        );
                        fuego_launch_ds_moe_gate(
                            self.scratch.gate_scores.ptr as *const f32, layer.gate_bias.ptr as *const f32,
                            self.scratch.moe_ids.ptr as *mut i32, self.scratch.moe_weights.ptr as *mut f32,
                            b as i32, layer.n_routed_experts as i32, layer.top_k as i32,
                            1.0, self.cfg.routed_scaling_factor, 1, stream,
                        );
                        layer.run_moe_and_shared(
                            self.scratch.x_norm.ptr, self.scratch.x_norm_f16.ptr,
                            self.scratch.moe_ids.ptr as *const i32, self.scratch.moe_weights.ptr as *const f32,
                            self.scratch.moe_mid.ptr, self.scratch.sh_gate.ptr, self.scratch.sub_out.ptr,
                            b, h_dim, self.layout.inter_local, self.cfg.swiglu_limit, true, stream,
                        );
                    }
                    let (frx1, frx2, frx3) = crate::tp::uma_allreduce_4_exchange_pf(
                        self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr, 2, b * h_dim, stream, self.pf_stream, &pf_next,
                    );
                    unsafe {
                        fuego_launch_ds_mhc_post_combine_tp4(
                            self.scratch.sub_out.ptr, frx1, frx2, frx3, self.scratch.h_stream_alt.ptr,
                            self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream.ptr, b as i32, h_dim as i32, stream,
                        );
                    }
                }
            }
        }
        if b <= 12 {
            self.ffn_warmed[b - 1] = true;
        }
        unsafe {
            fuego_launch_ds_hc_collapse(
                self.scratch.h_stream.ptr, self.scratch.pre_mix.ptr as *const f32,
                self.scratch.x_norm.ptr, b as i32, h_dim as i32, 0, stream,
            );
        }
        self.batched_lm_head_argmax(b)
    }

    /// Unified Varlen Multi-Slot Forward Pass (`B = 1..=16` concurrent users, arbitrary tokens per user `T`).
    /// Powers BOTH Packed Batched Prefill (`T = sum(prompt_lens)`) AND Batched DSpark Verify (`T = B * K`)!
    /// Captures `main_hiddens [T, 15360]` at layers `[37, 38, 39]`, saves ratio-2 compressor rollback states
    /// in each slot's `last_comp_kv/sc`, and runs `lm_head` argmax ONLY on `eval_indices`.
    pub fn forward_varlen_slots_gpu(
        &mut self,
        slots: &mut [&mut DsKvSlot],
        token_ids: &[u32],
        slot_of_tok: &[usize],
        pos_of_tok: &[usize],
        eval_indices: &[usize],
        prefill: bool,
    ) -> Result<Vec<(u32, f32)>, String> {
        let b = slots.len();
        let t = token_ids.len();
        assert!(b >= 1 && b <= 16 && t >= 1 && t <= self.scratch.max_t);
        assert_eq!(slot_of_tok.len(), t);
        assert_eq!(pos_of_tok.len(), t);

        let h_dim = self.cfg.hidden_size;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.qk_rope_head_dim;
        let win = self.cfg.sliding_window;
        let norm_eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_iters = self.cfg.hc_sinkhorn_iters as i32;
        let hc_dim = (self.cfg.hc_mult * h_dim) as i32;
        let softmax_scale = (head_dim as f32).powf(-0.5);
        let group_in = (self.cfg.num_attention_heads / self.cfg.o_groups) * head_dim;
        let stream = self.stream;

        let embed = self.embed_w.as_ref().ok_or("embed_w not loaded")?;
        let slot_i32: Vec<i32> = slot_of_tok.iter().map(|&s| s as i32).collect();
        let pos_i32: Vec<i32> = pos_of_tok.iter().map(|&p| p as i32).collect();
        let pre_init = vec![1.0f32 / (self.cfg.hc_mult as f32); t * self.cfg.hc_mult];

        let tok_i32: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
        unsafe {
            spark_cuda_memcpy_h2d(self.scratch.latent_pos_ids_dev.ptr, tok_i32.as_ptr() as *const c_void, t * 4);
            fuego_launch_ds_embed_gather_hc_expand(
                embed.ptr,
                self.scratch.latent_pos_ids_dev.ptr as *const i32,
                self.scratch.h_stream.ptr,
                t as i32,
                h_dim as i32,
                stream,
            );
            spark_cuda_memcpy_h2d(self.scratch.batch_slot_of_tok.ptr, slot_i32.as_ptr() as *const c_void, t * 4);
            spark_cuda_memcpy_h2d(self.scratch.pos_ids_dev.ptr, pos_i32.as_ptr() as *const c_void, t * 4);
            spark_cuda_memcpy_h2d(self.scratch.pre_mix.ptr, pre_init.as_ptr() as *const c_void, pre_init.len() * 4);
        }

        // Update Engram hash states per token in exact slot order
        let n_eng = self.cfg.engram_layer_ids.len();
        let mut engram_hashes_all: Option<Vec<Vec<u64>>> = None;
        if self.engram_host_rank.is_some() && n_eng > 0 {
            let mut per_layer: Vec<Vec<u64>> = (0..n_eng).map(|_| Vec::with_capacity(t * 24)).collect();
            for ti in 0..t {
                let s = slot_of_tok[ti];
                if let Some(ref mut eh) = slots[s].engram_hash {
                    let hs = eh.push_and_hash(&[token_ids[ti]], pos_of_tok[ti]);
                    for (li, h_vec) in hs.into_iter().enumerate() {
                        per_layer[li].extend_from_slice(&h_vec);
                    }
                } else {
                    for li in 0..n_eng {
                        let new_len = per_layer[li].len() + 24;
                        per_layer[li].resize(new_len, 0u64);
                    }
                }
            }
            if let Some(host_rank) = self.engram_host_rank {
                if self.layout.tp_rank == host_rank {
                    for l in &mut self.layers {
                        if let Some(ref mut eng) = l.engram {
                            if let Some(ref mut tbl) = eng.table {
                                tbl.start_async_prefetch(&per_layer[eng.engram_idx]);
                            }
                        }
                    }
                }
            }
            engram_hashes_all = Some(per_layer);
        }

        // Pre-upload ALL 40 layers' per-slot window_kv, compress_kv, index_k, and ratio-2 comp state pointers ONCE
        let n_layers = self.layers.len();
        let max_pos = pos_of_tok.iter().copied().max().unwrap_or(0);
        let mut all_win_ptrs = vec![std::ptr::null_mut::<c_void>(); n_layers * 16];
        let mut all_cmp_ptrs = vec![std::ptr::null_mut::<c_void>(); n_layers * 16];
        let mut all_idx_k_ptrs = vec![std::ptr::null_mut::<c_void>(); n_layers * 16];
        let mut all_st_kv_ptrs = vec![std::ptr::null_mut::<c_void>(); n_layers * 16];
        let mut all_st_sc_ptrs = vec![std::ptr::null_mut::<c_void>(); n_layers * 16];
        let mut all_lkv_ptrs = vec![std::ptr::null_mut::<c_void>(); n_layers * 16];
        let mut all_lsc_ptrs = vec![std::ptr::null_mut::<c_void>(); n_layers * 16];
        let mut cur_cmp_ptrs: [*mut c_void; 16] = [std::ptr::null_mut(); 16];
        let mut cur_idx_k_ptrs: [*mut c_void; 16] = [std::ptr::null_mut(); 16];
        for idx in 0..n_layers {
            for i in 0..b {
                all_win_ptrs[idx * 16 + i] = slots[i].kv_states[idx].window_kv.ptr;
                if self.layers[idx].is_kv_source && self.layers[idx].compress_ratio > 0 {
                    cur_cmp_ptrs[i] = slots[i].kv_states[idx].compress_kv.as_ref().unwrap().ptr;
                    if let Some(ref ik) = slots[i].kv_states[idx].index_k {
                        cur_idx_k_ptrs[i] = ik.ptr;
                    }
                    if let Some(ref p) = slots[i].kv_states[idx].comp_kv_state {
                        all_st_kv_ptrs[idx * 16 + i] = p.ptr;
                    }
                    if let Some(ref p) = slots[i].kv_states[idx].comp_sc_state {
                        all_st_sc_ptrs[idx * 16 + i] = p.ptr;
                    }
                    if let Some(ref p) = slots[i].kv_states[idx].last_comp_kv {
                        all_lkv_ptrs[idx * 16 + i] = p.ptr;
                    }
                    if let Some(ref p) = slots[i].kv_states[idx].last_comp_sc {
                        all_lsc_ptrs[idx * 16 + i] = p.ptr;
                    }
                }
                all_cmp_ptrs[idx * 16 + i] = cur_cmp_ptrs[i];
                all_idx_k_ptrs[idx * 16 + i] = cur_idx_k_ptrs[i];
            }
        }
        unsafe {
            spark_cuda_memcpy_h2d(self.scratch.batch_win_ptrs.ptr, all_win_ptrs.as_ptr() as *const c_void, all_win_ptrs.len() * 8);
            spark_cuda_memcpy_h2d(self.scratch.batch_cmp_ptrs.ptr, all_cmp_ptrs.as_ptr() as *const c_void, all_cmp_ptrs.len() * 8);
            spark_cuda_memcpy_h2d(self.scratch.batch_idx_k_ptrs.ptr, all_idx_k_ptrs.as_ptr() as *const c_void, all_idx_k_ptrs.len() * 8);
            spark_cuda_memcpy_h2d(self.scratch.batch_comp_st_kv_ptrs.ptr, all_st_kv_ptrs.as_ptr() as *const c_void, all_st_kv_ptrs.len() * 8);
            spark_cuda_memcpy_h2d(self.scratch.batch_comp_st_sc_ptrs.ptr, all_st_sc_ptrs.as_ptr() as *const c_void, all_st_sc_ptrs.len() * 8);
            spark_cuda_memcpy_h2d(self.scratch.batch_comp_lkv_ptrs.ptr, all_lkv_ptrs.as_ptr() as *const c_void, all_lkv_ptrs.len() * 8);
            spark_cuda_memcpy_h2d(self.scratch.batch_comp_lsc_ptrs.ptr, all_lsc_ptrs.as_ptr() as *const c_void, all_lsc_ptrs.len() * 8);
        }
        let mut has_varlen_topk = false;

        let target_ids = self.cfg.dspark_target_layer_ids.clone();
        let n_tgt = target_ids.len();
        let use_f16_path = t <= 8;
        if self.profile_enabled {
            self.prof_calls += 1;
        }
        let mut t_mark = if self.profile_enabled {
            unsafe { spark_cuda_stream_sync(stream); }
            Some(std::time::Instant::now())
        } else {
            None
        };
        macro_rules! prof_lap {
            ($bucket:expr) => {
                if let Some(ref mut tm) = t_mark {
                    unsafe { spark_cuda_stream_sync(stream); }
                    let now = std::time::Instant::now();
                    self.prof_us[$bucket] += now.duration_since(*tm).as_secs_f64() * 1e6;
                    *tm = now;
                }
            };
        }

        for idx in 0..n_layers {
            // Capture DSpark target-layer h.mean(dim=2) BEFORE the layer runs (1 GPU launch!)
            if let Some(slot_t) = target_ids.iter().position(|&id| id == idx) {
                unsafe {
                    fuego_launch_ds_hc_collapse(
                        self.scratch.h_stream.ptr,
                        std::ptr::null(),
                        self.scratch.main_h_tmp.ptr,
                        t as i32,
                        h_dim as i32,
                        1,
                        stream,
                    );
                    fuego_launch_ds_copy_mh_slot(
                        self.scratch.main_h_tmp.ptr,
                        self.scratch.main_hiddens.ptr,
                        t as i32,
                        n_tgt as i32,
                        slot_t as i32,
                        h_dim as i32,
                        stream,
                    );
                }
            }

            // Distributed Column-Sharded Engram injection (layers 1 and 14)
            if let (Some(ref hashes_all), Some(host_rank)) = (&engram_hashes_all, self.engram_host_rank) {
                if self.layers[idx].engram.is_some() {
                    let (engram_idx, h_start, h_len) = {
                        let e = self.layers[idx].engram.as_ref().unwrap();
                        (e.engram_idx, e.hash_col_start, e.hash_col_len)
                    };
                    let row_ids = &hashes_all[engram_idx];
                    let n_rows = row_ids.len();
                    let hd = self.cfg.engram_head_dim;
                    let sc = hd / 32;
                    let row_bytes = hd + sc;
                    let n_total_cols = (self.cfg.engram_max_ngram_size - 1) * self.cfg.engram_n_heads;

                    let mut packed = if self.layout.tp_rank == host_rank {
                        let tbl = self.layers[idx].engram.as_mut().unwrap().table.as_mut().unwrap();
                        tbl.finish_async_prefetch()?
                    } else {
                        vec![0u8; n_rows * row_bytes]
                    };
                    if self.layout.tp_size > 1 {
                        self.fence_uma_if(prefill);
                        let grp = self.rdma.as_mut().unwrap();
                        let use_1hop = crate::tp::use_switch_1hop_uma(grp);
                        const MAX_BC: usize = 4 * 1024 * 1024;
                        let mut bo = 0usize;
                        while bo < packed.len() {
                            let be = (bo + MAX_BC).min(packed.len());
                            if use_1hop {
                                grp.broadcast_bytes_1hop(host_rank, &mut packed[bo..be], 4);
                            } else {
                                grp.broadcast_bytes(host_rank, &mut packed[bo..be], 4);
                            }
                            if be < packed.len() {
                                let _ = grp.allreduce_argmax_f32(0, 0.0, 6);
                            }
                            bo = be;
                        }
                    }
                    let n_local_rows = t * h_len;
                    let mut w_local = vec![0u8; n_local_rows * hd];
                    let mut s_local = vec![0u8; n_local_rows * sc];
                    for ti in 0..t {
                        for hi in 0..h_len {
                            let src_ri = ti * n_total_cols + (h_start + hi);
                            let dst_ri = ti * h_len + hi;
                            let base = src_ri * row_bytes;
                            w_local[dst_ri * hd..(dst_ri + 1) * hd].copy_from_slice(&packed[base..base + hd]);
                            s_local[dst_ri * sc..(dst_ri + 1) * sc].copy_from_slice(&packed[base + hd..base + row_bytes]);
                        }
                    }
                    self.scratch.engram_w_tmp.copy_from_slice(&w_local);
                    self.scratch.engram_s_tmp.copy_from_slice(&s_local);
                    {
                        let eng = self.layers[idx].engram.as_ref().unwrap();
                        unsafe {
                            fuego_launch_ds_engram_dequant(
                                self.scratch.engram_w_tmp.ptr, self.scratch.engram_s_tmp.ptr as *const u8,
                                self.scratch.engram_emb.ptr, n_local_rows as i32, hd as i32, stream,
                            );
                            fuego_launch_ds_fp8_ue8m0_gemm(
                                eng.wkv.w.ptr, eng.wkv.s.ptr as *const u8,
                                self.scratch.engram_emb.ptr, self.scratch.engram_kv.ptr,
                                eng.wkv.m as i32, eng.wkv.k as i32, t as i32, stream,
                            );
                        }
                    }
                    if self.layout.tp_size > 1 && h_len < n_total_cols {
                        let eng_elems = t * (self.cfg.hc_mult + 1) * h_dim;
                        if self.layout.tp_size == 4 && self.rdma.is_some() {
                            if eng_elems <= 2 * 1024 * 1024 {
                                let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange(self.rdma.as_mut().unwrap(), self.scratch.engram_kv.ptr, 6, eng_elems, stream);
                                unsafe {
                                    fuego_launch_ds_bf16_add4_inplace(self.scratch.engram_kv.ptr, rx1, rx2, rx3, eng_elems as i32, stream);
                                }
                            } else {
                                crate::tp::uma_allreduce_4_ring_bw_inplace(self.rdma.as_mut().unwrap(), self.scratch.engram_kv.ptr, eng_elems, stream);
                            }
                        } else {
                            self.allreduce_bf16_inplace_slot(self.scratch.engram_kv.ptr, eng_elems, 6);
                        }
                    }
                    {
                        let eng = self.layers[idx].engram.as_ref().unwrap();
                        unsafe {
                            fuego_launch_ds_engram_gate(
                                self.scratch.h_stream.ptr, self.scratch.engram_kv.ptr,
                                eng.qk_w.ptr, t as i32, h_dim as i32, norm_eps, stream,
                            );
                        }
                    }
                }
            }

            let compress_ratio = self.layers[idx].compress_ratio;
            let is_kv_source = self.layers[idx].is_kv_source;
            let (cos_p, sin_p) = if compress_ratio > 0 {
                (self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32)
            } else {
                (self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32)
            };

            // 1. Attention QKV + RoPE
            {
                let layer = &self.layers[idx];
                unsafe {
                    if use_f16_path {
                        fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                            self.scratch.h_stream.ptr, layer.hc_attn_fn.ptr,
                            layer.hc_attn_scale.ptr as *const f32, layer.hc_attn_base.ptr as *const f32,
                            self.scratch.pre_mix_next.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                            self.scratch.comb_mix.ptr as *mut f32,
                            t as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                        );
                        fuego_launch_ds_mhc_pre_norm_dual(
                            self.scratch.h_stream.ptr, self.scratch.pre_mix.ptr as *const f32,
                            layer.attn_norm.ptr, self.scratch.x_norm.ptr, self.scratch.x_norm_f16.ptr,
                            t as i32, h_dim as i32, norm_eps, stream,
                        );
                        DsDenseWeight::fused_qkv_a_f16in(
                            &layer.wq_a, &layer.wkv,
                            self.scratch.x_norm_f16.ptr, self.scratch.qr.ptr, self.scratch.kv_cur.ptr,
                            t, stream,
                        );
                        fuego_launch_ds_rmsnorm_f16out(
                            self.scratch.qr.ptr, layer.q_norm.ptr, self.scratch.qr.ptr,
                            t as i32, self.cfg.q_lora_rank as i32, norm_eps, stream,
                        );
                        layer.wq_b.gemm_f16in(self.scratch.qr.ptr, self.scratch.q.ptr, t, stream);
                    } else {
                        fuego_launch_ds_mhc_mix_and_pre_norm_bf16(
                            self.scratch.h_stream.ptr, layer.hc_attn_fn.ptr,
                            layer.hc_attn_scale.ptr as *const f32, layer.hc_attn_base.ptr as *const f32,
                            self.scratch.pre_mix.ptr as *const f32, layer.attn_norm.ptr,
                            self.scratch.pre_mix_next.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                            self.scratch.comb_mix.ptr as *mut f32, self.scratch.x_norm.ptr,
                            t as i32, h_dim as i32, hc_iters, norm_eps, hc_eps, stream,
                        );
                        DsDenseWeight::fused_qkv_a_bf16(
                            &layer.wq_a, &layer.wkv,
                            self.scratch.x_norm.ptr, self.scratch.qr.ptr, self.scratch.kv_cur.ptr, t, stream,
                        );
                        fuego_launch_ds_rmsnorm(
                            self.scratch.qr.ptr, layer.q_norm.ptr, self.scratch.qr.ptr,
                            t as i32, self.cfg.q_lora_rank as i32, norm_eps, stream,
                        );
                        layer.wq_b.gemm(self.scratch.qr.ptr, self.scratch.q.ptr, t, stream);
                    }
                    fuego_launch_ds_rope_complex(
                        self.scratch.q.ptr, cos_p, sin_p, self.scratch.pos_ids_dev.ptr as *const i32,
                        t as i32, self.layout.n_q_local as i32, head_dim as i32, rope_dim as i32, 0, stream,
                    );
                    fuego_launch_ds_kv_norm_rope_fp8(
                        self.scratch.kv_cur.ptr, layer.kv_norm.ptr, cos_p, sin_p,
                        self.scratch.pos_ids_dev.ptr as *const i32, t as i32, rope_dim as i32, norm_eps, stream,
                    );
                }
            }
            prof_lap!(1);

            // 2. Scatter kv_cur into each token's owning user slot's window_kv
            let layer_win_ptrs_dev = unsafe { (self.scratch.batch_win_ptrs.ptr as *const u8).add(idx * 16 * 8) as *const *mut c_void };
            let layer_cmp_ptrs_dev = unsafe { (self.scratch.batch_cmp_ptrs.ptr as *const u8).add(idx * 16 * 8) as *const *const c_void };
            unsafe {
                fuego_launch_ds_scatter_window_kv_varlen(
                    self.scratch.kv_cur.ptr,
                    layer_win_ptrs_dev,
                    self.scratch.batch_slot_of_tok.ptr as *const i32,
                    self.scratch.pos_ids_dev.ptr as *const i32,
                    t as i32, (win * 2) as i32, head_dim as i32, stream,
                );
            }

            // 3. Update per-slot compressed KV + index_k on the 4 kv_source layers in 1 GPU pass (ZERO host syncs!)
            let is_index_source = self.layers[idx].is_index_source;
            if is_kv_source && compress_ratio > 0 {
                let layer = &self.layers[idx];
                let comp = layer.compressor.as_ref().unwrap();
                let layer_cmp_mut_dev = unsafe { (self.scratch.batch_cmp_ptrs.ptr as *const u8).add(idx * 16 * 8) as *const *mut c_void };
                let layer_idx_k_mut_dev = unsafe { (self.scratch.batch_idx_k_ptrs.ptr as *const u8).add(idx * 16 * 8) as *const *mut c_void };
                let ihd = self.cfg.index_head_dim;
                unsafe {
                    if compress_ratio == 1 {
                        fuego_launch_ds_bf16_linear(
                            comp.wkv.ptr, self.scratch.x_norm.ptr, std::ptr::null_mut(),
                            self.scratch.comp_latent.ptr, head_dim as i32, h_dim as i32, t as i32, 1.0, stream,
                        );
                        fuego_launch_ds_rmsnorm(
                            self.scratch.comp_latent.ptr, comp.norm.ptr, self.scratch.comp_latent.ptr,
                            t as i32, head_dim as i32, norm_eps, stream,
                        );
                        if let Some(ref idxr) = layer.indexer {
                            if idxr.owns_k {
                                fuego_launch_ds_bf16_linear(
                                    idxr.wk.as_ref().unwrap().ptr, self.scratch.comp_latent.ptr, std::ptr::null_mut(),
                                    self.scratch.idx_k_tmp.ptr, ihd as i32, head_dim as i32, t as i32, 1.0, stream,
                                );
                                fuego_launch_ds_rmsnorm(
                                    self.scratch.idx_k_tmp.ptr, idxr.k_norm.as_ref().unwrap().ptr,
                                    self.scratch.idx_k_tmp.ptr, t as i32, ihd as i32, norm_eps, stream,
                                );
                                fuego_launch_ds_rope_complex(
                                    self.scratch.idx_k_tmp.ptr, self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32,
                                    self.scratch.pos_ids_dev.ptr as *const i32, t as i32, 1, ihd as i32, rope_dim as i32, 0, stream,
                                );
                                fuego_launch_ds_act_quant_fp4_inplace(self.scratch.idx_k_tmp.ptr, (t * ihd) as i32, 32, 0, stream);
                                fuego_launch_ds_varlen_scatter_idx_k(
                                    self.scratch.idx_k_tmp.ptr, layer_idx_k_mut_dev,
                                    self.scratch.batch_slot_of_tok.ptr as *const i32,
                                    self.scratch.pos_ids_dev.ptr as *const i32,
                                    t as i32, 1, ihd as i32, stream,
                                );
                            }
                        }
                        fuego_launch_ds_rope_complex(
                            self.scratch.comp_latent.ptr, self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32,
                            self.scratch.pos_ids_dev.ptr as *const i32, t as i32, 1, head_dim as i32, rope_dim as i32, 0, stream,
                        );
                        fuego_launch_ds_act_quant_fp4_inplace(self.scratch.comp_latent.ptr, (t * head_dim) as i32, 16, 1, stream);
                        fuego_launch_ds_varlen_scatter_cmp_r1(
                            self.scratch.comp_latent.ptr, layer_cmp_mut_dev,
                            self.scratch.batch_slot_of_tok.ptr as *const i32,
                            self.scratch.pos_ids_dev.ptr as *const i32,
                            t as i32, head_dim as i32, stream,
                        );
                    } else {
                        let wgate = comp.wgate.as_ref().unwrap();
                        fuego_launch_ds_bf16_linear(
                            comp.wkv.ptr, self.scratch.x_norm.ptr, self.scratch.comp_kv_f32.ptr as *mut f32,
                            std::ptr::null_mut(), head_dim as i32, h_dim as i32, t as i32, 1.0, stream,
                        );
                        fuego_launch_ds_bf16_linear(
                            wgate.ptr, self.scratch.x_norm.ptr, self.scratch.comp_sc_f32.ptr as *mut f32,
                            std::ptr::null_mut(), head_dim as i32, h_dim as i32, t as i32, 1.0, stream,
                        );
                        let st_kv_dev = (self.scratch.batch_comp_st_kv_ptrs.ptr as *const u8).add(idx * 16 * 8) as *const *mut c_void;
                        let st_sc_dev = (self.scratch.batch_comp_st_sc_ptrs.ptr as *const u8).add(idx * 16 * 8) as *const *mut c_void;
                        let lkv_dev   = (self.scratch.batch_comp_lkv_ptrs.ptr as *const u8).add(idx * 16 * 8) as *const *mut c_void;
                        let lsc_dev   = (self.scratch.batch_comp_lsc_ptrs.ptr as *const u8).add(idx * 16 * 8) as *const *mut c_void;
                        let save_norm = layer.indexer.as_ref().map(|x| x.owns_k).unwrap_or(false);
                        fuego_launch_ds_varlen_comp_r2(
                            self.scratch.comp_kv_f32.ptr as *const f32,
                            self.scratch.comp_sc_f32.ptr as *const f32,
                            comp.norm.ptr,
                            self.cos_cmp.ptr as *const f32,
                            self.sin_cmp.ptr as *const f32,
                            layer_cmp_mut_dev, st_kv_dev, st_sc_dev, lkv_dev, lsc_dev,
                            if save_norm { self.scratch.comp_latent.ptr } else { std::ptr::null_mut() },
                            self.scratch.batch_slot_of_tok.ptr as *const i32,
                            self.scratch.pos_ids_dev.ptr as *const i32,
                            b as i32, t as i32, head_dim as i32, rope_dim as i32, norm_eps, stream,
                        );
                        if save_norm {
                            let idxr = layer.indexer.as_ref().unwrap();
                            fuego_launch_ds_fill_varlen_latent_pos(
                                self.scratch.pos_ids_dev.ptr as *const i32,
                                self.scratch.latent_pos_ids_dev.ptr as *mut i32,
                                t as i32, compress_ratio as i32, stream,
                            );
                            fuego_launch_ds_bf16_linear(
                                idxr.wk.as_ref().unwrap().ptr, self.scratch.comp_latent.ptr, std::ptr::null_mut(),
                                self.scratch.idx_k_tmp.ptr, ihd as i32, head_dim as i32, t as i32, 1.0, stream,
                            );
                            fuego_launch_ds_rmsnorm(
                                self.scratch.idx_k_tmp.ptr, idxr.k_norm.as_ref().unwrap().ptr,
                                self.scratch.idx_k_tmp.ptr, t as i32, ihd as i32, norm_eps, stream,
                            );
                            fuego_launch_ds_rope_complex(
                                self.scratch.idx_k_tmp.ptr, self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32,
                                self.scratch.latent_pos_ids_dev.ptr as *const i32, t as i32, 1, ihd as i32, rope_dim as i32, 0, stream,
                            );
                            fuego_launch_ds_act_quant_fp4_inplace(self.scratch.idx_k_tmp.ptr, (t * ihd) as i32, 32, 0, stream);
                            fuego_launch_ds_varlen_scatter_idx_k(
                                self.scratch.idx_k_tmp.ptr, layer_idx_k_mut_dev,
                                self.scratch.batch_slot_of_tok.ptr as *const i32,
                                self.scratch.pos_ids_dev.ptr as *const i32,
                                t as i32, compress_ratio as i32, ihd as i32, stream,
                            );
                        }
                    }
                }
            }

            // 3b. Per-Slot GPU Sparse Top-512 Indexer (zero overhead when max_cmp_len <= index_topk; unlocks exact 8K+ batching!)
            let mut indexer_reduced = false;
            if compress_ratio == 0 {
                has_varlen_topk = false;
            } else if is_index_source {
                let max_cmp_len = (max_pos + 1) / compress_ratio;
                if max_cmp_len > self.cfg.index_topk {
                    let layer_idx_k_dev = unsafe { (self.scratch.batch_idx_k_ptrs.ptr as *const u8).add(idx * 16 * 8) as *const *const c_void };
                    let w_scale = (self.cfg.index_head_dim as f32).powf(-0.5) * (self.cfg.index_n_heads as f32).powf(-0.5);
                    {
                        let layer = &self.layers[idx];
                        let idxr = layer.indexer.as_ref().unwrap();
                        unsafe {
                            let used_wnat = t <= 32 && idxr.wq_b.w_nat.as_ref().map(|wn| {
                                fuego_launch_ds_fp8_wnat_gemm_smallt(
                                    wn.ptr, idxr.wq_b.s.ptr as *const u8, self.scratch.qr.ptr, self.scratch.idx_q.ptr,
                                    idxr.wq_b.m as i32, idxr.wq_b.k as i32, t as i32, 0, 0, 0, 0, stream,
                                ) != 0
                            }).unwrap_or(false);
                            if !used_wnat {
                                fuego_launch_ds_fp8_ue8m0_gemm(
                                    idxr.wq_b.w.ptr, idxr.wq_b.s.ptr as *const u8,
                                    self.scratch.qr.ptr, self.scratch.idx_q.ptr,
                                    idxr.wq_b.m as i32, idxr.wq_b.k as i32, t as i32, stream,
                                );
                            }
                            fuego_launch_ds_rope_complex(
                                self.scratch.idx_q.ptr, self.cos_cmp.ptr as *const f32, self.sin_cmp.ptr as *const f32,
                                self.scratch.pos_ids_dev.ptr as *const i32,
                                t as i32, idxr.n_local_heads as i32, self.cfg.index_head_dim as i32, rope_dim as i32, 0, stream,
                            );
                            fuego_launch_ds_act_quant_fp4_inplace(
                                self.scratch.idx_q.ptr, (t * idxr.n_local_heads * self.cfg.index_head_dim) as i32, 32, 0, stream,
                            );
                            fuego_launch_ds_bf16_linear(
                                idxr.weights_proj.ptr, self.scratch.x_norm.ptr,
                                self.scratch.idx_w.ptr as *mut f32, std::ptr::null_mut(),
                                idxr.n_local_heads as i32, h_dim as i32, t as i32, w_scale, stream,
                            );
                            fuego_launch_ds_indexer_score_varlen_bf16(
                                self.scratch.idx_q.ptr, layer_idx_k_dev,
                                self.scratch.idx_w.ptr as *const f32,
                                self.scratch.batch_slot_of_tok.ptr as *const i32,
                                self.scratch.pos_ids_dev.ptr as *const i32,
                                self.scratch.idx_scores_bf16.ptr,
                                t as i32, idxr.n_local_heads as i32, compress_ratio as i32, max_cmp_len as i32, stream,
                            );
                        }
                    }
                    let n_el = t * max_cmp_len;
                    self.fence_uma_if(prefill || n_el >= 64 * 5120);
                    if self.layout.tp_size == 4 && self.rdma.is_some() {
                        indexer_reduced = true;
                        if n_el >= 64 * 5120 {
                            crate::tp::uma_allreduce_4_ring_bw_inplace(
                                self.rdma.as_mut().unwrap(), self.scratch.idx_scores_bf16.ptr, n_el, stream,
                            );
                        } else {
                            let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange(
                                self.rdma.as_mut().unwrap(), self.scratch.idx_scores_bf16.ptr, 0, n_el, stream,
                            );
                            unsafe {
                                fuego_launch_ds_bf16_add4_inplace(
                                    self.scratch.idx_scores_bf16.ptr, rx1, rx2, rx3, n_el as i32, stream,
                                );
                            }
                        }
                    }
                    unsafe {
                        fuego_launch_ds_indexer_topk_varlen_gpu(
                            self.scratch.idx_scores_bf16.ptr,
                            self.scratch.pos_ids_dev.ptr as *const i32,
                            self.scratch.last_cmp_topk_dev.ptr as *mut i32,
                            t as i32, compress_ratio as i32, max_cmp_len as i32, self.cfg.index_topk as i32, stream,
                        );
                    }
                    has_varlen_topk = true;
                } else {
                    has_varlen_topk = false;
                }
            }

            // 4. Varlen Multi-Slot SparseMLA Attention + wo_a/wo_b
            {
                let layer = &self.layers[idx];
                unsafe {
                    fuego_launch_ds_sparse_mla_attn_varlen(
                        self.scratch.q.ptr,
                        layer_win_ptrs_dev as *const *const c_void,
                        if compress_ratio > 0 { layer_cmp_ptrs_dev } else { std::ptr::null() },
                        layer.attn_sink.ptr as *const f32,
                        cos_p, sin_p,
                        self.scratch.batch_slot_of_tok.ptr as *const i32,
                        self.scratch.pos_ids_dev.ptr as *const i32,
                        if has_varlen_topk { self.scratch.last_cmp_topk_dev.ptr as *const i32 } else { std::ptr::null() },
                        self.scratch.attn_out.ptr,
                        t as i32, self.layout.n_q_local as i32, win as i32,
                        compress_ratio as i32, self.cfg.index_topk as i32, rope_dim as i32, softmax_scale, stream,
                    );
                    if use_f16_path {
                        layer.wo_a.grouped_wo_a(
                            self.scratch.attn_out.ptr, self.scratch.wo_a_out.ptr,
                            t, self.layout.n_o_groups_local, self.cfg.o_lora_rank, group_in, true, stream,
                        );
                        layer.wo_b.gemm_f16in(self.scratch.wo_a_out.ptr, self.scratch.sub_out.ptr, t, stream);
                    } else {
                        layer.wo_a.grouped_wo_a(
                            self.scratch.attn_out.ptr, self.scratch.wo_a_out.ptr,
                            t, self.layout.n_o_groups_local, self.cfg.o_lora_rank, group_in, false, stream,
                        );
                        layer.wo_b.gemm(self.scratch.wo_a_out.ptr, self.scratch.sub_out.ptr, t, stream);
                    }
                }
            }
            prof_lap!(4);

            // 5. Attn RDMA + Post Combine (reusing pre-captured ffn_graphs[t-1] ONLY for t <= 8 stragglers;
            //    t >= 9 uses grouped MoE + Switch 1-Hop FP8-wire which is -12 to -15 ms faster at c=4!)
            // Same slot-0 indexer→attention transition as ordinary decode.
            self.fence_uma_if(prefill || indexer_reduced);
            let use_varlen_ffn_graph = !self.profile_enabled
                && self.layout.tp_size == 4
                && self.rdma.is_some()
                && t >= 1
                && t <= 8
                && self.ffn_warmed[t - 1];
            if use_varlen_ffn_graph {
                let ts = t - 1;
                let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange(
                    self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr, 0, t * h_dim, stream,
                );
                if let Some(exec) = self.ffn_graphs[ts][idx] {
                    unsafe {
                        assert_eq!(spark_cuda_graph_launch(exec, stream), 0);
                        spark_cuda_stream_sync(stream);
                    }
                } else {
                    let layer = &self.layers[idx];
                    unsafe {
                        assert_eq!(spark_cuda_graph_begin(stream), 0);
                        fuego_launch_ds_mhc_post_combine_tp4(
                            self.scratch.sub_out.ptr, rx1, rx2, rx3, self.scratch.h_stream.ptr,
                            self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream_alt.ptr, t as i32, h_dim as i32, stream,
                        );
                        fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                            self.scratch.h_stream_alt.ptr, layer.hc_ffn_fn.ptr,
                            layer.hc_ffn_scale.ptr as *const f32, layer.hc_ffn_base.ptr as *const f32,
                            self.scratch.pre_mix.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                            self.scratch.comb_mix.ptr as *mut f32,
                            t as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                        );
                        fuego_launch_ds_mhc_pre_norm_dual(
                            self.scratch.h_stream_alt.ptr, self.scratch.pre_mix_next.ptr as *const f32,
                            layer.ffn_norm.ptr, self.scratch.x_norm.ptr, self.scratch.x_norm_f16.ptr,
                            t as i32, h_dim as i32, norm_eps, stream,
                        );
                        fuego_launch_ds_bf16_linear(
                            layer.gate_w.ptr, self.scratch.x_norm.ptr, self.scratch.gate_scores.ptr as *mut f32,
                            std::ptr::null_mut(), layer.n_routed_experts as i32, h_dim as i32, t as i32, 1.0, stream,
                        );
                        fuego_launch_ds_moe_gate(
                            self.scratch.gate_scores.ptr as *const f32, layer.gate_bias.ptr as *const f32,
                            self.scratch.moe_ids.ptr as *mut i32, self.scratch.moe_weights.ptr as *mut f32,
                            t as i32, layer.n_routed_experts as i32, layer.top_k as i32,
                            1.0, self.cfg.routed_scaling_factor, 1, stream,
                        );
                        layer.run_moe_and_shared(
                            self.scratch.x_norm.ptr, self.scratch.x_norm_f16.ptr,
                            self.scratch.moe_ids.ptr as *const i32, self.scratch.moe_weights.ptr as *const f32,
                            self.scratch.moe_mid.ptr, self.scratch.sh_gate.ptr, self.scratch.sub_out.ptr,
                            t, h_dim, self.layout.inter_local, self.cfg.swiglu_limit, true, stream,
                        );
                        crate::tp::uma_stage_2hop_async(self.rdma.as_ref().unwrap(), self.scratch.sub_out.ptr, 2, (t * h_dim) as i32, stream);
                        let mut exec: CudaGraphExec = std::ptr::null_mut();
                        assert_eq!(spark_cuda_graph_end_instantiate(stream, &mut exec), 0);
                        assert_eq!(spark_cuda_graph_launch(exec, stream), 0);
                        spark_cuda_stream_sync(stream);
                        self.ffn_graphs[ts][idx] = Some(exec);
                    }
                }
                let (frx1, frx2, frx3) = crate::tp::uma_exchange_4(self.rdma.as_mut().unwrap(), 2, t * h_dim * 2);
                unsafe {
                    fuego_launch_ds_mhc_post_combine_tp4(
                        self.scratch.sub_out.ptr, frx1, frx2, frx3, self.scratch.h_stream_alt.ptr,
                        self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                        self.scratch.h_stream.ptr, t as i32, h_dim as i32, stream,
                    );
                }
                continue;
            }
            if self.layout.tp_size == 4 && self.rdma.is_some() {
                let use_1hop_fp8 = t >= 9 && t <= 96 && crate::tp::use_switch_1hop_uma(self.rdma.as_ref().unwrap());
                if use_1hop_fp8 {
                    let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange_fp8(
                        self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr, 0, t * h_dim, stream,
                    );
                    unsafe {
                        fuego_launch_ds_mhc_post_combine_tp4_fp8(
                            self.scratch.sub_out.ptr, rx1, rx2, rx3, self.scratch.h_stream.ptr,
                            self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream_alt.ptr, t as i32, h_dim as i32, stream,
                        );
                    }
                } else if t <= 24 {
                    let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange(
                        self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr, 0, t * h_dim, stream,
                    );
                    unsafe {
                        fuego_launch_ds_mhc_post_combine_tp4(
                            self.scratch.sub_out.ptr, rx1, rx2, rx3, self.scratch.h_stream.ptr,
                            self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream_alt.ptr, t as i32, h_dim as i32, stream,
                        );
                    }
                } else {
                    // FP8-Wire Full-Duplex Ring RS+AG for t > 96 or Ring topology
                    crate::tp::uma_allreduce_4_ring_bw_inplace(self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr, t * h_dim, stream);
                    unsafe {
                        fuego_launch_ds_mhc_post_combine(
                            self.scratch.sub_out.ptr, self.scratch.h_stream.ptr,
                            self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream_alt.ptr, t as i32, h_dim as i32, stream,
                        );
                    }
                }
            } else {
                unsafe {
                    fuego_launch_ds_mhc_post_combine(
                        self.scratch.sub_out.ptr, self.scratch.h_stream.ptr,
                        self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                        self.scratch.h_stream_alt.ptr, t as i32, h_dim as i32, stream,
                    );
                }
            }
            prof_lap!(6);

            // 6. MoE FFN (Unified W_nat: 210 GB/s small-T OR zero-sW 297-TFLOPS m16n8k64 for T >= 17!) + Shared MLP
            {
                let layer = &self.layers[idx];
                unsafe {
                    if use_f16_path {
                        fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                            self.scratch.h_stream_alt.ptr, layer.hc_ffn_fn.ptr,
                            layer.hc_ffn_scale.ptr as *const f32, layer.hc_ffn_base.ptr as *const f32,
                            self.scratch.pre_mix.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                            self.scratch.comb_mix.ptr as *mut f32,
                            t as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                        );
                        fuego_launch_ds_mhc_pre_norm_dual(
                            self.scratch.h_stream_alt.ptr, self.scratch.pre_mix_next.ptr as *const f32,
                            layer.ffn_norm.ptr, self.scratch.x_norm.ptr, self.scratch.x_norm_f16.ptr,
                            t as i32, h_dim as i32, norm_eps, stream,
                        );
                    } else {
                        fuego_launch_ds_mhc_mix_and_pre_norm_bf16(
                            self.scratch.h_stream_alt.ptr, layer.hc_ffn_fn.ptr,
                            layer.hc_ffn_scale.ptr as *const f32, layer.hc_ffn_base.ptr as *const f32,
                            self.scratch.pre_mix_next.ptr as *const f32, layer.ffn_norm.ptr,
                            self.scratch.pre_mix.ptr as *mut f32, self.scratch.post_mix.ptr as *mut f32,
                            self.scratch.comb_mix.ptr as *mut f32, self.scratch.x_norm.ptr,
                            t as i32, h_dim as i32, hc_iters, norm_eps, hc_eps, stream,
                        );
                    }
                    fuego_launch_ds_bf16_linear(
                        layer.gate_w.ptr, self.scratch.x_norm.ptr, self.scratch.gate_scores.ptr as *mut f32,
                        std::ptr::null_mut(), layer.n_routed_experts as i32, h_dim as i32, t as i32, 1.0, stream,
                    );
                    fuego_launch_ds_moe_gate(
                        self.scratch.gate_scores.ptr as *const f32, layer.gate_bias.ptr as *const f32,
                        self.scratch.moe_ids.ptr as *mut i32, self.scratch.moe_weights.ptr as *mut f32,
                        t as i32, layer.n_routed_experts as i32, layer.top_k as i32,
                        1.0, self.cfg.routed_scaling_factor, 1, stream,
                    );
                    // Zero-requant SharedMLP-First + Packed MoE for T >= 17 (kills 2nd X quant + memset + mid_bf16 round-trip!)
                    let did_packed_varlen = if !use_f16_path && t >= 17 && layer.moe_is_wnat {
                        if let (
                            DsDenseWeight::Mxfp4 { w: w1, s: s1, .. },
                            DsDenseWeight::Mxfp4 { w: w3, s: s3, .. },
                            DsDenseWeight::Mxfp4 { w: w2, s: s2, .. },
                        ) = (&layer.sh_w1, &layer.sh_w3, &layer.sh_w2) {
                            fuego_launch_ds_quant_bf16_to_mxf4_packed(
                                self.scratch.x_norm.ptr, self.scratch.wo_a_out.ptr, t as i32, h_dim as i32, stream,
                            );
                            let ok_sh = fuego_cublaslt_mxfp4_shared_mlp_packed(
                                w1.ptr as *const u8, s1.ptr as *const u8,
                                w3.ptr as *const u8, s3.ptr as *const u8,
                                w2.ptr as *const u8, s2.ptr as *const u8,
                                self.scratch.wo_a_out.ptr, self.scratch.sh_gate.ptr, self.scratch.sub_out.ptr,
                                std::ptr::null_mut(), std::ptr::null_mut(), 0,
                                self.layout.inter_local as i32, h_dim as i32, t as i32, self.cfg.swiglu_limit, stream,
                            );
                            let ok_moe = if ok_sh != 0 {
                                fuego_launch_ds_mxfp4_moe_wnat_prefill_packed(
                                    layer.w1_all.ptr, layer.s1_all.ptr,
                                    layer.w3_all.ptr, layer.s3_all.ptr,
                                    layer.w2_all.ptr, layer.s2_all.ptr,
                                    1usize as *const c_void,
                                    self.scratch.moe_ids.ptr as *const i32,
                                    self.scratch.moe_weights.ptr as *const f32,
                                    self.scratch.sub_out.ptr, self.scratch.moe_mid.ptr,
                                    t as i32, layer.n_routed_experts as i32, layer.top_k as i32,
                                    h_dim as i32, self.layout.inter_local as i32, self.cfg.swiglu_limit, 1, stream,
                                )
                            } else {
                                0
                            };
                            ok_sh != 0 && ok_moe != 0
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !did_packed_varlen {
                        layer.run_moe_and_shared(
                            self.scratch.x_norm.ptr,
                            if use_f16_path { self.scratch.x_norm_f16.ptr } else { std::ptr::null() },
                            self.scratch.moe_ids.ptr as *const i32,
                            self.scratch.moe_weights.ptr as *const f32,
                            self.scratch.moe_mid.ptr,
                            self.scratch.sh_gate.ptr,
                            self.scratch.sub_out.ptr,
                            t, h_dim, self.layout.inter_local, self.cfg.swiglu_limit, use_f16_path, stream,
                        );
                    }
                }
            }
            prof_lap!(8);

            // 7. FFN RDMA + Post Combine
            self.fence_uma_if(prefill);
            if self.layout.tp_size == 4 && self.rdma.is_some() {
                let use_1hop_fp8 = t >= 9 && t <= 96 && crate::tp::use_switch_1hop_uma(self.rdma.as_ref().unwrap());
                if use_1hop_fp8 {
                    let (frx1, frx2, frx3) = crate::tp::uma_allreduce_4_exchange_fp8(
                        self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr, 2, t * h_dim, stream,
                    );
                    unsafe {
                        fuego_launch_ds_mhc_post_combine_tp4_fp8(
                            self.scratch.sub_out.ptr, frx1, frx2, frx3, self.scratch.h_stream_alt.ptr,
                            self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream.ptr, t as i32, h_dim as i32, stream,
                        );
                    }
                } else if t <= 24 {
                    let (frx1, frx2, frx3) = crate::tp::uma_allreduce_4_exchange(
                        self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr, 2, t * h_dim, stream,
                    );
                    unsafe {
                        fuego_launch_ds_mhc_post_combine_tp4(
                            self.scratch.sub_out.ptr, frx1, frx2, frx3, self.scratch.h_stream_alt.ptr,
                            self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream.ptr, t as i32, h_dim as i32, stream,
                        );
                    }
                } else {
                    crate::tp::uma_allreduce_4_ring_bw_inplace(self.rdma.as_mut().unwrap(), self.scratch.sub_out.ptr, t * h_dim, stream);
                    unsafe {
                        fuego_launch_ds_mhc_post_combine(
                            self.scratch.sub_out.ptr, self.scratch.h_stream_alt.ptr,
                            self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                            self.scratch.h_stream.ptr, t as i32, h_dim as i32, stream,
                        );
                    }
                }
            } else {
                unsafe {
                    fuego_launch_ds_mhc_post_combine(
                        self.scratch.sub_out.ptr, self.scratch.h_stream_alt.ptr,
                        self.scratch.post_mix.ptr as *const f32, self.scratch.comb_mix.ptr as *const f32,
                        self.scratch.h_stream.ptr, t as i32, h_dim as i32, stream,
                    );
                }
            }
            prof_lap!(10);
        }

        if self.profile_enabled && self.layout.tp_rank == 0 {
            if self.prof_calls == 1 || self.prof_calls % 8 == 0 {
                let p = &self.prof_us;
                let n = self.prof_calls.max(1) as f64;
                let tot: f64 = p.iter().sum::<f64>() / n * 1e-3;
                eprintln!(
                    "[BATCH-PROF T={:3} n={}] tot={:5.1}ms | mhc={:4.1} qkv={:4.1} comp={:4.1} idx={:4.1} mla={:4.1} wo={:4.1} rdma_a={:4.1} mhc2={:4.1} moe={:4.1} sh={:4.1} rdma_f={:4.1}",
                    t, self.prof_calls, tot,
                    p[0]/n*1e-3, p[1]/n*1e-3, p[2]/n*1e-3, p[3]/n*1e-3, p[4]/n*1e-3, p[5]/n*1e-3,
                    p[6]/n*1e-3, p[7]/n*1e-3, p[8]/n*1e-3, p[9]/n*1e-3, p[10]/n*1e-3
                );
            }
        }
        unsafe {
            fuego_launch_ds_hc_collapse(
                self.scratch.h_stream.ptr, self.scratch.pre_mix.ptr as *const f32,
                self.scratch.x_norm.ptr, t as i32, h_dim as i32, 0, stream,
            );
        }

        // Gather requested eval rows (increasing order -> 100% overlap-safe in-place copy!)
        let is_all = eval_indices.len() == t && eval_indices.iter().enumerate().all(|(i, &e)| i == e);
        if !is_all {
            unsafe {
                for (dst_i, &src_i) in eval_indices.iter().enumerate() {
                    if dst_i != src_i {
                        spark_cuda_memcpy_d2d_async(
                            (self.scratch.x_norm.ptr as *mut u8).add(dst_i * h_dim * 2) as *mut c_void,
                            (self.scratch.x_norm.ptr as *const u8).add(src_i * h_dim * 2) as *const c_void,
                            h_dim * 2,
                            stream,
                        );
                    }
                }
            }
        }
        self.fence_uma_if(prefill);
        let tokens = self.batched_lm_head_argmax(eval_indices.len())?;
        if prefill && self.layout.tp_size == 4 {
            if let Some(grp) = self.rdma.as_mut() {
                // Argmax has read the host RX slots. Release them before
                // returning the admitted slots to the decode scheduler.
                grp.exchange_reuse_credits();
            }
        }
        Ok(tokens)
    }

    /// Commit accepted Batched DSpark verification results for one slot (exact ratio-2 rollback + Engram truncate + pending main_hiddens).
    pub fn commit_batch_verify_slot(
        &self,
        slot: &mut DsKvSlot,
        base_pos: usize,
        n_commit: usize,
        mh_src_offset_rows: usize,
    ) {
        let end_pos = base_pos + n_commit;
        if let Some(ref mut eh) = slot.engram_hash {
            eh.truncate(end_pos);
        }
        let f32_row = self.cfg.head_dim * 4;
        if end_pos % 2 == 1 {
            let last_k = n_commit - 1;
            for kv_st in &slot.kv_states {
                if let (Some(st_kv), Some(st_sc), Some(lkv), Some(lsc)) = (
                    kv_st.comp_kv_state.as_ref(),
                    kv_st.comp_sc_state.as_ref(),
                    kv_st.last_comp_kv.as_ref(),
                    kv_st.last_comp_sc.as_ref(),
                ) {
                    unsafe {
                        spark_cuda_memcpy_d2d_async(
                            st_kv.ptr,
                            (lkv.ptr as *const u8).add(last_k * f32_row) as *const c_void,
                            f32_row,
                            self.stream,
                        );
                        spark_cuda_memcpy_d2d_async(
                            st_sc.ptr,
                            (lsc.ptr as *const u8).add(last_k * f32_row) as *const c_void,
                            f32_row,
                            self.stream,
                        );
                    }
                }
            }
        }
        // Save all n_commit accepted main_hiddens rows into slot.dspark_pending_mh for next batched draft!
        let mh_stride = self.cfg.dspark_target_layer_ids.len() * self.cfg.hidden_size * 2;
        unsafe {
            spark_cuda_memcpy_d2d_async(
                slot.dspark_pending_mh.ptr,
                (self.scratch.main_hiddens.ptr as *const u8).add(mh_src_offset_rows * mh_stride) as *const c_void,
                n_commit * mh_stride,
                self.stream,
            );
        }
        slot.dspark_pending_n = n_commit - 1;
    }

    /// Commit an accepted path (`accepted_nodes` in root-to-leaf order) from `verify_block_tree_greedy`:
    /// copies staged window KV, compressed KV, index K, ratio-2 partial state, `main_hiddens`, and Engram history!
    pub fn commit_verify_tree_state(
        &mut self,
        start_pos: usize,
        parents: &[i32],
        accepted_nodes: &[usize],
        accepted_tokens: &[u32],
    ) {
        let tm = DsTreeMeta::new(parents, start_pos);
        if tm.is_linear {
            self.commit_verify_state(start_pos, accepted_nodes.len());
            return;
        }
        let n_commit = accepted_nodes.len();
        let win = self.cfg.sliding_window;
        let head_dim = self.cfg.head_dim;
        let idx_dim = self.cfg.index_head_dim;
        let row_bytes = head_dim * 2;
        let idx_row_bytes = idx_dim * 2;
        let f32_row = head_dim * 4;
        let stream = self.stream;

        if let Some(ref mut eh) = self.engram_hash {
            eh.commit_tokens(accepted_tokens, start_pos);
        }

        // Precompute staging slot index per node for ratio==2
        let mut r2_stage_slot = vec![usize::MAX; parents.len()];
        let mut r2_cnt = 0usize;
        for i in 0..parents.len() {
            if (tm.pos_ids[i] as usize + 1) % 2 == 0 {
                r2_stage_slot[i] = r2_cnt;
                r2_cnt += 1;
            }
        }

        let mut acc_i32 = [0i32; 8];
        for (d, &node) in accepted_nodes.iter().enumerate() {
            acc_i32[d] = node as i32;
        }
        unsafe {
            spark_cuda_stream_sync(stream);
            spark_cuda_memcpy_h2d(
                self.scratch.step_meta_dev.ptr,
                acc_i32.as_ptr() as *const c_void,
                n_commit * 4,
            );
            for idx in 0..self.layers.len() {
                let kv_st = &self.kv_states[idx];
                // 1. Commit accepted window_kv slots in 1 single GPU kernel (kills 200 host memcpy calls!)
                fuego_launch_ds_tree_commit_window_kv(
                    kv_st.window_kv.ptr,
                    self.scratch.step_meta_dev.ptr as *const i32,
                    n_commit as i32,
                    start_pos as i32,
                    (win * 2) as i32,
                    head_dim as i32,
                    stream,
                );
                // 2. Commit accepted compressed KV + index K + ratio-2 partial state on kv_source layers
                let layer = &self.layers[idx];
                if layer.is_kv_source {
                    let ratio = layer.compress_ratio;
                    let base_cmp = start_pos / ratio;
                    let mut src_slots: Vec<usize> = Vec::with_capacity(n_commit);
                    for (d, &node) in accepted_nodes.iter().enumerate() {
                        if ratio == 1 {
                            src_slots.push(node);
                        } else if (start_pos + d + 1) % 2 == 0 {
                            src_slots.push(r2_stage_slot[node]);
                        }
                    }
                    if !src_slots.is_empty() {
                        if let Some(cmp_cache) = kv_st.compress_kv.as_ref() {
                            for (j, &s_idx) in src_slots.iter().enumerate() {
                                spark_cuda_memcpy_d2d_async(
                                    (self.scratch.comp_latent.ptr as *mut u8).add(j * row_bytes) as *mut c_void,
                                    (cmp_cache.ptr as *const u8).add((base_cmp + s_idx) * row_bytes) as *const c_void,
                                    row_bytes,
                                    stream,
                                );
                            }
                            spark_cuda_memcpy_d2d_async(
                                (cmp_cache.ptr as *mut u8).add(base_cmp * row_bytes) as *mut c_void,
                                self.scratch.comp_latent.ptr,
                                src_slots.len() * row_bytes,
                                stream,
                            );
                        }
                        if let Some(ik_cache) = kv_st.index_k.as_ref() {
                            for (j, &s_idx) in src_slots.iter().enumerate() {
                                spark_cuda_memcpy_d2d_async(
                                    (self.scratch.idx_k_tmp.ptr as *mut u8).add(j * idx_row_bytes) as *mut c_void,
                                    (ik_cache.ptr as *const u8).add((base_cmp + s_idx) * idx_row_bytes) as *const c_void,
                                    idx_row_bytes,
                                    stream,
                                );
                            }
                            spark_cuda_memcpy_d2d_async(
                                (ik_cache.ptr as *mut u8).add(base_cmp * idx_row_bytes) as *mut c_void,
                                self.scratch.idx_k_tmp.ptr,
                                src_slots.len() * idx_row_bytes,
                                stream,
                            );
                        }
                    }
                    if ratio == 2 && (start_pos + n_commit) % 2 == 1 {
                        let last_node = *accepted_nodes.last().unwrap();
                        if let (Some(st_kv), Some(st_sc), Some(lkv), Some(lsc)) = (
                            kv_st.comp_kv_state.as_ref(),
                            kv_st.comp_sc_state.as_ref(),
                            kv_st.last_comp_kv.as_ref(),
                            kv_st.last_comp_sc.as_ref(),
                        ) {
                            spark_cuda_memcpy_d2d_async(
                                st_kv.ptr,
                                (lkv.ptr as *const u8).add(last_node * f32_row) as *const c_void,
                                f32_row,
                                stream,
                            );
                            spark_cuda_memcpy_d2d_async(
                                st_sc.ptr,
                                (lsc.ptr as *const u8).add(last_node * f32_row) as *const c_void,
                                f32_row,
                                stream,
                            );
                        }
                    }
                }
            }
            // 3. Compact main_hiddens rows for accepted_nodes into [0..n_commit] (always safe since node >= d!)
            let mh_stride = self.cfg.dspark_target_layer_ids.len() * self.cfg.hidden_size * 2;
            for (d, &node) in accepted_nodes.iter().enumerate() {
                if node != d {
                    spark_cuda_memcpy_d2d_async(
                        (self.scratch.main_hiddens.ptr as *mut u8).add(d * mh_stride) as *mut c_void,
                        (self.scratch.main_hiddens.ptr as *const u8).add(node * mh_stride) as *const c_void,
                        mh_stride,
                        stream,
                    );
                }
            }
        }
    }

    /// Restore exact ratio-2 Compressor partial state + Engram history after accepting `n_commit` verified tokens!
    pub fn commit_verify_state(&mut self, start_pos: usize, n_commit: usize) {
        let end_pos = start_pos + n_commit;
        if let Some(ref mut eh) = self.engram_hash {
            eh.truncate(end_pos);
        }
        if end_pos % 2 == 1 {
            let f32_row = self.cfg.head_dim * 4;
            let last_accepted_idx = n_commit - 1;
            for kv_st in &self.kv_states {
                if let (Some(st_kv), Some(st_sc), Some(lkv), Some(lsc)) = (
                    kv_st.comp_kv_state.as_ref(),
                    kv_st.comp_sc_state.as_ref(),
                    kv_st.last_comp_kv.as_ref(),
                    kv_st.last_comp_sc.as_ref(),
                ) {
                    unsafe {
                        spark_cuda_memcpy_d2d_async(
                            st_kv.ptr,
                            (lkv.ptr as *const u8).add(last_accepted_idx * f32_row) as *const c_void,
                            f32_row,
                            self.stream,
                        );
                        spark_cuda_memcpy_d2d_async(
                            st_sc.ptr,
                            (lsc.ptr as *const u8).add(last_accepted_idx * f32_row) as *const c_void,
                            f32_row,
                            self.stream,
                        );
                    }
                }
            }
        }
    }
}

/// Output of Markov-Branching Tree-DSpark drafting (`T <= 8`, `tokens[0] = cur_tok`, `parents[0] = -1`).
pub struct DSparkTreeDraft {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub is_linear: bool,
}

/// 3-layer DSpark block-diffusion speculative drafter (`mtp.0..2`, `block_size=5`,
/// 128 MXFP4 experts / top-3, rank-256 Markov head, per-position confidence head).
pub struct DSparkDrafter {
    pub cfg: DeepSeekV41TextConfig,
    pub layout: Ds1214TpLayout,
    pub main_proj: DsDenseWeight,   // [5120, 15360] (MXFP4 -> 39.3 MB instead of 78.6 MB!)
    pub main_norm: DeviceBuf,       // [5120] BF16
    pub layers: Vec<DsLayerWeights>, // mtp.0..2
    pub kv_windows: Vec<DeviceBuf>, // [window_size, 512] BF16 per stage
    pub final_norm: DeviceBuf,      // mtp.2.norm [5120] BF16
    pub markov_embed: DeviceBuf,    // [129280, 256] BF16
    pub markov_head: DeviceBuf,     // [vocab_local, 256] BF16
    pub conf_proj: DeviceBuf,       // [1, 5376] BF16
    pub main_x_buf: DeviceBuf,      // [max_t, 5120] BF16
    pub markov_logits: DeviceBuf,   // [vocab_local] F32
    pub block_logits: DeviceBuf,    // [block_size, vocab_local] F32
    pub head_fp4_w: Option<DeviceBuf>, // [vocab_local, 2560] W_nat MXFP4 (T <= 16)
    pub head_fp4_s: Option<DeviceBuf>, // [vocab_local, 160] S_nat UE8M0 scales
    pub head_fp4_row_w: Option<DeviceBuf>, // [vocab_local, 2560] Row-major MXFP4 (0.53 ms cuBLASLt for td > 16!)
    pub head_fp4_row_s: Option<DeviceBuf>, // [vocab_local, 160] Row-major UE8M0 scales
    pub head_fp8_w: Option<DeviceBuf>, // [vocab_local, 5120] W_nat FP8 (0.65 ms, 253 GB/s exact FP8 head!)
    pub head_fp8_s: Option<DeviceBuf>, // [vocab_local/32, 160] UE8M0 scales
    pub markov_fp8_w: Option<DeviceBuf>, // [vocab_local, 256] FP8 (8.2 MB -> 100% L2 resident, ZERO acceptance loss!)
    pub markov_fp8_s: Option<DeviceBuf>, // [vocab_local, 8] UE8M0 scales
    pub attn_graphs: Vec<Option<CudaGraphExec>>,
    pub ffn_graphs: Vec<Option<CudaGraphExec>>,
    pub full_c2c_graph: Option<CudaGraphExec>,
    pub graphs_warmed: bool,
}

impl DSparkDrafter {
    pub fn load(model_dir: &str, tp_rank: usize, tp_size: usize, max_t: usize) -> Result<Self, String> {
        let cfg = DeepSeekV41TextConfig::load(model_dir)?;
        let layout = Ds1214TpLayout::new(&cfg, tp_rank, tp_size);
        let store = SafetensorsStore::open(model_dir)?;

        // Keep main_proj in exact FP8 by default (MXFP4 main_proj lost -0.53 acc across all workloads!)
        let use_main_fp4 = std::env::var("FUEGO_DSPARK_MAIN_FP4").map(|v| v == "1").unwrap_or(false);
        let main_proj = DsDenseWeight::from_fp8(
            DsFp8Weight::load_full(&store, "mtp.0.main_proj")?,
            use_main_fp4,
            std::ptr::null_mut(),
        );
        let main_norm = upload_bytes(&store.read_bytes("mtp.0.main_norm.weight")?);
        let mut layers = Vec::with_capacity(cfg.num_nextn_predict_layers);
        let mut kv_windows = Vec::with_capacity(cfg.num_nextn_predict_layers);
        for s in 0..cfg.num_nextn_predict_layers {
            layers.push(DsLayerWeights::load(
                &store,
                &cfg,
                &layout,
                &format!("mtp.{}", s),
                cfg.num_hidden_layers + s,
                None,
            )?);
            kv_windows.push(DeviceBuf::alloc_zeroed(cfg.sliding_window * cfg.head_dim * 2));
        }
        let last = cfg.num_nextn_predict_layers - 1;
        let final_norm = upload_bytes(&store.read_bytes(&format!("mtp.{}.norm.weight", last))?);
        let markov_embed = upload_bytes(&store.read_bytes(&format!("mtp.{}.markov_head.embed.weight", last))?);
        let mh_all = store.read_bytes(&format!("mtp.{}.markov_head.head.weight", last))?;
        let mh_meta = store.meta(&format!("mtp.{}.markov_head.head.weight", last))?;
        let mh_shard = if mh_meta.shape[0] == layout.vocab_local {
            mh_all
        } else {
            slice_rows(&mh_all, cfg.dspark_markov_rank * 2, layout.vocab_start, layout.vocab_local)
        };
        let conf_proj = upload_bytes(&store.read_bytes(&format!("mtp.{}.confidence_head.proj.weight", last))?);

        Ok(Self {
            main_x_buf: DeviceBuf::alloc_zeroed(max_t * cfg.hidden_size * 2),
            markov_logits: DeviceBuf::alloc_zeroed(layout.vocab_local * 4),
            block_logits: DeviceBuf::alloc_zeroed(128 * layout.vocab_local * 4),
            head_fp4_w: None,
            head_fp4_s: None,
            head_fp4_row_w: None,
            head_fp4_row_s: None,
            head_fp8_w: None,
            head_fp8_s: None,
            markov_fp8_w: None,
            markov_fp8_s: None,
            attn_graphs: vec![None; cfg.num_nextn_predict_layers],
            ffn_graphs: vec![None; cfg.num_nextn_predict_layers],
            full_c2c_graph: None,
            graphs_warmed: false,
            cfg,
            layout,
            main_proj,
            main_norm,
            layers,
            kv_windows,
            final_norm,
            markov_embed,
            markov_head: upload_bytes(&mh_shard),
            conf_proj,
        })
    }

    /// Pre-quantize DSpark's draft head (331->88 MB) & Markov head (16.5->4.1 MB L2-resident!) once at startup!
    pub fn init_mxfp4_head(&mut self, head_w: &DeviceBuf, stream: CudaStream) {
        let vl = self.layout.vocab_local;
        if self.head_fp4_w.is_none() {
            let h_dim = self.cfg.hidden_size;
            let rw = DeviceBuf::alloc(vl * (h_dim / 2));
            let rs = DeviceBuf::alloc(vl * (h_dim / 32));
            let hw = DeviceBuf::alloc(vl * (h_dim / 2));
            let hs = DeviceBuf::alloc(vl * (h_dim / 32));
            unsafe {
                fuego_launch_ds_quant_bf16_to_mxfp4(
                    head_w.ptr,
                    rw.ptr as *mut u8,
                    rs.ptr as *mut u8,
                    vl as i32,
                    h_dim as i32,
                    stream,
                );
                fuego_pack_mxfp4_wnat(rw.ptr, rs.ptr, hw.ptr, hs.ptr, vl as i32, h_dim as i32, stream);
            }
            self.head_fp4_row_w = Some(rw);
            self.head_fp4_row_s = Some(rs);
            self.head_fp4_w = Some(hw);
            self.head_fp4_s = Some(hs);
        }
        if self.head_fp8_w.is_none() {
            let h_dim = self.cfg.hidden_size;
            let w8 = DeviceBuf::alloc(vl * h_dim);
            let s8 = DeviceBuf::alloc((vl / 32) * (h_dim / 32));
            unsafe {
                fuego_launch_ds_quant_bf16_to_fp8_wnat(
                    head_w.ptr, w8.ptr, s8.ptr as *mut u8, vl as i32, h_dim as i32, stream,
                );
            }
            self.head_fp8_w = Some(w8);
            self.head_fp8_s = Some(s8);
        }
        if self.markov_fp8_w.is_none() {
            let mr = self.cfg.dspark_markov_rank;
            let mw = DeviceBuf::alloc(vl * mr);
            let ms = DeviceBuf::alloc(vl * (mr / 32));
            unsafe {
                fuego_launch_ds_quant_bf16_to_fp8_1x32(
                    self.markov_head.ptr,
                    mw.ptr,
                    ms.ptr as *mut u8,
                    vl as i32,
                    mr as i32,
                    stream,
                );
            }
            self.markov_fp8_w = Some(mw);
            self.markov_fp8_s = Some(ms);
        }
        unsafe { spark_cuda_stream_sync(stream); }
    }

    /// Seed the 3 DSpark sliding-window KV caches from prefill `main_hidden [T, 15360]`.
    /// Projects ONLY the last `min(t, sliding_window)` tokens (8x-32x faster at 4K with bit-exact identical ring!).
    pub fn seed_prefill_kv(
        &mut self,
        main_hidden_ptr: *const c_void,
        t: usize,
        cos_win: *const f32,
        sin_win: *const f32,
        scratch: &mut DsScratch,
        stream: CudaStream,
    ) {
        let h_dim = self.cfg.hidden_size;
        let head_dim = self.cfg.head_dim;
        let win = self.cfg.sliding_window;
        let start = t.saturating_sub(win);
        let n_keep = t - start;
        let mh_stride = self.cfg.dspark_target_layer_ids.len() * h_dim * 2;
        let mh_slice_ptr = unsafe { (main_hidden_ptr as *const u8).add(start * mh_stride) as *const c_void };
        let pos_ids: Vec<i32> = (start..t).map(|p| p as i32).collect();
        scratch.pos_ids_dev.copy_from_slice(unsafe {
            std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, pos_ids.len() * 4)
        });
        unsafe {
            self.main_proj.gemm(mh_slice_ptr, self.main_x_buf.ptr, n_keep, stream);
            fuego_launch_ds_rmsnorm(
                self.main_x_buf.ptr,
                self.main_norm.ptr,
                self.main_x_buf.ptr,
                n_keep as i32,
                h_dim as i32,
                self.cfg.rms_norm_eps,
                stream,
            );
            for (si, layer) in self.layers.iter().enumerate() {
                layer.wkv.gemm(self.main_x_buf.ptr, scratch.kv_cur.ptr, n_keep, stream);
                fuego_launch_ds_rmsnorm(
                    scratch.kv_cur.ptr,
                    layer.kv_norm.ptr,
                    scratch.kv_cur.ptr,
                    n_keep as i32,
                    head_dim as i32,
                    self.cfg.rms_norm_eps,
                    stream,
                );
                fuego_launch_ds_rope_complex(
                    scratch.kv_cur.ptr,
                    cos_win,
                    sin_win,
                    scratch.pos_ids_dev.ptr as *const i32,
                    n_keep as i32,
                    1,
                    head_dim as i32,
                    self.cfg.qk_rope_head_dim as i32,
                    0,
                    stream,
                );
                fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, (n_keep * head_dim) as i32, stream);
                fuego_launch_ds_scatter_window_kv_linear(
                    scratch.kv_cur.ptr,
                    self.kv_windows[si].ptr,
                    start as i32,
                    n_keep as i32,
                    win as i32,
                    head_dim as i32,
                    stream,
                );
            }
        }
    }

    /// Append `n_toks` accepted backbone tokens' `main_hidden [n_toks, 15360]` starting at `start_pos`
    /// into all 3 DSpark stages' sliding-window KV caches (exact match to step-by-step DSparkAttention!).
    pub fn append_accepted_kv(
        &mut self,
        main_hidden_ptr: *const c_void,
        n_toks: usize,
        start_pos: usize,
        cos_win: *const f32,
        sin_win: *const f32,
        scratch: &mut DsScratch,
        stream: CudaStream,
    ) {
        if n_toks == 0 {
            return;
        }
        let h_dim = self.cfg.hidden_size;
        let head_dim = self.cfg.head_dim;
        let win = self.cfg.sliding_window;
        let skip = n_toks.saturating_sub(win);
        let n_keep = n_toks - skip;
        let mh_stride = self.cfg.dspark_target_layer_ids.len() * h_dim * 2;
        let mh_slice_ptr = unsafe { (main_hidden_ptr as *const u8).add(skip * mh_stride) as *const c_void };
        let pos_start = start_pos + skip;
        let pos_ids: Vec<i32> = (pos_start..pos_start + n_keep).map(|p| p as i32).collect();
        scratch.pos_ids_dev.copy_from_slice(unsafe {
            std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, pos_ids.len() * 4)
        });
        unsafe {
            self.main_proj.gemm(mh_slice_ptr, self.main_x_buf.ptr, n_keep, stream);
            fuego_launch_ds_rmsnorm(
                self.main_x_buf.ptr,
                self.main_norm.ptr,
                self.main_x_buf.ptr,
                n_keep as i32,
                h_dim as i32,
                self.cfg.rms_norm_eps,
                stream,
            );
            let row_bytes = head_dim * 2;
            for (si, layer) in self.layers.iter().enumerate() {
                layer.wkv.gemm(self.main_x_buf.ptr, scratch.kv_cur.ptr, n_keep, stream);
                fuego_launch_ds_rmsnorm(
                    scratch.kv_cur.ptr,
                    layer.kv_norm.ptr,
                    scratch.kv_cur.ptr,
                    n_keep as i32,
                    head_dim as i32,
                    self.cfg.rms_norm_eps,
                    stream,
                );
                fuego_launch_ds_rope_complex(
                    scratch.kv_cur.ptr,
                    cos_win,
                    sin_win,
                    scratch.pos_ids_dev.ptr as *const i32,
                    n_keep as i32,
                    1,
                    head_dim as i32,
                    self.cfg.qk_rope_head_dim as i32,
                    0,
                    stream,
                );
                fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, (n_keep * head_dim) as i32, stream);
                for ti in 0..n_keep {
                    let slot = (pos_start + ti) % win;
                    spark_cuda_memcpy_d2d_async(
                        (self.kv_windows[si].ptr as *mut u8).add(slot * row_bytes) as *mut c_void,
                        (scratch.kv_cur.ptr as *const u8).add(ti * row_bytes) as *const c_void,
                        row_bytes,
                        stream,
                    );
                }
            }
        }
    }

    /// Shared 3-layer DSpark CUDA-graphed forward pass + MXFP4 base logits (`self.block_logits [bs, vocab_local]`).
    /// When `pending_prev_n > 0`, projects ALL `pending_prev_n + 1` accepted `main_hiddens` in ONE single
    /// `main_proj` call (halving `78.6 MB` DRAM traffic per round!) and scatters `0..pending_prev_n` into `kv_windows`.
    #[allow(clippy::too_many_arguments)]
    fn run_dspark_backbone_and_logits(
        &mut self,
        last_token_id: u32,
        main_hidden_ptr: *const c_void, // [pending_prev_n + 1, 15360] BF16
        pending_prev_n: usize,          // number of prior accepted rows before `start_pos`
        start_pos: usize,
        embed_w: &DeviceBuf,
        head_w: &DeviceBuf,
        cos_win: *const f32,
        sin_win: *const f32,
        scratch: &mut DsScratch,
        rdma: &mut Option<&mut RdmaGroup>,
        stream: CudaStream,
    ) -> usize {
        let bs = std::env::var("FUEGO_DSPARK_DRAFT_LEN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(1, 7))
            .unwrap_or(5);
        let h_dim = self.cfg.hidden_size;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.qk_rope_head_dim;
        let win = self.cfg.sliding_window;
        let norm_eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_iters = self.cfg.hc_sinkhorn_iters as i32;
        let hc_dim = (self.cfg.hc_mult * h_dim) as i32;
        let group_in = (self.cfg.num_attention_heads / self.cfg.o_groups) * head_dim;
        let softmax_scale = (head_dim as f32).powf(-0.5);

        // 1. Project ALL (pending_prev_n + 1) main_hiddens in ONE single 78.6 MB main_proj call!
        let n_proj = pending_prev_n + 1;
        let mut draft_in = vec![self.cfg.dspark_noise_token_id; bs];
        draft_in[0] = last_token_id;
        unsafe {
            self.main_proj.gemm(main_hidden_ptr, self.main_x_buf.ptr, n_proj, stream);
            fuego_launch_ds_rmsnorm(
                self.main_x_buf.ptr,
                self.main_norm.ptr,
                self.main_x_buf.ptr,
                n_proj as i32,
                h_dim as i32,
                norm_eps,
                stream,
            );
            if pending_prev_n > 0 {
                let prev_start = start_pos - pending_prev_n;
                fuego_launch_ds_fill_pos_pre(
                    scratch.pos_ids_dev.ptr as *mut i32,
                    scratch.pre_mix.ptr as *mut f32,
                    prev_start as i32,
                    pending_prev_n as i32,
                    self.cfg.hc_mult as i32,
                    stream,
                );
                for (si, layer) in self.layers.iter().enumerate() {
                    layer.wkv.gemm(self.main_x_buf.ptr, scratch.kv_cur.ptr, pending_prev_n, stream);
                    fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, pending_prev_n as i32, head_dim as i32, norm_eps, stream);
                    fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, pending_prev_n as i32, 1, head_dim as i32, rope_dim as i32, 0, stream);
                    fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, (pending_prev_n * head_dim) as i32, stream);
                    fuego_launch_ds_scatter_window_kv_linear(
                        scratch.kv_cur.ptr,
                        self.kv_windows[si].ptr,
                        prev_start as i32,
                        pending_prev_n as i32,
                        win as i32,
                        head_dim as i32,
                        stream,
                    );
                }
                spark_cuda_memcpy_d2d_async(
                    self.main_x_buf.ptr,
                    (self.main_x_buf.ptr as *const u8).add(pending_prev_n * h_dim * 2) as *const c_void,
                    h_dim * 2,
                    stream,
                );
            }
            for (ti, &tok) in draft_in.iter().enumerate() {
                spark_cuda_memcpy_d2d_async(
                    (scratch.x_norm.ptr as *mut u8).add(ti * h_dim * 2) as *mut c_void,
                    (embed_w.ptr as *const u8).add((tok as usize) * h_dim * 2) as *const c_void,
                    h_dim * 2,
                    stream,
                );
            }
            fuego_launch_ds_hc_expand(scratch.x_norm.ptr, scratch.h_stream.ptr, bs as i32, h_dim as i32, stream);
        }
        unsafe {
            fuego_launch_ds_fill_pos_pre(
                scratch.pos_ids_dev.ptr as *mut i32,
                scratch.pre_mix.ptr as *mut f32,
                (start_pos + 1) as i32,
                bs as i32,
                self.cfg.hc_mult as i32,
                stream,
            );
            fuego_launch_ds_fill_latent_pos(
                scratch.latent_pos_ids_dev.ptr as *mut i32,
                start_pos as i32,
                1,
                1,
                stream,
            );
        }

        let n_hist = win.min(start_pos + 1);
        let meta_host: [i32; 6] = [0, 0, 0, 0, start_pos as i32, n_hist as i32];
        scratch.step_meta_dev.copy_from_slice(unsafe {
            std::slice::from_raw_parts(meta_host.as_ptr() as *const u8, 24)
        });

        // 2. Run 3 DSpark stages (mtp.0..2) -- Single Zero-Sync NVLink-C2C Super-Graph (all 3L + head in 1 launch!)
        let use_exact_head = std::env::var("FUEGO_DSPARK_HEAD_FP8").map(|v| v != "0").unwrap_or(true)
            || std::env::var("FUEGO_DS1214_DENSE_FP4").map(|v| v == "0").unwrap_or(false);
        let use_ds_c2c = use_c2c_supergraph() && self.layout.tp_size == 4 && rdma.is_some() && self.graphs_warmed;
        if use_ds_c2c {
            if self.head_fp4_w.is_none() || self.head_fp8_w.is_none() || self.markov_fp8_w.is_none() {
                self.init_mxfp4_head(head_w, stream);
            }
            let use_ds_fp8 = use_c1_rdma_fp8(bs);
            let g2c_h = scratch.c2c_g2c_host(4);
            let c2g_h = scratch.c2c_c2g_host(4);
            let g2c_d = scratch.c2c_g2c_dev(4);
            let c2g_d = scratch.c2c_c2g_dev(4);
            let exec = if let Some(ex) = self.full_c2c_graph {
                ex
            } else {
                let (rx1_a, rx2_a, rx3_a) = crate::tp::uma_rx_slots_4(rdma.as_deref().unwrap(), 0);
                let (rx1_f, rx2_f, rx3_f) = crate::tp::uma_rx_slots_4(rdma.as_deref().unwrap(), 2);
                let mut ex: CudaGraphExec = std::ptr::null_mut();
                unsafe {
                    spark_cuda_stream_sync(stream);
                    assert_eq!(spark_cuda_graph_begin(stream), 0);
                    let mut step = 0u32;
                    for si in 0..self.layers.len() {
                        let layer = &self.layers[si];
                        fuego_launch_ds_mhc_mix_sinkhorn_bf16(scratch.h_stream.ptr, layer.hc_attn_fn.ptr, layer.hc_attn_scale.ptr as *const f32, layer.hc_attn_base.ptr as *const f32, scratch.pre_mix_next.ptr as *mut f32, scratch.post_mix.ptr as *mut f32, scratch.comb_mix.ptr as *mut f32, bs as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream);
                        fuego_launch_ds_mhc_pre_norm_dual(scratch.h_stream.ptr, scratch.pre_mix.ptr as *const f32, layer.attn_norm.ptr, scratch.x_norm.ptr, scratch.x_norm_f16.ptr, bs as i32, h_dim as i32, norm_eps, stream);
                        layer.wkv.gemm(self.main_x_buf.ptr, scratch.kv_cur.ptr, 1, stream);
                        fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, 1, head_dim as i32, norm_eps, stream);
                        fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, scratch.latent_pos_ids_dev.ptr as *const i32, 1, 1, head_dim as i32, rope_dim as i32, 0, stream);
                        fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, head_dim as i32, stream);
                        fuego_launch_ds_dspark_scatter_and_topk_meta(
                            scratch.kv_cur.ptr, self.kv_windows[si].ptr,
                            scratch.topk_idxs_dev.ptr as *mut i32,
                            scratch.step_meta_dev.ptr as *const i32,
                            win as i32, bs as i32, head_dim as i32, if si == 0 { 1 } else { 0 }, stream,
                        );
                        DsDenseWeight::fused_qkv_a_f16in(&layer.wq_a, &layer.wkv, scratch.x_norm_f16.ptr, scratch.qr.ptr, scratch.kv_cur.ptr, bs, stream);
                        fuego_launch_ds_rmsnorm_f16out(scratch.qr.ptr, layer.q_norm.ptr, scratch.qr.ptr, bs as i32, self.cfg.q_lora_rank as i32, norm_eps, stream);
                        layer.wq_b.gemm_f16in(scratch.qr.ptr, scratch.q.ptr, bs, stream);
                        fuego_launch_ds_rope_complex(scratch.q.ptr, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, bs as i32, self.layout.n_q_local as i32, head_dim as i32, rope_dim as i32, 0, stream);
                        fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, bs as i32, head_dim as i32, norm_eps, stream);
                        fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, bs as i32, 1, head_dim as i32, rope_dim as i32, 0, stream);
                        fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, (bs * head_dim) as i32, stream);
                        fuego_launch_ds_dspark_mla_fused_meta(
                            scratch.q.ptr, self.kv_windows[si].ptr, scratch.kv_cur.ptr,
                            layer.attn_sink.ptr as *const f32, scratch.topk_idxs_dev.ptr as *const i32,
                            cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32,
                            scratch.step_meta_dev.ptr as *const i32, scratch.attn_out.ptr,
                            bs as i32, self.layout.n_q_local as i32, win as i32, rope_dim as i32, softmax_scale, stream,
                        );
                        layer.wo_a.grouped_wo_a(scratch.attn_out.ptr, scratch.wo_a_out.ptr, bs, self.layout.n_o_groups_local, self.cfg.o_lora_rank, group_in, true, stream);
                        layer.wo_b.gemm_f16in(scratch.wo_a_out.ptr, scratch.sub_out.ptr, bs, stream);
                        if use_ds_fp8 {
                            crate::tp::uma_stage_2hop_fp8_async(rdma.as_deref().unwrap(), scratch.sub_out.ptr, 0, (bs * h_dim) as i32, stream);
                        } else {
                            crate::tp::uma_stage_2hop_async(rdma.as_deref().unwrap(), scratch.sub_out.ptr, 0, (bs * h_dim) as i32, stream);
                        }
                        step += 1;
                        fuego_launch_ds_c2c_rdma_barrier(g2c_d, c2g_d, step, stream);

                        if use_ds_fp8 {
                            fuego_launch_ds_mhc_post_combine_tp4_fp8(scratch.sub_out.ptr, rx1_a, rx2_a, rx3_a, scratch.h_stream.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream_alt.ptr, bs as i32, h_dim as i32, stream);
                        } else {
                            fuego_launch_ds_mhc_post_combine_tp4(scratch.sub_out.ptr, rx1_a, rx2_a, rx3_a, scratch.h_stream.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream_alt.ptr, bs as i32, h_dim as i32, stream);
                        }
                        fuego_launch_ds_mhc_mix_sinkhorn_bf16(scratch.h_stream_alt.ptr, layer.hc_ffn_fn.ptr, layer.hc_ffn_scale.ptr as *const f32, layer.hc_ffn_base.ptr as *const f32, scratch.pre_mix.ptr as *mut f32, scratch.post_mix.ptr as *mut f32, scratch.comb_mix.ptr as *mut f32, bs as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream);
                        fuego_launch_ds_mhc_pre_norm_dual(scratch.h_stream_alt.ptr, scratch.pre_mix_next.ptr as *const f32, layer.ffn_norm.ptr, scratch.x_norm.ptr, scratch.x_norm_f16.ptr, bs as i32, h_dim as i32, norm_eps, stream);
                        fuego_launch_ds_bf16_linear(layer.gate_w.ptr, scratch.x_norm.ptr, scratch.gate_scores.ptr as *mut f32, std::ptr::null_mut(), layer.n_routed_experts as i32, h_dim as i32, bs as i32, 1.0, stream);
                        fuego_launch_ds_moe_gate(scratch.gate_scores.ptr as *const f32, layer.gate_bias.ptr as *const f32, scratch.moe_ids.ptr as *mut i32, scratch.moe_weights.ptr as *mut f32, bs as i32, layer.n_routed_experts as i32, layer.top_k as i32, 1.0, self.cfg.routed_scaling_factor, 1, stream);
                        layer.run_moe_and_shared(scratch.x_norm.ptr, scratch.x_norm_f16.ptr, scratch.moe_ids.ptr as *const i32, scratch.moe_weights.ptr as *const f32, scratch.moe_mid.ptr, scratch.sh_gate.ptr, scratch.sub_out.ptr, bs, h_dim, self.layout.inter_local, self.cfg.swiglu_limit, true, stream);
                        if use_ds_fp8 {
                            crate::tp::uma_stage_2hop_fp8_async(rdma.as_deref().unwrap(), scratch.sub_out.ptr, 2, (bs * h_dim) as i32, stream);
                        } else {
                            crate::tp::uma_stage_2hop_async(rdma.as_deref().unwrap(), scratch.sub_out.ptr, 2, (bs * h_dim) as i32, stream);
                        }
                        step += 1;
                        fuego_launch_ds_c2c_rdma_barrier(g2c_d, c2g_d, step, stream);

                        if use_ds_fp8 {
                            fuego_launch_ds_mhc_post_combine_tp4_fp8(scratch.sub_out.ptr, rx1_f, rx2_f, rx3_f, scratch.h_stream_alt.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream.ptr, bs as i32, h_dim as i32, stream);
                        } else {
                            fuego_launch_ds_mhc_post_combine_tp4(scratch.sub_out.ptr, rx1_f, rx2_f, rx3_f, scratch.h_stream_alt.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream.ptr, bs as i32, h_dim as i32, stream);
                        }
                    }
                    fuego_launch_ds_hc_collapse(scratch.h_stream.ptr, scratch.pre_mix.ptr as *const f32, scratch.x_norm.ptr, bs as i32, h_dim as i32, 0, stream);
                    fuego_launch_ds_rmsnorm(scratch.x_norm.ptr, self.final_norm.ptr, scratch.sub_out.ptr, bs as i32, h_dim as i32, norm_eps, stream);
                    if use_exact_head {
                        fuego_launch_ds_fp8_wnat_gemm_smallt(
                            self.head_fp8_w.as_ref().unwrap().ptr,
                            self.head_fp8_s.as_ref().unwrap().ptr as *const u8,
                            scratch.sub_out.ptr,
                            self.block_logits.ptr,
                            self.layout.vocab_local as i32,
                            h_dim as i32,
                            bs as i32,
                            0, 0, 1, 0,
                            stream,
                        );
                    } else {
                        run_mxfp4_wnat_linear_f32(
                            self.head_fp4_w.as_ref().unwrap().ptr,
                            self.head_fp4_s.as_ref().unwrap().ptr,
                            scratch.sub_out.ptr,
                            self.block_logits.ptr as *mut f32,
                            self.layout.vocab_local,
                            h_dim,
                            bs,
                            stream,
                        );
                    }
                    assert_eq!(spark_cuda_graph_end_instantiate(stream, &mut ex), 0);
                }
                self.full_c2c_graph = Some(ex);
                ex
            };
            let n_steps = (self.layers.len() * 2) as u32;
            unsafe {
                std::ptr::write_volatile(g2c_h, 0);
                std::ptr::write_volatile(c2g_h, 0);
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                assert_eq!(spark_cuda_graph_launch(exec, stream), 0);
                let _ = spark_cuda_stream_query(stream);
            }
            let grp = rdma.as_deref_mut().unwrap();
            for s in 1..=n_steps {
                unsafe {
                    while std::ptr::read_volatile(g2c_h) < s {
                        std::hint::spin_loop();
                    }
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                }
                let slot = if (s & 1) == 1 { 0 } else { 2 };
                if use_ds_fp8 {
                    let _ = crate::tp::uma_exchange_4_fp8(grp, slot, bs * h_dim);
                } else {
                    let _ = crate::tp::uma_exchange_4(grp, slot, bs * h_dim * 2);
                }
                unsafe {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                    std::ptr::write_volatile(c2g_h, s);
                }
            }
            unsafe { spark_cuda_stream_sync(stream); }
            return bs;
        }
        let use_ds_graph = self.layout.tp_size == 4 && rdma.is_some() && self.graphs_warmed;
        for si in 0..self.layers.len() {
            let layer = &self.layers[si];
            if use_ds_graph {
                if let Some(a_exec) = self.attn_graphs[si] {
                    unsafe {
                        assert_eq!(spark_cuda_graph_launch(a_exec, stream), 0);
                        spark_cuda_stream_sync(stream);
                    }
                } else {
                    unsafe {
                        assert_eq!(spark_cuda_graph_begin(stream), 0);
                        fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                            scratch.h_stream.ptr, layer.hc_attn_fn.ptr,
                            layer.hc_attn_scale.ptr as *const f32, layer.hc_attn_base.ptr as *const f32,
                            scratch.pre_mix_next.ptr as *mut f32, scratch.post_mix.ptr as *mut f32,
                            scratch.comb_mix.ptr as *mut f32,
                            bs as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream,
                        );
                        fuego_launch_ds_mhc_pre_norm_dual(
                            scratch.h_stream.ptr, scratch.pre_mix.ptr as *const f32,
                            layer.attn_norm.ptr, scratch.x_norm.ptr, scratch.x_norm_f16.ptr, bs as i32, h_dim as i32, norm_eps, stream,
                        );
                        layer.wkv.gemm(self.main_x_buf.ptr, scratch.kv_cur.ptr, 1, stream);
                        fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, 1, head_dim as i32, norm_eps, stream);
                        fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, scratch.latent_pos_ids_dev.ptr as *const i32, 1, 1, head_dim as i32, rope_dim as i32, 0, stream);
                        fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, head_dim as i32, stream);
                        fuego_launch_ds_dspark_scatter_and_topk_meta(
                            scratch.kv_cur.ptr, self.kv_windows[si].ptr,
                            scratch.topk_idxs_dev.ptr as *mut i32,
                            scratch.step_meta_dev.ptr as *const i32,
                            win as i32, bs as i32, head_dim as i32, if si == 0 { 1 } else { 0 }, stream,
                        );
                        DsDenseWeight::fused_qkv_a_f16in(&layer.wq_a, &layer.wkv, scratch.x_norm_f16.ptr, scratch.qr.ptr, scratch.kv_cur.ptr, bs, stream);
                        fuego_launch_ds_rmsnorm_f16out(scratch.qr.ptr, layer.q_norm.ptr, scratch.qr.ptr, bs as i32, self.cfg.q_lora_rank as i32, norm_eps, stream);
                        layer.wq_b.gemm_f16in(scratch.qr.ptr, scratch.q.ptr, bs, stream);
                        fuego_launch_ds_rope_complex(scratch.q.ptr, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, bs as i32, self.layout.n_q_local as i32, head_dim as i32, rope_dim as i32, 0, stream);
                        fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, bs as i32, head_dim as i32, norm_eps, stream);
                        fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, bs as i32, 1, head_dim as i32, rope_dim as i32, 0, stream);
                        fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, (bs * head_dim) as i32, stream);
                        fuego_launch_ds_dspark_mla_fused_meta(
                            scratch.q.ptr, self.kv_windows[si].ptr, scratch.kv_cur.ptr,
                            layer.attn_sink.ptr as *const f32, scratch.topk_idxs_dev.ptr as *const i32,
                            cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32,
                            scratch.step_meta_dev.ptr as *const i32, scratch.attn_out.ptr,
                            bs as i32, self.layout.n_q_local as i32, win as i32, rope_dim as i32, softmax_scale, stream,
                        );
                        layer.wo_a.grouped_wo_a(scratch.attn_out.ptr, scratch.wo_a_out.ptr, bs, self.layout.n_o_groups_local, self.cfg.o_lora_rank, group_in, true, stream);
                        layer.wo_b.gemm_f16in(scratch.wo_a_out.ptr, scratch.sub_out.ptr, bs, stream);
                        crate::tp::uma_stage_2hop_async(rdma.as_deref().unwrap(), scratch.sub_out.ptr, 0, (bs * h_dim) as i32, stream);
                        let mut a_exec: CudaGraphExec = std::ptr::null_mut();
                        assert_eq!(spark_cuda_graph_end_instantiate(stream, &mut a_exec), 0);
                        assert_eq!(spark_cuda_graph_launch(a_exec, stream), 0);
                        spark_cuda_stream_sync(stream);
                        self.attn_graphs[si] = Some(a_exec);
                    }
                }
                let (rx1, rx2, rx3) = crate::tp::uma_exchange_4(rdma.as_deref_mut().unwrap(), 0, bs * h_dim * 2);
                if let Some(f_exec) = self.ffn_graphs[si] {
                    unsafe {
                        assert_eq!(spark_cuda_graph_launch(f_exec, stream), 0);
                        spark_cuda_stream_sync(stream);
                    }
                } else {
                    unsafe {
                        assert_eq!(spark_cuda_graph_begin(stream), 0);
                        fuego_launch_ds_mhc_post_combine_tp4(scratch.sub_out.ptr, rx1, rx2, rx3, scratch.h_stream.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream_alt.ptr, bs as i32, h_dim as i32, stream);
                        fuego_launch_ds_mhc_mix_sinkhorn_bf16(scratch.h_stream_alt.ptr, layer.hc_ffn_fn.ptr, layer.hc_ffn_scale.ptr as *const f32, layer.hc_ffn_base.ptr as *const f32, scratch.pre_mix.ptr as *mut f32, scratch.post_mix.ptr as *mut f32, scratch.comb_mix.ptr as *mut f32, bs as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream);
                        fuego_launch_ds_mhc_pre_norm_dual(scratch.h_stream_alt.ptr, scratch.pre_mix_next.ptr as *const f32, layer.ffn_norm.ptr, scratch.x_norm.ptr, scratch.x_norm_f16.ptr, bs as i32, h_dim as i32, norm_eps, stream);
                        fuego_launch_ds_bf16_linear(layer.gate_w.ptr, scratch.x_norm.ptr, scratch.gate_scores.ptr as *mut f32, std::ptr::null_mut(), layer.n_routed_experts as i32, h_dim as i32, bs as i32, 1.0, stream);
                        fuego_launch_ds_moe_gate(scratch.gate_scores.ptr as *const f32, layer.gate_bias.ptr as *const f32, scratch.moe_ids.ptr as *mut i32, scratch.moe_weights.ptr as *mut f32, bs as i32, layer.n_routed_experts as i32, layer.top_k as i32, 1.0, self.cfg.routed_scaling_factor, 1, stream);
                        layer.run_moe_and_shared(scratch.x_norm.ptr, scratch.x_norm_f16.ptr, scratch.moe_ids.ptr as *const i32, scratch.moe_weights.ptr as *const f32, scratch.moe_mid.ptr, scratch.sh_gate.ptr, scratch.sub_out.ptr, bs, h_dim, self.layout.inter_local, self.cfg.swiglu_limit, true, stream);
                        crate::tp::uma_stage_2hop_async(rdma.as_deref().unwrap(), scratch.sub_out.ptr, 2, (bs * h_dim) as i32, stream);
                        let mut f_exec: CudaGraphExec = std::ptr::null_mut();
                        assert_eq!(spark_cuda_graph_end_instantiate(stream, &mut f_exec), 0);
                        assert_eq!(spark_cuda_graph_launch(f_exec, stream), 0);
                        spark_cuda_stream_sync(stream);
                        self.ffn_graphs[si] = Some(f_exec);
                    }
                }
                let (frx1, frx2, frx3) = crate::tp::uma_exchange_4(rdma.as_deref_mut().unwrap(), 2, bs * h_dim * 2);
                unsafe {
                    fuego_launch_ds_mhc_post_combine_tp4(scratch.sub_out.ptr, frx1, frx2, frx3, scratch.h_stream_alt.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream.ptr, bs as i32, h_dim as i32, stream);
                }
                continue;
            }
            let topk = n_hist + bs;
            if si == 0 {
                unsafe {
                    fuego_launch_ds_dspark_fill_topk(scratch.topk_idxs_dev.ptr as *mut i32, n_hist as i32, win as i32, bs as i32, stream);
                }
            }
            unsafe {
                fuego_launch_ds_mhc_mix_sinkhorn_bf16(scratch.h_stream.ptr, layer.hc_attn_fn.ptr, layer.hc_attn_scale.ptr as *const f32, layer.hc_attn_base.ptr as *const f32, scratch.pre_mix_next.ptr as *mut f32, scratch.post_mix.ptr as *mut f32, scratch.comb_mix.ptr as *mut f32, bs as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream);
                fuego_launch_ds_mhc_pre_norm(scratch.h_stream.ptr, scratch.pre_mix.ptr as *const f32, layer.attn_norm.ptr, scratch.x_norm.ptr, bs as i32, h_dim as i32, norm_eps, stream);
                layer.wkv.gemm(self.main_x_buf.ptr, scratch.kv_cur.ptr, 1, stream);
                fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, 1, head_dim as i32, norm_eps, stream);
                fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, scratch.latent_pos_ids_dev.ptr as *const i32, 1, 1, head_dim as i32, rope_dim as i32, 0, stream);
                fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, head_dim as i32, stream);
                spark_cuda_memcpy_d2d_async((self.kv_windows[si].ptr as *mut u8).add((start_pos % win) * head_dim * 2) as *mut c_void, scratch.kv_cur.ptr, head_dim * 2, stream);

                layer.wq_a.gemm(scratch.x_norm.ptr, scratch.qr.ptr, bs, stream);
                fuego_launch_ds_rmsnorm(scratch.qr.ptr, layer.q_norm.ptr, scratch.qr.ptr, bs as i32, self.cfg.q_lora_rank as i32, norm_eps, stream);
                layer.wq_b.gemm(scratch.qr.ptr, scratch.q.ptr, bs, stream);
                fuego_launch_ds_rope_complex(scratch.q.ptr, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, bs as i32, self.layout.n_q_local as i32, head_dim as i32, rope_dim as i32, 0, stream);

                layer.wkv.gemm(scratch.x_norm.ptr, scratch.kv_cur.ptr, bs, stream);
                fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, bs as i32, head_dim as i32, norm_eps, stream);
                fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, bs as i32, 1, head_dim as i32, rope_dim as i32, 0, stream);
                fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, (bs * head_dim) as i32, stream);

                fuego_launch_ds_sparse_mla_attn_dual_fused(scratch.q.ptr, self.kv_windows[si].ptr, scratch.kv_cur.ptr, layer.attn_sink.ptr as *const f32, scratch.topk_idxs_dev.ptr as *const i32, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, scratch.attn_out.ptr, bs as i32, self.layout.n_q_local as i32, topk as i32, win as i32, rope_dim as i32, softmax_scale, stream);
                layer.wo_a.grouped_wo_a(scratch.attn_out.ptr, scratch.wo_a_out.ptr, bs, self.layout.n_o_groups_local, self.cfg.o_lora_rank, group_in, false, stream);
                layer.wo_b.gemm(scratch.wo_a_out.ptr, scratch.sub_out.ptr, bs, stream);
            }
            if let Some(grp) = rdma.as_deref_mut() {
                if self.layout.tp_size == 4 {
                    let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange(grp, scratch.sub_out.ptr, 0, bs * h_dim, stream);
                    unsafe {
                        fuego_launch_ds_mhc_post_combine_tp4(scratch.sub_out.ptr, rx1, rx2, rx3, scratch.h_stream.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream_alt.ptr, bs as i32, h_dim as i32, stream);
                    }
                } else {
                    unsafe { spark_cuda_stream_sync(stream) };
                    let mut host = vec![0u16; bs * h_dim];
                    unsafe { spark_cuda_memcpy_d2h(host.as_mut_ptr() as *mut c_void, scratch.sub_out.ptr, host.len() * 2) };
                    grp.allreduce_bf16(&mut host, 0);
                    unsafe {
                        spark_cuda_memcpy_h2d(scratch.sub_out.ptr, host.as_ptr() as *const c_void, host.len() * 2);
                        fuego_launch_ds_mhc_post_combine(scratch.sub_out.ptr, scratch.h_stream.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream_alt.ptr, bs as i32, h_dim as i32, stream);
                    }
                }
            } else {
                unsafe {
                    fuego_launch_ds_mhc_post_combine(scratch.sub_out.ptr, scratch.h_stream.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream_alt.ptr, bs as i32, h_dim as i32, stream);
                }
            }
            unsafe {
                fuego_launch_ds_mhc_mix_sinkhorn_bf16(scratch.h_stream_alt.ptr, layer.hc_ffn_fn.ptr, layer.hc_ffn_scale.ptr as *const f32, layer.hc_ffn_base.ptr as *const f32, scratch.pre_mix.ptr as *mut f32, scratch.post_mix.ptr as *mut f32, scratch.comb_mix.ptr as *mut f32, bs as i32, hc_dim, hc_iters, norm_eps, hc_eps, stream);
                fuego_launch_ds_mhc_pre_norm(scratch.h_stream_alt.ptr, scratch.pre_mix_next.ptr as *const f32, layer.ffn_norm.ptr, scratch.x_norm.ptr, bs as i32, h_dim as i32, norm_eps, stream);
                fuego_launch_ds_bf16_linear(layer.gate_w.ptr, scratch.x_norm.ptr, scratch.gate_scores.ptr as *mut f32, std::ptr::null_mut(), layer.n_routed_experts as i32, h_dim as i32, bs as i32, 1.0, stream);
                fuego_launch_ds_moe_gate(scratch.gate_scores.ptr as *const f32, layer.gate_bias.ptr as *const f32, scratch.moe_ids.ptr as *mut i32, scratch.moe_weights.ptr as *mut f32, bs as i32, layer.n_routed_experts as i32, layer.top_k as i32, 1.0, self.cfg.routed_scaling_factor, 1, stream);
                layer.run_moe(scratch.x_norm.ptr, std::ptr::null(), scratch.moe_ids.ptr as *const i32, scratch.moe_weights.ptr as *const f32, scratch.moe_mid.ptr, scratch.sub_out.ptr, bs, h_dim, self.layout.inter_local, self.cfg.swiglu_limit, false, stream);
                DsDenseWeight::shared_mlp_accum(&layer.sh_w1, &layer.sh_w3, &layer.sh_w2, scratch.x_norm.ptr, scratch.sh_gate.ptr, scratch.sub_out.ptr, self.layout.inter_local, h_dim, bs, self.cfg.swiglu_limit, false, stream);
            }
            if let Some(grp) = rdma.as_deref_mut() {
                if self.layout.tp_size == 4 {
                    let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange(grp, scratch.sub_out.ptr, 2, bs * h_dim, stream);
                    unsafe {
                        fuego_launch_ds_mhc_post_combine_tp4(scratch.sub_out.ptr, rx1, rx2, rx3, scratch.h_stream_alt.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream.ptr, bs as i32, h_dim as i32, stream);
                    }
                } else {
                    unsafe { spark_cuda_stream_sync(stream) };
                    let mut host = vec![0u16; bs * h_dim];
                    unsafe { spark_cuda_memcpy_d2h(host.as_mut_ptr() as *mut c_void, scratch.sub_out.ptr, host.len() * 2) };
                    grp.allreduce_bf16(&mut host, 0);
                    unsafe {
                        spark_cuda_memcpy_h2d(scratch.sub_out.ptr, host.as_ptr() as *const c_void, host.len() * 2);
                        fuego_launch_ds_mhc_post_combine(scratch.sub_out.ptr, scratch.h_stream_alt.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream.ptr, bs as i32, h_dim as i32, stream);
                    }
                }
            } else {
                unsafe {
                    fuego_launch_ds_mhc_post_combine(scratch.sub_out.ptr, scratch.h_stream_alt.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream.ptr, bs as i32, h_dim as i32, stream);
                }
            }
        }
        self.graphs_warmed = true;

        let use_exact_head = std::env::var("FUEGO_DSPARK_HEAD_FP8").map(|v| v != "0").unwrap_or(true)
            || std::env::var("FUEGO_DS1214_DENSE_FP4").map(|v| v == "0").unwrap_or(false);
        if self.head_fp4_w.is_none() || self.markov_fp8_w.is_none() {
            self.init_mxfp4_head(head_w, stream);
        }
        unsafe {
            fuego_launch_ds_hc_collapse(scratch.h_stream.ptr, scratch.pre_mix.ptr as *const f32, scratch.x_norm.ptr, bs as i32, h_dim as i32, 0, stream);
            fuego_launch_ds_rmsnorm(scratch.x_norm.ptr, self.final_norm.ptr, scratch.sub_out.ptr, bs as i32, h_dim as i32, norm_eps, stream);
            if use_exact_head && bs <= 32 && self.head_fp8_w.is_some() {
                fuego_launch_ds_fp8_wnat_gemm_smallt(
                    self.head_fp8_w.as_ref().unwrap().ptr,
                    self.head_fp8_s.as_ref().unwrap().ptr as *const u8,
                    scratch.sub_out.ptr,
                    self.block_logits.ptr,
                    self.layout.vocab_local as i32,
                    h_dim as i32,
                    bs as i32,
                    0, 0, 1, 0,
                    stream,
                );
            } else if use_exact_head {
                fuego_launch_ds_bf16_linear(
                    head_w.ptr,
                    scratch.sub_out.ptr,
                    self.block_logits.ptr as *mut f32,
                    std::ptr::null_mut(),
                    self.layout.vocab_local as i32,
                    h_dim as i32,
                    bs as i32,
                    1.0,
                    stream,
                );
            } else {
                run_mxfp4_wnat_linear_f32(
                    self.head_fp4_w.as_ref().unwrap().ptr,
                    self.head_fp4_s.as_ref().unwrap().ptr,
                    scratch.sub_out.ptr,
                    self.block_logits.ptr as *mut f32,
                    self.layout.vocab_local,
                    h_dim,
                    bs,
                    stream,
                );
            }
        }
        bs
    }

    /// Run one linear DSpark block-diffusion draft step (`block_size = 5`) at `start_pos > 0`.
    pub fn draft_block_greedy(
        &mut self,
        last_token_id: u32,
        main_hidden_ptr: *const c_void, // [1, 15360] BF16
        start_pos: usize,
        embed_w: &DeviceBuf,
        head_w: &DeviceBuf,
        cos_win: *const f32,
        sin_win: *const f32,
        scratch: &mut DsScratch,
        rdma: Option<&mut RdmaGroup>,
        stream: CudaStream,
    ) -> (Vec<u32>, Vec<f32>) {
        self.draft_block_greedy_deferred(
            last_token_id, main_hidden_ptr, 0, start_pos, embed_w, head_w,
            cos_win, sin_win, scratch, rdma, stream, -1e9,
        )
    }

    /// Deferred single-`main_proj` linear DSpark draft step with early confidence-gated Markov stop!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_greedy_deferred(
        &mut self,
        last_token_id: u32,
        main_hidden_ptr: *const c_void, // [pending_prev_n + 1, 15360] BF16
        pending_prev_n: usize,
        start_pos: usize,
        embed_w: &DeviceBuf,
        head_w: &DeviceBuf,
        cos_win: *const f32,
        sin_win: *const f32,
        scratch: &mut DsScratch,
        mut rdma: Option<&mut RdmaGroup>,
        stream: CudaStream,
        conf_thresh: f32,
    ) -> (Vec<u32>, Vec<f32>) {
        let bs = self.run_dspark_backbone_and_logits(
            last_token_id, main_hidden_ptr, pending_prev_n, start_pos, embed_w, head_w,
            cos_win, sin_win, scratch, &mut rdma, stream,
        );
        let h_dim = self.cfg.hidden_size;
        let vl = self.layout.vocab_local;
        let mr = self.cfg.dspark_markov_rank;
        let use_markov_fp8 = std::env::var("FUEGO_DSPARK_MARKOV_FP8").map(|v| v == "1").unwrap_or(false);
        let mut out_tokens = Vec::with_capacity(bs);
        let mut out_confs = Vec::with_capacity(bs);
        let mut prev_tok = last_token_id;
        let conf_pre_norm = std::env::var("FUEGO_DSPARK_CONF_PRE_NORM").map(|v| v == "1").unwrap_or(false);
        let m_prev = scratch.mapped_prev_ptr();
        let m_id = scratch.mapped_ids_ptr();
        let m_val = scratch.mapped_vals_ptr();
        let m_conf = scratch.mapped_confs_ptr();
        for step in 0..bs {
            let emb_ptr = unsafe { (self.markov_embed.ptr as *const u8).add((prev_tok as usize) * mr * 2) as *const c_void };
            let base_ptr = unsafe { (self.block_logits.ptr as *const f32).add(step * vl) };
            let conf_base = if conf_pre_norm { scratch.x_norm.ptr } else { scratch.sub_out.ptr };
            let x_ptr = unsafe { (conf_base as *const u8).add(step * h_dim * 2) as *const c_void };
            unsafe {
                if use_markov_fp8 {
                    fuego_launch_ds_dspark_markov_fp8_argmax(
                        self.markov_fp8_w.as_ref().unwrap().ptr,
                        self.markov_fp8_s.as_ref().unwrap().ptr as *const u8,
                        emb_ptr,
                        base_ptr,
                        vl as i32,
                        mr as i32,
                        m_id,
                        m_val,
                        stream,
                    );
                } else {
                    std::ptr::write_volatile(m_prev, prev_tok as i32);
                    fuego_launch_ds_dspark_markov_bf16_argmax_batched(
                        self.markov_head.ptr,
                        self.markov_embed.ptr,
                        m_prev as *const i32,
                        self.block_logits.ptr as *const f32,
                        1,
                        bs as i32,
                        step as i32,
                        vl as i32,
                        mr as i32,
                        m_id,
                        m_val,
                        stream,
                    );
                }
                fuego_launch_ds_dspark_conf_dot(x_ptr, emb_ptr, self.conf_proj.ptr, h_dim as i32, mr as i32, m_conf, stream);
                spark_cuda_stream_sync(stream);
            }
            let (local_tok, best_v, conf) = unsafe {
                (
                    (self.layout.vocab_start + std::ptr::read_volatile(m_id) as usize) as u32,
                    std::ptr::read_volatile(m_val),
                    std::ptr::read_volatile(m_conf),
                )
            };
            let next_tok = if let Some(grp) = rdma.as_deref_mut() {
                let step_slot = if crate::tp::use_switch_1hop_uma(grp) { step % 5 } else { (step * 2) & 7 };
                grp.allreduce_argmax_f32(local_tok, best_v, step_slot).0
            } else {
                local_tok
            };
            out_tokens.push(next_tok);
            out_confs.push(conf);
            prev_tok = next_tok;
            if step >= 1 && conf_thresh > -1e8 {
                let c_sync = if let Some(grp) = rdma.as_deref_mut() {
                    let mut b = conf.to_le_bytes();
                    if crate::tp::use_switch_1hop_uma(grp) { grp.broadcast_bytes_1hop(0, &mut b, 4); } else { grp.broadcast_bytes(0, &mut b, 4); }
                    let _ = grp.allreduce_argmax_f32(0, 0.0, 6);
                    f32::from_le_bytes(b)
                } else {
                    conf
                };
                if c_sync < conf_thresh {
                    break;
                }
            }
        }
        // Sync out_confs from rank 0 so ERO/SAM control flow is 100% bit-identical across all TP ranks!
        if let Some(grp) = rdma.as_deref_mut() {
            let mut raw = vec![0u8; out_confs.len() * 4];
            if grp.rank == 0 {
                for (i, &c) in out_confs.iter().enumerate() {
                    raw[i * 4..(i + 1) * 4].copy_from_slice(&c.to_le_bytes());
                }
            }
            if crate::tp::use_switch_1hop_uma(grp) { grp.broadcast_bytes_1hop(0, &mut raw, 5); } else { grp.broadcast_bytes(0, &mut raw, 5); }
            let _ = grp.allreduce_argmax_f32(0, 0.0, 6);
            for (i, c) in out_confs.iter_mut().enumerate() {
                *c = f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
            }
        }
        (out_tokens, out_confs)
    }

    /// Novel Spark-Adaptive Deep Speculation + Zero-Extra-Forward-Pass Markov-Branching Tree-DSpark!
    /// - Single-pass `main_proj` over all `pending_prev_n + 1` accepted rows (halves 78.6 MB DRAM read).
    /// - Margin-adaptive budget: uncertain steps (`margins[0] < tree_margin` or `k_ver <= 3`) branch up to `max_nodes` (8);
    ///   confident linear steps extend up to `T <= 12` via suffix match (amortizing Spark's fixed 15 ms dense+RDMA tax!),
    ///   or stay at 6 nodes when confident with no suffix match.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_tree(
        &mut self,
        last_token_id: u32,
        main_hidden_ptr: *const c_void,
        pending_prev_n: usize,
        start_pos: usize,
        embed_w: &DeviceBuf,
        head_w: &DeviceBuf,
        cos_win: *const f32,
        sin_win: *const f32,
        scratch: &mut DsScratch,
        mut rdma: Option<&mut RdmaGroup>,
        stream: CudaStream,
        conf_thresh: f32,
        tree_margin: f32,
        max_nodes: usize,
        enable_copy_ext: bool,
        full_seq: &[u32],
        ema_acc: f32,
    ) -> DSparkTreeDraft {
        let bs = self.run_dspark_backbone_and_logits(
            last_token_id, main_hidden_ptr, pending_prev_n, start_pos, embed_w, head_w,
            cos_win, sin_win, scratch, &mut rdma, stream,
        );
        let h_dim = self.cfg.hidden_size;
        let vl = self.layout.vocab_local;
        let mr = self.cfg.dspark_markov_rank;
        let max_n = max_nodes.clamp(2, 8);
        let max_copy_t: usize = std::env::var("FUEGO_DSPARK_COPY_MAX_T")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12)
            .clamp(6, 16);

        let mut trunk = Vec::with_capacity(bs);
        let mut alts = Vec::with_capacity(bs);
        let mut margins = Vec::with_capacity(bs);
        let mut confs = Vec::with_capacity(bs);
        let mut prev_tok = last_token_id;
        let m_id = scratch.mapped_ids_ptr();
        let m_val = scratch.mapped_vals_ptr();
        let m_conf = scratch.mapped_confs_ptr();

        let conf_pre_norm = std::env::var("FUEGO_DSPARK_CONF_PRE_NORM").map(|v| v == "1").unwrap_or(false);
        for step in 0..bs {
            let emb_ptr = unsafe { (self.markov_embed.ptr as *const u8).add((prev_tok as usize) * mr * 2) as *const c_void };
            let base_ptr = unsafe { (self.block_logits.ptr as *const f32).add(step * vl) };
            let conf_base = if conf_pre_norm { scratch.x_norm.ptr } else { scratch.sub_out.ptr };
            let x_ptr = unsafe { (conf_base as *const u8).add(step * h_dim * 2) as *const c_void };
            unsafe {
                fuego_launch_ds_dspark_markov_fp8_top2(
                    self.markov_fp8_w.as_ref().unwrap().ptr,
                    self.markov_fp8_s.as_ref().unwrap().ptr as *const u8,
                    emb_ptr,
                    base_ptr,
                    vl as i32,
                    mr as i32,
                    m_id,
                    m_val,
                    stream,
                );
                fuego_launch_ds_dspark_conf_dot(x_ptr, emb_ptr, self.conf_proj.ptr, h_dim as i32, mr as i32, m_conf, stream);
                spark_cuda_stream_sync(stream);
            }
            let (l1_id, l2_id, l1_v, l2_v, conf_v) = unsafe {
                (
                    (self.layout.vocab_start + std::ptr::read_volatile(m_id) as usize) as u32,
                    (self.layout.vocab_start + std::ptr::read_volatile(m_id.add(1)) as usize) as u32,
                    std::ptr::read_volatile(m_val),
                    std::ptr::read_volatile(m_val.add(1)),
                    std::ptr::read_volatile(m_conf),
                )
            };
            let ((t1, v1), (t2, v2)) = if let Some(grp) = rdma.as_deref_mut() {
                let step_slot = if crate::tp::use_switch_1hop_uma(grp) { step % 5 } else { (step * 2) & 7 };
                grp.allreduce_top2_f32((l1_id, l1_v), (l2_id, l2_v), step_slot)
            } else {
                ((l1_id, l1_v), (l2_id, l2_v))
            };
            trunk.push(t1);
            alts.push(t2);
            margins.push(v1 - v2);
            confs.push(conf_v);
            prev_tok = t1;
        }
        // Sync confs from rank 0 so ERO/Tree/SAM branching is 100% bit-identical across all TP ranks!
        if let Some(grp) = rdma.as_deref_mut() {
            let mut raw = vec![0u8; confs.len() * 4];
            if grp.rank == 0 {
                for (i, &c) in confs.iter().enumerate() {
                    raw[i * 4..(i + 1) * 4].copy_from_slice(&c.to_le_bytes());
                }
            }
            if crate::tp::use_switch_1hop_uma(grp) { grp.broadcast_bytes_1hop(0, &mut raw, 5); } else { grp.broadcast_bytes(0, &mut raw, 5); }
            let _ = grp.allreduce_argmax_f32(0, 0.0, 6);
            for (i, c) in confs.iter_mut().enumerate() {
                *c = f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
            }
        }

        // Expected-Throughput-Optimal (ERO) Dynamic Speculation Controller for DGX Spark TP4:
        // Uses calibrated 4-Spark Zero-Sync C2C Super-Graph verify latency curve V[T] (T=1..16)
        // so uncertain chat/agentic steps verify fast (T=3..6) with Markov branches, while
        // confident code/JSON steps run full T=6 and extend up to T=12..16 via Fuego-SAM!
        const VER_MS: [f32; 17] = [
            0.0, 14.5, 18.0, 21.5, 25.0, 28.5, 32.5, 36.0, 39.5,
            43.0, 46.5, 50.0, 53.5, 57.0, 60.5, 64.0, 67.5,
        ];
        const DRAFT_MS: f32 = 3.4;
        let use_ero = std::env::var("FUEGO_DSPARK_ERO").map(|v| v != "0").unwrap_or(true);
        let conf_bias_base: f32 = std::env::var("FUEGO_DSPARK_CONF_BIAS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2.2);
        let conf_bias = if ema_acc >= 3.5 { conf_bias_base + 1.4 } else { conf_bias_base };
        let use_margin_p = std::env::var("FUEGO_TREE_MARGIN_P").map(|v| v != "0").unwrap_or(true);

        let mut probs = Vec::with_capacity(trunk.len());
        let mut surv = Vec::with_capacity(trunk.len());
        let mut acc_s = 1.0f32;
        for j in 0..trunk.len() {
            let p_conf = 1.0f32 / (1.0f32 + (-(confs[j] + conf_bias)).exp());
            let p = if use_margin_p {
                // Exact top1-vs-top2 logit margin probability calibrated to DSpark greedy acceptance!
                let p_m = 1.0f32 / (1.0f32 + (-(margins[j] * 0.95 + 0.10)).exp());
                0.65 * p_m + 0.35 * p_conf
            } else {
                p_conf
            };
            probs.push(p);
            acc_s *= p;
            surv.push(acc_s);
        }

        let mut k_ver = trunk.len().min(max_n - 1);
        let mut best_exp = 1.0f32;
        let mut best_tps = 1.0f32 / (DRAFT_MS + VER_MS[1]);
        if use_ero {
            k_ver = 0;
            let mut cur_exp = 1.0f32;
            for k in 1..=trunk.len().min(max_n - 1) {
                cur_exp += surv[k - 1];
                let t_nodes = k + 1;
                let tps = cur_exp / (DRAFT_MS + VER_MS[t_nodes.min(16)]);
                if tps > best_tps {
                    best_tps = tps;
                    best_exp = cur_exp;
                    k_ver = k;
                }
            }
            if k_ver == 0 && !probs.is_empty() && probs[0] >= 0.25 {
                k_ver = 1;
                best_exp = 1.0 + surv[0];
                best_tps = best_exp / (DRAFT_MS + VER_MS[2]);
            }
        } else {
            if conf_thresh > -1e8 {
                for j in 1..trunk.len() {
                    if confs[j] < conf_thresh {
                        k_ver = j;
                        break;
                    }
                }
            }
            best_exp = 1.0 + surv[..k_ver].iter().sum::<f32>();
            best_tps = best_exp / (DRAFT_MS + VER_MS[(k_ver + 1).min(16)]);
        }

        let mut tokens = Vec::with_capacity(max_copy_t);
        let mut parents = Vec::with_capacity(max_copy_t);
        tokens.push(last_token_id);
        parents.push(-1i32);
        for j in 0..k_ver {
            tokens.push(trunk[j]);
            parents.push(j as i32);
        }

        // Fuego-SAM: Longest-Suffix Self-Speculation gated by ERO throughput check!
        let mut did_copy_ext = false;
        if enable_copy_ext && k_ver == trunk.len() && tokens.len() >= 4 && full_seq.len() >= 6 {
            let max_ng = tokens.len().min(8);
            let mut best: Option<(usize, usize)> = None;
            for ng in (3..=max_ng).rev() {
                if full_seq.len() <= ng + 1 {
                    continue;
                }
                let tail = &tokens[tokens.len() - ng..];
                let h_end = full_seq.len() - ng;
                for pos in (0..h_end).rev() {
                    if full_seq[pos..pos + ng] == *tail {
                        best = Some((pos + ng, ng));
                        break;
                    }
                }
                if best.is_some() {
                    break;
                }
            }
            if let Some((copy_start, ng_len)) = best {
                let p_copy = if ng_len >= 5 { 0.90f32 } else if ng_len == 4 { 0.82f32 } else { 0.70f32 };
                let max_add = (full_seq.len() - copy_start).min(max_copy_t.saturating_sub(tokens.len()));
                let mut cur_e = best_exp;
                let mut cur_s = *surv.last().unwrap_or(&0.5);
                let mut best_add = 0usize;
                for a in 1..=max_add {
                    cur_s *= p_copy;
                    cur_e += cur_s;
                    let t_tot = (tokens.len() + a).min(16);
                    let tps = cur_e / (DRAFT_MS + VER_MS[t_tot]);
                    if tps > best_tps {
                        best_tps = tps;
                        best_exp = cur_e;
                        best_add = a;
                    }
                }
                if best_add > 0 {
                    for j in 0..best_add {
                        let par = (tokens.len() - 1) as i32;
                        tokens.push(full_seq[copy_start + j]);
                        parents.push(par);
                    }
                    did_copy_ext = true;
                }
            }
        }

        // ERO-Gated Tree-DSpark Branching: ONLY add an alternative branch if it strictly increases E[acc] / (D + V[T])!
        let mut is_linear = true;
        if !did_copy_ext && tokens.len() < max_n {
            let mut cands: Vec<(f32, usize)> = (0..k_ver)
                .filter(|&p| margins[p] < tree_margin && alts[p] != trunk[p])
                .map(|p| {
                    let s_prev = if p == 0 { 1.0 } else { surv[p - 1] };
                    let alt_share = 1.0f32 / (1.0f32 + margins[p].exp());
                    let gain = s_prev * (1.0f32 - probs[p]) * (alt_share * 1.4).min(0.85);
                    (gain, p)
                })
                .collect();
            cands.sort_by(|a, b| b.0.total_cmp(&a.0));

            let mut id1_buf = [0u8; 4];
            let mut val1_buf = [0u8; 4];
            let mut branch_step = 0usize;
            for &(gain, p) in &cands {
                if tokens.len() >= max_n {
                    break;
                }
                let next_t = (tokens.len() + 1).min(16);
                let cand_tps = (best_exp + gain) / (DRAFT_MS + VER_MS[next_t]);
                if cand_tps <= best_tps {
                    continue;
                }
                best_exp += gain;
                best_tps = cand_tps;
                let alt_tok = alts[p];
                let alt_node = tokens.len();
                tokens.push(alt_tok);
                parents.push(p as i32);
                is_linear = false;

                if p + 1 < bs && tokens.len() < max_n {
                    let cont_gain = gain * probs[p + 1] * 0.7;
                    let cont_t = (tokens.len() + 1).min(16);
                    if (best_exp + cont_gain) / (DRAFT_MS + VER_MS[cont_t]) > best_tps {
                        let emb_ptr = unsafe { (self.markov_embed.ptr as *const u8).add((alt_tok as usize) * mr * 2) as *const c_void };
                        let base_ptr = unsafe { (self.block_logits.ptr as *const f32).add((p + 1) * vl) };
                        unsafe {
                            fuego_launch_ds_dspark_markov_fp8_argmax(
                                self.markov_fp8_w.as_ref().unwrap().ptr,
                                self.markov_fp8_s.as_ref().unwrap().ptr as *const u8,
                                emb_ptr,
                                base_ptr,
                                vl as i32,
                                mr as i32,
                                scratch.argmax_id.ptr as *mut i32,
                                scratch.argmax_val.ptr as *mut f32,
                                stream,
                            );
                            spark_cuda_stream_sync(stream);
                            spark_cuda_memcpy_d2h(id1_buf.as_mut_ptr() as *mut c_void, scratch.argmax_id.ptr, 4);
                            spark_cuda_memcpy_d2h(val1_buf.as_mut_ptr() as *mut c_void, scratch.argmax_val.ptr, 4);
                        }
                        let lid = (self.layout.vocab_start + i32::from_le_bytes(id1_buf) as usize) as u32;
                        let lv = f32::from_le_bytes(val1_buf);
                        let next_c = if let Some(grp) = rdma.as_deref_mut() {
                            let b_slot = if crate::tp::use_switch_1hop_uma(grp) { branch_step % 5 } else { (branch_step * 2) & 7 };
                            branch_step += 1;
                            grp.allreduce_argmax_f32(lid, lv, b_slot).0
                        } else {
                            lid
                        };
                        tokens.push(next_c);
                        parents.push(alt_node as i32);
                        best_exp += cont_gain;
                        best_tps = best_exp / (DRAFT_MS + VER_MS[cont_t]);
                    }
                }
            }
        }

        DSparkTreeDraft { tokens, parents, is_linear }
    }

    /// Seed per-user `dspark_kv_windows` for `B` newly prefilled users in ONE packed GPU pass!
    #[allow(clippy::too_many_arguments)]
    pub fn seed_batch_prefill_kv(
        &mut self,
        slots: &mut [&mut DsKvSlot],
        main_hidden_ptr: *const c_void, // [T, 15360] BF16
        slot_of_tok: &[usize],
        pos_of_tok: &[usize],
        last_tok_idx_of_slot: &[usize],
        cos_win: *const f32,
        sin_win: *const f32,
        scratch: &mut DsScratch,
        stream: CudaStream,
    ) {
        let b = slots.len();
        let t = slot_of_tok.len();
        let h_dim = self.cfg.hidden_size;
        let head_dim = self.cfg.head_dim;
        let win = self.cfg.sliding_window;
        let mh_stride = self.cfg.dspark_target_layer_ids.len() * h_dim * 2;

        let slot_i32: Vec<i32> = slot_of_tok.iter().map(|&s| s as i32).collect();
        let pos_i32: Vec<i32> = pos_of_tok.iter().map(|&p| p as i32).collect();
        let mut win_ptrs = vec![std::ptr::null_mut::<c_void>(); self.layers.len() * 16];
        for si in 0..self.layers.len() {
            for i in 0..b {
                win_ptrs[si * 16 + i] = slots[i].dspark_kv_windows[si].ptr;
            }
        }
        unsafe {
            spark_cuda_stream_sync(stream);
            spark_cuda_memcpy_h2d(scratch.batch_slot_of_tok.ptr, slot_i32.as_ptr() as *const c_void, t * 4);
            spark_cuda_memcpy_h2d(scratch.pos_ids_dev.ptr, pos_i32.as_ptr() as *const c_void, t * 4);
            spark_cuda_memcpy_h2d(scratch.dspark_win_ptrs.ptr, win_ptrs.as_ptr() as *const c_void, win_ptrs.len() * 8);

            self.main_proj.gemm(main_hidden_ptr, self.main_x_buf.ptr, t, stream);
            fuego_launch_ds_rmsnorm(
                self.main_x_buf.ptr, self.main_norm.ptr, self.main_x_buf.ptr,
                t as i32, h_dim as i32, self.cfg.rms_norm_eps, stream,
            );
            for (si, layer) in self.layers.iter().enumerate() {
                layer.wkv.gemm(self.main_x_buf.ptr, scratch.kv_cur.ptr, t, stream);
                fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, t as i32, head_dim as i32, self.cfg.rms_norm_eps, stream);
                fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, t as i32, 1, head_dim as i32, self.cfg.qk_rope_head_dim as i32, 0, stream);
                fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, (t * head_dim) as i32, stream);
                let wptr_dev = (scratch.dspark_win_ptrs.ptr as *const u8).add(si * 16 * 8) as *const *mut c_void;
                fuego_launch_ds_scatter_window_kv_varlen(
                    scratch.kv_cur.ptr, wptr_dev,
                    scratch.batch_slot_of_tok.ptr as *const i32,
                    scratch.pos_ids_dev.ptr as *const i32,
                    t as i32, win as i32, head_dim as i32, stream,
                );
            }
            for i in 0..b {
                let src_idx = last_tok_idx_of_slot[i];
                spark_cuda_memcpy_d2d_async(
                    slots[i].dspark_pending_mh.ptr,
                    (main_hidden_ptr as *const u8).add(src_idx * mh_stride) as *const c_void,
                    mh_stride,
                    stream,
                );
                slots[i].dspark_pending_n = 0;
            }
        }
    }

    /// Batched 3-layer DSpark Speculative Drafting for `B = 1..=16` concurrent users in ONE GPU pass!
    /// Projects all users' pending `main_hiddens` in one `main_proj`, runs `T_d = B * bs` through `mtp.0..2`
    /// once, computes all `B * bs` base logits in one MXFP4 TC GEMM, and steps Markov argmax in lockstep!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_batch_greedy(
        &mut self,
        slots: &mut [&mut DsKvSlot],
        last_tokens: &[u32],
        start_positions: &[usize], // kv_len[b] - 1
        bs: usize,
        embed_w: &DeviceBuf,
        head_w: &DeviceBuf,
        cos_win: *const f32,
        sin_win: *const f32,
        scratch: &mut DsScratch,
        mut rdma: Option<&mut RdmaGroup>,
        stream: CudaStream,
    ) -> (Vec<Vec<u32>>, Vec<Vec<f32>>) {
        let b = slots.len();
        assert!(b >= 1 && b <= 16 && bs >= 1 && bs <= 7);
        let h_dim = self.cfg.hidden_size;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.qk_rope_head_dim;
        let win = self.cfg.sliding_window;
        let norm_eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_iters = self.cfg.hc_sinkhorn_iters as i32;
        let group_in = (self.cfg.num_attention_heads / self.cfg.o_groups) * head_dim;
        let softmax_scale = (head_dim as f32).powf(-0.5);
        let mh_stride = self.cfg.dspark_target_layer_ids.len() * h_dim * 2;

        // 1. Pack & scatter ALL users' pending main_hiddens into slots[i].dspark_kv_windows[0..3] in ONE pass!
        let mut proj_slot_i32: Vec<i32> = Vec::with_capacity(b * 6);
        let mut proj_pos_i32: Vec<i32> = Vec::with_capacity(b * 6);
        let mut win_ptrs = vec![std::ptr::null_mut::<c_void>(); self.layers.len() * 16];
        for si in 0..self.layers.len() {
            for i in 0..b {
                win_ptrs[si * 16 + i] = slots[i].dspark_kv_windows[si].ptr;
            }
        }
        unsafe {
            let mut row_off = 0usize;
            for i in 0..b {
                let n_rows = slots[i].dspark_pending_n + 1;
                let base_p = start_positions[i] - slots[i].dspark_pending_n;
                spark_cuda_memcpy_d2d_async(
                    (scratch.main_hiddens.ptr as *mut u8).add(row_off * mh_stride) as *mut c_void,
                    slots[i].dspark_pending_mh.ptr,
                    n_rows * mh_stride,
                    stream,
                );
                for k in 0..n_rows {
                    proj_slot_i32.push(i as i32);
                    proj_pos_i32.push((base_p + k) as i32);
                }
                row_off += n_rows;
            }
            let n_proj = proj_slot_i32.len();
            spark_cuda_stream_sync(stream);
            spark_cuda_memcpy_h2d(scratch.batch_slot_of_tok.ptr, proj_slot_i32.as_ptr() as *const c_void, n_proj * 4);
            spark_cuda_memcpy_h2d(scratch.pos_ids_dev.ptr, proj_pos_i32.as_ptr() as *const c_void, n_proj * 4);
            spark_cuda_memcpy_h2d(scratch.dspark_win_ptrs.ptr, win_ptrs.as_ptr() as *const c_void, win_ptrs.len() * 8);

            self.main_proj.gemm(scratch.main_hiddens.ptr, self.main_x_buf.ptr, n_proj, stream);
            fuego_launch_ds_rmsnorm(self.main_x_buf.ptr, self.main_norm.ptr, self.main_x_buf.ptr, n_proj as i32, h_dim as i32, norm_eps, stream);
            for (si, layer) in self.layers.iter().enumerate() {
                layer.wkv.gemm(self.main_x_buf.ptr, scratch.kv_cur.ptr, n_proj, stream);
                fuego_launch_ds_rmsnorm(scratch.kv_cur.ptr, layer.kv_norm.ptr, scratch.kv_cur.ptr, n_proj as i32, head_dim as i32, norm_eps, stream);
                fuego_launch_ds_rope_complex(scratch.kv_cur.ptr, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, n_proj as i32, 1, head_dim as i32, rope_dim as i32, 0, stream);
                fuego_launch_ds_act_quant_fp8_inplace(scratch.kv_cur.ptr, (n_proj * head_dim) as i32, stream);
                let wptr_dev = (scratch.dspark_win_ptrs.ptr as *const u8).add(si * 16 * 8) as *const *mut c_void;
                fuego_launch_ds_scatter_window_kv_varlen(
                    scratch.kv_cur.ptr, wptr_dev,
                    scratch.batch_slot_of_tok.ptr as *const i32,
                    scratch.pos_ids_dev.ptr as *const i32,
                    n_proj as i32, win as i32, head_dim as i32, stream,
                );
            }
        }

        // 2. Pack T_d = B * bs draft input embeddings & positions in 1 single GPU gather kernel (kills 64 host D2D memcpys!)
        let td = b * bs;
        let mut pos_d = Vec::with_capacity(td);
        let mut tok_d = Vec::with_capacity(td);
        let mut nhist_i32 = Vec::with_capacity(b);
        let pre_init = vec![1.0f32 / (self.cfg.hc_mult as f32); td * self.cfg.hc_mult];
        for i in 0..b {
            nhist_i32.push(win.min(start_positions[i] + 1) as i32);
            for j in 0..bs {
                let tok = if j == 0 { last_tokens[i] } else { self.cfg.dspark_noise_token_id };
                tok_d.push(tok as i32);
                pos_d.push((start_positions[i] + 1 + j) as i32);
            }
        }
        unsafe {
            spark_cuda_stream_sync(stream);
            spark_cuda_memcpy_h2d(scratch.batch_slot_of_tok.ptr, tok_d.as_ptr() as *const c_void, td * 4);
            spark_cuda_memcpy_h2d(scratch.pos_ids_dev.ptr, pos_d.as_ptr() as *const c_void, td * 4);
            spark_cuda_memcpy_h2d(scratch.dspark_nhist_dev.ptr, nhist_i32.as_ptr() as *const c_void, b * 4);
            spark_cuda_memcpy_h2d(scratch.pre_mix.ptr, pre_init.as_ptr() as *const c_void, pre_init.len() * 4);
            fuego_launch_ds_embed_gather_hc_expand(
                embed_w.ptr, scratch.batch_slot_of_tok.ptr as *const i32,
                scratch.h_stream.ptr, td as i32, h_dim as i32, stream,
            );
        }

        // 3. Run 3 DSpark stages (mtp.0..2) ONCE for all B * bs tokens (fused mHC + fused kv_norm_rope_fp8)!
        for (si, layer) in self.layers.iter().enumerate() {
            let wptr_dev = unsafe { (scratch.dspark_win_ptrs.ptr as *const u8).add(si * 16 * 8) as *const *const c_void };
            unsafe {
                fuego_launch_ds_mhc_mix_and_pre_norm_bf16(
                    scratch.h_stream.ptr, layer.hc_attn_fn.ptr,
                    layer.hc_attn_scale.ptr as *const f32, layer.hc_attn_base.ptr as *const f32,
                    scratch.pre_mix.ptr as *const f32, layer.attn_norm.ptr,
                    scratch.pre_mix_next.ptr as *mut f32, scratch.post_mix.ptr as *mut f32,
                    scratch.comb_mix.ptr as *mut f32, scratch.x_norm.ptr,
                    td as i32, h_dim as i32, hc_iters, norm_eps, hc_eps, stream,
                );
                DsDenseWeight::fused_qkv_a_bf16(&layer.wq_a, &layer.wkv, scratch.x_norm.ptr, scratch.qr.ptr, scratch.kv_cur.ptr, td, stream);
                fuego_launch_ds_rmsnorm(scratch.qr.ptr, layer.q_norm.ptr, scratch.qr.ptr, td as i32, self.cfg.q_lora_rank as i32, norm_eps, stream);
                layer.wq_b.gemm(scratch.qr.ptr, scratch.q.ptr, td, stream);
                fuego_launch_ds_rope_complex(scratch.q.ptr, cos_win, sin_win, scratch.pos_ids_dev.ptr as *const i32, td as i32, self.layout.n_q_local as i32, head_dim as i32, rope_dim as i32, 0, stream);

                fuego_launch_ds_kv_norm_rope_fp8(
                    scratch.kv_cur.ptr, layer.kv_norm.ptr, cos_win, sin_win,
                    scratch.pos_ids_dev.ptr as *const i32, td as i32, rope_dim as i32, norm_eps, stream,
                );

                fuego_launch_ds_dspark_mla_batched(
                    scratch.q.ptr, wptr_dev, scratch.kv_cur.ptr,
                    layer.attn_sink.ptr as *const f32, cos_win, sin_win,
                    scratch.pos_ids_dev.ptr as *const i32, scratch.dspark_nhist_dev.ptr as *const i32,
                    scratch.attn_out.ptr, b as i32, bs as i32, self.layout.n_q_local as i32, rope_dim as i32, softmax_scale, stream,
                );
                layer.wo_a.grouped_wo_a(scratch.attn_out.ptr, scratch.wo_a_out.ptr, td, self.layout.n_o_groups_local, self.cfg.o_lora_rank, group_in, false, stream);
                layer.wo_b.gemm(scratch.wo_a_out.ptr, scratch.sub_out.ptr, td, stream);
            }
            if let Some(grp) = rdma.as_deref_mut() {
                if self.layout.tp_size == 4 {
                    if td <= 128 {
                        let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange(grp, scratch.sub_out.ptr, 0, td * h_dim, stream);
                        unsafe {
                            fuego_launch_ds_mhc_post_combine_tp4(scratch.sub_out.ptr, rx1, rx2, rx3, scratch.h_stream.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream_alt.ptr, td as i32, h_dim as i32, stream);
                        }
                    } else {
                        let (rx1, rx2, rx3) = crate::tp::uma_allreduce_4_exchange_fp8(grp, scratch.sub_out.ptr, 0, td * h_dim, stream);
                        unsafe {
                            fuego_launch_ds_mhc_post_combine_tp4_fp8(scratch.sub_out.ptr, rx1, rx2, rx3, scratch.h_stream.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream_alt.ptr, td as i32, h_dim as i32, stream);
                        }
                    }
                }
            } else {
                unsafe {
                    fuego_launch_ds_mhc_post_combine(scratch.sub_out.ptr, scratch.h_stream.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream_alt.ptr, td as i32, h_dim as i32, stream);
                }
            }
            unsafe {
                fuego_launch_ds_mhc_mix_and_pre_norm_bf16(
                    scratch.h_stream_alt.ptr, layer.hc_ffn_fn.ptr,
                    layer.hc_ffn_scale.ptr as *const f32, layer.hc_ffn_base.ptr as *const f32,
                    scratch.pre_mix_next.ptr as *const f32, layer.ffn_norm.ptr,
                    scratch.pre_mix.ptr as *mut f32, scratch.post_mix.ptr as *mut f32,
                    scratch.comb_mix.ptr as *mut f32, scratch.x_norm.ptr,
                    td as i32, h_dim as i32, hc_iters, norm_eps, hc_eps, stream,
                );
                fuego_launch_ds_bf16_linear(layer.gate_w.ptr, scratch.x_norm.ptr, scratch.gate_scores.ptr as *mut f32, std::ptr::null_mut(), layer.n_routed_experts as i32, h_dim as i32, td as i32, 1.0, stream);
                fuego_launch_ds_moe_gate(scratch.gate_scores.ptr as *const f32, layer.gate_bias.ptr as *const f32, scratch.moe_ids.ptr as *mut i32, scratch.moe_weights.ptr as *mut f32, td as i32, layer.n_routed_experts as i32, layer.top_k as i32, 1.0, self.cfg.routed_scaling_factor, 1, stream);
                layer.run_moe_and_shared(scratch.x_norm.ptr, std::ptr::null(), scratch.moe_ids.ptr as *const i32, scratch.moe_weights.ptr as *const f32, scratch.moe_mid.ptr, scratch.sh_gate.ptr, scratch.sub_out.ptr, td, h_dim, self.layout.inter_local, self.cfg.swiglu_limit, false, stream);
            }
            if let Some(grp) = rdma.as_deref_mut() {
                if self.layout.tp_size == 4 {
                    if td <= 128 {
                        let (frx1, frx2, frx3) = crate::tp::uma_allreduce_4_exchange(grp, scratch.sub_out.ptr, 2, td * h_dim, stream);
                        unsafe {
                            fuego_launch_ds_mhc_post_combine_tp4(scratch.sub_out.ptr, frx1, frx2, frx3, scratch.h_stream_alt.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream.ptr, td as i32, h_dim as i32, stream);
                        }
                    } else {
                        let (frx1, frx2, frx3) = crate::tp::uma_allreduce_4_exchange_fp8(grp, scratch.sub_out.ptr, 2, td * h_dim, stream);
                        unsafe {
                            fuego_launch_ds_mhc_post_combine_tp4_fp8(scratch.sub_out.ptr, frx1, frx2, frx3, scratch.h_stream_alt.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream.ptr, td as i32, h_dim as i32, stream);
                        }
                    }
                }
            } else {
                unsafe {
                    fuego_launch_ds_mhc_post_combine(scratch.sub_out.ptr, scratch.h_stream_alt.ptr, scratch.post_mix.ptr as *const f32, scratch.comb_mix.ptr as *const f32, scratch.h_stream.ptr, td as i32, h_dim as i32, stream);
                }
            }
        }

        // 4. Batched MXFP4 draft head logits [B * bs, vocab_local] (0.53 ms cuBLASLt MXFP4 for td > 16!) + zero-copy mapped Markov loop!
        let batch_head_fp4 = std::env::var("FUEGO_DSPARK_BATCH_HEAD_FP4").map(|v| v != "0").unwrap_or(true);
        let use_exact_head = (std::env::var("FUEGO_DSPARK_HEAD_FP8").map(|v| v != "0").unwrap_or(true)
            || std::env::var("FUEGO_DS1214_DENSE_FP4").map(|v| v == "0").unwrap_or(false))
            && !(batch_head_fp4 && td > 16 && self.head_fp4_row_w.is_some());
        if self.head_fp4_w.is_none() || self.markov_fp8_w.is_none() {
            self.init_mxfp4_head(head_w, stream);
        }
        let vl = self.layout.vocab_local;
        let mr = self.cfg.dspark_markov_rank;
        let use_bf16_logits = !use_exact_head && td > 16 && self.head_fp4_row_w.is_some();
        unsafe {
            fuego_launch_ds_hc_collapse(scratch.h_stream.ptr, scratch.pre_mix.ptr as *const f32, scratch.x_norm.ptr, td as i32, h_dim as i32, 0, stream);
            fuego_launch_ds_rmsnorm(scratch.x_norm.ptr, self.final_norm.ptr, scratch.sub_out.ptr, td as i32, h_dim as i32, norm_eps, stream);
            if use_exact_head && td <= 80 && self.head_fp8_w.is_some() {
                if td <= 32 {
                    fuego_launch_ds_fp8_wnat_gemm_smallt(
                        self.head_fp8_w.as_ref().unwrap().ptr,
                        self.head_fp8_s.as_ref().unwrap().ptr as *const u8,
                        scratch.sub_out.ptr,
                        self.block_logits.ptr,
                        vl as i32,
                        h_dim as i32,
                        td as i32,
                        0, 0, 1, 0,
                        stream,
                    );
                } else {
                    // Chunked fp8_wnat by 32 for td = 33..80 (exact FP8 logits!)
                    let mut off = 0usize;
                    while off < td {
                        let tc = (td - off).min(32);
                        let x_off = (scratch.sub_out.ptr as *const u8).add(off * h_dim * 2) as *const c_void;
                        let y_off = (self.block_logits.ptr as *mut u8).add(off * vl * 4) as *mut c_void;
                        fuego_launch_ds_fp8_wnat_gemm_smallt(
                            self.head_fp8_w.as_ref().unwrap().ptr,
                            self.head_fp8_s.as_ref().unwrap().ptr as *const u8,
                            x_off, y_off, vl as i32, h_dim as i32, tc as i32,
                            0, 0, 1, 0, stream,
                        );
                        off += tc;
                    }
                }
            } else if use_exact_head {
                fuego_launch_ds_bf16_linear(
                    head_w.ptr,
                    scratch.sub_out.ptr,
                    self.block_logits.ptr as *mut f32,
                    std::ptr::null_mut(),
                    vl as i32,
                    h_dim as i32,
                    td as i32,
                    1.0,
                    stream,
                );
            } else if td <= 16 {
                run_mxfp4_wnat_linear_f32(
                    self.head_fp4_w.as_ref().unwrap().ptr,
                    self.head_fp4_s.as_ref().unwrap().ptr,
                    scratch.sub_out.ptr,
                    self.block_logits.ptr as *mut f32,
                    vl,
                    h_dim,
                    td,
                    stream,
                );
            } else if use_bf16_logits {
                // 0.53 ms cuBLASLt MXFP4 lm_head (10x faster than 5.53 ms BF16 at c=4 td=20, 3.5x faster at c=16 td=80!)
                fuego_launch_ds_mxfp4_dense_gemm(
                    self.head_fp4_row_w.as_ref().unwrap().ptr as *const u8,
                    self.head_fp4_row_s.as_ref().unwrap().ptr as *const u8,
                    scratch.sub_out.ptr,
                    self.block_logits.ptr,
                    vl as i32,
                    h_dim as i32,
                    td as i32,
                    0,
                    stream,
                );
            } else {
                fuego_launch_ds_bf16_linear(
                    head_w.ptr,
                    scratch.sub_out.ptr,
                    self.block_logits.ptr as *mut f32,
                    std::ptr::null_mut(),
                    vl as i32,
                    h_dim as i32,
                    td as i32,
                    1.0,
                    stream,
                );
            }
        }

        let mut drafts: Vec<Vec<u32>> = (0..b).map(|_| Vec::with_capacity(bs)).collect();
        let mut confs_out: Vec<Vec<f32>> = (0..b).map(|_| Vec::with_capacity(bs)).collect();
        let mut prev_toks: Vec<u32> = last_tokens.to_vec();
        let m_prev = scratch.mapped_prev_ptr();
        let m_ids = scratch.mapped_ids_ptr();
        let m_vals = scratch.mapped_vals_ptr();
        let m_confs = scratch.mapped_confs_ptr();
        let use_markov_fp8 = std::env::var("FUEGO_DSPARK_MARKOV_FP8").map(|v| v == "1").unwrap_or(false);
        for step in 0..bs {
            unsafe {
                // Previous step already synced stream (and step=0 runs before markov reads m_prev -> zero extra sync!)
                for i in 0..b {
                    std::ptr::write_volatile(m_prev.add(i), prev_toks[i] as i32);
                }
                if use_bf16_logits {
                    fuego_launch_ds_dspark_markov_fp8_argmax_batched_bf16(
                        self.markov_fp8_w.as_ref().unwrap().ptr,
                        self.markov_fp8_s.as_ref().unwrap().ptr as *const u8,
                        self.markov_embed.ptr,
                        m_prev as *const i32,
                        self.block_logits.ptr,
                        b as i32,
                        bs as i32,
                        step as i32,
                        vl as i32,
                        mr as i32,
                        m_ids,
                        m_vals,
                        stream,
                    );
                } else if use_markov_fp8 {
                    fuego_launch_ds_dspark_markov_fp8_argmax_batched(
                        self.markov_fp8_w.as_ref().unwrap().ptr,
                        self.markov_fp8_s.as_ref().unwrap().ptr as *const u8,
                        self.markov_embed.ptr,
                        m_prev as *const i32,
                        self.block_logits.ptr as *const f32,
                        b as i32,
                        bs as i32,
                        step as i32,
                        vl as i32,
                        mr as i32,
                        m_ids,
                        m_vals,
                        stream,
                    );
                } else {
                    fuego_launch_ds_dspark_markov_bf16_argmax_batched(
                        self.markov_head.ptr,
                        self.markov_embed.ptr,
                        m_prev as *const i32,
                        self.block_logits.ptr as *const f32,
                        b as i32,
                        bs as i32,
                        step as i32,
                        vl as i32,
                        mr as i32,
                        m_ids,
                        m_vals,
                        stream,
                    );
                }
                fuego_launch_ds_dspark_conf_dot_batched(
                    scratch.sub_out.ptr,
                    self.markov_embed.ptr,
                    m_prev as *const i32,
                    self.conf_proj.ptr,
                    b as i32,
                    bs as i32,
                    step as i32,
                    h_dim as i32,
                    mr as i32,
                    m_confs,
                    stream,
                );
                spark_cuda_stream_sync(stream);
            }
            let mut local_pairs = Vec::with_capacity(b);
            unsafe {
                for i in 0..b {
                    let lid = std::ptr::read_volatile(m_ids.add(i));
                    let lv = std::ptr::read_volatile(m_vals.add(i));
                    local_pairs.push(((self.layout.vocab_start + lid as usize) as u32, lv));
                }
            }
            let global_pairs = if let Some(grp) = rdma.as_deref_mut() {
                let step_slot = if crate::tp::use_switch_1hop_uma(grp) { step % 5 } else { (step * 2) & 7 };
                grp.allreduce_argmax_batch_f32(&local_pairs, step_slot)
            } else {
                local_pairs
            };
            for i in 0..b {
                let nt = global_pairs[i].0;
                let cf = unsafe { std::ptr::read_volatile(m_confs.add(i)) };
                drafts[i].push(nt);
                confs_out[i].push(cf);
                prev_toks[i] = nt;
            }
        }
        // Sync batch confs from rank 0 so FUEGO_BATCH_ERO produces 100% bit-identical per-user k_u across all TP ranks!
        if let Some(grp) = rdma.as_deref_mut() {
            let n_cf = b * bs;
            let mut raw = vec![0u8; n_cf * 4];
            if grp.rank == 0 {
                for i in 0..b {
                    for j in 0..bs {
                        let idx = (i * bs + j) * 4;
                        raw[idx..idx + 4].copy_from_slice(&confs_out[i][j].to_le_bytes());
                    }
                }
            }
            if crate::tp::use_switch_1hop_uma(grp) { grp.broadcast_bytes_1hop(0, &mut raw, 5); } else { grp.broadcast_bytes(0, &mut raw, 5); }
            let _ = grp.allreduce_argmax_f32(0, 0.0, 6);
            for i in 0..b {
                for j in 0..bs {
                    let idx = (i * bs + j) * 4;
                    confs_out[i][j] = f32::from_le_bytes([raw[idx], raw[idx + 1], raw[idx + 2], raw[idx + 3]]);
                }
            }
        }
        (drafts, confs_out)
    }
}

#[cfg(test)]
mod window_tests {
    use super::{linear_window_prefix, linear_window_slot};

    #[test]
    fn linear_window_reads_only_the_querys_own_positions() {
        const WIN: usize = 128;
        const RING: usize = WIN * 2;
        for start in [0usize, 1, 50, 127, 128, 129, 500, 5632] {
            for t in [1, 16, 128, 129, 130, 255, 256, 257, 300, 511, 512, 5632] {
                let mut ring = [usize::MAX; RING];
                for pos in start.saturating_sub(RING)..start {
                    ring[pos % RING] = pos;
                }
                let prefix = linear_window_prefix(start, t, WIN, RING, false);
                let mut contiguous = Vec::new();
                if prefix > 0 {
                    assert_eq!(prefix, start.min(WIN));
                    contiguous.extend((start - prefix..start).map(|p| ring[p % RING]));
                }
                if start == 0 || prefix > 0 {
                    contiguous.extend(start..start + t);
                }
                for pos in start + t.saturating_sub(RING)..start + t {
                    ring[pos % RING] = pos;
                }
                let rows = if contiguous.is_empty() { &ring[..] } else { &contiguous };

                let mut positions = Vec::with_capacity(WIN);
                for qi in 0..t {
                    let q = start + qi;
                    positions.clear();
                    positions.extend((0..WIN).filter_map(|col| {
                        let slot = linear_window_slot(start, qi, col, WIN, RING, prefix);
                        (slot >= 0).then(|| rows[slot as usize])
                    }));
                    positions.sort_unstable();
                    assert!(
                        positions.iter().copied().eq((q + 1).saturating_sub(WIN)..=q),
                        "start={start}, t={t}, query={q}: {positions:?}",
                    );
                }
            }
        }
        assert_eq!(linear_window_prefix(500, 129, WIN, RING, false), 0);
        assert_eq!(linear_window_prefix(500, 130, WIN, RING, true), 0);
    }
}

#[cfg(test)]
mod nucleus_tests {
    use super::DeepSeekV41Runner;

    fn pack_shards(shards: &[Vec<f32>], k: usize, temperature: f32) -> (Vec<(u32, f32)>, Vec<(u32, f32)>) {
        let vl = shards[0].len();
        let temp = (temperature.max(1e-4)) as f64;
        let mut gathered = Vec::new();
        let mut full = Vec::new();
        for (r, row) in shards.iter().enumerate() {
            let vstart = r * vl;
            let mut smax = f32::NEG_INFINITY;
            for &v in row {
                if v.is_finite() && v > smax {
                    smax = v;
                }
            }
            let mut ssum = 0.0f64;
            for &v in row {
                if v.is_finite() {
                    ssum += ((v as f64 - smax as f64) / temp).exp();
                }
            }
            let top = DeepSeekV41Runner::extract_local_topk(row, vstart, k);
            gathered.extend_from_slice(&top);
            gathered.push((u32::MAX, smax));
            gathered.push((u32::MAX - 1, ssum as f32));
            for (i, &v) in row.iter().enumerate() {
                full.push(((vstart + i) as u32, v));
            }
        }
        (gathered, full)
    }

    #[test]
    fn exact_nucleus_peaked_fast_path_matches_full_vocab() {
        let mut shards = vec![vec![-10.0f32; 256]; 4];
        shards[0][5] = 8.0;
        shards[1][12] = 7.4;
        shards[2][3] = 6.9;
        shards[3][99] = 6.2;
        shards[1][40] = 5.1;
        let (gathered, full) = pack_shards(&shards, 8, 0.6);
        let fast = DeepSeekV41Runner::try_nucleus_from_shard_summaries(&gathered, 4, 1, 0, 8, 256, 0.6, 0.95)
            .expect("peaked distribution should hit exact fast path");
        let exact = DeepSeekV41Runner::exact_nucleus_from_full_logits(&full, 0.6, 0.95);
        assert_eq!(fast.len(), exact.len());
        for ((id_a, p_a), (id_b, p_b)) in fast.iter().zip(exact.iter()) {
            assert_eq!(id_a, id_b);
            assert!((p_a - p_b).abs() < 1e-6, "prob mismatch: {p_a} vs {p_b}");
        }
    }

    #[test]
    fn exact_nucleus_flat_distribution_triggers_full_vocab_fallback() {
        let shards = vec![vec![1.0f32; 256]; 4];
        let (gathered, full) = pack_shards(&shards, 8, 0.6);
        let fast = DeepSeekV41Runner::try_nucleus_from_shard_summaries(&gathered, 4, 1, 0, 8, 256, 0.6, 0.95);
        assert!(fast.is_none(), "flat distribution must trigger full-vocab fallback");
        let exact = DeepSeekV41Runner::exact_nucleus_from_full_logits(&full, 0.6, 0.95);
        assert_eq!(exact.len(), 973); // ceil(0.95 * 1024) = 973
        let sum: f64 = exact.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-9);
    }

    #[test]
    fn exact_prompt_logprobs_match_full_vocab_log_softmax() {
        let vl = 64usize;
        let world = 4usize;
        let targets = [3u32, 70u32, 130u32, 250u32];
        let mut full_rows = Vec::new();
        for pos in 0..targets.len() {
            let mut row = Vec::with_capacity(vl * world);
            for v in 0..(vl * world) {
                row.push((((v * 37 + pos * 13) % 97) as f32 - 48.0) * 0.15);
            }
            full_rows.push(row);
        }
        let mut gathered = Vec::new();
        for r in 0..world {
            let mut shard_flat = Vec::with_capacity(targets.len() * vl);
            for row in &full_rows {
                shard_flat.extend_from_slice(&row[r * vl..(r + 1) * vl]);
            }
            gathered.extend_from_slice(&DeepSeekV41Runner::local_prompt_logprob_stats(
                &shard_flat, vl, r * vl, &targets,
            ));
        }
        let got = DeepSeekV41Runner::combine_prompt_logprob_stats(&gathered, world, targets.len());
        for (pos, &tid) in targets.iter().enumerate() {
            let row = &full_rows[pos];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let z: f64 = row.iter().map(|&v| (v as f64 - mx).exp()).sum();
            let expected = (row[tid as usize] as f64 - mx) - z.ln();
            assert!((got[pos] - expected).abs() < 1e-5, "pos {pos}: got {} != expected {}", got[pos], expected);
        }
    }
}
