//! Complete 40-Layer Native MAGI-2 Transformer Engine (1-Spark & 4-Ring-Spark Ulysses SP + 4-Head EP4).
//!
//! Routed experts can use historical W4A16 or W4A8 independently of the
//! attention tier. The Snap1 attention tier selects only the historical SDPA
//! kernel; the surrounding transformer block is unchanged.

use crate::{
    check::Tap,
    config::*,
    cuda_ffi::*,
    ring_a2a::RingAllToAll,
    routing::expert_order,
    stage::StageOutput,
    weights::{LayerMlpWeights, LayerWeights, MhcWeights, MoeMlpWeights, ResidentWeights, W4Tensor},
};
use std::{collections::BTreeMap, ffi::c_void, fmt::Write as _, num::NonZeroUsize, ops::Range, ptr, time::Instant};

#[derive(Debug, PartialEq, Eq)]
enum ProjectionKernel {
    FusedW4A16,
    Fp8,
    UnpackedBf16,
}

#[derive(Clone, Copy)]
struct ProjectionDispatch {
    fp8: bool,
    historical: bool,
    packed_scratch: usize,
    output_scratch: usize,
}

/// Intersect a projection's row interval with consecutive virtual-rank spans.
/// Without virtual ranks, dispatch the original interval as one piece.
fn projection_pieces(mut rows: Range<usize>, peer_rows: Option<NonZeroUsize>) -> impl Iterator<Item = Range<usize>> {
    std::iter::from_fn(move || {
        if rows.is_empty() {
            return None;
        }
        let start = rows.start;
        if let Some(span) = peer_rows {
            let span = span.get();
            rows.start += (span - start % span).min(rows.len());
        } else {
            rows.start = rows.end;
        }
        Some(start..rows.start)
    })
}

fn grouped_projection_pieces(
    mut sizes: [usize; NUM_MODALITY],
    num_mod: usize,
    peer_rows: Option<NonZeroUsize>,
) -> impl Iterator<Item = (usize, Range<usize>)> {
    if num_mod == 1 {
        sizes[0] = sizes.iter().sum();
    }
    sizes.into_iter().take(num_mod).enumerate()
        .scan(0, |row, (m, count)| {
            let start = *row;
            *row += count;
            Some((m, start..*row))
        })
        .flat_map(move |(m, rows)| projection_pieces(rows, peer_rows).map(move |piece| (m, piece)))
}

impl ExecutionModes {
    fn projection_dispatch(self, packed_scratch: usize, output_scratch: usize) -> ProjectionDispatch {
        ProjectionDispatch {
            fp8: self.projections == ProjectionTier::Fp8,
            historical: self.attention == AttentionTier::Snap1Block,
            packed_scratch,
            output_scratch,
        }
    }
}

impl ProjectionDispatch {
    fn kernel(self, rows: usize, n: usize, k: usize) -> ProjectionKernel {
        if !self.historical && rows <= 512 && k % 64 == 0 {
            return ProjectionKernel::FusedW4A16;
        }
        let padded = rows.next_multiple_of(16);
        // Temporary FP8 weights+activations share the unpack scratch. The
        // padded BF16 result may need temporary output before rescaling.
        if self.fp8 && k % 32 == 0 && n % 16 == 0
            && (n * k).next_multiple_of(256) + padded * k <= self.packed_scratch
            && padded * n * 2 <= self.output_scratch
        {
            ProjectionKernel::Fp8
        } else {
            ProjectionKernel::UnpackedBf16
        }
    }

    fn report(self, layers: &[LayerWeights], sizes: [usize; NUM_MODALITY]) -> String {
        let mut counts = BTreeMap::<(&str, &str), [usize; 3]>::new();
        let all = [("all", sizes.into_iter().sum())];
        let by_mod = [("video", sizes[0]), ("audio", sizes[1]), ("text", sizes[2])];
        let mut add = |name: &'static str, w: W4Tensor, num_mod| {
            let slices = if num_mod == 1 { &all[..] } else { &by_mod[..] };
            for &(modality, rows) in slices {
                if rows == 0 {
                    continue;
                }
                let [fp8, fused, bf16] = counts.entry((name, modality)).or_default();
                match self.kernel(rows, w.n / num_mod, w.k) {
                    ProjectionKernel::Fp8 => *fp8 += 1,
                    ProjectionKernel::FusedW4A16 => *fused += 1,
                    ProjectionKernel::UnpackedBf16 => *bf16 += 1,
                }
            }
        };
        for layer in layers {
            if layer.num_mod == 1 {
                add("moe.attn.qkv", layer.attn.linear_qkv, 1);
                add("moe.attn.out", layer.attn.linear_proj, 1);
            } else {
                add("dense.attn.qkv", layer.attn.linear_qkv, layer.num_mod);
                add("dense.attn.out", layer.attn.linear_proj, layer.num_mod);
            }
            match layer.mlp {
                LayerMlpWeights::Dense(dense) => {
                    add("dense.gate_up", dense.gate_up, 3);
                    add("dense.down", dense.down, 3);
                }
                LayerMlpWeights::Moe(moe) => {
                    add("moe.split", moe.split_linear, 1);
                    add("moe.merge", moe.merge_linear, 1);
                    add("moe.shared.gate_up", moe.shared_gate_up, 1);
                    add("moe.shared.down", moe.shared_down, 1);
                    add("moe.modality.gate_up", moe.mod_gate_up, 3);
                    add("moe.modality.down", moe.mod_down, 3);
                }
            }
        }
        let mut report = String::from("grouped projection kernels (fp8/fused_w4a16/unpacked_bf16 by slice):");
        for ((name, modality), [fp8, fused, bf16]) in counts {
            let _ = write!(report, " {name}[{modality}]={fp8}/{fused}/{bf16}");
        }
        report
    }
}

#[cfg(test)]
mod projection_tests {
    use super::*;

    #[test]
    fn fp8_mode_selects_grouped_kernels_by_local_slice_shape() {
        use ProjectionKernel::*;
        let modes = ExecutionModes::parse(&["--projections".into(), "fp8".into()]).unwrap();
        let dispatch = modes.projection_dispatch(402_653_184, 402_653_184);
        // Full QKV has FP8 scratch for the film-size rank, but not the 720p rank.
        assert_eq!(dispatch.kernel(13_470, 10_240, 6144), Fp8);
        assert_eq!(dispatch.kernel(28_260, 10_240, 6144), UnpackedBf16);
        assert_eq!(dispatch.kernel(19_648, 10_240, 6144), Fp8);
        assert_eq!(dispatch.kernel(19_649, 10_240, 6144), UnpackedBf16);
        assert_eq!(dispatch.kernel(13_470, 32_768, 6144), UnpackedBf16);
        assert_eq!(dispatch.kernel(28_260, 6144, 8192), Fp8);
        assert_eq!(dispatch.kernel(283, 10_240, 6144), FusedW4A16);
    }

    #[test]
    fn projection_report_distinguishes_all_three_kernels() {
        let w = W4Tensor { weight: ptr::null(), scale: ptr::null(), n: 10_240 * 3, k: 6144 };
        let mhc = MhcWeights { proj: ptr::null(), bias: ptr::null() };
        let layer = LayerWeights {
            layer_idx: 0, num_mod: 3, mhc_attn: mhc, mhc_mlp: mhc,
            attn: crate::weights::AttentionWeights {
                linear_qkv: w, linear_proj: w, pre_norm: ptr::null(), linear_g: ptr::null(),
                q_norm: ptr::null(), k_norm: ptr::null(), sinks_dev: ptr::null(), sinks_host: [0.0; 64],
            },
            mlp: LayerMlpWeights::Dense(crate::weights::DenseMlpWeights {
                pre_norm: ptr::null(), gate_up: w, down: w,
            }),
        };
        let modes = ExecutionModes { projections: ProjectionTier::Fp8, ..ExecutionModes::default() };
        let report = modes.projection_dispatch(402_653_184, 402_653_184).report(&[layer], [21_000, 6_000, 32]);
        for qkv in ["dense.attn.qkv[audio]=1/0/0", "dense.attn.qkv[text]=0/1/0", "dense.attn.qkv[video]=0/0/1"] {
            assert!(report.split_whitespace().any(|entry| entry == qkv), "{report}");
        }
    }

    #[test]
    fn cli_attention_does_not_select_projection_precision() {
        use ProjectionKernel::*;
        for attention in ["exact", "fp8", "sol"] {
            for (projections, expected) in [(None, UnpackedBf16), (Some("exact"), UnpackedBf16), (Some("fp8"), Fp8)] {
                let mut args = vec!["--attn".into(), attention.into()];
                if let Some(mode) = projections {
                    args.extend(["--projections".into(), mode.into()]);
                }
                let modes = ExecutionModes::parse(&args).unwrap();
                assert_eq!(
                    modes.projection_dispatch(402_653_184, 402_653_184).kernel(13_470, 10_240, 6144),
                    expected, "{attention}/{projections:?}",
                );
            }
        }
    }
}

fn check(rc: i32, op: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("{op} failed rc={rc}"))
    }
}

type TapObserver<'a> = dyn FnMut(Tap, &DevBuf) -> Result<(), String> + 'a;

#[derive(Default)]
struct LayerProfile {
    current: Option<(&'static str, Instant)>,
    phases: Vec<(&'static str, f64)>,
}

impl LayerProfile {
    fn finish_phase(&mut self) -> Result<(), String> {
        if let Some((label, start)) = self.current.take() {
            check(unsafe { cudaDeviceSynchronize() }, "profile phase sync")?;
            let elapsed = start.elapsed().as_secs_f64() * 1e3;
            if let Some((_, total)) = self.phases.iter_mut().find(|(name, _)| *name == label) {
                *total += elapsed;
            } else {
                self.phases.push((label, elapsed));
            }
        }
        Ok(())
    }

    fn start(&mut self, label: &'static str) -> Result<(), String> {
        self.finish_phase()?;
        self.current = Some((label, Instant::now()));
        Ok(())
    }
}

struct Int8ExpertWorkspace {
    rotated: DevBuf,      // [local_moe_h, L, 512] INT8
    rotated_scales: DevBuf, // [local_moe_h, L] FP32
    x_scales: DevBuf,     // [L * 8] FP32
    h_scales: DevBuf,     // [L * 8, 8] FP32, one scale per 256 columns
}

/// Reusable GPU workspace for one MAGI-2 denoising sequence (`max_rows` padded to multiple of `world_size`).
pub struct EngineWorkspace {
    pub max_total_rows: usize,
    pub max_local_rows: usize,
    pub world_size: usize,

    pub hidden_a: DevBuf,       // [L_local, 24576] BF16
    pub hidden_b: DevBuf,       // [L_local, 24576] BF16
    pub x_wide_slab_f32: DevBuf,// [4096, 24576] FP32 (slabbed mHC wide norm!)
    pub mhc_logits: DevBuf,     // [L_local, 24] FP32
    pub mhc_pre: DevBuf,        // [L_local, 4] BF16
    pub mhc_post: DevBuf,       // [L_local, 4] BF16
    pub mhc_res: DevBuf,        // [L_local, 16] BF16
    pub branch_in: DevBuf,      // [L_local, 6144] BF16
    pub branch_out: DevBuf,     // [L_local, 6144] BF16
    pub x_norm: DevBuf,         // [L_local, 6144] BF16
    pub x_rot: DevBuf,          // [L_local, 6144] BF16
    pub x_norm_f32: DevBuf,     // [L_local, 6144] FP32
    pub g_mod_f32: DevBuf,      // [L_local, 64] FP32

    pub w_unpack_bf16: DevBuf,  // [32768 * 6144] BF16 (~402 MB reusable unpack scratch)
    pub dense_pair: DevBuf,     // [L_local, 32768] BF16 (also reused for qkv_mod / split / shared / mod!)
    pub dense_h_rot: DevBuf,    // [L_local, 16384] BF16

    // Attention buffers (local sequence & Ulysses full sequence for local heads)
    pub q_seq: DevBuf,          // [L_local, 64, 128] BF16
    pub k_seq: DevBuf,          // [L_local, 8, 128] BF16
    pub v_seq: DevBuf,          // [L_local, 8, 128] BF16
    pub attn_seq: DevBuf,       // [L_local, 64, 128] BF16
    pub q_full: DevBuf,         // [L, local_q, 128] BF16
    pub k_full: DevBuf,         // [L, local_kv, 128] BF16
    pub v_full: DevBuf,         // [L, local_kv, 128] BF16
    pub attn_full: DevBuf,      // [L, local_q, 128] BF16
    pub a2a_pack: DevBuf,       // [L_local, 64, 128] BF16 (contiguous pack/unpack staging)
    pub k_mean_ws: DevBuf,      // [2048, local_kv, 128] FP32 (Sol-Attn / FP8 scales)
    pub v_mean_ws: DevBuf,      // [2048, local_kv, 128] FP32 (Sol-Attn / FP8 scales)
    pub kv_fp8_ws: DevBuf,      // [2, max_blocks, local_kv, 64, 128] FP8 E4M3 (~36 MB)

    // MoE buffers (1 head processed at a time to bound peak VRAM cleanly!)
    pub moe_in: DevBuf,         // [L, local_moe_h, 512] BF16
    pub moe_in_rot: DevBuf,     // BF16 rotation scratch in Exact; reused for [local_moe_h, L, 512] reduced output
    pub moe_out: DevBuf,        // [L, local_moe_h, 512] BF16
    pub moe_head_f32: DevBuf,   // [L, 512] FP32 (router conversion, or FP8 projection row scales)
    pub moe_logits: DevBuf,     // [local_moe_h, L, 256] FP32
    pub moe_ids: DevBuf,        // [local_moe_h, L, 8] i32
    pub moe_probs: DevBuf,      // [local_moe_h, L, 8] FP32
    pub moe_order: DevBuf,      // [L * 8] i32 (1 head at a time!)
    pub moe_inv_order: DevBuf,  // [L * 8] i32
    pub moe_x_sorted: DevBuf,   // [L * 8, 512] BF16 or INT8
    pub moe_h_sorted: DevBuf,   // [L * 8, 2048] BF16 or INT8
    moe_int8: Option<Int8ExpertWorkspace>,
    pub moe_y_sorted: DevBuf,       // [L * 8, 512] BF16
    pub moe_tiles: DevBuf,      // [max_tiles] MoeTileDesc
    pub host_moe_ids: Vec<i32>,
}

const MHC_SLAB: usize = 4096;

impl EngineWorkspace {
    pub fn alloc(max_total_rows: usize, plan: ShardPlan, expert_tier: ExpertTier) -> Result<Self, String> {
        let w = plan.world_size;
        let max_total_rows = ((max_total_rows + w - 1) / w) * w;
        let max_local_rows = max_total_rows / w;
        let lq = plan.local_heads_q;
        let lkv = plan.local_heads_kv;
        let lmh = plan.local_moe_heads;
        let routed = max_total_rows * MOE_TOP_K;
        let activation_bytes = match expert_tier {
            ExpertTier::Exact => 2,
            ExpertTier::Int8 => 1,
        };

        // One list at a time: at most ceil(routed / 64) + experts per head M-tiles,
        // with 8 N-tiles for gate/up or 4 for down.
        let max_tiles = (routed.div_ceil(64) + MOE_EXPERTS_PER_HEAD)
            * (MOE_EXPERT_INTER / CONVROT_GROUPSIZE);
        let max_a2a_bytes = max_local_rows * Q_SIZE * 2;

        Ok(Self {
            max_total_rows,
            max_local_rows,
            world_size: w,
            hidden_a: DevBuf::alloc(max_local_rows * WIDE_HIDDEN * 2)?,
            hidden_b: DevBuf::alloc(max_local_rows * WIDE_HIDDEN * 2)?,
            x_wide_slab_f32: DevBuf::alloc(MHC_SLAB * WIDE_HIDDEN * 4)?,
            mhc_logits: DevBuf::alloc(max_local_rows * MHC_OUT_DIM * 4)?,
            mhc_pre: DevBuf::alloc(max_local_rows * NUM_STREAMS * 2)?,
            mhc_post: DevBuf::alloc(max_local_rows * NUM_STREAMS * 2)?,
            mhc_res: DevBuf::alloc(max_local_rows * NUM_STREAMS * NUM_STREAMS * 2)?,
            branch_in: DevBuf::alloc(max_local_rows * HIDDEN_SIZE * 2)?,
            branch_out: DevBuf::alloc(max_local_rows * HIDDEN_SIZE * 2)?,
            x_norm: DevBuf::alloc(max_local_rows * HIDDEN_SIZE * 2)?,
            x_rot: DevBuf::alloc(max_local_rows * HIDDEN_SIZE * 2)?,
            x_norm_f32: DevBuf::alloc(max_local_rows * HIDDEN_SIZE * 4)?,
            g_mod_f32: DevBuf::alloc(max_local_rows * NUM_HEADS_Q * 4)?,
            w_unpack_bf16: DevBuf::alloc(2 * DENSE_INTERMEDIATE * HIDDEN_SIZE * 2)?,
            dense_pair: DevBuf::alloc(max_local_rows * 2 * DENSE_INTERMEDIATE * 2)?,
            dense_h_rot: DevBuf::alloc(max_local_rows * DENSE_INTERMEDIATE * 2)?,
            q_seq: DevBuf::alloc(max_local_rows * Q_SIZE * 2)?,
            k_seq: DevBuf::alloc(max_local_rows * KV_SIZE * 2)?,
            v_seq: DevBuf::alloc(max_local_rows * KV_SIZE * 2)?,
            attn_seq: DevBuf::alloc(max_local_rows * Q_SIZE * 2)?,
            q_full: DevBuf::alloc(max_total_rows * lq * HEAD_DIM * 2)?,
            k_full: DevBuf::alloc(max_total_rows * lkv * HEAD_DIM * 2)?,
            v_full: DevBuf::alloc(max_total_rows * lkv * HEAD_DIM * 2)?,
            attn_full: DevBuf::alloc(max_total_rows * lq * HEAD_DIM * 2)?,
            a2a_pack: DevBuf::alloc(max_a2a_bytes)?,
            k_mean_ws: DevBuf::alloc(SOL_MAX_BLOCKS * lkv * HEAD_DIM * 4)?,
            v_mean_ws: DevBuf::alloc(SOL_MAX_BLOCKS * lkv * HEAD_DIM * 4)?,
            kv_fp8_ws: DevBuf::alloc(2 * ((max_total_rows + 63) / 64) * 64 * lkv * HEAD_DIM)?,
            moe_in: DevBuf::alloc(max_total_rows * lmh * MOE_HEAD_DIM * 2)?,
            moe_in_rot: DevBuf::alloc(max_total_rows * lmh * MOE_HEAD_DIM * 2)?,
            moe_out: DevBuf::alloc(max_total_rows * lmh * MOE_HEAD_DIM * 2)?,
            moe_head_f32: DevBuf::alloc(max_total_rows * MOE_HEAD_DIM * 4)?,
            moe_logits: DevBuf::alloc(lmh * max_total_rows * MOE_EXPERTS_PER_HEAD * 4)?,
            moe_ids: DevBuf::alloc(lmh * max_total_rows * MOE_TOP_K * 4)?,
            moe_probs: DevBuf::alloc(lmh * max_total_rows * MOE_TOP_K * 4)?,
            moe_order: DevBuf::alloc(max_total_rows * MOE_TOP_K * 4)?,
            moe_inv_order: DevBuf::alloc(max_total_rows * MOE_TOP_K * 4)?,
            moe_x_sorted: DevBuf::alloc(routed * MOE_HEAD_DIM * activation_bytes)?,
            moe_h_sorted: DevBuf::alloc(routed * MOE_EXPERT_INTER * activation_bytes)?,
            moe_int8: match expert_tier {
                ExpertTier::Exact => None,
                ExpertTier::Int8 => Some(Int8ExpertWorkspace {
                    rotated: DevBuf::alloc(lmh * max_total_rows * MOE_HEAD_DIM)?,
                    rotated_scales: DevBuf::alloc(lmh * max_total_rows * 4)?,
                    x_scales: DevBuf::alloc(routed * 4)?,
                    h_scales: DevBuf::alloc(routed * (MOE_EXPERT_INTER / CONVROT_GROUPSIZE) * 4)?,
                }),
            },
            moe_y_sorted: DevBuf::alloc(max_total_rows * MOE_TOP_K * MOE_HEAD_DIM * 2)?,
            moe_tiles: DevBuf::alloc(max_tiles * std::mem::size_of::<MoeTileDesc>())?,
            host_moe_ids: vec![0i32; lmh * max_total_rows * MOE_TOP_K],
        })
    }
}

/// Modality layout for this rank's `local_rows`.
pub struct SeqContext {
    pub total_rows: usize,
    pub local_rows: usize,
    pub valid: usize,
    pub keep_tail_block: usize, // first 64-block of audio/text/refs (always kept exact in Sol-Attn)
    pub sizes: [usize; 3],      // [video, audio, text] counts in this rank's local_rows
    pub perm_dev: DevBuf,       // [local_rows] i32: perm[mod_r] = seq_r
    pub inv_perm_dev: DevBuf,   // [local_rows] i32: inv_perm[seq_r] = mod_r
    pub rope_dev: DevBuf,       // [local_rows, rope_dim] FP32
    pub rope_dim: usize,
}

pub struct Magi2Engine {
    pub weights: ResidentWeights,
    pub ws: EngineWorkspace,
    pub ring: RingAllToAll,
    modes: ExecutionModes,
    // Only the solo check-ring comparison borrows a virtual rank's row shape.
    projection_peer_rows: Option<NonZeroUsize>,
}

impl Magi2Engine {
    pub fn new(
        weights: ResidentWeights,
        max_total_rows: usize,
        ring: RingAllToAll,
        modes: ExecutionModes,
    ) -> Result<Self, String> {
        validate_row_count(max_total_rows, weights.plan.world_size, "max_rows")?;
        if modes.experts == ExpertTier::Exact && weights.layers.iter().any(|l| is_moe_layer(l.layer_idx)) {
            check(unsafe { magi2_snap1_init_experts() }, "opt in to W4A16 shared memory")?;
        }
        let ws = EngineWorkspace::alloc(max_total_rows, weights.plan, modes.experts)?;
        Ok(Self {
            weights,
            ws,
            ring,
            modes,
            projection_peer_rows: None,
        })
    }

    pub fn modes(&self) -> ExecutionModes {
        let experts = if self.ws.moe_int8.is_some() { ExpertTier::Int8 } else { ExpertTier::Exact };
        ExecutionModes { experts, ..self.modes }
    }

    fn projection_dispatch(&self) -> ProjectionDispatch {
        self.modes.projection_dispatch(self.ws.w_unpack_bf16.bytes, self.ws.x_wide_slab_f32.bytes)
    }

    pub(crate) fn projection_report(&self, sizes: [usize; NUM_MODALITY]) -> String {
        self.projection_dispatch().report(&self.weights.layers, sizes)
    }

    /// Execute a grouped projection, selecting fused W4A16, FP8, or unpacked BF16 per slice.
    fn run_w4_grouped(
        &self,
        x_rot: *const c_void,
        w: W4Tensor,
        y: *mut c_void,
        sizes: [usize; 3],
        num_mod: usize,
        accum: bool,
    ) -> Result<(), String> {
        let out_per_mod = w.n / num_mod;
        let k = w.k;
        let beta = if accum { 1.0f32 } else { 0.0f32 };
        let dispatch = self.projection_dispatch();

        let run_slice = |x_ptr: *const c_void,
                         w_ptr: *const c_void,
                         s_ptr: *const f32,
                         y_ptr: *mut c_void,
                         r_cnt: usize|
         -> Result<(), String> {
            if r_cnt == 0 {
                return Ok(());
            }
            let kernel = dispatch.kernel(r_cnt, out_per_mod, k);
            if kernel == ProjectionKernel::FusedW4A16 {
                return check(
                    unsafe {
                        magi2_w4a16_gemm(
                            x_ptr,
                            w_ptr,
                            s_ptr,
                            y_ptr,
                            r_cnt as i32,
                            out_per_mod as i32,
                            k as i32,
                            if accum { 1 } else { 0 },
                            ptr::null_mut(),
                        )
                    },
                    "w4a16 small mod gemm",
                );
            }
            if kernel == ProjectionKernel::Fp8 {
                let rc = unsafe {
                    magi2_fp8_w4_gemm_nt(
                        x_ptr,
                        w_ptr,
                        s_ptr,
                        self.ws.w_unpack_bf16.ptr,
                        self.ws.moe_head_f32.ptr.cast(),
                        self.ws.x_wide_slab_f32.ptr,
                        y_ptr,
                        r_cnt as i32,
                        out_per_mod as i32,
                        k as i32,
                        if accum { 1 } else { 0 },
                        ptr::null_mut(),
                    )
                };
                // The native wrapper returns negated cuBLAS status codes, including
                // CUBLAS_STATUS_ALLOC_FAILED for its cudaMalloc workspace.
                const CUBLAS_ALLOC_FAILED: i32 = -3;
                if rc == CUBLAS_ALLOC_FAILED {
                    return Err(format!("cublasLt fp8 w4 gemm failed rc={rc}; {}", gpu_memory_hint()));
                }
                return check(rc, "cublasLt fp8 w4 gemm");
            }
            check(
                unsafe {
                    magi2_unpack_convrot_w4a4_bf16(
                        w_ptr,
                        s_ptr,
                        self.ws.w_unpack_bf16.ptr,
                        out_per_mod as i32,
                        k as i32,
                        ptr::null_mut(),
                    )
                },
                "unpack w4",
            )?;
            check(
                unsafe {
                    magi2_bf16_gemm_nt(
                        x_ptr,
                        self.ws.w_unpack_bf16.ptr,
                        y_ptr,
                        r_cnt as i32,
                        out_per_mod as i32,
                        k as i32,
                        beta,
                        ptr::null_mut(),
                    )
                },
                "cublas bf16 gemm",
            )
        };

        // Rank boundaries are in sequence order. check-ring requires the
        // capture to be modality-sorted, so that is also the solo buffer order.
        for (m, piece) in grouped_projection_pieces(sizes, num_mod, self.projection_peer_rows) {
            let w_off_bytes = m * out_per_mod * (k / 2);
            let s_off = m * out_per_mod;
            run_slice(
                unsafe { (x_rot as *const u8).add(piece.start * k * 2).cast() },
                unsafe { (w.weight as *const u8).add(w_off_bytes).cast() },
                unsafe { w.scale.add(s_off) },
                unsafe { (y as *mut u8).add(piece.start * out_per_mod * 2).cast() },
                piece.len(),
            )?;
        }
        Ok(())
    }

    /// Project the wide hidden state and apply the Sinkhorn gates and stream mix.
    fn run_mhc_pre(
        &self,
        hidden: *const c_void,
        mhc: MhcWeights,
        sizes: [usize; 3],
        num_mod: usize,
        local_rows: usize,
    ) -> Result<(), String> {
        let mod_ranges: [(usize, usize, usize); 3] = if num_mod == 1 {
            [(0, local_rows, 0), (0, 0, 0), (0, 0, 0)]
        } else {
            [
                (0, sizes[0], 0),
                (sizes[0], sizes[1], 1),
                (sizes[0] + sizes[1], sizes[2], 2),
            ]
        };

        for &(start, count, mod_id) in &mod_ranges {
            if count == 0 {
                continue;
            }
            let w_ptr = unsafe { mhc.proj.add(mod_id * MHC_OUT_DIM * WIDE_HIDDEN) };
            if self.modes.attention == AttentionTier::Snap1Block {
                for done in (0..count).step_by(MHC_SLAB) {
                    let slab = (count - done).min(MHC_SLAB);
                    let r0 = start + done;
                    check(
                        unsafe {
                            magi2_rmsnorm_wide_to_f32(
                                (hidden as *const u8).add(r0 * WIDE_HIDDEN * 2).cast(),
                                self.ws.x_wide_slab_f32.ptr.cast(),
                                slab as i32,
                                WIDE_HIDDEN as i32,
                                ptr::null_mut(),
                            )
                        },
                        "mhc wide rmsnorm",
                    )?;
                    check(
                        unsafe {
                            magi2_f32_gemm_nt(
                                self.ws.x_wide_slab_f32.ptr.cast(),
                                w_ptr,
                                (self.ws.mhc_logits.ptr as *mut f32).add(r0 * MHC_OUT_DIM),
                                slab as i32,
                                MHC_OUT_DIM as i32,
                                WIDE_HIDDEN as i32,
                                0.0,
                                ptr::null_mut(),
                            )
                        },
                        "mhc proj f32 gemm",
                    )?;
                }
            } else {
                check(
                    unsafe {
                        magi2_mhc_pre_proj_fused(
                            (hidden as *const u8).add(start * WIDE_HIDDEN * 2).cast(),
                            w_ptr,
                            (self.ws.mhc_logits.ptr as *mut f32).add(start * MHC_OUT_DIM),
                            count as i32,
                            WIDE_HIDDEN as i32,
                            ptr::null_mut(),
                        )
                    },
                    "mhc pre proj fused",
                )?;
            }
        }

        check(
            unsafe {
                magi2_mhc_sinkhorn20(
                    self.ws.mhc_logits.ptr.cast(),
                    mhc.bias,
                    self.ws.mhc_pre.ptr,
                    self.ws.mhc_post.ptr,
                    self.ws.mhc_res.ptr,
                    local_rows as i32,
                    ptr::null_mut(),
                )
            },
            "mhc sinkhorn20",
        )?;
        check(
            unsafe {
                magi2_mhc_mix4(
                    hidden,
                    self.ws.mhc_pre.ptr,
                    self.ws.branch_in.ptr,
                    local_rows as i32,
                    HIDDEN_SIZE as i32,
                    ptr::null_mut(),
                )
            },
            "mhc mix4",
        )?;
        Ok(())
    }

    /// Zero-copy UMA GPU-direct Ring All-to-All: `[local_rows, world * chunk_elems]` -> `[total_rows, chunk_elems]`.
    fn seq_to_head(
        &mut self,
        src_dev: *const c_void,
        dst_dev: *mut c_void,
        local_rows: usize,
        chunk_elems: usize,
    ) -> Result<(), String> {
        let w = self.weights.plan.world_size;
        let chunk_bytes = local_rows * chunk_elems * 2;
        if w == 1 {
            check(
                unsafe { cudaMemcpy(dst_dev, src_dev, chunk_bytes, CUDA_MEMCPY_D2D) },
                "seq_to_head w=1 copy",
            )?;
            return Ok(());
        }
        check(
            unsafe {
                magi2_pack_seq_to_head(
                    src_dev,
                    self.ws.a2a_pack.ptr,
                    local_rows as i32,
                    w as i32,
                    chunk_elems as i32,
                    ptr::null_mut(),
                )
            },
            "pack_seq_to_head",
        )?;
        self.ring.all_to_all_dev(self.ws.a2a_pack.ptr, dst_dev, chunk_bytes)
    }

    /// Zero-copy UMA GPU-direct Ring All-to-All: `[total_rows, chunk_elems]` -> `[local_rows, world * chunk_elems]`.
    fn head_to_seq(
        &mut self,
        src_dev: *const c_void,
        dst_dev: *mut c_void,
        local_rows: usize,
        chunk_elems: usize,
    ) -> Result<(), String> {
        let w = self.weights.plan.world_size;
        let chunk_bytes = local_rows * chunk_elems * 2;
        if w == 1 {
            check(
                unsafe { cudaMemcpy(dst_dev, src_dev, chunk_bytes, CUDA_MEMCPY_D2D) },
                "head_to_seq w=1 copy",
            )?;
            return Ok(());
        }
        self.ring.all_to_all_dev(src_dev, self.ws.a2a_pack.ptr, chunk_bytes)?;
        check(
            unsafe {
                magi2_unpack_head_to_seq(
                    self.ws.a2a_pack.ptr,
                    dst_dev,
                    local_rows as i32,
                    w as i32,
                    chunk_elems as i32,
                    ptr::null_mut(),
                )
            },
            "unpack_head_to_seq",
        )?;
        Ok(())
    }

    /// Execute one full TransformerLayer (attention and MLP, each wrapped by mHC).
    pub fn run_layer(&mut self, layer: LayerWeights, ctx: &SeqContext) -> Result<(), String> {
        self.run_layer_impl(layer, ctx, None, None, None)
    }

    /// Compare with the four-rank row partition without changing the engine's
    /// weight/head plan or replacing the single-rank exchange.
    pub fn run_ring_comparison_layer(
        &mut self, layer: LayerWeights, ctx: &SeqContext, peer_rows: NonZeroUsize,
    ) -> Result<bool, String> {
        self.projection_peer_rows = (self.weights.plan.world_size == 1).then_some(peer_rows);
        let mut invalid_route = false;
        let result = self.run_layer_impl(layer, ctx, None, None, Some(&mut invalid_route));
        self.projection_peer_rows = None;
        result?;
        check(unsafe { cudaDeviceSynchronize() }, "sync ring comparison layer")?;
        Ok(invalid_route)
    }

    /// Observe tensors in-place before workspace reuse. The callback must consume
    /// them during the call, using the active shape rather than allocation capacity.
    pub fn run_layer_with_taps(
        &mut self,
        layer: LayerWeights,
        ctx: &SeqContext,
        observe: &mut impl FnMut(Tap, &DevBuf) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.weights.plan.world_size != 1 {
            return Err("activation taps require a single rank".into());
        }
        self.run_layer_impl(layer, ctx, Some(observe), None, None)
    }

    fn run_layer_impl(
        &mut self,
        layer: LayerWeights,
        ctx: &SeqContext,
        mut observe: Option<&mut TapObserver<'_>>,
        mut profile: Option<&mut LayerProfile>,
        invalid_route: Option<&mut bool>,
    ) -> Result<(), String> {
        macro_rules! tap {
            ($tap:ident, $buffer:ident) => {
                if let Some(observe) = observe.as_mut() {
                    observe(Tap::$tap, &self.ws.$buffer)?;
                }
            };
        }
        macro_rules! phase {
            ($label:literal) => {
                if let Some(profile) = profile.as_mut() {
                    profile.start($label)?;
                }
            };
        }

        let lr = ctx.local_rows;
        let tr = ctx.total_rows;
        let s0 = ctx.sizes[0] as i32;
        let s1 = ctx.sizes[1] as i32;
        let num_mod = layer.num_mod;
        let plan = self.weights.plan;

        // ==================== 1. ATTENTION BRANCH ====================
        phase!("mhc_attn_pre");
        self.run_mhc_pre(self.ws.hidden_a.ptr, layer.mhc_attn, ctx.sizes, num_mod, lr)?;
        tap!(MhcAttnPost, mhc_post);
        tap!(MhcAttnRes, mhc_res);
        tap!(MhcAttnX, branch_in);

        // Pre-norm (BF16) -> linear_g (FP32) + ConvRot-256 -> linear_qkv (W4 -> BF16)
        phase!("attn_norm+g+convrot");
        check(
            unsafe {
                magi2_rmsnorm_modality(
                    self.ws.branch_in.ptr,
                    layer.attn.pre_norm,
                    self.ws.x_norm.ptr,
                    lr as i32,
                    HIDDEN_SIZE as i32,
                    s0,
                    s1,
                    num_mod as i32,
                    0,
                    ptr::null_mut(),
                )
            },
            "attn pre_norm",
        )?;
        check(
            unsafe {
                magi2_bf16_to_f32(
                    self.ws.x_norm.ptr,
                    self.ws.x_norm_f32.ptr.cast(),
                    lr * HIDDEN_SIZE,
                    ptr::null_mut(),
                )
            },
            "x_norm bf16->f32",
        )?;
        for (m, piece) in grouped_projection_pieces(ctx.sizes, num_mod, self.projection_peer_rows) {
            check(
                unsafe {
                    magi2_f32_gemm_nt(
                        (self.ws.x_norm_f32.ptr as *const f32).add(piece.start * HIDDEN_SIZE),
                        layer.attn.linear_g.add(m * NUM_HEADS_Q * HIDDEN_SIZE),
                        (self.ws.g_mod_f32.ptr as *mut f32).add(piece.start * NUM_HEADS_Q),
                        piece.len() as i32,
                        NUM_HEADS_Q as i32,
                        HIDDEN_SIZE as i32,
                        0.0,
                        ptr::null_mut(),
                    )
                },
                if num_mod == 1 { "attn linear_g" } else { "attn linear_g mod" },
            )?;
        }
        check(
            unsafe {
                magi2_convrot256_bf16(
                    self.ws.x_norm.ptr,
                    self.ws.x_rot.ptr,
                    lr as i32,
                    HIDDEN_SIZE as i32,
                    ptr::null_mut(),
                )
            },
            "attn x_rot",
        )?;
        phase!("attn_linear_qkv");
        self.run_w4_grouped(
            self.ws.x_rot.ptr,
            layer.attn.linear_qkv,
            self.ws.dense_pair.ptr,
            ctx.sizes,
            num_mod,
            false,
        )?;
        phase!("qknorm_rope_scatter");
        check(
            unsafe {
                magi2_qknorm_rope_scatter(
                    self.ws.dense_pair.ptr,
                    layer.attn.q_norm,
                    layer.attn.k_norm,
                    ctx.rope_dev.ptr.cast(),
                    ctx.perm_dev.ptr.cast(),
                    self.ws.q_seq.ptr,
                    self.ws.k_seq.ptr,
                    self.ws.v_seq.ptr,
                    lr as i32,
                    NUM_HEADS_Q as i32,
                    NUM_HEADS_KV as i32,
                    ctx.rope_dim as i32,
                    s0,
                    s1,
                    num_mod as i32,
                    ptr::null_mut(),
                )
            },
            "qknorm_rope_scatter",
        )?;

        // Ulysses seq_to_head
        phase!("attn_seq_to_head");
        self.seq_to_head(self.ws.q_seq.ptr, self.ws.q_full.ptr, lr, plan.local_heads_q * HEAD_DIM)?;
        self.seq_to_head(self.ws.k_seq.ptr, self.ws.k_full.ptr, lr, plan.local_heads_kv * HEAD_DIM)?;
        self.seq_to_head(self.ws.v_seq.ptr, self.ws.v_full.ptr, lr, plan.local_heads_kv * HEAD_DIM)?;

        phase!("sdpa");
        let sinks_local = unsafe { layer.attn.sinks_dev.add(plan.q_head_start) };
        match self.modes.attention {
            AttentionTier::Exact | AttentionTier::Snap1 | AttentionTier::Snap1Block => {
                let historical = self.modes.attention != AttentionTier::Exact;
                let launch = if historical { magi2_flash_attn_snap1 } else { magi2_flash_attn_exact };
                check(
                    unsafe {
                        launch(
                            self.ws.q_full.ptr,
                            self.ws.k_full.ptr,
                            self.ws.v_full.ptr,
                            sinks_local,
                            self.ws.attn_full.ptr,
                            tr as i32,
                            ctx.valid as i32,
                            plan.local_heads_q as i32,
                            plan.local_heads_kv as i32,
                            ptr::null_mut(),
                        )
                    },
                    if historical { "flash_attn_snap1" } else { "flash_attn_exact" },
                )?;
            }
            AttentionTier::ExactFp8 => {
                check(
                    unsafe {
                        magi2_flash_attn_exact_fp8(
                            self.ws.q_full.ptr,
                            self.ws.k_full.ptr,
                            self.ws.v_full.ptr,
                            sinks_local,
                            self.ws.attn_full.ptr,
                            self.ws.kv_fp8_ws.ptr,
                            self.ws.k_mean_ws.ptr.cast(),
                            self.ws.v_mean_ws.ptr.cast(),
                            tr as i32,
                            ctx.valid as i32,
                            plan.local_heads_q as i32,
                            plan.local_heads_kv as i32,
                            ptr::null_mut(),
                        )
                    },
                    "flash_attn_exact_fp8",
                )?;
            }
            AttentionTier::SolSparse { .. } if matches!(layer.mlp, LayerMlpWeights::Dense(_)) => {
                // Keep the 4 dense boundary layers (L00, L01, L38, L39) on exact FP8 attention
                // so global patch/prompt/reference mixing has zero sparsity error.
                check(
                    unsafe {
                        magi2_flash_attn_exact_fp8(
                            self.ws.q_full.ptr,
                            self.ws.k_full.ptr,
                            self.ws.v_full.ptr,
                            sinks_local,
                            self.ws.attn_full.ptr,
                            self.ws.kv_fp8_ws.ptr,
                            self.ws.k_mean_ws.ptr.cast(),
                            self.ws.v_mean_ws.ptr.cast(),
                            tr as i32,
                            ctx.valid as i32,
                            plan.local_heads_q as i32,
                            plan.local_heads_kv as i32,
                            ptr::null_mut(),
                        )
                    },
                    "flash_attn_exact_fp8 (dense boundary)",
                )?;
            }
            AttentionTier::SolSparse { alpha } => {
                check(
                    unsafe {
                        magi2_flash_attn_sol(
                            self.ws.q_full.ptr,
                            self.ws.k_full.ptr,
                            self.ws.v_full.ptr,
                            self.ws.k_mean_ws.ptr.cast(),
                            self.ws.v_mean_ws.ptr.cast(),
                            self.ws.kv_fp8_ws.ptr,
                            self.ws.x_norm_f32.ptr.cast(),
                            sinks_local,
                            self.ws.attn_full.ptr,
                            tr as i32,
                            ctx.valid as i32,
                            plan.local_heads_q as i32,
                            plan.local_heads_kv as i32,
                            ctx.keep_tail_block as i32,
                            (alpha as f32) * 0.001,
                            ptr::null_mut(),
                        )
                    },
                    "flash_attn_sol",
                )?;
            }
        }

        // Raw sequence-order BF16 SDPA, before the gated projection.
        tap!(SdpaOut, attn_full);

        // Ulysses head_to_seq -> gate + gather + ConvRot-256 -> linear_proj
        phase!("attn_head_to_seq+gate+proj");
        self.head_to_seq(self.ws.attn_full.ptr, self.ws.attn_seq.ptr, lr, plan.local_heads_q * HEAD_DIM)?;
        check(
            unsafe {
                magi2_attn_gate_gather_convrot(
                    self.ws.attn_seq.ptr,
                    self.ws.g_mod_f32.ptr.cast(),
                    ctx.perm_dev.ptr.cast(),
                    self.ws.dense_pair.ptr,
                    lr as i32,
                    NUM_HEADS_Q as i32,
                    1,
                    ptr::null_mut(),
                )
            },
            "attn_gate_gather_convrot",
        )?;
        self.run_w4_grouped(
            self.ws.dense_pair.ptr,
            layer.attn.linear_proj,
            self.ws.branch_out.ptr,
            ctx.sizes,
            num_mod,
            false,
        )?;

        tap!(AttnOut, branch_out);

        // mHC Post -> writes updated streams into hidden_b, then swap pointers logically by writing back to hidden_a
        phase!("mhc_attn_post");
        check(
            unsafe {
                magi2_mhc_post4(
                    self.ws.hidden_a.ptr,
                    self.ws.branch_out.ptr,
                    self.ws.mhc_post.ptr,
                    self.ws.mhc_res.ptr,
                    self.ws.hidden_b.ptr,
                    lr as i32,
                    HIDDEN_SIZE as i32,
                    ptr::null_mut(),
                )
            },
            "mhc_attn post",
        )?;
        tap!(AfterAttn, hidden_b);

        // ==================== 2. MLP / MoE BRANCH ====================
        phase!("mhc_mlp_pre");
        self.run_mhc_pre(self.ws.hidden_b.ptr, layer.mhc_mlp, ctx.sizes, num_mod, lr)?;
        tap!(MhcMlpPost, mhc_post);
        tap!(MhcMlpRes, mhc_res);
        tap!(MhcMlpX, branch_in);

        match layer.mlp {
            LayerMlpWeights::Dense(dense) => {
                phase!("dense_mlp");
                check(
                    unsafe {
                        magi2_rmsnorm_modality(
                            self.ws.branch_in.ptr,
                            dense.pre_norm,
                            self.ws.x_rot.ptr,
                            lr as i32,
                            HIDDEN_SIZE as i32,
                            s0,
                            s1,
                            3,
                            1, // Fused RMSNorm + ConvRot-256!
                            ptr::null_mut(),
                        )
                    },
                    "dense mlp pre_norm+convrot",
                )?;
                self.run_w4_grouped(self.ws.x_rot.ptr, dense.gate_up, self.ws.dense_pair.ptr, ctx.sizes, 3, false)?;
                check(
                    unsafe {
                        magi2_swiglu7_convrot256(
                            self.ws.dense_pair.ptr,
                            self.ws.dense_h_rot.ptr,
                            lr as i32,
                            DENSE_INTERMEDIATE as i32,
                            1,
                            ptr::null_mut(),
                        )
                    },
                    "dense swiglu7+convrot",
                )?;
                self.run_w4_grouped(self.ws.dense_h_rot.ptr, dense.down, self.ws.branch_out.ptr, ctx.sizes, 3, false)?;
            }
            LayerMlpWeights::Moe(moe) => {
                phase!("moe_norm+split");
                check(
                    unsafe {
                        magi2_rmsnorm_modality(
                            self.ws.branch_in.ptr,
                            moe.pre_norm,
                            self.ws.x_rot.ptr,
                            lr as i32,
                            HIDDEN_SIZE as i32,
                            s0,
                            s1,
                            3,
                            1, // Fused pre_norm + ConvRot-256 shared by split, shared, and modality experts!
                            ptr::null_mut(),
                        )
                    },
                    "moe pre_norm+convrot",
                )?;

                // 2a. Split linear -> EP4 Ring All-to-All -> 4 local MoE heads
                self.run_w4_grouped(self.ws.x_rot.ptr, moe.split_linear, self.ws.dense_pair.ptr, ctx.sizes, 1, false)?;
                tap!(MlpSplit, dense_pair);
                self.run_moe_router(moe, lr, tr, &mut profile, None)?;
                tap!(RouterIds, moe_ids);
                tap!(RouterWeights, moe_probs);
                self.run_moe_routed(layer.layer_idx, moe, lr, tr, &mut profile, invalid_route)?;
                tap!(RoutedOut, dense_pair);

                // ConvRot-256 + merge_linear -> branch_out
                phase!("moe_merge");
                check(
                    unsafe {
                        magi2_convrot256_bf16(
                            self.ws.dense_pair.ptr,
                            self.ws.dense_h_rot.ptr,
                            lr as i32,
                            MOE_SPLIT_DIM as i32,
                            ptr::null_mut(),
                        )
                    },
                    "merge convrot256",
                )?;
                self.run_w4_grouped(
                    self.ws.dense_h_rot.ptr,
                    moe.merge_linear,
                    self.ws.branch_out.ptr,
                    ctx.sizes,
                    1,
                    false,
                )?;
                tap!(MergedOut, branch_out);

                // 2b. Shared expert (+= branch_out)
                phase!("moe_shared");
                self.run_w4_grouped(self.ws.x_rot.ptr, moe.shared_gate_up, self.ws.dense_pair.ptr, ctx.sizes, 1, false)?;
                check(
                    unsafe {
                        magi2_swiglu7_convrot256(
                            self.ws.dense_pair.ptr,
                            self.ws.dense_h_rot.ptr,
                            lr as i32,
                            MOE_SHARED_INTER as i32,
                            1,
                            ptr::null_mut(),
                        )
                    },
                    "shared swiglu7+convrot",
                )?;
                self.run_w4_grouped(
                    self.ws.dense_h_rot.ptr,
                    moe.shared_down,
                    self.ws.branch_out.ptr,
                    ctx.sizes,
                    1,
                    true,
                )?;

                // 2c. Modality-specific expert (+= branch_out)
                phase!("moe_modality");
                self.run_w4_grouped(self.ws.x_rot.ptr, moe.mod_gate_up, self.ws.dense_pair.ptr, ctx.sizes, 3, false)?;
                check(
                    unsafe {
                        magi2_swiglu7_convrot256(
                            self.ws.dense_pair.ptr,
                            self.ws.dense_h_rot.ptr,
                            lr as i32,
                            MOE_MODALITY_INTER as i32,
                            1,
                            ptr::null_mut(),
                        )
                    },
                    "modality swiglu7+convrot",
                )?;
                self.run_w4_grouped(
                    self.ws.dense_h_rot.ptr,
                    moe.mod_down,
                    self.ws.branch_out.ptr,
                    ctx.sizes,
                    3,
                    true,
                )?;
            }
        }

        tap!(MlpOut, branch_out);

        // mHC MLP Post -> writes final layer output back into hidden_a!
        phase!("mhc_mlp_post");
        check(
            unsafe {
                magi2_mhc_post4(
                    self.ws.hidden_b.ptr,
                    self.ws.branch_out.ptr,
                    self.ws.mhc_post.ptr,
                    self.ws.mhc_res.ptr,
                    self.ws.hidden_a.ptr,
                    lr as i32,
                    HIDDEN_SIZE as i32,
                    ptr::null_mut(),
                )
            },
            "mhc_mlp post",
        )?;
        tap!(OutputHidden, hidden_a);

        Ok(())
    }

    fn run_moe_router(
        &mut self, moe: MoeMlpWeights, lr: usize, tr: usize, profile: &mut Option<&mut LayerProfile>,
        capture: Option<(&DevBuf, &DevBuf)>,
    ) -> Result<(), String> {
        macro_rules! phase {
            ($label:literal) => {
                if let Some(profile) = profile.as_mut() {
                    profile.start($label)?;
                }
            };
        }
        let lh = self.weights.plan.local_moe_heads;
        phase!("moe_seq_to_head");
        self.seq_to_head(self.ws.dense_pair.ptr, self.ws.moe_in.ptr, lr, lh * MOE_HEAD_DIM)?;

        // Router logits for all local heads in FP32.
        phase!("moe_router");
        check(
            unsafe {
                magi2_pack_seq_to_head(
                    self.ws.moe_in.ptr,
                    self.ws.a2a_pack.ptr,
                    tr as i32,
                    lh as i32,
                    MOE_HEAD_DIM as i32,
                    ptr::null_mut(),
                )
            },
            "moe transpose heads",
        )?;
        for h in 0..lh {
            check(
                unsafe {
                    magi2_bf16_to_f32(
                        (self.ws.a2a_pack.ptr as *const u8).add(h * tr * MOE_HEAD_DIM * 2).cast(),
                        self.ws.moe_head_f32.ptr.cast(),
                        tr * MOE_HEAD_DIM,
                        ptr::null_mut(),
                    )
                },
                "moe head bf16->f32",
            )?;
            check(
                unsafe {
                    magi2_f32_gemm_nt(
                        self.ws.moe_head_f32.ptr.cast(),
                        moe.router_weight.add(h * MOE_EXPERTS_PER_HEAD * MOE_HEAD_DIM),
                        (self.ws.moe_logits.ptr as *mut f32).add(h * tr * MOE_EXPERTS_PER_HEAD),
                        tr as i32,
                        MOE_EXPERTS_PER_HEAD as i32,
                        MOE_HEAD_DIM as i32,
                        0.0,
                        ptr::null_mut(),
                    )
                },
                "moe router gemm",
            )?;
        }
        check(
            unsafe {
                let logits = self.ws.moe_logits.ptr.cast();
                let ids = self.ws.moe_ids.ptr.cast();
                let probs = self.ws.moe_probs.ptr.cast();
                if let Some((scores, sigmoid)) = capture {
                    magi2_moe_router_top8_capture(
                        logits, moe.router_bias, ids, probs, scores.ptr.cast(), sigmoid.ptr.cast(),
                        tr as i32, lh as i32, MOE_ROUTE_SCALE, ptr::null_mut(),
                    )
                } else {
                    magi2_moe_router_top8(
                        logits, moe.router_bias, ids, probs,
                        tr as i32, lh as i32, MOE_ROUTE_SCALE, ptr::null_mut(),
                    )
                }
            },
            "moe router top8",
        )
    }

    fn run_moe_routed(
        &mut self, layer_idx: usize, moe: MoeMlpWeights, lr: usize, tr: usize,
        profile: &mut Option<&mut LayerProfile>, mut invalid_route: Option<&mut bool>,
    ) -> Result<(), String> {
        let lh = self.weights.plan.local_moe_heads;
        macro_rules! phase {
            ($label:literal) => {
                if let Some(profile) = profile.as_mut() {
                    profile.start($label)?;
                }
            };
        }
        phase!("moe_input_rotation+pack");
        if let Some(int8) = &self.ws.moe_int8 {
            check(
                unsafe {
                    magi2_convrot512_transpose_quant_i8(
                        self.ws.moe_in.ptr,
                        int8.rotated.ptr,
                        int8.rotated_scales.ptr.cast(),
                        tr as i32,
                        lh as i32,
                        ptr::null_mut(),
                    )
                },
                "moe_in convrot+transpose+quant_i8",
            )?;
        } else {
            check(
                unsafe {
                    magi2_snap1_convrot256_bf16(
                        self.ws.moe_in.ptr,
                        self.ws.moe_in_rot.ptr,
                        tr as i32,
                        (lh * MOE_HEAD_DIM) as i32,
                        ptr::null_mut(),
                    )
                },
                "moe_in convrot BF16",
            )?;
            // Save head-major rotated inputs before moe_in_rot is reused for reduced outputs.
            check(
                unsafe {
                    magi2_pack_seq_to_head(
                        self.ws.moe_in_rot.ptr,
                        self.ws.a2a_pack.ptr,
                        tr as i32,
                        lh as i32,
                        MOE_HEAD_DIM as i32,
                        ptr::null_mut(),
                    )
                },
                "moe transpose rotated BF16",
            )?;
        }

        // Download router IDs once; process one head at a time.
        phase!("moe_cpu_sort+transfer");
        let ids_count = lh * tr * MOE_TOP_K;
        check(unsafe { cudaDeviceSynchronize() }, "sync router")?;
        self.ws.moe_ids.download(unsafe {
            std::slice::from_raw_parts_mut(self.ws.host_moe_ids.as_mut_ptr().cast(), ids_count * 4)
        })?;

        let head_routed = tr * MOE_TOP_K;
        let mut order = vec![0i32; head_routed];
        let mut inv_order = vec![0i32; head_routed];
        let mut tiles_up: Vec<MoeTileDesc> = Vec::with_capacity(8192);
        let mut tiles_dn: Vec<MoeTileDesc> = Vec::with_capacity(2048);

        for h in 0..lh {
            if h != 0 {
                phase!("moe_cpu_sort+transfer");
            }
            let ids_h = &self.ws.host_moe_ids[h * head_routed..(h + 1) * head_routed];
            let (counts, offsets) = match expert_order(ids_h, &mut order, &mut inv_order) {
                Ok(layout) => layout,
                // The router uses -1 for a row with nonfinite scores. No
                // collectives occur inside this head loop. Do not feed
                // invalid IDs into gather: substitute a zero head and
                // still send the full, fixed-size MoE exchange below.
                Err(-1) if let Some(invalid_route) = invalid_route.as_deref_mut() => {
                    *invalid_route = true;
                    let bytes = tr * MOE_HEAD_DIM * 2;
                    let output = unsafe { self.ws.moe_in_rot.ptr.cast::<u8>().add(h * bytes).cast() };
                    check(unsafe { cudaMemset(output, 0, bytes) }, "zero failed MoE head")?;
                    continue;
                }
                Err(id) => {
                    return Err(format!("MoE layer {} local head {h}: invalid router expert ID {id}", layer_idx));
                }
            };

            tiles_up.clear();
            tiles_dn.clear();
            for e in 0..MOE_EXPERTS_PER_HEAD {
                let cnt = counts[e];
                if cnt == 0 {
                    continue;
                }
                let row_off = offsets[e];
                let local_e = (h * MOE_EXPERTS_PER_HEAD + e) as i32;
                let mut m_loc = 0i32;
                while m_loc < cnt {
                    // One ConvRot group per gate/up N-tile.
                    for nb in (0..MOE_EXPERT_INTER).step_by(CONVROT_GROUPSIZE) {
                        tiles_up.push(MoeTileDesc {
                            expert_idx: local_e,
                            row_offset: row_off,
                            row_count: cnt,
                            m_local: m_loc,
                            n_base: nb as i32,
                        });
                    }
                    // Both routed backends use 128-column down tiles.
                    for nb in (0..MOE_HEAD_DIM).step_by(128) {
                        tiles_dn.push(MoeTileDesc {
                            expert_idx: local_e,
                            row_offset: row_off,
                            row_count: cnt,
                            m_local: m_loc,
                            n_base: nb as i32,
                        });
                    }
                    m_loc += 64;
                }
            }

            self.ws.moe_order.upload(unsafe {
                std::slice::from_raw_parts(order.as_ptr().cast(), order.len() * 4)
            })?;
            self.ws.moe_inv_order.upload(unsafe {
                std::slice::from_raw_parts(inv_order.as_ptr().cast(), inv_order.len() * 4)
            })?;

            let int8 = self.ws.moe_int8.as_ref();
            phase!("moe_gather");
            check(
                unsafe {
                    if let Some(int8) = int8 {
                        magi2_moe_gather_tokens_i8(
                            (int8.rotated.ptr as *const u8).add(h * tr * MOE_HEAD_DIM).cast(),
                            (int8.rotated_scales.ptr as *const f32).add(h * tr),
                            self.ws.moe_order.ptr.cast(),
                            self.ws.moe_x_sorted.ptr,
                            int8.x_scales.ptr.cast(),
                            tr as i32,
                            MOE_HEAD_DIM as i32,
                            ptr::null_mut(),
                        )
                    } else {
                        magi2_snap1_moe_gather_tokens(
                            (self.ws.a2a_pack.ptr as *const u8).add(h * tr * MOE_HEAD_DIM * 2).cast(),
                            self.ws.moe_order.ptr.cast(),
                            self.ws.moe_x_sorted.ptr,
                            tr as i32,
                            1,
                            MOE_HEAD_DIM as i32,
                            ptr::null_mut(),
                        )
                    }
                },
                "moe gather",
            )?;

            phase!("moe_gate_up+swiglu+rot");
            self.ws.moe_tiles.upload(unsafe {
                std::slice::from_raw_parts(
                    tiles_up.as_ptr().cast(),
                    tiles_up.len() * std::mem::size_of::<MoeTileDesc>(),
                )
            })?;
            check(
                unsafe {
                    if let Some(int8) = int8 {
                        magi2_moe_grouped_gate_up_swiglu_rot_w4a8(
                            self.ws.moe_x_sorted.ptr,
                            int8.x_scales.ptr.cast(),
                            moe.w_gate_up,
                            moe.s_gate_up,
                            self.ws.moe_h_sorted.ptr,
                            int8.h_scales.ptr.cast(),
                            self.ws.moe_tiles.ptr.cast(),
                            tiles_up.len() as i32,
                            MOE_EXPERT_INTER as i32,
                            MOE_HEAD_DIM as i32,
                            ptr::null_mut(),
                        )
                    } else {
                        magi2_snap1_moe_grouped_gate_up_swiglu_rot_w4a16(
                            self.ws.moe_x_sorted.ptr,
                            moe.w_gate_up,
                            moe.s_gate_up,
                            self.ws.moe_h_sorted.ptr,
                            self.ws.moe_tiles.ptr.cast(),
                            tiles_up.len() as i32,
                            MOE_EXPERT_INTER as i32,
                            MOE_HEAD_DIM as i32,
                            ptr::null_mut(),
                        )
                    }
                },
                "moe grouped gate_up+swiglu+rot",
            )?;

            phase!("moe_down");
            self.ws.moe_tiles.upload(unsafe {
                std::slice::from_raw_parts(
                    tiles_dn.as_ptr().cast(),
                    tiles_dn.len() * std::mem::size_of::<MoeTileDesc>(),
                )
            })?;
            check(
                unsafe {
                    if let Some(int8) = int8 {
                        magi2_moe_grouped_down_w4a8(
                            self.ws.moe_h_sorted.ptr,
                            int8.h_scales.ptr.cast(),
                            moe.w_down,
                            moe.s_down,
                            self.ws.moe_y_sorted.ptr,
                            self.ws.moe_tiles.ptr.cast(),
                            tiles_dn.len() as i32,
                            MOE_HEAD_DIM as i32,
                            MOE_EXPERT_INTER as i32,
                            ptr::null_mut(),
                        )
                    } else {
                        magi2_snap1_moe_grouped_w4a16(
                            self.ws.moe_h_sorted.ptr,
                            moe.w_down,
                            moe.s_down,
                            self.ws.moe_y_sorted.ptr,
                            self.ws.moe_tiles.ptr.cast(),
                            tiles_dn.len() as i32,
                            MOE_HEAD_DIM as i32,
                            MOE_EXPERT_INTER as i32,
                            ptr::null_mut(),
                        )
                    }
                },
                "moe grouped down",
            )?;

            // Deterministic weighted reduce into contiguous [lh, tr, 512] in moe_in_rot (reused!)
            phase!("moe_weighted_reduce");
            let reduce = if int8.is_some() {
                magi2_moe_weighted_reduce
            } else {
                magi2_snap1_moe_weighted_reduce
            };
            let out_head_ptr = unsafe {
                (self.ws.moe_in_rot.ptr as *mut u8).add(h * tr * MOE_HEAD_DIM * 2).cast()
            };
            let probs_head_ptr = unsafe {
                (self.ws.moe_probs.ptr as *const f32).add(h * head_routed)
            };
            check(
                unsafe {
                    reduce(
                        self.ws.moe_y_sorted.ptr,
                        self.ws.moe_inv_order.ptr.cast(),
                        probs_head_ptr,
                        out_head_ptr,
                        tr as i32,
                        1,
                        MOE_HEAD_DIM as i32,
                        ptr::null_mut(),
                    )
                },
                "moe weighted reduce",
            )?;
        }

        // Unpack [lh, tr, 512] -> [tr, lh, 512] into moe_out -> EP4 Ring All-to-All head_to_seq!
        phase!("moe_unpack+head_to_seq");
        check(
            unsafe {
                magi2_unpack_head_to_seq(
                    self.ws.moe_in_rot.ptr,
                    self.ws.moe_out.ptr,
                    tr as i32,
                    lh as i32,
                    MOE_HEAD_DIM as i32,
                    ptr::null_mut(),
                )
            },
            "moe unpack heads",
        )?;
        self.head_to_seq(self.ws.moe_out.ptr, self.ws.dense_pair.ptr, lr, lh * MOE_HEAD_DIM)?;
        Ok(())
    }

    /// Offline, one-rank replay with fixed reference routes in native head-major layout.
    pub fn check_l02_stages(
        &mut self, rows: usize, split: &[u8], ids: &[u8], weights: &[u8],
        observe: &mut impl FnMut(StageOutput, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.weights.plan.world_size != 1 || rows == 0
            || rows > self.ws.max_local_rows || split.len() != Tap::MlpSplit.candidate_bytes(rows)
            || ids.len() != Tap::RouterIds.candidate_bytes(rows)
            || weights.len() != Tap::RouterWeights.candidate_bytes(rows)
        {
            return Err("invalid offline L02 stage inputs".into());
        }
        let layer = self.weights.layers.iter()
            .find(|layer| layer.layer_idx == 2)
            .ok_or("pack lacks L02")?;
        let LayerMlpWeights::Moe(moe) = layer.mlp else {
            return Err("offline L02 stages require MoE weights".into());
        };
        let bias_bytes = MOE_NUM_HEADS * MOE_EXPERTS_PER_HEAD * size_of::<f32>();
        let score_bytes = Tap::RouterScores.candidate_bytes(rows);
        let mut bytes = vec![0; bias_bytes];
        // Read the immutable allocation passed to the native router, in [head, expert] order.
        check(
            unsafe {
                cudaMemcpy(
                    bytes.as_mut_ptr().cast(), moe.router_bias.cast(), bias_bytes, CUDA_MEMCPY_D2H,
                )
            },
            "capture L02 router bias",
        )?;
        observe(StageOutput::RouterBias, &bytes)?;
        let mut capture = |output, dev: &DevBuf, len| {
            bytes.resize(len, 0);
            dev.download(&mut bytes)?;
            observe(output, &bytes)
        };
        self.ws.dense_pair.upload(split)?;
        let scores = DevBuf::alloc(score_bytes)?;
        let sigmoid = DevBuf::alloc(score_bytes)?;
        self.run_moe_router(moe, rows, rows, &mut None, Some((&scores, &sigmoid)))?;
        capture(StageOutput::Block(Tap::RouterScores), &scores, score_bytes)?;
        capture(StageOutput::Sigmoid, &sigmoid, score_bytes)?;
        drop((scores, sigmoid));
        capture(StageOutput::Block(Tap::RouterIds), &self.ws.moe_ids, ids.len())?;
        capture(StageOutput::Block(Tap::RouterWeights), &self.ws.moe_probs, weights.len())?;
        self.ws.moe_ids.upload(ids)?;
        self.ws.moe_probs.upload(weights)?;
        self.run_moe_routed(2, moe, rows, rows, &mut None, None)?;
        capture(
            StageOutput::Block(Tap::RoutedOut),
            &self.ws.dense_pair,
            Tap::RoutedOut.candidate_bytes(rows),
        )
    }

    /// Profile the actual layer path with synchronized wall times per phase.
    pub fn profile_layer_breakdown(&mut self, layer: LayerWeights, ctx: &SeqContext) -> Result<(), String> {
        let mode = self.modes();
        println!(
            "=== PROFILE L{:02} ({}, lr={}, tr={}, {mode}) ===",
            layer.layer_idx,
            if is_moe_layer(layer.layer_idx) { "MoE" } else { "Dense" },
            ctx.local_rows, ctx.total_rows,
        );
        check(unsafe { cudaDeviceSynchronize() }, "profile initial sync")?;
        let mut profile = LayerProfile::default();
        self.run_layer_impl(layer, ctx, None, Some(&mut profile), None)?;
        profile.finish_phase()?;
        let mut total = 0.0;
        for (label, ms) in profile.phases {
            println!("  {label:32}: {ms:7.2} ms ({mode})");
            total += ms;
        }
        println!("  {:32}: {total:7.2} ms ({mode})", "LAYER TOTAL");
        Ok(())
    }

    /// A daemon step always completes all shape-driven layer collectives.
    pub(crate) fn run_job_layers(&mut self, ctx: &SeqContext, mut layer_complete: impl FnMut()) -> Result<bool, String> {
        let mut invalid_route = false;
        for index in 0..self.weights.layers.len() {
            let layer = self.weights.layers[index];
            self.run_layer_impl(layer, ctx, None, None, Some(&mut invalid_route))?;
            layer_complete();
        }
        check(unsafe { cudaDeviceSynchronize() }, "sync all layers")?;
        Ok(invalid_route)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solo_projections_match_rank_slices_at_the_dispatch_boundary() {
        let span = NonZeroUsize::new(512);
        let exact = ProjectionDispatch {
            fp8: false,
            historical: false,
            packed_scratch: 0,
            output_scratch: 0,
        };
        let sizes = [1801, 142, 105];
        let groups = |sizes, num_mod, span| grouped_projection_pieces(sizes, num_mod, span).collect::<Vec<_>>();
        assert_eq!(groups(sizes, 1, None), [(0, 0..2048)]);
        assert_eq!(groups(sizes, 3, None), [(0, 0..1801), (1, 1801..1943), (2, 1943..2048)]);
        assert_eq!(exact.kernel(1801, 6144, 6144), ProjectionKernel::UnpackedBf16);
        let shared = groups(sizes, 1, span);
        let modal = groups(sizes, 3, span);
        assert_eq!(shared, [(0, 0..512), (0, 512..1024), (0, 1024..1536), (0, 1536..2048)]);
        assert_eq!(modal, [
            (0, 0..512), (0, 512..1024), (0, 1024..1536), (0, 1536..1801),
            (1, 1801..1943), (2, 1943..2048),
        ]);
        assert_eq!(groups([511, 0, 2], 3, span), [(0, 0..511), (2, 511..512), (2, 512..513)]);
        for (_, rows) in shared.into_iter().chain(modal) {
            assert_eq!(exact.kernel(rows.len(), 6144, 6144), ProjectionKernel::FusedW4A16);
        }
    }
}
