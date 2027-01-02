use crate::safetensors::SafetensorsStore;
use crate::{LayerAttnKind, MuseGlimmerConfig};
use fuego_kernels::*;
use fuego_rdma::{RdmaGroup, RdmaPeer, Topology};
use fuego_spec::{verify_exact_deterministic_tree, DraftTree, VerifyResult};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

pub const SWA_RING_CAP: usize = 4096;
pub const SWA_RING_MASK: usize = 4095;

/// Exact per-rank tensor-parallel sharding layout for Muse-Glimmer-1.5-30B-NVFP4 (TP1, TP2, TP3, TP4).
/// Guarantees every Q/KV/MLP/Vocab shard satisfies Flash-GQA (`n_q % 8 == 0`) and NVFP4 (`M % 16 == 0, K % 16 == 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TpShardLayout {
    pub tp_rank: usize,
    pub tp_size: usize,
    pub q_head_start: usize,
    pub n_q_local: usize,
    pub kv_head_start: usize,
    pub n_kv_local: usize,
    pub inter_start: usize,
    pub inter_local: usize,
    pub vocab_start: usize,
    pub vocab_local: usize,
}

impl TpShardLayout {
    pub fn for_muse(tp_rank: usize, tp_size: usize) -> Self {
        assert!((1..=4).contains(&tp_size), "tp_size must be 1, 2, 3, or 4");
        assert!(tp_rank < tp_size);
        let (q_head_start, n_q_local, kv_head_start, n_kv_local) = match tp_size {
            1 => (0, 32, 0, 2),
            2 => (tp_rank * 16, 16, tp_rank, 1),
            3 => match tp_rank {
                0 => (0, 16, 0, 1),
                1 => (16, 8, 1, 1),
                _ => (24, 8, 1, 1),
            },
            4 => (tp_rank * 8, 8, tp_rank / 2, 1),
            _ => unreachable!(),
        };
        let inter_local = 19968 / tp_size; // 19968, 9984, 6656, 4992 (all multiples of 64!)
        let inter_start = tp_rank * inter_local;

        let v_full = 202048usize;
        let (vocab_start, vocab_local) = match tp_size {
            1 => (0, v_full),
            2 => (tp_rank * 101024, 101024),
            3 => match tp_rank {
                0 => (0, 67392),
                1 => (67392, 67392),
                _ => (134784, 67264),
            },
            4 => (tp_rank * 50512, 50512),
            _ => unreachable!(),
        };
        Self {
            tp_rank,
            tp_size,
            q_head_start,
            n_q_local,
            kv_head_start,
            n_kv_local,
            inter_start,
            inter_local,
            vocab_start,
            vocab_local,
        }
    }
}

pub struct Nvfp4Linear {
    pub w: DeviceBuf,
    pub s: DeviceBuf,
    pub scale2: f32,
    pub m: i32,
    pub k: i32,
}

impl Nvfp4Linear {
    pub fn load(store: &SafetensorsStore, prefix: &str) -> Result<Self, String> {
        let w_name = format!("{}.weight", prefix);
        let s_name = format!("{}.weight_scale", prefix);
        let s2_name = format!("{}.weight_scale_2", prefix);
        let wm = store.meta(&w_name)?;
        let m = wm.shape[0] as i32;
        let k = (wm.shape[1] * 2) as i32;

        let wb = store.read_bytes(&w_name)?;
        let sb = store.read_bytes(&s_name)?;
        let scale2 = store.read_f32_scalar(&s2_name)?;

        let w = DeviceBuf::alloc(wb.len());
        w.copy_from_slice(&wb);
        let s = DeviceBuf::alloc(sb.len());
        s.copy_from_slice(&sb);

        Ok(Self { w, s, scale2, m, k })
    }

    pub fn load_row_shard(
        store: &SafetensorsStore,
        prefix: &str,
        row_start: usize,
        row_count: usize,
    ) -> Result<Self, String> {
        let w_name = format!("{}.weight", prefix);
        let s_name = format!("{}.weight_scale", prefix);
        let s2_name = format!("{}.weight_scale_2", prefix);
        let wm = store.meta(&w_name)?;
        let m_full = wm.shape[0];
        let k_half = wm.shape[1];
        let k = k_half * 2;
        let k_grp = k / 16;
        assert!(row_start + row_count <= m_full);

        let wb = store.read_bytes(&w_name)?;
        let sb = store.read_bytes(&s_name)?;
        let scale2 = store.read_f32_scalar(&s2_name)?;

        let w_slice = &wb[row_start * k_half..(row_start + row_count) * k_half];
        let s_slice = &sb[row_start * k_grp..(row_start + row_count) * k_grp];

        let w = DeviceBuf::alloc(w_slice.len());
        w.copy_from_slice(w_slice);
        let s = DeviceBuf::alloc(s_slice.len());
        s.copy_from_slice(s_slice);

        Ok(Self {
            w,
            s,
            scale2,
            m: row_count as i32,
            k: k as i32,
        })
    }

    pub fn load_col_shard(
        store: &SafetensorsStore,
        prefix: &str,
        col_start: usize,
        col_count: usize,
    ) -> Result<Self, String> {
        assert!(col_start % 16 == 0 && col_count % 16 == 0);
        let w_name = format!("{}.weight", prefix);
        let s_name = format!("{}.weight_scale", prefix);
        let s2_name = format!("{}.weight_scale_2", prefix);
        let wm = store.meta(&w_name)?;
        let m = wm.shape[0];
        let k_half_full = wm.shape[1];
        let k_grp_full = k_half_full / 8;

        let wb = store.read_bytes(&w_name)?;
        let sb = store.read_bytes(&s_name)?;
        let scale2 = store.read_f32_scalar(&s2_name)?;

        let w_c0 = col_start / 2;
        let w_clen = col_count / 2;
        let s_c0 = col_start / 16;
        let s_clen = col_count / 16;

        let mut w_out = Vec::with_capacity(m * w_clen);
        let mut s_out = Vec::with_capacity(m * s_clen);
        for r in 0..m {
            let wr = r * k_half_full;
            w_out.extend_from_slice(&wb[wr + w_c0..wr + w_c0 + w_clen]);
            let sr = r * k_grp_full;
            s_out.extend_from_slice(&sb[sr + s_c0..sr + s_c0 + s_clen]);
        }

        let w = DeviceBuf::alloc(w_out.len());
        w.copy_from_slice(&w_out);
        let s = DeviceBuf::alloc(s_out.len());
        s.copy_from_slice(&s_out);

        Ok(Self {
            w,
            s,
            scale2,
            m: m as i32,
            k: col_count as i32,
        })
    }

    #[inline]
    pub fn matmul(&self, x: *const c_void, y: *mut c_void, t: i32, stream: CudaStream) {
        unsafe {
            spark_launch_nvfp4_gemm(
                self.w.ptr as *const u8,
                self.s.ptr as *const c_void,
                self.scale2,
                x, y, self.m, self.k, t, stream,
            );
        }
    }
}

/// Fused multi-projection NVFP4 linear (2, 3, or 4 projections sharing input X with exact per-tensor scale2).
pub struct FusedNvfp4Linear {
    pub w: DeviceBuf,
    pub s: DeviceBuf,
    pub m_segs: Vec<i32>,
    pub s2_segs: Vec<f32>,
    pub k: i32,
}

impl FusedNvfp4Linear {
    pub fn load_segments(
        store: &SafetensorsStore,
        segs: &[(&str, usize, usize)],
    ) -> Result<Self, String> {
        let mut w_all = Vec::new();
        let mut s_all = Vec::new();
        let mut m_segs = Vec::with_capacity(segs.len());
        let mut s2_segs = Vec::with_capacity(segs.len());
        let mut k_common = 0usize;

        for &(prefix, row_start, req_count) in segs {
            let w_name = format!("{}.weight", prefix);
            let s_name = format!("{}.weight_scale", prefix);
            let s2_name = format!("{}.weight_scale_2", prefix);
            let wm = store.meta(&w_name)?;
            let m_full = wm.shape[0];
            let k_half = wm.shape[1];
            let k = k_half * 2;
            let k_grp = k / 16;
            let row_count = if req_count == 0 { m_full } else { req_count };
            assert!(row_start + row_count <= m_full);
            if k_common == 0 {
                k_common = k;
            } else {
                assert_eq!(k_common, k);
            }

            let wb = store.read_bytes(&w_name)?;
            let sb = store.read_bytes(&s_name)?;
            let scale2 = store.read_f32_scalar(&s2_name)?;

            w_all.extend_from_slice(&wb[row_start * k_half..(row_start + row_count) * k_half]);
            s_all.extend_from_slice(&sb[row_start * k_grp..(row_start + row_count) * k_grp]);
            m_segs.push(row_count as i32);
            s2_segs.push(scale2);
        }

        let w = DeviceBuf::alloc(w_all.len());
        w.copy_from_slice(&w_all);
        let s = DeviceBuf::alloc(s_all.len());
        s.copy_from_slice(&s_all);
        Ok(Self {
            w,
            s,
            m_segs,
            s2_segs,
            k: k_common as i32,
        })
    }

    #[inline]
    pub fn matmul2(&self, x: *const c_void, y0: *mut c_void, y1: *mut c_void, t: i32, stream: CudaStream) {
        unsafe {
            spark_launch_nvfp4_fused2_gemm(
                self.w.ptr as *const u8, self.s.ptr as *const c_void,
                self.m_segs[0], self.s2_segs[0], y0,
                self.m_segs[1], self.s2_segs[1], y1,
                x, self.k, t, stream,
            );
        }
    }

    #[inline]
    pub fn matmul3(
        &self, x: *const c_void,
        y0: *mut c_void, y1: *mut c_void, y2: *mut c_void,
        t: i32, stream: CudaStream,
    ) {
        unsafe {
            spark_launch_nvfp4_fused3_gemm(
                self.w.ptr as *const u8, self.s.ptr as *const c_void,
                self.m_segs[0], self.s2_segs[0], y0,
                self.m_segs[1], self.s2_segs[1], y1,
                self.m_segs[2], self.s2_segs[2], y2,
                x, self.k, t, stream,
            );
        }
    }

    #[inline]
    pub fn matmul_tail2(
        &self, x: *const c_void, y1: *mut c_void, y2: *mut c_void, t: i32, stream: CudaStream,
    ) {
        let w_off = (self.m_segs[0] as usize) * ((self.k as usize) / 2);
        let s_off = (self.m_segs[0] as usize) * ((self.k as usize) / 16);
        unsafe {
            spark_launch_nvfp4_fused2_gemm(
                (self.w.ptr as *const u8).add(w_off),
                (self.s.ptr as *const u8).add(s_off) as *const c_void,
                self.m_segs[1], self.s2_segs[1], y1,
                self.m_segs[2], self.s2_segs[2], y2,
                x, self.k, t, stream,
            );
        }
    }

    #[inline]
    pub fn matmul4(
        &self, x: *const c_void,
        y0: *mut c_void, y1: *mut c_void, y2: *mut c_void, y3: *mut c_void,
        t: i32, stream: CudaStream,
    ) {
        unsafe {
            spark_launch_nvfp4_fused4_gemm(
                self.w.ptr as *const u8, self.s.ptr as *const c_void,
                self.m_segs[0], self.s2_segs[0], y0,
                self.m_segs[1], self.s2_segs[1], y1,
                self.m_segs[2], self.s2_segs[2], y2,
                self.m_segs[3], self.s2_segs[3], y3,
                x, self.k, t, stream,
            );
        }
    }
}

fn load_bf16_vec(store: &SafetensorsStore, name: &str) -> Result<DeviceBuf, String> {
    let b = store.read_bytes(name)?;
    let d = DeviceBuf::alloc(b.len());
    d.copy_from_slice(&b);
    Ok(d)
}

pub struct MuseLayer {
    pub input_ln: DeviceBuf,
    pub post_attn_ln: DeviceBuf,
    pub pre_ffn_ln: DeviceBuf,
    pub post_ffn_ln: DeviceBuf,
    pub qkvg_proj: FusedNvfp4Linear,
    pub o_proj: Nvfp4Linear,
    pub mlp_gu: FusedNvfp4Linear,
    pub mlp_down: Nvfp4Linear,
}

/// Layer-specific KV cache storage:
/// - 39 local SWA layers: fixed 4096-slot circular ring buffer per sequence (BF16).
/// - 13 global NoPE layers: native Muse-Glimmer NVFP4 1x16 KV cache (3.56x less memory & bandwidth!).
pub enum KvCacheLayer {
    SwaBf16 {
        k: DeviceBuf,
        v: DeviceBuf,
    },
    GlobalNvfp4 {
        k_q: DeviceBuf,
        k_s: DeviceBuf,
        v_q: DeviceBuf,
        v_s: DeviceBuf,
    },
}

pub struct TpSplitGraphs {
    pub attn_graphs: Vec<CudaGraphExec>,
    pub mlp_graphs: Vec<CudaGraphExec>,
    pub head_graph: CudaGraphExec,
}

impl Drop for TpSplitGraphs {
    fn drop(&mut self) {
        unsafe {
            for &g in &self.attn_graphs {
                spark_cuda_graph_destroy(g);
            }
            for &g in &self.mlp_graphs {
                spark_cuda_graph_destroy(g);
            }
            spark_cuda_graph_destroy(self.head_graph);
        }
    }
}

pub struct MuseGlimmerRunner {
    pub cfg: MuseGlimmerConfig,
    pub tp_rank: usize,
    pub tp_size: usize,
    pub n_q_local: usize,
    pub n_kv_local: usize,
    pub inter_local: usize,
    pub vocab_local: usize,
    pub vocab_offset: usize,
    pub max_seq: usize,
    pub max_t: usize,
    pub n_slots: usize,
    pub stream: CudaStream,

    pub rdma: Option<RdmaPeer>,
    pub rdma_group: Option<RdmaGroup>,

    pub embed: Nvfp4Linear,
    pub layers: Vec<MuseLayer>,
    pub final_norm: DeviceBuf,
    pub lm_head: Nvfp4Linear,

    pub kv_caches: Vec<KvCacheLayer>,

    pub d_tok_ids: DeviceBuf,
    pub d_pos_ids: DeviceBuf,
    pub d_slot_ids: DeviceBuf,
    pub d_prefix_len: DeviceBuf,
    pub d_tree_mask: DeviceBuf,
    pub d_seq_ids: DeviceBuf,
    pub d_seq_prefix_lens: DeviceBuf,
    pub d_seq_local_idx: DeviceBuf,

    pub d_h: DeviceBuf,
    pub d_norm: DeviceBuf,
    pub d_q: DeviceBuf,
    pub d_k: DeviceBuf,
    pub d_v: DeviceBuf,
    pub d_gate: DeviceBuf,
    pub d_attn_out: DeviceBuf,
    pub d_o_out: DeviceBuf,
    pub d_mlp_g: DeviceBuf,
    pub d_mlp_u: DeviceBuf,
    pub d_mlp_act: DeviceBuf,
    pub d_logits_bf16: DeviceBuf,
    pub d_logits_f32: DeviceBuf,
    pub d_argmax: DeviceBuf,
    pub d_argmax_val: DeviceBuf,

    pub d_dflash_feats: DeviceBuf,

    pub graph_t1: Option<CudaGraphExec>,
    pub graph_t16_block: Option<CudaGraphExec>,
    pub graph_t16_tree: Option<CudaGraphExec>,
    pub graph_batch: HashMap<usize, CudaGraphExec>,

    pub tp_graphs_t1: Option<TpSplitGraphs>,
    pub tp_graphs_t16_block: Option<TpSplitGraphs>,
    pub tp_graphs_batch: HashMap<usize, TpSplitGraphs>,
}

impl MuseGlimmerRunner {
    pub fn load<P: AsRef<Path>>(model_dir: P, max_seq: usize, max_t: usize) -> Result<Self, String> {
        Self::load_tp_group(model_dir, max_seq, max_t, 1, 0, 1, None, None)
    }

    pub fn load_with_slots<P: AsRef<Path>>(
        model_dir: P,
        max_seq: usize,
        max_t: usize,
        n_slots: usize,
    ) -> Result<Self, String> {
        Self::load_tp_group(model_dir, max_seq, max_t, n_slots, 0, 1, None, None)
    }

    pub fn load_tp<P: AsRef<Path>>(
        model_dir: P,
        max_seq: usize,
        max_t: usize,
        tp_rank: usize,
        tp_size: usize,
        rdma: Option<RdmaPeer>,
    ) -> Result<Self, String> {
        Self::load_tp_group(model_dir, max_seq, max_t, 1, tp_rank, tp_size, rdma, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_tp_group<P: AsRef<Path>>(
        model_dir: P,
        max_seq: usize,
        max_t: usize,
        n_slots: usize,
        tp_rank: usize,
        tp_size: usize,
        rdma: Option<RdmaPeer>,
        rdma_group: Option<RdmaGroup>,
    ) -> Result<Self, String> {
        assert!((1..=4).contains(&tp_size), "tp_size must be 1..=4");
        assert!(tp_rank < tp_size);
        let t0 = Instant::now();
        let cfg = MuseGlimmerConfig::muse_1_5_30b();
        let store = SafetensorsStore::open(model_dir)?;

        let mut stream: CudaStream = std::ptr::null_mut();
        assert_eq!(unsafe { spark_cuda_stream_create(&mut stream) }, 0);

        if let Some(ref peer) = rdma {
            let (tx_p, bytes) = peer.tx_base();
            let (rx_p, _) = peer.rx_base();
            unsafe {
                assert_eq!(spark_cuda_host_register(tx_p, bytes), 0, "cudaHostRegister tx failed");
                assert_eq!(spark_cuda_host_register(rx_p, bytes), 0, "cudaHostRegister rx failed");
            }
        }
        if let Some(ref grp) = rdma_group {
            crate::tp::register_rdma_group_uma(grp);
        }

        let layout = TpShardLayout::for_muse(tp_rank, tp_size);
        let n_q_local = layout.n_q_local;
        let n_kv_local = layout.n_kv_local;
        let q_dim_start = layout.q_head_start * cfg.head_dim;
        let q_dim_local = n_q_local * cfg.head_dim;
        let kv_dim_start = layout.kv_head_start * cfg.head_dim;
        let kv_dim_local = n_kv_local * cfg.head_dim;
        let inter_start = layout.inter_start;
        let inter_local = layout.inter_local;
        let vocab_local = layout.vocab_local;
        let vocab_offset = layout.vocab_start;

        let embed = Nvfp4Linear::load(&store, "model.language_model.embed_tokens")?;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("model.language_model.layers.{}", l);
            let qp = format!("{}.self_attn.q_proj", p);
            let kp = format!("{}.self_attn.k_proj", p);
            let vp = format!("{}.self_attn.v_proj", p);
            let gp = format!("{}.self_attn.gate_proj", p);
            let op = format!("{}.self_attn.o_proj", p);
            let mg = format!("{}.mlp.gate_proj", p);
            let mu = format!("{}.mlp.up_proj", p);
            let md = format!("{}.mlp.down_proj", p);

            let (qkvg_proj, o_proj, mlp_gu, mlp_down) = if tp_size == 1 {
                (
                    FusedNvfp4Linear::load_segments(&store, &[(&qp, 0, 0), (&kp, 0, 0), (&vp, 0, 0), (&gp, 0, 0)])?,
                    Nvfp4Linear::load(&store, &op)?,
                    FusedNvfp4Linear::load_segments(&store, &[(&mg, 0, 0), (&mu, 0, 0)])?,
                    Nvfp4Linear::load(&store, &md)?,
                )
            } else {
                (
                    FusedNvfp4Linear::load_segments(
                        &store,
                        &[
                            (&qp, q_dim_start, q_dim_local),
                            (&kp, kv_dim_start, kv_dim_local),
                            (&vp, kv_dim_start, kv_dim_local),
                            (&gp, q_dim_start, q_dim_local),
                        ],
                    )?,
                    Nvfp4Linear::load_col_shard(&store, &op, q_dim_start, q_dim_local)?,
                    FusedNvfp4Linear::load_segments(
                        &store,
                        &[
                            (&mg, inter_start, inter_local),
                            (&mu, inter_start, inter_local),
                        ],
                    )?,
                    Nvfp4Linear::load_col_shard(&store, &md, inter_start, inter_local)?,
                )
            };
            layers.push(MuseLayer {
                input_ln: load_bf16_vec(&store, &format!("{}.input_layernorm.weight", p))?,
                post_attn_ln: load_bf16_vec(&store, &format!("{}.post_attention_layernorm.weight", p))?,
                pre_ffn_ln: load_bf16_vec(&store, &format!("{}.pre_feedforward_layernorm.weight", p))?,
                post_ffn_ln: load_bf16_vec(&store, &format!("{}.post_feedforward_layernorm.weight", p))?,
                qkvg_proj,
                o_proj,
                mlp_gu,
                mlp_down,
            });
        }
        let final_norm = load_bf16_vec(&store, "model.language_model.norm.weight")?;
        let lm_head = if tp_size == 1 {
            Nvfp4Linear::load(&store, "lm_head")?
        } else {
            Nvfp4Linear::load_row_shard(&store, "lm_head", vocab_offset, vocab_local)?
        };

        // Hybrid KV cache allocation:
        // - 39 SWA layers: n_slots * 4096 ring buffer (BF16)
        // - 13 Global NoPE layers: n_slots * max_seq NVFP4 1x16 (64B q + 8B s per head!)
        let mut kv_caches = Vec::with_capacity(cfg.num_layers);
        let mut total_kv_mb = 0.0f64;
        for l in 0..cfg.num_layers {
            match cfg.layer_kind(l) {
                LayerAttnKind::SlidingWindow(_) => {
                    let bytes = n_slots * SWA_RING_CAP * kv_dim_local * 2;
                    total_kv_mb += (bytes * 2) as f64 / (1024.0 * 1024.0);
                    kv_caches.push(KvCacheLayer::SwaBf16 {
                        k: DeviceBuf::alloc_zeroed(bytes),
                        v: DeviceBuf::alloc_zeroed(bytes),
                    });
                }
                LayerAttnKind::GlobalNoPE => {
                    let q_bytes = n_slots * max_seq * n_kv_local * 64;
                    let s_bytes = n_slots * max_seq * n_kv_local * 8;
                    total_kv_mb += ((q_bytes + s_bytes) * 2) as f64 / (1024.0 * 1024.0);
                    kv_caches.push(KvCacheLayer::GlobalNvfp4 {
                        k_q: DeviceBuf::alloc_zeroed(q_bytes),
                        k_s: DeviceBuf::alloc_zeroed(s_bytes),
                        v_q: DeviceBuf::alloc_zeroed(q_bytes),
                        v_s: DeviceBuf::alloc_zeroed(s_bytes),
                    });
                }
            }
        }

        let h = cfg.hidden_size;
        let runner = Self {
            cfg,
            tp_rank,
            tp_size,
            n_q_local,
            n_kv_local,
            inter_local,
            vocab_local,
            vocab_offset,
            max_seq,
            max_t,
            n_slots,
            stream,
            rdma,
            rdma_group,
            embed,
            layers,
            final_norm,
            lm_head,
            kv_caches,
            d_tok_ids: DeviceBuf::alloc(max_t * 4),
            d_pos_ids: DeviceBuf::alloc(max_t * 4),
            d_slot_ids: DeviceBuf::alloc(max_t * 4),
            d_prefix_len: DeviceBuf::alloc(4),
            d_tree_mask: DeviceBuf::alloc(max_t * 4),
            d_seq_ids: DeviceBuf::alloc(max_t * 4),
            d_seq_prefix_lens: DeviceBuf::alloc(max_t * 4),
            d_seq_local_idx: DeviceBuf::alloc(max_t * 4),
            d_h: DeviceBuf::alloc(max_t * h * 2),
            d_norm: DeviceBuf::alloc(max_t * h * 2),
            d_q: DeviceBuf::alloc(max_t * q_dim_local * 2),
            d_k: DeviceBuf::alloc(max_t * kv_dim_local * 2),
            d_v: DeviceBuf::alloc(max_t * kv_dim_local * 2),
            d_gate: DeviceBuf::alloc(max_t * q_dim_local * 2),
            d_attn_out: DeviceBuf::alloc(max_t * q_dim_local * 2),
            d_o_out: DeviceBuf::alloc(max_t * h * 2),
            d_mlp_g: DeviceBuf::alloc(max_t * inter_local * 2),
            d_mlp_u: DeviceBuf::alloc(max_t * inter_local * 2),
            d_mlp_act: DeviceBuf::alloc(max_t * inter_local * 2),
            d_logits_bf16: DeviceBuf::alloc(max_t.min(128) * (vocab_local + 64) * 2),
            d_logits_f32: DeviceBuf::alloc(max_t.min(128) * (vocab_local + 64) * 4),
            d_argmax: DeviceBuf::alloc(max_t.min(128) * 4),
            d_argmax_val: DeviceBuf::alloc(max_t.min(128) * 4),
            d_dflash_feats: DeviceBuf::alloc(5 * max_t * h * 2),
            graph_t1: None,
            graph_t16_block: None,
            graph_t16_tree: None,
            graph_batch: HashMap::new(),
            tp_graphs_t1: None,
            tp_graphs_t16_block: None,
            tp_graphs_batch: HashMap::new(),
        };
        println!(
            "Loaded Muse-Glimmer-1.5-30B-NVFP4 v0.3 (TP {}/{}, {} slots x {} ctx, SWA-Ring+NVFP4-KV={:.0} MB) in {:.2}s",
            tp_rank, tp_size, n_slots, max_seq, total_kv_mb, t0.elapsed().as_secs_f64()
        );
        Ok(runner)
    }

    #[inline]
    fn enqueue_layer_attn(
        &self,
        l_idx: usize,
        t: i32,
        use_tree_mask: bool,
        batched: bool,
    ) {
        let n_q = self.n_q_local as i32;
        let n_kv = self.n_kv_local as i32;
        let attn_scale = (self.cfg.head_dim as f32).powf(-0.5);
        let tmask_ptr = if use_tree_mask { self.d_tree_mask.ptr as *const u32 } else { std::ptr::null() };
        let (seq_ids_ptr, seq_pfx_ptr, seq_loc_ptr) = if batched {
            (
                self.d_seq_ids.ptr as *const i32,
                self.d_seq_prefix_lens.ptr as *const i32,
                self.d_seq_local_idx.ptr as *const i32,
            )
        } else {
            (std::ptr::null(), std::ptr::null(), std::ptr::null())
        };

        unsafe {
            match &self.kv_caches[l_idx] {
                KvCacheLayer::SwaBf16 { k, v } => {
                    let sw = match self.cfg.layer_kind(l_idx) {
                        LayerAttnKind::SlidingWindow(w) => w as i32,
                        LayerAttnKind::GlobalNoPE => 0,
                    };
                    spark_launch_qk_norm_rope_kv_write_swa_v3(
                        self.d_q.ptr, self.d_k.ptr, self.d_v.ptr,
                        k.ptr, v.ptr,
                        self.d_pos_ids.ptr as *const i32,
                        self.d_slot_ids.ptr as *const i32,
                        seq_ids_ptr,
                        t, n_q, n_kv,
                        self.cfg.qk_scale_factor, 1e-5, self.cfg.rope_theta as f32,
                        self.stream,
                    );
                    spark_launch_flash_gqa_swa_v3(
                        self.d_q.ptr, k.ptr, v.ptr,
                        self.d_gate.ptr, self.d_attn_out.ptr,
                        self.d_pos_ids.ptr as *const i32,
                        tmask_ptr,
                        self.d_prefix_len.ptr as *const i32,
                        seq_ids_ptr, seq_pfx_ptr, seq_loc_ptr,
                        t, n_q, n_kv, sw, attn_scale, self.stream,
                    );
                }
                KvCacheLayer::GlobalNvfp4 { k_q, k_s, v_q, v_s } => {
                    spark_launch_qk_norm_kv_write_nvfp4_v3(
                        self.d_q.ptr, self.d_k.ptr, self.d_v.ptr,
                        k_q.ptr as *mut u8, k_s.ptr, v_q.ptr as *mut u8, v_s.ptr,
                        self.d_slot_ids.ptr as *const i32,
                        seq_ids_ptr,
                        t, n_q, n_kv, self.max_seq as i32,
                        self.cfg.qk_scale_factor, 1e-5, self.stream,
                    );
                    spark_launch_flash_gqa_nvfp4_v3(
                        self.d_q.ptr,
                        k_q.ptr as *const u8, k_s.ptr, v_q.ptr as *const u8, v_s.ptr,
                        self.d_gate.ptr, self.d_attn_out.ptr,
                        tmask_ptr,
                        self.d_prefix_len.ptr as *const i32,
                        seq_ids_ptr, seq_pfx_ptr, seq_loc_ptr,
                        t, n_q, n_kv, self.max_seq as i32, attn_scale, self.stream,
                    );
                }
            }
        }
    }

    fn enqueue_forward_tp1(
        &self,
        t: i32,
        use_tree_mask: bool,
        capture_dflash: bool,
        compute_all_logits: bool,
        batched: bool,
        kv_only_final_layer: bool,
    ) {
        self.enqueue_forward_tp1_ex(t, use_tree_mask, capture_dflash, compute_all_logits, batched, kv_only_final_layer, None);
    }

    fn enqueue_forward_tp1_ex(
        &self,
        t: i32,
        use_tree_mask: bool,
        capture_dflash: bool,
        compute_all_logits: bool,
        batched: bool,
        kv_only_final_layer: bool,
        head_indices: Option<&[usize]>,
    ) {
        let h = self.cfg.hidden_size as i32;
        let inter = self.inter_local as i32;
        let v = self.vocab_local as i32;
        let dflash_layers = [1usize, 13, 25, 37, 49];
        let last_l = self.layers.len() - 1;

        unsafe {
            spark_launch_nvfp4_embed(
                self.embed.w.ptr as *const u8,
                self.embed.s.ptr as *const c_void,
                self.embed.scale2,
                self.d_tok_ids.ptr as *const u32,
                self.d_h.ptr,
                t, h, 1, 1e-5, self.stream,
            );

            for (l_idx, layer) in self.layers.iter().enumerate() {
                spark_launch_rms_norm(self.d_h.ptr, layer.input_ln.ptr, self.d_norm.ptr, t, h, 1e-5, 2, self.stream);
                layer.qkvg_proj.matmul4(self.d_norm.ptr, self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, self.d_gate.ptr, t, self.stream);
                self.enqueue_layer_attn(l_idx, t, use_tree_mask, batched);
                if kv_only_final_layer && l_idx == last_l {
                    break;
                }
                layer.o_proj.matmul(self.d_attn_out.ptr, self.d_o_out.ptr, t, self.stream);
                spark_launch_fused_tp_post_norm_residual(
                    self.d_h.ptr, self.d_o_out.ptr, std::ptr::null(), std::ptr::null(), std::ptr::null(),
                    layer.post_attn_ln.ptr, t, h, 1e-8, self.stream,
                );

                spark_launch_rms_norm(self.d_h.ptr, layer.pre_ffn_ln.ptr, self.d_norm.ptr, t, h, 1e-5, 2, self.stream);
                layer.mlp_gu.matmul2(self.d_norm.ptr, self.d_mlp_g.ptr, self.d_mlp_u.ptr, t, self.stream);
                spark_launch_swiglu(self.d_mlp_g.ptr, self.d_mlp_u.ptr, self.d_mlp_act.ptr, t * inter, self.stream);
                layer.mlp_down.matmul(self.d_mlp_act.ptr, self.d_o_out.ptr, t, self.stream);
                spark_launch_fused_tp_post_norm_residual(
                    self.d_h.ptr, self.d_o_out.ptr, std::ptr::null(), std::ptr::null(), std::ptr::null(),
                    layer.post_ffn_ln.ptr, t, h, 1e-8, self.stream,
                );

                if capture_dflash {
                    if let Some(slot_idx) = dflash_layers.iter().position(|&x| x == l_idx) {
                        let bytes = (t as usize) * (h as usize) * 2;
                        let dst = (self.d_dflash_feats.ptr as *mut u8).add(slot_idx * bytes);
                        spark_cuda_memcpy_d2d_async(dst as *mut c_void, self.d_h.ptr, bytes, self.stream);
                    }
                }
            }

            if kv_only_final_layer {
                return;
            }

            if let Some(idxs) = head_indices {
                let k = idxs.len() as i32;
                let row_b = (h as usize) * 2;
                for (i, &ti) in idxs.iter().enumerate() {
                    let src = (self.d_h.ptr as *const u8).add(ti * row_b) as *const c_void;
                    let dst = (self.d_o_out.ptr as *mut u8).add(i * row_b) as *mut c_void;
                    spark_cuda_memcpy_d2d_async(dst, src, row_b, self.stream);
                }
                spark_launch_rms_norm(self.d_o_out.ptr, self.final_norm.ptr, self.d_norm.ptr, k, h, 1e-5, 1, self.stream);
                self.lm_head.matmul(self.d_norm.ptr, self.d_logits_bf16.ptr, k, self.stream);
                spark_launch_softcap_logits(
                    self.d_logits_bf16.ptr, self.d_logits_f32.ptr as *mut f32,
                    k * v, self.cfg.output_multiplier, self.cfg.final_logit_softcap, self.stream,
                );
                spark_launch_argmax_f32(self.d_logits_f32.ptr as *const f32, self.d_argmax.ptr as *mut u32, k, v, self.stream);
            } else if compute_all_logits || t == 1 {
                spark_launch_rms_norm(self.d_h.ptr, self.final_norm.ptr, self.d_norm.ptr, t, h, 1e-5, 1, self.stream);
                self.lm_head.matmul(self.d_norm.ptr, self.d_logits_bf16.ptr, t, self.stream);
                spark_launch_softcap_logits(
                    self.d_logits_bf16.ptr, self.d_logits_f32.ptr as *mut f32,
                    t * v, self.cfg.output_multiplier, self.cfg.final_logit_softcap, self.stream,
                );
                spark_launch_argmax_f32(self.d_logits_f32.ptr as *const f32, self.d_argmax.ptr as *mut u32, t, v, self.stream);
            } else {
                let last_off = ((t - 1) as usize) * (h as usize) * 2;
                let h_last = (self.d_h.ptr as *const u8).add(last_off) as *const c_void;
                spark_launch_rms_norm(h_last, self.final_norm.ptr, self.d_norm.ptr, 1, h, 1e-5, 1, self.stream);
                self.lm_head.matmul(self.d_norm.ptr, self.d_logits_bf16.ptr, 1, self.stream);
                spark_launch_softcap_logits(
                    self.d_logits_bf16.ptr, self.d_logits_f32.ptr as *mut f32,
                    v, self.cfg.output_multiplier, self.cfg.final_logit_softcap, self.stream,
                );
                spark_launch_argmax_f32(self.d_logits_f32.ptr as *const f32, self.d_argmax.ptr as *mut u32, 1, v, self.stream);
            }
        }
    }

    // ---- TP2 / TP3 / TP4 unified split-half enqueue helpers (DRY via crate::tp!) ----
    fn is_hub_group(&self) -> bool {
        if let Some(ref g) = self.rdma_group {
            g.topo == Topology::DirectRing && g.world_size == 3
        } else {
            false
        }
    }

    fn group_peer_slots(&self, slot: usize, bytes: usize) -> (Vec<*mut c_void>, Vec<*const c_void>) {
        let g = self.rdma_group.as_ref().unwrap();
        if g.world_size == 4 {
            // Shared Switch 1-Hop Direct / Ring 2-Hop UMA layout (slots 0/1 for attn, 2/3 for mlp)!
            let tp_slot = if slot == 0 { 0 } else { 2 };
            if crate::tp::use_switch_1hop_uma(g) {
                let (t1, t2, t3) = g.uma_1hop_tx_slots(tp_slot, bytes);
                let (r1, r2, r3) = g.uma_1hop_rx_slots(tp_slot);
                return (vec![t1, t2, t3], vec![r1, r2, r3]);
            } else {
                let (tx_l, tx_r) = g.uma_2hop_tx_slots(tp_slot, bytes);
                let (rx_l, rx_r, rx_opp) = g.uma_2hop_rx_slots(tp_slot);
                return (vec![tx_l, tx_r], vec![rx_l, rx_r, rx_opp]);
            }
        }
        let mut txs = Vec::new();
        let mut rxs = Vec::new();
        for r in 0..g.world_size {
            if r == g.rank {
                continue;
            }
            if let Some(ref p) = g.peers[r] {
                txs.push(p.tx_slot(slot, bytes));
                rxs.push(p.rx_slot(slot) as *const c_void);
            }
        }
        (txs, rxs)
    }

    fn enqueue_tp_attn_half(&self, l_idx: usize, t: i32, use_tree_mask: bool, capture_dflash: bool, batched: bool) {
        let h = self.cfg.hidden_size as i32;
        let dflash_layers = [1usize, 13, 25, 37, 49];
        let layer = &self.layers[l_idx];

        unsafe {
            if l_idx == 0 {
                spark_launch_nvfp4_embed(
                    self.embed.w.ptr as *const u8,
                    self.embed.s.ptr as *const c_void,
                    self.embed.scale2,
                    self.d_tok_ids.ptr as *const u32,
                    self.d_h.ptr,
                    t, h, 1, 1e-5, self.stream,
                );
            } else {
                let prev = &self.layers[l_idx - 1];
                if self.tp_size == 2 {
                    let peer = self.rdma.as_ref().unwrap();
                    spark_launch_fused_tp_post_norm_residual(
                        self.d_h.ptr, peer.tx_slot(1, t as usize * h as usize * 2), peer.rx_slot(1), std::ptr::null(), std::ptr::null(),
                        prev.post_ffn_ln.ptr, t, h, 1e-8, self.stream,
                    );
                } else if self.is_hub_group() {
                    let p_src: *const c_void = if self.tp_rank == 0 {
                        self.d_o_out.ptr
                    } else {
                        self.rdma_group.as_ref().unwrap().peers[0].as_ref().unwrap().rx_slot(1)
                    };
                    spark_launch_fused_tp_post_norm_residual(
                        self.d_h.ptr, p_src, std::ptr::null(), std::ptr::null(), std::ptr::null(),
                        prev.post_ffn_ln.ptr, t, h, 1e-8, self.stream,
                    );
                } else if self.tp_size == 4 && t >= 33 {
                    spark_launch_fused_tp_post_norm_residual(
                        self.d_h.ptr, self.d_o_out.ptr, std::ptr::null(), std::ptr::null(), std::ptr::null(),
                        prev.post_ffn_ln.ptr, t, h, 1e-8, self.stream,
                    );
                } else {
                    let (_, rxs) = self.group_peer_slots(1, t as usize * h as usize * 2);
                    let rx1 = *rxs.get(0).unwrap_or(&std::ptr::null());
                    let rx2 = *rxs.get(1).unwrap_or(&std::ptr::null());
                    let rx3 = *rxs.get(2).unwrap_or(&std::ptr::null());
                    spark_launch_fused_tp_post_norm_residual(
                        self.d_h.ptr, self.d_o_out.ptr, rx1, rx2, rx3,
                        prev.post_ffn_ln.ptr, t, h, 1e-8, self.stream,
                    );
                }
                if capture_dflash {
                    if let Some(slot_idx) = dflash_layers.iter().position(|&x| x == (l_idx - 1)) {
                        let bytes = (t as usize) * (h as usize) * 2;
                        let dst = (self.d_dflash_feats.ptr as *mut u8).add(slot_idx * bytes);
                        spark_cuda_memcpy_d2d_async(dst as *mut c_void, self.d_h.ptr, bytes, self.stream);
                    }
                }
            }

            spark_launch_rms_norm(self.d_h.ptr, layer.input_ln.ptr, self.d_norm.ptr, t, h, 1e-5, 2, self.stream);
            layer.qkvg_proj.matmul4(self.d_norm.ptr, self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, self.d_gate.ptr, t, self.stream);
            self.enqueue_layer_attn(l_idx, t, use_tree_mask, batched);

            if self.tp_size == 2 {
                let tx0 = self.rdma.as_ref().unwrap().tx_slot(0, t as usize * h as usize * 2);
                layer.o_proj.matmul(self.d_attn_out.ptr, tx0, t, self.stream);
            } else if self.is_hub_group() {
                if self.tp_rank == 0 {
                    layer.o_proj.matmul(self.d_attn_out.ptr, self.d_o_out.ptr, t, self.stream);
                } else {
                    let tx0 = self.rdma_group.as_ref().unwrap().peers[0].as_ref().unwrap().tx_slot(0, t as usize * h as usize * 2);
                    layer.o_proj.matmul(self.d_attn_out.ptr, tx0, t, self.stream);
                }
            } else if self.tp_size == 4 && t >= 33 {
                layer.o_proj.matmul(self.d_attn_out.ptr, self.d_o_out.ptr, t, self.stream);
            } else {
                layer.o_proj.matmul(self.d_attn_out.ptr, self.d_o_out.ptr, t, self.stream);
                let (txs, _) = self.group_peer_slots(0, t as usize * h as usize * 2);
                let d0 = *txs.get(0).unwrap_or(&std::ptr::null_mut());
                let d1 = *txs.get(1).unwrap_or(&std::ptr::null_mut());
                let d2 = *txs.get(2).unwrap_or(&std::ptr::null_mut());
                spark_launch_broadcast3_bf16(self.d_o_out.ptr, d0, d1, d2, t * h, self.stream);
            }
        }
    }

    fn enqueue_tp_mlp_half(&self, l_idx: usize, t: i32) {
        let h = self.cfg.hidden_size as i32;
        let inter = self.inter_local as i32;
        let layer = &self.layers[l_idx];

        unsafe {
            if self.tp_size == 2 {
                let peer = self.rdma.as_ref().unwrap();
                spark_launch_fused_tp_post_norm_residual(
                    self.d_h.ptr, peer.tx_slot(0, t as usize * h as usize * 2), peer.rx_slot(0), std::ptr::null(), std::ptr::null(),
                    layer.post_attn_ln.ptr, t, h, 1e-8, self.stream,
                );
            } else if self.is_hub_group() {
                let p_src: *const c_void = if self.tp_rank == 0 {
                    self.d_o_out.ptr
                } else {
                    self.rdma_group.as_ref().unwrap().peers[0].as_ref().unwrap().rx_slot(0)
                };
                spark_launch_fused_tp_post_norm_residual(
                    self.d_h.ptr, p_src, std::ptr::null(), std::ptr::null(), std::ptr::null(),
                    layer.post_attn_ln.ptr, t, h, 1e-8, self.stream,
                );
            } else if self.tp_size == 4 && t >= 33 {
                spark_launch_fused_tp_post_norm_residual(
                    self.d_h.ptr, self.d_o_out.ptr, std::ptr::null(), std::ptr::null(), std::ptr::null(),
                    layer.post_attn_ln.ptr, t, h, 1e-8, self.stream,
                );
            } else {
                let (_, rxs) = self.group_peer_slots(0, t as usize * h as usize * 2);
                let rx1 = *rxs.get(0).unwrap_or(&std::ptr::null());
                let rx2 = *rxs.get(1).unwrap_or(&std::ptr::null());
                let rx3 = *rxs.get(2).unwrap_or(&std::ptr::null());
                spark_launch_fused_tp_post_norm_residual(
                    self.d_h.ptr, self.d_o_out.ptr, rx1, rx2, rx3,
                    layer.post_attn_ln.ptr, t, h, 1e-8, self.stream,
                );
            }

            spark_launch_rms_norm(self.d_h.ptr, layer.pre_ffn_ln.ptr, self.d_norm.ptr, t, h, 1e-5, 2, self.stream);
            layer.mlp_gu.matmul2(self.d_norm.ptr, self.d_mlp_g.ptr, self.d_mlp_u.ptr, t, self.stream);
            spark_launch_swiglu(self.d_mlp_g.ptr, self.d_mlp_u.ptr, self.d_mlp_act.ptr, t * inter, self.stream);

            if self.tp_size == 2 {
                let tx1 = self.rdma.as_ref().unwrap().tx_slot(1, t as usize * h as usize * 2);
                layer.mlp_down.matmul(self.d_mlp_act.ptr, tx1, t, self.stream);
            } else if self.is_hub_group() {
                if self.tp_rank == 0 {
                    layer.mlp_down.matmul(self.d_mlp_act.ptr, self.d_o_out.ptr, t, self.stream);
                } else {
                    let tx1 = self.rdma_group.as_ref().unwrap().peers[0].as_ref().unwrap().tx_slot(1, t as usize * h as usize * 2);
                    layer.mlp_down.matmul(self.d_mlp_act.ptr, tx1, t, self.stream);
                }
            } else if self.tp_size == 4 && t >= 33 {
                layer.mlp_down.matmul(self.d_mlp_act.ptr, self.d_o_out.ptr, t, self.stream);
            } else {
                layer.mlp_down.matmul(self.d_mlp_act.ptr, self.d_o_out.ptr, t, self.stream);
                let (txs, _) = self.group_peer_slots(1, t as usize * h as usize * 2);
                let d0 = *txs.get(0).unwrap_or(&std::ptr::null_mut());
                let d1 = *txs.get(1).unwrap_or(&std::ptr::null_mut());
                let d2 = *txs.get(2).unwrap_or(&std::ptr::null_mut());
                spark_launch_broadcast3_bf16(self.d_o_out.ptr, d0, d1, d2, t * h, self.stream);
            }
        }
    }

    fn enqueue_tp_head(&self, t: i32, compute_all_logits: bool) {
        self.enqueue_tp_head_ex(t, compute_all_logits, None);
    }

    fn enqueue_tp_head_ex(&self, t: i32, compute_all_logits: bool, head_indices: Option<&[usize]>) {
        let h = self.cfg.hidden_size as i32;
        let v = self.vocab_local as i32;
        let v_off = self.vocab_offset as i32;
        let last_layer = &self.layers[self.layers.len() - 1];

        unsafe {
            if self.tp_size == 2 {
                let peer = self.rdma.as_ref().unwrap();
                spark_launch_fused_tp_post_norm_residual(
                    self.d_h.ptr, peer.tx_slot(1, t as usize * h as usize * 2), peer.rx_slot(1), std::ptr::null(), std::ptr::null(),
                    last_layer.post_ffn_ln.ptr, t, h, 1e-8, self.stream,
                );
            } else if self.is_hub_group() {
                let p_src: *const c_void = if self.tp_rank == 0 {
                    self.d_o_out.ptr
                } else {
                    self.rdma_group.as_ref().unwrap().peers[0].as_ref().unwrap().rx_slot(1)
                };
                spark_launch_fused_tp_post_norm_residual(
                    self.d_h.ptr, p_src, std::ptr::null(), std::ptr::null(), std::ptr::null(),
                    last_layer.post_ffn_ln.ptr, t, h, 1e-8, self.stream,
                );
            } else if self.tp_size == 4 && t >= 33 {
                spark_launch_fused_tp_post_norm_residual(
                    self.d_h.ptr, self.d_o_out.ptr, std::ptr::null(), std::ptr::null(), std::ptr::null(),
                    last_layer.post_ffn_ln.ptr, t, h, 1e-8, self.stream,
                );
            } else {
                let (_, rxs) = self.group_peer_slots(1, t as usize * h as usize * 2);
                let rx1 = *rxs.get(0).unwrap_or(&std::ptr::null());
                let rx2 = *rxs.get(1).unwrap_or(&std::ptr::null());
                let rx3 = *rxs.get(2).unwrap_or(&std::ptr::null());
                spark_launch_fused_tp_post_norm_residual(
                    self.d_h.ptr, self.d_o_out.ptr, rx1, rx2, rx3,
                    last_layer.post_ffn_ln.ptr, t, h, 1e-8, self.stream,
                );
            }

            if let Some(idxs) = head_indices {
                let k = idxs.len() as i32;
                let row_b = (h as usize) * 2;
                for (i, &ti) in idxs.iter().enumerate() {
                    let src = (self.d_h.ptr as *const u8).add(ti * row_b) as *const c_void;
                    let dst = (self.d_o_out.ptr as *mut u8).add(i * row_b) as *mut c_void;
                    spark_cuda_memcpy_d2d_async(dst, src, row_b, self.stream);
                }
                spark_launch_rms_norm(self.d_o_out.ptr, self.final_norm.ptr, self.d_norm.ptr, k, h, 1e-5, 1, self.stream);
                self.lm_head.matmul(self.d_norm.ptr, self.d_logits_bf16.ptr, k, self.stream);
                spark_launch_softcap_logits(
                    self.d_logits_bf16.ptr, self.d_logits_f32.ptr as *mut f32,
                    k * v, self.cfg.output_multiplier, self.cfg.final_logit_softcap, self.stream,
                );
                spark_launch_argmax_val_f32(
                    self.d_logits_f32.ptr as *const f32,
                    self.d_argmax.ptr as *mut u32,
                    self.d_argmax_val.ptr as *mut f32,
                    k, v, v_off, self.stream,
                );
            } else if compute_all_logits || t == 1 {
                spark_launch_rms_norm(self.d_h.ptr, self.final_norm.ptr, self.d_norm.ptr, t, h, 1e-5, 1, self.stream);
                self.lm_head.matmul(self.d_norm.ptr, self.d_logits_bf16.ptr, t, self.stream);
                spark_launch_softcap_logits(
                    self.d_logits_bf16.ptr, self.d_logits_f32.ptr as *mut f32,
                    t * v, self.cfg.output_multiplier, self.cfg.final_logit_softcap, self.stream,
                );
                spark_launch_argmax_val_f32(
                    self.d_logits_f32.ptr as *const f32,
                    self.d_argmax.ptr as *mut u32,
                    self.d_argmax_val.ptr as *mut f32,
                    t, v, v_off, self.stream,
                );
            } else {
                let last_off = ((t - 1) as usize) * (h as usize) * 2;
                let h_last = (self.d_h.ptr as *const u8).add(last_off) as *const c_void;
                spark_launch_rms_norm(h_last, self.final_norm.ptr, self.d_norm.ptr, 1, h, 1e-5, 1, self.stream);
                self.lm_head.matmul(self.d_norm.ptr, self.d_logits_bf16.ptr, 1, self.stream);
                spark_launch_softcap_logits(
                    self.d_logits_bf16.ptr, self.d_logits_f32.ptr as *mut f32,
                    v, self.cfg.output_multiplier, self.cfg.final_logit_softcap, self.stream,
                );
                spark_launch_argmax_val_f32(
                    self.d_logits_f32.ptr as *const f32,
                    self.d_argmax.ptr as *mut u32,
                    self.d_argmax_val.ptr as *mut f32,
                    1, v, v_off, self.stream,
                );
            }
        }
    }

    /// Execute one inter-layer RDMA activation exchange (slot 0 = attn, slot 1 = mlp) for TP2, TP3, or TP4!
    #[inline]
    fn tp_exchange_slot(&mut self, slot: usize, t: i32) {
        let n_elem = t * (self.cfg.hidden_size as i32);
        let act_bytes = (n_elem as usize) * 2;
        if self.tp_size == 2 {
            self.rdma.as_mut().unwrap().exchange_slot(slot, act_bytes);
            return;
        }
        let is_hub = self.is_hub_group();
        let rank = self.tp_rank;
        let stream = self.stream;
        let d_o_out = self.d_o_out.ptr;
        let grp = self.rdma_group.as_mut().unwrap();
        if grp.world_size == 4 {
            // Shared Switch 1-Hop Direct / Ring 2-Hop UMA exchange (same path as DS1214!)
            let tp_slot = if slot == 0 { 0 } else { 2 };
            let _ = crate::tp::uma_exchange_4(grp, tp_slot, act_bytes);
            return;
        }
        let s = grp.seq;
        grp.seq += 1;

        if is_hub {
            if rank == 0 {
                // Wait for both spokes (ranks 1 and 2), reduce + fan out on GPU UMA in 1 kernel, write back!
                for r in 1..grp.world_size {
                    grp.peers[r].as_ref().unwrap().wait_slot(slot, act_bytes, s);
                }
                let p1 = grp.peers[1].as_ref().unwrap();
                let p2 = grp.peers[2].as_ref().unwrap();
                unsafe {
                    spark_launch_add3_bf16_broadcast(
                        d_o_out,
                        p1.rx_slot(slot),
                        p2.rx_slot(slot),
                        p1.tx_slot(slot, act_bytes),
                        p2.tx_slot(slot, act_bytes),
                        n_elem,
                        stream,
                    );
                    assert_eq!(spark_cuda_stream_sync(stream), 0);
                }
                for r in 1..grp.world_size {
                    grp.peers[r].as_ref().unwrap().write_slot(slot, act_bytes, s);
                }
            } else {
                // Spoke sends partial to hub (rank 0) and waits for full reduced sum back!
                let p0 = grp.peers[0].as_ref().unwrap();
                p0.write_slot(slot, act_bytes, s);
                p0.wait_slot(slot, act_bytes, s);
            }
        } else {
            // Full-mesh Switch 1-Hop Direct (TP3 CRS812): simultaneous fan-out + simultaneous wait!
            for r in 0..grp.world_size {
                if r != rank {
                    grp.peers[r].as_ref().unwrap().write_slot(slot, act_bytes, s);
                }
            }
            for r in 0..grp.world_size {
                if r != rank {
                    grp.peers[r].as_ref().unwrap().wait_slot(slot, act_bytes, s);
                }
            }
        }
    }

    fn run_tp_eager(
        &mut self,
        t: i32,
        use_tree_mask: bool,
        capture_dflash: bool,
        compute_all_logits: bool,
        batched: bool,
    ) {
        self.run_tp_eager_ex(t, use_tree_mask, capture_dflash, compute_all_logits, batched, false, None);
    }

    fn run_tp_eager_ex(
        &mut self,
        t: i32,
        use_tree_mask: bool,
        capture_dflash: bool,
        compute_all_logits: bool,
        batched: bool,
        kv_only_final_layer: bool,
        head_indices: Option<&[usize]>,
    ) {
        static MUSE_PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *MUSE_PROF.get_or_init(|| {
            std::env::var("FUEGO_MUSE_PROF").map(|v| v == "1").unwrap_or(false)
        }) && self.tp_rank == 0 && t >= 128;
        let mut us = [0.0f64; 5]; // 0:attn_half 1:rdma_a 2:mlp_half 3:rdma_m 4:head
        let mut t_mark = if prof {
            unsafe { assert_eq!(spark_cuda_stream_sync(self.stream), 0); }
            Some(Instant::now())
        } else {
            None
        };
        macro_rules! mp_lap {
            ($b:expr) => {
                if let Some(ref mut tm) = t_mark {
                    unsafe { assert_eq!(spark_cuda_stream_sync(self.stream), 0); }
                    let now = Instant::now();
                    us[$b] += now.duration_since(*tm).as_secs_f64() * 1e6;
                    *tm = now;
                }
            };
        }
        let use_ring4_ar = self.tp_size == 4 && !self.is_hub_group() && t >= 33;
        let total_elems = (t as usize) * self.cfg.hidden_size;
        let last_l = self.layers.len() - 1;
        for l in 0..self.layers.len() {
            if kv_only_final_layer && l == last_l {
                // Only populate final layer's KV cache (skip o_proj, RDMA, MLP, RDMA, and 202k lm_head!)
                let h = self.cfg.hidden_size as i32;
                let prev = &self.layers[l - 1];
                let layer = &self.layers[l];
                unsafe {
                    if self.tp_size == 2 {
                        let peer = self.rdma.as_ref().unwrap();
                        spark_launch_fused_tp_post_norm_residual(
                            self.d_h.ptr, peer.tx_slot(1, t as usize * h as usize * 2), peer.rx_slot(1), std::ptr::null(), std::ptr::null(),
                            prev.post_ffn_ln.ptr, t, h, 1e-8, self.stream,
                        );
                    } else if self.is_hub_group() {
                        let p_src: *const c_void = if self.tp_rank == 0 {
                            self.d_o_out.ptr
                        } else {
                            self.rdma_group.as_ref().unwrap().peers[0].as_ref().unwrap().rx_slot(1)
                        };
                        spark_launch_fused_tp_post_norm_residual(
                            self.d_h.ptr, p_src, std::ptr::null(), std::ptr::null(), std::ptr::null(),
                            prev.post_ffn_ln.ptr, t, h, 1e-8, self.stream,
                        );
                    } else if self.tp_size == 4 && t >= 33 {
                        spark_launch_fused_tp_post_norm_residual(
                            self.d_h.ptr, self.d_o_out.ptr, std::ptr::null(), std::ptr::null(), std::ptr::null(),
                            prev.post_ffn_ln.ptr, t, h, 1e-8, self.stream,
                        );
                    } else {
                        let (_, rxs) = self.group_peer_slots(1, t as usize * h as usize * 2);
                        let rx1 = *rxs.get(0).unwrap_or(&std::ptr::null());
                        let rx2 = *rxs.get(1).unwrap_or(&std::ptr::null());
                        let rx3 = *rxs.get(2).unwrap_or(&std::ptr::null());
                        spark_launch_fused_tp_post_norm_residual(
                            self.d_h.ptr, self.d_o_out.ptr, rx1, rx2, rx3,
                            prev.post_ffn_ln.ptr, t, h, 1e-8, self.stream,
                        );
                    }
                    spark_launch_rms_norm(self.d_h.ptr, layer.input_ln.ptr, self.d_norm.ptr, t, h, 1e-5, 2, self.stream);
                    layer.qkvg_proj.matmul4(self.d_norm.ptr, self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, self.d_gate.ptr, t, self.stream);
                    self.enqueue_layer_attn(l, t, use_tree_mask, batched);
                }
                mp_lap!(0);
                break;
            }
            self.enqueue_tp_attn_half(l, t, use_tree_mask, capture_dflash, batched);
            mp_lap!(0);
            if use_ring4_ar {
                let grp = self.rdma_group.as_mut().unwrap();
                crate::tp::uma_allreduce_4_ring_bw_inplace(grp, self.d_o_out.ptr, total_elems, self.stream);
            } else {
                unsafe { assert_eq!(spark_cuda_stream_sync(self.stream), 0); }
                self.tp_exchange_slot(0, t);
            }
            mp_lap!(1);

            self.enqueue_tp_mlp_half(l, t);
            mp_lap!(2);
            if use_ring4_ar {
                let grp = self.rdma_group.as_mut().unwrap();
                crate::tp::uma_allreduce_4_ring_bw_inplace(grp, self.d_o_out.ptr, total_elems, self.stream);
            } else {
                unsafe { assert_eq!(spark_cuda_stream_sync(self.stream), 0); }
                self.tp_exchange_slot(1, t);
            }
            mp_lap!(3);
        }
        if !kv_only_final_layer {
            self.enqueue_tp_head_ex(t, compute_all_logits, head_indices);
            mp_lap!(4);
        }
        if prof {
            let tot = (us[0] + us[1] + us[2] + us[3] + us[4]) * 1e-3;
            eprintln!(
                "[MUSE-PROF T={:4} kv_only={}] tot={:6.1}ms | attn_half={:5.1} rdma_a={:5.1} mlp_half={:5.1} rdma_m={:5.1} head={:4.1}",
                t, kv_only_final_layer as u8, tot, us[0]*1e-3, us[1]*1e-3, us[2]*1e-3, us[3]*1e-3, us[4]*1e-3
            );
        }
    }

    fn run_tp_graphs_ptr<F: FnMut(*const c_void, CudaStream)>(
        &mut self,
        graphs_ptr: *const TpSplitGraphs,
        t: i32,
        mut on_layer49_ready: Option<F>,
    ) {
        let graphs = unsafe { &*graphs_ptr };
        for l in 0..graphs.attn_graphs.len() {
            unsafe {
                assert_eq!(spark_cuda_graph_launch(graphs.attn_graphs[l], self.stream), 0);
                assert_eq!(spark_cuda_stream_sync(self.stream), 0);
            }
            if l == 50 {
                if let Some(ref mut hook) = on_layer49_ready {
                    hook(self.d_dflash_feats.ptr, self.stream);
                }
            }
            self.tp_exchange_slot(0, t);

            unsafe {
                assert_eq!(spark_cuda_graph_launch(graphs.mlp_graphs[l], self.stream), 0);
                assert_eq!(spark_cuda_stream_sync(self.stream), 0);
            }
            self.tp_exchange_slot(1, t);
        }
        unsafe {
            assert_eq!(spark_cuda_graph_launch(graphs.head_graph, self.stream), 0);
        }
    }

    fn reduce_tp_argmax(&mut self, count: usize) -> Vec<u32> {
        let mut my_ids = vec![0u32; count];
        let mut my_vals = vec![0.0f32; count];
        unsafe {
            spark_cuda_memcpy_d2h_async(my_ids.as_mut_ptr() as *mut c_void, self.d_argmax.ptr, count * 4, self.stream);
            spark_cuda_memcpy_d2h_async(my_vals.as_mut_ptr() as *mut c_void, self.d_argmax_val.ptr, count * 4, self.stream);
            assert_eq!(spark_cuda_stream_sync(self.stream), 0);
        }
        let payload = count * 8;
        if self.tp_size == 2 {
            let peer = self.rdma.as_mut().unwrap();
            unsafe {
                let tx = peer.tx_slot(2, payload) as *mut u8;
                std::ptr::copy_nonoverlapping(my_ids.as_ptr() as *const u8, tx, count * 4);
                std::ptr::copy_nonoverlapping(my_vals.as_ptr() as *const u8, tx.add(count * 4), count * 4);
            }
            peer.exchange_slot(2, payload);
            let mut peer_ids = vec![0u32; count];
            let mut peer_vals = vec![0.0f32; count];
            unsafe {
                let rx = peer.rx_slot(2) as *const u8;
                std::ptr::copy_nonoverlapping(rx, peer_ids.as_mut_ptr() as *mut u8, count * 4);
                std::ptr::copy_nonoverlapping(rx.add(count * 4), peer_vals.as_mut_ptr() as *mut u8, count * 4);
            }
            return (0..count)
                .map(|i| if peer_vals[i] > my_vals[i] { peer_ids[i] } else { my_ids[i] })
                .collect();
        }

        let is_hub = self.is_hub_group();
        let rank = self.tp_rank;
        let grp = self.rdma_group.as_mut().unwrap();
        let s = grp.seq;
        grp.seq += 1;

        if is_hub {
            if rank == 0 {
                let mut best_ids = my_ids;
                let mut best_vals = my_vals;
                for r in 1..grp.world_size {
                    let p = grp.peers[r].as_ref().unwrap();
                    p.wait_slot(2, payload, s);
                    let mut pids = vec![0u32; count];
                    let mut pvals = vec![0.0f32; count];
                    unsafe {
                        let rx = p.rx_slot(2) as *const u8;
                        std::ptr::copy_nonoverlapping(rx, pids.as_mut_ptr() as *mut u8, count * 4);
                        std::ptr::copy_nonoverlapping(rx.add(count * 4), pvals.as_mut_ptr() as *mut u8, count * 4);
                    }
                    for i in 0..count {
                        if pvals[i] > best_vals[i] {
                            best_vals[i] = pvals[i];
                            best_ids[i] = pids[i];
                        }
                    }
                }
                for r in 1..grp.world_size {
                    let p = grp.peers[r].as_ref().unwrap();
                    unsafe {
                        let tx = p.tx_slot(2, payload) as *mut u8;
                        std::ptr::copy_nonoverlapping(best_ids.as_ptr() as *const u8, tx, count * 4);
                        std::ptr::copy_nonoverlapping(best_vals.as_ptr() as *const u8, tx.add(count * 4), count * 4);
                    }
                    p.write_slot(2, payload, s);
                }
                best_ids
            } else {
                let p0 = grp.peers[0].as_ref().unwrap();
                unsafe {
                    let tx = p0.tx_slot(2, payload) as *mut u8;
                    std::ptr::copy_nonoverlapping(my_ids.as_ptr() as *const u8, tx, count * 4);
                    std::ptr::copy_nonoverlapping(my_vals.as_ptr() as *const u8, tx.add(count * 4), count * 4);
                }
                p0.write_slot(2, payload, s);
                p0.wait_slot(2, payload, s);
                let mut best_ids = vec![0u32; count];
                unsafe {
                    std::ptr::copy_nonoverlapping(p0.rx_slot(2) as *const u8, best_ids.as_mut_ptr() as *mut u8, count * 4);
                }
                best_ids
            }
        } else {
            // Switch 1-Hop Direct argmax gather across all ranks
            for r in 0..grp.world_size {
                if r == rank { continue; }
                let p = grp.peers[r].as_ref().unwrap();
                unsafe {
                    let tx = p.tx_slot(2, payload) as *mut u8;
                    std::ptr::copy_nonoverlapping(my_ids.as_ptr() as *const u8, tx, count * 4);
                    std::ptr::copy_nonoverlapping(my_vals.as_ptr() as *const u8, tx.add(count * 4), count * 4);
                }
                p.write_slot(2, payload, s);
            }
            let mut best_ids = my_ids;
            let mut best_vals = my_vals;
            for r in 0..grp.world_size {
                if r == rank { continue; }
                let p = grp.peers[r].as_ref().unwrap();
                p.wait_slot(2, payload, s);
                let mut pids = vec![0u32; count];
                let mut pvals = vec![0.0f32; count];
                unsafe {
                    let rx = p.rx_slot(2) as *const u8;
                    std::ptr::copy_nonoverlapping(rx, pids.as_mut_ptr() as *mut u8, count * 4);
                    std::ptr::copy_nonoverlapping(rx.add(count * 4), pvals.as_mut_ptr() as *mut u8, count * 4);
                }
                for i in 0..count {
                    if pvals[i] > best_vals[i] {
                        best_vals[i] = pvals[i];
                        best_ids[i] = pids[i];
                    }
                }
            }
            best_ids
        }
    }

    fn capture_tp_split(&mut self, t: i32, capture_dflash: bool, batched: bool) -> TpSplitGraphs {
        let toks = vec![1u32; t as usize];
        let pos: Vec<i32> = (0..t).map(|i| 1 + i).collect();
        let seqs = vec![0i32; t as usize];
        let pfxs = vec![1i32; t as usize];
        let locs = vec![0i32; t as usize];
        let pfx = 1i32;
        unsafe {
            spark_cuda_memcpy_h2d_async(self.d_tok_ids.ptr, toks.as_ptr() as *const c_void, (t as usize) * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_pos_ids.ptr, pos.as_ptr() as *const c_void, (t as usize) * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_slot_ids.ptr, pos.as_ptr() as *const c_void, (t as usize) * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_prefix_len.ptr, &pfx as *const i32 as *const c_void, 4, self.stream);
            if batched {
                spark_cuda_memcpy_h2d_async(self.d_seq_ids.ptr, seqs.as_ptr() as *const c_void, (t as usize) * 4, self.stream);
                spark_cuda_memcpy_h2d_async(self.d_seq_prefix_lens.ptr, pfxs.as_ptr() as *const c_void, (t as usize) * 4, self.stream);
                spark_cuda_memcpy_h2d_async(self.d_seq_local_idx.ptr, locs.as_ptr() as *const c_void, (t as usize) * 4, self.stream);
            }
        }
        self.run_tp_eager(t, false, capture_dflash, true, batched);
        unsafe { assert_eq!(spark_cuda_stream_sync(self.stream), 0); }

        let mut attn_graphs = Vec::with_capacity(self.layers.len());
        let mut mlp_graphs = Vec::with_capacity(self.layers.len());
        unsafe {
            for l in 0..self.layers.len() {
                assert_eq!(spark_cuda_graph_begin(self.stream), 0);
                self.enqueue_tp_attn_half(l, t, false, capture_dflash, batched);
                let mut g: CudaGraphExec = std::ptr::null_mut();
                assert_eq!(spark_cuda_graph_end_instantiate(self.stream, &mut g), 0);
                attn_graphs.push(g);

                assert_eq!(spark_cuda_graph_begin(self.stream), 0);
                self.enqueue_tp_mlp_half(l, t);
                let mut g2: CudaGraphExec = std::ptr::null_mut();
                assert_eq!(spark_cuda_graph_end_instantiate(self.stream, &mut g2), 0);
                mlp_graphs.push(g2);
            }
            assert_eq!(spark_cuda_graph_begin(self.stream), 0);
            self.enqueue_tp_head(t, true);
            let mut gh: CudaGraphExec = std::ptr::null_mut();
            assert_eq!(spark_cuda_graph_end_instantiate(self.stream, &mut gh), 0);
            TpSplitGraphs { attn_graphs, mlp_graphs, head_graph: gh }
        }
    }

    pub fn capture_t1_graph(&mut self) {
        if self.tp_size >= 2 {
            if self.tp_graphs_t1.is_none() {
                let g = self.capture_tp_split(1, false, false);
                self.tp_graphs_t1 = Some(g);
            }
            return;
        }
        if self.graph_t1.is_some() {
            return;
        }
        let tok = 1u32;
        let pos = 1i32;
        unsafe {
            spark_cuda_memcpy_h2d_async(self.d_tok_ids.ptr, &tok as *const u32 as *const c_void, 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_pos_ids.ptr, &pos as *const i32 as *const c_void, 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_slot_ids.ptr, &pos as *const i32 as *const c_void, 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_prefix_len.ptr, &pos as *const i32 as *const c_void, 4, self.stream);
        }
        self.enqueue_forward_tp1(1, false, false, true, false, false);
        unsafe { assert_eq!(spark_cuda_stream_sync(self.stream), 0); }

        unsafe {
            assert_eq!(spark_cuda_graph_begin(self.stream), 0);
            self.enqueue_forward_tp1(1, false, false, true, false, false);
            let mut exec: CudaGraphExec = std::ptr::null_mut();
            assert_eq!(spark_cuda_graph_end_instantiate(self.stream, &mut exec), 0);
            self.graph_t1 = Some(exec);
        }
    }

    pub fn capture_t16_block_graph(&mut self) {
        if self.tp_size >= 2 {
            if self.tp_graphs_t16_block.is_none() {
                let g = self.capture_tp_split(16, true, false);
                self.tp_graphs_t16_block = Some(g);
            }
            return;
        }
        if self.graph_t16_block.is_some() {
            return;
        }
        let toks = [1u32; 16];
        let pos: Vec<i32> = (1..17).collect();
        let pfx = 1i32;
        unsafe {
            spark_cuda_memcpy_h2d_async(self.d_tok_ids.ptr, toks.as_ptr() as *const c_void, 64, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_pos_ids.ptr, pos.as_ptr() as *const c_void, 64, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_slot_ids.ptr, pos.as_ptr() as *const c_void, 64, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_prefix_len.ptr, &pfx as *const i32 as *const c_void, 4, self.stream);
        }
        self.enqueue_forward_tp1(16, false, true, true, false, false);
        unsafe { assert_eq!(spark_cuda_stream_sync(self.stream), 0); }

        unsafe {
            assert_eq!(spark_cuda_graph_begin(self.stream), 0);
            self.enqueue_forward_tp1(16, false, true, true, false, false);
            let mut exec: CudaGraphExec = std::ptr::null_mut();
            assert_eq!(spark_cuda_graph_end_instantiate(self.stream, &mut exec), 0);
            self.graph_t16_block = Some(exec);
        }
    }

    pub fn capture_t16_tree_graph(&mut self) {
        if self.tp_size != 1 || self.graph_t16_tree.is_some() {
            return;
        }
        let toks = [1u32; 16];
        let pos: Vec<i32> = (1..17).collect();
        let mask: Vec<u32> = (0..16).map(|i| (1u32 << (i + 1)) - 1).collect();
        let pfx = 1i32;
        unsafe {
            spark_cuda_memcpy_h2d_async(self.d_tok_ids.ptr, toks.as_ptr() as *const c_void, 64, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_pos_ids.ptr, pos.as_ptr() as *const c_void, 64, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_slot_ids.ptr, pos.as_ptr() as *const c_void, 64, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_prefix_len.ptr, &pfx as *const i32 as *const c_void, 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_tree_mask.ptr, mask.as_ptr() as *const c_void, 64, self.stream);
        }
        self.enqueue_forward_tp1(16, true, true, true, false, false);
        unsafe { assert_eq!(spark_cuda_stream_sync(self.stream), 0); }

        unsafe {
            assert_eq!(spark_cuda_graph_begin(self.stream), 0);
            self.enqueue_forward_tp1(16, true, true, true, false, false);
            let mut exec: CudaGraphExec = std::ptr::null_mut();
            assert_eq!(spark_cuda_graph_end_instantiate(self.stream, &mut exec), 0);
            self.graph_t16_tree = Some(exec);
        }
    }

    pub fn capture_batch_graph(&mut self, batch_t: usize, capture_dflash: bool) {
        if self.tp_size >= 2 {
            if !self.tp_graphs_batch.contains_key(&batch_t) {
                let g = self.capture_tp_split(batch_t as i32, capture_dflash, true);
                self.tp_graphs_batch.insert(batch_t, g);
            }
            return;
        }
        if self.graph_batch.contains_key(&batch_t) {
            return;
        }
        let toks = vec![1u32; batch_t];
        let pos = vec![1i32; batch_t];
        let seqs = vec![0i32; batch_t];
        let pfxs = vec![1i32; batch_t];
        let locs = vec![0i32; batch_t];
        unsafe {
            spark_cuda_memcpy_h2d_async(self.d_tok_ids.ptr, toks.as_ptr() as *const c_void, batch_t * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_pos_ids.ptr, pos.as_ptr() as *const c_void, batch_t * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_slot_ids.ptr, pos.as_ptr() as *const c_void, batch_t * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_seq_ids.ptr, seqs.as_ptr() as *const c_void, batch_t * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_seq_prefix_lens.ptr, pfxs.as_ptr() as *const c_void, batch_t * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_seq_local_idx.ptr, locs.as_ptr() as *const c_void, batch_t * 4, self.stream);
        }
        self.enqueue_forward_tp1(batch_t as i32, false, capture_dflash, true, true, false);
        unsafe { assert_eq!(spark_cuda_stream_sync(self.stream), 0); }

        unsafe {
            assert_eq!(spark_cuda_graph_begin(self.stream), 0);
            self.enqueue_forward_tp1(batch_t as i32, false, capture_dflash, true, true, false);
            let mut exec: CudaGraphExec = std::ptr::null_mut();
            assert_eq!(spark_cuda_graph_end_instantiate(self.stream, &mut exec), 0);
            self.graph_batch.insert(batch_t, exec);
        }
    }

    /// Prefill prompt tokens into sequence slot `seq_slot` starting at `start_pos`.
    /// Supports arbitrarily long prompts up to `max_seq` (64k+) via chunked Flash-GQA prefill,
    /// firing `on_dflash_chunk(d_feats, chunk_t, kv_start_pos, stream)` for every chunk within the last `dflash_window` tokens!
    pub fn prefill_slot_with_dflash<F: FnMut(*const c_void, usize, usize, CudaStream)>(
        &mut self,
        seq_slot: usize,
        prompt_ids: &[u32],
        start_pos: usize,
        dflash_window: usize,
        return_logits: bool,
        mut on_dflash_chunk: Option<F>,
    ) -> (u32, Vec<f32>) {
        assert!(!prompt_ids.is_empty() && start_pos + prompt_ids.len() <= self.max_seq);
        assert!(seq_slot < self.n_slots);
        let chunk_sz = self.max_t;
        let total_len = prompt_ids.len();
        let dflash_start_off = if dflash_window > 0 {
            total_len.saturating_sub(dflash_window)
        } else {
            total_len
        };
        let mut offset = 0usize;
        let mut last_tok = 0u32;
        let mut last_logits = Vec::new();
        let use_batched = seq_slot != 0;

        while offset < total_len {
            let end = (offset + chunk_sz).min(total_len);
            let slice = &prompt_ids[offset..end];
            let t = slice.len();
            let is_last = end == total_len;
            let need_dflash = dflash_window > 0 && end > dflash_start_off;
            let kv_off = start_pos + offset;
            let pos: Vec<i32> = (kv_off as i32..(kv_off + t) as i32).collect();
            let prefix_len = kv_off as i32;

            unsafe {
                spark_cuda_memcpy_h2d_async(self.d_tok_ids.ptr, slice.as_ptr() as *const c_void, t * 4, self.stream);
                spark_cuda_memcpy_h2d_async(self.d_pos_ids.ptr, pos.as_ptr() as *const c_void, t * 4, self.stream);
                spark_cuda_memcpy_h2d_async(self.d_slot_ids.ptr, pos.as_ptr() as *const c_void, t * 4, self.stream);
                spark_cuda_memcpy_h2d_async(self.d_prefix_len.ptr, &prefix_len as *const i32 as *const c_void, 4, self.stream);
                if use_batched {
                    let sids = vec![seq_slot as i32; t];
                    let spfx = vec![prefix_len; t];
                    let sloc: Vec<i32> = (0..t as i32).collect();
                    spark_cuda_memcpy_h2d_async(self.d_seq_ids.ptr, sids.as_ptr() as *const c_void, t * 4, self.stream);
                    spark_cuda_memcpy_h2d_async(self.d_seq_prefix_lens.ptr, spfx.as_ptr() as *const c_void, t * 4, self.stream);
                    spark_cuda_memcpy_h2d_async(self.d_seq_local_idx.ptr, sloc.as_ptr() as *const c_void, t * 4, self.stream);
                }
            }

            if self.tp_size == 1 {
                self.enqueue_forward_tp1(t as i32, false, need_dflash, false, use_batched, !is_last);
                if need_dflash {
                    if let Some(ref mut cb) = on_dflash_chunk {
                        cb(self.d_dflash_feats.ptr, t, kv_off, self.stream);
                    }
                }
                if is_last {
                    let mut next_tok = 0u32;
                    unsafe {
                        spark_cuda_memcpy_d2h_async(&mut next_tok as *mut u32 as *mut c_void, self.d_argmax.ptr, 4, self.stream);
                        if return_logits {
                            let mut logits = vec![0.0f32; self.cfg.vocab_size];
                            spark_cuda_memcpy_d2h_async(logits.as_mut_ptr() as *mut c_void, self.d_logits_f32.ptr, self.cfg.vocab_size * 4, self.stream);
                            assert_eq!(spark_cuda_stream_sync(self.stream), 0);
                            last_logits = logits;
                        } else {
                            assert_eq!(spark_cuda_stream_sync(self.stream), 0);
                        }
                    }
                    last_tok = next_tok;
                } else {
                    unsafe { assert_eq!(spark_cuda_stream_sync(self.stream), 0); }
                }
            } else {
                self.run_tp_eager_ex(t as i32, false, need_dflash, false, use_batched, !is_last, None);
                if need_dflash {
                    if let Some(ref mut cb) = on_dflash_chunk {
                        cb(self.d_dflash_feats.ptr, t, kv_off, self.stream);
                    }
                }
                if is_last {
                    let top = self.reduce_tp_argmax(1);
                    last_tok = top[0];
                    if return_logits {
                        last_logits = self.gather_tp_logits_1();
                    }
                } else {
                    unsafe { assert_eq!(spark_cuda_stream_sync(self.stream), 0); }
                }
            }
            offset = end;
        }
        (last_tok, last_logits)
    }

    /// Multi-User Batched Prefill in ONE forward pass across up to 16 sequence slots (`total_t <= max_t`).
    /// Invariant: every non-last segment has `len % 8 == 0` so every 8-token Flash-GQA TC CTA is single-sequence.
    /// `segs` elements are `(seq_slot, start_pos, len, want_tok)`.
    /// Returns greedy next tokens in the exact order of segments with `want_tok == true`.
    pub fn prefill_batch_chunks<F: FnMut(*const c_void, usize, CudaStream)>(
        &mut self,
        tokens: &[u32],
        segs: &[(usize, usize, usize, bool)],
        capture_dflash: bool,
        mut on_dflash: Option<F>,
    ) -> Vec<u32> {
        let total_t = tokens.len();
        assert!(total_t >= 1 && total_t <= self.max_t && !segs.is_empty() && segs.len() <= 16);
        let mut pos_ids = Vec::with_capacity(total_t);
        let mut seq_ids = Vec::with_capacity(total_t);
        let mut seq_pfxs = Vec::with_capacity(total_t);
        let mut seq_locs = Vec::with_capacity(total_t);
        let mut head_indices = Vec::new();
        let mut cursor = 0usize;
        for (si, &(slot, start_pos, len, want_tok)) in segs.iter().enumerate() {
            assert!(slot < self.n_slots && len > 0 && start_pos + len <= self.max_seq);
            if si + 1 < segs.len() {
                assert_eq!(len % 8, 0, "non-last batched prefill segment must be 8-aligned");
            }
            for j in 0..len {
                pos_ids.push((start_pos + j) as i32);
                seq_ids.push(slot as i32);
                seq_pfxs.push(start_pos as i32);
                seq_locs.push(j as i32);
            }
            if want_tok {
                head_indices.push(cursor + len - 1);
            }
            cursor += len;
        }
        assert_eq!(cursor, total_t);
        let kv_only = head_indices.is_empty();
        let pfx0 = segs[0].1 as i32;
        let use_batched = segs.len() > 1 || segs[0].0 != 0;

        unsafe {
            spark_cuda_memcpy_h2d_async(self.d_tok_ids.ptr, tokens.as_ptr() as *const c_void, total_t * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_pos_ids.ptr, pos_ids.as_ptr() as *const c_void, total_t * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_slot_ids.ptr, pos_ids.as_ptr() as *const c_void, total_t * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_prefix_len.ptr, &pfx0 as *const i32 as *const c_void, 4, self.stream);
            if use_batched {
                spark_cuda_memcpy_h2d_async(self.d_seq_ids.ptr, seq_ids.as_ptr() as *const c_void, total_t * 4, self.stream);
                spark_cuda_memcpy_h2d_async(self.d_seq_prefix_lens.ptr, seq_pfxs.as_ptr() as *const c_void, total_t * 4, self.stream);
                spark_cuda_memcpy_h2d_async(self.d_seq_local_idx.ptr, seq_locs.as_ptr() as *const c_void, total_t * 4, self.stream);
            }
        }
        let h_opt = if kv_only { None } else { Some(head_indices.as_slice()) };
        if self.tp_size == 1 {
            self.enqueue_forward_tp1_ex(total_t as i32, false, capture_dflash, false, use_batched, kv_only, h_opt);
            if capture_dflash {
                if let Some(ref mut cb) = on_dflash {
                    cb(self.d_dflash_feats.ptr, total_t, self.stream);
                }
            }
            if kv_only {
                unsafe { assert_eq!(spark_cuda_stream_sync(self.stream), 0); }
                Vec::new()
            } else {
                let mut out = vec![0u32; head_indices.len()];
                unsafe {
                    spark_cuda_memcpy_d2h_async(out.as_mut_ptr() as *mut c_void, self.d_argmax.ptr, out.len() * 4, self.stream);
                    assert_eq!(spark_cuda_stream_sync(self.stream), 0);
                }
                out
            }
        } else {
            self.run_tp_eager_ex(total_t as i32, false, capture_dflash, false, use_batched, kv_only, h_opt);
            if capture_dflash {
                if let Some(ref mut cb) = on_dflash {
                    cb(self.d_dflash_feats.ptr, total_t, self.stream);
                }
            }
            if kv_only {
                unsafe { assert_eq!(spark_cuda_stream_sync(self.stream), 0); }
                Vec::new()
            } else {
                self.reduce_tp_argmax(head_indices.len())
            }
        }
    }

    /// Gather full 202,048-vocab logits for 1 token across TP ranks (used for exact parity checks).
    fn gather_tp_logits_1(&mut self) -> Vec<f32> {
        let mut my_shard = vec![0.0f32; self.vocab_local];
        let shard_bytes = self.vocab_local * 4;
        unsafe {
            spark_cuda_memcpy_d2h(my_shard.as_mut_ptr() as *mut c_void, self.d_logits_f32.ptr, shard_bytes);
        }
        if self.tp_size == 2 {
            let peer = self.rdma.as_mut().unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(my_shard.as_ptr() as *const u8, peer.tx_slot(3, shard_bytes) as *mut u8, shard_bytes);
                peer.exchange_slot(3, shard_bytes);
                let mut peer_shard = vec![0.0f32; self.vocab_local];
                std::ptr::copy_nonoverlapping(peer.rx_slot(3) as *const u8, peer_shard.as_mut_ptr() as *mut u8, shard_bytes);
                let mut full = vec![0.0f32; self.cfg.vocab_size];
                if self.tp_rank == 0 {
                    full[..self.vocab_local].copy_from_slice(&my_shard);
                    full[self.vocab_local..].copy_from_slice(&peer_shard);
                } else {
                    full[..self.vocab_local].copy_from_slice(&peer_shard);
                    full[self.vocab_local..].copy_from_slice(&my_shard);
                }
                return full;
            }
        }
        let mut full = vec![0.0f32; self.cfg.vocab_size];
        let rank = self.tp_rank;
        let tp_size = self.tp_size;
        let grp = self.rdma_group.as_mut().unwrap();
        let s = grp.seq;
        grp.seq += 1;
        if rank == 0 {
            full[self.vocab_offset..self.vocab_offset + self.vocab_local].copy_from_slice(&my_shard);
            for r in 1..tp_size {
                let lay = TpShardLayout::for_muse(r, tp_size);
                let rbytes = lay.vocab_local * 4;
                let p = grp.peers[r].as_ref().unwrap();
                p.wait_slot(3, rbytes, s);
                let mut rshard = vec![0.0f32; lay.vocab_local];
                unsafe {
                    std::ptr::copy_nonoverlapping(p.rx_slot(3) as *const u8, rshard.as_mut_ptr() as *mut u8, rbytes);
                }
                full[lay.vocab_start..lay.vocab_start + lay.vocab_local].copy_from_slice(&rshard);
            }
        } else {
            let p0 = grp.peers[0].as_ref().unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(my_shard.as_ptr() as *const u8, p0.tx_slot(3, shard_bytes) as *mut u8, shard_bytes);
            }
            p0.write_slot(3, shard_bytes, s);
        }
        full
    }

    fn allgather_pairs_tp(&mut self, local: &[(u32, f32)]) -> Vec<(u32, f32)> {
        if self.tp_size <= 1 {
            return local.to_vec();
        }
        if self.tp_size == 2 {
            let n = local.len();
            let bytes = n * 8;
            let mut raw = vec![0u8; bytes];
            for (i, &(id, val)) in local.iter().enumerate() {
                raw[i * 8..i * 8 + 4].copy_from_slice(&id.to_le_bytes());
                raw[i * 8 + 4..i * 8 + 8].copy_from_slice(&val.to_le_bytes());
            }
            let peer = self.rdma.as_mut().unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(raw.as_ptr(), peer.tx_slot(3, bytes) as *mut u8, bytes);
            }
            peer.exchange_slot(3, bytes);
            let mut peer_vec = vec![(0u32, f32::NEG_INFINITY); n];
            let rx = unsafe { std::slice::from_raw_parts(peer.rx_slot(3) as *const u8, bytes) };
            for i in 0..n {
                let id = u32::from_le_bytes([rx[i * 8], rx[i * 8 + 1], rx[i * 8 + 2], rx[i * 8 + 3]]);
                let val = f32::from_le_bytes([rx[i * 8 + 4], rx[i * 8 + 5], rx[i * 8 + 6], rx[i * 8 + 7]]);
                peer_vec[i] = (id, val);
            }
            let mut out = Vec::with_capacity(2 * n);
            if self.tp_rank == 0 {
                out.extend_from_slice(local);
                out.extend_from_slice(&peer_vec);
            } else {
                out.extend_from_slice(&peer_vec);
                out.extend_from_slice(local);
            }
            return out;
        }
        let grp = self.rdma_group.as_mut().expect("TP > 2 requires RdmaGroup");
        grp.allgather_topk_batch_f32(local, 3)
    }

    /// Compute exact full-vocabulary `top_p` nucleus probabilities for the `t` rows currently
    /// sitting in `self.d_logits_f32` (after prefill, decode_step_greedy, or verify_block_greedy).
    /// Works identically across TP1, TP2, and TP4 with exact `Z_full` and automatic full-vocab fallback.
    pub fn sample_nucleus_from_last_logits(
        &mut self,
        t: usize,
        temperature: f32,
        top_p: f32,
    ) -> Vec<Vec<(u32, f64)>> {
        let vl = self.vocab_local;
        let vstart = self.vocab_offset;
        let world = self.tp_size.max(1);
        let temp = (temperature.max(1e-4)) as f64;
        let k = 64usize.min(vl);
        let stride = k + 2;

        let mut host_logits = vec![0.0f32; t * vl];
        unsafe {
            spark_cuda_memcpy_d2h_async(
                host_logits.as_mut_ptr() as *mut c_void,
                self.d_logits_f32.ptr,
                t * vl * 4,
                self.stream,
            );
            assert_eq!(spark_cuda_stream_sync(self.stream), 0);
        }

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
            let top = crate::deepseek_v41::DeepSeekV41Runner::extract_local_topk(row, vstart, k);
            local_flat.extend_from_slice(&top);
            local_flat.push((u32::MAX, smax));
            local_flat.push((u32::MAX - 1, ssum as f32));
        }

        let gathered = self.allgather_pairs_tp(&local_flat);
        let mut results: Vec<Vec<(u32, f64)>> = Vec::with_capacity(t);
        let mut fallback_positions: Vec<usize> = Vec::new();
        for pos in 0..t {
            if let Some(kept) = crate::deepseek_v41::DeepSeekV41Runner::try_nucleus_from_shard_summaries(
                &gathered, world, t, pos, k, vl, temperature, top_p,
            ) {
                results.push(kept);
            } else {
                fallback_positions.push(pos);
                results.push(Vec::new());
            }
        }
        for pos in fallback_positions {
            let row = &host_logits[pos * vl..(pos + 1) * vl];
            let local_all: Vec<(u32, f32)> = row
                .iter()
                .enumerate()
                .map(|(i, &v)| ((vstart + i) as u32, v))
                .collect();
            // Only a fallback reuses the summary or previous fallback slot.
            if self.tp_size == 2 {
                self.rdma.as_mut().unwrap().exchange_reuse_credits();
            } else if self.tp_size > 2 {
                self.rdma_group.as_mut().unwrap().exchange_reuse_credits();
            }
            let all_cands = self.allgather_pairs_tp(&local_all);
            results[pos] = crate::deepseek_v41::DeepSeekV41Runner::exact_nucleus_from_full_logits(
                &all_cands, temperature, top_p,
            );
        }
        results
    }

    /// Compute exact full-vocabulary teacher-forced prompt logprobs for `next_target_ids`
    /// predicted by positions `0..next_target_ids.len()` in `self.d_h` (after a prefill chunk).
    pub fn prompt_logprobs_for_chunk(&mut self, next_target_ids: &[u32]) -> Vec<f64> {
        let total = next_target_ids.len();
        if total == 0 {
            return Vec::new();
        }
        let vl = self.vocab_local;
        let vstart = self.vocab_offset;
        let world = self.tp_size.max(1);
        let h = self.cfg.hidden_size as i32;
        let v = vl as i32;

        let mut local_stats: Vec<(u32, f32)> = Vec::with_capacity(total * 3);
        let mut host_logits = vec![0.0f32; 64 * vl];
        let mut off = 0usize;
        while off < total {
            let sub = (total - off).min(64);
            unsafe {
                let h_ptr = (self.d_h.ptr as *const u8).add(off * self.cfg.hidden_size * 2) as *const c_void;
                spark_launch_rms_norm(h_ptr, self.final_norm.ptr, self.d_norm.ptr, sub as i32, h, 1e-5, 1, self.stream);
                self.lm_head.matmul(self.d_norm.ptr, self.d_logits_bf16.ptr, sub as i32, self.stream);
                spark_launch_softcap_logits(
                    self.d_logits_bf16.ptr,
                    self.d_logits_f32.ptr as *mut f32,
                    (sub as i32) * v,
                    self.cfg.output_multiplier,
                    self.cfg.final_logit_softcap,
                    self.stream,
                );
                spark_cuda_memcpy_d2h_async(
                    host_logits.as_mut_ptr() as *mut c_void,
                    self.d_logits_f32.ptr,
                    sub * vl * 4,
                    self.stream,
                );
                assert_eq!(spark_cuda_stream_sync(self.stream), 0);
            }
            let st = crate::deepseek_v41::DeepSeekV41Runner::local_prompt_logprob_stats(
                &host_logits[..sub * vl],
                vl,
                vstart,
                &next_target_ids[off..off + sub],
            );
            local_stats.extend_from_slice(&st);
            off += sub;
        }
        let gathered = self.allgather_pairs_tp(&local_stats);
        crate::deepseek_v41::DeepSeekV41Runner::combine_prompt_logprob_stats(&gathered, world, total)
    }

    pub fn prefill_from(&mut self, prompt_ids: &[u32], start_pos: usize, capture_dflash: bool) -> (u32, Vec<f32>) {
        let win = if capture_dflash { self.max_t } else { 0 };
        self.prefill_slot_with_dflash::<fn(*const c_void, usize, usize, CudaStream)>(0, prompt_ids, start_pos, win, true, None)
    }

    pub fn prefill(&mut self, prompt_ids: &[u32], capture_dflash: bool) -> (u32, Vec<f32>) {
        self.prefill_from(prompt_ids, 0, capture_dflash)
    }

    pub fn decode_step_greedy(&mut self, tok_id: u32, pos: i32) -> u32 {
        unsafe {
            spark_cuda_memcpy_h2d_async(self.d_tok_ids.ptr, &tok_id as *const u32 as *const c_void, 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_pos_ids.ptr, &pos as *const i32 as *const c_void, 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_slot_ids.ptr, &pos as *const i32 as *const c_void, 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_prefix_len.ptr, &pos as *const i32 as *const c_void, 4, self.stream);
        }
        if self.tp_size == 1 {
            unsafe {
                if let Some(exec) = self.graph_t1 {
                    assert_eq!(spark_cuda_graph_launch(exec, self.stream), 0);
                } else {
                    self.enqueue_forward_tp1(1, false, false, true, false, false);
                }
                let mut out = 0u32;
                spark_cuda_memcpy_d2h_async(&mut out as *mut u32 as *mut c_void, self.d_argmax.ptr, 4, self.stream);
                assert_eq!(spark_cuda_stream_sync(self.stream), 0);
                out
            }
        } else {
            if let Some(ref g) = self.tp_graphs_t1 {
                let ptr = g as *const TpSplitGraphs;
                self.run_tp_graphs_ptr::<fn(*const c_void, CudaStream)>(ptr, 1, None);
            } else {
                self.run_tp_eager(1, false, false, true, false);
            }
            self.reduce_tp_argmax(1)[0]
        }
    }

    /// Continuous Multi-Sequence Batched Decode / Mixed Spec-Width Verify in ONE weight pass!
    /// Each element `i` in `0..tok_ids.len()` belongs to KV slot `seq_ids[i]` at position `pos_ids[i]`,
    /// with prefix length `seq_prefix_lens[i]` and local chunk offset `seq_local_idx[i]`.
    pub fn decode_batch_greedy(
        &mut self,
        tok_ids: &[u32],
        pos_ids: &[i32],
        seq_ids: &[i32],
        seq_prefix_lens: &[i32],
        seq_local_idx: &[i32],
        capture_dflash: bool,
    ) -> Vec<u32> {
        let b = tok_ids.len();
        assert!(b >= 1 && b <= 128);
        unsafe {
            spark_cuda_memcpy_h2d_async(self.d_tok_ids.ptr, tok_ids.as_ptr() as *const c_void, b * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_pos_ids.ptr, pos_ids.as_ptr() as *const c_void, b * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_slot_ids.ptr, pos_ids.as_ptr() as *const c_void, b * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_seq_ids.ptr, seq_ids.as_ptr() as *const c_void, b * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_seq_prefix_lens.ptr, seq_prefix_lens.as_ptr() as *const c_void, b * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_seq_local_idx.ptr, seq_local_idx.as_ptr() as *const c_void, b * 4, self.stream);
        }
        if self.tp_size == 1 {
            unsafe {
                if let Some(&exec) = self.graph_batch.get(&b) {
                    assert_eq!(spark_cuda_graph_launch(exec, self.stream), 0);
                } else {
                    self.enqueue_forward_tp1(b as i32, false, capture_dflash, true, true, false);
                }
                let mut out = vec![0u32; b];
                spark_cuda_memcpy_d2h_async(out.as_mut_ptr() as *mut c_void, self.d_argmax.ptr, b * 4, self.stream);
                assert_eq!(spark_cuda_stream_sync(self.stream), 0);
                out
            }
        } else {
            if let Some(g) = self.tp_graphs_batch.get(&b) {
                let ptr = g as *const TpSplitGraphs;
                self.run_tp_graphs_ptr::<fn(*const c_void, CudaStream)>(ptr, b as i32, None);
            } else {
                self.run_tp_eager(b as i32, false, capture_dflash, true, true);
            }
            self.reduce_tp_argmax(b)
        }
    }

    pub fn verify_block_greedy(&mut self, token_ids: &[u32], prefix_len: i32, capture_dflash: bool) -> Vec<u32> {
        self.verify_block_greedy_with_hook::<fn(*const c_void, CudaStream)>(token_ids, prefix_len, capture_dflash, None)
    }

    pub fn verify_block_greedy_with_hook<F: FnMut(*const c_void, CudaStream)>(
        &mut self,
        token_ids: &[u32],
        prefix_len: i32,
        capture_dflash: bool,
        on_layer49_ready: Option<F>,
    ) -> Vec<u32> {
        let t = token_ids.len();
        let pos: Vec<i32> = (0..t as i32).map(|i| prefix_len + i).collect();
        unsafe {
            spark_cuda_memcpy_h2d_async(self.d_tok_ids.ptr, token_ids.as_ptr() as *const c_void, t * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_pos_ids.ptr, pos.as_ptr() as *const c_void, t * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_slot_ids.ptr, pos.as_ptr() as *const c_void, t * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_prefix_len.ptr, &prefix_len as *const i32 as *const c_void, 4, self.stream);
        }
        if self.tp_size == 1 {
            unsafe {
                if t == 16 && capture_dflash {
                    if let Some(exec) = self.graph_t16_block {
                        assert_eq!(spark_cuda_graph_launch(exec, self.stream), 0);
                    } else {
                        self.enqueue_forward_tp1(16, false, true, true, false, false);
                    }
                } else {
                    self.enqueue_forward_tp1(t as i32, false, capture_dflash, true, false, false);
                }
                let mut out = vec![0u32; t];
                spark_cuda_memcpy_d2h_async(out.as_mut_ptr() as *mut c_void, self.d_argmax.ptr, t * 4, self.stream);
                assert_eq!(spark_cuda_stream_sync(self.stream), 0);
                out
            }
        } else {
            if t == 16 && capture_dflash && self.tp_graphs_t16_block.is_some() {
                let ptr = self.tp_graphs_t16_block.as_ref().unwrap() as *const TpSplitGraphs;
                self.run_tp_graphs_ptr(ptr, 16, on_layer49_ready);
            } else {
                self.run_tp_eager(t as i32, false, capture_dflash, true, false);
            }
            self.reduce_tp_argmax(t)
        }
    }

    pub fn verify_tree(&self, token_ids: &[u32], pos_ids: &[i32], prefix_len: i32, tree_mask: &[u32], capture_dflash: bool) -> Vec<f32> {
        assert_eq!(self.tp_size, 1, "verify_tree full logits currently TP1");
        let t = token_ids.len();
        let slot_ids: Vec<i32> = (0..t as i32).map(|i| prefix_len + i).collect();
        unsafe {
            spark_cuda_memcpy_h2d_async(self.d_tok_ids.ptr, token_ids.as_ptr() as *const c_void, t * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_pos_ids.ptr, pos_ids.as_ptr() as *const c_void, t * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_slot_ids.ptr, slot_ids.as_ptr() as *const c_void, t * 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_prefix_len.ptr, &prefix_len as *const i32 as *const c_void, 4, self.stream);
            spark_cuda_memcpy_h2d_async(self.d_tree_mask.ptr, tree_mask.as_ptr() as *const c_void, t * 4, self.stream);
        }
        if t == 16 && capture_dflash {
            if let Some(exec) = self.graph_t16_tree {
                unsafe { assert_eq!(spark_cuda_graph_launch(exec, self.stream), 0); }
            } else {
                self.enqueue_forward_tp1(16, true, true, true, false, false);
            }
        } else {
            self.enqueue_forward_tp1(t as i32, true, capture_dflash, true, false, false);
        }
        let mut logits = vec![0.0f32; t * self.cfg.vocab_size];
        unsafe {
            spark_cuda_memcpy_d2h_async(logits.as_mut_ptr() as *mut c_void, self.d_logits_f32.ptr, logits.len() * 4, self.stream);
            assert_eq!(spark_cuda_stream_sync(self.stream), 0);
        }
        logits
    }

    pub fn verify_tree_univer<R: FnMut() -> f64>(
        &self,
        tree: &DraftTree,
        prefix_len: i32,
        temperature: f32,
        rng_u01: &mut R,
    ) -> (VerifyResult, Vec<usize>) {
        let n = tree.len();
        let depths = tree.depths();
        let pos_ids: Vec<i32> = depths.iter().map(|&d| prefix_len + d as i32).collect();
        let anc = tree.ancestor_mask();
        let mut tree_mask = vec![0u32; n];
        for i in 0..n {
            let mut m = 0u32;
            for j in 0..n {
                if anc[i * n + j] {
                    m |= 1u32 << j;
                }
            }
            tree_mask[i] = m;
        }
        let logits = self.verify_tree(&tree.tokens, &pos_ids, prefix_len, &tree_mask, true);
        let v = self.cfg.vocab_size;
        let inv_t = 1.0f64 / (temperature.max(1e-5) as f64);
        let mut probs = Vec::with_capacity(n);
        for i in 0..n {
            let row = &logits[i * v..(i + 1) * v];
            let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut p = vec![0.0f64; v];
            let mut sum = 0.0f64;
            for j in 0..v {
                let e = (((row[j] as f64) - max_l) * inv_t).exp();
                p[j] = e;
                sum += e;
            }
            let inv_s = 1.0 / sum;
            for x in &mut p {
                *x *= inv_s;
            }
            probs.push(p);
        }
        let res = verify_exact_deterministic_tree(tree, &probs, rng_u01);

        let mut path = Vec::new();
        let mut cur = Some(res.terminal_node);
        while let Some(node) = cur {
            path.push(node);
            cur = tree.parents[node];
        }
        path.reverse();

        // Compact accepted tree path back into contiguous slots (both SWA ring & Global NVFP4!)
        let swa_row_bytes = self.n_kv_local * self.cfg.head_dim * 2;
        let q_row_bytes = self.n_kv_local * 64;
        let s_row_bytes = self.n_kv_local * 8;
        for (dst_idx, &src_node) in path.iter().enumerate() {
            if dst_idx != src_node {
                let dst_pos = (prefix_len as usize) + dst_idx;
                let src_pos = (prefix_len as usize) + src_node;
                unsafe {
                    for kv in &self.kv_caches {
                        match kv {
                            KvCacheLayer::SwaBf16 { k, v } => {
                                let d_sl = dst_pos & SWA_RING_MASK;
                                let s_sl = src_pos & SWA_RING_MASK;
                                spark_cuda_memcpy_d2d_async(
                                    (k.ptr as *mut u8).add(d_sl * swa_row_bytes) as *mut c_void,
                                    (k.ptr as *const u8).add(s_sl * swa_row_bytes) as *const c_void,
                                    swa_row_bytes,
                                    self.stream,
                                );
                                spark_cuda_memcpy_d2d_async(
                                    (v.ptr as *mut u8).add(d_sl * swa_row_bytes) as *mut c_void,
                                    (v.ptr as *const u8).add(s_sl * swa_row_bytes) as *const c_void,
                                    swa_row_bytes,
                                    self.stream,
                                );
                            }
                            KvCacheLayer::GlobalNvfp4 { k_q, k_s, v_q, v_s } => {
                                spark_cuda_memcpy_d2d_async(
                                    (k_q.ptr as *mut u8).add(dst_pos * q_row_bytes) as *mut c_void,
                                    (k_q.ptr as *const u8).add(src_pos * q_row_bytes) as *const c_void,
                                    q_row_bytes,
                                    self.stream,
                                );
                                spark_cuda_memcpy_d2d_async(
                                    (k_s.ptr as *mut u8).add(dst_pos * s_row_bytes) as *mut c_void,
                                    (k_s.ptr as *const u8).add(src_pos * s_row_bytes) as *const c_void,
                                    s_row_bytes,
                                    self.stream,
                                );
                                spark_cuda_memcpy_d2d_async(
                                    (v_q.ptr as *mut u8).add(dst_pos * q_row_bytes) as *mut c_void,
                                    (v_q.ptr as *const u8).add(src_pos * q_row_bytes) as *const c_void,
                                    q_row_bytes,
                                    self.stream,
                                );
                                spark_cuda_memcpy_d2d_async(
                                    (v_s.ptr as *mut u8).add(dst_pos * s_row_bytes) as *mut c_void,
                                    (v_s.ptr as *const u8).add(src_pos * s_row_bytes) as *const c_void,
                                    s_row_bytes,
                                    self.stream,
                                );
                            }
                        }
                    }
                }
            }
        }
        unsafe { assert_eq!(spark_cuda_stream_sync(self.stream), 0); }
        (res, path)
    }
}

impl Drop for MuseGlimmerRunner {
    fn drop(&mut self) {
        if let Some(exec) = self.graph_t1 {
            unsafe { spark_cuda_graph_destroy(exec); }
        }
        if let Some(exec) = self.graph_t16_block {
            unsafe { spark_cuda_graph_destroy(exec); }
        }
        if let Some(exec) = self.graph_t16_tree {
            unsafe { spark_cuda_graph_destroy(exec); }
        }
        for &exec in self.graph_batch.values() {
            unsafe { spark_cuda_graph_destroy(exec); }
        }
        if let Some(ref peer) = self.rdma {
            let (tx_p, _) = peer.tx_base();
            let (rx_p, _) = peer.rx_base();
            unsafe {
                let _ = spark_cuda_host_unregister(tx_p);
                let _ = spark_cuda_host_unregister(rx_p);
            }
        }
        if let Some(ref grp) = self.rdma_group {
            for p_opt in &grp.peers {
                if let Some(ref peer) = p_opt {
                    let (tx_p, _) = peer.tx_base();
                    let (rx_p, _) = peer.rx_base();
                    unsafe {
                        let _ = spark_cuda_host_unregister(tx_p);
                        let _ = spark_cuda_host_unregister(rx_p);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tp_shard_layouts_1_to_4() {
        for tp in 1..=4 {
            let mut sum_q = 0usize;
            let mut sum_inter = 0usize;
            let mut sum_v = 0usize;
            for r in 0..tp {
                let l = TpShardLayout::for_muse(r, tp);
                assert_eq!(l.n_q_local % 8, 0, "TP{} rank {} n_q must be mult of 8 for Flash-GQA", tp, r);
                assert!(l.n_q_local / l.n_kv_local >= 8);
                assert_eq!(l.inter_local % 64, 0, "TP{} rank {} inter must be mult of 64", tp, r);
                assert_eq!(l.vocab_local % 16, 0);
                sum_q += l.n_q_local;
                sum_inter += l.inter_local;
                sum_v += l.vocab_local;
            }
            assert_eq!(sum_q, 32, "TP{} Q head sum", tp);
            assert_eq!(sum_inter, 19968, "TP{} MLP inter sum", tp);
            assert_eq!(sum_v, 202048, "TP{} vocab sum", tp);
        }
    }
}
