use crate::muse::{FusedNvfp4Linear, MuseGlimmerRunner, Nvfp4Linear};
use crate::safetensors::SafetensorsStore;
use crate::DFlash2Config;
use fuego_kernels::*;
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

fn load_bf16(store: &SafetensorsStore, name: &str) -> Result<DeviceBuf, String> {
    let b = store.read_bytes(name)?;
    let d = DeviceBuf::alloc(b.len());
    d.copy_from_slice(&b);
    Ok(d)
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

const DRAFT_RING_ROWS: usize = 4096;

// Absolute positions of the contiguous suffix actually projected for one sequence.
#[derive(Clone, Default)]
struct DraftResidency {
    start: usize,
    end: usize,
}

impl DraftResidency {
    fn truncate(&mut self, end: usize) {
        self.end = self.end.min(end);
        self.start = self.start.min(self.end);
    }

    fn record(&mut self, start: usize, end: usize) {
        if start < self.start || start > self.end {
            self.start = start;
        }
        self.end = end;
        // A later rewind must not resurrect rows overwritten in the ring.
        self.start = self.start.max(end.saturating_sub(DRAFT_RING_ROWS));
    }

    fn attention_bounds(&self, window: i32) -> [i32; 2] {
        let window_start = if window > 0 { self.end.saturating_sub(window as usize) } else { 0 };
        [self.start.max(window_start) as i32, self.end as i32]
    }
}

pub struct DFlash2Layer {
    pub input_ln: DeviceBuf,
    pub post_attn_ln: DeviceBuf,
    pub attn_conv_base: DeviceBuf,
    pub attn_conv_proj: DeviceBuf,
    pub mlp_conv_base: DeviceBuf,
    pub mlp_conv_proj: DeviceBuf,
    pub qkv_proj: FusedNvfp4Linear, // Fused [q, k, v]; tail2 runs [k, v] for context ingest!
    pub o_proj: Nvfp4Linear,
    pub q_norm: DeviceBuf,
    pub k_norm: DeviceBuf,
    pub mlp_gu: FusedNvfp4Linear,   // Fused [mlp_gate, mlp_up]
    pub mlp_down: Nvfp4Linear,
}

pub struct DFlash2Runner {
    pub cfg: DFlash2Config,
    pub max_seq: usize,
    pub n_q: i32,
    pub n_kv: i32,
    pub head_dim: i32,
    pub sliding_window: i32,
    pub selector_rank: usize,
    pub vocab_size: usize,

    pub fc: Nvfp4Linear,
    pub hidden_norm: DeviceBuf,
    pub final_norm: DeviceBuf,
    pub layers: Vec<DFlash2Layer>,
    pub selector_proj: DeviceBuf,

    pub pred_codebook: Vec<u16>,
    pub succ_codebook: Vec<u16>,

    pub k_cache: Vec<DeviceBuf>,
    pub v_cache: Vec<DeviceBuf>,
    pub n_slots: usize,
    residency: Vec<DraftResidency>,

    pub d_concat: DeviceBuf,
    pub d_ctx_proj: DeviceBuf,
    pub d_ctx_norm: DeviceBuf,
    pub d_ctx_k: DeviceBuf,
    pub d_ctx_v: DeviceBuf,
    pub d_ctx_pos: DeviceBuf,
    pub d_ctx_slot: DeviceBuf,

    pub d_blk_toks: DeviceBuf,
    pub d_blk_pos: DeviceBuf,
    d_ctx_bounds: DeviceBuf,
    pub d_slot_id: DeviceBuf,
    pub d_h: DeviceBuf,
    pub d_norm: DeviceBuf,
    pub d_delta: DeviceBuf,
    pub d_conv_in: DeviceBuf,
    pub d_q: DeviceBuf,
    pub d_k: DeviceBuf,
    pub d_v: DeviceBuf,
    pub d_attn_out: DeviceBuf,
    pub d_o_out: DeviceBuf,
    pub d_mlp_g: DeviceBuf,
    pub d_mlp_u: DeviceBuf,
    pub d_mlp_act: DeviceBuf,
    pub d_sel_feat: DeviceBuf,
    pub d_logits_bf16: DeviceBuf,
    pub d_logits_f32: DeviceBuf,
    pub d_top16_vals: DeviceBuf,
    pub d_top16_ids: DeviceBuf,
    pub d_top2_vals: DeviceBuf,
    pub d_top2_ids: DeviceBuf,

    // Captured CUDA Graph for fast 15-token lm_head + 1-pass top2_bf16 drafting (~12 ms!)
    pub graph_draft_fast: Option<CudaGraphExec>,
}

impl DFlash2Runner {
    pub fn load<P: AsRef<Path>>(dir: P, max_seq: usize, max_ctx_chunk: usize) -> Result<Self, String> {
        Self::load_with_slots(dir, max_seq, max_ctx_chunk, 1)
    }

    pub fn load_with_slots<P: AsRef<Path>>(dir: P, max_seq: usize, max_ctx_chunk: usize, n_slots: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        let cfg = DFlash2Config::muse_1_5_assistant();
        let store = SafetensorsStore::open(dir)?;

        let fc = Nvfp4Linear::load(&store, "fc")?;
        let hidden_norm = load_bf16(&store, "hidden_norm.weight")?;
        let final_norm = load_bf16(&store, "norm.weight")?;
        let selector_proj = load_bf16(&store, "candidate_selector.hidden_projection.weight")?;

        let read_u16 = |name: &str| -> Result<Vec<u16>, String> {
            let b = store.read_bytes(name)?;
            let mut out = Vec::with_capacity(b.len() / 2);
            for ch in b.chunks_exact(2) {
                out.push(u16::from_le_bytes([ch[0], ch[1]]));
            }
            Ok(out)
        };
        let pred_codebook = read_u16("candidate_selector.predecessor_codebook")?;
        let succ_codebook = read_u16("candidate_selector.successor_codebook")?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("layers.{}", l);
            let qp = format!("{}.self_attn.q_proj", p);
            let kp = format!("{}.self_attn.k_proj", p);
            let vp = format!("{}.self_attn.v_proj", p);
            let mg = format!("{}.mlp.gate_proj", p);
            let mu = format!("{}.mlp.up_proj", p);
            layers.push(DFlash2Layer {
                input_ln: load_bf16(&store, &format!("{}.input_layernorm.weight", p))?,
                post_attn_ln: load_bf16(&store, &format!("{}.post_attention_layernorm.weight", p))?,
                attn_conv_base: load_bf16(&store, &format!("{}.attention_conv.base_kernel", p))?,
                attn_conv_proj: load_bf16(&store, &format!("{}.attention_conv.kernel_projection.weight", p))?,
                mlp_conv_base: load_bf16(&store, &format!("{}.mlp_conv.base_kernel", p))?,
                mlp_conv_proj: load_bf16(&store, &format!("{}.mlp_conv.kernel_projection.weight", p))?,
                qkv_proj: FusedNvfp4Linear::load_segments(&store, &[(&qp, 0, 0), (&kp, 0, 0), (&vp, 0, 0)])?,
                o_proj: Nvfp4Linear::load(&store, &format!("{}.self_attn.o_proj", p))?,
                q_norm: load_bf16(&store, &format!("{}.self_attn.q_norm.weight", p))?,
                k_norm: load_bf16(&store, &format!("{}.self_attn.k_norm.weight", p))?,
                mlp_gu: FusedNvfp4Linear::load_segments(&store, &[(&mg, 0, 0), (&mu, 0, 0)])?,
                mlp_down: Nvfp4Linear::load(&store, &format!("{}.mlp.down_proj", p))?,
            });
        }

        let n_kv = 8usize;
        let head_dim = 128usize;
        // Fixed 4096-slot circular ring buffer per sequence (sliding_window=2048) -> 84 MB/slot even at 128k+ context!
        let ring_cap = 4096usize;
        let kv_bytes = n_slots * ring_cap * n_kv * head_dim * 2;
        let mut k_cache = Vec::with_capacity(cfg.num_layers);
        let mut v_cache = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            k_cache.push(DeviceBuf::alloc_zeroed(kv_bytes));
            v_cache.push(DeviceBuf::alloc_zeroed(kv_bytes));
        }

        let h = cfg.hidden_size;
        let b = cfg.block_size;
        let b_cap = b * n_slots.max(1);
        let pred_cap = b.max(128);
        let v = 202048usize;
        let r = Self {
            cfg,
            max_seq,
            n_q: 32,
            n_kv: 8,
            head_dim: 128,
            sliding_window: 2048,
            selector_rank: 256,
            vocab_size: v,
            fc,
            hidden_norm,
            final_norm,
            layers,
            selector_proj,
            pred_codebook,
            succ_codebook,
            k_cache,
            v_cache,
            n_slots,
            residency: vec![DraftResidency::default(); n_slots],
            d_concat: DeviceBuf::alloc(max_ctx_chunk * 5 * h * 2),
            d_ctx_proj: DeviceBuf::alloc(max_ctx_chunk * h * 2),
            d_ctx_norm: DeviceBuf::alloc(max_ctx_chunk * h * 2),
            d_ctx_k: DeviceBuf::alloc(max_ctx_chunk * n_kv * head_dim * 2),
            d_ctx_v: DeviceBuf::alloc(max_ctx_chunk * n_kv * head_dim * 2),
            d_ctx_pos: DeviceBuf::alloc(max_ctx_chunk * 4),
            d_ctx_slot: DeviceBuf::alloc(max_ctx_chunk * 4),
            d_blk_toks: DeviceBuf::alloc(b_cap * 4),
            d_blk_pos: DeviceBuf::alloc(b_cap * 4),
            d_ctx_bounds: DeviceBuf::alloc(n_slots.max(1) * size_of::<[i32; 2]>()),
            d_slot_id: DeviceBuf::alloc_zeroed(n_slots.max(1) * 4),
            d_h: DeviceBuf::alloc(b_cap * h * 2),
            d_norm: DeviceBuf::alloc(b_cap * h * 2),
            d_delta: DeviceBuf::alloc(b_cap * 1664 * 2),
            d_conv_in: DeviceBuf::alloc(b_cap * h * 2),
            d_q: DeviceBuf::alloc(b_cap * 32 * head_dim * 2),
            d_k: DeviceBuf::alloc(b_cap * n_kv * head_dim * 2),
            d_v: DeviceBuf::alloc(b_cap * n_kv * head_dim * 2),
            d_attn_out: DeviceBuf::alloc(b_cap * 32 * head_dim * 2),
            d_o_out: DeviceBuf::alloc(b_cap * h * 2),
            d_mlp_g: DeviceBuf::alloc(b_cap * 19968 * 2),
            d_mlp_u: DeviceBuf::alloc(b_cap * 19968 * 2),
            d_mlp_act: DeviceBuf::alloc(b_cap * 19968 * 2),
            d_sel_feat: DeviceBuf::alloc(b * 256 * 2),
            d_logits_bf16: DeviceBuf::alloc(pred_cap * (v + 64) * 2),
            d_logits_f32: DeviceBuf::alloc(b * (v + 64) * 4),
            d_top16_vals: DeviceBuf::alloc(b * 16 * 4),
            d_top16_ids: DeviceBuf::alloc(b * 16 * 4),
            d_top2_vals: DeviceBuf::alloc(pred_cap * 2 * 4),
            d_top2_ids: DeviceBuf::alloc(pred_cap * 2 * 4),
            graph_draft_fast: None,
        };
        println!(
            "Loaded DFlash2DraftModel v0.2 Fused (5 layers + selector codebooks) in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        Ok(r)
    }

    pub fn reset(&mut self) {
        self.truncate_context(0, 0);
    }

    pub fn truncate_context(&mut self, seq_slot: usize, end: usize) {
        self.residency[seq_slot].truncate(end);
    }

    /// Absolute positions of the contiguous context rows that are still projected.
    pub fn context_rows(&self, seq_slot: usize) -> std::ops::Range<usize> {
        let rows = &self.residency[seq_slot];
        rows.start..rows.end
    }

    pub fn ingest_context(
        &mut self,
        d_target_feats: *const c_void, // [5, total_t, H] bf16
        total_t: usize,
        n_new: usize,
        start_pos: usize,
        stream: CudaStream,
    ) {
        self.ingest_context_slot(0, d_target_feats, total_t, 0, n_new, start_pos, stream);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ingest_context_slot(
        &mut self,
        seq_slot: usize,
        d_target_feats: *const c_void, // [5, total_t, H] bf16
        total_t: usize,
        tok_offset: usize,
        n_new: usize,
        start_pos: usize,
        stream: CudaStream,
    ) {
        if n_new == 0 {
            return;
        }
        let max_sub = (self.d_logits_bf16.bytes / (5 * self.cfg.hidden_size * 2)).max(1);
        if total_t != n_new && n_new > max_sub {
            let mut off = 0usize;
            while off < n_new {
                let take = (n_new - off).min(max_sub);
                self.ingest_context_slot(seq_slot, d_target_feats, total_t, tok_offset + off, take, start_pos + off, stream);
                off += take;
            }
            return;
        }
        assert!(seq_slot < self.n_slots);
        let h = self.cfg.hidden_size as i32;
        let pos: Vec<i32> = (0..n_new as i32).map(|i| start_pos as i32 + i).collect();
        let slot_base = (seq_slot * DRAFT_RING_ROWS) as i32;
        let slots: Vec<i32> = pos.iter().map(|&p| slot_base + (p & (DRAFT_RING_ROWS - 1) as i32)).collect();
        unsafe {
            spark_cuda_memcpy_h2d_async(self.d_ctx_pos.ptr, pos.as_ptr() as *const c_void, n_new * 4, stream);
            spark_cuda_memcpy_h2d_async(self.d_ctx_slot.ptr, slots.as_ptr() as *const c_void, n_new * 4, stream);
            if total_t == n_new && tok_offset == 0 {
                spark_launch_dflash2_concat5(d_target_feats, self.d_concat.ptr, n_new as i32, h, stream);
            } else {
                // Compact `[tok_offset .. tok_offset + n_new]` from each of the 5 layers
                let row_bytes = n_new * self.cfg.hidden_size * 2;
                let tok_off_bytes = tok_offset * self.cfg.hidden_size * 2;
                let layer_stride = total_t * self.cfg.hidden_size * 2;
                for l in 0..5 {
                    let src = (d_target_feats as *const u8).add(l * layer_stride + tok_off_bytes) as *const c_void;
                    let tmp_dst = (self.d_logits_bf16.ptr as *mut u8).add(l * row_bytes) as *mut c_void;
                    spark_cuda_memcpy_d2d_async(tmp_dst, src, row_bytes, stream);
                }
                spark_launch_dflash2_concat5(self.d_logits_bf16.ptr, self.d_concat.ptr, n_new as i32, h, stream);
            }
            self.fc.matmul(self.d_concat.ptr, self.d_ctx_proj.ptr, n_new as i32, stream);
            spark_launch_rms_norm(self.d_ctx_proj.ptr, self.hidden_norm.ptr, self.d_ctx_norm.ptr, n_new as i32, h, 1e-5, 1, stream);

            for (l_idx, layer) in self.layers.iter().enumerate() {
                layer.qkv_proj.matmul_tail2(self.d_ctx_norm.ptr, self.d_ctx_k.ptr, self.d_ctx_v.ptr, n_new as i32, stream);
                spark_launch_dflash2_qk_norm_rope(
                    std::ptr::null_mut(),
                    self.d_ctx_k.ptr,
                    self.d_ctx_v.ptr,
                    std::ptr::null(),
                    layer.k_norm.ptr,
                    self.k_cache[l_idx].ptr,
                    self.v_cache[l_idx].ptr,
                    self.d_ctx_pos.ptr as *const i32,
                    self.d_ctx_slot.ptr as *const i32,
                    n_new as i32,
                    0,
                    self.n_kv,
                    self.head_dim,
                    1e-5,
                    500_000.0,
                    stream,
                );
            }
        }
        self.residency[seq_slot].record(start_pos, start_pos + n_new);
    }

    /// Batched multi-slot context ingest: ingests tokens belonging to MULTIPLE concurrent sequences
    /// in ONE single weight pass through `fc` + 5 DFlash2 layers (eliminates N-1 redundant 1.8 GB weight reads!).
    /// Each item in `items` is `(batch_tok_idx, seq_slot, kv_pos)`.
    pub fn ingest_context_batch(
        &mut self,
        d_target_feats: *const c_void, // [5, total_t, H] bf16
        total_t: usize,
        items: &[(usize, usize, usize)],
        stream: CudaStream,
    ) {
        let n_new = items.len();
        if n_new == 0 {
            return;
        }
        let h = self.cfg.hidden_size as i32;
        let h_bytes = self.cfg.hidden_size * 2;
        let layer_stride = total_t * h_bytes;
        let out_layer_stride = n_new * h_bytes;

        let mut pos = Vec::with_capacity(n_new);
        let mut slots = Vec::with_capacity(n_new);
        // The scheduler supplies each slot's committed positions in ascending order.
        for &(_, seq_slot, kv_pos) in items {
            pos.push(kv_pos as i32);
            slots.push((seq_slot * DRAFT_RING_ROWS + (kv_pos & (DRAFT_RING_ROWS - 1))) as i32);
            self.residency[seq_slot].record(kv_pos, kv_pos + 1);
        }

        unsafe {
            spark_cuda_memcpy_h2d_async(self.d_ctx_pos.ptr, pos.as_ptr() as *const c_void, n_new * 4, stream);
            spark_cuda_memcpy_h2d_async(self.d_ctx_slot.ptr, slots.as_ptr() as *const c_void, n_new * 4, stream);

            // Pack selected tokens `[5, n_new, H]` into scratch `d_logits_bf16`
            for l in 0..5 {
                let src_layer = (d_target_feats as *const u8).add(l * layer_stride);
                let dst_layer = (self.d_logits_bf16.ptr as *mut u8).add(l * out_layer_stride);
                for (out_i, &(tok_idx, _, _)) in items.iter().enumerate() {
                    let src = src_layer.add(tok_idx * h_bytes) as *const c_void;
                    let dst = dst_layer.add(out_i * h_bytes) as *mut c_void;
                    spark_cuda_memcpy_d2d_async(dst, src, h_bytes, stream);
                }
            }

            spark_launch_dflash2_concat5(self.d_logits_bf16.ptr, self.d_concat.ptr, n_new as i32, h, stream);
            self.fc.matmul(self.d_concat.ptr, self.d_ctx_proj.ptr, n_new as i32, stream);
            spark_launch_rms_norm(self.d_ctx_proj.ptr, self.hidden_norm.ptr, self.d_ctx_norm.ptr, n_new as i32, h, 1e-5, 1, stream);

            for (l_idx, layer) in self.layers.iter().enumerate() {
                layer.qkv_proj.matmul_tail2(self.d_ctx_norm.ptr, self.d_ctx_k.ptr, self.d_ctx_v.ptr, n_new as i32, stream);
                spark_launch_dflash2_qk_norm_rope(
                    std::ptr::null_mut(),
                    self.d_ctx_k.ptr,
                    self.d_ctx_v.ptr,
                    std::ptr::null(),
                    layer.k_norm.ptr,
                    self.k_cache[l_idx].ptr,
                    self.v_cache[l_idx].ptr,
                    self.d_ctx_pos.ptr as *const i32,
                    self.d_ctx_slot.ptr as *const i32,
                    n_new as i32,
                    0,
                    self.n_kv,
                    self.head_dim,
                    1e-5,
                    500_000.0,
                    stream,
                );
            }
        }
    }

    fn enqueue_draft_fast_body(
        &self,
        embed: &Nvfp4Linear,
        lm_head: &Nvfp4Linear,
        output_multiplier: f32,
        softcap: f32,
        stream: CudaStream,
    ) {
        let b = self.cfg.block_size as i32;
        let h = self.cfg.hidden_size as i32;
        let inter = self.cfg.intermediate_size as i32;
        let attn_scale = (self.head_dim as f32).powf(-0.5);

        unsafe {
            spark_launch_nvfp4_embed(
                embed.w.ptr as *const u8,
                embed.s.ptr as *const c_void,
                embed.scale2,
                self.d_blk_toks.ptr as *const u32,
                self.d_h.ptr,
                b, h, 0, 1e-5, stream,
            );

            for (l_idx, layer) in self.layers.iter().enumerate() {
                spark_launch_rms_norm(self.d_h.ptr, layer.input_ln.ptr, self.d_norm.ptr, b, h, 1e-5, 1, stream);
                spark_launch_bf16_gemm(layer.attn_conv_proj.ptr, self.d_norm.ptr, self.d_delta.ptr, 1664, h, b, stream);
                spark_launch_dflash2_conv(self.d_norm.ptr, self.d_delta.ptr, layer.attn_conv_base.ptr, std::ptr::null(), self.d_conv_in.ptr, b, h, 0, stream);

                layer.qkv_proj.matmul3(self.d_conv_in.ptr, self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, b, stream);

                spark_launch_dflash2_qk_norm_rope(
                    self.d_q.ptr, self.d_k.ptr, std::ptr::null(),
                    layer.q_norm.ptr, layer.k_norm.ptr,
                    std::ptr::null_mut(), std::ptr::null_mut(),
                    self.d_blk_pos.ptr as *const i32, std::ptr::null(),
                    b, self.n_q, self.n_kv, self.head_dim, 1e-5, 500_000.0, stream,
                );

                spark_launch_dflash2_attn_dlen_slot(
                    self.d_q.ptr, self.k_cache[l_idx].ptr, self.v_cache[l_idx].ptr,
                    self.d_k.ptr, self.d_v.ptr, self.d_attn_out.ptr,
                    self.d_ctx_bounds.ptr as *const i32, self.d_slot_id.ptr as *const i32,
                    b, self.n_q, self.n_kv, self.head_dim, attn_scale, stream,
                );

                layer.o_proj.matmul(self.d_attn_out.ptr, self.d_o_out.ptr, b, stream);
                spark_launch_dflash2_conv(self.d_o_out.ptr, self.d_delta.ptr, layer.attn_conv_base.ptr, self.d_h.ptr, self.d_h.ptr, b, h, 1, stream);

                spark_launch_rms_norm(self.d_h.ptr, layer.post_attn_ln.ptr, self.d_norm.ptr, b, h, 1e-5, 1, stream);
                spark_launch_bf16_gemm(layer.mlp_conv_proj.ptr, self.d_norm.ptr, self.d_delta.ptr, 1664, h, b, stream);
                spark_launch_dflash2_conv(self.d_norm.ptr, self.d_delta.ptr, layer.mlp_conv_base.ptr, std::ptr::null(), self.d_conv_in.ptr, b, h, 0, stream);

                layer.mlp_gu.matmul2(self.d_conv_in.ptr, self.d_mlp_g.ptr, self.d_mlp_u.ptr, b, stream);
                spark_launch_swiglu(self.d_mlp_g.ptr, self.d_mlp_u.ptr, self.d_mlp_act.ptr, b * inter, stream);
                layer.mlp_down.matmul(self.d_mlp_act.ptr, self.d_o_out.ptr, b, stream);
                spark_launch_dflash2_conv(self.d_o_out.ptr, self.d_delta.ptr, layer.mlp_conv_base.ptr, self.d_h.ptr, self.d_h.ptr, b, h, 1, stream);
            }

            // Only run final_norm + lm_head + 1-pass top2_bf16 on the 15 predicted positions [1..b]!
            let h_off = (h as usize) * 2;
            let h_pred = (self.d_h.ptr as *const u8).add(h_off) as *const c_void;
            let n_pred = b - 1;
            spark_launch_rms_norm(h_pred, self.final_norm.ptr, self.d_norm.ptr, n_pred, h, 1e-5, 1, stream);
            lm_head.matmul(self.d_norm.ptr, self.d_logits_bf16.ptr, n_pred, stream);
            spark_launch_top2_bf16_softcap(
                self.d_logits_bf16.ptr,
                self.d_top2_vals.ptr as *mut f32,
                self.d_top2_ids.ptr as *mut u32,
                n_pred,
                lm_head.m,
                output_multiplier,
                softcap,
                stream,
            );
        }
    }

    /// Capture reusable CUDA Graph for fast DFlash2 block drafting (cuts draft latency from ~22 ms -> ~12 ms!).
    pub fn capture_draft_graph(
        &mut self,
        embed: &Nvfp4Linear,
        lm_head: &Nvfp4Linear,
        output_multiplier: f32,
        softcap: f32,
        stream: CudaStream,
    ) {
        if self.graph_draft_fast.is_some() {
            return;
        }
        let b = self.cfg.block_size;
        let blk_toks = vec![self.cfg.mask_token_id; b];
        let blk_pos: Vec<i32> = (1..=(b as i32)).collect();
        let bounds = [0i32; 2];
        unsafe {
            spark_cuda_memcpy_h2d_async(self.d_blk_toks.ptr, blk_toks.as_ptr() as *const c_void, b * 4, stream);
            spark_cuda_memcpy_h2d_async(self.d_blk_pos.ptr, blk_pos.as_ptr() as *const c_void, b * 4, stream);
            spark_cuda_memcpy_h2d_async(self.d_ctx_bounds.ptr, bounds.as_ptr().cast(), size_of_val(&bounds), stream);
        }
        // Warmup outside capture (also allocates GEMM workspaces)
        self.enqueue_draft_fast_body(embed, lm_head, output_multiplier, softcap, stream);
        unsafe { assert_eq!(spark_cuda_stream_sync(stream), 0); }

        unsafe {
            assert_eq!(spark_cuda_graph_begin(stream), 0);
            self.enqueue_draft_fast_body(embed, lm_head, output_multiplier, softcap, stream);
            let mut exec: CudaGraphExec = std::ptr::null_mut();
            assert_eq!(spark_cuda_graph_end_instantiate(stream, &mut exec), 0);
            self.graph_draft_fast = Some(exec);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &self,
        embed: &Nvfp4Linear,
        lm_head: &Nvfp4Linear,
        output_multiplier: f32,
        softcap: f32,
        stream: CudaStream,
        anchor_tok: u32,
        start_pos: usize,
        use_selector: bool,
    ) -> (Vec<u32>, Vec<[f32; 16]>, Vec<[u32; 16]>) {
        self.draft_block_slot(0, embed, lm_head, output_multiplier, softcap, stream, anchor_tok, start_pos, use_selector)
    }

    /// Batched multi-user DFlash2 block drafting: reads ALL 5 layers + 202k-vocab lm_head weights ONCE for C users!
    /// Cuts multi-user draft latency from C * 14.4 ms (230 ms @ C=16) down to ~20 ms total!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_batch_slots(
        &self,
        seq_slots: &[usize],
        anchor_toks: &[u32],
        start_poss: &[usize],
        k_widths: &[usize],
        embed: &Nvfp4Linear,
        lm_head: &Nvfp4Linear,
        output_multiplier: f32,
        softcap: f32,
        stream: CudaStream,
    ) -> Vec<Vec<u32>> {
        let c = seq_slots.len();
        if c == 0 {
            return Vec::new();
        }
        assert!(c <= self.n_slots);
        let b = self.cfg.block_size;
        let tot = c * b;
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let attn_scale = (self.head_dim as f32).powf(-0.5);

        let mut blk_toks = vec![self.cfg.mask_token_id; tot];
        let mut blk_pos = vec![0i32; tot];
        let mut bounds = vec![[0i32; 2]; c];
        let mut slot_ids = vec![0i32; c];
        let mut total_preds = 0usize;
        for u in 0..c {
            blk_toks[u * b] = anchor_toks[u];
            let sp = start_poss[u] as i32;
            for j in 0..b {
                blk_pos[u * b + j] = sp + j as i32;
            }
            bounds[u] = self.residency[seq_slots[u]].attention_bounds(self.sliding_window);
            slot_ids[u] = seq_slots[u] as i32;
            total_preds += k_widths[u].clamp(1, b) - 1;
        }
        assert!(total_preds <= 128);

        let h_bytes = h * 2;
        let d_bytes = 1664 * 2;
        let q_bytes = (self.n_q as usize) * (self.head_dim as usize) * 2;
        let kv_bytes = (self.n_kv as usize) * (self.head_dim as usize) * 2;

        unsafe {
            spark_cuda_memcpy_h2d_async(self.d_blk_toks.ptr, blk_toks.as_ptr() as *const c_void, tot * 4, stream);
            spark_cuda_memcpy_h2d_async(self.d_blk_pos.ptr, blk_pos.as_ptr() as *const c_void, tot * 4, stream);
            spark_cuda_memcpy_h2d_async(self.d_ctx_bounds.ptr, bounds.as_ptr().cast(), size_of_val(bounds.as_slice()), stream);
            spark_cuda_memcpy_h2d_async(self.d_slot_id.ptr, slot_ids.as_ptr() as *const c_void, c * 4, stream);

            spark_launch_nvfp4_embed(
                embed.w.ptr as *const u8, embed.s.ptr as *const c_void, embed.scale2,
                self.d_blk_toks.ptr as *const u32, self.d_h.ptr, tot as i32, h as i32, 0, 1e-5, stream,
            );

            for (l_idx, layer) in self.layers.iter().enumerate() {
                spark_launch_rms_norm(self.d_h.ptr, layer.input_ln.ptr, self.d_norm.ptr, tot as i32, h as i32, 1e-5, 1, stream);
                spark_launch_bf16_gemm(layer.attn_conv_proj.ptr, self.d_norm.ptr, self.d_delta.ptr, 1664, h as i32, tot as i32, stream);
                for u in 0..c {
                    let off_h = u * b * h_bytes;
                    let off_d = u * b * d_bytes;
                    spark_launch_dflash2_conv(
                        (self.d_norm.ptr as *const u8).add(off_h) as *const c_void,
                        (self.d_delta.ptr as *const u8).add(off_d) as *const c_void,
                        layer.attn_conv_base.ptr, std::ptr::null(),
                        (self.d_conv_in.ptr as *mut u8).add(off_h) as *mut c_void,
                        b as i32, h as i32, 0, stream,
                    );
                }

                layer.qkv_proj.matmul3(self.d_conv_in.ptr, self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, tot as i32, stream);

                spark_launch_dflash2_qk_norm_rope(
                    self.d_q.ptr, self.d_k.ptr, std::ptr::null(),
                    layer.q_norm.ptr, layer.k_norm.ptr,
                    std::ptr::null_mut(), std::ptr::null_mut(),
                    self.d_blk_pos.ptr as *const i32, std::ptr::null(),
                    tot as i32, self.n_q, self.n_kv, self.head_dim, 1e-5, 500_000.0, stream,
                );

                for u in 0..c {
                    let off_q = u * b * q_bytes;
                    let off_kv = u * b * kv_bytes;
                    spark_launch_dflash2_attn_dlen_slot(
                        (self.d_q.ptr as *const u8).add(off_q) as *const c_void,
                        self.k_cache[l_idx].ptr, self.v_cache[l_idx].ptr,
                        (self.d_k.ptr as *const u8).add(off_kv) as *const c_void,
                        (self.d_v.ptr as *const u8).add(off_kv) as *const c_void,
                        (self.d_attn_out.ptr as *mut u8).add(off_q) as *mut c_void,
                        (self.d_ctx_bounds.ptr as *const [i32; 2]).add(u).cast(),
                        (self.d_slot_id.ptr as *const i32).add(u),
                        b as i32, self.n_q, self.n_kv, self.head_dim, attn_scale, stream,
                    );
                }

                layer.o_proj.matmul(self.d_attn_out.ptr, self.d_o_out.ptr, tot as i32, stream);
                for u in 0..c {
                    let off_h = u * b * h_bytes;
                    let off_d = u * b * d_bytes;
                    spark_launch_dflash2_conv(
                        (self.d_o_out.ptr as *const u8).add(off_h) as *const c_void,
                        (self.d_delta.ptr as *const u8).add(off_d) as *const c_void,
                        layer.attn_conv_base.ptr,
                        (self.d_h.ptr as *const u8).add(off_h) as *const c_void,
                        (self.d_h.ptr as *mut u8).add(off_h) as *mut c_void,
                        b as i32, h as i32, 1, stream,
                    );
                }

                spark_launch_rms_norm(self.d_h.ptr, layer.post_attn_ln.ptr, self.d_norm.ptr, tot as i32, h as i32, 1e-5, 1, stream);
                spark_launch_bf16_gemm(layer.mlp_conv_proj.ptr, self.d_norm.ptr, self.d_delta.ptr, 1664, h as i32, tot as i32, stream);
                for u in 0..c {
                    let off_h = u * b * h_bytes;
                    let off_d = u * b * d_bytes;
                    spark_launch_dflash2_conv(
                        (self.d_norm.ptr as *const u8).add(off_h) as *const c_void,
                        (self.d_delta.ptr as *const u8).add(off_d) as *const c_void,
                        layer.mlp_conv_base.ptr, std::ptr::null(),
                        (self.d_conv_in.ptr as *mut u8).add(off_h) as *mut c_void,
                        b as i32, h as i32, 0, stream,
                    );
                }

                layer.mlp_gu.matmul2(self.d_conv_in.ptr, self.d_mlp_g.ptr, self.d_mlp_u.ptr, tot as i32, stream);
                spark_launch_swiglu(self.d_mlp_g.ptr, self.d_mlp_u.ptr, self.d_mlp_act.ptr, (tot * inter) as i32, stream);
                layer.mlp_down.matmul(self.d_mlp_act.ptr, self.d_o_out.ptr, tot as i32, stream);
                for u in 0..c {
                    let off_h = u * b * h_bytes;
                    let off_d = u * b * d_bytes;
                    spark_launch_dflash2_conv(
                        (self.d_o_out.ptr as *const u8).add(off_h) as *const c_void,
                        (self.d_delta.ptr as *const u8).add(off_d) as *const c_void,
                        layer.mlp_conv_base.ptr,
                        (self.d_h.ptr as *const u8).add(off_h) as *const c_void,
                        (self.d_h.ptr as *mut u8).add(off_h) as *mut c_void,
                        b as i32, h as i32, 1, stream,
                    );
                }
            }

            // Pack ONLY the needed predicted positions [1..k_widths[u]] per user into d_o_out -> single lm_head pass!
            let mut dst_pos = 0usize;
            for u in 0..c {
                let np = k_widths[u].clamp(1, b) - 1;
                if np > 0 {
                    let src = (self.d_h.ptr as *const u8).add((u * b + 1) * h_bytes) as *const c_void;
                    let dst = (self.d_o_out.ptr as *mut u8).add(dst_pos * h_bytes) as *mut c_void;
                    spark_cuda_memcpy_d2d_async(dst, src, np * h_bytes, stream);
                    dst_pos += np;
                }
            }
            if total_preds > 0 {
                spark_launch_rms_norm(self.d_o_out.ptr, self.final_norm.ptr, self.d_norm.ptr, total_preds as i32, h as i32, 1e-5, 1, stream);
                lm_head.matmul(self.d_norm.ptr, self.d_logits_bf16.ptr, total_preds as i32, stream);
                spark_launch_top2_bf16_softcap(
                    self.d_logits_bf16.ptr,
                    self.d_top2_vals.ptr as *mut f32,
                    self.d_top2_ids.ptr as *mut u32,
                    total_preds as i32,
                    lm_head.m,
                    output_multiplier,
                    softcap,
                    stream,
                );
            }
            let mut t2_ids = vec![0u32; total_preds * 2];
            if total_preds > 0 {
                spark_cuda_memcpy_d2h_async(t2_ids.as_mut_ptr() as *mut c_void, self.d_top2_ids.ptr, total_preds * 8, stream);
            }
            assert_eq!(spark_cuda_stream_sync(stream), 0);

            let mut out = Vec::with_capacity(c);
            let mut cur = 0usize;
            for u in 0..c {
                let kw = k_widths[u].clamp(1, b);
                let mut blk = Vec::with_capacity(kw);
                blk.push(anchor_toks[u]);
                for _ in 1..kw {
                    blk.push(t2_ids[cur * 2]);
                    cur += 1;
                }
                out.push(blk);
            }
            out
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_slot(
        &self,
        seq_slot: usize,
        embed: &Nvfp4Linear,
        lm_head: &Nvfp4Linear,
        output_multiplier: f32,
        softcap: f32,
        stream: CudaStream,
        anchor_tok: u32,
        start_pos: usize,
        use_selector: bool,
    ) -> (Vec<u32>, Vec<[f32; 16]>, Vec<[u32; 16]>) {
        let b = self.cfg.block_size;
        let mut blk_toks = vec![self.cfg.mask_token_id; b];
        blk_toks[0] = anchor_tok;
        let blk_pos: Vec<i32> = (0..b as i32).map(|i| start_pos as i32 + i).collect();
        let bounds = self.residency[seq_slot].attention_bounds(self.sliding_window);
        let slot_i32 = seq_slot as i32;

        unsafe {
            spark_cuda_memcpy_h2d_async(self.d_blk_toks.ptr, blk_toks.as_ptr() as *const c_void, b * 4, stream);
            spark_cuda_memcpy_h2d_async(self.d_blk_pos.ptr, blk_pos.as_ptr() as *const c_void, b * 4, stream);
            // Upload before graph launch: capture only holds the device address.
            spark_cuda_memcpy_h2d_async(self.d_ctx_bounds.ptr, bounds.as_ptr().cast(), size_of_val(&bounds), stream);
            spark_cuda_memcpy_h2d_async(self.d_slot_id.ptr, &slot_i32 as *const i32 as *const c_void, 4, stream);
        }

        // Fast graphed path (returns exact top-2 vals/ids for greedy, UniVer tree, AND Saguaro!)
        if !use_selector {
            unsafe {
                if let Some(exec) = self.graph_draft_fast {
                    assert_eq!(spark_cuda_graph_launch(exec, stream), 0);
                } else {
                    self.enqueue_draft_fast_body(embed, lm_head, output_multiplier, softcap, stream);
                }
                let n_pred = b - 1;
                let mut t2_vals = vec![0.0f32; n_pred * 2];
                let mut t2_ids = vec![0u32; n_pred * 2];
                spark_cuda_memcpy_d2h_async(t2_vals.as_mut_ptr() as *mut c_void, self.d_top2_vals.ptr, n_pred * 8, stream);
                spark_cuda_memcpy_d2h_async(t2_ids.as_mut_ptr() as *mut c_void, self.d_top2_ids.ptr, n_pred * 8, stream);
                assert_eq!(spark_cuda_stream_sync(stream), 0);

                let mut draft = Vec::with_capacity(b);
                draft.push(anchor_tok);
                let mut unary = vec![[-100.0f32; 16]; b];
                let mut ids = vec![[0u32; 16]; b];
                for pos in 1..b {
                    let k = pos - 1;
                    unary[pos][0] = t2_vals[k * 2];
                    unary[pos][1] = t2_vals[k * 2 + 1];
                    ids[pos][0] = t2_ids[k * 2];
                    ids[pos][1] = t2_ids[k * 2 + 1];
                    draft.push(t2_ids[k * 2]);
                }
                return (draft, unary, ids);
            }
        }

        // Full top-16 + bilinear candidate_selector path
        let h = self.cfg.hidden_size as i32;
        let inter = self.cfg.intermediate_size as i32;
        let attn_scale = (self.head_dim as f32).powf(-0.5);
        unsafe {
            spark_launch_nvfp4_embed(
                embed.w.ptr as *const u8, embed.s.ptr as *const c_void, embed.scale2,
                self.d_blk_toks.ptr as *const u32, self.d_h.ptr, b as i32, h, 0, 1e-5, stream,
            );
            for (l_idx, layer) in self.layers.iter().enumerate() {
                spark_launch_rms_norm(self.d_h.ptr, layer.input_ln.ptr, self.d_norm.ptr, b as i32, h, 1e-5, 1, stream);
                spark_launch_bf16_gemm(layer.attn_conv_proj.ptr, self.d_norm.ptr, self.d_delta.ptr, 1664, h, b as i32, stream);
                spark_launch_dflash2_conv(self.d_norm.ptr, self.d_delta.ptr, layer.attn_conv_base.ptr, std::ptr::null(), self.d_conv_in.ptr, b as i32, h, 0, stream);
                layer.qkv_proj.matmul3(self.d_conv_in.ptr, self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, b as i32, stream);
                spark_launch_dflash2_qk_norm_rope(
                    self.d_q.ptr, self.d_k.ptr, std::ptr::null(),
                    layer.q_norm.ptr, layer.k_norm.ptr,
                    std::ptr::null_mut(), std::ptr::null_mut(),
                    self.d_blk_pos.ptr as *const i32, std::ptr::null(),
                    b as i32, self.n_q, self.n_kv, self.head_dim, 1e-5, 500_000.0, stream,
                );
                spark_launch_dflash2_attn_dlen_slot(
                    self.d_q.ptr, self.k_cache[l_idx].ptr, self.v_cache[l_idx].ptr,
                    self.d_k.ptr, self.d_v.ptr, self.d_attn_out.ptr,
                    self.d_ctx_bounds.ptr as *const i32, self.d_slot_id.ptr as *const i32,
                    b as i32, self.n_q, self.n_kv, self.head_dim, attn_scale, stream,
                );
                layer.o_proj.matmul(self.d_attn_out.ptr, self.d_o_out.ptr, b as i32, stream);
                spark_launch_dflash2_conv(self.d_o_out.ptr, self.d_delta.ptr, layer.attn_conv_base.ptr, self.d_h.ptr, self.d_h.ptr, b as i32, h, 1, stream);
                spark_launch_rms_norm(self.d_h.ptr, layer.post_attn_ln.ptr, self.d_norm.ptr, b as i32, h, 1e-5, 1, stream);
                spark_launch_bf16_gemm(layer.mlp_conv_proj.ptr, self.d_norm.ptr, self.d_delta.ptr, 1664, h, b as i32, stream);
                spark_launch_dflash2_conv(self.d_norm.ptr, self.d_delta.ptr, layer.mlp_conv_base.ptr, std::ptr::null(), self.d_conv_in.ptr, b as i32, h, 0, stream);
                layer.mlp_gu.matmul2(self.d_conv_in.ptr, self.d_mlp_g.ptr, self.d_mlp_u.ptr, b as i32, stream);
                spark_launch_swiglu(self.d_mlp_g.ptr, self.d_mlp_u.ptr, self.d_mlp_act.ptr, (b as i32) * inter, stream);
                layer.mlp_down.matmul(self.d_mlp_act.ptr, self.d_o_out.ptr, b as i32, stream);
                spark_launch_dflash2_conv(self.d_o_out.ptr, self.d_delta.ptr, layer.mlp_conv_base.ptr, self.d_h.ptr, self.d_h.ptr, b as i32, h, 1, stream);
            }
            spark_launch_rms_norm(self.d_h.ptr, self.final_norm.ptr, self.d_norm.ptr, b as i32, h, 1e-5, 1, stream);
            spark_launch_bf16_gemm(self.selector_proj.ptr, self.d_norm.ptr, self.d_sel_feat.ptr, 256, h, b as i32, stream);
            lm_head.matmul(self.d_norm.ptr, self.d_logits_bf16.ptr, b as i32, stream);
            spark_launch_softcap_logits(
                self.d_logits_bf16.ptr, self.d_logits_f32.ptr as *mut f32,
                (b * self.vocab_size) as i32, output_multiplier, softcap, stream,
            );
            spark_launch_topk16_f32(
                self.d_logits_f32.ptr as *const f32, self.d_top16_vals.ptr as *mut f32,
                self.d_top16_ids.ptr as *mut u32, b as i32, self.vocab_size as i32, stream,
            );
        }

        let mut raw_vals = vec![0.0f32; b * 16];
        let mut raw_ids = vec![0u32; b * 16];
        let mut raw_feat = vec![0u16; b * 256];
        unsafe {
            spark_cuda_memcpy_d2h_async(raw_vals.as_mut_ptr() as *mut c_void, self.d_top16_vals.ptr, b * 16 * 4, stream);
            spark_cuda_memcpy_d2h_async(raw_ids.as_mut_ptr() as *mut c_void, self.d_top16_ids.ptr, b * 16 * 4, stream);
            spark_cuda_memcpy_d2h_async(raw_feat.as_mut_ptr() as *mut c_void, self.d_sel_feat.ptr, b * 256 * 2, stream);
            assert_eq!(spark_cuda_stream_sync(stream), 0);
        }

        let mut unary = Vec::with_capacity(b);
        let mut ids = Vec::with_capacity(b);
        for i in 0..b {
            let mut v16 = [0.0f32; 16];
            let mut i16 = [0u32; 16];
            v16.copy_from_slice(&raw_vals[i * 16..(i + 1) * 16]);
            i16.copy_from_slice(&raw_ids[i * 16..(i + 1) * 16]);
            unary.push(v16);
            ids.push(i16);
        }

        let mut draft = vec![anchor_tok];
        let rank = self.selector_rank;
        for pos in 1..b {
            let pred = draft[pos - 1] as usize;
            let p_off = pred * rank;
            let f_off = pos * rank;
            let mut coded = [0.0f32; 256];
            for r in 0..rank {
                coded[r] = bf16_to_f32(self.pred_codebook[p_off + r]) * bf16_to_f32(raw_feat[f_off + r]);
            }
            let mut best_score = f32::NEG_INFINITY;
            let mut best_tok = ids[pos][0];
            for k in 0..16 {
                let cand = ids[pos][k] as usize;
                let s_off = cand * rank;
                let mut dot = 0.0f32;
                for r in 0..rank {
                    dot += bf16_to_f32(self.succ_codebook[s_off + r]) * coded[r];
                }
                let score = unary[pos][k] + dot;
                if score > best_score {
                    best_score = score;
                    best_tok = cand as u32;
                }
            }
            draft.push(best_tok);
        }

        (draft, unary, ids)
    }

    pub fn draft_block_from_target(
        &self,
        target: &MuseGlimmerRunner,
        anchor_tok: u32,
        start_pos: usize,
        use_selector: bool,
    ) -> (Vec<u32>, Vec<[f32; 16]>, Vec<[u32; 16]>) {
        self.draft_block(
            &target.embed,
            &target.lm_head,
            target.cfg.output_multiplier,
            target.cfg.final_logit_softcap,
            target.stream,
            anchor_tok,
            start_pos,
            use_selector,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::DraftResidency;

    #[test]
    fn shorter_prefix_does_not_read_unprojected_rows() {
        let mut slot = DraftResidency::default();
        slot.record(1024, 3072);
        slot.record(3072, 3088);
        slot.truncate(2047);
        slot.record(2047, 2048);
        assert_eq!(slot.attention_bounds(2048), [1024, 2048]);
    }

    #[test]
    fn intact_prefix_preserves_attention_window() {
        let mut slot = DraftResidency::default();
        slot.record(1024, 3072);
        slot.record(3072, 3088);
        slot.truncate(3071);
        slot.record(3071, 3072);
        assert_eq!(slot.attention_bounds(2048), [1024, 3072]);
        slot.record(3072, 3073);
        assert_eq!(slot.attention_bounds(2048), [1025, 3073]);
    }

    #[test]
    fn rewind_does_not_restore_overwritten_ring_rows() {
        let mut slot = DraftResidency::default();
        slot.record(0, 2048);
        slot.record(2048, 4200);
        slot.truncate(2143);
        slot.record(2143, 2144);
        assert_eq!(slot.attention_bounds(2048), [104, 2144]);
        slot.truncate(97);
        slot.record(97, 98);
        assert_eq!(slot.attention_bounds(2048), [97, 98]);
    }

    #[test]
    fn tentative_rows_can_be_used_then_rejected_without_resurrection() {
        let mut slot = DraftResidency::default();
        slot.record(1024, 2048);
        slot.record(2048, 2064);
        assert_eq!(slot.attention_bounds(2048), [1024, 2064]);
        slot.truncate(2051);
        assert_eq!(slot.attention_bounds(2048), [1024, 2051]);
        slot.truncate(2064);
        assert_eq!(slot.attention_bounds(2048), [1024, 2051]);
        slot.record(2051, 2067);
        assert_eq!(slot.attention_bounds(2048), [1024, 2067]);
    }

    #[test]
    fn next_request_never_inherits_residency_of_previous_request() {
        let mut slot = DraftResidency::default();
        slot.record(0, 1264);
        slot.truncate(0);
        assert_eq!(slot.attention_bounds(2048), [0, 0]);
        slot.record(1200, 1264);
        assert_eq!(slot.attention_bounds(2048), [1200, 1264]);
        slot.record(1280, 1281);
        assert_eq!(slot.attention_bounds(2048), [1280, 1281]);
    }
}

impl Drop for DFlash2Runner {
    fn drop(&mut self) {
        if let Some(exec) = self.graph_draft_fast {
            unsafe { spark_cuda_graph_destroy(exec); }
        }
    }
}
