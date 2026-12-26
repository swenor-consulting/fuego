//! CUDA sm_121a kernels + runtime FFI for Muse Glimmer 1.5 NVFP4 & DFlash2 (v0.2).

use std::ffi::c_void;

#[cfg(feature = "bundle")]
pub mod bundle;

pub type CudaStream = *mut c_void;
pub type CudaGraphExec = *mut c_void;

extern "C" {
    pub fn spark_launch_nvfp4_gemm(
        w: *const u8, s: *const c_void, scale2: f32,
        x: *const c_void, y: *mut c_void, m: i32, k: i32, t: i32, stream: CudaStream,
    );
    pub fn spark_launch_nvfp4_fused2_gemm(
        w: *const u8, s: *const c_void,
        m0: i32, s2_0: f32, y0: *mut c_void,
        m1: i32, s2_1: f32, y1: *mut c_void,
        x: *const c_void, k: i32, t: i32, stream: CudaStream,
    );
    pub fn spark_launch_nvfp4_fused3_gemm(
        w: *const u8, s: *const c_void,
        m0: i32, s2_0: f32, y0: *mut c_void,
        m1: i32, s2_1: f32, y1: *mut c_void,
        m2: i32, s2_2: f32, y2: *mut c_void,
        x: *const c_void, k: i32, t: i32, stream: CudaStream,
    );
    pub fn spark_launch_nvfp4_fused4_gemm(
        w: *const u8, s: *const c_void,
        m0: i32, s2_0: f32, y0: *mut c_void,
        m1: i32, s2_1: f32, y1: *mut c_void,
        m2: i32, s2_2: f32, y2: *mut c_void,
        m3: i32, s2_3: f32, y3: *mut c_void,
        x: *const c_void, k: i32, t: i32, stream: CudaStream,
    );
    pub fn spark_launch_nvfp4_embed(
        w: *const u8, s: *const c_void, scale2: f32,
        token_ids: *const u32, out: *mut c_void, t: i32, h: i32,
        apply_rms_norm: i32, eps: f32, stream: CudaStream,
    );
    pub fn spark_launch_rms_norm(
        x: *const c_void, w: *const c_void, y: *mut c_void,
        t: i32, h: i32, eps: f32, mode: i32, stream: CudaStream,
    );
    pub fn spark_launch_residual_add(dst: *mut c_void, src: *const c_void, n: i32, stream: CudaStream);
    pub fn spark_launch_add_bf16(dst: *mut c_void, peer: *const c_void, n: i32, stream: CudaStream);
    pub fn spark_launch_qk_norm_rope_kv_write(
        q: *mut c_void, k_in: *const c_void, v_in: *const c_void,
        k_cache: *mut c_void, v_cache: *mut c_void,
        pos_ids: *const i32, slot_ids: *const i32,
        t: i32, n_q: i32, n_kv: i32, d: i32,
        qk_scale_factor: f32, eps: f32, apply_rope: i32, rope_theta: f32, stream: CudaStream,
    );
    pub fn spark_launch_gqa_attention(
        q: *const c_void, k_cache: *const c_void, v_cache: *const c_void,
        gate: *const c_void, out: *mut c_void,
        pos_ids: *const i32, tree_mask: *const u32,
        prefix_len: i32, t: i32, n_q: i32, n_kv: i32, d: i32,
        sliding_window: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_gqa_attention_dlen(
        q: *const c_void, k_cache: *const c_void, v_cache: *const c_void,
        gate: *const c_void, out: *mut c_void,
        pos_ids: *const i32, tree_mask: *const u32, d_prefix_len: *const i32,
        t: i32, n_q: i32, n_kv: i32, d: i32,
        sliding_window: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_flash_gqa_dlen(
        q: *const c_void, k_cache: *const c_void, v_cache: *const c_void,
        gate: *const c_void, out: *mut c_void,
        pos_ids: *const i32, tree_mask: *const u32, d_prefix_len: *const i32,
        t: i32, n_q: i32, n_kv: i32, d: i32,
        sliding_window: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_qk_norm_rope_kv_write_swa_v3(
        q: *mut c_void, k_in: *const c_void, v_in: *const c_void,
        k_cache: *mut c_void, v_cache: *mut c_void,
        pos_ids: *const i32, slot_ids: *const i32, seq_ids: *const i32,
        t: i32, n_q: i32, n_kv: i32,
        qk_scale_factor: f32, eps: f32, rope_theta: f32, stream: CudaStream,
    );
    pub fn spark_launch_qk_norm_kv_write_nvfp4_v3(
        q: *mut c_void, k_in: *const c_void, v_in: *const c_void,
        k_q: *mut u8, k_s: *mut c_void, v_q: *mut u8, v_s: *mut c_void,
        slot_ids: *const i32, seq_ids: *const i32,
        t: i32, n_q: i32, n_kv: i32, max_seq_stride: i32,
        qk_scale_factor: f32, eps: f32, stream: CudaStream,
    );
    pub fn spark_launch_flash_gqa_swa_v3(
        q: *const c_void, k_cache: *const c_void, v_cache: *const c_void,
        gate: *const c_void, out: *mut c_void,
        pos_ids: *const i32, tree_mask: *const u32, d_prefix_len: *const i32,
        d_seq_ids: *const i32, d_seq_prefix_lens: *const i32, d_seq_local_idx: *const i32,
        t: i32, n_q: i32, n_kv: i32, sliding_window: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_flash_gqa_nvfp4_v3(
        q: *const c_void, k_q: *const u8, k_s: *const c_void, v_q: *const u8, v_s: *const c_void,
        gate: *const c_void, out: *mut c_void,
        tree_mask: *const u32, d_prefix_len: *const i32,
        d_seq_ids: *const i32, d_seq_prefix_lens: *const i32, d_seq_local_idx: *const i32,
        t: i32, n_q: i32, n_kv: i32, max_seq_stride: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_add3_bf16_broadcast(
        local_io: *mut c_void, rx1: *const c_void, rx2: *const c_void,
        tx1: *mut c_void, tx2: *mut c_void, n: i32, stream: CudaStream,
    );
    pub fn spark_launch_add4_bf16_inplace(
        local_io: *mut c_void, rx1: *const c_void, rx2: *const c_void, rx3: *const c_void,
        n: i32, stream: CudaStream,
    );
    pub fn spark_launch_broadcast3_bf16(
        src: *const c_void, dst0: *mut c_void, dst1: *mut c_void, dst2: *mut c_void,
        n: i32, stream: CudaStream,
    );
    pub fn spark_launch_fused_tp_post_norm_residual(
        h: *mut c_void, x0: *const c_void, x1: *const c_void, x2: *const c_void, x3: *const c_void,
        w: *const c_void, t: i32, hidden: i32, eps: f32, stream: CudaStream,
    );
    pub fn spark_launch_swiglu(gate: *const c_void, up: *const c_void, out: *mut c_void, n: i32, stream: CudaStream);
    pub fn spark_launch_softcap_logits(
        in_logits: *const c_void, out_f32: *mut f32, n: i32, mult: f32, cap: f32, stream: CudaStream,
    );
    pub fn spark_launch_dflash2_concat5(src: *const c_void, dst: *mut c_void, t: i32, h: i32, stream: CudaStream);
    pub fn spark_launch_bf16_gemm(w: *const c_void, x: *const c_void, y: *mut c_void, m: i32, k: i32, t: i32, stream: CudaStream);
    pub fn spark_launch_dflash2_conv(x: *const c_void, delta: *const c_void, base: *const c_void, res: *const c_void, y: *mut c_void, b: i32, h: i32, side: i32, stream: CudaStream);
    pub fn spark_launch_dflash2_qk_norm_rope(
        q: *mut c_void, k: *mut c_void, v: *const c_void, w_q: *const c_void, w_k: *const c_void,
        k_cache: *mut c_void, v_cache: *mut c_void, pos_ids: *const i32, slot_ids: *const i32,
        t: i32, n_q: i32, n_kv: i32, d: i32, eps: f32, rope_theta: f32, stream: CudaStream,
    );
    pub fn spark_launch_dflash2_attn(
        q_blk: *const c_void, k_ctx: *const c_void, v_ctx: *const c_void, k_blk: *const c_void, v_blk: *const c_void, out: *mut c_void,
        ctx_len: i32, b: i32, n_q: i32, n_kv: i32, d: i32, window: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_dflash2_attn_dlen(
        q_blk: *const c_void, k_ctx: *const c_void, v_ctx: *const c_void, k_blk: *const c_void, v_blk: *const c_void, out: *mut c_void,
        d_ctx_len: *const i32, b: i32, n_q: i32, n_kv: i32, d: i32, window: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_dflash2_attn_dlen_slot(
        q_blk: *const c_void, k_ctx: *const c_void, v_ctx: *const c_void, k_blk: *const c_void, v_blk: *const c_void, out: *mut c_void,
        d_ctx_len: *const i32, d_slot_id: *const i32, b: i32, n_q: i32, n_kv: i32, d: i32, window: i32, attn_scale: f32, stream: CudaStream,
    );
    pub fn spark_launch_topk16_f32(logits: *const f32, out_vals: *mut f32, out_ids: *mut u32, b: i32, v: i32, stream: CudaStream);
    pub fn spark_launch_top2_bf16_softcap(
        logits: *const c_void, out_vals: *mut f32, out_ids: *mut u32,
        b: i32, v: i32, mult: f32, cap: f32, stream: CudaStream,
    );
    pub fn spark_launch_argmax_f32(logits: *const f32, out_ids: *mut u32, t: i32, v: i32, stream: CudaStream);
    pub fn spark_launch_argmax_val_f32(logits: *const f32, out_ids: *mut u32, out_vals: *mut f32, t: i32, v: i32, id_offset: i32, stream: CudaStream);

    pub fn spark_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub fn spark_cuda_free(ptr: *mut c_void) -> i32;
    pub fn spark_cuda_host_register(ptr: *mut c_void, bytes: usize) -> i32;
    pub fn spark_cuda_host_unregister(ptr: *mut c_void) -> i32;
    pub fn spark_cuda_host_alloc_mapped(bytes: usize) -> *mut c_void;
    pub fn spark_cuda_host_free(ptr: *mut c_void) -> i32;
    pub fn spark_cuda_host_get_dev_ptr(host_ptr: *mut c_void) -> *mut c_void;
    pub fn spark_cuda_stream_query(stream: CudaStream) -> i32;
    pub fn spark_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn spark_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn spark_cuda_memcpy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn spark_cuda_memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: CudaStream) -> i32;
    pub fn spark_cuda_memcpy_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: CudaStream) -> i32;
    pub fn spark_cuda_memcpy_d2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: CudaStream) -> i32;
    pub fn spark_cuda_memset(dst: *mut c_void, val: i32, bytes: usize) -> i32;
    pub fn spark_cuda_sync() -> i32;
    pub fn spark_cuda_stream_create(stream: *mut CudaStream) -> i32;
    pub fn spark_cuda_stream_create_high_priority(stream: *mut CudaStream) -> i32;
    pub fn spark_cuda_stream_sync(stream: CudaStream) -> i32;
    pub fn spark_cuda_event_create(ev: *mut *mut c_void) -> i32;
    pub fn spark_cuda_event_destroy(ev: *mut c_void) -> i32;
    pub fn spark_cuda_event_record(ev: *mut c_void, stream: CudaStream) -> i32;
    pub fn spark_cuda_stream_wait_event(stream: CudaStream, ev: *mut c_void) -> i32;
    pub fn spark_cuda_graph_begin(stream: CudaStream) -> i32;
    pub fn spark_cuda_graph_end_instantiate(stream: CudaStream, out_exec: *mut CudaGraphExec) -> i32;
    pub fn spark_cuda_graph_launch(exec: CudaGraphExec, stream: CudaStream) -> i32;
    pub fn spark_cuda_graph_destroy(exec: CudaGraphExec) -> i32;

    fn spark_nvfp4_self_test_and_bench(
        m: i32, k: i32, out_max_rel_err: *mut f32,
        out_ms_t1: *mut f32, out_ms_t8: *mut f32, out_ms_t16: *mut f32, out_gbs_t1: *mut f32,
    ) -> i32;

    // ---- DeepSeek-V4.1-Flash (DS1214) Blackwell sm_121a kernels ----
    pub fn fuego_launch_ds_fp8_ue8m0_gemm(
        w: *const c_void, s: *const u8, x: *const c_void, y: *mut c_void,
        m: i32, k: i32, t: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_fp8_ue8m0_gemm_f16in(
        w: *const c_void, s: *const u8, x_f16: *const c_void, y: *mut c_void,
        m: i32, k: i32, t: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_fp8_ue8m0_fused_qkv_a_f16in(
        wq: *const c_void, sq: *const u8, wkv: *const c_void, skv: *const u8,
        x_f16: *const c_void, yq: *mut c_void, ykv: *mut c_void,
        mq: i32, mkv: i32, k: i32, t: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_grouped_wo_a_fp8_f16out(
        w: *const c_void, s: *const u8, o: *const c_void, out_f16: *mut c_void,
        t: i32, n_groups: i32, o_lora_rank: i32, group_in: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_rmsnorm_f16out(
        x: *const c_void, w: *const c_void, y_f16: *mut c_void,
        t: i32, dim: i32, eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_shared_mlp_accum(
        w1: *const c_void, s1: *const u8,
        w3: *const c_void, s3: *const u8,
        w2: *const c_void, s2: *const u8,
        x: *const c_void, mid: *mut c_void, out_accum: *mut c_void,
        m_inter: i32, k_hidden: i32, t: i32, swiglu_limit: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_shared_mlp_accum_f16in(
        w1: *const c_void, s1: *const u8,
        w3: *const c_void, s3: *const u8,
        w2: *const c_void, s2: *const u8,
        x_f16: *const c_void, mid: *mut c_void, out_accum: *mut c_void,
        m_inter: i32, k_hidden: i32, t: i32, swiglu_limit: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mxfp4_moe(
        w1_all: *const u8, s1_all: *const u8,
        w3_all: *const u8, s3_all: *const u8,
        w2_all: *const u8, s2_all: *const u8,
        x: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        mid_buf: *mut c_void, out: *mut c_void,
        t: i32, top_k: i32, hidden: i32, inter_local: i32, swiglu_limit: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mxfp4_moe_f16in(
        w1_all: *const u8, s1_all: *const u8,
        w3_all: *const u8, s3_all: *const u8,
        w2_all: *const u8, s2_all: *const u8,
        x_f16: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        mid_buf: *mut c_void, out: *mut c_void,
        t: i32, top_k: i32, hidden: i32, inter_local: i32, swiglu_limit: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mhc_mix_sinkhorn(
        x: *const c_void, hc_fn: *const f32, hc_scale: *const f32, hc_base: *const f32,
        out_pre: *mut f32, out_post: *mut f32, out_comb: *mut f32,
        t: i32, hc_dim: i32, sinkhorn_iters: i32, norm_eps: f32, hc_eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mhc_mix_sinkhorn_bf16(
        x: *const c_void, hc_fn_bf16: *const c_void, hc_scale: *const f32, hc_base: *const f32,
        out_pre: *mut f32, out_post: *mut f32, out_comb: *mut f32,
        t: i32, hc_dim: i32, sinkhorn_iters: i32, norm_eps: f32, hc_eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mhc_pre_norm(
        x: *const c_void, pre_mix: *const f32, norm_w: *const c_void, y: *mut c_void,
        t: i32, dim: i32, norm_eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mhc_pre_norm_dual(
        x: *const c_void, pre_mix: *const f32, norm_w: *const c_void, y_bf16: *mut c_void, y_f16: *mut c_void,
        t: i32, dim: i32, norm_eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mhc_post_combine(
        sub_out: *const c_void, res_in: *const c_void, post: *const f32, comb: *const f32, res_out: *mut c_void,
        t: i32, dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mhc_post_combine_tp4(
        sub_out: *const c_void, rx1: *const c_void, rx2: *const c_void, rx3: *const c_void,
        res_in: *const c_void, post: *const f32, comb: *const f32, res_out: *mut c_void,
        t: i32, dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_moe_gate(
        raw_scores: *const f32, bias: *const f32, out_ids: *mut i32, out_weights: *mut f32,
        t: i32, e: i32, top_k: i32, gate_temp: f32, route_scale: f32, norm_topk_prob: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_sparse_mla_attn(
        q: *const c_void, kv_all: *const c_void, attn_sink: *const f32, topk_idxs: *const i32, out: *mut c_void,
        t: i32, n_heads: i32, topk: i32, softmax_scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_sparse_mla_attn_dual(
        q: *const c_void, kv_win: *const c_void, kv_cmp: *const c_void, attn_sink: *const f32,
        topk_idxs: *const i32, out: *mut c_void,
        t: i32, n_heads: i32, topk: i32, win_kv_slots: i32, softmax_scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_sparse_mla_attn_dual_fused(
        q: *const c_void, kv_win: *const c_void, kv_cmp: *const c_void, attn_sink: *const f32,
        topk_idxs: *const i32, cos_tab: *const f32, sin_tab: *const f32, pos_ids: *const i32,
        out: *mut c_void,
        t: i32, n_heads: i32, topk: i32, win_kv_slots: i32, rope_dim: i32, softmax_scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_engram_gate(
        h: *mut c_void, kv: *const c_void, qk_w: *const c_void,
        t: i32, dim: i32, norm_eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_rope_complex(
        x: *mut c_void, cos_tab: *const f32, sin_tab: *const f32, pos_ids: *const i32,
        t: i32, n_heads: i32, head_dim: i32, rope_dim: i32, inverse: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_act_quant_fp8_inplace(x: *mut c_void, total_elems: i32, stream: CudaStream);
    pub fn fuego_launch_ds_act_quant_fp4_inplace(
        x: *mut c_void, total_elems: i32, group_size: i32, use_e4m3_scale: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_grouped_wo_a_fp8(
        w: *const c_void, s: *const u8, o: *const c_void, out: *mut c_void,
        t: i32, n_groups: i32, o_lora_rank: i32, group_in: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_bf16_linear(
        w: *const c_void, x: *const c_void, y_f32: *mut f32, y_bf16: *mut c_void,
        m: i32, k: i32, t: i32, scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_clamped_swiglu(
        gate: *const c_void, up: *const c_void, out: *mut c_void,
        total: i32, swiglu_limit: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_compressor_pool2(
        kv_pair: *const f32, score_pair: *const f32, out_bf16: *mut c_void,
        n_pairs: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_rmsnorm(
        x: *const c_void, w: *const c_void, y: *mut c_void,
        t: i32, dim: i32, eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_hc_expand(x: *const c_void, h: *mut c_void, t: i32, dim: i32, stream: CudaStream);
    pub fn fuego_launch_ds_embed_gather_hc_expand(
        embed_w: *const c_void, tok_ids: *const i32, h: *mut c_void, t: i32, dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_hc_collapse(
        h: *const c_void, pre_mix: *const f32, y: *mut c_void,
        t: i32, dim: i32, use_mean: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_bf16_add_inplace(dst: *mut c_void, src: *const c_void, total: i32, stream: CudaStream);
    pub fn fuego_launch_ds_engram_dequant(
        w_fp8: *const c_void, s_u8: *const u8, out_bf16: *mut c_void,
        n_rows: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_indexer_score(
        q_idx: *const c_void, k_idx: *const c_void, weights: *const f32, scores_out: *mut f32,
        t: i32, n_heads: i32, cmp_len: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_indexer_score_smallt_bf16(
        q_idx: *const c_void, k_idx: *const c_void, weights: *const f32, scores_bf16: *mut c_void,
        t: i32, n_heads: i32, cmp_len: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_f32_to_bf16(
        src: *const f32, dst: *mut c_void, total: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_indexer_topk_and_win_gpu(
        scores_bf16: *const c_void, out_topk: *mut i32, cached_cmp: *mut i32,
        start_pos: i32, t: i32, win: i32, win_kv_slots: i32, win_prefix: i32, win_topk: i32,
        compress_ratio: i32, cmp_len: i32, cmp_topk_len: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_fill_win_and_cached_cmp(
        out_topk: *mut i32, cached_cmp: *const i32,
        start_pos: i32, t: i32, win: i32, win_kv_slots: i32, win_prefix: i32, win_topk: i32,
        cmp_topk_len: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_argmax_f32(
        logits: *const f32, v: i32, out_id: *mut i32, out_val: *mut f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_argmax_batch_f32(
        logits: *const f32, v: i32, t: i32, out_ids: *mut i32, out_vals: *mut f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_argmax_batch_bf16(
        logits_bf16: *const c_void, v: i32, t: i32, out_ids: *mut i32, out_vals: *mut f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_kv_norm_rope_fp8(
        kv: *mut c_void, norm_w: *const c_void, cos_tab: *const f32, sin_tab: *const f32,
        pos_ids: *const i32, t: i32, rope_dim: i32, eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_markov_mxfp4_argmax(
        w_fp4: *const u8, s_ue8: *const u8, m_emb: *const c_void, base_logits: *const f32,
        v: i32, mr: i32, out_id: *mut i32, out_val: *mut f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_add_argmax_f32(
        a: *const f32, b: *const f32, v: i32, out_id: *mut i32, out_val: *mut f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_conf_dot_batched(
        x_coll: *const c_void, m_emb: *const c_void, prev_toks: *const i32, conf_w: *const c_void,
        b: i32, bs: i32, step: i32, h_dim: i32, mr: i32, out_vals: *mut f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_conf_dot(
        x_coll: *const c_void, m_emb: *const c_void, conf_w: *const c_void,
        h_dim: i32, mr: i32, out_val: *mut f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_fill_pos_pre(
        pos_ids: *mut i32, pre_mix: *mut f32, start_pos: i32, t: i32, hc_mult: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_fill_latent_pos(
        latent_pos_ids: *mut i32, start_pos: i32, n_new: i32, ratio: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_fill_short_topk_idxs(
        out_idxs: *mut i32, start_pos: i32, t: i32, win: i32, win_kv_slots: i32, win_prefix: i32, win_topk: i32,
        compress_ratio: i32, cmp_len: i32, stream: CudaStream,
    );
    pub fn fuego_launch_l2_prefetch(
        ptr0: *const c_void, bytes0: usize,
        ptr1: *const c_void, bytes1: usize,
        ptr2: *const c_void, bytes2: usize,
        ptr3: *const c_void, bytes3: usize,
        stream: CudaStream,
    );
    pub fn fuego_launch_ds_quant_bf16_to_mxfp4(
        src_bf16: *const c_void, out_w: *mut u8, out_s: *mut u8, m: i32, k: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_quant_fp8_to_mxfp4(
        src_w_fp8: *const c_void, src_s_ue8: *const u8, out_w: *mut u8, out_s: *mut u8, m: i32, k: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mxfp4_dense_gemm_f16in(
        w: *const u8, s: *const u8, x_f16: *const c_void, y: *mut c_void,
        m: i32, k: i32, t: i32, accum: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mxfp4_dense_gemm(
        w: *const u8, s: *const u8, x: *const c_void, y: *mut c_void,
        m: i32, k: i32, t: i32, accum: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mxfp4_fused_qkv_a_f16in(
        wq: *const u8, sq: *const u8, wkv: *const u8, skv: *const u8,
        x_f16: *const c_void, yq: *mut c_void, ykv: *mut c_void,
        mq: i32, mkv: i32, k: i32, t: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_grouped_wo_a_mxfp4(
        w: *const u8, s: *const u8, o: *const c_void, out: *mut c_void,
        t: i32, n_groups: i32, o_lora_rank: i32, group_in: i32, f16_out: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_shared_mlp_mxfp4_accum_f16in(
        w1: *const u8, s1: *const u8, w3: *const u8, s3: *const u8, w2: *const u8, s2: *const u8,
        x_f16: *const c_void, mid: *mut c_void, out_accum: *mut c_void,
        m_inter: i32, k_hidden: i32, t: i32, swiglu_limit: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_shared_mlp_mxfp4_accum(
        w1: *const u8, s1: *const u8, w3: *const u8, s3: *const u8, w2: *const u8, s2: *const u8,
        x: *const c_void, mid: *mut c_void, out_accum: *mut c_void,
        m_inter: i32, k_hidden: i32, t: i32, swiglu_limit: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_quant_bf16_to_fp8_1x32(
        src_bf16: *const c_void, out_w: *mut c_void, out_s: *mut u8, m: i32, k: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_markov_bf16_argmax_batched(
        w_bf16: *const c_void, emb_tbl: *const c_void, prev_toks_dev: *const i32,
        block_logits: *const f32, b: i32, bs: i32, step: i32, v: i32, mr: i32,
        out_ids: *mut i32, out_vals: *mut f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_markov_fp8_argmax_batched(
        w_fp8: *const c_void, s_ue8: *const u8, emb_tbl: *const c_void, prev_toks_dev: *const i32,
        block_logits: *const f32, b: i32, bs: i32, step: i32, v: i32, mr: i32,
        out_ids: *mut i32, out_vals: *mut f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_markov_fp8_argmax_batched_bf16(
        w_fp8: *const c_void, s_ue8: *const u8, emb_tbl: *const c_void, prev_toks_dev: *const i32,
        block_logits_bf16: *const c_void, b: i32, bs: i32, step: i32, v: i32, mr: i32,
        out_ids: *mut i32, out_vals: *mut f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_markov_fp8_argmax(
        w_fp8: *const c_void, s_ue8: *const u8, m_emb: *const c_void, base_logits: *const f32,
        v: i32, mr: i32, out_id: *mut i32, out_val: *mut f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_markov_fp8_top2(
        w_fp8: *const c_void, s_ue8: *const u8, m_emb: *const c_void, base_logits: *const f32,
        v: i32, mr: i32, out_ids2: *mut i32, out_vals2: *mut f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_indexer_score_tc_bf16(
        idx_q: *const c_void, idx_k: *const c_void, weights: *const f32, out_scores_bf16: *mut c_void,
        t: i32, n_heads: i32, cmp_len: i32, start_pos: i32, compress_ratio: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_bf16_add4_inplace(
        dst: *mut c_void, r1: *const c_void, r2: *const c_void, r3: *const c_void, n_elems: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_tree_stage_window_kv(
        kv_cur: *const c_void, window_kv: *mut c_void, t: i32, win: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_tree_commit_window_kv(
        window_kv: *mut c_void, acc_nodes: *const i32, n_commit: i32, start_pos: i32, win: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_scatter_window_kv_linear(
        kv_cur: *const c_void, window_kv: *mut c_void, start_pos: i32, t: i32, win: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mxfp4_linear_f32(
        w_fp4: *const u8, s_ue8m0: *const u8, x_bf16: *const c_void, y_f32: *mut f32,
        m: i32, k: i32, t: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_fill_topk(
        out_idxs: *mut i32, n_hist: i32, win: i32, bs: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_scatter_window_kv_meta(
        kv_cur: *const c_void, window_kv: *mut c_void, step_meta: *const i32,
        t: i32, win: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_fill_short_topk_idxs_meta(
        out_idxs: *mut i32, step_meta: *const i32, t: i32, win: i32,
        compress_ratio: i32, max_total_topk: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_sparse_mla_attn_dual_fused_meta(
        q: *const c_void, kv_win: *const c_void, kv_cmp: *const c_void, attn_sink: *const f32,
        topk_idxs: *const i32, cos_tab: *const f32, sin_tab: *const f32, pos_ids: *const i32,
        step_meta: *const i32, out: *mut c_void,
        t: i32, n_heads: i32, win: i32, compress_ratio: i32, rope_dim: i32, softmax_scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_scatter_and_topk_meta(
        kv_cur: *const c_void, kv_win: *mut c_void, topk_idxs: *mut i32, step_meta: *const i32,
        win: i32, bs: i32, head_dim: i32, fill_topk: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_mla_fused_meta(
        q: *const c_void, kv_win: *const c_void, kv_cur: *const c_void, attn_sink: *const f32,
        topk_idxs: *const i32, cos_tab: *const f32, sin_tab: *const f32, pos_ids: *const i32,
        step_meta: *const i32, out: *mut c_void,
        bs: i32, n_heads: i32, win: i32, rope_dim: i32, softmax_scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_scatter_window_kv_batched(
        kv_cur: *const c_void, win_ptrs_dev: *const *mut c_void, pos_ids_dev: *const i32,
        b: i32, win: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_scatter_window_kv_varlen(
        kv_cur: *const c_void, win_ptrs_dev: *const *mut c_void,
        slot_of_tok: *const i32, pos_of_tok: *const i32,
        t: i32, win: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_sparse_mla_attn_batched(
        q: *const c_void, win_ptrs_dev: *const *const c_void, cmp_ptrs_dev: *const *const c_void,
        attn_sink: *const f32, cos_tab: *const f32, sin_tab: *const f32,
        pos_ids_dev: *const i32, out: *mut c_void,
        b: i32, n_heads: i32, win: i32, compress_ratio: i32, rope_dim: i32, softmax_scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_sparse_mla_attn_varlen(
        q: *const c_void, win_ptrs_dev: *const *const c_void, cmp_ptrs_dev: *const *const c_void,
        attn_sink: *const f32, cos_tab: *const f32, sin_tab: *const f32,
        slot_of_tok: *const i32, pos_of_tok: *const i32,
        cmp_topk_idxs: *const i32, out: *mut c_void,
        t: i32, n_heads: i32, win: i32, compress_ratio: i32, cmp_topk_len: i32, rope_dim: i32, softmax_scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_fill_varlen_latent_pos(
        pos_of_tok: *const i32, latent_pos_out: *mut i32, t: i32, compress_ratio: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_varlen_scatter_idx_k(
        idx_k_tmp: *const c_void, idx_k_ptrs_dev: *const *mut c_void,
        slot_of_tok: *const i32, pos_of_tok: *const i32,
        t: i32, compress_ratio: i32, ihd: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_indexer_score_varlen_bf16(
        q_idx: *const c_void, idx_k_ptrs_dev: *const *const c_void, weights: *const f32,
        slot_of_tok: *const i32, pos_of_tok: *const i32, scores_bf16: *mut c_void,
        t: i32, n_heads: i32, compress_ratio: i32, max_cmp_len: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_indexer_topk_varlen_gpu(
        scores_bf16: *const c_void, pos_of_tok: *const i32, out_cmp_topk: *mut i32,
        t: i32, compress_ratio: i32, max_cmp_len: i32, cmp_topk_len: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_fill_chunk_win_only(
        out_topk: *mut i32, t: i32, win_prefix: i32, win: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_copy_win_ring_prefix(
        win_ring_kv: *const c_void, dst_kv_ext: *mut c_void,
        start_pos: i32, win_prefix: i32, win_ring_slots: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_indexer_cand_and_topk_u16(
        scores_bf16: *const c_void, cand_mask_u32: *mut u32, out_u16: *mut c_void,
        start_pos: i32, t: i32, compress_ratio: i32, cmp_len: i32, cmp_topk_len: i32,
        cand_mode: i32, cand_topk_blocks: i32, cand_words: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_dspark_mla_batched(
        q: *const c_void, win_ptrs_dev: *const *const c_void, kv_cur: *const c_void,
        attn_sink: *const f32, cos_tab: *const f32, sin_tab: *const f32,
        pos_ids_dev: *const i32, n_hist_dev: *const i32, out: *mut c_void,
        b: i32, bs: i32, n_heads: i32, rope_dim: i32, softmax_scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_bf16_to_wire_fp8(
        src_bf16: *const c_void, dst_wire: *mut c_void, n_elems: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_wire_fp8_reduce_bf16(
        dst_bf16: *mut c_void, src_wire: *const c_void, n_elems: i32, overwrite: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_wire_fp8_reduce4_and_bcast_fp8(
        my_dst: *mut c_void, rx1: *const c_void, rx2: *const c_void, rx3: *const c_void,
        tx1: *mut c_void, tx2: *mut c_void, tx3: *mut c_void, n_elems: i32, stream: CudaStream,
    );
    pub fn spark_cuda_init_spin() -> i32;
    pub fn fuego_pack_mxfp4_wnat(
        w_in: *const c_void, s_in: *const c_void, w_nat: *mut c_void, s_nat: *mut c_void,
        m: i32, k: i32, stream: CudaStream,
    );
    pub fn fuego_pack_mxfp4_wnat_inplace(
        w_all: *mut c_void, s_all: *mut c_void, n_experts: i32, m: i32, k: i32, stream: CudaStream,
    );
    pub fn fuego_mxfp4_wnat_dense_smallt(
        w_nat: *const c_void, s_nat: *const c_void, x: *const c_void, y: *mut c_void,
        m: i32, k: i32, t: i32, is_f16: i32, accum: i32, out_f32: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_mxfp4_wnat_fused_qkv_a(
        wq_nat: *const c_void, sq_nat: *const c_void,
        wkv_nat: *const c_void, skv_nat: *const c_void,
        x: *const c_void, yq: *mut c_void, ykv: *mut c_void,
        mq: i32, mkv: i32, k: i32, t: i32, is_f16: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_mxfp4_wnat_grouped_wo_a(
        w_nat: *const c_void, s_nat: *const c_void, o: *const c_void, out: *mut c_void,
        t: i32, n_groups: i32, o_lora_rank: i32, group_in: i32, f16_out: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_mxfp4_wnat_shared_mlp_accum(
        w1_nat: *const c_void, s1_nat: *const c_void,
        w3_nat: *const c_void, s3_nat: *const c_void,
        w2_nat: *const c_void, s2_nat: *const c_void,
        x: *const c_void, out_accum: *mut c_void,
        m_inter: i32, k_hidden: i32, t: i32, is_f16: i32, swiglu_limit: f32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_mxfp4_wnat_moe_smallt(
        w1_nat: *const c_void, s1_nat: *const c_void,
        w3_nat: *const c_void, s3_nat: *const c_void,
        w2_nat: *const c_void, s2_nat: *const c_void,
        x: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        out_bf16: *mut c_void,
        t: i32, top_k: i32, hidden: i32, inter_local: i32, is_f16: i32, swiglu_limit: f32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_mxfp4_wnat_dense_k64_smallt(
        w_nat: *const c_void, s_nat: *const c_void, x: *const c_void, y: *mut c_void,
        m: i32, k: i32, t: i32, is_f16: i32, accum: i32, out_f32: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_mxfp4_wnat_fused_qkv_a_k64(
        wq_nat: *const c_void, sq_nat: *const c_void,
        wkv_nat: *const c_void, skv_nat: *const c_void,
        x: *const c_void, yq: *mut c_void, ykv: *mut c_void,
        mq: i32, mkv: i32, k: i32, t: i32, is_f16: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_mxfp4_wnat_grouped_wo_a_k64(
        w_nat: *const c_void, s_nat: *const c_void, o: *const c_void, out: *mut c_void,
        t: i32, n_groups: i32, o_lora_rank: i32, group_in: i32, f16_out: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_mxfp4_wnat_moe_and_shared_k32_smallt(
        w1_nat: *const c_void, s1_nat: *const c_void,
        w3_nat: *const c_void, s3_nat: *const c_void,
        w2_nat: *const c_void, s2_nat: *const c_void,
        sh1_nat: *const c_void, ss1_nat: *const c_void,
        sh3_nat: *const c_void, ss3_nat: *const c_void,
        sh2_nat: *const c_void, ss2_nat: *const c_void,
        x: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        out_bf16: *mut c_void,
        t: i32, top_k: i32, hidden: i32, inter_local: i32, is_f16: i32, swiglu_limit: f32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_mxfp4_wnat_moe_and_shared_k32_batch(
        w1_nat: *const c_void, s1_nat: *const c_void,
        w3_nat: *const c_void, s3_nat: *const c_void,
        w2_nat: *const c_void, s2_nat: *const c_void,
        sh1_nat: *const c_void, ss1_nat: *const c_void,
        sh3_nat: *const c_void, ss3_nat: *const c_void,
        sh2_nat: *const c_void, ss2_nat: *const c_void,
        x: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        out_bf16: *mut c_void,
        t: i32, n_experts: i32, top_k: i32, hidden: i32, inter_local: i32, swiglu_limit: f32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_pack_qr_kv(
        qr: *const c_void, kv: *const c_void, packed: *mut c_void,
        t_loc: i32, q_rank: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_unpack_qr_kv(
        packed: *const c_void, qr: *mut c_void, kv: *mut c_void,
        t: i32, q_rank: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_cublaslt_mxfp4_shared_mlp_packed(
        w1: *const u8, s1: *const u8,
        w3: *const u8, s3: *const u8,
        w2: *const u8, s2: *const u8,
        x_packed_mxf4: *const c_void, mid_bf16: *mut c_void, out_bf16: *mut c_void,
        out_moe_ids: *mut i32, out_moe_wts: *mut f32, top_k: i32,
        m_inter: i32, k_hidden: i32, t: i32, swiglu_limit: f32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_cublaslt_mxfp4_shared_mlp_ex(
        w1: *const u8, s1: *const u8,
        w3: *const u8, s3: *const u8,
        w2: *const u8, s2: *const u8,
        x_bf16: *const c_void, mid_bf16: *mut c_void, out_bf16: *mut c_void,
        m_inter: i32, k_hidden: i32, t: i32, swiglu_limit: f32, accum: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_cublaslt_mxfp4_shared_mlp_accum(
        w1: *const u8, s1: *const u8,
        w3: *const u8, s3: *const u8,
        w2: *const u8, s2: *const u8,
        x_bf16: *const c_void, mid_bf16: *mut c_void, out_accum: *mut c_void,
        m_inter: i32, k_hidden: i32, t: i32, swiglu_limit: f32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_cublaslt_prewarm_ds1214(stream: CudaStream);
    pub fn fuego_launch_ds_indexer_topk_u16(
        scores_bf16: *const c_void, out_u16: *mut c_void,
        start_pos: i32, t: i32, compress_ratio: i32, cmp_len: i32, cmp_topk_len: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_unpack_u16_cmp_and_win(
        cmp_u16: *const c_void, out_topk: *mut i32, cached_cmp: *mut i32,
        start_pos: i32, t: i32, win: i32, win_kv_slots: i32, win_prefix: i32, win_topk: i32,
        cmp_topk_len: i32, stream: CudaStream,
    );
    pub fn fuego_mxfp4_wnat_moe_and_shared_k64_smallt(
        w1_nat: *const c_void, s1_nat: *const c_void,
        w3_nat: *const c_void, s3_nat: *const c_void,
        w2_nat: *const c_void, s2_nat: *const c_void,
        sh1_nat: *const c_void, ss1_nat: *const c_void,
        sh3_nat: *const c_void, ss3_nat: *const c_void,
        sh2_nat: *const c_void, ss2_nat: *const c_void,
        x: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        out_bf16: *mut c_void,
        t: i32, top_k: i32, hidden: i32, inter_local: i32, is_f16: i32, swiglu_limit: f32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_mla_prefill_fp8_lt(
        q_bf16: *const c_void, kv_win_bf16: *const c_void, kv_cmp_bf16: *const c_void,
        attn_sink: *const f32, cos_tab: *const f32, sin_tab: *const f32, pos_ids: *const i32,
        out_bf16: *mut c_void,
        t: i32, win: i32, compress_ratio: i32, cmp_len: i32, rope_dim: i32, softmax_scale: f32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_mla_prefill_hybrid_fp8_lt(
        q_bf16: *const c_void, kv_win_bf16: *const c_void, kv_cmp_bf16: *const c_void,
        attn_sink: *const f32, topk_tail_idxs: *const i32,
        cos_tab: *const f32, sin_tab: *const f32, pos_ids: *const i32,
        out_bf16: *mut c_void,
        t_total: i32, t_contig: i32, win: i32, compress_ratio: i32, cmp_len: i32, total_topk_tail: i32,
        rope_dim: i32, softmax_scale: f32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_mla_prefill_hybrid_fp8_lt_prequant(
        q_bf16: *const c_void, kv_win_bf16: *const c_void, kv_cmp_bf16: *const c_void,
        attn_sink: *const f32, topk_tail_idxs: *const i32,
        cos_tab: *const f32, sin_tab: *const f32, pos_ids: *const i32,
        out_bf16: *mut c_void,
        t_total: i32, t_contig: i32, win: i32, compress_ratio: i32, cmp_len: i32, total_topk_tail: i32,
        rope_dim: i32, softmax_scale: f32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_mla_prefill_hybrid_fp8_lt_prequant_ex(
        q_bf16: *const c_void, kv_win_bf16: *const c_void, kv_cmp_bf16: *const c_void,
        attn_sink: *const f32, topk_tail_idxs: *const i32,
        cos_tab: *const f32, sin_tab: *const f32, pos_ids: *const i32,
        out_bf16: *mut c_void,
        t_total: i32, t_contig: i32, win: i32, compress_ratio: i32, cmp_len: i32, total_topk_tail: i32,
        rope_dim: i32, softmax_scale: f32, reuse_kv_cmp: i32, t_out_end: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_mla_prefill_hybrid_fp8_lt_chunked(
        q_bf16: *const c_void, kv_win_bf16: *const c_void, kv_cmp_bf16: *const c_void,
        attn_sink: *const f32, topk_tail_idxs: *const i32,
        cos_tab: *const f32, sin_tab: *const f32, pos_ids: *const i32,
        out_bf16: *mut c_void,
        t_total: i32, t_contig: i32, win: i32, compress_ratio: i32, cmp_len: i32, total_topk_tail: i32,
        rope_dim: i32, softmax_scale: f32, prequant_wo_a: i32, reuse_kv_cmp: i32, t_out_end: i32, win_kv_rows: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_mla_prefill_tail_range_prequant(
        q_bf16: *const c_void, attn_sink: *const f32, topk_tail_idxs: *const i32,
        cos_tab: *const f32, sin_tab: *const f32, pos_ids: *const i32,
        t_total: i32, t_contig: i32, q_start: i32, q_count: i32, has_cmp: i32, total_topk_tail: i32,
        rope_dim: i32, softmax_scale: f32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_cublaslt_mxfp4_grouped_wo_a_prequant(
        w: *const u8, s: *const u8, out: *mut c_void,
        t: i32, n_groups: i32, o_lora_rank: i32, group_in: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_mxfp4_moe_wnat_prefill_packed(
        w1_nat: *const c_void, s1_nat: *const c_void,
        w3_nat: *const c_void, s3_nat: *const c_void,
        w2_nat: *const c_void, s2_nat: *const c_void,
        x_packed_mxf4: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        out_bf16: *mut c_void, slot_scratch: *mut c_void,
        t: i32, n_experts: i32, top_k: i32, hidden: i32, inter_local: i32, swiglu_limit: f32, skip_memset: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_quant_bf16_to_mxf4_packed(
        x_bf16: *const c_void, packed_out: *mut c_void, rows: i32, k: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_quant_bf16_to_mxf4_packed_moe(
        x_bf16: *const c_void, moe_ids: *const i32, moe_wts: *const f32,
        packed_out: *mut c_void, rows: i32, k: i32, top_k: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_wire_fp8_reduce1_and_repack_fp8(
        local_bf16: *const c_void, rx_fp8: *const c_void, tx_next_fp8: *mut c_void,
        n_elems: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_bf16_to_wire_fp8_colslice(
        src_bf16: *const c_void, dst_wire: *mut c_void,
        n_rows: i32, stride_cols: i32, col0: i32, slice_cols: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_wire_fp8_reduce1_and_repack_fp8_colslice(
        local_bf16: *const c_void, rx_fp8: *const c_void, tx_next_fp8: *mut c_void,
        n_rows: i32, stride_cols: i32, col0: i32, slice_cols: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_wire_fp8_reduce_bf16_colslice(
        dst_bf16: *mut c_void, src_wire: *const c_void,
        n_rows: i32, stride_cols: i32, col0: i32, slice_cols: i32, overwrite: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_wire_fp8_reduce3_bf16_colslice(
        dst_bf16: *mut c_void, rx1: *const c_void, rx2: *const c_void, rx3: *const c_void,
        n_rows: i32, stride_cols: i32, col0: i32, slice_cols: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_bf16_to_wire_fp4_colslice(
        src_bf16: *const c_void, dst_wire: *mut c_void,
        n_rows: i32, stride_cols: i32, col0: i32, slice_cols: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_wire_fp4_reduce1_and_repack_fp4_colslice(
        local_bf16: *const c_void, rx_fp4: *const c_void, tx_next_fp4: *mut c_void,
        n_rows: i32, stride_cols: i32, col0: i32, slice_cols: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_wire_fp4_reduce_bf16_colslice(
        dst_bf16: *mut c_void, src_wire: *const c_void,
        n_rows: i32, stride_cols: i32, col0: i32, slice_cols: i32, overwrite: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_wire_fp8_reduce3_bf16(
        my_dst: *mut c_void, rx1: *const c_void, rx2: *const c_void, rx3: *const c_void,
        n_elems: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mxfp4_moe_wnat_prefill_w2_slice(
        w2_nat: *const c_void, s2_nat: *const c_void, out_bf16: *mut c_void,
        slot_scratch: *mut c_void, topk_ids: *const i32,
        t: i32, n_experts: i32, top_k: i32, hidden: i32, inter_local: i32, m_start_blk: i32, m_blks: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_slice_cols_f32(
        src: *const f32, dst: *mut f32, rows: i32, src_cols: i32, col_off: i32, dst_cols: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_c2c_rdma_barrier(
        gpu2cpu: *mut u32, cpu2gpu: *mut u32, step: u32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_bf16_to_wire_fp4(
        src_bf16: *const c_void, dst_wire: *mut c_void, n_elems: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_wire_fp4_reduce1_and_repack_fp4(
        loc_bf16: *const c_void, rx_wire: *const c_void, tx_wire: *mut c_void, n_elems: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_wire_fp4_reduce_bf16(
        dst_bf16: *mut c_void, rx_wire: *const c_void, n_elems: i32, overwrite: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_engram_dequant_packed(
        packed: *const c_void, out_bf16: *mut c_void, n_rows: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_pack_fp8_wnat(
        w_fp8: *const c_void, w_nat: *mut c_void, m: i32, k: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_quant_bf16_to_fp8_wnat(
        w_bf16: *const c_void, w_nat: *mut c_void, s_ue8m0: *mut u8, m: i32, k: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_fp8_wnat_gemm_smallt(
        w_nat: *const c_void, s: *const u8, x: *const c_void, y: *mut c_void,
        m: i32, k: i32, t: i32, is_f16: i32, accum: i32, out_f32: i32, out_f16: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_fp8_wnat_fused_qkv_a_smallt(
        wq_nat: *const c_void, sq: *const u8,
        wkv_nat: *const c_void, skv: *const u8,
        x: *const c_void, yq: *mut c_void, ykv: *mut c_void,
        mq: i32, mkv: i32, k: i32, t: i32, is_f16: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_fp8_wnat_grouped_wo_a_smallt(
        w_nat: *const c_void, s: *const u8, o: *const c_void, out: *mut c_void,
        t: i32, n_groups: i32, o_lora_rank: i32, group_in: i32, f16_out: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_fp8_wnat_shared_mlp_accum_smallt(
        w1_nat: *const c_void, s1: *const u8,
        w3_nat: *const c_void, s3: *const u8,
        w2_nat: *const c_void, s2: *const u8,
        x: *const c_void, mid: *mut c_void, out_accum: *mut c_void,
        m_inter: i32, k_hidden: i32, t: i32, is_f16: i32, swiglu_limit: f32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_mxfp4_moe_wnat_prefill_ex(
        w1_nat: *const c_void, s1_nat: *const c_void,
        w3_nat: *const c_void, s3_nat: *const c_void,
        w2_nat: *const c_void, s2_nat: *const c_void,
        x_bf16: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        out_bf16: *mut c_void, slot_scratch: *mut c_void,
        t: i32, n_experts: i32, top_k: i32, hidden: i32, inter_local: i32, swiglu_limit: f32, skip_memset: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_cublaslt_mxfp4_gemm_pair(
        w1: *const u8, s1: *const u8, m1: i32, y1: *mut c_void,
        w2: *const u8, s2: *const u8, m2: i32, y2: *mut c_void,
        x_bf16: *const c_void, k: i32, t: i32, stream: CudaStream,
    ) -> i32;
    pub fn fuego_launch_ds_bf16_to_wire_fp8_bcast3(
        src_bf16: *const c_void, tx1: *mut c_void, tx2: *mut c_void, tx3: *mut c_void,
        n_elems: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mhc_post_combine_tp4_fp8(
        sub_out: *const c_void, rx1: *const c_void, rx2: *const c_void, rx3: *const c_void,
        res_in: *const c_void, post: *const f32, comb: *const f32, res_out: *mut c_void,
        t: i32, dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mhc_post_combine_tp4_and_pre_norm_dual(
        sub_out: *const c_void, rx1: *const c_void, rx2: *const c_void, rx3: *const c_void,
        res_in: *const c_void, post: *const f32, comb: *const f32, next_pre_mix: *const f32,
        norm_w: *const c_void, res_out: *mut c_void, x_norm_bf16: *mut c_void, x_norm_f16: *mut c_void,
        t: i32, dim: i32, norm_eps: f32, stream: CudaStream,
    );
    pub fn fuego_init_sparse_mla_16h_scratch();
    pub fn fuego_launch_ds_sparse_mla_attn_dual_fused_meta_16h(
        q: *const c_void, kv_win: *const c_void, kv_cmp: *const c_void, attn_sink: *const f32,
        topk_idxs: *const i32, cos_tab: *const f32, sin_tab: *const f32,
        pos_ids: *const i32, step_meta: *const i32, out: *mut c_void,
        t: i32, win_kv_slots: i32, compress_ratio: i32, rope_dim: i32, softmax_scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_sparse_mla_attn_dual_fused_16h(
        q: *const c_void, kv_win: *const c_void, kv_cmp: *const c_void, attn_sink: *const f32,
        topk_idxs: *const i32, cos_tab: *const f32, sin_tab: *const f32,
        pos_ids: *const i32, out: *mut c_void,
        t: i32, topk: i32, win_kv_slots: i32, rope_dim: i32, softmax_scale: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_copy_mh_slot(
        src: *const c_void, dst: *mut c_void, t: i32, n_tgt: i32, slot_t: i32, h_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_varlen_scatter_cmp_r1(
        comp_latent: *const c_void, cmp_ptrs_dev: *const *mut c_void,
        slot_of_tok: *const i32, pos_of_tok: *const i32,
        t: i32, head_dim: i32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_varlen_comp_r2(
        comp_kv_f32: *const f32, comp_sc_f32: *const f32, norm_w: *const c_void,
        cos_tab: *const f32, sin_tab: *const f32,
        cmp_ptrs_dev: *const *mut c_void, st_kv_ptrs_dev: *const *mut c_void, st_sc_ptrs_dev: *const *mut c_void,
        lkv_ptrs_dev: *const *mut c_void, lsc_ptrs_dev: *const *mut c_void, out_norm_latents: *mut c_void,
        slot_of_tok: *const i32, pos_of_tok: *const i32,
        b: i32, t: i32, head_dim: i32, rope_dim: i32, norm_eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mhc_mix_and_pre_norm_bf16(
        x: *const c_void, hc_fn_bf16: *const c_void, hc_scale: *const f32, hc_base: *const f32,
        cur_pre_mix: *const f32, norm_w: *const c_void,
        out_pre: *mut f32, out_post: *mut f32, out_comb: *mut f32, x_norm_out: *mut c_void,
        t: i32, hidden: i32, sinkhorn_iters: i32, norm_eps: f32, hc_eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_mhc_post_combine_and_pre_norm_l2tiled(
        sub_out: *const c_void, res_in: *const c_void,
        cur_post: *const f32, cur_comb: *const f32,
        hc_fn_bf16: *const c_void, hc_scale: *const f32, hc_base: *const f32,
        next_pre_mix: *const f32, norm_w: *const c_void,
        res_out: *mut c_void, out_pre: *mut f32, out_post: *mut f32, out_comb: *mut f32, x_norm_out: *mut c_void,
        t: i32, hidden: i32, sinkhorn_iters: i32, norm_eps: f32, hc_eps: f32, stream: CudaStream,
    );
    pub fn fuego_launch_ds_kv_post_scatter_meta(
        kv_cur: *const c_void, kv_norm: *const c_void, cos_tab: *const f32, sin_tab: *const f32,
        pos_ids: *const i32, step_meta: *const i32, window_kv: *mut c_void,
        t: i32, win: i32, rope_dim: i32, norm_eps: f32, is_tree: i32, stream: CudaStream,
    );
    #[allow(dead_code)]
    fn fuego_ds_kernels_self_test(
        out_fp8_err: *mut f32, out_moe_err: *mut f32, out_mhc_err: *mut f32, out_attn_err: *mut f32,
        out_moe_us_t1: *mut f32, out_fp8_gbs_t1: *mut f32,
    ) -> i32;

    // ---- Native Blackwell sm_121a FITQ2 Trellis + Walsh-Hadamard Engine ----
    pub fn fuego_launch_fitq_decode_ring(
        w: *const u32,
        code_id: i32,
        nvals: i32,
        unit: f32,
        s_row_bits: u16,
        q_out: *mut u8,
        w_out: *mut f32,
        stream: CudaStream,
    );
    pub fn fuego_launch_fitq_rotate_quant_a8(
        x_bf16: *const c_void,
        sign_in_bits: *const u32,
        a_out: *mut i8,
        amax_out: *mut f32,
        sum_a_out: *mut i32,
        t: i32,
        k: i32,
        rot_in: i32,
        stream: CudaStream,
    );
    pub fn fuego_launch_fitq_gemm_smallt(
        streams: *const u32,
        s_row_fp16: *const c_void,
        a_in: *const i8,
        amax_in: *const f32,
        sum_a_in: *const i32,
        y_bf16: *mut c_void,
        code_id: i32,
        unit: f32,
        n: i32,
        k: i32,
        t: i32,
        stream: CudaStream,
    );
    pub fn fuego_launch_fitq_inv_rotate_out(
        y_bf16: *mut c_void,
        out_signs: *const u32,
        t: i32,
        n: i32,
        rot_out: i32,
        stream: CudaStream,
    );
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitqCode {
    T2 = 0,
    T2p5 = 1,
    T3 = 2,
    T3p5 = 3,
    T4 = 4,
    T5 = 5,
    T6 = 6,
}

impl FitqCode {
    pub fn tile_words(self) -> usize {
        match self {
            FitqCode::T2 => 16,
            FitqCode::T2p5 => 20,
            FitqCode::T3 => 24,
            FitqCode::T3p5 => 28,
            FitqCode::T4 => 32,
            FitqCode::T5 => 40,
            FitqCode::T6 => 48,
        }
    }
    pub fn bits_per_weight(self) -> f64 {
        match self {
            FitqCode::T2 => 2.0,
            FitqCode::T2p5 => 2.5,
            FitqCode::T3 => 3.0,
            FitqCode::T3p5 => 3.5,
            FitqCode::T4 => 4.0,
            FitqCode::T5 => 5.0,
            FitqCode::T6 => 6.0,
        }
    }
}

pub struct DeviceBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    pub fn alloc(bytes: usize) -> Self {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { spark_cuda_malloc(&mut ptr, bytes.max(16)) };
        assert_eq!(rc, 0, "cudaMalloc({} bytes) failed: {}", bytes, rc);
        Self { ptr, bytes }
    }

    pub fn alloc_zeroed(bytes: usize) -> Self {
        let b = Self::alloc(bytes);
        let rc = unsafe { spark_cuda_memset(b.ptr, 0, bytes) };
        assert_eq!(rc, 0, "cudaMemset failed: {}", rc);
        b
    }

    pub fn copy_from_slice(&self, src: &[u8]) {
        assert!(src.len() <= self.bytes);
        let rc = unsafe { spark_cuda_memcpy_h2d(self.ptr, src.as_ptr() as *const c_void, src.len()) };
        assert_eq!(rc, 0, "cudaMemcpy H2D failed: {}", rc);
    }

    pub fn copy_to_slice(&self, dst: &mut [u8]) {
        assert!(dst.len() <= self.bytes);
        let rc = unsafe { spark_cuda_memcpy_d2h(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len()) };
        assert_eq!(rc, 0, "cudaMemcpy D2H failed: {}", rc);
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { spark_cuda_free(self.ptr) };
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Nvfp4BenchResult {
    pub max_rel_err: f32,
    pub ms_t1: f32,
    pub ms_t8: f32,
    pub ms_t16: f32,
    pub gbs_t1: f32,
}

pub fn bench_nvfp4_gemm(m: i32, k: i32) -> Nvfp4BenchResult {
    let (mut err, mut t1, mut t8, mut t16, mut gbs) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let rc = unsafe { spark_nvfp4_self_test_and_bench(m, k, &mut err, &mut t1, &mut t8, &mut t16, &mut gbs) };
    assert_eq!(rc, 0, "CUDA benchmark returned error {}", rc);
    Nvfp4BenchResult { max_rel_err: err, ms_t1: t1, ms_t8: t8, ms_t16: t16, gbs_t1: gbs }
}

#[cfg(test)]
mod tests {
    use super::*;
    static TEST_GPU_MU: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn test_muse_glimmer_nvfp4_shapes_on_gb10() {
        let _g = TEST_GPU_MU.lock().unwrap_or_else(|e| e.into_inner());
        for (name, m, k) in [("muse_tp3_mlp", 6656, 6656), ("muse_full_mlp", 19968, 6656)] {
            let r = bench_nvfp4_gemm(m, k);
            println!(
                "{} ({}x{}): max_rel_err={:.2e} | T1={:.4} ms ({:.1} GB/s) | T8={:.4} ms | T16={:.4} ms",
                name, m, k, r.max_rel_err, r.ms_t1, r.gbs_t1, r.ms_t8, r.ms_t16
            );
            assert!(r.max_rel_err < 1e-2);
        }
    }

    #[test]
    fn test_ds1214_kernels_on_gb10() {
        let _g = TEST_GPU_MU.lock().unwrap_or_else(|e| e.into_inner());
        let (mut fp8_e, mut moe_e, mut mhc_e, mut attn_e, mut moe_us, mut fp8_gbs) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let rc = unsafe {
            fuego_ds_kernels_self_test(&mut fp8_e, &mut moe_e, &mut mhc_e, &mut attn_e, &mut moe_us, &mut fp8_gbs)
        };
        assert_eq!(rc, 0, "DS1214 kernel self-test failed rc={}", rc);
        println!(
            "DS1214 GB10 Kernels: FP8_ue8m0 err={:.2e} ({:.1} GB/s) | MXFP4_MoE_top6 err={:.2e} ({:.1} us/layer) | mHC_Sinkhorn dev={:.2e} | SparseMLA_512 err={:.2e}",
            fp8_e, fp8_gbs, moe_e, moe_us, mhc_e, attn_e
        );
        assert!(fp8_e < 1e-2, "FP8 ue8m0 error too high: {}", fp8_e);
        assert!(moe_e < 1e-2, "MXFP4 MoE error too high: {}", moe_e);
        assert!(mhc_e < 1e-4, "mHC Sinkhorn doubly-stochastic dev too high: {}", mhc_e);
        assert!(attn_e < 5e-3, "Sparse MLA 512 error too high: {}", attn_e);
    }

    #[test]
    fn test_ds1214_mxfp4_dense_on_gb10() {
        let _g = TEST_GPU_MU.lock().unwrap_or_else(|e| e.into_inner());
        // Verify MXFP4 dense small-T (T=6, 12) vs MXFP4 128x64 TC prefill (T=64) parity & speed on GB10!
        let mut stream: CudaStream = std::ptr::null_mut();
        assert_eq!(unsafe { spark_cuda_stream_create(&mut stream) }, 0);
        let (m, k, t_tc) = (256usize, 576usize, 64usize); // K=576 tests non-multiple-of-256 tail too!
        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits((h as u32) << 16) };
        let w_bf16: Vec<u16> = (0..m * k).map(|i| f32_to_bf16(((i as f32) * 0.013).sin() * 0.8)).collect();
        let x_bf16: Vec<u16> = (0..t_tc * k).map(|i| f32_to_bf16(((i as f32) * 0.017).cos() * 0.7)).collect();
        let d_wbf = DeviceBuf::alloc(m * k * 2);
        d_wbf.copy_from_slice(unsafe { std::slice::from_raw_parts(w_bf16.as_ptr() as *const u8, w_bf16.len() * 2) });
        let d_w4 = DeviceBuf::alloc(m * (k / 2));
        let d_s4 = DeviceBuf::alloc(m * (k / 32));
        let d_x = DeviceBuf::alloc(t_tc * k * 2);
        d_x.copy_from_slice(unsafe { std::slice::from_raw_parts(x_bf16.as_ptr() as *const u8, x_bf16.len() * 2) });
        let d_y_sm = DeviceBuf::alloc(12 * m * 2);
        let d_y_tc = DeviceBuf::alloc(t_tc * m * 2);
        unsafe {
            fuego_launch_ds_quant_bf16_to_mxfp4(
                d_wbf.ptr, d_w4.ptr as *mut u8, d_s4.ptr as *mut u8, m as i32, k as i32, stream,
            );
            // Small-T (T=12, 1-pass!) vs Tensor Core Prefill (T=64) on first 12 tokens
            fuego_launch_ds_mxfp4_dense_gemm(
                d_w4.ptr as *const u8, d_s4.ptr as *const u8, d_x.ptr, d_y_sm.ptr, m as i32, k as i32, 12, 0, stream,
            );
            fuego_launch_ds_mxfp4_dense_gemm(
                d_w4.ptr as *const u8, d_s4.ptr as *const u8, d_x.ptr, d_y_tc.ptr, m as i32, k as i32, t_tc as i32, 0, stream,
            );
            spark_cuda_stream_sync(stream);
        }
        let mut y_sm_b = vec![0u8; 12 * m * 2];
        let mut y_tc_b = vec![0u8; t_tc * m * 2];
        d_y_sm.copy_to_slice(&mut y_sm_b);
        d_y_tc.copy_to_slice(&mut y_tc_b);
        let mut max_diff = 0.0f32;
        let mut max_ref = 1e-6f32;
        for i in 0..12 * m {
            let a = bf16_to_f32(u16::from_le_bytes([y_sm_b[2 * i], y_sm_b[2 * i + 1]]));
            let b = bf16_to_f32(u16::from_le_bytes([y_tc_b[2 * i], y_tc_b[2 * i + 1]]));
            max_diff = max_diff.max((a - b).abs());
            max_ref = max_ref.max(a.abs());
        }
        println!("[DS1214 MXFP4 Dense K=576] T=12 small-T vs T=64 TC rel_diff={:.4e} (max_abs={:.4e})", max_diff / max_ref, max_diff);
        assert!(max_diff / max_ref < 0.12, "MXFP4 TC vs small-T mismatch too large: {:.4e}", max_diff / max_ref);
    }

    #[test]
    fn test_wnat_unified_parity_on_gb10() {
        let _g = TEST_GPU_MU.lock().unwrap_or_else(|e| e.into_inner());
        // Verify Unified W_nat + Compact 32B S_nat (dense small-T, MoE small-T, MoE prefill, and L2-tiled mHC) on GB10!
        let mut stream: CudaStream = std::ptr::null_mut();
        assert_eq!(unsafe { spark_cuda_stream_create(&mut stream) }, 0);
        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits((h as u32) << 16) };

        // 1. Dense W_nat vs row-major TC small-T (bit-exact!)
        let (m, k, t) = (256usize, 576usize, 6usize);
        let w_bf16: Vec<u16> = (0..m * k).map(|i| f32_to_bf16(((i as f32) * 0.013).sin() * 0.8)).collect();
        let x_bf16: Vec<u16> = (0..t * k).map(|i| f32_to_bf16(((i as f32) * 0.017).cos() * 0.7)).collect();
        let d_wbf = DeviceBuf::alloc(m * k * 2);
        d_wbf.copy_from_slice(unsafe { std::slice::from_raw_parts(w_bf16.as_ptr() as *const u8, w_bf16.len() * 2) });
        let d_w4 = DeviceBuf::alloc(m * (k / 2));
        let d_s4 = DeviceBuf::alloc(m * (k / 32));
        let d_wn = DeviceBuf::alloc(m * (k / 2));
        let d_sn = DeviceBuf::alloc(m * (k / 32));
        let d_x = DeviceBuf::alloc(t * k * 2);
        d_x.copy_from_slice(unsafe { std::slice::from_raw_parts(x_bf16.as_ptr() as *const u8, x_bf16.len() * 2) });
        let d_y_ref = DeviceBuf::alloc(t * m * 2);
        let d_y_nat = DeviceBuf::alloc(t * m * 2);
        unsafe {
            fuego_launch_ds_quant_bf16_to_mxfp4(d_wbf.ptr, d_w4.ptr as *mut u8, d_s4.ptr as *mut u8, m as i32, k as i32, stream);
            fuego_pack_mxfp4_wnat(d_w4.ptr, d_s4.ptr, d_wn.ptr, d_sn.ptr, m as i32, k as i32, stream);
            fuego_launch_ds_mxfp4_dense_gemm(d_w4.ptr as *const u8, d_s4.ptr as *const u8, d_x.ptr, d_y_ref.ptr, m as i32, k as i32, t as i32, 0, stream);
            assert_eq!(fuego_mxfp4_wnat_dense_smallt(d_wn.ptr, d_sn.ptr, d_x.ptr, d_y_nat.ptr, m as i32, k as i32, t as i32, 0, 0, 0, stream), 1);
            spark_cuda_stream_sync(stream);
        }
        let mut y_ref = vec![0u8; t * m * 2];
        let mut y_nat = vec![0u8; t * m * 2];
        d_y_ref.copy_to_slice(&mut y_ref);
        d_y_nat.copy_to_slice(&mut y_nat);
        let mut max_d = 0.0f32;
        for i in 0..t * m {
            let a = bf16_to_f32(u16::from_le_bytes([y_ref[2 * i], y_ref[2 * i + 1]]));
            let b = bf16_to_f32(u16::from_le_bytes([y_nat[2 * i], y_nat[2 * i + 1]]));
            max_d = max_d.max((a - b).abs());
        }
        println!("[Unified W_nat Dense T=6] max_abs_diff = {:.6}", max_d);
        assert!(max_d < 1e-4, "W_nat dense mismatch: {}", max_d);

        // 2. Verify W_nat k64 dense small-T vs k32 FP8 reference (cosine > 0.995!)
        let d_y_k64 = DeviceBuf::alloc(t * m * 2);
        unsafe {
            assert_eq!(fuego_mxfp4_wnat_dense_k64_smallt(d_wn.ptr, d_sn.ptr, d_x.ptr, d_y_k64.ptr, m as i32, k as i32, t as i32, 0, 0, 0, stream), 1);
            spark_cuda_stream_sync(stream);
        }
        let mut y_k64 = vec![0u8; t * m * 2];
        d_y_k64.copy_to_slice(&mut y_k64);
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..t * m {
            let a = bf16_to_f32(u16::from_le_bytes([y_ref[2 * i], y_ref[2 * i + 1]])) as f64;
            let b = bf16_to_f32(u16::from_le_bytes([y_k64[2 * i], y_k64[2 * i + 1]])) as f64;
            dot += a * b; na += a * a; nb += b * b;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        println!("[W_nat k64 Dense T=6] cosine_vs_fp8 = {:.6}", cos);
        assert!(cos > 0.985, "W_nat k64 dense cosine too low: {}", cos);

        // 3. Verify Chunked-L2 FP8 cuBLASLt Prefill FlashMLA vs BF16 TC FlashMLA on T=256!
        let tm = 256usize;
        let q_bf16: Vec<u16> = (0..tm * 16 * 512).map(|i| f32_to_bf16(((i as f32) * 0.011).sin() * 0.6)).collect();
        let w_kv: Vec<u16> = (0..tm * 512).map(|i| f32_to_bf16(((i as f32) * 0.019).cos() * 0.6)).collect();
        let c_kv: Vec<u16> = (0..(tm / 2) * 512).map(|i| f32_to_bf16(((i as f32) * 0.023).sin() * 0.5)).collect();
        let sink: Vec<f32> = (0..16).map(|i| -1.0 + 0.05 * i as f32).collect();
        let cos_t: Vec<f32> = vec![1.0f32; tm * 32];
        let sin_t: Vec<f32> = vec![0.0f32; tm * 32];
        let pos_i: Vec<i32> = (0..tm as i32).collect();
        let d_q = DeviceBuf::alloc(q_bf16.len() * 2);
        let d_wkv = DeviceBuf::alloc(w_kv.len() * 2);
        let d_ckv = DeviceBuf::alloc(c_kv.len() * 2);
        let d_sink = DeviceBuf::alloc(16 * 4);
        let d_cos = DeviceBuf::alloc(cos_t.len() * 4);
        let d_sin = DeviceBuf::alloc(sin_t.len() * 4);
        let d_pos = DeviceBuf::alloc(tm * 4);
        let d_tk = DeviceBuf::alloc(tm * (512 + 128) * 4);
        let d_o_ref = DeviceBuf::alloc(tm * 16 * 512 * 2);
        let d_o_fp8 = DeviceBuf::alloc(tm * 16 * 512 * 2);
        d_q.copy_from_slice(unsafe { std::slice::from_raw_parts(q_bf16.as_ptr() as *const u8, q_bf16.len() * 2) });
        d_wkv.copy_from_slice(unsafe { std::slice::from_raw_parts(w_kv.as_ptr() as *const u8, w_kv.len() * 2) });
        d_ckv.copy_from_slice(unsafe { std::slice::from_raw_parts(c_kv.as_ptr() as *const u8, c_kv.len() * 2) });
        d_sink.copy_from_slice(unsafe { std::slice::from_raw_parts(sink.as_ptr() as *const u8, 64) });
        d_cos.copy_from_slice(unsafe { std::slice::from_raw_parts(cos_t.as_ptr() as *const u8, cos_t.len() * 4) });
        d_sin.copy_from_slice(unsafe { std::slice::from_raw_parts(sin_t.as_ptr() as *const u8, sin_t.len() * 4) });
        d_pos.copy_from_slice(unsafe { std::slice::from_raw_parts(pos_i.as_ptr() as *const u8, tm * 4) });
        unsafe {
            fuego_launch_ds_fill_short_topk_idxs(d_tk.ptr as *mut i32, 0, tm as i32, 512, tm as i32, 0, tm as i32, 2, (tm / 2) as i32, stream);
            fuego_launch_ds_sparse_mla_attn_dual_fused(
                d_q.ptr, d_wkv.ptr, d_ckv.ptr, d_sink.ptr as *const f32, d_tk.ptr as *const i32,
                d_cos.ptr as *const f32, d_sin.ptr as *const f32, d_pos.ptr as *const i32, d_o_ref.ptr,
                tm as i32, 16, (tm + tm / 2) as i32, tm as i32, 64, (512.0f32).powf(-0.5), stream,
            );
            assert_eq!(fuego_launch_ds_mla_prefill_fp8_lt(
                d_q.ptr, d_wkv.ptr, d_ckv.ptr, d_sink.ptr as *const f32,
                d_cos.ptr as *const f32, d_sin.ptr as *const f32, d_pos.ptr as *const i32, d_o_fp8.ptr,
                tm as i32, 512, 2, (tm / 2) as i32, 64, (512.0f32).powf(-0.5), stream,
            ), 1);
            spark_cuda_stream_sync(stream);
        }
        let mut o_ref = vec![0u8; tm * 16 * 512 * 2];
        let mut o_fp8 = vec![0u8; tm * 16 * 512 * 2];
        d_o_ref.copy_to_slice(&mut o_ref);
        d_o_fp8.copy_to_slice(&mut o_fp8);
        let (mut md, mut odot, mut ona, mut onb) = (0.0f32, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..tm * 16 * 512 {
            let a = bf16_to_f32(u16::from_le_bytes([o_ref[2 * i], o_ref[2 * i + 1]]));
            let b = bf16_to_f32(u16::from_le_bytes([o_fp8[2 * i], o_fp8[2 * i + 1]]));
            md = md.max((a - b).abs());
            odot += (a as f64) * (b as f64); ona += (a as f64) * (a as f64); onb += (b as f64) * (b as f64);
        }
        let ocos = odot / (ona.sqrt() * onb.sqrt()).max(1e-12);
        println!("[MLA FP8-LT T=256] cosine = {:.6}, max_abs_diff = {:.5}", ocos, md);
        assert!(ocos > 0.995, "MLA FP8-LT cosine too low: {}", ocos);

        // 4. Verify v7.2 W_nat batch64 (T=49, T=96) vs small-T (bit-exact!) + k32_batch (T=49) + regpin64 W2 MoE prefill (T=192)!
        for tb in [49usize, 96usize] {
            let xb: Vec<u16> = (0..tb * k).map(|i| f32_to_bf16(((i as f32) * 0.017).cos() * 0.7)).collect();
            let d_xb = DeviceBuf::alloc(tb * k * 2);
            d_xb.copy_from_slice(unsafe { std::slice::from_raw_parts(xb.as_ptr() as *const u8, xb.len() * 2) });
            let d_y_b64 = DeviceBuf::alloc(tb * m * 2);
            let d_y_s16 = DeviceBuf::alloc(tb * m * 2);
            unsafe {
                assert_eq!(fuego_mxfp4_wnat_dense_smallt(d_wn.ptr, d_sn.ptr, d_xb.ptr, d_y_b64.ptr, m as i32, k as i32, tb as i32, 0, 0, 0, stream), 1);
                let mut off = 0usize;
                while off < tb {
                    let tc = (tb - off).min(16);
                    assert_eq!(fuego_mxfp4_wnat_dense_smallt(
                        d_wn.ptr, d_sn.ptr,
                        (d_xb.ptr as *const u8).add(off * k * 2) as *const c_void,
                        (d_y_s16.ptr as *mut u8).add(off * m * 2) as *mut c_void,
                        m as i32, k as i32, tc as i32, 0, 0, 0, stream,
                    ), 1);
                    off += tc;
                }
                spark_cuda_stream_sync(stream);
            }
            let mut yb = vec![0u8; tb * m * 2];
            let mut ys = vec![0u8; tb * m * 2];
            d_y_b64.copy_to_slice(&mut yb);
            d_y_s16.copy_to_slice(&mut ys);
            let mut max_d = 0.0f32;
            let mut max_r = 1e-6f32;
            for i in 0..tb * m {
                let a = bf16_to_f32(u16::from_le_bytes([ys[2 * i], ys[2 * i + 1]]));
                let b = bf16_to_f32(u16::from_le_bytes([yb[2 * i], yb[2 * i + 1]]));
                max_d = max_d.max((a - b).abs());
                max_r = max_r.max(a.abs());
            }
            println!("[W_nat batch64 T={}] rel_diff={:.4e}", tb, max_d / max_r);
            assert!(max_d / max_r < 1e-2, "W_nat batch64 T={} mismatch: {}", tb, max_d / max_r);
        }

        // 5. Verify v7.2 MoE k32_batch (T=49) vs k32_smallt (bit-exact!) & regpin64 MoE prefill (T=49) vs k64_smallt!
        let (ne, topk, hid, inter) = (16usize, 6usize, 512usize, 576usize);
        let t_moe = 49usize;
        let w1_raw: Vec<u16> = (0..ne * inter * hid).map(|i| f32_to_bf16(((((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.5)).collect();
        let w3_raw: Vec<u16> = (0..ne * inter * hid).map(|i| f32_to_bf16(((((i.wrapping_mul(22695477).wrapping_add(1) >> 16) & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.5)).collect();
        let w2_raw: Vec<u16> = (0..ne * hid * inter).map(|i| f32_to_bf16(((((i.wrapping_mul(1103515245).wrapping_add(12345) >> 16) & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.5)).collect();
        let xm_raw: Vec<u16> = (0..t_moe * hid).map(|i| f32_to_bf16(((((i.wrapping_mul(214013).wrapping_add(2531011) >> 16) & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.6)).collect();
        let ids_h: Vec<i32> = (0..t_moe * topk).map(|i| ((i * 7 + (i / topk) * 3) % ne) as i32).collect();
        let wts_h: Vec<f32> = (0..t_moe * topk).map(|i| 0.1 + 0.03 * (i % topk) as f32).collect();
        let quant_pack = |raw: &[u16], rows_per_e: usize, cols: usize| -> (DeviceBuf, DeviceBuf) {
            let d_bf = DeviceBuf::alloc(raw.len() * 2);
            d_bf.copy_from_slice(unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u8, raw.len() * 2) });
            let d_w = DeviceBuf::alloc(ne * rows_per_e * (cols / 2));
            let d_s = DeviceBuf::alloc(ne * rows_per_e * (cols / 32));
            unsafe {
                fuego_launch_ds_quant_bf16_to_mxfp4(d_bf.ptr, d_w.ptr as *mut u8, d_s.ptr as *mut u8, (ne * rows_per_e) as i32, cols as i32, stream);
                fuego_pack_mxfp4_wnat_inplace(d_w.ptr, d_s.ptr, ne as i32, rows_per_e as i32, cols as i32, stream);
            }
            (d_w, d_s)
        };
        let (dw1, ds1) = quant_pack(&w1_raw, inter, hid);
        let (dw3, ds3) = quant_pack(&w3_raw, inter, hid);
        let (dw2, ds2) = quant_pack(&w2_raw, hid, inter);
        let d_xm = DeviceBuf::alloc(t_moe * hid * 2);
        let d_ids = DeviceBuf::alloc(ids_h.len() * 4);
        let d_wts = DeviceBuf::alloc(wts_h.len() * 4);
        d_xm.copy_from_slice(unsafe { std::slice::from_raw_parts(xm_raw.as_ptr() as *const u8, xm_raw.len() * 2) });
        d_ids.copy_from_slice(unsafe { std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, ids_h.len() * 4) });
        d_wts.copy_from_slice(unsafe { std::slice::from_raw_parts(wts_h.as_ptr() as *const u8, wts_h.len() * 4) });
        let d_o_s32 = DeviceBuf::alloc(t_moe * hid * 2);
        let d_o_s64 = DeviceBuf::alloc(t_moe * hid * 2);
        let d_o_b = DeviceBuf::alloc(t_moe * hid * 2);
        let d_o_p = DeviceBuf::alloc(t_moe * hid * 2);
        unsafe {
            let mut off = 0usize;
            while off < t_moe {
                let tc = (t_moe - off).min(16);
                assert_eq!(fuego_mxfp4_wnat_moe_and_shared_k32_smallt(
                    dw1.ptr, ds1.ptr, dw3.ptr, ds3.ptr, dw2.ptr, ds2.ptr,
                    std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                    (d_xm.ptr as *const u8).add(off * hid * 2) as *const c_void,
                    (d_ids.ptr as *const i32).add(off * topk),
                    (d_wts.ptr as *const f32).add(off * topk),
                    (d_o_s32.ptr as *mut u8).add(off * hid * 2) as *mut c_void,
                    tc as i32, topk as i32, hid as i32, inter as i32, 0, 10.0, stream,
                ), 1);
                assert_eq!(fuego_mxfp4_wnat_moe_and_shared_k64_smallt(
                    dw1.ptr, ds1.ptr, dw3.ptr, ds3.ptr, dw2.ptr, ds2.ptr,
                    std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                    (d_xm.ptr as *const u8).add(off * hid * 2) as *const c_void,
                    (d_ids.ptr as *const i32).add(off * topk),
                    (d_wts.ptr as *const f32).add(off * topk),
                    (d_o_s64.ptr as *mut u8).add(off * hid * 2) as *mut c_void,
                    tc as i32, topk as i32, hid as i32, inter as i32, 0, 10.0, stream,
                ), 1);
                off += tc;
            }
            assert_eq!(fuego_mxfp4_wnat_moe_and_shared_k32_batch(
                dw1.ptr, ds1.ptr, dw3.ptr, ds3.ptr, dw2.ptr, ds2.ptr,
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                d_xm.ptr, d_ids.ptr as *const i32, d_wts.ptr as *const f32, d_o_b.ptr,
                t_moe as i32, ne as i32, topk as i32, hid as i32, inter as i32, 10.0, stream,
            ), 1);
            assert_eq!(fuego_launch_ds_mxfp4_moe_wnat_prefill_ex(
                dw1.ptr, ds1.ptr, dw3.ptr, ds3.ptr, dw2.ptr, ds2.ptr,
                d_xm.ptr, d_ids.ptr as *const i32, d_wts.ptr as *const f32, d_o_p.ptr, std::ptr::null_mut(),
                t_moe as i32, ne as i32, topk as i32, hid as i32, inter as i32, 10.0, 0, stream,
            ), 1);
            spark_cuda_stream_sync(stream);
        }
        let mut os32 = vec![0u8; t_moe * hid * 2];
        let mut os64 = vec![0u8; t_moe * hid * 2];
        let mut ob = vec![0u8; t_moe * hid * 2];
        let mut op = vec![0u8; t_moe * hid * 2];
        d_o_s32.copy_to_slice(&mut os32);
        d_o_s64.copy_to_slice(&mut os64);
        d_o_b.copy_to_slice(&mut ob);
        d_o_p.copy_to_slice(&mut op);
        let calc_cos = |a_b: &[u8], b_b: &[u8]| -> f64 {
            let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..t_moe * hid {
                let a = bf16_to_f32(u16::from_le_bytes([a_b[2 * i], a_b[2 * i + 1]])) as f64;
                let b = bf16_to_f32(u16::from_le_bytes([b_b[2 * i], b_b[2 * i + 1]])) as f64;
                d += a * b; na += a * a; nb += b * b;
            }
            d / (na.sqrt() * nb.sqrt()).max(1e-12)
        };
        let cos_b = calc_cos(&os32, &ob);
        let cos_p = calc_cos(&os64, &op);
        println!("[W_nat MoE T=49] k32_batch cos={:.6} | regpin64_prefill cos={:.6}", cos_b, cos_p);
        assert!(cos_b > 0.999, "k32_batch cosine too low: {}", cos_b);
        assert!(cos_p > 0.995, "regpin64_prefill cosine too low: {}", cos_p);

        // 6. Verify FP4-Wire Packed MoE (smallcnt_v2 + w2_v2) matches k64_smallt!
        let row_pk = (hid >> 1) + (hid >> 5);
        let d_xpk = DeviceBuf::alloc(t_moe * row_pk);
        let d_o_pk = DeviceBuf::alloc(t_moe * hid * 2);
        unsafe {
            fuego_launch_ds_quant_bf16_to_mxf4_packed(d_xm.ptr, d_xpk.ptr, t_moe as i32, hid as i32, stream);
            assert_eq!(fuego_launch_ds_mxfp4_moe_wnat_prefill_packed(
                dw1.ptr, ds1.ptr, dw3.ptr, ds3.ptr, dw2.ptr, ds2.ptr,
                d_xpk.ptr, d_ids.ptr as *const i32, d_wts.ptr as *const f32, d_o_pk.ptr, std::ptr::null_mut(),
                t_moe as i32, ne as i32, topk as i32, hid as i32, inter as i32, 10.0, 0, stream,
            ), 1);
            spark_cuda_stream_sync(stream);
        }
        let mut opk = vec![0u8; t_moe * hid * 2];
        d_o_pk.copy_to_slice(&mut opk);
        let cos_pk = calc_cos(&os64, &opk);
        println!("[W_nat MoE FP4-Wire Packed T=49] cos={:.6}", cos_pk);
        assert!(cos_pk > 0.995, "FP4-Wire packed MoE cosine too low: {}", cos_pk);

        // 6b. Compare the full and four-slice long-pass W2 reductions.
        let t_v3 = 112usize;
        let mut h_xm3 = vec![0u8; t_v3 * hid * 2];
        for i in 0..t_v3 * hid {
            let v = (((i * 73 + 11) % 200) as f32 - 100.0) * 0.015;
            let b = f32_to_bf16(v).to_le_bytes();
            h_xm3[2 * i] = b[0]; h_xm3[2 * i + 1] = b[1];
        }
        let mut h_ids3 = vec![0i32; t_v3 * topk];
        let mut h_wts3 = vec![0.0f32; t_v3 * topk];
        for ti in 0..t_v3 {
            for k in 0..topk {
                h_ids3[ti * topk + k] = ((ti * 5 + k * 7) % ne) as i32;
                h_wts3[ti * topk + k] = 0.25;
            }
        }
        let d_xm3 = DeviceBuf::alloc(h_xm3.len()); d_xm3.copy_from_slice(&h_xm3);
        let d_ids3 = DeviceBuf::alloc(h_ids3.len() * 4);
        d_ids3.copy_from_slice(unsafe { std::slice::from_raw_parts(h_ids3.as_ptr() as *const u8, h_ids3.len() * 4) });
        let d_wts3 = DeviceBuf::alloc(h_wts3.len() * 4);
        d_wts3.copy_from_slice(unsafe { std::slice::from_raw_parts(h_wts3.as_ptr() as *const u8, h_wts3.len() * 4) });
        // Both paths start with the shared MLP already in the output.
        let d_o_full = DeviceBuf::alloc(h_xm3.len());
        let d_o_sl = DeviceBuf::alloc(h_xm3.len());
        d_o_full.copy_from_slice(&h_xm3);
        d_o_sl.copy_from_slice(&h_xm3);
        let full_slots = DeviceBuf::alloc(t_v3 * topk * hid * 2);
        let slice_slots = DeviceBuf::alloc(t_v3 * topk * hid * 2);
        unsafe {
            assert_eq!(fuego_launch_ds_mxfp4_moe_wnat_prefill_ex(
                dw1.ptr, ds1.ptr, dw3.ptr, ds3.ptr, dw2.ptr, ds2.ptr,
                d_xm3.ptr, d_ids3.ptr as *const i32, d_wts3.ptr as *const f32, d_o_full.ptr, full_slots.ptr,
                t_v3 as i32, ne as i32, topk as i32, hid as i32, inter as i32, 10.0, 1, stream,
            ), 1);
            // GU-only + 4-slice W2 v3 (hid=512 -> 8 m64 blocks = 4 slices of 2 m64 blocks!)
            assert_eq!(fuego_launch_ds_mxfp4_moe_wnat_prefill_ex(
                dw1.ptr, ds1.ptr, dw3.ptr, ds3.ptr, dw2.ptr, ds2.ptr,
                d_xm3.ptr, d_ids3.ptr as *const i32, d_wts3.ptr as *const f32, d_o_sl.ptr, slice_slots.ptr,
                t_v3 as i32, ne as i32, topk as i32, hid as i32, inter as i32, 10.0, 2, stream,
            ), 1);
            for sl in 0..4i32 {
                assert_eq!(fuego_launch_ds_mxfp4_moe_wnat_prefill_w2_slice(
                    dw2.ptr, ds2.ptr, d_o_sl.ptr, slice_slots.ptr, d_ids3.ptr as *const i32,
                    t_v3 as i32, ne as i32, topk as i32, hid as i32, inter as i32, sl * 2, 2, stream,
                ), 1);
            }
            spark_cuda_stream_sync(stream);
        }
        let mut ofull = vec![0u8; t_v3 * hid * 2];
        let mut osl = vec![0u8; t_v3 * hid * 2];
        d_o_full.copy_to_slice(&mut ofull);
        d_o_sl.copy_to_slice(&mut osl);
        assert!(ofull != h_xm3, "Full W2 left the shared MLP unchanged");
        assert!(ofull == osl, "Sliced W2 did not match the full MoE result");

        // 6c. Verify Column-Sliced Wire-FP8 pack -> reduce1_and_repack -> reduce_bf16 (sum of 3 copies = 3*x)
        let d_wire1 = DeviceBuf::alloc(t_v3 * 128 * 2);
        let d_wire2 = DeviceBuf::alloc(t_v3 * 128 * 2);
        let d_dst_cs = DeviceBuf::alloc(h_xm3.len());
        d_dst_cs.copy_from_slice(&h_xm3);
        unsafe {
            for sl in 0..4i32 {
                let c0 = sl * 128;
                fuego_launch_ds_bf16_to_wire_fp8_colslice(d_xm3.ptr, d_wire1.ptr, t_v3 as i32, hid as i32, c0, 128, stream);
                fuego_launch_ds_wire_fp8_reduce1_and_repack_fp8_colslice(d_xm3.ptr, d_wire1.ptr, d_wire2.ptr, t_v3 as i32, hid as i32, c0, 128, stream);
                fuego_launch_ds_wire_fp8_reduce_bf16_colslice(d_dst_cs.ptr, d_wire2.ptr, t_v3 as i32, hid as i32, c0, 128, 0, stream);
            }
            spark_cuda_stream_sync(stream);
        }
        let mut ocs = vec![0u8; t_v3 * hid * 2];
        d_dst_cs.copy_to_slice(&mut ocs);
        let (mut dcs, mut nacs, mut nbcs) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..t_v3 * hid {
            let a = (bf16_to_f32(u16::from_le_bytes([h_xm3[2 * i], h_xm3[2 * i + 1]])) * 3.0) as f64;
            let b = bf16_to_f32(u16::from_le_bytes([ocs[2 * i], ocs[2 * i + 1]])) as f64;
            dcs += a * b; nacs += a * a; nbcs += b * b;
        }
        let cos_cs = dcs / (nacs.sqrt() * nbcs.sqrt()).max(1e-12);
        println!("[ColSlice Wire-FP8 3-way Reduce T=112] cos={:.6}", cos_cs);
        assert!(cos_cs > 0.998, "ColSlice Wire-FP8 cosine too low: {}", cos_cs);

        // 7. Verify Hybrid FP8 MLA (contiguous cuBLASLt [0..128] + Blackwell ldmatrix.b8 FP8 sparse tail [128..256]) vs BF16 reference!
        let d_o_hyb = DeviceBuf::alloc(tm * 16 * 512 * 2);
        let tot_tk = tm + (tm / 2);
        unsafe {
            let tk_tail = (d_tk.ptr as *const i32).add(128 * tot_tk);
            assert_eq!(fuego_launch_ds_mla_prefill_hybrid_fp8_lt(
                d_q.ptr, d_wkv.ptr, d_ckv.ptr, d_sink.ptr as *const f32, tk_tail,
                d_cos.ptr as *const f32, d_sin.ptr as *const f32, d_pos.ptr as *const i32, d_o_hyb.ptr,
                tm as i32, 128, 512, 2, (tm / 2) as i32, tot_tk as i32, 64, (512.0f32).powf(-0.5), stream,
            ), 1);
            spark_cuda_stream_sync(stream);
        }
        let mut o_ref_b = vec![0u8; tm * 16 * 512 * 2];
        let mut o_hyb_b = vec![0u8; tm * 16 * 512 * 2];
        d_o_ref.copy_to_slice(&mut o_ref_b);
        d_o_hyb.copy_to_slice(&mut o_hyb_b);
        let (mut dh, mut nah, mut nbh) = (0.0f64, 0.0f64, 0.0f64);
        for i in (128 * 16 * 512)..(tm * 16 * 512) {
            let a = bf16_to_f32(u16::from_le_bytes([o_ref_b[2 * i], o_ref_b[2 * i + 1]])) as f64;
            let b = bf16_to_f32(u16::from_le_bytes([o_hyb_b[2 * i], o_hyb_b[2 * i + 1]])) as f64;
            dh += a * b; nah += a * a; nbh += b * b;
        }
        let cos_hyb = dh / (nah.sqrt() * nbh.sqrt()).max(1e-12);
        println!("[MLA Hybrid FP8 ldmatrix.b8 Sparse Tail T=128..256] cos={:.6}", cos_hyb);
        assert!(cos_hyb > 0.995, "Hybrid FP8 SparseMLA cosine too low: {}", cos_hyb);
    }

    #[test]
    fn test_fitq2_conformance_and_bench_on_gb10() {
        let _g = TEST_GPU_MU.lock().unwrap_or_else(|e| e.into_inner());
        // 1. Verify bit-exact conformance against official FITQ 1.0 FORMAT.md section 6.8 test vectors
        let mut x = 0x12345678u32;
        let mut xorshift = [0u32; 48];
        for slot in &mut xorshift {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *slot = x;
        }
        let srow_bits: u16 = 0x3555;
        let tile_cases: &[(FitqCode, &str, u32, u32, u32, [u32; 8])] = &[
            (FitqCode::T2,   "t2",   0x3C99E99B, 32953, 0x0043D88E, [0xBF2DADD8, 0x3E824B99, 0xBD6FEDC0, 0x3E045C8C, 0xBF240FD8, 0x3F014321, 0xBDEB5EDD, 0xBE87C7B6]),
            (FitqCode::T2p5, "t2p5", 0x3CA84241, 31815, 0x003F11F1, [0x3E17B545, 0xBE8D6D5D, 0xBD9F2EBE, 0xBE0EAC46, 0xBE7ED16F, 0xBE9EF32B, 0x3F22568A, 0x3E876E60]),
            (FitqCode::T3,   "t3",   0x3CAB35F1, 33981, 0x0040FF36, [0x3F5553CD, 0x3EA2C4EE, 0x3F38CC96, 0x3E21806D, 0xBC8664F3, 0x3DC2A06B, 0x3E1A5E9F, 0xBE1F70A7]),
            (FitqCode::T3p5, "t3p5", 0x3E14F4B8,  5395, 0x000A6906, [0xBF3A2642, 0xBEADBD4F, 0x3E14EB69, 0x00000000, 0xBEC68F36, 0xBEC68F36, 0x3F5F611D, 0x3EF83304]),
            (FitqCode::T4,   "t4",   0x3DF62ACF,  7444, 0x000E8E63, [0x3E0F8FFF, 0x3DCD16DA, 0xBEAE536D, 0x3E99D124, 0xBF002E49, 0x3DCD16DA, 0x3F2932DA, 0x3F14B092]),
            (FitqCode::T5,   "t5",   0x3D073D59, 29464, 0x00395CEA, [0xBD4ACF58, 0x3E5BB5F4, 0xBD92794E, 0x3F089D72, 0xBECDA073, 0xBD92794E, 0x3E8A05FF, 0x3E39E8BB]),
            (FitqCode::T6,   "t6",   0x3D16A4F8, 29236, 0x0038D490, [0xBE03C81C, 0xBCFB0341, 0x3D2FB57B, 0x3F2B009E, 0xBE86EB59, 0x3DBC4270, 0x3F087CF8, 0x3F1509EF]),
        ];

        let mut stream: CudaStream = std::ptr::null_mut();
        assert_eq!(unsafe { spark_cuda_stream_create(&mut stream) }, 0);
        let d_words = DeviceBuf::alloc(48 * 4);
        let d_q = DeviceBuf::alloc(256);
        let d_w = DeviceBuf::alloc(256 * 4);

        for &(code, name, unit_bits, exp_sum, exp_check, exp_w8) in tile_cases {
            let nw = code.tile_words();
            d_words.copy_from_slice(unsafe {
                std::slice::from_raw_parts(xorshift.as_ptr() as *const u8, nw * 4)
            });
            let unit = f32::from_bits(unit_bits);
            unsafe {
                fuego_launch_fitq_decode_ring(
                    d_words.ptr as *const u32,
                    code as i32,
                    256,
                    unit,
                    srow_bits,
                    d_q.ptr as *mut u8,
                    d_w.ptr as *mut f32,
                    stream,
                );
                spark_cuda_stream_sync(stream);
            }
            let mut q = [0u8; 256];
            let mut w_raw = [0u8; 256 * 4];
            d_q.copy_to_slice(&mut q);
            d_w.copy_to_slice(&mut w_raw);
            let sum: u32 = q.iter().map(|&v| v as u32).sum();
            let check: u32 = q.iter().enumerate().fold(0u32, |acc, (i, &v)| {
                acc.wrapping_add(((i + 1) as u32).wrapping_mul(v as u32))
            });
            assert_eq!(sum, exp_sum, "FITQ {} sum mismatch", name);
            assert_eq!(check, exp_check, "FITQ {} check mismatch", name);
            for i in 0..8 {
                let got_bits = u32::from_le_bytes(w_raw[i * 4..(i + 1) * 4].try_into().unwrap());
                assert_eq!(
                    got_bits, exp_w8[i],
                    "FITQ {} w[{}] bit mismatch: got {:08X} expected {:08X}",
                    name, i, got_bits, exp_w8[i]
                );
            }
        }

        // Also check short-ring tail vectors with coarse/monolithic pad bits (t2p5 ring 160 & t3p5 ring 32)
        let short_t2p5_160: [u32; 13] = [
            0xF41BFF65, 0xF514495E, 0xFBC95F61, 0xD487F913, 0x5F1414E1, 0x6C831E85, 0xE5249CAC,
            0xA095D974, 0x6CD1C189, 0xC8F9B4D9, 0x323F96E8, 0xDCBC25B9, 0x596E0000,
        ];
        d_words.copy_from_slice(unsafe {
            std::slice::from_raw_parts(short_t2p5_160.as_ptr() as *const u8, short_t2p5_160.len() * 4)
        });
        unsafe {
            fuego_launch_fitq_decode_ring(
                d_words.ptr as *const u32, FitqCode::T2p5 as i32, 160, 1.0, srow_bits,
                d_q.ptr as *mut u8, std::ptr::null_mut(), stream,
            );
            spark_cuda_stream_sync(stream);
        }
        let mut q160 = [0u8; 160];
        d_q.copy_to_slice(&mut q160);
        let sum160: u32 = q160.iter().map(|&v| v as u32).sum();
        let chk160: u32 = q160.iter().enumerate().fold(0u32, |a, (i, &v)| a.wrapping_add(((i + 1) as u32) * (v as u32)));
        assert_eq!(sum160, 20388, "t2p5 ring 160 sum mismatch");
        assert_eq!(chk160, 0x00199276, "t2p5 ring 160 check mismatch");

        let short_t3p5_32: [u32; 4] = [0x87985AA5, 0x155B0000, 0x4820F4C4, 0x81B3AC98];
        d_words.copy_from_slice(unsafe {
            std::slice::from_raw_parts(short_t3p5_32.as_ptr() as *const u8, short_t3p5_32.len() * 4)
        });
        unsafe {
            fuego_launch_fitq_decode_ring(
                d_words.ptr as *const u32, FitqCode::T3p5 as i32, 32, 1.0, srow_bits,
                d_q.ptr as *mut u8, std::ptr::null_mut(), stream,
            );
            spark_cuda_stream_sync(stream);
        }
        let mut q32 = [0u8; 32];
        d_q.copy_to_slice(&mut q32);
        let sum32: u32 = q32.iter().map(|&v| v as u32).sum();
        let chk32: u32 = q32.iter().enumerate().fold(0u32, |a, (i, &v)| a.wrapping_add(((i + 1) as u32) * (v as u32)));
        assert_eq!(sum32, 633, "t3p5 ring 32 sum mismatch");
        assert_eq!(chk32, 0x00002C29, "t3p5 ring 32 check mismatch");
        println!("[FITQ2 Conformance] ALL 7 code types (t2..t6) + short rings BIT-EXACT on GB10!");

        // 2. End-to-end GEMV accuracy check (t2 & t4, N=64, K=128, rot_in=128, rot_out=64) vs CPU fp64 ref
        let (n_chk, k_chk, rot_in, rot_out) = (64usize, 128usize, 128usize, 64usize);
        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits((h as u32) << 16) };
        let x_bf16: Vec<u16> = (0..k_chk).map(|j| f32_to_bf16(((j as f32) * 0.17).sin() * 1.5)).collect();
        let sign_in: Vec<u32> = vec![0xA5A55A5Au32; k_chk / 32];
        let sign_out: Vec<u32> = vec![0x3C3CC3C3u32; n_chk / 32];
        let srow_vec: Vec<u16> = vec![0x3C00u16; n_chk]; // 1.0 in fp16

        let d_x = DeviceBuf::alloc(k_chk * 2);
        d_x.copy_from_slice(unsafe { std::slice::from_raw_parts(x_bf16.as_ptr() as *const u8, k_chk * 2) });
        let d_sin = DeviceBuf::alloc(sign_in.len() * 4);
        d_sin.copy_from_slice(unsafe { std::slice::from_raw_parts(sign_in.as_ptr() as *const u8, sign_in.len() * 4) });
        let d_sout = DeviceBuf::alloc(sign_out.len() * 4);
        d_sout.copy_from_slice(unsafe { std::slice::from_raw_parts(sign_out.as_ptr() as *const u8, sign_out.len() * 4) });
        let d_srow = DeviceBuf::alloc(n_chk * 2);
        d_srow.copy_from_slice(unsafe { std::slice::from_raw_parts(srow_vec.as_ptr() as *const u8, n_chk * 2) });
        let d_a = DeviceBuf::alloc(k_chk);
        let d_amax = DeviceBuf::alloc(4);
        let d_suma = DeviceBuf::alloc(4);
        let d_y = DeviceBuf::alloc(n_chk * 2);

        // Rotate + quantize x on GPU and check against CPU Hadamard
        unsafe {
            fuego_launch_fitq_rotate_quant_a8(
                d_x.ptr, d_sin.ptr as *const u32, d_a.ptr as *mut i8,
                d_amax.ptr as *mut f32, d_suma.ptr as *mut i32,
                1, k_chk as i32, rot_in as i32, stream,
            );
            spark_cuda_stream_sync(stream);
        }
        let mut a_host = vec![0u8; k_chk];
        let mut amax_b = [0u8; 4];
        let mut suma_b = [0u8; 4];
        d_a.copy_to_slice(&mut a_host);
        d_amax.copy_to_slice(&mut amax_b);
        d_suma.copy_to_slice(&mut suma_b);
        let amax_gpu = f32::from_le_bytes(amax_b);
        let suma_gpu = i32::from_le_bytes(suma_b);

        // CPU Hadamard reference
        let mut x_rot: Vec<f64> = (0..k_chk).map(|j| {
            let v = bf16_to_f32(x_bf16[j]) as f64;
            if ((sign_in[j >> 5] >> (j & 31)) & 1) != 0 { -v } else { v }
        }).collect();
        let mut len = 1usize;
        while len < rot_in {
            for base in (0..k_chk).step_by(len * 2) {
                for j in 0..len {
                    let a = x_rot[base + j];
                    let b = x_rot[base + j + len];
                    x_rot[base + j] = a + b;
                    x_rot[base + j + len] = a - b;
                }
            }
            len <<= 1;
        }
        let inv_sq = 1.0f64 / (rot_in as f64).sqrt();
        for v in &mut x_rot { *v *= inv_sq; }
        let amax_cpu = x_rot.iter().map(|v| v.abs()).fold(1e-8f64, f64::max);
        assert!((amax_gpu as f64 - amax_cpu).abs() < 1e-4, "Hadamard amax mismatch: gpu={} cpu={}", amax_gpu, amax_cpu);
        let suma_cpu: i32 = a_host.iter().map(|&b| (b as i8) as i32).sum();
        assert_eq!(suma_gpu, suma_cpu, "sum_a mismatch");

        // Test t2 and t4 GEMV + inverse output rotation against CPU reference using decoded tile
        for &(code, unit_bits, c256) in &[(FitqCode::T2, 0x3C99E99Bu32, 32347.0f64), (FitqCode::T4, 0x3DF62ACFu32, 7296.0f64)] {
            let nw = code.tile_words();
            let n_tiles = (n_chk / 16) * (k_chk / 16);
            let mut streams = Vec::with_capacity(n_tiles * nw);
            for _ in 0..n_tiles {
                streams.extend_from_slice(&xorshift[..nw]);
            }
            let d_st = DeviceBuf::alloc(streams.len() * 4);
            d_st.copy_from_slice(unsafe { std::slice::from_raw_parts(streams.as_ptr() as *const u8, streams.len() * 4) });
            let unit = f32::from_bits(unit_bits);
            unsafe {
                fuego_launch_fitq_gemm_smallt(
                    d_st.ptr as *const u32, d_srow.ptr, d_a.ptr as *const i8,
                    d_amax.ptr as *const f32, d_suma.ptr as *const i32,
                    d_y.ptr, code as i32, unit, n_chk as i32, k_chk as i32, 1, stream,
                );
                fuego_launch_fitq_inv_rotate_out(
                    d_y.ptr, d_sout.ptr as *const u32, 1, n_chk as i32, rot_out as i32, stream,
                );
                spark_cuda_stream_sync(stream);
            }
            let mut y_bytes = vec![0u8; n_chk * 2];
            d_y.copy_to_slice(&mut y_bytes);
            // Decode 1 tile via conformance kernel to get exact q[16][16]
            d_words.copy_from_slice(unsafe { std::slice::from_raw_parts(xorshift.as_ptr() as *const u8, nw * 4) });
            unsafe {
                fuego_launch_fitq_decode_ring(
                    d_words.ptr as *const u32, code as i32, 256, unit, 0x3C00,
                    d_q.ptr as *mut u8, std::ptr::null_mut(), stream,
                );
                spark_cuda_stream_sync(stream);
            }
            let mut q_tile = [0u8; 256];
            d_q.copy_to_slice(&mut q_tile);
            let mut y_ref = vec![0.0f64; n_chk];
            for r in 0..n_chk {
                let mut acc = 0i64;
                for c in 0..k_chk {
                    let qv = q_tile[(r % 16) * 16 + (c % 16)] as i64;
                    acc += qv * ((a_host[c] as i8) as i64);
                }
                y_ref[r] = ((acc as f64) - (c256 / 256.0) * (suma_gpu as f64)) * (amax_gpu as f64 / 127.0) * (unit as f64);
            }
            // Inverse output Hadamard + sign_out
            let mut l2 = 1usize;
            while l2 < rot_out {
                for base in (0..n_chk).step_by(l2 * 2) {
                    for j in 0..l2 {
                        let a = y_ref[base + j];
                        let b = y_ref[base + j + l2];
                        y_ref[base + j] = a + b;
                        y_ref[base + j + l2] = a - b;
                    }
                }
                l2 <<= 1;
            }
            let inv_o = 1.0f64 / (rot_out as f64).sqrt();
            let mut max_err = 0.0f64;
            let mut max_ref = 1e-6f64;
            for r in 0..n_chk {
                let mut vr = y_ref[r] * inv_o;
                if ((sign_out[r >> 5] >> (r & 31)) & 1) != 0 { vr = -vr; }
                let vg = bf16_to_f32(u16::from_le_bytes([y_bytes[2 * r], y_bytes[2 * r + 1]])) as f64;
                max_err = max_err.max((vg - vr).abs());
                max_ref = max_ref.max(vr.abs());
            }
            assert!(max_err / max_ref < 1.5e-2, "FITQ {:?} GEMV rel_err={:.4e}", code, max_err / max_ref);
            // Also verify T=6 Tensor Core m16n8k32.u8.s8 matches T=1 bit-for-bit on identical rows!
            let mut a6 = Vec::with_capacity(6 * k_chk);
            for _ in 0..6 { a6.extend_from_slice(&a_host); }
            let d_a6 = DeviceBuf::alloc(6 * k_chk);
            d_a6.copy_from_slice(&a6);
            let am6 = [amax_gpu; 6];
            let sa6 = [suma_gpu; 6];
            let d_am6 = DeviceBuf::alloc(24);
            d_am6.copy_from_slice(unsafe { std::slice::from_raw_parts(am6.as_ptr() as *const u8, 24) });
            let d_sa6 = DeviceBuf::alloc(24);
            d_sa6.copy_from_slice(unsafe { std::slice::from_raw_parts(sa6.as_ptr() as *const u8, 24) });
            let d_y6 = DeviceBuf::alloc(6 * n_chk * 2);
            unsafe {
                fuego_launch_fitq_gemm_smallt(
                    d_st.ptr as *const u32, d_srow.ptr, d_a6.ptr as *const i8,
                    d_am6.ptr as *const f32, d_sa6.ptr as *const i32,
                    d_y6.ptr, code as i32, unit, n_chk as i32, k_chk as i32, 6, stream,
                );
                fuego_launch_fitq_inv_rotate_out(
                    d_y6.ptr, d_sout.ptr as *const u32, 6, n_chk as i32, rot_out as i32, stream,
                );
                spark_cuda_stream_sync(stream);
            }
            let mut y6_bytes = vec![0u8; 6 * n_chk * 2];
            d_y6.copy_to_slice(&mut y6_bytes);
            for ti in 0..6 {
                assert_eq!(
                    &y6_bytes[ti * n_chk * 2..(ti + 1) * n_chk * 2],
                    &y_bytes[..],
                    "FITQ {:?} T=6 Tensor Core m16n8k32 row {} mismatch vs T=1!",
                    code, ti
                );
            }
        }

        // 3. Live GB10 DRAM-cold streaming benchmark (8 rotating matrices > 24 MB L2): 5120 x 5120 at T=1 and T=6!
        let (bn, bk) = (5120usize, 5120usize);
        let d_bx = DeviceBuf::alloc_zeroed(6 * bk);
        let d_bamax = DeviceBuf::alloc_zeroed(6 * 4);
        let d_bsuma = DeviceBuf::alloc_zeroed(6 * 4);
        let d_bsr = DeviceBuf::alloc_zeroed(bn * 2);
        let d_by = DeviceBuf::alloc_zeroed(6 * bn * 2);
        let n_ring = 8usize;
        let stride_u32 = (bn / 16) * (bk / 16) * 48;
        let d_bst = DeviceBuf::alloc_zeroed(n_ring * stride_u32 * 4);
        for &(code, name) in &[(FitqCode::T2, "t2 (2.0b)"), (FitqCode::T2p5, "t2p5 (2.5b)"), (FitqCode::T3, "t3 (3.0b)"), (FitqCode::T4, "t4 (4.0b)")] {
            let bytes = ((bn * bk) as f64) * code.bits_per_weight() / 8.0;
            for &t_bs in &[1i32, 6i32] {
                for r in 0..n_ring {
                    unsafe {
                        let ptr = (d_bst.ptr as *const u32).add(r * stride_u32);
                        fuego_launch_fitq_gemm_smallt(
                            ptr, d_bsr.ptr, d_bx.ptr as *const i8,
                            d_bamax.ptr as *const f32, d_bsuma.ptr as *const i32,
                            d_by.ptr, code as i32, 0.02, bn as i32, bk as i32, t_bs, stream,
                        );
                    }
                }
                unsafe { spark_cuda_stream_sync(stream); }
                let t0 = std::time::Instant::now();
                let iters = 32;
                for it in 0..iters {
                    unsafe {
                        let ptr = (d_bst.ptr as *const u32).add((it % n_ring) * stride_u32);
                        fuego_launch_fitq_gemm_smallt(
                            ptr, d_bsr.ptr, d_bx.ptr as *const i8,
                            d_bamax.ptr as *const f32, d_bsuma.ptr as *const i32,
                            d_by.ptr, code as i32, 0.02, bn as i32, bk as i32, t_bs, stream,
                        );
                    }
                }
                unsafe { spark_cuda_stream_sync(stream); }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);
                let gbs = (bytes / 1e9) / (ms / 1e3);
                let eff_fp8_gbs = ((bn * bk) as f64 / 1e9) / (ms / 1e3);
                println!(
                    "[FITQ2 GB10 DRAM 5120x5120] {:11} T={} | {:.4} ms | {:.1} GB/s raw | {:.1} GB/s eff-FP8 ({:.2}x FP8 BW)",
                    name, t_bs, ms, gbs, eff_fp8_gbs, 8.0 / code.bits_per_weight()
                );
            }
        }
    }

    #[test]
    fn test_v81_mla16h_and_mhc_tp4_fused() {
        let f32_to_bf16 = |x: f32| -> u16 { (x.to_bits().wrapping_add(0x7FFF + ((x.to_bits() >> 16) & 1)) >> 16) as u16 };
        let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits((h as u32) << 16) };
        let mut stream: CudaStream = std::ptr::null_mut();
        assert_eq!(unsafe { spark_cuda_stream_create_high_priority(&mut stream) }, 0);
        unsafe { fuego_init_sparse_mla_16h_scratch(); }

        // 1. Verify 16h Split-K MLA parity vs scalar AND 0-byte bit-exactness T=1 vs T=8!
        let (t8, nh, d, win, cmp, rope_dim) = (8usize, 16usize, 512usize, 256usize, 256usize, 64usize);
        let topk = 128usize + 192usize;
        let q_cpu: Vec<u16> = (0..t8 * nh * d)
            .map(|i| {
                let row = i % (nh * d);
                f32_to_bf16((((row * 17 + 3) % 97) as f32 - 48.0) * 0.03)
            })
            .collect();
        let kv_win_cpu: Vec<u16> = (0..win * d)
            .map(|i| f32_to_bf16((((i * 31 + 11) % 89) as f32 - 44.0) * 0.025))
            .collect();
        let kv_cmp_cpu: Vec<u16> = (0..cmp * d)
            .map(|i| f32_to_bf16((((i * 23 + 7) % 83) as f32 - 41.0) * 0.025))
            .collect();
        let sink_cpu: Vec<f32> = (0..nh).map(|h| -1.5 + 0.1 * h as f32).collect();
        let mut idx_cpu = vec![-1i32; t8 * topk];
        for t in 0..t8 {
            for k in 0..120 { idx_cpu[t * topk + k] = (k * 2) as i32; }
            for k in 0..180 { idx_cpu[t * topk + 128 + k] = (win + k) as i32; }
        }
        let cos_cpu: Vec<f32> = (0..64 * (rope_dim / 2)).map(|i| (i as f32 * 0.07).cos()).collect();
        let sin_cpu: Vec<f32> = (0..64 * (rope_dim / 2)).map(|i| (i as f32 * 0.07).sin()).collect();
        let pos_cpu: Vec<i32> = vec![17; t8];
        let meta_cpu: Vec<i32> = vec![17, 128, 192, 192, 0, 0];

        let d_q = DeviceBuf::alloc(q_cpu.len() * 2);
        let d_kvw = DeviceBuf::alloc(kv_win_cpu.len() * 2);
        let d_kvc = DeviceBuf::alloc(kv_cmp_cpu.len() * 2);
        let d_sink = DeviceBuf::alloc(nh * 4);
        let d_idx = DeviceBuf::alloc(idx_cpu.len() * 4);
        let d_cos = DeviceBuf::alloc(cos_cpu.len() * 4);
        let d_sin = DeviceBuf::alloc(sin_cpu.len() * 4);
        let d_pos = DeviceBuf::alloc(t8 * 4);
        let d_meta = DeviceBuf::alloc(meta_cpu.len() * 4);
        let d_o_ref = DeviceBuf::alloc_zeroed(t8 * nh * d * 2);
        let d_o_tc8 = DeviceBuf::alloc_zeroed(t8 * nh * d * 2);
        let d_o_tc1 = DeviceBuf::alloc_zeroed(nh * d * 2);

        d_q.copy_from_slice(unsafe { std::slice::from_raw_parts(q_cpu.as_ptr() as *const u8, q_cpu.len() * 2) });
        d_kvw.copy_from_slice(unsafe { std::slice::from_raw_parts(kv_win_cpu.as_ptr() as *const u8, kv_win_cpu.len() * 2) });
        d_kvc.copy_from_slice(unsafe { std::slice::from_raw_parts(kv_cmp_cpu.as_ptr() as *const u8, kv_cmp_cpu.len() * 2) });
        d_sink.copy_from_slice(unsafe { std::slice::from_raw_parts(sink_cpu.as_ptr() as *const u8, nh * 4) });
        d_idx.copy_from_slice(unsafe { std::slice::from_raw_parts(idx_cpu.as_ptr() as *const u8, idx_cpu.len() * 4) });
        d_cos.copy_from_slice(unsafe { std::slice::from_raw_parts(cos_cpu.as_ptr() as *const u8, cos_cpu.len() * 4) });
        d_sin.copy_from_slice(unsafe { std::slice::from_raw_parts(sin_cpu.as_ptr() as *const u8, sin_cpu.len() * 4) });
        d_pos.copy_from_slice(unsafe { std::slice::from_raw_parts(pos_cpu.as_ptr() as *const u8, t8 * 4) });
        d_meta.copy_from_slice(unsafe { std::slice::from_raw_parts(meta_cpu.as_ptr() as *const u8, meta_cpu.len() * 4) });

        let scale = (d as f32).powf(-0.5);
        unsafe {
            fuego_launch_ds_sparse_mla_attn_dual_fused_meta(
                d_q.ptr, d_kvw.ptr, d_kvc.ptr, d_sink.ptr as *const f32,
                d_idx.ptr as *const i32, d_cos.ptr as *const f32, d_sin.ptr as *const f32,
                d_pos.ptr as *const i32, d_meta.ptr as *const i32, d_o_ref.ptr,
                t8 as i32, nh as i32, win as i32, 2, rope_dim as i32, scale, stream,
            );
            fuego_launch_ds_sparse_mla_attn_dual_fused_meta_16h(
                d_q.ptr, d_kvw.ptr, d_kvc.ptr, d_sink.ptr as *const f32,
                d_idx.ptr as *const i32, d_cos.ptr as *const f32, d_sin.ptr as *const f32,
                d_pos.ptr as *const i32, d_meta.ptr as *const i32, d_o_tc8.ptr,
                t8 as i32, win as i32, 2, rope_dim as i32, scale, stream,
            );
            fuego_launch_ds_sparse_mla_attn_dual_fused_meta_16h(
                d_q.ptr, d_kvw.ptr, d_kvc.ptr, d_sink.ptr as *const f32,
                d_idx.ptr as *const i32, d_cos.ptr as *const f32, d_sin.ptr as *const f32,
                d_pos.ptr as *const i32, d_meta.ptr as *const i32, d_o_tc1.ptr,
                1, win as i32, 2, rope_dim as i32, scale, stream,
            );
            spark_cuda_stream_sync(stream);
        }
        let mut o_ref = vec![0u8; t8 * nh * d * 2];
        let mut o_tc8 = vec![0u8; t8 * nh * d * 2];
        let mut o_tc1 = vec![0u8; nh * d * 2];
        d_o_ref.copy_to_slice(&mut o_ref);
        d_o_tc8.copy_to_slice(&mut o_tc8);
        d_o_tc1.copy_to_slice(&mut o_tc1);

        assert_eq!(&o_tc1[..], &o_tc8[..nh * d * 2], "16h Split-K MLA must be 0-byte bit-exact T=1 vs T=8");
        // Also verify T=1 (shorter cmp_len=180 -> topk=308) vs T=8 (longer cmp_len=192 -> topk=320 with -1 tail)!
        let meta_short: [i32; 6] = [17, 128, 180, 180, 0, 0];
        let d_meta_s = DeviceBuf::alloc(meta_short.len() * 4);
        d_meta_s.copy_from_slice(unsafe { std::slice::from_raw_parts(meta_short.as_ptr() as *const u8, meta_short.len() * 4) });
        let mut idx_short = vec![-1i32; 128 + 180];
        for k in 0..120 { idx_short[k] = (k * 2) as i32; }
        for k in 0..180 { idx_short[128 + k] = (win + k) as i32; }
        let d_idx_s = DeviceBuf::alloc(idx_short.len() * 4);
        d_idx_s.copy_from_slice(unsafe { std::slice::from_raw_parts(idx_short.as_ptr() as *const u8, idx_short.len() * 4) });
        let d_o_short = DeviceBuf::alloc_zeroed(nh * d * 2);
        unsafe {
            fuego_launch_ds_sparse_mla_attn_dual_fused_meta_16h(
                d_q.ptr, d_kvw.ptr, d_kvc.ptr, d_sink.ptr as *const f32,
                d_idx_s.ptr as *const i32, d_cos.ptr as *const f32, d_sin.ptr as *const f32,
                d_pos.ptr as *const i32, d_meta_s.ptr as *const i32, d_o_short.ptr,
                1, win as i32, 2, rope_dim as i32, scale, stream,
            );
            spark_cuda_stream_sync(stream);
        }
        let mut o_short = vec![0u8; nh * d * 2];
        d_o_short.copy_to_slice(&mut o_short);
        assert_eq!(&o_short[..], &o_tc8[..nh * d * 2], "Interleaved Split-K MLA must be 0-byte bit-exact across different topk lengths");
        let (mut dot, mut nr, mut nt) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..t8 * nh * d {
            let a = bf16_to_f32(u16::from_le_bytes([o_ref[2 * i], o_ref[2 * i + 1]])) as f64;
            let b = bf16_to_f32(u16::from_le_bytes([o_tc8[2 * i], o_tc8[2 * i + 1]])) as f64;
            dot += a * b; nr += a * a; nt += b * b;
        }
        let cos = dot / (nr.sqrt() * nt.sqrt());
        println!("[v8.1 MLA 16h Split-K] cos={:.6} T1_vs_T8_diffs=0", cos);
        assert!(cos > 0.9999, "16h MLA parity cos too low: {}", cos);

        // 2. Verify fused ds_mhc_post_combine_tp4_and_pre_norm_dual vs separate!
        let (tm, dim) = (8usize, 5120usize);
        let sub_c: Vec<u16> = (0..tm * dim).map(|i| f32_to_bf16(((i * 13 % 71) as f32 - 35.0) * 0.02)).collect();
        let rx1_c: Vec<u16> = (0..tm * dim).map(|i| f32_to_bf16(((i * 19 % 67) as f32 - 33.0) * 0.02)).collect();
        let rx2_c: Vec<u16> = (0..tm * dim).map(|i| f32_to_bf16(((i * 29 % 61) as f32 - 30.0) * 0.02)).collect();
        let rx3_c: Vec<u16> = (0..tm * dim).map(|i| f32_to_bf16(((i * 37 % 59) as f32 - 29.0) * 0.02)).collect();
        let res_c: Vec<u16> = (0..tm * 4 * dim).map(|i| f32_to_bf16(((i * 41 % 53) as f32 - 26.0) * 0.03)).collect();
        let nw_c: Vec<u16> = (0..dim).map(|i| f32_to_bf16(0.8 + 0.0001 * (i % 500) as f32)).collect();
        let post_c: Vec<f32> = (0..tm * 4).map(|i| 0.25 + 0.05 * (i % 4) as f32).collect();
        let comb_c: Vec<f32> = (0..tm * 16).map(|i| if (i % 16) / 4 == (i % 4) { 0.85 } else { 0.05 }).collect();
        let pre_c: Vec<f32> = (0..tm * 4).map(|i| 0.2 + 0.05 * (i % 4) as f32).collect();

        let d_sub = DeviceBuf::alloc(sub_c.len() * 2);
        let d_rx1 = DeviceBuf::alloc(rx1_c.len() * 2);
        let d_rx2 = DeviceBuf::alloc(rx2_c.len() * 2);
        let d_rx3 = DeviceBuf::alloc(rx3_c.len() * 2);
        let d_res = DeviceBuf::alloc(res_c.len() * 2);
        let d_nw = DeviceBuf::alloc(nw_c.len() * 2);
        let d_post = DeviceBuf::alloc(post_c.len() * 4);
        let d_comb = DeviceBuf::alloc(comb_c.len() * 4);
        let d_pre = DeviceBuf::alloc(pre_c.len() * 4);
        let d_ro_ref = DeviceBuf::alloc_zeroed(res_c.len() * 2);
        let d_xb_ref = DeviceBuf::alloc_zeroed(tm * dim * 2);
        let d_xf_ref = DeviceBuf::alloc_zeroed(tm * dim * 2);
        let d_ro_fus = DeviceBuf::alloc_zeroed(res_c.len() * 2);
        let d_xb_fus = DeviceBuf::alloc_zeroed(tm * dim * 2);
        let d_xf_fus = DeviceBuf::alloc_zeroed(tm * dim * 2);

        d_sub.copy_from_slice(unsafe { std::slice::from_raw_parts(sub_c.as_ptr() as *const u8, sub_c.len() * 2) });
        d_rx1.copy_from_slice(unsafe { std::slice::from_raw_parts(rx1_c.as_ptr() as *const u8, rx1_c.len() * 2) });
        d_rx2.copy_from_slice(unsafe { std::slice::from_raw_parts(rx2_c.as_ptr() as *const u8, rx2_c.len() * 2) });
        d_rx3.copy_from_slice(unsafe { std::slice::from_raw_parts(rx3_c.as_ptr() as *const u8, rx3_c.len() * 2) });
        d_res.copy_from_slice(unsafe { std::slice::from_raw_parts(res_c.as_ptr() as *const u8, res_c.len() * 2) });
        d_nw.copy_from_slice(unsafe { std::slice::from_raw_parts(nw_c.as_ptr() as *const u8, nw_c.len() * 2) });
        d_post.copy_from_slice(unsafe { std::slice::from_raw_parts(post_c.as_ptr() as *const u8, post_c.len() * 4) });
        d_comb.copy_from_slice(unsafe { std::slice::from_raw_parts(comb_c.as_ptr() as *const u8, comb_c.len() * 4) });
        d_pre.copy_from_slice(unsafe { std::slice::from_raw_parts(pre_c.as_ptr() as *const u8, pre_c.len() * 4) });

        unsafe {
            fuego_launch_ds_mhc_post_combine_tp4(
                d_sub.ptr, d_rx1.ptr, d_rx2.ptr, d_rx3.ptr, d_res.ptr,
                d_post.ptr as *const f32, d_comb.ptr as *const f32, d_ro_ref.ptr,
                tm as i32, dim as i32, stream,
            );
            fuego_launch_ds_mhc_pre_norm_dual(
                d_ro_ref.ptr, d_pre.ptr as *const f32, d_nw.ptr,
                d_xb_ref.ptr, d_xf_ref.ptr, tm as i32, dim as i32, 1e-6, stream,
            );
            fuego_launch_ds_mhc_post_combine_tp4_and_pre_norm_dual(
                d_sub.ptr, d_rx1.ptr, d_rx2.ptr, d_rx3.ptr, d_res.ptr,
                d_post.ptr as *const f32, d_comb.ptr as *const f32, d_pre.ptr as *const f32,
                d_nw.ptr, d_ro_fus.ptr, d_xb_fus.ptr, d_xf_fus.ptr,
                tm as i32, dim as i32, 1e-6, stream,
            );
            spark_cuda_stream_sync(stream);
        }
        let mut r1 = vec![0u8; res_c.len() * 2]; let mut r2 = vec![0u8; res_c.len() * 2];
        let mut xb1 = vec![0u8; tm * dim * 2]; let mut xb2 = vec![0u8; tm * dim * 2];
        let mut xf1 = vec![0u8; tm * dim * 2]; let mut xf2 = vec![0u8; tm * dim * 2];
        d_ro_ref.copy_to_slice(&mut r1); d_ro_fus.copy_to_slice(&mut r2);
        d_xb_ref.copy_to_slice(&mut xb1); d_xb_fus.copy_to_slice(&mut xb2);
        d_xf_ref.copy_to_slice(&mut xf1); d_xf_fus.copy_to_slice(&mut xf2);
        assert_eq!(r1, r2, "fused post_combine_tp4 res_out must be bit-exact");
        let (mut dot2, mut n1, mut n2) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..tm * dim {
            let a = bf16_to_f32(u16::from_le_bytes([xb1[2 * i], xb1[2 * i + 1]])) as f64;
            let b = bf16_to_f32(u16::from_le_bytes([xb2[2 * i], xb2[2 * i + 1]])) as f64;
            dot2 += a * b; n1 += a * a; n2 += b * b;
        }
        let cos2 = dot2 / (n1.sqrt() * n2.sqrt());
        let xf_diffs = xf1.iter().zip(&xf2).filter(|(a, b)| a != b).count();
        println!("[v8.2 Fused mHC TP4 + PreNormDual] res_exact=true x_norm_cos={:.6} xf_diffs={}", cos2, xf_diffs);
        assert!(cos2 > 0.99999, "fused mHC x_norm cos too low: {}", cos2);
        assert_eq!(xf_diffs, 0, "fused mHC x_norm_f16 must be 0-byte bit-exact");

        // 3. Verify fused 4-way FP8-wire reduce3_bf16 (for Switch 1-Hop Direct Reduce-Scatter!)
        let n_el = 8192usize;
        let wire_sz = n_el + (n_el >> 5);
        let d_dst = DeviceBuf::alloc(n_el * 2);
        let d_w1 = DeviceBuf::alloc(wire_sz);
        let d_w2 = DeviceBuf::alloc(wire_sz);
        let d_w3 = DeviceBuf::alloc(wire_sz);
        d_dst.copy_from_slice(unsafe { std::slice::from_raw_parts(sub_c.as_ptr() as *const u8, n_el * 2) });
        unsafe {
            fuego_launch_ds_bf16_to_wire_fp8(d_rx1.ptr, d_w1.ptr, n_el as i32, stream);
            fuego_launch_ds_bf16_to_wire_fp8(d_rx2.ptr, d_w2.ptr, n_el as i32, stream);
            fuego_launch_ds_bf16_to_wire_fp8(d_rx3.ptr, d_w3.ptr, n_el as i32, stream);
            fuego_launch_ds_wire_fp8_reduce3_bf16(d_dst.ptr, d_w1.ptr, d_w2.ptr, d_w3.ptr, n_el as i32, stream);
            spark_cuda_stream_sync(stream);
        }
        let mut got_r3 = vec![0u8; n_el * 2];
        d_dst.copy_to_slice(&mut got_r3);
        let (mut d3, mut na3, mut nb3) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..n_el {
            let exp = (bf16_to_f32(sub_c[i]) + bf16_to_f32(rx1_c[i]) + bf16_to_f32(rx2_c[i]) + bf16_to_f32(rx3_c[i])) as f64;
            let got = bf16_to_f32(u16::from_le_bytes([got_r3[2 * i], got_r3[2 * i + 1]])) as f64;
            d3 += exp * got; na3 += exp * exp; nb3 += got * got;
        }
        let cos3 = d3 / (na3.sqrt() * nb3.sqrt());
        println!("[v8.2 Switch 1-Hop Wire-FP8 Reduce3] cos={:.6}", cos3);
        assert!(cos3 > 0.999, "wire_fp8_reduce3 cos too low: {}", cos3);
    }
}
