//! Rust FFI bindings to Blackwell SM121a MAGI-2 CUDA kernels and cuBLASLt helpers.

extern crate fuego_kernels;
use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MoeTileDesc {
    pub expert_idx: i32,
    pub row_offset: i32,
    pub row_count: i32,
    pub m_local: i32,
    pub n_base: i32,
}

extern "C" {
    pub fn magi2_convrot256_bf16(
        src: *const c_void,
        dst: *mut c_void,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_rmsnorm_modality(
        x: *const c_void,
        weight: *const f32,
        out: *mut c_void,
        rows: i32,
        c: i32,
        s0: i32,
        s1: i32,
        num_mod: i32,
        do_convrot: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_rmsnorm_wide_to_f32(
        s: *const c_void,
        out: *mut f32,
        rows: i32,
        c: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_mhc_pre_proj_fused(
        s: *const c_void,
        w: *const f32,
        h_out: *mut f32,
        rows: i32,
        c: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_mhc_sinkhorn20(
        h_in: *const f32,
        bias: *const f32,
        h_pre_out: *mut c_void,
        h_post_out: *mut c_void,
        h_res_out: *mut c_void,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_mhc_mix4(
        s: *const c_void,
        h_pre: *const c_void,
        out: *mut c_void,
        rows: i32,
        c: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_mhc_post4(
        s_in: *const c_void,
        out: *const c_void,
        h_post: *const c_void,
        h_res: *const c_void,
        s_out: *mut c_void,
        rows: i32,
        c: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_swiglu7_convrot256(
        pair: *const c_void,
        out: *mut c_void,
        rows: i32,
        d: i32,
        do_convrot: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_qknorm_rope_scatter(
        qkv_mod: *const c_void,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        rope: *const f32,
        perm: *const i32,
        q_seq: *mut c_void,
        k_seq: *mut c_void,
        v_seq: *mut c_void,
        rows: i32,
        h_q: i32,
        h_kv: i32,
        rope_dim: i32,
        s0: i32,
        s1: i32,
        num_mod: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_attn_gate_gather_convrot(
        attn_seq: *const c_void,
        g_mod: *const f32,
        perm: *const i32,
        out_mod: *mut c_void,
        rows: i32,
        h_q: i32,
        do_convrot: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_moe_router_top8(
        logits: *const f32,
        bias: *const f32,
        out_ids: *mut i32,
        out_probs: *mut f32,
        s: i32,
        lh: i32,
        route_scale: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_moe_router_top8_capture(
        logits: *const f32,
        bias: *const f32,
        out_ids: *mut i32,
        out_probs: *mut f32,
        out_scores: *mut f32,
        out_sigmoid: *mut f32,
        s: i32,
        lh: i32,
        route_scale: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_unpack_convrot_w4a4_bf16(
        q: *const c_void,
        scales: *const f32,
        out: *mut c_void,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_w4a16_gemm(
        x: *const c_void,
        w: *const c_void,
        scales: *const f32,
        y: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        accum: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_moe_grouped_w4a16(
        x_sorted: *const c_void,
        w_bank: *const c_void,
        scales_bank: *const f32,
        y_sorted: *mut c_void,
        tiles: *const MoeTileDesc,
        num_tiles: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_moe_grouped_gate_up_swiglu_rot_w4a16(
        x_sorted: *const c_void,
        w_bank: *const c_void,
        scales_bank: *const f32,
        h_rot_sorted: *mut c_void,
        tiles: *const MoeTileDesc,
        num_tiles: i32,
        d: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_moe_gather_tokens(
        x_heads: *const c_void,
        order: *const i32,
        x_sorted: *mut c_void,
        s: i32,
        lh: i32,
        d: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_moe_weighted_reduce(
        y_sorted: *const c_void,
        inv_order: *const i32,
        probs: *const f32,
        out: *mut c_void,
        s: i32,
        lh: i32,
        d: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_convrot512_transpose_quant_i8(
        src_bf16: *const c_void,
        dst_i8: *mut c_void,
        dst_scales: *mut f32,
        s: i32,
        lh: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_quant_rows_i8(
        src_bf16: *const c_void,
        dst_i8: *mut c_void,
        dst_scales: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_moe_gather_tokens_i8(
        x_heads_i8: *const c_void,
        x_heads_scales: *const f32,
        order: *const i32,
        x_sorted_i8: *mut c_void,
        x_sorted_scales: *mut f32,
        s: i32,
        d: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_moe_grouped_gate_up_swiglu_rot_w4a8(
        x_sorted_i8: *const c_void,
        x_sorted_scales: *const f32,
        w_bank: *const c_void,
        scales_bank: *const f32,
        h_rot_sorted_i8: *mut c_void,
        h_rot_scales: *mut f32,
        tiles: *const MoeTileDesc,
        num_tiles: i32,
        d: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_moe_grouped_down_w4a8(
        h_sorted_i8: *const c_void,
        h_sorted_scales: *const f32,
        w_bank: *const c_void,
        scales_bank: *const f32,
        y_sorted_bf16: *mut c_void,
        tiles: *const MoeTileDesc,
        num_tiles: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_flash_attn_exact(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        sinks: *const f32,
        out: *mut c_void,
        rows: i32,
        valid: i32,
        h_q: i32,
        h_kv: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_flash_attn_snap1(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        sinks: *const f32,
        out: *mut c_void,
        rows: i32,
        valid: i32,
        h_q: i32,
        h_kv: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_snap1_init_experts() -> i32;

    pub fn magi2_snap1_convrot256_bf16(
        src: *const c_void,
        dst: *mut c_void,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_snap1_moe_gather_tokens(
        x_heads: *const c_void,
        order: *const i32,
        x_sorted: *mut c_void,
        rows: i32,
        heads: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_snap1_moe_grouped_gate_up_swiglu_rot_w4a16(
        x_sorted: *const c_void,
        w_bank: *const c_void,
        scales_bank: *const f32,
        h_rot_sorted: *mut c_void,
        tiles: *const MoeTileDesc,
        num_tiles: i32,
        d: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_snap1_moe_grouped_w4a16(
        x_sorted: *const c_void,
        w_bank: *const c_void,
        scales_bank: *const f32,
        y_sorted: *mut c_void,
        tiles: *const MoeTileDesc,
        num_tiles: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_snap1_moe_weighted_reduce(
        y_sorted: *const c_void,
        inv_order: *const i32,
        probs: *const f32,
        out: *mut c_void,
        rows: i32,
        heads: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_flash_attn_exact_fp8(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        sinks: *const f32,
        out: *mut c_void,
        kv_fp8_ws: *mut c_void,
        k_scales_ws: *mut f32,
        v_scales_ws: *mut f32,
        rows: i32,
        valid: i32,
        h_q: i32,
        h_kv: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_flash_attn_sol(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        k_mean_ws: *mut f32,
        v_mean_ws: *mut f32,
        kv_fp8_ws: *mut c_void,
        kv_stats_ws: *mut f32,
        sinks: *const f32,
        out: *mut c_void,
        rows: i32,
        valid: i32,
        h_q: i32,
        h_kv: i32,
        keep_tail_block: i32,
        alpha: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_w4_mxfp8_gemm(
        x_bf16: *const c_void,
        w_int4: *const c_void,
        weight_scale: *const f32,
        w_fp8_scratch: *mut c_void,
        s_ones_scratch: *mut u8,
        y_tmp_scratch: *mut c_void,
        y_bf16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        accum: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_cublas_attn_exact(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        sinks_host: *const f32,
        out: *mut c_void,
        ws: *mut c_void,
        rows: i32,
        valid: i32,
        h_q: i32,
        h_kv: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_f32_gemm_nt(
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        beta: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_bf16_gemm_nt(
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        beta: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_fp8_w4_gemm_nt(
        x_bf16: *const c_void,
        w_int4: *const c_void,
        w_scales: *const f32,
        scratch_fp8: *mut c_void,
        x_scales_scratch: *mut f32,
        tmp_out_bf16: *mut c_void,
        y_bf16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        accum: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_bf16_to_f32(src: *const c_void, dst: *mut f32, n: usize, stream: *mut c_void) -> i32;
    pub fn magi2_f32_to_bf16(src: *const f32, dst: *mut c_void, n: usize, stream: *mut c_void) -> i32;
    pub fn magi2_permute_rows_bf16(
        src: *const c_void,
        idx_map: *const i32,
        dst: *mut c_void,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn magi2_pack_seq_to_head(
        src: *const c_void,
        dst: *mut c_void,
        rows: i32,
        world: i32,
        chunk_elems: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn magi2_unpack_head_to_seq(
        src: *const c_void,
        dst: *mut c_void,
        rows: i32,
        world: i32,
        chunk_elems: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn magi2_add_bias_f32(
        y: *mut f32,
        bias: *const f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn magi2_write_time_features(
        tf: *const f32,
        hidden: *mut c_void,
        rows: i32,
        wide: i32,
        tf_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
    pub fn cudaFree(dev_ptr: *mut c_void) -> i32;
    pub fn cudaMemset(dev_ptr: *mut c_void, value: i32, size: usize) -> i32;
    pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
    pub fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, count: usize, kind: i32, stream: *mut c_void) -> i32;
    pub fn cudaDeviceSynchronize() -> i32;
    pub fn cudaEventCreate(event: *mut *mut c_void) -> i32;
    pub fn cudaEventDestroy(event: *mut c_void) -> i32;
    pub fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> i32;
    pub fn cudaEventSynchronize(event: *mut c_void) -> i32;
    pub fn cudaEventElapsedTime(ms: *mut f32, start: *mut c_void, end: *mut c_void) -> i32;
}

pub const CUDA_MEMCPY_H2D: i32 = 1;
pub const CUDA_MEMCPY_D2H: i32 = 2;
pub const CUDA_MEMCPY_D2D: i32 = 3;
const CUDA_ERROR_MEMORY_ALLOCATION: i32 = 2;

fn gpu_memory_hint() -> String {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok();
    memory_hint(meminfo.as_deref())
}

fn memory_hint(meminfo: Option<&str>) -> String {
    let mut free = "unavailable";
    let mut cached = "unavailable";
    for line in meminfo.into_iter().flat_map(str::lines) {
        let mut fields = line.split_ascii_whitespace();
        let value = match fields.next() {
            Some("MemFree:") => &mut free,
            Some("Cached:") => &mut cached,
            _ => continue,
        };
        if let (Some(kib), Some("kB")) = (fields.next(), fields.next()) {
            if kib.parse::<u64>().is_ok() {
                *value = kib;
            }
        }
        if free != "unavailable" && cached != "unavailable" {
            break;
        }
    }
    format!("MemFree={free} Cached={cached} (KiB). If large files were just read, release the file cache for those files or wait before retrying.")
}

pub(crate) fn cuda_alloc_error(operation: std::fmt::Arguments<'_>, rc: i32) -> String {
    let mut error = format!("{operation} failed rc={rc}");
    if rc == CUDA_ERROR_MEMORY_ALLOCATION {
        error.push_str("; ");
        error.push_str(&gpu_memory_hint());
    }
    error
}

pub struct DevBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

impl DevBuf {
    pub fn alloc(bytes: usize) -> Result<Self, String> {
        let mut ptr = std::ptr::null_mut();
        let rc = unsafe { cudaMalloc(&mut ptr, bytes.max(16)) };
        if rc != 0 {
            return Err(cuda_alloc_error(format_args!("cudaMalloc({bytes})"), rc));
        }
        Ok(Self { ptr, bytes })
    }

    pub fn zero(&self) -> Result<(), String> {
        let rc = unsafe { cudaMemset(self.ptr, 0, self.bytes) };
        if rc != 0 {
            return Err(format!("cudaMemset failed rc={rc}"));
        }
        Ok(())
    }

    fn at(&self, offset: usize, bytes: usize) -> *mut c_void {
        assert!(offset <= self.bytes && bytes <= self.bytes - offset);
        unsafe { self.ptr.cast::<u8>().add(offset).cast() }
    }

    pub fn upload(&self, data: &[u8]) -> Result<(), String> {
        self.upload_at(0, data)
    }

    pub fn upload_at(&self, offset: usize, data: &[u8]) -> Result<(), String> {
        let dst = self.at(offset, data.len());
        let rc = unsafe { cudaMemcpy(dst, data.as_ptr().cast(), data.len(), CUDA_MEMCPY_H2D) };
        if rc != 0 {
            return Err(format!("cudaMemcpy H2D failed rc={rc}"));
        }
        Ok(())
    }

    pub fn copy_from(
        &self,
        dst_offset: usize,
        src: &Self,
        src_offset: usize,
        bytes: usize,
    ) -> Result<(), String> {
        let dst_ptr = self.at(dst_offset, bytes);
        let src_ptr = src.at(src_offset, bytes);
        assert!(self.ptr != src.ptr || dst_offset.abs_diff(src_offset) >= bytes);
        let rc = unsafe { cudaMemcpy(dst_ptr, src_ptr, bytes, CUDA_MEMCPY_D2D) };
        if rc != 0 {
            return Err(format!("cudaMemcpy D2D failed rc={rc}"));
        }
        Ok(())
    }

    pub fn download(&self, dst: &mut [u8]) -> Result<(), String> {
        self.download_at(0, dst)
    }

    pub fn download_at(&self, offset: usize, dst: &mut [u8]) -> Result<(), String> {
        let src = self.at(offset, dst.len());
        let rc = unsafe { cudaMemcpy(dst.as_mut_ptr().cast(), src, dst.len(), CUDA_MEMCPY_D2H) };
        if rc != 0 {
            return Err(format!("cudaMemcpy D2H failed rc={rc}"));
        }
        Ok(())
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { cudaFree(self.ptr) };
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn cuda_allocation_error_does_not_blame_memory_for_another_status() {
        let error = super::cuda_alloc_error(format_args!("cudaMalloc(cuBLASLt FP8 workspace)"), 700);
        assert_eq!(error, "cudaMalloc(cuBLASLt FP8 workspace) failed rc=700");
    }

    use super::memory_hint;

    #[test]
    fn memory_hint_still_gives_remedy_without_meminfo() {
        let expected = "MemFree=unavailable Cached=unavailable (KiB). If large files were just read, release the file cache for those files or wait before retrying.";
        assert_eq!(memory_hint(None), expected);
        assert_eq!(
            memory_hint(Some("MemAvailable: 600 kB\nSwapCached: 99 kB\nMemFree: 42 kB\n")),
            "MemFree=42 Cached=unavailable (KiB). If large files were just read, release the file cache for those files or wait before retrying."
        );
    }
}
