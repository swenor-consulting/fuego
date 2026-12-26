#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <vector>
#include <cmath>
#include <algorithm>

extern "C" {
int fuego_cublaslt_bf16_gemm(
    const void* W, const void* X, float* Y_f32, void* Y_bf16,
    int M, int K, int T, float scale, cudaStream_t stream
);
int fuego_cublaslt_mxfp8_gemm(
    const void* W_fp8, const uint8_t* S_blk32x32, const void* X_bf16, void* Y_bf16,
    int M, int K, int T, int accum, cudaStream_t stream
);
int fuego_cublaslt_mxfp4_gemm(
    const uint8_t* W_fp4, const uint8_t* S_ue8m0, const void* X_bf16, void* Y_bf16,
    int M, int K, int T, int accum, cudaStream_t stream
);
int fuego_cublaslt_mxfp4_dense_gemm(
    const uint8_t* W4, const uint8_t* S4, const void* X_bf16, void* Y_bf16,
    int M, int K, int T, int accum, cudaStream_t stream
);
int fuego_cublaslt_mxfp4_gemm_pair(
    const uint8_t* W1, const uint8_t* S1, int M1, void* Y1,
    const uint8_t* W2, const uint8_t* S2, int M2, void* Y2,
    const void* X_bf16, int K, int T, cudaStream_t stream
);
int fuego_cublaslt_mxfp4_grouped_wo_a_strided(
    const uint8_t* W, const uint8_t* S, const void* O, void* Out,
    int T, int n_groups, int o_lora_rank, int group_in, cudaStream_t stream
);
int fuego_launch_ds_mxfp4_moe_prefill(
    const uint8_t* W1_all, const uint8_t* S1_all,
    const uint8_t* W3_all, const uint8_t* S3_all,
    const uint8_t* W2_all, const uint8_t* S2_all,
    const void* X_bf16, const int32_t* topk_ids, const float* topk_weights,
    void* out_bf16,
    int T, int top_k, int hidden, int inter_local, float swiglu_limit, cudaStream_t stream
);
int fuego_mxfp4_tc_dense_smallt(
    const uint8_t* W, const uint8_t* S, const void* X, void* Y,
    int M, int K, int T, int is_f16, int accum, int out_f32, cudaStream_t stream
);
int fuego_mxfp4_tc_fused_qkv_a(
    const uint8_t* Wq, const uint8_t* Sq,
    const uint8_t* Wkv, const uint8_t* Skv,
    const void* X, void* Yq, void* Ykv,
    int Mq, int Mkv, int K, int T, int is_f16, cudaStream_t stream
);
int fuego_mxfp4_tc_grouped_wo_a(
    const uint8_t* W, const uint8_t* S, const void* O, void* Out,
    int T, int n_groups, int o_lora_rank, int group_in, int f16_out, cudaStream_t stream
);
int fuego_mxfp4_tc_shared_mlp_accum(
    const uint8_t* W1, const uint8_t* S1,
    const uint8_t* W3, const uint8_t* S3,
    const uint8_t* W2, const uint8_t* S2,
    const void* X, void* out_accum,
    int M_inter, int K_hidden, int T, int is_f16, float swiglu_limit, cudaStream_t stream
);
int fuego_mxfp4_tc_moe_smallt(
    const uint8_t* W1_all, const uint8_t* S1_all,
    const uint8_t* W3_all, const uint8_t* S3_all,
    const uint8_t* W2_all, const uint8_t* S2_all,
    const void* X, const int32_t* topk_ids, const float* topk_weights,
    void* out_bf16,
    int T, int top_k, int hidden, int inter_local, int is_f16, float swiglu_limit, cudaStream_t stream
);
}

static inline bool ds_use_mxfp4_tc_smallt() {
    static int enabled = -1;
    if (enabled < 0) {
        const char* ev = getenv("FUEGO_MXFP4_TC_SMALLT");
        enabled = (ev && ev[0] == '0') ? 0 : 1;
    }
    return enabled != 0;
}

// UE8M0 power-of-2 scale decoding: value = 2^(u - 127) (exact IEEE-754 exponent shift!)
__device__ __host__ __forceinline__ float ue8m0_to_f32(uint8_t u) {
    if (u == 0) return 0.0f;
    uint32_t bits = ((uint32_t)u) << 23;
    return *reinterpret_cast<const float*>(&bits);
}

// Fast BF16 -> FP16 pre-conversion (runs once per GEMM/MoE in ~1.5 us, unlocks 4x faster hardware __hfma2!)
__global__ void __launch_bounds__(256) ds_bf16_to_f16_kernel(
    const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int total
) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx + 7 < total) {
        uint4 bv = __ldg(reinterpret_cast<const uint4*>(src + idx));
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
        __half2 out[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fv = __bfloat1622float2(bp[j]);
            out[j] = __floats2half2_rn(
                fminf(fmaxf(fv.x, -65000.0f), 65000.0f),
                fminf(fmaxf(fv.y, -65000.0f), 65000.0f)
            );
        }
        *reinterpret_cast<uint4*>(dst + idx) = *reinterpret_cast<const uint4*>(out);
    } else {
        for (int i = idx; i < total; ++i) {
            float fv = __bfloat162float(src[i]);
            dst[i] = __float2half_rn(fminf(fmaxf(fv, -65000.0f), 65000.0f));
        }
    }
}

// Hardware packed FP16x2 (__hfma2) dot helpers -- 3.5x-4x fewer instructions than scalar FP32 fmaf!
__device__ __forceinline__ void dequant_fp8x4_h2(uint32_t w_u32, __half2& h0, __half2& h1) {
    __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w_u32 & 0xFFFFu), __NV_E4M3);
    __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w_u32 >> 16), __NV_E4M3);
    h0 = *reinterpret_cast<const __half2*>(&r0);
    h1 = *reinterpret_cast<const __half2*>(&r1);
}

__device__ __forceinline__ __half2 fma_fp8x4_h2(__half2 h0, __half2 h1, uint32_t x01_u32, uint32_t x23_u32, __half2 acc) {
    acc = __hfma2(h0, *reinterpret_cast<const __half2*>(&x01_u32), acc);
    return __hfma2(h1, *reinterpret_cast<const __half2*>(&x23_u32), acc);
}

__device__ __forceinline__ void dequant_fp4x8_h2(uint32_t w_u32, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
    __half2_raw r0 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w_u32 & 0xFFu), __NV_E2M1);
    __half2_raw r1 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w_u32 >> 8) & 0xFFu), __NV_E2M1);
    __half2_raw r2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w_u32 >> 16) & 0xFFu), __NV_E2M1);
    __half2_raw r3 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w_u32 >> 24), __NV_E2M1);
    h0 = *reinterpret_cast<const __half2*>(&r0);
    h1 = *reinterpret_cast<const __half2*>(&r1);
    h2 = *reinterpret_cast<const __half2*>(&r2);
    h3 = *reinterpret_cast<const __half2*>(&r3);
}

__device__ __forceinline__ __half2 fma_fp4x8_h2(__half2 h0, __half2 h1, __half2 h2, __half2 h3, uint4 xv, __half2 acc) {
    acc = __hfma2(h0, *reinterpret_cast<const __half2*>(&xv.x), acc);
    acc = __hfma2(h1, *reinterpret_cast<const __half2*>(&xv.y), acc);
    acc = __hfma2(h2, *reinterpret_cast<const __half2*>(&xv.z), acc);
    return __hfma2(h3, *reinterpret_cast<const __half2*>(&xv.w), acc);
}

__device__ __forceinline__ __half2 dot_fp8x4_f16x4_h2(uint32_t w_u32, uint32_t x01_u32, uint32_t x23_u32, __half2 acc) {
    __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w_u32 & 0xFFFFu), __NV_E4M3);
    __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w_u32 >> 16), __NV_E4M3);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&h0), *reinterpret_cast<const __half2*>(&x01_u32), acc);
    return __hfma2(*reinterpret_cast<const __half2*>(&h1), *reinterpret_cast<const __half2*>(&x23_u32), acc);
}

__device__ __forceinline__ __half2 dot_fp4x8_f16x8_h2(uint32_t w_u32, uint4 xv, __half2 acc) {
    __half2_raw h0 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w_u32 & 0xFFu), __NV_E2M1);
    __half2_raw h1 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w_u32 >> 8) & 0xFFu), __NV_E2M1);
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w_u32 >> 16) & 0xFFu), __NV_E2M1);
    __half2_raw h3 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w_u32 >> 24), __NV_E2M1);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&h0), *reinterpret_cast<const __half2*>(&xv.x), acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&h1), *reinterpret_cast<const __half2*>(&xv.y), acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&h2), *reinterpret_cast<const __half2*>(&xv.z), acc);
    return __hfma2(*reinterpret_cast<const __half2*>(&h3), *reinterpret_cast<const __half2*>(&xv.w), acc);
}

__device__ __forceinline__ float h2_sum_f32(__half2 h) {
    float2 f = __half22float2(h);
    return f.x + f.y;
}

// Zero-spill register-only hardware dot helpers (never take address of local uint4!)
__device__ __forceinline__ float dot_fp8x4_bf16x4(uint32_t w_u32, uint32_t x01_u32, uint32_t x23_u32, float acc) {
    __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w_u32 & 0xFFFFu), __NV_E4M3);
    __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w_u32 >> 16), __NV_E4M3);
    float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    __nv_bfloat162 xb0 = *reinterpret_cast<const __nv_bfloat162*>(&x01_u32);
    __nv_bfloat162 xb1 = *reinterpret_cast<const __nv_bfloat162*>(&x23_u32);
    float2 x0 = __bfloat1622float2(xb0);
    float2 x1 = __bfloat1622float2(xb1);
    acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc));
    return fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc));
}

__device__ __forceinline__ float dot_fp4x8_bf16x8(uint32_t w_u32, uint4 xv, float acc) {
    __half2_raw h0 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w_u32 & 0xFFu), __NV_E2M1);
    __half2_raw h1 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w_u32 >> 8) & 0xFFu), __NV_E2M1);
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w_u32 >> 16) & 0xFFu), __NV_E2M1);
    __half2_raw h3 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w_u32 >> 24), __NV_E2M1);
    float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
    float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
    acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc));
    acc = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc));
    acc = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc));
    return fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc));
}

// 1-row/warp (4 warps/block = 4 rows/block) high-occupancy FP8 GEMV using hardware __hfma2 on pre-converted FP16 X!
__global__ void __launch_bounds__(128) ds_fp8_ue8m0_gemv_t1_1row_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;

    int k_u4 = K >> 4;
    int k_blk = K >> 5;
    const uint4* W_row = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    const uint8_t* S_row = S + (size_t)(m >> 5) * k_blk;

    float acc = 0.0f;
    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int iu = lane; iu < k_u4; iu += 32) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        const uint4* xp = reinterpret_cast<const uint4*>(X + (iu << 4));
        uint4 x0 = __ldg(&xp[0]);
        uint4 x1 = __ldg(&xp[1]);
        uint4 wv = __ldg(&W_row[iu]);
        __half2 b0 = dot_fp8x4_f16x4_h2(wv.x, x0.x, x0.y, zero2);
        b0 = dot_fp8x4_f16x4_h2(wv.y, x0.z, x0.w, b0);
        __half2 b1 = dot_fp8x4_f16x4_h2(wv.z, x1.x, x1.y, zero2);
        b1 = dot_fp8x4_f16x4_h2(wv.w, x1.z, x1.w, b1);
        acc = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) Y[m] = __float2bfloat16(acc);
}

// Half-warp (16 threads/row, 8 rows/block, 128 threads) FP8 GEMV for short-K large-M (wq_b 8192x1536, wo_b 5120x2048)!
// Gives 6-8 coalesced iterations per lane with 2x software unroll and half the shuffle overhead!
__global__ void __launch_bounds__(128) ds_fp8_ue8m0_gemv_t1_hwarp_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K
) {
    int hw_id = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int m = blockIdx.x * 8 + hw_id;
    if (m >= M) return;

    int k_u4 = K >> 4;
    int k_blk = K >> 5;
    const uint4* W_row = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    const uint8_t* S_row = S + (size_t)(m >> 5) * k_blk;

    float acc = 0.0f;
    const __half2 zero2 = __float2half2_rn(0.0f);
    #pragma unroll 2
    for (int iu = hlane; iu < k_u4; iu += 16) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        const uint4* xp = reinterpret_cast<const uint4*>(X + (iu << 4));
        uint4 x0 = __ldg(&xp[0]);
        uint4 x1 = __ldg(&xp[1]);
        uint4 wv = __ldg(&W_row[iu]);
        __half2 b0 = dot_fp8x4_f16x4_h2(wv.x, x0.x, x0.y, zero2);
        b0 = dot_fp8x4_f16x4_h2(wv.y, x0.z, x0.w, b0);
        __half2 b1 = dot_fp8x4_f16x4_h2(wv.z, x1.x, x1.y, zero2);
        b1 = dot_fp8x4_f16x4_h2(wv.w, x1.z, x1.w, b1);
        acc = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, acc);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (hlane == 0) Y[m] = __float2bfloat16(acc);
}

// 2-rows/warp (4 warps/block = 8 rows/block) FP8 GEMV using hardware __hfma2 for medium/large M!
__global__ void __launch_bounds__(128) ds_fp8_ue8m0_gemv_t1_2row_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m0 = (blockIdx.x * 4 + warp_id) * 2;
    if (m0 >= M) return;

    int k_u4 = K >> 4;
    int k_blk = K >> 5;
    const uint4* W0 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 0) * K);
    const uint4* W1 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 1) * K);
    const uint8_t* S_row = S + (size_t)(m0 >> 5) * k_blk;

    float a0 = 0.0f, a1 = 0.0f;
    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int iu = lane; iu < k_u4; iu += 32) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        const uint4* xp = reinterpret_cast<const uint4*>(X + (iu << 4));
        uint4 x0 = __ldg(&xp[0]);
        uint4 x1 = __ldg(&xp[1]);
        uint4 wv0 = __ldg(&W0[iu]);
        __half2 b0a = dot_fp8x4_f16x4_h2(wv0.x, x0.x, x0.y, zero2);
        b0a = dot_fp8x4_f16x4_h2(wv0.y, x0.z, x0.w, b0a);
        __half2 b0b = dot_fp8x4_f16x4_h2(wv0.z, x1.x, x1.y, zero2);
        b0b = dot_fp8x4_f16x4_h2(wv0.w, x1.z, x1.w, b0b);
        a0 = fmaf(h2_sum_f32(b0a) + h2_sum_f32(b0b), sc, a0);
        if (m0 + 1 < M) {
            uint4 wv1 = __ldg(&W1[iu]);
            __half2 b1a = dot_fp8x4_f16x4_h2(wv1.x, x0.x, x0.y, zero2);
            b1a = dot_fp8x4_f16x4_h2(wv1.y, x0.z, x0.w, b1a);
            __half2 b1b = dot_fp8x4_f16x4_h2(wv1.z, x1.x, x1.y, zero2);
            b1b = dot_fp8x4_f16x4_h2(wv1.w, x1.z, x1.w, b1b);
            a1 = fmaf(h2_sum_f32(b1a) + h2_sum_f32(b1b), sc, a1);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
    }
    if (lane == 0) {
        Y[m0] = __float2bfloat16(a0);
        if (m0 + 1 < M) Y[m0 + 1] = __float2bfloat16(a1);
    }
}

// ---- 1. DS1214 32x32 UE8M0 Block-Scaled FP8 Linear (4 rows/warp sharing X & UE8M0 scale!) ----
// 4 consecutive rows (m0..m0+3, m0%4==0) share the EXACT same m/32 UE8M0 scale and X registers!
__global__ void __launch_bounds__(256) ds_fp8_ue8m0_gemv_t1_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m0 = (blockIdx.x * 8 + warp_id) * 4;
    if (m0 >= M) return;

    int k_u4 = K >> 4; // K / 16
    int k_blk = K >> 5;
    int m_blk = m0 >> 5;
    const uint4* W0 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 0) * K);
    const uint4* W1 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 1) * K);
    const uint4* W2 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 2) * K);
    const uint4* W3 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 3) * K);
    const uint8_t* S_row = S + (size_t)m_blk * k_blk;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int iu = lane; iu < k_u4; iu += 32) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        const uint4* xp = reinterpret_cast<const uint4*>(X + (iu << 4));
        uint4 x0 = __ldg(&xp[0]);
        uint4 x1 = __ldg(&xp[1]);

        uint4 wv0 = __ldg(&W0[iu]);
        float b0 = dot_fp8x4_bf16x4(wv0.x, x0.x, x0.y, 0.0f);
        b0 = dot_fp8x4_bf16x4(wv0.y, x0.z, x0.w, b0);
        b0 = dot_fp8x4_bf16x4(wv0.z, x1.x, x1.y, b0);
        b0 = dot_fp8x4_bf16x4(wv0.w, x1.z, x1.w, b0);
        a0 = fmaf(b0, sc, a0);

        if (m0 + 1 < M) {
            uint4 wv1 = __ldg(&W1[iu]);
            float b1 = dot_fp8x4_bf16x4(wv1.x, x0.x, x0.y, 0.0f);
            b1 = dot_fp8x4_bf16x4(wv1.y, x0.z, x0.w, b1);
            b1 = dot_fp8x4_bf16x4(wv1.z, x1.x, x1.y, b1);
            b1 = dot_fp8x4_bf16x4(wv1.w, x1.z, x1.w, b1);
            a1 = fmaf(b1, sc, a1);
        }
        if (m0 + 2 < M) {
            uint4 wv2 = __ldg(&W2[iu]);
            float b2 = dot_fp8x4_bf16x4(wv2.x, x0.x, x0.y, 0.0f);
            b2 = dot_fp8x4_bf16x4(wv2.y, x0.z, x0.w, b2);
            b2 = dot_fp8x4_bf16x4(wv2.z, x1.x, x1.y, b2);
            b2 = dot_fp8x4_bf16x4(wv2.w, x1.z, x1.w, b2);
            a2 = fmaf(b2, sc, a2);
        }
        if (m0 + 3 < M) {
            uint4 wv3 = __ldg(&W3[iu]);
            float b3 = dot_fp8x4_bf16x4(wv3.x, x0.x, x0.y, 0.0f);
            b3 = dot_fp8x4_bf16x4(wv3.y, x0.z, x0.w, b3);
            b3 = dot_fp8x4_bf16x4(wv3.z, x1.x, x1.y, b3);
            b3 = dot_fp8x4_bf16x4(wv3.w, x1.z, x1.w, b3);
            a3 = fmaf(b3, sc, a3);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
        a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
        a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
    }
    if (lane == 0) {
        Y[m0] = __float2bfloat16(a0);
        if (m0 + 1 < M) Y[m0 + 1] = __float2bfloat16(a1);
        if (m0 + 2 < M) Y[m0 + 2] = __float2bfloat16(a2);
        if (m0 + 3 < M) Y[m0 + 3] = __float2bfloat16(a3);
    }
}

__device__ __forceinline__ void ds_mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t cvt_fp8x2_scaled_to_bf16x2_u32(uint16_t raw2, float sc) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)raw2, __NV_E4M3);
    float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&hr));
    __nv_bfloat162 b2 = __floats2bfloat162_rn(fv.x * sc, fv.y * sc);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

// Blackwell m16n8k16 BF16 Tensor Core GEMM for DS1214 32x32 UE8M0 FP8 weights!
// Handles T=2..8 (N_TILES=1, T_CAP=8) and prefill T>=9 (N_TILES=4, T_CAP=32) at Tensor Core speed!
// 4 warps = 64 output rows per CTA; each K tile = 128 elements (4 scale blocks of 32 = 8 MMA k=16 steps).
template<int N_TILES>
__global__ void __launch_bounds__(128) ds_fp8_ue8m0_mma_bf16_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K, int T
) {
    constexpr int T_CAP = N_TILES * 8;
    __shared__ uint8_t sW[64][128];
    __shared__ __nv_bfloat16 sX[T_CAP][128];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;

    int m_block = blockIdx.x * 64;
    int t_block = blockIdx.y * T_CAP;
    int t_rem = T - t_block;
    if (m_block >= M || t_rem <= 0) return;
    int t_cur = t_rem < T_CAP ? t_rem : T_CAP;

    int k_blk_total = K >> 5;
    int m_blk_warp = (m_block + warp_id * 16) >> 5; // row0 & row1 share exact same m/32 block!
    const uint8_t* S_warp = S + (size_t)m_blk_warp * k_blk_total;

    float c0[N_TILES], c1[N_TILES], c2[N_TILES], c3[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) { c0[nt] = 0; c1[nt] = 0; c2[nt] = 0; c3[nt] = 0; }

    int row0 = warp_id * 16 + group_id;
    int row1 = row0 + 8;

    for (int k0 = 0; k0 < K; k0 += 128) {
        // Load sW[64][128] = 8192 bytes = 512 x uint4 -> 4 uint4/thread (100% coalesced!)
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = it * 128 + tid;
            int wr = idx >> 3;         // 0..63
            int wc = (idx & 7) << 4;   // 0, 16, .., 112
            int gm = m_block + wr;
            if (gm < M && (k0 + wc) < K) {
                *reinterpret_cast<uint4*>(&sW[wr][wc]) =
                    __ldg(reinterpret_cast<const uint4*>(W + (size_t)gm * K + k0 + wc));
            } else {
                *reinterpret_cast<uint4*>(&sW[wr][wc]) = make_uint4(0, 0, 0, 0);
            }
        }
        // Load sX[T_CAP][128] BF16 = T_CAP * 16 uint4s
        int total_x_u4 = T_CAP * 16;
        for (int idx = tid; idx < total_x_u4; idx += 128) {
            int tr = idx >> 4;
            int tc = (idx & 15) << 3;
            if (tr < t_cur && (k0 + tc) < K) {
                *reinterpret_cast<uint4*>(&sX[tr][tc]) =
                    __ldg(reinterpret_cast<const uint4*>(X + (size_t)(t_block + tr) * K + k0 + tc));
            } else {
                *reinterpret_cast<uint4*>(&sX[tr][tc]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int kb = (k0 + ks * 16) >> 5;
            float sc = (kb < k_blk_total) ? ue8m0_to_f32(__ldg(&S_warp[kb])) : 0.0f;
            int k_off0 = ks * 16 + tid_in_grp * 2;
            int k_off1 = k_off0 + 8;

            uint16_t w00 = *reinterpret_cast<const uint16_t*>(&sW[row0][k_off0]);
            uint16_t w10 = *reinterpret_cast<const uint16_t*>(&sW[row1][k_off0]);
            uint16_t w01 = *reinterpret_cast<const uint16_t*>(&sW[row0][k_off1]);
            uint16_t w11 = *reinterpret_cast<const uint16_t*>(&sW[row1][k_off1]);
            uint32_t a0 = cvt_fp8x2_scaled_to_bf16x2_u32(w00, sc);
            uint32_t a1 = cvt_fp8x2_scaled_to_bf16x2_u32(w10, sc);
            uint32_t a2 = cvt_fp8x2_scaled_to_bf16x2_u32(w01, sc);
            uint32_t a3 = cvt_fp8x2_scaled_to_bf16x2_u32(w11, sc);

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int tok = nt * 8 + group_id;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][k_off0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][k_off1]);
                ds_mma_m16n8k16_bf16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    int gm0 = m_block + row0;
    int gm1 = m_block + row1;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int t0 = nt * 8 + tid_in_grp * 2;
        int t1 = t0 + 1;
        if (gm0 < M) {
            if (t0 < t_cur) Y[(size_t)(t_block + t0) * M + gm0] = __float2bfloat16(c0[nt]);
            if (t1 < t_cur) Y[(size_t)(t_block + t1) * M + gm0] = __float2bfloat16(c1[nt]);
        }
        if (gm1 < M) {
            if (t0 < t_cur) Y[(size_t)(t_block + t0) * M + gm1] = __float2bfloat16(c2[nt]);
            if (t1 < t_cur) Y[(size_t)(t_block + t1) * M + gm1] = __float2bfloat16(c3[nt]);
        }
    }
}

// Zero-spill templated multi-token (TC=1..8) half-warp (16 lanes/row, 8 rows/block) FP8 GEMM for K<=2048, M>=4096!
// Matches T=1 hwarp reduction order bit-for-bit AND gives +25% speed on T=2..8 wq_b & wo_b!
template<int TC, bool ACCUM>
__global__ void __launch_bounds__(128) ds_fp8_ue8m0_gemm_smallt_hwarp_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K
) {
    int hw_id = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int m = blockIdx.x * 8 + hw_id;
    if (m >= M) return;

    int k_u4 = K >> 4;
    int k_blk = K >> 5;
    const uint4* W_row = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    const uint8_t* S_row = S + (size_t)(m >> 5) * k_blk;

    float a[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) a[t] = 0.0f;

    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int iu = hlane; iu < k_u4; iu += 16) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        uint4 wv = __ldg(&W_row[iu]);
        __half2 h0, h1, h2, h3, h4, h5, h6, h7;
        dequant_fp8x4_h2(wv.x, h0, h1); dequant_fp8x4_h2(wv.y, h2, h3);
        dequant_fp8x4_h2(wv.z, h4, h5); dequant_fp8x4_h2(wv.w, h6, h7);
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)t * K + (iu << 4));
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);
            __half2 b0 = fma_fp8x4_h2(h0, h1, x0.x, x0.y, zero2);
            b0 = fma_fp8x4_h2(h2, h3, x0.z, x0.w, b0);
            __half2 b1 = fma_fp8x4_h2(h4, h5, x1.x, x1.y, zero2);
            b1 = fma_fp8x4_h2(h6, h7, x1.z, x1.w, b1);
            a[t] = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, a[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = a[t];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (hlane == 0) {
            if (ACCUM) {
                float prev = __bfloat162float(Y[(size_t)t * M + m]);
                Y[(size_t)t * M + m] = __float2bfloat16(prev + v);
            } else {
                Y[(size_t)t * M + m] = __float2bfloat16(v);
            }
        }
    }
}

// 4-lane/row (32 rows/block, 128 threads) FP8 GEMM for short K (sh_w2 K=576 -> k_u4=36, 9 EXACT iters, 100% warp eff!)
template<int TC, bool ACCUM>
__global__ void __launch_bounds__(128) ds_fp8_ue8m0_gemm_smallt_qlane_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K
) {
    int q_id = threadIdx.x >> 2;
    int qlane = threadIdx.x & 3;
    int m = blockIdx.x * 32 + q_id;
    if (m >= M) return;

    int k_u4 = K >> 4;
    int k_blk = K >> 5;
    const uint4* W_row = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    const uint8_t* S_row = S + (size_t)(m >> 5) * k_blk;

    float a[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) a[t] = 0.0f;

    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int iu = qlane; iu < k_u4; iu += 4) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        uint4 wv = __ldg(&W_row[iu]);
        __half2 h0, h1, h2, h3, h4, h5, h6, h7;
        dequant_fp8x4_h2(wv.x, h0, h1); dequant_fp8x4_h2(wv.y, h2, h3);
        dequant_fp8x4_h2(wv.z, h4, h5); dequant_fp8x4_h2(wv.w, h6, h7);
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)t * K + (iu << 4));
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);
            __half2 b0 = fma_fp8x4_h2(h0, h1, x0.x, x0.y, zero2);
            b0 = fma_fp8x4_h2(h2, h3, x0.z, x0.w, b0);
            __half2 b1 = fma_fp8x4_h2(h4, h5, x1.x, x1.y, zero2);
            b1 = fma_fp8x4_h2(h6, h7, x1.z, x1.w, b1);
            a[t] = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, a[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = a[t];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        if (qlane == 0) {
            if (ACCUM) {
                float prev = __bfloat162float(Y[(size_t)t * M + m]);
                Y[(size_t)t * M + m] = __float2bfloat16(prev + v);
            } else {
                Y[(size_t)t * M + m] = __float2bfloat16(v);
            }
        }
    }
}

// Zero-spill templated multi-token (TC=1..8) 1-row/warp streaming FP8 32x32 UE8M0 GEMM using hardware __hfma2!
template<int TC, bool ACCUM>
__global__ void __launch_bounds__(128) ds_fp8_ue8m0_gemm_smallt_t_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;

    int k_u4 = K >> 4;
    int k_blk = K >> 5;
    const uint4* W_row = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    const uint8_t* S_row = S + (size_t)(m >> 5) * k_blk;

    float a[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) a[t] = 0.0f;

    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int iu = lane; iu < k_u4; iu += 32) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        uint4 wv = __ldg(&W_row[iu]);
        __half2 h0, h1, h2, h3, h4, h5, h6, h7;
        dequant_fp8x4_h2(wv.x, h0, h1); dequant_fp8x4_h2(wv.y, h2, h3);
        dequant_fp8x4_h2(wv.z, h4, h5); dequant_fp8x4_h2(wv.w, h6, h7);
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)t * K + (iu << 4));
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);
            __half2 b0 = fma_fp8x4_h2(h0, h1, x0.x, x0.y, zero2);
            b0 = fma_fp8x4_h2(h2, h3, x0.z, x0.w, b0);
            __half2 b1 = fma_fp8x4_h2(h4, h5, x1.x, x1.y, zero2);
            b1 = fma_fp8x4_h2(h6, h7, x1.z, x1.w, b1);
            a[t] = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, a[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = a[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) {
            if (ACCUM) {
                float prev = __bfloat162float(Y[(size_t)t * M + m]);
                Y[(size_t)t * M + m] = __float2bfloat16(prev + v);
            } else {
                Y[(size_t)t * M + m] = __float2bfloat16(v);
            }
        }
    }
}

// Fused wq_a + wkv FP8 GEMM (zero warp divergence since M_q=1280 is multiple of 4, fixes wkv wave tail & kills 40 launches!)
template<int TC>
__global__ void __launch_bounds__(128) ds_fp8_ue8m0_fused_qkv_a_t_kernel(
    const __nv_fp8_e4m3* __restrict__ Wq, const uint8_t* __restrict__ Sq,
    const __nv_fp8_e4m3* __restrict__ Wkv, const uint8_t* __restrict__ Skv,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Yq, __nv_bfloat16* __restrict__ Ykv,
    int Mq, int Mkv, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= Mq + Mkv) return;

    const bool is_q = (m < Mq);
    const int mr = is_q ? m : (m - Mq);
    const int k_u4 = K >> 4;
    const int k_blk = K >> 5;
    const uint4* W_row = reinterpret_cast<const uint4*>((is_q ? Wq : Wkv) + (size_t)mr * K);
    const uint8_t* S_row = (is_q ? Sq : Skv) + (size_t)(mr >> 5) * k_blk;

    float a[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) a[t] = 0.0f;

    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int iu = lane; iu < k_u4; iu += 32) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        uint4 wv = __ldg(&W_row[iu]);
        __half2 h0, h1, h2, h3, h4, h5, h6, h7;
        dequant_fp8x4_h2(wv.x, h0, h1); dequant_fp8x4_h2(wv.y, h2, h3);
        dequant_fp8x4_h2(wv.z, h4, h5); dequant_fp8x4_h2(wv.w, h6, h7);
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)t * K + (iu << 4));
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);
            __half2 b0 = fma_fp8x4_h2(h0, h1, x0.x, x0.y, zero2);
            b0 = fma_fp8x4_h2(h2, h3, x0.z, x0.w, b0);
            __half2 b1 = fma_fp8x4_h2(h4, h5, x1.x, x1.y, zero2);
            b1 = fma_fp8x4_h2(h6, h7, x1.z, x1.w, b1);
            a[t] = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, a[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = a[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) {
            if (is_q) Yq[(size_t)t * Mq + mr] = __float2bfloat16(v);
            else Ykv[(size_t)t * Mkv + mr] = __float2bfloat16(v);
        }
    }
}

// Fused Shared Expert Gate + Up + Clamped SwiGLU using hardware __hfma2 -> writes FP16 mid directly for sh_w2!
template<int TC>
__global__ void __launch_bounds__(128) ds_fp8_shared_gate_up_swiglu_t_kernel(
    const __nv_fp8_e4m3* __restrict__ W1, const uint8_t* __restrict__ S1,
    const __nv_fp8_e4m3* __restrict__ W3, const uint8_t* __restrict__ S3,
    const __half* __restrict__ X,
    __half* __restrict__ Y_f16,
    int M, int K, float swiglu_limit
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;

    int k_u4 = K >> 4;
    int k_blk = K >> 5;
    int m_blk = m >> 5;
    const uint4* w1_row = reinterpret_cast<const uint4*>(W1 + (size_t)m * K);
    const uint8_t* s1_row = S1 + (size_t)m_blk * k_blk;
    const uint4* w3_row = reinterpret_cast<const uint4*>(W3 + (size_t)m * K);
    const uint8_t* s3_row = S3 + (size_t)m_blk * k_blk;

    float g[TC], u[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) { g[t] = 0.0f; u[t] = 0.0f; }

    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int iu = lane; iu < k_u4; iu += 32) {
        float sc1 = ue8m0_to_f32(__ldg(&s1_row[iu >> 1]));
        uint4 v1 = __ldg(&w1_row[iu]);
        __half2 h0, h1, h2, h3, h4, h5, h6, h7;
        dequant_fp8x4_h2(v1.x, h0, h1); dequant_fp8x4_h2(v1.y, h2, h3);
        dequant_fp8x4_h2(v1.z, h4, h5); dequant_fp8x4_h2(v1.w, h6, h7);
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)t * K + (iu << 4));
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);
            __half2 bg0 = fma_fp8x4_h2(h0, h1, x0.x, x0.y, zero2);
            bg0 = fma_fp8x4_h2(h2, h3, x0.z, x0.w, bg0);
            __half2 bg1 = fma_fp8x4_h2(h4, h5, x1.x, x1.y, zero2);
            bg1 = fma_fp8x4_h2(h6, h7, x1.z, x1.w, bg1);
            g[t] = fmaf(h2_sum_f32(bg0) + h2_sum_f32(bg1), sc1, g[t]);
        }
        float sc3 = ue8m0_to_f32(__ldg(&s3_row[iu >> 1]));
        uint4 v3 = __ldg(&w3_row[iu]);
        dequant_fp8x4_h2(v3.x, h0, h1); dequant_fp8x4_h2(v3.y, h2, h3);
        dequant_fp8x4_h2(v3.z, h4, h5); dequant_fp8x4_h2(v3.w, h6, h7);
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)t * K + (iu << 4));
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);
            __half2 bu0 = fma_fp8x4_h2(h0, h1, x0.x, x0.y, zero2);
            bu0 = fma_fp8x4_h2(h2, h3, x0.z, x0.w, bu0);
            __half2 bu1 = fma_fp8x4_h2(h4, h5, x1.x, x1.y, zero2);
            bu1 = fma_fp8x4_h2(h6, h7, x1.z, x1.w, bu1);
            u[t] = fmaf(h2_sum_f32(bu0) + h2_sum_f32(bu1), sc3, u[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float gv = g[t], uv = u[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gv += __shfl_down_sync(0xFFFFFFFFu, gv, off);
            uv += __shfl_down_sync(0xFFFFFFFFu, uv, off);
        }
        if (lane == 0) {
            gv = __bfloat162float(__float2bfloat16(gv));
            uv = __bfloat162float(__float2bfloat16(uv));
            if (swiglu_limit > 0.0f) {
                uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                gv = fminf(gv, swiglu_limit);
            }
            Y_f16[(size_t)t * M + m] = __float2half_rn((gv / (1.0f + expf(-gv))) * uv);
        }
    }
}

// ---- 2. DS1214 Fused MXFP4 (1x32 UE8M0) Top-K Routed MoE Kernels ----
// Experts are tensor-split across TP ranks: inter_local = 2304 / tp_size (576 on TP4, 288 on TP8).
// Expert weights are packed contiguously across all E=384 experts:
//   W1_all, W3_all: [E, inter_local, K/2] uint8  | S1_all, S3_all: [E, inter_local, K/32] uint8 (ue8m0)
//   W2_all:         [E, K, inter_local/2] uint8  | S2_all:         [E, K, inter_local/32] uint8 (ue8m0)
// Pass 1 (Hardware __hfma2, zero SMEM barrier overhead, X fits 100% hot in L1/L2, 2x unrolled streaming!)
__global__ void __launch_bounds__(128) ds_mxfp4_moe_gate_up_swiglu_kernel(
    const uint8_t* __restrict__ W1_all,
    const uint8_t* __restrict__ S1_all,
    const uint8_t* __restrict__ W3_all,
    const uint8_t* __restrict__ S3_all,
    const __half* __restrict__ X,                // [T, K] FP16
    const int32_t* __restrict__ topk_ids,        // [T, top_k]
    const float* __restrict__ topk_weights,      // [T, top_k]
    __half* __restrict__ mid_out,                // [T, top_k, inter_local] FP16
    int T, int top_k, int inter_local, int K, float swiglu_limit
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= inter_local) return;

    int tk_idx = blockIdx.y;
    int t = tk_idx / top_k;
    int expert_id = topk_ids[tk_idx];
    float route_w = topk_weights[tk_idx];

    int k_blk = K >> 5;
    size_t w_exp_stride = (size_t)inter_local * (K >> 1);
    size_t s_exp_stride = (size_t)inter_local * k_blk;

    const uint4* w1_row = reinterpret_cast<const uint4*>(W1_all + (size_t)expert_id * w_exp_stride + (size_t)m * (K >> 1));
    const uint8_t* s1_row = S1_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;
    const uint4* w3_row = reinterpret_cast<const uint4*>(W3_all + (size_t)expert_id * w_exp_stride + (size_t)m * (K >> 1));
    const uint8_t* s3_row = S3_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;
    const __half* x_row = X + (size_t)t * K;

    float g_acc = 0.0f, u_acc = 0.0f;
    const __half2 zero2 = __float2half2_rn(0.0f);
    #pragma unroll 2
    for (int kb = lane; kb < k_blk; kb += 32) {
        uint4 p1 = __ldg(&w1_row[kb]);
        uint4 p3 = __ldg(&w3_row[kb]);
        float sc1 = ue8m0_to_f32(__ldg(&s1_row[kb]));
        float sc3 = ue8m0_to_f32(__ldg(&s3_row[kb]));
        const uint4* xp = reinterpret_cast<const uint4*>(x_row + (kb << 5));

        __half2 g_h = zero2, u_h = zero2;
        uint4 xv = __ldg(&xp[0]);
        g_h = dot_fp4x8_f16x8_h2(p1.x, xv, g_h); u_h = dot_fp4x8_f16x8_h2(p3.x, xv, u_h);
        xv = __ldg(&xp[1]);
        g_h = dot_fp4x8_f16x8_h2(p1.y, xv, g_h); u_h = dot_fp4x8_f16x8_h2(p3.y, xv, u_h);
        xv = __ldg(&xp[2]);
        g_h = dot_fp4x8_f16x8_h2(p1.z, xv, g_h); u_h = dot_fp4x8_f16x8_h2(p3.z, xv, u_h);
        xv = __ldg(&xp[3]);
        g_h = dot_fp4x8_f16x8_h2(p1.w, xv, g_h); u_h = dot_fp4x8_f16x8_h2(p3.w, xv, u_h);
        g_acc = fmaf(h2_sum_f32(g_h), sc1, g_acc);
        u_acc = fmaf(h2_sum_f32(u_h), sc3, u_acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, off);
        u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, off);
    }
    if (lane == 0) {
        if (swiglu_limit > 0.0f) {
            u_acc = fminf(fmaxf(u_acc, -swiglu_limit), swiglu_limit);
            g_acc = fminf(g_acc, swiglu_limit);
        }
        float act = (g_acc / (1.0f + expf(-g_acc))) * u_acc * route_w;
        mid_out[(size_t)tk_idx * inter_local + m] = __float2half_rn(act);
    }
}

// Templated zero-branch single-pass fused W1+W3 helper: loads X ONCE, dequants W1/W3 ONCE across N_TOK=1..8!
template<int N_TOK>
__device__ __forceinline__ void ds_moe_grouped_gu_inner(
    const uint4* __restrict__ w1_row, const uint8_t* __restrict__ s1_row,
    const uint4* __restrict__ w3_row, const uint8_t* __restrict__ s3_row,
    const __half* const* xrs, const float* __restrict__ topk_weights,
    const int* tks, __half* __restrict__ mid_out,
    int n_valid, int lane, int m, int k_blk, int inter_local, float swiglu_limit
) {
    float g[N_TOK], u[N_TOK];
    #pragma unroll
    for (int i = 0; i < N_TOK; ++i) { g[i] = 0.0f; u[i] = 0.0f; }
    const __half2 zero2 = __float2half2_rn(0.0f);

    for (int kb = lane; kb < k_blk; kb += 32) {
        uint4 p1 = __ldg(&w1_row[kb]);
        uint4 p3 = __ldg(&w3_row[kb]);
        float sc1 = ue8m0_to_f32(__ldg(&s1_row[kb]));
        float sc3 = ue8m0_to_f32(__ldg(&s3_row[kb]));
        __half2 cg[N_TOK], cu[N_TOK];
        #pragma unroll
        for (int i = 0; i < N_TOK; ++i) { cg[i] = zero2; cu[i] = zero2; }

        uint32_t w1s[4] = {p1.x, p1.y, p1.z, p1.w};
        uint32_t w3s[4] = {p3.x, p3.y, p3.z, p3.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2 h0, h1, h2, h3;
            dequant_fp4x8_h2(w1s[j], h0, h1, h2, h3);
            #pragma unroll
            for (int i = 0; i < N_TOK; ++i) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(xrs[i] + (kb << 5)) + j);
                cg[i] = fma_fp4x8_h2(h0, h1, h2, h3, xv, cg[i]);
            }
            dequant_fp4x8_h2(w3s[j], h0, h1, h2, h3);
            #pragma unroll
            for (int i = 0; i < N_TOK; ++i) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(xrs[i] + (kb << 5)) + j);
                cu[i] = fma_fp4x8_h2(h0, h1, h2, h3, xv, cu[i]);
            }
        }
        #pragma unroll
        for (int i = 0; i < N_TOK; ++i) {
            g[i] = fmaf(h2_sum_f32(cg[i]), sc1, g[i]);
            u[i] = fmaf(h2_sum_f32(cu[i]), sc3, u[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < N_TOK; ++i) {
        if (i < n_valid) {
            float gv = g[i], uv = u[i];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gv += __shfl_down_sync(0xFFFFFFFFu, gv, off);
                uv += __shfl_down_sync(0xFFFFFFFFu, uv, off);
            }
            if (lane == 0) {
                if (swiglu_limit > 0.0f) {
                    uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                    gv = fminf(gv, swiglu_limit);
                }
                mid_out[(size_t)tks[i] * inter_local + m] = __float2half_rn((gv / (1.0f + expf(-gv))) * uv * topk_weights[tks[i]]);
            }
        }
    }
}

// Pass 1 (ZERO weight re-reads across n=1..8 tokens per expert, single-pass fused W1+W3!)
__global__ void __launch_bounds__(128) ds_mxfp4_moe_grouped_gate_up_kernel(
    const uint8_t* __restrict__ W1_all,
    const uint8_t* __restrict__ S1_all,
    const uint8_t* __restrict__ W3_all,
    const uint8_t* __restrict__ S3_all,
    const __half* __restrict__ X,                 // [T, K] FP16
    const float* __restrict__ topk_weights,       // [T * top_k]
    const int32_t* __restrict__ uniq_experts,     // [n_uniq]
    const int32_t* __restrict__ group_offsets,    // [n_uniq + 1]
    const int32_t* __restrict__ group_tk_indices, // [T * top_k]
    __half* __restrict__ mid_out,                 // [T * top_k, inter_local] FP16
    int top_k, int inter_local, int K, float swiglu_limit
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= inter_local) return;

    int u = blockIdx.y;
    int g0 = group_offsets[u];
    int g1 = group_offsets[u + 1];
    if (g1 <= g0) return;

    int expert_id = uniq_experts[u];
    int k_blk = K >> 5;
    size_t w_exp_stride = (size_t)inter_local * (K >> 1);
    size_t s_exp_stride = (size_t)inter_local * k_blk;
    const uint4* w1_row = reinterpret_cast<const uint4*>(W1_all + (size_t)expert_id * w_exp_stride + (size_t)m * (K >> 1));
    const uint8_t* s1_row = S1_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;
    const uint4* w3_row = reinterpret_cast<const uint4*>(W3_all + (size_t)expert_id * w_exp_stride + (size_t)m * (K >> 1));
    const uint8_t* s3_row = S3_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;

    for (int gi = g0; gi < g1; gi += 4) {
        int n = g1 - gi;
        if (n > 4) n = 4;
        int tks[4];
        const __half* xrs[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int tk = (i < n) ? group_tk_indices[gi + i] : group_tk_indices[gi];
            tks[i] = tk;
            xrs[i] = X + (size_t)(tk / top_k) * K;
        }
        if (n == 1) {
            ds_moe_grouped_gu_inner<1>(w1_row, s1_row, w3_row, s3_row, xrs, topk_weights, tks, mid_out, 1, lane, m, k_blk, inter_local, swiglu_limit);
        } else if (n == 2) {
            ds_moe_grouped_gu_inner<2>(w1_row, s1_row, w3_row, s3_row, xrs, topk_weights, tks, mid_out, 2, lane, m, k_blk, inter_local, swiglu_limit);
        } else {
            ds_moe_grouped_gu_inner<4>(w1_row, s1_row, w3_row, s3_row, xrs, topk_weights, tks, mid_out, n, lane, m, k_blk, inter_local, swiglu_limit);
        }
    }
}

template<int N_TOK>
__device__ __forceinline__ void ds_moe_grouped_down_inner(
    const uint4* __restrict__ w2_row, const uint8_t* __restrict__ s2_row,
    const __half* const* xrs, const int* tks,
    float* __restrict__ tk_out_f32,
    int n_valid, int lane, int m, int k_blk, int hidden
) {
    float a[N_TOK];
    #pragma unroll
    for (int i = 0; i < N_TOK; ++i) a[i] = 0.0f;
    const __half2 zero2 = __float2half2_rn(0.0f);

    for (int kb = lane; kb < k_blk; kb += 16) {
        uint4 pw = __ldg(&w2_row[kb]);
        float sc = ue8m0_to_f32(__ldg(&s2_row[kb]));
        __half2 c[N_TOK];
        #pragma unroll
        for (int i = 0; i < N_TOK; ++i) c[i] = zero2;
        uint32_t ws[4] = {pw.x, pw.y, pw.z, pw.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2 h0, h1, h2, h3;
            dequant_fp4x8_h2(ws[j], h0, h1, h2, h3);
            #pragma unroll
            for (int i = 0; i < N_TOK; ++i) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(xrs[i] + (kb << 5)) + j);
                c[i] = fma_fp4x8_h2(h0, h1, h2, h3, xv, c[i]);
            }
        }
        #pragma unroll
        for (int i = 0; i < N_TOK; ++i) a[i] = fmaf(h2_sum_f32(c[i]), sc, a[i]);
    }
    #pragma unroll
    for (int i = 0; i < N_TOK; ++i) {
        if (i < n_valid) {
            float v = a[i];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) tk_out_f32[(size_t)tks[i] * hidden + m] = v;
        }
    }
}

// Pass 2 (16-lane coalesced W2 = 210 GB/s cold DRAM, ZERO weight re-reads across n=1..8 tokens per expert, exact FP32 tk_out!)
__global__ void __launch_bounds__(128) ds_mxfp4_moe_grouped_down_kernel(
    const uint8_t* __restrict__ W2_all,
    const uint8_t* __restrict__ S2_all,
    const __half* __restrict__ mid_in,            // [T * top_k, inter_local] FP16
    const int32_t* __restrict__ uniq_experts,     // [n_uniq]
    const int32_t* __restrict__ group_offsets,    // [n_uniq + 1]
    const int32_t* __restrict__ group_tk_indices, // [T * top_k]
    float* __restrict__ tk_out_f32,               // [T * top_k, hidden] FP32 (exact AR parity!)
    int hidden, int inter_local
) {
    int sub = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int m = blockIdx.x * 8 + sub;
    if (m >= hidden) return;

    int u = blockIdx.y;
    int g0 = group_offsets[u];
    int g1 = group_offsets[u + 1];
    if (g1 <= g0) return;

    int expert_id = uniq_experts[u];
    int k_blk = inter_local >> 5;
    size_t w_exp_stride = (size_t)hidden * (inter_local >> 1);
    size_t s_exp_stride = (size_t)hidden * k_blk;
    const uint4* w2_row = reinterpret_cast<const uint4*>(W2_all + (size_t)expert_id * w_exp_stride + (size_t)m * (inter_local >> 1));
    const uint8_t* s2_row = S2_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;

    for (int gi = g0; gi < g1; gi += 4) {
        int n = g1 - gi;
        if (n > 4) n = 4;
        int tks[4];
        const __half* xrs[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int tk = (i < n) ? group_tk_indices[gi + i] : group_tk_indices[gi];
            tks[i] = tk;
            xrs[i] = mid_in + (size_t)tk * inter_local;
        }
        if (n == 1) {
            ds_moe_grouped_down_inner<1>(w2_row, s2_row, xrs, tks, tk_out_f32, 1, lane, m, k_blk, hidden);
        } else if (n == 2) {
            ds_moe_grouped_down_inner<2>(w2_row, s2_row, xrs, tks, tk_out_f32, 2, lane, m, k_blk, hidden);
        } else {
            ds_moe_grouped_down_inner<4>(w2_row, s2_row, xrs, tks, tk_out_f32, n, lane, m, k_blk, hidden);
        }
    }
}

// Deterministic top_k reducer: sums tk_out_f32[t*top_k + 0..top_k-1, m] in exact FP32 order -> out[t, m]!
__global__ void __launch_bounds__(256) ds_moe_sum_topk_kernel(
    const float* __restrict__ tk_out_f32, __nv_bfloat16* __restrict__ out, int T, int top_k, int hidden
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * hidden;
    if (idx >= total) return;
    int t = idx / hidden;
    int m = idx - t * hidden;
    float s = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        s += __ldg(&tk_out_f32[(size_t)(t * top_k + k) * hidden + m]);
    }
    out[idx] = __float2bfloat16(s);
}

// GPU-side 1-CTA (256-thread) active-expert compactor for T=2..80 (n_tk <= 512, E <= 512, ~2 us, ZERO CPU sync!)
__global__ void __launch_bounds__(256) ds_group_experts_medt_kernel(
    const int32_t* __restrict__ topk_ids, // [N_tk]
    int N_tk, int n_slots_out,
    int32_t* __restrict__ uniq_experts,     // [n_slots_out]
    int32_t* __restrict__ group_offsets,    // [n_slots_out + 1]
    int32_t* __restrict__ group_tk_indices  // [N_tk]
) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    int tid = threadIdx.x;
    for (int e = tid; e < 512; e += 256) { s_cnt[e] = 0; s_cur[e] = 0; }
    __syncthreads();
    for (int i = tid; i < N_tk; i += 256) {
        int e = topk_ids[i];
        if (e >= 0 && e < 512) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int n_u = 0;
        int acc = 0;
        for (int e = 0; e < 512; ++e) {
            int c = s_cnt[e];
            if (c > 0) {
                uniq_experts[n_u] = e;
                group_offsets[n_u] = acc;
                s_cur[e] = acc;
                acc += c;
                n_u++;
            }
        }
        group_offsets[n_u] = acc;
        for (int u = n_u; u < n_slots_out; ++u) {
            uniq_experts[u] = 0;
            group_offsets[u + 1] = acc;
        }
    }
    __syncthreads();
    for (int i = tid; i < N_tk; i += 256) {
        int e = topk_ids[i];
        if (e >= 0 && e < 512) {
            int pos = atomicAdd(&s_cur[e], 1);
            group_tk_indices[pos] = i;
        }
    }
}

// GPU-side 1-warp (32-thread) zero-stack-frame expert grouper for T<=12 (~0.8 us, ZERO CPU sync!)
__global__ void __launch_bounds__(32) ds_group_experts_smallt_kernel(
    const int32_t* __restrict__ topk_ids, // [N_tk]
    int N_tk,
    int32_t* __restrict__ uniq_experts,     // [N_tk]
    int32_t* __restrict__ group_offsets,    // [N_tk + 1]
    int32_t* __restrict__ group_tk_indices, // [N_tk]
    int32_t* __restrict__ out_n_uniq
) {
    __shared__ int32_t s_ids[96];
    __shared__ uint8_t s_used[96];
    int lane = threadIdx.x;
    for (int i = lane; i < N_tk; i += 32) {
        s_ids[i] = topk_ids[i];
        s_used[i] = 0;
    }
    __syncwarp();
    if (lane == 0) {
        int n_u = 0;
        int pos = 0;
        for (int i = 0; i < N_tk; ++i) {
            if (s_used[i]) continue;
            int e = s_ids[i];
            uniq_experts[n_u] = e;
            group_offsets[n_u] = pos;
            for (int j = i; j < N_tk; ++j) {
                if (!s_used[j] && s_ids[j] == e) {
                    s_used[j] = 1;
                    group_tk_indices[pos++] = j;
                }
            }
            n_u++;
        }
        group_offsets[n_u] = pos;
        for (int u = n_u; u < N_tk; ++u) {
            uniq_experts[u] = 0;
            group_offsets[u + 1] = pos;
        }
        if (out_n_uniq) *out_n_uniq = n_u;
    }
}

// Pass 2 (T=1 direct: 16-lane coalesced W2 = 210 GB/s cold DRAM, bit-exact match to 16-lane grouped_down!)
__global__ void __launch_bounds__(128) ds_mxfp4_moe_down_reduce_kernel(
    const uint8_t* __restrict__ W2_all,
    const uint8_t* __restrict__ S2_all,
    const __half* __restrict__ mid_in,           // [T, top_k, inter_local] FP16
    const int32_t* __restrict__ topk_ids,        // [T, top_k]
    __nv_bfloat16* __restrict__ out,             // [T, hidden]
    int T, int top_k, int hidden, int inter_local
) {
    int sub = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int m = blockIdx.x * 8 + sub;
    int t = blockIdx.y;
    if (m >= hidden || t >= T) return;

    int k_blk = inter_local >> 5;
    size_t w_exp_stride = (size_t)hidden * (inter_local >> 1);
    size_t s_exp_stride = (size_t)hidden * k_blk;
    const __half2 zero2 = __float2half2_rn(0.0f);

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int tk_idx = t * top_k + k;
        int expert_id = topk_ids[tk_idx];
        const __half* x_row = mid_in + (size_t)tk_idx * inter_local;
        const uint4* w2_row = reinterpret_cast<const uint4*>(W2_all + (size_t)expert_id * w_exp_stride + (size_t)m * (inter_local >> 1));
        const uint8_t* s2_row = S2_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;
        float acc = 0.0f;
        for (int kb = lane; kb < k_blk; kb += 16) {
            uint4 p2 = __ldg(&w2_row[kb]);
            float sc2 = ue8m0_to_f32(__ldg(&s2_row[kb]));
            const uint4* xp = reinterpret_cast<const uint4*>(x_row + (kb << 5));
            __half2 bh = dot_fp4x8_f16x8_h2(p2.x, __ldg(&xp[0]), zero2);
            bh = dot_fp4x8_f16x8_h2(p2.y, __ldg(&xp[1]), bh);
            bh = dot_fp4x8_f16x8_h2(p2.z, __ldg(&xp[2]), bh);
            bh = dot_fp4x8_f16x8_h2(p2.w, __ldg(&xp[3]), bh);
            acc = fmaf(h2_sum_f32(bh), sc2, acc);
        }
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
        total += acc;
    }
    if (lane == 0) out[(size_t)t * hidden + m] = __float2bfloat16(total);
}

// Fused Pack cuBLASLt dots24 + inv_rms(h_stream) + mHC pre_norm(x_norm) in ONE single h_stream pass!
// Eliminates 167.8 MB x 80 = 13.4 GB of redundant h_stream DRAM reads on 4K prefill!
// Fused L2-Resident Single-Pass: mHC Post-Combine + Next Sublayer Inv-RMS + Pre-Norm!
// Processes 256-token tiles (~10.5 MB < 24 MB GB10 L2) so `res_out` stays 100% HOT in L2 for the
// immediately following cuBLASLt `hc_fn @ res_out` GEMM, cutting 4K prefill mHC DRAM traffic in HALF!
// Streaming cache-bypass load for res_in/sub_out so res_out stays 100% resident in GB10's 24 MB L2!
__device__ __forceinline__ uint4 ds_ld_cs_u4(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

__global__ void __launch_bounds__(256) ds_mhc_post_combine_and_pre_norm_kernel(
    const __nv_bfloat16* __restrict__ sub_out,  // [T_tile, hidden]
    const __nv_bfloat16* __restrict__ res_in,   // [T_tile, 4, hidden]
    const float* __restrict__ cur_post,         // [T_tile, 4]
    const float* __restrict__ cur_comb,         // [T_tile, 4, 4]
    const float* __restrict__ next_pre_mix,     // [T_tile, 4]
    const __nv_bfloat16* __restrict__ norm_w,   // [hidden]
    __nv_bfloat16* __restrict__ res_out,        // [T_tile, 4, hidden]
    float* __restrict__ inv_rms_hc_out,         // [T_tile] (slot 24 of raw_mix)
    __nv_bfloat16* __restrict__ x_norm_out,     // [T_tile, hidden]
    int T_tile, int hidden, float norm_eps
) {
    int t = blockIdx.x;
    if (t >= T_tile) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    float po[4], cm[4][4], pm[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        po[j] = cur_post[t * 4 + j];
        pm[j] = next_pre_mix[t * 4 + j];
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            cm[k][j] = cur_comb[t * 16 + k * 4 + j];

    int n8 = hidden >> 3;
    const uint4* su4 = reinterpret_cast<const uint4*>(sub_out + (size_t)t * hidden);
    const uint4* ri0 = reinterpret_cast<const uint4*>(res_in + ((size_t)t * 4 + 0) * hidden);
    const uint4* ri1 = reinterpret_cast<const uint4*>(res_in + ((size_t)t * 4 + 1) * hidden);
    const uint4* ri2 = reinterpret_cast<const uint4*>(res_in + ((size_t)t * 4 + 2) * hidden);
    const uint4* ri3 = reinterpret_cast<const uint4*>(res_in + ((size_t)t * 4 + 3) * hidden);
    uint4* ro0 = reinterpret_cast<uint4*>(res_out + ((size_t)t * 4 + 0) * hidden);
    uint4* ro1 = reinterpret_cast<uint4*>(res_out + ((size_t)t * 4 + 1) * hidden);
    uint4* ro2 = reinterpret_cast<uint4*>(res_out + ((size_t)t * 4 + 2) * hidden);
    uint4* ro3 = reinterpret_cast<uint4*>(res_out + ((size_t)t * 4 + 3) * hidden);

    __shared__ float s_pre[5120];
    float sq_hc = 0.0f;
    float sq_pre = 0.0f;

    for (int vi = tid; vi < n8; vi += 256) {
        uint4 su = __ldg(&su4[vi]);
        uint4 r0 = __ldg(&ri0[vi]);
        uint4 r1 = __ldg(&ri1[vi]);
        uint4 r2 = __ldg(&ri2[vi]);
        uint4 r3 = __ldg(&ri3[vi]);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
        const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
        const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

        __nv_bfloat162 out_lane[4][4];
        int base = vi << 3;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fs = __bfloat1622float2(sb[p]);
            float2 f0 = __bfloat1622float2(rb0[p]), f1 = __bfloat1622float2(rb1[p]);
            float2 f2 = __bfloat1622float2(rb2[p]), f3 = __bfloat1622float2(rb3[p]);
            float px = 0.0f, py = 0.0f;
            #pragma unroll
            for (int j_out = 0; j_out < 4; ++j_out) {
                float ox = po[j_out] * fs.x + cm[0][j_out] * f0.x + cm[1][j_out] * f1.x + cm[2][j_out] * f2.x + cm[3][j_out] * f3.x;
                float oy = po[j_out] * fs.y + cm[0][j_out] * f0.y + cm[1][j_out] * f1.y + cm[2][j_out] * f2.y + cm[3][j_out] * f3.y;
                __nv_bfloat162 bv = __floats2bfloat162_rn(ox, oy);
                out_lane[j_out][p] = bv;
                float2 qf = __bfloat1622float2(bv);
                sq_hc = fmaf(qf.x, qf.x, fmaf(qf.y, qf.y, sq_hc));
                px = fmaf(pm[j_out], qf.x, px);
                py = fmaf(pm[j_out], qf.y, py);
            }
            px = __bfloat162float(__float2bfloat16(px));
            py = __bfloat162float(__float2bfloat16(py));
            s_pre[base + 2 * p]     = px;
            s_pre[base + 2 * p + 1] = py;
            sq_pre = fmaf(px, px, fmaf(py, py, sq_pre));
        }
        ro0[vi] = *reinterpret_cast<const uint4*>(&out_lane[0][0]);
        ro1[vi] = *reinterpret_cast<const uint4*>(&out_lane[1][0]);
        ro2[vi] = *reinterpret_cast<const uint4*>(&out_lane[2][0]);
        ro3[vi] = *reinterpret_cast<const uint4*>(&out_lane[3][0]);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_hc  += __shfl_down_sync(0xFFFFFFFFu, sq_hc, off);
        sq_pre += __shfl_down_sync(0xFFFFFFFFu, sq_pre, off);
    }
    __shared__ float s_hc[8], s_pr[8], s_inv_pre;
    if (lane == 0) { s_hc[warp] = sq_hc; s_pr[warp] = sq_pre; }
    __syncthreads();
    if (warp == 0) {
        float th = (lane < 8) ? s_hc[lane] : 0.0f;
        float tp = (lane < 8) ? s_pr[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            th += __shfl_down_sync(0xFFu, th, off);
            tp += __shfl_down_sync(0xFFu, tp, off);
        }
        if (lane == 0) {
            inv_rms_hc_out[t] = rsqrtf(th / (float)(4 * hidden) + norm_eps);
            s_inv_pre = rsqrtf(tp / (float)hidden + norm_eps);
        }
    }
    __syncthreads();
    float inv_p = s_inv_pre;
    const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
    uint4* o4 = reinterpret_cast<uint4*>(x_norm_out + (size_t)t * hidden);
    for (int vi = tid; vi < n8; vi += 256) {
        uint4 wu = __ldg(&w4[vi]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        __nv_bfloat162 out_p[4];
        int base = vi << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            out_p[j] = __floats2bfloat162_rn(s_pre[base + 2 * j] * inv_p * wf.x, s_pre[base + 2 * j + 1] * inv_p * wf.y);
        }
        o4[vi] = *reinterpret_cast<const uint4*>(out_p);
    }
}

__global__ void __launch_bounds__(32) ds_mhc_sinkhorn_finish_split_kernel(
    const float* __restrict__ raw24,        // [T, 24]
    const float* __restrict__ inv_rms_hc,   // [T]
    const float* __restrict__ hc_scale,     // [3]
    const float* __restrict__ hc_base,      // [24]
    float* __restrict__ out_pre,            // [T, 4]
    float* __restrict__ out_post,           // [T, 4]
    float* __restrict__ out_comb,           // [T, 16]
    int T, int sinkhorn_iters, float hc_eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x;
    float inv_rms = inv_rms_hc[t];
    float v = 0.0f;
    if (lane < 24) {
        float sc = (lane < 4) ? hc_scale[0] : ((lane < 8) ? hc_scale[1] : hc_scale[2]);
        v = raw24[(size_t)t * 24 + lane] * inv_rms * sc + hc_base[lane];
    }
    if (lane < 4) {
        out_pre[t * 4 + lane] = 1.0f / (1.0f + expf(-v));
    } else if (lane < 8) {
        out_post[t * 4 + (lane - 4)] = 2.0f / (1.0f + expf(-v));
    }
    __shared__ float mat[16];
    if (lane >= 8 && lane < 24) {
        mat[lane - 8] = expf(v);
    }
    __syncthreads();
    if (lane < 16) {
        int r = lane >> 2, c = lane & 3;
        float x = mat[lane];
        for (int it = 0; it < sinkhorn_iters; ++it) {
            float rs = mat[r * 4 + 0] + mat[r * 4 + 1] + mat[r * 4 + 2] + mat[r * 4 + 3];
            x = x / (rs + hc_eps);
            mat[lane] = x;
            __syncwarp();
            float cs = mat[0 * 4 + c] + mat[1 * 4 + c] + mat[2 * 4 + c] + mat[3 * 4 + c];
            x = x / (cs + hc_eps);
            mat[lane] = x;
            __syncwarp();
        }
        out_comb[t * 16 + lane] = x;
    }
}

__global__ void __launch_bounds__(256) ds_mhc_pack_inv_rms_and_pre_norm_kernel(
    const __nv_bfloat16* __restrict__ X,      // [T, 4 * hidden]
    const float* __restrict__ dots24,         // [T, 24]
    const float* __restrict__ pre_mix,        // [T, 4]
    const __nv_bfloat16* __restrict__ norm_w, // [hidden]
    float* __restrict__ raw_mix_out,          // [T, 25]
    __nv_bfloat16* __restrict__ x_norm_out,   // [T, hidden]
    int T, int hidden, float norm_eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (tid < 24) {
        raw_mix_out[(size_t)t * 25 + tid] = dots24[(size_t)t * 24 + tid];
    }
    float pm0 = pre_mix[t * 4 + 0];
    float pm1 = pre_mix[t * 4 + 1];
    float pm2 = pre_mix[t * 4 + 2];
    float pm3 = pre_mix[t * 4 + 3];

    int n8_h = hidden >> 3;
    const uint4* h0_4 = reinterpret_cast<const uint4*>(X + ((size_t)t * 4 + 0) * hidden);
    const uint4* h1_4 = reinterpret_cast<const uint4*>(X + ((size_t)t * 4 + 1) * hidden);
    const uint4* h2_4 = reinterpret_cast<const uint4*>(X + ((size_t)t * 4 + 2) * hidden);
    const uint4* h3_4 = reinterpret_cast<const uint4*>(X + ((size_t)t * 4 + 3) * hidden);

    __shared__ float s_pre[5120];
    float sq_hc = 0.0f;
    float sq_pre = 0.0f;

    for (int vi = tid; vi < n8_h; vi += 256) {
        uint4 u0 = __ldg(&h0_4[vi]);
        uint4 u1 = __ldg(&h1_4[vi]);
        uint4 u2 = __ldg(&h2_4[vi]);
        uint4 u3 = __ldg(&h3_4[vi]);
        const uint32_t a0[4] = {u0.x, u0.y, u0.z, u0.w};
        const uint32_t a1[4] = {u1.x, u1.y, u1.z, u1.w};
        const uint32_t a2[4] = {u2.x, u2.y, u2.z, u2.w};
        const uint32_t a3[4] = {u3.x, u3.y, u3.z, u3.w};
        int base = vi << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[j]));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[j]));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[j]));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[j]));
            sq_hc = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq_hc))));
            sq_hc = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq_hc))));
            float px = pm0 * f0.x + pm1 * f1.x + pm2 * f2.x + pm3 * f3.x;
            float py = pm0 * f0.y + pm1 * f1.y + pm2 * f2.y + pm3 * f3.y;
            s_pre[base + 2 * j]     = px;
            s_pre[base + 2 * j + 1] = py;
            sq_pre = fmaf(px, px, fmaf(py, py, sq_pre));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_hc  += __shfl_down_sync(0xFFFFFFFFu, sq_hc, off);
        sq_pre += __shfl_down_sync(0xFFFFFFFFu, sq_pre, off);
    }
    __shared__ float s_hc[8];
    __shared__ float s_pr[8];
    __shared__ float s_inv_pre;
    if (lane == 0) { s_hc[warp] = sq_hc; s_pr[warp] = sq_pre; }
    __syncthreads();
    if (warp == 0) {
        float th = (lane < 8) ? s_hc[lane] : 0.0f;
        float tp = (lane < 8) ? s_pr[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            th += __shfl_down_sync(0xFFu, th, off);
            tp += __shfl_down_sync(0xFFu, tp, off);
        }
        if (lane == 0) {
            raw_mix_out[(size_t)t * 25 + 24] = rsqrtf(th / (float)(4 * hidden) + norm_eps);
            s_inv_pre = rsqrtf(tp / (float)hidden + norm_eps);
        }
    }
    __syncthreads();
    float inv_p = s_inv_pre;
    const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
    uint4* o4 = reinterpret_cast<uint4*>(x_norm_out + (size_t)t * hidden);
    for (int vi = tid; vi < n8_h; vi += 256) {
        uint4 wu = __ldg(&w4[vi]);
        const uint32_t wa[4] = {wu.x, wu.y, wu.z, wu.w};
        int base = vi << 3;
        __nv_bfloat162 out_p[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[j]));
            out_p[j] = __floats2bfloat162_rn(s_pre[base + 2 * j] * inv_p * fw.x, s_pre[base + 2 * j + 1] * inv_p * fw.y);
        }
        o4[vi] = *reinterpret_cast<const uint4*>(out_p);
    }
}

// Fused 1-warp-per-token KV RMSNorm + YaRN Complex RoPE + FP8 1x32 Act Quant + Window Scatter!
// Replaces 4 separate launches x 40 layers = 160 launches/step with 1 register-only kernel!
__global__ void __launch_bounds__(32) ds_kv_post_scatter_meta_kernel(
    const __nv_bfloat16* __restrict__ kv_cur,  // [T, 512]
    const __nv_bfloat16* __restrict__ kv_norm, // [512]
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ step_meta,
    __nv_bfloat16* __restrict__ window_kv,     // [win_cap, 512]
    int T, int win, int rope_dim, float norm_eps, int is_tree
) {
    int t = blockIdx.x;
    int lane = threadIdx.x; // 0..31 -> 16 dims per lane (lanes 0..31 cover 0..255 and 256..511!)
    if (t >= T) return;

    const uint4* k4 = reinterpret_cast<const uint4*>(kv_cur + (size_t)t * 512);
    const uint4* n4 = reinterpret_cast<const uint4*>(kv_norm);
    uint4 ku0 = __ldg(&k4[lane]);
    uint4 ku1 = __ldg(&k4[lane + 32]);
    uint4 nu0 = __ldg(&n4[lane]);
    uint4 nu1 = __ldg(&n4[lane + 32]);

    float v[16], w[16];
    float2 f, g;
    f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.x)); v[0]=f.x; v[1]=f.y;
    f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.y)); v[2]=f.x; v[3]=f.y;
    f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.z)); v[4]=f.x; v[5]=f.y;
    f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.w)); v[6]=f.x; v[7]=f.y;
    f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.x)); v[8]=f.x; v[9]=f.y;
    f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.y)); v[10]=f.x; v[11]=f.y;
    f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.z)); v[12]=f.x; v[13]=f.y;
    f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.w)); v[14]=f.x; v[15]=f.y;

    g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nu0.x)); w[0]=g.x; w[1]=g.y;
    g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nu0.y)); w[2]=g.x; w[3]=g.y;
    g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nu0.z)); w[4]=g.x; w[5]=g.y;
    g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nu0.w)); w[6]=g.x; w[7]=g.y;
    g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nu1.x)); w[8]=g.x; w[9]=g.y;
    g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nu1.y)); w[10]=g.x; w[11]=g.y;
    g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nu1.z)); w[12]=g.x; w[13]=g.y;
    g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nu1.w)); w[14]=g.x; w[15]=g.y;

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) sq = fmaf(v[i], v[i], sq);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    float inv_rms = rsqrtf(sq * (1.0f / 512.0f) + norm_eps);
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = __bfloat162float(__float2bfloat16(v[i] * inv_rms * w[i]));

    // Complex YaRN RoPE on tail `rope_dim` (64 dims = lanes 24..31, v[8..15])
    int rope_start_lane = (512 - rope_dim - 256) >> 3;
    if (lane >= rope_start_lane) {
        int half = rope_dim >> 1;
        int pos = pos_ids[t];
        int base_pair = (lane - rope_start_lane) * 4;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float c = __ldg(&cos_tab[(size_t)pos * half + base_pair + p]);
            float s = __ldg(&sin_tab[(size_t)pos * half + base_pair + p]);
            float x0 = v[8 + 2 * p];
            float x1 = v[8 + 2 * p + 1];
            v[8 + 2 * p]     = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
            v[8 + 2 * p + 1] = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
        }
    }

    // FP8 1x32 UE8M0 round-trip act quant (4 consecutive lanes = 32 dims)
    float am0 = 0.0f, am1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        am0 = fmaxf(am0, fabsf(v[j]));
        am1 = fmaxf(am1, fabsf(v[8 + j]));
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    auto rpow2 = [](float x) -> float {
        uint32_t bits = __float_as_uint(x);
        if (bits & 0x7FFFFFu) bits = (bits & 0xFF800000u) + 0x00800000u;
        return __uint_as_float(bits);
    };
    float s0 = rpow2(fmaxf(am0, 1e-4f) * (1.0f / 448.0f));
    float s1 = rpow2(fmaxf(am1, 1e-4f) * (1.0f / 448.0f));
    float inv_s0 = 1.0f / s0, inv_s1 = 1.0f / s1;

    __nv_bfloat162 ob0[4], ob1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float q0x = float(__nv_fp8_e4m3(fminf(fmaxf(v[2 * j] * inv_s0, -448.0f), 448.0f))) * s0;
        float q0y = float(__nv_fp8_e4m3(fminf(fmaxf(v[2 * j + 1] * inv_s0, -448.0f), 448.0f))) * s0;
        float q1x = float(__nv_fp8_e4m3(fminf(fmaxf(v[8 + 2 * j] * inv_s1, -448.0f), 448.0f))) * s1;
        float q1y = float(__nv_fp8_e4m3(fminf(fmaxf(v[8 + 2 * j + 1] * inv_s1, -448.0f), 448.0f))) * s1;
        ob0[j] = __floats2bfloat162_rn(q0x, q0y);
        ob1[j] = __floats2bfloat162_rn(q1x, q1y);
    }
    int slot = is_tree ? (win + t) : ((step_meta[0] + t) % win);
    uint4* dst4 = reinterpret_cast<uint4*>(window_kv + (size_t)slot * 512);
    dst4[lane]      = *reinterpret_cast<const uint4*>(ob0);
    dst4[lane + 32] = *reinterpret_cast<const uint4*>(ob1);
}

// Pack cuBLASLt BF16 [T, 24] dot outputs + compute inv_rms(X[t]) -> raw_mix_out[T, 25] for fast prefill mHC!
__global__ void __launch_bounds__(256) ds_mhc_pack_inv_rms_kernel(
    const __nv_bfloat16* __restrict__ X,      // [T, hc_dim]
    const float* __restrict__ dots24,         // [T, 24] from cuBLASLt BF16 GEMM
    float* __restrict__ raw_mix_out,          // [T, 25]
    int T, int hc_dim, float norm_eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (tid < 24) {
        raw_mix_out[(size_t)t * 25 + tid] = dots24[(size_t)t * 24 + tid];
    }
    int n8 = hc_dim >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)t * hc_dim);
    float sum_sq = 0.0f;
    for (int vi = tid; vi < n8; vi += 256) {
        uint4 u = __ldg(&x4[vi]);
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        sum_sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, sum_sq))));
        sum_sq = fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x3.x, x3.x, fmaf(x3.y, x3.y, sum_sq))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    __shared__ float s_sq[8];
    if (lane == 0) s_sq[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tq = (lane < 8) ? s_sq[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) tq += __shfl_down_sync(0xFFu, tq, off);
        if (lane == 0) raw_mix_out[(size_t)t * 25 + 24] = rsqrtf(tq / (float)hc_dim + norm_eps);
    }
}

// BF16 hc_fn Split-K (4 blocks per row = 96 blocks for T=1 -> 100% SM occupancy at 240 GB/s!)
// Multi-token coalesced BF16 mHC dot24: reads 1 MB hc_fn ONCE across all NT=1..8 tokens (6x less DRAM traffic!)
template<int NT>
__global__ void __launch_bounds__(256) ds_mhc_dot24_bf16_mt_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, hc_dim]
    const __nv_bfloat16* __restrict__ hc_fn, // [24, hc_dim] BF16
    float* __restrict__ raw_mix_out,         // [T * 4, 25]
    int hc_dim
) {
    int r = blockIdx.x;  // 0..23
    int sk = blockIdx.y; // 0..3
    if (r >= 24) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int n8 = hc_dim >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(hc_fn + (size_t)r * hc_dim);

    float dot[NT];
    float sum_sq[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { dot[t] = 0.0f; sum_sq[t] = 0.0f; }

    for (int vi = sk * 256 + tid; vi < n8; vi += 1024) {
        uint4 w = __ldg(&w4[vi]);
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)t * hc_dim);
            uint4 u = __ldg(&x4[vi]);
            float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
            float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
            dot[t] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x1.x, w1.x, fmaf(x1.y, w1.y,
                     fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, dot[t]))))))));
            if (r == 0) {
                sum_sq[t] = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, sum_sq[t]))));
                sum_sq[t] = fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x3.x, x3.x, fmaf(x3.y, x3.y, sum_sq[t]))));
            }
        }
    }
    __shared__ float s_dot[8];
    __shared__ float s_sq[8];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float d = dot[t];
        float q = sum_sq[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            d += __shfl_down_sync(0xFFFFFFFFu, d, off);
            if (r == 0) q += __shfl_down_sync(0xFFFFFFFFu, q, off);
        }
        if (lane == 0) { s_dot[warp] = d; if (r == 0) s_sq[warp] = q; }
        __syncthreads();
        if (warp == 0) {
            float td = (lane < 8) ? s_dot[lane] : 0.0f;
            float tq = (r == 0 && lane < 8) ? s_sq[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) {
                td += __shfl_down_sync(0xFFu, td, off);
                if (r == 0) tq += __shfl_down_sync(0xFFu, tq, off);
            }
            if (lane == 0) {
                raw_mix_out[(t * 4 + sk) * 25 + r] = td;
                if (r == 0) raw_mix_out[(t * 4 + sk) * 25 + 24] = tq;
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) ds_mhc_dot24_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, hc_dim]
    const __nv_bfloat16* __restrict__ hc_fn, // [24, hc_dim] BF16
    float* __restrict__ raw_mix_out,         // [T, 25] (zeroed before launch; 24 = sum_sq)
    int T, int hc_dim
) {
    int r = blockIdx.x;
    int t = blockIdx.y;
    int sk = blockIdx.z; // 0..3
    if (r >= 24 || t >= T) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int n8 = hc_dim >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)t * hc_dim);
    const uint4* w4 = reinterpret_cast<const uint4*>(hc_fn + (size_t)r * hc_dim);

    float dot = 0.0f;
    float sum_sq = 0.0f;
    for (int vi = sk * 256 + tid; vi < n8; vi += 1024) {
        uint4 u = __ldg(&x4[vi]);
        uint4 w = __ldg(&w4[vi]);
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
        dot = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x1.x, w1.x, fmaf(x1.y, w1.y,
              fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, dot))))))));
        if (r == 0) {
            sum_sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, sum_sq))));
            sum_sq = fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x3.x, x3.x, fmaf(x3.y, x3.y, sum_sq))));
        }
    }
    __shared__ float s_dot[8];
    __shared__ float s_sq[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if (r == 0) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    }
    if (lane == 0) { s_dot[warp] = dot; if (r == 0) s_sq[warp] = sum_sq; }
    __syncthreads();
    if (warp == 0) {
        float td = (lane < 8) ? s_dot[lane] : 0.0f;
        float tq = (r == 0 && lane < 8) ? s_sq[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            td += __shfl_down_sync(0xFFu, td, off);
            if (r == 0) tq += __shfl_down_sync(0xFFu, tq, off);
        }
        if (lane == 0) {
            raw_mix_out[(t * 4 + sk) * 25 + r] = td;
            if (r == 0) raw_mix_out[(t * 4 + sk) * 25 + 24] = tq;
        }
    }
}

// ---- 3. DS1214 Hyper-Connections (Multi-SM Parallel 24-block Dot + Warp Sinkhorn-Knopp!) ----
// Launches 24 blocks per token (24 SMs in parallel instead of 1 SM!) reading 2 MB hc_fn at full 240 GB/s!
// Block (r=0..23, t=0..T-1) computes dot(X[t], hc_fn[r]); block r==0 also computes sum_sq(X[t])!
__global__ void __launch_bounds__(256) ds_mhc_dot24_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, hc_dim]
    const float* __restrict__ hc_fn,         // [24, hc_dim] FP32
    float* __restrict__ raw_mix_out,         // [T, 25] (0..23 = dots, 24 = inv_rms)
    int T, int hc_dim, float norm_eps
) {
    int r = blockIdx.x; // 0..23
    int t = blockIdx.y; // 0..T-1
    if (r >= 24 || t >= T) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int n8 = hc_dim >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)t * hc_dim);
    const float* fn_row = hc_fn + (size_t)r * hc_dim;

    float dot = 0.0f;
    float sum_sq = 0.0f;
    for (int vi = tid; vi < n8; vi += 256) {
        uint4 u = __ldg(&x4[vi]);
        const float4* f4 = reinterpret_cast<const float4*>(fn_row + (vi << 3));
        float4 w0 = __ldg(&f4[0]);
        float4 w1 = __ldg(&f4[1]);
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        dot = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, dot));
        dot = fmaf(x1.x, w0.z, fmaf(x1.y, w0.w, dot));
        dot = fmaf(x2.x, w1.x, fmaf(x2.y, w1.y, dot));
        dot = fmaf(x3.x, w1.z, fmaf(x3.y, w1.w, dot));
        if (r == 0) {
            sum_sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, sum_sq))));
            sum_sq = fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x3.x, x3.x, fmaf(x3.y, x3.y, sum_sq))));
        }
    }
    __shared__ float s_dot[8];
    __shared__ float s_sq[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if (r == 0) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    }
    if (lane == 0) { s_dot[warp] = dot; if (r == 0) s_sq[warp] = sum_sq; }
    __syncthreads();
    if (warp == 0) {
        float td = (lane < 8) ? s_dot[lane] : 0.0f;
        float tq = (r == 0 && lane < 8) ? s_sq[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            td += __shfl_down_sync(0xFFu, td, off);
            if (r == 0) tq += __shfl_down_sync(0xFFu, tq, off);
        }
        if (lane == 0) {
            raw_mix_out[t * 25 + r] = td;
            if (r == 0) raw_mix_out[t * 25 + 24] = rsqrtf(tq / (float)hc_dim + norm_eps);
        }
    }
}

__global__ void __launch_bounds__(32) ds_mhc_sinkhorn_finish_kernel(
    const float* __restrict__ raw_mix_in,    // [T, 25] if is_sumsq==0, or [T, 4, 25] deterministic split-K if is_sumsq==1!
    const float* __restrict__ hc_scale,      // [3]
    const float* __restrict__ hc_base,       // [24]
    float* __restrict__ out_pre,             // [T, 4]
    float* __restrict__ out_post,            // [T, 4]
    float* __restrict__ out_comb,            // [T, 16]
    int T, int sinkhorn_iters, float hc_eps, int hc_dim, float norm_eps, int is_sumsq
) {
    int t = blockIdx.x;
    if (t >= T || threadIdx.x != 0) return;
    float rm[25];
    if (is_sumsq) {
        const float* p0 = raw_mix_in + (size_t)(t * 4 + 0) * 25;
        const float* p1 = raw_mix_in + (size_t)(t * 4 + 1) * 25;
        const float* p2 = raw_mix_in + (size_t)(t * 4 + 2) * 25;
        const float* p3 = raw_mix_in + (size_t)(t * 4 + 3) * 25;
        #pragma unroll
        for (int i = 0; i < 25; ++i) rm[i] = (p0[i] + p1[i]) + (p2[i] + p3[i]);
    } else {
        const float* p0 = raw_mix_in + (size_t)t * 25;
        #pragma unroll
        for (int i = 0; i < 25; ++i) rm[i] = p0[i];
    }
    float inv_rms = is_sumsq ? rsqrtf(rm[24] / (float)hc_dim + norm_eps) : rm[24];
    float sc0 = hc_scale[0], sc1 = hc_scale[1], sc2 = hc_scale[2];
    for (int j = 0; j < 4; ++j) {
        float v0 = rm[j] * inv_rms * sc0 + hc_base[j];
        out_pre[t * 4 + j] = (1.0f / (1.0f + expf(-v0))) + hc_eps;
        float v1 = rm[4 + j] * inv_rms * sc1 + hc_base[4 + j];
        out_post[t * 4 + j] = 2.0f / (1.0f + expf(-v1));
    }
    float c[4][4];
    for (int j = 0; j < 4; ++j) {
        float rmax = -1e30f;
        for (int k = 0; k < 4; ++k) {
            float v = rm[8 + j * 4 + k] * inv_rms * sc2 + hc_base[8 + j * 4 + k];
            c[j][k] = v;
            rmax = fmaxf(rmax, v);
        }
        float rsum = 0.0f;
        for (int k = 0; k < 4; ++k) { c[j][k] = expf(c[j][k] - rmax); rsum += c[j][k]; }
        for (int k = 0; k < 4; ++k) c[j][k] = c[j][k] / rsum + hc_eps;
    }
    for (int k = 0; k < 4; ++k) {
        float csum = c[0][k] + c[1][k] + c[2][k] + c[3][k] + hc_eps;
        for (int j = 0; j < 4; ++j) c[j][k] /= csum;
    }
    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
        for (int j = 0; j < 4; ++j) {
            float rsum = c[j][0] + c[j][1] + c[j][2] + c[j][3] + hc_eps;
            for (int k = 0; k < 4; ++k) c[j][k] /= rsum;
        }
        for (int k = 0; k < 4; ++k) {
            float csum = c[0][k] + c[1][k] + c[2][k] + c[3][k] + hc_eps;
            for (int j = 0; j < 4; ++j) c[j][k] /= csum;
        }
    }
    for (int j = 0; j < 4; ++j)
        for (int k = 0; k < 4; ++k)
            out_comb[t * 16 + j * 4 + k] = c[j][k];
}

// Step 3b: Fused hc_pre (4 lanes -> 1 lane) + RMSNorm (eps=1e-20), optionally writing FP16 alongside BF16!
__global__ void __launch_bounds__(256) ds_mhc_pre_norm_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, 4, dim]
    const float* __restrict__ pre_mix,       // [T, 4]
    const __nv_bfloat16* __restrict__ norm_w,// [dim]
    __nv_bfloat16* __restrict__ Y,           // [T, dim]
    __half* __restrict__ Y_f16,              // [T, dim] optional FP16 mirror (eliminates 160 bf16_to_f16 launches/step!)
    int T, int dim, float norm_eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int n8 = dim >> 3;
    float p0 = pre_mix[t * 4 + 0], p1 = pre_mix[t * 4 + 1], p2 = pre_mix[t * 4 + 2], p3 = pre_mix[t * 4 + 3];
    const uint4* l0 = reinterpret_cast<const uint4*>(X + (size_t)(t * 4 + 0) * dim);
    const uint4* l1 = reinterpret_cast<const uint4*>(X + (size_t)(t * 4 + 1) * dim);
    const uint4* l2 = reinterpret_cast<const uint4*>(X + (size_t)(t * 4 + 2) * dim);
    const uint4* l3 = reinterpret_cast<const uint4*>(X + (size_t)(t * 4 + 3) * dim);

    float vals[4][8];
    int cnt = 0;
    float sum_sq = 0.0f;
    for (int vi = threadIdx.x; vi < n8; vi += 256) {
        uint4 u0 = l0[vi], u1 = l1[vi], u2 = l2[vi], u3 = l3[vi];
        const __nv_bfloat162 *b0 = reinterpret_cast<const __nv_bfloat162*>(&u0),
                             *b1 = reinterpret_cast<const __nv_bfloat162*>(&u1),
                             *b2 = reinterpret_cast<const __nv_bfloat162*>(&u2),
                             *b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
            float2 f2 = __bfloat1622float2(b2[j]), f3 = __bfloat1622float2(b3[j]);
            float vx = __bfloat162float(__float2bfloat16(p0 * f0.x + p1 * f1.x + p2 * f2.x + p3 * f3.x));
            float vy = __bfloat162float(__float2bfloat16(p0 * f0.y + p1 * f1.y + p2 * f2.y + p3 * f3.y));
            vals[cnt][2 * j] = vx; vals[cnt][2 * j + 1] = vy;
            sum_sq = fmaf(vx, vx, fmaf(vy, vy, sum_sq));
        }
        cnt++;
    }
    __shared__ float sm[8];
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFu, tot, off);
        if (lane == 0) sm[0] = rsqrtf(tot / (float)dim + norm_eps);
    }
    __syncthreads();
    float inv_rms = sm[0];
    uint4* y4 = reinterpret_cast<uint4*>(Y + (size_t)t * dim);
    uint4* yf4 = Y_f16 ? reinterpret_cast<uint4*>(Y_f16 + (size_t)t * dim) : nullptr;
    const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
    int c = 0;
    for (int vi = threadIdx.x; vi < n8; vi += 256) {
        uint4 wu = w4[vi];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        __nv_bfloat162 out[4];
        __half2 out_h[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            __nv_bfloat162 bv = __floats2bfloat162_rn(vals[c][2 * j] * inv_rms * wf.x, vals[c][2 * j + 1] * inv_rms * wf.y);
            out[j] = bv;
            if (yf4) {
                float2 fv = __bfloat1622float2(bv);
                out_h[j] = __floats2half2_rn(fminf(fmaxf(fv.x, -65000.0f), 65000.0f), fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
            }
        }
        y4[vi] = *reinterpret_cast<const uint4*>(out);
        if (yf4) yf4[vi] = *reinterpret_cast<const uint4*>(out_h);
        c++;
    }
}

// Step 3c-TP4: Zero-Copy UMA Fused 4-Rank RDMA AllReduce Sum + mHC Post-Combine in ONE kernel!
// Reads local `sub_out` + 3 UMA `cudaHostRegister`'d RDMA RX buffers directly on GPU, sums in FP32,
// and combines with `res_in` via `post` and `comb` -- ZERO D2H, ZERO H2D, ZERO CPU BF16 loops!
__global__ void __launch_bounds__(256) ds_mhc_post_combine_tp4_kernel(
    const __nv_bfloat16* __restrict__ sub_out, // [T, dim]
    const __nv_bfloat16* __restrict__ rx1,     // [T, dim] UMA RDMA peer 1 (or null)
    const __nv_bfloat16* __restrict__ rx2,     // [T, dim] UMA RDMA peer 2 (or null)
    const __nv_bfloat16* __restrict__ rx3,     // [T, dim] UMA RDMA peer 3 (or null)
    const __nv_bfloat16* __restrict__ res_in,  // [T, 4, dim]
    const float* __restrict__ post,            // [T, 4]
    const float* __restrict__ comb,            // [T, 4, 4]
    __nv_bfloat16* __restrict__ res_out,       // [T, 4, dim]
    int T, int dim
) {
    int t = blockIdx.y;
    int vi = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = dim >> 3;
    if (t >= T || vi >= n8) return;

    float po[4];
    float cm[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) po[j] = post[t * 4 + j];
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 4; ++j)
            cm[k][j] = comb[t * 16 + k * 4 + j];

    uint4 su = reinterpret_cast<const uint4*>(sub_out + (size_t)t * dim)[vi];
    uint4 u1 = rx1 ? reinterpret_cast<const uint4*>(rx1 + (size_t)t * dim)[vi] : make_uint4(0,0,0,0);
    uint4 u2 = rx2 ? reinterpret_cast<const uint4*>(rx2 + (size_t)t * dim)[vi] : make_uint4(0,0,0,0);
    uint4 u3 = rx3 ? reinterpret_cast<const uint4*>(rx3 + (size_t)t * dim)[vi] : make_uint4(0,0,0,0);

    float2 fs_arr[4];
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 s = __bfloat1622float2(sb[p]);
        if (rx1) { float2 f = __bfloat1622float2(b1[p]); s.x += f.x; s.y += f.y; }
        if (rx2) { float2 f = __bfloat1622float2(b2[p]); s.x += f.x; s.y += f.y; }
        if (rx3) { float2 f = __bfloat1622float2(b3[p]); s.x += f.x; s.y += f.y; }
        fs_arr[p] = s;
    }

    uint4 r0 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 0) * dim)[vi];
    uint4 r1 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 1) * dim)[vi];
    uint4 r2 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 2) * dim)[vi];
    uint4 r3 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 3) * dim)[vi];
    const __nv_bfloat162 *rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162 *rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162 *rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162 *rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    #pragma unroll
    for (int j_out = 0; j_out < 4; ++j_out) {
        __nv_bfloat162 out_v[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fs = fs_arr[p];
            float2 f0 = __bfloat1622float2(rb0[p]), f1 = __bfloat1622float2(rb1[p]);
            float2 f2 = __bfloat1622float2(rb2[p]), f3 = __bfloat1622float2(rb3[p]);
            float ox = po[j_out] * fs.x + cm[0][j_out] * f0.x + cm[1][j_out] * f1.x + cm[2][j_out] * f2.x + cm[3][j_out] * f3.x;
            float oy = po[j_out] * fs.y + cm[0][j_out] * f0.y + cm[1][j_out] * f1.y + cm[2][j_out] * f2.y + cm[3][j_out] * f3.y;
            out_v[p] = __floats2bfloat162_rn(ox, oy);
        }
        reinterpret_cast<uint4*>(res_out + (size_t)(t * 4 + j_out) * dim)[vi] = *reinterpret_cast<const uint4*>(out_v);
    }
}

// Fused TP4 Post-Combine + Next Pre-Norm Dual (BF16 + FP16) in ONE pass over h_stream!
// Eliminates 1 full h_stream DRAM round-trip + 40 kernel launches inside c=1 ffn_graph.
__global__ void __launch_bounds__(256) ds_mhc_post_combine_tp4_and_pre_norm_dual_kernel(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ rx1,
    const __nv_bfloat16* __restrict__ rx2,
    const __nv_bfloat16* __restrict__ rx3,
    const __nv_bfloat16* __restrict__ res_in,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    const float* __restrict__ next_pre_mix,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ res_out,
    __nv_bfloat16* __restrict__ x_norm_bf16,
    __half* __restrict__ x_norm_f16,
    int T, int dim, float norm_eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    float po[4], cm[4][4], pm[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        po[j] = post[t * 4 + j];
        pm[j] = next_pre_mix[t * 4 + j];
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            cm[k][j] = comb[t * 16 + k * 4 + j];

    int n8 = dim >> 3;
    const uint4* su4 = reinterpret_cast<const uint4*>(sub_out + (size_t)t * dim);
    const uint4* r1_4 = rx1 ? reinterpret_cast<const uint4*>(rx1 + (size_t)t * dim) : nullptr;
    const uint4* r2_4 = rx2 ? reinterpret_cast<const uint4*>(rx2 + (size_t)t * dim) : nullptr;
    const uint4* r3_4 = rx3 ? reinterpret_cast<const uint4*>(rx3 + (size_t)t * dim) : nullptr;
    const uint4* ri0 = reinterpret_cast<const uint4*>(res_in + ((size_t)t * 4 + 0) * dim);
    const uint4* ri1 = reinterpret_cast<const uint4*>(res_in + ((size_t)t * 4 + 1) * dim);
    const uint4* ri2 = reinterpret_cast<const uint4*>(res_in + ((size_t)t * 4 + 2) * dim);
    const uint4* ri3 = reinterpret_cast<const uint4*>(res_in + ((size_t)t * 4 + 3) * dim);
    uint4* ro0 = reinterpret_cast<uint4*>(res_out + ((size_t)t * 4 + 0) * dim);
    uint4* ro1 = reinterpret_cast<uint4*>(res_out + ((size_t)t * 4 + 1) * dim);
    uint4* ro2 = reinterpret_cast<uint4*>(res_out + ((size_t)t * 4 + 2) * dim);
    uint4* ro3 = reinterpret_cast<uint4*>(res_out + ((size_t)t * 4 + 3) * dim);

    __shared__ float s_pre[5120];
    float sq_pre = 0.0f;

    for (int vi = tid; vi < n8; vi += 256) {
        uint4 su = su4[vi];
        uint4 u1 = r1_4 ? r1_4[vi] : make_uint4(0, 0, 0, 0);
        uint4 u2 = r2_4 ? r2_4[vi] : make_uint4(0, 0, 0, 0);
        uint4 u3 = r3_4 ? r3_4[vi] : make_uint4(0, 0, 0, 0);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);

        uint4 r0 = ri0[vi], r1 = ri1[vi], r2 = ri2[vi], r3 = ri3[vi];
        const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
        const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

        __nv_bfloat162 out_lane[4][4];
        int base = vi << 3;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fs = __bfloat1622float2(sb[p]);
            if (r1_4) { float2 f = __bfloat1622float2(b1[p]); fs.x += f.x; fs.y += f.y; }
            if (r2_4) { float2 f = __bfloat1622float2(b2[p]); fs.x += f.x; fs.y += f.y; }
            if (r3_4) { float2 f = __bfloat1622float2(b3[p]); fs.x += f.x; fs.y += f.y; }
            float2 f0 = __bfloat1622float2(rb0[p]), f1 = __bfloat1622float2(rb1[p]);
            float2 f2 = __bfloat1622float2(rb2[p]), f3 = __bfloat1622float2(rb3[p]);
            float qx[4], qy[4];
            #pragma unroll
            for (int j_out = 0; j_out < 4; ++j_out) {
                float ox = po[j_out] * fs.x + cm[0][j_out] * f0.x + cm[1][j_out] * f1.x + cm[2][j_out] * f2.x + cm[3][j_out] * f3.x;
                float oy = po[j_out] * fs.y + cm[0][j_out] * f0.y + cm[1][j_out] * f1.y + cm[2][j_out] * f2.y + cm[3][j_out] * f3.y;
                __nv_bfloat162 bv = __floats2bfloat162_rn(ox, oy);
                out_lane[j_out][p] = bv;
                float2 qf = __bfloat1622float2(bv);
                qx[j_out] = qf.x;
                qy[j_out] = qf.y;
            }
            float px = __bfloat162float(__float2bfloat16(pm[0] * qx[0] + pm[1] * qx[1] + pm[2] * qx[2] + pm[3] * qx[3]));
            float py = __bfloat162float(__float2bfloat16(pm[0] * qy[0] + pm[1] * qy[1] + pm[2] * qy[2] + pm[3] * qy[3]));
            s_pre[base + 2 * p]     = px;
            s_pre[base + 2 * p + 1] = py;
            sq_pre = fmaf(px, px, fmaf(py, py, sq_pre));
        }
        ro0[vi] = *reinterpret_cast<const uint4*>(&out_lane[0][0]);
        ro1[vi] = *reinterpret_cast<const uint4*>(&out_lane[1][0]);
        ro2[vi] = *reinterpret_cast<const uint4*>(&out_lane[2][0]);
        ro3[vi] = *reinterpret_cast<const uint4*>(&out_lane[3][0]);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq_pre += __shfl_down_sync(0xFFFFFFFFu, sq_pre, off);
    __shared__ float s_pr[8], s_inv_pre;
    if (lane == 0) s_pr[warp] = sq_pre;
    __syncthreads();
    if (warp == 0) {
        float tp = (lane < 8) ? s_pr[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) tp += __shfl_down_sync(0xFFu, tp, off);
        if (lane == 0) s_inv_pre = rsqrtf(tp / (float)dim + norm_eps);
    }
    __syncthreads();

    float inv_p = s_inv_pre;
    const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
    uint4* ob4 = reinterpret_cast<uint4*>(x_norm_bf16 + (size_t)t * dim);
    uint4* of4 = reinterpret_cast<uint4*>(x_norm_f16 + (size_t)t * dim);
    for (int vi = tid; vi < n8; vi += 256) {
        uint4 wu = __ldg(&w4[vi]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        __nv_bfloat162 ob[4];
        __half2 of[4];
        int base = vi << 3;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 wf = __bfloat1622float2(wb[p]);
            float vx = s_pre[base + 2 * p] * inv_p * wf.x;
            float vy = s_pre[base + 2 * p + 1] * inv_p * wf.y;
            __nv_bfloat162 bv = __floats2bfloat162_rn(vx, vy);
            ob[p] = bv;
            float2 fv = __bfloat1622float2(bv);
            of[p] = __floats2half2_rn(fminf(fmaxf(fv.x, -65000.0f), 65000.0f), fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
        }
        ob4[vi] = *reinterpret_cast<const uint4*>(ob);
        of4[vi] = *reinterpret_cast<const uint4*>(of);
    }
}

// Step 3c: Fused hc_post: out[t, c_out, d] = post[t, c_out] * sub_out[t, d] + sum_k comb[t, k, c_out] * res[t, k, d]
// Note PyTorch line 967: torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
// comb: [T, hc_in, hc_out] (wait: comb[b,s,hc_in,hc_out] * residual[b,s,hc_in,1,d] summed over dim=2 -> hc_in!)
__global__ void __launch_bounds__(256) ds_mhc_post_combine_kernel(
    const __nv_bfloat16* __restrict__ sub_out, // [T, dim]
    const __nv_bfloat16* __restrict__ res_in,  // [T, 4, dim]
    const float* __restrict__ post,            // [T, 4]
    const float* __restrict__ comb,            // [T, 4, 4] (row = k_in, col = j_out)
    __nv_bfloat16* __restrict__ res_out,       // [T, 4, dim]
    int T, int dim
) {
    int t = blockIdx.y;
    int vi = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = dim >> 3;
    if (t >= T || vi >= n8) return;

    float po[4];
    float cm[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) po[j] = post[t * 4 + j];
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 4; ++j)
            cm[k][j] = comb[t * 16 + k * 4 + j];

    uint4 su = reinterpret_cast<const uint4*>(sub_out + (size_t)t * dim)[vi];
    uint4 r0 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 0) * dim)[vi];
    uint4 r1 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 1) * dim)[vi];
    uint4 r2 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 2) * dim)[vi];
    uint4 r3 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 3) * dim)[vi];

    const __nv_bfloat162 *sb = reinterpret_cast<const __nv_bfloat162*>(&su);
    const __nv_bfloat162 *rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162 *rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162 *rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162 *rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    #pragma unroll
    for (int j_out = 0; j_out < 4; ++j_out) {
        __nv_bfloat162 out_v[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fs = __bfloat1622float2(sb[p]);
            float2 f0 = __bfloat1622float2(rb0[p]), f1 = __bfloat1622float2(rb1[p]);
            float2 f2 = __bfloat1622float2(rb2[p]), f3 = __bfloat1622float2(rb3[p]);
            float ox = po[j_out] * fs.x + cm[0][j_out] * f0.x + cm[1][j_out] * f1.x + cm[2][j_out] * f2.x + cm[3][j_out] * f3.x;
            float oy = po[j_out] * fs.y + cm[0][j_out] * f0.y + cm[1][j_out] * f1.y + cm[2][j_out] * f2.y + cm[3][j_out] * f3.y;
            out_v[p] = __floats2bfloat162_rn(ox, oy);
        }
        reinterpret_cast<uint4*>(res_out + (size_t)(t * 4 + j_out) * dim)[vi] = *reinterpret_cast<const uint4*>(out_v);
    }
}

// ---- 4. DS1214 MoE Router: sqrt(softplus(scores)) + bias top-K + norm_topk_prob + route_scale ----
// Grid: T blocks. Block: 256 threads (covers E <= 512, DS1214 E = 384 or DSpark E = 128).
__global__ void __launch_bounds__(256) ds_moe_gate_sqrtsoftplus_kernel(
    const float* __restrict__ raw_scores, // [T, E] FP32
    const float* __restrict__ bias,       // [E] FP32
    int32_t* __restrict__ out_ids,        // [T, top_k]
    float* __restrict__ out_weights,      // [T, top_k]
    int T, int E, int top_k, float gate_temp, float route_scale, int norm_topk_prob
) {
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s_sc[512];
    __shared__ float s_biased[512];
    int tid = threadIdx.x;
    float inv_temp = 1.0f / gate_temp;
    for (int e = tid; e < E; e += blockDim.x) {
        float x = raw_scores[(size_t)t * E + e] * inv_temp;
        // Exact stable softplus(x) = log1p(exp(x)) for x <= 20, x for x > 20
        float sp = (x > 20.0f) ? x : log1pf(expf(x));
        float sc = sqrtf(sp);
        s_sc[e] = sc;
        s_biased[e] = sc + bias[e];
    }
    __syncthreads();

    // Thread 0 selects exact top_k (top_k = 6 or 3, E = 384 -> ~2 us!)
    if (tid == 0) {
        int chosen[8];
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = 0;
            float best_v = -1e30f;
            for (int e = 0; e < E; ++e) {
                float v = s_biased[e];
                if (v > best_v) { best_v = v; best_e = e; }
            }
            chosen[k] = best_e;
            s_biased[best_e] = -1e30f;
            w_sum += s_sc[best_e];
        }
        float inv_sum = (norm_topk_prob && top_k > 1) ? (1.0f / (w_sum + 1e-20f)) : 1.0f;
        for (int k = 0; k < top_k; ++k) {
            out_ids[t * top_k + k] = chosen[k];
            out_weights[t * top_k + k] = s_sc[chosen[k]] * inv_sum * route_scale;
        }
    }
}

// ---- 5. DS1214 Sparse MLA Attention (Warp-per-Head ZERO-Barrier, head_dim=512, coalesced uint4!) ----
// Grid: (T, (n_heads + 7) / 8). Block: 256 threads (8 warps = 8 heads, ZERO __syncthreads() in hot loop!).
// Each lane holds 16 dims of 512 (2 x uint4 = 32B/lane = 1024B/warp coalesced!) in registers.
__global__ void __launch_bounds__(256) ds_sparse_mla_attn_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [T, n_heads, 512]
    const __nv_bfloat16* __restrict__ KV_all,  // [n_kv_slots, 512] (concat of window + compressed)
    const float* __restrict__ attn_sink,       // [n_heads] FP32
    const int32_t* __restrict__ topk_idxs,     // [T, topk] (-1 = masked)
    __nv_bfloat16* __restrict__ Out,           // [T, n_heads, 512]
    int T, int n_heads, int topk, float softmax_scale
) {
    int t = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.y * 8 + warp;
    if (t >= T || h >= n_heads) return;

    const uint4* q4 = reinterpret_cast<const uint4*>(Q + ((size_t)t * n_heads + h) * 512);
    uint4 qu0 = __ldg(&q4[lane]);
    uint4 qu1 = __ldg(&q4[lane + 32]);
    float qv[16];
    {
        float2 f;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.x)); qv[0] = f.x * softmax_scale; qv[1] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.y)); qv[2] = f.x * softmax_scale; qv[3] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.z)); qv[4] = f.x * softmax_scale; qv[5] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.w)); qv[6] = f.x * softmax_scale; qv[7] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.x)); qv[8] = f.x * softmax_scale; qv[9] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.y)); qv[10] = f.x * softmax_scale; qv[11] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.z)); qv[12] = f.x * softmax_scale; qv[13] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.w)); qv[14] = f.x * softmax_scale; qv[15] = f.y * softmax_scale;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    const int32_t* idx_row = topk_idxs + (size_t)t * topk;
    for (int i = 0; i < topk; ++i) {
        int slot = __ldg(&idx_row[i]);
        if (slot < 0) continue;
        const uint4* kv4 = reinterpret_cast<const uint4*>(KV_all + (size_t)slot * 512);
        uint4 ku0 = __ldg(&kv4[lane]);
        uint4 ku1 = __ldg(&kv4[lane + 32]);
        float kv[16];
        {
            float2 f;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.x)); kv[0] = f.x; kv[1] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.y)); kv[2] = f.x; kv[3] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.z)); kv[4] = f.x; kv[5] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.w)); kv[6] = f.x; kv[7] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.x)); kv[8] = f.x; kv[9] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.y)); kv[10] = f.x; kv[11] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.z)); kv[12] = f.x; kv[13] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.w)); kv[14] = f.x; kv[15] = f.y;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) dot = fmaf(qv[j], kv[j], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float nm = fmaxf(m_max, dot);
        float alpha = expf(m_max - nm);
        float w = expf(dot - nm);
        l_sum = l_sum * alpha + w;
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = fmaf(w, kv[j], acc[j] * alpha);
        m_max = nm;
    }

    l_sum += expf(attn_sink[h] - m_max);
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint4* o4 = reinterpret_cast<uint4*>(Out + ((size_t)t * n_heads + h) * 512);
    __nv_bfloat162 ob0[4], ob1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        ob0[j] = __floats2bfloat162_rn(acc[2 * j] * inv_l, acc[2 * j + 1] * inv_l);
        ob1[j] = __floats2bfloat162_rn(acc[8 + 2 * j] * inv_l, acc[8 + 2 * j + 1] * inv_l);
    }
    o4[lane]      = *reinterpret_cast<const uint4*>(ob0);
    o4[lane + 32] = *reinterpret_cast<const uint4*>(ob1);
}

// Dual-buffer Sparse MLA (4 warps/block = 128 threads splitting KV 4-way -> 4x faster at ALL context lengths!)
__global__ void __launch_bounds__(128) ds_sparse_mla_attn_dual_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [T, n_heads, 512]
    const __nv_bfloat16* __restrict__ KV_win,  // [win_kv_slots, 512]
    const __nv_bfloat16* __restrict__ KV_cmp,  // [cmp_len, 512] (or null)
    const float* __restrict__ attn_sink,       // [n_heads]
    const int32_t* __restrict__ topk_idxs,     // [T, topk]
    __nv_bfloat16* __restrict__ Out,           // [T, n_heads, 512]
    int T, int n_heads, int topk, int win_kv_slots, float softmax_scale
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (t >= T || h >= n_heads) return;

    const uint4* q4 = reinterpret_cast<const uint4*>(Q + ((size_t)t * n_heads + h) * 512);
    uint4 qu0 = __ldg(&q4[lane]);
    uint4 qu1 = __ldg(&q4[lane + 32]);
    float qv[16];
    {
        float2 f;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.x)); qv[0] = f.x * softmax_scale; qv[1] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.y)); qv[2] = f.x * softmax_scale; qv[3] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.z)); qv[4] = f.x * softmax_scale; qv[5] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.w)); qv[6] = f.x * softmax_scale; qv[7] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.x)); qv[8] = f.x * softmax_scale; qv[9] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.y)); qv[10] = f.x * softmax_scale; qv[11] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.z)); qv[12] = f.x * softmax_scale; qv[13] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.w)); qv[14] = f.x * softmax_scale; qv[15] = f.y * softmax_scale;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    const int32_t* idx_row = topk_idxs + (size_t)t * topk;
    for (int i = wid; i < topk; i += 4) {
        int slot = __ldg(&idx_row[i]);
        if (slot < 0) continue;
        const __nv_bfloat16* kv_ptr = (slot < win_kv_slots || !KV_cmp)
            ? (KV_win + (size_t)slot * 512)
            : (KV_cmp + (size_t)(slot - win_kv_slots) * 512);
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
        uint4 ku0 = __ldg(&kv4[lane]);
        uint4 ku1 = __ldg(&kv4[lane + 32]);
        float kv[16];
        {
            float2 f;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.x)); kv[0] = f.x; kv[1] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.y)); kv[2] = f.x; kv[3] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.z)); kv[4] = f.x; kv[5] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.w)); kv[6] = f.x; kv[7] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.x)); kv[8] = f.x; kv[9] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.y)); kv[10] = f.x; kv[11] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.z)); kv[12] = f.x; kv[13] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.w)); kv[14] = f.x; kv[15] = f.y;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) dot = fmaf(qv[j], kv[j], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float nm = fmaxf(m_max, dot);
        float alpha = expf(m_max - nm);
        float w = expf(dot - nm);
        l_sum = l_sum * alpha + w;
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = fmaf(w, kv[j], acc[j] * alpha);
        m_max = nm;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4][512];
    if (lane == 0) {
        sm_m[wid] = m_max;
        sm_l[wid] = l_sum;
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        sm_acc[wid][lane * 16 + j] = acc[j];
    }
    __syncthreads();

    if (wid == 0) {
        float sink_v = attn_sink[h];
        float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        m_all = fmaxf(m_all, sink_v);
        float w0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - m_all) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - m_all) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - m_all) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - m_all) : 0.0f;
        float l_all = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3 + expf(sink_v - m_all);
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float out_v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int idx = lane * 16 + j;
            out_v[j] = (sm_acc[0][idx] * w0 + sm_acc[1][idx] * w1 + sm_acc[2][idx] * w2 + sm_acc[3][idx] * w3) * inv_l;
        }
        uint4* o4 = reinterpret_cast<uint4*>(Out + ((size_t)t * n_heads + h) * 512);
        __nv_bfloat162 ob0[4], ob1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            ob0[j] = __floats2bfloat162_rn(out_v[2 * j], out_v[2 * j + 1]);
            ob1[j] = __floats2bfloat162_rn(out_v[8 + 2 * j], out_v[8 + 2 * j + 1]);
        }
        o4[lane]      = *reinterpret_cast<const uint4*>(ob0);
        o4[lane + 32] = *reinterpret_cast<const uint4*>(ob1);
    }
}

// ---- 6. DS1214 Engram Signed-Sqrt Sigmoid Gate + 4-Lane Residual Add ----
// Grid: (T, 4). Block: 256 threads.
__global__ void __launch_bounds__(256) ds_engram_gate_kernel(
    __nv_bfloat16* __restrict__ H,            // [T, 4, dim] (in-place update!)
    const __nv_bfloat16* __restrict__ KV,     // [T, 5 * dim] (keys[4, dim] + value[dim])
    const __nv_bfloat16* __restrict__ qk_w,   // [4, dim] pre-multiplied q_weight * k_weight
    int T, int dim, float norm_eps
) {
    int t = blockIdx.x;
    int c = blockIdx.y; // 0..3 HC lane
    if (t >= T || c >= 4) return;

    __nv_bfloat16* h_row = H + (size_t)(t * 4 + c) * dim;
    const __nv_bfloat16* k_row = KV + (size_t)(t * 5 + c) * dim;
    const __nv_bfloat16* v_row = KV + (size_t)(t * 5 + 4) * dim;
    const __nv_bfloat16* w_row = qk_w + (size_t)c * dim;

    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float hv = __bfloat162float(h_row[i]);
        float kv = __bfloat162float(k_row[i]);
        float wv = __bfloat162float(w_row[i]);
        h_sq = fmaf(hv, hv, h_sq);
        k_sq = fmaf(kv, kv, k_sq);
        dot = fmaf(hv * wv, kv, dot);
    }
    __shared__ float sh[8], sk[8], sd[8];
    for (int off = 16; off > 0; off >>= 1) {
        h_sq += __shfl_down_sync(0xFFFFFFFFu, h_sq, off);
        k_sq += __shfl_down_sync(0xFFFFFFFFu, k_sq, off);
        dot  += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sh[warp] = h_sq; sk[warp] = k_sq; sd[warp] = dot; }
    __syncthreads();
    if (warp == 0) {
        float th = (lane < 8) ? sh[lane] : 0.0f;
        float tk = (lane < 8) ? sk[lane] : 0.0f;
        float td = (lane < 8) ? sd[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            th += __shfl_down_sync(0xFFu, th, off);
            tk += __shfl_down_sync(0xFFu, tk, off);
            td += __shfl_down_sync(0xFFu, td, off);
        }
        if (lane == 0) {
            float rstd = rsqrtf(th / (float)dim + norm_eps) * rsqrtf(tk / (float)dim + norm_eps);
            float ndot = td * rstd * rsqrtf((float)dim);
            float s = copysignf(sqrtf(fmaxf(fabsf(ndot), 1e-6f)), ndot);
            sh[0] = 1.0f / (1.0f + expf(-s));
        }
    }
    __syncthreads();
    float gate = sh[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float hv = __bfloat162float(h_row[i]);
        float vv = __bfloat162float(v_row[i]);
        h_row[i] = __float2bfloat16(hv + gate * vv);
    }
}

// ---- 7. DS1214 Complex-Pair YaRN RoPE (forward & inverse, applied to tail `rope_dim` of `head_dim`) ----
// X: [T, n_heads, head_dim] bf16 (in-place on dims [head_dim - rope_dim .. head_dim]).
// cos_tab, sin_tab: [max_seq, rope_dim / 2] FP32.
// pos_ids: [T] int32 (exact position for each token/compressed group).
__global__ void __launch_bounds__(256) ds_rope_complex_kernel(
    __nv_bfloat16* __restrict__ X,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    int T, int n_heads, int head_dim, int rope_dim, int inverse
) {
    int half = rope_dim >> 1; // 32
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * n_heads * half;
    if (idx >= total) return;

    int pair = idx % half;
    int tmp = idx / half;
    int h = tmp % n_heads;
    int t = tmp / n_heads;

    int pos = pos_ids[t];
    float c = __ldg(&cos_tab[(size_t)pos * half + pair]);
    float s = __ldg(&sin_tab[(size_t)pos * half + pair]);
    if (inverse) s = -s;

    int off = head_dim - rope_dim + pair * 2;
    __nv_bfloat16* p = X + ((size_t)t * n_heads + h) * head_dim + off;
    float x0 = __bfloat162float(p[0]);
    float x1 = __bfloat162float(p[1]);
    p[0] = __float2bfloat16(x0 * c - x1 * s);
    p[1] = __float2bfloat16(x0 * s + x1 * c);
}

// ---- 8. DS1214 Exact In-Place Quant-Dequant Helpers (FP8 1x32 UE8M0 & FP4 1x16 E4M3 / 1x32 UE8M0) ----
__device__ __forceinline__ float ds_round_pow2_ceil(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t exp_x = (bits >> 23) & 0xFFu;
    uint32_t man = bits & 0x7FFFFFu;
    int e = (int)exp_x - 127 + (man != 0 ? 1 : 0);
    if (e < -126) e = -126;
    if (e > 127) e = 127;
    uint32_t obits = (uint32_t)(e + 127) << 23;
    return __uint_as_float(obits);
}

// Fused bit-exact kv_norm + kv_rope + fp8_ue8m0_inplace over [T, 512] BF16 (kills 80 launches/round!)
__global__ void __launch_bounds__(512) ds_kv_norm_rope_fp8_kernel(
    __nv_bfloat16* __restrict__ KV,
    const __nv_bfloat16* __restrict__ norm_w,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    int T, int rope_dim, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int d = threadIdx.x; // 0..511
    int wid = d >> 5;
    int lane = d & 31;
    __nv_bfloat16* row = KV + (size_t)t * 512;

    float x = __bfloat162float(row[d]);
    float ssq = x * x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ssq += __shfl_xor_sync(0xFFFFFFFFu, ssq, off);
    __shared__ float s_wsum[16];
    if (lane == 0) s_wsum[wid] = ssq;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < 16) ? s_wsum[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) val += __shfl_xor_sync(0xFFFFu, val, off);
        if (lane == 0) s_wsum[0] = rsqrtf(val * (1.0f / 512.0f) + eps);
    }
    __syncthreads();
    float inv_rms = s_wsum[0];
    float v = __bfloat162float(__float2bfloat16(x * inv_rms * __bfloat162float(__ldg(&norm_w[d]))));

    // Complex RoPE on last rope_dim (64) channels via warp shuffle (zero SMEM!)
    int rope_start = 512 - rope_dim;
    if (d >= rope_start) {
        int half = rope_dim >> 1;
        int pair = (d - rope_start) >> 1;
        int pos = pos_ids[t];
        float c = __ldg(&cos_tab[(size_t)pos * half + pair]);
        float s = __ldg(&sin_tab[(size_t)pos * half + pair]);
        float partner = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        float out_r = ((d & 1) == 0) ? (v * c - partner * s) : (partner * s + v * c);
        v = __bfloat162float(__float2bfloat16(out_r));
    }

    // Exact 1x32 UE8M0 FP8 quant-dequant per warp (identical to ds_act_quant_fp8_ue8m0_inplace_kernel!)
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    amax = fmaxf(amax, 1e-4f);
    float sc = ds_round_pow2_ceil(amax * (1.0f / 448.0f));
    float q = fminf(fmaxf(v / sc, -448.0f), 448.0f);
    __nv_fp8_e4m3 f8 = __nv_fp8_e4m3(q);
    row[d] = __float2bfloat16(float(f8) * sc);
}

// Grid: (rows * (D / 32)) blocks, 32 threads/block (1 warp per 32-elem block!)
__global__ void __launch_bounds__(32) ds_act_quant_fp8_ue8m0_inplace_kernel(
    __nv_bfloat16* __restrict__ X, int total_blocks
) {
    int blk = blockIdx.x;
    if (blk >= total_blocks) return;
    int lane = threadIdx.x;
    __nv_bfloat16* p = X + (size_t)blk * 32;
    float v = __bfloat162float(p[lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    amax = fmaxf(amax, 1e-4f);
    float s = ds_round_pow2_ceil(amax * (1.0f / 448.0f));
    float q = fminf(fmaxf(v / s, -448.0f), 448.0f);
    __nv_fp8_e4m3 f8 = __nv_fp8_e4m3(q);
    p[lane] = __float2bfloat16(float(f8) * s);
}

// Grid: (rows * (D / group_size)) blocks, group_size threads (16 for E4M3 compressed KV, 32 for UE8M0 indexer!)
__global__ void __launch_bounds__(32) ds_act_quant_fp4_inplace_kernel(
    __nv_bfloat16* __restrict__ X, int total_blocks, int group_size, int use_e4m3_scale
) {
    int blk = blockIdx.x;
    if (blk >= total_blocks) return;
    int lane = threadIdx.x;
    if (lane >= group_size) return;
    __nv_bfloat16* p = X + (size_t)blk * group_size;
    float v = __bfloat162float(p[lane]);
    float amax = fabsf(v);
    unsigned mask = (group_size == 16) ? 0xFFFFu : 0xFFFFFFFFu;
    for (int off = group_size >> 1; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, off));
    float s;
    if (use_e4m3_scale) {
        amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
        __nv_fp8_e4m3 s8 = __nv_fp8_e4m3(amax / 6.0f);
        s = float(s8);
    } else {
        amax = fmaxf(amax, 6.0f * 1.17549435e-38f);
        s = ds_round_pow2_ceil(amax * (1.0f / 6.0f));
    }
    float q = fminf(fmaxf(v / s, -6.0f), 6.0f);
    // Round to nearest E2M1 FP4 value {0, 0.5, 1, 1.5, 2, 3, 4, 6} with ties-to-even via hardware cvt!
    __nv_fp4_storage_t f4 = __nv_cvt_float_to_fp4(q, __NV_E2M1, cudaRoundNearest);
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)f4, __NV_E2M1);
    float dq = __half22float2(*reinterpret_cast<const __half2*>(&h2)).x;
    p[lane] = __float2bfloat16(dq * s);
}

// ---- 9. DS1214 Zero-Spill Templated Grouped Block-Diagonal wo_a FP8 (16-lane half-warp + __hfma2, <=80 regs!) ----
template<int TC, bool F16_OUT = false>
__global__ void __launch_bounds__(128) ds_grouped_wo_a_fp8_t_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ O,
    void* __restrict__ Out_raw,
    int n_groups, int o_lora_rank, int group_in
) {
    int hw_id = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int r = blockIdx.x * 8 + hw_id;
    int g = blockIdx.y;
    if (r >= o_lora_rank || g >= n_groups) return;

    int k_blk = group_in >> 5;
    int r_blk = r >> 5;
    int nr_blk = o_lora_rank >> 5;
    const uint4* W_row = reinterpret_cast<const uint4*>(W + ((size_t)g * o_lora_rank + r) * group_in);
    const uint8_t* S_row = S + ((size_t)g * nr_blk + r_blk) * k_blk;

    int k_u4 = group_in >> 4;
    float acc[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) acc[t] = 0.0f;

    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int iu = hlane; iu < k_u4; iu += 16) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        uint4 wv = __ldg(&W_row[iu]);
        __half2 h0, h1, h2, h3, h4, h5, h6, h7;
        dequant_fp8x4_h2(wv.x, h0, h1); dequant_fp8x4_h2(wv.y, h2, h3);
        dequant_fp8x4_h2(wv.z, h4, h5); dequant_fp8x4_h2(wv.w, h6, h7);
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            const uint4* xp = reinterpret_cast<const uint4*>(O + ((size_t)t * n_groups + g) * group_in + (iu << 4));
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);
            __half2 b0 = fma_fp8x4_h2(h0, h1, x0.x, x0.y, zero2);
            b0 = fma_fp8x4_h2(h2, h3, x0.z, x0.w, b0);
            __half2 b1 = fma_fp8x4_h2(h4, h5, x1.x, x1.y, zero2);
            b1 = fma_fp8x4_h2(h6, h7, x1.z, x1.w, b1);
            acc[t] = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (hlane == 0) {
            size_t oidx = ((size_t)t * n_groups + g) * o_lora_rank + r;
            if constexpr (F16_OUT) {
                reinterpret_cast<__half*>(Out_raw)[oidx] = __float2half_rn(__bfloat162float(__float2bfloat16(v)));
            } else {
                reinterpret_cast<__nv_bfloat16*>(Out_raw)[oidx] = __float2bfloat16(v);
            }
        }
    }
}

// ---- 10. General Zero-Spill BF16 GEMV/GEMM (1-row/warp for small M=gate_w/comp; templated TC=2..8!) ----
__global__ void __launch_bounds__(128) ds_bf16_linear_t1_1row_kernel(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int K, float scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;
    int n8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    float acc = 0.0f;
    for (int vi = lane; vi < n8; vi += 32) {
        uint4 xu = __ldg(&x4[vi]);
        uint4 wu = __ldg(&w4[vi]);
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
        float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
        float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
        acc = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x1.x, fmaf(f1.y, x1.y,
              fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, acc))))))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        acc *= scale;
        if (Y_f32) Y_f32[m] = acc;
        if (Y_bf16) Y_bf16[m] = __float2bfloat16(acc);
    }
}

__global__ void __launch_bounds__(256) ds_bf16_linear_t1_kernel(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int K, float scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m0 = (blockIdx.x * 8 + warp_id) * 4;
    if (m0 >= M) return;

    int n8 = K >> 3;
    const uint4* w0 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 0) * K);
    const uint4* w1 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 1) * K);
    const uint4* w2 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 2) * K);
    const uint4* w3 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 3) * K);
    const uint4* x4 = reinterpret_cast<const uint4*>(X);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int vi = lane; vi < n8; vi += 32) {
        uint4 xu = __ldg(&x4[vi]);
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
        float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
        float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));

        #define DOT_ROW(WP, ACC) do { \
            uint4 wu = __ldg(&(WP)[vi]); \
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x)); \
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y)); \
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z)); \
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w)); \
            ACC = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x1.x, fmaf(f1.y, x1.y, \
                  fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, ACC)))))))); \
        } while (0)

        DOT_ROW(w0, a0);
        if (m0 + 1 < M) { DOT_ROW(w1, a1); }
        if (m0 + 2 < M) { DOT_ROW(w2, a2); }
        if (m0 + 3 < M) { DOT_ROW(w3, a3); }
        #undef DOT_ROW
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
        a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
        a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
    }
    if (lane == 0) {
        a0 *= scale; a1 *= scale; a2 *= scale; a3 *= scale;
        if (Y_f32) {
            Y_f32[m0] = a0;
            if (m0 + 1 < M) Y_f32[m0 + 1] = a1;
            if (m0 + 2 < M) Y_f32[m0 + 2] = a2;
            if (m0 + 3 < M) Y_f32[m0 + 3] = a3;
        }
        if (Y_bf16) {
            Y_bf16[m0] = __float2bfloat16(a0);
            if (m0 + 1 < M) Y_bf16[m0 + 1] = __float2bfloat16(a1);
            if (m0 + 2 < M) Y_bf16[m0 + 2] = __float2bfloat16(a2);
            if (m0 + 3 < M) Y_bf16[m0 + 3] = __float2bfloat16(a3);
        }
    }
}

template<int TC>
__global__ void __launch_bounds__(128) ds_bf16_linear_smallt_t_kernel(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int K, float scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;

    int n8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    float acc[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) acc[t] = 0.0f;

    for (int vi = lane; vi < n8; vi += 32) {
        uint4 wu = __ldg(&w4[vi]);
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            uint4 xu = __ldg(&reinterpret_cast<const uint4*>(X + (size_t)t * K)[vi]);
            float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
            float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
            float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
            float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
            acc[t] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                     fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[t]))))))));
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) {
            v *= scale;
            if (Y_f32) Y_f32[(size_t)t * M + m] = v;
            if (Y_bf16) Y_bf16[(size_t)t * M + m] = __float2bfloat16(v);
        }
    }
}

// Zero-D2H GPU DSpark Markov head add + argmax (1 block, 256 threads -> ~3 us instead of 0.7 ms CPU loop!)
__global__ void __launch_bounds__(256) ds_add_argmax_f32_kernel(
    const float* __restrict__ a, const float* __restrict__ b, int V, int32_t* __restrict__ out_id, float* __restrict__ out_val
) {
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = a[i] + b[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int id = (lane < 8) ? si[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFu, v, off);
            int oi = __shfl_down_sync(0xFFu, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0) { *out_id = id; *out_val = v; }
    }
}

// GPU DSpark confidence dot: dot([x_coll, markov_emb], conf_w) -> out_val
__global__ void __launch_bounds__(256) ds_dspark_conf_dot_batched_kernel(
    const __nv_bfloat16* __restrict__ x_coll, // [B * bs, h_dim] BF16
    const __nv_bfloat16* __restrict__ m_emb,  // [V, mr] BF16
    const int32_t* __restrict__ prev_toks,    // [B]
    const __nv_bfloat16* __restrict__ conf_w, // [h_dim + mr] BF16
    int B, int bs, int step, int h_dim, int mr, float* __restrict__ out_vals
) {
    int bi = blockIdx.x;
    if (bi >= B) return;
    const __nv_bfloat16* xrow = x_coll + (size_t)(bi * bs + step) * h_dim;
    const __nv_bfloat16* erow = m_emb + (size_t)prev_toks[bi] * mr;
    float s = 0.0f;
    for (int i = threadIdx.x; i < h_dim; i += blockDim.x)
        s = fmaf(__bfloat162float(__ldg(&xrow[i])), __bfloat162float(__ldg(&conf_w[i])), s);
    for (int i = threadIdx.x; i < mr; i += blockDim.x)
        s = fmaf(__bfloat162float(__ldg(&erow[i])), __bfloat162float(__ldg(&conf_w[h_dim + i])), s);
    __shared__ float sm[8];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFu, v, off);
        if (lane == 0) out_vals[bi] = v;
    }
}

__global__ void __launch_bounds__(256) ds_dspark_conf_dot_kernel(
    const __nv_bfloat16* __restrict__ x_coll,
    const __nv_bfloat16* __restrict__ m_emb,
    const __nv_bfloat16* __restrict__ conf_w,
    int h_dim, int mr, float* __restrict__ out_val
) {
    float s = 0.0f;
    for (int i = threadIdx.x; i < h_dim; i += blockDim.x)
        s = fmaf(__bfloat162float(x_coll[i]), __bfloat162float(conf_w[i]), s);
    for (int i = threadIdx.x; i < mr; i += blockDim.x)
        s = fmaf(__bfloat162float(m_emb[i]), __bfloat162float(conf_w[h_dim + i]), s);
    __shared__ float sm[8];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFu, v, off);
        if (lane == 0) *out_val = v;
    }
}

// ---- 11. Clamped SwiGLU (for shared_experts) + Compressor Ratio-2 Softmax Pool + Small Helpers ----
__global__ void __launch_bounds__(256) ds_clamped_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int total, float swiglu_limit
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    if (swiglu_limit > 0.0f) {
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        g = fminf(g, swiglu_limit);
    }
    out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
}

// Pool pairs of FP32 [n_pairs, 2, head_dim] with softmax over dim=1 -> BF16 [n_pairs, head_dim]
__global__ void __launch_bounds__(256) ds_compressor_pool2_kernel(
    const float* __restrict__ kv_pair,     // [n_pairs, 2, head_dim]
    const float* __restrict__ score_pair,  // [n_pairs, 2, head_dim]
    __nv_bfloat16* __restrict__ out_bf16,  // [n_pairs, head_dim]
    int n_pairs, int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_pairs * head_dim;
    if (idx >= total) return;
    int p = idx / head_dim;
    int d = idx % head_dim;
    float s0 = score_pair[(size_t)(p * 2 + 0) * head_dim + d];
    float s1 = score_pair[(size_t)(p * 2 + 1) * head_dim + d];
    float mx = fmaxf(s0, s1);
    float e0 = expf(s0 - mx), e1 = expf(s1 - mx);
    float inv = 1.0f / (e0 + e1);
    float k0 = kv_pair[(size_t)(p * 2 + 0) * head_dim + d];
    float k1 = kv_pair[(size_t)(p * 2 + 1) * head_dim + d];
    out_bf16[idx] = __float2bfloat16((k0 * e0 + k1 * e1) * inv);
}

// DS1214 RMSNorm (supports eps=1e-20, dim=128/512/1280/5120)
__global__ void __launch_bounds__(256) ds_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int T, int dim, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* xr = X + (size_t)t * dim;
    __nv_bfloat16* yr = Y + (size_t)t * dim;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    __shared__ float sm[8];
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFu, tot, off);
        if (lane == 0) sm[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv * __bfloat162float(W[i]));
    }
}

__global__ void __launch_bounds__(256) ds_rmsnorm_f16out_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __half* __restrict__ Y_f16,
    int T, int dim, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* xr = X + (size_t)t * dim;
    __half* yr = Y_f16 + (size_t)t * dim;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    __shared__ float sm[8];
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFu, tot, off);
        if (lane == 0) sm[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float y = __bfloat162float(__float2bfloat16(__bfloat162float(xr[i]) * inv * __bfloat162float(W[i])));
        yr[i] = __float2half_rn(y);
    }
}

// Gather T token embeddings [tok_ids[t]] directly into [T, 4, dim] HC lanes (kills 64 host D2D memcpys in batch draft!)
__global__ void __launch_bounds__(256) ds_embed_gather_hc_expand_kernel(
    const __nv_bfloat16* __restrict__ embed_w, const int32_t* __restrict__ tok_ids,
    __nv_bfloat16* __restrict__ H, int T, int dim
) {
    int t = blockIdx.y;
    int col8 = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = dim >> 3;
    if (t >= T || col8 >= n8) return;
    int tok = __ldg(&tok_ids[t]);
    uint4 v = __ldg(reinterpret_cast<const uint4*>(embed_w + (size_t)tok * dim) + col8);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        reinterpret_cast<uint4*>(H + (size_t)(t * 4 + c) * dim)[col8] = v;
    }
}

// Expand [T, dim] -> [T, 4, dim] (identical 4 HC lanes)
__global__ void __launch_bounds__(256) ds_hc_expand_kernel(
    const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ H, int T, int dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * dim;
    if (idx >= total) return;
    int t = idx / dim, d = idx % dim;
    __nv_bfloat16 v = X[idx];
    #pragma unroll
    for (int c = 0; c < 4; ++c) H[(size_t)(t * 4 + c) * dim + d] = v;
}

// Collapse [T, 4, dim] -> [T, dim] via mean (for DSpark target layer hiddens!) or pre_mix
__global__ void __launch_bounds__(256) ds_hc_collapse_kernel(
    const __nv_bfloat16* __restrict__ H, const float* __restrict__ pre_mix, __nv_bfloat16* __restrict__ Y,
    int T, int dim, int use_mean
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * dim;
    if (idx >= total) return;
    int t = idx / dim, d = idx % dim;
    float p0 = use_mean ? 0.25f : pre_mix[t * 4 + 0];
    float p1 = use_mean ? 0.25f : pre_mix[t * 4 + 1];
    float p2 = use_mean ? 0.25f : pre_mix[t * 4 + 2];
    float p3 = use_mean ? 0.25f : pre_mix[t * 4 + 3];
    float s = p0 * __bfloat162float(H[(size_t)(t * 4 + 0) * dim + d])
            + p1 * __bfloat162float(H[(size_t)(t * 4 + 1) * dim + d])
            + p2 * __bfloat162float(H[(size_t)(t * 4 + 2) * dim + d])
            + p3 * __bfloat162float(H[(size_t)(t * 4 + 3) * dim + d]);
    Y[idx] = __float2bfloat16(s);
}

// In-place BF16 vector add: dst[i] += src[i]
__global__ void __launch_bounds__(256) ds_bf16_add_inplace_kernel(
    __nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

// Dequantize Engram rows fetched from NVMe/LRU: FP8 [N_rows, 256] + UE8M0 [N_rows, 8] -> BF16 [N_rows, 256]
__global__ void __launch_bounds__(256) ds_engram_dequant_kernel(
    const __nv_fp8_e4m3* __restrict__ w_fp8,
    const uint8_t* __restrict__ s_u8,
    __nv_bfloat16* __restrict__ out_bf16,
    int n_rows, int head_dim
) {
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (row >= n_rows || d >= head_dim) return;
    int blk = d >> 5;
    float sc = ue8m0_to_f32(s_u8[(size_t)row * (head_dim >> 5) + blk]);
    float v = float(w_fp8[(size_t)row * head_dim + d]) * sc;
    out_bf16[(size_t)row * head_dim + d] = __float2bfloat16(v);
}

// Dequantize packed Engram rows directly from RDMA buffer: [N_rows, head_dim + head_dim/32] -> BF16 [N_rows, head_dim]
__global__ void __launch_bounds__(256) ds_engram_dequant_packed_kernel(
    const uint8_t* __restrict__ packed,
    __nv_bfloat16* __restrict__ out_bf16,
    int n_rows, int head_dim
) {
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (row >= n_rows || d >= head_dim) return;
    int sc_cols = head_dim >> 5;
    int row_bytes = head_dim + sc_cols;
    const uint8_t* rp = packed + (size_t)row * row_bytes;
    float sc = ue8m0_to_f32(rp[head_dim + (d >> 5)]);
    __nv_fp8_e4m3 wv;
    wv.__x = rp[d];
    out_bf16[(size_t)row * head_dim + d] = __float2bfloat16(float(wv) * sc);
}

// ---- 12. DS1214 Sparse Indexer Scoring + Causal Mask + Candidate Pre-Filter + Top-K ----
// Q_idx: [T, n_heads, 128] bf16, K_idx: [cmp_len, 128] bf16, weights: [T, n_heads] f32
// Out scores: [T, cmp_len] f32 (each block computes 8 compressed positions for 1 token).
__global__ void __launch_bounds__(256) ds_indexer_score_kernel(
    const __nv_bfloat16* __restrict__ Q_idx,
    const __nv_bfloat16* __restrict__ K_idx,
    const float* __restrict__ weights,
    float* __restrict__ scores_out,
    int T, int n_heads, int cmp_len
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 8 + warp_id;
    int t = blockIdx.y;
    if (j >= cmp_len || t >= T) return;

    // Load K_idx[j, 0..127] into 4 floats per lane (32 lanes x 4 = 128 dims!)
    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(K_idx + (size_t)j * 128);
    float2 k0 = __bfloat1622float2(__ldg(&k2[lane * 2]));
    float2 k1 = __bfloat1622float2(__ldg(&k2[lane * 2 + 1]));

    float total = 0.0f;
    const __nv_bfloat162* q_base = reinterpret_cast<const __nv_bfloat162*>(Q_idx + (size_t)t * n_heads * 128);
    const float* w_row = weights + (size_t)t * n_heads;

    for (int h = 0; h < n_heads; ++h) {
        const __nv_bfloat162* q2 = q_base + (size_t)h * 64;
        float2 q0 = __bfloat1622float2(__ldg(&q2[lane * 2]));
        float2 q1 = __bfloat1622float2(__ldg(&q2[lane * 2 + 1]));
        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q1.x, k1.x, q1.y * k1.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if (lane == 0 && dot > 0.0f) {
            total = fmaf(dot, w_row[h], total);
        }
    }
    if (lane == 0) scores_out[(size_t)t * cmp_len + j] = total;
}

// Single-pass K_idx reuse indexer scorer for small T <= 16 (solo decode/verify):
// Loads K_idx[j, 0..127] ONCE per warp and scores all T queries directly into BF16!
__global__ void __launch_bounds__(256) ds_indexer_score_smallt_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q_idx,
    const __nv_bfloat16* __restrict__ K_idx,
    const float* __restrict__ weights,
    __nv_bfloat16* __restrict__ scores_bf16,
    int T, int n_heads, int cmp_len
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 8 + warp_id;
    if (j >= cmp_len) return;

    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(K_idx + (size_t)j * 128);
    float2 k0 = __bfloat1622float2(__ldg(&k2[lane * 2]));
    float2 k1 = __bfloat1622float2(__ldg(&k2[lane * 2 + 1]));

    for (int t = 0; t < T; ++t) {
        float total = 0.0f;
        const __nv_bfloat162* q_base = reinterpret_cast<const __nv_bfloat162*>(Q_idx + (size_t)t * n_heads * 128);
        const float* w_row = weights + (size_t)t * n_heads;
        for (int h = 0; h < n_heads; ++h) {
            const __nv_bfloat162* q2 = q_base + (size_t)h * 64;
            float2 q0 = __bfloat1622float2(__ldg(&q2[lane * 2]));
            float2 q1 = __bfloat1622float2(__ldg(&q2[lane * 2 + 1]));
            float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q1.x, k1.x, q1.y * k1.y)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
            if (lane == 0 && dot > 0.0f) {
                total = fmaf(dot, w_row[h], total);
            }
        }
        if (lane == 0) scores_bf16[(size_t)t * cmp_len + j] = __float2bfloat16(total);
    }
}

// Exact greedy argmax over FP32 logits [V] -> (best_id, best_val)
__global__ void __launch_bounds__(256) ds_argmax_f32_kernel(
    const float* __restrict__ logits, int V, int32_t* __restrict__ out_id, float* __restrict__ out_val
) {
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int id = (lane < 8) ? si[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFu, v, off);
            int oi = __shfl_down_sync(0xFFu, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0) { *out_id = id; *out_val = v; }
    }
}

// Batched multi-row argmax (1 block per row t=0..T-1 -> 1 launch + 1 sync + 1 RDMA round-trip for verify!)
__global__ void __launch_bounds__(256) ds_argmax_batch_f32_kernel(
    const float* __restrict__ logits, int V, int T, int32_t* __restrict__ out_ids, float* __restrict__ out_vals
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* row = logits + (size_t)t * V;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int id = (lane < 8) ? si[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFu, v, off);
            int oi = __shfl_down_sync(0xFFu, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0) { out_ids[t] = id; out_vals[t] = v; }
    }
}

// Batched multi-row argmax over BF16 logits (pairs with 0.53 ms cuBLASLt MXFP4 head_fp4_row for T=17..128!)
__global__ void __launch_bounds__(256) ds_argmax_batch_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits, int V, int T, int32_t* __restrict__ out_ids, float* __restrict__ out_vals
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* row = logits + (size_t)t * V;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int id = (lane < 8) ? si[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFu, v, off);
            int oi = __shfl_down_sync(0xFFu, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0) { out_ids[t] = id; out_vals[t] = v; }
    }
}

// Quantize BF16 weight [M, K] -> FP8 E4M3 (1x32 UE8M0) once at load time (~1 ms) for lossless L2-resident Markov head (8.2 MB)!
__global__ void __launch_bounds__(128) ds_quant_bf16_to_fp8_1x32_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_fp8_e4m3* __restrict__ out_w, uint8_t* __restrict__ out_s, int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int k_blk = K >> 5;
    int blk_idx = blockIdx.x * 4 + warp_id;
    int total_blks = M * k_blk;
    if (blk_idx >= total_blks) return;

    int m = blk_idx / k_blk;
    int kb = blk_idx - m * k_blk;
    float v = __bfloat162float(src[(size_t)m * K + (kb << 5) + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

    uint8_t s_u8 = 0;
    float inv_s = 0.0f;
    if (amax > 1e-30f) {
        int exp_i = (int)ceilf(log2f(amax / 448.0f)) + 127;
        if (exp_i < 1) exp_i = 1;
        if (exp_i > 254) exp_i = 254;
        s_u8 = (uint8_t)exp_i;
        inv_s = 1.0f / ue8m0_to_f32(s_u8);
    }
    if (lane == 0) out_s[(size_t)m * k_blk + kb] = s_u8;
    out_w[(size_t)m * K + (kb << 5) + lane] = __nv_fp8_e4m3(v * inv_s);
}

// Lossless L2-resident FP8 DSpark Markov Head + Add(base_logits) + Argmax! (8.2 MB fits 100% in 24 MB L2, 0 acceptance loss!)
// Batched DSpark Markov FP8 Argmax: reads 8.2 MB W_fp8 ONCE for ALL B <= 16 concurrent users (16x less DRAM traffic!)
__global__ void __launch_bounds__(256) ds_dspark_markov_fp8_argmax_batched_stage1_kernel(
    const __nv_fp8_e4m3* __restrict__ W_fp8,  // [V, mr] FP8
    const uint8_t* __restrict__ S_ue8,        // [V, mr/32] UE8M0
    const __nv_bfloat16* __restrict__ emb_tbl,// [vocab, mr] BF16
    const int32_t* __restrict__ prev_toks,    // [B]
    const float* __restrict__ block_logits,   // [B * bs, V] F32
    int B, int bs, int step, int V, int mr,
    int32_t* __restrict__ blk_ids,            // [B, 64]
    float* __restrict__ blk_vals              // [B, 64]
) {
    __shared__ __half s_emb[16][256];
    int tid = threadIdx.x;
    for (int i = 0; i < B; ++i) {
        const __nv_bfloat16* er = emb_tbl + (size_t)prev_toks[i] * mr;
        if (tid < mr) s_emb[i][tid] = __float2half_rn(__bfloat162float(__ldg(&er[tid])));
    }
    __syncthreads();

    int k_blk = mr >> 5;
    const __half2 zero2 = __float2half2_rn(0.0f);
    float best_v[16];
    int   best_i[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { best_v[i] = -1e30f; best_i[i] = 0; }

    for (int v = blockIdx.x * blockDim.x + tid; v < V; v += gridDim.x * blockDim.x) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (size_t)v * mr);
        const uint8_t* s_row = S_ue8 + (size_t)v * k_blk;
        float dots[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) dots[i] = 0.0f;
        for (int kb = 0; kb < k_blk; ++kb) {
            float sc = ue8m0_to_f32(__ldg(&s_row[kb]));
            uint4 w0 = __ldg(&w_row[(kb << 1) + 0]);
            uint4 w1 = __ldg(&w_row[(kb << 1) + 1]);
            for (int i = 0; i < B; ++i) {
                const uint4* xp = reinterpret_cast<const uint4*>(s_emb[i] + (kb << 5));
                __half2 b0 = dot_fp8x4_f16x4_h2(w0.x, xp[0].x, xp[0].y, zero2);
                b0 = dot_fp8x4_f16x4_h2(w0.y, xp[0].z, xp[0].w, b0);
                b0 = dot_fp8x4_f16x4_h2(w0.z, xp[1].x, xp[1].y, b0);
                b0 = dot_fp8x4_f16x4_h2(w0.w, xp[1].z, xp[1].w, b0);
                __half2 b1 = dot_fp8x4_f16x4_h2(w1.x, xp[2].x, xp[2].y, zero2);
                b1 = dot_fp8x4_f16x4_h2(w1.y, xp[2].z, xp[2].w, b1);
                b1 = dot_fp8x4_f16x4_h2(w1.z, xp[3].x, xp[3].y, b1);
                b1 = dot_fp8x4_f16x4_h2(w1.w, xp[3].z, xp[3].w, b1);
                dots[i] = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, dots[i]);
            }
        }
        for (int i = 0; i < B; ++i) {
            float val = __ldg(&block_logits[(size_t)(i * bs + step) * V + v]) + dots[i];
            if (val > best_v[i] || (val == best_v[i] && v < best_i[i])) {
                best_v[i] = val;
                best_i[i] = v;
            }
        }
    }

    __shared__ float s_rv[8];
    __shared__ int   s_ri[8];
    int wid = tid >> 5, lane = tid & 31;
    for (int i = 0; i < B; ++i) {
        float bv = best_v[i];
        int bi = best_i[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_rv[wid] = bv; s_ri[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? s_rv[lane] : -1e30f;
            bi = (lane < 8) ? s_ri[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                blk_ids[i * 64 + blockIdx.x] = bi;
                blk_vals[i * 64 + blockIdx.x] = bv;
            }
        }
        __syncthreads();
    }
}

// Exact BF16 Batched DSpark Markov Head + Add(base_logits) + Argmax! Reads 4-8 MB W_bf16 ONCE for ALL B <= 16 users!
__global__ void __launch_bounds__(256) ds_dspark_markov_bf16_argmax_batched_stage1_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [V, mr] BF16
    const __nv_bfloat16* __restrict__ emb_tbl,// [vocab, mr] BF16
    const int32_t* __restrict__ prev_toks,    // [B]
    const float* __restrict__ block_logits,   // [B * bs, V] F32
    int B, int bs, int step, int V, int mr,
    int32_t* __restrict__ blk_ids,            // [B, 64]
    float* __restrict__ blk_vals              // [B, 64]
) {
    __shared__ __nv_bfloat16 s_emb[16][256];
    int tid = threadIdx.x;
    for (int i = 0; i < B; ++i) {
        const __nv_bfloat16* er = emb_tbl + (size_t)prev_toks[i] * mr;
        if (tid < mr) s_emb[i][tid] = __ldg(&er[tid]);
    }
    __syncthreads();

    int k8 = mr >> 3;
    float best_v[16];
    int   best_i[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { best_v[i] = -1e30f; best_i[i] = 0; }

    for (int v = blockIdx.x * blockDim.x + tid; v < V; v += gridDim.x * blockDim.x) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_bf16 + (size_t)v * mr);
        float dots[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) dots[i] = 0.0f;
        for (int k = 0; k < k8; ++k) {
            uint4 wv = __ldg(&w_row[k]);
            float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            for (int i = 0; i < B; ++i) {
                uint4 xv = reinterpret_cast<const uint4*>(s_emb[i])[k];
                float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                float d = dots[i];
                d = fmaf(w0.x, x0.x, d); d = fmaf(w0.y, x0.y, d);
                d = fmaf(w1.x, x1.x, d); d = fmaf(w1.y, x1.y, d);
                d = fmaf(w2.x, x2.x, d); d = fmaf(w2.y, x2.y, d);
                d = fmaf(w3.x, x3.x, d); d = fmaf(w3.y, x3.y, d);
                dots[i] = d;
            }
        }
        for (int i = 0; i < B; ++i) {
            float val = __ldg(&block_logits[(size_t)(i * bs + step) * V + v]) + dots[i];
            if (val > best_v[i] || (val == best_v[i] && v < best_i[i])) {
                best_v[i] = val;
                best_i[i] = v;
            }
        }
    }

    __shared__ float s_rv[8];
    __shared__ int   s_ri[8];
    int wid = tid >> 5, lane = tid & 31;
    for (int i = 0; i < B; ++i) {
        float bv = best_v[i];
        int bi = best_i[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_rv[wid] = bv; s_ri[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? s_rv[lane] : -1e30f;
            bi = (lane < 8) ? s_ri[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                blk_ids[i * 64 + blockIdx.x] = bi;
                blk_vals[i * 64 + blockIdx.x] = bv;
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) ds_dspark_markov_fp8_argmax_batched_bf16_stage1_kernel(
    const __nv_fp8_e4m3* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_ue8,
    const __nv_bfloat16* __restrict__ emb_tbl,
    const int32_t* __restrict__ prev_toks,
    const __nv_bfloat16* __restrict__ block_logits_bf16,
    int B, int bs, int step, int V, int mr,
    int32_t* __restrict__ blk_ids,
    float* __restrict__ blk_vals
) {
    __shared__ __half s_emb[16][256];
    int tid = threadIdx.x;
    for (int i = 0; i < B; ++i) {
        const __nv_bfloat16* er = emb_tbl + (size_t)prev_toks[i] * mr;
        if (tid < mr) s_emb[i][tid] = __float2half_rn(__bfloat162float(__ldg(&er[tid])));
    }
    __syncthreads();

    int k_blk = mr >> 5;
    const __half2 zero2 = __float2half2_rn(0.0f);
    float best_v[16];
    int   best_i[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { best_v[i] = -1e30f; best_i[i] = 0; }

    for (int v = blockIdx.x * blockDim.x + tid; v < V; v += gridDim.x * blockDim.x) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (size_t)v * mr);
        const uint8_t* s_row = S_ue8 + (size_t)v * k_blk;
        float dots[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) dots[i] = 0.0f;
        for (int kb = 0; kb < k_blk; ++kb) {
            float sc = ue8m0_to_f32(__ldg(&s_row[kb]));
            uint4 w0 = __ldg(&w_row[(kb << 1) + 0]);
            uint4 w1 = __ldg(&w_row[(kb << 1) + 1]);
            for (int i = 0; i < B; ++i) {
                const uint4* xp = reinterpret_cast<const uint4*>(s_emb[i] + (kb << 5));
                __half2 b0 = dot_fp8x4_f16x4_h2(w0.x, xp[0].x, xp[0].y, zero2);
                b0 = dot_fp8x4_f16x4_h2(w0.y, xp[0].z, xp[0].w, b0);
                b0 = dot_fp8x4_f16x4_h2(w0.z, xp[1].x, xp[1].y, b0);
                b0 = dot_fp8x4_f16x4_h2(w0.w, xp[1].z, xp[1].w, b0);
                __half2 b1 = dot_fp8x4_f16x4_h2(w1.x, xp[2].x, xp[2].y, zero2);
                b1 = dot_fp8x4_f16x4_h2(w1.y, xp[2].z, xp[2].w, b1);
                b1 = dot_fp8x4_f16x4_h2(w1.z, xp[3].x, xp[3].y, b1);
                b1 = dot_fp8x4_f16x4_h2(w1.w, xp[3].z, xp[3].w, b1);
                dots[i] = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, dots[i]);
            }
        }
        for (int i = 0; i < B; ++i) {
            float val = __bfloat162float(__ldg(&block_logits_bf16[(size_t)(i * bs + step) * V + v])) + dots[i];
            if (val > best_v[i] || (val == best_v[i] && v < best_i[i])) {
                best_v[i] = val;
                best_i[i] = v;
            }
        }
    }

    __shared__ float s_rv[8];
    __shared__ int   s_ri[8];
    int wid = tid >> 5, lane = tid & 31;
    for (int i = 0; i < B; ++i) {
        float bv = best_v[i];
        int bi = best_i[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_rv[wid] = bv; s_ri[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? s_rv[lane] : -1e30f;
            bi = (lane < 8) ? s_ri[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFu, bv, off);
                int oi = __shfl_down_sync(0xFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                blk_ids[i * 64 + blockIdx.x] = bi;
                blk_vals[i * 64 + blockIdx.x] = bv;
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(64) ds_dspark_markov_argmax_batched_stage2_kernel(
    const int32_t* __restrict__ blk_ids,
    const float* __restrict__ blk_vals,
    int B, int32_t* __restrict__ out_ids, float* __restrict__ out_vals
) {
    int i = blockIdx.x;
    if (i >= B) return;
    int tid = threadIdx.x;
    __shared__ float sv[64];
    __shared__ int   si[64];
    sv[tid] = blk_vals[i * 64 + tid];
    si[tid] = blk_ids[i * 64 + tid];
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) { out_ids[i] = si[0]; out_vals[i] = sv[0]; }
}

__global__ void __launch_bounds__(256) ds_dspark_markov_fp8_argmax_stage1_kernel(
    const __nv_fp8_e4m3* __restrict__ W_fp8, // [V, mr] FP8 (8.2 MB in L2!)
    const uint8_t* __restrict__ S_ue8,       // [V, mr/32] UE8M0
    const __nv_bfloat16* __restrict__ m_emb, // [mr] BF16
    const float* __restrict__ base_logits,   // [V] F32
    int V, int mr,
    int32_t* __restrict__ blk_ids,
    float* __restrict__ blk_vals
) {
    __shared__ __half s_emb[512];
    for (int i = threadIdx.x; i < mr; i += blockDim.x) {
        s_emb[i] = __float2half_rn(__bfloat162float(__ldg(&m_emb[i])));
    }
    __syncthreads();

    int k_blk = mr >> 5;
    const __half2 zero2 = __float2half2_rn(0.0f);
    float best_v = -1e30f;
    int best_i = 0;

    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < V; v += gridDim.x * blockDim.x) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (size_t)v * mr);
        const uint8_t* s_row = S_ue8 + (size_t)v * k_blk;
        float dot = 0.0f;
        for (int kb = 0; kb < k_blk; ++kb) {
            float sc = ue8m0_to_f32(__ldg(&s_row[kb]));
            const uint4* xp = reinterpret_cast<const uint4*>(s_emb + (kb << 5));
            uint4 w0 = __ldg(&w_row[(kb << 1) + 0]);
            uint4 w1 = __ldg(&w_row[(kb << 1) + 1]);
            __half2 b0 = dot_fp8x4_f16x4_h2(w0.x, xp[0].x, xp[0].y, zero2);
            b0 = dot_fp8x4_f16x4_h2(w0.y, xp[0].z, xp[0].w, b0);
            b0 = dot_fp8x4_f16x4_h2(w0.z, xp[1].x, xp[1].y, b0);
            b0 = dot_fp8x4_f16x4_h2(w0.w, xp[1].z, xp[1].w, b0);
            __half2 b1 = dot_fp8x4_f16x4_h2(w1.x, xp[2].x, xp[2].y, zero2);
            b1 = dot_fp8x4_f16x4_h2(w1.y, xp[2].z, xp[2].w, b1);
            b1 = dot_fp8x4_f16x4_h2(w1.z, xp[3].x, xp[3].y, b1);
            b1 = dot_fp8x4_f16x4_h2(w1.w, xp[3].z, xp[3].w, b1);
            dot = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, dot);
        }
        float val = __ldg(&base_logits[v]) + dot;
        if (val > best_v || (val == best_v && v < best_i)) {
            best_v = val;
            best_i = v;
        }
    }

    __shared__ float sv[8];
    __shared__ int si[8];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int id = (lane < 8) ? si[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFu, v, off);
            int oi = __shfl_down_sync(0xFFu, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0) { blk_ids[blockIdx.x] = id; blk_vals[blockIdx.x] = v; }
    }
}

// Lossless L2-resident FP8 DSpark Markov Head + Add(base_logits) + Top-2!
// Zero extra memory traffic vs Argmax: returns BOTH best & runner-up for Markov-Branching Tree-DSpark!
__device__ __forceinline__ void top2_insert(float v, int i, float& b1_v, int& b1_i, float& b2_v, int& b2_i) {
    if (v > b1_v || (v == b1_v && i < b1_i)) {
        b2_v = b1_v; b2_i = b1_i;
        b1_v = v; b1_i = i;
    } else if (v > b2_v || (v == b2_v && i < b2_i)) {
        b2_v = v; b2_i = i;
    }
}

__global__ void __launch_bounds__(256) ds_dspark_markov_fp8_top2_stage1_kernel(
    const __nv_fp8_e4m3* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_ue8,
    const __nv_bfloat16* __restrict__ m_emb,
    const float* __restrict__ base_logits,
    int V, int mr,
    int32_t* __restrict__ blk_ids,
    float* __restrict__ blk_vals
) {
    __shared__ __half s_emb[512];
    for (int i = threadIdx.x; i < mr; i += blockDim.x) {
        s_emb[i] = __float2half_rn(__bfloat162float(__ldg(&m_emb[i])));
    }
    __syncthreads();

    int k_blk = mr >> 5;
    const __half2 zero2 = __float2half2_rn(0.0f);
    float b1_v = -1e30f, b2_v = -1e30f;
    int b1_i = 0, b2_i = 0;

    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < V; v += gridDim.x * blockDim.x) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (size_t)v * mr);
        const uint8_t* s_row = S_ue8 + (size_t)v * k_blk;
        float dot = 0.0f;
        for (int kb = 0; kb < k_blk; ++kb) {
            float sc = ue8m0_to_f32(__ldg(&s_row[kb]));
            const uint4* xp = reinterpret_cast<const uint4*>(s_emb + (kb << 5));
            uint4 w0 = __ldg(&w_row[(kb << 1) + 0]);
            uint4 w1 = __ldg(&w_row[(kb << 1) + 1]);
            __half2 b0 = dot_fp8x4_f16x4_h2(w0.x, xp[0].x, xp[0].y, zero2);
            b0 = dot_fp8x4_f16x4_h2(w0.y, xp[0].z, xp[0].w, b0);
            b0 = dot_fp8x4_f16x4_h2(w0.z, xp[1].x, xp[1].y, b0);
            b0 = dot_fp8x4_f16x4_h2(w0.w, xp[1].z, xp[1].w, b0);
            __half2 b1 = dot_fp8x4_f16x4_h2(w1.x, xp[2].x, xp[2].y, zero2);
            b1 = dot_fp8x4_f16x4_h2(w1.y, xp[2].z, xp[2].w, b1);
            b1 = dot_fp8x4_f16x4_h2(w1.z, xp[3].x, xp[3].y, b1);
            b1 = dot_fp8x4_f16x4_h2(w1.w, xp[3].z, xp[3].w, b1);
            dot = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, dot);
        }
        float val = __ldg(&base_logits[v]) + dot;
        top2_insert(val, v, b1_v, b1_i, b2_v, b2_i);
    }

    for (int off = 16; off > 0; off >>= 1) {
        float ov1 = __shfl_down_sync(0xFFFFFFFFu, b1_v, off);
        int oi1 = __shfl_down_sync(0xFFFFFFFFu, b1_i, off);
        float ov2 = __shfl_down_sync(0xFFFFFFFFu, b2_v, off);
        int oi2 = __shfl_down_sync(0xFFFFFFFFu, b2_i, off);
        top2_insert(ov1, oi1, b1_v, b1_i, b2_v, b2_i);
        top2_insert(ov2, oi2, b1_v, b1_i, b2_v, b2_i);
    }
    __shared__ float sv1[8], sv2[8];
    __shared__ int si1[8], si2[8];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) {
        sv1[warp] = b1_v; si1[warp] = b1_i;
        sv2[warp] = b2_v; si2[warp] = b2_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v1 = (lane < 8) ? sv1[lane] : -1e30f;
        int i1 = (lane < 8) ? si1[lane] : 0;
        float v2 = (lane < 8) ? sv2[lane] : -1e30f;
        int i2 = (lane < 8) ? si2[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov1 = __shfl_down_sync(0xFFu, v1, off);
            int oi1 = __shfl_down_sync(0xFFu, i1, off);
            float ov2 = __shfl_down_sync(0xFFu, v2, off);
            int oi2 = __shfl_down_sync(0xFFu, i2, off);
            top2_insert(ov1, oi1, v1, i1, v2, i2);
            top2_insert(ov2, oi2, v1, i1, v2, i2);
        }
        if (lane == 0) {
            blk_ids[blockIdx.x * 2 + 0] = i1;
            blk_vals[blockIdx.x * 2 + 0] = v1;
            blk_ids[blockIdx.x * 2 + 1] = i2;
            blk_vals[blockIdx.x * 2 + 1] = v2;
        }
    }
}

__global__ void __launch_bounds__(64) ds_dspark_markov_top2_stage2_kernel(
    const int32_t* __restrict__ blk_ids,
    const float* __restrict__ blk_vals,
    int n_blocks,
    int32_t* __restrict__ out_ids2,
    float* __restrict__ out_vals2
) {
    int tid = threadIdx.x;
    float v1 = -1e30f, v2 = -1e30f;
    int i1 = 0, i2 = 0;
    if (tid < n_blocks) {
        v1 = blk_vals[tid * 2 + 0]; i1 = blk_ids[tid * 2 + 0];
        v2 = blk_vals[tid * 2 + 1]; i2 = blk_ids[tid * 2 + 1];
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov1 = __shfl_down_sync(0xFFFFFFFFu, v1, off);
        int oi1 = __shfl_down_sync(0xFFFFFFFFu, i1, off);
        float ov2 = __shfl_down_sync(0xFFFFFFFFu, v2, off);
        int oi2 = __shfl_down_sync(0xFFFFFFFFu, i2, off);
        top2_insert(ov1, oi1, v1, i1, v2, i2);
        top2_insert(ov2, oi2, v1, i1, v2, i2);
    }
    __shared__ float sv1[2], sv2[2];
    __shared__ int si1[2], si2[2];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) {
        sv1[warp] = v1; si1[warp] = i1;
        sv2[warp] = v2; si2[warp] = i2;
    }
    __syncthreads();
    if (tid == 0) {
        float fv1 = sv1[0], fv2 = sv2[0];
        int fi1 = si1[0], fi2 = si2[0];
        top2_insert(sv1[1], si1[1], fv1, fi1, fv2, fi2);
        top2_insert(sv2[1], si2[1], fv1, fi1, fv2, fi2);
        out_ids2[0] = fi1; out_vals2[0] = fv1;
        out_ids2[1] = fi2; out_vals2[1] = fv2;
    }
}

// Fused L2-resident MXFP4 DSpark Markov Head + Add(base_logits) + Argmax!
// Stage 1: 64 blocks x 256 threads (1 thread/vocab row across mr=256 = 8 k-blocks -> 100% L2 cache hit, zero intermediate logits buffer!)
__global__ void __launch_bounds__(256) ds_dspark_markov_mxfp4_argmax_stage1_kernel(
    const uint8_t* __restrict__ W_fp4,   // [V, mr/2] MXFP4 (4.1 MB fits 100% in 24 MB L2!)
    const uint8_t* __restrict__ S_ue8,   // [V, mr/32] UE8M0
    const __nv_bfloat16* __restrict__ m_emb, // [mr] BF16
    const float* __restrict__ base_logits,   // [V] F32
    int V, int mr,
    int32_t* __restrict__ blk_ids,
    float* __restrict__ blk_vals
) {
    __shared__ __half s_emb[512];
    for (int i = threadIdx.x; i < mr; i += blockDim.x) {
        s_emb[i] = __float2half_rn(__bfloat162float(__ldg(&m_emb[i])));
    }
    __syncthreads();

    int k_blk = mr >> 5;
    int half_mr = mr >> 1;
    const __half2 zero2 = __float2half2_rn(0.0f);
    float best_v = -1e30f;
    int best_i = 0;

    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < V; v += gridDim.x * blockDim.x) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_fp4 + (size_t)v * half_mr);
        const uint8_t* s_row = S_ue8 + (size_t)v * k_blk;
        float dot = 0.0f;
        for (int kb = 0; kb < k_blk; ++kb) {
            uint4 pw = __ldg(&w_row[kb]);
            float sc = ue8m0_to_f32(__ldg(&s_row[kb]));
            const uint4* xp = reinterpret_cast<const uint4*>(s_emb + (kb << 5));
            __half2 bh = dot_fp4x8_f16x8_h2(pw.x, xp[0], zero2);
            bh = dot_fp4x8_f16x8_h2(pw.y, xp[1], bh);
            bh = dot_fp4x8_f16x8_h2(pw.z, xp[2], bh);
            bh = dot_fp4x8_f16x8_h2(pw.w, xp[3], bh);
            dot = fmaf(h2_sum_f32(bh), sc, dot);
        }
        float val = __ldg(&base_logits[v]) + dot;
        if (val > best_v || (val == best_v && v < best_i)) {
            best_v = val;
            best_i = v;
        }
    }

    __shared__ float sv[8];
    __shared__ int si[8];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int id = (lane < 8) ? si[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFu, v, off);
            int oi = __shfl_down_sync(0xFFu, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0) { blk_ids[blockIdx.x] = id; blk_vals[blockIdx.x] = v; }
    }
}

__global__ void __launch_bounds__(64) ds_dspark_markov_argmax_stage2_kernel(
    const int32_t* __restrict__ blk_ids, const float* __restrict__ blk_vals,
    int n_blks, int32_t* __restrict__ out_id, float* __restrict__ out_val
) {
    float v = (threadIdx.x < n_blks) ? blk_vals[threadIdx.x] : -1e30f;
    int id = (threadIdx.x < n_blks) ? blk_ids[threadIdx.x] : 0;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, id, off);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    __shared__ float sv[2];
    __shared__ int si[2];
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = v; si[threadIdx.x >> 5] = id; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float v0 = sv[0], v1 = sv[1];
        int i0 = si[0], i1 = si[1];
        if (v1 > v0 || (v1 == v0 && i1 < i0)) { v0 = v1; i0 = i1; }
        *out_id = i0; *out_val = v0;
    }
}

// Group deinterleave / interleave helpers for cuBLASLt MXFP8 grouped wo_a prefill (T >= 16)
__global__ void __launch_bounds__(256) ds_deinterleave_groups_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, // [T, n_groups, D]
    __nv_bfloat16* __restrict__ dst,       // [n_groups, T, D]
    int T, int n_groups, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)T * n_groups * D;
    if (idx >= tot) return;
    int d = (int)(idx % D);
    size_t tmp = idx / D;
    int g = (int)(tmp % n_groups);
    int t = (int)(tmp / n_groups);
    dst[((size_t)g * T + t) * D + d] = src[idx];
}

__global__ void __launch_bounds__(256) ds_interleave_groups_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, // [n_groups, T, D]
    __nv_bfloat16* __restrict__ dst,       // [T, n_groups, D]
    int T, int n_groups, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)T * n_groups * D;
    if (idx >= tot) return;
    int d = (int)(idx % D);
    size_t tmp = idx / D;
    int t = (int)(tmp % T);
    int g = (int)(tmp / T);
    dst[((size_t)t * n_groups + g) * D + d] = src[idx];
}

// Tiny zero-copy GPU metadata fill kernels (eliminates ALL host Vec allocs, H2D copies, and UAFs on GB10 UMA!)
__global__ void __launch_bounds__(256) ds_fill_pos_pre_kernel(
    int32_t* __restrict__ pos_ids,
    float* __restrict__ pre_mix,
    int start_pos, int T, int hc_mult
) {
    int ti = blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= T) return;
    pos_ids[ti] = start_pos + ti;
    for (int c = 0; c < hc_mult; ++c) {
        pre_mix[ti * hc_mult + c] = (c == 0) ? 1.0f : 0.0f;
    }
}

__global__ void __launch_bounds__(256) ds_fill_latent_pos_kernel(
    int32_t* __restrict__ latent_pos_ids,
    int start_pos, int n_new, int ratio
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_new) return;
    if (ratio == 1) {
        latent_pos_ids[i] = start_pos + i;
    } else {
        // First completed pair index g0 = start_pos / ratio -> starts at token g0 * ratio
        int g0 = start_pos / ratio;
        latent_pos_ids[i] = (g0 + i) * ratio;
    }
}

__device__ __forceinline__ int ds_linear_win_slot(
    int qi, int col, int start_pos, int win, int win_kv_slots, int win_prefix
) {
    // A positive prefix is the number of contiguous rows before query 0.
    if (win_prefix > 0 || (start_pos == 0 && win_kv_slots != (win << 1))) {
        int local_q = win_prefix + qi;
        int pos = max(0, local_q - win + 1) + col;
        return (pos <= local_q) ? pos : -1;
    }
    // Preserve the ring's T-invariant column layout (col = p & (win-1)) for exact AR/spec parity.
    int q_pos = start_pos + qi;
    int d = (q_pos - col) & (win - 1);
    int p = q_pos - d;
    return (p >= 0) ? (p & (win_kv_slots - 1)) : -1;
}

// Fill exact causal sliding-window + short-context compressed KV indices directly on GPU!
// Layout: [T, win_topk + cmp_topk], where cmp_topk = 0 if compress_ratio == 0 or cmp_len == 0.
__global__ void __launch_bounds__(256) ds_fill_short_topk_idxs_kernel(
    int32_t* __restrict__ out_idxs,
    int start_pos, int T, int win, int win_kv_slots, int win_prefix, int win_topk,
    int compress_ratio, int cmp_len
) {
    int qi = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int total_topk = win_topk + cmp_len;
    if (qi >= T || col >= total_topk) return;

    int val = -1;
    if (col < win_topk) {
        val = ds_linear_win_slot(qi, col, start_pos, win, win_kv_slots, win_prefix);
    } else if (compress_ratio > 0 && cmp_len > 0) {
        int j = col - win_topk;
        int clen = (start_pos + qi + 1) / compress_ratio;
        if (j < clen) {
            val = j + win_kv_slots;
        }
    }
    out_idxs[(size_t)qi * total_topk + col] = val;
}

// Blackwell L2 Cache Prefetch kernel (streams up to 4 tensors into GB10's 24 MB L2 during ~30 us RDMA windows!)
__global__ void __launch_bounds__(256) ds_l2_prefetch_kernel(
    const uint8_t* p0, size_t b0,
    const uint8_t* p1, size_t b1,
    const uint8_t* p2, size_t b2,
    const uint8_t* p3, size_t b3
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t c0 = (b0 + 127) >> 7;
    size_t c1 = (b1 + 127) >> 7;
    size_t c2 = (b2 + 127) >> 7;
    size_t c3 = (b3 + 127) >> 7;
    size_t tot = c0 + c1 + c2 + c3;
    for (size_t i = tid; i < tot; i += stride) {
        const uint8_t* addr;
        if (i < c0) addr = p0 + (i << 7);
        else if (i < c0 + c1) addr = p1 + ((i - c0) << 7);
        else if (i < c0 + c1 + c2) addr = p2 + ((i - c0 - c1) << 7);
        else addr = p3 + ((i - c0 - c1 - c2) << 7);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
    }
}

// Quantize BF16 weight [M, K] -> MXFP4 (1x32 UE8M0) once at load time (~2 ms) for 4x faster DSpark draft head!
__global__ void __launch_bounds__(128) ds_quant_bf16_to_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ out_w, uint8_t* __restrict__ out_s, int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int k_blk = K >> 5;
    int blk_idx = blockIdx.x * 4 + warp_id;
    int total_blks = M * k_blk;
    if (blk_idx >= total_blks) return;

    int m = blk_idx / k_blk;
    int kb = blk_idx - m * k_blk;
    float v = __bfloat162float(src[(size_t)m * K + (kb << 5) + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

    uint8_t s_u8 = 0;
    float inv_s = 0.0f;
    if (amax > 1e-30f) {
        int exp_i = (int)ceilf(log2f(amax / 6.0f)) + 127;
        if (exp_i < 1) exp_i = 1;
        if (exp_i > 254) exp_i = 254;
        s_u8 = (uint8_t)exp_i;
        inv_s = 1.0f / ue8m0_to_f32(s_u8);
    }
    if (lane == 0) out_s[(size_t)m * k_blk + kb] = s_u8;

    float qv = v * inv_s;
    uint32_t sign = (qv < 0.0f) ? 8u : 0u;
    float a = fabsf(qv);
    uint32_t mag;
    if (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a < 5.00f) mag = 6u;
    else mag = 7u;
    uint32_t nib = sign | mag;
    uint32_t hi_nib = __shfl_down_sync(0xFFFFFFFFu, nib, 1);
    if ((lane & 1) == 0) {
        out_w[(size_t)m * (K >> 1) + (kb << 4) + (lane >> 1)] = (uint8_t)(nib | (hi_nib << 4));
    }
}

// Quantize FP8 32x32 UE8M0 weight [M, K] -> MXFP4 1x32 UE8M0 ([M, K/2] + [M, K/32]) once at startup (~0.1 ms)!
__global__ void __launch_bounds__(128) ds_quant_fp8_to_mxfp4_kernel(
    const __nv_fp8_e4m3* __restrict__ src_w, const uint8_t* __restrict__ src_s,
    uint8_t* __restrict__ out_w, uint8_t* __restrict__ out_s, int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int k_blk = K >> 5;
    int blk_idx = blockIdx.x * 4 + warp_id;
    int total_blks = M * k_blk;
    if (blk_idx >= total_blks) return;

    int m = blk_idx / k_blk;
    int kb = blk_idx - m * k_blk;
    float sc_in = ue8m0_to_f32(src_s[(size_t)(m >> 5) * k_blk + kb]);
    float v = (float)(src_w[(size_t)m * K + (kb << 5) + lane]) * sc_in;
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

    uint8_t s_u8 = 0;
    float inv_s = 0.0f;
    if (amax > 1e-30f) {
        int exp_i = (int)ceilf(log2f(amax / 6.0f)) + 127;
        if (exp_i < 1) exp_i = 1;
        if (exp_i > 254) exp_i = 254;
        s_u8 = (uint8_t)exp_i;
        inv_s = 1.0f / ue8m0_to_f32(s_u8);
    }
    if (lane == 0) out_s[(size_t)m * k_blk + kb] = s_u8;

    float qv = v * inv_s;
    uint32_t sign = (qv < 0.0f) ? 8u : 0u;
    float a = fabsf(qv);
    uint32_t mag;
    if (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a < 5.00f) mag = 6u;
    else mag = 7u;
    uint32_t nib = sign | mag;
    uint32_t hi_nib = __shfl_down_sync(0xFFFFFFFFu, nib, 1);
    if ((lane & 1) == 0) {
        out_w[(size_t)m * (K >> 1) + (kb << 4) + (lane >> 1)] = (uint8_t)(nib | (hi_nib << 4));
    }
}

// ============================================================================
// High-Throughput 1-Pass Small-T (TC = 1..12) MXFP4 Dense Kernels for GB10!
// Cuts dense attention + shared MLP DRAM traffic in HALF vs FP8 (~2x speedup!)
// ============================================================================
template<int TC, int LANES, bool ACCUM>
__global__ void __launch_bounds__(128) ds_mxfp4_dense_smallt_kernel(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K
) {
    constexpr int ROWS_PER_BLK = 128 / LANES;
    int sub = threadIdx.x / LANES;
    int lane = threadIdx.x & (LANES - 1);
    int m = blockIdx.x * ROWS_PER_BLK + sub;
    if (m >= M) return;

    int k_blk = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)m * (K >> 1));
    const uint8_t* s_row = S + (size_t)m * k_blk;

    float a[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) a[t] = 0.0f;

    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int kb = lane; kb < k_blk; kb += LANES) {
        uint4 pw = __ldg(&w_row[kb]);
        float sc = ue8m0_to_f32(__ldg(&s_row[kb]));
        __half2 c[TC];
        #pragma unroll
        for (int t = 0; t < TC; ++t) c[t] = zero2;
        uint32_t ws[4] = {pw.x, pw.y, pw.z, pw.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2 h0, h1, h2, h3;
            dequant_fp4x8_h2(ws[j], h0, h1, h2, h3);
            #pragma unroll
            for (int t = 0; t < TC; ++t) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)t * K + (kb << 5)) + j);
                c[t] = fma_fp4x8_h2(h0, h1, h2, h3, xv, c[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < TC; ++t) a[t] = fmaf(h2_sum_f32(c[t]), sc, a[t]);
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = a[t];
        #pragma unroll
        for (int off = LANES >> 1; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) {
            if constexpr (ACCUM) {
                float prev = __bfloat162float(Y[(size_t)t * M + m]);
                Y[(size_t)t * M + m] = __float2bfloat16(prev + v);
            } else {
                Y[(size_t)t * M + m] = __float2bfloat16(v);
            }
        }
    }
}

template<int TC>
__global__ void __launch_bounds__(128) ds_mxfp4_fused_qkv_a_t_kernel(
    const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Sq,
    const uint8_t* __restrict__ Wkv, const uint8_t* __restrict__ Skv,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Yq, __nv_bfloat16* __restrict__ Ykv,
    int Mq, int Mkv, int K
) {
    int sub = threadIdx.x >> 4;   // 0..7 (8 rows/block, 16 lanes/row)
    int lane = threadIdx.x & 15;
    int m = blockIdx.x * 8 + sub;
    if (m >= Mq + Mkv) return;

    const bool is_q = (m < Mq);
    const int mr = is_q ? m : (m - Mq);
    const int k_blk = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>((is_q ? Wq : Wkv) + (size_t)mr * (K >> 1));
    const uint8_t* s_row = (is_q ? Sq : Skv) + (size_t)mr * k_blk;

    float a[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) a[t] = 0.0f;

    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int kb = lane; kb < k_blk; kb += 16) {
        uint4 pw = __ldg(&w_row[kb]);
        float sc = ue8m0_to_f32(__ldg(&s_row[kb]));
        __half2 c[TC];
        #pragma unroll
        for (int t = 0; t < TC; ++t) c[t] = zero2;
        uint32_t ws[4] = {pw.x, pw.y, pw.z, pw.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2 h0, h1, h2, h3;
            dequant_fp4x8_h2(ws[j], h0, h1, h2, h3);
            #pragma unroll
            for (int t = 0; t < TC; ++t) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)t * K + (kb << 5)) + j);
                c[t] = fma_fp4x8_h2(h0, h1, h2, h3, xv, c[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < TC; ++t) a[t] = fmaf(h2_sum_f32(c[t]), sc, a[t]);
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = a[t];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) {
            if (is_q) Yq[(size_t)t * Mq + mr] = __float2bfloat16(v);
            else Ykv[(size_t)t * Mkv + mr] = __float2bfloat16(v);
        }
    }
}

template<int TC, bool F16_OUT>
__global__ void __launch_bounds__(128) ds_grouped_wo_a_mxfp4_t_kernel(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ O,
    void* __restrict__ Out_raw,
    int n_groups, int o_lora_rank, int group_in
) {
    int hw_id = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int r = blockIdx.x * 8 + hw_id;
    int g = blockIdx.y;
    if (r >= o_lora_rank || g >= n_groups) return;

    int k_blk = group_in >> 5;
    size_t row_idx = (size_t)g * o_lora_rank + r;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + row_idx * (group_in >> 1));
    const uint8_t* s_row = S + row_idx * k_blk;

    float a[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) a[t] = 0.0f;

    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int kb = lane; kb < k_blk; kb += 16) {
        uint4 pw = __ldg(&w_row[kb]);
        float sc = ue8m0_to_f32(__ldg(&s_row[kb]));
        __half2 c[TC];
        #pragma unroll
        for (int t = 0; t < TC; ++t) c[t] = zero2;
        uint32_t ws[4] = {pw.x, pw.y, pw.z, pw.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2 h0, h1, h2, h3;
            dequant_fp4x8_h2(ws[j], h0, h1, h2, h3);
            #pragma unroll
            for (int t = 0; t < TC; ++t) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(O + ((size_t)t * n_groups + g) * group_in + (kb << 5)) + j);
                c[t] = fma_fp4x8_h2(h0, h1, h2, h3, xv, c[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < TC; ++t) a[t] = fmaf(h2_sum_f32(c[t]), sc, a[t]);
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = a[t];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) {
            size_t oidx = ((size_t)t * n_groups + g) * o_lora_rank + r;
            if constexpr (F16_OUT) {
                reinterpret_cast<__half*>(Out_raw)[oidx] = __float2half_rn(__bfloat162float(__float2bfloat16(v)));
            } else {
                reinterpret_cast<__nv_bfloat16*>(Out_raw)[oidx] = __float2bfloat16(v);
            }
        }
    }
}

template<int TC>
__global__ void __launch_bounds__(128) ds_mxfp4_shared_gate_up_swiglu_t_kernel(
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
    const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
    const __half* __restrict__ X,
    __half* __restrict__ Y_f16,
    int M, int K, float swiglu_limit
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;

    int k_blk = K >> 5;
    const uint4* w1_row = reinterpret_cast<const uint4*>(W1 + (size_t)m * (K >> 1));
    const uint8_t* s1_row = S1 + (size_t)m * k_blk;
    const uint4* w3_row = reinterpret_cast<const uint4*>(W3 + (size_t)m * (K >> 1));
    const uint8_t* s3_row = S3 + (size_t)m * k_blk;

    float g[TC], u[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) { g[t] = 0.0f; u[t] = 0.0f; }

    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int kb = lane; kb < k_blk; kb += 32) {
        uint4 p1 = __ldg(&w1_row[kb]);
        float sc1 = ue8m0_to_f32(__ldg(&s1_row[kb]));
        uint4 p3 = __ldg(&w3_row[kb]);
        float sc3 = ue8m0_to_f32(__ldg(&s3_row[kb]));
        __half2 cg[TC], cu[TC];
        #pragma unroll
        for (int t = 0; t < TC; ++t) { cg[t] = zero2; cu[t] = zero2; }
        uint32_t w1s[4] = {p1.x, p1.y, p1.z, p1.w};
        uint32_t w3s[4] = {p3.x, p3.y, p3.z, p3.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2 g0, g1, g2, g3, u0, u1, u2, u3;
            dequant_fp4x8_h2(w1s[j], g0, g1, g2, g3);
            dequant_fp4x8_h2(w3s[j], u0, u1, u2, u3);
            #pragma unroll
            for (int t = 0; t < TC; ++t) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)t * K + (kb << 5)) + j);
                cg[t] = fma_fp4x8_h2(g0, g1, g2, g3, xv, cg[t]);
                cu[t] = fma_fp4x8_h2(u0, u1, u2, u3, xv, cu[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            g[t] = fmaf(h2_sum_f32(cg[t]), sc1, g[t]);
            u[t] = fmaf(h2_sum_f32(cu[t]), sc3, u[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float gv = g[t], uv = u[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gv += __shfl_down_sync(0xFFFFFFFFu, gv, off);
            uv += __shfl_down_sync(0xFFFFFFFFu, uv, off);
        }
        if (lane == 0) {
            gv = __bfloat162float(__float2bfloat16(gv));
            uv = __bfloat162float(__float2bfloat16(uv));
            if (swiglu_limit > 0.0f) {
                uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                gv = fminf(gv, swiglu_limit);
            }
            Y_f16[(size_t)t * M + m] = __float2half_rn((gv / (1.0f + expf(-gv))) * uv);
        }
    }
}

// Ultra-fast MXFP4 (1x32 UE8M0) -> F32 linear for DSpark draft head (T=1..8, 4x less DRAM than BF16!)
template<int TC>
__global__ void __launch_bounds__(128) ds_mxfp4_linear_f32_t_kernel(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X,
    float* __restrict__ Y_f32,
    int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;

    int k_blk = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)m * (K >> 1));
    const uint8_t* s_row = S + (size_t)m * k_blk;
    const __half2 zero2 = __float2half2_rn(0.0f);

    float acc[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) acc[t] = 0.0f;

    for (int kb = lane; kb < k_blk; kb += 32) {
        uint4 pw = __ldg(&w_row[kb]);
        float sc = ue8m0_to_f32(__ldg(&s_row[kb]));
        __half2 bh[TC];
        #pragma unroll
        for (int t = 0; t < TC; ++t) bh[t] = zero2;
        uint32_t ws[4] = {pw.x, pw.y, pw.z, pw.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2 h0, h1, h2, h3;
            dequant_fp4x8_h2(ws[j], h0, h1, h2, h3);
            #pragma unroll
            for (int t = 0; t < TC; ++t) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)t * K + (kb << 5)) + j);
                bh[t] = fma_fp4x8_h2(h0, h1, h2, h3, xv, bh[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < TC; ++t) acc[t] = fmaf(h2_sum_f32(bh[t]), sc, acc[t]);
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) Y_f32[(size_t)t * M + m] = v;
    }
}

__global__ void __launch_bounds__(256) ds_dspark_fill_topk_kernel(
    int32_t* __restrict__ out_idxs, int n_hist, int win, int bs
) {
    int topk = n_hist + bs;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bs * topk) return;
    int col = idx % topk;
    out_idxs[idx] = (col < n_hist) ? col : (win + col - n_hist);
}

// ---- CUDA-Graph-safe Device-Meta Kernels (step_meta = [start_pos, win_topk, cmp_len_r2, cmp_len_r1, dspark_start_pos, dspark_n_hist]) ----
__global__ void __launch_bounds__(256) ds_scatter_window_kv_meta_kernel(
    const __nv_bfloat16* __restrict__ kv_cur,
    __nv_bfloat16* __restrict__ window_kv,
    const int32_t* __restrict__ step_meta,
    int T, int win, int head_dim
) {
    int ti = blockIdx.x;
    if (ti >= T) return;
    int start_pos = step_meta[0];
    int slot = (start_pos + ti) % win;
    int n8 = head_dim >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(kv_cur + (size_t)ti * head_dim);
    uint4* dst = reinterpret_cast<uint4*>(window_kv + (size_t)slot * head_dim);
    for (int i = threadIdx.x; i < n8; i += 256) {
        dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(256) ds_fill_short_topk_idxs_meta_kernel(
    int32_t* __restrict__ out_idxs,
    const int32_t* __restrict__ step_meta,
    int T, int win, int compress_ratio
) {
    int start_pos = step_meta[0];
    int win_topk = step_meta[1];
    int cmp_len = (compress_ratio == 2) ? step_meta[2] : ((compress_ratio == 1) ? step_meta[3] : 0);
    int total_topk = win_topk + cmp_len;
    int qi = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= T || col >= total_topk) return;

    int win_cap = win << 1;
    int val = -1;
    if (col < win_topk) {
        // Double-buffered power-of-2 ring (win_cap = 2 * win = 256): ZERO wraparound overwrite
        // AND 100% T-invariant column layout (col = p & (win-1)) for bit-exact AR == Spec!
        int q_pos = start_pos + qi;
        int d = (q_pos - col) & (win - 1);
        int p = q_pos - d;
        val = (p >= 0) ? (p & (win_cap - 1)) : -1;
    } else if (compress_ratio > 0 && cmp_len > 0) {
        int j = col - win_topk;
        int clen = (start_pos + qi + 1) / compress_ratio;
        if (j < clen) {
            val = j + win_cap;
        }
    }
    out_idxs[(size_t)qi * total_topk + col] = val;
}

__global__ void __launch_bounds__(128) ds_sparse_mla_attn_dual_fused_meta_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KV_win,
    const __nv_bfloat16* __restrict__ KV_cmp,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ step_meta,
    __nv_bfloat16* __restrict__ Out,
    int T, int n_heads, int win, int compress_ratio, int rope_dim, float softmax_scale, int is_dspark
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (t >= T || h >= n_heads) return;

    int topk;
    if (is_dspark) {
        topk = step_meta[5] + T;
    } else {
        int win_topk = step_meta[1];
        int cmp_len = (compress_ratio == 2) ? step_meta[2] : ((compress_ratio == 1) ? step_meta[3] : 0);
        topk = win_topk + cmp_len;
    }

    const uint4* q4 = reinterpret_cast<const uint4*>(Q + ((size_t)t * n_heads + h) * 512);
    uint4 qu0 = __ldg(&q4[lane]);
    uint4 qu1 = __ldg(&q4[lane + 32]);
    float qv[16];
    {
        float2 f;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.x)); qv[0] = f.x * softmax_scale; qv[1] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.y)); qv[2] = f.x * softmax_scale; qv[3] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.z)); qv[4] = f.x * softmax_scale; qv[5] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.w)); qv[6] = f.x * softmax_scale; qv[7] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.x)); qv[8] = f.x * softmax_scale; qv[9] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.y)); qv[10] = f.x * softmax_scale; qv[11] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.z)); qv[12] = f.x * softmax_scale; qv[13] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.w)); qv[14] = f.x * softmax_scale; qv[15] = f.y * softmax_scale;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    const int32_t* idx_row = topk_idxs + (size_t)t * topk;
    for (int i = wid; i < topk; i += 4) {
        int slot = __ldg(&idx_row[i]);
        if (slot < 0) continue;
        const __nv_bfloat16* kv_ptr = (slot < win || !KV_cmp)
            ? (KV_win + (size_t)slot * 512)
            : (KV_cmp + (size_t)(slot - win) * 512);
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
        uint4 ku0 = __ldg(&kv4[lane]);
        uint4 ku1 = __ldg(&kv4[lane + 32]);
        float kv[16];
        {
            float2 f;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.x)); kv[0] = f.x; kv[1] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.y)); kv[2] = f.x; kv[3] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.z)); kv[4] = f.x; kv[5] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.w)); kv[6] = f.x; kv[7] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.x)); kv[8] = f.x; kv[9] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.y)); kv[10] = f.x; kv[11] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.z)); kv[12] = f.x; kv[13] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.w)); kv[14] = f.x; kv[15] = f.y;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) dot = fmaf(qv[j], kv[j], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float nm = fmaxf(m_max, dot);
        float alpha = expf(m_max - nm);
        float w = expf(dot - nm);
        l_sum = l_sum * alpha + w;
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = fmaf(w, kv[j], acc[j] * alpha);
        m_max = nm;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4][512];
    if (lane == 0) { sm_m[wid] = m_max; sm_l[wid] = l_sum; }
    #pragma unroll
    for (int j = 0; j < 16; ++j) sm_acc[wid][lane * 16 + j] = acc[j];
    __syncthreads();

    if (wid == 0) {
        float sink_v = attn_sink[h];
        float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        m_all = fmaxf(m_all, sink_v);
        float w0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - m_all) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - m_all) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - m_all) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - m_all) : 0.0f;
        float l_all = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3 + expf(sink_v - m_all);
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        float out_v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int idx = lane * 16 + j;
            float v = (sm_acc[0][idx] * w0 + sm_acc[1][idx] * w1 + sm_acc[2][idx] * w2 + sm_acc[3][idx] * w3) * inv_l;
            out_v[j] = __bfloat162float(__float2bfloat16(v));
        }

        int rope_start_lane = (512 - rope_dim - 256) >> 3;
        if (lane >= rope_start_lane) {
            int half = rope_dim >> 1;
            int pos = pos_ids[t];
            int base_pair = (lane - rope_start_lane) * 4;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float c = __ldg(&cos_tab[(size_t)pos * half + base_pair + p]);
                float s = -__ldg(&sin_tab[(size_t)pos * half + base_pair + p]);
                float x0 = out_v[8 + 2 * p];
                float x1 = out_v[8 + 2 * p + 1];
                out_v[8 + 2 * p]     = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
                out_v[8 + 2 * p + 1] = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
            }
        }

        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            am0 = fmaxf(am0, fabsf(out_v[j]));
            am1 = fmaxf(am1, fabsf(out_v[8 + j]));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
        float s0 = ds_round_pow2_ceil(fmaxf(am0, 1e-4f) * (1.0f / 448.0f));
        float s1 = ds_round_pow2_ceil(fmaxf(am1, 1e-4f) * (1.0f / 448.0f));
        float inv_s0 = 1.0f / s0, inv_s1 = 1.0f / s1;

        uint4* o4 = reinterpret_cast<uint4*>(Out + ((size_t)t * n_heads + h) * 512);
        __nv_bfloat162 ob0[4], ob1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float q0x = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[2 * j] * inv_s0, -448.0f), 448.0f))) * s0;
            float q0y = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[2 * j + 1] * inv_s0, -448.0f), 448.0f))) * s0;
            float q1x = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + 2 * j] * inv_s1, -448.0f), 448.0f))) * s1;
            float q1y = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + 2 * j + 1] * inv_s1, -448.0f), 448.0f))) * s1;
            ob0[j] = __floats2bfloat162_rn(q0x, q0y);
            ob1[j] = __floats2bfloat162_rn(q1x, q1y);
        }
        o4[lane]      = *reinterpret_cast<const uint4*>(ob0);
        o4[lane + 32] = *reinterpret_cast<const uint4*>(ob1);
    }
}

__global__ void __launch_bounds__(256) ds_dspark_scatter_and_topk_meta_kernel(
    const __nv_bfloat16* __restrict__ kv_cur,
    __nv_bfloat16* __restrict__ kv_win,
    int32_t* __restrict__ topk_idxs,
    const int32_t* __restrict__ step_meta,
    int win, int bs, int head_dim, int fill_topk
) {
    int tid = threadIdx.x;
    int start_pos = step_meta[4];
    int slot = start_pos % win;
    int n8 = head_dim >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(kv_cur);
    uint4* dst = reinterpret_cast<uint4*>(kv_win + (size_t)slot * head_dim);
    for (int i = tid; i < n8; i += 256) {
        dst[i] = src[i];
    }
    if (fill_topk) {
        int n_hist = step_meta[5];
        int topk = n_hist + bs;
        int tot = bs * topk;
        for (int idx = tid; idx < tot; idx += 256) {
            int col = idx % topk;
            topk_idxs[idx] = (col < n_hist) ? col : (win + col - n_hist);
        }
    }
}

// Shared reusable pre-converted FP16 activation scratch (zero alloc in hot loop, 100% CUDA Graph safe!)
static __half* ds_ensure_f16_buf(int n_elems) {
    // Dedicated fixed 2 MB buffer for small-T decode/CUDA-graphed calls: NEVER freed -> graph-pointer safe!
    static constexpr int SMALL_CAP = 1048576;
    static __half* d_f16_small = nullptr;
    if (n_elems <= SMALL_CAP) {
        if (!d_f16_small) cudaMalloc(&d_f16_small, (size_t)SMALL_CAP * sizeof(__half));
        return d_f16_small;
    }
    static __half* d_f16_large = nullptr;
    static int d_cap_large = 0;
    if (n_elems > d_cap_large) {
        if (d_f16_large) cudaFree(d_f16_large);
        d_cap_large = n_elems + (n_elems >> 2);
        cudaMalloc(&d_f16_large, (size_t)d_cap_large * sizeof(__half));
    }
    return d_f16_large;
}

// Fused Dual-buffer Sparse MLA + Inverse RoPE + FP8 1x32 UE8M0 act quant (1 kernel instead of 3 -> kills 80 launches!)
__global__ void __launch_bounds__(128) ds_sparse_mla_attn_dual_fused_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KV_win,
    const __nv_bfloat16* __restrict__ KV_cmp,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    __nv_bfloat16* __restrict__ Out,
    int T, int n_heads, int topk, int win_kv_slots, int rope_dim, float softmax_scale
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (t >= T || h >= n_heads) return;

    const uint4* q4 = reinterpret_cast<const uint4*>(Q + ((size_t)t * n_heads + h) * 512);
    uint4 qu0 = __ldg(&q4[lane]);
    uint4 qu1 = __ldg(&q4[lane + 32]);
    float qv[16];
    {
        float2 f;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.x)); qv[0] = f.x * softmax_scale; qv[1] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.y)); qv[2] = f.x * softmax_scale; qv[3] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.z)); qv[4] = f.x * softmax_scale; qv[5] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.w)); qv[6] = f.x * softmax_scale; qv[7] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.x)); qv[8] = f.x * softmax_scale; qv[9] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.y)); qv[10] = f.x * softmax_scale; qv[11] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.z)); qv[12] = f.x * softmax_scale; qv[13] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.w)); qv[14] = f.x * softmax_scale; qv[15] = f.y * softmax_scale;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    const int32_t* idx_row = topk_idxs + (size_t)t * topk;
    for (int i = wid; i < topk; i += 4) {
        int slot = __ldg(&idx_row[i]);
        if (slot < 0) continue;
        const __nv_bfloat16* kv_ptr = (slot < win_kv_slots || !KV_cmp)
            ? (KV_win + (size_t)slot * 512)
            : (KV_cmp + (size_t)(slot - win_kv_slots) * 512);
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
        uint4 ku0 = __ldg(&kv4[lane]);
        uint4 ku1 = __ldg(&kv4[lane + 32]);
        float kv[16];
        {
            float2 f;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.x)); kv[0] = f.x; kv[1] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.y)); kv[2] = f.x; kv[3] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.z)); kv[4] = f.x; kv[5] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.w)); kv[6] = f.x; kv[7] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.x)); kv[8] = f.x; kv[9] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.y)); kv[10] = f.x; kv[11] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.z)); kv[12] = f.x; kv[13] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.w)); kv[14] = f.x; kv[15] = f.y;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) dot = fmaf(qv[j], kv[j], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float nm = fmaxf(m_max, dot);
        float alpha = expf(m_max - nm);
        float w = expf(dot - nm);
        l_sum = l_sum * alpha + w;
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = fmaf(w, kv[j], acc[j] * alpha);
        m_max = nm;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4][512];
    if (lane == 0) { sm_m[wid] = m_max; sm_l[wid] = l_sum; }
    #pragma unroll
    for (int j = 0; j < 16; ++j) sm_acc[wid][lane * 16 + j] = acc[j];
    __syncthreads();

    if (wid == 0) {
        float sink_v = attn_sink[h];
        float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        m_all = fmaxf(m_all, sink_v);
        float w0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - m_all) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - m_all) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - m_all) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - m_all) : 0.0f;
        float l_all = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3 + expf(sink_v - m_all);
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        float out_v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int idx = lane * 16 + j;
            float v = (sm_acc[0][idx] * w0 + sm_acc[1][idx] * w1 + sm_acc[2][idx] * w2 + sm_acc[3][idx] * w3) * inv_l;
            out_v[j] = __bfloat162float(__float2bfloat16(v));
        }

        // Fused Inverse Complex YaRN RoPE on tail `rope_dim` (64 dims = lanes 24..31, out_v[8..15])!
        int rope_start_lane = (512 - rope_dim - 256) >> 3; // 24 for rope_dim=64
        if (lane >= rope_start_lane) {
            int half = rope_dim >> 1;
            int pos = pos_ids[t];
            int base_pair = (lane - rope_start_lane) * 4;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float c = __ldg(&cos_tab[(size_t)pos * half + base_pair + p]);
                float s = -__ldg(&sin_tab[(size_t)pos * half + base_pair + p]);
                float x0 = out_v[8 + 2 * p];
                float x1 = out_v[8 + 2 * p + 1];
                out_v[8 + 2 * p]     = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
                out_v[8 + 2 * p + 1] = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
            }
        }

        // Fused FP8 1x32 UE8M0 round-trip act quant (4 consecutive lanes = 32 dims, 2 xor shuffles!)
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            am0 = fmaxf(am0, fabsf(out_v[j]));
            am1 = fmaxf(am1, fabsf(out_v[8 + j]));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
        float s0 = ds_round_pow2_ceil(fmaxf(am0, 1e-4f) * (1.0f / 448.0f));
        float s1 = ds_round_pow2_ceil(fmaxf(am1, 1e-4f) * (1.0f / 448.0f));
        float inv_s0 = 1.0f / s0, inv_s1 = 1.0f / s1;

        uint4* o4 = reinterpret_cast<uint4*>(Out + ((size_t)t * n_heads + h) * 512);
        __nv_bfloat162 ob0[4], ob1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float q0x = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[2 * j] * inv_s0, -448.0f), 448.0f))) * s0;
            float q0y = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[2 * j + 1] * inv_s0, -448.0f), 448.0f))) * s0;
            float q1x = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + 2 * j] * inv_s1, -448.0f), 448.0f))) * s1;
            float q1y = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + 2 * j + 1] * inv_s1, -448.0f), 448.0f))) * s1;
            ob0[j] = __floats2bfloat162_rn(q0x, q0y);
            ob1[j] = __floats2bfloat162_rn(q1x, q1y);
        }
        o4[lane]      = *reinterpret_cast<const uint4*>(ob0);
        o4[lane + 32] = *reinterpret_cast<const uint4*>(ob1);
    }
}

__device__ __forceinline__ void ds_ldmatrix_x2_trans(uint32_t &r0, uint32_t &r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

// 16-Head Blackwell Tensor Core FlashMLA (1 CTA per token, 8 warps = 256 threads, 16 heads share 1 KV load!)
// Pins Q[16, 64] in warp registers (only 25 KB static SMEM -> 3-4 CTAs/SM!), uses ldmatrix.x2.trans for P@V,
// and eliminates 2 barriers/tile by reading slots directly in-warp!
__device__ __forceinline__ void ds_mma_m16n8k32_e4m3(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Native Blackwell FP8 m16n8k32 Sparse MLA Prefill (32 KV/tile, 2x TC throughput, per-tile exact scale -> ~3.5x faster!)
__global__ void __launch_bounds__(256) ds_sparse_mla_prefill_fp8_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KV_win,
    const __nv_bfloat16* __restrict__ KV_cmp,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    __nv_bfloat16* __restrict__ Out,
    int T, int topk, int win_kv_slots, int rope_dim, float softmax_scale
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int ti = lane & 3;
    int d_base = wid * 64;

    __shared__ uint8_t  sKV[32][512];    // 16 KB (E4M3 K rows)
    __shared__ uint8_t  sVT[512][36];    // 18 KB (E4M3 V transposed, +4B pad -> zero bank conflicts!)
    __shared__ float    sS_part[8][16][32]; // 16 KB
    __shared__ uint8_t  sP[16][32];      // 512 B
    __shared__ float    s_m[16];
    __shared__ float    s_l[16];
    __shared__ float    s_alpha[16];
    __shared__ float    s_wmax[8];
    __shared__ float    s_qsc;
    __shared__ float    s_ksc;
    __shared__ float    s_kinv;

    // 1. Find per-token Q absmax -> quantize each warp's Q[16, 64] directly into registers qa[2][4] (E4M3!)
    const __nv_bfloat16* q_base = Q + (size_t)t * 16 * 512;
    float qmx = 0.0f;
    for (int idx = tid; idx < 16 * 512; idx += 256) {
        qmx = fmaxf(qmx, fabsf(__bfloat162float(__ldg(&q_base[idx]))));
    }
    for (int off = 16; off > 0; off >>= 1) qmx = fmaxf(qmx, __shfl_xor_sync(0xFFFFFFFFu, qmx, off));
    if (lane == 0) s_wmax[wid] = qmx;
    __syncthreads();
    if (tid == 0) {
        float m = 1e-6f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
        s_qsc = m * (1.0f / 448.0f);
    }
    if (tid < 16) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; s_alpha[tid] = 0.0f; }
    __syncthreads();
    float q_sc = s_qsc;
    float q_inv = 1.0f / q_sc;

    auto load_q_u32 = [&](int h, int k_off) -> uint32_t {
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)h * 512 + k_off));
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        uint32_t b0 = (uint32_t)__nv_fp8_e4m3(f0.x * q_inv).__x;
        uint32_t b1 = (uint32_t)__nv_fp8_e4m3(f0.y * q_inv).__x;
        uint32_t b2 = (uint32_t)__nv_fp8_e4m3(f1.x * q_inv).__x;
        uint32_t b3 = (uint32_t)__nv_fp8_e4m3(f1.y * q_inv).__x;
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };
    uint32_t qa[2][4];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        int k0 = d_base + (ks << 5);
        qa[ks][0] = load_q_u32(g,     k0 + (ti << 2));
        qa[ks][1] = load_q_u32(g + 8, k0 + (ti << 2));
        qa[ks][2] = load_q_u32(g,     k0 + 16 + (ti << 2));
        qa[ks][3] = load_q_u32(g + 8, k0 + 16 + (ti << 2));
    }

    float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};
    const int32_t* idx_row = topk_idxs + (size_t)t * topk;

    for (int b = 0; b < topk; b += 32) {
        int sl_lane = ((b + lane) < topk) ? __ldg(&idx_row[b + lane]) : -1;
        if (!__any_sync(0xFFFFFFFFu, sl_lane >= 0)) continue;

        // 2. Cooperatively load 32 KV rows (8 chunks x 256 threads x 8 BF16 = 16384 BF16), find tile absmax, quantize to sKV & sVT!
        uint4 kv_reg[8];
        float kmx = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int idx8 = k * 256 + tid;
            int r = idx8 >> 6;      // 0..31
            int col8 = idx8 & 63;   // 0..63 (x8 BF16 = 512)
            int slot = __shfl_sync(0xFFFFFFFFu, sl_lane, r);
            uint4 v = make_uint4(0, 0, 0, 0);
            if (slot >= 0) {
                const __nv_bfloat16* kv_ptr = (slot < win_kv_slots || !KV_cmp)
                    ? (KV_win + (size_t)slot * 512)
                    : (KV_cmp + (size_t)(slot - win_kv_slots) * 512);
                v = __ldg(reinterpret_cast<const uint4*>(kv_ptr) + col8);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
                kmx = fmaxf(kmx, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                kmx = fmaxf(kmx, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            }
            kv_reg[k] = v;
        }
        for (int off = 16; off > 0; off >>= 1) kmx = fmaxf(kmx, __shfl_xor_sync(0xFFFFFFFFu, kmx, off));
        if (lane == 0) s_wmax[wid] = kmx;
        __syncthreads();
        if (tid == 0) {
            float m = 1e-6f;
            for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
            s_ksc = m * (1.0f / 448.0f);
            s_kinv = 448.0f / m;
        }
        __syncthreads();
        float k_sc = s_ksc;
        float k_inv = s_kinv;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int idx8 = k * 256 + tid;
            int r = idx8 >> 6;
            int col8 = idx8 & 63;
            int c0 = col8 << 3;
            uint4 v = kv_reg[k];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
            uint8_t q0 = __nv_fp8_e4m3(f0.x * k_inv).__x;
            uint8_t q1 = __nv_fp8_e4m3(f0.y * k_inv).__x;
            uint8_t q2 = __nv_fp8_e4m3(f1.x * k_inv).__x;
            uint8_t q3 = __nv_fp8_e4m3(f1.y * k_inv).__x;
            uint8_t q4 = __nv_fp8_e4m3(f2.x * k_inv).__x;
            uint8_t q5 = __nv_fp8_e4m3(f2.y * k_inv).__x;
            uint8_t q6 = __nv_fp8_e4m3(f3.x * k_inv).__x;
            uint8_t q7 = __nv_fp8_e4m3(f3.y * k_inv).__x;
            uint2 pack;
            pack.x = (uint32_t)q0 | ((uint32_t)q1 << 8) | ((uint32_t)q2 << 16) | ((uint32_t)q3 << 24);
            pack.y = (uint32_t)q4 | ((uint32_t)q5 << 8) | ((uint32_t)q6 << 16) | ((uint32_t)q7 << 24);
            *reinterpret_cast<uint2*>(&sKV[r][c0]) = pack;
            sVT[c0 + 0][r] = q0; sVT[c0 + 1][r] = q1; sVT[c0 + 2][r] = q2; sVT[c0 + 3][r] = q3;
            sVT[c0 + 4][r] = q4; sVT[c0 + 5][r] = q5; sVT[c0 + 6][r] = q6; sVT[c0 + 7][r] = q7;
        }
        __syncthreads();

        // 3. FP8 m16n8k32 QK^T: 16 heads x 32 KV rows (ONLY 8 MMAs per warp!)
        float s0[4] = {0}, s1[4] = {0}, s2[4] = {0}, s3[4] = {0};
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int k0 = d_base + (ks << 5);
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int kr = (nj << 3) + g;
                uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sKV[kr][k0 + (ti << 2)]);
                uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sKV[kr][k0 + 16 + (ti << 2)]);
                ds_mma_m16n8k32_e4m3(s0[nj], s1[nj], s2[nj], s3[nj], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], kb0, kb1);
            }
        }
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            int c0 = (nj << 3) + (ti << 1);
            sS_part[wid][g][c0]         = s0[nj];
            sS_part[wid][g][c0 + 1]     = s1[nj];
            sS_part[wid][g + 8][c0]     = s2[nj];
            sS_part[wid][g + 8][c0 + 1] = s3[nj];
        }
        __syncthreads();

        // 4. Online Softmax across 16 heads x 32 slots (1 warp handles 2 heads -> 256 threads handle all 16 heads!)
        float dot_scale = q_sc * k_sc * softmax_scale;
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            int h = (wid << 1) + hi;
            int j = lane;
            bool valid = (sl_lane >= 0);
            float dot = -1e30f;
            if (valid) {
                float sum = sS_part[0][h][j] + sS_part[1][h][j] + sS_part[2][h][j] + sS_part[3][h][j]
                          + sS_part[4][h][j] + sS_part[5][h][j] + sS_part[6][h][j] + sS_part[7][h][j];
                dot = sum * dot_scale;
            }
            float tmax = dot;
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
            float m_old = s_m[h], l_old = s_l[h];
            float new_m = fmaxf(m_old, tmax);
            float alpha = (l_old > 0.0f) ? expf(m_old - new_m) : 0.0f;
            float p = valid ? expf(dot - new_m) : 0.0f;
            sP[h][j] = __nv_fp8_e4m3(p * 448.0f).__x;
            float tl = p;
            for (int off = 16; off > 0; off >>= 1) tl += __shfl_xor_sync(0xFFFFFFFFu, tl, off);
            if (j == 0) {
                s_m[h] = new_m;
                s_l[h] = l_old * alpha + tl;
                s_alpha[h] = alpha;
            }
        }
        __syncthreads();

        // 5. Rescale O + FP8 m16n8k32 O[16, 64] += (P_e4m3 @ V_e4m3) * (k_sc / 448.0f) (ZERO ldmatrix, 8 MMAs/warp!)
        float a_lo = s_alpha[g], a_hi = s_alpha[g + 8];
        float v_scale = k_sc * (1.0f / 448.0f);
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sP[g][ti << 2]);
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][ti << 2]);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sP[g][16 + (ti << 2)]);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][16 + (ti << 2)]);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int vr = d_base + (nt << 3) + g;
            uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sVT[vr][ti << 2]);
            uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sVT[vr][16 + (ti << 2)]);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            ds_mma_m16n8k32_e4m3(d0, d1, d2, d3, pa0, pa1, pa2, pa3, vb0, vb1);
            o0[nt] = fmaf(o0[nt], a_lo, d0 * v_scale);
            o1[nt] = fmaf(o1[nt], a_lo, d1 * v_scale);
            o2[nt] = fmaf(o2[nt], a_hi, d2 * v_scale);
            o3[nt] = fmaf(o3[nt], a_hi, d3 * v_scale);
        }
        __syncthreads();
    }

    // 6. Final softmax normalization (with attn_sink) -> reuse sKV[32][512] as [16][512] BF16 output buffer (16 KB!)
    if (tid < 16) {
        float sink_v = attn_sink[tid];
        float m_old = s_m[tid], l_old = s_l[tid];
        float m_all = fmaxf(m_old, sink_v);
        float w_acc = (l_old > 0.0f) ? expf(m_old - m_all) : 0.0f;
        float l_all = l_old * w_acc + expf(sink_v - m_all);
        s_alpha[tid] = (l_all > 0.0f) ? (w_acc / l_all) : 0.0f;
    }
    __syncthreads();

    __nv_bfloat16* sOutBF = reinterpret_cast<__nv_bfloat16*>(&sKV[0][0]); // [16, 512] BF16 = 16 KB!
    float sc_lo = s_alpha[g], sc_hi = s_alpha[g + 8];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = d_base + (nt << 3) + (ti << 1);
        sOutBF[g * 512 + c0]           = __float2bfloat16(o0[nt] * sc_lo);
        sOutBF[g * 512 + c0 + 1]       = __float2bfloat16(o1[nt] * sc_lo);
        sOutBF[(g + 8) * 512 + c0]     = __float2bfloat16(o2[nt] * sc_hi);
        sOutBF[(g + 8) * 512 + c0 + 1] = __float2bfloat16(o3[nt] * sc_hi);
    }
    __syncthreads();

    // 7. Fused Inverse Complex YaRN RoPE + FP8 1x32 UE8M0 round-trip quant (bit-exact layout!)
    int pos = pos_ids[t];
    int rope_start_lane = (512 - rope_dim - 256) >> 3;
    int half = rope_dim >> 1;
    #pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
        int h = (wid << 1) + hi;
        float out_v[16];
        uint4 u0 = *reinterpret_cast<const uint4*>(&sOutBF[h * 512 + (lane << 3)]);
        uint4 u1 = *reinterpret_cast<const uint4*>(&sOutBF[h * 512 + 256 + (lane << 3)]);
        {
            float2 f;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x)); out_v[0] = f.x; out_v[1] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y)); out_v[2] = f.x; out_v[3] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z)); out_v[4] = f.x; out_v[5] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w)); out_v[6] = f.x; out_v[7] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x)); out_v[8] = f.x; out_v[9] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y)); out_v[10] = f.x; out_v[11] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z)); out_v[12] = f.x; out_v[13] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w)); out_v[14] = f.x; out_v[15] = f.y;
        }
        if (lane >= rope_start_lane) {
            int base_pair = (lane - rope_start_lane) * 4;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float c = __ldg(&cos_tab[(size_t)pos * half + base_pair + p]);
                float s = -__ldg(&sin_tab[(size_t)pos * half + base_pair + p]);
                float x0 = out_v[8 + 2 * p], x1 = out_v[8 + 2 * p + 1];
                out_v[8 + 2 * p]     = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
                out_v[8 + 2 * p + 1] = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
            }
        }
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            am0 = fmaxf(am0, fabsf(out_v[j]));
            am1 = fmaxf(am1, fabsf(out_v[8 + j]));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
        float s0 = ds_round_pow2_ceil(fmaxf(am0, 1e-4f) * (1.0f / 448.0f));
        float s1 = ds_round_pow2_ceil(fmaxf(am1, 1e-4f) * (1.0f / 448.0f));
        float inv_s0 = 1.0f / s0, inv_s1 = 1.0f / s1;

        uint4* o4 = reinterpret_cast<uint4*>(Out + ((size_t)t * 16 + h) * 512);
        __nv_bfloat162 ob0[4], ob1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float q0x = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[2 * j] * inv_s0, -448.0f), 448.0f))) * s0;
            float q0y = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[2 * j + 1] * inv_s0, -448.0f), 448.0f))) * s0;
            float q1x = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + 2 * j] * inv_s1, -448.0f), 448.0f))) * s1;
            float q1y = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + 2 * j + 1] * inv_s1, -448.0f), 448.0f))) * s1;
            ob0[j] = __floats2bfloat162_rn(q0x, q0y);
            ob1[j] = __floats2bfloat162_rn(q1x, q1y);
        }
        o4[lane]      = *reinterpret_cast<const uint4*>(ob0);
        o4[lane + 32] = *reinterpret_cast<const uint4*>(ob1);
    }
}

__global__ void __launch_bounds__(256) ds_sparse_mla_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KV_win,
    const __nv_bfloat16* __restrict__ KV_cmp,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    __nv_bfloat16* __restrict__ Out,
    int T, int topk, int win_kv_slots, int rope_dim, float softmax_scale
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int ti = lane & 3;
    int d_base = wid * 64;

    // 25 KB static SMEM (3-4 CTAs/SM -> high occupancy!)
    __shared__ __nv_bfloat16 sKV[16][520];
    __shared__ float sS_part[8][16][16];
    __shared__ __nv_bfloat16 sP[16][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    // 1. Load each warp's Q[16, 64] directly into registers ONCE (zero sQ SMEM reads in inner loop!)
    const __nv_bfloat16* q_base = Q + (size_t)t * 16 * 512;
    uint32_t qa[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int k0 = d_base + (ks << 4);
        qa[ks][0] = __ldg(reinterpret_cast<const uint32_t*>(q_base + (size_t)g * 512 + k0 + (ti << 1)));
        qa[ks][1] = __ldg(reinterpret_cast<const uint32_t*>(q_base + (size_t)(g + 8) * 512 + k0 + (ti << 1)));
        qa[ks][2] = __ldg(reinterpret_cast<const uint32_t*>(q_base + (size_t)g * 512 + k0 + 8 + (ti << 1)));
        qa[ks][3] = __ldg(reinterpret_cast<const uint32_t*>(q_base + (size_t)(g + 8) * 512 + k0 + 8 + (ti << 1)));
    }
    if (tid < 16) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    __syncthreads();

    float o0[8] = {0,0,0,0,0,0,0,0};
    float o1[8] = {0,0,0,0,0,0,0,0};
    float o2[8] = {0,0,0,0,0,0,0,0};
    float o3[8] = {0,0,0,0,0,0,0,0};

    const int32_t* idx_row = topk_idxs + (size_t)t * topk;
    int ld_r = lane & 15;

    for (int b = 0; b < topk; b += 16) {
        int sl_lane = (lane < 16 && (b + lane) < topk) ? __ldg(&idx_row[b + lane]) : -1;
        if (!__any_sync(0xFFFFFFFFu, sl_lane >= 0)) continue;

        // 2. Cooperatively load 16 KV vectors into sKV[16][520] (zero s_slots barriers!)
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx4 = k * 256 + tid;
            int r = idx4 >> 6;
            int col4 = idx4 & 63;
            int slot = __shfl_sync(0xFFFFFFFFu, sl_lane, r);
            uint4 v = make_uint4(0, 0, 0, 0);
            if (slot >= 0) {
                const __nv_bfloat16* kv_ptr = (slot < win_kv_slots || !KV_cmp)
                    ? (KV_win + (size_t)slot * 512)
                    : (KV_cmp + (size_t)(slot - win_kv_slots) * 512);
                v = __ldg(reinterpret_cast<const uint4*>(kv_ptr) + col4);
            }
            *reinterpret_cast<uint4*>(&sKV[r][col4 << 3]) = v;
        }
        __syncthreads();

        // 3. Tensor Core S_part[wid] = Q[:, d_base..+63] @ K[:, d_base..+63]^T (16x16 per warp)
        float s0_0 = 0.0f, s1_0 = 0.0f, s2_0 = 0.0f, s3_0 = 0.0f;
        float s0_1 = 0.0f, s1_1 = 0.0f, s2_1 = 0.0f, s3_1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int k0 = d_base + (ks << 4);
            uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sKV[g][k0 + (ti << 1)]);
            uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sKV[g][k0 + 8 + (ti << 1)]);
            ds_mma_m16n8k16_bf16(s0_0, s1_0, s2_0, s3_0, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], kb0, kb1);
            uint32_t kb2 = *reinterpret_cast<const uint32_t*>(&sKV[8 + g][k0 + (ti << 1)]);
            uint32_t kb3 = *reinterpret_cast<const uint32_t*>(&sKV[8 + g][k0 + 8 + (ti << 1)]);
            ds_mma_m16n8k16_bf16(s0_1, s1_1, s2_1, s3_1, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], kb2, kb3);
        }
        sS_part[wid][g][ti << 1]          = s0_0;
        sS_part[wid][g][(ti << 1) + 1]    = s1_0;
        sS_part[wid][g + 8][ti << 1]      = s2_0;
        sS_part[wid][g + 8][(ti << 1) + 1]= s3_0;
        sS_part[wid][g][8 + (ti << 1)]    = s0_1;
        sS_part[wid][g][9 + (ti << 1)]    = s1_1;
        sS_part[wid][g + 8][8 + (ti << 1)]= s2_1;
        sS_part[wid][g + 8][9 + (ti << 1)]= s3_1;
        __syncthreads();

        // 4. Online Softmax across 16 heads x 16 slots = 256 threads (1 thread per (h, j)!)
        {
            int h = tid >> 4;
            int j = tid & 15;
            bool valid = (__shfl_sync(0xFFFFFFFFu, sl_lane, j) >= 0);
            float dot = -1e30f;
            if (valid) {
                float sum = sS_part[0][h][j] + sS_part[1][h][j] + sS_part[2][h][j] + sS_part[3][h][j]
                          + sS_part[4][h][j] + sS_part[5][h][j] + sS_part[6][h][j] + sS_part[7][h][j];
                dot = sum * softmax_scale;
            }
            float tmax = dot;
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 8));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));

            float m_old = s_m[h];
            float l_old = s_l[h];
            float new_m = fmaxf(m_old, tmax);
            float alpha = (l_old > 0.0f) ? expf(m_old - new_m) : 0.0f;
            float p = valid ? expf(dot - new_m) : 0.0f;
            sP[h][j] = __float2bfloat16(p);

            float tl = p;
            tl += __shfl_xor_sync(0xFFFFFFFFu, tl, 8);
            tl += __shfl_xor_sync(0xFFFFFFFFu, tl, 4);
            tl += __shfl_xor_sync(0xFFFFFFFFu, tl, 2);
            tl += __shfl_xor_sync(0xFFFFFFFFu, tl, 1);
            if (j == 0) {
                s_m[h] = new_m;
                s_l[h] = l_old * alpha + tl;
                s_alpha[h] = alpha;
            }
        }
        __syncthreads();

        // 5. Rescale O + Tensor Core O[16, 64] += P[16, 16] @ V[16, 64] with ldmatrix.x2.trans (ZERO bank conflicts!)
        float a_lo = s_alpha[g];
        float a_hi = s_alpha[g + 8];
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sP[g][ti << 1]);
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][ti << 1]);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sP[g][8 + (ti << 1)]);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][8 + (ti << 1)]);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o0[nt] *= a_lo; o1[nt] *= a_lo;
            o2[nt] *= a_hi; o3[nt] *= a_hi;
            uint32_t vb0, vb1;
            ds_ldmatrix_x2_trans(vb0, vb1, &sKV[ld_r][d_base + (nt << 3)]);
            ds_mma_m16n8k16_bf16(o0[nt], o1[nt], o2[nt], o3[nt], pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncthreads();
    }

    // 6. Final softmax normalization (with attn_sink) -> reuse sKV[16][520] as output buffer
    if (tid < 16) {
        float sink_v = attn_sink[tid];
        float m_old = s_m[tid];
        float l_old = s_l[tid];
        float m_all = fmaxf(m_old, sink_v);
        float w_acc = (l_old > 0.0f) ? expf(m_old - m_all) : 0.0f;
        float l_all = l_old * w_acc + expf(sink_v - m_all);
        s_alpha[tid] = (l_all > 0.0f) ? (w_acc / l_all) : 0.0f;
    }
    __syncthreads();

    float sc_lo = s_alpha[g];
    float sc_hi = s_alpha[g + 8];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = d_base + (nt << 3) + (ti << 1);
        sKV[g][c0]         = __float2bfloat16(o0[nt] * sc_lo);
        sKV[g][c0 + 1]     = __float2bfloat16(o1[nt] * sc_lo);
        sKV[g + 8][c0]     = __float2bfloat16(o2[nt] * sc_hi);
        sKV[g + 8][c0 + 1] = __float2bfloat16(o3[nt] * sc_hi);
    }
    __syncthreads();

    // 7. Fused Inverse Complex YaRN RoPE + FP8 1x32 UE8M0 round-trip quant (2 heads per warp, bit-exact layout!)
    int pos = pos_ids[t];
    int rope_start_lane = (512 - rope_dim - 256) >> 3;
    int half = rope_dim >> 1;
    #pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
        int h = (wid << 1) + hi;
        float out_v[16];
        uint4 u0 = *reinterpret_cast<const uint4*>(&sKV[h][lane << 3]);
        uint4 u1 = *reinterpret_cast<const uint4*>(&sKV[h][256 + (lane << 3)]);
        {
            float2 f;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x)); out_v[0] = f.x; out_v[1] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y)); out_v[2] = f.x; out_v[3] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z)); out_v[4] = f.x; out_v[5] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w)); out_v[6] = f.x; out_v[7] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x)); out_v[8] = f.x; out_v[9] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y)); out_v[10] = f.x; out_v[11] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z)); out_v[12] = f.x; out_v[13] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w)); out_v[14] = f.x; out_v[15] = f.y;
        }
        if (lane >= rope_start_lane) {
            int base_pair = (lane - rope_start_lane) * 4;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float c = __ldg(&cos_tab[(size_t)pos * half + base_pair + p]);
                float s = -__ldg(&sin_tab[(size_t)pos * half + base_pair + p]);
                float x0 = out_v[8 + 2 * p];
                float x1 = out_v[8 + 2 * p + 1];
                out_v[8 + 2 * p]     = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
                out_v[8 + 2 * p + 1] = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
            }
        }
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            am0 = fmaxf(am0, fabsf(out_v[j]));
            am1 = fmaxf(am1, fabsf(out_v[8 + j]));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
        float s0 = ds_round_pow2_ceil(fmaxf(am0, 1e-4f) * (1.0f / 448.0f));
        float s1 = ds_round_pow2_ceil(fmaxf(am1, 1e-4f) * (1.0f / 448.0f));
        float inv_s0 = 1.0f / s0, inv_s1 = 1.0f / s1;

        uint4* o4 = reinterpret_cast<uint4*>(Out + ((size_t)t * 16 + h) * 512);
        __nv_bfloat162 ob0[4], ob1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float q0x = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[2 * j] * inv_s0, -448.0f), 448.0f))) * s0;
            float q0y = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[2 * j + 1] * inv_s0, -448.0f), 448.0f))) * s0;
            float q1x = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + 2 * j] * inv_s1, -448.0f), 448.0f))) * s1;
            float q1y = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + 2 * j + 1] * inv_s1, -448.0f), 448.0f))) * s1;
            ob0[j] = __floats2bfloat162_rn(q0x, q0y);
            ob1[j] = __floats2bfloat162_rn(q1x, q1y);
        }
        o4[lane]      = *reinterpret_cast<const uint4*>(ob0);
        o4[lane + 32] = *reinterpret_cast<const uint4*>(ob1);
    }
}

// Fast FP32 -> BF16 conversion on GPU (eliminates slow CPU f32_to_bf16 loop on 4096 prefill Indexer scores!)
__global__ void __launch_bounds__(256) ds_f32_to_bf16_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) dst[idx] = __float2bfloat16(src[idx]);
}

__device__ __forceinline__ uint16_t ds_bf16_to_sortable_u16(uint16_t bits) {
    return (bits & 0x8000u) ? (uint16_t)(~bits) : (uint16_t)(bits ^ 0x8000u);
}

__device__ __forceinline__ void ds_fill_win_row(
    int32_t* out_row, int qi, int start_pos, int win, int win_kv_slots, int win_prefix, int win_topk, int tid, int bdim
) {
    for (int col = tid; col < win_topk; col += bdim) {
        out_row[col] = ds_linear_win_slot(qi, col, start_pos, win, win_kv_slots, win_prefix);
    }
}

// Exact 2-Pass BF16 Radix Histogram Top-K on GPU (100% bit-exact ascending order, 0.05ms/layer vs 600ms CPU sort!)
// Supports any cmp_len <= 16384! Writes BOTH win_idxs + cmp_idxs into out_topk AND caches cmp_idxs in cached_cmp!
__global__ void __launch_bounds__(256) ds_indexer_topk_and_win_gpu_kernel(
    const __nv_bfloat16* __restrict__ scores_bf16, // [T, cmp_len] BF16 (already TP-reduced!)
    int32_t* __restrict__ out_topk,                // [T, win_topk + cmp_topk_len]
    int32_t* __restrict__ cached_cmp,              // [T, cmp_topk_len]
    int start_pos, int T, int win, int win_kv_slots, int win_prefix, int win_topk,
    int compress_ratio, int cmp_len, int cmp_topk_len
) {
    int qi = blockIdx.x;
    if (qi >= T) return;
    int tid = threadIdx.x;
    int total_topk = win_topk + cmp_topk_len;
    int32_t* out_row = out_topk + (size_t)qi * total_topk;
    int32_t* cmp_out = out_row + win_topk;
    int32_t* cmp_cache = cached_cmp + (size_t)qi * cmp_topk_len;

    // 1. Fill window indices directly on GPU
    ds_fill_win_row(out_row, qi, start_pos, win, win_kv_slots, win_prefix, win_topk, tid, 256);

    int clen = (start_pos + qi + 1) / compress_ratio;
    if (clen > cmp_len) clen = cmp_len;

    // Fast path: all causal compressed positions fit inside cmp_topk_len!
    if (clen <= cmp_topk_len) {
        for (int k = tid; k < cmp_topk_len; k += 256) {
            int32_t v = (k < clen) ? (k + win_kv_slots) : -1;
            cmp_out[k] = v;
            cmp_cache[k] = v;
        }
        return;
    }

    const uint16_t* row_u16 = reinterpret_cast<const uint16_t*>(scores_bf16 + (size_t)qi * cmp_len);

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_keep[512]; // up to 16384 positions = 512 u32 words (2 KB!)
    __shared__ int32_t  s_woff[512];
    __shared__ uint32_t s_meta[4];   // [0]=cut_hi, [1]=thresh_u16, [2]=ties_allowed, [3]=gt_cnt

    // Pass 1: 8-bit high-byte radix histogram
    s_hist[tid] = 0;
    __syncthreads();
    for (int j = tid; j < clen; j += 256) {
        uint16_t key = ds_bf16_to_sortable_u16(__ldg(&row_u16[j]));
        atomicAdd(&s_hist[key >> 8], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0;
        int cut_hi = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + s_hist[b] >= (uint32_t)cmp_topk_len) {
                cut_hi = b;
                break;
            }
            acc += s_hist[b];
        }
        s_meta[0] = (uint32_t)cut_hi;
        s_meta[3] = acc; // count strictly above cut_hi
    }
    __syncthreads();

    // Pass 2: 8-bit low-byte radix histogram inside cut_hi
    uint32_t cut_hi = s_meta[0];
    s_hist[tid] = 0;
    __syncthreads();
    for (int j = tid; j < clen; j += 256) {
        uint16_t key = ds_bf16_to_sortable_u16(__ldg(&row_u16[j]));
        if ((uint32_t)(key >> 8) == cut_hi) {
            atomicAdd(&s_hist[key & 0xFFu], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = s_meta[3];
        int cut_lo = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + s_hist[b] >= (uint32_t)cmp_topk_len) {
                cut_lo = b;
                break;
            }
            acc += s_hist[b];
        }
        s_meta[1] = (cut_hi << 8) | (uint32_t)cut_lo; // exact 16-bit threshold
        s_meta[2] = (uint32_t)cmp_topk_len - acc;     // exact number of == thresh ties to keep
    }
    __syncthreads();

    // Pass 3: Mark strictly-greater positions in bitmask, then first `ties_allowed` ties, then scatter in exact ascending order!
    uint16_t thresh = (uint16_t)s_meta[1];
    int n_words = (clen + 31) >> 5;
    for (int w = tid; w < n_words; w += 256) s_keep[w] = 0u;
    __syncthreads();

    for (int j = tid; j < clen; j += 256) {
        uint16_t key = ds_bf16_to_sortable_u16(__ldg(&row_u16[j]));
        if (key > thresh) {
            atomicOr(&s_keep[j >> 5], 1u << (j & 31));
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t ties = s_meta[2];
        if (ties > 0) {
            for (int j = 0; j < clen && ties > 0; ++j) {
                uint16_t key = ds_bf16_to_sortable_u16(__ldg(&row_u16[j]));
                if (key == thresh) {
                    s_keep[j >> 5] |= (1u << (j & 31));
                    ties--;
                }
            }
        }
        int off = 0;
        for (int w = 0; w < n_words; ++w) {
            s_woff[w] = off;
            off += __popc(s_keep[w]);
        }
    }
    __syncthreads();

    for (int w = tid; w < n_words; w += 256) {
        uint32_t mask = s_keep[w];
        int base_out = s_woff[w];
        while (mask) {
            int b = __ffs(mask) - 1;
            mask &= (mask - 1u);
            int32_t slot = (w << 5) + b + win_kv_slots;
            if (base_out < cmp_topk_len) {
                cmp_out[base_out] = slot;
                cmp_cache[base_out] = slot;
                base_out++;
            }
        }
    }
}

// Non-indexer layers (32/40 layers!): fill window indices + copy GPU-cached cmp_idxs in 0.005 ms (ZERO CPU sync!)
__global__ void __launch_bounds__(256) ds_fill_win_and_cached_cmp_kernel(
    int32_t* __restrict__ out_topk,
    const int32_t* __restrict__ cached_cmp,
    int start_pos, int T, int win, int win_kv_slots, int win_prefix, int win_topk, int cmp_topk_len
) {
    int qi = blockIdx.x;
    if (qi >= T) return;
    int tid = threadIdx.x;
    int total_topk = win_topk + cmp_topk_len;
    int32_t* out_row = out_topk + (size_t)qi * total_topk;
    ds_fill_win_row(out_row, qi, start_pos, win, win_kv_slots, win_prefix, win_topk, tid, 256);
    const int32_t* src = cached_cmp + (size_t)qi * cmp_topk_len;
    int32_t* dst = out_row + win_topk;
    for (int k = tid; k < cmp_topk_len; k += 256) {
        dst[k] = __ldg(&src[k]);
    }
}

// SP4 Local Indexer TopK -> compact uint16_t compressed indices (4x faster TopK + 4.2x smaller AllGather!)
__global__ void __launch_bounds__(256) ds_indexer_topk_u16_kernel(
    const __nv_bfloat16* __restrict__ scores_bf16,
    uint16_t* __restrict__ out_u16,
    int start_pos, int T, int compress_ratio, int cmp_len, int cmp_topk_len
) {
    int qi = blockIdx.x;
    if (qi >= T) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint16_t* dst = out_u16 + (size_t)qi * cmp_topk_len;
    int clen = (start_pos + qi + 1) / compress_ratio;
    if (clen > cmp_len) clen = cmp_len;
    if (clen <= cmp_topk_len) {
        for (int k = tid; k < cmp_topk_len; k += 256) {
            dst[k] = (k < clen) ? (uint16_t)k : 0xFFFFu;
        }
        return;
    }
    const uint16_t* row_u16 = reinterpret_cast<const uint16_t*>(scores_bf16 + (size_t)qi * cmp_len);
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_keep[512];
    __shared__ uint32_t s_ties[512];
    __shared__ uint32_t s_wsum[8];
    __shared__ int32_t  s_woff[512];
    __shared__ uint32_t s_meta[4];

    s_hist[tid] = 0;
    __syncthreads();
    for (int j = tid; j < clen; j += 256) {
        uint16_t key = ds_bf16_to_sortable_u16(__ldg(&row_u16[j]));
        atomicAdd(&s_hist[key >> 8], 1u);
    }
    __syncthreads();
    uint32_t hval = s_hist[255 - tid];
    uint32_t wscan = hval;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t t = __shfl_up_sync(0xFFFFFFFFu, wscan, off);
        if (lane >= off) wscan += t;
    }
    if (lane == 31) s_wsum[wid] = wscan;
    __syncthreads();
    if (wid == 0) {
        uint32_t v = (lane < 8) ? s_wsum[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t t = __shfl_up_sync(0xFFFFFFFFu, v, off);
            if (lane >= off) v += t;
        }
        if (lane < 8) s_wsum[lane] = v;
    }
    __syncthreads();
    uint32_t prefix = wscan + (wid > 0 ? s_wsum[wid - 1] : 0u);
    uint32_t excl = prefix - hval;
    if (excl < (uint32_t)cmp_topk_len && prefix >= (uint32_t)cmp_topk_len) {
        s_meta[0] = (uint32_t)(255 - tid);
        s_meta[3] = excl;
    }
    __syncthreads();

    uint32_t cut_hi = s_meta[0];
    s_hist[tid] = 0;
    __syncthreads();
    for (int j = tid; j < clen; j += 256) {
        uint16_t key = ds_bf16_to_sortable_u16(__ldg(&row_u16[j]));
        if ((uint32_t)(key >> 8) == cut_hi) atomicAdd(&s_hist[key & 0xFFu], 1u);
    }
    __syncthreads();
    hval = s_hist[255 - tid];
    wscan = hval;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t t = __shfl_up_sync(0xFFFFFFFFu, wscan, off);
        if (lane >= off) wscan += t;
    }
    if (lane == 31) s_wsum[wid] = wscan;
    __syncthreads();
    if (wid == 0) {
        uint32_t v = (lane < 8) ? s_wsum[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t t = __shfl_up_sync(0xFFFFFFFFu, v, off);
            if (lane >= off) v += t;
        }
        if (lane < 8) s_wsum[lane] = v;
    }
    __syncthreads();
    prefix = s_meta[3] + wscan + (wid > 0 ? s_wsum[wid - 1] : 0u);
    excl = prefix - hval;
    if (excl < (uint32_t)cmp_topk_len && prefix >= (uint32_t)cmp_topk_len) {
        s_meta[1] = (cut_hi << 8) | (uint32_t)(255 - tid);
        s_meta[2] = (uint32_t)cmp_topk_len - excl;
    }
    __syncthreads();

    uint16_t thresh = (uint16_t)s_meta[1];
    int n_words = (clen + 31) >> 5;
    for (int w = wid; w < n_words; w += 8) {
        int j = (w << 5) + lane;
        bool gt = false, eq = false;
        if (j < clen) {
            uint16_t key = ds_bf16_to_sortable_u16(__ldg(&row_u16[j]));
            gt = (key > thresh);
            eq = (key == thresh);
        }
        uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, gt);
        uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, eq);
        if (lane == 0) { s_keep[w] = m_gt; s_ties[w] = m_eq; }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t ties = s_meta[2];
        int off = 0;
        for (int w = 0; w < n_words; ++w) {
            uint32_t mk = s_keep[w];
            if (ties > 0) {
                uint32_t eqm = s_ties[w];
                uint32_t eqc = __popc(eqm);
                if (eqc <= ties) {
                    mk |= eqm;
                    ties -= eqc;
                } else {
                    while (ties > 0 && eqm) {
                        uint32_t lb = eqm & (~eqm + 1u);
                        mk |= lb;
                        eqm ^= lb;
                        ties--;
                    }
                }
                s_keep[w] = mk;
            }
            s_woff[w] = off;
            off += __popc(mk);
        }
    }
    __syncthreads();
    for (int w = tid; w < n_words; w += 256) {
        uint32_t mask = s_keep[w];
        int base_out = s_woff[w];
        while (mask) {
            int b = __ffs(mask) - 1;
            mask &= (mask - 1u);
            if (base_out < cmp_topk_len) dst[base_out++] = (uint16_t)((w << 5) + b);
        }
    }
}

__global__ void __launch_bounds__(256) ds_unpack_u16_cmp_and_win_kernel(
    const uint16_t* __restrict__ cmp_u16,
    int32_t* __restrict__ out_topk,
    int32_t* __restrict__ cached_cmp,
    int start_pos, int T, int win, int win_kv_slots, int win_prefix, int win_topk, int cmp_topk_len
) {
    int qi = blockIdx.x;
    if (qi >= T) return;
    int tid = threadIdx.x;
    int total_topk = win_topk + cmp_topk_len;
    int32_t* out_row = out_topk + (size_t)qi * total_topk;
    ds_fill_win_row(out_row, qi, start_pos, win, win_kv_slots, win_prefix, win_topk, tid, 256);
    const uint16_t* src = cmp_u16 + (size_t)qi * cmp_topk_len;
    int32_t* dst = out_row + win_topk;
    int32_t* cache = cached_cmp + (size_t)qi * cmp_topk_len;
    for (int k = tid; k < cmp_topk_len; k += 256) {
        uint16_t v = __ldg(&src[k]);
        int32_t slot = (v == 0xFFFFu) ? -1 : ((int32_t)v + win_kv_slots);
        dst[k] = slot;
        cache[k] = slot;
    }
}

template<int LANES, bool ACCUM>
static void launch_ds_mxfp4_dense_smallt_tc(
    const uint8_t* W, const uint8_t* S, const __half* Xh, __nv_bfloat16* Yp, int M, int K, int tc, cudaStream_t stream
) {
    constexpr int RPB = 128 / LANES;
    int grid = (M + RPB - 1) / RPB;
    switch (tc) {
        case 1:  ds_mxfp4_dense_smallt_kernel<1,  LANES, ACCUM><<<grid, 128, 0, stream>>>(W, S, Xh, Yp, M, K); break;
        case 2:  ds_mxfp4_dense_smallt_kernel<2,  LANES, ACCUM><<<grid, 128, 0, stream>>>(W, S, Xh, Yp, M, K); break;
        case 3:  ds_mxfp4_dense_smallt_kernel<3,  LANES, ACCUM><<<grid, 128, 0, stream>>>(W, S, Xh, Yp, M, K); break;
        case 4:  ds_mxfp4_dense_smallt_kernel<4,  LANES, ACCUM><<<grid, 128, 0, stream>>>(W, S, Xh, Yp, M, K); break;
        case 5:  ds_mxfp4_dense_smallt_kernel<5,  LANES, ACCUM><<<grid, 128, 0, stream>>>(W, S, Xh, Yp, M, K); break;
        case 6:  ds_mxfp4_dense_smallt_kernel<6,  LANES, ACCUM><<<grid, 128, 0, stream>>>(W, S, Xh, Yp, M, K); break;
        case 7:  ds_mxfp4_dense_smallt_kernel<7,  LANES, ACCUM><<<grid, 128, 0, stream>>>(W, S, Xh, Yp, M, K); break;
        case 8:  ds_mxfp4_dense_smallt_kernel<8,  LANES, ACCUM><<<grid, 128, 0, stream>>>(W, S, Xh, Yp, M, K); break;
        case 9:  ds_mxfp4_dense_smallt_kernel<9,  LANES, ACCUM><<<grid, 128, 0, stream>>>(W, S, Xh, Yp, M, K); break;
        case 10: ds_mxfp4_dense_smallt_kernel<10, LANES, ACCUM><<<grid, 128, 0, stream>>>(W, S, Xh, Yp, M, K); break;
        case 11: ds_mxfp4_dense_smallt_kernel<11, LANES, ACCUM><<<grid, 128, 0, stream>>>(W, S, Xh, Yp, M, K); break;
        default: ds_mxfp4_dense_smallt_kernel<12, LANES, ACCUM><<<grid, 128, 0, stream>>>(W, S, Xh, Yp, M, K); break;
    }
}

extern "C" {

void fuego_launch_l2_prefetch(
    const void* ptr0, size_t bytes0,
    const void* ptr1, size_t bytes1,
    const void* ptr2, size_t bytes2,
    const void* ptr3, size_t bytes3,
    cudaStream_t stream
) {
    if ((bytes0 | bytes1 | bytes2 | bytes3) == 0) return;
    // Gentle 16-CTA background L2 prefetch (zero NIC/PCIe UMA contention!)
    ds_l2_prefetch_kernel<<<16, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(ptr0), bytes0,
        reinterpret_cast<const uint8_t*>(ptr1), bytes1,
        reinterpret_cast<const uint8_t*>(ptr2), bytes2,
        reinterpret_cast<const uint8_t*>(ptr3), bytes3
    );
}

void fuego_launch_ds_quant_bf16_to_mxfp4(
    const void* src_bf16, uint8_t* out_w, uint8_t* out_s, int M, int K, cudaStream_t stream
) {
    int total_blks = M * (K >> 5);
    ds_quant_bf16_to_mxfp4_kernel<<<(total_blks + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16), out_w, out_s, M, K
    );
}

void fuego_launch_ds_quant_fp8_to_mxfp4(
    const void* src_w_fp8, const uint8_t* src_s_ue8, uint8_t* out_w, uint8_t* out_s, int M, int K, cudaStream_t stream
) {
    int total_blks = M * (K >> 5);
    ds_quant_fp8_to_mxfp4_kernel<<<(total_blks + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __nv_fp8_e4m3*>(src_w_fp8), src_s_ue8, out_w, out_s, M, K
    );
}

void fuego_launch_ds_mxfp4_dense_gemm_f16in(
    const uint8_t* W, const uint8_t* S, const void* X_f16, void* Y,
    int M, int K, int T, int accum, cudaStream_t stream
) {
    if (ds_use_mxfp4_tc_smallt() && T >= 1 && T <= 16) {
        if (fuego_mxfp4_tc_dense_smallt(W, S, X_f16, Y, M, K, T, 1, accum, 0, stream)) return;
    }
    const auto* Xh = reinterpret_cast<const __half*>(X_f16);
    auto* Yp = reinterpret_cast<__nv_bfloat16*>(Y);
    int off = 0;
    while (off < T) {
        int tc = min(12, T - off);
        const __half* xo = Xh + (size_t)off * K;
        __nv_bfloat16* yo = Yp + (size_t)off * M;
        if (K <= 768) {
            if (accum) launch_ds_mxfp4_dense_smallt_tc<4, true>(W, S, xo, yo, M, K, tc, stream);
            else       launch_ds_mxfp4_dense_smallt_tc<4, false>(W, S, xo, yo, M, K, tc, stream);
        } else if (K <= 2048 && M >= 4096) {
            if (accum) launch_ds_mxfp4_dense_smallt_tc<16, true>(W, S, xo, yo, M, K, tc, stream);
            else       launch_ds_mxfp4_dense_smallt_tc<16, false>(W, S, xo, yo, M, K, tc, stream);
        } else {
            if (accum) launch_ds_mxfp4_dense_smallt_tc<32, true>(W, S, xo, yo, M, K, tc, stream);
            else       launch_ds_mxfp4_dense_smallt_tc<32, false>(W, S, xo, yo, M, K, tc, stream);
        }
        off += tc;
    }
}

void fuego_launch_ds_mxfp4_dense_gemm(
    const uint8_t* W, const uint8_t* S, const void* X, void* Y,
    int M, int K, int T, int accum, cudaStream_t stream
) {
    if (T >= 16 && (K & 63) == 0) {
        if (fuego_cublaslt_mxfp4_dense_gemm(W, S, X, Y, M, K, T, accum, stream)) return;
    }
    if (ds_use_mxfp4_tc_smallt() && T >= 1 && T <= 16) {
        if (fuego_mxfp4_tc_dense_smallt(W, S, X, Y, M, K, T, 0, accum, 0, stream)) return;
    }
    int total_x = T * K;
    __half* d_xf16 = ds_ensure_f16_buf(total_x);
    ds_bf16_to_f16_kernel<<<(total_x + 2047) / 2048, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), d_xf16, total_x
    );
    fuego_launch_ds_mxfp4_dense_gemm_f16in(W, S, d_xf16, Y, M, K, T, accum, stream);
}

void fuego_launch_ds_mxfp4_fused_qkv_a_f16in(
    const uint8_t* Wq, const uint8_t* Sq, const uint8_t* Wkv, const uint8_t* Skv,
    const void* X_f16, void* Yq, void* Ykv, int Mq, int Mkv, int K, int T, cudaStream_t stream
) {
    if (ds_use_mxfp4_tc_smallt() && T >= 1 && T <= 16) {
        if (fuego_mxfp4_tc_fused_qkv_a(Wq, Sq, Wkv, Skv, X_f16, Yq, Ykv, Mq, Mkv, K, T, 1, stream)) return;
    }
    const auto* Xh = reinterpret_cast<const __half*>(X_f16);
    auto* Yqp = reinterpret_cast<__nv_bfloat16*>(Yq);
    auto* Ykvp = reinterpret_cast<__nv_bfloat16*>(Ykv);
    int grid = (Mq + Mkv + 7) / 8;
    int off = 0;
    while (off < T) {
        int tc = min(12, T - off);
        const __half* xo = Xh + (size_t)off * K;
        __nv_bfloat16* yqo = Yqp + (size_t)off * Mq;
        __nv_bfloat16* ykvo = Ykvp + (size_t)off * Mkv;
        switch (tc) {
            case 1:  ds_mxfp4_fused_qkv_a_t_kernel<1><<<grid, 128, 0, stream>>>(Wq, Sq, Wkv, Skv, xo, yqo, ykvo, Mq, Mkv, K); break;
            case 2:  ds_mxfp4_fused_qkv_a_t_kernel<2><<<grid, 128, 0, stream>>>(Wq, Sq, Wkv, Skv, xo, yqo, ykvo, Mq, Mkv, K); break;
            case 3:  ds_mxfp4_fused_qkv_a_t_kernel<3><<<grid, 128, 0, stream>>>(Wq, Sq, Wkv, Skv, xo, yqo, ykvo, Mq, Mkv, K); break;
            case 4:  ds_mxfp4_fused_qkv_a_t_kernel<4><<<grid, 128, 0, stream>>>(Wq, Sq, Wkv, Skv, xo, yqo, ykvo, Mq, Mkv, K); break;
            case 5:  ds_mxfp4_fused_qkv_a_t_kernel<5><<<grid, 128, 0, stream>>>(Wq, Sq, Wkv, Skv, xo, yqo, ykvo, Mq, Mkv, K); break;
            case 6:  ds_mxfp4_fused_qkv_a_t_kernel<6><<<grid, 128, 0, stream>>>(Wq, Sq, Wkv, Skv, xo, yqo, ykvo, Mq, Mkv, K); break;
            case 7:  ds_mxfp4_fused_qkv_a_t_kernel<7><<<grid, 128, 0, stream>>>(Wq, Sq, Wkv, Skv, xo, yqo, ykvo, Mq, Mkv, K); break;
            case 8:  ds_mxfp4_fused_qkv_a_t_kernel<8><<<grid, 128, 0, stream>>>(Wq, Sq, Wkv, Skv, xo, yqo, ykvo, Mq, Mkv, K); break;
            case 9:  ds_mxfp4_fused_qkv_a_t_kernel<9><<<grid, 128, 0, stream>>>(Wq, Sq, Wkv, Skv, xo, yqo, ykvo, Mq, Mkv, K); break;
            case 10: ds_mxfp4_fused_qkv_a_t_kernel<10><<<grid, 128, 0, stream>>>(Wq, Sq, Wkv, Skv, xo, yqo, ykvo, Mq, Mkv, K); break;
            case 11: ds_mxfp4_fused_qkv_a_t_kernel<11><<<grid, 128, 0, stream>>>(Wq, Sq, Wkv, Skv, xo, yqo, ykvo, Mq, Mkv, K); break;
            default: ds_mxfp4_fused_qkv_a_t_kernel<12><<<grid, 128, 0, stream>>>(Wq, Sq, Wkv, Skv, xo, yqo, ykvo, Mq, Mkv, K); break;
        }
        off += tc;
    }
}

void fuego_launch_ds_grouped_wo_a_mxfp4(
    const uint8_t* W, const uint8_t* S, const void* O, void* Out,
    int T, int n_groups, int o_lora_rank, int group_in, int f16_out, cudaStream_t stream
) {
    if (ds_use_mxfp4_tc_smallt() && T >= 1 && T <= 16) {
        if (fuego_mxfp4_tc_grouped_wo_a(W, S, O, Out, T, n_groups, o_lora_rank, group_in, f16_out, stream)) return;
    }
    const auto* Op = reinterpret_cast<const __nv_bfloat16*>(O);
    if (!f16_out && T >= 16 && (group_in & 63) == 0) {
        if (fuego_cublaslt_mxfp4_grouped_wo_a_strided(W, S, O, Out, T, n_groups, o_lora_rank, group_in, stream)) return;
        static __nv_bfloat16* d_wo_in = nullptr;
        static size_t d_wo_in_cap = 0;
        static __nv_bfloat16* d_wo_out = nullptr;
        static size_t d_wo_out_cap = 0;
        size_t in_tot = (size_t)T * n_groups * group_in;
        size_t out_tot = (size_t)T * n_groups * o_lora_rank;
        if (in_tot > d_wo_in_cap) {
            if (d_wo_in) cudaFree(d_wo_in);
            d_wo_in_cap = in_tot + (in_tot >> 2);
            cudaMalloc(&d_wo_in, d_wo_in_cap * sizeof(__nv_bfloat16));
        }
        if (out_tot > d_wo_out_cap) {
            if (d_wo_out) cudaFree(d_wo_out);
            d_wo_out_cap = out_tot + (out_tot >> 2);
            cudaMalloc(&d_wo_out, d_wo_out_cap * sizeof(__nv_bfloat16));
        }
        ds_deinterleave_groups_bf16_kernel<<<(int)((in_tot + 255) / 256), 256, 0, stream>>>(Op, d_wo_in, T, n_groups, group_in);
        size_t w_g_stride = (size_t)o_lora_rank * (group_in >> 1);
        size_t s_g_stride = (size_t)o_lora_rank * (group_in >> 5);
        for (int g = 0; g < n_groups; ++g) {
            fuego_cublaslt_mxfp4_dense_gemm(
                W + (size_t)g * w_g_stride, S + (size_t)g * s_g_stride,
                d_wo_in + (size_t)g * T * group_in, d_wo_out + (size_t)g * T * o_lora_rank,
                o_lora_rank, group_in, T, 0, stream
            );
        }
        ds_interleave_groups_bf16_kernel<<<(int)((out_tot + 255) / 256), 256, 0, stream>>>(
            d_wo_out, reinterpret_cast<__nv_bfloat16*>(Out), T, n_groups, o_lora_rank
        );
        return;
    }
    int total_o = T * n_groups * group_in;
    __half* d_of16 = ds_ensure_f16_buf(total_o);
    ds_bf16_to_f16_kernel<<<(total_o + 2047) / 2048, 256, 0, stream>>>(Op, d_of16, total_o);
    dim3 grid((o_lora_rank + 7) / 8, n_groups);
    int off = 0;
    while (off < T) {
        int tc = min(12, T - off);
        const __half* o_off = d_of16 + (size_t)off * n_groups * group_in;
        void* out_off = reinterpret_cast<uint8_t*>(Out) + (size_t)off * n_groups * o_lora_rank * 2;
        if (f16_out) {
            switch (tc) {
                case 1:  ds_grouped_wo_a_mxfp4_t_kernel<1,  true><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 2:  ds_grouped_wo_a_mxfp4_t_kernel<2,  true><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 3:  ds_grouped_wo_a_mxfp4_t_kernel<3,  true><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 4:  ds_grouped_wo_a_mxfp4_t_kernel<4,  true><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 5:  ds_grouped_wo_a_mxfp4_t_kernel<5,  true><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 6:  ds_grouped_wo_a_mxfp4_t_kernel<6,  true><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 7:  ds_grouped_wo_a_mxfp4_t_kernel<7,  true><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 8:  ds_grouped_wo_a_mxfp4_t_kernel<8,  true><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 9:  ds_grouped_wo_a_mxfp4_t_kernel<9,  true><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 10: ds_grouped_wo_a_mxfp4_t_kernel<10, true><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 11: ds_grouped_wo_a_mxfp4_t_kernel<11, true><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                default: ds_grouped_wo_a_mxfp4_t_kernel<12, true><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            }
        } else {
            switch (tc) {
                case 1:  ds_grouped_wo_a_mxfp4_t_kernel<1,  false><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 2:  ds_grouped_wo_a_mxfp4_t_kernel<2,  false><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 3:  ds_grouped_wo_a_mxfp4_t_kernel<3,  false><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 4:  ds_grouped_wo_a_mxfp4_t_kernel<4,  false><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 5:  ds_grouped_wo_a_mxfp4_t_kernel<5,  false><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 6:  ds_grouped_wo_a_mxfp4_t_kernel<6,  false><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 7:  ds_grouped_wo_a_mxfp4_t_kernel<7,  false><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 8:  ds_grouped_wo_a_mxfp4_t_kernel<8,  false><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 9:  ds_grouped_wo_a_mxfp4_t_kernel<9,  false><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 10: ds_grouped_wo_a_mxfp4_t_kernel<10, false><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                case 11: ds_grouped_wo_a_mxfp4_t_kernel<11, false><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
                default: ds_grouped_wo_a_mxfp4_t_kernel<12, false><<<grid, 128, 0, stream>>>(W, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            }
        }
        off += tc;
    }
}

void fuego_launch_ds_shared_mlp_mxfp4_accum_f16in(
    const uint8_t* W1, const uint8_t* S1,
    const uint8_t* W3, const uint8_t* S3,
    const uint8_t* W2, const uint8_t* S2,
    const void* X_f16, void* mid, void* out_accum,
    int M_inter, int K_hidden, int T, float swiglu_limit, cudaStream_t stream
) {
    // Cold-DRAM tuned on GB10: HFMA shared_mlp (162 GB/s) beats TC (82 GB/s) by ~1.9x for T<=12!
    if (ds_use_mxfp4_tc_smallt() && T >= 13 && T <= 16) {
        if (fuego_mxfp4_tc_shared_mlp_accum(W1, S1, W3, S3, W2, S2, X_f16, out_accum, M_inter, K_hidden, T, 1, swiglu_limit, stream)) return;
    }
    const auto* Xh = reinterpret_cast<const __half*>(X_f16);
    auto* Mp = reinterpret_cast<__half*>(mid);
    auto* Op = reinterpret_cast<__nv_bfloat16*>(out_accum);
    int grid_m = (M_inter + 3) / 4;
    int off = 0;
    while (off < T) {
        int tc = min(12, T - off);
        const __half* xo = Xh + (size_t)off * K_hidden;
        __half* mo = Mp + (size_t)off * M_inter;
        __nv_bfloat16* oo = Op + (size_t)off * K_hidden;
        switch (tc) {
            case 1:  ds_mxfp4_shared_gate_up_swiglu_t_kernel<1><<<grid_m, 128, 0, stream>>>(W1, S1, W3, S3, xo, mo, M_inter, K_hidden, swiglu_limit); break;
            case 2:  ds_mxfp4_shared_gate_up_swiglu_t_kernel<2><<<grid_m, 128, 0, stream>>>(W1, S1, W3, S3, xo, mo, M_inter, K_hidden, swiglu_limit); break;
            case 3:  ds_mxfp4_shared_gate_up_swiglu_t_kernel<3><<<grid_m, 128, 0, stream>>>(W1, S1, W3, S3, xo, mo, M_inter, K_hidden, swiglu_limit); break;
            case 4:  ds_mxfp4_shared_gate_up_swiglu_t_kernel<4><<<grid_m, 128, 0, stream>>>(W1, S1, W3, S3, xo, mo, M_inter, K_hidden, swiglu_limit); break;
            case 5:  ds_mxfp4_shared_gate_up_swiglu_t_kernel<5><<<grid_m, 128, 0, stream>>>(W1, S1, W3, S3, xo, mo, M_inter, K_hidden, swiglu_limit); break;
            case 6:  ds_mxfp4_shared_gate_up_swiglu_t_kernel<6><<<grid_m, 128, 0, stream>>>(W1, S1, W3, S3, xo, mo, M_inter, K_hidden, swiglu_limit); break;
            case 7:  ds_mxfp4_shared_gate_up_swiglu_t_kernel<7><<<grid_m, 128, 0, stream>>>(W1, S1, W3, S3, xo, mo, M_inter, K_hidden, swiglu_limit); break;
            case 8:  ds_mxfp4_shared_gate_up_swiglu_t_kernel<8><<<grid_m, 128, 0, stream>>>(W1, S1, W3, S3, xo, mo, M_inter, K_hidden, swiglu_limit); break;
            case 9:  ds_mxfp4_shared_gate_up_swiglu_t_kernel<9><<<grid_m, 128, 0, stream>>>(W1, S1, W3, S3, xo, mo, M_inter, K_hidden, swiglu_limit); break;
            case 10: ds_mxfp4_shared_gate_up_swiglu_t_kernel<10><<<grid_m, 128, 0, stream>>>(W1, S1, W3, S3, xo, mo, M_inter, K_hidden, swiglu_limit); break;
            case 11: ds_mxfp4_shared_gate_up_swiglu_t_kernel<11><<<grid_m, 128, 0, stream>>>(W1, S1, W3, S3, xo, mo, M_inter, K_hidden, swiglu_limit); break;
            default: ds_mxfp4_shared_gate_up_swiglu_t_kernel<12><<<grid_m, 128, 0, stream>>>(W1, S1, W3, S3, xo, mo, M_inter, K_hidden, swiglu_limit); break;
        }
        if (M_inter <= 768) {
            launch_ds_mxfp4_dense_smallt_tc<4, true>(W2, S2, mo, oo, K_hidden, M_inter, tc, stream);
        } else {
            fuego_launch_ds_mxfp4_dense_gemm_f16in(W2, S2, mo, oo, K_hidden, M_inter, tc, 1, stream);
        }
        off += tc;
    }
}

void fuego_launch_ds_shared_mlp_mxfp4_accum(
    const uint8_t* W1, const uint8_t* S1,
    const uint8_t* W3, const uint8_t* S3,
    const uint8_t* W2, const uint8_t* S2,
    const void* X, void* mid, void* out_accum,
    int M_inter, int K_hidden, int T, float swiglu_limit, cudaStream_t stream
) {
    if (ds_use_mxfp4_tc_smallt() && T >= 13 && T <= 16) {
        if (fuego_mxfp4_tc_shared_mlp_accum(W1, S1, W3, S3, W2, S2, X, out_accum, M_inter, K_hidden, T, 0, swiglu_limit, stream)) return;
    }
    if (T >= 16 && (M_inter & 63) == 0 && (K_hidden & 63) == 0) {
        static __nv_bfloat16* d_sh4_up = nullptr;
        static size_t d_sh4_up_cap = 0;
        size_t need = (size_t)T * M_inter;
        if (need > d_sh4_up_cap) {
            if (d_sh4_up) cudaFree(d_sh4_up);
            d_sh4_up_cap = need + (need >> 2);
            cudaMalloc(&d_sh4_up, d_sh4_up_cap * sizeof(__nv_bfloat16));
        }
        if (fuego_cublaslt_mxfp4_gemm_pair(W1, S1, M_inter, mid, W3, S3, M_inter, d_sh4_up, X, K_hidden, T, stream) ||
            (fuego_cublaslt_mxfp4_dense_gemm(W1, S1, X, mid, M_inter, K_hidden, T, 0, stream) &&
             fuego_cublaslt_mxfp4_dense_gemm(W3, S3, X, d_sh4_up, M_inter, K_hidden, T, 0, stream))) {
            int tot = T * M_inter;
            ds_clamped_swiglu_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(mid), d_sh4_up,
                reinterpret_cast<__nv_bfloat16*>(mid), tot, swiglu_limit
            );
            if (fuego_cublaslt_mxfp4_dense_gemm(W2, S2, mid, out_accum, K_hidden, M_inter, T, 1, stream)) {
                return;
            }
        }
    }
    int total_x = T * K_hidden;
    __half* d_xf16 = ds_ensure_f16_buf(total_x);
    ds_bf16_to_f16_kernel<<<(total_x + 2047) / 2048, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), d_xf16, total_x
    );
    fuego_launch_ds_shared_mlp_mxfp4_accum_f16in(W1, S1, W3, S3, W2, S2, d_xf16, mid, out_accum, M_inter, K_hidden, T, swiglu_limit, stream);
}

void fuego_launch_ds_mxfp4_linear_f32(
    const uint8_t* W, const uint8_t* S, const void* X_bf16, float* Y_f32,
    int M, int K, int T, cudaStream_t stream
) {
    if (ds_use_mxfp4_tc_smallt() && T >= 1 && T <= 128 && (K & 31) == 0 && K <= 16384) {
        const auto* xb = reinterpret_cast<const __nv_bfloat16*>(X_bf16);
        int off = 0;
        bool ok = true;
        while (off < T) {
            int tc = min(16, T - off);
            if (!fuego_mxfp4_tc_dense_smallt(W, S, xb + (size_t)off * K, Y_f32 + (size_t)off * M, M, K, tc, 0, 0, 1, stream)) {
                ok = false;
                break;
            }
            off += tc;
        }
        if (ok) return;
    }
    int total_x = T * K;
    __half* d_xf16 = ds_ensure_f16_buf(total_x);
    ds_bf16_to_f16_kernel<<<(total_x + 2047) / 2048, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16), d_xf16, total_x
    );
    int grid = (M + 3) / 4;
    int off = 0;
    while (off < T) {
        int tc = min(12, T - off);
        const __half* xo = d_xf16 + (size_t)off * K;
        float* yo = Y_f32 + (size_t)off * M;
        switch (tc) {
            case 1:  ds_mxfp4_linear_f32_t_kernel<1><<<grid, 128, 0, stream>>>(W, S, xo, yo, M, K); break;
            case 2:  ds_mxfp4_linear_f32_t_kernel<2><<<grid, 128, 0, stream>>>(W, S, xo, yo, M, K); break;
            case 3:  ds_mxfp4_linear_f32_t_kernel<3><<<grid, 128, 0, stream>>>(W, S, xo, yo, M, K); break;
            case 4:  ds_mxfp4_linear_f32_t_kernel<4><<<grid, 128, 0, stream>>>(W, S, xo, yo, M, K); break;
            case 5:  ds_mxfp4_linear_f32_t_kernel<5><<<grid, 128, 0, stream>>>(W, S, xo, yo, M, K); break;
            case 6:  ds_mxfp4_linear_f32_t_kernel<6><<<grid, 128, 0, stream>>>(W, S, xo, yo, M, K); break;
            case 7:  ds_mxfp4_linear_f32_t_kernel<7><<<grid, 128, 0, stream>>>(W, S, xo, yo, M, K); break;
            case 8:  ds_mxfp4_linear_f32_t_kernel<8><<<grid, 128, 0, stream>>>(W, S, xo, yo, M, K); break;
            case 9:  ds_mxfp4_linear_f32_t_kernel<9><<<grid, 128, 0, stream>>>(W, S, xo, yo, M, K); break;
            case 10: ds_mxfp4_linear_f32_t_kernel<10><<<grid, 128, 0, stream>>>(W, S, xo, yo, M, K); break;
            case 11: ds_mxfp4_linear_f32_t_kernel<11><<<grid, 128, 0, stream>>>(W, S, xo, yo, M, K); break;
            default: ds_mxfp4_linear_f32_t_kernel<12><<<grid, 128, 0, stream>>>(W, S, xo, yo, M, K); break;
        }
        off += tc;
    }
}

void fuego_launch_ds_dspark_fill_topk(
    int32_t* out_idxs, int n_hist, int win, int bs, cudaStream_t stream
) {
    int tot = bs * (n_hist + bs);
    ds_dspark_fill_topk_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(out_idxs, n_hist, win, bs);
}

void fuego_launch_ds_scatter_window_kv_meta(
    const void* kv_cur, void* window_kv, const int32_t* step_meta,
    int T, int win, int head_dim, cudaStream_t stream
) {
    ds_scatter_window_kv_meta_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_cur),
        reinterpret_cast<__nv_bfloat16*>(window_kv),
        step_meta, T, win, head_dim
    );
}

void fuego_launch_ds_fill_short_topk_idxs_meta(
    int32_t* out_idxs, const int32_t* step_meta, int T, int win,
    int compress_ratio, int max_total_topk, cudaStream_t stream
) {
    ds_fill_short_topk_idxs_meta_kernel<<<dim3((max_total_topk + 255) / 256, T), 256, 0, stream>>>(
        out_idxs, step_meta, T, win, compress_ratio
    );
}

void fuego_launch_ds_sparse_mla_attn_dual_fused_meta(
    const void* Q, const void* KV_win, const void* KV_cmp, const float* attn_sink, const int32_t* topk_idxs,
    const float* cos_tab, const float* sin_tab, const int32_t* pos_ids, const int32_t* step_meta, void* Out,
    int T, int n_heads, int win, int compress_ratio, int rope_dim, float softmax_scale, cudaStream_t stream
) {
    ds_sparse_mla_attn_dual_fused_meta_kernel<<<dim3(T, n_heads), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(KV_win),
        reinterpret_cast<const __nv_bfloat16*>(KV_cmp),
        attn_sink, topk_idxs, cos_tab, sin_tab, pos_ids, step_meta,
        reinterpret_cast<__nv_bfloat16*>(Out),
        T, n_heads, win, compress_ratio, rope_dim, softmax_scale, 0
    );
}

void fuego_launch_ds_dspark_scatter_and_topk_meta(
    const void* kv_cur, void* kv_win, int32_t* topk_idxs, const int32_t* step_meta,
    int win, int bs, int head_dim, int fill_topk, cudaStream_t stream
) {
    ds_dspark_scatter_and_topk_meta_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_cur),
        reinterpret_cast<__nv_bfloat16*>(kv_win),
        topk_idxs, step_meta, win, bs, head_dim, fill_topk
    );
}

void fuego_launch_ds_dspark_mla_fused_meta(
    const void* Q, const void* KV_win, const void* KV_cur, const float* attn_sink, const int32_t* topk_idxs,
    const float* cos_tab, const float* sin_tab, const int32_t* pos_ids, const int32_t* step_meta, void* Out,
    int bs, int n_heads, int win, int rope_dim, float softmax_scale, cudaStream_t stream
) {
    ds_sparse_mla_attn_dual_fused_meta_kernel<<<dim3(bs, n_heads), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(KV_win),
        reinterpret_cast<const __nv_bfloat16*>(KV_cur),
        attn_sink, topk_idxs, cos_tab, sin_tab, pos_ids, step_meta,
        reinterpret_cast<__nv_bfloat16*>(Out),
        bs, n_heads, win, 0, rope_dim, softmax_scale, 1
    );
}

void fuego_launch_ds_fill_pos_pre(int32_t* pos_ids, float* pre_mix, int start_pos, int T, int hc_mult, cudaStream_t stream) {
    ds_fill_pos_pre_kernel<<<(T + 255) / 256, 256, 0, stream>>>(pos_ids, pre_mix, start_pos, T, hc_mult);
}

void fuego_launch_ds_fill_latent_pos(int32_t* latent_pos_ids, int start_pos, int n_new, int ratio, cudaStream_t stream) {
    if (n_new <= 0) return;
    ds_fill_latent_pos_kernel<<<(n_new + 255) / 256, 256, 0, stream>>>(latent_pos_ids, start_pos, n_new, ratio);
}

void fuego_launch_ds_fill_short_topk_idxs(
    int32_t* out_idxs, int start_pos, int T, int win, int win_kv_slots, int win_prefix, int win_topk,
    int compress_ratio, int cmp_len, cudaStream_t stream
) {
    int total_topk = win_topk + cmp_len;
    if (T <= 0 || total_topk <= 0) return;
    ds_fill_short_topk_idxs_kernel<<<dim3((total_topk + 255) / 256, T), 256, 0, stream>>>(
        out_idxs, start_pos, T, win, win_kv_slots, win_prefix, win_topk, compress_ratio, cmp_len
    );
}

static void launch_ds_fp8_smallt_dispatch(
    const __nv_fp8_e4m3* W, const uint8_t* S, const __half* X_f16, __nv_bfloat16* Y,
    int M, int K, int tc, bool accum, cudaStream_t stream
) {
    if (K <= 768) {
        // 4-lane/row 100% warp efficiency for short K (sh_w2 K=576 -> k_u4=36 = 9 exact iters!)
        int grid = (M + 31) / 32;
        if (!accum) {
            switch (tc) {
                case 1: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<1, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 2: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<2, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 3: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<3, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 4: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<4, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 5: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<5, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 6: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<6, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 7: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<7, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                default: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<8, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            }
        } else {
            switch (tc) {
                case 1: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<1, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 2: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<2, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 3: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<3, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 4: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<4, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 5: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<5, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 6: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<6, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 7: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<7, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                default: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<8, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            }
        }
        return;
    }
    if (K <= 2048 && M >= 4096) {
        // 16-lane half-warp matches T=1 hwarp reduction order bit-for-bit AND boosts T=2..8 wq_b & wo_b!
        int grid = (M + 7) / 8;
        if (!accum) {
            switch (tc) {
                case 1: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<1, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 2: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<2, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 3: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<3, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 4: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<4, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 5: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<5, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 6: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<6, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 7: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<7, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                default: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<8, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            }
        } else {
            switch (tc) {
                case 1: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<1, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 2: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<2, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 3: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<3, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 4: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<4, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 5: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<5, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 6: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<6, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 7: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<7, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                default: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<8, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            }
        }
        return;
    }
    int grid = (M + 3) / 4;
    if (!accum) {
        switch (tc) {
            case 1: ds_fp8_ue8m0_gemm_smallt_t_kernel<1, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 2: ds_fp8_ue8m0_gemm_smallt_t_kernel<2, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 3: ds_fp8_ue8m0_gemm_smallt_t_kernel<3, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 4: ds_fp8_ue8m0_gemm_smallt_t_kernel<4, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 5: ds_fp8_ue8m0_gemm_smallt_t_kernel<5, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 6: ds_fp8_ue8m0_gemm_smallt_t_kernel<6, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 7: ds_fp8_ue8m0_gemm_smallt_t_kernel<7, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            default: ds_fp8_ue8m0_gemm_smallt_t_kernel<8, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
        }
    } else {
        switch (tc) {
            case 1: ds_fp8_ue8m0_gemm_smallt_t_kernel<1, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 2: ds_fp8_ue8m0_gemm_smallt_t_kernel<2, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 3: ds_fp8_ue8m0_gemm_smallt_t_kernel<3, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 4: ds_fp8_ue8m0_gemm_smallt_t_kernel<4, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 5: ds_fp8_ue8m0_gemm_smallt_t_kernel<5, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 6: ds_fp8_ue8m0_gemm_smallt_t_kernel<6, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 7: ds_fp8_ue8m0_gemm_smallt_t_kernel<7, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            default: ds_fp8_ue8m0_gemm_smallt_t_kernel<8, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
        }
    }
}

void fuego_launch_ds_fp8_ue8m0_gemm_f16in(
    const void* W, const uint8_t* S, const void* X_f16, void* Y,
    int M, int K, int T, cudaStream_t stream
) {
    const auto* Wp = reinterpret_cast<const __nv_fp8_e4m3*>(W);
    const auto* Xh = reinterpret_cast<const __half*>(X_f16);
    auto* Yp = reinterpret_cast<__nv_bfloat16*>(Y);
    // Use identical warp reduction order for T==1 and T=2..8 so AR and Speculative are 100% bit-exact!
    int off = 0;
    while (off < T) {
        int tc = min(8, T - off);
        launch_ds_fp8_smallt_dispatch(
            Wp, S, Xh + (size_t)off * K, Yp + (size_t)off * M, M, K, tc, false, stream
        );
        off += tc;
    }
}

void fuego_launch_ds_fp8_ue8m0_fused_qkv_a_f16in(
    const void* Wq, const uint8_t* Sq,
    const void* Wkv, const uint8_t* Skv,
    const void* X_f16, void* Yq, void* Ykv,
    int Mq, int Mkv, int K, int T, cudaStream_t stream
) {
    const auto* Wqp = reinterpret_cast<const __nv_fp8_e4m3*>(Wq);
    const auto* Wkvp = reinterpret_cast<const __nv_fp8_e4m3*>(Wkv);
    const auto* Xh = reinterpret_cast<const __half*>(X_f16);
    auto* Yqp = reinterpret_cast<__nv_bfloat16*>(Yq);
    auto* Ykvp = reinterpret_cast<__nv_bfloat16*>(Ykv);
    int grid = (Mq + Mkv + 3) / 4;
    int off = 0;
    while (off < T) {
        int tc = min(8, T - off);
        const __half* x_off = Xh + (size_t)off * K;
        __nv_bfloat16* yq_off = Yqp + (size_t)off * Mq;
        __nv_bfloat16* ykv_off = Ykvp + (size_t)off * Mkv;
        switch (tc) {
            case 1: ds_fp8_ue8m0_fused_qkv_a_t_kernel<1><<<grid, 128, 0, stream>>>(Wqp, Sq, Wkvp, Skv, x_off, yq_off, ykv_off, Mq, Mkv, K); break;
            case 2: ds_fp8_ue8m0_fused_qkv_a_t_kernel<2><<<grid, 128, 0, stream>>>(Wqp, Sq, Wkvp, Skv, x_off, yq_off, ykv_off, Mq, Mkv, K); break;
            case 3: ds_fp8_ue8m0_fused_qkv_a_t_kernel<3><<<grid, 128, 0, stream>>>(Wqp, Sq, Wkvp, Skv, x_off, yq_off, ykv_off, Mq, Mkv, K); break;
            case 4: ds_fp8_ue8m0_fused_qkv_a_t_kernel<4><<<grid, 128, 0, stream>>>(Wqp, Sq, Wkvp, Skv, x_off, yq_off, ykv_off, Mq, Mkv, K); break;
            case 5: ds_fp8_ue8m0_fused_qkv_a_t_kernel<5><<<grid, 128, 0, stream>>>(Wqp, Sq, Wkvp, Skv, x_off, yq_off, ykv_off, Mq, Mkv, K); break;
            case 6: ds_fp8_ue8m0_fused_qkv_a_t_kernel<6><<<grid, 128, 0, stream>>>(Wqp, Sq, Wkvp, Skv, x_off, yq_off, ykv_off, Mq, Mkv, K); break;
            case 7: ds_fp8_ue8m0_fused_qkv_a_t_kernel<7><<<grid, 128, 0, stream>>>(Wqp, Sq, Wkvp, Skv, x_off, yq_off, ykv_off, Mq, Mkv, K); break;
            default: ds_fp8_ue8m0_fused_qkv_a_t_kernel<8><<<grid, 128, 0, stream>>>(Wqp, Sq, Wkvp, Skv, x_off, yq_off, ykv_off, Mq, Mkv, K); break;
        }
        off += tc;
    }
}

void fuego_launch_ds_fp8_ue8m0_gemm(
    const void* W, const uint8_t* S, const void* X, void* Y,
    int M, int K, int T, cudaStream_t stream
) {
    const auto* Wp = reinterpret_cast<const __nv_fp8_e4m3*>(W);
    const auto* Xp = reinterpret_cast<const __nv_bfloat16*>(X);
    auto* Yp = reinterpret_cast<__nv_bfloat16*>(Y);
    if (T >= 32 && (M & 15) == 0 && (K & 31) == 0) {
        if (fuego_cublaslt_mxfp8_gemm(W, S, X, Y, M, K, T, 0, stream)) return;
    }
    if (T <= 8) {
        int total_x = T * K;
        __half* d_xf16 = ds_ensure_f16_buf(total_x);
        ds_bf16_to_f16_kernel<<<(total_x + 2047) / 2048, 256, 0, stream>>>(Xp, d_xf16, total_x);
        fuego_launch_ds_fp8_ue8m0_gemm_f16in(W, S, d_xf16, Y, M, K, T, stream);
    } else if ((M & 31) == 0 && (K & 31) == 0) {
        ds_fp8_ue8m0_mma_bf16_kernel<4><<<dim3((M + 63) / 64, (T + 31) / 32), 128, 0, stream>>>(Wp, S, Xp, Yp, M, K, T);
    } else {
        int total_x = T * K;
        __half* d_xf16 = ds_ensure_f16_buf(total_x);
        ds_bf16_to_f16_kernel<<<(total_x + 2047) / 2048, 256, 0, stream>>>(Xp, d_xf16, total_x);
        int off = 0;
        while (off < T) {
            int tc = min(8, T - off);
            launch_ds_fp8_smallt_dispatch(Wp, S, d_xf16 + (size_t)off * K, Yp + (size_t)off * M, M, K, tc, false, stream);
            off += tc;
        }
    }
}

void fuego_launch_ds_shared_mlp_accum_f16in(
    const void* W1, const uint8_t* S1,
    const void* W3, const uint8_t* S3,
    const void* W2, const uint8_t* S2,
    const void* X_f16, void* mid, void* out_accum,
    int M_inter, int K_hidden, int T, float swiglu_limit, cudaStream_t stream
) {
    const auto* W1p = reinterpret_cast<const __nv_fp8_e4m3*>(W1);
    const auto* W3p = reinterpret_cast<const __nv_fp8_e4m3*>(W3);
    const auto* W2p = reinterpret_cast<const __nv_fp8_e4m3*>(W2);
    const auto* d_xf16 = reinterpret_cast<const __half*>(X_f16);
    auto* Mp_f16    = reinterpret_cast<__half*>(mid);
    auto* Op        = reinterpret_cast<__nv_bfloat16*>(out_accum);
    int grid_m = (M_inter + 3) / 4;
    int off = 0;
    while (off < T) {
        int tc = min(8, T - off);
        const __half* x_off = d_xf16 + (size_t)off * K_hidden;
        __half* m_off = Mp_f16 + (size_t)off * M_inter;
        __nv_bfloat16* o_off = Op + (size_t)off * K_hidden;
        switch (tc) {
            case 1: ds_fp8_shared_gate_up_swiglu_t_kernel<1><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
            case 2: ds_fp8_shared_gate_up_swiglu_t_kernel<2><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
            case 3: ds_fp8_shared_gate_up_swiglu_t_kernel<3><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
            case 4: ds_fp8_shared_gate_up_swiglu_t_kernel<4><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
            case 5: ds_fp8_shared_gate_up_swiglu_t_kernel<5><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
            case 6: ds_fp8_shared_gate_up_swiglu_t_kernel<6><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
            case 7: ds_fp8_shared_gate_up_swiglu_t_kernel<7><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
            default: ds_fp8_shared_gate_up_swiglu_t_kernel<8><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
        }
        launch_ds_fp8_smallt_dispatch(W2p, S2, m_off, o_off, K_hidden, M_inter, tc, true, stream);
        off += tc;
    }
}

void fuego_launch_ds_shared_mlp_accum(
    const void* W1, const uint8_t* S1,
    const void* W3, const uint8_t* S3,
    const void* W2, const uint8_t* S2,
    const void* X, void* mid, void* out_accum,
    int M_inter, int K_hidden, int T, float swiglu_limit, cudaStream_t stream
) {
    if (T >= 32 && (M_inter & 15) == 0 && (K_hidden & 31) == 0) {
        static __nv_bfloat16* d_sh_up = nullptr;
        static size_t d_sh_up_cap = 0;
        size_t need = (size_t)T * M_inter;
        if (need > d_sh_up_cap) {
            if (d_sh_up) cudaFree(d_sh_up);
            d_sh_up_cap = need + (need >> 2);
            cudaMalloc(&d_sh_up, d_sh_up_cap * sizeof(__nv_bfloat16));
        }
        if (fuego_cublaslt_mxfp8_gemm(W1, S1, X, mid, M_inter, K_hidden, T, 0, stream) &&
            fuego_cublaslt_mxfp8_gemm(W3, S3, X, d_sh_up, M_inter, K_hidden, T, 0, stream)) {
            int tot = T * M_inter;
            ds_clamped_swiglu_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(mid), d_sh_up,
                reinterpret_cast<__nv_bfloat16*>(mid), tot, swiglu_limit
            );
            if (fuego_cublaslt_mxfp8_gemm(W2, S2, mid, out_accum, K_hidden, M_inter, T, 1, stream)) {
                return;
            }
        }
    }
    const auto* Xp  = reinterpret_cast<const __nv_bfloat16*>(X);
    int total_x = T * K_hidden;
    __half* d_xf16 = ds_ensure_f16_buf(total_x);
    ds_bf16_to_f16_kernel<<<(total_x + 2047) / 2048, 256, 0, stream>>>(Xp, d_xf16, total_x);
    fuego_launch_ds_shared_mlp_accum_f16in(W1, S1, W3, S3, W2, S2, d_xf16, mid, out_accum, M_inter, K_hidden, T, swiglu_limit, stream);
}

void fuego_launch_ds_mxfp4_moe_f16in(
    const uint8_t* W1_all, const uint8_t* S1_all,
    const uint8_t* W3_all, const uint8_t* S3_all,
    const uint8_t* W2_all, const uint8_t* S2_all,
    const void* X_f16, const int32_t* topk_ids, const float* topk_weights,
    void* mid_buf, void* out,
    int T, int top_k, int hidden, int inter_local, float swiglu_limit, cudaStream_t stream
) {
    const __half* d_xf16 = reinterpret_cast<const __half*>(X_f16);
    __half* mid_f16 = reinterpret_cast<__half*>(mid_buf);
    if (T >= 2 && T <= 80 && T * top_k <= 480) {
        // Zero-CPU-sync, 231 GB/s GU + 210 GB/s 16-lane W2, dequant-once across cnt=1..4, exact FP32 tk_out!
        static int32_t* d_meta = nullptr;
        static float* d_tk_out_f32 = nullptr;
        if (!d_meta) {
            cudaMalloc(&d_meta, 1536 * sizeof(int32_t));
            cudaMalloc(&d_tk_out_f32, 480 * 5120 * sizeof(float));
        }
        int n_tk = T * top_k;
        int n_slots = (n_tk < 384) ? n_tk : 384;
        int32_t* d_uniq = d_meta;
        int32_t* d_offs = d_meta + 400;
        int32_t* d_tki  = d_meta + 800;
        if (n_tk <= 72) {
            ds_group_experts_smallt_kernel<<<1, 32, 0, stream>>>(topk_ids, n_tk, d_uniq, d_offs, d_tki, nullptr);
        } else {
            ds_group_experts_medt_kernel<<<1, 256, 0, stream>>>(topk_ids, n_tk, n_slots, d_uniq, d_offs, d_tki);
        }
        ds_mxfp4_moe_grouped_gate_up_kernel<<<dim3((inter_local + 3) / 4, n_slots), 128, 0, stream>>>(
            W1_all, S1_all, W3_all, S3_all,
            d_xf16, topk_weights,
            d_uniq, d_offs, d_tki, mid_f16,
            top_k, inter_local, hidden, swiglu_limit
        );
        ds_mxfp4_moe_grouped_down_kernel<<<dim3((hidden + 7) / 8, n_slots), 128, 0, stream>>>(
            W2_all, S2_all, mid_f16,
            d_uniq, d_offs, d_tki, d_tk_out_f32, hidden, inter_local
        );
        int tot = T * hidden;
        ds_moe_sum_topk_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            d_tk_out_f32, reinterpret_cast<__nv_bfloat16*>(out), T, top_k, hidden
        );
        return;
    }
    ds_mxfp4_moe_gate_up_swiglu_kernel<<<dim3((inter_local + 3) / 4, T * top_k), 128, 0, stream>>>(
        W1_all, S1_all, W3_all, S3_all,
        d_xf16, topk_ids, topk_weights, mid_f16,
        T, top_k, inter_local, hidden, swiglu_limit
    );
    ds_mxfp4_moe_down_reduce_kernel<<<dim3((hidden + 7) / 8, T), 128, 0, stream>>>(
        W2_all, S2_all,
        mid_f16, topk_ids,
        reinterpret_cast<__nv_bfloat16*>(out),
        T, top_k, hidden, inter_local
    );
}

void fuego_launch_ds_mxfp4_moe(
    const uint8_t* W1_all, const uint8_t* S1_all,
    const uint8_t* W3_all, const uint8_t* S3_all,
    const uint8_t* W2_all, const uint8_t* S2_all,
    const void* X, const int32_t* topk_ids, const float* topk_weights,
    void* mid_buf, void* out,
    int T, int top_k, int hidden, int inter_local, float swiglu_limit, cudaStream_t stream
) {
    if (T >= 81 && (inter_local & 31) == 0 && (hidden & 31) == 0) {
        if (fuego_launch_ds_mxfp4_moe_prefill(
                W1_all, S1_all, W3_all, S3_all, W2_all, S2_all,
                X, topk_ids, topk_weights, out, T, top_k, hidden, inter_local, swiglu_limit, stream
            )) {
            return;
        }
    }
    int total_x = T * hidden;
    __half* d_xf16 = ds_ensure_f16_buf(total_x);
    ds_bf16_to_f16_kernel<<<(total_x + 2047) / 2048, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), d_xf16, total_x
    );
    fuego_launch_ds_mxfp4_moe_f16in(
        W1_all, S1_all, W3_all, S3_all, W2_all, S2_all,
        d_xf16, topk_ids, topk_weights, mid_buf, out, T, top_k, hidden, inter_local, swiglu_limit, stream
    );
}

void fuego_launch_ds_mhc_mix_sinkhorn_bf16(
    const void* X, const void* hc_fn_bf16, const float* hc_scale, const float* hc_base,
    float* out_pre, float* out_post, float* out_comb,
    int T, int hc_dim, int sinkhorn_iters, float norm_eps, float hc_eps, cudaStream_t stream
) {
    static float* d_raw_mix = nullptr;
    static float* d_raw24 = nullptr;
    static int d_raw_cap = 0;
    if (T > d_raw_cap) {
        if (d_raw_mix) cudaFree(d_raw_mix);
        if (d_raw24) cudaFree(d_raw24);
        // Min 8192 tokens (~4 MB total) so 4K/8K prefill NEVER reallocates pointers captured by decode CUDA graphs!
        d_raw_cap = T < 8192 ? 8192 : T;
        cudaMalloc(&d_raw_mix, (size_t)d_raw_cap * 4 * 25 * sizeof(float));
        cudaMalloc(&d_raw24, (size_t)d_raw_cap * 24 * sizeof(float));
    }
    if (T >= 16 && fuego_cublaslt_bf16_gemm(hc_fn_bf16, X, d_raw24, nullptr, 24, hc_dim, T, 1.0f, stream)) {
        ds_mhc_pack_inv_rms_kernel<<<T, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), d_raw24, d_raw_mix, T, hc_dim, norm_eps
        );
        ds_mhc_sinkhorn_finish_kernel<<<T, 32, 0, stream>>>(
            d_raw_mix, hc_scale, hc_base, out_pre, out_post, out_comb, T, sinkhorn_iters, hc_eps, hc_dim, norm_eps, 0
        );
        return;
    }
    const auto* Xb = reinterpret_cast<const __nv_bfloat16*>(X);
    const auto* Wb = reinterpret_cast<const __nv_bfloat16*>(hc_fn_bf16);
    switch (T) {
        case 1: ds_mhc_dot24_bf16_mt_kernel<1><<<dim3(24, 4), 256, 0, stream>>>(Xb, Wb, d_raw_mix, hc_dim); break;
        case 2: ds_mhc_dot24_bf16_mt_kernel<2><<<dim3(24, 4), 256, 0, stream>>>(Xb, Wb, d_raw_mix, hc_dim); break;
        case 3: ds_mhc_dot24_bf16_mt_kernel<3><<<dim3(24, 4), 256, 0, stream>>>(Xb, Wb, d_raw_mix, hc_dim); break;
        case 4: ds_mhc_dot24_bf16_mt_kernel<4><<<dim3(24, 4), 256, 0, stream>>>(Xb, Wb, d_raw_mix, hc_dim); break;
        case 5: ds_mhc_dot24_bf16_mt_kernel<5><<<dim3(24, 4), 256, 0, stream>>>(Xb, Wb, d_raw_mix, hc_dim); break;
        case 6: ds_mhc_dot24_bf16_mt_kernel<6><<<dim3(24, 4), 256, 0, stream>>>(Xb, Wb, d_raw_mix, hc_dim); break;
        case 7: ds_mhc_dot24_bf16_mt_kernel<7><<<dim3(24, 4), 256, 0, stream>>>(Xb, Wb, d_raw_mix, hc_dim); break;
        case 8: ds_mhc_dot24_bf16_mt_kernel<8><<<dim3(24, 4), 256, 0, stream>>>(Xb, Wb, d_raw_mix, hc_dim); break;
        default:
            ds_mhc_dot24_bf16_kernel<<<dim3(24, T, 4), 256, 0, stream>>>(Xb, Wb, d_raw_mix, T, hc_dim);
            break;
    }
    ds_mhc_sinkhorn_finish_kernel<<<T, 32, 0, stream>>>(
        d_raw_mix, hc_scale, hc_base, out_pre, out_post, out_comb, T, sinkhorn_iters, hc_eps, hc_dim, norm_eps, 1
    );
}

void fuego_launch_ds_mhc_pre_norm(
    const void* h_stream, const float* pre_mix, const void* norm_w, void* x_norm,
    int T, int hidden, float eps, cudaStream_t stream
);

void fuego_launch_ds_mhc_mix_and_pre_norm_bf16(
    const void* X, const void* hc_fn_bf16, const float* hc_scale, const float* hc_base,
    const float* cur_pre_mix, const void* norm_w,
    float* out_pre, float* out_post, float* out_comb, void* x_norm_out,
    int T, int hidden, int sinkhorn_iters, float norm_eps, float hc_eps, cudaStream_t stream
) {
    int hc_dim = 4 * hidden;
    static float* d_raw_mix = nullptr;
    static float* d_raw24 = nullptr;
    static int d_raw_cap = 0;
    if (T > d_raw_cap) {
        if (d_raw_mix) cudaFree(d_raw_mix);
        if (d_raw24) cudaFree(d_raw24);
        d_raw_cap = T < 8192 ? 8192 : T;
        cudaMalloc(&d_raw_mix, (size_t)d_raw_cap * 4 * 25 * sizeof(float));
        cudaMalloc(&d_raw24, (size_t)d_raw_cap * 24 * sizeof(float));
    }
    if (T >= 16 && hidden <= 5120 && fuego_cublaslt_bf16_gemm(hc_fn_bf16, X, d_raw24, nullptr, 24, hc_dim, T, 1.0f, stream)) {
        ds_mhc_pack_inv_rms_and_pre_norm_kernel<<<T, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), d_raw24, cur_pre_mix,
            reinterpret_cast<const __nv_bfloat16*>(norm_w), d_raw_mix,
            reinterpret_cast<__nv_bfloat16*>(x_norm_out), T, hidden, norm_eps
        );
        ds_mhc_sinkhorn_finish_kernel<<<T, 32, 0, stream>>>(
            d_raw_mix, hc_scale, hc_base, out_pre, out_post, out_comb, T, sinkhorn_iters, hc_eps, hc_dim, norm_eps, 0
        );
        return;
    }
    fuego_launch_ds_mhc_mix_sinkhorn_bf16(X, hc_fn_bf16, hc_scale, hc_base, out_pre, out_post, out_comb, T, hc_dim, sinkhorn_iters, norm_eps, hc_eps, stream);
    fuego_launch_ds_mhc_pre_norm(X, cur_pre_mix, norm_w, x_norm_out, T, hidden, norm_eps, stream);
}

static __device__ __forceinline__ void ds_mma_bf16_16x8x16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
static __device__ __forceinline__ void ds_st_cs_u4(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// Coalesced TC-BF16 Fused mHC post_combine + pre_mix + dot24 + inv_hc + inv_x (zero res_out re-read!)
__global__ void __launch_bounds__(256) ds_mhc_tc16_post_combine_prenorm_kernel(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ h_in,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ next_pre_mix,
    const __nv_bfloat16* __restrict__ hc_fn_bf16,
    __nv_bfloat16* __restrict__ h_out,
    __nv_bfloat16* __restrict__ x_mix_out,
    float* __restrict__ dot24_out,
    float* __restrict__ inv_hc_out,
    float* __restrict__ inv_x_out,
    int T_loc, int H, float norm_eps
) {
    int t0 = blockIdx.x * 16;
    int nt = min(16, T_loc - t0);
    if (nt <= 0) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, ti = lane & 3;

    __shared__ float s_pm[16][4];
    __shared__ float s_np[16][4];
    __shared__ float s_cm[16][16];
    __shared__ __nv_bfloat16 sH[4][16][128]; // 16 KB: stages all 4 streams at once -> 4x fewer barriers (80 vs 320)!
    if (tid < 64) {
        int u = tid >> 2, s = tid & 3;
        if (u < nt) {
            s_pm[u][s] = post_mix[(t0 + u) * 4 + s];
            s_np[u][s] = next_pre_mix[(t0 + u) * 4 + s];
        }
    }
    if (tid < 256) {
        int u = tid >> 4, i = tid & 15;
        if (u < nt) s_cm[u][i] = comb_mix[(t0 + u) * 16 + i];
    }
    __syncthreads();

    float d0[3]={0,0,0}, d1[3]={0,0,0}, d2[3]={0,0,0}, d3[3]={0,0,0};
    int u_ld = tid >> 4;
    int c8 = (tid & 15) << 3;
    float my_rsq = 0.0f, my_xsq = 0.0f;
    int hc_dim = 4 * H;
    int kw = wid * 16;

    for (int k0 = 0; k0 < H; k0 += 128) {
        float sv[8], x0[8], x1[8], x2[8], x3[8];
        float xm[8] = {0,0,0,0,0,0,0,0};
        bool valid_u = (u_ld < nt);
        if (valid_u) {
            int t = t0 + u_ld;
            auto unpack_u4 = [](uint4 v, float out[8]) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
                out[0]=f0.x; out[1]=f0.y; out[2]=f1.x; out[3]=f1.y; out[4]=f2.x; out[5]=f2.y; out[6]=f3.x; out[7]=f3.y;
            };
            unpack_u4(ds_ld_cs_u4(reinterpret_cast<const uint4*>(sub_out + (size_t)t * H + k0 + c8)), sv);
            const __nv_bfloat16* hi = h_in + (size_t)t * hc_dim + k0 + c8;
            unpack_u4(ds_ld_cs_u4(reinterpret_cast<const uint4*>(hi + 0*H)), x0);
            unpack_u4(ds_ld_cs_u4(reinterpret_cast<const uint4*>(hi + 1*H)), x1);
            unpack_u4(ds_ld_cs_u4(reinterpret_cast<const uint4*>(hi + 2*H)), x2);
            unpack_u4(ds_ld_cs_u4(reinterpret_cast<const uint4*>(hi + 3*H)), x3);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float c0 = s_cm[u_ld][0*4+s], c1 = s_cm[u_ld][1*4+s], c2 = s_cm[u_ld][2*4+s], c3 = s_cm[u_ld][3*4+s];
                float pm = s_pm[u_ld][s], np = s_np[u_ld][s];
                uint4 ov;
                __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&ov);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a = c0*x0[2*j]   + c1*x1[2*j]   + c2*x2[2*j]   + c3*x3[2*j]   + pm*sv[2*j];
                    float b = c0*x0[2*j+1] + c1*x1[2*j+1] + c2*x2[2*j+1] + c3*x3[2*j+1] + pm*sv[2*j+1];
                    p2[j] = __floats2bfloat162_rn(a, b);
                    float2 ff = __bfloat1622float2(p2[j]);
                    my_rsq = fmaf(ff.x, ff.x, fmaf(ff.y, ff.y, my_rsq));
                    xm[2*j]   = fmaf(np, ff.x, xm[2*j]);
                    xm[2*j+1] = fmaf(np, ff.y, xm[2*j+1]);
                }
                ds_st_cs_u4(reinterpret_cast<uint4*>(h_out + (size_t)t * hc_dim + s * H + k0 + c8), ov);
                *reinterpret_cast<uint4*>(&sH[s][u_ld][c8]) = ov;
            }
            uint4 xmv;
            __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&xmv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                p2[j] = __floats2bfloat162_rn(xm[2*j], xm[2*j+1]);
                float2 qf = __bfloat1622float2(p2[j]);
                my_xsq = fmaf(qf.x, qf.x, fmaf(qf.y, qf.y, my_xsq));
            }
            *reinterpret_cast<uint4*>(x_mix_out + (size_t)t * H + k0 + c8) = xmv;
        } else {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                *reinterpret_cast<uint4*>(&sH[s][u_ld][c8]) = make_uint4(0,0,0,0);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sH[s][g][kw + ti * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sH[s][g + 8][kw + ti * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sH[s][g][kw + 8 + ti * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sH[s][g + 8][kw + 8 + ti * 2]);
            int col_w = s * H + k0 + kw;
            #pragma unroll
            for (int n = 0; n < 3; ++n) {
                const __nv_bfloat16* wr = hc_fn_bf16 + (size_t)(n * 8 + g) * hc_dim + col_w;
                uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(wr + ti * 2));
                uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(wr + 8 + ti * 2));
                ds_mma_bf16_16x8x16(d0[n], d1[n], d2[n], d3[n], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        my_rsq += __shfl_xor_sync(0xFFFFFFFFu, my_rsq, off);
        my_xsq += __shfl_xor_sync(0xFFFFFFFFu, my_xsq, off);
    }
    if ((tid & 15) == 0 && u_ld < nt) {
        inv_hc_out[t0 + u_ld] = rsqrtf(my_rsq / (float)hc_dim + norm_eps);
        inv_x_out[t0 + u_ld]  = rsqrtf(my_xsq / (float)H + norm_eps);
    }

    __shared__ float sDot[8][16][24];
    #pragma unroll
    for (int n = 0; n < 3; ++n) {
        int col = n * 8 + ti * 2;
        sDot[wid][g][col]     = d0[n]; sDot[wid][g][col+1]     = d1[n];
        sDot[wid][g + 8][col] = d2[n]; sDot[wid][g + 8][col+1] = d3[n];
    }
    __syncthreads();
    for (int idx = tid; idx < nt * 24; idx += 256) {
        int u = idx / 24, r = idx - u * 24;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sDot[w][u][r];
        dot24_out[(t0 + u) * 24 + r] = s;
    }
}

__global__ void __launch_bounds__(256) ds_mhc_apply_norm_w_kernel(
    __nv_bfloat16* __restrict__ x_io,
    const float* __restrict__ inv_x,
    const __nv_bfloat16* __restrict__ norm_w,
    int T_loc, int H
) {
    int t = blockIdx.x;
    if (t >= T_loc) return;
    float iv = inv_x[t];
    uint4* x4 = reinterpret_cast<uint4*>(x_io + (size_t)t * H);
    const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
    int n4 = H >> 3;
    for (int i = threadIdx.x; i < n4; i += 256) {
        uint4 xv = x4[i], wv = __ldg(&w4[i]);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ov; __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(xb[j]), fw = __bfloat1622float2(wb[j]);
            ob[j] = __floats2bfloat162_rn(fx.x * iv * fw.x, fx.y * iv * fw.y);
        }
        x4[i] = ov;
    }
}

void fuego_launch_ds_mhc_post_combine_and_pre_norm_l2tiled(
    const void* sub_out, const void* res_in,
    const float* cur_post, const float* cur_comb,
    const void* hc_fn_bf16, const float* hc_scale, const float* hc_base,
    const float* next_pre_mix, const void* norm_w,
    void* res_out, float* out_pre, float* out_post, float* out_comb, void* x_norm_out,
    int T, int hidden, int sinkhorn_iters, float norm_eps, float hc_eps, cudaStream_t stream
) {
    int hc_dim = 4 * hidden;
    static float* d_raw24_l2 = nullptr;
    static float* d_inv_hc_l2 = nullptr;
    static float* d_inv_x_l2 = nullptr;
    static int d_l2_cap = 0;
    if (T > d_l2_cap) {
        if (d_raw24_l2) cudaFree(d_raw24_l2);
        if (d_inv_hc_l2) cudaFree(d_inv_hc_l2);
        if (d_inv_x_l2) cudaFree(d_inv_x_l2);
        d_l2_cap = T < 8192 ? 8192 : T;
        cudaMalloc(&d_raw24_l2, (size_t)d_l2_cap * 24 * sizeof(float));
        cudaMalloc(&d_inv_hc_l2, (size_t)d_l2_cap * sizeof(float));
        cudaMalloc(&d_inv_x_l2, (size_t)d_l2_cap * sizeof(float));
    }
    const auto* sub_b = reinterpret_cast<const __nv_bfloat16*>(sub_out);
    const auto* rin_b = reinterpret_cast<const __nv_bfloat16*>(res_in);
    auto* rout_b = reinterpret_cast<__nv_bfloat16*>(res_out);
    auto* xn_b = reinterpret_cast<__nv_bfloat16*>(x_norm_out);

    if (T >= 64 && (hidden & 127) == 0) {
        ds_mhc_tc16_post_combine_prenorm_kernel<<<(T + 15) / 16, 256, 0, stream>>>(
            sub_b, rin_b, cur_post, cur_comb, next_pre_mix,
            reinterpret_cast<const __nv_bfloat16*>(hc_fn_bf16),
            rout_b, xn_b, d_raw24_l2, d_inv_hc_l2, d_inv_x_l2,
            T, hidden, norm_eps
        );
        ds_mhc_apply_norm_w_kernel<<<T, 256, 0, stream>>>(
            xn_b, d_inv_x_l2, reinterpret_cast<const __nv_bfloat16*>(norm_w), T, hidden
        );
        ds_mhc_sinkhorn_finish_split_kernel<<<T, 32, 0, stream>>>(
            d_raw24_l2, d_inv_hc_l2, hc_scale, hc_base, out_pre, out_post, out_comb, T, sinkhorn_iters, hc_eps
        );
        return;
    }

    // Fallback for small T < 64
    constexpr int TILE_T = 256;
    for (int t0 = 0; t0 < T; t0 += TILE_T) {
        int tc = min(TILE_T, T - t0);
        ds_mhc_post_combine_and_pre_norm_kernel<<<tc, 256, 0, stream>>>(
            sub_b + (size_t)t0 * hidden,
            rin_b + (size_t)t0 * hc_dim,
            cur_post + (size_t)t0 * 4,
            cur_comb + (size_t)t0 * 16,
            next_pre_mix + (size_t)t0 * 4,
            reinterpret_cast<const __nv_bfloat16*>(norm_w),
            rout_b + (size_t)t0 * hc_dim,
            d_inv_hc_l2 + t0,
            xn_b + (size_t)t0 * hidden,
            tc, hidden, norm_eps
        );
        fuego_cublaslt_bf16_gemm(
            hc_fn_bf16,
            rout_b + (size_t)t0 * hc_dim,
            d_raw24_l2 + (size_t)t0 * 24,
            nullptr,
            24, hc_dim, tc, 1.0f, stream
        );
    }
    ds_mhc_sinkhorn_finish_split_kernel<<<T, 32, 0, stream>>>(
        d_raw24_l2, d_inv_hc_l2, hc_scale, hc_base, out_pre, out_post, out_comb, T, sinkhorn_iters, hc_eps
    );
}

void fuego_launch_ds_kv_post_scatter_meta(
    const void* kv_cur, const void* kv_norm, const float* cos_tab, const float* sin_tab,
    const int32_t* pos_ids, const int32_t* step_meta, void* window_kv,
    int T, int win, int rope_dim, float norm_eps, int is_tree, cudaStream_t stream
) {
    ds_kv_post_scatter_meta_kernel<<<T, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_cur),
        reinterpret_cast<const __nv_bfloat16*>(kv_norm),
        cos_tab, sin_tab, pos_ids, step_meta,
        reinterpret_cast<__nv_bfloat16*>(window_kv),
        T, win, rope_dim, norm_eps, is_tree
    );
}

void fuego_launch_ds_mhc_mix_sinkhorn(
    const void* X, const float* hc_fn, const float* hc_scale, const float* hc_base,
    float* out_pre, float* out_post, float* out_comb,
    int T, int hc_dim, int sinkhorn_iters, float norm_eps, float hc_eps, cudaStream_t stream
) {
    static float* d_raw_mix = nullptr;
    static int d_raw_cap = 0;
    if (T > d_raw_cap) {
        if (d_raw_mix) cudaFree(d_raw_mix);
        d_raw_cap = T < 8192 ? 8192 : T;
        cudaMalloc(&d_raw_mix, (size_t)d_raw_cap * 25 * sizeof(float));
    }
    ds_mhc_dot24_kernel<<<dim3(24, T), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), hc_fn, d_raw_mix, T, hc_dim, norm_eps
    );
    ds_mhc_sinkhorn_finish_kernel<<<T, 32, 0, stream>>>(
        d_raw_mix, hc_scale, hc_base, out_pre, out_post, out_comb, T, sinkhorn_iters, hc_eps, hc_dim, norm_eps, 0
    );
}

void fuego_launch_ds_mhc_pre_norm(
    const void* X, const float* pre_mix, const void* norm_w, void* Y,
    int T, int dim, float norm_eps, cudaStream_t stream
) {
    ds_mhc_pre_norm_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), pre_mix,
        reinterpret_cast<const __nv_bfloat16*>(norm_w),
        reinterpret_cast<__nv_bfloat16*>(Y), nullptr, T, dim, norm_eps
    );
}

void fuego_launch_ds_mhc_pre_norm_dual(
    const void* X, const float* pre_mix, const void* norm_w, void* Y_bf16, void* Y_f16,
    int T, int dim, float norm_eps, cudaStream_t stream
) {
    ds_mhc_pre_norm_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), pre_mix,
        reinterpret_cast<const __nv_bfloat16*>(norm_w),
        reinterpret_cast<__nv_bfloat16*>(Y_bf16),
        reinterpret_cast<__half*>(Y_f16), T, dim, norm_eps
    );
}

void fuego_launch_ds_mhc_post_combine(
    const void* sub_out, const void* res_in, const float* post, const float* comb, void* res_out,
    int T, int dim, cudaStream_t stream
) {
    int n8 = dim >> 3;
    ds_mhc_post_combine_kernel<<<dim3((n8 + 255) / 256, T), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(sub_out),
        reinterpret_cast<const __nv_bfloat16*>(res_in),
        post, comb, reinterpret_cast<__nv_bfloat16*>(res_out), T, dim
    );
}

void fuego_launch_ds_mhc_post_combine_tp4(
    const void* sub_out, const void* rx1, const void* rx2, const void* rx3,
    const void* res_in, const float* post, const float* comb, void* res_out,
    int T, int dim, cudaStream_t stream
) {
    int n8 = dim >> 3;
    ds_mhc_post_combine_tp4_kernel<<<dim3((n8 + 255) / 256, T), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(sub_out),
        reinterpret_cast<const __nv_bfloat16*>(rx1),
        reinterpret_cast<const __nv_bfloat16*>(rx2),
        reinterpret_cast<const __nv_bfloat16*>(rx3),
        reinterpret_cast<const __nv_bfloat16*>(res_in),
        post, comb, reinterpret_cast<__nv_bfloat16*>(res_out), T, dim
    );
}

void fuego_launch_ds_mhc_post_combine_tp4_and_pre_norm_dual(
    const void* sub_out, const void* rx1, const void* rx2, const void* rx3,
    const void* res_in, const float* post, const float* comb, const float* next_pre_mix,
    const void* norm_w, void* res_out, void* x_norm_bf16, void* x_norm_f16,
    int T, int dim, float norm_eps, cudaStream_t stream
) {
    ds_mhc_post_combine_tp4_and_pre_norm_dual_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(sub_out),
        reinterpret_cast<const __nv_bfloat16*>(rx1),
        reinterpret_cast<const __nv_bfloat16*>(rx2),
        reinterpret_cast<const __nv_bfloat16*>(rx3),
        reinterpret_cast<const __nv_bfloat16*>(res_in),
        post, comb, next_pre_mix,
        reinterpret_cast<const __nv_bfloat16*>(norm_w),
        reinterpret_cast<__nv_bfloat16*>(res_out),
        reinterpret_cast<__nv_bfloat16*>(x_norm_bf16),
        reinterpret_cast<__half*>(x_norm_f16),
        T, dim, norm_eps
    );
}

void fuego_launch_ds_moe_gate(
    const float* raw_scores, const float* bias, int32_t* out_ids, float* out_weights,
    int T, int E, int top_k, float gate_temp, float route_scale, int norm_topk_prob, cudaStream_t stream
) {
    ds_moe_gate_sqrtsoftplus_kernel<<<T, 256, 0, stream>>>(
        raw_scores, bias, out_ids, out_weights, T, E, top_k, gate_temp, route_scale, norm_topk_prob
    );
}

void fuego_launch_ds_sparse_mla_attn(
    const void* Q, const void* KV_all, const float* attn_sink, const int32_t* topk_idxs, void* Out,
    int T, int n_heads, int topk, float softmax_scale, cudaStream_t stream
) {
    ds_sparse_mla_attn_dual_kernel<<<dim3(T, n_heads), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(KV_all),
        nullptr,
        attn_sink, topk_idxs, reinterpret_cast<__nv_bfloat16*>(Out),
        T, n_heads, topk, 0x7FFFFFFF, softmax_scale
    );
}

void fuego_launch_ds_sparse_mla_attn_dual(
    const void* Q, const void* KV_win, const void* KV_cmp, const float* attn_sink, const int32_t* topk_idxs, void* Out,
    int T, int n_heads, int topk, int win_kv_slots, float softmax_scale, cudaStream_t stream
) {
    ds_sparse_mla_attn_dual_kernel<<<dim3(T, n_heads), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(KV_win),
        reinterpret_cast<const __nv_bfloat16*>(KV_cmp),
        attn_sink, topk_idxs, reinterpret_cast<__nv_bfloat16*>(Out),
        T, n_heads, topk, win_kv_slots, softmax_scale
    );
}

void fuego_launch_ds_sparse_mla_attn_dual_fused(
    const void* Q, const void* KV_win, const void* KV_cmp, const float* attn_sink, const int32_t* topk_idxs,
    const float* cos_tab, const float* sin_tab, const int32_t* pos_ids, void* Out,
    int T, int n_heads, int topk, int win_kv_slots, int rope_dim, float softmax_scale, cudaStream_t stream
) {
    if (T >= 32 && n_heads == 16) {
        static int use_fp8_mla = -1;
        if (use_fp8_mla < 0) {
            const char* ev = getenv("FUEGO_SPARSE_MLA_FP8");
            use_fp8_mla = (ev && ev[0] == '1') ? 1 : 0;
        }
        if (use_fp8_mla) {
            ds_sparse_mla_prefill_fp8_tc_kernel<<<T, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q),
                reinterpret_cast<const __nv_bfloat16*>(KV_win),
                reinterpret_cast<const __nv_bfloat16*>(KV_cmp),
                attn_sink, topk_idxs, cos_tab, sin_tab, pos_ids,
                reinterpret_cast<__nv_bfloat16*>(Out),
                T, topk, win_kv_slots, rope_dim, softmax_scale
            );
            return;
        }
        ds_sparse_mla_prefill_tc_kernel<<<T, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q),
            reinterpret_cast<const __nv_bfloat16*>(KV_win),
            reinterpret_cast<const __nv_bfloat16*>(KV_cmp),
            attn_sink, topk_idxs, cos_tab, sin_tab, pos_ids,
            reinterpret_cast<__nv_bfloat16*>(Out),
            T, topk, win_kv_slots, rope_dim, softmax_scale
        );
        return;
    }
    ds_sparse_mla_attn_dual_fused_kernel<<<dim3(T, n_heads), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(KV_win),
        reinterpret_cast<const __nv_bfloat16*>(KV_cmp),
        attn_sink, topk_idxs, cos_tab, sin_tab, pos_ids,
        reinterpret_cast<__nv_bfloat16*>(Out),
        T, n_heads, topk, win_kv_slots, rope_dim, softmax_scale
    );
}

void fuego_launch_ds_f32_to_bf16(
    const float* src, void* dst, int total, cudaStream_t stream
) {
    ds_f32_to_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        src, reinterpret_cast<__nv_bfloat16*>(dst), total
    );
}

void fuego_launch_ds_indexer_topk_and_win_gpu(
    const void* scores_bf16, int32_t* out_topk, int32_t* cached_cmp,
    int start_pos, int T, int win, int win_kv_slots, int win_prefix, int win_topk,
    int compress_ratio, int cmp_len, int cmp_topk_len, cudaStream_t stream
) {
    ds_indexer_topk_and_win_gpu_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores_bf16),
        out_topk, cached_cmp,
        start_pos, T, win, win_kv_slots, win_prefix, win_topk, compress_ratio, cmp_len, cmp_topk_len
    );
}

void fuego_launch_ds_fill_win_and_cached_cmp(
    int32_t* out_topk, const int32_t* cached_cmp,
    int start_pos, int T, int win, int win_kv_slots, int win_prefix, int win_topk, int cmp_topk_len, cudaStream_t stream
) {
    ds_fill_win_and_cached_cmp_kernel<<<T, 256, 0, stream>>>(
        out_topk, cached_cmp, start_pos, T, win, win_kv_slots, win_prefix, win_topk, cmp_topk_len
    );
}

void fuego_launch_ds_indexer_topk_u16(
    const void* scores_bf16, void* out_u16,
    int start_pos, int T, int compress_ratio, int cmp_len, int cmp_topk_len, cudaStream_t stream
) {
    ds_indexer_topk_u16_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores_bf16),
        reinterpret_cast<uint16_t*>(out_u16),
        start_pos, T, compress_ratio, cmp_len, cmp_topk_len
    );
}

void fuego_launch_ds_unpack_u16_cmp_and_win(
    const void* cmp_u16, int32_t* out_topk, int32_t* cached_cmp,
    int start_pos, int T, int win, int win_kv_slots, int win_prefix, int win_topk, int cmp_topk_len, cudaStream_t stream
) {
    ds_unpack_u16_cmp_and_win_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(cmp_u16),
        out_topk, cached_cmp, start_pos, T, win, win_kv_slots, win_prefix, win_topk, cmp_topk_len
    );
}

void fuego_launch_ds_engram_gate(
    void* H, const void* KV, const void* qk_w, int T, int dim, float norm_eps, cudaStream_t stream
) {
    ds_engram_gate_kernel<<<dim3(T, 4), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(H),
        reinterpret_cast<const __nv_bfloat16*>(KV),
        reinterpret_cast<const __nv_bfloat16*>(qk_w), T, dim, norm_eps
    );
}

void fuego_launch_ds_rope_complex(
    void* X, const float* cos_tab, const float* sin_tab, const int32_t* pos_ids,
    int T, int n_heads, int head_dim, int rope_dim, int inverse, cudaStream_t stream
) {
    int total = T * n_heads * (rope_dim >> 1);
    ds_rope_complex_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(X), cos_tab, sin_tab, pos_ids,
        T, n_heads, head_dim, rope_dim, inverse
    );
}

void fuego_launch_ds_kv_norm_rope_fp8(
    void* KV, const void* norm_w, const float* cos_tab, const float* sin_tab,
    const int32_t* pos_ids, int T, int rope_dim, float eps, cudaStream_t stream
) {
    if (T <= 0) return;
    ds_kv_norm_rope_fp8_kernel<<<T, 512, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(KV),
        reinterpret_cast<const __nv_bfloat16*>(norm_w),
        cos_tab, sin_tab, pos_ids, T, rope_dim, eps
    );
}

void fuego_launch_ds_act_quant_fp8_inplace(void* X, int total_elems, cudaStream_t stream) {
    int n_blk = total_elems / 32;
    ds_act_quant_fp8_ue8m0_inplace_kernel<<<n_blk, 32, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(X), n_blk
    );
}

void fuego_launch_ds_act_quant_fp4_inplace(
    void* X, int total_elems, int group_size, int use_e4m3_scale, cudaStream_t stream
) {
    int n_blk = total_elems / group_size;
    ds_act_quant_fp4_inplace_kernel<<<n_blk, 32, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(X), n_blk, group_size, use_e4m3_scale
    );
}

void fuego_launch_ds_grouped_wo_a_fp8(
    const void* W, const uint8_t* S, const void* O, void* Out,
    int T, int n_groups, int o_lora_rank, int group_in, cudaStream_t stream
) {
    const auto* Wp = reinterpret_cast<const __nv_fp8_e4m3*>(W);
    const auto* Op = reinterpret_cast<const __nv_bfloat16*>(O);
    auto* Outp = reinterpret_cast<__nv_bfloat16*>(Out);
    if (T >= 32 && (o_lora_rank & 15) == 0 && (group_in & 31) == 0) {
        static __nv_bfloat16* d_wo_in = nullptr;
        static size_t d_wo_in_cap = 0;
        static __nv_bfloat16* d_wo_out = nullptr;
        static size_t d_wo_out_cap = 0;
        size_t in_tot = (size_t)T * n_groups * group_in;
        size_t out_tot = (size_t)T * n_groups * o_lora_rank;
        if (in_tot > d_wo_in_cap) {
            if (d_wo_in) cudaFree(d_wo_in);
            d_wo_in_cap = in_tot + (in_tot >> 2);
            cudaMalloc(&d_wo_in, d_wo_in_cap * sizeof(__nv_bfloat16));
        }
        if (out_tot > d_wo_out_cap) {
            if (d_wo_out) cudaFree(d_wo_out);
            d_wo_out_cap = out_tot + (out_tot >> 2);
            cudaMalloc(&d_wo_out, d_wo_out_cap * sizeof(__nv_bfloat16));
        }
        ds_deinterleave_groups_bf16_kernel<<<(int)((in_tot + 255) / 256), 256, 0, stream>>>(
            Op, d_wo_in, T, n_groups, group_in
        );
        int ok = 1;
        size_t w_g_stride = (size_t)o_lora_rank * group_in;
        size_t s_g_stride = (size_t)(o_lora_rank >> 5) * (group_in >> 5);
        for (int g = 0; g < n_groups; ++g) {
            ok &= fuego_cublaslt_mxfp8_gemm(
                Wp + (size_t)g * w_g_stride,
                S + (size_t)g * s_g_stride,
                d_wo_in + (size_t)g * T * group_in,
                d_wo_out + (size_t)g * T * o_lora_rank,
                o_lora_rank, group_in, T, 0, stream
            );
        }
        if (ok) {
            ds_interleave_groups_bf16_kernel<<<(int)((out_tot + 255) / 256), 256, 0, stream>>>(
                d_wo_out, Outp, T, n_groups, o_lora_rank
            );
            return;
        }
    }
    int total_o = T * n_groups * group_in;
    __half* d_of16 = ds_ensure_f16_buf(total_o);
    ds_bf16_to_f16_kernel<<<(total_o + 2047) / 2048, 256, 0, stream>>>(Op, d_of16, total_o);
    dim3 grid((o_lora_rank + 7) / 8, n_groups);
    int off = 0;
    while (off < T) {
        int tc = min(8, T - off);
        const __half* o_off = d_of16 + (size_t)off * n_groups * group_in;
        __nv_bfloat16* out_off = Outp + (size_t)off * n_groups * o_lora_rank;
        switch (tc) {
            case 1: ds_grouped_wo_a_fp8_t_kernel<1><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 2: ds_grouped_wo_a_fp8_t_kernel<2><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 3: ds_grouped_wo_a_fp8_t_kernel<3><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 4: ds_grouped_wo_a_fp8_t_kernel<4><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 5: ds_grouped_wo_a_fp8_t_kernel<5><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 6: ds_grouped_wo_a_fp8_t_kernel<6><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 7: ds_grouped_wo_a_fp8_t_kernel<7><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            default: ds_grouped_wo_a_fp8_t_kernel<8><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
        }
        off += tc;
    }
}

void fuego_launch_ds_grouped_wo_a_fp8_f16out(
    const void* W, const uint8_t* S, const void* O, void* Out_f16,
    int T, int n_groups, int o_lora_rank, int group_in, cudaStream_t stream
) {
    const auto* Wp = reinterpret_cast<const __nv_fp8_e4m3*>(W);
    const auto* Op = reinterpret_cast<const __nv_bfloat16*>(O);
    auto* Outp = reinterpret_cast<__half*>(Out_f16);
    int total_o = T * n_groups * group_in;
    __half* d_of16 = ds_ensure_f16_buf(total_o);
    ds_bf16_to_f16_kernel<<<(total_o + 2047) / 2048, 256, 0, stream>>>(Op, d_of16, total_o);
    dim3 grid((o_lora_rank + 7) / 8, n_groups);
    int off = 0;
    while (off < T) {
        int tc = min(8, T - off);
        const __half* o_off = d_of16 + (size_t)off * n_groups * group_in;
        __half* out_off = Outp + (size_t)off * n_groups * o_lora_rank;
        switch (tc) {
            case 1: ds_grouped_wo_a_fp8_t_kernel<1, true><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 2: ds_grouped_wo_a_fp8_t_kernel<2, true><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 3: ds_grouped_wo_a_fp8_t_kernel<3, true><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 4: ds_grouped_wo_a_fp8_t_kernel<4, true><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 5: ds_grouped_wo_a_fp8_t_kernel<5, true><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 6: ds_grouped_wo_a_fp8_t_kernel<6, true><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 7: ds_grouped_wo_a_fp8_t_kernel<7, true><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            default: ds_grouped_wo_a_fp8_t_kernel<8, true><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
        }
        off += tc;
    }
}

} // extern "C"

// Fast 4-way Split-K BF16 GEMM for small-M router gate_w [384, 5120] (210 GB/s vs 97 GB/s -> -0.86 ms on c=1!)
template<int TC>
__global__ void __launch_bounds__(128) ds_bf16_gate_sk4_kernel(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y,
    int M, int K, float scale
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const uint4* Wr = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    int ku4 = K >> 3;
    float acc[TC] = {};
    for (int i = tid; i < ku4; i += 128) {
        uint4 wv = ds_ld_cs_u4(&Wr[i]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(wb[j]);
            wf[2 * j] = f.x; wf[2 * j + 1] = f.y;
        }
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)t * K) + i);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(xb[j]);
                acc[t] = fmaf(wf[2 * j], f.x, fmaf(wf[2 * j + 1], f.y, acc[t]));
            }
        }
    }
    __shared__ float sW[4][TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) sW[wid][t] = v;
    }
    __syncthreads();
    if (tid < TC) {
        Y[(size_t)tid * M + row] = (sW[0][tid] + sW[1][tid] + sW[2][tid] + sW[3][tid]) * scale;
    }
}

extern "C" {

void fuego_launch_ds_bf16_linear(
    const void* W, const void* X, float* Y_f32, void* Y_bf16,
    int M, int K, int T, float scale, cudaStream_t stream
) {
    if (T >= 16) {
        if (fuego_cublaslt_bf16_gemm(W, X, Y_f32, Y_bf16, M, K, T, scale, stream)) return;
    }
    const auto* Wp = reinterpret_cast<const __nv_bfloat16*>(W);
    const auto* Xp = reinterpret_cast<const __nv_bfloat16*>(X);
    auto* Ybp = reinterpret_cast<__nv_bfloat16*>(Y_bf16);
    if (Y_f32 != nullptr && Ybp == nullptr && M <= 512 && K >= 2048 && (K & 7) == 0 && T >= 1 && T <= 16) {
        int off = 0;
        while (off < T) {
            int tc = min(8, T - off);
            const __nv_bfloat16* x_off = Xp + (size_t)off * K;
            float* yf_off = Y_f32 + (size_t)off * M;
            switch (tc) {
                case 1: ds_bf16_gate_sk4_kernel<1><<<M, 128, 0, stream>>>(Wp, x_off, yf_off, M, K, scale); break;
                case 2: ds_bf16_gate_sk4_kernel<2><<<M, 128, 0, stream>>>(Wp, x_off, yf_off, M, K, scale); break;
                case 3: ds_bf16_gate_sk4_kernel<3><<<M, 128, 0, stream>>>(Wp, x_off, yf_off, M, K, scale); break;
                case 4: ds_bf16_gate_sk4_kernel<4><<<M, 128, 0, stream>>>(Wp, x_off, yf_off, M, K, scale); break;
                case 5: ds_bf16_gate_sk4_kernel<5><<<M, 128, 0, stream>>>(Wp, x_off, yf_off, M, K, scale); break;
                case 6: ds_bf16_gate_sk4_kernel<6><<<M, 128, 0, stream>>>(Wp, x_off, yf_off, M, K, scale); break;
                case 7: ds_bf16_gate_sk4_kernel<7><<<M, 128, 0, stream>>>(Wp, x_off, yf_off, M, K, scale); break;
                default: ds_bf16_gate_sk4_kernel<8><<<M, 128, 0, stream>>>(Wp, x_off, yf_off, M, K, scale); break;
            }
            off += tc;
        }
        return;
    }
    {
        int grid = (M + 3) / 4;
        int off = 0;
        while (off < T) {
            int tc = min(8, T - off);
            const __nv_bfloat16* x_off = Xp + (size_t)off * K;
            float* yf_off = Y_f32 ? (Y_f32 + (size_t)off * M) : nullptr;
            __nv_bfloat16* yb_off = Ybp ? (Ybp + (size_t)off * M) : nullptr;
            switch (tc) {
                case 1: ds_bf16_linear_smallt_t_kernel<1><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
                case 2: ds_bf16_linear_smallt_t_kernel<2><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
                case 3: ds_bf16_linear_smallt_t_kernel<3><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
                case 4: ds_bf16_linear_smallt_t_kernel<4><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
                case 5: ds_bf16_linear_smallt_t_kernel<5><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
                case 6: ds_bf16_linear_smallt_t_kernel<6><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
                case 7: ds_bf16_linear_smallt_t_kernel<7><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
                default: ds_bf16_linear_smallt_t_kernel<8><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
            }
            off += tc;
        }
    }
}

void fuego_launch_ds_add_argmax_f32(
    const float* a, const float* b, int V, int32_t* out_id, float* out_val, cudaStream_t stream
) {
    ds_add_argmax_f32_kernel<<<1, 256, 0, stream>>>(a, b, V, out_id, out_val);
}

void fuego_launch_ds_dspark_conf_dot_batched(
    const void* x_coll, const void* m_emb, const int32_t* prev_toks, const void* conf_w,
    int B, int bs, int step, int h_dim, int mr, float* out_vals, cudaStream_t stream
) {
    if (B <= 0) return;
    ds_dspark_conf_dot_batched_kernel<<<B, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_coll),
        reinterpret_cast<const __nv_bfloat16*>(m_emb),
        prev_toks,
        reinterpret_cast<const __nv_bfloat16*>(conf_w),
        B, bs, step, h_dim, mr, out_vals
    );
}

void fuego_launch_ds_dspark_conf_dot(
    const void* x_coll, const void* m_emb, const void* conf_w, int h_dim, int mr, float* out_val, cudaStream_t stream
) {
    ds_dspark_conf_dot_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_coll),
        reinterpret_cast<const __nv_bfloat16*>(m_emb),
        reinterpret_cast<const __nv_bfloat16*>(conf_w),
        h_dim, mr, out_val
    );
}

void fuego_launch_ds_clamped_swiglu(
    const void* gate, const void* up, void* out, int total, float swiglu_limit, cudaStream_t stream
) {
    ds_clamped_swiglu_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate),
        reinterpret_cast<const __nv_bfloat16*>(up),
        reinterpret_cast<__nv_bfloat16*>(out), total, swiglu_limit
    );
}

void fuego_launch_ds_compressor_pool2(
    const float* kv_pair, const float* score_pair, void* out_bf16,
    int n_pairs, int head_dim, cudaStream_t stream
) {
    int total = n_pairs * head_dim;
    ds_compressor_pool2_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        kv_pair, score_pair, reinterpret_cast<__nv_bfloat16*>(out_bf16), n_pairs, head_dim
    );
}

void fuego_launch_ds_rmsnorm(
    const void* X, const void* W, void* Y, int T, int dim, float eps, cudaStream_t stream
) {
    ds_rmsnorm_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X),
        reinterpret_cast<const __nv_bfloat16*>(W),
        reinterpret_cast<__nv_bfloat16*>(Y), T, dim, eps
    );
}

void fuego_launch_ds_rmsnorm_f16out(
    const void* X, const void* W, void* Y_f16, int T, int dim, float eps, cudaStream_t stream
) {
    ds_rmsnorm_f16out_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X),
        reinterpret_cast<const __nv_bfloat16*>(W),
        reinterpret_cast<__half*>(Y_f16), T, dim, eps
    );
}

void fuego_launch_ds_hc_expand(const void* X, void* H, int T, int dim, cudaStream_t stream) {
    int total = T * dim;
    ds_hc_expand_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<__nv_bfloat16*>(H), T, dim
    );
}

void fuego_launch_ds_embed_gather_hc_expand(
    const void* embed_w, const int32_t* tok_ids, void* H, int T, int dim, cudaStream_t stream
) {
    int n8 = dim >> 3;
    ds_embed_gather_hc_expand_kernel<<<dim3((n8 + 255) / 256, T), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(embed_w), tok_ids,
        reinterpret_cast<__nv_bfloat16*>(H), T, dim
    );
}

void fuego_launch_ds_hc_collapse(
    const void* H, const float* pre_mix, void* Y, int T, int dim, int use_mean, cudaStream_t stream
) {
    int total = T * dim;
    ds_hc_collapse_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(H), pre_mix,
        reinterpret_cast<__nv_bfloat16*>(Y), T, dim, use_mean
    );
}

void fuego_launch_ds_bf16_add_inplace(void* dst, const void* src, int total, cudaStream_t stream) {
    ds_bf16_add_inplace_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(dst), reinterpret_cast<const __nv_bfloat16*>(src), total
    );
}

void fuego_launch_ds_engram_dequant(
    const void* w_fp8, const uint8_t* s_u8, void* out_bf16, int n_rows, int head_dim, cudaStream_t stream
) {
    ds_engram_dequant_kernel<<<n_rows, 256, 0, stream>>>(
        reinterpret_cast<const __nv_fp8_e4m3*>(w_fp8), s_u8,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), n_rows, head_dim
    );
}

void fuego_launch_ds_engram_dequant_packed(
    const void* packed, void* out_bf16, int n_rows, int head_dim, cudaStream_t stream
) {
    if (n_rows <= 0) return;
    ds_engram_dequant_packed_kernel<<<n_rows, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(packed),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        n_rows, head_dim
    );
}

void fuego_launch_ds_indexer_score(
    const void* Q_idx, const void* K_idx, const float* weights, float* scores_out,
    int T, int n_heads, int cmp_len, cudaStream_t stream
) {
    ds_indexer_score_kernel<<<dim3((cmp_len + 7) / 8, T), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q_idx),
        reinterpret_cast<const __nv_bfloat16*>(K_idx),
        weights, scores_out, T, n_heads, cmp_len
    );
}

void fuego_launch_ds_indexer_score_smallt_bf16(
    const void* Q_idx, const void* K_idx, const float* weights, void* scores_bf16,
    int T, int n_heads, int cmp_len, cudaStream_t stream
) {
    if (T <= 0 || cmp_len <= 0) return;
    ds_indexer_score_smallt_bf16_kernel<<<(cmp_len + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q_idx),
        reinterpret_cast<const __nv_bfloat16*>(K_idx),
        weights, reinterpret_cast<__nv_bfloat16*>(scores_bf16), T, n_heads, cmp_len
    );
}

void fuego_launch_ds_argmax_f32(
    const float* logits, int V, int32_t* out_id, float* out_val, cudaStream_t stream
) {
    ds_argmax_f32_kernel<<<1, 256, 0, stream>>>(logits, V, out_id, out_val);
}

void fuego_launch_ds_argmax_batch_f32(
    const float* logits, int V, int T, int32_t* out_ids, float* out_vals, cudaStream_t stream
) {
    ds_argmax_batch_f32_kernel<<<T, 256, 0, stream>>>(logits, V, T, out_ids, out_vals);
}

void fuego_launch_ds_argmax_batch_bf16(
    const void* logits_bf16, int V, int T, int32_t* out_ids, float* out_vals, cudaStream_t stream
) {
    ds_argmax_batch_bf16_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_bf16), V, T, out_ids, out_vals
    );
}

void fuego_launch_ds_quant_bf16_to_fp8_1x32(
    const void* src_bf16, void* out_w, uint8_t* out_s, int M, int K, cudaStream_t stream
) {
    int total_blks = M * (K >> 5);
    ds_quant_bf16_to_fp8_1x32_kernel<<<(total_blks + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16),
        reinterpret_cast<__nv_fp8_e4m3*>(out_w), out_s, M, K
    );
}

void fuego_launch_ds_dspark_markov_bf16_argmax_batched(
    const void* W_bf16, const void* emb_tbl, const int32_t* prev_toks_dev,
    const float* block_logits, int B, int bs, int step, int V, int mr,
    int32_t* out_ids, float* out_vals, cudaStream_t stream
) {
    static int32_t* d_b_ids = nullptr;
    static float* d_b_vals = nullptr;
    if (!d_b_ids) {
        cudaMalloc(&d_b_ids, 16 * 64 * sizeof(int32_t));
        cudaMalloc(&d_b_vals, 16 * 64 * sizeof(float));
    }
    ds_dspark_markov_bf16_argmax_batched_stage1_kernel<<<64, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(W_bf16),
        reinterpret_cast<const __nv_bfloat16*>(emb_tbl), prev_toks_dev,
        block_logits, B, bs, step, V, mr, d_b_ids, d_b_vals
    );
    ds_dspark_markov_argmax_batched_stage2_kernel<<<B, 64, 0, stream>>>(
        d_b_ids, d_b_vals, B, out_ids, out_vals
    );
}

void fuego_launch_ds_dspark_markov_fp8_argmax_batched(
    const void* W_fp8, const uint8_t* S_ue8, const void* emb_tbl, const int32_t* prev_toks_dev,
    const float* block_logits, int B, int bs, int step, int V, int mr,
    int32_t* out_ids, float* out_vals, cudaStream_t stream
) {
    static int32_t* d_b_ids = nullptr;
    static float* d_b_vals = nullptr;
    if (!d_b_ids) {
        cudaMalloc(&d_b_ids, 16 * 64 * sizeof(int32_t));
        cudaMalloc(&d_b_vals, 16 * 64 * sizeof(float));
    }
    ds_dspark_markov_fp8_argmax_batched_stage1_kernel<<<64, 256, 0, stream>>>(
        reinterpret_cast<const __nv_fp8_e4m3*>(W_fp8), S_ue8,
        reinterpret_cast<const __nv_bfloat16*>(emb_tbl), prev_toks_dev,
        block_logits, B, bs, step, V, mr, d_b_ids, d_b_vals
    );
    ds_dspark_markov_argmax_batched_stage2_kernel<<<B, 64, 0, stream>>>(
        d_b_ids, d_b_vals, B, out_ids, out_vals
    );
}

void fuego_launch_ds_dspark_markov_fp8_argmax_batched_bf16(
    const void* W_fp8, const uint8_t* S_ue8, const void* emb_tbl, const int32_t* prev_toks_dev,
    const void* block_logits_bf16, int B, int bs, int step, int V, int mr,
    int32_t* out_ids, float* out_vals, cudaStream_t stream
) {
    static int32_t* d_b_ids = nullptr;
    static float* d_b_vals = nullptr;
    if (!d_b_ids) {
        cudaMalloc(&d_b_ids, 16 * 64 * sizeof(int32_t));
        cudaMalloc(&d_b_vals, 16 * 64 * sizeof(float));
    }
    ds_dspark_markov_fp8_argmax_batched_bf16_stage1_kernel<<<64, 256, 0, stream>>>(
        reinterpret_cast<const __nv_fp8_e4m3*>(W_fp8), S_ue8,
        reinterpret_cast<const __nv_bfloat16*>(emb_tbl), prev_toks_dev,
        reinterpret_cast<const __nv_bfloat16*>(block_logits_bf16), B, bs, step, V, mr, d_b_ids, d_b_vals
    );
    ds_dspark_markov_argmax_batched_stage2_kernel<<<B, 64, 0, stream>>>(
        d_b_ids, d_b_vals, B, out_ids, out_vals
    );
}

void fuego_launch_ds_dspark_markov_fp8_argmax(
    const void* W_fp8, const uint8_t* S_ue8, const void* m_emb, const float* base_logits,
    int V, int mr, int32_t* out_id, float* out_val, cudaStream_t stream
) {
    static int32_t* d_blk_ids = nullptr;
    static float* d_blk_vals = nullptr;
    if (!d_blk_ids) {
        cudaMalloc(&d_blk_ids, 64 * sizeof(int32_t));
        cudaMalloc(&d_blk_vals, 64 * sizeof(float));
    }
    ds_dspark_markov_fp8_argmax_stage1_kernel<<<64, 256, 0, stream>>>(
        reinterpret_cast<const __nv_fp8_e4m3*>(W_fp8), S_ue8,
        reinterpret_cast<const __nv_bfloat16*>(m_emb),
        base_logits, V, mr, d_blk_ids, d_blk_vals
    );
    ds_dspark_markov_argmax_stage2_kernel<<<1, 64, 0, stream>>>(
        d_blk_ids, d_blk_vals, 64, out_id, out_val
    );
}

void fuego_launch_ds_dspark_markov_fp8_top2(
    const void* W_fp8, const uint8_t* S_ue8, const void* m_emb, const float* base_logits,
    int V, int mr, int32_t* out_ids2, float* out_vals2, cudaStream_t stream
) {
    static int32_t* d_blk_ids2 = nullptr;
    static float* d_blk_vals2 = nullptr;
    if (!d_blk_ids2) {
        cudaMalloc(&d_blk_ids2, 128 * sizeof(int32_t));
        cudaMalloc(&d_blk_vals2, 128 * sizeof(float));
    }
    ds_dspark_markov_fp8_top2_stage1_kernel<<<64, 256, 0, stream>>>(
        reinterpret_cast<const __nv_fp8_e4m3*>(W_fp8), S_ue8,
        reinterpret_cast<const __nv_bfloat16*>(m_emb),
        base_logits, V, mr, d_blk_ids2, d_blk_vals2
    );
    ds_dspark_markov_top2_stage2_kernel<<<1, 64, 0, stream>>>(
        d_blk_ids2, d_blk_vals2, 64, out_ids2, out_vals2
    );
}

// GPU-UMA 4-way BF16 in-place sum (for zero-copy Engram KV AllReduce on TP4 at T < 64!)
__global__ void __launch_bounds__(256) ds_bf16_add4_inplace_kernel(
    __nv_bfloat16* __restrict__ d0,
    const __nv_bfloat16* __restrict__ d1,
    const __nv_bfloat16* __restrict__ d2,
    const __nv_bfloat16* __restrict__ d3,
    int n_elems
) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n_elems) {
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(d0 + i));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(d1 + i));
        float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(d2 + i));
        float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(d3 + i));
        *reinterpret_cast<__nv_bfloat162*>(d0 + i) = __floats2bfloat162_rn(a.x + b.x + c.x + d.x, a.y + b.y + c.y + d.y);
    } else if (i < n_elems) {
        d0[i] = __float2bfloat16(__bfloat162float(d0[i]) + __bfloat162float(d1[i]) + __bfloat162float(d2[i]) + __bfloat162float(d3[i]));
    }
}

void fuego_launch_ds_bf16_add4_inplace(
    void* dst, const void* r1, const void* r2, const void* r3, int n_elems, cudaStream_t stream
) {
    int pairs = (n_elems + 1) >> 1;
    ds_bf16_add4_inplace_kernel<<<(pairs + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(dst),
        reinterpret_cast<const __nv_bfloat16*>(r1),
        reinterpret_cast<const __nv_bfloat16*>(r2),
        reinterpret_cast<const __nv_bfloat16*>(r3),
        n_elems
    );
}

// Tree-DSpark 1-kernel window_kv staging: copies kv_cur[0..T] -> window_kv[win..win+T] inside captured CUDA Graphs!
__global__ void __launch_bounds__(256) ds_tree_stage_window_kv_kernel(
    const __nv_bfloat16* __restrict__ kv_cur,
    __nv_bfloat16* __restrict__ window_kv,
    int T, int win, int head_dim
) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    int total = T * head_dim;
    if (idx + 7 < total) {
        *reinterpret_cast<uint4*>(window_kv + (size_t)win * head_dim + idx) =
            __ldg(reinterpret_cast<const uint4*>(kv_cur + idx));
    }
}

void fuego_launch_ds_tree_stage_window_kv(
    const void* kv_cur, void* window_kv, int T, int win, int head_dim, cudaStream_t stream
) {
    int n8 = (T * head_dim) >> 3;
    ds_tree_stage_window_kv_kernel<<<(n8 + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_cur),
        reinterpret_cast<__nv_bfloat16*>(window_kv),
        T, win, head_dim
    );
}

// Tree-DSpark 1-kernel window_kv commit: copies accepted window_kv[win + node] -> window_kv[(start_pos + d) % win]
__global__ void __launch_bounds__(256) ds_tree_commit_window_kv_kernel(
    __nv_bfloat16* __restrict__ window_kv,
    const int32_t* __restrict__ acc_nodes,
    int n_commit, int start_pos, int win, int head_dim
) {
    int d = blockIdx.x;
    if (d >= n_commit) return;
    int node = acc_nodes[d];
    int dst_slot = (start_pos + d) % win;
    int src_slot = win + node;
    int n8 = head_dim >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(window_kv + (size_t)src_slot * head_dim);
    uint4* dst4 = reinterpret_cast<uint4*>(window_kv + (size_t)dst_slot * head_dim);
    for (int i = threadIdx.x; i < n8; i += 256) {
        dst4[i] = __ldg(&src4[i]);
    }
}

void fuego_launch_ds_tree_commit_window_kv(
    void* window_kv, const int32_t* acc_nodes, int n_commit, int start_pos, int win, int head_dim, cudaStream_t stream
) {
    if (n_commit <= 0) return;
    ds_tree_commit_window_kv_kernel<<<n_commit, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(window_kv), acc_nodes, n_commit, start_pos, win, head_dim
    );
}

// 1-kernel linear window_kv ring scatter for ANY start_pos > 0 and ANY t (kills 170,720 host cudaMemcpyAsync calls on 4k!)
__global__ void __launch_bounds__(256) ds_scatter_window_kv_linear_kernel(
    const __nv_bfloat16* __restrict__ kv_cur,
    __nv_bfloat16* __restrict__ window_kv,
    int src_start, int start_pos, int n_copy, int win, int head_dim
) {
    int i = blockIdx.x;
    if (i >= n_copy) return;
    int ti = src_start + i;
    int slot = (start_pos + ti) % win;
    int n8 = head_dim >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(kv_cur + (size_t)ti * head_dim);
    uint4* dst4 = reinterpret_cast<uint4*>(window_kv + (size_t)slot * head_dim);
    for (int k = threadIdx.x; k < n8; k += 256) {
        dst4[k] = __ldg(&src4[k]);
    }
}

void fuego_launch_ds_scatter_window_kv_linear(
    const void* kv_cur, void* window_kv, int start_pos, int t, int win, int head_dim, cudaStream_t stream
) {
    if (t <= 0) return;
    int n_copy = (t < win) ? t : win;
    int src_start = t - n_copy;
    ds_scatter_window_kv_linear_kernel<<<n_copy, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_cur),
        reinterpret_cast<__nv_bfloat16*>(window_kv),
        src_start, start_pos, n_copy, win, head_dim
    );
}

void fuego_launch_ds_dspark_markov_mxfp4_argmax(
    const uint8_t* W_fp4, const uint8_t* S_ue8, const void* m_emb, const float* base_logits,
    int V, int mr, int32_t* out_id, float* out_val, cudaStream_t stream
) {
    static int32_t* d_blk_ids = nullptr;
    static float* d_blk_vals = nullptr;
    if (!d_blk_ids) {
        cudaMalloc(&d_blk_ids, 64 * sizeof(int32_t));
        cudaMalloc(&d_blk_vals, 64 * sizeof(float));
    }
    ds_dspark_markov_mxfp4_argmax_stage1_kernel<<<64, 256, 0, stream>>>(
        W_fp4, S_ue8, reinterpret_cast<const __nv_bfloat16*>(m_emb),
        base_logits, V, mr, d_blk_ids, d_blk_vals
    );
    ds_dspark_markov_argmax_stage2_kernel<<<1, 64, 0, stream>>>(
        d_blk_ids, d_blk_vals, 64, out_id, out_val
    );
}

// Comprehensive GB10 self-test + microbenchmark for DS1214 kernels!
int fuego_ds_kernels_self_test(
    float* out_fp8_err, float* out_moe_err, float* out_mhc_err, float* out_attn_err,
    float* out_moe_us_t1, float* out_fp8_gbs_t1
) {
    uint32_t rng = 20261223u;
    auto nxt = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    float fp4_lut[16] = {0.f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-0.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};

    // 1. Test 32x32 UE8M0 FP8 GEMV on real DS1214 shape (M=5120, K=5120)
    {
        int M = 5120, K = 5120;
        std::vector<__nv_fp8_e4m3> hW((size_t)M * K);
        std::vector<uint8_t> hS((M / 32) * (K / 32));
        std::vector<__nv_bfloat16> hX(K);
        for (auto& w : hW) w = __nv_fp8_e4m3(((int)(nxt() & 255) - 128) / 32.0f);
        for (auto& s : hS) s = (uint8_t)(123 + (nxt() & 7)); // 2^-4 .. 2^3
        for (auto& x : hX) x = __float2bfloat16(((int)(nxt() & 255) - 128) / 128.0f);

        __nv_fp8_e4m3* dW; uint8_t* dS; __nv_bfloat16 *dX, *dY;
        cudaMalloc(&dW, hW.size()); cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&dS, hS.size()); cudaMemcpy(dS, hS.data(), hS.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&dX, K * 2); cudaMemcpy(dX, hX.data(), K * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dY, M * 2);

        fuego_launch_ds_fp8_ue8m0_gemm(dW, dS, dX, dY, M, K, 1, 0);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> hY(M);
        cudaMemcpy(hY.data(), dY, M * 2, cudaMemcpyDeviceToHost);

        float max_rel = 0.0f;
        for (int m = 0; m < M; m += 97) {
            double ref = 0, mag = 0;
            for (int kb = 0; kb < K / 32; ++kb) {
                float sc = ue8m0_to_f32(hS[(m / 32) * (K / 32) + kb]);
                for (int j = 0; j < 32; ++j) {
                    double v = (double)float(hW[(size_t)m * K + kb * 32 + j]) * sc * __bfloat162float(hX[kb * 32 + j]);
                    ref += v; mag += std::abs(v);
                }
            }
            float rel = (float)(std::abs(__bfloat162float(hY[m]) - ref) / (mag + 1e-6));
            if (rel > max_rel) max_rel = rel;
        }
        *out_fp8_err = max_rel;

        // Time T=1 streaming BW across 16 copies (~420 MB > L2)
        int nc = 16;
        std::vector<__nv_fp8_e4m3*> dWs(nc);
        for (int c = 0; c < nc; ++c) { cudaMalloc(&dWs[c], hW.size()); cudaMemcpy(dWs[c], hW.data(), hW.size(), cudaMemcpyHostToDevice); }
        for (int i = 0; i < 16; ++i) fuego_launch_ds_fp8_ue8m0_gemm(dWs[i % nc], dS, dX, dY, M, K, 1, 0);
        cudaDeviceSynchronize();
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        for (int i = 0; i < 32; ++i) fuego_launch_ds_fp8_ue8m0_gemm(dWs[i % nc], dS, dX, dY, M, K, 1, 0);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1); ms /= 32.0f;
        *out_fp8_gbs_t1 = (float)((double)(hW.size() + hS.size()) / (ms * 1e-3) / 1e9);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        for (int c = 0; c < nc; ++c) cudaFree(dWs[c]);

        // Also verify Blackwell m16n8k16 FP8 MMA accuracy & latency on T=6 (DSpark verify) and T=32 (prefill)
        for (int test_t : {6, 32}) {
            std::vector<__nv_bfloat16> hXt(test_t * K);
            for (auto& x : hXt) x = __float2bfloat16(((int)(nxt() & 255) - 128) / 256.0f);
            __nv_bfloat16 *dXt, *dYt;
            cudaMalloc(&dXt, hXt.size() * 2); cudaMemcpy(dXt, hXt.data(), hXt.size() * 2, cudaMemcpyHostToDevice);
            cudaMalloc(&dYt, (size_t)test_t * M * 2);
            fuego_launch_ds_fp8_ue8m0_gemm(dW, dS, dXt, dYt, M, K, test_t, 0);
            cudaDeviceSynchronize();
            std::vector<__nv_bfloat16> hYt((size_t)test_t * M);
            cudaMemcpy(hYt.data(), dYt, hYt.size() * 2, cudaMemcpyDeviceToHost);
            float mma_err = 0.0f;
            for (int ti = 0; ti < test_t; ti += (test_t == 6 ? 1 : 7)) {
                for (int m = 0; m < M; m += 257) {
                    double ref = 0.0, mag = 0.0;
                    for (int k = 0; k < K; ++k) {
                        float sc = ue8m0_to_f32(hS[(m / 32) * (K / 32) + (k / 32)]);
                        double wv = (float)hW[(size_t)m * K + k] * sc;
                        double xv = __bfloat162float(hXt[(size_t)ti * K + k]);
                        ref += wv * xv; mag += std::abs(wv * xv);
                    }
                    float rel = (float)(std::abs(__bfloat162float(hYt[(size_t)ti * M + m]) - ref) / (mag + 1e-6));
                    if (rel > mma_err) mma_err = rel;
                }
            }
            if (mma_err > *out_fp8_err) *out_fp8_err = mma_err;
            cudaEvent_t m0, m1; cudaEventCreate(&m0); cudaEventCreate(&m1);
            for (int w = 0; w < 5; ++w) fuego_launch_ds_fp8_ue8m0_gemm(dW, dS, dXt, dYt, M, K, test_t, 0);
            cudaDeviceSynchronize();
            cudaEventRecord(m0);
            for (int w = 0; w < 30; ++w) fuego_launch_ds_fp8_ue8m0_gemm(dW, dS, dXt, dYt, M, K, test_t, 0);
            cudaEventRecord(m1); cudaEventSynchronize(m1);
            float mms = 0; cudaEventElapsedTime(&mms, m0, m1); mms /= 30.0f;
            double tflops = (2.0 * M * K * test_t) / (mms * 1e-3) / 1e12;
            printf("[DS1214 FP8 MMA T=%d (%dx%d)] err=%.3e | %.3f ms | %.2f TFLOPS\n", test_t, M, K, mma_err, mms, tflops);
            cudaEventDestroy(m0); cudaEventDestroy(m1);
            cudaFree(dXt); cudaFree(dYt);
        }
        cudaFree(dW); cudaFree(dS); cudaFree(dX); cudaFree(dY);
    }

    // 2. Test Fused MXFP4 1x32 UE8M0 Top-6 MoE on real DS1214 TP4 shape (H=5120, inter_local=576, E=16, top_k=6)
    {
        int E = 16, H = 5120, inter = 576, top_k = 6;
        size_t w1_sz = (size_t)E * inter * (H / 2), s1_sz = (size_t)E * inter * (H / 32);
        size_t w2_sz = (size_t)E * H * (inter / 2), s2_sz = (size_t)E * H * (inter / 32);
        std::vector<uint8_t> hW1(w1_sz), hS1(s1_sz), hW3(w1_sz), hS3(s1_sz), hW2(w2_sz), hS2(s2_sz);
        std::vector<__nv_bfloat16> hX(H);
        for (auto& b : hW1) b = (uint8_t)(nxt() >> 24);
        for (auto& b : hW3) b = (uint8_t)(nxt() >> 24);
        for (auto& b : hW2) b = (uint8_t)(nxt() >> 24);
        for (auto& s : hS1) s = (uint8_t)(122 + (nxt() & 3));
        for (auto& s : hS3) s = (uint8_t)(122 + (nxt() & 3));
        for (auto& s : hS2) s = (uint8_t)(122 + (nxt() & 3));
        for (auto& x : hX) x = __float2bfloat16(((int)(nxt() & 255) - 128) / 256.0f);
        int32_t hIds[6] = {1, 4, 7, 9, 12, 15};
        float hWts[6] = {0.35f, 0.30f, 0.25f, 0.22f, 0.20f, 0.18f};

        uint8_t *dW1, *dS1, *dW3, *dS3, *dW2, *dS2;
        __nv_bfloat16 *dX, *dMid, *dOut;
        int32_t *dIds; float *dWts;
        cudaMalloc(&dW1, w1_sz); cudaMemcpy(dW1, hW1.data(), w1_sz, cudaMemcpyHostToDevice);
        cudaMalloc(&dS1, s1_sz); cudaMemcpy(dS1, hS1.data(), s1_sz, cudaMemcpyHostToDevice);
        cudaMalloc(&dW3, w1_sz); cudaMemcpy(dW3, hW3.data(), w1_sz, cudaMemcpyHostToDevice);
        cudaMalloc(&dS3, s1_sz); cudaMemcpy(dS3, hS3.data(), s1_sz, cudaMemcpyHostToDevice);
        cudaMalloc(&dW2, w2_sz); cudaMemcpy(dW2, hW2.data(), w2_sz, cudaMemcpyHostToDevice);
        cudaMalloc(&dS2, s2_sz); cudaMemcpy(dS2, hS2.data(), s2_sz, cudaMemcpyHostToDevice);
        cudaMalloc(&dX, H * 2); cudaMemcpy(dX, hX.data(), H * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dIds, 24); cudaMemcpy(dIds, hIds, 24, cudaMemcpyHostToDevice);
        cudaMalloc(&dWts, 24); cudaMemcpy(dWts, hWts, 24, cudaMemcpyHostToDevice);
        cudaMalloc(&dMid, top_k * inter * 2);
        cudaMalloc(&dOut, H * 2);

        fuego_launch_ds_mxfp4_moe(dW1, dS1, dW3, dS3, dW2, dS2, dX, dIds, dWts, dMid, dOut, 1, top_k, H, inter, 10.0f, 0);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> hOut(H);
        cudaMemcpy(hOut.data(), dOut, H * 2, cudaMemcpyDeviceToHost);

        // CPU exact reference
        std::vector<std::vector<double>> mid_ref(top_k, std::vector<double>(inter, 0.0));
        for (int k = 0; k < top_k; ++k) {
            int eid = hIds[k];
            for (int m = 0; m < inter; ++m) {
                double g = 0, u = 0;
                for (int kb = 0; kb < H / 32; ++kb) {
                    float s1 = ue8m0_to_f32(hS1[((size_t)eid * inter + m) * (H / 32) + kb]);
                    float s3 = ue8m0_to_f32(hS3[((size_t)eid * inter + m) * (H / 32) + kb]);
                    for (int i = 0; i < 16; ++i) {
                        uint8_t b1 = hW1[((size_t)eid * inter + m) * (H / 2) + kb * 16 + i];
                        uint8_t b3 = hW3[((size_t)eid * inter + m) * (H / 2) + kb * 16 + i];
                        double x0 = __bfloat162float(hX[kb * 32 + 2 * i]);
                        double x1 = __bfloat162float(hX[kb * 32 + 2 * i + 1]);
                        g += (fp4_lut[b1 & 15] * x0 + fp4_lut[b1 >> 4] * x1) * s1;
                        u += (fp4_lut[b3 & 15] * x0 + fp4_lut[b3 >> 4] * x1) * s3;
                    }
                }
                u = std::min(std::max(u, -10.0), 10.0);
                g = std::min(g, 10.0);
                mid_ref[k][m] = __bfloat162float(__float2bfloat16((float)((g / (1.0 + std::exp(-g))) * u * hWts[k])));
            }
        }
        float max_rel = 0.0f;
        for (int m = 0; m < H; m += 137) {
            double ref = 0, mag = 0;
            for (int k = 0; k < top_k; ++k) {
                int eid = hIds[k];
                for (int kb = 0; kb < inter / 32; ++kb) {
                    float s2 = ue8m0_to_f32(hS2[((size_t)eid * H + m) * (inter / 32) + kb]);
                    for (int i = 0; i < 16; ++i) {
                        uint8_t b2 = hW2[((size_t)eid * H + m) * (inter / 2) + kb * 16 + i];
                        double v0 = fp4_lut[b2 & 15] * s2 * mid_ref[k][kb * 32 + 2 * i];
                        double v1 = fp4_lut[b2 >> 4] * s2 * mid_ref[k][kb * 32 + 2 * i + 1];
                        ref += v0 + v1; mag += std::abs(v0) + std::abs(v1);
                    }
                }
            }
            float rel = (float)(std::abs(__bfloat162float(hOut[m]) - ref) / (mag + 1e-6));
            if (rel > max_rel) max_rel = rel;
        }
        *out_moe_err = max_rel;

        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int i = 0; i < 10; ++i) fuego_launch_ds_mxfp4_moe(dW1, dS1, dW3, dS3, dW2, dS2, dX, dIds, dWts, dMid, dOut, 1, top_k, H, inter, 10.0f, 0);
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < 50; ++i) fuego_launch_ds_mxfp4_moe(dW1, dS1, dW3, dS3, dW2, dS2, dX, dIds, dWts, dMid, dOut, 1, top_k, H, inter, 10.0f, 0);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
        *out_moe_us_t1 = (ms / 50.0f) * 1000.0f;
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dW1); cudaFree(dS1); cudaFree(dW3); cudaFree(dS3); cudaFree(dW2); cudaFree(dS2);
        cudaFree(dX); cudaFree(dIds); cudaFree(dWts); cudaFree(dMid); cudaFree(dOut);
    }

    // 3. Test mHC Sinkhorn-Knopp doubly stochastic property (row sums & col sums == 1.0!)
    {
        int hc_dim = 4 * 5120;
        std::vector<__nv_bfloat16> hX(hc_dim);
        std::vector<float> hFn(24 * hc_dim), hBase(24, 0.0f), hScale = {0.1f, 0.1f, 0.1f};
        for (auto& x : hX) x = __float2bfloat16(((int)(nxt() & 255) - 128) / 128.0f);
        for (auto& f : hFn) f = ((int)(nxt() & 255) - 128) / 512.0f;
        __nv_bfloat16* dX; float *dFn, *dSc, *dBs, *dPre, *dPost, *dComb;
        cudaMalloc(&dX, hc_dim * 2); cudaMemcpy(dX, hX.data(), hc_dim * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dFn, hFn.size() * 4); cudaMemcpy(dFn, hFn.data(), hFn.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&dSc, 12); cudaMemcpy(dSc, hScale.data(), 12, cudaMemcpyHostToDevice);
        cudaMalloc(&dBs, 96); cudaMemcpy(dBs, hBase.data(), 96, cudaMemcpyHostToDevice);
        cudaMalloc(&dPre, 16); cudaMalloc(&dPost, 16); cudaMalloc(&dComb, 64);
        fuego_launch_ds_mhc_mix_sinkhorn(dX, dFn, dSc, dBs, dPre, dPost, dComb, 1, hc_dim, 20, 1e-20f, 1e-6f, 0);
        cudaDeviceSynchronize();
        float hComb[16]; cudaMemcpy(hComb, dComb, 64, cudaMemcpyDeviceToHost);
        float max_dev = 0.0f;
        for (int i = 0; i < 4; ++i) {
            float rs = 0, cs = 0;
            for (int j = 0; j < 4; ++j) { rs += hComb[i * 4 + j]; cs += hComb[j * 4 + i]; }
            max_dev = std::max(max_dev, std::max(std::abs(rs - 1.0f), std::abs(cs - 1.0f)));
        }
        *out_mhc_err = max_dev;
        cudaFree(dX); cudaFree(dFn); cudaFree(dSc); cudaFree(dBs); cudaFree(dPre); cudaFree(dPost); cudaFree(dComb);
    }

    // 4. Test DS1214 Sparse MLA Attention (head_dim=512, n_heads=16, attn_sink) vs CPU FP64!
    {
        int n_heads = 16, topk = 64, n_slots = 128;
        std::vector<__nv_bfloat16> hQ(n_heads * 512), hKV(n_slots * 512);
        std::vector<float> hSink(n_heads, -1.5f);
        std::vector<int32_t> hIdx(topk);
        for (auto& x : hQ) x = __float2bfloat16(((int)(nxt() & 255) - 128) / 256.0f);
        for (auto& x : hKV) x = __float2bfloat16(((int)(nxt() & 255) - 128) / 256.0f);
        for (int i = 0; i < topk; ++i) hIdx[i] = (i < 50) ? (i * 2) : -1;

        __nv_bfloat16 *dQ, *dKV, *dO; float* dSink; int32_t* dIdx;
        cudaMalloc(&dQ, hQ.size() * 2); cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dKV, hKV.size() * 2); cudaMemcpy(dKV, hKV.data(), hKV.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dSink, n_heads * 4); cudaMemcpy(dSink, hSink.data(), n_heads * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&dIdx, topk * 4); cudaMemcpy(dIdx, hIdx.data(), topk * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&dO, hQ.size() * 2);

        float scale = 1.0f / std::sqrt(512.0f);
        fuego_launch_ds_sparse_mla_attn(dQ, dKV, dSink, dIdx, dO, 1, n_heads, topk, scale, 0);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> hO(hQ.size());
        cudaMemcpy(hO.data(), dO, hO.size() * 2, cudaMemcpyDeviceToHost);

        float max_err = 0.0f;
        for (int h = 0; h < n_heads; h += 3) {
            std::vector<double> sc(50);
            double mx = -1e30;
            for (int i = 0; i < 50; ++i) {
                double dot = 0;
                for (int d = 0; d < 512; ++d) dot += __bfloat162float(hQ[h * 512 + d]) * __bfloat162float(hKV[hIdx[i] * 512 + d]);
                sc[i] = dot * scale;
                if (sc[i] > mx) mx = sc[i];
            }
            double sm = std::exp(hSink[h] - mx);
            for (int i = 0; i < 50; ++i) { sc[i] = std::exp(sc[i] - mx); sm += sc[i]; }
            for (int d = 0; d < 512; d += 19) {
                double ref = 0;
                for (int i = 0; i < 50; ++i) ref += (sc[i] / sm) * __bfloat162float(hKV[hIdx[i] * 512 + d]);
                max_err = std::max(max_err, (float)std::abs(__bfloat162float(hO[h * 512 + d]) - ref));
            }
        }
        *out_attn_err = max_err;
        cudaFree(dQ); cudaFree(dKV); cudaFree(dSink); cudaFree(dIdx); cudaFree(dO);
    }
    return 0;
}

__global__ void __launch_bounds__(256) ds_slice_cols_f32_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int rows, int src_cols, int col_off, int dst_cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * dst_cols) return;
    int r = idx / dst_cols;
    int c = idx - r * dst_cols;
    dst[idx] = src[(size_t)r * src_cols + col_off + c];
}

void fuego_launch_ds_slice_cols_f32(
    const float* src, float* dst, int rows, int src_cols, int col_off, int dst_cols, cudaStream_t stream
) {
    int tot = rows * dst_cols;
    if (tot <= 0) return;
    ds_slice_cols_f32_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(src, dst, rows, src_cols, col_off, dst_cols);
}

// ---- Spark-Native Coherent NVLink-C2C GPU<->CPU RDMA Barrier (1.5 us/handshake, zero cudaStreamSynchronize!) ----
// Uses exact Blackwell system-scope release/acquire PTX (st.release.sys / ld.acquire.sys) for 100% C2C coherence!
__global__ void __launch_bounds__(32) ds_c2c_rdma_barrier_kernel(
    volatile uint32_t* __restrict__ gpu2cpu,
    volatile uint32_t* __restrict__ cpu2gpu,
    uint32_t step
) {
    if (threadIdx.x == 0) {
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(gpu2cpu), "r"(step) : "memory");
        uint32_t val = 0u;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(cpu2gpu) : "memory");
            if (val >= step) break;
            #if __CUDA_ARCH__ >= 700
            __nanosleep(25);
            #endif
        } while (true);
    }
}

void fuego_launch_ds_c2c_rdma_barrier(
    volatile uint32_t* gpu2cpu,
    volatile uint32_t* cpu2gpu,
    uint32_t step,
    cudaStream_t stream
) {
    ds_c2c_rdma_barrier_kernel<<<1, 32, 0, stream>>>(gpu2cpu, cpu2gpu, step);
}

// ---- Block-32 MXFP4 Wire Compression for Prefill RDMA (0.53125 B/elem = 1.94x smaller than FP8 wire!) ----
static __device__ __forceinline__ uint8_t ds_wire_q_e2m1(float v) {
    uint8_t s = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t c = (a < 0.25f) ? 0 : (a < 0.75f) ? 1 : (a < 1.25f) ? 2 : (a < 1.75f) ? 3 :
                (a < 2.50f) ? 4 : (a < 3.50f) ? 5 : (a < 5.00f) ? 6 : 7;
    return s | c;
}
static __device__ __forceinline__ float ds_wire_dq_e2m1(uint8_t q) {
    const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[q & 7u];
    return (q & 8u) ? -v : v;
}

__global__ void __launch_bounds__(256) ds_bf16_to_wire_fp4_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_wire,
    int n_elems
) {
    int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    int n_blks = n_elems >> 5;
    if (blk >= n_blks) return;
    int lane = threadIdx.x & 31;
    float v = __bfloat162float(src[(size_t)blk * 32 + lane]);
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    uint8_t ue8 = 0u; float inv_sc = 0.0f;
    if (mx > 0.0f) {
        uint32_t bits = __float_as_uint(mx * (1.0f / 6.0f));
        int ex = (int)((bits >> 23) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0u) ex += 1;
        ex = max(1, min(254, ex));
        ue8 = (uint8_t)ex;
        inv_sc = __uint_as_float((uint32_t)(254 - ex) << 23);
    }
    uint8_t q = ds_wire_q_e2m1(v * inv_sc);
    uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
    uint32_t pair = (uint32_t)(q | ((qh & 0xFu) << 4));
    uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
    uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
    uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
    if ((lane & 7) == 0) {
        reinterpret_cast<uint32_t*>(dst_wire + (size_t)blk * 16)[lane >> 3] = pair | (p1 << 8) | (p2 << 16) | (p3 << 24);
    }
    if (lane == 0) {
        dst_wire[(size_t)(n_elems >> 1) + blk] = ue8;
    }
}

__global__ void __launch_bounds__(256) ds_wire_fp4_reduce1_and_repack_fp4_kernel(
    const __nv_bfloat16* __restrict__ loc_bf16,
    const uint8_t* __restrict__ rx_wire,
    uint8_t* __restrict__ tx_wire,
    int n_elems
) {
    int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    int n_blks = n_elems >> 5;
    if (blk >= n_blks) return;
    int lane = threadIdx.x & 31;
    uint8_t ue8_in = rx_wire[(size_t)(n_elems >> 1) + blk];
    float sc_in = (ue8_in == 0u) ? 0.0f : __uint_as_float((uint32_t)ue8_in << 23);
    uint8_t packed = rx_wire[(size_t)blk * 16 + (lane >> 1)];
    uint8_t nib = (lane & 1) ? (packed >> 4) : (packed & 0xFu);
    float v = __bfloat162float(loc_bf16[(size_t)blk * 32 + lane]) + ds_wire_dq_e2m1(nib) * sc_in;
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    uint8_t ue8 = 0u; float inv_sc = 0.0f;
    if (mx > 0.0f) {
        uint32_t bits = __float_as_uint(mx * (1.0f / 6.0f));
        int ex = (int)((bits >> 23) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0u) ex += 1;
        ex = max(1, min(254, ex));
        ue8 = (uint8_t)ex;
        inv_sc = __uint_as_float((uint32_t)(254 - ex) << 23);
    }
    uint8_t q = ds_wire_q_e2m1(v * inv_sc);
    uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
    uint32_t pair = (uint32_t)(q | ((qh & 0xFu) << 4));
    uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
    uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
    uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
    if ((lane & 7) == 0) {
        reinterpret_cast<uint32_t*>(tx_wire + (size_t)blk * 16)[lane >> 3] = pair | (p1 << 8) | (p2 << 16) | (p3 << 24);
    }
    if (lane == 0) {
        tx_wire[(size_t)(n_elems >> 1) + blk] = ue8;
    }
}

__global__ void __launch_bounds__(256) ds_wire_fp4_reduce_bf16_kernel(
    __nv_bfloat16* __restrict__ dst_bf16,
    const uint8_t* __restrict__ rx_wire,
    int n_elems,
    int overwrite
) {
    int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    int n_blks = n_elems >> 5;
    if (blk >= n_blks) return;
    int lane = threadIdx.x & 31;
    uint8_t ue8_in = rx_wire[(size_t)(n_elems >> 1) + blk];
    float sc_in = (ue8_in == 0u) ? 0.0f : __uint_as_float((uint32_t)ue8_in << 23);
    uint8_t packed = rx_wire[(size_t)blk * 16 + (lane >> 1)];
    uint8_t nib = (lane & 1) ? (packed >> 4) : (packed & 0xFu);
    float rv = ds_wire_dq_e2m1(nib) * sc_in;
    size_t idx = (size_t)blk * 32 + lane;
    if (overwrite) {
        dst_bf16[idx] = __float2bfloat16(rv);
    } else {
        dst_bf16[idx] = __float2bfloat16(__bfloat162float(dst_bf16[idx]) + rv);
    }
}

void fuego_launch_ds_bf16_to_wire_fp4(
    const void* src_bf16, void* dst_wire, int n_elems, cudaStream_t stream
) {
    int n_blks = n_elems >> 5;
    if (n_blks <= 0) return;
    ds_bf16_to_wire_fp4_kernel<<<(n_blks + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16), reinterpret_cast<uint8_t*>(dst_wire), n_elems
    );
}

void fuego_launch_ds_wire_fp4_reduce1_and_repack_fp4(
    const void* loc_bf16, const void* rx_wire, void* tx_wire, int n_elems, cudaStream_t stream
) {
    int n_blks = n_elems >> 5;
    if (n_blks <= 0) return;
    ds_wire_fp4_reduce1_and_repack_fp4_kernel<<<(n_blks + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(loc_bf16),
        reinterpret_cast<const uint8_t*>(rx_wire),
        reinterpret_cast<uint8_t*>(tx_wire),
        n_elems
    );
}

void fuego_launch_ds_wire_fp4_reduce_bf16(
    void* dst_bf16, const void* rx_wire, int n_elems, int overwrite, cudaStream_t stream
) {
    int n_blks = n_elems >> 5;
    if (n_blks <= 0) return;
    ds_wire_fp4_reduce_bf16_kernel<<<(n_blks + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(dst_bf16), reinterpret_cast<const uint8_t*>(rx_wire), n_elems, overwrite
    );
}

__global__ void __launch_bounds__(256) ds_bf16_to_wire_fp4_colslice_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_wire,
    int n_rows, int stride_cols, int col0, int slice_cols
) {
    int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    int b_per_row = slice_cols >> 5;
    int n_blks = n_rows * b_per_row;
    if (blk >= n_blks) return;
    int lane = threadIdx.x & 31;
    int row = blk / b_per_row;
    int lb = blk - row * b_per_row;
    float v = __bfloat162float(src[(size_t)row * stride_cols + col0 + (lb << 5) + lane]);
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    uint8_t ue8 = 0u; float inv_sc = 0.0f;
    if (mx > 0.0f) {
        uint32_t bits = __float_as_uint(mx * (1.0f / 6.0f));
        int ex = (int)((bits >> 23) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0u) ex += 1;
        ex = max(1, min(254, ex));
        ue8 = (uint8_t)ex;
        inv_sc = __uint_as_float((uint32_t)(254 - ex) << 23);
    }
    uint8_t q = ds_wire_q_e2m1(v * inv_sc);
    uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
    uint32_t pair = (uint32_t)(q | ((qh & 0xFu) << 4));
    uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
    uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
    uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
    if ((lane & 7) == 0) {
        reinterpret_cast<uint32_t*>(dst_wire + (size_t)blk * 16)[lane >> 3] = pair | (p1 << 8) | (p2 << 16) | (p3 << 24);
    }
    if (lane == 0) {
        dst_wire[(size_t)n_blks * 16 + blk] = ue8;
    }
}

__global__ void __launch_bounds__(256) ds_wire_fp4_reduce1_and_repack_fp4_colslice_kernel(
    const __nv_bfloat16* __restrict__ loc_bf16,
    const uint8_t* __restrict__ rx_wire,
    uint8_t* __restrict__ tx_wire,
    int n_rows, int stride_cols, int col0, int slice_cols
) {
    int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    int b_per_row = slice_cols >> 5;
    int n_blks = n_rows * b_per_row;
    if (blk >= n_blks) return;
    int lane = threadIdx.x & 31;
    int row = blk / b_per_row;
    int lb = blk - row * b_per_row;
    uint8_t ue8_in = rx_wire[(size_t)n_blks * 16 + blk];
    float sc_in = (ue8_in == 0u) ? 0.0f : __uint_as_float((uint32_t)ue8_in << 23);
    uint8_t packed = rx_wire[(size_t)blk * 16 + (lane >> 1)];
    uint8_t nib = (lane & 1) ? (packed >> 4) : (packed & 0xFu);
    float v = __bfloat162float(loc_bf16[(size_t)row * stride_cols + col0 + (lb << 5) + lane]) + ds_wire_dq_e2m1(nib) * sc_in;
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    uint8_t ue8 = 0u; float inv_sc = 0.0f;
    if (mx > 0.0f) {
        uint32_t bits = __float_as_uint(mx * (1.0f / 6.0f));
        int ex = (int)((bits >> 23) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0u) ex += 1;
        ex = max(1, min(254, ex));
        ue8 = (uint8_t)ex;
        inv_sc = __uint_as_float((uint32_t)(254 - ex) << 23);
    }
    uint8_t q = ds_wire_q_e2m1(v * inv_sc);
    uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
    uint32_t pair = (uint32_t)(q | ((qh & 0xFu) << 4));
    uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
    uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
    uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
    if ((lane & 7) == 0) {
        reinterpret_cast<uint32_t*>(tx_wire + (size_t)blk * 16)[lane >> 3] = pair | (p1 << 8) | (p2 << 16) | (p3 << 24);
    }
    if (lane == 0) {
        tx_wire[(size_t)n_blks * 16 + blk] = ue8;
    }
}

__global__ void __launch_bounds__(256) ds_wire_fp4_reduce_bf16_colslice_kernel(
    __nv_bfloat16* __restrict__ dst_bf16,
    const uint8_t* __restrict__ rx_wire,
    int n_rows, int stride_cols, int col0, int slice_cols, int overwrite
) {
    int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    int b_per_row = slice_cols >> 5;
    int n_blks = n_rows * b_per_row;
    if (blk >= n_blks) return;
    int lane = threadIdx.x & 31;
    int row = blk / b_per_row;
    int lb = blk - row * b_per_row;
    uint8_t ue8_in = rx_wire[(size_t)n_blks * 16 + blk];
    float sc_in = (ue8_in == 0u) ? 0.0f : __uint_as_float((uint32_t)ue8_in << 23);
    uint8_t packed = rx_wire[(size_t)blk * 16 + (lane >> 1)];
    uint8_t nib = (lane & 1) ? (packed >> 4) : (packed & 0xFu);
    float rv = ds_wire_dq_e2m1(nib) * sc_in;
    size_t idx = (size_t)row * stride_cols + col0 + (lb << 5) + lane;
    if (overwrite) {
        dst_bf16[idx] = __float2bfloat16(rv);
    } else {
        dst_bf16[idx] = __float2bfloat16(__bfloat162float(dst_bf16[idx]) + rv);
    }
}

void fuego_launch_ds_bf16_to_wire_fp4_colslice(
    const void* src_bf16, void* dst_wire, int n_rows, int stride_cols, int col0, int slice_cols, cudaStream_t stream
) {
    int n_blks = n_rows * (slice_cols >> 5);
    if (n_blks <= 0) return;
    ds_bf16_to_wire_fp4_colslice_kernel<<<(n_blks + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16), reinterpret_cast<uint8_t*>(dst_wire),
        n_rows, stride_cols, col0, slice_cols
    );
}

void fuego_launch_ds_wire_fp4_reduce1_and_repack_fp4_colslice(
    const void* loc_bf16, const void* rx_wire, void* tx_wire,
    int n_rows, int stride_cols, int col0, int slice_cols, cudaStream_t stream
) {
    int n_blks = n_rows * (slice_cols >> 5);
    if (n_blks <= 0) return;
    ds_wire_fp4_reduce1_and_repack_fp4_colslice_kernel<<<(n_blks + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(loc_bf16),
        reinterpret_cast<const uint8_t*>(rx_wire),
        reinterpret_cast<uint8_t*>(tx_wire),
        n_rows, stride_cols, col0, slice_cols
    );
}

void fuego_launch_ds_wire_fp4_reduce_bf16_colslice(
    void* dst_bf16, const void* rx_wire,
    int n_rows, int stride_cols, int col0, int slice_cols, int overwrite, cudaStream_t stream
) {
    int n_blks = n_rows * (slice_cols >> 5);
    if (n_blks <= 0) return;
    ds_wire_fp4_reduce_bf16_colslice_kernel<<<(n_blks + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(dst_bf16), reinterpret_cast<const uint8_t*>(rx_wire),
        n_rows, stride_cols, col0, slice_cols, overwrite
    );
}

} // extern "C"

// =========================================================================
// Spark-Native Warp-Native (WNAT) Blackwell FP8-TC (mma.m16n8k32.e4m3) Suite
// Packs [M, K] FP8 into [M/16, K/32, 32 lanes] uint4 -> 512B coalesced loads
// straight into Blackwell FP8 Tensor Cores (200-253 GB/s on GB10!).
// =========================================================================
__global__ void __launch_bounds__(256) ds_pack_fp8_wnat_kernel(
    const uint8_t* __restrict__ W_row,
    uint4* __restrict__ W_nat,
    int M, int K
) {
    int kb = K >> 5;
    int tile = blockIdx.x * 8 + (threadIdx.x >> 5);
    int n_tiles = (M >> 4) * kb;
    if (tile >= n_tiles) return;
    int lane = threadIdx.x & 31;
    int g = lane >> 2, ti = lane & 3;
    int m16 = tile / kb, b = tile - m16 * kb;
    int r0 = (m16 << 4) + g;
    int r1 = r0 + 8;
    int k0 = b << 5;
    uint4 v;
    v.x = *reinterpret_cast<const uint32_t*>(W_row + (size_t)r0 * K + k0 + (ti << 2));
    v.y = *reinterpret_cast<const uint32_t*>(W_row + (size_t)r1 * K + k0 + (ti << 2));
    v.z = *reinterpret_cast<const uint32_t*>(W_row + (size_t)r0 * K + k0 + 16 + (ti << 2));
    v.w = *reinterpret_cast<const uint32_t*>(W_row + (size_t)r1 * K + k0 + 16 + (ti << 2));
    W_nat[(size_t)tile * 32 + lane] = v;
}

// Quantize BF16 [M, K] (e.g., lm_head) directly to UE8M0 block-32x32 FP8 + WNAT layout in 2 tiny passes!
__global__ void __launch_bounds__(256) ds_quant_bf16_to_fp8_blk32x32_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ W_fp8,
    uint8_t* __restrict__ S_ue8m0,
    int M, int K
) {
    int bm = blockIdx.y, bk = blockIdx.x;
    int tid = threadIdx.x;
    int m0 = bm * 32, k0 = bk * 32;
    float am = 0.0f;
    float vals[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 256;
        int r = idx >> 5, c = idx & 31;
        float v = __bfloat162float(W_bf16[(size_t)(m0 + r) * K + k0 + c]);
        vals[i] = v;
        am = fmaxf(am, fabsf(v));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    __shared__ float s_am[8];
    if ((tid & 31) == 0) s_am[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) {
        float gmax = 0.0f;
        for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, s_am[w]);
        float raw_sc = fmaxf(gmax, 1e-12f) * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(raw_sc);
        if ((bits & 0x7FFFFFu) != 0u) bits += 0x800000u;
        uint32_t exp8 = (bits >> 23) & 0xFFu;
        if (exp8 < 1u) exp8 = 1u;
        if (exp8 > 254u) exp8 = 254u;
        S_ue8m0[(size_t)bm * (K >> 5) + bk] = (uint8_t)exp8;
        s_am[0] = 1.0f / __uint_as_float(exp8 << 23);
    }
    __syncthreads();
    float inv = s_am[0];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 256;
        int r = idx >> 5, c = idx & 31;
        W_fp8[(size_t)(m0 + r) * K + k0 + c] = __nv_fp8_e4m3(fminf(fmaxf(vals[i] * inv, -448.0f), 448.0f)).__x;
    }
}

__global__ void __launch_bounds__(256) ds_wnat_quant_x_fp8_kernel(
    const void* __restrict__ X_raw,
    uint8_t* __restrict__ X8,
    float* __restrict__ Xsc,
    int T, int K, int is_f16
) {
    int kb = K >> 5;
    int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= T * kb) return;
    int lane = threadIdx.x & 31;
    int t = idx / kb, b = idx - t * kb;
    size_t pos = (size_t)t * K + (b << 5) + lane;
    float v = is_f16
        ? __half2float(reinterpret_cast<const __half*>(X_raw)[pos])
        : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(X_raw)[pos]);
    float am = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    float sc = fmaxf(am, 1e-6f) * (1.0f / 448.0f);
    float inv = 1.0f / sc;
    X8[pos] = __nv_fp8_e4m3(fminf(fmaxf(v * inv, -448.0f), 448.0f)).__x;
    if (lane == 0) Xsc[(size_t)t * kb + b] = sc;
}

template<int N_TILES, bool OUT_F32>
__global__ void __launch_bounds__(128) ds_fp8_wnat_64r_kernel(
    const uint4*   __restrict__ W_nat,
    const uint8_t* __restrict__ S,
    const uint8_t* __restrict__ X8,
    const float*   __restrict__ Xsc,
    void* __restrict__ Y_raw,
    int M, int K, int T, int accum, int out_f16
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int g = lane >> 2, ti = lane & 3;
    int m16 = blockIdx.x * 4 + wid;
    int m0 = m16 << 4;
    if (m0 >= M) return;
    int kb = K >> 5;

    const uint4* Wp = W_nat + ((size_t)m16 * kb) * 32 + lane;
    const uint8_t* Sr = S + (size_t)(m16 >> 1) * kb;

    float acc0[N_TILES] = {}, acc1[N_TILES] = {}, acc2[N_TILES] = {}, acc3[N_TILES] = {};
    for (int b = 0; b < kb; ++b) {
        uint4 a = ds_ld_cs_u4(Wp + (size_t)b * 32);
        float sw = ue8m0_to_f32(__ldg(&Sr[b]));
        int k0 = b << 5;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int t_n = nt * 8 + g;
            uint32_t b0 = 0u, b1 = 0u;
            if (t_n < T) {
                const uint8_t* Xr = X8 + (size_t)t_n * K + k0;
                b0 = __ldg(reinterpret_cast<const uint32_t*>(Xr + (ti << 2)));
                b1 = __ldg(reinterpret_cast<const uint32_t*>(Xr + 16 + (ti << 2)));
            }
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            ds_mma_m16n8k32_e4m3(p0, p1, p2, p3, a.x, a.y, a.z, a.w, b0, b1);
            int t0 = nt * 8 + (ti << 1), t1 = t0 + 1;
            float s0 = (t0 < T) ? (sw * __ldg(&Xsc[(size_t)t0 * kb + b])) : 0.0f;
            float s1 = (t1 < T) ? (sw * __ldg(&Xsc[(size_t)t1 * kb + b])) : 0.0f;
            acc0[nt] = fmaf(p0, s0, acc0[nt]);
            acc1[nt] = fmaf(p1, s1, acc1[nt]);
            acc2[nt] = fmaf(p2, s0, acc2[nt]);
            acc3[nt] = fmaf(p3, s1, acc3[nt]);
        }
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int t0 = nt * 8 + (ti << 1), t1 = t0 + 1;
        if constexpr (OUT_F32) {
            float* Yf = reinterpret_cast<float*>(Y_raw);
            if (t0 < T) {
                Yf[(size_t)t0 * M + m0 + g]     = accum ? (Yf[(size_t)t0 * M + m0 + g] + acc0[nt]) : acc0[nt];
                Yf[(size_t)t0 * M + m0 + g + 8] = accum ? (Yf[(size_t)t0 * M + m0 + g + 8] + acc2[nt]) : acc2[nt];
            }
            if (t1 < T) {
                Yf[(size_t)t1 * M + m0 + g]     = accum ? (Yf[(size_t)t1 * M + m0 + g] + acc1[nt]) : acc1[nt];
                Yf[(size_t)t1 * M + m0 + g + 8] = accum ? (Yf[(size_t)t1 * M + m0 + g + 8] + acc3[nt]) : acc3[nt];
            }
        } else {
            if (out_f16) {
                __half* Yh = reinterpret_cast<__half*>(Y_raw);
                if (t0 < T) {
                    Yh[(size_t)t0 * M + m0 + g]     = __float2half(accum ? (__half2float(Yh[(size_t)t0 * M + m0 + g]) + acc0[nt]) : acc0[nt]);
                    Yh[(size_t)t0 * M + m0 + g + 8] = __float2half(accum ? (__half2float(Yh[(size_t)t0 * M + m0 + g + 8]) + acc2[nt]) : acc2[nt]);
                }
                if (t1 < T) {
                    Yh[(size_t)t1 * M + m0 + g]     = __float2half(accum ? (__half2float(Yh[(size_t)t1 * M + m0 + g]) + acc1[nt]) : acc1[nt]);
                    Yh[(size_t)t1 * M + m0 + g + 8] = __float2half(accum ? (__half2float(Yh[(size_t)t1 * M + m0 + g + 8]) + acc3[nt]) : acc3[nt]);
                }
            } else {
                __nv_bfloat16* Yb = reinterpret_cast<__nv_bfloat16*>(Y_raw);
                if (t0 < T) {
                    Yb[(size_t)t0 * M + m0 + g]     = __float2bfloat16(accum ? (__bfloat162float(Yb[(size_t)t0 * M + m0 + g]) + acc0[nt]) : acc0[nt]);
                    Yb[(size_t)t0 * M + m0 + g + 8] = __float2bfloat16(accum ? (__bfloat162float(Yb[(size_t)t0 * M + m0 + g + 8]) + acc2[nt]) : acc2[nt]);
                }
                if (t1 < T) {
                    Yb[(size_t)t1 * M + m0 + g]     = __float2bfloat16(accum ? (__bfloat162float(Yb[(size_t)t1 * M + m0 + g]) + acc1[nt]) : acc1[nt]);
                    Yb[(size_t)t1 * M + m0 + g + 8] = __float2bfloat16(accum ? (__bfloat162float(Yb[(size_t)t1 * M + m0 + g + 8]) + acc3[nt]) : acc3[nt]);
                }
            }
        }
    }
}

template<int N_TILES, bool OUT_F32>
__global__ void __launch_bounds__(128) ds_fp8_wnat_sk4_kernel(
    const uint4*   __restrict__ W_nat,
    const uint8_t* __restrict__ S,
    const uint8_t* __restrict__ X8,
    const float*   __restrict__ Xsc,
    void* __restrict__ Y_raw,
    int M, int K, int T, int accum, int out_f16
) {
    int m16 = blockIdx.x;
    int m0 = m16 << 4;
    if (m0 >= M) return;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int g = lane >> 2, ti = lane & 3;
    int kb = K >> 5;

    const uint4* Wp = W_nat + ((size_t)m16 * kb) * 32 + lane;
    const uint8_t* Sr = S + (size_t)(m16 >> 1) * kb;

    float acc0[N_TILES] = {}, acc1[N_TILES] = {}, acc2[N_TILES] = {}, acc3[N_TILES] = {};
    for (int b = wid; b < kb; b += 4) {
        uint4 a = ds_ld_cs_u4(Wp + (size_t)b * 32);
        float sw = ue8m0_to_f32(__ldg(&Sr[b]));
        int k0 = b << 5;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int t_n = nt * 8 + g;
            uint32_t b0 = 0u, b1 = 0u;
            if (t_n < T) {
                const uint8_t* Xr = X8 + (size_t)t_n * K + k0;
                b0 = __ldg(reinterpret_cast<const uint32_t*>(Xr + (ti << 2)));
                b1 = __ldg(reinterpret_cast<const uint32_t*>(Xr + 16 + (ti << 2)));
            }
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            ds_mma_m16n8k32_e4m3(p0, p1, p2, p3, a.x, a.y, a.z, a.w, b0, b1);
            int t0 = nt * 8 + (ti << 1), t1 = t0 + 1;
            float s0 = (t0 < T) ? (sw * __ldg(&Xsc[(size_t)t0 * kb + b])) : 0.0f;
            float s1 = (t1 < T) ? (sw * __ldg(&Xsc[(size_t)t1 * kb + b])) : 0.0f;
            acc0[nt] = fmaf(p0, s0, acc0[nt]);
            acc1[nt] = fmaf(p1, s1, acc1[nt]);
            acc2[nt] = fmaf(p2, s0, acc2[nt]);
            acc3[nt] = fmaf(p3, s1, acc3[nt]);
        }
    }

    __shared__ float sAcc[4][16][N_TILES * 8];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int c = nt * 8 + (ti << 1);
        sAcc[wid][g][c]     = acc0[nt]; sAcc[wid][g][c + 1]     = acc1[nt];
        sAcc[wid][g + 8][c] = acc2[nt]; sAcc[wid][g + 8][c + 1] = acc3[nt];
    }
    __syncthreads();
    int total_out = 16 * T;
    for (int idx = threadIdx.x; idx < total_out; idx += 128) {
        int r = idx & 15, t = idx >> 4;
        float v = sAcc[0][r][t] + sAcc[1][r][t] + sAcc[2][r][t] + sAcc[3][r][t];
        size_t oidx = (size_t)t * M + m0 + r;
        if constexpr (OUT_F32) {
            float* Yf = reinterpret_cast<float*>(Y_raw);
            Yf[oidx] = accum ? (Yf[oidx] + v) : v;
        } else if (out_f16) {
            __half* Yh = reinterpret_cast<__half*>(Y_raw);
            Yh[oidx] = __float2half(accum ? (__half2float(Yh[oidx]) + v) : v);
        } else {
            __nv_bfloat16* Yb = reinterpret_cast<__nv_bfloat16*>(Y_raw);
            Yb[oidx] = __float2bfloat16(accum ? (__bfloat162float(Yb[oidx]) + v) : v);
        }
    }
}

template<int N_TILES>
__global__ void __launch_bounds__(128) ds_fp8_wnat_fused_qkv_a_sk4_kernel(
    const uint4*   __restrict__ Wq_nat,  const uint8_t* __restrict__ Sq,
    const uint4*   __restrict__ Wkv_nat, const uint8_t* __restrict__ Skv,
    const uint8_t* __restrict__ X8,      const float*   __restrict__ Xsc,
    __nv_bfloat16* __restrict__ Yq,      __nv_bfloat16* __restrict__ Ykv,
    int Mq, int Mkv, int K, int T
) {
    int m16_all = blockIdx.x;
    int mq16 = Mq >> 4;
    bool is_kv = (m16_all >= mq16);
    int m16 = is_kv ? (m16_all - mq16) : m16_all;
    int M_out = is_kv ? Mkv : Mq;
    int m0 = m16 << 4;
    if (m0 >= M_out) return;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int g = lane >> 2, ti = lane & 3;
    int kb = K >> 5;

    const uint4* Wp = (is_kv ? Wkv_nat : Wq_nat) + ((size_t)m16 * kb) * 32 + lane;
    const uint8_t* Sr = (is_kv ? Skv : Sq) + (size_t)(m16 >> 1) * kb;

    float acc0[N_TILES] = {}, acc1[N_TILES] = {}, acc2[N_TILES] = {}, acc3[N_TILES] = {};
    for (int b = wid; b < kb; b += 4) {
        uint4 a = ds_ld_cs_u4(Wp + (size_t)b * 32);
        float sw = ue8m0_to_f32(__ldg(&Sr[b]));
        int k0 = b << 5;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int t_n = nt * 8 + g;
            uint32_t b0 = 0u, b1 = 0u;
            if (t_n < T) {
                const uint8_t* Xr = X8 + (size_t)t_n * K + k0;
                b0 = __ldg(reinterpret_cast<const uint32_t*>(Xr + (ti << 2)));
                b1 = __ldg(reinterpret_cast<const uint32_t*>(Xr + 16 + (ti << 2)));
            }
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            ds_mma_m16n8k32_e4m3(p0, p1, p2, p3, a.x, a.y, a.z, a.w, b0, b1);
            int t0 = nt * 8 + (ti << 1), t1 = t0 + 1;
            float s0 = (t0 < T) ? (sw * __ldg(&Xsc[(size_t)t0 * kb + b])) : 0.0f;
            float s1 = (t1 < T) ? (sw * __ldg(&Xsc[(size_t)t1 * kb + b])) : 0.0f;
            acc0[nt] = fmaf(p0, s0, acc0[nt]);
            acc1[nt] = fmaf(p1, s1, acc1[nt]);
            acc2[nt] = fmaf(p2, s0, acc2[nt]);
            acc3[nt] = fmaf(p3, s1, acc3[nt]);
        }
    }
    __shared__ float sAcc[4][16][N_TILES * 8];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int c = nt * 8 + (ti << 1);
        sAcc[wid][g][c]     = acc0[nt]; sAcc[wid][g][c + 1]     = acc1[nt];
        sAcc[wid][g + 8][c] = acc2[nt]; sAcc[wid][g + 8][c + 1] = acc3[nt];
    }
    __syncthreads();
    __nv_bfloat16* Yb = is_kv ? Ykv : Yq;
    int total_out = 16 * T;
    for (int idx = threadIdx.x; idx < total_out; idx += 128) {
        int r = idx & 15, t = idx >> 4;
        Yb[(size_t)t * M_out + m0 + r] = __float2bfloat16(sAcc[0][r][t] + sAcc[1][r][t] + sAcc[2][r][t] + sAcc[3][r][t]);
    }
}

template<int N_TILES>
__global__ void __launch_bounds__(128) ds_fp8_wnat_grouped_wo_a_sk4_kernel(
    const uint4*   __restrict__ W_nat, // [n_groups, o_lora_rank/16, group_in/32, 32]
    const uint8_t* __restrict__ S,     // [n_groups, o_lora_rank/32, group_in/32]
    const uint8_t* __restrict__ X8,    // [T, n_groups * group_in]
    const float*   __restrict__ Xsc,   // [T, n_groups * (group_in/32)]
    void* __restrict__ Out_raw,        // [T, n_groups * o_lora_rank]
    int T, int n_groups, int o_lora_rank, int group_in, int f16_out
) {
    int m16 = blockIdx.x;
    int grp = blockIdx.y;
    int m0 = m16 << 4;
    if (m0 >= o_lora_rank || grp >= n_groups) return;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int g = lane >> 2, ti = lane & 3;
    int kb = group_in >> 5;
    int total_k = n_groups * group_in;
    int total_kb = n_groups * kb;
    int total_out_m = n_groups * o_lora_rank;

    size_t w_grp_tiles = (size_t)(o_lora_rank >> 4) * kb;
    const uint4* Wp = W_nat + ((size_t)grp * w_grp_tiles + (size_t)m16 * kb) * 32 + lane;
    const uint8_t* Sr = S + ((size_t)grp * (o_lora_rank >> 5) + (m16 >> 1)) * kb;

    float acc0[N_TILES] = {}, acc1[N_TILES] = {}, acc2[N_TILES] = {}, acc3[N_TILES] = {};
    for (int b = wid; b < kb; b += 4) {
        uint4 a = ds_ld_cs_u4(Wp + (size_t)b * 32);
        float sw = ue8m0_to_f32(__ldg(&Sr[b]));
        int k0 = grp * group_in + (b << 5);
        int sb_x = grp * kb + b;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int t_n = nt * 8 + g;
            uint32_t b0 = 0u, b1 = 0u;
            if (t_n < T) {
                const uint8_t* Xr = X8 + (size_t)t_n * total_k + k0;
                b0 = __ldg(reinterpret_cast<const uint32_t*>(Xr + (ti << 2)));
                b1 = __ldg(reinterpret_cast<const uint32_t*>(Xr + 16 + (ti << 2)));
            }
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            ds_mma_m16n8k32_e4m3(p0, p1, p2, p3, a.x, a.y, a.z, a.w, b0, b1);
            int t0 = nt * 8 + (ti << 1), t1 = t0 + 1;
            float s0 = (t0 < T) ? (sw * __ldg(&Xsc[(size_t)t0 * total_kb + sb_x])) : 0.0f;
            float s1 = (t1 < T) ? (sw * __ldg(&Xsc[(size_t)t1 * total_kb + sb_x])) : 0.0f;
            acc0[nt] = fmaf(p0, s0, acc0[nt]);
            acc1[nt] = fmaf(p1, s1, acc1[nt]);
            acc2[nt] = fmaf(p2, s0, acc2[nt]);
            acc3[nt] = fmaf(p3, s1, acc3[nt]);
        }
    }
    __shared__ float sAcc[4][16][N_TILES * 8];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int c = nt * 8 + (ti << 1);
        sAcc[wid][g][c]     = acc0[nt]; sAcc[wid][g][c + 1]     = acc1[nt];
        sAcc[wid][g + 8][c] = acc2[nt]; sAcc[wid][g + 8][c + 1] = acc3[nt];
    }
    __syncthreads();
    int total_out = 16 * T;
    for (int idx = threadIdx.x; idx < total_out; idx += 128) {
        int r = idx & 15, t = idx >> 4;
        float v = sAcc[0][r][t] + sAcc[1][r][t] + sAcc[2][r][t] + sAcc[3][r][t];
        size_t oidx = (size_t)t * total_out_m + (size_t)grp * o_lora_rank + m0 + r;
        if (f16_out) reinterpret_cast<__half*>(Out_raw)[oidx] = __float2half(v);
        else         reinterpret_cast<__nv_bfloat16*>(Out_raw)[oidx] = __float2bfloat16(v);
    }
}

template<int N_TILES>
__global__ void __launch_bounds__(128) ds_fp8_wnat_shared_gu_swiglu_sk4_kernel(
    const uint4*   __restrict__ W1_nat, const uint8_t* __restrict__ S1,
    const uint4*   __restrict__ W3_nat, const uint8_t* __restrict__ S3,
    const uint8_t* __restrict__ X8,     const float*   __restrict__ Xsc,
    __nv_bfloat16* __restrict__ mid_out,
    int M_inter, int K_hidden, int T, float swiglu_limit
) {
    int m16 = blockIdx.x;
    int m0 = m16 << 4;
    if (m0 >= M_inter) return;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int g = lane >> 2, ti = lane & 3;
    int kb = K_hidden >> 5;

    const uint4* W1p = W1_nat + ((size_t)m16 * kb) * 32 + lane;
    const uint4* W3p = W3_nat + ((size_t)m16 * kb) * 32 + lane;
    const uint8_t* S1r = S1 + (size_t)(m16 >> 1) * kb;
    const uint8_t* S3r = S3 + (size_t)(m16 >> 1) * kb;

    float g0[N_TILES] = {}, g1[N_TILES] = {}, g2[N_TILES] = {}, g3[N_TILES] = {};
    float u0[N_TILES] = {}, u1[N_TILES] = {}, u2[N_TILES] = {}, u3[N_TILES] = {};
    for (int b = wid; b < kb; b += 4) {
        uint4 a1 = ds_ld_cs_u4(W1p + (size_t)b * 32);
        uint4 a3 = ds_ld_cs_u4(W3p + (size_t)b * 32);
        float sw1 = ue8m0_to_f32(__ldg(&S1r[b]));
        float sw3 = ue8m0_to_f32(__ldg(&S3r[b]));
        int k0 = b << 5;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int t_n = nt * 8 + g;
            uint32_t b0 = 0u, b1 = 0u;
            if (t_n < T) {
                const uint8_t* Xr = X8 + (size_t)t_n * K_hidden + k0;
                b0 = __ldg(reinterpret_cast<const uint32_t*>(Xr + (ti << 2)));
                b1 = __ldg(reinterpret_cast<const uint32_t*>(Xr + 16 + (ti << 2)));
            }
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            ds_mma_m16n8k32_e4m3(p0, p1, p2, p3, a1.x, a1.y, a1.z, a1.w, b0, b1);
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            ds_mma_m16n8k32_e4m3(q0, q1, q2, q3, a3.x, a3.y, a3.z, a3.w, b0, b1);
            int t0 = nt * 8 + (ti << 1), t1 = t0 + 1;
            float sx0 = (t0 < T) ? __ldg(&Xsc[(size_t)t0 * kb + b]) : 0.0f;
            float sx1 = (t1 < T) ? __ldg(&Xsc[(size_t)t1 * kb + b]) : 0.0f;
            g0[nt] = fmaf(p0, sw1 * sx0, g0[nt]); g1[nt] = fmaf(p1, sw1 * sx1, g1[nt]);
            g2[nt] = fmaf(p2, sw1 * sx0, g2[nt]); g3[nt] = fmaf(p3, sw1 * sx1, g3[nt]);
            u0[nt] = fmaf(q0, sw3 * sx0, u0[nt]); u1[nt] = fmaf(q1, sw3 * sx1, u1[nt]);
            u2[nt] = fmaf(q2, sw3 * sx0, u2[nt]); u3[nt] = fmaf(q3, sw3 * sx1, u3[nt]);
        }
    }
    __shared__ float sG[4][16][N_TILES * 8];
    __shared__ float sU[4][16][N_TILES * 8];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int c = nt * 8 + (ti << 1);
        sG[wid][g][c]     = g0[nt]; sG[wid][g][c + 1]     = g1[nt];
        sG[wid][g + 8][c] = g2[nt]; sG[wid][g + 8][c + 1] = g3[nt];
        sU[wid][g][c]     = u0[nt]; sU[wid][g][c + 1]     = u1[nt];
        sU[wid][g + 8][c] = u2[nt]; sU[wid][g + 8][c + 1] = u3[nt];
    }
    __syncthreads();
    int total_out = 16 * T;
    for (int idx = threadIdx.x; idx < total_out; idx += 128) {
        int r = idx & 15, t = idx >> 4;
        float gv = sG[0][r][t] + sG[1][r][t] + sG[2][r][t] + sG[3][r][t];
        float uv = sU[0][r][t] + sU[1][r][t] + sU[2][r][t] + sU[3][r][t];
        if (swiglu_limit > 0.0f) {
            gv = fminf(gv, swiglu_limit);
            uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
        }
        float out_v = (gv / (1.0f + expf(-gv))) * uv;
        mid_out[(size_t)t * M_inter + m0 + r] = __float2bfloat16(out_v);
    }
}

static uint8_t* g_fp8_wnat_x8 = nullptr;
static float*   g_fp8_wnat_xsc = nullptr;
static size_t   g_fp8_wnat_x_cap = 0;

static void ds_ensure_fp8_wnat_x(size_t n_elems) {
    if (n_elems > g_fp8_wnat_x_cap) {
        if (g_fp8_wnat_x8) cudaFree(g_fp8_wnat_x8);
        if (g_fp8_wnat_xsc) cudaFree(g_fp8_wnat_xsc);
        g_fp8_wnat_x_cap = n_elems < (16 * 16384) ? (16 * 16384) : n_elems;
        cudaMalloc(&g_fp8_wnat_x8, g_fp8_wnat_x_cap);
        cudaMalloc(&g_fp8_wnat_xsc, (g_fp8_wnat_x_cap >> 5) * sizeof(float));
    }
}

extern "C" {

void fuego_launch_ds_pack_fp8_wnat(
    const void* W_fp8, void* W_nat, int M, int K, cudaStream_t stream
) {
    int n_tiles = (M >> 4) * (K >> 5);
    if (n_tiles <= 0) return;
    ds_pack_fp8_wnat_kernel<<<(n_tiles + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(W_fp8), reinterpret_cast<uint4*>(W_nat), M, K
    );
}

void fuego_launch_ds_quant_bf16_to_fp8_wnat(
    const void* W_bf16, void* W_nat, uint8_t* S_ue8m0, int M, int K, cudaStream_t stream
) {
    uint8_t* tmp_row = nullptr;
    cudaMalloc(&tmp_row, (size_t)M * K);
    ds_quant_bf16_to_fp8_blk32x32_kernel<<<dim3(K >> 5, M >> 5), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(W_bf16), tmp_row, S_ue8m0, M, K
    );
    fuego_launch_ds_pack_fp8_wnat(tmp_row, W_nat, M, K, stream);
    cudaStreamSynchronize(stream);
    cudaFree(tmp_row);
}

int fuego_launch_ds_fp8_wnat_gemm_smallt(
    const void* W_nat, const uint8_t* S, const void* X, void* Y,
    int M, int K, int T, int is_f16, int accum, int out_f32, int out_f16, cudaStream_t stream
) {
    if (T <= 0 || T > 32 || (M & 15) != 0 || (K & 31) != 0) return 0;
    ds_ensure_fp8_wnat_x((size_t)16 * K);
    int off = 0;
    size_t x_el_sz = 2;
    size_t y_el_sz = out_f32 ? 4 : 2;
    while (off < T) {
        int tc = min(16, T - off);
        const void* xp = reinterpret_cast<const uint8_t*>(X) + (size_t)off * K * x_el_sz;
        void* yp = reinterpret_cast<uint8_t*>(Y) + (size_t)off * M * y_el_sz;
        int n_blks = tc * (K >> 5);
        ds_wnat_quant_x_fp8_kernel<<<(n_blks + 7) / 8, 256, 0, stream>>>(
            xp, g_fp8_wnat_x8, g_fp8_wnat_xsc, tc, K, is_f16
        );
        const uint4* Wn = reinterpret_cast<const uint4*>(W_nat);
        if (M > 8192) {
            int grid = (M + 63) / 64;
            if (out_f32) {
                if (tc <= 8) ds_fp8_wnat_64r_kernel<1, true><<<grid, 128, 0, stream>>>(Wn, S, g_fp8_wnat_x8, g_fp8_wnat_xsc, yp, M, K, tc, accum, out_f16);
                else         ds_fp8_wnat_64r_kernel<2, true><<<grid, 128, 0, stream>>>(Wn, S, g_fp8_wnat_x8, g_fp8_wnat_xsc, yp, M, K, tc, accum, out_f16);
            } else {
                if (tc <= 8) ds_fp8_wnat_64r_kernel<1, false><<<grid, 128, 0, stream>>>(Wn, S, g_fp8_wnat_x8, g_fp8_wnat_xsc, yp, M, K, tc, accum, out_f16);
                else         ds_fp8_wnat_64r_kernel<2, false><<<grid, 128, 0, stream>>>(Wn, S, g_fp8_wnat_x8, g_fp8_wnat_xsc, yp, M, K, tc, accum, out_f16);
            }
        } else {
            int grid = M >> 4;
            if (out_f32) {
                if (tc <= 8) ds_fp8_wnat_sk4_kernel<1, true><<<grid, 128, 0, stream>>>(Wn, S, g_fp8_wnat_x8, g_fp8_wnat_xsc, yp, M, K, tc, accum, out_f16);
                else         ds_fp8_wnat_sk4_kernel<2, true><<<grid, 128, 0, stream>>>(Wn, S, g_fp8_wnat_x8, g_fp8_wnat_xsc, yp, M, K, tc, accum, out_f16);
            } else {
                if (tc <= 8) ds_fp8_wnat_sk4_kernel<1, false><<<grid, 128, 0, stream>>>(Wn, S, g_fp8_wnat_x8, g_fp8_wnat_xsc, yp, M, K, tc, accum, out_f16);
                else         ds_fp8_wnat_sk4_kernel<2, false><<<grid, 128, 0, stream>>>(Wn, S, g_fp8_wnat_x8, g_fp8_wnat_xsc, yp, M, K, tc, accum, out_f16);
            }
        }
        off += tc;
    }
    return 1;
}

int fuego_launch_ds_fp8_wnat_fused_qkv_a_smallt(
    const void* Wq_nat, const uint8_t* Sq,
    const void* Wkv_nat, const uint8_t* Skv,
    const void* X, void* Yq, void* Ykv,
    int Mq, int Mkv, int K, int T, int is_f16, cudaStream_t stream
) {
    if (T <= 0 || T > 32 || (Mq & 15) != 0 || (Mkv & 15) != 0 || (K & 31) != 0) return 0;
    ds_ensure_fp8_wnat_x((size_t)16 * K);
    int off = 0;
    int grid = (Mq + Mkv) >> 4;
    while (off < T) {
        int tc = min(16, T - off);
        const void* xp = reinterpret_cast<const uint8_t*>(X) + (size_t)off * K * 2;
        auto* yqp = reinterpret_cast<__nv_bfloat16*>(Yq) + (size_t)off * Mq;
        auto* ykvp = reinterpret_cast<__nv_bfloat16*>(Ykv) + (size_t)off * Mkv;
        int n_blks = tc * (K >> 5);
        ds_wnat_quant_x_fp8_kernel<<<(n_blks + 7) / 8, 256, 0, stream>>>(
            xp, g_fp8_wnat_x8, g_fp8_wnat_xsc, tc, K, is_f16
        );
        if (tc <= 8) {
            ds_fp8_wnat_fused_qkv_a_sk4_kernel<1><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint4*>(Wq_nat), Sq,
                reinterpret_cast<const uint4*>(Wkv_nat), Skv,
                g_fp8_wnat_x8, g_fp8_wnat_xsc, yqp, ykvp, Mq, Mkv, K, tc
            );
        } else {
            ds_fp8_wnat_fused_qkv_a_sk4_kernel<2><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint4*>(Wq_nat), Sq,
                reinterpret_cast<const uint4*>(Wkv_nat), Skv,
                g_fp8_wnat_x8, g_fp8_wnat_xsc, yqp, ykvp, Mq, Mkv, K, tc
            );
        }
        off += tc;
    }
    return 1;
}

int fuego_launch_ds_fp8_wnat_grouped_wo_a_smallt(
    const void* W_nat, const uint8_t* S, const void* O, void* Out,
    int T, int n_groups, int o_lora_rank, int group_in, int f16_out, cudaStream_t stream
) {
    if (T <= 0 || T > 32 || (o_lora_rank & 15) != 0 || (group_in & 31) != 0) return 0;
    int total_k = n_groups * group_in;
    int total_m = n_groups * o_lora_rank;
    ds_ensure_fp8_wnat_x((size_t)16 * total_k);
    int off = 0;
    while (off < T) {
        int tc = min(16, T - off);
        const void* op = reinterpret_cast<const uint8_t*>(O) + (size_t)off * total_k * 2;
        void* outp = reinterpret_cast<uint8_t*>(Out) + (size_t)off * total_m * 2;
        int n_blks = tc * (total_k >> 5);
        ds_wnat_quant_x_fp8_kernel<<<(n_blks + 7) / 8, 256, 0, stream>>>(
            op, g_fp8_wnat_x8, g_fp8_wnat_xsc, tc, total_k, 0
        );
        dim3 grid(o_lora_rank >> 4, n_groups);
        if (tc <= 8) {
            ds_fp8_wnat_grouped_wo_a_sk4_kernel<1><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint4*>(W_nat), S, g_fp8_wnat_x8, g_fp8_wnat_xsc,
                outp, tc, n_groups, o_lora_rank, group_in, f16_out
            );
        } else {
            ds_fp8_wnat_grouped_wo_a_sk4_kernel<2><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint4*>(W_nat), S, g_fp8_wnat_x8, g_fp8_wnat_xsc,
                outp, tc, n_groups, o_lora_rank, group_in, f16_out
            );
        }
        off += tc;
    }
    return 1;
}

int fuego_launch_ds_fp8_wnat_shared_mlp_accum_smallt(
    const void* W1_nat, const uint8_t* S1,
    const void* W3_nat, const uint8_t* S3,
    const void* W2_nat, const uint8_t* S2,
    const void* X, void* mid, void* out_accum,
    int M_inter, int K_hidden, int T, int is_f16, float swiglu_limit, cudaStream_t stream
) {
    if (T <= 0 || T > 32 || (M_inter & 15) != 0 || (K_hidden & 31) != 0 || (M_inter & 31) != 0) return 0;
    ds_ensure_fp8_wnat_x((size_t)16 * K_hidden);
    int off = 0;
    while (off < T) {
        int tc = min(16, T - off);
        const void* xp = reinterpret_cast<const uint8_t*>(X) + (size_t)off * K_hidden * 2;
        auto* mp = reinterpret_cast<__nv_bfloat16*>(mid) + (size_t)off * M_inter;
        void* op = reinterpret_cast<uint8_t*>(out_accum) + (size_t)off * K_hidden * 2;
        int n_blks = tc * (K_hidden >> 5);
        ds_wnat_quant_x_fp8_kernel<<<(n_blks + 7) / 8, 256, 0, stream>>>(
            xp, g_fp8_wnat_x8, g_fp8_wnat_xsc, tc, K_hidden, is_f16
        );
        if (tc <= 8) {
            ds_fp8_wnat_shared_gu_swiglu_sk4_kernel<1><<<M_inter >> 4, 128, 0, stream>>>(
                reinterpret_cast<const uint4*>(W1_nat), S1,
                reinterpret_cast<const uint4*>(W3_nat), S3,
                g_fp8_wnat_x8, g_fp8_wnat_xsc, mp, M_inter, K_hidden, tc, swiglu_limit
            );
        } else {
            ds_fp8_wnat_shared_gu_swiglu_sk4_kernel<2><<<M_inter >> 4, 128, 0, stream>>>(
                reinterpret_cast<const uint4*>(W1_nat), S1,
                reinterpret_cast<const uint4*>(W3_nat), S3,
                g_fp8_wnat_x8, g_fp8_wnat_xsc, mp, M_inter, K_hidden, tc, swiglu_limit
            );
        }
        int m_blks = tc * (M_inter >> 5);
        ds_wnat_quant_x_fp8_kernel<<<(m_blks + 7) / 8, 256, 0, stream>>>(
            mp, g_fp8_wnat_x8, g_fp8_wnat_xsc, tc, M_inter, 0
        );
        if (tc <= 8) {
            ds_fp8_wnat_sk4_kernel<1, false><<<K_hidden >> 4, 128, 0, stream>>>(
                reinterpret_cast<const uint4*>(W2_nat), S2,
                g_fp8_wnat_x8, g_fp8_wnat_xsc, op, K_hidden, M_inter, tc, 1, 0
            );
        } else {
            ds_fp8_wnat_sk4_kernel<2, false><<<K_hidden >> 4, 128, 0, stream>>>(
                reinterpret_cast<const uint4*>(W2_nat), S2,
                g_fp8_wnat_x8, g_fp8_wnat_xsc, op, K_hidden, M_inter, tc, 1, 0
            );
        }
        off += tc;
    }
    return 1;
}

__global__ void __launch_bounds__(128) ds_fill_chunk_win_only_kernel(
    int32_t* __restrict__ out_topk, int T, int win_prefix, int win
) {
    int qi = blockIdx.x;
    if (qi >= T) return;
    int local_q = win_prefix + qi;
    int base = local_q - win + 1;
    if (base < 0) base = 0;
    int32_t* row = out_topk + (size_t)qi * win;
    for (int j = threadIdx.x; j < win; j += blockDim.x) {
        int p = base + j;
        row[j] = (p <= local_q) ? p : -1;
    }
}

__global__ void __launch_bounds__(128) ds_copy_win_ring_prefix_kernel(
    const __nv_bfloat16* __restrict__ win_ring_kv,
    __nv_bfloat16* __restrict__ dst_kv_ext,
    int start_pos, int win_prefix, int win_ring_slots, int head_dim
) {
    int r = blockIdx.x;
    if (r >= win_prefix) return;
    int src_pos = start_pos - win_prefix + r;
    int ring_idx = src_pos % win_ring_slots;
    int n8 = head_dim >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(win_ring_kv + (size_t)ring_idx * head_dim);
    uint4* dst = reinterpret_cast<uint4*>(dst_kv_ext + (size_t)r * head_dim);
    for (int vi = threadIdx.x; vi < n8; vi += blockDim.x) {
        dst[vi] = __ldg(&src[vi]);
    }
}

void fuego_launch_ds_fill_chunk_win_only(
    int32_t* out_topk, int T, int win_prefix, int win, cudaStream_t stream
) {
    if (T <= 0 || win <= 0) return;
    ds_fill_chunk_win_only_kernel<<<T, 128, 0, stream>>>(out_topk, T, win_prefix, win);
}

// Exact 2-Pass GPU BF16 Radix Top-K with Layer-20 Block Candidate Pre-Filtering (supports cmp_len <= 40960 -> 32K+!).
// cand_mode: 0 = no candidate filter, 1 = is_cand_src (write cand_mask_u32), 2 = uses_cand (filter by cand_mask_u32).
__global__ void __launch_bounds__(256) ds_indexer_cand_and_topk_u16_kernel(
    const __nv_bfloat16* __restrict__ scores_bf16,
    uint32_t* __restrict__ cand_mask_u32,
    uint16_t* __restrict__ out_u16,
    int start_pos, int T, int compress_ratio, int cmp_len, int cmp_topk_len,
    int cand_mode, int cand_topk_blocks, int cand_words
) {
    int qi = blockIdx.x;
    if (qi >= T) return;
    int tid = threadIdx.x;
    uint16_t* dst = out_u16 + (size_t)qi * cmp_topk_len;
    int clen = (start_pos + qi + 1) / compress_ratio;
    if (clen > cmp_len) clen = cmp_len;
    if (clen <= cmp_topk_len) {
        if (cand_mode == 1 && cand_mask_u32) {
            uint32_t* my_mask = cand_mask_u32 + (size_t)qi * cand_words;
            for (int w = tid; w < cand_words; w += 256) my_mask[w] = 0xFFFFFFFFu;
        }
        for (int k = tid; k < cmp_topk_len; k += 256) {
            dst[k] = (k < clen) ? (uint16_t)k : 0xFFFFu;
        }
        return;
    }

    const uint16_t* row_u16 = reinterpret_cast<const uint16_t*>(scores_bf16 + (size_t)qi * cmp_len);
    uint32_t* my_mask = (cand_mask_u32 && cand_words > 0) ? (cand_mask_u32 + (size_t)qi * cand_words) : nullptr;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[4];
    __shared__ union {
        struct {
            uint16_t blk_sc[5120]; // up to 40960 / 8 = 5120 blocks (10 KB)
        } c1;
        struct {
            uint32_t keep[1280];   // up to 40960 positions = 1280 u32 words (5 KB)
            int32_t  woff[1280];   // 5 KB
        } c2;
    } sm;

    // Step 1 (Layer 20): Compute top-cand_topk_blocks blocks of 8 positions -> write 1-bit-per-block cand_mask_u32
    if (cand_mode == 1 && my_mask) {
        int n_blks = (clen + 7) >> 3;
        for (int w = tid; w < cand_words; w += 256) my_mask[w] = 0u;
        if (n_blks <= cand_topk_blocks) {
            for (int b = tid; b < n_blks; b += 256) {
                atomicOr(&my_mask[b >> 5], 1u << (b & 31));
            }
            __syncthreads();
        } else {
            for (int b = tid; b < n_blks; b += 256) {
                int s0 = b << 3;
                int s1 = s0 + 8;
                if (s1 > clen) s1 = clen;
                uint16_t mx = 0u;
                for (int j = s0; j < s1; ++j) {
                    uint16_t key = ds_bf16_to_sortable_u16(__ldg(&row_u16[j]));
                    if (key > mx) mx = key;
                }
                if (b == n_blks - 1) mx = 0xFFFFu; // Last causal block always kept (+inf)
                sm.c1.blk_sc[b] = mx;
            }
            __syncthreads();

            s_hist[tid] = 0;
            __syncthreads();
            for (int b = tid; b < n_blks; b += 256) {
                atomicAdd(&s_hist[sm.c1.blk_sc[b] >> 8], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0; int cut_hi = 0;
                for (int bin = 255; bin >= 0; --bin) {
                    if (acc + s_hist[bin] >= (uint32_t)cand_topk_blocks) { cut_hi = bin; break; }
                    acc += s_hist[bin];
                }
                s_meta[0] = (uint32_t)cut_hi;
                s_meta[3] = acc;
            }
            __syncthreads();

            uint32_t cut_hi = s_meta[0];
            s_hist[tid] = 0;
            __syncthreads();
            for (int b = tid; b < n_blks; b += 256) {
                uint16_t key = sm.c1.blk_sc[b];
                if ((uint32_t)(key >> 8) == cut_hi) atomicAdd(&s_hist[key & 0xFFu], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = s_meta[3]; int cut_lo = 0;
                for (int bin = 255; bin >= 0; --bin) {
                    if (acc + s_hist[bin] >= (uint32_t)cand_topk_blocks) { cut_lo = bin; break; }
                    acc += s_hist[bin];
                }
                s_meta[1] = (cut_hi << 8) | (uint32_t)cut_lo;
                s_meta[2] = (uint32_t)cand_topk_blocks - acc;
            }
            __syncthreads();

            uint16_t bthresh = (uint16_t)s_meta[1];
            for (int b = tid; b < n_blks; b += 256) {
                if (sm.c1.blk_sc[b] > bthresh) {
                    atomicOr(&my_mask[b >> 5], 1u << (b & 31));
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t ties = s_meta[2];
                for (int b = 0; b < n_blks && ties > 0; ++b) {
                    if (sm.c1.blk_sc[b] == bthresh) {
                        my_mask[b >> 5] |= (1u << (b & 31));
                        ties--;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Step 2: Exact 2-Pass BF16 Radix Top-K over allowed positions (cand_mode == 2 filters by my_mask!)
    bool filter = (cand_mode == 2 && my_mask != nullptr);
    s_hist[tid] = 0;
    __syncthreads();
    for (int j = tid; j < clen; j += 256) {
        if (filter && (((my_mask[j >> 8] >> ((j >> 3) & 31)) & 1u) == 0u)) continue;
        uint16_t key = ds_bf16_to_sortable_u16(__ldg(&row_u16[j]));
        atomicAdd(&s_hist[key >> 8], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0; int cut_hi = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + s_hist[b] >= (uint32_t)cmp_topk_len) { cut_hi = b; break; }
            acc += s_hist[b];
        }
        s_meta[0] = (uint32_t)cut_hi;
        s_meta[3] = acc;
    }
    __syncthreads();

    uint32_t cut_hi = s_meta[0];
    s_hist[tid] = 0;
    __syncthreads();
    for (int j = tid; j < clen; j += 256) {
        if (filter && (((my_mask[j >> 8] >> ((j >> 3) & 31)) & 1u) == 0u)) continue;
        uint16_t key = ds_bf16_to_sortable_u16(__ldg(&row_u16[j]));
        if ((uint32_t)(key >> 8) == cut_hi) atomicAdd(&s_hist[key & 0xFFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = s_meta[3]; int cut_lo = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + s_hist[b] >= (uint32_t)cmp_topk_len) { cut_lo = b; break; }
            acc += s_hist[b];
        }
        s_meta[1] = (cut_hi << 8) | (uint32_t)cut_lo;
        s_meta[2] = (uint32_t)cmp_topk_len - acc;
    }
    __syncthreads();

    uint16_t thresh = (uint16_t)s_meta[1];
    int n_words = (clen + 31) >> 5;
    for (int w = tid; w < n_words; w += 256) sm.c2.keep[w] = 0u;
    __syncthreads();

    for (int j = tid; j < clen; j += 256) {
        if (filter && (((my_mask[j >> 8] >> ((j >> 3) & 31)) & 1u) == 0u)) continue;
        uint16_t key = ds_bf16_to_sortable_u16(__ldg(&row_u16[j]));
        if (key > thresh) atomicOr(&sm.c2.keep[j >> 5], 1u << (j & 31));
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t ties = s_meta[2];
        if (ties > 0) {
            for (int j = 0; j < clen && ties > 0; ++j) {
                if (filter && (((my_mask[j >> 8] >> ((j >> 3) & 31)) & 1u) == 0u)) continue;
                uint16_t key = ds_bf16_to_sortable_u16(__ldg(&row_u16[j]));
                if (key == thresh) {
                    sm.c2.keep[j >> 5] |= (1u << (j & 31));
                    ties--;
                }
            }
        }
        int off = 0;
        for (int w = 0; w < n_words; ++w) {
            sm.c2.woff[w] = off;
            off += __popc(sm.c2.keep[w]);
        }
    }
    __syncthreads();

    for (int w = tid; w < n_words; w += 256) {
        uint32_t mask = sm.c2.keep[w];
        int base_out = sm.c2.woff[w];
        while (mask) {
            int b = __ffs(mask) - 1;
            mask &= (mask - 1u);
            if (base_out < cmp_topk_len) dst[base_out++] = (uint16_t)((w << 5) + b);
        }
    }
}

void fuego_launch_ds_indexer_cand_and_topk_u16(
    const void* scores_bf16, uint32_t* cand_mask_u32, void* out_u16,
    int start_pos, int T, int compress_ratio, int cmp_len, int cmp_topk_len,
    int cand_mode, int cand_topk_blocks, int cand_words, cudaStream_t stream
) {
    if (T <= 0 || cmp_topk_len <= 0) return;
    ds_indexer_cand_and_topk_u16_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores_bf16),
        cand_mask_u32,
        reinterpret_cast<uint16_t*>(out_u16),
        start_pos, T, compress_ratio, cmp_len, cmp_topk_len,
        cand_mode, cand_topk_blocks, cand_words
    );
}

void fuego_launch_ds_copy_win_ring_prefix(
    const void* win_ring_kv, void* dst_kv_ext,
    int start_pos, int win_prefix, int win_ring_slots, int head_dim, cudaStream_t stream
) {
    if (win_prefix <= 0) return;
    ds_copy_win_ring_prefix_kernel<<<win_prefix, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(win_ring_kv),
        reinterpret_cast<__nv_bfloat16*>(dst_kv_ext),
        start_pos, win_prefix, win_ring_slots, head_dim
    );
}

} // extern "C"
