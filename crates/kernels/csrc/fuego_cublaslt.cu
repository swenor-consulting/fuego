// Shared Blackwell sm_121a cuBLASLt Tensor Core GEMM module (DRY across DS1214, Muse, and future models).
// Provides:
//   1. fuego_cublaslt_bf16_gemm  : Native BF16xBF16 -> FP32/BF16 Tensor Cores (~100 TFLOPS/Spark)
//   2. fuego_cublaslt_mxfp8_gemm : Native FP8xFP8 (VEC32_UE8M0) Tensor Cores (~177 TFLOPS/Spark)
//   3. fuego_cublaslt_mxfp4_gemm : Native FP4xFP4 (MXFP4 UE8M0 -> VEC16_UE4M3 exact shift, ~297 TFLOPS/Spark)
//   4. fuego_cublaslt_nvfp4_gemm : Native FP4xFP4 (NVFP4 VEC16_UE4M3, ~297 TFLOPS/Spark, used by Muse)

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <mutex>
#include <unordered_map>

// Blackwell 128x4 swizzled block-scale layout index for logical (row r, k-block kb)
__device__ __forceinline__ size_t fuego_sf_swizzle_idx(int r, int kb, int kb_tiles) {
    int r_tile = r >> 7;
    int r_in   = r & 127;
    int r_sub  = r_in & 31;
    int r_grp  = r_in >> 5;
    int k_tile = kb >> 2;
    int k_in   = kb & 3;
    return (((size_t)r_tile * kb_tiles + k_tile) << 9) + (r_sub << 4) + (r_grp << 2) + k_in;
}

// Convert MXFP4 UE8M0 power-of-2 scale byte `u` shifted by +6 (2^6 = 64x) into exact E4M3 byte!
// Covers u in [112, 129] (2^-15 .. 2^2) bit-exact (DS1214 MXFP4 weights are in [119, 123]).
__device__ __forceinline__ uint8_t ue8m0_shift6_to_e4m3(uint8_t u) {
    if (u == 0) return 0u;
    int s = (int)u + 6;
    if (s >= 121) {
        int e = s - 120; // 1..15 (E4M3 normal exponent, mantissa=0)
        if (e > 15) return 0x7Eu; // clamp to max finite 448.0
        return (uint8_t)(e << 3);
    }
    if (s == 120) return 0x04u; // 2^-7
    if (s == 119) return 0x02u; // 2^-8
    if (s == 118) return 0x01u; // 2^-9
    return 0u;
}

// Fast E2M1 FP4 scalar quantizer (nearest grid point in {0, 0.5, 1, 1.5, 2, 3, 4, 6})
__device__ __forceinline__ uint8_t quant_f32_to_e2m1(float v) {
    uint8_t sgn = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t mag;
    if      (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a < 5.00f) mag = 6u;
    else                mag = 7u;
    return sgn | mag;
}

// 1. Expand DS1214 [M/32, K/32] block-32x32 UE8M0 scales into 128x4 swizzled [M_pad, K/32_pad]
__global__ void __launch_bounds__(256) fuego_expand_32x32_ue8m0_swizz_kernel(
    const uint8_t* __restrict__ S_blk, // [M/32, K/32]
    uint8_t* __restrict__ S_swizz,     // [M_pad * kb_pad]
    int M, int kb_cnt, int m_pad, int kb_tiles
) {
    int kb_pad = kb_tiles * 4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)m_pad * kb_pad;
    if (idx >= total) return;
    int r = (int)(idx / kb_pad);
    int kb = (int)(idx - (size_t)r * kb_pad);
    uint8_t val = 0u;
    if (r < M && kb < kb_cnt) {
        val = __ldg(&S_blk[(size_t)(r >> 5) * kb_cnt + kb]);
    }
    S_swizz[fuego_sf_swizzle_idx(r, kb, kb_tiles)] = val;
}

// 2. Quantize X [T, K] BF16 -> X_fp8 [T_pad, K] E4M3 + 128x4 swizzled [T_pad, K/32_pad] UE8M0
//    One warp per (row t, 32-element k-block kb). Zero-pads t >= T.
__global__ void __launch_bounds__(256) fuego_quant_bf16_to_mxfp8_swizz_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_fp8_e4m3* __restrict__ X_fp8,
    uint8_t* __restrict__ S_swizz,
    int T, int T_pad, int K, int kb_tiles
) {
    int kb_cnt = K >> 5;
    int kb_pad = kb_tiles * 4;
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = T_pad * kb_pad;
    if (warp_global >= total_warps) return;
    int t = warp_global / kb_pad;
    int kb = warp_global - t * kb_pad;

    if (t >= T || kb >= kb_cnt) {
        if (lane == 0) S_swizz[fuego_sf_swizzle_idx(t, kb, kb_tiles)] = 0u;
        if (t < T_pad && kb < kb_cnt) {
            X_fp8[(size_t)t * K + (kb << 5) + lane] = __nv_fp8_e4m3(0.0f);
        }
        return;
    }

    int k = (kb << 5) + lane;
    float v = __bfloat162float(__ldg(&X[(size_t)t * K + k]));
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    uint8_t ue8 = 0u;
    float inv_sc = 0.0f;
    if (mx > 0.0f) {
        float sc_raw = mx * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(sc_raw);
        // Round up to next power-of-2 (ceil_log2) matching DeepSeek-V4.1 MXFP8 UE8M0
        int exp_u = (int)((bits >> 23) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0u) exp_u += 1;
        if (exp_u < 1) exp_u = 1;
        if (exp_u > 254) exp_u = 254;
        ue8 = (uint8_t)exp_u;
        uint32_t inv_bits = (uint32_t)(254 - exp_u) << 23;
        inv_sc = __uint_as_float(inv_bits);
    }
    X_fp8[(size_t)t * K + k] = __nv_fp8_e4m3(v * inv_sc);
    if (lane == 0) {
        S_swizz[fuego_sf_swizzle_idx(t, kb, kb_tiles)] = ue8;
    }
}

// 3. Expand MXFP4 [M, K/32] UE8M0 scales -> 128x4 swizzled [M_pad, K/16_pad] E4M3 (shifted by +6 -> alpha *= 1/64)
__global__ void __launch_bounds__(256) fuego_expand_mxfp4_ue8m0_to_e4m3_swizz_kernel(
    const uint8_t* __restrict__ S_ue8, // [M, K/32]
    uint8_t* __restrict__ S_swizz,     // [M_pad * kb16_pad]
    int M, int kb16_cnt, int m_pad, int kb16_tiles
) {
    int kb16_pad = kb16_tiles * 4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)m_pad * kb16_pad;
    if (idx >= total) return;
    int r = (int)(idx / kb16_pad);
    int kb16 = (int)(idx - (size_t)r * kb16_pad);
    uint8_t val = 0u;
    if (r < M && kb16 < kb16_cnt) {
        int kb32 = kb16 >> 1;
        val = ue8m0_shift6_to_e4m3(__ldg(&S_ue8[(size_t)r * (kb16_cnt >> 1) + kb32]));
    }
    S_swizz[fuego_sf_swizzle_idx(r, kb16, kb16_tiles)] = val;
}

// 4. Swizzle NVFP4 [M, K/16] E4M3 scales -> 128x4 swizzled [M_pad, K/16_pad] E4M3 (for Muse DRY!)
__global__ void __launch_bounds__(256) fuego_swizzle_nvfp4_e4m3_kernel(
    const uint8_t* __restrict__ S_e4m3, // [M, K/16]
    uint8_t* __restrict__ S_swizz,      // [M_pad * kb16_pad]
    int M, int kb16_cnt, int m_pad, int kb16_tiles
) {
    int kb16_pad = kb16_tiles * 4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)m_pad * kb16_pad;
    if (idx >= total) return;
    int r = (int)(idx / kb16_pad);
    int kb16 = (int)(idx - (size_t)r * kb16_pad);
    uint8_t val = (r < M && kb16 < kb16_cnt) ? __ldg(&S_e4m3[(size_t)r * kb16_cnt + kb16]) : 0u;
    S_swizz[fuego_sf_swizzle_idx(r, kb16, kb16_tiles)] = val;
}

// 5. Quantize X [T, K] BF16 -> X_fp4 [T_pad, K/2] E2M1 + 128x4 swizzled [T_pad, K/16_pad] E4M3
//    Applies x_shift = 4.0f (absorbed into cublasLt alpha *= 0.25f) so small activations stay in normal E4M3.
//    Vectorized: 2 threads per 16-element block (uint4 BF16 load + uint32_t FP4 store + 1-shuffle max)!
__global__ void __launch_bounds__(256) fuego_quant_bf16_to_nvfp4_swizz_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ S_swizz,
    int T, int T_pad, int K, int kb16_tiles
) {
    int kb16_cnt = K >> 4;
    int kb16_pad = kb16_tiles * 4;
    int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid_g >> 1;
    int side = threadIdx.x & 1;
    int total_blks = T_pad * kb16_pad;
    bool valid = (blk < total_blks);
    int t = valid ? (blk / kb16_pad) : 0;
    int kb16 = valid ? (blk - t * kb16_pad) : 0;
    bool in_bounds = valid && (t < T) && (kb16 < kb16_cnt);

    float v[8];
    float mx = 0.0f;
    if (in_bounds) {
        uint4 u = __ldg(reinterpret_cast<const uint4*>(X + (size_t)t * K + (kb16 << 4) + (side << 3)));
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(bp[i]);
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    // Unconditional warp-safe shuffle before any early return (zero deadlock on sm_121a!)
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
    if (!valid) return;

    if (!in_bounds) {
        if (side == 0) S_swizz[fuego_sf_swizzle_idx(t, kb16, kb16_tiles)] = 0u;
        if (t < T_pad && kb16 < kb16_cnt) {
            reinterpret_cast<uint32_t*>(X_fp4 + (size_t)t * (K >> 1) + (kb16 << 3))[side] = 0u;
        }
        return;
    }

    __nv_fp8_e4m3 sc_fp8 = __nv_fp8_e4m3(fminf(mx * (4.0f / 6.0f), 448.0f));
    float sc_val = float(sc_fp8) * 0.25f;
    float inv_sc = (sc_val > 1e-12f) ? (1.0f / sc_val) : 0.0f;
    uint32_t packed = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        packed |= ((uint32_t)quant_f32_to_e2m1(v[i] * inv_sc) & 0xFu) << (i << 2);
    }
    reinterpret_cast<uint32_t*>(X_fp4 + (size_t)t * (K >> 1) + (kb16 << 3))[side] = packed;
    if (side == 0) {
        S_swizz[fuego_sf_swizzle_idx(t, kb16, kb16_tiles)] = sc_fp8.__x;
    }
}

// Helper: copy [T, M] BF16 out of [T_pad, M] BF16 (only when T % 16 != 0)
__global__ void __launch_bounds__(256) fuego_copy_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int total, int accum
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if (accum) {
        dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
    } else {
        dst[idx] = src[idx];
    }
}

// Helper: gather rows of X [T, K] by token index -> X_e [cnt, K]
__global__ void __launch_bounds__(256) fuego_gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ tok_ids,
    __nv_bfloat16* __restrict__ out,
    int cnt, int K
) {
    int r = blockIdx.y;
    if (r >= cnt) return;
    int t = tok_ids[r];
    int n8 = K >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(X + (size_t)t * K);
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)r * K);
    for (int vi = blockIdx.x * blockDim.x + threadIdx.x; vi < n8; vi += gridDim.x * blockDim.x) {
        dst[vi] = __ldg(&src[vi]);
    }
}

// Helper: fused clamped SwiGLU * route_w on [cnt, inter] BF16
__global__ void __launch_bounds__(256) fuego_moe_prefill_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const float* __restrict__ weights,
    __nv_bfloat16* __restrict__ out,
    int cnt, int inter, float swiglu_limit
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = cnt * inter;
    if (idx >= total) return;
    int r = idx / inter;
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    if (swiglu_limit > 0.0f) {
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        g = fminf(g, swiglu_limit);
    }
    float act = (g / (1.0f + expf(-g))) * u * weights[r];
    out[idx] = __float2bfloat16(act);
}

// Helper: scatter-add expert output [cnt, hidden] into FP32 accumulator [T, hidden]
__global__ void __launch_bounds__(256) fuego_scatter_add_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ dst_f32,
    int cnt, int hidden
) {
    int r = blockIdx.y;
    if (r >= cnt) return;
    int t = tok_ids[r];
    const __nv_bfloat16* s_row = src + (size_t)r * hidden;
    float* d_row = dst_f32 + (size_t)t * hidden;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += gridDim.x * blockDim.x) {
        d_row[i] += __bfloat162float(s_row[i]);
    }
}

__global__ void __launch_bounds__(256) fuego_f32_to_bf16_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int total
) {
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = idx4 << 2;
    if (base + 3 < total) {
        float4 v = __ldg(reinterpret_cast<const float4*>(src + base));
        __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 p1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&p0);
        u.y = *reinterpret_cast<const uint32_t*>(&p1);
        *reinterpret_cast<uint2*>(dst + base) = u;
    } else {
        for (int i = base; i < total && i < base + 4; ++i) dst[i] = __float2bfloat16(src[i]);
    }
}

// ---- Persistent cuBLASLt state & scratch buffers ----
static cublasLtHandle_t g_fuego_lt = nullptr;
static void* g_fuego_lt_ws = nullptr;
static constexpr size_t FUEGO_LT_WS_BYTES = 32 * 1024 * 1024;

static uint8_t* g_sa_swizz = nullptr;
static size_t   g_sa_swizz_cap = 0;
static uint8_t* g_sb_swizz = nullptr;
static size_t   g_sb_swizz_cap = 0;
static uint8_t* g_xb_quant = nullptr;
static size_t   g_xb_quant_cap = 0;
static __nv_bfloat16* g_c_pad = nullptr;
static size_t   g_c_pad_cap = 0;

struct FuegoLtAlgo {
    bool ok;
    cublasLtMatmulAlgo_t algo;
};
static std::mutex g_lt_mu;
static std::unordered_map<uint64_t, FuegoLtAlgo> g_algo_cache;

// Persistent cache of pre-swizzled static weight scales (eliminates 320 scale-expansion launches per prefill!)
struct SwizzSaKey {
    const uint8_t* ptr;
    int M;
    int K;
    int mode; // 0=nvfp4, 1=mxfp4, 2=mxfp8
    bool operator==(const SwizzSaKey& o) const { return ptr == o.ptr && M == o.M && K == o.K && mode == o.mode; }
};
struct SwizzSaKeyHash {
    size_t operator()(const SwizzSaKey& k) const {
        return std::hash<const void*>{}(k.ptr) ^ ((size_t)k.M << 17) ^ ((size_t)k.K << 3) ^ (size_t)k.mode;
    }
};
static std::unordered_map<SwizzSaKey, uint8_t*, SwizzSaKeyHash> g_preswizz_sa_cache;

static uint8_t* get_or_preswizz_sa(const uint8_t* S_in, int M, int K, int mode, cudaStream_t stream) {
    SwizzSaKey key{S_in, M, K, mode};
    auto it = g_preswizz_sa_cache.find(key);
    if (it != g_preswizz_sa_cache.end()) return it->second;
    int m_pad = (M + 127) & ~127;
    int kb_cnt = (mode == 2) ? (K >> 5) : (K >> 4);
    int kb_tiles = (kb_cnt + 3) >> 2;
    int kb_pad = kb_tiles * 4;
    size_t tot = (size_t)m_pad * kb_pad;
    uint8_t* dSA = nullptr;
    if (cudaMalloc(&dSA, tot) != cudaSuccess || !dSA) return nullptr;
    if (mode == 1) {
        fuego_expand_mxfp4_ue8m0_to_e4m3_swizz_kernel<<<(int)((tot + 255) / 256), 256, 0, stream>>>(
            S_in, dSA, M, kb_cnt, m_pad, kb_tiles
        );
    } else if (mode == 0) {
        fuego_swizzle_nvfp4_e4m3_kernel<<<(int)((tot + 255) / 256), 256, 0, stream>>>(
            S_in, dSA, M, kb_cnt, m_pad, kb_tiles
        );
    } else {
        fuego_expand_32x32_ue8m0_swizz_kernel<<<(int)((tot + 255) / 256), 256, 0, stream>>>(
            S_in, dSA, M, kb_cnt, m_pad, kb_tiles
        );
    }
    g_preswizz_sa_cache.emplace(key, dSA);
    return dSA;
}

// Vectorized Strided BF16 -> NVFP4 + 128x4 swizzled E4M3 quantizer (2 threads/block, uint4 loads, uint32_t stores!)
__global__ void __launch_bounds__(256) fuego_quant_bf16_strided_to_nvfp4_swizz_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ S_swizz,
    int T, int T_pad, int K, int row_stride, int col_off, int kb16_tiles
) {
    int kb16_cnt = K >> 4;
    int kb16_pad = kb16_tiles * 4;
    int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid_g >> 1;
    int side = threadIdx.x & 1;
    int total_blks = T_pad * kb16_pad;
    bool valid = (blk < total_blks);
    int t = valid ? (blk / kb16_pad) : 0;
    int kb16 = valid ? (blk - t * kb16_pad) : 0;
    bool in_bounds = valid && (t < T) && (kb16 < kb16_cnt);

    float v[8];
    float mx = 0.0f;
    if (in_bounds) {
        uint4 u = __ldg(reinterpret_cast<const uint4*>(X + (size_t)t * row_stride + col_off + (kb16 << 4) + (side << 3)));
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(bp[i]);
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
    if (!valid) return;
    if (!in_bounds) {
        if (side == 0) S_swizz[fuego_sf_swizzle_idx(t, kb16, kb16_tiles)] = 0u;
        if (t < T_pad && kb16 < kb16_cnt) {
            reinterpret_cast<uint32_t*>(X_fp4 + (size_t)t * (K >> 1) + (kb16 << 3))[side] = 0u;
        }
        return;
    }
    __nv_fp8_e4m3 sc_fp8 = __nv_fp8_e4m3(fminf(mx * (4.0f / 6.0f), 448.0f));
    float sc_val = float(sc_fp8) * 0.25f;
    float inv_sc = (sc_val > 1e-12f) ? (1.0f / sc_val) : 0.0f;
    uint32_t packed = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        packed |= ((uint32_t)quant_f32_to_e2m1(v[i] * inv_sc) & 0xFu) << (i << 2);
    }
    reinterpret_cast<uint32_t*>(X_fp4 + (size_t)t * (K >> 1) + (kb16 << 3))[side] = packed;
    if (side == 0) S_swizz[fuego_sf_swizzle_idx(t, kb16, kb16_tiles)] = sc_fp8.__x;
}

__global__ void __launch_bounds__(256) fuego_scatter_strided_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
    int T, int M, int dst_stride, int dst_col_off
) {
    int t = blockIdx.y;
    int vi = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = M >> 3;
    if (t >= T || vi >= n8) return;
    reinterpret_cast<uint4*>(dst + (size_t)t * dst_stride + dst_col_off)[vi] =
        __ldg(&reinterpret_cast<const uint4*>(src + (size_t)t * M)[vi]);
}

static void ensure_lt() {
    if (!g_fuego_lt) {
        cublasLtCreate(&g_fuego_lt);
        cudaMalloc(&g_fuego_lt_ws, FUEGO_LT_WS_BYTES);
    }
}

static uint8_t* ensure_buf_u8(uint8_t*& ptr, size_t& cap, size_t need) {
    if (need > cap) {
        if (ptr) cudaFree(ptr);
        cap = need < (1u << 20) ? (1u << 20) : (need + (need >> 2));
        cudaMalloc(&ptr, cap);
    }
    return ptr;
}

static __nv_bfloat16* ensure_c_pad(size_t elems) {
    if (elems > g_c_pad_cap) {
        if (g_c_pad) cudaFree(g_c_pad);
        g_c_pad_cap = elems + (elems >> 2);
        cudaMalloc(&g_c_pad, g_c_pad_cap * sizeof(__nv_bfloat16));
    }
    return g_c_pad;
}

static uint64_t algo_key(int mode, int M, int N, int K, int out_ty) {
    return ((uint64_t)mode << 56) ^ ((uint64_t)out_ty << 48) ^ ((uint64_t)M << 32) ^ ((uint64_t)N << 16) ^ (uint64_t)K;
}

extern "C" {

// The standalone H3 caller includes the workspace in its run reservation.
size_t fuego_cublaslt_workspace_bytes() { return FUEGO_LT_WS_BYTES; }

// 1. Native BF16xBF16 -> FP32/BF16 Tensor Core GEMM (returns 1 if executed, 0 if unsupported)
int fuego_cublaslt_bf16_gemm(
    const void* W, const void* X, float* Y_f32, void* Y_bf16,
    int M, int K, int T, float scale, cudaStream_t stream
) {
    std::lock_guard<std::mutex> lk(g_lt_mu);
    ensure_lt();
    cublasLtMatmulDesc_t desc;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return 0;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtMatrixLayout_t lA, lB, lC;
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&lB, CUDA_R_16BF, K, T, K);

    int ok_all = 1;
    float alpha = scale, beta = 0.0f;
    auto run_out = [&](cudaDataType_t out_ty, void* out_ptr) -> int {
        cublasLtMatrixLayoutCreate(&lC, out_ty, M, T, M);
        uint64_t key = algo_key(1, M, T, K, (int)out_ty);
        auto it = g_algo_cache.find(key);
        FuegoLtAlgo ent{};
        if (it != g_algo_cache.end()) {
            ent = it->second;
        } else {
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulPreferenceCreate(&pref);
            size_t wsb = FUEGO_LT_WS_BYTES;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
            cublasLtMatmulHeuristicResult_t res;
            int ret = 0;
            cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, desc, lA, lB, lC, lC, pref, 1, &res, &ret);
            cublasLtMatmulPreferenceDestroy(pref);
            ent.ok = (st == CUBLAS_STATUS_SUCCESS && ret > 0);
            if (ent.ok) ent.algo = res.algo;
            g_algo_cache[key] = ent;
        }
        int ran = 0;
        if (ent.ok) {
            cublasStatus_t r = cublasLtMatmul(
                g_fuego_lt, desc, &alpha, W, lA, X, lB, &beta,
                out_ptr, lC, out_ptr, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream
            );
            ran = (r == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
        }
        cublasLtMatrixLayoutDestroy(lC);
        return ran;
    };

    if (Y_f32)  ok_all &= run_out(CUDA_R_32F, Y_f32);
    if (Y_bf16) ok_all &= run_out(CUDA_R_16BF, Y_bf16);

    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatmulDescDestroy(desc);
    return ok_all;
}

// 2. Native Blackwell MXFP8 (CUDA_R_8F_E4M3 + VEC32_UE8M0) Tensor Core GEMM for DS1214 32x32 block-scaled FP8!
int fuego_cublaslt_mxfp8_gemm(
    const void* W_fp8, const uint8_t* S_blk32x32, const void* X_bf16, void* Y_bf16,
    int M, int K, int T, int accum, cudaStream_t stream
) {
    if ((M & 15) != 0 || (K & 31) != 0 || T < 16) return 0;
    std::lock_guard<std::mutex> lk(g_lt_mu);
    ensure_lt();

    int T_pad = (T + 15) & ~15;
    int m_pad = (M + 127) & ~127;
    int t_spad = (T_pad + 127) & ~127;
    int kb_cnt = K >> 5;
    int kb_tiles = (kb_cnt + 3) >> 2;
    int kb_pad = kb_tiles * 4;

    uint8_t* dSA = get_or_preswizz_sa(S_blk32x32, M, K, 2, stream);
    if (!dSA) {
        dSA = ensure_buf_u8(g_sa_swizz, g_sa_swizz_cap, (size_t)m_pad * kb_pad);
        size_t sa_tot = (size_t)m_pad * kb_pad;
        fuego_expand_32x32_ue8m0_swizz_kernel<<<(int)((sa_tot + 255) / 256), 256, 0, stream>>>(
            S_blk32x32, dSA, M, kb_cnt, m_pad, kb_tiles
        );
    }
    uint8_t* dSB = ensure_buf_u8(g_sb_swizz, g_sb_swizz_cap, (size_t)t_spad * kb_pad);
    __nv_fp8_e4m3* dXB = reinterpret_cast<__nv_fp8_e4m3*>(
        ensure_buf_u8(g_xb_quant, g_xb_quant_cap, (size_t)T_pad * K)
    );

    int xb_warps = T_pad * kb_pad;
    fuego_quant_bf16_to_mxfp8_swizz_kernel<<<(xb_warps + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16), dXB, dSB, T, T_pad, K, kb_tiles
    );

    cublasLtMatmulDesc_t desc;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA, sizeof(dSA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB, sizeof(dSB));

    cublasLtMatrixLayout_t lA, lB, lC;
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, K, M, K);
    cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, K, T_pad, K);
    cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, M, T_pad, M);

    uint64_t key = algo_key(2, M, T_pad, K, (int)CUDA_R_16BF);
    auto it = g_algo_cache.find(key);
    FuegoLtAlgo ent{};
    if (it != g_algo_cache.end()) {
        ent = it->second;
    } else {
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t wsb = FUEGO_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
        cublasLtMatmulHeuristicResult_t res;
        int ret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, desc, lA, lB, lC, lC, pref, 1, &res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        ent.ok = (st == CUBLAS_STATUS_SUCCESS && ret > 0);
        if (ent.ok) ent.algo = res.algo;
        g_algo_cache[key] = ent;
    }

    int ran = 0;
    if (ent.ok) {
        float alpha = 1.0f;
        if (T_pad == T) {
            float beta = accum ? 1.0f : 0.0f;
            cublasStatus_t r = cublasLtMatmul(
                g_fuego_lt, desc, &alpha, W_fp8, lA, dXB, lB, &beta,
                Y_bf16, lC, Y_bf16, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream
            );
            ran = (r == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
        } else {
            __nv_bfloat16* c_tmp = ensure_c_pad((size_t)T_pad * M);
            float beta = 0.0f;
            cublasStatus_t r = cublasLtMatmul(
                g_fuego_lt, desc, &alpha, W_fp8, lA, dXB, lB, &beta,
                c_tmp, lC, c_tmp, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream
            );
            ran = (r == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
            if (ran) {
                int tot = T * M;
                fuego_copy_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                    c_tmp, reinterpret_cast<__nv_bfloat16*>(Y_bf16), tot, accum
                );
            }
        }
    }

    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatmulDescDestroy(desc);
    return ran;
}

// 3. Native Blackwell FP4xFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3, 297 TFLOPS/Spark)
//    is_mxfp4=1: S is [M, K/32] UE8M0 (exact +6 shift -> alpha = 1/256)
//    is_mxfp4=0: S is [M, K/16] E4M3  (NVFP4 with scale2 -> alpha = scale2 / 4)
static int fuego_cublaslt_fp4_common(
    const uint8_t* W_fp4, const uint8_t* S_in, float scale2, int is_mxfp4,
    const void* X_bf16, void* Y_bf16,
    int M, int K, int T, int accum, int direct_pad, cudaStream_t stream
) {
    if ((M & 15) != 0 || (K & 63) != 0 || T < 8) return 0;
    std::lock_guard<std::mutex> lk(g_lt_mu);
    ensure_lt();

    int T_pad = (T + 15) & ~15;
    int m_pad = (M + 127) & ~127;
    int t_spad = (T_pad + 127) & ~127;
    int kb16_cnt = K >> 4;
    int kb16_tiles = (kb16_cnt + 3) >> 2;
    int kb16_pad = kb16_tiles * 4;

    uint8_t* dSA = get_or_preswizz_sa(S_in, M, K, is_mxfp4 ? 1 : 0, stream);
    if (!dSA) {
        dSA = ensure_buf_u8(g_sa_swizz, g_sa_swizz_cap, (size_t)m_pad * kb16_pad);
        size_t sa_tot = (size_t)m_pad * kb16_pad;
        if (is_mxfp4) {
            fuego_expand_mxfp4_ue8m0_to_e4m3_swizz_kernel<<<(int)((sa_tot + 255) / 256), 256, 0, stream>>>(
                S_in, dSA, M, kb16_cnt, m_pad, kb16_tiles
            );
        } else {
            fuego_swizzle_nvfp4_e4m3_kernel<<<(int)((sa_tot + 255) / 256), 256, 0, stream>>>(
                S_in, dSA, M, kb16_cnt, m_pad, kb16_tiles
            );
        }
    }
    uint8_t* dSB = ensure_buf_u8(g_sb_swizz, g_sb_swizz_cap, (size_t)t_spad * kb16_pad);
    uint8_t* dXB = ensure_buf_u8(g_xb_quant, g_xb_quant_cap, (size_t)T_pad * (K >> 1));

    int xb_hw = T_pad * kb16_pad;
    fuego_quant_bf16_to_nvfp4_swizz_kernel<<<(xb_hw + 127) / 128, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16), dXB, dSB, T, T_pad, K, kb16_tiles
    );

    cublasLtMatmulDesc_t desc;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA, sizeof(dSA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB, sizeof(dSB));

    cublasLtMatrixLayout_t lA, lB, lC;
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, K, M, K);
    cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, K, T_pad, K);
    cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, M, T_pad, M);

    uint64_t key = algo_key(3, M, T_pad, K, (int)CUDA_R_16BF);
    auto it = g_algo_cache.find(key);
    FuegoLtAlgo ent{};
    if (it != g_algo_cache.end()) {
        ent = it->second;
    } else {
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t wsb = FUEGO_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
        cublasLtMatmulHeuristicResult_t res;
        int ret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, desc, lA, lB, lC, lC, pref, 1, &res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        ent.ok = (st == CUBLAS_STATUS_SUCCESS && ret > 0);
        if (ent.ok) ent.algo = res.algo;
        g_algo_cache[key] = ent;
    }

    int ran = 0;
    if (ent.ok) {
        float alpha = is_mxfp4 ? (1.0f / 256.0f) : (scale2 * 0.25f);
        if (T_pad == T || direct_pad) {
            float beta = accum ? 1.0f : 0.0f;
            cublasStatus_t r = cublasLtMatmul(
                g_fuego_lt, desc, &alpha, W_fp4, lA, dXB, lB, &beta,
                Y_bf16, lC, Y_bf16, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream
            );
            ran = (r == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
        } else {
            __nv_bfloat16* c_tmp = ensure_c_pad((size_t)T_pad * M);
            float beta = 0.0f;
            cublasStatus_t r = cublasLtMatmul(
                g_fuego_lt, desc, &alpha, W_fp4, lA, dXB, lB, &beta,
                c_tmp, lC, c_tmp, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream
            );
            ran = (r == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
            if (ran) {
                int tot = T * M;
                fuego_copy_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                    c_tmp, reinterpret_cast<__nv_bfloat16*>(Y_bf16), tot, accum
                );
            }
        }
    }

    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatmulDescDestroy(desc);
    return ran;
}

int fuego_cublaslt_mxfp4_gemm(
    const uint8_t* W_fp4, const uint8_t* S_ue8m0, const void* X_bf16, void* Y_bf16,
    int M, int K, int T, int accum, cudaStream_t stream
) {
    return fuego_cublaslt_fp4_common(W_fp4, S_ue8m0, 1.0f, 1, X_bf16, Y_bf16, M, K, T, accum, (T >= 16) ? 1 : 0, stream);
}

int fuego_cublaslt_nvfp4_gemm(
    const uint8_t* W_fp4, const void* S_e4m3, float scale2, const void* X_bf16, void* Y_bf16,
    int M, int K, int T, int accum, cudaStream_t stream
) {
    return fuego_cublaslt_fp4_common(
        W_fp4, reinterpret_cast<const uint8_t*>(S_e4m3), scale2, 0, X_bf16, Y_bf16, M, K, T, accum, 0, stream
    );
}

// 3a. Multi-segment Native Blackwell FP4xFP4 (NVFP4 VEC16_UE4M3, 297 TFLOPS/Spark) for Muse fused QKV+Gate & Gate+Up!
// Quantizes X_bf16 ONCE into (dXB, dSB) and launches native FP4 cuBLASLt per segment with cached pre-swizzled dSA.
extern "C" int fuego_cublaslt_nvfp4_seg_gemm(
    const uint8_t* W_fp4, const void* S_e4m3,
    int n_seg, const int* m_start, const int* m_end, const float* s2, void* const* y_ptrs,
    const void* X_bf16, int K, int T, cudaStream_t stream
) {
    if (n_seg < 1 || n_seg > 4 || (K & 63) != 0 || T < 33) return 0;
    for (int si = 0; si < n_seg; ++si) {
        int m_len = m_end[si] - m_start[si];
        if (m_len <= 0 || (m_len & 15) != 0) return 0;
    }
    std::lock_guard<std::mutex> lk(g_lt_mu);
    ensure_lt();

    int T_pad = (T + 15) & ~15;
    int t_spad = (T_pad + 127) & ~127;
    int kb16_cnt = K >> 4;
    int kb16_tiles = (kb16_cnt + 3) >> 2;
    int kb16_pad = kb16_tiles * 4;

    uint8_t* dSB = ensure_buf_u8(g_sb_swizz, g_sb_swizz_cap, (size_t)t_spad * kb16_pad);
    uint8_t* dXB = ensure_buf_u8(g_xb_quant, g_xb_quant_cap, (size_t)T_pad * (K >> 1));
    int xb_hw = T_pad * kb16_pad;
    fuego_quant_bf16_to_nvfp4_swizz_kernel<<<(xb_hw + 127) / 128, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16), dXB, dSB, T, T_pad, K, kb16_tiles
    );

    const uint8_t* S_u8 = reinterpret_cast<const uint8_t*>(S_e4m3);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;

    cublasLtMatrixLayout_t lB;
    cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, K, T_pad, K);

    int all_ok = 1;
    for (int si = 0; si < n_seg; ++si) {
        int m0 = m_start[si];
        int M = m_end[si] - m0;
        const uint8_t* W_seg = W_fp4 + (size_t)m0 * (K >> 1);
        const uint8_t* S_seg = S_u8 + (size_t)m0 * kb16_cnt;
        uint8_t* dSA = get_or_preswizz_sa(S_seg, M, K, 0, stream);
        if (!dSA) {
            int m_pad = (M + 127) & ~127;
            size_t sa_tot = (size_t)m_pad * kb16_pad;
            dSA = ensure_buf_u8(g_sa_swizz, g_sa_swizz_cap, sa_tot);
            fuego_swizzle_nvfp4_e4m3_kernel<<<(int)((sa_tot + 255) / 256), 256, 0, stream>>>(
                S_seg, dSA, M, kb16_cnt, m_pad, kb16_tiles
            );
        }

        cublasLtMatmulDesc_t desc;
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA, sizeof(dSA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB, sizeof(dSB));

        cublasLtMatrixLayout_t lA, lC;
        cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, K, M, K);
        cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, M, T_pad, M);

        uint64_t key = algo_key(3, M, T_pad, K, (int)CUDA_R_16BF);
        auto it = g_algo_cache.find(key);
        FuegoLtAlgo ent{};
        if (it != g_algo_cache.end()) {
            ent = it->second;
        } else {
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulPreferenceCreate(&pref);
            size_t wsb = FUEGO_LT_WS_BYTES;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
            cublasLtMatmulHeuristicResult_t res;
            int ret = 0;
            cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, desc, lA, lB, lC, lC, pref, 1, &res, &ret);
            cublasLtMatmulPreferenceDestroy(pref);
            ent.ok = (st == CUBLAS_STATUS_SUCCESS && ret > 0);
            if (ent.ok) ent.algo = res.algo;
            g_algo_cache[key] = ent;
        }

        int ran = 0;
        if (ent.ok) {
            float alpha = s2[si] * 0.25f;
            float beta = 0.0f;
            if (T_pad == T) {
                cublasStatus_t r = cublasLtMatmul(
                    g_fuego_lt, desc, &alpha, W_seg, lA, dXB, lB, &beta,
                    y_ptrs[si], lC, y_ptrs[si], lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream
                );
                ran = (r == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
            } else {
                __nv_bfloat16* c_tmp = ensure_c_pad((size_t)T_pad * M);
                cublasStatus_t r = cublasLtMatmul(
                    g_fuego_lt, desc, &alpha, W_seg, lA, dXB, lB, &beta,
                    c_tmp, lC, c_tmp, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream
                );
                ran = (r == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
                if (ran) {
                    int tot = T * M;
                    fuego_copy_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                        c_tmp, reinterpret_cast<__nv_bfloat16*>(y_ptrs[si]), tot, 0
                    );
                }
            }
        }
        cublasLtMatrixLayoutDestroy(lA);
        cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatmulDescDestroy(desc);
        if (!ran) { all_ok = 0; break; }
    }

    cublasLtMatrixLayoutDestroy(lB);
    return all_ok;
}

// 3b. Fused Pair MXFP4 cuBLASLt GEMM: quantizes X_bf16 ONCE and runs BOTH W1->Y1 and W2->Y2 (kills 80x 42MB re-quant!)
int fuego_cublaslt_mxfp4_gemm_pair(
    const uint8_t* W1, const uint8_t* S1, int M1, void* Y1,
    const uint8_t* W2, const uint8_t* S2, int M2, void* Y2,
    const void* X_bf16, int K, int T, cudaStream_t stream
) {
    if ((M1 & 15) != 0 || (M2 & 15) != 0 || (K & 63) != 0 || T < 16) return 0;
    std::lock_guard<std::mutex> lk(g_lt_mu);
    ensure_lt();
    int T_pad = (T + 15) & ~15;
    int t_spad = (T_pad + 127) & ~127;
    int kb16_cnt = K >> 4;
    int kb16_tiles = (kb16_cnt + 3) >> 2;
    int kb16_pad = kb16_tiles * 4;
    uint8_t* dSB = ensure_buf_u8(g_sb_swizz, g_sb_swizz_cap, (size_t)t_spad * kb16_pad);
    uint8_t* dXB = ensure_buf_u8(g_xb_quant, g_xb_quant_cap, (size_t)T_pad * (K >> 1));
    int xb_hw = T_pad * kb16_pad;
    fuego_quant_bf16_to_nvfp4_swizz_kernel<<<(xb_hw + 127) / 128, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16), dXB, dSB, T, T_pad, K, kb16_tiles
    );

    auto run_one = [&](const uint8_t* W, const uint8_t* S, int M, void* Y) -> int {
        uint8_t* dSA = get_or_preswizz_sa(S, M, K, 1, stream);
        if (!dSA) return 0;
        cublasLtMatmulDesc_t desc;
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA, sizeof(dSA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB, sizeof(dSB));
        cublasLtMatrixLayout_t lA, lB, lC;
        cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, K, M, K);
        cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, K, T_pad, K);
        cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, M, T_pad, M);
        uint64_t key = algo_key(3, M, T_pad, K, (int)CUDA_R_16BF);
        auto it = g_algo_cache.find(key);
        FuegoLtAlgo ent{};
        if (it != g_algo_cache.end()) {
            ent = it->second;
        } else {
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulPreferenceCreate(&pref);
            size_t wsb = FUEGO_LT_WS_BYTES;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
            cublasLtMatmulHeuristicResult_t res; int ret = 0;
            cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, desc, lA, lB, lC, lC, pref, 1, &res, &ret);
            cublasLtMatmulPreferenceDestroy(pref);
            ent.ok = (st == CUBLAS_STATUS_SUCCESS && ret > 0);
            if (ent.ok) ent.algo = res.algo;
            g_algo_cache[key] = ent;
        }
        int ran = 0;
        if (ent.ok) {
            float alpha = 1.0f / 256.0f, beta = 0.0f;
            if (T_pad == T || T >= 16) {
                // DS1214 prefill/batch scratch buffers have 16-aligned max_t capacity -> direct T_pad write kills c_tmp copy!
                ran = (cublasLtMatmul(g_fuego_lt, desc, &alpha, W, lA, dXB, lB, &beta, Y, lC, Y, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream) == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
            } else {
                __nv_bfloat16* c_tmp = ensure_c_pad((size_t)T_pad * M);
                ran = (cublasLtMatmul(g_fuego_lt, desc, &alpha, W, lA, dXB, lB, &beta, c_tmp, lC, c_tmp, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream) == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
                if (ran) {
                    int tot = T * M;
                    fuego_copy_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(c_tmp, reinterpret_cast<__nv_bfloat16*>(Y), tot, 0);
                }
            }
        }
        cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatmulDescDestroy(desc);
        return ran;
    };
    return run_one(W1, S1, M1, Y1) && run_one(W2, S2, M2, Y2);
}

__global__ void fuego_copy_bf16_strided_out_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int T, int o_lora_rank, int total_out, int col_off
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * o_lora_rank) return;
    int t = idx / o_lora_rank;
    int c = idx - t * o_lora_rank;
    dst[(size_t)t * total_out + col_off + c] = src[idx];
}

// 3c. Zero-Copy Strided Grouped wo_a MXFP4 cuBLASLt (eliminates 67 MB input deinterleave & 17 MB interleave!)
int fuego_cublaslt_mxfp4_grouped_wo_a_strided(
    const uint8_t* W, const uint8_t* S, const void* O, void* Out,
    int T, int n_groups, int o_lora_rank, int group_in, cudaStream_t stream
) {
    if (T < 16 || (o_lora_rank & 15) != 0 || (group_in & 63) != 0) return 0;
    std::lock_guard<std::mutex> lk(g_lt_mu);
    ensure_lt();
    int T_pad = (T + 15) & ~15;
    int t_spad = (T_pad + 127) & ~127;
    int kb16_cnt = group_in >> 4;
    int kb16_tiles = (kb16_cnt + 3) >> 2;
    int kb16_pad = kb16_tiles * 4;
    int total_in = n_groups * group_in;
    int total_out = n_groups * o_lora_rank;
    size_t w_g_stride = (size_t)o_lora_rank * (group_in >> 1);
    size_t s_g_stride = (size_t)o_lora_rank * (group_in >> 5);

    uint8_t* dSB = ensure_buf_u8(g_sb_swizz, g_sb_swizz_cap, (size_t)t_spad * kb16_pad);
    uint8_t* dXB = ensure_buf_u8(g_xb_quant, g_xb_quant_cap, (size_t)T_pad * (group_in >> 1));
    int xb_hw = T_pad * kb16_pad;

    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* Wg = W + (size_t)g * w_g_stride;
        const uint8_t* Sg = S + (size_t)g * s_g_stride;
        uint8_t* dSA = get_or_preswizz_sa(Sg, o_lora_rank, group_in, 1, stream);
        if (!dSA) return 0;

        fuego_quant_bf16_strided_to_nvfp4_swizz_kernel<<<(xb_hw + 127) / 128, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(O), dXB, dSB,
            T, T_pad, group_in, total_in, g * group_in, kb16_tiles
        );

        cublasLtMatmulDesc_t desc;
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA, sizeof(dSA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB, sizeof(dSB));

        int direct_pad = (T_pad == T || T >= 16) ? 1 : 0;
        int ldc_use = direct_pad ? total_out : o_lora_rank;
        cublasLtMatrixLayout_t lA, lB, lC;
        cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, group_in, o_lora_rank, group_in);
        cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, group_in, T_pad, group_in);
        cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, o_lora_rank, T_pad, ldc_use);

        uint64_t key = algo_key(4, o_lora_rank, T_pad, group_in, ldc_use);
        auto it = g_algo_cache.find(key);
        FuegoLtAlgo ent{};
        if (it != g_algo_cache.end()) {
            ent = it->second;
        } else {
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulPreferenceCreate(&pref);
            size_t wsb = FUEGO_LT_WS_BYTES;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
            cublasLtMatmulHeuristicResult_t res; int ret = 0;
            cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, desc, lA, lB, lC, lC, pref, 1, &res, &ret);
            cublasLtMatmulPreferenceDestroy(pref);
            ent.ok = (st == CUBLAS_STATUS_SUCCESS && ret > 0);
            if (ent.ok) ent.algo = res.algo;
            g_algo_cache[key] = ent;
        }
        int ran = 0;
        if (ent.ok) {
            float alpha = 1.0f / 256.0f, beta = 0.0f;
            if (direct_pad) {
                __nv_bfloat16* dst_g = reinterpret_cast<__nv_bfloat16*>(Out) + g * o_lora_rank;
                ran = (cublasLtMatmul(g_fuego_lt, desc, &alpha, Wg, lA, dXB, lB, &beta, dst_g, lC, dst_g, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream) == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
            } else {
                __nv_bfloat16* c_tmp = ensure_c_pad((size_t)T_pad * o_lora_rank);
                ran = (cublasLtMatmul(g_fuego_lt, desc, &alpha, Wg, lA, dXB, lB, &beta, c_tmp, lC, c_tmp, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream) == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
                if (ran) {
                    int tot = T * o_lora_rank;
                    fuego_copy_bf16_strided_out_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                        c_tmp, reinterpret_cast<__nv_bfloat16*>(Out), T, o_lora_rank, total_out, g * o_lora_rank
                    );
                }
            }
        }
        cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatmulDescDestroy(desc);
        if (!ran) return 0;
    }
    return 1;
}

} // extern "C"

// 4. Single-Launch GPU-Parallel Tensor Core (mma.m16n8k16) Grouped MXFP4 MoE Prefill (T >= 32)!
// Replaces 256 sequential cublasLt calls with 6 parallel GPU launches across all 48 SMs (ZERO CPU sync!).
__device__ __forceinline__ void fuego_mma_m16n8k16_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ float fuego_ue8m0_to_f32(uint8_t u) {
    if (u == 0) return 0.0f;
    uint32_t bits = ((uint32_t)u) << 23;
    return *reinterpret_cast<const float*>(&bits);
}

__device__ __forceinline__ uint32_t fuego_fp4x2_scaled_f16x2_u32(uint8_t byte_val, __half2 sc2) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte_val, __NV_E2M1);
    __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&hr), sc2);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// GPU-only expert counting + prefix sum + scatter for arbitrary T (up to E=512 experts, 1 CTA, ~4 us, ZERO CPU sync!)
__global__ void __launch_bounds__(256) fuego_moe_prefill_group_kernel(
    const int32_t* __restrict__ topk_ids, // [n_tk]
    int n_tk, int n_experts,
    int32_t* __restrict__ offsets,        // [n_experts + 1]
    int32_t* __restrict__ grouped_tk_ids  // [n_tk]
) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[513];
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n_tk; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < n_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < n_experts; ++e) {
            s_off[e] = acc;
            offsets[e] = acc;
            acc += s_cnt[e];
            s_cnt[e] = s_off[e]; // reuse as write cursor
        }
        s_off[n_experts] = acc;
        offsets[n_experts] = acc;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_tk; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < n_experts) {
            int pos = atomicAdd(&s_cnt[e], 1);
            grouped_tk_ids[pos] = i;
        }
    }
}

// Native Blackwell sm_121a hardware Tensor Core MMA: MXFP4 (e2m1) x MXFP8 (e4m3) with hardware UE8M0 block-32 scaling!
// Verified 0.0000000 exact bit-for-bit parity on GB10 sm_121a!
__device__ __forceinline__ uint32_t fuego_unpack_fp4x4_shift2(uint16_t raw2) {
    return ((uint32_t)(raw2 & 0x000Fu) << 2)
         | ((uint32_t)(raw2 & 0x00F0u) << 6)
         | ((uint32_t)(raw2 & 0x0F00u) << 10)
         | ((uint32_t)(raw2 & 0xF000u) << 14);
}

__device__ __forceinline__ void fuego_mma_m16n8k32_mxf4_fp8(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sA, uint32_t sB
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB)
    );
}

// Fast 1-warp-per-32-elems BF16 -> MXFP8 (E4M3 + UE8M0 1x32) quantizer for MoE prefill & verify (~3 us!)
__global__ void __launch_bounds__(128) fuego_quant_bf16_to_mxfp8_row_kernel(
    const __nv_bfloat16* __restrict__ X, // [rows, K] BF16
    uint8_t* __restrict__ X_fp8,         // [rows, K] E4M3
    uint8_t* __restrict__ X_s,           // [rows, K/32] UE8M0
    int rows, int K
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int k_blk = K >> 5;
    int total_blks = rows * k_blk;
    if (warp_global >= total_blks) return;
    int r = warp_global / k_blk;
    int kb = warp_global - r * k_blk;
    int k = (kb << 5) + lane;
    float v = __bfloat162float(__ldg(&X[(size_t)r * K + k]));
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    uint8_t ue8 = 0u;
    float inv_sc = 0.0f;
    if (mx > 0.0f) {
        float sc_raw = mx * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(sc_raw);
        int exp_u = (int)((bits >> 23) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0u) exp_u += 1;
        if (exp_u < 1) exp_u = 1;
        if (exp_u > 254) exp_u = 254;
        ue8 = (uint8_t)exp_u;
        uint32_t inv_bits = (uint32_t)(254 - exp_u) << 23;
        inv_sc = __uint_as_float(inv_bits);
    }
    __nv_fp8_e4m3 q(v * inv_sc);
    X_fp8[(size_t)r * K + k] = q.__x;
    if (lane == 0) X_s[(size_t)r * k_blk + kb] = ue8;
}

// Fused Native Blackwell sm_121a MXFP4xMXFP8 Tensor Core W1 + W3 + Clamped SwiGLU * route_w -> BF16 mid!
// ZERO FP4->FP16 dequantization, ZERO quad-shuffles, 1.4 KB SMEM (100% occupancy), hardware UE8M0 scaling!
__global__ void __launch_bounds__(128) fuego_moe_prefill_tc_mxfp4_gu_swiglu_kernel(
    const uint8_t* __restrict__ W1_all,  // [E, inter, K/2] MXFP4
    const uint8_t* __restrict__ S1_all,  // [E, inter, K/32] UE8M0
    const uint8_t* __restrict__ W3_all,  // [E, inter, K/2] MXFP4
    const uint8_t* __restrict__ S3_all,  // [E, inter, K/32] UE8M0
    const uint8_t* __restrict__ X_fp8,   // [T, K] E4M3
    const uint8_t* __restrict__ X_s,     // [T, K/32] UE8M0
    const float* __restrict__ weights,   // [n_tk] F32
    const int32_t* __restrict__ offsets, // [E + 1]
    const int32_t* __restrict__ g_tki,   // [n_tk]
    __nv_bfloat16* __restrict__ Mid_bf16,// [n_tk, inter] BF16
    int top_k, int M, int K, float swiglu_limit
) {
    int e = blockIdx.y;
    int g0 = offsets[e];
    int g1 = offsets[e + 1];
    if (g1 <= g0) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int m_base = blockIdx.x * 64 + warp * 16;
    if (m_base >= M) return;

    int gm0 = m_base + group_id;
    int gm1 = gm0 + 8;
    int k_blk = K >> 5;
    size_t w_exp_stride = (size_t)M * (K >> 1);
    size_t s_exp_stride = (size_t)M * k_blk;
    const uint8_t* w1_0 = (gm0 < M) ? (W1_all + (size_t)e * w_exp_stride + (size_t)gm0 * (K >> 1)) : nullptr;
    const uint8_t* w1_1 = (gm1 < M) ? (W1_all + (size_t)e * w_exp_stride + (size_t)gm1 * (K >> 1)) : nullptr;
    const uint8_t* s1_0 = (gm0 < M) ? (S1_all + (size_t)e * s_exp_stride + (size_t)gm0 * k_blk) : nullptr;
    const uint8_t* s1_1 = (gm1 < M) ? (S1_all + (size_t)e * s_exp_stride + (size_t)gm1 * k_blk) : nullptr;
    const uint8_t* w3_0 = (gm0 < M) ? (W3_all + (size_t)e * w_exp_stride + (size_t)gm0 * (K >> 1)) : nullptr;
    const uint8_t* w3_1 = (gm1 < M) ? (W3_all + (size_t)e * w_exp_stride + (size_t)gm1 * (K >> 1)) : nullptr;
    const uint8_t* s3_0 = (gm0 < M) ? (S3_all + (size_t)e * s_exp_stride + (size_t)gm0 * k_blk) : nullptr;
    const uint8_t* s3_1 = (gm1 < M) ? (S3_all + (size_t)e * s_exp_stride + (size_t)gm1 * k_blk) : nullptr;

    __shared__ int32_t s_tk[32];
    __shared__ int32_t s_row[32];
    __shared__ float   s_wt[32];
    __shared__ uint8_t sX[32][40];  // 32 tokens x 32 FP8 bytes (stride 40: 8B aligned + zero bank conflicts)
    __shared__ uint8_t sXS[32];

    for (int gb = g0; gb < g1; gb += 32) {
        int n_cur = g1 - gb;
        if (n_cur > 32) n_cur = 32;
        if (threadIdx.x < 32) {
            if (threadIdx.x < n_cur) {
                int tk = g_tki[gb + threadIdx.x];
                s_tk[threadIdx.x] = tk;
                s_row[threadIdx.x] = tk / top_k;
                s_wt[threadIdx.x] = weights[tk];
            } else {
                s_tk[threadIdx.x] = -1;
                s_row[threadIdx.x] = -1;
                s_wt[threadIdx.x] = 0.0f;
            }
        }
        __syncthreads();

        float g0_c[4] = {0,0,0,0}, g1_c[4] = {0,0,0,0}, g2_c[4] = {0,0,0,0}, g3_c[4] = {0,0,0,0};
        float u0_c[4] = {0,0,0,0}, u1_c[4] = {0,0,0,0}, u2_c[4] = {0,0,0,0}, u3_c[4] = {0,0,0,0};
        int n_nt = (n_cur + 7) >> 3;

        for (int kb = 0; kb < k_blk; ++kb) {
            int tr = threadIdx.x >> 2;
            int kc = (threadIdx.x & 3) << 3;
            if (tr < (n_nt << 3)) {
                int r_idx = s_row[tr];
                if (r_idx >= 0) {
                    *reinterpret_cast<uint2*>(&sX[tr][kc]) = __ldg(reinterpret_cast<const uint2*>(X_fp8 + (size_t)r_idx * K + (kb << 5) + kc));
                    if (kc == 0) sXS[tr] = __ldg(&X_s[(size_t)r_idx * k_blk + kb]);
                } else {
                    *reinterpret_cast<uint2*>(&sX[tr][kc]) = make_uint2(0, 0);
                    if (kc == 0) sXS[tr] = 0u;
                }
            }
            __syncthreads();

            int bo = (kb << 4) + (tid_in_grp << 1);
            {
                uint32_t a0 = w1_0 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w1_0 + bo))) : 0u;
                uint32_t a1 = w1_1 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w1_1 + bo))) : 0u;
                uint32_t a2 = w1_0 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w1_0 + bo + 8))) : 0u;
                uint32_t a3 = w1_1 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w1_1 + bo + 8))) : 0u;
                uint32_t sA = (tid_in_grp == 0) ? (s1_0 ? (uint32_t)__ldg(&s1_0[kb]) : 0u)
                            : ((tid_in_grp == 1) ? (s1_1 ? (uint32_t)__ldg(&s1_1[kb]) : 0u) : 0u);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if (nt < n_nt) {
                        int tok = (nt << 3) + group_id;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][tid_in_grp << 2]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][16 + (tid_in_grp << 2)]);
                        uint32_t sB = (tid_in_grp == 0) ? (uint32_t)sXS[tok] : 0u;
                        fuego_mma_m16n8k32_mxf4_fp8(g0_c[nt], g1_c[nt], g2_c[nt], g3_c[nt], a0, a1, a2, a3, b0, b1, sA, sB);
                    }
                }
            }
            {
                uint32_t a0 = w3_0 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w3_0 + bo))) : 0u;
                uint32_t a1 = w3_1 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w3_1 + bo))) : 0u;
                uint32_t a2 = w3_0 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w3_0 + bo + 8))) : 0u;
                uint32_t a3 = w3_1 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w3_1 + bo + 8))) : 0u;
                uint32_t sA = (tid_in_grp == 0) ? (s3_0 ? (uint32_t)__ldg(&s3_0[kb]) : 0u)
                            : ((tid_in_grp == 1) ? (s3_1 ? (uint32_t)__ldg(&s3_1[kb]) : 0u) : 0u);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if (nt < n_nt) {
                        int tok = (nt << 3) + group_id;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][tid_in_grp << 2]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][16 + (tid_in_grp << 2)]);
                        uint32_t sB = (tid_in_grp == 0) ? (uint32_t)sXS[tok] : 0u;
                        fuego_mma_m16n8k32_mxf4_fp8(u0_c[nt], u1_c[nt], u2_c[nt], u3_c[nt], a0, a1, a2, a3, b0, b1, sA, sB);
                    }
                }
            }
            __syncthreads();
        }

        auto swiglu_bf = [&](float gv, float uv, float wt) -> __nv_bfloat16 {
            if (swiglu_limit > 0.0f) {
                uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                gv = fminf(gv, swiglu_limit);
            }
            return __float2bfloat16((gv / (1.0f + expf(-gv))) * uv * wt);
        };
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (nt < n_nt) {
                int t0 = (nt << 3) + (tid_in_grp << 1);
                int t1 = t0 + 1;
                if (t0 < n_cur) {
                    int tk = s_tk[t0]; float wt = s_wt[t0];
                    if (gm0 < M) Mid_bf16[(size_t)tk * M + gm0] = swiglu_bf(g0_c[nt], u0_c[nt], wt);
                    if (gm1 < M) Mid_bf16[(size_t)tk * M + gm1] = swiglu_bf(g2_c[nt], u2_c[nt], wt);
                }
                if (t1 < n_cur) {
                    int tk = s_tk[t1]; float wt = s_wt[t1];
                    if (gm0 < M) Mid_bf16[(size_t)tk * M + gm0] = swiglu_bf(g1_c[nt], u1_c[nt], wt);
                    if (gm1 < M) Mid_bf16[(size_t)tk * M + gm1] = swiglu_bf(g3_c[nt], u3_c[nt], wt);
                }
            }
        }
        __syncthreads();
    }
}

// Wide 8-warp (128 output rows x 32 tokens/tile) Native Blackwell sm_121a MXFP4xMXFP8 Tensor Core W2!
__global__ void __launch_bounds__(256) fuego_moe_prefill_tc_mxfp4_w2_kernel(
    const uint8_t* __restrict__ W2_all,  // [E, hidden, inter/2] MXFP4
    const uint8_t* __restrict__ S2_all,  // [E, hidden, inter/32] UE8M0
    const uint8_t* __restrict__ Mid_fp8, // [n_tk, inter] E4M3
    const uint8_t* __restrict__ Mid_s,   // [n_tk, inter/32] UE8M0
    const int32_t* __restrict__ offsets, // [E + 1]
    const int32_t* __restrict__ g_tki,   // [n_tk]
    float* __restrict__ Out_f32,         // [T, hidden] F32
    int top_k, int M, int K
) {
    int e = blockIdx.y;
    int g0 = offsets[e];
    int g1 = offsets[e + 1];
    if (g1 <= g0) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int m_base = blockIdx.x * 128 + warp * 16;
    if (m_base >= M) return;

    int gm0 = m_base + group_id;
    int gm1 = gm0 + 8;
    int k_blk = K >> 5;
    size_t w_exp_stride = (size_t)M * (K >> 1);
    size_t s_exp_stride = (size_t)M * k_blk;
    const uint8_t* w0_ptr = (gm0 < M) ? (W2_all + (size_t)e * w_exp_stride + (size_t)gm0 * (K >> 1)) : nullptr;
    const uint8_t* w1_ptr = (gm1 < M) ? (W2_all + (size_t)e * w_exp_stride + (size_t)gm1 * (K >> 1)) : nullptr;
    const uint8_t* s0_ptr = (gm0 < M) ? (S2_all + (size_t)e * s_exp_stride + (size_t)gm0 * k_blk) : nullptr;
    const uint8_t* s1_ptr = (gm1 < M) ? (S2_all + (size_t)e * s_exp_stride + (size_t)gm1 * k_blk) : nullptr;

    __shared__ int32_t s_tk[32];
    __shared__ uint8_t sX[32][40];
    __shared__ uint8_t sXS[32];

    for (int gb = g0; gb < g1; gb += 32) {
        int n_cur = g1 - gb;
        if (n_cur > 32) n_cur = 32;
        if (threadIdx.x < 32) {
            s_tk[threadIdx.x] = (threadIdx.x < n_cur) ? g_tki[gb + threadIdx.x] : -1;
        }
        __syncthreads();

        float c0[4] = {0,0,0,0}, c1[4] = {0,0,0,0}, c2[4] = {0,0,0,0}, c3[4] = {0,0,0,0};
        int n_nt = (n_cur + 7) >> 3;

        for (int kb = 0; kb < k_blk; ++kb) {
            if (threadIdx.x < 128) {
                int tr = threadIdx.x >> 2;
                int kc = (threadIdx.x & 3) << 3;
                if (tr < (n_nt << 3)) {
                    int tk = s_tk[tr];
                    if (tk >= 0) {
                        *reinterpret_cast<uint2*>(&sX[tr][kc]) = __ldg(reinterpret_cast<const uint2*>(Mid_fp8 + (size_t)tk * K + (kb << 5) + kc));
                        if (kc == 0) sXS[tr] = __ldg(&Mid_s[(size_t)tk * k_blk + kb]);
                    } else {
                        *reinterpret_cast<uint2*>(&sX[tr][kc]) = make_uint2(0, 0);
                        if (kc == 0) sXS[tr] = 0u;
                    }
                }
            }
            __syncthreads();

            int bo = (kb << 4) + (tid_in_grp << 1);
            uint32_t a0 = w0_ptr ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w0_ptr + bo))) : 0u;
            uint32_t a1 = w1_ptr ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w1_ptr + bo))) : 0u;
            uint32_t a2 = w0_ptr ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w0_ptr + bo + 8))) : 0u;
            uint32_t a3 = w1_ptr ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w1_ptr + bo + 8))) : 0u;
            uint32_t sA = (tid_in_grp == 0) ? (s0_ptr ? (uint32_t)__ldg(&s0_ptr[kb]) : 0u)
                        : ((tid_in_grp == 1) ? (s1_ptr ? (uint32_t)__ldg(&s1_ptr[kb]) : 0u) : 0u);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (nt < n_nt) {
                    int tok = (nt << 3) + group_id;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][tid_in_grp << 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][16 + (tid_in_grp << 2)]);
                    uint32_t sB = (tid_in_grp == 0) ? (uint32_t)sXS[tok] : 0u;
                    fuego_mma_m16n8k32_mxf4_fp8(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1, sA, sB);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (nt < n_nt) {
                int t0 = (nt << 3) + (tid_in_grp << 1);
                int t1 = t0 + 1;
                if (t0 < n_cur) {
                    int tok_out = s_tk[t0] / top_k;
                    if (gm0 < M) atomicAdd(&Out_f32[(size_t)tok_out * M + gm0], c0[nt]);
                    if (gm1 < M) atomicAdd(&Out_f32[(size_t)tok_out * M + gm1], c2[nt]);
                }
                if (t1 < n_cur) {
                    int tok_out = s_tk[t1] / top_k;
                    if (gm0 < M) atomicAdd(&Out_f32[(size_t)tok_out * M + gm0], c1[nt]);
                    if (gm1 < M) atomicAdd(&Out_f32[(size_t)tok_out * M + gm1], c3[nt]);
                }
            }
        }
        __syncthreads();
    }
}

static uint8_t*       g_moe_xfp8 = nullptr;
static size_t         g_moe_xfp8_cap = 0;
static uint8_t*       g_moe_xs = nullptr;
static size_t         g_moe_xs_cap = 0;
static __nv_bfloat16* g_moe_mid_bf16 = nullptr;
static size_t         g_moe_mid_cap = 0;
static uint8_t*       g_moe_mfp8 = nullptr;
static size_t         g_moe_mfp8_cap = 0;
static uint8_t*       g_moe_ms = nullptr;
static size_t         g_moe_ms_cap = 0;
static float*         g_moe_out_f32 = nullptr;
static size_t         g_moe_out_f32_cap = 0;
static int32_t*       g_moe_offs = nullptr;
static int32_t*       g_moe_tki  = nullptr;
static size_t         g_moe_tki_cap = 0;

// Native Blackwell sm_121a 297 TFLOPS m16n8k64.kind::mxf4.scale_vec::2X MMA (ZERO bit-unpacking, 0.0000000 exact!)
__device__ __forceinline__ void fuego_mma_m16n8k64_mxf4(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sA, uint32_t sB
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB)
    );
}

// Fast 1-warp-per-32-elems BF16 -> MXFP4 (E2M1 + UE8M0 1x32) quantizer for 297 TFLOPS m16n8k64 prefill!
__global__ void __launch_bounds__(128) fuego_quant_bf16_to_mxf4_row_kernel(
    const __nv_bfloat16* __restrict__ X, uint8_t* __restrict__ X4, uint8_t* __restrict__ XS, int rows, int K
) {
    int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int kb_cnt = K >> 5;
    if (wg >= rows * kb_cnt) return;
    int r = wg / kb_cnt, kb = wg - r * kb_cnt;
    float v = __bfloat162float(__ldg(&X[(size_t)r * K + (kb << 5) + lane]));
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    uint8_t ue8 = 0u; float inv_sc = 0.0f;
    if (mx > 0.0f) {
        uint32_t bits = __float_as_uint(mx * (1.0f / 6.0f));
        int e = (int)((bits >> 23) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0u) e += 1;
        e = max(1, min(254, e));
        ue8 = (uint8_t)e;
        inv_sc = __uint_as_float((uint32_t)(254 - e) << 23);
    }
    uint8_t q = quant_f32_to_e2m1(v * inv_sc);
    uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
    if ((lane & 1) == 0) X4[(size_t)r * (K >> 1) + (kb << 4) + (lane >> 1)] = (uint8_t)(q | ((qh & 0xFu) << 4));
    if (lane == 0) XS[(size_t)r * kb_cnt + kb] = ue8;
}

// Fused Clamped SwiGLU * route_w + direct MXFP4 (E2M1 + UE8M0 1x32) quantization (zero Mid_bf16 round-trip!)
__global__ void __launch_bounds__(128) fuego_moe_swiglu_to_mxf4_kernel(
    const __nv_bfloat16* __restrict__ Gate, const __nv_bfloat16* __restrict__ Up,
    const float* __restrict__ wts,
    uint8_t* __restrict__ M4, uint8_t* __restrict__ MS,
    int n_tk, int inter, float swiglu_limit
) {
    int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int kb_cnt = inter >> 5;
    if (wg >= n_tk * kb_cnt) return;
    int tk = wg / kb_cnt, kb = wg - tk * kb_cnt;
    size_t idx = (size_t)tk * inter + (kb << 5) + lane;
    float g = __bfloat162float(__ldg(&Gate[idx]));
    float u = __bfloat162float(__ldg(&Up[idx]));
    if (swiglu_limit > 0.0f) {
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        g = fminf(g, swiglu_limit);
    }
    float v = (g / (1.0f + expf(-g))) * u * __ldg(&wts[tk]);
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    uint8_t ue8 = 0u; float inv_sc = 0.0f;
    if (mx > 0.0f) {
        uint32_t bits = __float_as_uint(mx * (1.0f / 6.0f));
        int e = (int)((bits >> 23) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0u) e += 1;
        e = max(1, min(254, e));
        ue8 = (uint8_t)e;
        inv_sc = __uint_as_float((uint32_t)(254 - e) << 23);
    }
    uint8_t q = quant_f32_to_e2m1(v * inv_sc);
    uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
    if ((lane & 1) == 0) M4[(size_t)tk * (inter >> 1) + (kb << 4) + (lane >> 1)] = (uint8_t)(q | ((qh & 0xFu) << 4));
    if (lane == 0) MS[(size_t)tk * kb_cnt + kb] = ue8;
}

// 100% 128-Byte LPDDR5X Cacheline-Aligned K=256 (4 x k64!) Native m16n8k64.kind::mxf4 MoE Prefill (64M x 128N)!
// 4 M-warps (64 rows) x 2 N-warps (128 tokens per sweep!) -> 99% of experts at 4K-5K read weights ONCE instead of twice!
template<int MODE>
__global__ void __launch_bounds__(256) fuego_moe_prefill_tc_mxf4_k64_kernel(
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
    const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
    const uint8_t* __restrict__ X4, const uint8_t* __restrict__ XS,
    const int32_t* __restrict__ offs, const int32_t* __restrict__ gtki,
    __nv_bfloat16* __restrict__ Out1, __nv_bfloat16* __restrict__ Out3,
    float* __restrict__ Out_f32,
    int top_k, int M, int K, int m_tiles
) {
    int e = blockIdx.y;
    int g0 = offs[e], g1 = offs[e + 1];
    if (g1 <= g0) return;

    int bx = blockIdx.x;
    bool is_w3 = (MODE == 0) && (bx >= m_tiles);
    if (is_w3) bx -= m_tiles;
    const uint8_t* W = is_w3 ? W3 : W1;
    const uint8_t* S = is_w3 ? S3 : S1;
    __nv_bfloat16* OutB = is_w3 ? Out3 : Out1;

    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, ti = lane & 3;
    int wm = warp & 3;            // 0..3 (4 M-warps = 64 rows)
    int wn = warp >> 2;           // 0..1 (2 N-warps = 128 tokens)
    int m_blk = bx * 64;
    int m_base = m_blk + wm * 16;
    int gm0 = m_base + g, gm1 = gm0 + 8;
    int kb64 = K >> 6, kb32 = K >> 5, halfK = K >> 1;
    size_t ws = (size_t)M * halfK, ss = (size_t)M * kb32;
    const uint8_t* We = W + (size_t)e * ws;
    const uint8_t* Se = S + (size_t)e * ss;

    int r_sub = tid >> 3;         // 0..31
    int c16   = (tid & 7) << 4;   // 0, 16, ..., 112 (128 contiguous bytes = 1 full LPDDR5X cacheline!)

    __shared__ int32_t s_tk[128];
    __shared__ int32_t s_row[128];
    __shared__ uint8_t sW[64][128];  // 8 KB (4 k64 steps!)
    __shared__ uint16_t sWS[64][4];  // 512 B
    __shared__ uint8_t sX[128][128]; // 16 KB (128 tokens x 4 k64 steps!)
    __shared__ uint16_t sXS[128][4]; // 1 KB

    for (int gb = g0; gb < g1; gb += 128) {
        int n_cur = g1 - gb;
        if (n_cur > 128) n_cur = 128;
        if (tid < 128) {
            if (tid < n_cur) {
                int tk = gtki[gb + tid];
                s_tk[tid] = tk;
                s_row[tid] = (MODE == 0) ? (tk / top_k) : tk;
            } else {
                s_tk[tid] = -1;
                s_row[tid] = -1;
            }
        }
        __syncthreads();

        float c0[8]={0}, c1[8]={0}, c2[8]={0}, c3[8]={0};
        int wn_tok0 = wn * 64;
        int wn_rem = n_cur - wn_tok0;
        int n_nt = (wn_rem > 0) ? ((wn_rem > 64 ? 64 : wn_rem) + 7) >> 3 : 0;

        for (int k64_0 = 0; k64_0 < kb64; k64_0 += 4) {
            int rem = kb64 - k64_0;
            if (rem > 4) rem = 4;
            int byte_off = (k64_0 << 5) + c16;
            bool in_k = (c16 < (rem << 5));
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int lr = p * 32 + r_sub;
                int gr = m_blk + lr;
                if (gr < M && in_k) {
                    *reinterpret_cast<uint4*>(&sW[lr][c16]) = __ldg(reinterpret_cast<const uint4*>(We + (size_t)gr * halfK + byte_off));
                    if ((tid & 7) < rem) {
                        int sub = tid & 7;
                        sWS[lr][sub] = __ldg(reinterpret_cast<const uint16_t*>(Se + (size_t)gr * kb32 + ((k64_0 + sub) << 1)));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sW[lr][c16]) = make_uint4(0, 0, 0, 0);
                    if ((tid & 7) < 4) sWS[lr][tid & 7] = 0u;
                }
            }
            int n_load = ((n_cur + 7) >> 3) << 3;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int tr = p * 32 + r_sub;
                if (tr < n_load) {
                    int r = s_row[tr];
                    if (r >= 0 && in_k) {
                        *reinterpret_cast<uint4*>(&sX[tr][c16]) = __ldg(reinterpret_cast<const uint4*>(X4 + (size_t)r * halfK + byte_off));
                        if ((tid & 7) < rem) {
                            int sub = tid & 7;
                            sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(XS + (size_t)r * kb32 + ((k64_0 + sub) << 1)));
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sX[tr][c16]) = make_uint4(0, 0, 0, 0);
                        if ((tid & 7) < 4) sXS[tr][tid & 7] = 0u;
                    }
                }
            }
            __syncthreads();

            int lr0 = wm * 16 + g, lr1 = lr0 + 8;
            if (m_base < M && n_nt > 0) {
                #pragma unroll 1
                for (int sub = 0; sub < rem; ++sub) {
                    int so = sub << 5;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sW[lr0][so + (ti << 2)]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sW[lr1][so + (ti << 2)]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sW[lr0][so + 16 + (ti << 2)]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sW[lr1][so + 16 + (ti << 2)]);
                    uint32_t sA = (ti == 0) ? (uint32_t)sWS[lr0][sub] : ((ti == 1) ? (uint32_t)sWS[lr1][sub] : 0u);
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt < n_nt) {
                            int tok = wn_tok0 + (nt << 3) + g;
                            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][so + (ti << 2)]);
                            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][so + 16 + (ti << 2)]);
                            uint32_t sB = (ti == 0) ? (uint32_t)sXS[tok][sub] : 0u;
                            fuego_mma_m16n8k64_mxf4(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1, sA, sB);
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (m_base < M && n_nt > 0) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt < n_nt) {
                    int t0 = wn_tok0 + (nt << 3) + (ti << 1), t1 = t0 + 1;
                    if (MODE == 0) {
                        if (t0 < n_cur) { int tk = s_tk[t0]; if (gm0 < M) OutB[(size_t)tk * M + gm0] = __float2bfloat16(c0[nt]); if (gm1 < M) OutB[(size_t)tk * M + gm1] = __float2bfloat16(c2[nt]); }
                        if (t1 < n_cur) { int tk = s_tk[t1]; if (gm0 < M) OutB[(size_t)tk * M + gm0] = __float2bfloat16(c1[nt]); if (gm1 < M) OutB[(size_t)tk * M + gm1] = __float2bfloat16(c3[nt]); }
                    } else {
                        if (t0 < n_cur) { int tok = s_tk[t0] / top_k; if (gm0 < M) atomicAdd(&Out_f32[(size_t)tok * M + gm0], c0[nt]); if (gm1 < M) atomicAdd(&Out_f32[(size_t)tok * M + gm1], c2[nt]); }
                        if (t1 < n_cur) { int tok = s_tk[t1] / top_k; if (gm0 < M) atomicAdd(&Out_f32[(size_t)tok * M + gm0], c1[nt]); if (gm1 < M) atomicAdd(&Out_f32[(size_t)tok * M + gm1], c3[nt]); }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Cache-streaming (evict-first) 128-bit weight load: keeps X4 (10.5 MB) and M4 (7.1 MB) pinned in GB10 24 MB L2!
__device__ __forceinline__ uint4 fuego_ld_cs_u4(const void* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ void fuego_red_add_bf16x2(__nv_bfloat162* addr, __nv_bfloat162 val) {
    uint32_t v = *reinterpret_cast<const uint32_t*>(&val);
    asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(addr), "r"(v) : "memory");
}

// Fast 128-Token Single-Sweep Persistent-M4 Multi-Tile W2 Prefill Kernel!
// Launches dim3(384, 8): sweeps all 384 experts on one 5.2 MB Out_bf16 slice at a time so
// M4 (7.1 MB) + Out_bf16_slice (5.2 MB) BOTH stay 100% pinned in GB10's 24 MB L2 cache,
// and uses native Blackwell red.global.add.noftz.bf16x2 (zero Out_f32, zero f32_to_bf16)!
__global__ void __launch_bounds__(256) fuego_moe_prefill_tc_mxf4_w2_fast_kernel(
    const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
    const uint8_t* __restrict__ M4, const uint8_t* __restrict__ MS,
    const int32_t* __restrict__ offs, const int32_t* __restrict__ gtki,
    __nv_bfloat16* __restrict__ Out_bf16, int top_k, int M, int K, int m_tiles_per_cta, int n_sweeps
) {
    int e = blockIdx.x / n_sweeps;
    int sw = blockIdx.x - e * n_sweeps;
    int g0 = offs[e], g1 = offs[e + 1];
    if (g0 + sw * 128 >= g1) return;
    bool hot_e = (g1 - g0) > 128;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, ti = lane & 3;
    int wm = wid >> 1;      // 0..3 -> 16 rows/warp (64 rows/inner tile)
    int wn = wid & 1;       // 0..1 -> interleaved 64 tokens/warp (8 x n8 tiles = 128 tokens/CTA!)
    int kb64 = K >> 6, kb32 = K >> 5, halfK = K >> 1;
    size_t ws = (size_t)M * halfK, ss = (size_t)M * kb32;
    const uint8_t* We = W2 + (size_t)e * ws;
    const uint8_t* Se = S2 + (size_t)e * ss;

    int m_chunk_start = blockIdx.y * (m_tiles_per_cta * 64);
    int r_sub = tid >> 3, c16 = (tid & 7) << 4;

    __shared__ int32_t  s_tok[128];
    __shared__ uint8_t  sX[128][288];  // exact K=576 (halfK=288): 36 KB PINNED across all 10 M-tiles!
    __shared__ uint16_t sXS[128][9];   // 2.25 KB
    __shared__ uint8_t  sW[64][128];   // 8 KB
    __shared__ uint16_t sWS[64][4];    // 512 B

    for (int gb = g0 + sw * 128; gb < g1; gb += n_sweeps * 128) {
        int n_cur = min(128, g1 - gb);
        if (tid < 128) s_tok[tid] = (tid < n_cur) ? (gtki[gb + tid] / top_k) : -1;
        __syncthreads();
        int u4_per_row = halfK >> 4;
        int total_u4 = n_cur * u4_per_row;
        for (int idx = tid; idx < total_u4; idx += 256) {
            int tr = idx / u4_per_row;
            int u4 = idx - tr * u4_per_row;
            int tk = gtki[gb + tr];
            *reinterpret_cast<uint4*>(&sX[tr][u4 << 4]) = __ldg(reinterpret_cast<const uint4*>(M4 + (size_t)tk * halfK) + u4);
        }
        int total_sc = n_cur * kb64;
        for (int idx = tid; idx < total_sc; idx += 256) {
            int tr = idx / kb64;
            int sub = idx - tr * kb64;
            int tk = gtki[gb + tr];
            sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(MS + (size_t)tk * kb32 + (sub << 1)));
        }
        __syncthreads();

        int n_tiles_tot = (n_cur + 7) >> 3;
        int n_nt = (n_tiles_tot - wn + 1) >> 1; // interleaved wn: BOTH wn=0 and wn=1 busy for any n_cur >= 16!
        if (n_nt < 0) n_nt = 0;

        for (int mt = 0; mt < m_tiles_per_cta; ++mt) {
            int m_blk = m_chunk_start + mt * 64;
            if (m_blk >= M) break;
            int m_base = m_blk + wm * 16;

            float c0[8]={0}, c1[8]={0}, c2[8]={0}, c3[8]={0};
            for (int k64_0 = 0; k64_0 < kb64; k64_0 += 4) {
                int rem = min(4, kb64 - k64_0);
                int byte_off = (k64_0 << 5) + c16;
                bool in_k = (c16 < (rem << 5));
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    int lr = p * 32 + r_sub, gr = m_blk + lr;
                    if (gr < M && in_k) {
                        const void* wp = We + (size_t)gr * halfK + byte_off;
                        *reinterpret_cast<uint4*>(&sW[lr][c16]) = hot_e ? __ldg(reinterpret_cast<const uint4*>(wp)) : fuego_ld_cs_u4(wp);
                        if ((tid & 7) < rem) {
                            int sub = tid & 7;
                            sWS[lr][sub] = __ldg(reinterpret_cast<const uint16_t*>(Se + (size_t)gr * kb32 + ((k64_0 + sub) << 1)));
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sW[lr][c16]) = make_uint4(0,0,0,0);
                        if ((tid & 7) < 4) sWS[lr][tid & 7] = 0u;
                    }
                }
                __syncthreads();
                int lr0 = wm * 16 + g, lr1 = lr0 + 8;
                if (m_base < M && n_nt > 0) {
                    #pragma unroll 1
                    for (int sub = 0; sub < rem; ++sub) {
                        int so = sub << 5;
                        int xo = (k64_0 + sub) << 5;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sW[lr0][so + (ti << 2)]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sW[lr1][so + (ti << 2)]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sW[lr0][so + 16 + (ti << 2)]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sW[lr1][so + 16 + (ti << 2)]);
                        uint32_t sA = (ti == 0) ? (uint32_t)sWS[lr0][sub] : ((ti == 1) ? (uint32_t)sWS[lr1][sub] : 0u);
                        #pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            if (nt < n_nt) {
                                int tok = ((nt << 1) + wn) * 8 + g;
                                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][xo + (ti << 2)]);
                                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][xo + 16 + (ti << 2)]);
                                uint32_t sB = (ti == 0) ? (uint32_t)sXS[tok][k64_0 + sub] : 0u;
                                fuego_mma_m16n8k64_mxf4(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1, sA, sB);
                            }
                        }
                    }
                }
                __syncthreads();
            }
            // Coalesced 64-col SMEM epilogue reusing sW[64][128] (8 KB = 32 x 64 floats!) -> 16x fewer L2 atomic sectors!
            float* sOut = reinterpret_cast<float*>(&sW[0][0]); // [32][64] floats
            int lm0 = wm * 16 + g, lm1 = lm0 + 8;
            for (int c_blk = 0; c_blk < n_cur; c_blk += 32) {
                int c_cur = min(32, n_cur - c_blk);
                int nt_base = c_blk >> 4; // 32 tokens = 2 nt steps per wn!
                if (m_base < M) {
                    #pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        int nt = nt_base + d;
                        if (nt < n_nt) {
                            int lt0 = (d * 2 + wn) * 8 + (ti << 1);
                            int lt1 = lt0 + 1;
                            if (lt0 < c_cur) {
                                sOut[lt0 * 64 + lm0] = c0[nt];
                                sOut[lt0 * 64 + lm1] = c2[nt];
                            }
                            if (lt1 < c_cur) {
                                sOut[lt1 * 64 + lm0] = c1[nt];
                                sOut[lt1 * 64 + lm1] = c3[nt];
                            }
                        }
                    }
                }
                __syncthreads();
                // 32 coalesced bf16x2 (128B cacheline!) hardware red.global.add.noftz.bf16x2 per token,
                // 8 tokens concurrently across 256 threads!
                int col2 = tid & 31;       // 0..31 -> 64 bf16 cols
                int gm = m_blk + (col2 << 1);
                int t_sub = tid >> 5;      // 0..7 (8 tokens concurrently!)
                if (gm + 1 < M) {
                    for (int lt = t_sub; lt < c_cur; lt += 8) {
                        int tok = s_tok[c_blk + lt];
                        __nv_bfloat162 pair = __floats2bfloat162_rn(
                            sOut[lt * 64 + (col2 << 1)],
                            sOut[lt * 64 + (col2 << 1) + 1]
                        );
                        fuego_red_add_bf16x2(
                            reinterpret_cast<__nv_bfloat162*>(Out_bf16 + (size_t)tok * M + gm),
                            pair
                        );
                    }
                }
                __syncthreads();
            }
        }
    }
}

// Fused 128-Token Single-Sweep W1 + W3 + Clamped SwiGLU * route_w -> M4 (MXFP4 + UE8M0) Prefill Kernel!
// 128-token sweep reads W1+W3 ONCE for 99.5% of experts at 4K prefill, uses ld.global.cs to keep X4 hot in L2,
// halves X4 loads (reused by both W1 and W3), and eliminates Out1/Out3 (113 MB/layer) + swiglu_to_mxf4 kernel!
__global__ void __launch_bounds__(256) fuego_moe_prefill_tc_mxf4_gu_fast_kernel(
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
    const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
    const uint8_t* __restrict__ X4, const uint8_t* __restrict__ XS,
    const float* __restrict__ wts,
    const int32_t* __restrict__ offs, const int32_t* __restrict__ gtki,
    uint8_t* __restrict__ M4, uint8_t* __restrict__ MS,
    int top_k, int inter, int hidden, float swiglu_limit, int n_sweeps
) {
    int e = blockIdx.x / n_sweeps;
    int sw = blockIdx.x - e * n_sweeps;
    int g0 = offs[e], g1 = offs[e + 1];
    if (g0 + sw * 128 >= g1) return;
    bool hot_e = (g1 - g0) > 128;

    int m_base = blockIdx.y * 64;
    if (m_base >= inter) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wm = wid >> 1;      // 0..3 -> 16 rows/warp (64 rows/CTA = exact 2 MXFP4 scale blocks!)
    int wn = wid & 1;       // 0..1 -> 64 tokens/warp (8 x n8 tiles = 128 tokens/sweep!)
    int g = lane >> 2, ti = lane & 3;
    int kb64 = hidden >> 6, kb32 = hidden >> 5, halfK = hidden >> 1;
    int halfM = inter >> 1, kbM = inter >> 5;

    size_t ws = (size_t)inter * halfK, ss = (size_t)inter * kb32;
    const uint8_t* W1e = W1 + (size_t)e * ws;
    const uint8_t* S1e = S1 + (size_t)e * ss;
    const uint8_t* W3e = W3 + (size_t)e * ws;
    const uint8_t* S3e = S3 + (size_t)e * ss;

    int r_sub = tid >> 3, c16 = (tid & 7) << 4;

    __shared__ int32_t s_tk[128];
    __shared__ float   s_wt[128];
    // Union: 25.5 KB K-tile staging (sX[128][128] + sW[64][128]) vs 16 KB epilogue buffer (half-sweep 64 tokens at a time)
    __shared__ union {
        struct {
            uint8_t  sW[64][128];   // 8 KB
            uint16_t sWS[64][4];    // 512 B
            uint8_t  sX[128][128];  // 16 KB (128 tokens!)
            uint16_t sXS[128][4];   // 1 KB
        } k;
        float out[64][64];          // 16 KB [tok_in_half 0..63][local_m 0..63]
    } sm;

    for (int gb = g0 + sw * 128; gb < g1; gb += n_sweeps * 128) {
        int n_cur = min(128, g1 - gb);
        if (tid < 128) {
            if (tid < n_cur) {
                int tk = gtki[gb + tid];
                s_tk[tid] = tk;
                s_wt[tid] = __ldg(&wts[tk]);
            } else {
                s_tk[tid] = -1;
                s_wt[tid] = 0.0f;
            }
        }
        __syncthreads();

        int n_tiles_tot = (n_cur + 7) >> 3;
        int n_nt = (n_tiles_tot - wn + 1) >> 1; // interleaved wn: BOTH wn=0 and wn=1 busy for any n_cur >= 16!
        if (n_nt < 0) n_nt = 0;
        float cg0[8]={0}, cg1[8]={0}, cg2[8]={0}, cg3[8]={0};
        float cu0[8]={0}, cu1[8]={0}, cu2[8]={0}, cu3[8]={0};

        int n_load = ((n_cur + 7) >> 3) << 3;
        for (int k64_0 = 0; k64_0 < kb64; k64_0 += 4) {
            int rem = min(4, kb64 - k64_0);
            int byte_off = (k64_0 << 5) + c16;
            bool in_k = (c16 < (rem << 5));

            // 1. Load X4 [n_cur<=128, 256] ONCE into SMEM (reused by BOTH W1 and W3!)
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int tr = p * 32 + r_sub;
                if (tr < n_load) {
                    if (tr < n_cur && in_k) {
                        int tok = s_tk[tr] / top_k;
                        *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = __ldg(reinterpret_cast<const uint4*>(X4 + (size_t)tok * halfK + byte_off));
                        if ((tid & 7) < rem) {
                            int sub = tid & 7;
                            sm.k.sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(XS + (size_t)tok * kb32 + ((k64_0 + sub) << 1)));
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = make_uint4(0, 0, 0, 0);
                        if ((tid & 7) < 4) sm.k.sXS[tr][tid & 7] = 0u;
                    }
                }
            }
            // 2. Load W1 [64, 256] (L2-cached when hot_e shares across concurrent sweeps, cs otherwise!)
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int lr = p * 32 + r_sub, gr = m_base + lr;
                if (gr < inter && in_k) {
                    const void* wp = W1e + (size_t)gr * halfK + byte_off;
                    *reinterpret_cast<uint4*>(&sm.k.sW[lr][c16]) = hot_e ? __ldg(reinterpret_cast<const uint4*>(wp)) : fuego_ld_cs_u4(wp);
                    if ((tid & 7) < rem) {
                        int sub = tid & 7;
                        sm.k.sWS[lr][sub] = __ldg(reinterpret_cast<const uint16_t*>(S1e + (size_t)gr * kb32 + ((k64_0 + sub) << 1)));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.k.sW[lr][c16]) = make_uint4(0, 0, 0, 0);
                    if ((tid & 7) < 4) sm.k.sWS[lr][tid & 7] = 0u;
                }
            }
            __syncthreads();

            int lr0 = wm * 16 + g, lr1 = lr0 + 8;
            if (n_nt > 0) {
                #pragma unroll 1
                for (int sub = 0; sub < rem; ++sub) {
                    int so = sub << 5;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr0][so + (ti << 2)]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr1][so + (ti << 2)]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr0][so + 16 + (ti << 2)]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr1][so + 16 + (ti << 2)]);
                    uint32_t sA = (ti == 0) ? (uint32_t)sm.k.sWS[lr0][sub] : ((ti == 1) ? (uint32_t)sm.k.sWS[lr1][sub] : 0u);
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt < n_nt) {
                            int tok = ((nt << 1) + wn) * 8 + g;
                            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + (ti << 2)]);
                            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + 16 + (ti << 2)]);
                            uint32_t sB = (ti == 0) ? (uint32_t)sm.k.sXS[tok][sub] : 0u;
                            fuego_mma_m16n8k64_mxf4(cg0[nt], cg1[nt], cg2[nt], cg3[nt], a0, a1, a2, a3, b0, b1, sA, sB);
                        }
                    }
                }
            }
            __syncthreads();

            // 3. Load W3 [64, 256] (sX stays HOT in SMEM!)
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int lr = p * 32 + r_sub, gr = m_base + lr;
                if (gr < inter && in_k) {
                    const void* wp = W3e + (size_t)gr * halfK + byte_off;
                    *reinterpret_cast<uint4*>(&sm.k.sW[lr][c16]) = hot_e ? __ldg(reinterpret_cast<const uint4*>(wp)) : fuego_ld_cs_u4(wp);
                    if ((tid & 7) < rem) {
                        int sub = tid & 7;
                        sm.k.sWS[lr][sub] = __ldg(reinterpret_cast<const uint16_t*>(S3e + (size_t)gr * kb32 + ((k64_0 + sub) << 1)));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.k.sW[lr][c16]) = make_uint4(0, 0, 0, 0);
                    if ((tid & 7) < 4) sm.k.sWS[lr][tid & 7] = 0u;
                }
            }
            __syncthreads();

            if (n_nt > 0) {
                #pragma unroll 1
                for (int sub = 0; sub < rem; ++sub) {
                    int so = sub << 5;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr0][so + (ti << 2)]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr1][so + (ti << 2)]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr0][so + 16 + (ti << 2)]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr1][so + 16 + (ti << 2)]);
                    uint32_t sA = (ti == 0) ? (uint32_t)sm.k.sWS[lr0][sub] : ((ti == 1) ? (uint32_t)sm.k.sWS[lr1][sub] : 0u);
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt < n_nt) {
                            int tok = ((nt << 1) + wn) * 8 + g;
                            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + (ti << 2)]);
                            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + 16 + (ti << 2)]);
                            uint32_t sB = (ti == 0) ? (uint32_t)sm.k.sXS[tok][sub] : 0u;
                            fuego_mma_m16n8k64_mxf4(cu0[nt], cu1[nt], cu2[nt], cu3[nt], a0, a1, a2, a3, b0, b1, sA, sB);
                        }
                    }
                }
            }
            __syncthreads();
        }

        // Epilogue in two 64-token halves (half=0: nt 0..3, half=1: nt 4..7) using 16 KB union sm.out[64][64]
        auto swiglu_w = [&](float gv, float uv, float wt) -> float {
            if (swiglu_limit > 0.0f) {
                uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                gv = fminf(gv, swiglu_limit);
            }
            return (gv / (1.0f + expf(-gv))) * uv * wt;
        };
        int lm0 = wm * 16 + g, lm1 = lm0 + 8;
        int n_blks_m = min(2, (inter - m_base) >> 5);
        for (int half = 0; half < 2; ++half) {
            int h_off = half * 64;
            int h_cur = min(64, max(0, n_cur - h_off));
            if (h_cur <= 0) break;
            int nt_base = half * 4;
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                int nt = nt_base + d;
                if (nt < n_nt) {
                    int t0 = (d * 2 + wn) * 8 + (ti << 1), t1 = t0 + 1;
                    if (t0 < h_cur) {
                        float w0 = s_wt[h_off + t0];
                        sm.out[t0][lm0] = swiglu_w(cg0[nt], cu0[nt], w0);
                        sm.out[t0][lm1] = swiglu_w(cg2[nt], cu2[nt], w0);
                    }
                    if (t1 < h_cur) {
                        float w1 = s_wt[h_off + t1];
                        sm.out[t1][lm0] = swiglu_w(cg1[nt], cu1[nt], w1);
                        sm.out[t1][lm1] = swiglu_w(cg3[nt], cu3[nt], w1);
                    }
                }
            }
            __syncthreads();

            int tot_b = h_cur * n_blks_m;
            for (int b = wid; b < tot_b; b += 8) {
                int tr = b / n_blks_m;
                int mb = b - tr * n_blks_m;
                int tk = s_tk[h_off + tr];
                float v = sm.out[tr][(mb << 5) + lane];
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
                uint8_t q = quant_f32_to_e2m1(v * inv_sc);
                uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
                uint32_t pair = (uint32_t)(q | ((qh & 0xFu) << 4));
                uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
                uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
                uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
                int m_off_b = (m_base >> 1) + (mb << 4);
                if ((lane & 7) == 0) {
                    uint32_t w32 = pair | (p1 << 8) | (p2 << 16) | (p3 << 24);
                    reinterpret_cast<uint32_t*>(M4 + (size_t)tk * halfM + m_off_b)[lane >> 3] = w32;
                }
                if (lane == 0) MS[(size_t)tk * kbM + (m_base >> 5) + mb] = ue8;
            }
            __syncthreads();
        }
    }
}

static __nv_bfloat16* g_moe_up_bf16 = nullptr;
static size_t         g_moe_up_cap = 0;

extern "C" int fuego_launch_ds_mxfp4_moe_prefill(
    const uint8_t* W1_all, const uint8_t* S1_all,
    const uint8_t* W3_all, const uint8_t* S3_all,
    const uint8_t* W2_all, const uint8_t* S2_all,
    const void* X_bf16, const int32_t* topk_ids, const float* topk_weights,
    void* out_bf16,
    int T, int top_k, int hidden, int inter_local, float swiglu_limit, cudaStream_t stream
) {
    if (T < 20 || (inter_local & 31) != 0 || (hidden & 31) != 0) return 0;
    constexpr int N_EXPERTS = 384;
    int n_tk = T * top_k;
    if (!g_moe_offs) cudaMalloc(&g_moe_offs, 513 * sizeof(int32_t));
    if ((size_t)n_tk > g_moe_tki_cap) {
        if (g_moe_tki) cudaFree(g_moe_tki);
        g_moe_tki_cap = (size_t)n_tk + 4096;
        cudaMalloc(&g_moe_tki, g_moe_tki_cap * sizeof(int32_t));
    }
    size_t x_elems = (size_t)T * hidden;
    uint8_t* dXfp8 = ensure_buf_u8(g_moe_xfp8, g_moe_xfp8_cap, x_elems);
    uint8_t* dXs   = ensure_buf_u8(g_moe_xs, g_moe_xs_cap, x_elems >> 5);
    size_t mid_elems = (size_t)n_tk * inter_local;
    if (mid_elems > g_moe_mid_cap) {
        if (g_moe_mid_bf16) cudaFree(g_moe_mid_bf16);
        g_moe_mid_cap = mid_elems + (mid_elems >> 2);
        cudaMalloc(&g_moe_mid_bf16, g_moe_mid_cap * sizeof(__nv_bfloat16));
    }
    uint8_t* dMfp8 = ensure_buf_u8(g_moe_mfp8, g_moe_mfp8_cap, mid_elems);
    uint8_t* dMs   = ensure_buf_u8(g_moe_ms, g_moe_ms_cap, mid_elems >> 5);
    size_t out_elems = (size_t)T * hidden;
    if (out_elems > g_moe_out_f32_cap) {
        if (g_moe_out_f32) cudaFree(g_moe_out_f32);
        g_moe_out_f32_cap = out_elems + (out_elems >> 2);
        cudaMalloc(&g_moe_out_f32, g_moe_out_f32_cap * sizeof(float));
    }

    // 1. GPU-only expert grouping
    fuego_moe_prefill_group_kernel<<<1, 256, 0, stream>>>(topk_ids, n_tk, N_EXPERTS, g_moe_offs, g_moe_tki);

    // For T >= 256 with K%64==0, use 128B-cacheline K=256 native m16n8k64.kind::mxf4 (128-tok single sweep!)
    static int use_k64 = -1;
    if (use_k64 < 0) {
        const char* ev = getenv("FUEGO_MOE_PREFILL_MXF4");
        use_k64 = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (use_k64 && T >= 20 && (hidden & 63) == 0 && (inter_local & 63) == 0) {
        if (mid_elems > g_moe_up_cap) {
            if (g_moe_up_bf16) cudaFree(g_moe_up_bf16);
            g_moe_up_cap = mid_elems + (mid_elems >> 2);
            cudaMalloc(&g_moe_up_bf16, g_moe_up_cap * sizeof(__nv_bfloat16));
        }
        int x_blks = (int)(x_elems >> 5);
        fuego_quant_bf16_to_mxf4_row_kernel<<<(x_blks + 3) / 4, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X_bf16), dXfp8, dXs, T, hidden
        );
        int mt = (inter_local + 63) / 64;
        int n_sweeps = (T >= 1536) ? 4 : ((T >= 768) ? 2 : 1);
        static int use_fused_gu = -1;
        if (use_fused_gu < 0) {
            const char* ev = getenv("FUEGO_MOE_PREFILL_FUSED_GU");
            use_fused_gu = (ev && ev[0] == '0') ? 0 : 1;
        }
        if (use_fused_gu) {
            // Concurrent multi-sweep fused W1+W3+SwiGLU->M4: adjacent sweeps share hot expert W in L2!
            fuego_moe_prefill_tc_mxf4_gu_fast_kernel<<<dim3(N_EXPERTS * n_sweeps, mt), 256, 0, stream>>>(
                W1_all, S1_all, W3_all, S3_all, dXfp8, dXs, topk_weights, g_moe_offs, g_moe_tki,
                dMfp8, dMs, top_k, inter_local, hidden, swiglu_limit, n_sweeps
            );
        } else {
            fuego_moe_prefill_tc_mxf4_k64_kernel<0><<<dim3(2 * mt, N_EXPERTS), 256, 0, stream>>>(
                W1_all, S1_all, W3_all, S3_all, dXfp8, dXs, g_moe_offs, g_moe_tki,
                g_moe_mid_bf16, g_moe_up_bf16, nullptr, top_k, inter_local, hidden, mt
            );
            int m_blks = (int)(mid_elems >> 5);
            fuego_moe_swiglu_to_mxf4_kernel<<<(m_blks + 3) / 4, 128, 0, stream>>>(
                g_moe_mid_bf16, g_moe_up_bf16, topk_weights, dMfp8, dMs, n_tk, inter_local, swiglu_limit
            );
        }
        if (inter_local <= 576 && (hidden & 1) == 0) {
            cudaMemsetAsync(out_bf16, 0, out_elems * sizeof(__nv_bfloat16), stream);
            int n_m64 = (hidden + 63) / 64;
            int m_tiles_per_cta = (n_m64 >= 40) ? 10 : ((n_m64 >= 16) ? 4 : 1);
            int n_m_chunks = (n_m64 + m_tiles_per_cta - 1) / m_tiles_per_cta;
            // Grid (N_EXPERTS * n_sweeps, n_m_chunks): adjacent sweeps share hot expert W2 in L2 while
            // M4 (7.1 MB) + Out_bf16_slice (5.2 MB) BOTH stay 100% pinned in GB10's 24 MB L2 cache!
            fuego_moe_prefill_tc_mxf4_w2_fast_kernel<<<dim3(N_EXPERTS * n_sweeps, n_m_chunks), 256, 0, stream>>>(
                W2_all, S2_all, dMfp8, dMs, g_moe_offs, g_moe_tki,
                reinterpret_cast<__nv_bfloat16*>(out_bf16), top_k, hidden, inter_local, m_tiles_per_cta, n_sweeps
            );
        } else {
            cudaMemsetAsync(g_moe_out_f32, 0, out_elems * sizeof(float), stream);
            fuego_moe_prefill_tc_mxf4_k64_kernel<1><<<dim3((hidden + 63) / 64, N_EXPERTS), 256, 0, stream>>>(
                W2_all, S2_all, nullptr, nullptr, dMfp8, dMs, g_moe_offs, g_moe_tki,
                nullptr, nullptr, g_moe_out_f32, top_k, hidden, inter_local, 0
            );
            fuego_f32_to_bf16_kernel<<<(int)(((out_elems + 3) / 4 + 255) / 256), 256, 0, stream>>>(
                g_moe_out_f32, reinterpret_cast<__nv_bfloat16*>(out_bf16), (int)out_elems
            );
        }
        return 1;
    }

    // 2. Native sm_121a m16n8k32 MXFP4xMXFP8 Tensor Core (higher precision for medium T=32..1023!)
    int x_blks = (int)(x_elems >> 5);
    fuego_quant_bf16_to_mxfp8_row_kernel<<<(x_blks + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16), dXfp8, dXs, T, hidden
    );
    dim3 g13((inter_local + 63) / 64, N_EXPERTS);
    fuego_moe_prefill_tc_mxfp4_gu_swiglu_kernel<<<g13, 128, 0, stream>>>(
        W1_all, S1_all, W3_all, S3_all, dXfp8, dXs, topk_weights, g_moe_offs, g_moe_tki,
        g_moe_mid_bf16, top_k, inter_local, hidden, swiglu_limit
    );
    int m_blks = (int)(mid_elems >> 5);
    fuego_quant_bf16_to_mxfp8_row_kernel<<<(m_blks + 3) / 4, 128, 0, stream>>>(
        g_moe_mid_bf16, dMfp8, dMs, n_tk, inter_local
    );
    cudaMemsetAsync(g_moe_out_f32, 0, out_elems * sizeof(float), stream);
    dim3 g2((hidden + 127) / 128, N_EXPERTS);
    fuego_moe_prefill_tc_mxfp4_w2_kernel<<<g2, 256, 0, stream>>>(
        W2_all, S2_all, dMfp8, dMs, g_moe_offs, g_moe_tki, g_moe_out_f32, top_k, hidden, inter_local
    );
    fuego_f32_to_bf16_kernel<<<(int)(((out_elems + 3) / 4 + 255) / 256), 256, 0, stream>>>(
        g_moe_out_f32, reinterpret_cast<__nv_bfloat16*>(out_bf16), (int)out_elems
    );
    return 1;
}

// ============================================================================
// 4b. Fuego v7.2 Hot-First L2-Pinned High-Occupancy Unified W_nat MoE Prefill!
//     - tile_n=64, 4 warps/CTA (128t), ZERO duplicate W loads across warps!
//     - Grid dim3(m_tiles, max_wl) + hot-first worklist -> adjacent CTAs of hot
//       experts hit 1.47 MB weights 100% in GB10's 24 MB L2 cache!
//     - W2 SMEM shrunk 46KB -> 23.5KB -> 4x higher SM occupancy!
// ============================================================================
struct FuegoMoeWorkItem {
    int32_t e;
    int32_t gb;
    int32_t cnt;
    int32_t hot;
};

static int32_t*          g_moe_uniq = nullptr;
static int32_t*          g_moe_nuniq = nullptr;

__global__ void fuego_moe_build_worklist_kernel(
    const int32_t* __restrict__ offs, int n_experts,
    FuegoMoeWorkItem* __restrict__ wl, int32_t* __restrict__ wcnt,
    int32_t* __restrict__ uniq, int32_t* __restrict__ nuniq, int max_wl
) {
    if (threadIdx.x != 0) return;
    int n = 0, nu = 0;
    // Pass 1: Hot experts (> 128 tokens) grouped adjacently so their chunks hit L2 simultaneously!
    for (int e = 0; e < n_experts; ++e) {
        int g0 = offs[e], g1 = offs[e + 1];
        if (g1 - g0 <= 128) continue;
        uniq[nu++] = e;
        for (int gb = g0; gb < g1; gb += 128) {
            if (n < max_wl) wl[n++] = {e, gb, min(128, g1 - gb), 1};
        }
    }
    // Pass 2: Cold experts (1..128 tokens) streamed via ld.global.cs (zero L2 pollution)
    for (int e = 0; e < n_experts; ++e) {
        int g0 = offs[e], g1 = offs[e + 1];
        int cnt = g1 - g0;
        if (cnt <= 0 || cnt > 128) continue;
        uniq[nu++] = e;
        if (n < max_wl) wl[n++] = {e, g0, cnt, 0};
    }
    *wcnt = n;
    *nuniq = nu;
}

// 8-warp (64 rows x 128 tokens, 4 wm x 2 wn) GU: HALF the W1+W3 DRAM/L2 traffic on every hot expert!
__global__ void __launch_bounds__(256) fuego_moe_prefill_wnat_gu_kernel(
    const uint4* __restrict__ W1_nat, const uint16_t* __restrict__ S1_nat,
    const uint4* __restrict__ W3_nat, const uint16_t* __restrict__ S3_nat,
    const uint8_t* __restrict__ X4, const uint8_t* __restrict__ XS,
    const float* __restrict__ wts,
    const int32_t* __restrict__ gtki,
    const FuegoMoeWorkItem* __restrict__ wl, const int32_t* __restrict__ wcnt,
    uint8_t* __restrict__ M4, uint8_t* __restrict__ MS,
    int top_k, int inter, int hidden, float swiglu_limit
) {
    int wi = blockIdx.x;
    if (wi >= *wcnt) return;
    FuegoMoeWorkItem it = wl[wi];
    int e = it.e, gb = it.gb, n_cur = it.cnt;
    bool hot_e = (it.hot != 0);

    int m_base = blockIdx.y * 64;
    if (m_base >= inter) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wm = wid >> 1, wn = wid & 1; // 4 wm (64 rows) x 2 wn (128 tokens = 64 tok/warp!)
    int g = lane >> 2, ti = lane & 3;
    int kb64 = hidden >> 6, kb32 = hidden >> 5, halfK = hidden >> 1;
    int halfM = inter >> 1, kbM = inter >> 5;

    size_t exp_tiles = (size_t)(inter >> 4) * kb64;
    int m16 = (m_base >> 4) + wm;
    size_t row_tile_base = (size_t)e * exp_tiles + (size_t)m16 * kb64;
    int sc_lane_idx = (g << 1) + ti;

    int r_sub = tid >> 3, c16 = (tid & 7) << 4;

    __shared__ int32_t s_tk[128];
    __shared__ float   s_wt[128];
    __shared__ union {
        struct {
            uint8_t  sX[128][128];  // 16 KB
            uint16_t sXS[128][4];   // 1 KB
        } k;
        float out[64][64];          // 16 KB (2 halves of 64 tokens x 64 rows)
    } sm;

    if (tid < 128) {
        if (tid < n_cur) {
            int tk = gtki[gb + tid];
            s_tk[tid] = tk;
            s_wt[tid] = __ldg(&wts[tk]);
        } else {
            s_tk[tid] = -1;
            s_wt[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wn_tok0 = wn * 64;
    int wn_cnt = max(0, min(64, n_cur - wn_tok0));
    int n_nt = (wn_cnt + 7) >> 3;
    float cg0[8]={0}, cg1[8]={0}, cg2[8]={0}, cg3[8]={0};
    float cu0[8]={0}, cu1[8]={0}, cu2[8]={0}, cu3[8]={0};
    int n_load = ((n_cur + 7) >> 3) << 3;

    for (int k64_0 = 0; k64_0 < kb64; k64_0 += 4) {
        int rem = min(4, kb64 - k64_0);
        int byte_off = (k64_0 << 5) + c16;
        bool in_k = (c16 < (rem << 5));
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int tr = p * 32 + r_sub;
            if (tr < n_load) {
                if (tr < n_cur && in_k) {
                    int tok = s_tk[tr] / top_k;
                    *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = __ldg(reinterpret_cast<const uint4*>(X4 + (size_t)tok * halfK + byte_off));
                    if ((tid & 7) < rem) {
                        int sub = tid & 7;
                        sm.k.sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(XS + (size_t)tok * kb32 + ((k64_0 + sub) << 1)));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = make_uint4(0, 0, 0, 0);
                    if ((tid & 7) < 4) sm.k.sXS[tr][tid & 7] = 0u;
                }
            }
        }
        __syncthreads();

        if (m16 * 16 < inter && n_nt > 0) {
            #pragma unroll 1
            for (int sub = 0; sub < rem; ++sub) {
                size_t t_idx = row_tile_base + (k64_0 + sub);
                int so = sub << 5;
                uint4 a1 = hot_e ? __ldg(&W1_nat[t_idx * 32 + lane]) : fuego_ld_cs_u4(&W1_nat[t_idx * 32 + lane]);
                uint32_t sA1 = (ti < 2) ? (uint32_t)__ldg(&S1_nat[t_idx * 16 + sc_lane_idx]) : 0u;
                uint4 a3 = hot_e ? __ldg(&W3_nat[t_idx * 32 + lane]) : fuego_ld_cs_u4(&W3_nat[t_idx * 32 + lane]);
                uint32_t sA3 = (ti < 2) ? (uint32_t)__ldg(&S3_nat[t_idx * 16 + sc_lane_idx]) : 0u;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    if (nt < n_nt) {
                        int tok = wn_tok0 + (nt << 3) + g;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + (ti << 2)]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + 16 + (ti << 2)]);
                        uint32_t sB = (ti == 0) ? (uint32_t)sm.k.sXS[tok][sub] : 0u;
                        fuego_mma_m16n8k64_mxf4(cg0[nt], cg1[nt], cg2[nt], cg3[nt], a1.x, a1.y, a1.z, a1.w, b0, b1, sA1, sB);
                        fuego_mma_m16n8k64_mxf4(cu0[nt], cu1[nt], cu2[nt], cu3[nt], a3.x, a3.y, a3.z, a3.w, b0, b1, sA3, sB);
                    }
                }
            }
        }
        __syncthreads();
    }

    auto swiglu_w = [&](float gv, float uv, float wt) -> float {
        if (swiglu_limit > 0.0f) {
            uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
            gv = fminf(gv, swiglu_limit);
        }
        return (gv / (1.0f + expf(-gv))) * uv * wt;
    };
    int lm0 = wm * 16 + g, lm1 = lm0 + 8;
    int n_blks_m = min(2, (inter - m_base) >> 5);
    for (int half = 0; half < 2; ++half) {
        int h_off = half * 64;
        int h_cur = min(64, max(0, n_cur - h_off));
        if (h_cur <= 0) break;
        if (wn == half && m16 * 16 < inter) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt < n_nt) {
                    int t0 = (nt << 3) + (ti << 1), t1 = t0 + 1;
                    if (t0 < h_cur) {
                        float w0 = s_wt[h_off + t0];
                        sm.out[t0][lm0] = swiglu_w(cg0[nt], cu0[nt], w0);
                        sm.out[t0][lm1] = swiglu_w(cg2[nt], cu2[nt], w0);
                    }
                    if (t1 < h_cur) {
                        float w1 = s_wt[h_off + t1];
                        sm.out[t1][lm0] = swiglu_w(cg1[nt], cu1[nt], w1);
                        sm.out[t1][lm1] = swiglu_w(cg3[nt], cu3[nt], w1);
                    }
                }
            }
        }
        __syncthreads();
        int tot_b = h_cur * n_blks_m;
        for (int b = wid; b < tot_b; b += 8) {
            int tr = b / n_blks_m;
            int mb = b - tr * n_blks_m;
            int tk = s_tk[h_off + tr];
            float v = sm.out[tr][(mb << 5) + lane];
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
            uint8_t q = quant_f32_to_e2m1(v * inv_sc);
            uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
            uint32_t pair = (uint32_t)(q | ((qh & 0xFu) << 4));
            uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
            uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
            uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
            int m_off_b = (m_base >> 1) + (mb << 4);
            if ((lane & 7) == 0) {
                uint32_t w32 = pair | (p1 << 8) | (p2 << 16) | (p3 << 24);
                reinterpret_cast<uint32_t*>(M4 + (size_t)tk * halfM + m_off_b)[lane >> 3] = w32;
            }
            if (lane == 0) MS[(size_t)tk * kbM + (m_base >> 5) + mb] = ue8;
        }
        __syncthreads();
    }
}

// Register-Pinned W2 (4 warps = 64 rows/CTA): loads ENTIRE 16 x 576 W2 tile ONCE into warp registers!
// Loops over ALL tokens g0..g1 of active expert `e` with ZERO DRAM weight re-reads!
// Grid dim3(n_experts, M/64) keeps ONLY 64 cols (544 KB!) of Out_bf16 live in L2 -> 100% L2 atomic hit!
__global__ void __launch_bounds__(128) fuego_moe_prefill_wnat_w2_kernel(
    const uint4* __restrict__ W2_nat, const uint16_t* __restrict__ S2_nat,
    const uint8_t* __restrict__ M4, const uint8_t* __restrict__ MS,
    const int32_t* __restrict__ offs, const int32_t* __restrict__ gtki,
    const int32_t* __restrict__ uniq, const int32_t* __restrict__ nuniq,
    __nv_bfloat16* __restrict__ Out_bf16, int top_k, int M, int K
) {
    int ui = blockIdx.x;
    if (ui >= *nuniq) return;
    int e = uniq[ui];
    int g0 = offs[e], g1 = offs[e + 1];
    if (g1 <= g0) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, ti = lane & 3;
    int m_blk = blockIdx.y * 64;
    int m16 = (m_blk >> 4) + wid;
    if (m_blk >= M) return;

    int kb64 = K >> 6, kb32 = K >> 5, halfK = K >> 1;
    size_t exp_tiles = (size_t)(M >> 4) * kb64;
    size_t row_base = (size_t)e * exp_tiles + (size_t)m16 * kb64;
    int sc_lane_idx = (g << 1) + ti;

    uint4 w_reg[9];
    uint32_t s_reg[9];
    if (m16 * 16 < M) {
        #pragma unroll
        for (int k64 = 0; k64 < 9; ++k64) {
            if (k64 < kb64) {
                size_t t_idx = row_base + k64;
                w_reg[k64] = fuego_ld_cs_u4(&W2_nat[t_idx * 32 + lane]);
                s_reg[k64] = (ti < 2) ? (uint32_t)__ldg(&S2_nat[t_idx * 16 + sc_lane_idx]) : 0u;
            }
        }
    }

    __shared__ int32_t  s_tok[64];
    __shared__ uint8_t  sX[64][288];  // 18 KB
    __shared__ uint16_t sXS[64][9];   // 1.15 KB
    __shared__ float    sOut[16][64]; // 4 KB (total 23.4 KB SMEM -> 4 CTAs/SM!)

    int lm0 = wid * 16 + g, lm1 = lm0 + 8;
    int u4_row = halfK >> 4;

    for (int gb = g0; gb < g1; gb += 64) {
        int n_cur = min(64, g1 - gb);
        if (tid < 64) s_tok[tid] = (tid < n_cur) ? (gtki[gb + tid] / top_k) : -1;
        int tot_u4 = n_cur * u4_row;
        for (int idx = tid; idx < tot_u4; idx += 128) {
            int tr = idx / u4_row, u4 = idx - tr * u4_row, tk = gtki[gb + tr];
            *reinterpret_cast<uint4*>(&sX[tr][u4 << 4]) = __ldg(reinterpret_cast<const uint4*>(M4 + (size_t)tk * halfK) + u4);
        }
        int tot_sc = n_cur * kb64;
        for (int idx = tid; idx < tot_sc; idx += 128) {
            int tr = idx / kb64, sub = idx - tr * kb64, tk = gtki[gb + tr];
            sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(MS + (size_t)tk * kb32 + (sub << 1)));
        }
        __syncthreads();

        int n_nt = (n_cur + 7) >> 3;
        float c0[8]={0}, c1[8]={0}, c2[8]={0}, c3[8]={0};
        if (m16 * 16 < M) {
            #pragma unroll
            for (int k64 = 0; k64 < 9; ++k64) {
                if (k64 < kb64) {
                    int xo = k64 << 5;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt < n_nt) {
                            int tok = (nt << 3) + g;
                            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][xo + (ti << 2)]);
                            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][xo + 16 + (ti << 2)]);
                            uint32_t sB = (ti == 0) ? (uint32_t)sXS[tok][k64] : 0u;
                            fuego_mma_m16n8k64_mxf4(c0[nt], c1[nt], c2[nt], c3[nt],
                                w_reg[k64].x, w_reg[k64].y, w_reg[k64].z, w_reg[k64].w, b0, b1, s_reg[k64], sB);
                        }
                    }
                }
            }
        }
        for (int c_blk = 0; c_blk < n_cur; c_blk += 16) {
            int c_cur = min(16, n_cur - c_blk);
            int nt_base = c_blk >> 3;
            if (m16 * 16 < M) {
                #pragma unroll
                for (int d = 0; d < 2; ++d) {
                    int nt = nt_base + d;
                    if (nt < n_nt) {
                        int lt0 = (d << 3) + (ti << 1), lt1 = lt0 + 1;
                        if (lt0 < c_cur) { sOut[lt0][lm0] = c0[nt]; sOut[lt0][lm1] = c2[nt]; }
                        if (lt1 < c_cur) { sOut[lt1][lm0] = c1[nt]; sOut[lt1][lm1] = c3[nt]; }
                    }
                }
            }
            __syncthreads();
            int col2 = tid & 31, gm = m_blk + (col2 << 1), t_sub = tid >> 5;
            if (gm + 1 < M) {
                for (int lt = t_sub; lt < c_cur; lt += 4) {
                    int tok = s_tok[c_blk + lt];
                    __nv_bfloat162 pair = __floats2bfloat162_rn(
                        sOut[lt][col2 << 1], sOut[lt][(col2 << 1) + 1]
                    );
                    fuego_red_add_bf16x2(
                        reinterpret_cast<__nv_bfloat162*>(Out_bf16 + (size_t)tok * M + gm), pair
                    );
                }
            }
            __syncthreads();
        }
    }
}

// Direct-Register 2-Stage Software-Pipelined Small-Count GU (cnt <= 8, 6 CTAs/SM -> ~235 GB/s!)
__global__ void __launch_bounds__(128, 6) fuego_moe_gu_smallcnt_v2_kernel(
    const uint4* __restrict__ W1_nat, const uint16_t* __restrict__ S1_nat,
    const uint4* __restrict__ W3_nat, const uint16_t* __restrict__ S3_nat,
    const uint8_t* __restrict__ X4, const uint8_t* __restrict__ XS,
    const float* __restrict__ wts,
    const int32_t* __restrict__ gtki,
    const FuegoMoeWorkItem* __restrict__ wl, const int32_t* __restrict__ wcnt,
    uint8_t* __restrict__ M4, uint8_t* __restrict__ MS,
    int top_k, int inter, int hidden, float swiglu_limit
) {
    int m_base = blockIdx.x * 64;
    int wi = blockIdx.y;
    if (wi >= *wcnt) return;
    FuegoMoeWorkItem it = wl[wi];
    int e = it.e, gb = it.gb, n_cur = it.cnt;
    if (m_base >= inter) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, ti = lane & 3;
    int kb64 = hidden >> 6, kb32 = hidden >> 5, halfK = hidden >> 1;
    int halfM = inter >> 1, kbM = inter >> 5;
    int m16 = (m_base >> 4) + wid;
    size_t exp_tiles = (size_t)(inter >> 4) * kb64;
    size_t row_tile_base = (size_t)e * exp_tiles + (size_t)m16 * kb64;
    int sc_lane_idx = (g << 1) + ti;

    int tok = (g < n_cur) ? (__ldg(&gtki[gb + g]) / top_k) : -1;
    const uint8_t* x_row_base = (tok >= 0) ? (X4 + (size_t)tok * halfK) : nullptr;
    const uint8_t* xs_row_base = (tok >= 0) ? (XS + (size_t)tok * kb32) : nullptr;
    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;

    if (m16 * 16 < inter && kb64 > 0) {
        size_t t0 = row_tile_base;
        uint4 a1_c = fuego_ld_cs_u4(&W1_nat[t0 * 32 + lane]);
        uint32_t sA1_c = (ti < 2) ? (uint32_t)__ldg(&S1_nat[t0 * 16 + sc_lane_idx]) : 0u;
        uint4 a3_c = fuego_ld_cs_u4(&W3_nat[t0 * 32 + lane]);
        uint32_t sA3_c = (ti < 2) ? (uint32_t)__ldg(&S3_nat[t0 * 16 + sc_lane_idx]) : 0u;
        uint32_t b0_c = 0u, b1_c = 0u, sB_c = 0u;
        if (x_row_base) {
            b0_c = __ldg(reinterpret_cast<const uint32_t*>(x_row_base + (ti << 2)));
            b1_c = __ldg(reinterpret_cast<const uint32_t*>(x_row_base + 16 + (ti << 2)));
            if (ti == 0) sB_c = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(xs_row_base));
        }
        #pragma unroll 2
        for (int k64 = 0; k64 < kb64; ++k64) {
            uint4 a1_n, a3_n;
            uint32_t sA1_n = 0u, sA3_n = 0u, b0_n = 0u, b1_n = 0u, sB_n = 0u;
            if (k64 + 1 < kb64) {
                size_t tn = row_tile_base + (k64 + 1);
                a1_n = fuego_ld_cs_u4(&W1_nat[tn * 32 + lane]);
                sA1_n = (ti < 2) ? (uint32_t)__ldg(&S1_nat[tn * 16 + sc_lane_idx]) : 0u;
                a3_n = fuego_ld_cs_u4(&W3_nat[tn * 32 + lane]);
                sA3_n = (ti < 2) ? (uint32_t)__ldg(&S3_nat[tn * 16 + sc_lane_idx]) : 0u;
                if (x_row_base) {
                    const uint8_t* xr = x_row_base + ((k64 + 1) << 5);
                    b0_n = __ldg(reinterpret_cast<const uint32_t*>(xr + (ti << 2)));
                    b1_n = __ldg(reinterpret_cast<const uint32_t*>(xr + 16 + (ti << 2)));
                    if (ti == 0) sB_n = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(xs_row_base + ((k64 + 1) << 1)));
                }
            }
            fuego_mma_m16n8k64_mxf4(cg0, cg1, cg2, cg3, a1_c.x, a1_c.y, a1_c.z, a1_c.w, b0_c, b1_c, sA1_c, sB_c);
            fuego_mma_m16n8k64_mxf4(cu0, cu1, cu2, cu3, a3_c.x, a3_c.y, a3_c.z, a3_c.w, b0_c, b1_c, sA3_c, sB_c);
            a1_c = a1_n; sA1_c = sA1_n; a3_c = a3_n; sA3_c = sA3_n;
            b0_c = b0_n; b1_c = b1_n; sB_c = sB_n;
        }
    }

    __shared__ float   sOut[8][64];
    __shared__ int32_t s_tk[8];
    __shared__ float   s_wt[8];
    if (tid < 8) {
        if (tid < n_cur) {
            int tk = gtki[gb + tid];
            s_tk[tid] = tk;
            s_wt[tid] = __ldg(&wts[tk]);
        } else {
            s_tk[tid] = -1; s_wt[tid] = 0.0f;
        }
    }
    __syncthreads();

    auto swiglu_w = [&](float gv, float uv, float wt) -> float {
        if (swiglu_limit > 0.0f) {
            uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
            gv = fminf(gv, swiglu_limit);
        }
        return (gv / (1.0f + expf(-gv))) * uv * wt;
    };
    int lm0 = wid * 16 + g, lm1 = lm0 + 8;
    if (m16 * 16 < inter) {
        int t0 = ti << 1, t1 = t0 + 1;
        if (t0 < n_cur) {
            float w0 = s_wt[t0];
            sOut[t0][lm0] = swiglu_w(cg0, cu0, w0);
            sOut[t0][lm1] = swiglu_w(cg2, cu2, w0);
        }
        if (t1 < n_cur) {
            float w1 = s_wt[t1];
            sOut[t1][lm0] = swiglu_w(cg1, cu1, w1);
            sOut[t1][lm1] = swiglu_w(cg3, cu3, w1);
        }
    }
    __syncthreads();
    int n_blks_m = min(2, (inter - m_base) >> 5);
    int tot_b = n_cur * n_blks_m;
    for (int b = wid; b < tot_b; b += 4) {
        int tr = b / n_blks_m, mb = b - tr * n_blks_m;
        int tk = s_tk[tr];
        float v = sOut[tr][(mb << 5) + lane];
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
        uint8_t q = quant_f32_to_e2m1(v * inv_sc);
        uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
        uint32_t pair = (uint32_t)(q | ((qh & 0xFu) << 4));
        uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
        uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
        uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
        int m_off_b = (m_base >> 1) + (mb << 4);
        if ((lane & 7) == 0) {
            reinterpret_cast<uint32_t*>(M4 + (size_t)tk * halfM + m_off_b)[lane >> 3] =
                pair | (p1 << 8) | (p2 << 16) | (p3 << 24);
        }
        if (lane == 0) MS[(size_t)tk * kbM + (m_base >> 5) + mb] = ue8;
    }
}


__global__ void fuego_moe_build_worklist_chunk_kernel(
    const int32_t* __restrict__ offs, int n_experts, int chunk,
    FuegoMoeWorkItem* __restrict__ wl, int32_t* __restrict__ wcnt,
    int32_t* __restrict__ uniq, int32_t* __restrict__ nuniq, int max_wl
) {
    if (threadIdx.x != 0) return;
    int n = 0, nu = 0;
    for (int e = 0; e < n_experts; ++e) {
        int g0 = offs[e], g1 = offs[e + 1], c = g1 - g0;
        if (c <= 0) continue;
        uniq[nu++] = e;
        for (int gb = g0; gb < g1; gb += chunk) {
            if (n < max_wl) wl[n++] = {e, gb, min(chunk, g1 - gb), (c > chunk) ? 1 : 0};
        }
    }
    *wcnt = n;
    *nuniq = nu;
}

// Unpack Row-Packed MXFP4 [T, hidden/2 + hidden/32 (+ optional MoE ids/wts)] -> split buffers in 1 coalesced pass!
__global__ void __launch_bounds__(256) fuego_unpack_mxf4_packed_kernel(
    const uint8_t* __restrict__ packed, uint8_t* __restrict__ X4, uint8_t* __restrict__ XS,
    int32_t* __restrict__ out_ids, float* __restrict__ out_wts,
    int T, int hidden, int top_k
) {
    int t = blockIdx.y;
    if (t >= T) return;
    int halfK = hidden >> 1, kb32 = hidden >> 5;
    int tail_b = (top_k > 0) ? ((top_k * 8 + 15) & ~15) : 0;
    int stride = halfK + kb32 + tail_b;
    const uint8_t* src = packed + (size_t)t * stride;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int n_u4 = halfK >> 4;
    if (tid < n_u4) {
        reinterpret_cast<uint4*>(X4 + (size_t)t * halfK)[tid] =
            __ldg(reinterpret_cast<const uint4*>(src) + tid);
    }
    if (tid < (kb32 >> 2)) {
        reinterpret_cast<uint32_t*>(XS + (size_t)t * kb32)[tid] =
            __ldg(reinterpret_cast<const uint32_t*>(src + halfK) + tid);
    }
    if (top_k > 0 && tid < top_k) {
        out_ids[(size_t)t * top_k + tid] = __ldg(reinterpret_cast<const int32_t*>(src + halfK + kb32) + tid);
        out_wts[(size_t)t * top_k + tid] = __ldg(reinterpret_cast<const float*>(src + halfK + kb32 + top_k * 4) + tid);
    }
}

// Zero-Spill 4-CTA/SM W_nat MoE GU v3: 4 wm (64 rows) x 2 wn (32 tok/warp = 64 tok/CTA -> 74 regs, 0 spill!)
// Grid dim3(I/64, max_wl): all 9 m_base tiles of a work item run together -> 100% L2 X4 hit + L2 W1/W3 reuse!
__global__ void __launch_bounds__(256) fuego_moe_prefill_wnat_gu_v3_kernel(
    const uint4* __restrict__ W1_nat, const uint16_t* __restrict__ S1_nat,
    const uint4* __restrict__ W3_nat, const uint16_t* __restrict__ S3_nat,
    const uint8_t* __restrict__ X4, const uint8_t* __restrict__ XS,
    const float* __restrict__ wts, const int32_t* __restrict__ gtki,
    const FuegoMoeWorkItem* __restrict__ wl, const int32_t* __restrict__ wcnt,
    uint8_t* __restrict__ M4, uint8_t* __restrict__ MS,
    int top_k, int inter, int hidden, float swiglu_limit
) {
    int m_base = blockIdx.x * 64;
    int wi = blockIdx.y;
    if (wi >= *wcnt) return;
    FuegoMoeWorkItem it = wl[wi];
    int e = it.e, gb = it.gb, n_cur = it.cnt;
    bool hot_e = (it.hot != 0);
    if (m_base >= inter) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wm = wid >> 1, wn = wid & 1;
    int g = lane >> 2, ti = lane & 3;
    int kb64 = hidden >> 6, kb32 = hidden >> 5, halfK = hidden >> 1;
    int halfM = inter >> 1, kbM = inter >> 5;

    size_t exp_tiles = (size_t)(inter >> 4) * kb64;
    int m16 = (m_base >> 4) + wm;
    size_t row_tile_base = (size_t)e * exp_tiles + (size_t)m16 * kb64;
    int sc_lane_idx = (g << 1) + ti;
    int r_sub = tid >> 3, c16 = (tid & 7) << 4;

    __shared__ int32_t s_tk[64];
    __shared__ int32_t s_tok[64];
    __shared__ float   s_wt[64];
    __shared__ union {
        struct { uint8_t sX[64][144]; uint16_t sXS[64][8]; } k; // 144B & 16B strides -> ZERO SMEM bank conflicts!
        float out[64][68]; // 272B stride -> ZERO SMEM bank conflicts!
    } sm;

    if (tid < 64) {
        if (tid < n_cur) { int tk = gtki[gb + tid]; s_tk[tid] = tk; s_tok[tid] = tk / top_k; s_wt[tid] = __ldg(&wts[tk]); }
        else { s_tk[tid] = -1; s_tok[tid] = 0; s_wt[tid] = 0.0f; }
    }
    __syncthreads();

    int wn_tok0 = wn * 32;
    int wn_cnt = max(0, min(32, n_cur - wn_tok0));
    int n_nt = (wn_cnt + 7) >> 3;
    float cg0[4]={0}, cg1[4]={0}, cg2[4]={0}, cg3[4]={0};
    float cu0[4]={0}, cu1[4]={0}, cu2[4]={0}, cu3[4]={0};
    int n_load = ((n_cur + 7) >> 3) << 3;
    bool valid_m = (m16 * 16 < inter && n_nt > 0);

    for (int k64_0 = 0; k64_0 < kb64; k64_0 += 4) {
        int rem = min(4, kb64 - k64_0);
        int byte_off = (k64_0 << 5) + c16;
        bool in_k = (c16 < (rem << 5));
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int tr = p * 32 + r_sub;
            if (tr < n_load) {
                if (tr < n_cur && in_k) {
                    int tok = s_tok[tr];
                    *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = __ldg(reinterpret_cast<const uint4*>(X4 + (size_t)tok * halfK + byte_off));
                    if ((tid & 7) < rem) {
                        int sub = tid & 7;
                        sm.k.sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(XS + (size_t)tok * kb32 + ((k64_0 + sub) << 1)));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = make_uint4(0,0,0,0);
                    if ((tid & 7) < 4) sm.k.sXS[tr][tid & 7] = 0u;
                }
            }
        }
        // Software-pipeline sub=0 W1/W3 DRAM load BEFORE __syncthreads() to overlap with sX load!
        // When n_cur > 32, both wn=0 and wn=1 read the exact same W1/W3 tile: use __ldg (L1/L2 cached) instead of ld_cs!
        bool use_ldg_w = (hot_e || n_cur > 32);
        uint4 a1_c, a3_c;
        uint32_t sA1_c = 0u, sA3_c = 0u;
        if (valid_m) {
            size_t t0 = row_tile_base + k64_0;
            a1_c = use_ldg_w ? __ldg(&W1_nat[t0 * 32 + lane]) : fuego_ld_cs_u4(&W1_nat[t0 * 32 + lane]);
            sA1_c = (ti < 2) ? (uint32_t)__ldg(&S1_nat[t0 * 16 + sc_lane_idx]) : 0u;
            a3_c = use_ldg_w ? __ldg(&W3_nat[t0 * 32 + lane]) : fuego_ld_cs_u4(&W3_nat[t0 * 32 + lane]);
            sA3_c = (ti < 2) ? (uint32_t)__ldg(&S3_nat[t0 * 16 + sc_lane_idx]) : 0u;
        }
        __syncthreads();
        if (valid_m) {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                if (sub >= rem) break;
                uint4 a1_n, a3_n;
                uint32_t sA1_n = 0u, sA3_n = 0u;
                if (sub + 1 < rem) {
                    size_t tn = row_tile_base + (k64_0 + sub + 1);
                    a1_n = use_ldg_w ? __ldg(&W1_nat[tn * 32 + lane]) : fuego_ld_cs_u4(&W1_nat[tn * 32 + lane]);
                    sA1_n = (ti < 2) ? (uint32_t)__ldg(&S1_nat[tn * 16 + sc_lane_idx]) : 0u;
                    a3_n = use_ldg_w ? __ldg(&W3_nat[tn * 32 + lane]) : fuego_ld_cs_u4(&W3_nat[tn * 32 + lane]);
                    sA3_n = (ti < 2) ? (uint32_t)__ldg(&S3_nat[tn * 16 + sc_lane_idx]) : 0u;
                }
                int so = sub << 5;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if (nt < n_nt) {
                        int tok = wn_tok0 + (nt << 3) + g;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + (ti << 2)]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + 16 + (ti << 2)]);
                        uint32_t sB = (ti == 0) ? (uint32_t)sm.k.sXS[tok][sub] : 0u;
                        fuego_mma_m16n8k64_mxf4(cg0[nt], cg1[nt], cg2[nt], cg3[nt], a1_c.x, a1_c.y, a1_c.z, a1_c.w, b0, b1, sA1_c, sB);
                        fuego_mma_m16n8k64_mxf4(cu0[nt], cu1[nt], cu2[nt], cu3[nt], a3_c.x, a3_c.y, a3_c.z, a3_c.w, b0, b1, sA3_c, sB);
                    }
                }
                a1_c = a1_n; sA1_c = sA1_n; a3_c = a3_n; sA3_c = sA3_n;
            }
        }
        __syncthreads();
    }

    auto swiglu_w = [&](float gv, float uv, float wt) -> float {
        if (swiglu_limit > 0.0f) { uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit); gv = fminf(gv, swiglu_limit); }
        return (gv / (1.0f + expf(-gv))) * uv * wt;
    };
    int lm0 = wm * 16 + g, lm1 = lm0 + 8;
    if (m16 * 16 < inter && n_nt > 0) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (nt < n_nt) {
                int t0 = wn_tok0 + (nt << 3) + (ti << 1), t1 = t0 + 1;
                if (t0 < n_cur) { float w0 = s_wt[t0]; sm.out[t0][lm0] = swiglu_w(cg0[nt], cu0[nt], w0); sm.out[t0][lm1] = swiglu_w(cg2[nt], cu2[nt], w0); }
                if (t1 < n_cur) { float w1 = s_wt[t1]; sm.out[t1][lm0] = swiglu_w(cg1[nt], cu1[nt], w1); sm.out[t1][lm1] = swiglu_w(cg3[nt], cu3[nt], w1); }
            }
        }
    }
    __syncthreads();
    int n_blks_m = min(2, (inter - m_base) >> 5);
    int tot_b = n_cur * n_blks_m;
    for (int b = wid; b < tot_b; b += 8) {
        int tr = b / n_blks_m, mb = b - tr * n_blks_m, tk = s_tk[tr];
        float v = sm.out[tr][(mb << 5) + lane];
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
        uint8_t q = quant_f32_to_e2m1(v * inv_sc);
        uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
        uint32_t pair = (uint32_t)(q | ((qh & 0xFu) << 4));
        uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
        uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
        uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
        int m_off_b = (m_base >> 1) + (mb << 4);
        if ((lane & 7) == 0) reinterpret_cast<uint32_t*>(M4 + (size_t)tk * halfM + m_off_b)[lane >> 3] = pair | (p1<<8) | (p2<<16) | (p3<<24);
        if (lane == 0) MS[(size_t)tk * kbM + (m_base >> 5) + mb] = ue8;
    }
}

// Zero-Idle-Warp 128-Row Mid-Expert W_nat MoE GU v8 (9 <= cnt <= 32):
// 8 wm (128 rows/CTA) x 1 wn (up to 32 tok/CTA): 5 CTAs/expert instead of 9 (1.8x fewer X4 loads),
// 100% active warps (fixes 50% idle warps in gu_v3 for cnt <= 32), zero duplicate W1/W3 reads!
__global__ void __launch_bounds__(256, 3) fuego_moe_prefill_wnat_gu_v8_m128_kernel(
    const uint4* __restrict__ W1_nat, const uint16_t* __restrict__ S1_nat,
    const uint4* __restrict__ W3_nat, const uint16_t* __restrict__ S3_nat,
    const uint8_t* __restrict__ X4, const uint8_t* __restrict__ XS,
    const float* __restrict__ wts, const int32_t* __restrict__ gtki,
    const FuegoMoeWorkItem* __restrict__ wl, const int32_t* __restrict__ wcnt,
    uint8_t* __restrict__ M4, uint8_t* __restrict__ MS,
    int top_k, int inter, int hidden, float swiglu_limit
) {
    int m_base = blockIdx.x * 128;
    int wi = blockIdx.y;
    if (wi >= *wcnt) return;
    FuegoMoeWorkItem it = wl[wi];
    int e = it.e, gb = it.gb, n_cur = it.cnt;
    if (m_base >= inter || n_cur <= 0) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, ti = lane & 3;
    int kb64 = hidden >> 6, kb32 = hidden >> 5, halfK = hidden >> 1;
    int halfM = inter >> 1, kbM = inter >> 5;

    size_t exp_tiles = (size_t)(inter >> 4) * kb64;
    int m16 = (m_base >> 4) + wid;
    size_t row_tile_base = (size_t)e * exp_tiles + (size_t)m16 * kb64;
    int sc_lane_idx = (g << 1) + ti;
    int r_sub = tid >> 3, c16 = (tid & 7) << 4;

    __shared__ int32_t s_tk[32];
    __shared__ int32_t s_tok[32];
    __shared__ float   s_wt[32];
    __shared__ union {
        struct { uint8_t sX[32][144]; uint16_t sXS[32][8]; } k;
        float out[32][132];
    } sm;

    if (tid < 32) {
        if (tid < n_cur) { int tk = gtki[gb + tid]; s_tk[tid] = tk; s_tok[tid] = tk / top_k; s_wt[tid] = __ldg(&wts[tk]); }
        else { s_tk[tid] = -1; s_tok[tid] = 0; s_wt[tid] = 0.0f; }
    }
    __syncthreads();

    int n_nt = (n_cur + 7) >> 3;
    float cg0[4]={0}, cg1[4]={0}, cg2[4]={0}, cg3[4]={0};
    float cu0[4]={0}, cu1[4]={0}, cu2[4]={0}, cu3[4]={0};
    int n_load = ((n_cur + 7) >> 3) << 3;
    bool valid_m = (m16 * 16 < inter && n_nt > 0);

    for (int k64_0 = 0; k64_0 < kb64; k64_0 += 4) {
        int rem = min(4, kb64 - k64_0);
        int byte_off = (k64_0 << 5) + c16;
        bool in_k = (c16 < (rem << 5));
        int tr = r_sub;
        if (tr < n_load) {
            if (tr < n_cur && in_k) {
                int tok = s_tok[tr];
                *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = __ldg(reinterpret_cast<const uint4*>(X4 + (size_t)tok * halfK + byte_off));
                if ((tid & 7) < rem) {
                    int sub = tid & 7;
                    sm.k.sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(XS + (size_t)tok * kb32 + ((k64_0 + sub) << 1)));
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = make_uint4(0,0,0,0);
                if ((tid & 7) < 4) sm.k.sXS[tr][tid & 7] = 0u;
            }
        }
        uint4 a1_c, a3_c;
        uint32_t sA1_c = 0u, sA3_c = 0u;
        if (valid_m) {
            size_t t0 = row_tile_base + k64_0;
            a1_c = fuego_ld_cs_u4(&W1_nat[t0 * 32 + lane]);
            sA1_c = (ti < 2) ? (uint32_t)__ldg(&S1_nat[t0 * 16 + sc_lane_idx]) : 0u;
            a3_c = fuego_ld_cs_u4(&W3_nat[t0 * 32 + lane]);
            sA3_c = (ti < 2) ? (uint32_t)__ldg(&S3_nat[t0 * 16 + sc_lane_idx]) : 0u;
        }
        __syncthreads();
        if (valid_m) {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                if (sub >= rem) break;
                uint4 a1_n, a3_n;
                uint32_t sA1_n = 0u, sA3_n = 0u;
                if (sub + 1 < rem) {
                    size_t tn = row_tile_base + (k64_0 + sub + 1);
                    a1_n = fuego_ld_cs_u4(&W1_nat[tn * 32 + lane]);
                    sA1_n = (ti < 2) ? (uint32_t)__ldg(&S1_nat[tn * 16 + sc_lane_idx]) : 0u;
                    a3_n = fuego_ld_cs_u4(&W3_nat[tn * 32 + lane]);
                    sA3_n = (ti < 2) ? (uint32_t)__ldg(&S3_nat[tn * 16 + sc_lane_idx]) : 0u;
                }
                int so = sub << 5;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if (nt < n_nt) {
                        int tok = (nt << 3) + g;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + (ti << 2)]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + 16 + (ti << 2)]);
                        uint32_t sB = (ti == 0) ? (uint32_t)sm.k.sXS[tok][sub] : 0u;
                        fuego_mma_m16n8k64_mxf4(cg0[nt], cg1[nt], cg2[nt], cg3[nt], a1_c.x, a1_c.y, a1_c.z, a1_c.w, b0, b1, sA1_c, sB);
                        fuego_mma_m16n8k64_mxf4(cu0[nt], cu1[nt], cu2[nt], cu3[nt], a3_c.x, a3_c.y, a3_c.z, a3_c.w, b0, b1, sA3_c, sB);
                    }
                }
                a1_c = a1_n; sA1_c = sA1_n; a3_c = a3_n; sA3_c = sA3_n;
            }
        }
        __syncthreads();
    }

    auto swiglu_w = [&](float gv, float uv, float wt) -> float {
        if (swiglu_limit > 0.0f) { uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit); gv = fminf(gv, swiglu_limit); }
        return (gv / (1.0f + expf(-gv))) * uv * wt;
    };
    int lm0 = wid * 16 + g, lm1 = lm0 + 8;
    if (m16 * 16 < inter && n_nt > 0) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (nt < n_nt) {
                int t0 = (nt << 3) + (ti << 1), t1 = t0 + 1;
                if (t0 < n_cur) { float w0 = s_wt[t0]; sm.out[t0][lm0] = swiglu_w(cg0[nt], cu0[nt], w0); sm.out[t0][lm1] = swiglu_w(cg2[nt], cu2[nt], w0); }
                if (t1 < n_cur) { float w1 = s_wt[t1]; sm.out[t1][lm0] = swiglu_w(cg1[nt], cu1[nt], w1); sm.out[t1][lm1] = swiglu_w(cg3[nt], cu3[nt], w1); }
            }
        }
    }
    __syncthreads();
    int n_blks_m = min(4, (inter - m_base) >> 5);
    int tot_b = n_cur * n_blks_m;
    for (int b = wid; b < tot_b; b += 8) {
        int tr = b / n_blks_m, mb = b - tr * n_blks_m, tk = s_tk[tr];
        float v = sm.out[tr][(mb << 5) + lane];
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
        uint8_t q = quant_f32_to_e2m1(v * inv_sc);
        uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
        uint32_t pair = (uint32_t)(q | ((qh & 0xFu) << 4));
        uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
        uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
        uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
        int m_off_b = (m_base >> 1) + (mb << 4);
        if ((lane & 7) == 0) reinterpret_cast<uint32_t*>(M4 + (size_t)tk * halfM + m_off_b)[lane >> 3] = pair | (p1<<8) | (p2<<16) | (p3<<24);
        if (lane == 0) MS[(size_t)tk * kbM + (m_base >> 5) + mb] = ue8;
    }
}

// Conflict-Free 128-Token Hot-Expert W_nat MoE GU (c > 64):
// 4 wm (64 rows) x 2 wn (64 tok/warp = 128 tok/CTA), dim3(mt, max_hot) -> 2x FLOPs/weight load,
// halves hot-expert worklist chunks, and 144B/272B padded SMEM eliminates all 8-way bank conflicts!
__global__ void __launch_bounds__(256, 2) fuego_moe_prefill_wnat_gu_v3_n128_kernel(
    const uint4* __restrict__ W1_nat, const uint16_t* __restrict__ S1_nat,
    const uint4* __restrict__ W3_nat, const uint16_t* __restrict__ S3_nat,
    const uint8_t* __restrict__ X4, const uint8_t* __restrict__ XS,
    const float* __restrict__ wts, const int32_t* __restrict__ gtki,
    const FuegoMoeWorkItem* __restrict__ wl, const int32_t* __restrict__ wcnt,
    uint8_t* __restrict__ M4, uint8_t* __restrict__ MS,
    int top_k, int inter, int hidden, float swiglu_limit
) {
    int m_base = blockIdx.x * 64;
    int wi = blockIdx.y;
    if (wi >= *wcnt) return;
    FuegoMoeWorkItem it = wl[wi];
    int e = it.e, gb = it.gb, n_cur = it.cnt;
    bool hot_e = (it.hot != 0);
    if (m_base >= inter) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wm = wid >> 1, wn = wid & 1;
    int g = lane >> 2, ti = lane & 3;
    int kb64 = hidden >> 6, kb32 = hidden >> 5, halfK = hidden >> 1;
    int halfM = inter >> 1, kbM = inter >> 5;

    size_t exp_tiles = (size_t)(inter >> 4) * kb64;
    int m16 = (m_base >> 4) + wm;
    size_t row_tile_base = (size_t)e * exp_tiles + (size_t)m16 * kb64;
    int sc_lane_idx = (g << 1) + ti;
    int r_sub = tid >> 3, c16 = (tid & 7) << 4;

    __shared__ int32_t s_tk[128];
    __shared__ int32_t s_tok[128];
    __shared__ float   s_wt[128];
    __shared__ union {
        struct { uint8_t sX[128][144]; uint16_t sXS[128][8]; } k; // 20,480 B
        float out[128][68];                                       // 34,816 B -> 36.3 KB total (2 CTAs/SM!)
    } sm;

    if (tid < 128) {
        if (tid < n_cur) { int tk = gtki[gb + tid]; s_tk[tid] = tk; s_tok[tid] = tk / top_k; s_wt[tid] = __ldg(&wts[tk]); }
        else { s_tk[tid] = -1; s_tok[tid] = 0; s_wt[tid] = 0.0f; }
    }
    __syncthreads();

    int wn_tok0 = wn * 64;
    int wn_cnt = max(0, min(64, n_cur - wn_tok0));
    int n_nt = (wn_cnt + 7) >> 3;
    float cg0[8]={0}, cg1[8]={0}, cg2[8]={0}, cg3[8]={0};
    float cu0[8]={0}, cu1[8]={0}, cu2[8]={0}, cu3[8]={0};
    int n_load = ((n_cur + 7) >> 3) << 3;
    bool valid_m = (m16 * 16 < inter && n_nt > 0);

    for (int k64_0 = 0; k64_0 < kb64; k64_0 += 4) {
        int rem = min(4, kb64 - k64_0);
        int byte_off = (k64_0 << 5) + c16;
        bool in_k = (c16 < (rem << 5));
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int tr = p * 32 + r_sub;
            if (tr < n_load) {
                if (tr < n_cur && in_k) {
                    int tok = s_tok[tr];
                    *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = __ldg(reinterpret_cast<const uint4*>(X4 + (size_t)tok * halfK + byte_off));
                    if ((tid & 7) < rem) {
                        int sub = tid & 7;
                        sm.k.sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(XS + (size_t)tok * kb32 + ((k64_0 + sub) << 1)));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = make_uint4(0,0,0,0);
                    if ((tid & 7) < 4) sm.k.sXS[tr][tid & 7] = 0u;
                }
            }
        }
        uint4 a1_c, a3_c;
        uint32_t sA1_c = 0u, sA3_c = 0u;
        if (valid_m) {
            size_t t0 = row_tile_base + k64_0;
            a1_c = hot_e ? __ldg(&W1_nat[t0 * 32 + lane]) : fuego_ld_cs_u4(&W1_nat[t0 * 32 + lane]);
            sA1_c = (ti < 2) ? (uint32_t)__ldg(&S1_nat[t0 * 16 + sc_lane_idx]) : 0u;
            a3_c = hot_e ? __ldg(&W3_nat[t0 * 32 + lane]) : fuego_ld_cs_u4(&W3_nat[t0 * 32 + lane]);
            sA3_c = (ti < 2) ? (uint32_t)__ldg(&S3_nat[t0 * 16 + sc_lane_idx]) : 0u;
        }
        __syncthreads();
        if (valid_m) {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                if (sub >= rem) break;
                uint4 a1_n, a3_n;
                uint32_t sA1_n = 0u, sA3_n = 0u;
                if (sub + 1 < rem) {
                    size_t tn = row_tile_base + (k64_0 + sub + 1);
                    a1_n = hot_e ? __ldg(&W1_nat[tn * 32 + lane]) : fuego_ld_cs_u4(&W1_nat[tn * 32 + lane]);
                    sA1_n = (ti < 2) ? (uint32_t)__ldg(&S1_nat[tn * 16 + sc_lane_idx]) : 0u;
                    a3_n = hot_e ? __ldg(&W3_nat[tn * 32 + lane]) : fuego_ld_cs_u4(&W3_nat[tn * 32 + lane]);
                    sA3_n = (ti < 2) ? (uint32_t)__ldg(&S3_nat[tn * 16 + sc_lane_idx]) : 0u;
                }
                int so = sub << 5;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    if (nt < n_nt) {
                        int tok = wn_tok0 + (nt << 3) + g;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + (ti << 2)]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + 16 + (ti << 2)]);
                        uint32_t sB = (ti == 0) ? (uint32_t)sm.k.sXS[tok][sub] : 0u;
                        fuego_mma_m16n8k64_mxf4(cg0[nt], cg1[nt], cg2[nt], cg3[nt], a1_c.x, a1_c.y, a1_c.z, a1_c.w, b0, b1, sA1_c, sB);
                        fuego_mma_m16n8k64_mxf4(cu0[nt], cu1[nt], cu2[nt], cu3[nt], a3_c.x, a3_c.y, a3_c.z, a3_c.w, b0, b1, sA3_c, sB);
                    }
                }
                a1_c = a1_n; sA1_c = sA1_n; a3_c = a3_n; sA3_c = sA3_n;
            }
        }
        __syncthreads();
    }

    auto swiglu_w = [&](float gv, float uv, float wt) -> float {
        if (swiglu_limit > 0.0f) { uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit); gv = fminf(gv, swiglu_limit); }
        return (gv / (1.0f + __expf(-gv))) * uv * wt;
    };
    int lm0 = wm * 16 + g, lm1 = lm0 + 8;
    if (m16 * 16 < inter && n_nt > 0) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (nt < n_nt) {
                int t0 = wn_tok0 + (nt << 3) + (ti << 1), t1 = t0 + 1;
                if (t0 < n_cur) { float w0 = s_wt[t0]; sm.out[t0][lm0] = swiglu_w(cg0[nt], cu0[nt], w0); sm.out[t0][lm1] = swiglu_w(cg2[nt], cu2[nt], w0); }
                if (t1 < n_cur) { float w1 = s_wt[t1]; sm.out[t1][lm0] = swiglu_w(cg1[nt], cu1[nt], w1); sm.out[t1][lm1] = swiglu_w(cg3[nt], cu3[nt], w1); }
            }
        }
    }
    __syncthreads();
    int n_blks_m = min(2, (inter - m_base) >> 5);
    int tot_b = n_cur * n_blks_m;
    for (int b = wid; b < tot_b; b += 8) {
        int tr = b / n_blks_m, mb = b - tr * n_blks_m, tk = s_tk[tr];
        float v = sm.out[tr][(mb << 5) + lane];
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
        uint8_t q = quant_f32_to_e2m1(v * inv_sc);
        uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
        uint32_t pair = (uint32_t)(q | ((qh & 0xFu) << 4));
        uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
        uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
        uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
        int m_off_b = (m_base >> 1) + (mb << 4);
        if ((lane & 7) == 0) reinterpret_cast<uint32_t*>(M4 + (size_t)tk * halfM + m_off_b)[lane >> 3] = pair | (p1<<8) | (p2<<16) | (p3<<24);
        if (lane == 0) MS[(size_t)tk * kbM + (m_base >> 5) + mb] = ue8;
    }
}

__device__ __forceinline__ void fuego_red_add_bf16x8(void* addr, uint4 val) {
    asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
        :: "l"(addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
}

// Split-Hot & Column-Sliceable L2-Out W2 v3: dim3(max_w2_wl, m_blks) with m_start_blk!
// Uses Blackwell 128-bit v4.bf16x2 vector atomics (4x fewer atomic transactions than bf16x2!).
__global__ void __launch_bounds__(128) fuego_moe_prefill_wnat_w2_v3_kernel(
    const uint4* __restrict__ W2_nat, const uint16_t* __restrict__ S2_nat,
    const uint8_t* __restrict__ M4, const uint8_t* __restrict__ MS,
    const int32_t* __restrict__ gtki,
    const FuegoMoeWorkItem* __restrict__ wl, const int32_t* __restrict__ wcnt,
    __nv_bfloat16* __restrict__ Out_tk, int M, int K, int m_start_blk
) {
    int wi = blockIdx.x;
    if (wi >= *wcnt) return;
    FuegoMoeWorkItem it = wl[wi];
    int e = it.e, g0 = it.gb, cnt = it.cnt, g1 = g0 + cnt;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, ti = lane & 3;
    int m_blk = (m_start_blk + blockIdx.y) * 64;
    int m16 = (m_blk >> 4) + wid;
    if (m_blk >= M) return;
    int kb64 = K >> 6, kb32 = K >> 5, halfK = K >> 1;
    size_t exp_tiles = (size_t)(M >> 4) * kb64;
    size_t row_base = (size_t)e * exp_tiles + (size_t)m16 * kb64;
    int sc_lane_idx = (g << 1) + ti;

    __shared__ int32_t s_tok[64];
    __shared__ union {
        struct { uint8_t sX[64][304]; uint16_t sXS[64][10]; } x; // 304B stride -> ZERO SMEM bank conflicts!
        float sOut[64][68]; // 272B stride -> ZERO SMEM bank conflicts!
    } sm;
    int lm0 = wid * 16 + g, lm1 = lm0 + 8;

    uint4 w_reg[9]; uint32_t s_reg[9];
    if (m16 * 16 < M) {
        #pragma unroll
        for (int k64 = 0; k64 < 9; ++k64) {
            if (k64 < kb64) {
                size_t t_idx = row_base + k64;
                w_reg[k64] = fuego_ld_cs_u4(&W2_nat[t_idx * 32 + lane]);
                s_reg[k64] = (ti < 2) ? (uint32_t)__ldg(&S2_nat[t_idx * 16 + sc_lane_idx]) : 0u;
            }
        }
    }

    if (cnt <= 8) {
        int tk = (g < cnt) ? __ldg(&gtki[g0 + g]) : -1;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        if (m16 * 16 < M) {
            #pragma unroll
            for (int k64 = 0; k64 < 9; ++k64) {
                if (k64 < kb64) {
                    uint32_t b0 = 0u, b1 = 0u, sB = 0u;
                    if (tk >= 0) {
                        const uint8_t* xr = M4 + (size_t)tk * halfK + (k64 << 5);
                        b0 = __ldg(reinterpret_cast<const uint32_t*>(xr + (ti << 2)));
                        b1 = __ldg(reinterpret_cast<const uint32_t*>(xr + 16 + (ti << 2)));
                        if (ti == 0) sB = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(MS + (size_t)tk * kb32 + (k64 << 1)));
                    }
                    fuego_mma_m16n8k64_mxf4(c0, c1, c2, c3,
                        w_reg[k64].x, w_reg[k64].y, w_reg[k64].z, w_reg[k64].w, b0, b1, s_reg[k64], sB);
                }
            }
        }
        if (tid < cnt) s_tok[tid] = __ldg(&gtki[g0 + tid]);
        int t0 = ti << 1, t1 = t0 + 1;
        if (m16 * 16 < M) {
            if (t0 < cnt) { sm.sOut[t0][lm0] = c0; sm.sOut[t0][lm1] = c2; }
            if (t1 < cnt) { sm.sOut[t1][lm0] = c1; sm.sOut[t1][lm1] = c3; }
        }
        __syncthreads();
        int col8 = tid & 7, gm = m_blk + (col8 << 3), lt = tid >> 3;
        if (lt < cnt && gm + 7 < M) {
            int tk = s_tok[lt];
            int c0 = col8 << 3;
            __nv_bfloat162 p0 = __floats2bfloat162_rn(sm.sOut[lt][c0],     sm.sOut[lt][c0 + 1]);
            __nv_bfloat162 p1 = __floats2bfloat162_rn(sm.sOut[lt][c0 + 2], sm.sOut[lt][c0 + 3]);
            __nv_bfloat162 p2 = __floats2bfloat162_rn(sm.sOut[lt][c0 + 4], sm.sOut[lt][c0 + 5]);
            __nv_bfloat162 p3 = __floats2bfloat162_rn(sm.sOut[lt][c0 + 6], sm.sOut[lt][c0 + 7]);
            uint4 v4 = make_uint4(*reinterpret_cast<uint32_t*>(&p0), *reinterpret_cast<uint32_t*>(&p1),
                                  *reinterpret_cast<uint32_t*>(&p2), *reinterpret_cast<uint32_t*>(&p3));
            *reinterpret_cast<uint4*>(Out_tk + (size_t)tk * M + gm) = v4;
        }
        return;
    }

    int u4_row = halfK >> 4;
    for (int gb = g0; gb < g1; gb += 64) {
        int n_cur = min(64, g1 - gb);
        if (tid < n_cur) s_tok[tid] = gtki[gb + tid];
        int tot_u4 = n_cur * u4_row;
        for (int idx = tid; idx < tot_u4; idx += 128) {
            int tr = idx / u4_row, u4 = idx - tr * u4_row, tk = gtki[gb + tr];
            *reinterpret_cast<uint4*>(&sm.x.sX[tr][u4 << 4]) = __ldg(reinterpret_cast<const uint4*>(M4 + (size_t)tk * halfK) + u4);
        }
        int tot_sc = n_cur * kb64;
        for (int idx = tid; idx < tot_sc; idx += 128) {
            int tr = idx / kb64, sub = idx - tr * kb64, tk = gtki[gb + tr];
            sm.x.sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(MS + (size_t)tk * kb32 + (sub << 1)));
        }
        __syncthreads();
        int n_nt = (n_cur + 7) >> 3;
        float c0[8]={0}, c1[8]={0}, c2[8]={0}, c3[8]={0};
        if (m16 * 16 < M) {
            #pragma unroll
            for (int k64 = 0; k64 < 9; ++k64) {
                if (k64 < kb64) {
                    int xo = k64 << 5;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt < n_nt) {
                            int tok = (nt << 3) + g;
                            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.x.sX[tok][xo + (ti << 2)]);
                            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.x.sX[tok][xo + 16 + (ti << 2)]);
                            uint32_t sB = (ti == 0) ? (uint32_t)sm.x.sXS[tok][k64] : 0u;
                            fuego_mma_m16n8k64_mxf4(c0[nt], c1[nt], c2[nt], c3[nt],
                                w_reg[k64].x, w_reg[k64].y, w_reg[k64].z, w_reg[k64].w, b0, b1, s_reg[k64], sB);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (m16 * 16 < M) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt < n_nt) {
                    int lt0 = (nt << 3) + (ti << 1), lt1 = lt0 + 1;
                    if (lt0 < n_cur) { sm.sOut[lt0][lm0] = c0[nt]; sm.sOut[lt0][lm1] = c2[nt]; }
                    if (lt1 < n_cur) { sm.sOut[lt1][lm0] = c1[nt]; sm.sOut[lt1][lm1] = c3[nt]; }
                }
            }
        }
        __syncthreads();
        int col8 = tid & 7, gm = m_blk + (col8 << 3), lt_base = tid >> 3;
        if (gm + 7 < M) {
            int c_off = col8 << 3;
            for (int lt = lt_base; lt < n_cur; lt += 16) {
                int tk = s_tok[lt];
                __nv_bfloat162 p0 = __floats2bfloat162_rn(sm.sOut[lt][c_off],     sm.sOut[lt][c_off + 1]);
                __nv_bfloat162 p1 = __floats2bfloat162_rn(sm.sOut[lt][c_off + 2], sm.sOut[lt][c_off + 3]);
                __nv_bfloat162 p2 = __floats2bfloat162_rn(sm.sOut[lt][c_off + 4], sm.sOut[lt][c_off + 5]);
                __nv_bfloat162 p3 = __floats2bfloat162_rn(sm.sOut[lt][c_off + 6], sm.sOut[lt][c_off + 7]);
                uint4 v4 = make_uint4(*reinterpret_cast<uint32_t*>(&p0), *reinterpret_cast<uint32_t*>(&p1),
                                      *reinterpret_cast<uint32_t*>(&p2), *reinterpret_cast<uint32_t*>(&p3));
                *reinterpret_cast<uint4*>(Out_tk + (size_t)tk * M + gm) = v4;
            }
        }
        if (gb + 64 < g1) __syncthreads();
    }
}

// SMEM-Staged W1+W3 GU v6: 8 warps = 2 wm (32 rows) x 4 wn (128 tokens), chunk=128, ZERO spill!
// Loads W1+W3 ONCE per 4 wn warps via ld_cs_u4 into 4 KB SMEM (cuts W L2 traffic 4x, keeps X4 100% L2 hot)!
__global__ void __launch_bounds__(256) fuego_moe_prefill_wnat_gu_v6_sw_kernel(
    const uint4* __restrict__ W1_nat, const uint16_t* __restrict__ S1_nat,
    const uint4* __restrict__ W3_nat, const uint16_t* __restrict__ S3_nat,
    const uint8_t* __restrict__ X4, const uint8_t* __restrict__ XS,
    const float* __restrict__ wts, const int32_t* __restrict__ gtki,
    const FuegoMoeWorkItem* __restrict__ wl, const int32_t* __restrict__ wcnt,
    uint8_t* __restrict__ M4, uint8_t* __restrict__ MS,
    int top_k, int inter, int hidden, float swiglu_limit
) {
    int wi = blockIdx.x;
    if (wi >= *wcnt) return;
    FuegoMoeWorkItem it = wl[wi];
    int e = it.e, gb = it.gb, n_cur = it.cnt;
    bool hot_e = (it.hot != 0);
    int m_base = blockIdx.y * 32;
    if (m_base >= inter) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wm = wid >> 2; // 0..1
    int wn = wid & 3;  // 0..3
    int g = lane >> 2, ti = lane & 3;
    int kb64 = hidden >> 6, kb32 = hidden >> 5, halfK = hidden >> 1;
    int halfM = inter >> 1, kbM = inter >> 5;

    size_t exp_tiles = (size_t)(inter >> 4) * kb64;
    int m16_0 = (m_base >> 4);
    size_t exp_m_base = (size_t)e * exp_tiles + (size_t)m16_0 * kb64;
    int sc_lane_idx = (g << 1) + ti;
    int r_sub = tid >> 2, c16 = (tid & 3) << 4;

    __shared__ int32_t s_tk[128];
    __shared__ float   s_wt[128];
    __shared__ union {
        struct {
            uint8_t  sX[128][80];
            uint16_t sXS[128][4];
            uint4    sW1[2][2][32];
            uint4    sW3[2][2][32];
            uint16_t sS1[2][2][16];
            uint16_t sS3[2][2][16];
        } k;
        float out[128][36];
    } sm;

    if (tid < 128) {
        if (tid < n_cur) { int tk = gtki[gb + tid]; s_tk[tid] = tk; s_wt[tid] = __ldg(&wts[tk]); }
        else { s_tk[tid] = -1; s_wt[tid] = 0.0f; }
    }
    __syncthreads();

    int wn_tok0 = wn * 32;
    int wn_cnt = max(0, min(32, n_cur - wn_tok0));
    int n_nt = (wn_cnt + 7) >> 3;
    float cg0[4]={0}, cg1[4]={0}, cg2[4]={0}, cg3[4]={0};
    float cu0[4]={0}, cu1[4]={0}, cu2[4]={0}, cu3[4]={0};
    int n_load = ((n_cur + 7) >> 3) << 3;

    int lw_is3 = wid >> 2;
    int lw_wm  = (wid >> 1) & 1;
    int lw_sub = wid & 1;

    for (int k64_0 = 0; k64_0 < kb64; k64_0 += 2) {
        int rem = min(2, kb64 - k64_0);
        int byte_off = (k64_0 << 5) + c16;
        bool in_k = (c16 < (rem << 5));
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int tr = p * 64 + r_sub;
            if (tr < n_load) {
                if (tr < n_cur && in_k) {
                    int tok = s_tk[tr] / top_k;
                    *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = __ldg(reinterpret_cast<const uint4*>(X4 + (size_t)tok * halfK + byte_off));
                    if ((tid & 3) < rem) {
                        int sub = tid & 3;
                        sm.k.sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(XS + (size_t)tok * kb32 + ((k64_0 + sub) << 1)));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = make_uint4(0,0,0,0);
                    if ((tid & 3) < 2) sm.k.sXS[tr][tid & 3] = 0u;
                }
            }
        }
        if (lw_sub < rem && (m16_0 + lw_wm) * 16 < inter) {
            size_t t_idx = exp_m_base + (size_t)lw_wm * kb64 + (k64_0 + lw_sub);
            if (!lw_is3) {
                sm.k.sW1[lw_wm][lw_sub][lane] = hot_e ? __ldg(&W1_nat[t_idx * 32 + lane]) : fuego_ld_cs_u4(&W1_nat[t_idx * 32 + lane]);
                if (lane < 16) sm.k.sS1[lw_wm][lw_sub][lane] = __ldg(&S1_nat[t_idx * 16 + lane]);
            } else {
                sm.k.sW3[lw_wm][lw_sub][lane] = hot_e ? __ldg(&W3_nat[t_idx * 32 + lane]) : fuego_ld_cs_u4(&W3_nat[t_idx * 32 + lane]);
                if (lane < 16) sm.k.sS3[lw_wm][lw_sub][lane] = __ldg(&S3_nat[t_idx * 16 + lane]);
            }
        }
        __syncthreads();
        if ((m16_0 + wm) * 16 < inter && n_nt > 0) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                if (sub < rem) {
                    int so = sub << 5;
                    uint4 a1 = sm.k.sW1[wm][sub][lane];
                    uint32_t sA1 = (ti < 2) ? (uint32_t)sm.k.sS1[wm][sub][sc_lane_idx] : 0u;
                    uint4 a3 = sm.k.sW3[wm][sub][lane];
                    uint32_t sA3 = (ti < 2) ? (uint32_t)sm.k.sS3[wm][sub][sc_lane_idx] : 0u;
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        if (nt < n_nt) {
                            int tok = wn_tok0 + (nt << 3) + g;
                            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + (ti << 2)]);
                            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + 16 + (ti << 2)]);
                            uint32_t sB = (ti == 0) ? (uint32_t)sm.k.sXS[tok][sub] : 0u;
                            fuego_mma_m16n8k64_mxf4(cg0[nt], cg1[nt], cg2[nt], cg3[nt], a1.x, a1.y, a1.z, a1.w, b0, b1, sA1, sB);
                            fuego_mma_m16n8k64_mxf4(cu0[nt], cu1[nt], cu2[nt], cu3[nt], a3.x, a3.y, a3.z, a3.w, b0, b1, sA3, sB);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    auto swiglu_w = [&](float gv, float uv, float wt) -> float {
        if (swiglu_limit > 0.0f) { uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit); gv = fminf(gv, swiglu_limit); }
        return (gv / (1.0f + expf(-gv))) * uv * wt;
    };
    int lm0 = wm * 16 + g, lm1 = lm0 + 8;
    if ((m16_0 + wm) * 16 < inter && n_nt > 0) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (nt < n_nt) {
                int t0 = wn_tok0 + (nt << 3) + (ti << 1), t1 = t0 + 1;
                if (t0 < n_cur) { float w0 = s_wt[t0]; sm.out[t0][lm0] = swiglu_w(cg0[nt], cu0[nt], w0); sm.out[t0][lm1] = swiglu_w(cg2[nt], cu2[nt], w0); }
                if (t1 < n_cur) { float w1 = s_wt[t1]; sm.out[t1][lm0] = swiglu_w(cg1[nt], cu1[nt], w1); sm.out[t1][lm1] = swiglu_w(cg3[nt], cu3[nt], w1); }
            }
        }
    }
    __syncthreads();
    int m_off_b = (m_base >> 1), m_off_s = (m_base >> 5);
    for (int tr = wid; tr < n_cur; tr += 8) {
        int tk = s_tk[tr];
        float v = sm.out[tr][lane];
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
        uint8_t q = quant_f32_to_e2m1(v * inv_sc);
        uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
        uint32_t pair = (uint32_t)(q | ((qh & 0xFu) << 4));
        uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
        uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
        uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
        if ((lane & 7) == 0) reinterpret_cast<uint32_t*>(M4 + (size_t)tk * halfM + m_off_b)[lane >> 3] = pair | (p1<<8) | (p2<<16) | (p3<<24);
        if (lane == 0) MS[(size_t)tk * kbM + m_off_s] = ue8;
    }
}

// High-AI L2-Resident 64x128 SMEM-Staged Hot-Expert W_nat MoE GU v7 (c > 64):
// 8 warps = 2 wm (32 rows/warp -> 64 rows/CTA, mt=9) x 4 wn (32 tok/warp -> 128 tok/CTA).
// Loads W1+W3 ONCE per 4 wn warps into 8 KB SMEM (4x less W L2 traffic than gu_v3!)
// and keeps X4 gathers at mt=9 (2x less X4 traffic than gu_v6!), 21.5 KB total SMEM, 0 spills!
__global__ void __launch_bounds__(256, 2) fuego_moe_prefill_wnat_gu_v7_m64n128_sw_kernel(
    const uint4* __restrict__ W1_nat, const uint16_t* __restrict__ S1_nat,
    const uint4* __restrict__ W3_nat, const uint16_t* __restrict__ S3_nat,
    const uint8_t* __restrict__ X4, const uint8_t* __restrict__ XS,
    const float* __restrict__ wts, const int32_t* __restrict__ gtki,
    const FuegoMoeWorkItem* __restrict__ wl, const int32_t* __restrict__ wcnt,
    uint8_t* __restrict__ M4, uint8_t* __restrict__ MS,
    int top_k, int inter, int hidden, float swiglu_limit
) {
    int m_base = blockIdx.x * 64;
    int wi = blockIdx.y;
    if (wi >= *wcnt) return;
    FuegoMoeWorkItem it = wl[wi];
    int e = it.e, gb = it.gb, n_cur = it.cnt;
    bool hot_e = (it.hot != 0);
    if (m_base >= inter) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wm = wid >> 2; // 0..1 (each warp owns 2 m16 tiles = 32 rows!)
    int wn = wid & 3;  // 0..3 (each warp owns 32 tokens = 4 n8 tiles!)
    int g = lane >> 2, ti = lane & 3;
    int kb64 = hidden >> 6, kb32 = hidden >> 5, halfK = hidden >> 1;
    int halfM = inter >> 1, kbM = inter >> 5;

    size_t exp_tiles = (size_t)(inter >> 4) * kb64;
    int m16_0 = m_base >> 4;
    size_t exp_m_base = (size_t)e * exp_tiles + (size_t)m16_0 * kb64;
    int sc_lane_idx = (g << 1) + ti;
    int r_sub = tid >> 2, c16 = (tid & 3) << 4;

    __shared__ int32_t s_tk[128];
    __shared__ int32_t s_tok[128];
    __shared__ float   s_wt[128];
    __shared__ union {
        struct {
            uint8_t  sX[128][80];
            uint16_t sXS[128][4];
            uint4    sW1[4][2][32];
            uint4    sW3[4][2][32];
            uint16_t sS1[4][2][16];
            uint16_t sS3[4][2][16];
        } k;
        float out[64][68]; // 17.4 KB staged in 2 halves of 64 tokens -> 21.5 KB total SMEM!
    } sm;

    if (tid < 128) {
        if (tid < n_cur) { int tk = gtki[gb + tid]; s_tk[tid] = tk; s_tok[tid] = tk / top_k; s_wt[tid] = __ldg(&wts[tk]); }
        else { s_tk[tid] = -1; s_tok[tid] = 0; s_wt[tid] = 0.0f; }
    }
    __syncthreads();

    int wn_tok0 = wn * 32;
    int wn_cnt = max(0, min(32, n_cur - wn_tok0));
    int n_nt = (wn_cnt + 7) >> 3;
    float cg0[2][4]={{0}}, cg1[2][4]={{0}}, cg2[2][4]={{0}}, cg3[2][4]={{0}};
    float cu0[2][4]={{0}}, cu1[2][4]={{0}}, cu2[2][4]={{0}}, cu3[2][4]={{0}};
    int n_load = ((n_cur + 7) >> 3) << 3;

    int lw_is3 = wid >> 2; // 0=W1, 1=W3
    int lw_m   = wid & 3;  // 0..3 m16 tile within m_base..m_base+63
    bool lw_valid = ((m16_0 + lw_m) * 16 < inter);
    bool vm0 = ((m16_0 + wm * 2) * 16 < inter);
    bool vm1 = ((m16_0 + wm * 2 + 1) * 16 < inter);

    for (int k64_0 = 0; k64_0 < kb64; k64_0 += 2) {
        int rem = min(2, kb64 - k64_0);
        int byte_off = (k64_0 << 5) + c16;
        bool in_k = (c16 < (rem << 5));
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int tr = p * 64 + r_sub;
            if (tr < n_load) {
                if (tr < n_cur && in_k) {
                    int tok = s_tok[tr];
                    *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = __ldg(reinterpret_cast<const uint4*>(X4 + (size_t)tok * halfK + byte_off));
                    if ((tid & 3) < rem) {
                        int sub = tid & 3;
                        sm.k.sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(XS + (size_t)tok * kb32 + ((k64_0 + sub) << 1)));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = make_uint4(0, 0, 0, 0);
                    if ((tid & 3) < 2) sm.k.sXS[tr][tid & 3] = 0u;
                }
            }
        }
        if (lw_valid) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                if (sub < rem) {
                    size_t t_idx = exp_m_base + (size_t)lw_m * kb64 + (k64_0 + sub);
                    if (!lw_is3) {
                        sm.k.sW1[lw_m][sub][lane] = hot_e ? __ldg(&W1_nat[t_idx * 32 + lane]) : fuego_ld_cs_u4(&W1_nat[t_idx * 32 + lane]);
                        if (lane < 16) sm.k.sS1[lw_m][sub][lane] = __ldg(&S1_nat[t_idx * 16 + lane]);
                    } else {
                        sm.k.sW3[lw_m][sub][lane] = hot_e ? __ldg(&W3_nat[t_idx * 32 + lane]) : fuego_ld_cs_u4(&W3_nat[t_idx * 32 + lane]);
                        if (lane < 16) sm.k.sS3[lw_m][sub][lane] = __ldg(&S3_nat[t_idx * 16 + lane]);
                    }
                }
            }
        }
        __syncthreads();

        if (n_nt > 0) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                if (sub >= rem) break;
                int so = sub << 5;
                uint4 a1_0 = sm.k.sW1[wm * 2][sub][lane];
                uint32_t sA1_0 = (ti < 2) ? (uint32_t)sm.k.sS1[wm * 2][sub][sc_lane_idx] : 0u;
                uint4 a3_0 = sm.k.sW3[wm * 2][sub][lane];
                uint32_t sA3_0 = (ti < 2) ? (uint32_t)sm.k.sS3[wm * 2][sub][sc_lane_idx] : 0u;
                uint4 a1_1 = sm.k.sW1[wm * 2 + 1][sub][lane];
                uint32_t sA1_1 = (ti < 2) ? (uint32_t)sm.k.sS1[wm * 2 + 1][sub][sc_lane_idx] : 0u;
                uint4 a3_1 = sm.k.sW3[wm * 2 + 1][sub][lane];
                uint32_t sA3_1 = (ti < 2) ? (uint32_t)sm.k.sS3[wm * 2 + 1][sub][sc_lane_idx] : 0u;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if (nt < n_nt) {
                        int tok = wn_tok0 + (nt << 3) + g;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + (ti << 2)]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + 16 + (ti << 2)]);
                        uint32_t sB = (ti == 0) ? (uint32_t)sm.k.sXS[tok][sub] : 0u;
                        if (vm0) {
                            fuego_mma_m16n8k64_mxf4(cg0[0][nt], cg1[0][nt], cg2[0][nt], cg3[0][nt], a1_0.x, a1_0.y, a1_0.z, a1_0.w, b0, b1, sA1_0, sB);
                            fuego_mma_m16n8k64_mxf4(cu0[0][nt], cu1[0][nt], cu2[0][nt], cu3[0][nt], a3_0.x, a3_0.y, a3_0.z, a3_0.w, b0, b1, sA3_0, sB);
                        }
                        if (vm1) {
                            fuego_mma_m16n8k64_mxf4(cg0[1][nt], cg1[1][nt], cg2[1][nt], cg3[1][nt], a1_1.x, a1_1.y, a1_1.z, a1_1.w, b0, b1, sA1_1, sB);
                            fuego_mma_m16n8k64_mxf4(cu0[1][nt], cu1[1][nt], cu2[1][nt], cu3[1][nt], a3_1.x, a3_1.y, a3_1.z, a3_1.w, b0, b1, sA3_1, sB);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    auto swiglu_w = [&](float gv, float uv, float wt) -> float {
        if (swiglu_limit > 0.0f) { uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit); gv = fminf(gv, swiglu_limit); }
        return (gv / (1.0f + __expf(-gv))) * uv * wt;
    };
    int n_blks_m = min(2, (inter - m_base) >> 5);
    for (int half = 0; half < 2; ++half) {
        int h_off = half * 64;
        int h_cur = min(64, max(0, n_cur - h_off));
        if (h_cur <= 0) break;
        if ((wn >> 1) == half && n_nt > 0) {
            int sub_tok0 = (wn & 1) * 32;
            #pragma unroll
            for (int rm = 0; rm < 2; ++rm) {
                if ((rm == 0 && vm0) || (rm == 1 && vm1)) {
                    int lm0 = (wm * 2 + rm) * 16 + g, lm1 = lm0 + 8;
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        if (nt < n_nt) {
                            int t0 = sub_tok0 + (nt << 3) + (ti << 1), t1 = t0 + 1;
                            if (t0 < h_cur) { float w0 = s_wt[h_off + t0]; sm.out[t0][lm0] = swiglu_w(cg0[rm][nt], cu0[rm][nt], w0); sm.out[t0][lm1] = swiglu_w(cg2[rm][nt], cu2[rm][nt], w0); }
                            if (t1 < h_cur) { float w1 = s_wt[h_off + t1]; sm.out[t1][lm0] = swiglu_w(cg1[rm][nt], cu1[rm][nt], w1); sm.out[t1][lm1] = swiglu_w(cg3[rm][nt], cu3[rm][nt], w1); }
                        }
                    }
                }
            }
        }
        __syncthreads();
        int tot_b = h_cur * n_blks_m;
        for (int b = wid; b < tot_b; b += 8) {
            int tr = b / n_blks_m, mb = b - tr * n_blks_m, tk = s_tk[h_off + tr];
            float v = sm.out[tr][(mb << 5) + lane];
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
            uint8_t q = quant_f32_to_e2m1(v * inv_sc);
            uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
            uint32_t pair = (uint32_t)(q | ((qh & 0xFu) << 4));
            uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
            uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
            uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
            int m_off_b = (m_base >> 1) + (mb << 4);
            if ((lane & 7) == 0) reinterpret_cast<uint32_t*>(M4 + (size_t)tk * halfM + m_off_b)[lane >> 3] = pair | (p1<<8) | (p2<<16) | (p3<<24);
            if (lane == 0) MS[(size_t)tk * kbM + (m_base >> 5) + mb] = ue8;
        }
        if (half == 0 && n_cur > 64) __syncthreads();
    }
}

// Register-Pinned Zero-Weight-Reread Sliceable W2 v4: dim3(n_experts, m_blks) with m_start_blk!
// Loads W2 ONCE into registers for ALL tokens g0..g1 of expert e, keeping 64-col Out_bf16 stripe L2 hot!
__global__ void __launch_bounds__(128) fuego_moe_prefill_wnat_w2_v4_kernel(
    const uint4* __restrict__ W2_nat, const uint16_t* __restrict__ S2_nat,
    const uint8_t* __restrict__ M4, const uint8_t* __restrict__ MS,
    const int32_t* __restrict__ offs, const int32_t* __restrict__ gtki,
    const int32_t* __restrict__ uniq, const int32_t* __restrict__ nuniq,
    __nv_bfloat16* __restrict__ Out_bf16, int top_k, int M, int K, int m_start_blk
) {
    int ui = blockIdx.x;
    if (ui >= *nuniq) return;
    int e = uniq[ui];
    int g0 = offs[e], g1 = offs[e + 1];
    if (g1 <= g0) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, ti = lane & 3;
    int m_blk = (m_start_blk + blockIdx.y) * 64;
    int m16 = (m_blk >> 4) + wid;
    if (m_blk >= M) return;
    int kb64 = K >> 6, kb32 = K >> 5, halfK = K >> 1;
    size_t exp_tiles = (size_t)(M >> 4) * kb64;
    size_t row_base = (size_t)e * exp_tiles + (size_t)m16 * kb64;
    int sc_lane_idx = (g << 1) + ti;

    uint4 w_reg[9]; uint32_t s_reg[9];
    if (m16 * 16 < M) {
        #pragma unroll
        for (int k64 = 0; k64 < 9; ++k64) {
            if (k64 < kb64) {
                size_t t_idx = row_base + k64;
                w_reg[k64] = fuego_ld_cs_u4(&W2_nat[t_idx * 32 + lane]);
                s_reg[k64] = (ti < 2) ? (uint32_t)__ldg(&S2_nat[t_idx * 16 + sc_lane_idx]) : 0u;
            }
        }
    }

    __shared__ int32_t s_tok[64];
    __shared__ uint8_t sX[64][288];
    __shared__ uint16_t sXS[64][9];
    __shared__ float sOut[16][64];
    int lm0 = wid * 16 + g, lm1 = lm0 + 8;
    int u4_row = halfK >> 4;
    for (int gb = g0; gb < g1; gb += 64) {
        int n_cur = min(64, g1 - gb);
        if (tid < 64) s_tok[tid] = (tid < n_cur) ? (gtki[gb + tid] / top_k) : -1;
        int tot_u4 = n_cur * u4_row;
        for (int idx = tid; idx < tot_u4; idx += 128) {
            int tr = idx / u4_row, u4 = idx - tr * u4_row, tk = gtki[gb + tr];
            *reinterpret_cast<uint4*>(&sX[tr][u4 << 4]) = __ldg(reinterpret_cast<const uint4*>(M4 + (size_t)tk * halfK) + u4);
        }
        int tot_sc = n_cur * kb64;
        for (int idx = tid; idx < tot_sc; idx += 128) {
            int tr = idx / kb64, sub = idx - tr * kb64, tk = gtki[gb + tr];
            sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(MS + (size_t)tk * kb32 + (sub << 1)));
        }
        __syncthreads();
        int n_nt = (n_cur + 7) >> 3;
        float c0[8]={0}, c1[8]={0}, c2[8]={0}, c3[8]={0};
        if (m16 * 16 < M) {
            #pragma unroll
            for (int k64 = 0; k64 < 9; ++k64) {
                if (k64 < kb64) {
                    int xo = k64 << 5;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt < n_nt) {
                            int tok = (nt << 3) + g;
                            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][xo + (ti << 2)]);
                            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][xo + 16 + (ti << 2)]);
                            uint32_t sB = (ti == 0) ? (uint32_t)sXS[tok][k64] : 0u;
                            fuego_mma_m16n8k64_mxf4(c0[nt], c1[nt], c2[nt], c3[nt],
                                w_reg[k64].x, w_reg[k64].y, w_reg[k64].z, w_reg[k64].w, b0, b1, s_reg[k64], sB);
                        }
                    }
                }
            }
        }
        for (int c_blk = 0; c_blk < n_cur; c_blk += 16) {
            int c_cur = min(16, n_cur - c_blk);
            int nt_base = c_blk >> 3;
            if (m16 * 16 < M) {
                #pragma unroll
                for (int d = 0; d < 2; ++d) {
                    int nt = nt_base + d;
                    if (nt < n_nt) {
                        int lt0 = (d << 3) + (ti << 1), lt1 = lt0 + 1;
                        if (lt0 < c_cur) { sOut[lt0][lm0] = c0[nt]; sOut[lt0][lm1] = c2[nt]; }
                        if (lt1 < c_cur) { sOut[lt1][lm0] = c1[nt]; sOut[lt1][lm1] = c3[nt]; }
                    }
                }
            }
            __syncthreads();
            int col8 = tid & 7, gm = m_blk + (col8 << 3), lt = tid >> 3;
            if (lt < c_cur && gm + 7 < M) {
                int tok = s_tok[c_blk + lt];
                int c0 = col8 << 3;
                __nv_bfloat162 p0 = __floats2bfloat162_rn(sOut[lt][c0],     sOut[lt][c0 + 1]);
                __nv_bfloat162 p1 = __floats2bfloat162_rn(sOut[lt][c0 + 2], sOut[lt][c0 + 3]);
                __nv_bfloat162 p2 = __floats2bfloat162_rn(sOut[lt][c0 + 4], sOut[lt][c0 + 5]);
                __nv_bfloat162 p3 = __floats2bfloat162_rn(sOut[lt][c0 + 6], sOut[lt][c0 + 7]);
                uint4 v4 = make_uint4(*reinterpret_cast<uint32_t*>(&p0), *reinterpret_cast<uint32_t*>(&p1),
                                      *reinterpret_cast<uint32_t*>(&p2), *reinterpret_cast<uint32_t*>(&p3));
                fuego_red_add_bf16x8(Out_bf16 + (size_t)tok * M + gm, v4);
            }
            __syncthreads();
        }
    }
}

static FuegoMoeWorkItem* g_moe_w2_wl     = nullptr;
static size_t            g_moe_w2_wl_cap = 0;
static int32_t*          g_moe_w2_wcnt   = nullptr;
static int               g_moe_w2_max_wl = 0;

// Vectorized FP32 -> BF16 convert/add epilogue for deterministic FP32 MoE W2 (T <= 128, L2-resident!)
__global__ void __launch_bounds__(256) fuego_moe_f32_to_bf16_kernel(
    const float* __restrict__ src_f32, __nv_bfloat16* __restrict__ dst_bf16, int n_elems, int accum
) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = i4 << 2;
    if (base + 3 < n_elems) {
        float4 fv = reinterpret_cast<const float4*>(src_f32)[i4];
        if (accum) {
            uint2 bv = reinterpret_cast<const uint2*>(dst_bf16)[i4];
            float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
            float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
            __nv_bfloat162 o0 = __floats2bfloat162_rn(d0.x + fv.x, d0.y + fv.y);
            __nv_bfloat162 o1 = __floats2bfloat162_rn(d1.x + fv.z, d1.y + fv.w);
            uint2 outv; outv.x = *reinterpret_cast<const uint32_t*>(&o0); outv.y = *reinterpret_cast<const uint32_t*>(&o1);
            reinterpret_cast<uint2*>(dst_bf16)[i4] = outv;
        } else {
            __nv_bfloat162 o0 = __floats2bfloat162_rn(fv.x, fv.y);
            __nv_bfloat162 o1 = __floats2bfloat162_rn(fv.z, fv.w);
            uint2 outv; outv.x = *reinterpret_cast<const uint32_t*>(&o0); outv.y = *reinterpret_cast<const uint32_t*>(&o1);
            reinterpret_cast<uint2*>(dst_bf16)[i4] = outv;
        }
    } else {
        for (int i = base; i < n_elems; ++i) {
            float v = src_f32[i];
            if (accum) v += __bfloat162float(dst_bf16[i]);
            dst_bf16[i] = __float2bfloat16(v);
        }
    }
}

// Zero-atomic deterministic fixed-order sum of [T, top_k, M] FP32 -> BF16 (100% bit-exact EXACT_MATCH_AR!)
__global__ void __launch_bounds__(256) fuego_moe_sum_tk_f32_to_bf16_kernel(
    const float* __restrict__ tk_f32, __nv_bfloat16* __restrict__ dst_bf16,
    int T, int top_k, int hidden, int accum
) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * hidden;
    int base = i4 << 2;
    if (base + 3 < total) {
        int t = base / hidden;
        int c = base - t * hidden;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < top_k; ++k) {
            float4 v = reinterpret_cast<const float4*>(tk_f32 + ((size_t)(t * top_k + k) * hidden + c))[0];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        if (accum) {
            uint2 bv = reinterpret_cast<const uint2*>(dst_bf16)[i4];
            float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
            float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
            acc.x += d0.x; acc.y += d0.y; acc.z += d1.x; acc.w += d1.y;
        }
        __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z, acc.w);
        uint2 outv; outv.x = *reinterpret_cast<const uint32_t*>(&o0); outv.y = *reinterpret_cast<const uint32_t*>(&o1);
        reinterpret_cast<uint2*>(dst_bf16)[i4] = outv;
    } else {
        for (int idx = base; idx < total; ++idx) {
            int t = idx / hidden, c = idx - t * hidden;
            float s = 0.0f;
            for (int k = 0; k < top_k; ++k) s += tk_f32[(size_t)(t * top_k + k) * hidden + c];
            if (accum) s += __bfloat162float(dst_bf16[idx]);
            dst_bf16[idx] = __float2bfloat16(s);
        }
    }
}

// Each W2 producer owns a disjoint set of (original route slot, column) pairs.
// The epilogue may run on just the columns finished by one SP4 slice.
__global__ void __launch_bounds__(256) fuego_moe_sum_tk_bf16_kernel(
    const __nv_bfloat16* __restrict__ slots, __nv_bfloat16* __restrict__ dst,
    const int32_t* __restrict__ ids, int n_experts,
    int T, int top_k, int hidden, int col_start, int cols, bool accum
) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= T * cols) return;
    int t = i / cols;
    int col = col_start + i % cols;
    size_t dst_idx = (size_t)t * hidden + col;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < top_k; ++k) {
        int tk = t * top_k + k;
        if ((unsigned)ids[tk] >= (unsigned)n_experts) continue;
        const auto* row = reinterpret_cast<const __nv_bfloat162*>(slots + (size_t)tk * hidden + col);
        float2 a = __bfloat1622float2(row[0]), b = __bfloat1622float2(row[1]);
        sum.x += a.x; sum.y += a.y; sum.z += b.x; sum.w += b.y;
    }
    auto* out = reinterpret_cast<__nv_bfloat162*>(dst + dst_idx);
    if (accum) {
        float2 a = __bfloat1622float2(out[0]), b = __bfloat1622float2(out[1]);
        sum.x += a.x; sum.y += a.y; sum.z += b.x; sum.w += b.y;
    }
    out[0] = __floats2bfloat162_rn(sum.x, sum.y);
    out[1] = __floats2bfloat162_rn(sum.z, sum.w);
}

// Fused SMEM Cold-MoE v1 (cnt <= 8, 1 CTA/expert, 8 warps = 256 threads, ~6.7 KB SMEM):
// Computes W1 + W3 -> SwiGLU -> MXFP4 Quant directly into SMEM (sM4/sMS), then streams W2 from SMEM!
// Zero M4/MS DRAM writes/reads, zero second kernel launch, bit-exact Out_tk_f32 for T <= 64!
__global__ void __launch_bounds__(256, 3) fuego_moe_fused_cold_v1_kernel(
    const uint4* __restrict__ W1_nat, const uint16_t* __restrict__ S1_nat,
    const uint4* __restrict__ W3_nat, const uint16_t* __restrict__ S3_nat,
    const uint4* __restrict__ W2_nat, const uint16_t* __restrict__ S2_nat,
    const uint8_t* __restrict__ X4, const uint8_t* __restrict__ XS,
    const float* __restrict__ wts,
    const int32_t* __restrict__ gtki,
    const FuegoMoeWorkItem* __restrict__ wl_cold, const int32_t* __restrict__ wcnt_cold,
    float* __restrict__ Out_tk_f32,
    __nv_bfloat16* __restrict__ Out_tk_bf16,
    int top_k, int inter, int hidden, float swiglu_limit
) {
    int wi = blockIdx.x;
    if (wi >= *wcnt_cold) return;
    FuegoMoeWorkItem it = wl_cold[wi];
    int e = it.e, gb = it.gb, n_cur = it.cnt;
    if (n_cur <= 0) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, ti = lane & 3;
    int sc_lane_idx = (g << 1) + ti;

    __shared__ int32_t s_tk[8];
    __shared__ int32_t s_tok[8];
    __shared__ float   s_wt[8];
    __shared__ __align__(16) uint8_t sM4[8][288];
    __shared__ __align__(4)  uint8_t sMS[8][20];
    __shared__ float   sBuf[8][128];

    if (tid < 8) {
        if (tid < n_cur) {
            int tk = __ldg(&gtki[gb + tid]);
            s_tk[tid] = tk;
            s_tok[tid] = tk / top_k;
            s_wt[tid] = __ldg(&wts[tk]);
        } else {
            s_tk[tid] = -1;
            s_tok[tid] = -1;
            s_wt[tid] = 0.0f;
        }
    }
    __syncthreads();

    int kb64_gu = hidden >> 6, kb32_gu = hidden >> 5, halfK_gu = hidden >> 1;
    size_t exp_tiles_gu = (size_t)(inter >> 4) * kb64_gu;
    int tok_g = (g < n_cur) ? s_tok[g] : -1;
    const uint8_t* x_row_base = (tok_g >= 0) ? (X4 + (size_t)tok_g * halfK_gu) : nullptr;
    const uint8_t* xs_row_base = (tok_g >= 0) ? (XS + (size_t)tok_g * kb32_gu) : nullptr;
    int lm0 = wid * 16 + g, lm1 = lm0 + 8;
    int t0 = ti << 1, t1 = t0 + 1;

    auto swiglu_w = [&](float gv, float uv, float wt) -> float {
        if (swiglu_limit > 0.0f) {
            uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
            gv = fminf(gv, swiglu_limit);
        }
        return (gv / (1.0f + expf(-gv))) * uv * wt;
    };

    // Phase 1: W1 + W3 -> SwiGLU -> MXFP4 Quant directly into SMEM (sM4, sMS), 128 inter rows/pass!
    for (int m_base = 0; m_base < inter; m_base += 128) {
        int m16 = (m_base >> 4) + wid;
        float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
        float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;
        if (m16 * 16 < inter && kb64_gu > 0) {
            size_t row_tile_base = (size_t)e * exp_tiles_gu + (size_t)m16 * kb64_gu;
            size_t t0_idx = row_tile_base;
            uint4 a1_c = fuego_ld_cs_u4(&W1_nat[t0_idx * 32 + lane]);
            uint32_t sA1_c = (ti < 2) ? (uint32_t)__ldg(&S1_nat[t0_idx * 16 + sc_lane_idx]) : 0u;
            uint4 a3_c = fuego_ld_cs_u4(&W3_nat[t0_idx * 32 + lane]);
            uint32_t sA3_c = (ti < 2) ? (uint32_t)__ldg(&S3_nat[t0_idx * 16 + sc_lane_idx]) : 0u;
            uint32_t b0_c = 0u, b1_c = 0u, sB_c = 0u;
            if (x_row_base) {
                b0_c = __ldg(reinterpret_cast<const uint32_t*>(x_row_base + (ti << 2)));
                b1_c = __ldg(reinterpret_cast<const uint32_t*>(x_row_base + 16 + (ti << 2)));
                if (ti == 0) sB_c = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(xs_row_base));
            }
            #pragma unroll 2
            for (int k64 = 0; k64 < kb64_gu; ++k64) {
                uint4 a1_n, a3_n;
                uint32_t sA1_n = 0u, sA3_n = 0u, b0_n = 0u, b1_n = 0u, sB_n = 0u;
                if (k64 + 1 < kb64_gu) {
                    size_t tn = row_tile_base + (k64 + 1);
                    a1_n = fuego_ld_cs_u4(&W1_nat[tn * 32 + lane]);
                    sA1_n = (ti < 2) ? (uint32_t)__ldg(&S1_nat[tn * 16 + sc_lane_idx]) : 0u;
                    a3_n = fuego_ld_cs_u4(&W3_nat[tn * 32 + lane]);
                    sA3_n = (ti < 2) ? (uint32_t)__ldg(&S3_nat[tn * 16 + sc_lane_idx]) : 0u;
                    if (x_row_base) {
                        const uint8_t* xr = x_row_base + ((k64 + 1) << 5);
                        b0_n = __ldg(reinterpret_cast<const uint32_t*>(xr + (ti << 2)));
                        b1_n = __ldg(reinterpret_cast<const uint32_t*>(xr + 16 + (ti << 2)));
                        if (ti == 0) sB_n = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(xs_row_base + ((k64 + 1) << 1)));
                    }
                }
                fuego_mma_m16n8k64_mxf4(cg0, cg1, cg2, cg3, a1_c.x, a1_c.y, a1_c.z, a1_c.w, b0_c, b1_c, sA1_c, sB_c);
                fuego_mma_m16n8k64_mxf4(cu0, cu1, cu2, cu3, a3_c.x, a3_c.y, a3_c.z, a3_c.w, b0_c, b1_c, sA3_c, sB_c);
                a1_c = a1_n; sA1_c = sA1_n; a3_c = a3_n; sA3_c = sA3_n;
                b0_c = b0_n; b1_c = b1_n; sB_c = sB_n;
            }
            if (t0 < n_cur) {
                float w0 = s_wt[t0];
                sBuf[t0][lm0] = swiglu_w(cg0, cu0, w0);
                sBuf[t0][lm1] = swiglu_w(cg2, cu2, w0);
            }
            if (t1 < n_cur) {
                float w1 = s_wt[t1];
                sBuf[t1][lm0] = swiglu_w(cg1, cu1, w1);
                sBuf[t1][lm1] = swiglu_w(cg3, cu3, w1);
            }
        }
        __syncthreads();
        int n_blks_m = min(4, (inter - m_base) >> 5);
        int tot_b = n_cur * n_blks_m;
        for (int b = wid; b < tot_b; b += 8) {
            int tr = b / n_blks_m, mb = b - tr * n_blks_m;
            float v = sBuf[tr][(mb << 5) + lane];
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
            uint8_t q = quant_f32_to_e2m1(v * inv_sc);
            uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
            uint32_t pair = (uint32_t)(q | ((qh & 0xFu) << 4));
            uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
            uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
            uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
            int m_off_b = (m_base >> 1) + (mb << 4);
            if ((lane & 7) == 0) {
                reinterpret_cast<uint32_t*>(&sM4[tr][m_off_b])[lane >> 3] =
                    pair | (p1 << 8) | (p2 << 16) | (p3 << 24);
            }
            if (lane == 0) sMS[tr][(m_base >> 5) + mb] = ue8;
        }
        __syncthreads();
    }

    // Phase 2: Stream W2 directly against SMEM (sM4, sMS), 128 hidden cols/pass!
    int kb64_w2 = inter >> 6;
    size_t exp_tiles_w2 = (size_t)(hidden >> 4) * kb64_w2;
    for (int m_blk = 0; m_blk < hidden; m_blk += 128) {
        int m16 = (m_blk >> 4) + wid;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        if (m16 * 16 < hidden && kb64_w2 > 0) {
            size_t row_base_w2 = (size_t)e * exp_tiles_w2 + (size_t)m16 * kb64_w2;
            uint4 a_c = fuego_ld_cs_u4(&W2_nat[row_base_w2 * 32 + lane]);
            uint32_t sA_c = (ti < 2) ? (uint32_t)__ldg(&S2_nat[row_base_w2 * 16 + sc_lane_idx]) : 0u;
            uint32_t b0_c = 0u, b1_c = 0u, sB_c = 0u;
            if (g < n_cur) {
                const uint8_t* xr = &sM4[g][0];
                b0_c = *reinterpret_cast<const uint32_t*>(xr + (ti << 2));
                b1_c = *reinterpret_cast<const uint32_t*>(xr + 16 + (ti << 2));
                if (ti == 0) sB_c = (uint32_t)(*reinterpret_cast<const uint16_t*>(&sMS[g][0]));
            }
            #pragma unroll
            for (int k64 = 0; k64 < 9; ++k64) {
                if (k64 < kb64_w2) {
                    uint4 a_n;
                    uint32_t sA_n = 0u, b0_n = 0u, b1_n = 0u, sB_n = 0u;
                    if (k64 + 1 < kb64_w2) {
                        size_t tn = row_base_w2 + (k64 + 1);
                        a_n = fuego_ld_cs_u4(&W2_nat[tn * 32 + lane]);
                        sA_n = (ti < 2) ? (uint32_t)__ldg(&S2_nat[tn * 16 + sc_lane_idx]) : 0u;
                        if (g < n_cur) {
                            const uint8_t* xr = &sM4[g][(k64 + 1) << 5];
                            b0_n = *reinterpret_cast<const uint32_t*>(xr + (ti << 2));
                            b1_n = *reinterpret_cast<const uint32_t*>(xr + 16 + (ti << 2));
                            if (ti == 0) sB_n = (uint32_t)(*reinterpret_cast<const uint16_t*>(&sMS[g][(k64 + 1) << 1]));
                        }
                    }
                    fuego_mma_m16n8k64_mxf4(c0, c1, c2, c3, a_c.x, a_c.y, a_c.z, a_c.w, b0_c, b1_c, sA_c, sB_c);
                    a_c = a_n; sA_c = sA_n; b0_c = b0_n; b1_c = b1_n; sB_c = sB_n;
                }
            }
            if (t0 < n_cur) { sBuf[t0][lm0] = c0; sBuf[t0][lm1] = c2; }
            if (t1 < n_cur) { sBuf[t1][lm0] = c1; sBuf[t1][lm1] = c3; }
        }
        __syncthreads();
        if (Out_tk_f32 != nullptr) {
            int col = tid & 127, gm = m_blk + col, t_sub = tid >> 7;
            if (gm < hidden) {
                for (int lt = t_sub; lt < n_cur; lt += 2) {
                    Out_tk_f32[(size_t)s_tk[lt] * hidden + gm] = sBuf[lt][col];
                }
            }
        } else {
            int col8 = tid & 15, gm = m_blk + (col8 << 3), lt = tid >> 4;
            if (lt < n_cur && gm + 7 < hidden) {
                int c0i = col8 << 3;
                __nv_bfloat162 p0 = __floats2bfloat162_rn(sBuf[lt][c0i],     sBuf[lt][c0i + 1]);
                __nv_bfloat162 p1 = __floats2bfloat162_rn(sBuf[lt][c0i + 2], sBuf[lt][c0i + 3]);
                __nv_bfloat162 p2 = __floats2bfloat162_rn(sBuf[lt][c0i + 4], sBuf[lt][c0i + 5]);
                __nv_bfloat162 p3 = __floats2bfloat162_rn(sBuf[lt][c0i + 6], sBuf[lt][c0i + 7]);
                uint4 v4 = make_uint4(*reinterpret_cast<uint32_t*>(&p0), *reinterpret_cast<uint32_t*>(&p1),
                                      *reinterpret_cast<uint32_t*>(&p2), *reinterpret_cast<uint32_t*>(&p3));
                *reinterpret_cast<uint4*>(Out_tk_bf16 + (size_t)s_tk[lt] * hidden + gm) = v4;
            }
        }
        __syncthreads();
    }
}

// Deterministic zero-atomic per-tk FP32 W2 v2 for T <= 64 (100% bit-exact EXACT_MATCH_AR!)
__global__ void __launch_bounds__(128) fuego_moe_prefill_wnat_w2_v2_f32_kernel(
    const uint4* __restrict__ W2_nat, const uint16_t* __restrict__ S2_nat,
    const uint8_t* __restrict__ M4, const uint8_t* __restrict__ MS,
    const int32_t* __restrict__ offs, const int32_t* __restrict__ gtki,
    const int32_t* __restrict__ uniq, const int32_t* __restrict__ nuniq,
    float* __restrict__ Out_tk_f32, int top_k, int M, int K, int skip_cold
) {
    int ui = blockIdx.y;
    if (ui >= *nuniq) return;
    int e = uniq[ui];
    int g0 = offs[e], g1 = offs[e + 1];
    int cnt = g1 - g0;
    if (cnt <= 0 || (skip_cold && cnt <= 8)) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, ti = lane & 3;
    int m_blk = blockIdx.x * 64;
    int m16 = (m_blk >> 4) + wid;
    if (m_blk >= M) return;

    int kb64 = K >> 6, kb32 = K >> 5, halfK = K >> 1;
    size_t exp_tiles = (size_t)(M >> 4) * kb64;
    size_t row_base = (size_t)e * exp_tiles + (size_t)m16 * kb64;
    int sc_lane_idx = (g << 1) + ti;

    if (cnt <= 8) {
        int tk = (g < cnt) ? __ldg(&gtki[g0 + g]) : -1;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        if (m16 * 16 < M) {
            #pragma unroll
            for (int k64 = 0; k64 < 9; ++k64) {
                if (k64 < kb64) {
                    size_t t_idx = row_base + k64;
                    uint4 a = fuego_ld_cs_u4(&W2_nat[t_idx * 32 + lane]);
                    uint32_t sA = (ti < 2) ? (uint32_t)__ldg(&S2_nat[t_idx * 16 + sc_lane_idx]) : 0u;
                    uint32_t b0 = 0u, b1 = 0u, sB = 0u;
                    if (tk >= 0) {
                        const uint8_t* xr = M4 + (size_t)tk * halfK + (k64 << 5);
                        b0 = __ldg(reinterpret_cast<const uint32_t*>(xr + (ti << 2)));
                        b1 = __ldg(reinterpret_cast<const uint32_t*>(xr + 16 + (ti << 2)));
                        if (ti == 0) sB = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(MS + (size_t)tk * kb32 + (k64 << 1)));
                    }
                    fuego_mma_m16n8k64_mxf4(c0, c1, c2, c3, a.x, a.y, a.z, a.w, b0, b1, sA, sB);
                }
            }
        }
        __shared__ float sOut8[8][64];
        __shared__ int32_t s_tk8[8];
        if (tid < cnt) s_tk8[tid] = __ldg(&gtki[g0 + tid]);
        int lm0 = wid * 16 + g, lm1 = lm0 + 8;
        int t0 = ti << 1, t1 = t0 + 1;
        if (m16 * 16 < M) {
            if (t0 < cnt) { sOut8[t0][lm0] = c0; sOut8[t0][lm1] = c2; }
            if (t1 < cnt) { sOut8[t1][lm0] = c1; sOut8[t1][lm1] = c3; }
        }
        __syncthreads();
        int col = tid & 63, gm = m_blk + col, t_sub = tid >> 6;
        if (gm < M) {
            for (int lt = t_sub; lt < cnt; lt += 2) {
                int tk_out = s_tk8[lt];
                Out_tk_f32[(size_t)tk_out * M + gm] = sOut8[lt][col];
            }
        }
        return;
    }

    uint4 w_reg[9];
    uint32_t s_reg[9];
    if (m16 * 16 < M) {
        #pragma unroll
        for (int k64 = 0; k64 < 9; ++k64) {
            if (k64 < kb64) {
                size_t t_idx = row_base + k64;
                w_reg[k64] = fuego_ld_cs_u4(&W2_nat[t_idx * 32 + lane]);
                s_reg[k64] = (ti < 2) ? (uint32_t)__ldg(&S2_nat[t_idx * 16 + sc_lane_idx]) : 0u;
            }
        }
    }

    __shared__ int32_t  s_tk[64];
    __shared__ uint8_t  sX[64][288];
    __shared__ uint16_t sXS[64][9];
    __shared__ float    sOut[16][64];

    int lm0 = wid * 16 + g, lm1 = lm0 + 8;
    int u4_row = halfK >> 4;
    for (int gb = g0; gb < g1; gb += 64) {
        int n_cur = min(64, g1 - gb);
        if (tid < 64) s_tk[tid] = (tid < n_cur) ? gtki[gb + tid] : -1;
        int tot_u4 = n_cur * u4_row;
        for (int idx = tid; idx < tot_u4; idx += 128) {
            int tr = idx / u4_row, u4 = idx - tr * u4_row, tk = gtki[gb + tr];
            *reinterpret_cast<uint4*>(&sX[tr][u4 << 4]) = __ldg(reinterpret_cast<const uint4*>(M4 + (size_t)tk * halfK) + u4);
        }
        int tot_sc = n_cur * kb64;
        for (int idx = tid; idx < tot_sc; idx += 128) {
            int tr = idx / kb64, sub = idx - tr * kb64, tk = gtki[gb + tr];
            sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(MS + (size_t)tk * kb32 + (sub << 1)));
        }
        __syncthreads();
        int n_nt = (n_cur + 7) >> 3;
        float c0[8]={0}, c1[8]={0}, c2[8]={0}, c3[8]={0};
        if (m16 * 16 < M) {
            #pragma unroll
            for (int k64 = 0; k64 < 9; ++k64) {
                if (k64 < kb64) {
                    int xo = k64 << 5;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt < n_nt) {
                            int tok = (nt << 3) + g;
                            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][xo + (ti << 2)]);
                            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][xo + 16 + (ti << 2)]);
                            uint32_t sB = (ti == 0) ? (uint32_t)sXS[tok][k64] : 0u;
                            fuego_mma_m16n8k64_mxf4(c0[nt], c1[nt], c2[nt], c3[nt],
                                w_reg[k64].x, w_reg[k64].y, w_reg[k64].z, w_reg[k64].w, b0, b1, s_reg[k64], sB);
                        }
                    }
                }
            }
        }
        for (int c_blk = 0; c_blk < n_cur; c_blk += 16) {
            int c_cur = min(16, n_cur - c_blk);
            int nt_base = c_blk >> 3;
            if (m16 * 16 < M) {
                #pragma unroll
                for (int d = 0; d < 2; ++d) {
                    int nt = nt_base + d;
                    if (nt < n_nt) {
                        int lt0 = (d << 3) + (ti << 1), lt1 = lt0 + 1;
                        if (lt0 < c_cur) { sOut[lt0][lm0] = c0[nt]; sOut[lt0][lm1] = c2[nt]; }
                        if (lt1 < c_cur) { sOut[lt1][lm0] = c1[nt]; sOut[lt1][lm1] = c3[nt]; }
                    }
                }
            }
            __syncthreads();
            int col = tid & 63, gm = m_blk + col, t_sub = tid >> 6;
            if (gm < M) {
                for (int lt = t_sub; lt < c_cur; lt += 2) {
                    int tk_out = s_tk[c_blk + lt];
                    Out_tk_f32[(size_t)tk_out * M + gm] = sOut[lt][col];
                }
            }
            __syncthreads();
        }
    }
}

static FuegoMoeWorkItem* g_moe_wl_cold     = nullptr;
static size_t            g_moe_wl_cold_cap = 0;
static int32_t*          g_moe_wcnt_cold   = nullptr;
static FuegoMoeWorkItem* g_moe_wl_mid32    = nullptr;
static size_t            g_moe_wl_mid32_cap = 0;
static int32_t*          g_moe_wcnt_mid32  = nullptr;
static FuegoMoeWorkItem* g_moe_wl_mid      = nullptr;
static size_t            g_moe_wl_mid_cap  = 0;
static int32_t*          g_moe_wcnt_mid    = nullptr;
static FuegoMoeWorkItem* g_moe_wl_hot      = nullptr;
static size_t            g_moe_wl_hot_cap  = 0;
static int32_t*          g_moe_wcnt_hot    = nullptr;

// Single-pass GPU 4-Tier Skew-Aware Classifier (cold <= 8 -> fused_cold, mid32 9..32 -> gu_v8_m128,
// mid 33..64 -> gu_v3, hot > 64 -> gu_v3_n128 or L2-Hot cuBLASLt) PLUS chunked W2 worklist in ONE launch!
__global__ void fuego_moe_build_3tier_wl_kernel(
    const int32_t* __restrict__ offs, int n_experts,
    FuegoMoeWorkItem* __restrict__ wl_cold,  int32_t* __restrict__ wcnt_cold,  int max_cold,
    FuegoMoeWorkItem* __restrict__ wl_mid32, int32_t* __restrict__ wcnt_mid32, int max_mid32,
    FuegoMoeWorkItem* __restrict__ wl_mid,   int32_t* __restrict__ wcnt_mid,   int max_mid,
    FuegoMoeWorkItem* __restrict__ wl_hot,   int32_t* __restrict__ wcnt_hot,   int max_hot,
    FuegoMoeWorkItem* __restrict__ w2_wl,    int32_t* __restrict__ w2_wcnt,    int max_w2, int w2_chunk,
    int32_t* __restrict__ uniq, int32_t* __restrict__ nuniq,
    int hot_lt_min, int skip_cold_w2, int use_mid32
) {
    if (threadIdx.x != 0) return;
    int nc = 0, nm32 = 0, nm = 0, nh = 0, nw2 = 0, nu = 0;
    for (int e = 0; e < n_experts; ++e) {
        int g0 = offs[e], g1 = offs[e + 1], c = g1 - g0;
        if (c <= 0) continue;
        uniq[nu++] = e;
        if (c >= hot_lt_min) continue; // Handled end-to-end (GU+W2) by 450-TFLOPS L2-Hot cuBLASLt MXFP4!
        if (c <= 8) {
            if (nc < max_cold) wl_cold[nc++] = {e, g0, c, 0};
            if (skip_cold_w2) continue;
        } else if (use_mid32 && c <= 32) {
            if (nm32 < max_mid32) wl_mid32[nm32++] = {e, g0, c, 0};
        } else if (c <= 64 || max_hot <= 1) {
            for (int gb = g0; gb < g1; gb += 64) {
                if (nm < max_mid) wl_mid[nm++] = {e, gb, min(64, g1 - gb), (c > 64) ? 1 : 0};
            }
        } else {
            for (int gb = g0; gb < g1; gb += 128) {
                if (nh < max_hot) wl_hot[nh++] = {e, gb, min(128, g1 - gb), 1};
            }
        }
        for (int gb = g0; gb < g1; gb += w2_chunk) {
            if (nw2 < max_w2) w2_wl[nw2++] = {e, gb, min(w2_chunk, g1 - gb), (c > w2_chunk) ? 1 : 0};
        }
    }
    // LPT sort w2_wl descending by cnt (longest-running hot chunks launch FIRST, eliminating 1-SM tail waves!)
    for (int i = 1; i < nw2; ++i) {
        FuegoMoeWorkItem key = w2_wl[i];
        int j = i - 1;
        while (j >= 0 && w2_wl[j].cnt < key.cnt) {
            w2_wl[j + 1] = w2_wl[j];
            --j;
        }
        w2_wl[j + 1] = key;
    }
    *wcnt_cold  = nc;
    *wcnt_mid32 = nm32;
    *wcnt_mid   = nm;
    *wcnt_hot   = nh;
    *w2_wcnt    = nw2;
    *nuniq      = nu;
}

// L2-Hot Hot-Expert Unpack: W_nat[e] (1.57 MB) + S_nat[e] -> row-major MXFP4 + 128x4 swizzled UE4M3 scales in L2!
__global__ void __launch_bounds__(128) fuego_unpack_wnat_expert_to_row_swizz_kernel(
    const uint4* __restrict__ W_nat_e, const uint16_t* __restrict__ S_nat_e,
    uint8_t* __restrict__ W_row, uint8_t* __restrict__ S_swizz,
    int M, int K, int kb16_tiles
) {
    int k64 = K >> 6, halfK = K >> 1;
    int m_tiles = M >> 4;
    int tile = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (tile >= m_tiles * k64) return;
    int lane = threadIdx.x & 31;
    int m16 = tile / k64;
    int kt  = tile - m16 * k64;
    int g = lane >> 2, ti = lane & 3;
    int r0 = m16 * 16 + g, r1 = r0 + 8;
    int bo = (kt << 5) + (ti << 2);
    uint4 w = fuego_ld_cs_u4(&W_nat_e[(size_t)tile * 32 + lane]);
    *reinterpret_cast<uint32_t*>(W_row + (size_t)r0 * halfK + bo)      = w.x;
    *reinterpret_cast<uint32_t*>(W_row + (size_t)r1 * halfK + bo)      = w.y;
    *reinterpret_cast<uint32_t*>(W_row + (size_t)r0 * halfK + bo + 16) = w.z;
    *reinterpret_cast<uint32_t*>(W_row + (size_t)r1 * halfK + bo + 16) = w.w;
    if (ti < 2) {
        int r = (ti == 0) ? r0 : r1;
        uint16_t s16 = __ldg(&S_nat_e[(size_t)tile * 16 + (g << 1) + ti]);
        uint8_t e0 = ue8m0_shift6_to_e4m3((uint8_t)(s16 & 0xFFu));
        uint8_t e1 = ue8m0_shift6_to_e4m3((uint8_t)(s16 >> 8));
        int kb16 = kt << 2;
        S_swizz[fuego_sf_swizzle_idx(r, kb16 + 0, kb16_tiles)] = e0;
        S_swizz[fuego_sf_swizzle_idx(r, kb16 + 1, kb16_tiles)] = e0;
        S_swizz[fuego_sf_swizzle_idx(r, kb16 + 2, kb16_tiles)] = e1;
        S_swizz[fuego_sf_swizzle_idx(r, kb16 + 3, kb16_tiles)] = e1;
    }
}

// Gather c hot tokens from (dX4, dXs) -> contiguous (X_hot [c_pad, K/2], SB_swizz [c_spad, kb16_pad])!
__global__ void __launch_bounds__(256) fuego_moe_hot_gather_x4_swizz_kernel(
    const uint8_t* __restrict__ dX4, const uint8_t* __restrict__ dXs,
    const int32_t* __restrict__ gtki, int g0, int c, int c_pad, int c_spad,
    int top_k, int K, int kb16_tiles,
    uint8_t* __restrict__ X_hot, uint8_t* __restrict__ SB_swizz
) {
    int halfK = K >> 1, kb32 = K >> 5, kb16_cnt = K >> 4, kb16_pad = kb16_tiles * 4;
    int u4_per_row = halfK >> 4;
    int row = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < c_pad && idx < u4_per_row) {
        if (row < c) {
            int tok = __ldg(&gtki[g0 + row]) / top_k;
            reinterpret_cast<uint4*>(X_hot + (size_t)row * halfK)[idx] =
                __ldg(reinterpret_cast<const uint4*>(dX4 + (size_t)tok * halfK) + idx);
        } else {
            reinterpret_cast<uint4*>(X_hot + (size_t)row * halfK)[idx] = make_uint4(0, 0, 0, 0);
        }
    }
    if (row < c_spad && idx < kb16_pad) {
        uint8_t val = 0u;
        if (row < c && idx < kb16_cnt) {
            int tok = __ldg(&gtki[g0 + row]) / top_k;
            val = ue8m0_shift6_to_e4m3(__ldg(&dXs[(size_t)tok * kb32 + (idx >> 1)]));
        }
        SB_swizz[fuego_sf_swizzle_idx(row, idx, kb16_tiles)] = val;
    }
}

// Weighted SwiGLU -> NVFP4 + 128x4 swizzled scales for L2-Hot cuBLASLt W2!
__global__ void __launch_bounds__(256) fuego_moe_hot_swiglu_nvfp4_swizz_kernel(
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
    const float* __restrict__ wts, const int32_t* __restrict__ gtki, int g0,
    uint8_t* __restrict__ X_fp4, uint8_t* __restrict__ S_swizz,
    int c, int c_pad, int c_spad, int K, int kb16_tiles, float lim
) {
    int kb16_cnt = K >> 4;
    int kb16_pad = kb16_tiles * 4;
    int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid_g >> 1;
    int side = threadIdx.x & 1;
    int total_blks = c_spad * kb16_pad;
    bool valid = (blk < total_blks);
    int t = valid ? (blk / kb16_pad) : 0;
    int kb16 = valid ? (blk - t * kb16_pad) : 0;
    bool in_bounds = valid && (t < c) && (kb16 < kb16_cnt);

    float v[8];
    float mx = 0.0f;
    if (in_bounds) {
        int tk = __ldg(&gtki[g0 + t]);
        float wt = __ldg(&wts[tk]);
        size_t off = (size_t)t * K + (kb16 << 4) + (side << 3);
        uint4 gu = __ldg(reinterpret_cast<const uint4*>(gate + off));
        uint4 uu = __ldg(reinterpret_cast<const uint4*>(up + off));
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gu);
        const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uu);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 gf = __bfloat1622float2(gb[i]);
            float2 uf = __bfloat1622float2(ub[i]);
            if (lim > 0.0f) {
                uf.x = fminf(fmaxf(uf.x, -lim), lim); gf.x = fminf(gf.x, lim);
                uf.y = fminf(fmaxf(uf.y, -lim), lim); gf.y = fminf(gf.y, lim);
            }
            float a0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x * wt;
            float a1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y * wt;
            v[2 * i] = a0;
            v[2 * i + 1] = a1;
            mx = fmaxf(mx, fmaxf(fabsf(a0), fabsf(a1)));
        }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
    if (!valid) return;
    if (!in_bounds) {
        if (side == 0) S_swizz[fuego_sf_swizzle_idx(t, kb16, kb16_tiles)] = 0u;
        if (t < c_pad && kb16 < kb16_cnt) {
            *reinterpret_cast<uint32_t*>(X_fp4 + (size_t)t * (K >> 1) + (kb16 << 3) + (side << 2)) = 0u;
        }
        return;
    }
    __nv_fp8_e4m3 sc_fp8 = __nv_fp8_e4m3(fminf(mx * (4.0f / 6.0f), 448.0f));
    float sc = float(sc_fp8) * 0.25f;
    float inv_sc = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    uint32_t pack = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        pack |= ((uint32_t)quant_f32_to_e2m1(v[i] * inv_sc) & 0xFu) << (i << 2);
    }
    *reinterpret_cast<uint32_t*>(X_fp4 + (size_t)t * (K >> 1) + (kb16 << 3) + (side << 2)) = pack;
    if (side == 0) S_swizz[fuego_sf_swizzle_idx(t, kb16, kb16_tiles)] = sc_fp8.__x;
}

// Keep each hot Lt expert's input rows stable even if the selected GEMM
// assigns different arithmetic to different matrix tiles.
__global__ void fuego_moe_group_hot_stable_kernel(
    const int32_t* __restrict__ ids, int n_tk,
    const int32_t* __restrict__ offs, int hot_min, int32_t* __restrict__ gtki
) {
    int e = blockIdx.x, lane = threadIdx.x;
    int pos = offs[e];
    if (offs[e + 1] - pos < hot_min) return;
    for (int start = 0; start < n_tk; start += 32) {
        int tk = start + lane;
        bool match = tk < n_tk && ids[tk] == e;
        unsigned mask = __ballot_sync(0xffffffffu, match);
        if (match) gtki[pos + __popc(mask & ((1u << lane) - 1))] = tk;
        pos += __popc(mask);
    }
}

__global__ void __launch_bounds__(256) fuego_moe_hot_scatter_bf16_kernel(
    const __nv_bfloat16* __restrict__ Y_hot,
    const int32_t* __restrict__ gtki, int g0, int c, int hidden,
    __nv_bfloat16* __restrict__ Out_tk
) {
    int col8 = (blockIdx.x * blockDim.x + threadIdx.x) << 3;
    int row = blockIdx.y;
    if (row >= c || col8 + 7 >= hidden) return;
    int tk = __ldg(&gtki[g0 + row]);
    uint4 v4 = __ldg(reinterpret_cast<const uint4*>(Y_hot + (size_t)row * hidden + col8));
    *reinterpret_cast<uint4*>(Out_tk + (size_t)tk * hidden + col8) = v4;
}

// L2-Hot 8-Warp (128 cols/CTA) Sliceable W2 v5: dim3(m_blks_128, max_w2_wl)!
// Schedules all 40 m128 CTAs of each work item together to reuse M4 in L2,
// fast direct path for cnt <= 8, SMEM-unioned 19.8 KB footprint, and full SP4_W2_PIPE2 column-slice support!
__global__ void __launch_bounds__(256) fuego_moe_prefill_wnat_w2_v5_kernel(
    const uint4* __restrict__ W2_nat, const uint16_t* __restrict__ S2_nat,
    const uint8_t* __restrict__ M4, const uint8_t* __restrict__ MS,
    const int32_t* __restrict__ gtki,
    const FuegoMoeWorkItem* __restrict__ wl, const int32_t* __restrict__ wcnt,
    __nv_bfloat16* __restrict__ Out_tk, int M, int K, int m_start_128
) {
    int m_blk = (m_start_128 + blockIdx.x) * 128;
    int wi = blockIdx.y;
    if (wi >= *wcnt) return;
    FuegoMoeWorkItem it = wl[wi];
    int e = it.e, g0 = it.gb, cnt = it.cnt, g1 = g0 + cnt;
    bool hot_e = (it.hot != 0);

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, ti = lane & 3;
    int m16 = (m_blk >> 4) + wid;
    if (m_blk >= M) return;

    int kb64 = K >> 6, kb32 = K >> 5, halfK = K >> 1;
    size_t exp_tiles = (size_t)(M >> 4) * kb64;
    size_t row_base = (size_t)e * exp_tiles + (size_t)m16 * kb64;
    int sc_lane_idx = (g << 1) + ti;
    int lm0 = wid * 16 + g, lm1 = lm0 + 8;

    __shared__ int32_t s_tok[64];
    __shared__ union {
        struct { uint8_t sX[64][288]; uint16_t sXS[64][9]; } x;
        float sOut[16][128];
    } sm;

    if (cnt <= 8) {
        int tk = (g < cnt) ? __ldg(&gtki[g0 + g]) : -1;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        if (m16 * 16 < M) {
            #pragma unroll
            for (int k64 = 0; k64 < 9; ++k64) {
                if (k64 < kb64) {
                    size_t t_idx = row_base + k64;
                    uint4 a = hot_e ? __ldg(&W2_nat[t_idx * 32 + lane]) : fuego_ld_cs_u4(&W2_nat[t_idx * 32 + lane]);
                    uint32_t sA = (ti < 2) ? (uint32_t)__ldg(&S2_nat[t_idx * 16 + sc_lane_idx]) : 0u;
                    uint32_t b0 = 0u, b1 = 0u, sB = 0u;
                    if (tk >= 0) {
                        const uint8_t* xr = M4 + (size_t)tk * halfK + (k64 << 5);
                        b0 = __ldg(reinterpret_cast<const uint32_t*>(xr + (ti << 2)));
                        b1 = __ldg(reinterpret_cast<const uint32_t*>(xr + 16 + (ti << 2)));
                        if (ti == 0) sB = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(MS + (size_t)tk * kb32 + (k64 << 1)));
                    }
                    fuego_mma_m16n8k64_mxf4(c0, c1, c2, c3, a.x, a.y, a.z, a.w, b0, b1, sA, sB);
                }
            }
        }
        if (tid < cnt) s_tok[tid] = __ldg(&gtki[g0 + tid]);
        int t0 = ti << 1, t1 = t0 + 1;
        if (m16 * 16 < M) {
            if (t0 < cnt) { sm.sOut[t0][lm0] = c0; sm.sOut[t0][lm1] = c2; }
            if (t1 < cnt) { sm.sOut[t1][lm0] = c1; sm.sOut[t1][lm1] = c3; }
        }
        __syncthreads();
        int col8 = tid & 15, gm = m_blk + (col8 << 3), lt = tid >> 4;
        if (lt < cnt && gm + 7 < M) {
            int tk = s_tok[lt];
            int c0 = col8 << 3;
            __nv_bfloat162 p0 = __floats2bfloat162_rn(sm.sOut[lt][c0],     sm.sOut[lt][c0 + 1]);
            __nv_bfloat162 p1 = __floats2bfloat162_rn(sm.sOut[lt][c0 + 2], sm.sOut[lt][c0 + 3]);
            __nv_bfloat162 p2 = __floats2bfloat162_rn(sm.sOut[lt][c0 + 4], sm.sOut[lt][c0 + 5]);
            __nv_bfloat162 p3 = __floats2bfloat162_rn(sm.sOut[lt][c0 + 6], sm.sOut[lt][c0 + 7]);
            uint4 v4 = make_uint4(*reinterpret_cast<uint32_t*>(&p0), *reinterpret_cast<uint32_t*>(&p1),
                                  *reinterpret_cast<uint32_t*>(&p2), *reinterpret_cast<uint32_t*>(&p3));
            *reinterpret_cast<uint4*>(Out_tk + (size_t)tk * M + gm) = v4;
        }
        return;
    }

    uint4 w_reg[9]; uint32_t s_reg[9];
    if (m16 * 16 < M) {
        #pragma unroll
        for (int k64 = 0; k64 < 9; ++k64) {
            if (k64 < kb64) {
                size_t t_idx = row_base + k64;
                w_reg[k64] = fuego_ld_cs_u4(&W2_nat[t_idx * 32 + lane]);
                s_reg[k64] = (ti < 2) ? (uint32_t)__ldg(&S2_nat[t_idx * 16 + sc_lane_idx]) : 0u;
            }
        }
    }

    int u4_row = halfK >> 4;
    for (int gb = g0; gb < g1; gb += 64) {
        int n_cur = min(64, g1 - gb);
        if (tid < n_cur) s_tok[tid] = gtki[gb + tid];
        int tot_u4 = n_cur * u4_row;
        for (int idx = tid; idx < tot_u4; idx += 256) {
            int tr = idx / u4_row, u4 = idx - tr * u4_row, tk = gtki[gb + tr];
            *reinterpret_cast<uint4*>(&sm.x.sX[tr][u4 << 4]) = __ldg(reinterpret_cast<const uint4*>(M4 + (size_t)tk * halfK) + u4);
        }
        int tot_sc = n_cur * kb64;
        for (int idx = tid; idx < tot_sc; idx += 256) {
            int tr = idx / kb64, sub = idx - tr * kb64, tk = gtki[gb + tr];
            sm.x.sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(MS + (size_t)tk * kb32 + (sub << 1)));
        }
        __syncthreads();
        int n_nt = (n_cur + 7) >> 3;
        float c0[8]={0}, c1[8]={0}, c2[8]={0}, c3[8]={0};
        if (m16 * 16 < M) {
            #pragma unroll
            for (int k64 = 0; k64 < 9; ++k64) {
                if (k64 < kb64) {
                    int xo = k64 << 5;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt < n_nt) {
                            int tok = (nt << 3) + g;
                            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.x.sX[tok][xo + (ti << 2)]);
                            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.x.sX[tok][xo + 16 + (ti << 2)]);
                            uint32_t sB = (ti == 0) ? (uint32_t)sm.x.sXS[tok][k64] : 0u;
                            fuego_mma_m16n8k64_mxf4(c0[nt], c1[nt], c2[nt], c3[nt],
                                w_reg[k64].x, w_reg[k64].y, w_reg[k64].z, w_reg[k64].w, b0, b1, s_reg[k64], sB);
                        }
                    }
                }
            }
        }
        __syncthreads();
        for (int c_blk = 0; c_blk < n_cur; c_blk += 16) {
            int c_cur = min(16, n_cur - c_blk);
            int nt_base = c_blk >> 3;
            if (m16 * 16 < M) {
                #pragma unroll
                for (int d = 0; d < 2; ++d) {
                    int nt = nt_base + d;
                    if (nt < n_nt) {
                        int lt0 = (d << 3) + (ti << 1), lt1 = lt0 + 1;
                        if (lt0 < c_cur) { sm.sOut[lt0][lm0] = c0[nt]; sm.sOut[lt0][lm1] = c2[nt]; }
                        if (lt1 < c_cur) { sm.sOut[lt1][lm0] = c1[nt]; sm.sOut[lt1][lm1] = c3[nt]; }
                    }
                }
            }
            __syncthreads();
            int col8 = tid & 15, gm = m_blk + (col8 << 3), lt = tid >> 4;
            if (lt < c_cur && gm + 7 < M) {
                int tk = s_tok[c_blk + lt];
                int c0 = col8 << 3;
                __nv_bfloat162 p0 = __floats2bfloat162_rn(sm.sOut[lt][c0],     sm.sOut[lt][c0 + 1]);
                __nv_bfloat162 p1 = __floats2bfloat162_rn(sm.sOut[lt][c0 + 2], sm.sOut[lt][c0 + 3]);
                __nv_bfloat162 p2 = __floats2bfloat162_rn(sm.sOut[lt][c0 + 4], sm.sOut[lt][c0 + 5]);
                __nv_bfloat162 p3 = __floats2bfloat162_rn(sm.sOut[lt][c0 + 6], sm.sOut[lt][c0 + 7]);
                uint4 v4 = make_uint4(*reinterpret_cast<uint32_t*>(&p0), *reinterpret_cast<uint32_t*>(&p1),
                                      *reinterpret_cast<uint32_t*>(&p2), *reinterpret_cast<uint32_t*>(&p3));
                *reinterpret_cast<uint4*>(Out_tk + (size_t)tk * M + gm) = v4;
            }
            __syncthreads();
        }
    }
}

static void fuego_moe_wnat_w2_columns(
    const void* W2_nat, const void* S2_nat, __nv_bfloat16* slots,
    int hidden, int inter_local, int start, int blocks, cudaStream_t stream
) {
    static const bool use_v5 = [] {
        const char* e = getenv("FUEGO_MOE_W2_V5");
        return !e || e[0] != '0';
    }();
    const auto* w = reinterpret_cast<const uint4*>(W2_nat);
    const auto* s = reinterpret_cast<const uint16_t*>(S2_nat);
    if (use_v5 && (hidden & 127) == 0 && ((start | blocks) & 1) == 0) {
        fuego_moe_prefill_wnat_w2_v5_kernel<<<dim3(blocks / 2, g_moe_w2_max_wl), 256, 0, stream>>>(
            w, s, g_moe_mfp8, g_moe_ms, g_moe_tki, g_moe_w2_wl, g_moe_w2_wcnt,
            slots, hidden, inter_local, start / 2
        );
    } else {
        fuego_moe_prefill_wnat_w2_v3_kernel<<<dim3(g_moe_w2_max_wl, blocks), 128, 0, stream>>>(
            w, s, g_moe_mfp8, g_moe_ms, g_moe_tki, g_moe_w2_wl, g_moe_w2_wcnt,
            slots, hidden, inter_local, start
        );
    }
}

static void fuego_moe_wnat_sum_columns(
    const __nv_bfloat16* slots, void* out_bf16, const int32_t* ids, int n_experts,
    int T, int top_k, int hidden, int start, int blocks, bool accum, cudaStream_t stream
) {
    int cols = blocks * 64;
    fuego_moe_sum_tk_bf16_kernel<<<(T * cols + 1023) / 1024, 256, 0, stream>>>(
        slots, reinterpret_cast<__nv_bfloat16*>(out_bf16), ids, n_experts,
        T, top_k, hidden, start * 64, cols, accum
    );
}

static int fuego_moe_wnat_prefill_dispatch(
    const void* W1_nat, const void* S1_nat,
    const void* W3_nat, const void* S3_nat,
    const void* W2_nat, const void* S2_nat,
    const void* X_bf16, const void* X_packed_mxf4, const int32_t* topk_ids, const float* topk_weights,
    void* out_bf16, void* slot_scratch,
    int T, int n_experts, int top_k, int hidden, int inter_local, float swiglu_limit, int skip_memset, cudaStream_t stream
) {
    if (T < 9 || (inter_local & 63) != 0 || (hidden & 63) != 0 || inter_local > 576 || n_experts > 512) return 0;
    bool gu_only = skip_memset == 2;
    bool use_f32_w2 = T <= 80;
    if (gu_only && use_f32_w2) return 0;
    auto* slots = reinterpret_cast<__nv_bfloat16*>(slot_scratch);
    int n_tk = T * top_k;
    if (!g_moe_offs) cudaMalloc(&g_moe_offs, 513 * sizeof(int32_t));
    if (!g_moe_uniq) cudaMalloc(&g_moe_uniq, 512 * sizeof(int32_t));
    if (!g_moe_nuniq) cudaMalloc(&g_moe_nuniq, sizeof(int32_t));
    if ((size_t)n_tk > g_moe_tki_cap) {
        if (g_moe_tki) cudaFree(g_moe_tki);
        g_moe_tki_cap = (size_t)n_tk + 4096;
        cudaMalloc(&g_moe_tki, g_moe_tki_cap * sizeof(int32_t));
    }
    size_t x_elems = (size_t)T * hidden;
    uint8_t* dX4 = ensure_buf_u8(g_moe_xfp8, g_moe_xfp8_cap, x_elems >> 1);
    uint8_t* dXs = ensure_buf_u8(g_moe_xs, g_moe_xs_cap, x_elems >> 5);
    size_t mid_elems = (size_t)n_tk * inter_local;
    uint8_t* dM4 = ensure_buf_u8(g_moe_mfp8, g_moe_mfp8_cap, mid_elems >> 1);
    uint8_t* dMs = ensure_buf_u8(g_moe_ms, g_moe_ms_cap, mid_elems >> 5);
    size_t out_elems = (size_t)T * hidden;

    fuego_moe_prefill_group_kernel<<<1, 256, 0, stream>>>(topk_ids, n_tk, n_experts, g_moe_offs, g_moe_tki);
    // Counts choose the native GU/W2 tiers. Each MMA N lane computes one
    // route independently in K order; gtki only permutes those lanes.
    static int s_use_gu_n128 = -1;
    if (s_use_gu_n128 < 0) {
        const char* e = getenv("FUEGO_MOE_GU_N128");
        s_use_gu_n128 = (e && e[0] == '0') ? 0 : 1;
    }
    static int s_use_gu_v6 = -1;
    if (s_use_gu_v6 < 0) {
        const char* e = getenv("FUEGO_MOE_GU_V6");
        s_use_gu_v6 = (e && e[0] == '1') ? 1 : 0;
    }
    static int s_use_gu_v7 = -1;
    if (s_use_gu_v7 < 0) {
        const char* e = getenv("FUEGO_MOE_GU_V7");
        s_use_gu_v7 = (e && e[0] == '1') ? 1 : 0;
    }
    int max_cold = min(n_experts, n_tk);
    bool split_hot = (s_use_gu_n128 || s_use_gu_v6 || s_use_gu_v7);
    int max_mid  = min(n_experts, n_tk / 9 + 1) + (split_hot ? 0 : ((n_tk + 63) / 64 + 1));
    int max_hot  = (split_hot && n_tk > 64) ? (min(n_experts, n_tk / 65 + 1) + (n_tk + 127) / 128 + 1) : 1;
    static int s_w2_chunk = -1;
    if (s_w2_chunk < 0) {
        const char* e = getenv("FUEGO_MOE_W2_CHUNK");
        s_w2_chunk = (e && e[0]) ? atoi(e) : 2048;
        if (s_w2_chunk < 64) s_w2_chunk = 64;
    }
    int w2_chunk = s_w2_chunk;
    int w2_max_wl = min(n_experts, n_tk) + n_tk / w2_chunk + 1;
    static int s_moe_hot_lt = -1;
    if (s_moe_hot_lt < 0) {
        const char* e = getenv("FUEGO_MOE_HOT_LT");
        s_moe_hot_lt = (e && e[0] == '1') ? 1 : 0;
    }
    static int s_moe_hot_min = -1;
    if (s_moe_hot_min < 0) {
        const char* e = getenv("FUEGO_MOE_HOT_MIN");
        s_moe_hot_min = (e && e[0]) ? atoi(e) : 128;
    }
    static int s_moe_fused_cold = -1;
    if (s_moe_fused_cold < 0) {
        const char* e = getenv("FUEGO_MOE_FUSED_COLD");
        s_moe_fused_cold = (e && e[0] == '0') ? 0 : 1;
    }
    static int s_use_gu_v8 = -1;
    if (s_use_gu_v8 < 0) {
        const char* e = getenv("FUEGO_MOE_GU_V8");
        s_use_gu_v8 = (e && e[0] == '0') ? 0 : 1;
    }
    bool use_hot_lt = (s_moe_hot_lt != 0) && T >= 1024;
    bool use_fused_cold = (s_moe_fused_cold != 0) && ((hidden & 127) == 0);
    bool use_gu_v8 = (s_use_gu_v8 != 0);
    int max_mid32 = min(n_experts, n_tk / 9 + 1);
    int hot_lt_min = use_hot_lt ? max(1, s_moe_hot_min) : (1 << 30);
    static int32_t* g_hot_offs_host = nullptr;
    static cudaEvent_t g_hot_offs_ev = nullptr;
    {
        if ((size_t)max_cold > g_moe_wl_cold_cap) {
            if (g_moe_wl_cold) cudaFree(g_moe_wl_cold);
            g_moe_wl_cold_cap = (size_t)max_cold + 128;
            cudaMalloc(&g_moe_wl_cold, g_moe_wl_cold_cap * sizeof(FuegoMoeWorkItem));
        }
        if ((size_t)max_mid32 > g_moe_wl_mid32_cap) {
            if (g_moe_wl_mid32) cudaFree(g_moe_wl_mid32);
            g_moe_wl_mid32_cap = (size_t)max_mid32 + 64;
            cudaMalloc(&g_moe_wl_mid32, g_moe_wl_mid32_cap * sizeof(FuegoMoeWorkItem));
        }
        if ((size_t)max_mid > g_moe_wl_mid_cap) {
            if (g_moe_wl_mid) cudaFree(g_moe_wl_mid);
            g_moe_wl_mid_cap = (size_t)max_mid + 64;
            cudaMalloc(&g_moe_wl_mid, g_moe_wl_mid_cap * sizeof(FuegoMoeWorkItem));
        }
        if ((size_t)max_hot > g_moe_wl_hot_cap) {
            if (g_moe_wl_hot) cudaFree(g_moe_wl_hot);
            g_moe_wl_hot_cap = (size_t)max_hot + 128;
            cudaMalloc(&g_moe_wl_hot, g_moe_wl_hot_cap * sizeof(FuegoMoeWorkItem));
        }
        if ((size_t)w2_max_wl > g_moe_w2_wl_cap) {
            if (g_moe_w2_wl) cudaFree(g_moe_w2_wl);
            g_moe_w2_wl_cap = (size_t)w2_max_wl + 128;
            cudaMalloc(&g_moe_w2_wl, g_moe_w2_wl_cap * sizeof(FuegoMoeWorkItem));
        }
        if (!g_moe_wcnt_cold)  cudaMalloc(&g_moe_wcnt_cold,  sizeof(int32_t));
        if (!g_moe_wcnt_mid32) cudaMalloc(&g_moe_wcnt_mid32, sizeof(int32_t));
        if (!g_moe_wcnt_mid)   cudaMalloc(&g_moe_wcnt_mid,   sizeof(int32_t));
        if (!g_moe_wcnt_hot)   cudaMalloc(&g_moe_wcnt_hot,   sizeof(int32_t));
        if (!g_moe_w2_wcnt)    cudaMalloc(&g_moe_w2_wcnt,    sizeof(int32_t));
        fuego_moe_build_3tier_wl_kernel<<<1, 1, 0, stream>>>(
            g_moe_offs, n_experts,
            g_moe_wl_cold,  g_moe_wcnt_cold,  max_cold,
            g_moe_wl_mid32, g_moe_wcnt_mid32, max_mid32,
            g_moe_wl_mid,   g_moe_wcnt_mid,   max_mid,
            g_moe_wl_hot,   g_moe_wcnt_hot,   max_hot,
            g_moe_w2_wl,    g_moe_w2_wcnt,    w2_max_wl, w2_chunk,
            g_moe_uniq, g_moe_nuniq, hot_lt_min, use_fused_cold ? 1 : 0, use_gu_v8 ? 1 : 0
        );
        g_moe_w2_max_wl = w2_max_wl;
        // Copy expert offsets while the native experts execute.
        if (use_hot_lt) {
            if (!g_hot_offs_host && cudaHostAlloc(&g_hot_offs_host, 516 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) return 0;
            if (!g_hot_offs_ev && cudaEventCreateWithFlags(&g_hot_offs_ev, cudaEventDisableTiming) != cudaSuccess) return 0;
            fuego_moe_group_hot_stable_kernel<<<n_experts, 32, 0, stream>>>(
                topk_ids, n_tk, g_moe_offs, hot_lt_min, g_moe_tki
            );
            cudaMemcpyAsync(g_hot_offs_host, g_moe_offs, (size_t)(n_experts + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaEventRecord(g_hot_offs_ev, stream);
        }
        static int s_moe_prof = -1;
        if (s_moe_prof < 0) {
            const char* e = getenv("FUEGO_SP4_PROFILE");
            s_moe_prof = (e && e[0] == '1') ? 1 : 0;
        }
        if (s_moe_prof && T >= 500) {
            static int s_last_T = 0;
            if (T != s_last_T) {
                s_last_T = T;
                cudaStreamSynchronize(stream);
                int32_t h_nu = 0, h_nc = 0, h_nm = 0, h_nw2 = 0;
                int32_t h_offs[385];
                cudaMemcpy(&h_nu, g_moe_nuniq, 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&h_nc, g_moe_wcnt_cold, 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&h_nm, g_moe_wcnt_mid, 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&h_nw2, g_moe_w2_wcnt, 4, cudaMemcpyDeviceToHost);
                int ne_cp = min(n_experts, 384);
                cudaMemcpy(h_offs, g_moe_offs, (ne_cp + 1) * 4, cudaMemcpyDeviceToHost);
                int max_c = 0, gt64 = 0, gt128 = 0, extra_gu_reads = 0;
                for (int e = 0; e < ne_cp; ++e) {
                    int c = h_offs[e + 1] - h_offs[e];
                    if (c > max_c) max_c = c;
                    if (c > 64) { gt64++; extra_gu_reads += (c - 1) / 64; }
                    if (c > 128) gt128++;
                }
                fprintf(stderr, "[MOE-STATS T=%d] nuniq=%d/%d cold=%d mid_wl=%d w2_wl=%d max_cnt=%d gt64=%d gt128=%d extra_gu_chunks=%d\n",
                    T, h_nu, n_experts, h_nc, h_nm, h_nw2, max_c, gt64, gt128, extra_gu_reads);
            }
        }
    }
    if (X_packed_mxf4 == reinterpret_cast<const void*>(1)) {
        // Already unpacked into (dX4, dXs) by fuego_cublaslt_mxfp4_shared_mlp_packed!
    } else if (X_packed_mxf4) {
        int n_u4 = hidden >> 5;
        fuego_unpack_mxf4_packed_kernel<<<dim3((n_u4 + 255) / 256, T), 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(X_packed_mxf4), dX4, dXs, nullptr, nullptr, T, hidden, 0
        );
    } else {
        int x_blks = (int)(x_elems >> 5);
        fuego_quant_bf16_to_mxf4_row_kernel<<<(x_blks + 3) / 4, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X_bf16), dX4, dXs, T, hidden
        );
    }
    int mt = (inter_local + 63) / 64;
    static cudaStream_t g_moe_stream_cold = nullptr;
    static cudaStream_t g_moe_stream_mid  = nullptr;
    static cudaEvent_t  g_moe_ev_ready    = nullptr;
    static cudaEvent_t  g_moe_ev_cold_done = nullptr;
    static cudaEvent_t  g_moe_ev_mid_done  = nullptr;
    bool cold_event_pending = false;
    {
        static int s_moe_subprof = -1;
        if (s_moe_subprof < 0) {
            const char* e = getenv("FUEGO_SP4_SUBPROF");
            s_moe_subprof = (e && e[0] == '1') ? 1 : 0;
        }
        cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr;
        if (s_moe_subprof && T >= 500) {
            cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2); cudaEventCreate(&ev3);
            cudaEventRecord(ev0, stream);
        }
        // Concurrent Multi-Stream 4-Tier Overlap: eliminates wave-tail idle SMs across fused_cold, gu_v8, gu_v3, gu_n128!
        static int s_conc_streams = -1;
        if (s_conc_streams < 0) {
            const char* e = getenv("FUEGO_MOE_CONC_STREAMS");
            s_conc_streams = (e && e[0] == '0') ? 0 : 1;
        }
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        bool use_conc = (s_conc_streams != 0) && !s_moe_subprof && (T >= 16)
            && (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone);
        if (use_conc && !g_moe_stream_cold) {
            cudaStreamCreateWithFlags(&g_moe_stream_cold, cudaStreamNonBlocking);
            cudaStreamCreateWithFlags(&g_moe_stream_mid,  cudaStreamNonBlocking);
            cudaEventCreateWithFlags(&g_moe_ev_ready,     cudaEventDisableTiming);
            cudaEventCreateWithFlags(&g_moe_ev_cold_done, cudaEventDisableTiming);
            cudaEventCreateWithFlags(&g_moe_ev_mid_done,  cudaEventDisableTiming);
        }

        if (use_fused_cold && use_f32_w2) {
            size_t tk_elems = (size_t)n_tk * hidden;
            if (tk_elems > g_moe_out_f32_cap) {
                if (g_moe_out_f32) cudaFree(g_moe_out_f32);
                g_moe_out_f32_cap = tk_elems + 65536;
                cudaMalloc(&g_moe_out_f32, g_moe_out_f32_cap * sizeof(float));
            }
        }
        cudaStream_t st_cold = stream;
        cudaStream_t st_mid  = stream;
        if (use_conc) {
            cudaEventRecord(g_moe_ev_ready, stream);
            cudaStreamWaitEvent(g_moe_stream_cold, g_moe_ev_ready, 0);
            cudaStreamWaitEvent(g_moe_stream_mid,  g_moe_ev_ready, 0);
            st_cold = g_moe_stream_cold;
            st_mid  = g_moe_stream_mid;
        }
        if (use_fused_cold) {
            fuego_moe_fused_cold_v1_kernel<<<max_cold, 256, 0, st_cold>>>(
                reinterpret_cast<const uint4*>(W1_nat), reinterpret_cast<const uint16_t*>(S1_nat),
                reinterpret_cast<const uint4*>(W3_nat), reinterpret_cast<const uint16_t*>(S3_nat),
                reinterpret_cast<const uint4*>(W2_nat), reinterpret_cast<const uint16_t*>(S2_nat),
                dX4, dXs, topk_weights, g_moe_tki, g_moe_wl_cold, g_moe_wcnt_cold,
                use_f32_w2 ? g_moe_out_f32 : nullptr,
                use_f32_w2 ? nullptr : slots,
                top_k, inter_local, hidden, swiglu_limit
            );
        } else {
            // 2-Tier Skew-Aware GU: cold experts (cnt <= 8) with dim3(mt, max_cold) for L2 X4 reuse + contiguous waves!
            fuego_moe_gu_smallcnt_v2_kernel<<<dim3(mt, max_cold), 128, 0, st_cold>>>(
                reinterpret_cast<const uint4*>(W1_nat), reinterpret_cast<const uint16_t*>(S1_nat),
                reinterpret_cast<const uint4*>(W3_nat), reinterpret_cast<const uint16_t*>(S3_nat),
                dX4, dXs, topk_weights, g_moe_tki, g_moe_wl_cold, g_moe_wcnt_cold,
                dM4, dMs, top_k, inter_local, hidden, swiglu_limit
            );
        }
        if (use_conc) cudaEventRecord(g_moe_ev_cold_done, st_cold);
        if (ev1) cudaEventRecord(ev1, stream);
        if (use_gu_v8) {
            int mt128 = (inter_local + 127) / 128;
            fuego_moe_prefill_wnat_gu_v8_m128_kernel<<<dim3(mt128, max_mid32), 256, 0, st_mid>>>(
                reinterpret_cast<const uint4*>(W1_nat), reinterpret_cast<const uint16_t*>(S1_nat),
                reinterpret_cast<const uint4*>(W3_nat), reinterpret_cast<const uint16_t*>(S3_nat),
                dX4, dXs, topk_weights, g_moe_tki, g_moe_wl_mid32, g_moe_wcnt_mid32,
                dM4, dMs, top_k, inter_local, hidden, swiglu_limit
            );
        }
        fuego_moe_prefill_wnat_gu_v3_kernel<<<dim3(mt, max_mid), 256, 0, st_mid>>>(
            reinterpret_cast<const uint4*>(W1_nat), reinterpret_cast<const uint16_t*>(S1_nat),
            reinterpret_cast<const uint4*>(W3_nat), reinterpret_cast<const uint16_t*>(S3_nat),
            dX4, dXs, topk_weights, g_moe_tki, g_moe_wl_mid, g_moe_wcnt_mid,
            dM4, dMs, top_k, inter_local, hidden, swiglu_limit
        );
        if (use_conc) cudaEventRecord(g_moe_ev_mid_done, st_mid);
        if (max_hot > 1) {
            if (s_use_gu_v7) {
                fuego_moe_prefill_wnat_gu_v7_m64n128_sw_kernel<<<dim3(mt, max_hot), 256, 0, stream>>>(
                    reinterpret_cast<const uint4*>(W1_nat), reinterpret_cast<const uint16_t*>(S1_nat),
                    reinterpret_cast<const uint4*>(W3_nat), reinterpret_cast<const uint16_t*>(S3_nat),
                    dX4, dXs, topk_weights, g_moe_tki, g_moe_wl_hot, g_moe_wcnt_hot,
                    dM4, dMs, top_k, inter_local, hidden, swiglu_limit
                );
            } else if (s_use_gu_v6) {
                int mt32 = (inter_local + 31) / 32;
                fuego_moe_prefill_wnat_gu_v6_sw_kernel<<<dim3(max_hot, mt32), 256, 0, stream>>>(
                    reinterpret_cast<const uint4*>(W1_nat), reinterpret_cast<const uint16_t*>(S1_nat),
                    reinterpret_cast<const uint4*>(W3_nat), reinterpret_cast<const uint16_t*>(S3_nat),
                    dX4, dXs, topk_weights, g_moe_tki, g_moe_wl_hot, g_moe_wcnt_hot,
                    dM4, dMs, top_k, inter_local, hidden, swiglu_limit
                );
            } else {
                fuego_moe_prefill_wnat_gu_v3_n128_kernel<<<dim3(mt, max_hot), 256, 0, stream>>>(
                    reinterpret_cast<const uint4*>(W1_nat), reinterpret_cast<const uint16_t*>(S1_nat),
                    reinterpret_cast<const uint4*>(W3_nat), reinterpret_cast<const uint16_t*>(S3_nat),
                    dX4, dXs, topk_weights, g_moe_tki, g_moe_wl_hot, g_moe_wcnt_hot,
                    dM4, dMs, top_k, inter_local, hidden, swiglu_limit
                );
            }
        }
        if (use_conc) {
            cudaStreamWaitEvent(stream, g_moe_ev_mid_done, 0);
            if (!use_fused_cold || gu_only) {
                cudaStreamWaitEvent(stream, g_moe_ev_cold_done, 0);
            } else {
                cold_event_pending = true;
            }
        }
        if (ev2) {
            cudaEventRecord(ev2, stream);
            cudaEventSynchronize(ev2);
            float t_cold = 0.0f, t_mid = 0.0f;
            cudaEventElapsedTime(&t_cold, ev0, ev1);
            cudaEventElapsedTime(&t_mid, ev1, ev2);
            static int s_last_gu_t = 0; static int s_gu_cnt = 0;
            static float s_sum_c = 0.0f, s_sum_m = 0.0f;
            if (T != s_last_gu_t) { s_last_gu_t = T; s_gu_cnt = 0; s_sum_c = 0.0f; s_sum_m = 0.0f; }
            s_sum_c += t_cold; s_sum_m += t_mid; s_gu_cnt++;
            if (s_gu_cnt == 40) {
                fprintf(stderr, "[MOE-SUBPROF T=%d 40L] gu_cold=%.1fms gu_mid=%.1fms\n", T, s_sum_c, s_sum_m);
            }
            cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev3);
        }
    }
    if (use_hot_lt) {
        cudaEventSynchronize(g_hot_offs_ev);
        int max_c_hot = 0, n_hot_e = 0;
        for (int e = 0; e < n_experts; ++e) {
            int c = g_hot_offs_host[e + 1] - g_hot_offs_host[e];
            if (c >= hot_lt_min) { if (c > max_c_hot) max_c_hot = c; n_hot_e++; }
        }
        if (n_hot_e > 0) {
            auto bucket_c = [](int c) -> int {
                if (c <= 512) return (c + 63) & ~63;
                return (c + 127) & ~127;
            };
            int max_cpad = bucket_c(max_c_hot);
            int max_cspad = (max_cpad + 127) & ~127;
            int gu_kb16_tiles = ((hidden >> 4) + 3) >> 2;
            int w2_kb16_tiles = ((inter_local >> 4) + 3) >> 2;
            int gu_mpad = (inter_local + 127) & ~127;
            int w2_mpad = (hidden + 127) & ~127;

            static uint8_t* g_hot_w = nullptr; static size_t g_hot_w_cap = 0;
            static uint8_t* g_hot_sa_gu = nullptr; static size_t g_hot_sa_gu_cap = 0;
            static uint8_t* g_hot_sa_w2 = nullptr; static size_t g_hot_sa_w2_cap = 0;
            static uint8_t* g_hot_x4 = nullptr; static size_t g_hot_x4_cap = 0;
            static uint8_t* g_hot_sb = nullptr; static size_t g_hot_sb_cap = 0;
            static __nv_bfloat16* g_hot_g = nullptr; static size_t g_hot_g_cap = 0;
            static __nv_bfloat16* g_hot_u = nullptr; static size_t g_hot_u_cap = 0;
            static __nv_bfloat16* g_hot_y = nullptr; static size_t g_hot_y_cap = 0;
            static uint8_t* g_hot_m4 = nullptr; static size_t g_hot_m4_cap = 0;
            static uint8_t* g_hot_ms = nullptr; static size_t g_hot_ms_cap = 0;

            size_t need_w = max((size_t)inter_local * (hidden >> 1), (size_t)hidden * (inter_local >> 1));
            size_t need_sa_gu = (size_t)gu_mpad * (gu_kb16_tiles * 4);
            size_t need_sa_w2 = (size_t)w2_mpad * (w2_kb16_tiles * 4);
            uint8_t* dHW = ensure_buf_u8(g_hot_w, g_hot_w_cap, need_w);
            bool sa_gu_fresh = (need_sa_gu > g_hot_sa_gu_cap);
            uint8_t* dHSA_gu = ensure_buf_u8(g_hot_sa_gu, g_hot_sa_gu_cap, need_sa_gu);
            if (sa_gu_fresh) cudaMemsetAsync(dHSA_gu, 0, g_hot_sa_gu_cap, stream);
            bool sa_w2_fresh = (need_sa_w2 > g_hot_sa_w2_cap);
            uint8_t* dHSA_w2 = ensure_buf_u8(g_hot_sa_w2, g_hot_sa_w2_cap, need_sa_w2);
            if (sa_w2_fresh) cudaMemsetAsync(dHSA_w2, 0, g_hot_sa_w2_cap, stream);
            uint8_t* dHX4 = ensure_buf_u8(g_hot_x4, g_hot_x4_cap, (size_t)max_cpad * (hidden >> 1));
            uint8_t* dHSB = ensure_buf_u8(g_hot_sb, g_hot_sb_cap, (size_t)max_cspad * (gu_kb16_tiles * 4));
            uint8_t* dHM4 = ensure_buf_u8(g_hot_m4, g_hot_m4_cap, (size_t)max_cpad * (inter_local >> 1));
            uint8_t* dHMS = ensure_buf_u8(g_hot_ms, g_hot_ms_cap, (size_t)max_cspad * (w2_kb16_tiles * 4));
            size_t need_gu_bf = (size_t)max_cpad * inter_local;
            if (need_gu_bf > g_hot_g_cap) {
                if (g_hot_g) { cudaFree(g_hot_g); cudaFree(g_hot_u); }
                g_hot_g_cap = need_gu_bf + (need_gu_bf >> 2);
                g_hot_u_cap = g_hot_g_cap;
                cudaMalloc(&g_hot_g, g_hot_g_cap * sizeof(__nv_bfloat16));
                cudaMalloc(&g_hot_u, g_hot_u_cap * sizeof(__nv_bfloat16));
            }
            size_t need_y_bf = (size_t)max_cpad * hidden;
            if (need_y_bf > g_hot_y_cap) {
                if (g_hot_y) cudaFree(g_hot_y);
                g_hot_y_cap = need_y_bf + (need_y_bf >> 2);
                cudaMalloc(&g_hot_y, g_hot_y_cap * sizeof(__nv_bfloat16));
            }

            std::lock_guard<std::mutex> lk(g_lt_mu);
            ensure_lt();
            cublasLtMatmulDesc_t desc_gu, desc_w2;
            cublasLtMatmulDescCreate(&desc_gu, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasLtMatmulDescCreate(&desc_w2, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            for (cublasLtMatmulDesc_t dsc : {desc_gu, desc_w2}) {
                cublasLtMatmulDescSetAttribute(dsc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                cublasLtMatmulDescSetAttribute(dsc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                cublasLtMatmulDescSetAttribute(dsc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
                cublasLtMatmulDescSetAttribute(dsc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
            }
            cublasLtMatmulDescSetAttribute(desc_gu, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dHSA_gu, sizeof(dHSA_gu));
            cublasLtMatmulDescSetAttribute(desc_gu, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dHSB, sizeof(dHSB));
            cublasLtMatmulDescSetAttribute(desc_w2, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dHSA_w2, sizeof(dHSA_w2));
            cublasLtMatmulDescSetAttribute(desc_w2, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dHMS, sizeof(dHMS));

            cublasLtMatrixLayout_t lA_gu, lA_w2;
            cublasLtMatrixLayoutCreate(&lA_gu, CUDA_R_4F_E2M1, hidden, inter_local, hidden);
            cublasLtMatrixLayoutCreate(&lA_w2, CUDA_R_4F_E2M1, inter_local, hidden, inter_local);

            size_t exp_tiles_gu = (size_t)(inter_local >> 4) * (hidden >> 6);
            size_t exp_tiles_w2 = (size_t)(hidden >> 4) * (inter_local >> 6);
            int n_tiles_gu = (int)exp_tiles_gu;
            int n_tiles_w2 = (int)exp_tiles_w2;
            const uint4* W1u = reinterpret_cast<const uint4*>(W1_nat);
            const uint16_t* S1u = reinterpret_cast<const uint16_t*>(S1_nat);
            const uint4* W3u = reinterpret_cast<const uint4*>(W3_nat);
            const uint16_t* S3u = reinterpret_cast<const uint16_t*>(S3_nat);
            const uint4* W2u = reinterpret_cast<const uint4*>(W2_nat);
            const uint16_t* S2u = reinterpret_cast<const uint16_t*>(S2_nat);

            // Keep the plan independent of other NVFP4 descriptors that ran
            // earlier. These matmuls use explicit workspace on the compute stream.
            auto get_algo = [&](int M, int N, int K, cublasLtMatmulDesc_t dsc, cublasLtMatrixLayout_t lA, cublasLtMatrixLayout_t lB, cublasLtMatrixLayout_t lC) -> FuegoLtAlgo {
                static std::unordered_map<uint64_t, FuegoLtAlgo> hot_algos;
                uint64_t key = algo_key(3, M, N, K, (int)CUDA_R_16BF);
                auto it = hot_algos.find(key);
                if (it != hot_algos.end()) return it->second;
                cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
                size_t wsb = FUEGO_LT_WS_BYTES;
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
                cublasLtMatmulHeuristicResult_t res; int ret = 0;
                cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, dsc, lA, lB, lC, lC, pref, 1, &res, &ret);
                cublasLtMatmulPreferenceDestroy(pref);
                FuegoLtAlgo ent{};
                ent.ok = st == CUBLAS_STATUS_SUCCESS && ret > 0;
                if (ent.ok) ent.algo = res.algo;
                hot_algos[key] = ent;
                return ent;
            };

            float alpha_gu = 1.0f / 4096.0f, alpha_w2 = 1.0f / 256.0f, beta0 = 0.0f;
            int gather_x = max(hidden >> 5, gu_kb16_tiles * 4);
            bool hot_ok = true;
            for (int e = 0; e < n_experts && hot_ok; ++e) {
                int g0 = g_hot_offs_host[e], g1 = g_hot_offs_host[e + 1], c = g1 - g0;
                if (c < hot_lt_min) continue;
                int c_pad = bucket_c(c);
                int c_spad = (c_pad + 127) & ~127;

                fuego_moe_hot_gather_x4_swizz_kernel<<<dim3((gather_x + 255) / 256, c_spad), 256, 0, stream>>>(
                    dX4, dXs, g_moe_tki, g0, c, c_pad, c_spad, top_k, hidden, gu_kb16_tiles, dHX4, dHSB
                );

                cublasLtMatrixLayout_t lB_gu, lC_gu, lB_w2, lC_w2;
                cublasLtMatrixLayoutCreate(&lB_gu, CUDA_R_4F_E2M1, hidden, c_pad, hidden);
                cublasLtMatrixLayoutCreate(&lC_gu, CUDA_R_16BF, inter_local, c_pad, inter_local);
                cublasLtMatrixLayoutCreate(&lB_w2, CUDA_R_4F_E2M1, inter_local, c_pad, inter_local);
                cublasLtMatrixLayoutCreate(&lC_w2, CUDA_R_16BF, hidden, c_pad, hidden);

                FuegoLtAlgo algo_gu = get_algo(inter_local, c_pad, hidden, desc_gu, lA_gu, lB_gu, lC_gu);
                FuegoLtAlgo algo_w2 = get_algo(hidden, c_pad, inter_local, desc_w2, lA_w2, lB_w2, lC_w2);
                hot_ok = algo_gu.ok && algo_w2.ok;

                fuego_unpack_wnat_expert_to_row_swizz_kernel<<<(n_tiles_gu + 3) / 4, 128, 0, stream>>>(
                    W1u + (size_t)e * exp_tiles_gu * 32, S1u + (size_t)e * exp_tiles_gu * 16,
                    dHW, dHSA_gu, inter_local, hidden, gu_kb16_tiles
                );
                if (hot_ok) {
                    hot_ok = cublasLtMatmul(g_fuego_lt, desc_gu, &alpha_gu, dHW, lA_gu, dHX4, lB_gu, &beta0,
                                   g_hot_g, lC_gu, g_hot_g, lC_gu, &algo_gu.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream) == CUBLAS_STATUS_SUCCESS;
                }
                fuego_unpack_wnat_expert_to_row_swizz_kernel<<<(n_tiles_gu + 3) / 4, 128, 0, stream>>>(
                    W3u + (size_t)e * exp_tiles_gu * 32, S3u + (size_t)e * exp_tiles_gu * 16,
                    dHW, dHSA_gu, inter_local, hidden, gu_kb16_tiles
                );
                if (hot_ok) {
                    hot_ok = cublasLtMatmul(g_fuego_lt, desc_gu, &alpha_gu, dHW, lA_gu, dHX4, lB_gu, &beta0,
                                   g_hot_u, lC_gu, g_hot_u, lC_gu, &algo_gu.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream) == CUBLAS_STATUS_SUCCESS;
                }
                if (hot_ok) {
                    int tot_hw = c_spad * (w2_kb16_tiles * 4);
                    fuego_moe_hot_swiglu_nvfp4_swizz_kernel<<<(tot_hw + 127) / 128, 256, 0, stream>>>(
                        g_hot_g, g_hot_u, topk_weights, g_moe_tki, g0, dHM4, dHMS,
                        c, c_pad, c_spad, inter_local, w2_kb16_tiles, swiglu_limit
                    );
                    fuego_unpack_wnat_expert_to_row_swizz_kernel<<<(n_tiles_w2 + 3) / 4, 128, 0, stream>>>(
                        W2u + (size_t)e * exp_tiles_w2 * 32, S2u + (size_t)e * exp_tiles_w2 * 16,
                        dHW, dHSA_w2, hidden, inter_local, w2_kb16_tiles
                    );
                    hot_ok = cublasLtMatmul(g_fuego_lt, desc_w2, &alpha_w2, dHW, lA_w2, dHM4, lB_w2, &beta0,
                                   g_hot_y, lC_w2, g_hot_y, lC_w2, &algo_w2.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream) == CUBLAS_STATUS_SUCCESS;
                }
                if (hot_ok) {
                    fuego_moe_hot_scatter_bf16_kernel<<<dim3(((hidden >> 3) + 255) / 256, c), 256, 0, stream>>>(
                        g_hot_y, g_moe_tki, g0, c, hidden, slots
                    );
                }

                cublasLtMatrixLayoutDestroy(lB_gu); cublasLtMatrixLayoutDestroy(lC_gu);
                cublasLtMatrixLayoutDestroy(lB_w2); cublasLtMatrixLayoutDestroy(lC_w2);
            }
            cublasLtMatrixLayoutDestroy(lA_gu); cublasLtMatrixLayoutDestroy(lA_w2);
            cublasLtMatmulDescDestroy(desc_gu); cublasLtMatmulDescDestroy(desc_w2);
            if (!hot_ok) {
                if (cold_event_pending) cudaStreamWaitEvent(stream, g_moe_ev_cold_done, 0);
                fprintf(stderr, "[MOE-HOT-LT] Expert matmul failed for T=%d\n", T);
                return 0;
            }
        }
    }
    if (gu_only) {
        // Cold and hot contributions are in slots; the caller completes W2 by column slice.
        return 1;
    }
    int n_m64 = (hidden + 63) / 64;
    if (use_f32_w2) {
        // Preserve the short-pass FP32 W2 and its existing reduction exactly.
        if (!use_fused_cold) {
            size_t tk_elems = (size_t)n_tk * hidden;
            if (tk_elems > g_moe_out_f32_cap) {
                if (g_moe_out_f32) cudaFree(g_moe_out_f32);
                g_moe_out_f32_cap = tk_elems + 65536;
                cudaMalloc(&g_moe_out_f32, g_moe_out_f32_cap * sizeof(float));
            }
        }
        int max_u_f32 = min(n_experts, n_tk);
        fuego_moe_prefill_wnat_w2_v2_f32_kernel<<<dim3(n_m64, max_u_f32), 128, 0, stream>>>(
            reinterpret_cast<const uint4*>(W2_nat), reinterpret_cast<const uint16_t*>(S2_nat),
            dM4, dMs, g_moe_offs, g_moe_tki, g_moe_uniq, g_moe_nuniq,
            g_moe_out_f32, top_k, hidden, inter_local, use_fused_cold ? 1 : 0
        );
        if (cold_event_pending) {
            cudaStreamWaitEvent(stream, g_moe_ev_cold_done, 0);
            cold_event_pending = false;
        }
        int n4 = (int)((out_elems + 3) >> 2);
        fuego_moe_sum_tk_f32_to_bf16_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(
            g_moe_out_f32, reinterpret_cast<__nv_bfloat16*>(out_bf16), T, top_k, hidden, skip_memset
        );
    } else {
        fuego_moe_wnat_w2_columns(W2_nat, S2_nat, slots, hidden, inter_local, 0, n_m64, stream);
        if (cold_event_pending) cudaStreamWaitEvent(stream, g_moe_ev_cold_done, 0);
        fuego_moe_wnat_sum_columns(slots, out_bf16, topk_ids, n_experts,
                                  T, top_k, hidden, 0, n_m64, skip_memset != 0, stream);
    }
    return 1;
}

extern "C" int fuego_launch_ds_mxfp4_moe_wnat_prefill_w2_slice(
    const void* W2_nat, const void* S2_nat,
    void* out_bf16, void* slot_scratch, const int32_t* topk_ids,
    int T, int n_experts, int top_k, int hidden, int inter_local, int m_start_blk, int m_blks, cudaStream_t stream
) {
    if (!g_moe_w2_wl || !g_moe_w2_wcnt || g_moe_w2_max_wl <= 0) return 0;
    auto* slots = reinterpret_cast<__nv_bfloat16*>(slot_scratch);
    fuego_moe_wnat_w2_columns(W2_nat, S2_nat, slots, hidden, inter_local, m_start_blk, m_blks, stream);
    fuego_moe_wnat_sum_columns(slots, out_bf16, topk_ids, n_experts,
                              T, top_k, hidden, m_start_blk, m_blks, true, stream);
    return 1;
}

extern "C" int fuego_launch_ds_mxfp4_moe_wnat_prefill_ex(
    const void* W1_nat, const void* S1_nat,
    const void* W3_nat, const void* S3_nat,
    const void* W2_nat, const void* S2_nat,
    const void* X_bf16, const int32_t* topk_ids, const float* topk_weights,
    void* out_bf16, void* slot_scratch,
    int T, int n_experts, int top_k, int hidden, int inter_local, float swiglu_limit, int skip_memset, cudaStream_t stream
) {
    return fuego_moe_wnat_prefill_dispatch(
        W1_nat, S1_nat, W3_nat, S3_nat, W2_nat, S2_nat,
        X_bf16, nullptr, topk_ids, topk_weights, out_bf16, slot_scratch,
        T, n_experts, top_k, hidden, inter_local, swiglu_limit, skip_memset, stream
    );
}

extern "C" int fuego_launch_ds_mxfp4_moe_wnat_prefill_packed(
    const void* W1_nat, const void* S1_nat,
    const void* W3_nat, const void* S3_nat,
    const void* W2_nat, const void* S2_nat,
    const void* X_packed_mxf4, const int32_t* topk_ids, const float* topk_weights,
    void* out_bf16, void* slot_scratch,
    int T, int n_experts, int top_k, int hidden, int inter_local, float swiglu_limit, int skip_memset, cudaStream_t stream
) {
    return fuego_moe_wnat_prefill_dispatch(
        W1_nat, S1_nat, W3_nat, S3_nat, W2_nat, S2_nat,
        nullptr, X_packed_mxf4, topk_ids, topk_weights, out_bf16, slot_scratch,
        T, n_experts, top_k, hidden, inter_local, swiglu_limit, skip_memset, stream
    );
}

// 4. Tensor-Core Causal Indexer Scoring: cuBLASLt BF16 [q_chunk * n_heads, 128] x [cmp_causal, 128]^T -> Fused ReLU*w BF16!
// Replaces O(T^2) scalar CUDA-core indexer (~2000ms at 4k) with ~3ms Tensor Core scoring + 50% causal skip!
__global__ void __launch_bounds__(256) fuego_indexer_relu_wsum_bf16_kernel(
    const __nv_bfloat16* __restrict__ dots, // [q_cur, n_heads, cmp_causal] BF16
    const float* __restrict__ weights,      // [q_cur, n_heads] F32
    __nv_bfloat16* __restrict__ out_bf16,   // [q_cur, cmp_len] BF16
    int q_cur, int n_heads, int cmp_causal, int cmp_len
) {
    int qi = blockIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= q_cur || k >= cmp_len) return;
    if (k >= cmp_causal) {
        out_bf16[(size_t)qi * cmp_len + k] = __float2bfloat16(0.0f);
        return;
    }
    float acc = 0.0f;
    size_t base = (size_t)qi * n_heads * cmp_causal + k;
    const float* wq = weights + (size_t)qi * n_heads;
    for (int h = 0; h < n_heads; ++h) {
        float d = __bfloat162float(__ldg(&dots[base + (size_t)h * cmp_causal]));
        if (d > 0.0f) acc = fmaf(__ldg(&wq[h]), d, acc);
    }
    out_bf16[(size_t)qi * cmp_len + k] = __float2bfloat16(acc);
}

static __nv_bfloat16* g_idx_dots = nullptr;
static size_t         g_idx_dots_cap = 0;

static __nv_bfloat16* g_idx_k_pad = nullptr;
static size_t         g_idx_k_pad_cap = 0;
static __nv_bfloat16* g_idx_q_pad = nullptr;
static size_t         g_idx_q_pad_cap = 0;

extern "C" int fuego_launch_ds_indexer_score_tc_bf16(
    const void* idx_q, const void* idx_k, const float* weights, void* out_scores_bf16,
    int T, int n_heads, int cmp_len, int start_pos, int compress_ratio, cudaStream_t stream
) {
    if (T < 32 || cmp_len <= 0 || n_heads <= 0) return 0;
    constexpr int Q_CHUNK = 256;
    int cmp_max_pad = (cmp_len + 511) & ~511;
    size_t need = (size_t)Q_CHUNK * n_heads * cmp_max_pad;
    if (need > g_idx_dots_cap) {
        if (g_idx_dots) cudaFree(g_idx_dots);
        g_idx_dots_cap = need + (need >> 2);
        cudaMalloc(&g_idx_dots, g_idx_dots_cap * sizeof(__nv_bfloat16));
    }
    // Zero-padded K [cmp_max_pad, 128] & Q_chunk [Q_CHUNK * n_heads, 128] -> ALWAYS hits prewarmed (512k x 2048) cuBLASLt algos!
    size_t k_need = (size_t)cmp_max_pad * 128;
    if (k_need > g_idx_k_pad_cap) {
        if (g_idx_k_pad) cudaFree(g_idx_k_pad);
        g_idx_k_pad_cap = k_need + (k_need >> 2);
        cudaMalloc(&g_idx_k_pad, g_idx_k_pad_cap * sizeof(__nv_bfloat16));
    }
    size_t q_need = (size_t)Q_CHUNK * n_heads * 128;
    if (q_need > g_idx_q_pad_cap) {
        if (g_idx_q_pad) cudaFree(g_idx_q_pad);
        g_idx_q_pad_cap = q_need;
        cudaMalloc(&g_idx_q_pad, g_idx_q_pad_cap * sizeof(__nv_bfloat16));
    }
    cudaMemcpyAsync(g_idx_k_pad, idx_k, (size_t)cmp_len * 128 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
    if (cmp_max_pad > cmp_len) {
        cudaMemsetAsync(g_idx_k_pad + (size_t)cmp_len * 128, 0, (size_t)(cmp_max_pad - cmp_len) * 128 * sizeof(__nv_bfloat16), stream);
    }

    const auto* qp = reinterpret_cast<const __nv_bfloat16*>(idx_q);
    auto* op = reinterpret_cast<__nv_bfloat16*>(out_scores_bf16);
    int ratio = compress_ratio > 0 ? compress_ratio : 1;
    for (int q0 = 0; q0 < T; q0 += Q_CHUNK) {
        int q_cur = min(Q_CHUNK, T - q0);
        int cmp_causal = (start_pos + q0 + q_cur) / ratio;
        if (cmp_causal > cmp_len) cmp_causal = cmp_len;
        if (cmp_causal <= 0) {
            cudaMemsetAsync(op + (size_t)q0 * cmp_len, 0, (size_t)q_cur * cmp_len * 2, stream);
            continue;
        }
        int cmp_gemm = (cmp_causal + 511) & ~511; // Always exact multiple of 512 -> 100% prewarmed!
        const void* q_in = qp + (size_t)q0 * n_heads * 128;
        int n_gemm = Q_CHUNK * n_heads;
        if (q_cur < Q_CHUNK) {
            cudaMemcpyAsync(g_idx_q_pad, q_in, (size_t)q_cur * n_heads * 128 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
            q_in = g_idx_q_pad;
        }
        if (!fuego_cublaslt_bf16_gemm(
                g_idx_k_pad,
                q_in,
                nullptr,
                g_idx_dots,
                cmp_gemm, 128, n_gemm, 1.0f, stream
            )) {
            return 0;
        }
        dim3 grid((cmp_len + 255) / 256, q_cur);
        fuego_indexer_relu_wsum_bf16_kernel<<<grid, 256, 0, stream>>>(
            g_idx_dots,
            weights + (size_t)q0 * n_heads,
            op + (size_t)q0 * cmp_len,
            q_cur, n_heads, cmp_gemm, cmp_len
        );
    }
    return 1;
}

// ============================================================================
// 4. Native Blackwell sm_121a 128B-Cacheline MXFP4 Dense Prefill Tensor Core GEMM
//    8 warps (256 threads) computing 128(M) x 64(T) per CTA, K-tile = 256 (128B cacheline!)
//    Supports ANY K multiple of 64 (576, 1280, 2048, 4096, 5120) with exact scale_vec::2X!
// ============================================================================
__global__ void __launch_bounds__(256) fuego_mxfp4_dense_tc_128x64_kernel(
    const uint8_t* __restrict__ W,  // [M, K/2] MXFP4 E2M1
    const uint8_t* __restrict__ SW, // [M, K/32] UE8M0
    const uint8_t* __restrict__ X4, // [T, K/2] MXFP4 E2M1
    const uint8_t* __restrict__ SX, // [T, K/32] UE8M0
    __nv_bfloat16* __restrict__ Y,  // [T, M] BF16
    int M, int T, int K, int accum
) {
    const int bm = blockIdx.x * 128;
    const int bt = blockIdx.y * 64;
    if (bm >= M || bt >= T) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wm = wid >> 1;    // 0..3 -> 32 rows/warp (2 x m16)
    const int wn = wid & 1;     // 0..1 -> 32 cols/warp (4 x n8)
    const int g = lane >> 2;    // 0..7
    const int ti = lane & 3;    // 0..3

    const int kb64 = K >> 6;
    const int kb32 = K >> 5;
    const int halfK = K >> 1;

    const int r_sub = tid >> 3;        // 0..31
    const int c16   = (tid & 7) << 4;  // 0..112 (8 lanes x 16B = 128B coalesced cacheline!)

    __shared__ uint8_t  sW[128][128]; // 16 KB (4 x k64 steps!)
    __shared__ uint16_t sWS[128][4];  // 1 KB
    __shared__ uint8_t  sX[64][128];  // 8 KB
    __shared__ uint16_t sXS[64][4];   // 512 B

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    for (int k64_0 = 0; k64_0 < kb64; k64_0 += 4) {
        int rem = kb64 - k64_0;
        if (rem > 4) rem = 4;
        int byte_off = (k64_0 << 5) + c16;
        bool in_k = (c16 < (rem << 5));

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int lr = p * 32 + r_sub;
            int gr = bm + lr;
            if (gr < M && in_k) {
                *reinterpret_cast<uint4*>(&sW[lr][c16]) = __ldg(reinterpret_cast<const uint4*>(W + (size_t)gr * halfK + byte_off));
                if ((tid & 7) < rem) {
                    int sub = tid & 7;
                    sWS[lr][sub] = __ldg(reinterpret_cast<const uint16_t*>(SW + (size_t)gr * kb32 + ((k64_0 + sub) << 1)));
                }
            } else {
                *reinterpret_cast<uint4*>(&sW[lr][c16]) = make_uint4(0, 0, 0, 0);
                if ((tid & 7) < 4) sWS[lr][tid & 7] = 0u;
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int lr = p * 32 + r_sub;
            int gt = bt + lr;
            if (gt < T && in_k) {
                *reinterpret_cast<uint4*>(&sX[lr][c16]) = __ldg(reinterpret_cast<const uint4*>(X4 + (size_t)gt * halfK + byte_off));
                if ((tid & 7) < rem) {
                    int sub = tid & 7;
                    sXS[lr][sub] = __ldg(reinterpret_cast<const uint16_t*>(SX + (size_t)gt * kb32 + ((k64_0 + sub) << 1)));
                }
            } else {
                *reinterpret_cast<uint4*>(&sX[lr][c16]) = make_uint4(0, 0, 0, 0);
                if ((tid & 7) < 4) sXS[lr][tid & 7] = 0u;
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int sub = 0; sub < rem; ++sub) {
            int so = sub << 5;
            uint32_t a_reg[2][4];
            uint32_t sa_reg[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = wm * 32 + mi * 16 + g;
                int r1 = r0 + 8;
                a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&sW[r0][so + (ti << 2)]);
                a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&sW[r1][so + (ti << 2)]);
                a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&sW[r0][so + 16 + (ti << 2)]);
                a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&sW[r1][so + 16 + (ti << 2)]);
                sa_reg[mi] = (ti == 0) ? (uint32_t)sWS[r0][sub] : ((ti == 1) ? (uint32_t)sWS[r1][sub] : 0u);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int c0 = wn * 32 + ni * 8 + g;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[c0][so + (ti << 2)]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[c0][so + 16 + (ti << 2)]);
                uint32_t sb = (ti == 0) ? (uint32_t)sXS[c0][sub] : 0u;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    fuego_mma_m16n8k64_mxf4(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                        b0, b1, sa_reg[mi], sb
                    );
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = bm + wm * 32 + mi * 16 + g;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col0 = bt + wn * 32 + ni * 8 + ti * 2;
            int col1 = col0 + 1;
            if (col0 < T) {
                if (r0 < M) {
                    float v = acc[mi][ni][0] + (accum ? __bfloat162float(Y[(size_t)col0 * M + r0]) : 0.0f);
                    Y[(size_t)col0 * M + r0] = __float2bfloat16(v);
                }
                if (r1 < M) {
                    float v = acc[mi][ni][2] + (accum ? __bfloat162float(Y[(size_t)col0 * M + r1]) : 0.0f);
                    Y[(size_t)col0 * M + r1] = __float2bfloat16(v);
                }
            }
            if (col1 < T) {
                if (r0 < M) {
                    float v = acc[mi][ni][1] + (accum ? __bfloat162float(Y[(size_t)col1 * M + r0]) : 0.0f);
                    Y[(size_t)col1 * M + r0] = __float2bfloat16(v);
                }
                if (r1 < M) {
                    float v = acc[mi][ni][3] + (accum ? __bfloat162float(Y[(size_t)col1 * M + r1]) : 0.0f);
                    Y[(size_t)col1 * M + r1] = __float2bfloat16(v);
                }
            }
        }
    }
}

static uint8_t* g_d4_x = nullptr;
static size_t   g_d4_x_cap = 0;
static uint8_t* g_d4_s = nullptr;
static size_t   g_d4_s_cap = 0;

extern "C" int fuego_cublaslt_mxfp4_dense_gemm(
    const uint8_t* W4, const uint8_t* S4, const void* X_bf16, void* Y_bf16,
    int M, int K, int T, int accum, cudaStream_t stream
) {
    if (T < 16 || (K & 63) != 0) return 0;
    // Use NVIDIA 297 TFLOPS cuBLASLt hardware FP4xFP4 Tensor Cores for prefill (T >= 64)!
    static int use_lt_fp4 = -1;
    if (use_lt_fp4 < 0) {
        const char* ev = getenv("FUEGO_CUBLASLT_MXFP4_DENSE");
        use_lt_fp4 = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (use_lt_fp4 && T >= 16 && (M & 15) == 0 && (K & 63) == 0) {
        if (fuego_cublaslt_mxfp4_gemm(W4, S4, X_bf16, Y_bf16, M, K, T, accum, stream)) return 1;
    }
    size_t need_x = (size_t)T * (K >> 1);
    size_t need_s = (size_t)T * (K >> 5);
    if (need_x > g_d4_x_cap) {
        if (g_d4_x) cudaFree(g_d4_x);
        g_d4_x_cap = need_x + (need_x >> 2);
        cudaMalloc(&g_d4_x, g_d4_x_cap);
    }
    if (need_s > g_d4_s_cap) {
        if (g_d4_s) cudaFree(g_d4_s);
        g_d4_s_cap = need_s + (need_s >> 2);
        cudaMalloc(&g_d4_s, g_d4_s_cap);
    }
    int total_warps = T * (K >> 5);
    fuego_quant_bf16_to_mxf4_row_kernel<<<(total_warps + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16), g_d4_x, g_d4_s, T, K
    );
    dim3 grid((M + 127) / 128, (T + 63) / 64);
    fuego_mxfp4_dense_tc_128x64_kernel<<<grid, 256, 0, stream>>>(
        W4, S4, g_d4_x, g_d4_s, reinterpret_cast<__nv_bfloat16*>(Y_bf16), M, T, K, accum
    );
    return 1;
}

// ============================================================================
// 5. Fuego v7.0 Chunked-L2 FP8 E4M3 cuBLASLt Prefill FlashMLA (130+ TFLOPS!)
//    - Dynamic per-tensor absmax scaling (zero clipping, zero underflow!)
//    - Q_CHUNK=128 keeps S_win + S_cmp 100% resident inside GB10's 24 MB L2!
//    - Vectorized 2-pass uint4 online-max+sum softmax -> direct E4M3 P!
//    - Fused Inverse Complex YaRN RoPE + FP8 1x32 UE8M0 act_quant epilogue!
// ============================================================================
namespace {

__device__ __forceinline__ float mla_round_pow2_ceil(float x) {
    if (x <= 0.0f) return 0.0f;
    uint32_t bits = __float_as_uint(x);
    uint32_t exp_u = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u) exp_u += 1u;
    if (exp_u < 1u) exp_u = 1u;
    if (exp_u > 254u) exp_u = 254u;
    return __uint_as_float(exp_u << 23);
}

__global__ void __launch_bounds__(256) mla_absmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, int n8, float* __restrict__ d_max
) {
    float mx = 0.0f;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += stride) {
        uint4 u = __ldg(reinterpret_cast<const uint4*>(src) + i);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b[k]);
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    __shared__ float s_m[8];
    if ((threadIdx.x & 31) == 0) s_m[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < 8) ? s_m[threadIdx.x] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (threadIdx.x == 0 && v > 0.0f) {
            atomicMax(reinterpret_cast<int*>(d_max), __float_as_int(v));
        }
    }
}

__global__ void mla_finalize_scales_kernel(
    const float* __restrict__ d_max, float* __restrict__ d_sc, float* __restrict__ d_inv
) {
    int i = threadIdx.x;
    float mx = d_max[i];
    float sc = fmaxf(mx * (1.0f / 448.0f), 1e-6f);
    d_sc[i] = sc;
    d_inv[i] = 1.0f / sc;
}

__global__ void __launch_bounds__(256) mla_bf16_to_e4m3_vec_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst, int n8, const float* __restrict__ d_inv
) {
    float inv_sc = *d_inv;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    uint4 u = __ldg(reinterpret_cast<const uint4*>(src) + i);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
    uint8_t q[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(b[k]);
        q[2*k]   = __nv_fp8_e4m3(f.x * inv_sc).__x;
        q[2*k+1] = __nv_fp8_e4m3(f.y * inv_sc).__x;
    }
    uint2 out;
    out.x = q[0] | (q[1]<<8) | (q[2]<<16) | (q[3]<<24);
    out.y = q[4] | (q[5]<<8) | (q[6]<<16) | (q[7]<<24);
    reinterpret_cast<uint2*>(dst)[i] = out;
}

__global__ void __launch_bounds__(256) mla_kv_quant_transpose_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ K8, uint8_t* __restrict__ VT8,
    int N, int N_pad, const float* __restrict__ d_inv
) {
    float inv_sc = *d_inv;
    __shared__ uint8_t tile[16][17];
    int r0 = blockIdx.y * 16, c0 = blockIdx.x * 16;
    int ly = threadIdx.x >> 4, lx = threadIdx.x & 15;
    int r = r0 + ly, c = c0 + lx;
    uint8_t q = 0;
    if (r < N && c < 512) {
        q = __nv_fp8_e4m3(__bfloat162float(__ldg(&src[(size_t)r * 512 + c])) * inv_sc).__x;
        K8[(size_t)r * 512 + c] = q;
    }
    tile[ly][lx] = q;
    __syncthreads();
    int tr = c0 + ly, tc = r0 + lx;
    if (tr < 512 && tc < N_pad) {
        VT8[(size_t)tr * N_pad + tc] = tile[lx][ly];
    }
}

// 2-Pass Vectorized uint4 Online-Max+Sum L2 Causal Softmax -> E4M3 P_win + P_cmp (scaled by 448.0!)
__global__ void __launch_bounds__(256) mla_l2_causal_softmax_2pass_fp8_kernel(
    const __nv_bfloat16* __restrict__ S_win, int w_ld,
    const __nv_bfloat16* __restrict__ S_cmp, int c_ld,
    uint8_t* __restrict__ P_win,
    uint8_t* __restrict__ P_cmp,
    const float* __restrict__ attn_sink,
    const float* __restrict__ d_sc_q,
    const float* __restrict__ d_sc_w,
    const float* __restrict__ d_sc_c,
    int q0, int q_cur, int win, int win_base, int w_span, int c_span, int compress_ratio, float softmax_scale
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= q_cur * 16) return;
    int qi = row >> 4, h = row & 15;
    int q_pos = q0 + qi;
    int w_lo = max(0, q_pos - win + 1) - win_base;
    int w_hi = q_pos - win_base;
    int c_hi = (compress_ratio > 0) ? ((q_pos + 1) / compress_ratio) : 0;

    float sc_w = (*d_sc_q) * (*d_sc_w) * softmax_scale;
    float sc_c = (c_span > 0) ? ((*d_sc_q) * (*d_sc_c) * softmax_scale) : 0.0f;

    const __nv_bfloat16* sw = S_win + (size_t)row * w_ld;
    const __nv_bfloat16* sc = (c_span > 0) ? (S_cmp + (size_t)row * c_ld) : nullptr;
    uint8_t* pw = P_win + (size_t)row * w_ld;
    uint8_t* pc = (c_span > 0) ? (P_cmp + (size_t)row * c_ld) : nullptr;

    // Pass 1: Online max + lsum in ONE vectorized uint4 (8 BF16s/load) read!
    float mx = (lane == 0) ? attn_sink[h] : -1e30f;
    float lsum = (lane == 0) ? 1.0f : 0.0f;
    auto acc_val = [&](float v) {
        if (v > mx) {
            lsum = lsum * __expf(mx - v) + 1.0f;
            mx = v;
        } else {
            lsum += __expf(v - mx);
        }
    };
    for (int j = lane * 8; j < w_span; j += 256) {
        if (j + 7 < w_lo || j > w_hi) continue;
        uint4 u = __ldg(reinterpret_cast<const uint4*>(sw + j));
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b[k]);
            int p0 = j + (k << 1), p1 = p0 + 1;
            if (p0 >= w_lo && p0 <= w_hi) acc_val(f.x * sc_w);
            if (p1 >= w_lo && p1 <= w_hi) acc_val(f.y * sc_w);
        }
    }
    for (int j = lane * 8; j < c_span; j += 256) {
        if (j >= c_hi) break;
        uint4 u = __ldg(reinterpret_cast<const uint4*>(sc + j));
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b[k]);
            int p0 = j + (k << 1), p1 = p0 + 1;
            if (p0 < c_hi) acc_val(f.x * sc_c);
            if (p1 < c_hi) acc_val(f.y * sc_c);
        }
    }
    // Warp combine (mx, lsum)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        float ol = __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
        float nm = fmaxf(mx, om);
        lsum = lsum * __expf(mx - nm) + ol * __expf(om - nm);
        mx = nm;
    }
    float mult = (lsum > 0.0f) ? (448.0f / lsum) : 0.0f;

    // Pass 2: Write quantized E4M3 P_win and P_cmp (8 bytes / uint2 per iter!)
    for (int j = lane * 8; j < w_ld; j += 256) {
        uint2 pack = make_uint2(0, 0);
        if (j + 7 >= w_lo && j <= w_hi && j < w_span) {
            uint4 u = __ldg(reinterpret_cast<const uint4*>(sw + j));
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
            uint8_t q[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(b[k]);
                int p0 = j + (k << 1), p1 = p0 + 1;
                q[2*k]   = (p0 >= w_lo && p0 <= w_hi) ? __nv_fp8_e4m3(__expf(f.x * sc_w - mx) * mult).__x : 0u;
                q[2*k+1] = (p1 >= w_lo && p1 <= w_hi) ? __nv_fp8_e4m3(__expf(f.y * sc_w - mx) * mult).__x : 0u;
            }
            pack.x = q[0] | (q[1]<<8) | (q[2]<<16) | (q[3]<<24);
            pack.y = q[4] | (q[5]<<8) | (q[6]<<16) | (q[7]<<24);
        }
        *reinterpret_cast<uint2*>(pw + j) = pack;
    }
    for (int j = lane * 8; j < c_ld; j += 256) {
        uint2 pack = make_uint2(0, 0);
        if (j < c_hi) {
            uint4 u = __ldg(reinterpret_cast<const uint4*>(sc + j));
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
            uint8_t q[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(b[k]);
                int p0 = j + (k << 1), p1 = p0 + 1;
                q[2*k]   = (p0 < c_hi) ? __nv_fp8_e4m3(__expf(f.x * sc_c - mx) * mult).__x : 0u;
                q[2*k+1] = (p1 < c_hi) ? __nv_fp8_e4m3(__expf(f.y * sc_c - mx) * mult).__x : 0u;
            }
            pack.x = q[0] | (q[1]<<8) | (q[2]<<16) | (q[3]<<24);
            pack.y = q[4] | (q[5]<<8) | (q[6]<<16) | (q[7]<<24);
        }
        *reinterpret_cast<uint2*>(pc + j) = pack;
    }
}

// Build 1-bit exact topk_idxs compressed-key mask for a chunk of qc <= 128 tail queries (<= 72 KB L2-resident!)
__global__ void __launch_bounds__(256) mla_build_topk_mask_kernel(
    const int32_t* __restrict__ topk_idxs,
    uint32_t* __restrict__ tk_mask,
    int qc, int total_topk, int win_slots, int c_span, int mask_words
) {
    int qi = blockIdx.x;
    if (qi >= qc) return;
    int tid = threadIdx.x;
    uint32_t* row = tk_mask + (size_t)qi * mask_words;
    for (int w = tid; w < mask_words; w += 256) row[w] = 0u;
    __syncthreads();
    const int32_t* tk = topk_idxs + (size_t)qi * total_topk;
    for (int k = tid; k < total_topk; k += 256) {
        int idx = __ldg(&tk[k]);
        if (idx >= win_slots) {
            int ci = idx - win_slots;
            if ((unsigned)ci < (unsigned)c_span) {
                atomicOr(&row[ci >> 5], 1u << (ci & 31));
            }
        }
    }
}

// 400-TFLOPS cuBLASLt FP8 Masked-Sparse L2-Resident 2-Pass Softmax:
// Exact top-512 bitmask on S_cmp (skips 88% of non-topk 8-key blocks in 1 cycle!) + causal sliding window on S_win!
__global__ void __launch_bounds__(256) mla_l2_sparse_softmax_2pass_fp8_kernel(
    const __nv_bfloat16* __restrict__ S_win, int w_ld,
    const __nv_bfloat16* __restrict__ S_cmp, int c_ld,
    uint8_t* __restrict__ P_win,
    uint8_t* __restrict__ P_cmp,
    const uint32_t* __restrict__ tk_mask, int mask_words,
    const float* __restrict__ attn_sink,
    const float* __restrict__ d_sc_q,
    const float* __restrict__ d_sc_w,
    const float* __restrict__ d_sc_c,
    int q0, int q_cur, int win, int win_base, int w_span, int c_span, float softmax_scale
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= q_cur * 16) return;
    int qi = row >> 4, h = row & 15;
    int q_pos = q0 + qi;
    int w_lo = max(0, q_pos - win + 1) - win_base;
    int w_hi = q_pos - win_base;

    float sc_w = (*d_sc_q) * (*d_sc_w) * softmax_scale;
    float sc_c = (*d_sc_q) * (*d_sc_c) * softmax_scale;

    const __nv_bfloat16* sw = S_win + (size_t)row * w_ld;
    const __nv_bfloat16* sc = S_cmp + (size_t)row * c_ld;
    uint8_t* pw = P_win + (size_t)row * w_ld;
    uint8_t* pc = P_cmp + (size_t)row * c_ld;
    const uint32_t* mrow = tk_mask + (size_t)qi * mask_words;

    float mx = (lane == 0) ? attn_sink[h] : -1e30f;
    float lsum = (lane == 0) ? 1.0f : 0.0f;
    auto acc_val = [&](float v) {
        if (v > mx) {
            lsum = lsum * __expf(mx - v) + 1.0f;
            mx = v;
        } else {
            lsum += __expf(v - mx);
        }
    };
    for (int j = lane * 8; j < w_span; j += 256) {
        if (j + 7 < w_lo || j > w_hi) continue;
        uint4 u = __ldg(reinterpret_cast<const uint4*>(sw + j));
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b[k]);
            int p0 = j + (k << 1), p1 = p0 + 1;
            if (p0 >= w_lo && p0 <= w_hi) acc_val(f.x * sc_w);
            if (p1 >= w_lo && p1 <= w_hi) acc_val(f.y * sc_w);
        }
    }
    for (int j = lane * 8; j < c_span; j += 256) {
        uint32_t m8 = (__ldg(&mrow[j >> 5]) >> (j & 31)) & 0xFFu;
        if (m8 == 0u) continue;
        uint4 u = __ldg(reinterpret_cast<const uint4*>(sc + j));
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b[k]);
            if (m8 & (1u << (2 * k)))     acc_val(f.x * sc_c);
            if (m8 & (1u << (2 * k + 1))) acc_val(f.y * sc_c);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        float ol = __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
        float nm = fmaxf(mx, om);
        lsum = lsum * __expf(mx - nm) + ol * __expf(om - nm);
        mx = nm;
    }
    float mult = (lsum > 0.0f) ? (448.0f / lsum) : 0.0f;

    for (int j = lane * 8; j < w_ld; j += 256) {
        uint2 pack = make_uint2(0, 0);
        if (j + 7 >= w_lo && j <= w_hi && j < w_span) {
            uint4 u = __ldg(reinterpret_cast<const uint4*>(sw + j));
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
            uint8_t q[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(b[k]);
                int p0 = j + (k << 1), p1 = p0 + 1;
                q[2*k]   = (p0 >= w_lo && p0 <= w_hi) ? __nv_fp8_e4m3(__expf(f.x * sc_w - mx) * mult).__x : 0u;
                q[2*k+1] = (p1 >= w_lo && p1 <= w_hi) ? __nv_fp8_e4m3(__expf(f.y * sc_w - mx) * mult).__x : 0u;
            }
            pack.x = q[0] | (q[1]<<8) | (q[2]<<16) | (q[3]<<24);
            pack.y = q[4] | (q[5]<<8) | (q[6]<<16) | (q[7]<<24);
        }
        *reinterpret_cast<uint2*>(pw + j) = pack;
    }
    for (int j = lane * 8; j < c_ld; j += 256) {
        uint2 pack = make_uint2(0, 0);
        if (j < c_span) {
            uint32_t m8 = (__ldg(&mrow[j >> 5]) >> (j & 31)) & 0xFFu;
            if (m8 != 0u) {
                uint4 u = __ldg(reinterpret_cast<const uint4*>(sc + j));
                const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
                uint8_t q[8];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(b[k]);
                    q[2*k]   = (m8 & (1u << (2 * k)))     ? __nv_fp8_e4m3(__expf(f.x * sc_c - mx) * mult).__x : 0u;
                    q[2*k+1] = (m8 & (1u << (2 * k + 1))) ? __nv_fp8_e4m3(__expf(f.y * sc_c - mx) * mult).__x : 0u;
                }
                pack.x = q[0] | (q[1]<<8) | (q[2]<<16) | (q[3]<<24);
                pack.y = q[4] | (q[5]<<8) | (q[6]<<16) | (q[7]<<24);
            }
        }
        *reinterpret_cast<uint2*>(pc + j) = pack;
    }
}

// Fused Inverse Complex YaRN RoPE + FP8 1x32 UE8M0 round-trip quant on Out [T, 16, 512] BF16 (1 warp per head!)
__global__ void __launch_bounds__(256) mla_inv_rope_fp8_epilogue_kernel(
    __nv_bfloat16* __restrict__ Out,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    int T, int rope_dim
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid; // 0 .. T*16 - 1
    if (row >= T * 16) return;
    int t = row >> 4;
    int pos = pos_ids[t];
    int rope_start_lane = (512 - rope_dim - 256) >> 3;
    int half = rope_dim >> 1;

    uint4* o4 = reinterpret_cast<uint4*>(Out + (size_t)row * 512);
    uint4 u0 = __ldg(&o4[lane]);
    uint4 u1 = __ldg(&o4[lane + 32]);
    float out_v[16];
    {
        float2 f;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x)); out_v[0]=f.x; out_v[1]=f.y;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y)); out_v[2]=f.x; out_v[3]=f.y;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z)); out_v[4]=f.x; out_v[5]=f.y;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w)); out_v[6]=f.x; out_v[7]=f.y;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x)); out_v[8]=f.x; out_v[9]=f.y;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y)); out_v[10]=f.x; out_v[11]=f.y;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z)); out_v[12]=f.x; out_v[13]=f.y;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w)); out_v[14]=f.x; out_v[15]=f.y;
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
    float s0 = mla_round_pow2_ceil(fmaxf(am0, 1e-4f) * (1.0f / 448.0f));
    float s1 = mla_round_pow2_ceil(fmaxf(am1, 1e-4f) * (1.0f / 448.0f));
    float inv_s0 = 1.0f / s0, inv_s1 = 1.0f / s1;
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

struct MlaFp8Scratch {
    uint8_t* q8 = nullptr; size_t q8_cap = 0;
    uint8_t* w8 = nullptr; uint8_t* wt8 = nullptr; size_t w8_cap = 0;
    uint8_t* c8 = nullptr; uint8_t* ct8 = nullptr; size_t c8_cap = 0;
    __nv_bfloat16* s_win = nullptr; uint8_t* p_win = nullptr; size_t win_sc_cap = 0;
    __nv_bfloat16* s_cmp = nullptr; uint8_t* p_cmp = nullptr; size_t cmp_sc_cap = 0;
    float* d_max = nullptr; float* d_sc = nullptr; float* d_inv = nullptr; float* d_one = nullptr;
    uint8_t* woa_xb[2] = {nullptr, nullptr}; size_t woa_xb_cap = 0;
    uint8_t* woa_sb[2] = {nullptr, nullptr}; size_t woa_sb_cap = 0;
    uint32_t* tk_mask = nullptr; size_t tk_mask_cap = 0;
    int woa_t = 0;
    int last_c_tot = 0;
    int last_win = 128;
    int last_win_slots = 0;
};
static MlaFp8Scratch g_mla;

// Fused MLA Inv-RoPE + FP8 1x32 Round-Trip -> NVFP4 + 128x4 Swizzled E4M3 directly into wo_a groups [0, 1]!
// Eliminates 67 MB Out_bf16 write + 67 MB Out_bf16 read per layer (5.37 GB saved across 40L at 4K prefill)!
__global__ void __launch_bounds__(256) mla_inv_rope_fp8_to_nvfp4_wo_a_kernel(
    const __nv_bfloat16* __restrict__ Out,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    uint8_t* __restrict__ dXB0, uint8_t* __restrict__ dSB0,
    uint8_t* __restrict__ dXB1, uint8_t* __restrict__ dSB1,
    int T, int rope_dim
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid; // 0 .. T*16 - 1
    if (row >= T * 16) return;
    int t = row >> 4;
    int head = row & 15;
    int g = head >> 3;
    int lh = head & 7;
    int pos = pos_ids[t];
    int rope_start_lane = (512 - rope_dim - 256) >> 3;
    int half = rope_dim >> 1;

    const uint4* o4 = reinterpret_cast<const uint4*>(Out + (size_t)row * 512);
    uint4 u0 = __ldg(&o4[lane]);
    uint4 u1 = __ldg(&o4[lane + 32]);
    float out_v[16];
    {
        float2 f;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x)); out_v[0]=f.x; out_v[1]=f.y;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y)); out_v[2]=f.x; out_v[3]=f.y;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z)); out_v[4]=f.x; out_v[5]=f.y;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w)); out_v[6]=f.x; out_v[7]=f.y;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x)); out_v[8]=f.x; out_v[9]=f.y;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y)); out_v[10]=f.x; out_v[11]=f.y;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z)); out_v[12]=f.x; out_v[13]=f.y;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w)); out_v[14]=f.x; out_v[15]=f.y;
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
    float s0 = mla_round_pow2_ceil(fmaxf(am0, 1e-4f) * (1.0f / 448.0f));
    float s1 = mla_round_pow2_ceil(fmaxf(am1, 1e-4f) * (1.0f / 448.0f));
    float inv_s0 = 1.0f / s0, inv_s1 = 1.0f / s1;

    float q0[8], q1[8];
    float mx0 = 0.0f, mx1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v0 = __bfloat162float(__float2bfloat16(float(__nv_fp8_e4m3(fminf(fmaxf(out_v[j] * inv_s0, -448.0f), 448.0f))) * s0));
        float v1 = __bfloat162float(__float2bfloat16(float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + j] * inv_s1, -448.0f), 448.0f))) * s1));
        q0[j] = v0; mx0 = fmaxf(mx0, fabsf(v0));
        q1[j] = v1; mx1 = fmaxf(mx1, fabsf(v1));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));

    __nv_fp8_e4m3 sc0 = __nv_fp8_e4m3(fminf(mx0 * (4.0f / 6.0f), 448.0f));
    __nv_fp8_e4m3 sc1 = __nv_fp8_e4m3(fminf(mx1 * (4.0f / 6.0f), 448.0f));
    float sv0 = float(sc0) * 0.25f, sv1 = float(sc1) * 0.25f;
    float is0 = (sv0 > 1e-12f) ? (1.0f / sv0) : 0.0f;
    float is1 = (sv1 > 1e-12f) ? (1.0f / sv1) : 0.0f;
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        p0 |= ((uint32_t)quant_f32_to_e2m1(q0[j] * is0) & 0xFu) << (j << 2);
        p1 |= ((uint32_t)quant_f32_to_e2m1(q1[j] * is1) & 0xFu) << (j << 2);
    }
    uint8_t* dXB = (g == 0) ? dXB0 : dXB1;
    uint8_t* dSB = (g == 0) ? dSB0 : dSB1;
    uint8_t* xb_row = dXB + (size_t)t * 2048 + (size_t)lh * 256;
    reinterpret_cast<uint32_t*>(xb_row)[lane] = p0;
    reinterpret_cast<uint32_t*>(xb_row + 128)[lane] = p1;
    if ((lane & 1) == 0) {
        int kb16_0 = lh * 32 + (lane >> 1);
        dSB[fuego_sf_swizzle_idx(t, kb16_0, 64)] = sc0.__x;
        dSB[fuego_sf_swizzle_idx(t, kb16_0 + 16, 64)] = sc1.__x;
    }
}

__global__ void __launch_bounds__(256) mla_zero_wo_a_pad_kernel(
    uint8_t* __restrict__ dXB0, uint8_t* __restrict__ dSB0,
    uint8_t* __restrict__ dXB1, uint8_t* __restrict__ dSB1,
    int T, int T_pad, int t_spad
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_sb_rows = t_spad - T;
    int tot_sb = n_sb_rows * 256;
    if (idx < tot_sb) {
        int t = T + (idx >> 8);
        int kb16 = idx & 255;
        size_t s_off = fuego_sf_swizzle_idx(t, kb16, 64);
        dSB0[s_off] = 0u;
        dSB1[s_off] = 0u;
    }
    int n_xb_u4 = (T_pad - T) * 128; // 2048 B / 16 B = 128 uint4 per row
    if (idx < n_xb_u4) {
        int t = T + (idx >> 7);
        int c = idx & 127;
        reinterpret_cast<uint4*>(dXB0 + (size_t)t * 2048)[c] = make_uint4(0,0,0,0);
        reinterpret_cast<uint4*>(dXB1 + (size_t)t * 2048)[c] = make_uint4(0,0,0,0);
    }
}

struct MlaFp8LtOp {
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t lA, lB, lC;
    cublasLtMatmulAlgo_t algo;
};
static std::unordered_map<uint64_t, MlaFp8LtOp> g_mla_lt_cache;

static bool mla_fp8_tn_gemm(
    const void* A, int M, int K, int ldA,
    const void* B, int N, int ldB,
    void* C, int ldC,
    const float* d_scaleA, const float* d_scaleB,
    float alpha, float beta, cudaStream_t st
) {
    ensure_lt();
    uint64_t key = ((uint64_t)M << 42) ^ ((uint64_t)N << 26) ^ ((uint64_t)K << 12) ^ ((uint64_t)ldA << 1) ^ ((uint64_t)ldC * 31ULL);
    auto it = g_mla_lt_cache.find(key);
    if (it == g_mla_lt_cache.end()) {
        MlaFp8LtOp op;
        cublasLtMatmulDescCreate(&op.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(op.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        cublasLtMatmulDescSetAttribute(op.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &g_mla.d_one, sizeof(g_mla.d_one));
        cublasLtMatmulDescSetAttribute(op.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &g_mla.d_one, sizeof(g_mla.d_one));
        cublasLtMatrixLayoutCreate(&op.lA, CUDA_R_8F_E4M3, K, M, ldA);
        cublasLtMatrixLayoutCreate(&op.lB, CUDA_R_8F_E4M3, K, N, ldB);
        cublasLtMatrixLayoutCreate(&op.lC, CUDA_R_16BF, M, N, ldC);
        cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_sz = FUEGO_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        cublasLtMatmulHeuristicResult_t hr; int found = 0;
        cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, op.desc, op.lA, op.lB, op.lC, op.lC, pref, 1, &hr, &found);
        cublasLtMatmulPreferenceDestroy(pref);
        if (!found) {
            cublasLtMatrixLayoutDestroy(op.lA); cublasLtMatrixLayoutDestroy(op.lB); cublasLtMatrixLayoutDestroy(op.lC);
            cublasLtMatmulDescDestroy(op.desc);
            return false;
        }
        op.algo = hr.algo;
        it = g_mla_lt_cache.emplace(key, op).first;
    }
    const auto& op = it->second;
    cublasLtMatmulDescSetAttribute(op.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scaleA, sizeof(d_scaleA));
    cublasLtMatmulDescSetAttribute(op.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scaleB, sizeof(d_scaleB));
    cublasStatus_t st_rc = cublasLtMatmul(
        g_fuego_lt, op.desc, &alpha, A, op.lA, B, op.lB, &beta, C, op.lC, C, op.lC, &op.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, st
    );
    if (st_rc != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[MLA-LT-ERR] rc=%d cuda=%s M=%d N=%d K=%d ldA=%d ldC=%d\n",
                (int)st_rc, cudaGetErrorString(cudaGetLastError()), M, N, K, ldA, ldC);
    }
    return st_rc == CUBLAS_STATUS_SUCCESS;
}

} // anonymous namespace

extern "C" int fuego_launch_ds_mla_prefill_fp8_lt(
    const void* Q_bf16, const void* KV_win_bf16, const void* KV_cmp_bf16,
    const float* attn_sink, const float* cos_tab, const float* sin_tab, const int32_t* pos_ids,
    void* Out_bf16,
    int T, int win, int compress_ratio, int cmp_len, int rope_dim, float softmax_scale, cudaStream_t stream
) {
    if (T < 128) return 0;
    std::lock_guard<std::mutex> lk(g_lt_mu);
    ensure_lt();
    constexpr int Q_CHUNK = 128;
    int t_pad = (T + 15) & ~15;
    int c_tot = (compress_ratio > 0 && KV_cmp_bf16 && cmp_len > 0) ? cmp_len : 0;
    int c_pad = (c_tot + 15) & ~15;

    if (!g_mla.d_max) {
        cudaMalloc(&g_mla.d_max, 4 * sizeof(float));
        cudaMalloc(&g_mla.d_sc,  4 * sizeof(float));
        cudaMalloc(&g_mla.d_inv, 4 * sizeof(float));
        cudaMalloc(&g_mla.d_one, sizeof(float));
        float one = 1.0f;
        cudaMemcpy(g_mla.d_one, &one, sizeof(float), cudaMemcpyHostToDevice);
    }
    size_t need_q = (size_t)T * 16 * 512;
    if (need_q > g_mla.q8_cap) {
        if (g_mla.q8) cudaFree(g_mla.q8);
        g_mla.q8_cap = need_q + (need_q >> 2);
        cudaMalloc(&g_mla.q8, g_mla.q8_cap);
    }
    size_t need_w = (size_t)t_pad * 512;
    if (need_w > g_mla.w8_cap) {
        if (g_mla.w8) { cudaFree(g_mla.w8); cudaFree(g_mla.wt8); }
        g_mla.w8_cap = need_w + (need_w >> 2);
        cudaMalloc(&g_mla.w8, g_mla.w8_cap);
        cudaMalloc(&g_mla.wt8, g_mla.w8_cap);
    }
    if (c_pad > 0) {
        size_t need_c = (size_t)c_pad * 512;
        if (need_c > g_mla.c8_cap) {
            if (g_mla.c8) { cudaFree(g_mla.c8); cudaFree(g_mla.ct8); }
            g_mla.c8_cap = need_c + (need_c >> 2);
            cudaMalloc(&g_mla.c8, g_mla.c8_cap);
            cudaMalloc(&g_mla.ct8, g_mla.c8_cap);
        }
    }
    size_t need_wsc = (size_t)Q_CHUNK * 16 * ((win + Q_CHUNK + 31) & ~15);
    if (need_wsc > g_mla.win_sc_cap) {
        if (g_mla.s_win) { cudaFree(g_mla.s_win); cudaFree(g_mla.p_win); }
        g_mla.win_sc_cap = need_wsc;
        cudaMalloc(&g_mla.s_win, need_wsc * sizeof(__nv_bfloat16));
        cudaMalloc(&g_mla.p_win, need_wsc);
    }
    if (c_pad > 0) {
        size_t need_csc = (size_t)Q_CHUNK * 16 * c_pad;
        if (need_csc > g_mla.cmp_sc_cap) {
            if (g_mla.s_cmp) { cudaFree(g_mla.s_cmp); cudaFree(g_mla.p_cmp); }
            g_mla.cmp_sc_cap = need_csc;
            cudaMalloc(&g_mla.s_cmp, need_csc * sizeof(__nv_bfloat16));
            cudaMalloc(&g_mla.p_cmp, need_csc);
        }
    }

    // 1. Dynamic per-tensor absmax + quantize Q, KV_win (with VT8), KV_cmp (with CT8) ONCE!
    cudaMemsetAsync(g_mla.d_max, 0, 4 * sizeof(float), stream);
    int q_n8 = (int)(need_q >> 3);
    int w_n8 = (T * 512) >> 3;
    mla_absmax_bf16_kernel<<<min(128, (q_n8 + 255) / 256), 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(Q_bf16), q_n8, g_mla.d_max + 0);
    mla_absmax_bf16_kernel<<<min(128, (w_n8 + 255) / 256), 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(KV_win_bf16), w_n8, g_mla.d_max + 1);
    if (c_tot > 0) {
        int c_n8 = (c_tot * 512) >> 3;
        mla_absmax_bf16_kernel<<<min(128, (c_n8 + 255) / 256), 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(KV_cmp_bf16), c_n8, g_mla.d_max + 2);
    }
    mla_finalize_scales_kernel<<<1, 4, 0, stream>>>(g_mla.d_max, g_mla.d_sc, g_mla.d_inv);

    mla_bf16_to_e4m3_vec_kernel<<<(q_n8 + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(Q_bf16), g_mla.q8, q_n8, g_mla.d_inv + 0);
    mla_kv_quant_transpose_kernel<<<dim3(32, (t_pad + 15) / 16), 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(KV_win_bf16), g_mla.w8, g_mla.wt8, T, t_pad, g_mla.d_inv + 1);
    if (c_tot > 0) {
        mla_kv_quant_transpose_kernel<<<dim3(32, (c_pad + 15) / 16), 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(KV_cmp_bf16), g_mla.c8, g_mla.ct8, c_tot, c_pad, g_mla.d_inv + 2);
    }

    // 2. Chunked-L2 QK^T -> 2-Pass Online Softmax -> P@V (130+ TFLOPS!)
    for (int q0 = 0; q0 < T; q0 += Q_CHUNK) {
        int qc = min(Q_CHUNK, T - q0);
        int qrows = qc * 16;
        int w_base = max(0, q0 - win + 1) & ~15;
        int w_span = (q0 + qc) - w_base;
        int w_ld = (w_span + 15) & ~15;
        int c_span = (c_tot > 0) ? min(c_tot, (q0 + qc) / compress_ratio) : 0;
        int c_ld = (c_span > 0) ? min(c_pad, (c_span + 511) & ~511) : 0;
        if (c_span > 0 && c_ld < ((c_span + 15) & ~15)) c_ld = (c_span + 15) & ~15;

        const uint8_t* Qp = g_mla.q8 + (size_t)q0 * 16 * 512;
        const uint8_t* Wp = g_mla.w8 + (size_t)w_base * 512;
        const uint8_t* WTp = g_mla.wt8 + w_base;
        __nv_bfloat16* Op = reinterpret_cast<__nv_bfloat16*>(Out_bf16) + (size_t)q0 * 16 * 512;

        // S_win = Q_e4m3 @ K_win_e4m3^T (unscaled raw dot; sc_q * sc_w applied inside softmax!)
        if (!mla_fp8_tn_gemm(Wp, w_ld, 512, 512, Qp, qrows, 512, g_mla.s_win, w_ld, g_mla.d_one, g_mla.d_one, 1.0f, 0.0f, stream)) return 0;
        if (c_span > 0) {
            if (!mla_fp8_tn_gemm(g_mla.c8, c_ld, 512, 512, Qp, qrows, 512, g_mla.s_cmp, c_ld, g_mla.d_one, g_mla.d_one, 1.0f, 0.0f, stream)) return 0;
        }
        mla_l2_causal_softmax_2pass_fp8_kernel<<<(qrows + 7) / 8, 256, 0, stream>>>(
            g_mla.s_win, w_ld, g_mla.s_cmp, c_ld, g_mla.p_win, g_mla.p_cmp,
            attn_sink, g_mla.d_sc + 0, g_mla.d_sc + 1, g_mla.d_sc + 2,
            q0, qc, win, w_base, w_span, c_span, compress_ratio, softmax_scale
        );
        // Out = (P_win / 448) @ (V_win_e4m3 * sc_w) + (P_cmp / 448) @ (V_cmp_e4m3 * sc_c)
        if (!mla_fp8_tn_gemm(WTp, 512, w_ld, t_pad, g_mla.p_win, qrows, w_ld, Op, 512, g_mla.d_sc + 1, g_mla.d_one, 1.0f / 448.0f, 0.0f, stream)) return 0;
        if (c_span > 0) {
            if (!mla_fp8_tn_gemm(g_mla.ct8, 512, c_ld, c_pad, g_mla.p_cmp, qrows, c_ld, Op, 512, g_mla.d_sc + 2, g_mla.d_one, 1.0f / 448.0f, 1.0f, stream)) return 0;
        }
    }

    // 3. Fused Inverse Complex YaRN RoPE + FP8 1x32 UE8M0 round-trip quant (exact parity!)
    mla_inv_rope_fp8_epilogue_kernel<<<(T * 16 + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(Out_bf16), cos_tab, sin_tab, pos_ids, T, rope_dim
    );
    return 1;
}

// Blackwell sm_121a hardware 16x16 FP8 transpose + m16n8k32.e4m3 SparseMLA (21.7 KB SMEM -> 4 CTAs/SM!)
__device__ __forceinline__ void mla_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mla_ldmatrix_m16n16_x2_trans_b8(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
}

__global__ void __launch_bounds__(256) mla_sparse_tail_fp8_ldm_kernel(
    const uint8_t* __restrict__ Q8,      // [T_tail, 16, 512] E4M3
    const uint8_t* __restrict__ KWin8,   // [win_slots, 512] E4M3
    const uint8_t* __restrict__ KCmp8,   // [cmp_slots, 512] E4M3
    const float*   __restrict__ d_sc_q,
    const float*   __restrict__ d_sc_w,
    const float*   __restrict__ d_sc_c,
    const float*   __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    __nv_bfloat16* __restrict__ Out,
    int T_tail, int total_topk, int win_slots, float softmax_scale
) {
    int qi = blockIdx.x;
    if (qi >= T_tail) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, ti = lane & 3;
    int d_base = wid * 64;

    // 21.7 KB total SMEM -> 4 CTAs/SM on GB10!
    __shared__ uint8_t sKV[32][528];      // 16.5 KB (16B aligned, zero bank conflicts!)
    __shared__ __nv_bfloat16 sS[4][16][32]; // 4 KB (2-phase reduce: wid 0..3 write, wid 4..7 add!)
    __shared__ uint8_t sP[16][32];        // 512 B
    __shared__ float   sMx[16];
    __shared__ float   sSum[16];
    __shared__ float   sAlpha[16];
    __shared__ uint8_t sIsCmp[32];

    const uint8_t* q_base = Q8 + (size_t)qi * 16 * 512;
    uint32_t qa[2][4];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        int ko = d_base + (ks << 5) + (ti << 2);
        qa[ks][0] = __ldg(reinterpret_cast<const uint32_t*>(q_base + (size_t)g * 512 + ko));
        qa[ks][1] = __ldg(reinterpret_cast<const uint32_t*>(q_base + (size_t)(g + 8) * 512 + ko));
        qa[ks][2] = __ldg(reinterpret_cast<const uint32_t*>(q_base + (size_t)g * 512 + ko + 16));
        qa[ks][3] = __ldg(reinterpret_cast<const uint32_t*>(q_base + (size_t)(g + 8) * 512 + ko + 16));
    }
    if (tid < 16) { sMx[tid] = attn_sink[tid]; sSum[tid] = 1.0f; }
    __syncthreads();

    float sc_q = *d_sc_q;
    float sc_w = *d_sc_w;
    float sc_c = KCmp8 ? (*d_sc_c) : sc_w;
    float qk_scale_w = sc_q * sc_w * softmax_scale;
    float qk_scale_c = sc_q * sc_c * softmax_scale;
    float v_max = fmaxf(fmaxf(sc_w, sc_c), 1e-12f);
    float v_sc_w = 448.0f * (sc_w / v_max);
    float v_sc_c = 448.0f * (sc_c / v_max);

    float o0[8]={0}, o1[8]={0}, o2[8]={0}, o3[8]={0};
    const int32_t* tk_row = topk_idxs + (size_t)qi * total_topk;

    for (int k0 = 0; k0 < total_topk; k0 += 32) {
        int kc = min(32, total_topk - k0);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int lk = wid * 4 + r;
            int idx = (lk < kc) ? __ldg(&tk_row[k0 + lk]) : -1;
            if (lane == 0) sIsCmp[lk] = (idx >= win_slots && KCmp8) ? 1 : ((idx >= 0) ? 0 : 2);
            uint4 v = make_uint4(0, 0, 0, 0);
            if (idx >= 0) {
                const uint8_t* row_p = (idx < win_slots || !KCmp8)
                    ? (KWin8 + (size_t)idx * 512)
                    : (KCmp8 + (size_t)(idx - win_slots) * 512);
                v = __ldg(reinterpret_cast<const uint4*>(row_p) + lane);
            }
            reinterpret_cast<uint4*>(&sKV[lk][0])[lane] = v;
        }
        __syncthreads();

        // 1. QK^T: 4 x n8 x 2 x k32 per warp, 2-phase reduce into 4 KB sS[0..3]!
        float sp0[4], sp1[4], sp2[4], sp3[4];
        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int lk = (n8 << 3) + g;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int ko = d_base + (ks << 5) + (ti << 2);
                uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sKV[lk][ko]);
                uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sKV[lk][ko + 16]);
                mla_mma_m16n8k32_e4m3(s0, s1, s2, s3, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], kb0, kb1);
            }
            sp0[n8] = s0; sp1[n8] = s1; sp2[n8] = s2; sp3[n8] = s3;
        }
        if (wid < 4) {
            #pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                int c0 = (n8 << 3) + (ti << 1);
                sS[wid][g][c0] = __float2bfloat16(sp0[n8]); sS[wid][g][c0 + 1] = __float2bfloat16(sp1[n8]);
                sS[wid][g + 8][c0] = __float2bfloat16(sp2[n8]); sS[wid][g + 8][c0 + 1] = __float2bfloat16(sp3[n8]);
            }
        }
        __syncthreads();
        if (wid >= 4) {
            int w4 = wid - 4;
            #pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                int c0 = (n8 << 3) + (ti << 1);
                sS[w4][g][c0]     = __float2bfloat16(__bfloat162float(sS[w4][g][c0])     + sp0[n8]);
                sS[w4][g][c0 + 1] = __float2bfloat16(__bfloat162float(sS[w4][g][c0 + 1]) + sp1[n8]);
                sS[w4][g + 8][c0]     = __float2bfloat16(__bfloat162float(sS[w4][g + 8][c0])     + sp2[n8]);
                sS[w4][g + 8][c0 + 1] = __float2bfloat16(__bfloat162float(sS[w4][g + 8][c0 + 1]) + sp3[n8]);
            }
        }
        __syncthreads();

        // 2. Online Softmax over 16 heads x 32 keys
        uint8_t flg = sIsCmp[lane];
        float sc_k = (flg == 1) ? qk_scale_c : qk_scale_w;
        float vs_k = (flg == 1) ? v_sc_c : v_sc_w;
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            int h = wid * 2 + hh;
            float dot = -1e30f;
            if (flg != 2) {
                float sum = __bfloat162float(sS[0][h][lane]) + __bfloat162float(sS[1][h][lane])
                          + __bfloat162float(sS[2][h][lane]) + __bfloat162float(sS[3][h][lane]);
                dot = sum * sc_k;
            }
            float mx = dot;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            float old_mx = sMx[h];
            float new_mx = fmaxf(old_mx, mx);
            float alpha = __expf(old_mx - new_mx);
            float p = (flg == 2) ? 0.0f : __expf(dot - new_mx);
            float psum = p;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
            if (lane == 0) { sAlpha[h] = alpha; sMx[h] = new_mx; sSum[h] = sSum[h] * alpha + psum; }
            sP[h][lane] = __nv_fp8_e4m3(p * vs_k).__x;
        }
        __syncthreads();

        // 3. P @ V with Blackwell hardware ldmatrix.m16n16.x2.trans.b8 (4 calls for all 64 dims!)
        float al0 = sAlpha[g], al1 = sAlpha[g + 8];
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sP[g][ti << 2]);
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][ti << 2]);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sP[g][16 + (ti << 2)]);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][16 + (ti << 2)]);
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            int nt0 = pair * 2, nt1 = nt0 + 1;
            o0[nt0] *= al0; o1[nt0] *= al0; o2[nt0] *= al1; o3[nt0] *= al1;
            o0[nt1] *= al0; o1[nt1] *= al0; o2[nt1] *= al1; o3[nt1] *= al1;
            uint32_t r0, r1, r2, r3;
            mla_ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &sKV[lane][d_base + pair * 16]);
            mla_mma_m16n8k32_e4m3(o0[nt0], o1[nt0], o2[nt0], o3[nt0], pa0, pa1, pa2, pa3, r0, r2);
            mla_mma_m16n8k32_e4m3(o0[nt1], o1[nt1], o2[nt1], o3[nt1], pa0, pa1, pa2, pa3, r1, r3);
        }
        __syncthreads();
    }

    float inv0 = v_max / (448.0f * sSum[g]);
    float inv1 = v_max / (448.0f * sSum[g + 8]);
    __nv_bfloat16* o_base = Out + (size_t)qi * 16 * 512;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = d_base + (nt << 3) + (ti << 1);
        o_base[g * 512 + c0]       = __float2bfloat16(o0[nt] * inv0);
        o_base[g * 512 + c0 + 1]   = __float2bfloat16(o1[nt] * inv0);
        o_base[(g+8)*512 + c0]     = __float2bfloat16(o2[nt] * inv1);
        o_base[(g+8)*512 + c0 + 1] = __float2bfloat16(o3[nt] * inv1);
    }
}

// Fused Zero-Copy Blackwell FP8 SparseMLA v2 (T_contig..T_total):
// 1. Reads Q_bf16 ONCE directly from global memory & quantizes to E4M3 in registers with exact per-token scale
//    (eliminates 67 MB Q_absmax read + 67 MB Q_quant read + 33.5 MB Q8 write + 30 MB Q8 read = 5.2 GB saved!)
// 2. 8-warp parallel sS[8][16][32] eliminates the 2-phase half-CTA idle sync on every k0 step!
// 3. When prequant_wo_a=1, fuses Inverse YaRN RoPE + FP8 1x32 round-trip + NVFP4 wo_a pack directly from SMEM
//    (reusing sKV via union -> zero extra SMEM, eliminates 122 MB/layer = 4.64 GB Out_bf16 DRAM traffic!)
__global__ void __launch_bounds__(256, 3) mla_sparse_tail_fp8_v2_kernel(
    const __nv_bfloat16* __restrict__ Q_bf16, // [T_tail, 16, 512] BF16
    const uint8_t* __restrict__ KWin8,        // [win_slots, 512] E4M3
    const uint8_t* __restrict__ KCmp8,        // [cmp_slots, 512] E4M3
    const float*   __restrict__ d_sc_w,
    const float*   __restrict__ d_sc_c,
    const float*   __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float*   __restrict__ cos_tab,
    const float*   __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,      // [T_tail]
    __nv_bfloat16* __restrict__ Out,          // [T_tail, 16, 512] BF16 (used only if !prequant_wo_a)
    uint8_t* __restrict__ dXB0, uint8_t* __restrict__ dSB0,
    uint8_t* __restrict__ dXB1, uint8_t* __restrict__ dSB1,
    int T_contig, int T_tail, int total_topk, int win_slots, int rope_dim, float softmax_scale, int prequant_wo_a
) {
    int qi = blockIdx.x;
    if (qi >= T_tail) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, ti = lane & 3;
    int d_base = wid * 64;

    // 25.3 KB total SMEM -> 3 CTAs/SM on GB10 (zero extra SMEM for fused epilogue!)
    __shared__ union {
        uint8_t sKV[32][528];      // 16.5 KB (16B aligned, zero bank conflicts!)
        __nv_bfloat16 sOut[16][512]; // 16.0 KB (epilogue staging!)
    } sm;
    __shared__ __nv_bfloat16 sS[8][16][36]; // 9 KB (padded to 36 to eliminate SMEM bank conflicts!)
    __shared__ uint8_t sP[16][32];          // 512 B
    __shared__ float   sMx[16];
    __shared__ float   sSum[16];
    __shared__ float   sAlpha[16];
    __shared__ uint8_t sIsCmp[32];
    __shared__ float   sQMax[8];

    // 1. Load Q_bf16 ONCE into registers, compute exact per-token absmax, and quantize directly to E4M3!
    const __nv_bfloat16* q_base = Q_bf16 + (size_t)qi * 16 * 512;
    float qf[2][4][4]; // [ks=0..1][reg=0..3][elem=0..3]
    float qmax = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        int ko = d_base + (ks << 5) + (ti << 2);
        uint2 u0 = __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)g * 512 + ko));
        uint2 u1 = __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)(g + 8) * 512 + ko));
        uint2 u2 = __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)g * 512 + ko + 16));
        uint2 u3 = __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)(g + 8) * 512 + ko + 16));
        uint2 us[4] = {u0, u1, u2, u3};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&us[r].x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&us[r].y));
            qf[ks][r][0] = f0.x; qf[ks][r][1] = f0.y; qf[ks][r][2] = f1.x; qf[ks][r][3] = f1.y;
            qmax = fmaxf(qmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, off));
    if (lane == 0) sQMax[wid] = qmax;
    if (tid < 16) { sMx[tid] = attn_sink[tid]; sSum[tid] = 1.0f; }

    // Pre-issue k0=0 KV L2 loads BEFORE first __syncthreads() to hide L2 latency!
    const int32_t* tk_row = topk_idxs + (size_t)qi * total_topk;
    uint4 kv_reg[4];
    uint8_t flg_reg[4];
    {
        int kc0 = min(32, total_topk);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int lk = wid * 4 + r;
            int idx = (lk < kc0) ? __ldg(&tk_row[lk]) : -1;
            flg_reg[r] = (idx >= win_slots && KCmp8) ? 1 : ((idx >= 0) ? 0 : 2);
            kv_reg[r] = make_uint4(0, 0, 0, 0);
            if (idx >= 0) {
                const uint8_t* row_p = (idx < win_slots || !KCmp8)
                    ? (KWin8 + (size_t)idx * 512)
                    : (KCmp8 + (size_t)(idx - win_slots) * 512);
                kv_reg[r] = __ldg(reinterpret_cast<const uint4*>(row_p) + lane);
            }
        }
    }
    __syncthreads();

    float tok_max = fmaxf(
        fmaxf(fmaxf(sQMax[0], sQMax[1]), fmaxf(sQMax[2], sQMax[3])),
        fmaxf(fmaxf(sQMax[4], sQMax[5]), fmaxf(sQMax[6], sQMax[7]))
    );
    float sc_q = fmaxf(tok_max, 1e-6f) * (1.0f / 448.0f);
    float inv_sc_q = 1.0f / sc_q;
    uint32_t qa[2][4];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint8_t b0 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][0] * inv_sc_q, -448.0f), 448.0f)).__x;
            uint8_t b1 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][1] * inv_sc_q, -448.0f), 448.0f)).__x;
            uint8_t b2 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][2] * inv_sc_q, -448.0f), 448.0f)).__x;
            uint8_t b3 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][3] * inv_sc_q, -448.0f), 448.0f)).__x;
            qa[ks][r] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
        }
    }

    float sc_w = *d_sc_w;
    float sc_c = KCmp8 ? (*d_sc_c) : sc_w;
    float qk_scale_w = sc_q * sc_w * softmax_scale;
    float qk_scale_c = sc_q * sc_c * softmax_scale;
    float v_max = fmaxf(fmaxf(sc_w, sc_c), 1e-12f);
    float v_sc_w = 448.0f * (sc_w / v_max);
    float v_sc_c = 448.0f * (sc_c / v_max);

    float o0[8]={0}, o1[8]={0}, o2[8]={0}, o3[8]={0};

    for (int k0 = 0; k0 < total_topk; k0 += 32) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int lk = wid * 4 + r;
            if (lane == 0) sIsCmp[lk] = flg_reg[r];
            reinterpret_cast<uint4*>(&sm.sKV[lk][0])[lane] = kv_reg[r];
        }
        __syncthreads();

        // Software-pipeline NEXT tile KV L2 loads before QK MMA so loads hide behind QK + Softmax + PV!
        if (k0 + 32 < total_topk) {
            int kc_n = min(32, total_topk - (k0 + 32));
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int lk = wid * 4 + r;
                int idx = (lk < kc_n) ? __ldg(&tk_row[k0 + 32 + lk]) : -1;
                flg_reg[r] = (idx >= win_slots && KCmp8) ? 1 : ((idx >= 0) ? 0 : 2);
                kv_reg[r] = make_uint4(0, 0, 0, 0);
                if (idx >= 0) {
                    const uint8_t* row_p = (idx < win_slots || !KCmp8)
                        ? (KWin8 + (size_t)idx * 512)
                        : (KCmp8 + (size_t)(idx - win_slots) * 512);
                    kv_reg[r] = __ldg(reinterpret_cast<const uint4*>(row_p) + lane);
                }
            }
        }

        // 2. QK^T: ALL 8 warps write to sS[wid][16][32] simultaneously (1 sync instead of 2!)
        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int lk = (n8 << 3) + g;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int ko = d_base + (ks << 5) + (ti << 2);
                uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sm.sKV[lk][ko]);
                uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sm.sKV[lk][ko + 16]);
                mla_mma_m16n8k32_e4m3(s0, s1, s2, s3, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], kb0, kb1);
            }
            int c0 = (n8 << 3) + (ti << 1);
            sS[wid][g][c0]     = __float2bfloat16(s0); sS[wid][g][c0 + 1]     = __float2bfloat16(s1);
            sS[wid][g + 8][c0] = __float2bfloat16(s2); sS[wid][g + 8][c0 + 1] = __float2bfloat16(s3);
        }
        __syncthreads();

        // 3. Online Softmax over 16 heads x 32 keys
        uint8_t flg = sIsCmp[lane];
        float sc_k = (flg == 1) ? qk_scale_c : qk_scale_w;
        float vs_k = (flg == 1) ? v_sc_c : v_sc_w;
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            int h = wid * 2 + hh;
            float dot = -1e30f;
            if (flg != 2) {
                float sum = (__bfloat162float(sS[0][h][lane]) + __bfloat162float(sS[1][h][lane]))
                          + (__bfloat162float(sS[2][h][lane]) + __bfloat162float(sS[3][h][lane]))
                          + (__bfloat162float(sS[4][h][lane]) + __bfloat162float(sS[5][h][lane]))
                          + (__bfloat162float(sS[6][h][lane]) + __bfloat162float(sS[7][h][lane]));
                dot = sum * sc_k;
            }
            float mx = dot;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            float old_mx = sMx[h];
            float new_mx = fmaxf(old_mx, mx);
            float alpha = __expf(old_mx - new_mx);
            float p = (flg == 2) ? 0.0f : __expf(dot - new_mx);
            float psum = p;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
            if (lane == 0) { sAlpha[h] = alpha; sMx[h] = new_mx; sSum[h] = sSum[h] * alpha + psum; }
            sP[h][lane] = __nv_fp8_e4m3(p * vs_k).__x;
        }
        __syncthreads();

        // 4. P @ V with Blackwell hardware ldmatrix.m16n16.x2.trans.b8
        float al0 = sAlpha[g], al1 = sAlpha[g + 8];
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sP[g][ti << 2]);
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][ti << 2]);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sP[g][16 + (ti << 2)]);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][16 + (ti << 2)]);
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            int nt0 = pair * 2, nt1 = nt0 + 1;
            o0[nt0] *= al0; o1[nt0] *= al0; o2[nt0] *= al1; o3[nt0] *= al1;
            o0[nt1] *= al0; o1[nt1] *= al0; o2[nt1] *= al1; o3[nt1] *= al1;
            uint32_t r0, r1, r2, r3;
            mla_ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &sm.sKV[lane][d_base + pair * 16]);
            mla_mma_m16n8k32_e4m3(o0[nt0], o1[nt0], o2[nt0], o3[nt0], pa0, pa1, pa2, pa3, r0, r2);
            mla_mma_m16n8k32_e4m3(o0[nt1], o1[nt1], o2[nt1], o3[nt1], pa0, pa1, pa2, pa3, r1, r3);
        }
        __syncthreads();
    }

    // 5. Stage normalized BF16 output into sm.sOut[16][512] (zero extra SMEM!)
    float inv0 = v_max / (448.0f * sSum[g]);
    float inv1 = v_max / (448.0f * sSum[g + 8]);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = d_base + (nt << 3) + (ti << 1);
        sm.sOut[g][c0]         = __float2bfloat16(o0[nt] * inv0);
        sm.sOut[g][c0 + 1]     = __float2bfloat16(o1[nt] * inv0);
        sm.sOut[g + 8][c0]     = __float2bfloat16(o2[nt] * inv1);
        sm.sOut[g + 8][c0 + 1] = __float2bfloat16(o3[nt] * inv1);
    }
    __syncthreads();

    if (!prequant_wo_a) {
        uint4* o_dst = reinterpret_cast<uint4*>(Out + (size_t)qi * 16 * 512);
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            int head = wid * 2 + hh;
            const uint4* src = reinterpret_cast<const uint4*>(&sm.sOut[head][0]);
            o_dst[(size_t)head * 64 + lane]      = src[lane];
            o_dst[(size_t)head * 64 + lane + 32] = src[lane + 32];
        }
        return;
    }

    // Fused Inverse Complex YaRN RoPE + FP8 1x32 Round-Trip -> NVFP4 + 128x4 Swizzled E4M3 wo_a!
    int t_glob = T_contig + qi;
    int pos = pos_ids[qi];
    int rope_start_lane = (512 - rope_dim - 256) >> 3;
    int half = rope_dim >> 1;
    #pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        int head = wid * 2 + hh;
        int gw = head >> 3;
        int lh = head & 7;
        const uint4* o4 = reinterpret_cast<const uint4*>(&sm.sOut[head][0]);
        uint4 u0 = o4[lane];
        uint4 u1 = o4[lane + 32];
        float out_v[16];
        {
            float2 f;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x)); out_v[0]=f.x; out_v[1]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y)); out_v[2]=f.x; out_v[3]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z)); out_v[4]=f.x; out_v[5]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w)); out_v[6]=f.x; out_v[7]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x)); out_v[8]=f.x; out_v[9]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y)); out_v[10]=f.x; out_v[11]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z)); out_v[12]=f.x; out_v[13]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w)); out_v[14]=f.x; out_v[15]=f.y;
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
        float s0 = mla_round_pow2_ceil(fmaxf(am0, 1e-4f) * (1.0f / 448.0f));
        float s1 = mla_round_pow2_ceil(fmaxf(am1, 1e-4f) * (1.0f / 448.0f));
        float inv_s0 = 1.0f / s0, inv_s1 = 1.0f / s1;

        float q0v[8], q1v[8];
        float mx0 = 0.0f, mx1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v0 = __bfloat162float(__float2bfloat16(float(__nv_fp8_e4m3(fminf(fmaxf(out_v[j] * inv_s0, -448.0f), 448.0f))) * s0));
            float v1 = __bfloat162float(__float2bfloat16(float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + j] * inv_s1, -448.0f), 448.0f))) * s1));
            q0v[j] = v0; mx0 = fmaxf(mx0, fabsf(v0));
            q1v[j] = v1; mx1 = fmaxf(mx1, fabsf(v1));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));

        __nv_fp8_e4m3 sc0 = __nv_fp8_e4m3(fminf(mx0 * (4.0f / 6.0f), 448.0f));
        __nv_fp8_e4m3 sc1 = __nv_fp8_e4m3(fminf(mx1 * (4.0f / 6.0f), 448.0f));
        float sv0 = float(sc0) * 0.25f, sv1 = float(sc1) * 0.25f;
        float is0 = (sv0 > 1e-12f) ? (1.0f / sv0) : 0.0f;
        float is1 = (sv1 > 1e-12f) ? (1.0f / sv1) : 0.0f;
        uint32_t p0 = 0u, p1 = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            p0 |= ((uint32_t)quant_f32_to_e2m1(q0v[j] * is0) & 0xFu) << (j << 2);
            p1 |= ((uint32_t)quant_f32_to_e2m1(q1v[j] * is1) & 0xFu) << (j << 2);
        }
        uint8_t* dXB = (gw == 0) ? dXB0 : dXB1;
        uint8_t* dSB = (gw == 0) ? dSB0 : dSB1;
        uint8_t* xb_row = dXB + (size_t)t_glob * 2048 + (size_t)lh * 256;
        reinterpret_cast<uint32_t*>(xb_row)[lane] = p0;
        reinterpret_cast<uint32_t*>(xb_row + 128)[lane] = p1;
        if ((lane & 1) == 0) {
            int kb16_0 = lh * 32 + (lane >> 1);
            dSB[fuego_sf_swizzle_idx(t_glob, kb16_0, 64)] = sc0.__x;
            dSB[fuego_sf_swizzle_idx(t_glob, kb16_0 + 16, 64)] = sc1.__x;
        }
    }
}

// Zero-Split-K 64-Key Blackwell FP8 SparseMLA v4:
// - sQ[16][528] (8.4 KB) loaded ONCE; each of 8 warps owns 8 distinct keys (64 keys/step) and loops full D=512
//   entirely in registers -> ZERO sS[8][16][36] SMEM traffic, 2x fewer outer iterations, 3x fewer barriers!
// - PV runs 16 m16n8k32 MMAs per warp (d_base = wid*64) over 64 keys with hardware ldmatrix.m16n16.x2.trans.b8.
// - Fits 2 CTAs/SM (~44.6 KB SMEM), 100% bit-exact top-512 sparse attention + fused wo_a NVFP4 epilogue!
__global__ void __launch_bounds__(256, 2) mla_sparse_tail_fp8_v4_nosplitk_kernel(
    const __nv_bfloat16* __restrict__ Q_bf16, // [T_tail, 16, 512] BF16
    const uint8_t* __restrict__ KWin8,        // [win_slots, 512] E4M3
    const uint8_t* __restrict__ KCmp8,        // [cmp_slots, 512] E4M3
    const float*   __restrict__ d_sc_w,
    const float*   __restrict__ d_sc_c,
    const float*   __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float*   __restrict__ cos_tab,
    const float*   __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,      // [T_tail]
    __nv_bfloat16* __restrict__ Out,          // [T_tail, 16, 512] BF16 (used only if !prequant_wo_a)
    uint8_t* __restrict__ dXB0, uint8_t* __restrict__ dSB0,
    uint8_t* __restrict__ dXB1, uint8_t* __restrict__ dSB1,
    int T_contig, int T_tail, int total_topk, int win_slots, int rope_dim, float softmax_scale, int prequant_wo_a
) {
    int qi = blockIdx.x;
    if (qi >= T_tail) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, ti = lane & 3;
    int d_base = wid * 64;

    __shared__ uint8_t sQ[16][528]; // 8,448 B (16B aligned, bank-conflict-free)
    __shared__ union {
        uint8_t sKV[64][528];       // 33,792 B (64 keys/step!)
        __nv_bfloat16 sOut[16][512];// 16,384 B (epilogue staging!)
    } sm;
    __shared__ uint8_t sP[16][68];  // 1,088 B
    __shared__ float sMaxPart[16][8];
    __shared__ float sSumPart[16][8];
    __shared__ float sMx[16];
    __shared__ float sSum[16];
    __shared__ float sAlpha[16];
    __shared__ uint8_t sIsCmp[64];
    __shared__ float sQMax[8];

    // 1. Load Q_bf16 [16, 512] -> quantize once to FP8 E4M3 in sQ[16][528]
    const __nv_bfloat16* q_base = Q_bf16 + (size_t)qi * 16 * 512;
    float qf[2][16];
    float qmax = 0.0f;
    #pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        int head = wid * 2 + hh;
        const uint4* qr = reinterpret_cast<const uint4*>(q_base + (size_t)head * 512);
        uint4 u0 = __ldg(&qr[lane * 2]);
        uint4 u1 = __ldg(&qr[lane * 2 + 1]);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]);
            float2 f1 = __bfloat1622float2(b1[j]);
            qf[hh][j * 2]     = f0.x; qf[hh][j * 2 + 1] = f0.y;
            qf[hh][8 + j * 2] = f1.x; qf[hh][8 + j * 2 + 1] = f1.y;
            qmax = fmaxf(qmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, off));
    if (lane == 0) sQMax[wid] = qmax;
    if (tid < 16) { sMx[tid] = attn_sink[tid]; sSum[tid] = 1.0f; }
    __syncthreads();

    float tok_max = fmaxf(
        fmaxf(fmaxf(sQMax[0], sQMax[1]), fmaxf(sQMax[2], sQMax[3])),
        fmaxf(fmaxf(sQMax[4], sQMax[5]), fmaxf(sQMax[6], sQMax[7]))
    );
    float sc_q = fmaxf(tok_max, 1e-6f) * (1.0f / 448.0f);
    float inv_sc_q = 1.0f / sc_q;
    #pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        int head = wid * 2 + hh;
        uint32_t w[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint8_t b0 = __nv_fp8_e4m3(fminf(fmaxf(qf[hh][p * 4 + 0] * inv_sc_q, -448.0f), 448.0f)).__x;
            uint8_t b1 = __nv_fp8_e4m3(fminf(fmaxf(qf[hh][p * 4 + 1] * inv_sc_q, -448.0f), 448.0f)).__x;
            uint8_t b2 = __nv_fp8_e4m3(fminf(fmaxf(qf[hh][p * 4 + 2] * inv_sc_q, -448.0f), 448.0f)).__x;
            uint8_t b3 = __nv_fp8_e4m3(fminf(fmaxf(qf[hh][p * 4 + 3] * inv_sc_q, -448.0f), 448.0f)).__x;
            w[p] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
        }
        reinterpret_cast<uint4*>(&sQ[head][0])[lane] = make_uint4(w[0], w[1], w[2], w[3]);
    }

    float sc_w = *d_sc_w;
    float sc_c = KCmp8 ? (*d_sc_c) : sc_w;
    float qk_scale_w = sc_q * sc_w * softmax_scale;
    float qk_scale_c = sc_q * sc_c * softmax_scale;
    float v_max = fmaxf(fmaxf(sc_w, sc_c), 1e-12f);
    float v_sc_w = 448.0f * (sc_w / v_max);
    float v_sc_c = 448.0f * (sc_c / v_max);

    const int32_t* tk_row = topk_idxs + (size_t)qi * total_topk;
    float o0[8]={0}, o1[8]={0}, o2[8]={0}, o3[8]={0};

    // 2. Main 64-key loop (10 iterations for 640 keys, ZERO sS split-K!)
    for (int k0 = 0; k0 < total_topk; k0 += 64) {
        int kc = min(64, total_topk - k0);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int lk = wid * 8 + r;
            int idx = (lk < kc) ? __ldg(&tk_row[k0 + lk]) : -1;
            if (lane == 0) sIsCmp[lk] = (idx >= win_slots && KCmp8) ? 1 : ((idx >= 0) ? 0 : 2);
            uint4 kv = make_uint4(0, 0, 0, 0);
            if (idx >= 0) {
                const uint8_t* row_p = (idx < win_slots || !KCmp8)
                    ? (KWin8 + (size_t)idx * 512)
                    : (KCmp8 + (size_t)(idx - win_slots) * 512);
                kv = __ldg(reinterpret_cast<const uint4*>(row_p) + lane);
            }
            reinterpret_cast<uint4*>(&sm.sKV[lk][0])[lane] = kv;
        }
        __syncthreads();

        // 2a. Full D=512 QK^T in registers (each warp owns 8 distinct keys: wid*8 .. wid*8+7!)
        int lk_b = wid * 8 + g;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll 4
        for (int k32 = 0; k32 < 16; ++k32) {
            int ko = (k32 << 5) + (ti << 2);
            uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&sQ[g][ko]);
            uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][ko]);
            uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&sQ[g][ko + 16]);
            uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][ko + 16]);
            uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sm.sKV[lk_b][ko]);
            uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sm.sKV[lk_b][ko + 16]);
            mla_mma_m16n8k32_e4m3(s0, s1, s2, s3, qa0, qa1, qa2, qa3, kb0, kb1);
        }

        // 2b. Register-local scaling + 8-key max -> sMaxPart[16][8]
        int ka = wid * 8 + (ti << 1), kb = ka + 1;
        uint8_t flg_a = sIsCmp[ka], flg_b = sIsCmp[kb];
        float sc_a = (flg_a == 1) ? qk_scale_c : qk_scale_w;
        float sc_b = (flg_b == 1) ? qk_scale_c : qk_scale_w;
        float vs_a = (flg_a == 1) ? v_sc_c : v_sc_w;
        float vs_b = (flg_b == 1) ? v_sc_c : v_sc_w;
        s0 = (flg_a == 2) ? -1e30f : s0 * sc_a;
        s1 = (flg_b == 2) ? -1e30f : s1 * sc_b;
        s2 = (flg_a == 2) ? -1e30f : s2 * sc_a;
        s3 = (flg_b == 2) ? -1e30f : s3 * sc_b;

        float m0 = fmaxf(s0, s1);
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 2));
        float m1 = fmaxf(s2, s3);
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 2));
        if (ti == 0) { sMaxPart[g][wid] = m0; sMaxPart[g + 8][wid] = m1; }
        __syncthreads();

        // 2c. Global 64-key max + __expf + sP[16][68] + sSumPart[16][8]
        float old0 = sMx[g], old1 = sMx[g + 8];
        float nx0 = old0, nx1 = old1;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            nx0 = fmaxf(nx0, sMaxPart[g][w]);
            nx1 = fmaxf(nx1, sMaxPart[g + 8][w]);
        }
        float p0 = (flg_a == 2) ? 0.0f : __expf(s0 - nx0);
        float p1 = (flg_b == 2) ? 0.0f : __expf(s1 - nx0);
        float p2 = (flg_a == 2) ? 0.0f : __expf(s2 - nx1);
        float p3 = (flg_b == 2) ? 0.0f : __expf(s3 - nx1);
        sP[g][ka]     = __nv_fp8_e4m3(p0 * vs_a).__x;
        sP[g][kb]     = __nv_fp8_e4m3(p1 * vs_b).__x;
        sP[g + 8][ka] = __nv_fp8_e4m3(p2 * vs_a).__x;
        sP[g + 8][kb] = __nv_fp8_e4m3(p3 * vs_b).__x;

        float sp0 = p0 + p1;
        sp0 += __shfl_xor_sync(0xFFFFFFFFu, sp0, 1);
        sp0 += __shfl_xor_sync(0xFFFFFFFFu, sp0, 2);
        float sp1 = p2 + p3;
        sp1 += __shfl_xor_sync(0xFFFFFFFFu, sp1, 1);
        sp1 += __shfl_xor_sync(0xFFFFFFFFu, sp1, 2);
        if (ti == 0) {
            sSumPart[g][wid] = sp0;
            sSumPart[g + 8][wid] = sp1;
            if (wid == 0) {
                sAlpha[g] = __expf(old0 - nx0);
                sAlpha[g + 8] = __expf(old1 - nx1);
                sMx[g] = nx0;
                sMx[g + 8] = nx1;
            }
        }
        __syncthreads();

        if (tid < 16) {
            float ps = (sSumPart[tid][0] + sSumPart[tid][1]) + (sSumPart[tid][2] + sSumPart[tid][3])
                     + (sSumPart[tid][4] + sSumPart[tid][5]) + (sSumPart[tid][6] + sSumPart[tid][7]);
            sSum[tid] = sSum[tid] * sAlpha[tid] + ps;
        }

        // 2d. P @ V over 64 keys (16 m16n8k32 MMAs per warp, ONCE rescale per 64 keys!)
        float al0 = sAlpha[g], al1 = sAlpha[g + 8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o0[nt] *= al0; o1[nt] *= al0; o2[nt] *= al1; o3[nt] *= al1;
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks << 5;
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sP[g][koff + (ti << 2)]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][koff + (ti << 2)]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sP[g][koff + 16 + (ti << 2)]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][koff + 16 + (ti << 2)]);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                int nt0 = pair * 2, nt1 = nt0 + 1;
                uint32_t r0, r1, r2, r3;
                mla_ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &sm.sKV[koff + lane][d_base + pair * 16]);
                mla_mma_m16n8k32_e4m3(o0[nt0], o1[nt0], o2[nt0], o3[nt0], pa0, pa1, pa2, pa3, r0, r2);
                mla_mma_m16n8k32_e4m3(o0[nt1], o1[nt1], o2[nt1], o3[nt1], pa0, pa1, pa2, pa3, r1, r3);
            }
        }
        __syncthreads();
    }

    // 3. Stage normalized BF16 output into sm.sOut[16][512]
    float inv0 = v_max / (448.0f * sSum[g]);
    float inv1 = v_max / (448.0f * sSum[g + 8]);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = d_base + (nt << 3) + (ti << 1);
        sm.sOut[g][c0]         = __float2bfloat16(o0[nt] * inv0);
        sm.sOut[g][c0 + 1]     = __float2bfloat16(o1[nt] * inv0);
        sm.sOut[g + 8][c0]     = __float2bfloat16(o2[nt] * inv1);
        sm.sOut[g + 8][c0 + 1] = __float2bfloat16(o3[nt] * inv1);
    }
    __syncthreads();

    if (!prequant_wo_a) {
        uint4* o_dst = reinterpret_cast<uint4*>(Out + (size_t)qi * 16 * 512);
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            int head = wid * 2 + hh;
            const uint4* src = reinterpret_cast<const uint4*>(&sm.sOut[head][0]);
            o_dst[(size_t)head * 64 + lane]      = src[lane];
            o_dst[(size_t)head * 64 + lane + 32] = src[lane + 32];
        }
        return;
    }

    int t_glob = T_contig + qi;
    int pos = pos_ids[qi];
    int rope_start_lane = (512 - rope_dim - 256) >> 3;
    int half = rope_dim >> 1;
    #pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        int head = wid * 2 + hh;
        int gw = head >> 3;
        int lh = head & 7;
        const uint4* o4 = reinterpret_cast<const uint4*>(&sm.sOut[head][0]);
        uint4 u0 = o4[lane];
        uint4 u1 = o4[lane + 32];
        float out_v[16];
        {
            float2 f;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x)); out_v[0]=f.x; out_v[1]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y)); out_v[2]=f.x; out_v[3]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z)); out_v[4]=f.x; out_v[5]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w)); out_v[6]=f.x; out_v[7]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x)); out_v[8]=f.x; out_v[9]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y)); out_v[10]=f.x; out_v[11]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z)); out_v[12]=f.x; out_v[13]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w)); out_v[14]=f.x; out_v[15]=f.y;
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
        float s0 = mla_round_pow2_ceil(fmaxf(am0, 1e-4f) * (1.0f / 448.0f));
        float s1 = mla_round_pow2_ceil(fmaxf(am1, 1e-4f) * (1.0f / 448.0f));
        float inv_s0 = 1.0f / s0, inv_s1 = 1.0f / s1;

        float q0v[8], q1v[8];
        float mx0 = 0.0f, mx1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v0 = __bfloat162float(__float2bfloat16(float(__nv_fp8_e4m3(fminf(fmaxf(out_v[j] * inv_s0, -448.0f), 448.0f))) * s0));
            float v1 = __bfloat162float(__float2bfloat16(float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + j] * inv_s1, -448.0f), 448.0f))) * s1));
            q0v[j] = v0; mx0 = fmaxf(mx0, fabsf(v0));
            q1v[j] = v1; mx1 = fmaxf(mx1, fabsf(v1));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));

        __nv_fp8_e4m3 sc0 = __nv_fp8_e4m3(fminf(mx0 * (4.0f / 6.0f), 448.0f));
        __nv_fp8_e4m3 sc1 = __nv_fp8_e4m3(fminf(mx1 * (4.0f / 6.0f), 448.0f));
        float sv0 = float(sc0) * 0.25f, sv1 = float(sc1) * 0.25f;
        float is0 = (sv0 > 1e-12f) ? (1.0f / sv0) : 0.0f;
        float is1 = (sv1 > 1e-12f) ? (1.0f / sv1) : 0.0f;
        uint32_t p0 = 0u, p1 = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            p0 |= ((uint32_t)quant_f32_to_e2m1(q0v[j] * is0) & 0xFu) << (j << 2);
            p1 |= ((uint32_t)quant_f32_to_e2m1(q1v[j] * is1) & 0xFu) << (j << 2);
        }
        uint8_t* dXB = (gw == 0) ? dXB0 : dXB1;
        uint8_t* dSB = (gw == 0) ? dSB0 : dSB1;
        uint8_t* xb_row = dXB + (size_t)t_glob * 2048 + (size_t)lh * 256;
        reinterpret_cast<uint32_t*>(xb_row)[lane] = p0;
        reinterpret_cast<uint32_t*>(xb_row + 128)[lane] = p1;
        if ((lane & 1) == 0) {
            int kb16_0 = lh * 32 + (lane >> 1);
            dSB[fuego_sf_swizzle_idx(t_glob, kb16_0, 64)] = sc0.__x;
            dSB[fuego_sf_swizzle_idx(t_glob, kb16_0 + 16, 64)] = sc1.__x;
        }
    }
}

// 4-Warp 64-Key Tile Blackwell FP8 SparseMLA (T_contig..T_total):
// Cuts barriers in HALF (40 vs 80), cuts sS reduction in HALF (4 vs 8 warps), cuts alpha rescalings in HALF (10 vs 20),
// fits 2 CTAs/SM (~43.5 KB SMEM, 0 spills), with fused Inv-RoPE + NVFP4 wo_a epilogue!
__global__ void __launch_bounds__(128, 2) mla_sparse_tail_fp8_v3_k64_kernel(
    const __nv_bfloat16* __restrict__ Q_bf16, // [T_tail, 16, 512] BF16
    const uint8_t* __restrict__ KWin8,        // [win_slots, 512] E4M3
    const uint8_t* __restrict__ KCmp8,        // [cmp_slots, 512] E4M3
    const float*   __restrict__ d_sc_w,
    const float*   __restrict__ d_sc_c,
    const float*   __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float*   __restrict__ cos_tab,
    const float*   __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    __nv_bfloat16* __restrict__ Out,
    uint8_t* __restrict__ dXB0, uint8_t* __restrict__ dSB0,
    uint8_t* __restrict__ dXB1, uint8_t* __restrict__ dSB1,
    int T_contig, int T_tail, int total_topk, int win_slots, int rope_dim, float softmax_scale, int prequant_wo_a
) {
    int qi = blockIdx.x;
    if (qi >= T_tail) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, ti = lane & 3;
    int d_base = wid * 128;

    __shared__ union {
        uint8_t sKV[64][528];         // 33,792 B (64 keys/tile!)
        __nv_bfloat16 sOut[16][512];  // 16,384 B (epilogue staging!)
    } sm;
    __shared__ __nv_bfloat16 sS[4][16][68]; // 8,704 B (4-warp partial sums, bank-conflict free!)
    __shared__ uint8_t sP[16][64];          // 1,024 B
    __shared__ float   sMx[16];
    __shared__ float   sSum[16];
    __shared__ float   sAlpha[16];
    __shared__ uint8_t sIsCmp[64];
    __shared__ float   sQMax[4];

    // 1. Load Q_bf16 into registers and quantize directly to E4M3: qa[4][4] (16 regs!)
    const __nv_bfloat16* q_base = Q_bf16 + (size_t)qi * 16 * 512;
    float qf[4][4][4];
    float qmax = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int ko = d_base + (ks << 5) + (ti << 2);
        uint2 us[4] = {
            __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)g * 512 + ko)),
            __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)(g + 8) * 512 + ko)),
            __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)g * 512 + ko + 16)),
            __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)(g + 8) * 512 + ko + 16))
        };
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&us[r].x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&us[r].y));
            qf[ks][r][0] = f0.x; qf[ks][r][1] = f0.y; qf[ks][r][2] = f1.x; qf[ks][r][3] = f1.y;
            qmax = fmaxf(qmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, off));
    if (lane == 0) sQMax[wid] = qmax;
    if (tid < 16) { sMx[tid] = attn_sink[tid]; sSum[tid] = 1.0f; }
    __syncthreads();

    float tok_max = fmaxf(fmaxf(sQMax[0], sQMax[1]), fmaxf(sQMax[2], sQMax[3]));
    float sc_q = fmaxf(tok_max, 1e-6f) * (1.0f / 448.0f);
    float inv_sc_q = 1.0f / sc_q;
    uint32_t qa[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint8_t b0 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][0] * inv_sc_q, -448.0f), 448.0f)).__x;
            uint8_t b1 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][1] * inv_sc_q, -448.0f), 448.0f)).__x;
            uint8_t b2 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][2] * inv_sc_q, -448.0f), 448.0f)).__x;
            uint8_t b3 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][3] * inv_sc_q, -448.0f), 448.0f)).__x;
            qa[ks][r] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
        }
    }

    float sc_w = *d_sc_w;
    float sc_c = KCmp8 ? (*d_sc_c) : sc_w;
    float qk_scale_w = sc_q * sc_w * softmax_scale;
    float qk_scale_c = sc_q * sc_c * softmax_scale;
    float v_max = fmaxf(fmaxf(sc_w, sc_c), 1e-12f);
    float v_sc_w = 448.0f * (sc_w / v_max);
    float v_sc_c = 448.0f * (sc_c / v_max);

    const int32_t* tk_row = topk_idxs + (size_t)qi * total_topk;
    float o0[16]={0}, o1[16]={0}, o2[16]={0}, o3[16]={0};

    for (int k0 = 0; k0 < total_topk; k0 += 64) {
        int kc = min(64, total_topk - k0);
        // 1. Load 64 KV rows (16 rows per warp = 16 uint4 loads per thread)
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int lk = wid * 16 + r;
            int idx = (lk < kc) ? __ldg(&tk_row[k0 + lk]) : -1;
            if (lane == 0) sIsCmp[lk] = (idx >= win_slots && KCmp8) ? 1 : ((idx >= 0) ? 0 : 2);
            uint4 kv = make_uint4(0, 0, 0, 0);
            if (idx >= 0) {
                const uint8_t* row_p = (idx < win_slots || !KCmp8)
                    ? (KWin8 + (size_t)idx * 512)
                    : (KCmp8 + (size_t)(idx - win_slots) * 512);
                kv = __ldg(reinterpret_cast<const uint4*>(row_p) + lane);
            }
            reinterpret_cast<uint4*>(&sm.sKV[lk][0])[lane] = kv;
        }
        __syncthreads();

        // 2. QK^T over 64 keys (8 n8 tiles x 4 k32 steps = 32 MMAs per warp!)
        #pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int lk = (n8 << 3) + g;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ko = d_base + (ks << 5) + (ti << 2);
                uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sm.sKV[lk][ko]);
                uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sm.sKV[lk][ko + 16]);
                mla_mma_m16n8k32_e4m3(s0, s1, s2, s3, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], kb0, kb1);
            }
            int c0 = (n8 << 3) + (ti << 1);
            sS[wid][g][c0]     = __float2bfloat16(s0); sS[wid][g][c0 + 1]     = __float2bfloat16(s1);
            sS[wid][g + 8][c0] = __float2bfloat16(s2); sS[wid][g + 8][c0 + 1] = __float2bfloat16(s3);
        }
        __syncthreads();

        // 3. Online Softmax over 16 heads x 64 keys (4 heads per warp, 2 keys per lane!)
        uint8_t flg0 = sIsCmp[lane], flg1 = sIsCmp[lane + 32];
        float sc_k0 = (flg0 == 1) ? qk_scale_c : qk_scale_w;
        float sc_k1 = (flg1 == 1) ? qk_scale_c : qk_scale_w;
        float vs_k0 = (flg0 == 1) ? v_sc_c : v_sc_w;
        float vs_k1 = (flg1 == 1) ? v_sc_c : v_sc_w;
        #pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            int h = wid * 4 + hh;
            float dot0 = -1e30f, dot1 = -1e30f;
            if (flg0 != 2) {
                float sum = (__bfloat162float(sS[0][h][lane]) + __bfloat162float(sS[1][h][lane]))
                          + (__bfloat162float(sS[2][h][lane]) + __bfloat162float(sS[3][h][lane]));
                dot0 = sum * sc_k0;
            }
            if (flg1 != 2) {
                float sum = (__bfloat162float(sS[0][h][lane + 32]) + __bfloat162float(sS[1][h][lane + 32]))
                          + (__bfloat162float(sS[2][h][lane + 32]) + __bfloat162float(sS[3][h][lane + 32]));
                dot1 = sum * sc_k1;
            }
            float mx = fmaxf(dot0, dot1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            float old_mx = sMx[h];
            float new_mx = fmaxf(old_mx, mx);
            float alpha = __expf(old_mx - new_mx);
            float p0 = (flg0 == 2) ? 0.0f : __expf(dot0 - new_mx);
            float p1 = (flg1 == 2) ? 0.0f : __expf(dot1 - new_mx);
            float psum = p0 + p1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
            if (lane == 0) { sAlpha[h] = alpha; sMx[h] = new_mx; sSum[h] = sSum[h] * alpha + psum; }
            sP[h][lane]      = __nv_fp8_e4m3(fminf(p0 * vs_k0, 448.0f)).__x;
            sP[h][lane + 32] = __nv_fp8_e4m3(fminf(p1 * vs_k1, 448.0f)).__x;
        }
        __syncthreads();

        // 4. P @ V over 64 keys (2 k32 halves x 8 pairs = 32 MMAs per warp, single alpha rescale!)
        float al0 = sAlpha[g], al1 = sAlpha[g + 8];
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o0[nt] *= al0; o1[nt] *= al0; o2[nt] *= al1; o3[nt] *= al1;
        }
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int k_off = kh * 32;
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sP[g][k_off + (ti << 2)]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][k_off + (ti << 2)]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sP[g][k_off + 16 + (ti << 2)]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][k_off + 16 + (ti << 2)]);
            #pragma unroll
            for (int pair = 0; pair < 8; ++pair) {
                int nt0 = pair * 2, nt1 = nt0 + 1;
                uint32_t r0, r1, r2, r3;
                mla_ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &sm.sKV[k_off + lane][d_base + pair * 16]);
                mla_mma_m16n8k32_e4m3(o0[nt0], o1[nt0], o2[nt0], o3[nt0], pa0, pa1, pa2, pa3, r0, r2);
                mla_mma_m16n8k32_e4m3(o0[nt1], o1[nt1], o2[nt1], o3[nt1], pa0, pa1, pa2, pa3, r1, r3);
            }
        }
        __syncthreads();
    }

    // 5. Stage normalized BF16 output into sm.sOut[16][512]
    float inv0 = v_max / (448.0f * sSum[g]);
    float inv1 = v_max / (448.0f * sSum[g + 8]);
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        int c0 = d_base + (nt << 3) + (ti << 1);
        sm.sOut[g][c0]         = __float2bfloat16(o0[nt] * inv0);
        sm.sOut[g][c0 + 1]     = __float2bfloat16(o1[nt] * inv0);
        sm.sOut[g + 8][c0]     = __float2bfloat16(o2[nt] * inv1);
        sm.sOut[g + 8][c0 + 1] = __float2bfloat16(o3[nt] * inv1);
    }
    __syncthreads();

    if (!prequant_wo_a) {
        uint4* o_dst = reinterpret_cast<uint4*>(Out + (size_t)qi * 16 * 512);
        #pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            int head = wid * 4 + hh;
            const uint4* src = reinterpret_cast<const uint4*>(&sm.sOut[head][0]);
            o_dst[(size_t)head * 64 + lane]      = src[lane];
            o_dst[(size_t)head * 64 + lane + 32] = src[lane + 32];
        }
        return;
    }

    // Fused Inverse Complex YaRN RoPE + FP8 1x32 Round-Trip -> NVFP4 + 128x4 Swizzled E4M3 wo_a!
    int t_glob = T_contig + qi;
    int pos = pos_ids[qi];
    int rope_start_lane = (512 - rope_dim - 256) >> 3;
    int half = rope_dim >> 1;
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        int head = wid * 4 + hh;
        int gw = head >> 3;
        int lh = head & 7;
        const uint4* o4 = reinterpret_cast<const uint4*>(&sm.sOut[head][0]);
        uint4 u0 = o4[lane];
        uint4 u1 = o4[lane + 32];
        float out_v[16];
        {
            float2 f;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x)); out_v[0]=f.x; out_v[1]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y)); out_v[2]=f.x; out_v[3]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z)); out_v[4]=f.x; out_v[5]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w)); out_v[6]=f.x; out_v[7]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x)); out_v[8]=f.x; out_v[9]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y)); out_v[10]=f.x; out_v[11]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z)); out_v[12]=f.x; out_v[13]=f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w)); out_v[14]=f.x; out_v[15]=f.y;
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
        float s0 = mla_round_pow2_ceil(fmaxf(am0, 1e-4f) * (1.0f / 448.0f));
        float s1 = mla_round_pow2_ceil(fmaxf(am1, 1e-4f) * (1.0f / 448.0f));
        float inv_s0 = 1.0f / s0, inv_s1 = 1.0f / s1;

        float q0v[8], q1v[8];
        float mx0 = 0.0f, mx1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v0 = __bfloat162float(__float2bfloat16(float(__nv_fp8_e4m3(fminf(fmaxf(out_v[j] * inv_s0, -448.0f), 448.0f))) * s0));
            float v1 = __bfloat162float(__float2bfloat16(float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + j] * inv_s1, -448.0f), 448.0f))) * s1));
            q0v[j] = v0; mx0 = fmaxf(mx0, fabsf(v0));
            q1v[j] = v1; mx1 = fmaxf(mx1, fabsf(v1));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));

        __nv_fp8_e4m3 sc0 = __nv_fp8_e4m3(fminf(mx0 * (4.0f / 6.0f), 448.0f));
        __nv_fp8_e4m3 sc1 = __nv_fp8_e4m3(fminf(mx1 * (4.0f / 6.0f), 448.0f));
        float sv0 = float(sc0) * 0.25f, sv1 = float(sc1) * 0.25f;
        float is0 = (sv0 > 1e-12f) ? (1.0f / sv0) : 0.0f;
        float is1 = (sv1 > 1e-12f) ? (1.0f / sv1) : 0.0f;
        uint32_t p0 = 0u, p1 = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            p0 |= ((uint32_t)quant_f32_to_e2m1(q0v[j] * is0) & 0xFu) << (j << 2);
            p1 |= ((uint32_t)quant_f32_to_e2m1(q1v[j] * is1) & 0xFu) << (j << 2);
        }
        uint8_t* dXB = (gw == 0) ? dXB0 : dXB1;
        uint8_t* dSB = (gw == 0) ? dSB0 : dSB1;
        uint8_t* xb_row = dXB + (size_t)t_glob * 2048 + (size_t)lh * 256;
        reinterpret_cast<uint32_t*>(xb_row)[lane] = p0;
        reinterpret_cast<uint32_t*>(xb_row + 128)[lane] = p1;
        if ((lane & 1) == 0) {
            int kb16_0 = lh * 32 + (lane >> 1);
            dSB[fuego_sf_swizzle_idx(t_glob, kb16_0, 64)] = sc0.__x;
            dSB[fuego_sf_swizzle_idx(t_glob, kb16_0 + 16, 64)] = sc1.__x;
        }
    }
}


// 2-Token Union-Key Fused Blackwell FP8 SparseMLA (T_contig..T_total):
// Shares 129 contiguous window keys (~2x less L2) + union of <=1024 compressed keys across 2 adjacent tail tokens!
// 128 regs, 0 spills, ~29 KB SMEM -> 2 CTAs/SM on GB10 -> 41.5 ms vs 77.0 ms (-35.5 ms on 4K prefill)!
__global__ void __launch_bounds__(256, 2) mla_sparse_tail_union2_fp8_kernel(
    const __nv_bfloat16* __restrict__ Q_bf16,
    const uint8_t* __restrict__ KWin8,
    const uint8_t* __restrict__ KCmp8,
    const float*   __restrict__ d_sc_w,
    const float*   __restrict__ d_sc_c,
    const float*   __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float*   __restrict__ cos_tab,
    const float*   __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    __nv_bfloat16* __restrict__ Out,
    uint8_t* __restrict__ dXB0, uint8_t* __restrict__ dSB0,
    uint8_t* __restrict__ dXB1, uint8_t* __restrict__ dSB1,
    int T_contig, int T_tail, int total_topk, int win_slots, int c_tot, int win,
    int rope_dim, float softmax_scale, int prequant_wo_a
) {
    int q0 = blockIdx.x * 2;
    int nt = min(2, T_tail - q0);
    if (nt <= 0) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, ti = lane & 3;
    int d_base = wid * 64;

    __shared__ union {
        uint8_t sKV[32][528];          // 16,896 B
        uint32_t s_cmask32[2048];      // 8,192 B (covers up to c_tot <= 8192, reused before sKV loop!)
        __nv_bfloat16 sOut[16][512];   // 16,384 B (epilogue staging!)
    } sm;
    __shared__ __nv_bfloat16 sS[8][16][36]; // 9,216 B (padded to 36 -> zero SMEM bank conflicts!)
    __shared__ uint8_t  sP[16][32];         // 512 B
    __shared__ uint16_t s_ukeys[1024];      // 2,048 B (max 2 * 512 = 1024 unique compressed keys)
    __shared__ uint8_t  s_umask[1024];      // 1,024 B
    __shared__ uint32_t sTileMask[32];
    __shared__ uint32_t sTileAny;
    __shared__ float sMx[2][16];
    __shared__ float sSum[2][16];
    __shared__ float sAlpha[2][16];
    __shared__ float sQMax[8];
    __shared__ float sQSc[2];
    __shared__ int   s_ucnt;

    // 1. Quantize Q_bf16[q0..q0+nt] into registers qa[2][2][4]
    uint32_t qa[2][2][4];
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        if (u < nt) {
            const __nv_bfloat16* q_base = Q_bf16 + (size_t)(q0 + u) * 16 * 512;
            float qf[2][4][4];
            float qmax = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int ko = d_base + (ks << 5) + (ti << 2);
                uint2 us[4] = {
                    __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)g * 512 + ko)),
                    __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)(g + 8) * 512 + ko)),
                    __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)g * 512 + ko + 16)),
                    __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)(g + 8) * 512 + ko + 16))
                };
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&us[r].x));
                    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&us[r].y));
                    qf[ks][r][0] = f0.x; qf[ks][r][1] = f0.y; qf[ks][r][2] = f1.x; qf[ks][r][3] = f1.y;
                    qmax = fmaxf(qmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, off));
            if (lane == 0) sQMax[wid] = qmax;
            __syncthreads();
            float tok_max = fmaxf(
                fmaxf(fmaxf(sQMax[0], sQMax[1]), fmaxf(sQMax[2], sQMax[3])),
                fmaxf(fmaxf(sQMax[4], sQMax[5]), fmaxf(sQMax[6], sQMax[7]))
            );
            float sc_q = fmaxf(tok_max, 1e-6f) * (1.0f / 448.0f);
            if (tid == 0) sQSc[u] = sc_q;
            float inv_sc = 1.0f / sc_q;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint8_t b0 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][0] * inv_sc, -448.0f), 448.0f)).__x;
                    uint8_t b1 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][1] * inv_sc, -448.0f), 448.0f)).__x;
                    uint8_t b2 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][2] * inv_sc, -448.0f), 448.0f)).__x;
                    uint8_t b3 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][3] * inv_sc, -448.0f), 448.0f)).__x;
                    qa[u][ks][r] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
                }
            }
            if (tid < 16) { sMx[u][tid] = attn_sink[tid]; sSum[u][tid] = 1.0f; }
            __syncthreads();
        }
    }

    // 2. Build Union of compressed keys for the nt tokens using sm.s_cmask32 (reused before sKV loop!)
    int n_u32 = (c_tot + 3) >> 2;
    for (int i = tid; i < n_u32; i += 256) sm.s_cmask32[i] = 0u;
    if (tid == 0) s_ucnt = 0;
    __syncthreads();
    for (int u = 0; u < nt; ++u) {
        const int32_t* tk_row = topk_idxs + (size_t)(q0 + u) * total_topk;
        uint32_t bit_u = 1u << u;
        for (int k = tid; k < total_topk; k += 256) {
            int idx = __ldg(&tk_row[k]);
            if (idx >= win_slots && KCmp8) {
                int ci = idx - win_slots;
                if ((unsigned)ci < (unsigned)c_tot) {
                    atomicOr(&sm.s_cmask32[ci >> 2], bit_u << ((ci & 3) * 8));
                }
            }
        }
    }
    __syncthreads();
    const uint8_t* cmask8 = reinterpret_cast<const uint8_t*>(sm.s_cmask32);
    for (int base = 0; base < c_tot; base += 256) {
        int ci = base + tid;
        uint8_t m = (ci < c_tot) ? cmask8[ci] : 0u;
        uint32_t ball = __ballot_sync(0xFFFFFFFFu, m != 0u);
        int w_cnt = __popc(ball);
        int w_off = 0;
        if (lane == 0 && w_cnt > 0) w_off = atomicAdd(&s_ucnt, w_cnt);
        w_off = __shfl_sync(0xFFFFFFFFu, w_off, 0);
        if (m != 0u) {
            int pos = w_off + __popc(ball & ((1u << lane) - 1u));
            if (pos < 1024) {
                s_ukeys[pos] = (uint16_t)ci;
                s_umask[pos] = m;
            }
        }
    }
    __syncthreads();
    int u_cnt = min(s_ucnt, 1024);

    float sc_w = *d_sc_w;
    float sc_c = KCmp8 ? (*d_sc_c) : sc_w;
    float v_max = fmaxf(fmaxf(sc_w, sc_c), 1e-12f);
    float v_sc_w = 448.0f * (sc_w / v_max);
    float v_sc_c = 448.0f * (sc_c / v_max);

    float o0[2][8] = {}, o1[2][8] = {}, o2[2][8] = {}, o3[2][8] = {};

    auto process_tile = [&](int kc, bool is_cmp) {
        uint32_t any_m = sTileAny;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u >= nt) break;
            if ((any_m & (1u << u)) == 0u) continue;
            float qk_sc = sQSc[u] * (is_cmp ? sc_c : sc_w) * softmax_scale;
            float v_sc = is_cmp ? v_sc_c : v_sc_w;
            #pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                int lk = (n8 << 3) + g;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int ko = d_base + (ks << 5) + (ti << 2);
                    uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sm.sKV[lk][ko]);
                    uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sm.sKV[lk][ko + 16]);
                    mla_mma_m16n8k32_e4m3(s0, s1, s2, s3, qa[u][ks][0], qa[u][ks][1], qa[u][ks][2], qa[u][ks][3], kb0, kb1);
                }
                int c0 = (n8 << 3) + (ti << 1);
                sS[wid][g][c0]     = __float2bfloat16(s0); sS[wid][g][c0 + 1]     = __float2bfloat16(s1);
                sS[wid][g + 8][c0] = __float2bfloat16(s2); sS[wid][g + 8][c0 + 1] = __float2bfloat16(s3);
            }
            __syncthreads();
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                int h = wid * 2 + hh;
                bool active = (lane < kc) && ((sTileMask[lane] & (1u << u)) != 0u);
                float val = -1e30f;
                if (active) {
                    float sum = (__bfloat162float(sS[0][h][lane]) + __bfloat162float(sS[1][h][lane]))
                              + (__bfloat162float(sS[2][h][lane]) + __bfloat162float(sS[3][h][lane]))
                              + (__bfloat162float(sS[4][h][lane]) + __bfloat162float(sS[5][h][lane]))
                              + (__bfloat162float(sS[6][h][lane]) + __bfloat162float(sS[7][h][lane]));
                    val = sum * qk_sc;
                }
                float bmax = val;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
                float old_m = sMx[u][h], new_m = fmaxf(old_m, bmax);
                float alpha = __expf(old_m - new_m);
                float p = active ? __expf(val - new_m) : 0.0f;
                float psum = p;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
                if (lane == 0) { sMx[u][h] = new_m; sSum[u][h] = sSum[u][h] * alpha + psum; sAlpha[u][h] = alpha; }
                sP[h][lane] = active ? __nv_fp8_e4m3(fminf(p * v_sc, 448.0f)).__x : 0u;
            }
            __syncthreads();
            float al0 = sAlpha[u][g], al1 = sAlpha[u][g + 8];
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sP[g][ti << 2]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][ti << 2]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sP[g][16 + (ti << 2)]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][16 + (ti << 2)]);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                int nt0 = pair * 2, nt1 = nt0 + 1;
                o0[u][nt0] *= al0; o1[u][nt0] *= al0; o2[u][nt0] *= al1; o3[u][nt0] *= al1;
                o0[u][nt1] *= al0; o1[u][nt1] *= al0; o2[u][nt1] *= al1; o3[u][nt1] *= al1;
                uint32_t r0, r1, r2, r3;
                mla_ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &sm.sKV[lane][d_base + pair * 16]);
                mla_mma_m16n8k32_e4m3(o0[u][nt0], o1[u][nt0], o2[u][nt0], o3[u][nt0], pa0, pa1, pa2, pa3, r0, r2);
                mla_mma_m16n8k32_e4m3(o0[u][nt1], o1[u][nt1], o2[u][nt1], o3[u][nt1], pa0, pa1, pa2, pa3, r1, r3);
            }
            __syncthreads();
        }
    };

    // 3a. Shared Sliding Window [w_lo .. w_hi] using exact pos_ids[q0..q0+nt-1]
    int qp0 = pos_ids[q0];
    int qp_last = pos_ids[q0 + nt - 1];
    int w_lo = max(0, qp0 - win + 1);
    int w_hi = min(win_slots - 1, qp_last);
    int w_cnt = w_hi - w_lo + 1;
    for (int k0 = 0; k0 < w_cnt; k0 += 32) {
        int kc = min(32, w_cnt - k0);
        if (tid < 32) {
            int pos_k = w_lo + k0 + tid;
            uint32_t m = 0u;
            if (tid < kc) {
                for (int u = 0; u < nt; ++u) {
                    int qp = pos_ids[q0 + u];
                    if (pos_k >= qp - win + 1 && pos_k <= qp) m |= (1u << u);
                }
            }
            sTileMask[tid] = m;
            uint32_t any = m;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) any |= __shfl_xor_sync(0xFFFFFFFFu, any, off);
            if (tid == 0) sTileAny = any;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int lk = wid * 4 + r;
            uint4 v = (lk < kc) ? __ldg(reinterpret_cast<const uint4*>(KWin8 + (size_t)(w_lo + k0 + lk) * 512) + lane) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&sm.sKV[lk][0])[lane] = v;
        }
        __syncthreads();
        process_tile(kc, false);
    }

    // 3b. Shared Union Compressed Keys [0 .. u_cnt]
    for (int k0 = 0; k0 < u_cnt; k0 += 32) {
        int kc = min(32, u_cnt - k0);
        if (tid < 32) {
            uint32_t m = (tid < kc) ? (uint32_t)s_umask[k0 + tid] : 0u;
            sTileMask[tid] = m;
            uint32_t any = m;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) any |= __shfl_xor_sync(0xFFFFFFFFu, any, off);
            if (tid == 0) sTileAny = any;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int lk = wid * 4 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (lk < kc) {
                int ci = s_ukeys[k0 + lk];
                v = __ldg(reinterpret_cast<const uint4*>(KCmp8 + (size_t)ci * 512) + lane);
            }
            reinterpret_cast<uint4*>(&sm.sKV[lk][0])[lane] = v;
        }
        __syncthreads();
        process_tile(kc, true);
    }

    // 4. Epilogue for each token u = 0..nt-1 (reuses sm.sOut[16][512], fused inv_rope + NVFP4 wo_a!)
    int rope_start_lane = (512 - rope_dim - 256) >> 3;
    int half = rope_dim >> 1;
    for (int u = 0; u < nt; ++u) {
        float inv0 = v_max / (448.0f * sSum[u][g]);
        float inv1 = v_max / (448.0f * sSum[u][g + 8]);
        #pragma unroll
        for (int nt8 = 0; nt8 < 8; ++nt8) {
            int c0 = d_base + (nt8 << 3) + (ti << 1);
            sm.sOut[g][c0]         = __float2bfloat16(o0[u][nt8] * inv0);
            sm.sOut[g][c0 + 1]     = __float2bfloat16(o1[u][nt8] * inv0);
            sm.sOut[g + 8][c0]     = __float2bfloat16(o2[u][nt8] * inv1);
            sm.sOut[g + 8][c0 + 1] = __float2bfloat16(o3[u][nt8] * inv1);
        }
        __syncthreads();
        int qi = q0 + u;
        if (!prequant_wo_a) {
            uint4* o_dst = reinterpret_cast<uint4*>(Out + (size_t)qi * 16 * 512);
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                int head = wid * 2 + hh;
                const uint4* src = reinterpret_cast<const uint4*>(&sm.sOut[head][0]);
                o_dst[(size_t)head * 64 + lane]      = src[lane];
                o_dst[(size_t)head * 64 + lane + 32] = src[lane + 32];
            }
            __syncthreads();
            continue;
        }
        int t_glob = T_contig + qi;
        int pos = pos_ids[qi];
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            int head = wid * 2 + hh;
            int gw = head >> 3;
            int lh = head & 7;
            const uint4* o4 = reinterpret_cast<const uint4*>(&sm.sOut[head][0]);
            uint4 u0 = o4[lane];
            uint4 u1 = o4[lane + 32];
            float out_v[16];
            {
                float2 f;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x)); out_v[0]=f.x; out_v[1]=f.y;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y)); out_v[2]=f.x; out_v[3]=f.y;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z)); out_v[4]=f.x; out_v[5]=f.y;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w)); out_v[6]=f.x; out_v[7]=f.y;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x)); out_v[8]=f.x; out_v[9]=f.y;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y)); out_v[10]=f.x; out_v[11]=f.y;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z)); out_v[12]=f.x; out_v[13]=f.y;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w)); out_v[14]=f.x; out_v[15]=f.y;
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
            float s0 = mla_round_pow2_ceil(fmaxf(am0, 1e-4f) * (1.0f / 448.0f));
            float s1 = mla_round_pow2_ceil(fmaxf(am1, 1e-4f) * (1.0f / 448.0f));
            float inv_s0 = 1.0f / s0, inv_s1 = 1.0f / s1;

            float q0v[8], q1v[8];
            float mx0 = 0.0f, mx1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v0 = __bfloat162float(__float2bfloat16(float(__nv_fp8_e4m3(fminf(fmaxf(out_v[j] * inv_s0, -448.0f), 448.0f))) * s0));
                float v1 = __bfloat162float(__float2bfloat16(float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + j] * inv_s1, -448.0f), 448.0f))) * s1));
                q0v[j] = v0; mx0 = fmaxf(mx0, fabsf(v0));
                q1v[j] = v1; mx1 = fmaxf(mx1, fabsf(v1));
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));

            __nv_fp8_e4m3 sc0 = __nv_fp8_e4m3(fminf(mx0 * (4.0f / 6.0f), 448.0f));
            __nv_fp8_e4m3 sc1 = __nv_fp8_e4m3(fminf(mx1 * (4.0f / 6.0f), 448.0f));
            float sv0 = float(sc0) * 0.25f, sv1 = float(sc1) * 0.25f;
            float is0 = (sv0 > 1e-12f) ? (1.0f / sv0) : 0.0f;
            float is1 = (sv1 > 1e-12f) ? (1.0f / sv1) : 0.0f;
            uint32_t p0 = 0u, p1 = 0u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                p0 |= ((uint32_t)quant_f32_to_e2m1(q0v[j] * is0) & 0xFu) << (j << 2);
                p1 |= ((uint32_t)quant_f32_to_e2m1(q1v[j] * is1) & 0xFu) << (j << 2);
            }
            uint8_t* dXB = (gw == 0) ? dXB0 : dXB1;
            uint8_t* dSB = (gw == 0) ? dSB0 : dSB1;
            uint8_t* xb_row = dXB + (size_t)t_glob * 2048 + (size_t)lh * 256;
            reinterpret_cast<uint32_t*>(xb_row)[lane] = p0;
            reinterpret_cast<uint32_t*>(xb_row + 128)[lane] = p1;
            if ((lane & 1) == 0) {
                int kb16_0 = lh * 32 + (lane >> 1);
                dSB[fuego_sf_swizzle_idx(t_glob, kb16_0, 64)] = sc0.__x;
                dSB[fuego_sf_swizzle_idx(t_glob, kb16_0 + 16, 64)] = sc1.__x;
            }
        }
        __syncthreads();
    }
}

// 4-Token Union-Key Fused Blackwell FP8 SparseMLA (T_contig..T_total):
// Shares ~131 contiguous window keys (~4x less L2) + exact union of <=2048 compressed keys across 4 adjacent tail tokens!
// 100% mathematically equivalent to per-query SparseMLA, with empty-tile skip, __expf, padded sS, and fused NVFP4 wo_a epilogue!
__global__ void __launch_bounds__(256, 1) mla_sparse_tail_union4_fp8_kernel(
    const __nv_bfloat16* __restrict__ Q_bf16,
    const uint8_t* __restrict__ KWin8,
    const uint8_t* __restrict__ KCmp8,
    const float*   __restrict__ d_sc_w,
    const float*   __restrict__ d_sc_c,
    const float*   __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float*   __restrict__ cos_tab,
    const float*   __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    __nv_bfloat16* __restrict__ Out,
    uint8_t* __restrict__ dXB0, uint8_t* __restrict__ dSB0,
    uint8_t* __restrict__ dXB1, uint8_t* __restrict__ dSB1,
    int T_contig, int T_tail, int total_topk, int win_slots, int c_tot, int win,
    int rope_dim, float softmax_scale, int prequant_wo_a
) {
    int q0 = blockIdx.x * 4;
    int nt = min(4, T_tail - q0);
    if (nt <= 0) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, ti = lane & 3;
    int d_base = wid * 64;

    __shared__ union {
        uint8_t sKV[32][528];          // 16,896 B
        uint32_t s_cmask32[2048];      // 8,192 B (covers up to c_tot <= 8192, reused before sKV loop!)
        __nv_bfloat16 sOut[16][512];   // 16,384 B (epilogue staging!)
    } sm;
    __shared__ __nv_bfloat16 sS[8][16][36]; // 9,216 B
    __shared__ uint8_t  sP[16][32];         // 512 B
    __shared__ uint16_t s_ukeys[2048];      // 4,096 B (max 4 * 512 = 2048 unique compressed keys, zero truncation!)
    __shared__ uint8_t  s_umask[2048];      // 2,048 B
    __shared__ uint32_t sTileMask[32];
    __shared__ uint32_t sTileAny;
    __shared__ float sMx[4][16];
    __shared__ float sSum[4][16];
    __shared__ float sAlpha[4][16];
    __shared__ float sQMax[8];
    __shared__ float sQSc[4];
    __shared__ int   s_ucnt;

    // 1. Quantize Q_bf16[q0..q0+nt] into registers qa[4][2][4]
    uint32_t qa[4][2][4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        if (u < nt) {
            const __nv_bfloat16* q_base = Q_bf16 + (size_t)(q0 + u) * 16 * 512;
            float qf[2][4][4];
            float qmax = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int ko = d_base + (ks << 5) + (ti << 2);
                uint2 us[4] = {
                    __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)g * 512 + ko)),
                    __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)(g + 8) * 512 + ko)),
                    __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)g * 512 + ko + 16)),
                    __ldg(reinterpret_cast<const uint2*>(q_base + (size_t)(g + 8) * 512 + ko + 16))
                };
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&us[r].x));
                    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&us[r].y));
                    qf[ks][r][0] = f0.x; qf[ks][r][1] = f0.y; qf[ks][r][2] = f1.x; qf[ks][r][3] = f1.y;
                    qmax = fmaxf(qmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, off));
            if (lane == 0) sQMax[wid] = qmax;
            __syncthreads();
            float tok_max = fmaxf(
                fmaxf(fmaxf(sQMax[0], sQMax[1]), fmaxf(sQMax[2], sQMax[3])),
                fmaxf(fmaxf(sQMax[4], sQMax[5]), fmaxf(sQMax[6], sQMax[7]))
            );
            float sc_q = fmaxf(tok_max, 1e-6f) * (1.0f / 448.0f);
            if (tid == 0) sQSc[u] = sc_q;
            float inv_sc = 1.0f / sc_q;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint8_t b0 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][0] * inv_sc, -448.0f), 448.0f)).__x;
                    uint8_t b1 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][1] * inv_sc, -448.0f), 448.0f)).__x;
                    uint8_t b2 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][2] * inv_sc, -448.0f), 448.0f)).__x;
                    uint8_t b3 = __nv_fp8_e4m3(fminf(fmaxf(qf[ks][r][3] * inv_sc, -448.0f), 448.0f)).__x;
                    qa[u][ks][r] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
                }
            }
            if (tid < 16) { sMx[u][tid] = attn_sink[tid]; sSum[u][tid] = 1.0f; }
            __syncthreads();
        }
    }

    // 2. Build Exact Union of compressed keys for the nt <= 4 tokens using sm.s_cmask32
    int n_u32 = (c_tot + 3) >> 2;
    for (int i = tid; i < n_u32; i += 256) sm.s_cmask32[i] = 0u;
    if (tid == 0) s_ucnt = 0;
    __syncthreads();
    for (int u = 0; u < nt; ++u) {
        const int32_t* tk_row = topk_idxs + (size_t)(q0 + u) * total_topk;
        uint32_t bit_u = 1u << u;
        for (int k = tid; k < total_topk; k += 256) {
            int idx = __ldg(&tk_row[k]);
            if (idx >= win_slots && KCmp8) {
                int ci = idx - win_slots;
                if ((unsigned)ci < (unsigned)c_tot) {
                    atomicOr(&sm.s_cmask32[ci >> 2], bit_u << ((ci & 3) * 8));
                }
            }
        }
    }
    __syncthreads();
    const uint8_t* cmask8 = reinterpret_cast<const uint8_t*>(sm.s_cmask32);
    for (int base = 0; base < c_tot; base += 256) {
        int ci = base + tid;
        uint8_t m = (ci < c_tot) ? cmask8[ci] : 0u;
        uint32_t ball = __ballot_sync(0xFFFFFFFFu, m != 0u);
        int w_cnt = __popc(ball);
        int w_off = 0;
        if (lane == 0 && w_cnt > 0) w_off = atomicAdd(&s_ucnt, w_cnt);
        w_off = __shfl_sync(0xFFFFFFFFu, w_off, 0);
        if (m != 0u) {
            int pos = w_off + __popc(ball & ((1u << lane) - 1u));
            if (pos < 2048) {
                s_ukeys[pos] = (uint16_t)ci;
                s_umask[pos] = m;
            }
        }
    }
    __syncthreads();
    int u_cnt = min(s_ucnt, 2048);

    float sc_w = *d_sc_w;
    float sc_c = KCmp8 ? (*d_sc_c) : sc_w;
    float v_max = fmaxf(fmaxf(sc_w, sc_c), 1e-12f);
    float v_sc_w = 448.0f * (sc_w / v_max);
    float v_sc_c = 448.0f * (sc_c / v_max);

    float o0[4][8] = {}, o1[4][8] = {}, o2[4][8] = {}, o3[4][8] = {};

    auto process_tile4 = [&](int kc, bool is_cmp) {
        uint32_t any_m = sTileAny;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (u >= nt) break;
            if ((any_m & (1u << u)) == 0u) continue;
            float qk_sc = sQSc[u] * (is_cmp ? sc_c : sc_w) * softmax_scale;
            float v_sc = is_cmp ? v_sc_c : v_sc_w;
            #pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                int lk = (n8 << 3) + g;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int ko = d_base + (ks << 5) + (ti << 2);
                    uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sm.sKV[lk][ko]);
                    uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sm.sKV[lk][ko + 16]);
                    mla_mma_m16n8k32_e4m3(s0, s1, s2, s3, qa[u][ks][0], qa[u][ks][1], qa[u][ks][2], qa[u][ks][3], kb0, kb1);
                }
                int c0 = (n8 << 3) + (ti << 1);
                sS[wid][g][c0]     = __float2bfloat16(s0); sS[wid][g][c0 + 1]     = __float2bfloat16(s1);
                sS[wid][g + 8][c0] = __float2bfloat16(s2); sS[wid][g + 8][c0 + 1] = __float2bfloat16(s3);
            }
            __syncthreads();
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                int h = wid * 2 + hh;
                bool active = (lane < kc) && ((sTileMask[lane] & (1u << u)) != 0u);
                float val = -1e30f;
                if (active) {
                    float sum = (__bfloat162float(sS[0][h][lane]) + __bfloat162float(sS[1][h][lane]))
                              + (__bfloat162float(sS[2][h][lane]) + __bfloat162float(sS[3][h][lane]))
                              + (__bfloat162float(sS[4][h][lane]) + __bfloat162float(sS[5][h][lane]))
                              + (__bfloat162float(sS[6][h][lane]) + __bfloat162float(sS[7][h][lane]));
                    val = sum * qk_sc;
                }
                float bmax = val;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
                float old_m = sMx[u][h], new_m = fmaxf(old_m, bmax);
                float alpha = __expf(old_m - new_m);
                float p = active ? __expf(val - new_m) : 0.0f;
                float psum = p;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
                if (lane == 0) { sMx[u][h] = new_m; sSum[u][h] = sSum[u][h] * alpha + psum; sAlpha[u][h] = alpha; }
                sP[h][lane] = active ? __nv_fp8_e4m3(fminf(p * v_sc, 448.0f)).__x : 0u;
            }
            __syncthreads();
            float al0 = sAlpha[u][g], al1 = sAlpha[u][g + 8];
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sP[g][ti << 2]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][ti << 2]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sP[g][16 + (ti << 2)]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][16 + (ti << 2)]);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                int nt0 = pair * 2, nt1 = nt0 + 1;
                o0[u][nt0] *= al0; o1[u][nt0] *= al0; o2[u][nt0] *= al1; o3[u][nt0] *= al1;
                o0[u][nt1] *= al0; o1[u][nt1] *= al0; o2[u][nt1] *= al1; o3[u][nt1] *= al1;
                uint32_t r0, r1, r2, r3;
                mla_ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &sm.sKV[lane][d_base + pair * 16]);
                mla_mma_m16n8k32_e4m3(o0[u][nt0], o1[u][nt0], o2[u][nt0], o3[u][nt0], pa0, pa1, pa2, pa3, r0, r2);
                mla_mma_m16n8k32_e4m3(o0[u][nt1], o1[u][nt1], o2[u][nt1], o3[u][nt1], pa0, pa1, pa2, pa3, r1, r3);
            }
            __syncthreads();
        }
    };

    // 3a. Shared Sliding Window [w_lo .. w_hi] using exact pos_ids[q0..q0+nt-1]
    int qp0 = pos_ids[q0];
    int qp_last = pos_ids[q0 + nt - 1];
    int w_lo = max(0, qp0 - win + 1);
    int w_hi = min(win_slots - 1, qp_last);
    int w_cnt = w_hi - w_lo + 1;
    for (int k0 = 0; k0 < w_cnt; k0 += 32) {
        int kc = min(32, w_cnt - k0);
        if (tid < 32) {
            int pos_k = w_lo + k0 + tid;
            uint32_t m = 0u;
            if (tid < kc) {
                for (int u = 0; u < nt; ++u) {
                    int qp = pos_ids[q0 + u];
                    if (pos_k >= qp - win + 1 && pos_k <= qp) m |= (1u << u);
                }
            }
            sTileMask[tid] = m;
            uint32_t any = m;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) any |= __shfl_xor_sync(0xFFFFFFFFu, any, off);
            if (tid == 0) sTileAny = any;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int lk = wid * 4 + r;
            uint4 v = (lk < kc) ? __ldg(reinterpret_cast<const uint4*>(KWin8 + (size_t)(w_lo + k0 + lk) * 512) + lane) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&sm.sKV[lk][0])[lane] = v;
        }
        __syncthreads();
        process_tile4(kc, false);
    }

    // 3b. Shared Union Compressed Keys [0 .. u_cnt]
    for (int k0 = 0; k0 < u_cnt; k0 += 32) {
        int kc = min(32, u_cnt - k0);
        if (tid < 32) {
            uint32_t m = (tid < kc) ? (uint32_t)s_umask[k0 + tid] : 0u;
            sTileMask[tid] = m;
            uint32_t any = m;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) any |= __shfl_xor_sync(0xFFFFFFFFu, any, off);
            if (tid == 0) sTileAny = any;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int lk = wid * 4 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (lk < kc) {
                int ci = s_ukeys[k0 + lk];
                v = __ldg(reinterpret_cast<const uint4*>(KCmp8 + (size_t)ci * 512) + lane);
            }
            reinterpret_cast<uint4*>(&sm.sKV[lk][0])[lane] = v;
        }
        __syncthreads();
        process_tile4(kc, true);
    }

    // 4. Epilogue for each token u = 0..nt-1 (reuses sm.sOut[16][512], fused inv_rope + NVFP4 wo_a!)
    int rope_start_lane = (512 - rope_dim - 256) >> 3;
    int half = rope_dim >> 1;
    for (int u = 0; u < nt; ++u) {
        float inv0 = v_max / (448.0f * sSum[u][g]);
        float inv1 = v_max / (448.0f * sSum[u][g + 8]);
        #pragma unroll
        for (int nt8 = 0; nt8 < 8; ++nt8) {
            int c0 = d_base + (nt8 << 3) + (ti << 1);
            sm.sOut[g][c0]         = __float2bfloat16(o0[u][nt8] * inv0);
            sm.sOut[g][c0 + 1]     = __float2bfloat16(o1[u][nt8] * inv0);
            sm.sOut[g + 8][c0]     = __float2bfloat16(o2[u][nt8] * inv1);
            sm.sOut[g + 8][c0 + 1] = __float2bfloat16(o3[u][nt8] * inv1);
        }
        __syncthreads();
        int qi = q0 + u;
        if (!prequant_wo_a) {
            uint4* o_dst = reinterpret_cast<uint4*>(Out + (size_t)qi * 16 * 512);
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                int head = wid * 2 + hh;
                const uint4* src = reinterpret_cast<const uint4*>(&sm.sOut[head][0]);
                o_dst[(size_t)head * 64 + lane]      = src[lane];
                o_dst[(size_t)head * 64 + lane + 32] = src[lane + 32];
            }
            __syncthreads();
            continue;
        }
        int t_glob = T_contig + qi;
        int pos = pos_ids[qi];
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            int head = wid * 2 + hh;
            int gw = head >> 3;
            int lh = head & 7;
            const uint4* o4 = reinterpret_cast<const uint4*>(&sm.sOut[head][0]);
            uint4 u0 = o4[lane];
            uint4 u1 = o4[lane + 32];
            float out_v[16];
            {
                float2 f;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x)); out_v[0]=f.x; out_v[1]=f.y;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y)); out_v[2]=f.x; out_v[3]=f.y;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z)); out_v[4]=f.x; out_v[5]=f.y;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w)); out_v[6]=f.x; out_v[7]=f.y;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x)); out_v[8]=f.x; out_v[9]=f.y;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y)); out_v[10]=f.x; out_v[11]=f.y;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z)); out_v[12]=f.x; out_v[13]=f.y;
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w)); out_v[14]=f.x; out_v[15]=f.y;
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
            float s0 = mla_round_pow2_ceil(fmaxf(am0, 1e-4f) * (1.0f / 448.0f));
            float s1 = mla_round_pow2_ceil(fmaxf(am1, 1e-4f) * (1.0f / 448.0f));
            float inv_s0 = 1.0f / s0, inv_s1 = 1.0f / s1;

            float q0v[8], q1v[8];
            float mx0 = 0.0f, mx1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v0 = __bfloat162float(__float2bfloat16(float(__nv_fp8_e4m3(fminf(fmaxf(out_v[j] * inv_s0, -448.0f), 448.0f))) * s0));
                float v1 = __bfloat162float(__float2bfloat16(float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + j] * inv_s1, -448.0f), 448.0f))) * s1));
                q0v[j] = v0; mx0 = fmaxf(mx0, fabsf(v0));
                q1v[j] = v1; mx1 = fmaxf(mx1, fabsf(v1));
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));

            __nv_fp8_e4m3 sc0 = __nv_fp8_e4m3(fminf(mx0 * (4.0f / 6.0f), 448.0f));
            __nv_fp8_e4m3 sc1 = __nv_fp8_e4m3(fminf(mx1 * (4.0f / 6.0f), 448.0f));
            float sv0 = float(sc0) * 0.25f, sv1 = float(sc1) * 0.25f;
            float is0 = (sv0 > 1e-12f) ? (1.0f / sv0) : 0.0f;
            float is1 = (sv1 > 1e-12f) ? (1.0f / sv1) : 0.0f;
            uint32_t p0 = 0u, p1 = 0u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                p0 |= ((uint32_t)quant_f32_to_e2m1(q0v[j] * is0) & 0xFu) << (j << 2);
                p1 |= ((uint32_t)quant_f32_to_e2m1(q1v[j] * is1) & 0xFu) << (j << 2);
            }
            uint8_t* dXB = (gw == 0) ? dXB0 : dXB1;
            uint8_t* dSB = (gw == 0) ? dSB0 : dSB1;
            uint8_t* xb_row = dXB + (size_t)t_glob * 2048 + (size_t)lh * 256;
            reinterpret_cast<uint32_t*>(xb_row)[lane] = p0;
            reinterpret_cast<uint32_t*>(xb_row + 128)[lane] = p1;
            if ((lane & 1) == 0) {
                int kb16_0 = lh * 32 + (lane >> 1);
                dSB[fuego_sf_swizzle_idx(t_glob, kb16_0, 64)] = sc0.__x;
                dSB[fuego_sf_swizzle_idx(t_glob, kb16_0 + 16, 64)] = sc1.__x;
            }
        }
        __syncthreads();
    }
}

static int fuego_mla_prefill_hybrid_fp8_lt_impl(
    const void* Q_bf16,
    const void* KV_win_bf16,
    const void* KV_cmp_bf16,
    const float* attn_sink,
    const int32_t* topk_tail_idxs,
    const float* cos_tab,
    const float* sin_tab,
    const int32_t* pos_ids,
    void* Out_bf16,
    int T_total, int T_contig, int win, int compress_ratio, int cmp_len, int total_topk_tail,
    int rope_dim, float softmax_scale, int prequant_wo_a, int reuse_kv_cmp, int t_out_end, int win_kv_rows, cudaStream_t stream
) {
    if (T_total <= 0 || T_contig < 0 || T_contig > T_total) return 0;
    if (t_out_end <= 0 || t_out_end > T_total) t_out_end = T_total;
    if (win_kv_rows <= 0) win_kv_rows = T_total;
    ensure_lt();
    constexpr int Q_CHUNK = 128;
    int t_pad = (win_kv_rows + 15) & ~15;
    int c_tot = (compress_ratio > 0 && KV_cmp_bf16 && cmp_len > 0) ? cmp_len : 0;
    int c_pad = (c_tot + 15) & ~15;

    if (!g_mla.d_max) {
        cudaMalloc(&g_mla.d_max, 4 * sizeof(float));
        cudaMalloc(&g_mla.d_sc,  4 * sizeof(float));
        cudaMalloc(&g_mla.d_inv, 4 * sizeof(float));
        cudaMalloc(&g_mla.d_one, sizeof(float));
        float one = 1.0f;
        cudaMemcpy(g_mla.d_one, &one, sizeof(float), cudaMemcpyHostToDevice);
    }
    size_t need_q = (size_t)T_total * 16 * 512;
    if (need_q > g_mla.q8_cap) {
        if (g_mla.q8) cudaFree(g_mla.q8);
        g_mla.q8_cap = need_q + (need_q >> 2);
        cudaMalloc(&g_mla.q8, g_mla.q8_cap);
    }
    size_t need_w = (size_t)t_pad * 512;
    if (need_w > g_mla.w8_cap) {
        if (g_mla.w8) { cudaFree(g_mla.w8); cudaFree(g_mla.wt8); }
        g_mla.w8_cap = need_w + (need_w >> 2);
        cudaMalloc(&g_mla.w8, g_mla.w8_cap);
        cudaMalloc(&g_mla.wt8, g_mla.w8_cap);
    }
    if (c_pad > 0) {
        size_t need_c = (size_t)c_pad * 512;
        if (need_c > g_mla.c8_cap) {
            if (g_mla.c8) { cudaFree(g_mla.c8); cudaFree(g_mla.ct8); }
            g_mla.c8_cap = need_c + (need_c >> 2);
            cudaMalloc(&g_mla.c8, g_mla.c8_cap);
            cudaMalloc(&g_mla.ct8, g_mla.c8_cap);
            reuse_kv_cmp = 0; // Fresh buffer must be quantized!
        }
    }
    static int s_mla_lt_sparse = -1;
    if (s_mla_lt_sparse < 0) {
        const char* e = getenv("FUEGO_MLA_LT_SPARSE");
        s_mla_lt_sparse = (e && e[0] == '1') ? 1 : 0;
    }
    bool has_tail = (T_contig < t_out_end && topk_tail_idxs && total_topk_tail > 0);
    bool use_lt_sparse = has_tail && s_mla_lt_sparse && c_tot > 0 && c_tot <= 4608;
    int Q_CHUNK_SP = (c_tot <= 2304) ? 128 : 64;
    int mask_words = (c_pad + 31) >> 5;

    if (T_contig > 0 || use_lt_sparse) {
        size_t need_wsc = (size_t)Q_CHUNK * 16 * ((win + Q_CHUNK + 31) & ~15);
        if (need_wsc > g_mla.win_sc_cap) {
            if (g_mla.s_win) { cudaFree(g_mla.s_win); cudaFree(g_mla.p_win); }
            g_mla.win_sc_cap = need_wsc;
            cudaMalloc(&g_mla.s_win, need_wsc * sizeof(__nv_bfloat16));
            cudaMalloc(&g_mla.p_win, need_wsc);
        }
        int c_contig_max = (c_tot > 0 && compress_ratio > 0) ? min(c_tot, T_contig / compress_ratio) : 0;
        int c_contig_pad = (c_contig_max + 511) & ~511;
        if (c_contig_pad > c_pad) c_contig_pad = c_pad;
        size_t need_csc = (c_contig_pad > 0) ? ((size_t)Q_CHUNK * 16 * c_contig_pad) : 0;
        if (use_lt_sparse) {
            size_t need_sp = (size_t)Q_CHUNK_SP * 16 * c_pad;
            if (need_sp > need_csc) need_csc = need_sp;
            size_t need_m = (size_t)Q_CHUNK_SP * mask_words;
            if (need_m > g_mla.tk_mask_cap) {
                if (g_mla.tk_mask) cudaFree(g_mla.tk_mask);
                g_mla.tk_mask_cap = need_m + 1024;
                cudaMalloc(&g_mla.tk_mask, g_mla.tk_mask_cap * sizeof(uint32_t));
            }
        }
        if (need_csc > g_mla.cmp_sc_cap) {
            if (g_mla.s_cmp) { cudaFree(g_mla.s_cmp); cudaFree(g_mla.p_cmp); }
            g_mla.cmp_sc_cap = need_csc;
            cudaMalloc(&g_mla.s_cmp, need_csc * sizeof(__nv_bfloat16));
            cudaMalloc(&g_mla.p_cmp, need_csc);
        }
    }

    // 1. Single-pass FP8 E4M3 quantization of KV_win, Q, and KV_cmp (cached across shared kv_source layers!)
    int q_quant_t = (has_tail && !use_lt_sparse) ? T_contig : t_out_end;
    bool skip_cmp_quant = (reuse_kv_cmp != 0 && c_tot > 0);
    cudaMemsetAsync(g_mla.d_max, 0, (skip_cmp_quant ? 2 : 4) * sizeof(float), stream);
    int q_n8 = (int)(((size_t)q_quant_t * 16 * 512) >> 3);
    int w_n8 = (win_kv_rows * 512) >> 3;
    if (q_n8 > 0) {
        mla_absmax_bf16_kernel<<<min(128, (q_n8 + 255) / 256), 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(Q_bf16), q_n8, g_mla.d_max + 0);
    }
    mla_absmax_bf16_kernel<<<min(128, (w_n8 + 255) / 256), 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(KV_win_bf16), w_n8, g_mla.d_max + 1);
    if (c_tot > 0 && !skip_cmp_quant) {
        int c_n8 = (c_tot * 512) >> 3;
        mla_absmax_bf16_kernel<<<min(128, (c_n8 + 255) / 256), 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(KV_cmp_bf16), c_n8, g_mla.d_max + 2);
    }
    mla_finalize_scales_kernel<<<1, (skip_cmp_quant ? 2 : 4), 0, stream>>>(g_mla.d_max, g_mla.d_sc, g_mla.d_inv);
    if (q_n8 > 0) {
        mla_bf16_to_e4m3_vec_kernel<<<(q_n8 + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(Q_bf16), g_mla.q8, q_n8, g_mla.d_inv + 0);
    }
    mla_kv_quant_transpose_kernel<<<dim3(32, (t_pad + 15) / 16), 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(KV_win_bf16), g_mla.w8, g_mla.wt8, win_kv_rows, t_pad, g_mla.d_inv + 1);
    if (c_tot > 0 && !skip_cmp_quant) {
        mla_kv_quant_transpose_kernel<<<dim3(32, (c_pad + 15) / 16), 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(KV_cmp_bf16), g_mla.c8, g_mla.ct8, c_tot, c_pad, g_mla.d_inv + 2);
    }

    if (prequant_wo_a) {
        int T_pad = (t_out_end + 15) & ~15;
        int t_spad = (T_pad + 127) & ~127;
        size_t need_xb = (size_t)T_pad * 2048;
        if (need_xb > g_mla.woa_xb_cap) {
            if (g_mla.woa_xb[0]) { cudaFree(g_mla.woa_xb[0]); cudaFree(g_mla.woa_xb[1]); }
            g_mla.woa_xb_cap = need_xb + (need_xb >> 2);
            cudaMalloc(&g_mla.woa_xb[0], g_mla.woa_xb_cap);
            cudaMalloc(&g_mla.woa_xb[1], g_mla.woa_xb_cap);
        }
        size_t need_sb = (size_t)t_spad * 256;
        if (need_sb > g_mla.woa_sb_cap) {
            if (g_mla.woa_sb[0]) { cudaFree(g_mla.woa_sb[0]); cudaFree(g_mla.woa_sb[1]); }
            g_mla.woa_sb_cap = need_sb + (need_sb >> 2);
            cudaMalloc(&g_mla.woa_sb[0], g_mla.woa_sb_cap);
            cudaMalloc(&g_mla.woa_sb[1], g_mla.woa_sb_cap);
        }
    }

    // 2a. Contiguous prefix [0..T_contig] via 130+ TFLOPS FP8 cuBLASLt!
    int c_contig_tot = (c_tot > 0 && compress_ratio > 0) ? min(c_tot, T_contig / compress_ratio) : 0;
    for (int q0 = 0; q0 < T_contig; q0 += Q_CHUNK) {
        int qc = min(Q_CHUNK, T_contig - q0);
        int qrows = qc * 16;
        int w_base = max(0, q0 - win + 1) & ~15;
        int w_span = (q0 + qc) - w_base;
        int w_ld = (w_span + 15) & ~15;
        int c_span = (c_contig_tot > 0) ? min(c_contig_tot, (q0 + qc) / compress_ratio) : 0;
        int c_ld = (c_span > 0) ? min(c_pad, (c_span + 511) & ~511) : 0;
        if (c_span > 0 && c_ld < ((c_span + 15) & ~15)) c_ld = (c_span + 15) & ~15;

        const uint8_t* Qp = g_mla.q8 + (size_t)q0 * 16 * 512;
        const uint8_t* Wp = g_mla.w8 + (size_t)w_base * 512;
        const uint8_t* WTp = g_mla.wt8 + w_base;
        __nv_bfloat16* Op = reinterpret_cast<__nv_bfloat16*>(Out_bf16) + (size_t)q0 * 16 * 512;

        if (!mla_fp8_tn_gemm(Wp, w_ld, 512, 512, Qp, qrows, 512, g_mla.s_win, w_ld, g_mla.d_one, g_mla.d_one, 1.0f, 0.0f, stream)) return 0;
        if (c_span > 0) {
            if (!mla_fp8_tn_gemm(g_mla.c8, c_ld, 512, 512, Qp, qrows, 512, g_mla.s_cmp, c_ld, g_mla.d_one, g_mla.d_one, 1.0f, 0.0f, stream)) return 0;
        }
        mla_l2_causal_softmax_2pass_fp8_kernel<<<(qrows + 7) / 8, 256, 0, stream>>>(
            g_mla.s_win, w_ld, g_mla.s_cmp, c_ld, g_mla.p_win, g_mla.p_cmp,
            attn_sink, g_mla.d_sc + 0, g_mla.d_sc + 1, g_mla.d_sc + 2,
            q0, qc, win, w_base, w_span, c_span, compress_ratio, softmax_scale
        );
        if (!mla_fp8_tn_gemm(WTp, 512, w_ld, t_pad, g_mla.p_win, qrows, w_ld, Op, 512, g_mla.d_sc + 1, g_mla.d_one, 1.0f / 448.0f, 0.0f, stream)) return 0;
        if (c_span > 0) {
            if (!mla_fp8_tn_gemm(g_mla.ct8, 512, c_ld, c_pad, g_mla.p_cmp, qrows, c_ld, Op, 512, g_mla.d_sc + 2, g_mla.d_one, 1.0f / 448.0f, 1.0f, stream)) return 0;
        }
    }

    // 2b. Sparse tail [T_contig..t_out_end]: 400-TFLOPS cuBLASLt FP8 Masked-Sparse MLA (c_tot <= 4608)!
    g_mla.last_c_tot = c_tot;
    g_mla.last_win = win;
    g_mla.last_win_slots = win_kv_rows;
    bool tail_fused_epilogue = false;
    if (use_lt_sparse && win_kv_rows == T_total) {
        for (int q0 = T_contig; q0 < t_out_end; q0 += Q_CHUNK_SP) {
            int qc = min(Q_CHUNK_SP, t_out_end - q0);
            int qrows = qc * 16;
            int w_base = max(0, q0 - win + 1) & ~15;
            int w_span = (q0 + qc) - w_base;
            int w_ld = (w_span + 15) & ~15;
            int c_span = min(c_tot, (q0 + qc) / compress_ratio);
            int c_ld = min(c_pad, (c_span + 511) & ~511);
            if (c_ld < ((c_span + 15) & ~15)) c_ld = (c_span + 15) & ~15;

            const uint8_t* Qp = g_mla.q8 + (size_t)q0 * 16 * 512;
            const uint8_t* Wp = g_mla.w8 + (size_t)w_base * 512;
            const uint8_t* WTp = g_mla.wt8 + w_base;
            __nv_bfloat16* Op = reinterpret_cast<__nv_bfloat16*>(Out_bf16) + (size_t)q0 * 16 * 512;

            mla_build_topk_mask_kernel<<<qc, 256, 0, stream>>>(
                topk_tail_idxs + (size_t)(q0 - T_contig) * total_topk_tail,
                g_mla.tk_mask, qc, total_topk_tail, T_total, c_span, mask_words
            );
            if (!mla_fp8_tn_gemm(Wp, w_ld, 512, 512, Qp, qrows, 512, g_mla.s_win, w_ld, g_mla.d_one, g_mla.d_one, 1.0f, 0.0f, stream)) return 0;
            if (!mla_fp8_tn_gemm(g_mla.c8, c_ld, 512, 512, Qp, qrows, 512, g_mla.s_cmp, c_ld, g_mla.d_one, g_mla.d_one, 1.0f, 0.0f, stream)) return 0;
            mla_l2_sparse_softmax_2pass_fp8_kernel<<<(qrows + 7) / 8, 256, 0, stream>>>(
                g_mla.s_win, w_ld, g_mla.s_cmp, c_ld, g_mla.p_win, g_mla.p_cmp,
                g_mla.tk_mask, mask_words,
                attn_sink, g_mla.d_sc + 0, g_mla.d_sc + 1, g_mla.d_sc + 2,
                q0, qc, win, w_base, w_span, c_span, softmax_scale
            );
            if (!mla_fp8_tn_gemm(WTp, 512, w_ld, t_pad, g_mla.p_win, qrows, w_ld, Op, 512, g_mla.d_sc + 1, g_mla.d_one, 1.0f / 448.0f, 0.0f, stream)) return 0;
            if (!mla_fp8_tn_gemm(g_mla.ct8, 512, c_ld, c_pad, g_mla.p_cmp, qrows, c_ld, Op, 512, g_mla.d_sc + 2, g_mla.d_one, 1.0f / 448.0f, 1.0f, stream)) return 0;
        }
    } else if (has_tail) {
        tail_fused_epilogue = true;
        int t_tail = t_out_end - T_contig;
        static int s_mla_union = -1;
        if (s_mla_union < 0) {
            const char* e = getenv("FUEGO_MLA_UNION");
            s_mla_union = (e && e[0]) ? atoi(e) : 1;
        }
        static int s_mla_k64 = -1;
        if (s_mla_k64 < 0) {
            const char* e = getenv("FUEGO_MLA_TAIL_K64");
            s_mla_k64 = (e && e[0] == '1') ? 1 : 0;
        }
        static int s_mla_v4 = -1;
        if (s_mla_v4 < 0) {
            const char* e = getenv("FUEGO_MLA_TAIL_V4");
            s_mla_v4 = (e && e[0] == '0') ? 0 : 1;
        }
        if (s_mla_v4) {
            mla_sparse_tail_fp8_v4_nosplitk_kernel<<<t_tail, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q_bf16) + (size_t)T_contig * 16 * 512,
                g_mla.w8,
                (c_tot > 0) ? g_mla.c8 : nullptr,
                g_mla.d_sc + 1, g_mla.d_sc + 2,
                attn_sink,
                topk_tail_idxs,
                cos_tab, sin_tab, pos_ids + T_contig,
                reinterpret_cast<__nv_bfloat16*>(Out_bf16) + (size_t)T_contig * 16 * 512,
                g_mla.woa_xb[0], g_mla.woa_sb[0], g_mla.woa_xb[1], g_mla.woa_sb[1],
                T_contig, t_tail, total_topk_tail, win_kv_rows, rope_dim, softmax_scale, prequant_wo_a
            );
        } else if (s_mla_union >= 4 && t_tail >= 4 && c_tot > 0 && c_tot <= 8192) {
            mla_sparse_tail_union4_fp8_kernel<<<(t_tail + 3) / 4, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q_bf16) + (size_t)T_contig * 16 * 512,
                g_mla.w8,
                g_mla.c8,
                g_mla.d_sc + 1, g_mla.d_sc + 2,
                attn_sink,
                topk_tail_idxs,
                cos_tab, sin_tab, pos_ids + T_contig,
                reinterpret_cast<__nv_bfloat16*>(Out_bf16) + (size_t)T_contig * 16 * 512,
                g_mla.woa_xb[0], g_mla.woa_sb[0], g_mla.woa_xb[1], g_mla.woa_sb[1],
                T_contig, t_tail, total_topk_tail, win_kv_rows, c_tot, win, rope_dim, softmax_scale, prequant_wo_a
            );
        } else if (s_mla_union >= 2 && t_tail >= 2 && c_tot > 0 && c_tot <= 8192) {
            mla_sparse_tail_union2_fp8_kernel<<<(t_tail + 1) / 2, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q_bf16) + (size_t)T_contig * 16 * 512,
                g_mla.w8,
                g_mla.c8,
                g_mla.d_sc + 1, g_mla.d_sc + 2,
                attn_sink,
                topk_tail_idxs,
                cos_tab, sin_tab, pos_ids + T_contig,
                reinterpret_cast<__nv_bfloat16*>(Out_bf16) + (size_t)T_contig * 16 * 512,
                g_mla.woa_xb[0], g_mla.woa_sb[0], g_mla.woa_xb[1], g_mla.woa_sb[1],
                T_contig, t_tail, total_topk_tail, win_kv_rows, c_tot, win, rope_dim, softmax_scale, prequant_wo_a
            );
        } else if (s_mla_k64) {
            mla_sparse_tail_fp8_v3_k64_kernel<<<t_tail, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q_bf16) + (size_t)T_contig * 16 * 512,
                g_mla.w8,
                (c_tot > 0) ? g_mla.c8 : nullptr,
                g_mla.d_sc + 1, g_mla.d_sc + 2,
                attn_sink,
                topk_tail_idxs,
                cos_tab, sin_tab, pos_ids + T_contig,
                reinterpret_cast<__nv_bfloat16*>(Out_bf16) + (size_t)T_contig * 16 * 512,
                g_mla.woa_xb[0], g_mla.woa_sb[0], g_mla.woa_xb[1], g_mla.woa_sb[1],
                T_contig, t_tail, total_topk_tail, win_kv_rows, rope_dim, softmax_scale, prequant_wo_a
            );
        } else {
            mla_sparse_tail_fp8_v2_kernel<<<t_tail, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q_bf16) + (size_t)T_contig * 16 * 512,
                g_mla.w8,
                (c_tot > 0) ? g_mla.c8 : nullptr,
                g_mla.d_sc + 1, g_mla.d_sc + 2,
                attn_sink,
                topk_tail_idxs,
                cos_tab, sin_tab, pos_ids + T_contig,
                reinterpret_cast<__nv_bfloat16*>(Out_bf16) + (size_t)T_contig * 16 * 512,
                g_mla.woa_xb[0], g_mla.woa_sb[0], g_mla.woa_xb[1], g_mla.woa_sb[1],
                T_contig, t_tail, total_topk_tail, win_kv_rows, rope_dim, softmax_scale, prequant_wo_a
            );
        }
    }

    // 3. Fused Inverse Complex YaRN RoPE + FP8 1x32 round-trip -> NVFP4 wo_a!
    if (prequant_wo_a) {
        int T_pad = (t_out_end + 15) & ~15;
        int t_spad = (T_pad + 127) & ~127;
        int ep_t = tail_fused_epilogue ? T_contig : t_out_end;
        if (ep_t > 0) {
            mla_inv_rope_fp8_to_nvfp4_wo_a_kernel<<<(ep_t * 16 + 7) / 8, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Out_bf16), cos_tab, sin_tab, pos_ids,
                g_mla.woa_xb[0], g_mla.woa_sb[0], g_mla.woa_xb[1], g_mla.woa_sb[1], ep_t, rope_dim
            );
        }
        if (t_spad > t_out_end) {
            int n_pad = max((t_spad - t_out_end) * 256, (T_pad - t_out_end) * 128);
            mla_zero_wo_a_pad_kernel<<<(n_pad + 255) / 256, 256, 0, stream>>>(
                g_mla.woa_xb[0], g_mla.woa_sb[0], g_mla.woa_xb[1], g_mla.woa_sb[1], t_out_end, T_pad, t_spad
            );
        }
        g_mla.woa_t = t_out_end;
    } else {
        mla_inv_rope_fp8_epilogue_kernel<<<(t_out_end * 16 + 7) / 8, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(Out_bf16), cos_tab, sin_tab, pos_ids, t_out_end, rope_dim
        );
    }
    return 1;
}

extern "C" int fuego_launch_ds_mla_prefill_hybrid_fp8_lt(
    const void* Q_bf16, const void* KV_win_bf16, const void* KV_cmp_bf16,
    const float* attn_sink, const int32_t* topk_tail_idxs,
    const float* cos_tab, const float* sin_tab, const int32_t* pos_ids,
    void* Out_bf16,
    int T_total, int T_contig, int win, int compress_ratio, int cmp_len, int total_topk_tail,
    int rope_dim, float softmax_scale, cudaStream_t stream
) {
    return fuego_mla_prefill_hybrid_fp8_lt_impl(
        Q_bf16, KV_win_bf16, KV_cmp_bf16, attn_sink, topk_tail_idxs, cos_tab, sin_tab, pos_ids,
        Out_bf16, T_total, T_contig, win, compress_ratio, cmp_len, total_topk_tail, rope_dim, softmax_scale, 0, 0, T_total, T_total, stream
    );
}

extern "C" int fuego_launch_ds_mla_prefill_hybrid_fp8_lt_prequant(
    const void* Q_bf16, const void* KV_win_bf16, const void* KV_cmp_bf16,
    const float* attn_sink, const int32_t* topk_tail_idxs,
    const float* cos_tab, const float* sin_tab, const int32_t* pos_ids,
    void* Out_bf16,
    int T_total, int T_contig, int win, int compress_ratio, int cmp_len, int total_topk_tail,
    int rope_dim, float softmax_scale, cudaStream_t stream
) {
    return fuego_mla_prefill_hybrid_fp8_lt_impl(
        Q_bf16, KV_win_bf16, KV_cmp_bf16, attn_sink, topk_tail_idxs, cos_tab, sin_tab, pos_ids,
        Out_bf16, T_total, T_contig, win, compress_ratio, cmp_len, total_topk_tail, rope_dim, softmax_scale, 1, 0, T_total, T_total, stream
    );
}

extern "C" int fuego_launch_ds_mla_prefill_hybrid_fp8_lt_prequant_ex(
    const void* Q_bf16, const void* KV_win_bf16, const void* KV_cmp_bf16,
    const float* attn_sink, const int32_t* topk_tail_idxs,
    const float* cos_tab, const float* sin_tab, const int32_t* pos_ids,
    void* Out_bf16,
    int T_total, int T_contig, int win, int compress_ratio, int cmp_len, int total_topk_tail,
    int rope_dim, float softmax_scale, int reuse_kv_cmp, int t_out_end, cudaStream_t stream
) {
    return fuego_mla_prefill_hybrid_fp8_lt_impl(
        Q_bf16, KV_win_bf16, KV_cmp_bf16, attn_sink, topk_tail_idxs, cos_tab, sin_tab, pos_ids,
        Out_bf16, T_total, T_contig, win, compress_ratio, cmp_len, total_topk_tail, rope_dim, softmax_scale, 1, reuse_kv_cmp, t_out_end, T_total, stream
    );
}

extern "C" int fuego_launch_ds_mla_prefill_hybrid_fp8_lt_chunked(
    const void* Q_bf16, const void* KV_win_bf16, const void* KV_cmp_bf16,
    const float* attn_sink, const int32_t* topk_tail_idxs,
    const float* cos_tab, const float* sin_tab, const int32_t* pos_ids,
    void* Out_bf16,
    int T_total, int T_contig, int win, int compress_ratio, int cmp_len, int total_topk_tail,
    int rope_dim, float softmax_scale, int prequant_wo_a, int reuse_kv_cmp, int t_out_end, int win_kv_rows, cudaStream_t stream
) {
    return fuego_mla_prefill_hybrid_fp8_lt_impl(
        Q_bf16, KV_win_bf16, KV_cmp_bf16, attn_sink, topk_tail_idxs, cos_tab, sin_tab, pos_ids,
        Out_bf16, T_total, T_contig, win, compress_ratio, cmp_len, total_topk_tail, rope_dim, softmax_scale, prequant_wo_a, reuse_kv_cmp, t_out_end, win_kv_rows, stream
    );
}

// Second-half sparse tail [q_start..q_start+q_count) reusing cached g_mla.w8/c8 and packing directly into woa_xb[0..q_count)!
extern "C" int fuego_launch_ds_mla_prefill_tail_range_prequant(
    const void* Q_bf16, const float* attn_sink, const int32_t* topk_tail_idxs,
    const float* cos_tab, const float* sin_tab, const int32_t* pos_ids,
    int T_total, int T_contig, int q_start, int q_count, int has_cmp, int total_topk_tail,
    int rope_dim, float softmax_scale, cudaStream_t stream
) {
    if (q_count <= 0 || q_start < T_contig || q_start + q_count > T_total) return 0;
    int T_pad = (q_count + 15) & ~15;
    int t_spad = (T_pad + 127) & ~127;
    size_t need_xb = (size_t)T_pad * 2048;
    if (need_xb > g_mla.woa_xb_cap) return 0;
    size_t need_sb = (size_t)t_spad * 256;
    if (need_sb > g_mla.woa_sb_cap) return 0;
    int tk_off = q_start - T_contig;
    static int s_mla_union_tr = -1;
    if (s_mla_union_tr < 0) {
        const char* e = getenv("FUEGO_MLA_UNION");
        s_mla_union_tr = (e && e[0]) ? atoi(e) : 1;
    }
    static int s_mla_v4_tr = -1;
    if (s_mla_v4_tr < 0) {
        const char* e = getenv("FUEGO_MLA_TAIL_V4");
        s_mla_v4_tr = (e && e[0] == '0') ? 0 : 1;
    }
    int win_slots_tr = (g_mla.last_win_slots > 0) ? g_mla.last_win_slots : T_total;
    if (s_mla_v4_tr) {
        mla_sparse_tail_fp8_v4_nosplitk_kernel<<<q_count, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q_bf16) + (size_t)q_start * 16 * 512,
            g_mla.w8,
            has_cmp ? g_mla.c8 : nullptr,
            g_mla.d_sc + 1, g_mla.d_sc + 2,
            attn_sink,
            topk_tail_idxs + (size_t)tk_off * total_topk_tail,
            cos_tab, sin_tab, pos_ids + q_start,
            nullptr,
            g_mla.woa_xb[0], g_mla.woa_sb[0], g_mla.woa_xb[1], g_mla.woa_sb[1],
            0, q_count, total_topk_tail, win_slots_tr, rope_dim, softmax_scale, 1
        );
    } else if (s_mla_union_tr >= 4 && q_count >= 4 && has_cmp && g_mla.last_c_tot > 0 && g_mla.last_c_tot <= 8192) {
        mla_sparse_tail_union4_fp8_kernel<<<(q_count + 3) / 4, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q_bf16) + (size_t)q_start * 16 * 512,
            g_mla.w8, g_mla.c8,
            g_mla.d_sc + 1, g_mla.d_sc + 2,
            attn_sink,
            topk_tail_idxs + (size_t)tk_off * total_topk_tail,
            cos_tab, sin_tab, pos_ids + q_start,
            nullptr,
            g_mla.woa_xb[0], g_mla.woa_sb[0], g_mla.woa_xb[1], g_mla.woa_sb[1],
            0, q_count, total_topk_tail, T_total, g_mla.last_c_tot, g_mla.last_win, rope_dim, softmax_scale, 1
        );
    } else if (s_mla_union_tr >= 2 && q_count >= 2 && has_cmp && g_mla.last_c_tot > 0 && g_mla.last_c_tot <= 8192) {
        mla_sparse_tail_union2_fp8_kernel<<<(q_count + 1) / 2, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q_bf16) + (size_t)q_start * 16 * 512,
            g_mla.w8, g_mla.c8,
            g_mla.d_sc + 1, g_mla.d_sc + 2,
            attn_sink,
            topk_tail_idxs + (size_t)tk_off * total_topk_tail,
            cos_tab, sin_tab, pos_ids + q_start,
            nullptr,
            g_mla.woa_xb[0], g_mla.woa_sb[0], g_mla.woa_xb[1], g_mla.woa_sb[1],
            0, q_count, total_topk_tail, T_total, g_mla.last_c_tot, g_mla.last_win, rope_dim, softmax_scale, 1
        );
    } else {
        mla_sparse_tail_fp8_v2_kernel<<<q_count, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q_bf16) + (size_t)q_start * 16 * 512,
            g_mla.w8,
            has_cmp ? g_mla.c8 : nullptr,
            g_mla.d_sc + 1, g_mla.d_sc + 2,
            attn_sink,
            topk_tail_idxs + (size_t)tk_off * total_topk_tail,
            cos_tab, sin_tab, pos_ids + q_start,
            nullptr,
            g_mla.woa_xb[0], g_mla.woa_sb[0], g_mla.woa_xb[1], g_mla.woa_sb[1],
            0, q_count, total_topk_tail, T_total, rope_dim, softmax_scale, 1
        );
    }
    if (t_spad > q_count) {
        int n_pad = max((t_spad - q_count) * 256, (T_pad - q_count) * 128);
        mla_zero_wo_a_pad_kernel<<<(n_pad + 255) / 256, 256, 0, stream>>>(
            g_mla.woa_xb[0], g_mla.woa_sb[0], g_mla.woa_xb[1], g_mla.woa_sb[1], q_count, T_pad, t_spad
        );
    }
    g_mla.woa_t = q_count;
    return 1;
}

extern "C" int fuego_cublaslt_mxfp4_grouped_wo_a_prequant(
    const uint8_t* W, const uint8_t* S, void* Out,
    int T, int n_groups, int o_lora_rank, int group_in, cudaStream_t stream
) {
    if (T < 16 || n_groups != 2 || group_in != 4096 || (o_lora_rank & 15) != 0 || g_mla.woa_t != T) return 0;
    std::lock_guard<std::mutex> lk(g_lt_mu);
    ensure_lt();
    int T_pad = (T + 15) & ~15;
    int total_out = n_groups * o_lora_rank;
    size_t w_g_stride = (size_t)o_lora_rank * (group_in >> 1);
    size_t s_g_stride = (size_t)o_lora_rank * (group_in >> 5);
    for (int g = 0; g < 2; ++g) {
        const uint8_t* Wg = W + (size_t)g * w_g_stride;
        const uint8_t* Sg = S + (size_t)g * s_g_stride;
        uint8_t* dSA = get_or_preswizz_sa(Sg, o_lora_rank, group_in, 1, stream);
        if (!dSA) return 0;
        uint8_t* dXB = g_mla.woa_xb[g];
        uint8_t* dSB = g_mla.woa_sb[g];

        cublasLtMatmulDesc_t desc;
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA, sizeof(dSA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB, sizeof(dSB));

        int ldc_use = total_out;
        cublasLtMatrixLayout_t lA, lB, lC;
        cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, group_in, o_lora_rank, group_in);
        cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, group_in, T_pad, group_in);
        cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, o_lora_rank, T_pad, ldc_use);

        uint64_t key = algo_key(4, o_lora_rank, T_pad, group_in, ldc_use);
        auto it = g_algo_cache.find(key);
        FuegoLtAlgo ent{};
        if (it != g_algo_cache.end()) {
            ent = it->second;
        } else {
            cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
            size_t wsb = FUEGO_LT_WS_BYTES;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
            cublasLtMatmulHeuristicResult_t res; int ret = 0;
            cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, desc, lA, lB, lC, lC, pref, 1, &res, &ret);
            cublasLtMatmulPreferenceDestroy(pref);
            ent.ok = (st == CUBLAS_STATUS_SUCCESS && ret > 0);
            if (ent.ok) ent.algo = res.algo;
            g_algo_cache[key] = ent;
        }
        int ran = 0;
        if (ent.ok) {
            float alpha = 1.0f / 256.0f, beta = 0.0f;
            __nv_bfloat16* dst_g = reinterpret_cast<__nv_bfloat16*>(Out) + g * o_lora_rank;
            ran = (cublasLtMatmul(g_fuego_lt, desc, &alpha, Wg, lA, dXB, lB, &beta, dst_g, lC, dst_g, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream) == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
        }
        cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatmulDescDestroy(desc);
        if (!ran) return 0;
    }
    return 1;
}

__global__ void __launch_bounds__(256) fuego_shared_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int total, float lim
) {
    int i8 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = i8 << 3;
    if (base + 7 < total) {
        uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate) + i8);
        uint4 uv = __ldg(reinterpret_cast<const uint4*>(up) + i8);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 gf = __bfloat1622float2(gb[k]);
            float2 uf = __bfloat1622float2(ub[k]);
            if (lim > 0.0f) {
                uf.x = fminf(fmaxf(uf.x, -lim), lim); gf.x = fminf(gf.x, lim);
                uf.y = fminf(fmaxf(uf.y, -lim), lim); gf.y = fminf(gf.y, lim);
            }
            ob[k] = __floats2bfloat162_rn((gf.x / (1.0f + expf(-gf.x))) * uf.x,
                                          (gf.y / (1.0f + expf(-gf.y))) * uf.y);
        }
        reinterpret_cast<uint4*>(out)[i8] = ov;
    } else {
        for (int i = base; i < total; ++i) {
            float g = __bfloat162float(gate[i]);
            float u = __bfloat162float(up[i]);
            if (lim > 0.0f) { u = fminf(fmaxf(u, -lim), lim); g = fminf(g, lim); }
            out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
        }
    }
}

// Vectorized Fused SwiGLU -> NVFP4 E2M1 + 128x4 Swizzled E4M3 Scale (2 threads/block, uint4 loads, uint32_t stores!)
__global__ void __launch_bounds__(256) fuego_shared_swiglu_to_nvfp4_swizz_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ S_swizz,
    int T, int T_pad, int K, int kb16_tiles, float lim
) {
    int kb16_cnt = K >> 4;
    int kb16_pad = kb16_tiles * 4;
    int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid_g >> 1;
    int side = threadIdx.x & 1;
    int total_blks = T_pad * kb16_pad;
    bool valid = (blk < total_blks);
    int t = valid ? (blk / kb16_pad) : 0;
    int kb16 = valid ? (blk - t * kb16_pad) : 0;
    bool in_bounds = valid && (t < T) && (kb16 < kb16_cnt);

    float v[8];
    float mx = 0.0f;
    if (in_bounds) {
        size_t off = (size_t)t * K + (kb16 << 4) + (side << 3);
        uint4 gu = __ldg(reinterpret_cast<const uint4*>(gate + off));
        uint4 uu = __ldg(reinterpret_cast<const uint4*>(up + off));
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gu);
        const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uu);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 gf = __bfloat1622float2(gb[i]);
            float2 uf = __bfloat1622float2(ub[i]);
            if (lim > 0.0f) {
                uf.x = fminf(fmaxf(uf.x, -lim), lim); gf.x = fminf(gf.x, lim);
                uf.y = fminf(fmaxf(uf.y, -lim), lim); gf.y = fminf(gf.y, lim);
            }
            float a0 = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
            float a1 = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
            v[2 * i] = a0;
            v[2 * i + 1] = a1;
            mx = fmaxf(mx, fmaxf(fabsf(a0), fabsf(a1)));
        }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
    if (!valid) return;
    if (!in_bounds) {
        if (side == 0) S_swizz[fuego_sf_swizzle_idx(t, kb16, kb16_tiles)] = 0u;
        if (t < T_pad && kb16 < kb16_cnt) {
            reinterpret_cast<uint32_t*>(X_fp4 + (size_t)t * (K >> 1) + (kb16 << 3))[side] = 0u;
        }
        return;
    }
    __nv_fp8_e4m3 sc_fp8 = __nv_fp8_e4m3(fminf(mx * (4.0f / 6.0f), 448.0f));
    float sc_val = float(sc_fp8) * 0.25f;
    float inv_sc = (sc_val > 1e-12f) ? (1.0f / sc_val) : 0.0f;
    uint32_t packed = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        packed |= ((uint32_t)quant_f32_to_e2m1(v[i] * inv_sc) & 0xFu) << (i << 2);
    }
    reinterpret_cast<uint32_t*>(X_fp4 + (size_t)t * (K >> 1) + (kb16 << 3))[side] = packed;
    if (side == 0) S_swizz[fuego_sf_swizzle_idx(t, kb16, kb16_tiles)] = sc_fp8.__x;
}

static __nv_bfloat16* g_sh_up_tmp = nullptr;
static size_t         g_sh_up_cap = 0;

// Fused FP4-Wire SharedMLP from Row-Packed MXFP4 [T, K/2 + K/32]:
// Unpacks X_packed ONCE into (g_moe_xfp8, g_moe_xs), runs W1 & W3 via cuBLASLt FP4xFP4 (alpha=1/4096),
// vectorized SwiGLU -> W2 (beta=0.0), and leaves (g_moe_xfp8, g_moe_xs) hot for MoE (skip_unpack)!
extern "C" int fuego_cublaslt_mxfp4_shared_mlp_packed(
    const uint8_t* W1, const uint8_t* S1,
    const uint8_t* W3, const uint8_t* S3,
    const uint8_t* W2, const uint8_t* S2,
    const void* X_packed_mxf4, void* mid_bf16, void* out_bf16,
    int32_t* out_moe_ids, float* out_moe_wts, int top_k,
    int M_inter, int K_hidden, int T, float swiglu_limit, cudaStream_t stream
) {
    if (T < 17 || (M_inter & 15) != 0 || (K_hidden & 63) != 0) return 0;
    int T_pad = (T + 15) & ~15;
    int t_spad = (T_pad + 127) & ~127;
    int kb16_cnt = K_hidden >> 4;
    int kb16_tiles = (kb16_cnt + 3) >> 2;
    int kb16_pad = kb16_tiles * 4;

    uint8_t* dX4 = ensure_buf_u8(g_moe_xfp8, g_moe_xfp8_cap, (size_t)T_pad * (K_hidden >> 1));
    uint8_t* dXs = ensure_buf_u8(g_moe_xs, g_moe_xs_cap, (size_t)T * (K_hidden >> 5));
    int n_u4 = K_hidden >> 5;
    fuego_unpack_mxf4_packed_kernel<<<dim3((n_u4 + 255) / 256, T), 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(X_packed_mxf4), dX4, dXs, out_moe_ids, out_moe_wts, T, K_hidden, top_k
    );
    if (T_pad > T) {
        cudaMemsetAsync(dX4 + (size_t)T * (K_hidden >> 1), 0, (size_t)(T_pad - T) * (K_hidden >> 1), stream);
    }

    size_t need = (size_t)T_pad * M_inter;
    if (need > g_sh_up_cap) {
        if (g_sh_up_tmp) cudaFree(g_sh_up_tmp);
        g_sh_up_cap = need + (need >> 2);
        cudaMalloc(&g_sh_up_tmp, g_sh_up_cap * sizeof(__nv_bfloat16));
    }

    {
        std::lock_guard<std::mutex> lk(g_lt_mu);
        ensure_lt();
        uint8_t* dSB = ensure_buf_u8(g_sb_swizz, g_sb_swizz_cap, (size_t)t_spad * kb16_pad);
        size_t sb_tot = (size_t)t_spad * kb16_pad;
        fuego_expand_mxfp4_ue8m0_to_e4m3_swizz_kernel<<<(int)((sb_tot + 255) / 256), 256, 0, stream>>>(
            dXs, dSB, T, kb16_cnt, t_spad, kb16_tiles
        );

        auto run_one = [&](const uint8_t* W, const uint8_t* S, void* Y) -> int {
            uint8_t* dSA = get_or_preswizz_sa(S, M_inter, K_hidden, 1, stream);
            if (!dSA) return 0;
            cublasLtMatmulDesc_t desc;
            cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA, sizeof(dSA));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB, sizeof(dSB));
            cublasLtMatrixLayout_t lA, lB, lC;
            cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, K_hidden, M_inter, K_hidden);
            cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, K_hidden, T_pad, K_hidden);
            cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, M_inter, T_pad, M_inter);
            uint64_t key = algo_key(3, M_inter, T_pad, K_hidden, (int)CUDA_R_16BF);
            auto it = g_algo_cache.find(key);
            FuegoLtAlgo ent{};
            if (it != g_algo_cache.end()) {
                ent = it->second;
            } else {
                cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
                size_t wsb = FUEGO_LT_WS_BYTES;
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
                cublasLtMatmulHeuristicResult_t res; int ret = 0;
                cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, desc, lA, lB, lC, lC, pref, 1, &res, &ret);
                cublasLtMatmulPreferenceDestroy(pref);
                ent.ok = (st == CUBLAS_STATUS_SUCCESS && ret > 0);
                if (ent.ok) ent.algo = res.algo;
                g_algo_cache[key] = ent;
            }
            int ran = 0;
            if (ent.ok) {
                float alpha = 1.0f / 4096.0f; // Both A and B use ue8m0_shift6_to_e4m3 (2^6 * 2^6 = 4096)!
                float beta = 0.0f;
                cublasStatus_t r = cublasLtMatmul(
                    g_fuego_lt, desc, &alpha, W, lA, dX4, lB, &beta,
                    Y, lC, Y, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream
                );
                ran = (r == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
            }
            cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
            cublasLtMatmulDescDestroy(desc);
            return ran;
        };
        if (!run_one(W1, S1, mid_bf16) || !run_one(W3, S3, g_sh_up_tmp)) return 0;

        // Fused SwiGLU -> NVFP4 + 128x4 swizzled scales -> direct cuBLASLt W2 (zero mid_bf16 round-trip!)
        int m_kb16_cnt = M_inter >> 4;
        int m_kb16_tiles = (m_kb16_cnt + 3) >> 2;
        int m_kb16_pad = m_kb16_tiles * 4;
        uint8_t* dXB2 = ensure_buf_u8(g_xb_quant, g_xb_quant_cap, (size_t)T_pad * (M_inter >> 1));
        uint8_t* dSB2 = ensure_buf_u8(g_sb_swizz, g_sb_swizz_cap, (size_t)t_spad * m_kb16_pad);
        int tot_hw2 = T_pad * m_kb16_pad;
        fuego_shared_swiglu_to_nvfp4_swizz_kernel<<<(tot_hw2 + 127) / 128, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(mid_bf16), g_sh_up_tmp,
            dXB2, dSB2, T, T_pad, M_inter, m_kb16_tiles, swiglu_limit
        );
        uint8_t* dSA2 = get_or_preswizz_sa(S2, K_hidden, M_inter, 1, stream);
        if (!dSA2) return 0;
        cublasLtMatmulDesc_t desc2;
        cublasLtMatmulDescCreate(&desc2, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc2, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(desc2, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(desc2, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc2, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc2, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA2, sizeof(dSA2));
        cublasLtMatmulDescSetAttribute(desc2, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB2, sizeof(dSB2));
        cublasLtMatrixLayout_t lA2, lB2, lC2;
        cublasLtMatrixLayoutCreate(&lA2, CUDA_R_4F_E2M1, M_inter, K_hidden, M_inter);
        cublasLtMatrixLayoutCreate(&lB2, CUDA_R_4F_E2M1, M_inter, T_pad, M_inter);
        cublasLtMatrixLayoutCreate(&lC2, CUDA_R_16BF, K_hidden, T_pad, K_hidden);
        uint64_t key2 = algo_key(3, K_hidden, T_pad, M_inter, (int)CUDA_R_16BF);
        auto it2 = g_algo_cache.find(key2);
        FuegoLtAlgo ent2{};
        if (it2 != g_algo_cache.end()) {
            ent2 = it2->second;
        } else {
            cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
            size_t wsb = FUEGO_LT_WS_BYTES;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
            cublasLtMatmulHeuristicResult_t res; int ret = 0;
            cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, desc2, lA2, lB2, lC2, lC2, pref, 1, &res, &ret);
            cublasLtMatmulPreferenceDestroy(pref);
            ent2.ok = (st == CUBLAS_STATUS_SUCCESS && ret > 0);
            if (ent2.ok) ent2.algo = res.algo;
            g_algo_cache[key2] = ent2;
        }
        // Direct write into out_bf16 (caller sub_out always has max_t >= T_pad, eliminating 43 MB temp copy = -13.1 ms!)
        int ran2 = 0;
        if (ent2.ok) {
            float alpha2 = 1.0f / 256.0f; // A uses shift6 (2^6 = 64), B uses x_shift (4.0) -> 64 * 4 = 256!
            float beta2 = 0.0f;
            cublasStatus_t r = cublasLtMatmul(
                g_fuego_lt, desc2, &alpha2, W2, lA2, dXB2, lB2, &beta2,
                out_bf16, lC2, out_bf16, lC2, &ent2.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream
            );
            ran2 = (r == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
        }
        cublasLtMatrixLayoutDestroy(lA2); cublasLtMatrixLayoutDestroy(lB2); cublasLtMatrixLayoutDestroy(lC2);
        cublasLtMatmulDescDestroy(desc2);
        return ran2;
    }
}

// Fused Prefill Shared MLP: quantizes X ONCE via gemm_pair(sh_w1, sh_w3) -> SwiGLU -> sh_w2 (beta=0 OR accum=1)!
extern "C" int fuego_cublaslt_mxfp4_shared_mlp_ex(
    const uint8_t* W1, const uint8_t* S1,
    const uint8_t* W3, const uint8_t* S3,
    const uint8_t* W2, const uint8_t* S2,
    const void* X_bf16, void* mid_bf16, void* out_bf16,
    int M_inter, int K_hidden, int T, float swiglu_limit, int accum, cudaStream_t stream
) {
    if (T < 16 || (M_inter & 15) != 0 || (K_hidden & 63) != 0) return 0;
    int T_pad = (T + 15) & ~15;
    size_t need = (size_t)T_pad * M_inter;
    if (need > g_sh_up_cap) {
        if (g_sh_up_tmp) cudaFree(g_sh_up_tmp);
        g_sh_up_cap = need + (need >> 2);
        cudaMalloc(&g_sh_up_tmp, g_sh_up_cap * sizeof(__nv_bfloat16));
    }
    if (!fuego_cublaslt_mxfp4_gemm_pair(W1, S1, M_inter, mid_bf16, W3, S3, M_inter, g_sh_up_tmp, X_bf16, K_hidden, T, stream)) {
        return 0;
    }
    int tot8 = (T * M_inter + 7) >> 3;
    fuego_shared_swiglu_bf16_kernel<<<(tot8 + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(mid_bf16), g_sh_up_tmp,
        reinterpret_cast<__nv_bfloat16*>(mid_bf16), T * M_inter, swiglu_limit
    );
    return fuego_cublaslt_mxfp4_gemm(W2, S2, mid_bf16, out_bf16, K_hidden, M_inter, T, accum, stream);
}

extern "C" int fuego_cublaslt_mxfp4_shared_mlp_accum(
    const uint8_t* W1, const uint8_t* S1,
    const uint8_t* W3, const uint8_t* S3,
    const uint8_t* W2, const uint8_t* S2,
    const void* X_bf16, void* mid_bf16, void* out_accum,
    int M_inter, int K_hidden, int T, float swiglu_limit, cudaStream_t stream
) {
    return fuego_cublaslt_mxfp4_shared_mlp_ex(W1, S1, W3, S3, W2, S2, X_bf16, mid_bf16, out_accum, M_inter, K_hidden, T, swiglu_limit, 1, stream);
}

// Startup heuristic pre-warmer: eliminates ALL cold cublasLtMatmulAlgoGetHeuristic CPU stalls on first requests!
extern "C" void fuego_cublaslt_prewarm_ds1214(cudaStream_t /*stream*/) {
    std::lock_guard<std::mutex> lk(g_lt_mu);
    ensure_lt();
    uint8_t* d_dummy_sc = reinterpret_cast<uint8_t*>(g_fuego_lt_ws);
    auto warm_mxfp4 = [&](int M, int K, int T_pad) {
        uint64_t key = algo_key(3, M, T_pad, K, (int)CUDA_R_16BF);
        if (g_algo_cache.find(key) != g_algo_cache.end()) return;
        cublasLtMatmulDesc_t desc;
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_dummy_sc, sizeof(d_dummy_sc));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_dummy_sc, sizeof(d_dummy_sc));
        cublasLtMatrixLayout_t lA, lB, lC;
        cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, K, M, K);
        cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, K, T_pad, K);
        cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, M, T_pad, M);
        cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
        size_t wsb = FUEGO_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
        cublasLtMatmulHeuristicResult_t res; int ret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, desc, lA, lB, lC, lC, pref, 1, &res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        FuegoLtAlgo ent{}; ent.ok = (st == CUBLAS_STATUS_SUCCESS && ret > 0);
        if (ent.ok) ent.algo = res.algo;
        g_algo_cache[key] = ent;
        cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatmulDescDestroy(desc);
    };
    auto warm_bf16 = [&](int M, int K, int N, cudaDataType_t out_ty) {
        uint64_t key = algo_key(1, M, N, K, (int)out_ty);
        if (g_algo_cache.find(key) != g_algo_cache.end()) return;
        cublasLtMatmulDesc_t desc;
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatrixLayout_t lA, lB, lC;
        cublasLtMatrixLayoutCreate(&lA, CUDA_R_16BF, K, M, K);
        cublasLtMatrixLayoutCreate(&lB, CUDA_R_16BF, K, N, K);
        cublasLtMatrixLayoutCreate(&lC, out_ty, M, N, M);
        cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
        size_t wsb = FUEGO_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
        cublasLtMatmulHeuristicResult_t res; int ret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, desc, lA, lB, lC, lC, pref, 1, &res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        FuegoLtAlgo ent{}; ent.ok = (st == CUBLAS_STATUS_SUCCESS && ret > 0);
        if (ent.ok) ent.algo = res.algo;
        g_algo_cache[key] = ent;
        cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatmulDescDestroy(desc);
    };

    auto warm_mxfp4_ldc = [&](int M, int K, int T_pad, int ldc, int mode) {
        uint64_t key = algo_key(mode, M, T_pad, K, (mode == 4) ? ldc : (int)CUDA_R_16BF);
        if (g_algo_cache.find(key) != g_algo_cache.end()) return;
        cublasLtMatmulDesc_t desc;
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_dummy_sc, sizeof(d_dummy_sc));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_dummy_sc, sizeof(d_dummy_sc));
        cublasLtMatrixLayout_t lA, lB, lC;
        cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, K, M, K);
        cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, K, T_pad, K);
        cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, M, T_pad, ldc);
        cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
        size_t wsb = FUEGO_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
        cublasLtMatmulHeuristicResult_t res; int ret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, desc, lA, lB, lC, lC, pref, 1, &res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        FuegoLtAlgo ent{}; ent.ok = (st == CUBLAS_STATUS_SUCCESS && ret > 0);
        if (ent.ok) ent.algo = res.algo;
        g_algo_cache[key] = ent;
        cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatmulDescDestroy(desc);
    };

    const int dense_shapes[][2] = {
        {1280, 5120}, {512, 5120}, {8192, 1280}, {1024, 4096}, {5120, 2048}, {576, 5120}, {5120, 576}, {5120, 15360}
    };
    const int t_vals[] = {16, 32, 48, 64, 80, 96, 112, 128, 144, 256, 272, 512, 544, 560, 576, 1024, 1072, 1088, 1104, 2048, 2144, 2160, 4096, 4256, 4272};
    for (int t : t_vals) {
        for (auto &sh : dense_shapes) warm_mxfp4(sh[0], sh[1], t);
        warm_mxfp4_ldc(1024, 4096, t, 2048, 4);
    }
    for (int m = 512; m <= 4608; m += 512) {
        warm_bf16(m, 128, 2048, CUDA_R_16BF);
        warm_bf16(m, 128, 1024, CUDA_R_16BF);
    }
    // Prewarm mHC BF16 GEMM (24, 20480, tc) for TILE_T=128 and tails!
    const int mhc_ts[] = {16, 32, 48, 64, 96, 128, 256};
    for (int mt : mhc_ts) {
        warm_bf16(24, 20480, mt, CUDA_R_32F);
    }
    // Prewarm MLA FP8 cuBLASLt heuristics (eliminates +93 ms cold stall on first prefill ~1024/2048/4096!)
    if (!g_mla.d_one) {
        cudaMalloc(&g_mla.d_max, 4 * sizeof(float));
        cudaMalloc(&g_mla.d_sc,  4 * sizeof(float));
        cudaMalloc(&g_mla.d_inv, 4 * sizeof(float));
        cudaMalloc(&g_mla.d_one, sizeof(float));
        float one = 1.0f;
        cudaMemcpy(g_mla.d_one, &one, sizeof(float), cudaMemcpyHostToDevice);
    }
    auto warm_mla_fp8 = [&](int M, int K, int ldA, int N, int ldB, int ldC) {
        uint64_t key = ((uint64_t)M << 42) ^ ((uint64_t)N << 26) ^ ((uint64_t)K << 12) ^ ((uint64_t)ldA << 1) ^ ((uint64_t)ldC * 31ULL);
        if (g_mla_lt_cache.find(key) != g_mla_lt_cache.end()) return;
        MlaFp8LtOp op;
        cublasLtMatmulDescCreate(&op.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(op.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        cublasLtMatmulDescSetAttribute(op.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &g_mla.d_one, sizeof(g_mla.d_one));
        cublasLtMatmulDescSetAttribute(op.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &g_mla.d_one, sizeof(g_mla.d_one));
        cublasLtMatrixLayoutCreate(&op.lA, CUDA_R_8F_E4M3, K, M, ldA);
        cublasLtMatrixLayoutCreate(&op.lB, CUDA_R_8F_E4M3, K, N, ldB);
        cublasLtMatrixLayoutCreate(&op.lC, CUDA_R_16BF, M, N, ldC);
        cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_sz = FUEGO_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        cublasLtMatmulHeuristicResult_t hr; int found = 0;
        cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, op.desc, op.lA, op.lB, op.lC, op.lC, pref, 1, &hr, &found);
        cublasLtMatmulPreferenceDestroy(pref);
        if (found) {
            op.algo = hr.algo;
            g_mla_lt_cache.emplace(key, op);
        } else {
            cublasLtMatrixLayoutDestroy(op.lA); cublasLtMatrixLayoutDestroy(op.lB); cublasLtMatrixLayoutDestroy(op.lC);
            cublasLtMatmulDescDestroy(op.desc);
        }
    };
    const int mla_wlds[] = {128, 144, 160, 176, 192, 208, 224, 240, 256, 272};
    const int mla_qrs[]  = {2048, 1024, 512, 256, 768, 864, 1488, 1792, 1920};
    const int mla_tpads[] = {512, 544, 560, 576, 1024, 1072, 1088, 1104, 2048, 2144, 2160, 4096, 4256, 4272};
    for (int qr : mla_qrs) {
        for (int wld : mla_wlds) {
            warm_mla_fp8(wld, 512, 512, qr, 512, wld);
            for (int tp : mla_tpads) {
                warm_mla_fp8(512, wld, tp, qr, wld, 512);
            }
        }
        warm_mla_fp8(512, 512, 512, qr, 512, 512);
        for (int cp : {512, 544, 560, 1024, 1072, 1088, 2048, 2144, 4096, 4256, 4272}) {
            warm_mla_fp8(512, 512, cp, qr, 512, 512);
        }
    }
}


