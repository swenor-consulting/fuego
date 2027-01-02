#include "magi2_common.cuh"
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <math_constants.h>
#include <stdio.h>

extern "C" int fuego_cublaslt_mxfp8_gemm(
    const void* W_fp8, const uint8_t* S_blk32x32, const void* X_bf16, void* Y_bf16,
    int M, int K, int T, int accum, cudaStream_t stream
);

namespace magi2 {

static cublasHandle_t g_cublas = nullptr;

static cublasStatus_t prepare_cublas(cudaStream_t stream, cublasHandle_t* out) {
    if (!g_cublas) {
        cublasHandle_t handle;
        cublasStatus_t st = cublasCreate(&handle);
        if (st != CUBLAS_STATUS_SUCCESS) return st;
        st = cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);
        if (st != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(handle);
            return st;
        }
        g_cublas = handle;
    }
    *out = g_cublas;
    return cublasSetStream(g_cublas, stream);
}

// Unpack signed INT4 [-8..+7] directly to exact FP8 E4M3 (ZERO precision loss — all ints in [-8..+7] are exact in E4M3!)
__global__ void unpack_int4_to_fp8_e4m3_kernel(
    const int8_t* __restrict__ Q,
    __nv_fp8_e4m3* __restrict__ Out,
    size_t total_bytes
) {
    size_t idx = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (idx >= total_bytes) return;
    if (idx + 3 < total_bytes) {
        uint32_t packed = *reinterpret_cast<const uint32_t*>(Q + idx);
        const int8_t* bytes = reinterpret_cast<const int8_t*>(&packed);
        uint8_t out_b[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int32_t v = static_cast<int32_t>(bytes[j]);
            int32_t lo = ((v & 15) ^ 8) - 8;
            int32_t hi = v >> 4;
            out_b[2 * j + 0] = __nv_cvt_float_to_fp8(float(lo), __NV_SATFINITE, __NV_E4M3);
            out_b[2 * j + 1] = __nv_cvt_float_to_fp8(float(hi), __NV_SATFINITE, __NV_E4M3);
        }
        *reinterpret_cast<uint2*>(Out + idx * 2) = *reinterpret_cast<const uint2*>(out_b);
    } else {
        for (size_t p = idx; p < total_bytes && p < idx + 4; ++p) {
            int32_t v = static_cast<int32_t>(Q[p]);
            int32_t lo = ((v & 15) ^ 8) - 8;
            int32_t hi = v >> 4;
            Out[p * 2 + 0] = __nv_fp8_e4m3(float(lo));
            Out[p * 2 + 1] = __nv_fp8_e4m3(float(hi));
        }
    }
}

// Multiply Y[m, n] by per-channel weight_scale[n] (optionally accumulating into dst!)
__global__ void scale_rows_bf16_kernel(
    const bf16* __restrict__ src,
    const float* __restrict__ scales,
    bf16* __restrict__ dst,
    int M, int N, int accum
) {
    int m = blockIdx.y;
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || n >= N) return;
    size_t idx = size_t(m) * N + n;
    float v = __bfloat162float(src[idx]) * scales[n];
    if (accum) v += __bfloat162float(dst[idx]);
    dst[idx] = __float2bfloat16(v);
}

// ---------------------------------------------------------------------------
// cuBLAS-Tiled Exact Online FlashAttention (GQA 8:1, D=128) + EXACT Sink!
// Uses cuBLAS Tensor Core GEMMs for Q@K^T and P@V.
// Tile: QT=1024 queries x KT=2048 keys (score tile = 8 MB FP32 + 4 MB BF16)
// ---------------------------------------------------------------------------
static constexpr int CB_QT = 1024;
static constexpr int CB_KT = 2048;

__global__ void cb_attn_init_state_kernel(
    float* __restrict__ m_buf,
    float* __restrict__ l_buf,
    float* __restrict__ o_buf,
    float sink_val,
    int q_len
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < q_len) {
        m_buf[i] = sink_val;
        l_buf[i] = 1.0f;
    }
    size_t tot = size_t(q_len) * 128;
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x; k < tot; k += size_t(gridDim.x) * blockDim.x) {
        o_buf[k] = 0.0f;
    }
}

// Online softmax update on score tile S[q_len, k_len] FP32 -> P[q_len, k_len] BF16 + updates (m, l, O_scale)
__global__ void cb_attn_online_softmax_kernel(
    const float* __restrict__ scores, // [q_len, k_len]
    bf16* __restrict__ probs_bf16,    // [q_len, k_len]
    float* __restrict__ m_buf,        // [q_len]
    float* __restrict__ l_buf,        // [q_len]
    float* __restrict__ o_buf,        // [q_len, 128]
    int q_len, int k_len, float scale
) {
    int r = blockIdx.x;
    if (r >= q_len) return;
    int tid = threadIdx.x; // 256 threads
    const float* s_row = scores + size_t(r) * k_len;
    bf16* p_row = probs_bf16 + size_t(r) * k_len;

    // 1. Row max
    float rmax = -CUDART_INF_F;
    for (int c = tid; c < k_len; c += blockDim.x) {
        rmax = fmaxf(rmax, s_row[c] * scale);
    }
    __shared__ float wp[8];
    rmax = warp_max(rmax);
    if ((tid & 31) == 0) wp[tid >> 5] = rmax;
    __syncthreads();
    __shared__ float s_m_new, s_alpha;
    if (tid < 32) {
        float t = (tid < 8) ? wp[tid] : -CUDART_INF_F;
        t = warp_max(t);
        if (tid == 0) {
            float m_old = m_buf[r];
            float m_new = fmaxf(m_old, t);
            s_m_new = m_new;
            s_alpha = expf(m_old - m_new);
            m_buf[r] = m_new;
        }
    }
    __syncthreads();
    float m_new = s_m_new;
    float alpha = s_alpha;

    // 2. Rescale O[r, 0..127] by alpha (first 128 threads!)
    if (tid < 128) {
        o_buf[size_t(r) * 128 + tid] *= alpha;
    }

    // 3. Exponentiate & cast to BF16 + sum
    float rsum = 0.0f;
    for (int c = tid; c < k_len; c += blockDim.x) {
        float p = expf(s_row[c] * scale - m_new);
        p_row[c] = __float2bfloat16(p);
        rsum += p;
    }
    rsum = warp_sum(rsum);
    if ((tid & 31) == 0) wp[tid >> 5] = rsum;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < 8) ? wp[tid] : 0.0f;
        t = warp_sum(t);
        if (tid == 0) {
            l_buf[r] = l_buf[r] * alpha + t;
        }
    }
}

__global__ void cb_attn_finalize_kernel(
    const float* __restrict__ o_buf, // [q_len, 128]
    const float* __restrict__ l_buf, // [q_len]
    bf16* __restrict__ out_seq,      // [rows, H_q, 128]
    int q0, int q_len, int H_q, int h_q
) {
    int r = blockIdx.x;
    int d = threadIdx.x; // 0..127
    if (r >= q_len) return;
    float inv_l = 1.0f / l_buf[r];
    out_seq[(size_t(q0 + r) * H_q + h_q) * 128 + d] = __float2bfloat16(o_buf[size_t(r) * 128 + d] * inv_l);
}

// Gather single head slice [rows, H, 128] -> contiguous [len, 128] BF16
__global__ void gather_head_slice_kernel(
    const bf16* __restrict__ src,
    bf16* __restrict__ dst,
    int start, int len, int H, int h
) {
    int r = blockIdx.x;
    int d = threadIdx.x; // 0..127
    if (r < len) {
        dst[size_t(r) * 128 + d] = src[(size_t(start + r) * H + h) * 128 + d];
    }
}

__global__ void bf16_to_f32_kernel(const bf16* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, bf16* __restrict__ dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void permute_rows_bf16_kernel(
    const bf16* __restrict__ src,
    const int32_t* __restrict__ idx_map,
    bf16* __restrict__ dst,
    int rows, int cols
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int sr = idx_map[r];
    const bf16* s = src + size_t(sr) * cols;
    bf16* d = dst + size_t(r) * cols;
    if ((cols & 7) == 0) {
        int q = cols >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(s);
        uint4* d4 = reinterpret_cast<uint4*>(d);
        for (int i = threadIdx.x; i < q; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (int i = threadIdx.x; i < cols; i += blockDim.x) d[i] = s[i];
    }
}

__global__ void pack_seq_to_head_kernel(
    const bf16* __restrict__ src, bf16* __restrict__ dst,
    int rows, int world, int chunk_elems
) {
    int r = blockIdx.x;
    int w = blockIdx.y;
    if (r >= rows || w >= world) return;
    const bf16* s = src + (size_t(r) * world + w) * chunk_elems;
    bf16* d = dst + (size_t(w) * rows + r) * chunk_elems;
    int q = chunk_elems >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(s);
    uint4* d4 = reinterpret_cast<uint4*>(d);
    for (int i = threadIdx.x; i < q; i += blockDim.x) d4[i] = s4[i];
}

__global__ void unpack_head_to_seq_kernel(
    const bf16* __restrict__ src, bf16* __restrict__ dst,
    int rows, int world, int chunk_elems
) {
    int r = blockIdx.x;
    int w = blockIdx.y;
    if (r >= rows || w >= world) return;
    const bf16* s = src + (size_t(w) * rows + r) * chunk_elems;
    bf16* d = dst + (size_t(r) * world + w) * chunk_elems;
    int q = chunk_elems >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(s);
    uint4* d4 = reinterpret_cast<uint4*>(d);
    for (int i = threadIdx.x; i < q; i += blockDim.x) d4[i] = s4[i];
}

__global__ void add_bias_f32_kernel(float* __restrict__ y, const float* __restrict__ bias, int rows, int cols) {
    int r = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows && c < cols) y[size_t(r) * cols + c] += bias[c];
}

__global__ void write_time_features_kernel(
    const float* __restrict__ tf, bf16* __restrict__ hidden,
    int rows, int wide, int tf_dim
) {
    int r = blockIdx.x;
    int c = threadIdx.x;
    if (r < rows && c < tf_dim) hidden[size_t(r) * wide + c] = __float2bfloat16(tf[size_t(r) * tf_dim + c]);
}

// ---------------------------------------------------------------------------
// Blackwell cuBLASLt FP8 E4M3 dense linear pipeline.
//   - INT4 [-8..+7] -> FP8 E4M3 via exact 16-entry constant LUT (0.000% weight error!)
//   - Per-row BF16 -> FP8 E4M3 quantization with M padded to multiple of 16
//   - cuBLASLt CUDA_R_8F_E4M3 x CUDA_R_8F_E4M3 -> CUDA_R_16BF
//   - Vectorized uint4 row*col dequant epilogue (in-place when accum==0!)
// ---------------------------------------------------------------------------
__constant__ uint8_t INT4_TO_E4M3_LUT[16] = {
    0x00, 0x38, 0x40, 0x44, 0x48, 0x4A, 0x4C, 0x4E, //  0 .. +7
    0xD0, 0xCE, 0xCC, 0xCA, 0xC8, 0xC4, 0xC0, 0xB8  // -8 .. -1
};

__global__ void unpack_int4_to_fp8_kernel(
    const int8_t* __restrict__ Q,
    uint8_t* __restrict__ Out,
    int N, int K_half
) {
    int row = blockIdx.y;
    int col_b = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (row >= N || col_b >= K_half) return;

    const uint8_t* q_row = reinterpret_cast<const uint8_t*>(Q + size_t(row) * K_half + col_b);
    uint8_t* o_row = Out + size_t(row) * (size_t(K_half) * 2) + col_b * 2;
    if (col_b + 16 <= K_half) {
        uint4 raw = *reinterpret_cast<const uint4*>(q_row);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        uint8_t o0[16], o1[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t v0 = bytes[j];
            uint8_t v1 = bytes[j + 8];
            o0[2 * j + 0] = INT4_TO_E4M3_LUT[v0 & 15];
            o0[2 * j + 1] = INT4_TO_E4M3_LUT[v0 >> 4];
            o1[2 * j + 0] = INT4_TO_E4M3_LUT[v1 & 15];
            o1[2 * j + 1] = INT4_TO_E4M3_LUT[v1 >> 4];
        }
        *reinterpret_cast<uint4*>(o_row + 0)  = *reinterpret_cast<const uint4*>(o0);
        *reinterpret_cast<uint4*>(o_row + 16) = *reinterpret_cast<const uint4*>(o1);
    } else {
        for (int p = col_b; p < K_half && p < col_b + 16; ++p) {
            uint8_t v = static_cast<uint8_t>(Q[size_t(row) * K_half + p]);
            Out[size_t(row) * (size_t(K_half) * 2) + p * 2 + 0] = INT4_TO_E4M3_LUT[v & 15];
            Out[size_t(row) * (size_t(K_half) * 2) + p * 2 + 1] = INT4_TO_E4M3_LUT[v >> 4];
        }
    }
}

__global__ void quant_rows_fp8_pad16_kernel(
    const bf16* __restrict__ src,
    uint8_t* __restrict__ dst,
    float* __restrict__ scales,
    int M, int M_pad, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id;
    if (r >= M_pad) return;

    uint8_t* row_out = dst + size_t(r) * K;
    if (r >= M) {
        if (lane == 0) scales[r] = 0.0f;
        for (int c = lane * 16; c < K; c += 512) {
            *reinterpret_cast<uint4*>(row_out + c) = make_uint4(0, 0, 0, 0);
        }
        return;
    }

    const bf16* row_in = src + size_t(r) * K;
    float amax = 0.0f;
    for (int c = lane * 8; c < K; c += 256) {
        uint4 u = *reinterpret_cast<const uint4*>(row_in + c);
        const bf16* bp = reinterpret_cast<const bf16*>(&u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(__bfloat162float(bp[k])));
    }
    amax = warp_max(amax);
    float sc = amax * (1.0f / 448.0f);
    float inv_sc = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) scales[r] = sc;

    for (int c = lane * 8; c < K; c += 256) {
        uint4 u = *reinterpret_cast<const uint4*>(row_in + c);
        const bf16* bp = reinterpret_cast<const bf16*>(&u);
        uint16_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(__bfloat162float(bp[0]) * inv_sc, __bfloat162float(bp[1]) * inv_sc), __NV_SATFINITE, __NV_E4M3);
        uint16_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(__bfloat162float(bp[2]) * inv_sc, __bfloat162float(bp[3]) * inv_sc), __NV_SATFINITE, __NV_E4M3);
        uint16_t p2 = __nv_cvt_float2_to_fp8x2(make_float2(__bfloat162float(bp[4]) * inv_sc, __bfloat162float(bp[5]) * inv_sc), __NV_SATFINITE, __NV_E4M3);
        uint16_t p3 = __nv_cvt_float2_to_fp8x2(make_float2(__bfloat162float(bp[6]) * inv_sc, __bfloat162float(bp[7]) * inv_sc), __NV_SATFINITE, __NV_E4M3);
        uint2 o = make_uint2(uint32_t(p0) | (uint32_t(p1) << 16), uint32_t(p2) | (uint32_t(p3) << 16));
        *reinterpret_cast<uint2*>(row_out + c) = o;
    }
}

__global__ void scale_bf16_rowcol_kernel(
    const bf16* __restrict__ src,
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    bf16* __restrict__ dst,
    int M, int N, int accum
) {
    int r = blockIdx.y;
    int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (r >= M || col >= N) return;

    float xs = x_scales[r];
    uint4 u = *reinterpret_cast<const uint4*>(src + size_t(r) * N + col);
    const bf16* sp = reinterpret_cast<const bf16*>(&u);
    float4 w0 = *reinterpret_cast<const float4*>(w_scales + col);
    float4 w1 = *reinterpret_cast<const float4*>(w_scales + col + 4);
    float ws[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };

    bf16 ob[8];
    if (accum) {
        uint4 uold = *reinterpret_cast<const uint4*>(dst + size_t(r) * N + col);
        const bf16* op = reinterpret_cast<const bf16*>(&uold);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            ob[k] = __float2bfloat16(fmaf(__bfloat162float(sp[k]), xs * ws[k], __bfloat162float(op[k])));
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            ob[k] = __float2bfloat16(__bfloat162float(sp[k]) * (xs * ws[k]));
        }
    }
    *reinterpret_cast<uint4*>(dst + size_t(r) * N + col) = *reinterpret_cast<const uint4*>(ob);
}

static cublasLtHandle_t g_lt = nullptr;
static void* g_lt_ws = nullptr;
static constexpr size_t G_LT_WS_BYTES = 64 * 1024 * 1024;

struct LtAlgoCacheEntry {
    int m, n, k;
    bool valid;
    cublasLtMatmulAlgo_t algo;
};
static LtAlgoCacheEntry g_lt_cache[32];
static int g_lt_cache_count = 0;

// Match the FP8 wrapper: negative cuBLAS codes, positive CUDA workspace errors.
static int prepare_cublas_lt() {
    if (!g_lt) {
        cublasLtHandle_t handle;
        cublasStatus_t st = cublasLtCreate(&handle);
        if (st != CUBLAS_STATUS_SUCCESS) return -int(st);
        cudaError_t err = cudaMalloc(&g_lt_ws, G_LT_WS_BYTES);
        if (err != cudaSuccess) {
            cublasLtDestroy(handle);
            return int(err);
        }
        g_lt = handle;
    }
    return 0;
}

static cublasStatus_t get_cached_fp8_algo(
    cublasLtHandle_t lt, cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t lB, cublasLtMatrixLayout_t lA, cublasLtMatrixLayout_t lC,
    int m, int n, int k, cublasLtMatmulAlgo_t* out_algo
) {
    for (int i = 0; i < g_lt_cache_count; ++i) {
        if (g_lt_cache[i].valid && g_lt_cache[i].m == m && g_lt_cache[i].n == n && g_lt_cache[i].k == k) {
            *out_algo = g_lt_cache[i].algo;
            return CUBLAS_STATUS_SUCCESS;
        }
    }
    cublasLtMatmulPreference_t pref;
    cublasStatus_t st = cublasLtMatmulPreferenceCreate(&pref);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    size_t ws_sz = G_LT_WS_BYTES;
    st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
    cublasLtMatmulHeuristicResult_t heur;
    int ret = 0;
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmulAlgoGetHeuristic(lt, desc, lB, lA, lC, lC, pref, 1, &heur, &ret);
    }
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    if (ret <= 0) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (heur.state != CUBLAS_STATUS_SUCCESS) return heur.state;
    *out_algo = heur.algo;
    if (g_lt_cache_count < 32) {
        g_lt_cache[g_lt_cache_count++] = { m, n, k, true, heur.algo };
    }
    return CUBLAS_STATUS_SUCCESS;
}

} // namespace magi2

extern "C" {

// Native Blackwell MXFP8 GEMM for ConvRot-W4A4 weights:
//   1. Unpacks INT4 [-8..+7] -> exact FP8 E4M3 (ZERO weight error!)
//   2. Calls Fuego's native cublasLt MXFP8 (VEC32_UE8M0) Tensor Core GEMM!
//   3. Applies per-channel weight_scale[N] once in epilogue!
int magi2_w4_mxfp8_gemm(
    const void* X_bf16,
    const void* W_int4,
    const float* weight_scale,
    void* W_fp8_scratch,      // [N * K] bytes
    uint8_t* S_ones_scratch,  // [(N/32) * (K/32)] bytes filled with 127 (UE8M0 = 1.0)
    void* Y_tmp_scratch,      // [M * N * 2] bytes
    void* Y_bf16,
    int M, int N, int K, int accum, cudaStream_t stream
) {
    if (M == 0 || N == 0 || K == 0) return 0;
    size_t total_b = size_t(N) * (K / 2);
    size_t quads = (total_b + 3) / 4;
    magi2::unpack_int4_to_fp8_e4m3_kernel<<<int((quads + 255) / 256), 256, 0, stream>>>(
        static_cast<const int8_t*>(W_int4),
        static_cast<__nv_fp8_e4m3*>(W_fp8_scratch),
        total_b
    );
    int ran = fuego_cublaslt_mxfp8_gemm(
        W_fp8_scratch, S_ones_scratch, X_bf16, Y_tmp_scratch,
        N, K, M, 0, stream
    );
    if (!ran) return -3;
    dim3 block(256);
    dim3 grid((N + 255) / 256, M);
    magi2::scale_rows_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const magi2::bf16*>(Y_tmp_scratch),
        weight_scale,
        static_cast<magi2::bf16*>(Y_bf16),
        M, N, accum
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

// cuBLAS-Tiled Exact Attention (GQA 8:1, D=128) + EXACT Learned Sink!
// Uses Tensor Core GEMMs for Q@K^T and P@V.
// ws needs: (QT*128 + valid*128*2)*2 [Q/K/V contiguous] + QT*KT*4 [scores] + QT*KT*2 [probs] + QT*128*4 [O] + QT*8 [m,l]
int magi2_cublas_attn_exact(
    const void* Q, const void* K, const void* V, const float* sinks_host, void* Out,
    void* ws, int rows, int valid, int H_q, int H_kv, cudaStream_t stream
) {
    if (valid == 0) return 0;
    cublasHandle_t ch;
    const cublasStatus_t setup = magi2::prepare_cublas(stream, &ch);
    if (setup != CUBLAS_STATUS_SUCCESS) return -int(setup);

    char* p = static_cast<char*>(ws);
    auto take = [&](size_t bytes) -> void* {
        void* r = p;
        p += (bytes + 255) & ~size_t(255);
        return r;
    };

    auto* q_tile = static_cast<magi2::bf16*>(take(size_t(magi2::CB_QT) * 128 * 2));
    auto* k_head = static_cast<magi2::bf16*>(take(size_t(valid) * 128 * 2));
    auto* v_head = static_cast<magi2::bf16*>(take(size_t(valid) * 128 * 2));
    auto* scores = static_cast<float*>(take(size_t(magi2::CB_QT) * magi2::CB_KT * 4));
    auto* probs  = static_cast<magi2::bf16*>(take(size_t(magi2::CB_QT) * magi2::CB_KT * 2));
    auto* o_buf  = static_cast<float*>(take(size_t(magi2::CB_QT) * 128 * 4));
    auto* m_buf  = static_cast<float*>(take(size_t(magi2::CB_QT) * 4));
    auto* l_buf  = static_cast<float*>(take(size_t(magi2::CB_QT) * 4));

    int per_kv = H_q / H_kv;
    float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    float scale = 0.08838834764831845f;

    for (int h_kv = 0; h_kv < H_kv; ++h_kv) {
        // Gather contiguous K, V once for all 8 query heads in this GQA group!
        magi2::gather_head_slice_kernel<<<valid, 128, 0, stream>>>(
            static_cast<const magi2::bf16*>(K), k_head, 0, valid, H_kv, h_kv
        );
        magi2::gather_head_slice_kernel<<<valid, 128, 0, stream>>>(
            static_cast<const magi2::bf16*>(V), v_head, 0, valid, H_kv, h_kv
        );
        for (int g = 0; g < per_kv; ++g) {
            int h_q = h_kv * per_kv + g;
            float sink_val = sinks_host[h_q];
            for (int q0 = 0; q0 < valid; q0 += magi2::CB_QT) {
                int ql = min(magi2::CB_QT, valid - q0);
                magi2::gather_head_slice_kernel<<<ql, 128, 0, stream>>>(
                    static_cast<const magi2::bf16*>(Q), q_tile, q0, ql, H_q, h_q
                );
                magi2::cb_attn_init_state_kernel<<<(ql * 128 + 255) / 256, 256, 0, stream>>>(
                    m_buf, l_buf, o_buf, sink_val, ql
                );
                for (int k0 = 0; k0 < valid; k0 += magi2::CB_KT) {
                    int kl = min(magi2::CB_KT, valid - k0);
                    // S[ql, kl] FP32 = q_tile[ql, 128] @ k_head[k0..k0+kl, 128]^T
                    // Col-major: S^T[kl, ql] = K_t^T[128, kl]^T @ Q_t^T[128, ql]
                    cublasStatus_t st = cublasGemmEx(
                        ch, CUBLAS_OP_T, CUBLAS_OP_N,
                        kl, ql, 128,
                        &alpha,
                        k_head + size_t(k0) * 128, CUDA_R_16BF, 128,
                        q_tile, CUDA_R_16BF, 128,
                        &beta0,
                        scores, CUDA_R_32F, kl,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                    );
                    if (st != CUBLAS_STATUS_SUCCESS) return -int(st);

                    magi2::cb_attn_online_softmax_kernel<<<ql, 256, 0, stream>>>(
                        scores, probs, m_buf, l_buf, o_buf, ql, kl, scale
                    );

                    // O[ql, 128] FP32 += probs[ql, kl] BF16 @ v_head[k0..k0+kl, 128] BF16
                    // Col-major: O^T[128, ql] += V_t^T[128, kl] @ P^T[kl, ql]
                    st = cublasGemmEx(
                        ch, CUBLAS_OP_N, CUBLAS_OP_N,
                        128, ql, kl,
                        &alpha,
                        v_head + size_t(k0) * 128, CUDA_R_16BF, 128,
                        probs, CUDA_R_16BF, kl,
                        &beta1,
                        o_buf, CUDA_R_32F, 128,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                    );
                    if (st != CUBLAS_STATUS_SUCCESS) return -int(st);
                }
                magi2::cb_attn_finalize_kernel<<<ql, 128, 0, stream>>>(
                    o_buf, l_buf, static_cast<magi2::bf16*>(Out), q0, ql, H_q, h_q
                );
            }
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_f32_gemm_nt(
    const float* A, const float* B, float* C,
    int M, int N, int K, float beta, cudaStream_t stream
) {
    if (M == 0 || N == 0 || K == 0) return 0;
    cublasHandle_t h;
    const cublasStatus_t setup = magi2::prepare_cublas(stream, &h);
    if (setup != CUBLAS_STATUS_SUCCESS) return -int(setup);
    float alpha = 1.0f;
    cublasStatus_t st = cublasSgemm(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha, B, K, A, K, &beta, C, N
    );
    return st == CUBLAS_STATUS_SUCCESS ? 0 : -int(st);
}

int magi2_fp8_w4_gemm_nt(
    const void* x_bf16, const void* w_int4, const float* w_scales,
    void* scratch_fp8, float* x_scales_scratch, void* tmp_out_bf16,
    void* y_bf16, int M, int N, int K, int accum, cudaStream_t stream
) {
    if (M == 0 || N == 0 || K == 0) return 0;
    if ((K % 32) != 0 || (N % 16) != 0) return -1;
    int M_pad = (M + 15) & ~15;

    size_t w_bytes = (size_t(N) * K + 255) & ~size_t(255);
    uint8_t* w_fp8 = static_cast<uint8_t*>(scratch_fp8);
    uint8_t* x_fp8 = w_fp8 + w_bytes;

    int K_half = K / 2;
    int vecs = (K_half + 15) / 16;
    dim3 ugrid((vecs + 255) / 256, N);
    magi2::unpack_int4_to_fp8_kernel<<<ugrid, 256, 0, stream>>>(
        static_cast<const int8_t*>(w_int4), w_fp8, N, K_half
    );

    int qblocks = (M_pad + 3) / 4;
    magi2::quant_rows_fp8_pad16_kernel<<<qblocks, 128, 0, stream>>>(
        static_cast<const magi2::bf16*>(x_bf16), x_fp8, x_scales_scratch, M, M_pad, K
    );

    void* gemm_out = (accum == 0 && M == M_pad) ? y_bf16 : tmp_out_bf16;
    const int setup = magi2::prepare_cublas_lt();
    if (setup != 0) return setup;
    cublasLtHandle_t lt = magi2::g_lt;
    cublasLtMatmulDesc_t desc;
    cublasStatus_t st = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) return -int(st);

    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatrixLayout_t lB = nullptr, lA = nullptr, lC = nullptr;
    st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, K, N, K);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, K, M_pad, K);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, N, M_pad, N);

    cublasLtMatmulAlgo_t algo;
    if (st == CUBLAS_STATUS_SUCCESS)
        st = magi2::get_cached_fp8_algo(lt, desc, lB, lA, lC, M_pad, N, K, &algo);
    if (st == CUBLAS_STATUS_SUCCESS) {
        float alpha = 1.0f, beta = 0.0f;
        st = cublasLtMatmul(
            lt, desc, &alpha, w_fp8, lB, x_fp8, lA, &beta,
            gemm_out, lC, gemm_out, lC, &algo,
            magi2::g_lt_ws, magi2::G_LT_WS_BYTES, stream
        );
    }
    if (lB) cublasLtMatrixLayoutDestroy(lB);
    if (lA) cublasLtMatrixLayoutDestroy(lA);
    if (lC) cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatmulDescDestroy(desc);
    if (st != CUBLAS_STATUS_SUCCESS) return -int(st);

    dim3 egrid(((N / 8) + 255) / 256, M);
    magi2::scale_bf16_rowcol_kernel<<<egrid, 256, 0, stream>>>(
        static_cast<const magi2::bf16*>(gemm_out),
        x_scales_scratch, w_scales,
        static_cast<magi2::bf16*>(y_bf16),
        M, N, accum
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_bf16_gemm_nt(
    const void* A, const void* B, void* C,
    int M, int N, int K, float beta, cudaStream_t stream
) {
    if (M == 0 || N == 0 || K == 0) return 0;
    cublasHandle_t h;
    const cublasStatus_t setup = magi2::prepare_cublas(stream, &h);
    if (setup != CUBLAS_STATUS_SUCCESS) return -int(setup);
    float alpha = 1.0f;
    cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta, C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return st == CUBLAS_STATUS_SUCCESS ? 0 : -int(st);
}

int magi2_bf16_to_f32(const void* src, float* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return 0;
    magi2::bf16_to_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(
        static_cast<const magi2::bf16*>(src), dst, n
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_f32_to_bf16(const float* src, void* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return 0;
    magi2::f32_to_bf16_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(
        src, static_cast<magi2::bf16*>(dst), n
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_permute_rows_bf16(
    const void* src, const int32_t* idx_map, void* dst,
    int rows, int cols, cudaStream_t stream
) {
    if (rows == 0) return 0;
    magi2::permute_rows_bf16_kernel<<<rows, 256, 0, stream>>>(
        static_cast<const magi2::bf16*>(src), idx_map, static_cast<magi2::bf16*>(dst), rows, cols
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_pack_seq_to_head(
    const void* src, void* dst, int rows, int world, int chunk_elems, cudaStream_t stream
) {
    if (rows == 0) return 0;
    dim3 grid(rows, world);
    magi2::pack_seq_to_head_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const magi2::bf16*>(src), static_cast<magi2::bf16*>(dst), rows, world, chunk_elems
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_unpack_head_to_seq(
    const void* src, void* dst, int rows, int world, int chunk_elems, cudaStream_t stream
) {
    if (rows == 0) return 0;
    dim3 grid(rows, world);
    magi2::unpack_head_to_seq_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const magi2::bf16*>(src), static_cast<magi2::bf16*>(dst), rows, world, chunk_elems
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_add_bias_f32(float* y, const float* bias, int rows, int cols, cudaStream_t stream) {
    if (rows == 0) return 0;
    dim3 block(256);
    dim3 grid((cols + 255) / 256, rows);
    magi2::add_bias_f32_kernel<<<grid, block, 0, stream>>>(y, bias, rows, cols);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_write_time_features(
    const float* tf, void* hidden, int rows, int wide, int tf_dim, cudaStream_t stream
) {
    if (rows == 0) return 0;
    magi2::write_time_features_kernel<<<rows, tf_dim, 0, stream>>>(
        tf, static_cast<magi2::bf16*>(hidden), rows, wide, tf_dim
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

} // extern "C"
