// Copyright Fuego contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_bf16.h>
#include <cublasLt.h>
#include <math_constants.h>
#include <algorithm>
#include <type_traits>

namespace h3 {
using bf16 = __nv_bfloat16;
constexpr int head_dim = 128;
constexpr int heads = 56;
constexpr int query_tile = 1024, key_tile = 2048, tile_heads = 2;
constexpr int witness_rows = 4096;
constexpr int max_rows = 55730;
static_assert(heads % tile_heads == 0);

inline int padded_rows(int rows) { return (rows + 63) / 64 * 64; }

enum class AttentionKind : int { bf16_values = 0, fp32_values = 1, dense_witness = 2 };

struct AttentionShape {
    int rows, padded, queries, keys, score_stride;
    AttentionKind kind;

    AttentionShape(int rows, AttentionKind kind) :
        rows(rows), padded(padded_rows(rows)),
        queries(kind == AttentionKind::dense_witness ? rows : std::min(rows, query_tile)),
        keys(kind == AttentionKind::dense_witness ? rows : std::min(rows, key_tile)),
        score_stride(padded_rows(keys)), kind(kind) {}

    bool witness() const { return kind == AttentionKind::dense_witness; }
    bool bf16_product() const { return kind == AttentionKind::bf16_values; }
};
// CUDA 13.0's recommended cuBLAS workspace for sm12x. The score plan uses
// only caller-supplied device workspace; no legacy cuBLAS workspace pool.
constexpr size_t score_workspace_bytes = 12 * 1024 * 1024;

// Sizing and partitioning use the same aligned layout, including score GEMM scratch.
struct Scratch {
    size_t bytes = 0;
    char* base;
    template<typename T> T* take(size_t elements) {
        char* start = base ? base + bytes : nullptr;
        bytes += (elements * sizeof(T) + 255) & ~size_t(255);
        return reinterpret_cast<T*>(start);
    }
};

struct AttentionScratch {
    float *scores, *weighted;
    bf16* probabilities;
    float2* stats;
    void* gemm;
    size_t bytes;

    AttentionScratch(void* base, const AttentionShape& s) {
        Scratch p{0, static_cast<char*>(base)};
        const int batch = s.witness() ? 1 : tile_heads;
        const size_t tile = size_t(batch) * s.queries * s.score_stride;
        scores = p.take<float>(tile);
        probabilities = s.bf16_product() ? p.take<bf16>(tile) : nullptr;
        weighted = s.witness() ? nullptr : p.take<float>(size_t(batch) * s.queries * head_dim);
        stats = s.witness() ? nullptr : p.take<float2>(size_t(batch) * s.queries);
        gemm = p.take<char>(score_workspace_bytes);
        bytes = p.bytes;
    }
};

struct MatrixShape {
    int rows, cols, ld;
    int64_t batch_stride;
};

struct AttentionGemm {
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, out = nullptr;
    cublasLtMatmulAlgo_t algorithm{};

    ~AttentionGemm() {
        if (out) cublasLtMatrixLayoutDestroy(out);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (operation) cublasLtMatmulDescDestroy(operation);
    }

    static cublasStatus_t layout(cublasLtMatrixLayout_t* dst, cudaDataType_t dtype,
                                  MatrixShape shape, int batch) {
        auto status = cublasLtMatrixLayoutCreate(dst, dtype, shape.rows, shape.cols, shape.ld);
        if (status != CUBLAS_STATUS_SUCCESS || batch == 1) return status;
        status = cublasLtMatrixLayoutSetAttribute(*dst, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                  &batch, sizeof(batch));
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        return cublasLtMatrixLayoutSetAttribute(*dst, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                 &shape.batch_stride, sizeof(shape.batch_stride));
    }

    cublasStatus_t init(cublasLtHandle_t handle, cublasLtMatmulPreference_t pref, cudaDataType_t dtype,
                        bool transpose_a, int batch, MatrixShape lhs, MatrixShape rhs, MatrixShape dst) {
        const auto compute = dtype == CUDA_R_16BF ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
        auto status = cublasLtMatmulDescCreate(&operation, compute, CUDA_R_32F);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        if (transpose_a) {
            const cublasOperation_t op = CUBLAS_OP_T;
            status = cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op));
            if (status != CUBLAS_STATUS_SUCCESS) return status;
        }
        if ((status = layout(&a, dtype, lhs, batch)) != CUBLAS_STATUS_SUCCESS ||
            (status = layout(&b, dtype, rhs, batch)) != CUBLAS_STATUS_SUCCESS ||
            (status = layout(&out, CUDA_R_32F, dst, batch)) != CUBLAS_STATUS_SUCCESS)
            return status;
        cublasLtMatmulHeuristicResult_t choice{};
        int count = 0;
        status = cublasLtMatmulAlgoGetHeuristic(handle, operation, a, b, out, out, pref, 1, &choice, &count);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        if (count != 1) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (choice.state != CUBLAS_STATUS_SUCCESS) return choice.state;
        algorithm = choice.algo;
        return CUBLAS_STATUS_SUCCESS;
    }

    cublasStatus_t multiply(cublasLtHandle_t handle, const void* lhs, const void* rhs,
                            float* dst, void* workspace, float alpha, float beta) const {
        return cublasLtMatmul(handle, operation, &alpha, lhs, a, rhs, b, &beta,
                              dst, out, dst, out, &algorithm, workspace, score_workspace_bytes, nullptr);
    }
};

struct AttentionPlan {
    AttentionShape shape;
    cublasLtHandle_t handle = nullptr;
    // Index 0 is full (or the only tile); index 1 is the short final tile.
    AttentionGemm scores[2][2], values[2][2];

    AttentionPlan(int rows, AttentionKind kind) : shape(rows, kind) {}

    ~AttentionPlan() {
        if (handle) cublasLtDestroy(handle);
    }

    cublasStatus_t init_tiles(cublasLtMatmulPreference_t pref) {
        const auto& s = shape;
        const int qs[] = {s.queries, s.rows % s.queries};
        const int ks[] = {s.keys, s.rows % s.keys};
        const int batch = s.witness() ? 1 : tile_heads;
        const int64_t operands = int64_t(s.padded) * head_dim;
        const int64_t score_tile = int64_t(s.queries) * s.score_stride;
        const int64_t value_tile = int64_t(s.queries) * head_dim;
        // Column-major K^T * Q: each query has a contiguous run of keys.
        for (int q = 0; q < 2 && qs[q]; ++q) {
            for (int k = 0; k < 2 && ks[k]; ++k) {
                const MatrixShape p{ks[k], qs[q], s.score_stride, score_tile};
                auto status = scores[q][k].init(handle, pref, s.witness() ? CUDA_R_32F : CUDA_R_16BF,
                    true, batch, {head_dim, ks[k], head_dim, operands},
                    {head_dim, qs[q], head_dim, operands}, p);
                if (status != CUBLAS_STATUS_SUCCESS) return status;
                if (!s.witness()) {
                    auto dtype = s.bf16_product() ? CUDA_R_16BF : CUDA_R_32F;
                    status = values[q][k].init(handle, pref, dtype, false, batch,
                        {head_dim, ks[k], head_dim, operands}, p, {head_dim, qs[q], head_dim, value_tile});
                    if (status != CUBLAS_STATUS_SUCCESS) return status;
                }
            }
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    cublasStatus_t init() {
        auto status = cublasLtCreate(&handle);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        cublasLtMatmulPreference_t pref;
        status = cublasLtMatmulPreferenceCreate(&pref);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        status = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                     &score_workspace_bytes, sizeof(score_workspace_bytes));
        if (status == CUBLAS_STATUS_SUCCESS) status = init_tiles(pref);
        cublasLtMatmulPreferenceDestroy(pref);
        return status;
    }
};

__global__ void softmax(float* scores, int rows, int stride) {
    scores += size_t(blockIdx.x) * stride;
    int lane = threadIdx.x;
    __shared__ float reduction[256];
    float largest = -CUDART_INF_F;
    for (int j = lane; j < rows; j += 256) largest = fmaxf(largest, scores[j]);
    reduction[lane] = largest;
    __syncthreads();
    for (int step = 128; step; step >>= 1) {
        if (lane < step) reduction[lane] = fmaxf(reduction[lane], reduction[lane + step]);
        __syncthreads();
    }
    largest = reduction[0];
    __syncthreads();
    float sum = 0.0f;
    for (int j = lane; j < rows; j += 256) {
        float value = expf(scores[j] - largest);
        scores[j] = value;
        sum += value;
    }
    reduction[lane] = sum;
    __syncthreads();
    for (int step = 128; step; step >>= 1) {
        if (lane < step) reduction[lane] += reduction[lane + step];
        __syncthreads();
    }
    float total = reduction[0];
    for (int j = lane; j < rows; j += 256) scores[j] /= total;
}

__global__ void weighted_values(bf16* out, const float* p, const bf16* values,
                                int rows, int stride, int head) {
    int d = threadIdx.x, r = blockIdx.x;
    p += size_t(r) * stride;
    float sum = 0.0f;
    for (int j = 0; j < rows; ++j)
        sum += p[j] * __bfloat162float(values[size_t(j) * head_dim + d]);
    // Keep FP32 softmax weights and weighted sums until the BF16 block boundary.
    out[(size_t(r) * heads + head) * head_dim + d] = __float2bfloat16(sum);
}

constexpr float score_scale = 0.08838834764831845f; // 1/sqrt(128)

inline int dense_witness(const AttentionPlan& plan, const float* q, const float* k, const bf16* v,
                         bf16* out, const AttentionScratch& work) {
    const auto& s = plan.shape;
    for (int h = 0; h < heads; ++h) {
        size_t start = size_t(h) * s.padded * head_dim;
        if (plan.scores[0][0].multiply(plan.handle, k + start, q + start, work.scores,
                                       work.gemm, score_scale, 0.0f) != CUBLAS_STATUS_SUCCESS) return -6;
        softmax<<<s.rows, 256>>>(work.scores, s.rows, s.score_stride);
        weighted_values<<<s.rows, head_dim>>>(out, work.scores, v + start, s.rows, s.score_stride, h);
    }
    return cudaGetLastError();
}

template<bool largest>
__device__ float combine(float a, float b) {
    if constexpr (largest) return fmaxf(a, b);
    else return a + b;
}

template<bool largest>
__device__ float row_reduce(float x, float* shared) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int step = 16; step; step >>= 1)
        x = combine<largest>(x, __shfl_down_sync(0xffffffff, x, step));
    if (lane == 0) shared[warp] = x;
    __syncthreads();
    if (warp == 0) {
        x = lane < 8 ? shared[lane] : (largest ? -CUDART_INF_F : 0.0f);
        for (int step = 16; step; step >>= 1)
            x = combine<largest>(x, __shfl_down_sync(0xffffffff, x, step));
        if (lane == 0) shared[0] = x;
    }
    __syncthreads();
    return shared[0];
}

template<bool bf16_product>
__global__ void update_softmax(float* scores, bf16* probabilities, float* weighted, float2* stats,
                               int keys, int stride, int queries, bool first) {
    const int row = blockIdx.y * queries + blockIdx.x;
    scores += size_t(row) * stride;
    if constexpr (bf16_product) probabilities += size_t(row) * stride;
    const int d = threadIdx.x;
    const float previous = first ? -CUDART_INF_F : stats[row].x;
    float largest = previous;
    for (int k = d; k < keys; k += blockDim.x) largest = fmaxf(largest, scores[k]);
    __shared__ float maxima[8], totals[8];
    const float next = row_reduce<true>(largest, maxima);
    const float carry = first ? 0.0f : expf(previous - next);
    if (!first && d < head_dim) weighted[row * head_dim + d] *= carry;

    float sum = 0.0f;
    for (int k = d; k < keys; k += blockDim.x) {
        const float p = expf(scores[k] - next);
        if constexpr (bf16_product) {
            const bf16 rounded = __float2bfloat16(p);
            probabilities[k] = rounded;
            // Keep the denominator in FP32, but normalize the same
            // numerators that enter the value product.
            sum += __bfloat162float(rounded);
        } else {
            scores[k] = p;
            sum += p;
        }
    }
    const float tile_sum = row_reduce<false>(sum, totals);
    if (d == 0) stats[row] = make_float2(next, first ? tile_sum : carry * stats[row].y + tile_sum);
}

__global__ void normalize_tile(bf16* out, const float* weighted, const float2* stats,
                               int queries, int query_start, int head_start) {
    const int row = blockIdx.y * queries + blockIdx.x;
    const int d = threadIdx.x;
    const size_t dst = (size_t(query_start + blockIdx.x) * heads + head_start + blockIdx.y) * head_dim;
    out[dst + d] = __float2bfloat16(weighted[row * head_dim + d] / stats[row].y);
}

template<typename Value>
inline int tiled_attention(const AttentionPlan& plan, const bf16* q, const bf16* k, const Value* v,
                           bf16* out, const AttentionScratch& work) {
    constexpr bool bf16_product = std::is_same_v<Value, bf16>;
    const void* probabilities = bf16_product ? static_cast<void*>(work.probabilities) : work.scores;
    const auto& s = plan.shape;
    for (int h = 0; h < heads; h += tile_heads) {
        const size_t head_base = size_t(h) * s.padded;
        for (int qr = 0; qr < s.rows; qr += s.queries) {
            const int queries = min(s.queries, s.rows - qr);
            const int qi = queries != s.queries;
            for (int kr = 0; kr < s.rows; kr += s.keys) {
                const int keys = min(s.keys, s.rows - kr);
                const int ki = keys != s.keys;
                const size_t key_base = (head_base + kr) * head_dim;
                if (plan.scores[qi][ki].multiply(plan.handle, k + key_base,
                        q + (head_base + qr) * head_dim, work.scores,
                        work.gemm, score_scale, 0.0f) != CUBLAS_STATUS_SUCCESS) return -6;
                // The scores, probabilities, and running sums share the default
                // stream; no score or workspace can be overwritten out of order.
                const bool first = kr == 0;
                update_softmax<bf16_product><<<dim3(queries, tile_heads), 256>>>(
                    work.scores, work.probabilities, work.weighted,
                    work.stats, keys, s.score_stride, s.queries, first);
                if (plan.values[qi][ki].multiply(plan.handle, v + key_base, probabilities,
                        work.weighted, work.gemm, 1.0f, first ? 0.0f : 1.0f)
                        != CUBLAS_STATUS_SUCCESS) return -7;
            }
            normalize_tile<<<dim3(queries, tile_heads), head_dim>>>(out, work.weighted,
                work.stats, s.queries, qr, h);
        }
    }
    return cudaGetLastError();
}
} // namespace h3
