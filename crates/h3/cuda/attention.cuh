// Copyright Fuego contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_bf16.h>
#include <cublasLt.h>
#include <math_constants.h>

namespace h3 {
using bf16 = __nv_bfloat16;
constexpr int head_dim = 128;
constexpr int heads = 56;
// Pad the GEMM score stride for alignment, not the attention document.
constexpr int key_tile = 64;
// CUDA 13.0's recommended cuBLAS workspace for sm12x. The score plan uses
// only caller-supplied device workspace; no legacy cuBLAS workspace pool.
constexpr size_t score_workspace_bytes = 12 * 1024 * 1024;

struct ScorePlan {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t operands = nullptr;
    cublasLtMatrixLayout_t result = nullptr;
    cublasLtMatmulAlgo_t algorithm{};

    ~ScorePlan() {
        if (result) cublasLtMatrixLayoutDestroy(result);
        if (operands) cublasLtMatrixLayoutDestroy(operands);
        if (operation) cublasLtMatmulDescDestroy(operation);
        if (handle) cublasLtDestroy(handle);
    }

    cublasStatus_t init(int rows, int padded) {
        auto status = cublasLtCreate(&handle);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        status = cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F_PEDANTIC, CUDA_R_32F);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        cublasOperation_t transpose = CUBLAS_OP_T;
        status = cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA,
                                                &transpose, sizeof(transpose));
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        status = cublasLtMatrixLayoutCreate(&operands, CUDA_R_32F, head_dim, rows, head_dim);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        status = cublasLtMatrixLayoutCreate(&result, CUDA_R_32F, rows, rows, padded);
        if (status != CUBLAS_STATUS_SUCCESS) return status;

        cublasLtMatmulPreference_t preference;
        status = cublasLtMatmulPreferenceCreate(&preference);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        status = cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                       &score_workspace_bytes, sizeof(score_workspace_bytes));
        cublasLtMatmulHeuristicResult_t choice{};
        int count = 0;
        if (status == CUBLAS_STATUS_SUCCESS)
            status = cublasLtMatmulAlgoGetHeuristic(handle, operation, operands, operands,
                                                    result, result, preference, 1, &choice, &count);
        cublasLtMatmulPreferenceDestroy(preference);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        if (count != 1) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (choice.state != CUBLAS_STATUS_SUCCESS) return choice.state;
        algorithm = choice.algo;
        return CUBLAS_STATUS_SUCCESS;
    }

    cublasStatus_t multiply(const float* q, const float* k, float* scores, void* workspace) const {
        constexpr float scale = 0.08838834764831845f; // 1/sqrt(128)
        constexpr float zero = 0.0f;
        // Column-major K^T * Q yields contiguous keys for each query.
        return cublasLtMatmul(handle, operation, &scale, k, operands, q, operands,
                              &zero, scores, result, scores, result, &algorithm,
                              workspace, score_workspace_bytes, nullptr);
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

inline int attention(const ScorePlan& plan, const float* q, const float* k, const bf16* v,
                     bf16* out, float* scores, void* workspace, int rows, int padded) {
    for (int h = 0; h < heads; ++h) {
        size_t start = size_t(h) * padded * head_dim;
        if (plan.multiply(q + start, k + start, scores, workspace) != CUBLAS_STATUS_SUCCESS) return -6;
        softmax<<<rows, 256>>>(scores, rows, padded);
        weighted_values<<<rows, head_dim>>>(out, scores, v + start, rows, padded, h);
    }
    return cudaGetLastError();
}
} // namespace h3
