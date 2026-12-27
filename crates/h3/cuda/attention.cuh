// Copyright Fuego contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <math_constants.h>

namespace h3 {
using bf16 = __nv_bfloat16;
constexpr int head_dim = 128;
constexpr int heads = 56;
// Pad the GEMM score stride for alignment, not the attention document.
constexpr int key_tile = 64;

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

inline int attention(cublasHandle_t blas, const float* q, const float* k, const bf16* v,
                     bf16* out, float* scores, int rows, int padded) {
    constexpr float scale = 0.08838834764831845f; // 1/sqrt(128)
    constexpr float zero = 0.0f;
    for (int h = 0; h < heads; ++h) {
        size_t start = size_t(h) * padded * head_dim;
        // Column-major K^T * Q yields contiguous keys for each query. The
        // pedantic handle keeps these dot products in FP32, not TF32.
        if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, head_dim,
                        &scale, k + start, head_dim, q + start, head_dim,
                        &zero, scores, padded) != CUBLAS_STATUS_SUCCESS) return -6;
        softmax<<<rows, 256>>>(scores, rows, padded);
        weighted_values<<<rows, head_dim>>>(out, scores, v + start, rows, padded, h);
    }
    return cudaGetLastError();
}
} // namespace h3
