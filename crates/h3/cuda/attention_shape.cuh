// Copyright Fuego contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_bf16.h>
#include <cmath>

namespace h3 {
using bf16 = __nv_bfloat16;
constexpr int head_dim = 128;
constexpr int heads = 56;
constexpr float score_scale = 0.08838834764831845f; // 1/sqrt(128)

inline int padded_rows(int rows) { return (rows + 63) / 64 * 64; }

template<bool largest>
__device__ float combine(float a, float b) {
    if constexpr (largest) return fmaxf(a, b);
    else return a + b;
}
} // namespace h3
