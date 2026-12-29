#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace magi2 {

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

static constexpr int HIDDEN = 6144;
static constexpr int NUM_STREAMS = 4;
static constexpr int WIDE = HIDDEN * NUM_STREAMS; // 24576
static constexpr int HEAD_DIM = 128;
static constexpr int CONVROT_G = 256;
static constexpr float RMS_EPS = 1.0e-6f;
static constexpr float MHC_EPS = 1.0e-12f;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// Exact Radix-4 butterfly of H_4 = 1 - 2 * flip(I_4):
//   y0 = (x0 + x1 + x2 + x3) - 2*x3
//   y1 = (x0 + x1 + x2 + x3) - 2*x2
//   y2 = (x0 + x1 + x2 + x3) - 2*x1
//   y3 = (x0 + x1 + x2 + x3) - 2*x0
// Notice H_4 is symmetric and orthogonal: H_4^T = H_4, H_4^2 = 4*I_4.
// Applying H_4 along strides 1, 4, 16, 64 and dividing by 16 computes
// x @ (H_4 \otimes H_4 \otimes H_4 \otimes H_4 / 16) EXACTLY!
__device__ __forceinline__ void h4_butterfly(float& a, float& b, float& c, float& d) {
    float s = (a + b) + (c + d);
    float na = s - 2.0f * d;
    float nb = s - 2.0f * c;
    float nc = s - 2.0f * b;
    float nd = s - 2.0f * a;
    a = na; b = nb; c = nc; d = nd;
}

// In-place 256-point ConvRot in shared memory using 64 threads (tid in 0..63).
// buf[256] holds 256 floats in shared memory; synchronized before and after.
__device__ __forceinline__ void convrot256_smem_64t(float* buf, int tid) {
    // Stage 0: stride 1 (groups of 4 contiguous elements)
    {
        int i = tid * 4;
        float a = buf[i], b = buf[i + 1], c = buf[i + 2], d = buf[i + 3];
        h4_butterfly(a, b, c, d);
        buf[i] = a; buf[i + 1] = b; buf[i + 2] = c; buf[i + 3] = d;
    }
    __syncthreads();
    // Stage 1: stride 4 (blocks of 16, offset = (tid/4)*16 + (tid%4))
    {
        int base = (tid >> 2) * 16 + (tid & 3);
        float a = buf[base], b = buf[base + 4], c = buf[base + 8], d = buf[base + 12];
        h4_butterfly(a, b, c, d);
        buf[base] = a; buf[base + 4] = b; buf[base + 8] = c; buf[base + 12] = d;
    }
    __syncthreads();
    // Stage 2: stride 16 (blocks of 64, offset = (tid/16)*64 + (tid%16))
    {
        int base = (tid >> 4) * 64 + (tid & 15);
        float a = buf[base], b = buf[base + 16], c = buf[base + 32], d = buf[base + 48];
        h4_butterfly(a, b, c, d);
        buf[base] = a; buf[base + 16] = b; buf[base + 32] = c; buf[base + 48] = d;
    }
    __syncthreads();
    // Stage 3: stride 64 (full 256, offset = tid) + scale by 1/16
    {
        int base = tid;
        float a = buf[base], b = buf[base + 64], c = buf[base + 128], d = buf[base + 192];
        h4_butterfly(a, b, c, d);
        constexpr float inv16 = 0.0625f;
        buf[base]       = a * inv16;
        buf[base + 64]  = b * inv16;
        buf[base + 128] = c * inv16;
        buf[base + 192] = d * inv16;
    }
    __syncthreads();
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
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

// 2.00x Blackwell SM121a INT8 Tensor Core MMA (234 TOPS vs 116.7 TFLOPS BF16!)
__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Unpack 2 packed int4 bytes (4 signed 4-bit nibbles in [-8..+7]) into 4 signed int8 bytes (s8x4)!
// Zero float/cvt ops: bit-spread + sign-extend via single IMAD (m * 0xF0u) with zero byte carry!
__device__ __forceinline__ uint32_t int4x4_to_s8x4(uint16_t p16) {
    uint32_t v = static_cast<uint32_t>(p16);
    uint32_t u4 = (v & 0x000Fu) | ((v & 0x00F0u) << 4) | ((v & 0x0F00u) << 8) | ((v & 0xF000u) << 12);
    uint32_t m = (u4 & 0x08080808u) >> 3;
    return u4 | (m * 0xF0u);
}

// Pack two floats to a single uint32_t holding two __nv_bfloat16 values.
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    bf162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Fast bit-exact INT4x2 -> BF16x2 conversion (ZERO I2F / CVT instructions!):
// Signed nibbles in [-8..+7] -> XOR 0x88 -> unsigned u in [0..15] -> OR 0x43004300 (BF16 128+u)
// -> add.rn.bf16x2 with -136.0 (0xC308C308) -> exact BF16x2 values in [-8.0..+7.0]!
__device__ __forceinline__ uint32_t int4x2_to_bf16x2_raw(int8_t byte_val) {
    uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(byte_val)) ^ 0x88u;
    uint32_t raw = ((u & 0x0Fu) | ((u & 0xF0u) << 12)) | 0x43004300u;
    uint32_t neg136 = 0xC308C308u;
    uint32_t out;
    asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(out) : "r"(raw), "r"(neg136));
    return out;
}

// ZERO-barrier, ZERO-shared-memory 256-point Radix-4 ConvRot in 1 warp (32 lanes x 8 floats)!
// Lane l (0..31) holds:
//   v[0..3] = indices 4*l + 0..3       (0..127)
//   v[4..7] = indices 128 + 4*l + 0..3 (128..255)
__device__ __forceinline__ void convrot256_warp_8vals(float v[8]) {
    // Stage 0: stride 1 (in-thread)
    h4_butterfly(v[0], v[1], v[2], v[3]);
    h4_butterfly(v[4], v[5], v[6], v[7]);

    // Stage 1: stride 4 (4-lane subwarp XOR 1, 2, 3)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float x = v[i];
        float s = x + __shfl_xor_sync(0xffffffffu, x, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        float xf = __shfl_xor_sync(0xffffffffu, x, 3);
        v[i] = s - 2.0f * xf;
    }

    // Stage 2: stride 16 (16-lane subwarp XOR 4, 8, 12)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float x = v[i];
        float s = x + __shfl_xor_sync(0xffffffffu, x, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        float xf = __shfl_xor_sync(0xffffffffu, x, 12);
        v[i] = s - 2.0f * xf;
    }

    // Stage 3: stride 64 (XOR 16 between lanes 0..15 and 16..31) + scale 1/16
    constexpr float inv16 = 0.0625f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float p0 = v[c];
        float p2 = v[4 + c];
        float p1 = __shfl_xor_sync(0xffffffffu, p0, 16);
        float p3 = __shfl_xor_sync(0xffffffffu, p2, 16);
        float s = (p0 + p1) + (p2 + p3);
        v[c]     = (s - 2.0f * p3) * inv16;
        v[4 + c] = (s - 2.0f * p1) * inv16;
    }
}

__device__ __forceinline__ float swiglu7_scalar(float gate, float lin) {
    float g = fminf(gate, 7.0f);
    float u = fminf(fmaxf(lin, -7.0f), 7.0f);
    // -1.702 * log2(e) = -2.45546695959... -> single-cycle hardware EX2.APPROX!
    float sig = __fdividef(1.0f, 1.0f + exp2f(g * -2.45546696f));
    return g * sig * (u + 1.0f);
}

} // namespace magi2
