#include "magi2_common.cuh"
#include <math_constants.h>

namespace magi2 {

// ---------------------------------------------------------------------------
// 1. Standalone ZERO-Barrier Warp-Shuffle Radix-4 ConvRot-256 on BF16 [rows, cols]
//    4 warps (128 threads) per CTA, 1 warp = 1 group of 256 elems (8 elems/lane)!
// ---------------------------------------------------------------------------
__global__ void convrot256_bf16_kernel(
    const bf16* __restrict__ src,
    bf16* __restrict__ dst,
    int total_groups
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.x * 4 + warp_id;
    if (g >= total_groups) return;
    const bf16* in = src + size_t(g) * 256;
    bf16* out = dst + size_t(g) * 256;

    uint2 p0 = *reinterpret_cast<const uint2*>(in + lane * 4);
    uint2 p1 = *reinterpret_cast<const uint2*>(in + 128 + lane * 4);
    const bf16* b0 = reinterpret_cast<const bf16*>(&p0);
    const bf16* b1 = reinterpret_cast<const bf16*>(&p1);
    float v[8];
    v[0] = __bfloat162float(b0[0]); v[1] = __bfloat162float(b0[1]);
    v[2] = __bfloat162float(b0[2]); v[3] = __bfloat162float(b0[3]);
    v[4] = __bfloat162float(b1[0]); v[5] = __bfloat162float(b1[1]);
    v[6] = __bfloat162float(b1[2]); v[7] = __bfloat162float(b1[3]);

    convrot256_warp_8vals(v);

    bf16 o0[4] = { __float2bfloat16(v[0]), __float2bfloat16(v[1]), __float2bfloat16(v[2]), __float2bfloat16(v[3]) };
    bf16 o1[4] = { __float2bfloat16(v[4]), __float2bfloat16(v[5]), __float2bfloat16(v[6]), __float2bfloat16(v[7]) };
    *reinterpret_cast<uint2*>(out + lane * 4) = *reinterpret_cast<const uint2*>(o0);
    *reinterpret_cast<uint2*>(out + 128 + lane * 4) = *reinterpret_cast<const uint2*>(o1);
}

// ---------------------------------------------------------------------------
// 2. Fused RMSNorm (optional modality-indexed FP32 weight) + optional ConvRot-256
//    Grid: (rows), Block: 256 threads (4 groups of 64 threads for ConvRot!)
// ---------------------------------------------------------------------------
__global__ void rmsnorm_modality_kernel(
    const bf16* __restrict__ x,
    const float* __restrict__ weight, // [num_mod * C] or nullptr
    bf16* __restrict__ out,
    int rows,
    int C,
    int s0, int s1, // modality boundaries: [0..s0)=mod0, [s0..s0+s1)=mod1, [s0+s1..)=mod2
    int num_mod,
    int do_convrot
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x; // 0..255
    const bf16* row_in = x + size_t(r) * C;
    bf16* row_out = out + size_t(r) * C;

    int mod = 0;
    if (num_mod > 1) {
        mod = (r < s0) ? 0 : ((r < s0 + s1) ? 1 : 2);
    }
    const float* w = weight ? (weight + size_t(mod) * C) : nullptr;

    // Pass 1: RMS sum of squares in FP32
    float sq = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) {
        float v = __bfloat162float(row_in[i]);
        sq += v * v;
    }
    // Block reduction across 8 warps
    __shared__ float warp_partials[8];
    sq = warp_sum(sq);
    if ((tid & 31) == 0) warp_partials[tid >> 5] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid < 32) {
        float total = (tid < 8) ? warp_partials[tid] : 0.0f;
        total = warp_sum(total);
        if (tid == 0) inv_rms = rsqrtf(total / float(C) + RMS_EPS);
    }
    __syncthreads();
    float scale = inv_rms;

    if (!do_convrot) {
        for (int i = tid; i < C; i += blockDim.x) {
            float v = __bfloat162float(row_in[i]) * scale;
            if (w) v *= w[i];
            row_out[i] = __float2bfloat16(v);
        }
        return;
    }

    // Fused ConvRot-256: process 256-element chunks using 4 sub-blocks of 64 threads?
    // Even cleaner: loop over chunks of 256, all 256 threads load, first 64 run convrot256_smem_64t!
    // Actually 4 chunks in parallel with 4x256=1024 floats smem (4 KB)! Every thread stays busy!
    __shared__ float smem[4][256];
    int sub = tid >> 6;       // 0..3 (which 256-chunk)
    int sub_tid = tid & 63;   // 0..63
    int n_groups = C >> 8;    // C / 256
    for (int g_base = 0; g_base < n_groups; g_base += 4) {
        int g = g_base + sub;
        if (g < n_groups) {
            int off = g * 256 + sub_tid * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = __bfloat162float(row_in[off + k]) * scale;
                if (w) v *= w[off + k];
                // Round to BF16 before ConvRot to match PyTorch's rotate(rms_norm(x).bf16())
                smem[sub][sub_tid * 4 + k] = __bfloat162float(__float2bfloat16(v));
            }
        }
        __syncthreads();
        if (g < n_groups) {
            // Stage 0: stride 1
            int i0 = sub_tid * 4;
            float a = smem[sub][i0], b = smem[sub][i0+1], c = smem[sub][i0+2], d = smem[sub][i0+3];
            h4_butterfly(a, b, c, d);
            smem[sub][i0] = a; smem[sub][i0+1] = b; smem[sub][i0+2] = c; smem[sub][i0+3] = d;
        }
        __syncthreads();
        if (g < n_groups) {
            // Stage 1: stride 4
            int b1 = (sub_tid >> 2) * 16 + (sub_tid & 3);
            float a = smem[sub][b1], b = smem[sub][b1+4], c = smem[sub][b1+8], d = smem[sub][b1+12];
            h4_butterfly(a, b, c, d);
            smem[sub][b1] = a; smem[sub][b1+4] = b; smem[sub][b1+8] = c; smem[sub][b1+12] = d;
        }
        __syncthreads();
        if (g < n_groups) {
            // Stage 2: stride 16
            int b2 = (sub_tid >> 4) * 64 + (sub_tid & 15);
            float a = smem[sub][b2], b = smem[sub][b2+16], c = smem[sub][b2+32], d = smem[sub][b2+48];
            h4_butterfly(a, b, c, d);
            smem[sub][b2] = a; smem[sub][b2+16] = b; smem[sub][b2+32] = c; smem[sub][b2+48] = d;
        }
        __syncthreads();
        if (g < n_groups) {
            // Stage 3: stride 64 + /16
            int b3 = sub_tid;
            float a = smem[sub][b3], b = smem[sub][b3+64], c = smem[sub][b3+128], d = smem[sub][b3+192];
            h4_butterfly(a, b, c, d);
            constexpr float inv16 = 0.0625f;
            int base_out = g * 256;
            row_out[base_out + b3]       = __float2bfloat16(a * inv16);
            row_out[base_out + b3 + 64]  = __float2bfloat16(b * inv16);
            row_out[base_out + b3 + 128] = __float2bfloat16(c * inv16);
            row_out[base_out + b3 + 192] = __float2bfloat16(d * inv16);
        }
        __syncthreads();
    }
}

// Also provide unscaled FP32 RMSNorm for wide 24576-dim mHC projection input (bf16 -> f32)
__global__ void rmsnorm_wide_to_f32_kernel(
    const bf16* __restrict__ s, // [rows, 24576]
    float* __restrict__ out,    // [rows, 24576]
    int rows,
    int C
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    const bf16* row_in = s + size_t(r) * C;
    float* row_out = out + size_t(r) * C;

    float sq = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) {
        float v = __bfloat162float(row_in[i]);
        sq += v * v;
    }
    __shared__ float warp_partials[8];
    sq = warp_sum(sq);
    if ((tid & 31) == 0) warp_partials[tid >> 5] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid < 32) {
        float total = (tid < 8) ? warp_partials[tid] : 0.0f;
        total = warp_sum(total);
        if (tid == 0) inv_rms = rsqrtf(total / float(C) + RMS_EPS);
    }
    __syncthreads();
    float sc = inv_rms;
    for (int i = tid; i < C; i += blockDim.x) {
        row_out[i] = __bfloat162float(row_in[i]) * sc;
    }
}

// ---------------------------------------------------------------------------
// 2b. Fused mHC Wide RMSNorm + FP32 Linear(24576 -> 24) in one pass.
//     Does not materialize the 400 MB FP32 intermediate.
//     Processes BM=8 rows per 256-thread CTA (8 warps, each warp owns 3 of 24 outputs).
//     Reads `s` once via uint4; `proj` is 2.35 MB.
//     Exact FP32 arithmetic: h[r, o] = dot(s[r], W[o]) / rms(s[r])!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) mhc_pre_proj_fused_kernel(
    const bf16* __restrict__ s,     // [rows, C] BF16 (C = 24576, multiple of 64)
    const float* __restrict__ W,    // [24, C] FP32
    float* __restrict__ h_out,      // [rows, 24] FP32
    int rows,
    int C
) {
    constexpr int BM = 8;
    constexpr int BK = 64;
    int r_base = blockIdx.x * BM;
    if (r_base >= rows) return;

    int tid = threadIdx.x;    // 0..255
    int warp_id = tid >> 5;   // 0..7 -> owns output channels [3*warp_id .. 3*warp_id+2]
    int lane = tid & 31;      // 0..31 -> processes k_loc = lane*2 and lane*2+1 within BK=64!

    __shared__ float sX[BM][BK]; // 2 KB!
    float acc[BM][3];
    float sq_part = 0.0f; // thread tid owns row = tid/32? Even simpler: warp_id loads row warp_id (64 bf16 = 32 lanes x 2)!
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc[m][0] = 0.0f;
        acc[m][1] = 0.0f;
        acc[m][2] = 0.0f;
    }

    int my_load_r = r_base + warp_id;
    bool load_valid = (my_load_r < rows);
    const bf16* my_s_row = s + size_t(my_load_r) * C;

    const float* w0 = W + size_t(warp_id * 3 + 0) * C;
    const float* w1 = W + size_t(warp_id * 3 + 1) * C;
    const float* w2 = W + size_t(warp_id * 3 + 2) * C;

    for (int k0 = 0; k0 < C; k0 += BK) {
        // Each warp loads 1 row x 64 bf16 (lane reads 2 bf16 = 32-bit coalesced load -> 128B per warp!)
        if (load_valid) {
            uint32_t raw2 = *reinterpret_cast<const uint32_t*>(my_s_row + k0 + lane * 2);
            const bf16* bp = reinterpret_cast<const bf16*>(&raw2);
            float v0 = __bfloat162float(bp[0]);
            float v1 = __bfloat162float(bp[1]);
            sX[warp_id][lane * 2 + 0] = v0;
            sX[warp_id][lane * 2 + 1] = v1;
            sq_part = fmaf(v0, v0, fmaf(v1, v1, sq_part));
        } else {
            sX[warp_id][lane * 2 + 0] = 0.0f;
            sX[warp_id][lane * 2 + 1] = 0.0f;
        }
        __syncthreads();

        // Load 2 floats per lane for each of this warp's 3 weight rows (coalesced float2 from L2!)
        float2 fw0 = *reinterpret_cast<const float2*>(w0 + k0 + lane * 2);
        float2 fw1 = *reinterpret_cast<const float2*>(w1 + k0 + lane * 2);
        float2 fw2 = *reinterpret_cast<const float2*>(w2 + k0 + lane * 2);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float x0 = sX[m][lane * 2 + 0];
            float x1 = sX[m][lane * 2 + 1];
            acc[m][0] = fmaf(x0, fw0.x, fmaf(x1, fw0.y, acc[m][0]));
            acc[m][1] = fmaf(x0, fw1.x, fmaf(x1, fw1.y, acc[m][1]));
            acc[m][2] = fmaf(x0, fw2.x, fmaf(x1, fw2.y, acc[m][2]));
        }
        __syncthreads();
    }

    // Reduce sum-of-squares for row (r_base + warp_id) across this warp's 32 lanes!
    __shared__ float sInvRms[BM];
    float row_sq = warp_sum(sq_part);
    if (lane == 0) {
        sInvRms[warp_id] = rsqrtf(row_sq / float(C) + RMS_EPS);
    }
    __syncthreads();

    // Reduce all 8 rows x 3 channels across warp and write normalized logits!
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        int gr = r_base + m;
        if (gr >= rows) break;
        float inv_rms = sInvRms[m];
        float c0 = warp_sum(acc[m][0]) * inv_rms;
        float c1 = warp_sum(acc[m][1]) * inv_rms;
        float c2 = warp_sum(acc[m][2]) * inv_rms;
        if (lane == 0) {
            float* dst = h_out + size_t(gr) * 24 + warp_id * 3;
            dst[0] = c0;
            dst[1] = c1;
            dst[2] = c2;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Fused mHC 20-Iteration 4x4 Sinkhorn in 16 Registers!
//    Input: h_logits [rows, 24] FP32 (+ bias [24] FP32)
//    Output: h_pre [rows, 4] BF16, h_post [rows, 4] BF16, h_res [rows, 16] BF16
//    Replaces 42 PyTorch kernels per branch with ONE single kernel!
// ---------------------------------------------------------------------------
__global__ void mhc_sinkhorn20_kernel(
    const float* __restrict__ h_in,   // [rows, 24]
    const float* __restrict__ bias,   // [24]
    bf16* __restrict__ h_pre_out,     // [rows, 4]
    bf16* __restrict__ h_post_out,    // [rows, 4]
    bf16* __restrict__ h_res_out,     // [rows, 16]
    int rows
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* h = h_in + size_t(r) * 24;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float pre = 1.0f / (1.0f + expf(-(h[i] + bias[i])));
        float post = 2.0f / (1.0f + expf(-(h[4 + i] + bias[4 + i])));
        h_pre_out[size_t(r) * 4 + i] = __float2bfloat16(pre);
        h_post_out[size_t(r) * 4 + i] = __float2bfloat16(post);
    }

    // Load 4x4 logits into 16 registers and run row-wise softmax + EPS
    float m[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float rmax = -1.0e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = h[8 + i * 4 + j] + bias[8 + i * 4 + j];
            m[i][j] = v;
            rmax = fmaxf(rmax, v);
        }
        float rsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            m[i][j] = expf(m[i][j] - rmax);
            rsum += m[i][j];
        }
        float inv = 1.0f / rsum;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            m[i][j] = m[i][j] * inv + MHC_EPS;
        }
    }

    // Exact 20 Sinkhorn iterations in registers: col-normalize (dim=-2), then row-normalize (dim=-1)
    #pragma unroll
    for (int it = 0; it < 20; ++it) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float csum = m[0][j] + m[1][j] + m[2][j] + m[3][j] + MHC_EPS;
            float inv = 1.0f / csum;
            m[0][j] *= inv; m[1][j] *= inv; m[2][j] *= inv; m[3][j] *= inv;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float rsum = m[i][0] + m[i][1] + m[i][2] + m[i][3] + MHC_EPS;
            float inv = 1.0f / rsum;
            m[i][0] *= inv; m[i][1] *= inv; m[i][2] *= inv; m[i][3] *= inv;
        }
    }

    bf16* dst = h_res_out + size_t(r) * 16;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst[i * 4 + j] = __float2bfloat16(m[i][j]);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Vectorized uint4 (8 BF16/thread) Fused mHC Mix (Pre)
//    branch_in[r, c] = sum_{n=0..3} h_pre[r, n] * s[r, n, c]
// ---------------------------------------------------------------------------
__global__ void mhc_mix4_kernel(
    const bf16* __restrict__ s,     // [rows, 4, C] (C multiple of 8)
    const bf16* __restrict__ h_pre, // [rows, 4]
    bf16* __restrict__ out,         // [rows, C]
    int rows, int C
) {
    int r = blockIdx.y;
    int c8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (r >= rows || c8 >= C) return;

    float p0 = __bfloat162float(h_pre[size_t(r) * 4 + 0]);
    float p1 = __bfloat162float(h_pre[size_t(r) * 4 + 1]);
    float p2 = __bfloat162float(h_pre[size_t(r) * 4 + 2]);
    float p3 = __bfloat162float(h_pre[size_t(r) * 4 + 3]);

    size_t base = size_t(r) * 4 * C + c8;
    uint4 u0 = *reinterpret_cast<const uint4*>(s + base + 0 * C);
    uint4 u1 = *reinterpret_cast<const uint4*>(s + base + 1 * C);
    uint4 u2 = *reinterpret_cast<const uint4*>(s + base + 2 * C);
    uint4 u3 = *reinterpret_cast<const uint4*>(s + base + 3 * C);
    const bf16* b0 = reinterpret_cast<const bf16*>(&u0);
    const bf16* b1 = reinterpret_cast<const bf16*>(&u1);
    const bf16* b2 = reinterpret_cast<const bf16*>(&u2);
    const bf16* b3 = reinterpret_cast<const bf16*>(&u3);
    bf16 ob[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float acc = p0 * __bfloat162float(b0[k])
                  + p1 * __bfloat162float(b1[k])
                  + p2 * __bfloat162float(b2[k])
                  + p3 * __bfloat162float(b3[k]);
        ob[k] = __float2bfloat16(acc);
    }
    *reinterpret_cast<uint4*>(out + size_t(r) * C + c8) = *reinterpret_cast<const uint4*>(ob);
}

// ---------------------------------------------------------------------------
// 5. Vectorized uint4 (8 BF16/thread) Fused mHC Post
//    s_out[r, i, c] = sum_j h_res[r, i, j] * s[r, j, c] + h_post[r, i] * out[r, c]
// ---------------------------------------------------------------------------
__global__ void mhc_post4_kernel(
    const bf16* __restrict__ s_in,   // [rows, 4, C] (C multiple of 8)
    const bf16* __restrict__ out,    // [rows, C]
    const bf16* __restrict__ h_post, // [rows, 4]
    const bf16* __restrict__ h_res,  // [rows, 16]
    bf16* __restrict__ s_out,        // [rows, 4, C] (can alias s_in!)
    int rows, int C
) {
    int r = blockIdx.y;
    int c8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (r >= rows || c8 >= C) return;

    size_t base = size_t(r) * 4 * C + c8;
    uint4 u0 = *reinterpret_cast<const uint4*>(s_in + base + 0 * C);
    uint4 u1 = *reinterpret_cast<const uint4*>(s_in + base + 1 * C);
    uint4 u2 = *reinterpret_cast<const uint4*>(s_in + base + 2 * C);
    uint4 u3 = *reinterpret_cast<const uint4*>(s_in + base + 3 * C);
    uint4 ub = *reinterpret_cast<const uint4*>(out + size_t(r) * C + c8);

    const bf16* b0 = reinterpret_cast<const bf16*>(&u0);
    const bf16* b1 = reinterpret_cast<const bf16*>(&u1);
    const bf16* b2 = reinterpret_cast<const bf16*>(&u2);
    const bf16* b3 = reinterpret_cast<const bf16*>(&u3);
    const bf16* bb = reinterpret_cast<const bf16*>(&ub);

    float s0[8], s1[8], s2[8], s3[8], bv[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        s0[k] = __bfloat162float(b0[k]);
        s1[k] = __bfloat162float(b1[k]);
        s2[k] = __bfloat162float(b2[k]);
        s3[k] = __bfloat162float(b3[k]);
        bv[k] = __bfloat162float(bb[k]);
    }

    const bf16* hr = h_res + size_t(r) * 16;
    const bf16* hp = h_post + size_t(r) * 4;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float r0 = __bfloat162float(hr[i * 4 + 0]);
        float r1 = __bfloat162float(hr[i * 4 + 1]);
        float r2 = __bfloat162float(hr[i * 4 + 2]);
        float r3 = __bfloat162float(hr[i * 4 + 3]);
        float pi = __bfloat162float(hp[i]);
        bf16 ob[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float acc = r0 * s0[k] + r1 * s1[k] + r2 * s2[k] + r3 * s3[k];
            ob[k] = __float2bfloat16(fmaf(pi, bv[k], acc));
        }
        *reinterpret_cast<uint4*>(s_out + base + i * C) = *reinterpret_cast<const uint4*>(ob);
    }
}

// ---------------------------------------------------------------------------
// 6. ZERO-Barrier Warp-Shuffle Fused SwiGLU7 + optional ConvRot-256:
//    Input: pair [rows, 2 * D] BF16 (gate = pair[:, :D], lin = pair[:, D:])
//    Output: out [rows, D] BF16 (D % 256 == 0)
//    Grid: (rows, D / 256), Block: 32 threads (1 warp = 1 group of 256!)
// ---------------------------------------------------------------------------
__global__ void swiglu7_convrot256_kernel(
    const bf16* __restrict__ pair,
    bf16* __restrict__ out,
    int rows,
    int D,
    int do_convrot
) {
    int r = blockIdx.x;
    int g = blockIdx.y; // 0 .. D/256 - 1
    if (r >= rows) return;
    int lane = threadIdx.x; // 0..31

    const bf16* gate_row = pair + size_t(r) * (2 * D) + g * 256;
    const bf16* lin_row  = gate_row + D;
    bf16* dst = out + size_t(r) * D + g * 256;

    uint2 g0p = *reinterpret_cast<const uint2*>(gate_row + lane * 4);
    uint2 l0p = *reinterpret_cast<const uint2*>(lin_row  + lane * 4);
    uint2 g1p = *reinterpret_cast<const uint2*>(gate_row + 128 + lane * 4);
    uint2 l1p = *reinterpret_cast<const uint2*>(lin_row  + 128 + lane * 4);
    const bf16* g0 = reinterpret_cast<const bf16*>(&g0p);
    const bf16* l0 = reinterpret_cast<const bf16*>(&l0p);
    const bf16* g1 = reinterpret_cast<const bf16*>(&g1p);
    const bf16* l1 = reinterpret_cast<const bf16*>(&l1p);

    float v[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float h0 = swiglu7_scalar(__bfloat162float(g0[k]), __bfloat162float(l0[k]));
        float h1 = swiglu7_scalar(__bfloat162float(g1[k]), __bfloat162float(l1[k]));
        v[k]     = __bfloat162float(__float2bfloat16(h0));
        v[4 + k] = __bfloat162float(__float2bfloat16(h1));
    }
    if (do_convrot) {
        convrot256_warp_8vals(v);
    }

    bf16 o0[4] = { __float2bfloat16(v[0]), __float2bfloat16(v[1]), __float2bfloat16(v[2]), __float2bfloat16(v[3]) };
    bf16 o1[4] = { __float2bfloat16(v[4]), __float2bfloat16(v[5]), __float2bfloat16(v[6]), __float2bfloat16(v[7]) };
    *reinterpret_cast<uint2*>(dst + lane * 4) = *reinterpret_cast<const uint2*>(o0);
    *reinterpret_cast<uint2*>(dst + 128 + lane * 4) = *reinterpret_cast<const uint2*>(o1);
}

// ---------------------------------------------------------------------------
// 7. Fused Q/K Modality RMSNorm + 4-Axis Multimodal RoPE + Sequence Scatter
//    qkv_mod [rows, Q_SIZE + 2*KV_SIZE] (modality-sorted order!)
//    perm[mod_row] = seq_row -> writes directly into sequence-ordered Q/K/V!
//    Grid: (rows, H_q + 2*H_kv), Block: 128 threads (1 thread = 1 head_dim elem)
// ---------------------------------------------------------------------------
__global__ void qknorm_rope_scatter_kernel(
    const bf16* __restrict__ qkv_mod, // [rows, (H_q + 2*H_kv) * 128]
    const float* __restrict__ q_norm_w, // [num_mod * 128]
    const float* __restrict__ k_norm_w, // [num_mod * 128]
    const float* __restrict__ rope,     // [rows, rope_dim] in sequence order! [sin | cos]
    const int32_t* __restrict__ perm,   // perm[mod_r] = seq_r
    bf16* __restrict__ q_seq,           // [rows, H_q, 128]
    bf16* __restrict__ k_seq,           // [rows, H_kv, 128]
    bf16* __restrict__ v_seq,           // [rows, H_kv, 128]
    int rows, int H_q, int H_kv, int rope_dim,
    int s0, int s1, int num_mod
) {
    int r_mod = blockIdx.x;
    int h_idx = blockIdx.y;
    int d = threadIdx.x; // 0..127
    if (r_mod >= rows) return;

    int total_h = H_q + 2 * H_kv;
    int r_seq = perm[r_mod];
    const bf16* src = qkv_mod + (size_t(r_mod) * total_h + h_idx) * 128;

    // V heads: straight copy to sequence order
    if (h_idx >= H_q + H_kv) {
        int vh = h_idx - (H_q + H_kv);
        v_seq[(size_t(r_seq) * H_kv + vh) * 128 + d] = src[d];
        return;
    }

    bool is_q = (h_idx < H_q);
    int mod = 0;
    if (num_mod > 1) {
        mod = (r_mod < s0) ? 0 : ((r_mod < s0 + s1) ? 1 : 2);
    }
    const float* nw = (is_q ? q_norm_w : k_norm_w) + mod * 128;

    // RMSNorm across 128 elements (4 warps)
    float x = __bfloat162float(src[d]);
    float sq = warp_sum(x * x);
    __shared__ float wp[4];
    __shared__ float normed[128];
    if ((d & 31) == 0) wp[d >> 5] = sq;
    __syncthreads();
    __shared__ float inv;
    if (d < 32) {
        float t = (d < 4) ? wp[d] : 0.0f;
        t = warp_sum(t);
        if (d == 0) inv = rsqrtf(t / 128.0f + RMS_EPS);
    }
    __syncthreads();
    normed[d] = x * inv * nw[d];
    __syncthreads();

    // Apply RoPE in sequence order: [sin | cos], half = rope_dim / 2
    int half = rope_dim >> 1;
    float out = normed[d];
    if (d < 2 * half) {
        int j = (d < half) ? d : (d - half);
        const float* rp = rope + size_t(r_seq) * rope_dim;
        float s_val = rp[j];
        float c_val = rp[half + j];
        float x1 = normed[j];
        float x2 = normed[half + j];
        out = (d < half) ? (x1 * c_val - x2 * s_val) : (x2 * c_val + x1 * s_val);
    }

    if (is_q) {
        q_seq[(size_t(r_seq) * H_q + h_idx) * 128 + d] = __float2bfloat16(out);
    } else {
        int kh = h_idx - H_q;
        k_seq[(size_t(r_seq) * H_kv + kh) * 128 + d] = __float2bfloat16(out);
    }
}

// ---------------------------------------------------------------------------
// 8. Fused Attention Output Gate + Modality Gather + ConvRot-256
//    attn_seq [rows, H_q, 128] (seq order), g_mod [rows, H_q] FP32 (mod order)
//    out_mod [rows, H_q * 128] BF16 (mod order, ConvRot-256 rotated!)
//    Grid: (rows, H_q / 2), Block: 64 threads (1 block = 2 heads = 256 elems!)
// ---------------------------------------------------------------------------
__global__ void attn_gate_gather_convrot_kernel(
    const bf16* __restrict__ attn_seq,
    const float* __restrict__ g_mod,
    const int32_t* __restrict__ perm, // perm[mod_r] = seq_r
    bf16* __restrict__ out_mod,
    int rows, int H_q, int do_convrot
) {
    int r_mod = blockIdx.x;
    int g_idx = blockIdx.y; // 0 .. H_q/2 - 1 (each group = 2 heads = 256 elems)
    if (r_mod >= rows) return;
    int tid = threadIdx.x; // 0..63
    __shared__ float smem[256];

    int r_seq = perm[r_mod];
    int h0 = g_idx * 2;
    int h1 = h0 + 1;
    float gate0 = 1.0f / (1.0f + expf(-g_mod[size_t(r_mod) * H_q + h0]));
    float gate1 = 1.0f / (1.0f + expf(-g_mod[size_t(r_mod) * H_q + h1]));

    const bf16* a0 = attn_seq + (size_t(r_seq) * H_q + h0) * 128;
    const bf16* a1 = attn_seq + (size_t(r_seq) * H_q + h1) * 128;
    bf16* dst = out_mod + size_t(r_mod) * (H_q * 128) + g_idx * 256;

    // tid 0..31 loads head h0 (4 elems each), tid 32..63 loads head h1 (4 elems each)
    int local_h = tid >> 5;
    int off = (tid & 31) * 4;
    const bf16* src = local_h ? a1 : a0;
    float gv = local_h ? gate1 : gate0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float v = __bfloat162float(src[off + k]) * gv;
        if (do_convrot) {
            smem[tid * 4 + k] = __bfloat162float(__float2bfloat16(v));
        } else {
            dst[tid * 4 + k] = __float2bfloat16(v);
        }
    }
    if (!do_convrot) return;
    __syncthreads();

    convrot256_smem_64t(smem, tid);

    bf16 ob[4];
    ob[0] = __float2bfloat16(smem[tid * 4 + 0]);
    ob[1] = __float2bfloat16(smem[tid * 4 + 1]);
    ob[2] = __float2bfloat16(smem[tid * 4 + 2]);
    ob[3] = __float2bfloat16(smem[tid * 4 + 3]);
    *reinterpret_cast<uint2*>(dst + tid * 4) = *reinterpret_cast<const uint2*>(ob);
}

// ---------------------------------------------------------------------------
// 9. Fused MoE Router Sigmoid + Expert Bias Steering + Top-8 + L1 Norm * 5.16
//    logits [lH, S, 256] FP32, bias [lH, 256] FP32
//    out_ids [lH, S, 8] int32, out_probs [lH, S, 8] FP32
//    Grid: (S, lH), Block: 256 threads (1 thread = 1 expert!)
// ---------------------------------------------------------------------------
template<bool CaptureScores>
__global__ void moe_router_top8_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs,
    float* __restrict__ out_scores,
    float* __restrict__ out_sigmoid,
    int S, int lH, float route_scale
) {
    int s = blockIdx.x;
    int h = blockIdx.y;
    int e = threadIdx.x; // 0..255
    if (s >= S || h >= lH) return;

    float raw = logits[(size_t(h) * S + s) * 256 + e];
    float sc = 1.0f / (1.0f + expf(-raw));
    float bsc = sc + bias[h * 256 + e];
    if constexpr (CaptureScores) {
        size_t i = (size_t(h) * S + s) * 256 + e;
        out_scores[i] = bsc;
        out_sigmoid[i] = sc;
    }

    __shared__ float s_biased[256];
    __shared__ float s_scores[256];
    s_biased[e] = bsc;
    s_scores[e] = sc;
    // Keep invalid scores out of the reduction. A failed row carries an
    // invalid negative ID for the host to report, never a shared-array index.
    if (__syncthreads_or(!isfinite(raw) || !isfinite(bsc))) {
        if (e < 8) {
            size_t i = (size_t(h) * S + s) * 8 + e;
            out_ids[i] = -1;
            out_probs[i] = 0.0f;
        }
        return;
    }

    // Iterative top-8 selection using one warp, breaking ties by lowest index.
    if (e < 32) {
        int top_idx[8];
        float top_sc[8];
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float best_v = -CUDART_INF_F;
            int best_i = 256;
            #pragma unroll
            for (int j = e; j < 256; j += 32) {
                float v = s_biased[j];
                if (v > best_v || (v == best_v && j < best_i)) {
                    best_v = v;
                    best_i = j;
                }
            }
            // Warp-reduce (best_v, best_i)
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
                int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (e == 0) {
                top_idx[k] = best_i;
                top_sc[k] = s_scores[best_i];
                sum += top_sc[k];
                s_biased[best_i] = -CUDART_INF_F;
            }
            __syncwarp();
        }
        if (e == 0) {
            float inv = route_scale / fmaxf(sum, 1.0e-12f);
            size_t base = (size_t(h) * S + s) * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                out_ids[base + k] = top_idx[k];
                out_probs[base + k] = top_sc[k] * inv;
            }
        }
    }
}

} // namespace magi2

extern "C" {

int magi2_convrot256_bf16(const void* src, void* dst, int rows, int cols, cudaStream_t stream) {
    if (cols % 256 != 0) return -1;
    int total_groups = rows * (cols / 256);
    if (total_groups == 0) return 0;
    int blocks = (total_groups + 3) / 4;
    magi2::convrot256_bf16_kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const magi2::bf16*>(src),
        static_cast<magi2::bf16*>(dst),
        total_groups
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_rmsnorm_modality(
    const void* x, const float* weight, void* out,
    int rows, int C, int s0, int s1, int num_mod, int do_convrot,
    cudaStream_t stream
) {
    if (rows == 0) return 0;
    if (do_convrot && (C % 256 != 0)) return -1;
    magi2::rmsnorm_modality_kernel<<<rows, 256, 0, stream>>>(
        static_cast<const magi2::bf16*>(x), weight,
        static_cast<magi2::bf16*>(out),
        rows, C, s0, s1, num_mod, do_convrot
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_rmsnorm_wide_to_f32(const void* s, float* out, int rows, int C, cudaStream_t stream) {
    if (rows == 0) return 0;
    magi2::rmsnorm_wide_to_f32_kernel<<<rows, 256, 0, stream>>>(
        static_cast<const magi2::bf16*>(s), out, rows, C
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_mhc_pre_proj_fused(
    const void* s, const float* W, float* h_out, int rows, int C, cudaStream_t stream
) {
    if (rows == 0) return 0;
    int blocks = (rows + 7) / 8;
    magi2::mhc_pre_proj_fused_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const magi2::bf16*>(s), W, h_out, rows, C
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_mhc_sinkhorn20(
    const float* h_in, const float* bias,
    void* h_pre_out, void* h_post_out, void* h_res_out,
    int rows, cudaStream_t stream
) {
    if (rows == 0) return 0;
    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    magi2::mhc_sinkhorn20_kernel<<<blocks, threads, 0, stream>>>(
        h_in, bias,
        static_cast<magi2::bf16*>(h_pre_out),
        static_cast<magi2::bf16*>(h_post_out),
        static_cast<magi2::bf16*>(h_res_out),
        rows
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_mhc_mix4(
    const void* s, const void* h_pre, void* out,
    int rows, int C, cudaStream_t stream
) {
    if (rows == 0) return 0;
    dim3 block(256);
    dim3 grid(((C / 8) + 255) / 256, rows);
    magi2::mhc_mix4_kernel<<<grid, block, 0, stream>>>(
        static_cast<const magi2::bf16*>(s),
        static_cast<const magi2::bf16*>(h_pre),
        static_cast<magi2::bf16*>(out),
        rows, C
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_mhc_post4(
    const void* s_in, const void* out, const void* h_post, const void* h_res,
    void* s_out, int rows, int C, cudaStream_t stream
) {
    if (rows == 0) return 0;
    dim3 block(256);
    dim3 grid(((C / 8) + 255) / 256, rows);
    magi2::mhc_post4_kernel<<<grid, block, 0, stream>>>(
        static_cast<const magi2::bf16*>(s_in),
        static_cast<const magi2::bf16*>(out),
        static_cast<const magi2::bf16*>(h_post),
        static_cast<const magi2::bf16*>(h_res),
        static_cast<magi2::bf16*>(s_out),
        rows, C
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_swiglu7_convrot256(
    const void* pair, void* out, int rows, int D, int do_convrot, cudaStream_t stream
) {
    if (rows == 0) return 0;
    if (D % 256 != 0) return -1;
    dim3 grid(rows, D / 256);
    magi2::swiglu7_convrot256_kernel<<<grid, 32, 0, stream>>>(
        static_cast<const magi2::bf16*>(pair),
        static_cast<magi2::bf16*>(out),
        rows, D, do_convrot
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_qknorm_rope_scatter(
    const void* qkv_mod, const float* q_norm_w, const float* k_norm_w,
    const float* rope, const int32_t* perm,
    void* q_seq, void* k_seq, void* v_seq,
    int rows, int H_q, int H_kv, int rope_dim,
    int s0, int s1, int num_mod, cudaStream_t stream
) {
    if (rows == 0) return 0;
    dim3 grid(rows, H_q + 2 * H_kv);
    magi2::qknorm_rope_scatter_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const magi2::bf16*>(qkv_mod),
        q_norm_w, k_norm_w, rope, perm,
        static_cast<magi2::bf16*>(q_seq),
        static_cast<magi2::bf16*>(k_seq),
        static_cast<magi2::bf16*>(v_seq),
        rows, H_q, H_kv, rope_dim, s0, s1, num_mod
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_attn_gate_gather_convrot(
    const void* attn_seq, const float* g_mod, const int32_t* perm,
    void* out_mod, int rows, int H_q, int do_convrot, cudaStream_t stream
) {
    if (rows == 0) return 0;
    if (H_q % 2 != 0) return -1;
    dim3 grid(rows, H_q / 2);
    magi2::attn_gate_gather_convrot_kernel<<<grid, 64, 0, stream>>>(
        static_cast<const magi2::bf16*>(attn_seq), g_mod, perm,
        static_cast<magi2::bf16*>(out_mod),
        rows, H_q, do_convrot
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_moe_router_top8(
    const float* logits, const float* bias,
    int32_t* out_ids, float* out_probs,
    int S, int lH, float route_scale, cudaStream_t stream
) {
    if (S == 0 || lH == 0) return 0;
    dim3 grid(S, lH);
    magi2::moe_router_top8_kernel<false><<<grid, 256, 0, stream>>>(
        logits, bias, out_ids, out_probs, nullptr, nullptr, S, lH, route_scale
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_moe_router_top8_capture(
    const float* logits, const float* bias,
    int32_t* out_ids, float* out_probs, float* out_scores, float* out_sigmoid,
    int S, int lH, float route_scale, cudaStream_t stream
) {
    if (S == 0 || lH == 0) return 0;
    dim3 grid(S, lH);
    magi2::moe_router_top8_kernel<true><<<grid, 256, 0, stream>>>(
        logits, bias, out_ids, out_probs, out_scores, out_sigmoid, S, lH, route_scale
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

} // extern "C"
