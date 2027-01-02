#include "magi2_common.cuh"

// Historical snap1 routed-expert kernels. The INT8 path keeps its own launchers.
namespace magi2::snap1 {

__device__ __forceinline__ uint32_t int4x2_to_bf16x2_raw(int8_t byte_val) {
    int32_t v = static_cast<int32_t>(byte_val);
    int32_t lo = ((v & 15) ^ 8) - 8;
    int32_t hi = v >> 4;
    bf162 res = __floats2bfloat162_rn(static_cast<float>(lo), static_cast<float>(hi));
    return *reinterpret_cast<const uint32_t*>(&res);
}

__device__ __forceinline__ float swiglu7_scalar(float gate, float lin) {
    float g = fminf(gate, 7.0f);
    float u = fminf(fmaxf(lin, -7.0f), 7.0f);
    float sig = 1.0f / (1.0f + expf(-1.702f * g));
    return g * sig * (u + 1.0f);
}

__global__ void convrot256_bf16_kernel(
    const bf16* __restrict__ src,
    bf16* __restrict__ dst,
    int total_groups
) {
    int g = blockIdx.x;
    if (g >= total_groups) return;
    int tid = threadIdx.x; // 0..63
    __shared__ float smem[256];
    const bf16* in = src + size_t(g) * 256;
    bf16* out = dst + size_t(g) * 256;

    // Vectorized load 4 bf16 (uint2 = 8 bytes) per thread
    uint2 v = *reinterpret_cast<const uint2*>(in + tid * 4);
    const bf16* bp = reinterpret_cast<const bf16*>(&v);
    smem[tid * 4 + 0] = __bfloat162float(bp[0]);
    smem[tid * 4 + 1] = __bfloat162float(bp[1]);
    smem[tid * 4 + 2] = __bfloat162float(bp[2]);
    smem[tid * 4 + 3] = __bfloat162float(bp[3]);
    __syncthreads();

    convrot256_smem_64t(smem, tid);

    bf16 ob[4];
    ob[0] = __float2bfloat16(smem[tid * 4 + 0]);
    ob[1] = __float2bfloat16(smem[tid * 4 + 1]);
    ob[2] = __float2bfloat16(smem[tid * 4 + 2]);
    ob[3] = __float2bfloat16(smem[tid * 4 + 3]);
    *reinterpret_cast<uint2*>(out + tid * 4) = *reinterpret_cast<const uint2*>(ob);
}

static constexpr int W4_BM = 64;
static constexpr int W4_BN = 128;
static constexpr int W4_BK = 64;
static constexpr int W4_SA_STRIDE = W4_BK + 8;       // 72 bf16 = 144 bytes (16B aligned)
static constexpr int W4_SB_STRIDE = (W4_BK / 2) + 16; // 48 int8 = 48 bytes (16B aligned)
static constexpr int W4_THREADS = 256;
static constexpr int W4_MIN_ACTIVE_BLOCKS = 2;
static constexpr int W4_A_BYTES = W4_BM * W4_SA_STRIDE * sizeof(bf16);
static constexpr int W4_B_BYTES = W4_BN * W4_SB_STRIDE;
static constexpr int W4_STAGE_BYTES = W4_A_BYTES + 2 * W4_B_BYTES;
static constexpr int W4_H_HALF_BYTES = W4_BM * W4_BN * sizeof(bf16);
static constexpr int W4_ROT_OFFSET = W4_STAGE_BYTES + W4_H_HALF_BYTES;
static constexpr int W4_SHARED_BYTES = W4_ROT_OFFSET + 4 * (2 * W4_BN) * sizeof(float);
static_assert(W4_A_BYTES % 16 == 0 && W4_B_BYTES % 16 == 0);
static_assert(W4_SA_STRIDE * sizeof(bf16) % 16 == 0 && W4_SB_STRIDE % 16 == 0);
static_assert(W4_H_HALF_BYTES <= W4_STAGE_BYTES); // Half 1 aliases only the retired stage.
static_assert(W4_STAGE_BYTES % alignof(bf16) == 0 && W4_ROT_OFFSET % alignof(float) == 0);

__device__ __forceinline__ void cp_async_16b_w4(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
    }
}

struct MoeTileDesc {
    int32_t expert_idx; // local expert index in [0 .. lE-1]
    int32_t row_offset; // start row in X_sorted / Y_sorted for this expert
    int32_t row_count;  // total rows routed to this expert
    int32_t m_local;    // tile offset within this expert (multiple of W4_BM)
    int32_t n_base;     // output column offset (multiple of W4_BN)
};
// ---------------------------------------------------------------------------
// 3b. FUSED Persistent Grouped MoE: W_gate + W_up + SwiGLU7 + ConvRot-256!
//     Computes ONE 256-col ConvRot group of hidden output [64, 256] directly in
//     registers + shared memory:
//       - Does not materialize the 3.52 GB `pair_sorted` buffer.
//       - Reuses the same X_sorted load for both W_gate and W_up.
//       - Evaluates exact SwiGLU7 in FP32, rounds to BF16, runs exact Radix-4
//         ConvRot-256 in shared memory, and writes h_rot_sorted [total_routed, D]!
//     Each MoeTileDesc has `n_base` in {0, 256, 512, ..., D-256} (D = 2048 -> 8 tiles/m-block).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(W4_THREADS) moe_grouped_gate_up_swiglu_rot_w4a16_kernel(
    const bf16* __restrict__ X_sorted,     // [total_routed, K=512]
    const int8_t* __restrict__ W_bank,     // [lE, 2*D, K/2] (gate=[0..D), up=[D..2*D))
    const float* __restrict__ Scales_bank, // [lE, 2*D]
    bf16* __restrict__ H_rot_sorted,       // [total_routed, D=2048]
    const MoeTileDesc* __restrict__ tiles,
    int num_tiles,
    int D, int K
) {
    int t_idx = blockIdx.x;
    if (t_idx >= num_tiles) return;
    MoeTileDesc td = tiles[t_idx];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;  // 0..7
    int lane = tid & 31;
    int wm = (warp_id >> 2) * 32; // 0 or 32
    int wn = (warp_id & 3) * 32;  // 0, 32, 64, 96
    int gid = lane >> 2;          // 0..7
    int tig = lane & 3;           // 0..3

    int K_half = K >> 1;
    size_t w_stride = size_t(2 * D) * K_half;
    size_t s_stride = size_t(2 * D);

    const bf16* X_e = X_sorted + size_t(td.row_offset) * K;
    bf16* H_e = H_rot_sorted + size_t(td.row_offset) * D;
    const int8_t* W_e = W_bank + size_t(td.expert_idx) * w_stride;
    const float* S_e = Scales_bank + size_t(td.expert_idx) * s_stride;

    extern __shared__ uint4 shared_storage[];
    auto* workspace = reinterpret_cast<unsigned char*>(shared_storage);
    auto* sA = reinterpret_cast<bf16*>(workspace);
    auto* sB = reinterpret_cast<int8_t (*)[W4_B_BYTES]>(workspace + W4_A_BYTES);
    bf16* h_first = reinterpret_cast<bf16*>(workspace + W4_STAGE_BYTES);
    bf16* h_second = reinterpret_cast<bf16*>(workspace);

    int num_stages = K / W4_BK;

    // Two 128-col halves (half=0: cols [0..128), half=1: cols [128..256) within td.n_base)
    for (int half = 0; half < 2; ++half) {
        int n_gate = td.n_base + half * 128;
        int n_up = D + n_gate;

        float acc_g[2][4][4];
        float acc_u[2][4][4];
        #pragma unroll
        for (int im = 0; im < 2; ++im)
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                acc_g[im][in][0] = acc_g[im][in][1] = acc_g[im][in][2] = acc_g[im][in][3] = 0.0f;
                acc_u[im][in][0] = acc_u[im][in][1] = acc_u[im][in][2] = acc_u[im][in][3] = 0.0f;
            }

        for (int st = 0; st < num_stages; ++st) {
            int k0 = st * W4_BK;
            // Load sA [64 x 64] BF16 (once for BOTH gate and up!)
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int idx = tid + step * 256;
                int rm = idx >> 3;
                int rk = (idx & 7) << 3;
                int gm = td.m_local + rm;
                cp_async_16b_w4(
                    &sA[rm * W4_SA_STRIDE + rk],
                    X_e + size_t(gm) * K + k0 + rk,
                    gm < td.row_count
                );
            }
            // Load sB[0] = W_gate[n_gate..n_gate+128] AND sB[1] = W_up[n_up..n_up+128] simultaneously!
            {
                int rn = tid >> 1;
                int rk_b = (tid & 1) << 4;
                cp_async_16b_w4(
                    &sB[0][rn * W4_SB_STRIDE + rk_b],
                    W_e + size_t(n_gate + rn) * K_half + (k0 >> 1) + rk_b,
                    (n_gate + rn) < D
                );
                cp_async_16b_w4(
                    &sB[1][rn * W4_SB_STRIDE + rk_b],
                    W_e + size_t(n_up + rn) * K_half + (k0 >> 1) + rk_b,
                    (n_up + rn) < 2 * D
                );
            }
            asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n" ::);
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int kk = ks * 16;
                int kk_b = ks * 8;
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    int r_ld = wm + im * 16 + (lane & 15);
                    int c_ld = kk + ((lane >> 4) * 8);
                    uint32_t sa_addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sA[r_ld * W4_SA_STRIDE + c_ld])
                    );
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(a_frag[im][0]), "=r"(a_frag[im][1]), "=r"(a_frag[im][2]), "=r"(a_frag[im][3])
                        : "r"(sa_addr)
                    );
                }
                // Gate MMA
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    int rn = wn + in * 8 + gid;
                    uint32_t b0 = int4x2_to_bf16x2_raw(sB[0][rn * W4_SB_STRIDE + kk_b + tig]);
                    uint32_t b1 = int4x2_to_bf16x2_raw(sB[0][rn * W4_SB_STRIDE + kk_b + tig + 4]);
                    #pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        mma_m16n8k16_bf16(
                            acc_g[im][in][0], acc_g[im][in][1], acc_g[im][in][2], acc_g[im][in][3],
                            a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3], b0, b1
                        );
                    }
                }
                // Up MMA (reuses exact same a_frag in registers — ZERO extra sA load!)
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    int rn = wn + in * 8 + gid;
                    uint32_t b0 = int4x2_to_bf16x2_raw(sB[1][rn * W4_SB_STRIDE + kk_b + tig]);
                    uint32_t b1 = int4x2_to_bf16x2_raw(sB[1][rn * W4_SB_STRIDE + kk_b + tig + 4]);
                    #pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        mma_m16n8k16_bf16(
                            acc_u[im][in][0], acc_u[im][in][1], acc_u[im][in][2], acc_u[im][in][3],
                            a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3], b0, b1
                        );
                    }
                }
            }
            __syncthreads();
        }

        // All threads have finished reading the stage. Only the final half
        // stores over it; the first half must survive the second half's MMA.
        bf16* sH = half == 0 ? h_first : h_second;
        // Apply gate/up scales and exact SwiGLU7, storing one BF16 half.
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0 = wn + in * 8 + 2 * tig;
            int c1 = c0 + 1;
            int scale_base = td.n_base + half * W4_BN;
            float sg0 = S_e[scale_base + c0];
            float sg1 = S_e[scale_base + c1];
            float su0 = S_e[D + scale_base + c0];
            float su1 = S_e[D + scale_base + c1];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = wm + im * 16 + gid;
                int r1 = r0 + 8;
                // Round gate & up to BF16 before SwiGLU7 to match PyTorch's swiglu7(pair.bf16())!
                float g00 = __bfloat162float(__float2bfloat16(acc_g[im][in][0] * sg0));
                float u00 = __bfloat162float(__float2bfloat16(acc_u[im][in][0] * su0));
                float g01 = __bfloat162float(__float2bfloat16(acc_g[im][in][1] * sg1));
                float u01 = __bfloat162float(__float2bfloat16(acc_u[im][in][1] * su1));
                sH[r0 * W4_BN + c0] = __float2bfloat16(swiglu7_scalar(g00, u00));
                sH[r0 * W4_BN + c1] = __float2bfloat16(swiglu7_scalar(g01, u01));

                float g10 = __bfloat162float(__float2bfloat16(acc_g[im][in][2] * sg0));
                float u10 = __bfloat162float(__float2bfloat16(acc_u[im][in][2] * su0));
                float g11 = __bfloat162float(__float2bfloat16(acc_g[im][in][3] * sg1));
                float u11 = __bfloat162float(__float2bfloat16(acc_u[im][in][3] * su1));
                sH[r1 * W4_BN + c0] = __float2bfloat16(swiglu7_scalar(g10, u10));
                sH[r1 * W4_BN + c1] = __float2bfloat16(swiglu7_scalar(g11, u11));
            }
        }
        __syncthreads();
    }

    // Rotate four rows at a time in scratch disjoint from both live H halves.
    auto* sRot_base = reinterpret_cast<float*>(workspace + W4_ROT_OFFSET);
    int sub = tid >> 6;     // 0..3 (which row of the 4-row batch)
    int stid = tid & 63;    // 0..63
    float* my_row = sRot_base + sub * 256;

    for (int r_base = 0; r_base < W4_BM; r_base += 4) {
        int r_loc = r_base + sub;
        int gm = td.m_local + r_loc;
        if (gm < td.row_count) {
            int col = stid * 4;
            const bf16* h_half = col < W4_BN ? h_first : h_second;
            const bf16* src = h_half + r_loc * W4_BN + col % W4_BN;
            my_row[stid * 4 + 0] = __bfloat162float(src[0]);
            my_row[stid * 4 + 1] = __bfloat162float(src[1]);
            my_row[stid * 4 + 2] = __bfloat162float(src[2]);
            my_row[stid * 4 + 3] = __bfloat162float(src[3]);
        }
        __syncthreads();
        if (gm < td.row_count) {
            int i0 = stid * 4;
            float a = my_row[i0], b = my_row[i0+1], c = my_row[i0+2], d = my_row[i0+3];
            h4_butterfly(a, b, c, d);
            my_row[i0] = a; my_row[i0+1] = b; my_row[i0+2] = c; my_row[i0+3] = d;
        }
        __syncthreads();
        if (gm < td.row_count) {
            int b1 = (stid >> 2) * 16 + (stid & 3);
            float a = my_row[b1], b = my_row[b1+4], c = my_row[b1+8], d = my_row[b1+12];
            h4_butterfly(a, b, c, d);
            my_row[b1] = a; my_row[b1+4] = b; my_row[b1+8] = c; my_row[b1+12] = d;
        }
        __syncthreads();
        if (gm < td.row_count) {
            int b2 = (stid >> 4) * 64 + (stid & 15);
            float a = my_row[b2], b = my_row[b2+16], c = my_row[b2+32], d = my_row[b2+48];
            h4_butterfly(a, b, c, d);
            my_row[b2] = a; my_row[b2+16] = b; my_row[b2+32] = c; my_row[b2+48] = d;
        }
        __syncthreads();
        if (gm < td.row_count) {
            int b3 = stid;
            float a = my_row[b3], b = my_row[b3+64], c = my_row[b3+128], d = my_row[b3+192];
            h4_butterfly(a, b, c, d);
            constexpr float inv16 = 0.0625f;
            bf16* dst = H_e + size_t(gm) * D + td.n_base;
            dst[b3]       = __float2bfloat16(a * inv16);
            dst[b3 + 64]  = __float2bfloat16(b * inv16);
            dst[b3 + 128] = __float2bfloat16(c * inv16);
            dst[b3 + 192] = __float2bfloat16(d * inv16);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4. Deterministic MoE Token Gather (before W_gate_up) & Weighted Reduce (after W_down)
//    Zero atomicAdd nondeterminism!
// ---------------------------------------------------------------------------
__global__ void moe_gather_tokens_kernel(
    const bf16* __restrict__ x_heads,  // [S, lH, D] (already ConvRot-256 rotated!)
    const int32_t* __restrict__ order, // [lH, S*8] -> flat index (tok * 8 + k)
    bf16* __restrict__ x_sorted,       // [lH * S * 8, D]
    int S, int lH, int D
) {
    int row = blockIdx.x; // 0 .. lH*S*8 - 1
    int total = lH * S * 8;
    if (row >= total) return;
    int h = row / (S * 8);
    int ord = order[row];
    int tok = ord >> 3; // / 8
    const bf16* src = x_heads + (size_t(tok) * lH + h) * D;
    bf16* dst = x_sorted + size_t(row) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = src[d];
    }
}

// Deterministic scatter-reduce using inverse permutation inv_order[h, tok*8 + k] -> sorted_row!
// 100% deterministic FP32 sum across the 8 experts for every (tok, h, d)!
__global__ void moe_weighted_reduce_kernel(
    const bf16* __restrict__ y_sorted,     // [lH * S * 8, D]
    const int32_t* __restrict__ inv_order, // [lH, S * 8] -> sorted row within head h
    const float* __restrict__ probs,       // [lH, S, 8]
    bf16* __restrict__ out,                // [S, lH, D]
    int S, int lH, int D
) {
    int tok = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // D == 512 -> 256 threads x 2 elems
    if (tok >= S || h >= lH) return;

    size_t head_base = size_t(h) * S * 8;
    const int32_t* inv = inv_order + head_base + size_t(tok) * 8;
    const float* pr = probs + head_base + size_t(tok) * 8;

    for (int c = d; c < D; c += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            size_t srow = head_base + size_t(inv[k]);
            acc = fmaf(__bfloat162float(y_sorted[srow * D + c]), pr[k], acc);
        }
        out[(size_t(tok) * lH + h) * D + c] = __float2bfloat16(acc);
    }
}

} // namespace magi2::snap1

extern "C" {

int magi2_snap1_convrot256_bf16(const void* src, void* dst, int rows, int cols, cudaStream_t stream) {
    if (cols % 256 != 0) return -1;
    int total_groups = rows * (cols / 256);
    if (total_groups == 0) return 0;
    magi2::snap1::convrot256_bf16_kernel<<<total_groups, 64, 0, stream>>>(
        static_cast<const magi2::bf16*>(src),
        static_cast<magi2::bf16*>(dst),
        total_groups
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_snap1_init_experts() {
    using namespace magi2::snap1;
    auto status = cudaFuncSetAttribute(
        moe_grouped_gate_up_swiglu_rot_w4a16_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, W4_SHARED_BYTES);
    if (status != cudaSuccess) return status;
    int active_blocks;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks, moe_grouped_gate_up_swiglu_rot_w4a16_kernel, W4_THREADS, W4_SHARED_BYTES);
    if (status != cudaSuccess) return status;
    return active_blocks >= W4_MIN_ACTIVE_BLOCKS ? cudaSuccess : cudaErrorLaunchOutOfResources;
}

int magi2_snap1_moe_grouped_gate_up_swiglu_rot_w4a16(
    const void* X_sorted, const void* W_bank, const float* Scales_bank, void* H_rot_sorted,
    const void* tiles, int num_tiles, int D, int K, cudaStream_t stream
) {
    if (num_tiles == 0) return 0;
    if ((D % 256) != 0 || (K % 64) != 0) return -1;
    magi2::snap1::moe_grouped_gate_up_swiglu_rot_w4a16_kernel<<<
        num_tiles, magi2::snap1::W4_THREADS, magi2::snap1::W4_SHARED_BYTES, stream
    >>>(
        static_cast<const magi2::bf16*>(X_sorted),
        static_cast<const int8_t*>(W_bank),
        Scales_bank,
        static_cast<magi2::bf16*>(H_rot_sorted),
        static_cast<const magi2::snap1::MoeTileDesc*>(tiles),
        num_tiles, D, K
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_snap1_moe_gather_tokens(
    const void* x_heads, const int32_t* order, void* x_sorted,
    int S, int lH, int D, cudaStream_t stream
) {
    int total = lH * S * 8;
    if (total == 0) return 0;
    magi2::snap1::moe_gather_tokens_kernel<<<total, 256, 0, stream>>>(
        static_cast<const magi2::bf16*>(x_heads), order, static_cast<magi2::bf16*>(x_sorted),
        S, lH, D
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_snap1_moe_weighted_reduce(
    const void* y_sorted, const int32_t* inv_order, const float* probs, void* out,
    int S, int lH, int D, cudaStream_t stream
) {
    if (S == 0 || lH == 0) return 0;
    dim3 grid(S, lH);
    magi2::snap1::moe_weighted_reduce_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const magi2::bf16*>(y_sorted), inv_order, probs, static_cast<magi2::bf16*>(out),
        S, lH, D
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

} // extern "C"
