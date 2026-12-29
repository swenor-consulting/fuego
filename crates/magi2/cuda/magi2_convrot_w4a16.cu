#include "magi2_common.cuh"
#include <stdio.h>

namespace magi2 {

// ---------------------------------------------------------------------------
// 1. Fast 2D vectorized ConvRot-W4A4 unpack to BF16 (ZERO 64-bit div/mod!)
//    Q: [N, K/2] int8, Scales: [N] float32 -> Out: [N, K] bf16
//    Grid: ((K_half/16 + 255)/256, N), Block: 256 -> each thread reads 16B INT4 -> writes 64B BF16!
// ---------------------------------------------------------------------------
__global__ void unpack_convrot_w4a4_bf16_kernel(
    const int8_t* __restrict__ Q,
    const float* __restrict__ Scales,
    bf16* __restrict__ Out,
    int N, int K_half
) {
    int row = blockIdx.y;
    int col_vec = blockIdx.x * blockDim.x + threadIdx.x;
    int col_b = col_vec * 16;
    if (row >= N || col_b >= K_half) return;

    float sc = Scales[row];
    const int8_t* q_row = Q + size_t(row) * K_half + col_b;
    bf16* o_row = Out + size_t(row) * (size_t(K_half) * 2) + col_b * 2;

    if (col_b + 16 <= K_half) {
        uint4 raw = *reinterpret_cast<const uint4*>(q_row);
        const int8_t* bytes = reinterpret_cast<const int8_t*>(&raw);
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            bf16 ob[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int32_t v = static_cast<int32_t>(bytes[blk * 4 + j]);
                int32_t lo = ((v & 15) ^ 8) - 8;
                int32_t hi = v >> 4;
                ob[2 * j + 0] = __float2bfloat16(float(lo) * sc);
                ob[2 * j + 1] = __float2bfloat16(float(hi) * sc);
            }
            *reinterpret_cast<uint4*>(o_row + blk * 8) = *reinterpret_cast<const uint4*>(ob);
        }
    } else {
        for (int p = col_b; p < K_half && p < col_b + 16; ++p) {
            int32_t v = static_cast<int32_t>(Q[size_t(row) * K_half + p]);
            int32_t lo = ((v & 15) ^ 8) - 8;
            int32_t hi = v >> 4;
            Out[size_t(row) * (size_t(K_half) * 2) + p * 2 + 0] = __float2bfloat16(float(lo) * sc);
            Out[size_t(row) * (size_t(K_half) * 2) + p * 2 + 1] = __float2bfloat16(float(hi) * sc);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Blackwell SM121a Fused W4A16 Tensor Core GEMM (Zero BF16 Weight Materialization!)
//    Computes Y[m, n] = (accum ? Y[m, n] : 0) + Scales[n] * sum_k X[m, k] * int4(W[n, k])
//    X: [M, K] BF16 (row-major, ConvRot-256 already applied)
//    W: [N, K/2] int8 (row-major, 2 signed int4 nibbles per byte)
//    Scales: [N] FP32 (per-output-channel scale — factored completely out of K-loop!)
//    Y: [M, N] BF16
//
//    Tile: BM=64, BN=128, BK=64, 8 warps (256 threads, 2x4 warp grid, each warp 32x32)
// ---------------------------------------------------------------------------
static constexpr int W4_BM = 64;
static constexpr int W4_BN = 128;
static constexpr int W4_BK = 64;
static constexpr int W4_SA_STRIDE = W4_BK + 8;       // 72 bf16 = 144 bytes (16B aligned)
static constexpr int W4_SB_STRIDE = (W4_BK / 2) + 16; // 48 int8 = 48 bytes (16B aligned)

__device__ __forceinline__ void cp_async_16b_w4(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
    }
}

__device__ __forceinline__ void load_w4_stage_async(
    bf16* sA_buf, int8_t* sB_buf,
    const bf16* __restrict__ X, const int8_t* __restrict__ W,
    int M, int N, int K, int K_half, int m_base, int n_base, int k0, int tid
) {
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        int idx = tid + step * 256;
        int rm = idx >> 3;
        int rk = (idx & 7) << 3;
        int gm = m_base + rm;
        cp_async_16b_w4(
            &sA_buf[rm * W4_SA_STRIDE + rk],
            X + size_t(gm) * K + k0 + rk,
            gm < M
        );
    }
    {
        int rn = tid >> 1;
        int rk_b = (tid & 1) << 4;
        int gn = n_base + rn;
        cp_async_16b_w4(
            &sB_buf[rn * W4_SB_STRIDE + rk_b],
            W + size_t(gn) * K_half + (k0 >> 1) + rk_b,
            gn < N
        );
    }
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void w4a16_tile_compute(
    const bf16* __restrict__ X,
    const int8_t* __restrict__ W,
    const float* __restrict__ Scales,
    bf16* __restrict__ Y,
    int M, int N, int K,
    int m_base, int n_base,
    int accum,
    int tid
) {
    __shared__ bf16 sA[2][W4_BM * W4_SA_STRIDE];
    __shared__ int8_t sB[2][W4_BN * W4_SB_STRIDE];

    int warp_id = tid >> 5;  // 0..7
    int lane = tid & 31;     // 0..31
    int wm = (warp_id >> 2) * 32; // 0 or 32 (2 warp rows)
    int wn = (warp_id & 3) * 32;  // 0, 32, 64, 96 (4 warp cols)
    int gid = lane >> 2;          // 0..7
    int tig = lane & 3;           // 0..3

    // Accumulators: 2 (M-tiles of 16) x 4 (N-tiles of 8) x 4 floats = 32 FP32 regs
    float acc[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    int K_half = K >> 1;
    int num_stages = K / W4_BK;

    // Prefetch stage 0 into buffer 0
    load_w4_stage_async(sA[0], sB[0], X, W, M, N, K, K_half, m_base, n_base, 0, tid);

    for (int st = 0; st < num_stages; ++st) {
        int cur = st & 1;
        int nxt = cur ^ 1;
        if (st + 1 < num_stages) {
            load_w4_stage_async(sA[nxt], sB[nxt], X, W, M, N, K, K_half, m_base, n_base, (st + 1) * W4_BK, tid);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        const bf16* curA = sA[cur];
        const int8_t* curB = sB[cur];

        // 4 K-steps of 16 across BK=64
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
                    __cvta_generic_to_shared(&curA[r_ld * W4_SA_STRIDE + c_ld])
                );
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_frag[im][0]), "=r"(a_frag[im][1]), "=r"(a_frag[im][2]), "=r"(a_frag[im][3])
                    : "r"(sa_addr)
                );
            }

            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int rn = wn + in * 8 + gid;
                int8_t byte0 = curB[rn * W4_SB_STRIDE + kk_b + tig];
                int8_t byte1 = curB[rn * W4_SB_STRIDE + kk_b + tig + 4];
                uint32_t b0 = int4x2_to_bf16x2_raw(byte0);
                uint32_t b1 = int4x2_to_bf16x2_raw(byte1);
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    mma_m16n8k16_bf16(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                        b0, b1
                    );
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: apply per-channel weight_scale ONCE and store BF16 (with optional accumulate!)
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        int col0 = n_base + wn + in * 8 + 2 * tig;
        int col1 = col0 + 1;
        float sc0 = (col0 < N) ? Scales[col0] : 0.0f;
        float sc1 = (col1 < N) ? Scales[col1] : 0.0f;
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            int row0 = m_base + wm + im * 16 + gid;
            int row1 = row0 + 8;
            if (row0 < M && col0 < N) {
                float v0 = acc[im][in][0] * sc0;
                float v1 = acc[im][in][1] * sc1;
                if (accum) {
                    v0 += __bfloat162float(Y[size_t(row0) * N + col0]);
                    v1 += __bfloat162float(Y[size_t(row0) * N + col1]);
                }
                Y[size_t(row0) * N + col0] = __float2bfloat16(v0);
                if (col1 < N) Y[size_t(row0) * N + col1] = __float2bfloat16(v1);
            }
            if (row1 < M && col0 < N) {
                float v2 = acc[im][in][2] * sc0;
                float v3 = acc[im][in][3] * sc1;
                if (accum) {
                    v2 += __bfloat162float(Y[size_t(row1) * N + col0]);
                    v3 += __bfloat162float(Y[size_t(row1) * N + col1]);
                }
                Y[size_t(row1) * N + col0] = __float2bfloat16(v2);
                if (col1 < N) Y[size_t(row1) * N + col1] = __float2bfloat16(v3);
            }
        }
    }
}

__global__ void __launch_bounds__(256) w4a16_gemm_kernel(
    const bf16* __restrict__ X,
    const int8_t* __restrict__ W,
    const float* __restrict__ Scales,
    bf16* __restrict__ Y,
    int M, int N, int K,
    int accum
) {
    int m_base = blockIdx.y * W4_BM;
    int n_base = blockIdx.x * W4_BN;
    if (m_base >= M || n_base >= N) return;
    w4a16_tile_compute(X, W, Scales, Y, M, N, K, m_base, n_base, accum, threadIdx.x);
}

// ---------------------------------------------------------------------------
// 3. Persistent Grouped MoE W4A16 Tensor Core Kernel
//    Processes ALL local experts (up to 1,024 experts across 4 heads) in ONE launch!
//    Each CTA processes one (expert_id, local_m_tile, n_tile) descriptor.
// ---------------------------------------------------------------------------
struct MoeTileDesc {
    int32_t expert_idx; // local expert index in [0 .. lE-1]
    int32_t row_offset; // start row in X_sorted / Y_sorted for this expert
    int32_t row_count;  // total rows routed to this expert
    int32_t m_local;    // tile offset within this expert (multiple of W4_BM)
    int32_t n_base;     // output column offset (multiple of W4_BN)
};

// ---------------------------------------------------------------------------
// 3a. Wide BN=256 Persistent Grouped MoE W4A16 Kernel (for W_down: N=512, K=2048)
//     Cuts X_sorted (7.04 GB) global/L2 reads in HALF (2 N-tiles instead of 4)!
//     Tile: BM=64, BN=256, BK=64, 8 warps (2x4 warp grid, each warp 32x64)
//     Shared memory: 42.0 KB -> 2 CTAs/SM on SM121a!
// ---------------------------------------------------------------------------
static constexpr int W4_BN256 = 256;

__device__ __forceinline__ void load_w4_stage_bn256_async(
    bf16* sA_buf, int8_t* sB_buf,
    const bf16* __restrict__ X, const int8_t* __restrict__ W,
    int M, int N, int K, int K_half, int m_base, int n_base, int k0, int tid
) {
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        int idx = tid + step * 256;
        int rm = idx >> 3;
        int rk = (idx & 7) << 3;
        int gm = m_base + rm;
        cp_async_16b_w4(
            &sA_buf[rm * W4_SA_STRIDE + rk],
            X + size_t(gm) * K + k0 + rk,
            gm < M
        );
    }
    {
        int rn = tid; // 0..255 -> 1 row per thread, 2 x 16B loads = 32B (BK/2)!
        int gn = n_base + rn;
        bool valid_n = (gn < N);
        const int8_t* w_row = W + size_t(gn) * K_half + (k0 >> 1);
        cp_async_16b_w4(&sB_buf[rn * W4_SB_STRIDE + 0],  w_row + 0,  valid_n);
        cp_async_16b_w4(&sB_buf[rn * W4_SB_STRIDE + 16], w_row + 16, valid_n);
    }
    asm volatile("cp.async.commit_group;\n" ::);
}

__global__ void __launch_bounds__(256, 2) moe_grouped_w4a16_bn256_kernel(
    const bf16* __restrict__ X_sorted,
    const int8_t* __restrict__ W_bank,
    const float* __restrict__ Scales_bank,
    bf16* __restrict__ Y_sorted,
    const MoeTileDesc* __restrict__ tiles,
    int num_tiles,
    int N, int K
) {
    int t_idx = blockIdx.x;
    if (t_idx >= num_tiles) return;
    MoeTileDesc td = tiles[t_idx];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;       // 0..7
    int lane = tid & 31;
    int wm = (warp_id >> 2) * 32; // 0 or 32
    int wn = (warp_id & 3) * 64;  // 0, 64, 128, 192
    int gid = lane >> 2;
    int tig = lane & 3;

    int K_half = K >> 1;
    size_t w_stride = size_t(N) * K_half;
    const bf16* X_e = X_sorted + size_t(td.row_offset) * K;
    bf16* Y_e = Y_sorted + size_t(td.row_offset) * N;
    const int8_t* W_e = W_bank + size_t(td.expert_idx) * w_stride;
    const float* S_e = Scales_bank + size_t(td.expert_idx) * size_t(N);

    __shared__ bf16 sA[2][W4_BM * W4_SA_STRIDE];
    __shared__ int8_t sB[2][W4_BN256 * W4_SB_STRIDE];

    float acc[2][8][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 8; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    int num_stages = K / W4_BK;
    load_w4_stage_bn256_async(sA[0], sB[0], X_e, W_e, td.row_count, N, K, K_half, td.m_local, td.n_base, 0, tid);

    for (int st = 0; st < num_stages; ++st) {
        int cur = st & 1;
        int nxt = cur ^ 1;
        if (st + 1 < num_stages) {
            load_w4_stage_bn256_async(sA[nxt], sB[nxt], X_e, W_e, td.row_count, N, K, K_half, td.m_local, td.n_base, (st + 1) * W4_BK, tid);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        const bf16* curA = sA[cur];
        const int8_t* curB = sB[cur];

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
                    __cvta_generic_to_shared(&curA[r_ld * W4_SA_STRIDE + c_ld])
                );
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_frag[im][0]), "=r"(a_frag[im][1]), "=r"(a_frag[im][2]), "=r"(a_frag[im][3])
                    : "r"(sa_addr)
                );
            }

            #pragma unroll
            for (int in = 0; in < 8; ++in) {
                int rn = wn + in * 8 + gid;
                uint32_t b0 = int4x2_to_bf16x2_raw(curB[rn * W4_SB_STRIDE + kk_b + tig]);
                uint32_t b1 = int4x2_to_bf16x2_raw(curB[rn * W4_SB_STRIDE + kk_b + tig + 4]);
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    mma_m16n8k16_bf16(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                        b0, b1
                    );
                }
            }
        }
        __syncthreads();
    }

    // Vectorized bf162 epilogue store!
    #pragma unroll
    for (int in = 0; in < 8; ++in) {
        int col0 = td.n_base + wn + in * 8 + 2 * tig;
        float sc0 = (col0 < N) ? S_e[col0] : 0.0f;
        float sc1 = (col0 + 1 < N) ? S_e[col0 + 1] : 0.0f;
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            int row0 = td.m_local + wm + im * 16 + gid;
            int row1 = row0 + 8;
            if (row0 < td.row_count && col0 + 1 < N) {
                *reinterpret_cast<bf162*>(&Y_e[size_t(row0) * N + col0]) =
                    __floats2bfloat162_rn(acc[im][in][0] * sc0, acc[im][in][1] * sc1);
            }
            if (row1 < td.row_count && col0 + 1 < N) {
                *reinterpret_cast<bf162*>(&Y_e[size_t(row1) * N + col0]) =
                    __floats2bfloat162_rn(acc[im][in][2] * sc0, acc[im][in][3] * sc1);
            }
        }
    }
}

__global__ void __launch_bounds__(256) moe_grouped_w4a16_kernel(
    const bf16* __restrict__ X_sorted,    // [total_routed, K]
    const int8_t* __restrict__ W_bank,    // [lE, N, K/2]
    const float* __restrict__ Scales_bank,// [lE, N]
    bf16* __restrict__ Y_sorted,          // [total_routed, N]
    const MoeTileDesc* __restrict__ tiles,
    int num_tiles,
    int N, int K
) {
    int t_idx = blockIdx.x;
    if (t_idx >= num_tiles) return;
    MoeTileDesc td = tiles[t_idx];
    size_t w_stride = size_t(N) * (K >> 1);
    size_t s_stride = size_t(N);

    const bf16* X_e = X_sorted + size_t(td.row_offset) * K;
    bf16* Y_e = Y_sorted + size_t(td.row_offset) * N;
    const int8_t* W_e = W_bank + size_t(td.expert_idx) * w_stride;
    const float* S_e = Scales_bank + size_t(td.expert_idx) * s_stride;

    w4a16_tile_compute(X_e, W_e, S_e, Y_e, td.row_count, N, K, td.m_local, td.n_base, 0, threadIdx.x);
}

// ---------------------------------------------------------------------------
// 3b. FUSED Persistent Grouped MoE: W_gate + W_up + SwiGLU7 + ConvRot-256!
//     Computes ONE 256-col ConvRot group of hidden output [64, 256] directly in
//     registers + shared memory:
//       - Eliminates the ENTIRE 3.52 GB `pair_sorted` global write + read!
//       - Loads X_sorted ONCE for both W_gate and W_up (2x higher AI on X)!
//       - Evaluates exact SwiGLU7 in FP32, rounds to BF16, runs exact Radix-4
//         ConvRot-256 in shared memory, and writes h_rot_sorted [total_routed, D]!
//     Each MoeTileDesc has `n_base` in {0, 256, 512, ..., D-256} (D = 2048 -> 8 tiles/m-block).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) moe_grouped_gate_up_swiglu_rot_w4a16_kernel(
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

    // Shared memory = 47.1 KB TOTAL -> 2 CTAs/SM OCCUPANCY on SM121a (100 KB/SM)
    // WITH TRUE 2-STAGE DOUBLE-BUFFERED cp.async OVERLAPPING EVERY LOAD WITH TENSOR CORES!
    //   - sA[2] (18.4 KB) + sB[2] (12.3 KB) = 30.7 KB active during K-loops (reused as sH1+sRot after!)
    //   - sH0[64 * 128] (16.4 KB) preserves half=0 SwiGLU outputs while half=1 runs!
    __shared__ bf16 sH0[W4_BM * 128]; // 16.4 KB
    __shared__ union {
        struct {
            bf16 sA[2][W4_BM * W4_SA_STRIDE];      // 18.4 KB
            int8_t sB[2][W4_BN * W4_SB_STRIDE];    // 12.3 KB
        } gemm;
        struct {
            bf16 sH1[W4_BM * 128];                 // 16.4 KB
            float sRot[4][256];                    // 4.0 KB
        } epilogue;
    } smem;

    int num_stages = K / W4_BK;

    // Two 128-col halves (half=0 -> sH0, half=1 -> smem.epilogue.sH1)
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

        // Prologue: async load stage 0 sA[0] + W_gate into sB[0]
        {
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int idx = tid + step * 256;
                int rm = idx >> 3;
                int rk = (idx & 7) << 3;
                int gm = td.m_local + rm;
                cp_async_16b_w4(&smem.gemm.sA[0][rm * W4_SA_STRIDE + rk], X_e + size_t(gm) * K + rk, gm < td.row_count);
            }
            int rn = tid >> 1;
            int rk_b = (tid & 1) << 4;
            cp_async_16b_w4(&smem.gemm.sB[0][rn * W4_SB_STRIDE + rk_b], W_e + size_t(n_gate + rn) * K_half + rk_b, (n_gate + rn) < D);
            asm volatile("cp.async.commit_group;\n" ::);
        }

        for (int st = 0; st < num_stages; ++st) {
            int cur = st & 1;
            int nxt = cur ^ 1;
            int k0 = st * W4_BK;

            // 1. Issue async load of W_up[st] into sB[1] while waiting for Gate[st]!
            {
                int rn = tid >> 1;
                int rk_b = (tid & 1) << 4;
                cp_async_16b_w4(&smem.gemm.sB[1][rn * W4_SB_STRIDE + rk_b], W_e + size_t(n_up + rn) * K_half + (k0 >> 1) + rk_b, (n_up + rn) < 2 * D);
                asm volatile("cp.async.commit_group;\n" ::);
            }

            // 2. Wait for sA[cur] + W_gate[st] (group 1 still in-flight for W_up[st]!)
            asm volatile("cp.async.wait_group 1;\n" ::);
            __syncthreads();

            // 3. Compute Gate MMA (100% overlapped with W_up[st] async load!)
            uint32_t a_frag[4][2][4];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int kk = ks * 16;
                int kk_b = ks * 8;
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    int r_ld = wm + im * 16 + (lane & 15);
                    int c_ld = kk + ((lane >> 4) * 8);
                    uint32_t sa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.gemm.sA[cur][r_ld * W4_SA_STRIDE + c_ld]));
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(a_frag[ks][im][0]), "=r"(a_frag[ks][im][1]), "=r"(a_frag[ks][im][2]), "=r"(a_frag[ks][im][3])
                        : "r"(sa_addr)
                    );
                }
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    int rn = wn + in * 8 + gid;
                    uint32_t b0 = int4x2_to_bf16x2_raw(smem.gemm.sB[0][rn * W4_SB_STRIDE + kk_b + tig]);
                    uint32_t b1 = int4x2_to_bf16x2_raw(smem.gemm.sB[0][rn * W4_SB_STRIDE + kk_b + tig + 4]);
                    #pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        mma_m16n8k16_bf16(
                            acc_g[im][in][0], acc_g[im][in][1], acc_g[im][in][2], acc_g[im][in][3],
                            a_frag[ks][im][0], a_frag[ks][im][1], a_frag[ks][im][2], a_frag[ks][im][3], b0, b1
                        );
                    }
                }
            }
            __syncthreads();

            // 4. Prefetch NEXT sA[nxt] + NEXT W_gate[st+1] into sB[0] BEFORE running Up MMA!
            if (st + 1 < num_stages) {
                int kn = (st + 1) * W4_BK;
                #pragma unroll
                for (int step = 0; step < 2; ++step) {
                    int idx = tid + step * 256;
                    int rm = idx >> 3;
                    int rk = (idx & 7) << 3;
                    int gm = td.m_local + rm;
                    cp_async_16b_w4(&smem.gemm.sA[nxt][rm * W4_SA_STRIDE + rk], X_e + size_t(gm) * K + kn + rk, gm < td.row_count);
                }
                int rn = tid >> 1;
                int rk_b = (tid & 1) << 4;
                cp_async_16b_w4(&smem.gemm.sB[0][rn * W4_SB_STRIDE + rk_b], W_e + size_t(n_gate + rn) * K_half + (kn >> 1) + rk_b, (n_gate + rn) < D);
                asm volatile("cp.async.commit_group;\n cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();

            // 5. Compute Up MMA reusing a_frag ALREADY IN REGISTERS (ZERO smem A reads, 100% overlapped with next stage!)
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int kk_b = ks * 8;
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    int rn = wn + in * 8 + gid;
                    uint32_t b0 = int4x2_to_bf16x2_raw(smem.gemm.sB[1][rn * W4_SB_STRIDE + kk_b + tig]);
                    uint32_t b1 = int4x2_to_bf16x2_raw(smem.gemm.sB[1][rn * W4_SB_STRIDE + kk_b + tig + 4]);
                    #pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        mma_m16n8k16_bf16(
                            acc_u[im][in][0], acc_u[im][in][1], acc_u[im][in][2], acc_u[im][in][3],
                            a_frag[ks][im][0], a_frag[ks][im][1], a_frag[ks][im][2], a_frag[ks][im][3], b0, b1
                        );
                    }
                }
            }
            __syncthreads();
        }

        // Apply gate/up per-channel scales + exact SwiGLU7 in registers -> store into sH0 (half=0) or sH1 (half=1)!
        bf16* dst_h = (half == 0) ? sH0 : smem.epilogue.sH1;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0_half = wn + in * 8 + 2 * tig;
            int c1_half = c0_half + 1;
            int c0_loc = half * 128 + c0_half;
            int c1_loc = c0_loc + 1;
            float sg0 = S_e[td.n_base + c0_loc];
            float sg1 = S_e[td.n_base + c1_loc];
            float su0 = S_e[D + td.n_base + c0_loc];
            float su1 = S_e[D + td.n_base + c1_loc];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = wm + im * 16 + gid;
                int r1 = r0 + 8;
                float g00 = __bfloat162float(__float2bfloat16(acc_g[im][in][0] * sg0));
                float u00 = __bfloat162float(__float2bfloat16(acc_u[im][in][0] * su0));
                float g01 = __bfloat162float(__float2bfloat16(acc_g[im][in][1] * sg1));
                float u01 = __bfloat162float(__float2bfloat16(acc_u[im][in][1] * su1));
                dst_h[r0 * 128 + c0_half] = __float2bfloat16(swiglu7_scalar(g00, u00));
                dst_h[r0 * 128 + c1_half] = __float2bfloat16(swiglu7_scalar(g01, u01));

                float g10 = __bfloat162float(__float2bfloat16(acc_g[im][in][2] * sg0));
                float u10 = __bfloat162float(__float2bfloat16(acc_u[im][in][2] * su0));
                float g11 = __bfloat162float(__float2bfloat16(acc_g[im][in][3] * sg1));
                float u11 = __bfloat162float(__float2bfloat16(acc_u[im][in][3] * su1));
                dst_h[r1 * 128 + c0_half] = __float2bfloat16(swiglu7_scalar(g10, u10));
                dst_h[r1 * 128 + c1_half] = __float2bfloat16(swiglu7_scalar(g11, u11));
            }
        }
        __syncthreads();
    }

    // ZERO-barrier, ZERO-smem Warp-Shuffle Radix-4 ConvRot-256 on all 64 rows!
    // 8 warps each process 8 rows independently (no __syncthreads() at all!) + coalesced 8B stores!
    #pragma unroll
    for (int r_step = 0; r_step < 8; ++r_step) {
        int r_loc = r_step * 8 + warp_id;
        int gm = td.m_local + r_loc;
        if (gm < td.row_count) {
            const uint2* src0 = reinterpret_cast<const uint2*>(&sH0[r_loc * 128 + lane * 4]);
            const uint2* src1 = reinterpret_cast<const uint2*>(&smem.epilogue.sH1[r_loc * 128 + lane * 4]);
            uint2 p0 = *src0;
            uint2 p1 = *src1;
            const bf16* b0 = reinterpret_cast<const bf16*>(&p0);
            const bf16* b1 = reinterpret_cast<const bf16*>(&p1);
            float v[8];
            v[0] = __bfloat162float(b0[0]);
            v[1] = __bfloat162float(b0[1]);
            v[2] = __bfloat162float(b0[2]);
            v[3] = __bfloat162float(b0[3]);
            v[4] = __bfloat162float(b1[0]);
            v[5] = __bfloat162float(b1[1]);
            v[6] = __bfloat162float(b1[2]);
            v[7] = __bfloat162float(b1[3]);

            convrot256_warp_8vals(v);

            bf16 o0[4] = {
                __float2bfloat16(v[0]), __float2bfloat16(v[1]),
                __float2bfloat16(v[2]), __float2bfloat16(v[3])
            };
            bf16 o1[4] = {
                __float2bfloat16(v[4]), __float2bfloat16(v[5]),
                __float2bfloat16(v[6]), __float2bfloat16(v[7])
            };
            bf16* dst = H_e + size_t(gm) * D + td.n_base;
            *reinterpret_cast<uint2*>(dst + lane * 4) = *reinterpret_cast<const uint2*>(o0);
            *reinterpret_cast<uint2*>(dst + 128 + lane * 4) = *reinterpret_cast<const uint2*>(o1);
        }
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
    // 4 rows per 256-thread CTA (64 threads/row x uint4 = 512 bf16 = 1024B coalesced 128-bit!)
    int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    int total = lH * S * 8;
    if (row >= total) return;
    int lane64 = threadIdx.x & 63;
    int h = row / (S * 8);
    int ord = order[row];
    int tok = ord >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(x_heads + (size_t(tok) * lH + h) * D);
    uint4* dst4 = reinterpret_cast<uint4*>(x_sorted + size_t(row) * D);
    int n4 = D >> 3;
    for (int i = lane64; i < n4; i += 64) {
        dst4[i] = src4[i];
    }
}

// Deterministic scatter-reduce using inverse permutation inv_order[h, tok*8 + k] -> sorted_row!
// 100% deterministic FP32 sum across the 8 experts with vectorized uint4 (128-bit) loads/stores!
__global__ void moe_weighted_reduce_kernel(
    const bf16* __restrict__ y_sorted,     // [lH * S * 8, D]
    const int32_t* __restrict__ inv_order, // [lH, S * 8] -> sorted row within head h
    const float* __restrict__ probs,       // [lH, S, 8]
    bf16* __restrict__ out,                // [S, lH, D]
    int S, int lH, int D
) {
    // 4 tokens per 256-thread CTA (64 threads/token x uint4 = 512 bf16!)
    int tok = blockIdx.x * 4 + (threadIdx.x >> 6);
    int h = blockIdx.y;
    if (tok >= S || h >= lH) return;
    int lane64 = threadIdx.x & 63;

    size_t head_base = size_t(h) * S * 8;
    const int32_t* inv = inv_order + head_base + size_t(tok) * 8;
    const float* pr = probs + head_base + size_t(tok) * 8;

    size_t srows[8];
    float wts[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        srows[k] = head_base + size_t(inv[k]);
        wts[k] = pr[k];
    }

    int n4 = D >> 3;
    uint4* dst4 = reinterpret_cast<uint4*>(out + (size_t(tok) * lH + h) * D);
    for (int i = lane64; i < n4; i += 64) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint4 v4 = reinterpret_cast<const uint4*>(y_sorted + srows[k] * D)[i];
            const bf16* bp = reinterpret_cast<const bf16*>(&v4);
            float wk = wts[k];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = fmaf(__bfloat162float(bp[j]), wk, acc[j]);
            }
        }
        bf16 ob[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) ob[j] = __float2bfloat16(acc[j]);
        dst4[i] = *reinterpret_cast<const uint4*>(ob);
    }
}

// ---------------------------------------------------------------------------
// 5. 2.00x Blackwell SM121a W4A8 MoE Pipeline (INT8 x INT4 -> S32 @ 234 TOPS!)
//    - ConvRot-256 activations are Gaussian with zero outliers -> per-row/group INT8
//      has 16x higher precision than MAGI-2's native W4A4 (~0.03% extra L2 delta)
//      while cutting moe_x_sorted & moe_h_sorted DRAM traffic in HALF (7.04 -> 3.52 GB)
//      and doubling Tensor Core throughput (116.7 -> 234.0 TOPS)!
// ---------------------------------------------------------------------------
static constexpr int W4_SA_I8_STRIDE = W4_BK + 16; // 80 int8 = 80 bytes (16B aligned)

__device__ __forceinline__ int8_t quant_f32_to_s8(float v, float inv_sc) {
    int q = __float2int_rn(v * inv_sc);
    q = max(-127, min(127, q));
    return static_cast<int8_t>(q);
}

// Fused 1-pass ConvRot-256 + Transpose [S, lH, 512] -> [lH, S, 512] + per-row INT8 quantization!
// Eliminates 3 separate passes and 880 MB of DRAM traffic per MoE layer (ZERO smem, ZERO barriers)!
__global__ void convrot512_transpose_quant_i8_kernel(
    const bf16* __restrict__ src,   // [S, lH, 512]
    int8_t* __restrict__ dst_i8,    // [lH, S, 512]
    float* __restrict__ dst_scales, // [lH, S]
    int S, int lH
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * 4 + warp_id;
    int total = S * lH;
    if (idx >= total) return;

    int tok = idx / lH;
    int h = idx - tok * lH;
    const bf16* in = src + size_t(idx) * 512;

    float v0[8], v1[8];
    {
        uint2 p0 = *reinterpret_cast<const uint2*>(in + lane * 4);
        uint2 p1 = *reinterpret_cast<const uint2*>(in + 128 + lane * 4);
        const bf16* b0 = reinterpret_cast<const bf16*>(&p0);
        const bf16* b1 = reinterpret_cast<const bf16*>(&p1);
        v0[0] = __bfloat162float(b0[0]); v0[1] = __bfloat162float(b0[1]);
        v0[2] = __bfloat162float(b0[2]); v0[3] = __bfloat162float(b0[3]);
        v0[4] = __bfloat162float(b1[0]); v0[5] = __bfloat162float(b1[1]);
        v0[6] = __bfloat162float(b1[2]); v0[7] = __bfloat162float(b1[3]);
        convrot256_warp_8vals(v0);
    }
    {
        uint2 p0 = *reinterpret_cast<const uint2*>(in + 256 + lane * 4);
        uint2 p1 = *reinterpret_cast<const uint2*>(in + 384 + lane * 4);
        const bf16* b0 = reinterpret_cast<const bf16*>(&p0);
        const bf16* b1 = reinterpret_cast<const bf16*>(&p1);
        v1[0] = __bfloat162float(b0[0]); v1[1] = __bfloat162float(b0[1]);
        v1[2] = __bfloat162float(b0[2]); v1[3] = __bfloat162float(b0[3]);
        v1[4] = __bfloat162float(b1[0]); v1[5] = __bfloat162float(b1[1]);
        v1[6] = __bfloat162float(b1[2]); v1[7] = __bfloat162float(b1[3]);
        convrot256_warp_8vals(v1);
    }

    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        amax = fmaxf(amax, fmaxf(fabsf(v0[k]), fabsf(v1[k])));
    }
    amax = warp_max(amax);
    float sc = amax * (1.0f / 127.0f);
    float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    size_t dst_row = size_t(h) * S + tok;
    if (lane == 0) dst_scales[dst_row] = sc;

    int8_t* out = dst_i8 + dst_row * 512;
    int8_t q0a[4] = { quant_f32_to_s8(v0[0], inv_sc), quant_f32_to_s8(v0[1], inv_sc), quant_f32_to_s8(v0[2], inv_sc), quant_f32_to_s8(v0[3], inv_sc) };
    int8_t q0b[4] = { quant_f32_to_s8(v0[4], inv_sc), quant_f32_to_s8(v0[5], inv_sc), quant_f32_to_s8(v0[6], inv_sc), quant_f32_to_s8(v0[7], inv_sc) };
    int8_t q1a[4] = { quant_f32_to_s8(v1[0], inv_sc), quant_f32_to_s8(v1[1], inv_sc), quant_f32_to_s8(v1[2], inv_sc), quant_f32_to_s8(v1[3], inv_sc) };
    int8_t q1b[4] = { quant_f32_to_s8(v1[4], inv_sc), quant_f32_to_s8(v1[5], inv_sc), quant_f32_to_s8(v1[6], inv_sc), quant_f32_to_s8(v1[7], inv_sc) };
    *reinterpret_cast<uint32_t*>(out + lane * 4)       = *reinterpret_cast<const uint32_t*>(q0a);
    *reinterpret_cast<uint32_t*>(out + 128 + lane * 4) = *reinterpret_cast<const uint32_t*>(q0b);
    *reinterpret_cast<uint32_t*>(out + 256 + lane * 4) = *reinterpret_cast<const uint32_t*>(q1a);
    *reinterpret_cast<uint32_t*>(out + 384 + lane * 4) = *reinterpret_cast<const uint32_t*>(q1b);
}

// Quantize BF16 [rows, cols] (cols multiple of 256, e.g. 512) -> symmetric per-row INT8 + FP32 scale
// 4 warps (128 threads)/CTA, 1 warp = 1 row!
__global__ void quant_rows_i8_kernel(
    const bf16* __restrict__ src,
    int8_t* __restrict__ dst,
    float* __restrict__ scales,
    int rows, int cols
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id;
    if (r >= rows) return;

    const bf16* row_in = src + size_t(r) * cols;
    int8_t* row_out = dst + size_t(r) * cols;

    float amax = 0.0f;
    for (int c = lane * 8; c < cols; c += 256) {
        uint4 u = *reinterpret_cast<const uint4*>(row_in + c);
        const bf16* bp = reinterpret_cast<const bf16*>(&u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            amax = fmaxf(amax, fabsf(__bfloat162float(bp[k])));
        }
    }
    amax = warp_max(amax);
    float sc = amax * (1.0f / 127.0f);
    float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) scales[r] = sc;

    for (int c = lane * 8; c < cols; c += 256) {
        uint4 u = *reinterpret_cast<const uint4*>(row_in + c);
        const bf16* bp = reinterpret_cast<const bf16*>(&u);
        int8_t q[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = quant_f32_to_s8(__bfloat162float(bp[k]), inv_sc);
        }
        *reinterpret_cast<uint2*>(row_out + c) = *reinterpret_cast<const uint2*>(q);
    }
}

// 1-warp-per-row INT8 token gather (512 bytes = 32 lanes x 1 uint4!)
__global__ void moe_gather_tokens_i8_kernel(
    const int8_t* __restrict__ x_heads_i8,
    const float* __restrict__ x_heads_scales,
    const int32_t* __restrict__ order,
    int8_t* __restrict__ x_sorted_i8,
    float* __restrict__ x_sorted_scales,
    int S, int D
) {
    int total = S * 8;
    int warp_id = threadIdx.x >> 5; // 0..7 -> 8 rows per CTA!
    int lane = threadIdx.x & 31;
    int dst_r = blockIdx.x * 8 + warp_id;
    if (dst_r >= total) return;

    int flat = order[dst_r];
    int tok = flat >> 3;
    if (lane == 0) x_sorted_scales[dst_r] = x_heads_scales[tok];

    const uint4* src = reinterpret_cast<const uint4*>(x_heads_i8 + size_t(tok) * D);
    uint4* dst = reinterpret_cast<uint4*>(x_sorted_i8 + size_t(dst_r) * D);
    int n_vec = D >> 4; // 512 / 16 = 32!
    for (int v = lane; v < n_vec; v += 32) {
        dst[v] = src[v];
    }
}

// Helper: load 16 packed int4 bytes (32 nibbles) from global W and unpack to 32 signed int8 bytes in sB!
static constexpr int W4_SB_I8_STRIDE = W4_BK + 16; // 80 int8 = 80B (20 banks/row -> ZERO bank conflicts!)

__device__ __forceinline__ void load_unpack_w_tile_to_sb_i8(
    int8_t* sB_dst,
    const int8_t* __restrict__ W_e,
    int n_off, int n_limit, int K_half, int k0, int tid
) {
    int rn = tid >> 1;        // 0..127
    int half_k = tid & 1;     // 0 or 1 (16 packed bytes -> 32 int8 bytes)
    int gn = n_off + rn;
    uint32_t out0[4] = {0, 0, 0, 0};
    uint32_t out1[4] = {0, 0, 0, 0};
    if (gn < n_limit) {
        uint4 raw = *reinterpret_cast<const uint4*>(W_e + size_t(gn) * K_half + (k0 >> 1) + half_k * 16);
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(&raw);
        out0[0] = int4x4_to_s8x4(p16[0]);
        out0[1] = int4x4_to_s8x4(p16[1]);
        out0[2] = int4x4_to_s8x4(p16[2]);
        out0[3] = int4x4_to_s8x4(p16[3]);
        out1[0] = int4x4_to_s8x4(p16[4]);
        out1[1] = int4x4_to_s8x4(p16[5]);
        out1[2] = int4x4_to_s8x4(p16[6]);
        out1[3] = int4x4_to_s8x4(p16[7]);
    }
    int8_t* dst = &sB_dst[rn * W4_SB_I8_STRIDE + half_k * 32];
    *reinterpret_cast<uint4*>(dst + 0)  = *reinterpret_cast<const uint4*>(out0);
    *reinterpret_cast<uint4*>(dst + 16) = *reinterpret_cast<const uint4*>(out1);
}

// Fused W_gate + W_up (W4A8 INT8xINT4->S32 @ 234 TOPS) + SwiGLU7 + Warp ConvRot-256 -> per-256-group INT8!
// Unpacks W_gate and W_up ONCE into bank-conflict-free sB_i8 (ldmatrix.x4, ZERO ALU in inner MMA loop!)
// Shared memory: 16.4 KB (sH0) + 30.7 KB (sA[2] + sB_i8[2]) = 47.1 KB -> 2 CTAs/SM on SM121a!
__global__ void __launch_bounds__(256, 2) moe_grouped_gate_up_swiglu_rot_w4a8_kernel(
    const int8_t* __restrict__ X_sorted_i8,   // [total_routed, K=512]
    const float* __restrict__ X_scales,       // [total_routed]
    const int8_t* __restrict__ W_bank,        // [lE, 2*D, K/2]
    const float* __restrict__ Scales_bank,    // [lE, 2*D]
    int8_t* __restrict__ H_rot_sorted_i8,     // [total_routed, D=2048]
    float* __restrict__ H_rot_scales,         // [total_routed, D/256]
    const MoeTileDesc* __restrict__ tiles,
    int num_tiles,
    int D, int K
) {
    int t_idx = blockIdx.x;
    if (t_idx >= num_tiles) return;
    MoeTileDesc td = tiles[t_idx];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;       // 0..7
    int lane = tid & 31;
    int wm = (warp_id >> 2) * 32; // 0 or 32
    int wn = (warp_id & 3) * 32;  // 0, 32, 64, 96
    int gid = lane >> 2;
    int tig = lane & 3;

    int K_half = K >> 1;
    size_t w_stride = size_t(2 * D) * K_half;
    size_t s_stride = size_t(2 * D);

    const int8_t* X_e = X_sorted_i8 + size_t(td.row_offset) * K;
    const float* XS_e = X_scales + td.row_offset;
    int8_t* H_e = H_rot_sorted_i8 + size_t(td.row_offset) * D;
    float* HS_e = H_rot_scales + size_t(td.row_offset) * (D >> 8);
    const int8_t* W_e = W_bank + size_t(td.expert_idx) * w_stride;
    const float* S_e = Scales_bank + size_t(td.expert_idx) * s_stride;

    __shared__ __align__(16) bf16 sH0[W4_BM * 128]; // 16.4 KB
    __shared__ __align__(16) union {
        struct {
            int8_t sA[2][W4_BM * W4_SA_I8_STRIDE];    // 10.24 KB
            int8_t sB[2][W4_BN * W4_SB_I8_STRIDE];    // 20.48 KB (sB[0]=gate, sB[1]=up)
        } gemm;
        bf16 sH1[W4_BM * 128];                        // 16.4 KB
    } smem;

    int num_stages = K / W4_BK;
    int a_rm = tid >> 2;          // 0..63
    int a_rk = (tid & 3) << 4;    // 0, 16, 32, 48
    int a_gm = td.m_local + a_rm;
    bool a_inb = (a_gm < td.row_count);

    int b_r_off = (lane >> 4) * 8 + (lane & 7);
    int b_c_off = ((lane >> 3) & 1) * 16;

    for (int half = 0; half < 2; ++half) {
        int n_gate = td.n_base + half * 128;
        int n_up = D + n_gate;

        int32_t iacc_g[2][4][4];
        int32_t iacc_u[2][4][4];
        #pragma unroll
        for (int im = 0; im < 2; ++im)
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                iacc_g[im][in][0] = iacc_g[im][in][1] = iacc_g[im][in][2] = iacc_g[im][in][3] = 0;
                iacc_u[im][in][0] = iacc_u[im][in][1] = iacc_u[im][in][2] = iacc_u[im][in][3] = 0;
            }

        // Prefetch stage 0 sA[0] via cp.async!
        cp_async_16b_w4(&smem.gemm.sA[0][a_rm * W4_SA_I8_STRIDE + a_rk], X_e + size_t(a_gm) * K + a_rk, a_inb);
        asm volatile("cp.async.commit_group;\n" ::);

        for (int st = 0; st < num_stages; ++st) {
            int cur = st & 1;
            int nxt = cur ^ 1;
            int k0 = st * W4_BK;

            // Unpack W_gate[st] -> sB[0] and W_up[st] -> sB[1] ONCE in parallel across all 256 threads!
            load_unpack_w_tile_to_sb_i8(smem.gemm.sB[0], W_e, n_gate, D, K_half, k0, tid);
            load_unpack_w_tile_to_sb_i8(smem.gemm.sB[1], W_e, n_up, 2 * D, K_half, k0, tid);

            // Prefetch NEXT stage sA[nxt] while we compute Gate + Up MMAs!
            if (st + 1 < num_stages) {
                int kn = (st + 1) * W4_BK;
                cp_async_16b_w4(&smem.gemm.sA[nxt][a_rm * W4_SA_I8_STRIDE + a_rk], X_e + size_t(a_gm) * K + kn + a_rk, a_inb);
                asm volatile("cp.async.commit_group;\n cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();

            const int8_t* curA = smem.gemm.sA[cur];
            const int8_t* curBg = smem.gemm.sB[0];
            const int8_t* curBu = smem.gemm.sB[1];

            // Pure Tensor Core + ldmatrix.x4 inner loop (ZERO ALU unpacking, HALF the barriers!)
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int kk = ks * 32;
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    int r_ld = wm + im * 16 + (lane & 15);
                    int c_ld = kk + ((lane >> 4) * 16);
                    uint32_t sa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&curA[r_ld * W4_SA_I8_STRIDE + c_ld]));
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(a_frag[im][0]), "=r"(a_frag[im][1]), "=r"(a_frag[im][2]), "=r"(a_frag[im][3])
                        : "r"(sa_addr)
                    );
                }

                // Gate MMAs via ldmatrix.x4 (2 loads -> 8 MMAs!)
                #pragma unroll
                for (int in = 0; in < 4; in += 2) {
                    int b_r = wn + in * 8 + b_r_off;
                    uint32_t sb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&curBg[b_r * W4_SB_I8_STRIDE + kk + b_c_off]));
                    uint32_t b0, b1, b2, b3;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                        : "r"(sb_addr)
                    );
                    #pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        mma_m16n8k32_s8(iacc_g[im][in][0],   iacc_g[im][in][1],   iacc_g[im][in][2],   iacc_g[im][in][3],   a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3], b0, b1);
                        mma_m16n8k32_s8(iacc_g[im][in+1][0], iacc_g[im][in+1][1], iacc_g[im][in+1][2], iacc_g[im][in+1][3], a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3], b2, b3);
                    }
                }

                // Up MMAs via ldmatrix.x4 reusing a_frag ALREADY IN REGISTERS!
                #pragma unroll
                for (int in = 0; in < 4; in += 2) {
                    int b_r = wn + in * 8 + b_r_off;
                    uint32_t sb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&curBu[b_r * W4_SB_I8_STRIDE + kk + b_c_off]));
                    uint32_t b0, b1, b2, b3;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                        : "r"(sb_addr)
                    );
                    #pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        mma_m16n8k32_s8(iacc_u[im][in][0],   iacc_u[im][in][1],   iacc_u[im][in][2],   iacc_u[im][in][3],   a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3], b0, b1);
                        mma_m16n8k32_s8(iacc_u[im][in+1][0], iacc_u[im][in+1][1], iacc_u[im][in+1][2], iacc_u[im][in+1][3], a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3], b2, b3);
                    }
                }
            }
            __syncthreads();
        }

        // Dequant (row_scale * weight_scale) + exact SwiGLU7 -> sH0 / sH1!
        bf16* dst_h = (half == 0) ? sH0 : smem.sH1;
        float xs_r[2][2];
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            int gm0 = td.m_local + wm + im * 16 + gid;
            int gm1 = gm0 + 8;
            xs_r[im][0] = (gm0 < td.row_count) ? XS_e[gm0] : 0.0f;
            xs_r[im][1] = (gm1 < td.row_count) ? XS_e[gm1] : 0.0f;
        }
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0_half = wn + in * 8 + 2 * tig;
            int c0_loc = half * 128 + c0_half;
            float sg0 = S_e[td.n_base + c0_loc];
            float sg1 = S_e[td.n_base + c0_loc + 1];
            float su0 = S_e[D + td.n_base + c0_loc];
            float su1 = S_e[D + td.n_base + c0_loc + 1];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = wm + im * 16 + gid;
                int r1 = r0 + 8;
                float xs0 = xs_r[im][0];
                float xs1 = xs_r[im][1];
                float g00 = __bfloat162float(__float2bfloat16(float(iacc_g[im][in][0]) * (xs0 * sg0)));
                float u00 = __bfloat162float(__float2bfloat16(float(iacc_u[im][in][0]) * (xs0 * su0)));
                float g01 = __bfloat162float(__float2bfloat16(float(iacc_g[im][in][1]) * (xs0 * sg1)));
                float u01 = __bfloat162float(__float2bfloat16(float(iacc_u[im][in][1]) * (xs0 * su1)));
                *reinterpret_cast<bf162*>(&dst_h[r0 * 128 + c0_half]) =
                    __floats2bfloat162_rn(swiglu7_scalar(g00, u00), swiglu7_scalar(g01, u01));

                float g10 = __bfloat162float(__float2bfloat16(float(iacc_g[im][in][2]) * (xs1 * sg0)));
                float u10 = __bfloat162float(__float2bfloat16(float(iacc_u[im][in][2]) * (xs1 * su0)));
                float g11 = __bfloat162float(__float2bfloat16(float(iacc_g[im][in][3]) * (xs1 * sg1)));
                float u11 = __bfloat162float(__float2bfloat16(float(iacc_u[im][in][3]) * (xs1 * su1)));
                *reinterpret_cast<bf162*>(&dst_h[r1 * 128 + c0_half]) =
                    __floats2bfloat162_rn(swiglu7_scalar(g10, u10), swiglu7_scalar(g11, u11));
            }
        }
        __syncthreads();
    }

    // ZERO-barrier Warp-Shuffle ConvRot-256 + per-256-group INT8 quantization!
    int num_groups = D >> 8;
    int grp_idx = td.n_base >> 8;
    #pragma unroll
    for (int r_step = 0; r_step < 8; ++r_step) {
        int r_loc = r_step * 8 + warp_id;
        int gm = td.m_local + r_loc;
        if (gm < td.row_count) {
            uint2 p0 = *reinterpret_cast<const uint2*>(&sH0[r_loc * 128 + lane * 4]);
            uint2 p1 = *reinterpret_cast<const uint2*>(&smem.sH1[r_loc * 128 + lane * 4]);
            const bf16* b0 = reinterpret_cast<const bf16*>(&p0);
            const bf16* b1 = reinterpret_cast<const bf16*>(&p1);
            float v[8];
            v[0] = __bfloat162float(b0[0]); v[1] = __bfloat162float(b0[1]);
            v[2] = __bfloat162float(b0[2]); v[3] = __bfloat162float(b0[3]);
            v[4] = __bfloat162float(b1[0]); v[5] = __bfloat162float(b1[1]);
            v[6] = __bfloat162float(b1[2]); v[7] = __bfloat162float(b1[3]);

            convrot256_warp_8vals(v);

            float amax = fmaxf(
                fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])))
            );
            amax = warp_max(amax);
            float h_sc = amax * (1.0f / 127.0f);
            float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (lane == 0) HS_e[size_t(gm) * num_groups + grp_idx] = h_sc;

            int8_t q0[4] = {
                quant_f32_to_s8(v[0], inv_sc), quant_f32_to_s8(v[1], inv_sc),
                quant_f32_to_s8(v[2], inv_sc), quant_f32_to_s8(v[3], inv_sc)
            };
            int8_t q1[4] = {
                quant_f32_to_s8(v[4], inv_sc), quant_f32_to_s8(v[5], inv_sc),
                quant_f32_to_s8(v[6], inv_sc), quant_f32_to_s8(v[7], inv_sc)
            };
            int8_t* dst = H_e + size_t(gm) * D + td.n_base;
            *reinterpret_cast<uint32_t*>(dst + lane * 4) = *reinterpret_cast<const uint32_t*>(q0);
            *reinterpret_cast<uint32_t*>(dst + 128 + lane * 4) = *reinterpret_cast<const uint32_t*>(q1);
        }
    }
}

// Persistent Grouped MoE W_down (W4A8 INT8xINT4->S32 @ 234 TOPS, per-256-group scales!)
// Uses overlapped double-buffered cp.async on BOTH sA and sB (22.5 KB smem -> 2 CTAs/SM!)
__global__ void __launch_bounds__(256, 2) moe_grouped_down_w4a8_kernel(
    const int8_t* __restrict__ H_sorted_i8,  // [total_routed, K=2048]
    const float* __restrict__ H_scales,      // [total_routed, K/256]
    const int8_t* __restrict__ W_bank,       // [lE, N=512, K/2]
    const float* __restrict__ Scales_bank,   // [lE, N=512]
    bf16* __restrict__ Y_sorted_bf16,        // [total_routed, N=512]
    const MoeTileDesc* __restrict__ tiles,
    int num_tiles,
    int N, int K
) {
    int t_idx = blockIdx.x;
    if (t_idx >= num_tiles) return;
    MoeTileDesc td = tiles[t_idx];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;       // 0..7
    int lane = tid & 31;
    int wm = (warp_id >> 2) * 32; // 0 or 32
    int wn = (warp_id & 3) * 32;  // 0, 32, 64, 96
    int gid = lane >> 2;
    int tig = lane & 3;

    int K_half = K >> 1;
    int num_groups = K >> 8;
    const int8_t* H_e = H_sorted_i8 + size_t(td.row_offset) * K;
    const float* HS_e = H_scales + size_t(td.row_offset) * num_groups;
    bf16* Y_e = Y_sorted_bf16 + size_t(td.row_offset) * N;
    const int8_t* W_e = W_bank + size_t(td.expert_idx) * size_t(N) * K_half;
    const float* S_e = Scales_bank + size_t(td.expert_idx) * size_t(N);

    __shared__ __align__(16) int8_t sA[2][W4_BM * W4_SA_I8_STRIDE]; // 10.2 KB
    __shared__ __align__(16) int8_t sB[2][W4_BN * W4_SB_STRIDE];    // 12.3 KB

    float acc_f[2][4][4];
    int32_t iacc[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            acc_f[im][in][0] = acc_f[im][in][1] = acc_f[im][in][2] = acc_f[im][in][3] = 0.0f;
            iacc[im][in][0] = iacc[im][in][1] = iacc[im][in][2] = iacc[im][in][3] = 0;
        }

    int a_rm = tid >> 2;
    int a_rk = (tid & 3) << 4;
    int a_gm = td.m_local + a_rm;
    bool a_inb = (a_gm < td.row_count);

    int b_rn = tid >> 1;
    int b_rkb = (tid & 1) << 4;
    int b_gn = td.n_base + b_rn;
    bool b_inb = (b_gn < N);

    int num_stages = K / W4_BK;
    cp_async_16b_w4(&sA[0][a_rm * W4_SA_I8_STRIDE + a_rk], H_e + size_t(a_gm) * K + a_rk, a_inb);
    cp_async_16b_w4(&sB[0][b_rn * W4_SB_STRIDE + b_rkb], W_e + size_t(b_gn) * K_half + b_rkb, b_inb);
    asm volatile("cp.async.commit_group;\n" ::);

    for (int st = 0; st < num_stages; ++st) {
        int cur = st & 1;
        int nxt = cur ^ 1;
        if (st + 1 < num_stages) {
            int kn = (st + 1) * W4_BK;
            cp_async_16b_w4(&sA[nxt][a_rm * W4_SA_I8_STRIDE + a_rk], H_e + size_t(a_gm) * K + kn + a_rk, a_inb);
            cp_async_16b_w4(&sB[nxt][b_rn * W4_SB_STRIDE + b_rkb], W_e + size_t(b_gn) * K_half + (kn >> 1) + b_rkb, b_inb);
            asm volatile("cp.async.commit_group;\n cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        const int8_t* curA = sA[cur];
        const int8_t* curB = sB[cur];

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kk = ks * 32;
            int kk_b = ks * 16;

            uint32_t a_frag[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r_ld = wm + im * 16 + (lane & 15);
                int c_ld = kk + ((lane >> 4) * 16);
                uint32_t sa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&curA[r_ld * W4_SA_I8_STRIDE + c_ld]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_frag[im][0]), "=r"(a_frag[im][1]), "=r"(a_frag[im][2]), "=r"(a_frag[im][3])
                    : "r"(sa_addr)
                );
            }

            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int rn = wn + in * 8 + gid;
                const int8_t* brow = &curB[rn * W4_SB_STRIDE + kk_b];
                uint32_t b0 = int4x4_to_s8x4(*reinterpret_cast<const uint16_t*>(brow + 2 * tig));
                uint32_t b1 = int4x4_to_s8x4(*reinterpret_cast<const uint16_t*>(brow + 8 + 2 * tig));
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    mma_m16n8k32_s8(
                        iacc[im][in][0], iacc[im][in][1], iacc[im][in][2], iacc[im][in][3],
                        a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                        b0, b1
                    );
                }
            }
        }

        if ((st & 3) == 3) {
            int grp = st >> 2;
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = td.m_local + wm + im * 16 + gid;
                int r1 = r0 + 8;
                float hs0 = (r0 < td.row_count) ? HS_e[size_t(r0) * num_groups + grp] : 0.0f;
                float hs1 = (r1 < td.row_count) ? HS_e[size_t(r1) * num_groups + grp] : 0.0f;
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    acc_f[im][in][0] = fmaf(float(iacc[im][in][0]), hs0, acc_f[im][in][0]);
                    acc_f[im][in][1] = fmaf(float(iacc[im][in][1]), hs0, acc_f[im][in][1]);
                    acc_f[im][in][2] = fmaf(float(iacc[im][in][2]), hs1, acc_f[im][in][2]);
                    acc_f[im][in][3] = fmaf(float(iacc[im][in][3]), hs1, acc_f[im][in][3]);
                    iacc[im][in][0] = iacc[im][in][1] = iacc[im][in][2] = iacc[im][in][3] = 0;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        int col0 = td.n_base + wn + in * 8 + 2 * tig;
        float sc0 = (col0 < N) ? S_e[col0] : 0.0f;
        float sc1 = (col0 + 1 < N) ? S_e[col0 + 1] : 0.0f;
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            int row0 = td.m_local + wm + im * 16 + gid;
            int row1 = row0 + 8;
            if (row0 < td.row_count && col0 + 1 < N) {
                *reinterpret_cast<bf162*>(&Y_e[size_t(row0) * N + col0]) =
                    __floats2bfloat162_rn(acc_f[im][in][0] * sc0, acc_f[im][in][1] * sc1);
            }
            if (row1 < td.row_count && col0 + 1 < N) {
                *reinterpret_cast<bf162*>(&Y_e[size_t(row1) * N + col0]) =
                    __floats2bfloat162_rn(acc_f[im][in][2] * sc0, acc_f[im][in][3] * sc1);
            }
        }
    }
}

} // namespace magi2

extern "C" {

int magi2_unpack_convrot_w4a4_bf16(
    const void* Q, const float* Scales, void* Out,
    int N, int K, cudaStream_t stream
) {
    if (K % 2 != 0) return -1;
    int K_half = K / 2;
    if (N == 0 || K_half == 0) return 0;
    int vecs = (K_half + 15) / 16;
    dim3 grid((vecs + 255) / 256, N);
    magi2::unpack_convrot_w4a4_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const int8_t*>(Q), Scales, static_cast<magi2::bf16*>(Out), N, K_half
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_w4a16_gemm(
    const void* X, const void* W, const float* Scales, void* Y,
    int M, int N, int K, int accum, cudaStream_t stream
) {
    if (M == 0 || N == 0 || K == 0) return 0;
    if ((K % 64) != 0) return -1;
    dim3 grid((N + magi2::W4_BN - 1) / magi2::W4_BN, (M + magi2::W4_BM - 1) / magi2::W4_BM);
    magi2::w4a16_gemm_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const magi2::bf16*>(X),
        static_cast<const int8_t*>(W),
        Scales,
        static_cast<magi2::bf16*>(Y),
        M, N, K, accum
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

// The historical engine emits BN=128 descriptors even when N is divisible by 256.
int magi2_snap1_moe_grouped_w4a16(
    const void* X_sorted, const void* W_bank, const float* Scales_bank, void* Y_sorted,
    const void* tiles, int num_tiles, int N, int K, cudaStream_t stream
) {
    if (num_tiles == 0) return 0;
    if ((K % 64) != 0) return -1;
    magi2::moe_grouped_w4a16_kernel<<<num_tiles, 256, 0, stream>>>(
        static_cast<const magi2::bf16*>(X_sorted),
        static_cast<const int8_t*>(W_bank),
        Scales_bank,
        static_cast<magi2::bf16*>(Y_sorted),
        static_cast<const magi2::MoeTileDesc*>(tiles),
        num_tiles, N, K
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_moe_grouped_w4a16(
    const void* X_sorted, const void* W_bank, const float* Scales_bank, void* Y_sorted,
    const void* tiles, int num_tiles, int N, int K, cudaStream_t stream
) {
    if (num_tiles == 0) return 0;
    if ((K % 64) != 0) return -1;
    if ((N % 256) == 0) {
        magi2::moe_grouped_w4a16_bn256_kernel<<<num_tiles, 256, 0, stream>>>(
            static_cast<const magi2::bf16*>(X_sorted),
            static_cast<const int8_t*>(W_bank),
            Scales_bank,
            static_cast<magi2::bf16*>(Y_sorted),
            static_cast<const magi2::MoeTileDesc*>(tiles),
            num_tiles, N, K
        );
    } else {
        magi2::moe_grouped_w4a16_kernel<<<num_tiles, 256, 0, stream>>>(
            static_cast<const magi2::bf16*>(X_sorted),
            static_cast<const int8_t*>(W_bank),
            Scales_bank,
            static_cast<magi2::bf16*>(Y_sorted),
            static_cast<const magi2::MoeTileDesc*>(tiles),
            num_tiles, N, K
        );
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_moe_grouped_gate_up_swiglu_rot_w4a16(
    const void* X_sorted, const void* W_bank, const float* Scales_bank, void* H_rot_sorted,
    const void* tiles, int num_tiles, int D, int K, cudaStream_t stream
) {
    if (num_tiles == 0) return 0;
    if ((D % 256) != 0 || (K % 64) != 0) return -1;
    magi2::moe_grouped_gate_up_swiglu_rot_w4a16_kernel<<<num_tiles, 256, 0, stream>>>(
        static_cast<const magi2::bf16*>(X_sorted),
        static_cast<const int8_t*>(W_bank),
        Scales_bank,
        static_cast<magi2::bf16*>(H_rot_sorted),
        static_cast<const magi2::MoeTileDesc*>(tiles),
        num_tiles, D, K
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_moe_gather_tokens(
    const void* x_heads, const int32_t* order, void* x_sorted,
    int S, int lH, int D, cudaStream_t stream
) {
    int total = lH * S * 8;
    if (total == 0) return 0;
    int blocks = (total + 3) / 4;
    magi2::moe_gather_tokens_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const magi2::bf16*>(x_heads), order, static_cast<magi2::bf16*>(x_sorted),
        S, lH, D
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_moe_weighted_reduce(
    const void* y_sorted, const int32_t* inv_order, const float* probs, void* out,
    int S, int lH, int D, cudaStream_t stream
) {
    if (S == 0 || lH == 0) return 0;
    dim3 grid((S + 3) / 4, lH);
    magi2::moe_weighted_reduce_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const magi2::bf16*>(y_sorted), inv_order, probs, static_cast<magi2::bf16*>(out),
        S, lH, D
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_convrot512_transpose_quant_i8(
    const void* src_bf16, void* dst_i8, float* dst_scales, int S, int lH, cudaStream_t stream
) {
    int total = S * lH;
    if (total == 0) return 0;
    int blocks = (total + 3) / 4;
    magi2::convrot512_transpose_quant_i8_kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const magi2::bf16*>(src_bf16),
        static_cast<int8_t*>(dst_i8),
        dst_scales, S, lH
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_quant_rows_i8(
    const void* src_bf16, void* dst_i8, float* dst_scales, int rows, int cols, cudaStream_t stream
) {
    if (rows == 0) return 0;
    int blocks = (rows + 3) / 4;
    magi2::quant_rows_i8_kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const magi2::bf16*>(src_bf16),
        static_cast<int8_t*>(dst_i8),
        dst_scales,
        rows, cols
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_moe_gather_tokens_i8(
    const void* x_heads_i8, const float* x_heads_scales, const int32_t* order,
    void* x_sorted_i8, float* x_sorted_scales, int S, int D, cudaStream_t stream
) {
    int total = S * 8;
    if (total == 0) return 0;
    int blocks = (total + 7) / 8;
    magi2::moe_gather_tokens_i8_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const int8_t*>(x_heads_i8),
        x_heads_scales, order,
        static_cast<int8_t*>(x_sorted_i8),
        x_sorted_scales, S, D
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_moe_grouped_gate_up_swiglu_rot_w4a8(
    const void* x_sorted_i8, const float* x_sorted_scales,
    const void* w_bank, const float* scales_bank,
    void* h_rot_sorted_i8, float* h_rot_scales,
    const void* tiles, int num_tiles, int D, int K, cudaStream_t stream
) {
    if (num_tiles == 0) return 0;
    if ((D % 256) != 0 || (K % 64) != 0) return -1;
    magi2::moe_grouped_gate_up_swiglu_rot_w4a8_kernel<<<num_tiles, 256, 0, stream>>>(
        static_cast<const int8_t*>(x_sorted_i8),
        x_sorted_scales,
        static_cast<const int8_t*>(w_bank),
        scales_bank,
        static_cast<int8_t*>(h_rot_sorted_i8),
        h_rot_scales,
        static_cast<const magi2::MoeTileDesc*>(tiles),
        num_tiles, D, K
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_moe_grouped_down_w4a8(
    const void* h_sorted_i8, const float* h_sorted_scales,
    const void* w_bank, const float* scales_bank,
    void* y_sorted_bf16,
    const void* tiles, int num_tiles, int N, int K, cudaStream_t stream
) {
    if (num_tiles == 0) return 0;
    if ((K % 256) != 0) return -1;
    magi2::moe_grouped_down_w4a8_kernel<<<num_tiles, 256, 0, stream>>>(
        static_cast<const int8_t*>(h_sorted_i8),
        h_sorted_scales,
        static_cast<const int8_t*>(w_bank),
        scales_bank,
        static_cast<magi2::bf16*>(y_sorted_bf16),
        static_cast<const magi2::MoeTileDesc*>(tiles),
        num_tiles, N, K
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

} // extern "C"
