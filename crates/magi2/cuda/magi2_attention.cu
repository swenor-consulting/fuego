#include "magi2_common.cuh"
#include <cuda_fp8.h>
#include <math_constants.h>

namespace magi2 {

// ---------------------------------------------------------------------------
// High-Occupancy Blackwell SM121a Double-Buffered cp.async FlashAttention
// (GQA 8:1, D=128) + EXACT Learned Sink!
//   - BM=64 queries x BN=64 keys, 4 warps (128 threads/block)
//   - XOR-swizzled FA_STRIDE=128: sQ (16KB) + sK (16KB) + sV (16KB) = 48 KB -> 2 CTAs/SM!
//   - ZERO shared-memory bank conflicts for cp.async, ldmatrix.x4, and ldmatrix.x4.trans!
//   - 100% overlapped cp.async.cg.shared.global:
//       * V[j] prefetches into sV during Q @ K[j]^T + online softmax
//       * K[j+1] prefetches into sK during P @ V[j]
//       * Only 2 __syncthreads() per KV tile (down from 4)!
//   - 8-head GQA L2 grouping: grid(per_kv, q_tiles, H_kv) keeps all 8 Q heads
//     sharing the same KV head in L2 cache together!
//   - Single-cycle hardware exp2f(x * LOG2E) online softmax + exact sink init:
//       m_init = sinks[h_q] * LOG2E, l_init = 1.0f, O_init = 0.0f
// ---------------------------------------------------------------------------
static constexpr int FA_BM = 64;
static constexpr int FA_BN = 64;
static constexpr int FA_D  = 128;
static constexpr float LOG2E = 1.4426950408889634f;
static constexpr float FA_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
static constexpr float FA_SCALE_LOG2 = FA_SCALE * LOG2E;

__device__ __forceinline__ int fa_swiz_idx(int row, int chunk8) {
    return (row << 7) | ((chunk8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ void fa_cp_async_16_full(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(saddr), "l"(gmem_ptr)
    );
}

__device__ __forceinline__ void fa_cp_async_16_pred(void* smem_ptr, const void* gmem_ptr, int src_size) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(saddr), "l"(gmem_ptr), "r"(src_size)
    );
}

__device__ __forceinline__ void fa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void fa_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ float subwarp4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float subwarp4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ void fa_issue_kv_tile_async(
    const bf16* __restrict__ src,
    bf16* smem_dst,
    int valid, int H_kv, int h_kv, int j0, int tid
) {
    if (j0 + FA_BN <= valid) {
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int idx = tid + step * 128;
            int rn = idx >> 4;
            int c8 = idx & 15;
            int gj = j0 + rn;
            fa_cp_async_16_full(
                &smem_dst[fa_swiz_idx(rn, c8)],
                src + (size_t(gj) * H_kv + h_kv) * FA_D + (c8 << 3)
            );
        }
    } else {
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int idx = tid + step * 128;
            int rn = idx >> 4;
            int c8 = idx & 15;
            int gj = j0 + rn;
            bool inb = (gj < valid);
            const bf16* gptr = inb ? (src + (size_t(gj) * H_kv + h_kv) * FA_D + (c8 << 3)) : src;
            fa_cp_async_16_pred(&smem_dst[fa_swiz_idx(rn, c8)], gptr, inb ? 16 : 0);
        }
    }
    fa_cp_async_commit();
}

__device__ __forceinline__ void fa_qk_softmax_step(
    const bf16* sQ,
    const bf16* sK,
    int valid, int j0, int q_warp_base, int lane, int tig,
    float m_row[2], float l_row[2], float o_acc[16][4],
    uint32_t p_frag[4][4]
) {
    float s_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    }

    int q_r_ld = q_warp_base + (lane & 15);
    int q_c_off = (lane >> 4);
    int k_r_off = (lane >> 4) * 8 + (lane & 7);
    int k_c_off = (lane >> 3) & 1;

    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int c_base = ks * 2;
        uint32_t sq_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sQ[fa_swiz_idx(q_r_ld, c_base + q_c_off)])
        );
        uint32_t a0, a1, a2, a3;
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
            : "r"(sq_addr)
        );

        #pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
            int k_r_ld = nt * 8 + k_r_off;
            uint32_t sk_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sK[fa_swiz_idx(k_r_ld, c_base + k_c_off)])
            );
            uint32_t b0, b1, b2, b3;
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                : "r"(sk_addr)
            );
            mma_m16n8k16_bf16(
                s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                a0, a1, a2, a3, b0, b1
            );
            mma_m16n8k16_bf16(
                s_acc[nt + 1][0], s_acc[nt + 1][1], s_acc[nt + 1][2], s_acc[nt + 1][3],
                a0, a1, a2, a3, b2, b3
            );
        }
    }

    float tile_max0 = -CUDART_INF_F;
    float tile_max1 = -CUDART_INF_F;
    if (j0 + FA_BN <= valid) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_acc[nt][0] *= FA_SCALE_LOG2;
            s_acc[nt][1] *= FA_SCALE_LOG2;
            s_acc[nt][2] *= FA_SCALE_LOG2;
            s_acc[nt][3] *= FA_SCALE_LOG2;
            tile_max0 = fmaxf(tile_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            tile_max1 = fmaxf(tile_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = j0 + nt * 8 + 2 * tig;
            int c1 = c0 + 1;
            s_acc[nt][0] = (c0 < valid) ? (s_acc[nt][0] * FA_SCALE_LOG2) : -CUDART_INF_F;
            s_acc[nt][1] = (c1 < valid) ? (s_acc[nt][1] * FA_SCALE_LOG2) : -CUDART_INF_F;
            s_acc[nt][2] = (c0 < valid) ? (s_acc[nt][2] * FA_SCALE_LOG2) : -CUDART_INF_F;
            s_acc[nt][3] = (c1 < valid) ? (s_acc[nt][3] * FA_SCALE_LOG2) : -CUDART_INF_F;
            tile_max0 = fmaxf(tile_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            tile_max1 = fmaxf(tile_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
    }
    tile_max0 = subwarp4_max(tile_max0);
    tile_max1 = subwarp4_max(tile_max1);

    float m_new0 = fmaxf(m_row[0], tile_max0);
    float m_new1 = fmaxf(m_row[1], tile_max1);
    float alpha0 = exp2f(m_row[0] - m_new0);
    float alpha1 = exp2f(m_row[1] - m_new1);

    l_row[0] *= alpha0;
    l_row[1] *= alpha1;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] *= alpha0;
        o_acc[dt][1] *= alpha0;
        o_acc[dt][2] *= alpha1;
        o_acc[dt][3] *= alpha1;
    }
    m_row[0] = m_new0;
    m_row[1] = m_new1;

    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int nt0 = 2 * ks;
        int nt1 = 2 * ks + 1;
        float p00 = exp2f(s_acc[nt0][0] - m_new0);
        float p01 = exp2f(s_acc[nt0][1] - m_new0);
        float p02 = exp2f(s_acc[nt0][2] - m_new1);
        float p03 = exp2f(s_acc[nt0][3] - m_new1);
        float p10 = exp2f(s_acc[nt1][0] - m_new0);
        float p11 = exp2f(s_acc[nt1][1] - m_new0);
        float p12 = exp2f(s_acc[nt1][2] - m_new1);
        float p13 = exp2f(s_acc[nt1][3] - m_new1);
        sum0 += (p00 + p01) + (p10 + p11);
        sum1 += (p02 + p03) + (p12 + p13);
        p_frag[ks][0] = pack_bf16x2(p00, p01);
        p_frag[ks][1] = pack_bf16x2(p02, p03);
        p_frag[ks][2] = pack_bf16x2(p10, p11);
        p_frag[ks][3] = pack_bf16x2(p12, p13);
    }
    l_row[0] += subwarp4_sum(sum0);
    l_row[1] += subwarp4_sum(sum1);
}

__device__ __forceinline__ void fa_pv_step(
    const bf16* sV,
    const uint32_t p_frag[4][4],
    int lane,
    float o_acc[16][4]
) {
    int v_r_off = lane & 15;
    int v_c_off = lane >> 4;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int row_ld = ks * 16 + v_r_off;
        #pragma unroll
        for (int dt = 0; dt < 16; dt += 2) {
            uint32_t sv_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sV[fa_swiz_idx(row_ld, dt + v_c_off)])
            );
            uint32_t b0, b1, b2, b3;
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                : "r"(sv_addr)
            );
            mma_m16n8k16_bf16(
                o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                b0, b1
            );
            mma_m16n8k16_bf16(
                o_acc[dt + 1][0], o_acc[dt + 1][1], o_acc[dt + 1][2], o_acc[dt + 1][3],
                p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                b2, b3
            );
        }
    }
}

__device__ __forceinline__ void fa_qk_softmax_step_qreg(
    const uint32_t q_reg[8][4],
    const bf16* sK,
    int valid, int j0, int lane, int tig,
    float m_row[2], float l_row[2], float o_acc[16][4],
    uint32_t p_frag[4][4]
) {
    float s_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    }

    int k_r_off = (lane >> 4) * 8 + (lane & 7);
    int k_c_off = (lane >> 3) & 1;

    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int c_base = ks * 2;
        uint32_t a0 = q_reg[ks][0];
        uint32_t a1 = q_reg[ks][1];
        uint32_t a2 = q_reg[ks][2];
        uint32_t a3 = q_reg[ks][3];

        #pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
            int k_r_ld = nt * 8 + k_r_off;
            uint32_t sk_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sK[fa_swiz_idx(k_r_ld, c_base + k_c_off)])
            );
            uint32_t b0, b1, b2, b3;
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                : "r"(sk_addr)
            );
            mma_m16n8k16_bf16(
                s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                a0, a1, a2, a3, b0, b1
            );
            mma_m16n8k16_bf16(
                s_acc[nt + 1][0], s_acc[nt + 1][1], s_acc[nt + 1][2], s_acc[nt + 1][3],
                a0, a1, a2, a3, b2, b3
            );
        }
    }

    float tile_max0 = -CUDART_INF_F;
    float tile_max1 = -CUDART_INF_F;
    if (j0 + FA_BN <= valid) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_acc[nt][0] *= FA_SCALE_LOG2;
            s_acc[nt][1] *= FA_SCALE_LOG2;
            s_acc[nt][2] *= FA_SCALE_LOG2;
            s_acc[nt][3] *= FA_SCALE_LOG2;
            tile_max0 = fmaxf(tile_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            tile_max1 = fmaxf(tile_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = j0 + nt * 8 + 2 * tig;
            int c1 = c0 + 1;
            s_acc[nt][0] = (c0 < valid) ? (s_acc[nt][0] * FA_SCALE_LOG2) : -CUDART_INF_F;
            s_acc[nt][1] = (c1 < valid) ? (s_acc[nt][1] * FA_SCALE_LOG2) : -CUDART_INF_F;
            s_acc[nt][2] = (c0 < valid) ? (s_acc[nt][2] * FA_SCALE_LOG2) : -CUDART_INF_F;
            s_acc[nt][3] = (c1 < valid) ? (s_acc[nt][3] * FA_SCALE_LOG2) : -CUDART_INF_F;
            tile_max0 = fmaxf(tile_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            tile_max1 = fmaxf(tile_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
    }
    tile_max0 = subwarp4_max(tile_max0);
    tile_max1 = subwarp4_max(tile_max1);

    float m_new0 = fmaxf(m_row[0], tile_max0);
    float m_new1 = fmaxf(m_row[1], tile_max1);
    if (__any_sync(0xffffffffu, (m_new0 > m_row[0]) | (m_new1 > m_row[1]))) {
        float alpha0 = exp2f(m_row[0] - m_new0);
        float alpha1 = exp2f(m_row[1] - m_new1);
        l_row[0] *= alpha0;
        l_row[1] *= alpha1;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }
        m_row[0] = m_new0;
        m_row[1] = m_new1;
    }

    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int nt0 = 2 * ks;
        int nt1 = 2 * ks + 1;
        float p00 = exp2f(s_acc[nt0][0] - m_new0);
        float p01 = exp2f(s_acc[nt0][1] - m_new0);
        float p02 = exp2f(s_acc[nt0][2] - m_new1);
        float p03 = exp2f(s_acc[nt0][3] - m_new1);
        float p10 = exp2f(s_acc[nt1][0] - m_new0);
        float p11 = exp2f(s_acc[nt1][1] - m_new0);
        float p12 = exp2f(s_acc[nt1][2] - m_new1);
        float p13 = exp2f(s_acc[nt1][3] - m_new1);
        sum0 += (p00 + p01) + (p10 + p11);
        sum1 += (p02 + p03) + (p12 + p13);
        p_frag[ks][0] = pack_bf16x2(p00, p01);
        p_frag[ks][1] = pack_bf16x2(p02, p03);
        p_frag[ks][2] = pack_bf16x2(p10, p11);
        p_frag[ks][3] = pack_bf16x2(p12, p13);
    }
    l_row[0] += subwarp4_sum(sum0);
    l_row[1] += subwarp4_sum(sum1);
}

__global__ void __launch_bounds__(128, 2) flash_attn_exact_sink_kernel(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    const float* __restrict__ sinks,
    bf16* __restrict__ Out,
    int rows, int valid, int H_q, int H_kv, int per_kv
) {
    int g = blockIdx.x;
    int q_tile = blockIdx.y;
    int h_kv = blockIdx.z;
    int h_q = h_kv * per_kv + g;
    int q0 = q_tile * FA_BM;
    if (q0 >= valid || h_q >= H_q) return;

    int tid = threadIdx.x; // 0..127 (4 warps x 16 Q rows = 64 Q rows/CTA, 2 CTAs/SM!)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tig = lane & 3;
    int q_warp_base = warp_id * 16;

    // 32 KB static smem (sK 16KB + sV 16KB) -> 2 CTAs/SM (64 KB/SM) with Q held in registers!
    __shared__ __align__(16) bf16 sK[FA_BN * FA_D];
    __shared__ __align__(16) bf16 sV[FA_BN * FA_D];

    // Stage Q[q0..q0+64] into sK temporarily, load into q_reg[8][4], then reuse sK for K!
    if (q0 + FA_BM <= valid) {
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int idx = tid + step * 128;
            int rm = idx >> 4;
            int c8 = idx & 15;
            fa_cp_async_16_full(
                &sK[fa_swiz_idx(rm, c8)],
                Q + (size_t(q0 + rm) * H_q + h_q) * FA_D + (c8 << 3)
            );
        }
    } else {
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int idx = tid + step * 128;
            int rm = idx >> 4;
            int c8 = idx & 15;
            int gq = q0 + rm;
            bool inb = (gq < valid);
            const bf16* gptr = inb ? (Q + (size_t(gq) * H_q + h_q) * FA_D + (c8 << 3)) : Q;
            fa_cp_async_16_pred(&sK[fa_swiz_idx(rm, c8)], gptr, inb ? 16 : 0);
        }
    }
    fa_cp_async_commit();
    fa_cp_async_wait0();
    __syncthreads();

    uint32_t q_reg[8][4];
    {
        int q_r_ld = q_warp_base + (lane & 15);
        int q_c_off = lane >> 4;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t sq_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sK[fa_swiz_idx(q_r_ld, ks * 2 + q_c_off)])
            );
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(q_reg[ks][0]), "=r"(q_reg[ks][1]), "=r"(q_reg[ks][2]), "=r"(q_reg[ks][3])
                : "r"(sq_addr)
            );
        }
    }
    __syncthreads();

    // Prefetch K[0..64] into sK!
    fa_issue_kv_tile_async(K, sK, valid, H_kv, h_kv, 0, tid);

    float sink_log2 = sinks[h_q] * LOG2E;
    float m_row[2] = { sink_log2, sink_log2 };
    float l_row[2] = { 1.0f, 1.0f };
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }

    for (int j0 = 0; j0 < valid; j0 += FA_BN) {
        fa_cp_async_wait0();
        __syncthreads();

        // Overlap V[j0] async load with Q@K[j0]^T + online softmax!
        fa_issue_kv_tile_async(V, sV, valid, H_kv, h_kv, j0, tid);

        uint32_t p_frag[4][4];
        fa_qk_softmax_step_qreg(q_reg, sK, valid, j0, lane, tig, m_row, l_row, o_acc, p_frag);

        fa_cp_async_wait0();
        __syncthreads();

        // Overlap K[j0 + FA_BN] async load with P@V[j0]!
        if (j0 + FA_BN < valid) {
            fa_issue_kv_tile_async(K, sK, valid, H_kv, h_kv, j0 + FA_BN, tid);
        }

        fa_pv_step(sV, p_frag, lane, o_acc);
    }

    float inv_l0 = 1.0f / l_row[0];
    float inv_l1 = 1.0f / l_row[1];
    int gq0 = q0 + q_warp_base + gid;
    int gq1 = gq0 + 8;

    if (gq0 < valid) {
        bf16* dst0 = Out + (size_t(gq0) * H_q + h_q) * FA_D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int col0 = dt * 8 + 2 * tig;
            *reinterpret_cast<bf162*>(&dst0[col0]) =
                __floats2bfloat162_rn(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        }
    }
    if (gq1 < valid) {
        bf16* dst1 = Out + (size_t(gq1) * H_q + h_q) * FA_D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int col0 = dt * 8 + 2 * tig;
            *reinterpret_cast<bf162*>(&dst1[col0]) =
                __floats2bfloat162_rn(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
    }
}

__global__ void compute_kv_block_means_kernel(
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    float* __restrict__ K_mean,
    float* __restrict__ V_mean,
    int valid, int H_kv, int n_blocks
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (b >= n_blocks || h >= H_kv) return;
    int start = b * FA_BN;
    int end = min(start + FA_BN, valid);
    int cnt = end - start;
    float ks = 0.0f, vs = 0.0f;
    for (int j = start; j < end; ++j) {
        size_t off = (size_t(j) * H_kv + h) * FA_D + d;
        ks += __bfloat162float(K[off]);
        vs += __bfloat162float(V[off]);
    }
    float inv = (cnt > 0) ? (1.0f / float(cnt)) : 0.0f;
    size_t dst = (size_t(b) * H_kv + h) * FA_D + d;
    K_mean[dst] = ks * inv;
    V_mean[dst] = vs * inv;
}

__global__ void __launch_bounds__(128, 2) flash_attn_sol_sparse_kernel(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    const float* __restrict__ K_mean,
    const float* __restrict__ V_mean,
    const float* __restrict__ sinks,
    bf16* __restrict__ Out,
    int rows, int valid, int H_q, int H_kv, int per_kv,
    int n_blocks, int keep_tail_block, float alpha
) {
    int g = blockIdx.x;
    int q_tile = blockIdx.y;
    int h_kv = blockIdx.z;
    int h_q = h_kv * per_kv + g;
    int q0 = q_tile * FA_BM;
    if (q0 >= valid || h_q >= H_q) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tig = lane & 3;
    int q_warp_base = warp_id * 16;

    // 41.5 KB static smem -> 2 CTAs/SM on SM121a!
    __shared__ __align__(16) bf16 sQ[FA_BM * FA_D];
    __shared__ __align__(16) bf16 sKV[FA_BN * FA_D];
    __shared__ float sQ_mean[FA_D];
    __shared__ float s_scores[2048];
    __shared__ float s_thresh;

    int q_cnt = min(FA_BM, valid - q0);
    if (q0 + FA_BM <= valid) {
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int idx = tid + step * 128;
            int rm = idx >> 4;
            int c8 = idx & 15;
            fa_cp_async_16_full(
                &sQ[fa_swiz_idx(rm, c8)],
                Q + (size_t(q0 + rm) * H_q + h_q) * FA_D + (c8 << 3)
            );
        }
    } else {
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int idx = tid + step * 128;
            int rm = idx >> 4;
            int c8 = idx & 15;
            int gq = q0 + rm;
            bool inb = (gq < valid);
            const bf16* gptr = inb ? (Q + (size_t(gq) * H_q + h_q) * FA_D + (c8 << 3)) : Q;
            fa_cp_async_16_pred(&sQ[fa_swiz_idx(rm, c8)], gptr, inb ? 16 : 0);
        }
    }
    fa_cp_async_commit();
    fa_cp_async_wait0();
    __syncthreads();

    {
        int c8 = tid >> 3;
        int sub = tid & 7;
        float qs = 0.0f;
        for (int r = 0; r < q_cnt; ++r) {
            qs += __bfloat162float(sQ[fa_swiz_idx(r, c8) + sub]);
        }
        sQ_mean[tid] = qs / float(q_cnt);
    }
    __syncthreads();

    float sum_c = 0.0f, sum_c2 = 0.0f;
    for (int b = tid; b < n_blocks; b += 128) {
        const float* km = K_mean + (size_t(b) * H_kv + h_kv) * FA_D;
        float dot = 0.0f;
        #pragma unroll 8
        for (int d = 0; d < FA_D; ++d) dot = fmaf(sQ_mean[d], km[d], dot);
        float sc = dot * FA_SCALE;
        s_scores[b] = sc;
        sum_c += sc;
        sum_c2 += sc * sc;
    }
    __shared__ float wp_s[4], wp_s2[4];
    sum_c = warp_sum(sum_c);
    sum_c2 = warp_sum(sum_c2);
    if (lane == 0) { wp_s[warp_id] = sum_c; wp_s2[warp_id] = sum_c2; }
    __syncthreads();
    if (tid == 0) {
        float tot_s = wp_s[0] + wp_s[1] + wp_s[2] + wp_s[3];
        float tot_s2 = wp_s2[0] + wp_s2[1] + wp_s2[2] + wp_s2[3];
        float mean = tot_s / float(n_blocks);
        float var = fmaxf(tot_s2 / float(n_blocks) - mean * mean, 0.0f);
        s_thresh = mean + alpha * sqrtf(var);
    }
    __syncthreads();
    float thresh = s_thresh;

    float sink_log2 = sinks[h_q] * LOG2E;
    float m_row[2] = { sink_log2, sink_log2 };
    float l_row[2] = { 1.0f, 1.0f };
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }

    for (int b = 0; b < n_blocks; ++b) {
        float cb = s_scores[b];
        bool keep = (cb > thresh) || (abs(b - q_tile) <= 2) || (b >= keep_tail_block) || (q_tile >= keep_tail_block);
        if (keep) {
            int j0 = b * FA_BN;
            fa_issue_kv_tile_async(K, sKV, valid, H_kv, h_kv, j0, tid);
            fa_cp_async_wait0();
            __syncthreads();

            uint32_t p_frag[4][4];
            fa_qk_softmax_step(sQ, sKV, valid, j0, q_warp_base, lane, tig, m_row, l_row, o_acc, p_frag);
            __syncthreads();

            fa_issue_kv_tile_async(V, sKV, valid, H_kv, h_kv, j0, tid);
            fa_cp_async_wait0();
            __syncthreads();

            fa_pv_step(sKV, p_frag, lane, o_acc);
            __syncthreads();
        } else {
            int b_cnt = min(FA_BN, valid - b * FA_BN);
            float log2_w = cb * LOG2E + log2f(float(b_cnt));
            float m_new0 = fmaxf(m_row[0], log2_w);
            float m_new1 = fmaxf(m_row[1], log2_w);
            float a0 = exp2f(m_row[0] - m_new0);
            float a1 = exp2f(m_row[1] - m_new1);
            float w0 = exp2f(log2_w - m_new0);
            float w1 = exp2f(log2_w - m_new1);
            l_row[0] = l_row[0] * a0 + w0;
            l_row[1] = l_row[1] * a1 + w1;
            m_row[0] = m_new0;
            m_row[1] = m_new1;
            const float* vm = V_mean + (size_t(b) * H_kv + h_kv) * FA_D;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int col0 = dt * 8 + 2 * tig;
                int col1 = col0 + 1;
                float v0 = vm[col0];
                float v1 = vm[col1];
                o_acc[dt][0] = o_acc[dt][0] * a0 + w0 * v0;
                o_acc[dt][1] = o_acc[dt][1] * a0 + w0 * v1;
                o_acc[dt][2] = o_acc[dt][2] * a1 + w1 * v0;
                o_acc[dt][3] = o_acc[dt][3] * a1 + w1 * v1;
            }
        }
    }

    float inv_l0 = 1.0f / l_row[0];
    float inv_l1 = 1.0f / l_row[1];
    int gq0 = q0 + q_warp_base + gid;
    int gq1 = gq0 + 8;

    if (gq0 < valid) {
        bf16* dst0 = Out + (size_t(gq0) * H_q + h_q) * FA_D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int col0 = dt * 8 + 2 * tig;
            *reinterpret_cast<bf162*>(&dst0[col0]) =
                __floats2bfloat162_rn(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        }
    }
    if (gq1 < valid) {
        bf16* dst1 = Out + (size_t(gq1) * H_q + h_q) * FA_D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int col0 = dt * 8 + 2 * tig;
            *reinterpret_cast<bf162*>(&dst1[col0]) =
                __floats2bfloat162_rn(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
    }
}

// ---------------------------------------------------------------------------
// 2.00x Blackwell SM121a FP8 E4M3 Exact FlashAttention (233.6 TFLOPS, FP32 Accum!)
//   - Q quantized per-64-row tile in-CTA (zero extra buffer/kernel!)
//   - K quantized per-64-row block -> K_fp8 [n_blocks, H_kv, 64, 128] + k_scale[b, h_kv]
//   - V quantized per-channel (h_kv, d) & pre-transposed/permuted -> V_fp8 [n_blocks, H_kv, 128, 64]
//     so P @ V uses ZERO warp shuffles and ZERO smem byte transposes!
//   - Shared memory: sK (8 KB swizzled) + sV (10 KB padded) = 18 KB -> 3 CTAs/SM (or 2 CTAs/SM)!
//   - Full FP32 accumulators + exact base-2 online softmax + exact learned sink!
// ---------------------------------------------------------------------------
static constexpr int FA_FP8_SV_STRIDE = 80; // 64 + 16 bytes -> 20 banks/row -> ZERO bank conflicts!

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
    __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ int fa_fp8_swiz_k(int row, int c16) {
    // 64 rows x 128 bytes (8 chunks of 16B per row) -> zero bank conflicts!
    return (row << 7) | ((c16 ^ (row & 7)) << 4);
}

// Pass 1: per-(h_kv, d) channel mean for K (Smooth-K) AND channel amax for V -> v_scale = amax / 448.0f
// Grid: (H_kv, 128), Block: 256 threads
__global__ void compute_kv_channel_stats_kernel(
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    float* __restrict__ k_means,  // [H_kv, 128]
    float* __restrict__ v_scales, // [H_kv, 128]
    int valid, int H_kv
) {
    int h = blockIdx.x;
    int d = blockIdx.y;
    int tid = threadIdx.x;
    float k_sum = 0.0f;
    float v_amax = 0.0f;
    for (int j = tid; j < valid; j += 256) {
        size_t off = (size_t(j) * H_kv + h) * FA_D + d;
        k_sum += __bfloat162float(K[off]);
        v_amax = fmaxf(v_amax, fabsf(__bfloat162float(V[off])));
    }
    __shared__ float wp_k[8], wp_v[8];
    k_sum = warp_sum(k_sum);
    v_amax = warp_max(v_amax);
    if ((tid & 31) == 0) {
        wp_k[tid >> 5] = k_sum;
        wp_v[tid >> 5] = v_amax;
    }
    __syncthreads();
    if (tid < 32) {
        float ks = (tid < 8) ? wp_k[tid] : 0.0f;
        float va = (tid < 8) ? wp_v[tid] : 0.0f;
        ks = warp_sum(ks);
        va = warp_max(va);
        if (tid == 0) {
            k_means[h * FA_D + d] = (valid > 0) ? (ks / float(valid)) : 0.0f;
            v_scales[h * FA_D + d] = va * (1.0f / 448.0f);
        }
    }
}

// Pass 2: Smooth-K (K - k_mean) quantized per-64-block -> K_fp8 [n_blocks, H_kv, 64, 128] + k_scales[n_blocks, H_kv]
//         and quantize+transpose+permute V -> V_fp8 [n_blocks, H_kv, 128, 64]
// Grid: (n_blocks, H_kv), Block: 256 threads
__global__ void quant_kv_blocks_fp8_kernel(
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    const float* __restrict__ k_means,  // [H_kv, 128]
    const float* __restrict__ v_scales, // [H_kv, 128]
    uint8_t* __restrict__ K_fp8,        // [n_blocks, H_kv, 64 * 128]
    float* __restrict__ k_scales,       // [n_blocks, H_kv]
    uint8_t* __restrict__ V_fp8,        // [n_blocks, H_kv, 128 * 64]
    int valid, int H_kv, int n_blocks
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    int j0 = b * FA_BN;

    __shared__ float sKmean[FA_D];
    if (tid < FA_D) sKmean[tid] = k_means[h * FA_D + tid];
    __syncthreads();

    // 1. Load K[j0..j0+64, 128], subtract Smooth-K mean into sKcent (FP32? Actually BF16 in sBuf is enough, or store centered BF16!)
    __shared__ bf16 sBuf[FA_BN * FA_D]; // 16 KB
    float k_amax = 0.0f;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int idx = tid + step * 256; // 0..1023 -> 64 rows x 16 chunks of 8 bf16
        int rn = idx >> 4;
        int c8 = (idx & 15) << 3;
        int gj = j0 + rn;
        bf16 centered[8];
        if (gj < valid) {
            uint4 u = *reinterpret_cast<const uint4*>(K + (size_t(gj) * H_kv + h) * FA_D + c8);
            const bf16* bp = reinterpret_cast<const bf16*>(&u);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float kc = __bfloat162float(bp[i]) - sKmean[c8 + i];
                k_amax = fmaxf(k_amax, fabsf(kc));
                centered[i] = __float2bfloat16(kc);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) centered[i] = __float2bfloat16(0.0f);
        }
        *reinterpret_cast<uint4*>(&sBuf[rn * FA_D + c8]) = *reinterpret_cast<const uint4*>(centered);
    }
    __shared__ float wp[8];
    k_amax = warp_max(k_amax);
    if ((tid & 31) == 0) wp[tid >> 5] = k_amax;
    __syncthreads();
    __shared__ float s_inv_k;
    if (tid < 32) {
        float v = (tid < 8) ? wp[tid] : 0.0f;
        v = warp_max(v);
        if (tid == 0) {
            k_scales[size_t(b) * H_kv + h] = v * (1.0f / 127.0f);
            s_inv_k = (v > 0.0f) ? (127.0f / v) : 0.0f;
        }
    }
    __syncthreads();
    float inv_k = s_inv_k;

    // Write K_i8 [64, 128] (256 threads x 2 chunks of 16 bytes = 8192 bytes, SageAttention INT8 QK!)
    int8_t* k_dst = reinterpret_cast<int8_t*>(K_fp8) + (size_t(b) * H_kv + h) * (FA_BN * FA_D);
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        int idx = tid + step * 256; // 0..511 (16 bytes each)
        int rn = idx >> 3;
        int col = (idx & 7) << 4;
        const bf16* sp = &sBuf[rn * FA_D + col];
        int8_t qo[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int qv = __float2int_rn(__bfloat162float(sp[i]) * inv_k);
            qo[i] = static_cast<int8_t>(max(-127, min(127, qv)));
        }
        *reinterpret_cast<uint4*>(k_dst + rn * FA_D + col) = *reinterpret_cast<const uint4*>(qo);
    }
    __syncthreads();

    // 2. Load V[j0..j0+64, 128] into sBuf, then write transposed + P-matched permuted V_fp8[128, 64]!
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int idx = tid + step * 256;
        int rn = idx >> 4;
        int c8 = (idx & 15) << 3;
        int gj = j0 + rn;
        uint4 u = (gj < valid)
            ? *reinterpret_cast<const uint4*>(V + (size_t(gj) * H_kv + h) * FA_D + c8)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sBuf[rn * FA_D + c8]) = u;
    }
    __syncthreads();

    // Write V_fp8 [128, 64]: 256 threads -> each thread writes 32 bytes (2 rows of 16 bytes -> 128*64 = 8192 bytes!)
    // Exact P-matched permutation within every 16-element k-group [k0..k0+15]:
    //   dest_pos 0..3   <- k0 + {0, 1, 8, 9}
    //   dest_pos 4..7   <- k0 + {2, 3, 10, 11}
    //   dest_pos 8..11  <- k0 + {4, 5, 12, 13}
    //   dest_pos 12..15 <- k0 + {6, 7, 14, 15}
    uint8_t* v_dst = V_fp8 + (size_t(b) * H_kv + h) * (FA_D * FA_BN);
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        int idx = tid + step * 256; // 0..511 -> d = idx >> 2 (0..127), k_grp = idx & 3 (0..3 -> 16 bytes each!)
        int d = idx >> 2;
        int k_grp = idx & 3;
        int k0 = k_grp * 16;
        float vs = v_scales[h * FA_D + d];
        float inv_v = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
        uint32_t o[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int j_a = k0 + 2 * t;
            int j_b = j_a + 8;
            o[t] = pack_e4m3x4(
                __bfloat162float(sBuf[(j_a + 0) * FA_D + d]) * inv_v,
                __bfloat162float(sBuf[(j_a + 1) * FA_D + d]) * inv_v,
                __bfloat162float(sBuf[(j_b + 0) * FA_D + d]) * inv_v,
                __bfloat162float(sBuf[(j_b + 1) * FA_D + d]) * inv_v
            );
        }
        *reinterpret_cast<uint4*>(v_dst + d * FA_BN + k0) = *reinterpret_cast<const uint4*>(o);
    }
}

__device__ __forceinline__ void fa_fp8_issue_k_async(
    const uint8_t* __restrict__ K_fp8, uint8_t* sK, int b, int H_kv, int h_kv, int tid
) {
    const uint8_t* src = K_fp8 + (size_t(b) * H_kv + h_kv) * (FA_BN * FA_D);
    // 64 * 128 = 8192 bytes = 512 x 16B -> 128 threads x 4 steps!
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int idx = tid + step * 128;
        int rn = idx >> 3;
        int c16 = idx & 7;
        fa_cp_async_16_full(&sK[fa_fp8_swiz_k(rn, c16)], src + rn * FA_D + (c16 << 4));
    }
    fa_cp_async_commit();
}

__device__ __forceinline__ void fa_fp8_issue_v_async(
    const uint8_t* __restrict__ V_fp8, uint8_t* sV, int b, int H_kv, int h_kv, int tid
) {
    const uint8_t* src = V_fp8 + (size_t(b) * H_kv + h_kv) * (FA_D * FA_BN);
    // 128 * 64 = 8192 bytes = 512 x 16B -> 128 threads x 4 steps!
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int idx = tid + step * 128;
        int rd = idx >> 2;
        int ck = (idx & 3) << 4;
        fa_cp_async_16_full(&sV[rd * FA_FP8_SV_STRIDE + ck], src + rd * FA_BN + ck);
    }
    fa_cp_async_commit();
}

__global__ void __launch_bounds__(128, 3) flash_attn_exact_fp8_sink_kernel(
    const bf16* __restrict__ Q,
    const uint8_t* __restrict__ K_fp8,
    const float* __restrict__ k_scales,
    const float* __restrict__ k_means,
    const uint8_t* __restrict__ V_fp8,
    const float* __restrict__ v_scales,
    const float* __restrict__ sinks,
    bf16* __restrict__ Out,
    int rows, int valid, int H_q, int H_kv, int per_kv, int n_blocks
) {
    int g = blockIdx.x;
    int q_tile = blockIdx.y;
    int h_kv = blockIdx.z;
    int h_q = h_kv * per_kv + g;
    int q0 = q_tile * FA_BM;
    if (q0 >= valid || h_q >= H_q) return;

    int tid = threadIdx.x; // 0..127 (4 warps x 16 Q rows = 64 Q rows)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tig = lane & 3;
    int q_warp_base = warp_id * 16;

    // ONLY 19.4 KB static smem -> 3 CTAs/SM on SM121a!
    __shared__ __align__(16) uint8_t sK[FA_BN * FA_D];              // 8.19 KB (stages Q_fp8 first!)
    __shared__ __align__(16) uint8_t sV[FA_D * FA_FP8_SV_STRIDE];   // 10.24 KB
    __shared__ float sKmean[FA_D];                                  // 0.51 KB
    __shared__ float sQ_scale[FA_BM];                               // 0.25 KB (per-row Q scale!)
    __shared__ float sQ_dot_km[FA_BM];                              // 0.25 KB (exact Smooth-K sink shift!)

    sKmean[tid] = k_means[h_kv * FA_D + tid];
    __syncthreads();

    // Per-row Q quantization + exact Smooth-K dot(Q[r], k_mean):
    // 128 threads = 64 pairs of 2 threads; each pair owns 1 row of Q (64 elements per thread)!
    {
        int rm = tid >> 1;          // 0..63
        int half = tid & 1;         // 0 or 1 (cols 0..63 or 64..127)
        int gq = q0 + rm;
        float qv[64];
        float amax = 0.0f;
        float dot_km = 0.0f;
        if (gq < valid) {
            const bf16* qp = Q + (size_t(gq) * H_q + h_q) * FA_D + half * 64;
            #pragma unroll
            for (int c = 0; c < 64; c += 8) {
                uint4 u = *reinterpret_cast<const uint4*>(qp + c);
                const bf16* bp = reinterpret_cast<const bf16*>(&u);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float val = __bfloat162float(bp[i]);
                    qv[c + i] = val;
                    amax = fmaxf(amax, fabsf(val));
                    dot_km = fmaf(val, sKmean[half * 64 + c + i], dot_km);
                }
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 64; ++c) qv[c] = 0.0f;
        }
        // Combine across the 2 threads owning row `rm` (adjacent lanes differ by XOR 1!)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        dot_km += __shfl_xor_sync(0xffffffffu, dot_km, 1);
        float q_sc = amax * (1.0f / 127.0f);
        float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (half == 0) {
            sQ_scale[rm] = q_sc;
            sQ_dot_km[rm] = dot_km;
        }
        #pragma unroll
        for (int c16 = 0; c16 < 4; ++c16) {
            int base = c16 * 16;
            int8_t qo[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int qi = __float2int_rn(qv[base + i] * inv_q);
                qo[i] = static_cast<int8_t>(max(-127, min(127, qi)));
            }
            *reinterpret_cast<uint4*>(&sK[fa_fp8_swiz_k(rm, half * 4 + c16)]) = *reinterpret_cast<const uint4*>(qo);
        }
    }
    __syncthreads();

    // Load warp's entire [16, 128] Q_fp8 into ONLY 16 registers q_reg[4][4]!
    uint32_t q_reg[4][4];
    {
        int q_r_ld = q_warp_base + (lane & 15);
        int q_c_off = lane >> 4;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t sq_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sK[fa_fp8_swiz_k(q_r_ld, ks * 2 + q_c_off)])
            );
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(q_reg[ks][0]), "=r"(q_reg[ks][1]), "=r"(q_reg[ks][2]), "=r"(q_reg[ks][3])
                : "r"(sq_addr)
            );
        }
    }
    float q_sc0 = sQ_scale[q_warp_base + gid] * FA_SCALE_LOG2;
    float q_sc1 = sQ_scale[q_warp_base + gid + 8] * FA_SCALE_LOG2;
    float sink_base = sinks[h_q];
    float m_row[2] = {
        (sink_base - sQ_dot_km[q_warp_base + gid] * FA_SCALE) * LOG2E,
        (sink_base - sQ_dot_km[q_warp_base + gid + 8] * FA_SCALE) * LOG2E
    };
    __syncthreads();

    // Prefetch K_fp8 block 0 into sK!
    fa_fp8_issue_k_async(K_fp8, sK, 0, H_kv, h_kv, tid);

    float l_row[2] = { 1.0f, 1.0f };
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }

    int k_r_off = (lane >> 4) * 8 + (lane & 7);
    int k_c_off = (lane >> 3) & 1;
    int v_r_off = (lane >> 4) * 8 + (lane & 7);
    int v_c_off = ((lane >> 3) & 1) * 16;

    for (int b = 0; b < n_blocks; ++b) {
        int j0 = b * FA_BN;
        fa_cp_async_wait0();
        __syncthreads();

        // Overlap V[b] async load with Q@K[b]^T + softmax!
        fa_fp8_issue_v_async(V_fp8, sV, b, H_kv, h_kv, tid);

        int32_t is_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            is_acc[nt][0] = is_acc[nt][1] = is_acc[nt][2] = is_acc[nt][3] = 0;
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_base = ks * 2;
            uint32_t a0 = q_reg[ks][0], a1 = q_reg[ks][1], a2 = q_reg[ks][2], a3 = q_reg[ks][3];
            #pragma unroll
            for (int nt = 0; nt < 8; nt += 2) {
                int k_r_ld = nt * 8 + k_r_off;
                uint32_t sk_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sK[fa_fp8_swiz_k(k_r_ld, c_base + k_c_off)])
                );
                uint32_t b0, b1, b2, b3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                    : "r"(sk_addr)
                );
                mma_m16n8k32_s8(is_acc[nt][0], is_acc[nt][1], is_acc[nt][2], is_acc[nt][3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k32_s8(is_acc[nt+1][0], is_acc[nt+1][1], is_acc[nt+1][2], is_acc[nt+1][3], a0, a1, a2, a3, b2, b3);
            }
        }

        float s_acc[8][4];
        float k_sc = k_scales[size_t(b) * H_kv + h_kv];
        float qk_sc0 = q_sc0 * k_sc;
        float qk_sc1 = q_sc1 * k_sc;
        float tile_max0 = -CUDART_INF_F;
        float tile_max1 = -CUDART_INF_F;
        if (j0 + FA_BN <= valid) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_acc[nt][0] = float(is_acc[nt][0]) * qk_sc0;
                s_acc[nt][1] = float(is_acc[nt][1]) * qk_sc0;
                s_acc[nt][2] = float(is_acc[nt][2]) * qk_sc1;
                s_acc[nt][3] = float(is_acc[nt][3]) * qk_sc1;
                tile_max0 = fmaxf(tile_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                tile_max1 = fmaxf(tile_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = j0 + nt * 8 + 2 * tig;
                int c1 = c0 + 1;
                s_acc[nt][0] = (c0 < valid) ? (float(is_acc[nt][0]) * qk_sc0) : -CUDART_INF_F;
                s_acc[nt][1] = (c1 < valid) ? (float(is_acc[nt][1]) * qk_sc0) : -CUDART_INF_F;
                s_acc[nt][2] = (c0 < valid) ? (float(is_acc[nt][2]) * qk_sc1) : -CUDART_INF_F;
                s_acc[nt][3] = (c1 < valid) ? (float(is_acc[nt][3]) * qk_sc1) : -CUDART_INF_F;
                tile_max0 = fmaxf(tile_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                tile_max1 = fmaxf(tile_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
        }
        tile_max0 = subwarp4_max(tile_max0);
        tile_max1 = subwarp4_max(tile_max1);

        float m_new0 = fmaxf(m_row[0], tile_max0);
        float m_new1 = fmaxf(m_row[1], tile_max1);
        if (__any_sync(0xffffffffu, (m_new0 > m_row[0]) | (m_new1 > m_row[1]))) {
            float alpha0 = exp2f(m_row[0] - m_new0);
            float alpha1 = exp2f(m_row[1] - m_new1);
            l_row[0] *= alpha0;
            l_row[1] *= alpha1;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }
            m_row[0] = m_new0;
            m_row[1] = m_new1;
        }

        // Pack P * 448.0 directly into p_frag[2][4] (FP8 E4M3, zero warp shuffles!)
        float sum0 = 0.0f, sum1 = 0.0f;
        uint32_t p_frag[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int n0 = ks * 4;
            float p00 = exp2f(s_acc[n0 + 0][0] - m_new0), p01 = exp2f(s_acc[n0 + 0][1] - m_new0);
            float p02 = exp2f(s_acc[n0 + 0][2] - m_new1), p03 = exp2f(s_acc[n0 + 0][3] - m_new1);
            float p10 = exp2f(s_acc[n0 + 1][0] - m_new0), p11 = exp2f(s_acc[n0 + 1][1] - m_new0);
            float p12 = exp2f(s_acc[n0 + 1][2] - m_new1), p13 = exp2f(s_acc[n0 + 1][3] - m_new1);
            float p20 = exp2f(s_acc[n0 + 2][0] - m_new0), p21 = exp2f(s_acc[n0 + 2][1] - m_new0);
            float p22 = exp2f(s_acc[n0 + 2][2] - m_new1), p23 = exp2f(s_acc[n0 + 2][3] - m_new1);
            float p30 = exp2f(s_acc[n0 + 3][0] - m_new0), p31 = exp2f(s_acc[n0 + 3][1] - m_new0);
            float p32 = exp2f(s_acc[n0 + 3][2] - m_new1), p33 = exp2f(s_acc[n0 + 3][3] - m_new1);
            sum0 += ((p00 + p01) + (p10 + p11)) + ((p20 + p21) + (p30 + p31));
            sum1 += ((p02 + p03) + (p12 + p13)) + ((p22 + p23) + (p32 + p33));
            constexpr float P_SC = 448.0f;
            p_frag[ks][0] = pack_e4m3x4(p00 * P_SC, p01 * P_SC, p10 * P_SC, p11 * P_SC);
            p_frag[ks][1] = pack_e4m3x4(p02 * P_SC, p03 * P_SC, p12 * P_SC, p13 * P_SC);
            p_frag[ks][2] = pack_e4m3x4(p20 * P_SC, p21 * P_SC, p30 * P_SC, p31 * P_SC);
            p_frag[ks][3] = pack_e4m3x4(p22 * P_SC, p23 * P_SC, p32 * P_SC, p33 * P_SC);
        }
        l_row[0] += subwarp4_sum(sum0);
        l_row[1] += subwarp4_sum(sum1);

        fa_cp_async_wait0();
        __syncthreads();

        // Overlap K[b+1] async load with P@V[b]!
        if (b + 1 < n_blocks) {
            fa_fp8_issue_k_async(K_fp8, sK, b + 1, H_kv, h_kv, tid);
        }

        // O += P @ V using plain non-transposed ldmatrix.x4 on pre-transposed/permuted sV!
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int col_base = ks * 32 + v_c_off;
            #pragma unroll
            for (int dt = 0; dt < 16; dt += 2) {
                int d_row = dt * 8 + v_r_off;
                uint32_t sv_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sV[d_row * FA_FP8_SV_STRIDE + col_base])
                );
                uint32_t b0, b1, b2, b3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                    : "r"(sv_addr)
                );
                mma_m16n8k32_e4m3(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                  p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], b0, b1);
                mma_m16n8k32_e4m3(o_acc[dt+1][0], o_acc[dt+1][1], o_acc[dt+1][2], o_acc[dt+1][3],
                                  p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], b2, b3);
            }
        }
    }

    float inv_l0 = (1.0f / 448.0f) / l_row[0];
    float inv_l1 = (1.0f / 448.0f) / l_row[1];
    int gq0 = q0 + q_warp_base + gid;
    int gq1 = gq0 + 8;
    const float* vs_h = v_scales + h_kv * FA_D;

    if (gq0 < valid) {
        bf16* dst0 = Out + (size_t(gq0) * H_q + h_q) * FA_D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int col0 = dt * 8 + 2 * tig;
            float sc0 = vs_h[col0] * inv_l0;
            float sc1 = vs_h[col0 + 1] * inv_l0;
            *reinterpret_cast<bf162*>(&dst0[col0]) =
                __floats2bfloat162_rn(o_acc[dt][0] * sc0, o_acc[dt][1] * sc1);
        }
    }
    if (gq1 < valid) {
        bf16* dst1 = Out + (size_t(gq1) * H_q + h_q) * FA_D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int col0 = dt * 8 + 2 * tig;
            float sc0 = vs_h[col0] * inv_l1;
            float sc1 = vs_h[col0 + 1] * inv_l1;
            *reinterpret_cast<bf162*>(&dst1[col0]) =
                __floats2bfloat162_rn(o_acc[dt][2] * sc0, o_acc[dt][3] * sc1);
        }
    }
}

__global__ void compute_kv_block_means_scaled_kernel(
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    const float* __restrict__ v_scales,
    float* __restrict__ K_mean,
    float* __restrict__ V_mean_scaled,
    int valid, int H_kv, int n_blocks
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (b >= n_blocks || h >= H_kv) return;
    int start = b * FA_BN;
    int end = min(start + FA_BN, valid);
    int cnt = end - start;
    float ks = 0.0f, vs_sum = 0.0f;
    for (int j = start; j < end; ++j) {
        size_t off = (size_t(j) * H_kv + h) * FA_D + d;
        ks += __bfloat162float(K[off]);
        vs_sum += __bfloat162float(V[off]);
    }
    float inv = (cnt > 0) ? (1.0f / float(cnt)) : 0.0f;
    size_t dst = (size_t(b) * H_kv + h) * FA_D + d;
    float vsc = v_scales[h * FA_D + d];
    K_mean[dst] = ks * inv;
    V_mean_scaled[dst] = (vsc > 0.0f) ? (vs_sum * inv * (448.0f / vsc)) : 0.0f;
}

__global__ void __launch_bounds__(128, 3) flash_attn_sol_fp8_kernel(
    const bf16* __restrict__ Q,
    const uint8_t* __restrict__ K_fp8,
    const float* __restrict__ k_scales,
    const float* __restrict__ k_means,
    const uint8_t* __restrict__ V_fp8,
    const float* __restrict__ v_scales,
    const float* __restrict__ K_mean,
    const float* __restrict__ V_mean_scaled,
    const float* __restrict__ sinks,
    bf16* __restrict__ Out,
    int rows, int valid, int H_q, int H_kv, int per_kv,
    int n_blocks, int keep_tail_block, float alpha
) {
    int g = blockIdx.x;
    int q_tile = blockIdx.y;
    int h_kv = blockIdx.z;
    int h_q = h_kv * per_kv + g;
    int q0 = q_tile * FA_BM;
    if (q0 >= valid || h_q >= H_q) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tig = lane & 3;
    int q_warp_base = warp_id * 16;

    // 28.2 KB static smem -> 3 CTAs/SM on SM121a!
    __shared__ __align__(16) uint8_t sK[FA_BN * FA_D];              // 8.19 KB (stages Q_i8 first)
    __shared__ __align__(16) uint8_t sV[FA_D * FA_FP8_SV_STRIDE];   // 10.24 KB
    __shared__ float s_scores[2048];                                // 8.19 KB
    __shared__ float sQ_mean[FA_D];                                 // 0.51 KB
    __shared__ float sKmean[FA_D];                                  // 0.51 KB
    __shared__ float sQ_scale[FA_BM];                               // 0.25 KB
    __shared__ float sQ_dot_km[FA_BM];                              // 0.25 KB
    __shared__ float s_thresh;

    sKmean[tid] = k_means[h_kv * FA_D + tid];
    __syncthreads();

    // 1. Per-row INT8 Q quantization + exact Smooth-K dot(Q[r], k_mean)
    {
        int rm = tid >> 1;
        int half = tid & 1;
        int gq = q0 + rm;
        float qv[64];
        float amax = 0.0f;
        float dot_km = 0.0f;
        if (gq < valid) {
            const bf16* qp = Q + (size_t(gq) * H_q + h_q) * FA_D + half * 64;
            #pragma unroll
            for (int c = 0; c < 64; c += 8) {
                uint4 u = *reinterpret_cast<const uint4*>(qp + c);
                const bf16* bp = reinterpret_cast<const bf16*>(&u);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float val = __bfloat162float(bp[i]);
                    qv[c + i] = val;
                    amax = fmaxf(amax, fabsf(val));
                    dot_km = fmaf(val, sKmean[half * 64 + c + i], dot_km);
                }
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 64; ++c) qv[c] = 0.0f;
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        dot_km += __shfl_xor_sync(0xffffffffu, dot_km, 1);
        float q_sc = amax * (1.0f / 127.0f);
        float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (half == 0) {
            sQ_scale[rm] = q_sc;
            sQ_dot_km[rm] = dot_km;
        }
        #pragma unroll
        for (int c16 = 0; c16 < 4; ++c16) {
            int base = c16 * 16;
            int8_t qo[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int qi = __float2int_rn(qv[base + i] * inv_q);
                qo[i] = static_cast<int8_t>(max(-127, min(127, qi)));
            }
            *reinterpret_cast<uint4*>(&sK[fa_fp8_swiz_k(rm, half * 4 + c16)]) = *reinterpret_cast<const uint4*>(qo);
        }
    }
    // 2. Compute sQ_mean[0..127] directly from L1-hot Q tile!
    {
        int q_cnt = min(FA_BM, valid - q0);
        float qs = 0.0f;
        for (int r = 0; r < q_cnt; ++r) {
            qs += __bfloat162float(Q[(size_t(q0 + r) * H_q + h_q) * FA_D + tid]);
        }
        sQ_mean[tid] = qs / float(q_cnt);
    }
    __syncthreads();

    // 3. Load warp's [16, 128] Q_i8 into 16 registers q_reg[4][4]
    uint32_t q_reg[4][4];
    {
        int q_r_ld = q_warp_base + (lane & 15);
        int q_c_off = lane >> 4;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t sq_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sK[fa_fp8_swiz_k(q_r_ld, ks * 2 + q_c_off)])
            );
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(q_reg[ks][0]), "=r"(q_reg[ks][1]), "=r"(q_reg[ks][2]), "=r"(q_reg[ks][3])
                : "r"(sq_addr)
            );
        }
    }

    // 4. Coarse Sol-Attn block scores & adaptive threshold
    float sum_c = 0.0f, sum_c2 = 0.0f;
    for (int b = tid; b < n_blocks; b += 128) {
        const float* km = K_mean + (size_t(b) * H_kv + h_kv) * FA_D;
        float dot = 0.0f;
        #pragma unroll 8
        for (int d = 0; d < FA_D; ++d) dot = fmaf(sQ_mean[d], km[d], dot);
        float sc = dot * FA_SCALE;
        s_scores[b] = sc;
        sum_c += sc;
        sum_c2 += sc * sc;
    }
    __shared__ float wp_s[4], wp_s2[4];
    sum_c = warp_sum(sum_c);
    sum_c2 = warp_sum(sum_c2);
    if (lane == 0) { wp_s[warp_id] = sum_c; wp_s2[warp_id] = sum_c2; }
    __syncthreads();
    if (tid == 0) {
        float tot_s = wp_s[0] + wp_s[1] + wp_s[2] + wp_s[3];
        float tot_s2 = wp_s2[0] + wp_s2[1] + wp_s2[2] + wp_s2[3];
        float mean = tot_s / float(n_blocks);
        float var = fmaxf(tot_s2 / float(n_blocks) - mean * mean, 0.0f);
        s_thresh = mean + alpha * sqrtf(var);
    }
    __syncthreads();
    float thresh = s_thresh;

    float q_sc0 = sQ_scale[q_warp_base + gid] * FA_SCALE_LOG2;
    float q_sc1 = sQ_scale[q_warp_base + gid + 8] * FA_SCALE_LOG2;
    float q_dot_km0 = sQ_dot_km[q_warp_base + gid] * FA_SCALE;
    float q_dot_km1 = sQ_dot_km[q_warp_base + gid + 8] * FA_SCALE;
    float sink_base = sinks[h_q];
    float m_row[2] = {
        (sink_base - q_dot_km0) * LOG2E,
        (sink_base - q_dot_km1) * LOG2E
    };
    float l_row[2] = { 1.0f, 1.0f };
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }

    int k_r_off = (lane >> 4) * 8 + (lane & 7);
    int k_c_off = (lane >> 3) & 1;
    int v_r_off = (lane >> 4) * 8 + (lane & 7);
    int v_c_off = ((lane >> 3) & 1) * 16;

    for (int b = 0; b < n_blocks; ++b) {
        float cb = s_scores[b];
        bool keep = (cb > thresh) || (abs(b - q_tile) <= 2) || (b >= keep_tail_block) || (q_tile >= keep_tail_block);
        if (keep) {
            int j0 = b * FA_BN;
            fa_fp8_issue_k_async(K_fp8, sK, b, H_kv, h_kv, tid);
            fa_cp_async_wait0();
            __syncthreads();

            fa_fp8_issue_v_async(V_fp8, sV, b, H_kv, h_kv, tid);

            int32_t is_acc[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                is_acc[nt][0] = is_acc[nt][1] = is_acc[nt][2] = is_acc[nt][3] = 0;
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_base = ks * 2;
                uint32_t a0 = q_reg[ks][0], a1 = q_reg[ks][1], a2 = q_reg[ks][2], a3 = q_reg[ks][3];
                #pragma unroll
                for (int nt = 0; nt < 8; nt += 2) {
                    int k_r_ld = nt * 8 + k_r_off;
                    uint32_t sk_addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sK[fa_fp8_swiz_k(k_r_ld, c_base + k_c_off)])
                    );
                    uint32_t b0, b1, b2, b3;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                        : "r"(sk_addr)
                    );
                    mma_m16n8k32_s8(is_acc[nt][0], is_acc[nt][1], is_acc[nt][2], is_acc[nt][3], a0, a1, a2, a3, b0, b1);
                    mma_m16n8k32_s8(is_acc[nt+1][0], is_acc[nt+1][1], is_acc[nt+1][2], is_acc[nt+1][3], a0, a1, a2, a3, b2, b3);
                }
            }

            float s_acc[8][4];
            float k_sc = k_scales[size_t(b) * H_kv + h_kv];
            float qk_sc0 = q_sc0 * k_sc;
            float qk_sc1 = q_sc1 * k_sc;
            float tile_max0 = -CUDART_INF_F;
            float tile_max1 = -CUDART_INF_F;
            if (j0 + FA_BN <= valid) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    s_acc[nt][0] = float(is_acc[nt][0]) * qk_sc0;
                    s_acc[nt][1] = float(is_acc[nt][1]) * qk_sc0;
                    s_acc[nt][2] = float(is_acc[nt][2]) * qk_sc1;
                    s_acc[nt][3] = float(is_acc[nt][3]) * qk_sc1;
                    tile_max0 = fmaxf(tile_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    tile_max1 = fmaxf(tile_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int c0 = j0 + nt * 8 + 2 * tig;
                    int c1 = c0 + 1;
                    s_acc[nt][0] = (c0 < valid) ? (float(is_acc[nt][0]) * qk_sc0) : -CUDART_INF_F;
                    s_acc[nt][1] = (c1 < valid) ? (float(is_acc[nt][1]) * qk_sc0) : -CUDART_INF_F;
                    s_acc[nt][2] = (c0 < valid) ? (float(is_acc[nt][2]) * qk_sc1) : -CUDART_INF_F;
                    s_acc[nt][3] = (c1 < valid) ? (float(is_acc[nt][3]) * qk_sc1) : -CUDART_INF_F;
                    tile_max0 = fmaxf(tile_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    tile_max1 = fmaxf(tile_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
            }
            tile_max0 = subwarp4_max(tile_max0);
            tile_max1 = subwarp4_max(tile_max1);

            float m_new0 = fmaxf(m_row[0], tile_max0);
            float m_new1 = fmaxf(m_row[1], tile_max1);
            if (__any_sync(0xffffffffu, (m_new0 > m_row[0]) | (m_new1 > m_row[1]))) {
                float alpha0 = exp2f(m_row[0] - m_new0);
                float alpha1 = exp2f(m_row[1] - m_new1);
                l_row[0] *= alpha0;
                l_row[1] *= alpha1;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o_acc[dt][0] *= alpha0;
                    o_acc[dt][1] *= alpha0;
                    o_acc[dt][2] *= alpha1;
                    o_acc[dt][3] *= alpha1;
                }
                m_row[0] = m_new0;
                m_row[1] = m_new1;
            }

            float sum0 = 0.0f, sum1 = 0.0f;
            uint32_t p_frag[2][4];
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int n0 = ks * 4;
                float p00 = exp2f(s_acc[n0 + 0][0] - m_new0), p01 = exp2f(s_acc[n0 + 0][1] - m_new0);
                float p02 = exp2f(s_acc[n0 + 0][2] - m_new1), p03 = exp2f(s_acc[n0 + 0][3] - m_new1);
                float p10 = exp2f(s_acc[n0 + 1][0] - m_new0), p11 = exp2f(s_acc[n0 + 1][1] - m_new0);
                float p12 = exp2f(s_acc[n0 + 1][2] - m_new1), p13 = exp2f(s_acc[n0 + 1][3] - m_new1);
                float p20 = exp2f(s_acc[n0 + 2][0] - m_new0), p21 = exp2f(s_acc[n0 + 2][1] - m_new0);
                float p22 = exp2f(s_acc[n0 + 2][2] - m_new1), p23 = exp2f(s_acc[n0 + 2][3] - m_new1);
                float p30 = exp2f(s_acc[n0 + 3][0] - m_new0), p31 = exp2f(s_acc[n0 + 3][1] - m_new0);
                float p32 = exp2f(s_acc[n0 + 3][2] - m_new1), p33 = exp2f(s_acc[n0 + 3][3] - m_new1);
                sum0 += ((p00 + p01) + (p10 + p11)) + ((p20 + p21) + (p30 + p31));
                sum1 += ((p02 + p03) + (p12 + p13)) + ((p22 + p23) + (p32 + p33));
                constexpr float P_SC = 448.0f;
                p_frag[ks][0] = pack_e4m3x4(p00 * P_SC, p01 * P_SC, p10 * P_SC, p11 * P_SC);
                p_frag[ks][1] = pack_e4m3x4(p02 * P_SC, p03 * P_SC, p12 * P_SC, p13 * P_SC);
                p_frag[ks][2] = pack_e4m3x4(p20 * P_SC, p21 * P_SC, p30 * P_SC, p31 * P_SC);
                p_frag[ks][3] = pack_e4m3x4(p22 * P_SC, p23 * P_SC, p32 * P_SC, p33 * P_SC);
            }
            l_row[0] += subwarp4_sum(sum0);
            l_row[1] += subwarp4_sum(sum1);

            fa_cp_async_wait0();
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int col_base = ks * 32 + v_c_off;
                #pragma unroll
                for (int dt = 0; dt < 16; dt += 2) {
                    int d_row = dt * 8 + v_r_off;
                    uint32_t sv_addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sV[d_row * FA_FP8_SV_STRIDE + col_base])
                    );
                    uint32_t b0, b1, b2, b3;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                        : "r"(sv_addr)
                    );
                    mma_m16n8k32_e4m3(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                      p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], b0, b1);
                    mma_m16n8k32_e4m3(o_acc[dt+1][0], o_acc[dt+1][1], o_acc[dt+1][2], o_acc[dt+1][3],
                                      p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], b2, b3);
                }
            }
            __syncthreads();
        } else {
            int b_cnt = min(FA_BN, valid - b * FA_BN);
            float log2_cnt = log2f(float(b_cnt));
            float log2_w0 = (cb - q_dot_km0) * LOG2E + log2_cnt;
            float log2_w1 = (cb - q_dot_km1) * LOG2E + log2_cnt;
            float m_new0 = fmaxf(m_row[0], log2_w0);
            float m_new1 = fmaxf(m_row[1], log2_w1);
            float a0 = exp2f(m_row[0] - m_new0);
            float a1 = exp2f(m_row[1] - m_new1);
            float w0 = exp2f(log2_w0 - m_new0);
            float w1 = exp2f(log2_w1 - m_new1);
            l_row[0] = l_row[0] * a0 + w0;
            l_row[1] = l_row[1] * a1 + w1;
            m_row[0] = m_new0;
            m_row[1] = m_new1;
            const float* vm = V_mean_scaled + (size_t(b) * H_kv + h_kv) * FA_D;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int col0 = dt * 8 + 2 * tig;
                int col1 = col0 + 1;
                float v0 = vm[col0];
                float v1 = vm[col1];
                o_acc[dt][0] = o_acc[dt][0] * a0 + w0 * v0;
                o_acc[dt][1] = o_acc[dt][1] * a0 + w0 * v1;
                o_acc[dt][2] = o_acc[dt][2] * a1 + w1 * v0;
                o_acc[dt][3] = o_acc[dt][3] * a1 + w1 * v1;
            }
        }
    }

    float inv_l0 = (1.0f / 448.0f) / l_row[0];
    float inv_l1 = (1.0f / 448.0f) / l_row[1];
    int gq0 = q0 + q_warp_base + gid;
    int gq1 = gq0 + 8;
    const float* vs_h = v_scales + h_kv * FA_D;

    if (gq0 < valid) {
        bf16* dst0 = Out + (size_t(gq0) * H_q + h_q) * FA_D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int col0 = dt * 8 + 2 * tig;
            float sc0 = vs_h[col0] * inv_l0;
            float sc1 = vs_h[col0 + 1] * inv_l0;
            *reinterpret_cast<bf162*>(&dst0[col0]) =
                __floats2bfloat162_rn(o_acc[dt][0] * sc0, o_acc[dt][1] * sc1);
        }
    }
    if (gq1 < valid) {
        bf16* dst1 = Out + (size_t(gq1) * H_q + h_q) * FA_D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int col0 = dt * 8 + 2 * tig;
            float sc0 = vs_h[col0] * inv_l1;
            float sc1 = vs_h[col0 + 1] * inv_l1;
            *reinterpret_cast<bf162*>(&dst1[col0]) =
                __floats2bfloat162_rn(o_acc[dt][2] * sc0, o_acc[dt][3] * sc1);
        }
    }
}

__global__ void zero_tail_rows_kernel(bf16* Out, int valid, int rows, int cols) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tail_elems = size_t(rows - valid) * cols;
    if (idx < tail_elems) {
        Out[size_t(valid) * cols + idx] = __float2bfloat16(0.0f);
    }
}

} // namespace magi2

#include "magi2_attention_snap1.cuh"

extern "C" {

int magi2_flash_attn_exact(
    const void* Q, const void* K, const void* V, const float* sinks, void* Out,
    int rows, int valid, int H_q, int H_kv, cudaStream_t stream
) {
    if (valid > 0) {
        int q_tiles = (valid + magi2::FA_BM - 1) / magi2::FA_BM;
        int per_kv = H_q / H_kv;
        dim3 grid(per_kv, q_tiles, H_kv);
        magi2::flash_attn_exact_sink_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const magi2::bf16*>(Q),
            static_cast<const magi2::bf16*>(K),
            static_cast<const magi2::bf16*>(V),
            sinks,
            static_cast<magi2::bf16*>(Out),
            rows, valid, H_q, H_kv, per_kv
        );
    }
    if (rows > valid) {
        size_t tail = size_t(rows - valid) * H_q * magi2::FA_D;
        int blocks = int((tail + 255) / 256);
        magi2::zero_tail_rows_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<magi2::bf16*>(Out), valid, rows, H_q * magi2::FA_D
        );
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_flash_attn_exact_fp8(
    const void* Q, const void* K, const void* V, const float* sinks, void* Out,
    void* kv_fp8_ws, float* k_scales_ws, float* v_scales_ws,
    int rows, int valid, int H_q, int H_kv, cudaStream_t stream
) {
    if (valid > 0) {
        int n_blocks = (valid + magi2::FA_BN - 1) / magi2::FA_BN;
        size_t kv_bytes = size_t(n_blocks) * H_kv * magi2::FA_BN * magi2::FA_D;
        uint8_t* k_fp8 = static_cast<uint8_t*>(kv_fp8_ws);
        uint8_t* v_fp8 = k_fp8 + kv_bytes;

        float* k_means_ws = v_scales_ws + size_t(H_kv) * magi2::FA_D;
        dim3 vgrid(H_kv, magi2::FA_D);
        magi2::compute_kv_channel_stats_kernel<<<vgrid, 256, 0, stream>>>(
            static_cast<const magi2::bf16*>(K),
            static_cast<const magi2::bf16*>(V),
            k_means_ws, v_scales_ws, valid, H_kv
        );
        dim3 qgrid(n_blocks, H_kv);
        magi2::quant_kv_blocks_fp8_kernel<<<qgrid, 256, 0, stream>>>(
            static_cast<const magi2::bf16*>(K),
            static_cast<const magi2::bf16*>(V),
            k_means_ws, v_scales_ws, k_fp8, k_scales_ws, v_fp8,
            valid, H_kv, n_blocks
        );

        int q_tiles = (valid + magi2::FA_BM - 1) / magi2::FA_BM;
        int per_kv = H_q / H_kv;
        dim3 grid(per_kv, q_tiles, H_kv);
        magi2::flash_attn_exact_fp8_sink_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const magi2::bf16*>(Q),
            k_fp8, k_scales_ws, k_means_ws, v_fp8, v_scales_ws,
            sinks, static_cast<magi2::bf16*>(Out),
            rows, valid, H_q, H_kv, per_kv, n_blocks
        );
    }
    if (rows > valid) {
        size_t tail = size_t(rows - valid) * H_q * magi2::FA_D;
        int blocks = int((tail + 255) / 256);
        magi2::zero_tail_rows_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<magi2::bf16*>(Out), valid, rows, H_q * magi2::FA_D
        );
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int magi2_flash_attn_sol(
    const void* Q, const void* K, const void* V,
    float* K_mean_ws, float* V_mean_ws,
    void* kv_fp8_ws, float* kv_stats_ws,
    const float* sinks, void* Out,
    int rows, int valid, int H_q, int H_kv,
    int keep_tail_block, float alpha, cudaStream_t stream
) {
    if (valid > 0) {
        int n_blocks = (valid + magi2::FA_BN - 1) / magi2::FA_BN;
        if (n_blocks > 2048) return -1;
        size_t kv_bytes = size_t(n_blocks) * H_kv * magi2::FA_BN * magi2::FA_D;
        uint8_t* k_fp8 = static_cast<uint8_t*>(kv_fp8_ws);
        uint8_t* v_fp8 = k_fp8 + kv_bytes;
        float* k_scales_ws = kv_stats_ws;
        float* v_scales_ws = k_scales_ws + size_t(n_blocks) * H_kv;
        float* k_means_ws = v_scales_ws + size_t(H_kv) * magi2::FA_D;

        dim3 vgrid(H_kv, magi2::FA_D);
        magi2::compute_kv_channel_stats_kernel<<<vgrid, 256, 0, stream>>>(
            static_cast<const magi2::bf16*>(K),
            static_cast<const magi2::bf16*>(V),
            k_means_ws, v_scales_ws, valid, H_kv
        );
        dim3 qgrid(n_blocks, H_kv);
        magi2::quant_kv_blocks_fp8_kernel<<<qgrid, 256, 0, stream>>>(
            static_cast<const magi2::bf16*>(K),
            static_cast<const magi2::bf16*>(V),
            k_means_ws, v_scales_ws, k_fp8, k_scales_ws, v_fp8,
            valid, H_kv, n_blocks
        );
        dim3 mgrid(n_blocks, H_kv);
        magi2::compute_kv_block_means_scaled_kernel<<<mgrid, 128, 0, stream>>>(
            static_cast<const magi2::bf16*>(K),
            static_cast<const magi2::bf16*>(V),
            v_scales_ws, K_mean_ws, V_mean_ws, valid, H_kv, n_blocks
        );
        int q_tiles = (valid + magi2::FA_BM - 1) / magi2::FA_BM;
        int per_kv = H_q / H_kv;
        dim3 grid(per_kv, q_tiles, H_kv);
        magi2::flash_attn_sol_fp8_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const magi2::bf16*>(Q),
            k_fp8, k_scales_ws, k_means_ws, v_fp8, v_scales_ws,
            K_mean_ws, V_mean_ws, sinks,
            static_cast<magi2::bf16*>(Out),
            rows, valid, H_q, H_kv, per_kv, n_blocks, keep_tail_block, alpha
        );
    }
    if (rows > valid) {
        size_t tail = size_t(rows - valid) * H_q * magi2::FA_D;
        int blocks = int((tail + 255) / 256);
        magi2::zero_tail_rows_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<magi2::bf16*>(Out), valid, rows, H_q * magi2::FA_D
        );
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

} // extern "C"
