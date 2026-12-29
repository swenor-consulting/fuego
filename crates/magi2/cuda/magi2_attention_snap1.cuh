// Historical snap1 SDPA, using the unchanged attention constants, reductions and tail helper.
namespace magi2 {

static constexpr int FA_SNAP1_STRIDE = 136; // 128 + 8 bf16 (272B, 16B aligned)
__device__ __forceinline__ void fa_snap1_kv_tile(
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    bf16* sQ,
    bf16* sKV,
    int valid, int H_kv, int h_kv,
    int j0, int tid, int warp_id, int gid, int tig,
    float m_row[2], float l_row[2], float o_acc[16][4]
) {
    int q_warp_base = warp_id * 16;

    // 1. Load K tile [64 x 128] BF16: 128 threads x 8 uint4
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int rn = idx >> 4;
        int rd = (idx & 15) << 3;
        int gj = j0 + rn;
        bf16* dst = &sKV[rn * FA_SNAP1_STRIDE + rd];
        if (gj < valid) {
            *reinterpret_cast<uint4*>(dst) =
                *reinterpret_cast<const uint4*>(K + (size_t(gj) * H_kv + h_kv) * FA_D + rd);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    // 2. S = Q @ K^T: [16 x 64] per warp using hardware ldmatrix.x4 (Q) + ldmatrix.x2 (K)!
    float s_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    }

    int lane = tid & 31;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int dd = ks * 16;
        int q_r_ld = q_warp_base + (lane & 15);
        int q_c_ld = dd + ((lane >> 4) * 8);
        uint32_t sq_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sQ[q_r_ld * FA_SNAP1_STRIDE + q_c_ld])
        );
        uint32_t a0, a1, a2, a3;
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
            : "r"(sq_addr)
        );

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int k_r_ld = nt * 8 + (lane & 7);
            int k_c_ld = dd + (((lane >> 3) & 1) * 8);
            uint32_t sk_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sKV[k_r_ld * FA_SNAP1_STRIDE + k_c_ld])
            );
            uint32_t b0, b1;
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0), "=r"(b1)
                : "r"(sk_addr)
            );
            mma_m16n8k16_bf16(
                s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                a0, a1, a2, a3, b0, b1
            );
        }
    }

    // 3. Base-2 Online Softmax (single-cycle exp2f SFU!)
    float tile_max0 = -CUDART_INF_F;
    float tile_max1 = -CUDART_INF_F;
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
    uint32_t p_frag[4][4];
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

    // 4. Load V tile [64 x 128] into sKV
    __syncthreads();
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int rn = idx >> 4;
        int rd = (idx & 15) << 3;
        int gj = j0 + rn;
        bf16* dst = &sKV[rn * FA_SNAP1_STRIDE + rd];
        if (gj < valid) {
            *reinterpret_cast<uint4*>(dst) =
                *reinterpret_cast<const uint4*>(V + (size_t(gj) * H_kv + h_kv) * FA_D + rd);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    // 5. O += P @ V using hardware ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16!
    // Each lane 0..15 supplies pointer to row (k_base + lane) of an 8-col (16B) V tile ->
    // hardware transposes the 16x8 BF16 block directly into (b0, b1) in ONE instruction!
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int k_base = ks * 16;
        int row_ld = k_base + (lane & 15);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int col_ld = dt * 8;
            uint32_t smem_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sKV[row_ld * FA_SNAP1_STRIDE + col_ld])
            );
            uint32_t b0, b1;
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0), "=r"(b1)
                : "r"(smem_addr)
            );
            mma_m16n8k16_bf16(
                o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                b0, b1
            );
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(128, 2) flash_attn_snap1_sink_kernel(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    const float* __restrict__ sinks,
    bf16* __restrict__ Out,
    int rows, int valid, int H_q, int H_kv
) {
    int q_tile = blockIdx.x;
    int h_q = blockIdx.y;
    int q0 = q_tile * FA_BM;
    if (q0 >= valid || h_q >= H_q) return;

    int per_kv = H_q / H_kv;
    int h_kv = h_q / per_kv;

    int tid = threadIdx.x; // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tig = lane & 3;
    int q_warp_base = warp_id * 16;

    __shared__ bf16 sQ[FA_BM * FA_SNAP1_STRIDE];
    __shared__ bf16 sKV[FA_BN * FA_SNAP1_STRIDE];

    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int rm = idx >> 4;
        int rd = (idx & 15) << 3;
        int gq = q0 + rm;
        bf16* dst = &sQ[rm * FA_SNAP1_STRIDE + rd];
        if (gq < valid) {
            *reinterpret_cast<uint4*>(dst) =
                *reinterpret_cast<const uint4*>(Q + (size_t(gq) * H_q + h_q) * FA_D + rd);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    float sink_log2 = sinks[h_q] * LOG2E;
    float m_row[2] = { sink_log2, sink_log2 };
    float l_row[2] = { 1.0f, 1.0f };
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }

    for (int j0 = 0; j0 < valid; j0 += FA_BN) {
        fa_snap1_kv_tile(
            K, V, sQ, sKV, valid, H_kv, h_kv, j0,
            tid, warp_id, gid, tig, m_row, l_row, o_acc
        );
    }

    float inv_l0 = 1.0f / l_row[0];
    float inv_l1 = 1.0f / l_row[1];
    int gq0 = q0 + q_warp_base + gid;
    int gq1 = gq0 + 8;

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int col0 = dt * 8 + 2 * tig;
        int col1 = col0 + 1;
        if (gq0 < valid) {
            bf16* dst0 = Out + (size_t(gq0) * H_q + h_q) * FA_D;
            dst0[col0] = __float2bfloat16(o_acc[dt][0] * inv_l0);
            dst0[col1] = __float2bfloat16(o_acc[dt][1] * inv_l0);
        }
        if (gq1 < valid) {
            bf16* dst1 = Out + (size_t(gq1) * H_q + h_q) * FA_D;
            dst1[col0] = __float2bfloat16(o_acc[dt][2] * inv_l1);
            dst1[col1] = __float2bfloat16(o_acc[dt][3] * inv_l1);
        }
    }
}

} // namespace magi2

extern "C" int magi2_flash_attn_snap1(
    const void* Q, const void* K, const void* V, const float* sinks, void* Out,
    int rows, int valid, int H_q, int H_kv, cudaStream_t stream
) {
    if (valid > 0) {
        int q_tiles = (valid + magi2::FA_BM - 1) / magi2::FA_BM;
        dim3 grid(q_tiles, H_q);
        magi2::flash_attn_snap1_sink_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const magi2::bf16*>(Q),
            static_cast<const magi2::bf16*>(K),
            static_cast<const magi2::bf16*>(V),
            sinks,
            static_cast<magi2::bf16*>(Out),
            rows, valid, H_q, H_kv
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
