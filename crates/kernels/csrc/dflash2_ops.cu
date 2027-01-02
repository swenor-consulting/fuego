#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// 1. Concat 5 target layers [5, T, H] -> [T, 5*H]
__global__ void dflash2_concat5_kernel(
    const __nv_bfloat16* __restrict__ src, // [5, T, H]
    __nv_bfloat16* __restrict__ dst,       // [T, 5*H]
    int T, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * 5 * H;
    if (idx >= total) return;
    int t = idx / (5 * H);
    int rem = idx % (5 * H);
    int l = rem / H;
    int c = rem % H;
    dst[idx] = src[(size_t)l * T * H + (size_t)t * H + c];
}

// 2. Fast BF16 linear Y[T, M] = X[T, K] @ W[M, K]^T (arbitrary T via 16-row Y-tiles!)
__global__ void __launch_bounds__(128) bf16_gemm_kernel(
    const __nv_bfloat16* __restrict__ W, // [M, K] (K multiple of 8)
    const __nv_bfloat16* __restrict__ X, // [T, K]
    __nv_bfloat16* __restrict__ Y,       // [T, M]
    int M, int K, int T
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    int t_base = blockIdx.y * 16;
    if (m >= M || t_base >= T) return;
    int tc = min(16, T - t_base);
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    int n_vec = K >> 3; // 8 bf16 per uint4
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

    for (int v = lane; v < n_vec; v += 32) {
        uint4 wv = __ldg(&w_row[v]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wb[j]);
        for (int t = 0; t < tc; ++t) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)(t_base + t) * K) + v);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xb[j]);
                acc[t] = fmaf(wf[j].x, xf.x, acc[t]);
                acc[t] = fmaf(wf[j].y, xf.y, acc[t]);
            }
        }
    }
    for (int t = 0; t < tc; ++t) {
        float val = acc[t];
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) Y[(size_t)(t_base + t) * M + m] = __float2bfloat16(val);
    }
}

// 3. Block-local dynamic grouped depthwise conv (taps=2, group=16, block_size=16)
//    Matches hyperflare grouped_convolution.py:
//    coeff(row, c, tap) = bf16(base[(side*2 + tap)*H + c] + delta[row * DS + (side*2 + tap)*(H/16) + c/16])
//    y[row, c] = sum_{tap=0..1, row >= tap} coeff * x[row - tap, c]  (+ optional residual[row, c])
__global__ void dflash2_grouped_conv_kernel(
    const __nv_bfloat16* __restrict__ X,        // [B, H]
    const __nv_bfloat16* __restrict__ Delta,    // [B, DS] where DS = 4 * (H/16) = 1664
    const __nv_bfloat16* __restrict__ Base,     // [2, 2, H]
    const __nv_bfloat16* __restrict__ Residual, // [B, H] or nullptr
    __nv_bfloat16* __restrict__ Y,              // [B, H]
    int B, int H, int side
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) return;
    int row = idx / H;
    int c   = idx % H;
    int G   = H >> 4; // 416
    int DS  = 4 * G;  // 1664
    int cg  = c >> 4;

    float total = 0.0f;
    for (int tap = 0; tap < 2; ++tap) {
        if (row >= tap) {
            float xv = __bfloat162float(X[(row - tap) * H + c]);
            float dv = __bfloat162float(Delta[row * DS + (side * 2 + tap) * G + cg]);
            float bv = __bfloat162float(Base[(side * 2 + tap) * H + c]);
            float coeff = __bfloat162float(__float2bfloat16(bv + dv));
            float prod  = __bfloat162float(__float2bfloat16(coeff * xv));
            total = (tap == 0) ? prod : __bfloat162float(__float2bfloat16(total + prod));
        }
    }
    if (Residual) {
        total += __bfloat162float(Residual[idx]);
    }
    Y[idx] = __float2bfloat16(total);
}

// 4. Qwen3-style weighted QK RMSNorm + half-split RoPE (for DFlash2 context K or block Q/K)
//    If K_cache != nullptr, writes normed+rotated K and raw V to cache[slot_ids[t]].
__global__ void dflash2_qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ Q,          // [T, n_q * D] or nullptr (context-only mode)
    __nv_bfloat16* __restrict__ K,          // [T, n_kv * D]
    const __nv_bfloat16* __restrict__ V,    // [T, n_kv * D] or nullptr
    const __nv_bfloat16* __restrict__ W_q,  // [D] or nullptr
    const __nv_bfloat16* __restrict__ W_k,  // [D]
    __nv_bfloat16* __restrict__ K_cache,    // [max_seq, n_kv * D] or nullptr
    __nv_bfloat16* __restrict__ V_cache,    // [max_seq, n_kv * D] or nullptr
    const int* __restrict__ pos_ids,        // [T]
    const int* __restrict__ slot_ids,       // [T] or nullptr
    int T, int n_q, int n_kv, int D, float eps, float rope_theta
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (t >= T || d >= D) return;

    int is_q = (Q != nullptr && h < n_q);
    int head_idx = is_q ? h : (Q != nullptr ? (h - n_q) : h);
    __nv_bfloat16* ptr = is_q
        ? (Q + (size_t)t * (n_q * D) + head_idx * D)
        : (K + (size_t)t * (n_kv * D) + head_idx * D);
    const __nv_bfloat16* w = is_q ? W_q : W_k;

    __shared__ float s_vec[128];
    __shared__ float s_red[4];
    float v = __bfloat162float(ptr[d]);
    float sq = v * v;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    int warp = d >> 5;
    int lane = d & 31;
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_red[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();

    float norm_v = __bfloat162float(__float2bfloat16(v * s_red[0])) * __bfloat162float(w[d]);
    s_vec[d] = norm_v;
    __syncthreads();

    int half = D >> 1;
    int pair_d = (d < half) ? d : (d - half);
    float inv_freq = powf(rope_theta, -2.0f * (float)pair_d / (float)D);
    float angle = (float)pos_ids[t] * inv_freq;
    float c = cosf(angle), s = sinf(angle);
    float out_v = (d < half) ? (s_vec[d] * c - s_vec[d + half] * s) : (s_vec[d] * c + s_vec[d - half] * s);

    if (is_q) {
        ptr[d] = __float2bfloat16(out_v);
    } else {
        if (K_cache && slot_ids) {
            int slot = slot_ids[t];
            K_cache[(size_t)slot * (n_kv * D) + head_idx * D + d] = __float2bfloat16(out_v);
            if (V_cache && V) {
                V_cache[(size_t)slot * (n_kv * D) + head_idx * D + d] = V[(size_t)t * (n_kv * D) + head_idx * D + d];
            }
        } else {
            ptr[d] = __float2bfloat16(out_v);
        }
    }
}

// 5. DFlash2 Non-Causal GQA Attention over [K_ctx[win_start..ctx_len], K_blk[0..B]]
__global__ void dflash2_noncausal_gqa_kernel(
    const __nv_bfloat16* __restrict__ Q_blk,    // [B, n_q * D]
    const __nv_bfloat16* __restrict__ K_ctx,    // [max_seq, n_kv * D]
    const __nv_bfloat16* __restrict__ V_ctx,    // [max_seq, n_kv * D]
    const __nv_bfloat16* __restrict__ K_blk,    // [B, n_kv * D]
    const __nv_bfloat16* __restrict__ V_blk,    // [B, n_kv * D]
    __nv_bfloat16* __restrict__ Out,            // [B, n_q * D]
    int ctx_len, int B, int n_q, int n_kv, int D, int window, float attn_scale
) {
    int t = blockIdx.x;
    int qh = blockIdx.y;
    int d = threadIdx.x;
    if (t >= B || qh >= n_q || d >= D) return;

    int kvh = qh / (n_q / n_kv);
    float q_val = __bfloat162float(Q_blk[(size_t)t * (n_q * D) + qh * D + d]) * attn_scale;
    int win_start = (window > 0) ? max(0, ctx_len - window) : 0;

    __shared__ float s_red[4];
    float m_max = -1e30f, l_sum = 0.0f, acc = 0.0f;

    auto step_kv = [&](float k_val, float v_val) {
        float prod = q_val * k_val;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
        int warp = d >> 5, lane = d & 31;
        if (lane == 0) s_red[warp] = prod;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
            if (lane == 0) s_red[0] = tot;
        }
        __syncthreads();
        float score = s_red[0];
        float new_max = fmaxf(m_max, score);
        float alpha = expf(m_max - new_max);
        float w = expf(score - new_max);
        l_sum = l_sum * alpha + w;
        acc = acc * alpha + w * v_val;
        m_max = new_max;
    };

    for (int i = win_start; i < ctx_len; ++i) {
        step_kv(
            __bfloat162float(K_ctx[(size_t)i * (n_kv * D) + kvh * D + d]),
            __bfloat162float(V_ctx[(size_t)i * (n_kv * D) + kvh * D + d])
        );
    }
    for (int j = 0; j < B; ++j) {
        step_kv(
            __bfloat162float(K_blk[(size_t)j * (n_kv * D) + kvh * D + d]),
            __bfloat162float(V_blk[(size_t)j * (n_kv * D) + kvh * D + d])
        );
    }
    Out[(size_t)t * (n_q * D) + qh * D + d] = __float2bfloat16((l_sum > 0.0f) ? (acc / l_sum) : 0.0f);
}

// 6. Fast Top-K (K=16) shortlist per row over [B, V] FP32 logits -> out_vals[B, 16], out_ids[B, 16]
__global__ void topk16_f32_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_ids,
    int B, int V
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const float* row = logits + (size_t)b * V;
    // 16 warps (512 threads): each thread keeps its local top-2, then iterative top-1 selection 16 times across block!
    // Even simpler & exact for K=16: 16 passes of block argmax masking out already-picked indices (16 * 202k / 512 = 6k ops = ~8 us!)
    __shared__ float s_val[16];
    __shared__ uint32_t s_idx[16];
    __shared__ uint32_t picked[16];

    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f;
        uint32_t bi = 0;
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            bool skip = false;
            for (int p = 0; p < k; ++p) if ((uint32_t)i == picked[p]) { skip = true; break; }
            if (!skip) {
                float v = row[i];
                if (v > bv) { bv = v; bi = (uint32_t)i; }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        if (lane == 0) { s_val[warp] = bv; s_idx[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 16) ? s_val[lane] : -1e30f;
            uint32_t idx = (lane < 16) ? s_idx[lane] : 0u;
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFu, v, off);
                uint32_t oi = __shfl_down_sync(0xFFFFu, idx, off);
                if (ov > v) { v = ov; idx = oi; }
            }
            if (lane == 0) {
                picked[k] = idx;
                out_vals[b * 16 + k] = v;
                out_ids[b * 16 + k] = idx;
            }
        }
        __syncthreads();
    }
}

extern "C" {
void spark_launch_dflash2_concat5(const void* src, void* dst, int T, int H, cudaStream_t s) {
    int tot = T * 5 * H;
    dflash2_concat5_kernel<<<(tot + 255) / 256, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(src), reinterpret_cast<__nv_bfloat16*>(dst), T, H
    );
}
void spark_launch_bf16_gemm(const void* W, const void* X, void* Y, int M, int K, int T, cudaStream_t s) {
    dim3 grid((M + 3) / 4, (T + 15) / 16);
    bf16_gemm_kernel<<<grid, 128, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(W), reinterpret_cast<const __nv_bfloat16*>(X),
        reinterpret_cast<__nv_bfloat16*>(Y), M, K, T
    );
}
void spark_launch_dflash2_conv(const void* X, const void* Delta, const void* Base, const void* Res, void* Y, int B, int H, int side, cudaStream_t s) {
    int tot = B * H;
    dflash2_grouped_conv_kernel<<<(tot + 255) / 256, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(Delta),
        reinterpret_cast<const __nv_bfloat16*>(Base), reinterpret_cast<const __nv_bfloat16*>(Res),
        reinterpret_cast<__nv_bfloat16*>(Y), B, H, side
    );
}
void spark_launch_dflash2_qk_norm_rope(
    void* Q, void* K, const void* V, const void* W_q, const void* W_k,
    void* K_cache, void* V_cache, const int* pos_ids, const int* slot_ids,
    int T, int n_q, int n_kv, int D, float eps, float rope_theta, cudaStream_t s
) {
    int ny = (Q != nullptr) ? (n_q + n_kv) : n_kv;
    dim3 grid(T, ny);
    dflash2_qk_norm_rope_kernel<<<grid, D, 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(Q), reinterpret_cast<__nv_bfloat16*>(K),
        reinterpret_cast<const __nv_bfloat16*>(V), reinterpret_cast<const __nv_bfloat16*>(W_q),
        reinterpret_cast<const __nv_bfloat16*>(W_k), reinterpret_cast<__nv_bfloat16*>(K_cache),
        reinterpret_cast<__nv_bfloat16*>(V_cache), pos_ids, slot_ids, T, n_q, n_kv, D, eps, rope_theta
    );
}
void spark_launch_dflash2_attn(
    const void* Q_blk, const void* K_ctx, const void* V_ctx, const void* K_blk, const void* V_blk, void* Out,
    int ctx_len, int B, int n_q, int n_kv, int D, int window, float attn_scale, cudaStream_t s
) {
    dim3 grid(B, n_q);
    dflash2_noncausal_gqa_kernel<<<grid, D, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q_blk), reinterpret_cast<const __nv_bfloat16*>(K_ctx),
        reinterpret_cast<const __nv_bfloat16*>(V_ctx), reinterpret_cast<const __nv_bfloat16*>(K_blk),
        reinterpret_cast<const __nv_bfloat16*>(V_blk), reinterpret_cast<__nv_bfloat16*>(Out),
        ctx_len, B, n_q, n_kv, D, window, attn_scale
    );
}
void spark_launch_topk16_f32(const float* logits, float* out_vals, uint32_t* out_ids, int B, int V, cudaStream_t s) {
    topk16_f32_kernel<<<B, 512, 0, s>>>(logits, out_vals, out_ids, B, V);
}
}

// ---- v0.2 Fast DFlash2 kernels: graph-safe warp-tile attention + 1-pass top-2 BF16 ----
__global__ void __launch_bounds__(128) dflash2_flash_attn_dlen_kernel(
    const __nv_bfloat16* __restrict__ Q_blk,    // [B, n_q * 128]
    const __nv_bfloat16* __restrict__ K_ctx,    // [n_slots * 4096, n_kv * 128]
    const __nv_bfloat16* __restrict__ V_ctx,    // [n_slots * 4096, n_kv * 128]
    const __nv_bfloat16* __restrict__ K_blk,    // [B, n_kv * 128]
    const __nv_bfloat16* __restrict__ V_blk,    // [B, n_kv * 128]
    __nv_bfloat16* __restrict__ Out,            // [B, n_q * 128]
    const int* __restrict__ d_ctx_bounds,
    const int* __restrict__ d_slot_id,
    int B, int n_q, int n_kv, float attn_scale_log2
) {
    // DFlash2 has n_q=32, n_kv=8 -> 4 Q heads share 1 KV head -> 4 warps (128 threads) per block!
    constexpr int KV_TILE = 16;
    __shared__ __nv_bfloat16 sK[KV_TILE][128];
    __shared__ __nv_bfloat16 sV[KV_TILE][128];

    int ctx_len = d_ctx_bounds[1];
    int slot_id = *d_slot_id;
    size_t slot_base = (size_t)slot_id * 4096;
    int t = blockIdx.x;
    int kvh = blockIdx.y; // 0..n_kv-1
    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..3
    int lane = tid & 31;  // 4 dims per lane
    int qh = kvh * 4 + warp;

    float q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if (qh < n_q) {
        uint2 qv = *reinterpret_cast<const uint2*>(Q_blk + (size_t)t * (n_q * 128) + qh * 128 + lane * 4);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float2 f0 = __bfloat1622float2(qb[0]), f1 = __bfloat1622float2(qb[1]);
        q0 = f0.x * attn_scale_log2; q1 = f0.y * attn_scale_log2;
        q2 = f1.x * attn_scale_log2; q3 = f1.y * attn_scale_log2;
    }

    int win_start = d_ctx_bounds[0];
    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const size_t kv_stride = (size_t)n_kv * 128;

    auto process_tile = [&](int tile_len) {
        if (qh < n_q) {
            for (int i = 0; i < tile_len; ++i) {
                uint2 kv = *reinterpret_cast<const uint2*>(&sK[i][lane * 4]);
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
                float2 kf0 = __bfloat1622float2(kb[0]), kf1 = __bfloat1622float2(kb[1]);
                float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

                float new_max = fmaxf(m_max, dot);
                float alpha = exp2f(m_max - new_max);
                float w = exp2f(dot - new_max);
                l_sum = l_sum * alpha + w;

                uint2 vv = *reinterpret_cast<const uint2*>(&sV[i][lane * 4]);
                const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
                float2 vf0 = __bfloat1622float2(vb[0]), vf1 = __bfloat1622float2(vb[1]);
                a0 = a0 * alpha + w * vf0.x; a1 = a1 * alpha + w * vf0.y;
                a2 = a2 * alpha + w * vf1.x; a3 = a3 * alpha + w * vf1.y;
                m_max = new_max;
            }
        }
    };

    // Context KV tiles
    for (int tile_start = win_start; tile_start < ctx_len; tile_start += KV_TILE) {
        int tile_len = min(KV_TILE, ctx_len - tile_start);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = it * 128 + tid;
            int r = idx >> 4;
            int c = (idx & 15) << 3;
            if (r < tile_len) {
                size_t phys = slot_base + (size_t)((tile_start + r) & 4095);
                size_t off = phys * kv_stride + (size_t)kvh * 128 + c;
                *reinterpret_cast<uint4*>(&sK[r][c]) = __ldg(reinterpret_cast<const uint4*>(K_ctx + off));
                *reinterpret_cast<uint4*>(&sV[r][c]) = __ldg(reinterpret_cast<const uint4*>(V_ctx + off));
            }
        }
        __syncthreads();
        process_tile(tile_len);
        __syncthreads();
    }

    // Block KV tile (B <= 16)
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int idx = it * 128 + tid;
        int r = idx >> 4;
        int c = (idx & 15) << 3;
        if (r < B) {
            size_t off = (size_t)r * kv_stride + (size_t)kvh * 128 + c;
            *reinterpret_cast<uint4*>(&sK[r][c]) = __ldg(reinterpret_cast<const uint4*>(K_blk + off));
            *reinterpret_cast<uint4*>(&sV[r][c]) = __ldg(reinterpret_cast<const uint4*>(V_blk + off));
        }
    }
    __syncthreads();
    process_tile(B);

    if (qh < n_q) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        __nv_bfloat162 out_p[2] = {
            __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l),
            __floats2bfloat162_rn(a2 * inv_l, a3 * inv_l)
        };
        *reinterpret_cast<uint2*>(Out + (size_t)t * (n_q * 128) + qh * 128 + lane * 4) =
            *reinterpret_cast<const uint2*>(out_p);
    }
}

// Single-pass exact Top-2 over BF16 logits [B, V] -> softcapped FP32 top-2 vals + ids (34x less DRAM than topk16!)
__global__ void __launch_bounds__(512) top2_bf16_softcap_kernel(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ out_vals, // [B, 2]
    uint32_t* __restrict__ out_ids, // [B, 2]
    int B, int V, float mult, float cap
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const __nv_bfloat16* row = logits + (size_t)b * V;
    float v1 = -1e30f, v2 = -1e30f;
    uint32_t i1 = 0u, i2 = 0u;

    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (v > v1) {
            v2 = v1; i2 = i1;
            v1 = v;  i1 = (uint32_t)i;
        } else if (v > v2) {
            v2 = v;  i2 = (uint32_t)i;
        }
    }

    auto merge_top2 = [](float& a1, uint32_t& ia1, float& a2, uint32_t& ia2,
                         float b1, uint32_t ib1, float b2, uint32_t ib2) {
        if (b1 > a1) {
            float old1 = a1; uint32_t oldi1 = ia1;
            a1 = b1; ia1 = ib1;
            if (old1 > b2) { a2 = old1; ia2 = oldi1; } else { a2 = b2; ia2 = ib2; }
        } else if (b1 > a2) {
            a2 = b1; ia2 = ib1;
        }
    };

    for (int off = 16; off > 0; off >>= 1) {
        float ov1 = __shfl_down_sync(0xFFFFFFFFu, v1, off);
        uint32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, i1, off);
        float ov2 = __shfl_down_sync(0xFFFFFFFFu, v2, off);
        uint32_t oi2 = __shfl_down_sync(0xFFFFFFFFu, i2, off);
        merge_top2(v1, i1, v2, i2, ov1, oi1, ov2, oi2);
    }

    __shared__ float sv1[16], sv2[16];
    __shared__ uint32_t si1[16], si2[16];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) { sv1[warp] = v1; si1[warp] = i1; sv2[warp] = v2; si2[warp] = i2; }
    __syncthreads();

    if (warp == 0) {
        float tv1 = (lane < 16) ? sv1[lane] : -1e30f;
        uint32_t ti1 = (lane < 16) ? si1[lane] : 0u;
        float tv2 = (lane < 16) ? sv2[lane] : -1e30f;
        uint32_t ti2 = (lane < 16) ? si2[lane] : 0u;
        for (int off = 8; off > 0; off >>= 1) {
            float ov1 = __shfl_down_sync(0xFFFFFFFFu, tv1, off);
            uint32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, ti1, off);
            float ov2 = __shfl_down_sync(0xFFFFFFFFu, tv2, off);
            uint32_t oi2 = __shfl_down_sync(0xFFFFFFFFu, ti2, off);
            merge_top2(tv1, ti1, tv2, ti2, ov1, oi1, ov2, oi2);
        }
        if (lane == 0) {
            out_vals[b * 2 + 0] = cap * tanhf((tv1 * mult) / cap);
            out_vals[b * 2 + 1] = cap * tanhf((tv2 * mult) / cap);
            out_ids[b * 2 + 0]  = ti1;
            out_ids[b * 2 + 1]  = ti2;
        }
    }
}

extern "C" void spark_launch_dflash2_attn_dlen_slot(
    const void* q_blk, const void* k_ctx, const void* v_ctx,
    const void* k_blk, const void* v_blk, void* out,
    const int* d_ctx_bounds, const int* d_slot_id,
    int b, int n_q, int n_kv, int d, float attn_scale, cudaStream_t stream
) {
    (void)d;
    float scale_log2 = attn_scale * 1.4426950408889634f;
    dflash2_flash_attn_dlen_kernel<<<dim3(b, n_kv), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_blk),
        reinterpret_cast<const __nv_bfloat16*>(k_ctx),
        reinterpret_cast<const __nv_bfloat16*>(v_ctx),
        reinterpret_cast<const __nv_bfloat16*>(k_blk),
        reinterpret_cast<const __nv_bfloat16*>(v_blk),
        reinterpret_cast<__nv_bfloat16*>(out),
        d_ctx_bounds, d_slot_id, b, n_q, n_kv, scale_log2
    );
}

extern "C" void spark_launch_top2_bf16_softcap(
    const void* logits, float* out_vals, uint32_t* out_ids,
    int b, int v, float mult, float cap, cudaStream_t stream
) {
    top2_bf16_softcap_kernel<<<b, 512, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits),
        out_vals, out_ids, b, v, mult, cap
    );
}
