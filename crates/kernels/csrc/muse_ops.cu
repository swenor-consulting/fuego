#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float fp4_e2m1(uint32_t q) {
    uint32_t sign = (q & 8u) << 28;
    uint32_t mag  = q & 7u;
    uint32_t bits = (mag == 0u) ? 0u : (mag == 1u) ? 0x3f000000u : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22));
    return __uint_as_float(sign | bits);
}

// 1. NVFP4 Embedding Lookup (+ optional weightless RMSNorm for target model; un-normed for DFlash2!)
__global__ void nvfp4_embed_kernel(
    const uint8_t* __restrict__ W,
    const __nv_fp8_e4m3* __restrict__ S,
    float scale2,
    const uint32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int apply_rms_norm, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    uint32_t tok = token_ids[t];
    const uint8_t* W_row = W + (size_t)tok * (H >> 1);
    const __nv_fp8_e4m3* S_row = S + (size_t)tok * (H >> 4);
    __nv_bfloat16* Y_row = out + (size_t)t * H;

    extern __shared__ float smem[];
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        uint8_t b = W_row[i >> 1];
        uint32_t nib = (i & 1) ? (b >> 4) : (b & 0xFu);
        float sg = float(S_row[i >> 4]) * scale2;
        float v = fp4_e2m1(nib) * sg;
        if (apply_rms_norm) {
            sum_sq += v * v;
            Y_row[i] = __float2bfloat16(v);
        } else {
            Y_row[i] = __float2bfloat16(v);
        }
    }
    if (!apply_rms_norm) return;

    // Block reduction for sum_sq
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) smem[0] = rsqrtf(val / (float)H + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        // Re-decode exact fp32 to match PyTorch float32 norm precision
        uint8_t b = W_row[i >> 1];
        uint32_t nib = (i & 1) ? (b >> 4) : (b & 0xFu);
        float sg = float(S_row[i >> 4]) * scale2;
        float v = fp4_e2m1(nib) * sg;
        Y_row[i] = __float2bfloat16(v * inv_rms);
    }
}

// 2. RMSNorm (mode: 0=weightless, 1=standard x*w, 2=centered x*(1+w))
// Single-pass uint4 (8x BF16) register-cached fast path for H <= 8192 && (H % 8 == 0)!
__global__ void __launch_bounds__(256) rms_norm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int T, int H, float eps, int mode
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* x_row = X + (size_t)t * H;
    __nv_bfloat16* y_row = Y + (size_t)t * H;

    __shared__ float smem[32];
    if (H <= 8192 && (H & 7) == 0) {
        int n8 = H >> 3;
        float vals[4][8];
        int cnt = 0;
        float sum_sq = 0.0f;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        for (int vi = threadIdx.x; vi < n8; vi += 256) {
            uint4 u = x4[vi];
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b[j]);
                vals[cnt][2 * j]     = f.x;
                vals[cnt][2 * j + 1] = f.y;
                sum_sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sum_sq));
            }
            cnt++;
        }
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        if (lane == 0) smem[warp] = sum_sq;
        __syncthreads();
        if (warp == 0) {
            float val = (lane < 8) ? smem[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
            if (lane == 0) smem[0] = rsqrtf(val / (float)H + eps);
        }
        __syncthreads();
        float inv_rms = smem[0];
        uint4* y4 = reinterpret_cast<uint4*>(y_row);
        const uint4* w4 = W ? reinterpret_cast<const uint4*>(W) : nullptr;
        int c = 0;
        for (int vi = threadIdx.x; vi < n8; vi += 256) {
            uint4 wu = (mode != 0 && w4) ? w4[vi] : make_uint4(0, 0, 0, 0);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
            __nv_bfloat162 out[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v0 = vals[c][2 * j]     * inv_rms;
                float v1 = vals[c][2 * j + 1] * inv_rms;
                if (mode == 1) {
                    float2 wf = __bfloat1622float2(wb[j]);
                    v0 *= wf.x; v1 *= wf.y;
                } else if (mode == 2) {
                    float2 wf = __bfloat1622float2(wb[j]);
                    v0 *= (1.0f + wf.x); v1 *= (1.0f + wf.y);
                }
                out[j] = __floats2bfloat162_rn(v0, v1);
            }
            y4[vi] = *reinterpret_cast<const uint4*>(out);
            c++;
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]);
        sum_sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) smem[0] = rsqrtf(val / (float)H + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]) * inv_rms;
        if (mode == 1) v *= __bfloat162float(W[i]);
        else if (mode == 2) v *= (1.0f + __bfloat162float(W[i]));
        y_row[i] = __float2bfloat16(v);
    }
}

// 3. Residual add: dst += src
__global__ void residual_add_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

// 4. Fused QK Weightless RMSNorm + Q-scale(3.87) + optional Half-Split RoPE + KV Cache Write
// Grid: (T, num_q_heads + num_kv_heads). Block: 128 threads (1 per head_dim element!)
__global__ void qk_norm_rope_kv_write_kernel(
    __nv_bfloat16* __restrict__ Q,          // [T, n_q * D]
    const __nv_bfloat16* __restrict__ K_in, // [T, n_kv * D]
    const __nv_bfloat16* __restrict__ V_in, // [T, n_kv * D]
    __nv_bfloat16* __restrict__ K_cache,    // [max_seq, n_kv * D]
    __nv_bfloat16* __restrict__ V_cache,    // [max_seq, n_kv * D]
    const int* __restrict__ pos_ids,        // [T]
    const int* __restrict__ slot_ids,       // [T]
    int T, int n_q, int n_kv, int D,
    float qk_scale_factor, float eps, int apply_rope, float rope_theta
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // 0..D-1 (D=128)
    if (t >= T || d >= D) return;

    int is_q = (h < n_q);
    int head_idx = is_q ? h : (h - n_q);
    const __nv_bfloat16* src = is_q
        ? (Q + (size_t)t * (n_q * D) + head_idx * D)
        : (K_in + (size_t)t * (n_kv * D) + head_idx * D);

    __shared__ float s_vec[128];
    __shared__ float s_red[4];
    float v = __bfloat162float(src[d]);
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

    float norm_v = v * s_red[0];
    if (is_q) norm_v *= qk_scale_factor;
    s_vec[d] = norm_v;
    __syncthreads();

    float out_v = norm_v;
    if (apply_rope) {
        int half = D >> 1; // 64
        int pair_d = (d < half) ? d : (d - half);
        float inv_freq = powf(rope_theta, -2.0f * (float)pair_d / (float)D);
        float angle = (float)pos_ids[t] * inv_freq;
        float c = cosf(angle);
        float s = sinf(angle);
        if (d < half) {
            out_v = s_vec[d] * c - s_vec[d + half] * s;
        } else {
            out_v = s_vec[d] * c + s_vec[d - half] * s;
        }
    }

    if (is_q) {
        Q[(size_t)t * (n_q * D) + head_idx * D + d] = __float2bfloat16(out_v);
    } else {
        int slot = slot_ids[t];
        K_cache[(size_t)slot * (n_kv * D) + head_idx * D + d] = __float2bfloat16(out_v);
        V_cache[(size_t)slot * (n_kv * D) + head_idx * D + d] = V_in[(size_t)t * (n_kv * D) + head_idx * D + d];
    }
}

// 5. Exact GQA Attention (32 Q heads, 2 KV heads, D=128) + Sliding Window + 4D Tree Mask + Fused Sigmoid Gate!
// Grid: (T, n_q). Block: 128 threads (1 per head_dim, online softmax across all valid KV slots).
__global__ void gqa_tree_attention_kernel(
    const __nv_bfloat16* __restrict__ Q,         // [T, n_q * D]
    const __nv_bfloat16* __restrict__ K_cache,   // [max_seq, n_kv * D]
    const __nv_bfloat16* __restrict__ V_cache,   // [max_seq, n_kv * D]
    const __nv_bfloat16* __restrict__ Gate,      // [T, n_q * D] (nullable)
    __nv_bfloat16* __restrict__ Out,             // [T, n_q * D]
    const int* __restrict__ pos_ids,             // [T]
    const uint32_t* __restrict__ tree_mask,      // [T] bitmask over [prefix_len..prefix_len+T), nullable (causal if null)
    int prefix_len, int T, int n_q, int n_kv, int D, int sliding_window, float attn_scale
) {
    int t = blockIdx.x;
    int qh = blockIdx.y;
    int d = threadIdx.x; // 0..127
    if (t >= T || qh >= n_q || d >= D) return;

    int kvh = qh / (n_q / n_kv);
    float q_val = __bfloat162float(Q[(size_t)t * (n_q * D) + qh * D + d]) * attn_scale;
    int my_pos = pos_ids[t];
    int win_start = (sliding_window > 0) ? max(0, my_pos - sliding_window + 1) : 0;
    uint32_t tmask = tree_mask ? tree_mask[t] : 0u;

    __shared__ float s_red[4];
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    int total_kv = prefix_len + T;
    for (int kv_idx = win_start; kv_idx < total_kv; ++kv_idx) {
        // Visibility check
        if (kv_idx >= prefix_len) {
            int j = kv_idx - prefix_len;
            if (tree_mask) {
                if (((tmask >> j) & 1u) == 0u) continue;
            } else {
                if (j > t) continue;
            }
        }
        // Dot product q . k across 128 threads
        float k_val = __bfloat162float(K_cache[(size_t)kv_idx * (n_kv * D) + kvh * D + d]);
        float prod = q_val * k_val;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
        int warp = d >> 5;
        int lane = d & 31;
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
        float v_val = __bfloat162float(V_cache[(size_t)kv_idx * (n_kv * D) + kvh * D + d]);
        acc = acc * alpha + w * v_val;
        m_max = new_max;
    }

    float out_v = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    if (Gate) {
        float g = __bfloat162float(Gate[(size_t)t * (n_q * D) + qh * D + d]);
        float sig = 1.0f / (1.0f + expf(-g));
        out_v *= sig;
    }
    Out[(size_t)t * (n_q * D) + qh * D + d] = __float2bfloat16(out_v);
}

// 6. Vectorized SwiGLU: out = silu(gate) * up (8x BF16 per thread!)
__global__ void swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int N
) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx + 7 < N) {
        uint4 gv = *reinterpret_cast<const uint4*>(gate + idx);
        uint4 uv = *reinterpret_cast<const uint4*>(up + idx);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
        __nv_bfloat162 res[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 g = __bfloat1622float2(gb[j]);
            float2 u = __bfloat1622float2(ub[j]);
            float s0 = (g.x / (1.0f + expf(-g.x))) * u.x;
            float s1 = (g.y / (1.0f + expf(-g.y))) * u.y;
            res[j] = __floats2bfloat162_rn(s0, s1);
        }
        *reinterpret_cast<uint4*>(out + idx) = *reinterpret_cast<const uint4*>(res);
    } else {
        for (int i = idx; i < N; ++i) {
            float g = __bfloat162float(gate[i]);
            float u = __bfloat162float(up[i]);
            out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
        }
    }
}

// 7. Vectorized MuseGlimmer logit pre-scale + tanh softcap -> FP32 logits (8x BF16 per thread!)
__global__ void softcap_logits_kernel(
    const __nv_bfloat16* __restrict__ in_logits,
    float* __restrict__ out_f32,
    int N, float mult, float cap
) {
    float inv_cap = mult / cap;
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx + 7 < N) {
        uint4 lv = *reinterpret_cast<const uint4*>(in_logits + idx);
        const __nv_bfloat162* lb = reinterpret_cast<const __nv_bfloat162*>(&lv);
        float4 o0, o1;
        float2 f0 = __bfloat1622float2(lb[0]);
        float2 f1 = __bfloat1622float2(lb[1]);
        float2 f2 = __bfloat1622float2(lb[2]);
        float2 f3 = __bfloat1622float2(lb[3]);
        o0.x = cap * tanhf(f0.x * inv_cap); o0.y = cap * tanhf(f0.y * inv_cap);
        o0.z = cap * tanhf(f1.x * inv_cap); o0.w = cap * tanhf(f1.y * inv_cap);
        o1.x = cap * tanhf(f2.x * inv_cap); o1.y = cap * tanhf(f2.y * inv_cap);
        o1.z = cap * tanhf(f3.x * inv_cap); o1.w = cap * tanhf(f3.y * inv_cap);
        *reinterpret_cast<float4*>(out_f32 + idx)     = o0;
        *reinterpret_cast<float4*>(out_f32 + idx + 4) = o1;
    } else {
        for (int i = idx; i < N; ++i) {
            out_f32[i] = cap * tanhf(__bfloat162float(in_logits[i]) * inv_cap);
        }
    }
}

// C ABI launchers + CUDA runtime wrappers
extern "C" {

void spark_launch_nvfp4_embed(
    const uint8_t* W, const void* S, float scale2,
    const uint32_t* token_ids, void* out, int T, int H, int apply_rms_norm, float eps, cudaStream_t stream
) {
    nvfp4_embed_kernel<<<T, 256, 32 * sizeof(float), stream>>>(
        W, reinterpret_cast<const __nv_fp8_e4m3*>(S), scale2, token_ids,
        reinterpret_cast<__nv_bfloat16*>(out), T, H, apply_rms_norm, eps
    );
}

void spark_launch_rms_norm(
    const void* X, const void* W, void* Y, int T, int H, float eps, int mode, cudaStream_t stream
) {
    rms_norm_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X),
        reinterpret_cast<const __nv_bfloat16*>(W),
        reinterpret_cast<__nv_bfloat16*>(Y),
        T, H, eps, mode
    );
}

void spark_launch_residual_add(void* dst, const void* src, int N, cudaStream_t stream) {
    residual_add_kernel<<<(N + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(dst),
        reinterpret_cast<const __nv_bfloat16*>(src), N
    );
}

void spark_launch_qk_norm_rope_kv_write(
    void* Q, const void* K_in, const void* V_in,
    void* K_cache, void* V_cache,
    const int* pos_ids, const int* slot_ids,
    int T, int n_q, int n_kv, int D,
    float qk_scale_factor, float eps, int apply_rope, float rope_theta, cudaStream_t stream
) {
    dim3 grid(T, n_q + n_kv);
    qk_norm_rope_kv_write_kernel<<<grid, D, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(K_in),
        reinterpret_cast<const __nv_bfloat16*>(V_in),
        reinterpret_cast<__nv_bfloat16*>(K_cache),
        reinterpret_cast<__nv_bfloat16*>(V_cache),
        pos_ids, slot_ids, T, n_q, n_kv, D,
        qk_scale_factor, eps, apply_rope, rope_theta
    );
}

void spark_launch_gqa_attention(
    const void* Q, const void* K_cache, const void* V_cache, const void* Gate, void* Out,
    const int* pos_ids, const uint32_t* tree_mask,
    int prefix_len, int T, int n_q, int n_kv, int D, int sliding_window, float attn_scale, cudaStream_t stream
) {
    dim3 grid(T, n_q);
    gqa_tree_attention_kernel<<<grid, D, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(K_cache),
        reinterpret_cast<const __nv_bfloat16*>(V_cache),
        reinterpret_cast<const __nv_bfloat16*>(Gate),
        reinterpret_cast<__nv_bfloat16*>(Out),
        pos_ids, tree_mask, prefix_len, T, n_q, n_kv, D, sliding_window, attn_scale
    );
}

void spark_launch_swiglu(const void* gate, const void* up, void* out, int N, cudaStream_t stream) {
    swiglu_kernel<<<(N + 2047) / 2048, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate),
        reinterpret_cast<const __nv_bfloat16*>(up),
        reinterpret_cast<__nv_bfloat16*>(out), N
    );
}

void spark_launch_softcap_logits(const void* in_logits, float* out_f32, int N, float mult, float cap, cudaStream_t stream) {
    softcap_logits_kernel<<<(N + 2047) / 2048, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(in_logits), out_f32, N, mult, cap
    );
}

int spark_cuda_malloc(void** ptr, size_t bytes) { return (int)cudaMalloc(ptr, bytes); }
int spark_cuda_free(void* ptr) { return (int)cudaFree(ptr); }
int spark_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) { return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice); }
int spark_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) { return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost); }
int spark_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes) { return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice); }
int spark_cuda_memset(void* dst, int val, size_t bytes) { return (int)cudaMemset(dst, val, bytes); }
int spark_cuda_sync(void) { return (int)cudaDeviceSynchronize(); }
int spark_cuda_stream_create(void** stream) { return (int)cudaStreamCreate(reinterpret_cast<cudaStream_t*>(stream)); }
int spark_cuda_stream_sync(void* stream) { return (int)cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)); }
int spark_cuda_event_create(void** ev) {
    return (int)cudaEventCreateWithFlags(reinterpret_cast<cudaEvent_t*>(ev), cudaEventDisableTiming);
}
int spark_cuda_event_destroy(void* ev) {
    return (int)cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ev));
}
int spark_cuda_event_record(void* ev, void* stream) {
    return (int)cudaEventRecord(reinterpret_cast<cudaEvent_t>(ev), reinterpret_cast<cudaStream_t>(stream));
}
int spark_cuda_stream_wait_event(void* stream, void* ev) {
    return (int)cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream), reinterpret_cast<cudaEvent_t>(ev), 0);
}
int spark_cuda_graph_begin(void* stream) {
    return (int)cudaStreamBeginCapture(reinterpret_cast<cudaStream_t>(stream), cudaStreamCaptureModeGlobal);
}
int spark_cuda_graph_end_instantiate(void* stream, void** out_exec) {
    cudaGraph_t g = nullptr;
    cudaError_t e = cudaStreamEndCapture(reinterpret_cast<cudaStream_t>(stream), &g);
    if (e != cudaSuccess) return (int)e;
    cudaGraphExec_t exec = nullptr;
    e = cudaGraphInstantiate(&exec, g, 0);
    cudaGraphDestroy(g);
    *out_exec = reinterpret_cast<void*>(exec);
    return (int)e;
}
int spark_cuda_graph_launch(void* exec, void* stream) {
    return (int)cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec), reinterpret_cast<cudaStream_t>(stream));
}
int spark_cuda_graph_destroy(void* exec) {
    return (int)cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec));
}

} // extern "C"

// Graph-friendly GQA attention reading prefix_len from device memory (*d_prefix_len)
__global__ void gqa_tree_attention_dlen_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const __nv_bfloat16* __restrict__ Gate,
    __nv_bfloat16* __restrict__ Out,
    const int* __restrict__ pos_ids,
    const uint32_t* __restrict__ tree_mask,
    const int* __restrict__ d_prefix_len,
    int T, int n_q, int n_kv, int D, int sliding_window, float attn_scale
) {
    int prefix_len = *d_prefix_len;
    int t = blockIdx.x;
    int qh = blockIdx.y;
    int d = threadIdx.x;
    if (t >= T || qh >= n_q || d >= D) return;

    int kvh = qh / (n_q / n_kv);
    float q_val = __bfloat162float(Q[(size_t)t * (n_q * D) + qh * D + d]) * attn_scale;
    int my_pos = pos_ids[t];
    int win_start = (sliding_window > 0) ? max(0, my_pos - sliding_window + 1) : 0;
    uint32_t tmask = tree_mask ? tree_mask[t] : 0u;

    __shared__ float s_red[4];
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    int total_kv = prefix_len + T;
    for (int kv_idx = win_start; kv_idx < total_kv; ++kv_idx) {
        if (kv_idx >= prefix_len) {
            int j = kv_idx - prefix_len;
            if (tree_mask) {
                if (((tmask >> j) & 1u) == 0u) continue;
            } else {
                if (j > t) continue;
            }
        }
        float k_val = __bfloat162float(K_cache[(size_t)kv_idx * (n_kv * D) + kvh * D + d]);
        float prod = q_val * k_val;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
        int warp = d >> 5;
        int lane = d & 31;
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
        float v_val = __bfloat162float(V_cache[(size_t)kv_idx * (n_kv * D) + kvh * D + d]);
        acc = acc * alpha + w * v_val;
        m_max = new_max;
    }

    float out_v = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    if (Gate) {
        float g = __bfloat162float(Gate[(size_t)t * (n_q * D) + qh * D + d]);
        out_v *= 1.0f / (1.0f + expf(-g));
    }
    Out[(size_t)t * (n_q * D) + qh * D + d] = __float2bfloat16(out_v);
}

// Fast GPU argmax over vocab_size floats -> single uint32_t token ID per row (T rows)
__global__ void argmax_f32_kernel(const float* __restrict__ logits, uint32_t* __restrict__ out_ids, int T, int V) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* row = logits + (size_t)t * V;
    float best_v = -1e30f;
    uint32_t best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = (uint32_t)i; }
    }
    __shared__ float s_val[32];
    __shared__ uint32_t s_idx[32];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_val[lane] : -1e30f;
        uint32_t idx = (lane < (blockDim.x >> 5)) ? s_idx[lane] : 0u;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (lane == 0) out_ids[t] = idx;
    }
}

extern "C" void spark_launch_gqa_attention_dlen(
    const void* Q, const void* K_cache, const void* V_cache, const void* Gate, void* Out,
    const int* pos_ids, const uint32_t* tree_mask, const int* d_prefix_len,
    int T, int n_q, int n_kv, int D, int sliding_window, float attn_scale, cudaStream_t stream
) {
    dim3 grid(T, n_q);
    gqa_tree_attention_dlen_kernel<<<grid, D, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(K_cache),
        reinterpret_cast<const __nv_bfloat16*>(V_cache),
        reinterpret_cast<const __nv_bfloat16*>(Gate),
        reinterpret_cast<__nv_bfloat16*>(Out),
        pos_ids, tree_mask, d_prefix_len, T, n_q, n_kv, D, sliding_window, attn_scale
    );
}

extern "C" void spark_launch_argmax_f32(const float* logits, uint32_t* out_ids, int T, int V, cudaStream_t stream) {
    argmax_f32_kernel<<<T, 512, 0, stream>>>(logits, out_ids, T, V);
}

extern "C" int spark_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream));
}
extern "C" int spark_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, reinterpret_cast<cudaStream_t>(stream));
}
extern "C" int spark_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(stream));
}

// In-place BF16 elementwise add: dst[i] += peer[i] (used for zero-copy UMA TP AllReduce)
__global__ void add_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ peer, int n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx + 1 < n) {
        __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(dst + idx);
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(peer + idx);
        float2 fa = __bfloat1622float2(a);
        float2 fb = __bfloat1622float2(b);
        *reinterpret_cast<__nv_bfloat162*>(dst + idx) = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
    } else if (idx < n) {
        dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + __bfloat162float(peer[idx]));
    }
}

// Argmax returning both best_val and global best_id (id_offset + local_idx) for TP-sharded LM head
__global__ void argmax_val_f32_kernel(
    const float* __restrict__ logits, uint32_t* __restrict__ out_ids, float* __restrict__ out_vals,
    int T, int V, int id_offset
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* row = logits + (size_t)t * V;
    float best_v = -1e30f;
    uint32_t best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = (uint32_t)(i + id_offset); }
    }
    __shared__ float s_val[32];
    __shared__ uint32_t s_idx[32];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_val[lane] : -1e30f;
        uint32_t idx = (lane < (blockDim.x >> 5)) ? s_idx[lane] : 0u;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (lane == 0) { out_ids[t] = idx; out_vals[t] = v; }
    }
}

extern "C" void spark_launch_add_bf16(void* dst, const void* peer, int n, cudaStream_t stream) {
    int pairs = (n + 1) / 2;
    int threads = 256;
    int blocks = (pairs + threads - 1) / threads;
    add_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(dst),
        reinterpret_cast<const __nv_bfloat16*>(peer),
        n
    );
}

extern "C" void spark_launch_argmax_val_f32(
    const float* logits, uint32_t* out_ids, float* out_vals, int T, int V, int id_offset, cudaStream_t stream
) {
    argmax_val_f32_kernel<<<T, 512, 0, stream>>>(logits, out_ids, out_vals, T, V, id_offset);
}

extern "C" int spark_cuda_host_register(void* ptr, size_t bytes) {
    return (int)cudaHostRegister(ptr, bytes, cudaHostRegisterMapped);
}

extern "C" int spark_cuda_host_unregister(void* ptr) {
    return (int)cudaHostUnregister(ptr);
}

extern "C" void* spark_cuda_host_alloc_mapped(size_t bytes) {
    void* ptr = nullptr;
    if (cudaHostAlloc(&ptr, bytes, cudaHostAllocMapped) != cudaSuccess) return nullptr;
    return ptr;
}

extern "C" int spark_cuda_host_free(void* ptr) {
    return (int)cudaFreeHost(ptr);
}

extern "C" void* spark_cuda_host_get_dev_ptr(void* host_ptr) {
    void* dev_ptr = nullptr;
    if (cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0) != cudaSuccess) return host_ptr;
    return dev_ptr;
}

extern "C" int spark_cuda_stream_query(void* stream) {
    return (int)cudaStreamQuery(reinterpret_cast<cudaStream_t>(stream));
}

// ---- v0.2 Flash-GQA Split-KV (D=128, 8 warps/block = 8 Q heads, KV_TILE=16, exp2f, splits=4) ----
static float* g_fgqa_out = nullptr;
static float* g_fgqa_m   = nullptr;
static float* g_fgqa_l   = nullptr;

static void ensure_fgqa_workspace() {
    if (!g_fgqa_out) {
        // Supports up to T=32, n_q=32, splits=4
        cudaMalloc(&g_fgqa_out, (size_t)4 * 32 * 32 * 128 * sizeof(float));
        cudaMalloc(&g_fgqa_m,   (size_t)4 * 32 * 32 * sizeof(float));
        cudaMalloc(&g_fgqa_l,   (size_t)4 * 32 * 32 * sizeof(float));
    }
}

__global__ void __launch_bounds__(256) flash_gqa_splitkv_dlen_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    float* __restrict__ P_out, float* __restrict__ P_m, float* __restrict__ P_l,
    const int* __restrict__ pos_ids, const uint32_t* __restrict__ tree_mask, const int* __restrict__ d_prefix_len,
    int T, int n_q, int n_kv, int sliding_window, float attn_scale_log2, int n_splits
) {
    constexpr int KV_TILE = 16;
    __shared__ __nv_bfloat16 sK[KV_TILE][128];
    __shared__ __nv_bfloat16 sV[KV_TILE][128];

    int prefix_len = *d_prefix_len;
    int t = blockIdx.x;
    int q_grp = blockIdx.y;
    int sp = blockIdx.z;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int qh = q_grp * 8 + warp;
    int kvh = qh / (n_q / n_kv);

    int my_pos = pos_ids[t];
    int win_start = (sliding_window > 0) ? max(0, my_pos - sliding_window + 1) : 0;
    int total_kv = prefix_len + T;
    int kv_span = total_kv - win_start;
    int chunk = (kv_span + n_splits - 1) / n_splits;
    int sp_start = win_start + sp * chunk;
    int sp_end = min(total_kv, sp_start + chunk);
    uint32_t tmask = tree_mask ? tree_mask[t] : 0u;

    float q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if (qh < n_q) {
        uint2 qv = *reinterpret_cast<const uint2*>(Q + (size_t)t * (n_q * 128) + qh * 128 + lane * 4);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float2 f0 = __bfloat1622float2(qb[0]), f1 = __bfloat1622float2(qb[1]);
        q0 = f0.x * attn_scale_log2; q1 = f0.y * attn_scale_log2;
        q2 = f1.x * attn_scale_log2; q3 = f1.y * attn_scale_log2;
    }

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const size_t kv_stride = (size_t)n_kv * 128;

    for (int tile_start = sp_start; tile_start < sp_end; tile_start += KV_TILE) {
        int tile_len = min(KV_TILE, sp_end - tile_start);
        int r = tid >> 4;
        int c = (tid & 15) << 3;
        if (r < tile_len) {
            size_t off = (size_t)(tile_start + r) * kv_stride + (size_t)kvh * 128 + c;
            *reinterpret_cast<uint4*>(&sK[r][c]) = __ldg(reinterpret_cast<const uint4*>(K_cache + off));
            *reinterpret_cast<uint4*>(&sV[r][c]) = __ldg(reinterpret_cast<const uint4*>(V_cache + off));
        }
        __syncthreads();

        if (qh < n_q) {
            for (int i = 0; i < tile_len; ++i) {
                int kv_idx = tile_start + i;
                if (kv_idx >= prefix_len) {
                    int j = kv_idx - prefix_len;
                    if (tree_mask) { if (((tmask >> j) & 1u) == 0u) continue; }
                    else { if (j > t) continue; }
                }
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
        __syncthreads();
    }

    if (qh < n_q) {
        size_t base = (size_t)sp * T * n_q + (size_t)t * n_q + qh;
        if (lane == 0) { P_m[base] = m_max; P_l[base] = l_sum; }
        float* po = P_out + base * 128 + lane * 4;
        po[0] = a0; po[1] = a1; po[2] = a2; po[3] = a3;
    }
}

__global__ void flash_gqa_merge_dlen_kernel(
    const float* __restrict__ P_out, const float* __restrict__ P_m, const float* __restrict__ P_l,
    const __nv_bfloat16* __restrict__ Gate, __nv_bfloat16* __restrict__ Out,
    int T, int n_q, int n_splits
) {
    int t = blockIdx.x, qh = blockIdx.y, d = threadIdx.x;
    float m_tot = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        m_tot = fmaxf(m_tot, P_m[(size_t)s * T * n_q + (size_t)t * n_q + qh]);
    }
    float l_tot = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        size_t b = (size_t)s * T * n_q + (size_t)t * n_q + qh;
        float ls = P_l[b];
        if (ls > 0.0f) {
            float sc = exp2f(P_m[b] - m_tot);
            l_tot += ls * sc;
            acc += P_out[b * 128 + d] * sc;
        }
    }
    float out_v = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
    if (Gate) {
        float g = __bfloat162float(Gate[(size_t)t * (n_q * 128) + qh * 128 + d]);
        out_v *= 1.0f / (1.0f + expf(-g));
    }
    Out[(size_t)t * (n_q * 128) + qh * 128 + d] = __float2bfloat16(out_v);
}

extern "C" void spark_launch_flash_gqa_dlen(
    const void* Q, const void* K_cache, const void* V_cache, const void* Gate, void* Out,
    const int* pos_ids, const uint32_t* tree_mask, const int* d_prefix_len,
    int T, int n_q, int n_kv, int D, int sliding_window, float attn_scale, cudaStream_t stream
) {
    // Use Flash-GQA Split-KV when D==128, T<=32, n_q%8==0, and (n_q/n_kv)>=8 (exact for TP1/TP2/TP3/TP4!)
    if (D == 128 && T <= 32 && (n_q % 8) == 0 && (n_q / n_kv) >= 8) {
        ensure_fgqa_workspace();
        int sp = 4;
        float scale_log2 = attn_scale * 1.4426950408889634f;
        flash_gqa_splitkv_dlen_kernel<<<dim3(T, n_q / 8, sp), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q),
            reinterpret_cast<const __nv_bfloat16*>(K_cache),
            reinterpret_cast<const __nv_bfloat16*>(V_cache),
            g_fgqa_out, g_fgqa_m, g_fgqa_l,
            pos_ids, tree_mask, d_prefix_len, T, n_q, n_kv, sliding_window, scale_log2, sp
        );
        flash_gqa_merge_dlen_kernel<<<dim3(T, n_q), 128, 0, stream>>>(
            g_fgqa_out, g_fgqa_m, g_fgqa_l,
            reinterpret_cast<const __nv_bfloat16*>(Gate),
            reinterpret_cast<__nv_bfloat16*>(Out),
            T, n_q, sp
        );
    } else {
        spark_launch_gqa_attention_dlen(Q, K_cache, V_cache, Gate, Out, pos_ids, tree_mask, d_prefix_len,
                                        T, n_q, n_kv, D, sliding_window, attn_scale, stream);
    }
}
