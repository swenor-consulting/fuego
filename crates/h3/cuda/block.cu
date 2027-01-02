// Copyright Fuego contributors. SPDX-License-Identifier: Apache-2.0
// Block algebra follows Diffusers transformer_minimax_h3.py @
// 0fe91f0368fa636e43701120873fd4270a2e0915; see NOTICE. The operator's
// packed weights use [Q,K,V] and [gate,value].
#include <cuda_runtime.h>
#include <cuda_fp16.h>
extern "C" int fuego_cublaslt_bf16_gemm(const void*, const void*, float*, void*,
                                        int, int, int, float, cudaStream_t);
#include <cmath>
#include <new>
#include "attention.cuh"
#include "attention_fused.cuh"

namespace h3 {
constexpr int width = 5376, qkv = heads * head_dim, ff = 14336;
constexpr int affine = 3 * 6 * width, dense_time = 2688, rope = 48;
constexpr int slab = 512;
constexpr float epsilon = 1.0e-5f;

struct BlockWeights {
    const bf16 *norm1, *qkv_proj, *norm_q, *norm_k, *out_proj, *norm2, *up, *down;
    const void *mod_weight, *mod_bias;
};

struct Layout {
    int chunk;
    bf16 *q, *k, *v, *attention_out, *x, *projected, *activated, *mod, *temb;
    float* mod_acc;
    size_t bytes;
    Layout(void* base, int rows) : chunk(min(rows, slab)) {
        Scratch s{0, static_cast<char*>(base)};
        const size_t channels = size_t(padded_rows(rows)) * qkv;
        q = s.take<bf16>(channels);
        k = s.take<bf16>(channels);
        v = s.take<bf16>(channels);
        attention_out = s.take<bf16>(size_t(rows) * qkv);
        x = s.take<bf16>(size_t(chunk) * width);
        projected = s.take<bf16>(size_t(chunk) * (2 * ff)); // packed QKV or MLP
        activated = s.take<bf16>(size_t(chunk) * ff);
        mod = s.take<bf16>(2 * affine);
        temb = s.take<bf16>(2 * dense_time);
        mod_acc = s.take<float>(2 * affine);
        bytes = s.bytes;
    }
};

__device__ float silu(float x) { return x / (1.0f + expf(-x)); }

__device__ float warp_sum(float val) {
    for (int step = 16; step; step >>= 1) val += __shfl_down_sync(0xffffffff, val, step);
    return val;
}

template<int threads> __device__ float norm_scale(float local, int cols) {
    __shared__ float partial[threads / 32];
    __shared__ float inv;
    float total = warp_sum(local);
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x / 32] = total;
    __syncthreads();
    if (threadIdx.x < 32) {
        total = warp_sum(threadIdx.x < threads / 32 ? partial[threadIdx.x] : 0.0f);
        if (threadIdx.x == 0) inv = rsqrtf(total / cols + epsilon);
    }
    __syncthreads();
    return inv;
}

__global__ void norm_affine(bf16* out, const bf16* x, const bf16* weight,
                            const bf16* mod, const unsigned char* tags) {
    int r = blockIdx.x;
    x += size_t(r) * width;
    out += size_t(r) * width;
    mod += size_t(tags[r]) * 6 * width;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float value = __bfloat162float(x[i]);
        sum += value * value;
    }
    float inv = norm_scale<256>(sum, width);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        // Norm and affine stay FP32 until the next BF16 projection.
        float n = __bfloat162float(x[i]) * inv * __bfloat162float(weight[i]);
        out[i] = __float2bfloat16(n * (1.0f + __bfloat162float(mod[width + i])) +
                                __bfloat162float(mod[i]));
    }
}

__global__ void pack_qkv(bf16* q, bf16* k, bf16* v, const bf16* projected,
                         const bf16* nq, const bf16* nk, const bf16* coeff,
                         int start, int padded) {
    int local = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    int r = start + local;
    size_t offset = (size_t(head) * padded + r) * head_dim + d;
    size_t src = size_t(local) * 3 * qkv + head * head_dim + d;
    v[offset] = projected[src + 2 * qkv];
    __shared__ float normed[head_dim];
    for (int component = 0; component < 2; ++component) {
        float x = __bfloat162float(projected[src + component * qkv]);
        float inv = norm_scale<128>(x * x, head_dim);
        normed[d] = x * inv * __bfloat162float((component ? nk : nq)[d]);
        __syncthreads();
        float out = normed[d];
        if (d < 2 * rope) {
            int j = d % rope;
            const bf16* pair = coeff + (size_t(r) * rope + j) * 2;
            float c = __bfloat162float(pair[0]), s = __bfloat162float(pair[1]);
            float a = normed[j], b = normed[j + rope];
            out = d < rope ? c * a - s * b : s * a + c * b;
        }
        // Round Q and K exactly once, after normalization and RoPE.
        (component ? k : q)[offset] = __float2bfloat16(out);
        __syncthreads();
    }
}

__global__ void residual(bf16* out, const bf16* x, const bf16* delta, const bf16* gate,
                         const unsigned char* tags) {
    size_t base = size_t(blockIdx.x) * width;
    gate += size_t(tags[blockIdx.x]) * 6 * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        // A single BF16 rounding at the residual boundary.
        out[base + i] = __float2bfloat16(__bfloat162float(x[base + i]) +
                         __bfloat162float(gate[i]) * __bfloat162float(delta[base + i]));
    }
}

__global__ void swiglu(bf16* out, const bf16* packed) {
    auto in = packed + size_t(blockIdx.x) * 2 * ff;
    out += size_t(blockIdx.x) * ff;
    for (int i = threadIdx.x; i < ff; i += blockDim.x) {
        // Nonlinearity evaluated in FP32, rounded before multiplying BF16 value.
        bf16 gate = __float2bfloat16(silu(__bfloat162float(in[i])));
        out[i] = __hmul(gate, in[ff + i]);
    }
}

__global__ void activate_time(bf16* out, const bf16* in) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2 * dense_time)
        out[i] = __float2bfloat16(silu(__bfloat162float(in[i]))); // BF16 GEMM operand
}

__global__ void dense_bias(bf16* out, const float* product, const bf16* bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2 * affine)
        out[i] = __float2bfloat16(product[i] + __bfloat162float(bias[i % affine])); // round after FP32 bias addition
}

__global__ void fl2va_mod(bf16* out, const float* input, const __half* weight, const __half* bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * affine) return;
    const float* time = input + (i / affine) * 8;
    int c = i % affine;
    float value = __half2float(bias[c]);
    for (int j = 0; j < 8; ++j) value += time[j] * __half2float(weight[c * 8 + j]);
    out[i] = __float2bfloat16(value); // FL2VA stays FP32 until the coefficients are applied
}

enum class Projection { qkv, attention_out, ff_in, ff_out };

struct MergedProjection {
    const BlockWeights& weights;

    bool operator()(Projection product, int rows, const bf16* input, bf16* output) const {
        // This owns the output cast: a composed projection can instead add
        // B(Ax) to Wx before storing the BF16 result.
        switch (product) {
        case Projection::qkv: return gemm(rows, width, 3 * qkv, input, weights.qkv_proj, output);
        case Projection::attention_out: return gemm(rows, qkv, width, input, weights.out_proj, output);
        case Projection::ff_in: return gemm(rows, width, 2 * ff, input, weights.up, output);
        case Projection::ff_out: return gemm(rows, ff, width, input, weights.down, output);
        }
        return false;
    }

private:
    static bool gemm(int rows, int inner, int cols, const bf16* input, const bf16* weight, bf16* output) {
        return fuego_cublaslt_bf16_gemm(weight, input, nullptr, output, cols, inner, rows, 1.0f, nullptr);
    }
};
} // namespace h3

extern "C" size_t h3_workspace_bytes(int rows) {
    return h3::Layout(nullptr, rows).bytes;
}

extern "C" size_t h3_attention_workspace_bytes(const h3::AttentionPlan* plan) {
    return h3::AttentionScratch(nullptr, plan->shape).bytes;
}

extern "C" int h3_attention_create(h3::AttentionPlan** out, int rows, h3::AttentionKind kind) {
    const int limit = kind == h3::AttentionKind::dense_witness ? h3::witness_rows : h3::max_rows;
    if (rows < 1 || rows > limit) return CUBLAS_STATUS_INVALID_VALUE;
    auto plan = new (std::nothrow) h3::AttentionPlan(rows, kind);
    if (!plan) return CUBLAS_STATUS_ALLOC_FAILED;
    auto status = plan->init();
    if (status != CUBLAS_STATUS_SUCCESS) {
        delete plan;
        return status;
    }
    *out = plan;
    return CUBLAS_STATUS_SUCCESS;
}

extern "C" void h3_attention_destroy(h3::AttentionPlan* plan) { delete plan; }

extern "C" int h3_attention(const h3::AttentionPlan* plan, const void* q, const void* k,
                            const void* v, h3::bf16* out, void* work) {
    using namespace h3;
    AttentionScratch s(work, plan->shape);
    switch (plan->shape.kind) {
    case AttentionKind::bf16_values:
        return tiled_attention(*plan, static_cast<const bf16*>(q), static_cast<const bf16*>(k),
                               static_cast<const bf16*>(v), out, s);
    case AttentionKind::fp32_values:
        return tiled_attention(*plan, static_cast<const bf16*>(q), static_cast<const bf16*>(k),
                               static_cast<const float*>(v), out, s);
    case AttentionKind::dense_witness:
        return dense_witness(*plan, static_cast<const float*>(q), static_cast<const float*>(k),
                             static_cast<const bf16*>(v), out, s);
    }
    return CUBLAS_STATUS_INVALID_VALUE;
}

extern "C" int h3_fused_attention(int rows, const h3::bf16* q, const h3::bf16* k,
                                  const h3::bf16* v, h3::bf16* out) {
    return h3::fused::launch(rows, q, k, v, out);
}

namespace h3 {
template<typename Project>
int prepare_attention(int rows, const BlockWeights* w, int fl2va,
                      const bf16* input, const void* time, const unsigned char* tags,
                      const bf16* coeff, const Layout& s, const Project& project) {
    const int padded = padded_rows(rows);
    if (fl2va) {
        fl2va_mod<<<(2 * affine + 255) / 256, 256>>>(s.mod, static_cast<const float*>(time),
                                                     static_cast<const __half*>(w->mod_weight),
                                                     static_cast<const __half*>(w->mod_bias));
    } else {
        activate_time<<<(2 * dense_time + 255) / 256, 256>>>(s.temb, static_cast<const bf16*>(time));
        if (!fuego_cublaslt_bf16_gemm(w->mod_weight, s.temb, s.mod_acc, nullptr,
                                      affine, dense_time, 2, 1.0f, nullptr)) return -1;
        dense_bias<<<(2 * affine + 255) / 256, 256>>>(s.mod, s.mod_acc, static_cast<const bf16*>(w->mod_bias));
    }
    for (int start = 0; start < rows; start += s.chunk) {
        int count = min(rows - start, s.chunk);
        norm_affine<<<count, 256>>>(s.x, input + size_t(start) * width, w->norm1, s.mod, tags + start);
        if (!project(Projection::qkv, count, s.x, s.projected)) return -2;
        pack_qkv<<<dim3(count, heads), head_dim>>>(s.q, s.k, s.v, s.projected,
                                                  w->norm_q, w->norm_k, coeff, start, padded);
    }
    return 0;
}

template<bool poison, typename Project>
int forward(int rows, const BlockWeights* w, int fl2va,
            const bf16* input, const void* time, const unsigned char* tags,
            const bf16* coeff, bf16* output, void* work, const Project& project) {
    Layout s(work, rows);
    if (int status = prepare_attention(rows, w, fl2va, input, time, tags, coeff, s, project))
        return status;
    if constexpr (poison) {
        // 0xffff is a BF16 NaN, including when a previous run used these buffers.
        if (auto status = cudaMemsetAsync(s.attention_out, 0xff, size_t(rows) * qkv * sizeof(bf16)))
            return status;
        if (auto status = cudaMemsetAsync(output, 0xff, size_t(rows) * width * sizeof(bf16)))
            return status;
    }
    if (int status = h3_fused_attention(rows, s.q, s.k, s.v, s.attention_out)) return status;
    for (int start = 0; start < rows; start += s.chunk) {
        int count = min(rows - start, s.chunk);
        auto x = input + size_t(start) * width;
        auto out = output + size_t(start) * width;
        if (!project(Projection::attention_out, count, s.attention_out + size_t(start) * qkv, s.x)) return -3;
        residual<<<count, 256>>>(out, x, s.x, s.mod + 2 * width, tags + start);
        norm_affine<<<count, 256>>>(s.x, out, w->norm2, s.mod + 3 * width, tags + start);
        if (!project(Projection::ff_in, count, s.x, s.projected)) return -4;
        swiglu<<<count, 256>>>(s.activated, s.projected);
        if (!project(Projection::ff_out, count, s.activated, s.x)) return -5;
        residual<<<count, 256>>>(out, out, s.x, s.mod + 5 * width, tags + start);
    }
    return cudaGetLastError();
}
} // namespace h3

extern "C" int h3_forward(int rows, const h3::BlockWeights* w, int fl2va,
                          const h3::bf16* input, const void* time, const unsigned char* tags,
                          const h3::bf16* coeff, h3::bf16* output, void* work) {
    return h3::forward<false>(rows, w, fl2va, input, time, tags, coeff, output, work, h3::MergedProjection{*w});
}

extern "C" int h3_forward_checked(int rows, const h3::BlockWeights* w, int fl2va,
                                  const h3::bf16* input, const void* time, const unsigned char* tags,
                                  const h3::bf16* coeff, h3::bf16* output, void* work) {
    return h3::forward<true>(rows, w, fl2va, input, time, tags, coeff, output, work, h3::MergedProjection{*w});
}

#ifdef H3_ATTENTION_DIAGNOSTIC
extern "C" int h3_diagnostic_prepare(int rows, const h3::BlockWeights* w, int fl2va,
                                     const h3::bf16* input, const void* time, const unsigned char* tags,
                                     const h3::bf16* coeff, void* work, void** packed) {
    const h3::Layout s(work, rows);
    if (int status = h3::prepare_attention(rows, w, fl2va, input, time, tags, coeff, s, h3::MergedProjection{*w}))
        return status;
    packed[0] = s.q;
    packed[1] = s.k;
    packed[2] = s.v;
    packed[3] = s.attention_out;
    return cudaGetLastError();
}

extern "C" int h3_diagnostic_launch(int variant, int rows, const h3::bf16* q, const h3::bf16* k,
                                     const h3::bf16* v, h3::bf16* out) {
    if (variant == 1) return h3::fused::launch<true, false>(rows, q, k, v, out);
    return h3::fused::launch<false, true>(rows, q, k, v, out);
}

extern "C" int h3_diagnostic_resources(int* info) {
    return h3::fused::resources(info);
}
#endif
