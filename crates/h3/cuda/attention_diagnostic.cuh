// Copyright Fuego contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

namespace h3::diagnostic {
// Fragment layout and async staging follow magi2/cuda/magi2_attention.cu.
constexpr int tile = 64;
constexpr int threads = 128;
constexpr int cohort = 64;
static_assert(head_dim == 128);

__device__ __forceinline__ int swizzle(int row, int chunk) {
    return row * head_dim + (chunk ^ (row & 7)) * 8;
}

__device__ __forceinline__ unsigned shared_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void stage(const bf16* src, bf16* dst, int start, int valid) {
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int idx = threadIdx.x + step * threads;
        const int row = idx >> 4, chunk = idx & 15;
        const unsigned addr = shared_addr(dst + swizzle(row, chunk));
        const int r = start + row;
        if (r < valid) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                         "r"(addr), "l"(src + size_t(r) * head_dim + chunk * 8) : "memory");
        } else {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                         "r"(addr), "l"(src), "r"(0) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void arrive() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

template<bool transpose = false>
__device__ __forceinline__ void load4(unsigned (&r)[4], const bf16* s, int row, int chunk) {
    const unsigned addr = shared_addr(s + swizzle(row, chunk));
    if constexpr (transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" :
                     "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" :
                     "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
    }
}

__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};" :
                 "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) :
                 "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template<bool largest>
__device__ __forceinline__ float reduce4(float value) {
    value = combine<largest>(value, __shfl_xor_sync(0xffffffff, value, 1));
    return combine<largest>(value, __shfl_xor_sync(0xffffffff, value, 2));
}

__device__ __forceinline__ unsigned pack(float lo, float hi) {
    unsigned bits;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(hi), "f"(lo));
    return bits;
}

__device__ __forceinline__ float sum_pair(unsigned bits) {
    return __uint_as_float(bits << 16) + __uint_as_float(bits & 0xffff0000u);
}

template<bool wave_cohorts>
__global__ void __launch_bounds__(threads, 2) fused_attention(
    const bf16* q, const bf16* k, const bf16* v, bf16* out, int rows, int padded) {
    int query_tile, head;
    if constexpr (wave_cohorts) {
        // 64 neighboring query CTAs share one head, with the cohort index
        // outermost rather than draining every query of a head at once.
        const int strip = blockIdx.x / (cohort * heads);
        const int base = strip * cohort;
        const int count = min(cohort, (rows + tile - 1) / tile - base);
        const int offset = blockIdx.x % (cohort * heads);
        query_tile = base + offset % count;
        head = offset / count;
    } else {
        query_tile = blockIdx.x;
        head = blockIdx.y;
    }
    const int q0 = query_tile * tile;
    if (q0 >= rows) return;
    const size_t head_offset = size_t(head) * padded * head_dim;
    q += head_offset;
    k += head_offset;
    v += head_offset;
    const int lane = threadIdx.x & 31;
    const int warp_row = (threadIdx.x >> 5) * 16;
    const int pair = (lane & 3) * 2;

    __shared__ __align__(16) bf16 sK[tile * head_dim], sV[tile * head_dim];
    stage(q, sK, q0, rows);
    arrive();
    unsigned qreg[8][4];
    #pragma unroll
    for (int d = 0; d < 8; ++d)
        load4(qreg[d], sK, warp_row + (lane & 15), d * 2 + (lane >> 4));
    __syncthreads();
    stage(k, sK, 0, rows);

    float m[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l[2] = {0.f, 0.f};
    float o[16][4] = {};
    for (int j = 0; j < rows; j += tile) {
        arrive();
        stage(v, sV, j, rows);
        float scores[8][4] = {};
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            #pragma unroll
            for (int n = 0; n < 8; n += 2) {
                unsigned b[4];
                load4(b, sK, n * 8 + (lane >> 4) * 8 + (lane & 7), d * 2 + ((lane >> 3) & 1));
                mma(scores[n], qreg[d], b[0], b[1]);
                mma(scores[n + 1], qreg[d], b[2], b[3]);
            }
        }
        float high[2] = {-CUDART_INF_F, -CUDART_INF_F};
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = j + n * 8 + pair + (e & 1);
                float& s = scores[n][e];
                s = key < rows ? s * score_scale : -CUDART_INF_F;
                high[e >> 1] = fmaxf(high[e >> 1], s);
            }
        }
        float carry[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float next = fmaxf(m[r], reduce4<true>(high[r]));
            carry[r] = expf(m[r] - next);
            m[r] = next;
            l[r] *= carry[r];
        }
        #pragma unroll
        for (int d = 0; d < 16; ++d)
            #pragma unroll
            for (int e = 0; e < 4; ++e)
                o[d][e] *= carry[e >> 1];

        unsigned p[4][4];
        float sum[2] = {};
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int e = r * 2;
                const unsigned a = pack(expf(scores[2 * n][e] - m[r]), expf(scores[2 * n][e + 1] - m[r]));
                const unsigned b = pack(expf(scores[2 * n + 1][e] - m[r]), expf(scores[2 * n + 1][e + 1] - m[r]));
                p[n][r] = a;
                p[n][r + 2] = b;
                // The denominator sums exactly the rounded PV operands.
                sum[r] += sum_pair(a) + sum_pair(b);
            }
        }
        l[0] += reduce4<false>(sum[0]);
        l[1] += reduce4<false>(sum[1]);
        arrive();
        if (j + tile < rows) stage(k, sK, j + tile, rows);

        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            #pragma unroll
            for (int d = 0; d < 16; d += 2) {
                unsigned b[4];
                load4<true>(b, sV, n * 16 + (lane & 15), d + (lane >> 4));
                mma(o[d], p[n], b[0], b[1]);
                mma(o[d + 1], p[n], b[2], b[3]);
            }
        }
    }
    const int row0 = q0 + warp_row + (lane >> 2);
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = row0 + r * 8;
        if (row < rows) {
            bf16* dst = out + (size_t(row) * heads + head) * head_dim + pair;
            const float inv = 1.f / l[r];
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                dst[d * 8] = __float2bfloat16(o[d][r * 2] * inv);
                dst[d * 8 + 1] = __float2bfloat16(o[d][r * 2 + 1] * inv);
            }
        }
    }
}

inline int launch(int variant, int rows, int padded,
                  const bf16* q, const bf16* k, const bf16* v, bf16* out) {
    const int tiles = (rows + tile - 1) / tile;
    if (variant == 0)
        fused_attention<false><<<dim3(tiles, heads), threads>>>(q, k, v, out, rows, padded);
    else
        fused_attention<true><<<tiles * heads, threads>>>(q, k, v, out, rows, padded);
    return cudaGetLastError();
}

template<bool wave_cohorts>
int resources(int* info) {
    cudaFuncAttributes attr{};
    auto result = cudaFuncGetAttributes(&attr, fused_attention<wave_cohorts>);
    if (result != cudaSuccess) return result;
    info[0] = attr.numRegs;
    info[1] = int(attr.sharedSizeBytes);
    info[2] = int(attr.localSizeBytes);
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&info[3], fused_attention<wave_cohorts>, threads, 0);
}
} // namespace h3::diagnostic
