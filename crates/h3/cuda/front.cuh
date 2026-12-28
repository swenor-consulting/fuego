// Copyright Fuego contributors. SPDX-License-Identifier: Apache-2.0
// Included by block.cu; the refiner shares the stack's projection kernels.
namespace h3 {
struct ProjectScratch {
    float* accumulator;
    void* gemm;
    size_t bytes;
    ProjectScratch(void* work, int rows) {
        Scratch s{0, static_cast<char*>(work)};
        accumulator = s.take<float>(size_t(min(rows, slab)) * width);
        gemm = s.take<char>(score_workspace_bytes);
        bytes = s.bytes;
    }
};

struct ProjectHandle {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    ~ProjectHandle() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (handle) cublasLtDestroy(handle);
    }
    cublasStatus_t init() {
        auto status = cublasLtCreate(&handle);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        status = cublasLtMatmulPreferenceCreate(&pref);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        const uint64_t bytes = score_workspace_bytes;
        return cublasLtMatmulPreferenceSetAttribute(pref,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes));
    }
};

template<typename T> __device__ float as_float(T x) { return x; }
template<> __device__ float as_float(bf16 x) { return __bfloat162float(x); }

template<typename T>
__global__ void finish_project(bf16* out, const float* product, const T* bias) {
    size_t start = size_t(blockIdx.x) * width;
    for (int c = threadIdx.x; c < width; c += blockDim.x)
        out[start + c] = __float2bfloat16(product[start + c] + as_float(bias[c]));
}
} // namespace h3

extern "C" size_t h3_project_workspace_bytes(int rows) {
    return h3::ProjectScratch(nullptr, rows).bytes;
}

extern "C" int h3_project_rows(int rows, int inner, int text, const void* input,
                                 const void* weight, const void* bias, h3::bf16* output,
                                 void* work) {
    using namespace h3;
    ProjectScratch s(work, rows);
    ProjectHandle handle;
    AttentionGemm gemm[2];
    if (auto status = handle.init(); status != CUBLAS_STATUS_SUCCESS) return status;
    const int chunk = min(rows, slab), tail = rows % chunk;
    const cudaDataType_t dtype = text ? CUDA_R_16BF : CUDA_R_32F;
    auto init = [&](AttentionGemm& g, int n) {
        // Output rows are column-major W^T X, one contiguous width-vector per token.
        return g.init(handle.handle, handle.pref, dtype, true, 1,
            {inner, width, inner, 0}, {inner, n, inner, 0}, {width, n, width, 0});
    };
    if (auto status = init(gemm[0], chunk); status != CUBLAS_STATUS_SUCCESS) return status;
    if (tail) {
        if (auto status = init(gemm[1], tail); status != CUBLAS_STATUS_SUCCESS) return status;
    }
    const int scalar_bytes = text ? sizeof(bf16) : sizeof(float);
    for (int start = 0; start < rows; start += chunk) {
        const int n = min(chunk, rows - start);
        const auto src = static_cast<const char*>(input) + size_t(start) * inner * scalar_bytes;
        auto dst = output + size_t(start) * width;
        auto status = gemm[n != chunk].multiply(handle.handle, weight, src, s.accumulator, s.gemm, 1.0f, 0.0f);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        if (text) finish_project<<<n, 256>>>(dst, s.accumulator, static_cast<const bf16*>(bias));
        else finish_project<<<n, 256>>>(dst, s.accumulator, static_cast<const float*>(bias));
    }
    return cudaGetLastError();
}

extern "C" int h3_refine_text(const h3::AttentionPlan* plan, const h3::BlockWeights* refiner,
                                 const h3::bf16* final_norm, h3::bf16* text, void* work) {
    using namespace h3;
    const auto& a = plan->shape;
    Layout s(work, a, 0);
    for (int ordinal = 0; ordinal < 2; ++ordinal) {
        const BlockWeights& w = refiner[ordinal];
        const MergedProjection project{w};
        for (int start = 0; start < a.rows; start += s.chunk) {
            int n = min(s.chunk, a.rows - start);
            norm_affine<false><<<n, 256>>>(s.x, text + size_t(start) * width, w.norm1, nullptr, nullptr);
            if (!project(Projection::qkv, n, s.x, s.projected)) return -2;
            pack_qkv<false><<<dim3(n, heads), head_dim>>>(s.q, s.k, s.v, s.projected,
                w.norm_q, w.norm_k, nullptr, start, a.padded);
        }
        if (int status = tiled_attention(*plan, s.q, s.k, s.v, s.attention_out,
                                         AttentionScratch(s.attention_work, a))) return status;
        for (int start = 0; start < a.rows; start += s.chunk) {
            int n = min(s.chunk, a.rows - start);
            auto x = text + size_t(start) * width;
            if (!project(Projection::attention_out, n, s.attention_out + size_t(start) * qkv, s.x)) return -3;
            residual<false><<<n, 256>>>(x, x, s.x, nullptr, nullptr);
            norm_affine<false><<<n, 256>>>(s.x, x, w.norm2, nullptr, nullptr);
            if (!project(Projection::ff_in, n, s.x, s.projected)) return -4;
            swiglu<<<n, 256>>>(s.activated, s.projected);
            if (!project(Projection::ff_out, n, s.activated, s.x)) return -5;
            residual<false><<<n, 256>>>(x, x, s.x, nullptr, nullptr);
        }
    }
    norm_affine<false><<<a.rows, 256>>>(text, text, final_norm, nullptr, nullptr);
    return cudaGetLastError();
}
