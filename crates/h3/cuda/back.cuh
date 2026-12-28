// Copyright Fuego contributors. SPDX-License-Identifier: Apache-2.0
namespace h3 {
constexpr int final_affine = 2 * width;
constexpr int sinusoid = 256;

__global__ void time_table(float* output, const float* t, const float* table) {
    const int level = blockIdx.x, c = threadIdx.x;
    const float coord = t[level] * 1024.0f;
    const int lo = min(static_cast<int>(coord), 1023);
    const float f = coord - lo;
    output[level * 8 + c] = __fadd_rn(__fmul_rn(1.0f - f, table[lo * 8 + c]),
                                     __fmul_rn(f, table[(lo + 1) * 8 + c]));
}

__global__ void time_activate(float* data, const float* bias, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) data[i] = silu(data[i] + bias[i % width]);
}

__global__ void time_round(bf16* out, const float* data, const float* bias, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __float2bfloat16(data[i] + bias[i % dense_time]);
}

struct TimeScratch {
    float *a, *b;
    void* gemm;
    size_t bytes;
    TimeScratch(void* work, int levels) {
        Scratch s{0, static_cast<char*>(work)};
        a = s.take<float>(levels * width);
        b = s.take<float>(levels * dense_time);
        gemm = s.take<char>(score_workspace_bytes);
        bytes = s.bytes;
    }
};

struct HeadScratch {
    float *normalized, *coeff;
    bf16 *rounded_coeff, *time;
    void* gemm;
    size_t bytes;
    HeadScratch(void* work, int rows, int levels, bool fl2va) {
        Scratch s{0, static_cast<char*>(work)};
        normalized = s.take<float>(size_t(min(rows, slab)) * width);
        coeff = s.take<float>(levels * final_affine);
        rounded_coeff = s.take<bf16>(fl2va ? 0 : levels * final_affine);
        time = s.take<bf16>(fl2va ? 0 : levels * dense_time);
        gemm = s.take<char>(score_workspace_bytes);
        bytes = s.bytes;
    }
};

__global__ void head_table(float* out, const float* t, const __half* weight,
                           const __half* bias) {
    const int level = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= final_affine) return;
    float sum = 0.0f;
    for (int j = 0; j < 8; ++j) sum += t[level * 8 + j] * __half2float(weight[c * 8 + j]);
    out[level * final_affine + c] = sum + __half2float(bias[c]);
}

__global__ void head_bias(bf16* out, const float* product, const bf16* bias, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __float2bfloat16(product[i] + __bfloat162float(bias[i % final_affine]));
}

template<typename T>
__global__ void head_norm(float* out, const bf16* input, const bf16* norm,
                          const T* coeff, const unsigned char* tags) {
    const int row = blockIdx.x;
    out += size_t(row) * width;
    input += size_t(row) * width;
    coeff += size_t(tags[row] / 3) * final_affine; // discard modality, keep timestep
    float sum = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        const float v = __bfloat162float(input[c]);
        sum += v * v;
    }
    const float inv = norm_scale<256>(sum, width);
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        const bf16 normed = __float2bfloat16(__bfloat162float(input[c]) * inv * __bfloat162float(norm[c]));
        if constexpr (sizeof(T) == sizeof(float)) {
            out[c] = __bfloat162float(normed) * (1.0f + coeff[width + c]) + coeff[c];
        } else {
            const bf16 scale = __hadd(__float2bfloat16(1.0f), coeff[width + c]);
            out[c] = __bfloat162float(__hadd(__hmul(normed, scale), coeff[c]));
        }
    }
}

struct FinalStream {
    const float* weight;
    const float* bias;
    float* output;
    int start, rows, cols;
};

__global__ void stream_bias(float* output, const float* bias, int cols) {
    output[size_t(blockIdx.x) * cols + threadIdx.x] += bias[threadIdx.x];
}

int final_stream(const FinalStream& stream, const bf16* hidden, const bf16* norm,
                 const unsigned char* tags, bool fl2va, const HeadScratch& s,
                 const ProjectHandle& handle, float* post_mod, const float* replay) {
    const int chunk = min(stream.rows, slab), tail = stream.rows % chunk;
    AttentionGemm gemm[2];
    auto init = [&](AttentionGemm& g, int n) {
        return g.init(handle.handle, handle.pref, CUDA_R_32F, true, 1,
            {width, stream.cols, width, 0}, {width, n, width, 0}, {stream.cols, n, stream.cols, 0});
    };
    auto status = init(gemm[0], chunk);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    if (tail && (status = init(gemm[1], tail)) != CUBLAS_STATUS_SUCCESS) return status;
    for (int r = 0; r < stream.rows; r += chunk) {
        const int n = min(chunk, stream.rows - r), start = stream.start + r;
        const size_t offset = size_t(r) * width;
        auto dst = stream.output + size_t(r) * stream.cols;
        const float* input;
        if (replay) {
            input = replay + offset;
        } else {
            const auto src = hidden + size_t(start) * width;
            auto* normalized = post_mod ? post_mod + offset : s.normalized;
            if (fl2va) head_norm<<<n, 256>>>(normalized, src, norm, s.coeff, tags + start);
            else head_norm<<<n, 256>>>(normalized, src, norm, s.rounded_coeff, tags + start);
            input = normalized;
        }
        status = gemm[n != chunk].multiply(handle.handle, stream.weight, input, dst, s.gemm, 1.0f, 0.0f);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        stream_bias<<<n, stream.cols>>>(dst, stream.bias, stream.cols);
    }
    return cudaGetLastError();
}
} // namespace h3

extern "C" size_t h3_time_workspace_bytes(int levels, int fl2va) {
    return fl2va ? 0 : h3::TimeScratch(nullptr, levels).bytes;
}

extern "C" int h3_encode_time(int levels, int fl2va, const float* input, const void* const* w,
                                void* out, void* work) {
    using namespace h3;
    if (fl2va) {
        time_table<<<levels, 8>>>(static_cast<float*>(out), input, static_cast<const float*>(w[0]));
        return cudaGetLastError();
    }
    TimeScratch s(work, levels);
    ProjectHandle handle;
    AttentionGemm gemm[2];
    if (auto status = handle.init(); status != CUBLAS_STATUS_SUCCESS) return status;
    const int in[] = {sinusoid, width}, cols[] = {width, dense_time};
    for (int i = 0; i < 2; ++i) {
        auto status = gemm[i].init(handle.handle, handle.pref, CUDA_R_32F, true, 1,
            {in[i], cols[i], in[i], 0}, {in[i], levels, in[i], 0}, {cols[i], levels, cols[i], 0});
        if (status != CUBLAS_STATUS_SUCCESS) return status;
    }
    auto status = gemm[0].multiply(handle.handle, w[0], input, s.a, s.gemm, 1.0f, 0.0f);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    const int hidden_count = levels * width, out_count = levels * dense_time;
    time_activate<<<(hidden_count + 255) / 256, 256>>>(s.a, static_cast<const float*>(w[1]), hidden_count);
    status = gemm[1].multiply(handle.handle, w[2], s.a, s.b, s.gemm, 1.0f, 0.0f);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    time_round<<<(out_count + 255) / 256, 256>>>(static_cast<bf16*>(out), s.b,
                                               static_cast<const float*>(w[3]), out_count);
    return cudaGetLastError();
}

extern "C" size_t h3_heads_workspace_bytes(int rows, int levels, int fl2va) {
    return h3::HeadScratch(nullptr, rows, levels, fl2va).bytes;
}

extern "C" int h3_heads(const h3::bf16* hidden, const unsigned char* tags, const void* time,
                          int levels, int fl2va, const h3::bf16* norm, const void* weight,
                          const void* bias, const h3::FinalStream* video,
                          const h3::FinalStream* audio, void* work,
                          float* post_mod_audio, const float* replay_audio) {
    using namespace h3;
    HeadScratch s(work, video ? max(video->rows, audio->rows) : audio->rows, levels, fl2va);
    if (replay_audio) {
        ProjectHandle handle;
        if (auto status = handle.init(); status != CUBLAS_STATUS_SUCCESS) return status;
        return final_stream(*audio, nullptr, nullptr, nullptr, fl2va, s, handle, nullptr, replay_audio);
    }
    if (fl2va) {
        head_table<<<dim3(levels, (final_affine + 255) / 256), 256>>>(s.coeff,
            static_cast<const float*>(time), static_cast<const __half*>(weight), static_cast<const __half*>(bias));
    } else {
        const int time_count = levels * dense_time, count = levels * final_affine;
        activate_time<<<(time_count + 255) / 256, 256>>>(s.time, static_cast<const bf16*>(time), time_count);
        if (!fuego_cublaslt_bf16_gemm(weight, s.time, s.coeff, nullptr,
                                      final_affine, dense_time, levels, 1.0f, nullptr)) return -1;
        head_bias<<<(count + 255) / 256, 256>>>(s.rounded_coeff, s.coeff, static_cast<const bf16*>(bias), count);
    }
    ProjectHandle handle;
    if (auto status = handle.init(); status != CUBLAS_STATUS_SUCCESS) return status;
    if (video) {
        if (int status = final_stream(*video, hidden, norm, tags, fl2va, s, handle, nullptr, nullptr)) return status;
    }
    return final_stream(*audio, hidden, norm, tags, fl2va, s, handle, post_mod_audio, nullptr);
}
