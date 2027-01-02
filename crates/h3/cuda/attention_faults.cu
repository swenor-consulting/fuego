// Copyright Fuego contributors. SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include "attention_fused.cuh"

// Only the Rust unit tests reference this archive member.
extern "C" int h3_attention_omit_last_key(int rows, const h3::bf16* q, const h3::bf16* k,
                                        const h3::bf16* v, h3::bf16* out) {
    return h3::fused::launch<true, false>(rows, q, k, v, out);
}

extern "C" int h3_attention_omit_last_query_tile(int rows, const h3::bf16* q, const h3::bf16* k,
                                               const h3::bf16* v, h3::bf16* out) {
    return h3::fused::launch<false, true>(rows, q, k, v, out);
}

// Observe the production sum before its BF16 store can hide the bias.
extern "C" int h3_attention_before_bf16_store(int rows, const h3::bf16* zero,
                                             const h3::bf16* v, float* out) {
    return h3::fused::launch(rows, zero, zero, v, out);
}
