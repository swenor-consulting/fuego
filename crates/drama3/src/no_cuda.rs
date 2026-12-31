//! Stand-ins for the kernels in a build without CUDA (FUEGO_SKIP_CUDA=1), which is for types and pure logic only.
//! A test program names every kernel that its code could reach, and on x86_64 it does not start while one is missing.
//! A call ends the program. If a name is missing here, the tests without CUDA stop with "symbol lookup error".

macro_rules! missing {
    ($($name:ident)*) => { $(
        #[no_mangle]
        #[allow(non_snake_case)]
        extern "C" fn $name() {
            panic!(concat!(stringify!($name), ": this build has no CUDA"));
        }
    )* };
}

// The CUDA runtime and `fuego-kernels`.
missing! {
    spark_cuda_init_spin cudaGetLastError fuego_launch_ds_bf16_linear
    spark_cuda_malloc spark_cuda_free spark_cuda_memset spark_cuda_sync spark_cuda_stream_create spark_cuda_stream_sync
    spark_cuda_memcpy_h2d spark_cuda_memcpy_d2h spark_cuda_memcpy_d2d_async
    spark_cuda_graph_begin spark_cuda_graph_end_instantiate spark_cuda_graph_launch spark_cuda_graph_destroy
    spark_launch_rms_norm spark_launch_residual_add spark_launch_swiglu
}

// drama3_kernels.cu
missing! {
    fuego_launch_d3_embed fuego_launch_d3_shared_input fuego_launch_d3_tower_embed fuego_launch_d3_tower_input
    fuego_launch_d3_concat fuego_launch_d3_conv fuego_launch_d3_gdn fuego_launch_d3_gated_norm
    fuego_launch_d3_qk_norm_rope fuego_launch_d3_attention
    fuego_launch_d3_experts fuego_launch_d3_expert_sum fuego_launch_d3_experts_row fuego_launch_d3_row
    fuego_launch_d3_sample fuego_d3_stream_close
}

// drama3_codec.cu and drama3_encoder.cu
missing! {
    fuego_codec_open fuego_codec_close fuego_codec_gemm fuego_codec_conv fuego_codec_tail fuego_codec_to_half
    fuego_codec_to_float fuego_codec_embed fuego_codec_add_bias fuego_codec_gelu fuego_codec_silu_mul
    fuego_codec_scaled_add fuego_codec_depthwise fuego_codec_rope fuego_codec_norm
    fuego_codec_carry fuego_codec_quantize
}

// Several lines at once, joined prompts
missing! {
    fuego_d3_join_prepare fuego_d3_join_product fuego_launch_d3_lines_move fuego_launch_d3_lines_linear_attention
    fuego_launch_d3_lines_full_attention fuego_launch_d3_lines_tower_input fuego_launch_d3_lines_row
    fuego_launch_d3_lines_experts fuego_launch_d3_not_finite fuego_launch_d3_lines_sample fuego_codec_copy
    fuego_codec_clear fuego_codec_wait fuego_codec_lines_scaled_add fuego_codec_move_rows fuego_codec_lines_carry
    fuego_codec_lines_attention
}

// drama3_once.cu
missing! { cublasLtGetVersion fuego_d3_rounds_between fuego_launch_d3_round }
