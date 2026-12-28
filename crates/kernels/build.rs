fn main() {
    let srcs = [
        "csrc/nvfp4_gemm.cu",
        "csrc/muse_ops.cu",
        "csrc/dflash2_ops.cu",
        "csrc/muse_v3_kv.cu",
        "csrc/fuego_cublaslt.cu",
        "csrc/fuego_mxfp4_tc.cu",
        "csrc/ds_kernels.cu",
        "csrc/fuego_fitq.cu",
    ];
    fuego_cuda_build::build("fuego_kernels_cu", &srcs);
}
