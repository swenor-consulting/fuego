use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=FUEGO_SKIP_CUDA");
    if std::env::var("FUEGO_SKIP_CUDA").as_deref() == Ok("1") {
        return;
    }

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
    let out_dir = std::env::var("OUT_DIR").unwrap();
    let mut objs = Vec::new();
    for src in srcs {
        println!("cargo:rerun-if-changed={}", src);
        let stem = std::path::Path::new(src).file_stem().unwrap().to_str().unwrap();
        let obj = format!("{}/{}.o", out_dir, stem);
        let status = Command::new("/usr/local/cuda/bin/nvcc")
            .args([
                "-O3",
                "-std=c++17",
                "-gencode", "arch=compute_121a,code=sm_121a",
                "--use_fast_math",
                "-Xcompiler", "-fPIC",
                "-c", src,
                "-o", &obj,
            ])
            .status()
            .expect("failed to invoke nvcc");
        assert!(status.success(), "nvcc failed on {}", src);
        objs.push(obj);
    }

    let lib = format!("{}/libfuego_kernels_cu.a", out_dir);
    let mut ar_args = vec!["rcs".to_string(), lib];
    ar_args.extend(objs);
    let status = Command::new("ar").args(&ar_args).status().expect("ar failed");
    assert!(status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir);
    println!("cargo:rustc-link-lib=static=fuego_kernels_cu");
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=cublasLt");
    println!("cargo:rustc-link-lib=stdc++");
}
