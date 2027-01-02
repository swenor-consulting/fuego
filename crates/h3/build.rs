use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-env-changed=FUEGO_SKIP_CUDA");
    if env::var_os("CARGO_FEATURE_CUDA").is_none()
        || env::var("FUEGO_SKIP_CUDA").as_deref() == Ok("1")
    {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let object = out.join("block.o");
    let archive = out.join("libfuego_h3_cu.a");
    println!("cargo:rerun-if-changed=cuda/block.cu");
    println!("cargo:rerun-if-changed=cuda/attention.cuh");
    println!("cargo:rerun-if-changed=cuda/attention_diagnostic.cuh");
    let mut nvcc = Command::new("/usr/local/cuda/bin/nvcc");
    if env::var_os("CARGO_FEATURE_ATTENTION_DIAGNOSTIC").is_some() {
        nvcc.args(["-DH3_ATTENTION_DIAGNOSTIC", "-Xptxas=-v"]);
    }
    assert!(
        nvcc.args([
            "-O3",
            "-std=c++17",
            "-gencode",
            "arch=compute_121a,code=sm_121a",
            "-Xcompiler",
            "-fPIC",
            "-c",
            "cuda/block.cu",
            "-o"
        ])
        .arg(&object)
        .status()
        .expect("invoke nvcc")
        .success(),
        "nvcc failed for H3"
    );
    assert!(
        Command::new("ar")
            .arg("rcs")
            .arg(archive)
            .arg(object)
            .status()
            .expect("invoke ar")
            .success(),
        "creating H3 CUDA archive failed"
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=fuego_h3_cu");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
}
