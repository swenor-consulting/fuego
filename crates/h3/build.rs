use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-env-changed=FUEGO_SKIP_CUDA");
    if env::var_os("CARGO_FEATURE_CUDA").is_none()
        || env::var("FUEGO_SKIP_CUDA").as_deref() == Ok("1")
    {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let archive = out.join("libfuego_h3_cu.a");
    for header in [
        "attention.cuh",
        "attention_fused.cuh",
        "attention_shape.cuh",
    ] {
        println!("cargo:rerun-if-changed=cuda/{header}");
    }
    let objects = ["block", "attention_faults"].map(|name| {
        let source = format!("cuda/{name}.cu");
        let object = out.join(format!("{name}.o"));
        println!("cargo:rerun-if-changed={source}");
        assert!(
            Command::new("/usr/local/cuda/bin/nvcc")
                .args([
                    "-O3",
                    "-std=c++17",
                    "-gencode",
                    "arch=compute_121a,code=sm_121a",
                    "-Xcompiler",
                    "-fPIC",
                    "-c",
                    &source,
                    "-o"
                ])
                .arg(&object)
                .status()
                .expect("invoke nvcc")
                .success(),
            "nvcc failed for {source}"
        );
        object
    });
    assert!(
        Command::new("ar")
            .arg("rcs")
            .arg(archive)
            .args(objects)
            .status()
            .expect("invoke ar")
            .success(),
        "creating H3 CUDA archive failed"
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=fuego_h3_cu");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
}
