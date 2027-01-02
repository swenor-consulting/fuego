use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-env-changed=FUEGO_SKIP_CUDA");
    if env::var_os("CARGO_FEATURE_CUDA").is_none()
        || env::var("FUEGO_SKIP_CUDA").as_deref() == Ok("1")
    {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let sources = [
        "cuda/magi2_mhc_ops.cu",
        "cuda/magi2_convrot_w4a16.cu",
        "cuda/magi2_experts_snap1.cu",
        "cuda/magi2_attention.cu",
        "cuda/magi2_ops_extra.cu",
    ];
    let mut objects = Vec::new();
    println!("cargo:rerun-if-changed=cuda/magi2_common.cuh");
    println!("cargo:rerun-if-changed=cuda/magi2_attention_snap1.cuh");
    for src in sources {
        println!("cargo:rerun-if-changed={src}");
        let stem = PathBuf::from(src)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let obj = out.join(format!("{stem}.o"));
        assert!(
            Command::new("/usr/local/cuda/bin/nvcc")
                .args([
                    "-O3",
                    "-std=c++17",
                    "-gencode",
                    "arch=compute_121a,code=sm_121a",
                    "-Xcompiler",
                    "-fPIC",
                    "-Icuda",
                    "-c",
                    src,
                    "-o",
                ])
                .arg(&obj)
                .status()
                .expect("invoke nvcc")
                .success(),
            "nvcc failed compiling {src}"
        );
        objects.push(obj);
    }

    let archive = out.join("libfuego_magi2_cu.a");
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&archive);
    for obj in &objects {
        ar.arg(obj);
    }
    assert!(
        ar.status().expect("invoke ar").success(),
        "creating libfuego_magi2_cu.a failed"
    );

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=fuego_magi2_cu");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib:+verbatim=libcuda.so.1");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
