use std::process::Command;

fn main() {
    let src = "csrc/rdma_transport.c";
    println!("cargo:rerun-if-changed={}", src);
    let out_dir = std::env::var("OUT_DIR").unwrap();
    let obj = format!("{}/rdma_transport.o", out_dir);
    let lib = format!("{}/libfuego_rdma_c.a", out_dir);

    let status = Command::new("gcc")
        .args(["-O3", "-fPIC", "-Wall", "-Wextra", "-c", src, "-o", &obj])
        .status()
        .expect("failed to invoke gcc");
    assert!(status.success(), "gcc failed on {}", src);

    let status = Command::new("ar")
        .args(["rcs", &lib, &obj])
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir);
    println!("cargo:rustc-link-lib=static=fuego_rdma_c");
    println!("cargo:rustc-link-lib=ibverbs");

    // Interpose only in the integration test executable's simulated transport.
    for entry in [
        "connect",
        "destroy",
        "tx_slot",
        "rx_slot",
        "write",
        "wait",
        "signal_reuse",
        "wait_reuse",
    ] {
        println!("cargo:rustc-link-arg-tests=-Wl,--wrap=fuego_rdma_peer_{entry}");
    }
}
