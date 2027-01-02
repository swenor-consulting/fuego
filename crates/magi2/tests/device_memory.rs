#![cfg(feature = "cuda")]

use fuego_magi2::cuda_ffi::DevBuf;

#[test]
#[ignore = "requires a DGX Spark with CUDA enabled"]
fn device_allocation_refusal_reports_memory_and_remedy() {
    // Far above the Spark's unified memory; cudaMalloc must refuse without
    // allocating or touching memory from the resident workload.
    let error = DevBuf::alloc(1 << 40).err().expect("1 TiB device allocation did not fail");
    println!("{error}");
    assert!(error.contains("failed rc=2"), "{error}");
    for field in ["MemFree=", "Cached="] {
        let value = error.split_once(field).unwrap().1.split_whitespace().next().unwrap();
        assert!(value.parse::<u64>().is_ok(), "{error}");
    }
    assert!(error.contains("release the file cache for those files or wait"), "{error}");
}
