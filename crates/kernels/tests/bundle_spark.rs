#![cfg(feature = "bundle")]
// Run on a DGX Spark: cargo test --locked -p fuego-kernels --features bundle --test bundle_spark -- --ignored --nocapture

use fuego_bundle::{MemoryBudget, PreparedBundle, Upload, STAGING_BYTES};
use fuego_kernels::{bundle::CudaUpload, spark_cuda_memcpy_d2h};
use std::cell::Cell;
use std::fs::{self, File, OpenOptions};
use std::os::{fd::AsRawFd, unix::fs::FileExt};
use std::path::PathBuf;
use std::rc::Rc;

const START: usize = 7;
const FILE_BYTES: usize = 3 * STAGING_BYTES + 29;
const WEIGHT_BYTES: usize = FILE_BYTES - 2 * START;

#[derive(Default)]
struct Accounting {
    current: Cell<usize>,
    peak: Cell<usize>,
}

struct Tracked<T> {
    value: T,
    bytes: usize,
    accounting: Rc<Accounting>,
}

impl<T> Drop for Tracked<T> {
    fn drop(&mut self) {
        self.accounting
            .current
            .set(self.accounting.current.get() - self.bytes);
    }
}

impl<T: AsMut<[u8]>> AsMut<[u8]> for Tracked<T> {
    fn as_mut(&mut self) -> &mut [u8] {
        self.value.as_mut()
    }
}

#[derive(Default)]
struct MeasuredUpload(Rc<Accounting>);

impl MeasuredUpload {
    fn track<T>(&self, value: T, bytes: usize) -> Tracked<T> {
        let current = self.0.current.get() + bytes;
        self.0.current.set(current);
        self.0.peak.set(self.0.peak.get().max(current));
        Tracked {
            value,
            bytes,
            accounting: self.0.clone(),
        }
    }
}

impl Upload for MeasuredUpload {
    type Staging = Tracked<<CudaUpload as Upload>::Staging>;
    type Weight = Tracked<<CudaUpload as Upload>::Weight>;

    fn staging(&mut self, bytes: usize) -> Result<Self::Staging, String> {
        Ok(self.track(CudaUpload.staging(bytes)?, bytes))
    }

    fn allocate(&mut self, bytes: usize) -> Result<Self::Weight, String> {
        Ok(self.track(CudaUpload.allocate(bytes)?, bytes))
    }

    fn copy(&mut self, dst: &mut Self::Weight, offset: usize, src: &[u8]) -> Result<(), String> {
        CudaUpload.copy(&mut dst.value, offset, src)
    }
}

struct Directory(PathBuf);

impl Drop for Directory {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

#[test]
#[ignore = "requires a DGX Spark"]
fn verified_bundle_upload_and_cleanup() {
    #[cfg(target_arch = "aarch64")]
    assert!(std::arch::is_aarch64_feature_detected!("sha2"));
    let root = std::env::temp_dir().join(format!("fuego-bundle-spark-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let dir = Directory(root);
    let data: Vec<u8> = (0..FILE_BYTES).map(|i| (i % 251) as u8).collect();
    fs::write(dir.0.join("weights"), &data).unwrap();
    fs::write(dir.0.join("LICENSE"), b"Synthetic fixture only\n").unwrap();
    let config = b"{}";
    fs::write(dir.0.join("config.json"), config).unwrap();
    fs::write(dir.0.join("bundle.json"), format!(r#"{{
        "version":1,
        "identity":{{"recipe":"test","variant":"a","upstream_repository":"example/synthetic",
            "upstream_revision":"0123456789012345678901234567890123456789",
            "license":{{"name":"Synthetic fixture","file":"LICENSE"}}}},
        "files":[
            {{"path":"weights","size":{FILE_BYTES},"sha256":"1a3c7fd31327a66b734b3e616d4dc0be793788c8363d36829855d2c40dae56ca"}},
            {{"path":"LICENSE","size":23,"sha256":"5cd087fc9d791881160f4272694a55b575bebff2a4d4136c3ee9191680bead4b"}},
            {{"path":"config.json","size":2,"sha256":"44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a","config":true}}
        ],
        "tensors":[{{"file":"weights","tensor":{{"name":"fixture","dtype":"U8","shape":[{WEIGHT_BYTES}],"offset":{START},"size":{WEIGHT_BYTES}}}}}]
    }}"#)).unwrap();
    for path in ["weights", "LICENSE", "config.json"] {
        let f = File::open(dir.0.join(path)).unwrap();
        f.sync_all().unwrap();
        const POSIX_FADV_DONTNEED: i32 = 4;
        // Request eviction of clean file pages; this is advisory and does not verify physical I/O.
        assert_eq!(
            unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) },
            0
        );
    }

    let mut backend = MeasuredUpload::default();
    for cache in ["after eviction request", "warm"] {
        let prepared = PreparedBundle::open(&dir.0, "test", "a").unwrap();
        let peak = prepared.reservation(&[]).unwrap().peak_bytes;
        let budget = MemoryBudget::system(peak).unwrap();
        let loaded = prepared.load(&mut backend, budget).unwrap();
        let weight = &loaded.weights["fixture"].1;
        let mut readback = vec![0u8; WEIGHT_BYTES];
        let rc = unsafe {
            spark_cuda_memcpy_d2h(
                readback.as_mut_ptr().cast(),
                weight.value.as_device_ptr(),
                readback.len(),
            )
        };
        assert_eq!(rc, 0);
        assert!(
            readback == data[START..START + WEIGHT_BYTES],
            "device bytes differ from fixture"
        );
        let config_readback: std::collections::BTreeMap<String, bool> =
            loaded.config("config.json").unwrap();
        assert!(config_readback.is_empty());
        let upload_peak = backend.0.peak.get();
        assert_eq!(upload_peak, STAGING_BYTES + WEIGHT_BYTES);
        assert_eq!((upload_peak + config.len()) as u64, peak);
        assert_eq!(loaded.stats.max_staging_used, STAGING_BYTES);
        eprintln!(
            "{cache}: {:?}; peak upload allocations {upload_peak} bytes, reservation {peak} bytes including configuration",
            loaded.stats
        );
        drop(loaded);
        assert_eq!(backend.0.current.get(), 0);
    }

    let prepared = PreparedBundle::open(&dir.0, "test", "a").unwrap();
    let peak = prepared.reservation(&[]).unwrap().peak_bytes;
    let changed = OpenOptions::new()
        .write(true)
        .open(dir.0.join("weights"))
        .unwrap();
    changed
        .write_all_at(&[0xFF], (FILE_BYTES - 1) as u64)
        .unwrap();
    let result = prepared.load(&mut backend, MemoryBudget::system(peak).unwrap());
    assert_eq!(result.err().unwrap(), "\"weights\": SHA-256 mismatch");
    assert_eq!(backend.0.current.get(), 0);
}
