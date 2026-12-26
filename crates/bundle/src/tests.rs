use super::*;
use serde_json::{json, Value};
use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);
const FIRST: usize = 7;
const SIZE: usize = STAGING_BYTES + 19;
const SECOND: usize = FIRST + SIZE;
const BUDGET: MemoryBudget = MemoryBudget {
    capacity_bytes: u64::MAX,
    available_bytes: u64::MAX,
};

struct Fixture {
    root: PathBuf,
    manifest: Value,
    bytes: Vec<u8>,
}

impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "fuego-bundle-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("shards")).unwrap();
        let bytes: Vec<_> = (0..SECOND + 8).map(|i| (i % 251) as u8).collect();
        let config = br#"{"example":17}"#;
        let licence = b"Synthetic fixture only\n";
        let components: [(&str, &[u8], bool); 3] = [
            ("shards/weights.bin", &bytes, false),
            ("config.json", config, true),
            ("LICENSE", licence, false),
        ];
        let files: Vec<_> = components.into_iter().map(|(path, bytes, config)| {
            fs::write(root.join(path), bytes).unwrap();
            let hash = digest_hex(Sha256::digest(bytes).as_ref());
            json!({"path":path,"size":bytes.len(),"sha256":std::str::from_utf8(&hash).unwrap(),"config":config})
        }).collect();
        let manifest = json!({
            "version":1,
            "identity":{"recipe":"example","variant":"a","upstream_repository":"example/synthetic",
                "upstream_revision":"0123456789012345678901234567890123456789",
                "license":{"name":"Synthetic fixture","file":"LICENSE"}},
            "files":files,
            "tensors":[
                {"file":"shards/weights.bin","tensor":{"name":"second","dtype":"F32","shape":[],"offset":SECOND,"size":4}},
                {"file":"shards/weights.bin","tensor":{"name":"first","dtype":"U8","shape":[SIZE],"offset":FIRST,"size":SIZE}}
            ]
        });
        let fixture = Self {
            root,
            manifest,
            bytes,
        };
        fixture.write_manifest();
        fixture
    }

    fn write_manifest(&self) {
        fs::write(self.root.join("bundle.json"), self.manifest.to_string()).unwrap();
    }

    fn open(&self) -> Result<PreparedBundle, String> {
        PreparedBundle::open(&self.root, "example", "a")
    }

    fn rejects(&self, msg: &str) {
        match self.open() {
            Err(e) => assert!(e.contains(msg), "expected {msg:?}, got {e:?}"),
            Ok(_) => panic!("expected preflight error {msg:?}"),
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.root).unwrap();
    }
}

#[test]
fn pinned_manifest_rejects_structurally_valid_manifest_from_another_case() {
    let mut f = Fixture::new();
    let raw = fs::read(f.root.join("bundle.json")).unwrap();
    let expected = digest_hex(Sha256::digest(&raw).as_ref());
    let expected = std::str::from_utf8(&expected).unwrap();
    PreparedBundle::open_pinned(&f.root, "example", "a", expected).unwrap();
    f.manifest["identity"]["upstream_revision"] = json!("c".repeat(40));
    f.write_manifest();
    f.open().unwrap();
    let err = PreparedBundle::open_pinned(&f.root, "example", "a", expected)
        .err()
        .unwrap();
    assert_eq!(err, "bundle.json: SHA-256 mismatch");
}

#[derive(Default)]
struct HostUpload {
    live: Rc<Cell<usize>>,
    writes: usize,
    staging_allocs: usize,
    truncate_after_copy: Option<PathBuf>,
    fail_at_copy: Option<usize>,
}

struct HostWeight {
    bytes: Vec<u8>,
    live: Rc<Cell<usize>>,
}

impl Drop for HostWeight {
    fn drop(&mut self) {
        self.live.set(self.live.get() - self.bytes.len());
    }
}

impl Upload for HostUpload {
    type Staging = Vec<u8>;
    type Weight = HostWeight;

    fn staging(&mut self, bytes: usize) -> Result<Vec<u8>, String> {
        self.staging_allocs += 1;
        Ok(vec![0; bytes])
    }

    fn allocate(&mut self, bytes: usize) -> Result<HostWeight, String> {
        self.live.set(self.live.get() + bytes);
        Ok(HostWeight {
            bytes: vec![0; bytes],
            live: self.live.clone(),
        })
    }

    fn copy(&mut self, dst: &mut HostWeight, offset: usize, src: &[u8]) -> Result<(), String> {
        self.writes += 1;
        if self.fail_at_copy == Some(self.writes) {
            return Err("test transfer failure".into());
        }
        dst.bytes[offset..offset + src.len()].copy_from_slice(src);
        if let Some(path) = self.truncate_after_copy.take() {
            fs::OpenOptions::new()
                .write(true)
                .open(path)
                .unwrap()
                .set_len(STAGING_BYTES as u64)
                .unwrap();
        }
        Ok(())
    }
}

#[test]
fn preflight_refuses_variant_even_with_identical_shapes() {
    let f = Fixture::new();
    let err = PreparedBundle::open(&f.root, "example", "b").err().unwrap();
    assert!(err.contains("variant \"b\""), "{err}");
}

#[test]
fn preflight_requires_exact_local_inventory_and_sizes() {
    let f = Fixture::new();
    let path = f.root.join("shards/weights.bin");
    fs::remove_file(&path).unwrap();
    f.rejects("missing bundle entry \"shards/weights.bin\"");
    fs::write(&path, &f.bytes[..f.bytes.len() - 1]).unwrap();
    f.rejects("expected ");
    fs::write(&path, &f.bytes).unwrap();
    fs::write(f.root.join("shards/extra"), []).unwrap();
    f.rejects("unexpected bundle entry \"shards/extra\"");
}

#[test]
fn preflight_requires_a_config_even_when_inventory_matches() {
    let mut f = Fixture::new();
    fs::remove_file(f.root.join("config.json")).unwrap();
    f.manifest["files"].as_array_mut().unwrap().remove(1);
    f.write_manifest();
    f.rejects("at least one configuration");
}

fn rejects_empty_component(index: usize, path: &str, message: &str) {
    let mut f = Fixture::new();
    fs::write(f.root.join(path), []).unwrap();
    let hash = digest_hex(Sha256::digest([]).as_ref());
    f.manifest["files"][index]["size"] = json!(0);
    f.manifest["files"][index]["sha256"] = json!(std::str::from_utf8(&hash).unwrap());
    f.write_manifest();
    f.rejects(message);
}

#[test]
fn preflight_refuses_empty_config_with_matching_digest() {
    rejects_empty_component(1, "config.json", "empty configuration file");
}

#[test]
fn preflight_refuses_empty_licence_with_matching_digest() {
    rejects_empty_component(2, "LICENSE", "empty licence file");
}

#[test]
fn preflight_requires_exactly_owner_and_repo() {
    let mut f = Fixture::new();
    f.manifest["identity"]["upstream_repository"] = json!("example/synthetic/extra");
    f.write_manifest();
    f.rejects("upstream repository");
}

#[test]
fn preflight_refuses_symlinks_hardlinks_and_escaping_paths() {
    use std::os::unix::fs::symlink;
    let mut f = Fixture::new();
    let path = f.root.join("shards/weights.bin");
    fs::remove_file(&path).unwrap();
    symlink("../LICENSE", &path).unwrap();
    f.rejects("not a link");
    fs::remove_file(&path).unwrap();
    fs::hard_link(f.root.join("LICENSE"), &path).unwrap();
    f.rejects("without links");
    fs::remove_file(&path).unwrap();
    fs::remove_dir(f.root.join("shards")).unwrap();
    symlink(".", f.root.join("shards")).unwrap();
    f.rejects("not a link");
    for path in [
        "../outside",
        "/etc/passwd",
        "shards//weights.bin",
        "./weights.bin",
        "https://example.test/weights",
    ] {
        f.manifest["files"][0]["path"] = json!(path);
        f.write_manifest();
        f.rejects("invalid component path");
    }
}

#[test]
fn preflight_checks_ranges_shapes_and_index_uniqueness() {
    let mut f = Fixture::new();
    for (field, value, msg) in [
        ("offset", json!(SECOND - 1), "overlapping"),
        ("offset", json!(u64::MAX), "byte range"),
        ("offset", json!(SECOND + 6), "byte range"),
        ("shape", json!([u64::MAX]), "dtype size"),
        ("shape", json!([2]), "dtype size"),
        ("size", json!(0), "dtype size"),
        ("name", json!("first"), "duplicate tensor"),
    ] {
        let mut original = value;
        std::mem::swap(
            &mut f.manifest["tensors"][0]["tensor"][field],
            &mut original,
        );
        f.write_manifest();
        f.rejects(msg);
        f.manifest["tensors"][0]["tensor"][field] = original;
    }
}

#[test]
fn upload_uses_one_chunk_and_returns_exact_weights_and_checked_config() {
    let f = Fixture::new();
    let mut upload = HostUpload::default();
    let verified = f.open().unwrap().load(&mut upload, BUDGET).unwrap();
    assert_eq!(verified.weights["first"].1.bytes, f.bytes[FIRST..SECOND]);
    assert_eq!(
        verified.weights["second"].1.bytes,
        f.bytes[SECOND..SECOND + 4]
    );
    assert_eq!(upload.staging_allocs, 1);
    assert_eq!(verified.stats.max_staging_used, STAGING_BYTES);
    fs::write(f.root.join("config.json"), br#"{"example":99}"#).unwrap();
    assert_eq!(
        verified.config::<Value>("config.json").unwrap()["example"],
        17
    );
    drop(verified);
    assert_eq!(upload.live.get(), 0);
}

#[test]
fn corrupt_used_and_unused_bytes_refuse_and_release_uploaded_weights() {
    let mut f = Fixture::new();
    for index in [FIRST, 0, f.bytes.len() - 1] {
        f.bytes[index] ^= 1;
        fs::write(f.root.join("shards/weights.bin"), &f.bytes).unwrap();
        let mut upload = HostUpload::default();
        let err = f.open().unwrap().load(&mut upload, BUDGET).err().unwrap();
        assert_eq!(err, "\"shards/weights.bin\": SHA-256 mismatch");
        assert!(upload.writes > 0);
        assert_eq!(upload.live.get(), 0);
        f.bytes[index] ^= 1;
    }

    // Make the last component fail after every weight has finished transferring.
    fs::write(f.root.join("shards/weights.bin"), &f.bytes).unwrap();
    let path = "z-LICENSE";
    fs::rename(f.root.join("LICENSE"), f.root.join(path)).unwrap();
    fs::OpenOptions::new()
        .write(true)
        .open(f.root.join(path))
        .unwrap()
        .write_all_at(b"X", 0)
        .unwrap();
    f.manifest["files"][2]["path"] = json!(path);
    f.manifest["identity"]["license"]["file"] = json!(path);
    f.write_manifest();

    let mut upload = HostUpload::default();
    let err = f.open().unwrap().load(&mut upload, BUDGET).err().unwrap();
    assert_eq!(err, "\"z-LICENSE\": SHA-256 mismatch");
    assert!(upload.writes > 0);
    assert_eq!(upload.live.get(), 0);
}

#[test]
fn config_reports_parse_errors_from_verified_bytes() {
    let mut f = Fixture::new();
    let path = "config.json";
    let malformed: [&[u8]; 3] = [br#"{"example":}"#, br#"{"label":"\uDEAD"}"#, b"\"\xff\""];
    for config in malformed {
        let hash = digest_hex(Sha256::digest(config).as_ref());
        fs::write(f.root.join(path), config).unwrap();
        f.manifest["files"][1]["size"] = json!(config.len());
        f.manifest["files"][1]["sha256"] = json!(std::str::from_utf8(&hash).unwrap());
        f.write_manifest();

        let loaded = f
            .open()
            .unwrap()
            .load(&mut HostUpload::default(), BUDGET)
            .unwrap();
        let err = loaded.config::<Value>(path).unwrap_err();
        assert!(
            err.starts_with("bundle configuration \"config.json\":"),
            "{err}"
        );
    }
}

#[test]
fn truncation_during_load_and_transfer_failure_release_partial_weights() {
    let f = Fixture::new();
    let mut upload = HostUpload {
        fail_at_copy: Some(3),
        ..Default::default()
    };
    let err = f.open().unwrap().load(&mut upload, BUDGET).err().unwrap();
    assert!(err.contains("test transfer failure"));
    assert_eq!(upload.live.get(), 0);

    upload = HostUpload {
        truncate_after_copy: Some(f.root.join("shards/weights.bin")),
        ..Default::default()
    };
    let err = f.open().unwrap().load(&mut upload, BUDGET).err().unwrap();
    assert!(err.starts_with("\"shards/weights.bin\": read at "));
    assert_eq!(upload.live.get(), 0);
}

#[test]
fn reservation_checks_ordered_replacements_and_refuses_before_staging() {
    let f = Fixture::new();
    let checked = f.open().unwrap();
    let config = 14; // bytes in the fixture configuration
    let live = SIZE as u64 + 4 + config;
    let load_peak = live + STAGING_BYTES as u64;
    let merges = [
        MergeStep {
            tensor: "first",
            replacement_bytes: 8,
            workspace_bytes: 7,
        },
        MergeStep {
            tensor: "second",
            replacement_bytes: 16,
            workspace_bytes: load_peak,
        },
    ];
    let reservation = checked.reservation(&merges).unwrap();
    assert_eq!(reservation.load_peak_bytes, load_peak);
    assert_eq!(reservation.peak_bytes, 8 + 4 + config + 16 + load_peak);
    assert!(checked
        .reservation(&[MergeStep {
            tensor: "first",
            replacement_bytes: u64::MAX,
            workspace_bytes: 0
        }])
        .is_err());
    let mut upload = HostUpload::default();
    let small = MemoryBudget {
        capacity_bytes: u64::MAX,
        available_bytes: load_peak - 1,
    };
    let err = checked.load(&mut upload, small).err().unwrap();
    assert!(err.contains("currently available"), "{err}");
    assert_eq!(upload.staging_allocs, 0);
    assert!(MemoryBudget {
        capacity_bytes: load_peak,
        available_bytes: u64::MAX
    }
    .admit(reservation)
    .unwrap_err()
    .contains("memory limit"));
    assert_eq!(
        available_bytes("MemFree: 1 kB\nMemAvailable: 600 kB\nCached: 700 kB\n").unwrap(),
        600 * 1024
    );
}
