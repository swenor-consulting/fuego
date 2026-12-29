use std::{
    fs,
    os::unix::fs::symlink,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

const INDEX: &str = r#"{"weight_map":{"block.layers.0.proof":"test-0.safetensors","block.layers.2.proof":"test-1.safetensors"}}"#;
const HEADER_0: &str = r#"{"block.layers.0.proof":{"dtype":"I8","shape":[2],"data_offsets":[0,2]}}"#;
const HEADER_2: &str = r#"{"block.layers.2.proof":{"dtype":"I8","shape":[2],"data_offsets":[0,2]}}"#;
const SUMS: &str = "\
47809192c840fded9f7920fe134b375ff6ad989afd22f66adccdeaee8c932c09  model.safetensors.index.json
b0d7b6f1d6478ae8bf8def3ee5dbbbed0ed53e4751f4d73ed006cc57b4f9249e  audio_latent_stats.safetensors
1bf08e80a9bc5f80d7d07215568b45b25d6c984d8bb62422584d090c268f20a9  test-0.safetensors
6da9bea2518daf9e8e868674e42951e4888448a1efe07f10c44224fe64ce2fda  test-1.safetensors
";

struct Inputs(PathBuf);

impl Inputs {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "fuego-magi2-pack-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let fixture = Self(dir);
        fs::write(fixture.0.join("model.safetensors.index.json"), INDEX).unwrap();
        fs::write(fixture.0.join("audio_latent_stats.safetensors"), b"unused synthetic audio stats").unwrap();
        fs::write(fixture.0.join("SHA256SUMS"), SUMS).unwrap();
        for (i, (header, bytes)) in [(HEADER_0, [121, 3]), (HEADER_2, [53, 88])].into_iter().enumerate() {
            let mut shard = (header.len() as u64).to_le_bytes().to_vec();
            shard.extend_from_slice(header.as_bytes());
            shard.extend(bytes);
            fs::write(fixture.0.join(format!("test-{i}.safetensors")), shard).unwrap();
        }
        fixture
    }

    fn pack(&self) -> Output {
        Command::new(env!("CARGO_BIN_EXE_fuego-magi2-pack"))
            .arg(&self.0)
            .arg(self.0.join("out"))
            .args(["0", "1"])
            .arg(self.0.join("SHA256SUMS"))
            .args(["--layers", "0"])
            .output()
            .unwrap()
    }

    fn assert_refused(&self, reason: &str) {
        let output = self.pack();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{stderr}");
        assert!(stderr.contains(reason), "{stderr}");
        assert!(!self.0.join("out/magi2_rank0_of_1.fpack").exists());
        assert!(!self.0.join("out/magi2_rank0_of_1.manifest.json").exists());
    }
}

impl Drop for Inputs {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn verified_subset_pack_preserves_selected_tensor_bytes() {
    let input = Inputs::new();
    let output = input.pack();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let data = fs::read(input.0.join("out/magi2_rank0_of_1.fpack")).unwrap();
    assert_eq!(&data[4096..], &[121, 3]);
    let manifest = fs::read_to_string(input.0.join("out/magi2_rank0_of_1.manifest.json")).unwrap();
    assert!(manifest.contains("block.layers.0.proof"));
    assert!(!manifest.contains("block.layers.2.proof"));
}

#[test]
fn missing_shard_is_refused_even_for_an_excluded_layer() {
    let input = Inputs::new();
    fs::remove_file(input.0.join("test-1.safetensors")).unwrap();
    input.assert_refused("stat test-1.safetensors:");
}

#[test]
fn shortened_shard_is_refused_even_for_an_excluded_layer() {
    let input = Inputs::new();
    let file = fs::OpenOptions::new().write(true).open(input.0.join("test-1.safetensors")).unwrap();
    file.set_len(file.metadata().unwrap().len() - 1).unwrap();
    input.assert_refused("test-1.safetensors: SHA-256 mismatch");
}

#[test]
fn exchanged_same_length_shard_is_refused_even_for_an_excluded_layer() {
    let input = Inputs::new();
    fs::copy(input.0.join("test-0.safetensors"), input.0.join("test-1.safetensors")).unwrap();
    input.assert_refused("test-1.safetensors: SHA-256 mismatch");
}

#[test]
fn symlink_is_refused_even_when_its_target_has_the_right_digest() {
    let input = Inputs::new();
    let path = input.0.join("test-1.safetensors");
    fs::rename(&path, input.0.join("other.safetensors")).unwrap();
    symlink("other.safetensors", path).unwrap();
    input.assert_refused("test-1.safetensors: not a regular file");
}
