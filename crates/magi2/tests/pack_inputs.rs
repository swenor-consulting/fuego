use fuego_magi2::pack::RankPackManifest;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufReader, Seek, SeekFrom},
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
        fixture.write_shard("test-0.safetensors", HEADER_0, &[121, 3]);
        fixture.write_shard("test-1.safetensors", HEADER_2, &[53, 88]);
        fixture
    }

    fn write_shard(&self, name: &str, header: &str, bytes: &[u8]) {
        let mut shard = (header.len() as u64).to_le_bytes().to_vec();
        shard.extend_from_slice(header.as_bytes());
        shard.extend_from_slice(bytes);
        fs::write(self.0.join(name), shard).unwrap();
    }

    fn pack(&self) -> Output {
        self.pack_layer(0, 1, "0")
    }

    fn pack_layer(&self, rank: usize, world_size: usize, layer: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_fuego-magi2-pack"))
            .arg(&self.0)
            .arg(self.0.join("out"))
            .arg(rank.to_string())
            .arg(world_size.to_string())
            .arg(self.0.join("SHA256SUMS"))
            .args(["--layers", layer])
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
fn successful_pack_commands_do_not_print_local_paths() {
    fn pathless(output: Output, summary: &str, input: &Inputs) {
        assert!(output.status.success());
        assert!(output.stderr.is_empty());
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout.starts_with(summary), "{stdout}");
        assert!(!stdout.contains(input.0.to_str().unwrap()), "success printed a local path");
    }

    let input = Inputs::new();
    pathless(input.pack(), "Packed rank 0/1", &input);
    let output = Command::new(env!("CARGO_BIN_EXE_fuego-magi2-pack"))
        .arg("verify")
        .arg(input.0.join("out/magi2_rank0_of_1.fpack"))
        .arg(input.0.join("out/magi2_rank0_of_1.manifest.json"))
        .output().unwrap();
    pathless(output, "Verified", &input);
}

#[test]
fn rebuild_preserves_existing_pack_outputs() {
    let input = Inputs::new();
    let output = input.pack();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));

    let data = input.0.join("out/magi2_rank0_of_1.fpack");
    let manifest = input.0.join("out/magi2_rank0_of_1.manifest.json");
    let data_bytes = fs::read(&data).unwrap();
    let manifest_bytes = fs::read(&manifest).unwrap();
    let assert_refused = |existing: &std::path::Path| {
        let output = input.pack_layer(0, 1, "2");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{stderr}");
        assert!(stderr.contains(&format!("create {}:", existing.display())), "{stderr}");
    };

    assert_refused(&data);
    assert_eq!(fs::read(&data).unwrap(), data_bytes);
    assert_eq!(fs::read(&manifest).unwrap(), manifest_bytes);

    fs::remove_file(&manifest).unwrap();
    assert_refused(&data);
    assert_eq!(fs::read(&data).unwrap(), data_bytes);
    assert!(!manifest.exists());

    fs::write(&manifest, &manifest_bytes).unwrap();
    fs::remove_file(&data).unwrap();
    assert_refused(&manifest);
    assert_eq!(fs::read(&manifest).unwrap(), manifest_bytes);
    assert!(!data.exists());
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

#[test]
fn same_size_rank_packs_are_bound_to_their_own_manifests() {
    let input = Inputs::new();
    fs::write(
        input.0.join("model.safetensors.index.json"),
        r#"{"weight_map":{"block.layers.0.proof":"test-0.safetensors","block.layers.2.moe_mlp.W_gate_up.weight":"test-1.safetensors"}}"#,
    )
    .unwrap();
    let mut expert_bytes = [53; 8192];
    expert_bytes[4096..].fill(88);
    input.write_shard(
        "test-1.safetensors",
        r#"{"block.layers.2.moe_mlp.W_gate_up.weight":{"dtype":"I8","shape":[4096,2],"data_offsets":[0,8192]}}"#,
        &expert_bytes,
    );
    fs::write(
        input.0.join("SHA256SUMS"),
        "\
70af386223c90fd7666ca97ed37fe9b4bb2558ae5659b8e01523b5ed14a94415  model.safetensors.index.json
b0d7b6f1d6478ae8bf8def3ee5dbbbed0ed53e4751f4d73ed006cc57b4f9249e  audio_latent_stats.safetensors
1bf08e80a9bc5f80d7d07215568b45b25d6c984d8bb62422584d090c268f20a9  test-0.safetensors
43a46a858da96c4a6d110f5a28e7cf79f0238abcd18318273e369747a2de5e9c  test-1.safetensors
",
    )
    .unwrap();

    let packs = [0, 1].map(|rank| {
        let output = input.pack_layer(rank, 2, "2");
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let base = input.0.join(format!("out/magi2_rank{rank}_of_2"));
        let path = base.with_extension("fpack");
        let manifest = RankPackManifest::read(BufReader::new(
            File::open(base.with_extension("manifest.json")).unwrap(),
        ))
        .unwrap();
        let data = fs::read(&path).unwrap();
        assert_eq!(&data[4096..], &expert_bytes[rank * 4096..(rank + 1) * 4096]);
        let actual = fuego_bundle::digest_hex(Sha256::digest(&data).as_ref());
        assert_eq!(manifest.pack_sha256.as_bytes(), &actual);

        let mut file = File::open(path).unwrap();
        file.seek(SeekFrom::End(0)).unwrap();
        manifest.verify_pack_header(&mut file).unwrap();
        (file, manifest)
    });

    let [(mut rank0, mut manifest0), (mut rank1, manifest1)] = packs;
    assert_eq!(
        rank0.metadata().unwrap().len(),
        rank1.metadata().unwrap().len()
    );
    assert!(manifest1
        .verify_pack_header(&mut rank0)
        .unwrap_err()
        .contains("pack identity mismatch"));
    assert!(manifest0
        .verify_pack_header(&mut rank1)
        .unwrap_err()
        .contains("pack identity mismatch"));

    manifest0
        .verify_pack_sha256(&manifest0.pack_sha256.to_ascii_uppercase())
        .unwrap();
    assert!(manifest1
        .verify_pack_sha256(&manifest0.pack_sha256)
        .unwrap_err()
        .contains("pack SHA-256 mismatch"));

    manifest0.tensors[0].offset += 1;
    assert!(manifest0
        .verify_pack_header(&mut rank0)
        .unwrap_err()
        .contains("manifest ID does not match its layout"));
}

#[test]
fn rank_pack_verification_rejects_size_magic_and_legacy_mismatches() {
    let input = Inputs::new();
    let output = input.pack();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let path = input.0.join("out/magi2_rank0_of_1.fpack");
    let manifest_path = input.0.join("out/magi2_rank0_of_1.manifest.json");
    let manifest_bytes = fs::read(manifest_path).unwrap();
    let manifest = RankPackManifest::read(manifest_bytes.as_slice()).unwrap();
    let mut data = fs::read(&path).unwrap();
    fs::write(&path, &data[..data.len() - 1]).unwrap();
    assert!(manifest
        .verify_pack_header(&mut File::open(&path).unwrap())
        .unwrap_err()
        .contains("pack size mismatch"));

    data[0] ^= 1;
    fs::write(&path, &data).unwrap();
    assert!(manifest
        .verify_pack_header(&mut File::open(&path).unwrap())
        .unwrap_err()
        .contains("invalid pack magic"));

    data[..8].copy_from_slice(b"FMAGI2P1");
    fs::write(&path, data).unwrap();
    assert!(manifest
        .verify_pack_header(&mut File::open(&path).unwrap())
        .unwrap_err()
        .contains("legacy pack has no identity; regenerate with `fuego-magi2-pack"));

    let mut legacy: serde_json::Value = serde_json::from_slice(&manifest_bytes).unwrap();
    for field in ["pack_id", "source_checksums_sha256", "pack_sha256"] {
        legacy.as_object_mut().unwrap().remove(field);
    }
    let legacy_bytes = serde_json::to_vec(&legacy).unwrap();
    assert!(RankPackManifest::read(legacy_bytes.as_slice())
        .unwrap_err()
        .contains("regenerate with `fuego-magi2-pack"));
}

#[test]
fn offline_verification_detects_corruption_beyond_the_header() {
    let input = Inputs::new();
    let output = input.pack();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let path = input.0.join("out/magi2_rank0_of_1.fpack");
    let manifest_path = input.0.join("out/magi2_rank0_of_1.manifest.json");
    let verify = || {
        Command::new(env!("CARGO_BIN_EXE_fuego-magi2-pack"))
            .arg("verify")
            .arg(&path)
            .arg(&manifest_path)
            .output()
            .unwrap()
    };

    let output = verify();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));

    let mut data = fs::read(&path).unwrap();
    data[4095] ^= 1;
    fs::write(&path, data).unwrap();
    let manifest =
        RankPackManifest::read(BufReader::new(File::open(&manifest_path).unwrap())).unwrap();
    manifest.verify_pack_header(&mut File::open(&path).unwrap()).unwrap();

    let output = verify();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("pack SHA-256 mismatch"), "{stderr}");
}
