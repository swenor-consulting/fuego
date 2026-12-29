use std::{
    fs,
    io::Read,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

use fuego_magi2::check::{BlockCase, Tap, open_verified};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

// The fixture describes the capture-side schema independently of the reader.
const COMMON: [(Tap, &str, &[usize]); 9] = [
    (Tap::MhcAttnPost, "tap.mhc_attn.post", &[4]),
    (Tap::MhcAttnRes, "tap.mhc_attn.res", &[4, 4]),
    (Tap::MhcAttnX, "tap.mhc_attn.x", &[6144]),
    (Tap::SdpaOut, "tap.attn.sdpa_out", &[8192]),
    (Tap::AttnOut, "tap.attn.out", &[6144]),
    (Tap::AfterAttn, "tap.after_attn", &[24576]),
    (Tap::MhcMlpPost, "tap.mhc_mlp.post", &[4]),
    (Tap::MhcMlpRes, "tap.mhc_mlp.res", &[4, 4]),
    (Tap::MhcMlpX, "tap.mhc_mlp.x", &[6144]),
];
const EXPERT: [(Tap, &str, &[usize]); 8] = [
    (Tap::MlpSplit, "tap.mlp.split", &[8192]),
    (Tap::RouterScores, "tap.moe.router_scores", &[16, 256]),
    (Tap::RouterIds, "tap.moe.router_ids", &[16, 8]),
    (Tap::RouterWeights, "tap.moe.router_wts", &[16, 8]),
    (Tap::RoutedOut, "tap.moe.routed_out", &[8192]),
    (Tap::MergedOut, "tap.moe.merged_out", &[6144]),
    (Tap::SharedOut, "tap.mlp.shared_out", &[6144]),
    (Tap::ModalityOut, "tap.mlp.modality_out", &[6144]),
];
const OUTPUTS: [(Tap, &str, &[usize]); 2] = [
    (Tap::MlpOut, "tap.mlp.out", &[6144]),
    (Tap::OutputHidden, "output.hidden", &[24576]),
];
const REFERENCES: [&str; 3] = ["bf16_a", "bf16_b_math", "fp32"];

fn taps(layer: usize) -> impl DoubleEndedIterator<Item = (Tap, &'static str, &'static [usize])> {
    let experts: &'static [_] = if layer == 2 { &EXPERT } else { &[] };
    COMMON
        .into_iter()
        .chain(experts.iter().copied())
        .chain(OUTPUTS)
}

fn visible(layer: usize) -> impl DoubleEndedIterator<Item = Tap> {
    taps(layer)
        .map(|(tap, _, _)| tap)
        .filter(|&tap| !matches!(tap, Tap::RouterScores | Tap::SharedOut | Tap::ModalityOut))
}

fn sha(bytes: &[u8]) -> String {
    String::from_utf8(fuego_bundle::digest_hex(Sha256::digest(bytes).as_ref()).to_vec()).unwrap()
}

struct Entry {
    name: &'static str,
    kind: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl Entry {
    fn zeros(name: &'static str, kind: &'static str, dims: &[usize]) -> Self {
        let width = match kind {
            "BF16" => 2,
            "F32" | "I32" => 4,
            "I64" => 8,
            _ => unreachable!(),
        };
        let shape: Vec<_> = std::iter::once(1).chain(dims.iter().copied()).collect();
        let bytes = vec![0; shape.iter().product::<usize>() * width];
        Self {
            name,
            kind,
            shape,
            bytes,
        }
    }
}

fn entries(layer: usize, source: usize, rope_width: usize) -> Vec<Entry> {
    let mut hidden = Entry::zeros("input.hidden", "BF16", &[24576]);
    hidden.bytes[..2].copy_from_slice(&0x3f80u16.to_le_bytes());
    let mut rope = Entry::zeros("input.rope", "F32", &[rope_width]);
    rope.bytes[..4].copy_from_slice(&0.5f32.to_le_bytes());
    let mut modality = Entry::zeros("input.modality", "I64", &[]);
    modality.bytes.copy_from_slice(&2i64.to_le_bytes());
    let mut entries = vec![
        hidden,
        rope,
        modality,
        Entry::zeros("input.coords", "F32", &[10]),
    ];
    for (tap, name, dims) in taps(layer) {
        let kind = match tap {
            Tap::RouterIds => "I64",
            Tap::RouterScores | Tap::RouterWeights => "F32",
            _ if source == 2 => "F32",
            _ => "BF16",
        };
        let mut entry = Entry::zeros(name, kind, dims);
        if tap == Tap::MhcAttnPost {
            match source {
                0 => entry.bytes[..2].copy_from_slice(&0x4000u16.to_le_bytes()), // 2
                1 => entry.bytes[..2].copy_from_slice(&0x4040u16.to_le_bytes()), // 3
                2 => entry.bytes[..4].copy_from_slice(&4.0f32.to_le_bytes()),
                _ => unreachable!(),
            }
        } else if tap == Tap::RouterIds {
            for (slot, word) in entry.bytes.chunks_exact_mut(8).enumerate() {
                word.copy_from_slice(&((slot % 8) as i64).to_le_bytes());
            }
        }
        entries.push(entry);
    }
    entries
}

fn from_header(header: &[u8], data: &[u8]) -> Vec<u8> {
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header);
    file.extend_from_slice(data);
    file
}

fn safetensors(entries: Vec<Entry>) -> Vec<u8> {
    let mut header = json!({"__metadata__": {"format": "pt"}});
    let mut data = Vec::new();
    for Entry {
        name,
        kind,
        shape,
        bytes,
    } in entries
    {
        let start = data.len();
        data.extend(bytes);
        header[name] = json!({"dtype": kind, "shape": shape, "data_offsets": [start, data.len()]});
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().div_ceil(8) * 8, b' ');
    from_header(&header, &data)
}

struct Fixture {
    dir: PathBuf,
    manifest: Value,
}

impl Fixture {
    fn new(layer: usize, rope_width: usize) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "magi2-check-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        fs::create_dir(dir.join("data")).unwrap();
        let mut fixture = Self {
            dir,
            manifest: json!({"rows": 1, "layer": layer}),
        };
        fixture.pin("pack", "data/block.fpack", b"fixture pack");
        fixture.pin("pack_manifest", "data/manifest.json", b"{}");
        for (i, label) in REFERENCES.into_iter().enumerate() {
            fixture.reference(label, entries(layer, i, rope_width));
        }
        fixture
    }

    fn pin(&mut self, field: &str, path: &str, bytes: &[u8]) {
        fs::write(self.dir.join(path), bytes).unwrap();
        self.manifest[field] = json!({"path": path, "sha256": sha(bytes)});
    }

    fn reference(&mut self, label: &str, entries: Vec<Entry>) {
        self.pin(
            label,
            &format!("data/{label}.safetensors"),
            &safetensors(entries),
        );
    }

    fn open(&self) -> Result<BlockCase, String> {
        let path = self.dir.join("case.json");
        let bytes = serde_json::to_vec(&self.manifest).unwrap();
        fs::write(&path, &bytes).unwrap();
        BlockCase::open(&path, &sha(&bytes))
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.dir).unwrap();
    }
}

fn candidate(tap: Tap, post: u16) -> Vec<u8> {
    let mut bytes = vec![0; tap.candidate_bytes(1)];
    if tap == Tap::MhcAttnPost {
        bytes[..2].copy_from_slice(&post.to_le_bytes());
    } else if tap == Tap::RouterIds {
        for (slot, word) in bytes.chunks_exact_mut(4).enumerate() {
            // Deliberately reverse ordering, without changing selected experts.
            word.copy_from_slice(&(7 - (slot % 8) as i32).to_le_bytes());
        }
    }
    bytes
}

fn observe(case: &mut BlockCase, post: u16) {
    for tap in visible(case.layer).rev() {
        case.observe(tap, &candidate(tap, post)).unwrap();
    }
}

fn report(case: &BlockCase) -> (Option<Tap>, String) {
    let mut out = Vec::new();
    let first = case.report(&mut out, "synthetic").unwrap();
    (first, String::from_utf8(out).unwrap())
}

fn limits(layer: usize) -> Value {
    let mut limits = json!({});
    for tap in visible(layer) {
        limits[tap.name()] = if tap == Tap::RouterIds {
            json!({"set_mismatch": 0.01, "max_set_mismatch": 0.0625})
        } else {
            json!({"rel_l2": 0.0, "max_abs": 0.0})
        };
    }
    limits
}

#[test]
fn verified_handle_is_rewound_and_still_reads_original_after_path_replacement() {
    let fixture = Fixture::new(0, 128);
    let path = fixture.dir.join("data/block.fpack");
    let mut file = open_verified(&path, &sha(b"fixture pack")).unwrap();
    let replacement = fixture.dir.join("new");
    fs::write(&replacement, b"changed pack").unwrap();
    fs::rename(replacement, &path).unwrap();
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes, b"fixture pack");
    assert!(
        open_verified(&path, &sha(b"fixture pack"))
            .err()
            .unwrap()
            .contains("SHA-256 mismatch")
    );
    assert!(
        BlockCase::open(&path, &sha(b"fixture pack"))
            .err()
            .unwrap()
            .contains("SHA-256 mismatch")
    );
}

#[test]
fn dense_capture_reports_literal_distances_and_reads_inputs() {
    let fixture = Fixture::new(0, 128);
    let mut case = fixture.open().unwrap();
    let hidden = case.read_hidden().unwrap();
    assert_eq!(hidden.len(), 49152);
    assert_eq!(&hidden[..4], &[0x80, 0x3f, 0, 0]);
    let rope = case.read_rope().unwrap();
    assert_eq!(rope.len(), 512);
    assert_eq!(&rope[..4], &0.5f32.to_le_bytes());
    assert_eq!(case.read_modality().unwrap(), [2]);
    assert_eq!(
        case.pack.path,
        fixture.dir.canonicalize().unwrap().join("data/block.fpack")
    );
    let mut raw = Vec::new();
    open_verified(&case.pack_manifest.path, &case.pack_manifest.sha256)
        .unwrap()
        .read_to_end(&mut raw)
        .unwrap();
    assert_eq!(raw, b"{}");
    assert!(
        case.report(Vec::new(), "synthetic")
            .unwrap_err()
            .contains("tap.mhc_attn.post: missing observation")
    );

    observe(&mut case, 0x4080); // 4 vs A's 2
    let (first, out) = report(&case);
    assert_eq!(first, None);
    assert!(out.contains("mode=synthetic (measure-only)"));
    assert!(out.contains("tap.mhc_attn.post: candidate_vs_a(rel_l2=1.000000e0, max_abs=2.000000e0) | b_math_vs_a(rel_l2=5.000000e-1, max_abs=1.000000e0) | a_vs_fp32(rel_l2=5.000000e-1, max_abs=2.000000e0)"));
    let names: Vec<_> = out
        .lines()
        .skip(1)
        .map(|line| line.split_once(':').unwrap().0)
        .collect();
    assert_eq!(
        names,
        [
            "tap.mhc_attn.post",
            "tap.mhc_attn.res",
            "tap.mhc_attn.x",
            "tap.attn.sdpa_out",
            "tap.attn.out",
            "tap.after_attn",
            "tap.mhc_mlp.post",
            "tap.mhc_mlp.res",
            "tap.mhc_mlp.x",
            "tap.mlp.out",
            "output.hidden"
        ]
    );
    print!("{out}");
}

#[test]
fn either_float_limit_can_fail_and_first_failure_is_in_pipeline_order() {
    let mut fixture = Fixture::new(0, 128);
    fixture.manifest["limits"] = limits(0);
    let mut exact = fixture.open().unwrap();
    observe(&mut exact, 0x4000);
    let (first, out) = report(&exact);
    assert_eq!(first, None);
    assert!(out.contains("first_over_limit=none"));

    for (relative, maximum) in [(1.0, 1.5), (0.9, 2.0)] {
        fixture.manifest["limits"]["tap.mhc_attn.post"] =
            json!({"rel_l2": relative, "max_abs": maximum});
        let mut case = fixture.open().unwrap();
        for tap in visible(0).rev() {
            let mut value = candidate(tap, 0x4080);
            if tap == Tap::OutputHidden {
                value[..2].copy_from_slice(&0x3f80u16.to_le_bytes());
            }
            case.observe(tap, &value).unwrap();
        }
        let (first, out) = report(&case);
        assert_eq!(first, Some(Tap::MhcAttnPost));
        assert!(out.contains("first_over_limit=tap.mhc_attn.post"));
    }
}

#[test]
fn expert_capture_uses_id_sets_and_skips_only_fused_candidates() {
    let mut fixture = Fixture::new(2, 96);
    fixture.manifest["limits"] = limits(2);
    let mut case = fixture.open().unwrap();
    assert_eq!(case.read_rope().unwrap().len(), 384);
    observe(&mut case, 0x4000);
    let (first, out) = report(&case);
    assert_eq!(first, None);
    assert!(out.contains(
        "tap.moe.router_ids: candidate_vs_a(set_mismatch=0.000000e0, max_set_mismatch=0.000000e0)"
    ));
    for (name, kernel) in [
        ("tap.moe.router_scores", "magi2_moe_router_top8"),
        ("tap.mlp.shared_out", "magi2_w4a16_gemm"),
        ("tap.mlp.modality_out", "magi2_w4a16_gemm"),
    ] {
        let line = out.lines().find(|line| line.starts_with(name)).unwrap();
        assert!(line.contains(&format!("not visible, fused in {kernel}")));
        assert!(!line.contains("candidate_vs_a"));
    }
    let mut changed = fixture.open().unwrap();
    for tap in visible(2) {
        let mut bytes = candidate(tap, 0x4000);
        if tap == Tap::RouterIds {
            bytes[..4].copy_from_slice(&255i32.to_le_bytes()); // replace 7 in only one head
        }
        changed.observe(tap, &bytes).unwrap();
    }
    let (first, out) = report(&changed);
    assert_eq!(first, Some(Tap::RouterIds));
    assert!(out.contains("candidate_vs_a(set_mismatch=7.812500e-3, max_set_mismatch=1.250000e-1)"));
    print!("{out}");
}

#[test]
fn missing_shortened_and_exchanged_reference_files_are_rejected() {
    let fixture = Fixture::new(0, 128);
    let path = fixture.dir.join("data/bf16_b_math.safetensors");
    let full = fs::read(&path).unwrap();
    fs::remove_file(&path).unwrap();
    assert!(
        fixture
            .open()
            .err()
            .unwrap()
            .contains("resolve data/bf16_b_math.safetensors")
    );
    fs::write(&path, &full[..full.len() - 1]).unwrap();
    assert!(fixture.open().err().unwrap().contains("SHA-256 mismatch"));
    let a = fs::read(fixture.dir.join("data/bf16_a.safetensors")).unwrap();
    assert_eq!(a.len(), full.len());
    fs::write(&path, &a).unwrap();
    assert!(fixture.open().err().unwrap().contains("SHA-256 mismatch"));
}

#[test]
fn malformed_pinned_headers_and_tensors_are_rejected() {
    let mut fixture = Fixture::new(0, 128);
    fixture.pin("bf16_a", "bad.safetensors", &u64::MAX.to_le_bytes());
    assert!(
        fixture
            .open()
            .err()
            .unwrap()
            .contains("invalid safetensors header length")
    );
    let mut shortened = safetensors(entries(0, 0, 128));
    shortened.pop();
    fixture.pin("bf16_a", "bad.safetensors", &shortened);
    assert!(
        fixture
            .open()
            .err()
            .unwrap()
            .contains("output.hidden: invalid tensor byte range")
    );
    let overlap = br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    fixture.pin("bf16_a", "bad.safetensors", &from_header(overlap, &[0; 4]));
    assert!(
        fixture
            .open()
            .err()
            .unwrap()
            .contains("data ranges overlap or leave a hole")
    );

    let mut missing = entries(0, 0, 128);
    missing.retain(|entry| entry.name != "tap.attn.out");
    fixture.reference("bf16_a", missing);
    assert!(
        fixture
            .open()
            .err()
            .unwrap()
            .contains("tap.attn.out: missing tensor")
    );
    let mut exchanged = entries(0, 0, 128);
    let a = exchanged
        .iter()
        .position(|entry| entry.name == "tap.mhc_attn.post")
        .unwrap();
    let b = exchanged
        .iter()
        .position(|entry| entry.name == "tap.mhc_attn.res")
        .unwrap();
    exchanged[a].name = "tap.mhc_attn.res";
    exchanged[b].name = "tap.mhc_attn.post";
    fixture.reference("bf16_a", exchanged);
    assert!(
        fixture
            .open()
            .err()
            .unwrap()
            .contains("tap.mhc_attn.post: expected Bf16 with 1 rows and trailing shape [4]")
    );

    fixture.reference("bf16_a", entries(0, 2, 128));
    assert!(fixture.open().err().unwrap().contains("got F32 [1, 4]"));
}

#[test]
fn case_limits_and_relative_paths_fail_closed() {
    let mut fixture = Fixture::new(0, 128);
    fixture.manifest["limits"] = json!({});
    assert!(
        fixture
            .open()
            .err()
            .unwrap()
            .contains("missing limit for tap.mhc_attn.post")
    );
    fixture.manifest["limits"] = limits(0);
    fixture.manifest["limits"]["tap.mhc_attn.post"]["rel_l2"] = json!(-1);
    assert!(
        fixture
            .open()
            .err()
            .unwrap()
            .contains("must be finite and nonnegative")
    );
    fixture.manifest["limits"] = limits(0);
    fixture.manifest["pack"]["path"] = json!("../outside.fpack");
    assert!(
        fixture
            .open()
            .err()
            .unwrap()
            .contains("relative case path without traversal")
    );
}

#[test]
fn invalid_input_and_nonfinite_observations_are_rejected() {
    let mut fixture = Fixture::new(0, 128);
    let mut case = fixture.open().unwrap();
    let odd_bf16 = [0x80, 0x3f, 0xff]; // 1.0, followed by a dangling byte
    assert!(
        case.observe(Tap::MhcAttnPost, &odd_bf16)
            .unwrap_err()
            .contains("expected 8 candidate bytes, got 3")
    );
    let nan = candidate(Tap::MhcAttnPost, 0x7fc0);
    assert!(
        case.observe(Tap::MhcAttnPost, &nan)
            .unwrap_err()
            .contains("nonfinite candidate value at element 0")
    );

    let mut other = entries(0, 1, 128);
    let post = other
        .iter_mut()
        .find(|entry| entry.name == "tap.mhc_attn.post")
        .unwrap();
    post.bytes[..2].copy_from_slice(&0x7f80u16.to_le_bytes());
    fixture.reference("bf16_b_math", other);
    let mut case = fixture.open().unwrap();
    assert!(
        case.observe(Tap::MhcAttnPost, &candidate(Tap::MhcAttnPost, 0x4000))
            .unwrap_err()
            .contains("nonfinite bf16_b_math value at element 0")
    );

    fixture.reference("bf16_b_math", entries(0, 1, 96));
    assert!(
        fixture
            .open()
            .unwrap()
            .read_rope()
            .unwrap_err()
            .contains("input shape differs from BF16 A")
    );
    for (i, label) in REFERENCES.into_iter().enumerate() {
        let mut bad_modality = entries(0, i, 128);
        let modality = bad_modality
            .iter_mut()
            .find(|entry| entry.name == "input.modality")
            .unwrap();
        modality.bytes.copy_from_slice(&3i64.to_le_bytes());
        fixture.reference(label, bad_modality);
    }
    assert!(
        fixture
            .open()
            .unwrap()
            .read_modality()
            .unwrap_err()
            .contains("invalid modality 3 at row 0")
    );
}
