use std::{
    fs,
    io::Read,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

use fuego_magi2::{
    check::{BlockCase, Tap, open_verified},
    config::AttentionTier,
};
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

    fn write_case(&self) -> (PathBuf, String) {
        let path = self.dir.join("case.json");
        let bytes = serde_json::to_vec(&self.manifest).unwrap();
        fs::write(&path, &bytes).unwrap();
        (path, sha(&bytes))
    }

    fn open(&self) -> Result<BlockCase, String> {
        let (path, sha) = self.write_case();
        BlockCase::open(&path, &sha)
    }

    fn original_limits(&self) -> Output {
        let (path, sha) = self.write_case();
        Command::new(env!("CARGO_BIN_EXE_fuego-magi2-original-limits"))
            .arg(path)
            .arg(sha)
            .output()
            .unwrap()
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
    let first = case.report(&mut out, "synthetic").unwrap().first_over_limit;
    (first, String::from_utf8(out).unwrap())
}

fn json_report(case: &BlockCase, fixture: &Fixture) -> (Option<Tap>, String) {
    let mut out = Vec::new();
    let digest = sha(&serde_json::to_vec(&fixture.manifest).unwrap());
    let first = case.report_json(&mut out, "synthetic", &digest).unwrap().first_over_limit;
    (first, String::from_utf8(out).unwrap())
}

fn json_tap(report: &Value, tap: Tap) -> &Value {
    report["taps"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["name"] == tap.name())
        .unwrap()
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
fn original_limits_use_larger_scatter_and_bf16_spacing_without_a_pack() {
    let mut fixture = Fixture::new(2, 96);
    for (source, role) in REFERENCES.into_iter().enumerate() {
        let mut capture = entries(2, source, 96);
        let res = capture.iter_mut().find(|e| e.name == "tap.mhc_attn.res").unwrap();
        if source == 2 {
            res.bytes[..4].copy_from_slice(&(-256.0f32).to_le_bytes());
        } else {
            res.bytes[..2].copy_from_slice(&0xc380u16.to_le_bytes()); // -256 in BF16
        }
        if source == 1 {
            let ids = capture.iter_mut().find(|e| e.name == "tap.moe.router_ids").unwrap();
            ids.bytes[..8].copy_from_slice(&255i64.to_le_bytes());
        }
        fixture.reference(role, capture);
    }
    fs::remove_file(fixture.dir.join("data/block.fpack")).unwrap();
    fs::remove_file(fixture.dir.join("data/manifest.json")).unwrap();
    let output = fixture.original_limits();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
    let scatter = &receipt["scatter"];
    assert_eq!(scatter["tap.mhc_attn.post"]["b_math_vs_a"], json!({"rel_l2": 0.5, "max_abs": 1.0}));
    assert_eq!(scatter["tap.mhc_attn.post"]["a_vs_fp32"], json!({"rel_l2": 0.5, "max_abs": 2.0}));
    assert_eq!(scatter["tap.mhc_attn.res"]["bf16_a_max_abs"], 256.0);
    assert_eq!(scatter["tap.moe.router_ids"]["bf16_a_max_abs"], 7.0);
    let limits = &receipt["limits"];
    assert_eq!(limits["tap.mhc_attn.post"], json!({"rel_l2": 0.625, "max_abs": 2.5}));
    assert_eq!(limits["tap.mhc_attn.res"], json!({"rel_l2": 0.0, "max_abs": 2.0}));
    assert_eq!(limits["tap.moe.router_ids"], json!({"set_mismatch": 0.009765625, "max_set_mismatch": 0.15625}));
    assert_eq!(limits["tap.moe.router_wts"], json!({"rel_l2": 0.0, "max_abs": 0.0}));
    assert!(scatter.get("tap.moe.router_scores").is_some());
    assert!(limits.get("tap.moe.router_scores").is_none());
    let fp32 = &receipt["limits_vs_fp32"];
    assert_eq!(fp32["tap.mhc_attn.post"], json!({"rel_l2": 0.625, "max_abs": 2.5}));
    assert_eq!(fp32["tap.mhc_attn.res"], json!({"rel_l2": 0.0, "max_abs": 2.0}));
    assert_eq!(fp32["tap.moe.router_ids"], json!({"set_mismatch": 0.0, "max_set_mismatch": 0.0}));
    assert!(fp32.get("tap.moe.router_scores").is_none());
    fixture.pin("pack", "data/block.fpack", b"fixture pack");
    fixture.pin("pack_manifest", "data/manifest.json", b"{}");
    fixture.manifest["limits"] = limits.clone();
    let mut case = fixture.open().unwrap();
    for tap in visible(2) {
        let mut bytes = candidate(tap, 0x4000);
        if tap == Tap::MhcAttnRes {
            bytes[..2].copy_from_slice(&0xc381u16.to_le_bytes()); // -258, one step from A
        }
        case.observe(tap, &bytes).unwrap();
    }
    // A one-step difference still fails the independent zero relative limit.
    assert_eq!(report(&case).0, Some(Tap::MhcAttnRes));
}

#[test]
fn original_limits_refuse_candidate_missing_tap_and_nan() {
    let mut fixture = Fixture::new(0, 96);
    let fail = |fixture: &Fixture, expected: &str| {
        let output = fixture.original_limits();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        let error = String::from_utf8(output.stderr).unwrap();
        assert!(error.contains(expected), "{error}");
    };

    let path = fixture.dir.join("data/bf16_b_math.safetensors");
    let trusted_original = fs::read(&path).unwrap();
    let mut other = entries(0, 1, 96);
    other.iter_mut().find(|e| e.name == "tap.mhc_attn.post").unwrap()
        .bytes[..2].copy_from_slice(&0x4080u16.to_le_bytes());
    fs::write(&path, safetensors(other)).unwrap(); // Candidate swapped under the original filename.
    fail(&fixture, "SHA-256 mismatch");
    fs::write(&path, trusted_original).unwrap();

    let mut other = entries(0, 1, 96);
    other.retain(|entry| entry.name != "tap.attn.out");
    fixture.reference("bf16_b_math", other);
    fail(&fixture, "tap.attn.out: missing tensor");

    let mut other = entries(0, 1, 96);
    other.iter_mut().find(|e| e.name == "tap.mhc_attn.post").unwrap()
        .bytes[..2].copy_from_slice(&0x7fc0u16.to_le_bytes());
    fixture.reference("bf16_b_math", other);
    fail(&fixture, "nonfinite bf16_b_math value");
}

#[test]
fn independent_limits_report_both_first_failures_and_either_can_fail() {
    let mut fixture = Fixture::new(0, 96);
    for (fail_a, fail_fp32) in [(true, false), (false, true), (true, true), (false, false)] {
        let mut a = limits(0);
        let mut f = limits(0);
        a["tap.mhc_attn.post"] = json!({
            "rel_l2": if fail_a { 0.0 } else { 1.0 }, "max_abs": 2.0,
        });
        a["tap.attn.sdpa_out"] = json!({"rel_l2": 1.0, "max_abs": 1.0});
        f["tap.mhc_attn.post"] = json!({"rel_l2": 0.0, "max_abs": 0.0});
        f["tap.attn.sdpa_out"] = json!({
            "rel_l2": 1.0, "max_abs": if fail_fp32 { 0.0 } else { 1.0 },
        });
        fixture.manifest["limits"] = a;
        fixture.manifest["limits_vs_fp32"] = f;
        let mut case = fixture.open().unwrap();
        for tap in visible(0).rev() {
            let mut value = candidate(tap, 0x4080);
            if tap == Tap::SdpaOut {
                value[..2].copy_from_slice(&0x3f80u16.to_le_bytes());
            }
            case.observe(tap, &value).unwrap();
        }
        let mut text = Vec::new();
        let mode = AttentionTier::SolSparse { alpha: 1000 }.label();
        let verdicts = case.report(&mut text, mode).unwrap();
        assert_eq!(verdicts.first_over_limit, fail_a.then_some(Tap::MhcAttnPost));
        assert_eq!(verdicts.first_over_limit_vs_fp32, fail_fp32.then_some(Tap::SdpaOut));
        let (_, receipt) = json_report(&case, &fixture);
        let receipt: Value = serde_json::from_str(&receipt).unwrap();
        assert_eq!(receipt["first_over_limit"], if fail_a { json!("tap.mhc_attn.post") } else { Value::Null });
        assert_eq!(receipt["first_over_limit_vs_fp32"], if fail_fp32 { json!("tap.attn.sdpa_out") } else { Value::Null });
        assert_eq!(json_tap(&receipt, Tap::MhcAttnPost)["verdict_vs_fp32"], "pass");
        assert_eq!(json_tap(&receipt, Tap::SdpaOut)["verdict"], "pass");
        let text = String::from_utf8(text).unwrap();
        assert!(text.contains(if fail_fp32 { "first_over_limit_vs_fp32=tap.attn.sdpa_out" } else { "first_over_limit_vs_fp32=none" }));
        let policy = "Rule 2 was fixed after seeing the development values, before input 3 was available.";
        assert_eq!(text.lines().last(), Some(format!("{policy} | {mode}").as_str()));
        assert_eq!(receipt["fp32_limit_policy"], policy);
        assert!(receipt.get("status").is_none()); // Keep the sealed dual-rule receipt schema.
        let (exit, message) = match (fail_a, fail_fp32) {
            (false, false) => (0, None),
            (true, false) => (1, Some("synthetic: rule 1 (BF16 A) first tap over limit: tap.mhc_attn.post")),
            (false, true) => (1, Some("synthetic: rule 2 (FP32) first tap over limit: tap.attn.sdpa_out")),
            (true, true) => (1, Some("synthetic: rule 1 (BF16 A) first tap over limit: tap.mhc_attn.post; rule 2 (FP32) first tap over limit: tap.attn.sdpa_out")),
        };
        assert_eq!(verdicts.status() as i32, exit);
        assert_eq!(verdicts.over_limit_message("synthetic").as_deref(), message);
    }
}

#[test]
fn worst_float_values_use_row_and_flat_column_and_keep_first_tie() {
    let mut fixture = Fixture::new(0, 96);
    fixture.manifest["rows"] = json!(2);
    for (source, role) in REFERENCES.into_iter().enumerate() {
        let mut capture = entries(0, source, 96);
        for entry in &mut capture {
            entry.shape[0] = 2;
            entry.bytes.resize(2 * entry.bytes.len(), 0);
        }
        let x = capture.iter_mut().find(|e| e.name == "tap.mhc_attn.x").unwrap();
        for offset in [7, 6149, 6150] {
            if source == 2 {
                let value: f32 = if offset == 7 { -4.0 } else { 5.0 };
                x.bytes[4 * offset..4 * offset + 4].copy_from_slice(&value.to_le_bytes());
            } else {
                let value: u16 = match (source, offset) {
                    (0, 7) | (1, 6149 | 6150) => 0x4000, // 2
                    (1, 7) => 0x4040, // 3
                    _ => 0x3f80, // 1
                };
                x.bytes[2 * offset..2 * offset + 2].copy_from_slice(&value.to_le_bytes());
            }
        }
        fixture.reference(role, capture);
    }
    let mut case = fixture.open().unwrap();
    for tap in visible(0) {
        let mut value = vec![0; tap.candidate_bytes(2)];
        if tap == Tap::MhcAttnX {
            for (offset, bits) in [(7, 0x4000u16), (6149, 0x40a0), (6150, 0x40a0)] {
                value[2 * offset..2 * offset + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        case.observe(tap, &value).unwrap();
    }
    let (_, receipt) = json_report(&case, &fixture);
    let receipt: Value = serde_json::from_str(&receipt).unwrap();
    let x = json_tap(&receipt, Tap::MhcAttnX);
    assert_eq!(x["worst_vs_a"], json!({
        "row": 1, "column": 5, "bf16_a": 1.0, "bf16_b_math": 2.0, "fp32": 5.0, "candidate": 5.0,
    }));
    assert_eq!(x["worst_vs_fp32"], json!({
        "row": 0, "column": 7, "bf16_a": 2.0, "bf16_b_math": 3.0, "fp32": -4.0, "candidate": 2.0,
    }));
    assert!(report(&case).1.contains("worst_vs_a(row=1, column=5, A=1, MATH=2, FP32=5, candidate=5)"));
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

    let mut json = Vec::new();
    let digest = sha(&fs::read(fixture.dir.join("case.json")).unwrap());
    assert!(
        case.report_json(&mut json, "synthetic", &digest)
            .unwrap_err()
            .contains("tap.mhc_attn.post: missing observation")
    );
    assert!(json.is_empty());

    observe(&mut case, 0x40a0); // 5 vs A's 2 and FP32's 4
    let (first, out) = report(&case);
    assert_eq!(first, None);
    let mut raw = Vec::new();
    let verdicts = case.report_json(&mut raw, "synthetic", &digest).unwrap();
    assert_eq!(verdicts.first_over_limit, first);
    assert_eq!(verdicts.status() as i32, 3);
    let receipt: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(receipt["policy"], "measure-only");
    assert_eq!(receipt["status"], "measured, not a proof");
    assert_eq!(receipt["first_over_limit"], Value::Null);
    let tap = json_tap(&receipt, Tap::MhcAttnPost);
    assert_eq!(
        tap["candidate_vs_a"],
        json!({"rel_l2": 1.5, "max_abs": 3.0})
    );
    assert_eq!(
        tap["candidate_vs_fp32"],
        json!({"rel_l2": 0.25, "max_abs": 1.0})
    );
    assert!(tap.get("limit").is_none());
    assert!(tap.get("verdict").is_none());
    assert!(out.contains("mode=synthetic (measure-only); measured, not a proof"));
    assert!(out.contains("tap.mhc_attn.post: candidate_vs_a(rel_l2=1.500000e0, max_abs=3.000000e0) | b_math_vs_a(rel_l2=5.000000e-1, max_abs=1.000000e0) | a_vs_fp32(rel_l2=5.000000e-1, max_abs=2.000000e0) | candidate_vs_fp32(rel_l2=2.500000e-1, max_abs=1.000000e0)"));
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
    let mut out = Vec::new();
    let verdicts = exact.report(&mut out, "synthetic").unwrap();
    assert_eq!(verdicts.first_over_limit, None);
    assert_eq!(verdicts.status() as i32, 3);
    let out = String::from_utf8(out).unwrap();
    assert!(out.contains("first_over_limit=none"));
    assert!(out.contains("measured, not a proof"));

    for (relative, maximum, expected) in [
        (1.0, 1.5, Tap::MhcAttnPost),
        (0.99999997, 2.0, Tap::MhcAttnPost),
        (1.0, 2.0, Tap::OutputHidden),
    ] {
        fixture.manifest["limits"]["tap.mhc_attn.post"] =
            json!({"rel_l2": relative, "max_abs": maximum});
        let mut case = fixture.open().unwrap();
        for tap in visible(0).rev() {
            let mut value = candidate(tap, 0x4080);
            if tap == Tap::OutputHidden {
                value[..4].copy_from_slice(&[0x80, 0x3f, 0, 0x40]); // 1, 2 vs zero
            }
            case.observe(tap, &value).unwrap();
        }
        let mut out = Vec::new();
        let verdicts = case.report(&mut out, "synthetic").unwrap();
        assert_eq!(verdicts.first_over_limit, Some(expected));
        assert_eq!(verdicts.status() as i32, 1);
        assert_eq!(
            verdicts.over_limit_message("synthetic").unwrap(),
            format!("synthetic: rule 1 (BF16 A) first tap over limit: {}", expected.name())
        );
        let out = String::from_utf8(out).unwrap();
        assert!(out.contains(&format!("first_over_limit={}", expected.name())));
        let (json_first, raw) = json_report(&case, &fixture);
        assert_eq!(json_first, Some(expected));
        let receipt: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(receipt["first_over_limit"], expected.name());
        let post = json_tap(&receipt, Tap::MhcAttnPost);
        assert!((post["limit"]["rel_l2"].as_f64().unwrap() - relative).abs() < 1e-15);
        assert_eq!(post["limit"]["max_abs"], maximum);
        assert_eq!(
            post["verdict"],
            if expected == Tap::MhcAttnPost {
                "OVER"
            } else {
                "pass"
            }
        );
        let hidden = json_tap(&receipt, Tap::OutputHidden);
        assert_eq!(hidden["verdict"], "OVER");
        let relative = hidden["candidate_vs_a"]["rel_l2"].as_f64().unwrap();
        assert!((relative - 5.0_f64.sqrt()).abs() < 1e-14);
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
    let (json_first, raw) = json_report(&changed, &fixture);
    assert_eq!(json_first, first);
    let receipt: Value = serde_json::from_str(&raw).unwrap();
    let ids = json_tap(&receipt, Tap::RouterIds);
    assert_eq!(
        ids["candidate_vs_a"],
        json!({"set_mismatch": 0.0078125, "max_set_mismatch": 0.125})
    );
    assert_eq!(
        ids["limit"],
        json!({"set_mismatch": 0.01, "max_set_mismatch": 0.0625})
    );
    assert_eq!(ids["verdict"], "OVER");
    assert_eq!(
        ids["candidate_vs_fp32"],
        json!({"set_mismatch": 0.0078125, "max_set_mismatch": 0.125})
    );
    print!("{out}");
}

#[test]
fn fp32_only_is_a_measurement_unless_a_tap_exceeds_the_limit() {
    let mut fixture = Fixture::new(0, 96);
    fixture.manifest["limits_vs_fp32"] = limits(0);
    let (path, digest) = fixture.write_case();
    for (post, exit, over) in [(0x4080, 3, None), (0x4000, 1, Some(Tap::MhcAttnPost))] {
        let mut case = BlockCase::open(&path, &digest).unwrap();
        observe(&mut case, post);
        let mut out = Vec::new();
        let verdicts = case.report_json(&mut out, "synthetic", &digest).unwrap();
        assert_eq!(verdicts.status() as i32, exit);
        assert_eq!(verdicts.first_over_limit, None);
        assert_eq!(verdicts.first_over_limit_vs_fp32, over);
        assert_eq!(
            verdicts.over_limit_message("synthetic").as_deref(),
            over.map(|_| "synthetic: rule 2 (FP32) first tap over limit: tap.mhc_attn.post")
        );
        let receipt: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(receipt["policy"], "FP32 limits configured");
        assert_eq!(receipt["first_over_limit_vs_fp32"], json!(over.map(Tap::name)));
        if over.is_none() {
            assert_eq!(receipt["status"], "measured, not a proof");
        } else {
            assert!(receipt.get("status").is_none());
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn check_block_cli_errors_exit_two_without_a_comparison_receipt() {
    let binary = env!("CARGO_BIN_EXE_fuego-magi2");
    let usage = Command::new(binary).arg("check-block").output().unwrap();
    assert_eq!(usage.status.code(), Some(2));
    assert!(usage.stdout.is_empty());
    assert!(String::from_utf8_lossy(&usage.stderr).contains("Usage: fuego-magi2 check-block"));

    let fixture = Fixture::new(0, 96);
    let (path, _) = fixture.write_case();
    let bad_digest = Command::new(binary)
        .arg("check-block")
        .arg(path)
        .arg("0".repeat(64))
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(bad_digest.status.code(), Some(2));
    assert!(bad_digest.stdout.is_empty());
    assert!(String::from_utf8_lossy(&bad_digest.stderr).contains("SHA-256 mismatch"));
}

#[test]
fn json_capture_pins_observed_bytes_and_preserves_fused_reference_scatter() {
    let mut fixture = Fixture::new(2, 96);
    fixture.manifest["limits"] = limits(2);
    for (source, value) in [(1, 1.0_f32), (2, 2.0_f32)] {
        let mut reference = entries(2, source, 96);
        let scores = reference
            .iter_mut()
            .find(|entry| entry.name == Tap::RouterScores.name())
            .unwrap();
        scores.bytes[..4].copy_from_slice(&value.to_le_bytes());
        fixture.reference(REFERENCES[source], reference);
    }

    let mut case = fixture.open().unwrap();
    observe(&mut case, 0x4000);
    let (first, raw) = json_report(&case, &fixture);
    assert_eq!(first, None);
    let receipt: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(raw.lines().count(), 1);
    assert_eq!(receipt["layer"], 2);
    assert_eq!(receipt["rows"], 1);
    assert_eq!(receipt["mode"], "synthetic");
    assert_eq!(receipt["policy"], "limits configured");
    assert_eq!(receipt["first_over_limit"], Value::Null);
    assert_eq!(
        receipt["case_sha256"],
        sha(&fs::read(fixture.dir.join("case.json")).unwrap())
    );
    assert!(!raw.contains(fixture.dir.to_str().unwrap()));
    assert!(!raw.contains("case.json"));
    for label in REFERENCES.into_iter().chain(["pack", "pack_manifest"]) {
        assert_eq!(
            receipt[format!("{label}_sha256")],
            fixture.manifest[label]["sha256"]
        );
        assert!(!raw.contains(fixture.manifest[label]["path"].as_str().unwrap()));
    }
    let names: Vec<_> = receipt["taps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tap| tap["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, taps(2).map(|(_, name, _)| name).collect::<Vec<_>>());

    let scores = json_tap(&receipt, Tap::RouterScores);
    assert_eq!(
        scores["not_visible"],
        "fused in magi2_moe_router_top8 (sigmoid and bias feed selection)"
    );
    assert_eq!(
        scores["b_math_vs_a"],
        json!({"rel_l2": 1.0, "max_abs": 1.0})
    );
    assert_eq!(scores["a_vs_fp32"], json!({"rel_l2": 1.0, "max_abs": 2.0}));
    for tap in [Tap::RouterScores, Tap::SharedOut, Tap::ModalityOut] {
        let item = json_tap(&receipt, tap);
        assert!(item["not_visible"].as_str().unwrap().starts_with("fused in "));
        for key in [
            "candidate_sha256", "candidate_vs_a", "candidate_vs_fp32", "worst_vs_a", "worst_vs_fp32",
            "limit", "verdict", "limit_vs_fp32", "verdict_vs_fp32",
        ] {
            assert!(item.get(key).is_none());
        }
    }
    assert_eq!(
        json_tap(&receipt, Tap::RouterIds)["candidate_sha256"],
        "adb2145c85503e34934772d6c2dc6ad437c7f3a647b8b215d875dfa0ab8d7061"
    );
    let hidden = json_tap(&receipt, Tap::OutputHidden);
    assert_eq!(
        hidden["candidate_sha256"],
        "2aae7dc846aaf25f1cadf55f1666862046c6db9d65d84bdc07fa039dac405606"
    );
    assert_eq!(hidden["verdict"], "pass");

    let mut repeat = fixture.open().unwrap();
    observe(&mut repeat, 0x4000);
    assert_eq!(json_report(&repeat, &fixture), (first, raw));

    let mut changed = fixture.open().unwrap();
    for tap in visible(2).rev() {
        let mut value = candidate(tap, 0x4000);
        if tap == Tap::OutputHidden {
            value[0] = 1;
        }
        changed.observe(tap, &value).unwrap();
    }
    let (first, raw) = json_report(&changed, &fixture);
    assert_eq!(first, Some(Tap::OutputHidden));
    let changed: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(
        json_tap(&changed, Tap::OutputHidden)["candidate_sha256"],
        "f0b7137d641a066b976b412ec57293b101b390bb45312b7e0af263819a3b30f5"
    );
    for tap in visible(2).filter(|&tap| tap != Tap::OutputHidden) {
        assert_eq!(
            json_tap(&changed, tap)["candidate_sha256"],
            json_tap(&receipt, tap)["candidate_sha256"]
        );
    }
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
