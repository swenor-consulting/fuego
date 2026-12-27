use crate::safetensors::SafetensorsStore;
use fuego_rdma::RdmaGroup;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const REPACK_HELP: &str = "pack it again from the original snapshot with scripts/shard_ds1214_tp4.py";
const TAG: &str = "fuego_checkpoint";

#[derive(Debug)]
struct Identity {
    index_sha256: String,
    commit: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Stamp {
    index_sha256: String,
    commit: Option<String>,
    rank: usize,
    tp_size: usize,
}

#[derive(Debug, Serialize)]
pub struct DeepSeekCheckpoint {
    index_sha256: String,
    attested_commit: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    release: Option<String>,
}

#[derive(Deserialize)]
struct Release<'a> {
    release: &'a str,
    engram_token_map_sha256: Option<&'a str>,
}

fn release(index: &str) -> Option<&'static Release<'static>> {
    use std::{collections::BTreeMap, sync::LazyLock};
    static RELEASES: LazyLock<BTreeMap<&'static str, Release<'static>>> = LazyLock::new(|| {
        serde_json::from_str(include_str!("../deepseek_releases.json")).expect("built-in release table")
    });
    RELEASES.get(index)
}

impl DeepSeekCheckpoint {
    fn from_complete(identity: Identity) -> Option<Self> {
        let release = release(&identity.index_sha256).map(|row| row.release.to_owned());
        Some(Self { index_sha256: identity.index_sha256, attested_commit: identity.commit?, release })
    }
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[derive(Debug, Default)]
pub(crate) struct Report {
    identity: Option<Identity>,
    missing: bool,
    linked_tables: bool,
}

impl Report {
    fn observe_stamp(
        &mut self,
        stamp: Option<&Stamp>,
        component: &str,
        rank: usize,
        tp_size: usize,
    ) -> Result<(), String> {
        let Some(stamp) = stamp else {
            self.missing = true;
            return Ok(());
        };
        if (stamp.rank, stamp.tp_size) != (rank, tp_size) {
            return Err(format!(
                "{component}: DeepSeek checkpoint stamped for rank {} of {}, expected rank {rank} of {tp_size}",
                stamp.rank, stamp.tp_size,
            ));
        }
        self.observe(&stamp.index_sha256, stamp.commit.as_deref(), component)
    }

    fn observe(&mut self, index_sha256: &str, commit: Option<&str>, component: &str) -> Result<(), String> {
        if !is_hex(index_sha256, 64) || commit.is_some_and(|c| !is_hex(c, 40)) {
            return Err(format!("{component}: invalid DeepSeek checkpoint identity"));
        }
        self.missing |= commit.is_none();
        if let Some(first) = self.identity.as_mut() {
            if first.index_sha256 != index_sha256
                || matches!((first.commit.as_deref(), commit), (Some(a), Some(b)) if a != b)
            {
                return Err(format!(
                    "{component}: DeepSeek checkpoint mismatch: expected {first:?}, got index {index_sha256} commit {commit:?}",
                ));
            }
            if first.commit.is_none() {
                first.commit = commit.map(str::to_owned);
            }
        } else {
            self.identity = Some(Identity { index_sha256: index_sha256.to_owned(), commit: commit.map(str::to_owned) });
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct SourceManifest<'a> {
    #[serde(borrow)]
    sha256: JsonDigests<'a>,
}

#[derive(Deserialize)]
struct JsonDigests<'a> {
    #[serde(rename = "model.safetensors.index.json")]
    index: &'a str,
    #[serde(rename = "config.json")]
    config: &'a str,
    #[serde(rename = "tokenizer.json")]
    tokenizer: &'a str,
}

fn hex_digest(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(64);
    for byte in bytes {
        write!(hex, "{byte:02x}").expect("writing to a String");
    }
    hex
}

fn json_digest(bytes: &[u8]) -> String {
    hex_digest(&Sha256::digest(bytes))
}

impl Report {
    fn verify_engram_token_map(&mut self, rank: usize, token_map: &[i64], expected: &str) {
        // SHA-256 of the IDs in tokenizer order as signed 64-bit little-endian
        // integers, regardless of whitespace, metadata or key order in the sidecar.
        let mut digest = Sha256::new();
        for id in token_map {
            digest.update(id.to_le_bytes());
        }
        if hex_digest(&digest.finalize()) != expected {
            self.missing = true;
            eprintln!("[fuego] warning: DeepSeek release unknown: rank {rank} engram_token_map.json does not match the known release; {REPACK_HELP}");
        }
    }

    fn check_json(
        &mut self,
        manifest: &JsonDigests<'_>,
        config: &[u8],
        tokenizer: Option<&[u8]>,
    ) -> impl Iterator<Item = &'static str> {
        let is_1214 = self.identity.as_ref().is_some_and(|id| id.index_sha256 == manifest.index);
        let config_mismatch = is_1214 && json_digest(config) != manifest.config;
        let tokenizer_mismatch = is_1214 && tokenizer.is_some_and(|bytes| json_digest(bytes) != manifest.tokenizer);
        self.missing |= config_mismatch || tokenizer_mismatch;
        [config_mismatch.then_some("config.json"), tokenizer_mismatch.then_some("tokenizer.json")]
            .into_iter().flatten()
    }

    pub(crate) fn verify_serving_json(&mut self, rank: usize, config: &[u8], tokenizer: Option<&[u8]>) {
        let manifest: SourceManifest<'_> = serde_json::from_str(include_str!("../deepseek_1214_manifest.json"))
            .expect("built-in 1214 checkpoint manifest");
        for name in self.check_json(&manifest.sha256, config, tokenizer) {
            eprintln!("[fuego] warning: DeepSeek release unknown: rank {rank} {name} does not match the official 1214 manifest; {REPACK_HELP}");
        }
    }
}

#[derive(Default, Deserialize)]
struct IndexMetadata {
    fuego_checkpoint: Option<Stamp>,
}

pub(crate) fn inspect(
    store: &SafetensorsStore,
    engram: Option<&crate::engram::EngramCheckpoint>,
    dspark: bool,
    rank: usize,
    tp_size: usize,
) -> Result<Report, String> {
    let metadata = store.index_metadata().map(IndexMetadata::deserialize).transpose()
        .map_err(|e| format!("model.safetensors.index.json: {e}"))?.unwrap_or_default();
    let table = engram.is_some_and(|checkpoint| checkpoint.has_table);
    let mut report = Report {
        missing: store.missing_checkpoint_files(dspark, engram.is_some(), table),
        ..Report::default()
    };
    report.observe_stamp(metadata.fuego_checkpoint.as_ref(), "model.safetensors.index.json", rank, tp_size)?;
    for (name, embedded, linked_table) in store.checkpoint_files(dspark, engram.is_some(), table) {
        let stamp = embedded.map(|value| {
            let text = value.as_str().ok_or_else(|| format!("{name}: invalid {TAG} metadata"))?;
            serde_json::from_str::<Stamp>(text).map_err(|e| format!("{name}: invalid {TAG}: {e}"))
        }).transpose()?;
        report.observe_stamp(stamp.as_ref(), name, rank, tp_size)?;
        report.linked_tables |= linked_table;
    }
    if let Some(engram) = engram {
        report.observe_stamp(engram.map.fuego_checkpoint.as_ref(), "engram_token_map.json", rank, tp_size)?;
        if engram.has_table {
            let expected = report.identity.as_ref().and_then(|id| release(&id.index_sha256))
                .and_then(|row| row.engram_token_map_sha256);
            if let Some(expected) = expected {
                report.verify_engram_token_map(rank, &engram.map.token_map, expected);
            }
        }
    }
    Ok(report)
}

// One fixed-width RDMA report per rank: flags, 64 hex digest bytes,
// 40 hex commit bytes, and padding to a word boundary. Empty fields are zero.
const WORDS: usize = 27;
const MISSING_STAMP: u8 = 1;

type Wire = [(u32, f32); WORDS];

fn encode(report: &Report) -> Wire {
    let mut bytes = [0; WORDS * 4];
    if report.missing {
        bytes[0] |= MISSING_STAMP;
    }
    if let Some(id) = &report.identity {
        bytes[1..65].copy_from_slice(id.index_sha256.as_bytes());
        if let Some(commit) = &id.commit {
            bytes[65..105].copy_from_slice(commit.as_bytes());
        }
    }
    std::array::from_fn(|i| (u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()), 0.0))
}

fn decode(wire: &[(u32, f32)]) -> [u8; WORDS * 4] {
    let mut bytes = [0; WORDS * 4];
    for (word, &(id, _)) in bytes.chunks_exact_mut(4).zip(wire) {
        word.copy_from_slice(&id.to_le_bytes());
    }
    bytes
}

fn consensus(wire: &[(u32, f32)]) -> Result<(Option<DeepSeekCheckpoint>, Option<String>), String> {
    let mut combined = Report::default();
    let mut missing = Vec::new();
    for (rank, rank_report) in wire.chunks_exact(WORDS).enumerate() {
        let bytes = decode(rank_report);
        if bytes[0] & MISSING_STAMP != 0 || bytes[1] == 0 || bytes[65] == 0 {
            missing.push(rank);
        }
        if bytes[1] != 0 {
            let field = |data| std::str::from_utf8(data).map_err(|_| format!("rank {rank}: invalid DeepSeek checkpoint report"));
            let commit = (bytes[65] != 0).then(|| field(&bytes[65..105])).transpose()?;
            combined.observe(field(&bytes[1..65])?, commit, &format!("rank {rank}"))?;
        }
    }
    if !missing.is_empty() {
        return Ok((None, Some(format!("DeepSeek release unknown: checkpoint stamps missing or incomplete on ranks {missing:?}; {REPACK_HELP}"))));
    }
    Ok((combined.identity.and_then(DeepSeekCheckpoint::from_complete), None))
}

pub(crate) fn agree(report: &Report, rdma: Option<&mut RdmaGroup>, rank: usize) -> Result<Option<DeepSeekCheckpoint>, String> {
    let local = encode(report);
    let (checkpoint, warning) = if let Some(grp) = rdma {
        let ranks = grp.allgather_topk_batch_f32(&local, 0);
        grp.exchange_reuse_credits();
        consensus(&ranks)?
    } else {
        consensus(&local)?
    };
    if rank == 0 {
        if let Some(warning) = warning {
            eprintln!("[fuego] warning: {warning}");
        }
    }
    if report.linked_tables {
        eprintln!("[fuego] warning: DeepSeek checkpoint rank {rank}: Engram tables are linked and not stamped; pack them as a copy to have the release attested");
    }
    Ok(checkpoint)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(digest: &str, commit: Option<&str>) -> Report {
        let mut report = Report::default();
        report.observe(digest, commit, "test shard").unwrap();
        report
    }

    #[test]
    fn startup_consensus_refuses_mixed_ranks_even_with_legacy_rank() {
        let original = report(&"a".repeat(64), Some(&"1".repeat(40)));
        let other = report(&"b".repeat(64), None);
        // Every rank receives this same rank-ordered gather result.
        let gathered = [encode(&original), encode(&original), encode(&Report::default()), encode(&other)].concat();
        let err = consensus(&gathered).unwrap_err();
        assert!(err.contains("rank 3") && err.contains("checkpoint mismatch"));
        let conflicting = report(&"a".repeat(64), Some(&"2".repeat(40)));
        assert!(consensus(&[encode(&original), encode(&Report::default()), encode(&conflicting)].concat())
            .unwrap_err().contains("checkpoint mismatch"));
        let checkpoint = consensus(&[encode(&original), encode(&original)].concat()).unwrap().0.unwrap();
        assert_eq!(checkpoint.attested_commit, "1".repeat(40));
    }

    #[test]
    fn mixed_engram_or_dspark_payload_is_rejected_before_weights_load() {
        use serde_json::json;
        use std::{fs, path::PathBuf};
        struct Directory(PathBuf);
        impl Drop for Directory {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let root = Directory(std::env::temp_dir().join(format!(
            "fuego-checkpoint-provenance-{}", std::process::id()
        )));
        fs::create_dir(&root.0).unwrap();
        let a = json!({"index_sha256": "a".repeat(64), "commit": "1".repeat(40), "rank": 0, "tp_size": 4});
        let b = json!({"index_sha256": "b".repeat(64), "commit": "2".repeat(40), "rank": 0, "tp_size": 4});
        let engram = crate::engram::EngramCheckpoint {
            layers: vec![],
            map: serde_json::from_value(json!({
                "compressed_vocab_size": 1, "pad_id": 0, "token_map": [0], "fuego_checkpoint": a,
            })).unwrap(),
            has_table: false,
        };
        let write_shard = |filename: &str, name: &str, identity: &serde_json::Value| {
            let mut header = json!({name: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}});
            if !identity.is_null() {
                header["__metadata__"] = json!({"fuego_checkpoint": identity.to_string()});
            }
            let header = serde_json::to_vec(&header).unwrap();
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend(header);
            file.extend([0, 0]);
            fs::write(root.0.join(filename), file).unwrap();
        };
        let small = "engram-small.safetensors";
        let draft = "mtp_00.safetensors";
        let engram_key = "layers.1.engram.q_weight";
        let draft_key = "mtp.0.attn_norm.weight";
        fs::write(root.0.join("model.safetensors.index.json"), json!({
            "metadata": {"fuego_checkpoint": a},
            "weight_map": {engram_key: small, draft_key: draft},
        }).to_string()).unwrap();
        let inspect_files = |dspark| inspect(&SafetensorsStore::open(&root.0).unwrap(), Some(&engram), dspark, 0, 4);
        write_shard(small, engram_key, &a);
        write_shard(draft, draft_key, &a);
        assert!(consensus(&encode(&inspect_files(true).unwrap())).unwrap().0.is_some());

        write_shard(small, engram_key, &b);
        assert!(inspect_files(true).unwrap_err().contains("engram-small.safetensors: DeepSeek checkpoint mismatch"));
        write_shard(small, engram_key, &a);
        write_shard(draft, draft_key, &b);
        assert!(inspect_files(true).unwrap_err().contains("mtp_00.safetensors: DeepSeek checkpoint mismatch"));
        let checkpoint = consensus(&encode(&inspect_files(false).unwrap())).unwrap().0.unwrap();
        assert_eq!(checkpoint.attested_commit, "1".repeat(40));

        let mut wrong_rank = a.clone();
        wrong_rank["rank"] = json!(1);
        write_shard(draft, draft_key, &wrong_rank);
        assert!(inspect_files(true).unwrap_err().contains("stamped for rank 1 of 4, expected rank 0 of 4"));
        wrong_rank["rank"] = json!(0);
        wrong_rank["tp_size"] = json!(8);
        write_shard(draft, draft_key, &wrong_rank);
        assert!(inspect_files(true).unwrap_err().contains("stamped for rank 0 of 8, expected rank 0 of 4"));

        write_shard(draft, draft_key, &json!({"index_sha256": "a".repeat(64), "rank": 0, "tp_size": 4}));
        assert!(consensus(&encode(&inspect_files(true).unwrap())).unwrap().0.is_none(),
            "a stamp without a commit cannot attest a release");
        write_shard(draft, draft_key, &json!({"index_sha256": "b".repeat(64), "rank": 0, "tp_size": 4}));
        assert!(inspect_files(true).unwrap_err().contains("mtp_00.safetensors: DeepSeek checkpoint mismatch"),
            "an incomplete stamp still reports its index digest");

        write_shard(draft, draft_key, &serde_json::Value::Null);
        let (checkpoint, warning) = consensus(&encode(&inspect_files(true).unwrap())).unwrap();
        assert!(checkpoint.is_none(), "a partially stamped pack cannot advertise a release");
        assert!(warning.unwrap().contains("release unknown"));

        fs::remove_file(root.0.join(draft)).unwrap();
        let (checkpoint, warning) = consensus(&encode(&inspect_files(true).unwrap())).unwrap();
        assert!(checkpoint.is_none(), "an index entry cannot verify a missing shard");
        assert!(warning.is_some());

        write_shard(draft, draft_key, &a);
        let inspected = SafetensorsStore::open(&root.0).unwrap();
        inspect(&inspected, Some(&engram), true, 0, 4).unwrap();
        let replacement = "replacement.safetensors";
        write_shard(replacement, draft_key, &b);
        let mut bytes = fs::read(root.0.join(replacement)).unwrap();
        *bytes.last_mut().unwrap() = 1;
        fs::write(root.0.join(replacement), &bytes).unwrap();
        fs::rename(root.0.join(replacement), root.0.join(draft)).unwrap();
        assert_eq!(inspected.read_bytes(draft_key).unwrap(), [0, 0]);
        assert!(inspect_files(true).unwrap_err().contains("mtp_00.safetensors: DeepSeek checkpoint mismatch"));
        fs::write(root.0.join(draft), &bytes[..bytes.len() - 1]).unwrap();
        let err = SafetensorsStore::open(&root.0).err().unwrap();
        assert!(err.contains("mtp_00.safetensors: mtp.0.attn_norm.weight: invalid or truncated tensor payload"));

        let wanted = "layers.0.attn_norm.weight";
        let unused = "layers.3.attn_norm.weight";
        write_shard("layer_00.safetensors", wanted, &a);
        write_shard("layer_03.safetensors", unused, &b);
        fs::write(root.0.join("model.safetensors.index.json"), json!({
            "metadata": {"fuego_checkpoint": a},
            "weight_map": {wanted: "layer_00.safetensors", unused: "layer_03.safetensors"},
        }).to_string()).unwrap();
        let selected = SafetensorsStore::open_deepseek_layers(&root.0, Some(&[0])).unwrap();
        let report = inspect(&selected, None, false, 0, 4).unwrap();
        assert!(consensus(&encode(&report)).unwrap().0.is_some());
        let selected = SafetensorsStore::open_deepseek_layers(&root.0, Some(&[0, 3])).unwrap();
        assert!(inspect(&selected, None, false, 0, 4).unwrap_err().contains("layer_03.safetensors: DeepSeek checkpoint mismatch"));

        // Two authentic shards from one rank can have identical stamps but different roles.
        write_shard("layer_00.safetensors", unused, &a);
        write_shard("layer_03.safetensors", wanted, &a);
        let exchanged = SafetensorsStore::open_deepseek_layers(&root.0, Some(&[0, 3])).unwrap();
        let err = exchanged.validate_deepseek_index(false, false).unwrap_err();
        assert!(err.contains("layer_00.safetensors") && err.contains(wanted) && err.contains(unused));

        write_shard("layer_00.safetensors", wanted, &a);
        write_shard("layer_03.safetensors", unused, &a);
        let missing = "layers.0.ffn_norm.weight";
        fs::write(root.0.join("model.safetensors.index.json"), json!({
            "metadata": {"fuego_checkpoint": a},
            "weight_map": {wanted: "layer_00.safetensors", missing: "layer_00.safetensors", unused: "layer_03.safetensors"},
        }).to_string()).unwrap();
        let incomplete = SafetensorsStore::open_deepseek_layers(&root.0, Some(&[0, 3])).unwrap();
        let err = incomplete.validate_deepseek_index(false, false).unwrap_err();
        assert!(err.contains("layer_00.safetensors") && err.contains(missing) && err.contains("foreign: None"));

        let path = root.0.join("layer_03.safetensors");
        let file = fs::OpenOptions::new().write(true).open(path).unwrap();
        file.set_len(file.metadata().unwrap().len() + 1).unwrap();
        let trailing = SafetensorsStore::open_deepseek_layers(&root.0, Some(&[3])).unwrap();
        assert_eq!(trailing.validate_deepseek_index(false, false).unwrap_err(),
                   "layer_03.safetensors: file length disagrees with safetensors payload extent");
    }

    #[test]
    fn legacy_checkpoint_warns_without_publishing_a_partial_identity() {
        let known = report(&"a".repeat(64), Some(&"1".repeat(40)));
        let (checkpoint, warning) = consensus(&[encode(&known), encode(&Report::default())].concat()).unwrap();
        assert!(checkpoint.is_none());
        assert!(warning.unwrap().contains("ranks [1]; pack it again from the original snapshot"));
    }

    #[test]
    fn attestation_requires_the_matching_json_bytes_that_the_engine_uses() {
        let index = "a".repeat(64);
        let commit = "1".repeat(40);
        let config = br#"{"text_config":{}}"#;
        let tokenizer = br#"{"vocab":{"right":0}}"#;
        let config_digest = json_digest(config);
        let tokenizer_digest = json_digest(tokenizer);
        let manifest = JsonDigests { index: &index, config: &config_digest, tokenizer: &tokenizer_digest };
        for (cfg, tok, mismatched) in [
            (config.as_slice(), tokenizer.as_slice(), None),
            (config.as_slice(), br#"{"vocab":{"wrong":0}}"#.as_slice(), Some("tokenizer.json")),
            (br#"{"text_config": {"engram_n_heads":1}}"#.as_slice(), tokenizer.as_slice(), Some("config.json")),
        ] {
            let mut rank = report(&index, Some(&commit));
            let files: Vec<_> = rank.check_json(&manifest, cfg, Some(tok)).collect();
            assert_eq!(files, mismatched.into_iter().collect::<Vec<_>>());
            let (checkpoint, warning) = consensus(&encode(&rank)).unwrap();
            assert_eq!(checkpoint.map(|c| c.attested_commit), mismatched.is_none().then(|| commit.clone()));
            assert_eq!(warning.is_some(), mismatched.is_some());
        }
    }

    #[test]
    fn a_valid_range_engram_map_edit_downgrades_rank_consensus_to_unknown() {
        let digest = "ccb1ac866b7d8de3db4992f9c5da769f92cd86385176a657eb30053355c72732";
        let index = "a".repeat(64);
        let commit = "1".repeat(40);
        let non_owner = report(&index, Some(&commit));
        for (map, attested) in [([0, 1, 1], true), ([0, 0, 1], false)] {
            let mut owner = report(&index, Some(&commit));
            owner.verify_engram_token_map(1, &map, digest);
            let (checkpoint, warning) = consensus(&[encode(&non_owner), encode(&owner)].concat()).unwrap();
            assert_eq!(checkpoint.map(|c| c.attested_commit), attested.then(|| commit.clone()));
            assert_eq!(warning.is_some(), !attested);
        }
    }

    #[test]
    fn response_labels_the_index_independently_of_the_attested_commit() {
        for (sha, release) in [
            ("defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e", Some("DeepSeek-V4.1-Flash-1214")),
            ("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", None),
        ] {
            let (identity, warning) = consensus(&encode(&report(sha, Some(&"1".repeat(40))))).unwrap();
            assert!(warning.is_none());
            let json = serde_json::to_value(identity.unwrap()).unwrap();
            assert_eq!(json["index_sha256"], sha);
            assert_eq!(json["release"].as_str(), release);
            assert_eq!(json["attested_commit"], "1".repeat(40));
        }
    }
}
