use crate::safetensors::SafetensorsStore;
use fuego_rdma::RdmaGroup;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs::File, os::unix::fs::FileExt};

const RECORD_HELP: &str = "record it from the original snapshot with python3 scripts/shard_ds1214_tp4.py --src-dir OFFICIAL --out-root PACK --record-checkpoint --repair-rank RANK";
const TAG: &str = "fuego_checkpoint";

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Identity {
    index_sha256: String,
    commit: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct DeepSeekCheckpoint {
    index_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    commit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    release: Option<String>,
}

impl From<Identity> for DeepSeekCheckpoint {
    fn from(identity: Identity) -> Self {
        let releases: serde_json::Value =
            serde_json::from_str(include_str!("../deepseek_releases.json")).expect("built-in release table");
        let release = releases[&identity.index_sha256]["release"].as_str().map(str::to_owned);
        Self { index_sha256: identity.index_sha256, commit: identity.commit, release }
    }
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[derive(Debug, Default)]
pub(crate) struct Report {
    identity: Option<Identity>,
    missing: bool,
}

impl Report {
    fn observe(&mut self, identity: Option<Identity>, component: &str) -> Result<(), String> {
        let Some(identity) = identity else {
            self.missing = true;
            return Ok(());
        };
        if !is_hex(&identity.index_sha256, 64) || identity.commit.as_ref().is_some_and(|c| !is_hex(c, 40)) {
            return Err(format!("{component}: invalid DeepSeek checkpoint identity"));
        }
        if let Some(first) = self.identity.as_mut() {
            if first.index_sha256 != identity.index_sha256
                || matches!((&first.commit, &identity.commit), (Some(a), Some(b)) if a != b)
            {
                return Err(format!("{component}: DeepSeek checkpoint mismatch: {first:?} vs {identity:?}"));
            }
            if first.commit.is_none() {
                first.commit = identity.commit;
            }
        } else {
            self.identity = Some(identity);
        }
        Ok(())
    }
}

#[derive(Default, Deserialize)]
struct IndexMetadata {
    fuego_checkpoint: Option<Identity>,
    #[serde(default)]
    fuego_untagged: HashMap<String, String>,
}

fn file_sample(file: &File, expected: &str) -> std::io::Result<bool> {
    let size = file.metadata()?.len();
    let mut buffer = [0; 4096];
    let last = size.saturating_sub(buffer.len() as u64);
    let len = size.min(buffer.len() as u64) as usize;
    let mut hash = Sha256::new();
    hash.update(size.to_le_bytes());
    for offset in [0, last / 2, last] {
        file.read_exact_at(&mut buffer[..len], offset)?;
        hash.update(&buffer[..len]);
    }
    let hex = b"0123456789abcdef";
    Ok(expected.len() == 64 && hash.finalize().iter().zip(expected.as_bytes().chunks_exact(2))
        .all(|(&b, pair)| pair == [hex[(b >> 4) as usize], hex[(b & 15) as usize]]))
}

pub(crate) fn inspect(
    store: &SafetensorsStore,
    engram: Option<&crate::engram::EngramCheckpoint>,
) -> Result<Report, String> {
    let metadata = store.index_metadata().map(IndexMetadata::deserialize).transpose()
        .map_err(|e| format!("model.safetensors.index.json: {e}"))?.unwrap_or_default();
    let mut report = Report { missing: store.missing_checkpoint_files(engram.is_some()), identity: None };
    report.observe(metadata.fuego_checkpoint, "model.safetensors.index.json")?;
    for (name, file, embedded) in store.checkpoint_files(engram.is_some()) {
        if let Some(embedded) = embedded {
            let identity = embedded.as_str().ok_or_else(|| format!("{name}: invalid {TAG} metadata"))?;
            let identity = serde_json::from_str(identity).map_err(|e| format!("{name}: invalid {TAG}: {e}"))?;
            report.observe(Some(identity), name)?;
        } else if let Some(expected) = metadata.fuego_untagged.get(name) {
            if !file_sample(file, expected).map_err(|e| format!("{name}: {e}"))? {
                return Err(format!("{name}: DeepSeek checkpoint mismatch: file differs from its recorded sample"));
            }
        } else {
            report.missing = true;
        }
    }
    if let Some(engram) = engram {
        report.observe(engram.map.fuego_checkpoint.clone(), "engram_token_map.json")?;
    }
    Ok(report)
}

// One fixed-width RDMA report per rank: missing flag, 64 hex digest bytes,
// 40 hex commit bytes, and padding to a word boundary. Empty fields are zero.
const WORDS: usize = 27;

type Wire = [(u32, f32); WORDS];

fn encode(report: &Report) -> Wire {
    let mut bytes = [0; WORDS * 4];
    bytes[0] = u8::from(report.missing);
    if let Some(id) = &report.identity {
        bytes[1..65].copy_from_slice(id.index_sha256.as_bytes());
        if let Some(commit) = &id.commit {
            bytes[65..105].copy_from_slice(commit.as_bytes());
        }
    }
    std::array::from_fn(|i| (u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()), 0.0))
}

fn decode(wire: &[(u32, f32)]) -> Result<Report, String> {
    let mut bytes = [0; WORDS * 4];
    for (word, &(id, _)) in bytes.chunks_exact_mut(4).zip(wire) {
        word.copy_from_slice(&id.to_le_bytes());
    }
    let field = |data: &[u8]| {
        (data[0] != 0).then(|| String::from_utf8(data.to_vec())).transpose()
            .map_err(|_| "invalid DeepSeek checkpoint report".to_string())
    };
    let identity = field(&bytes[1..65])?.map(|index_sha256| -> Result<Identity, String> {
        Ok(Identity { index_sha256, commit: field(&bytes[65..105])? })
    }).transpose()?;
    Ok(Report { missing: bytes[0] != 0, identity })
}

fn consensus(wire: &[(u32, f32)]) -> Result<(Option<DeepSeekCheckpoint>, Option<String>), String> {
    let mut combined = Report::default();
    let mut missing = Vec::new();
    for (rank, rank_report) in wire.chunks_exact(WORDS).enumerate() {
        let report = decode(rank_report)?;
        if report.missing || report.identity.is_none() {
            missing.push(rank);
        }
        combined.observe(report.identity, &format!("rank {rank}"))?;
    }
    if missing.is_empty() {
        Ok((combined.identity.map(Into::into), None))
    } else {
        Ok((None, Some(format!("DeepSeek checkpoint identity missing or incomplete on ranks {missing:?}; {RECORD_HELP}"))))
    }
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
    Ok(checkpoint)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(digest: &str, commit: Option<&str>) -> Report {
        let mut report = Report::default();
        report.observe(Some(Identity {
            index_sha256: digest.to_owned(), commit: commit.map(str::to_owned),
        }), "test shard").unwrap();
        report
    }

    #[test]
    fn startup_consensus_refuses_mixed_ranks_even_with_legacy_rank() {
        let original = report(&"a".repeat(64), None);
        let other = report(&"b".repeat(64), None);
        // Every rank receives this same rank-ordered gather result.
        let gathered = [encode(&original), encode(&original), encode(&Report::default()), encode(&other)].concat();
        let err = consensus(&gathered).unwrap_err();
        assert!(err.contains("rank 3") && err.contains("checkpoint mismatch"));
        let a = report(&"a".repeat(64), Some(&"1".repeat(40)));
        let b = report(&"a".repeat(64), Some(&"2".repeat(40)));
        assert!(consensus(&[encode(&a), encode(&b)].concat()).unwrap_err().contains("checkpoint mismatch"));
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
        let a = json!({"index_sha256": "a".repeat(64)});
        let b = json!({"index_sha256": "b".repeat(64)});
        let engram = crate::engram::EngramCheckpoint {
            layers: vec![],
            map: serde_json::from_value(json!({
                "compressed_vocab_size": 1, "pad_id": 0, "token_map": [0], "fuego_checkpoint": a,
            })).unwrap(),
            has_table: false,
        };
        let write_shard = |filename: &str, name: &str, identity: &serde_json::Value| {
            let header = serde_json::to_vec(&json!({
                "__metadata__": {"fuego_checkpoint": identity.to_string()},
                name: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
            })).unwrap();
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
        let inspect_files = || inspect(&SafetensorsStore::open(&root.0).unwrap(), Some(&engram));
        write_shard(small, engram_key, &a);
        write_shard(draft, draft_key, &a);
        assert!(consensus(&encode(&inspect_files().unwrap())).unwrap().0.is_some());

        write_shard(small, engram_key, &b);
        assert!(inspect_files().unwrap_err().contains("engram-small.safetensors: DeepSeek checkpoint mismatch"));
        write_shard(small, engram_key, &a);
        write_shard(draft, draft_key, &b);
        assert!(inspect_files().unwrap_err().contains("mtp_00.safetensors: DeepSeek checkpoint mismatch"));

        fs::remove_file(root.0.join(draft)).unwrap();
        let (checkpoint, warning) = consensus(&encode(&inspect_files().unwrap())).unwrap();
        assert!(checkpoint.is_none(), "an index entry cannot verify a missing shard");
        assert!(warning.is_some());
    }

    #[test]
    fn legacy_checkpoint_warns_without_publishing_a_partial_identity() {
        let known = report(&"a".repeat(64), None);
        let (checkpoint, warning) = consensus(&[encode(&known), encode(&Report::default())].concat()).unwrap();
        assert!(checkpoint.is_none());
        assert!(warning.unwrap().contains("ranks [1]; record it from the original snapshot"));
    }

    #[test]
    fn response_distinguishes_known_and_unknown_checkpoint_without_guessing_commit() {
        for (sha, release) in [
            ("defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e", Some("DeepSeek-V4.1-Flash-1214")),
            ("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", None),
        ] {
            let (identity, warning) = consensus(&encode(&report(sha, None))).unwrap();
            assert!(warning.is_none());
            let json = serde_json::to_value(identity.unwrap()).unwrap();
            assert_eq!(json["index_sha256"], sha);
            assert_eq!(json["release"].as_str(), release);
            assert!(json.get("commit").is_none());
        }
    }
}
