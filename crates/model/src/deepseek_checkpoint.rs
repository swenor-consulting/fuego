use crate::safetensors::SafetensorsStore;
use fuego_rdma::RdmaGroup;
use serde::{Deserialize, Serialize};

const REPACK_HELP: &str = "pack it again from the original snapshot with scripts/shard_ds1214_tp4.py";
const TAG: &str = "fuego_checkpoint";

#[derive(Clone, Debug, Deserialize)]
struct Identity {
    index_sha256: String,
    commit: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Stamp {
    #[serde(flatten)]
    identity: Identity,
    rank: usize,
    tp_size: usize,
}

#[derive(Debug, Serialize)]
pub struct DeepSeekCheckpoint {
    index_sha256: String,
    // Unlike the index-derived release label, this requires every active component's attestation.
    #[serde(skip_serializing_if = "Option::is_none")]
    attested_commit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    release: Option<String>,
}

impl From<Identity> for DeepSeekCheckpoint {
    fn from(identity: Identity) -> Self {
        let releases: serde_json::Value =
            serde_json::from_str(include_str!("../deepseek_releases.json")).expect("built-in release table");
        let release = releases[&identity.index_sha256]["release"].as_str().map(str::to_owned);
        Self { index_sha256: identity.index_sha256, attested_commit: identity.commit, release }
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
    without_commit: Vec<String>,
}

impl Report {
    fn observe_stamp(
        &mut self,
        stamp: Option<&Stamp>,
        component: &str,
        rank: usize,
        tp_size: usize,
    ) -> Result<(), String> {
        if let Some(stamp) = stamp {
            if (stamp.rank, stamp.tp_size) != (rank, tp_size) {
                return Err(format!(
                    "{component}: DeepSeek checkpoint stamped for rank {} of {}, expected rank {rank} of {tp_size}",
                    stamp.rank, stamp.tp_size,
                ));
            }
        }
        self.observe(stamp.map(|s| &s.identity), component)
    }

    fn observe(&mut self, identity: Option<&Identity>, component: &str) -> Result<(), String> {
        let Some(identity) = identity else {
            self.missing = true;
            return Ok(());
        };
        if !is_hex(&identity.index_sha256, 64) || identity.commit.as_ref().is_some_and(|c| !is_hex(c, 40)) {
            return Err(format!("{component}: invalid DeepSeek checkpoint identity"));
        }
        if identity.commit.is_none() {
            self.without_commit.push(component.to_owned());
        }
        if let Some(first) = self.identity.as_mut() {
            if first.index_sha256 != identity.index_sha256
                || matches!((&first.commit, &identity.commit), (Some(a), Some(b)) if a != b)
            {
                return Err(format!("{component}: DeepSeek checkpoint mismatch: {first:?} vs {identity:?}"));
            }
            if first.commit.is_none() {
                first.commit.clone_from(&identity.commit);
            }
        } else {
            self.identity = Some(identity.clone());
        }
        Ok(())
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
    }
    Ok(report)
}

// One fixed-width RDMA report per rank: flags, 64 hex digest bytes,
// 40 hex commit bytes, and padding to a word boundary. Empty fields are zero.
const WORDS: usize = 27;
const MISSING_INDEX: u8 = 1;
const MISSING_COMMIT: u8 = 2;

type Wire = [(u32, f32); WORDS];

fn encode(report: &Report) -> Wire {
    let mut bytes = [0; WORDS * 4];
    if report.missing {
        bytes[0] |= MISSING_INDEX;
    }
    if !report.without_commit.is_empty() {
        bytes[0] |= MISSING_COMMIT;
    }
    if let Some(id) = &report.identity {
        bytes[1..65].copy_from_slice(id.index_sha256.as_bytes());
        if let Some(commit) = &id.commit {
            bytes[65..105].copy_from_slice(commit.as_bytes());
        }
    }
    std::array::from_fn(|i| (u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()), 0.0))
}

fn decode(wire: &[(u32, f32)]) -> Result<(u8, Option<Identity>), String> {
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
    Ok((bytes[0], identity))
}

fn consensus(wire: &[(u32, f32)]) -> Result<(Option<DeepSeekCheckpoint>, Option<String>), String> {
    let mut combined = Report::default();
    let mut missing = Vec::new();
    let mut unattested = false;
    for (rank, rank_report) in wire.chunks_exact(WORDS).enumerate() {
        let (flags, identity) = decode(rank_report)?;
        if flags & MISSING_INDEX != 0 || identity.is_none() {
            missing.push(rank);
        }
        unattested |= flags & MISSING_COMMIT != 0;
        combined.observe(identity.as_ref(), &format!("rank {rank}"))?;
    }
    if !missing.is_empty() {
        return Ok((None, Some(format!("DeepSeek release unknown: checkpoint stamps missing or incomplete on ranks {missing:?}; {REPACK_HELP}"))));
    }
    if unattested {
        if let Some(identity) = combined.identity.as_mut() {
            identity.commit = None;
        }
    }
    Ok((combined.identity.map(Into::into), None))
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
    if checkpoint.is_some() && !report.without_commit.is_empty() {
        eprintln!(
            "[fuego] warning: DeepSeek checkpoint rank {rank}: no attested commit for {}; retain Hugging Face download metadata and {REPACK_HELP}",
            report.without_commit.join(", "),
        );
    }
    Ok(checkpoint)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(digest: &str, commit: Option<&str>) -> Report {
        let mut report = Report::default();
        report.observe(Some(&Identity {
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
        assert!(consensus(&[encode(&a), encode(&original), encode(&b)].concat()).unwrap_err().contains("checkpoint mismatch"));
        let checkpoint = consensus(&[encode(&a), encode(&original)].concat()).unwrap().0.unwrap();
        assert_eq!(checkpoint.index_sha256, "a".repeat(64));
        assert!(checkpoint.attested_commit.is_none());
        let checkpoint = consensus(&[encode(&a), encode(&a)].concat()).unwrap().0.unwrap();
        assert_eq!(checkpoint.attested_commit, Some("1".repeat(40)));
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
        assert_eq!(checkpoint.attested_commit, Some("1".repeat(40)));

        let mut wrong_rank = a.clone();
        wrong_rank["rank"] = json!(1);
        write_shard(draft, draft_key, &wrong_rank);
        assert!(inspect_files(true).unwrap_err().contains("stamped for rank 1 of 4, expected rank 0 of 4"));
        wrong_rank["rank"] = json!(0);
        wrong_rank["tp_size"] = json!(8);
        write_shard(draft, draft_key, &wrong_rank);
        assert!(inspect_files(true).unwrap_err().contains("stamped for rank 0 of 8, expected rank 0 of 4"));

        write_shard(draft, draft_key, &json!({"index_sha256": "a".repeat(64), "rank": 0, "tp_size": 4}));
        let report = inspect_files(true).unwrap();
        assert_eq!(report.without_commit, [draft]);
        assert!(consensus(&encode(&report)).unwrap().0.unwrap().attested_commit.is_none());

        write_shard(draft, draft_key, &serde_json::Value::Null);
        let (checkpoint, warning) = consensus(&encode(&inspect_files(true).unwrap())).unwrap();
        assert!(checkpoint.is_none(), "a partially stamped pack cannot advertise a release");
        assert!(warning.unwrap().contains("release unknown"));

        fs::remove_file(root.0.join(draft)).unwrap();
        let (checkpoint, warning) = consensus(&encode(&inspect_files(true).unwrap())).unwrap();
        assert!(checkpoint.is_none(), "an index entry cannot verify a missing shard");
        assert!(warning.is_some());
    }

    #[test]
    fn legacy_checkpoint_warns_without_publishing_a_partial_identity() {
        let known = report(&"a".repeat(64), None);
        let (checkpoint, warning) = consensus(&[encode(&known), encode(&Report::default())].concat()).unwrap();
        assert!(checkpoint.is_none());
        assert!(warning.unwrap().contains("ranks [1]; pack it again from the original snapshot"));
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
            assert!(json.get("attested_commit").is_none());
        }
    }
}
