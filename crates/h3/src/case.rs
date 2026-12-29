use crate::{bundle::Recipe, fixture::open_regular};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{io::Read, path::Path};

const MAX_CASE_BYTES: u64 = 8192;

/// The maintainer pins this record independently of the block exporter.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub recipe: Recipe,
    pub block: u8,
    pub source_revision: String,
    pub row_runs: String,
    pub bundle_sha256: String,
    pub fixture_sha256: String,
    pub fp32_sha256: String,
    pub bf16_sha256: String,
}

pub(crate) fn lower_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub(crate) fn check_digest(hash: Sha256, expected: &str, label: &str) -> Result<(), String> {
    if fuego_bundle::digest_hex(hash.finalize().as_ref()) == expected.as_bytes() {
        Ok(())
    } else {
        Err(format!("{label}: SHA-256 mismatch"))
    }
}

impl Case {
    pub fn open(path: &Path, sha256: &str) -> Result<Self, String> {
        let (file, _) =
            open_regular(path, "expected a regular file").map_err(|e| format!("H3 case: {e}"))?;
        let mut bytes = Vec::new();
        file.take(MAX_CASE_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("H3 case: {e}"))?;
        Self::parse(&bytes, sha256)
    }

    fn parse(bytes: &[u8], sha256: &str) -> Result<Self, String> {
        if bytes.len() as u64 > MAX_CASE_BYTES {
            return Err("H3 case exceeds 8 KiB".into());
        }
        if !lower_hex(sha256, 64) {
            return Err("H3 case digest must be a full lowercase SHA-256".into());
        }
        let mut hash = Sha256::new();
        hash.update(bytes);
        check_digest(hash, sha256, "H3 case")?;
        let case: Self = serde_json::from_slice(bytes).map_err(|e| format!("H3 case: {e}"))?;
        if case.block >= 50 {
            return Err("H3 case block must be in 0..50".into());
        }
        if !lower_hex(&case.source_revision, 40) && !lower_hex(&case.source_revision, 64) {
            return Err("H3 case source_revision must be a full lowercase commit ID".into());
        }
        for (sha, name) in [
            (&case.bundle_sha256, "bundle_sha256"),
            (&case.fixture_sha256, "fixture_sha256"),
            (&case.fp32_sha256, "fp32_sha256"),
            (&case.bf16_sha256, "bf16_sha256"),
        ] {
            if !lower_hex(sha, 64) {
                return Err(format!("H3 case {name} must be a full lowercase SHA-256"));
            }
        }
        Ok(case)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn example() -> serde_json::Value {
        json!({"recipe":"fl2va", "block":0, "source_revision":"a".repeat(40), "row_runs":"32:1",
               "bundle_sha256":"b".repeat(64), "fixture_sha256":"c".repeat(64),
               "fp32_sha256":"d".repeat(64), "bf16_sha256":"e".repeat(64)})
    }

    #[test]
    fn case_refuses_fifo_and_symlink_without_waiting() {
        use std::{fs, os::unix::fs::symlink, process::Command, sync::mpsc, thread, time::Duration};

        let dir = std::env::temp_dir().join(format!("fuego-h3-case-fifo-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let fifo = dir.join("fifo");
        let link = dir.join("fifo-link");
        assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
        symlink(&fifo, &link).unwrap();
        let receivers = [fifo, link].map(|path| {
            let (send, receive) = mpsc::channel();
            thread::spawn(move || {
                let _ = send.send(Case::open(&path, &"0".repeat(64)).err());
            });
            receive
        });
        let outcomes = receivers.map(|r| r.recv_timeout(Duration::from_secs(2)));
        fs::remove_dir_all(&dir).unwrap();
        println!("case FIFO and symlink: {outcomes:?}");
        for outcome in outcomes {
            assert_eq!(
                outcome
                    .expect("case open must return before the two-second timeout")
                    .as_deref(),
                Some("H3 case: expected a regular file")
            );
        }
    }

    #[test]
    fn case_rejects_a_different_trusted_digest() {
        let bytes = serde_json::to_vec(&example()).unwrap();
        assert_eq!(
            Case::parse(&bytes, &"0".repeat(64)).err().unwrap(),
            "H3 case: SHA-256 mismatch"
        );
    }

    #[test]
    fn case_requires_each_field_and_rejects_unknown_fields() {
        let valid = example();
        let parse = |value: &serde_json::Value| {
            let bytes = serde_json::to_vec(value).unwrap();
            let digest = fuego_bundle::digest_hex(Sha256::digest(&bytes).as_ref());
            Case::parse(&bytes, std::str::from_utf8(&digest).unwrap())
        };
        assert!(parse(&valid).is_ok());
        for key in valid.as_object().unwrap().keys() {
            let mut missing = valid.clone();
            missing.as_object_mut().unwrap().remove(key);
            assert!(parse(&missing).err().unwrap().contains(key));
        }
        let mut extra = valid;
        extra["unexpected"] = json!(true);
        assert!(parse(&extra)
            .err()
            .unwrap()
            .contains("unknown field `unexpected`"));
    }
}
