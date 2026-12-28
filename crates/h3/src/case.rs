use crate::bundle::Recipe;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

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

fn read_case(path: &Path) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| format!("H3 case: {e}"))?;
    let mut bytes = Vec::new();
    file.take(MAX_CASE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("H3 case: {e}"))?;
    Ok(bytes)
}

fn check_case(bytes: &[u8], sha256: &str) -> Result<(), String> {
    if bytes.len() as u64 > MAX_CASE_BYTES {
        return Err("H3 case exceeds 8 KiB".into());
    }
    if !lower_hex(sha256, 64) {
        return Err("H3 case digest must be a full lowercase SHA-256".into());
    }
    let mut hash = Sha256::new();
    hash.update(bytes);
    check_digest(hash, sha256, "H3 case")
}

/// A maintainer-pinned record binds the three capture roles to one holdout step.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LatentCase {
    pub recipe: Recipe,
    pub step_sha256: String,
    pub bf16_sha256: String,
    pub attention_sha256: String,
    pub fp32_sha256: String,
    pub calibration_sha256: String,
    pub seed: u64,
    pub video_sigma: f32,
    pub audio_sigma: f32,
}

impl LatentCase {
    pub fn open(path: &Path, sha256: &str) -> Result<Self, String> {
        let bytes = read_case(path)?;
        check_case(&bytes, sha256)?;
        let case: Self =
            serde_json::from_slice(&bytes).map_err(|_| "invalid H3 latent case record")?;
        for (sha, name) in [
            (&case.step_sha256, "step_sha256"),
            (&case.bf16_sha256, "bf16_sha256"),
            (&case.attention_sha256, "attention_sha256"),
            (&case.fp32_sha256, "fp32_sha256"),
            (&case.calibration_sha256, "calibration_sha256"),
        ] {
            if !lower_hex(sha, 64) {
                return Err(format!(
                    "H3 latent case {name} must be a full lowercase SHA-256"
                ));
            }
        }
        if case.bf16_sha256 == case.fp32_sha256
            || case.bf16_sha256 == case.attention_sha256
            || case.fp32_sha256 == case.attention_sha256
        {
            return Err(
                "H3 latent case requires distinct BF16, attention control and FP32 captures".into(),
            );
        }
        Ok(case)
    }

    pub fn scatter_ceilings(&self, path: &Path) -> Result<[f64; 2], String> {
        let bytes = read_case(path)?;
        check_case(&bytes, &self.calibration_sha256)?;
        let calibration: ScatterCalibration =
            serde_json::from_slice(&bytes).map_err(|_| "invalid H3 scatter calibration record")?;
        let [a, b] = calibration.samples;
        if calibration.recipe != self.recipe
            || calibration.step_sha256 != self.step_sha256
            || calibration.video_sigma.to_bits() != self.video_sigma.to_bits()
            || calibration.holdout_seed != self.seed
            || a.seed == b.seed
            || a.seed == self.seed
            || b.seed == self.seed
            || [a.video, b.video, a.audio, b.audio]
                .into_iter()
                .any(|s| !s.is_finite() || s < 0.0)
        {
            return Err("H3 scatter calibration does not bind distinct seeds and finite scatter for this case".into());
        }
        // Single-seed variation can exceed both calibration draws. The ceiling
        // screens out anomalous controls; it never sets the candidate limit.
        let ceilings = [2.0 * a.video.max(b.video), 2.0 * a.audio.max(b.audio)];
        if ceilings.iter().any(|ceiling| !ceiling.is_finite()) {
            return Err("H3 scatter calibration ceiling is nonfinite".into());
        }
        Ok(ceilings)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScatterCalibration {
    recipe: Recipe,
    step_sha256: String,
    video_sigma: f32,
    holdout_seed: u64,
    samples: [ScatterSample; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScatterSample {
    seed: u64,
    video: f64,
    audio: f64,
}

impl Case {
    pub fn open(path: &Path, sha256: &str) -> Result<Self, String> {
        Self::parse(&read_case(path)?, sha256)
    }

    fn parse(bytes: &[u8], sha256: &str) -> Result<Self, String> {
        check_case(bytes, sha256)?;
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
