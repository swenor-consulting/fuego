//! Local model bundles for Linux. The operator supplies an unpacked directory and a trusted
//! `bundle.json`; component digests establish integrity against that manifest, not authenticity.
//! Keep the directory layout stable during loading. Component reads use pinned descriptors.

mod manifest;

pub use manifest::{Dtype, Identity, License, PreparedBundle, Tensor};
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::FileExt;
use std::time::{Duration, Instant};

pub const STAGING_BYTES: usize = 1024 * 1024;

/// Transfer destination. Buffers must release their storage on drop. `copy` must not
/// leave work using either buffer in flight, even when returning an error.
pub trait Upload {
    type Staging: AsMut<[u8]>;
    type Weight;

    fn staging(&mut self, bytes: usize) -> Result<Self::Staging, String>;
    fn allocate(&mut self, bytes: usize) -> Result<Self::Weight, String>;
    fn copy(&mut self, dst: &mut Self::Weight, offset: usize, src: &[u8]) -> Result<(), String>;
}

/// The bundle is returned only after every declared file has passed its full digest.
pub struct VerifiedBundle<W> {
    pub identity: Identity,
    pub weights: BTreeMap<String, (Tensor, W)>,
    pub stats: LoadStats,
    configs: BTreeMap<String, Vec<u8>>,
}

impl<W> VerifiedBundle<W> {
    /// Parse the digest-verified bytes before using weights; this is where syntax and type errors are reported.
    pub fn config<T: DeserializeOwned>(&self, path: &str) -> Result<T, String> {
        let bytes = self
            .configs
            .get(path)
            .ok_or_else(|| format!("unknown bundle configuration {path:?}"))?;
        serde_json::from_slice(bytes).map_err(|e| format!("bundle configuration {path:?}: {e}"))
    }
}

#[derive(Debug, Default)]
pub struct LoadStats {
    pub read: Duration,
    pub hash: Duration,
    pub copy: Duration,
    pub max_staging_used: usize,
}

/// An optional future merge step, in execution order. Finish the replacement and
/// release the original and workspace before starting the next step.
pub struct MergeStep<'a> {
    pub tensor: &'a str,
    pub replacement_bytes: u64,
    pub workspace_bytes: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Reservation {
    pub load_peak_bytes: u64,
    pub peak_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryBudget {
    /// Operator capacity after OS/driver headroom and existing reservations.
    pub capacity_bytes: u64,
    pub available_bytes: u64,
}

impl MemoryBudget {
    pub fn system(capacity_bytes: u64) -> Result<Self, String> {
        let meminfo =
            fs::read_to_string("/proc/meminfo").map_err(|e| format!("/proc/meminfo: {e}"))?;
        Ok(Self {
            capacity_bytes,
            available_bytes: available_bytes(&meminfo)?,
        })
    }

    pub fn admit(self, reservation: Reservation) -> Result<(), String> {
        if reservation.peak_bytes > self.capacity_bytes {
            return Err(format!(
                "bundle needs {} bytes, exceeds memory limit {}",
                reservation.peak_bytes, self.capacity_bytes
            ));
        }
        if reservation.peak_bytes > self.available_bytes {
            return Err(format!(
                "bundle needs {} bytes, only {} currently available",
                reservation.peak_bytes, self.available_bytes
            ));
        }
        Ok(())
    }
}

fn available_bytes(meminfo: &str) -> Result<u64, String> {
    // MemAvailable estimates reclaimable cache; MemFree alone would count it as in use.
    meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|line| {
            let mut fields = line.split_whitespace();
            let kb: u64 = fields.next()?.parse().ok()?;
            (fields.next() == Some("kB") && fields.next().is_none()).then_some(kb)
        })
        .and_then(|kb| kb.checked_mul(1024))
        .ok_or_else(|| "invalid or missing MemAvailable in /proc/meminfo".into())
}

/// Encode one 32-byte SHA-256 digest in lowercase ASCII.
pub fn digest_hex(digest: &[u8; 32]) -> [u8; 64] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = [0; 64];
    for (&byte, pair) in digest.iter().zip(encoded.chunks_exact_mut(2)) {
        pair.copy_from_slice(&[HEX[(byte >> 4) as usize], HEX[(byte & 15) as usize]]);
    }
    encoded
}

fn add(a: u64, b: u64) -> Result<u64, String> {
    a.checked_add(b)
        .ok_or_else(|| "bundle memory reservation overflow".into())
}

impl PreparedBundle {
    /// Digest-check and parse a small configuration before admitting any upload.
    pub fn config<T: DeserializeOwned>(&self, path: &str) -> Result<T, String> {
        let f = self
            .files
            .get(path)
            .filter(|f| f.config)
            .ok_or_else(|| format!("unknown bundle configuration {path:?}"))?;
        let mut bytes = vec![0; f.size as usize];
        f.file
            .read_exact_at(&mut bytes, 0)
            .map_err(|e| format!("bundle configuration {path:?}: {e}"))?;
        if digest_hex(Sha256::digest(&bytes).as_ref()) != f.sha256.as_bytes() {
            return Err(format!("bundle configuration {path:?}: SHA-256 mismatch"));
        }
        serde_json::from_slice(&bytes).map_err(|e| format!("bundle configuration {path:?}: {e}"))
    }

    /// Peak of the loaded buffers, staging and retained configuration bytes; positional reads
    /// create no file mappings. Model activations and allocator/driver headroom are caller-owned.
    pub fn reservation(&self, merges: &[MergeStep<'_>]) -> Result<Reservation, String> {
        let tensors = self.files.values().flat_map(|f| &f.tensors);
        let mut live = tensors
            .clone()
            .try_fold(self.config_bytes, |n, t| add(n, t.size as u64))?;
        let load_peak_bytes = add(live, STAGING_BYTES as u64)?;
        let mut peak_bytes = load_peak_bytes;
        if !merges.is_empty() {
            let mut sizes: BTreeMap<_, _> =
                tensors.map(|t| (t.name.as_str(), t.size as u64)).collect();
            for step in merges {
                let size = sizes
                    .get_mut(step.tensor)
                    .ok_or_else(|| format!("unknown merge tensor {:?}", step.tensor))?;
                if step.replacement_bytes == 0 {
                    return Err(format!("empty replacement for tensor {:?}", step.tensor));
                }
                let with_replacement = add(live, step.replacement_bytes)?;
                peak_bytes = peak_bytes.max(add(with_replacement, step.workspace_bytes)?);
                live = with_replacement - *size;
                *size = step.replacement_bytes;
            }
        }
        Ok(Reservation {
            load_peak_bytes,
            peak_bytes,
        })
    }

    pub fn load<U: Upload>(
        self,
        backend: &mut U,
        budget: MemoryBudget,
    ) -> Result<VerifiedBundle<U::Weight>, String> {
        budget.admit(self.reservation(&[])?)?;
        let mut staging = backend.staging(STAGING_BYTES)?;
        let buf = staging.as_mut();
        if buf.len() != STAGING_BYTES {
            return Err(format!(
                "upload backend did not supply {STAGING_BYTES} bytes of staging"
            ));
        }
        let mut stats = LoadStats::default();
        let mut weights = BTreeMap::new();
        let mut configs = BTreeMap::new();
        for (path, f) in self.files {
            let mut hash = Sha256::new();
            let mut tensors = f.tensors.into_iter();
            let mut next = tensors.next();
            let mut active = None;
            let mut base = 0;
            while base < f.size {
                let chunk = &mut buf[..(f.size - base).min(STAGING_BYTES as u64) as usize];
                let start = Instant::now();
                f.file
                    .read_exact_at(chunk, base)
                    .map_err(|e| format!("{path:?}: read at {base}: {e}"))?;
                stats.read += start.elapsed();
                stats.max_staging_used = stats.max_staging_used.max(chunk.len());
                let start = Instant::now();
                hash.update(&*chunk);
                stats.hash += start.elapsed();
                let end = base + chunk.len() as u64;
                while let Some(t) = next.as_ref().filter(|t| t.offset < end) {
                    let tensor_end = t.offset + t.size as u64;
                    let first = t.offset.max(base);
                    let last = tensor_end.min(end);
                    let buffer = match &mut active {
                        Some(buffer) => buffer,
                        None => active.insert(
                            backend
                                .allocate(t.size)
                                .map_err(|e| format!("tensor {:?}: {e}", t.name))?,
                        ),
                    };
                    let start = Instant::now();
                    backend
                        .copy(
                            buffer,
                            (first - t.offset) as usize,
                            &chunk[(first - base) as usize..(last - base) as usize],
                        )
                        .map_err(|e| format!("tensor {:?}: {e}", t.name))?;
                    stats.copy += start.elapsed();
                    if last < tensor_end {
                        break;
                    }
                    let t = next.take().unwrap();
                    weights.insert(t.name.clone(), (t, active.take().unwrap()));
                    next = tensors.next();
                }
                base = end;
            }
            let start = Instant::now();
            let digest = hash.finalize();
            stats.hash += start.elapsed();
            if digest_hex(digest.as_ref()) != f.sha256.as_bytes() {
                return Err(format!("{path:?}: SHA-256 mismatch"));
            }
            let meta = f.file.metadata().map_err(|e| format!("{path:?}: {e}"))?;
            if meta.len() != f.size || !manifest::regular_unlinked(&meta) {
                return Err(format!("{path:?}: size or link count changed during load"));
            }
            if f.config {
                // Preflight caps the configuration sizes to one chunk.
                configs.insert(path, buf[..f.size as usize].to_vec());
            }
        }
        Ok(VerifiedBundle {
            identity: self.identity,
            weights,
            stats,
            configs,
        })
    }
}

#[cfg(test)]
mod tests;
