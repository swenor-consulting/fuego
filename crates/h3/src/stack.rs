//! A verified, all-or-nothing resident inventory for the 50 packed H3 blocks.
use crate::{
    bundle::{load_prepared, prepare_block, require_merge_formula, Recipe, TENSOR_COUNT},
    case::{check_digest, lower_hex},
    fixture::O_NONBLOCK,
};
use fuego_bundle::{MemoryBudget, PreparedBundle, Reservation, Upload, STAGING_BYTES};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs::OpenOptions,
    io::Read,
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
};

pub const BLOCKS: usize = 50;
const MAX_INDEX_BYTES: u64 = 16 * 1024;
// Linux UAPI: arch/arm64/include/uapi/asm/fcntl.h overrides asm-generic/fcntl.h.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_NOFOLLOW: i32 = 0o100000;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const O_NOFOLLOW: i32 = 0o400000;
#[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "x86_64"))))]
compile_error!("H3 index opening requires Linux aarch64 or x86_64 open flags");

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const _: () = assert!(O_NOFOLLOW == 0o100000); // Linux arm64 fcntl.h: 0100000

pub(crate) fn read_index(root: &Path, name: &str) -> Result<Vec<u8>, String> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NONBLOCK | O_NOFOLLOW)
        .open(root.join(name))
        .map_err(|e| format!("H3 {name}: {e}"))?;
    let meta = file.metadata().map_err(|e| format!("H3 {name}: {e}"))?;
    if !meta.is_file() {
        return Err(format!("H3 {name}: expected a regular file"));
    }
    let mut bytes = Vec::new();
    file.take(MAX_INDEX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("H3 {name}: {e}"))?;
    if bytes.len() as u64 > MAX_INDEX_BYTES {
        return Err(format!("H3 {name} exceeds 16 KiB"));
    }
    Ok(bytes)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BlockPin {
    block: u8,
    bundle_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    version: u32,
    recipe: Recipe,
    mode: String,
    upstream_repository: String,
    upstream_revision: String,
    adapter_sha256: String,
    merge_formula: Option<serde_json::Value>,
    blocks: Vec<BlockPin>,
}

impl Index {
    fn parse(bytes: &[u8], sha256: &str) -> Result<Self, String> {
        check_digest(Sha256::new().chain_update(bytes), sha256, "H3 stack.json")?;
        let index: Self =
            serde_json::from_slice(bytes).map_err(|e| format!("H3 stack.json: {e}"))?;
        if index.version != 1 {
            return Err(format!("unsupported H3 stack version {}", index.version));
        }
        if index.mode != "merged" {
            return Err(format!(
                "unsupported H3 stack weight mode {:?}; expected merged",
                index.mode
            ));
        }
        require_merge_formula("H3 stack.json", index.merge_formula.as_ref())?;
        if index.upstream_repository.is_empty()
            || !matches!(index.upstream_revision.len(), 40 | 64)
            || !lower_hex(&index.upstream_revision, index.upstream_revision.len())
            || !lower_hex(&index.adapter_sha256, 64)
        {
            return Err("invalid H3 stack model or adapter identity".into());
        }
        if index.blocks.len() != BLOCKS {
            return Err(format!(
                "H3 stack requires {BLOCKS} blocks, got {}",
                index.blocks.len()
            ));
        }
        for (i, pin) in index.blocks.iter().enumerate() {
            if usize::from(pin.block) != i || !lower_hex(&pin.bundle_sha256, 64) {
                return Err(format!(
                    "H3 stack b{i:02}: wrong ordinal or invalid bundle digest"
                ));
            }
        }
        Ok(index)
    }
}

pub struct Stack {
    root: PathBuf,
    index: Index,
    resident_bytes: u64,
}

impl Stack {
    /// Validate every block index and component size before any weight upload.
    /// Full file hashes are checked during `verify` or `load`, not preflight.
    pub fn open(root: &Path, sha256: &str) -> Result<Self, String> {
        let mut stack = Self {
            root: root.into(),
            index: Index::parse(&read_index(root, "stack.json")?, sha256)?,
            resident_bytes: 0,
        };
        for pin in &stack.index.blocks {
            let block = stack.prepare(pin)?;
            let metadata = block
                .reservation(&[])
                .map_err(|e| format!("H3 stack b{:02}: {e}", pin.block))?;
            stack.resident_bytes = checked_add(
                stack.resident_bytes,
                metadata.load_peak_bytes - STAGING_BYTES as u64,
            )?;
        }
        Ok(stack)
    }

    pub fn recipe(&self) -> Recipe {
        self.index.recipe
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub(crate) fn matches_identity(&self, repository: &str, revision: &str, adapter: &str) -> bool {
        self.index.upstream_repository == repository
            && self.index.upstream_revision == revision
            && self.index.adapter_sha256 == adapter
    }

    pub fn reservation(&self, run_bytes: u64) -> Result<Reservation, String> {
        let load_peak_bytes = checked_add(self.resident_bytes, STAGING_BYTES as u64)?;
        Ok(Reservation {
            load_peak_bytes,
            peak_bytes: load_peak_bytes.max(checked_add(self.resident_bytes, run_bytes)?),
        })
    }

    /// Check every component digest without retaining weight payloads or using CUDA.
    pub fn verify(&self) -> Result<(), String> {
        // PreparedBundle admits the logical payload size even for a digest sink.
        // No resident payload storage is requested from the verifier backend.
        let logical_size = self.reservation(0)?.load_peak_bytes;
        let budget = MemoryBudget {
            capacity_bytes: logical_size,
            available_bytes: logical_size,
        };
        let mut backend = DigestSink;
        for pin in &self.index.blocks {
            self.load_block(pin, &mut backend, budget)?;
        }
        Ok(())
    }

    /// Admit the complete load/run peak before allocations. No weights are returned
    /// until all 50 payloads pass their full hashes. Only one child is loaded at a time.
    pub fn load<U: Upload>(
        &self,
        backend: &mut U,
        budget: MemoryBudget,
        run_bytes: u64,
    ) -> Result<[[U::Weight; TENSOR_COUNT]; BLOCKS], String> {
        budget.admit(self.reservation(run_bytes)?)?;
        let mut weights = Vec::with_capacity(BLOCKS);
        for pin in &self.index.blocks {
            weights.push(self.load_block(pin, backend, budget)?);
        }
        // We validated the exact ordinal list before preflight.
        Ok(weights.try_into().ok().unwrap())
    }

    fn prepare(&self, pin: &BlockPin) -> Result<PreparedBundle, String> {
        let ordinal = pin.block;
        let path = self.root.join(format!("b{ordinal:02}"));
        let block = prepare_block(
            &path,
            self.index.recipe,
            ordinal,
            &pin.bundle_sha256,
            Some(&self.index.adapter_sha256),
        )
        .map_err(|e| format!("H3 stack b{ordinal:02}: {e}"))?;
        let identity = block.identity();
        if identity.upstream_repository != self.index.upstream_repository
            || identity.upstream_revision != self.index.upstream_revision
        {
            return Err(format!(
                "H3 stack b{ordinal:02}: expected base {}@{}, found {}@{}",
                self.index.upstream_repository,
                self.index.upstream_revision,
                identity.upstream_repository,
                identity.upstream_revision
            ));
        }
        Ok(block)
    }

    fn load_block<U: Upload>(
        &self,
        pin: &BlockPin,
        backend: &mut U,
        budget: MemoryBudget,
    ) -> Result<[U::Weight; TENSOR_COUNT], String> {
        load_prepared(self.prepare(pin)?, self.index.recipe, backend, budget)
            .map_err(|e| format!("H3 stack b{:02}: {e}", pin.block))
    }
}

fn checked_add(a: u64, b: u64) -> Result<u64, String> {
    a.checked_add(b)
        .ok_or_else(|| "H3 stack memory reservation overflow".into())
}

pub(crate) struct DigestSink;
impl Upload for DigestSink {
    type Staging = Vec<u8>;
    type Weight = ();

    fn staging(&mut self, bytes: usize) -> Result<Self::Staging, String> {
        Ok(vec![0; bytes])
    }

    fn allocate(&mut self, _: usize) -> Result<Self::Weight, String> {
        Ok(())
    }

    fn copy(&mut self, _: &mut (), _: usize, _: &[u8]) -> Result<(), String> {
        Ok(())
    }
}

#[cfg(test)]
mod tests;
