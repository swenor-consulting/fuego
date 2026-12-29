//! 4-Ring-Spark MAGI-2 binary rank pack format (`magi2_rank{r}.fpack`).
//!
//! Layout:
//!   - 4096-byte aligned tensor payloads for zero-copy `mmap` / direct `pread` into GB10 UMA memory.
//!   - Stores ONLY the tensors owned by `rank`:
//!     - Replicated: adapters, 4 dense layers, non-MoE weights of 36 MoE layers, routers (10.21 GB)
//!     - Sharded 4-way: local 4 MoE heads (`1024` experts of `W_gate_up`, `W_down`, and scales: 58.66 GB)
//!   - Total per rank: 68.87 GB, bound to its manifest by a header identity;
//!     the manifest also records a full SHA-256 for offline verification.

use crate::config::{ShardPlan, NUM_LAYERS};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Component, Path},
};

const INDEX: &str = "model.safetensors.index.json";
const AUDIO_STATS: &str = "audio_latent_stats.safetensors";

pub const PACK_MAGIC: &[u8; 8] = b"FMAGI2P2";
const LEGACY_MAGIC: &[u8; 8] = b"FMAGI2P1";
const PACK_HEADER_BYTES: u64 = (PACK_MAGIC.len() + 32) as u64;
pub const ALIGN: u64 = 4096;
pub const REPACK_COMMAND: &str =
    "fuego-magi2-pack <model_dir> <out_dir> <rank> <world_size> <sha256sums> [--layers 0,2]";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PackTensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RankPackManifest {
    pub rank: usize,
    pub world_size: usize,
    pub num_layers: usize,
    pub expert_start: usize,
    pub local_experts: usize,
    pub total_bytes: u64,
    /// SHA-256 of the verified model input checksum list.
    pub source_checksums_sha256: String,
    /// SHA-256 of the canonical layout and source identity, also stored in the pack header.
    pub pack_id: String,
    /// SHA-256 of the entire .fpack file, including its header and alignment padding.
    pub pack_sha256: String,
    pub tensors: Vec<PackTensorEntry>,
}

/// Serialize the canonical layout directly into a digest without buffering it.
struct DigestWriter(Sha256);

impl Write for DigestWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn hex_string(digest: &[u8; 32]) -> String {
    String::from_utf8(fuego_bundle::digest_hex(digest).to_vec()).expect("hex is ASCII")
}

impl RankPackManifest {
    pub fn read(reader: impl Read) -> Result<Self, String> {
        serde_json::from_reader(reader)
            .map_err(|e| format!("parse rank pack manifest: {e}; regenerate with `{REPACK_COMMAND}`"))
    }

    fn canonical_id(&self) -> Result<[u8; 32], String> {
        let mut writer = DigestWriter(Sha256::new());
        writer.0.update(PACK_MAGIC);
        // Keep this encoding stable for this version of PACK_MAGIC. Tensor entries
        // are ordered as written, with descriptor fields in PackTensorEntry order.
        serde_json::to_writer(
            &mut writer,
            &(
                &self.source_checksums_sha256,
                self.rank,
                self.world_size,
                self.num_layers,
                self.expert_start,
                self.local_experts,
                self.total_bytes,
                &self.tensors,
            ),
        )
        .map_err(|e| format!("encode pack identity: {e}"))?;
        Ok(*writer.0.finalize().as_ref())
    }

    /// Check that an independently verified file digest is the one named by this manifest.
    pub fn verify_pack_sha256(&self, sha256: &str) -> Result<(), String> {
        if self.pack_sha256.eq_ignore_ascii_case(sha256) {
            return Ok(());
        }
        Err(format!(
            "pack SHA-256 mismatch for manifest rank {}/{}: expected {}, got {sha256}",
            self.rank, self.world_size, self.pack_sha256
        ))
    }

    /// Verify the entire file and rewind the same handle.
    pub fn verify_pack(&self, file: &mut File) -> Result<(), String> {
        let id = self.verify_pack_header(file)?;
        let mut hasher = Sha256::new();
        hasher.update(PACK_MAGIC);
        hasher.update(id);
        let mut buf = [0; 128 * 1024];
        loop {
            let count = file.read(&mut buf).map_err(|e| format!("read pack: {e}"))?;
            if count == 0 {
                break;
            }
            hasher.update(&buf[..count]);
        }
        let actual = fuego_bundle::digest_hex(hasher.finalize().as_ref());
        self.verify_pack_sha256(std::str::from_utf8(&actual).expect("hex is ASCII"))?;
        file.rewind().map_err(|e| format!("rewind pack: {e}"))
    }

    /// Check the open pack's size, format, and manifest binding without reading tensor data.
    /// On success the handle is positioned immediately after the header.
    pub fn verify_pack_header(&self, file: &mut File) -> Result<[u8; 32], String> {
        let metadata = file.metadata().map_err(|e| format!("stat pack: {e}"))?;
        if !metadata.is_file() {
            return Err("pack is not a regular file".into());
        }
        file.rewind().map_err(|e| format!("rewind pack: {e}"))?;
        let mut magic = [0; PACK_MAGIC.len()];
        file.read_exact(&mut magic)
            .map_err(|e| format!("read pack magic: {e}"))?;
        if &magic == LEGACY_MAGIC {
            return Err(format!("legacy pack has no identity; regenerate with `{REPACK_COMMAND}`"));
        }
        if &magic != PACK_MAGIC {
            return Err("invalid pack magic".into());
        }
        if metadata.len() != self.total_bytes {
            return Err(format!(
                "pack size mismatch for manifest rank {}/{}: expected {} bytes, got {}",
                self.rank, self.world_size, self.total_bytes, metadata.len()
            ));
        }

        let mut id = [0; 32];
        file.read_exact(&mut id)
            .map_err(|e| format!("read pack identity: {e}"))?;
        let expected = self.canonical_id()?;
        if self.pack_id.as_bytes() != &fuego_bundle::digest_hex(&expected) {
            return Err("pack identity mismatch: manifest ID does not match its layout".into());
        }
        if id != expected {
            return Err(format!(
                "pack identity mismatch for manifest rank {}/{}",
                self.rank, self.world_size
            ));
        }
        Ok(id)
    }
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct StTensorMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

fn read_st_header(file: &mut File) -> Result<(u64, BTreeMap<String, StTensorMeta>), String> {
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
    let hdr_len = u64::from_le_bytes(len_buf);
    let mut hdr_bytes = vec![0u8; hdr_len as usize];
    file.read_exact(&mut hdr_bytes).map_err(|e| e.to_string())?;
    let raw: serde_json::Value =
        serde_json::from_slice(&hdr_bytes).map_err(|e| format!("parse safetensors header: {e}"))?;
    let obj = raw
        .as_object()
        .ok_or_else(|| "safetensors header not a JSON object".to_string())?;
    let mut map = BTreeMap::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let meta: StTensorMeta =
            serde_json::from_value(v.clone()).map_err(|e| format!("tensor {k} meta: {e}"))?;
        map.insert(k.clone(), meta);
    }
    Ok((8 + hdr_len, map))
}

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

/// Verify the operator's SHA-256 list and retain the very handles we checked.
fn checked_model_files(dir: &Path, manifest: &str) -> Result<BTreeMap<String, File>, String> {
    let mut files = BTreeMap::new();
    let mut buffer = vec![0; 8 * 1024 * 1024];
    for (line_no, line) in manifest.lines().enumerate() {
        let Some((hash, name)) = line.split_once(' ') else {
            return Err(format!("invalid checksum record on line {}", line_no + 1));
        };
        let name = name.strip_prefix([' ', '*']).unwrap_or(name);
        let mut components = Path::new(name).components();
        if hash.len() != 64
            || !hash.bytes().all(|b| b.is_ascii_hexdigit())
            || !matches!(components.next(), Some(Component::Normal(n)) if n == name)
            || components.next().is_some()
        {
            return Err(format!("invalid checksum record on line {}", line_no + 1));
        }
        let path = dir.join(name);
        let metadata = fs::symlink_metadata(&path).map_err(|e| format!("stat {name}: {e}"))?;
        if !metadata.is_file() {
            return Err(format!("{name}: not a regular file"));
        }
        let mut file = File::open(path).map_err(|e| format!("open {name}: {e}"))?;
        let mut hasher = Sha256::new();
        loop {
            let count = file.read(&mut buffer).map_err(|e| format!("read {name}: {e}"))?;
            if count == 0 {
                break;
            }
            hasher.update(&buffer[..count]);
        }
        let actual = fuego_bundle::digest_hex(hasher.finalize().as_ref());
        if !actual.eq_ignore_ascii_case(hash.as_bytes()) {
            return Err(format!("{name}: SHA-256 mismatch"));
        }
        file.rewind().map_err(|e| format!("rewind {name}: {e}"))?;
        if files.insert(name.to_owned(), file).is_some() {
            return Err(format!("duplicate checksum record for {name}"));
        }
    }
    Ok(files)
}

struct PackOutput<'a> {
    path: &'a Path,
    file: File,
    keep: bool,
}

impl<'a> PackOutput<'a> {
    fn create(path: &'a Path) -> Result<Self, String> {
        let file = File::create_new(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        Ok(Self {
            path,
            file,
            keep: false,
        })
    }

    fn write_all(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.file
            .write_all(bytes)
            .map_err(|e| format!("write {}: {e}", self.path.display()))
    }
}

impl Drop for PackOutput<'_> {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_file(self.path);
        }
    }
}

/// Pack a single rank's resident file after checking the index, audio statistics, and
/// every indexed shard, including shards excluded by `only_layers`.
/// Streams in 16 MiB chunks so peak host RAM stays under ~64 MiB.
pub fn build_rank_pack(
    model_dir: &Path,
    checksums: &Path,
    out_data_path: &Path,
    out_manifest_path: &Path,
    plan: ShardPlan,
    only_layers: Option<&[usize]>,
) -> Result<RankPackManifest, String> {
    let checksums = fs::read_to_string(checksums).map_err(|e| format!("read checksums: {e}"))?;
    let mut files = checked_model_files(model_dir, &checksums)?;
    let source_checksums_sha256 = hex_string(Sha256::digest(checksums.as_bytes()).as_ref());
    let index = files.remove(INDEX).ok_or("missing checksum for model index")?;
    let idx: SafetensorsIndex = serde_json::from_reader(std::io::BufReader::new(index))
        .map_err(|e| format!("parse index: {e}"))?;
    files.remove(AUDIO_STATS).ok_or("missing checksum for audio statistics")?;
    for shard in idx.weight_map.values() {
        if !files.contains_key(shard) {
            return Err(format!("missing checksum for {shard}"));
        }
    }

    // Group tensors by shard file so each safetensors shard is opened only once!
    let mut by_shard: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (tensor_name, shard_name) in &idx.weight_map {
        if tensor_name.ends_with(".comfy_quant") {
            continue;
        }
        if let Some(allowed) = only_layers {
            if let Some(rest) = tensor_name.strip_prefix("block.layers.") {
                if let Some(dot) = rest.find('.') {
                    if let Ok(li) = rest[..dot].parse::<usize>() {
                        if !allowed.contains(&li) {
                            continue;
                        }
                    }
                }
            }
        }
        by_shard
            .entry(shard_name.clone())
            .or_default()
            .push(tensor_name.clone());
    }

    // Finalize the rank layout before writing the header, retaining the checked
    // shard handles and planned source offsets for the single payload pass.
    let mut end = PACK_HEADER_BYTES;
    let mut entries = Vec::new();
    let mut sources = Vec::with_capacity(by_shard.len());
    let mut source_offsets = Vec::new();
    for (shard_name, mut tensor_names) in by_shard {
        tensor_names.sort();
        let mut sf = files.remove(&shard_name).expect("checked indexed shard");
        let (data_base, header) = read_st_header(&mut sf)?;
        let first = entries.len();

        for name in tensor_names {
            let meta = header
                .get(&name)
                .ok_or_else(|| format!("missing tensor {name} in {shard_name}"))?;
            let orig_bytes = meta.data_offsets[1] - meta.data_offsets[0];

            // Determine whether this tensor is sharded along dim 0 (experts) or replicated
            let is_expert_bank = name.contains(".moe_mlp.W_gate_up.")
                || name.contains(".moe_mlp.W_down.")
                || name.contains(".moe_mlp.router.");

            let (src_rel_off, copy_bytes, new_shape) = if is_expert_bank && plan.world_size > 1 {
                let total_e = meta.shape[0];
                if total_e % plan.world_size != 0 {
                    return Err(format!(
                        "tensor {name} dim0 {total_e} not divisible by {}",
                        plan.world_size
                    ));
                }
                let per_e_bytes = orig_bytes / (total_e as u64);
                let start_e = plan.expert_start as u64;
                let count_e = plan.local_experts as u64;
                let mut sh = meta.shape.clone();
                sh[0] = plan.local_experts;
                (start_e * per_e_bytes, count_e * per_e_bytes, sh)
            } else {
                (0u64, orig_bytes, meta.shape.clone())
            };

            let offset = align_up(end, ALIGN);
            source_offsets.push(data_base + meta.data_offsets[0] + src_rel_off);
            entries.push(PackTensorEntry {
                name,
                dtype: meta.dtype.clone(),
                shape: new_shape,
                offset,
                nbytes: copy_bytes,
            });
            end = offset + copy_bytes;
        }
        sources.push((sf, first..entries.len()));
    }

    let mut manifest = RankPackManifest {
        rank: plan.rank,
        world_size: plan.world_size,
        num_layers: NUM_LAYERS,
        expert_start: plan.expert_start,
        local_experts: plan.local_experts,
        total_bytes: end,
        source_checksums_sha256,
        pack_id: String::new(),
        pack_sha256: String::new(),
        tensors: entries,
    };
    let id = manifest.canonical_id()?;
    manifest.pack_id = hex_string(&id);

    // Claim both paths without replacing existing files before streaming the payload.
    let mut data_output = PackOutput::create(out_data_path)?;
    let mut manifest_output = PackOutput::create(out_manifest_path)?;
    let mut hasher = Sha256::new();
    let mut write_pack = |bytes: &[u8]| -> Result<(), String> {
        data_output.write_all(bytes)?;
        hasher.update(bytes);
        Ok(())
    };
    write_pack(PACK_MAGIC)?;
    write_pack(&id)?;

    let mut cursor = PACK_HEADER_BYTES;
    let mut buf = vec![0u8; 16 * 1024 * 1024];
    const PAD_ZEROS: [u8; ALIGN as usize] = [0; ALIGN as usize];
    for (mut sf, range) in sources {
        for (entry, &src_offset) in manifest.tensors[range.clone()].iter().zip(&source_offsets[range])
        {
            if entry.offset > cursor {
                write_pack(&PAD_ZEROS[..(entry.offset - cursor) as usize])?;
            }
            sf.seek(SeekFrom::Start(src_offset))
                .map_err(|e| format!("seek source tensor {}: {e}", entry.name))?;
            let mut remaining = entry.nbytes;
            while remaining > 0 {
                let chunk = (remaining as usize).min(buf.len());
                sf.read_exact(&mut buf[..chunk])
                    .map_err(|e| format!("read source tensor {}: {e}", entry.name))?;
                write_pack(&buf[..chunk])?;
                remaining -= chunk as u64;
            }
            cursor = entry.offset + entry.nbytes;
        }
    }
    data_output.file.flush().map_err(|e| e.to_string())?;
    manifest.pack_sha256 = hex_string(hasher.finalize().as_ref());

    let manifest_json =
        serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    manifest_output.write_all(manifest_json.as_bytes())?;
    data_output.keep = true;
    manifest_output.keep = true;
    Ok(manifest)
}

