//! 4-Ring-Spark MAGI-2 binary rank pack format (`magi2_rank{r}.fpack`).
//!
//! Layout:
//!   - 4096-byte aligned tensor payloads for zero-copy `mmap` / direct `pread` into GB10 UMA memory.
//!   - Stores ONLY the tensors owned by `rank`:
//!     - Replicated: adapters, 4 dense layers, non-MoE weights of 36 MoE layers, routers (10.21 GB)
//!     - Sharded 4-way: local 4 MoE heads (`1024` experts of `W_gate_up`, `W_down`, and scales: 58.66 GB)
//!   - Total per rank: 68.87 GB, verified by SHA-256 manifest.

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

pub const PACK_MAGIC: &[u8; 8] = b"FMAGI2P1";
pub const ALIGN: u64 = 4096;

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
    pub tensors: Vec<PackTensorEntry>,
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

    let mut out_file = File::create(out_data_path)
        .map_err(|e| format!("create {}: {e}", out_data_path.display()))?;
    out_file.write_all(PACK_MAGIC).map_err(|e| e.to_string())?;
    let mut cursor: u64 = PACK_MAGIC.len() as u64;

    let mut entries = Vec::new();
    let mut buf = vec![0u8; 16 * 1024 * 1024];
    let pad_zeros = vec![0u8; ALIGN as usize];

    for (shard_name, mut tensor_names) in by_shard {
        tensor_names.sort();
        let mut sf = files.remove(&shard_name).expect("checked indexed shard");
        let (data_base, header) = read_st_header(&mut sf)?;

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

            let aligned = align_up(cursor, ALIGN);
            if aligned > cursor {
                out_file
                    .write_all(&pad_zeros[..(aligned - cursor) as usize])
                    .map_err(|e| e.to_string())?;
                cursor = aligned;
            }

            let abs_src = data_base + meta.data_offsets[0] + src_rel_off;
            sf.seek(SeekFrom::Start(abs_src))
                .map_err(|e| e.to_string())?;

            let mut remaining = copy_bytes;
            while remaining > 0 {
                let chunk = (remaining as usize).min(buf.len());
                sf.read_exact(&mut buf[..chunk])
                    .map_err(|e| e.to_string())?;
                out_file
                    .write_all(&buf[..chunk])
                    .map_err(|e| e.to_string())?;
                remaining -= chunk as u64;
            }

            entries.push(PackTensorEntry {
                name,
                dtype: meta.dtype.clone(),
                shape: new_shape,
                offset: cursor,
                nbytes: copy_bytes,
            });
            cursor += copy_bytes;
        }
    }

    out_file.flush().map_err(|e| e.to_string())?;

    let manifest = RankPackManifest {
        rank: plan.rank,
        world_size: plan.world_size,
        num_layers: NUM_LAYERS,
        expert_start: plan.expert_start,
        local_experts: plan.local_experts,
        total_bytes: cursor,
        tensors: entries,
    };
    let manifest_json =
        serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(out_manifest_path, manifest_json)
        .map_err(|e| format!("write {}: {e}", out_manifest_path.display()))?;
    Ok(manifest)
}

