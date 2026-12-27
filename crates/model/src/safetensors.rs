use serde::Deserialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Deserialize, Debug)]
struct IndexFile {
    weight_map: HashMap<String, String>,
    metadata: Option<serde_json::Value>,
}

#[derive(Default)]
struct IndexedShard {
    tensors: HashSet<String>,
    components: u8,
}

struct Shard {
    file: Arc<File>,
    checkpoint: Option<serde_json::Value>,
    components: u8,
    index_mismatch: Option<String>,
}

const BACKBONE: u8 = 1;
const DSPARK: u8 = 2;
const ENGRAM: u8 = 4;
const ENGRAM_TABLE: u8 = 8;

fn component(tensor: &str, layer_ids: Option<&[usize]>) -> u8 {
    if let Some(layers) = layer_ids {
        let layer = tensor.strip_prefix("layers.")
            .and_then(|s| s.split_once('.'))
            .and_then(|(id, _)| id.parse().ok());
        if layer.is_some_and(|id| !layers.contains(&id)) {
            return 0;
        }
    }
    if tensor.starts_with("mtp.") {
        DSPARK
    } else if tensor.contains(".engram.embed.") {
        ENGRAM_TABLE
    } else if tensor.contains(".engram.") {
        ENGRAM
    } else {
        BACKBONE
    }
}

fn selected_components(dspark: bool, engram: bool, table: bool) -> u8 {
    BACKBONE | (u8::from(dspark) * DSPARK) | (u8::from(engram) * ENGRAM) | (u8::from(table) * ENGRAM_TABLE)
}

#[derive(Deserialize, Debug, Clone)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

pub struct SafetensorsStore {
    dir: PathBuf,
    files: HashMap<String, Shard>,
    index_metadata: Option<serde_json::Value>,
    missing_components: u8,
    entries: HashMap<String, (String, u64, TensorMeta)>,
}

impl SafetensorsStore {
    pub fn open<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        Self::open_deepseek_layers(dir.as_ref(), None)
    }

    pub(crate) fn open_deepseek_layers(dir: &Path, layer_ids: Option<&[usize]>) -> Result<Self, String> {
        let idx_path = dir.join("model.safetensors.index.json");
        let indexed = idx_path.exists();
        let (fnames, index_metadata) = if indexed {
            let txt = std::fs::read_to_string(&idx_path).map_err(|e| e.to_string())?;
            let idx: IndexFile = serde_json::from_str(&txt).map_err(|e| e.to_string())?;
            let mut files: BTreeMap<_, IndexedShard> = BTreeMap::new();
            for (tensor, filename) in idx.weight_map {
                let shard = files.entry(filename).or_default();
                shard.components |= component(&tensor, layer_ids);
                if layer_ids.is_some() {
                    shard.tensors.insert(tensor);
                }
            }
            (files, idx.metadata)
        } else {
            ([(String::from("model.safetensors"), IndexedShard::default())].into(), None)
        };

        let mut files = HashMap::new();
        let mut entries = HashMap::new();
        let mut missing_components = 0;
        for (fname, expected) in fnames {
            let fpath = dir.join(&fname);
            if !fpath.exists() {
                // Parity runs may use partial directories, but an absent
                // active shard must not contribute to verified provenance.
                missing_components |= expected.components;
                continue;
            }
            let mut f = File::open(&fpath).map_err(|e| format!("open {:?}: {}", fpath, e))?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf).map_err(|e| format!("{fname}: {e}"))?;
            let hlen = u64::from_le_bytes(len_buf);
            // The safetensors format bounds headers to 100 MB.
            let file_len = f.metadata().map_err(|e| format!("{fname}: {e}"))?.len();
            if hlen > 100_000_000 || hlen > file_len.saturating_sub(8) {
                return Err(format!("{fname}: invalid safetensors header length {hlen}"));
            }
            let mut hbuf = vec![0u8; hlen as usize];
            f.read_exact(&mut hbuf).map_err(|e| format!("{fname}: {e}"))?;
            let mut raw: HashMap<String, serde_json::Value> =
                serde_json::from_slice(&hbuf).map_err(|e| format!("{fname}: {e}"))?;
            let checkpoint = raw.remove("__metadata__")
                .and_then(|mut meta| meta.as_object_mut()?.remove("fuego_checkpoint"));
            let index_mismatch = if indexed && layer_ids.is_some() {
                let missing = expected.tensors.iter().filter(|name| !raw.contains_key(*name)).min();
                let foreign = raw.keys().filter(|name| !expected.tensors.contains(*name)).min();
                if missing.is_some() || foreign.is_some() {
                    Some(format!("{fname}: tensor names disagree with model.safetensors.index.json (missing: {missing:?}; foreign: {foreign:?})"))
                } else {
                    None
                }
            } else {
                None
            };
            let base = 8 + hlen;
            let mut components = expected.components;
            let mut payload_end = 0;
            for (k, v) in raw {
                components |= component(&k, layer_ids);
                let meta: TensorMeta = serde_json::from_value(v).map_err(|e| format!("{fname}: {k}: {e}"))?;
                let [start, end] = meta.data_offsets;
                if start > end || end as u64 > file_len - base {
                    return Err(format!("{fname}: {k}: invalid or truncated tensor payload"));
                }
                payload_end = payload_end.max(end as u64);
                entries.insert(k, (fname.clone(), base, meta));
            }
            let index_mismatch = index_mismatch.or_else(|| {
                (indexed && layer_ids.is_some() && payload_end != file_len - base)
                    .then(|| format!("{fname}: file length disagrees with safetensors payload extent"))
            });
            files.insert(fname, Shard { file: Arc::new(f), checkpoint, components, index_mismatch });
        }
        Ok(Self { dir: dir.to_path_buf(), files, entries, index_metadata, missing_components })
    }

    pub(crate) fn validate_deepseek_index(&self, dspark: bool, engram: bool) -> Result<(), String> {
        let active = selected_components(dspark, engram, engram);
        let mismatch = self.files.values()
            .filter(|shard| shard.components & active != 0)
            .filter_map(|shard| shard.index_mismatch.as_ref())
            .min();
        match mismatch {
            Some(err) => Err(err.clone()),
            None => Ok(()),
        }
    }

    pub(crate) fn missing_checkpoint_files(&self, dspark: bool, engram: bool, table: bool) -> bool {
        self.missing_components & selected_components(dspark, engram, table) != 0
    }

    pub(crate) fn index_metadata(&self) -> Option<&serde_json::Value> {
        self.index_metadata.as_ref()
    }

    pub(crate) fn checkpoint_files(&self, dspark: bool, engram: bool, table: bool) -> impl Iterator<Item = (&str, Option<&serde_json::Value>, bool)> {
        let active = selected_components(dspark, engram, table);
        self.files.iter().filter(move |(_, shard)| shard.components & active != 0)
            .map(|(name, shard)| {
                let linked_table = shard.checkpoint.is_none()
                    && shard.components & ENGRAM_TABLE != 0
                    && self.dir.join(name).is_symlink();
                (name.as_str(), shard.checkpoint.as_ref(), linked_table)
            })
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta, String> {
        self.entries
            .get(name)
            .map(|(_, _, m)| m)
            .ok_or_else(|| format!("missing tensor: {}", name))
    }

    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let (fname, base, meta) = self
            .entries
            .get(name)
            .ok_or_else(|| format!("missing tensor: {}", name))?;
        let nbytes = meta.data_offsets[1] - meta.data_offsets[0];
        let f = &self.files.get(fname).ok_or_else(|| format!("file handle missing: {}", fname))?.file;
        let mut buf = vec![0u8; nbytes];
        f.read_exact_at(&mut buf, base + meta.data_offsets[0] as u64)
            .map_err(|e| e.to_string())?;
        Ok(buf)
    }

    /// Read a contiguous row range `[r0 .. r0 + nr]` of a 2D tensor directly via `pread` (no full-tensor read!).
    pub fn read_rows_into(&self, name: &str, row_bytes: usize, r0: usize, nr: usize, dst: &mut [u8]) -> Result<(), String> {
        let (fname, base, meta) = self
            .entries
            .get(name)
            .ok_or_else(|| format!("missing tensor: {}", name))?;
        let f = &self.files.get(fname).ok_or_else(|| format!("file handle missing: {}", fname))?.file;
        let off = base + meta.data_offsets[0] as u64 + (r0 * row_bytes) as u64;
        f.read_exact_at(&mut dst[..nr * row_bytes], off)
            .map_err(|e| format!("pread {}: {}", name, e))
    }

    pub fn read_f32_scalar(&self, name: &str) -> Result<f32, String> {
        let b = self.read_bytes(name)?;
        if b.len() != 4 {
            return Err(format!("expected 4-byte f32 for {}, got {}", name, b.len()));
        }
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Return the inspected file and tensor offset for zero-RAM `pread()` access.
    pub(crate) fn locate(&self, name: &str) -> Result<(&Arc<File>, u64, &TensorMeta), String> {
        let (fname, base, meta) = self
            .entries
            .get(name)
            .ok_or_else(|| format!("missing tensor: {}", name))?;
        let start = base.checked_add(meta.data_offsets[0] as u64)
            .ok_or_else(|| format!("{name}: invalid tensor offset"))?;
        Ok((&self.files[fname].file, start, meta))
    }
}
