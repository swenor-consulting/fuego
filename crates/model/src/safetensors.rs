use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

#[derive(Deserialize, Debug)]
struct IndexFile {
    weight_map: HashMap<String, String>,
    metadata: Option<serde_json::Value>,
}

struct Shard {
    file: File,
    checkpoint: Option<serde_json::Value>,
    engram_only: bool,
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
    missing_backbone_shard: bool,
    missing_engram_shard: bool,
    entries: HashMap<String, (String, u64, TensorMeta)>,
}

impl SafetensorsStore {
    pub fn open<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let dir = dir.as_ref().to_path_buf();
        let idx_path = dir.join("model.safetensors.index.json");
        let (fnames, index_metadata) = if idx_path.exists() {
            let txt = std::fs::read_to_string(&idx_path).map_err(|e| e.to_string())?;
            let idx: IndexFile = serde_json::from_str(&txt).map_err(|e| e.to_string())?;
            let mut uniq = std::collections::BTreeMap::new();
            for (tensor, filename) in idx.weight_map {
                let engram_only = tensor.contains(".engram.");
                *uniq.entry(filename).or_insert(true) &= engram_only;
            }
            (uniq, idx.metadata)
        } else {
            ([(String::from("model.safetensors"), false)].into(), None)
        };

        let mut files = HashMap::new();
        let mut entries = HashMap::new();
        let mut missing_backbone_shard = false;
        let mut missing_engram_shard = false;
        for (fname, engram_only) in fnames {
            let fpath = dir.join(&fname);
            if !fpath.exists() {
                // Parity runs may use partial directories, but an absent
                // active shard must not contribute to verified provenance.
                if engram_only {
                    missing_engram_shard = true;
                } else {
                    missing_backbone_shard = true;
                }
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
            let engram_only = !raw.is_empty() && raw.keys().all(|k| k.contains(".engram."));
            let base = 8 + hlen;
            for (k, v) in raw {
                let meta: TensorMeta = serde_json::from_value(v).map_err(|e| format!("{fname}: {k}: {e}"))?;
                entries.insert(k, (fname.clone(), base, meta));
            }
            files.insert(fname, Shard { file: f, checkpoint, engram_only });
        }
        Ok(Self { dir, files, entries, index_metadata, missing_backbone_shard, missing_engram_shard })
    }

    pub(crate) fn missing_checkpoint_files(&self, engram: bool) -> bool {
        self.missing_backbone_shard || (engram && self.missing_engram_shard)
    }

    pub(crate) fn index_metadata(&self) -> Option<&serde_json::Value> {
        self.index_metadata.as_ref()
    }

    pub(crate) fn checkpoint_files(&self, engram: bool) -> impl Iterator<Item = (&str, &File, Option<&serde_json::Value>)> {
        self.files.iter().filter(move |(_, shard)| engram || !shard.engram_only)
            .map(|(name, shard)| (name.as_str(), &shard.file, shard.checkpoint.as_ref()))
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

    /// Return `(full_file_path, byte_offset_in_file, TensorMeta)` for zero-RAM `pread()` access (e.g. Engram tables).
    pub fn locate(&self, name: &str) -> Result<(PathBuf, u64, TensorMeta), String> {
        let (fname, base, meta) = self
            .entries
            .get(name)
            .ok_or_else(|| format!("missing tensor: {}", name))?;
        let start = base.checked_add(meta.data_offsets[0] as u64)
            .ok_or_else(|| format!("{name}: invalid tensor offset"))?;
        Ok((self.dir.join(fname), start, meta.clone()))
    }
}
