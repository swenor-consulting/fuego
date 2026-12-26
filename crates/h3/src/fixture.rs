//! Read only the maintainer-selected tensors from local safetensors fixtures.
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

pub const MAX_ROWS: usize = 4096;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

pub struct Fixture {
    file: File,
    data: u64,
    bytes: u64,
    entries: BTreeMap<String, serde_json::Value>,
}

impl Fixture {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        let bytes = file.metadata().map_err(|e| e.to_string())?.len();
        let mut length = [0; 8];
        file.read_exact(&mut length).map_err(|e| e.to_string())?;
        let length = u64::from_le_bytes(length);
        if !(2..=1 << 20).contains(&length) || length + 8 > bytes {
            return Err("invalid safetensors header length".into());
        }
        let mut header = vec![0; length as usize];
        file.read_exact(&mut header).map_err(|e| e.to_string())?;
        let entries = serde_json::from_slice(&header).map_err(|e| e.to_string())?;
        Ok(Self {
            file,
            data: length + 8,
            bytes,
            entries,
        })
    }

    fn entry(&self, name: &str) -> Result<Entry, String> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| format!("missing fixture tensor {name}"))?;
        Entry::deserialize(entry).map_err(|e| format!("fixture tensor {name}: {e}"))
    }

    pub fn rows(&self, name: &str, width: usize) -> Result<usize, String> {
        let entry = self.entry(name)?;
        match entry.shape.as_slice() {
            &[rows, cols] if cols == width && (1..=MAX_ROWS).contains(&rows) => Ok(rows),
            &[rows, cols] if cols == width => Err(format!(
                "H3 exact attention supports 1..={MAX_ROWS} rows; got {rows}"
            )),
            _ => Err(format!("expected packed [rows,{width}] for {name}")),
        }
    }

    pub fn read(&mut self, name: &str, dtype: &str, shape: &[usize]) -> Result<Vec<u8>, String> {
        let entry = self.entry(name)?;
        if entry.dtype != dtype || entry.shape != shape {
            return Err(format!(
                "expected fixture tensor {name} to be {dtype} {shape:?}"
            ));
        }
        let item_bytes = match dtype {
            "F32" => 4,
            "BF16" => 2,
            _ => return Err("unsupported fixture dtype".into()),
        };
        let len = shape
            .iter()
            .try_fold(item_bytes, |total: usize, &dim| total.checked_mul(dim))
            .ok_or("fixture tensor too large")?;
        let [start, end] = entry.data_offsets;
        if end.checked_sub(start) != Some(len as u64) || end > self.bytes - self.data {
            return Err(format!("fixture tensor {name} byte range is invalid"));
        }
        let mut data = vec![0; len];
        self.file
            .seek(SeekFrom::Start(self.data + start))
            .map_err(|e| e.to_string())?;
        self.file.read_exact(&mut data).map_err(|e| e.to_string())?;
        Ok(data)
    }
}

pub fn route_rows(spec: &str, rows: usize) -> Result<Vec<u8>, String> {
    if !(1..=MAX_ROWS).contains(&rows) {
        return Err("unsupported H3 row count".into());
    }
    let mut tags = Vec::with_capacity(rows);
    for run in spec.split(',') {
        let (count, tag) = run.split_once(':').ok_or("row runs must use count:tag")?;
        let count = count
            .parse::<usize>()
            .map_err(|_| "invalid row run length")?;
        let tag = tag.parse::<u8>().map_err(|_| "invalid row tag")?;
        if count == 0 || count > rows - tags.len() || tag >= 6 {
            return Err("row runs exceed input or contain an invalid tag".into());
        }
        tags.resize(tags.len() + count, tag);
    }
    if tags.len() != rows {
        return Err("row runs do not cover the packed input".into());
    }
    Ok(tags)
}

pub fn rope_pairs(data: Vec<u8>) -> Result<Vec<u8>, String> {
    let mut pairs = Vec::with_capacity(data.len() / 2);
    for matrix in data.chunks_exact(8) {
        let [c0, c1, neg_s0, neg_s1, s0, s1, c2, c3]: [u8; 8] = matrix.try_into().unwrap();
        let signed_zeros = s0 == 0 && (s1 & 0x7f) == 0 && neg_s0 == 0 && (neg_s1 & 0x7f) == 0;
        if [c0, c1] != [c2, c3] || ([neg_s0, neg_s1] != [s0, s1 ^ 0x80] && !signed_zeros) {
            return Err("expected BF16 rotary matrix [cos,-sin;sin,cos]".into());
        }
        pairs.extend_from_slice(&[c0, c1, s0, s1]);
    }
    if data.len() % 8 != 0 {
        return Err("truncated H3 rotary matrix".into());
    }
    Ok(pairs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_tags_cover_each_input_row_once() {
        assert_eq!(route_rows("2:1,1:3,2:0", 5).unwrap(), [1, 1, 3, 0, 0]);
        for (spec, rows) in [
            ("2:1", 3),
            ("3:6", 3),
            ("5:3", 4),
            ("4097:0", 4097),
            ("0:0,1:1", 1),
        ] {
            assert!(route_rows(spec, rows).is_err(), "{spec}, {rows}");
        }
    }

    #[test]
    fn rotary_preserves_sine_sign_and_rejects_nonsymmetric_diagonal() {
        let c = [0x00, 0x3f];
        let s = [0x00, 0xbf];
        assert_eq!(rope_pairs([c, c, s, c].concat()).unwrap(), [c, s].concat());
        assert!(rope_pairs([c, c, s, s].concat()).is_err());
        assert!(rope_pairs(vec![0; 7]).is_err());
    }
}
