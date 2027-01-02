//! Read only the maintainer-selected tensors from local safetensors fixtures.
use crate::case::check_digest;
use serde::{
    de::{self, MapAccess, Visitor},
    Deserialize, Deserializer,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{btree_map::Entry as MapEntry, BTreeMap},
    fmt,
    fs::{File, OpenOptions},
    io::{Cursor, Read, Seek, SeekFrom},
    os::unix::fs::OpenOptionsExt,
    path::Path,
};

pub const MAX_ROWS: usize = 55_730;
const MAX_HEADER_BYTES: u64 = 8192;
// An eight-pass sampler trace has 100 tensors, including the two recorded returns.
const MAX_SAMPLER_HEADER_BYTES: u64 = 16_384;
// Linux UAPI (asm-generic/fcntl.h), shared by the Spark and x86_64 CI.
pub(crate) const O_NONBLOCK: i32 = 0o4000;
// One fixture header at a time: raw JSON, decoded entries and parser/hash scratch.
pub const FIXTURE_HEADER_BUDGET: u64 = 256 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

struct Header(BTreeMap<String, Entry>);

impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct UniqueNames;

        impl<'de> Visitor<'de> for UniqueNames {
            type Value = Header;

            fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
                out.write_str("a safetensors header with unique names")
            }

            fn visit_map<M: MapAccess<'de>>(self, mut source: M) -> Result<Header, M::Error> {
                let mut entries = BTreeMap::new();
                let mut metadata = false;
                while let Some(name) = source.next_key::<String>()? {
                    if name == "__metadata__" {
                        if metadata {
                            return Err(de::Error::duplicate_field("__metadata__"));
                        }
                        metadata = true;
                        source.next_value::<BTreeMap<String, String>>()?;
                        continue;
                    }
                    match entries.entry(name) {
                        MapEntry::Occupied(_) => {
                            return Err(de::Error::custom("duplicate safetensors header name"));
                        }
                        MapEntry::Vacant(slot) => {
                            slot.insert(source.next_value()?);
                        }
                    }
                }
                Ok(Header(entries))
            }
        }

        deserializer.deserialize_map(UniqueNames)
    }
}

pub struct Fixture<R = File> {
    reader: R,
    data: u64,
    bytes: u64,
    entries: BTreeMap<String, Entry>,
}

pub(crate) fn open_regular(path: &Path, nonregular: &str) -> Result<(File, u64), String> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NONBLOCK)
        .open(path)
        .map_err(|e| e.to_string())?;
    let metadata = file.metadata().map_err(|e| e.to_string())?;
    if !metadata.is_file() {
        return Err(nonregular.into());
    }
    Ok((file, metadata.len()))
}

impl Fixture {
    pub fn open(path: &Path, sha256: &str, label: &str) -> Result<Self, String> {
        open_regular(path, "safetensors fixtures require a regular file")
            .and_then(|(file, bytes)| Self::open_checked(file, bytes, sha256, MAX_HEADER_BYTES))
            .map_err(|e| format!("{label}: {e}"))
    }
}

impl Fixture<Cursor<Vec<u8>>> {
    /// Retain the verified bytes when a proof cannot assume a stable source file.
    pub fn open_snapshot(path: &Path, sha256: &str, max_bytes: u64) -> Result<Self, String> {
        Self::snapshot_with_header_limit(path, sha256, max_bytes, MAX_HEADER_BYTES)
    }

    pub fn open_sampler_snapshot(
        path: &Path,
        sha256: &str,
        max_bytes: u64,
    ) -> Result<Self, String> {
        Self::snapshot_with_header_limit(path, sha256, max_bytes, MAX_SAMPLER_HEADER_BYTES)
    }

    fn snapshot_with_header_limit(
        path: &Path,
        sha256: &str,
        max_bytes: u64,
        max_header_bytes: u64,
    ) -> Result<Self, String> {
        let (mut file, bytes) = open_regular(path, "safetensors snapshots require a regular file")?;
        if bytes > max_bytes {
            return Err("safetensors file exceeds snapshot byte limit".into());
        }
        let len = usize::try_from(bytes).map_err(|_| "safetensors snapshot is too large")?;
        let mut snapshot = vec![0; len];
        file.read_exact(&mut snapshot).map_err(|e| e.to_string())?;
        if file.read(&mut [0]).map_err(|e| e.to_string())? != 0 {
            return Err("safetensors file size changed during snapshot".into());
        }
        let fixture = Self::open_checked(Cursor::new(snapshot), bytes, sha256, max_header_bytes)?;
        fixture.validate_snapshot_ranges()?;
        Ok(fixture)
    }

    fn validate_snapshot_ranges(&self) -> Result<(), String> {
        let mut ranges: Vec<_> = self
            .entries
            .values()
            .map(|entry| entry.data_offsets)
            .collect();
        ranges.sort_unstable();
        let data_bytes = self.bytes - self.data;
        let mut filled = 0;
        for [start, end] in ranges {
            if start != filled || end < start || end > data_bytes {
                return Err(
                    "snapshot tensors must cover the payload without overlaps or gaps".into(),
                );
            }
            filled = end;
        }
        if filled != data_bytes {
            return Err("snapshot tensors must cover the entire payload".into());
        }
        Ok(())
    }

    pub fn tensor(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<&[u8], String> {
        let (offset, len) = self.range(name, dtype, shape)?;
        let offset = offset as usize;
        Ok(&self.reader.get_ref()[offset..offset + len])
    }
}

impl<R: Read + Seek> Fixture<R> {
    fn open_checked(
        mut reader: R,
        bytes: u64,
        sha256: &str,
        max_header_bytes: u64,
    ) -> Result<Self, String> {
        let mut length = [0; 8];
        reader.read_exact(&mut length).map_err(|e| e.to_string())?;
        let length = u64::from_le_bytes(length);
        if !(2..=max_header_bytes).contains(&length) || length + 8 > bytes {
            return Err("invalid safetensors header length".into());
        }
        let mut header = vec![0; length as usize];
        reader.read_exact(&mut header).map_err(|e| e.to_string())?;
        let mut hash = Sha256::new();
        hash.update(length.to_le_bytes());
        hash.update(&header);
        let mut chunk = [0; 8192];
        let mut rest = bytes - length - 8;
        while rest != 0 {
            let count = rest.min(chunk.len() as u64) as usize;
            reader
                .read_exact(&mut chunk[..count])
                .map_err(|e| e.to_string())?;
            hash.update(&chunk[..count]);
            rest -= count as u64;
        }
        if reader.read(&mut chunk[..1]).map_err(|e| e.to_string())? != 0 {
            return Err("safetensors file size changed during hashing".into());
        }
        check_digest(hash, sha256, "safetensors file")?;
        // Serde type errors can include the supplied value, which may be private.
        let Header(entries) = serde_json::from_slice(&header).map_err(|e| {
            format!(
                "invalid safetensors header at line {} column {}",
                e.line(),
                e.column()
            )
        })?;
        Ok(Self {
            reader,
            data: length + 8,
            bytes,
            entries,
        })
    }

    fn entry(&self, name: &str) -> Result<&Entry, String> {
        self.entries
            .get(name)
            .ok_or_else(|| format!("missing fixture tensor {name}"))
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

    fn range(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<(u64, usize), String> {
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
        Ok((self.data + start, len))
    }

    pub fn read(&mut self, name: &str, dtype: &str, shape: &[usize]) -> Result<Vec<u8>, String> {
        let (offset, len) = self.range(name, dtype, shape)?;
        let mut data = vec![0; len];
        self.reader
            .seek(SeekFrom::Start(offset))
            .map_err(|e| e.to_string())?;
        self.reader
            .read_exact(&mut data)
            .map_err(|e| e.to_string())?;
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
    use std::{
        fs,
        os::unix::fs::symlink,
        path::PathBuf,
        process::Command,
        sync::{
            atomic::{AtomicU64, Ordering},
            mpsc,
        },
        thread,
        time::Duration,
    };

    struct LocalFile(PathBuf);
    impl LocalFile {
        fn safetensors(header: &[u8]) -> (Self, String) {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "fuego-h3-fixture-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).unwrap();
            let file = Self(dir);
            let mut raw = (header.len() as u64).to_le_bytes().to_vec();
            raw.extend_from_slice(header);
            raw.extend_from_slice(&[0x80, 0x3f]);
            fs::write(file.path(), &raw).unwrap();
            let digest = fuego_bundle::digest_hex(Sha256::digest(&raw).as_ref());
            (file, String::from_utf8(digest.to_vec()).unwrap())
        }

        fn path(&self) -> PathBuf {
            self.0.join("fixture.safetensors")
        }
    }
    impl Drop for LocalFile {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn streaming_fixture_retains_digest_and_tensor_checks_through_a_symlink() {
        let (file, hash) = LocalFile::safetensors(
            br#"{"tensor":{"dtype":"BF16","shape":[1,1],"data_offsets":[0,2]}}"#,
        );
        let link = file.0.join("regular-link");
        symlink(file.path(), &link).unwrap();
        for label in ["H3 input fixture", "H3 FP32 reference", "H3 BF16 reference"] {
            let err = Fixture::open(&link, &"0".repeat(64), label).err().unwrap();
            println!("{err}");
            assert_eq!(err, format!("{label}: safetensors file: SHA-256 mismatch"));
        }
        let mut verified = Fixture::open(&link, &hash, "H3 input fixture").unwrap();
        assert_eq!(
            verified.read("tensor", "BF16", &[1, 1]).unwrap(),
            [0x80, 0x3f]
        );
        let missing = verified.read("b1.in", "BF16", &[1, 1]).unwrap_err();
        println!("regular symlink read verified; {missing}");
        assert_eq!(missing, "missing fixture tensor b1.in");
    }

    #[test]
    fn streaming_fixture_refuses_fifo_and_symlink_without_waiting() {
        let (file, hash) = LocalFile::safetensors(
            br#"{"tensor":{"dtype":"BF16","shape":[1,1],"data_offsets":[0,2]}}"#,
        );
        let fifo = file.0.join("fifo");
        let link = file.0.join("fifo-link");
        assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
        symlink(&fifo, &link).unwrap();
        let outcomes = [("FIFO", fifo), ("FIFO symlink", link)].map(|(kind, path)| {
            let pin = hash.clone();
            let (done, result) = mpsc::channel();
            thread::spawn(move || {
                let diagnostics = ["H3 input fixture", "H3 packed fixture"]
                    .map(|label| Fixture::open(&path, &pin, label).err());
                let _ = done.send(diagnostics);
            });
            let diagnostics = result.recv_timeout(Duration::from_secs(2));
            println!("{kind}: {diagnostics:?}");
            diagnostics
        });
        for outcome in outcomes {
            assert_eq!(
                outcome.expect("fixture open must return before the two-second timeout"),
                [
                    Some("H3 input fixture: safetensors fixtures require a regular file".into()),
                    Some("H3 packed fixture: safetensors fixtures require a regular file".into()),
                ]
            );
        }
    }

    #[test]
    fn changes_to_the_open_file_cannot_change_snapshot_tensor_bytes() {
        let (file, hash) = LocalFile::safetensors(
            br#"{"tensor":{"dtype":"BF16","shape":[1,1],"data_offsets":[0,2]}}"#,
        );
        let path = file.path();
        let mut raw = fs::read(&path).unwrap();
        let limit = raw.len() as u64;
        let fixture = Fixture::open_snapshot(&path, &hash, limit).unwrap();
        let last = raw.len() - 1;
        raw[last] = 0x40;
        fs::write(&path, raw).unwrap();
        assert_eq!(
            fixture.tensor("tensor", "BF16", &[1, 1]).unwrap(),
            [0x80, 0x3f]
        );
        assert!(Fixture::open_snapshot(&path, &hash, limit).is_err());
        assert!(Fixture::open_snapshot(&path, &hash, limit - 1).is_err());
    }

    #[test]
    fn pinned_snapshot_refuses_payload_shared_between_two_tensors() {
        let (file, hash) = LocalFile::safetensors(
            br#"{"after":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"before":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
        );
        let err = Fixture::open_snapshot(&file.path(), &hash, 1024)
            .err()
            .unwrap();
        assert!(err.contains("payload without overlaps or gaps"));
    }

    #[test]
    fn pinned_snapshot_refuses_duplicate_tensor_declaration_hidden_by_a_valid_one() {
        let (file, hash) = LocalFile::safetensors(
            br#"{"after":{"dtype":"BF16","shape":[1],"data_offsets":[1,3]},"after":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
        );
        let err = Fixture::open_snapshot(&file.path(), &hash, 1024)
            .err()
            .unwrap();
        assert!(err.contains("invalid safetensors header"));

        let (file, hash) = LocalFile::safetensors(
            br#"{"after":{"dtype":"BF16","shape":[1],"data_offsets":[1,3],"data_offsets":[0,2]}}"#,
        );
        let err = Fixture::open_snapshot(&file.path(), &hash, 1024)
            .err()
            .unwrap();
        assert!(err.contains("invalid safetensors header"));
    }

    #[test]
    fn incomplete_snapshot_header_diagnostic_does_not_expose_metadata() {
        let (file, hash) = LocalFile::safetensors(br#"{"__metadata__":"synthetic-private-text"}"#);
        let err = Fixture::open_snapshot(&file.path(), &hash, 1024)
            .err()
            .unwrap();
        assert!(err.starts_with("invalid safetensors header at line "));
        assert!(!err.contains("synthetic-private-text"));
    }

    #[test]
    fn sampler_snapshot_alone_admits_headers_up_to_16_kib() {
        for size in [8192, 8193, 16_384, 16_385] {
            let mut header =
                br#"{"tensor":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#.to_vec();
            header.resize(size, b' ');
            let (file, hash) = LocalFile::safetensors(&header);
            let path = file.path();
            let bytes = (size + 8 + 2) as u64;
            let block = Fixture::open(&path, &hash, "H3 input fixture");
            let strict = Fixture::open_snapshot(&path, &hash, bytes);
            if size <= 8192 {
                let mut block = block.unwrap();
                assert_eq!(block.read("tensor", "BF16", &[1]).unwrap(), [0x80, 0x3f]);
                assert_eq!(
                    strict.unwrap().tensor("tensor", "BF16", &[1]).unwrap(),
                    [0x80, 0x3f]
                );
            } else {
                assert_eq!(
                    block.err().unwrap(),
                    "H3 input fixture: invalid safetensors header length"
                );
                assert_eq!(strict.err().unwrap(), "invalid safetensors header length");
            }
            let sampler = Fixture::open_sampler_snapshot(&path, &hash, bytes);
            if size <= 16_384 {
                assert_eq!(
                    sampler.unwrap().tensor("tensor", "BF16", &[1]).unwrap(),
                    [0x80, 0x3f]
                );
            } else {
                assert_eq!(sampler.err().unwrap(), "invalid safetensors header length");
            }
        }
    }

    #[test]
    fn row_tags_cover_each_input_row_once() {
        assert_eq!(route_rows("2:1,1:3,2:0", 5).unwrap(), [1, 1, 3, 0, 0]);
        for (spec, rows) in [("2:1", 3), ("3:6", 3), ("5:3", 4), ("0:0,1:1", 1)] {
            assert!(route_rows(spec, rows).is_err(), "{spec}, {rows}");
        }
    }

    #[test]
    fn row_limit_accepts_full_length_and_refuses_one_over() {
        let tags = route_rows("55729:0,1:5", 55_730).unwrap();
        assert!(tags
            .into_iter()
            .eq(std::iter::repeat_n(0, 55_729).chain(std::iter::once(5))));
        assert_eq!(
            route_rows("55731:0", 55_731).unwrap_err(),
            "unsupported H3 row count"
        );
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
