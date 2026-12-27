use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::fs::{self, File, Metadata};
use std::io::{self, Read};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::{ffi::OsStrExt, fs::MetadataExt};
use std::path::Path;

const MANIFEST: &str = "bundle.json";
const MAX_MANIFEST_BYTES: u64 = 8 * 1024 * 1024;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Identity {
    pub recipe: String,
    pub variant: String,
    pub upstream_repository: String,
    pub upstream_revision: String,
    pub license: License,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct License {
    pub name: String,
    pub file: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    identity: Identity,
    files: Vec<Component>,
    tensors: Vec<IndexedTensor>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Component {
    path: String,
    size: u64,
    sha256: String,
    #[serde(default)]
    config: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IndexedTensor {
    file: String,
    tensor: Tensor,
}

/// The byte offset is absolute within the component file, including any file header.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tensor {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub offset: u64,
    pub size: usize,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
pub enum Dtype {
    U8,
    I8,
    F16,
    BF16,
    U16,
    I16,
    F32,
    U32,
    I32,
    F64,
    U64,
    I64,
    #[serde(rename = "F8_E4M3")]
    F8E4M3,
    #[serde(rename = "F8_E5M2")]
    F8E5M2,
}

impl Dtype {
    fn size(self) -> u64 {
        match self {
            Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E5M2 => 1,
            Self::F16 | Self::BF16 | Self::U16 | Self::I16 => 2,
            Self::F32 | Self::U32 | Self::I32 => 4,
            Self::F64 | Self::U64 | Self::I64 => 8,
        }
    }
}

pub(crate) struct CheckedFile {
    pub file: File,
    pub size: u64,
    pub sha256: String,
    pub config: bool,
    pub tensors: Vec<Tensor>,
}

/// Structurally checked; no component contents have been returned to the caller.
/// Holds descriptors, so transfer never reopens a component by name.
pub struct PreparedBundle {
    pub(crate) identity: Identity,
    pub(crate) files: BTreeMap<String, CheckedFile>,
    pub(crate) config_bytes: u64,
}

impl PreparedBundle {
    pub fn identity(&self) -> &Identity {
        &self.identity
    }

    /// Metadata only. File contents have not yet been checked against the manifest.
    pub fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.files.values().flat_map(|file| &file.tensors)
    }

    pub fn open(root: &Path, recipe: &str, variant: &str) -> Result<Self, String> {
        Self::open_inner(root, recipe, variant, None)
    }

    /// Check the exact bytes that are parsed against a trusted manifest digest.
    pub fn open_pinned(
        root: &Path,
        recipe: &str,
        variant: &str,
        sha256: &str,
    ) -> Result<Self, String> {
        Self::open_inner(root, recipe, variant, Some(sha256))
    }

    fn open_inner(
        root: &Path,
        recipe: &str,
        variant: &str,
        sha256: Option<&str>,
    ) -> Result<Self, String> {
        use sha2::{Digest, Sha256};
        let root = open_path(libc::AT_FDCWD, root, true, false)
            .map_err(|e| format!("bundle directory {}: {e}", root.display()))?;
        let handle = open_member(&root, MANIFEST, false)?;
        let mut bytes = Vec::new();
        handle
            .take(MAX_MANIFEST_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("{MANIFEST}: {e}"))?;
        if bytes.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(format!("{MANIFEST} exceeds {MAX_MANIFEST_BYTES} bytes"));
        }
        if let Some(expected) = sha256 {
            if crate::digest_hex(Sha256::digest(&bytes).as_ref()) != expected.as_bytes() {
                return Err(format!("{MANIFEST}: SHA-256 mismatch"));
            }
        }
        let Manifest {
            version,
            identity,
            files,
            tensors,
        } = serde_json::from_slice(&bytes).map_err(|e| format!("{MANIFEST}: {e}"))?;
        drop(bytes);
        if version != 1 {
            return Err(format!("unsupported bundle version {version}"));
        }
        if identity.recipe != recipe || identity.variant != variant {
            return Err(format!(
                "expected recipe {recipe:?} variant {variant:?}, found {:?} {:?}",
                identity.recipe, identity.variant
            ));
        }
        if !identifier(&identity.recipe)
            || !identifier(&identity.variant)
            || !identity
                .upstream_repository
                .split_once('/')
                .is_some_and(|(owner, repo)| identifier(owner) && identifier(repo))
            || !matches!(identity.upstream_revision.len(), 40 | 64)
            || !lower_hex(&identity.upstream_revision)
            || identity.license.name.trim().is_empty()
        {
            return Err(
                "invalid recipe, variant, upstream repository/revision or licence notice".into(),
            );
        }
        if tensors.is_empty() {
            return Err("bundle contains no tensors".into());
        }

        let mut inventory = BTreeMap::from([(MANIFEST, false)]);
        let mut config_bytes = 0;
        for entry in &files {
            let path = entry.path.as_str();
            if !local_path(path) || entry.sha256.len() != 64 || !lower_hex(&entry.sha256) {
                return Err(format!("invalid component path or SHA-256: {path:?}"));
            }
            if inventory.insert(path, false).is_some() {
                return Err(format!("duplicate component or path collision: {path:?}"));
            }
            let mut parent = path;
            while let Some((dir, _)) = parent.rsplit_once('/') {
                if inventory.insert(dir, true) == Some(false) {
                    return Err(format!("file used as a directory: {dir:?}"));
                }
                parent = dir;
            }
            if path == identity.license.file && entry.size == 0 {
                return Err(format!("{path:?}: empty licence file"));
            }
            if entry.config {
                if entry.size == 0 {
                    return Err(format!("{path:?}: empty configuration file"));
                }
                config_bytes = checked_config_bytes(config_bytes, entry.size)?;
            }
        }
        if config_bytes == 0 {
            return Err("bundle requires at least one configuration file".into());
        }
        if inventory.get(identity.license.file.as_str()) != Some(&false)
            || identity.license.file == MANIFEST
        {
            return Err("licence must name a declared component file".into());
        }
        check_inventory(&root, &inventory)?;
        let mut files = files
            .into_iter()
            .map(|component| {
                let Component {
                    path,
                    size,
                    sha256,
                    config,
                } = component;
                let file = open_member(&root, &path, false)?;
                let actual = file.metadata().map_err(|e| format!("{path:?}: {e}"))?.len();
                if actual != size {
                    return Err(format!("{path:?}: expected {size} bytes, found {actual}"));
                }
                Ok((
                    path,
                    CheckedFile {
                        file,
                        size,
                        sha256,
                        config,
                        tensors: Vec::new(),
                    },
                ))
            })
            .collect::<Result<BTreeMap<_, _>, String>>()?;

        for IndexedTensor { file, tensor } in tensors {
            let f = files
                .get_mut(&file)
                .ok_or_else(|| format!("tensor {:?}: undeclared file {file:?}", tensor.name))?;
            let bytes = tensor
                .shape
                .iter()
                .try_fold(tensor.dtype.size(), |n, &d| n.checked_mul(d));
            if tensor.name.is_empty()
                || f.config
                || tensor.size == 0
                || bytes != Some(tensor.size as u64)
                || tensor
                    .offset
                    .checked_add(tensor.size as u64)
                    .is_none_or(|end| end > f.size)
            {
                return Err(format!(
                    "tensor {:?} in {file:?}: invalid name, shape, dtype size or byte range",
                    tensor.name
                ));
            }
            f.tensors.push(tensor);
        }
        let mut names = BTreeSet::new();
        for (path, f) in &mut files {
            f.tensors.sort_unstable_by_key(|t| t.offset);
            let mut end = 0;
            for t in &f.tensors {
                if t.offset < end {
                    return Err(format!(
                        "tensor {:?} in {path:?}: overlapping byte ranges",
                        t.name
                    ));
                }
                if !names.insert(&t.name) {
                    return Err(format!("duplicate tensor {:?}", t.name));
                }
                end = t.offset + t.size as u64;
            }
        }
        Ok(Self {
            identity,
            files,
            config_bytes,
        })
    }
}

fn checked_config_bytes(total: u64, size: u64) -> Result<u64, String> {
    total
        .checked_add(size)
        .filter(|&n| n <= crate::STAGING_BYTES as u64)
        .ok_or_else(|| {
            format!(
                "configuration files exceed {} bytes total",
                crate::STAGING_BYTES
            )
        })
}

fn lower_hex(s: &str) -> bool {
    s.bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn identifier(part: &str) -> bool {
    !matches!(part, "" | "." | "..")
        && part
            .bytes()
            .all(|ch| ch.is_ascii_alphanumeric() || b"._-".contains(&ch))
}

fn local_path(path: &str) -> bool {
    path.split('/').all(identifier)
}

fn check_inventory(root: &File, expected: &BTreeMap<&str, bool>) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    for dir in std::iter::once("").chain(expected.iter().filter_map(|(&p, &d)| d.then_some(p))) {
        let opened;
        let handle = if dir.is_empty() {
            root
        } else {
            opened = open_member(root, dir, true)?;
            &opened
        };
        // Enumerate the opened directory, not the original path, so a rename cannot redirect it.
        for entry in fs::read_dir(format!("/proc/self/fd/{}", handle.as_raw_fd()))
            .map_err(|e| format!("bundle directory {dir:?}: {e}"))?
        {
            let entry = entry.map_err(|e| format!("bundle directory {dir:?}: {e}"))?;
            let name = entry.file_name();
            let name = name
                .to_str()
                .ok_or_else(|| format!("unexpected non-UTF-8 bundle entry in {dir:?}"))?;
            let path = if dir.is_empty() {
                name.to_owned()
            } else {
                format!("{dir}/{name}")
            };
            let Some((&key, &is_dir)) = expected.get_key_value(path.as_str()) else {
                return Err(format!("unexpected bundle entry {path:?}"));
            };
            let ty = entry.file_type().map_err(|e| format!("{path:?}: {e}"))?;
            if !(if is_dir { ty.is_dir() } else { ty.is_file() }) {
                return Err(format!(
                    "{path:?}: expected a regular bundle entry, not a link or special file"
                ));
            }
            seen.insert(key);
        }
    }
    if let Some(path) = expected.keys().find(|p| !seen.contains(*p)) {
        return Err(format!("missing bundle entry {path:?}"));
    }
    Ok(())
}

fn open_member(root: &File, path: &str, dir: bool) -> Result<File, String> {
    let f = open_path(root.as_raw_fd(), Path::new(path), dir, true)
        .map_err(|e| format!("bundle entry {path:?}: {e}"))?;
    if !dir {
        let meta = f.metadata().map_err(|e| format!("{path:?}: {e}"))?;
        if !regular_unlinked(&meta) {
            return Err(format!("{path:?}: expected a regular file without links"));
        }
    }
    Ok(f)
}

pub(crate) fn regular_unlinked(meta: &Metadata) -> bool {
    meta.is_file() && meta.nlink() == 1
}

fn open_path(fd: i32, path: &Path, dir: bool, beneath: bool) -> io::Result<File> {
    let path = CString::new(path.as_os_str().as_bytes())?;
    // open_how consists of integer flags, mode, and resolution fields; zero is valid.
    let mut how: libc::open_how = unsafe { std::mem::zeroed() };
    how.flags = (libc::O_RDONLY
        | libc::O_CLOEXEC
        | libc::O_NONBLOCK
        | if dir { libc::O_DIRECTORY } else { 0 }) as u64;
    how.resolve = libc::RESOLVE_NO_SYMLINKS;
    if beneath {
        how.resolve |= libc::RESOLVE_BENEATH | libc::RESOLVE_NO_XDEV;
    }
    // The path is NUL-terminated and the kernel receives the initialized open_how size.
    let result = unsafe {
        libc::syscall(
            libc::SYS_openat2,
            fd,
            path.as_ptr(),
            &how,
            size_of::<libc::open_how>(),
        )
    };
    if result < 0 {
        return Err(io::Error::last_os_error());
    }
    // openat2 returned a new descriptor owned by this call.
    Ok(unsafe { File::from_raw_fd(result as i32) })
}
