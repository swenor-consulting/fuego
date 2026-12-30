//! CPU-side reader and comparison for pinned MAGI-2 block captures.

use std::{
    collections::BTreeMap,
    fmt,
    fs::{self, File},
    io::{Read, Seek, Write},
    os::unix::fs::FileExt,
    path::{Component, Path, PathBuf},
};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use sha2::{Digest, Sha256};

use crate::{
    bf16_to_f32,
    config::{
        HEAD_DIM, HIDDEN_SIZE, MOE_EXPERTS_PER_HEAD, MOE_NUM_HEADS, MOE_SPLIT_DIM, MOE_TOP_K,
        NUM_MODALITY, NUM_STREAMS, Q_SIZE, WIDE_HIDDEN, validate_row_count,
    },
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Tap {
    MhcAttnPost,
    MhcAttnRes,
    MhcAttnX,
    SdpaOut,
    AttnOut,
    AfterAttn,
    MhcMlpPost,
    MhcMlpRes,
    MhcMlpX,
    MlpSplit,
    RouterScores,
    RouterIds,
    RouterWeights,
    RoutedOut,
    MergedOut,
    SharedOut,
    ModalityOut,
    MlpOut,
    OutputHidden,
}

const TAP_COUNT: usize = Tap::OutputHidden as usize + 1;

impl Tap {
    const ORDER: [Self; TAP_COUNT] = [
        Self::MhcAttnPost,
        Self::MhcAttnRes,
        Self::MhcAttnX,
        Self::SdpaOut,
        Self::AttnOut,
        Self::AfterAttn,
        Self::MhcMlpPost,
        Self::MhcMlpRes,
        Self::MhcMlpX,
        Self::MlpSplit,
        Self::RouterScores,
        Self::RouterIds,
        Self::RouterWeights,
        Self::RoutedOut,
        Self::MergedOut,
        Self::SharedOut,
        Self::ModalityOut,
        Self::MlpOut,
        Self::OutputHidden,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::MhcAttnPost => "tap.mhc_attn.post",
            Self::MhcAttnRes => "tap.mhc_attn.res",
            Self::MhcAttnX => "tap.mhc_attn.x",
            Self::SdpaOut => "tap.attn.sdpa_out",
            Self::AttnOut => "tap.attn.out",
            Self::AfterAttn => "tap.after_attn",
            Self::MhcMlpPost => "tap.mhc_mlp.post",
            Self::MhcMlpRes => "tap.mhc_mlp.res",
            Self::MhcMlpX => "tap.mhc_mlp.x",
            Self::MlpSplit => "tap.mlp.split",
            Self::RouterScores => "tap.moe.router_scores",
            Self::RouterIds => "tap.moe.router_ids",
            Self::RouterWeights => "tap.moe.router_wts",
            Self::RoutedOut => "tap.moe.routed_out",
            Self::MergedOut => "tap.moe.merged_out",
            Self::SharedOut => "tap.mlp.shared_out",
            Self::ModalityOut => "tap.mlp.modality_out",
            Self::MlpOut => "tap.mlp.out",
            Self::OutputHidden => "output.hidden",
        }
    }

    const fn row_shape(self) -> &'static [usize] {
        match self {
            Self::MhcAttnPost | Self::MhcMlpPost => &[NUM_STREAMS],
            Self::MhcAttnRes | Self::MhcMlpRes => &[NUM_STREAMS, NUM_STREAMS],
            Self::MhcAttnX
            | Self::AttnOut
            | Self::MhcMlpX
            | Self::MergedOut
            | Self::SharedOut
            | Self::ModalityOut
            | Self::MlpOut => &[HIDDEN_SIZE],
            Self::SdpaOut => &[Q_SIZE],
            Self::MlpSplit | Self::RoutedOut => &[MOE_SPLIT_DIM],
            Self::AfterAttn | Self::OutputHidden => &[WIDE_HIDDEN],
            Self::RouterScores => &[MOE_NUM_HEADS, MOE_EXPERTS_PER_HEAD],
            Self::RouterIds | Self::RouterWeights => &[MOE_NUM_HEADS, MOE_TOP_K],
        }
    }

    const fn candidate_kind(self) -> Kind {
        match self {
            Self::RouterIds => Kind::I32,
            Self::RouterScores | Self::RouterWeights => Kind::F32,
            _ => Kind::Bf16,
        }
    }

    const fn reference_kind(self, fp32: bool) -> Kind {
        match self.candidate_kind() {
            Kind::I32 => Kind::I64,
            Kind::Bf16 if fp32 => Kind::F32,
            kind => kind,
        }
    }

    pub fn candidate_bytes(self, rows: usize) -> usize {
        rows * self.row_shape().iter().product::<usize>() * self.candidate_kind().bytes()
    }

    const fn applies(self, layer: usize) -> bool {
        layer == 2
            || !matches!(
                self,
                Self::MlpSplit
                    | Self::RouterScores
                    | Self::RouterIds
                    | Self::RouterWeights
                    | Self::RoutedOut
                    | Self::MergedOut
                    | Self::SharedOut
                    | Self::ModalityOut
            )
    }

    const fn fusion(self) -> Option<&'static str> {
        match self {
            Self::RouterScores => {
                Some("fused in magi2_moe_router_top8 (sigmoid and bias feed selection)")
            }
            Self::SharedOut => Some(
                "fused in magi2_w4a16_gemm / magi2_bf16_gemm_nt (shared down projection accumulates into branch output)",
            ),
            Self::ModalityOut => Some(
                "fused in magi2_w4a16_gemm / magi2_bf16_gemm_nt (modality down projection accumulates into branch output)",
            ),
            _ => None,
        }
    }
}

fn check_digest(digest: &str) -> Result<(), String> {
    if digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(())
    } else {
        Err("expected a 64-digit SHA-256 digest".into())
    }
}

/// Hash a regular file before handing the caller the same, rewound handle.
pub fn open_verified(path: &Path, sha256: &str) -> Result<File, String> {
    let error = |e: &dyn fmt::Display| format!("{}: {e}", path.display());
    check_digest(sha256).map_err(|e| error(&e))?;
    if !fs::metadata(path).map_err(|e| error(&e))?.is_file() {
        return Err(error(&"not a regular file"));
    }
    let mut file = File::open(path).map_err(|e| error(&e))?;
    if !file.metadata().map_err(|e| error(&e))?.is_file() {
        return Err(error(&"not a regular file"));
    }
    let mut hasher = Sha256::new();
    let mut buffer = [0; 128 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(|e| error(&e))?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    let actual = fuego_bundle::digest_hex(hasher.finalize().as_ref());
    if !actual.eq_ignore_ascii_case(sha256.as_bytes()) {
        return Err(error(&"SHA-256 mismatch"));
    }
    file.rewind().map_err(|e| error(&e))?;
    Ok(file)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileSpec {
    pub path: PathBuf,
    pub sha256: String,
}

impl FileSpec {
    fn resolve(mut self, directory: &Path) -> Result<Self, String> {
        check_digest(&self.sha256).map_err(|e| format!("{}: {e}", self.path.display()))?;
        if self.path.as_os_str().is_empty()
            || self
                .path
                .components()
                .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
        {
            return Err(format!(
                "expected a relative case path without traversal: {}",
                self.path.display()
            ));
        }
        self.path = directory
            .join(&self.path)
            .canonicalize()
            .map_err(|e| format!("resolve {}: {e}", self.path.display()))?;
        if !self.path.starts_with(directory) {
            return Err(format!(
                "path escapes the case directory: {}",
                self.path.display()
            ));
        }
        Ok(self)
    }
}

// serde's standard map decoder silently replaces duplicates; a pinned manifest or
// tensor index should not admit two interpretations of a key.
struct UniqueMap<T>(BTreeMap<String, T>);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for UniqueMap<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor<T>(std::marker::PhantomData<T>);

        impl<'de, T: Deserialize<'de>> de::Visitor<'de> for Visitor<T> {
            type Value = UniqueMap<T>;

            fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
                out.write_str("an object with unique keys")
            }

            fn visit_map<A: de::MapAccess<'de>>(
                self,
                mut access: A,
            ) -> Result<Self::Value, A::Error> {
                let mut values = BTreeMap::new();
                while let Some((key, value)) = access.next_entry()? {
                    match values.entry(key) {
                        std::collections::btree_map::Entry::Vacant(slot) => {
                            slot.insert(value);
                        }
                        std::collections::btree_map::Entry::Occupied(slot) => {
                            return Err(de::Error::custom(format!(
                                "duplicate key {:?}",
                                slot.key()
                            )));
                        }
                    }
                }
                Ok(UniqueMap(values))
            }
        }

        deserializer.deserialize_map(Visitor(std::marker::PhantomData))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    layer: usize,
    rows: usize,
    bf16_a: FileSpec,
    bf16_b_math: FileSpec,
    fp32: FileSpec,
    pack: FileSpec,
    pack_manifest: FileSpec,
    limits: Option<UniqueMap<Metrics>>,
    limits_vs_fp32: Option<UniqueMap<Metrics>>,
}

#[derive(Deserialize, Serialize)]
#[serde(untagged, deny_unknown_fields)]
enum Metrics {
    Float {
        rel_l2: f64,
        max_abs: f64,
    },
    Ids {
        set_mismatch: f64,
        max_set_mismatch: f64,
    },
}

fn case_limits(
    layer: usize,
    limits: Option<UniqueMap<Metrics>>,
) -> Result<Option<[Distance; TAP_COUNT]>, String> {
    let Some(UniqueMap(mut limits)) = limits else {
        return Ok(None);
    };
    let mut distances = [Distance::default(); TAP_COUNT];
    for tap in Tap::ORDER
        .into_iter()
        .filter(|tap| tap.applies(layer) && tap.fusion().is_none())
    {
        let name = tap.name();
        let limit = limits
            .remove(name)
            .ok_or_else(|| format!("missing limit for {name}"))?;
        let (relative, maximum) = match (tap, limit) {
            (
                Tap::RouterIds,
                Metrics::Ids {
                    set_mismatch,
                    max_set_mismatch,
                },
            ) => (set_mismatch, max_set_mismatch),
            (tap, Metrics::Float { rel_l2, max_abs }) if tap != Tap::RouterIds => (rel_l2, max_abs),
            _ => return Err(format!("wrong limit metrics for {name}")),
        };
        if ![relative, maximum]
            .into_iter()
            .all(|v| v.is_finite() && v >= 0.0)
        {
            return Err(format!("limits for {name} must be finite and nonnegative"));
        }
        distances[tap as usize] = Distance { relative, maximum };
    }
    if let Some((name, _)) = limits.first_key_value() {
        return Err(format!("unexpected limit for {name}"));
    }
    Ok(Some(distances))
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "UPPERCASE")]
enum Kind {
    Bf16,
    F32,
    I32,
    I64,
}

impl Kind {
    const fn bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::I64 => 8,
        }
    }

    fn float(self, bytes: &[u8]) -> f64 {
        let value = match self {
            Self::Bf16 => bf16_to_f32(u16::from_le_bytes(bytes.try_into().unwrap())),
            Self::F32 => f32::from_le_bytes(bytes.try_into().unwrap()),
            _ => unreachable!("float tensor kind checked before comparison"),
        };
        f64::from(value)
    }

    fn integer(self, bytes: &[u8]) -> i64 {
        match self {
            Self::I32 => i64::from(i32::from_le_bytes(bytes.try_into().unwrap())),
            Self::I64 => i64::from_le_bytes(bytes.try_into().unwrap()),
            _ => unreachable!("integer tensor kind checked before decoding"),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tensor {
    dtype: Kind,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
#[serde(untagged)]
enum HeaderEntry {
    Tensor(Tensor),
    Metadata(UniqueMap<String>),
}

impl Tensor {
    fn bytes(&self) -> u64 {
        self.data_offsets[1] - self.data_offsets[0]
    }
}

struct Capture {
    file: File,
    path: PathBuf,
    sha256: String,
    data_base: u64,
    tensors: BTreeMap<String, Tensor>,
}

const MAX_HEADER: u64 = 1024 * 1024;
const MAX_CASE: u64 = 64 * 1024;
const ROPE: &str = "input.rope";
const HIDDEN: &str = "input.hidden";
const MODALITY: &str = "input.modality";

impl Capture {
    fn open(spec: FileSpec, rows: usize, layer: usize, fp32: bool) -> Result<Self, String> {
        let FileSpec { path, sha256 } = spec;
        let mut file = open_verified(&path, &sha256)?;
        let error = |e: &dyn fmt::Display| format!("{}: {e}", path.display());
        let len = file.metadata().map_err(|e| error(&e))?.len();
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix).map_err(|e| error(&e))?;
        let header_len = u64::from_le_bytes(prefix);
        if header_len == 0 || header_len > MAX_HEADER || header_len > len.saturating_sub(8) {
            return Err(error(&"invalid safetensors header length"));
        }
        let data_base = 8 + header_len;
        let mut bytes = vec![0; header_len as usize];
        file.read_exact(&mut bytes).map_err(|e| error(&e))?;
        if bytes[0] != b'{' {
            return Err(error(&"safetensors header must start with an object"));
        }
        let UniqueMap(entries) =
            serde_json::from_slice::<UniqueMap<HeaderEntry>>(&bytes).map_err(|e| error(&e))?;
        let mut tensors = BTreeMap::new();
        for (name, entry) in entries {
            let tensor = match (name.as_str(), entry) {
                ("__metadata__", HeaderEntry::Metadata(UniqueMap(_))) => continue,
                ("__metadata__", _) => return Err(error(&"invalid safetensors metadata")),
                (_, HeaderEntry::Tensor(tensor)) => tensor,
                (_, _) => return Err(error(&format!("{name}: invalid tensor entry"))),
            };
            let [start, end] = tensor.data_offsets;
            let bytes = tensor
                .shape
                .iter()
                .try_fold(tensor.dtype.bytes() as u64, |n, &axis| {
                    n.checked_mul(axis as u64)
                });
            if end > len - data_base
                || end
                    .checked_sub(start)
                    .filter(|n| Some(*n) == bytes)
                    .is_none()
            {
                return Err(error(&format!("{name}: invalid tensor byte range")));
            }
            tensors.insert(name, tensor);
        }
        let mut ranges: Vec<_> = tensors.values().map(|tensor| tensor.data_offsets).collect();
        ranges.sort_unstable();
        let mut cursor = 0;
        for [start, end] in ranges {
            if start != cursor {
                return Err(error(&"safetensors data ranges overlap or leave a hole"));
            }
            cursor = end;
        }
        if cursor != len - data_base {
            return Err(error(&"safetensors data ranges do not cover the file"));
        }
        let capture = Self {
            file,
            path,
            sha256,
            data_base,
            tensors,
        };
        capture.expect(HIDDEN, Kind::Bf16, rows, &[WIDE_HIDDEN])?;
        capture.expect(MODALITY, Kind::I64, rows, &[])?;
        capture.expect("input.coords", Kind::F32, rows, &[10])?;
        let rope = capture.tensor(ROPE)?;
        // Both the unpadded Fourier layout and the full attention head layout are valid.
        if rope.dtype != Kind::F32
            || !matches!(rope.shape.as_slice(), [n, 96 | HEAD_DIM] if *n == rows)
        {
            return Err(capture.error(ROPE, "expected F32 [rows, 96 or 128]"));
        }
        for tap in Tap::ORDER.into_iter().filter(|tap| tap.applies(layer)) {
            capture.expect(tap.name(), tap.reference_kind(fp32), rows, tap.row_shape())?;
        }
        Ok(capture)
    }

    fn error(&self, name: &str, error: impl fmt::Display) -> String {
        format!("{}: {name}: {error}", self.path.display())
    }

    fn tensor(&self, name: &str) -> Result<&Tensor, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| self.error(name, "missing tensor"))
    }

    fn expect(&self, name: &str, dtype: Kind, rows: usize, tail: &[usize]) -> Result<(), String> {
        let tensor = self.tensor(name)?;
        if tensor.dtype != dtype || tensor.shape.split_first() != Some((&rows, tail)) {
            return Err(self.error(name, format_args!(
                "expected {dtype:?} with {rows} rows and trailing shape {tail:?}; got {:?} {:?}",
                tensor.dtype, tensor.shape,
            )));
        }
        Ok(())
    }

    fn read(
        &self,
        name: &str,
        tensor: &Tensor,
        offset: usize,
        bytes: &mut [u8],
    ) -> Result<(), String> {
        self.file
            .read_exact_at(
                bytes,
                self.data_base + tensor.data_offsets[0] + offset as u64,
            )
            .map_err(|e| self.error(name, e))
    }
}

/// Pinned block case metadata. Opening it does not touch the capture files.
pub struct BlockCaseMetadata {
    pub rows: usize,
    pub layer: usize,
    pub pack: FileSpec,
    pub pack_manifest: FileSpec,
    directory: PathBuf,
    references: [FileSpec; 3],
    limits: Option<[Distance; TAP_COUNT]>,
    limits_vs_fp32: Option<[Distance; TAP_COUNT]>,
}

/// Verified reference files for one dense or expert block, plus comparisons of observed taps.
pub struct BlockCase {
    pub rows: usize,
    pub layer: usize,
    pub pack: FileSpec,
    pub pack_manifest: FileSpec,
    references: [Capture; 3], // BF16 A, BF16 math control, FP32
    limits: Option<[Distance; TAP_COUNT]>,
    limits_vs_fp32: Option<[Distance; TAP_COUNT]>,
    observations: [Option<Comparison>; TAP_COUNT],
}

impl Case {
    fn open(path: &Path, sha256: &str) -> Result<(Self, PathBuf), String> {
        let mut file = open_verified(path, sha256)?;
        let mut bytes = Vec::new();
        Read::by_ref(&mut file)
            .take(MAX_CASE + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if bytes.len() as u64 > MAX_CASE {
            return Err(format!("{}: block case is too large", path.display()));
        }
        let case: Case =
            serde_json::from_slice(&bytes).map_err(|e| format!("parse {}: {e}", path.display()))?;
        let Case { layer, rows, .. } = case;
        if !matches!(layer, 0 | 2) {
            return Err(format!(
                "unsupported capture layer {layer}; expected 0 or 2"
            ));
        }
        validate_row_count(rows, 1, "capture rows")?;
        // The largest tensor is the wide FP32 hidden state. Bound every byte count on this host.
        if rows.checked_mul(WIDE_HIDDEN * Kind::F32.bytes()).is_none() {
            return Err(format!("invalid capture row count {rows}"));
        }
        let directory = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .canonicalize()
            .map_err(|e| format!("resolve case directory: {e}"))?;
        Ok((case, directory))
    }
}

fn open_references(
    files: [FileSpec; 3],
    directory: &Path,
    rows: usize,
    layer: usize,
) -> Result<[Capture; 3], String> {
    let [a, math, fp32] = files;
    Ok([
        Capture::open(a.resolve(directory)?, rows, layer, false)?,
        Capture::open(math.resolve(directory)?, rows, layer, false)?,
        Capture::open(fp32.resolve(directory)?, rows, layer, true)?,
    ])
}

impl BlockCaseMetadata {
    pub fn open(path: &Path, sha256: &str) -> Result<Self, String> {
        let (case, directory) = Case::open(path, sha256)?;
        let Case {
            layer, rows, bf16_a, bf16_b_math, fp32, pack, pack_manifest, limits, limits_vs_fp32,
        } = case;
        let limits = case_limits(layer, limits)?;
        let limits_vs_fp32 = case_limits(layer, limits_vs_fp32)
            .map_err(|error| format!("FP32 limits: {error}"))?;
        let pack = pack.resolve(&directory)?;
        let pack_manifest = pack_manifest.resolve(&directory)?;
        Ok(Self {
            rows,
            layer,
            pack,
            pack_manifest,
            directory,
            references: [bf16_a, bf16_b_math, fp32],
            limits,
            limits_vs_fp32,
        })
    }

    pub fn open_captures(self) -> Result<BlockCase, String> {
        let Self {
            rows, layer, pack, pack_manifest, directory, references, limits, limits_vs_fp32,
        } = self;
        let references = open_references(references, &directory, rows, layer)?;
        Ok(BlockCase {
            rows,
            layer,
            pack,
            pack_manifest,
            references,
            limits,
            limits_vs_fp32,
            observations: [None; TAP_COUNT],
        })
    }
}

impl BlockCase {
    pub fn open(path: &Path, sha256: &str) -> Result<Self, String> {
        BlockCaseMetadata::open(path, sha256)?.open_captures()
    }

    fn read_input(&self, name: &str) -> Result<Vec<u8>, String> {
        let [a, b, fp32] = &self.references;
        let tensor = a.tensor(name)?;
        let mut input = vec![0; tensor.bytes() as usize];
        a.read(name, tensor, 0, &mut input)?;
        let mut buffer = [0; 64 * 1024];
        for capture in [b, fp32] {
            let other = capture.tensor(name)?;
            if tensor.shape != other.shape {
                return Err(capture.error(name, "input shape differs from BF16 A"));
            }
            for (index, expected) in input.chunks(buffer.len()).enumerate() {
                let offset = index * buffer.len();
                let chunk = &mut buffer[..expected.len()];
                capture.read(name, other, offset, chunk)?;
                if chunk != expected {
                    return Err(capture.error(name, "input differs from BF16 A"));
                }
            }
        }
        Ok(input)
    }

    fn read_float_input(&self, name: &str, kind: Kind) -> Result<Vec<u8>, String> {
        let bytes = self.read_input(name)?;
        if let Some(index) = bytes
            .chunks_exact(kind.bytes())
            .position(|v| !kind.float(v).is_finite())
        {
            return Err(format!("{name}: nonfinite value at element {index}"));
        }
        Ok(bytes)
    }

    pub fn read_hidden(&self) -> Result<Vec<u8>, String> {
        self.read_float_input(HIDDEN, Kind::Bf16)
    }

    pub fn read_rope(&self) -> Result<Vec<u8>, String> {
        self.read_float_input(ROPE, Kind::F32)
    }

    pub fn read_modality(&self) -> Result<Vec<u8>, String> {
        self.read_input(MODALITY)?
            .chunks_exact(Kind::I64.bytes())
            .enumerate()
            .map(|(row, value)| {
                let value = Kind::I64.integer(value);
                if (0..NUM_MODALITY as i64).contains(&value) {
                    Ok(value as u8)
                } else {
                    Err(format!("{MODALITY}: invalid modality {value} at row {row}"))
                }
            })
            .collect()
    }

    pub fn observe(&mut self, tap: Tap, candidate: &[u8]) -> Result<(), String> {
        let name = tap.name();
        if !tap.applies(self.layer) || tap.fusion().is_some() {
            return Err(format!(
                "{name}: not an observable tap for layer {}",
                self.layer
            ));
        }
        if self.observations[tap as usize].is_some() {
            return Err(format!("{name}: duplicate observation"));
        }
        let expected = tap.candidate_bytes(self.rows);
        if candidate.len() != expected {
            return Err(format!(
                "{name}: expected {expected} candidate bytes, got {}",
                candidate.len()
            ));
        }
        self.observations[tap as usize] =
            Some(Capture::compare(&self.references, self.rows, tap, Some(candidate), false)?);
        Ok(())
    }

    fn comparison_results(&self) -> Result<([Option<TapResult>; TAP_COUNT], Verdicts), String> {
        let mut results = [None; TAP_COUNT];
        let mut verdicts = Verdicts {
            both_limits_configured: self.limits.is_some() && self.limits_vs_fp32.is_some(),
            first_over_limit: None,
            first_over_limit_vs_fp32: None,
        };
        for tap in Tap::ORDER.into_iter().filter(|tap| tap.applies(self.layer)) {
            let not_visible = tap.fusion();
            let index = tap as usize;
            let comparison = if not_visible.is_some() {
                Capture::compare(&self.references, self.rows, tap, None, false)?
            } else {
                self.observations[index]
                    .ok_or_else(|| format!("{}: missing observation", tap.name()))?
            };
            let check_limit = |limits: &Option<[Distance; TAP_COUNT]>, actual: Distance, first: &mut Option<Tap>| {
                let bound = limits.as_ref()?[index];
                let over = actual.exceeds(bound);
                if over && first.is_none() {
                    *first = Some(tap);
                }
                Some(LimitResult { distance: bound, over })
            };
            let (limit, limit_vs_fp32) = if let Some(candidate) = comparison.candidate {
                (
                    check_limit(&self.limits, candidate.distance, &mut verdicts.first_over_limit),
                    check_limit(&self.limits_vs_fp32, candidate.vs_fp32, &mut verdicts.first_over_limit_vs_fp32),
                )
            } else {
                (None, None)
            };
            results[index] = Some(TapResult {
                tap,
                not_visible,
                comparison,
                limit,
                limit_vs_fp32,
            });
        }
        Ok((results, verdicts))
    }

    fn policy(&self) -> &'static str {
        match (self.limits.is_some(), self.limits_vs_fp32.is_some()) {
            (true, true) => "BF16 A and FP32 limits configured",
            (true, false) => "limits configured",
            (false, true) => "FP32 limits configured",
            (false, false) => "measure-only",
        }
    }

    pub fn report(&self, mut out: impl Write, mode: &str) -> Result<Verdicts, String> {
        let (results, verdicts) = self.comparison_results()?;
        let mut write = || -> std::io::Result<()> {
            write!(
                out,
                "block L{:02} rows={} mode={mode} ({})",
                self.layer,
                self.rows,
                self.policy()
            )?;
            if verdicts.status() == CheckStatus::Measurement {
                write!(out, "; {MEASUREMENT}")?;
            }
            writeln!(out)?;
            for result in results.iter().flatten() {
                let tap = result.tap;
                write!(out, "{}: ", tap.name())?;
                if let Some(reason) = result.not_visible {
                    write!(out, "not visible, {reason}")?;
                }
                if let Some(candidate) = &result.comparison.candidate {
                    write!(out, "candidate_vs_a({})", candidate.distance.metrics(tap))?;
                }
                write!(
                    out,
                    " | b_math_vs_a({}) | a_vs_fp32({})",
                    result.comparison.math.metrics(tap),
                    result.comparison.fp32.metrics(tap),
                )?;
                if let Some(candidate) = &result.comparison.candidate {
                    write!(out, " | candidate_vs_fp32({})", candidate.vs_fp32.metrics(tap))?;
                    if let Some([a, f]) = candidate.worst {
                        write!(out, " | worst_vs_a({a}) | worst_vs_fp32({f})")?;
                    }
                }
                if let Some(limit) = result.limit {
                    write!(
                        out,
                        " | limit({}) {}",
                        limit.distance.metrics(tap),
                        limit.verdict()
                    )?;
                }
                if let Some(limit) = result.limit_vs_fp32 {
                    write!(
                        out,
                        " | limit_vs_fp32({}) {}",
                        limit.distance.metrics(tap),
                        limit.verdict()
                    )?;
                }
                writeln!(out, " | {mode}")?;
            }
            if self.limits.is_some() {
                writeln!(
                    out,
                    "first_over_limit={} | {mode}",
                    verdicts.first_over_limit.map_or("none", Tap::name)
                )?;
            }
            if self.limits_vs_fp32.is_some() {
                writeln!(
                    out,
                    "first_over_limit_vs_fp32={} | {mode}",
                    verdicts.first_over_limit_vs_fp32.map_or("none", Tap::name)
                )?;
                writeln!(out, "{FP32_LIMIT_POLICY} | {mode}")?;
            }
            Ok(())
        };
        write().map_err(|e| format!("write block comparison: {e}"))?;
        Ok(verdicts)
    }

    /// Write one JSON comparison receipt, including private per-tap deviation samples.
    pub fn report_json(
        &self,
        mut out: impl Write,
        mode: &str,
        case_sha256: &str,
    ) -> Result<Verdicts, String> {
        check_digest(case_sha256)?;
        let (results, verdicts) = self.comparison_results()?;
        let [a, math, fp32] = &self.references;
        let receipt = JsonReport {
            layer: self.layer,
            rows: self.rows,
            mode,
            policy: self.policy(),
            status: (verdicts.status() == CheckStatus::Measurement).then_some(MEASUREMENT),
            case_sha256,
            bf16_a_sha256: &a.sha256,
            bf16_b_math_sha256: &math.sha256,
            fp32_sha256: &fp32.sha256,
            pack_sha256: &self.pack.sha256,
            pack_manifest_sha256: &self.pack_manifest.sha256,
            first_over_limit: verdicts.first_over_limit.map(Tap::name),
            first_over_limit_vs_fp32: verdicts.first_over_limit_vs_fp32.map(Tap::name),
            fp32_limit_policy: self.limits_vs_fp32.as_ref().map(|_| FP32_LIMIT_POLICY),
            taps: JsonTaps(&results),
        };
        serde_json::to_writer(&mut out, &receipt)
            .map_err(|e| format!("write block comparison: {e}"))?;
        writeln!(out).map_err(|e| format!("write block comparison: {e}"))?;
        Ok(verdicts)
    }
}

const FP32_LIMIT_POLICY: &str =
    "Rule 2 was fixed after seeing the development values, before input 3 was available.";

/// Completed comparisons, with their `check-block` exit codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum CheckStatus {
    Pass = 0,
    Over = 1,
    Measurement = 3,
}

const MEASUREMENT: &str = "measured, not a proof";

/// The first tap that exceeded each independent limit set, in pipeline order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Verdicts {
    both_limits_configured: bool,
    pub first_over_limit: Option<Tap>,
    pub first_over_limit_vs_fp32: Option<Tap>,
}

impl Verdicts {
    pub fn status(self) -> CheckStatus {
        if self.first_over_limit.is_some() || self.first_over_limit_vs_fp32.is_some() {
            CheckStatus::Over
        } else if self.both_limits_configured {
            CheckStatus::Pass
        } else {
            CheckStatus::Measurement
        }
    }

    pub fn over_limit_message(self, mode: &str) -> Option<String> {
        let a = self.first_over_limit.map(Tap::name);
        let fp32 = self.first_over_limit_vs_fp32.map(Tap::name);
        match (a, fp32) {
            (None, None) => None,
            (Some(a), None) => Some(format!("{mode}: rule 1 (BF16 A) first tap over limit: {a}")),
            (None, Some(fp32)) => Some(format!("{mode}: rule 2 (FP32) first tap over limit: {fp32}")),
            (Some(a), Some(fp32)) => Some(format!(
                "{mode}: rule 1 (BF16 A) first tap over limit: {a}; rule 2 (FP32) first tap over limit: {fp32}"
            )),
        }
    }
}

/// Compute limits from a digest pinned independently for the original-only case.
/// Pack paths are not resolved and there is no candidate input.
pub fn write_original_limits(
    path: &Path,
    sha256: &str,
    mut out: impl Write,
) -> Result<(), String> {
    let (case, directory) = Case::open(path, sha256)?;
    let Case { layer, rows, bf16_a, bf16_b_math, fp32, limits, limits_vs_fp32, .. } = case;
    if limits.is_some() || limits_vs_fp32.is_some() {
        return Err("limits require the original, uncalibrated case".into());
    }
    let references = open_references([bf16_a, bf16_b_math, fp32], &directory, rows, layer)?;
    Capture::check_shared_inputs(&references)?;
    let [a, math, fp32] = &references;
    let mut scatter = BTreeMap::new();
    let mut limits = BTreeMap::new();
    let mut limits_vs_fp32 = BTreeMap::new();
    for tap in Tap::ORDER.into_iter().filter(|tap| tap.applies(layer)) {
        let c = Capture::compare(&references, rows, tap, None, true)?;
        scatter.insert(
            tap.name(),
            OriginalScatter {
                b_math_vs_a: c.math.metrics(tap),
                a_vs_fp32: c.fp32.metrics(tap),
                bf16_a_max_abs: c.bf16_a_max_abs,
                bf16_max_abs_floor: c.bf16_step,
            },
        );
        if tap.fusion().is_none() {
            let distance = Distance {
                relative: 1.25 * c.math.relative.max(c.fp32.relative),
                maximum: (1.25 * c.math.maximum.max(c.fp32.maximum))
                    .max(c.bf16_step.unwrap_or(0.0)),
            };
            limits.insert(tap.name(), distance.metrics(tap));
            let fp32_limit = Distance {
                relative: 1.25 * c.fp32.relative,
                maximum: (1.25 * c.fp32.maximum).max(c.bf16_step.unwrap_or(0.0)),
            };
            limits_vs_fp32.insert(tap.name(), fp32_limit.metrics(tap));
        }
    }
    let receipt = OriginalLimits {
        layer,
        rows,
        case_sha256: sha256,
        bf16_a_sha256: &a.sha256,
        bf16_b_math_sha256: &math.sha256,
        fp32_sha256: &fp32.sha256,
        scatter,
        limits,
        limits_vs_fp32,
        fp32_limit_policy: FP32_LIMIT_POLICY,
    };
    serde_json::to_writer(&mut out, &receipt).map_err(|e| format!("write original limits: {e}"))?;
    writeln!(out).map_err(|e| format!("write original limits: {e}"))
}

#[derive(Serialize)]
struct OriginalLimits<'a> {
    layer: usize,
    rows: usize,
    case_sha256: &'a str,
    bf16_a_sha256: &'a str,
    bf16_b_math_sha256: &'a str,
    fp32_sha256: &'a str,
    scatter: BTreeMap<&'static str, OriginalScatter>,
    limits: BTreeMap<&'static str, Metrics>,
    limits_vs_fp32: BTreeMap<&'static str, Metrics>,
    fp32_limit_policy: &'static str,
}

#[derive(Serialize)]
struct OriginalScatter {
    b_math_vs_a: Metrics,
    a_vs_fp32: Metrics,
    bf16_a_max_abs: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    bf16_max_abs_floor: Option<f64>,
}

impl Capture {
    fn check_shared_inputs(references: &[Self; 3]) -> Result<(), String> {
        let [a, b, fp32] = references;
        let mut reference = [0; 64 * 1024];
        let mut buffer = [0; 64 * 1024];
        for name in [HIDDEN, MODALITY, "input.coords", ROPE] {
            let ta = a.tensor(name)?;
            let tb = b.tensor(name)?;
            let tf = fp32.tensor(name)?;
            for (file, tensor) in [(b, tb), (fp32, tf)] {
                if ta.shape != tensor.shape {
                    return Err(file.error(name, "input shape differs from BF16 A"));
                }
            }
            let len = ta.bytes() as usize;
            for offset in (0..len).step_by(reference.len()) {
                let n = (len - offset).min(reference.len());
                a.read(name, ta, offset, &mut reference[..n])?;
                for (file, tensor) in [(b, tb), (fp32, tf)] {
                    file.read(name, tensor, offset, &mut buffer[..n])?;
                    if buffer[..n] != reference[..n] {
                        return Err(file.error(name, "input differs from BF16 A"));
                    }
                }
                if matches!(ta.dtype, Kind::Bf16 | Kind::F32)
                    && reference[..n].chunks_exact(ta.dtype.bytes()).any(|x| !ta.dtype.float(x).is_finite())
                {
                    return Err(a.error(name, "nonfinite input"));
                }
            }
        }
        Ok(())
    }

    fn compare(
        references: &[Capture; 3],
        rows: usize,
        tap: Tap,
        candidate: Option<&[u8]>,
        summarize_a: bool,
    ) -> Result<Comparison, String> {
        let name = tap.name();
        let [a, math, fp32] = references;
        let tensors = [a.tensor(name)?, math.tensor(name)?, fp32.tensor(name)?];
        let [ka, kb, kf] = tensors.map(|t| t.dtype);
        let kc = tap.candidate_kind();
        // Chunk by logical elements, keeping top-k groups whole despite different element sizes.
        const BLOCK: usize = 4096;
        let columns = tap.row_shape().iter().product::<usize>();
        let count = rows * columns;
        let mut bf16_a_max_abs = 0.0f64;
        let mut buffers = [[0; BLOCK * 8]; 3];
        let [mut candidate_a, mut candidate_fp32, mut math_a, mut a_fp32] =
            [Accumulator::default(); 4];
        let mut worst_a = None;
        let mut worst_fp32 = None;
        for start in (0..count).step_by(BLOCK) {
            let n = BLOCK.min(count - start);
            let [va, vb, vf] = &mut buffers;
            let (va, vb, vf) = (
                &mut va[..n * ka.bytes()],
                &mut vb[..n * kb.bytes()],
                &mut vf[..n * kf.bytes()],
            );
            let chunks = [&mut *va, &mut *vb, &mut *vf];
            for ((capture, tensor), chunk) in references.iter().zip(tensors).zip(chunks) {
                capture.read(name, tensor, start * tensor.dtype.bytes(), chunk)?;
            }
            let vc = candidate.map(|bytes| &bytes[start * kc.bytes()..(start + n) * kc.bytes()]);
            if tap == Tap::RouterIds {
                let group_bytes = MOE_TOP_K * Kind::I64.bytes();
                let candidate_group_bytes = MOE_TOP_K * Kind::I32.bytes();
                for i in 0..n / MOE_TOP_K {
                    let offset = i * group_bytes;
                    let group = (start / MOE_TOP_K) + i;
                    let a = id_set(&va[offset..offset + group_bytes], ka, "bf16_a", group)?;
                    if summarize_a {
                        // id_set either rejects the group or sets MOE_TOP_K distinct bits.
                        let word = a.iter().rposition(|&bits| bits != 0).unwrap();
                        let largest = word * 64 + (63 - a[word].leading_zeros() as usize);
                        bf16_a_max_abs = bf16_a_max_abs.max(largest as f64);
                    }
                    let b = id_set(&vb[offset..offset + group_bytes], kb, "bf16_b_math", group)?;
                    let f = id_set(&vf[offset..offset + group_bytes], kf, "fp32", group)?;
                    if let Some(vc) = vc {
                        let offset = i * candidate_group_bytes;
                        let c = id_set(
                            &vc[offset..offset + candidate_group_bytes],
                            kc,
                            "candidate",
                            group,
                        )?;
                        candidate_a.add_set(c, a);
                        candidate_fp32.add_set(c, f);
                    }
                    math_a.add_set(b, a);
                    a_fp32.add_set(a, f);
                }
            } else {
                let decode = |bytes: &[u8], kind: Kind, i: usize, source: &str| {
                    let width = kind.bytes();
                    let value = kind.float(&bytes[i * width..(i + 1) * width]);
                    if value.is_finite() {
                        Ok(value)
                    } else {
                        Err(format!(
                            "{name}: nonfinite {source} value at element {}",
                            start + i
                        ))
                    }
                };
                for i in 0..n {
                    let a = decode(va, ka, i, "bf16_a")?;
                    if summarize_a {
                        bf16_a_max_abs = bf16_a_max_abs.max(a.abs());
                    }
                    let b = decode(vb, kb, i, "bf16_b_math")?;
                    let f = decode(vf, kf, i, "fp32")?;
                    if let Some(vc) = vc {
                        let candidate = decode(vc, kc, i, "candidate")?;
                        let previous_a = candidate_a.maximum;
                        let previous_fp32 = candidate_fp32.maximum;
                        candidate_a.add_float(candidate, a);
                        candidate_fp32.add_float(candidate, f);
                        let update_a = worst_a.is_none() || candidate_a.maximum > previous_a;
                        let update_fp32 = worst_fp32.is_none() || candidate_fp32.maximum > previous_fp32;
                        if update_a || update_fp32 {
                            let flat = start + i;
                            let point = Deviation {
                                row: flat / columns,
                                column: flat % columns,
                                bf16_a: a,
                                bf16_b_math: b,
                                fp32: f,
                                candidate,
                            };
                            if update_a {
                                worst_a = Some(point);
                            }
                            if update_fp32 {
                                worst_fp32 = Some(point);
                            }
                        }
                    }
                    math_a.add_float(b, a);
                    a_fp32.add_float(a, f);
                }
            }
        }
        let finish = |acc: Accumulator| {
            if tap == Tap::RouterIds {
                acc.finish_set(count)
            } else {
                acc.finish_float()
            }
        };
        Ok(Comparison {
            candidate: candidate.map(|bytes| Candidate {
                distance: finish(candidate_a),
                vs_fp32: finish(candidate_fp32),
                worst: worst_a.zip(worst_fp32).map(|(a, f)| [a, f]),
                sha256: fuego_bundle::digest_hex(Sha256::digest(bytes).as_ref()),
            }),
            math: finish(math_a),
            fp32: finish(a_fp32),
            bf16_a_max_abs,
            bf16_step: (summarize_a && ka == Kind::Bf16).then(|| {
                // The subnormal and lowest normal binades share the same spacing.
                let exponent = (((bf16_a_max_abs as f32).to_bits() >> 23) as i32).max(1);
                2f64.powi(exponent - 127 - 7)
            }),
        })
    }
}

fn id_set(bytes: &[u8], kind: Kind, source: &str, group: usize) -> Result<[u64; 4], String> {
    let mut set = [0; 4];
    for value in bytes.chunks_exact(kind.bytes()) {
        let id = kind.integer(value);
        if !(0..MOE_EXPERTS_PER_HEAD as i64).contains(&id) {
            return Err(format!(
                "{}: invalid {source} ID {id} in row/head group {group}",
                Tap::RouterIds.name()
            ));
        }
        let word = &mut set[id as usize / 64];
        let bit = 1u64 << (id % 64);
        if *word & bit != 0 {
            return Err(format!(
                "{}: duplicate {source} ID {id} in row/head group {group}",
                Tap::RouterIds.name()
            ));
        }
        *word |= bit;
    }
    Ok(set)
}

#[derive(Clone, Copy, Default)]
struct Accumulator {
    difference: f64,
    reference_sq: f64,
    maximum: f64,
}

impl Accumulator {
    fn add_float(&mut self, actual: f64, reference: f64) {
        let error = (actual - reference).abs();
        self.difference += error * error;
        self.reference_sq += reference * reference;
        self.maximum = self.maximum.max(error);
    }

    fn finish_float(self) -> Distance {
        // At zero reference norm report absolute L2 (unit denominator), not NaN or infinity.
        let denom = if self.reference_sq == 0.0 {
            1.0
        } else {
            self.reference_sq
        };
        Distance {
            relative: (self.difference / denom).sqrt(),
            maximum: self.maximum,
        }
    }

    fn add_set(&mut self, actual: [u64; 4], reference: [u64; 4]) {
        let missing: u32 = actual
            .into_iter()
            .zip(reference)
            .map(|(a, r)| (r & !a).count_ones())
            .sum();
        let missing = f64::from(missing);
        self.difference += missing;
        self.maximum = self.maximum.max(missing);
    }

    fn finish_set(self, count: usize) -> Distance {
        Distance {
            relative: self.difference / count as f64,
            maximum: self.maximum / MOE_TOP_K as f64,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Distance {
    relative: f64,
    maximum: f64,
}

impl Distance {
    fn exceeds(self, limit: Self) -> bool {
        self.relative > limit.relative || self.maximum > limit.maximum
    }

    fn metrics(self, tap: Tap) -> Metrics {
        if tap == Tap::RouterIds {
            Metrics::Ids {
                set_mismatch: self.relative,
                max_set_mismatch: self.maximum,
            }
        } else {
            Metrics::Float {
                rel_l2: self.relative,
                max_abs: self.maximum,
            }
        }
    }
}

impl fmt::Display for Metrics {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Float { rel_l2, max_abs } => {
                write!(out, "rel_l2={rel_l2:.6e}, max_abs={max_abs:.6e}")
            }
            Self::Ids {
                set_mismatch,
                max_set_mismatch,
            } => write!(
                out,
                "set_mismatch={set_mismatch:.6e}, max_set_mismatch={max_set_mismatch:.6e}"
            ),
        }
    }
}

#[derive(Clone, Copy)]
struct Comparison {
    candidate: Option<Candidate>,
    math: Distance,
    fp32: Distance,
    bf16_a_max_abs: f64,
    bf16_step: Option<f64>,
}

#[derive(Clone, Copy)]
struct Candidate {
    distance: Distance,
    vs_fp32: Distance,
    worst: Option<[Deviation; 2]>,
    sha256: [u8; 64],
}

#[derive(Clone, Copy, Serialize)]
struct Deviation {
    row: usize,
    column: usize,
    bf16_a: f64,
    bf16_b_math: f64,
    fp32: f64,
    candidate: f64,
}

impl fmt::Display for Deviation {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            out,
            "row={}, column={}, A={}, MATH={}, FP32={}, candidate={}",
            self.row, self.column, self.bf16_a, self.bf16_b_math, self.fp32, self.candidate
        )
    }
}

#[derive(Clone, Copy)]
struct LimitResult {
    distance: Distance,
    over: bool,
}

impl LimitResult {
    fn verdict(self) -> &'static str {
        if self.over { "OVER" } else { "pass" }
    }
}

#[derive(Clone, Copy)]
struct TapResult {
    tap: Tap,
    not_visible: Option<&'static str>,
    comparison: Comparison,
    limit: Option<LimitResult>,
    limit_vs_fp32: Option<LimitResult>,
}

#[derive(Serialize)]
struct JsonReport<'a> {
    layer: usize,
    rows: usize,
    mode: &'a str,
    policy: &'static str,
    // Preserve the receipt schema consumed by the sealed dual-rule gate.
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<&'static str>,
    case_sha256: &'a str,
    bf16_a_sha256: &'a str,
    bf16_b_math_sha256: &'a str,
    fp32_sha256: &'a str,
    pack_sha256: &'a str,
    pack_manifest_sha256: &'a str,
    first_over_limit: Option<&'static str>,
    first_over_limit_vs_fp32: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fp32_limit_policy: Option<&'static str>,
    taps: JsonTaps<'a>,
}

struct JsonTaps<'a>(&'a [Option<TapResult>; TAP_COUNT]);

impl Serialize for JsonTaps<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().flatten().map(JsonTap::from))
    }
}

#[derive(Serialize)]
struct JsonTap<'a> {
    name: &'static str,
    b_math_vs_a: Metrics,
    a_vs_fp32: Metrics,
    #[serde(skip_serializing_if = "Option::is_none")]
    not_visible: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidate_sha256: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidate_vs_a: Option<Metrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidate_vs_fp32: Option<Metrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    worst_vs_a: Option<&'a Deviation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    worst_vs_fp32: Option<&'a Deviation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    limit: Option<Metrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verdict: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    limit_vs_fp32: Option<Metrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verdict_vs_fp32: Option<&'static str>,
}

impl<'a> From<&'a TapResult> for JsonTap<'a> {
    fn from(result: &'a TapResult) -> Self {
        let tap = result.tap;
        let candidate = result.comparison.candidate.as_ref();
        let worst = candidate.and_then(|candidate| candidate.worst.as_ref());
        Self {
            name: tap.name(),
            b_math_vs_a: result.comparison.math.metrics(tap),
            a_vs_fp32: result.comparison.fp32.metrics(tap),
            not_visible: result.not_visible,
            candidate_sha256: candidate
                .map(|c| std::str::from_utf8(&c.sha256).expect("digest_hex produces ASCII")),
            candidate_vs_a: candidate.map(|c| c.distance.metrics(tap)),
            candidate_vs_fp32: candidate.map(|c| c.vs_fp32.metrics(tap)),
            worst_vs_a: worst.map(|w| &w[0]),
            worst_vs_fp32: worst.map(|w| &w[1]),
            limit: result.limit.map(|limit| limit.distance.metrics(tap)),
            verdict: result.limit.map(LimitResult::verdict),
            limit_vs_fp32: result.limit_vs_fp32.map(|limit| limit.distance.metrics(tap)),
            verdict_vs_fp32: result.limit_vs_fp32.map(LimitResult::verdict),
        }
    }
}
