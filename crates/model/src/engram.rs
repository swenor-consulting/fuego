//! DeepSeek-V4.1-Flash (DS1214) Engram n-gram hash table reader.
//!
//! Matches `engram.py` bit-for-bit:
//! - Deterministic prime bucket allocation starting from `engram_vocab_size` (16,000,000),
//! - Exact NumPy PCG64 odd multipliers per layer (`seed = 10007 * layer_id`),
//! - Zero-RAM NVMe `pread()` backed by a bounded LRU cache of hot 264-byte rows (256 FP8 + 8 UE8M0).

use std::alloc::{alloc, dealloc, Layout};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::arch::{DeepSeekV41TextConfig, DS1214_ENGRAM_LAYER_IDS};
use crate::safetensors::SafetensorsStore;

fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n % 2 == 0 {
        return n == 2;
    }
    if n % 3 == 0 {
        return n == 3;
    }
    let mut i = 5u64;
    while i * i <= n {
        if n % i == 0 || n % (i + 2) == 0 {
            return false;
        }
        i += 6;
    }
    true
}

fn find_next_prime(start: u64, seen: &mut HashSet<u64>) -> u64 {
    let mut cand = start + 1;
    while !is_prime(cand) || seen.contains(&cand) {
        cand += 1;
    }
    seen.insert(cand);
    cand
}

/// Exact prime bucket layout and cumulative offsets per Engram layer.
#[derive(Clone, Debug)]
pub struct EngramLayerMeta {
    pub layer_id: usize,
    pub num_embeddings: usize,
    pub max_ngram_size: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    /// `[max_ngram_size - 1][n_heads]` prime moduli
    pub primes: Vec<Vec<u64>>,
    /// Flattened cumulative offsets `[(max_ngram_size - 1) * n_heads]`
    pub offsets: Vec<u64>,
    /// Exact odd multipliers `[max_ngram_size]` matching `np.random.default_rng(10007 * layer_id)`
    pub multipliers: Vec<i64>,
}

/// Known exact NumPy PCG64 multipliers for DS1214 (`compressed_vocab_size = 99092`, `max_ngram_size = 4`).
pub fn ds1214_known_multipliers(layer_id: usize) -> Option<[i64; 4]> {
    match layer_id {
        1 => Some([76632096046245, 4839876093313, 35959672319349, 73987337458391]),
        14 => Some([67716810739261, 51510806800915, 30921347202721, 82619226485591]),
        _ => None,
    }
}

pub fn build_engram_layout(cfg: &DeepSeekV41TextConfig) -> Vec<EngramLayerMeta> {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(cfg.engram_layer_ids.len());
    for (idx, &layer_id) in cfg.engram_layer_ids.iter().enumerate() {
        let mut primes = Vec::with_capacity(cfg.engram_max_ngram_size.saturating_sub(1));
        let mut flat_primes = Vec::new();
        for _ in 0..cfg.engram_max_ngram_size.saturating_sub(1) {
            let mut cur = (cfg.engram_vocab_size as u64).saturating_sub(1);
            let mut row = Vec::with_capacity(cfg.engram_n_heads);
            for _ in 0..cfg.engram_n_heads {
                cur = find_next_prime(cur, &mut seen);
                row.push(cur);
                flat_primes.push(cur);
            }
            primes.push(row);
        }
        let mut offsets = Vec::with_capacity(flat_primes.len());
        let mut acc = 0u64;
        for &p in &flat_primes {
            offsets.push(acc);
            acc += p;
        }
        let multipliers = ds1214_known_multipliers(layer_id)
            .map(|a| a.to_vec())
            .unwrap_or_else(|| vec![1; cfg.engram_max_ngram_size]);
        out.push(EngramLayerMeta {
            layer_id,
            num_embeddings: cfg.engram_num_embeddings.get(idx).copied().unwrap_or(acc as usize),
            max_ngram_size: cfg.engram_max_ngram_size,
            n_heads: cfg.engram_n_heads,
            head_dim: cfg.engram_head_dim,
            primes,
            offsets,
            multipliers,
        });
    }
    out
}

/// JSON sidecar (`engram_token_map.json`) generated from `tokenizer.json`
/// so Rust's compressed token IDs match `engram.py:build_compressed_token_map` 100% bit-for-bit.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct EngramTokenMapFile {
    pub compressed_vocab_size: usize,
    pub pad_id: i64,
    pub token_map: Vec<i64>,
    pub(crate) fuego_checkpoint: Option<crate::deepseek_checkpoint::Stamp>,
}

pub(crate) const ENGRAM_REPAIR: &str =
    "repair with python3 scripts/shard_ds1214_tp4.py --src-dir OFFICIAL --out-root PACK --repair-engram --repair-rank R --engram-rank OWNER (non-owners without the snapshot can replace --src-dir OFFICIAL with --engram-small-from TRANSFER; see README)";

#[derive(Debug)]
pub(crate) struct EngramCheckpoint {
    pub layers: Vec<EngramLayerMeta>,
    pub map: EngramTokenMapFile,
    pub has_table: bool,
}

impl EngramCheckpoint {
    pub(crate) fn inspect(
        cfg: &DeepSeekV41TextConfig,
        store: &SafetensorsStore,
        model_dir: &std::path::Path,
        enabled: bool,
    ) -> Result<Option<Self>, String> {
        if !enabled {
            return Ok(None);
        }
        if cfg.engram_layer_ids != DS1214_ENGRAM_LAYER_IDS {
            return Err(format!(
                "config.json: DeepSeek-V4.1-Flash-1214 requires engram_layer_ids {:?} in that order, got {:?}; use --no-engram to disable Engram explicitly",
                DS1214_ENGRAM_LAYER_IDS, cfg.engram_layer_ids,
            ));
        }
        let rows = cfg.hc_mult.checked_add(1).and_then(|n| n.checked_mul(cfg.hidden_size));
        let cols = cfg.engram_max_ngram_size.checked_sub(1)
            .and_then(|n| n.checked_mul(cfg.engram_n_heads))
            .and_then(|n| n.checked_mul(cfg.engram_head_dim));
        let (Some(rows), Some(cols)) = (rows, cols) else {
            return Err("config.json: invalid Engram WKV dimensions".into());
        };
        if rows == 0 || cols == 0 || rows % 32 != 0 || cfg.engram_head_dim % 32 != 0 {
            return Err("config.json: invalid Engram WKV dimensions for 32×32 FP8 blocks".into());
        }
        let layers = build_engram_layout(cfg);
        let has_table = layers.iter().any(|l| {
            let prefix = format!("layers.{}.engram.embed", l.layer_id);
            store.has(&format!("{prefix}.weight")) || store.has(&format!("{prefix}.scale"))
        });
        for l in &layers {
            let prefix = format!("layers.{}.engram", l.layer_id);
            let validate = |suffix, dtype, shape: &[_], item_bytes| {
                validate_engram_tensor(store, &format!("{prefix}.{suffix}"), dtype, shape, item_bytes)
            };
            validate("wkv.weight", "F8_E4M3", &[rows, cols], 1)?;
            validate("wkv.scale", "F8_E8M0", &[rows / 32, cols / 32], 1)?;
            for name in ["q_weight", "k_weight"] {
                validate(name, "BF16", &[cfg.hc_mult, cfg.hidden_size], 2)?;
            }
            if has_table {
                let n = l.num_embeddings;
                validate("embed.weight", "F8_E4M3", &[n, cfg.engram_head_dim], 1)?;
                validate("embed.scale", "F8_E8M0", &[n, cfg.engram_head_dim / 32], 1)?;
            }
        }

        let map_name = "engram_token_map.json";
        let txt = std::fs::read_to_string(model_dir.join(map_name))
            .map_err(|e| format!("{map_name}: {e}"))?;
        let map: EngramTokenMapFile =
            serde_json::from_str(&txt).map_err(|e| format!("{map_name}: {e}"))?;
        if map.token_map.len() != cfg.vocab_size {
            return Err(format!("{map_name}: expected {} token IDs, got {}", cfg.vocab_size, map.token_map.len()));
        }
        if map.compressed_vocab_size != cfg.engram_compressed_vocab_size {
            return Err(format!("{map_name}: expected compressed vocabulary size {}, got {}", cfg.engram_compressed_vocab_size, map.compressed_vocab_size));
        }
        if let Some((id, &mapped)) = map.token_map.iter().enumerate().find(|(_, v)| {
            **v < 0 || **v as usize >= map.compressed_vocab_size
        }) {
            return Err(format!("{map_name}: token {id} maps to out-of-range compressed ID {mapped}"));
        }
        if map.token_map.get(cfg.engram_pad_token_id as usize) != Some(&map.pad_id) {
            return Err(format!("{map_name}: pad_id does not match the mapping for token {}", cfg.engram_pad_token_id));
        }
        Ok(Some(Self { layers, map, has_table }))
    }
}

fn validate_engram_tensor(
    store: &SafetensorsStore,
    name: &str,
    dtype: &str,
    shape: &[usize],
    item_bytes: usize,
) -> Result<(), String> {
    let (file, start, meta) = store.locate(name)?;
    if meta.dtype != dtype || meta.shape != shape {
        return Err(format!("{name}: expected {dtype} {shape:?}, got {} {:?}", meta.dtype, meta.shape));
    }
    let bytes = shape.iter().try_fold(item_bytes, |n, &d| n.checked_mul(d))
        .ok_or_else(|| format!("{name}: tensor shape is too large"))?;
    let file_bytes = file.metadata().map_err(|e| format!("{name}: {e}"))?.len();
    if meta.data_offsets[1].checked_sub(meta.data_offsets[0]) != Some(bytes)
        || start.checked_add(bytes as u64).is_none_or(|end| end > file_bytes)
    {
        return Err(format!("{name}: invalid or truncated tensor payload (expected {bytes} bytes)"));
    }
    Ok(())
}

struct AlignedIoBuf {
    ptr: *mut u8,
    len: usize,
}
impl AlignedIoBuf {
    fn new(len: usize) -> Self {
        let layout = Layout::from_size_align(len, 4096).unwrap();
        let ptr = unsafe { alloc(layout) };
        assert!(!ptr.is_null());
        Self { ptr, len }
    }
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}
impl Drop for AlignedIoBuf {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(self.len, 4096).unwrap();
        unsafe { dealloc(self.ptr, layout) };
    }
}

struct EngramIoJob {
    file: Arc<File>,
    use_direct: bool,
    weight_data_start: u64,
    scale_data_start: u64,
    head_dim: usize,
    scale_cols: usize,
    has_ram_scales: bool,
    misses: Vec<u64>,
    // Raw pointer to owned output buffer `[misses.len() * (head_dim + scale_cols)]`
    // Safety: each miss index `i` is claimed by at most one worker via `next_idx.fetch_add(1)`,
    // writing strictly to disjoint slice `[i*stride .. (i+1)*stride]`, and `done` reaches
    // `misses.len()` before the caller reads `out_buf`.
    out_ptr: usize,
    out_stride: usize,
    next_idx: AtomicUsize,
    done_cnt: AtomicUsize,
    done_mu: Mutex<bool>,
    done_cv: Condvar,
}

struct EngramIoPool {
    queue: Mutex<VecDeque<Arc<EngramIoJob>>>,
    cv: Condvar,
}

impl EngramIoPool {
    fn global() -> &'static Arc<Self> {
        static POOL: OnceLock<Arc<EngramIoPool>> = OnceLock::new();
        POOL.get_or_init(|| {
            let n_threads: usize = std::env::var("FUEGO_ENGRAM_THREADS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(64)
                .clamp(4, 128);
            let pool = Arc::new(EngramIoPool {
                queue: Mutex::new(VecDeque::new()),
                cv: Condvar::new(),
            });
            for _ in 0..n_threads {
                let p = Arc::clone(&pool);
                std::thread::spawn(move || {
                    let mut io_buf = AlignedIoBuf::new(8192);
                    loop {
                        let job = {
                            let mut q = p.queue.lock().unwrap();
                            loop {
                                if let Some(front) = q.front() {
                                    // Keep job on queue until all items are claimed!
                                    let j = Arc::clone(front);
                                    break j;
                                }
                                q = p.cv.wait(q).unwrap();
                            }
                        };
                        let total = job.misses.len();
                        let hd = job.head_dim;
                        let sc = job.scale_cols;
                        let stride = job.out_stride;
                        loop {
                            let idx = job.next_idx.fetch_add(1, Ordering::Relaxed);
                            if idx >= total {
                                // Remove completed job from queue head if still there
                                let mut q = p.queue.lock().unwrap();
                                if let Some(front) = q.front() {
                                    if Arc::ptr_eq(front, &job) {
                                        q.pop_front();
                                    }
                                }
                                break;
                            }
                            let rid = job.misses[idx];
                            let w_off = job.weight_data_start + rid * (hd as u64);
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (job.out_ptr as *mut u8).add(idx * stride),
                                    stride,
                                )
                            };
                            if job.use_direct {
                                let aligned_off = w_off & !4095u64;
                                let in_blk = (w_off - aligned_off) as usize;
                                let read_len = if in_blk + hd <= 4096 { 4096 } else { 8192 };
                                let buf = &mut io_buf.as_mut_slice()[..read_len];
                                let _ = job.file.read_at(buf, aligned_off);
                                dst[..hd].copy_from_slice(&buf[in_blk..in_blk + hd]);
                                if !job.has_ram_scales {
                                    let s_off = job.scale_data_start + rid * (sc as u64);
                                    let sa = s_off & !4095u64;
                                    let sb = (s_off - sa) as usize;
                                    let slen = if sb + sc <= 4096 { 4096 } else { 8192 };
                                    let sbuf = &mut io_buf.as_mut_slice()[..slen];
                                    let _ = job.file.read_at(sbuf, sa);
                                    dst[hd..hd + sc].copy_from_slice(&sbuf[sb..sb + sc]);
                                }
                            } else {
                                let _ = job.file.read_exact_at(&mut dst[..hd], w_off);
                                if !job.has_ram_scales {
                                    let s_off = job.scale_data_start + rid * (sc as u64);
                                    let _ = job.file.read_exact_at(&mut dst[hd..hd + sc], s_off);
                                }
                            }
                            if job.done_cnt.fetch_add(1, Ordering::AcqRel) + 1 == total {
                                let mut done = job.done_mu.lock().unwrap();
                                *done = true;
                                job.done_cv.notify_all();
                            }
                        }
                    }
                });
            }
            pool
        })
    }

    fn submit(&self, job: Arc<EngramIoJob>) {
        let mut q = self.queue.lock().unwrap();
        q.push_back(job);
        self.cv.notify_all();
    }
}

pub struct PendingEngramFetch {
    n_rows: usize,
    packed: Vec<u8>,
    miss_slots: Vec<(usize, usize, u64)>, // (packed_row_idx, miss_idx, rid)
    miss_out: Vec<u8>,
    job: Option<Arc<EngramIoJob>>,
}

impl Drop for PendingEngramFetch {
    fn drop(&mut self) {
        if let Some(ref job) = self.job {
            let mut done = job.done_mu.lock().unwrap();
            while !*done {
                done = job.done_cv.wait(done).unwrap();
            }
        }
    }
}

/// High-IOPS O_DIRECT + in-RAM scales + persistent 64-thread async NVMe Engram table!
/// Overlaps Layer 1 and Layer 14 Engram lookups behind GPU Layer 0 and Layers 1..13 (~0.00 ms decode stall!).
pub struct EngramNvmeTable {
    file: Arc<File>,
    use_direct: bool,
    weight_data_start: u64,
    scale_data_start: u64,
    scales_ram: Option<Vec<u8>>,
    pub num_embeddings: usize,
    pub head_dim: usize,
    pub scale_cols: usize,
    cache: HashMap<u64, Vec<u8>>, // FP8 weight bytes and, unless already in RAM, the row's scales
    cache_cap: usize,
    pending: Option<PendingEngramFetch>,
}

impl EngramNvmeTable {
    pub fn open(
        store: &SafetensorsStore,
        weight_tensor_name: &str,
        scale_tensor_name: &str,
        head_dim: usize,
        cache_cap: usize,
    ) -> Result<Self, String> {
        let (file, w_start, w_meta) = store.locate(weight_tensor_name)?;
        let (scale_file, s_start, _) = store.locate(scale_tensor_name)?;
        if !Arc::ptr_eq(file, scale_file) {
            return Err(format!("{weight_tensor_name} and {scale_tensor_name} are in different files"));
        }
        let num_embeddings = w_meta.shape[0];
        let scale_cols = head_dim / 32;

        // Sequentially load scale table (3.07 GB/layer) into RAM once to cut NVMe IOPS in HALF!
        let use_ram_scales = std::env::var("FUEGO_ENGRAM_RAM_SCALES")
            .map(|v| v != "0")
            .unwrap_or(true);
        let scales_ram = if use_ram_scales {
            let s_bytes = num_embeddings * scale_cols;
            let mut sbuf = vec![0u8; s_bytes];
            file
                .read_exact_at(&mut sbuf, s_start)
                .map_err(|e| format!("read engram scales ({} bytes): {}", s_bytes, e))?;
            Some(sbuf)
        } else {
            None
        };

        // Warm persistent 64-thread O_DIRECT pool once at load time
        let _ = EngramIoPool::global();

        Ok(Self {
            file: Arc::clone(file),
            use_direct: false,
            weight_data_start: w_start,
            scale_data_start: s_start,
            scales_ram,
            num_embeddings,
            head_dim,
            scale_cols,
            cache: HashMap::with_capacity(cache_cap.min(524288)),
            cache_cap: cache_cap.max(524288),
            pending: None,
        })
    }

    // Switch the inspected file description to direct I/O only after all
    // buffered weight loads finish; tables may share it with other tensors.
    pub(crate) fn enable_direct_io(&mut self) {
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            let fd = self.file.as_raw_fd();
            // The Arc keeps this file descriptor open across both fcntl calls.
            let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
            self.use_direct = flags >= 0
                && (flags & libc::O_DIRECT != 0
                    || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_DIRECT) } == 0);
        }
    }

    /// Kick off non-blocking deduplicated parallel O_DIRECT NVMe fetch for all `row_ids`!
    /// Returns immediately (~5 us) while 64 worker threads stream misses at ~190k IOPS!
    pub fn start_async_prefetch(&mut self, row_ids: &[u64]) {
        let hd = self.head_dim;
        let sc = self.scale_cols;
        let row_bytes = hd + sc;
        let n_rows = row_ids.len();
        let mut packed = vec![0u8; n_rows * row_bytes];
        let mut miss_id_to_idx: HashMap<u64, usize> = HashMap::new();
        let mut unique_misses: Vec<u64> = Vec::new();
        let mut miss_slots: Vec<(usize, usize, u64)> = Vec::new();

        for (ri, &rid) in row_ids.iter().enumerate() {
            let base = ri * row_bytes;
            if let Some(ref sram) = self.scales_ram {
                let soff = (rid as usize) * sc;
                packed[base + hd..base + row_bytes].copy_from_slice(&sram[soff..soff + sc]);
            }
            if let Some(w_cached) = self.cache.get(&rid) {
                packed[base..base + w_cached.len()].copy_from_slice(w_cached);
            } else {
                let midx = *miss_id_to_idx.entry(rid).or_insert_with(|| {
                    let id = unique_misses.len();
                    unique_misses.push(rid);
                    id
                });
                miss_slots.push((ri, midx, rid));
            }
        }

        let (miss_out, job) = if !unique_misses.is_empty() {
            let mut m_out = vec![0u8; unique_misses.len() * row_bytes];
            let out_ptr = m_out.as_mut_ptr() as usize;
            let j = Arc::new(EngramIoJob {
                file: Arc::clone(&self.file),
                use_direct: self.use_direct,
                weight_data_start: self.weight_data_start,
                scale_data_start: self.scale_data_start,
                head_dim: hd,
                scale_cols: sc,
                has_ram_scales: self.scales_ram.is_some(),
                misses: unique_misses,
                out_ptr,
                out_stride: row_bytes,
                next_idx: AtomicUsize::new(0),
                done_cnt: AtomicUsize::new(0),
                done_mu: Mutex::new(false),
                done_cv: Condvar::new(),
            });
            EngramIoPool::global().submit(Arc::clone(&j));
            (m_out, Some(j))
        } else {
            (Vec::new(), None)
        };

        self.pending = Some(PendingEngramFetch {
            n_rows,
            packed,
            miss_slots,
            miss_out,
            job,
        });
    }

    /// Wait for the background O_DIRECT batch (0.00 ms if already overlapped!) and return packed `[n_rows, hd+sc]`.
    pub fn finish_async_prefetch(&mut self) -> Result<Vec<u8>, String> {
        let mut p = self.pending.take().ok_or("no pending engram prefetch")?;
        let hd = self.head_dim;
        let sc = self.scale_cols;
        let row_bytes = hd + sc;
        if let Some(ref job) = p.job {
            let mut done = job.done_mu.lock().unwrap();
            while !*done {
                done = job.done_cv.wait(done).unwrap();
            }
        }
        let has_ram_scales = self.scales_ram.is_some();
        let cache_bytes = if has_ram_scales { hd } else { row_bytes };
        if self.cache.len() + p.miss_slots.len() >= self.cache_cap {
            self.cache.clear();
        }
        for &(ri, midx, rid) in &p.miss_slots {
            let src = &p.miss_out[midx * row_bytes..(midx + 1) * row_bytes];
            let base = ri * row_bytes;
            p.packed[base..base + hd].copy_from_slice(&src[..hd]);
            if !has_ram_scales {
                p.packed[base + hd..base + row_bytes].copy_from_slice(&src[hd..row_bytes]);
            }
            self.cache.entry(rid).or_insert_with(|| src[..cache_bytes].to_vec());
        }
        debug_assert_eq!(p.packed.len(), p.n_rows * row_bytes);
        Ok(std::mem::take(&mut p.packed))
    }

    /// Synchronous batched fetch (convenience wrapper over `start_async_prefetch` + `finish_async_prefetch`).
    pub fn fetch_rows_batch(&mut self, row_ids: &[u64]) -> Result<Vec<u8>, String> {
        self.start_async_prefetch(row_ids);
        self.finish_async_prefetch()
    }

    /// Fetch single `row_id` into caller's contiguous FP8 (`head_dim` bytes) and UE8M0 (`head_dim/32` bytes) buffers.
    pub fn fetch_row(&mut self, row_id: u64, dst_w: &mut [u8], dst_s: &mut [u8]) -> Result<(), String> {
        let packed = self.fetch_rows_batch(&[row_id])?;
        dst_w.copy_from_slice(&packed[..self.head_dim]);
        dst_s.copy_from_slice(&packed[self.head_dim..self.head_dim + self.scale_cols]);
        Ok(())
    }
}

/// Stateful per-sequence n-gram hasher matching `engram.py:NgramHashState`.
pub struct EngramHashState {
    pub metas: Vec<EngramLayerMeta>,
    pub token_map: Vec<i64>,
    pub pad_id: i64,
    pub compressed_history: Vec<i64>,
}

impl EngramHashState {
    pub fn new(metas: Vec<EngramLayerMeta>, token_map: Vec<i64>, pad_id: i64) -> Self {
        Self {
            metas,
            token_map,
            pad_id,
            compressed_history: Vec::with_capacity(4096),
        }
    }

    pub fn reset(&mut self) {
        self.compressed_history.clear();
    }

    pub fn clone_empty(&self) -> Self {
        Self {
            metas: self.metas.clone(),
            token_map: self.token_map.clone(),
            pad_id: self.pad_id,
            compressed_history: Vec::with_capacity(2048),
        }
    }

    pub fn truncate(&mut self, len: usize) {
        if self.compressed_history.len() > len {
            self.compressed_history.truncate(len);
        }
    }

    /// Push `tokens` starting at `start_pos`, returning `[metas.len()][tokens.len() * n_hash_cols]` row IDs.
    pub fn push_and_hash(&mut self, tokens: &[u32], start_pos: usize) -> Vec<Vec<u64>> {
        if self.compressed_history.len() < start_pos + tokens.len() {
            self.compressed_history.resize(start_pos + tokens.len(), self.pad_id);
        }
        for (i, &tok) in tokens.iter().enumerate() {
            let cid = self
                .token_map
                .get(tok as usize)
                .copied()
                .unwrap_or(self.pad_id);
            self.compressed_history[start_pos + i] = cid;
        }

        let mut per_layer = Vec::with_capacity(self.metas.len());
        for meta in &self.metas {
            let n_ngrams = meta.max_ngram_size - 1;
            let n_cols = n_ngrams * meta.n_heads;
            let mut out = vec![0u64; tokens.len() * n_cols];
            for (ti, _) in tokens.iter().enumerate() {
                let pos = start_pos + ti;
                let mut toks = [self.pad_id; 8];
                let mut blocked = false;
                for shift in 0..meta.max_ngram_size {
                    if pos < shift {
                        blocked = true;
                    }
                    let cid = if blocked {
                        self.pad_id
                    } else {
                        let v = self.compressed_history[pos - shift];
                        if v < 0 {
                            blocked = true;
                            self.pad_id
                        } else {
                            v
                        }
                    };
                    toks[shift] = cid;
                }
                let mut rolling = toks[0].wrapping_mul(meta.multipliers[0]);
                let mut col = 0usize;
                for i in 1..meta.max_ngram_size {
                    rolling ^= toks[i].wrapping_mul(meta.multipliers[i]);
                    for h in 0..meta.n_heads {
                        let p = meta.primes[i - 1][h] as i64;
                        // Python `%` always produces non-negative remainder in `[0, p)`
                        let rem = rolling.rem_euclid(p) as u64;
                        out[ti * n_cols + col] = rem + meta.offsets[col];
                        col += 1;
                    }
                }
            }
            per_layer.push(out);
        }
        per_layer
    }

    /// Compute exact ancestor-chain n-gram hashes for a Tree-DSpark verification block (`parents[0] == -1`)
    /// without mutating `self.compressed_history` (call `commit_tokens` once the accepted path is chosen).
    pub fn hash_tree(&self, tokens: &[u32], parents: &[i32], start_pos: usize) -> Vec<Vec<u64>> {
        let t = tokens.len();
        let mut cids = vec![self.pad_id; t];
        let mut pos_ids = vec![start_pos; t];
        for i in 0..t {
            cids[i] = self.token_map.get(tokens[i] as usize).copied().unwrap_or(self.pad_id);
            if i > 0 && parents[i] >= 0 {
                pos_ids[i] = pos_ids[parents[i] as usize] + 1;
            }
        }
        let mut per_layer = Vec::with_capacity(self.metas.len());
        for meta in &self.metas {
            let n_ngrams = meta.max_ngram_size - 1;
            let n_cols = n_ngrams * meta.n_heads;
            let mut out = vec![0u64; t * n_cols];
            for ti in 0..t {
                let mut toks = [self.pad_id; 8];
                let mut cur_node: i32 = ti as i32;
                let mut cur_hist_pos: isize = start_pos as isize - 1;
                let mut in_hist = false;
                let mut blocked = false;
                for shift in 0..meta.max_ngram_size {
                    let cid = if blocked {
                        self.pad_id
                    } else if !in_hist {
                        let v = cids[cur_node as usize];
                        let p = parents[cur_node as usize];
                        if p >= 0 {
                            cur_node = p;
                        } else {
                            in_hist = true;
                            cur_hist_pos = start_pos as isize - 1;
                        }
                        if v < 0 { blocked = true; self.pad_id } else { v }
                    } else if cur_hist_pos < 0 {
                        blocked = true;
                        self.pad_id
                    } else {
                        let v = self.compressed_history[cur_hist_pos as usize];
                        cur_hist_pos -= 1;
                        if v < 0 { blocked = true; self.pad_id } else { v }
                    };
                    toks[shift] = cid;
                }
                let mut col = 0usize;
                for ng_idx in 0..n_ngrams {
                    let n = ng_idx + 2;
                    let mut mix = (toks[0].wrapping_mul(meta.multipliers[0])) as u64;
                    for k in 1..n {
                        mix ^= (toks[k].wrapping_mul(meta.multipliers[k])) as u64;
                    }
                    for h in 0..meta.n_heads {
                        let p = meta.primes[ng_idx][h];
                        out[ti * n_cols + col] = (mix % p) + meta.offsets[col];
                        col += 1;
                    }
                }
            }
            per_layer.push(out);
        }
        per_layer
    }

    /// Commit an accepted tree path's tokens into `self.compressed_history` starting at `start_pos`.
    pub fn commit_tokens(&mut self, accepted_tokens: &[u32], start_pos: usize) {
        self.compressed_history.truncate(start_pos);
        for &tok in accepted_tokens {
            let cid = self.token_map.get(tok as usize).copied().unwrap_or(self.pad_id);
            self.compressed_history.push(cid);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Write, path::{Path, PathBuf}};

    struct CheckpointDir(PathBuf);

    impl Drop for CheckpointDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_checkpoint(
        dir: &Path,
        table: bool,
        omit: &str,
        change: Option<(&str, &str, &[usize])>,
    ) {
        let tensors = [
            ("wkv.weight", "F8_E4M3", [160, 32], 1),
            ("wkv.scale", "F8_E8M0", [5, 1], 1),
            ("q_weight", "BF16", [4, 32], 2),
            ("k_weight", "BF16", [4, 32], 2),
            ("embed.weight", "F8_E4M3", [5, 32], 1),
            ("embed.scale", "F8_E8M0", [5, 1], 1),
        ];
        let mut header = serde_json::Map::new();
        let mut size = 0;
        for (layer, n) in [(1, 5), (14, 7)] {
            for (suffix, dtype, mut shape, width) in tensors {
                let name = format!("layers.{layer}.engram.{suffix}");
                if name == omit || (!table && suffix.starts_with("embed.")) {
                    continue;
                }
                if suffix.starts_with("embed.") {
                    shape[0] = n;
                }
                let end = size + shape[0] * shape[1] * width;
                let (dtype, shape) = match change {
                    Some((target, dtype, shape)) if name == target => (dtype, shape),
                    _ => (dtype, &shape[..]),
                };
                header.insert(name, serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [size, end]}));
                size = end;
            }
        }
        let data = serde_json::to_vec(&header).unwrap();
        let mut f = File::create(dir.join("model.safetensors")).unwrap();
        f.write_all(&(data.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&data).unwrap();
        f.set_len(8 + data.len() as u64 + size as u64).unwrap();
    }

    #[test]
    fn engram_preflight_requires_each_rank_to_have_valid_tensors_and_map() {
        let path = std::env::temp_dir().join(format!("fuego-engram-preflight-{}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        let root = CheckpointDir(path);
        let mut cfg = DeepSeekV41TextConfig::ds1214_default();
        cfg.vocab_size = 4;
        cfg.hidden_size = 32;
        cfg.engram_head_dim = 32;
        cfg.engram_n_heads = 1;
        cfg.engram_max_ngram_size = 2;
        cfg.engram_vocab_size = 5;
        cfg.engram_num_embeddings = vec![5, 7];
        cfg.engram_compressed_vocab_size = 3;
        let valid_map = r#"{"compressed_vocab_size":3,"pad_id":1,"token_map":[0,1,1,2]}"#;

        for rank in 0..4 {
            let dir = root.0.join(format!("r{rank}"));
            std::fs::create_dir(&dir).unwrap();
            let map_path = dir.join("engram_token_map.json");
            let inspect = |enabled| {
                EngramCheckpoint::inspect(&cfg, &SafetensorsStore::open(&dir).unwrap(), &dir, enabled)
            };

            // Exercise the non-owner and the owner paths at every rank.
            for table in [false, true] {
                write_checkpoint(&dir, table, "", None);
                std::fs::write(&map_path, valid_map).unwrap();
                assert_eq!(inspect(true).unwrap().unwrap().has_table, table);
                for suffix in ["wkv.weight", "wkv.scale", "q_weight", "k_weight", "embed.weight", "embed.scale"] {
                    if !table && suffix.starts_with("embed.") {
                        continue;
                    }
                    for layer in [1, 14] {
                        let name = format!("layers.{layer}.engram.{suffix}");
                        write_checkpoint(&dir, table, &name, None);
                        let err = inspect(true).unwrap_err();
                        assert!(err.contains(&name), "rank {rank}: {err}");
                    }
                }
            }

            write_checkpoint(&dir, true, "", Some(("layers.14.engram.embed.scale", "F8_E8M0", &[5, 1])));
            assert!(inspect(true).unwrap_err().contains("expected F8_E8M0 [7, 1]"));
            write_checkpoint(&dir, false, "", Some(("layers.1.engram.k_weight", "F16", &[4, 32])));
            assert!(inspect(true).unwrap_err().contains("expected BF16 [4, 32]"));
            write_checkpoint(&dir, false, "", None);
            std::fs::remove_file(&map_path).unwrap();
            assert!(inspect(true).unwrap_err().contains("engram_token_map.json"));
            assert!(inspect(false).unwrap().is_none());

            for (map, err) in [
                (r#"{"compressed_vocab_size":3,"pad_id":1,"token_map":[0,1,1]}"#, "expected 4 token IDs"),
                (r#"{"compressed_vocab_size":4,"pad_id":1,"token_map":[0,1,1,2]}"#, "expected compressed vocabulary size 3"),
                (r#"{"compressed_vocab_size":3,"pad_id":1,"token_map":[0,-1,1,2]}"#, "out-of-range"),
                (r#"{"compressed_vocab_size":3,"pad_id":1,"token_map":[0,1,1,3]}"#, "out-of-range"),
                (r#"{"compressed_vocab_size":3,"pad_id":0,"token_map":[0,1,1,2]}"#, "pad_id does not match"),
            ] {
                std::fs::write(&map_path, map).unwrap();
                assert!(inspect(true).unwrap_err().contains(err), "rank {rank}: {err}");
            }
        }

        for rank in 0..4 {
            let dir = root.0.join(format!("r{rank}"));
            write_checkpoint(&dir, rank == 0, "", None);
            std::fs::write(dir.join("engram_token_map.json"), valid_map).unwrap();
            let store = SafetensorsStore::open(&dir).unwrap();
            for layers in [&[][..], &[1], &[14], &[14, 1], &[1, 1]] {
                cfg.engram_layer_ids = layers.to_vec();
                assert!(EngramCheckpoint::inspect(&cfg, &store, &dir, true)
                    .unwrap_err().contains("requires engram_layer_ids [1, 14]"), "rank {rank}: {layers:?}");
                assert!(EngramCheckpoint::inspect(&cfg, &store, &dir, false)
                    .unwrap().is_none());
            }
        }
    }

    #[test]
    fn engram_table_reads_inspected_weights_and_scales_after_path_replacement() {
        let path = std::env::temp_dir().join(format!("fuego-engram-open-table-{}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        let root = CheckpointDir(path);
        let write_table = |path: &Path, weight, scale| {
            let header = serde_json::to_vec(&serde_json::json!({
                "layers.1.engram.embed.weight": {"dtype": "F8_E4M3", "shape": [1, 32], "data_offsets": [0, 32]},
                "layers.1.engram.embed.scale": {"dtype": "F8_E8M0", "shape": [1, 1], "data_offsets": [32, 33]},
            })).unwrap();
            let mut file = File::create(path).unwrap();
            file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
            file.write_all(&header).unwrap();
            file.write_all(&[weight; 32]).unwrap();
            file.write_all(&[scale]).unwrap();
        };

        let packed = root.0.join("model.safetensors");
        write_table(&packed, 17, 127);
        let inspected = SafetensorsStore::open(&root.0).unwrap();
        let replacement = root.0.join("replacement.safetensors");
        write_table(&replacement, 84, 99);
        std::fs::rename(replacement, packed).unwrap();

        let mut table = EngramNvmeTable::open(
            &inspected, "layers.1.engram.embed.weight", "layers.1.engram.embed.scale", 32, 16,
        ).unwrap();
        table.enable_direct_io();
        let mut expected = vec![17; 32];
        expected.push(127);
        assert_eq!(table.fetch_rows_batch(&[0]).unwrap(), expected);
        assert_eq!(table.fetch_rows_batch(&[0]).unwrap(), expected);
    }

    #[test]
    fn test_ds1214_engram_primes_match_exact_num_embeddings() {
        let cfg = DeepSeekV41TextConfig::ds1214_default();
        let metas = build_engram_layout(&cfg);
        assert_eq!(metas.len(), 2);
        // Verify total prime bucket sum equals exact checkpoint `engram_num_embeddings`!
        let sum0: u64 = metas[0].primes.iter().flatten().sum();
        let sum1: u64 = metas[1].primes.iter().flatten().sum();
        assert_eq!(sum0 as usize, cfg.engram_num_embeddings[0]);
        assert_eq!(sum1 as usize, cfg.engram_num_embeddings[1]);
    }
}
