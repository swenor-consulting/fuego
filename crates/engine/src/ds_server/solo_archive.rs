use super::PrefixCache;
use fuego_kernels::{
    spark_cuda_malloc, spark_cuda_memcpy_d2d_async, spark_cuda_stream_sync, CudaStream, DeviceBuf,
};
use fuego_model::deepseek_v41::{DSparkDrafter, DeepSeekV41Runner};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ArchiveKey {
    pub slot: u32,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ArchiveSwitch {
    pub save: ArchiveKey,
    pub load: ArchiveKey,
    pub tokens: u32,
}

impl ArchiveSwitch {
    pub const fn active(self) -> bool {
        self.save.generation != 0 || self.load.generation != 0
    }
}

/// Rank zero's index. Order is least to most recently used. Loaded entries
/// leave the archive; if parked again, they reenter as most recently used.
pub(super) struct PrefixArchive {
    capacity: usize,
    generation: u64,
    parked: Vec<(ArchiveKey, PrefixCache)>,
}

impl PrefixArchive {
    pub fn new(capacity: usize) -> Self {
        Self { capacity, generation: 0, parked: Vec::with_capacity(capacity) }
    }

    pub fn plan(
        &mut self,
        live: &PrefixCache,
        prompt: &[u32],
        win: usize,
        allow_reuse: bool,
        salt: Option<&str>,
        direct_batch: bool,
    ) -> ((usize, bool), ArchiveSwitch) {
        let mut reuse = live.match_even_prefix(prompt, win, allow_reuse, salt);
        let mut switch = ArchiveSwitch::default();
        if self.capacity == 0 || direct_batch {
            return (reuse, switch);
        }
        let live_cut = reuse.0;
        if allow_reuse {
            for (key, parked) in self.parked.iter().rev() {
                let next = parked.match_even_prefix(prompt, win, true, salt);
                if next.0 > reuse.0 {
                    reuse = next;
                    switch.load = *key;
                }
            }
        }
        let tokens = live.parkable_tokens();
        if (live_cut == 0 || switch.load.generation != 0) && tokens >= 64 {
            let slot = if self.parked.len() == self.capacity && switch.load.generation == 0 {
                self.parked[0].0.slot
            } else {
                // A switch keeps its target until restore finishes. One extra
                // physical slot lets us save before overwriting live buffers.
                (0..=self.capacity as u32).find(|slot| {
                    self.parked.iter().all(|(key, _)| key.slot != *slot)
                }).unwrap()
            };
            self.generation += 1;
            switch.save = ArchiveKey { slot, generation: self.generation };
            switch.tokens = tokens.try_into().expect("DeepSeek sequence exceeds the job wire format");
        }
        (reuse, switch)
    }

    pub fn apply(&mut self, live: &mut PrefixCache, switch: ArchiveSwitch, saved: bool) {
        if switch.save.generation != 0 {
            self.parked.retain(|(key, _)| key.slot != switch.save.slot);
        }
        let loaded = if switch.load.generation != 0 {
            let index = self.parked.iter().position(|(key, _)| *key == switch.load).unwrap();
            Some(self.parked.remove(index).1)
        } else {
            None
        };
        if saved {
            let mut parked = std::mem::take(live);
            if parked.stopped {
                parked.live.clear();
            }
            self.parked.push((switch.save, parked));
        }
        if let Some(loaded) = loaded {
            *live = loaded;
        }
    }
}

#[derive(Default)]
pub(super) struct RankArchive {
    slots: Vec<SoloArchive>,
}

impl RankArchive {
    pub fn execute(
        &mut self,
        runner: &mut DeepSeekV41Runner,
        dspark: Option<&DSparkDrafter>,
        prompt_backbone: &[DeviceBuf],
        prompt_dspark: &[DeviceBuf],
        switch: ArchiveSwitch,
    ) -> Result<bool, i32> {
        let mut saved = false;
        if switch.save.generation != 0 {
            let index = switch.save.slot as usize;
            if self.slots.len() <= index {
                self.slots.resize_with(index + 1, SoloArchive::default);
            }
            let slot = &mut self.slots[index];
            slot.generation = 0;
            saved = slot.save(runner, dspark, prompt_backbone, prompt_dspark, switch.tokens as usize)?;
        }
        if switch.load.generation != 0 {
            let slot = &mut self.slots[switch.load.slot as usize];
            assert_eq!(slot.generation, switch.load.generation);
            slot.restore(runner, dspark, prompt_backbone, prompt_dspark)?;
            slot.generation = 0;
        }
        Ok(saved)
    }

    pub fn finish_save(&mut self, key: ArchiveKey, saved: bool) {
        if key.generation != 0 {
            let slot = &mut self.slots[key.slot as usize];
            if saved {
                slot.generation = key.generation;
            } else {
                // A peer could not allocate its copy. Release this slot on every rank.
                *slot = SoloArchive::default();
            }
        }
    }
}

/// One copy of the sequence state, not another runner. Graphs continue to use
/// the original addresses in the runner, drafter and prompt-end images.
#[derive(Default)]
pub(super) struct SoloArchive {
    data: Option<DeviceBuf>,
    generation: u64,
    tokens: usize,
    engram: Vec<i64>,
}

fn reserve_tokens(tokens: usize, max_seq: usize) -> usize {
    const CHUNK: usize = 4096;
    (tokens.div_ceil(CHUNK) * CHUNK).min(max_seq)
}

struct CopyLayout<'a> {
    regions: Vec<(&'a DeviceBuf, usize)>,
    bytes: usize,
    capacity: usize,
}

impl<'a> CopyLayout<'a> {
    fn new(
        runner: &'a DeepSeekV41Runner,
        dspark: Option<&'a DSparkDrafter>,
        prompt_backbone: &'a [DeviceBuf],
        prompt_dspark: &'a [DeviceBuf],
        tokens: usize,
        reserved_tokens: usize,
    ) -> Self {
        let mut layout = Self {
            regions: Vec::with_capacity(runner.kv_states.len() * 2 + prompt_dspark.len() * 2 + 16),
            bytes: 0,
            capacity: 0,
        };
        for (kv, layer) in runner.kv_states.iter().zip(&runner.layers) {
            // Live ring including its duplicated half. Archive each owning
            // compressed/index extent once; shared consumer layers have no buffer.
            layout.push(&kv.window_kv, kv.window_kv.bytes, kv.window_kv.bytes);
            let ratio = layer.compress_ratio.max(1);
            let rows = tokens / ratio;
            let reserved_rows = reserved_tokens / ratio;
            if let Some(buf) = &kv.compress_kv {
                let row = runner.cfg.head_dim * 2;
                layout.push(buf, rows * row, reserved_rows * row);
            }
            if let Some(buf) = &kv.index_k {
                let row = runner.cfg.index_head_dim * 2;
                layout.push(buf, rows * row, reserved_rows * row);
            }
            // Partial values/scores carry compressor state across a forward.
            // last_comp_* is per-verify rollback scratch, rebuilt by verification.
            for buf in [&kv.comp_kv_state, &kv.comp_sc_state].into_iter().flatten() {
                layout.push(buf, buf.bytes, buf.bytes);
            }
        }
        if let Some(ds) = dspark {
            // The caller has flushed deferred accepted rows. Projection and graph
            // scratch are regenerated; only the drafter's rings carry history.
            for buf in &ds.kv_windows {
                layout.push(buf, buf.bytes, buf.bytes);
            }
        }
        // Prompt-end images are distinct from the possibly wrapped live rings.
        for buf in prompt_backbone.iter().chain(prompt_dspark) {
            layout.push(buf, buf.bytes, buf.bytes);
        }
        layout
    }

    fn push(&mut self, buf: &'a DeviceBuf, bytes: usize, capacity: usize) {
        assert!(bytes <= capacity && capacity <= buf.bytes);
        self.capacity += capacity;
        if bytes != 0 {
            self.regions.push((buf, bytes));
            self.bytes += bytes;
        }
    }

    fn copy(&self, packed: &DeviceBuf, stream: CudaStream, restore: bool) -> Result<(), i32> {
        assert!(self.bytes <= packed.bytes);
        let mut offset = 0;
        let mut status = 0;
        for &(live, bytes) in &self.regions {
            let saved = packed.ptr.cast::<u8>().wrapping_add(offset).cast();
            let (dst, src) = if restore { (live.ptr, saved) } else { (saved, live.ptr) };
            status = unsafe { spark_cuda_memcpy_d2d_async(dst, src, bytes, stream) };
            if status != 0 {
                break;
            }
            offset += bytes;
        }
        // Do not publish or release a state while the stream still has copies queued.
        let sync = unsafe { spark_cuda_stream_sync(stream) };
        match (status, sync) {
            (0, 0) => Ok(()),
            (0, err) | (err, _) => Err(err),
        }
    }
}

impl SoloArchive {
    pub(super) fn save(
        &mut self,
        runner: &DeepSeekV41Runner,
        dspark: Option<&DSparkDrafter>,
        prompt_backbone: &[DeviceBuf],
        prompt_dspark: &[DeviceBuf],
        tokens: usize,
    ) -> Result<bool, i32> {
        let layout = CopyLayout::new(
            runner, dspark, prompt_backbone, prompt_dspark, tokens, reserve_tokens(tokens, runner.max_seq),
        );
        if !self.data.as_ref().is_some_and(|buf| buf.bytes >= layout.bytes) {
            // The slot has already been released. Free an undersized backing before
            // growing it rather than briefly charging both allocations to the rank.
            self.data = None;
            let mut ptr = std::ptr::null_mut();
            match unsafe { spark_cuda_malloc(&mut ptr, layout.capacity) } {
                0 => self.data = Some(DeviceBuf { ptr, bytes: layout.capacity }),
                // cudaErrorMemoryAllocation: skip this save, not the request.
                2 => return Ok(false),
                err => return Err(err),
            }
        }
        layout.copy(self.data.as_ref().unwrap(), runner.stream, false)?;
        self.tokens = tokens;
        if let Some(hash) = &runner.engram_hash {
            // Only sequence IDs change. The token map, metadata and tables stay live.
            let ids = &hash.compressed_history;
            self.engram.clear();
            self.engram.extend_from_slice(&ids[..ids.len().min(tokens)]);
        }
        Ok(true)
    }

    pub(super) fn restore(
        &self,
        runner: &mut DeepSeekV41Runner,
        dspark: Option<&DSparkDrafter>,
        prompt_backbone: &[DeviceBuf],
        prompt_dspark: &[DeviceBuf],
    ) -> Result<(), i32> {
        let layout = CopyLayout::new(runner, dspark, prompt_backbone, prompt_dspark, self.tokens, self.tokens);
        layout.copy(self.data.as_ref().unwrap(), runner.stream, true)?;
        if let Some(hash) = &mut runner.engram_hash {
            hash.compressed_history.clone_from(&self.engram);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(token: u32, len: usize, salt: &str) -> PrefixCache {
        PrefixCache {
            snapshot: vec![token; len],
            salt: Some(salt.to_owned()),
            ..Default::default()
        }
    }

    fn park(archive: &mut PrefixArchive, mut prefix: PrefixCache, saved: bool) {
        let ((offset, _), switch) = archive.plan(&prefix, &[0; 257], 256, true, Some("a"), false);
        assert_eq!(offset, 0);
        archive.apply(&mut prefix, switch, saved);
    }

    #[test]
    fn archive_reservation_grows_in_chunks_without_exceeding_context() {
        for (tokens, limit, expected) in [
            (20_000, 40_960, 20_480),
            (20_480, 40_960, 20_480),
            (20_481, 40_960, 24_576),
            (40_959, 40_960, 40_960),
            (69_631, 69_632, 69_632),
            (40_961, 41_000, 41_000),
        ] {
            assert_eq!(reserve_tokens(tokens, limit), expected, "{tokens} of {limit}");
        }
    }

    #[test]
    fn longest_certified_cut_wins_and_ties_stay_live() {
        let mut archive = PrefixArchive::new(2);
        park(&mut archive, snapshot(7, 128, "a"), true);
        let prompt = [7; 257];

        let (reuse, plan) = archive.plan(&snapshot(7, 64, "a"), &prompt, 256, true, Some("a"), false);
        assert_eq!(reuse, (128, true));
        assert_ne!(plan.load.generation, 0);
        assert_ne!(plan.save.slot, plan.load.slot);

        let (reuse, plan) = archive.plan(&snapshot(7, 128, "a"), &prompt, 256, true, Some("a"), false);
        assert_eq!(reuse, (128, true));
        assert!(!plan.active(), "a live tie must not copy memory");
    }

    #[test]
    fn archive_evicts_oldest_and_keeps_other_salts_isolated_across_batch() {
        let mut archive = PrefixArchive::new(2);
        park(&mut archive, snapshot(7, 128, "a"), true);
        park(&mut archive, snapshot(8, 128, "a"), true);
        park(&mut archive, snapshot(7, 128, "b"), true);
        let mut live = snapshot(9, 128, "a");
        let (batch_reuse, batch_switch) = archive.plan(&live, &[0], 256, false, None, true);
        assert_eq!(batch_reuse, (0, false));
        assert!(!batch_switch.active());
        live.snapshot.clear();

        for (token, salt, expected) in [(7, "a", 0), (7, "b", 128), (8, "a", 128), (9, "a", 0)] {
            let ((offset, _), _) = archive.plan(&live, &[token; 257], 256, true, Some(salt), false);
            assert_eq!(offset, expected, "token {token}, salt {salt}");
        }
    }

    #[test]
    fn incomplete_save_does_not_become_a_candidate() {
        let mut archive = PrefixArchive::new(2);
        park(&mut archive, snapshot(7, 128, "a"), false);
        let (reuse, switch) = archive.plan(&PrefixCache::default(), &[7; 257], 256, true, Some("a"), false);
        assert_eq!(reuse, (0, false));
        assert!(!switch.active());
    }
}
