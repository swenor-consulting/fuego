//! Opt-in, bitwise checks of replicated DeepSeek tensors. Only a 64-bit
//! fingerprint per row leaves the device; mismatch reports contain coordinates,
//! not fingerprints or tensor values. As with any checksum, collisions are
//! possible. Enable identical checks and run them in identical order on all
//! four ranks of the model's RDMA group.

use std::ffi::c_void;
use std::mem::size_of;

use fuego_kernels::{
    fuego_launch_ds_parity_digest, spark_cuda_memcpy_d2h, spark_cuda_stream_sync, CudaStream,
    DeviceBuf,
};
use fuego_rdma::RdmaGroup;

const RANKS: usize = 4;
// Both slots are fenced before and after use. Do not disturb live attention
// and FFN TX slots (0–3): an attention graph may have already packed them.
const RDMA_SLOT: usize = 6;
const DIGEST_BYTES: usize = size_of::<[u32; 2]>();

#[derive(Clone, Copy)]
#[repr(i32)]
pub enum ParityKind {
    Bf16 = 0,
    I32 = 1,
}

/// One allocation of stable, disjoint device slots. Allocate only when enabled
/// and before entering CUDA graph capture. Live digests must have distinct slots
/// until checked; slots can be reused by graphs whose digests are never live at
/// the same time. Keep this workspace alive until all such graphs are destroyed
/// and the work queued using it is complete.
pub struct ParityWorkspace {
    digests: DeviceBuf,
    slots: usize,
    max_rows: usize,
    host: Vec<[u32; 2]>,
    wire: Vec<(u32, f32)>,
}

impl ParityWorkspace {
    pub fn new(slots: usize, max_rows: usize) -> Self {
        assert!(slots > 0 && max_rows > 0 && max_rows <= i32::MAX as usize);
        let bytes = slots
            .checked_mul(max_rows)
            .and_then(|n| n.checked_mul(DIGEST_BYTES))
            .expect("DeepSeek parity workspace size overflow");
        Self {
            digests: DeviceBuf::alloc(bytes),
            slots,
            max_rows,
            host: vec![[0; 2]; max_rows],
            wire: Vec::new(),
        }
    }

    fn slot_ptr(&self, slot: usize, rows: usize) -> Result<*mut u32, String> {
        if slot >= self.slots || rows > self.max_rows {
            return Err("DeepSeek parity workspace slot or row count out of range".into());
        }
        // The entire slot is in bounds; all slots start on a u32 boundary.
        Ok(unsafe { self.digests.ptr.cast::<u32>().add(slot * self.max_rows * 2) })
    }

    /// Enqueue only the digest kernel, on the same stream as the tensor's
    /// producer. This may run during CUDA graph capture; compare after replay.
    ///
    /// # Safety
    /// For nonempty tensors, `src` must be a readable, aligned GPU allocation
    /// for the full contiguous `[rows, width]` tensor of `kind`. The allocation
    /// must stay valid through execution, including all replays when captured.
    /// The caller must order any writer of this tensor/slot and any reader of
    /// the digest using stream order or events.
    pub unsafe fn capture(
        &self,
        slot: usize,
        kind: ParityKind,
        src: *const c_void,
        rows: usize,
        width: usize,
        stream: CudaStream,
    ) -> Result<(), String> {
        let dst = self.slot_ptr(slot, rows)?;
        if rows == 0 {
            return Ok(());
        }
        let width = i32::try_from(width).map_err(|_| "DeepSeek parity tensor width out of range")?;
        if width == 0 {
            return Err("DeepSeek parity requires a nonzero tensor width".into());
        }
        Self::launch(src, dst, rows, width, kind, std::ptr::null(), stream)
    }

    /// Capture the exact packed sparse-MLA index rows used by a replay. The
    /// token count is fixed by the graph; its row width is in device metadata.
    pub unsafe fn capture_topk_meta(
        &self, slot: usize, src: *const c_void, rows: usize,
        ratio: usize, step_meta: *const i32, stream: CudaStream,
    ) -> Result<(), String> {
        Self::launch(src, self.slot_ptr(slot, rows)?, rows, ratio as i32, ParityKind::I32, step_meta, stream)
    }

    fn launch(
        src: *const c_void, dst: *mut u32, rows: usize, width: i32,
        kind: ParityKind, step_meta: *const i32, stream: CudaStream,
    ) -> Result<(), String> {
        let rc = unsafe { fuego_launch_ds_parity_digest(src, dst, rows as i32, width, kind as i32, step_meta, stream) };
        if rc != 0 {
            return Err(format!("DeepSeek parity digest launch failed (CUDA {rc})"));
        }
        Ok(())
    }

    /// Compare a completed digest (or synchronize its launch/replay stream).
    /// Call outside CUDA graph capture, with matching stage metadata, row
    /// count and order on all ranks. Select `tensor` from fixed stage names,
    /// not from tensor data. Rows are consecutive logical tokens beginning at
    /// `token_offset`.
    ///
    /// # Safety
    /// The live `stream` must order the corresponding capture or replay and
    /// all prior GPU readers of RDMA slots (or those readers must be complete).
    /// The checked slot must contain this stage's `rows` digests and must not
    /// be overwritten during readback. The RDMA group must be used exclusively
    /// until comparison returns.
    pub unsafe fn compare(
        &mut self,
        rdma: &mut RdmaGroup,
        slot: usize,
        layer: usize,
        token_offset: usize,
        tensor: &str,
        rows: usize,
        stream: CudaStream,
    ) -> Result<(), String> {
        let src = self.slot_ptr(slot, rows)?;
        if rows == 0 {
            return Ok(());
        }
        if rdma.world_size != RANKS {
            return Err("DeepSeek parity requires a four-rank RDMA group".into());
        }
        let chunk_rows = rdma.slot_capacity() / DIGEST_BYTES;
        if chunk_rows == 0 {
            return Err("DeepSeek parity RDMA slot cannot hold a digest".into());
        }
        let rc = unsafe { spark_cuda_stream_sync(stream) };
        if rc != 0 {
            return Err(format!("DeepSeek parity stream synchronization failed (CUDA {rc})"));
        }
        let rc = unsafe {
            spark_cuda_memcpy_d2h(self.host.as_mut_ptr().cast(), src.cast(), rows * DIGEST_BYTES)
        };
        if rc != 0 {
            return Err(format!("DeepSeek parity digest readback failed (CUDA {rc})"));
        }

        rdma.exchange_reuse_credits();
        for (chunk, local) in self.host[..rows].chunks(chunk_rows).enumerate() {
            // Allgather uses byte serialization, not floating-point operations.
            // Keep every bit even when the high word encodes a NaN or signed zero.
            self.wire.clear();
            self.wire.extend(local.iter().map(|&[lo, hi]| (lo, f32::from_bits(hi))));
            let gathered = rdma.allgather_topk_batch_f32(&self.wire, RDMA_SLOT);
            rdma.exchange_reuse_credits();
            if let Some(row) = first_mismatched_row(&gathered, local.len()) {
                let token = token_offset + chunk * chunk_rows + row;
                return Err(format!("DeepSeek parity mismatch: layer={layer} token={token} tensor={tensor}"));
            }
        }
        Ok(())
    }
}

fn first_mismatched_row(gathered: &[(u32, f32)], rows: usize) -> Option<usize> {
    // The returned data is rank-major. Visit rows first so the same earliest
    // token wins on every rank, regardless of which rank differs.
    (0..rows).find(|&row| {
        let (lo, hi) = gathered[row];
        (1..RANKS).any(|rank| {
            let (other_lo, other_hi) = gathered[rank * rows + row];
            lo != other_lo || hi.to_bits() != other_hi.to_bits()
        })
    })
}

#[cfg(test)]
#[test]
fn parity_first_mismatch_is_row_major_and_bitwise() {
    let rows = [(0x1234, f32::from_bits(0x7fc0_0001)), (7, 0.0), (9, 1.0)];
    let mut gathered = rows.repeat(RANKS);
    assert_eq!(first_mismatched_row(&gathered, rows.len()), None);

    // Rank 1 disagrees later in the low word; rank 3 disagrees earlier in
    // the high word. Float equality would miss the earlier signed-zero case.
    gathered[rows.len() + 2].0 ^= 1;
    gathered[3 * rows.len() + 1].1 = -0.0;
    assert_eq!(first_mismatched_row(&gathered, rows.len()), Some(1));

    gathered[2 * rows.len()].1 = f32::from_bits(0x7fc0_0002);
    assert_eq!(first_mismatched_row(&gathered, rows.len()), Some(0));
}
