//! Zero-Copy UMA GPU-Direct Bidirectional Dual-Rail 200 GbE RoCEv2 Ring All-to-All for 4-Ring Sparks!
//!
//! Registering `RdmaPeer`'s `tx_base`/`rx_base` via `spark_cuda_host_register` lets GB10's GPU
//! copy straight into/out of RDMA buffers at 273 GB/s UMA speed with ZERO CPU staging copies!

use crate::cuda_ffi::{cudaDeviceSynchronize, cudaMemcpy, cudaMemcpyAsync, CUDA_MEMCPY_D2D};
use fuego_kernels::spark_cuda_host_register;
use fuego_rdma::{RdmaGroup, RdmaPeer, Topology};
use std::{ffi::c_void, ptr};

#[cfg(test)]
#[path = "ring_reuse_model.rs"]
mod ring_reuse_model;

const REUSE_ROUNDS: u8 = 2;

pub struct RingAllToAll {
    group: Option<RdmaGroup>,
}

fn exchange_chunks<const ROUNDS: u8>(
    group: &mut RdmaGroup,
    total: usize,
    mut transfer: impl FnMut(&mut RdmaGroup, usize, usize),
) {
    let max_slot = group.slot_capacity();
    let mut off = 0;
    while off < total {
        let len = (total - off).min(max_slot);
        transfer(group, off, len);

        // Round 1: the destination's credit proves its forward arrived on both
        // rails, so our forwarding NIC has finished reading the input RX slot.
        // Round 2: relay that completion to the upstream producer, which is on
        // our other edge and could not see the destination's first credit.
        for _ in 0..ROUNDS {
            group.exchange_reuse_credits();
        }

        off += len;
    }
}

impl RingAllToAll {
    pub fn single_rank() -> Self {
        Self { group: None }
    }

    pub fn new_ring4(rank: usize, cw: RdmaPeer, ccw: RdmaPeer) -> Result<Self, String> {
        cw.register_fwd(&ccw)?;
        ccw.register_fwd(&cw)?;
        for peer in [&cw, &ccw] {
            let (tx_p, bytes) = peer.tx_base();
            let (rx_p, _) = peer.rx_base();
            let rc1 = unsafe { spark_cuda_host_register(tx_p, bytes) };
            let rc2 = unsafe { spark_cuda_host_register(rx_p, bytes) };
            if rc1 != 0 || rc2 != 0 {
                return Err(format!("spark_cuda_host_register failed rc1={rc1} rc2={rc2}"));
            }
        }
        let mut peers = vec![None, None, None, None];
        peers[(rank + 1) % 4] = Some(cw);
        peers[(rank + 3) % 4] = Some(ccw);
        Ok(Self {
            group: Some(RdmaGroup::new(rank, 4, Topology::DirectRing, peers)),
        })
    }

    /// Zero-copy UMA GPU-direct All-to-All:
    ///   `src_dev` holds `[world_size, chunk_bytes]` contiguous on GPU (chunk `dst` is destined for rank `dst`).
    ///   `dst_dev` receives `[world_size, chunk_bytes]` contiguous on GPU (chunk `src` arrived from rank `src`).
    pub fn all_to_all_dev(
        &mut self,
        src_dev: *const c_void,
        dst_dev: *mut c_void,
        chunk_bytes: usize,
    ) -> Result<(), String> {
        self.device_exchange::<REUSE_ROUNDS>(src_dev, dst_dev, chunk_bytes, || {})
    }

    /// Synthetic benchmark only. Every rank must select the same credit mode.
    /// Without credits this deliberately replays the old racy exchange and may
    /// corrupt the destination; never use it for inference.
    #[doc(hidden)]
    pub fn probe_device_exchange(
        &mut self,
        src_dev: *const c_void,
        dst_dev: *mut c_void,
        chunk_bytes: usize,
        credits: bool,
        before_first_direct_copy: impl FnOnce(),
    ) -> Result<(), String> {
        if credits {
            self.device_exchange::<REUSE_ROUNDS>(src_dev, dst_dev, chunk_bytes, before_first_direct_copy)
        } else {
            self.device_exchange::<0>(src_dev, dst_dev, chunk_bytes, before_first_direct_copy)
        }
    }

    fn device_exchange<const ROUNDS: u8>(
        &mut self,
        src_dev: *const c_void,
        dst_dev: *mut c_void,
        chunk_bytes: usize,
        before_first_direct_copy: impl FnOnce(),
    ) -> Result<(), String> {
        let Some(group) = &mut self.group else {
            let rc = unsafe { cudaMemcpy(dst_dev, src_dev, chunk_bytes, CUDA_MEMCPY_D2D) };
            if rc != 0 {
                return Err(format!("a2a w=1 copy failed rc={rc}"));
            }
            return Ok(());
        };

        let r = group.rank;
        let cw_r = (r + 1) % 4;
        let opp_r = (r + 2) % 4;
        let ccw_r = (r + 3) % 4;

        let src_ptr = |dst_r: usize, off: usize| -> *const c_void {
            unsafe { (src_dev as *const u8).add(dst_r * chunk_bytes + off).cast() }
        };
        let dst_ptr = |src_r: usize, off: usize| -> *mut c_void {
            unsafe { (dst_dev as *mut u8).add(src_r * chunk_bytes + off).cast() }
        };

        // Local chunk: async GPU D2D copy (batched with first TX slot copies before 1 sync!)
        unsafe {
            assert_eq!(cudaMemcpyAsync(dst_ptr(r, 0), src_ptr(r, 0), chunk_bytes, CUDA_MEMCPY_D2D, ptr::null_mut()), 0);
        }

        let mut before_first_direct_copy = Some(before_first_direct_copy);
        exchange_chunks::<ROUNDS>(group, chunk_bytes, |group, off, len| {
            let cw = group.peers[cw_r].as_ref().unwrap();
            let ccw = group.peers[ccw_r].as_ref().unwrap();
            let half = len / 2;
            let rest = len - half;

            // Async GPU DMA into UMA-registered RDMA TX slots (273 GB/s, batched into ONE sync!)
            unsafe {
                assert_eq!(cudaMemcpyAsync(cw.tx_slot(0, len), src_ptr(cw_r, off), len, CUDA_MEMCPY_D2D, ptr::null_mut()), 0);
                assert_eq!(cudaMemcpyAsync(ccw.tx_slot(0, len), src_ptr(ccw_r, off), len, CUDA_MEMCPY_D2D, ptr::null_mut()), 0);
                if half > 0 {
                    assert_eq!(cudaMemcpyAsync(cw.tx_slot(1, half), src_ptr(opp_r, off), half, CUDA_MEMCPY_D2D, ptr::null_mut()), 0);
                }
                if rest > 0 {
                    assert_eq!(cudaMemcpyAsync(ccw.tx_slot(2, rest), src_ptr(opp_r, off + half), rest, CUDA_MEMCPY_D2D, ptr::null_mut()), 0);
                }
                assert_eq!(cudaDeviceSynchronize(), 0);
            }

            // Fire Hop 1 (CW + CCW neighbors) and Hop 2a (opposite halves split 50/50 CW+CCW) simultaneously!
            let s1 = group.seq;
            group.seq += 1;
            cw.write_slot(0, len, s1);
            ccw.write_slot(0, len, s1);

            let s2 = group.seq;
            group.seq += 1;
            if half > 0 {
                cw.write_slot(1, half, s2);
            }
            if rest > 0 {
                ccw.write_slot(2, rest, s2);
            }

            // Wait Hop 1 and kick off async GPU-DMA from UMA RX slots into dst_dev while Hop 2a runs!
            cw.wait_slot(0, len, s1);
            ccw.wait_slot(0, len, s1);
            // The probe can queue a stream delay here, without blocking the CPU
            // from posting the forwards. Normal inference has no hook work.
            if let Some(hook) = before_first_direct_copy.take() {
                hook();
            }
            unsafe {
                assert_eq!(cudaMemcpyAsync(dst_ptr(cw_r, off), cw.rx_slot(0), len, CUDA_MEMCPY_D2D, ptr::null_mut()), 0);
                assert_eq!(cudaMemcpyAsync(dst_ptr(ccw_r, off), ccw.rx_slot(0), len, CUDA_MEMCPY_D2D, ptr::null_mut()), 0);
            }

            // Wait Hop 2a and zero-copy NIC-forward opposite halves to their destination!
            let s3 = group.seq;
            group.seq += 1;
            if half > 0 {
                ccw.wait_slot(1, half, s2);
                cw.write_slot_from_rx(3, ccw, 1, half, s3);
            }
            if rest > 0 {
                cw.wait_slot(2, rest, s2);
                ccw.write_slot_from_rx(4, cw, 2, rest, s3);
            }

            if half > 0 {
                ccw.wait_slot(3, half, s3);
                unsafe {
                    assert_eq!(cudaMemcpyAsync(dst_ptr(opp_r, off), ccw.rx_slot(3), half, CUDA_MEMCPY_D2D, ptr::null_mut()), 0);
                }
            }
            if rest > 0 {
                cw.wait_slot(4, rest, s3);
                unsafe {
                    assert_eq!(cudaMemcpyAsync(dst_ptr(opp_r, off + half), cw.rx_slot(4), rest, CUDA_MEMCPY_D2D, ptr::null_mut()), 0);
                }
            }
            // Our credit confirms that both the incoming forwards and GPU reads are done.
            unsafe {
                assert_eq!(cudaDeviceSynchronize(), 0);
            }
        });
        Ok(())
    }

    /// Host-slice All-to-All helper (used by `bench-ring` sanity test).
    pub fn all_to_all(&mut self, send_chunks: &[&[u8]], recv_chunks: &mut [&mut [u8]]) {
        let world_size = self.group.as_ref().map_or(1, |group| group.world_size);
        assert_eq!(send_chunks.len(), world_size);
        assert_eq!(recv_chunks.len(), world_size);
        let Some(group) = &mut self.group else {
            recv_chunks[0].copy_from_slice(send_chunks[0]);
            return;
        };
        let r = group.rank;
        let cw_r = (r + 1) % 4;
        let opp_r = (r + 2) % 4;
        let ccw_r = (r + 3) % 4;
        let total = send_chunks[0].len();
        recv_chunks[r].copy_from_slice(send_chunks[r]);
        exchange_chunks::<REUSE_ROUNDS>(group, total, |group, off, len| {
            let cw = group.peers[cw_r].as_ref().unwrap();
            let ccw = group.peers[ccw_r].as_ref().unwrap();
            let half = len / 2;
            let rest = len - half;
            let s1 = group.seq;
            group.seq += 1;
            unsafe {
                std::ptr::copy_nonoverlapping(send_chunks[cw_r].as_ptr().add(off), cw.tx_slot(0, len) as *mut u8, len);
                std::ptr::copy_nonoverlapping(send_chunks[ccw_r].as_ptr().add(off), ccw.tx_slot(0, len) as *mut u8, len);
            }
            cw.write_slot(0, len, s1);
            ccw.write_slot(0, len, s1);
            let s2 = group.seq;
            group.seq += 1;
            if half > 0 {
                unsafe { std::ptr::copy_nonoverlapping(send_chunks[opp_r].as_ptr().add(off), cw.tx_slot(1, half) as *mut u8, half); }
                cw.write_slot(1, half, s2);
            }
            if rest > 0 {
                unsafe { std::ptr::copy_nonoverlapping(send_chunks[opp_r].as_ptr().add(off + half), ccw.tx_slot(2, rest) as *mut u8, rest); }
                ccw.write_slot(2, rest, s2);
            }
            cw.wait_slot(0, len, s1);
            ccw.wait_slot(0, len, s1);
            unsafe {
                std::ptr::copy_nonoverlapping(cw.rx_slot(0) as *const u8, recv_chunks[cw_r].as_mut_ptr().add(off), len);
                std::ptr::copy_nonoverlapping(ccw.rx_slot(0) as *const u8, recv_chunks[ccw_r].as_mut_ptr().add(off), len);
            }
            let s3 = group.seq;
            group.seq += 1;
            if half > 0 {
                ccw.wait_slot(1, half, s2);
                cw.write_slot_from_rx(3, ccw, 1, half, s3);
            }
            if rest > 0 {
                cw.wait_slot(2, rest, s2);
                ccw.write_slot_from_rx(4, cw, 2, rest, s3);
            }
            if half > 0 {
                ccw.wait_slot(3, half, s3);
                unsafe { std::ptr::copy_nonoverlapping(ccw.rx_slot(3) as *const u8, recv_chunks[opp_r].as_mut_ptr().add(off), half); }
            }
            if rest > 0 {
                cw.wait_slot(4, rest, s3);
                unsafe { std::ptr::copy_nonoverlapping(cw.rx_slot(4) as *const u8, recv_chunks[opp_r].as_mut_ptr().add(off + half), rest); }
            }
        });
    }
}
