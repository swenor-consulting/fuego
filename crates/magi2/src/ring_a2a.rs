//! Zero-Copy UMA GPU-Direct Bidirectional Dual-Rail 200 GbE RoCEv2 Ring All-to-All for 4-Ring Sparks!
//!
//! Registering `RdmaPeer`'s `tx_base`/`rx_base` via `spark_cuda_host_register` lets GB10's GPU
//! copy straight into/out of RDMA buffers at 273 GB/s UMA speed with ZERO CPU staging copies!

use crate::cuda_ffi::{cudaDeviceSynchronize, cudaMemcpy, cudaMemcpyAsync, CUDA_MEMCPY_D2D};
use fuego_kernels::spark_cuda_host_register;
use fuego_rdma::RdmaPeer;
use std::{ffi::c_void, ptr};

pub struct RingAllToAll {
    pub rank: usize,
    pub world_size: usize,
    pub cw: Option<RdmaPeer>,
    pub ccw: Option<RdmaPeer>,
    pub seq: u64,
}

impl RingAllToAll {
    pub fn single_rank() -> Self {
        Self {
            rank: 0,
            world_size: 1,
            cw: None,
            ccw: None,
            seq: 1,
        }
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
        Ok(Self {
            rank,
            world_size: 4,
            cw: Some(cw),
            ccw: Some(ccw),
            seq: 1,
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
        if self.world_size == 1 {
            let rc = unsafe { cudaMemcpy(dst_dev, src_dev, chunk_bytes, CUDA_MEMCPY_D2D) };
            if rc != 0 {
                return Err(format!("a2a w=1 copy failed rc={rc}"));
            }
            return Ok(());
        }
        assert_eq!(self.world_size, 4);
        let cw = self.cw.as_ref().unwrap();
        let ccw = self.ccw.as_ref().unwrap();

        let r = self.rank;
        let cw_r = (r + 1) % 4;
        let opp_r = (r + 2) % 4;
        let ccw_r = (r + 3) % 4;
        let max_slot = cw.max_payload.min(ccw.max_payload);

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

        let mut off = 0usize;
        while off < chunk_bytes {
            let len = (chunk_bytes - off).min(max_slot);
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
            let s1 = self.seq;
            self.seq += 1;
            cw.write_slot(0, len, s1);
            ccw.write_slot(0, len, s1);

            let s2 = self.seq;
            self.seq += 1;
            if half > 0 {
                cw.write_slot(1, half, s2);
            }
            if rest > 0 {
                ccw.write_slot(2, rest, s2);
            }

            // Wait Hop 1 and kick off async GPU-DMA from UMA RX slots into dst_dev while Hop 2a runs!
            cw.wait_slot(0, len, s1);
            ccw.wait_slot(0, len, s1);
            unsafe {
                assert_eq!(cudaMemcpyAsync(dst_ptr(cw_r, off), cw.rx_slot(0), len, CUDA_MEMCPY_D2D, ptr::null_mut()), 0);
                assert_eq!(cudaMemcpyAsync(dst_ptr(ccw_r, off), ccw.rx_slot(0), len, CUDA_MEMCPY_D2D, ptr::null_mut()), 0);
            }

            // Wait Hop 2a and zero-copy NIC-forward opposite halves to their destination!
            let s3 = self.seq;
            self.seq += 1;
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
            // Ensure all RX UMA copies from this slot chunk drain before the next chunk or All-to-All reuses rx_slots!
            unsafe {
                assert_eq!(cudaDeviceSynchronize(), 0);
            }
            off += len;
        }
        Ok(())
    }

    /// Host-slice All-to-All helper (used by `bench-ring` sanity test).
    pub fn all_to_all(&mut self, send_chunks: &[&[u8]], recv_chunks: &mut [&mut [u8]]) {
        assert_eq!(send_chunks.len(), self.world_size);
        assert_eq!(recv_chunks.len(), self.world_size);
        if self.world_size == 1 {
            recv_chunks[0].copy_from_slice(send_chunks[0]);
            return;
        }
        let cw = self.cw.as_ref().unwrap();
        let ccw = self.ccw.as_ref().unwrap();
        let r = self.rank;
        let cw_r = (r + 1) % 4;
        let opp_r = (r + 2) % 4;
        let ccw_r = (r + 3) % 4;
        let total = send_chunks[0].len();
        let max_slot = cw.max_payload.min(ccw.max_payload);
        recv_chunks[r].copy_from_slice(send_chunks[r]);
        let mut off = 0usize;
        while off < total {
            let len = (total - off).min(max_slot);
            let half = len / 2;
            let rest = len - half;
            let s1 = self.seq;
            self.seq += 1;
            unsafe {
                std::ptr::copy_nonoverlapping(send_chunks[cw_r].as_ptr().add(off), cw.tx_slot(0, len) as *mut u8, len);
                std::ptr::copy_nonoverlapping(send_chunks[ccw_r].as_ptr().add(off), ccw.tx_slot(0, len) as *mut u8, len);
            }
            cw.write_slot(0, len, s1);
            ccw.write_slot(0, len, s1);
            let s2 = self.seq;
            self.seq += 1;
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
            let s3 = self.seq;
            self.seq += 1;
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
            off += len;
        }
    }
}
