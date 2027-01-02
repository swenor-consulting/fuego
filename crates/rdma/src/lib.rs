//! One-sided libibverbs RoCEv2 dual-rail transport + multi-rank (TP1/TP2/TP3/TP4)
//! Switch 1-Hop Direct, Recursive Doubling, and Star/Ring collectives.
//! Supports zero-copy UMA GPU registration on NVIDIA GB10 (DGX Spark).

use std::ffi::{c_char, c_void, CString};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topology {
    Switch,
    DirectRing,
    K4Mesh,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectiveAlgo {
    SwitchOneHopDirect,
    SwitchRecursiveDoubling,
    RingTwoHopBidir,
    RingBandwidthOptimal,
}

/// Select the fastest collective algorithm for a given topology, world size, and tensor byte size.
pub fn select_allreduce_algo(
    topo: Topology,
    world_size: usize,
    bytes: usize,
    optimize_p99: bool,
) -> CollectiveAlgo {
    match topo {
        Topology::Switch | Topology::K4Mesh => {
            if bytes <= 45 * 1024 {
                CollectiveAlgo::SwitchOneHopDirect
            } else if bytes <= 120 * 1024 || (optimize_p99 && bytes <= 192 * 1024) {
                if optimize_p99 && world_size <= 4 {
                    CollectiveAlgo::SwitchOneHopDirect
                } else {
                    CollectiveAlgo::SwitchRecursiveDoubling
                }
            } else {
                CollectiveAlgo::RingBandwidthOptimal
            }
        }
        Topology::DirectRing => {
            if world_size == 4 && bytes <= 24 * 1024 {
                CollectiveAlgo::RingTwoHopBidir
            } else {
                CollectiveAlgo::RingBandwidthOptimal
            }
        }
    }
}

#[repr(C)]
pub struct SparkRdmaPeerRaw {
    _private: [u8; 0],
}

extern "C" {
    fn fuego_rdma_peer_connect(
        is_server: i32,
        addr_ip: *const c_char,
        port: i32,
        n_rails: i32,
        dev0: *const c_char,
        gid0: i32,
        dev1: *const c_char,
        gid1: i32,
        max_payload_bytes: usize,
    ) -> *mut SparkRdmaPeerRaw;
    fn fuego_rdma_peer_tx_base(p: *mut SparkRdmaPeerRaw) -> *mut c_void;
    fn fuego_rdma_peer_rx_base(p: *mut SparkRdmaPeerRaw) -> *mut c_void;
    fn fuego_rdma_peer_total_bytes(p: *mut SparkRdmaPeerRaw) -> usize;
    fn fuego_rdma_peer_tx_slot(p: *mut SparkRdmaPeerRaw, slot: i32) -> *mut c_void;
    fn fuego_rdma_peer_rx_slot(p: *mut SparkRdmaPeerRaw, slot: i32) -> *mut c_void;
    fn fuego_rdma_peer_write(p: *mut SparkRdmaPeerRaw, slot: i32, payload_bytes: usize, seq: u64) -> i32;
    fn fuego_rdma_peer_write_sub(p: *mut SparkRdmaPeerRaw, slot: i32, offset: usize, len: usize, seq: u64) -> i32;
    fn fuego_rdma_peer_register_fwd(dst: *mut SparkRdmaPeerRaw, src: *mut SparkRdmaPeerRaw) -> i32;
    fn fuego_rdma_peer_write_fwd(
        dst: *mut SparkRdmaPeerRaw, dst_slot: i32,
        src: *mut SparkRdmaPeerRaw, src_slot: i32,
        payload_bytes: usize, seq: u64,
    ) -> i32;
    fn fuego_rdma_peer_wait(p: *mut SparkRdmaPeerRaw, slot: i32, payload_bytes: usize, seq: u64);
    fn fuego_rdma_peer_signal_reuse(p: *mut SparkRdmaPeerRaw, seq: u64) -> i32;
    fn fuego_rdma_peer_wait_reuse(p: *mut SparkRdmaPeerRaw, seq: u64);
    fn fuego_rdma_peer_poll(p: *mut SparkRdmaPeerRaw, slot: i32, expect_striped: i32, seq: u64) -> i32;
    fn fuego_rdma_peer_destroy(p: *mut SparkRdmaPeerRaw);
}

/// Owned dual-rail (up to 196 Gbps) one-sided RoCEv2 RDMA peer link.
pub struct RdmaPeer {
    raw: *mut SparkRdmaPeerRaw,
    pub seq: u64,
    pub max_payload: usize,
    mailbox: Option<(usize, u64)>,
}

unsafe impl Send for RdmaPeer {}
unsafe impl Sync for RdmaPeer {}

impl RdmaPeer {
    pub fn connect(
        is_server: bool,
        addr_ip: &str,
        port: u16,
        dev0: &str,
        gid0: i32,
        dev1: Option<(&str, i32)>,
        max_payload_bytes: usize,
    ) -> Result<Self, String> {
        let c_ip = CString::new(addr_ip).map_err(|e| e.to_string())?;
        let c_d0 = CString::new(dev0).map_err(|e| e.to_string())?;
        let (n_rails, c_d1, g1) = match dev1 {
            Some((d, g)) => (2, CString::new(d).map_err(|e| e.to_string())?, g),
            None => (1, CString::new("").unwrap(), 0),
        };
        let raw = unsafe {
            fuego_rdma_peer_connect(
                if is_server { 1 } else { 0 },
                c_ip.as_ptr(),
                port as i32,
                n_rails,
                c_d0.as_ptr(),
                gid0,
                c_d1.as_ptr(),
                g1,
                max_payload_bytes,
            )
        };
        if raw.is_null() {
            let side = if is_server { "server" } else { "client" };
            let rails = if dev1.is_some() { 2 } else { 1 };
            let gid1 = dev1.map_or(0, |(_, gid)| gid);
            return Err(format!(
                "RDMA peer connect failed ({side}, port={port}, rails={rails}, gid0={gid0}, gid1={gid1}; address and device names not shown)"
            ));
        }
        Ok(Self {
            raw,
            seq: 1,
            max_payload: max_payload_bytes,
            mailbox: None,
        })
    }

    pub fn tx_base(&self) -> (*mut c_void, usize) {
        unsafe { (fuego_rdma_peer_tx_base(self.raw), fuego_rdma_peer_total_bytes(self.raw)) }
    }

    pub fn rx_base(&self) -> (*mut c_void, usize) {
        unsafe { (fuego_rdma_peer_rx_base(self.raw), fuego_rdma_peer_total_bytes(self.raw)) }
    }

    #[inline]
    fn check_slot_payload(&self, slot: usize, offset: usize, bytes: usize) {
        assert!(
            offset <= self.max_payload && bytes <= self.max_payload - offset,
            "RDMA slot {slot}: {bytes} bytes at offset {offset} exceed {}-byte payload capacity",
            self.max_payload,
        );
    }

    /// Check capacity before handing a CPU or GPU producer its destination.
    #[inline]
    pub fn tx_slot(&self, slot: usize, bytes: usize) -> *mut c_void {
        self.check_slot_payload(slot, 0, bytes);
        unsafe { fuego_rdma_peer_tx_slot(self.raw, slot as i32) }
    }

    #[inline]
    pub fn rx_slot(&self, slot: usize) -> *mut c_void {
        unsafe { fuego_rdma_peer_rx_slot(self.raw, slot as i32) }
    }

    #[inline]
    pub fn exchange_slot(&mut self, slot: usize, payload_bytes: usize) {
        let s = self.seq;
        self.seq += 1;
        self.write_slot(slot, payload_bytes, s);
        self.wait_slot(slot, payload_bytes, s);
    }

    /// Send through a dedicated mailbox. The peer must publish the same sequence
    /// as a flag-only reverse write, after observing arrival and copying the payload.
    /// Wait before granting TX access, not after posting a command.
    pub fn write_mailbox(
        &mut self,
        slot: usize,
        bytes: usize,
        seq: u64,
        deadline: Instant,
        fill: impl FnOnce(*mut c_void),
    ) -> Result<(), u64> {
        if let Some((previous_slot, pending)) = self
            .mailbox
            .filter(|&(slot, seq)| !self.poll_slot(slot, false, seq))
        {
            let spin_until = (Instant::now() + Duration::from_micros(50)).min(deadline);
            loop {
                let now = Instant::now();
                if now >= deadline {
                    return Err(pending);
                }
                if now < spin_until {
                    std::hint::spin_loop();
                } else {
                    std::thread::sleep(Duration::from_micros(100).min(deadline - now));
                }
                if self.poll_slot(previous_slot, false, pending) {
                    break;
                }
            }
        }
        fill(self.tx_slot(slot, bytes));
        self.write_slot(slot, bytes, seq);
        self.mailbox = Some((slot, seq));
        Ok(())
    }

    /// Release slots in a two-rank exchange after the local payload reads finish.
    pub fn exchange_reuse_credits(&mut self) {
        let seq = self.seq;
        self.seq += 1;
        self.signal_reuse(seq);
        self.wait_reuse(seq);
    }

    fn signal_reuse(&self, seq: u64) {
        let rc = unsafe { fuego_rdma_peer_signal_reuse(self.raw, seq) };
        assert_eq!(rc, 0, "RDMA slot reuse signal failed rc={rc}");
    }

    fn wait_reuse(&self, seq: u64) {
        unsafe { fuego_rdma_peer_wait_reuse(self.raw, seq) };
    }

    #[inline]
    pub fn write_slot(&self, slot: usize, payload_bytes: usize, seq: u64) {
        self.check_slot_payload(slot, 0, payload_bytes);
        let rc = unsafe { fuego_rdma_peer_write(self.raw, slot as i32, payload_bytes, seq) };
        assert_eq!(rc, 0, "RDMA write failed rc={}", rc);
    }

    #[inline]
    pub fn write_slot_sub(&self, slot: usize, offset: usize, len: usize, seq: u64) {
        self.check_slot_payload(slot, offset, len);
        let rc = unsafe { fuego_rdma_peer_write_sub(self.raw, slot as i32, offset, len, seq) };
        assert_eq!(rc, 0, "RDMA write_sub failed rc={}", rc);
    }

    pub fn register_fwd(&self, src: &RdmaPeer) -> Result<(), String> {
        let rc = unsafe { fuego_rdma_peer_register_fwd(self.raw, src.raw) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("fuego_rdma_peer_register_fwd failed rc={}", rc))
        }
    }

    #[inline]
    pub fn write_slot_from_rx(&self, dst_slot: usize, src: &RdmaPeer, src_slot: usize, payload_bytes: usize, seq: u64) {
        self.check_slot_payload(dst_slot, 0, payload_bytes);
        src.check_slot_payload(src_slot, 0, payload_bytes);
        let rc = unsafe {
            fuego_rdma_peer_write_fwd(self.raw, dst_slot as i32, src.raw, src_slot as i32, payload_bytes, seq)
        };
        assert_eq!(rc, 0, "RDMA write_fwd failed rc={}", rc);
    }

    #[inline]
    pub fn wait_slot(&self, slot: usize, payload_bytes: usize, seq: u64) {
        self.check_slot_payload(slot, 0, payload_bytes);
        unsafe { fuego_rdma_peer_wait(self.raw, slot as i32, payload_bytes, seq) };
    }

    #[inline]
    pub fn poll_slot(&self, slot: usize, expect_striped: bool, seq: u64) -> bool {
        unsafe { fuego_rdma_peer_poll(self.raw, slot as i32, if expect_striped { 1 } else { 0 }, seq) != 0 }
    }
}

#[cfg(test)]
mod slot_tests {
    use super::RdmaPeer;
    use std::{panic::catch_unwind, ptr::null_mut};

    #[test]
    fn rejects_payloads_outside_the_slot_before_touching_transport() {
        let peer = RdmaPeer { raw: null_mut(), seq: 1, max_payload: 64, mailbox: None };
        peer.check_slot_payload(0, 0, 64);
        peer.check_slot_payload(0, 63, 1);
        assert!(catch_unwind(|| peer.tx_slot(0, 65)).is_err());
        assert!(catch_unwind(|| peer.write_slot(0, 65, 1)).is_err());
        assert!(catch_unwind(|| peer.wait_slot(0, 65, 1)).is_err());
        assert!(catch_unwind(|| peer.write_slot_sub(0, 63, 2, 1)).is_err());
        assert!(catch_unwind(|| peer.write_slot_sub(0, usize::MAX, 2, 1)).is_err());
    }
}

impl Drop for RdmaPeer {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { fuego_rdma_peer_destroy(self.raw) };
        }
    }
}

/// Multi-rank RDMA collective group (world_size = 2, 3, or 4) supporting:
/// - Full-mesh Switch 1-Hop Direct AllReduce (CRS812 switch, world_size = 2..4)
/// - Power-of-2 Recursive Doubling AllReduce (CRS812 switch, world_size = 4, 45..120 KB)
/// - Hub/Star 2-Step AllReduce (for 3-node daisy-chain topologies like rank1 <-> rank0 <-> rank2!)
pub struct RdmaGroup {
    pub rank: usize,
    pub world_size: usize,
    pub topo: Topology,
    /// `peers[r]` holds the RdmaPeer link to rank `r` (None for `r == rank` or non-adjacent in hub mode).
    pub peers: Vec<Option<RdmaPeer>>,
    pub seq: u64,
}

// The runner-up belongs either to the winning shard or is the best of another shard.
fn merge_argmax_scores(a: (u32, f32, f32), b: (u32, f32, f32)) -> (u32, f32, f32) {
    if b.1 > a.1 || (b.1 == a.1 && b.0 < a.0) {
        (b.0, b.1, b.2.max(a.1))
    } else {
        (a.0, a.1, a.2.max(b.1))
    }
}

#[cfg(test)]
#[test]
fn argmax_margin_uses_competitors_on_or_off_the_winning_shard() {
    let winner = (20, 7.0, 5.0);
    assert_eq!(merge_argmax_scores((10, 4.0, 3.0), winner), winner);
    assert_eq!(merge_argmax_scores(winner, (10, 6.0, 4.0)), (20, 7.0, 6.0));
    assert_eq!(merge_argmax_scores(winner, (10, 7.0, 6.0)), (10, 7.0, 7.0));
}

#[inline]
fn bf16_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

fn add_bf16_slice(dst: &mut [u16], src: &[u16]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f32_to_bf16(bf16_to_f32(*d) + bf16_to_f32(s));
    }
}

impl RdmaGroup {
    pub fn new(rank: usize, world_size: usize, topo: Topology, peers: Vec<Option<RdmaPeer>>) -> Self {
        assert_eq!(peers.len(), world_size);
        Self {
            rank,
            world_size,
            topo,
            peers,
            seq: 1,
        }
    }

    /// Groups are connected with the same payload capacity on every link and rank.
    pub fn slot_capacity(&self) -> usize {
        self.peers.iter().flatten().map(|p| p.max_payload).min().expect("RDMA group has no peers")
    }

    /// Execute in-place BF16 AllReduce across all ranks using topology-aware algorithm selection:
    /// - Switch 1-Hop Direct: simultaneous fan-out to all `world_size - 1` peers + local sum.
    /// - Switch Recursive Doubling (world_size == 4, >45 KB): 2-stage exchange (`rank^1`, then `rank^2`).
    /// - DirectRing (world_size == 4): true Bidirectional 2-Hop Ring AllReduce using only left/right
    ///   neighbors (`(rank+3)%4` and `(rank+1)%4`) -- 2 hops total instead of 3!
    /// - Hub/Star (world_size == 3 daisy-chain): leaves push to hub (rank 0), hub reduces & fans out.
    pub fn allreduce_bf16(&mut self, buf: &mut [u16], slot: usize) {
        let bytes = buf.len() * 2;
        let force_1hop = std::env::var("FUEGO_RDMA_ALGO").ok().as_deref() == Some("1hop");
        let use_bidir_2hop = self.world_size == 4 && (self.topo == Topology::DirectRing || !force_1hop);

        if use_bidir_2hop {
            let left = (self.rank + 3) % 4;
            let right = (self.rank + 1) % 4;
            if self.peers[left].is_some() && self.peers[right].is_some() {
                let p_left = self.peers[left].as_ref().unwrap();
                let p_right = self.peers[right].as_ref().unwrap();
                let slot2 = (slot + 1) & 7;

                // Hop 1: simultaneously send our local slice to BOTH left and right neighbors!
                let s1 = self.seq;
                self.seq += 1;
                unsafe {
                    std::ptr::copy_nonoverlapping(buf.as_ptr() as *const u8, p_left.tx_slot(slot, bytes) as *mut u8, bytes);
                    std::ptr::copy_nonoverlapping(buf.as_ptr() as *const u8, p_right.tx_slot(slot, bytes) as *mut u8, bytes);
                }
                p_left.write_slot(slot, bytes, s1);
                p_right.write_slot(slot, bytes, s1);
                p_left.wait_slot(slot, bytes, s1);
                p_right.wait_slot(slot, bytes, s1);

                // Hop 2: forward rx_left (= A_{r-1}) to right on slot2 so right gets A_{right-2} (its opposite rank)!
                let s2 = self.seq;
                self.seq += 1;
                unsafe {
                    std::ptr::copy_nonoverlapping(p_left.rx_slot(slot) as *const u8, p_right.tx_slot(slot2, bytes) as *mut u8, bytes);
                }
                p_right.write_slot(slot2, bytes, s2);

                // Overlap local sum of Hop 1 payloads while Hop 2 is in flight!
                let rx_l1 = unsafe { std::slice::from_raw_parts(p_left.rx_slot(slot) as *const u16, buf.len()) };
                let rx_r1 = unsafe { std::slice::from_raw_parts(p_right.rx_slot(slot) as *const u16, buf.len()) };
                add_bf16_slice(buf, rx_l1);
                add_bf16_slice(buf, rx_r1);

                // Receive opposite rank's data (A_{r-2}) from left on slot2 and add!
                p_left.wait_slot(slot2, bytes, s2);
                let rx_opp = unsafe { std::slice::from_raw_parts(p_left.rx_slot(slot2) as *const u16, buf.len()) };
                add_bf16_slice(buf, rx_opp);
                return;
            }
        }

        let use_hub = self.topo == Topology::DirectRing && self.world_size >= 3;

        if use_hub {
            // Hub-and-spoke (rank 0 is hub) 2-step exact AllReduce for non-switched 3-node fabrics
            let s = self.seq;
            self.seq += 1;
            if self.rank == 0 {
                // Wait for all spokes to write their partials, sum into `buf`, then broadcast back!
                for r in 1..self.world_size {
                    let p = self.peers[r].as_ref().unwrap();
                    p.wait_slot(slot, bytes, s);
                    let rx = unsafe { std::slice::from_raw_parts(p.rx_slot(slot) as *const u16, buf.len()) };
                    add_bf16_slice(buf, rx);
                }
                for r in 1..self.world_size {
                    let p = self.peers[r].as_ref().unwrap();
                    unsafe {
                        std::ptr::copy_nonoverlapping(buf.as_ptr() as *const u8, p.tx_slot(slot, bytes) as *mut u8, bytes);
                    }
                    p.write_slot(slot, bytes, s);
                }
            } else {
                // Spoke sends partial to hub (rank 0), then waits for reduced sum back
                let p = self.peers[0].as_ref().unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(buf.as_ptr() as *const u8, p.tx_slot(slot, bytes) as *mut u8, bytes);
                }
                p.write_slot(slot, bytes, s);
                p.wait_slot(slot, bytes, s);
                unsafe {
                    std::ptr::copy_nonoverlapping(p.rx_slot(slot) as *const u8, buf.as_mut_ptr() as *mut u8, bytes);
                }
            }
            return;
        }

        let algo = select_allreduce_algo(self.topo, self.world_size, bytes, false);
        if self.world_size == 4 && algo == CollectiveAlgo::SwitchRecursiveDoubling {
            // 2-stage Recursive Doubling: step 0 exchanges with rank^1, step 1 exchanges with rank^2
            for step in 0..2 {
                let partner = self.rank ^ (1 << step);
                let s = self.seq;
                self.seq += 1;
                let p = self.peers[partner].as_ref().unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(buf.as_ptr() as *const u8, p.tx_slot(slot, bytes) as *mut u8, bytes);
                }
                p.write_slot(slot, bytes, s);
                p.wait_slot(slot, bytes, s);
                let rx = unsafe { std::slice::from_raw_parts(p.rx_slot(slot) as *const u16, buf.len()) };
                add_bf16_slice(buf, rx);
            }
        } else {
            // Switch 1-Hop Direct (optimal for <=45 KB and all p99-sensitive collectives on CRS812!)
            let s = self.seq;
            self.seq += 1;
            for r in 0..self.world_size {
                if r == self.rank {
                    continue;
                }
                let p = self.peers[r].as_ref().unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(buf.as_ptr() as *const u8, p.tx_slot(slot, bytes) as *mut u8, bytes);
                }
                p.write_slot(slot, bytes, s);
            }
            for r in 0..self.world_size {
                if r == self.rank {
                    continue;
                }
                let p = self.peers[r].as_ref().unwrap();
                p.wait_slot(slot, bytes, s);
                let rx = unsafe { std::slice::from_raw_parts(p.rx_slot(slot) as *const u16, buf.len()) };
                add_bf16_slice(buf, rx);
            }
        }
    }

    /// Exact global `(best_id, best_val)` argmax across all ranks (for vocab-sharded `lm_head` & Markov head).
    /// Works identically on Switch (1-Hop Direct) and 4-node DirectRing (2-Hop Bidir)!
    pub fn allreduce_argmax_f32(&mut self, local_id: u32, local_val: f32, slot: usize) -> (u32, f32) {
        let mut best = (local_id, local_val);
        let merge = |a: (u32, f32), b: (u32, f32)| -> (u32, f32) {
            if b.1 > a.1 || (b.1 == a.1 && b.0 < a.0) { b } else { a }
        };
        let pack = |pair: (u32, f32)| -> [u8; 8] {
            let mut b = [0u8; 8];
            b[0..4].copy_from_slice(&pair.0.to_le_bytes());
            b[4..8].copy_from_slice(&pair.1.to_le_bytes());
            b
        };
        let unpack = |ptr: *const c_void| -> (u32, f32) {
            let mut b = [0u8; 8];
            unsafe { std::ptr::copy_nonoverlapping(ptr as *const u8, b.as_mut_ptr(), 8) };
            (
                u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            )
        };

        if self.topo == Topology::DirectRing && self.world_size == 4 {
            let left = (self.rank + 3) % 4;
            let right = (self.rank + 1) % 4;
            if self.peers[left].is_some() && self.peers[right].is_some() {
                let pl = self.peers[left].as_ref().unwrap();
                let pr = self.peers[right].as_ref().unwrap();
                let slot2 = (slot + 1) & 7;
                let s1 = self.seq;
                self.seq += 1;
                let raw = pack(best);
                unsafe {
                    std::ptr::copy_nonoverlapping(raw.as_ptr(), pl.tx_slot(slot, 8) as *mut u8, 8);
                    std::ptr::copy_nonoverlapping(raw.as_ptr(), pr.tx_slot(slot, 8) as *mut u8, 8);
                }
                pl.write_slot(slot, 8, s1);
                pr.write_slot(slot, 8, s1);
                pl.wait_slot(slot, 8, s1);
                pr.wait_slot(slot, 8, s1);
                let l_val = unpack(pl.rx_slot(slot));
                let r_val = unpack(pr.rx_slot(slot));
                let s2 = self.seq;
                self.seq += 1;
                let fwd = pack(l_val);
                unsafe { std::ptr::copy_nonoverlapping(fwd.as_ptr(), pr.tx_slot(slot2, 8) as *mut u8, 8) };
                pr.write_slot(slot2, 8, s2);
                best = merge(best, l_val);
                best = merge(best, r_val);
                pl.wait_slot(slot2, 8, s2);
                best = merge(best, unpack(pl.rx_slot(slot2)));
                return best;
            }
        }

        // Switch 1-Hop Direct (or 2-rank direct)
        let s = self.seq;
        self.seq += 1;
        let raw = pack(best);
        for r in 0..self.world_size {
            if r == self.rank { continue; }
            let p = self.peers[r].as_ref().unwrap();
            unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), p.tx_slot(slot, 8) as *mut u8, 8) };
            p.write_slot(slot, 8, s);
        }
        for r in 0..self.world_size {
            if r == self.rank { continue; }
            let p = self.peers[r].as_ref().unwrap();
            p.wait_slot(slot, 8, s);
            best = merge(best, unpack(p.rx_slot(slot)));
        }
        best
    }

    /// Global argmax and runner-up margin across disjoint vocabulary shards.
    pub fn allreduce_argmax_margin_f32(
        &mut self, local_id: u32, local_best: f32, local_second: f32, slot: usize,
    ) -> (u32, f32) {
        const BYTES: usize = 12;
        let mut best = (local_id, local_best, local_second);
        let pack = |(id, first, second): (u32, f32, f32)| -> [u8; BYTES] {
            let mut raw = [0; BYTES];
            raw[..4].copy_from_slice(&id.to_le_bytes());
            raw[4..8].copy_from_slice(&first.to_le_bytes());
            raw[8..].copy_from_slice(&second.to_le_bytes());
            raw
        };
        let unpack = |ptr: *const c_void| -> (u32, f32, f32) {
            let mut raw = [0; BYTES];
            unsafe { std::ptr::copy_nonoverlapping(ptr as *const u8, raw.as_mut_ptr(), BYTES) };
            (
                u32::from_le_bytes(raw[..4].try_into().unwrap()),
                f32::from_le_bytes(raw[4..8].try_into().unwrap()),
                f32::from_le_bytes(raw[8..].try_into().unwrap()),
            )
        };

        if self.topo == Topology::DirectRing && self.world_size == 4 {
            let left = (self.rank + 3) % 4;
            let right = (self.rank + 1) % 4;
            if self.peers[left].is_some() && self.peers[right].is_some() {
                let pl = self.peers[left].as_ref().unwrap();
                let pr = self.peers[right].as_ref().unwrap();
                let slot2 = (slot + 1) & 7;
                let s1 = self.seq;
                self.seq += 1;
                let raw = pack(best);
                unsafe {
                    std::ptr::copy_nonoverlapping(raw.as_ptr(), pl.tx_slot(slot, BYTES) as *mut u8, BYTES);
                    std::ptr::copy_nonoverlapping(raw.as_ptr(), pr.tx_slot(slot, BYTES) as *mut u8, BYTES);
                }
                pl.write_slot(slot, BYTES, s1);
                pr.write_slot(slot, BYTES, s1);
                pl.wait_slot(slot, BYTES, s1);
                pr.wait_slot(slot, BYTES, s1);
                let lv = unpack(pl.rx_slot(slot));
                let rv = unpack(pr.rx_slot(slot));
                let s2 = self.seq;
                self.seq += 1;
                let fwd = pack(lv);
                unsafe { std::ptr::copy_nonoverlapping(fwd.as_ptr(), pr.tx_slot(slot2, BYTES) as *mut u8, BYTES) };
                pr.write_slot(slot2, BYTES, s2);
                best = merge_argmax_scores(merge_argmax_scores(best, lv), rv);
                pl.wait_slot(slot2, BYTES, s2);
                let ov = unpack(pl.rx_slot(slot2));
                best = merge_argmax_scores(best, ov);
                return (best.0, best.1 - best.2);
            }
        }

        let s = self.seq;
        self.seq += 1;
        let raw = pack(best);
        for r in 0..self.world_size {
            if r == self.rank { continue; }
            let p = self.peers[r].as_ref().unwrap();
            unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), p.tx_slot(slot, BYTES) as *mut u8, BYTES) };
            p.write_slot(slot, BYTES, s);
        }
        for r in 0..self.world_size {
            if r == self.rank { continue; }
            let p = self.peers[r].as_ref().unwrap();
            p.wait_slot(slot, BYTES, s);
            let pv = unpack(p.rx_slot(slot));
            best = merge_argmax_scores(best, pv);
        }
        (best.0, best.1 - best.2)
    }
    /// Batched exact argmax reduction across all ranks in ONE single RDMA round-trip (T*8 bytes)!
    pub fn allreduce_argmax_batch_f32(&mut self, local: &[(u32, f32)], slot: usize) -> Vec<(u32, f32)> {
        let t = local.len();
        if t == 0 || self.world_size <= 1 {
            return local.to_vec();
        }
        let bytes = t * 8;
        let merge = |a: (u32, f32), b: (u32, f32)| -> (u32, f32) {
            if b.1 > a.1 || (b.1 == a.1 && b.0 < a.0) { b } else { a }
        };
        let mut best = local.to_vec();
        let mut raw = vec![0u8; bytes];
        for (i, &(id, val)) in local.iter().enumerate() {
            raw[i * 8..i * 8 + 4].copy_from_slice(&id.to_le_bytes());
            raw[i * 8 + 4..i * 8 + 8].copy_from_slice(&val.to_le_bytes());
        }
        let unpack_into = |ptr: *const c_void, dst: &mut [(u32, f32)]| {
            let b = unsafe { std::slice::from_raw_parts(ptr as *const u8, bytes) };
            for i in 0..t {
                let id = u32::from_le_bytes([b[i * 8], b[i * 8 + 1], b[i * 8 + 2], b[i * 8 + 3]]);
                let val = f32::from_le_bytes([b[i * 8 + 4], b[i * 8 + 5], b[i * 8 + 6], b[i * 8 + 7]]);
                dst[i] = merge(dst[i], (id, val));
            }
        };

        if self.topo == Topology::DirectRing && self.world_size == 4 {
            let left = (self.rank + 3) % 4;
            let right = (self.rank + 1) % 4;
            if self.peers[left].is_some() && self.peers[right].is_some() {
                let pl = self.peers[left].as_ref().unwrap();
                let pr = self.peers[right].as_ref().unwrap();
                let slot2 = (slot + 1) & 7;
                let s1 = self.seq;
                self.seq += 1;
                unsafe {
                    std::ptr::copy_nonoverlapping(raw.as_ptr(), pl.tx_slot(slot, bytes) as *mut u8, bytes);
                    std::ptr::copy_nonoverlapping(raw.as_ptr(), pr.tx_slot(slot, bytes) as *mut u8, bytes);
                }
                pl.write_slot(slot, bytes, s1);
                pr.write_slot(slot, bytes, s1);
                pl.wait_slot(slot, bytes, s1);
                pr.wait_slot(slot, bytes, s1);
                let s2 = self.seq;
                self.seq += 1;
                unsafe {
                    std::ptr::copy_nonoverlapping(pl.rx_slot(slot) as *const u8, pr.tx_slot(slot2, bytes) as *mut u8, bytes);
                }
                pr.write_slot(slot2, bytes, s2);
                unpack_into(pl.rx_slot(slot), &mut best);
                unpack_into(pr.rx_slot(slot), &mut best);
                pl.wait_slot(slot2, bytes, s2);
                unpack_into(pl.rx_slot(slot2), &mut best);
                return best;
            }
        }

        // Switch 1-Hop Direct (or 2-rank direct)
        let s = self.seq;
        self.seq += 1;
        for r in 0..self.world_size {
            if r == self.rank { continue; }
            let p = self.peers[r].as_ref().unwrap();
            unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), p.tx_slot(slot, bytes) as *mut u8, bytes) };
            p.write_slot(slot, bytes, s);
        }
        for r in 0..self.world_size {
            if r == self.rank { continue; }
            let p = self.peers[r].as_ref().unwrap();
            p.wait_slot(slot, bytes, s);
            unpack_into(p.rx_slot(slot), &mut best);
        }
        best
    }

    /// All-gather a fixed-size slice of `(u32, f32)` pairs (e.g. top-K logits per position)
    /// across all ranks in ONE RDMA round-trip, returning `world_size * local.len()` items
    /// ordered deterministically by rank `0..world_size`.
    pub fn allgather_topk_batch_f32(&mut self, local: &[(u32, f32)], slot: usize) -> Vec<(u32, f32)> {
        let n = local.len();
        if n == 0 || self.world_size <= 1 {
            return local.to_vec();
        }
        let bytes = n * 8;
        let mut raw = vec![0u8; bytes];
        for (i, &(id, val)) in local.iter().enumerate() {
            raw[i * 8..i * 8 + 4].copy_from_slice(&id.to_le_bytes());
            raw[i * 8 + 4..i * 8 + 8].copy_from_slice(&val.to_le_bytes());
        }
        let mut out = vec![(0u32, f32::NEG_INFINITY); self.world_size * n];
        out[self.rank * n..(self.rank + 1) * n].copy_from_slice(local);

        let unpack_rank = |ptr: *const c_void, src_rank: usize, dst: &mut [(u32, f32)]| {
            let b = unsafe { std::slice::from_raw_parts(ptr as *const u8, bytes) };
            let base = src_rank * n;
            for i in 0..n {
                let id = u32::from_le_bytes([b[i * 8], b[i * 8 + 1], b[i * 8 + 2], b[i * 8 + 3]]);
                let val = f32::from_le_bytes([b[i * 8 + 4], b[i * 8 + 5], b[i * 8 + 6], b[i * 8 + 7]]);
                dst[base + i] = (id, val);
            }
        };

        if self.topo == Topology::DirectRing && self.world_size == 4 {
            let left = (self.rank + 3) % 4;
            let right = (self.rank + 1) % 4;
            let opp = (self.rank + 2) % 4;
            if self.peers[left].is_some() && self.peers[right].is_some() {
                let pl = self.peers[left].as_ref().unwrap();
                let pr = self.peers[right].as_ref().unwrap();
                let slot2 = (slot + 1) & 7;
                let s1 = self.seq;
                self.seq += 1;
                unsafe {
                    std::ptr::copy_nonoverlapping(raw.as_ptr(), pl.tx_slot(slot, bytes) as *mut u8, bytes);
                    std::ptr::copy_nonoverlapping(raw.as_ptr(), pr.tx_slot(slot, bytes) as *mut u8, bytes);
                }
                pl.write_slot(slot, bytes, s1);
                pr.write_slot(slot, bytes, s1);
                pl.wait_slot(slot, bytes, s1);
                pr.wait_slot(slot, bytes, s1);
                let s2 = self.seq;
                self.seq += 1;
                unsafe {
                    std::ptr::copy_nonoverlapping(pl.rx_slot(slot) as *const u8, pr.tx_slot(slot2, bytes) as *mut u8, bytes);
                }
                pr.write_slot(slot2, bytes, s2);
                unpack_rank(pl.rx_slot(slot), left, &mut out);
                unpack_rank(pr.rx_slot(slot), right, &mut out);
                pl.wait_slot(slot2, bytes, s2);
                unpack_rank(pl.rx_slot(slot2), opp, &mut out);
                return out;
            }
        }

        let s = self.seq;
        self.seq += 1;
        for r in 0..self.world_size {
            if r == self.rank { continue; }
            let p = self.peers[r].as_ref().unwrap();
            unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), p.tx_slot(slot, bytes) as *mut u8, bytes) };
            p.write_slot(slot, bytes, s);
        }
        for r in 0..self.world_size {
            if r == self.rank { continue; }
            let p = self.peers[r].as_ref().unwrap();
            p.wait_slot(slot, bytes, s);
            unpack_rank(p.rx_slot(slot), r, &mut out);
        }
        out
    }

    /// Return the 2 UMA TX slot pointers `(tx_left, tx_right)` for zero-copy 4-rank GPU broadcast.
    #[inline]
    pub fn uma_2hop_tx_slots(&self, slot: usize, bytes: usize) -> (*mut c_void, *mut c_void) {
        let left = (self.rank + 3) % 4;
        let right = (self.rank + 1) % 4;
        (
            self.peers[left].as_ref().unwrap().tx_slot(slot, bytes),
            self.peers[right].as_ref().unwrap().tx_slot(slot, bytes),
        )
    }

    pub fn uma_2hop_rx_slots(&self, slot: usize) -> (*const c_void, *const c_void, *const c_void) {
        let left = (self.rank + 3) % 4;
        let right = (self.rank + 1) % 4;
        let slot2 = (slot + 1) & 7;
        (
            self.peers[left].as_ref().unwrap().rx_slot(slot),
            self.peers[right].as_ref().unwrap().rx_slot(slot),
            self.peers[left].as_ref().unwrap().rx_slot(slot2),
        )
    }

    /// True Switch 1-Hop Direct UMA TX slots (all 3 peers simultaneously, zero Hop-2 relay!).
    pub fn uma_1hop_tx_slots(&self, slot: usize, bytes: usize) -> (*mut c_void, *mut c_void, *mut c_void) {
        let p1 = (self.rank + 1) % 4;
        let p2 = (self.rank + 2) % 4;
        let p3 = (self.rank + 3) % 4;
        (
            self.peers[p1].as_ref().unwrap().tx_slot(slot, bytes),
            self.peers[p2].as_ref().unwrap().tx_slot(slot, bytes),
            self.peers[p3].as_ref().unwrap().tx_slot(slot, bytes),
        )
    }

    pub fn uma_1hop_rx_slots(&self, slot: usize) -> (*const c_void, *const c_void, *const c_void) {
        let p1 = (self.rank + 1) % 4;
        let p2 = (self.rank + 2) % 4;
        let p3 = (self.rank + 3) % 4;
        (
            self.peers[p1].as_ref().unwrap().rx_slot(slot),
            self.peers[p2].as_ref().unwrap().rx_slot(slot),
            self.peers[p3].as_ref().unwrap().rx_slot(slot),
        )
    }

    /// Exchange slot-reuse credits with connected peers. Call only once all local
    /// readers of the old payload are finished, and all old receives observed.
    pub fn exchange_reuse_credits(&mut self) {
        let seq = self.seq;
        self.seq += 1;
        for peer in self.peers.iter().flatten() {
            peer.signal_reuse(seq);
        }
        for peer in self.peers.iter().flatten() {
            peer.wait_reuse(seq);
        }
    }

    /// Execute true 1-Hop Direct Switch UMA exchange (all 3 peers in parallel, zero Hop-2 CPU memcpy or RTT!).
    /// Requires full-mesh Switch peers (`Topology::Switch`).
    #[inline]
    pub fn exchange_uma_1hop(&mut self, slot: usize, bytes: usize) -> (*const c_void, *const c_void, *const c_void) {
        let p1 = (self.rank + 1) % 4;
        let p2 = (self.rank + 2) % 4;
        let p3 = (self.rank + 3) % 4;
        let s = self.seq;
        self.seq += 1;

        let peer1 = self.peers[p1].as_ref().unwrap();
        let peer2 = self.peers[p2].as_ref().unwrap();
        let peer3 = self.peers[p3].as_ref().unwrap();
        peer1.write_slot(slot, bytes, s);
        peer2.write_slot(slot, bytes, s);
        peer3.write_slot(slot, bytes, s);
        peer1.wait_slot(slot, bytes, s);
        peer2.wait_slot(slot, bytes, s);
        peer3.wait_slot(slot, bytes, s);
        (peer1.rx_slot(slot), peer2.rx_slot(slot), peer3.rx_slot(slot))
    }

    /// True 1-Hop Direct Switch Broadcast (root sends to all 3 peers simultaneously in 1 hop!).
    pub fn broadcast_bytes_1hop(&mut self, root_rank: usize, buf: &mut [u8], slot: usize) {
        let bytes = buf.len();
        if bytes == 0 || self.world_size <= 1 {
            return;
        }
        let s = self.seq;
        self.seq += 1;
        if self.rank == root_rank {
            for r in 0..self.world_size {
                if r != root_rank {
                    let p = self.peers[r].as_ref().unwrap();
                    unsafe {
                        std::ptr::copy_nonoverlapping(buf.as_ptr(), p.tx_slot(slot, bytes) as *mut u8, bytes);
                    }
                    p.write_slot(slot, bytes, s);
                }
            }
        } else {
            let p_root = self.peers[root_rank].as_ref().unwrap();
            p_root.wait_slot(slot, bytes, s);
            unsafe {
                std::ptr::copy_nonoverlapping(p_root.rx_slot(slot) as *const u8, buf.as_mut_ptr(), bytes);
            }
        }
    }

    /// Execute zero-copy UMA 2-hop Bidirectional RDMA exchange on GPU-populated TX slots!
    /// Returns `(rx_left, rx_right, rx_opp)` UMA pointers directly readable by GPU fused post-combine kernel!
    /// Zero D2H copies, zero H2D copies, zero CPU BF16 arithmetic!
    #[inline]
    pub fn exchange_uma_2hop(&mut self, slot: usize, bytes: usize) -> (*const c_void, *const c_void, *const c_void) {
        let left = (self.rank + 3) % 4;
        let right = (self.rank + 1) % 4;
        let slot2 = (slot + 1) & 7;
        let s1 = self.seq;
        self.seq += 1;
        let s2 = self.seq;
        self.seq += 1;

        let pl = self.peers[left].as_ref().unwrap();
        let pr = self.peers[right].as_ref().unwrap();
        // Hop 1: RDMA write directly from GPU-written UMA tx_slot to left and right neighbors!
        pl.write_slot(slot, bytes, s1);
        pr.write_slot(slot, bytes, s1);
        pl.wait_slot(slot, bytes, s1);
        let rx_left = pl.rx_slot(slot);
        // Hop 2: immediately forward rx_left (= A_{r-1}) to right neighbor while waiting for rx_right!
        unsafe {
            std::ptr::copy_nonoverlapping(rx_left as *const u8, pr.tx_slot(slot2, bytes) as *mut u8, bytes);
        }
        pr.write_slot(slot2, bytes, s2);
        pr.wait_slot(slot, bytes, s1);
        let rx_right = pr.rx_slot(slot);
        pl.wait_slot(slot2, bytes, s2);
        let rx_opp = pl.rx_slot(slot2);
        (rx_left, rx_right, rx_opp)
    }

    /// Broadcast `buf` from `root_rank` to all other ranks.
    /// For a four-rank relay, wait for the receivers to copy each payload before its slot can be reused.
    pub fn broadcast_bytes(&mut self, root_rank: usize, buf: &mut [u8], slot: usize) {
        let bytes = buf.len();
        if bytes == 0 || self.world_size <= 1 {
            return;
        }
        if self.world_size == 4 {
            let left = (root_rank + 3) % 4;
            let right = (root_rank + 1) % 4;
            let opp = (root_rank + 2) % 4;
            let slot2 = (slot + 1) & 7;
            let s1 = self.seq;
            self.seq += 1;
            let s2 = self.seq;
            self.seq += 1;

            if self.rank == root_rank {
                let pl = self.peers[left].as_ref().unwrap();
                let pr = self.peers[right].as_ref().unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(buf.as_ptr(), pl.tx_slot(slot, bytes) as *mut u8, bytes);
                    std::ptr::copy_nonoverlapping(buf.as_ptr(), pr.tx_slot(slot, bytes) as *mut u8, bytes);
                }
                pl.write_slot(slot, bytes, s1);
                pr.write_slot(slot, bytes, s1);
            } else if self.rank == left {
                let p_root = self.peers[root_rank].as_ref().unwrap();
                p_root.wait_slot(slot, bytes, s1);
                unsafe {
                    std::ptr::copy_nonoverlapping(p_root.rx_slot(slot) as *const u8, buf.as_mut_ptr(), bytes);
                }
            } else if self.rank == right {
                let p_root = self.peers[root_rank].as_ref().unwrap();
                p_root.wait_slot(slot, bytes, s1);
                unsafe {
                    std::ptr::copy_nonoverlapping(p_root.rx_slot(slot) as *const u8, buf.as_mut_ptr(), bytes);
                }
                let p_opp = self.peers[opp].as_ref().unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(buf.as_ptr(), p_opp.tx_slot(slot2, bytes) as *mut u8, bytes);
                }
                p_opp.write_slot(slot2, bytes, s2);
            } else if self.rank == opp {
                let p_right = self.peers[right].as_ref().unwrap();
                p_right.wait_slot(slot2, bytes, s2);
                unsafe {
                    std::ptr::copy_nonoverlapping(p_right.rx_slot(slot2) as *const u8, buf.as_mut_ptr(), bytes);
                }
            }
            // Posting a write does not release its TX buffer, and even an
            // inline write cannot release the receiver's RX slot. A sideband
            // credit follows the receiver's copy. One exchange covers every
            // payload edge, including the relay's direct edge to the opposite rank.
            self.exchange_reuse_credits();
            return;
        }
        let s = self.seq;
        self.seq += 1;
        if self.rank == root_rank {
            for r in 0..self.world_size {
                if r == root_rank { continue; }
                let p = self.peers[r].as_ref().unwrap();
                unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr(), p.tx_slot(slot, bytes) as *mut u8, bytes); }
                p.write_slot(slot, bytes, s);
            }
        } else {
            let p = self.peers[root_rank].as_ref().unwrap();
            p.wait_slot(slot, bytes, s);
            unsafe { std::ptr::copy_nonoverlapping(p.rx_slot(slot) as *const u8, buf.as_mut_ptr(), bytes); }
        }
    }

    /// Scatter disjoint per-rank buffers from `root_rank` to all 4 ranks (4x less RDMA than broadcast!).
    /// Uses 1-Hop Direct Switch on Switch topology and 2-Hop relay via `right` on DirectRing.
    pub fn scatter_bytes_4(
        &mut self,
        root_rank: usize,
        send_slices: Option<&[&[u8]; 4]>,
        recv_buf: &mut [u8],
        slot: usize,
        use_1hop: bool,
    ) {
        let bytes = recv_buf.len();
        if bytes == 0 || self.world_size <= 1 {
            return;
        }
        assert_eq!(self.world_size, 4);
        if use_1hop {
            let s = self.seq;
            self.seq += 1;
            if self.rank == root_rank {
                let slices = send_slices.expect("root must provide send_slices");
                recv_buf.copy_from_slice(slices[root_rank]);
                for r in 0..4 {
                    if r != root_rank {
                        let p = self.peers[r].as_ref().unwrap();
                        unsafe {
                            std::ptr::copy_nonoverlapping(slices[r].as_ptr(), p.tx_slot(slot, bytes) as *mut u8, bytes);
                        }
                        p.write_slot(slot, bytes, s);
                    }
                }
            } else {
                let p_root = self.peers[root_rank].as_ref().unwrap();
                p_root.wait_slot(slot, bytes, s);
                unsafe {
                    std::ptr::copy_nonoverlapping(p_root.rx_slot(slot) as *const u8, recv_buf.as_mut_ptr(), bytes);
                }
            }
            return;
        }
        // DirectRing 2-hop scatter: root sends left on slot, opp on slot2 (via right), right on slot!
        let left = (root_rank + 3) % 4;
        let right = (root_rank + 1) % 4;
        let opp = (root_rank + 2) % 4;
        let slot2 = (slot + 1) & 7;
        let s1 = self.seq;
        self.seq += 1;
        let s2 = self.seq;
        self.seq += 1;
        let s3 = self.seq;
        self.seq += 1;
        if self.rank == root_rank {
            let slices = send_slices.expect("root must provide send_slices");
            recv_buf.copy_from_slice(slices[root_rank]);
            let pl = self.peers[left].as_ref().unwrap();
            let pr = self.peers[right].as_ref().unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(slices[left].as_ptr(), pl.tx_slot(slot, bytes) as *mut u8, bytes);
                std::ptr::copy_nonoverlapping(slices[right].as_ptr(), pr.tx_slot(slot, bytes) as *mut u8, bytes);
                std::ptr::copy_nonoverlapping(slices[opp].as_ptr(), pr.tx_slot(slot2, bytes) as *mut u8, bytes);
            }
            pl.write_slot(slot, bytes, s1);
            pr.write_slot(slot, bytes, s1);
            pr.write_slot(slot2, bytes, s2);
        } else if self.rank == left {
            let p_root = self.peers[root_rank].as_ref().unwrap();
            p_root.wait_slot(slot, bytes, s1);
            unsafe {
                std::ptr::copy_nonoverlapping(p_root.rx_slot(slot) as *const u8, recv_buf.as_mut_ptr(), bytes);
            }
        } else if self.rank == right {
            let p_root = self.peers[root_rank].as_ref().unwrap();
            let p_opp = self.peers[opp].as_ref().unwrap();
            p_root.wait_slot(slot, bytes, s1);
            unsafe {
                std::ptr::copy_nonoverlapping(p_root.rx_slot(slot) as *const u8, recv_buf.as_mut_ptr(), bytes);
            }
            p_root.wait_slot(slot2, bytes, s2);
            unsafe {
                std::ptr::copy_nonoverlapping(p_root.rx_slot(slot2) as *const u8, p_opp.tx_slot(slot2, bytes) as *mut u8, bytes);
            }
            p_opp.write_slot(slot2, bytes, s3);
        } else if self.rank == opp {
            let p_right = self.peers[right].as_ref().unwrap();
            p_right.wait_slot(slot2, bytes, s3);
            unsafe {
                std::ptr::copy_nonoverlapping(p_right.rx_slot(slot2) as *const u8, recv_buf.as_mut_ptr(), bytes);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failing_connect_reports_transport_context_without_the_address() {
        let address = "10.254.253.252";
        let dev0 = "192.0.2.10";
        let dev1 = "192.0.2.11";
        let result = RdmaPeer::connect(false, address, 1, dev0, 3, Some((dev1, 4)), 64);
        let Err(error) = result else {
            panic!("connect succeeded with a nonexistent RDMA device");
        };
        for private_value in [address, dev0, dev1] {
            assert!(!error.contains(private_value), "{error}");
        }
        for detail in [
            "client",
            "port=1",
            "rails=2",
            "gid0=3",
            "gid1=4",
            "address and device names not shown",
        ] {
            assert!(error.contains(detail), "{error}: missing {detail}");
        }
    }

    #[test]
    fn child_connect_does_not_log_private_device_names() {
        if std::env::var_os("FUEGO_RDMA_CHILD").is_some() {
            let _ = RdmaPeer::connect(
                false,
                "10.254.253.252",
                1,
                "192.0.2.10",
                3,
                Some(("192.0.2.11", 4)),
                64,
            );
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "tests::child_connect_does_not_log_private_device_names",
                "--nocapture",
            ])
            .env("FUEGO_RDMA_CHILD", "1")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        for private_value in ["192.0.2.10", "192.0.2.11"] {
            assert!(!stderr.contains(private_value), "{stderr}");
        }
    }

    #[test]
    fn test_adaptive_collective_selection() {
        assert_eq!(
            select_allreduce_algo(Topology::Switch, 4, 11264, false),
            CollectiveAlgo::SwitchOneHopDirect
        );
        assert_eq!(
            select_allreduce_algo(Topology::Switch, 4, 90112, false),
            CollectiveAlgo::SwitchRecursiveDoubling
        );
        assert_eq!(
            select_allreduce_algo(Topology::Switch, 4, 90112, true),
            CollectiveAlgo::SwitchOneHopDirect
        );
        assert_eq!(
            select_allreduce_algo(Topology::Switch, 4, 262144, false),
            CollectiveAlgo::RingBandwidthOptimal
        );
        assert_eq!(
            select_allreduce_algo(Topology::DirectRing, 4, 11264, false),
            CollectiveAlgo::RingTwoHopBidir
        );
    }

    #[test]
    fn test_bf16_sum_precision() {
        let mut a: Vec<u16> = vec![1.5f32, -2.25, 0.75, 10.0].into_iter().map(f32_to_bf16).collect();
        let b: Vec<u16> = vec![0.5f32, 1.25, -0.25, 5.5].into_iter().map(f32_to_bf16).collect();
        add_bf16_slice(&mut a, &b);
        let got: Vec<f32> = a.into_iter().map(bf16_to_f32).collect();
        assert_eq!(got, vec![2.0, -1.0, 0.5, 15.5]);
    }

    #[test]
    fn test_ring_two_hop_bidir_math() {
        // Verify exact 4-rank Bidirectional 2-Hop Ring reduction gives identical sum on all 4 ranks!
        let vals: [Vec<u16>; 4] = [
            vec![1.0, 2.0, -3.0, 4.5].into_iter().map(f32_to_bf16).collect(),
            vec![0.5, -1.5, 6.0, 1.0].into_iter().map(f32_to_bf16).collect(),
            vec![-2.0, 3.0, 1.5, -0.5].into_iter().map(f32_to_bf16).collect(),
            vec![4.0, 0.5, -2.5, 2.0].into_iter().map(f32_to_bf16).collect(),
        ];
        // Hop 1: each rank receives left=(r+3)%4 and right=(r+1)%4
        // Hop 2: each rank receives opposite=(r+2)%4 forwarded from left
        for r in 0..4 {
            let mut acc = vals[r].clone();
            add_bf16_slice(&mut acc, &vals[(r + 3) % 4]);
            add_bf16_slice(&mut acc, &vals[(r + 1) % 4]);
            add_bf16_slice(&mut acc, &vals[(r + 2) % 4]);
            let got: Vec<f32> = acc.into_iter().map(bf16_to_f32).collect();
            assert_eq!(got, vec![3.5, 4.0, 2.0, 7.0], "rank {} mismatch", r);
        }
    }
}
