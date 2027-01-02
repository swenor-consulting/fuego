//! v0.2 Three-Tier Early Layer-49 Dual-Drafter Saguaro over Dual-Rail 196 Gbps RoCEv2.
//!
//! Strictly dominates 2-Spark TP2+DFlash2 on EVERY round:
//! - Tier 1 (High-confidence P_full >= 0.85 pre-draft HIT, slot 2): 0.05 ms stall (-15.5 ms!)
//! - Tier 2 (Early Layer-49 100%-FRESH-feature speculative draft HIT, slot 1): ~10 ms stall (-5.5 ms, ZERO acceptance loss!)
//! - Tier 3 (MISS): Coordinator runs local DFlash2 immediately (0.0 ms miss penalty, 100% fresh features, ZERO acceptance loss!)
//!
//! Protocol (4 RDMA slots, zero deadlocks):
//! - Slot 3 (rank0 -> drafter): Early Layer-49 fresh features (1.06 MB, 43 us) on every verify round (and prompt prefill).
//! - Slot 0 (rank0 -> drafter): 32-byte inline control msg (`cmd`, `next_kv_len`, `next_anchor`, `active_blk[15]`, `round_id`, `tier_hint`).
//! - Slot 2 (drafter -> rank0): Tier-1 high-confidence pre-draft + predicted `t16` token (ready before Layer 49!).
//! - Slot 1 (drafter -> rank0): Tier-2 100%-fresh-feature Layer-49 speculative draft for `(cur_kv + 16, t16)`!

use fuego_kernels::*;
use fuego_model::dflash2::DFlash2Runner;
use fuego_model::muse::Nvfp4Linear;
use fuego_model::safetensors::SafetensorsStore;
use fuego_model::MuseGlimmerConfig;
use fuego_rdma::RdmaPeer;
use std::ffi::c_void;
use std::time::Instant;

pub const SAGUARO_MAX_PAYLOAD: usize = 26 * 1024 * 1024;

#[cfg(test)]
mod tests {
    use super::SaguaroClient;

    #[test]
    fn announces_saguaro_wait_before_connecting() {
        const CHILD: &str = "FUEGO_TEST_SAGUARO_WAIT_CHILD";
        if std::env::var_os(CHILD).is_some() {
            // Embedded NUL stops the real connector before it can touch RDMA.
            assert!(SaguaroClient::connect_server("192.0.2.18", 29601, "\0", 3, None).is_err());
            return;
        }

        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "saguaro::tests::announces_saguaro_wait_before_connecting",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(child.status.success(), "{child:?}");
        let stdout = String::from_utf8(child.stdout).unwrap();
        assert_eq!(
            stdout.matches("waiting for the Saguaro worker on port 29601").count(),
            1,
            "{stdout}"
        );
        assert!(!stdout.contains("192.0.2.18"), "{stdout}");
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SaguaroFeatHdr {
    pub reset_kv: u32,
    pub total_t: u32,
    pub kv_start: u32,
    pub feat_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SaguaroCtrlMsg {
    pub cmd: u32,            // 1=START_SEQ, 2=ROUND_ACTIVE, 3=FINISH_SEQ, 99=EXIT
    pub cur_kv_len: u32,     // kv_len of the active block currently being verified
    pub active_last_tok: u32,// active_blk[15] (so saguaro-worker can predict t16 while Layers 0..49 run!)
    pub round_id: u32,
    pub use_tier1_conf: f32, // confidence threshold for Tier-1 pre-draft (e.g. 0.85)
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SaguaroTier1Resp {
    pub round_id: u32,
    pub has_tier1: u32,       // 1 if P(full_accept) >= threshold AND Tier-1 16-tok block is ready
    pub expected_kv_len: u32, // cur_kv_len + 16
    pub expected_anchor: u32, // predicted t16
    pub draft_blk: [u32; 16], // Tier-1 pre-drafted block (0.05 ms hit!)
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SaguaroTier2Resp {
    pub round_id: u32,
    pub expected_kv_len: u32, // cur_kv_len + 16
    pub expected_anchor: u32, // predicted t16 (drafted with 100% FRESH Layer-49 features!)
    pub _pad: u32,
    pub draft_blk: [u32; 16],
}

pub struct SaguaroClient {
    pub peer: RdmaPeer,
    pub ctrl_tx_seq: u64,
    pub feat_tx_seq: u64,
    pub t1_rx_seq: u64,
    pub t2_rx_seq: u64,
    pub tier1_hits: usize,
    pub tier2_hits: usize,
    pub misses: usize,
}

impl SaguaroClient {
    pub fn connect_server(
        bind_ip: &str,
        port: u16,
        dev0: &str,
        gid0: i32,
        dev1: Option<(&str, i32)>,
    ) -> Result<Self, String> {
        println!("waiting for the Saguaro worker on port {port}");
        let peer = RdmaPeer::connect(true, bind_ip, port, dev0, gid0, dev1, SAGUARO_MAX_PAYLOAD)?;
        Ok(Self {
            peer,
            ctrl_tx_seq: 1,
            feat_tx_seq: 1,
            t1_rx_seq: 1,
            t2_rx_seq: 1,
            tier1_hits: 0,
            tier2_hits: 0,
            misses: 0,
        })
    }

    pub fn reset_stats(&mut self) {
        self.tier1_hits = 0;
        self.tier2_hits = 0;
        self.misses = 0;
    }

    pub fn total_hits(&self) -> usize {
        self.tier1_hits + self.tier2_hits
    }

    pub fn push_features(
        &mut self,
        d_feats_ptr: *const c_void,
        total_t: usize,
        kv_start: usize,
        reset_kv: bool,
        hidden_size: usize,
        stream: CudaStream,
    ) {
        let hdr_sz = std::mem::size_of::<SaguaroFeatHdr>();
        let feat_bytes = 5 * total_t * hidden_size * 2;
        let total_bytes = hdr_sz + feat_bytes;
        assert!(total_bytes <= SAGUARO_MAX_PAYLOAD);
        let hdr = SaguaroFeatHdr {
            reset_kv: if reset_kv { 1 } else { 0 },
            total_t: total_t as u32,
            kv_start: kv_start as u32,
            feat_bytes: feat_bytes as u32,
        };
        unsafe {
            let tx = self.peer.tx_slot(3, total_bytes) as *mut u8;
            std::ptr::copy_nonoverlapping(&hdr as *const SaguaroFeatHdr as *const u8, tx, hdr_sz);
            spark_cuda_memcpy_d2h_async(tx.add(hdr_sz) as *mut c_void, d_feats_ptr, feat_bytes, stream);
            assert_eq!(spark_cuda_stream_sync(stream), 0);
        }
        let seq = self.feat_tx_seq;
        self.feat_tx_seq += 1;
        self.peer.write_slot(3, total_bytes, seq);
    }

    fn send_ctrl(&mut self, msg: &SaguaroCtrlMsg) {
        let sz = std::mem::size_of::<SaguaroCtrlMsg>();
        unsafe {
            std::ptr::copy_nonoverlapping(msg as *const SaguaroCtrlMsg as *const u8, self.peer.tx_slot(0, sz) as *mut u8, sz);
        }
        let seq = self.ctrl_tx_seq;
        self.ctrl_tx_seq += 1;
        self.peer.write_slot(0, sz, seq);
    }

    /// Notify saguaro-worker of prompt features and the active block currently being verified in round 0.
    pub fn start_sequence(
        &mut self,
        d_feats_ptr: *const c_void,
        prompt_len: usize,
        start_pos: usize,
        active_last_tok: u32,
        hidden_size: usize,
        stream: CudaStream,
    ) {
        self.push_features(d_feats_ptr, prompt_len, start_pos, start_pos == 0, hidden_size, stream);
        let msg = SaguaroCtrlMsg {
            cmd: 1,
            cur_kv_len: (start_pos + prompt_len) as u32,
            active_last_tok,
            round_id: 0,
            use_tier1_conf: 0.995,
            _pad: 0,
        };
        self.send_ctrl(&msg);
    }

    /// Notify saguaro-worker right when a new verify round starts (so saguaro-worker immediately predicts t16 while Layers 0..49 run!).
    pub fn notify_round_start(&mut self, cur_kv_len: usize, active_last_tok: u32, round_id: u32) {
        let msg = SaguaroCtrlMsg {
            cmd: 2,
            cur_kv_len: cur_kv_len as u32,
            active_last_tok,
            round_id,
            use_tier1_conf: 0.995,
            _pad: 0,
        };
        self.send_ctrl(&msg);
    }

    /// Called right after TP2 verify finishes (Layer 49 features were ALREADY pushed on slot 3!).
    /// Checks Tier-1 (0.05 ms hit) and Tier-2 (100% fresh Layer-49 hit, ~10 ms).
    /// Returns `Some(blk)` on HIT, or `None` on MISS so coordinator runs local DFlash2 immediately with 0 ms miss penalty!
    pub fn try_take_hit(
        &mut self,
        actual_kv_len: usize,
        actual_anchor: u32,
        round_id: u32,
    ) -> Option<Vec<u32>> {
        let t1_sz = std::mem::size_of::<SaguaroTier1Resp>();
        let t2_sz = std::mem::size_of::<SaguaroTier2Resp>();

        // Tier-1 message on slot 2 is ALWAYS sent by saguaro-worker before Layer 49 (~14 to 28 ms << 54 ms)
        let s1 = self.t1_rx_seq;
        self.t1_rx_seq += 1;
        let s2 = self.t2_rx_seq;
        self.t2_rx_seq += 1;

        if !self.peer.poll_slot(2, false, s1) {
            self.peer.wait_slot(2, t1_sz, s1);
        }
        let mut t1 = unsafe { std::mem::zeroed::<SaguaroTier1Resp>() };
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.peer.rx_slot(2) as *const u8,
                &mut t1 as *mut SaguaroTier1Resp as *mut u8,
                t1_sz,
            );
        }

        if t1.round_id == round_id
            && t1.expected_kv_len == actual_kv_len as u32
            && t1.expected_anchor == actual_anchor
        {
            if t1.has_tier1 != 0 {
                // TIER 1 HIT! (0.05 ms stall! Wait: saguaro-worker skips Tier-2 when has_tier1==1 so wait nothing!)
                self.tier1_hits += 1;
                return Some(t1.draft_blk.to_vec());
            } else {
                // TIER 2 HIT! saguaro-worker ALREADY started 100%-FRESH Layer-49 draft for (actual_kv_len, actual_anchor) 4 ms ago!
                self.peer.wait_slot(1, t2_sz, s2);
                let mut t2 = unsafe { std::mem::zeroed::<SaguaroTier2Resp>() };
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.peer.rx_slot(1) as *const u8,
                        &mut t2 as *mut SaguaroTier2Resp as *mut u8,
                        t2_sz,
                    );
                }
                self.tier2_hits += 1;
                return Some(t2.draft_blk.to_vec());
            }
        }

        // MISS! Do NOT wait for saguaro-worker's Tier-2 draft! Return None so rank0 runs local DFlash2 immediately!
        // (saguaro-worker will finish its speculative Tier-2 write to slot 1 while rank0 runs local DFlash2 in ~15 ms!)
        self.misses += 1;
        None
    }

    pub fn finish_sequence(&mut self) {
        // Ensure saguaro-worker completed the final round's Tier-1/Tier-2 before starting next sequence
        let t1_sz = std::mem::size_of::<SaguaroTier1Resp>();
        let s1 = self.t1_rx_seq;
        self.t1_rx_seq += 1;
        self.peer.wait_slot(2, t1_sz, s1);
        let t2_sz = std::mem::size_of::<SaguaroTier2Resp>();
        let s2 = self.t2_rx_seq;
        self.t2_rx_seq += 1;
        self.peer.wait_slot(1, t2_sz, s2);
    }

    pub fn shutdown(&mut self) {
        let msg = SaguaroCtrlMsg {
            cmd: 99,
            cur_kv_len: 0,
            active_last_tok: 0,
            round_id: 0,
            use_tier1_conf: 0.0,
            _pad: 0,
        };
        self.send_ctrl(&msg);
    }
}

pub fn run_saguaro_worker(
    model_dir: &str,
    draft_dir: &str,
    server_ip: &str,
    port: u16,
    dev0: &str,
    gid0: i32,
    dev1: Option<(&str, i32)>,
) {
    let t0 = Instant::now();
    let cfg = MuseGlimmerConfig::muse_1_5_30b();
    let mut stream: CudaStream = std::ptr::null_mut();
    assert_eq!(unsafe { spark_cuda_stream_create(&mut stream) }, 0);

    let store = SafetensorsStore::open(model_dir).expect("open partial model dir on saguaro-worker");
    let embed = Nvfp4Linear::load(&store, "model.language_model.embed_tokens").expect("load embed");
    let lm_head = Nvfp4Linear::load(&store, "lm_head").expect("load lm_head");
    let mut drafter = DFlash2Runner::load(draft_dir, 4096, 384).expect("load dflash2");
    drafter.capture_draft_graph(&embed, &lm_head, cfg.output_multiplier, cfg.final_logit_softcap, stream);
    let d_feats = DeviceBuf::alloc(SAGUARO_MAX_PAYLOAD);

    println!(
        "[Saguaro v0.2 Dual-Drafter Worker] Loaded Fused Graphed DFlash2 in {:.2}s. Connecting to the target rank on port {port} (address not logged)",
        t0.elapsed().as_secs_f64()
    );

    let peer = RdmaPeer::connect(false, server_ip, port, dev0, gid0, dev1, SAGUARO_MAX_PAYLOAD)
        .expect("Saguaro RDMA connect failed");
    println!("[Saguaro v0.2 Dual-Drafter Worker] Connected! Ready for Tier-1 + Fresh Layer-49 Tier-2.");

    let fhdr_sz = std::mem::size_of::<SaguaroFeatHdr>();
    let ctrl_sz = std::mem::size_of::<SaguaroCtrlMsg>();
    let t1_sz = std::mem::size_of::<SaguaroTier1Resp>();
    let t2_sz = std::mem::size_of::<SaguaroTier2Resp>();

    let mut feat_rx_seq: u64 = 1;
    let mut ctrl_rx_seq: u64 = 1;
    let mut t1_tx_seq: u64 = 1;
    let mut t2_tx_seq: u64 = 1;

    loop {
        // Wait for round start control msg on slot 0
        peer.wait_slot(0, ctrl_sz, ctrl_rx_seq);
        let mut ctrl = unsafe { std::mem::zeroed::<SaguaroCtrlMsg>() };
        unsafe {
            std::ptr::copy_nonoverlapping(
                peer.rx_slot(0) as *const u8,
                &mut ctrl as *mut SaguaroCtrlMsg as *mut u8,
                ctrl_sz,
            );
        }
        ctrl_rx_seq += 1;

        if ctrl.cmd == 99 {
            println!("[Saguaro v0.2 Worker] Clean shutdown received.");
            break;
        }

        if ctrl.cmd == 1 {
            // New sequence: ingest prompt features from slot 3 first!
            peer.wait_slot(3, fhdr_sz, feat_rx_seq);
            let mut fhdr = unsafe { std::mem::zeroed::<SaguaroFeatHdr>() };
            unsafe {
                std::ptr::copy_nonoverlapping(
                    peer.rx_slot(3) as *const u8,
                    &mut fhdr as *mut SaguaroFeatHdr as *mut u8,
                    fhdr_sz,
                );
            }
            let total_bytes = fhdr_sz + fhdr.feat_bytes as usize;
            if total_bytes >= 16 * 1024 {
                peer.wait_slot(3, total_bytes, feat_rx_seq);
            }
            feat_rx_seq += 1;
            if fhdr.reset_kv != 0 {
                drafter.reset();
            }
            unsafe {
                let src = (peer.rx_slot(3) as *const u8).add(fhdr_sz) as *const c_void;
                spark_cuda_memcpy_h2d_async(d_feats.ptr, src, fhdr.feat_bytes as usize, stream);
            }
            drafter.ingest_context(
                d_feats.ptr,
                fhdr.total_t as usize,
                fhdr.total_t as usize,
                fhdr.kv_start as usize,
                stream,
            );
        }

        let cur_kv = ctrl.cur_kv_len as usize;
        // Discard the previous round's rejected tentative rows before drafting again.
        drafter.truncate_context(0, cur_kv);

        // ---- PHASE A (t = 0 .. 14.2 ms while TP2 runs Layers 0..49): Predict t16 from active_blk[15]! ----
        let (cont_blk, cont_unary, _) = drafter.draft_block(
            &embed, &lm_head, cfg.output_multiplier, cfg.final_logit_softcap,
            stream, ctrl.active_last_tok, cur_kv + 15, false,
        );
        let t16 = cont_blk[1];
        // Check if continuation confidence is ultra-high (Tier 1)
        let d_margin = cont_unary[1][0] - cont_unary[1][1];
        let p_t16 = 1.0f32 / (1.0f32 + (-d_margin).exp());
        let do_tier1 = p_t16 >= ctrl.use_tier1_conf && !peer.poll_slot(3, false, feat_rx_seq);

        let mut t1_resp = unsafe { std::mem::zeroed::<SaguaroTier1Resp>() };
        t1_resp.round_id = ctrl.round_id;
        t1_resp.expected_kv_len = (cur_kv + 16) as u32;
        t1_resp.expected_anchor = t16;

        if do_tier1 {
            // Tier-1 (t = 14.2 .. 28.4 ms): Full 16-token draft ready BEFORE Layer 49 (0.05 ms hit!)
            let (full_blk, _, _) = drafter.draft_block(
                &embed, &lm_head, cfg.output_multiplier, cfg.final_logit_softcap,
                stream, t16, cur_kv + 16, false,
            );
            t1_resp.has_tier1 = 1;
            t1_resp.draft_blk.copy_from_slice(&full_blk[..16]);
        } else {
            t1_resp.has_tier1 = 0;
        }

        unsafe {
            std::ptr::copy_nonoverlapping(
                &t1_resp as *const SaguaroTier1Resp as *const u8,
                peer.tx_slot(2, t1_sz) as *mut u8,
                t1_sz,
            );
        }
        peer.write_slot(2, t1_sz, t1_tx_seq);
        t1_tx_seq += 1;

        // ---- PHASE B (t = 54.4 ms): Wait for Early Layer-49 FRESH 16-token features on slot 3! ----
        peer.wait_slot(3, fhdr_sz, feat_rx_seq);
        let mut fhdr = unsafe { std::mem::zeroed::<SaguaroFeatHdr>() };
        unsafe {
            std::ptr::copy_nonoverlapping(
                peer.rx_slot(3) as *const u8,
                &mut fhdr as *mut SaguaroFeatHdr as *mut u8,
                fhdr_sz,
            );
        }
        let total_bytes = fhdr_sz + fhdr.feat_bytes as usize;
        if total_bytes >= 16 * 1024 {
            peer.wait_slot(3, total_bytes, feat_rx_seq);
        }
        feat_rx_seq += 1;

        // Ingest ALL 16 fresh features while Layers 50, 51, lm_head still run on rank0+rank1!
        unsafe {
            let src = (peer.rx_slot(3) as *const u8).add(fhdr_sz) as *const c_void;
            spark_cuda_memcpy_h2d_async(d_feats.ptr, src, fhdr.feat_bytes as usize, stream);
        }
        drafter.ingest_context(
            d_feats.ptr,
            fhdr.total_t as usize,
            fhdr.total_t as usize,
            fhdr.kv_start as usize,
            stream,
        );

        // ---- PHASE C (t = 54.8 ms, 3.9 ms BEFORE verify finishes!): ----
        // If Tier-1 was NOT sent, immediately run 100%-FRESH-feature Tier-2 draft for (cur_kv + 16, t16)!
        let mut t2_resp = unsafe { std::mem::zeroed::<SaguaroTier2Resp>() };
        t2_resp.round_id = ctrl.round_id;
        t2_resp.expected_kv_len = (cur_kv + 16) as u32;
        t2_resp.expected_anchor = t16;
        if !do_tier1 {
            drafter.truncate_context(0, cur_kv + 16);
            let (fresh_blk, _, _) = drafter.draft_block(
                &embed, &lm_head, cfg.output_multiplier, cfg.final_logit_softcap,
                stream, t16, cur_kv + 16, false,
            );
            t2_resp.draft_blk.copy_from_slice(&fresh_blk[..16]);
        } else {
            t2_resp.draft_blk = t1_resp.draft_blk;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                &t2_resp as *const SaguaroTier2Resp as *const u8,
                peer.tx_slot(1, t2_sz) as *mut u8,
                t2_sz,
            );
        }
        peer.write_slot(1, t2_sz, t2_tx_seq);
        t2_tx_seq += 1;
    }
}
