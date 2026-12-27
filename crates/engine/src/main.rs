mod ds_server;
mod saguaro;
mod server;

use saguaro::{run_saguaro_worker, SaguaroClient};
use server::{run_http_server, EngineWorker};
use fuego_model::deepseek_v41::{verify_rows_before_index_cutoff, DSparkDrafter, DeepSeekV41Runner};
use fuego_model::dflash2::DFlash2Runner;
use fuego_model::muse::{MuseGlimmerRunner, Nvfp4Linear};
use fuego_model::safetensors::SafetensorsStore;
use fuego_rdma::{RdmaGroup, RdmaPeer, Topology};
use fuego_spec::DraftTree;
use std::time::Instant;

fn parse_prompt(s: &str) -> Vec<u32> {
    s.split(',').filter_map(|x| x.trim().parse::<u32>().ok()).collect()
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TpCtrl {
    pub cmd: u32,
    pub count: u32,
    pub prefix_len: i32,
    pub capture_dflash: u32,
    pub segs: [[u32; 4]; 16],
    pub tokens: [u32; 2048],
}

impl TpCtrl {
    #[inline]
    pub fn new(cmd: u32, count: u32, prefix_len: i32, capture_dflash: u32) -> Self {
        Self {
            cmd,
            count,
            prefix_len,
            capture_dflash,
            segs: [[0; 4]; 16],
            tokens: [0; 2048],
        }
    }
}

fn wait_slot_idle_sleep(peer: &RdmaPeer, slot: usize, payload_bytes: usize, seq: u64) {
    let striped = payload_bytes >= 32768;
    let t0 = Instant::now();
    loop {
        if peer.poll_slot(slot, striped, seq) {
            return;
        }
        if t0.elapsed().as_millis() >= 5 {
            std::thread::sleep(std::time::Duration::from_micros(500));
        } else {
            std::hint::spin_loop();
        }
    }
}

pub fn send_ctrl(peer: &mut RdmaPeer, ctrl: &TpCtrl) {
    let bytes = std::mem::size_of::<TpCtrl>();
    let s = peer.seq;
    peer.seq += 1;
    unsafe {
        std::ptr::copy_nonoverlapping(ctrl as *const TpCtrl as *const u8, peer.tx_slot(3, bytes) as *mut u8, bytes);
    }
    peer.write_slot(3, bytes, s);
}

pub fn recv_ctrl(peer: &mut RdmaPeer) -> TpCtrl {
    let bytes = std::mem::size_of::<TpCtrl>();
    let s = peer.seq;
    peer.seq += 1;
    wait_slot_idle_sleep(peer, 3, bytes, s);
    let mut ctrl = TpCtrl::new(0, 0, 0, 0);
    unsafe {
        std::ptr::copy_nonoverlapping(peer.rx_slot(3) as *const u8, &mut ctrl as *mut TpCtrl as *mut u8, bytes);
    }
    ctrl
}

pub fn send_ctrl_group(grp: &mut RdmaGroup, ctrl: &TpCtrl) {
    let bytes = std::mem::size_of::<TpCtrl>();
    let s = grp.seq;
    grp.seq += 1;
    for r in 1..grp.world_size {
        let p = grp.peers[r].as_ref().unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(ctrl as *const TpCtrl as *const u8, p.tx_slot(3, bytes) as *mut u8, bytes);
        }
        p.write_slot(3, bytes, s);
    }
}

pub fn recv_ctrl_group(grp: &mut RdmaGroup) -> TpCtrl {
    let bytes = std::mem::size_of::<TpCtrl>();
    let s = grp.seq;
    grp.seq += 1;
    let p0 = grp.peers[0].as_ref().unwrap();
    wait_slot_idle_sleep(p0, 3, bytes, s);
    let mut ctrl = TpCtrl::new(0, 0, 0, 0);
    unsafe {
        std::ptr::copy_nonoverlapping(p0.rx_slot(3) as *const u8, &mut ctrl as *mut TpCtrl as *mut u8, bytes);
    }
    ctrl
}

pub fn send_ctrl_target(target: &mut MuseGlimmerRunner, ctrl: &TpCtrl) {
    if target.tp_size == 2 {
        send_ctrl(target.rdma.as_mut().unwrap(), ctrl);
    } else if target.tp_size >= 3 {
        send_ctrl_group(target.rdma_group.as_mut().unwrap(), ctrl);
    }
}

fn resolve_muse_prefill_chunk(configured: Option<&str>, max_t: usize) -> usize {
    // At 1024 tokens the 6656-wide BF16 activations fit in GB10's 24 MB L2.
    // Align full chunks for the scheduler's eight-token prefill tiles.
    configured
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1024)
        .clamp(64, max_t.min(2048))
        & !7
}

fn muse_prefill_chunk(max_t: usize) -> usize {
    let configured = std::env::var("FUEGO_MUSE_PREFILL_CHUNK").ok();
    resolve_muse_prefill_chunk(configured.as_deref(), max_t)
}

#[cfg(test)]
#[test]
fn muse_prefill_chunk_respects_l2_default_and_aligned_capacity() {
    assert_eq!(resolve_muse_prefill_chunk(None, 2048), 1024);
    assert_eq!(resolve_muse_prefill_chunk(Some("invalid"), 2048), 1024);
    assert_eq!(resolve_muse_prefill_chunk(Some("2048"), 2048), 2048);
    assert_eq!(resolve_muse_prefill_chunk(Some("4096"), 2048), 2048);
    assert_eq!(resolve_muse_prefill_chunk(Some("1203"), 2048), 1200);
    assert_eq!(resolve_muse_prefill_chunk(None, 1000), 1000);
    assert_eq!(resolve_muse_prefill_chunk(Some("1"), 2048), 64);
}

pub fn tp_prefill_slot_with_dflash<F: FnMut(*const std::ffi::c_void, usize, usize, fuego_kernels::CudaStream)>(
    target: &mut MuseGlimmerRunner,
    seq_slot: usize,
    tokens: &[u32],
    start_pos: usize,
    dflash_window: usize,
    mut on_dflash_chunk: Option<F>,
) -> u32 {
    let chunk_sz = muse_prefill_chunk(target.max_t);
    let total_len = tokens.len();
    let dflash_start_off = if dflash_window > 0 {
        total_len.saturating_sub(dflash_window)
    } else {
        total_len
    };
    let mut off = 0usize;
    let mut last_tok = 0u32;
    while off < total_len {
        let end = (off + chunk_sz).min(total_len);
        let slice = &tokens[off..end];
        let is_last = end == total_len;
        let need_dflash = dflash_window > 0 && end > dflash_start_off;
        let segs = [(seq_slot, start_pos + off, slice.len(), is_last)];
        let toks = tp_prefill_batch_chunks(
            target,
            slice,
            &segs,
            need_dflash,
            on_dflash_chunk.as_mut().map(|cb| {
                let kv_off = start_pos + off;
                let t = slice.len();
                move |d_feats: *const std::ffi::c_void, _tot: usize, st: fuego_kernels::CudaStream| {
                    cb(d_feats, t, kv_off, st);
                }
            }),
        );
        if is_last {
            last_tok = toks[0];
        }
        off = end;
    }
    last_tok
}

pub fn tp_prefill_batch_chunks<F: FnMut(*const std::ffi::c_void, usize, fuego_kernels::CudaStream)>(
    target: &mut MuseGlimmerRunner,
    tokens: &[u32],
    segs: &[(usize, usize, usize, bool)],
    capture_dflash: bool,
    on_dflash: Option<F>,
) -> Vec<u32> {
    assert!(!tokens.is_empty() && tokens.len() <= 2048 && !segs.is_empty() && segs.len() <= 16);
    if target.tp_size >= 2 {
        let mut c = TpCtrl::new(
            5,
            tokens.len() as u32,
            segs.len() as i32,
            if capture_dflash { 1 } else { 0 },
        );
        c.tokens[..tokens.len()].copy_from_slice(tokens);
        for (i, &(slot, start_pos, len, want_tok)) in segs.iter().enumerate() {
            c.segs[i] = [slot as u32, start_pos as u32, len as u32, if want_tok { 1 } else { 0 }];
        }
        send_ctrl_target(target, &c);
    }
    target.prefill_batch_chunks(tokens, segs, capture_dflash, on_dflash)
}

pub fn send_prefill_slot_ctrl(
    target: &mut MuseGlimmerRunner,
    seq_slot: usize,
    tokens: &[u32],
    start_pos: usize,
    capture_dflash: bool,
) {
    if target.tp_size < 2 {
        return;
    }
    assert!(tokens.len() <= 2048, "use tp_prefill_slot_with_dflash for multi-chunk TP prefill");
    let cap_flag = ((seq_slot as u32) << 8) | if capture_dflash { 1 } else { 0 };
    let mut c = TpCtrl::new(1, tokens.len() as u32, start_pos as i32, cap_flag);
    c.tokens[..tokens.len()].copy_from_slice(tokens);
    send_ctrl_target(target, &c);
}

pub fn send_prefill_ctrl(target: &mut MuseGlimmerRunner, tokens: &[u32], start_pos: usize, capture_dflash: bool) {
    send_prefill_slot_ctrl(target, 0, tokens, start_pos, capture_dflash);
}

pub fn send_batch_ctrl(
    target: &mut MuseGlimmerRunner,
    tok_ids: &[u32],
    pos_ids: &[i32],
    seq_ids: &[i32],
    seq_prefix_lens: &[i32],
    seq_local_idx: &[i32],
    capture_dflash: bool,
) {
    if target.tp_size < 2 {
        return;
    }
    let b = tok_ids.len();
    assert!(b <= 128);
    let mut c = TpCtrl::new(4, b as u32, 0, if capture_dflash { 1 } else { 0 });
    for i in 0..b {
        c.tokens[i] = tok_ids[i];
        c.tokens[128 + i] = pos_ids[i] as u32;
        c.tokens[256 + i] = seq_ids[i] as u32;
        c.tokens[384 + i] = seq_prefix_lens[i] as u32;
        c.tokens[512 + i] = seq_local_idx[i] as u32;
    }
    send_ctrl_target(target, &c);
}

fn run_bench1(model_dir: &str, draft_dir: &str, prompt: &[u32], n_gen: usize) {
    let mut target = MuseGlimmerRunner::load(model_dir, 4096, 1024).expect("load target");
    let mut drafter = DFlash2Runner::load(draft_dir, 4096, 1024).expect("load dflash2");
    target.capture_t1_graph();
    target.capture_t16_block_graph();
    target.capture_t16_tree_graph();
    drafter.capture_draft_graph(&target.embed, &target.lm_head, target.cfg.output_multiplier, target.cfg.final_logit_softcap, target.stream);

    let p_paris = [200000u32, 954, 7963, 323, 11698, 373];
    let (tok_p, logits_p) = target.prefill(&p_paris, false);
    println!(
        "TP1 parity check: tok={} (expected 13796), logit={:.3} (expected 17.674)",
        tok_p, logits_p[13796]
    );
    assert_eq!(tok_p, 13796);

    let (mut cur, _) = target.prefill(prompt, false);
    let mut ar_tokens = vec![cur];
    let t_ar = Instant::now();
    for step in 0..(n_gen - 1) {
        cur = target.decode_step_greedy(cur, (prompt.len() + step) as i32);
        ar_tokens.push(cur);
    }
    let dt_ar = t_ar.elapsed().as_secs_f64();
    println!(
        "\n=== 1-SPARK AR (CUDA Graph) ===\n{} tokens in {:.3}s = {:.2} tok/s ({:.2} ms/tok)",
        ar_tokens.len(),
        dt_ar,
        ar_tokens.len() as f64 / dt_ar,
        dt_ar * 1000.0 / ar_tokens.len() as f64
    );

    drafter.reset();
    let (first_tok, _) = target.prefill(prompt, true);
    drafter.ingest_context(target.d_dflash_feats.ptr, prompt.len(), prompt.len(), 0, target.stream);

    let mut spec_tokens = vec![first_tok];
    let mut cur_tok = first_tok;
    let mut kv_len = prompt.len();
    let mut rounds = 0usize;
    let mut total_acc = 0usize;
    let mut draft_ms = 0.0f64;
    let mut verify_ms = 0.0f64;

    let t_spec = Instant::now();
    while spec_tokens.len() < n_gen {
        let td0 = Instant::now();
        let (blk, _, _) = drafter.draft_block_from_target(&target, cur_tok, kv_len, false);
        draft_ms += td0.elapsed().as_secs_f64() * 1000.0;

        let tv0 = Instant::now();
        let target_preds = target.verify_block_greedy(&blk, kv_len as i32, true);
        verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;

        let mut n_match = 0usize;
        for i in 0..(blk.len() - 1) {
            if blk[i + 1] == target_preds[i] {
                n_match += 1;
            } else {
                break;
            }
        }
        let n_commit = n_match + 1;
        drafter.ingest_context(target.d_dflash_feats.ptr, blk.len(), n_commit, kv_len, target.stream);

        for i in 1..=n_match {
            if spec_tokens.len() < n_gen {
                spec_tokens.push(blk[i]);
            }
        }
        let next_tok = target_preds[n_match];
        if spec_tokens.len() < n_gen {
            spec_tokens.push(next_tok);
        }
        cur_tok = next_tok;
        kv_len += n_commit;
        rounds += 1;
        total_acc += n_commit;
    }
    let dt_spec = t_spec.elapsed().as_secs_f64();
    println!(
        "\n=== 1-SPARK DFLASH2 SPEC (T=16 Graph) ===\n{} tokens in {:.3}s = {:.2} tok/s ({:.2}x AR) | rounds={} | avg_tok/round={:.2} | draft={:.2}ms verify={:.2}ms | EXACT_MATCH_AR={}",
        spec_tokens.len(),
        dt_spec,
        spec_tokens.len() as f64 / dt_spec,
        (spec_tokens.len() as f64 / dt_spec) / (ar_tokens.len() as f64 / dt_ar),
        rounds,
        total_acc as f64 / rounds as f64,
        draft_ms / rounds as f64,
        verify_ms / rounds as f64,
        spec_tokens == ar_tokens
    );

    // UniVer lossless sampled tree (T=0.6)
    drafter.reset();
    let (first_tok, _) = target.prefill(prompt, true);
    drafter.ingest_context(target.d_dflash_feats.ptr, prompt.len(), prompt.len(), 0, target.stream);
    let mut tree_tokens = vec![first_tok];
    let mut cur_tok = first_tok;
    let mut kv_len = prompt.len();
    let mut rounds = 0usize;
    let mut total_acc = 0usize;
    let mut rng_state: u64 = 0x1234_5678_9ABC_DEF0;
    let mut rng_u01 = || -> f64 {
        rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng_state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };
    let t_tree = Instant::now();
    while tree_tokens.len() < n_gen {
        let (blk, _unary, ids) = drafter.draft_block_from_target(&target, cur_tok, kv_len, false);
        let mut tokens = Vec::with_capacity(16);
        let mut parents: Vec<Option<usize>> = Vec::with_capacity(16);
        tokens.push(blk[0]);
        parents.push(None);
        for d in 1..=11 {
            tokens.push(blk[d]);
            parents.push(Some(d - 1));
        }
        for d in 1..=4 {
            tokens.push(ids[d][1]);
            parents.push(Some(d - 1));
        }
        let tree = DraftTree { tokens, parents };
        let (res, path) = target.verify_tree_univer(&tree, kv_len as i32, 0.6, &mut rng_u01);
        let n_commit = path.len();
        let contig_len = path.iter().enumerate().take_while(|&(i, &n)| i == n).count().max(1);
        drafter.ingest_context(target.d_dflash_feats.ptr, 16, contig_len, kv_len, target.stream);

        for &tok in &res.accepted_tokens {
            if tree_tokens.len() < n_gen {
                tree_tokens.push(tok);
            }
        }
        if tree_tokens.len() < n_gen {
            tree_tokens.push(res.bonus_token);
        }
        cur_tok = res.bonus_token;
        kv_len += n_commit;
        rounds += 1;
        total_acc += n_commit;
    }
    let dt_tree = t_tree.elapsed().as_secs_f64();
    println!(
        "\n=== 1-SPARK UNIVER LOSSLESS SAMPLED TREE (T=0.6) ===\n{} tokens in {:.3}s = {:.2} tok/s ({:.2}x AR) | rounds={} | avg_tok/round={:.2}",
        tree_tokens.len(),
        dt_tree,
        tree_tokens.len() as f64 / dt_tree,
        (tree_tokens.len() as f64 / dt_tree) / (ar_tokens.len() as f64 / dt_ar),
        rounds,
        total_acc as f64 / rounds as f64
    );
}

#[allow(clippy::too_many_arguments)]
fn run_tp2(
    model_dir: &str,
    draft_dir: &str,
    rank: usize,
    addr: &str,
    port: u16,
    dev0: &str,
    gid0: i32,
    dev1: &str,
    gid1: i32,
    saguaro_cfg: Option<(&str, u16, &str, i32, &str, i32)>,
    prompt: &[u32],
    n_gen: usize,
    max_seq: usize,
) {
    let max_payload = 32 * 1024 * 1024;
    let peer = RdmaPeer::connect(rank == 0, addr, port, dev0, gid0, Some((dev1, gid1)), max_payload)
        .expect("RDMA TP2 connect failed");
    println!("[TP2 rank {}] Dual-rail 200GbE RoCEv2 connected ({} + {})!", rank, dev0, dev1);

    let muse_slots: usize = std::env::var("FUEGO_MUSE_SLOTS").ok().and_then(|s| s.parse().ok()).unwrap_or(16).clamp(1, 16);
    let mut target = MuseGlimmerRunner::load_tp_group(model_dir, max_seq, 2048, muse_slots, rank, 2, Some(peer), None)
        .expect("load TP2 target");
    target.capture_t1_graph();
    target.capture_t16_block_graph();
    target.capture_batch_graph(16, true);

    let p_paris = [200000u32, 954, 7963, 323, 11698, 373];
    let (tok_p, logits_p) = target.prefill(&p_paris, false);
    if rank == 0 {
        println!(
            "TP2 parity check: tok={} (expected 13796), logit={:.3} (expected 17.674)",
            tok_p, logits_p[13796]
        );
    }
    assert_eq!(tok_p, 13796);

    if rank == 1 {
        loop {
            let ctrl = recv_ctrl(target.rdma.as_mut().unwrap());
            match ctrl.cmd {
                1 => {
                    let seq_slot = (ctrl.capture_dflash >> 8) as usize;
                    let slice = &ctrl.tokens[..ctrl.count as usize];
                    let _ = target.prefill_slot_with_dflash::<fn(*const std::ffi::c_void, usize, usize, fuego_kernels::CudaStream)>(
                        seq_slot, slice, ctrl.prefix_len as usize, 0, false, None,
                    );
                }
                2 => {
                    let _ = target.decode_step_greedy(ctrl.tokens[0], ctrl.prefix_len);
                }
                3 => {
                    let slice = &ctrl.tokens[..ctrl.count as usize];
                    let _ = target.verify_block_greedy(slice, ctrl.prefix_len, (ctrl.capture_dflash & 1) != 0);
                }
                4 => {
                    let b = ctrl.count as usize;
                    let tok_ids: Vec<u32> = (0..b).map(|i| ctrl.tokens[i]).collect();
                    let pos_ids: Vec<i32> = (0..b).map(|i| ctrl.tokens[128 + i] as i32).collect();
                    let seq_ids: Vec<i32> = (0..b).map(|i| ctrl.tokens[256 + i] as i32).collect();
                    let seq_pfxs: Vec<i32> = (0..b).map(|i| ctrl.tokens[384 + i] as i32).collect();
                    let seq_locs: Vec<i32> = (0..b).map(|i| ctrl.tokens[512 + i] as i32).collect();
                    let _ = target.decode_batch_greedy(&tok_ids, &pos_ids, &seq_ids, &seq_pfxs, &seq_locs, (ctrl.capture_dflash & 1) != 0);
                }
                5 => {
                    let n_tok = ctrl.count as usize;
                    let n_seg = ctrl.prefix_len as usize;
                    let mut segs = Vec::with_capacity(n_seg);
                    for i in 0..n_seg {
                        let s = ctrl.segs[i];
                        segs.push((s[0] as usize, s[1] as usize, s[2] as usize, s[3] != 0));
                    }
                    let _ = target.prefill_batch_chunks::<fn(*const std::ffi::c_void, usize, fuego_kernels::CudaStream)>(
                        &ctrl.tokens[..n_tok], &segs, false, None,
                    );
                }
                6 => {
                    let temp = f32::from_bits(ctrl.tokens[0]);
                    let top_p = f32::from_bits(ctrl.tokens[1]);
                    let _ = target.sample_nucleus_from_last_logits(ctrl.count as usize, temp, top_p);
                }
                7 => {
                    let slice = &ctrl.tokens[..ctrl.count as usize];
                    let _ = target.prompt_logprobs_for_chunk(slice);
                }
                99 => break,
                _ => panic!("unknown TP2 cmd {}", ctrl.cmd),
            }
        }
        println!("[TP2 rank 1] Clean exit.");
        return;
    }

    // Rank 0 coordinator
    send_prefill_ctrl(&mut target, prompt, 0, false);
    let (mut cur, _) = target.prefill_slot_with_dflash::<fn(*const std::ffi::c_void, usize, usize, fuego_kernels::CudaStream)>(
        0, prompt, 0, 0, false, None,
    );
    let mut ar_tokens = vec![cur];
    let t_ar = Instant::now();
    for step in 0..(n_gen - 1) {
        let mut c = TpCtrl::new(2, 1, (prompt.len() + step) as i32, 0);
        c.tokens[0] = cur;
        send_ctrl(target.rdma.as_mut().unwrap(), &c);
        cur = target.decode_step_greedy(cur, (prompt.len() + step) as i32);
        ar_tokens.push(cur);
    }
    let dt_ar = t_ar.elapsed().as_secs_f64();
    println!(
        "\n=== 2-SPARK TP2 AR (Dual-Rail 196Gbps RoCEv2 + Split Graphs) ===\n{} tokens in {:.3}s = {:.2} tok/s ({:.2} ms/tok)",
        ar_tokens.len(),
        dt_ar,
        ar_tokens.len() as f64 / dt_ar,
        dt_ar * 1000.0 / ar_tokens.len() as f64
    );

    if let Some((s_ip, s_port, s_d0, s_g0, s_d1, s_g1)) = saguaro_cfg {
        let mut sag = SaguaroClient::connect_server(s_ip, s_port, s_d0, s_g0, Some((s_d1, s_g1)))
            .expect("Saguaro server bind failed");
        println!("[TP2+Saguaro] Connected to saguaro-worker Dual-Drafter Saguaro worker ({} + {})!", s_d0, s_d1);
        let mut drafter = DFlash2Runner::load(draft_dir, 4096, 384).expect("load local dflash2");
        let full_lm_head = Nvfp4Linear::load(&SafetensorsStore::open(model_dir).unwrap(), "lm_head").expect("load full lm_head");
        drafter.capture_draft_graph(&target.embed, &full_lm_head, target.cfg.output_multiplier, target.cfg.final_logit_softcap, target.stream);

        send_prefill_ctrl(&mut target, prompt, 0, true);
        let (first_tok, _) = target.prefill_slot_with_dflash::<fn(*const std::ffi::c_void, usize, usize, fuego_kernels::CudaStream)>(
            0, prompt, 0, prompt.len(), false, None,
        );
        drafter.reset();
        drafter.ingest_context(target.d_dflash_feats.ptr, prompt.len(), prompt.len(), 0, target.stream);

        let mut spec_tokens = vec![first_tok];
        let mut kv_len = prompt.len();
        let mut rounds = 0u32;
        let mut total_acc = 0usize;
        let mut draft_stall_ms = 0.0f64;
        let mut verify_ms = 0.0f64;

        let t_spec = Instant::now();
        let td0 = Instant::now();
        let (mut blk, _, _) = drafter.draft_block(
            &target.embed, &full_lm_head, target.cfg.output_multiplier, target.cfg.final_logit_softcap,
            target.stream, first_tok, kv_len, false,
        );
        sag.start_sequence(
            target.d_dflash_feats.ptr, prompt.len(), 0, blk[15], target.cfg.hidden_size, target.stream,
        );
        draft_stall_ms += td0.elapsed().as_secs_f64() * 1000.0;

        while spec_tokens.len() < n_gen {
            let tv0 = Instant::now();
            let mut c = TpCtrl::new(3, blk.len() as u32, kv_len as i32, 1);
            c.tokens[..blk.len()].copy_from_slice(&blk);
            send_ctrl(target.rdma.as_mut().unwrap(), &c);
            let hidden_sz = target.cfg.hidden_size;
            let blk_len = blk.len();
            let cur_kv = kv_len;
            let target_preds = target.verify_block_greedy_with_hook(
                &blk,
                kv_len as i32,
                true,
                Some(|d_feats: *const std::ffi::c_void, st: fuego_kernels::CudaStream| {
                    sag.push_features(d_feats, blk_len, cur_kv, false, hidden_sz, st);
                }),
            );
            verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;

            let mut n_match = 0usize;
            for i in 0..(blk.len() - 1) {
                if blk[i + 1] == target_preds[i] {
                    n_match += 1;
                } else {
                    break;
                }
            }
            let n_commit = n_match + 1;
            drafter.ingest_context(target.d_dflash_feats.ptr, blk.len(), n_commit, kv_len, target.stream);
            for i in 1..=n_match {
                if spec_tokens.len() < n_gen {
                    spec_tokens.push(blk[i]);
                }
            }
            let next_tok = target_preds[n_match];
            if spec_tokens.len() < n_gen {
                spec_tokens.push(next_tok);
            }

            kv_len += n_commit;
            total_acc += n_commit;

            if spec_tokens.len() < n_gen {
                let td1 = Instant::now();
                let next_blk = if let Some(hit_blk) = sag.try_take_hit(kv_len, next_tok, rounds) {
                    hit_blk
                } else {
                    let (b, _, _) = drafter.draft_block(
                        &target.embed, &full_lm_head, target.cfg.output_multiplier, target.cfg.final_logit_softcap,
                        target.stream, next_tok, kv_len, false,
                    );
                    b
                };
                sag.notify_round_start(kv_len, next_blk[15], rounds + 1);
                draft_stall_ms += td1.elapsed().as_secs_f64() * 1000.0;
                blk = next_blk;
            } else {
                sag.finish_sequence();
            }
            rounds += 1;
        }
        let dt_spec = t_spec.elapsed().as_secs_f64();
        let hits = sag.total_hits();
        let hit_rate = if hits + sag.misses > 0 {
            100.0 * hits as f64 / (hits + sag.misses) as f64
        } else {
            0.0
        };
        println!(
            "\n=== 3-SPARK TP2 + 3-TIER EARLY LAYER-49 SAGUARO (rank0+rank1+rank2) ===\n{} tokens in {:.3}s = {:.2} tok/s ({:.2}x TP2-AR) | rounds={} | avg_tok/round={:.2} | hits={} (T1={} T2={})/{} ({:.1}%) | draft_stall={:.2}ms verify={:.2}ms | EXACT_MATCH_AR={}",
            spec_tokens.len(),
            dt_spec,
            spec_tokens.len() as f64 / dt_spec,
            (spec_tokens.len() as f64 / dt_spec) / (ar_tokens.len() as f64 / dt_ar),
            rounds,
            total_acc as f64 / rounds as f64,
            hits,
            sag.tier1_hits,
            sag.tier2_hits,
            hits + sag.misses,
            hit_rate,
            draft_stall_ms / rounds as f64,
            verify_ms / rounds as f64,
            spec_tokens == ar_tokens
        );
        sag.shutdown();
    } else {
        let mut drafter = DFlash2Runner::load(draft_dir, 4096, 256).expect("load dflash2");
        let full_lm_head = Nvfp4Linear::load(&SafetensorsStore::open(model_dir).unwrap(), "lm_head").expect("load full lm_head");
        drafter.capture_draft_graph(&target.embed, &full_lm_head, target.cfg.output_multiplier, target.cfg.final_logit_softcap, target.stream);

        drafter.reset();
        send_prefill_ctrl(&mut target, prompt, 0, true);
        let (first_tok, _) = target.prefill_slot_with_dflash::<fn(*const std::ffi::c_void, usize, usize, fuego_kernels::CudaStream)>(
            0, prompt, 0, prompt.len(), false, None,
        );
        drafter.ingest_context(target.d_dflash_feats.ptr, prompt.len(), prompt.len(), 0, target.stream);

        let mut spec_tokens = vec![first_tok];
        let mut cur_tok = first_tok;
        let mut kv_len = prompt.len();
        let mut rounds = 0usize;
        let mut total_acc = 0usize;
        let mut draft_ms = 0.0f64;
        let mut verify_ms = 0.0f64;

        let t_spec = Instant::now();
        while spec_tokens.len() < n_gen {
            let td0 = Instant::now();
            let (blk, _, _) = drafter.draft_block(
                &target.embed, &full_lm_head,
                target.cfg.output_multiplier, target.cfg.final_logit_softcap,
                target.stream, cur_tok, kv_len, false,
            );
            draft_ms += td0.elapsed().as_secs_f64() * 1000.0;

            let tv0 = Instant::now();
            let mut c = TpCtrl::new(3, blk.len() as u32, kv_len as i32, 1);
            c.tokens[..blk.len()].copy_from_slice(&blk);
            send_ctrl(target.rdma.as_mut().unwrap(), &c);
            let target_preds = target.verify_block_greedy(&blk, kv_len as i32, true);
            verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;

            let mut n_match = 0usize;
            for i in 0..(blk.len() - 1) {
                if blk[i + 1] == target_preds[i] {
                    n_match += 1;
                } else {
                    break;
                }
            }
            let n_commit = n_match + 1;
            drafter.ingest_context(target.d_dflash_feats.ptr, blk.len(), n_commit, kv_len, target.stream);

            for i in 1..=n_match {
                if spec_tokens.len() < n_gen {
                    spec_tokens.push(blk[i]);
                }
            }
            let next_tok = target_preds[n_match];
            if spec_tokens.len() < n_gen {
                spec_tokens.push(next_tok);
            }
            cur_tok = next_tok;
            kv_len += n_commit;
            rounds += 1;
            total_acc += n_commit;
        }
        let dt_spec = t_spec.elapsed().as_secs_f64();
        println!(
            "\n=== 2-SPARK TP2 + DFLASH2 SPEC (Split Graphs) ===\n{} tokens in {:.3}s = {:.2} tok/s ({:.2}x TP2-AR) | rounds={} | avg_tok/round={:.2} | draft={:.2}ms verify={:.2}ms | EXACT_MATCH_AR={}",
            spec_tokens.len(),
            dt_spec,
            spec_tokens.len() as f64 / dt_spec,
            (spec_tokens.len() as f64 / dt_spec) / (ar_tokens.len() as f64 / dt_ar),
            rounds,
            total_acc as f64 / rounds as f64,
            draft_ms / rounds as f64,
            verify_ms / rounds as f64,
            spec_tokens == ar_tokens
        );
    }

    let exit_c = TpCtrl::new(99, 0, 0, 0);
    send_ctrl(target.rdma.as_mut().unwrap(), &exit_c);
}

fn run_longctx(model_dir: &str, draft_dir: &str) {
    let tok_path = format!("{}/tokenizer.json", model_dir);
    let tokenizer = tokenizers::Tokenizer::from_file(&tok_path).expect("load tokenizer.json");

    let max_seq = 131072usize;
    let mut target = MuseGlimmerRunner::load(model_dir, max_seq, 1024).expect("load 128k target");
    let mut drafter = DFlash2Runner::load(draft_dir, max_seq, 1024).expect("load dflash2");
    target.capture_t1_graph();
    target.capture_t16_block_graph();
    drafter.capture_draft_graph(
        &target.embed,
        &target.lm_head,
        target.cfg.output_multiplier,
        target.cfg.final_logit_softcap,
        target.stream,
    );

    // 1. Short prompt parity with NVFP4 Global KV cache
    let p_paris = [200000u32, 954, 7963, 323, 11698, 373];
    let (tok_p, logits_p) = target.prefill(&p_paris, false);
    println!(
        "[LongCtx NVFP4-KV Parity] tok={} (expected 13796), logit={:.3} (BF16 ref 17.674)",
        tok_p, logits_p[13796]
    );
    assert_eq!(tok_p, 13796, "NVFP4 global KV parity failed on Paris prompt!");

    // 2. Real Needle-in-a-Haystack + Prefill & Decode Speed at 4k, 16k, 37k, 64k, and 120k tokens!
    let filler = "The harbor logs from Harbor record steady trade winds, calm morning tides, cargo manifests, vessel maintenance notes, and routine weather observations across the northern coast of the coast. ";
    let filler_ids = tokenizer.encode(filler, false).unwrap().get_ids().to_vec();

    for &(target_ctx, needle_code, depth_pct) in &[
        (4096usize, "AMBER-FALCON-4821", 50usize),
        (16384, "COBALT-RIVER-7394", 40),
        (37320, "EMERALD-PEAK-2956", 50),
        (65536, "CRIMSON-ORBIT-8613", 35),
        (120000, "SAPPHIRE-TIDAL-5190", 45),
    ] {
        let sys_prefix = "<|begin_of_text|><|start|>system<|message|>You are a helpful assistant. Reasoning strength: 0.\n\nUse the appropriate recipient for each message:\n\n- \"user\": final response to the user.\n\n# Valid recipients: \"user\".<|eot|><|start|>user<|message|>Read the following archive carefully and find the secret vault passkey hidden inside it.\n\n";
        let needle_txt = format!("\n[IMPORTANT ARCHIVE ENTRY] The secret vault passkey is {}. Remember this exact passkey.\n", needle_code);
        let question_txt = "\n\nQuestion: What is the exact secret vault passkey mentioned in the archive above? State the passkey clearly on the first line, then write a brief 3-sentence summary of the Harbor harbor logs.<|eot|><|start|>assistant to=user<|message|>";

        let pre_ids = tokenizer.encode(sys_prefix, false).unwrap().get_ids().to_vec();
        let needle_ids = tokenizer.encode(needle_txt, false).unwrap().get_ids().to_vec();
        let q_ids = tokenizer.encode(question_txt, false).unwrap().get_ids().to_vec();

        let overhead = pre_ids.len() + needle_ids.len() + q_ids.len();
        let need_filler = target_ctx.saturating_sub(overhead);
        let before_needle = (need_filler * depth_pct) / 100;

        let mut prompt_ids = Vec::with_capacity(target_ctx + 64);
        prompt_ids.extend_from_slice(&pre_ids);
        while prompt_ids.len() < pre_ids.len() + before_needle {
            prompt_ids.extend_from_slice(&filler_ids);
        }
        let needle_pos = prompt_ids.len();
        prompt_ids.extend_from_slice(&needle_ids);
        while prompt_ids.len() + q_ids.len() < target_ctx {
            prompt_ids.extend_from_slice(&filler_ids);
        }
        prompt_ids.extend_from_slice(&q_ids);

        let p_len = prompt_ids.len();
        drafter.reset();
        let tp0 = Instant::now();
        let (first_tok, _) = target.prefill_slot_with_dflash(
            0,
            &prompt_ids,
            0,
            2048,
            false,
            Some(|d_feats: *const std::ffi::c_void, t: usize, kv_off: usize, st: fuego_kernels::CudaStream| {
                drafter.ingest_context(d_feats, t, t, kv_off, st);
            }),
        );
        let prefill_s = tp0.elapsed().as_secs_f64();

        // Generate up to 96 tokens with DFlash2 spec decode (stopping cleanly on EOS!)
        let n_gen = 96usize;
        let mut out_ids = vec![first_tok];
        let mut cur_tok = first_tok;
        let mut kv_len = p_len;
        let mut rounds = 0usize;
        let mut total_acc = 0usize;
        let td0 = Instant::now();
        while out_ids.len() < n_gen {
            let (blk, _, _) = drafter.draft_block_from_target(&target, cur_tok, kv_len, false);
            let target_preds = target.verify_block_greedy(&blk, kv_len as i32, true);
            let mut n_match = 0usize;
            for i in 0..(blk.len() - 1) {
                if blk[i + 1] == target_preds[i] {
                    n_match += 1;
                } else {
                    break;
                }
            }
            let n_commit = n_match + 1;
            drafter.ingest_context(target.d_dflash_feats.ptr, blk.len(), n_commit, kv_len, target.stream);
            let mut hit_eos = false;
            for i in 1..=n_match {
                if blk[i] == 200001 || blk[i] == 200008 { hit_eos = true; break; }
                if out_ids.len() < n_gen {
                    out_ids.push(blk[i]);
                }
            }
            let next_tok = target_preds[n_match];
            if !hit_eos {
                if next_tok == 200001 || next_tok == 200008 {
                    hit_eos = true;
                } else if out_ids.len() < n_gen {
                    out_ids.push(next_tok);
                }
            }
            cur_tok = next_tok;
            kv_len += n_commit;
            rounds += 1;
            total_acc += n_commit;
            if hit_eos { break; }
        }
        let dec_s = td0.elapsed().as_secs_f64();
        let decoded = tokenizer.decode(&out_ids, true).unwrap_or_default();
        let first_line = decoded.lines().next().unwrap_or("").trim().to_string();
        let hit = decoded.contains(needle_code);
        println!(
            "[LongCtx {:5} tok | needle@{:5}] prefill={:6.2}s ({:6.0} tok/s) | DFlash2={:6.2} tok/s ({:.2} tok/rnd) | RECALL={} | out={:?}",
            p_len,
            needle_pos,
            prefill_s,
            p_len as f64 / prefill_s,
            out_ids.len() as f64 / dec_s,
            total_acc as f64 / rounds.max(1) as f64,
            if hit { "PASS" } else { "FAIL" },
            &first_line[..first_line.len().min(60)]
        );
    }
}

fn connect_tp3_group(rank: usize, max_payload: usize) -> RdmaGroup {
    // 3-Spark Dual-Rail 196Gbps Hub/Star topology:
    //   rank 0 (rank0): hub connecting to rank 1 (rank1 via f1) and rank 2 (saguaro-worker via f0)
    let peers: Vec<Option<RdmaPeer>> = match rank {
        0 => {
            let p1 = RdmaPeer::connect(true, &std::env::var("FUEGO_HUB_IP1").unwrap_or_else(|_| "10.0.1.1".to_string()), 29701, "rocep1s0f1", 3, Some(("roceP2p1s0f1", 3)), max_payload)
                .expect("TP3 rank 0 -> rank1 failed");
            let p2 = RdmaPeer::connect(true, &std::env::var("FUEGO_HUB_IP2").unwrap_or_else(|_| "10.0.2.1".to_string()), 29702, "rocep1s0f0", 3, Some(("roceP2p1s0f0", 3)), max_payload)
                .expect("TP3 rank 0 -> saguaro-worker failed");
            vec![None, Some(p1), Some(p2)]
        }
        1 => {
            let p0 = RdmaPeer::connect(false, &std::env::var("FUEGO_HUB_IP1").unwrap_or_else(|_| "10.0.1.1".to_string()), 29701, "rocep1s0f1", 3, Some(("roceP2p1s0f1", 3)), max_payload)
                .expect("TP3 rank 1 (rank1) -> rank0 failed");
            vec![Some(p0), None, None]
        }
        2 => {
            let p0 = RdmaPeer::connect(false, &std::env::var("FUEGO_HUB_IP2").unwrap_or_else(|_| "10.0.2.1".to_string()), 29702, "rocep1s0f0", 3, Some(("roceP2p1s0f0", 3)), max_payload)
                .expect("TP3 rank 2 (saguaro-worker) -> rank0 failed");
            vec![Some(p0), None, None]
        }
        _ => panic!("TP3 rank must be 0, 1, or 2"),
    };
    RdmaGroup::new(rank, 3, Topology::DirectRing, peers)
}

fn run_tp3(model_dir: &str, draft_dir: &str, rank: usize, prompt: &[u32], n_gen: usize, max_seq: usize) {
    let max_payload = 32 * 1024 * 1024;
    let grp = connect_tp3_group(rank, max_payload);
    println!("[TP3 rank {}] Dual-rail 196Gbps 3-Spark group connected!", rank);

    let muse_slots: usize = std::env::var("FUEGO_MUSE_SLOTS").ok().and_then(|s| s.parse().ok()).unwrap_or(16).clamp(1, 16);
    let mut target = MuseGlimmerRunner::load_tp_group(model_dir, max_seq, 2048, muse_slots, rank, 3, None, Some(grp))
        .expect("load TP3 target");
    target.capture_t1_graph();
    target.capture_t16_block_graph();
    target.capture_batch_graph(16, true);

    let p_paris = [200000u32, 954, 7963, 323, 11698, 373];
    let (tok_p, logits_p) = target.prefill(&p_paris, false);
    if rank == 0 {
        println!(
            "TP3 parity check: tok={} (expected 13796), logit={:.3} (BF16 ref 17.674)",
            tok_p, logits_p[13796]
        );
    }
    assert_eq!(tok_p, 13796);

    if rank > 0 {
        loop {
            let ctrl = recv_ctrl_group(target.rdma_group.as_mut().unwrap());
            match ctrl.cmd {
                1 => {
                    let seq_slot = (ctrl.capture_dflash >> 8) as usize;
                    let slice = &ctrl.tokens[..ctrl.count as usize];
                    let _ = target.prefill_slot_with_dflash::<fn(*const std::ffi::c_void, usize, usize, fuego_kernels::CudaStream)>(
                        seq_slot, slice, ctrl.prefix_len as usize, 0, false, None,
                    );
                }
                2 => {
                    let _ = target.decode_step_greedy(ctrl.tokens[0], ctrl.prefix_len);
                }
                3 => {
                    let slice = &ctrl.tokens[..ctrl.count as usize];
                    let _ = target.verify_block_greedy(slice, ctrl.prefix_len, (ctrl.capture_dflash & 1) != 0);
                }
                4 => {
                    let b = ctrl.count as usize;
                    let tok_ids: Vec<u32> = (0..b).map(|i| ctrl.tokens[i]).collect();
                    let pos_ids: Vec<i32> = (0..b).map(|i| ctrl.tokens[128 + i] as i32).collect();
                    let seq_ids: Vec<i32> = (0..b).map(|i| ctrl.tokens[256 + i] as i32).collect();
                    let seq_pfxs: Vec<i32> = (0..b).map(|i| ctrl.tokens[384 + i] as i32).collect();
                    let seq_locs: Vec<i32> = (0..b).map(|i| ctrl.tokens[512 + i] as i32).collect();
                    let _ = target.decode_batch_greedy(&tok_ids, &pos_ids, &seq_ids, &seq_pfxs, &seq_locs, (ctrl.capture_dflash & 1) != 0);
                }
                5 => {
                    let n_tok = ctrl.count as usize;
                    let n_seg = ctrl.prefix_len as usize;
                    let mut segs = Vec::with_capacity(n_seg);
                    for i in 0..n_seg {
                        let s = ctrl.segs[i];
                        segs.push((s[0] as usize, s[1] as usize, s[2] as usize, s[3] != 0));
                    }
                    let _ = target.prefill_batch_chunks::<fn(*const std::ffi::c_void, usize, fuego_kernels::CudaStream)>(
                        &ctrl.tokens[..n_tok], &segs, false, None,
                    );
                }
                6 => {
                    let temp = f32::from_bits(ctrl.tokens[0]);
                    let top_p = f32::from_bits(ctrl.tokens[1]);
                    let _ = target.sample_nucleus_from_last_logits(ctrl.count as usize, temp, top_p);
                }
                7 => {
                    let slice = &ctrl.tokens[..ctrl.count as usize];
                    let _ = target.prompt_logprobs_for_chunk(slice);
                }
                99 => break,
                _ => panic!("unknown TP3 cmd {}", ctrl.cmd),
            }
        }
        println!("[TP3 rank {}] Clean exit.", rank);
        return;
    }

    // Rank 0 coordinator: TP3 AR + TP3 DFlash2 benchmark
    send_prefill_ctrl(&mut target, prompt, 0, false);
    let (mut cur, _) = target.prefill_slot_with_dflash::<fn(*const std::ffi::c_void, usize, usize, fuego_kernels::CudaStream)>(
        0, prompt, 0, 0, false, None,
    );
    let mut ar_tokens = vec![cur];
    let t_ar = Instant::now();
    for step in 0..(n_gen - 1) {
        let mut c = TpCtrl::new(2, 1, (prompt.len() + step) as i32, 0);
        c.tokens[0] = cur;
        send_ctrl_target(&mut target, &c);
        cur = target.decode_step_greedy(cur, (prompt.len() + step) as i32);
        ar_tokens.push(cur);
    }
    let dt_ar = t_ar.elapsed().as_secs_f64();
    println!(
        "\n=== 3-SPARK TP3 AR (rank0+rank1+rank2 Split Graphs) ===\n{} tokens in {:.3}s = {:.2} tok/s ({:.2} ms/tok)",
        ar_tokens.len(), dt_ar, ar_tokens.len() as f64 / dt_ar, dt_ar * 1000.0 / ar_tokens.len() as f64
    );

    let mut drafter = DFlash2Runner::load(draft_dir, max_seq, 384).expect("load dflash2");
    let full_lm_head = Nvfp4Linear::load(&SafetensorsStore::open(model_dir).unwrap(), "lm_head").expect("load full lm_head");
    drafter.capture_draft_graph(&target.embed, &full_lm_head, target.cfg.output_multiplier, target.cfg.final_logit_softcap, target.stream);

    drafter.reset();
    send_prefill_ctrl(&mut target, prompt, 0, true);
    let (first_tok, _) = target.prefill_slot_with_dflash(
        0, prompt, 0, 2048, false,
        Some(|d_feats: *const std::ffi::c_void, t: usize, kv_off: usize, st: fuego_kernels::CudaStream| {
            drafter.ingest_context(d_feats, t, t, kv_off, st);
        }),
    );

    let mut spec_tokens = vec![first_tok];
    let mut cur_tok = first_tok;
    let mut kv_len = prompt.len();
    let mut rounds = 0usize;
    let mut total_acc = 0usize;
    let mut draft_ms = 0.0f64;
    let mut verify_ms = 0.0f64;

    let t_spec = Instant::now();
    while spec_tokens.len() < n_gen {
        let td0 = Instant::now();
        let (blk, _, _) = drafter.draft_block(
            &target.embed, &full_lm_head,
            target.cfg.output_multiplier, target.cfg.final_logit_softcap,
            target.stream, cur_tok, kv_len, false,
        );
        draft_ms += td0.elapsed().as_secs_f64() * 1000.0;

        let tv0 = Instant::now();
        let mut c = TpCtrl::new(3, blk.len() as u32, kv_len as i32, 1);
        c.tokens[..blk.len()].copy_from_slice(&blk);
        send_ctrl_target(&mut target, &c);
        let target_preds = target.verify_block_greedy(&blk, kv_len as i32, true);
        verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;

        let mut n_match = 0usize;
        for i in 0..(blk.len() - 1) {
            if blk[i + 1] == target_preds[i] { n_match += 1; } else { break; }
        }
        let n_commit = n_match + 1;
        drafter.ingest_context(target.d_dflash_feats.ptr, blk.len(), n_commit, kv_len, target.stream);

        for i in 1..=n_match {
            if spec_tokens.len() < n_gen { spec_tokens.push(blk[i]); }
        }
        let next_tok = target_preds[n_match];
        if spec_tokens.len() < n_gen { spec_tokens.push(next_tok); }
        cur_tok = next_tok;
        kv_len += n_commit;
        rounds += 1;
        total_acc += n_commit;
    }
    let dt_spec = t_spec.elapsed().as_secs_f64();
    println!(
        "\n=== 3-SPARK TP3 + DFLASH2 SPEC (rank0+rank1+rank2 Split Graphs) ===\n{} tokens in {:.3}s = {:.2} tok/s ({:.2}x TP3-AR) | rounds={} | avg_tok/round={:.2} | draft={:.2}ms verify={:.2}ms | EXACT_MATCH_AR={}",
        spec_tokens.len(), dt_spec, spec_tokens.len() as f64 / dt_spec,
        (spec_tokens.len() as f64 / dt_spec) / (ar_tokens.len() as f64 / dt_ar),
        rounds, total_acc as f64 / rounds as f64, draft_ms / rounds as f64, verify_ms / rounds as f64,
        spec_tokens == ar_tokens
    );

    let exit_c = TpCtrl::new(99, 0, 0, 0);
    send_ctrl_target(&mut target, &exit_c);
}

fn connect_tp4_switch_group(rank: usize, max_payload: usize) -> RdmaGroup {
    // Full-mesh 4-Spark Dual-Rail 200GbE Switch 1-Hop Direct topology (rank0, rank1, rank2, rank3, GID 5):
    //   rank 0 (rank0):   10.0.0.x, rocep1s0f1 + roceP2p1s0f1 (GID 5)
    //   rank 1 (rank1): 10.0.0.x, rocep1s0f1 + roceP2p1s0f1 (GID 5)
    //   rank 2 (rank2):    10.0.0.x, rocep1s0f0 + roceP2p1s0f0 (GID 5)
    //   rank 3 (rank3):    10.0.0.x, rocep1s0f0 + roceP2p1s0f0 (GID 5)
    let ips_env = std::env::var("FUEGO_TP4_IPS").unwrap_or_else(|_| "10.0.0.11,10.0.0.12,10.0.0.13,10.0.0.14".to_string());
    let ips: Vec<String> = ips_env.split(',').map(|s| s.trim().to_string()).collect();
    assert_eq!(ips.len(), 4, "FUEGO_TP4_IPS must contain 4 comma-separated IPs");
    let devs = [
        ("rocep1s0f1", "roceP2p1s0f1"),
        ("rocep1s0f1", "roceP2p1s0f1"),
        ("rocep1s0f0", "roceP2p1s0f0"),
        ("rocep1s0f0", "roceP2p1s0f0"),
    ];
    let (my_d0, my_d1) = devs[rank];
    let mut peers: Vec<Option<RdmaPeer>> = vec![None, None, None, None];
    for lo in 0..4 {
        for hi in (lo + 1)..4 {
            if rank == lo {
                let port = 29800 + (lo * 10 + hi) as u16;
                let p = RdmaPeer::connect(true, &ips[lo], port, my_d0, 5, Some((my_d1, 5)), max_payload)
                    .unwrap_or_else(|e| panic!("TP4 rank {} server->{} failed: {}", rank, hi, e));
                peers[hi] = Some(p);
            } else if rank == hi {
                let port = 29800 + (lo * 10 + hi) as u16;
                let p = RdmaPeer::connect(false, &ips[lo], port, my_d0, 5, Some((my_d1, 5)), max_payload)
                    .unwrap_or_else(|e| panic!("TP4 rank {} client->{} failed: {}", rank, lo, e));
                peers[lo] = Some(p);
            }
        }
    }
    RdmaGroup::new(rank, 4, Topology::Switch, peers)
}

fn run_tp4(model_dir: &str, draft_dir: &str, rank: usize, prompt: &[u32], n_gen: usize, max_seq: usize) {
    let max_payload = 32 * 1024 * 1024;
    let grp = connect_tp4_switch_group(rank, max_payload);
    println!("[TP4 rank {}] Full-mesh 4-Spark Switch 1-Hop Direct (dual-rail 200GbE GID 5) connected!", rank);

    let muse_slots: usize = std::env::var("FUEGO_MUSE_SLOTS").ok().and_then(|s| s.parse().ok()).unwrap_or(16).clamp(1, 16);
    let mut target = MuseGlimmerRunner::load_tp_group(model_dir, max_seq, 2048, muse_slots, rank, 4, None, Some(grp))
        .expect("load TP4 target");
    target.capture_t1_graph();
    target.capture_t16_block_graph();
    target.capture_batch_graph(16, true);

    let p_paris = [200000u32, 954, 7963, 323, 11698, 373];
    let (tok_p, logits_p) = target.prefill(&p_paris, false);
    if rank == 0 {
        println!(
            "TP4 parity check: tok={} (expected 13796), logit={:.3} (BF16 ref 17.674)",
            tok_p, logits_p[13796]
        );
    }
    assert_eq!(tok_p, 13796);

    if rank > 0 {
        loop {
            let ctrl = recv_ctrl_group(target.rdma_group.as_mut().unwrap());
            match ctrl.cmd {
                1 => {
                    let seq_slot = (ctrl.capture_dflash >> 8) as usize;
                    let slice = &ctrl.tokens[..ctrl.count as usize];
                    let _ = target.prefill_slot_with_dflash::<fn(*const std::ffi::c_void, usize, usize, fuego_kernels::CudaStream)>(
                        seq_slot, slice, ctrl.prefix_len as usize, 0, false, None,
                    );
                }
                2 => {
                    let _ = target.decode_step_greedy(ctrl.tokens[0], ctrl.prefix_len);
                }
                3 => {
                    let slice = &ctrl.tokens[..ctrl.count as usize];
                    let _ = target.verify_block_greedy(slice, ctrl.prefix_len, (ctrl.capture_dflash & 1) != 0);
                }
                4 => {
                    let b = ctrl.count as usize;
                    let tok_ids: Vec<u32> = (0..b).map(|i| ctrl.tokens[i]).collect();
                    let pos_ids: Vec<i32> = (0..b).map(|i| ctrl.tokens[128 + i] as i32).collect();
                    let seq_ids: Vec<i32> = (0..b).map(|i| ctrl.tokens[256 + i] as i32).collect();
                    let seq_pfxs: Vec<i32> = (0..b).map(|i| ctrl.tokens[384 + i] as i32).collect();
                    let seq_locs: Vec<i32> = (0..b).map(|i| ctrl.tokens[512 + i] as i32).collect();
                    let _ = target.decode_batch_greedy(&tok_ids, &pos_ids, &seq_ids, &seq_pfxs, &seq_locs, (ctrl.capture_dflash & 1) != 0);
                }
                5 => {
                    let n_tok = ctrl.count as usize;
                    let n_seg = ctrl.prefix_len as usize;
                    let mut segs = Vec::with_capacity(n_seg);
                    for i in 0..n_seg {
                        let s = ctrl.segs[i];
                        segs.push((s[0] as usize, s[1] as usize, s[2] as usize, s[3] != 0));
                    }
                    let _ = target.prefill_batch_chunks::<fn(*const std::ffi::c_void, usize, fuego_kernels::CudaStream)>(
                        &ctrl.tokens[..n_tok], &segs, false, None,
                    );
                }
                6 => {
                    let temp = f32::from_bits(ctrl.tokens[0]);
                    let top_p = f32::from_bits(ctrl.tokens[1]);
                    let _ = target.sample_nucleus_from_last_logits(ctrl.count as usize, temp, top_p);
                }
                7 => {
                    let slice = &ctrl.tokens[..ctrl.count as usize];
                    let _ = target.prompt_logprobs_for_chunk(slice);
                }
                99 => break,
                _ => panic!("unknown TP4 cmd {}", ctrl.cmd),
            }
        }
        println!("[TP4 rank {}] Clean exit.", rank);
        return;
    }

    // Rank 0 coordinator: TP4 AR + TP4 DFlash2 CLI benchmark
    send_prefill_ctrl(&mut target, prompt, 0, false);
    let (mut cur, _) = target.prefill_slot_with_dflash::<fn(*const std::ffi::c_void, usize, usize, fuego_kernels::CudaStream)>(
        0, prompt, 0, 0, false, None,
    );
    let mut ar_tokens = vec![cur];
    let t_ar = Instant::now();
    for step in 0..(n_gen - 1) {
        let mut c = TpCtrl::new(2, 1, (prompt.len() + step) as i32, 0);
        c.tokens[0] = cur;
        send_ctrl_target(&mut target, &c);
        cur = target.decode_step_greedy(cur, (prompt.len() + step) as i32);
        ar_tokens.push(cur);
    }
    let dt_ar = t_ar.elapsed().as_secs_f64();
    println!(
        "\n=== 4-SPARK TP4 AR (Switch 1-Hop Direct 200GbE + Fused Split Graphs) ===\n{} tokens in {:.3}s = {:.2} tok/s ({:.2} ms/tok)",
        ar_tokens.len(), dt_ar, ar_tokens.len() as f64 / dt_ar, dt_ar * 1000.0 / ar_tokens.len() as f64
    );

    let mut drafter = DFlash2Runner::load(draft_dir, max_seq, 512).expect("load dflash2");
    let full_lm_head = Nvfp4Linear::load(&SafetensorsStore::open(model_dir).unwrap(), "lm_head").expect("load full lm_head");
    drafter.capture_draft_graph(&target.embed, &full_lm_head, target.cfg.output_multiplier, target.cfg.final_logit_softcap, target.stream);

    drafter.reset();
    send_prefill_ctrl(&mut target, prompt, 0, true);
    let (first_tok, _) = target.prefill_slot_with_dflash(
        0, prompt, 0, 2048, false,
        Some(|d_feats: *const std::ffi::c_void, t: usize, kv_off: usize, st: fuego_kernels::CudaStream| {
            drafter.ingest_context(d_feats, t, t, kv_off, st);
        }),
    );

    let mut spec_tokens = vec![first_tok];
    let mut cur_tok = first_tok;
    let mut kv_len = prompt.len();
    let mut rounds = 0usize;
    let mut total_acc = 0usize;
    let mut draft_ms = 0.0f64;
    let mut verify_ms = 0.0f64;

    let t_spec = Instant::now();
    while spec_tokens.len() < n_gen {
        let td0 = Instant::now();
        let (blk, _, _) = drafter.draft_block(
            &target.embed, &full_lm_head,
            target.cfg.output_multiplier, target.cfg.final_logit_softcap,
            target.stream, cur_tok, kv_len, false,
        );
        draft_ms += td0.elapsed().as_secs_f64() * 1000.0;

        let tv0 = Instant::now();
        let mut c = TpCtrl::new(3, blk.len() as u32, kv_len as i32, 1);
        c.tokens[..blk.len()].copy_from_slice(&blk);
        send_ctrl_target(&mut target, &c);
        let target_preds = target.verify_block_greedy(&blk, kv_len as i32, true);
        verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;

        let mut n_match = 0usize;
        for i in 0..(blk.len() - 1) {
            if blk[i + 1] == target_preds[i] { n_match += 1; } else { break; }
        }
        let n_commit = n_match + 1;
        drafter.ingest_context(target.d_dflash_feats.ptr, blk.len(), n_commit, kv_len, target.stream);

        for i in 1..=n_match {
            if spec_tokens.len() < n_gen { spec_tokens.push(blk[i]); }
        }
        let next_tok = target_preds[n_match];
        if spec_tokens.len() < n_gen { spec_tokens.push(next_tok); }
        cur_tok = next_tok;
        kv_len += n_commit;
        rounds += 1;
        total_acc += n_commit;
    }
    let dt_spec = t_spec.elapsed().as_secs_f64();
    println!(
        "\n=== 4-SPARK TP4 + DFLASH2 SPEC (Switch 1-Hop Direct 200GbE) ===\n{} tokens in {:.3}s = {:.2} tok/s ({:.2}x TP4-AR) | rounds={} | avg_tok/round={:.2} | draft={:.2}ms verify={:.2}ms | EXACT_MATCH_AR={}",
        spec_tokens.len(), dt_spec, spec_tokens.len() as f64 / dt_spec,
        (spec_tokens.len() as f64 / dt_spec) / (ar_tokens.len() as f64 / dt_ar),
        rounds, total_acc as f64 / rounds as f64, draft_ms / rounds as f64, verify_ms / rounds as f64,
        spec_tokens == ar_tokens
    );

    let exit_c = TpCtrl::new(99, 0, 0, 0);
    send_ctrl_target(&mut target, &exit_c);
}

#[allow(clippy::too_many_arguments)]
fn run_serve(
    model_dir: &str,
    draft_dir: &str,
    tp_size: usize,
    max_seq: usize,
    http_bind: &str,
    addr: &str,
    port: u16,
    dev0: &str,
    gid0: i32,
    dev1: &str,
    gid1: i32,
    saguaro_cfg: Option<(&str, u16, &str, i32, &str, i32)>,
) {
    let muse_slots: usize = std::env::var("FUEGO_MUSE_SLOTS").ok().and_then(|s| s.parse().ok()).unwrap_or(16).clamp(1, 16);
    let target = if tp_size == 4 {
        let grp = connect_tp4_switch_group(0, 32 * 1024 * 1024);
        let mut t = MuseGlimmerRunner::load_tp_group(model_dir, max_seq, 2048, muse_slots, 0, 4, None, Some(grp)).expect("load TP4");
        t.capture_t1_graph();
        t.capture_t16_block_graph();
        t.capture_batch_graph(16, true);
        let p_paris = [200000u32, 954, 7963, 323, 11698, 373];
        let (tok_p, logits_p) = t.prefill(&p_paris, false);
        println!("Serve TP4 parity check: tok={} logit={:.3}", tok_p, logits_p[13796]);
        assert_eq!(tok_p, 13796);
        t
    } else if tp_size == 3 {
        let grp = connect_tp3_group(0, 32 * 1024 * 1024);
        let mut t = MuseGlimmerRunner::load_tp_group(model_dir, max_seq, 2048, muse_slots, 0, 3, None, Some(grp)).expect("load TP3");
        t.capture_t1_graph();
        t.capture_t16_block_graph();
        t.capture_batch_graph(16, true);
        let p_paris = [200000u32, 954, 7963, 323, 11698, 373];
        let (tok_p, logits_p) = t.prefill(&p_paris, false);
        println!("Serve TP3 parity check: tok={} logit={:.3}", tok_p, logits_p[13796]);
        assert_eq!(tok_p, 13796);
        t
    } else if tp_size == 2 {
        let peer = RdmaPeer::connect(true, addr, port, dev0, gid0, Some((dev1, gid1)), 32 * 1024 * 1024)
            .expect("RDMA TP2 connect failed");
        let mut t = MuseGlimmerRunner::load_tp_group(model_dir, max_seq, 2048, muse_slots, 0, 2, Some(peer), None).expect("load TP2");
        t.capture_t1_graph();
        t.capture_t16_block_graph();
        t.capture_batch_graph(16, true);
        let p_paris = [200000u32, 954, 7963, 323, 11698, 373];
        let (tok_p, logits_p) = t.prefill(&p_paris, false);
        println!("Serve TP2 parity check: tok={} logit={:.3}", tok_p, logits_p[13796]);
        assert_eq!(tok_p, 13796);
        t
    } else {
        let mut t = MuseGlimmerRunner::load_with_slots(model_dir, max_seq, 2048, muse_slots).expect("load TP1");
        t.capture_t1_graph();
        t.capture_t16_block_graph();
        t.capture_t16_tree_graph();
        t.capture_batch_graph(16, true);
        t
    };

    let mut d = DFlash2Runner::load_with_slots(draft_dir, max_seq, 2048, muse_slots).expect("load dflash2");
    let lm = if tp_size >= 2 {
        Some(Nvfp4Linear::load(&SafetensorsStore::open(model_dir).unwrap(), "lm_head").expect("load full lm_head"))
    } else {
        None
    };
    let lm_ref = lm.as_ref().unwrap_or(&target.lm_head);
    d.capture_draft_graph(&target.embed, lm_ref, target.cfg.output_multiplier, target.cfg.final_logit_softcap, target.stream);

    let saguaro = if let Some((s_ip, s_port, s_d0, s_g0, s_d1, s_g1)) = saguaro_cfg {
        let sag = SaguaroClient::connect_server(s_ip, s_port, s_d0, s_g0, Some((s_d1, s_g1)))
            .expect("Saguaro connect failed");
        println!("[serve] Connected to Dual-Drafter Saguaro worker on {}:{}", s_ip, s_port);
        Some(sag)
    } else {
        None
    };
    let (drafter, full_lm_head) = (Some(d), lm);

    let worker = EngineWorker {
        target,
        drafter,
        full_lm_head,
        saguaro,
        rng_state: 0x1234_5678_9ABC_DEF0,
        cached_tokens: Vec::new(),
        kv_high_water: 0,
        cached_salt: None,
    };
    let tok_path = format!("{}/tokenizer.json", model_dir);
    run_http_server(worker, &tok_path, http_bind);
}

fn run_rdma_test3(rank: usize) {
    // Live 3-node dual-rail 196 Gbps RoCEv2 collective test across:
    //   rank 0 (rank0): connects to rank 1 (rank1 via f1) and rank 2 (saguaro-worker via f0)
    //   rank 1 (rank1): connects to rank 0 (rank0 10.0.0.x:29701 via f1)
    //   rank 2 (saguaro-worker): connects to rank 0 (rank0 10.0.0.x:29702 via f0)
    let max_payload = 512 * 1024;
    let peers: Vec<Option<RdmaPeer>> = match rank {
        0 => {
            let p1 = RdmaPeer::connect(true, &std::env::var("FUEGO_HUB_IP1").unwrap_or_else(|_| "10.0.1.1".to_string()), 29701, "rocep1s0f1", 3, Some(("roceP2p1s0f1", 3)), max_payload)
                .expect("connect rank1");
            let p2 = RdmaPeer::connect(true, &std::env::var("FUEGO_HUB_IP2").unwrap_or_else(|_| "10.0.2.1".to_string()), 29702, "rocep1s0f0", 3, Some(("roceP2p1s0f0", 3)), max_payload)
                .expect("connect saguaro-worker");
            vec![None, Some(p1), Some(p2)]
        }
        1 => {
            let p0 = RdmaPeer::connect(false, &std::env::var("FUEGO_HUB_IP1").unwrap_or_else(|_| "10.0.1.1".to_string()), 29701, "rocep1s0f1", 3, Some(("roceP2p1s0f1", 3)), max_payload)
                .expect("connect rank0");
            vec![Some(p0), None, None]
        }
        2 => {
            let p0 = RdmaPeer::connect(false, &std::env::var("FUEGO_HUB_IP2").unwrap_or_else(|_| "10.0.2.1".to_string()), 29702, "rocep1s0f0", 3, Some(("roceP2p1s0f0", 3)), max_payload)
                .expect("connect rank0");
            vec![Some(p0), None, None]
        }
        _ => panic!("rank must be 0, 1, or 2"),
    };

    let mut grp = RdmaGroup::new(rank, 3, Topology::DirectRing, peers);
    let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
    let bf16_to_f32 = |u: u16| -> f32 { f32::from_bits((u as u32) << 16) };

    for &(label, elems) in &[("T1_13KB", 6656usize), ("Mid_45KB", 23040), ("T16_213KB", 16 * 6656)] {
        let my_val = (rank + 1) as f32; // rank 0 -> 1.0, rank 1 -> 2.0, rank 2 -> 3.0 => exact sum = 6.0!
        let mut buf = vec![f32_to_bf16(my_val); elems];
        // Verify exact sum first
        grp.allreduce_bf16(&mut buf, 0);
        for (idx, &b) in buf.iter().enumerate() {
            let got = bf16_to_f32(b);
            assert!(
                (got - 6.0).abs() < 1e-3,
                "3-node AllReduce parity fail on rank {} idx {}: got {} expected 6.0",
                rank, idx, got
            );
        }
        // Warmup + benchmark 200 iterations
        for _ in 0..20 {
            grp.allreduce_bf16(&mut buf, 0);
        }
        let mut us_list = Vec::with_capacity(200);
        for _ in 0..200 {
            let t0 = Instant::now();
            grp.allreduce_bf16(&mut buf, 0);
            us_list.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        us_list.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = us_list[us_list.len() / 2];
        let p99 = us_list[(us_list.len() * 99) / 100];
        if rank == 0 {
            println!(
                "[3-Node Live RDMA AllReduce] {:10} ({:6} B): PARITY=EXACT (sum=6.000) | p50={:6.2} us | p99={:6.2} us",
                label, elems * 2, p50, p99
            );
        }
    }
    if rank == 0 {
        println!("[3-Node Live RDMA AllReduce] ALL 3 RANKS (rank0 + rank1 + saguaro-worker) VERIFIED PASS!");
    }
}

pub(crate) fn connect_tp4_flex_group(rank: usize, topo: Topology, max_payload: usize) -> RdmaGroup {
    let ips_env = std::env::var("FUEGO_TP4_IPS").unwrap_or_else(|_| "10.0.0.11,10.0.0.12,10.0.0.13,10.0.0.14".to_string());
    let ips: Vec<String> = ips_env.split(',').map(|s| s.trim().to_string()).collect();
    assert_eq!(ips.len(), 4, "FUEGO_TP4_IPS must contain 4 comma-separated IPs");
    let gid: i32 = std::env::var("FUEGO_TP4_GID").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
    let devs_env = std::env::var("FUEGO_TP4_DEVS").ok();
    let default_devs = [
        ("rocep1s0f1", "roceP2p1s0f1"),
        ("rocep1s0f1", "roceP2p1s0f1"),
        ("rocep1s0f0", "roceP2p1s0f0"),
        ("rocep1s0f0", "roceP2p1s0f0"),
    ];
    let (my_d0, my_d1) = if let Some(ref s) = devs_env {
        let parts: Vec<&str> = s.split(',').map(|x| x.trim()).collect();
        let pair: Vec<&str> = parts[rank].split(':').collect();
        (pair[0].to_string(), pair[1].to_string())
    } else {
        (default_devs[rank].0.to_string(), default_devs[rank].1.to_string())
    };

    let edges: Vec<(usize, usize)> = if topo == Topology::DirectRing {
        vec![(0, 1), (1, 2), (2, 3), (0, 3)]
    } else {
        vec![(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    };

    let mut peers: Vec<Option<RdmaPeer>> = vec![None, None, None, None];
    for &(lo, hi) in &edges {
        let port = 29850 + (lo * 10 + hi) as u16;
        if rank == lo {
            let p = RdmaPeer::connect(true, &ips[lo], port, &my_d0, gid, Some((&my_d1, gid)), max_payload)
                .unwrap_or_else(|e| panic!("TP4 {:?} rank {} server->{} failed: {}", topo, rank, hi, e));
            peers[hi] = Some(p);
        } else if rank == hi {
            let p = RdmaPeer::connect(false, &ips[lo], port, &my_d0, gid, Some((&my_d1, gid)), max_payload)
                .unwrap_or_else(|e| panic!("TP4 {:?} rank {} client->{} failed: {}", topo, rank, lo, e));
            peers[lo] = Some(p);
        }
    }
    RdmaGroup::new(rank, 4, topo, peers)
}

fn run_rdma_bench4(rank: usize, topo_str: &str) {
    let topo = if topo_str == "ring" { Topology::DirectRing } else { Topology::Switch };
    let mut grp = connect_tp4_flex_group(rank, topo, 4 * 1024 * 1024);
    if rank == 0 {
        println!("[4-Node RDMA Bench] Connected {:?} topology across 4 ranks!", topo);
    }
    let f32_to_bf16 = |v: f32| -> u16 { ((v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1))) >> 16) as u16 };
    let bf16_to_f32 = |u: u16| -> f32 { f32::from_bits((u as u32) << 16) };

    for &(label, elems) in &[
        ("DS_T1_10K", 5120usize),
        ("DS_T6_60K", 6 * 5120),
        ("PREFILL_256K", 128 * 1024),
    ] {
        let my_val = (rank + 1) as f32; // sum = 1 + 2 + 3 + 4 = 10.0
        let mut buf = vec![f32_to_bf16(my_val); elems];
        grp.allreduce_bf16(&mut buf, 0);
        for (idx, &b) in buf.iter().enumerate() {
            let got = bf16_to_f32(b);
            assert!((got - 10.0).abs() < 1e-2, "4-node AllReduce fail rank {} idx {}: {}", rank, idx, got);
        }
        for _ in 0..20 {
            grp.allreduce_bf16(&mut buf, 0);
        }
        let mut us_list = Vec::with_capacity(200);
        for _ in 0..200 {
            let t0 = Instant::now();
            grp.allreduce_bf16(&mut buf, 0);
            us_list.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        us_list.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = us_list[us_list.len() / 2];
        let p99 = us_list[(us_list.len() * 99) / 100];
        if rank == 0 {
            println!(
                "[4-Node {:?} AllReduce] {:12} ({:7} B): PARITY=EXACT (sum=10.0) | p50={:6.2} us | p99={:6.2} us",
                topo, label, elems * 2, p50, p99
            );
        }
    }
}

fn run_ds1214_tp4(
    model_dir: &str,
    rank: usize,
    topo_str: &str,
    prompt: &[u32],
    n_gen: usize,
    max_seq: usize,
    use_dspark: bool,
    use_engram: bool,
) {
    let topo = if topo_str == "ring" { Topology::DirectRing } else { Topology::Switch };
    let grp = connect_tp4_flex_group(rank, topo, 8 * 1024 * 1024);
    if rank == 0 {
        println!(
            "[Fuego DS1214 TP4 {:?}] Connected 4 Sparks! Loading 40 backbone layers{}...",
            topo,
            if use_dspark { " + 3 DSpark layers" } else { "" }
        );
    }
    let t_load = Instant::now();
    let all_layers: Vec<usize> = (0..40).collect();
    let max_t_alloc = std::env::var("FUEGO_DS1214_MAX_T")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| if std::env::var("FUEGO_DS1214_PREFILL_LENS").is_ok() { 2048 } else { prompt.len().min(512).max(16) });
    let mut runner = DeepSeekV41Runner::load_layers(
        model_dir,
        &all_layers,
        rank,
        4,
        max_seq,
        max_t_alloc,
        true,
        use_engram,
        Some(grp),
    )
    .expect("DeepSeekV41Runner TP4 load failed");
    let mut dspark = if use_dspark {
        let mut ds = DSparkDrafter::load(model_dir, rank, 4, max_t_alloc).expect("DSpark load failed");
        ds.init_mxfp4_head(runner.head_w.as_ref().unwrap(), runner.stream);
        Some(ds)
    } else {
        None
    };
    if rank == 0 {
        println!("[Fuego DS1214 TP4 {:?}] Loaded in {:.2}s!", topo, t_load.elapsed().as_secs_f64());
    }

    // Optional Cold Prefill benchmark (e.g. FUEGO_DS1214_PREFILL_LENS=512,1024,2048)
    if let Ok(lens_str) = std::env::var("FUEGO_DS1214_PREFILL_LENS") {
        for tok_s in lens_str.split(',').filter(|s| !s.is_empty()) {
            if let Ok(plen) = tok_s.trim().parse::<usize>() {
                let pf_toks: Vec<u32> = (0..plen).map(|i| prompt[i % prompt.len()]).collect();
                if let Some(ref mut eh) = runner.engram_hash { eh.reset(); }
                runner.reset_profile();
                let t0 = Instant::now();
                let last_t = runner.forward_tokens_gpu(&pf_toks, 0).expect("pf bench failed");
                let (ft, _) = runner.greedy_head_last_token(last_t).expect("pf head failed");
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if rank == 0 {
                    println!(
                        "[Fuego DS1214 TP4 {:?}] COLD PREFILL {} tok: {:.1} ms ({:.1} tok/s) | tok0={}",
                        topo, plen, ms, plen as f64 / (ms * 1e-3), ft
                    );
                    runner.print_profile(&format!("PREFILL-{}", plen));
                }
            }
        }
        if let Some(ref mut eh) = runner.engram_hash { eh.reset(); }
    }

    // 1. Plain AR prefill + greedy decode (all 4 ranks run lockstep!)
    let t_pf = Instant::now();
    let last_t = runner.forward_tokens_gpu(prompt, 0).expect("prefill failed");
    let (first_tok, first_logit) = runner.greedy_head_last_token(last_t).expect("head failed");
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
    if rank == 0 {
        println!(
            "[Fuego DS1214 TP4 {:?}] Prefill {} tok in {:.2} ms ({:.1} tok/s) | tok0={} logit={:.4}",
            topo, prompt.len(), pf_ms, prompt.len() as f64 / (pf_ms * 1e-3), first_tok, first_logit
        );
    }

    let mut ar_tokens = vec![first_tok];
    let mut cur = first_tok;
    runner.reset_profile();
    let t_ar = Instant::now();
    let mut t_ar_steady = t_ar;
    for step in 0..(n_gen - 1) {
        if step == 2 {
            t_ar_steady = Instant::now();
        }
        let _ = runner.forward_tokens_gpu(&[cur], prompt.len() + step).expect("ar step failed");
        let (nt, _) = runner.greedy_head_last_token(1).expect("ar head failed");
        ar_tokens.push(nt);
        cur = nt;
    }
    let dt_ar = t_ar.elapsed().as_secs_f64();
    let dt_steady = t_ar_steady.elapsed().as_secs_f64();
    let steady_n = ar_tokens.len().saturating_sub(3);
    if rank == 0 {
        println!(
            "=== DS1214 TP4 {:?} PLAIN AR ===\n{} tok in {:.3}s = {:.2} tok/s ({:.2} ms/tok) | steady({} tok)={:.2} tok/s ({:.2} ms/tok) | first16={:?}",
            topo,
            ar_tokens.len(),
            dt_ar,
            ar_tokens.len() as f64 / dt_ar,
            dt_ar * 1e3 / ar_tokens.len() as f64,
            steady_n,
            if steady_n > 0 { steady_n as f64 / dt_steady } else { 0.0 },
            if steady_n > 0 { dt_steady * 1e3 / steady_n as f64 } else { 0.0 },
            &ar_tokens[..ar_tokens.len().min(16)]
        );
        runner.print_profile("AR-T1");
    }

    // 2. DSpark block-diffusion speculative decode (block_size = 5, exact greedy parity vs AR!)
    if let Some(ref mut ds) = dspark {
        if let Some(ref mut eh) = runner.engram_hash {
            eh.reset();
        }
        let spec_last_t = runner.forward_tokens_gpu(prompt, 0).expect("spec prefill failed");
        let (ft, _) = runner.greedy_head_last_token(spec_last_t).expect("spec head failed");
        ds.seed_prefill_kv(
            runner.scratch.main_hiddens.ptr,
            prompt.len(),
            runner.cos_win.ptr as *const f32,
            runner.sin_win.ptr as *const f32,
            &mut runner.scratch,
            runner.stream,
        );

        let mut spec_tokens = vec![ft];
        let mut cur_tok = ft;
        let mut kv_len = prompt.len();
        let mut rounds = 0usize;
        let mut total_acc = 0usize;
        let mut draft_ms = 0.0f64;
        let mut verify_ms = 0.0f64;

        // Extract last token's main_hidden pointer `[1, 15360]` from prefill
        let mh_stride = runner.cfg.dspark_target_layer_ids.len() * runner.cfg.hidden_size * 2;
        let mut last_mh_idx = prompt.len() - 1;
        runner.reset_profile();

        let conf_thresh: f32 = std::env::var("FUEGO_DSPARK_CONF_THRESH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(-1e9);
        let enable_copy_ext = std::env::var("FUEGO_DSPARK_COPY").map(|v| v != "0").unwrap_or(true);
        let debug_spec = std::env::var("FUEGO_DS_DEBUG").map(|v| v == "1").unwrap_or(false);
        let mut tok_hist: Vec<u32> = Vec::with_capacity(prompt.len() + n_gen + 8);
        tok_hist.extend_from_slice(prompt);
        tok_hist.push(ft);

        let t_spec = Instant::now();
        while spec_tokens.len() < n_gen {
            let td0 = Instant::now();
            let mh_ptr = unsafe {
                (runner.scratch.main_hiddens.ptr as *const u8).add(last_mh_idx * mh_stride) as *const std::ffi::c_void
            };
            let (draft_toks, confs) = ds.draft_block_greedy(
                cur_tok,
                mh_ptr,
                kv_len - 1,
                runner.embed_w.as_ref().unwrap(),
                runner.head_w.as_ref().unwrap(),
                runner.cos_win.ptr as *const f32,
                runner.sin_win.ptr as *const f32,
                &mut runner.scratch,
                runner.rdma.as_mut(),
                runner.stream,
            );
            draft_ms += td0.elapsed().as_secs_f64() * 1e3;

            // Optional confidence-gated dynamic verify depth (k = 1..5): skip low-confidence tail draft tokens!
            let mut k_ver = draft_toks.len();
            if conf_thresh > -1e8 {
                for j in 1..draft_toks.len() {
                    if confs[j] < conf_thresh {
                        k_ver = j;
                        break;
                    }
                }
            }
            // Verify `[cur_tok, draft_0..k_ver]` with up to two copied tokens.
            let max_t = verify_rows_before_index_cutoff(
                kv_len, k_ver + 3, runner.cfg.index_topk, &runner.cfg.compress_ratios,
            );
            k_ver = k_ver.min(max_t - 1);
            let mut blk = Vec::with_capacity(8);
            blk.push(cur_tok);
            blk.extend_from_slice(&draft_toks[..k_ver]);
            if enable_copy_ext && k_ver == draft_toks.len() && blk.len() >= 4
                && blk.len() < max_t && tok_hist.len() >= 6
            {
                let tail3 = &blk[blk.len() - 3..];
                let h_end = tok_hist.len() - 3;
                for pos in (0..h_end).rev() {
                    if tok_hist[pos..pos + 3] == *tail3 {
                        let avail = (tok_hist.len() - (pos + 3)).min(2).min(max_t - blk.len());
                        for j in 0..avail {
                            blk.push(tok_hist[pos + 3 + j]);
                        }
                        break;
                    }
                }
            }
            let draft_slice = &blk[1..];

            let tv0 = Instant::now();
            let preds = runner.verify_block_greedy(&blk, kv_len).expect("verify failed");
            verify_ms += tv0.elapsed().as_secs_f64() * 1e3;

            let mut n_match = 0usize;
            for i in 0..draft_slice.len() {
                if draft_slice[i] == preds[i].0 {
                    n_match += 1;
                } else {
                    break;
                }
            }
            for i in 0..n_match {
                tok_hist.push(draft_slice[i]);
                if spec_tokens.len() < n_gen {
                    spec_tokens.push(draft_slice[i]);
                }
            }
            let next_tok = preds[n_match].0;
            tok_hist.push(next_tok);
            if spec_tokens.len() < n_gen {
                spec_tokens.push(next_tok);
            }
            let n_commit = n_match + 1;
            runner.commit_verify_state(kv_len, n_commit);
            if n_commit > 1 {
                // Append all intermediate accepted tokens' main_hiddens `[0..n_match]` into DSpark KV caches!
                ds.append_accepted_kv(
                    runner.scratch.main_hiddens.ptr,
                    n_match,
                    kv_len,
                    runner.cos_win.ptr as *const f32,
                    runner.sin_win.ptr as *const f32,
                    &mut runner.scratch,
                    runner.stream,
                );
            }
            last_mh_idx = n_match;
            cur_tok = next_tok;
            kv_len += n_commit;
            if debug_spec && rank == 0 && rounds < 12 {
                let pred_ids: Vec<u32> = preds.iter().map(|p| p.0).collect();
                println!(
                    "[DS_DEBUG r={}] cur={} draft={:?} confs={:.2?} preds={:?} -> acc={}",
                    rounds, cur_tok, draft_toks, confs, pred_ids, n_commit
                );
            }
            rounds += 1;
            total_acc += n_commit;
        }
        let dt_spec = t_spec.elapsed().as_secs_f64();
        if rank == 0 {
            let exact = spec_tokens == ar_tokens;
            println!(
                "=== DS1214 TP4 {:?} + DSPARK SPEC ===\n{} tok in {:.3}s = {:.2} tok/s ({:.2}x AR) | rounds={} | avg_tok/round={:.2} | draft={:.2}ms verify={:.2}ms | EXACT_MATCH_AR={}",
                topo,
                spec_tokens.len(),
                dt_spec,
                spec_tokens.len() as f64 / dt_spec,
                (spec_tokens.len() as f64 / dt_spec) / (ar_tokens.len() as f64 / dt_ar),
                rounds,
                total_acc as f64 / rounds as f64,
                draft_ms / rounds as f64,
                verify_ms / rounds as f64,
                exact
            );
            if !exact {
                if let Some(pos) = ar_tokens.iter().zip(spec_tokens.iter()).position(|(a, b)| a != b) {
                    println!(
                        "[DS1214 DIVERGE] First mismatch at gen_idx={} (abs_pos={}): AR={} vs SPEC={} | AR[..]={:?} | SPEC[..]={:?}",
                        pos,
                        prompt.len() + pos,
                        ar_tokens[pos],
                        spec_tokens[pos],
                        &ar_tokens[pos.saturating_sub(2)..(pos + 4).min(ar_tokens.len())],
                        &spec_tokens[pos.saturating_sub(2)..(pos + 4).min(spec_tokens.len())],
                    );
                }
            }
            runner.print_profile("VERIFY-T6");
        }
    }
}

fn run_ds1214_parity(model_dir: &str, layers_csv: &str, prompt: &[u32], out_bin: Option<&str>) {
    let layer_ids: Vec<usize> = layers_csv
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .collect();
    println!(
        "[Fuego DS1214 Parity] Loading layers {:?} from {} (prompt len={})...",
        layer_ids,
        model_dir,
        prompt.len()
    );
    let t0 = Instant::now();
    let mut runner = DeepSeekV41Runner::load_layers(
        model_dir,
        &layer_ids,
        0,
        1,
        2048,
        prompt.len().max(16),
        true,
        false,
        None,
    )
    .expect("DeepSeekV41Runner::load_layers failed");
    println!("[Fuego DS1214 Parity] Loaded in {:.2}s", t0.elapsed().as_secs_f64());

    let t1 = Instant::now();
    let hidden = runner
        .forward_tokens(prompt, 0)
        .expect("forward_tokens failed");
    let fwd_ms = t1.elapsed().as_secs_f64() * 1e3;
    let last_off = (prompt.len() - 1) * runner.cfg.hidden_size;
    let last_slice = &hidden[last_off..last_off + runner.cfg.hidden_size];
    let l2: f32 = last_slice.iter().map(|v| v * v).sum::<f32>().sqrt();
    println!(
        "[Fuego DS1214 Parity] Forward ({} tok, {} layers) in {:.2} ms | last_h L2={:.6} | first8={:?}",
        prompt.len(),
        layer_ids.len(),
        fwd_ms,
        l2,
        &last_slice[..8]
    );
    if let Ok((tok, logit)) = runner.greedy_head_last_token(prompt.len()) {
        println!("[Fuego DS1214 Parity] Head greedy: tok={} logit={:.4}", tok, logit);
    }
    if let Some(path) = out_bin {
        let raw = unsafe {
            std::slice::from_raw_parts(hidden.as_ptr() as *const u8, hidden.len() * 4)
        };
        std::fs::write(path, raw).expect("failed to write out_bin");
        println!("[Fuego DS1214 Parity] Wrote {} floats to {}", hidden.len(), path);
    }
    // Compare one query with six, without straddling a verifier path change.
    if std::env::var("FUEGO_CHECK_T1_T6").as_deref() == Ok("1") {
        let blk = [3654u32, 2014, 1184, 94, 36490, 94];
        let mut p_len = prompt.len();
        loop {
            let rows = verify_rows_before_index_cutoff(
                p_len, blk.len(), runner.cfg.index_topk, &runner.cfg.compress_ratios,
            );
            if rows == blk.len() {
                break;
            }
            p_len += rows;
        }
        let mut extended = Vec::new();
        let prefix = if p_len == prompt.len() {
            prompt
        } else {
            extended.reserve_exact(p_len);
            extended.extend_from_slice(prompt);
            extended.resize(p_len, blk[0]);
            runner.forward_tokens_gpu(&extended, 0).expect("extended prefill failed");
            &extended
        };
        let h_t1 = runner.forward_tokens(&blk[..1], p_len).expect("t1 failed");
        let (t1_tok, t1_logit) = runner.greedy_head_last_token(1).expect("t1 head failed");
        runner.forward_tokens_gpu(prefix, 0).expect("re-prefill failed");
        let h_t6 = runner.forward_tokens(&blk, p_len).expect("t6 failed");
        let preds = runner.verify_block_greedy(&blk, p_len).expect("verify failed");
        let hd = runner.cfg.hidden_size;
        let max_diff = h_t1[..hd].iter().zip(h_t6[..hd].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!(
            "[T1 vs T6 Causal Check @ pos={}] max_abs_diff={:.6e} | T1=({}, {:.4}) vs T6[0]=({}, {:.4})",
            p_len, max_diff, t1_tok, t1_logit, preds[0].0, preds[0].1
        );
    }
}

fn main() {
    // Enable zero-futex GPU spin-sync before any CUDA context initialization (-1.0 to -1.5 ms/step!)
    unsafe { let _ = fuego_kernels::spark_cuda_init_spin(); }
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = std::env::var("FUEGO_MODEL_DIR").unwrap_or_else(|_| "./models/muse-glimmer-1.5-nvfp4".to_string());
    let mut draft_dir = std::env::var("FUEGO_DRAFT_DIR").unwrap_or_else(|_| "./models/muse-glimmer-1.5-dflash2".to_string());

    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("bench1");
    let mut prompt = if mode.starts_with("ds1214") {
        vec![0u32, 954, 7963, 323, 11698, 373]
    } else {
        vec![200000u32, 954, 7963, 323, 11698, 373]
    };
    let mut n_gen = 128usize;
    let mut tp_size = 1usize;
    let mut rank = 0usize;
    let mut max_seq = 16384usize;
    let mut http_bind = "0.0.0.0:8080".to_string();
    let mut addr = std::env::var("FUEGO_ADDR").unwrap_or_else(|_| "127.0.0.1".to_string());
    let mut port = 29500u16;
    let mut dev0 = "rocep1s0f1".to_string();
    let mut gid0 = 3i32;
    let mut dev1 = "roceP2p1s0f1".to_string();
    let mut gid1 = 3i32;

    let mut sag_addr: Option<String> = None;
    let mut sag_port = 29600u16;
    let mut sag_dev0 = "rocep1s0f0".to_string();
    let mut sag_gid0 = 3i32;
    let mut sag_dev1 = "roceP2p1s0f0".to_string();
    let mut sag_gid1 = 3i32;
    let mut layers_csv = "0".to_string();
    let mut out_bin: Option<String> = None;
    let mut topo_str = "switch".to_string();
    let mut use_dspark = true;
    let mut use_engram = true;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { model_dir = args[i + 1].clone(); i += 2; }
            "--draft-dir" => { draft_dir = args[i + 1].clone(); i += 2; }
            "--prompt" => { prompt = parse_prompt(&args[i + 1]); i += 2; }
            "--layers" => { layers_csv = args[i + 1].clone(); i += 2; }
            "--out-bin" => { out_bin = Some(args[i + 1].clone()); i += 2; }
            "--topo" => { topo_str = args[i + 1].clone(); i += 2; }
            "--no-dspark" => { use_dspark = false; i += 1; }
            "--no-engram" => { use_engram = false; i += 1; }
            "--tokens" | "--n-gen" => { n_gen = args[i + 1].parse().unwrap(); i += 2; }
            "--tp" => { tp_size = args[i + 1].parse().unwrap(); i += 2; }
            "--rank" => { rank = args[i + 1].parse().unwrap(); i += 2; }
            "--max-seq" => { max_seq = args[i + 1].parse().unwrap(); i += 2; }
            "--http-bind" => { http_bind = args[i + 1].clone(); i += 2; }
            "--addr" => { addr = args[i + 1].clone(); i += 2; }
            "--port" => { port = args[i + 1].parse().unwrap(); i += 2; }
            "--dev0" => { dev0 = args[i + 1].clone(); i += 2; }
            "--gid0" => { gid0 = args[i + 1].parse().unwrap(); i += 2; }
            "--dev1" => { dev1 = args[i + 1].clone(); i += 2; }
            "--gid1" => { gid1 = args[i + 1].parse().unwrap(); i += 2; }
            "--saguaro-addr" => { sag_addr = Some(args[i + 1].clone()); i += 2; }
            "--saguaro-port" => { sag_port = args[i + 1].parse().unwrap(); i += 2; }
            "--saguaro-dev0" => { sag_dev0 = args[i + 1].clone(); i += 2; }
            "--saguaro-gid0" => { sag_gid0 = args[i + 1].parse().unwrap(); i += 2; }
            "--saguaro-dev1" => { sag_dev1 = args[i + 1].clone(); i += 2; }
            "--saguaro-gid1" => { sag_gid1 = args[i + 1].parse().unwrap(); i += 2; }
            other => {
                if other.contains(',') {
                    prompt = parse_prompt(other);
                }
                i += 1;
            }
        }
    }

    match mode {
        "bench1" => run_bench1(&model_dir, &draft_dir, &prompt, n_gen),
        "longctx" => run_longctx(&model_dir, &draft_dir),
        "tp2" => {
            let sc = sag_addr.as_deref().map(|ip| (ip, sag_port, sag_dev0.as_str(), sag_gid0, sag_dev1.as_str(), sag_gid1));
            run_tp2(&model_dir, &draft_dir, rank, &addr, port, &dev0, gid0, &dev1, gid1, sc, &prompt, n_gen, max_seq);
        }
        "tp3" => run_tp3(&model_dir, &draft_dir, rank, &prompt, n_gen, max_seq),
        "tp4" => run_tp4(&model_dir, &draft_dir, rank, &prompt, n_gen, max_seq),
        "saguaro-worker" => {
            run_saguaro_worker(&model_dir, &draft_dir, &addr, port, &dev0, gid0, Some((&dev1, gid1)));
        }
        "serve" => {
            let sc = sag_addr.as_deref().map(|ip| (ip, sag_port, sag_dev0.as_str(), sag_gid0, sag_dev1.as_str(), sag_gid1));
            run_serve(&model_dir, &draft_dir, tp_size, max_seq, &http_bind, &addr, port, &dev0, gid0, &dev1, gid1, sc);
        }
        "rdma-test3" => run_rdma_test3(rank),
        "rdma-bench4" => run_rdma_bench4(rank, &topo_str),
        "ds1214-parity" => run_ds1214_parity(&model_dir, &layers_csv, &prompt, out_bin.as_deref()),
        "ds1214-tp4" => run_ds1214_tp4(&model_dir, rank, &topo_str, &prompt, n_gen, max_seq, use_dspark, use_engram),
        "serve-ds1214" => ds_server::run_serve_ds1214(&model_dir, rank, &topo_str, max_seq, &http_bind, use_dspark, use_engram),
        _ => panic!("unknown mode: {}", mode),
    }
}
