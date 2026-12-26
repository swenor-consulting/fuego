//! Shared zero-copy GPU UMA Tensor-Parallel collective primitives for all Fuego models
//! (Muse-Glimmer, DeepSeek-V4.1-Flash, and future models).
//!
//! Registering RoCEv2 `RdmaGroup` TX/RX ring buffers once via `cudaHostRegister` lets any
//! model write GPU partial activations directly into RDMA slots and fuse the 4-rank reduction
//! directly inside the next GPU kernel (zero D2H, zero H2D, zero CPU BF16 loops), using the
//! bidirectional 2-hop exchange that eliminates 3-to-1 switch incast on both Switch and Ring.

use std::ffi::c_void;

use fuego_kernels::{
    fuego_launch_ds_bf16_add4_inplace, fuego_launch_ds_bf16_add_inplace,
    fuego_launch_ds_bf16_to_wire_fp4, fuego_launch_ds_bf16_to_wire_fp4_colslice,
    fuego_launch_ds_bf16_to_wire_fp8, fuego_launch_ds_bf16_to_wire_fp8_bcast3,
    fuego_launch_ds_bf16_to_wire_fp8_colslice,
    fuego_launch_ds_wire_fp4_reduce1_and_repack_fp4,
    fuego_launch_ds_wire_fp4_reduce1_and_repack_fp4_colslice,
    fuego_launch_ds_wire_fp4_reduce_bf16,
    fuego_launch_ds_wire_fp4_reduce_bf16_colslice,
    fuego_launch_ds_wire_fp8_reduce1_and_repack_fp8,
    fuego_launch_ds_wire_fp8_reduce1_and_repack_fp8_colslice,
    fuego_launch_ds_wire_fp8_reduce3_bf16,
    fuego_launch_ds_wire_fp8_reduce4_and_bcast_fp8, fuego_launch_ds_wire_fp8_reduce_bf16,
    fuego_launch_ds_wire_fp8_reduce_bf16_colslice,
    fuego_launch_ds_wire_fp8_reduce3_bf16_colslice,
    fuego_launch_l2_prefetch, spark_cuda_host_register, spark_cuda_memcpy_d2d_async,
    spark_cuda_stream_sync, spark_launch_broadcast3_bf16, CudaStream,
};
use fuego_rdma::{RdmaGroup, Topology};

/// Whether `grp` should use Switch 1-Hop Direct UMA (all 3 peers in 1 hop, zero Hop-2 latency!)
/// instead of 2-Hop Bidirectional Ring. Override with `FUEGO_RDMA_ALGO=2hop` to benchmark both.
#[inline]
pub fn use_switch_1hop_uma(grp: &RdmaGroup) -> bool {
    static FORCE_2HOP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let f2 = *FORCE_2HOP.get_or_init(|| {
        std::env::var("FUEGO_RDMA_ALGO").ok().as_deref() == Some("2hop")
    });
    !f2 && grp.world_size == 4 && grp.topo == Topology::Switch && grp.peers[(grp.rank + 2) % 4].is_some()
}

/// Register all peer RDMA TX and RX buffers in `grp` as zero-copy GPU UMA memory,
/// and cross-register left/right RX buffers on opposite neighbors for Zero-Copy RDMA Forwarding!
pub fn register_rdma_group_uma(grp: &RdmaGroup) {
    for p in grp.peers.iter().flatten() {
        let (tx_p, bytes) = p.tx_base();
        let (rx_p, _) = p.rx_base();
        unsafe {
            assert_eq!(spark_cuda_host_register(tx_p, bytes), 0, "cudaHostRegister tx failed");
            assert_eq!(spark_cuda_host_register(rx_p, bytes), 0, "cudaHostRegister rx failed");
        }
    }
    if grp.world_size == 4 {
        let left = (grp.rank + 3) % 4;
        let right = (grp.rank + 1) % 4;
        if let (Some(p_left), Some(p_right)) = (grp.peers[left].as_ref(), grp.peers[right].as_ref()) {
            let _ = p_right.register_fwd(p_left);
            let _ = p_left.register_fwd(p_right);
        }
    }
}

/// Release the previous collective's RX and TX slots before packing into them.
/// `stream` must include any cross-stream wait that joins the preceding readers.
pub fn uma_wait_for_slot_reuse(grp: &mut RdmaGroup, stream: CudaStream) {
    assert_eq!(unsafe { spark_cuda_stream_sync(stream) }, 0, "RDMA slot reader failed");
    // A peer grants credit after it has seen all receives (including both rails)
    // and finished its GPU reads. The receive flags also prove our NIC read TX.
    grp.exchange_reuse_credits();
    if grp.world_size == 4 && grp.peers[(grp.rank + 2) % 4].is_none() {
        // Ring AllGather forwards directly from RX. Relay credits one more hop
        // so the original sender cannot overwrite RX while its forward is in flight.
        grp.exchange_reuse_credits();
    }
}

/// Broadcast `src_gpu` (`n_elems` BF16) from GPU directly into peer UMA TX slots on `stream`,
/// without synchronizing yet (safe to capture inside a CUDA Graph!).
/// Uses 3-peer 1-Hop Direct on Switch and 2-neighbor 2-Hop Bidirectional on DirectRing.
#[inline]
pub unsafe fn uma_stage_2hop_async(
    grp: &RdmaGroup,
    src_gpu: *const c_void,
    slot: usize,
    n_elems: i32,
    stream: CudaStream,
) {
    let bytes = (n_elems as usize).saturating_mul(2);
    if use_switch_1hop_uma(grp) {
        let (tx1, tx2, tx3) = grp.uma_1hop_tx_slots(slot, bytes);
        spark_launch_broadcast3_bf16(src_gpu, tx1, tx2, tx3, n_elems, stream);
    } else {
        let (tx_l, tx_r) = grp.uma_2hop_tx_slots(slot, bytes);
        spark_launch_broadcast3_bf16(src_gpu, tx_l, tx_r, std::ptr::null_mut(), n_elems, stream);
    }
}

/// Static RX slot pointers matching `uma_exchange_4` (for Zero-Sync C2C Super-Graph capture!).
#[inline]
pub fn uma_rx_slots_4(grp: &RdmaGroup, slot: usize) -> (*const c_void, *const c_void, *const c_void) {
    if use_switch_1hop_uma(grp) {
        grp.uma_1hop_rx_slots(slot)
    } else {
        grp.uma_2hop_rx_slots(slot)
    }
}

/// Execute the UMA RDMA exchange matching `uma_stage_2hop_async` (1-Hop Direct on Switch, 2-Hop on Ring).
#[inline]
pub fn uma_exchange_4(
    grp: &mut RdmaGroup,
    slot: usize,
    bytes: usize,
) -> (*const c_void, *const c_void, *const c_void) {
    if use_switch_1hop_uma(grp) {
        grp.exchange_uma_1hop(slot, bytes)
    } else {
        grp.exchange_uma_2hop(slot, bytes)
    }
}

/// CUDA-Graph-safe FP8-wire staging into peer TX slots (1-Hop Direct on Switch, 2-Hop on Ring).
/// Halves c=1 decode RDMA payload (43.5 KB vs 81.9 KB at T=8 -> -1.5 to -2.0 ms/round!).
#[inline]
pub unsafe fn uma_stage_2hop_fp8_async(
    grp: &RdmaGroup,
    src_gpu: *const c_void,
    slot: usize,
    n_elems: i32,
    stream: CudaStream,
) {
    let n = n_elems as usize;
    let bytes = n.saturating_add(n >> 5);
    if use_switch_1hop_uma(grp) {
        let (tx1, tx2, tx3) = grp.uma_1hop_tx_slots(slot, bytes);
        fuego_launch_ds_bf16_to_wire_fp8_bcast3(src_gpu, tx1, tx2, tx3, n_elems, stream);
    } else {
        let (tx_l, tx_r) = grp.uma_2hop_tx_slots(slot, bytes);
        fuego_launch_ds_bf16_to_wire_fp8_bcast3(src_gpu, tx_l, tx_r, std::ptr::null_mut(), n_elems, stream);
    }
}

/// Execute the UMA FP8-wire RDMA exchange matching `uma_stage_2hop_fp8_async`.
#[inline]
pub fn uma_exchange_4_fp8(
    grp: &mut RdmaGroup,
    slot: usize,
    n_elems: usize,
) -> (*const c_void, *const c_void, *const c_void) {
    let wire_bytes = n_elems.saturating_add(n_elems >> 5);
    uma_exchange_4(grp, slot, wire_bytes)
}

/// Stage FP8-wire `src_gpu`, sync `stream`, fire L2 prefetch on `pf_stream`, and execute FP8 exchange.
#[inline]
pub fn uma_allreduce_4_exchange_fp8_pf(
    grp: &mut RdmaGroup,
    src_gpu: *const c_void,
    slot: usize,
    n_elems: usize,
    stream: CudaStream,
    pf_stream: CudaStream,
    pf_weights: &[(*const c_void, usize)],
) -> (*const c_void, *const c_void, *const c_void) {
    unsafe {
        uma_stage_2hop_fp8_async(grp, src_gpu, slot, i32::try_from(n_elems).expect("FP8 exchange element count"), stream);
        spark_cuda_stream_sync(stream);
        launch_l2_prefetch_4(pf_weights, pf_stream);
    }
    uma_exchange_4_fp8(grp, slot, n_elems)
}

/// Fire non-blocking throttled Blackwell `prefetch.global.L2` for up to 4 weight tensors on `pf_stream`
/// (capped to ~4 MB so prefetch completes inside the ~18-30 us RDMA window with zero NIC contention!).
#[inline]
pub unsafe fn launch_l2_prefetch_4(pf: &[(*const c_void, usize)], pf_stream: CudaStream) {
    static DISABLE_L2PF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *DISABLE_L2PF.get_or_init(|| {
        std::env::var("FUEGO_L2PF").ok().as_deref() == Some("0")
    });
    if off || pf.is_empty() || pf_stream.is_null() {
        return;
    }
    let (p0, b0) = pf.get(0).copied().unwrap_or((std::ptr::null(), 0));
    let (p1, b1) = pf.get(1).copied().unwrap_or((std::ptr::null(), 0));
    let (p2, b2) = pf.get(2).copied().unwrap_or((std::ptr::null(), 0));
    let (p3, b3) = pf.get(3).copied().unwrap_or((std::ptr::null(), 0));
    fuego_launch_l2_prefetch(p0, b0, p1, b1, p2, b2, p3, b3, pf_stream);
}

/// Stage `src_gpu` (`n_elems` BF16) to peer UMA TX slots, synchronize `stream`, optionally
/// kick off overlapped Blackwell L2 weight prefetch on `pf_stream`, and execute the Switch 1-Hop
/// or Ring 2-Hop RDMA exchange. Returns `(rx1, rx2, rx3)` GPU-readable pointers.
#[inline]
pub fn uma_allreduce_4_exchange_pf(
    grp: &mut RdmaGroup,
    src_gpu: *const c_void,
    slot: usize,
    n_elems: usize,
    stream: CudaStream,
    pf_stream: CudaStream,
    pf_weights: &[(*const c_void, usize)],
) -> (*const c_void, *const c_void, *const c_void) {
    unsafe {
        uma_stage_2hop_async(grp, src_gpu, slot, i32::try_from(n_elems).expect("BF16 exchange element count"), stream);
        spark_cuda_stream_sync(stream);
        launch_l2_prefetch_4(pf_weights, pf_stream);
    }
    uma_exchange_4(grp, slot, n_elems * 2)
}

/// Stage `src_gpu` (`n_elems` BF16) to neighbor UMA TX slots, synchronize `stream`, and execute
/// the 2-hop bidirectional RDMA exchange. Returns `(rx_left, rx_right, rx_opp)` GPU-readable pointers.
#[inline]
pub fn uma_allreduce_4_exchange(
    grp: &mut RdmaGroup,
    src_gpu: *const c_void,
    slot: usize,
    n_elems: usize,
    stream: CudaStream,
) -> (*const c_void, *const c_void, *const c_void) {
    uma_allreduce_4_exchange_pf(grp, src_gpu, slot, n_elems, stream, std::ptr::null_mut(), &[])
}

/// 1-Hop Direct FP8 Broadcast (Switch) or 2-Hop Bidirectional FP8 Broadcast (Ring) with ONLY 1 GPU sync!
/// Halves wire traffic vs BF16 and eliminates the 2nd hop + 2nd GPU sync of Reduce-Scatter+AllGather
/// for medium concurrency tensors (`T = 17..128`, ~85 KB..655 KB FP8 -> `-30 ms/round` on c=16!).
#[inline]
pub fn uma_allreduce_4_exchange_fp8(
    grp: &mut RdmaGroup,
    src_gpu: *const c_void,
    slot: usize,
    n_elems: usize,
    stream: CudaStream,
) -> (*const c_void, *const c_void, *const c_void) {
    debug_assert_eq!(n_elems % 32, 0);
    let wire_bytes = n_elems.saturating_add(n_elems >> 5);
    // Use 2-Hop Bidirectional Ring for medium/large concurrency tensors (>= 24*5120) on Switch to prevent 3-to-1 incast!
    let do_1hop = use_switch_1hop_uma(grp) && n_elems < 24 * 5120;
    unsafe {
        if do_1hop {
            let (tx1, tx2, tx3) = grp.uma_1hop_tx_slots(slot, wire_bytes);
            fuego_launch_ds_bf16_to_wire_fp8_bcast3(src_gpu, tx1, tx2, tx3, n_elems as i32, stream);
        } else {
            let (tx_l, tx_r) = grp.uma_2hop_tx_slots(slot, wire_bytes);
            fuego_launch_ds_bf16_to_wire_fp8_bcast3(
                src_gpu,
                tx_l,
                tx_r,
                std::ptr::null_mut(),
                n_elems as i32,
                stream,
            );
        }
        spark_cuda_stream_sync(stream);
    }
    if do_1hop {
        grp.exchange_uma_1hop(slot, wire_bytes)
    } else {
        grp.exchange_uma_2hop(slot, wire_bytes)
    }
}

/// Bandwidth-optimal Full-Duplex Bidirectional 4-node GPU-UMA Ring Reduce-Scatter + AllGather for large prefill tensors (`T >= 64`).
/// Splits each chunk into Half A (clockwise: send right / recv left) and Half B (counter-clockwise: send left / recv right)
/// simultaneously on disjoint peer links. When `FUEGO_RDMA_PREFILL_FP8` is enabled (default on for `total_elems >= 32K`),
/// packs BF16 directly into block-32 MXFP8 wire payloads (1.94x less RDMA traffic + zero separate D2D copy!).
pub fn uma_allreduce_4_ring_bw_inplace(
    grp: &mut RdmaGroup,
    buf_gpu: *mut c_void,
    total_elems: usize,
    stream: CudaStream,
) {
    uma_allreduce_4_ring_bw_inplace_ex(grp, buf_gpu, total_elems, true, stream);
}

#[allow(dead_code)]
pub fn uma_allreduce_4_ring_bw_inplace_exact_bf16(
    grp: &mut RdmaGroup,
    buf_gpu: *mut c_void,
    total_elems: usize,
    stream: CudaStream,
) {
    uma_allreduce_4_ring_bw_inplace_ex(grp, buf_gpu, total_elems, false, stream);
}

fn uma_allreduce_4_ring_bw_inplace_ex(
    grp: &mut RdmaGroup,
    buf_gpu: *mut c_void,
    total_elems: usize,
    allow_fp8_wire: bool,
    stream: CudaStream,
) {
    debug_assert_eq!(grp.world_size, 4);
    let rank = grp.rank;
    let left = (rank + 3) % 4;
    let right = (rank + 1) % 4;
    static USE_FP8_WIRE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let fp8_wire = allow_fp8_wire
        && *USE_FP8_WIRE.get_or_init(|| {
            std::env::var("FUEGO_RDMA_PREFILL_FP8").map(|v| v != "0").unwrap_or(true)
        })
        && total_elems >= 32 * 1024
        && (total_elems % 32) == 0;

    if fp8_wire {
        let wire_sz = |n: usize| -> usize { n + (n >> 5) };
        let split4_32 = |start: usize, len: usize| -> ([usize; 4], [usize; 4]) {
            let nblk = len / 32;
            let qb = nblk / 4;
            let qr = nblk % 4;
            let mut off = [0usize; 4];
            let mut qlen = [0usize; 4];
            let mut acc = start;
            for q in 0..4 {
                let l = (qb + if q < qr { 1 } else { 0 }) * 32;
                off[q] = acc;
                qlen[q] = l;
                acc += l;
            }
            (off, qlen)
        };

        // CRS812 Switch 1-Hop Direct Reduce-Scatter + AllGather for medium tensors (< 256 tokens)!
        // For large prefill (>= 256 tokens = 1.3M elems), ALWAYS use Zero-Incast Full-Duplex Bidirectional Ring-BW!
        if use_switch_1hop_uma(grp) && total_elems < 256 * 5120 {
            const MAX_SW_FP8: usize = 28 * 1024 * 1024;
            let mut base_el = 0usize;
            while base_el < total_elems {
                let chunk_el = (total_elems - base_el).min(MAX_SW_FP8);
                let (q_off, q_len) = split4_32(base_el, chunk_el);

                // Step 1: Pack all 3 peer slices in 1 GPU batch + 1 GPU sync, then 3 Zero-Incast 1-to-1 phases!
                unsafe {
                    for step in 1..4 {
                        let p = (rank + step) % 4;
                        if q_len[p] > 0 {
                            let peer = grp.peers[p].as_ref().unwrap();
                            let src = (buf_gpu as *const u8).add(q_off[p] * 2) as *const c_void;
                            fuego_launch_ds_bf16_to_wire_fp8(src, peer.tx_slot(0, wire_sz(q_len[p])), q_len[p] as i32, stream);
                        }
                    }
                    spark_cuda_stream_sync(stream);
                }
                let my_n = q_len[rank];
                for step in 1..4 {
                    let dst = (rank + step) % 4;
                    let src = (rank + 4 - step) % 4;
                    let seq_rs = grp.seq;
                    grp.seq += 1;
                    if q_len[dst] > 0 {
                        grp.peers[dst].as_ref().unwrap().write_slot(0, wire_sz(q_len[dst]), seq_rs);
                    }
                    if my_n > 0 {
                        grp.peers[src].as_ref().unwrap().wait_slot(0, wire_sz(my_n), seq_rs);
                    }
                }
                // Fused 1-pass 4-way FP8 reduce + re-quantize directly into all 3 AllGather TX slots!
                if my_n > 0 {
                    let my_dst = unsafe { (buf_gpu as *mut u8).add(q_off[rank] * 2) as *mut c_void };
                    let p1 = (rank + 1) % 4;
                    let p2 = (rank + 2) % 4;
                    let p3 = (rank + 3) % 4;
                    let peer1 = grp.peers[p1].as_ref().unwrap();
                    let peer2 = grp.peers[p2].as_ref().unwrap();
                    let peer3 = grp.peers[p3].as_ref().unwrap();
                    unsafe {
                        fuego_launch_ds_wire_fp8_reduce4_and_bcast_fp8(
                            my_dst,
                            peer1.rx_slot(0),
                            peer2.rx_slot(0),
                            peer3.rx_slot(0),
                            peer1.tx_slot(1, wire_sz(my_n)),
                            peer2.tx_slot(1, wire_sz(my_n)),
                            peer3.tx_slot(1, wire_sz(my_n)),
                            my_n as i32,
                            stream,
                        );
                        spark_cuda_stream_sync(stream);
                    }
                }
                // Step 2: 3 Zero-Incast 1-to-1 AllGather phases with overlapped async GPU unpack!
                for step in 1..4 {
                    let dst = (rank + step) % 4;
                    let src = (rank + 4 - step) % 4;
                    let seq_ag = grp.seq;
                    grp.seq += 1;
                    if my_n > 0 {
                        grp.peers[dst].as_ref().unwrap().write_slot(1, wire_sz(my_n), seq_ag);
                    }
                    if q_len[src] > 0 {
                        grp.peers[src].as_ref().unwrap().wait_slot(1, wire_sz(q_len[src]), seq_ag);
                        unsafe {
                            let dst_ptr = (buf_gpu as *mut u8).add(q_off[src] * 2) as *mut c_void;
                            let rx = grp.peers[src].as_ref().unwrap().rx_slot(1);
                            fuego_launch_ds_wire_fp8_reduce_bf16(dst_ptr, rx, q_len[src] as i32, 1, stream);
                        }
                    }
                }
                base_el += chunk_el;
            }
            return;
        }

        // 8 MB slot holds up to 7.6M wire-FP8 elems per quarter -> 8 quarters = 60M elems (11,700 tokens!) in 1 chunk!
        const MAX_SUPER_FP8: usize = 56 * 1024 * 1024;
        let mut base_el = 0usize;
        while base_el < total_elems {
            if base_el != 0 {
                uma_wait_for_slot_reuse(grp, stream);
            }
            let chunk_el = (total_elems - base_el).min(MAX_SUPER_FP8);
            let half_a_el = (chunk_el / 2) & !31usize;
            let half_b_el = chunk_el - half_a_el;

            let (qa_off, qa_len) = split4_32(base_el, half_a_el);
            let (qb_off, qb_len) = split4_32(base_el + half_a_el, half_b_el);

            // 1. Full-Duplex FP8 Wire Reduce-Scatter (slots 0, 1, 2)
            for s in 0..3 {
                let send_qa = (rank + 3 - s) % 4;
                let recv_qa = (rank + 6 - s) % 4;
                let send_qb = (rank + 1 + s) % 4;
                let recv_qb = (rank + 2 + s) % 4;
                let na = qa_len[send_qa];
                let rna = qa_len[recv_qa];
                let nb = qb_len[send_qb];
                let rnb = qb_len[recv_qb];
                let seq = grp.seq;
                grp.seq += 1;
                let p_right = grp.peers[right].as_ref().unwrap();
                let p_left = grp.peers[left].as_ref().unwrap();
                unsafe {
                    if na > 0 {
                        let src_a = (buf_gpu as *const u8).add(qa_off[send_qa] * 2) as *const c_void;
                        fuego_launch_ds_bf16_to_wire_fp8(src_a, p_right.tx_slot(s, wire_sz(na)), na as i32, stream);
                    }
                    if nb > 0 {
                        let src_b = (buf_gpu as *const u8).add(qb_off[send_qb] * 2) as *const c_void;
                        fuego_launch_ds_bf16_to_wire_fp8(src_b, p_left.tx_slot(s, wire_sz(nb)), nb as i32, stream);
                    }
                    spark_cuda_stream_sync(stream);
                }
                if na > 0 { p_right.write_slot(s, wire_sz(na), seq); }
                if nb > 0 { p_left.write_slot(s, wire_sz(nb), seq); }
                if rna > 0 { p_left.wait_slot(s, wire_sz(rna), seq); }
                if rnb > 0 { p_right.wait_slot(s, wire_sz(rnb), seq); }
                unsafe {
                    if rna > 0 {
                        let dst_a = (buf_gpu as *mut u8).add(qa_off[recv_qa] * 2) as *mut c_void;
                        fuego_launch_ds_wire_fp8_reduce_bf16(dst_a, p_left.rx_slot(s), rna as i32, 0, stream);
                    }
                    if rnb > 0 {
                        let dst_b = (buf_gpu as *mut u8).add(qb_off[recv_qb] * 2) as *mut c_void;
                        fuego_launch_ds_wire_fp8_reduce_bf16(dst_b, p_right.rx_slot(s), rnb as i32, 0, stream);
                    }
                }
            }

            // 2. Full-Duplex FP8 Wire AllGather (slots 3, 6, 7) with GPU-unpack / NIC-forward overlap!
            const AG_SLOTS: [usize; 3] = [3, 6, 7];
            let mut deferred_unpack: Vec<(usize, *const c_void, usize)> = Vec::with_capacity(6);
            for s in 0..3 {
                let send_qa = (rank + 4 - s) % 4;
                let recv_qa = (rank + 3 - s) % 4;
                let send_qb = (rank + s) % 4;
                let recv_qb = (rank + 1 + s) % 4;
                let slot = AG_SLOTS[s];
                let na = qa_len[send_qa];
                let rna = qa_len[recv_qa];
                let nb = qb_len[send_qb];
                let rnb = qb_len[recv_qb];
                let seq = grp.seq;
                grp.seq += 1;
                let p_right = grp.peers[right].as_ref().unwrap();
                let p_left = grp.peers[left].as_ref().unwrap();
                if s == 0 {
                    unsafe {
                        if na > 0 {
                            let src_a = (buf_gpu as *const u8).add(qa_off[send_qa] * 2) as *const c_void;
                            fuego_launch_ds_bf16_to_wire_fp8(src_a, p_right.tx_slot(slot, wire_sz(na)), na as i32, stream);
                        }
                        if nb > 0 {
                            let src_b = (buf_gpu as *const u8).add(qb_off[send_qb] * 2) as *const c_void;
                            fuego_launch_ds_bf16_to_wire_fp8(src_b, p_left.tx_slot(slot, wire_sz(nb)), nb as i32, stream);
                        }
                        spark_cuda_stream_sync(stream);
                    }
                    if na > 0 { p_right.write_slot(slot, wire_sz(na), seq); }
                    if nb > 0 { p_left.write_slot(slot, wire_sz(nb), seq); }
                } else {
                    // Zero-copy NIC-to-NIC RDMA forward directly from prev RX buffer (ZERO CPU memcpy, ZERO GPU sync!)
                    let prev = AG_SLOTS[s - 1];
                    if na > 0 { p_right.write_slot_from_rx(slot, p_left, prev, wire_sz(na), seq); }
                    if nb > 0 { p_left.write_slot_from_rx(slot, p_right, prev, wire_sz(nb), seq); }
                }
                // Overlap previous step's GPU BF16 unpack with THIS step's NIC wire transfer!
                for (off_el, rx_ptr, n_el) in deferred_unpack.drain(..) {
                    unsafe {
                        let dst = (buf_gpu as *mut u8).add(off_el * 2) as *mut c_void;
                        fuego_launch_ds_wire_fp8_reduce_bf16(dst, rx_ptr, n_el as i32, 1, stream);
                    }
                }
                if rna > 0 { p_left.wait_slot(slot, wire_sz(rna), seq); }
                if rnb > 0 { p_right.wait_slot(slot, wire_sz(rnb), seq); }
                if rna > 0 { deferred_unpack.push((qa_off[recv_qa], p_left.rx_slot(slot), rna)); }
                if rnb > 0 { deferred_unpack.push((qb_off[recv_qb], p_right.rx_slot(slot), rnb)); }
            }
            for (off_el, rx_ptr, n_el) in deferred_unpack.drain(..) {
                unsafe {
                    let dst = (buf_gpu as *mut u8).add(off_el * 2) as *mut c_void;
                    fuego_launch_ds_wire_fp8_reduce_bf16(dst, rx_ptr, n_el as i32, 1, stream);
                }
            }
            base_el += chunk_el;
        }
        return;
    }

    // Exact BF16 path: 1-Hop Direct Switch Zero-Incast RS+AG for medium tensors (< 256 tokens -> 2 GPU syncs vs 6!)
    // Align every rank's start offset to 8 BF16 elements (16 bytes) so uint4 vectorized kernels never misalign!
    if use_switch_1hop_uma(grp) && total_elems >= 32 && total_elems < 256 * 5120 {
        const MAX_SW_BF16: usize = 14 * 1024 * 1024;
        let split4_sw = |start: usize, len: usize| -> ([usize; 4], [usize; 4]) {
            let n8 = len / 8;
            let qb = n8 / 4;
            let qr = n8 % 4;
            let mut off = [0usize; 4];
            let mut qlen = [0usize; 4];
            let mut acc = start;
            for q in 0..4 {
                let mut l = (qb + if q < qr { 1 } else { 0 }) * 8;
                if q == 3 {
                    l += len % 8;
                }
                off[q] = acc;
                qlen[q] = l;
                acc += l;
            }
            (off, qlen)
        };
        let mut base_el = 0usize;
        while base_el < total_elems {
            let chunk_el = (total_elems - base_el).min(MAX_SW_BF16);
            let (q_off, q_len) = split4_sw(base_el, chunk_el);

            // Step 1: Stage all 3 peer quarters in 1 GPU batch + 1 GPU sync, then 3 Zero-Incast 1-to-1 RS phases!
            unsafe {
                for step in 1..4 {
                    let p = (rank + step) % 4;
                    if q_len[p] > 0 {
                        let peer = grp.peers[p].as_ref().unwrap();
                        let src = (buf_gpu as *const u8).add(q_off[p] * 2) as *const c_void;
                        spark_cuda_memcpy_d2d_async(peer.tx_slot(0, q_len[p] * 2), src, q_len[p] * 2, stream);
                    }
                }
                spark_cuda_stream_sync(stream);
            }
            let my_n = q_len[rank];
            for step in 1..4 {
                let dst = (rank + step) % 4;
                let src = (rank + 4 - step) % 4;
                let seq_rs = grp.seq;
                grp.seq += 1;
                if q_len[dst] > 0 {
                    grp.peers[dst].as_ref().unwrap().write_slot(0, q_len[dst] * 2, seq_rs);
                }
                if my_n > 0 {
                    grp.peers[src].as_ref().unwrap().wait_slot(0, my_n * 2, seq_rs);
                }
            }
            // Fused 4-way exact BF16 reduce on my quarter + stage AllGather TX slots in 1 GPU batch + 1 GPU sync!
            if my_n > 0 {
                let my_dst = unsafe { (buf_gpu as *mut u8).add(q_off[rank] * 2) as *mut c_void };
                let p1 = (rank + 1) % 4;
                let p2 = (rank + 2) % 4;
                let p3 = (rank + 3) % 4;
                let peer1 = grp.peers[p1].as_ref().unwrap();
                let peer2 = grp.peers[p2].as_ref().unwrap();
                let peer3 = grp.peers[p3].as_ref().unwrap();
                unsafe {
                    fuego_launch_ds_bf16_add4_inplace(
                        my_dst,
                        peer1.rx_slot(0),
                        peer2.rx_slot(0),
                        peer3.rx_slot(0),
                        my_n as i32,
                        stream,
                    );
                    spark_cuda_memcpy_d2d_async(peer1.tx_slot(1, my_n * 2), my_dst, my_n * 2, stream);
                    spark_cuda_memcpy_d2d_async(peer2.tx_slot(1, my_n * 2), my_dst, my_n * 2, stream);
                    spark_cuda_memcpy_d2d_async(peer3.tx_slot(1, my_n * 2), my_dst, my_n * 2, stream);
                    spark_cuda_stream_sync(stream);
                }
            }
            // Step 2: 3 Zero-Incast 1-to-1 AllGather phases with overlapped async D2D copy back to buf_gpu!
            for step in 1..4 {
                let dst = (rank + step) % 4;
                let src = (rank + 4 - step) % 4;
                let seq_ag = grp.seq;
                grp.seq += 1;
                if my_n > 0 {
                    grp.peers[dst].as_ref().unwrap().write_slot(1, my_n * 2, seq_ag);
                }
                if q_len[src] > 0 {
                    grp.peers[src].as_ref().unwrap().wait_slot(1, q_len[src] * 2, seq_ag);
                    unsafe {
                        let dst_ptr = (buf_gpu as *mut u8).add(q_off[src] * 2) as *mut c_void;
                        let rx = grp.peers[src].as_ref().unwrap().rx_slot(1);
                        spark_cuda_memcpy_d2d_async(dst_ptr, rx, q_len[src] * 2, stream);
                    }
                }
            }
            base_el += chunk_el;
        }
        return;
    }

    // Exact BF16 fallback (when FUEGO_RDMA_PREFILL_FP8=0 or Ring topology)
    const MAX_SUPER_ELEMS: usize = 30 * 1024 * 1024;
    let mut base_el = 0usize;
    while base_el < total_elems {
        if base_el != 0 {
            uma_wait_for_slot_reuse(grp, stream);
        }
        let chunk_el = (total_elems - base_el).min(MAX_SUPER_ELEMS);
        let half_a_el = chunk_el / 2;
        let half_b_el = chunk_el - half_a_el;

        let split4 = |start: usize, len: usize| -> ([usize; 4], [usize; 4]) {
            let qb = len / 4;
            let qr = len % 4;
            let mut off = [0usize; 4];
            let mut qlen = [0usize; 4];
            let mut acc = start;
            for q in 0..4 {
                let l = qb + if q < qr { 1 } else { 0 };
                off[q] = acc;
                qlen[q] = l;
                acc += l;
            }
            (off, qlen)
        };
        let (qa_off, qa_len) = split4(base_el, half_a_el);
        let (qb_off, qb_len) = split4(base_el + half_a_el, half_b_el);

        // 1. Full-Duplex Reduce-Scatter (3 steps: Half A clockwise -> right, Half B counter-clockwise -> left, slots 0, 1, 2)
        for s in 0..3 {
            let send_qa = (rank + 3 - s) % 4;
            let recv_qa = (rank + 6 - s) % 4;
            let send_qb = (rank + 1 + s) % 4;
            let recv_qb = (rank + 2 + s) % 4;
            let send_bytes_a = qa_len[send_qa] * 2;
            let recv_bytes_a = qa_len[recv_qa] * 2;
            let send_bytes_b = qb_len[send_qb] * 2;
            let recv_bytes_b = qb_len[recv_qb] * 2;
            let seq = grp.seq;
            grp.seq += 1;
            let p_right = grp.peers[right].as_ref().unwrap();
            let p_left = grp.peers[left].as_ref().unwrap();
            unsafe {
                if send_bytes_a > 0 {
                    let src_a = (buf_gpu as *const u8).add(qa_off[send_qa] * 2) as *const c_void;
                    spark_cuda_memcpy_d2d_async(p_right.tx_slot(s, send_bytes_a), src_a, send_bytes_a, stream);
                }
                if send_bytes_b > 0 {
                    let src_b = (buf_gpu as *const u8).add(qb_off[send_qb] * 2) as *const c_void;
                    spark_cuda_memcpy_d2d_async(p_left.tx_slot(s, send_bytes_b), src_b, send_bytes_b, stream);
                }
                spark_cuda_stream_sync(stream);
            }
            // Launch BOTH directions simultaneously (full-duplex wire utilization!)
            if send_bytes_a > 0 {
                p_right.write_slot(s, send_bytes_a, seq);
            }
            if send_bytes_b > 0 {
                p_left.write_slot(s, send_bytes_b, seq);
            }
            if recv_bytes_a > 0 {
                p_left.wait_slot(s, recv_bytes_a, seq);
            }
            if recv_bytes_b > 0 {
                p_right.wait_slot(s, recv_bytes_b, seq);
            }
            unsafe {
                if recv_bytes_a > 0 {
                    let dst_a = (buf_gpu as *mut u8).add(qa_off[recv_qa] * 2) as *mut c_void;
                    fuego_launch_ds_bf16_add_inplace(dst_a, p_left.rx_slot(s), qa_len[recv_qa] as i32, stream);
                }
                if recv_bytes_b > 0 {
                    let dst_b = (buf_gpu as *mut u8).add(qb_off[recv_qb] * 2) as *mut c_void;
                    fuego_launch_ds_bf16_add_inplace(dst_b, p_right.rx_slot(s), qb_len[recv_qb] as i32, stream);
                }
            }
        }

        // 2. Full-Duplex AllGather (3 steps: Half A clockwise -> right, Half B counter-clockwise -> left, slots 3, 6, 7)
        const AG_SLOTS: [usize; 3] = [3, 6, 7];
        for s in 0..3 {
            let send_qa = (rank + 4 - s) % 4;
            let recv_qa = (rank + 3 - s) % 4;
            let send_qb = (rank + s) % 4;
            let recv_qb = (rank + 1 + s) % 4;
            let slot = AG_SLOTS[s];
            let send_bytes_a = qa_len[send_qa] * 2;
            let recv_bytes_a = qa_len[recv_qa] * 2;
            let send_bytes_b = qb_len[send_qb] * 2;
            let recv_bytes_b = qb_len[recv_qb] * 2;
            let seq = grp.seq;
            grp.seq += 1;
            let p_right = grp.peers[right].as_ref().unwrap();
            let p_left = grp.peers[left].as_ref().unwrap();
            unsafe {
                if send_bytes_a > 0 {
                    let src_a = (buf_gpu as *const u8).add(qa_off[send_qa] * 2) as *const c_void;
                    spark_cuda_memcpy_d2d_async(p_right.tx_slot(slot, send_bytes_a), src_a, send_bytes_a, stream);
                }
                if send_bytes_b > 0 {
                    let src_b = (buf_gpu as *const u8).add(qb_off[send_qb] * 2) as *const c_void;
                    spark_cuda_memcpy_d2d_async(p_left.tx_slot(slot, send_bytes_b), src_b, send_bytes_b, stream);
                }
                spark_cuda_stream_sync(stream);
            }
            if send_bytes_a > 0 {
                p_right.write_slot(slot, send_bytes_a, seq);
            }
            if send_bytes_b > 0 {
                p_left.write_slot(slot, send_bytes_b, seq);
            }
            if recv_bytes_a > 0 {
                p_left.wait_slot(slot, recv_bytes_a, seq);
            }
            if recv_bytes_b > 0 {
                p_right.wait_slot(slot, recv_bytes_b, seq);
            }
            unsafe {
                if recv_bytes_a > 0 {
                    let dst_a = (buf_gpu as *mut u8).add(qa_off[recv_qa] * 2) as *mut c_void;
                    spark_cuda_memcpy_d2d_async(dst_a, p_left.rx_slot(slot), recv_bytes_a, stream);
                }
                if recv_bytes_b > 0 {
                    let dst_b = (buf_gpu as *mut u8).add(qb_off[recv_qb] * 2) as *mut c_void;
                    spark_cuda_memcpy_d2d_async(dst_b, p_right.rx_slot(slot), recv_bytes_b, stream);
                }
            }
        }

        base_el += chunk_el;
    }
}

#[cfg(test)]
mod tests {
    use super::ring_rs_pieces;

    #[test]
    fn engram_ring_pieces_cover_uneven_ranks_without_exceeding_slot_capacity() {
        const SLOT: usize = 8 * 1024 * 1024;
        const WIDTH: usize = 25_600;
        for (tokens, fp8_pieces, fp4_pieces) in [
            (1268, 1, 1), (1272, 1, 1), (2540, 2, 1),
            (2544, 2, 1), (3000, 2, 1), (5632, 3, 2),
        ] {
            let base = (tokens / 4) & !1;
            let lengths = [base, base, base, tokens - 3 * base].map(|n| n * WIDTH);
            let offsets = [0, base, base * 2, base * 3].map(|n| n * WIDTH);
            for (wire_bytes, expected_pieces) in [(33, fp8_pieces), (17, fp4_pieces)] {
                let split = lengths.map(|n| n / 64 * 32);
                let mut next = [offsets, std::array::from_fn(|r| offsets[r] + split[r])];
                let mut count = 0;
                for piece in ring_rs_pieces(offsets, lengths, 32, wire_bytes, SLOT) {
                    count += 1;
                    for (dir, (off, len)) in piece.into_iter().enumerate() {
                        for r in 0..4 {
                            assert_eq!(off[r], next[dir][r]);
                            assert_eq!(len[r] % 32, 0);
                            assert!(len[r] / 32 * wire_bytes <= SLOT);
                            next[dir][r] += len[r];
                        }
                    }
                }
                assert_eq!(count, expected_pieces, "{tokens} tokens, {wire_bytes} bytes/block");
                for r in 0..4 {
                    assert_eq!(next[0][r], offsets[r] + split[r]);
                    assert_eq!(next[1][r], offsets[r] + lengths[r]);
                }
            }
        }
    }
}

/// Tile the two original halves independently, preserving the reduction order
/// for every wire block. All ranks traverse the same pieces, including empty
/// lanes on a tail piece.
fn ring_rs_pieces(
    offsets: [usize; 4],
    lengths: [usize; 4],
    unit: usize,
    wire_unit_bytes: usize,
    slot_cap: usize,
) -> impl Iterator<Item = [([usize; 4], [usize; 4]); 2]> {
    let a = lengths.map(|n| n / (2 * unit) * unit);
    let b = std::array::from_fn(|r| lengths[r] - a[r]);
    let b_off = std::array::from_fn(|r| offsets[r] + a[r]);
    let max_half = *b.iter().max().unwrap(); // B gets the alignment remainder.
    let step = (slot_cap / wire_unit_bytes) * unit;
    assert!(step > 0, "RDMA slot cannot hold one reduce-scatter wire unit ({wire_unit_bytes} bytes)");
    (0..max_half).step_by(step).map(move |start| {
        let slice = |off: [usize; 4], len: [usize; 4]| {
            (
                std::array::from_fn(|r| off[r] + start.min(len[r])),
                len.map(|n| n.saturating_sub(start).min(step)),
            )
        };
        [slice(offsets, a), slice(b_off, b)]
    })
}

/// Sequence-Parallel Prefill (`SP4`) Full-Duplex Bidirectional Ring Reduce-Scatter (FP8 wire):
/// Reduces `buf_gpu` (`[T, dim]` BF16, partitioned across 4 ranks by `r_off[r]..r_off[r]+r_len[r]` in elements,
/// each multiple of 32) so rank `grp.rank` ends with the exact 4-rank sum in `buf_gpu[r_off[rank]..+r_len[rank]]`!
/// HALF the RDMA traffic of AllReduce and ZERO 3-to-1 switch incast on BOTH Switch and Ring!
pub fn uma_reducescatter_4_fp8(
    grp: &mut RdmaGroup,
    buf_gpu: *mut c_void,
    r_off: [usize; 4],
    r_len: [usize; 4],
    stream: CudaStream,
) {
    debug_assert_eq!(grp.world_size, 4);
    let rank = grp.rank;
    uma_wait_for_slot_reuse(grp, stream);
    let wire_sz = |n: usize| -> usize { n + (n >> 5) };

    // CRS812 Switch 1-Hop Phased Non-Incast Direct Reduce-Scatter (with 2 us phase barrier!):
    // 1 GPU sync instead of 3, ZERO intermediate repack kernels (-67% GPU pack traffic!),
    // and 3 strictly barrier-synchronized permutation phases (mathematically zero 2-to-1 switch incast!).
    let max_wire = r_len.iter().map(|&n| wire_sz(n)).max().unwrap_or(0);
    static SWITCH_1HOP_RS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let allow_1hop_rs = *SWITCH_1HOP_RS.get_or_init(|| {
        std::env::var("FUEGO_SWITCH_1HOP_RS").map(|v| v != "0").unwrap_or(true)
    });
    let slot_cap = grp.slot_capacity();
    if allow_1hop_rs && use_switch_1hop_uma(grp) && max_wire <= slot_cap {
        static RDMA_PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *RDMA_PROF.get_or_init(|| std::env::var("FUEGO_SP4_SUBPROF").map(|v| v == "1").unwrap_or(false)) && rank == 0 && max_wire >= 4 * 1024 * 1024;
        let tp0 = if prof { Some(std::time::Instant::now()) } else { None };
        // Pack phase d=1 first, sync, then asynchronously pack d=2 & d=3 on GPU WHILE d=1 RDMA runs on wire!
        unsafe {
            let dst1 = (rank + 1) % 4;
            let n_el1 = r_len[dst1];
            if n_el1 > 0 {
                let src = (buf_gpu as *const u8).add(r_off[dst1] * 2) as *const c_void;
                let p_dst = grp.peers[dst1].as_ref().unwrap();
                fuego_launch_ds_bf16_to_wire_fp8(src, p_dst.tx_slot(0, wire_sz(n_el1)), n_el1 as i32, stream);
            }
            spark_cuda_stream_sync(stream);
            for d in 2..=3usize {
                let dst_r = (rank + d) % 4;
                let n_el = r_len[dst_r];
                if n_el > 0 {
                    let src = (buf_gpu as *const u8).add(r_off[dst_r] * 2) as *const c_void;
                    let p_dst = grp.peers[dst_r].as_ref().unwrap();
                    fuego_launch_ds_bf16_to_wire_fp8(src, p_dst.tx_slot(d - 1, wire_sz(n_el)), n_el as i32, stream);
                }
            }
        }
        let tp1 = if prof { Some(std::time::Instant::now()) } else { None };
        static SWITCH_CHUNK_BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let chunk_b = *SWITCH_CHUNK_BYTES.get_or_init(|| {
            std::env::var("FUEGO_SWITCH_CHUNK_KB").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(8192).max(64) * 1024
        });
        let mut rx_ptrs = [std::ptr::null::<c_void>(); 3];
        for d in 1..=3usize {
            if d == 2 {
                // Ensure async d=2 & d=3 packs completed during d=1 wire transfer (zero wait when d=1 wire > 0.15ms!)
                unsafe { spark_cuda_stream_sync(stream); }
            }
            let dst_r = (rank + d) % 4;
            let src_r = (rank + 4 - d) % 4;
            let send_b = wire_sz(r_len[dst_r]);
            let recv_b = wire_sz(r_len[rank]);
            let sl = d - 1;
            let mut off = 0usize;
            let mut prev_wait: Option<(usize, u64)> = None;
            while off < max_wire {
                let s_n = send_b.saturating_sub(off).min(chunk_b);
                let r_n = recv_b.saturating_sub(off).min(chunk_b);
                let seq = grp.seq;
                grp.seq += 1;
                if s_n > 0 {
                    grp.peers[dst_r].as_ref().unwrap().write_slot_sub(sl, off, s_n, seq);
                }
                if let Some((pr, pseq)) = prev_wait.take() {
                    grp.peers[src_r].as_ref().unwrap().wait_slot(sl, pr, pseq);
                }
                if r_n > 0 {
                    prev_wait = Some((r_n, seq));
                }
                off += chunk_b;
            }
            if let Some((pr, pseq)) = prev_wait {
                grp.peers[src_r].as_ref().unwrap().wait_slot(sl, pr, pseq);
            }
            if recv_b > 0 {
                rx_ptrs[d - 1] = grp.peers[src_r].as_ref().unwrap().rx_slot(sl);
            }
            // 2 us 1-hop phase barrier guarantees zero phase skew / zero 2-to-1 switch incast!
            if d < 3 {
                grp.exchange_reuse_credits();
            }
        }
        let tp2 = if prof { Some(std::time::Instant::now()) } else { None };
        let my_n = r_len[rank];
        if my_n > 0 {
            unsafe {
                let my_dst = (buf_gpu as *mut u8).add(r_off[rank] * 2) as *mut c_void;
                fuego_launch_ds_wire_fp8_reduce3_bf16(
                    my_dst, rx_ptrs[0], rx_ptrs[1], rx_ptrs[2], my_n as i32, stream,
                );
            }
        }
        if prof {
            unsafe { spark_cuda_stream_sync(stream); }
            let tp3 = std::time::Instant::now();
            static CNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let c = CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if c < 4 || c % 20 == 0 {
                let pk = tp1.unwrap().duration_since(tp0.unwrap()).as_secs_f64() * 1e3;
                let wr = tp2.unwrap().duration_since(tp1.unwrap()).as_secs_f64() * 1e3;
                let un = tp3.duration_since(tp2.unwrap()).as_secs_f64() * 1e3;
                eprintln!("[RS-1HOP-PROF #{} wire={:.2}MB] pack={:.2}ms wire={:.2}ms ({:.1}GB/s) unpack={:.2}ms",
                    c, max_wire as f64 / 1e6, pk, wr, (3.0 * max_wire as f64) / (wr * 1e6), un);
            }
        }
        return;
    }

    static USE_PREFILL_FP4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let fp4_wire = *USE_PREFILL_FP4.get_or_init(|| {
        std::env::var("FUEGO_RDMA_PREFILL_FP4").map(|v| v == "1").unwrap_or(false)
    });
    let wire_sz_rs = |n: usize| -> usize {
        if fp4_wire { (n >> 1) + (n >> 5) } else { n + (n >> 5) }
    };

    for (piece, [a, b]) in ring_rs_pieces(r_off, r_len, 32, wire_sz_rs(32), slot_cap).enumerate() {
        if piece > 0 {
            uma_wait_for_slot_reuse(grp, stream);
        }
        ring_rs_flat_piece(grp, buf_gpu, a, b, fp4_wire, wire_sz_rs, stream);
    }
}

fn ring_rs_flat_piece(
    grp: &mut RdmaGroup,
    buf_gpu: *mut c_void,
    (qa_off, qa_len): ([usize; 4], [usize; 4]),
    (qb_off, qb_len): ([usize; 4], [usize; 4]),
    fp4_wire: bool,
    wire_sz_rs: impl Fn(usize) -> usize,
    stream: CudaStream,
) {
    let rank = grp.rank;
    let left = (rank + 3) % 4;
    let right = (rank + 1) % 4;
    for s in 0..3 {
        let send_qa = (rank + 3 - s) % 4;
        let recv_qa = (rank + 6 - s) % 4;
        let send_qb = (rank + 1 + s) % 4;
        let recv_qb = (rank + 2 + s) % 4;
        let na = qa_len[send_qa];
        let rna = qa_len[recv_qa];
        let nb = qb_len[send_qb];
        let rnb = qb_len[recv_qb];
        let seq = grp.seq;
        grp.seq += 1;
        let p_right = grp.peers[right].as_ref().unwrap();
        let p_left = grp.peers[left].as_ref().unwrap();
        unsafe {
            if s == 0 {
                if na > 0 {
                    let src_a = (buf_gpu as *const u8).add(qa_off[send_qa] * 2) as *const c_void;
                    if fp4_wire {
                        fuego_launch_ds_bf16_to_wire_fp4(src_a, p_right.tx_slot(0, wire_sz_rs(na)), na as i32, stream);
                    } else {
                        fuego_launch_ds_bf16_to_wire_fp8(src_a, p_right.tx_slot(0, wire_sz_rs(na)), na as i32, stream);
                    }
                }
                if nb > 0 {
                    let src_b = (buf_gpu as *const u8).add(qb_off[send_qb] * 2) as *const c_void;
                    if fp4_wire {
                        fuego_launch_ds_bf16_to_wire_fp4(src_b, p_left.tx_slot(0, wire_sz_rs(nb)), nb as i32, stream);
                    } else {
                        fuego_launch_ds_bf16_to_wire_fp8(src_b, p_left.tx_slot(0, wire_sz_rs(nb)), nb as i32, stream);
                    }
                }
            }
            spark_cuda_stream_sync(stream);
        }
        if na > 0 { p_right.write_slot(s, wire_sz_rs(na), seq); }
        if nb > 0 { p_left.write_slot(s, wire_sz_rs(nb), seq); }
        if rna > 0 { p_left.wait_slot(s, wire_sz_rs(rna), seq); }
        if rnb > 0 { p_right.wait_slot(s, wire_sz_rs(rnb), seq); }
        unsafe {
            if s < 2 {
                // Fused 1-pass reduce + repack directly into next hop's TX slot (ZERO intermediate BF16 DRAM write/read!)
                if rna > 0 {
                    let loc_a = (buf_gpu as *const u8).add(qa_off[recv_qa] * 2) as *const c_void;
                    if fp4_wire {
                        fuego_launch_ds_wire_fp4_reduce1_and_repack_fp4(loc_a, p_left.rx_slot(s), p_right.tx_slot(s + 1, wire_sz_rs(rna)), rna as i32, stream);
                    } else {
                        fuego_launch_ds_wire_fp8_reduce1_and_repack_fp8(loc_a, p_left.rx_slot(s), p_right.tx_slot(s + 1, wire_sz_rs(rna)), rna as i32, stream);
                    }
                }
                if rnb > 0 {
                    let loc_b = (buf_gpu as *const u8).add(qb_off[recv_qb] * 2) as *const c_void;
                    if fp4_wire {
                        fuego_launch_ds_wire_fp4_reduce1_and_repack_fp4(loc_b, p_right.rx_slot(s), p_left.tx_slot(s + 1, wire_sz_rs(rnb)), rnb as i32, stream);
                    } else {
                        fuego_launch_ds_wire_fp8_reduce1_and_repack_fp8(loc_b, p_right.rx_slot(s), p_left.tx_slot(s + 1, wire_sz_rs(rnb)), rnb as i32, stream);
                    }
                }
            } else {
                if rna > 0 {
                    let dst_a = (buf_gpu as *mut u8).add(qa_off[recv_qa] * 2) as *mut c_void;
                    if fp4_wire {
                        fuego_launch_ds_wire_fp4_reduce_bf16(dst_a, p_left.rx_slot(s), rna as i32, 0, stream);
                    } else {
                        fuego_launch_ds_wire_fp8_reduce_bf16(dst_a, p_left.rx_slot(s), rna as i32, 0, stream);
                    }
                }
                if rnb > 0 {
                    let dst_b = (buf_gpu as *mut u8).add(qb_off[recv_qb] * 2) as *mut c_void;
                    if fp4_wire {
                        fuego_launch_ds_wire_fp4_reduce_bf16(dst_b, p_right.rx_slot(s), rnb as i32, 0, stream);
                    } else {
                        fuego_launch_ds_wire_fp8_reduce_bf16(dst_b, p_right.rx_slot(s), rnb as i32, 0, stream);
                    }
                }
            }
        }
    }
}

/// Column-Sliced Sequence-Parallel (`SP4`) Full-Duplex Bidirectional Ring Reduce-Scatter (FP8 wire):
/// Reduces columns `[col0 .. col0 + slice_cols)` of `buf_gpu` (`[T, stride_cols]` BF16) on `rdma_stream`,
/// overlapping 100% with the next column slice of `MoE W2` executing on `compute_stream`!
#[allow(clippy::too_many_arguments)]
pub fn uma_reducescatter_4_fp8_colslice(
    grp: &mut RdmaGroup,
    buf_gpu: *mut c_void,
    r_tok_off: [usize; 4],
    r_tok_len: [usize; 4],
    stride_cols: usize,
    col0: usize,
    slice_cols: usize,
    stream: CudaStream,
) {
    debug_assert_eq!(grp.world_size, 4);
    debug_assert_eq!(slice_cols % 32, 0);
    let rank = grp.rank;
    static USE_PREFILL_FP4_CS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let fp4_wire = *USE_PREFILL_FP4_CS.get_or_init(|| {
        std::env::var("FUEGO_RDMA_PREFILL_FP4").map(|v| v == "1").unwrap_or(false)
    });
    let wire_sz = |n_rows: usize| -> usize {
        let ne = n_rows * slice_cols;
        if fp4_wire { (ne >> 1) + (ne >> 5) } else { ne + (ne >> 5) }
    };

    uma_wait_for_slot_reuse(grp, stream);

    // CRS812 Switch 1-Hop Direct Pipelined Colslice Reduce-Scatter (zero ring hops, zero intermediate repack!):
    let max_wire = r_tok_len.iter().map(|&nr| wire_sz(nr)).max().unwrap_or(0);
    static SWITCH_1HOP_CS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let allow_1hop_cs = *SWITCH_1HOP_CS.get_or_init(|| {
        std::env::var("FUEGO_SWITCH_1HOP_RS").map(|v| v != "0").unwrap_or(true)
    });
    let slot_cap = grp.slot_capacity();
    if allow_1hop_cs && !fp4_wire && use_switch_1hop_uma(grp) && max_wire <= slot_cap {
        unsafe {
            for d in 1..=3usize {
                let dst_r = (rank + d) % 4;
                let nr = r_tok_len[dst_r];
                if nr > 0 {
                    let src = (buf_gpu as *const u8).add(r_tok_off[dst_r] * stride_cols * 2) as *const c_void;
                    let p_dst = grp.peers[dst_r].as_ref().unwrap();
                    fuego_launch_ds_bf16_to_wire_fp8_colslice(
                        src, p_dst.tx_slot(d - 1, wire_sz(nr)), nr as i32, stride_cols as i32, col0 as i32, slice_cols as i32, stream,
                    );
                }
            }
            spark_cuda_stream_sync(stream);
        }
        static SWITCH_CS_CHUNK_BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let chunk_b = *SWITCH_CS_CHUNK_BYTES.get_or_init(|| {
            std::env::var("FUEGO_SWITCH_CHUNK_KB").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(1024).max(64) * 1024
        });
        let mut rx_ptrs = [std::ptr::null::<c_void>(); 3];
        for d in 1..=3usize {
            let dst_r = (rank + d) % 4;
            let src_r = (rank + 4 - d) % 4;
            let send_b = wire_sz(r_tok_len[dst_r]);
            let recv_b = wire_sz(r_tok_len[rank]);
            let sl = d - 1;
            let mut off = 0usize;
            let mut prev_wait: Option<(usize, u64)> = None;
            while off < max_wire {
                let s_n = send_b.saturating_sub(off).min(chunk_b);
                let r_n = recv_b.saturating_sub(off).min(chunk_b);
                let seq = grp.seq;
                grp.seq += 1;
                if s_n > 0 {
                    grp.peers[dst_r].as_ref().unwrap().write_slot_sub(sl, off, s_n, seq);
                }
                if let Some((pr, pseq)) = prev_wait.take() {
                    grp.peers[src_r].as_ref().unwrap().wait_slot(sl, pr, pseq);
                }
                if r_n > 0 {
                    prev_wait = Some((r_n, seq));
                }
                off += chunk_b;
            }
            if let Some((pr, pseq)) = prev_wait {
                grp.peers[src_r].as_ref().unwrap().wait_slot(sl, pr, pseq);
            }
            if recv_b > 0 {
                rx_ptrs[d - 1] = grp.peers[src_r].as_ref().unwrap().rx_slot(sl);
            }
            if d < 3 {
                grp.exchange_reuse_credits();
            }
        }
        let my_nr = r_tok_len[rank];
        if my_nr > 0 {
            unsafe {
                let my_dst = (buf_gpu as *mut u8).add(r_tok_off[rank] * stride_cols * 2) as *mut c_void;
                fuego_launch_ds_wire_fp8_reduce3_bf16_colslice(
                    my_dst, rx_ptrs[0], rx_ptrs[1], rx_ptrs[2],
                    my_nr as i32, stride_cols as i32, col0 as i32, slice_cols as i32, stream,
                );
            }
        }
        return;
    }

    for (piece, [a, b]) in ring_rs_pieces(r_tok_off, r_tok_len, 1, wire_sz(1), slot_cap).enumerate() {
        if piece > 0 {
            uma_wait_for_slot_reuse(grp, stream);
        }
        ring_rs_colslice_piece(grp, buf_gpu, a, b, stride_cols, col0, slice_cols, fp4_wire, wire_sz, stream);
    }
}

#[allow(clippy::too_many_arguments)]
fn ring_rs_colslice_piece(
    grp: &mut RdmaGroup,
    buf_gpu: *mut c_void,
    (qa_row, qa_cnt): ([usize; 4], [usize; 4]),
    (qb_row, qb_cnt): ([usize; 4], [usize; 4]),
    stride_cols: usize,
    col0: usize,
    slice_cols: usize,
    fp4_wire: bool,
    wire_sz: impl Fn(usize) -> usize,
    stream: CudaStream,
) {
    let rank = grp.rank;
    let left = (rank + 3) % 4;
    let right = (rank + 1) % 4;
    for s in 0..3 {
        let send_qa = (rank + 3 - s) % 4;
        let recv_qa = (rank + 6 - s) % 4;
        let send_qb = (rank + 1 + s) % 4;
        let recv_qb = (rank + 2 + s) % 4;
        let na = qa_cnt[send_qa];
        let rna = qa_cnt[recv_qa];
        let nb = qb_cnt[send_qb];
        let rnb = qb_cnt[recv_qb];
        let seq = grp.seq;
        grp.seq += 1;
        let p_right = grp.peers[right].as_ref().unwrap();
        let p_left = grp.peers[left].as_ref().unwrap();
        unsafe {
            if s == 0 {
                if na > 0 {
                    let src_a = (buf_gpu as *const u8).add(qa_row[send_qa] * stride_cols * 2) as *const c_void;
                    if fp4_wire {
                        fuego_launch_ds_bf16_to_wire_fp4_colslice(src_a, p_right.tx_slot(0, wire_sz(na)), na as i32, stride_cols as i32, col0 as i32, slice_cols as i32, stream);
                    } else {
                        fuego_launch_ds_bf16_to_wire_fp8_colslice(src_a, p_right.tx_slot(0, wire_sz(na)), na as i32, stride_cols as i32, col0 as i32, slice_cols as i32, stream);
                    }
                }
                if nb > 0 {
                    let src_b = (buf_gpu as *const u8).add(qb_row[send_qb] * stride_cols * 2) as *const c_void;
                    if fp4_wire {
                        fuego_launch_ds_bf16_to_wire_fp4_colslice(src_b, p_left.tx_slot(0, wire_sz(nb)), nb as i32, stride_cols as i32, col0 as i32, slice_cols as i32, stream);
                    } else {
                        fuego_launch_ds_bf16_to_wire_fp8_colslice(src_b, p_left.tx_slot(0, wire_sz(nb)), nb as i32, stride_cols as i32, col0 as i32, slice_cols as i32, stream);
                    }
                }
            }
            spark_cuda_stream_sync(stream);
        }
        if na > 0 { p_right.write_slot(s, wire_sz(na), seq); }
        if nb > 0 { p_left.write_slot(s, wire_sz(nb), seq); }
        if rna > 0 { p_left.wait_slot(s, wire_sz(rna), seq); }
        if rnb > 0 { p_right.wait_slot(s, wire_sz(rnb), seq); }
        unsafe {
            if s < 2 {
                if rna > 0 {
                    let loc_a = (buf_gpu as *const u8).add(qa_row[recv_qa] * stride_cols * 2) as *const c_void;
                    if fp4_wire {
                        fuego_launch_ds_wire_fp4_reduce1_and_repack_fp4_colslice(loc_a, p_left.rx_slot(s), p_right.tx_slot(s + 1, wire_sz(rna)), rna as i32, stride_cols as i32, col0 as i32, slice_cols as i32, stream);
                    } else {
                        fuego_launch_ds_wire_fp8_reduce1_and_repack_fp8_colslice(loc_a, p_left.rx_slot(s), p_right.tx_slot(s + 1, wire_sz(rna)), rna as i32, stride_cols as i32, col0 as i32, slice_cols as i32, stream);
                    }
                }
                if rnb > 0 {
                    let loc_b = (buf_gpu as *const u8).add(qb_row[recv_qb] * stride_cols * 2) as *const c_void;
                    if fp4_wire {
                        fuego_launch_ds_wire_fp4_reduce1_and_repack_fp4_colslice(loc_b, p_right.rx_slot(s), p_left.tx_slot(s + 1, wire_sz(rnb)), rnb as i32, stride_cols as i32, col0 as i32, slice_cols as i32, stream);
                    } else {
                        fuego_launch_ds_wire_fp8_reduce1_and_repack_fp8_colslice(loc_b, p_right.rx_slot(s), p_left.tx_slot(s + 1, wire_sz(rnb)), rnb as i32, stride_cols as i32, col0 as i32, slice_cols as i32, stream);
                    }
                }
            } else {
                if rna > 0 {
                    let dst_a = (buf_gpu as *mut u8).add(qa_row[recv_qa] * stride_cols * 2) as *mut c_void;
                    if fp4_wire {
                        fuego_launch_ds_wire_fp4_reduce_bf16_colslice(dst_a, p_left.rx_slot(s), rna as i32, stride_cols as i32, col0 as i32, slice_cols as i32, 0, stream);
                    } else {
                        fuego_launch_ds_wire_fp8_reduce_bf16_colslice(dst_a, p_left.rx_slot(s), rna as i32, stride_cols as i32, col0 as i32, slice_cols as i32, 0, stream);
                    }
                }
                if rnb > 0 {
                    let dst_b = (buf_gpu as *mut u8).add(qb_row[recv_qb] * stride_cols * 2) as *mut c_void;
                    if fp4_wire {
                        fuego_launch_ds_wire_fp4_reduce_bf16_colslice(dst_b, p_right.rx_slot(s), rnb as i32, stride_cols as i32, col0 as i32, slice_cols as i32, 0, stream);
                    } else {
                        fuego_launch_ds_wire_fp8_reduce_bf16_colslice(dst_b, p_right.rx_slot(s), rnb as i32, stride_cols as i32, col0 as i32, slice_cols as i32, 0, stream);
                    }
                }
            }
        }
    }
}

/// Sequence-Parallel Prefill (`SP4`) Full-Duplex Bidirectional Ring AllGather (FP8 wire, overlapped GPU unpack):
/// Each rank starts with its own `buf_gpu[r_off[rank]..+r_len[rank]]` BF16 filled and gathers all 4 slices
/// into `buf_gpu` with ONLY 1 GPU sync (CPU-UMA forwarding overlaps GPU unpack with NIC wire transfer!).
pub fn uma_allgather_4_fp8(
    grp: &mut RdmaGroup,
    buf_gpu: *mut c_void,
    r_off: [usize; 4],
    r_len: [usize; 4],
    stream: CudaStream,
) {
    debug_assert_eq!(grp.world_size, 4);
    let rank = grp.rank;
    uma_wait_for_slot_reuse(grp, stream);
    let left = (rank + 3) % 4;
    let right = (rank + 1) % 4;
    static USE_PREFILL_FP4_AG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let fp4_wire = *USE_PREFILL_FP4_AG.get_or_init(|| {
        std::env::var("FUEGO_RDMA_PREFILL_FP4").map(|v| v == "1").unwrap_or(false)
    });
    let wire_sz = |n: usize| -> usize {
        if fp4_wire { (n >> 1) + (n >> 5) } else { n + (n >> 5) }
    };

    // CRS812 Switch 1-Hop Phased Non-Incast Direct AllGather (FP8 wire, 2 us phase barrier!):
    // Single 1-pass pack into all 3 TX slots + 1 GPU sync + 3 barrier-synced 1-hop phases with overlapped GPU unpack!
    let max_wire = r_len.iter().map(|&n| wire_sz(n)).max().unwrap_or(0);
    static SWITCH_1HOP_AG_FP8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let allow_1hop_ag = *SWITCH_1HOP_AG_FP8.get_or_init(|| {
        std::env::var("FUEGO_SWITCH_1HOP_AG").map(|v| v != "0").unwrap_or(true)
    });
    let slot_cap = grp.slot_capacity();
    if allow_1hop_ag && !fp4_wire && use_switch_1hop_uma(grp) && max_wire <= slot_cap {
        let my_n = r_len[rank];
        unsafe {
            if my_n > 0 {
                let src = (buf_gpu as *const u8).add(r_off[rank] * 2) as *const c_void;
                let p1 = grp.peers[(rank + 1) % 4].as_ref().unwrap();
                let p2 = grp.peers[(rank + 2) % 4].as_ref().unwrap();
                let p3 = grp.peers[(rank + 3) % 4].as_ref().unwrap();
                fuego_launch_ds_bf16_to_wire_fp8_bcast3(
                    src, p1.tx_slot(3, wire_sz(my_n)), p2.tx_slot(3, wire_sz(my_n)), p3.tx_slot(3, wire_sz(my_n)), my_n as i32, stream,
                );
            }
            spark_cuda_stream_sync(stream);
        }
        static SWITCH_CHUNK_AG_BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let chunk_b = *SWITCH_CHUNK_AG_BYTES.get_or_init(|| {
            std::env::var("FUEGO_SWITCH_CHUNK_KB").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(1024).max(64) * 1024
        });
        let send_b = wire_sz(my_n);
        for d in 1..=3usize {
            let dst_r = (rank + d) % 4;
            let src_r = (rank + 4 - d) % 4;
            let recv_n = r_len[src_r];
            let recv_b = wire_sz(recv_n);
            let mut off = 0usize;
            let mut prev_wait: Option<(usize, u64)> = None;
            while off < max_wire {
                let s_n = send_b.saturating_sub(off).min(chunk_b);
                let r_n = recv_b.saturating_sub(off).min(chunk_b);
                let seq = grp.seq;
                grp.seq += 1;
                if s_n > 0 {
                    grp.peers[dst_r].as_ref().unwrap().write_slot_sub(3, off, s_n, seq);
                }
                if let Some((pr, pseq)) = prev_wait.take() {
                    grp.peers[src_r].as_ref().unwrap().wait_slot(3, pr, pseq);
                }
                if r_n > 0 {
                    prev_wait = Some((r_n, seq));
                }
                off += chunk_b;
            }
            if let Some((pr, pseq)) = prev_wait {
                grp.peers[src_r].as_ref().unwrap().wait_slot(3, pr, pseq);
            }
            if recv_n > 0 {
                let p_src = grp.peers[src_r].as_ref().unwrap();
                unsafe {
                    let dst = (buf_gpu as *mut u8).add(r_off[src_r] * 2) as *mut c_void;
                    fuego_launch_ds_wire_fp8_reduce_bf16(dst, p_src.rx_slot(3), recv_n as i32, 1, stream);
                }
            }
            if d < 3 {
                grp.exchange_reuse_credits();
            }
        }
        return;
    }

    const AG_SLOTS: [usize; 3] = [3, 6, 7];
    let mut qa_off = [0usize; 4];
    let mut qa_len = [0usize; 4];
    let mut qb_off = [0usize; 4];
    let mut qb_len = [0usize; 4];
    for q in 0..4 {
        let ha = (r_len[q] / 2) & !31usize;
        qa_off[q] = r_off[q];
        qa_len[q] = ha;
        qb_off[q] = r_off[q] + ha;
        qb_len[q] = r_len[q] - ha;
    }

    let mut deferred_unpack: Vec<(usize, *const c_void, usize)> = Vec::with_capacity(6);
    for s in 0..3 {
        let send_qa = (rank + 4 - s) % 4;
        let recv_qa = (rank + 3 - s) % 4;
        let send_qb = (rank + s) % 4;
        let recv_qb = (rank + 1 + s) % 4;
        let slot = AG_SLOTS[s];
        let na = qa_len[send_qa];
        let rna = qa_len[recv_qa];
        let nb = qb_len[send_qb];
        let rnb = qb_len[recv_qb];
        let seq = grp.seq;
        grp.seq += 1;
        let p_right = grp.peers[right].as_ref().unwrap();
        let p_left = grp.peers[left].as_ref().unwrap();
        if s == 0 {
            unsafe {
                if na > 0 {
                    let src_a = (buf_gpu as *const u8).add(qa_off[send_qa] * 2) as *const c_void;
                    if fp4_wire {
                        fuego_launch_ds_bf16_to_wire_fp4(src_a, p_right.tx_slot(slot, wire_sz(na)), na as i32, stream);
                    } else {
                        fuego_launch_ds_bf16_to_wire_fp8(src_a, p_right.tx_slot(slot, wire_sz(na)), na as i32, stream);
                    }
                }
                if nb > 0 {
                    let src_b = (buf_gpu as *const u8).add(qb_off[send_qb] * 2) as *const c_void;
                    if fp4_wire {
                        fuego_launch_ds_bf16_to_wire_fp4(src_b, p_left.tx_slot(slot, wire_sz(nb)), nb as i32, stream);
                    } else {
                        fuego_launch_ds_bf16_to_wire_fp8(src_b, p_left.tx_slot(slot, wire_sz(nb)), nb as i32, stream);
                    }
                }
                spark_cuda_stream_sync(stream);
            }
            if na > 0 { p_right.write_slot(slot, wire_sz(na), seq); }
            if nb > 0 { p_left.write_slot(slot, wire_sz(nb), seq); }
        } else {
            let prev = AG_SLOTS[s - 1];
            if na > 0 { p_right.write_slot_from_rx(slot, p_left, prev, wire_sz(na), seq); }
            if nb > 0 { p_left.write_slot_from_rx(slot, p_right, prev, wire_sz(nb), seq); }
        }
        for (off_el, rx_ptr, n_el) in deferred_unpack.drain(..) {
            unsafe {
                let dst = (buf_gpu as *mut u8).add(off_el * 2) as *mut c_void;
                if fp4_wire {
                    fuego_launch_ds_wire_fp4_reduce_bf16(dst, rx_ptr, n_el as i32, 1, stream);
                } else {
                    fuego_launch_ds_wire_fp8_reduce_bf16(dst, rx_ptr, n_el as i32, 1, stream);
                }
            }
        }
        if rna > 0 { p_left.wait_slot(slot, wire_sz(rna), seq); }
        if rnb > 0 { p_right.wait_slot(slot, wire_sz(rnb), seq); }
        if rna > 0 { deferred_unpack.push((qa_off[recv_qa], p_left.rx_slot(slot), rna)); }
        if rnb > 0 { deferred_unpack.push((qb_off[recv_qb], p_right.rx_slot(slot), rnb)); }
    }
    for (off_el, rx_ptr, n_el) in deferred_unpack.drain(..) {
        unsafe {
            let dst = (buf_gpu as *mut u8).add(off_el * 2) as *mut c_void;
            if fp4_wire {
                fuego_launch_ds_wire_fp4_reduce_bf16(dst, rx_ptr, n_el as i32, 1, stream);
            } else {
                fuego_launch_ds_wire_fp8_reduce_bf16(dst, rx_ptr, n_el as i32, 1, stream);
            }
        }
    }
}

/// Sequence-Parallel Prefill (`SP4`) Full-Duplex Bidirectional Ring AllGather (exact raw bytes, e.g. routing/KV):
pub fn uma_allgather_4_raw(
    grp: &mut RdmaGroup,
    buf_gpu: *mut c_void,
    r_off_bytes: [usize; 4],
    r_len_bytes: [usize; 4],
    stream: CudaStream,
) {
    debug_assert_eq!(grp.world_size, 4);
    let rank = grp.rank;
    uma_wait_for_slot_reuse(grp, stream);
    let max_b = r_len_bytes.iter().copied().max().unwrap_or(0);
    static SWITCH_1HOP_AG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let allow_1hop_ag = *SWITCH_1HOP_AG.get_or_init(|| {
        std::env::var("FUEGO_SWITCH_1HOP_AG").map(|v| v != "0").unwrap_or(true)
    });
    let slot_cap = grp.slot_capacity();
    if allow_1hop_ag && use_switch_1hop_uma(grp) && max_b <= slot_cap {
        static AG_PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *AG_PROF.get_or_init(|| std::env::var("FUEGO_SP4_SUBPROF").map(|v| v == "1").unwrap_or(false)) && rank == 0 && max_b >= 2 * 1024 * 1024;
        let tp0 = if prof { Some(std::time::Instant::now()) } else { None };
        static SWITCH_CHUNK_RAW_BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let chunk_b = *SWITCH_CHUNK_RAW_BYTES.get_or_init(|| {
            std::env::var("FUEGO_SWITCH_CHUNK_KB").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(8192).max(64) * 1024
        });
        let my_b = r_len_bytes[rank];
        unsafe {
            if my_b > 0 {
                let src = (buf_gpu as *const u8).add(r_off_bytes[rank]) as *const c_void;
                let dst1 = (rank + 1) % 4;
                spark_cuda_memcpy_d2d_async(grp.peers[dst1].as_ref().unwrap().tx_slot(3, my_b), src, my_b, stream);
            }
            spark_cuda_stream_sync(stream);
            if my_b > 0 {
                let src = (buf_gpu as *const u8).add(r_off_bytes[rank]) as *const c_void;
                for d in 2..=3usize {
                    let dst_r = (rank + d) % 4;
                    spark_cuda_memcpy_d2d_async(grp.peers[dst_r].as_ref().unwrap().tx_slot(3, my_b), src, my_b, stream);
                }
            }
        }
        let tp1 = if prof { Some(std::time::Instant::now()) } else { None };
        for d in 1..=3usize {
            if d == 2 {
                unsafe { spark_cuda_stream_sync(stream); }
            }
            let dst_r = (rank + d) % 4;
            let src_r = (rank + 4 - d) % 4;
            let recv_b = r_len_bytes[src_r];
            let mut off = 0usize;
            let mut prev_wait: Option<(usize, u64)> = None;
            while off < max_b {
                let s_n = my_b.saturating_sub(off).min(chunk_b);
                let r_n = recv_b.saturating_sub(off).min(chunk_b);
                let seq = grp.seq;
                grp.seq += 1;
                if s_n > 0 {
                    grp.peers[dst_r].as_ref().unwrap().write_slot_sub(3, off, s_n, seq);
                }
                if let Some((pr, pseq)) = prev_wait.take() {
                    grp.peers[src_r].as_ref().unwrap().wait_slot(3, pr, pseq);
                }
                if r_n > 0 {
                    prev_wait = Some((r_n, seq));
                }
                off += chunk_b;
            }
            if let Some((pr, pseq)) = prev_wait {
                grp.peers[src_r].as_ref().unwrap().wait_slot(3, pr, pseq);
            }
            if recv_b > 0 {
                let p_src = grp.peers[src_r].as_ref().unwrap();
                unsafe {
                    let dst = (buf_gpu as *mut u8).add(r_off_bytes[src_r]) as *mut c_void;
                    spark_cuda_memcpy_d2d_async(dst, p_src.rx_slot(3), recv_b, stream);
                }
            }
            if d < 3 {
                grp.exchange_reuse_credits();
            }
        }
        if prof {
            unsafe { spark_cuda_stream_sync(stream); }
            let tp2 = std::time::Instant::now();
            static AG_CNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let c = AG_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if c < 3 || c % 20 == 0 {
                let cp = tp1.unwrap().duration_since(tp0.unwrap()).as_secs_f64() * 1e3;
                let wr = tp2.duration_since(tp1.unwrap()).as_secs_f64() * 1e3;
                eprintln!("[AG-1HOP-PROF #{} wire={:.2}MB] copy1={:.2}ms wire+rx={:.2}ms ({:.1}GB/s)",
                    c, max_b as f64 / 1e6, cp, wr, (3.0 * max_b as f64) / (wr * 1e6));
            }
        }
        return;
    }

    let left = (rank + 3) % 4;
    let right = (rank + 1) % 4;
    const AG_SLOTS: [usize; 3] = [3, 6, 7];

    let mut qa_off = [0usize; 4];
    let mut qa_len = [0usize; 4];
    let mut qb_off = [0usize; 4];
    let mut qb_len = [0usize; 4];
    for q in 0..4 {
        let ha = (r_len_bytes[q] / 2) & !15usize;
        qa_off[q] = r_off_bytes[q];
        qa_len[q] = ha;
        qb_off[q] = r_off_bytes[q] + ha;
        qb_len[q] = r_len_bytes[q] - ha;
    }
    let mut deferred_copy: Vec<(usize, *const c_void, usize)> = Vec::with_capacity(6);
    for s in 0..3 {
        let send_qa = (rank + 4 - s) % 4;
        let recv_qa = (rank + 3 - s) % 4;
        let send_qb = (rank + s) % 4;
        let recv_qb = (rank + 1 + s) % 4;
        let slot = AG_SLOTS[s];
        let na = qa_len[send_qa];
        let rna = qa_len[recv_qa];
        let nb = qb_len[send_qb];
        let rnb = qb_len[recv_qb];
        let seq = grp.seq;
        grp.seq += 1;
        let p_right = grp.peers[right].as_ref().unwrap();
        let p_left = grp.peers[left].as_ref().unwrap();
        if s == 0 {
            unsafe {
                if na > 0 {
                    spark_cuda_memcpy_d2d_async(p_right.tx_slot(slot, na), (buf_gpu as *const u8).add(qa_off[send_qa]) as *const c_void, na, stream);
                }
                if nb > 0 {
                    spark_cuda_memcpy_d2d_async(p_left.tx_slot(slot, nb), (buf_gpu as *const u8).add(qb_off[send_qb]) as *const c_void, nb, stream);
                }
                spark_cuda_stream_sync(stream);
            }
            if na > 0 { p_right.write_slot(slot, na, seq); }
            if nb > 0 { p_left.write_slot(slot, nb, seq); }
        } else {
            // Zero-copy RDMA forward directly from prev RX buffer (ZERO CPU memcpy!)
            let prev = AG_SLOTS[s - 1];
            if na > 0 { p_right.write_slot_from_rx(slot, p_left, prev, na, seq); }
            if nb > 0 { p_left.write_slot_from_rx(slot, p_right, prev, nb, seq); }
        }
        // Overlap previous step's GPU D2D copy with THIS step's NIC wire transfer!
        for (dst_off, rx_ptr, n_b) in deferred_copy.drain(..) {
            unsafe {
                spark_cuda_memcpy_d2d_async((buf_gpu as *mut u8).add(dst_off) as *mut c_void, rx_ptr, n_b, stream);
            }
        }
        if rna > 0 { p_left.wait_slot(slot, rna, seq); }
        if rnb > 0 { p_right.wait_slot(slot, rnb, seq); }
        if rna > 0 { deferred_copy.push((qa_off[recv_qa], p_left.rx_slot(slot), rna)); }
        if rnb > 0 { deferred_copy.push((qb_off[recv_qb], p_right.rx_slot(slot), rnb)); }
    }
    for (dst_off, rx_ptr, n_b) in deferred_copy.drain(..) {
        unsafe {
            spark_cuda_memcpy_d2d_async((buf_gpu as *mut u8).add(dst_off) as *mut c_void, rx_ptr, n_b, stream);
        }
    }
}
