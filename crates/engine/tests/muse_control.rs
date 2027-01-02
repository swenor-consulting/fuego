#[path = "../src/muse_control.rs"]
mod muse_control;

use fuego_rdma::{RdmaGroup, RdmaPeer, SparkRdmaPeerRaw, Topology};
use muse_control::{recv_ctrl, recv_ctrl_group, send_ctrl, send_ctrl_group, TpCtrl};
use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{c_char, c_void, CStr},
};

const MAX: usize = 16384;
const DATA: usize = 3;
const STATS: [u8; 8] = [42, 0, 0, 0, 0, 0, 0, 64];
type Key = (u16, u16, usize);

thread_local! {
    static WIRE: RefCell<HashMap<Key, (u64, Vec<u8>)>> = RefCell::default();
}

struct Link {
    from: u16,
    to: u16,
    tx: Vec<u8>,
    rx: Vec<u8>,
}

#[no_mangle]
unsafe extern "C" fn __wrap_fuego_rdma_peer_connect(
    _: i32,
    to: *const c_char,
    from: i32,
    _: i32,
    _: *const c_char,
    _: i32,
    _: *const c_char,
    _: i32,
    capacity: usize,
) -> *mut SparkRdmaPeerRaw {
    assert_eq!(capacity, MAX);
    Box::into_raw(Box::new(Link {
        from: from as u16,
        to: CStr::from_ptr(to).to_str().unwrap().parse().unwrap(),
        tx: vec![0; MAX * 8],
        rx: vec![0; MAX * 8],
    }))
    .cast()
}

#[no_mangle]
unsafe extern "C" fn __wrap_fuego_rdma_peer_destroy(p: *mut SparkRdmaPeerRaw) {
    drop(Box::from_raw(p.cast::<Link>()));
}

#[no_mangle]
unsafe extern "C" fn __wrap_fuego_rdma_peer_tx_slot(
    p: *mut SparkRdmaPeerRaw,
    slot: i32,
) -> *mut c_void {
    (*p.cast::<Link>())
        .tx
        .as_mut_ptr()
        .add(slot as usize * MAX)
        .cast()
}

#[no_mangle]
unsafe extern "C" fn __wrap_fuego_rdma_peer_rx_slot(
    p: *mut SparkRdmaPeerRaw,
    slot: i32,
) -> *mut c_void {
    (*p.cast::<Link>())
        .rx
        .as_mut_ptr()
        .add(slot as usize * MAX)
        .cast()
}

#[no_mangle]
unsafe extern "C" fn __wrap_fuego_rdma_peer_write(
    p: *mut SparkRdmaPeerRaw,
    slot: i32,
    bytes: usize,
    seq: u64,
) -> i32 {
    let p = &*p.cast::<Link>();
    let slot = slot as usize;
    WIRE.with_borrow_mut(|wire| {
        let (generation, rx) = wire.entry((p.from, p.to, slot)).or_default();
        if rx.len() < bytes {
            rx.resize(bytes, 0);
        }
        // Unlike a message queue, the successor overwrites the same RX bytes before they are read.
        rx[..bytes].copy_from_slice(&p.tx[slot * MAX..slot * MAX + bytes]);
        *generation = seq;
    });
    0
}

#[no_mangle]
unsafe extern "C" fn __wrap_fuego_rdma_peer_poll(
    p: *mut SparkRdmaPeerRaw,
    slot: i32,
    _: i32,
    seq: u64,
) -> i32 {
    let p = &mut *p.cast::<Link>();
    let slot = slot as usize;
    WIRE.with_borrow(|wire| match wire.get(&(p.to, p.from, slot)) {
        Some((generation, bytes)) if *generation >= seq => {
            p.rx[slot * MAX..slot * MAX + bytes.len()].copy_from_slice(bytes);
            1
        }
        _ => 0,
    })
}

fn group(rank: usize, world: usize) -> RdmaGroup {
    RdmaGroup::new(
        rank,
        world,
        Topology::Switch,
        (0..world)
            .map(|r| {
                (r != rank).then(|| {
                    RdmaPeer::connect(false, &r.to_string(), rank as u16, "fake", 0, None, MAX)
                        .unwrap()
                })
            })
            .collect(),
    )
}

fn send(root: &mut RdmaGroup, cmd: &TpCtrl) {
    if root.world_size == 2 {
        send_ctrl(root.peers[1].as_mut().unwrap(), cmd);
    } else {
        send_ctrl_group(root, cmd);
    }
}

fn recv(worker: &mut RdmaGroup) -> TpCtrl {
    if worker.world_size == 2 {
        recv_ctrl(worker.peers[0].as_mut().unwrap())
    } else {
        recv_ctrl_group(worker)
    }
}

fn consume_data_seq(group: &mut RdmaGroup) -> u64 {
    let seq = if group.world_size == 2 {
        &mut group.peers[1 - group.rank].as_mut().unwrap().seq
    } else {
        &mut group.seq
    };
    let current = *seq;
    *seq += 1;
    current
}

fn send_data(root: &mut RdmaGroup, slot: usize) {
    let seq = consume_data_seq(root);
    for peer in root.peers.iter().flatten() {
        unsafe {
            std::ptr::copy_nonoverlapping(
                STATS.as_ptr(),
                peer.tx_slot(slot, STATS.len()).cast(),
                STATS.len(),
            );
        }
        peer.write_slot(slot, STATS.len(), seq);
    }
}

fn check_data(worker: &mut RdmaGroup, slot: usize) {
    let seq = consume_data_seq(worker);
    let peer = worker.peers[0].as_ref().unwrap();
    assert!(peer.poll_slot(slot, false, seq));
    let observed =
        unsafe { std::slice::from_raw_parts(peer.rx_slot(slot).cast::<u8>(), STATS.len()) };
    assert_eq!(observed, STATS, "next command overwrote unread stats");
}

fn check_cmd(worker: &mut RdmaGroup, expected: &TpCtrl) {
    let observed = recv(worker);
    assert_eq!(
        (observed.cmd, observed.count),
        (expected.cmd, expected.count),
        "next stats write overwrote unread command"
    );
    assert_eq!(observed.tokens, expected.tokens);
}

fn overlap(world: usize, control_first: bool) {
    overlap_with_slot(world, control_first, DATA);
}

fn overlap_with_slot(world: usize, control_first: bool, slot: usize) {
    WIRE.with_borrow_mut(HashMap::clear);
    let mut root = group(0, world);
    let mut cmd = TpCtrl::new(7, 42, 0, 0);
    cmd.tokens[0] = 123;
    cmd.tokens[2047] = 456;
    if control_first {
        send(&mut root, &cmd);
        send_data(&mut root, slot);
    } else {
        send_data(&mut root, slot);
        send(&mut root, &cmd);
    }
    for rank in 1..world {
        let mut worker = group(rank, world);
        if control_first {
            check_cmd(&mut worker, &cmd);
            check_data(&mut worker, slot);
        } else {
            check_data(&mut worker, slot);
            check_cmd(&mut worker, &cmd);
        }
    }
}

#[test]
fn tp2_control_then_stats() {
    overlap(2, true);
}
#[test]
fn tp2_stats_then_control() {
    overlap(2, false);
}
#[test]
fn tp4_control_then_stats() {
    overlap(4, true);
}
#[test]
fn tp4_stats_then_control() {
    overlap(4, false);
}

#[test]
fn tp4_bandwidth_ring_final_gather_does_not_alias_control() {
    overlap_with_slot(4, false, 7);
    overlap_with_slot(4, true, 7);
}

#[test]
fn command_reuse_requires_the_matching_copy_ack() {
    use muse_control::try_send_ctrl;
    use std::time::{Duration, Instant};

    WIRE.with_borrow_mut(HashMap::clear);
    let mut root = group(0, 2);
    let mut worker = group(1, 2);
    let first = TpCtrl::new(1, 12, 0, 0);
    let second = TpCtrl::new(7, 42, 0, 0);
    let third = TpCtrl::new(4, 17, 0, 0);

    send(&mut root, &first);
    let blocked = |root: &mut RdmaGroup, cmd: &TpCtrl, pending, budget| {
        let peer = root.peers[1].as_mut().unwrap();
        assert_eq!(
            try_send_ctrl(peer, cmd, peer.seq, Instant::now() + budget),
            Err(pending),
            "mailbox accepted a new command without the previous matching copy ACK"
        );
    };
    blocked(&mut root, &second, 1, Duration::ZERO);
    check_cmd(&mut worker, &first);

    send(&mut root, &second);
    blocked(&mut root, &third, 2, Duration::from_millis(2));
    check_cmd(&mut worker, &second);

    send(&mut root, &third);
    check_cmd(&mut worker, &third);
}
