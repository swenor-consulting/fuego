//! Exercise slot handoffs with deferred TX DMA and a delayed RX reader.
use fuego_rdma::{RdmaGroup, RdmaPeer, SparkRdmaPeerRaw, Topology};
use std::{
    collections::HashMap,
    ffi::{c_char, c_void, CStr},
    sync::{Condvar, LazyLock, Mutex},
    time::Duration,
};

const MAX: usize = 2048;
const INLINE: usize = 256;
type Key = (usize, usize, i32, u64);
static TRANSPORT: LazyLock<Mutex<Transport>> = LazyLock::new(Mutex::default);
static SCENARIO: Mutex<()> = Mutex::new(());
static READY: Condvar = Condvar::new();
const CREDIT: i32 = -1;

#[derive(Default)]
struct Transport {
    events: HashMap<Key, Vec<u8>>,
    delayed: Option<DelayedRead>,
}

struct DelayedRead {
    key: Key,
    released: bool,
    latest: Vec<u8>,
}

impl DelayedRead {
    fn new(key: Key) -> Self {
        Self {
            key,
            released: false,
            latest: Vec::new(),
        }
    }
}

fn scenario(delay: Option<Key>, run: impl FnOnce()) {
    let _scenario = SCENARIO.lock().unwrap_or_else(|e| e.into_inner());
    *TRANSPORT.lock().unwrap() = Transport {
        delayed: delay.map(DelayedRead::new),
        ..Transport::default()
    };
    run();
}

struct Link {
    own: usize,
    other: usize,
    tx: [[u8; MAX]; 8],
    rx: [[u8; MAX]; 8],
    late: Option<(i32, usize, u64)>,
}

impl Link {
    fn send(&self, slot: i32, seq: u64, bytes: Vec<u8>) {
        let mut state = TRANSPORT.lock().unwrap();
        if let Some(read) = &mut state.delayed {
            let (src, dst, old_slot, old_seq) = read.key;
            if (self.own, self.other, slot) == (src, dst, old_slot) && seq >= old_seq {
                // Both writes land in the same receive slot. A shorter write
                // replaces only the prefix, not any older bytes after it.
                if read.latest.len() < bytes.len() {
                    read.latest.resize(bytes.len(), 0);
                }
                read.latest[..bytes.len()].copy_from_slice(&bytes);
                read.released |= seq > old_seq;
            }
        }
        assert!(state
            .events
            .insert((self.own, self.other, slot, seq), bytes)
            .is_none());
        READY.notify_all();
    }

    fn receive(&self, slot: i32, seq: u64) -> Vec<u8> {
        let key = (self.other, self.own, slot, seq);
        let state = TRANSPORT.lock().unwrap();
        let mut state = READY
            .wait_timeout_while(state, Duration::from_secs(3), |state| {
                !state.events.contains_key(&key)
                    || state
                        .delayed
                        .as_ref()
                        .is_some_and(|read| read.key == key && !read.released)
            })
            .unwrap()
            .0;
        let old = state
            .events
            .remove(&key)
            .expect("a fake RDMA receive or credit was never posted");
        if let Some(read) = &state.delayed {
            if read.key == key {
                assert!(
                    read.released,
                    "slow RX was never released by the sender's wait or later write"
                );
                return read.latest[..old.len()].to_vec();
            }
        }
        old
    }

    // Use the *current* producer bytes, not a saved copy of the bytes at post time.
    fn complete_dma(&mut self) {
        if let Some((slot, bytes, seq)) = self.late.take() {
            self.send(slot, seq, self.tx[slot as usize][..bytes].to_vec());
        }
    }
}

#[no_mangle]
unsafe extern "C" fn __wrap_fuego_rdma_peer_connect(
    _: i32,
    address: *const c_char,
    port: i32,
    _: i32,
    _: *const c_char,
    _: i32,
    _: *const c_char,
    _: i32,
    max_payload: usize,
) -> *mut SparkRdmaPeerRaw {
    assert_eq!(max_payload, MAX);
    let other = CStr::from_ptr(address).to_str().unwrap().parse().unwrap();
    Box::into_raw(Box::new(Link {
        own: port as usize,
        other,
        tx: [[0; MAX]; 8],
        rx: [[0; MAX]; 8],
        late: None,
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
    (*p.cast::<Link>()).tx[slot as usize].as_mut_ptr().cast()
}

#[no_mangle]
unsafe extern "C" fn __wrap_fuego_rdma_peer_rx_slot(
    p: *mut SparkRdmaPeerRaw,
    slot: i32,
) -> *mut c_void {
    (*p.cast::<Link>()).rx[slot as usize].as_mut_ptr().cast()
}

#[no_mangle]
unsafe extern "C" fn __wrap_fuego_rdma_peer_write(
    p: *mut SparkRdmaPeerRaw,
    slot: i32,
    bytes: usize,
    seq: u64,
) -> i32 {
    let link = &mut *p.cast::<Link>();
    if link.own == 1 && link.other == 2 && slot == 6 && bytes > INLINE {
        assert!(link.late.replace((slot, bytes, seq)).is_none());
    } else {
        // If a successor was able to repack slot 6, run the NIC read now.
        link.complete_dma();
        link.send(slot, seq, link.tx[slot as usize][..bytes].to_vec());
    }
    0
}

#[no_mangle]
unsafe extern "C" fn __wrap_fuego_rdma_peer_wait(
    p: *mut SparkRdmaPeerRaw,
    slot: i32,
    bytes: usize,
    seq: u64,
) {
    let link = &mut *p.cast::<Link>();
    let data = link.receive(slot, seq);
    assert_eq!(data.len(), bytes);
    link.rx[slot as usize][..bytes].copy_from_slice(&data);
}

#[no_mangle]
unsafe extern "C" fn __wrap_fuego_rdma_peer_signal_reuse(
    p: *mut SparkRdmaPeerRaw,
    seq: u64,
) -> i32 {
    let link = &mut *p.cast::<Link>();
    // While firmware processes the credit write, complete the queued data WR.
    // Switching to sideband must not write a byte of the delayed payload slot.
    link.complete_dma();
    link.send(CREDIT, seq, Vec::new());
    0
}

#[no_mangle]
unsafe extern "C" fn __wrap_fuego_rdma_peer_wait_reuse(p: *mut SparkRdmaPeerRaw, seq: u64) {
    let link = &*p.cast::<Link>();
    {
        let mut state = TRANSPORT.lock().unwrap();
        if let Some(read) = &mut state.delayed {
            let (src, dst, _, old_seq) = read.key;
            // Keep the receiver parked until the sender actually enters the
            // wait for its credit. Posting a sideband signal is not enough.
            if (link.own, link.other) == (src, dst) && seq > old_seq {
                read.released = true;
                READY.notify_all();
            }
        }
    }
    assert!(link.receive(CREDIT, seq).is_empty());
}

fn peer(rank: usize, other: usize) -> RdmaPeer {
    RdmaPeer::connect(false, &other.to_string(), rank as u16, "fake", 0, None, MAX).unwrap()
}

fn run_ranks<T: Send>(
    world: usize,
    topo: Topology,
    run: impl Fn(&mut RdmaGroup) -> T + Sync,
) -> Vec<T> {
    std::thread::scope(|scope| {
        let run = &run;
        let jobs: Vec<_> = (0..world)
            .map(|rank| {
                scope.spawn(move || {
                    let mut grp = RdmaGroup {
                        rank,
                        world_size: world,
                        topo,
                        seq: 1,
                        peers: (0..world)
                            .map(|other| {
                                (other != rank
                                    && (topo == Topology::Switch || other != (rank + 2) % 4))
                                    .then(|| peer(rank, other))
                            })
                            .collect(),
                    };
                    run(&mut grp)
                })
            })
            .collect();
        jobs.into_iter().map(|job| job.join().unwrap()).collect()
    })
}

fn check_broadcast(topo: Topology, tokens: u32) {
    let expected: Vec<_> = (0..tokens).flat_map(u32::to_le_bytes).collect();
    let actual = run_ranks(4, topo, |grp| {
        let mut payload = if grp.rank == 0 {
            expected.clone()
        } else {
            vec![0; expected.len()]
        };
        grp.broadcast_bytes(0, &mut payload, 5);
        grp.allreduce_argmax_f32(0, 0.0, 6);
        payload
    });
    let bad: Vec<_> = actual
        .iter()
        .enumerate()
        .flat_map(|(rank, raw)| {
            raw.chunks_exact(4)
                .enumerate()
                .filter_map(move |(idx, bytes)| {
                    let seen = u32::from_le_bytes(bytes.try_into().unwrap());
                    (seen != idx as u32).then_some((rank, idx, seen))
                })
        })
        .collect();
    assert!(
        bad.is_empty(),
        "{topo:?} {tokens} tokens: (rank, wrong token position, received) = {bad:?}",
    );
}

#[test]
fn relayed_payload_survives_the_following_barrier() {
    for topo in [Topology::Switch, Topology::DirectRing] {
        for tokens in [64, 65, 97, 256] {
            scenario(None, || check_broadcast(topo, tokens));
        }
    }
}

#[test]
fn relayed_inline_payload_survives_a_slow_read() {
    for topo in [Topology::Switch, Topology::DirectRing] {
        scenario(Some((1, 2, 6, 2)), || check_broadcast(topo, 64));
    }
}

#[test]
fn sampled_candidate_gathers_survive_a_slow_read() {
    for topo in [Topology::Switch, Topology::DirectRing] {
        let gather_rounds = if topo == Topology::Switch { 1 } else { 2 };
        const CREDIT_ROUNDS: u64 = 1;
        let stride = gather_rounds + CREDIT_ROUNDS;
        for seq in [1, 1 + stride, 1 + stride * 2] {
            scenario(Some((0, 1, 3, seq)), || {
                let actual = run_ranks(4, topo, |grp| {
                    let r = grp.rank as u32;
                    let stats = grp.allgather_topk_batch_f32(&[(100 + r, 1.0)], 3);
                    grp.exchange_reuse_credits(); // stats-to-summary handoff
                    let summary = grp.allgather_topk_batch_f32(&[(200 + r, 2.0)], 3);
                    grp.exchange_reuse_credits(); // summary-to-fallback handoff
                    let first_full =
                        grp.allgather_topk_batch_f32(&[(300 + r, 3.0), (400 + r, 4.0)], 3);
                    grp.exchange_reuse_credits(); // fallback-to-fallback handoff
                    let second_full =
                        grp.allgather_topk_batch_f32(&[(500 + r, 5.0), (600 + r, 6.0)], 3);
                    (stats[0], summary[0], first_full[0], second_full[0])
                });
                assert_eq!(
                    actual[1],
                    ((100, 1.0), (200, 2.0), (300, 3.0), (500, 5.0)),
                    "{topo:?} sequence {seq}: rank 1 read an overwritten candidate slot",
                );
            });
        }
    }
}

#[test]
fn two_rank_sampled_candidate_exchange_survives_a_slow_read() {
    scenario(Some((0, 1, 3, 1)), || {
        let actual = run_ranks(2, Topology::Switch, |grp| {
            let peer = grp.peers[1 - grp.rank].as_mut().unwrap();
            let exchange = |peer: &mut RdmaPeer, value: u64| {
                unsafe { peer.tx_slot(3, 8).cast::<u64>().write_unaligned(value) };
                peer.exchange_slot(3, 8);
                unsafe { peer.rx_slot(3).cast::<u64>().read_unaligned() }
            };
            let summary = exchange(peer, 100 + grp.rank as u64);
            peer.exchange_reuse_credits(); // summary-to-fallback handoff
            let full = exchange(peer, 200 + grp.rank as u64);
            (summary, full)
        });
        assert_eq!(
            actual[1],
            (100, 200),
            "TP2 rank 1 read the full gather in its summary slot"
        );
    });
}

#[test]
fn draft_argmax_survives_confidence_relay() {
    for (topo, delay, steps, winner) in [
        (Topology::DirectRing, (0, 1, 5, 6), 3, 3),
        (Topology::DirectRing, (1, 2, 6, 7), 4, 1),
        (Topology::Switch, (1, 2, 6, 4), 4, 1),
    ] {
        for variant in ["argmax", "margin", "batch"] {
            scenario(Some(delay), || {
                let actual = run_ranks(4, topo, |grp| {
                    let local = (
                        10 + grp.rank as u32,
                        if grp.rank == winner {
                            100.0
                        } else {
                            grp.rank as f32 + 1.0
                        },
                    );
                    let mut last = 0;
                    for step in 0..steps {
                        let slot = step * 2;
                        last = match variant {
                            "argmax" => grp.allreduce_argmax_f32(local.0, local.1, slot).0,
                            "margin" => {
                                grp.allreduce_argmax_margin_f32(local.0, local.1, 0.0, slot)
                                    .0
                            }
                            _ => grp.allreduce_argmax_batch_f32(&[local], slot)[0].0,
                        };
                    }
                    grp.exchange_reuse_credits(); // draft-to-confidence handoff
                    grp.broadcast_bytes(0, &mut [0; 12], 5);
                    last
                });
                let reader = delay.1;
                let expected = if steps == 3 { 13 } else { 11 };
                assert_eq!(
                    actual[reader], expected,
                    "{topo:?} {variant} at {steps} drafts: rank {reader} read confidence as argmax",
                );
            });
        }
    }
}
