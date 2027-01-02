//! Exercise the real relay and following argmax barrier with a deferred DMA read.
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
static EVENTS: LazyLock<Mutex<HashMap<Key, Vec<u8>>>> = LazyLock::new(Mutex::default);
static READY: Condvar = Condvar::new();
const CREDIT: i32 = -1;

struct Link {
    own: usize,
    other: usize,
    tx: [[u8; MAX]; 8],
    rx: [[u8; MAX]; 8],
    late: Option<(i32, usize, u64)>,
}

impl Link {
    fn send(&self, slot: i32, seq: u64, bytes: Vec<u8>) {
        let mut state = EVENTS.lock().unwrap();
        assert!(state
            .insert((self.own, self.other, slot, seq), bytes)
            .is_none());
        READY.notify_all();
    }

    fn receive(&self, slot: i32, seq: u64) -> Vec<u8> {
        let key = (self.other, self.own, slot, seq);
        let mut state = EVENTS.lock().unwrap();
        state = READY
            .wait_timeout_while(state, Duration::from_secs(3), |events| {
                !events.contains_key(&key)
            })
            .unwrap()
            .0;
        state
            .remove(&key)
            .expect("a fake RDMA receive or credit was never posted")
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
    assert!((&*p.cast::<Link>()).receive(CREDIT, seq).is_empty());
}

fn check_broadcast(topo: Topology, tokens: u32) {
    let expected: Vec<_> = (0..tokens).flat_map(u32::to_le_bytes).collect();
    let actual = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..4)
            .map(|rank| {
                let expected = &expected;
                scope.spawn(move || {
                    let mut grp = RdmaGroup {
                        rank,
                        world_size: 4,
                        topo,
                        seq: 1,
                        peers: (0..4)
                            .map(|r| {
                                (r != rank && (topo == Topology::Switch || r != (rank + 2) % 4))
                                    .then(|| {
                                        RdmaPeer::connect(
                                            false,
                                            &r.to_string(),
                                            rank as u16,
                                            "fake",
                                            0,
                                            None,
                                            MAX,
                                        )
                                        .unwrap()
                                    })
                            })
                            .collect(),
                    };
                    let mut payload = if rank == 0 {
                        expected.clone()
                    } else {
                        vec![0; expected.len()]
                    };
                    grp.broadcast_bytes(0, &mut payload, 5);
                    grp.allreduce_argmax_f32(0, 0.0, 6);
                    payload
                })
            })
            .collect();
        jobs.into_iter()
            .map(|job| job.join().unwrap())
            .collect::<Vec<_>>()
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
            check_broadcast(topo, tokens);
        }
    }
}
