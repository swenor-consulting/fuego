use super::REUSE_ROUNDS;
use std::collections::VecDeque;

const RANKS: usize = 4;
const SLOTS: usize = 5;
const CHUNKS: u8 = 4;
const CW: usize = 1;
const CCW: usize = 3;

const fn peer(rank: usize, side: usize) -> usize {
    (rank + side) % RANKS
}

#[derive(Clone, Copy)]
enum Call {
    FillTx,
    Write(usize, usize),
    Wait(usize, usize),
    Copy(usize, usize),
    Forward { to: usize, slot: usize, from: usize, receive: usize },
    Sync,
}
use Call::*;

// Both slot-0 waits must succeed before the CPU posts either forward. CUDA
// copies are queued in stream order; their reads can lag the CPU independently.
const CALLS: &[Call] = &[
    FillTx,
    Write(CW, 0), Write(CCW, 0), Write(CW, 1), Write(CCW, 2),
    Wait(CW, 0), Wait(CCW, 0), Copy(CW, 0), Copy(CCW, 0),
    Wait(CCW, 1), Forward { to: CW, slot: 3, from: CCW, receive: 1 },
    Wait(CW, 2), Forward { to: CCW, slot: 4, from: CW, receive: 2 },
    Wait(CCW, 3), Copy(CCW, 3), Wait(CW, 4), Copy(CW, 4),
    Sync,
];

#[derive(Clone, Copy, Debug, Default)]
struct Slot {
    flag: u8,
    payload: u8,
}

#[derive(Clone, Copy)]
enum Source {
    Tx,
    Rx { from: usize, slot: usize },
    Credit,
}

#[derive(Clone, Copy)]
struct Packet {
    source: Source,
    slot: usize,
    seq: u8,
    payload: Option<u8>,
}

#[derive(Clone, Copy)]
enum Event {
    Cpu(usize),
    Gpu(usize),
    Network(usize, usize),
}

#[derive(Clone, Copy)]
enum Delay {
    None,
    BeforeForwardedCopy,
    Gpu,
    ForwardRead { to: usize, slot: usize },
}

#[derive(Debug, PartialEq, Eq)]
enum Error {
    Gpu { rank: usize, from: usize, slot: usize, chunk: u8, observed: u8 },
    Nic { rank: usize, from: usize, slot: usize, chunk: u8, observed: u8 },
    Inline { rank: usize, from: usize, slot: usize, chunk: u8, observed: u8 },
    Deadlock,
}

fn run(rounds: u8, random: u64, delay: Delay) -> Vec<Error> {
    run_shape(rounds, random, delay, false)
}

fn run_shape(rounds: u8, mut random: u64, delay: Delay, one_byte: bool) -> Vec<Error> {
    // At one byte the clockwise half is empty, leaving only slots 2 and 4
    // for the opposite-rank byte. The two generations are consecutive seeds.
    let mut short_calls = [Sync; CALLS.len()];
    let calls = if one_byte {
        let mut len = 0;
        for &call in CALLS {
            if !matches!(call, Write(_, 1) | Wait(_, 1 | 3) | Copy(_, 3) | Forward { slot: 3, .. }) {
                short_calls[len] = call;
                len += 1;
            }
        }
        &short_calls[..len]
    } else {
        CALLS
    };
    let generations = if one_byte { 2 } else { CHUNKS };
    let mut pc = [0; RANKS];
    let mut chunk = [1; RANKS];
    let mut credit = [[0; RANKS]; RANKS];
    let mut tx = [0; RANKS];
    let mut rx = [[[Slot::default(); SLOTS]; RANKS]; RANKS];
    let mut gpu: [VecDeque<(usize, usize, u8)>; RANKS] = std::array::from_fn(|_| VecDeque::new());
    // A single-rail model, FIFO on each directed edge. Posting does not drain
    // the sender's NIC. The same witness applies if both rails of this forward
    // are delayed; production waits for both rail flags before copying.
    let mut wire: [[VecDeque<Packet>; RANKS]; RANKS] =
        std::array::from_fn(|_| std::array::from_fn(|_| VecDeque::new()));
    let mut faults = Vec::new();
    let mut held = !matches!(delay, Delay::None);

    loop {
        let mut events = [Event::Cpu(0); RANKS * 4];
        let mut n = 0;
        let mut push = |event| { events[n] = event; n += 1; };
        for rank in 0..RANKS {
            let generation = chunk[rank];
            if generation <= generations {
                let eligible = match calls.get(pc[rank]) {
                    Some(Wait(_, 3)) if held && rank == 0 && generation == 1 && matches!(delay, Delay::BeforeForwardedCopy) => false,
                    Some(Wait(side, slot)) => rx[rank][peer(rank, *side)][*slot].flag >= generation,
                    Some(Sync) => gpu[rank].is_empty(),
                    Some(_) => true,
                    None => {
                        let phase = pc[rank] - calls.len();
                        phase == usize::from(rounds) * 2 || phase % 2 == 0 || {
                            let seq = (generation - 1) * rounds + (phase / 2 + 1) as u8;
                            credit[rank][peer(rank, CW)] >= seq && credit[rank][peer(rank, CCW)] >= seq
                        }
                    }
                };
                if eligible { push(Event::Cpu(rank)); }
            }
            if let Some(&(_, slot, generation)) = gpu[rank].front() {
                if !(held && rank == 0 && generation == 1 && slot == 0 && matches!(delay, Delay::Gpu)) {
                    push(Event::Gpu(rank));
                }
            }
            for dst in [peer(rank, CW), peer(rank, CCW)] {
                if let Some(packet) = wire[rank][dst].front() {
                    let held_forward = held && rank == 0 && packet.seq == 1 && packet.payload.is_none()
                        && matches!(delay, Delay::ForwardRead { to, slot } if to == dst && slot == packet.slot);
                    if !held_forward {
                        push(Event::Network(rank, dst));
                    }
                }
            }
        }
        if n == 0 {
            if held {
                // Keep the delayed operation pending until other ranks have made
                // all progress they can, then let it run and complete the exchange.
                held = false;
                continue;
            }
            if chunk.iter().any(|&g| g <= generations) {
                faults.push(Error::Deadlock);
            }
            return faults;
        }
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        match events[random as usize % n] {
            Event::Cpu(rank) => {
                let seq = chunk[rank];
                let state = pc[rank];
                let mut post = |dst: usize, source, slot, seq, payload| {
                    wire[rank][dst].push_back(Packet { source, slot, seq, payload });
                };
                pc[rank] += 1;
                match calls.get(state) {
                    Some(FillTx) => tx[rank] = seq,
                    Some(Write(side, slot)) =>
                        post(peer(rank, *side), Source::Tx, *slot, seq, one_byte.then_some(tx[rank])),
                    Some(Copy(side, slot)) => gpu[rank].push_back((peer(rank, *side), *slot, seq)),
                    Some(Forward { to, slot, from, receive }) => {
                        let from = peer(rank, *from);
                        // Inline work requests snapshot the source when posted;
                        // non-inline work leaves it for a later NIC read.
                        let payload = one_byte.then(|| rx[rank][from][*receive].payload);
                        if let Some(observed) = payload {
                            if observed != seq {
                                faults.push(Error::Inline { rank, from, slot: *receive, chunk: seq, observed });
                            }
                        }
                        post(peer(rank, *to), Source::Rx { from, slot: *receive }, *slot, seq, payload);
                    }
                    Some(Wait(..) | Sync) => (),
                    None => {
                        let phase = state - calls.len();
                        if phase == usize::from(rounds) * 2 {
                            chunk[rank] += 1;
                            pc[rank] = 0;
                        } else if phase % 2 == 0 {
                            let seq = (seq - 1) * rounds + (phase / 2 + 1) as u8;
                            for side in [CW, CCW] { post(peer(rank, side), Source::Credit, 0, seq, None); }
                        }
                    }
                }
            }
            Event::Gpu(rank) => {
                let (from, slot, chunk) = gpu[rank].pop_front().unwrap();
                let observed = rx[rank][from][slot].payload;
                if observed != chunk {
                    faults.push(Error::Gpu { rank, from, slot, chunk, observed });
                }
            }
            Event::Network(rank, dst) => {
                let queue = &mut wire[rank][dst];
                let packet = queue.front_mut().unwrap();
                if matches!(packet.source, Source::Credit) {
                    credit[dst][rank] = packet.seq;
                    queue.pop_front();
                } else if let Some(payload) = packet.payload {
                    rx[dst][rank][packet.slot] = Slot { flag: packet.seq, payload };
                    queue.pop_front();
                } else {
                    let (from, slot, payload) = match packet.source {
                        Source::Tx => (rank, packet.slot, tx[rank]),
                        Source::Rx { from, slot } => (from, slot, rx[rank][from][slot].payload),
                        Source::Credit => unreachable!(),
                    };
                    if payload != packet.seq {
                        faults.push(Error::Nic { rank, from, slot, chunk: packet.seq, observed: payload });
                    }
                    packet.payload = Some(payload);
                }
            }
        }
    }
}

#[test]
fn delayed_gpu_reads_of_direct_slots_expose_old_exchange() {
    let late_cpu = run(0, 4, Delay::BeforeForwardedCopy);
    assert_eq!(late_cpu, []);
    let late_gpu = run(0, 4, Delay::Gpu);
    for from in [1, 3] {
        assert!(late_gpu.contains(&Error::Gpu { rank: 0, from, slot: 0, chunk: 1, observed: 2 }), "{late_gpu:?}");
    }
    assert!(!late_gpu.iter().any(|e| matches!(e, Error::Gpu { rank: 0, slot: 3 | 4, chunk: 1, .. })));
    assert!(!late_gpu.contains(&Error::Deadlock));
    assert_eq!(run(1, 4, Delay::Gpu), []);
    assert_eq!(run(REUSE_ROUNDS, 4, Delay::Gpu), []);
    println!("rank 0 GPU delay, no credits: {late_gpu:?}");
}

#[test]
fn one_credit_round_does_not_finish_forward_nic_reads() {
    for (from, input_slot, to, output_slot) in [(3, 1, 1, 3), (1, 2, 3, 4)] {
        let delay = Delay::ForwardRead { to, slot: output_slot };
        let expected = Error::Nic { rank: 0, from, slot: input_slot, chunk: 1, observed: 2 };
        for rounds in [0, 1] {
            let faults = run(rounds, 4, delay);
            assert!(faults.contains(&expected), "rounds {rounds}: {faults:?}");
            assert!(!faults.contains(&Error::Deadlock));
        }
        assert_eq!(run(REUSE_ROUNDS, 4, delay), []);
        println!("rank 0 NIC delay on forward to rank {to}, zero or one credit round: {expected:?}");
    }
}

#[test]
fn one_byte_seed_reuse_can_corrupt_the_undelayed_opposite_receiver() {
    // Rank 1 can finish seed 1 via rank 2 without a forward from rank 0.
    let faults = run_shape(0, 50, Delay::Gpu, true);
    assert!(faults.contains(&Error::Inline { rank: 0, from: 1, slot: 2, chunk: 1, observed: 2 }));
    assert!(faults.contains(&Error::Gpu { rank: 3, from: 0, slot: 4, chunk: 1, observed: 2 }));
    assert!(!faults.contains(&Error::Deadlock));
    println!("one-byte schedule 50, zero credits: {faults:?}");
    // One credit already protects this inline schedule; the delayed NIC
    // reads above are a separate case that still requires both rounds.
    for rounds in [1, REUSE_ROUNDS] {
        let faults = run_shape(rounds, 50, Delay::Gpu, true);
        assert!(faults.is_empty(), "{rounds} credit rounds: {faults:?}");
        println!("one-byte schedule 50, {rounds} credit rounds: {faults:?}");
    }
}

#[test]
fn no_slot_reuse_before_gpu_copies_and_forward_reads() {
    for seed in 1..=4096 {
        assert_eq!(run(REUSE_ROUNDS, seed, Delay::None), [], "four-rank schedule seed {seed}");
    }
}
