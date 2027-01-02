use fuego_rdma::{RdmaGroup, RdmaPeer};
use std::time::{Duration, Instant};

type TpTokens = [u32; 2048];
// Muse activation/head/data traffic uses slots 0–4, 6 and 7, including the
// bandwidth ring on switch links. Slot 5's global reuse flag is at payload
// capacity + 16; the mailbox uses only its payload and the normal +0/+8 flags.
const CONTROL_SLOT: usize = 5;
const ACK_TIMEOUT: Duration = Duration::from_secs(30);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TpCtrl {
    pub cmd: u32,
    pub count: u32,
    pub prefix_len: i32,
    pub capture_dflash: u32,
    pub segs: [[u32; 4]; 16],
    pub tokens: TpTokens,
}

impl TpCtrl {
    pub const MAX_PROMPT_TOKENS: usize =
        std::mem::size_of::<TpTokens>() / std::mem::size_of::<u32>();

    #[inline]
    pub fn new(cmd: u32, count: u32, prefix_len: i32, capture_dflash: u32) -> Self {
        Self {
            cmd,
            count,
            prefix_len,
            capture_dflash,
            segs: [[0; 4]; 16],
            tokens: [0; Self::MAX_PROMPT_TOKENS],
        }
    }
}

pub(super) fn try_send_ctrl(
    peer: &mut RdmaPeer,
    ctrl: &TpCtrl,
    seq: u64,
    deadline: Instant,
) -> Result<(), u64> {
    let bytes = std::mem::size_of::<TpCtrl>();
    peer.write_mailbox(CONTROL_SLOT, bytes, seq, deadline, |tx| unsafe {
        std::ptr::copy_nonoverlapping((ctrl as *const TpCtrl).cast::<u8>(), tx.cast(), bytes);
    })
}

fn send_or_exit(peer: &mut RdmaPeer, rank: usize, ctrl: &TpCtrl, seq: u64, deadline: Instant) {
    if let Err(pending) = try_send_ctrl(peer, ctrl, seq, deadline) {
        eprintln!(
            "Muse control copy ACK timed out: rank={rank} slot={CONTROL_SLOT} generation={pending}"
        );
        std::process::exit(1);
    }
}

fn recv_from(peer: &RdmaPeer, seq: u64) -> TpCtrl {
    let spin_until = Instant::now() + Duration::from_millis(5);
    let bytes = std::mem::size_of::<TpCtrl>();
    // Workers may be idle indefinitely between requests. The sender only times
    // out after posting a command whose slot it actually needs to reuse.
    while !peer.poll_slot(CONTROL_SLOT, bytes >= 32768, seq) {
        if Instant::now() >= spin_until {
            std::thread::sleep(Duration::from_micros(500));
        } else {
            std::hint::spin_loop();
        }
    }
    let mut ctrl = TpCtrl::new(0, 0, 0, 0);
    unsafe {
        std::ptr::copy_nonoverlapping(
            peer.rx_slot(CONTROL_SLOT).cast::<u8>(),
            (&mut ctrl as *mut TpCtrl).cast(),
            bytes,
        );
    }
    // A zero-byte write posts only the rail-0 flag in the reverse direction.
    peer.write_slot(CONTROL_SLOT, 0, seq);
    ctrl
}

pub fn send_ctrl(peer: &mut RdmaPeer, ctrl: &TpCtrl) {
    let seq = peer.seq;
    peer.seq += 1;
    send_or_exit(peer, 1, ctrl, seq, Instant::now() + ACK_TIMEOUT);
}

pub fn recv_ctrl(peer: &mut RdmaPeer) -> TpCtrl {
    let seq = peer.seq;
    peer.seq += 1;
    recv_from(peer, seq)
}

pub fn send_ctrl_group(grp: &mut RdmaGroup, ctrl: &TpCtrl) {
    let seq = grp.seq;
    grp.seq += 1;
    let deadline = Instant::now() + ACK_TIMEOUT;
    for (rank, peer) in grp.peers.iter_mut().enumerate().skip(1) {
        send_or_exit(peer.as_mut().unwrap(), rank, ctrl, seq, deadline);
    }
}

pub fn recv_ctrl_group(grp: &mut RdmaGroup) -> TpCtrl {
    let seq = grp.seq;
    grp.seq += 1;
    recv_from(grp.peers[0].as_ref().unwrap(), seq)
}
