use std::{
    cell::Cell,
    io,
    net::TcpStream,
    os::fd::AsRawFd,
    sync::{Arc, atomic::{AtomicBool, AtomicU64, Ordering}, mpsc},
    thread,
    time::{Duration, Instant},
};

// A healthy layer takes only a few seconds even at the largest served shape.
// A whole denoise step can take considerably longer: completed layers renew it.
const ACTIVE_PHASE_LIMIT: Duration = Duration::from_secs(120);
const WATCH_TICK: Duration = Duration::from_millis(100);
const DAEMON_FAILURE: i32 = 75;

macro_rules! phases {
    ($($name:ident => $label:literal),+ $(,)?) => {
        #[derive(Clone, Copy)]
        pub(crate) enum Phase { $($name),+ }

        fn phase_label(value: u8) -> &'static str {
            match value {
                $(x if x == Phase::$name as u8 => $label,)+
                _ => unreachable!("invalid progress phase"),
            }
        }
    };
}

phases! {
    Idle => "idle",
    Startup => "control startup",
    Dispatch => "dispatch",
    Receive => "receive",
    Context => "context setup",
    Update => "step update",
    PreAdapter => "pre-adapter",
    Layers => "layer exchange",
    PostAdapter => "post-adapter",
    Status => "step status exchange",
    WorkerOutput => "worker output",
    Gather => "gather",
    Response => "client response",
}

// One atomic snapshot: low bytes are layer, step, phase; the upper bits are
// a generation so even a return to the same phase is observed as progress.
// There is only one writer. No clock reads, locks or CUDA calls on that path.
#[derive(Clone, Copy, Default)]
struct Progress(u64);

impl Progress {
    fn phase(self) -> u8 { (self.0 >> 16) as u8 }
    fn step(self) -> u8 { (self.0 >> 8) as u8 }
    fn layer(self) -> u8 { self.0 as u8 }

    fn describe(self) -> String {
        let phase = phase_label(self.phase());
        if self.step() == 0 {
            phase.into()
        } else {
            format!("{phase}, step {}, last completed layer {}", self.step(), self.layer())
        }
    }
}

pub(crate) struct ControlWatch {
    current: Cell<Progress>,
    published: Arc<AtomicU64>,
}

impl ControlWatch {
    pub(crate) fn new() -> Self {
        Self { current: Cell::new(Progress::default()), published: Arc::new(AtomicU64::new(0)) }
    }

    pub(crate) fn start(&self, rank: usize, first_peer: usize, peers: &[TcpStream]) -> Result<(), String> {
        self.start_with_limit(rank, first_peer, peers, ACTIVE_PHASE_LIMIT)
    }

    pub(crate) fn start_with_limit(&self, rank: usize, first_peer: usize, peers: &[TcpStream], limit: Duration) -> Result<(), String> {
        let peers = peers.iter().map(TcpStream::try_clone).collect::<io::Result<Vec<_>>>()
            .map_err(|e| format!("clone control channels: {e}"))?;
        let observed = Arc::clone(&self.published);
        thread::Builder::new().name("magi2-peer-monitor".into()).spawn(move || {
            let mut fds: Vec<_> = peers.iter().map(|peer| libc::pollfd {
                fd: peer.as_raw_fd(), events: libc::POLLRDHUP, revents: 0,
            }).collect();
            let mut last = 0;
            let mut changed_at = Instant::now();
            let tick = WATCH_TICK.min(limit / 4).as_millis().max(1) as libc::c_int;
            loop {
                match poll_control_close(&mut fds, tick) {
                    Ok(Some(i)) => stop_daemon(format!("[rank {rank}] Control channel to rank {} closed in {}; stopping daemon",
                        first_peer + i, Progress(observed.load(Ordering::Relaxed)).describe())),
                    Err(error) => stop_daemon(format!("[rank {rank}] Control monitor failed in {}: {error}; stopping daemon",
                        Progress(observed.load(Ordering::Relaxed)).describe())),
                    Ok(None) => {}
                }
                let stamp = observed.load(Ordering::Relaxed);
                if stamp != last {
                    last = stamp;
                    changed_at = Instant::now();
                } else if Progress(stamp).phase() != Phase::Idle as u8 && changed_at.elapsed() >= limit {
                    stop_daemon(format!("[rank {rank}] No progress in {} for {}s; stopping daemon",
                        Progress(stamp).describe(), limit.as_secs_f64()));
                }
            }
        }).map_err(|e| format!("start control monitor: {e}"))?;
        Ok(())
    }

    fn record(&self, phase: u8, step: u8, layer: u8) {
        let generation = (self.current.get().0 & !0xff_ffff).wrapping_add(1 << 24);
        let stamp = generation | u64::from(phase) << 16 | u64::from(step) << 8 | u64::from(layer);
        self.current.set(Progress(stamp));
        self.published.store(stamp, Ordering::Relaxed);
    }

    pub(crate) fn enter(&self, phase: Phase, step: usize) {
        self.record(phase as u8, step as u8, 0);
    }

    pub(crate) fn within_step(&self, phase: Phase) {
        let p = self.current.get();
        self.record(phase as u8, p.step(), p.layer());
    }

    pub(crate) fn layer_complete(&self) {
        let p = self.current.get();
        self.record(p.phase(), p.step(), p.layer() + 1);
    }

    pub(crate) fn fail(&self, rank: usize, error: String) -> ! {
        stop_daemon(format!("[rank {rank}] Failed in {}: {error}; stopping daemon", self.current.get().describe()))
    }
}

pub(crate) fn poll_control_close(fds: &mut [libc::pollfd], timeout_ms: libc::c_int) -> io::Result<Option<usize>> {
    // POLLRDHUP reports peer closure even while unread messages are queued.
    // Do not request POLLIN: the daemon thread owns all protocol reads.
    let rc = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, timeout_ms) };
    if rc > 0 {
        Ok(fds.iter().position(|fd| fd.revents != 0))
    } else if rc == 0 {
        Ok(None)
    } else {
        let error = io::Error::last_os_error();
        if error.kind() == io::ErrorKind::Interrupted { Ok(None) } else { Err(error) }
    }
}

fn stop_daemon(message: String) -> ! {
    static STOPPING: AtomicBool = AtomicBool::new(false);
    if STOPPING.swap(true, Ordering::Relaxed) {
        loop { thread::park(); }
    }
    // A stalled logging sink must never stop cohort teardown. The logger may
    // block forever; the exiting thread only gives it a short best-effort turn.
    let (done, logged) = mpsc::channel();
    if thread::Builder::new().name("magi2-fatal-log".into()).spawn(move || {
        eprintln!("{message}");
        let _ = done.send(());
    }).is_ok() {
        let _ = logged.recv_timeout(Duration::from_millis(50));
    }
    // Skip CUDA/verbs teardown even if another thread is inside a collective.
    unsafe { libc::_exit(DAEMON_FAILURE) }
}
