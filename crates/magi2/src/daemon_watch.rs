use std::{
    cell::Cell,
    io,
    net::TcpStream,
    os::fd::AsRawFd,
    sync::{Arc, atomic::{AtomicBool, AtomicU64, Ordering}, mpsc},
    thread,
    time::{Duration, Instant},
};

// A whole step can take longer than this silence limit: progress renews it.
const ACTIVE_PHASE_LIMIT: Duration = Duration::from_secs(120);
const WATCH_TICK: Duration = Duration::from_millis(100);
const DAEMON_FAILURE: i32 = 75;
const FATAL_LOG_GRACE: Duration = Duration::from_millis(50);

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
    Cleanup => "job cleanup",
    Response => "client response",
}

// One atomic snapshot: low bytes are layer, step, phase; the upper bits are
// a generation so even a return to the same phase is observed as progress.
// The daemon publishes progress; only the monitor can claim expiration.
const EXPIRED: u64 = u64::MAX;

fn claim_expiry(published: &AtomicU64, stamp: u64) -> bool {
    published.compare_exchange(stamp, EXPIRED, Ordering::Relaxed, Ordering::Relaxed).is_ok()
}

fn claim_peer_failure(published: &AtomicU64) -> Progress {
    Progress(published.swap(EXPIRED, Ordering::Relaxed))
}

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

#[derive(Clone, Copy)]
struct JobProgress {
    last: Instant,
    longest: Duration,
    phase: Progress,
}

pub(crate) struct ControlWatch {
    current: Cell<Progress>,
    published: Arc<AtomicU64>,
    job: Cell<Option<JobProgress>>,
}

impl ControlWatch {
    pub(crate) fn new() -> Self {
        Self { current: Cell::new(Progress::default()), published: Arc::new(AtomicU64::new(0)), job: Cell::new(None) }
    }

    pub(crate) fn start(&self, rank: usize, first_peer: usize, peers: &[TcpStream]) -> Result<(), String> {
        self.start_monitor(rank, first_peer, peers, ACTIVE_PHASE_LIMIT, FATAL_LOG_GRACE, #[cfg(test)] None)
    }

    #[cfg(test)]
    pub(crate) fn start_observed(
        &self, rank: usize, peers: &[TcpStream], limit: Duration,
        diagnostic_grace: Option<Duration>,
    ) -> Result<mpsc::Receiver<Duration>, String> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.start_monitor(rank, 0, peers, limit, diagnostic_grace.unwrap_or(FATAL_LOG_GRACE), Some(tx))?;
        Ok(rx)
    }

    fn start_monitor(
        &self, rank: usize, first_peer: usize, peers: &[TcpStream], limit: Duration, log_grace: Duration,
        #[cfg(test)] observation: Option<mpsc::SyncSender<Duration>>,
    ) -> Result<(), String> {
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
                        first_peer + i, claim_peer_failure(&observed).describe()), log_grace),
                    Err(error) => stop_daemon(format!("[rank {rank}] Control monitor failed in {}: {error}; stopping daemon",
                        claim_peer_failure(&observed).describe()), log_grace),
                    Ok(None) => {}
                }
                let stamp = observed.load(Ordering::Relaxed);
                if stamp != last {
                    last = stamp;
                    changed_at = Instant::now();
                } else if Progress(stamp).phase() != Phase::Idle as u8 && changed_at.elapsed() >= limit
                    && claim_expiry(&observed, stamp)
                {
                    stop_daemon(format!("[rank {rank}] No progress in {} for {}s; stopping daemon",
                        Progress(stamp).describe(), limit.as_secs_f64()), log_grace);
                }
                #[cfg(test)]
                if let Some(tx) = &observation {
                    let _ = tx.try_send(changed_at.elapsed());
                }
            }
        }).map_err(|e| format!("start control monitor: {e}"))?;
        Ok(())
    }

    fn record(&self, phase: u8, step: u8, layer: u8) {
        let previous = self.current.get();
        let generation = (previous.0 & !0xff_ffff).wrapping_add(1 << 24);
        let stamp = generation | u64::from(phase) << 16 | u64::from(step) << 8 | u64::from(layer);
        if self.published.compare_exchange(previous.0, stamp, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            // The monitor claimed a fatal event. Do not start another phase.
            loop { thread::park(); }
        }
        self.current.set(Progress(stamp));
        self.measure_gap(previous);
    }

    fn measure_gap(&self, phase: Progress) {
        if let Some(mut job) = self.job.get() {
            let now = Instant::now();
            let gap = now.duration_since(job.last);
            if gap > job.longest {
                job.longest = gap;
                job.phase = phase;
            }
            job.last = now;
            self.job.set(Some(job));
        }
    }

    pub(crate) fn begin_job(&self, phase: Phase) {
        self.enter(phase, 0);
        self.job.set(Some(JobProgress { last: Instant::now(), longest: Duration::ZERO, phase: self.current.get() }));
    }

    pub(crate) fn finish_job(&self, rank: usize, mode: &str) {
        self.measure_gap(self.current.get());
        let job = self.job.take().expect("active job");
        self.enter(Phase::Idle, 0);
        let phase = phase_label(job.phase.phase());
        println!("[rank {rank} {mode}] longest wait between signs of progress: {:.3} s in {phase}, step {}",
            job.longest.as_secs_f64(), job.phase.step());
    }

    pub(crate) fn transfer_progress(&self) {
        let p = self.current.get();
        self.record(p.phase(), p.step(), p.layer());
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
        stop_daemon(format!("[rank {rank}] Failed in {}: {error}; stopping daemon", self.current.get().describe()), FATAL_LOG_GRACE)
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

fn stop_daemon(message: String, log_grace: Duration) -> ! {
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
        let _ = logged.recv_timeout(log_grace);
    }
    // Skip CUDA/verbs teardown even if another thread is inside a collective.
    unsafe { libc::_exit(DAEMON_FAILURE) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expiration_loses_to_progress_or_job_completion() {
        let watch = ControlWatch::new();
        watch.enter(Phase::Layers, 3);
        let expired_snapshot = watch.published.load(Ordering::Relaxed);
        watch.layer_complete();
        assert!(!claim_expiry(&watch.published, expired_snapshot));

        let expired_snapshot = watch.published.load(Ordering::Relaxed);
        watch.enter(Phase::Idle, 0);
        assert!(!claim_expiry(&watch.published, expired_snapshot));

        watch.enter(Phase::Cleanup, 3);
        let current_snapshot = watch.published.load(Ordering::Relaxed);
        assert!(claim_expiry(&watch.published, current_snapshot));
        assert_eq!(watch.published.load(Ordering::Relaxed), EXPIRED);
    }

    #[test]
    fn peer_failure_prevents_publishing_response() {
        let watch = ControlWatch::new();
        watch.enter(Phase::Gather, 0);
        let stamp = claim_peer_failure(&watch.published);
        assert_eq!(stamp.describe(), "gather");
        assert_eq!(watch.published.compare_exchange(stamp.0, u64::from(Phase::Response as u8) << 16,
            Ordering::Relaxed, Ordering::Relaxed), Err(EXPIRED));
    }
}
