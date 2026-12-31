//! Lets lines whose clips are ready wait for the clips of others that came with them, so that the engine reads all their
//! voices in one pass. A pass reads nearly all weights, whether it has one voice or twelve.

use std::time::Duration;
use tokio::time::Instant;

/// The longest wait, from the first finished clip on. Twelve clips of 4 to 7 s take about 0.46 s one after another while
/// the engine rests (calculated for the clip codes of SGLang-Omni), and the first of them is over by then. A clip that
/// is not ready in this time goes into the next pass.
pub const LONGEST: Duration = Duration::from_millis(600);
/// How often the server looks for clients that have left during the wait: nothing wakes it for them.
pub const LOOK: Duration = Duration::from_millis(10);

/// The longest wait, and the one that goes on now: since when, and the lines it is for.
pub struct Gather { longest: Duration, now: Option<(Instant, Vec<u64>)> }

impl Gather {
    pub fn new(longest: Duration) -> Self {
        Self { longest, now: None }
    }

    /// Whether the voices whose clips are ready have to wait. `pending` are the lines with clips that are not, without
    /// those that failed or whose client has left. `free` says that nobody speaks, no voice is being read, no line is
    /// or will be streamed, and all lines that are ready have a new voice.
    pub fn waits(&mut self, now: Instant, free: bool, ready: bool, pending: &[u64]) -> bool {
        if !free || !ready {
            self.now = None;
            return false;
        }
        // Only for those that are there when the first clip is ready: later ones could go on for ever.
        let (since, lines) = self.now.get_or_insert_with(|| (now, pending.to_vec()));
        lines.retain(|line| pending.contains(line));
        let waits = !lines.is_empty() && now.saturating_duration_since(*since) < self.longest;
        if !waits {
            self.now = None;
        }
        waits
    }

    /// Whether the last answer was to wait.
    pub fn is_waiting(&self) -> bool {
        self.now.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(start: Instant, ms: u64) -> Instant {
        start + Duration::from_millis(ms)
    }

    #[test]
    fn it_waits_until_the_last_clip_of_those_that_were_there() {
        let (t, mut g) = (Instant::now(), Gather::new(LONGEST));
        assert!(!g.waits(t, true, false, &[1, 2, 3]), "no clip is ready");
        assert!(g.waits(at(t, 40), true, true, &[2, 3]) && g.is_waiting());
        assert!(g.waits(at(t, 80), true, true, &[3]));
        assert!(!g.waits(at(t, 120), true, true, &[]) && !g.is_waiting());
    }

    #[test]
    fn one_new_voice_does_not_wait() {
        assert!(!Gather::new(LONGEST).waits(Instant::now(), true, true, &[]));
    }

    #[test]
    fn a_later_line_does_not_make_the_wait_longer() {
        let (t, mut g) = (Instant::now(), Gather::new(LONGEST));
        assert!(g.waits(t, true, true, &[2]));
        assert!(g.waits(at(t, 10), true, true, &[2, 3]));
        assert!(!g.waits(at(t, 20), true, true, &[3]), "line 3 came later");
    }

    #[test]
    fn the_wait_has_an_end_counted_from_the_first_clip() {
        let (t, mut g) = (Instant::now(), Gather::new(LONGEST));
        assert!(!g.waits(t, true, false, &[1, 2, 3]));
        assert!(g.waits(at(t, 5000), true, true, &[2, 3]), "the time before the first clip does not count");
        assert!(g.waits(at(t, 5300), true, true, &[3]));
        assert!(g.waits(at(t, 5599), true, true, &[3]));
        assert!(!g.waits(at(t, 5600), true, true, &[3]), "a clip in between does not start it again");
    }

    #[test]
    fn it_ends_at_once_when_a_line_speaks_or_a_stream_comes() {
        let (t, mut g) = (Instant::now(), Gather::new(LONGEST));
        assert!(!g.waits(t, false, true, &[2]));
        assert!(g.waits(at(t, 10), true, true, &[2]));
        assert!(!g.waits(at(t, 20), false, true, &[2]) && !g.is_waiting());
    }

    #[test]
    fn a_line_that_failed_or_left_is_not_waited_for() {
        let (t, mut g) = (Instant::now(), Gather::new(LONGEST));
        assert!(g.waits(t, true, true, &[2, 3]));
        assert!(g.waits(at(t, 1), true, true, &[3]), "line 2 has gone");
        assert!(!g.waits(at(t, 2), true, true, &[]), "and line 3");
    }
}
