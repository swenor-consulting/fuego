//! The clips that wait to be read, and the thread that gives them to the encoder one at a time.
//!
//! A clip that waits can be taken back, which the encoder's own queue does not allow: when its client leaves, and
//! when a stream has begun that has no time to spare. The next clip does not wait for the engine's step to end.

use super::request::Clip;
use super::sound::Codes;
use super::worker::{Ask, Job, Load, Reply};
use fuego_drama3::codec::ClipSamples;
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::Duration;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::OwnedSemaphorePermit;
use tokio::time::Instant;

/// Reads clips on a thread of its own, or a stand-in. `done` may be dropped if that thread ends.
pub trait Clips: Send {
    fn encode(&self, samples: ClipSamples, done: impl FnOnce(Result<Vec<Codes>, String>) + Send + 'static) -> Result<(), String>;
}

/// One clip of a line. It holds the place of its request until its codes are back.
struct Waits { line: u64, clips: Arc<Vec<Clip>>, which: usize, asks: mpsc::Sender<Ask>, reply: UnboundedSender<Reply>, _place: Arc<OwnedSemaphorePermit> }

impl Waits {
    fn answer(&self, codes: Result<Vec<Codes>, String>, took: Duration) {
        let _ = self.asks.send(Ask::Encoded { line: self.line, codes, took });
    }
}

#[derive(Default)]
struct State { waits: VecDeque<Waits>, closed: bool, broken: bool }

#[derive(Default)]
pub struct ClipQueue { state: Mutex<State>, changed: Condvar }

/// Closes the queue when the engine's thread is done with it, however that ends.
pub struct Close<'a>(pub &'a ClipQueue);

impl Drop for Close<'_> {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        state.closed = true;
        state.waits.clear();
        self.0.changed.notify_all();
    }
}

impl ClipQueue {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Clip `which` of a line. Its codes come back as `Ask::Encoded`.
    pub fn put(&self, line: u64, job: &Job, which: usize) -> Result<(), String> {
        let mut state = self.lock();
        if state.broken {
            return Err("the thread for clips has ended".into());
        }
        state.waits.push_back(Waits {
            line, clips: job.line.clips.clone(), which, asks: job.asks.clone(), reply: job.reply.clone(), _place: job._place.clone(),
        });
        self.changed.notify_all();
        Ok(())
    }

    /// Drops the clips of clients that left, and says whose they were. No answer comes for them.
    pub fn drop_left(&self) -> Vec<u64> {
        let mut left = Vec::new();
        self.lock().waits.retain(|w| {
            let stays = !w.reply.is_closed();
            if !stays {
                left.push(w.line);
            }
            stays
        });
        left
    }

    /// Takes back all clips that are not being read yet, and says whose they were.
    pub fn take_back(&self) -> Vec<u64> {
        self.lock().waits.drain(..).map(|w| w.line).collect()
    }

    /// Whose clips wait.
    #[cfg(test)]
    pub fn lines(&self) -> Vec<u64> {
        self.lock().waits.iter().map(|w| w.line).collect()
    }

    /// The next clip of a client that is still there; None when the queue is closed.
    fn next(&self) -> Option<Waits> {
        let mut state = self.lock();
        loop {
            if state.closed {
                return None;
            }
            match state.waits.pop_front() {
                // An answer all the same: the engine's thread may sleep until one comes.
                Some(w) if w.reply.is_closed() => w.answer(Err("its client has left".into()), Duration::ZERO),
                Some(w) => return Some(w),
                None => state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner()),
            }
        }
    }

    /// Gives the clips to the encoder until the queue is closed or the encoder ends.
    pub fn run(&self, encoder: impl Clips, load: &Load) {
        while let Some(w) = self.next() {
            let _busy = load.reads_a_clip();
            let began = Instant::now();
            let (done, codes) = mpsc::channel();
            let sent = encoder.encode(w.clips[w.which].samples.clone(), move |codes| drop(done.send(codes)));
            let codes = sent.ok().and_then(|()| codes.recv().ok());
            let Some(codes) = codes else {
                // The encoder has ended. Nobody would answer the clips that wait, and a line after them finds out by `broken`.
                load.stopped.store(true, Ordering::Relaxed);
                let left = {
                    let mut state = self.lock();
                    state.broken = true;
                    std::mem::take(&mut state.waits)
                };
                for w in std::iter::once(w).chain(left) {
                    w.answer(Err("the thread for clips has ended".into()), began.elapsed());
                }
                return;
            };
            w.answer(codes, began.elapsed());
        }
    }
}
