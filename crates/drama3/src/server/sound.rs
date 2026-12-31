//! The thread that makes sound of codes, beside the engine's.

use super::worker::{Finished, Load, Reply, LOST};
use super::ApiError;
use axum::http::StatusCode;
use fuego_drama3::NUM_CODEBOOKS;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::OwnedSemaphorePermit;

pub type Codes = [u16; NUM_CODEBOOKS];

/// The part of the codec that makes sound, or a stand-in.
pub trait Decoder: Send {
    type Stream: Default;
    /// The sound of a whole line. `between` runs between its parts and may use the decoder for streams.
    fn decode(&mut self, frames: &[Codes], between: &mut dyn FnMut(&mut Self)) -> Result<Vec<f32>, String>;
    /// All lines with the same number of frames. An error ends the streams of the call.
    fn decode_next(&mut self, lines: &mut [(&mut Self::Stream, &[Codes])]) -> Result<Vec<Vec<f32>>, String>;
}

/// Who gets the sound of a line.
pub struct Listener {
    pub reply: UnboundedSender<Reply>,
    /// Belongs to the request until its sound is made too.
    pub _place: Arc<OwnedSemaphorePermit>,
    /// Its sound could not be made, and the client knows. The engine need not go on with it.
    pub failed: AtomicBool,
}

impl Listener {
    fn fail(&self, message: String) {
        self.failed.store(true, Ordering::Relaxed);
        let _ = self.reply.send(failed(message));
    }

    /// Nobody waits for more.
    pub fn is_over(&self) -> bool {
        self.failed.load(Ordering::Relaxed) || self.reply.is_closed()
    }

    /// Nobody waits for more, and not because its sound could not be made. After such an error the request ends too, so
    /// `failed` is looked at last.
    pub fn has_left(&self) -> bool {
        self.reply.is_closed() && !self.failed.load(Ordering::Relaxed)
    }
}

pub fn failed(message: String) -> Reply {
    Reply::Failed(ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "engine_error", message))
}

/// The next frames of a stream.
pub struct Piece { pub line: u64, pub to: Arc<Listener>, pub codes: Vec<Codes> }

pub enum Work {
    /// What streams are due after a step. `done` is dropped when their sound was sent.
    Pieces { pieces: Vec<Piece>, done: Option<mpsc::Sender<()>> },
    /// The last of every line that spoke.
    End { line: u64, to: Arc<Listener>, how: Ending },
}

pub enum Ending {
    /// With all codes if none of its sound was made yet.
    Done(Box<Finished>, Option<Vec<Codes>>),
    Failed(String),
    /// The client left, or knows of an error.
    Left,
}

/// What is known of the lines whose sound is not complete.
struct Sounds<S> { streams: HashMap<u64, S>, whole: VecDeque<(Arc<Listener>, Box<Finished>, Vec<Codes>)> }

impl<S: Default> Sounds<S> {
    /// Makes the sound of streams at once and keeps whole lines for later.
    fn take<D: Decoder<Stream = S>>(&mut self, decoder: &mut D, work: Work) {
        match work {
            Work::Pieces { pieces, done } => {
                next_sound(decoder, &mut self.streams, pieces);
                drop(done);
            }
            Work::End { line, to, how } => {
                self.streams.remove(&line);
                match how {
                    _ if to.is_over() => {}
                    Ending::Done(made, None) => drop(to.reply.send(Reply::Done(made))),
                    Ending::Done(made, Some(codes)) => self.whole.push_back((to, made, codes)),
                    Ending::Failed(e) => to.fail(e),
                    Ending::Left => {}
                }
            }
        }
    }
}

/// Makes the sound of all lines until no work can come any more. Work for a line is done in its order. Streams go
/// before whole lines, which nobody hears yet, and also between the parts of one.
pub fn run<D: Decoder>(mut decoder: D, work: mpsc::Receiver<Work>, load: &Load) {
    let mut sounds = Sounds { streams: HashMap::new(), whole: VecDeque::new() };
    loop {
        let next = if sounds.whole.is_empty() { work.recv().ok() } else { work.try_recv().ok() };
        let _busy = load.sounds();
        match next {
            Some(work) => sounds.take(&mut decoder, work),
            None => {
                let Some((to, made, codes)) = sounds.whole.pop_front() else { return };
                if to.is_over() {
                    continue;
                }
                match decoder.decode(&codes, &mut |decoder| work.try_iter().for_each(|w| sounds.take(decoder, w))) {
                    Ok(sound) => {
                        let _ = to.reply.send(Reply::Sound(sound));
                        let _ = to.reply.send(Reply::Done(made));
                    }
                    Err(e) => to.fail(e),
                }
            }
        }
    }
}

/// One call for all streams with the same number of frames.
fn next_sound<D: Decoder>(decoder: &mut D, streams: &mut HashMap<u64, D::Stream>, pieces: Vec<Piece>) {
    let mut due: BTreeMap<usize, Vec<(Piece, D::Stream)>> = BTreeMap::new();
    for p in pieces.into_iter().filter(|p| !p.to.is_over()) {
        let stream = streams.remove(&p.line).unwrap_or_default();
        due.entry(p.codes.len()).or_default().push((p, stream));
    }
    for mut lines in due.into_values() {
        let mut call: Vec<_> = lines.iter_mut().map(|(p, stream)| (stream, &p.codes[..])).collect();
        match decoder.decode_next(&mut call) {
            Ok(sound) => {
                for ((p, stream), sound) in lines.into_iter().zip(sound) {
                    let _ = p.to.reply.send(Reply::Sound(sound));
                    streams.insert(p.line, stream);
                }
            }
            Err(e) => lines.iter().for_each(|(p, _)| p.to.fail(e.clone())),
        }
    }
}

/// Hands work over. The thread ends before the engine's only by a panic.
pub fn hand(to: &mpsc::Sender<Work>, work: Work) -> Result<(), String> {
    to.send(work).map_err(|_| format!("the thread that makes sound has ended; {LOST}"))
}
