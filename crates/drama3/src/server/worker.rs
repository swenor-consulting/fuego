//! The one thread that owns the engine, and what it does for the lines that wait and speak. Clips are read and sound
//! is made beside it, on threads of their own.

use super::clips::{ClipQueue, Clips, Close};
use super::gather::{Gather, LONGEST, LOOK};
use super::request::{Context, Line, VoiceKey};
use super::sound::{self, failed, hand, Codes, Decoder, Ending, Listener, Piece, Work};
use super::{ApiError, BESIDE_STREAMS};
use fuego_drama3::codec::{frame_codes, FRAME_SAMPLES, SAMPLE_RATE};
use fuego_drama3::{build_prompt, BatchError, Frame, Prompt, SamplerParams, SpokenPart, StepOut, NUM_CODEBOOKS};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::{oneshot, OwnedSemaphorePermit};
use tokio::time::Instant;

/// Voices whose state is kept.
const MAX_VOICES: usize = 16;
/// Sound is made after every one of the first frames, so that it starts early, and then for this many
/// frames at once, which costs the codec little more than one.
const FIRST_FRAMES: usize = 4;
const NEXT_FRAMES: usize = 4;
/// How long after the first sound a player of a stream should start, and so the sound it has in advance from then
/// on if the line is made as fast as it is played. What a stream has beyond it may be spent on new lines.
pub const RESERVE: Duration = Duration::from_millis(250);
/// What a scene has to have beyond `RESERVE` so that more than `BESIDE_STREAMS` of its lines go on. A step of 12 lines
/// takes up to 80 ms with their sound.
const FOR_ALL: Duration = Duration::from_millis(250);
/// New voices that are read together while a line is streamed. Otherwise as many as there are slots: then only the end
/// of all lines counts, and their clips should be ready early.
const TOGETHER: usize = 4;
/// How long lines with a saved voice may overtake one whose voice is new. After that they wait too: the streams come
/// to their end, and there is time to read it.
const OVERTAKEN: Duration = Duration::from_secs(3);

/// How long the engine lets the first sound of a stream be made alone, so that it does not come later because the
/// next step runs beside it. It takes about 8 ms.
const FIRST_SOUND: Duration = Duration::from_millis(15);

/// The longest waits of the engine for other work, and how it waits for a request for some time. Tests set them, so
/// that no result depends on the system's clock.
#[derive(Clone, Copy)]
pub struct Waits { pub gather: Duration, pub overtaken: Duration, pub first_sound: Duration, pub ask: AskUntil }

/// Waits until an end, not for a remaining time: that would count from a later reading of the clock.
pub type AskUntil = fn(&mpsc::Receiver<Ask>, Instant) -> Result<Ask, mpsc::RecvTimeoutError>;

fn ask_until(asks: &mpsc::Receiver<Ask>, end: Instant) -> Result<Ask, mpsc::RecvTimeoutError> {
    asks.recv_timeout(end.saturating_duration_since(Instant::now()))
}

pub const WAITS: Waits = Waits { gather: LONGEST, overtaken: OVERTAKEN, first_sound: FIRST_SOUND, ask: ask_until };

/// The engine, or a stand-in for tests without a GPU.
pub trait Engine {
    /// Cheap to copy: the state itself is shared.
    type Voice: Clone;
    type Id: Copy + PartialEq;
    /// Reads the voice of a prompt over the next steps. It has a slot until `drop_line`.
    fn admit_voice(&mut self, prompt: &Prompt) -> Result<Self::Id, BatchError>;
    /// The voice, once a step gave `VoiceRead` for it.
    fn voice(&mut self, id: Self::Id) -> Result<Self::Voice, BatchError>;
    /// A line whose voice is read with its text. `VoiceRead` says that `take_voice` has the voice, until the next
    /// step. It comes right before what the first draw gives, and not if that draw fails; it may also never come, and
    /// the line speaks all the same. Lines that come before the same step share the reading of an equal voice, and each
    /// gets it.
    fn admit_new_voice(&mut self, prompt: &Prompt, params: SamplerParams, limit: usize) -> Result<Self::Id, BatchError>;
    fn take_voice(&mut self, id: Self::Id) -> Option<Self::Voice>;
    fn free_slots(&self) -> usize;
    fn admit(&mut self, voice: &Self::Voice, prompt: &Prompt, params: SamplerParams, limit: usize) -> Result<Self::Id, BatchError>;
    /// Any error here ends the engine. A new line may give nothing for some steps, while its prompt is read.
    /// `prompts` is about how long the speaking lines wait for the prompts of others.
    fn step(&mut self, prompts: Duration) -> Result<Vec<(Self::Id, StepOut)>, String>;
    /// The line makes no frames in the next steps, or goes on. That changes nothing in what it says.
    fn rest(&mut self, id: Self::Id, rests: bool);
    fn drop_line(&mut self, id: Self::Id);
    /// Samples that the sound of a frame will have.
    fn samples_of(&self, _frame: &Codes) -> usize {
        FRAME_SAMPLES
    }
}

/// A scene that is played while it is made, one line after the other. Only the line that is played now has to keep up;
/// nobody hears the sound of later ones yet.
#[derive(Default)]
struct Heard { now: usize, played: Option<Instant>, lines: Vec<(Duration, bool)> }

/// The turn of a line in its scene, which is over when this is dropped.
pub struct Turn { scene: Arc<Mutex<Heard>>, line: usize }

impl Turn {
    pub fn of_all(n: usize) -> impl Iterator<Item = Self> {
        let scene = Arc::new(Mutex::new(Heard { lines: vec![Default::default(); n], ..Default::default() }));
        (0..n).map(move |line| Self { scene: scene.clone(), line })
    }

    /// Adds sound of this line. If it is its turn: when the player will have played all that it can, as in `Speaking`.
    fn played(&self, sound: Duration) -> Option<Instant> {
        let mut scene = self.scene.lock().unwrap();
        scene.lines[self.line].0 += sound;
        loop {
            let (now, last) = (scene.now, scene.lines.len() - 1);
            let new = std::mem::take(&mut scene.lines[now].0);
            if !new.is_zero() {
                scene.played = Some(play_on(scene.played, new));
            }
            if now == last || !scene.lines[now].1 {
                return scene.played.filter(|_| now == self.line);
            }
            scene.now += 1;
        }
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        self.scene.lock().unwrap().lines[self.line].1 = true;
    }
}

/// When a player that has sound until `played` will have played `new` too. It begins `RESERVE` after the first sound.
fn play_on(played: Option<Instant>, new: Duration) -> Instant {
    let now = Instant::now();
    played.map_or(now + RESERVE, |t| t.max(now)) + new
}

pub struct Job {
    pub line: Line,
    /// Send the sound as it is made.
    pub stream: bool,
    /// For a line of a scene that is a stream.
    pub turn: Option<Turn>,
    pub sent: Instant,
    /// Keep the voice for later lines. Not for one that the client had deleted meanwhile.
    pub keep_voice: bool,
    /// Belongs to the request until its work here has ended too.
    pub _place: Arc<OwnedSemaphorePermit>,
    /// Closed by a client that left.
    pub reply: UnboundedSender<Reply>,
    /// The way back to the engine's thread for the codes of its clips.
    pub asks: mpsc::Sender<Ask>,
}

pub enum Ask {
    Speak(Job),
    /// Forget a voice. `done` is told whether there was one or not. It keeps its place until then, also if the client left.
    Delete { voice: VoiceKey, done: oneshot::Sender<()>, _places: OwnedSemaphorePermit },
    /// The codes of the next clip of a line that waits, and how long that took.
    Encoded { line: u64, codes: Result<Vec<Codes>, String>, took: Duration },
}

pub enum Reply {
    /// The line begins, this long after it was sent: it waited for a place and, with a new voice, until its first draw.
    Begins(Duration),
    Sound(Vec<f32>),
    /// The last one of a line that spoke.
    Done(Box<Finished>),
    Failed(ApiError),
}

/// How a line was made.
pub struct Finished {
    pub frames: Vec<Frame>,
    /// The model chose the end; otherwise the limit cut the line.
    pub ended: bool,
    pub largest_batch: usize,
    pub times: Times,
}

/// Where the time before the first frame went.
#[derive(Clone, Copy, Default)]
pub struct Times {
    pub waited: Duration,
    /// Codes of the clips, and the state after them; nothing if the voice was saved.
    pub encoder: Duration,
    pub voice: Duration,
    /// From the start of the line to its first frame.
    pub first_frame: Duration,
}

pub struct Load {
    /// The engine's thread has ended.
    pub stopped: AtomicBool,
    /// `Lines` as one number, so that a line that goes from one count to another is never seen in both, or in none.
    lines: AtomicU64,
    /// When the engine's thread last came around, in milliseconds after `born`.
    around: AtomicU64,
    /// When the thread that makes sound began what it does now, in the same way; `IDLE` if nothing.
    sounding: AtomicU64,
    /// The same for the thread that reads clips.
    clips: AtomicU64,
    born: Instant,
}

/// The lines of the server at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Lines {
    pub speaking: usize,
    pub waiting: usize,
    /// All that were dropped after they had got a place to speak, also while their prompt was still read, and before the
    /// step that ends them, because nobody waited for them any more.
    pub left: u32,
}

const IDLE: u64 = u64::MAX;

/// Until it is dropped, a thread beside the engine's is at work.
pub struct Busy<'a> { load: &'a Load, since: &'a AtomicU64 }

impl Drop for Busy<'_> {
    fn drop(&mut self) {
        self.since.store(IDLE, Ordering::Relaxed);
        if std::thread::panicking() {
            self.load.stopped.store(true, Ordering::Relaxed);
        }
    }
}

impl Default for Load {
    fn default() -> Self {
        Self { stopped: false.into(), lines: 0.into(), around: 0.into(), sounding: IDLE.into(), clips: IDLE.into(), born: Instant::now() }
    }
}

impl Load {
    fn now(&self, speaking: usize, waiting: usize, left: u32) {
        // At most 12 lines speak and 1036 wait.
        self.lines.store((left as u64) << 32 | (speaking as u64) << 16 | waiting as u64, Ordering::Relaxed);
        self.around.store(self.born.elapsed().as_millis() as u64, Ordering::Relaxed);
    }

    pub fn lines(&self) -> Lines {
        let all = self.lines.load(Ordering::Relaxed);
        Lines { speaking: (all >> 16) as u16 as usize, waiting: all as u16 as usize, left: (all >> 32) as u32 }
    }

    fn busy<'a>(&'a self, since: &'a AtomicU64) -> Busy<'a> {
        since.store(self.born.elapsed().as_millis() as u64, Ordering::Relaxed);
        Busy { load: self, since }
    }

    pub fn sounds(&self) -> Busy<'_> {
        self.busy(&self.sounding)
    }

    pub fn reads_a_clip(&self) -> Busy<'_> {
        self.busy(&self.clips)
    }

    /// How long the engine has been at the same step, or the codec at the same sound or clip if that is longer; None
    /// if there is nothing to do.
    pub fn since_around(&self) -> Option<Duration> {
        let since = |at: &AtomicU64| self.born.elapsed().saturating_sub(Duration::from_millis(at.load(Ordering::Relaxed)));
        let lines = self.lines();
        let engine = (lines.speaking + lines.waiting > 0).then(|| since(&self.around));
        let beside = |at: &AtomicU64| (at.load(Ordering::Relaxed) != IDLE).then(|| since(at));
        engine.max(beside(&self.sounding)).max(beside(&self.clips))
    }
}

struct Voice<V> { key: VoiceKey, references: Arc<Vec<SpokenPart>>, state: V, used: Instant }

/// The voices used last, newest first.
struct Voices<V>(VecDeque<Voice<V>>);

impl<V> Voices<V> {
    /// Drops what was not used for `keep`, and says when to look again.
    fn expire(&mut self, keep: Duration) -> Option<Instant> {
        while self.0.back().is_some_and(|v| v.used.elapsed() >= keep) {
            self.0.pop_back();
        }
        self.0.back().map(|v| v.used + keep)
    }

    fn delete(&mut self, key: &VoiceKey) {
        self.0.retain(|v| v.key != *key);
    }

    fn has(&self, key: &VoiceKey) -> bool {
        self.0.iter().any(|v| v.key == *key)
    }

    fn get(&mut self, key: &VoiceKey) -> Option<&Voice<V>> {
        let mut voice = self.0.iter().position(|v| v.key == *key).and_then(|at| self.0.remove(at))?;
        voice.used = Instant::now();
        self.0.push_front(voice);
        self.0.front()
    }

    fn keep(&mut self, voice: Voice<V>) {
        // Lines that shared its reading each bring it.
        self.delete(&voice.key);
        self.0.truncate(MAX_VOICES - 1);
        self.0.push_front(voice);
    }
}

struct Speaking<E: Engine> {
    id: E::Id,
    line: u64,
    job: Job,
    to: Arc<Listener>,
    references: Arc<Vec<SpokenPart>>,
    frames: Vec<Frame>,
    codes: Vec<Codes>,
    /// Frames that were handed over to be made sound of.
    sounded: usize,
    /// When a player that began `RESERVE` after the first sound, and waits when it has none, will have played all.
    played: Option<Instant>,
    largest_batch: usize,
    new_voice: bool,
    /// The client was told that it begins: at once with a saved voice, with a new one after its first draw.
    told: bool,
    started: Instant,
    times: Times,
    end: Option<End>,
}

/// A line that does not speak yet, and what was made for it so far.
struct Waiting<E: Engine> {
    line: u64,
    job: Job,
    /// Clips that were given to be read, and the codes of those that are, until all are there.
    asked: usize,
    parts: Vec<SpokenPart>,
    references: Option<Arc<Vec<SpokenPart>>>,
    /// Its voice is being read, since then.
    reading: Option<(E::Id, Instant)>,
    /// There was no memory to keep its voice, so it is read with the line's text only, once there is a place.
    not_ahead: bool,
    state: Option<E::Voice>,
    times: Times,
}

impl<E: Engine> Waiting<E> {
    /// Its voice was read or is being read before it has a place.
    fn is_ahead(&self) -> bool {
        self.reading.is_some() || self.state.is_some()
    }

    /// Both are lines of the same streamed scene.
    fn is_with(&self, other: &Self) -> bool {
        matches!((&self.job.turn, &other.job.turn), (Some(a), Some(b)) if Arc::ptr_eq(&a.scene, &b.scene))
    }

    fn new(line: u64, job: Job) -> Self {
        Self { line, job, asked: 0, parts: Vec::new(), references: None, reading: None, not_ahead: false, state: None, times: Times::default() }
    }

    /// Samples of its clips that are being read.
    fn encoding(&self) -> usize {
        self.job.line.clips.iter().take(self.asked).skip(self.parts.len()).map(|c| c.samples.len()).sum()
    }
}

/// The clips to read, and how long the last one took and its samples. A guess until there was one.
struct ClipReader<'a> { queue: &'a ClipQueue, took: Duration, samples: usize }

impl ClipReader<'_> {
    fn time_of(&self, samples: usize) -> Duration {
        self.took.mul_f64(samples as f64 / self.samples.max(1) as f64)
    }
}

impl<E: Engine> Speaking<E> {
    fn new(id: E::Id, line: u64, job: Job, references: Arc<Vec<SpokenPart>>, times: Times, new_voice: bool) -> Self {
        let to = Arc::new(Listener { reply: job.reply.clone(), _place: job._place.clone(), failed: false.into() });
        let mut s = Self {
            id, line, to, references, frames: Vec::new(), codes: Vec::new(), sounded: 0, played: None,
            largest_batch: 0, new_voice, told: false, started: Instant::now(), times, end: None, job,
        };
        // Up to 21 MB, which nobody needs any more.
        s.job.line.clips = Arc::default();
        s.times.waited = s.job.sent.elapsed().saturating_sub(times.encoder + times.voice);
        if !new_voice {
            s.begins();
        }
        s
    }

    fn begins(&mut self) {
        if !std::mem::replace(&mut self.told, true) {
            let _ = self.job.reply.send(Reply::Begins(self.job.sent.elapsed()));
        }
    }

    /// It has a new voice and has not made its first draw: others wait for the voice until then.
    fn reads(&self) -> bool {
        !self.told
    }
}

enum End { Stop, Cut, Failed(String) }

pub const LOST: &str = "the engine failed and has to start again";

/// Sound that every stream could lose before its player has less than `RESERVE`; None if nobody listens.
fn spare<E: Engine>(speaking: &[Speaking<E>]) -> Option<Duration> {
    // A line whose voice is being read has made no sound. If it is its turn in a scene, nothing is more urgent than that.
    speaking.iter().filter(|s| !s.reads()).filter_map(|s| s.job.turn.as_ref().map_or(s.played, |t| t.played(Duration::ZERO))).map(|t| t.saturating_duration_since(Instant::now()).saturating_sub(RESERVE)).min()
}

fn take<E: Engine>(
    ask: Ask, waiting: &mut VecDeque<Waiting<E>>, speaking: &mut [Speaking<E>], voices: &mut Voices<E::Voice>, reader: &mut ClipReader, lines: &mut u64,
) {
    match ask {
        Ask::Speak(job) => {
            *lines += 1;
            waiting.push_back(Waiting::new(*lines, job));
        }
        Ask::Encoded { line, codes, took } => {
            // Its client may have left meanwhile.
            let Some(place) = waiting.iter().position(|w| w.line == line) else { return };
            let w = &mut waiting[place];
            let clip = &w.job.line.clips[w.parts.len()];
            w.times.encoder += took;
            match codes {
                Ok(frames) => {
                    (reader.took, reader.samples) = (took, clip.samples.len());
                    let codes = (0..NUM_CODEBOOKS).map(|b| frames.iter().map(|f| f[b] as i32).collect()).collect();
                    w.parts.push(SpokenPart { transcript: clip.transcript.clone(), codes });
                }
                Err(e) => drop(waiting.remove(place).unwrap().job.reply.send(failed(e))),
            }
        }
        Ask::Delete { voice, done, _places } => {
            voices.delete(&voice);
            // Lines that were sent before still speak, but do not bring the voice back.
            let jobs = waiting.iter_mut().map(|w| &mut w.job).chain(speaking.iter_mut().map(|s| &mut s.job));
            jobs.filter(|j| j.line.voice == voice).for_each(|j| j.keep_voice = false);
            let _ = done.send(());
        }
    }
}

/// Runs until no request can come any more, or until the engine cannot go on. A voice that was not used for
/// `keep` is forgotten. At most `beside_streams` lines speak while one of them is a stream, because more do not
/// keep up with playback. If nobody set that number, it is `BESIDE_STREAMS`, and a streamed scene that speaks alone
/// takes all slots: nobody hears its later lines yet, so they rest while the player has little in advance.
#[allow(clippy::too_many_arguments)]
pub fn run<E: Engine, C: Clips>(
    engine: E, encoder: C, decoder: impl Decoder, cx: &Context, asks: mpsc::Receiver<Ask>, load: &Load, keep: Duration, beside_streams: Option<usize>, waits: Waits,
) -> Result<(), String> {
    let clock = &tokio::runtime::Handle::current();
    std::thread::scope(|s| {
        let (work, to_do) = mpsc::channel();
        let sounds = s.spawn(move || {
            let _clock = clock.enter();
            sound::run(decoder, to_do, load)
        });
        let queue = &ClipQueue::default();
        let ended = std::thread::scope(|s| {
            let _close = Close(queue);
            s.spawn(|| {
                let _clock = clock.enter();
                queue.run(encoder, load)
            });
            speak(engine, queue, cx, asks, load, keep, beside_streams, waits, work)
        });
        // Sound of complete lines is still made.
        load.stopped.store(true, Ordering::Relaxed);
        sounds.join().map_err(|_| "making sound ended in a panic".to_string()).and(ended)
    })
}

#[allow(clippy::too_many_arguments)]
fn speak<E: Engine>(
    mut engine: E, queue: &ClipQueue, cx: &Context, asks: mpsc::Receiver<Ask>, load: &Load, keep: Duration, beside_streams: Option<usize>, waits: Waits, work: mpsc::Sender<Work>,
) -> Result<(), String> {
    let mut waiting: VecDeque<Waiting<E>> = VecDeque::new();
    let mut speaking: Vec<Speaking<E>> = Vec::new();
    let mut voices = Voices(VecDeque::new());
    let mut reader = ClipReader { queue, took: Duration::from_millis(100), samples: 4 * SAMPLE_RATE as usize };
    let (mut lines, mut left) = (0, 0u32);
    let mut idle = true;
    let mut gather = Gather::new(waits.gather);
    loop {
        load.now(speaking.len(), waiting.len(), left);
        let expires = voices.expire(keep);
        if idle {
            let look = gather.is_waiting().then_some(LOOK);
            let ask = match expires.into_iter().chain(look.map(|time| Instant::now() + time)).min() {
                Some(end) => (waits.ask)(&asks, end),
                None => asks.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected),
            };
            match ask {
                Ok(ask) => take(ask, &mut waiting, &mut speaking, &mut voices, &mut reader, &mut lines),
                Err(mpsc::RecvTimeoutError::Timeout) if look.is_none() => continue,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
            }
        }
        asks.try_iter().for_each(|ask| take(ask, &mut waiting, &mut speaking, &mut voices, &mut reader, &mut lines));
        drop_left(&mut engine, queue, &mut waiting);
        speaking.retain(|s| {
            let over = s.to.is_over();
            if over {
                // A line whose end is known is not here any more: it went in the same round, through `finish`.
                left = left.wrapping_add(s.to.has_left().into());
                engine.drop_line(s.id);
                // If that thread has ended, the next work for it says so.
                let _ = work.send(Work::End { line: s.line, to: s.to.clone(), how: Ending::Left });
            }
            !over
        });
        // If the engine hangs in what follows, `/health` shows for how long.
        load.now(speaking.len(), waiting.len(), left);
        let started = start(&mut engine, cx, &mut waiting, &mut speaking, &mut voices, &mut reader, &mut gather, beside_streams, waits.overtaken);
        let nothing_to_step = speaking.is_empty() && waiting.iter().all(|w| w.reading.is_none());
        // Then only a new request or the codes of a clip can change anything.
        idle = nothing_to_step && (waiting.is_empty() || waiting.iter().any(|w| w.encoding() > 0));
        let stepped = started.and_then(|()| {
            if nothing_to_step {
                return Ok(());
            }
            if beside_streams.is_none() {
                let_rest(&mut engine, &waiting, &speaking, &voices, &reader);
            }
            let out = engine.step(spare(&speaking).unwrap_or(Duration::MAX))?;
            take_voices(&mut engine, &mut waiting, speaking.is_empty(), &mut voices, &out)?;
            take_frames(&mut engine, &mut speaking, &mut voices, out);
            hand_over(&engine, &mut speaking, &work, waits.first_sound)?;
            for at in (0..speaking.len()).rev() {
                if speaking[at].end.is_some() {
                    finish(&mut engine, speaking.swap_remove(at), &work)?;
                }
            }
            Ok(())
        });
        load.now(speaking.len(), waiting.len(), left);
        if let Err(e) = stepped {
            for s in speaking {
                // After the sound that it has.
                if let Err(gone) = work.send(Work::End { line: s.line, to: s.to, how: Ending::Failed(LOST.into()) }) {
                    drop(gone);
                    let _ = s.job.reply.send(failed(LOST.into()));
                }
            }
            waiting.into_iter().for_each(|w| drop(w.job.reply.send(failed(LOST.into()))));
            // Those that come from here on find nobody, which is an error too.
            return Err(e);
        }
    }
}

/// Drops the lines whose client left before they spoke. The queue looks first and says whose clips it dropped: a line
/// that stays has all its clips there, whenever its client leaves, and so an answer for each of them.
fn drop_left<E: Engine>(engine: &mut E, queue: &ClipQueue, waiting: &mut VecDeque<Waiting<E>>) {
    let without_clips = queue.drop_left();
    waiting.retain(|w| {
        let left = without_clips.contains(&w.line) || w.job.reply.is_closed();
        if let (true, Some((id, _))) = (left, w.reading) {
            engine.drop_line(id);
        }
        !left
    });
}

/// Gives free slots to waiting lines, oldest first. A new line starts at the next step rather than waiting for
/// others, and lines whose voice is saved do not wait for one that has to be read. An error means that the engine
/// is broken.
#[allow(clippy::too_many_arguments)]
fn start<E: Engine>(
    engine: &mut E, cx: &Context, waiting: &mut VecDeque<Waiting<E>>, speaking: &mut Vec<Speaking<E>>, voices: &mut Voices<E::Voice>,
    reader: &mut ClipReader, gather: &mut Gather, beside_streams: Option<usize>, overtaken: Duration,
) -> Result<(), String> {
    let room = |engine: &E, waiting: &VecDeque<Waiting<E>>, speaking: &[Speaking<E>]| {
        engine.free_slots().min(if has_streams(waiting, speaking) { beside_streams.unwrap_or(BESIDE_STREAMS).saturating_sub(speaking.len()) } else { usize::MAX })
    };
    let places = room(engine, waiting, speaking);
    read_voices(engine, cx, waiting, speaking, voices, reader, gather, places)?;
    let wide = if beside_streams.is_none() { last_of_scene_alone(waiting, speaking, voices) } else { None };
    let mut at = 0;
    let mut held = false;
    while at < waiting.len() {
        let room = if Some(waiting[at].line) <= wide { engine.free_slots() } else { room(engine, waiting, speaking) };
        if room == 0 {
            break;
        }
        let is_ready = waiting[at].state.is_some() || voices.has(&waiting[at].job.line.voice);
        if is_ready && first(waiting, at, false).count() >= room {
            at += 1;
            continue;
        }
        let w = &mut waiting[at];
        if w.state.is_none() {
            let Some(saved) = voices.get(&w.job.line.voice).filter(|_| !held) else {
                held |= w.job.sent.elapsed() > overtaken;
                at += 1;
                continue;
            };
            (w.references, w.state) = (Some(saved.references.clone()), Some(saved.state.clone()));
        }
        let (Some(references), Some(state)) = (&w.references, &w.state) else { unreachable!("both were just set") };
        let line = &w.job.line;
        let admitted = build_prompt(&line.text, references, &line.earlier, cx.semantic_begin, &*cx.encode).map_err(BatchError::Caller)
            .and_then(|prompt| engine.admit(state, &prompt, line.params, line.limit));
        if matches!(admitted, Err(BatchError::Capacity(_))) && (!speaking.is_empty() || waiting.iter().any(|w| w.reading.is_some())) {
            // It keeps its turn and tries again after the next step; others may still fit.
            at += 1;
            continue;
        }
        let Waiting { line, job, references, times, .. } = waiting.remove(at).unwrap();
        match admitted {
            Ok(id) => speaking.push(Speaking::new(id, line, job, references.unwrap_or_default(), times, false)),
            Err(e) => refuse(job, e)?,
        }
    }
    Ok(())
}

/// If only lines of one streamed scene speak and it is heard: the last of its lines that wait before those of others. They
/// may take all slots, unless the voice of one is not read yet: a clip is read only with much sound in advance.
fn last_of_scene_alone<E: Engine>(waiting: &VecDeque<Waiting<E>>, speaking: &[Speaking<E>], voices: &Voices<E::Voice>) -> Option<u64> {
    let scene = scene_alone(speaking)?;
    spare(speaking)?;
    let is_of = |w: &&Waiting<E>| w.job.turn.as_ref().is_some_and(|t| Arc::ptr_eq(&t.scene, scene));
    if speaking.iter().any(Speaking::reads) || waiting.iter().filter(is_of).any(|w| w.state.is_none() && !voices.has(&w.job.line.voice)) {
        return None;
    }
    waiting.iter().take_while(is_of).last().map(|w| w.line)
}

/// The streamed scene of all lines that speak, if it is one.
fn scene_alone<E: Engine>(speaking: &[Speaking<E>]) -> Option<&Arc<Mutex<Heard>>> {
    let scene = &speaking.first()?.job.turn.as_ref()?.scene;
    speaking.iter().all(|s| s.job.turn.as_ref().is_some_and(|t| Arc::ptr_eq(&t.scene, scene))).then_some(scene)
}

/// Says which lines make a frame in the next step: all, or of a scene that has more than `BESIDE_STREAMS` and little sound
/// in advance only the first, which is heard. A line that reads a new voice goes on too, because others wait for it.
fn let_rest<E: Engine>(engine: &mut E, waiting: &VecDeque<Waiting<E>>, speaking: &[Speaking<E>], voices: &Voices<E::Voice>, reader: &ClipReader) {
    let place = |s: &Speaking<E>| s.job.turn.as_ref().map(|t| t.line);
    let many = speaking.len() > BESIDE_STREAMS && scene_alone(speaking).is_some();
    let heard = if many && spare(speaking).is_none_or(|t| t < FOR_ALL.max(clip_time(engine, waiting, voices, reader))) {
        speaking.iter().filter_map(place).min()
    } else {
        None
    };
    for s in speaking {
        engine.rest(s.id, heard.is_some() && place(s) != heard && !s.reads());
    }
}

/// What the next clip needs that is not read yet for want of time, or a scene would use up that time for ever.
fn clip_time<E: Engine>(engine: &E, waiting: &VecDeque<Waiting<E>>, voices: &Voices<E::Voice>, reader: &ClipReader) -> Duration {
    let next = |w: &Waiting<E>| w.job.line.clips.get(w.asked).filter(|_| w.references.is_none() && !w.is_ahead() && !voices.has(&w.job.line.voice)).map(|c| c.samples.len());
    let encoding: usize = waiting.iter().map(Waiting::encoding).sum();
    waiting.iter().find_map(next).filter(|_| engine.free_slots() > 0).map_or(Duration::ZERO, |samples| reader.time_of(encoding + samples))
}

/// Tells a line that it will not speak. A broken engine is an error here too.
fn refuse(job: Job, why: BatchError) -> Result<(), String> {
    let (reply, broken) = match why {
        BatchError::Capacity(e) => {
            eprintln!("serve: no room for a line with nobody else speaking: {e}");
            (Reply::Failed(ApiError::busy("not enough memory for this line now; try again later")), Ok(()))
        }
        BatchError::Caller(e) => (failed(e), Ok(())),
        BatchError::Engine(e) => (failed(LOST.into()), Err(e)),
    };
    let _ = job.reply.send(reply);
    broken
}

/// Lets the engine read the voices of the oldest lines that have none, a few together: with the line's text if one of
/// the `places` is left for it, and ahead of the line otherwise. The engine reads in the time that `step` gives it.
/// Their clips are read beside the steps, which are slower meanwhile: at worst by all of that time, so it begins only
/// when every stream has that much to spare. If nobody speaks, voices wait for the clips of others, see `Gather`.
#[allow(clippy::too_many_arguments)]
fn read_voices<E: Engine>(
    engine: &mut E, cx: &Context, waiting: &mut VecDeque<Waiting<E>>, speaking: &mut Vec<Speaking<E>>, voices: &Voices<E::Voice>, reader: &mut ClipReader,
    gather: &mut Gather, places: usize,
) -> Result<(), String> {
    let ahead = ahead_of(waiting) + speaking.iter().filter(|s| s.reads()).count();
    let together = if has_streams(waiting, speaking) { TOGETHER } else { usize::MAX };
    // If nobody speaks and all that are ahead wait for a line without a voice, that one is read too, or nothing would go on.
    let is_due = speaking.is_empty() && (0..waiting.len()).all(|at| !waiting[at].is_ahead() || leaves_its_place(waiting, at));
    let most = together.saturating_sub(ahead).max(is_due as usize).min(engine.free_slots());
    let mut new: Vec<usize> = Vec::new();
    for (at, w) in waiting.iter().enumerate() {
        // One of several lines with the same voice; the others then find it saved.
        let same = |o: &Waiting<E>| o.job.line.voice == w.job.line.voice;
        if new.len() < most && w.state.is_none() && w.reading.is_none() && !voices.has(&w.job.line.voice)
            && !speaking.iter().any(|s| s.reads() && s.job.line.voice == w.job.line.voice)
            && !waiting.iter().any(|o| o.reading.is_some() && same(o)) && !new.iter().any(|&n| same(&waiting[n]))
        {
            new.push(at);
        }
    }
    if spare(speaking).is_some() {
        // Those that were put there before have to fit into the time that is there now.
        for line in reader.queue.take_back() {
            waiting.iter_mut().filter(|w| w.line == line).for_each(|w| w.asked = w.asked.saturating_sub(1));
        }
    }
    let mut encoding: usize = waiting.iter().map(Waiting::encoding).sum();
    'clips: for &at in &new {
        let w = &mut waiting[at];
        if w.references.is_some() {
            continue;
        }
        for (which, clip) in w.job.line.clips.iter().enumerate().skip(w.asked) {
            if spare(speaking).is_some_and(|t| t < reader.time_of(encoding + clip.samples.len())) {
                break 'clips;
            }
            reader.queue.put(w.line, &w.job, which)?;
            encoding += clip.samples.len();
            w.asked += 1;
        }
    }
    for &at in &new {
        let w = &mut waiting[at];
        if w.references.is_none() && w.parts.len() == w.job.line.clips.len() {
            w.references = Some(Arc::new(std::mem::take(&mut w.parts)));
            w.asked = 0;
        }
    }
    let (ready, pending): (Vec<usize>, Vec<usize>) = new.into_iter().partition(|&at| waiting[at].references.is_some());
    // A line without a clip has nothing to wait for either.
    let free = speaking.is_empty() && ahead == 0 && !has_streams(waiting, speaking) && ready.iter().all(|&at| !waiting[at].job.line.clips.is_empty());
    let pending: Vec<u64> = pending.into_iter().map(|at| waiting[at].line).collect();
    if gather.waits(Instant::now(), free, !ready.is_empty(), &pending) {
        return Ok(());
    }
    let new = ready;
    // Lines with the same voice go with the first, as far as there are places: the engine reads it once for all.
    let mut with_text = new.clone();
    for &first in &new {
        let (voice, references) = (waiting[first].job.line.voice, waiting[first].references.clone());
        for (at, w) in waiting.iter_mut().enumerate() {
            if at != first && w.job.line.voice == voice && w.state.is_none() && w.reading.is_none() {
                w.references.clone_from(&references);
                with_text.push(at);
            }
        }
    }
    with_text.sort_unstable();
    let mut entering = Vec::new();
    for at in with_text {
        if entering.len() + first(waiting, at, true).filter(|e| !entering.contains(e)).count() < places {
            entering.push(at);
        }
    }
    let with_text = entering;
    let slots = engine.free_slots() - with_text.len();
    let ahead = new.into_iter().filter(|&at| !with_text.contains(&at) && !waiting[at].not_ahead).take(slots);
    let mut enter: Vec<(usize, bool)> = with_text.iter().map(|&at| (at, true)).chain(ahead.map(|at| (at, false))).collect();
    enter.sort_unstable();
    if spare(speaking).is_some_and(|t| t.is_zero()) {
        return Ok(());
    }
    // Oldest first, as the engine reads them. Those that have entered or were refused are no longer in `waiting`.
    let mut gone = 0;
    for (at, with_text) in enter {
        let at = at - gone;
        let line = &waiting[at].job.line;
        let references = waiting[at].references.as_deref().map_or(&[][..], |r| r);
        let earlier = if with_text { &line.earlier[..] } else { &[] };
        let admitted = build_prompt(&line.text, references, earlier, cx.semantic_begin, &*cx.encode).map_err(BatchError::Caller).and_then(|prompt| {
            if with_text { engine.admit_new_voice(&prompt, line.params, line.limit) } else { engine.admit_voice(&prompt) }
        });
        match admitted {
            Ok(id) if with_text => {
                let w = waiting.remove(at).unwrap();
                gone += 1;
                speaking.push(Speaking::new(id, w.line, w.job, w.references.unwrap_or_default(), w.times, true));
            }
            Ok(id) => waiting[at].reading = Some((id, Instant::now())),
            Err(BatchError::Capacity(_)) if !speaking.is_empty() || waiting.iter().any(|w| w.reading.is_some()) => {}
            Err(e) => {
                refuse(waiting.remove(at).unwrap().job, e)?;
                gone += 1;
            }
        }
    }
    Ok(())
}

/// The waiting lines for which line `at` leaves a place: the earlier ones of its streamed scene, because it is heard after
/// them. If its voice `is_new`, also those of others whose voice was read ahead, unless they leave a place themselves for a
/// line that has none yet.
fn first<E: Engine>(waiting: &VecDeque<Waiting<E>>, at: usize, is_new: bool) -> impl Iterator<Item = usize> + '_ {
    (0..waiting.len()).filter(move |&o| if waiting[o].is_with(&waiting[at]) {
        o < at
    } else {
        is_new && waiting[o].is_ahead() && !leaves_its_place(waiting, o)
    })
}

/// Whether an earlier line of its streamed scene waits and has no voice yet.
fn leaves_its_place<E: Engine>(waiting: &VecDeque<Waiting<E>>, at: usize) -> bool {
    waiting.iter().take(at).any(|w| w.is_with(&waiting[at]) && !w.is_ahead())
}

/// A stream that waits counts too, or it would never find room.
fn has_streams<E: Engine>(waiting: &VecDeque<Waiting<E>>, speaking: &[Speaking<E>]) -> bool {
    speaking.iter().any(|s| s.job.stream) || waiting.iter().any(|w| w.job.stream)
}

/// Lines whose voice was read or is being read before they have a place.
fn ahead_of<E: Engine>(waiting: &VecDeque<Waiting<E>>) -> usize {
    waiting.iter().filter(|w| w.is_ahead()).count()
}

/// Takes the voices that a step has read ahead, and frees their slots.
fn take_voices<E: Engine>(
    engine: &mut E, waiting: &mut VecDeque<Waiting<E>>, nobody_speaks: bool, voices: &mut Voices<E::Voice>, out: &[(E::Id, StepOut)],
) -> Result<(), String> {
    for (id, out) in out {
        let Some(at) = waiting.iter().position(|w| w.reading.is_some_and(|(r, _)| r == *id)) else { continue };
        let state = match out {
            StepOut::VoiceRead => engine.voice(*id),
            _ => Err(BatchError::Caller("the voice gives numbers that are not finite".into())),
        };
        engine.drop_line(*id);
        match state {
            Ok(state) => {
                let w = &mut waiting[at];
                w.times.voice = w.reading.take().map_or(Duration::ZERO, |(_, began)| began.elapsed());
                if w.job.keep_voice {
                    voices.keep(Voice { key: w.job.line.voice, references: w.references.clone().unwrap_or_default(), state: state.clone(), used: Instant::now() });
                }
                w.state = Some(state);
            }
            Err(BatchError::Capacity(_)) if !nobody_speaks || waiting.iter().filter(|w| w.reading.is_some()).count() > 1 => {
                (waiting[at].reading, waiting[at].not_ahead) = (None, true);
            }
            Err(e) => refuse(waiting.remove(at).unwrap().job, e)?,
        }
    }
    Ok(())
}

fn take_frames<E: Engine>(engine: &mut E, speaking: &mut [Speaking<E>], voices: &mut Voices<E::Voice>, out: Vec<(E::Id, StepOut)>) {
    // Lines whose prompt is still being read share nothing yet.
    let together = speaking.iter().filter(|s| out.iter().any(|(id, _)| *id == s.id)).count();
    for (id, out) in out {
        let Some(s) = speaking.iter_mut().find(|s| s.id == id) else { continue };
        s.largest_batch = s.largest_batch.max(together);
        // The end marker is no frame, so it never gets to the codec.
        match out {
            StepOut::Frame(frame) => match frame_codes(&frame) {
                Ok(codes) => {
                    if s.frames.is_empty() {
                        s.times.first_frame = s.started.elapsed().saturating_sub(if s.new_voice { s.times.voice } else { Duration::ZERO });
                        // Without `VoiceRead` there was no memory to keep its voice.
                        s.begins();
                    }
                    s.frames.push(frame);
                    s.codes.push(codes);
                }
                Err(e) => s.end = Some(End::Failed(e)),
            },
            // A line that already failed stays failed.
            _ if s.end.is_some() => {}
            StepOut::End if s.frames.is_empty() => s.end = Some(End::Failed("the model ended the line before it spoke; try another seed".into())),
            StepOut::End => s.end = Some(End::Stop),
            StepOut::Cut => s.end = Some(End::Cut),
            StepOut::VoiceRead => {
                s.times.voice = s.started.elapsed();
                s.begins();
                if let (Some(state), true) = (engine.take_voice(id), s.job.keep_voice) {
                    voices.keep(Voice { key: s.job.line.voice, references: s.references.clone(), state, used: Instant::now() });
                }
            }
            StepOut::Fault => s.end = Some(End::Failed("the model's numbers were not finite".into())),
        }
    }
}

/// Hands over the frames that streaming lines are due. For a first sound the engine waits a little.
fn hand_over<E: Engine>(engine: &E, speaking: &mut [Speaking<E>], work: &mpsc::Sender<Work>, first_sound: Duration) -> Result<(), String> {
    let (mut pieces, mut first) = (Vec::new(), false);
    for s in speaking.iter_mut().filter(|s| s.job.stream && !matches!(s.end, Some(End::Failed(_)))) {
        let new = s.codes.len() - s.sounded;
        let wanted = if s.end.is_some() || s.sounded < FIRST_FRAMES { 1 } else { NEXT_FRAMES };
        if new >= wanted {
            first |= s.sounded == 0;
            pieces.push(Piece { line: s.line, to: s.to.clone(), codes: s.codes[s.sounded..].to_vec() });
            let samples: usize = s.codes[s.sounded..].iter().map(|c| engine.samples_of(c)).sum();
            s.sounded = s.codes.len();
            let sound = Duration::from_secs(1) * samples as u32 / SAMPLE_RATE;
            s.played = match &s.job.turn {
                Some(turn) => turn.played(sound),
                None => Some(play_on(s.played, sound)),
            };
        }
    }
    if pieces.is_empty() {
        return Ok(());
    }
    let (done, is_done) = mpsc::channel();
    hand(work, Work::Pieces { pieces, done: first.then_some(done) })?;
    if first {
        // Nothing is ever sent: it ends when the sound was made.
        let _: Result<(), _> = is_done.recv_timeout(first_sound);
    }
    Ok(())
}

fn finish<E: Engine>(engine: &mut E, s: Speaking<E>, work: &mpsc::Sender<Work>) -> Result<(), String> {
    // It has left already, unless it failed here and not in the engine.
    engine.drop_line(s.id);
    let how = match s.end {
        Some(End::Failed(e)) => Ending::Failed(e),
        end => Ending::Done(Box::new(Finished {
            frames: s.frames, ended: matches!(end, Some(End::Stop)), largest_batch: s.largest_batch, times: s.times,
        }), (!s.job.stream).then_some(s.codes)),
    };
    hand(work, Work::End { line: s.line, to: s.to, how })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_that_goes_from_one_number_to_another_is_never_seen_in_both_or_in_none() {
        let (load, over) = (Load::default(), AtomicBool::new(false));
        // Two of twelve waiting lines begin to speak, the last one does, and its client leaves.
        let written = [(0, 12, 0), (2, 10, 0), (0, 1, 0), (1, 0, 0), (0, 0, 1)].map(|(speaking, waiting, left)| Lines { speaking, waiting, left });
        load.now(0, 12, 0);
        let seen = std::thread::scope(|s| {
            s.spawn(|| while !over.load(Ordering::Relaxed) {
                written.iter().for_each(|l| load.now(l.speaking, l.waiting, l.left));
            });
            let wrong = (0..2_000_000).map(|_| load.lines()).find(|lines| !written.contains(lines));
            over.store(true, Ordering::Relaxed);
            wrong
        });
        assert_eq!(seen, None, "nobody wrote these numbers");
    }

    #[test]
    fn a_use_keeps_a_voice_from_expiring() {
        let long_ago = Instant::now() - Duration::from_secs(120);
        let voice = |key| Voice { key: [key; 32], references: Arc::default(), state: (), used: long_ago };
        let mut voices = Voices(VecDeque::from([voice(1), voice(2)]));
        assert!(voices.get(&[2; 32]).is_some());
        voices.expire(Duration::from_secs(60));
        assert!(voices.has(&[2; 32]) && !voices.has(&[1; 32]), "only the one that was used stays");
    }

    /// Reads voices, and does something when a line is dropped.
    struct Dropping<F: FnMut()>(F);

    impl<F: FnMut()> Engine for Dropping<F> {
        type Voice = ();
        type Id = u64;
        fn admit_voice(&mut self, _: &Prompt) -> Result<u64, BatchError> { unreachable!() }
        fn voice(&mut self, _: u64) -> Result<(), BatchError> { unreachable!() }
        fn admit_new_voice(&mut self, _: &Prompt, _: SamplerParams, _: usize) -> Result<u64, BatchError> { unreachable!() }
        fn take_voice(&mut self, _: u64) -> Option<()> { unreachable!() }
        fn free_slots(&self) -> usize { unreachable!() }
        fn admit(&mut self, _: &(), _: &Prompt, _: SamplerParams, _: usize) -> Result<u64, BatchError> { unreachable!() }
        fn step(&mut self, _: Duration) -> Result<Vec<(u64, StepOut)>, String> { unreachable!() }
        fn rest(&mut self, _: u64, _: bool) { unreachable!() }
        fn drop_line(&mut self, _: u64) { (self.0)() }
    }

    #[test]
    fn a_client_that_leaves_while_the_lines_are_looked_through_loses_no_clip_silently() {
        let places = Arc::new(tokio::sync::Semaphore::new(2));
        let (asks, _engine) = mpsc::channel();
        let job = || {
            let (reply, client) = tokio::sync::mpsc::unbounded_channel();
            let line = Line { text: "Hello.".into(), clips: Default::default(), voice: [0; 32], earlier: Vec::new(), params: SamplerParams::with_seed(0), limit: 1 };
            let place = Arc::new(places.clone().try_acquire_owned().unwrap());
            (Job { line, stream: false, turn: None, sent: Instant::now(), keep_voice: true, _place: place, reply, asks: asks.clone() }, client)
        };
        let ((first, first_client), (second, second_client)) = (job(), job());
        let queue = ClipQueue::default();
        queue.put(1, &first, 0).unwrap();
        // The second has left. While it is dropped, after the first was looked at, the client of the first leaves.
        drop(second_client);
        let mut first_client = Some(first_client);
        let mut engine = Dropping(|| drop(first_client.take()));
        let mut waiting = VecDeque::from([Waiting::new(1, first), Waiting { reading: Some((7, Instant::now())), ..Waiting::new(2, second) }]);
        drop_left(&mut engine, &queue, &mut waiting);
        assert_eq!(waiting.iter().map(|w| w.line).collect::<Vec<_>>(), [1]);
        assert_eq!(queue.lines(), [1], "an answer for its clip still comes");
        // The next look finds that it has left, and no place stays held.
        drop_left(&mut engine, &queue, &mut waiting);
        assert!(waiting.is_empty() && queue.lines().is_empty());
        assert_eq!(places.available_permits(), 2);
    }
}
