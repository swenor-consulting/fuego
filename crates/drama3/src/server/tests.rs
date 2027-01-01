//! The contract of the server over real connections, with a stand-in for the engine. No GPU.
//!
//! A line of the stand-in speaks five frames, or for ever if its text has "long" and the request no limit. The
//! first code of a frame is the voice's number, the second tells the text, and the sound of a frame is these two
//! values. So an answer shows which voice and which text it has.
//!
//! Tests wait for states, and hold a clip, a voice, a step or a sound where the order counts. Where the server goes by
//! the time, its clock stands and the test moves it (`HELD`). The other tests run with the system's clock and the real
//! limits of the server, and `until` ends a test that would hang. No result depends on the machine's speed, unless it
//! stands still for seconds. The two tests with `ignore` are run by others, in a process of their own.

use super::*;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::{Mutex, Weak};

const FRAME: usize = 8;
const EOS: i32 = 7;

#[derive(Default)]
struct Seen { encoded: usize, voices: usize, dropped: usize, most: usize, admitted: Vec<usize>, heard: Vec<usize>, refused: usize, params: Vec<SamplerParams>, earlier: Vec<Vec<i32>>, reading: usize, most_reading: usize, prompts: Vec<Duration>, most_voices: usize, transcripts: Vec<String>, limits: Vec<usize>, first_sounds: Vec<usize>, sounded: Vec<Codes>, hold: Option<usize>, hold_voices: bool, hold_streams: bool, hold_whole: bool, hold_reading: bool,
    /// For every step: the text of each line that has a slot, whether its prompt is read, and whether it makes a frame.
    rounds: Vec<Vec<(i32, bool, bool)>>,
    /// No line makes the frame at which it would be cut.
    hold_cuts: bool,
    /// How many voices had been read when each line got a place.
    voices_at: Vec<usize>,
    /// The text of each line that got a place, and how many had one then.
    entered: Vec<(i32, usize)>,
    /// Clips that the encoder has begun.
    begun: usize,
    /// When lines were admitted, by the clock of the server.
    admitted_at: Vec<Instant>,
    /// The states of voices that were ever given to the server.
    states: Vec<Weak<i32>>,
    /// The most of them that were in memory at once.
    most_states: usize,
    /// The engine makes this many steps in all, and whether it stands at the next one now.
    stop_at: Option<usize>, stands: bool,
    /// The voices in the order in which they were read.
    new_voices: Vec<i32> }

struct Talker { id: u64, voice: i32, text: i32, kind: i32, limit: usize, made: usize, long: bool, odd: Option<&'static str>, reading: usize, new_voice: bool, keeps: bool, since: usize, rests: bool, voice_waits: bool }

/// A voice is read in one step, unless a test holds it.
struct Fake { slots: usize, next: u64, lines: Vec<Talker>, seen: Arc<Mutex<Seen>>, steps: usize, voices: Vec<HalfRead>, kept: Vec<(u64, i32)> }

/// A voice that has a slot until it is dropped.
struct HalfRead { id: u64, voice: i32, read: bool, waits: bool }

/// A step takes this long, so that lines do not grow much while a test looks. No result depends on it.
const STEP: Duration = Duration::from_millis(2);

/// Samples of a frame whose text has "big", more than the system keeps for a connection.
const BIG_FRAME: usize = 400_000;

/// Rows of the stand-in's tokenizer are bytes.
fn text_of(rows: &[Frame]) -> String {
    rows.iter().map(|r| r[0] as u8 as char).collect()
}

fn mark(text: &str) -> i32 {
    text.bytes().map(i32::from).sum::<i32>() % 1000
}

impl Fake {
    fn new(slots: usize, seen: Arc<Mutex<Seen>>) -> Self {
        Fake { slots, next: 0, lines: Vec::new(), seen, steps: 0, voices: Vec::new(), kept: Vec::new() }
    }

    fn state(&self, voice: i32) -> Arc<i32> {
        let state = Arc::new(voice);
        let mut seen = self.seen.lock().unwrap();
        seen.states.push(Arc::downgrade(&state));
        seen.most_states = seen.most_states.max(seen.states.iter().filter(|s| s.strong_count() > 0).count());
        state
    }

    fn saw_voice(&self, prompt: &Prompt) {
        let mut seen = self.seen.lock().unwrap();
        seen.voices += 1;
        seen.transcripts.push(prompt.rows[..prompt.reference_rows].iter().filter(|r| r[0] < 256).map(|r| r[0] as u8 as char).collect());
        seen.most_voices = seen.most_voices.max(self.voices.len() + self.lines.iter().filter(|l| l.new_voice).map(|l| l.voice).collect::<std::collections::BTreeSet<_>>().len());
    }
}

impl Engine for Fake {
    type Voice = Arc<i32>;
    type Id = u64;

    fn admit_voice(&mut self, prompt: &Prompt) -> Result<u64, BatchError> {
        assert!(self.free_slots() > 0);
        self.next += 1;
        let voice = prompt.rows[..prompt.reference_rows].iter().map(|r| r[1]).max().unwrap();
        self.voices.push(HalfRead { id: self.next, voice, read: false, waits: false });
        self.saw_voice(prompt);
        Ok(self.next)
    }

    fn admit_new_voice(&mut self, prompt: &Prompt, params: SamplerParams, limit: usize) -> Result<u64, BatchError> {
        let voice = prompt.rows[..prompt.reference_rows].iter().map(|r| r[1]).max().unwrap();
        let id = self.admit(&Arc::new(voice), prompt, params, limit)?;
        // One that came before the same step reads it for both.
        let shared = self.lines.iter().any(|l| l.id != id && l.voice == voice && l.since == self.steps && l.new_voice);
        self.lines.last_mut().unwrap().new_voice = true;
        if !shared {
            self.saw_voice(prompt);
        }
        Ok(id)
    }

    fn take_voice(&mut self, id: u64) -> Option<Arc<i32>> {
        let at = self.kept.iter().position(|k| k.0 == id)?;
        let voice = self.kept.remove(at).1;
        Some(self.state(voice))
    }

    fn voice(&mut self, id: u64) -> Result<Arc<i32>, BatchError> {
        let v = self.voices.iter().find(|v| v.id == id).expect("a voice that has a slot");
        assert!(v.read, "half read");
        if v.voice == 77 {
            return Err(BatchError::Capacity("no memory to keep it".into()));
        }
        Ok(self.state(v.voice))
    }

    fn free_slots(&self) -> usize {
        self.slots - self.lines.len() - self.voices.len()
    }

    fn admit(&mut self, voice: &Arc<i32>, prompt: &Prompt, params: SamplerParams, limit: usize) -> Result<u64, BatchError> {
        let all = text_of(&prompt.rows[prompt.reference_rows..]);
        // A redo hears the earlier take first; its own text is the last.
        {
            let mut seen = self.seen.lock().unwrap();
            seen.heard.push(all.matches("<|im_start|>user").count() - 1);
            seen.params.push(params);
            seen.limits.push(limit);
            seen.earlier = prompt.rows[prompt.reference_rows..].iter().filter(|r| r[0] >= 1000).map(|r| r[1..].to_vec()).collect();
        }
        let text = all.rsplit("<|speaker:0|> ").next().unwrap().split("<|im_end|>").next().unwrap();
        let odd = ["bad-code", "high-code", "fault", "broken", "mute", "panic", "no-room", "wrong", "lost", "no-start"].into_iter().find(|w| text.contains(w));
        match odd {
            Some("no-room") if self.seen.lock().unwrap().admitted.len() < 2 => {
                self.seen.lock().unwrap().refused += 1;
                return Err(BatchError::Capacity("no memory".into()));
            }
            Some("wrong") => return Err(BatchError::Caller("not this one".into())),
            Some("lost") => return Err(BatchError::Engine("CUDA error 999".into())),
            _ => {}
        }
        assert!(self.free_slots() > 0);
        self.next += 1;
        self.lines.push(Talker { id: self.next, voice: **voice, text: mark(text), kind: ["big", "deaf", "crash"].iter().position(|w| text.contains(w)).map_or(0, |at| at as i32 + 1), limit, made: 0, long: text.contains("long"), odd, reading: 3, new_voice: false, keeps: false, since: self.steps, rests: false, voice_waits: false });
        let mut seen = self.seen.lock().unwrap();
        seen.most = seen.most.max(self.lines.len());
        seen.admitted.push(self.steps);
        let read = seen.states.len();
        seen.voices_at.push(read);
        seen.entered.push((mark(text), self.lines.len()));
        seen.admitted_at.push(Instant::now());
        Ok(self.next)
    }

    fn step(&mut self, prompts: Duration) -> Result<Vec<(u64, StepOut)>, String> {
        std::thread::sleep(STEP);
        let (hold_voices, hold_cuts) = loop {
            {
                let mut seen = self.seen.lock().unwrap();
                seen.stands = seen.stop_at.is_some_and(|n| seen.prompts.len() >= n);
                if !seen.stands {
                    seen.prompts.push(prompts);
                    break (seen.hold_voices, seen.hold_cuts);
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        self.steps += 1;
        let mut out = Vec::new();
        for v in self.voices.iter_mut().filter(|v| !hold_voices && !v.waits) {
            if !std::mem::replace(&mut v.read, true) { self.seen.lock().unwrap().new_voices.push(v.voice) }
            out.push((v.id, if v.voice == 66 { StepOut::Fault } else { StepOut::VoiceRead }));
        }
        self.voices.retain(|v| v.voice != 66 || !v.read);
        // As in the engine, a prompt takes some steps, in which its line gives nothing.
        self.kept.clear();
        let mut read = None;
        self.seen.lock().unwrap().rounds.push(self.lines.iter().map(|l| (l.text, !l.new_voice && l.reading == 0, !l.rests)).collect());
        for l in &mut self.lines {
            if l.new_voice {
                // One voice in a step, for all who share it.
                if !hold_voices && !l.voice_waits && *read.get_or_insert(l.voice) == l.voice {
                    l.new_voice = false;
                    let mut seen = self.seen.lock().unwrap();
                    if seen.new_voices.last() != Some(&l.voice) { seen.new_voices.push(l.voice) }
                    drop(seen);
                    // For voice 77 the engine has no memory to keep it.
                    l.keeps = !matches!(l.voice, 66 | 77);
                    if l.voice == 66 { out.push((l.id, StepOut::Fault)) }
                }
                continue;
            }
            if l.reading > 0 {
                l.reading -= 1;
                continue;
            }
            if l.rests || hold_cuts && l.made + 1 == l.limit {
                continue;
            }
            // As in the engine, the voice comes with the first draw, if that is good.
            if std::mem::take(&mut l.keeps) && l.odd != Some("no-start") {
                self.kept.push((l.id, l.voice));
                out.push((l.id, StepOut::VoiceRead));
            }
            match l.odd {
                Some("broken") => return Err("CUDA error 999".into()),
                Some("panic") => panic!("planted"),
                Some("no-start") => out.push((l.id, StepOut::Fault)),
                Some("fault") if l.made == 2 => out.push((l.id, StepOut::Fault)),
                Some("mute") => out.push((l.id, StepOut::End)),
                _ if l.made == 5 && !l.long => out.push((l.id, StepOut::End)),
                odd => {
                    l.made += 1;
                    let mut frame = [0; NUM_CODEBOOKS + 1];
                    (frame[0], frame[1], frame[2], frame[3], frame[4]) = (EOS + 1, l.voice, l.text, l.kind, l.made as i32 % 1000);
                    if odd == Some("bad-code") && l.made == 3 {
                        frame[2] = 4096;
                    }
                    if odd == Some("high-code") && l.made == 3 {
                        frame[1 + 6] = 1706;
                    }
                    out.push((l.id, StepOut::Frame(frame)));
                    if l.made == l.limit && l.limit != MAX_NEW_FRAMES {
                        out.push((l.id, StepOut::Cut));
                    }
                }
            }
        }
        self.lines.retain(|l| !out.iter().any(|(id, o)| *id == l.id && !matches!(o, StepOut::Frame(_) | StepOut::VoiceRead)));
        Ok(out)
    }

    fn samples_of(&self, frame: &Codes) -> usize {
        if frame[2] == 1 { BIG_FRAME } else { FRAME }
    }

    fn rest(&mut self, id: u64, rests: bool) {
        self.lines.iter_mut().filter(|l| l.id == id).for_each(|l| l.rests = rests);
    }

    fn hold_voice(&mut self, id: u64, waits: bool) {
        self.lines.iter_mut().filter(|l| l.id == id).for_each(|l| l.voice_waits = waits);
        self.voices.iter_mut().filter(|v| v.id == id).for_each(|v| v.waits = waits);
    }

    fn drop_line(&mut self, id: u64) {
        let before = self.lines.len();
        self.lines.retain(|l| l.id != id);
        self.voices.retain(|v| v.id != id);
        self.seen.lock().unwrap().dropped += before - self.lines.len();
    }
}

/// Reads clips on a thread of its own, as the real one does, and gives an error for a clip of level 0.55. No clip is
/// ready beyond the number in `hold`.
struct FakeClips(mpsc::Sender<(ClipSamples, Box<dyn FnOnce(Result<Vec<Codes>, String>) + Send>)>);

impl FakeClips {
    fn new(seen: Arc<Mutex<Seen>>) -> Self {
        let (to, clips) = mpsc::channel::<(ClipSamples, Box<dyn FnOnce(Result<Vec<Codes>, String>) + Send>)>();
        std::thread::spawn(move || for (samples, done) in clips {
            seen.lock().unwrap().begun += 1;
            while { let seen = seen.lock().unwrap(); seen.hold.is_some_and(|n| seen.encoded >= n) } {
                std::thread::sleep(Duration::from_millis(1));
            }
            seen.lock().unwrap().encoded += 1;
            // The clip's level is its voice.
            let voice = (samples[samples.len() / 2] * 100.0).round() as u16;
            assert!(voice != 56, "planted");
            done(if voice == 55 { Err("not this clip".into()) } else { Ok(vec![[voice; NUM_CODEBOOKS]; samples.len().div_ceil(fuego_drama3::codec::FRAME_SAMPLES)]) });
        });
        Self(to)
    }
}

impl Clips for FakeClips {
    fn encode(&self, samples: ClipSamples, done: impl FnOnce(Result<Vec<Codes>, String>) + Send + 'static) -> Result<(), String> {
        self.0.send((samples, Box::new(done))).map_err(|_| "ended".into())
    }
}

/// Takes `time` for each call. Fails for the text "deaf" and panics for "crash".
struct FakeDecoder { time: Duration, calls: Arc<Mutex<Vec<usize>>>, seen: Arc<Mutex<Seen>> }

impl FakeDecoder {
    fn sound(&self, frames: &[Codes]) -> Result<Vec<f32>, String> {
        assert!(!frames.is_empty());
        self.seen.lock().unwrap().sounded.extend(frames);
        match frames[0][2] {
            2 => return Err("no sound".into()),
            3 => panic!("planted"),
            _ => {}
        }
        // The codes of a clip, which the warm-up takes, are all the same and no kind of line.
        Ok(frames.iter().flat_map(|f| (0..if f[2] == 1 && f[3] != f[4] { BIG_FRAME } else { FRAME }).map(|i| f[i % 2] as f32 / 32767.0)).collect())
    }
}

impl Decoder for FakeDecoder {
    type Stream = usize;

    fn decode(&mut self, frames: &[Codes], between: &mut dyn FnMut(&mut Self)) -> Result<Vec<f32>, String> {
        for _ in 0..10 {
            std::thread::sleep(self.time / 10);
            between(self);
        }
        while self.seen.lock().unwrap().hold_whole {
            std::thread::sleep(Duration::from_millis(1));
            between(self);
        }
        self.calls.lock().unwrap().push(0);
        self.sound(frames)
    }

    fn decode_next(&mut self, lines: &mut [(&mut usize, &[Codes])]) -> Result<Vec<Vec<f32>>, String> {
        while self.seen.lock().unwrap().hold_streams {
            std::thread::sleep(Duration::from_millis(1));
        }
        let steps = self.seen.lock().unwrap().prompts.len();
        std::thread::sleep(self.time);
        self.calls.lock().unwrap().push(lines.len());
        if lines.iter().any(|l| *l.0 == 0) {
            let mut seen = self.seen.lock().unwrap();
            let beside = seen.prompts.len() - steps;
            seen.first_sounds.push(beside);
        }
        assert!(lines.iter().all(|l| l.1.len() == lines[0].1.len()), "one call takes the same number of frames of all lines");
        lines.iter_mut().map(|(done, frames)| {
            // A frame has its number in the line. The codes of a clip, which the warm-up takes, are all the same.
            for f in frames.iter().filter(|f| f.iter().any(|c| *c != f[0])) {
                **done += 1;
                assert_eq!(f[3] as usize, **done % 1000, "a stream goes on where it was");
            }
            self.sound(frames)
        }).collect()
    }
}

/// The server ends when `_end` is dropped.
struct Host { at: SocketAddr, seen: Arc<Mutex<Seen>>, runtime: tokio::runtime::Handle, _end: mpsc::Sender<()> }

impl Host {
    /// Keeps the clips from getting ready until a test has seen what comes before, however long that takes.
    fn hold_clips(&self, hold: bool) {
        let mut seen = self.seen.lock().unwrap();
        seen.hold = hold.then_some(seen.encoded);
    }

    /// Lets one more of the clips that are held get ready, and waits for it.
    fn let_one_clip_through(&self) {
        let one = {
            let mut seen = self.seen.lock().unwrap();
            let one = seen.hold.expect("clips are held") + 1;
            seen.hold = Some(one);
            one
        };
        until("the clip is ready", || self.seen.lock().unwrap().encoded == one);
    }

    /// The voices that are being read stay half read, while the engine goes on.
    /// This many more clips are read, and then none until `hold_clips(false)`.
    fn let_clips_through(&self, n: usize) {
        let mut seen = self.seen.lock().unwrap();
        seen.hold = Some(seen.encoded + n);
    }

    fn hold_voices(&self, hold: bool) {
        self.seen.lock().unwrap().hold_voices = hold;
    }

    /// The engine makes this many more steps and then stands in the next one.
    fn let_steps(&self, n: usize) {
        let mut seen = self.seen.lock().unwrap();
        (seen.stop_at, seen.stands) = (Some(seen.prompts.len() + n), false);
    }

    /// Lines with a limit speak up to the frame before it and then wait.
    fn hold_cuts(&self, hold: bool) {
        self.seen.lock().unwrap().hold_cuts = hold;
    }

    fn until_the_engine_stands(&self) {
        until("the engine stands", || self.seen.lock().unwrap().stands);
    }

    fn let_all_steps(&self) {
        self.seen.lock().unwrap().stop_at = None;
    }

    /// Lets so many requests be answered, for tests in which nothing may be known of the engine.
    fn some_health(&self, n: u32) {
        (0..n).for_each(|_| drop(health(self)));
    }

    /// Steps in which a fault would show.
    fn some_steps(&self) {
        let from = steps(self);
        until("some steps", || steps(self) > from + 5);
    }

    /// The time of the server.
    fn now(&self) -> Instant {
        let _clock = self.runtime.enter();
        Instant::now()
    }

    /// Moves the held clock, until the connections have seen it. The engine sees it when it looks next.
    fn passes(&self, time: Duration) {
        self.runtime.block_on(self.runtime.spawn(tokio::time::advance(time))).unwrap();
        self.has_seen_all();
    }

    /// With a held clock one thread serves all connections, in the order in which something comes. So it has seen all
    /// that came before a request that it has answered.
    fn has_seen_all(&self) {
        health(self);
    }

    /// Every connection and every line of a scene has a task of its own, which gives up what it holds when it ends, so
    /// that nobody waits for its lines any more. One task is that of the server.
    fn until_all_clients_have_left(&self) {
        until("no connection and no line of a scene is left", || self.runtime.metrics().num_alive_tasks() == 1);
    }
}

/// The tokenizer does not get done with a text that has "slow" while `hold_reading` is set.
fn context(seen: &Arc<Mutex<Seen>>) -> Context {
    let seen = seen.clone();
    let encode = move |s: &str| {
        if s.contains("slow") {
            {
                let mut seen = seen.lock().unwrap();
                seen.reading += 1;
                seen.most_reading = seen.most_reading.max(seen.reading);
            }
            while seen.lock().unwrap().hold_reading {
                std::thread::sleep(Duration::from_millis(1));
            }
            seen.lock().unwrap().reading -= 1;
        }
        Ok(s.bytes().map(u32::from).collect())
    };
    Context { semantic_begin: 1000, max_seq: 3000, encode: Box::new(encode), samples: Box::new(|clip| ClipMode::Exact.samples(clip)), frames: Box::new(|clip| ClipMode::Exact.frames(clip)), clip_codes: None, prompt_products: None }
}

/// For a wait that must end by a state, not by itself.
const FOR_EVER: Duration = Duration::from_secs(24 * 60 * 60);

/// How long the server keeps a voice.
const KEEP: Duration = Duration::from_secs(VOICE_MINUTES as u64 * 60);

/// What a test may change: the waits of the engine, how long a sound takes, whether the clock stands, and the lines beside a stream.
struct Times { waits: Waits, sound: Duration, held: bool, beside_streams: Option<usize> }

/// Most tests are about other things, and who listens in them has next to nothing in advance. So voices for somebody new need
/// no more of it than others, except with `LISTENS`.
const WAITS: Waits = Waits { spared: Duration::ZERO, per_step: Duration::MAX, ..worker::WAITS };

const USUAL: Times = Times { waits: WAITS, sound: Duration::ZERO, held: false, beside_streams: None };

/// The clock of the server stands until the test moves it with `passes`. Its limits are the real ones.
const HELD: Times = Times { waits: Waits { ask: ask_by_the_clock, ..WAITS }, held: true, ..USUAL };

/// The same with all limits as they are.
const LISTENS: Times = Times { waits: Waits { ask: ask_by_the_clock, ..worker::WAITS }, ..HELD };

/// The wait for the clips of others has no end of its own here. So a line that starts while clips are held did not
/// wait for them, however slow the machine is, and one that waits wrongly never starts.
const GATHERS: Times = Times { waits: Waits { gather: FOR_EVER, ..WAITS }, ..USUAL };

/// Waits until the server's clock shows the end.
fn ask_by_the_clock(asks: &mpsc::Receiver<Ask>, end: Instant) -> Result<Ask, mpsc::RecvTimeoutError> {
    loop {
        match asks.recv_timeout(Duration::from_millis(1)) {
            Err(mpsc::RecvTimeoutError::Timeout) if Instant::now() < end => {}
            ask => return ask,
        }
    }
}

fn host_timed(slots: usize, queue: usize, times: Times) -> Host {
    host_of(slots, queue, times, |_| ())
}

fn host_of(slots: usize, queue: usize, times: Times, change: impl FnOnce(&mut Context)) -> Host {
    // Only a runtime of one thread can hold its clock.
    let mut runtime = if times.held { tokio::runtime::Builder::new_current_thread() } else { tokio::runtime::Builder::new_multi_thread() };
    let runtime = runtime.worker_threads(2).enable_all().start_paused(times.held).build().unwrap();
    let listener = runtime.block_on(Connections::bind("127.0.0.1:0", IDLE)).unwrap();
    let (at, seen, handle) = (listener.address().unwrap(), Arc::new(Mutex::new(Seen::default())), runtime.handle().clone());
    let engine = Fake::new(slots, seen.clone());
    let (clips, decoder) = (FakeClips::new(seen.clone()), FakeDecoder { time: times.sound, calls: Arc::default(), seen: seen.clone() });
    let mut cx = context(&seen);
    change(&mut cx);
    let setup = Setup { slots, beside_streams: times.beside_streams, queue, keep_voices: KEEP, waits: times.waits };
    let (end, ended) = mpsc::channel::<()>();
    std::thread::spawn(move || runtime.block_on(async {
        // While work like this goes on, tokio does not move a held clock by itself.
        let ended = tokio::task::spawn_blocking(move || { let _ = ended.recv(); });
        tokio::spawn(run(listener, setup, cx, move |_| Ok((engine, clips, decoder))));
        let _ = ended.await;
    }));
    Host { at, seen, runtime: handle, _end: end }
}

fn host_with(slots: usize, queue: usize) -> Host {
    host_timed(slots, queue, USUAL)
}

fn host() -> Host {
    host_with(4, 4)
}

struct Answer { status: u16, head: String, body: Vec<u8>, whole: bool }

impl Answer {
    fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|_| panic!("no JSON: {}", String::from_utf8_lossy(&self.body)))
    }

    fn code(&self) -> String {
        self.json()["error"]["code"].as_str().unwrap().into()
    }

    fn message(&self) -> String {
        self.json()["error"]["message"].as_str().unwrap().into()
    }

    fn header(&self, name: &str) -> Option<&str> {
        self.head.lines().find_map(|l| l.split_once(": ").filter(|(n, _)| n.eq_ignore_ascii_case(name)).map(|x| x.1))
    }

    fn samples(&self) -> Vec<i16> {
        let pcm = if self.body.starts_with(b"RIFF") { &self.body[44..] } else { &self.body[..] };
        pcm.chunks(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect()
    }

    /// (voice, text) of a line of `frames` frames, if all of the sound is from the same.
    fn spoken(&self, frames: usize) -> (i16, i16) {
        assert_eq!(self.status, 200, "{}", String::from_utf8_lossy(&self.body));
        let s = self.samples();
        assert_eq!(s.len(), frames * FRAME);
        assert!(s.chunks(2).all(|p| p == &s[..2]), "mixed sound");
        (s[0], s[1])
    }
}

fn open(at: SocketAddr, kind: &str, body: &[u8]) -> TcpStream {
    open_at(at, "/v1/audio/speech", kind, body)
}

fn open_at(at: SocketAddr, path: &str, kind: &str, body: &[u8]) -> TcpStream {
    ask(TcpStream::connect(at).unwrap(), path, kind, body)
}

fn ask(mut tcp: TcpStream, path: &str, kind: &str, body: &[u8]) -> TcpStream {
    tcp.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    write!(tcp, "POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\r\n", body.len()).unwrap();
    tcp.write_all(body).expect("the server reads all, also of what it refuses");
    tcp
}

fn read(mut tcp: TcpStream) -> Answer {
    let mut all = Vec::new();
    let _ = tcp.read_to_end(&mut all);
    let split = all.windows(4).position(|w| w == b"\r\n\r\n").expect("no answer");
    let head = String::from_utf8(all[..split].to_vec()).unwrap();
    let mut rest = &all[split + 4..];
    let (mut body, mut whole) = (rest.to_vec(), true);
    if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        (body, whole) = (Vec::new(), false);
        while let Some(end) = rest.windows(2).position(|w| w == b"\r\n") {
            let n = usize::from_str_radix(std::str::from_utf8(&rest[..end]).unwrap(), 16).unwrap();
            if n == 0 {
                whole = true;
                break;
            }
            body.extend(&rest[end + 2..end + 2 + n]);
            rest = &rest[end + 4 + n..];
        }
    }
    Answer { status: head[9..12].parse().unwrap(), head, body, whole }
}

fn post(h: &Host, body: serde_json::Value) -> Answer {
    read(open(h.at, "application/json", body.to_string().as_bytes()))
}

/// Opens a stream that has a place, and reads the head of its answer. The place of the answer before is free only a
/// moment after that has come, and until then the server refuses the next.
fn stream(h: &Host, body: &serde_json::Value) -> TcpStream {
    let t = std::time::Instant::now();
    loop {
        let mut tcp = open(h.at, "application/json", body.to_string().as_bytes());
        let head = read_head(&mut tcp);
        if head.starts_with("HTTP/1.1 200") {
            return tcp;
        }
        assert!(head.starts_with("HTTP/1.1 503") && t.elapsed() < Duration::from_secs(60), "{head}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn health(h: &Host) -> Answer {
    let mut tcp = TcpStream::connect(h.at).unwrap();
    write!(tcp, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
    read(tcp)
}

/// Lines that speak and that wait.
fn counts(h: &Host) -> (u64, u64) {
    let now = health(h).json();
    (now["speaking"].as_u64().unwrap(), now["waiting"].as_u64().unwrap())
}

/// Waits for a state. The time only ends a test that would hang; it is no limit for the server.
fn until(what: &str, test: impl Fn() -> bool) {
    let t = std::time::Instant::now();
    while !test() {
        assert!(t.elapsed() < Duration::from_secs(60), "{what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// A clip of a constant level, which is its voice for the stand-in.
fn clip_at(voice: u16, seconds: f64, rate: u32) -> Vec<u8> {
    wav_pcm16(&vec![voice as f32 / 100.0; (seconds * rate as f64) as usize], rate)
}

fn reference(bytes: &[u8]) -> serde_json::Value {
    json!({"data": base64::encode(bytes), "media_type": "audio/wav", "text": "The words."})
}

fn line(text: &str, voice: u16) -> serde_json::Value {
    json!({"input": text, "references": [reference(&clip_at(voice, 0.5, 44_100))], "seed": 5})
}

fn with(mut body: serde_json::Value, more: serde_json::Value) -> serde_json::Value {
    body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    body
}

#[test]
fn a_line_comes_back_as_wav_pcm_or_stream() {
    let h = host();
    let wav = post(&h, line("Hello.", 20));
    assert_eq!(wav.spoken(5), (20, mark("Hello.") as i16));
    assert_eq!((wav.header("content-type"), wav.header("x-fuego-seed")), (Some("audio/wav"), Some("5")));
    assert_eq!(u32::from_le_bytes(wav.body[40..44].try_into().unwrap()) as usize, 5 * FRAME * 2, "the end marker makes no sound");
    let pcm = post(&h, with(line("Hello.", 20), json!({"response_format": "pcm"})));
    let stream = post(&h, with(line("Hello.", 20), json!({"response_format": "pcm", "stream": true})));
    assert!(stream.whole && stream.head.contains("chunked"));
    assert_eq!(stream.header("content-type"), Some("audio/pcm"));
    assert_eq!((pcm.samples(), stream.samples()), (wav.samples(), wav.samples()));
    // Neither clip nor seed is needed; the seed used is named.
    let bare = post(&h, json!({"input": "Hello.", "model": "drama-3", "voice": "default"}));
    assert_eq!(bare.spoken(5).0, 0);
    assert!(bare.header("x-fuego-seed").unwrap().parse::<u64>().is_ok());
}

/// Review focus 1.
#[test]
fn a_line_at_its_limit_is_reported_as_cut() {
    let h = host();
    let cut = post(&h, with(line("A long one", 20), json!({"max_new_tokens": 7})));
    assert_eq!((cut.status, cut.code().as_str()), (422, "cut"));
    assert!(cut.message().contains("7 frames"));
    let cut = post(&h, with(line("A long one", 20), json!({"max_new_tokens": 7, "stream": true, "response_format": "pcm"})));
    assert_eq!((cut.status, cut.whole, cut.samples().len()), (200, false, 7 * FRAME), "all sound, but no end of the body");
    assert_eq!(post(&h, with(line("Short", 20), json!({"max_new_tokens": 6}))).status, 200);
    for limit in [0u64, 2049, 1 << 40] {
        assert_eq!(post(&h, with(line("Short", 20), json!({"max_new_tokens": limit}))).status, 400);
    }
}

/// Review focus 2.
#[test]
fn clips_work_or_are_refused_with_the_reason() {
    let h = host();
    let send = |r: serde_json::Value| post(&h, json!({"input": "Hello.", "references": [r]}));
    let stereo = |rate: u32| {
        let mut w = clip_at(20, 0.4, rate);
        w[22] = 2;
        w[32] = 4;
        w
    };
    for good in [clip_at(20, 0.2, 44_100), clip_at(20, 30.0, 16_000), clip_at(20, 0.5, 22_050), stereo(48_000)] {
        assert_eq!(send(reference(&good)).spoken(5).0, 20);
    }
    let good = clip_at(20, 0.2, 44_100);
    for (bytes, reason) in [
        (clip_at(0, 1.0, 44_100), "silent"), (clip_at(20, 30.1, 16_000), "30 s"), (Vec::new(), "empty"), (b"ID3 not a wav".to_vec(), "not a WAV"),
        (good[..good.len() - 4].to_vec(), "truncated"), (clip_at(20, 0.5, 4_000), "sample rate"),
    ] {
        let a = send(reference(&bytes));
        assert_eq!(a.status, 400, "{reason}");
        assert!(a.message().contains(reason) && a.message().starts_with("references.0"), "{}", a.message());
    }
    let data = base64::encode(&good);
    let unpadded = base64::encode(&good[..good.len() - 1]).trim_end_matches('=').to_string();
    let loose_bits = format!("{}B==", &data[..data.len() - 3]);
    for bad in [data[1..].to_string(), data.replace('A', "-"), format!("{data}\n   "), format!("data:audio/wav;base64,{data}"), unpadded, loose_bits] {
        let a = send(json!({"data": bad, "text": "x"}));
        assert_eq!(a.status, 400);
        assert!(a.message().contains("not base64"), "{}", a.message());
    }
    assert_eq!(h.seen.lock().unwrap().encoded, 4, "only good clips get to the codec");
}

#[test]
fn too_much_is_refused_before_it_is_decoded() {
    let h = host();
    let big = "A".repeat((request::MAX_CLIP_BYTES + 3) / 3 * 4 + 4);
    let a = post(&h, json!({"input": "Hello.", "references": [{"data": big, "text": "x"}]}));
    assert_eq!((a.status, a.code().as_str()), (413, "clip_too_large"));
    let r = reference(&clip_at(20, 0.1, 44_100));
    assert_eq!(post(&h, json!({"input": "Hello.", "references": [r, r, r, r]})).status, 200);
    let a = post(&h, json!({"input": "Hello.", "references": [r, r, r, r, r]}));
    assert!(a.status == 400 && a.message().contains("at most 4"));
    // By its length alone: the body never comes.
    let mut tcp = TcpStream::connect(h.at).unwrap();
    write!(tcp, "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n", connection::MAX_BODY_BYTES + 1).unwrap();
    assert!(read_head(&mut tcp).starts_with("HTTP/1.1 413"));
    // Three clips of 30 s and the longest line do not fit 3000 rows.
    let r = reference(&clip_at(20, 30.0, 16_000));
    let a = post(&h, json!({"input": "Hello.", "references": [r, r, r], "max_new_tokens": 2048}));
    assert!(a.status == 400 && a.message().contains("do not fit"), "{}", a.message());
}

/// Review focus 5, and the other texts.
#[test]
fn texts_work_or_are_refused_with_the_reason() {
    let h = host();
    for good in ["Hi 😀!", "7:15, 42 and 3.5", "[laughs]", "<|speaker:0|> Hi"] {
        assert_eq!(post(&h, line(good, 20)).status, 200, "{good}");
    }
    for bad in ["", " \n", "<|speaker:1|> Hi", "<|speaker:16|> Hi", "<|speaker:00|> Hi", "<|speaker|> Hi", "Hi<|im_end|>", "<|speaker:0|> a <|speaker:3|> b"] {
        let a = post(&h, line(bad, 20));
        assert_eq!((a.status, a.code().as_str()), (400, "invalid_request"), "{bad}");
    }
    for text in [json!(null), json!(""), json!("  "), json!("<|speaker:1|> x"), json!("<|voice|>")] {
        let mut r = reference(&clip_at(20, 0.1, 44_100));
        r["text"] = text;
        let a = post(&h, json!({"input": "Hello.", "references": [r]}));
        assert!(a.status == 400 && a.message().contains("references.0"), "{}", a.message());
    }
}

#[test]
fn fields_that_would_be_ignored_are_refused() {
    let h = host();
    for more in [
        json!({"speed": 1.5}), json!({"voice": "alloy"}), json!({"model": "tts-1"}), json!({"instructions": "whisper"}), json!({"language": "English"}),
        json!({"response_format": "mp3"}), json!({"stream": true}), json!({"stream_format": "sse"}), json!({"repetition_penalty": 1.1}),
        json!({"temperature": -1}), json!({"top_p": 0}), json!({"top_p": 1.5}), json!({"top_k": 0}), json!({"seed": -1}), json!({"seed": "x"}),
        json!({"ref_audio": "/etc/passwd"}), json!({"nonsense": 1}),
    ] {
        let a = post(&h, with(line("Hello.", 20), more.clone()));
        assert_eq!((a.status, a.code().as_str()), (400, "invalid_request"), "{more}");
    }
    for source in ["audio_path", "ref_audio", "audio"] {
        let a = post(&h, json!({"input": "Hello.", "references": [{source: "http://localhost/x.wav", "text": "x"}]}));
        assert!(a.status == 400 && a.message().contains("paths and URLs"), "{}", a.message());
    }
    assert_eq!(post(&h, json!({"input": "x", "references": [{"vq_codes": [[1]], "text": "x"}]})).status, 400);
    let neutral = json!({"speed": 1.0, "repetition_penalty": 1.0, "stream_format": "audio", "stream": false, "temperature": 0.7, "top_p": 1, "top_k": 30});
    assert_eq!(post(&h, with(line("Hello.", 20), neutral)).status, 200);
    assert_eq!(read(open(h.at, "text/plain", b"{\"input\":\"Hello.\"}")).status, 415);
    assert_eq!(read(open(h.at, "application/json", b"{\"input\":")).status, 400);
}

/// Review focus 3.
#[test]
fn a_client_that_leaves_frees_its_slot() {
    let h = host_with(2, 2);
    let long = |more| with(with(line("A long one", 20), json!({"response_format": "pcm"})), more).to_string();
    let mut streaming = open(h.at, "application/json", long(json!({"stream": true})).as_bytes());
    let waits_for_all = open(h.at, "application/json", long(json!({"stream": false})).as_bytes());
    streaming.read_exact(&mut [0; 200]).unwrap();
    until("both speak", || h.seen.lock().unwrap().admitted.len() == 2);
    let queued = open(h.at, "application/json", long(json!({"stream": false})).as_bytes());
    until("one waits", || health(&h).json()["waiting"] == 1);
    drop(queued);
    until("the waiting one is gone", || health(&h).json()["waiting"] == 0);
    drop(streaming);
    until("the stream is gone", || h.seen.lock().unwrap().dropped == 1);
    drop(waits_for_all);
    until("the other is gone", || h.seen.lock().unwrap().dropped == 2);
    assert_eq!(h.seen.lock().unwrap().admitted.len(), 2, "the one that left while waiting never started");
    assert_eq!(post(&h, line("Hello.", 30)).spoken(5).0, 30);
}

/// Waits until no line speaks or waits, and gives `left` of the same answer.
fn left_when_idle(h: &Host) -> u64 {
    let left = std::cell::Cell::new(0);
    until("no line speaks or waits", || {
        let now = health(h).json();
        left.set(now["left"].as_u64().unwrap());
        now["speaking"] == 0 && now["waiting"] == 0
    });
    left.get()
}

#[test]
fn a_line_whose_client_leaves_while_it_speaks_is_counted_once() {
    let h = host_with(1, 2);
    let mut long = open(h.at, "application/json", streamed("A long one", 20).to_string().as_bytes());
    long.read_exact(&mut [0; 200]).unwrap();
    let waits = open(h.at, "application/json", line("A long one", 20).to_string().as_bytes());
    until("one speaks and one waits", || counts(&h) == (1, 1));
    drop(waits);
    until("the waiting one is gone", || counts(&h) == (1, 0));
    assert_eq!(health(&h).json()["left"], 0, "it never spoke");
    drop(long);
    assert_eq!(left_when_idle(&h), 1);
    let whole = open(h.at, "application/json", line("A long one", 20).to_string().as_bytes());
    until("it speaks", || counts(&h) == (1, 0));
    drop(whole);
    assert_eq!(left_when_idle(&h), 2);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    assert_eq!(left_when_idle(&h), 2, "each one once");
    until("nothing is left to do", || health(&h).json()["seconds_in_step"].is_null());
}

#[test]
fn a_line_whose_client_leaves_while_its_voice_is_read_ahead_is_not_counted_as_left() {
    let h = host_timed(12, 12, HELD);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    // As many streams as may speak. While the clock stands, they have time to spare.
    let mut streams: Vec<_> = (0..BESIDE_STREAMS).map(|_| open(h.at, "application/json", streamed("A long one", 20).to_string().as_bytes())).collect();
    streams.iter_mut().for_each(|s| s.read_exact(&mut [0; 200]).unwrap());
    h.hold_voices(true);
    let before = h.seen.lock().unwrap().voices;
    let waits = open(h.at, "application/json", line("Hello.", 30).to_string().as_bytes());
    until("its voice is being read", || h.seen.lock().unwrap().voices > before);
    drop(waits);
    until("it is gone", || counts(&h) == (BESIDE_STREAMS as u64, 0));
    assert_eq!(health(&h).json()["left"], 0, "it never spoke");
    drop(streams);
    assert_eq!(left_when_idle(&h), BESIDE_STREAMS as u64);
}

#[test]
fn every_line_of_a_scene_that_speaks_when_its_request_ends_is_counted() {
    let h = host_timed(2, 4, HELD);
    let scene = |lines: &[&str]| with(a_scene(), json!({"lines": lines.iter().map(|l| json!({"character": "Oda", "input": l})).collect::<Vec<_>>()}));
    let left = open_at(h.at, "/v1/experimental/drama3/scenes", "application/json", scene(&["A long one"; 3]).to_string().as_bytes());
    until("two speak and one waits", || counts(&h) == (2, 1));
    // The lines of a scene are given up one after another. No step ends meanwhile, or the third could get a place.
    h.let_steps(0);
    h.until_the_engine_stands();
    drop(left);
    h.until_all_clients_have_left();
    h.let_all_steps();
    assert_eq!(left_when_idle(&h), 2, "the third never spoke");
    // The first error ends the other lines, and the client has its answer.
    assert_eq!(post_scene(&h, &scene(&["A long one", "fault"])).status, 500);
    assert_eq!(left_when_idle(&h), 3, "the one that failed ended by itself");
    // The same if a line is cut. All lines of a scene have the same limit, but a long text leaves less room for frames.
    let room = |text: &str| request::parse_scene(scene(&[text]).to_string().as_bytes(), &context(&Arc::default()), |_| Ok(())).unwrap().0[0].limit;
    let text = format!("A long one{}", "x".repeat(2000));
    let text = format!("{text}{}", "x".repeat(room(&text) - 5));
    assert_eq!(room(&text), 5);
    let cut = post_scene(&h, &scene(&["A long one", &text]));
    assert_eq!((cut.status, cut.code().as_str()), (422, "cut"));
    assert!(cut.message().starts_with("lines.1: "), "{}", cut.message());
    assert_eq!(left_when_idle(&h), 4, "the one that was cut ended by itself");
}

#[test]
fn a_line_that_ends_by_itself_is_not_counted_as_left() {
    let h = host();
    for text in ["Hello.", "fault", "bad-code", "mute", "no-start", "wrong", "deaf", "deaf long"] {
        for body in [line(text, 20), streamed(text, 20)] {
            if text != "deaf long" || body.get("stream").is_some() {
                post(&h, body);
                assert_eq!(left_when_idle(&h), 0, "{text}");
            }
        }
    }
    for body in [line("A long one", 20), streamed("A long one", 20)] {
        let cut = post(&h, with(body, json!({"max_new_tokens": 9})));
        assert!(cut.status == 422 || !cut.whole);
        assert_eq!(left_when_idle(&h), 0, "cut");
    }
}

#[test]
fn a_line_whose_sound_cannot_be_made_is_not_counted_as_left() {
    let h = host_timed(4, 4, Times { waits: Waits { first_sound: Duration::ZERO, ..WAITS }, ..USUAL });
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    // With a saved voice: three steps for the prompt and one frame. While the engine makes the next one, the sound of the
    // first fails, and the request ends with that error.
    h.seen.lock().unwrap().hold_streams = true;
    h.let_steps(4);
    let fails = open(h.at, "application/json", streamed("deaf long", 20).to_string().as_bytes());
    h.until_the_engine_stands();
    h.seen.lock().unwrap().hold_streams = false;
    assert_eq!(read(fails).status, 500);
    assert_eq!(counts(&h), (1, 0));
    h.let_all_steps();
    assert_eq!(left_when_idle(&h), 0, "its client did not leave");
}

#[test]
fn a_line_whose_client_leaves_after_its_last_code_is_not_counted_as_left() {
    let h = host_timed(4, 4, HELD);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    // With a saved voice: three steps for the prompt, five frames, and then the end marker or, at a limit, nothing more.
    for (steps_before, body) in [(8, line("Hello.", 20)), (7, with(line("A long one", 20), json!({"max_new_tokens": 5})))] {
        h.let_steps(steps_before);
        let leaves = open(h.at, "application/json", body.to_string().as_bytes());
        h.until_the_engine_stands();
        assert_eq!(counts(&h), (1, 0));
        // It leaves while the engine makes the step that ends the line.
        drop(leaves);
        h.until_all_clients_have_left();
        h.let_all_steps();
        assert_eq!(left_when_idle(&h), 0, "its codes had come to their end");
    }
    // The codes are there, and the sound is still to come.
    for body in [line("Hello.", 20), streamed("Hello.", 20)] {
        let hold = |hold| { let mut seen = h.seen.lock().unwrap(); (seen.hold_whole, seen.hold_streams) = (hold, hold); };
        hold(true);
        let before = starts(&h).len();
        let leaves = open(h.at, "application/json", body.to_string().as_bytes());
        until("only its sound is missing", || starts(&h).len() == before + 1 && counts(&h) == (0, 0));
        drop(leaves);
        h.until_all_clients_have_left();
        hold(false);
        until("nobody makes sound", || health(&h).json()["seconds_in_step"].is_null());
        assert_eq!(left_when_idle(&h), 0, "only sound was missing");
    }
}

/// Review focus 4.
#[test]
fn lines_at_once_keep_their_voice_and_words() {
    let h = host_with(12, 24);
    let answers: Vec<_> = std::thread::scope(|scope| {
        let all: Vec<_> = (0..24u16).map(|i| {
            let h = &h;
            scope.spawn(move || {
                let more = if i % 3 == 0 { json!({"stream": true, "response_format": "pcm"}) } else { json!({}) };
                post(h, with(line(&format!("Line {i}"), 20 + i % 2 * 30), more))
            })
        }).collect();
        all.into_iter().map(|t| t.join().unwrap()).collect()
    });
    for (i, a) in answers.iter().enumerate() {
        assert_eq!(a.spoken(5), (20 + i as i16 % 2 * 30, mark(&format!("Line {i}")) as i16));
    }
    let seen = h.seen.lock().unwrap();
    assert!(seen.most > 1 && seen.most <= 12);
    assert_eq!((seen.encoded, seen.voices), (2, 2), "each voice is read once");
}

#[test]
fn a_full_queue_says_when_to_come_back() {
    let h = host_with(2, 1);
    let long = line("A long one", 20).to_string();
    let open_ones: Vec<_> = (0..3).map(|_| open(h.at, "application/json", long.as_bytes())).collect();
    until("two speak and one waits", || { let s = health(&h).json(); s["speaking"] == 2 && s["waiting"] == 1 });
    let a = post(&h, line("Hello.", 20));
    assert_eq!((a.status, a.code().as_str()), (503, "busy"));
    assert!(a.header("retry-after").unwrap().parse::<u32>().is_ok());
    drop(open_ones);
    until("the server is free again", || post(&h, line("Hello.", 20)).status == 200);
}

#[test]
fn a_new_line_does_not_wait_for_the_others() {
    let h = host();
    // Nobody hears it before it is whole, so new voices need not wait for it either.
    let _long = open(h.at, "application/json", line("A long one", 20).to_string().as_bytes());
    until("the long line speaks", || health(&h).json()["speaking"] == 1);
    assert_eq!(post(&h, line("Hello.", 30)).spoken(5).0, 30);
    until("the long line still speaks", || health(&h).json()["speaking"] == 1);
}

#[test]
fn a_fault_ends_only_its_own_line() {
    let h = host();
    let mut long = open(h.at, "application/json", with(line("A long one", 20), json!({"stream": true, "response_format": "pcm"})).to_string().as_bytes());
    long.read_exact(&mut [0; 200]).unwrap();
    for odd in ["bad-code", "fault", "mute", "wrong"] {
        let a = post(&h, line(odd, 20));
        assert_eq!((a.status, a.code().as_str()), (500, "engine_error"), "{odd}");
        let a = post(&h, with(line(odd, 20), json!({"stream": true, "response_format": "pcm"})));
        assert!(a.status == 500 || !a.whole, "{odd}");
        assert!(a.status == 500 || a.samples().len() == 2 * FRAME, "{odd}: no sound of a bad frame");
    }
    until("the long line still speaks", || health(&h).json()["speaking"] == 1);
    long.read_exact(&mut [0; 200]).unwrap();
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
}

#[test]
fn a_line_that_fails_in_its_first_draw_leaves_no_voice() {
    let h = host();
    let voices = || h.seen.lock().unwrap().voices;
    let a = post(&h, line("no-start", 20));
    assert_eq!((a.status, a.code().as_str(), voices()), (500, "engine_error", 1));
    assert_eq!(post(&h, line("Hello.", 20)).spoken(5).0, 20);
    assert_eq!(voices(), 2, "the next line has to read it again");
    assert_eq!(post(&h, line("Hello.", 20)).spoken(5).0, 20);
    assert_eq!(voices(), 2, "and that one was saved");
}

#[test]
fn a_broken_engine_ends_all_lines_and_health_says_so() {
    for how in ["broken", "panic", "lost"] {
        let h = host();
        assert_eq!((health(&h).status, health(&h).json()["status"].as_str().unwrap()), (200, "ok"));
        let mut long = open(h.at, "application/json", with(line("A long one", 20), json!({"stream": true, "response_format": "pcm"})).to_string().as_bytes());
        long.read_exact(&mut [0; 200]).unwrap();
        assert_eq!(post(&h, line(how, 20)).status, 500);
        let mut rest = Vec::new();
        let _ = long.read_to_end(&mut rest);
        assert!(!rest.ends_with(b"0\r\n\r\n"), "the open stream must not look complete");
        until("health says so", || health(&h).status == 503);
        assert_eq!(post(&h, line("Hello.", 20)).status, 500);
    }
}

fn post_scene(h: &Host, body: &serde_json::Value) -> Answer {
    read(open_at(h.at, "/v1/experimental/drama3/scenes", "application/json", body.to_string().as_bytes()))
}

fn character(name: &str, voice: u16) -> serde_json::Value {
    json!({"name": name, "references": [reference(&clip_at(voice, 0.5, 44_100))]})
}

fn a_scene() -> serde_json::Value {
    json!({
        "characters": [character("Brann", 20), character("Oda", 50)],
        "lines": [{"character": "Brann", "input": "One"}, {"character": "Oda", "input": "Two", "seed": 9}, {"character": "Brann", "input": "Three"}],
    })
}

#[test]
fn a_scene_is_one_file_with_pauses_or_single_lines() {
    let h = host();
    let file = post_scene(&h, &with(a_scene(), json!({"pause_ms": 100})));
    assert_eq!((file.status, file.header("content-type")), (200, Some("audio/wav")));
    assert_eq!(file.header("x-fuego-seed").unwrap().split(',').nth(1), Some("9"));
    let (s, line, pause) = (file.samples(), 5 * FRAME, 4410);
    assert_eq!(s.len(), 3 * line + 2 * pause);
    let want = [(20, "One"), (50, "Two"), (20, "Three")];
    for (i, (voice, text)) in want.into_iter().enumerate() {
        let at = i * (line + pause);
        assert!(s[at..at + line].chunks(2).all(|p| p == [voice, mark(text) as i16]), "line {i}");
        assert!(s[at + line..(at + line + pause).min(s.len())].iter().all(|&x| x == 0));
    }
    let lines = post_scene(&h, &with(a_scene(), json!({"return": "lines"}))).json();
    assert_eq!(lines["lines"].as_array().unwrap().len(), 3);
    for (l, (voice, text)) in lines["lines"].as_array().unwrap().iter().zip(want) {
        let wav = base64::decode(l["audio"].as_str().unwrap()).unwrap();
        assert_eq!(wav[44..48], [voice as i16, mark(text) as i16].map(i16::to_le_bytes).concat()[..]);
        assert_eq!((l["take"]["input"].as_str(), l["take"]["codes"][0].as_array().unwrap().len()), (Some(text), 5));
    }
    assert_eq!(h.seen.lock().unwrap().voices, 2);
}

/// A scene as a stream whose lines are all Oda's, voice 50. The seed of line i is i.
fn scene_stream(texts: &[&str], more: serde_json::Value) -> serde_json::Value {
    let lines: Vec<_> = texts.iter().enumerate().map(|(i, t)| json!({"character": "Oda", "input": t, "seed": i})).collect();
    with(with(a_scene(), json!({"lines": lines, "return": "stream"})), more)
}

fn open_scene(h: &Host, body: &serde_json::Value) -> TcpStream {
    open_at(h.at, "/v1/experimental/drama3/scenes", "application/json", body.to_string().as_bytes())
}

/// What a whole answer said about each of `n` lines: its sound, and what came at its end. The lines have to come in
/// their order, with nothing after the end of one.
fn told(a: &Answer, n: usize) -> Vec<(Vec<u8>, serde_json::Value)> {
    assert_eq!((a.status, a.header("content-type"), a.whole), (200, Some("application/x-ndjson"), true));
    let mut said: Vec<serde_json::Value> = std::str::from_utf8(&a.body).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(said.pop().unwrap(), json!({"done": true}));
    let mut lines = vec![(Vec::new(), serde_json::Value::Null)];
    for one in said {
        assert_eq!(one["line"], lines.len() - 1, "in the order of the scene");
        match one["audio"].as_str() {
            Some(sound) => lines.last_mut().unwrap().0.extend(base64::decode(sound).unwrap()),
            None => {
                lines.last_mut().unwrap().1 = one;
                lines.push(Default::default());
            }
        }
    }
    assert_eq!((lines.pop().unwrap().1, lines.len()), (serde_json::Value::Null, n));
    lines
}

/// The first object of an answer that goes on, after its head.
fn first_said(tcp: &mut TcpStream) -> serde_json::Value {
    assert!(read_head(tcp).starts_with("HTTP/1.1 200"));
    let (mut all, mut byte) = (Vec::new(), [0]);
    while all.last() != Some(&b'}') {
        tcp.read_exact(&mut byte).unwrap();
        all.extend(byte);
    }
    serde_json::from_slice(&all[all.iter().position(|b| *b == b'{').unwrap()..]).unwrap()
}

#[test]
fn a_scene_as_a_stream_has_the_lines_that_the_other_answers_have() {
    let h = host();
    let scene = with(a_scene(), json!({"lines": [
        {"character": "Brann", "input": "One", "seed": 3}, {"character": "Oda", "input": "Two", "seed": 9, "previous_take": {"input": "Two", "codes": vec![vec![1]; 10]}},
        {"character": "Brann", "input": "Three", "seed": 5}]}));
    let whole = post_scene(&h, &with(scene.clone(), json!({"return": "lines"}))).json();
    let stream = post_scene(&h, &with(scene, json!({"return": "stream"})));
    assert_eq!(stream.header("x-fuego-play-after-ms"), Some("250"));
    for (i, (sound, end)) in told(&stream, 3).into_iter().enumerate() {
        let line = &whole["lines"][i];
        assert_eq!(sound, base64::decode(line["audio"].as_str().unwrap()).unwrap()[44..], "line {i}");
        assert!(end["waited_ms"].is_u64());
        assert_eq!(end, json!({"line": i, "seed": line["seed"], "waited_ms": end["waited_ms"], "take": line["take"]}));
    }
    assert_eq!(stream.body.windows(7).filter(|w| w == b"\"audio\"").count(), 3 * 5, "each of the first frames is a piece");
}

#[test]
fn a_streamed_scene_answers_at_once_and_says_at_the_end_how_long_it_waited() {
    let h = host_timed(4, 4, HELD);
    h.hold_clips(true);
    let mut scene = open_scene(&h, &scene_of(&[30], "One"));
    assert!(read_head(&mut scene).starts_with("HTTP/1.1 200"), "the head comes while it waits");
    until("it waits", || counts(&h) == (0, 1));
    h.passes(Duration::from_millis(3000));
    h.hold_clips(false);
    let mut body = String::new();
    scene.read_to_string(&mut body).unwrap();
    assert!(body.contains("\"waited_ms\":3000,") || body.contains("\"waited_ms\":3000}"), "{body}");
}

#[test]
fn a_scene_as_a_stream_begins_while_its_lines_speak_and_holds_back_what_comes_early() {
    let h = host();
    let mut speaks = open_scene(&h, &scene_stream(&["A long one", "A long two"], json!({})));
    let first = first_said(&mut speaks);
    assert!(first["line"] == 0 && first["audio"].is_string());
    until("both speak", || counts(&h) == (2, 0));
    drop(speaks);
    until("both have ended", || counts(&h) == (0, 0));
    // The voice of the first line is not there yet when the others are done.
    h.hold_clips(true);
    let lines = json!([{"character": "Brann", "input": "One"}, {"character": "Oda", "input": "Two"}, {"character": "Oda", "input": "Three"}]);
    let waits = open_scene(&h, &with(scene_stream(&["x"], json!({})), json!({"characters": [character("Brann", 21), character("Oda", 50)], "lines": lines})));
    until("the later lines are made", || {
        let seen = h.seen.lock().unwrap();
        ["Two", "Three"].iter().all(|t| seen.sounded.iter().filter(|c| c[1] == mark(t) as u16).count() == 5)
    });
    h.hold_clips(false);
    let made = told(&read(waits), 3);
    assert!(made.iter().all(|(sound, end)| sound.len() == 5 * FRAME * 2 && end["take"].is_object()));
}

#[test]
fn a_line_of_a_streamed_scene_that_is_cut_or_fails_says_so_in_its_place() {
    // One slot: if the sound of two lines is made in one call, a line that is deaf ends the other too.
    let h = host_with(1, 8);
    let texts = ["One", "A long one", "fault", "wrong", "deaf", "Six"];
    let made = told(&post_scene(&h, &scene_stream(&texts, json!({"max_new_tokens": 7}))), 6);
    let ends: Vec<_> = made.iter().map(|(sound, end)| (sound.len() / 2 / FRAME, end["error"]["code"].as_str(), end["take"].is_object())).collect();
    let bad = made[3].1["error"]["code"].as_str();
    assert_eq!(ends, [(5, None, true), (7, Some("cut"), false), (2, Some("engine_error"), false), (0, bad, false), (0, Some("engine_error"), false), (5, None, true)]);
    assert!(bad.is_some());
    assert!(made.iter().enumerate().all(|(i, (_, end))| end["seed"] == i), "the seed also comes with an error");
}

#[test]
fn a_client_that_leaves_ends_all_lines_of_a_streamed_scene() {
    let h = host_timed(4, 4, HELD);
    let long = scene_stream(&["A long one"; 8], json!({}));
    let mut tcp = open_scene(&h, &long);
    first_said(&mut tcp);
    // No more speak beside a stream, and it takes all places.
    until("four speak", || counts(&h) == (4, 4));
    assert_eq!(post(&h, line("Hello.", 20)).status, 503);
    // The lines are given up one after another. No step ends meanwhile, or another could get a place.
    h.let_steps(0);
    h.until_the_engine_stands();
    drop(tcp);
    h.until_all_clients_have_left();
    h.let_all_steps();
    assert_eq!(left_when_idle(&h), 4, "the other four never spoke");
    until("all eight places are free", || post_scene(&h, &with(long.clone(), json!({"max_new_tokens": 3}))).status == 200);
}

#[test]
fn a_scene_as_a_stream_leaves_few_lines_speaking() {
    let h = host_timed(12, 24, Times { beside_streams: Some(4), ..USUAL });
    let mut scene = open_scene(&h, &scene_stream(&["A long one"; 6], json!({})));
    first_said(&mut scene);
    let whole = open(h.at, "application/json", line("A long one", 20).to_string().as_bytes());
    until("four speak and three wait", || counts(&h) == (4, 3));
    h.some_steps();
    assert_eq!(counts(&h), (4, 3), "and it stays so");
    drop(scene);
    until("the other line speaks", || counts(&h) == (1, 0));
    drop(whole);
}

#[test]
fn a_streamed_scene_that_nobody_reads_does_not_hold_the_engine_and_does_not_look_complete() {
    let h = host_timed(4, 4, HELD);
    let (mut unread, began) = (open_scene(&h, &scene_stream(&["A big one"; 6], json!({}))), h.now());
    until("the scene has begun", || h.seen.lock().unwrap().admitted.len() == 6);
    // The clock stands, so nobody was given up.
    until("all lines are made", || counts(&h) == (0, 0));
    let full = with(a_scene(), json!({"lines": vec![json!({"character": "Oda", "input": "x"}); 3]}));
    assert_eq!(post_scene(&h, &full).status, 503, "what is held back still counts with all six places");
    assert_eq!(post(&h, line("Hello.", 20)).status, 200, "another line speaks meanwhile");
    until("it was given up", || {
        h.passes(Duration::from_secs(1));
        post_scene(&h, &full).status == 200
    });
    assert!(h.now() - began >= IDLE, "given up before its time");
    let mut rest = Vec::new();
    let _ = unread.read_to_end(&mut rest);
    assert!(rest.len() < 6 * 5 * BIG_FRAME * 2, "all of it came, so this test shows nothing");
    assert!(!rest.ends_with(b"0\r\n\r\n") && !rest.windows(6).any(|w| w == b"\"done\""));
}

#[test]
fn a_redo_hears_the_earlier_take_unless_it_is_fresh() {
    let h = host();
    let first = post_scene(&h, &with(a_scene(), json!({"return": "lines"}))).json()["lines"][1].clone();
    let redo = |more: serde_json::Value| {
        let line = with(json!({"character": "Oda", "input": "Two", "previous_take": first["take"]}), more);
        let a = post_scene(&h, &json!({"characters": [character("Oda", 50)], "lines": [line], "return": "lines"})).json();
        assert_eq!(a["lines"].as_array().unwrap().len(), 1);
        *h.seen.lock().unwrap().heard.last().unwrap()
    };
    assert_eq!(redo(json!({})), 1);
    assert_eq!(redo(json!({"fresh": true})), 0);
    assert_eq!(h.seen.lock().unwrap().voices, 2, "a redo uses the saved voice");
}

#[test]
fn scenes_are_checked_whole_before_anything_speaks() {
    let h = host_with(4, 32);
    let characters = |n: usize| (0..n).map(|i| character(&format!("c{i}"), 20)).collect::<Vec<_>>();
    let line = |more: serde_json::Value| json!({"lines": [with(json!({"character": "Oda", "input": "Two"}), more)]});
    let codes = vec![vec![1]; 10];
    for (more, reason) in [
        (json!({"lines": [{"character": "Nobody", "input": "x"}]}), "lines.0.character"), (json!({"lines": []}), "1 to 32"),
        (json!({"lines": vec![json!({"character": "Oda", "input": "x"}); 33]}), "at most 32"), (json!({"characters": []}), "1 to 16"),
        (json!({"characters": characters(17)}), "at most 16"), (json!({"characters": [character("Oda", 20), character("Oda", 50)]}), "twice"),
        (json!({"characters": [{"name": "Oda", "references": []}]}), "needs a clip"),
        (json!({"characters": [{"name": "Oda", "references": [{"data": "AAAA"}]}]}), "characters.0.references.0.text"),
        (json!({"characters": [{"name": "Oda", "references": [{"data": "AAAA", "text": "x"}]}], "lines": [{"character": "Oda", "input": "x"}]}), "characters.0.references.0: "),
        (line(json!({"input": " "})), "lines.0: input"), (line(json!({"input": "<|speaker:1|> x"})), "lines.0: input"),
        (line(json!({"previous_take": {"input": "Two", "codes": [[1]]}})), "earlier_takes.0"),
        (line(json!({"previous_take": {"input": "Two", "codes": vec![vec![4096]; 10]}})), "previous_take.codes"),
        (line(json!({"previous_take": {"input": "", "codes": codes}})), "earlier_takes.0"), (line(json!({"voice": "x"})), "unknown field"),
        (json!({"return": "zip"}), "file, lines or stream"), (json!({"return": "lines", "pause_ms": 1}), "pause_ms"), (json!({"return": "stream", "pause_ms": 1}), "pause_ms"), (json!({"pause_ms": 10_001}), "at most"),
        (json!({"stream": true}), "unknown field"),
    ] {
        let a = post_scene(&h, &with(a_scene(), more));
        assert_eq!(a.status, 400, "{reason}");
        assert!(a.message().contains(reason), "{reason}: {}", a.message());
    }
    assert!(h.seen.lock().unwrap().admitted.is_empty());
}

#[test]
fn a_scene_names_the_first_line_too_long_by_its_text_and_then_the_first_with_its_clips() {
    let (mut cx, resampled) = (context(&Arc::default()), Arc::new(std::sync::atomic::AtomicUsize::new(0)));
    cx.max_seq = 1500;
    cx.samples = Box::new({ let resampled = resampled.clone(); move |clip| { resampled.fetch_add(1, Ordering::Relaxed); ClipMode::Exact.samples(clip) } });
    // The frame limits of lines with texts of so many letters. Both voices have the same rows.
    let limits = |lines: &[(&str, usize)]| {
        let lines: Vec<_> = lines.iter().map(|(who, letters)| json!({"character": who, "input": "x".repeat(*letters)})).collect();
        let body = with(a_scene(), json!({"lines": lines})).to_string();
        request::parse_scene(body.as_bytes(), &cx, |_| Ok(())).map(|(lines, _)| lines.iter().map(|l| l.limit).collect::<Vec<_>>()).map_err(|e| e.message)
    };
    // A row for every letter: this many letters leave room for one frame.
    let most = limits(&[("Brann", 1)]).unwrap()[0];
    assert_eq!(limits(&[("Oda", most), ("Brann", 1)]), Ok(vec![1, most]));
    let before = resampled.load(Ordering::Relaxed);
    // Brann is the first of the characters.
    for (lines, first) in [(vec![("Brann", 1), ("Oda", most + 1), ("Brann", most + 1)], "lines.1: "), (vec![("Brann", most + 1), ("Oda", most + 1)], "lines.0: ")] {
        let e = limits(&lines).unwrap_err();
        assert!(e.starts_with(first) && e.contains("no room for frames"), "{e}");
    }
    // Line 0 is too long only with its clip, and line 1 by its text alone.
    let e = limits(&[("Oda", most + 1), ("Brann", cx.max_seq)]).unwrap_err();
    assert!(e.starts_with("lines.1: ") && e.contains("no room for frames"), "{e}");
    assert!(limits(&[("Brann", 1), ("Oda", most + 1)]).is_err());
    assert_eq!(resampled.load(Ordering::Relaxed), before, "a scene that does not fit costs no resampling");
}

#[test]
fn a_bad_line_of_a_scene_is_named_and_frees_the_rest() {
    let h = host();
    let scene = |second: &str| with(a_scene(), json!({"lines": [{"character": "Oda", "input": "One"}, {"character": "Oda", "input": second}, {"character": "Oda", "input": "Three"}]}));
    let a = post_scene(&h, &with(scene("A long one"), json!({"max_new_tokens": 9})));
    assert_eq!((a.status, a.code().as_str()), (422, "cut"));
    assert!(a.message().starts_with("lines.1: "));
    let a = post_scene(&h, &with(scene("fault"), json!({"return": "lines"})));
    let lines = a.json()["lines"].clone();
    assert_eq!((a.status, lines[1]["error"]["code"].as_str(), lines[1].get("audio")), (200, Some("engine_error"), None));
    assert!(lines[0]["audio"].is_string() && lines[2]["audio"].is_string());

    let left = open_at(h.at, "/v1/experimental/drama3/scenes", "application/json", scene("A long one").to_string().as_bytes());
    until("the scene speaks", || health(&h).json()["speaking"] == 1);
    // Three of eight places are taken, so a scene of six lines does not fit.
    let six = with(a_scene(), json!({"lines": vec![json!({"character": "Oda", "input": "x"}); 6]}));
    assert_eq!(post_scene(&h, &six).status, 503);
    drop(left);
    until("its lines are gone", || health(&h).json()["speaking"] == 0);
    // Their places are free a moment later.
    until("there is room for six", || post_scene(&h, &six).status == 200);
    let nine = with(a_scene(), json!({"lines": vec![json!({"character": "Oda", "input": "x"}); 9]}));
    assert_eq!(post_scene(&h, &nine).status, 400, "more than the server has places");
}

#[test]
fn a_line_without_room_waits_until_another_has_left() {
    let h = host();
    let a = post(&h, line("no-room", 20));
    assert_eq!((a.status, a.code().as_str(), a.header("retry-after")), (503, "busy", Some("2")), "nobody will make room");
    let long = open(h.at, "application/json", line("A long one", 20).to_string().as_bytes());
    until("one speaks", || h.seen.lock().unwrap().admitted.len() == 1);
    let refused = h.seen.lock().unwrap().refused;
    let waits = open(h.at, "application/json", line("no-room", 30).to_string().as_bytes());
    until("it was refused", || h.seen.lock().unwrap().refused > refused);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200, "the others go on");
    assert_eq!(read(waits).spoken(5).0, 30);
    drop(long);
}

#[test]
fn the_warm_up_leaves_the_engine_free() {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let mut engine = Fake::new(3, seen.clone());
    let mut decoder = FakeDecoder { time: Duration::ZERO, calls: Arc::default(), seen: seen.clone() };
    warm_up(&mut engine, &FakeClips::new(seen.clone()), &mut decoder, &context(&seen)).unwrap();
    assert_eq!((engine.free_slots(), seen.lock().unwrap().most), (3, 3));
}

#[test]
fn a_stream_that_its_client_stops_reading_does_not_look_complete() {
    let h = host_timed(1, 0, HELD);
    // The second one ends well for the model. Both have more sound than the system keeps.
    for (body, frames) in [(with(streamed("A long big one", 20), json!({"max_new_tokens": 40})), 40), (streamed("A big one", 20), 5)] {
        let (mut tcp, began) = (stream(&h, &body), h.now());
        until("it was given up", || {
            h.passes(Duration::from_secs(1));
            post(&h, line("Hello.", 20)).status == 200
        });
        assert!(h.now() - began >= IDLE, "given up before its time");
        let mut rest = Vec::new();
        let _ = tcp.read_to_end(&mut rest);
        assert!(rest.len() < frames * BIG_FRAME * 2, "all of it came, so this test shows nothing");
        assert!(!rest.ends_with(b"0\r\n\r\n"));
    }
}

#[test]
fn a_slow_client_that_goes_on_reading_gets_everything() {
    let h = host_timed(2, 2, HELD);
    // More than the system keeps on both sides together, so that the server gets rid of something in every round.
    const ROUND: usize = 1 << 20;
    let tcp = h.runtime.block_on(async {
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.set_recv_buffer_size(64 << 10).unwrap();
        socket.connect(h.at).await.unwrap().into_std().unwrap()
    });
    tcp.set_nonblocking(false).unwrap();
    let tcp = ask(tcp, "/v1/audio/speech", "application/json", streamed("A big one", 20).to_string().as_bytes());
    let (mut all, began) = (Vec::new(), h.now());
    while (&tcp).take(ROUND as u64).read_to_end(&mut all).unwrap() == ROUND {
        h.passes(IDLE - Duration::from_secs(1));
    }
    assert!(all.len() > 5 * BIG_FRAME * 2 && all.ends_with(b"0\r\n\r\n"), "only {} bytes came", all.len());
    assert!(h.now() - began > 2 * IDLE, "it was not slower than the idle time");
}

#[test]
fn a_stream_needs_http_1_1() {
    let h = host();
    let old_at = |path: &str, body: serde_json::Value| {
        let (body, mut tcp) = (body.to_string(), TcpStream::connect(h.at).unwrap());
        write!(tcp, "POST {path} HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        read(tcp)
    };
    let old = |body| old_at("/v1/audio/speech", body);
    let scene = with(a_scene(), json!({"return": "stream"}));
    for a in [old(with(line("Hello.", 20), json!({"stream": true, "response_format": "pcm"}))), old_at("/v1/experimental/drama3/scenes", scene)] {
        assert!(a.status == 400 && a.message().contains("HTTP/1.1"));
    }
    assert!(h.seen.lock().unwrap().admitted.is_empty());
    let a = old(line("Hello.", 20));
    assert_eq!((a.spoken(5).0, a.header("content-length")), (20, Some("124")), "its length says whether it is complete");
}

#[test]
fn an_answer_keeps_its_places_until_it_is_sent() {
    let h = host_with(2, 0);
    let scene = json!({"characters": [character("Oda", 20)], "lines": vec![json!({"character": "Oda", "input": "big"}); 2]}).to_string();
    let mut unread = open_at(h.at, "/v1/experimental/drama3/scenes", "application/json", scene.as_bytes());
    // The answer has begun, and is more than the system keeps.
    assert!(read_head(&mut unread).starts_with("HTTP/1.1 200"));
    assert_eq!(post(&h, line("Hello.", 20)).status, 503);
    drop(unread);
    until("the client has left", || post(&h, line("Hello.", 20)).status == 200);
}

/// Whether the server has not ended it. Takes what has come.
fn is_open(mut tcp: &TcpStream) -> bool {
    tcp.set_nonblocking(true).unwrap();
    let end = loop {
        match tcp.read(&mut [0; 1000]) {
            Ok(n) if n > 0 => {}
            end => break end,
        }
    };
    tcp.set_nonblocking(false).unwrap();
    end.is_err_and(|e| e.kind() == std::io::ErrorKind::WouldBlock)
}

/// Whether an answer has begun to come, or the connection has ended. Takes nothing of it.
fn has_answer(tcp: &TcpStream) -> bool {
    tcp.set_nonblocking(true).unwrap();
    let has = !tcp.peek(&mut [0]).is_err_and(|e| e.kind() == std::io::ErrorKind::WouldBlock);
    tcp.set_nonblocking(false).unwrap();
    has
}

#[test]
fn only_complete_requests_take_places_and_idle_connections_end() {
    let h = host_timed(1, 1, HELD);
    let head = "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 30000000\r\n\r\n{";
    let send = |text: &str| { let mut tcp = TcpStream::connect(h.at).unwrap(); tcp.write_all(text.as_bytes()).unwrap(); tcp.set_read_timeout(Some(Duration::from_secs(60))).unwrap(); tcp };
    let bodies: Vec<_> = (0..40).map(|_| send(head)).collect();
    let mut idle = vec![send(""), send(&head[..40]), send("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")];
    // A head in small pieces has no more time than one that stops.
    let mut slow = send("GET /health HTTP/1.1\r\n");
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    for _ in 0..5 {
        h.passes(IDLE / 6);
        slow.write_all(b"X-A: b\r\n").unwrap();
    }
    idle.push(slow);
    let second = Duration::from_secs(1);
    h.passes(IDLE / 6 - second);
    assert!(bodies.iter().chain(&idle).all(is_open), "ended before its time");
    h.passes(2 * second);
    for mut tcp in idle {
        let end = tcp.read_to_end(&mut Vec::new()).map_err(|e| e.kind());
        assert!(!matches!(end, Err(std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut)), "it goes on");
    }
    for tcp in bodies {
        assert_eq!(read(tcp).status, 408);
    }
}

#[test]
fn a_body_in_chunks_has_the_same_limit() {
    let h = host();
    let mut tcp = TcpStream::connect(h.at).unwrap();
    write!(tcp, "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n").unwrap();
    let mib = [b"100000\r\n".to_vec(), vec![b' '; 1 << 20], b"\r\n".to_vec()].concat();
    for _ in 0..33 {
        tcp.write_all(&mib).unwrap();
    }
    tcp.write_all(b"0\r\n\r\n").unwrap();
    assert_eq!(read(tcp).status, 413);
}

#[test]
fn a_client_that_sends_much_sees_why_it_is_refused() {
    let h = host_with(1, 0);
    let long = open(h.at, "application/json", line("A long one", 20).to_string().as_bytes());
    until("it speaks", || health(&h).json()["speaking"] == 1);
    let much = format!("{}{}", line("Hello.", 20), " ".repeat(20 << 20));
    for _ in 0..5 {
        let a = read(open(h.at, "application/json", much.as_bytes()));
        assert_eq!((a.status, a.header("retry-after")), (503, Some("2")));
        assert_eq!(read(open(h.at, "text/plain", much.as_bytes())).status, 415);
    }
    let over = " ".repeat(connection::MAX_BODY_BYTES + (5 << 20));
    assert_eq!(read(open(h.at, "application/json", over.as_bytes())).status, 413);
    drop(long);
}

#[test]
fn settings_reach_the_engine() {
    let h = host();
    post(&h, with(line("Hello.", 20), json!({"temperature": 0.6, "top_p": 0.7, "top_k": 33, "seed": 77})));
    post_scene(&h, &json!({"characters": [character("Oda", 20)], "lines": [{"character": "Oda", "input": "x", "seed": 78}], "temperature": 0.5, "top_p": 0.4, "top_k": 9}));
    let seen: Vec<_> = h.seen.lock().unwrap().params.iter().map(|p| (p.temperature, p.top_p, p.top_k, p.seed)).collect();
    assert_eq!(seen, [(0.6, 0.7, 33, 77), (0.5, 0.4, 9, 78)]);
}

#[test]
fn a_redo_hears_the_codes_of_the_earlier_take() {
    let h = host();
    let codes: Vec<Vec<i32>> = (0..10).map(|b| (0..4).map(|f| b * 10 + f).collect()).collect();
    let send = |codes: &Vec<Vec<i32>>| {
        let line = json!({"character": "Oda", "input": "Two", "previous_take": {"input": "Two", "codes": codes}});
        post_scene(&h, &json!({"characters": [character("Oda", 20)], "lines": [line], "return": "lines"}))
    };
    assert_eq!(send(&codes).status, 200);
    let want: Vec<Vec<i32>> = (0..4).map(|f| (0..10).map(|b| b * 10 + f).collect()).collect();
    assert_eq!(h.seen.lock().unwrap().earlier, want);
    // The model draws from 4096 codes for every book, so a take may have them all.
    let mut other = codes.clone();
    (other[0][2], other[6][1], other[9][3]) = (4095, 1706, 4095);
    assert_eq!(send(&other).status, 200);
    // Now its voice was saved, as it is for most redos.
    assert_eq!(h.seen.lock().unwrap().voices, 1);
    let want: Vec<Vec<i32>> = (0..4).map(|f| (0..10).map(|b| other[b][f]).collect()).collect();
    assert_eq!(h.seen.lock().unwrap().earlier, want);
    for code in [4096, -1] {
        other[3][2] = code;
        let a = send(&other);
        assert!(a.status == 400 && a.message().starts_with("lines.0: previous_take.codes"), "{}", a.message());
    }
}

/// The model may draw a code that its codebook does not have. The codec then takes the last entry, and the take
/// keeps the code that was drawn, which the model has heard.
#[test]
fn a_code_beyond_its_codebook_is_heard_as_the_last_entry_and_stays_in_the_take() {
    let h = host();
    let sounded = || std::mem::take(&mut h.seen.lock().unwrap().sounded).iter().map(|c| c[6]).collect::<Vec<_>>();
    post(&h, line("Hello.", 20)); // after the warm-up
    sounded();
    for more in [json!({}), json!({"stream": true, "response_format": "pcm"})] {
        let a = post(&h, with(line("high-code", 20), more));
        assert_eq!((a.status, a.whole), (200, true), "{}", String::from_utf8_lossy(&a.body));
        assert_eq!(sounded(), [0, 0, 1023, 0, 0]);
    }
    // The take of a scene has the drawn code too, and a redone line hears it.
    let scene = |line: serde_json::Value| post_scene(&h, &json!({"characters": [character("Oda", 20)], "lines": [line], "return": "lines"}));
    sounded();
    let first = scene(json!({"character": "Oda", "input": "high-code"})).json();
    let take = &first["lines"][0]["take"];
    assert_eq!(take["codes"][6], json!([0, 0, 1706, 0, 0]));
    let again = scene(json!({"character": "Oda", "input": "high-code", "previous_take": take}));
    assert_eq!(again.status, 200, "{}", String::from_utf8_lossy(&again.body));
    assert_eq!(h.seen.lock().unwrap().earlier.iter().map(|f| f[6]).collect::<Vec<_>>(), [0, 0, 1706, 0, 0]);
    assert_eq!(sounded(), [0, 0, 1023, 0, 0, 0, 0, 1023, 0, 0]);
}

fn delete(h: &Host, references: serde_json::Value) -> Answer {
    read(open_at(h.at, "/v1/experimental/drama3/voices/delete", "application/json", json!({"references": references}).to_string().as_bytes()))
}

#[test]
fn a_voice_is_its_clip_and_its_words_and_can_be_deleted() {
    let h = host();
    let clip = clip_at(20, 0.5, 44_100);
    let other_words = json!({"data": base64::encode(&clip), "text": "Other words."});
    let voices = |what: &str, references: serde_json::Value, more: usize| {
        let before = h.seen.lock().unwrap().voices;
        assert_eq!(post(&h, json!({"input": "Hello.", "references": references})).status, 200);
        assert_eq!(h.seen.lock().unwrap().voices - before, more, "{what}");
    };
    voices("first", json!([reference(&clip)]), 1);
    voices("other words", json!([other_words]), 1);
    voices("again", json!([reference(&clip)]), 0);
    let (there, gone) = (delete(&h, json!([reference(&clip)])), delete(&h, json!([reference(&clip)])));
    assert_eq!((there.status, &there.body), (200, &gone.body));
    voices("deleted", json!([reference(&clip)]), 1);
    voices("the other stayed", json!([other_words]), 0);
    for bad in [json!([]), json!([{"text": "x"}]), json!([{"data": "AAAA"}]), json!([{"data": "A", "text": "x"}])] {
        assert_eq!(delete(&h, bad).status, 400);
    }
}

#[test]
fn a_line_whose_voice_is_being_read_does_not_bring_it_back() {
    let h = host_with(2, 4);
    h.hold_voices(true);
    let read_now = open(h.at, "application/json", line("Hello.", 20).to_string().as_bytes());
    until("its voice is being read", || h.seen.lock().unwrap().voices == 1);
    assert_eq!(delete(&h, json!([reference(&clip_at(20, 0.5, 44_100))])).status, 200);
    h.hold_voices(false);
    assert_eq!(read(read_now).spoken(5).0, 20);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    assert_eq!(h.seen.lock().unwrap().voices, 2, "it was not kept");
}

#[test]
fn a_line_that_waits_does_not_bring_a_deleted_voice_back() {
    let h = host_with(1, 4);
    let long = open(h.at, "application/json", line("A long one", 30).to_string().as_bytes());
    until("it speaks", || health(&h).json()["speaking"] == 1);
    let waits = open(h.at, "application/json", line("Hello.", 20).to_string().as_bytes());
    until("one waits", || health(&h).json()["waiting"] == 1);
    assert_eq!(delete(&h, json!([reference(&clip_at(20, 0.5, 44_100))])).status, 200);
    drop(long);
    assert_eq!(read(waits).spoken(5).0, 20);
    assert_eq!(h.seen.lock().unwrap().voices, 2);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    assert_eq!(h.seen.lock().unwrap().voices, 3, "it was not kept");
}

#[test]
fn a_voice_leaves_when_it_is_not_used() {
    // While this is set, the engine is held back when it is about to wait; true as soon as it is.
    static HELD_BACK: Mutex<Option<bool>> = Mutex::new(None);
    fn ask(asks: &mpsc::Receiver<Ask>, end: Instant) -> Result<Ask, mpsc::RecvTimeoutError> {
        while HELD_BACK.lock().unwrap().as_mut().map(|is_about| *is_about = true).is_some() {
            std::thread::sleep(Duration::from_millis(1));
        }
        ask_by_the_clock(asks, end)
    }
    let h = host_timed(2, 2, Times { waits: Waits { ask, ..HELD.waits }, ..HELD });
    let speaks = || { assert_eq!(post(&h, line("Hello.", 20)).status, 200); h.seen.lock().unwrap().voices };
    assert_eq!(speaks(), 1);
    // Each use counts anew.
    for _ in 0..2 {
        h.passes(KEEP - Duration::from_secs(1));
        // The engine looks for old voices after every request, so also after this one for a voice it does not have.
        delete(&h, json!([reference(&clip_at(30, 0.5, 44_100))]));
        assert_eq!(speaks(), 1, "it was saved");
    }
    h.passes(KEEP);
    // Without a request that would wake the engine.
    let is_gone = || h.seen.lock().unwrap().states.iter().all(|s| s.strong_count() == 0);
    until("its state is gone", is_gone);
    // The same if the time passes after the engine has seen how long the voice stays, and before it waits.
    *HELD_BACK.lock().unwrap() = Some(false);
    assert_eq!(speaks(), 2);
    until("the engine is about to wait", || *HELD_BACK.lock().unwrap() == Some(true));
    h.passes(KEEP);
    *HELD_BACK.lock().unwrap() = None;
    until("its state is gone, although the time passed before the wait", is_gone);
    assert_eq!(speaks(), 3);
}

#[test]
fn a_new_voice_waits_while_a_stream_has_nothing_to_spare() {
    let h = host();
    // Its frames of 8 samples never get a player ahead.
    let mut long = open(h.at, "application/json", streamed("A long one", 20).to_string().as_bytes());
    long.read_exact(&mut [0; 200]).unwrap();
    assert_eq!(post(&h, line("Hello.", 20)).status, 200, "a saved voice does not wait");
    let new = open(h.at, "application/json", line("Hello.", 30).to_string().as_bytes());
    until("it waits", || health(&h).json()["waiting"] == 1);
    let before = steps(&h);
    until("some steps", || steps(&h) > before + 30);
    assert_eq!((starts(&h).len(), h.seen.lock().unwrap().voices), (2, 1), "the new voice waits");
    h.seen.lock().unwrap().most = 0;
    drop(long);
    assert_eq!(read(new).spoken(5).0, 30);
    assert_eq!(h.seen.lock().unwrap().most, 1, "the stream has ended first");
}

/// Moves the clock until whoever hears one big frame could lose only `left` more than `RESERVE`. The clock stood since that
/// frame was made.
fn leaves_to_spare(h: &Host, left: Duration) {
    h.some_steps();
    h.passes(Duration::from_secs(1) * BIG_FRAME as u32 / SAMPLE_RATE - left);
    h.some_steps();
}

#[test]
fn voices_for_somebody_new_are_read_only_while_who_listens_has_much_in_advance() {
    let ms = Duration::from_millis;
    // Its clip is being read, its voice has a slot, or its text comes with it.
    for (what, beside, in_slot) in [("clip", 1, false), ("voice", 1, true), ("with its text", 2, true)] {
        let h = host_timed(8, 8, Times { beside_streams: Some(beside), ..LISTENS });
        assert_eq!(post(&h, line("Hello.", 20)).status, 200);
        h.hold_cuts(true);
        h.hold_clips(!in_slot);
        h.hold_voices(in_slot);
        let listens = open(h.at, "application/json", with(streamed("a long big one", 20), json!({"max_new_tokens": 2})).to_string().as_bytes());
        until("it is heard", || h.seen.lock().unwrap().sounded.iter().any(|c| c[1] == mark("a long big one") as u16));
        leaves_to_spare(&h, ms(1200));
        let new = open(h.at, "application/json", with(streamed("a new one", 32), json!({"max_new_tokens": 9})).to_string().as_bytes());
        until("its voice is on the way", || { let seen = h.seen.lock().unwrap(); if in_slot { seen.voices == 2 } else { seen.begun == 2 } });
        // A second one: a voice that is the only one is not held back.
        let other = open(h.at, "application/json", with(streamed("another one", 33), json!({"max_new_tokens": 9})).to_string().as_bytes());
        until("both are there", || { let (speak, wait) = counts(&h); speak + wait == 3 });
        h.passes(ms(900));
        h.some_steps();
        h.hold_clips(false);
        h.hold_voices(false);
        h.some_steps();
        h.some_steps();
        assert!(!sounds(&h, 32) && !sounds(&h, 33) && h.seen.lock().unwrap().states.len() == 1, "{what}: nobody hears it yet");
        // Nobody listens any more.
        drop(listens);
        h.hold_cuts(false);
        for new in [new, other] {
            assert_eq!(read(new).status, 200, "{what}");
        }
    }
}

#[test]
fn a_voice_that_is_the_only_one_to_be_read_is_not_held_back_unless_a_streamed_scene_needs_it() {
    let ms = Duration::from_millis;
    let h = host_timed(8, 8, Times { waits: Waits { voices_first: ms(100), ..LISTENS.waits }, beside_streams: Some(2), ..LISTENS });
    let _listens = one_listens(&h, None);
    leaves_to_spare(&h, ms(300));
    // The clock stands, so nothing is read here because it was held back for long.
    for (read_before, new) in [(1, streamed("a new one", 32)), (2, line("a file", 33))] {
        let new = open(h.at, "application/json", new.to_string().as_bytes());
        until("its voice is read at once", || states(&h) == read_before + 1);
        assert_eq!(read(new).status, 200);
        until("only the one who listens is left", || counts(&h) == (1, 0));
    }
    let scene = open_scene(&h, &with(scene_of(&[34], "One"), json!({"max_new_tokens": 9})));
    until("it waits", || counts(&h) == (1, 1));
    h.some_steps();
    h.some_steps();
    assert_eq!((counts(&h), states(&h)), ((1, 1), 3), "the voice of a scene is held back");
    h.passes(ms(100));
    until("its voice is read", || states(&h) == 4);
    h.hold_cuts(false);
    assert_eq!(told(&read(scene), 1).len(), 1);
}

#[test]
fn a_line_for_somebody_new_speaks_once_its_voice_is_read_however_little_others_have() {
    let ms = Duration::from_millis;
    let h = host_timed(8, 8, Times { beside_streams: Some(2), ..LISTENS });
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.hold_cuts(true);
    let _listens = open(h.at, "application/json", with(streamed("a long big one", 20), json!({"max_new_tokens": 2})).to_string().as_bytes());
    until("it is heard", || h.seen.lock().unwrap().sounded.iter().any(|c| c[1] == mark("a long big one") as u16));
    leaves_to_spare(&h, ms(1200));
    h.hold_voices(true);
    let new = open(h.at, "application/json", with(streamed("a new one", 32), json!({"max_new_tokens": 9})).to_string().as_bytes());
    until("its voice has a slot", || h.seen.lock().unwrap().voices == 2);
    // A single voice would not be held back. This one's clip is not read before the end.
    h.hold_clips(true);
    let _more = open(h.at, "application/json", streamed("one more", 33).to_string().as_bytes());
    until("one more waits", || {
        let (speak, wait) = counts(&h);
        speak + wait == 3
    });
    h.let_steps(0);
    h.until_the_engine_stands();
    h.hold_voices(false);
    // The step that stands now reads the voice. The line's text takes three more.
    h.let_steps(1);
    h.until_the_engine_stands();
    assert!(!sounds(&h, 32), "it has not spoken yet");
    h.passes(ms(900));
    h.let_all_steps();
    until("it speaks", || sounds(&h, 32));
    h.hold_clips(false);
    h.hold_cuts(false);
    assert_eq!(read(new).status, 200);
}

/// A stream is heard that has much in advance, and its voice 20 is saved.
fn one_listens(h: &Host, scene: Option<serde_json::Value>) -> TcpStream {
    let few = json!({"max_new_tokens": 2});
    h.hold_cuts(true);
    let listens = match scene {
        Some(scene) => open_scene(h, &with(scene, few)),
        None => open(h.at, "application/json", with(streamed("a long big one", 20), few).to_string().as_bytes()),
    };
    until("it is heard", || h.seen.lock().unwrap().sounded.iter().any(|c| c[1] == mark("a long big one") as u16));
    listens
}

fn states(h: &Host) -> usize {
    h.seen.lock().unwrap().states.len()
}

/// One that speaks beside the one who listens, in the last of two slots. What comes meanwhile is there together once it has
/// gone: a voice that is the only one to be read is not held back.
fn takes_the_last_slot(h: &Host) -> TcpStream {
    let other = open(h.at, "application/json", with(line("a long other", 20), json!({"max_new_tokens": 30})).to_string().as_bytes());
    until("no slot is free", || counts(h) == (2, 0));
    other
}

#[test]
fn the_time_in_which_no_slot_was_free_does_not_bring_a_voice_forward() {
    let ms = Duration::from_millis;
    let h = host_timed(2, 8, Times { beside_streams: Some(2), ..LISTENS });
    let listens = one_listens(&h, None);
    let other = takes_the_last_slot(&h);
    leaves_to_spare(&h, ms(6300));
    let new = [32, 33].map(|voice| open(h.at, "application/json", with(streamed("a new one", voice), json!({"max_new_tokens": 9})).to_string().as_bytes()));
    until("they wait", || counts(&h) == (2, 2));
    h.passes(ms(6000));
    drop(other);
    until("a slot is free", || counts(&h).0 == 1);
    h.some_steps();
    h.some_steps();
    assert_eq!(states(&h), 1, "they were sent 6 s ago, but could not have begun");
    drop(listens);
    h.hold_cuts(false);
    new.into_iter().for_each(|n| assert_eq!(read(n).status, 200));
}

#[test]
fn of_requests_that_were_held_back_for_long_a_stream_gets_its_voice_before_an_older_file() {
    let ms = Duration::from_millis;
    let h = host_timed(2, 8, Times { waits: Waits { voices_first: ms(100), held_back: ms(100), ..LISTENS.waits }, beside_streams: Some(2), ..LISTENS });
    let _listens = one_listens(&h, None);
    let other = takes_the_last_slot(&h);
    leaves_to_spare(&h, ms(300));
    let file = open(h.at, "application/json", line("a file", 33).to_string().as_bytes());
    until("the file waits", || counts(&h) == (2, 1));
    let new = open(h.at, "application/json", streamed("a new one", 32).to_string().as_bytes());
    until("both wait", || counts(&h) == (2, 2));
    drop(other);
    until("a slot is free", || counts(&h) == (1, 2));
    h.some_steps();
    assert_eq!(states(&h), 1, "what is there is for the one who listens");
    h.passes(ms(100));
    until("the file has its voice too", || states(&h) == 3);
    assert_eq!(h.seen.lock().unwrap().new_voices, [20, 32, 33]);
    h.hold_cuts(false);
    assert_eq!((read(new).status, read(file).status), (200, 200));
}

#[test]
fn a_file_that_is_held_back_keeps_no_stream_with_a_saved_voice_out_and_ends_beside_who_listens() {
    let ms = Duration::from_millis;
    let h = host_timed(2, 8, Times { waits: Waits { overtaken: ms(50), voices_first: ms(150), held_back: ms(150), ..LISTENS.waits }, beside_streams: Some(2), ..LISTENS });
    let _listens = one_listens(&h, None);
    let other = takes_the_last_slot(&h);
    leaves_to_spare(&h, ms(300));
    let files = [33, 34].map(|voice| open(h.at, "application/json", line("a file", voice).to_string().as_bytes()));
    until("the files wait", || counts(&h) == (2, 2));
    drop(other);
    until("a slot is free", || counts(&h) == (1, 2));
    h.some_steps();
    h.passes(ms(100));
    assert_eq!(post(&h, streamed("a short one", 20)).status, 200, "it takes the last place as usual");
    assert_eq!(states(&h), 1, "no file has begun");
    h.passes(ms(50));
    files.into_iter().for_each(|file| assert_eq!(read(file).status, 200));
    until("only the one who listens is left", || counts(&h) == (1, 0));
}

#[test]
fn a_scene_whose_first_voice_was_held_back_for_long_waits_for_no_other() {
    let ms = Duration::from_millis;
    let h = host_timed(8, 8, Times { waits: Waits { voices_first: ms(100), held_back: ms(100), ..LISTENS.waits }, beside_streams: Some(3), ..LISTENS });
    // By the server's clock a clip takes 100 ms to read, so those of the scene are not read at once.
    h.hold_clips(true);
    let first = open(h.at, "application/json", line("Hello.", 20).to_string().as_bytes());
    until("its clip is being read", || h.seen.lock().unwrap().begun == 1);
    h.passes(ms(100));
    h.hold_clips(false);
    assert_eq!(read(first).status, 200);
    let _listens = one_listens(&h, None);
    leaves_to_spare(&h, ms(300));
    let scene = open_scene(&h, &with(scene_of(&[32, 33], "One"), json!({"max_new_tokens": 9})));
    until("it waits", || counts(&h) == (1, 2));
    h.some_steps();
    h.passes(ms(100));
    until("it speaks, and the clock stands", || sounds(&h, 32));
    h.hold_cuts(false);
    assert_eq!(told(&read(scene), 2).len(), 2);
}

#[test]
fn a_scene_waits_longer_for_its_voices_than_others_whose_voice_is_held_back() {
    let ms = Duration::from_millis;
    // The voice of its first line is new, or only that of the second.
    for voices in [[32, 33], [20, 33]] {
        let h = host_timed(8, 8, Times { waits: Waits { voices_first: ms(200), held_back: ms(100), ..LISTENS.waits }, beside_streams: Some(3), ..LISTENS });
        // By the server's clock a clip takes 100 ms to read, so those of the scene are not read at once.
        h.hold_clips(true);
        let first = open(h.at, "application/json", line("Hello.", 20).to_string().as_bytes());
        until("its clip is being read", || h.seen.lock().unwrap().begun == 1);
        h.passes(ms(100));
        h.hold_clips(false);
        assert_eq!(read(first).status, 200);
        let _listens = one_listens(&h, None);
        leaves_to_spare(&h, ms(400));
        let scene = open_scene(&h, &with(scene_of(&voices, "One"), json!({"max_new_tokens": 9})));
        until("it waits", || counts(&h) == (1, 2));
        h.some_steps();
        h.passes(ms(100));
        h.some_steps();
        assert_eq!((counts(&h), states(&h)), ((1, 2), 1), "{voices:?}: it cannot begin yet, so no voice is read for it");
        h.passes(ms(100));
        until("it begins", || counts(&h).0 > 1);
        h.hold_cuts(false);
        assert_eq!(told(&read(scene), 2).len(), 2);
    }
}

#[test]
fn a_scene_begins_with_the_voices_of_its_first_six_lines_if_no_time_is_left_for_more() {
    let ms = Duration::from_millis;
    for read_before in [5, 6] {
        let h = host_timed(12, 24, Times { beside_streams: Some(3), ..LISTENS });
        assert_eq!(post(&h, line("Hello.", 20)).status, 200);
        let listens = one_listens(&h, None);
        leaves_to_spare(&h, ms(1200));
        h.let_clips_through(read_before);
        let few = json!({"max_new_tokens": 9});
        let scene = open_scene(&h, &with(scene_of(&[30, 31, 32, 33, 34, 35, 36], "One"), few));
        until("the first voices are read", || states(&h) == 1 + read_before);
        h.some_steps();
        assert!(voices_before(&h, "One").is_none(), "there is time for the others");
        h.passes(ms(900));
        h.hold_clips(false);
        if read_before == 6 {
            until("it begins", || voices_before(&h, "One") == Some(7));
            // Not more than the line that is played next needs is read for it from now on.
            assert_eq!(states(&h), 7);
        } else {
            h.some_steps();
            h.some_steps();
            assert!(voices_before(&h, "One").is_none(), "a voice of its first lines is not read yet");
        }
        drop(listens);
        h.hold_cuts(false);
        assert_eq!(told(&read(scene), 7).len(), 7);
    }
}

#[test]
fn a_scene_that_is_heard_takes_nothing_from_others_for_a_line_that_comes_much_later() {
    // The new voice is that of the fourth line, or of the next one.
    for (alone, voices) in [(false, &[20, 20, 20, 31][..]), (true, &[20, 20, 20, 31]), (false, &[20, 31])] {
        let h = host_timed(8, 8, Times { beside_streams: Some(5), ..LISTENS });
        assert_eq!(post(&h, line("Hello.", 20)).status, 200);
        h.hold_voices(true);
        // Nobody speaks when it comes, so it does not wait for its voice.
        let scene = one_listens(&h, Some(scene_of(voices, "a long big one")));
        let other = (!alone).then(|| open(h.at, "application/json", with(streamed("an other big one", 20), json!({"max_new_tokens": 2})).to_string().as_bytes()));
        until("the other is heard", || alone || h.seen.lock().unwrap().sounded.iter().any(|c| c[1] == mark("an other big one") as u16));
        leaves_to_spare(&h, Duration::from_millis(300));
        h.hold_voices(false);
        if alone || voices.len() == 2 {
            until("nobody else listens, or it is needed soon", || states(&h) == 2);
        } else {
            h.some_steps();
            h.some_steps();
            assert_eq!(states(&h), 1, "its voice has time");
        }
        h.hold_cuts(false);
        assert_eq!(told(&read(scene), voices.len()).len(), voices.len());
        // It is cut at its limit, so its connection breaks off, and what came of it can end anywhere.
        drop(other);
    }
}

#[test]
fn a_voice_that_was_stopped_in_the_last_slot_is_read_when_the_time_of_another_has_come() {
    let ms = Duration::from_millis;
    let h = host_timed(2, 8, Times { waits: Waits { held_back: ms(500), ..LISTENS.waits }, beside_streams: Some(1), ..LISTENS });
    // By the server's clock half a second of clip takes 100 ms to read.
    h.hold_clips(true);
    let first = open(h.at, "application/json", line("Hello.", 20).to_string().as_bytes());
    until("its clip is being read", || h.seen.lock().unwrap().begun == 1);
    h.passes(ms(100));
    h.hold_clips(false);
    assert_eq!(read(first).status, 200);
    let listens = one_listens(&h, None);
    leaves_to_spare(&h, ms(700));
    h.hold_clips(true);
    h.hold_voices(true);
    let file = open(h.at, "application/json", line("a file", 33).to_string().as_bytes());
    until("its clip is being read too", || h.seen.lock().unwrap().begun == 2);
    // There is a slot, but not the time for this clip.
    let long = with(streamed("a new one", 32), json!({"references": [reference(&clip_at(32, 2.0, 44_100))]}));
    let stream = open(h.at, "application/json", long.to_string().as_bytes());
    until("both wait", || counts(&h) == (1, 2));
    h.some_steps();
    h.hold_clips(false);
    until("the voice of the file has the last slot", || h.seen.lock().unwrap().voices == 2);
    h.passes(ms(400));
    h.some_steps();
    h.hold_voices(false);
    h.some_steps();
    assert_eq!(states(&h), 1, "what is there is for the one who listens");
    // Now the stream was held back for long, and it comes first. But it needs the slot.
    h.passes(ms(100));
    until("the voice of the file is read", || states(&h) == 2);
    drop(listens);
    h.hold_cuts(false);
    assert_eq!((read(file).status, read(stream).status), (200, 200));
}

#[test]
fn voices_that_are_held_back_leave_room_for_one_that_a_listener_needs() {
    let ms = Duration::from_millis;
    let h = host_timed(12, 24, Times { beside_streams: Some(1), ..LISTENS });
    for voice in [20, 21] {
        assert_eq!(post(&h, line("Hello.", voice)).status, 200);
    }
    let scene = one_listens(&h, Some(scene_of(&[20, 21], "a long big one")));
    leaves_to_spare(&h, ms(1200));
    h.hold_voices(true);
    let new: Vec<_> = (32..36).map(|voice| open(h.at, "application/json", streamed("a new one", voice).to_string().as_bytes())).collect();
    until("as many as are read together have slots", || h.seen.lock().unwrap().voices == 2 + 4);
    h.passes(ms(900));
    assert_eq!(delete(&h, json!([reference(&clip_at(21, 0.5, 44_100))])).status, 200);
    h.hold_voices(false);
    until("the voice of the next line of the scene is read again", || states(&h) == 3);
    h.some_steps();
    assert_eq!(states(&h), 3, "and none of the others");
    h.hold_cuts(false);
    assert_eq!(told(&read(scene), 2).len(), 2);
    new.into_iter().for_each(|n| assert_eq!(read(n).status, 200));
}

#[test]
fn a_voice_that_a_listener_needs_too_is_read_although_somebody_new_asked_first() {
    let h = host_timed(8, 8, Times { waits: Waits { voices_first: Duration::from_millis(100), held_back: Duration::from_millis(100), ..LISTENS.waits }, beside_streams: Some(2), ..LISTENS });
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.hold_voices(true);
    h.hold_cuts(true);
    let new = open(h.at, "application/json", streamed("a new one", 32).to_string().as_bytes());
    until("its voice has a slot", || h.seen.lock().unwrap().voices == 2);
    let scene = open_scene(&h, &with(scene_of(&[20, 32], "a long big one"), json!({"max_new_tokens": 2})));
    until("the scene waits for that voice", || counts(&h) == (1, 2));
    h.some_steps();
    h.passes(Duration::from_millis(100));
    until("it has waited long enough and is heard", || h.seen.lock().unwrap().sounded.iter().any(|c| c[1] == mark("a long big one") as u16));
    leaves_to_spare(&h, Duration::from_millis(300));
    h.hold_voices(false);
    until("it is read", || sounds(&h, 32));
    h.hold_cuts(false);
    assert_eq!((told(&read(scene), 2).len(), read(new).status), (2, 200));
}

#[test]
fn later_lines_of_a_scene_alone_rest_until_somebody_new_can_have_a_voice() {
    let h = host_timed(12, 24, LISTENS);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    let scene = one_listens(&h, Some(scene_of(&[20; 6], "a long big one")));
    until("all its lines speak", || counts(&h) == (6, 0));
    leaves_to_spare(&h, Duration::from_millis(300));
    let rest = || h.seen.lock().unwrap().rounds.last().unwrap().iter().filter(|l| !l.2).count();
    assert_eq!(rest(), 0, "it has enough for all of them");
    // No clip is read before both are there: a voice that is the only one to be read is not held back.
    h.hold_clips(true);
    let files = [33, 34].map(|voice| open(h.at, "application/json", line("a file", voice).to_string().as_bytes()));
    until("the files wait", || counts(&h) == (6, 2));
    h.some_steps();
    assert_eq!(rest(), 5, "only the line that is heard goes on, so that there is time for the files");
    h.hold_clips(false);
    h.hold_cuts(false);
    assert_eq!(told(&read(scene), 6).len(), 6);
    files.into_iter().for_each(|file| assert_eq!(read(file).status, 200));
}

#[test]
fn nobody_new_passes_an_older_one_whose_clip_takes_too_long_now() {
    let ms = Duration::from_millis;
    let h = host_timed(3, 8, Times { beside_streams: Some(3), ..LISTENS });
    // By the server's clock half a second of clip takes 100 ms to read.
    h.hold_clips(true);
    let first = open(h.at, "application/json", line("Hello.", 20).to_string().as_bytes());
    until("its clip is being read", || h.seen.lock().unwrap().begun == 1);
    h.passes(ms(100));
    h.hold_clips(false);
    assert_eq!(read(first).status, 200);
    let listens = one_listens(&h, None);
    // Both slots become free, or only the older one could have its clip read.
    let others = [(); 2].map(|_| open(h.at, "application/json", with(line("a long other", 20), json!({"max_new_tokens": 30})).to_string().as_bytes()));
    until("no slot is free", || counts(&h) == (3, 0));
    leaves_to_spare(&h, ms(700));
    let long = with(streamed("the older", 32), json!({"references": [reference(&clip_at(32, 2.0, 44_100))]}));
    let older = open(h.at, "application/json", long.to_string().as_bytes());
    until("the older waits", || counts(&h) == (3, 1));
    let younger = open(h.at, "application/json", streamed("the younger", 33).to_string().as_bytes());
    until("both wait", || counts(&h) == (3, 2));
    drop(others);
    until("the slots are free", || counts(&h) == (1, 2));
    h.some_steps();
    assert_eq!(h.seen.lock().unwrap().begun, 1, "200 ms are enough for the younger only");
    drop(listens);
    h.hold_cuts(false);
    assert_eq!((read(older).status, read(younger).status), (200, 200));
}

#[test]
fn the_voice_of_a_later_line_of_a_scene_that_is_heard_is_read_with_little_in_advance() {
    let h = host_timed(8, 8, Times { beside_streams: Some(1), ..LISTENS });
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.hold_cuts(true);
    h.hold_voices(true);
    let scene = open_scene(&h, &with(scene_of(&[20, 31], "a long big one"), json!({"max_new_tokens": 2})));
    until("it is heard", || h.seen.lock().unwrap().sounded.iter().any(|c| c[1] == mark("a long big one") as u16));
    leaves_to_spare(&h, Duration::from_millis(300));
    h.hold_voices(false);
    until("its voice is read", || h.seen.lock().unwrap().states.len() == 2);
    h.hold_cuts(false);
    assert_eq!(told(&read(scene), 2).len(), 2);
}

#[test]
fn prompts_get_the_time_that_streams_have_in_advance() {
    // While the clock stands, nobody plays, so a stream has all the sound that was made of it in advance.
    let h = host_timed(4, 4, HELD);
    post(&h, line("Hello.", 20));
    assert!(h.seen.lock().unwrap().prompts.iter().all(|&t| t == Duration::MAX), "nobody listens yet");
    let sound = |frames: usize| Duration::from_secs(1) * (frames * FRAME) as u32 / SAMPLE_RATE;
    let _first = open(h.at, "application/json", streamed("A long one", 20).to_string().as_bytes());
    until("it has much", || h.seen.lock().unwrap().prompts.last().is_some_and(|&t| t > sound(20) && t < Duration::MAX));
    let from = steps(&h);
    let _second = open(h.at, "application/json", streamed("A long one", 20).to_string().as_bytes());
    // From the first sound of the second stream on.
    let then = || { let seen = h.seen.lock().unwrap(); (from + 1..seen.prompts.len()).find(|&i| seen.prompts[i] < seen.prompts[i - 1]).map_or(Vec::new(), |i| seen.prompts[i..].to_vec()) };
    until("the second has sound", || then().len() >= 4);
    assert_eq!(then()[..4], [1, 2, 3, 4].map(|n| sound(1) * n), "the stream that has least decides");
    // The engine stands meanwhile, so that they do not get ahead again. The first step after it had its time before.
    h.let_steps(0);
    h.until_the_engine_stands();
    h.passes(Duration::from_secs(1));
    let from = steps(&h);
    h.let_steps(6);
    h.until_the_engine_stands();
    assert!(h.seen.lock().unwrap().prompts[from + 1..][..5].iter().all(|t| t.is_zero()), "their players have played all");
    h.let_all_steps();
}

#[test]
fn prompts_get_no_more_than_the_limit_of_a_step_while_somebody_listens() {
    let (ms, limit) = (Duration::from_millis, worker::WAITS.per_step);
    let h = host_timed(4, 4, Times { beside_streams: Some(2), ..LISTENS });
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    assert!(h.seen.lock().unwrap().prompts.iter().all(|&t| t == Duration::MAX), "nobody listens yet");
    let last = || *h.seen.lock().unwrap().prompts.last().unwrap();
    let _listens = one_listens(&h, None);
    leaves_to_spare(&h, ms(1200));
    assert_eq!(last(), limit);
    h.passes(ms(1150));
    h.some_steps();
    assert!(last() < limit, "what the listener has still decides if it is less");
}

/// A streamed scene of long lines, whose line i has the voice `voices[i]`.
fn scene_of(voices: &[u16], first: &str) -> serde_json::Value {
    let names: std::collections::BTreeSet<_> = voices.iter().collect();
    let characters: Vec<_> = names.into_iter().map(|v| character(&v.to_string(), *v)).collect();
    let lines: Vec<_> = voices.iter().enumerate().map(|(i, v)| json!({"character": v.to_string(), "input": if i == 0 { first } else { "A long one" }})).collect();
    json!({"characters": characters, "lines": lines, "return": "stream"})
}

#[test]
fn a_scene_that_has_begun_goes_on_before_older_requests_take_its_place() {
    let few = json!({"max_new_tokens": 2});
    // The voices of the scene's later lines are saved, or new, or there is no memory to keep one. The older voices are read
    // when its first line ends, or not yet, although they were sent long ago. As many as are read ahead would keep a new one
    // of the scene out.
    for (places, voices, are_read) in [(1, &[20, 20][..], true), (1, &[20, 21], true), (1, &[20, 77], true), (2, &[20, 20, 20], false)] {
        let h = host_timed(8, 12, Times { beside_streams: Some(places), ..LISTENS });
        assert_eq!(post(&h, line("Hello.", 20)).status, 200);
        h.hold_cuts(true);
        h.hold_voices(true);
        // They have all places until the scene is there too.
        let others: Vec<_> = (0..places).map(|_| open(h.at, "application/json", with(line("a long other", 20), json!({"max_new_tokens": 30})).to_string().as_bytes())).collect();
        until("they speak", || counts(&h) == (places as u64, 0));
        let older: Vec<_> = (40..44).map(|voice| {
            let older = open(h.at, "application/json", with(streamed("an older one", voice), few.clone()).to_string().as_bytes());
            until("its voice is being read", || h.seen.lock().unwrap().voices == voice as usize - 38);
            older
        }).collect();
        let scene = open_scene(&h, &with(scene_of(voices, "a long big one"), few.clone()));
        let entered = |text: &str| h.seen.lock().unwrap().entered.iter().filter(|e| e.0 == mark(text)).count();
        until("the scene waits too", || counts(&h) == (places as u64, 4 + voices.len() as u64));
        drop(others);
        until("the scene begins", || entered("a long big one") == 1);
        if are_read {
            h.hold_voices(false);
            until("their voices are there", || states(&h) >= 5);
        }
        h.passes(Duration::from_secs(4));
        h.some_steps();
        h.hold_cuts(false);
        until("the scene goes on", || entered("A long one") == voices.len() - 1);
        let order: Vec<i32> = h.seen.lock().unwrap().entered.iter().map(|e| e.0).collect();
        assert!(order[1 + places..][..voices.len()].iter().all(|&e| e != mark("an older one")), "{voices:?}: no older one between its lines");
        h.hold_voices(false);
        assert_eq!(told(&read(scene), voices.len()).len(), voices.len());
        older.into_iter().for_each(|o| assert_eq!(read(o).status, 200));
    }
}

#[test]
fn a_scene_that_began_alone_goes_on_before_the_lines_of_a_later_file() {
    let few = json!({"max_new_tokens": 2});
    let h = host_timed(12, 24, Times { beside_streams: Some(1), ..LISTENS });
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.hold_cuts(true);
    h.hold_voices(true);
    let scene = open_scene(&h, &with(scene_of(&[20, 21], "a long big one"), few.clone()));
    until("the voice of its second line is being read", || counts(&h) == (1, 1) && h.seen.lock().unwrap().voices == 2);
    // Its first line ends before that.
    h.hold_cuts(false);
    until("it is silent", || counts(&h) == (0, 1));
    let file = open_scene(&h, &with(scene_of(&[20; 4], "a file"), with(few, json!({"return": "lines"}))));
    until("the file is there", || counts(&h).1 == 5 || counts(&h).0 > 0);
    h.some_steps();
    assert_eq!(counts(&h), (0, 5), "its voice is saved, but the place is the scene's");
    h.hold_voices(false);
    assert_eq!(told(&read(scene), 2).len(), 2);
    assert_eq!(read(file).status, 200);
    let order: Vec<i32> = h.seen.lock().unwrap().entered.iter().map(|e| e.0).collect();
    assert_eq!(order[1..4], [mark("a long big one"), mark("A long one"), mark("a file")]);
}

#[test]
fn a_scene_whose_first_line_fails_before_it_is_heard_goes_on_beside_others() {
    let h = host_timed(8, 12, Times { beside_streams: Some(2), ..LISTENS });
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.hold_cuts(true);
    h.hold_voices(true);
    let others: Vec<_> = (0..2).map(|_| open(h.at, "application/json", with(line("a long other", 20), json!({"max_new_tokens": 30})).to_string().as_bytes())).collect();
    until("they speak", || counts(&h) == (2, 0));
    // As many as are read ahead.
    let older: Vec<_> = (40..44).map(|voice| {
        let older = open(h.at, "application/json", with(streamed("an older one", voice), json!({"max_new_tokens": 2})).to_string().as_bytes());
        until("its voice is being read", || h.seen.lock().unwrap().voices == voice as usize - 38);
        older
    }).collect();
    let entered = |text: &str| h.seen.lock().unwrap().entered.iter().filter(|e| e.0 == mark(text)).count();
    let scene = open_scene(&h, &with(scene_of(&[20, 21], "no-start"), json!({"max_new_tokens": 1})));
    until("the scene waits too", || counts(&h) == (2, 6));
    drop(others);
    until("the scene begins", || entered("no-start") == 1);
    h.hold_cuts(false);
    until("its first line has failed", || counts(&h) == (0, 5));
    let speaks = open(h.at, "application/json", streamed("a long big one", 20).to_string().as_bytes());
    until("somebody else speaks", || entered("a long big one") == 1);
    h.hold_voices(false);
    until("the voices of the older ones are there", || states(&h) >= 5);
    // They leave the place to it, so its voice has to be read although they are as many as are read ahead.
    until("the scene goes on", || entered("A long one") == 1);
    let order: Vec<i32> = h.seen.lock().unwrap().entered.iter().map(|e| e.0).collect();
    let first = |text: &str| order.iter().position(|&e| e == mark(text));
    assert!(first("an older one").is_none_or(|at| at > first("A long one").unwrap()), "no older one before it");
    drop((speaks, scene));
    older.into_iter().for_each(|o| assert_eq!(read(o).status, 200));
}

/// Two requests with new voices that are held back for the sake of one who listens, and a scene that comes after them.
fn behind_two_that_are_held_back(h: &Host, older: [serde_json::Value; 2], scene: &serde_json::Value) -> (TcpStream, [TcpStream; 2], TcpStream) {
    let listens = one_listens(h, None);
    leaves_to_spare(h, Duration::from_millis(400));
    // A single voice would not be held back.
    h.hold_clips(true);
    let older = older.map(|o| open(h.at, "application/json", o.to_string().as_bytes()));
    until("the older ones wait", || counts(h) == (1, 2));
    let entered = || h.seen.lock().unwrap().entered.len();
    let before = entered();
    let scene = open_scene(h, scene);
    // On a busy machine a short one is over before anybody has counted it.
    until("the scene waits too, or has begun", || { let (speak, wait) = counts(h); speak + wait == 4 || entered() > before });
    h.hold_clips(false);
    h.some_steps();
    h.some_steps();
    (listens, older, scene)
}

/// The five seconds for a voice that is held back are short.
fn held_shortly(slots: usize, places: usize) -> Host {
    host_timed(slots, 8, Times { waits: Waits { held_back: Duration::from_millis(100), ..LISTENS.waits }, beside_streams: Some(places), ..LISTENS })
}

fn has_entered(h: &Host, text: &str) -> bool {
    h.seen.lock().unwrap().entered.iter().any(|e| e.0 == mark(text))
}

#[test]
fn a_scene_does_not_begin_before_an_older_stream_that_is_held_back() {
    // They keep their places until cuts are let through.
    let older = || [32, 33].map(|voice| with(streamed("an older one", voice), json!({"max_new_tokens": 2})));
    // Its voice is saved, or new, and then it would take the last place and wait there. With two slots they do not stand still.
    for (slots, places, voice) in [(8, 4, 20), (8, 2, 34), (2, 4, 20)] {
        let h = held_shortly(slots, places);
        let (listens, older, scene) = behind_two_that_are_held_back(&h, older(), &scene_of(&[voice], "One"));
        assert_eq!((counts(&h), states(&h)), ((1, 3), 1), "{slots} {places} {voice}: the scene waits for them");
        h.passes(Duration::from_millis(100));
        until("an older one begins", || has_entered(&h, "an older one"));
        assert!(places > 2 || !has_entered(&h, "One"), "they have the last place");
        drop(listens);
        h.hold_cuts(false);
        older.into_iter().for_each(|o| assert_eq!(read(o).status, 200));
        assert_eq!(told(&read(scene), 1).len(), 1);
    }
}

#[test]
fn a_scene_whose_voice_is_read_before_those_of_older_streams_does_not_begin_before_them() {
    // Its turn comes before theirs.
    let h = host_timed(8, 8, Times { waits: Waits { voices_first: Duration::from_millis(100), ..LISTENS.waits }, beside_streams: Some(4), ..LISTENS });
    let (listens, older, scene) = behind_two_that_are_held_back(&h, [streamed("an older one", 32), streamed("an older one", 33)], &scene_of(&[34], "One"));
    h.passes(Duration::from_millis(100));
    until("its voice is there", || states(&h) == 2);
    h.some_steps();
    assert_eq!((counts(&h), has_entered(&h, "One")), ((1, 3), false), "it waits for them");
    drop(listens);
    h.hold_cuts(false);
    older.into_iter().for_each(|o| assert_eq!(read(o).status, 200));
    assert_eq!(told(&read(scene), 1).len(), 1);
}

#[test]
fn a_scene_does_not_wait_for_younger_streams_that_are_held_back() {
    let h = host_timed(8, 8, Times { beside_streams: Some(2), ..LISTENS });
    let listens = one_listens(&h, None);
    let other = open(h.at, "application/json", with(line("a long other", 20), json!({"max_new_tokens": 30})).to_string().as_bytes());
    until("both speak", || counts(&h) == (2, 0));
    let scene = open_scene(&h, &with(scene_of(&[20], "a long big one"), json!({"max_new_tokens": 2})));
    until("the scene has no place", || counts(&h) == (2, 1));
    leaves_to_spare(&h, Duration::from_millis(400));
    h.hold_clips(true);
    let younger = [32, 33].map(|voice| open(h.at, "application/json", streamed("a younger one", voice).to_string().as_bytes()));
    until("the younger ones wait", || counts(&h) == (2, 3));
    h.hold_clips(false);
    h.some_steps();
    h.some_steps();
    drop(other);
    until("the scene begins", || counts(&h) == (2, 2));
    assert_eq!(states(&h), 1, "the younger ones are held back");
    drop(listens);
    h.hold_cuts(false);
    assert_eq!(told(&read(scene), 1).len(), 1);
    younger.into_iter().for_each(|y| assert_eq!(read(y).status, 200));
}

#[test]
fn a_scene_does_not_wait_for_an_older_stream_whose_turn_has_come() {
    let h = held_shortly(8, 4);
    let listens = one_listens(&h, None);
    leaves_to_spare(&h, Duration::from_millis(400));
    h.hold_clips(true);
    // The file is there because a single voice would not be held back.
    let older = [streamed("an older one", 32), line("a file", 33)].map(|o| open(h.at, "application/json", o.to_string().as_bytes()));
    until("the older ones wait", || counts(&h) == (1, 2));
    h.some_steps();
    let scene = open_scene(&h, &scene_of(&[20], "One"));
    until("the scene waits too, or speaks", || { let (speak, wait) = counts(&h); speak + wait == 4 });
    h.some_steps();
    assert!(!has_entered(&h, "One"), "the older stream is held back");
    h.passes(Duration::from_millis(100));
    until("the scene begins, while the clip of the older one is read", || has_entered(&h, "One"));
    drop(listens);
    h.hold_clips(false);
    h.hold_cuts(false);
    assert_eq!(told(&read(scene), 1).len(), 1);
    older.into_iter().for_each(|o| assert_eq!(read(o).status, 200));
}

#[test]
fn a_scene_does_not_wait_for_the_later_voices_of_an_older_one_that_speaks() {
    let h = host_timed(8, 8, Times { waits: Waits { voices_first: Duration::from_millis(100), ..LISTENS.waits }, beside_streams: Some(6), ..LISTENS });
    let listens = one_listens(&h, None);
    leaves_to_spare(&h, Duration::from_millis(400));
    let older = open_scene(&h, &with(scene_of(&[20, 32, 33], "another long big one"), json!({"max_new_tokens": 2})));
    until("the older one waits for its voices", || counts(&h) == (1, 3));
    h.some_steps();
    h.hold_voices(true);
    h.passes(Duration::from_millis(100));
    until("it is heard", || h.seen.lock().unwrap().sounded.iter().any(|c| c[1] == mark("another long big one") as u16));
    h.some_steps();
    let scene = open_scene(&h, &scene_of(&[20], "One"));
    until("the other one begins", || has_entered(&h, "One"));
    assert_eq!(states(&h), 1, "the voices of the older one are still to be read");
    drop(listens);
    h.hold_voices(false);
    h.hold_cuts(false);
    assert_eq!((told(&read(older), 3).len(), told(&read(scene), 1).len()), (3, 1));
}

#[test]
fn a_scene_begins_before_older_files_that_are_held_back() {
    let h = held_shortly(8, 4);
    let (_listens, files, scene) = behind_two_that_are_held_back(&h, [line("a file", 32), line("a file", 33)], &scene_of(&[20], "One"));
    assert_eq!(told(&read(scene), 1).len(), 1);
    assert_eq!(states(&h), 1, "the files still wait");
    h.hold_cuts(false);
    files.into_iter().for_each(|f| assert_eq!(read(f).status, 200));
}

#[test]
fn a_scene_does_not_begin_before_an_older_scene_that_is_held_back() {
    let h = held_shortly(8, 4);
    let listens = one_listens(&h, None);
    leaves_to_spare(&h, Duration::from_millis(400));
    let older = open_scene(&h, &with(scene_of(&[32, 33], "an older one"), json!({"max_new_tokens": 2})));
    until("it waits", || counts(&h) == (1, 2));
    h.some_steps();
    let scene = open_scene(&h, &scene_of(&[20], "One"));
    until("both wait", || { let (speak, wait) = counts(&h); speak + wait == 4 });
    h.some_steps();
    assert_eq!(counts(&h), (1, 3), "there is a place, but the older one would want it");
    // Nobody listens any more, so nothing is held back. The clock stands.
    drop(listens);
    h.hold_cuts(false);
    assert_eq!((told(&read(older), 2).len(), told(&read(scene), 1).len()), (2, 1));
}

#[test]
fn a_client_that_leaves_while_its_scene_waits_frees_its_turn_and_the_slot_of_its_voice() {
    // With eight slots the younger scene waits only for the turn, with two also for the slot.
    for slots in [8, 2] {
        let h = host_timed(slots, 8, Times { beside_streams: Some(2), ..LISTENS });
        let _listens = one_listens(&h, None);
        h.hold_voices(true);
        let gone = open_scene(&h, &scene_of(&[32], "One"));
        until("its voice has a slot", || h.seen.lock().unwrap().voices == 2);
        leaves_to_spare(&h, Duration::from_millis(400));
        let next = open_scene(&h, &scene_of(&[20], "Another one"));
        until("the younger scene is there", || { let (speak, wait) = counts(&h); speak + wait == 3 });
        h.some_steps();
        h.some_steps();
        assert_eq!(counts(&h), (1, 2), "{slots}: it waits for the older one");
        drop(gone);
        // The voice is still held, and the clock stands.
        assert_eq!(told(&read(next), 1).len(), 1, "{slots}");
        until("only the one who listens is left", || counts(&h) == (1, 0));
    }
}

#[test]
fn new_streams_that_keep_coming_do_not_keep_a_scene_waiting() {
    let h = host_timed(8, 8, Times { beside_streams: Some(2), ..LISTENS });
    let listens = one_listens(&h, None);
    leaves_to_spare(&h, Duration::from_millis(400));
    h.hold_clips(true);
    let scene = open_scene(&h, &scene_of(&[32], "One"));
    until("it waits", || counts(&h) == (1, 1));
    h.some_steps();
    // While it is held back, others may go first.
    assert_eq!(read(open(h.at, "application/json", streamed("an early one", 20).to_string().as_bytes())).status, 200);
    h.passes(Duration::from_millis(7600));
    h.some_steps();
    let late = open(h.at, "application/json", streamed("a late one", 20).to_string().as_bytes());
    until("the late one is there", || { let (speak, wait) = counts(&h); speak + wait == 3 });
    h.some_steps();
    assert_eq!(counts(&h), (1, 2), "a place is free, and after that time nobody new takes it");
    h.hold_clips(false);
    drop(listens);
    assert_eq!(told(&read(scene), 1).len(), 1);
    assert_eq!(read(late).status, 200);
    let order: Vec<i32> = h.seen.lock().unwrap().entered.iter().map(|e| e.0).collect();
    let at = |text: &str| order.iter().position(|m| *m == mark(text)).unwrap();
    assert!(at("an early one") < at("One") && at("One") < at("a late one"), "{order:?}");
}

#[test]
fn a_scene_that_has_begun_goes_on_beside_older_streams_that_are_held_back() {
    let few = json!({"max_new_tokens": 2});
    let h = host_timed(8, 8, Times { beside_streams: Some(3), ..LISTENS });
    let listens = one_listens(&h, None);
    let other = open(h.at, "application/json", with(line("a long other", 20), json!({"max_new_tokens": 30})).to_string().as_bytes());
    until("both speak", || counts(&h) == (2, 0));
    // Who listens has much in advance, so nothing is held back yet. The scene begins and has the last place.
    h.hold_clips(true);
    let older = [32, 33].map(|voice| open(h.at, "application/json", with(streamed("an older one", voice), few.clone()).to_string().as_bytes()));
    until("the older ones wait", || counts(&h) == (2, 2));
    let scene = open_scene(&h, &with(scene_of(&[20, 20], "a long big one"), few));
    until("the scene begins", || counts(&h) == (3, 3));
    leaves_to_spare(&h, Duration::from_millis(400));
    h.hold_clips(false);
    h.some_steps();
    h.some_steps();
    drop(other);
    until("its next line has the place", || counts(&h) == (3, 2));
    assert_eq!(states(&h), 1, "the older ones are held back");
    drop(listens);
    h.hold_cuts(false);
    assert_eq!(told(&read(scene), 2).len(), 2);
    older.into_iter().for_each(|o| assert_eq!(read(o).status, 200));
}

#[test]
fn an_older_request_whose_clip_is_read_first_does_not_take_the_place_of_a_silent_scene() {
    let few = json!({"max_new_tokens": 2});
    let h = host_timed(12, 24, Times { beside_streams: Some(1), ..LISTENS });
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.hold_cuts(true);
    h.hold_clips(true);
    let older = open(h.at, "application/json", with(streamed("an older one", 40), few.clone()).to_string().as_bytes());
    until("its clip is being read", || h.seen.lock().unwrap().begun == 2);
    let scene = open_scene(&h, &with(scene_of(&[20, 21], "a long big one"), few));
    until("the scene begins", || counts(&h) == (1, 2));
    h.hold_cuts(false);
    until("it is silent", || counts(&h) == (0, 2));
    h.hold_clips(false);
    assert_eq!(told(&read(scene), 2).len(), 2);
    assert_eq!(read(older).status, 200);
    let order: Vec<i32> = h.seen.lock().unwrap().entered.iter().map(|e| e.0).collect();
    assert_eq!(order[1..], [mark("a long big one"), mark("A long one"), mark("an older one")]);
}

#[test]
fn of_a_scene_that_has_begun_only_two_lines_go_before_an_older_request() {
    let few = json!({"max_new_tokens": 2});
    // Two with a new voice among those that wait. With saved voices only the next line of a silent scene does.
    for (voices, speak) in [([20, 20, 20, 50], 2), ([20; 4], 1)] {
        let h = begins_at_once(3);
        assert_eq!(post(&h, line("Hello.", 20)).status, 200);
        h.hold_cuts(true);
        h.hold_clips(true);
        let others = [0, 1].map(|_| open(h.at, "application/json", with(line("a long other", 20), json!({"max_new_tokens": 30})).to_string().as_bytes()));
        until("they speak", || counts(&h) == (2, 0));
        let older = open(h.at, "application/json", with(streamed("an older one", 40), few.clone()).to_string().as_bytes());
        until("its clip is being read", || counts(&h) == (2, 1));
        let scene = open_scene(&h, &with(scene_of(&voices, "a long big one"), few.clone()));
        until("the scene begins", || counts(&h) == (3, 4));
        // The older one has waited for so long that nobody overtakes it, although places are free.
        h.passes(Duration::from_secs(4));
        drop(others);
        until("the scene has its places", || counts(&h) == (speak, 5 - speak));
        h.some_steps();
        h.some_steps();
        assert_eq!(counts(&h), (speak, 5 - speak), "{voices:?}: the next place is for the older one");
        h.hold_clips(false);
        until("the older one has it", || counts(&h) == (3, 2));
        assert!(has_entered(&h, "an older one"));
        h.hold_cuts(false);
        assert_eq!(told(&read(scene), 4).len(), 4);
        assert_eq!(read(older).status, 200);
    }
}

#[test]
fn a_line_behind_two_whose_voices_are_read_takes_a_place_that_is_free_but_not_before_an_older_request() {
    let few = json!({"max_new_tokens": 2});
    for (older, places, speak) in [(false, 4, 2), (true, 6, 1)] {
        let h = begins_at_once(places);
        assert_eq!(post(&h, line("Hello.", 20)).status, 200);
        h.hold_cuts(true);
        h.hold_clips(true);
        let others: Vec<_> = (1..places).map(|_| open(h.at, "application/json", with(line("a long other", 20), json!({"max_new_tokens": 30})).to_string().as_bytes())).collect();
        until("they speak", || counts(&h) == (places as u64 - 1, 0));
        let older = older.then(|| open(h.at, "application/json", with(streamed("an older one", 40), few.clone()).to_string().as_bytes()));
        let waits = u64::from(older.is_some());
        until("its clip is being read", || counts(&h) == (places as u64 - 1, waits));
        let mut scene = with(scene_of(&[20, 30, 31, 20], "a long big one"), few.clone());
        scene["lines"][3]["input"] = json!("the last");
        let scene = open_scene(&h, &scene);
        until("the scene begins", || counts(&h) == (places as u64, 3 + waits));
        if older.is_some() {
            // So long that nobody overtakes it, but for a scene in the places that it keeps.
            h.passes(Duration::from_secs(4));
        }
        drop(others);
        until("the others are gone", || counts(&h) == (speak, 5 - speak - 1 + waits));
        h.some_steps();
        h.some_steps();
        assert_eq!(counts(&h), (speak, 5 - speak - 1 + waits), "{places}");
        assert_eq!(has_entered(&h, "the last"), older.is_none());
        h.hold_clips(false);
        h.hold_cuts(false);
        assert_eq!(told(&read(scene), 4).len(), 4);
        older.into_iter().for_each(|o| assert_eq!(read(o).status, 200));
    }
}

#[test]
fn a_scene_keeps_the_place_for_a_new_voice_also_when_that_was_just_read() {
    let few = json!({"max_new_tokens": 2});
    let h = begins_at_once(3);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.hold_cuts(true);
    h.hold_clips(true);
    let [gone, stays] = [0, 1].map(|_| open(h.at, "application/json", with(line("a long other", 20), json!({"max_new_tokens": 30})).to_string().as_bytes()));
    until("they speak", || counts(&h) == (2, 0));
    let older = open(h.at, "application/json", with(streamed("an older one", 40), few.clone()).to_string().as_bytes());
    until("its clip is being read", || h.seen.lock().unwrap().begun == 2);
    let scene = open_scene(&h, &with(scene_of(&[20, 30, 20], "a long big one"), few));
    // The last line has a saved voice. That does not take the place from the one before it.
    until("the scene begins", || counts(&h) == (3, 3));
    h.let_one_clip_through();
    until("the older voice is there", || states(&h) == 2);
    drop(gone);
    until("a place is free", || counts(&h) == (2, 3));
    h.some_steps();
    h.some_steps();
    assert_eq!(counts(&h), (2, 3), "the older one is ready, but the place is the scene's");
    h.hold_clips(false);
    until("it is used", || counts(&h) == (3, 2));
    assert!(has_entered(&h, "A long one") && !has_entered(&h, "an older one"), "by the scene");
    h.hold_cuts(false);
    assert_eq!(told(&read(scene), 3).len(), 3);
    assert_eq!(read(older).status, 200);
    drop(stays);
}

#[test]
fn between_two_lines_of_a_scene_that_is_heard_a_step_takes_no_more_text_than_while_one_speaks() {
    // Each line begins when the one before is over, and has no frame then.
    let h = host_timed(4, 8, Times { beside_streams: Some(1), ..LISTENS });
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    assert_eq!(told(&read(open_scene(&h, &with(scene_of(&[20, 20, 20], "a big one"), json!({"max_new_tokens": 7})))), 3).len(), 3);
    let seen = h.seen.lock().unwrap();
    let [_, first, second, _] = seen.admitted[..] else { panic!("{:?}", seen.admitted) };
    assert_eq!(seen.prompts[first as usize], Duration::MAX, "nobody hears it yet");
    let later = &seen.prompts[second as usize..];
    assert!(later.iter().all(|time| *time <= worker::WAITS.per_step), "{later:?}");
}

/// A scene waits for no voice here before it begins.
fn begins_at_once(places: usize) -> Host {
    host_timed(12, 24, Times { waits: Waits { voices_first: Duration::ZERO, ..LISTENS.waits }, beside_streams: Some(places), ..LISTENS })
}

/// Single streams with a saved voice, which keep their places until cuts are let through.
fn four_streams(h: &Host) -> Vec<TcpStream> {
    let all = (0..4).map(|_| open(h.at, "application/json", with(streamed("a single one", 20), json!({"max_new_tokens": 2})).to_string().as_bytes())).collect();
    until("all are there", || { let seen = counts(h); seen.0 + seen.1 >= 4 });
    all
}

/// Lets all go on, and sees that nobody stands still.
fn all_end(h: &Host, scenes: Vec<(TcpStream, usize)>, others: Vec<TcpStream>) {
    h.hold_cuts(false);
    h.hold_clips(false);
    scenes.into_iter().for_each(|(scene, n)| assert_eq!(told(&read(scene), n).len(), n));
    others.into_iter().for_each(|o| assert_eq!(read(o).status, 200));
}

#[test]
fn a_scene_that_has_begun_keeps_two_places_as_long_as_it_has_lines_for_them() {
    // Whether its first line is over, its voices, and how many of four streams get a place. The new voices are not read yet.
    for (is_over, voices, enter) in [(false, &[20, 30, 31][..], 2), (false, &[20, 30], 2), (false, &[20], 3), (true, &[20, 30, 31, 32], 2), (true, &[20, 30, 31], 2), (true, &[20, 30], 3)] {
        let h = host_timed(12, 24, Times { beside_streams: Some(4), ..LISTENS });
        assert_eq!(post(&h, line("Hello.", 20)).status, 200);
        h.hold_cuts(true);
        h.hold_clips(true);
        // The first line speaks five frames, and the later ones would for ever.
        let scene = open_scene(&h, &with(scene_of(voices, "a big one"), json!({"max_new_tokens": if is_over { 7 } else { 2 }})));
        let (speak, wait) = (u64::from(!is_over), voices.len() as u64 - 1);
        // Its lines come one after the other, so only then the numbers say that the first one is over.
        until("it has begun", || has_entered(&h, "a big one") && counts(&h) == (speak, wait));
        let others = four_streams(&h);
        until("some get a place", || counts(&h) == (speak + enter, wait + 4 - enter));
        h.some_steps();
        h.some_steps();
        assert_eq!(counts(&h), (speak + enter, wait + 4 - enter), "{is_over} {voices:?}");
        all_end(&h, vec![(scene, voices.len())], others);
    }
}

#[test]
fn a_scene_that_has_not_begun_keeps_no_place_for_its_lines() {
    let h = host_timed(12, 24, Times { beside_streams: Some(4), ..LISTENS });
    let other = someone_speaks(&h);
    h.hold_clips(true);
    let scene = open_scene(&h, &with(scene_of(&[30, 31, 32], "One"), json!({"max_new_tokens": 2})));
    until("it waits", || counts(&h) == (1, 3));
    let mut others = four_streams(&h);
    until("three of them have the other places", || counts(&h) == (4, 4));
    others.push(other);
    all_end(&h, vec![(scene, 3)], others);
}

#[test]
fn two_scenes_that_have_begun_take_no_place_from_each_other_and_keep_none_free_between_them() {
    let few = json!({"max_new_tokens": 2});
    let begin = |h: &Host, second: &[u16]| {
        assert_eq!(post(h, line("Hello.", 20)).status, 200);
        h.hold_cuts(true);
        h.hold_clips(true);
        let one = open_scene(h, &with(scene_of(&[20, 30], "a long big one"), few.clone()));
        until("the first begins", || counts(h) == (1, 1));
        let two = open_scene(h, &with(scene_of(second, "a big second"), few.clone()));
        until("the second begins", || has_entered(h, "a big second"));
        vec![(one, 2), (two, second.len())]
    };
    let h = begins_at_once(4);
    let scenes = begin(&h, &[20, 20, 20, 50]);
    until("it has two places", || counts(&h) == (3, 3));
    h.some_steps();
    h.some_steps();
    assert_eq!(counts(&h), (3, 3), "the fourth is for the next line of the first");
    h.hold_clips(false);
    until("which gets it", || counts(&h) == (4, 2));
    all_end(&h, scenes, Vec::new());
    // One place for the next lines of both: one of them gets it.
    let h = begins_at_once(3);
    let scenes = begin(&h, &[20, 31]);
    until("both speak", || counts(&h) == (2, 2));
    h.hold_clips(false);
    until("the place is used", || counts(&h) == (3, 1));
    all_end(&h, scenes, Vec::new());
}

#[test]
fn with_one_or_two_places_others_wait_for_a_scene_that_has_begun_and_nobody_stands_still() {
    for places in [1, 2] {
        let h = host_timed(12, 24, Times { beside_streams: Some(places), ..LISTENS });
        assert_eq!(post(&h, line("Hello.", 20)).status, 200);
        h.hold_cuts(true);
        h.hold_clips(true);
        let scenes: Vec<_> = (0..2).map(|i| {
            let scene = open_scene(&h, &with(scene_of(&[20, 30 + i, 40, 50 + i], "a long big one"), json!({"max_new_tokens": 2})));
            until("it is there", || { let (speak, wait) = counts(&h); speak + wait == 4 * (u64::from(i) + 1) });
            (scene, 4)
        }).collect();
        let others = four_streams(&h);
        until("all are there", || counts(&h) == (1, 11));
        h.some_steps();
        assert_eq!(counts(&h), (1, 11), "{places}");
        all_end(&h, scenes, others);
    }
}

#[test]
fn a_scene_does_not_take_all_slots_while_another_is_silent() {
    let few = json!({"max_new_tokens": 2});
    let h = host_timed(12, 24, LISTENS);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    let entered = |text: &str| h.seen.lock().unwrap().entered.iter().filter(|e| e.0 == mark(text)).count();
    h.hold_cuts(true);
    h.hold_clips(true);
    // The clip of the older scene is still being read when the other one begins.
    let long = open_scene(&h, &scene_of(&[30; 8], "a long big one"));
    until("its clip is being read", || h.seen.lock().unwrap().begun == 2 && counts(&h) == (0, 8));
    let mut two = with(scene_of(&[20, 21], "another long big one"), few);
    two["lines"][1]["input"] = json!("the late one");
    let other = open_scene(&h, &two);
    until("the other one begins", || entered("another long big one") == 1);
    h.some_steps();
    h.let_one_clip_through();
    until("the older one has the places that are left, and the other one keeps one", || counts(&h) == (3, 7));
    assert_eq!((entered("a long big one"), entered("the late one")), (1, 0));
    until("the older one is heard", || h.seen.lock().unwrap().sounded.iter().any(|c| c[1] == mark("a long big one") as u16));
    h.some_steps();
    h.hold_cuts(false);
    // Alone it could have all slots, and then there would be no place for the other one until most of its lines are over.
    until("the other one is silent, and a place is left for it", || counts(&h) == (3, 6));
    h.some_steps();
    h.some_steps();
    assert_eq!(counts(&h), (3, 6));
    h.hold_clips(false);
    until("the other one goes on", || entered("the late one") == 1);
    let order: Vec<i32> = h.seen.lock().unwrap().entered.iter().map(|e| e.0).collect();
    assert_eq!(order[1..6], [mark("another long big one"), mark("a long big one"), mark("A long one"), mark("A long one"), mark("the late one")]);
    // Its sound is long, and would be made before the end of the other one.
    drop(long);
    assert_eq!(told(&read(other), 2).len(), 2);
}

/// An older scene with these voices waits, and a younger one of which every line but the first needs voice 30 has begun before
/// it, while the voices of the older one are being read. Nobody else speaks.
fn behind_a_younger_scene(places: usize, older: &[u16], first: &str) -> (Host, TcpStream, TcpStream) {
    let few = json!({"max_new_tokens": 2});
    let h = begins_at_once(places);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.hold_cuts(true);
    h.hold_voices(true);
    let others: Vec<_> = (0..places).map(|_| open(h.at, "application/json", with(line("a long other", 20), json!({"max_new_tokens": 30})).to_string().as_bytes())).collect();
    until("they speak", || counts(&h) == (places as u64, 0));
    let new = older.iter().collect::<std::collections::BTreeSet<_>>().len();
    let waits = open_scene(&h, &with(scene_of(older, "an older one"), few.clone()));
    until("its voices are being read", || h.seen.lock().unwrap().voices == 1 + new && counts(&h).1 == older.len() as u64);
    // As many lines as it may have places, so that it keeps them all.
    let voices: Vec<u16> = std::iter::once(20).chain((0..places).map(|_| 30)).collect();
    let mut scene = with(scene_of(&voices, first), few);
    (1..voices.len()).for_each(|i| scene["lines"][i]["input"] = json!("the next"));
    let scene = open_scene(&h, &scene);
    until("the scene waits too", || counts(&h) == (places as u64, (older.len() + voices.len()) as u64));
    drop(others);
    until("its first line has begun", || has_entered(&h, first));
    until("nobody else speaks", || counts(&h).1 == (older.len() + places) as u64);
    (h, waits, scene)
}

#[test]
fn a_scene_goes_on_although_only_waiting_lines_of_others_hold_the_voice_that_it_needs() {
    // Its first line fails before it is heard, and the older scene has as many voices as are read ahead. Or it is heard, and
    // the older one holds the same voice as often.
    for (places, older, first) in [(1, [30, 31, 32, 33], "no-start"), (2, [30, 31, 32, 33], "no-start"), (1, [30; 4], "a long big one"), (2, [30; 4], "a long big one")] {
        let (h, waits, scene) = behind_a_younger_scene(places, &older, first);
        // So nobody saves it. Each line that was there before reads it for itself.
        delete(&h, json!([reference(&clip_at(30, 0.5, 44_100))]));
        h.hold_voices(false);
        until("the older one has its voices", || states(&h) >= 5);
        h.hold_cuts(false);
        until("the scene goes on", || has_entered(&h, "the next"));
        let order: Vec<i32> = h.seen.lock().unwrap().entered.iter().map(|e| e.0).collect();
        let at = |text: &str| order.iter().position(|m| *m == mark(text));
        assert!(at("an older one").is_none_or(|older| older > at("the next").unwrap()), "{places}: it keeps the place, {order:?}");
        assert_eq!((read(scene).status, read(waits).status), (200, 200));
    }
}

#[test]
fn a_scene_goes_on_if_the_voice_that_it_needs_was_forgotten_while_others_hold_it() {
    let (h, waits, scene) = {
        let few = json!({"max_new_tokens": 2});
        let h = begins_at_once(1);
        assert_eq!(post(&h, line("Hello.", 20)).status, 200);
        h.hold_cuts(true);
        h.hold_voices(true);
        let other = open(h.at, "application/json", with(line("a long other", 20), json!({"max_new_tokens": 30})).to_string().as_bytes());
        until("it speaks", || counts(&h) == (1, 0));
        let waits = open_scene(&h, &with(scene_of(&[30, 31, 32, 33], "an older one"), few.clone()));
        until("its voices are being read", || h.seen.lock().unwrap().voices == 5);
        let mut scene = with(scene_of(&[20, 30], "no-start"), few);
        scene["lines"][1]["input"] = json!("the next");
        let scene = open_scene(&h, &scene);
        until("the scene waits too", || counts(&h) == (1, 6));
        // From here on step by step.
        h.let_steps(0);
        h.until_the_engine_stands();
        drop(other);
        h.some_health(20);
        (h, waits, scene)
    };
    for _ in 0..10 {
        if has_entered(&h, "no-start") { break }
        h.let_steps(1);
        h.until_the_engine_stands();
    }
    assert!(has_entered(&h, "no-start"), "its prompt is read now");
    // The voices of the older one are saved in the next step, and forgotten before the first line has failed.
    h.hold_voices(false);
    h.let_steps(1);
    h.until_the_engine_stands();
    assert_eq!(states(&h), 5);
    h.passes(KEEP);
    h.hold_cuts(false);
    h.let_all_steps();
    until("the scene goes on", || has_entered(&h, "the next"));
    assert!(!has_entered(&h, "an older one") || h.seen.lock().unwrap().voices > 5, "it read the voice anew");
    assert_eq!((read(scene).status, read(waits).status), (200, 200));
}

#[test]
fn while_others_read_the_voice_of_a_silent_scene_no_more_are_read_than_usual() {
    let (h, waits, scene) = behind_a_younger_scene(1, &[30], "a long big one");
    h.hold_cuts(false);
    until("the scene is silent", || counts(&h) == (0, 2));
    let few = json!({"max_new_tokens": 2});
    let others: Vec<_> = (40..48).map(|voice| open(h.at, "application/json", with(streamed("another one", voice), few.clone()).to_string().as_bytes())).collect();
    until("all wait", || counts(&h) == (0, 10));
    h.some_steps();
    h.some_steps();
    assert_eq!(h.seen.lock().unwrap().voices, 1 + 4, "that of both scenes and three more");
    h.hold_voices(false);
    assert_eq!((read(scene).status, read(waits).status), (200, 200));
    others.into_iter().for_each(|o| assert_eq!(read(o).status, 200));
}

#[test]
fn a_silent_scene_that_has_its_voice_lets_nobody_read_one_more() {
    let few = json!({"max_new_tokens": 2});
    let h = begins_at_once(1);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.hold_cuts(true);
    h.hold_voices(true);
    let mut scene = with(scene_of(&[20, 30], "a long big one"), few.clone());
    scene["lines"][1]["input"] = json!("the next");
    let scene = open_scene(&h, &scene);
    until("its next voice is being read", || counts(&h) == (1, 1) && h.seen.lock().unwrap().voices == 2);
    // With it as many as are read ahead, and one more.
    let others: Vec<_> = (40..44).map(|voice| {
        let mut other = with(streamed("another one", voice), few.clone());
        if voice == 43 {
            // The last has no clip, so its voice could be read at once.
            other.as_object_mut().unwrap().remove("references");
        }
        let other = open(h.at, "application/json", other.to_string().as_bytes());
        until("it is there", || counts(&h).1 == u64::from(voice) - 38);
        other
    }).collect();
    until("three more are being read", || h.seen.lock().unwrap().voices == 5);
    // It is read for that line alone.
    delete(&h, json!([reference(&clip_at(30, 0.5, 44_100))]));
    h.hold_cuts(false);
    until("the scene is silent", || counts(&h) == (0, 5));
    h.some_steps();
    assert_eq!(h.seen.lock().unwrap().voices, 5);
    h.let_steps(0);
    h.until_the_engine_stands();
    h.hold_voices(false);
    // The step that stands now ends the reading. Before the next one the line gets its place.
    h.let_steps(1);
    h.until_the_engine_stands();
    assert!(has_entered(&h, "the next"));
    assert_eq!((states(&h), h.seen.lock().unwrap().voices), (5, 5), "nobody read a voice beyond the four");
    h.let_all_steps();
    assert_eq!(told(&read(scene), 2).len(), 2);
    others.into_iter().for_each(|o| assert_eq!(read(o).status, 200));
}

#[test]
fn of_two_scenes_that_fall_silent_at_once_the_older_one_does_not_take_both_places() {
    let h = begins_at_once(3);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    let entered = |text: &str| h.seen.lock().unwrap().entered.iter().position(|e| e.0 == mark(text));
    h.hold_cuts(true);
    let [gone, stays] = [0, 1].map(|_| open(h.at, "application/json", with(line("a long other", 20), json!({"max_new_tokens": 2000})).to_string().as_bytes()));
    until("they speak", || counts(&h) == (2, 0));
    h.hold_clips(true);
    // The older scene begins after the other one, which has the last place. Its last voice stays new, so it may use two places.
    let scene = |voices: &[u16], texts: &[&str]| {
        let mut scene = with(scene_of(voices, texts[0]), json!({"max_new_tokens": 2}));
        texts.iter().enumerate().for_each(|(i, text)| scene["lines"][i]["input"] = json!(text));
        scene
    };
    let older = open_scene(&h, &scene(&[30, 20, 20, 50], &["a long big one", "the second", "the third", "the last"]));
    until("its clips are being read", || counts(&h) == (2, 4) && h.seen.lock().unwrap().begun >= 2);
    let other = open_scene(&h, &scene(&[20, 20], &["another long big one", "the other second"]));
    until("the other one begins", || counts(&h) == (3, 5));
    h.let_one_clip_through();
    until("the voice of the older one is there", || states(&h) == 2);
    drop(gone);
    until("the older one begins", || entered("a long big one").is_some() && counts(&h) == (3, 4));
    h.some_steps();
    h.some_steps();
    assert_eq!(counts(&h), (3, 4));
    // Both first lines end in the same step. Two places are free, one for each.
    h.hold_cuts(false);
    until("both go on", || entered("the other second").is_some() && entered("the third").is_some());
    assert!(entered("the second").is_some() && entered("the other second") < entered("the third"), "{:?}", h.seen.lock().unwrap().entered);
    h.hold_clips(false);
    assert_eq!(told(&read(older), 4).len(), 4);
    assert_eq!(told(&read(other), 2).len(), 2);
    drop(stays);
}

#[test]
fn while_the_voice_of_a_silent_scene_is_read_no_more_others_are_than_usual() {
    let few = json!({"max_new_tokens": 2});
    let h = host_timed(12, 24, Times { beside_streams: Some(1), ..LISTENS });
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.hold_cuts(true);
    h.hold_voices(true);
    let scene = open_scene(&h, &with(scene_of(&[20, 21], "a long big one"), few.clone()));
    until("the voice of its second line is being read", || counts(&h) == (1, 1) && h.seen.lock().unwrap().voices == 2);
    h.hold_cuts(false);
    until("it is silent", || counts(&h) == (0, 1));
    let others: Vec<_> = (40..48).map(|voice| open(h.at, "application/json", with(streamed("another one", voice), few.clone()).to_string().as_bytes())).collect();
    until("all wait", || counts(&h) == (0, 9));
    h.some_steps();
    h.some_steps();
    assert_eq!(h.seen.lock().unwrap().voices, 1 + 4, "that of the scene and three more");
    h.hold_voices(false);
    assert_eq!(told(&read(scene), 2).len(), 2);
    others.into_iter().for_each(|o| assert_eq!(read(o).status, 200));
}

/// Lines with this voice that got a place, by the sound that was made of them.
fn sounds(h: &Host, voice: u16) -> bool {
    h.seen.lock().unwrap().sounded.iter().any(|c| c[0] == voice && c[1] != voice)
}

#[test]
fn later_lines_of_a_streamed_scene_leave_a_place_for_one_that_waits_for_its_voice() {
    // The new voice is that of the first line, or of the second after a short one.
    for ((voices, first), beside_streams) in [([30, 20, 20, 20, 20, 20], "A long one"), ([20, 30, 20, 20, 20, 20], "One")].into_iter().flat_map(|c| [(c, Some(4)), (c, None)]) {
        let h = host_timed(12, 24, Times { beside_streams, ..USUAL });
        assert_eq!(post(&h, line("Hello.", 20)).status, 200);
        h.hold_clips(true);
        let _scene = open_scene(&h, &scene_of(&voices, first));
        let left = if voices[0] == 30 { 3 } else { 2 };
        until("three speak", || counts(&h) == (3, left));
        h.some_steps();
        assert_eq!(counts(&h), (3, left), "the fourth place is that of the line that waits");
        assert!(!sounds(&h, 30));
        h.hold_clips(false);
        until("it speaks beside them", || sounds(&h, 30));
        if beside_streams.is_some() {
            assert_eq!(counts(&h), (4, left - 1));
        } else {
            until("then all speak", || counts(&h) == (3 + left, 0));
        }
    }
}

#[test]
fn lines_of_a_streamed_scene_that_share_a_new_voice_leave_a_place_too() {
    for beside_streams in [Some(4), None] {
        // While the clock stands, the first line has time to spare for the voice of the second.
        let h = host_timed(12, 24, Times { beside_streams, ..HELD });
        h.hold_clips(true);
        let _scene = open_scene(&h, &scene_of(&[30, 31, 30, 30, 30, 30], "A long one"));
        until("the first clip is being read", || h.seen.lock().unwrap().begun == 1);
        h.let_one_clip_through();
        until("three speak", || counts(&h) == (3, 3) && sounds(&h, 30));
        h.some_steps();
        assert_eq!(counts(&h), (3, 3), "the fourth place is that of the second line");
        h.hold_clips(false);
        until("the second speaks beside them", || sounds(&h, 31));
        if beside_streams.is_some() {
            assert_eq!(counts(&h), (4, 2));
        } else {
            until("then all speak", || counts(&h) == (6, 0));
        }
    }
}

#[test]
fn a_line_whose_voice_cannot_be_kept_goes_before_later_ones_that_are_read_ahead() {
    let h = host_timed(4, 8, Times { beside_streams: Some(1), ..HELD });
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    // While the first speaks, which has much sound, the voices of the others are read. There is no memory to keep 77.
    let scene = with(scene_of(&[20, 77, 30], "A long big one"), json!({"max_new_tokens": 30}));
    h.hold_cuts(true);
    let made = open_scene(&h, &scene);
    until("the third is ahead", || h.seen.lock().unwrap().states.len() == 2);
    h.hold_cuts(false);
    until("all three have spoken", || h.seen.lock().unwrap().admitted.len() == 4 && counts(&h) == (0, 0));
    let made = told(&read(made), 3);
    assert!(made.iter().zip([20, 77, 30]).all(|((sound, _), voice)| sound[..2] == i16::to_le_bytes(voice)));
}

#[test]
fn two_scenes_whose_voices_cannot_be_kept_do_not_wait_for_each_other() {
    let h = host_timed(8, 8, Times { beside_streams: Some(1), ..HELD });
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    // Both have a line that is read ahead, behind one that can only be read in a place.
    let limited = |scene| with(scene, json!({"max_new_tokens": 30}));
    h.hold_cuts(true);
    let a = open_scene(&h, &limited(scene_of(&[20, 77, 30], "A long big one")));
    until("its first line speaks", || counts(&h) == (1, 2));
    let b = open_scene(&h, &limited(scene_of(&[77, 31], "One")));
    until("a line of each is ahead", || h.seen.lock().unwrap().states.len() == 3);
    h.hold_cuts(false);
    until("all have spoken", || h.seen.lock().unwrap().admitted.len() == 6 && counts(&h) == (0, 0));
    assert_eq!((told(&read(a), 3).len(), told(&read(b), 2).len()), (3, 2));
}

#[test]
fn a_line_that_loses_its_saved_voice_is_read_although_four_later_ones_are_ahead() {
    let h = host_timed(8, 8, Times { beside_streams: Some(1), ..HELD });
    for voice in [40, 20] {
        assert_eq!(post(&h, line("Hello.", voice)).status, 200);
    }
    let before = h.seen.lock().unwrap().states.len();
    h.hold_cuts(true);
    let scene = open_scene(&h, &with(scene_of(&[40, 20, 30, 31, 32, 33], "A long big one"), json!({"max_new_tokens": 30})));
    until("four voices are read ahead", || h.seen.lock().unwrap().states.len() == before + 4);
    until("the first still speaks", || counts(&h) == (1, 5));
    assert_eq!(delete(&h, json!([reference(&clip_at(20, 0.5, 44_100))])).status, 200);
    h.hold_cuts(false);
    until("all have spoken", || h.seen.lock().unwrap().admitted.len() == 8 && counts(&h) == (0, 0));
    let made = told(&read(scene), 6);
    assert!(made.iter().zip([40, 20, 30, 31, 32, 33]).all(|((sound, _), voice)| sound[..2] == i16::to_le_bytes(voice)));
}

/// Looks at every step of a server that nobody told how many lines speak beside streams. Lines of two clients speak only
/// if there are no more than four, and the first line of a scene that has a slot always goes on. Says in how many steps
/// more than four spoke, and in how many some of them rested.
fn all_rounds_are_right(h: &Host, scenes: &[Vec<String>], what: &str) -> (usize, usize) {
    let (mut wide, mut rested) = (0, 0);
    let scene_of = |text: i32| scenes.iter().position(|s| s.iter().any(|t| mark(t) == text));
    for round in &h.seen.lock().unwrap().rounds {
        let of: Vec<_> = round.iter().map(|l| scene_of(l.0)).collect();
        let alone = of.iter().all(|s| s.is_some() && *s == of[0]);
        assert!(alone || round.len() <= BESIDE_STREAMS, "{what}: {round:?}");
        for scene in scenes {
            let first = scene.iter().find_map(|t| round.iter().find(|l| l.0 == mark(t)));
            assert!(first.is_none_or(|l| l.2), "{what}: the first line rests in {round:?}");
        }
        assert!(round.len() > BESIDE_STREAMS || round.iter().all(|l| l.2), "{what}: {round:?}");
        wide += usize::from(round.iter().filter(|l| l.1 && l.2).count() > BESIDE_STREAMS);
        rested += usize::from(round.iter().any(|l| !l.2));
    }
    (wide, rested)
}

/// Scenes with texts of their own: the first line is long and has little sound, the second has much, the others are long.
fn wide_scene(name: &str) -> (Vec<String>, serde_json::Value) {
    let texts: Vec<_> = (0..14).map(|i| format!("{} {name}{}", ["long", "big", "long"][i.min(2)], (b'a' + i as u8) as char)).collect();
    let body = scene_stream(&texts.iter().map(String::as_str).collect::<Vec<_>>(), json!({"max_new_tokens": 40}));
    (texts, body)
}

#[test]
fn one_streamed_scene_takes_all_slots_and_its_later_lines_rest_without_sound_in_advance() {
    let h = host_timed(12, 24, HELD);
    let (texts, body) = wide_scene("");
    let made = told(&post_scene(&h, &body), 14);
    // The first is cut at 40 frames, as all long ones are.
    assert!(made.iter().enumerate().all(|(i, (_, end))| end["error"]["code"] == "cut" || i == 1 && end["take"].is_object()));
    let (wide, rested) = all_rounds_are_right(&h, &[texts.clone()], "alone");
    assert!(wide >= 30 && rested >= 30, "{wide} steps with many, {rested} with lines that rest");
    let seen = h.seen.lock().unwrap();
    assert_eq!(seen.most, 12);
    let of = |go: bool| seen.rounds.iter().filter(|r| r.len() == 12 && r.iter().all(|l| l.1) && r.iter().all(|l| l.2) == go).count();
    assert!(of(true) > 0 && of(false) > 0);
    // While the first speaks, which has little sound, it speaks alone, and all go on with the sound of the second.
    assert!(seen.rounds.iter().filter(|r| r.iter().any(|l| !l.2)).all(|r| r.iter().filter(|l| l.2).count() == 1));
    drop(seen);
    // With a number that was set, no new line begins beyond it.
    let h = host_timed(12, 24, Times { beside_streams: Some(4), ..HELD });
    assert_eq!(told(&post_scene(&h, &body), 14).len(), 14);
    assert_eq!(all_rounds_are_right(&h, &[texts], "a number"), (0, 0));
    assert_eq!(h.seen.lock().unwrap().most, 4);
}

#[test]
fn lines_of_others_wait_their_turn_beside_a_scene_that_takes_all_slots() {
    let (a, first) = wide_scene("");
    let (b, second) = wide_scene("zz");
    let singles = |h: &Host| (0..5).map(|i| open(h.at, "application/json", with(streamed(&format!("long {i}"), 20), json!({"max_new_tokens": 40})).to_string().as_bytes())).collect::<Vec<_>>();
    for others in ["both scenes at once", "a scene later", "single lines", "single lines before it"] {
        let h = host_timed(12, 48, HELD);
        // Long lines stand before their last frame until all are there, however slow the machine is.
        h.hold_cuts(true);
        let mut clients = if others == "single lines before it" { singles(&h) } else { Vec::new() };
        if !clients.is_empty() {
            until("they speak", || counts(&h) == (4, 1));
        }
        clients.push(open_scene(&h, &first));
        let later = others.ends_with("later") || others == "single lines";
        if later {
            until("the scene has all slots", || counts(&h).0 == 12);
        }
        let waiting = counts(&h).1;
        match others {
            "single lines" => clients.extend(singles(&h)),
            "single lines before it" => {}
            _ => clients.push(open_scene(&h, &second)),
        }
        if later {
            until("the others wait", || counts(&h) == (12, waiting + if others == "single lines" { 5 } else { 14 }));
        }
        h.hold_cuts(false);
        // Everybody is read at once, so that nobody is given up. Single lines are cut, and so break off.
        std::thread::scope(|s| clients.into_iter().for_each(|c| { s.spawn(|| read(c)); }));
        until("all is over", || counts(&h) == (0, 0));
        let (wide, _) = all_rounds_are_right(&h, &[a.clone(), b.clone()], others);
        assert!(wide > 0, "{others}: a scene never had the places for itself");
        let entered: Vec<_> = h.seen.lock().unwrap().entered.iter().map(|e| e.0).collect();
        let at = |t: &str| entered.iter().position(|e| *e == mark(t)).unwrap();
        if later {
            let other = if others == "single lines" { "long 0" } else { b[0].as_str() };
            assert!(a.iter().all(|t| at(t) < at(other)), "{others}: the lines that came first begin first");
        }
    }
}

#[test]
fn health_says_whether_somebody_set_the_lines_beside_a_stream() {
    for (set, number) in [(None, BESIDE_STREAMS), (Some(4), 4), (Some(2), 2)] {
        let shown = health(&host_timed(12, 24, Times { beside_streams: set, ..USUAL })).json();
        assert_eq!((&shown["slots_while_streaming"], &shown["slots_while_streaming_set"]), (&json!(number), &json!(set.is_some())));
    }
}

#[test]
fn a_line_with_a_new_voice_that_came_before_a_scene_is_not_overtaken_by_its_later_lines() {
    let h = host_timed(12, 48, HELD);
    assert_eq!(post(&h, line("Hello.", 50)).status, 200, "the voice of the scene is saved");
    h.hold_clips(true);
    let earlier = open(h.at, "application/json", with(streamed("long before", 30), json!({"max_new_tokens": 40})).to_string().as_bytes());
    until("it waits for its clip", || counts(&h) == (0, 1));
    // No line of the scene ends meanwhile, which would give its place to the next.
    h.hold_cuts(true);
    let texts: Vec<_> = ('a'..='n').map(|c| format!("long {c}")).collect();
    let body = scene_stream(&texts.iter().map(String::as_str).collect::<Vec<_>>(), json!({"max_new_tokens": 40}));
    let mut scene = open_scene(&h, &body);
    first_said(&mut scene);
    until("four of the scene speak", || counts(&h) == (4, 11));
    h.some_steps();
    assert_eq!(counts(&h), (4, 11), "the scene does not take all slots while it waits");
    // Its clip and its voice are ready before a place is free. Otherwise a later line of the scene may go first: the clock stands.
    let read = h.seen.lock().unwrap().states.len();
    h.hold_clips(false);
    until("the older voice is read", || h.seen.lock().unwrap().states.len() > read);
    h.hold_cuts(false);
    std::thread::scope(|s| [earlier, scene].into_iter().for_each(|c| { s.spawn(|| { let _ = std::io::copy(&mut { c }, &mut std::io::sink()); }); }));
    until("all is over", || counts(&h) == (0, 0));
    let entered: Vec<_> = h.seen.lock().unwrap().entered.iter().map(|e| e.0).collect();
    let at = |t: &str| entered.iter().position(|e| *e == mark(t)).unwrap();
    assert!(at("long before") < at(&texts[4]), "{entered:?}");
    assert!(all_rounds_are_right(&h, &[texts], "after it").1 > 0, "then the scene takes them, and lines rest");
}

#[test]
fn a_scene_does_not_take_all_slots_while_one_of_its_lines_reads_a_new_voice() {
    let h = host_timed(12, 24, HELD);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.hold_voices(true);
    let _scene = open_scene(&h, &scene_of(&[20, 30, 20, 20, 20, 20], "A long one"));
    until("the second line reads its voice in the fourth place", || counts(&h) == (4, 2));
    h.some_steps();
    assert_eq!(counts(&h), (4, 2), "the others wait until it is read");
    h.hold_voices(false);
    until("then all speak", || counts(&h) == (6, 0));
}

#[test]
fn a_scene_takes_all_slots_only_when_it_is_heard_and_leaves_them_with_its_client() {
    let h = host_timed(12, 24, HELD);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    let from = h.seen.lock().unwrap().rounds.len();
    // No line ends before its client leaves, however late this thread looks.
    h.hold_cuts(true);
    let scene = open_scene(&h, &scene_of(&[20; 12], "A long one"));
    until("all speak and some have rested", || counts(&h) == (12, 0) && h.seen.lock().unwrap().rounds[from..].iter().any(|r| r.iter().any(|l| !l.2)));
    {
        // The step in which a prompt is done, and those before it, come before any sound.
        let seen = h.seen.lock().unwrap();
        let before: Vec<_> = seen.rounds[from..].iter().take_while(|r| r.iter().all(|l| !l.1)).map(Vec::len).collect();
        assert!(!before.is_empty() && before.iter().all(|&n| n <= BESIDE_STREAMS), "nobody hears it yet: {before:?}");
    }
    drop(scene);
    until("all have left", || counts(&h) == (0, 0));
    assert_eq!(h.seen.lock().unwrap().dropped, 12);
    h.hold_cuts(false);
    let next = scene_stream(&["One"; 14], json!({}));
    assert!(told(&post_scene(&h, &next), 14).iter().all(|(_, end)| end["take"].is_object()), "and all slots are free");
}

#[test]
fn a_scene_with_many_lines_leaves_time_to_read_the_clip_of_another_client() {
    // Without a free slot its voice cannot be read anyway.
    for slots in [12, 8] {
        let h = host_timed(slots, 48, HELD);
        // The clip of half a second takes 100 ms, so one of 2.5 s needs half a second in advance.
        h.hold_clips(true);
        let first = open(h.at, "application/json", line("Hello.", 50).to_string().as_bytes());
        until("its clip is being read", || h.seen.lock().unwrap().begun == 1);
        h.passes(Duration::from_millis(100));
        h.hold_clips(false);
        assert_eq!(read(first).status, 200);
        // Every line makes one frame and stands before its second. That of the first is the only one that is heard.
        h.hold_cuts(true);
        let texts = ["big one", "long b", "long c", "long d", "long e", "long f", "long g", "long h"];
        let scene = open_scene(&h, &scene_stream(&texts, json!({"max_new_tokens": 2})));
        let scene = std::thread::spawn(move || read(scene));
        until("all speak", || counts(&h) == (8, 0));
        let sound = Duration::from_secs(1) * BIG_FRAME as u32 / SAMPLE_RATE;
        h.passes(sound - Duration::from_millis(400));
        let rest = || h.seen.lock().unwrap().rounds.last().unwrap().iter().filter(|l| !l.2).count();
        h.some_steps();
        assert_eq!(rest(), 0, "400 ms are enough for all");
        let body = with(streamed("other", 30), json!({"references": [reference(&clip_at(30, 2.5, 44_100))]}));
        let other = open(h.at, "application/json", body.to_string().as_bytes());
        until("it waits", || counts(&h) == (8, 1));
        h.some_steps();
        assert_eq!(rest(), if slots == 12 { 7 } else { 0 }, "{slots} slots");
        assert_eq!(h.seen.lock().unwrap().begun, 1, "the clip is not read yet");
        h.passes(Duration::from_millis(200));
        h.some_steps();
        assert_eq!(rest(), 7, "200 ms are not enough for all");
        h.hold_cuts(false);
        assert_eq!((scene.join().unwrap().status, read(other).status), (200, 200));
        assert_eq!(h.seen.lock().unwrap().begun, 2);
    }
}

/// A long stream of another client that speaks until `hold_cuts` ends.
fn someone_speaks(h: &Host) -> TcpStream {
    assert_eq!(post(h, line("Hello.", 20)).status, 200, "voice 20 is saved");
    h.hold_cuts(true);
    let other = open(h.at, "application/json", with(streamed("a long other", 20), json!({"max_new_tokens": 30})).to_string().as_bytes());
    until("it is heard", || counts(h) == (1, 0) && h.seen.lock().unwrap().sounded.iter().any(|c| c[1] == mark("a long other") as u16));
    other
}

/// Voices that had been read when a line with this text got its place.
fn voices_before(h: &Host, text: &str) -> Option<usize> {
    let seen = h.seen.lock().unwrap();
    seen.entered.iter().position(|e| e.0 == mark(text)).map(|at| seen.voices_at[at])
}

#[test]
fn a_second_scene_begins_only_when_all_its_new_voices_are_read() {
    // New voices in later lines, in the first one too, and more than are read together, also behind many saved ones.
    for voices in [&[20, 30, 20, 31][..], &[30, 20, 31], &[30, 30, 31, 30], &[20, 30, 31, 32, 33, 34, 35], &[30, 31, 32, 33, 34, 35, 36, 37, 38], &[20, 20, 20, 20, 20, 20, 30]] {
        let h = host_timed(12, 24, HELD);
        let other = someone_speaks(&h);
        let before = h.seen.lock().unwrap().states.len();
        h.hold_voices(true);
        let scene = open_scene(&h, &with(scene_of(voices, "One"), json!({"max_new_tokens": 30})));
        until("its voices are being read", || h.seen.lock().unwrap().voices > before);
        h.some_steps();
        assert_eq!(counts(&h), (1, voices.len() as u64), "{voices:?}: it waits");
        h.hold_voices(false);
        until("it speaks", || voices_before(&h, "One").is_some());
        let new = voices.iter().filter(|v| **v != 20).collect::<std::collections::BTreeSet<_>>().len();
        assert_eq!(voices_before(&h, "One"), Some(before + new), "{voices:?}: all are read before the first line has a place");
        h.hold_cuts(false);
        std::thread::scope(|s| { s.spawn(|| read(other)); assert_eq!(told(&read(scene), voices.len()).len(), voices.len()); });
        assert!(h.seen.lock().unwrap().most_voices <= 4, "no more are read together than before");
    }
}

#[test]
fn a_scene_waits_for_no_voice_if_it_has_no_need() {
    let begins = |h: &Host, scene: &serde_json::Value, speaking: u64, what: &str| {
        h.hold_voices(true);
        let scene = open_scene(h, scene);
        until(what, || voices_before(h, "One").is_some() && counts(h).0 > speaking);
        h.hold_voices(false);
        scene
    };
    // Saved voices only, beside a stream.
    let h = host_timed(12, 24, HELD);
    let _other = someone_speaks(&h);
    let _scene = begins(&h, &scene_of(&[20; 4], "One"), 1, "with saved voices it begins");
    // Alone.
    let h = host_timed(12, 24, HELD);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    let _scene = begins(&h, &scene_of(&[20, 30, 31], "One"), 0, "alone it begins");
}

#[test]
fn a_scene_waits_for_its_voices_beside_lines_that_are_no_streams_too() {
    let h = host_timed(12, 24, HELD);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.hold_cuts(true);
    let _other = open(h.at, "application/json", with(line("a long other", 20), json!({"max_new_tokens": 30})).to_string().as_bytes());
    until("it speaks", || counts(&h) == (1, 0));
    let before = h.seen.lock().unwrap().states.len();
    h.hold_voices(true);
    let _scene = open_scene(&h, &with(scene_of(&[20, 30, 31], "One"), json!({"max_new_tokens": 30})));
    until("its voices are being read", || h.seen.lock().unwrap().voices > before);
    h.some_steps();
    assert_eq!(counts(&h), (1, 3), "it waits");
    h.hold_voices(false);
    until("it speaks", || voices_before(&h, "One").is_some());
    assert_eq!(voices_before(&h, "One"), Some(before + 2));
}

#[test]
fn of_two_scenes_that_begin_together_the_later_one_waits_for_its_voices() {
    let h = host_timed(12, 24, HELD);
    h.hold_clips(true);
    let scene = |voices: &[u16], first: &str| open_scene(&h, &with(scene_of(voices, first), json!({"max_new_tokens": 30})));
    let _first = scene(&[30], "One");
    // Its first line has the same voice, so both could begin in the same step.
    let _second = scene(&[30, 31, 32, 33, 34], "Two");
    until("both wait for their clips", || counts(&h) == (0, 6));
    h.hold_voices(true);
    h.hold_cuts(true);
    h.hold_clips(false);
    until("the first begins", || counts(&h).0 > 0);
    h.some_steps();
    assert_eq!(counts(&h), (1, 5), "only the first");
    h.hold_voices(false);
    until("both speak", || voices_before(&h, "Two").is_some());
    assert!(voices_before(&h, "Two").unwrap() >= 5);
}

#[test]
fn a_scene_that_waits_for_voices_does_not_wait_for_ever() {
    let scene = |voices: &[u16]| with(scene_of(voices, "One"), json!({"max_new_tokens": 30}));
    let host = || { let h = host_timed(12, 24, HELD); let other = someone_speaks(&h); (h, other) };
    let waits = |h: &Host, lines: u64| { until("it is there", || counts(h) == (1, lines)); h.some_steps(); assert_eq!(counts(h), (1, lines), "it waits"); };
    // The other line comes to its end, or its client leaves: then it begins at once.
    for leaves in [false, true] {
        let (h, other) = host();
        h.hold_voices(true);
        let _scene = open_scene(&h, &scene(&[20, 30, 20]));
        waits(&h, 3);
        if leaves { drop(other) } else { h.hold_cuts(false); assert!(read(other).status == 200) }
        until("it begins although no voice is read", || voices_before(&h, "One").is_some());
    }
    // A clip that is never ready: it waits 7.5 s, once, and then begins as it did before.
    let (h, _other) = host();
    h.hold_clips(true);
    let _scene = open_scene(&h, &scene(&[20, 30, 20, 31]));
    waits(&h, 4);
    h.passes(Duration::from_millis(7400));
    h.some_steps();
    assert_eq!(counts(&h), (1, 4), "not yet 7.5 s");
    h.passes(Duration::from_millis(200));
    until("it begins, and leaves a place for the second line", || counts(&h) == (3, 2) && voices_before(&h, "One").is_some());
    // A clip that cannot be read, and voices for which there is no memory.
    for voices in [&[20, 55, 20][..], &[20, 77, 20], &[77, 20, 77, 30]] {
        let (h, _other) = host();
        let _scene = open_scene(&h, &scene(voices));
        until(&format!("{voices:?}: it begins"), || voices_before(&h, "One").is_some());
    }
    // Its own client leaves, and the slots are free for others.
    let (h, _other) = host();
    h.hold_voices(true);
    let gone = open_scene(&h, &scene(&[20, 30, 20]));
    waits(&h, 3);
    drop(gone);
    until("it has left", || counts(&h) == (1, 0));
    h.hold_voices(false);
    let _three: Vec<_> = (0..3).map(|i| open(h.at, "application/json", streamed(&format!("a long one {i}"), 20).to_string().as_bytes())).collect();
    until("all four places are used", || counts(&h) == (4, 0));
}

#[test]
fn the_time_that_a_scene_waits_for_voices_does_not_begin_again() {
    let h = host_timed(12, 24, Times { beside_streams: Some(2), ..HELD });
    let other = someone_speaks(&h);
    h.hold_clips(true);
    let _older = open(h.at, "application/json", with(streamed("a long older one", 40), json!({"max_new_tokens": 30})).to_string().as_bytes());
    until("the older one is there", || counts(&h) == (1, 1));
    let _scene = open_scene(&h, &with(scene_of(&[20, 30], "One"), json!({"max_new_tokens": 30})));
    until("the scene is there", || counts(&h) == (1, 3));
    h.some_steps();
    h.passes(Duration::from_millis(7400));
    // The scene has the only free place, so the older one waits although its voice is read now.
    h.let_one_clip_through();
    h.some_steps();
    assert_eq!(counts(&h), (1, 3));
    drop(other);
    until("the older one speaks and the scene still waits", || counts(&h) == (1, 2) && voices_before(&h, "a long older one").is_some());
    h.some_steps();
    assert_eq!(voices_before(&h, "One"), None);
    h.passes(Duration::from_millis(200));
    until("the scene begins", || voices_before(&h, "One").is_some());
}

#[test]
fn a_scene_with_many_new_voices_takes_no_saved_voice_from_a_line_that_waits() {
    let h = host_timed(12, 48, HELD);
    let _other = someone_speaks(&h);
    assert_eq!(post(&h, line("Hello.", 21)).status, 200);
    let stream = |text: &str, voice| open(h.at, "application/json", with(streamed(text, voice), json!({"max_new_tokens": 30})).to_string().as_bytes());
    let _two = [stream("a long second", 20), stream("a long third", 20)];
    until("three speak", || counts(&h) == (3, 0));
    let states = || h.seen.lock().unwrap().states.len();
    let (before, read) = (states(), h.seen.lock().unwrap().voices);
    h.hold_voices(true);
    let _scene = open_scene(&h, &with(scene_of(&(30..46).collect::<Vec<_>>(), "One"), json!({"max_new_tokens": 6})));
    until("the scene has the fourth place", || counts(&h) == (3, 16) && h.seen.lock().unwrap().voices > read);
    let _waits = stream("a long last one", 21);
    until("a line with a saved voice waits", || counts(&h) == (3, 17));
    h.some_steps();
    h.hold_voices(false);
    until("all new voices are read", || states() >= before + 16);
    h.hold_cuts(false);
    until("all are over", || counts(&h) == (0, 0));
    assert_eq!(states(), before + 16, "the saved voice is not read again");
}

#[test]
fn a_scene_that_waits_for_voices_keeps_no_more_of_them_in_memory_than_other_lines() {
    let h = host_timed(12, 48, HELD);
    let _other = someone_speaks(&h);
    // As many saved voices as the server keeps.
    let saved: Vec<u16> = (80..96).collect();
    saved.iter().for_each(|&v| assert_eq!(post(&h, line("Hello.", v)).status, 200));
    h.hold_voices(true);
    let _scene = open_scene(&h, &with(scene_of(&(30..46).collect::<Vec<_>>(), "One"), json!({"max_new_tokens": 6})));
    until("it is there", || counts(&h) == (1, 16));
    h.some_steps();
    // Lines wait for each of the saved ones.
    let _later = open_scene(&h, &with(scene_of(&saved, "Two"), json!({"max_new_tokens": 6})));
    until("the other scene is there", || counts(&h) == (1, 32));
    h.hold_voices(false);
    until("it begins", || voices_before(&h, "One").is_some());
    h.hold_cuts(false);
    until("all are over", || counts(&h) == (0, 0));
    // 16 that are saved, 4 of lines that wait, and the one that a line has just read with its text.
    let most = h.seen.lock().unwrap().most_states;
    assert!(most <= 21, "{most} voices in memory");
}

#[test]
fn two_scenes_that_wait_for_voices_beside_a_third_both_begin() {
    for voices in [&[20, 30, 31, 32][..], &[20, 30, 31, 32, 33, 34], &[20, 77, 30]] {
        let h = host_timed(12, 48, HELD);
        let _other = someone_speaks(&h);
        h.hold_voices(true);
        let named = |name: &str, more: u16| {
            let voices: Vec<_> = voices.iter().map(|&v| if matches!(v, 20 | 77) { v } else { v + more }).collect();
            with(scene_of(&voices, name), json!({"max_new_tokens": 6}))
        };
        let _first = open_scene(&h, &named("One", 0));
        until("the first is there", || counts(&h) == (1, voices.len() as u64));
        let _second = open_scene(&h, &named("Two", 10));
        until("both are there", || counts(&h) == (1, 2 * voices.len() as u64));
        h.some_steps();
        assert_eq!(counts(&h).0, 1);
        h.hold_voices(false);
        h.hold_cuts(false);
        until("both begin", || voices_before(&h, "One").is_some() && voices_before(&h, "Two").is_some());
        let entered: Vec<_> = h.seen.lock().unwrap().entered.iter().map(|e| e.0).collect();
        assert!(entered.iter().position(|e| *e == mark("One")) < entered.iter().position(|e| *e == mark("Two")), "the older one first");
    }
}

#[test]
fn a_scene_that_waits_for_voices_keeps_its_place() {
    let h = host_timed(12, 24, HELD);
    let _other = someone_speaks(&h);
    let single = |text: &str| open(h.at, "application/json", with(streamed(text, 20), json!({"max_new_tokens": 30})).to_string().as_bytes());
    let _two = [single("a long b"), single("a long c")];
    until("three speak", || counts(&h) == (3, 0));
    h.hold_voices(true);
    let _scene = open_scene(&h, &scene_of(&[20, 30], "One"));
    until("it waits", || counts(&h) == (3, 2));
    h.some_steps();
    let _later = single("a long d");
    until("a later one is there", || counts(&h) == (3, 3));
    h.some_steps();
    assert_eq!(counts(&h), (3, 3), "nobody takes the place meanwhile, as if the scene spoke");
    h.hold_voices(false);
    until("the scene takes it", || counts(&h) == (4, 2) && voices_before(&h, "One").is_some());
}

#[test]
fn a_scene_does_not_take_all_slots_while_another_waits_for_voices_in_a_place() {
    let h = host_timed(12, 24, HELD);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.hold_clips(true);
    h.hold_cuts(true);
    let first = with(scene_of(&[20, 30, 20, 20, 20, 20, 20, 20], "a long big one"), json!({"max_new_tokens": 30}));
    let _first = open_scene(&h, &first);
    until("three speak, and the fourth place is that of the second line", || counts(&h) == (3, 5));
    let _second = open_scene(&h, &with(scene_of(&[20, 31, 20], "Two"), json!({"max_new_tokens": 30})));
    until("the second scene waits", || counts(&h) == (3, 8));
    h.some_steps();
    h.let_one_clip_through();
    until("the voice of the first scene is read", || h.seen.lock().unwrap().states.len() == 2);
    h.some_steps();
    assert_eq!(counts(&h), (3, 8), "the fourth place is that of the second scene now");
    h.hold_clips(false);
    until("it begins", || voices_before(&h, "Two").is_some());
}

/// Many small cases: one or two scenes and a line of another client, with few places. All has to end, and a line that
/// gets a place leaves one for every earlier line of its scene that gets its own later.
#[test]
fn no_mix_of_scenes_stands_still_or_takes_the_place_of_an_earlier_line() {
    let (wide, rested) = (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicUsize::new(0));
    let run = |case: u32| {
        let mut state = case.wrapping_mul(2_654_435_761) | 1;
        let mut any = |n: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) % n
        };
        let places = 1 + case as usize % 4;
        // In a third of them nobody set a number, so a scene alone may take all slots.
        let set = case % 3 > 0;
        let places = if set { places } else { BESIDE_STREAMS };
        let slots = places + any(4) as usize;
        let h = host_timed(slots, 24, Times { beside_streams: set.then_some(places), ..LISTENS });
        assert_eq!(post(&h, line("Hello.", 20)).status, 200);
        h.hold_clips(any(2) == 0);
        let (mut texts, mut clients, mut names) = (Vec::new(), Vec::new(), 'a'..='z');
        let mut many = false;
        for _ in 0..1 + any(2) {
            // Saved, new, new for several lines, and one that cannot be kept. Some scenes have as many new ones as are read
            // ahead at most, behind two that are saved.
            let has_many = any(4) == 0;
            many |= has_many;
            let voices: Vec<_> = if has_many { vec![20, 20, 30, 31, 32, 33] } else { (0..2 + any(5) as u16).map(|i| [20, 30 + i, 40, 77][any(4) as usize]).collect() };
            let own: Vec<_> = voices.iter().map(|_| format!("{}{}{}", ["", "long"][any(2) as usize | has_many as usize], ["", "big"][(!set && any(4) == 0) as usize], names.next().unwrap())).collect();
            let characters: Vec<_> = voices.iter().enumerate().map(|(i, v)| character(&i.to_string(), *v)).collect();
            let lines: Vec<_> = own.iter().enumerate().map(|(i, t)| json!({"character": i.to_string(), "input": t})).collect();
            clients.push(open_scene(&h, &json!({"characters": characters, "lines": lines, "return": "stream", "max_new_tokens": if has_many { 20 } else { 9 }})));
            texts.push(own);
            if any(3) == 0 {
                let body = with(streamed("z", [20, 31, 77][any(3) as usize]), json!({"stream": any(2) == 0}));
                clients.push(open(h.at, "application/json", body.to_string().as_bytes()));
            }
        }
        if any(4) == 0 {
            read_head(&mut clients[0]);
            clients.remove(0);
        }
        if h.seen.lock().unwrap().hold.is_some() {
            h.some_health(any(3));
            h.hold_clips(false);
        }
        if any(2) == 0 {
            // The voice that some of the lines count on goes.
            let read = || h.seen.lock().unwrap().states.len() > 4 || counts(&h) == (0, 0);
            if many { until("the new ones are read, or all is over", read) } else { h.some_health(any(12)) }
            assert_eq!(delete(&h, json!([reference(&clip_at(20, 0.5, 44_100))])).status, 200);
        }
        until(&format!("case {case} ends"), || counts(&h) == (0, 0));
        clients.into_iter().for_each(|c| assert!(read(c).whole, "case {case}"));
        until(&format!("case {case} ends"), || counts(&h) == (0, 0));
        let entered = h.seen.lock().unwrap().entered.clone();
        let places = if set { places } else {
            let seen = all_rounds_are_right(&h, &texts, &format!("case {case}"));
            wide.fetch_add(seen.0, Ordering::Relaxed);
            rested.fetch_add(seen.1, Ordering::Relaxed);
            slots
        };
        for scene in &texts {
            for (i, text) in scene.iter().enumerate() {
                let Some(at) = entered.iter().position(|e| e.0 == mark(text)) else { continue };
                let later = scene[..i].iter().filter(|t| entered[at..].iter().any(|e| e.0 == mark(t))).count();
                assert!(places >= entered[at].1 + later, "case {case}: {text} of {scene:?}, {places} places, {entered:?}");
            }
        }
    };
    let next = std::sync::atomic::AtomicU32::new(0);
    std::thread::scope(|scope| for _ in 0..8 {
        scope.spawn(|| while let case @ 0..400 = next.fetch_add(1, Ordering::Relaxed) { run(case) });
    });
    let (wide, rested) = (wide.into_inner(), rested.into_inner());
    println!("many lines at once in {wide} steps, some rested in {rested}");
    assert!(wide > 0 && rested > 0, "the cases do not show it");
}

#[test]
fn a_client_that_leaves_a_streamed_scene_before_its_first_sound_ends_it() {
    let h = host();
    h.hold_voices(true);
    let mut tcp = open_scene(&h, &scene_of(&[30, 31, 30, 31, 30, 31, 30, 31], "A long one"));
    assert!(read_head(&mut tcp).starts_with("HTTP/1.1 200"));
    until("all are there", || { let (speaking, waiting) = counts(&h); speaking + waiting == 8 });
    assert!(h.seen.lock().unwrap().sounded.is_empty());
    drop(tcp);
    until("none is left", || counts(&h) == (0, 0));
    h.hold_voices(false);
    until("all eight places are free", || post_scene(&h, &with(scene_of(&[20; 8], "One"), json!({"max_new_tokens": 3}))).status == 200);
}

#[test]
fn a_stream_of_another_client_still_limits_the_time_of_a_scene() {
    let h = host_timed(4, 4, HELD);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    let _stream = open(h.at, "application/json", streamed("A long one", 20).to_string().as_bytes());
    let last = || *h.seen.lock().unwrap().prompts.last().unwrap();
    until("it has sound", || last() < Duration::MAX);
    h.hold_voices(true);
    let read = h.seen.lock().unwrap().voices;
    let _scene = open_scene(&h, &scene_of(&[30, 20], "A long one"));
    until("the voice of the first line is being read", || h.seen.lock().unwrap().voices > read);
    let from = steps(&h);
    until("some steps", || steps(&h) > from + 5);
    assert!(h.seen.lock().unwrap().prompts[from..].iter().all(|&t| t < Duration::MAX), "somebody hears the other stream");
}

/// Only the line of a scene that is played now decides how much time there is, with the sound before it.
#[test]
fn lines_of_a_streamed_scene_that_nobody_hears_yet_do_not_limit_the_time() {
    let h = host_timed(4, 4, HELD);
    for voice in [50, 21] {
        assert_eq!(post(&h, line("Hello.", voice)).status, 200);
    }
    let sound = |frames: usize| Duration::from_secs(1) * (frames * FRAME) as u32 / SAMPLE_RATE;
    let last = || *h.seen.lock().unwrap().prompts.last().unwrap();
    let scene = |first: serde_json::Value| {
        let lines = json!([{"character": "Brann", "input": "One"}, {"character": "Oda", "input": "A long one"}]);
        with(scene_stream(&["x"], json!({})), json!({"characters": [first, character("Oda", 50)], "lines": lines}))
    };
    // The first line has a new voice, which is not read yet, while the second speaks.
    h.hold_voices(true);
    let from = steps(&h);
    let waits = open_scene(&h, &scene(character("Brann", 30)));
    until("the second has much sound", || h.seen.lock().unwrap().sounded.iter().filter(|c| c[0] == 50 && c[1] == mark("A long one") as u16).count() > 30);
    assert!(h.seen.lock().unwrap().prompts[from..].iter().all(|&t| t == Duration::MAX), "nobody hears it");
    h.hold_voices(false);
    // When the first is over, the player has its five frames and all that the second made meanwhile.
    until("the second is heard", || last() > sound(5 + 30) && last() < Duration::MAX);
    drop(waits);
    until("it is over", || counts(&h) == (0, 0));
    // Both speak at once. While the first does, its sound alone counts, and then that of both together.
    let from = steps(&h);
    let both = open_scene(&h, &scene(character("Brann", 21)));
    let limited = || h.seen.lock().unwrap().prompts[from..].iter().copied().filter(|&t| t < Duration::MAX).collect::<Vec<_>>();
    until("the second is heard", || limited().last().is_some_and(|&t| t > sound(20)));
    // The fifth frame comes with the end of its line. How much the second has then depends on when it came.
    let mut seen = limited();
    seen.dedup();
    assert_eq!(seen[..4], [1, 2, 3, 4].map(|n| sound(1) * n));
    assert!(seen[4] >= sound(5));
    drop(both);
    until("it is over", || counts(&h) == (0, 0));
    // The turn is that of a line which cannot speak before its voice is read. Nobody hears the third meanwhile.
    h.hold_voices(true);
    let lines = json!([{"character": "Brann", "input": "One"}, {"character": "New", "input": "Two"}, {"character": "Oda", "input": "A long one"}]);
    let _waits = open_scene(&h, &with(scene_stream(&["x"], json!({})), json!({"characters": [character("Brann", 21), character("Oda", 50), character("New", 31)], "lines": lines})));
    let begun = h.seen.lock().unwrap().sounded.len();
    until("the first is over and the third has much sound", || h.seen.lock().unwrap().sounded.len() > begun + 30);
    let from = steps(&h);
    until("some steps", || steps(&h) > from + 5);
    assert!(h.seen.lock().unwrap().prompts[from + 1..].iter().all(|&t| t == Duration::MAX), "the voice of the second is read as fast as it can be");
}

#[test]
fn few_lines_speak_while_one_is_a_stream() {
    let h = host_with(12, 24);
    let whole = line("A long one", 20).to_string();
    let stream = with(line("A long one", 20), json!({"stream": true, "response_format": "pcm"})).to_string();
    let send = |body: &str| open(h.at, "application/json", body.as_bytes());
    let speak = |n: u64, waiting: u64| {
        until(&format!("{n} speak and {waiting} wait"), || counts(&h) == (n, waiting));
        h.some_steps();
        assert_eq!(counts(&h), (n, waiting), "and it stays so");
    };
    let mut lines: Vec<_> = (0..8).map(|_| send(&whole)).collect();
    speak(8, 0);
    let mut streams = vec![send(&stream)];
    speak(8, 1);
    lines.push(send(&whole));
    speak(8, 2);
    lines.drain(..3);
    speak(5, 2);
    lines.drain(..2);
    speak(4, 1);
    streams[0].set_nonblocking(false).unwrap();
    assert!(read_head(&mut streams[0]).contains("x-fuego-play-after-ms: 250"));
    // Without a stream all slots are used again.
    drop(streams);
    speak(4, 0);
    let more: Vec<_> = (0..10).map(|_| send(&whole)).collect();
    speak(12, 2);
    drop((lines, more));
}

/// The head of an answer that goes on.
fn read_head(tcp: &mut TcpStream) -> String {
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        let mut byte = [0];
        tcp.read_exact(&mut byte).unwrap();
        head.extend(byte);
    }
    String::from_utf8(head).unwrap()
}

#[test]
fn saved_voices_do_not_overtake_a_new_one_for_ever() {
    for (overtaken, first) in [(FOR_EVER, 11), (Duration::ZERO, 10)] {
        let h = host_timed(4, 4, Times { waits: Waits { overtaken, ..WAITS }, ..USUAL });
        // A stream without time to spare, so that the new voice is not read.
        let mut stream = open(h.at, "application/json", streamed("A long one", 20).to_string().as_bytes());
        stream.read_exact(&mut [0; 200]).unwrap();
        let limited = |voice, frames: usize| with(line("Hello.", voice), json!({"max_new_tokens": frames}));
        let new = sent(&h, limited(30, 10), 2);
        let saved = open(h.at, "application/json", limited(20, 11).to_string().as_bytes());
        if overtaken.is_zero() {
            until("both wait", || health(&h).json()["waiting"] == 2);
        } else {
            until("the saved voice speaks", || h.seen.lock().unwrap().limits.len() == 2);
            until("only the new one waits", || health(&h).json()["waiting"] == 1);
        }
        drop(stream);
        for one in [new, saved] {
            assert_eq!(read(one).status, 200);
        }
        assert_eq!(h.seen.lock().unwrap().limits[1], first);
    }
}

#[test]
fn new_voices_are_read_together_but_few_beside_streams() {
    // Lines that enter together, and their voices. A stream does not wait for the clips of others: the first and the
    // last line enter with the first clip, and two more fill the places beside streams.
    for (stream, enter, together) in [(false, 7, 6), (true, 4, 3)] {
        let h = host_that_gathers();
        h.hold_clips(true);
        h.hold_voices(true);
        let voices = [30, 40, 50, 60, 70, 80, 30];
        let all: Vec<_> = voices.iter().enumerate().map(|(i, &voice)| sent(&h, if stream { streamed("Hello.", voice) } else { line("Hello.", voice) }, i as u64 + 1)).collect();
        if stream {
            h.let_one_clip_through();
            until("two lines enter", || starts(&h).len() == 2);
        }
        h.hold_clips(false);
        until("they enter", || starts(&h).len() == enter);
        h.some_steps();
        assert_eq!((starts(&h).len(), h.seen.lock().unwrap().voices), (enter, together), "lines and voices that are read, streams: {stream}");
        h.hold_voices(false);
        for (one, voice) in all.into_iter().zip(voices) {
            assert_eq!(read(one).spoken(5).0, voice as i16);
        }
        let seen = h.seen.lock().unwrap();
        assert!(seen.voices == 6 && seen.most_voices <= if stream { BESIDE_STREAMS } else { 6 }, "{} voices, {} together", seen.voices, seen.most_voices);
    }
}

#[test]
fn lines_with_the_same_new_voice_wait_for_one_reading() {
    // Voice 77 cannot be kept, so it is read once more for the two lines that came later, for both together.
    for (voice, readings) in [(30, 1), (77, 2)] {
        let h = host_with(12, 12);
        h.hold_voices(true);
        let first = open(h.at, "application/json", line("Hello.", voice).to_string().as_bytes());
        until("its voice is being read", || h.seen.lock().unwrap().voices == 1);
        let later = [2, 3].map(|n| sent(&h, line("Hello.", voice), n));
        h.some_steps();
        assert_eq!((counts(&h), h.seen.lock().unwrap().voices), ((1, 2), 1), "they wait for voice {voice}");
        h.hold_voices(false);
        for one in std::iter::once(first).chain(later) {
            assert_eq!(read(one).spoken(5).0, voice as i16);
        }
        assert_eq!(h.seen.lock().unwrap().voices, readings, "voice {voice}");
    }
}

#[test]
fn a_client_that_leaves_while_its_voice_is_read_frees_the_slot() {
    let h = host_with(1, 4);
    h.hold_voices(true);
    let left = open(h.at, "application/json", line("Hello.", 30).to_string().as_bytes());
    until("its voice is being read", || h.seen.lock().unwrap().voices == 1);
    drop(left);
    until("it is dropped half read", || h.seen.lock().unwrap().dropped == 1);
    h.hold_voices(false);
    assert_eq!(post(&h, line("Hello.", 40)).spoken(5).0, 40);
    assert_eq!(h.seen.lock().unwrap().voices, 2);
}

#[test]
fn a_voice_that_fails_does_not_take_the_others_with_it() {
    let h = host_that_gathers();
    h.hold_clips(true);
    let voices = [30, 66, 40, 50];
    let all: Vec<_> = voices.iter().enumerate().map(|(i, &voice)| sent(&h, line("Hello.", voice), i as u64 + 1)).collect();
    h.hold_clips(false);
    for (voice, a) in voices.into_iter().zip(all.into_iter().map(read)) {
        if voice == 66 { assert_eq!((a.status, a.code().as_str()), (500, "engine_error")) } else { assert_eq!(a.spoken(5).0, voice as i16) }
    }
    assert_eq!(h.seen.lock().unwrap().most_voices, 4, "they were read together");
}

#[test]
fn only_names_of_this_machine_are_answered() {
    let h = host();
    let ask = |host: &str| { let mut tcp = TcpStream::connect(h.at).unwrap(); write!(tcp, "GET /health HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").unwrap(); read(tcp).status };
    assert_eq!(["localhost:80", "127.0.0.1", "[::1]:8080", "LOCALHOST"].map(ask), [200; 4]);
    assert_eq!(["evil.example", "127.0.0.1.evil.example", "10.0.0.1:80", "localhost.evil.example"].map(ask), [403; 4]);
}

#[test]
fn mapped_loopback_is_this_machine() {
    let addr = "[::ffff:127.0.0.1]:8080".parse::<SocketAddr>().unwrap();
    assert!(is_local(addr.ip()));
    assert_eq!(listener_start(addr), (format!("http://{addr}"), None));
    assert!(is_this_machine("[::ffff:127.0.0.1]:8080"));
}

#[test]
fn mapped_non_loopback_is_not_this_machine() {
    let addr = "[::ffff:192.0.2.1]:8080".parse::<SocketAddr>().unwrap();
    assert!(!is_local(addr.ip()));
    assert!(listener_start(addr).1.is_some());
    assert!(!is_this_machine("[::ffff:192.0.2.1]:8080"));
}

#[test]
fn it_binds_to_this_machine_unless_told_otherwise() {
    let read = |more: &[&str]| Options::read(&[&["--model-dir", "m", "--codec-dir", "c"], more].concat().iter().map(|s| s.to_string()).collect::<Vec<_>>());
    let usual = read(&[]).unwrap();
    assert_eq!(usual.beside_streams, None);
    assert_eq!((usual.bind.as_str(), usual.slots, usual.queue, usual.voice_minutes), ("127.0.0.1:8080", 12, 24, 15));
    assert_eq!(IDLE, Duration::from_secs(30));
    assert_eq!([&[][..], &["--prompt-products", "per-piece"], &["--prompt-products", "joined"]].map(|a| read(a).unwrap().joined), [false, false, true]);
    assert_eq!(read(&["--bind", "0.0.0.0:1", "--voice-minutes", "3"]).map(|o| (o.bind, o.voice_minutes)), Ok(("0.0.0.0:1".into(), 3)));
    assert_eq!(read(&["--bind", "localhost:8080", "--bind", "[::1]:8081"]).unwrap().bind, "[::1]:8081");
    let bad: &[&[&str]] = &[
        &["--slots", "13"], &["--slots", "0"], &["--queue", "x"], &["--what", "1"], &["--bind"],
        &["--bind", "localhost"], &["--bind", ":8080"], &["--bind", "999.999.999.999:8000"],
        &["--bind", "[::1]:bad"], &["--model-dir", ""], &["--codec-dir", ""], &["--max-seq", "0"],
        &["--prompt-products", "x"], &["--queue"], &["--model-dir", "--codec-dir", "c"], &["--unknown"],
    ];
    for &bad in bad {
        assert!(read(bad).is_err(), "{bad:?}");
    }
    assert_eq!(read(&["--model-dir", "m", "--codec-dir", "c", "--bind", "localhost:8080"]).unwrap().bind, "localhost:8080");
    assert_eq!(read(&["--unknown"]).unwrap_err(), "unknown option \"--unknown\"");
    assert_eq!(read(&["--queue", "--bind"]).unwrap_err(), "missing value for \"--queue\"");
    assert_eq!(read(&["--model-dir", ""]).unwrap_err(), "invalid value for \"--model-dir\": expected a nonempty value");
    assert_eq!(read(&["--bind", "localhost"]).unwrap_err(), "invalid value for \"--bind\": expected an IP address or hostname with a numeric port (bracket IPv6)");
    assert_eq!(read(&["--max-seq", "0"]).unwrap_err(), "invalid value for \"--max-seq\": expected a positive sequence length");
}

#[test]
fn a_known_option_with_an_equals_sign_is_not_called_unknown() {
    let read = |option: &str| Options::read(&[option.to_string()]).unwrap_err();
    for option in ["--queue=5", "--bind=192.0.2.1:8080", "--queue="] {
        let name = option.split_once('=').unwrap().0;
        assert_eq!(read(option), format!("{name:?} takes its value as the next argument, without \"=\""));
    }
    assert_eq!(read("--what=5"), "unknown option \"--what\"");
}

#[test]
fn a_wrong_codec_directory_ends_the_start_before_the_model_is_read() {
    let args = ["--model-dir", "/nowhere/model", "--codec-dir", "/nowhere/codec"].map(String::from);
    let error = super::serve(Options::read(&args).unwrap()).unwrap_err();
    assert!(error.starts_with("--codec-dir: /nowhere/codec/model.safetensors: ") && error.contains("drama3_codec_to_safetensors.py"), "{error}");
}

#[test]
fn an_address_that_is_not_free_is_named_only_on_this_machine() {
    let error = std::io::Error::other("in use");
    for bind in ["127.0.0.1:8080", "[::1]:8080", "[::ffff:127.0.0.1]:8080", "localhost:8080"] {
        assert_eq!(not_bound(bind, &error), format!("--bind {bind}: in use"));
    }
    for bind in ["192.0.2.1:8080", "[fd00::1]:8080", "0.0.0.0:8080", "a-host:8080"] {
        assert_eq!(not_bound(bind, &error), "--bind, port 8080 (address not logged): in use");
    }
}

#[test]
fn help_is_recognized_without_reading_a_value_or_a_directory() {
    let cases: &[&[&str]] = &[
        &["--help"], &["-h"], &["help"], &["--unknown", "--help"],
        &["--model-dir", "--help"], &["--model-dir", "help", "--help"],
        &["--model-dir", "m", "--codec-dir", "c", "help"],
    ];
    for &args in cases {
        let args = args.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(help_requested(&args), "{args:?}");
    }
    let cases: &[&[&str]] = &[
        &["--model-dir", "help"], &["--model-dir", "m", "--codec-dir", "c"],
        &["--model-dir", "m", "--codec-dir", "c", "--queue", "help"],
    ];
    for &args in cases {
        let args = args.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!help_requested(&args), "{args:?}");
    }
}

#[test]
fn listener_logs_loopback_and_warns_without_a_network_address() {
    let warning = "Warning: no login, no TLS, reachable from the network.";
    for (address, endpoint, expected) in [
        ("127.0.0.1:8080", "http://127.0.0.1:8080", None),
        ("[::1]:8080", "http://[::1]:8080", None),
        ("[::ffff:127.0.0.1]:8080", "http://[::ffff:127.0.0.1]:8080", None),
        ("0.0.0.0:8080", "port 8080 on all network interfaces", Some(warning)),
        ("[::]:8080", "port 8080 on all network interfaces", Some(warning)),
        ("192.0.2.1:8080", "port 8080 on one network interface (address not logged)", Some(warning)),
        ("[fd00::1]:8080", "port 8080 on one network interface (address not logged)", Some(warning)),
        ("[::ffff:192.0.2.1]:8080", "port 8080 on one network interface (address not logged)", Some(warning)),
    ] {
        let actual = listener_start(address.parse().unwrap());
        assert_eq!((actual.0.as_str(), actual.1), (endpoint, expected), "{address}");
    }
}

/// The other mode of the clip encoder, as a stand-in: its samples are 0.01 louder, and it does not take 22,050 Hz.
fn other_mode(cx: &mut Context) {
    (cx.clip_codes, cx.prompt_products) = (Some("other"), Some("joined"));
    cx.samples = Box::new(|clip| {
        if clip.rate == 22_050 { return Err("no filter for 22050 Hz".into()) }
        Ok(ClipSamples::exact(clip.to_mono_44k().into_iter().map(|s| s + 0.01).collect()))
    });
}

#[test]
fn clips_are_read_in_the_mode_of_the_server_and_what_it_refuses_is_a_400() {
    let (h, exact) = (host_of(4, 4, USUAL, other_mode), host());
    let a = post(&h, line("Hello.", 20));
    assert_eq!(a.spoken(5).0, 21, "the samples of the mode");
    assert_eq!(post(&exact, line("Hello.", 20)).spoken(5).0, 20);
    assert_eq!([&h, &exact].map(|h| health(h).json()["clip_codes"].clone()), ["other", "exact"]);
    assert_eq!([&h, &exact].map(|h| health(h).json()["engine"]["prompt_products"].clone()), [json!("joined"), json!(null)]);

    let refused = reference(&clip_at(20, 0.5, 22_050));
    let a = post(&h, json!({"input": "Hello.", "references": [reference(&clip_at(20, 0.5, 44_100)), refused]}));
    assert_eq!((a.status, a.message().as_str()), (400, "references.1: no filter for 22050 Hz"));
    let mut scene = a_scene();
    scene["characters"][1]["references"] = json!([refused]);
    let a = post_scene(&h, &scene);
    assert_eq!((a.status, a.message().as_str()), (400, "characters.1.references.0: no filter for 22050 Hz"));

    // Its voices are saved, found and deleted under its own names.
    let (clip, voices) = (json!([reference(&clip_at(20, 0.5, 44_100))]), || h.seen.lock().unwrap().voices);
    let before = voices();
    assert_eq!((post(&h, line("Hello.", 20)).status, voices()), (200, before), "saved");
    assert_eq!(delete(&h, clip).status, 200);
    assert_eq!((post(&h, line("Hello.", 20)).status, voices()), (200, before + 1), "read again");
}

#[test]
fn a_clip_that_fits_exactly_is_accepted_in_every_mode() {
    let clip = reference(&wav_pcm16(&vec![0.2; 10 * fuego_drama3::codec::FRAME_SAMPLES], SAMPLE_RATE));
    let spoken = fuego_drama3::SpokenPart { transcript: "The words.".into(), codes: vec![vec![0; 10]; NUM_CODEBOOKS] };
    let mut cx = context(&Arc::default());
    // Room for five frames after the prompt that the engine gets.
    cx.max_seq = fuego_drama3::build_prompt("Hello.", &[spoken], &[], cx.semantic_begin, &*cx.encode).unwrap().rows.len() + 5;
    let limit = |cx: &Context, more: serde_json::Value| {
        let body = with(json!({"input": "Hello.", "references": [clip]}), more).to_string();
        request::parse(body.as_bytes(), cx).map(|(line, _)| line.limit).map_err(|e| e.message)
    };
    for mode in ["exact", "other"] {
        if mode == "other" {
            other_mode(&mut cx);
        }
        assert_eq!([json!({"max_new_tokens": 5}), json!({})].map(|more| limit(&cx, more)), [Ok(5), Ok(5)], "{mode}");
        assert!(limit(&cx, json!({"max_new_tokens": 6})).unwrap_err().contains("do not fit"), "{mode}");
    }
}

#[test]
fn a_voice_has_another_name_in_another_mode_and_the_exact_name_stays() {
    let body = json!({"references": [{"data": base64::encode(b"clip"), "text": "The words."}]}).to_string();
    let mut cx = context(&Arc::default());
    let exact = request::parse_voice(body.as_bytes(), &cx).unwrap();
    let hex: String = exact.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, "4ccac53db39c0a2ed58977e71641e7c15913a42a59387141bede8b5e1bc80817");
    let mut names = vec![exact];
    for (clip_codes, prompt_products) in [(Some("other"), None), (None, Some("joined")), (Some("other"), Some("joined"))] {
        (cx.clip_codes, cx.prompt_products) = (clip_codes, prompt_products);
        let name = request::parse_voice(body.as_bytes(), &cx).unwrap();
        assert!(!names.contains(&name), "{clip_codes:?} and {prompt_products:?} need a name of their own");
        names.push(name);
    }
}

#[test]
fn a_missing_part_of_the_mode_ends_the_start() {
    let args = ["--model-dir", "m", "--codec-dir", "c", "--bf16-encoder", "/nowhere"].map(String::from);
    let e = Options::read(&args).and_then(serve).unwrap_err();
    assert!(e.starts_with("--bf16-encoder: /nowhere/filters") && e.contains("drama3_bf16_filters.py"), "{e}");
}

#[test]
fn few_requests_are_read_at_once_and_keep_their_place_when_the_client_leaves() {
    let h = host_timed(4, 8, HELD);
    h.seen.lock().unwrap().hold_reading = true;
    let slow = line("slow", 20).to_string();
    let all: Vec<_> = (0..12).map(|_| open(h.at, "application/json", slow.as_bytes())).collect();
    until("four are read", || h.seen.lock().unwrap().reading == PARSERS);
    drop(all);
    h.until_all_clients_have_left();
    // Those that waited to be read have left; the four that are being read still count.
    assert_eq!(h.seen.lock().unwrap().reading, PARSERS);
    h.seen.lock().unwrap().hold_reading = false;
    until("nothing is read", || h.seen.lock().unwrap().reading == 0);
    assert_eq!(h.seen.lock().unwrap().most_reading, PARSERS);

    let h = host_timed(1, 0, HELD);
    h.seen.lock().unwrap().hold_reading = true;
    let left = open(h.at, "application/json", slow.as_bytes());
    until("it is read", || h.seen.lock().unwrap().reading == 1);
    drop(left);
    h.until_all_clients_have_left();
    assert_eq!(post(&h, line("Hello.", 20)).status, 503);
    h.seen.lock().unwrap().hold_reading = false;
    until("its work has ended", || post(&h, line("Hello.", 20)).status == 200);
}

/// Runs one of the ignored tests in a process of its own and returns what it wrote.
fn alone(test: &str) -> String {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &format!("server::tests::{test}"), "--ignored", "--nocapture"]).output().unwrap();
    let text = String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned();
    assert!(out.status.success() && text.contains("1 passed"), "{text}");
    text
}

#[test]
fn the_log_names_no_text_and_no_voice() {
    let log = alone("lines_for_the_log");
    assert!(log.contains("5 frames") && log.contains("a line failed") && log.contains("; 1 code beyond its codebook"), "{log}");
    for secret in ["Sesame", "Brann", "words", "UklGR"] {
        assert!(!log.contains(secret), "{secret}: {log}");
    }
}

#[test]
#[ignore = "run by the_log_names_no_text_and_no_voice"]
fn lines_for_the_log() {
    let h = host();
    for text in ["Sesame", "Sesame fault", "Sesame mute", "Sesame bad-code", "Sesame high-code", "Sesame wrong", "Sesame no-room", "Sesame <|speaker:4|>"] {
        post(&h, line(text, 20));
        post(&h, with(line(text, 20), json!({"stream": true, "response_format": "pcm"})));
        post_scene(&h, &json!({"characters": [character("Brann", 20)], "lines": [{"character": "Brann", "input": text}]}));
    }
    delete(&h, json!([reference(&clip_at(20, 0.5, 44_100))]));
    post(&h, line("Sesame lost", 20));
}

/// Counts what the tests of this program hold, for `requests_for_the_memory`, and what each thread does by itself.
struct Counting;
static HELD_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static MOST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    /// What this thread took and did not give back, and the most of it.
    static HERE: std::cell::Cell<(isize, isize)> = const { std::cell::Cell::new((0, 0)) };
}

thread_local! {
    /// The room for bodies, and what of it was free when this thread last gave the memory of a body back.
    static ROOM: std::cell::Cell<(*const Semaphore, Option<usize>)> = const { std::cell::Cell::new((std::ptr::null(), None)) };
}

fn count_here(bytes: isize) {
    HERE.with(|here| {
        let (held, most) = here.get();
        here.set((held + bytes, most.max(held + bytes)));
    });
}

/// The most memory that this thread holds during `work`, beyond what it held before.
fn most_here<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = HERE.get().0;
    HERE.set((before, before));
    let done = work();
    (done, (HERE.get().1 - before) as usize)
}

unsafe impl std::alloc::GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        MOST.fetch_max(HELD_BYTES.fetch_add(l.size(), Ordering::Relaxed) + l.size(), Ordering::Relaxed);
        count_here(l.size() as isize);
        std::alloc::System.alloc(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, to: usize) -> *mut u8 {
        if to > l.size() {
            MOST.fetch_max(HELD_BYTES.fetch_add(to - l.size(), Ordering::Relaxed) + to - l.size(), Ordering::Relaxed);
        } else {
            HELD_BYTES.fetch_sub(l.size() - to, Ordering::Relaxed);
        }
        count_here(to as isize - l.size() as isize);
        std::alloc::System.realloc(p, l, to)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        HELD_BYTES.fetch_sub(l.size(), Ordering::Relaxed);
        count_here(-(l.size() as isize));
        let room = ROOM.get().0;
        if l.size() >= connection::BODY_UNIT && !room.is_null() {
            ROOM.set((room, Some((*room).available_permits())));
        }
        std::alloc::System.dealloc(p, l)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

#[test]
fn memory_is_bounded_whatever_clients_send() {
    println!("{}", alone("requests_for_the_memory"));
}

#[test]
#[ignore = "run by memory_is_bounded_whatever_clients_send"]
fn requests_for_the_memory() {
    const MIB: usize = 1 << 20;
    // 36 places, as the real server has.
    let h = host_with(12, 24);
    let pad = |start: &str, unit: &str, end: &str| {
        let n = (connection::MAX_BODY_BYTES - start.len() - end.len()) / unit.len();
        format!("{start}{}{end}", unit.repeat(n))
    };
    let clip = reference(&clip_at(20, 30.0, 44_100));
    let full = json!({"input": "A long one", "references": [clip, clip, clip]}).to_string();
    let bodies = [
        ("small entries", "/v1/audio/speech", pad("{\"input\":\"x\",\"references\":[", "{},", "{}]}")),
        ("a long text", "/v1/audio/speech", pad("{\"input\":\"", "x", "\"}")),
        ("a text for a number", "/v1/audio/speech", pad("{\"input\":\"x\",\"seed\":\"", "\u{7f}", "\"}")),
        ("a long name of a field", "/v1/audio/speech", pad("{\"", "x", "\":1}")),
        ("many codes", "/v1/experimental/drama3/scenes", pad("{\"characters\":[],\"lines\":[{\"character\":\"a\",\"input\":\"a\",\"previous_take\":{\"input\":\"a\",\"codes\":[[", "1,", "1]]}}]}")),
        ("full clips", "/v1/audio/speech", full),
    ];
    for (what, path, body) in &bodies {
        // What is refused holds no more than its body.
        let clips = *what == "full clips";
        let bound = connection::MAX_BODIES_BYTES + 40 * 2 * MIB + if clips { PARSERS * 150 * MIB + 36 * PLACE_BYTES } else { PARSERS * 40 * MIB };
        for leaves in [false, true] {
            let before = HELD_BYTES.load(Ordering::Relaxed);
            MOST.store(before, Ordering::Relaxed);
            let send = || open_at(h.at, path, "application/json", body.as_bytes());
            if clips && !leaves {
                // All places are taken by lines that keep their clips, because those are held. A client comes when there
                // is room for its body. It is refused only while a request of the round before still has its place, which
                // can be a moment longer than its memory, and then asks again.
                h.hold_clips(true);
                let at_once = (connection::MAX_BODIES_BYTES / body.len()) as u64;
                let lines: Vec<_> = std::thread::scope(|scope| {
                    let all: Vec<_> = (0..36).map(|n| {
                        until("there is room for one more", || counts(&h).1 + at_once > n);
                        scope.spawn(send)
                    }).collect();
                    all.into_iter().map(|t| t.join().unwrap()).collect()
                });
                let lines = std::cell::RefCell::new(lines);
                until("all places are taken", || {
                    for one in lines.borrow_mut().iter_mut().filter(|one| has_answer(one)) {
                        let answered = std::mem::replace(one, send());
                        assert_eq!(read(answered).status, 503);
                    }
                    counts(&h) == (0, 36)
                });
                assert_eq!(read(send()).status, 503);
                drop(lines);
            } else {
                std::thread::scope(|scope| {
                    for _ in 0..40 {
                        scope.spawn(|| {
                            let tcp = send();
                            if !leaves {
                                let status = read(tcp).status;
                                assert!(status == 400 || status == 503, "{what}: {status}");
                            }
                        });
                    }
                });
            }
            let most = MOST.load(Ordering::Relaxed) - before;
            h.hold_clips(false);
            println!("{what}, clients {}: at most {} MiB of {}", if leaves { "leave" } else { "stay" }, most / MIB, bound / MIB);
            assert!(most < bound);
            until("nothing is left", || HELD_BYTES.load(Ordering::Relaxed) < before + 20 * MIB);
        }
    }
    // The lines of a streamed scene that nobody reads, each with about as much sound as the longest there can be.
    let (n, frames, before) = (12, MAX_NEW_FRAMES * fuego_drama3::codec::FRAME_SAMPLES / BIG_FRAME, HELD_BYTES.load(Ordering::Relaxed));
    let sounded = || h.seen.lock().unwrap().sounded.len();
    let all = sounded() + n * frames;
    MOST.store(before, Ordering::Relaxed);
    let unread = open_scene(&h, &scene_stream(&vec!["A long big one"; n], json!({"max_new_tokens": frames})));
    // The first ones go into what the system keeps for a connection.
    until("most of it is held back", || HELD_BYTES.load(Ordering::Relaxed) > before + n * frames * BIG_FRAME * 4 * 3 / 4);
    until("all sound is being made", || sounded() == all);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200, "its sound comes after all of that");
    let most = MOST.load(Ordering::Relaxed) - before;
    println!("a streamed scene that nobody reads: at most {} MiB of {}", most / MIB, n * PLACE_BYTES / MIB);
    assert!(most < n * PLACE_BYTES);
    drop(unread);
    until("nothing is left", || HELD_BYTES.load(Ordering::Relaxed) < before + 20 * MIB);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
}

fn steps(h: &Host) -> usize {
    h.seen.lock().unwrap().prompts.len()
}

fn streamed(text: &str, voice: u16) -> serde_json::Value {
    with(line(text, voice), json!({"stream": true, "response_format": "pcm"}))
}

#[test]
fn making_sound_does_not_hold_the_engine_up() {
    let h = host();
    let long = open(h.at, "application/json", line("A long one", 30).to_string().as_bytes());
    until("it speaks", || health(&h).json()["speaking"] == 1);
    h.seen.lock().unwrap().hold_whole = true;
    let other = open(h.at, "application/json", line("Hello.", 30).to_string().as_bytes());
    until("its codes are complete", || starts(&h).len() == 2 && health(&h).json()["speaking"] == 1);
    let before = steps(&h);
    until("the engine goes on while the sound is held", || steps(&h) > before + 10);
    h.seen.lock().unwrap().hold_whole = false;
    assert_eq!(read(other).spoken(5).0, 30);
    drop(long);
}

#[test]
fn reading_a_clip_does_not_hold_the_engine_up() {
    // A place for each request below: the place of one that has ended is free only a moment later.
    let h = host_with(3, 6);
    let long = open(h.at, "application/json", line("A long one", 30).to_string().as_bytes());
    until("it speaks", || health(&h).json()["speaking"] == 1);
    h.hold_clips(true);
    let new = open(h.at, "application/json", line("Hello.", 20).to_string().as_bytes());
    until("it waits", || health(&h).json()["waiting"] == 1);
    let before = steps(&h);
    assert_eq!(post(&h, line("Hello.", 30)).status, 200, "a saved voice does not wait for the clip");
    until("the engine goes on while the clip is held", || steps(&h) > before + 30);
    assert_eq!(h.seen.lock().unwrap().encoded, 1);
    h.hold_clips(false);
    assert_eq!(read(new).spoken(5).0, 20);
    // Nobody speaks: a clip can come back to an engine that sleeps, and a client can leave meanwhile.
    drop(long);
    until("it is free", || health(&h).json()["speaking"] == 0);
    h.hold_clips(true);
    let leaves = open(h.at, "application/json", line("Hello.", 21).to_string().as_bytes());
    until("it waits", || health(&h).json()["waiting"] == 1);
    drop(leaves);
    let all: Vec<_> = (22..27).map(|v| open(h.at, "application/json", line("Hello.", v).to_string().as_bytes())).collect();
    h.hold_clips(false);
    for (v, one) in (22..27).zip(all) {
        assert_eq!(read(one).spoken(5).0, v);
    }
}

#[test]
fn the_sound_of_a_line_keeps_its_order_when_the_codec_is_behind() {
    let h = host();
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.seen.lock().unwrap().hold_streams = true;
    let all: Vec<_> = (0..4).map(|i| open(h.at, "application/json", if i % 2 == 0 { streamed("Hello.", 20) } else { line("Hello.", 20) }.to_string().as_bytes())).collect();
    until("the engine is done with all of them", || starts(&h).len() == 5 && counts(&h) == (0, 0));
    h.seen.lock().unwrap().hold_streams = false;
    for a in all.into_iter().map(read) {
        assert_eq!(a.spoken(5), (20, mark("Hello.") as i16));
        assert!(a.whole || a.head.contains("content-length"));
    }
    until("all places are free", || health(&h).json()["seconds_in_step"].is_null());
}

#[test]
fn an_error_of_the_codec_ends_only_its_lines() {
    let h = host_with(3, 4);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    for body in [line("deaf", 20), streamed("deaf", 20), streamed("deaf long", 20), line("Hello.", 55)] {
        let other = open(h.at, "application/json", line("Hello.", 20).to_string().as_bytes());
        let bad = post(&h, body.clone());
        if body["input"] != "deaf long" {
            assert_eq!((bad.status, bad.code().as_str()), (500, "engine_error"));
        }
        assert_eq!(read(other).spoken(5).0, 20);
    }
    until("their slots are free", || health(&h).json()["speaking"] == 0);
}

#[test]
fn a_codec_that_ends_is_told() {
    let h = host_with(3, 4);
    assert_eq!(post(&h, line("crash", 20)).status, 500);
    until("health says so", || health(&h).status == 503);
    assert_eq!(post(&h, line("Hello.", 20)).status, 500);
    // The thread for clips: its line gets an answer, `/health` says so at once, and a line after it finds out.
    let h = host_with(3, 4);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    assert_eq!(health(&h).status, 200);
    assert_eq!(post(&h, line("Hello.", 56)).status, 500);
    assert_eq!(health(&h).status, 503);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200, "a saved voice needs no clip");
    assert_eq!(post(&h, line("Hello.", 21)).status, 500);
    until("health says so", || health(&h).status == 503);
}

#[test]
fn lines_whose_clips_wait_are_told_when_the_encoder_ends() {
    let h = host_timed(4, 4, USUAL);
    h.hold_clips(true);
    // The first clip ends the encoder; the others wait behind it, one line with two. Each has a slot, so that all clips are
    // handed over before that: a clip after it would end all lines.
    let first = open(h.at, "application/json", line("Hello.", 56).to_string().as_bytes());
    until("it is read", || health(&h).json()["waiting"] == 1);
    let mut two = line("Hello.", 23);
    let more = two["references"][0].clone();
    two["references"].as_array_mut().unwrap().push(more);
    let behind = [line("Hello.", 21), line("Hello.", 22), two].map(|l| open(h.at, "application/json", l.to_string().as_bytes()));
    until("all wait", || health(&h).json()["waiting"] == 4);
    h.hold_clips(false);
    for c in std::iter::once(first).chain(behind) {
        assert_eq!(read(c).status, 500);
    }
    assert_eq!(health(&h).status, 503);
}

#[test]
fn streams_go_before_whole_lines() {
    use sound::{Ending, Listener, Piece, Work};
    let calls = Arc::new(Mutex::new(Vec::new()));
    let (work, to_do) = mpsc::channel();
    let (reply, mut from) = channel::unbounded_channel();
    let place = Arc::new(Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap());
    let to = |_: u64| Arc::new(Listener { reply: reply.clone(), _place: place.clone(), failed: false.into() });
    let made = || Box::new(Finished {
        frames: Vec::new(),
        ended: true, largest_batch: 1, times: Default::default(),
    });
    let codes = |from: u16, n: u16| (from..from + n).map(|i| { let mut c = [0; NUM_CODEBOOKS]; c[3] = i; c }).collect::<Vec<Codes>>();
    let (one, two, three) = (to(1), to(2), to(3));
    work.send(Work::End { line: 1, to: one, how: Ending::Done(made(), Some(codes(1, 5))) }).unwrap();
    let piece = |line, to: &Arc<Listener>, from, n| Piece { line, to: to.clone(), codes: codes(from, n) };
    work.send(Work::Pieces { pieces: vec![piece(2, &two, 1, 1), piece(3, &three, 1, 1)], done: None }).unwrap();
    work.send(Work::Pieces { pieces: vec![piece(2, &two, 2, 4), piece(3, &three, 2, 1)], done: None }).unwrap();
    drop(work);
    sound::run(FakeDecoder { time: Duration::ZERO, calls: calls.clone(), seen: Arc::default() }, to_do, &Load::default());
    // Two streams together, each alone where their frames differ, and then the whole line.
    assert_eq!(*calls.lock().unwrap(), [2, 1, 1, 0]);
    let mut sounds = 0;
    while let Ok(Reply::Sound(_)) = from.try_recv() { sounds += 1 }
    assert_eq!(sounds, 5);
}

#[test]
fn a_line_goes_on_when_the_one_that_read_its_voice_is_refused() {
    let h = host_timed(3, 4, USUAL);
    h.hold_clips(true);
    let refused = open(h.at, "application/json", line("wrong", 20).to_string().as_bytes());
    until("it waits", || health(&h).json()["waiting"] == 1);
    let other = open(h.at, "application/json", line("Hello.", 20).to_string().as_bytes());
    until("both wait", || health(&h).json()["waiting"] == 2);
    h.hold_clips(false);
    assert_eq!(read(refused).status, 500);
    assert_eq!(read(other).spoken(5).0, 20);
}

#[test]
fn lines_of_a_scene_with_the_same_new_voice_start_together() {
    // Six lines, two voices, eight slots; the clips come one after the other.
    let h = host_that_gathers();
    h.hold_clips(true);
    let all: Vec<_> = (0..6).map(|i| sent(&h, line("Hello.", 20 + i % 2), i as u64 + 1)).collect();
    h.let_one_clip_through();
    h.hold_clips(false);
    for (i, one) in all.into_iter().enumerate() {
        assert_eq!(read(one).spoken(5).0, 20 + i as i16 % 2);
    }
    let seen = h.seen.lock().unwrap();
    assert_eq!((seen.encoded, seen.voices, seen.admitted.len()), (2, 2, 6));
    assert!(seen.admitted.iter().all(|s| *s == seen.admitted[0]), "one step for all: {:?}", seen.admitted);
}

#[test]
fn fewer_places_than_lines_with_the_same_new_voice() {
    let h = host_timed(2, 8, GATHERS);
    h.hold_clips(true);
    h.hold_voices(true);
    let all: Vec<_> = (0..7).map(|i| sent(&h, line("Hello.", 20 + i % 2), i as u64 + 1)).collect();
    h.hold_clips(false);
    until("both voices are being read", || h.seen.lock().unwrap().voices == 2);
    h.some_steps();
    assert_eq!(counts(&h), (2, 5), "the others wait for a place");
    h.hold_voices(false);
    for (i, one) in all.into_iter().enumerate() {
        assert_eq!(read(one).spoken(5).0, 20 + i as i16 % 2);
    }
    let seen = h.seen.lock().unwrap();
    assert_eq!((seen.encoded, seen.voices), (2, 2), "each voice is read once");
}

/// Steps before which lines were admitted, in their order.
fn starts(h: &Host) -> Vec<usize> {
    h.seen.lock().unwrap().admitted.clone()
}

/// Sends a line and waits until the server has it.
fn sent(h: &Host, body: serde_json::Value, in_all: u64) -> TcpStream {
    let tcp = open(h.at, "application/json", body.to_string().as_bytes());
    until("it is there", || { let now = health(h).json(); now["waiting"].as_u64().unwrap() + now["speaking"].as_u64().unwrap() >= in_all });
    tcp
}

fn host_that_gathers() -> Host {
    host_timed(12, 12, GATHERS)
}

#[test]
fn new_voices_that_come_together_start_together() {
    let h = host_that_gathers();
    h.hold_clips(true);
    let all: Vec<_> = (0..3).map(|i| sent(&h, line("Hello.", 20 + i), i as u64 + 1)).collect();
    h.hold_clips(false);
    for (i, one) in all.into_iter().enumerate() {
        assert_eq!(read(one).spoken(5).0, 20 + i as i16);
    }
    let starts = starts(&h);
    assert!(starts.len() == 3 && starts.iter().all(|s| *s == starts[0]), "{starts:?}");
    assert_eq!(h.seen.lock().unwrap().most_voices, 3, "in one pass");
}

#[test]
fn a_clip_that_takes_too_long_goes_into_the_next_pass() {
    let h = host_timed(12, 12, HELD);
    h.hold_clips(true);
    let all: Vec<_> = (0..3).map(|i| sent(&h, line("Hello.", 20 + i), i as u64 + 1)).collect();
    let began = h.now();
    h.let_one_clip_through();
    until("the first line starts without the others", || {
        h.passes(gather::LOOK);
        starts(&h).len() == 1
    });
    let waited = h.seen.lock().unwrap().admitted_at[0] - began;
    assert!(waited >= gather::LONGEST, "it waited only {waited:?}");
    h.hold_clips(false);
    all.into_iter().for_each(|one| assert_eq!(read(one).status, 200));
    let starts = starts(&h);
    assert!(starts[1] > starts[0], "{starts:?}");
}

#[test]
fn nobody_waits_for_clips_when_a_stream_comes() {
    let h = host_that_gathers();
    h.hold_clips(true);
    let first = sent(&h, line("Hello.", 20), 1);
    let others = [sent(&h, line("Hello.", 21), 2), sent(&h, line("Hello.", 22), 3)];
    h.let_one_clip_through();
    assert!(starts(&h).is_empty(), "it waits for the others");
    let stream = open(h.at, "application/json", streamed("Hello.", 23).to_string().as_bytes());
    until("the first line starts", || !starts(&h).is_empty());
    assert_eq!(h.seen.lock().unwrap().encoded, 1, "no other clip was ready");
    h.hold_clips(false);
    for one in std::iter::once(first).chain(others).chain([stream]) {
        assert_eq!(read(one).status, 200);
    }
}

#[test]
fn nobody_waits_for_a_clip_that_fails_or_whose_client_left() {
    for fails in [true, false] {
        let h = host_that_gathers();
        h.hold_clips(true);
        let first = sent(&h, line("Hello.", 20), 1);
        let second = sent(&h, line("Hello.", if fails { 55 } else { 21 }), 2);
        h.let_one_clip_through();
        assert!(starts(&h).is_empty(), "it waits for the other");
        if fails {
            h.let_one_clip_through();
            assert_eq!(read(second).status, 500);
        } else {
            drop(second);
        }
        // The clip of the client that left is still held.
        assert_eq!(read(first).spoken(5).0, 20);
        h.hold_clips(false);
    }
}

#[test]
fn lines_without_a_new_voice_do_not_wait_for_clips() {
    for body in [line("Hello.", 20), json!({"input": "Hello."})] {
        let h = host_that_gathers();
        assert_eq!(post(&h, line("Hello.", 20)).status, 200);
        h.hold_clips(true);
        let new = sent(&h, line("Hello.", 21), 1);
        assert_eq!(post(&h, body).status, 200, "while the clip of another line is held");
        h.hold_clips(false);
        assert_eq!(read(new).status, 200);
    }
}

/// A line with three clips that nobody sent before.
fn three_clips(voice: u16) -> serde_json::Value {
    let clips: Vec<_> = (0..3).map(|i| reference(&clip_at(voice, 0.5 + i as f64 / 10.0, 44_100))).collect();
    with(line("Hello.", 20), json!({"references": clips}))
}

#[test]
fn clips_of_clients_that_left_are_not_read() {
    // Three clips a line. None is ready before the server has seen that the clients left.
    let h = host_timed(12, 24, USUAL);
    assert_eq!(post(&h, line("Hello.", 19)).status, 200);
    h.hold_clips(true);
    let clients: Vec<_> = (0..20).map(|v| open(h.at, "application/json", three_clips(20 + v).to_string().as_bytes())).collect();
    until("all wait", || health(&h).json()["waiting"] == 20);
    let before = h.seen.lock().unwrap().encoded;
    drop(clients);
    let new = open(h.at, "application/json", line("Hello.", 50).to_string().as_bytes());
    // A server that sleeps looks after its clients when a line comes.
    until("only the new line waits", || post(&h, line("Hello.", 19)).status == 200 && health(&h).json()["waiting"] == 1);
    h.hold_clips(false);
    assert_eq!(read(new).spoken(5).0, 50);
    let read = h.seen.lock().unwrap().encoded - before;
    assert!(read <= 2, "{read} clips: its own, and the one that was being read");
    until("nobody waits", || health(&h).json()["waiting"] == 0 && health(&h).json()["speaking"] == 0);
    // Every place is free again, some only a moment later: 36 lines wait at the same time.
    h.hold_clips(true);
    let all = std::cell::RefCell::new(Vec::new());
    until("all 36 places are taken", || {
        let one = open(h.at, "application/json", line("Hello.", 51).to_string().as_bytes());
        let waits = || health(&h).json()["waiting"] == all.borrow().len() + 1;
        until("it waits or was refused", || waits() || !is_open(&one));
        if waits() {
            all.borrow_mut().push(one);
        }
        all.borrow().len() == 36
    });
    h.hold_clips(false);
    all.into_inner().into_iter().for_each(|a| assert_eq!(read_status(a), 200));
}

fn read_status(tcp: TcpStream) -> u16 {
    read(tcp).status
}

#[test]
fn clips_that_wait_are_not_read_beside_a_stream_without_time_to_spare() {
    let h = host_timed(12, 12, HELD);
    let begins = |n: usize| until("the encoder has the clip", || h.seen.lock().unwrap().begun == n);
    h.hold_clips(true);
    let first = open(h.at, "application/json", line("Hello.", 20).to_string().as_bytes());
    begins(1);
    // The server goes by the last clip.
    h.passes(Duration::from_millis(150));
    h.hold_clips(false);
    assert_eq!(read(first).status, 200);
    h.hold_clips(true);
    let new: Vec<_> = (30..36).map(|v| open(h.at, "application/json", line("Hello.", v).to_string().as_bytes())).collect();
    until("they wait", || counts(&h) == (0, 6));
    begins(2);
    // The sound of these steps is played after a second, and that of the next ones is far less than a clip takes.
    h.let_steps(10);
    let stream = open(h.at, "application/json", streamed("A long one", 20).to_string().as_bytes());
    h.until_the_engine_stands();
    h.passes(Duration::from_secs(1));
    h.hold_clips(false);
    until("the clip that was begun is read", || h.seen.lock().unwrap().encoded >= 2);
    h.let_steps(10);
    h.until_the_engine_stands();
    assert_eq!((starts(&h).len(), h.seen.lock().unwrap().begun), (2, 2), "lines, and clips that were begun");
    drop(stream);
    h.let_all_steps();
    for (v, one) in (30..36).zip(new) {
        assert_eq!(read(one).spoken(5).0, v);
    }
}

#[test]
fn the_next_clip_does_not_wait_for_a_step() {
    let h = host();
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    let long = open(h.at, "application/json", line("A long one", 20).to_string().as_bytes());
    until("it speaks", || health(&h).json()["speaking"] == 1);
    h.hold_clips(true);
    let clips = json!({"references": [reference(&clip_at(30, 0.5, 44_100)), reference(&clip_at(31, 0.5, 44_100)), reference(&clip_at(32, 0.5, 44_100))]});
    let new = open(h.at, "application/json", with(line("Hello.", 30), clips).to_string().as_bytes());
    until("it waits", || health(&h).json()["waiting"] == 1);
    let steps = || h.seen.lock().unwrap().prompts.len();
    let from = steps();
    until("its clips were given to be read", || steps() > from + 2);
    h.let_steps(0);
    let before = { let seen = h.seen.lock().unwrap(); seen.encoded };
    h.hold_clips(false);
    // All in one step, which does not end before.
    until("all three are read", || h.seen.lock().unwrap().encoded == before + 3);
    h.let_all_steps();
    assert_eq!(read(new).spoken(5).0, 32);
    drop(long);
}

#[test]
fn every_clip_and_every_transcript_makes_the_voice() {
    let h = host();
    let clip = |voice: u16, text: &str| json!({"data": base64::encode(clip_at(voice, 0.5, 44_100)), "text": text});
    // The stand-in speaks with the highest voice of its clips.
    let mut read = 0;
    for (second, text, voice) in [(50, "Second words.", 50), (60, "Second words.", 60), (50, "Changed words.", 50)] {
        let body = json!({"input": "Hello.", "references": [clip(20, "First words."), clip(second, text)]});
        for again in [false, true] {
            assert_eq!(post(&h, body.clone()).spoken(5).0, voice, "{text}");
            read += !again as usize;
            let seen = h.seen.lock().unwrap();
            assert_eq!(seen.voices, read, "each is a voice of its own, and is saved");
            let heard = seen.transcripts.last().unwrap();
            let (first, then) = (heard.find("First words.").expect("the first transcript"), heard.find(text).expect("the second transcript"));
            assert!(first < then, "{heard}");
        }
    }
}

#[test]
fn sixteen_voices_are_kept_and_the_one_unused_for_longest_leaves() {
    let h = host();
    let voices = |what: &str, voice: u16, more: usize| {
        let before = h.seen.lock().unwrap().voices;
        assert_eq!(post(&h, line("Hello.", voice)).spoken(5).0, voice as i16);
        assert_eq!(h.seen.lock().unwrap().voices - before, more, "{what} {voice}");
    };
    (10..26).for_each(|v| voices("new", v, 1));
    voices("used again", 10, 0);
    voices("one more", 30, 1);
    voices("still there", 10, 0);
    voices("still there", 12, 0);
    voices("left", 11, 1);
}

#[test]
fn the_first_sound_of_a_stream_is_made_before_the_next_step() {
    let waits = Waits { first_sound: FOR_EVER, ..WAITS };
    let h = host_timed(4, 4, Times { waits, sound: Duration::from_millis(6), ..USUAL });
    let long = open(h.at, "application/json", line("A long one", 20).to_string().as_bytes());
    until("it speaks", || health(&h).json()["speaking"] == 1);
    let warm_up = h.seen.lock().unwrap().first_sounds.len();
    for _ in 0..10 {
        assert_eq!(post(&h, streamed("Hello.", 20)).spoken(5).0, 20);
    }
    drop(long);
    assert_eq!(h.seen.lock().unwrap().first_sounds[warm_up..], [0; 10], "steps beside each first sound");
}

#[test]
fn health_shows_whatever_hangs() {
    let step = |h: &Host| health(h).json()["seconds_in_step"].as_f64().unwrap_or_default();
    let (h, time) = (host_timed(4, 4, HELD), Duration::from_millis(600));
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.let_steps(0);
    let hangs = open(h.at, "application/json", line("Hello.", 20).to_string().as_bytes());
    h.until_the_engine_stands();
    assert_eq!(step(&h), 0.0);
    h.passes(time);
    let (speaking, waiting) = counts(&h);
    assert_eq!((step(&h), speaking + waiting), (0.6, 1));
    h.let_all_steps();
    assert_eq!(read(hangs).status, 200);
    // A clip, while another line speaks.
    let long = open(h.at, "application/json", line("A long one", 20).to_string().as_bytes());
    until("it speaks", || health(&h).json()["speaking"] == 1);
    until("no step takes long any more", || step(&h) == 0.0);
    h.hold_clips(true);
    let waits = open(h.at, "application/json", line("Hello.", 30).to_string().as_bytes());
    until("the encoder has the clip", || h.seen.lock().unwrap().begun == 2);
    h.passes(time);
    h.some_steps();
    assert_eq!(step(&h), 0.6, "the clip takes long, and no step does");
    h.hold_clips(false);
    assert_eq!(read(waits).spoken(5).0, 30);
    drop(long);
}

#[test]
fn streams_go_between_the_parts_of_a_whole_line() {
    let h = host();
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    let sounded = h.seen.lock().unwrap().sounded.len();
    h.seen.lock().unwrap().hold_whole = true;
    let whole = open(h.at, "application/json", line("Hello.", 20).to_string().as_bytes());
    until("only its sound is missing", || { let now = health(&h).json(); starts(&h).len() == 2 && now["speaking"] == 0 && now["waiting"] == 0 });
    // The stream is complete while the whole line is held between two parts.
    assert_eq!(post(&h, streamed("Hello.", 20)).spoken(5).0, 20);
    assert_eq!(h.seen.lock().unwrap().sounded.len(), sounded + 5, "the whole line is not made yet");
    h.seen.lock().unwrap().hold_whole = false;
    assert_eq!(read(whole).spoken(5).0, 20);
}

#[test]
fn lines_enter_in_their_order() {
    let h = host_timed(8, 8, USUAL);
    h.hold_clips(true);
    let lines: Vec<_> = (0..5).map(|i| {
        let one = open(h.at, "application/json", with(line("Hello.", 20), json!({"max_new_tokens": 50 + i})).to_string().as_bytes());
        until("it waits", || health(&h).json()["waiting"] == i + 1);
        one
    }).collect();
    h.hold_clips(false);
    lines.into_iter().for_each(|l| assert_eq!(read(l).status, 200));
    assert_eq!(h.seen.lock().unwrap().limits, [50, 51, 52, 53, 54]);
}

#[test]
fn a_voice_that_cannot_be_kept_ahead_waits_for_a_place() {
    let h = host_timed(12, 12, HELD);
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    // As many streams as may speak, until they are dropped below. While the clock stands, they have time to spare.
    let mut streams: Vec<_> = (0..BESIDE_STREAMS).map(|_| open(h.at, "application/json", streamed("A long one", 20).to_string().as_bytes())).collect();
    streams.iter_mut().for_each(|s| s.read_exact(&mut [0; 200]).unwrap());
    let before = h.seen.lock().unwrap().voices;
    let waits = open(h.at, "application/json", line("Hello.", 77).to_string().as_bytes());
    until("its voice was read", || h.seen.lock().unwrap().voices > before);
    h.some_steps();
    assert_eq!((counts(&h), h.seen.lock().unwrap().voices - before), ((BESIDE_STREAMS as u64, 1), 1), "it is not refused, and not read ahead again");
    drop(streams);
    assert_eq!(read(waits).spoken(5).0, 77);
    assert_eq!(h.seen.lock().unwrap().voices - before, 2, "once ahead, and once with its text");
    until("the server ended the streams", || h.seen.lock().unwrap().dropped == BESIDE_STREAMS);
}

/// A server without its engine, and what it asks the engine.
fn server_alone(places: usize) -> (Server, mpsc::Receiver<Ask>) {
    let (asks, engine) = mpsc::channel();
    let server = Server {
        asks, places: Arc::new(Semaphore::new(places)), all_places: places, bodies: connection::room_for_bodies(), parsers: Arc::new(Semaphore::new(PARSERS)), idle: IDLE, is_local: true,
        cx: Arc::new(context(&Arc::default())), load: Arc::default(), slots: 1, beside_streams: Some(1),
    };
    (server, engine)
}

#[test]
fn a_deletion_keeps_its_place_until_the_engine_has_done_it() {
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let (server, engine) = server_alone(2);
    let places = server.places.clone();
    let body = json!({"references": [reference(&clip_at(20, 0.5, 44_100))]}).to_string();
    let request = Request::builder().header("content-type", "application/json").body(Body::from(body)).unwrap();
    let handler = runtime.spawn(async move { delete_voice(State(server), request).await.is_ok() });
    let ask = engine.recv().unwrap();
    // The client leaves while the engine is busy.
    handler.abort();
    assert!(runtime.block_on(handler).is_err());
    assert_eq!(places.available_permits(), 1);
    drop(ask);
    assert_eq!(places.available_permits(), 2);
}

/// A request whose body has this many pieces of one byte, each `every` after the one before, and its end as long after
/// the last. The task tells when the server was done with the body. For a paused clock.
fn slow_request(kind: &str, pieces: usize, every: Duration) -> (Request, tokio::task::JoinHandle<tokio::time::Instant>) {
    let (to, body) = channel::channel::<Result<&str, std::io::Error>>(1);
    let client = tokio::spawn(async move {
        let send = async {
            for _ in 0..pieces {
                tokio::time::sleep(every).await;
                let _ = to.send(Ok(" ")).await;
            }
            tokio::time::sleep(every).await;
        };
        tokio::select! { _ = to.closed() => {} _ = send => {} }
        tokio::time::Instant::now()
    });
    let body = Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(body));
    (Request::builder().header("content-type", kind).body(body).unwrap(), client)
}

#[tokio::test(start_paused = true)]
async fn a_body_has_one_time_limit_for_its_pieces_and_its_end() {
    let (whole, second) = (IDLE * connection::WHOLE_BODY, Duration::from_secs(1));
    // The last one before the limit comes less than the idle time before it, and the next one after it.
    let every = IDLE - second;
    let before = (whole.as_secs() / every.as_secs()) as usize;
    for (what, pieces, every, limit) in [("a late piece", usize::MAX, every, whole), ("a late end", before, every, whole), ("no piece", 1, IDLE + second, IDLE)] {
        let (request, _client) = slow_request("application/json", pieces, every);
        let began = tokio::time::Instant::now();
        let refused = connection::read_body(request, &connection::room_for_bodies(), IDLE).await.err().map(|e| e.status);
        assert_eq!((refused, began.elapsed().as_secs()), (Some(StatusCode::REQUEST_TIMEOUT), limit.as_secs()), "{what}");
    }
}

#[tokio::test(start_paused = true)]
async fn what_is_refused_is_read_no_longer_than_a_body_may_take() {
    let whole = IDLE * connection::WHOLE_BODY;
    // The first is refused by its head, the second by its first piece, which finds no room.
    for (kind, room, status) in [("text/plain", connection::room_for_bodies(), 415), ("application/json", Arc::new(Semaphore::new(0)), 503)] {
        let (request, client) = slow_request(kind, usize::MAX, IDLE - Duration::from_secs(1));
        let began = tokio::time::Instant::now();
        assert_eq!(connection::read_body(request, &room, IDLE).await.err().map(|e| e.status.as_u16()), Some(status));
        let ended = tokio::time::timeout(2 * whole, client).await.expect("the rest is read without an end").unwrap();
        assert_eq!((ended - began).as_secs(), whole.as_secs(), "{status}");
    }
}

#[tokio::test]
async fn a_body_takes_no_more_memory_than_it_is_counted_with() {
    let unit = connection::BODY_UNIT;
    let pieces = [unit - 100, 200, unit - 150].map(|n| Ok::<_, std::io::Error>(vec![b' '; n]));
    let request = Request::builder().header("content-type", "application/json").body(Body::from_stream(tokio_stream::iter(pieces))).unwrap();
    let connection::Received { bytes: body, room: counted } = connection::read_body(request, &connection::room_for_bodies(), IDLE).await.unwrap();
    assert_eq!(body.len(), 2 * unit - 50);
    assert!(body.capacity() <= counted.num_permits() * unit, "{} bytes counted as {} MiB", body.capacity(), counted.num_permits());
}

#[tokio::test]
async fn the_room_of_a_body_is_free_only_after_its_memory() {
    let all = connection::room_for_bodies().available_permits();
    // A body of three units, in pieces that are smaller than one.
    let request = |breaks_off: bool| {
        let pieces = [Some(700_000), Some(700_000), Some(700_000)].into_iter().chain(breaks_off.then_some(None))
            .map(|n| n.map(|n| vec![b' '; n]).ok_or(std::io::Error::other("gone")));
        Request::builder().header("content-type", "application/json").body(Body::from_stream(tokio_stream::iter(pieces.collect::<Vec<_>>()))).unwrap()
    };
    for what in ["an error", "a refusal for room", "a refusal of the caller", "a request that is cancelled"] {
        let (mut server, _engine) = server_alone(if what == "a refusal of the caller" { 0 } else { 1 });
        let mut most = all;
        if what == "a refusal for room" {
            most = 2;
            server.bodies = Arc::new(Semaphore::new(most));
        }
        if what == "a request that is cancelled" {
            server.parsers = Arc::new(Semaphore::new(0));
        }
        ROOM.set((Arc::as_ptr(&server.bodies), None));
        let answer = tokio::time::timeout(Duration::from_millis(200), super::read(&server, request(what == "an error"), |_, _, _| Ok(()))).await;
        let free = ROOM.replace((std::ptr::null(), None)).1;
        let status = answer.ok().map(|a| a.err().map(|e| e.status.as_u16()));
        assert_eq!(status, match what { "an error" => Some(Some(400)), "a request that is cancelled" => None, _ => Some(Some(503)) }, "{what}");
        assert!(free.is_some_and(|free| free < most), "{what}: {free:?} of {most} units were free when the memory was given back");
        assert_eq!(server.bodies.available_permits(), most, "{what}");
    }
}

#[test]
fn an_error_quotes_little_of_the_request() {
    let cx = context(&Arc::default());
    // A byte that takes six in an error, and as many of them as a text may have in JSON.
    let most = "\u{7f}".repeat(6 * request::MAX_TEXT_BYTES);
    let much = "x".repeat(4 << 20);
    for (what, body) in [
        ("a text for a number", format!("{{\"input\":\"x\",\"seed\":\"{most}\"}}")),
        ("a name of a field after the word data", format!("{{\"input\":\"x\",\"model\":\"data\",\"{much}\":1}}")),
    ] {
        let (error, held) = most_here(|| request::parse(body.as_bytes(), &cx).map(|_| ()).unwrap_err());
        assert!(error.status == 400 && error.message.chars().count() <= 404, "{what}: {} {}", error.status, error.message.len());
        // The longest that the JSON reader may write once, in a buffer that doubles as it grows.
        assert!(held < 2 * 6 * most.len(), "{what}: {held} bytes");
    }
}

/// Lets everything go on that needs no time, then the time pass at once, in steps.
async fn passes(time: Duration) {
    tokio::time::pause();
    for _ in 0..100 {
        tokio::time::sleep(time / 100).await;
    }
    tokio::time::resume();
}

/// Samples of a line that is more than the system keeps for a connection, about 600 KB, while the rest fits whole into
/// the buffer of hyper, 408 KiB.
const UNREAD: usize = 400_000;

/// A connection to `server_alone` whose client asks for such lines.
struct Unread { tcp: tokio::net::TcpStream, stream: bool, places: Arc<Semaphore>, engine: mpsc::Receiver<Ask> }

impl Unread {
    async fn new(stream: bool) -> Self {
        Self::with(stream, 1).await
    }

    async fn with(stream: bool, places: usize) -> Self {
        let (server, engine) = server_alone(places);
        let places = server.places.clone();
        let listener = Connections::bind("127.0.0.1:0", IDLE).await.unwrap();
        let at = listener.address().unwrap();
        tokio::spawn(async move { axum::serve(listener, router(server).into_make_service_with_connect_info::<Conn>()).await });
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.set_recv_buffer_size(64 << 10).unwrap();
        Self { tcp: socket.connect(at).await.unwrap(), stream, places, engine }
    }

    async fn asks(&self) {
        let body = json!({"input": "Hello.", "response_format": "pcm", "stream": self.stream}).to_string();
        let request = format!("POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len());
        self.tcp.writable().await.unwrap();
        assert_eq!(self.tcp.try_write(request.as_bytes()).unwrap(), request.len());
    }

    /// The engine gets a line, makes all of it, so many samples, and is done with it.
    async fn is_spoken(&self, samples: usize) {
        let asked = async {
            loop {
                match self.engine.try_recv() {
                    Ok(Ask::Speak(job)) => return job,
                    _ => tokio::time::sleep(Duration::from_millis(1)).await,
                }
            }
        };
        let job = tokio::time::timeout(IDLE, asked).await.expect("the line got a place");
        assert_eq!(self.places.available_permits(), 0);
        let made = Finished { frames: Vec::new(), ended: true, largest_batch: 1, times: Default::default() };
        for _ in 0..10 {
            assert!(job.reply.send(Reply::Sound(vec![0.5; samples / 10])).is_ok());
        }
        assert!(job.reply.send(Reply::Done(Box::new(made))).is_ok());
    }

    /// Reads one whole answer, or what comes before the connection ends.
    async fn reads(&self) -> Vec<u8> {
        let (mut got, mut piece) = (Vec::new(), vec![0; 64 << 10]);
        let is_whole = |got: &[u8]| match got.windows(4).position(|w| w == b"\r\n\r\n") {
            Some(head) if !self.stream => got.len() == head + 4 + 2 * UNREAD,
            _ => got.ends_with(b"0\r\n\r\n"),
        };
        while !is_whole(&got) {
            self.tcp.readable().await.unwrap();
            match self.tcp.try_read(&mut piece) {
                Ok(n) if n > 0 => got.extend(&piece[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                _ => break,
            }
        }
        got
    }
}

#[tokio::test]
async fn an_answer_keeps_its_place_until_the_connection_has_written_it() {
    for stream in [true, false] {
        let c = Unread::new(stream).await;
        c.asks().await;
        c.is_spoken(UNREAD).await;
        passes(Duration::from_secs(1)).await;
        assert_eq!(c.places.available_permits(), 0, "nothing was read, stream {stream}");
        // The next request on the same connection comes meanwhile. The place of the first is free for it.
        c.asks().await;
        assert!(c.reads().await.len() > 2 * UNREAD);
        c.is_spoken(UNREAD).await;
        passes(Duration::from_secs(1)).await;
        assert_eq!(c.places.available_permits(), 0, "the second was not read, stream {stream}");
        assert!(c.reads().await.len() > 2 * UNREAD);
        passes(Duration::from_secs(1)).await;
        assert_eq!(c.places.available_permits(), 1, "all is read and the connection is open, stream {stream}");
    }
}

#[tokio::test]
async fn a_streamed_scene_keeps_all_its_places_until_the_connection_has_written_it() {
    let c = Unread::with(true, 2).await;
    let line = json!({"character": "a", "input": "Hello."});
    let body = json!({"characters": [character("a", 20)], "lines": [line, line], "return": "stream"}).to_string();
    let request = format!("POST /v1/experimental/drama3/scenes HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", body.len());
    for mut rest in [request.as_bytes(), body.as_bytes()] {
        while !rest.is_empty() {
            c.tcp.writable().await.unwrap();
            rest = &rest[c.tcp.try_write(rest).unwrap_or(0)..];
        }
    }
    // In base64 both lines together are as long as the one of the other tests.
    for _ in 0..2 {
        c.is_spoken(UNREAD * 3 / 8).await;
    }
    passes(Duration::from_secs(1)).await;
    assert_eq!(c.places.available_permits(), 0, "nothing was read");
    let got = c.reads().await;
    assert!(got.windows(13).any(|w| w == b"{\"done\":true}"));
    passes(Duration::from_secs(1)).await;
    assert_eq!(c.places.available_permits(), 2, "all is read and the connection is open");
}

#[tokio::test]
async fn a_client_that_leaves_or_never_reads_gives_its_place_back() {
    let second = Duration::from_secs(1);
    for (stream, leaves) in [(true, true), (true, false), (false, true), (false, false)] {
        let c = Unread::new(stream).await;
        c.asks().await;
        c.is_spoken(UNREAD).await;
        passes(second).await;
        assert_eq!(c.places.available_permits(), 0, "nothing was read, stream {stream}");
        if leaves {
            let places = c.places.clone();
            drop(c);
            passes(second).await;
            assert_eq!(places.available_permits(), 1, "the client has left, stream {stream}");
            continue;
        }
        passes(IDLE - 5 * second).await;
        assert_eq!(c.places.available_permits(), 0, "it still has time, stream {stream}");
        passes(5 * second).await;
        assert_eq!(c.places.available_permits(), 1, "its time is over, stream {stream}");
        assert!(c.reads().await.len() < 2 * UNREAD, "all of it came, so this test shows nothing");
    }
}
