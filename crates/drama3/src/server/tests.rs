//! The contract of the server over real connections, with a stand-in for the engine. No GPU.
//!
//! A line of the stand-in speaks five frames, or for ever if its text has "long" and the request no limit. The
//! first code of a frame is the voice's number, the second tells the text, and the sound of a frame is these two
//! values. So an answer shows which voice and which text it has.
//!
//! Tests wait for states, and hold a clip, a step or a sound where the order counts. Pauses that remain mostly give a
//! fault more time to show. The tests that depend on the clock more than that are left out; the README has the command
//! that runs them on a quiet machine.

use super::*;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Mutex;

const FRAME: usize = 8;
const EOS: i32 = 7;

#[derive(Default)]
struct Seen { encoded: usize, voices: usize, dropped: usize, most: usize, admitted: Vec<usize>, heard: Vec<usize>, refused: usize, params: Vec<SamplerParams>, earlier: Vec<Vec<i32>>, reading: usize, most_reading: usize, prompts: Vec<Duration>, most_voices: usize, transcripts: Vec<String>, limits: Vec<usize>, first_sounds: Vec<usize>, sounded: Vec<Codes>, hold: Option<usize>, hold_step: bool, hold_whole: bool, hold_reading: bool }

struct Talker { id: u64, voice: i32, text: i32, kind: i32, limit: usize, made: usize, long: bool, odd: Option<&'static str>, reading: usize, new_voice: Option<Duration>, keeps: bool, since: usize }

struct Fake { step_time: Duration, voice_time: Duration, slots: usize, next: u64, lines: Vec<Talker>, seen: Arc<Mutex<Seen>>, steps: usize, voices: Vec<HalfRead>, kept: Vec<(u64, i32)> }

/// A voice that has a slot until it is dropped.
struct HalfRead { id: u64, voice: i32, left: Duration }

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
    fn saw_voice(&self, prompt: &Prompt) {
        let mut seen = self.seen.lock().unwrap();
        seen.voices += 1;
        seen.transcripts.push(prompt.rows[..prompt.reference_rows].iter().filter(|r| r[0] < 256).map(|r| r[0] as u8 as char).collect());
        seen.most_voices = seen.most_voices.max(self.voices.len() + self.lines.iter().filter(|l| l.new_voice.is_some()).map(|l| l.voice).collect::<std::collections::BTreeSet<_>>().len());
    }
}

impl Engine for Fake {
    type Voice = i32;
    type Id = u64;

    fn admit_voice(&mut self, prompt: &Prompt) -> Result<u64, BatchError> {
        assert!(self.free_slots() > 0);
        self.next += 1;
        let voice = prompt.rows[..prompt.reference_rows].iter().map(|r| r[1]).max().unwrap();
        self.voices.push(HalfRead { id: self.next, voice, left: self.voice_time });
        self.saw_voice(prompt);
        Ok(self.next)
    }

    fn admit_new_voice(&mut self, prompt: &Prompt, params: SamplerParams, limit: usize) -> Result<u64, BatchError> {
        let voice = prompt.rows[..prompt.reference_rows].iter().map(|r| r[1]).max().unwrap();
        let id = self.admit(&voice, prompt, params, limit)?;
        // One that came before the same step reads it for both.
        let shared = self.lines.iter().any(|l| l.id != id && l.voice == voice && l.since == self.steps && l.new_voice.is_some());
        self.lines.last_mut().unwrap().new_voice = Some(self.voice_time);
        if !shared {
            self.saw_voice(prompt);
        }
        Ok(id)
    }

    fn take_voice(&mut self, id: u64) -> Option<i32> {
        self.kept.iter().position(|k| k.0 == id).map(|at| self.kept.remove(at).1)
    }

    fn voice(&mut self, id: u64) -> Result<i32, BatchError> {
        let v = self.voices.iter().find(|v| v.id == id).expect("a voice that has a slot");
        assert!(v.left.is_zero(), "half read");
        if v.voice == 77 {
            return Err(BatchError::Capacity("no memory to keep it".into()));
        }
        Ok(v.voice)
    }

    fn free_slots(&self) -> usize {
        self.slots - self.lines.len() - self.voices.len()
    }

    fn admit(&mut self, voice: &i32, prompt: &Prompt, params: SamplerParams, limit: usize) -> Result<u64, BatchError> {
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
        self.lines.push(Talker { id: self.next, voice: *voice, text: mark(text), kind: ["big", "deaf", "crash"].iter().position(|w| text.contains(w)).map_or(0, |at| at as i32 + 1), limit, made: 0, long: text.contains("long"), odd, reading: 3, new_voice: None, keeps: false, since: self.steps });
        let mut seen = self.seen.lock().unwrap();
        seen.most = seen.most.max(self.lines.len());
        seen.admitted.push(self.steps);
        Ok(self.next)
    }

    fn step(&mut self, prompts: Duration) -> Result<Vec<(u64, StepOut)>, String> {
        std::thread::sleep(self.step_time);
        while self.seen.lock().unwrap().hold_step {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.steps += 1;
        self.seen.lock().unwrap().prompts.push(prompts);
        let mut out = Vec::new();
        // All voices are read in one pass, in the time given if a line speaks, at least a little and never at once.
        let left = self.voices.iter().map(|v| v.left).chain(self.lines.iter().filter_map(|l| l.new_voice)).max().unwrap_or_default();
        let part = if self.lines.iter().all(|l| l.new_voice.is_some()) { left } else { left.min(prompts.max(Duration::from_millis(1))) };
        let part = part.min(Duration::from_millis(20));
        std::thread::sleep(part);
        for v in &mut self.voices {
            v.left = v.left.saturating_sub(part);
            if v.left.is_zero() {
                out.push((v.id, if v.voice == 66 { StepOut::Fault } else { StepOut::VoiceRead }));
            }
        }
        self.voices.retain(|v| v.voice != 66 || !v.left.is_zero());
        // As in the engine, a prompt takes some steps, in which its line gives nothing.
        self.kept.clear();
        let mut read = None;
        for l in &mut self.lines {
            if let Some(left) = &mut l.new_voice {
                *left = left.saturating_sub(part);
                // One voice in a step, for all who share it.
                if left.is_zero() && *read.get_or_insert(l.voice) == l.voice {
                    l.new_voice = None;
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
    fn new(time: Duration, seen: Arc<Mutex<Seen>>) -> Self {
        let (to, clips) = mpsc::channel::<(ClipSamples, Box<dyn FnOnce(Result<Vec<Codes>, String>) + Send>)>();
        std::thread::spawn(move || for (samples, done) in clips {
            std::thread::sleep(time);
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

struct Host { at: SocketAddr, seen: Arc<Mutex<Seen>>, _runtime: tokio::runtime::Runtime }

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
    Context { semantic_begin: 1000, max_seq: 3000, encode: Box::new(encode), samples: Box::new(|clip| ClipMode::Exact.samples(clip)), clip_codes: None, prompt_products: None }
}

/// For a wait that must end by a state, not by itself.
const FOR_EVER: Duration = Duration::from_secs(24 * 60 * 60);

/// Times that a test may change.
struct Times { idle: Duration, keep_voices: Duration, waits: Waits, voice: Duration, clip: Duration, sound: Duration, step: Duration }

const USUAL: Times = Times { idle: IDLE, keep_voices: Duration::from_secs(900), waits: worker::WAITS, voice: Duration::ZERO, clip: Duration::ZERO, sound: Duration::ZERO, step: Duration::from_millis(2) };

fn host_timed(slots: usize, queue: usize, times: Times) -> Host {
    host_of(slots, queue, times, |_| ())
}

fn host_of(slots: usize, queue: usize, times: Times, change: impl FnOnce(&mut Context)) -> Host {
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let listener = runtime.block_on(Connections::bind("127.0.0.1:0", times.idle)).unwrap();
    let (at, seen) = (listener.address().unwrap(), Arc::new(Mutex::new(Seen::default())));
    let engine = Fake { step_time: times.step, voice_time: times.voice, slots, next: 0, lines: Vec::new(), seen: seen.clone(), steps: 0, voices: Vec::new(), kept: Vec::new() };
    let (clips, decoder) = (FakeClips::new(times.clip, seen.clone()), FakeDecoder { time: times.sound, calls: Arc::default(), seen: seen.clone() });
    let mut cx = context(&seen);
    change(&mut cx);
    runtime.spawn(run(listener, Setup { slots, beside_streams: BESIDE_STREAMS, queue, keep_voices: times.keep_voices, waits: times.waits }, cx, move |_| Ok((engine, clips, decoder))));
    Host { at, seen, _runtime: runtime }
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
    let mut tcp = TcpStream::connect(at).unwrap();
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

fn health(h: &Host) -> Answer {
    let mut tcp = TcpStream::connect(h.at).unwrap();
    write!(tcp, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
    read(tcp)
}

/// Waits for a state. The time only ends a test that would hang; it is no limit for the server.
fn until(what: &str, test: impl Fn() -> bool) {
    let t = Instant::now();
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
    let h = host_timed(4, 4, soon(1000));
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
    assert_eq!(read(tcp).status, 413);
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
        (json!({"return": "zip"}), "file or lines"), (json!({"return": "lines", "pause_ms": 1}), "pause_ms"), (json!({"pause_ms": 10_001}), "at most"),
        (json!({"stream": true}), "unknown field"),
    ] {
        let a = post_scene(&h, &with(a_scene(), more));
        assert_eq!(a.status, 400, "{reason}");
        assert!(a.message().contains(reason), "{reason}: {}", a.message());
    }
    assert!(h.seen.lock().unwrap().admitted.is_empty());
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
    assert_eq!(post_scene(&h, &six).status, 200);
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
    let mut engine = Fake { step_time: Duration::ZERO, voice_time: Duration::ZERO, slots: 3, next: 0, lines: Vec::new(), seen: seen.clone(), steps: 0, voices: Vec::new(), kept: Vec::new() };
    let mut decoder = FakeDecoder { time: Duration::ZERO, calls: Arc::default(), seen: seen.clone() };
    warm_up(&mut engine, &FakeClips::new(Duration::ZERO, seen.clone()), &mut decoder, &context(&seen)).unwrap();
    assert_eq!((engine.free_slots(), seen.lock().unwrap().most), (3, 3));
}

/// A long line whose sound is more than the system keeps, streamed.
fn big(more: serde_json::Value) -> String {
    with(line("A long big one", 20), with(json!({"stream": true, "response_format": "pcm"}), more)).to_string()
}

fn soon(idle_ms: u64) -> Times {
    Times { idle: Duration::from_millis(idle_ms), ..USUAL }
}

#[test]
#[ignore = "watches the clock"]
fn a_stream_that_its_client_stops_reading_does_not_look_complete() {
    let h = host_timed(1, 0, soon(300));
    let mut tcp = open(h.at, "application/json", big(json!({"max_new_tokens": 40})).as_bytes());
    tcp.read_exact(&mut [0; 100]).unwrap();
    until("it was given up", || post(&h, line("Hello.", 20)).status == 200);
    let mut rest = Vec::new();
    let _ = tcp.read_to_end(&mut rest);
    assert!(rest.len() < 40 * BIG_FRAME * 2, "all of it came, so this test shows nothing");
    assert!(!rest.ends_with(b"0\r\n\r\n"));
    // The same for a line that ends well.
    let mut tcp = open(h.at, "application/json", with(line("A big one", 20), json!({"stream": true, "response_format": "pcm"})).to_string().as_bytes());
    tcp.read_exact(&mut [0; 100]).unwrap();
    until("it was given up", || post(&h, line("Hello.", 20)).status == 200);
    let mut rest = Vec::new();
    let _ = tcp.read_to_end(&mut rest);
    assert!(!rest.ends_with(b"0\r\n\r\n"));
}

#[test]
#[ignore = "watches the clock"]
fn a_slow_client_that_goes_on_reading_gets_everything() {
    let h = host_timed(2, 2, soon(400));
    let mut tcp = open(h.at, "application/json", with(line("A big one", 20), json!({"stream": true, "response_format": "pcm"})).to_string().as_bytes());
    let (mut all, mut piece, began) = (0, vec![0; 200_000], Instant::now());
    let mut end = Vec::new();
    loop {
        let n = tcp.read(&mut piece).unwrap();
        if n == 0 {
            break;
        }
        all += n;
        end = piece[..n].to_vec();
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(began.elapsed() > Duration::from_millis(1000), "slower than the idle time: {:?}", began.elapsed());
    assert!(all > 5 * BIG_FRAME * 2 && end.ends_with(b"0\r\n\r\n"), "{all}");
}

#[test]
fn a_stream_needs_http_1_1() {
    let h = host();
    let old = |body: serde_json::Value| {
        let (body, mut tcp) = (body.to_string(), TcpStream::connect(h.at).unwrap());
        write!(tcp, "POST /v1/audio/speech HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        read(tcp)
    };
    let a = old(with(line("Hello.", 20), json!({"stream": true, "response_format": "pcm"})));
    assert!(a.status == 400 && a.message().contains("HTTP/1.1"));
    let a = old(line("Hello.", 20));
    assert_eq!((a.spoken(5).0, a.header("content-length")), (20, Some("124")), "its length says whether it is complete");
}

#[test]
fn an_answer_keeps_its_places_until_it_is_sent() {
    let h = host_with(2, 0);
    let scene = json!({"characters": [character("Oda", 20)], "lines": vec![json!({"character": "Oda", "input": "big"}); 2]}).to_string();
    let unread = open_at(h.at, "/v1/experimental/drama3/scenes", "application/json", scene.as_bytes());
    until("both spoke", || h.seen.lock().unwrap().admitted.len() == 2 && health(&h).json()["speaking"] == 0);
    // The answer is on its way now.
    std::thread::sleep(Duration::from_millis(800));
    assert_eq!(post(&h, line("Hello.", 20)).status, 503);
    drop(unread);
    until("the client has left", || post(&h, line("Hello.", 20)).status == 200);
}

#[test]
#[ignore = "watches the clock"]
fn only_complete_requests_take_places_and_idle_connections_end() {
    let h = host_timed(1, 1, soon(700));
    let head = "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 30000000\r\n\r\n{";
    let send = |text: &str| { let mut tcp = TcpStream::connect(h.at).unwrap(); tcp.write_all(text.as_bytes()).unwrap(); tcp.set_read_timeout(Some(Duration::from_secs(20))).unwrap(); tcp };
    let bodies: Vec<_> = (0..40).map(|_| send(head)).collect();
    let mut idle = vec![send(""), send(&head[..40]), send("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")];
    // A head in small pieces has no more time than one that stops.
    let mut slow = send("GET /health HTTP/1.1\r\n");
    let began = Instant::now();
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    while slow.write_all(b"X-A: b\r\n").is_ok() {
        assert!(began.elapsed() < Duration::from_secs(60), "a head without end");
        std::thread::sleep(Duration::from_millis(50));
    }
    for tcp in &mut idle {
        let _ = tcp.read_to_end(&mut Vec::new());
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
#[ignore = "watches the clock"]
fn a_line_whose_voice_is_being_read_does_not_bring_it_back() {
    let h = host_timed(2, 4, Times { voice: Duration::from_millis(300), ..USUAL });
    let read_now = open(h.at, "application/json", line("Hello.", 20).to_string().as_bytes());
    until("its voice is being read", || h.seen.lock().unwrap().voices == 1);
    assert_eq!(delete(&h, json!([reference(&clip_at(20, 0.5, 44_100))])).status, 200);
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
    // That a use counts is tested where the voices are kept, without a clock.
    let h = host_timed(2, 2, Times { keep_voices: Duration::from_millis(50), ..USUAL });
    for read in 1..=2 {
        assert_eq!(post(&h, line("Hello.", 20)).status, 200);
        assert_eq!(h.seen.lock().unwrap().voices, read);
        std::thread::sleep(Duration::from_millis(100));
    }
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

#[test]
#[ignore = "watches the clock"]
fn prompts_get_the_time_that_streams_have_in_advance() {
    // Slow steps: a busy machine takes long to make the big frames, and the lines must not end before the sound comes.
    let h = host_timed(4, 4, Times { step: Duration::from_millis(10), ..USUAL });
    post(&h, line("Hello.", 20));
    assert!(h.seen.lock().unwrap().prompts.iter().all(|&t| t == Duration::MAX), "nobody listens yet");
    let stream = |text| with(line(text, 20), json!({"stream": true, "response_format": "pcm"})).to_string();
    // A big frame lasts for 9 s, a usual one of the stand-in for nothing.
    let mut big = open(h.at, "application/json", stream("A long big one").as_bytes());
    big.read_exact(&mut [0; 200]).unwrap();
    until("much time", || h.seen.lock().unwrap().prompts.last().is_some_and(|&t| t > Duration::from_secs(5) && t < Duration::MAX));
    let mut short = open(h.at, "application/json", stream("A long one").as_bytes());
    short.read_exact(&mut [0; 200]).unwrap();
    let from = h.seen.lock().unwrap().prompts.len();
    until("some steps", || h.seen.lock().unwrap().prompts.len() > from + 5);
    assert!(h.seen.lock().unwrap().prompts[from + 1..].iter().all(|&t| t.is_zero()), "the stream that has least decides");
}

#[test]
#[ignore = "watches the clock"]
fn few_lines_speak_while_one_is_a_stream() {
    let h = host_with(12, 24);
    let whole = line("A long one", 20).to_string();
    let stream = with(line("A long one", 20), json!({"stream": true, "response_format": "pcm"})).to_string();
    let send = |body: &str| open(h.at, "application/json", body.as_bytes());
    let speak = |n: u64, waiting: u64| until(&format!("{n} speak and {waiting} wait"), || { let s = health(&h).json(); s["speaking"] == n && s["waiting"] == waiting });
    let mut lines: Vec<_> = (0..8).map(|_| send(&whole)).collect();
    speak(8, 0);
    let mut streams = vec![send(&stream)];
    speak(8, 1);
    lines.push(send(&whole));
    speak(8, 2);
    lines.drain(..3);
    std::thread::sleep(Duration::from_millis(100));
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

/// The first bytes of an answer that goes on.
fn read_head(tcp: &mut TcpStream) -> String {
    let mut bytes = [0; 400];
    let n = tcp.read(&mut bytes).unwrap();
    String::from_utf8_lossy(&bytes[..n]).into_owned()
}

#[test]
fn saved_voices_do_not_overtake_a_new_one_for_ever() {
    for (overtaken, first) in [(FOR_EVER, 11), (Duration::ZERO, 10)] {
        let h = host_timed(4, 4, Times { waits: Waits { overtaken, ..worker::WAITS }, ..USUAL });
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
    for (stream, most) in [(false, 6..=6), (true, 2..=4)] {
        let h = host_timed(12, 12, Times { voice: Duration::from_millis(600), waits: Waits { gather: FOR_EVER, ..worker::WAITS }, ..USUAL });
        h.hold_clips(true);
        let voices = [30, 40, 50, 60, 70, 80, 30];
        let all: Vec<_> = voices.iter().enumerate().map(|(i, &voice)| sent(&h, if stream { streamed("Hello.", voice) } else { line("Hello.", voice) }, i as u64 + 1)).collect();
        h.hold_clips(false);
        for (one, voice) in all.into_iter().zip(voices) {
            assert_eq!(read(one).spoken(5).0, voice as i16);
        }
        let seen = h.seen.lock().unwrap();
        assert!(seen.voices == 6 && most.contains(&seen.most_voices), "{} voices, {} together", seen.voices, seen.most_voices);
    }
}

#[test]
#[ignore = "watches the clock"]
fn lines_with_the_same_new_voice_wait_for_one_reading() {
    // Voice 77 cannot be kept, so it is read again for every line that comes later than the first ones.
    for (voice, most) in [(30, 1), (77, 3)] {
        let h = host_timed(12, 12, Times { voice: Duration::from_millis(200), ..USUAL });
        std::thread::scope(|scope| {
            for _ in 0..3 { let h = &h; scope.spawn(move || assert_eq!(post(h, line("Hello.", voice)).spoken(5).0, voice as i16)); }
        });
        let read = h.seen.lock().unwrap().voices;
        assert!((1..=most).contains(&read), "voice {voice} was read {read} times");
    }
}

#[test]
#[ignore = "watches the clock"]
fn a_client_that_leaves_while_its_voice_is_read_frees_the_slot() {
    let h = host_timed(1, 4, Times { voice: Duration::from_millis(400), ..USUAL });
    let left = open(h.at, "application/json", line("Hello.", 30).to_string().as_bytes());
    until("its voice is being read", || h.seen.lock().unwrap().voices == 1);
    drop(left);
    assert_eq!(post(&h, line("Hello.", 40)).spoken(5).0, 40);
    assert_eq!(h.seen.lock().unwrap().voices, 2);
}

#[test]
#[ignore = "watches the clock"]
fn a_voice_that_fails_does_not_take_the_others_with_it() {
    let h = host_timed(4, 8, Times { voice: Duration::from_millis(100), ..USUAL });
    std::thread::scope(|scope| {
        let all: Vec<_> = [30, 66, 40, 50].map(|voice| { let h = &h; (voice, scope.spawn(move || post(h, line("Hello.", voice)))) }).into_iter().collect();
        for (voice, a) in all {
            let a = a.join().unwrap();
            if voice == 66 { assert_eq!(a.status, 500) } else { assert_eq!(a.spoken(5).0, voice as i16) }
        }
    });
}

#[test]
fn only_names_of_this_machine_are_answered() {
    let h = host();
    let ask = |host: &str| { let mut tcp = TcpStream::connect(h.at).unwrap(); write!(tcp, "GET /health HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").unwrap(); read(tcp).status };
    assert_eq!(["localhost:80", "127.0.0.1", "[::1]:8080", "LOCALHOST"].map(ask), [200; 4]);
    assert_eq!(["evil.example", "127.0.0.1.evil.example", "10.0.0.1:80", "localhost.evil.example"].map(ask), [403; 4]);
}

#[test]
fn it_binds_to_this_machine_unless_told_otherwise() {
    let read = |more: &[&str]| Options::read(&[&["--model-dir", "m", "--codec-dir", "c"], more].concat().iter().map(|s| s.to_string()).collect::<Vec<_>>());
    let usual = read(&[]).unwrap();
    assert_eq!(usual.beside_streams, 4);
    assert_eq!((usual.bind.as_str(), usual.slots, usual.queue, usual.voice_minutes), ("127.0.0.1:8080", 12, 24, 15));
    assert_eq!(IDLE, Duration::from_secs(30));
    assert_eq!([&[][..], &["--prompt-products", "per-piece"], &["--prompt-products", "joined"]].map(|a| read(a).unwrap().joined), [false, false, true]);
    assert_eq!(read(&["--bind", "0.0.0.0:1", "--voice-minutes", "3"]).map(|o| (o.bind, o.voice_minutes)), Ok(("0.0.0.0:1".into(), 3)));
    for bad in [&["--slots", "13"][..], &["--slots", "0"], &["--queue", "x"], &["--what", "1"], &["--bind"], &["--prompt-products", "x"]] {
        assert!(read(bad).is_err());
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
    let e = serve(&args).unwrap_err();
    assert!(e.contains("/nowhere/filters") && e.contains("drama3_bf16_filters.py"), "{e}");
}

#[test]
fn few_requests_are_read_at_once_and_keep_their_place_when_the_client_leaves() {
    let h = host_with(4, 8);
    h.seen.lock().unwrap().hold_reading = true;
    let slow = line("slow", 20).to_string();
    let all: Vec<_> = (0..12).map(|_| open(h.at, "application/json", slow.as_bytes())).collect();
    until("four are read", || h.seen.lock().unwrap().reading == PARSERS);
    drop(all);
    std::thread::sleep(Duration::from_millis(100));
    // Those that waited to be read have left; the four that are being read still count.
    assert_eq!(h.seen.lock().unwrap().reading, PARSERS);
    h.seen.lock().unwrap().hold_reading = false;
    until("nothing is read", || h.seen.lock().unwrap().reading == 0);
    assert_eq!(h.seen.lock().unwrap().most_reading, PARSERS);

    let h = host_with(1, 0);
    h.seen.lock().unwrap().hold_reading = true;
    let left = open(h.at, "application/json", slow.as_bytes());
    until("it is read", || h.seen.lock().unwrap().reading == 1);
    drop(left);
    std::thread::sleep(Duration::from_millis(100));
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

/// Counts what the tests of this program hold, for `requests_for_the_memory`.
struct Counting;
static HELD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static MOST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

unsafe impl std::alloc::GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        MOST.fetch_max(HELD.fetch_add(l.size(), Ordering::Relaxed) + l.size(), Ordering::Relaxed);
        std::alloc::System.alloc(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, to: usize) -> *mut u8 {
        if to > l.size() {
            MOST.fetch_max(HELD.fetch_add(to - l.size(), Ordering::Relaxed) + to - l.size(), Ordering::Relaxed);
        } else {
            HELD.fetch_sub(l.size() - to, Ordering::Relaxed);
        }
        std::alloc::System.realloc(p, l, to)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        HELD.fetch_sub(l.size(), Ordering::Relaxed);
        std::alloc::System.dealloc(p, l)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

#[test]
#[ignore = "watches the clock"]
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
            let before = HELD.load(Ordering::Relaxed);
            MOST.store(before, Ordering::Relaxed);
            std::thread::scope(|scope| {
                for _ in 0..40 {
                    scope.spawn(|| {
                        let tcp = open_at(h.at, path, "application/json", body.as_bytes());
                        if leaves || clips {
                            std::thread::sleep(Duration::from_millis(if leaves { 0 } else { 3000 }));
                        } else {
                            let status = read(tcp).status;
                            assert!(status == 400 || status == 503, "{what}: {status}");
                        }
                    });
                }
            });
            let most = MOST.load(Ordering::Relaxed) - before;
            println!("{what}, clients {}: at most {} MiB of {}", if leaves { "leave" } else { "stay" }, most / MIB, bound / MIB);
            assert!(most < bound);
            until("nothing is left", || HELD.load(Ordering::Relaxed) < before + 20 * MIB);
        }
    }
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
    let h = host_with(3, 4);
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
#[ignore = "watches the clock"]
fn the_sound_of_a_line_keeps_its_order_when_the_codec_is_behind() {
    let h = host_timed(4, 4, Times { sound: Duration::from_millis(40), ..USUAL });
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    let all: Vec<_> = (0..4).map(|i| open(h.at, "application/json", if i % 2 == 0 { streamed("Hello.", 20) } else { line("Hello.", 20) }.to_string().as_bytes())).collect();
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
#[ignore = "watches the clock"]
fn fewer_places_than_lines_with_the_same_new_voice() {
    let h = host_timed(2, 8, Times { voice: Duration::from_millis(50), ..USUAL });
    std::thread::scope(|scope| {
        let h = &h;
        for i in 0..7 {
            scope.spawn(move || assert_eq!(post(h, line("Hello.", 20 + i % 2)).spoken(5).0, 20 + (i % 2) as i16));
        }
    });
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

/// The wait for the clips of others has no end of its own here. So a line that starts while clips are held did not
/// wait for them, however slow the machine is, and one that waits wrongly never starts.
fn host_that_gathers() -> Host {
    host_timed(12, 12, Times { waits: Waits { gather: FOR_EVER, ..worker::WAITS }, ..USUAL })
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
    let h = host_timed(12, 12, Times { waits: Waits { gather: Duration::from_millis(50), ..worker::WAITS }, ..USUAL });
    h.hold_clips(true);
    let all: Vec<_> = (0..3).map(|i| sent(&h, line("Hello.", 20 + i), i as u64 + 1)).collect();
    h.let_one_clip_through();
    until("the first line starts without the others", || starts(&h).len() == 1);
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
    // Every place is free again: 36 of them.
    until("nobody waits", || health(&h).json()["waiting"] == 0 && health(&h).json()["speaking"] == 0);
    let all: Vec<_> = (0..36).map(|_| open(h.at, "application/json", line("Hello.", 50).to_string().as_bytes())).collect();
    all.into_iter().for_each(|a| assert_eq!(read_status(a), 200));
}

fn read_status(tcp: TcpStream) -> u16 {
    read(tcp).status
}

#[test]
#[ignore = "watches the clock"]
fn clips_that_wait_are_not_read_beside_a_stream_without_time_to_spare() {
    let h = host_timed(12, 12, Times { clip: Duration::from_millis(150), ..USUAL });
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.hold_clips(true);
    let new: Vec<_> = (30..36).map(|v| open(h.at, "application/json", line("Hello.", v).to_string().as_bytes())).collect();
    until("they wait", || health(&h).json()["waiting"] == 6);
    // The sound of its frames is so short that it never has time to spare.
    let mut stream = open(h.at, "application/json", streamed("A long one", 20).to_string().as_bytes());
    stream.read_exact(&mut [0; 300]).unwrap();
    let before = h.seen.lock().unwrap().encoded;
    h.hold_clips(false);
    std::thread::sleep(Duration::from_millis(700));
    let read_beside = h.seen.lock().unwrap().encoded - before;
    assert!(read_beside <= 1, "{read_beside} clips");
    drop(stream);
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
    h.seen.lock().unwrap().hold_step = true;
    let before = { let seen = h.seen.lock().unwrap(); seen.encoded };
    h.hold_clips(false);
    // All in one step, which does not end before.
    until("all three are read", || h.seen.lock().unwrap().encoded == before + 3);
    h.seen.lock().unwrap().hold_step = false;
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
    let waits = Waits { first_sound: FOR_EVER, ..worker::WAITS };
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
    let h = host();
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    h.seen.lock().unwrap().hold_step = true;
    let hangs = open(h.at, "application/json", line("Hello.", 20).to_string().as_bytes());
    until("the step takes long", || step(&h) > 0.5);
    let now = health(&h).json();
    assert_eq!(now["speaking"].as_u64().unwrap() + now["waiting"].as_u64().unwrap(), 1);
    h.seen.lock().unwrap().hold_step = false;
    assert_eq!(read(hangs).status, 200);
    // A clip, while another line speaks.
    let long = open(h.at, "application/json", line("A long one", 20).to_string().as_bytes());
    until("it speaks", || health(&h).json()["speaking"] == 1);
    until("no step takes long any more", || step(&h) < 0.4);
    h.hold_clips(true);
    let waits = open(h.at, "application/json", line("Hello.", 30).to_string().as_bytes());
    until("the clip takes long", || step(&h) > 0.5);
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
#[ignore = "watches the clock"]
fn a_voice_that_cannot_be_kept_ahead_waits_for_a_place() {
    let h = host_timed(12, 12, Times { voice: Duration::from_millis(5), step: Duration::from_millis(20), ..USUAL });
    assert_eq!(post(&h, line("Hello.", 20)).status, 200);
    // As many streams as may speak, until they are dropped below, with much time to spare.
    let mut streams: Vec<_> = (0..BESIDE_STREAMS).map(|_| open(h.at, "application/json", big(json!({"max_new_tokens": 2000})).as_bytes())).collect();
    streams.iter_mut().for_each(|s| s.read_exact(&mut [0; 200]).unwrap());
    let before = h.seen.lock().unwrap().voices;
    let waits = open(h.at, "application/json", line("Hello.", 77).to_string().as_bytes());
    until("its voice was read", || h.seen.lock().unwrap().voices > before);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(health(&h).json()["waiting"], 1, "it is not refused");
    drop(streams);
    assert_eq!(read(waits).spoken(5).0, 77);
    assert_eq!(h.seen.lock().unwrap().voices - before, 2, "once ahead, and once with its text");
    until("the server ended the streams", || h.seen.lock().unwrap().dropped == BESIDE_STREAMS);
}

#[test]
fn a_deletion_keeps_its_place_until_the_engine_has_done_it() {
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let (asks, engine) = mpsc::channel();
    let places = Arc::new(Semaphore::new(2));
    let server = Server {
        asks, places: places.clone(), all_places: 2, bodies: connection::room_for_bodies(), parsers: Arc::new(Semaphore::new(PARSERS)), idle: IDLE, is_local: true,
        cx: Arc::new(context(&Arc::default())), load: Arc::default(), slots: 1, beside_streams: 1,
    };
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
