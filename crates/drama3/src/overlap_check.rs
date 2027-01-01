//! Engine, codec and the encoder of clips at the same time against each alone, on the real weights.

use crate::batch_check::{codes_of, enough_lines, read_lines, without_state};
use crate::commands::{by_way_of, clear_output, inputs_of, last_line, read_json, write, Request};
use fuego_drama3::record::{engine, sha256_file};
use fuego_drama3::codec::{self, ClipEncoder, ClipMode, CodecFile, SAMPLE_RATE};
use fuego_drama3::{Codec, Drama3Batch, Drama3Runner, Frame, LineId, Prompt, SamplerParams, Snapshot, StepOut, MAX_LINES, PROMPT_TIME};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const FRAMES: usize = 40;
/// Frame after which the state of a line is compared.
const STATE_AT: usize = 20;
/// Of the lines, one in this many has its state compared in a round: reading it back holds the engine up.
const STATES: usize = 3;
/// Jobs of the codec: eight kinds, each for two clips.
const KINDS: usize = 8;
const JOBS: usize = 2 * KINDS;

struct Script { voices: Vec<Snapshot>, lines: Vec<(usize, Prompt, SamplerParams)> }

struct Round { frames: Vec<Vec<Frame>>, states: Vec<Option<Snapshot>>, voices_same: bool }

impl Script {
    /// One round of the engine: all voices together, then 12 lines, by turns with their whole prompt, with a saved
    /// voice, with a new voice that is kept, and with a voice that is read in steps of the others first.
    /// `state` says for which lines the state is saved.
    fn round(&self, batch: &mut Drama3Batch, state: impl Fn(usize) -> bool) -> Result<Round, String> {
        let read = batch.read_voices(&self.lines.iter().map(|l| &l.1).collect::<Vec<_>>())?;
        let mut same = self.lines.iter().zip(&read).all(|(l, v)| self.voices[l.0].same_state(v));
        let params = |i: usize| SamplerParams::with_seed(i as u64);
        let n = MAX_LINES.min(self.lines.len());
        let mut ids: Vec<LineId> = Vec::new();
        for (i, (voice, prompt, _)) in self.lines[..n].iter().enumerate() {
            ids.push(match i % 4 {
                0 => batch.admit_prompt(prompt, params(i), FRAMES)?,
                1 => batch.admit(&self.voices[*voice], prompt, params(i), FRAMES)?,
                2 => batch.admit_new_voice(prompt, params(i), FRAMES)?,
                _ => batch.admit_voice(prompt)?,
            });
        }
        let (mut frames, mut states, mut voices_read) = (vec![Vec::new(); n], (0..n).map(|_| None).collect::<Vec<_>>(), 0);
        while !batch.speaking().is_empty() {
            for (id, out) in batch.step(PROMPT_TIME)? {
                let i = ids.iter().position(|x| *x == id).ok_or("a result of an unknown line")?;
                let (voice, prompt, _) = &self.lines[i];
                match out {
                    StepOut::Frame(f) => {
                        frames[i].push(f);
                        if frames[i].len() == STATE_AT && state(i) {
                            states[i] = Some(batch.snapshot(id)?);
                        }
                    }
                    StepOut::VoiceRead if i % 4 == 2 => {
                        same &= batch.take_voice(id).is_some_and(|v| self.voices[*voice].same_state(&v));
                        voices_read += 1;
                    }
                    StepOut::VoiceRead => {
                        let read = batch.snapshot(id)?;
                        same &= self.voices[*voice].same_state(&read);
                        voices_read += 1;
                        batch.drop_line(id);
                        ids[i] = batch.admit(&read, prompt, params(i), FRAMES)?;
                    }
                    StepOut::Fault => return Err(format!("line {i} has numbers that are not finite")),
                    _ => {}
                }
            }
        }
        if voices_read != (0..n).filter(|i| i % 4 >= 2).count() {
            return Err(format!("only {voices_read} voices were read while lines spoke"));
        }
        Ok(Round { frames, states, voices_same: same })
    }
}

type Clip = (Vec<[u16; 10]>, Vec<f32>);

/// Codes or sound of job `k`, as bits.
fn job(codec: &mut Codec, clips: &[Clip], k: usize) -> Result<Vec<u32>, String> {
    let (codes, sound) = &clips[k / KINDS];
    let bits = |x: Vec<f32>| x.into_iter().map(f32::to_bits).collect();
    let numbers = |x: Vec<[u16; 10]>| x.into_iter().flatten().map(u32::from).collect();
    Ok(match k % KINDS {
        0 => numbers(codec.encode(sound)?),
        1 => numbers(codec.encode(&sound[..sound.len() / 3])?),
        2 => {
            // The output of every block too: codes can hide a small difference.
            codec.trace = Some(Default::default());
            let codes = codec.encode(&sound[..sound.len() / 4]);
            let blocks = codec.trace.take().unwrap_or_default();
            codes?;
            bits(blocks.into_values().flatten().collect())
        }
        3 => bits(codec.decode(codes)?),
        4 => bits(codec.decode(&codes[..codes.len().min(5)])?),
        n => {
            // Streams of 12, 7 and 1 lines, six calls of one frame.
            let mut streams: Vec<_> = (0..[12, 7, 1][n - 5]).map(|_| codec.stream()).collect();
            let mut all = Vec::new();
            for step in 0..6 {
                let mut call: Vec<_> = streams.iter_mut().enumerate().map(|(i, s)| (s, &codes[i + step..i + step + 1])).collect();
                all.extend(codec.decode_together(&mut call)?.concat());
            }
            bits(all)
        }
    })
}

/// Sound of the codec as a clip.
fn clip_of(sound: &[f32]) -> codec::Clip {
    codec::Clip { rate: SAMPLE_RATE, channels: 1, samples: sound.to_vec() }
}

/// Drops a `ClipEncoder` in the middle of a clip while another waits: the one that runs has to give its codes, and
/// the one that waits must never be heard of.
fn check_drop(codec_file: &CodecFile, codec: &mut Codec, sound: &[f32]) -> Result<(), String> {
    let long = sound.repeat(3); // long enough to be still running when the encoder is dropped
    let want = codec.encode(&long)?;
    let encoder = ClipEncoder::start_with(codec_file, &ClipMode::Exact)?;
    let (sent, codes) = std::sync::mpsc::channel();
    for (i, clip) in [sound, &long, sound].into_iter().enumerate() {
        let sent = sent.clone();
        encoder.encode(ClipMode::Exact.samples(&clip_of(clip))?, move |x| { let _ = sent.send((i, x)); })?;
    }
    drop(sent);
    let first = codes.recv().map_err(|_| "the first clip was dropped")?.0;
    std::thread::sleep(Duration::from_millis(5)); // the second runs now
    drop(encoder);
    let rest: Vec<_> = codes.iter().collect();
    match &rest[..] {
        [(1, Ok(codes))] if first == 0 && *codes == want => Ok(()),
        _ => Err(format!("after the drop of a clip encoder, clips {:?} came; expected only 1, with its codes", rest.iter().map(|r| r.0).collect::<Vec<_>>())),
    }
}

/// `drama3-overlap-check --model-dir DIR --codec-dir DIR --request LINES.json --out FILE`: a codec works through
/// its jobs in random order with random pauses, and a `ClipEncoder` through clip after clip, while the engine reads
/// and speaks, for a minute or for OVERLAP_SECONDS. All results must be those of each alone. The first job is the first `encode` of its codec, which
/// loads the encoder. The request needs 12 lines, and its clips at least 17 frames. That kernels of both really ran at the
/// same time is for a trace to show: equal results alone are no evidence of it, and the last line says so. With `--bf16-encoder DIR` the `ClipEncoder` is the one that rounds as SGLang-Omni does.
pub fn run(model_dir: &str, request: &str, out: &str, max_seq: usize, codec_dir: Option<&str>, bf16_encoder: Option<&str>) -> Result<(), String> {
    let requests = read_json::<Vec<Request>>(Path::new(request))?;
    clear_output(Path::new(out), &[inputs_of(model_dir, request, &requests), codec_dir.iter().chain(&bf16_encoder).map(PathBuf::from).collect()].concat())?;
    enough_lines(requests.len())?;
    let seconds = std::env::var("OVERLAP_SECONDS").map_or(Ok(60), |s| s.parse()).map_err(|e| format!("OVERLAP_SECONDS: {e}"))?;
    let codec_dir = codec_dir.ok_or("needs --codec-dir")?;
    let program = sha256_file(&std::env::current_exe().map_err(|e| e.to_string())?)?;
    println!("program {program}, {}", engine());
    let mode = ClipMode::open(bf16_encoder.map(Path::new))?;
    let codec_file = CodecFile::open(codec_dir)?;
    let mut runner = Drama3Runner::load(model_dir, max_seq)?;
    let mut codec = Codec::of(codec_file.clone())?;
    let (voices, lines) = read_lines(&mut runner, model_dir, request)?;
    let first = runner.cfg().semantic_begin;
    let mut clips = Vec::new();
    for v in voices.iter().take(2) {
        let codes: Vec<[u16; 10]> = v.rows().iter().filter(|r| (first..first + 4096).contains(&r[0])).map(codes_of).collect();
        if codes.len() < 17 {
            return Err(format!("a clip has {} frames; the check needs 17", codes.len()));
        }
        let mut sound = codec.decode(&codes)?;
        sound.iter_mut().for_each(|s| *s = s.clamp(-1.0, 1.0)); // as a clip has it
        clips.push((codes, sound));
    }
    if clips.len() < 2 {
        return Err("the check needs two voices".into());
    }
    let script = Script { voices, lines };
    let mut batch = Drama3Batch::new(runner, MAX_LINES)?;
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;

    // Alone, one after the other.
    let (mut want, mut codec_alone) = (Vec::new(), [0.0; JOBS]);
    for k in 0..JOBS { job(&mut codec, &clips, k)?; }
    for (k, time) in codec_alone.iter_mut().enumerate() {
        let t = Instant::now();
        want.push(job(&mut codec, &clips, k)?);
        *time = ms(t);
    }
    // The encoder keeps its buffers: a short clip after long ones has to give what it gives as the first.
    if job(&mut Codec::of(codec_file.clone())?, &clips, 2)? != want[2] {
        return Err("an earlier clip changes a later one in the encoder".into());
    }
    check_drop(&codec_file, &mut codec, &clips[0].1)?;
    let alone = script.round(&mut batch, |_| true)?;
    // Whether a round has the frames, the voices and the saved states of the engine alone.
    let same = |r: &Round| {
        let states = r.states.iter().zip(&alone.states).all(|(a, b)| match (a, b) {
            (Some(a), Some(b)) => a.same_state(b),
            (None, _) => true, // not saved in this round
            (Some(_), None) => false,
        });
        r.voices_same && r.frames == alone.frames && states
    };
    let t = Instant::now();
    let again = script.round(&mut batch, |i| i % STATES == 0)?;
    let engine_alone = ms(t);
    if !same(&alone) || !same(&again) {
        return Err("the engine alone does not repeat itself".into());
    }
    if (0..STATES).any(|s| alone.states.iter().skip(s).step_by(STATES).all(Option::is_none)) {
        return Err(format!("no line of a group speaks {STATE_AT} frames"));
    }

    drop(codec);
    let mut codec = Codec::of(codec_file.clone())?; // has not encoded yet
    let encoder = ClipEncoder::start_with(&codec_file, &mode)?;
    // Two clips, each whole and a third of it: the clips and lengths of the jobs that encode.
    let encode = |k: usize| -> Result<Vec<u32>, String> {
        let sound = &clips[k / 2].1;
        let (sent, codes) = std::sync::mpsc::channel();
        encoder.encode(mode.samples(&clip_of(&sound[..if k % 2 == 0 { sound.len() } else { sound.len() / 3 }]))?, move |x| { let _ = sent.send(x); })?;
        Ok(codes.recv().map_err(|_| "a clip was dropped")??.into_iter().flatten().map(u32::from).collect())
    };
    let want_clips = match bf16_encoder {
        Some(_) => (0..4).map(encode).collect::<Result<Vec<_>, _>>()?, // its own codes alone; they are not the exact ones
        None => (0..4).map(|k| want[k / 2 * KINDS + k % 2].clone()).collect(),
    };
    let stop = AtomicBool::new(false);
    let start = Instant::now();
    let (engine_side, codec_side, clip_side) = std::thread::scope(|s| {
        let side = s.spawn(|| -> Result<_, String> {
            let (mut seed, mut done, mut wrong, mut time) = (0x9E3779B97F4A7C15u64, [0usize; JOBS], [0usize; JOBS], [0.0; JOBS]);
            let mut k = 0;
            while !stop.load(Ordering::Relaxed) {
                let t = Instant::now();
                let got = job(&mut codec, &clips, k)?;
                time[k] += ms(t);
                done[k] += 1;
                wrong[k] += (got != want[k]) as usize;
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                std::thread::sleep(Duration::from_micros(if seed & 1 == 0 { 0 } else { (seed >> 8) % 15000 }));
                k = (seed >> 32) as usize % JOBS;
            }
            Ok((done, wrong, time))
        });
        let side_clips = s.spawn(|| -> Result<_, String> {
            let (mut done, mut wrong) = (0usize, 0usize);
            while !stop.load(Ordering::Relaxed) {
                let k = done % 4;
                wrong += (encode(k)? != want_clips[k]) as usize;
                done += 1;
            }
            Ok((done, wrong))
        });
        let mut speak = || -> Result<_, String> {
            let (mut rounds, mut wrong, mut states) = (0usize, 0usize, 0usize);
            while start.elapsed() < Duration::from_secs(seconds) {
                let r = script.round(&mut batch, |i| i % STATES == rounds % STATES)?;
                rounds += 1;
                wrong += !same(&r) as usize;
                states += r.states.iter().flatten().count();
            }
            Ok((rounds, wrong, states, ms(start) / rounds as f64))
        };
        let made = speak();
        stop.store(true, Ordering::Relaxed); // also after an error, or the codec would go on for ever
        let codec_side = side.join().unwrap_or_else(|_| Err("the codec thread panicked".into()));
        (made, codec_side, side_clips.join().unwrap_or_else(|_| Err("the thread for clips panicked".into())))
    });
    let ((rounds, rounds_wrong, states, engine_together), (done, wrong, time), (clips_done, clips_wrong)) = (engine_side?, codec_side?, clip_side?);
    let codec_together: Vec<f64> = (0..JOBS).map(|k| time[k] / done[k].max(1) as f64).collect();
    let absent: Vec<usize> = (0..alone.states.len()).filter(|&i| alone.states[i].is_none()).collect();
    let report = json!({
        "program": program, "engine": engine(), "states": { "compared": states, "lines_without": absent },
        "rounds": { "done": rounds, "wrong": rounds_wrong, "alone_ms": engine_alone, "together_ms": engine_together },
        "codec": { "jobs": done, "wrong": wrong, "alone_ms": codec_alone, "together_ms": codec_together },
        "clips": { "done": clips_done, "wrong": clips_wrong },
        "cublas_workspace_config": std::env::var("CUBLAS_WORKSPACE_CONFIG").ok(),
    });
    write(Path::new(out), report.to_string().as_bytes())?;
    let (jobs, jobs_wrong) = (done.iter().sum::<usize>(), wrong.iter().sum::<usize>());
    println!("{rounds} rounds of the engine, {rounds_wrong} wrong, {engine_alone:.0} ms alone and {engine_together:.0} together; {jobs} jobs of the codec, {jobs_wrong} wrong {wrong:?}; {clips_done} clips, {clips_wrong} wrong");
    if rounds_wrong + jobs_wrong + clips_wrong > 0 {
        return Err("results differ while both work".into());
    }
    if rounds < STATES || done.contains(&0) || clips_done < 4 {
        return Err(format!("too short: {rounds} rounds, jobs {done:?}, {clips_done} clips"));
    }
    let mut left_out = vec!["whether kernels of both ran at the same time, which only a trace shows".to_string()];
    left_out.extend(without_state(&absent, STATE_AT));
    let compared = format!("equal to each alone: {rounds} rounds with {states} states, {jobs} jobs, {clips_done} clips");
    println!("{}", last_line(&by_way_of(compared, bf16_encoder.map(|_| "clips read as SGLang-Omni does")), &left_out));
    Ok(())
}
