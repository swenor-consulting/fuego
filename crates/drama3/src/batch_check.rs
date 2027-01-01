//! Checks and times of several lines at once, on the real weights.

use crate::commands::{base_of, by_way_of, clear_output, generate, inputs_of, last_line, load_tokenizer, read_json, write, Request};
use fuego_drama3::{BatchError, Drama3Batch, Drama3Config, Drama3Runner, Frame, JoinedPrompts, LineId, Prompt, SamplerParams, Snapshot, StepOut, MAX_LINES, PROMPT_TIME};
use fuego_drama3::codec::{wav_pcm16, ClipEncoder, ClipMode, ClipSamples, Codec, CodecFile, FRAME_SAMPLES, SAMPLE_RATE};
use fuego_drama3::record::engine_with;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Frame at which the state of a line in a batch is compared with the line alone.
const STATE_AT: usize = 24;
/// Longest line of the checks, so that a run stays short.
const LIMIT: usize = 200;
/// Prompt rows of the first lines together: more than two passes beside others take, and no more than one pass takes
/// when nobody speaks.
const FIRST_ROWS: std::ops::RangeInclusive<usize> = 2049..=2560;
/// Rows of the prompt whose voice is longer than one pass takes. It is line 0 with more of its clip.
const LONG_ROWS: usize = 1200;
/// Rows of a voice that leaves no room for its text in a pass beside others. It is made of line 0 too.
const FULL_ROWS: usize = 1024;

/// Frames after which a line rests.
const REST_AT: usize = 5;

/// A line as the runner makes it alone; what every batch has to repeat.
struct Alone {
    voice: usize,
    prompt: Prompt,
    params: SamplerParams,
    limit: usize,
    frames: Vec<Frame>,
    last: StepOut,
    /// Frames made and the state then: after `STATE_AT` frames, and before the last one.
    states: Vec<(usize, Snapshot)>,
    /// Frames for which the repeat rule drew again.
    redraws: usize,
}

/// What a batch made of a line.
#[derive(Default)]
struct Made { frames: Vec<Frame>, last: Option<StepOut> }

/// Whether nothing came for a line since it had so many frames, its end neither: that one brings no frame.
fn no_event_since(frames: usize, made: &Made) -> bool {
    made.frames.len() == frames && made.last.is_none()
}

/// The two longest lines, if both still speak after so many frames.
fn two_that_speak(lengths: &[usize], after: usize) -> Option<[usize; 2]> {
    let mut order: Vec<_> = (0..lengths.len()).filter(|&i| lengths[i] > after).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(lengths[i]));
    order.first_chunk().copied()
}

struct Lines { voices: Vec<Snapshot>, lines: Vec<Alone> }

impl Lines {
    fn admit(&self, batch: &mut Drama3Batch, i: usize) -> Result<LineId, BatchError> {
        let l = &self.lines[i];
        batch.admit(&self.voices[l.voice], &l.prompt, l.params, l.limit)
    }

    /// Makes a line alone and keeps what a batch is compared with. Returns its number.
    fn add(&mut self, runner: &mut Drama3Runner, voice: usize, prompt: Prompt, params: SamplerParams, limit: usize) -> Result<usize, String> {
        runner.resume(&self.voices[voice], &prompt)?;
        let (mut frames, mut states, mut redraws, mut ended) = (Vec::new(), Vec::new(), 0, false);
        while !ended && frames.len() < limit {
            let step = frames.len() as u32;
            let first = runner.sample_with(&params, step, None, 0)?.frame[0];
            let f = runner.sample(&params, step, None)?.frame;
            redraws += usize::from(first != f[0]);
            ended = f[0] == runner.cfg().eos;
            if !ended {
                frames.push(f);
                runner.advance(&[f])?;
                if frames.len() == STATE_AT {
                    states.push((STATE_AT, runner.snapshot()?));
                }
            }
        }
        if frames.len() > STATE_AT + 1 {
            runner.restore(&states[0].1)?;
            for f in &frames[STATE_AT..frames.len() - 1] { runner.advance(&[*f])? }
            states.push((frames.len() - 1, runner.snapshot()?));
        }
        let last = if ended { StepOut::End } else { StepOut::Cut };
        println!("line {}: voice {voice}, prompt of {} rows, {} frames alone, {redraws} drawn again, {last:?}", self.lines.len(), prompt.rows.len(), frames.len());
        self.lines.push(Alone { voice, prompt, params, limit, frames, last, states, redraws });
        Ok(self.lines.len() - 1)
    }

    fn agrees(&self, i: usize, made: &Made) -> bool {
        same_as_alone(&self.lines[i].frames, self.lines[i].last, &[], made, &[])
    }
}

/// Whether a batch made a line as it was made alone: the frames, the end, and all states that could be compared.
/// `states` says after how many frames the line alone has one, `equal` what each comparison gave.
fn same_as_alone(frames: &[Frame], last: StepOut, states: &[usize], made: &Made, equal: &[bool]) -> bool {
    // A line that is cut leaves with its last frame, so a state then is not seen.
    let seen = states.iter().filter(|&&n| n < frames.len() || last == StepOut::End).count();
    made.frames == frames && made.last == Some(last) && equal.iter().filter(|&&same| same).count() == seen
}

/// Prompts of a list of requests, and the state after each distinct reference turn.
pub(crate) fn read_lines(runner: &mut Drama3Runner, model_dir: &str, request: &str) -> Result<(Vec<Snapshot>, Vec<(usize, Prompt, SamplerParams)>), String> {
    let (cfg, tokenizer) = (Drama3Config::load(model_dir)?, load_tokenizer(model_dir)?);
    let (mut voices, mut lines) = (Vec::<Snapshot>::new(), Vec::new());
    for r in read_json::<Vec<Request>>(Path::new(request))? {
        let (prompt, _, _) = r.prompt(base_of(request), &cfg, &tokenizer)?;
        let voice = match voices.iter().position(|v| prompt.check_voice(v.rows()).is_ok()) {
            Some(v) => v,
            None => {
                voices.push(runner.voice(&prompt)?);
                voices.len() - 1
            }
        };
        lines.push((voice, prompt, r.sampler()));
    }
    Ok((voices, lines))
}

/// A prompt that goes on with `rows` where a saved state ends.
fn after(state: &Snapshot, rows: &[Frame]) -> Prompt {
    Prompt { rows: [state.rows(), rows].concat(), reference_rows: state.rows().len() }
}

/// The speech rows of the first clip in the reference turn; empty without one.
fn first_clip(prompt: &Prompt, first_code: i32) -> std::ops::Range<usize> {
    let voice = &prompt.rows[..prompt.reference_rows];
    let speech = |f: &Frame| (first_code..first_code + 4096).contains(&f[0]);
    let first = voice.iter().position(speech).unwrap_or(0);
    first..first + voice[first..].iter().take_while(|f| speech(f)).count()
}

/// The prompt with a longer or other clip: `change` gets the rows of `first_clip`.
fn with_clip(prompt: &Prompt, first_code: i32, change: impl FnOnce(&[Frame]) -> Vec<Frame>) -> Prompt {
    let old = first_clip(prompt, first_code);
    let clip = change(&prompt.rows[old.clone()]);
    let reference_rows = prompt.reference_rows - old.len() + clip.len();
    Prompt { rows: [&prompt.rows[..old.start], &clip, &prompt.rows[old.end..]].concat(), reference_rows }
}

/// Where the clip of line `i` begins to be another voice.
fn begins_at(i: usize) -> usize {
    5 * i + 3
}

/// One step, sorted by line.
fn step(batch: &mut Drama3Batch, made: &mut BTreeMap<usize, Made>, ids: &mut Vec<(LineId, usize)>) -> Result<(), String> {
    step_for(batch, made, ids, PROMPT_TIME)
}

fn step_for(batch: &mut Drama3Batch, made: &mut BTreeMap<usize, Made>, ids: &mut Vec<(LineId, usize)>, prompts: Duration) -> Result<(), String> {
    for (id, out) in batch.step(prompts)? {
        let i = ids.iter().find(|x| x.0 == id).ok_or("a step returned a line that had left")?.1;
        let m = made.entry(i).or_default();
        match out {
            StepOut::Frame(f) => m.frames.push(f),
            end => {
                m.last = Some(end);
                ids.retain(|x| x.0 != id);
            }
        }
    }
    Ok(())
}

/// `step_for` that also takes the voices which lines keep.
fn step_keeping(
    batch: &mut Drama3Batch, made: &mut BTreeMap<usize, Made>, ids: &mut Vec<(LineId, usize)>, prompts: Duration, kept: &mut Vec<(usize, Arc<Snapshot>)>,
) -> Result<(), String> {
    for (id, out) in batch.step(prompts)? {
        let i = ids.iter().find(|x| x.0 == id).ok_or("a step returned a line that had left")?.1;
        match out {
            StepOut::VoiceRead => kept.push((i, batch.take_voice(id).ok_or("a voice that was read is not there")?)),
            StepOut::Frame(f) => made.entry(i).or_default().frames.push(f),
            end => {
                made.entry(i).or_default().last = Some(end);
                ids.retain(|x| x.0 != id);
            }
        }
    }
    Ok(())
}

/// Makes steps until `state` gives the state of a line, as it does not while the line's prompt is being read. Every other
/// error ends that, and so does a step after which the line has spoken or left: its state would never come.
fn until_state<T>(on: &mut T, state: impl Fn(&mut T) -> Result<(), BatchError>, step: impl Fn(&mut T) -> Result<bool, String>) -> Result<(), String> {
    while let Err(why) = state(on) {
        if !matches!(why, BatchError::Caller(_)) {
            return Err(why.into());
        }
        if step(on)? {
            return Err(format!("a line spoke or left before its state could be saved: {why}"));
        }
    }
    Ok(())
}

/// The runner, with joined prompt products if asked for: then every check and every time is one of them.
fn load(model_dir: &str, max_seq: usize, joined: bool) -> Result<Drama3Runner, String> {
    let joined = joined.then(JoinedPrompts::prepare).transpose()?;
    let mut runner = Drama3Runner::load(model_dir, max_seq)?;
    if let Some(joined) = joined {
        runner.join_prompts(joined);
        println!("prompt products: {}", JoinedPrompts::NAME);
    }
    Ok(runner)
}

/// The checks fill every slot with a line of its own.
pub(crate) fn enough_lines(n: usize) -> Result<(), String> {
    if n < MAX_LINES { Err(format!("needs {MAX_LINES} lines; got {n}")) } else { Ok(()) }
}

/// What `lines_fit` looks at in a line: its voice, the rows of its prompt and of the reference turn, and the frames of
/// its first clip.
#[derive(Clone, Copy)]
struct Size { voice: usize, rows: usize, reference_rows: usize, clip: usize }

/// What the checks need of the voices and prompts. What they need of the speech shows only when the lines are made; see
/// the README.
fn lines_fit(lines: &[Size]) -> Result<(), String> {
    enough_lines(lines.len())?;
    let first = &lines[..MAX_LINES];
    let voices = first.iter().map(|l| l.voice).collect::<BTreeSet<_>>().len();
    if voices != 2 {
        return Err(format!("needs two voices in the first {MAX_LINES} lines; got {voices}"));
    }
    // Line 3 is cut after its first frame.
    let family = first.iter().enumerate().filter(|(i, l)| *i != 3 && l.voice == first[2].voice).count();
    if family < 4 {
        return Err(format!("needs four of the first {MAX_LINES} lines with the voice of line 2, without line 3; got {family}"));
    }
    let rows: usize = first.iter().map(|l| l.rows).sum();
    if !FIRST_ROWS.contains(&rows) {
        return Err(format!("needs {} to {} prompt rows in the first {MAX_LINES} lines; got {rows}", FIRST_ROWS.start(), FIRST_ROWS.end()));
    }
    // Then every place where a clip begins is within it, and two lines get the same voice only if a clip repeats itself.
    let frames = begins_at(MAX_LINES - 1) + 1;
    if let Some((i, l)) = first.iter().enumerate().find(|(_, l)| l.clip < frames) {
        return Err(format!("needs a clip of at least {frames} frames in each of the first {MAX_LINES} lines; line {i} has {}", l.clip));
    }
    let Size { rows, reference_rows, .. } = first[0];
    if rows >= LONG_ROWS {
        return Err(format!("needs at most {} prompt rows in line 0; got {rows}", LONG_ROWS - 1));
    }
    if reference_rows > FULL_ROWS {
        return Err(format!("needs at most {FULL_ROWS} reference rows in line 0; got {reference_rows}"));
    }
    Ok(())
}

/// Batches of twelve that compare every line after the first twelve once: the lines to compare, and all that speak.
fn later_batches(given: usize) -> Vec<(Vec<usize>, Vec<usize>)> {
    let later: Vec<usize> = (MAX_LINES..given).collect();
    // The first lines fill the slots that are left.
    later.chunks(MAX_LINES).map(|lines| (lines.to_vec(), lines.iter().copied().chain(0..MAX_LINES - lines.len()).collect())).collect()
}

/// What a check left out if these lines were over before their state could be compared.
pub(crate) fn without_state(lines: &[usize], frames: usize) -> Option<String> {
    (!lines.is_empty()).then(|| format!("the state after {frames} frames of lines {lines:?}, which have fewer"))
}

/// `drama3-batch-check --model-dir DIR --request LINES.json --out REPORT.json`: LINES.json is a list of at
/// least 12 `drama3` requests that `lines_fit` takes; others are refused. Every line is made alone by the one-line
/// engine, then in batches; frames, ends and states have to be the same bytes. Most checks use the first 12 lines;
/// each later one is compared once, in a batch of 12.
pub fn run_check(model_dir: &str, request: &str, out: &str, max_seq: usize, joined: bool) -> Result<(), String> {
    let requests = read_json::<Vec<Request>>(Path::new(request))?;
    clear_output(Path::new(out), &inputs_of(model_dir, request, &requests))?;
    enough_lines(requests.len())?;
    let mut runner = load(model_dir, max_seq, joined)?;
    let (voices, requests) = read_lines(&mut runner, model_dir, request)?;
    let given = requests.len();
    let (first_code, eos) = (runner.cfg().semantic_begin, runner.cfg().eos);
    lines_fit(&requests.iter().map(|(voice, prompt, _)| {
        Size { voice: *voice, rows: prompt.rows.len(), reference_rows: prompt.reference_rows, clip: first_clip(prompt, first_code).len() }
    }).collect::<Vec<_>>())?;
    let mut all = Lines { voices, lines: Vec::new() };
    for (i, (voice, prompt, base)) in requests.into_iter().enumerate() {
        // Own settings and, for two of them, a limit that cuts the line.
        let params = SamplerParams {
            seed: base.seed + 1000 + i as u64, temperature: [1.0, 0.8, 1.2][i % 3], top_p: [0.9, 0.95, 0.8, 1.0][i % 4],
            top_k: [i32::MAX, 50][i % 2], greedy: (i == 7) as i32,
        };
        all.add(&mut runner, voice, prompt, params, match i { 3 => 1, 5 => 33, _ => LIMIT })?;
    }
    // Twelve voices: each line's own clip, begun at another place.
    let mut twelve = Vec::new();
    for i in 0..MAX_LINES {
        let prompt = with_clip(&all.lines[i].prompt, first_code, |clip| { let mut c = clip.to_vec(); c.rotate_left(begins_at(i)); c });
        all.voices.push(runner.voice(&prompt)?);
        twelve.push(all.add(&mut runner, all.voices.len() - 1, prompt, SamplerParams::with_seed(50 + i as u64), 30)?);
    }
    // A voice of more rows than one pass takes, and one that leaves room for exactly ten frames.
    let mut long = Vec::new();
    for (i, rows, limit) in [(0, LONG_ROWS, 30), (1, max_seq - 10, 10)] {
        let own = &all.lines[i].prompt;
        let more = rows - own.rows.len();
        let prompt = with_clip(own, first_code, |clip| clip.iter().chain(clip.iter().cycle().take(more)).copied().collect());
        all.voices.push(runner.voice(&prompt)?);
        long.push(all.add(&mut runner, all.voices.len() - 1, prompt, SamplerParams::with_seed(70 + i as u64), limit)?);
    }
    // A greedy line right after its last frame: its next draw is the end, whatever the step number.
    let at_end = {
        let l = &all.lines[7];
        runner.resume(&all.voices[l.voice], &l.prompt)?;
        runner.advance(&l.frames[..l.frames.len() - 1])?;
        // One row by itself, as it was made.
        runner.advance(&l.frames[l.frames.len() - 1..])?;
        (l.last == StepOut::End && runner.sample(&l.params, 0, None)?.frame[0] == eos).then(|| runner.snapshot()).transpose()?
    };

    // One row after a saved state: it runs with the one-row products, also beside longer prompts.
    let one_row = {
        let l = all.lines.iter().find(|l| l.frames.len() > STATE_AT).ok_or("every line is too short for the checks")?;
        let (state, row) = (&l.states[0].1, [l.frames[STATE_AT]]);
        runner.restore(state)?;
        runner.advance(&row)?;
        (state, row, l.params, generate(&mut runner, &l.params, 8)?.0)
    };

    let mut failed = Vec::new();
    let mut verdict = |what: &str, good: bool| {
        println!("{what}: {}", if good { "PASS" } else { "FAIL" });
        if !good { failed.push(what.to_string()) }
    };
    let redraws: Vec<usize> = all.lines.iter().map(|l| l.redraws).collect();
    verdict(&format!("1. the repeat rule draws again in the lines alone, times per line: {redraws:?}"), redraws[..MAX_LINES].iter().filter(|&&n| n > 0).count() >= 2);
    // Two states of a line in mid-speech and of a voice that are not finite.
    let spoiled = |runner: &mut Drama3Runner, from: &Snapshot| -> Result<Snapshot, String> {
        runner.restore(from)?;
        let state = runner.snapshot()?;
        state.spoil();
        Ok(state)
    };
    let (bad_speech, bad_voice) = (spoiled(&mut runner, one_row.0)?, spoiled(&mut runner, &all.voices[all.lines[0].voice])?);
    // A state right after a draw, which is kept with its mark, and the state one frame later.
    let marked = {
        runner.restore(one_row.0)?;
        runner.sample(&one_row.2, 0, None)?;
        let state = runner.snapshot()?;
        let f = runner.sample(&one_row.2, 0, None)?.frame;
        runner.advance(&[f])?;
        (state, f, runner.snapshot()?)
    };
    let mut batch = Drama3Batch::new(runner, MAX_LINES)?;

    // 1. All together: frames of the whole line, and the state in the middle.
    let mut table = Vec::new();
    // `rests` says which lines rest in a step: from its number, the line and the first line that is still there. Every step
    // has to do that: a line that rests gives nothing, and one that has spoken and does not rest gives a frame or its end.
    // Also returns how often a line that could go on rested beside four others or more, and then went on.
    let mut run_resting = |batch: &mut Drama3Batch, order: &[usize], report: &[usize], rests: &dyn Fn(usize, usize, usize) -> bool| -> Result<(Vec<usize>, usize), String> {
        let (mut ids, mut made) = (Vec::new(), BTreeMap::<usize, Made>::new());
        for &i in order { ids.push((all.admit(batch, i)?, i)) }
        let (mut woken, mut slept) = (0, BTreeSet::new());
        // Every line goes on in one step of six at least, but for 200 steps in which some rest.
        let most = 300 + 6 * order.iter().map(|&i| all.lines[i].frames.len() + 1).max().unwrap_or(0);
        // A line that rests has the same state after each step.
        let mut seen: BTreeMap<(usize, usize), bool> = BTreeMap::new();
        for number in 0.. {
            let Some(first) = ids.iter().map(|x| x.1).min() else { break };
            let asked: Vec<(LineId, usize, bool, usize)> = ids.iter().map(|&(id, i)| (id, i, rests(number, i, first), made.get(&i).map_or(0, |m| m.frames.len()))).collect();
            asked.iter().for_each(|&(id, _, rests, _)| { batch.rest(id, rests); });
            step(batch, &mut made, &mut ids)?;
            let mut why = (number == most).then(|| format!("lines {:?} are not done after {most} steps", ids.iter().map(|x| x.1).collect::<Vec<_>>()));
            for &(id, i, rested, before) in &asked {
                let goes_on = made.get(&i).map_or(0, |m| m.frames.len()) > before || !ids.iter().any(|x| x.0 == id);
                if rested && goes_on {
                    why = Some(format!("line {i} was to rest in step {number} of {} lines and did not", asked.len()));
                } else if !rested && !goes_on && before > 0 {
                    why = Some(format!("line {i} was to go on in step {number} of {} lines and did not", asked.len()));
                }
                if rested && before > 0 && asked.len() > 4 {
                    slept.insert(i);
                } else if goes_on && slept.remove(&i) {
                    woken += 1;
                }
            }
            if let Some(why) = why {
                println!("  {why}");
                ids.iter().for_each(|x| { batch.drop_line(x.0); });
                return Ok((order.to_vec(), 0));
            }
            for &(id, i) in &ids {
                let made = made.get(&i).map_or(0, |m| m.frames.len());
                if let Some((_, alone)) = all.lines[i].states.iter().find(|s| s.0 == made) {
                    let same = alone.same_state(&batch.snapshot(id)?);
                    seen.entry((i, made)).and_modify(|s| *s &= same).or_insert(same);
                }
            }
        }
        let mut states: BTreeMap<usize, Vec<bool>> = BTreeMap::new();
        seen.into_iter().for_each(|((i, _), same)| states.entry(i).or_default().push(same));
        let mut wrong = Vec::new();
        for &i in order {
            let (l, m) = (&all.lines[i], &made[&i]);
            let same: usize = l.frames.iter().zip(&m.frames).map(|(a, b)| a[1..].iter().zip(&b[1..]).filter(|(a, b)| a == b).count()).sum();
            if report.contains(&i) {
                println!("  line {i}: {same} of {} choices equal, {:?}, states equal: {:?}", l.frames.len() * 10, m.last, states.get(&i));
                table.push(json!({"line": i, "choices": l.frames.len() * 10, "equal": same, "end": format!("{:?}", m.last), "states_equal": states.get(&i)}));
            }
            let at: Vec<usize> = l.states.iter().map(|s| s.0).collect();
            if !same_as_alone(&l.frames, l.last, &at, m, states.get(&i).map_or(&[], |s| s)) {
                wrong.push(i);
            }
        }
        Ok((wrong, woken))
    };
    let first: Vec<usize> = (0..MAX_LINES).collect();
    for (what, rests) in [
        ("each in every third step", (|n, i, _| (n + i) % 3 == 0) as fn(usize, usize, usize) -> bool),
        ("all but the first in five of six steps", |n, i, first| i != first && n % 6 != 0),
        ("some before their first frame, some while others end", |n, i, _| if i % 4 == 1 { n < 9 } else { i % 4 == 2 && (STATE_AT + 1..STATE_AT + 200).contains(&n) }),
    ] {
        let (wrong, woken) = run_resting(&mut batch, &first, &[], &rests)?;
        verdict(
            &format!("5. twelve lines that rest, {what}, make a frame only when they may, went on {woken} times beside four others or more, and give the bytes of each alone; wrong: {wrong:?}"),
            wrong.is_empty() && woken > 0,
        );
    }
    let mut run = |batch: &mut Drama3Batch, order: &[usize], report: &[usize]| run_resting(batch, order, report, &|_, _, _| false).map(|(wrong, _)| wrong);
    let wrong = run(&mut batch, &first, &first)?;
    verdict(&format!("1. twelve lines together give the bytes of each alone; wrong: {wrong:?}"), wrong.is_empty());
    for (lines, order) in later_batches(given) {
        let wrong = run(&mut batch, &order, &lines)?;
        verdict(&format!("1. lines {lines:?}, twelve together, give the bytes of each alone; wrong: {wrong:?}"), wrong.is_empty());
    }

    // 2. The same number of lines, other neighbours in other slots.
    for order in [[11, 0, 9, 2, 7, 4, 5, 6, 3, 8, 1, 10], [6, 6, 6, 6, 6, 6, 0, 6, 6, 6, 6, 6]] {
        // The second order puts one line among eleven copies of another.
        let wrong = if order[0] == 11 { run(&mut batch, &order, &[])? } else {
            let mut ids = Vec::new();
            let mut made = BTreeMap::new();
            for (k, &i) in order.iter().enumerate() { ids.push((all.admit(&mut batch, i)?, k)) }
            while !ids.is_empty() { step(&mut batch, &mut made, &mut ids)? }
            order.iter().enumerate().filter(|(k, &i)| !all.agrees(i, &made[k])).map(|(k, _)| k).collect()
        };
        verdict(&format!("2. other neighbours {order:?} change no byte; wrong: {wrong:?}"), wrong.is_empty());
    }

    let wrong = run(&mut batch, &twelve, &[])?;
    verdict(&format!("1. twelve lines with twelve voices give the bytes of each alone; wrong: {wrong:?}"), wrong.is_empty());

    // Whole prompts of more than 1024 rows in all, so that lines wait for a second pass.
    let whole = |batch: &mut Drama3Batch, i: usize| { let l = &all.lines[i]; batch.admit_prompt(&l.prompt, l.params, l.limit) };
    let (mut ids, mut made) = (Vec::new(), BTreeMap::new());
    for i in 0..MAX_LINES { ids.push((whole(&mut batch, i)?, i)) }
    let rows: usize = all.lines[..MAX_LINES].iter().map(|l| l.prompt.rows.len()).sum();
    step(&mut batch, &mut made, &mut ids)?;
    // One pass for all, as nobody speaks yet.
    let at_once = made.len();
    while !ids.is_empty() { step(&mut batch, &mut made, &mut ids)? }
    let wrong: Vec<_> = (0..MAX_LINES).filter(|i| !all.agrees(*i, &made[i])).collect();
    verdict(&format!("1. twelve whole prompts of {rows} rows in all give the bytes of each alone, {at_once} of them after one step; wrong: {wrong:?}"), at_once == MAX_LINES && wrong.is_empty());

    // One prompt longer than a pass and one that ends the context, beside short ones.
    let (mut ids, mut made) = (Vec::new(), BTreeMap::new());
    for i in [0, long[0], 1, long[1], 2] { ids.push((whole(&mut batch, i)?, i)) }
    ids.push((all.admit(&mut batch, long[1])?, 200));
    while !ids.is_empty() { step(&mut batch, &mut made, &mut ids)? }
    let wrong: Vec<_> = [0, 1, 2, long[0], long[1]].into_iter().filter(|i| !all.agrees(*i, &made[i])).collect();
    let end = &all.lines[long[1]];
    verdict(
        &format!("1. a prompt of {} rows and one that speaks to the last row of the context give their bytes beside short ones; wrong: {wrong:?}", all.lines[long[0]].prompt.rows.len()),
        wrong.is_empty() && all.agrees(long[1], &made[&200]) && end.last == StepOut::Cut && end.prompt.rows.len() + end.frames.len() == max_seq,
    );

    // Lines that enter while others speak: those get a frame in every step.
    let (mut ids, mut made) = (vec![(all.admit(&mut batch, 0)?, 0), (all.admit(&mut batch, 1)?, 1)], BTreeMap::new());
    step(&mut batch, &mut made, &mut ids)?;
    ids.push((whole(&mut batch, 2)?, 2));
    let gone = whole(&mut batch, 5)?;
    let (mut waited, mut every) = (0, true);
    while !made.contains_key(&2) {
        if waited == 1 {
            // Its prompt is half read. The next line takes the slot at once.
            let unread = matches!(batch.snapshot(gone), Err(BatchError::Caller(_)));
            every &= batch.drop_line(gone) && unread;
            ids.push((all.admit(&mut batch, 4)?, 4));
        }
        let before = made[&0].frames.len() + made[&1].frames.len();
        step(&mut batch, &mut made, &mut ids)?;
        every &= made[&0].frames.len() + made[&1].frames.len() == before + 2;
        waited += 1;
    }
    while !ids.is_empty() { step(&mut batch, &mut made, &mut ids)? }
    let wrong: Vec<_> = [0, 1, 2, 4].into_iter().filter(|i| !all.agrees(*i, &made[i])).collect();
    verdict(
        &format!("4. two lines get a frame in each of the {waited} steps in which a whole prompt is read, also when another is dropped half read; wrong: {wrong:?}"),
        every && waited > 2 && wrong.is_empty(),
    );

    // While a line rests, another is dropped, and a whole prompt is read in its slot. The line that rests enters first and the
    // one that is dropped next, so that slot is the lowest free one whenever the third line ends.
    let lengths: Vec<_> = all.lines[..MAX_LINES].iter().map(|l| l.frames.len()).collect();
    let mut left_out = Vec::new();
    if let Some([rests, leaves]) = two_that_speak(&lengths, REST_AT) {
        let mut others = (0..MAX_LINES).filter(|i| ![rests, leaves].contains(i));
        let (third, next) = (others.next().unwrap(), others.next().unwrap());
        let (rested, gone) = (all.admit(&mut batch, rests)?, all.admit(&mut batch, leaves)?);
        let (mut ids, mut made) = (vec![(rested, rests), (gone, leaves), (all.admit(&mut batch, third)?, third)], BTreeMap::new());
        while ids.iter().any(|x| x.0 == rested) && made.get(&rests).is_none_or(|m: &Made| m.frames.len() < REST_AT) { step(&mut batch, &mut made, &mut ids)? }
        batch.rest(rested, true);
        let freed = batch.slot_of(gone);
        batch.drop_line(gone);
        ids.retain(|x| x.0 != gone);
        let new = whole(&mut batch, next)?;
        ids.push((new, next));
        let (rests_in, taken) = (batch.slot_of(rested), batch.slot_of(new));
        let before = made[&rests].frames.len();
        while ids.iter().any(|x| x.0 != rested) { step(&mut batch, &mut made, &mut ids)? }
        let none = no_event_since(before, &made[&rests]) && step(&mut batch, &mut made, &mut ids).is_ok() && no_event_since(before, &made[&rests]);
        batch.rest(rested, false);
        // It is alone now: each step gives a frame or its end.
        let mut woken = true;
        while !ids.is_empty() && woken {
            let before = made[&rests].frames.len();
            step(&mut batch, &mut made, &mut ids)?;
            woken = ids.is_empty() || made[&rests].frames.len() > before;
        }
        if !woken {
            println!("  line {rests} was to go on alone after its rest and did not");
            batch.drop_line(rested);
        }
        let wrong: Vec<_> = [rests, third, next].into_iter().filter(|i| !all.agrees(*i, &made[i])).collect();
        verdict(
            &format!("5. line {rests} rests in slot {rests_in:?} until all others have ended, also line {next} in slot {taken:?}, which line {leaves} had left ({freed:?}); it gives no frame and no end meanwhile, and then its own bytes; wrong: {wrong:?}"),
            none && woken && rests_in.is_some() && taken.is_some() && taken == freed && wrong.is_empty(),
        );
    } else {
        left_out.push(format!("a line that rests while a slot is used again, as no two lines have more than {REST_AT} frames"));
    }

    // While two lines speak: one line reads a voice in many steps. Then a spoiled line and a healthy one read
    // their text together; the fault shows at the first pause, and another line takes the slot at once. The runner
    // reads a voice of its own between two parts.
    let (mut ids, mut made) = (vec![(all.admit(&mut batch, 0)?, 0), (all.admit(&mut batch, 1)?, 1)], BTreeMap::new());
    step(&mut batch, &mut made, &mut ids)?;
    ids.push((whole(&mut batch, long[0])?, long[0]));
    step(&mut batch, &mut made, &mut ids)?;
    ids.push((batch.admit(&bad_voice, &all.lines[0].prompt, SamplerParams::with_seed(1), 9)?, 1000));
    ids.push((all.admit(&mut batch, 2)?, 2));
    step(&mut batch, &mut made, &mut ids)?;
    let at_pause = made[&1000].last == Some(StepOut::Fault) && made[&1000].frames.is_empty() && !made.contains_key(&2);
    ids.push((all.admit(&mut batch, 4)?, 4));
    let l = &all.lines[1];
    let voice_same = batch.voice_alone(&l.prompt)?.same_state(&all.voices[l.voice]);
    let mut before_voice = [false; 2];
    while !ids.is_empty() {
        step(&mut batch, &mut made, &mut ids)?;
        if !made.contains_key(&long[0]) { before_voice = [made.contains_key(&2), made.contains_key(&4)] }
    }
    let wrong: Vec<_> = [0, 1, 2, 4, long[0]].into_iter().filter(|i| !all.agrees(*i, &made[i])).collect();
    verdict(&format!("4. a fault at a pause leaves the healthy prompt beside it and the next line in its slot alone; wrong: {wrong:?}"), at_pause && wrong.is_empty());
    verdict("1. a voice the runner reads during a pause is the same as before, and changes no line", voice_same && wrong.is_empty());
    verdict("4. lines with a saved voice speak while another line's voice is still being read", before_voice == [true; 2]);

    // The time for prompts changes when a line speaks, not what.
    let mut waits = Vec::new();
    for time in [Duration::ZERO, PROMPT_TIME, Duration::MAX] {
        let (mut ids, mut made) = (vec![(all.admit(&mut batch, 0)?, 0)], BTreeMap::new());
        step(&mut batch, &mut made, &mut ids)?;
        ids.push((whole(&mut batch, 2)?, 2));
        let mut steps = 0;
        while !ids.is_empty() {
            step_for(&mut batch, &mut made, &mut ids, time)?;
            steps += usize::from(!made.contains_key(&2));
        }
        waits.push((steps, all.agrees(0, &made[&0]) && all.agrees(2, &made[&2])));
    }
    verdict(&format!("4. no time, the usual and all the time for prompts give the same bytes; steps a line waits: {waits:?}"),
        waits.iter().all(|w| w.1) && waits[0].0 > waits[1].0 && waits[1].0 > waits[2].0 && waits[2].0 <= 1);

    // The mark of a drawn frame must not stay when the line goes on.
    let id = batch.admit(&marked.0, &after(&marked.0, &[]), one_row.2, 5)?;
    let first = batch.step(PROMPT_TIME)?;
    let state = batch.snapshot(id)?;
    batch.drop_line(id);
    verdict("1. a state kept right after a draw goes on as alone, frame and state", first == [(id, StepOut::Frame(marked.1))] && state.same_state(&marked.2));

    // Lines whose numbers stop being finite, one or two in every step, in the middle of a pass.
    for (healthy, bad) in [(11, 1), (10, 2)] {
        for (what, state, prompt) in [("a frame", &bad_speech, after(&bad_speech, &[])), ("a prompt", &bad_voice, all.lines[0].prompt.clone())] {
            let lines = &twelve[..healthy];
            let (mut ids, mut made) = (Vec::new(), BTreeMap::new());
            for &i in lines { ids.push((all.admit(&mut batch, i)?, i)) }
            let (mut ended, mut entered) = (0, 0);
            while !ids.is_empty() {
                while batch.free_slots() > 0 && entered - ended < bad {
                    ids.push((batch.admit(state, &prompt, SamplerParams::with_seed(entered as u64), 9)?, 1000 + entered));
                    entered += 1;
                }
                step(&mut batch, &mut made, &mut ids)?;
                ended = made.range(1000..).filter(|m| m.1.last == Some(StepOut::Fault)).count();
                if !ids.iter().any(|x| x.1 < 1000) { break }
            }
            batch.speaking().into_iter().for_each(|id| { batch.drop_line(id); });
            let wrong: Vec<_> = lines.iter().filter(|&&i| !all.agrees(i, &made[&i])).collect();
            let frames = if what == "a frame" { 1 } else { 0 };
            let as_told = made.range(1000..).all(|(_, m)| m.last.is_none() || (m.last == Some(StepOut::Fault) && m.frames.len() == frames));
            verdict(&format!("4. {ended} lines that are not finite within {what}, {bad} at a time, end with a fault and change no byte of {healthy} others; wrong: {wrong:?}"), ended >= 10 && as_told && wrong.is_empty());
        }
    }

    // 4a. More lines than slots, a drop in the middle, an old name.
    let mut ids: Vec<(LineId, usize)> = Vec::new();
    for i in 0..MAX_LINES { ids.push((all.admit(&mut batch, i)?, i)) }
    let refused = all.admit(&mut batch, 0);
    verdict(&format!("4. a line more than slots is refused: {refused:?}"), matches!(refused, Err(BatchError::Capacity(_))) && batch.free_slots() == 0);
    let mut made = BTreeMap::new();
    for _ in 0..10 { step(&mut batch, &mut made, &mut ids)? }
    let dropped = ids.iter().find(|x| x.1 == 4).ok_or("line 4 is too short for this check")?.0;
    let gone = batch.drop_line(dropped) && !batch.drop_line(dropped) && matches!(batch.snapshot(dropped), Err(BatchError::Caller(_)));
    ids.retain(|x| x.0 != dropped);
    // Its slot goes to another line, which joins in the middle.
    ids.push((all.admit(&mut batch, 0)?, 100));
    while !ids.is_empty() { step(&mut batch, &mut made, &mut ids)? }
    let rest = (0..MAX_LINES).filter(|&i| i != 4).all(|i| all.agrees(i, &made[&i]));
    verdict("4. a line dropped in the middle leaves, its name is dead and the others go on unchanged", gone && rest && made[&4].last.is_none());
    verdict("3. a line that joins in the middle, in a used slot, gives its bytes", all.agrees(0, &made[&100]));

    // 4b. Limits.
    let cut = |i: usize| made[&i].frames.len() == all.lines[i].limit && made[&i].last == Some(StepOut::Cut);
    verdict("4. lines stop at their limits of 1 and 33 frames", cut(3) && (cut(5) || all.lines[5].last == StepOut::End));
    let l = &all.lines[0];
    let voice = &all.voices[l.voice];
    let other = &all.voices[(l.voice + 1) % 2];
    let token = after(voice, &[[-1; 11]]);
    let refused = [
        batch.admit(voice, &l.prompt, l.params, 0), batch.admit(voice, &l.prompt, l.params, max_seq),
        batch.admit(voice, &l.prompt, SamplerParams { temperature: f64::NAN, ..l.params }, 10), batch.admit(voice, &token, l.params, 10),
        batch.admit(other, &l.prompt, l.params, 10), batch.admit(voice, &Prompt { rows: l.prompt.rows.clone(), reference_rows: max_seq }, l.params, 10),
    ].map(|x| matches!(x, Err(BatchError::Caller(_))));
    verdict(&format!("4. no frames, too many frames, bad settings, a bad token, another line's voice and a bad prompt are refused and take no slot: {refused:?}"), refused == [true; 6] && batch.free_slots() == MAX_LINES);
    match &at_end {
        Some(state) => {
            let other = all.admit(&mut batch, 1)?;
            let id = batch.admit(state, &after(state, &[]), all.lines[7].params, 10)?;
            let step = batch.step(PROMPT_TIME)?;
            let good = step.iter().filter(|s| s.0 == id).map(|s| s.1).collect::<Vec<_>>() == [StepOut::End];
            // The other one's prompt may take more steps, because this line was ready to speak.
            let mut next = step;
            while next.iter().all(|s| s.0 != other) { next = batch.step(PROMPT_TIME)? }
            let went_on = next.contains(&(other, StepOut::Frame(all.lines[1].frames[0])));
            batch.drop_line(other);
            verdict("4. a line whose first draw is the end makes no frame", good && went_on && batch.free_slots() == MAX_LINES);
        }
        None => verdict("4. a line whose first draw is the end: line 7 did not end by itself, so there is no such line", false),
    }

    // A prompt of one row between two long ones, all in one pass.
    let (mut ids, mut made) = (vec![(all.admit(&mut batch, 0)?, 0)], BTreeMap::new());
    ids.push((batch.admit(one_row.0, &after(one_row.0, &one_row.1), one_row.2, 8)?, 100));
    ids.push((all.admit(&mut batch, 1)?, 1));
    while !ids.is_empty() { step(&mut batch, &mut made, &mut ids)? }
    verdict(
        "1. a prompt of one row gives its bytes beside two long prompts, and they give theirs",
        !one_row.3.is_empty() && made[&100].frames == one_row.3 && all.agrees(0, &made[&0]) && all.agrees(1, &made[&1]),
    );

    // Lines that read their whole prompt, voice and all, together with lines of a saved voice.
    let (mut ids, mut made) = (Vec::new(), BTreeMap::new());
    for i in [0, 1, 2, 4, 6, 11] {
        let l = &all.lines[i];
        ids.push((if i % 3 == 1 { all.admit(&mut batch, i)? } else { batch.admit_prompt(&l.prompt, l.params, l.limit)? }, i));
    }
    let order: Vec<_> = ids.iter().map(|x| x.1).collect();
    while !ids.is_empty() { step(&mut batch, &mut made, &mut ids)? }
    let wrong: Vec<_> = order.into_iter().filter(|i| !all.agrees(*i, &made[i])).collect();
    verdict(&format!("1. lines that read their whole prompt give the bytes of those with a saved voice; wrong: {wrong:?}"), wrong.is_empty());

    // Voices read together, more of them than free slots, beside two lines that speak.
    let (mut ids, mut made) = (vec![(all.admit(&mut batch, 0)?, 0), (all.admit(&mut batch, 1)?, 1)], BTreeMap::new());
    for _ in 0..3 { step(&mut batch, &mut made, &mut ids)? }
    let prompts: Vec<&Prompt> = all.lines.iter().map(|l| &l.prompt).collect();
    let voices = batch.read_voices(&prompts)?;
    let none = batch.read_voices(&[&after(&bad_voice, &[]), &Prompt { rows: vec![], reference_rows: 0 }]);
    let free = batch.free_slots();
    while !ids.is_empty() { step(&mut batch, &mut made, &mut ids)? }
    let same = all.lines.iter().zip(&voices).all(|(l, v)| all.voices[l.voice].same_state(v));
    let distinct = voices.iter().map(Arc::as_ptr).collect::<BTreeSet<_>>().len();
    verdict(
        &format!("1. {distinct} voices read together for {} prompts are those of the one-line engine, and two lines that speak go on unchanged", prompts.len()),
        same && distinct == all.voices.len() && matches!(none, Err(BatchError::Caller(_))) && free == MAX_LINES - 2 && all.agrees(0, &made[&0]) && all.agrees(1, &made[&1]),
    );

    // Voices read over many steps beside two lines that speak; one is given up half read, and a line takes its slot.
    let (mut ids, mut made) = (vec![(all.admit(&mut batch, 0)?, 0), (all.admit(&mut batch, 1)?, 1)], BTreeMap::new());
    step(&mut batch, &mut made, &mut ids)?;
    // The oldest is in the first pass.
    let given_up = batch.admit_voice(&all.lines[twelve[4]].prompt)?;
    let mut reading: Vec<(LineId, usize)> = Vec::new();
    for i in [2, twelve[0], twelve[1], twelve[2], long[0], twelve[3]] { reading.push((batch.admit_voice(&all.lines[i].prompt)?, i)) }
    // Not begun, and half read below: neither has a state to give.
    let last = reading.last().unwrap().0;
    let refused = |batch: &mut Drama3Batch, id| matches!(batch.snapshot(id), Err(BatchError::Caller(_)));
    let (mut steps, mut every, mut wrong, mut done) = (0, true, Vec::new(), 0);
    while !reading.is_empty() {
        if steps == 2 {
            every &= refused(&mut batch, given_up) && refused(&mut batch, last) && batch.drop_line(given_up);
            ids.push((all.admit(&mut batch, 4)?, 4));
        }
        let mut frames = 0;
        for (id, out) in batch.step(PROMPT_TIME)? {
            if let Some(at) = reading.iter().position(|x| x.0 == id) {
                let i = reading.remove(at).1;
                done += 1;
                if out != StepOut::VoiceRead || !batch.snapshot(id)?.same_state(&all.voices[all.lines[i].voice]) { wrong.push(i) }
                every &= batch.drop_line(id);
                continue;
            }
            let i = ids.iter().find(|x| x.0 == id).ok_or("a step returned a line that had left")?.1;
            match out {
                StepOut::Frame(f) => { frames += usize::from(i < 2); made.entry(i).or_insert_with(Made::default).frames.push(f) }
                end => { made.entry(i).or_default().last = Some(end); ids.retain(|x| x.0 != id) }
            }
        }
        // As long as both speak.
        every &= frames == 2 || made[&0].last.is_some() || made[&1].last.is_some();
        steps += 1;
    }
    while !ids.is_empty() { step(&mut batch, &mut made, &mut ids)? }
    wrong.extend([0, 1, 4].into_iter().filter(|i| !all.agrees(*i, &made[i])));
    verdict(&format!("1. {done} voices read over {steps} steps are those of the one-line engine, and the lines beside them go on; wrong: {wrong:?}"),
        every && done == 6 && steps > 6 && wrong.is_empty() && batch.free_slots() == MAX_LINES);

    // A voice is read in a bounded number of steps beside a steady flow of texts, also with no time for prompts, and
    // the line that speaks is not to wait longer than a frame lasts, by the estimate.
    let layers = batch.cfg().linear_layers.len();
    // One line speaks all the time, so that there is never a step for prompts alone.
    let long_line = (0..all.lines.len()).max_by_key(|&i| all.lines[i].frames.len()).unwrap();
    for (i, time) in [(2, Duration::ZERO), (2, PROMPT_TIME), (long[0], PROMPT_TIME)] {
        let voice = batch.admit_voice(&all.lines[i].prompt)?;
        let passes = all.lines[i].prompt.reference_rows.div_ceil(1024);
        let (mut flow, mut next, mut steps, mut read, mut wrong, mut longest) = (HashMap::new(), 0, 0, false, BTreeSet::new(), 0);
        while !read && steps < 4 * layers * passes {
            while batch.free_slots() > 0 {
                let i = if next == 0 { long_line } else { next % all.lines.len() };
                let l = &all.lines[i];
                flow.insert(batch.admit(&all.voices[l.voice], &l.prompt, l.params, if next == 0 { l.limit } else { l.limit.min(3) })?, (i, 0));
                next += 1;
            }
            for (id, out) in batch.step(time)? {
                match out {
                    StepOut::VoiceRead => read = id == voice,
                    StepOut::Frame(f) => {
                        let (i, n) = flow.get_mut(&id).ok_or("a step returned a line that had left")?;
                        if all.lines[*i].frames.get(*n) != Some(&f) { wrong.insert(*i); }
                        *n += 1;
                    }
                    _ => {}
                }
            }
            longest = longest.max(batch.planned());
            steps += 1;
        }
        let same = read && batch.snapshot(voice)?.same_state(&all.voices[all.lines[i].voice]);
        batch.speaking().into_iter().for_each(|id| { batch.drop_line(id); });
        verdict(
            &format!("4. a voice of {} rows is read in {steps} steps beside {next} texts that keep coming, with {time:?} for prompts, planned at most {longest} us in a step; the same voice: {same}; wrong lines: {wrong:?}", all.lines[i].prompt.reference_rows),
            same && wrong.is_empty() && steps <= 2 * (layers + 2) * passes && longest > 0 && longest < 46_000,
        );
    }

    // New lines that keep their voice, read together with their text beside two lines that speak.
    let (mut ids, mut made) = (vec![(all.admit(&mut batch, 0)?, 0), (all.admit(&mut batch, 1)?, 1)], BTreeMap::new());
    step(&mut batch, &mut made, &mut ids)?;
    let new = [2, twelve[0], twelve[1], 4, long[0], long[1]];
    for i in new { let l = &all.lines[i]; ids.push((batch.admit_new_voice(&l.prompt, l.params, l.limit)?, i)) }
    let (mut kept, mut wrong) = (Vec::new(), Vec::new());
    while !ids.is_empty() {
        for (id, out) in batch.step(PROMPT_TIME)? {
            let i = ids.iter().find(|x| x.0 == id).ok_or("a step returned a line that had left")?.1;
            match out {
                StepOut::VoiceRead => {
                    kept.push(i);
                    let voice = batch.take_voice(id).ok_or("no voice")?;
                    // `voices` were read alone in their slots.
                    if !voice.same_state(&all.voices[all.lines[i].voice]) || !voice.same_bytes(&voices[i]) || batch.take_voice(id).is_some() { wrong.push(i) }
                }
                StepOut::Frame(f) => made.entry(i).or_insert_with(Made::default).frames.push(f),
                end => { made.entry(i).or_default().last = Some(end); ids.retain(|x| x.0 != id) }
            }
        }
    }
    wrong.extend([0, 1].iter().chain(&new).copied().filter(|i| !all.agrees(*i, &made[i])));
    kept.sort_unstable();
    let mut expected = new.to_vec();
    expected.sort_unstable();
    verdict(&format!("1. {} new lines keep the voices of the one-line engine and give their own bytes, beside two others; wrong: {wrong:?}", kept.len()), kept == expected && wrong.is_empty());

    // A new line dropped while its voice is half read, and one whose voice is read and whose text is not; another line
    // takes the slot at once, while the pass goes on for a second new line.
    // Another one speaks all the time, or both would be read in one step.
    let speaker = (0..MAX_LINES).filter(|i| ![2, 4, twelve[1]].contains(i)).max_by_key(|&i| all.lines[i].frames.len()).unwrap();
    let (mut good, mut wrong) = (all.lines[speaker].frames.len() > layers + 2, Vec::new());
    for parts in [3, layers + 1] {
        let (mut ids, mut made) = (vec![(all.admit(&mut batch, speaker)?, speaker)], BTreeMap::new());
        while !made.contains_key(&speaker) { step(&mut batch, &mut made, &mut ids)? }
        let given_up = { let l = &all.lines[2]; batch.admit_new_voice(&l.prompt, l.params, l.limit)? };
        let stays = { let l = &all.lines[twelve[1]]; batch.admit_new_voice(&l.prompt, l.params, l.limit)? };
        for _ in 0..parts { step_for(&mut batch, &mut made, &mut ids, Duration::ZERO)? }
        good &= matches!(batch.snapshot(given_up), Err(BatchError::Caller(_))) && batch.drop_line(given_up);
        ids.push((stays, twelve[1]));
        ids.push((all.admit(&mut batch, 4)?, 4));
        let mut kept = Vec::new();
        while !ids.is_empty() { step_keeping(&mut batch, &mut made, &mut ids, PROMPT_TIME, &mut kept)? }
        good &= kept.len() == 1 && kept[0].0 == twelve[1] && kept[0].1.same_bytes(&voices[twelve[1]]) && batch.free_slots() == MAX_LINES;
        wrong.extend([speaker, 4, twelve[1]].into_iter().filter(|i| !all.agrees(*i, &made[i])));
    }
    verdict(&format!("3. a new line dropped half read leaves nothing to the line that takes its slot, nor to the one read with it; wrong: {wrong:?}"), good && wrong.is_empty());

    // The voice of a new line that is held waits where it is: before its pass, in the layers, in the towers. Meanwhile a line
    // with a saved voice speaks, and one that reads a voice and is not held.
    let (mut good, mut wrong) = (all.lines[long_line].frames.len() > layers + 20 && long_line != 2, BTreeSet::new());
    for parts in [0, 3, layers + 1] {
        let (mut ids, mut made) = (vec![(all.admit(&mut batch, long_line)?, long_line)], BTreeMap::new());
        while !made.contains_key(&long_line) { step(&mut batch, &mut made, &mut ids)? }
        let rests = { let l = &all.lines[2]; batch.admit_new_voice(&l.prompt, l.params, l.limit)? };
        ids.push((rests, 2));
        let mut kept = Vec::new();
        for _ in 0..parts { step_keeping(&mut batch, &mut made, &mut ids, Duration::ZERO, &mut kept)? }
        batch.hold_voice(rests, true);
        for _ in 0..6 {
            step_keeping(&mut batch, &mut made, &mut ids, PROMPT_TIME, &mut kept)?;
            good &= batch.planned() == 0;
        }
        for i in [0, twelve[1]].into_iter().filter(|&i| i != long_line) {
            let l = &all.lines[i];
            ids.push((if i == 0 { all.admit(&mut batch, 0)? } else { batch.admit_new_voice(&l.prompt, l.params, l.limit)? }, i));
            while !made.contains_key(&i) { step_keeping(&mut batch, &mut made, &mut ids, PROMPT_TIME, &mut kept)? }
        }
        // The voice beside it was read in a pass of its own.
        good &= !made.contains_key(&2) && !kept.iter().any(|k| k.0 == 2);
        batch.hold_voice(rests, false);
        while !ids.is_empty() { step_keeping(&mut batch, &mut made, &mut ids, PROMPT_TIME, &mut kept)? }
        good &= kept.iter().all(|(i, v)| v.same_bytes(&voices[*i])) && [2, twelve[1]].iter().all(|i| kept.iter().filter(|k| k.0 == *i).count() == 1) && batch.free_slots() == MAX_LINES;
        wrong.extend(made.keys().filter(|&&i| !all.agrees(i, &made[&i])).copied());
    }
    verdict(&format!("3. the voice of a new line that is held is not read, wherever its pass is, and then has its own bytes, as the line and those beside it; wrong: {wrong:?}"), good && wrong.is_empty());

    // New lines of one voice read it once in their pass, beside lines with other voices. The first of them, which
    // the voice is read for, or a later one is dropped in the middle, and another line takes the slot at once.
    let common = all.lines[2].voice;
    let family: Vec<usize> = (0..MAX_LINES).filter(|&i| all.lines[i].voice == common && all.lines[i].limit > 1).take(4).collect();
    // It speaks until the last part, so that there is one part in a step.
    let speaker = (0..MAX_LINES).filter(|i| !family.contains(i)).max_by_key(|&i| all.lines[i].frames.len()).unwrap();
    let (mut good, mut wrong) = (family.len() == 4 && all.lines[speaker].frames.len() > layers + 10, BTreeSet::new());
    for parts in [3, layers - 1, layers + 1, layers + 4] {
        for gone in [0, 1] {
            let (mut ids, mut made) = (vec![(all.admit(&mut batch, speaker)?, speaker)], BTreeMap::new());
            while !made.contains_key(&speaker) { step(&mut batch, &mut made, &mut ids)? }
            for i in [family[0], twelve[0], family[1], family[2], twelve[1], family[3]] {
                let l = &all.lines[i];
                ids.push((batch.admit_new_voice(&l.prompt, l.params, l.limit)?, i));
            }
            let mut kept = Vec::new();
            for _ in 0..parts { step_keeping(&mut batch, &mut made, &mut ids, Duration::ZERO, &mut kept)? }
            let dropped = ids.iter().find(|x| x.1 == family[gone]).ok_or("the line has left")?.0;
            good &= kept.is_empty() && matches!(batch.snapshot(dropped), Err(BatchError::Caller(_))) && batch.drop_line(dropped);
            ids.retain(|x| x.0 != dropped);
            ids.push((all.admit(&mut batch, twelve[3])?, twelve[3]));
            while !ids.is_empty() { step_keeping(&mut batch, &mut made, &mut ids, PROMPT_TIME, &mut kept)? }
            good &= kept.len() == 5 && kept.iter().all(|(i, v)| v.same_bytes(&voices[*i])) && batch.free_slots() == MAX_LINES;
            let shared: Vec<_> = kept.iter().filter(|(i, _)| family.contains(i)).map(|(_, v)| v).collect();
            good &= shared.len() == 3 && shared.windows(2).all(|v| Arc::ptr_eq(v[0], v[1]));
            let stay = family.iter().copied().filter(|&i| i != family[gone]).chain([twelve[0], twelve[1], twelve[3], speaker]);
            wrong.extend(stay.filter(|i| !all.agrees(*i, &made[i])));
        }
    }
    verdict(&format!("1. lines {family:?} read their common voice once and give their own bytes, also when one of them is dropped in the middle; wrong: {wrong:?}"), good && wrong.is_empty());

    // The text of one of them is not finite, and the pass ends in the step that finds it: that line ends without the
    // voice, also if it is the one that the voice is read for, and the others have the voice and their own bytes. The
    // same if only the first draw finds it, in the tower's row 0 of a line that shares the voice, or in the first row of
    // the text of the line that it is read for. The towers come in the order of `admit_new_voice`, voices first.
    let text = all.lines[family[0]].prompt.reference_rows;
    for (what, cases) in [
        ("text", [(3, 0, None), (3, 1, None), (layers + 1, 0, None), (layers + 1, 1, None)].as_slice()),
        ("first draw", &[(layers + 2, 1, Some(0)), (layers + 3, 0, Some(text))]),
    ] {
        let (mut good, mut wrong) = (true, BTreeSet::new());
        for &(parts, bad, tower) in cases {
            let (mut ids, mut made) = (vec![(all.admit(&mut batch, speaker)?, speaker)], BTreeMap::new());
            while !made.contains_key(&speaker) { step(&mut batch, &mut made, &mut ids)? }
            for i in [family[0], twelve[0], family[1], family[2]] {
                let l = &all.lines[i];
                ids.push((batch.admit_new_voice(&l.prompt, l.params, l.limit)?, i));
            }
            let mut kept = Vec::new();
            for _ in 0..parts { step_keeping(&mut batch, &mut made, &mut ids, Duration::ZERO, &mut kept)? }
            let spoiled = ids.iter().find(|x| x.1 == family[bad]).ok_or("the line has left")?.0;
            good &= kept.is_empty();
            match tower {
                Some(row) => batch.spoil_tower(spoiled, row),
                None => good &= batch.spoil_text(spoiled),
            }
            step_keeping(&mut batch, &mut made, &mut ids, Duration::from_secs(60), &mut kept)?;
            good &= made[&family[bad]].last == Some(StepOut::Fault) && made[&family[bad]].frames.is_empty();
            let stay: Vec<usize> = [family[0], twelve[0], family[1], family[2]].into_iter().filter(|&i| i != family[bad]).collect();
            good &= kept.iter().map(|k| k.0).collect::<BTreeSet<_>>() == stay.iter().copied().collect();
            good &= kept.len() == 3 && kept.iter().all(|(i, v)| v.same_bytes(&voices[*i]));
            while !ids.is_empty() { step_keeping(&mut batch, &mut made, &mut ids, PROMPT_TIME, &mut kept)? }
            good &= kept.len() == 3 && batch.free_slots() == MAX_LINES;
            wrong.extend(stay.into_iter().chain([speaker]).filter(|i| !all.agrees(*i, &made[i])));
        }
        verdict(&format!("4. a new line whose {what} is not finite ends without the voice, and the lines that share it have it; wrong: {wrong:?}"), good && wrong.is_empty());
    }

    // Beside a line that speaks, a voice of `FULL_ROWS` rows leaves no room for its text, which is then read in a later pass,
    // as it is when the memory for the voice is missing. The voice waits for the first draw all the same.
    let full = {
        let own = &all.lines[0].prompt;
        with_clip(own, first_code, |clip| clip.iter().cycle().take(clip.len() + FULL_ROWS - own.reference_rows).copied().collect())
    };
    let alone = batch.voice_alone(&full)?;
    let mut good = true;
    for bad in [false, true] {
        let (mut ids, mut made, mut kept) = (vec![(all.admit(&mut batch, speaker)?, speaker)], BTreeMap::new(), Vec::new());
        while !made.contains_key(&speaker) { step(&mut batch, &mut made, &mut ids)? }
        let new = batch.admit_new_voice(&full, SamplerParams::with_seed(90), 5)?;
        ids.push((new, 1000));
        step_keeping(&mut batch, &mut made, &mut ids, Duration::ZERO, &mut kept)?;
        // There is no state to give until the pass is over.
        until_state(&mut (&mut batch, &mut made, &mut ids, &mut kept), |c| c.0.snapshot(new).map(drop), |c| {
            step_keeping(c.0, c.1, c.2, Duration::ZERO, c.3)?;
            Ok(c.1.contains_key(&1000))
        })?;
        good &= !made.contains_key(&1000) && kept.is_empty();
        if bad { batch.spoil_tower(new, 0) }
        while !ids.is_empty() { step_keeping(&mut batch, &mut made, &mut ids, PROMPT_TIME, &mut kept)? }
        let line = &made[&1000];
        good &= if bad { line.last == Some(StepOut::Fault) && line.frames.is_empty() && kept.is_empty() } else {
            !line.frames.is_empty() && kept.len() == 1 && kept[0].1.same_state(&alone)
        };
        good &= all.agrees(speaker, &made[&speaker]) && batch.free_slots() == MAX_LINES;
    }
    verdict("4. a new line whose text is read after its voice gives the voice with its first frame, and none if the first draw is not finite", good);

    // Twelve new lines with two voices, and nobody speaks: one step reads everything.
    let (mut ids, mut made, mut kept) = (Vec::new(), BTreeMap::new(), Vec::new());
    for i in 0..MAX_LINES { let l = &all.lines[i]; ids.push((batch.admit_new_voice(&l.prompt, l.params, l.limit)?, i)) }
    step_keeping(&mut batch, &mut made, &mut ids, PROMPT_TIME, &mut kept)?;
    let at_once = made.len();
    while !ids.is_empty() { step_keeping(&mut batch, &mut made, &mut ids, PROMPT_TIME, &mut kept)? }
    let wrong: Vec<_> = (0..MAX_LINES).filter(|i| !all.agrees(*i, &made[i])).collect();
    let copies = kept.iter().map(|(_, v)| Arc::as_ptr(v)).collect::<BTreeSet<_>>().len();
    verdict(&format!("1. twelve new lines with {copies} voices speak after one step, {at_once} of them, with their own bytes; wrong: {wrong:?}"),
        at_once == MAX_LINES && kept.len() == MAX_LINES && copies == 2 && kept.iter().all(|(i, v)| v.same_bytes(&voices[*i])) && wrong.is_empty());

    // A text of one row after its voice: the state after the first frame is that of the one-line engine.
    let l = &all.lines[0];
    let short = Prompt { rows: l.prompt.rows[..l.prompt.reference_rows + 1].to_vec(), reference_rows: l.prompt.reference_rows };
    let (f, alone) = batch.first_frame_alone(&short, &l.params)?;
    let id = batch.admit_new_voice(&short, l.params, 5)?;
    let first = batch.step(PROMPT_TIME)?;
    let voice = batch.take_voice(id).ok_or("no voice")?;
    let state = batch.snapshot(id)?;
    batch.drop_line(id);
    verdict("1. a text of one row in the pass of its voice gives the state of the one-line engine",
        first == [(id, StepOut::VoiceRead), (id, StepOut::Frame(f))] && voice.same_state(&all.voices[l.voice]) && state.same_state(&alone));

    // A line that stops being finite while its voice and text are read ends once, and gives no voice.
    let (mut ids, mut made) = (vec![(all.admit(&mut batch, 0)?, 0)], BTreeMap::new());
    step(&mut batch, &mut made, &mut ids)?;
    let bad = { let l = &all.lines[4]; batch.admit_new_voice(&l.prompt, l.params, l.limit)? };
    ids.push((whole(&mut batch, 2)?, 2));
    ids.push((bad, 1000));
    step_for(&mut batch, &mut made, &mut ids, Duration::ZERO)?;
    batch.spoil(bad);
    while !ids.is_empty() { step(&mut batch, &mut made, &mut ids)? }
    verdict("4. a new line that is not finite in its voice and text ends once and changes no other",
        made[&1000].last == Some(StepOut::Fault) && made[&1000].frames.is_empty() && all.agrees(0, &made[&0]) && all.agrees(2, &made[&2]) && batch.free_slots() == MAX_LINES);

    // 3. Few slots, many lines: every slot is used again and again, by lines of every length.
    let old = all.admit(&mut batch, 0)?;
    let mut small = Drama3Batch::new(batch.into_runner(), 3)?;
    let mut names = BTreeSet::from([format!("{old:?}")]);
    let queue: Vec<usize> = (0..2 * MAX_LINES).map(|k| k * 7 % MAX_LINES).collect();
    let (mut ids, mut made, mut next, mut steps) = (Vec::new(), BTreeMap::new(), 0, 0);
    while next < queue.len() || !ids.is_empty() {
        // One line a step at most, so that they also start apart.
        if next < queue.len() && small.free_slots() > 0 {
            ids.push((all.admit(&mut small, queue[next])?, next));
            names.insert(format!("{:?}", ids.last().unwrap().0));
            next += 1;
        }
        step(&mut small, &mut made, &mut ids)?;
        steps += 1;
    }
    let wrong: Vec<_> = queue.iter().enumerate().filter(|(k, &i)| !all.agrees(i, &made[k])).collect();
    verdict(&format!("3. {} lines through 3 slots in {steps} steps give the bytes of each alone; wrong (turn, line): {wrong:?}", queue.len()), wrong.is_empty());

    verdict("4. a new batch gives no name of the old one again, and does not know it", names.len() == queue.len() + 1 && !small.drop_line(old));

    write(Path::new(out), json!({"engine": engine_with(joined.then_some(JoinedPrompts::NAME)), "lines": table, "failed": failed}).to_string().as_bytes())?;
    if !failed.is_empty() {
        return Err(failed.join("; "));
    }
    // Line 3 is always one of them: the check cuts it after its first frame.
    let absent: Vec<usize> = (0..given).filter(|&i| all.lines[i].states.is_empty()).collect();
    left_out.extend(without_state(&absent, STATE_AT));
    println!("{}", last_line(&by_way_of(format!("{given} lines alone and together"), joined.then_some("joined prompt products")), &left_out));
    Ok(())
}

/// `drama3-batch-bench --model-dir DIR --request LINES.json --out FILE [--codec-dir DIR]`: time of a step with
/// 1, 2, 4, 8 and 12 lines, 64 steps each, and of a frame of the one-line engine beside them. With a codec
/// also the whole list of lines, from text to WAV bytes. Every line needs a clip. Hold the GPU alone.
pub fn run_bench(model_dir: &str, request: &str, out: &str, max_seq: usize, codec_dir: Option<&str>, joined: bool) -> Result<(), String> {
    let requests = read_json::<Vec<Request>>(Path::new(request))?;
    clear_output(Path::new(out), &[inputs_of(model_dir, request, &requests), codec_dir.iter().map(PathBuf::from).collect()].concat())?;
    if requests.is_empty() {
        return Err(format!("{request}: no requests"));
    }
    if let Some(i) = requests.iter().position(|r| !r.has_clip()) {
        return Err(format!("line {i} has no clip; every line needs one"));
    }
    const STEPS: usize = 64;
    let codec_file = codec_dir.map(CodecFile::open).transpose()?;
    let mut runner = load(model_dir, max_seq, joined)?;
    let mut codec = codec_file.clone().map(Codec::of).transpose()?;
    let t = Instant::now();
    let (voices, lines) = read_lines(&mut runner, model_dir, request)?;
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let median = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    let voices_ms = ms(t);
    let t = Instant::now();
    load_tokenizer(model_dir)?;
    let tokenizer_ms = ms(t);
    runner.resume(&voices[lines[0].0], &lines[0].1)?;
    let mut alone = Vec::new();
    for i in 0..STEPS {
        let t = Instant::now();
        let f = runner.sample(&SamplerParams::with_seed(1), i as u32, None)?.frame;
        runner.advance(&[f])?;
        alone.push(ms(t));
    }
    let alone = median(alone);
    let t = Instant::now();
    let mut batch = Drama3Batch::new(runner, MAX_LINES)?;
    let open_ms = ms(t);
    println!("one-line engine: {alone:.2} ms per frame; {} voices read in {voices_ms:.0} ms, about {tokenizer_ms:.0} of it for the tokenizer; batch opened in {open_ms:.0} ms", voices.len());
    for together in [false, true] {
        let distinct: Vec<&Prompt> = (0..voices.len()).map(|v| &lines.iter().find(|l| l.0 == v).unwrap().1).collect();
        let t = Instant::now();
        if together { batch.read_voices(&distinct)?; } else { for p in &distinct { batch.voice_alone(p)?; } }
        println!("voices of {:?} rows, {}: {:.0} ms", distinct.iter().map(|p| p.reference_rows).collect::<Vec<_>>(), if together { "together" } else { "one after another" }, ms(t));
    }
    let mut by_lines = serde_json::Map::new();
    for n in [1, 2, 4, 8, 12] {
        let (mut seed, mut admits, mut steps, mut made_steps) = (0, Vec::new(), Vec::new(), 0);
        while steps.len() < STEPS {
            if made_steps == 100 * STEPS {
                return Err(format!("{n} lines: only {} of {made_steps} steps gave a frame of every line", steps.len()));
            }
            made_steps += 1;
            // A line that ends is replaced, so that every timed step has n lines.
            while batch.speaking().len() < n {
                let t = Instant::now();
                let (voice, prompt, _) = &lines[seed % lines.len()];
                batch.admit(&voices[*voice], prompt, SamplerParams::with_seed(seed as u64), 400)?;
                admits.push(ms(t));
                seed += 1;
            }
            let t = Instant::now();
            let made = batch.step(PROMPT_TIME)?;
            // A step in which a line left did less work.
            if made.len() == n && made.iter().all(|m| matches!(m.1, StepOut::Frame(_))) {
                steps.push(ms(t));
            }
        }
        batch.speaking().into_iter().for_each(|id| { batch.drop_line(id); });
        let (step, admit) = (median(steps), median(admits));
        println!("{n:2} lines: {step:.2} ms per step, {:.2} ms per line and frame; admit {admit:.1} ms", step / n as f64);
        by_lines.insert(n.to_string(), json!({"step_ms": step, "admit_ms": admit}));
    }
    // What the lines that speak wait for while another one enters.
    let mut pauses = Vec::new();
    for (what, saved) in [("a saved voice", true), ("a whole prompt", false)] {
        for (i, (voice, prompt, _)) in lines.iter().take(4).enumerate() { batch.admit(&voices[*voice], prompt, SamplerParams::with_seed(i as u64), 400)?; }
        for _ in 0..4 { batch.step(PROMPT_TIME)?; }
        let (voice, prompt, _) = &lines[4 % lines.len()];
        let params = SamplerParams::with_seed(9);
        let new = if saved { batch.admit(&voices[*voice], prompt, params, 400)? } else { batch.admit_prompt(prompt, params, 400)? };
        let mut steps = Vec::new();
        loop {
            let t = Instant::now();
            let made = batch.step(PROMPT_TIME)?;
            steps.push((ms(t) * 10.0).round() / 10.0);
            if made.iter().any(|m| m.0 == new) { break }
        }
        batch.speaking().into_iter().for_each(|id| { batch.drop_line(id); });
        println!("a fifth line with {what} enters: {} steps to its first frame, ms: {steps:?}", steps.len());
        pauses.push(json!({"with": what, "steps_ms": steps}));
    }
    // How long lines with new voices wait for their first frame, each with a clip of its own.
    let first_code = batch.cfg().semantic_begin;
    for speaking in [0, 4] {
        for new in [1, 4, 6] {
            for (i, (voice, prompt, _)) in lines.iter().take(speaking).enumerate() { batch.admit(&voices[*voice], prompt, SamplerParams::with_seed(i as u64), 400)?; }
            if speaking > 0 { for _ in 0..4 { batch.step(PROMPT_TIME)?; } }
            let start = Instant::now();
            let mut waiting = Vec::new();
            for i in 0..new {
                let prompt = with_clip(&lines[i % lines.len()].1, first_code, |clip| { let mut c = clip.to_vec(); c.rotate_left((5 * i + 3) % clip.len()); c });
                waiting.push(batch.admit_prompt(&prompt, SamplerParams::with_seed(i as u64), 400)?);
            }
            let (mut first, mut longest) = (vec![0.0; new], 0.0f64);
            while first.contains(&0.0) {
                let t = Instant::now();
                for (id, _) in batch.step(PROMPT_TIME)? {
                    if let Some(i) = waiting.iter().position(|w| *w == id).filter(|&i| first[i] == 0.0) { first[i] = ms(start).round() }
                }
                longest = longest.max(ms(t));
            }
            batch.speaking().into_iter().for_each(|id| { batch.drop_line(id); });
            println!("{new} new voices beside {speaking} speaking lines: first frame after {first:?} ms; longest step {longest:.0} ms");
            pauses.push(json!({"new_voices": new, "speaking": speaking, "first_frame_ms": first, "longest_step_ms": longest}));
        }
    }
    let mut scenes = Vec::new();
    if let Some(codec) = codec.as_mut() {
        // Each prompt's own voice as sound. Its codes are known, so only the length of the clip matters here.
        let (first, last) = (batch.cfg().semantic_begin, batch.cfg().semantic_begin + 4096);
        let clips = lines.iter().map(|(_, p, _)| {
            let codes: Vec<_> = p.rows[..p.reference_rows].iter().filter(|r| (first..last).contains(&r[0])).map(codes_of).collect();
            codec.decode(&codes)
        }).collect::<Result<Vec<_>, _>>()?;
        codec.encode(&clips[0])?;
        let mut made = Vec::new();
        for way in [Way::Saved, Way::NewVoices, Way::ReadAgain, Way::Streamed, Way::Pieces] {
            let (report, sounds) = run_scene(&mut batch, codec, &voices, &lines, &clips, way, max_seq)?;
            scenes.push(report);
            if way == Way::ReadAgain { made = sounds }
        }
        let encoder = ClipEncoder::start_with(codec_file.as_ref().unwrap(), &ClipMode::Exact)?;
        for group in [1, 3, 6, 12] {
            let (report, sounds) = run_beside(&mut batch, codec, &encoder, &lines, &clips, group, max_seq)?;
            scenes.push(report);
            if sounds != made {
                return Err("with clips and sound beside the steps a line sounds different".into());
            }
        }
    }
    write(Path::new(out), json!({"one_line_engine_ms": alone, "voices_ms": voices_ms, "open_batch_ms": open_ms, "lines": by_lines, "entering": pauses, "scenes": scenes}).to_string().as_bytes())
}

/// How `run_scene` works through the lines.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    /// Voices are read before the clock starts; a line's sound is made when it has ended.
    Saved,
    /// No voice is known: each distinct clip is encoded once and each distinct voice read once, in the pass of its lines.
    NewVoices,
    /// Every line encodes its clip and reads its whole prompt.
    ReadAgain,
    /// Saved voices; every step's frames become sound at once, all lines in one codec call.
    Streamed,
    /// Saved voices; a line's first frame becomes sound at once, later ones in every fourth step.
    Pieces,
}

pub(crate) fn codes_of(f: &Frame) -> [u16; 10] {
    std::array::from_fn(|c| f[c + 1] as u16)
}

/// All lines from text to WAV bytes, as many at once as there are slots.
fn run_scene(
    batch: &mut Drama3Batch, codec: &mut Codec, voices: &[Snapshot], lines: &[(usize, Prompt, SamplerParams)], clips: &[Vec<f32>], way: Way, max_seq: usize,
) -> Result<(serde_json::Value, Vec<Vec<f32>>), String> {
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let mut waiting: VecDeque<_> = (0..lines.len()).collect();
    let (mut frames, mut sounds) = (vec![Vec::new(); lines.len()], vec![Vec::<f32>::new(); lines.len()]);
    let mut streams: Vec<_> = lines.iter().map(|_| codec.stream()).collect();
    let (mut ids, mut bytes, mut steps, mut parts) = (Vec::new(), 0, 0, [0.0; 3]);
    let start = Instant::now();
    let mut read: Vec<Option<Arc<Snapshot>>> = voices.iter().map(|_| None).collect();
    if way == Way::NewVoices {
        let mut known: Vec<&Vec<f32>> = Vec::new();
        for clip in clips {
            if !known.contains(&clip) {
                codec.encode(clip)?;
                known.push(clip);
            }
        }
        println!("  {} clips encoded in {:.0} ms", known.len(), ms(start));
    }
    // Frames of each line that are sound already.
    let mut sent = vec![0; lines.len()];
    while !waiting.is_empty() || !ids.is_empty() {
        let t = Instant::now();
        while batch.free_slots() > 0 {
            let Some(i) = waiting.pop_front() else { break };
            let (voice, prompt, params) = &lines[i];
            let (params, limit) = (SamplerParams { seed: i as u64, ..*params }, 2048.min(max_seq - prompt.rows.len()));
            ids.push((if way == Way::ReadAgain {
                codec.encode(&clips[i])?;
                batch.admit_prompt(prompt, params, limit)?
            } else if way != Way::NewVoices {
                batch.admit(&voices[*voice], prompt, params, limit)?
            } else if let Some(read) = &read[*voice] {
                batch.admit(read, prompt, params, limit)?
            } else {
                batch.admit_new_voice(prompt, params, limit)?
            }, i));
        }
        parts[0] += ms(t);
        let t = Instant::now();
        let made = batch.step(PROMPT_TIME)?;
        steps += 1;
        parts[1] += ms(t);
        let t = Instant::now();
        let mut ended = Vec::new();
        for (id, out) in made {
            let at = ids.iter().position(|x| x.0 == id).ok_or("a step returned a line that had left")?;
            let i = ids[at].1;
            match out {
                StepOut::Frame(f) => {
                    frames[i].push(codes_of(&f));
                }
                StepOut::VoiceRead => read[lines[i].0] = batch.take_voice(id),
                StepOut::End => {
                    ids.remove(at);
                    ended.push(i);
                }
                other => return Err(format!("line {i} did not end by itself: {other:?}")),
            }
        }
        if matches!(way, Way::Streamed | Way::Pieces) {
            let due = |i: usize| way == Way::Streamed || sent[i] == 0 || steps % 4 == 0 || ended.contains(&i);
            // A call takes the same number of frames from every line.
            let new: Vec<usize> = (0..lines.len()).map(|i| if due(i) { frames[i].len() - sent[i] } else { 0 }).collect();
            for n in new.iter().copied().filter(|&n| n > 0).collect::<BTreeSet<_>>() {
                let mut call: Vec<_> = streams.iter_mut().enumerate().filter(|(i, _)| new[*i] == n).map(|(i, st)| (st, &frames[i][sent[i]..])).collect();
                let made = codec.decode_together(&mut call)?;
                for (i, sound) in (0..lines.len()).filter(|&i| new[i] == n).zip(made) {
                    sounds[i].extend(sound);
                }
            }
            for (sent, n) in sent.iter_mut().zip(new) { *sent += n }
        }
        for i in ended {
            if !matches!(way, Way::Streamed | Way::Pieces) && !frames[i].is_empty() {
                sounds[i] = codec.decode(&frames[i])?;
            }
            bytes += wav_pcm16(&sounds[i], SAMPLE_RATE).len();
        }
        parts[2] += ms(t);
    }
    let (wall, made) = (ms(start) / 1e3, frames.iter().map(Vec::len).sum::<usize>());
    let sound = (made * FRAME_SAMPLES) as f64 / SAMPLE_RATE as f64;
    println!(
        "scene {way:?}: {:.4} s per second of speech; {wall:.2} s for {sound:.2} s, {made} frames in {steps} steps, {:.1} lines a step, {bytes} bytes; entering {:.0} ms, steps with prompts {:.0} ms, codec {:.0} ms",
        wall / sound, made as f64 / steps as f64, parts[0], parts[1], parts[2]
    );
    Ok((json!({"way": format!("{way:?}"), "wall_s": wall, "sound_s": sound, "steps": steps, "enter_ms": parts[0], "step_ms": parts[1], "codec_ms": parts[2],
        "frames": frames.iter().map(Vec::len).collect::<Vec<_>>()}), sounds))
}

/// The work of `Way::ReadAgain` with the codec beside the steps: clips are encoded on the thread of a `ClipEncoder`,
/// and the sound of a line that has ended is made on another. `group` lines or more enter at a time, as soon as
/// their clips are read.
fn run_beside(
    batch: &mut Drama3Batch, codec: &mut Codec, encoder: &ClipEncoder, lines: &[(usize, Prompt, SamplerParams)], clips: &[Vec<f32>], group: usize, max_seq: usize,
) -> Result<(serde_json::Value, Vec<Vec<f32>>), String> {
    let mut frames = vec![Vec::new(); lines.len()];
    let start = Instant::now();
    let (sent, encoded) = std::sync::mpsc::channel();
    for (i, clip) in clips.iter().enumerate() {
        let sent = sent.clone();
        encoder.encode(ClipSamples::exact(clip.clone()), move |codes| { let _ = sent.send(codes.map(|_| i)); })?;
    }
    drop(sent);
    let (ended, to_decode) = std::sync::mpsc::channel::<(usize, Vec<[u16; 10]>)>();
    let (steps, sounds, bytes) = std::thread::scope(|s| {
        let decoder = s.spawn(move || -> Result<_, String> {
            let (mut sounds, mut bytes) = (vec![Vec::new(); lines.len()], 0);
            for (i, frames) in to_decode {
                sounds[i] = codec.decode(&frames)?;
                bytes += wav_pcm16(&sounds[i], SAMPLE_RATE).len();
            }
            Ok((sounds, bytes))
        });
        let frames = &mut frames;
        let mut speak = move || -> Result<usize, String> {
            let (mut ready, mut ids, mut left, mut steps) = (VecDeque::new(), Vec::new(), lines.len(), 0);
            while left > 0 || !ids.is_empty() {
                for i in encoded.try_iter() { ready.push_back(i?) }
                while ids.is_empty() && ready.len() < group.min(left) {
                    ready.push_back(encoded.recv().map_err(|_| "a clip was not encoded")??);
                }
                if ready.len() >= group.min(left) {
                    while batch.free_slots() > 0 {
                        let Some(i) = ready.pop_front() else { break };
                        let (_, prompt, params) = &lines[i];
                        let (params, limit) = (SamplerParams { seed: i as u64, ..*params }, 2048.min(max_seq - prompt.rows.len()));
                        ids.push((batch.admit_prompt(prompt, params, limit)?, i));
                        left -= 1;
                    }
                }
                steps += 1;
                for (id, out) in batch.step(PROMPT_TIME)? {
                    let at = ids.iter().position(|x| x.0 == id).ok_or("a step returned a line that had left")?;
                    let i = ids[at].1;
                    match out {
                        StepOut::Frame(f) => frames[i].push(codes_of(&f)),
                        StepOut::End => {
                            ids.remove(at);
                            ended.send((i, frames[i].clone())).map_err(|_| "the decoder has ended")?;
                        }
                        other => return Err(format!("line {i} did not end by itself: {other:?}")),
                    }
                }
            }
            Ok(steps)
        };
        let steps = speak();
        drop(speak); // and `ended` with it, so that the decoder ends
        let (sounds, bytes) = decoder.join().map_err(|_| "the decoder panicked")??;
        Ok::<_, String>((steps?, sounds, bytes))
    })?;
    let (wall, made) = (start.elapsed().as_secs_f64(), frames.iter().map(Vec::len).sum::<usize>());
    let sound = (made * FRAME_SAMPLES) as f64 / SAMPLE_RATE as f64;
    println!("scene ReadAgain, codec beside the steps, from {group} lines on: {:.4} s per second of speech; {wall:.2} s for {sound:.2} s, {made} frames in {steps} steps, {bytes} bytes", wall / sound);
    Ok((json!({"way": format!("Beside({group})"), "wall_s": wall, "sound_s": sound, "steps": steps}), sounds))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fuego_drama3::NUM_CODEBOOKS;

    #[test]
    fn every_line_after_the_twelfth_is_compared_once_in_a_full_batch() {
        assert!(later_batches(12).is_empty());
        for given in 13..=40 {
            let batches = later_batches(given);
            let compared: Vec<usize> = batches.iter().flat_map(|b| b.0.clone()).collect();
            assert_eq!(compared, (12..given).collect::<Vec<_>>(), "{given} lines");
            for (lines, order) in batches {
                assert_eq!(order.iter().collect::<BTreeSet<_>>().len(), MAX_LINES, "{order:?}");
                assert!(order.len() == MAX_LINES && lines.iter().all(|i| order.contains(i)), "{lines:?} in {order:?}");
            }
        }
    }

    #[test]
    fn a_line_that_ends_while_it_rests_is_seen_although_it_has_all_its_frames() {
        let made = |n: usize, last| Made { frames: vec![[0; NUM_CODEBOOKS + 1]; n], last };
        assert!(no_event_since(5, &made(5, None)));
        assert!(!no_event_since(5, &made(6, None)));
        // A line of exactly five frames agrees with the one alone, so nothing else shows that its end came too early.
        let ended = made(5, Some(StepOut::End));
        assert!(same_as_alone(&ended.frames.clone(), StepOut::End, &[], &ended, &[]));
        assert!(!no_event_since(5, &ended));
    }

    #[test]
    fn a_line_rests_whichever_lines_are_short() {
        assert_eq!(two_that_speak(&[1, 130, 106, 1, 90], REST_AT), Some([1, 2]));
        assert_eq!(two_that_speak(&[3, 2, 6, 1, 90], REST_AT), Some([4, 2]), "the first lines are short");
        assert_eq!(two_that_speak(&[5, 5, 90], REST_AT), None, "one that has ended leaves no slot");
    }

    #[test]
    fn a_state_that_never_comes_is_not_waited_for() {
        let reading = || BatchError::Caller("the line's prompt is being read".into());
        // Steps until the state is there, what is said until then, the step in which the line leaves, and what comes of it.
        for (there, why, leaves, want, steps) in [
            (0, reading(), 9, None, 0), (3, reading(), 9, None, 3), (99, reading(), 2, Some("being read"), 2),
            (99, BatchError::Capacity("no memory".into()), 9, Some("no memory"), 0), (99, BatchError::Engine("lost".into()), 9, Some("lost"), 0),
        ] {
            let mut made = 0;
            let state = |made: &mut usize| if *made >= there { Ok(()) } else { Err(why.clone()) };
            let result = until_state(&mut made, state, |made| {
                *made += 1;
                assert!(*made < 50, "it goes on for ever");
                Ok(*made == leaves)
            });
            match want {
                None => assert_eq!(result, Ok(())),
                Some(want) => assert!(result.as_ref().is_err_and(|e| e.contains(want)), "{result:?}"),
            }
            assert_eq!(made, steps, "{want:?}");
        }
    }

    #[test]
    fn a_list_that_the_checks_cannot_take_is_refused_with_the_limit() {
        let size = |voice, rows| Size { voice, rows, reference_rows: 90, clip: 80 };
        // Two voices by turns, 2,400 rows.
        let good: Vec<Size> = (0..12).map(|i| size(i % 2, 200)).collect();
        // Later lines may have any voice and length, and no clip.
        let later = [&good[..], &[size(2, 900), Size { reference_rows: 0, clip: 0, ..size(0, 1) }]].concat();
        let rows = |all: usize| (0..12).map(|i| size(i % 2, if i == 0 { all - 11 * 180 } else { 180 })).collect::<Vec<_>>();
        // Line 0 is as long as the others together, with so many reference rows.
        let long = |rows, reference_rows| (0..12).map(|i| if i == 0 { Size { reference_rows, ..size(0, rows) } } else { size(i % 2, 100) }).collect::<Vec<_>>();
        let clip = |line: usize, clip| { let mut l = good.clone(); l[line].clip = clip; l };
        for lines in [good.clone(), later, rows(2049), rows(2560), clip(0, 59), clip(11, 59), long(1199, 90), long(1199, 1024)] {
            assert_eq!(lines_fit(&lines), Ok(()));
        }
        let voices = |of: fn(usize) -> usize| (0..12).map(|i| size(of(i), 200)).collect::<Vec<_>>();
        for (lines, why) in [
            (good[..11].to_vec(), "needs 12 lines; got 11"), (rows(2561), "2049 to 2560 prompt rows in the first 12 lines; got 2561"),
            (rows(2048), "got 2048"), (voices(|_| 0), "two voices in the first 12 lines; got 1"), (voices(|i| i % 3), "got 3"),
            (voices(|i| usize::from((2..6).contains(&i))), "four of the first 12 lines with the voice of line 2, without line 3; got 3"),
            (clip(0, 58), "at least 59 frames in each of the first 12 lines; line 0 has 58"), (clip(11, 0), "line 11 has 0"),
            (long(1200, 90), "at most 1199 prompt rows in line 0; got 1200"), (long(1199, 1025), "at most 1024 reference rows in line 0; got 1025"),
        ] {
            let e = lines_fit(&lines).unwrap_err();
            assert!(e.contains(why), "{e}");
        }
    }

    #[test]
    fn frames_ends_and_states_must_all_be_those_of_the_line_alone() {
        let frames = |n: i32| (0..n).map(|i| [i; NUM_CODEBOOKS + 1]).collect::<Vec<Frame>>();
        let made = |n: i32, last| Made { frames: frames(n), last };
        let (end, cut) = (StepOut::End, StepOut::Cut);
        // A line that ends by itself is still there after its last frame, one that is cut is not.
        for (n, last, states, seen) in [(40, end, &[24, 39][..], 2), (40, cut, &[24, 39], 2), (24, end, &[24], 1), (24, cut, &[24], 0), (1, cut, &[], 0), (9, end, &[], 0)] {
            let same = |m: &Made, equal: &[bool]| same_as_alone(&frames(n), last, states, m, equal);
            let (good, all) = (made(n, Some(last)), vec![true; seen]);
            assert!(same(&good, &all), "{n} {last:?}");
            for other in [None, Some(StepOut::Fault), Some(if last == end { cut } else { end })] {
                assert!(!same(&made(n, other), &all), "{n} {last:?} ended with {other:?}");
            }
            assert!(!same(&made(n - 1, Some(last)), &all) && !same(&made(n + 1, Some(last)), &all), "{n} {last:?}: a frame less or more");
            let mut code = made(n, Some(last));
            code.frames[n as usize - 1][10] += 1;
            assert!(!same(&code, &all), "{n} {last:?}: another code");
            if seen > 0 {
                assert!(!same(&good, &all[1..]), "{n} {last:?}: a state was not compared");
                assert!(!same(&good, &[&all[1..], &[false]].concat()), "{n} {last:?}: a state was different");
            }
        }
    }
}
