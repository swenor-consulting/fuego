//! Up to `MAX_LINES` lines spoken at once: one step makes one frame of every line.
//!
//! The weights are read once per step for all lines; that is where the time is won. Each line keeps its
//! own slot of state, its own settings and its own random numbers. The kernels compute a line with the
//! operations of the one-row passes in the same order, so a line gets exactly the frames and the state it
//! would get alone, whoever shares the step. `drama3-batch-check` holds that on the real weights.
//!
//! A pass works on packed rows 0..n, one per speaking line; `Pass::slots` says where each line's state is.

use super::*;
use crate::spark::{self, PASS_ROWS as ROOM, *};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// The parts of a prompt pass; a child of this module, because it runs on this module's passes.
#[path = "join.rs"]
mod join;

/// The most lines the kernels are built for.
pub const MAX_LINES: usize = spark::MAX_LINES;

/// Names one admitted line; no other line of the process ever has the same, in this batch or a later one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LineId(u64);

/// What a step gave one line. After anything but `Frame` and `VoiceRead` the line has left and its slot is free.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StepOut {
    Frame(Frame),
    /// The voice of `admit_voice` or `admit_new_voice` is read; this comes once. For the first,
    /// `Drama3Batch::snapshot` gives it, and the slot stays taken until `drop_line`. For the second,
    /// `Drama3Batch::take_voice` gives it until the next step. There it comes right before what the first draw gives,
    /// and not at all if that is a `Fault`.
    VoiceRead,
    /// The model chose the end of speech.
    End,
    /// The frame before this one was the last that `max_frames` allows. Whether the speech was finished with
    /// it is not known: nobody drew what comes next.
    Cut,
    /// The model produced numbers that are not finite for this line, at the latest in the pass over its last
    /// `Frame`, which the next step runs. The other lines are not affected.
    Fault,
}

/// Why the batch refused something. A fault of one line is no error but `StepOut::Fault`.
#[derive(Clone, Debug, PartialEq)]
pub enum BatchError {
    /// The request itself is wrong, or names a line that has left or whose prompt is being read. Nothing has
    /// changed.
    Caller(String),
    /// No free slot or not enough GPU memory at the moment. Nothing has changed; the lines go on.
    Capacity(String),
    /// The engine failed. All lines are lost, and every later call gives this error: start a new batch.
    Engine(String),
}

impl std::fmt::Display for BatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let (Self::Caller(why) | Self::Capacity(why) | Self::Engine(why)) = self;
        f.write_str(why)
    }
}

impl std::error::Error for BatchError {}

/// Where a row of a cache begins in the caches of a line. One beyond the context would be in another cache or line, or
/// behind the last.
fn cache_row(cache: usize, row: usize, max_seq: usize) -> usize {
    assert!(row < max_seq, "row {row} is beyond a context of {max_seq}");
    (cache * max_seq + row) * KV_ROW
}

impl From<BatchError> for String {
    fn from(e: BatchError) -> String {
        e.to_string()
    }
}

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct Line {
    id: LineId,
    /// Rows of the sequence, and how many of them have run.
    rows: Vec<Frame>,
    done: usize,
    /// The last row is a frame the caller has and the model has not run yet: `append` does that before anything
    /// else needs the state. `faulty`: that pass gave numbers that are not finite.
    drawn: bool,
    faulty: bool,
    /// A pass must end after this many rows, as `Drama3Runner::prefill` cuts a prompt; 0 for none.
    cut: usize,
    /// As in `Drama3Runner::sampled`, while prompt rows wait.
    sampled: Option<Frame>,
    params: SamplerParams,
    made: usize,
    /// The most frames; 0 for a voice that is only read.
    limit: usize,
    /// Whether a step has said that the voice is read.
    told: bool,
    /// Whether its voice is to be kept for `take_voice`, and the voice from when it is read until the first draw.
    keep: bool,
    voice: Option<Arc<Snapshot>>,
    /// Makes no frame until it is told to go on. Its state stays in its slot, and rows that wait still run.
    rests: bool,
    /// Its voice is read only in a pass that reads one for a line without this. Text and frames go on.
    voice_waits: bool,
}

impl Line {
    /// Whether all its rows have run.
    fn ready(&self) -> bool {
        self.done == self.rows.len()
    }

    /// Whether it makes a frame in this step.
    fn speaks(&self) -> bool {
        self.ready() && self.limit > 0 && !self.rests
    }
}

/// Rows of one waiting line in a prompt pass: `rows` new ones, from `start` of the line and row `first` of the
/// pass, and in the frame list, which also holds the row before them, from `frames`. A line can have two
/// pieces, its voice and then its text: they share the experts, but every other product is made for each.
struct Piece {
    slot: usize,
    start: usize,
    first: usize,
    frames: usize,
    rows: usize,
    /// Leading rows whose entry in the tower is there already, or that have no row before them.
    skip: usize,
    /// The line has left. Its rows stay in the shared passes, which do not mix rows; its slot is not touched.
    gone: bool,
    /// Takes the state after this voice, which the text in the same pass overwrites layer by layer.
    voice: Option<Snapshot>,
    /// Slots of other lines with the same voice, which get its state layer by layer, before their texts need it.
    sharers: Vec<usize>,
}

impl Piece {
    /// The slots of the lines that this piece is read for.
    fn lines(&self) -> Vec<usize> {
        std::iter::once(self.slot).chain(self.sharers.iter().copied()).collect()
    }
}

/// A prompt pass, which may stop after any part and go on in a later step: the parts are the backbone
/// layers, then the tower of each piece. Where it stops does not change what it computes.
/// With `towers` the towers of all pieces run in the part of the first one, which takes about so many microseconds, and
/// the other parts are empty.
struct PromptPass { pieces: Vec<Piece>, next: usize, towers: Option<usize> }

impl PromptPass {
    fn rows(&self) -> usize {
        self.pieces.iter().map(|p| p.rows).sum()
    }

    /// Rows of the pieces that share the experts. A single row runs with the packed products as it does
    /// alone; those pieces come last.
    fn shared(&self) -> Vec<usize> {
        self.pieces.iter().map(|p| p.rows).take_while(|&n| n > 1).collect()
    }

    /// About how long the next part takes, in microseconds, from times on a DGX Spark. Rows beyond the first
    /// `LAYER_ROWS` cost less, since most experts are read by then; each piece has products of its own. The copies
    /// for a shared voice are left out: 2 MB a layer for each line.
    fn cost(&self, layers: usize) -> usize {
        match self.next.checked_sub(layers) {
            None => {
                let (rows, more) = (self.rows(), self.pieces.len() - 1);
                LAYER_US + LAYER_ROW_US * rows.min(LAYER_ROWS) + LAYER_LATER_ROW_US * rows.saturating_sub(LAYER_ROWS) + LAYER_PIECE_US * more
            }
            Some(tower) if self.towers.is_some() => if tower == 0 { self.towers.unwrap() } else { 0 },
            // Nothing is done for a line that has left.
            Some(tower) if self.pieces[tower].gone => 0,
            Some(tower) => TOWER_US + TOWER_ROW_US * self.pieces[tower].rows,
        }
    }
}

/// The usual time for prompts in a step in which lines speak, for `Drama3Batch::step`. The sound of the others is
/// not to wait longer than a frame lasts, 46 ms. By the estimate a step stays within this time, or does one part
/// alone that is longer: the tower of 1024 rows, 37 ms. The slowest single layer took 1.5 times its estimate.
pub const PROMPT_TIME: Duration = Duration::from_millis(PROMPT_MS);

/// Prompt passes of one kind: the one under way, its hidden rows, frames, positions (backbone, then tower),
/// a fault flag per piece, and whether the last step left it waiting. The runner's own sequence is not touched.
struct Prompts { pass: Option<PromptPass>, waited: bool, x: DeviceBuf, frames: DeviceBuf, pos: DeviceBuf, fault: DeviceBuf }

/// Kinds of passes. Lines whose voice is known have only a few rows of text to read; they go first, and never
/// wait for a pass that reads voices. That one gets a part in every second step at least, however little time
/// there is and however many texts come, and the texts leave it the time for that.
const TEXTS: usize = 0;
const VOICES: usize = 1;

/// [qkv | z | a | b] of a linear-attention layer; the widest row of a pass.
const LINEAR_IN: usize = LINEAR_QKV + LINEAR_V + 2 * LINEAR_HEADS;
/// D3Line in drama3_kernels.cu: the settings, the step, the window, padded to 8 bytes.
const CONTROL: usize = (WINDOW_AT + RAS_WINDOW * 4).next_multiple_of(8);
/// Host input of a pass, uploaded in one piece: slots, positions, last or new frames, controls.
/// Pieces of one prompt pass: a voice and a text of every line.
const MAX_PIECES: usize = 2 * MAX_LINES;

const POS_AT: usize = MAX_LINES * 4;
const FRAMES_AT: usize = 2 * POS_AT;
const CONTROL_AT: usize = (FRAMES_AT + MAX_LINES * COLS * 4).next_multiple_of(8);
const PASS_BYTES: usize = CONTROL_AT + MAX_LINES * CONTROL;
/// Output of a pass: one fault flag per line, then the drawn frames.
const DRAWN_AT: usize = MAX_LINES * 4;
const RESULT_BYTES: usize = DRAWN_AT + MAX_LINES * COLS * 4;

/// Work buffers of a pass, sized for MAX_LINES rows. Nothing in them outlives a pass.
struct Work {
    x: DeviceBuf, normed: DeviceBuf, extra: DeviceBuf, wide: DeviceBuf, convolved: DeviceBuf, mixed: DeviceBuf, attended: DeviceBuf,
    router: DeviceBuf, gate: DeviceBuf, ids: DeviceBuf, route: DeviceBuf, perm: DeviceBuf, items: DeviceBuf, xq: DeviceBuf,
    act: DeviceBuf, actq: DeviceBuf, routed: DeviceBuf, shared: DeviceBuf, logits: DeviceBuf, mass: DeviceBuf, top2: DeviceBuf,
}

impl Work {
    fn new() -> Result<Self, String> {
        let rows = |bytes: usize| try_alloc(MAX_LINES * bytes);
        Ok(Self {
            x: rows(H * 2)?, normed: rows(H * 2)?, extra: rows(H * 2)?, wide: rows(LINEAR_IN * 2)?, convolved: rows(LINEAR_QKV * 2)?,
            mixed: rows(LINEAR_V * 2)?, attended: rows(ATTN * 2)?, router: rows(EXPERTS * 4)?, gate: rows(4)?, ids: rows(TOP_K * 4)?,
            route: rows(TOP_K * 4)?, perm: rows(TOP_K * 4)?, items: try_alloc((1 + 3 * MAX_LINES * TOP_K) * 4)?, xq: rows(H * 4)?,
            act: rows(TOP_K * EXPERT_I * 2)?, actq: rows(TOP_K * EXPERT_I * 4)?, routed: rows(TOP_K * H * 2)?, shared: rows(H * 2)?,
            logits: rows(CANDIDATES * 4)?, mass: rows(66 * 8)?, top2: rows(NUM_CODEBOOKS * 8)?,
        })
    }
}

/// For 1, 2, ... lines: `draw_pass` and `append_pass`.
struct Graphs(Vec<[CudaGraphExec; 2]>);

impl Drop for Graphs {
    fn drop(&mut self) {
        for g in self.0.iter().flatten().filter(|g| !g.is_null()) {
            unsafe { spark_cuda_graph_destroy(*g) };
        }
    }
}

pub struct Drama3Batch {
    /// Before the memory they use, so that they are dropped first.
    graphs: Graphs,
    runner: Drama3Runner,
    lines: Vec<Option<Line>>,
    /// Per slot what the runner has once, in the same layout.
    linear: DeviceBuf,
    conv: DeviceBuf,
    kv: DeviceBuf,
    hidden: DeviceBuf,
    w: Work,
    d_pass: DeviceBuf,
    d_result: DeviceBuf,
    prompts: [Prompts; 2],
    /// Voices that the last step gave.
    kept: Vec<(LineId, Arc<Snapshot>)>,
    /// What the prompts of the last step were to take beside lines that spoke, in microseconds.
    planned: usize,
    /// A step failed halfway, so the states may belong to different frames.
    broken: bool,
}

pub(super) fn clear(ptr: *mut c_void, bytes: usize) {
    let rc = unsafe { spark_cuda_memset(ptr, 0, bytes) };
    assert_eq!(rc, 0, "cudaMemset failed: {rc}");
}

/// The tower's entry of the last row is written with the next frame. Until then it holds what the slot had there,
/// for a kept voice the first row of the line's text; the copy gets zeros.
fn clear_unwritten(state: &Snapshot) {
    if state.sampled.is_some() || state.rows.is_empty() {
        return;
    }
    let used = state.rows.len() * KV_ROW;
    let caches = state.kv.bytes / used;
    for cache in caches - 2 * TOWER_LAYERS..caches {
        clear(at(&state.kv, (cache + 1) * used - KV_ROW), KV_ROW);
    }
}

impl Drama3Batch {
    /// Room for `slots` lines beside the runner's own sequence. Captures its passes here, during which no
    /// other thread of the process may call CUDA (see `capture`).
    pub fn new(runner: Drama3Runner, slots: usize) -> Result<Self, BatchError> {
        if slots == 0 || slots > MAX_LINES {
            return Err(BatchError::Caller(format!("a batch has 1 to {MAX_LINES} slots; got {slots}")));
        }
        let mut batch = Self::alloc(runner, slots).map_err(BatchError::Capacity)?;
        upload(batch.d_result.ptr, &[0; RESULT_BYTES]);
        batch.prompts.iter().for_each(|p| upload(p.fault.ptr, &[0; MAX_PIECES * 4]));
        for n in 1..=slots {
            batch.graphs.0.push([std::ptr::null_mut(); 2]);
            batch.graphs.0[n - 1][DRAW] = capture(batch.runner.stream, || batch.draw_pass(n)).map_err(BatchError::Engine)?;
            batch.graphs.0[n - 1][APPEND] = capture(batch.runner.stream, || { batch.append_pass(n); Ok(()) }).map_err(BatchError::Engine)?;
        }
        Ok(batch)
    }

    fn alloc(runner: Drama3Runner, slots: usize) -> Result<Self, String> {
        let buf = try_alloc;
        let state = |one: &DeviceBuf| buf(slots * one.bytes);
        let prompts = || Ok::<_, String>(Prompts {
            pass: None, waited: false, x: buf(ROOM * H * 2)?, frames: buf((ROOM + 1) * COLS * 4)?, pos: buf(2 * MAX_PIECES * 4)?, fault: buf(MAX_PIECES * 4)?,
        });
        Ok(Self {
            linear: state(&runner.linear_state)?, conv: state(&runner.conv_state)?, kv: state(&runner.kv)?, hidden: buf(slots * H * 2)?,
            w: Work::new()?, d_pass: buf(PASS_BYTES)?, d_result: buf(RESULT_BYTES)?,
            prompts: [prompts()?, prompts()?], kept: Vec::new(), planned: 0,
            lines: (0..slots).map(|_| None).collect(), graphs: Graphs(Vec::new()), broken: false, runner,
        })
    }

    /// What the model of these lines is. The runner itself is not given out: the captured passes hold its
    /// addresses and the buffers have its sizes, so it must never be exchanged for another.
    ///
    /// ```no_run
    /// fn end(batch: &fuego_drama3::Drama3Batch) -> i32 { batch.cfg().eos as i32 }
    /// ```
    /// ```compile_fail
    /// fn runner(batch: &mut fuego_drama3::Drama3Batch) -> &mut fuego_drama3::Drama3Runner { batch.runner() }
    /// ```
    pub fn cfg(&self) -> &Drama3Config {
        self.runner.cfg()
    }

    /// For the checks of this crate: a voice read by the runner, whose own sequence is apart from the lines.
    #[doc(hidden)]
    pub fn voice_alone(&mut self, prompt: &Prompt) -> Result<Snapshot, String> {
        self.runner.voice(prompt)
    }

    /// For the checks of this crate: the first frame of a line read by the runner, and the state after it.
    #[doc(hidden)]
    pub fn first_frame_alone(&mut self, prompt: &Prompt, params: &SamplerParams) -> Result<(Frame, Snapshot), String> {
        self.runner.prefill(prompt)?;
        let frame = self.runner.sample(params, 0, None)?.frame;
        self.runner.advance(&[frame])?;
        Ok((frame, self.runner.snapshot()?))
    }

    /// Ends every line and gives the runner back.
    pub fn into_runner(self) -> Drama3Runner {
        self.runner
    }

    /// The lines and voices that have a slot.
    pub fn speaking(&self) -> Vec<LineId> {
        self.lines.iter().flatten().map(|l| l.id).collect()
    }

    pub fn free_slots(&self) -> usize {
        self.lines.iter().filter(|l| l.is_none()).count()
    }

    /// Starts a line that speaks `prompt` with its saved `voice`, at most `max_frames` frames. A voice that
    /// is not the prompt's own is refused, as by `Drama3Runner::resume`. The rest of the prompt is read in
    /// the next steps, a bounded part in each while other lines speak; lines that start together share the
    /// work. An error leaves the other lines and the free slots as they were, unless it is `Engine`.
    pub fn admit(&mut self, voice: &Snapshot, prompt: &Prompt, params: SamplerParams, max_frames: usize) -> Result<LineId, BatchError> {
        let slot = self.free_slot(prompt, &params, max_frames)?;
        prompt.check_voice(&voice.rows).map_err(BatchError::Caller)?;
        let used = voice.rows.len();
        if used == 0 {
            return Err(BatchError::Caller("a saved voice needs at least one row".into()));
        }
        self.guarded(|batch| {
            let r = &batch.runner;
            r.copy(at(&batch.linear, slot * r.linear_state.bytes), voice.linear.ptr, r.linear_state.bytes);
            r.copy(at(&batch.conv, slot * r.conv_state.bytes), voice.conv.ptr, r.conv_state.bytes);
            r.copy(at(&batch.hidden, slot * H * 2), voice.hidden.ptr, H * 2);
            for cache in 0..r.caches() {
                r.copy(at(&batch.kv, slot * r.kv.bytes + cache * r.max_seq * KV_ROW), at(&voice.kv, cache * used * KV_ROW), used * KV_ROW);
            }
            // The caller may drop `voice` at once.
            r.synced()
        })?;
        Ok(self.enter(slot, prompt, used, voice.sampled, params, max_frames))
    }

    /// `admit` for a line whose voice is not saved: reads the whole prompt, cut as `Drama3Runner::prefill`
    /// cuts it. For a voice that speaks more than once, `admit` after `Drama3Runner::voice` is faster.
    pub fn admit_prompt(&mut self, prompt: &Prompt, params: SamplerParams, max_frames: usize) -> Result<LineId, BatchError> {
        let slot = self.free_slot(prompt, &params, max_frames)?;
        self.guarded(|batch| { batch.silence(slot); Ok(()) })?;
        Ok(self.enter(slot, prompt, 0, None, params, max_frames))
    }

    /// `admit_prompt` that also keeps the voice for other lines, for a few copies more. Lines entered this way before
    /// the same step read an equal voice once, and each has it; a voice of more than 1024 rows, which takes several
    /// passes, is read by each line for itself. `StepOut::VoiceRead` says that `take_voice` has it; the line goes on
    /// by itself. If the memory for the voice is missing, that never comes, and the line speaks all the same. Nor
    /// does it come for a line that ends with `StepOut::Fault` before its first frame: only the first draw reads the
    /// tower's caches.
    pub fn admit_new_voice(&mut self, prompt: &Prompt, params: SamplerParams, max_frames: usize) -> Result<LineId, BatchError> {
        if prompt.reference_rows == 0 {
            return Err(BatchError::Caller("the prompt has no voice".into()));
        }
        let id = self.admit_prompt(prompt, params, max_frames)?;
        self.lines.iter_mut().flatten().filter(|l| l.id == id).for_each(|l| l.keep = true);
        Ok(id)
    }

    /// The voice of a line from `admit_new_voice`, the same state as from `Drama3Runner::voice`. Only until the
    /// next step, also if the line has left.
    pub fn take_voice(&mut self, id: LineId) -> Option<Arc<Snapshot>> {
        let i = self.kept.iter().position(|k| k.0 == id)?;
        Some(self.kept.swap_remove(i).1)
    }

    /// Makes a line's linear attention not a number, also while its prompt is being read. For checks.
    #[doc(hidden)]
    pub fn spoil(&mut self, id: LineId) {
        let (slot, bytes) = (self.slot_of(id).unwrap(), self.runner.linear_state.bytes);
        let rc = unsafe { spark_cuda_memset(at(&self.linear, slot * bytes), 0xFF, bytes) };
        assert_eq!(rc, 0, "cudaMemset failed: {rc}");
    }

    /// Makes the text of a new line not a number in the pass that also reads its voice, and leaves the voice as it
    /// is. False if no such pass is under way. For checks.
    #[doc(hidden)]
    pub fn spoil_text(&mut self, id: LineId) -> bool {
        let slot = self.slot_of(id).unwrap();
        for (kind, prompts) in self.prompts.iter().enumerate() {
            for p in prompts.pass.iter().flat_map(|pass| &pass.pieces).filter(|p| p.slot == slot && !p.gone && p.start > 0) {
                let rc = unsafe { spark_cuda_memset(self.prompt_row(kind, p), 0xFF, p.rows * H * 2) };
                assert_eq!(rc, 0, "cudaMemset failed: {rc}");
                return true;
            }
        }
        false
    }

    /// About how long the lines that spoke waited for prompts in the last step, in microseconds. For checks.
    #[doc(hidden)]
    pub fn planned(&self) -> usize {
        self.planned
    }

    /// Makes a row of a line's tower caches not a number. The backbone does not read them, so the prompt stays finite
    /// and the next draw does not. For checks.
    #[doc(hidden)]
    pub fn spoil_tower(&mut self, id: LineId, row: usize) {
        let (slot, r) = (self.slot_of(id).unwrap(), &self.runner);
        for cache in r.caches() - 2 * TOWER_LAYERS..r.caches() {
            let rc = unsafe { spark_cuda_memset(at(&self.kv, slot * r.kv.bytes + cache_row(cache, row, r.max_seq)), 0xFF, KV_ROW) };
            assert_eq!(rc, 0, "cudaMemset failed: {rc}");
        }
    }

    /// Reads the voice of a prompt in a free slot, as `Drama3Runner::voice` does and with the same bytes, but
    /// in the next steps, a bounded part in each while lines speak. `StepOut::VoiceRead` says that it is there.
    pub fn admit_voice(&mut self, prompt: &Prompt) -> Result<LineId, BatchError> {
        self.check_usable()?;
        let n = prompt.reference_rows;
        if n == 0 || n > prompt.rows.len() || n > self.runner.max_seq {
            return Err(BatchError::Caller(format!("a voice of {n} rows in a prompt of {}; the context is {}", prompt.rows.len(), self.runner.max_seq)));
        }
        let turn = Prompt { rows: prompt.rows[..n].to_vec(), reference_rows: n };
        self.runner.check_tokens(&turn.rows).map_err(BatchError::Caller)?;
        let slot = self.empty_slot()?;
        self.guarded(|batch| { batch.silence(slot); Ok(()) })?;
        Ok(self.enter(slot, &turn, 0, None, SamplerParams::greedy(), 0))
    }

    /// The voices of several prompts at once, without steps: the lines wait until all are read. Equal
    /// reference turns are read once and share their state. More free slots read more voices in one pass. No
    /// other voice may be half read.
    pub fn read_voices(&mut self, prompts: &[&Prompt]) -> Result<Vec<Arc<Snapshot>>, BatchError> {
        self.check_usable()?;
        let (mut turns, mut which) = (Vec::<&Prompt>::new(), Vec::new());
        for p in prompts {
            if p.reference_rows > p.rows.len() {
                return Err(BatchError::Caller(format!("a voice of {} rows in a prompt of {}", p.reference_rows, p.rows.len())));
            }
            let turn = |p: &Prompt| p.rows[..p.reference_rows].to_vec();
            which.push(turns.iter().position(|t| turn(t) == turn(p)).unwrap_or_else(|| {
                turns.push(p);
                turns.len() - 1
            }));
        }
        if self.prompts[VOICES].pass.is_some() {
            return Err(BatchError::Capacity("another voice is half read".into()));
        }
        let mut voices = Vec::new();
        for group in turns.chunks(self.free_slots().max(1)) {
            let mut ids = Vec::new();
            let made = self.read_group(group, &mut ids);
            ids.into_iter().for_each(|id| { self.drop_line(id); });
            voices.extend(made?);
        }
        Ok(which.into_iter().map(|i| voices[i].clone()).collect())
    }

    /// Reads voices that fit the free slots; the caller ends the lines in `ids`.
    fn read_group(&mut self, group: &[&Prompt], ids: &mut Vec<LineId>) -> Result<Vec<Arc<Snapshot>>, BatchError> {
        for turn in group {
            ids.push(self.admit_voice(turn)?);
        }
        let finite = self.guarded(|batch| {
            while batch.begin_prompts(VOICES, MAX_LINES, ROOM, &|_, l| ids.contains(&l.id)) {
                if !batch.run_prompts(VOICES, &mut { usize::MAX }, true)?.is_empty() { return Ok(false) }
            }
            Ok(true)
        })?;
        if !finite {
            return Err(BatchError::Caller("a voice gives numbers that are not finite".into()));
        }
        ids.iter().map(|&id| self.snapshot(id).map(Arc::new)).collect()
    }

    /// Clears the state a line starts from, whoever had the slot before.
    fn silence(&self, slot: usize) {
        for state in [&self.linear, &self.conv] {
            let bytes = state.bytes / self.lines.len();
            clear(at(state, slot * bytes), bytes);
        }
    }

    /// A free slot, if a line may enter with this prompt and `max_frames` frames.
    fn free_slot(&self, prompt: &Prompt, params: &SamplerParams, max_frames: usize) -> Result<usize, BatchError> {
        self.check_usable()?;
        params.validate().map_err(BatchError::Caller)?;
        let (n, most) = (prompt.rows.len(), self.runner.max_seq);
        if n == 0 || prompt.reference_rows > n {
            return Err(BatchError::Caller(format!("a prompt of {n} rows, {} of them for the voice", prompt.reference_rows)));
        }
        if max_frames == 0 || max_frames > most.saturating_sub(n) {
            return Err(BatchError::Caller(format!("{n} rows and {max_frames} new frames do not fit the context of {most}, or there is nothing to make")));
        }
        self.runner.check_tokens(&prompt.rows).map_err(BatchError::Caller)?;
        self.empty_slot()
    }

    fn empty_slot(&self) -> Result<usize, BatchError> {
        self.lines.iter().position(Option::is_none)
            .ok_or_else(|| BatchError::Capacity(format!("all {} slots are taken", self.lines.len())))
    }

    fn enter(&mut self, slot: usize, prompt: &Prompt, done: usize, sampled: Option<Frame>, params: SamplerParams, limit: usize) -> LineId {
        let id = LineId(NEXT_ID.fetch_add(1, Ordering::Relaxed));
        let mut rows = Vec::with_capacity(prompt.rows.len() + limit);
        rows.extend(&prompt.rows);
        self.lines[slot] = Some(Line { id, rows, done, cut: prompt.reference_rows, sampled, params, made: 0, limit, told: false, keep: false, voice: None, drawn: false, faulty: false, rests: false, voice_waits: false });
        id
    }

    /// Runs what a failure in the middle would leave half done. A failed CUDA copy panics; here it is an
    /// error like the others.
    fn guarded<T>(&mut self, run: impl FnOnce(&mut Self) -> Result<T, String>) -> Result<T, BatchError> {
        self.check_usable()?;
        self.broken = true;
        let out = catch_unwind(AssertUnwindSafe(|| run(self))).unwrap_or_else(|panic| {
            let text = panic.downcast_ref::<String>().cloned().or(panic.downcast_ref::<&str>().map(|s| s.to_string()));
            Err(text.unwrap_or("the engine panicked".into()))
        }).map_err(BatchError::Engine)?;
        self.broken = false;
        Ok(out)
    }

    /// Makes the next frame of every line whose prompt is read and that does not `rest`; none, if all prompts need another step. A
    /// line whose limit is reached gives its last `Frame` and `Cut` in the same step. `prompts` is about how
    /// long the lines that speak wait for the prompts of others, usually `PROMPT_TIME`; more of it brings new
    /// lines to speak earlier. Prompts always get on a little, voices in every second step at least, and they have
    /// all the time they need if no line speaks.
    pub fn step(&mut self, prompts: Duration) -> Result<Vec<(LineId, StepOut)>, BatchError> {
        self.guarded(|batch| batch.step_all(prompts))
    }

    /// Lets a line make no frames in the next steps, or go on. It costs the others nothing, and the line
    /// goes on with the bytes it would have made. False if it has already left.
    pub fn rest(&mut self, id: LineId, rests: bool) -> bool {
        self.lines.iter_mut().flatten().find(|l| l.id == id).map(|l| l.rests = rests).is_some()
    }

    /// Lets the voice of a line wait in the next steps if it is not read yet, or go on. If another line needs a voice
    /// meanwhile, what was read of this one is lost, see `give_up_voices`. False if the line has already left.
    pub fn hold_voice(&mut self, id: LineId, waits: bool) -> bool {
        self.lines.iter_mut().flatten().find(|l| l.id == id).map(|l| l.voice_waits = waits).is_some()
    }

    /// Ends a line early. False if it has already left.
    pub fn drop_line(&mut self, id: LineId) -> bool {
        let Some(slot) = self.slot_of(id) else { return false };
        // A failure shows in the next call.
        let _ = self.guarded(|batch| { batch.leave(slot); Ok(()) });
        true
    }

    /// The state of a speaking line, which a runner can `restore`. Rows that still wait are not in it; while
    /// they are being read there is no state to save.
    pub fn snapshot(&mut self, id: LineId) -> Result<Snapshot, BatchError> {
        self.check_usable()?;
        let slot = self.slot_of(id).ok_or_else(|| BatchError::Caller("the line has left".into()))?;
        if self.prompts.iter().flat_map(|p| &p.pass).any(|pass| pass.pieces.iter().any(|p| (p.slot == slot && !p.gone) || p.sharers.contains(&slot))) {
            return Err(BatchError::Caller("the line's prompt is being read".into()));
        }
        if self.lines[slot].as_ref().is_some_and(|l| l.limit == 0 && !l.ready()) {
            return Err(BatchError::Caller("the voice is not read yet".into()));
        }
        self.guarded(Self::append)?;
        if self.lines[slot].as_ref().is_some_and(|l| l.faulty) {
            return Err(BatchError::Caller("the line's numbers are not finite".into()));
        }
        self.guarded(|batch| {
            let (r, line) = (&batch.runner, batch.lines[slot].as_ref().unwrap());
            // Too little memory is no failure of the engine.
            Ok(r.save(&line.rows[..line.done], line.sampled, [
                at(&batch.linear, slot * r.linear_state.bytes), at(&batch.conv, slot * r.conv_state.bytes),
                at(&batch.kv, slot * r.kv.bytes), at(&batch.hidden, slot * H * 2),
            ]).inspect(clear_unwritten))
        })?.map_err(BatchError::Capacity)
    }

    /// None once it has left.
    pub fn slot_of(&self, id: LineId) -> Option<usize> {
        self.lines.iter().position(|l| l.as_ref().is_some_and(|l| l.id == id))
    }

    fn check_usable(&self) -> Result<(), BatchError> {
        if self.broken { Err(BatchError::Engine("an earlier call of this batch failed; start a new one".into())) } else { Ok(()) }
    }

    /// Frees a slot and clears what the line left in it.
    fn leave(&mut self, slot: usize) {
        let Some(line) = self.lines[slot].take() else { return };
        for prompts in &mut self.prompts {
            for p in prompts.pass.iter_mut().flat_map(|pass| &mut pass.pieces) {
                p.sharers.retain(|&s| s != slot);
                if p.slot == slot && !p.gone {
                    // Another line of the voice goes on reading it: it has the layers read so far, and its state is
                    // still empty for the others.
                    if p.sharers.is_empty() { p.gone = true } else { p.slot = p.sharers.remove(0) }
                }
            }
            prompts.pass.take_if(|pass| pass.pieces.iter().all(|p| p.gone));
        }
        self.clear_slot(slot, line.rows.len());
    }

    /// Nothing of the first `rows` of a line stays in its slot.
    fn clear_slot(&self, slot: usize, rows: usize) {
        let r = &self.runner;
        clear(at(&self.linear, slot * r.linear_state.bytes), r.linear_state.bytes);
        clear(at(&self.conv, slot * r.conv_state.bytes), r.conv_state.bytes);
        clear(at(&self.hidden, slot * H * 2), H * 2);
        for cache in 0..r.caches() {
            clear(at(&self.kv, slot * r.kv.bytes + cache * r.max_seq * KV_ROW), rows * KV_ROW);
        }
    }

    fn step_all(&mut self, prompts: Duration) -> Result<Vec<(LineId, StepOut)>, String> {
        let mut out = Vec::new();
        self.kept.clear();
        self.append()?;
        for slot in 0..self.lines.len() {
            if let Some(line) = self.lines[slot].as_ref().filter(|l| l.faulty) {
                out.push((line.id, StepOut::Fault));
                self.leave(slot);
            }
        }
        for slot in self.read_prompts(prompts)? {
            out.push((self.lines[slot].as_ref().unwrap().id, StepOut::Fault));
            self.leave(slot);
        }
        for line in self.lines.iter_mut().flatten().filter(|l| l.limit == 0 && l.ready() && !l.told) {
            line.told = true;
            out.push((line.id, StepOut::VoiceRead));
        }
        let speaking: Vec<usize> = (0..self.lines.len()).filter(|&s| self.lines[s].as_ref().is_some_and(Line::speaks)).collect();
        if speaking.is_empty() {
            return Ok(out);
        }
        // The tower's cache entry of the last row is written while the next frame is drawn.
        let (faults, drawn) = self.run(DRAW, &speaking, |l| (l.rows.len() - 1, l.rows[l.rows.len() - 1]))?;
        for (i, &slot) in speaking.iter().enumerate() {
            let line = self.lines[slot].as_mut().unwrap();
            let id = line.id;
            if let Some(voice) = line.voice.take().filter(|_| !faults[i]) {
                self.kept.push((id, voice));
                out.push((id, StepOut::VoiceRead));
            }
            let end = if faults[i] {
                Some(StepOut::Fault)
            } else if drawn[i][0] == self.runner.cfg.eos {
                Some(StepOut::End)
            } else {
                line.rows.push(drawn[i]);
                line.sampled = None;
                line.drawn = true;
                line.done += 1;
                line.made += 1;
                out.push((id, StepOut::Frame(drawn[i])));
                (line.made == line.limit).then_some(StepOut::Cut)
            };
            if let Some(end) = end {
                out.push((id, end));
                self.leave(slot);
            }
        }
        Ok(out)
    }

    /// Runs the frames that the last step drew. They were given to the caller first, because this pass takes twice
    /// as long as the draw and nobody hears it.
    fn append(&mut self) -> Result<(), String> {
        let going: Vec<usize> = (0..self.lines.len()).filter(|&s| self.lines[s].as_ref().is_some_and(|l| l.drawn)).collect();
        if going.is_empty() {
            return Ok(());
        }
        let (faults, _) = self.run(APPEND, &going, |l| (l.rows.len() - 1, l.rows[l.rows.len() - 1]))?;
        for (&slot, fault) in going.iter().zip(faults) {
            let line = self.lines[slot].as_mut().unwrap();
            (line.drawn, line.faulty) = (false, fault);
        }
        Ok(())
    }

    /// Goes on with the prompt passes, texts first, and begins them if lines wait. While other lines speak it
    /// stops after about `time`. Returns the slots whose numbers are no longer finite.
    fn read_prompts(&mut self, time: Duration) -> Result<Vec<usize>, String> {
        let speaks = |batch: &Self| batch.lines.iter().flatten().any(Line::speaks);
        let spoke = speaks(self);
        let mut left = if spoke { usize::try_from(time.as_micros()).unwrap_or(usize::MAX) } else { usize::MAX };
        let (mut faults, mut none_yet) = (Vec::new(), true);
        self.planned = 0;
        // The next part of a voice that got none in the last step. The texts leave it the time, and wait if there is
        // no more; then it is their turn again.
        self.give_up_voices();
        let voices = &self.prompts[VOICES];
        let all_rest = self.lines.iter().flatten().all(|l| l.done >= l.cut || l.voice_waits);
        let due = voices.pass.as_ref().filter(|_| voices.waited && !all_rest).map(|pass| pass.cost(self.runner.layers.len()));
        for kind in [TEXTS, VOICES] {
            // A line that has just read its text speaks before others read their voices.
            if !spoke && speaks(self) {
                left = 0;
            }
            if kind == VOICES && all_rest {
                continue;
            }
            let wanted = |_: usize, l: &Line| if l.done < l.cut { kind == VOICES && !l.voice_waits } else { kind == TEXTS };
            // With nobody to wait for it, one long pass: it ends in this step.
            let (voices, room) = if speaks(self) { (VOICES_AT_ONCE, CHUNK) } else { (MAX_LINES, ROOM) };
            if self.prompts[kind].pass.is_some() || self.begin_prompts(kind, if kind == VOICES { voices } else { MAX_LINES }, room, &wanted) {
                let must = if kind == TEXTS { due.is_none() } else { none_yet || due.is_some() };
                let reserved = if kind == TEXTS { due.unwrap_or(0).min(left) } else { 0 };
                left -= reserved;
                let next = self.prompts[kind].pass.as_ref().map(|p| p.next);
                faults.extend(self.run_prompts(kind, &mut left, must)?);
                left += reserved;
                if !spoke { self.planned = 0 }
                self.prompts[kind].waited = next.is_some() && self.prompts[kind].pass.as_ref().map(|p| p.next) == next;
                none_yet = false;
            }
        }
        Ok(faults)
    }

    /// Gives up the pass of voices if one in it is read only for lines whose voice waits while another line needs one: that one
    /// gets a pass without them. What was read of all voices of the pass is lost, and is read again from the first row.
    fn give_up_voices(&mut self) {
        let reads = |l: &Line| l.done < l.cut && !l.voice_waits;
        let in_use = |slot: &usize| self.lines[*slot].as_ref().is_some_and(reads);
        let Some(pass) = &self.prompts[VOICES].pass else { return };
        if !self.lines.iter().flatten().any(reads) || pass.pieces.iter().filter(|p| !p.gone).all(|p| p.lines().iter().any(in_use)) {
            return;
        }
        let pass = self.prompts[VOICES].pass.take().unwrap();
        self.prompts[VOICES].waited = false;
        for slot in pass.pieces.iter().filter(|p| !p.gone).flat_map(Piece::lines) {
            // The states of the layers that were read have gone on.
            let line = self.lines[slot].as_mut().unwrap();
            line.done = 0;
            let rows = line.rows.len();
            self.clear_slot(slot, rows);
        }
    }

    /// Runs parts of the pass while their `cost` is `left`, in microseconds; the first in any case if it `must`.
    fn run_prompts(&mut self, kind: usize, left: &mut usize, must: bool) -> Result<Vec<usize>, String> {
        let layers = self.runner.layers.len();
        let mut pass = self.prompts[kind].pass.take().unwrap();
        let (from, parts) = (pass.next, layers + pass.pieces.len());
        while pass.next < parts && (pass.cost(layers) <= *left || (must && pass.next == from)) {
            *left = left.saturating_sub(pass.cost(layers));
            self.planned += pass.cost(layers);
            self.prompt_part(kind, &pass);
            pass.next += 1;
        }
        if pass.next == from {
            self.prompts[kind].pass = Some(pass);
            return Ok(Vec::new());
        }
        // What is not finite in a row stays in it to the last layer.
        for (i, p) in pass.pieces.iter().enumerate() {
            let flag = at(&self.prompts[kind].fault, i * 4) as *mut i32;
            unsafe { fuego_launch_d3_not_finite(self.prompt_row(kind, p), flag, 0, p.rows as i32, self.runner.stream) };
        }
        self.runner.synced()?;
        // The runner's own flag; the lines have theirs.
        upload(self.runner.d_fault.ptr, &[0; 4]);
        let flags = host(self.prompts[kind].fault.ptr, MAX_PIECES * 4);
        if flags.iter().any(|&b| b != 0) {
            upload(self.prompts[kind].fault.ptr, &[0; MAX_PIECES * 4]);
        }
        let bad = |i: usize| flags[i * 4..][..4] != [0; 4];
        let mut faults: Vec<usize> = pass.pieces.iter().enumerate().filter(|(i, p)| !p.gone && bad(*i)).flat_map(|(_, p)| p.lines()).collect();
        // Both pieces of a line can have a flag.
        faults.sort_unstable();
        faults.dedup();
        if pass.next < parts {
            self.prompts[kind].pass = Some(pass);
        } else {
            for (i, p) in pass.pieces.into_iter().enumerate().filter(|(_, p)| !p.gone) {
                let end = p.start + p.rows;
                for slot in p.lines() {
                    let line = self.lines[slot].as_mut().unwrap();
                    line.done = end;
                    line.sampled = None;
                }
                let line = self.lines[p.slot].as_ref().unwrap();
                // A fault in a text ends its line, but the voice is good for the others.
                let lines: Vec<usize> = p.lines().into_iter().filter(|s| !faults.contains(s)).collect();
                if line.keep && end == line.cut && !bad(i) && !lines.is_empty() {
                    let (r, rows) = (&self.runner, line.rows[..line.cut].to_vec());
                    let state = |all: &DeviceBuf, one: usize| at(all, p.slot * one);
                    let voice = match p.voice {
                        Some(voice) => {
                            r.save_caches(&voice, state(&self.kv, r.kv.bytes));
                            r.synced()?;
                            clear_unwritten(&voice);
                            Ok(voice)
                        }
                        None => r.save(&rows, None, [
                            state(&self.linear, r.linear_state.bytes), state(&self.conv, r.conv_state.bytes), state(&self.kv, r.kv.bytes), state(&self.hidden, H * 2),
                        ]).inspect(clear_unwritten),
                    };
                    if let Ok(voice) = voice.map(Arc::new) {
                        lines.into_iter().for_each(|s| self.lines[s].as_mut().unwrap().voice = Some(voice.clone()));
                    }
                }
            }
        }
        Ok(faults)
    }

    /// Begins a pass of this kind with the waiting rows of up to `most` of the `wanted` lines, the oldest first,
    /// as far as they fit into `room` rows, and with a voice the text after it, if there is room left. False if none waits. Every
    /// line's rows are cut as `Drama3Runner::advance` cuts them.
    fn begin_prompts(&mut self, kind: usize, most: usize, room: usize, wanted: &dyn Fn(usize, &Line) -> bool) -> bool {
        let mut waiting: Vec<(usize, &Line)> = self.lines.iter().enumerate()
            .filter_map(|(i, l)| Some((i, l.as_ref().filter(|l| !l.ready() && wanted(i, l))?))).collect();
        waiting.sort_by_key(|(_, l)| l.id.0);
        let (mut pieces, mut frames) = (Vec::<Piece>::new(), 0);
        for &(slot, l) in &waiting {
            let end = if l.done < l.cut { l.cut } else { l.rows.len() };
            let rows = (end - l.done).min(CHUNK);
            let same = |p: &&mut Piece| {
                let first = self.lines[p.slot].as_ref().unwrap();
                p.start == 0 && p.rows == l.cut && first.keep && first.cut == l.cut && first.rows[..l.cut] == l.rows[..l.cut]
            };
            if let Some(voice) = pieces.iter_mut().filter(|_| l.keep && l.done == 0).find(same) {
                voice.sharers.push(slot);
            } else if pieces.len() < most && frames + rows < room + 1 {
                // The tower's entry was written if `sample` drew exactly this frame.
                let skip = usize::from(l.done == 0 || l.sampled == Some(l.rows[l.done]));
                pieces.push(Piece { slot, start: l.done, first: 0, frames, rows, skip, gone: false, voice: None, sharers: Vec::new() });
                frames += rows + 1;
            }
        }
        for i in 0..pieces.len() {
            let end = pieces[i].start + pieces[i].rows;
            let l = self.lines[pieces[i].slot].as_ref().unwrap();
            // A voice of one row would run after its text, with the packed products.
            if end != l.cut || pieces[i].rows == 1 {
                continue;
            }
            let (first, before) = (pieces.len(), frames);
            for slot in pieces[i].lines() {
                let rows = (self.lines[slot].as_ref().unwrap().rows.len() - end).min(CHUNK);
                if rows > 0 && pieces.len() < MAX_PIECES && frames + rows < room + 1 {
                    pieces.push(Piece { slot, start: end, first: 0, frames, rows, skip: 0, gone: false, voice: None, sharers: Vec::new() });
                    frames += rows + 1;
                }
            }
            if l.keep && pieces.len() > first {
                match self.runner.blank(&l.rows[..end], None) {
                    Ok(voice) => pieces[i].voice = Some(voice),
                    // Without the memory the voice and the texts are read one after the other.
                    Err(_) => {
                        pieces.truncate(first);
                        frames = before;
                    }
                }
            }
        }
        if pieces.is_empty() {
            return false;
        }
        pieces.sort_by_key(|p| p.rows == 1);
        let (mut first, mut list, mut pos) = (0, vec![0; frames * COLS], vec![0; 2 * MAX_PIECES]);
        for (i, p) in pieces.iter_mut().enumerate() {
            p.first = first;
            first += p.rows;
            let line = self.lines[p.slot].as_ref().unwrap();
            if p.start > 0 {
                list[p.frames * COLS..][..COLS].copy_from_slice(&line.rows[p.start - 1]);
            }
            list[(p.frames + 1) * COLS..][..p.rows * COLS].copy_from_slice(line.rows[p.start..p.start + p.rows].as_flattened());
            pos[i] = p.start as i32;
            pos[MAX_PIECES + i] = (p.start + p.skip) as i32 - 1;
        }
        upload(self.prompts[kind].frames.ptr, &bytes_of(&list));
        upload(self.prompts[kind].pos.ptr, &bytes_of(&pos));
        let r = &self.runner;
        for p in &pieces {
            unsafe { fuego_launch_d3_embed(self.prompt_frame(kind, p, 1), r.embed.ptr, r.books.ptr, self.prompt_row(kind, p), p.rows as i32, r.cfg.semantic_begin, r.stream) };
        }
        // Not beside lines that speak, whose passes have less room: they would wait for all towers at once. A tower of
        // one row has the packed products.
        let together = room == ROOM && pieces.iter().all(|p| p.rows - p.skip > 1);
        let weights = if r.products.joined { 1 } else { pieces.len() };
        let towers = together.then(|| TOWER_US * weights + TOWER_ROW_US * pieces.iter().map(|p| p.rows).sum::<usize>());
        self.prompts[kind].pass = Some(PromptPass { pieces, next: 0, towers });
        true
    }

    fn prompt_row(&self, kind: usize, p: &Piece) -> *mut c_void {
        at(&self.prompts[kind].x, p.first * H * 2)
    }

    fn prompt_frame(&self, kind: usize, p: &Piece, k: usize) -> *const i32 {
        at(&self.prompts[kind].frames, (p.frames + k) * COLS * 4) as *const i32
    }

    /// The part `pass.next` of `Drama3Runner::advance` for the pieces, in the runner's scratch
    /// buffers. Nothing in those outlives a part.
    fn prompt_part(&self, kind: usize, pass: &PromptPass) {
        let r = &self.runner;
        let place = |i: usize, p: &Piece| Place {
            linear: at(&self.linear, p.slot * r.linear_state.bytes), conv: at(&self.conv, p.slot * r.conv_state.bytes),
            kv: at(&self.kv, p.slot * r.kv.bytes), pos: at(&self.prompts[kind].pos, i * 4) as *const i32,
            tower_pos: at(&self.prompts[kind].pos, (MAX_PIECES + i) * 4) as *const i32,
        };
        if let Some(layer) = r.layers.get(pass.next) {
            return self.joined_layer(kind, pass, layer, &place);
        }
        if pass.towers.is_some() {
            if pass.next == r.layers.len() {
                self.joined_towers(kind, pass, &place);
            }
            return;
        }
        let i = pass.next - r.layers.len();
        let p = &pass.pieces[i];
        if p.gone {
            return;
        }
        let (n, last, row) = (p.rows - p.skip, at(&self.hidden, p.slot * H * 2), self.prompt_row(kind, p));
        if n > 0 {
            // The rows before each new one: the line's last row, then all but the last new one.
            let from = r.s.tower_x.ptr;
            if p.skip == 0 {
                r.copy(from, last, H * 2);
            }
            let own = 1 - p.skip;
            r.copy(past(from, own * H * 2), row, (n - own) * H * 2);
            unsafe { fuego_launch_d3_shared_input(self.prompt_frame(kind, p, p.skip), r.books.ptr, r.s.tower_extra.ptr, n as i32, r.cfg.semantic_begin, r.stream) };
            let (at, labels) = (place(i, p), self.prompt_frame(kind, p, p.skip + 1));
            for layer in 0..TOWER_LAYERS - 1 {
                r.tower_layer(&at, layer, labels, n);
            }
            // Prompts need only the keys and values of the last layer. Nobody reads its output.
            r.tower_mix(TOWER_LAYERS - 1, labels, from, from, n);
            r.tower_attention(&at, TOWER_LAYERS - 1, from, from, n);
        }
        r.copy(last, past(row, (p.rows - 1) * H * 2), H * 2);
        if let Some(voice) = &p.voice {
            r.copy(voice.hidden.ptr, last, H * 2);
        }
        for &s in &p.sharers {
            r.copy(at(&self.hidden, s * H * 2), last, H * 2);
        }
        self.share_caches(p, r.caches() - 2 * TOWER_LAYERS..r.caches());
    }

    /// Gives the state that a voice has after linear-attention layer `index` to its snapshot and to the lines that share
    /// it, before a text changes it.
    fn share_linear(&self, p: &Piece, index: usize) {
        let (r, gdn, conv) = (&self.runner, index * GDN_STATE, index * CONV_STATE);
        let of = |slot: usize| (at(&self.linear, slot * r.linear_state.bytes), at(&self.conv, slot * r.conv_state.bytes));
        let from = of(p.slot);
        for (l, c) in p.voice.iter().map(|v| (v.linear.ptr, v.conv.ptr)).chain(p.sharers.iter().map(|&s| of(s))) {
            r.copy(past(l, gdn), past(from.0, gdn), GDN_STATE);
            r.copy(past(c, conv), past(from.1, conv), CONV_STATE);
        }
    }

    /// Gives the keys and values that a voice has in these caches to the lines that share it.
    fn share_caches(&self, p: &Piece, caches: std::ops::Range<usize>) {
        let r = &self.runner;
        for (cache, s) in caches.flat_map(|c| p.sharers.iter().map(move |s| (c, s))) {
            let row = |slot: usize| at(&self.kv, slot * r.kv.bytes + cache * r.max_seq * KV_ROW);
            r.copy(row(*s), row(p.slot), p.rows * KV_ROW);
        }
    }

    /// Runs one captured pass for the lines in `slots`; `row` gives the position and the frame it works on.
    /// Returns per line whether its numbers were not finite, and the drawn frames.
    fn run(&self, graph: usize, slots: &[usize], row: fn(&Line) -> (usize, Frame)) -> Result<(Vec<bool>, Vec<Frame>), String> {
        let mut pass = vec![0u8; PASS_BYTES];
        let mut put = |at: usize, bytes: &[u8]| pass[at..at + bytes.len()].copy_from_slice(bytes);
        for (i, &slot) in slots.iter().enumerate() {
            let line = self.lines[slot].as_ref().unwrap();
            let (pos, frame) = row(line);
            put(i * 4, &(slot as i32).to_ne_bytes());
            put(POS_AT + i * 4, &(pos as i32).to_ne_bytes());
            put(FRAMES_AT + i * COLS * 4, &bytes_of(&frame));
            put(CONTROL_AT + i * CONTROL, &control(&line.params, line.made as u32, &line.rows));
        }
        upload(self.d_pass.ptr, &pass);
        launch(self.graphs.0[slots.len() - 1][graph], self.runner.stream)?;
        self.runner.synced()?;
        let result = host(self.d_result.ptr, RESULT_BYTES);
        let word = |at: usize| i32::from_ne_bytes(result[at..at + 4].try_into().unwrap());
        let faults: Vec<bool> = (0..slots.len()).map(|i| word(i * 4) != 0).collect();
        if faults.contains(&true) {
            upload(self.d_result.ptr, &[0; DRAWN_AT]);
        }
        let drawn = (0..slots.len()).map(|i| std::array::from_fn(|c| word(DRAWN_AT + (i * COLS + c) * 4))).collect();
        Ok((faults, drawn))
    }

    fn slots(&self) -> *const i32 {
        self.d_pass.ptr as *const i32
    }

    fn positions(&self) -> *const i32 {
        at(&self.d_pass, POS_AT) as *const i32
    }

    fn frames(&self) -> *const i32 {
        at(&self.d_pass, FRAMES_AT) as *const i32
    }

    /// `Drama3Runner::draw_with` for n lines: all ten draws of a frame.
    fn draw_pass(&self, n: usize) -> Result<(), String> {
        let (r, w) = (&self.runner, &self.w);
        let x = w.x.ptr;
        unsafe { fuego_launch_d3_lines_move(self.hidden.ptr, x, self.slots(), 1, n as i32, r.stream) };
        self.row(&r.lm_head, x, Out::F32, w.logits.ptr, n);
        self.draw(0, n)?;
        unsafe { fuego_launch_d3_shared_input(self.frames(), r.books.ptr, w.extra.ptr, n as i32, r.cfg.semantic_begin, r.stream) };
        let n_full = r.cfg.linear_layers.iter().filter(|&&l| !l).count();
        for (i, l) in r.tower.iter().enumerate() {
            let col = 1 + i.saturating_sub(SHARED_LAYERS);
            let extra = if i == 0 { w.extra.ptr as *const c_void } else { std::ptr::null() };
            unsafe {
                fuego_launch_d3_lines_tower_input(
                    at(&self.d_result, DRAWN_AT) as *const i32, l.codes.ptr, extra, l.code_norm.ptr, x, l.hidden_norm.ptr, w.wide.ptr,
                    col as i32, r.cfg.semantic_begin, r.cfg.eps, n as i32, r.stream,
                );
            }
            self.row(&l.row_mix, w.wide.ptr, Out::Plain, x, n);
            r.rms_norm(x, &l.attn_norm, w.normed.ptr, n);
            self.full_attention(&l.attn, n_full + i, &r.tower_rope, TOWER_LAYOUT, n);
            r.rms_norm(x, &l.mlp_norm, w.normed.ptr, n);
            self.row(&l.row_mlp, w.normed.ptr, Out::Glu, w.wide.ptr, n);
            self.row(&l.mlp.row_down, w.wide.ptr, Out::Add, x, n);
            r.rms_norm(x, &l.out_norm, x, n);
            if let Some(head) = &l.row_head {
                self.row(head, x, Out::F32, w.logits.ptr, n);
                self.draw(col, n)?;
            }
        }
        Ok(())
    }

    /// `Drama3Runner::backbone` for one new row of each of n lines.
    fn append_pass(&self, n: usize) {
        let (r, w) = (&self.runner, &self.w);
        let x = w.x.ptr;
        unsafe { fuego_launch_d3_embed(self.frames(), r.embed.ptr, r.books.ptr, x, n as i32, r.cfg.semantic_begin, r.stream) };
        let (mut i_linear, mut i_full) = (0, 0);
        for l in &r.layers {
            r.rms_norm(x, &l.attn_norm, w.normed.ptr, n);
            match &l.attn {
                Attention::Linear(a) => {
                    self.linear_attention(a, i_linear, n);
                    i_linear += 1;
                }
                Attention::Full(a) => {
                    self.full_attention(a, i_full, &r.text_rope, TEXT_LAYOUT, n);
                    i_full += 1;
                }
            }
            r.rms_norm(x, &l.mlp_norm, w.normed.ptr, n);
            self.experts(&l.experts, n);
        }
        r.rms_norm(x, &r.norm, x, n);
        // Also what the last experts made, which no router has seen.
        unsafe { fuego_launch_d3_not_finite(x, self.d_result.ptr as *mut i32, 1, n as i32, r.stream) };
        unsafe { fuego_launch_d3_lines_move(x, self.hidden.ptr, self.slots(), 0, n as i32, r.stream) };
    }

    fn row(&self, m: &Row, x: *const c_void, out: Out, y: *mut c_void, n: usize) {
        self.row_out(m, x, out, y, y as *mut f32, y as *mut f32, n)
    }

    fn row_out(&self, m: &Row, x: *const c_void, out: Out, y: *mut c_void, y2: *mut f32, y3: *mut f32, n: usize) {
        let rc = unsafe {
            fuego_launch_d3_lines_row(
                m.w.ptr as *const u8, m.base.ptr as *const u8, m.first.ptr as *const i32, m.escapes.ptr as *const u32,
                x, y, y2, y3, m.m as i32, m.k as i32, out as i32, n as i32, self.runner.stream,
            )
        };
        assert_eq!(rc, 0, "no kernel for {n} rows of {}", m.k);
    }

    fn draw(&self, col: usize, n: usize) -> Result<(), String> {
        let (r, w) = (&self.runner, &self.w);
        let rc = unsafe {
            fuego_launch_d3_lines_sample(
                w.logits.ptr as *const f32, at(&self.d_pass, CONTROL_AT), w.mass.ptr, at(&self.d_result, DRAWN_AT) as *mut i32,
                w.top2.ptr as *mut f32, self.d_result.ptr as *mut i32, col as i32, r.cfg.eos, r.cfg.semantic_begin, n as i32, r.stream,
            )
        };
        if rc != 0 { Err(format!("the sampler did not launch: CUDA error {rc}")) } else { Ok(()) }
    }

    /// x += attention(normed)
    fn linear_attention(&self, a: &LinearAttention, index: usize, n: usize) {
        let (r, w) = (&self.runner, &self.w);
        self.row(&a.row_in, w.normed.ptr, Out::Plain, w.wide.ptr, n);
        unsafe {
            fuego_launch_d3_lines_linear_attention(
                w.wide.ptr, a.conv.ptr, at(&self.conv, index * CONV_STATE), r.conv_state.bytes / 2, a.a_log.ptr, a.dt_bias.ptr,
                at(&self.linear, index * GDN_STATE) as *mut f32, r.linear_state.bytes / 4, a.norm.ptr, self.slots(),
                w.convolved.ptr, w.mixed.ptr, w.attended.ptr, r.cfg.eps, n as i32, r.stream,
            );
        }
        self.row(&a.row_o, w.attended.ptr, Out::Add, w.x.ptr, n);
    }

    /// x += attention(normed); `layout` as in `Drama3Runner::full_attention`.
    fn full_attention(&self, a: &FullAttention, index: usize, rope: &DeviceBuf, layout: (i32, i32, bool), n: usize) {
        let (r, w) = (&self.runner, &self.w);
        let cache = r.max_seq * KV_ROW;
        let (stride, gate, interleaved) = layout;
        self.row(&a.row_proj, w.normed.ptr, Out::Plain, w.wide.ptr, n);
        unsafe {
            fuego_launch_d3_lines_full_attention(
                w.wide.ptr, a.q_norm.ptr, a.k_norm.ptr, rope.ptr as *const f32, at(&self.kv, 2 * index * cache),
                at(&self.kv, (2 * index + 1) * cache), r.kv.bytes / 2, self.slots(), self.positions(), w.attended.ptr,
                stride, gate, interleaved as i32, r.cfg.eps, n as i32, r.stream,
            );
        }
        self.row(&a.row_o, w.attended.ptr, Out::Add, w.x.ptr, n);
    }

    /// x += experts(normed)
    fn experts(&self, e: &Experts, n: usize) {
        let (r, w, d) = (&self.runner, &self.w, &e.shared.row_down);
        self.row_out(&e.row_in, w.normed.ptr, Out::Expert, w.wide.ptr, w.router.ptr as *mut f32, w.gate.ptr as *mut f32, n);
        unsafe {
            fuego_launch_d3_lines_experts(
                w.router.ptr as *const f32, w.normed.ptr, e.w13.ptr as *const u8, e.s13.ptr as *const f32, e.w2.ptr as *const u8,
                e.s2.ptr as *const f32, d.w.ptr as *const u8, d.base.ptr as *const u8, d.first.ptr as *const i32, d.escapes.ptr as *const u32,
                w.wide.ptr, w.gate.ptr as *const f32, w.ids.ptr as *mut i32, w.route.ptr as *mut f32, w.perm.ptr as *mut i32,
                w.items.ptr as *mut i32, w.xq.ptr as *mut f32, w.act.ptr, w.actq.ptr as *mut f32, w.routed.ptr, w.shared.ptr, w.x.ptr,
                self.d_result.ptr as *mut i32, n as i32, r.stream,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FP8 weights of all experts with their scales, up and down. The experts the tests use have random ones.
    struct Weights { up: DeviceBuf, up_scale: DeviceBuf, down: DeviceBuf, down_scale: DeviceBuf }

    const PER_UP: usize = 2 * EXPERT_I * H;
    const PER_DOWN: usize = EXPERT_I * H;
    const TAKEN: [usize; 16] = [248, 249, 250, 251, 252, 253, 254, 255, 0, 1, 2, 3, 4, 5, 6, 7];

    fn random() -> impl FnMut() -> u64 {
        let mut state = 1u64;
        move || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state }
    }

    fn made_up(next: &mut dyn FnMut() -> u64) -> Weights {
        let mut experts = |per: usize| {
            let b = DeviceBuf::alloc_zeroed(EXPERTS * per);
            for e in TAKEN {
                // Without the codes for not a number.
                let bytes: Vec<u8> = (0..per / 8).flat_map(|_| (next() & 0xBFBF_BFBF_BFBF_BFBF).to_ne_bytes()).collect();
                upload(at(&b, e * per), &bytes);
            }
            b
        };
        let (up, down) = (experts(PER_UP), experts(PER_DOWN));
        // Every scale is another one, so that a wrong index shows.
        let mut scales = |n: usize| {
            let b = DeviceBuf::alloc(n * 4);
            upload(b.ptr, &f32_bytes(&(0..n).map(|_| 0.005 + (next() % 10_000) as f32 * 1e-6).collect::<Vec<_>>()));
            b
        };
        Weights { up, down, up_scale: scales(EXPERTS * PER_UP / (128 * 128)), down_scale: scales(EXPERTS * PER_DOWN / (128 * 128)) }
    }

    /// n rows of k BF16 numbers between 2^-7 and 2^-5 or so, of either sign.
    fn rows_of(n: usize, k: usize, next: &mut dyn FnMut() -> u64) -> Vec<Vec<u8>> {
        (0..n).map(|_| (0..k).flat_map(|_| (0x3C00u16 | (next() & 0x83FF) as u16).to_ne_bytes()).collect()).collect()
    }

    /// Router logits of a healthy row: expert 255 first and seven others that differ from row to row.
    fn healthy(row: usize) -> Vec<f32> {
        (0..EXPERTS).map(|e| match e { 255 => 9.0, _ if TAKEN.contains(&e) => ((e * 7 + row * 5) % 16) as f32 * 0.25, _ => -9.0 }).collect()
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_ne_bytes()).collect()
    }

    /// Compares with the bytes of the kernels before they were made faster.
    fn same_as_before(alone: &[Vec<u8>], hash: &str) {
        assert_eq!(crate::record::sha256(&alone.concat())[..16], *hash);
    }

    fn ran_well() {
        assert_eq!(unsafe { spark_cuda_stream_sync(std::ptr::null_mut()) }, 0);
        assert_eq!(unsafe { fuego_cuda_last_error() }, 0);
    }

    /// The experts of several lines on the real kernels, with made-up weights and router logits: whatever
    /// the logits of some lines are, the others get the bytes they get alone.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_line_that_is_not_finite_leaves_the_others_alone() {
        let mut next = random();
        let Weights { up, up_scale, down, down_scale } = made_up(&mut next);
        // The shared expert is zero.
        let zeros = DeviceBuf::alloc_zeroed(H * EXPERT_I * 2);
        let rows = rows_of(MAX_LINES, H, &mut next);
        let w = Work::new().unwrap();
        let fault = DeviceBuf::alloc_zeroed(MAX_LINES * 4);
        let run = |lines: &[(usize, Option<Vec<f32>>)]| {
            let n = lines.len();
            for (i, (line, bad)) in lines.iter().enumerate() {
                let logits = bad.clone().unwrap_or_else(|| healthy(*line));
                upload(at(&w.router, i * EXPERTS * 4), &f32_bytes(&logits));
                upload(at(&w.normed, i * H * 2), &if bad.is_some() { [0xC0, 0x7F].repeat(H) } else { rows[*line].clone() });
            }
            for b in [&w.x, &w.wide, &w.gate, &fault, &w.act, &w.routed] { clear(b.ptr, b.bytes) }
            unsafe {
                fuego_launch_d3_lines_experts(
                    w.router.ptr as _, w.normed.ptr, up.ptr as _, up_scale.ptr as _, down.ptr as _, down_scale.ptr as _,
                    zeros.ptr as _, zeros.ptr as _, zeros.ptr as _, zeros.ptr as _, w.wide.ptr, w.gate.ptr as _, w.ids.ptr as _, w.route.ptr as _,
                    w.perm.ptr as _, w.items.ptr as _, w.xq.ptr as _, w.act.ptr, w.actq.ptr as _, w.routed.ptr, w.shared.ptr, w.x.ptr,
                    fault.ptr as _, n as i32, std::ptr::null_mut(),
                );
            }
            ran_well();
            let ids = host(w.ids.ptr, n * TOP_K * 4).chunks(4).map(|b| i32::from_ne_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
            let flags = host(fault.ptr, n * 4).chunks(4).map(|b| b[0] != 0).collect::<Vec<_>>();
            (host(w.x.ptr, n * H * 2).chunks(H * 2).map(<[u8]>::to_vec).collect::<Vec<_>>(), ids, flags)
        };
        let alone: Vec<Vec<u8>> = (0..MAX_LINES).map(|i| run(&[(i, None)]).0.remove(0)).collect();
        assert!(alone.windows(2).all(|w| w[0] != w[1]) && alone[0].iter().any(|&b| b != 0));
        same_as_before(&alone, "2c4ab0d75e2a0d5a");
        let nan = || Some(vec![f32::NAN; EXPERTS]);
        // Only expert 3 and 255 are numbers; endless ones; not a number in one place.
        let few = || Some((0..EXPERTS).map(|e| if e == 3 || e == 255 { 1.0 } else { f32::NAN }).collect::<Vec<_>>());
        let endless = || Some((0..EXPERTS).map(|e| if e % 2 == 0 { f32::INFINITY } else { f32::NEG_INFINITY }).collect::<Vec<_>>());
        let one = || Some((0..EXPERTS).map(|e| if e == 9 { f32::NAN } else { e as f32 }).collect::<Vec<_>>());
        for bad in [vec![], vec![(2, nan())], vec![(0, nan()), (1, nan())], vec![(5, nan()), (11, nan())], vec![(3, few()), (4, nan())], vec![(7, endless())], vec![(0, one())]] {
            for n in [6, 7, MAX_LINES] {
                let lines: Vec<_> = (0..n).map(|i| (i, bad.iter().find(|b| b.0 == i).and_then(|b| b.1.clone()))).collect();
                let (out, ids, flags) = run(&lines);
                for (i, (line, bad)) in lines.iter().enumerate() {
                    let mut own = ids[i * TOP_K..][..TOP_K].to_vec();
                    own.sort();
                    own.dedup();
                    assert!(own.len() == TOP_K && own[0] >= 0 && own[TOP_K - 1] < EXPERTS as i32, "line {i} of {n} takes an expert twice: {own:?}");
                    assert_eq!(flags[i], bad.is_some(), "line {i} of {n}");
                    assert!(bad.is_some() || out[i] == alone[*line], "line {i} of {n} has other bytes than alone");
                }
            }
        }
    }

    /// The same for the experts of a prompt pass, which take up to 32 rows at once.
    #[test]
    #[ignore = "needs a GPU"]
    fn prompt_rows_that_are_not_finite_leave_the_others_alone() {
        let mut next = random();
        let e = made_up(&mut next);
        let rows = rows_of(100, H, &mut next);
        let s = Scratch::new().unwrap();
        let (fault, zeros) = (DeviceBuf::alloc_zeroed(4), DeviceBuf::alloc_zeroed(PASS_ROWS * H * 2));
        let run = |rows_now: &[(usize, bool)]| {
            let n = rows_now.len();
            for (i, &(row, bad)) in rows_now.iter().enumerate() {
                upload(at(&s.router, i * EXPERTS * 4), &f32_bytes(&if bad { vec![f32::NAN; EXPERTS] } else { healthy(row) }));
                upload(at(&s.normed, i * H * 2), &if bad { [0xC0, 0x7F].repeat(H) } else { rows[row].clone() });
            }
            unsafe {
                fuego_launch_d3_experts(
                    s.router.ptr as _, s.normed.ptr, e.up.ptr as _, e.up_scale.ptr as _, e.down.ptr as _, e.down_scale.ptr as _,
                    s.ids.ptr as _, s.route.ptr as _, s.perm.ptr as _, s.items.ptr as _, s.xq.ptr as _, s.xs.ptr as _, s.act.ptr, s.pair_out.ptr,
                    fault.ptr as _, n as i32, std::ptr::null_mut(),
                );
                fuego_launch_d3_expert_sum(s.pair_out.ptr, zeros.ptr, zeros.ptr as _, s.out.ptr, n as i32, std::ptr::null_mut());
            }
            ran_well();
            host(s.out.ptr, n * H * 2).chunks(H * 2).map(<[u8]>::to_vec).collect::<Vec<_>>()
        };
        let alone: Vec<Vec<u8>> = (0..100).map(|i| run(&[(i, false)]).remove(0)).collect();
        assert!(alone.windows(2).all(|w| w[0] != w[1]) && alone[0].iter().any(|&b| b != 0));
        same_as_before(&alone, "6746eb9280033fbb");
        for n in [2, 9, 31, 32, 33, 64, 100] {
            for bad in [&[][..], &[0], &[1, 8], &[0, 1, 30, 31, 32, 63]] {
                let now: Vec<_> = (0..n).map(|i| (i, bad.contains(&i))).collect();
                for ((i, bad), out) in now.iter().zip(run(&now)) {
                    assert!(*bad || out == alone[*i], "row {i} of {n} has other bytes than alone");
                }
            }
        }
        // As many rows as a pass takes: many more than an item of any expert holds.
        let now: Vec<_> = (0..PASS_ROWS).map(|i| (i * 7 % 100, i % 500 == 3)).collect();
        for (at, ((i, bad), out)) in now.iter().zip(run(&now)).enumerate() {
            assert!(*bad || out == alone[*i], "row {i} at {at} of {PASS_ROWS} has other bytes than alone");
        }
    }

    /// Every kind of dense product gives a line the bytes it gets alone, for any number of lines and also
    /// beside lines that are not finite.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_dense_product_does_not_mix_lines() {
        let mut next = random();
        let m = EXPERTS + 2 * EXPERT_I + 1;
        let w = Row::new(&rows_of(1, m * H, &mut next)[0], H).unwrap();
        let rows = rows_of(MAX_LINES, H, &mut next);
        let x = DeviceBuf::alloc(MAX_LINES * H * 2);
        let y = [DeviceBuf::alloc(MAX_LINES * m * 4), DeviceBuf::alloc(MAX_LINES * EXPERTS * 4), DeviceBuf::alloc(MAX_LINES * 4)];
        // Plain, added, FP32, GLU, and the experts' own; bytes per line in each output.
        for (kind, per_line, hash) in [
            (0, [m * 2, 0, 0], "65e68c68cd8d0b7a"), (1, [m * 2, 0, 0], "65e68c68cd8d0b7a"), (2, [0, m * 4, 0], "b81062a39d9d8333"),
            (3, [(m - 1) / 2 * 2, 0, 0], "a09e3c7e3d944407"), (4, [EXPERT_I * 2, EXPERTS * 4, 4], "2a017c45bb6e3268"),
        ] {
            // An FP32 product has more outputs than the router.
            let wide = DeviceBuf::alloc(MAX_LINES * m * 4);
            let y2 = if kind == 2 { &wide } else { &y[1] };
            let run = |lines: &[usize], bad: &[usize]| {
                for (i, &line) in lines.iter().enumerate() {
                    upload(at(&x, i * H * 2), &if bad.contains(&line) { [0xC0, 0x7F].repeat(H) } else { rows[line].clone() });
                }
                for b in [&y[0], y2, &y[2]] { clear(b.ptr, b.bytes) }
                let rc = unsafe {
                    fuego_launch_d3_lines_row(
                        w.w.ptr as _, w.base.ptr as _, w.first.ptr as _, w.escapes.ptr as _, x.ptr, y[0].ptr, y2.ptr as _, y[2].ptr as _,
                        (if kind == 3 { m - 1 } else { m }) as i32, H as i32, kind, lines.len() as i32, std::ptr::null_mut(),
                    )
                };
                assert_eq!(rc, 0);
                ran_well();
                (0..lines.len()).map(|i| {
                    [&y[0], y2, &y[2]].iter().zip(per_line).flat_map(|(b, n)| if n > 0 { host(at(b, i * n), n) } else { vec![] }).collect::<Vec<u8>>()
                }).collect::<Vec<_>>()
            };
            let alone: Vec<_> = (0..MAX_LINES).map(|i| run(&[i], &[]).remove(0)).collect();
            assert!(alone.windows(2).all(|w| w[0] != w[1]));
            same_as_before(&alone, hash);
            for n in 1..=MAX_LINES {
                for bad in [&[][..], &[0], &[2, 7]] {
                    let lines: Vec<_> = (0..n).collect();
                    for (i, out) in run(&lines, bad).iter().enumerate() {
                        assert!(bad.contains(&i) || *out == alone[i], "kind {kind}: line {i} of {n} has other bytes than alone");
                    }
                }
            }
        }
    }

    /// A row of a joined product has the same bytes among any number of rows, at any place and beside any others.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_joined_product_does_not_mix_lines() {
        let mut next = random();
        if let Err(e) = JoinedPrompts::prepare() { panic!("{e}") }
        let (x, y) = (DeviceBuf::alloc(PASS_ROWS * TOWER_I * 2), DeviceBuf::alloc(PASS_ROWS * PROJ * 2));
        for (m, k, _) in JOINED_PRODUCTS {
            let w = device(&rows_of(1, m * k, &mut next)[0]).unwrap();
            let rows = rows_of(300, k, &mut next);
            // Row `i` of a pass is row `pick(i)` of those.
            let run = |n: usize, pick: &dyn Fn(usize) -> usize| {
                upload(x.ptr, &(0..n).flat_map(|i| rows[pick(i)].iter().copied()).collect::<Vec<u8>>());
                clear(y.ptr, y.bytes);
                assert_eq!(unsafe { fuego_d3_join_product(w.ptr, x.ptr, y.ptr, m as i32, k as i32, n as i32, std::ptr::null_mut()) }, 0);
                ran_well();
                host(y.ptr, n * m * 2).chunks(m * 2).map(<[u8]>::to_vec).collect::<Vec<_>>()
            };
            let first = run(300, &|i| i);
            assert!(first.windows(2).all(|w| w[0] != w[1]));
            for n in [2, 3, 7, 16, 17, 24, 33, 40, 48, 64, 65, 97, 100, 131, 199, 256, 314, 512, 777, 1024, 1025, 2328, PASS_ROWS] {
                for shift in [0, 1, 150] {
                    for (i, out) in run(n, &|i| (i * 7 + shift) % 300).iter().enumerate() {
                        assert!(*out == first[(i * 7 + shift) % 300], "{m} x {k}: row {i} of {n} has other bytes than among 300");
                    }
                }
            }
        }
    }

    /// The same for every number of rows that a pass can have: the first `n` rows of a full pass, alone. Takes about a
    /// minute, because 230 GB of results are compared.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_joined_product_does_not_mix_lines_in_any_number_of_rows() {
        let mut next = random();
        if let Err(e) = JoinedPrompts::prepare() { panic!("{e}") }
        for (m, k, _) in JOINED_PRODUCTS {
            let (x, y) = (DeviceBuf::alloc(PASS_ROWS * k * 2), DeviceBuf::alloc(PASS_ROWS * m * 2));
            let w = device(&rows_of(1, m * k, &mut next)[0]).unwrap();
            upload(x.ptr, &rows_of(PASS_ROWS, k, &mut next).concat());
            let run = |n: usize| {
                let rc = unsafe { fuego_d3_join_product(w.ptr, x.ptr, y.ptr, m as i32, k as i32, n as i32, std::ptr::null_mut()) };
                assert_eq!(rc, 0, "{m} x {k}: {n} rows did not start");
                ran_well();
                host(y.ptr, n * m * 2)
            };
            let full = run(PASS_ROWS);
            assert!(full.chunks(m * 2).zip(full.chunks(m * 2).skip(1)).all(|(a, b)| a != b));
            for n in 2..PASS_ROWS {
                clear(y.ptr, n * m * 2);
                assert!(run(n) == full[..n * m * 2], "{m} x {k}: {n} rows have other bytes than among {PASS_ROWS}");
            }
        }
    }

    #[test]
    fn joined_products_refuse_another_cublaslt() {
        let check = |rc, version, algorithm, rows| JoinedPrompts::check((8192, 2048, 67), rc, version, algorithm, rows);
        assert_eq!(check(0, 130_101, 67, 0), Ok(()));
        for (bad, says) in [
            (check(0, 130_200, 67, 0), "need cuBLASLt 130101, and this is 130200"), (check(0, 130_101, 21, 0), "8192 x 2048: cuBLASLt chose algorithm 21 and not 67"),
            (check(0, 130_101, 67, 33), "does not take 33 rows"), (check(8, 130_101, -1, 0), "has no algorithm, status 8"), (check(-2, 130_101, -1, 0), "CUDA error 2"),
        ] {
            assert!(bad.as_ref().unwrap_err().contains(says), "{bad:?}");
        }
    }

    #[test]
    #[should_panic(expected = "row 8 is beyond a context of 8")]
    fn a_row_beyond_the_context_is_in_no_cache() {
        assert_eq!([(0, 0), (1, 0), (1, 7)].map(|(cache, row)| cache_row(cache, row, 8) / KV_ROW), [0, 8, 15]);
        cache_row(1, 8, 8);
    }

    #[test]
    fn an_error_keeps_its_text() {
        assert_eq!(String::from(BatchError::Capacity("full".into())), "full");
    }
}
