//! Command-line entries for Drama 3: text and reference codes in, audio codes out.

use fuego_drama3::{
    build_prompt, Drama3Config, Drama3Runner, Frame, Prompt, SamplerParams, Sampled, SpokenPart, CODEBOOK_SIZE, NUM_CODEBOOKS,
};
use fuego_drama3::codec::{read_wav, wav_pcm16, Clip, ClipEncoder, ClipMode, ClipSamples, Codec, StreamState, DECODER_WINDOW, FRAME_SAMPLES, MAX_CLIP_BYTES, MAX_FRAMES, SAMPLE_RATE};
use fuego_drama3::files::read_model_file;
use fuego_drama3::record::{sha256, sound_record, Heard, Made, Take};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;

pub const MAX_NEW_FRAMES: usize = 2048;
/// Largest JSON file read, and the most that all codes files of one request may have together. The longest
/// request there can be is far smaller. It limits the bytes read, not the memory of the values parsed from them.
const MAX_JSON_BYTES: usize = 32 << 20;
/// Both sides add the same exact products in FP32, in a different order.
const MAX_PRODUCT_DIFFERENCE: f64 = 1e-5;
/// A block rounds to BF16 (up to 3.9e-3 per value), so the order of a sum can flip a last bit. Every
/// block may differ by the first number. One that amplifies last bits may differ by what a few last bits
/// of its input change, up to the second, which still refuses a block whose scale is wrong by 2%.
const MAX_BLOCK_DIFFERENCE: (f64, f64) = (1e-3, 1e-2);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpokenFile {
    text: String,
    /// JSON file relative to the request file: ten lists of codes, or an earlier take from `drama3`.
    codes: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Request {
    text: String,
    #[serde(default)]
    references: Vec<SpokenFile>,
    #[serde(default)]
    earlier_takes: Vec<SpokenFile>,
    #[serde(default)]
    seed: u64,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i32>,
    #[serde(default)]
    greedy: bool,
    max_new_frames: Option<usize>,
}

impl Request {
    pub(crate) fn sampler(&self) -> SamplerParams {
        let d = SamplerParams::with_seed(self.seed);
        SamplerParams {
            seed: self.seed,
            temperature: self.temperature.unwrap_or(d.temperature),
            top_p: self.top_p.unwrap_or(d.top_p),
            top_k: self.top_k.unwrap_or(d.top_k),
            greedy: self.greedy as i32,
        }
    }

    pub(crate) fn has_clip(&self) -> bool {
        !self.references.is_empty()
    }

    /// The prompt, and what its references and its earlier takes were read from.
    pub(crate) fn prompt(&self, base: &Path, cfg: &Drama3Config, tokenizer: &Tokenizer) -> Result<(Prompt, Vec<Heard>, Vec<Heard>), String> {
        let [(references, clips), (earlier_takes, takes)] = self.spoken(base)?;
        let prompt = build_prompt(&self.text, &references, &earlier_takes, cfg.semantic_begin, &|s| {
            Ok(tokenizer.encode(s, true).map_err(|e| format!("tokenize: {e}"))?.get_ids().to_vec())
        })?;
        Ok((prompt, clips, takes))
    }

    /// The references and the earlier takes. All their files together may have `MAX_JSON_BYTES`.
    fn spoken(&self, base: &Path) -> Result<[(Vec<SpokenPart>, Vec<Heard>); 2], String> {
        let mut left = MAX_JSON_BYTES;
        Ok([read_spoken(base, &self.references, &mut left)?, read_spoken(base, &self.earlier_takes, &mut left)?])
    }
}

/// Takes the bytes it reads off `left`.
fn read_spoken(base: &Path, parts: &[SpokenFile], left: &mut usize) -> Result<(Vec<SpokenPart>, Vec<Heard>), String> {
    let mut spoken = Vec::new();
    let mut heard = Vec::new();
    for p in parts {
        let path = base.join(&p.codes);
        let fail = |e: String| format!("{}: {e}", path.display());
        let bytes = read_at_most(&path, *left)?;
        *left -= bytes.len();
        let mut value: Value = serde_json::from_slice(&bytes).map_err(|e| fail(e.to_string()))?;
        if value.is_object() {
            value = value["codes"].take();
        }
        let codes = serde_json::from_value(value).map_err(|e| fail(format!("no lists of codes: {e}")))?;
        spoken.push(SpokenPart { transcript: p.text.clone(), codes });
        heard.push(Heard { text: p.text.clone(), codes: p.codes.clone(), sha256: sha256(&bytes) });
    }
    Ok((spoken, heard))
}

pub(crate) fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    serde_json::from_slice(&read_at_most(path, MAX_JSON_BYTES)?).map_err(|e| format!("{}: {e}", path.display()))
}

/// The content of a file, which may not have more than `most` bytes; nothing is read past them, also when the
/// file grows meanwhile.
fn read_at_most(path: &Path, most: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    let read = std::fs::File::open(path).and_then(|f| f.take(most as u64 + 1).read_to_end(&mut bytes));
    match read {
        Err(e) => Err(format!("read {}: {e}", path.display())),
        Ok(n) if n > most => Err(format!("{}: more than the {most} bytes accepted here", path.display())),
        Ok(_) => Ok(bytes),
    }
}

/// Writes `path` whole or not at all: a new file beside it first, then renamed over it. So a link there is
/// replaced and never followed. A device or a pipe is written directly.
pub(crate) fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    write_all(&[(path, bytes)])
}

/// `write` for files that belong together: none is put in its place before all are written.
fn write_all(files: &[(&Path, &[u8])]) -> Result<(), String> {
    let mut staged = Vec::new();
    let written = files.iter().try_for_each(|&(path, bytes)| {
        if path.metadata().is_ok_and(|m| !m.is_file() && !m.is_dir()) {
            return std::fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()));
        }
        staged.push((stage(path, bytes)?, path));
        Ok(())
    });
    let mut in_place = 0;
    let placed = written.and_then(|_| staged.iter().try_for_each(|(new, path)| {
        std::fs::rename(new, path).map_err(|e| format!("write {}: {e}", path.display()))?;
        in_place += 1;
        Ok(())
    }));
    if placed.is_err() {
        for (i, (new, path)) in staged.iter().enumerate() {
            let _ = std::fs::remove_file(if i < in_place { path } else { new.as_path() });
        }
    }
    placed
}

/// The bytes in a new file beside `path`, for renaming.
fn stage(path: &Path, bytes: &[u8]) -> Result<PathBuf, String> {
    let name = path.file_name().ok_or_else(|| format!("write {}: not a file name", path.display()))?;
    let staged = path.with_file_name(format!(".{}.{}.part", name.to_string_lossy(), std::process::id()));
    let _ = std::fs::remove_file(&staged);
    let written = std::fs::File::create_new(&staged).and_then(|mut f| f.write_all(bytes));
    written.map_err(|e| { let _ = std::fs::remove_file(&staged); format!("write {}: {e}", staged.display()) })?;
    Ok(staged)
}

/// Removes an earlier output before the work begins, so that nobody takes it for the new one.
pub(crate) fn clear_output(out: &Path, inputs: &[impl AsRef<Path>]) -> Result<(), String> {
    clear_outputs(&[out], inputs)
}

/// `clear_output` for several outputs: none is removed before all are checked.
fn clear_outputs(outs: &[&Path], inputs: &[impl AsRef<Path>]) -> Result<(), String> {
    outs.iter().try_for_each(|out| check_output(out, inputs))?;
    outs.iter().try_for_each(|out| remove_output(out))
}

/// Refuses an output that is an input, by whatever name. An input that is a directory stands for everything in
/// it and its subdirectories and, where a file there is a link, for the file behind it: Hugging Face keeps the
/// model files that way.
fn check_output(out: &Path, inputs: &[impl AsRef<Path>]) -> Result<(), String> {
    match out.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("{}: {e}", out.display())),
        Ok(_) => {}
    }
    if out.is_dir() {
        return Err(format!("{} is a directory; the output is a file", out.display()));
    }
    let real = out.canonicalize().ok(); // none for a link to nothing
    let folder = out.parent().map(|p| if p.as_os_str().is_empty() { Path::new(".") } else { p }).and_then(|p| p.canonicalize().ok());
    let is_input = |p: PathBuf| {
        let inside = folder.as_ref().is_some_and(|folder| folder.starts_with(&p));
        Some(&p) == real.as_ref() || p.is_dir() && (inside || real.as_ref().is_some_and(|real| holds(p, real)))
    };
    if inputs.iter().filter_map(|p| p.as_ref().canonicalize().ok()).any(is_input) {
        return Err(format!("{} is an input of this command; choose another --out", out.display()));
    }
    Ok(())
}

/// Whether `file` is in `dir` or below it, or behind a link there. Both are resolved paths.
fn holds(dir: PathBuf, file: &Path) -> bool {
    let (mut seen, mut next) = (vec![dir], 0);
    while next < seen.len() {
        for entry in seen[next].read_dir().into_iter().flatten().flatten() {
            let Ok(path) = entry.path().canonicalize() else { continue };
            if path == file {
                return true;
            }
            // Links can lead in a circle.
            if path.is_dir() && !seen.contains(&path) {
                seen.push(path);
            }
        }
        next += 1;
    }
    false
}

/// Removes a file, or a link to a file or to nothing.
fn remove_output(out: &Path) -> Result<(), String> {
    let Ok(there) = out.symlink_metadata() else { return Ok(()) };
    if there.is_file() || there.is_symlink() && out.metadata().map_or(true, |m| m.is_file()) {
        std::fs::remove_file(out).map_err(|e| format!("remove {}: {e}", out.display()))?;
    }
    Ok(())
}

/// What a command reads for a list of requests: the model directory, the request file and the codes files it names.
pub(crate) fn inputs_of(model_dir: &str, request: &str, requests: &[Request]) -> Vec<PathBuf> {
    let codes = requests.iter().flat_map(|r| r.references.iter().chain(&r.earlier_takes)).map(|p| base_of(request).join(&p.codes));
    [model_dir, request].map(PathBuf::from).into_iter().chain(codes).collect()
}

pub(crate) fn load_tokenizer(model_dir: &str) -> Result<Tokenizer, String> {
    Tokenizer::from_bytes(read_model_file(model_dir, "tokenizer.json")?).map_err(|e| format!("tokenizer.json: {e}"))
}

pub(crate) fn base_of(path: &str) -> &Path {
    Path::new(path).parent().unwrap_or(Path::new("."))
}

/// Frames a request may generate. An explicit limit that does not fit is an error, not a cut.
pub(crate) fn frame_limit(requested: Option<usize>, prompt_rows: usize, max_seq: usize) -> Result<usize, String> {
    let room = max_seq.saturating_sub(prompt_rows);
    match requested {
        _ if room == 0 => Err(format!("a prompt of {prompt_rows} rows leaves no room for frames; the context is {max_seq}")),
        None => Ok(room.min(MAX_NEW_FRAMES)),
        Some(n) if n == 0 || n > MAX_NEW_FRAMES => Err(format!("the limit must be 1 to {MAX_NEW_FRAMES} new frames; got {n}")),
        Some(n) if n > room => Err(format!("{prompt_rows} prompt rows and {n} new frames do not fit the context of {max_seq}")),
        Some(n) => Ok(n),
    }
}

/// The prompt rows a reference run used. Its system turn ends with "<|im_end|>\n", two tokens, and
/// <|im_end|> is also the end-of-speech id.
fn dumped_prompt(dir: &Path, eos: i32) -> Result<Prompt, String> {
    let rows: Vec<Frame> = read_json(&dir.join("prompt.json"))?;
    let end = rows.iter().position(|r| r[0] == eos).ok_or("prompt.json has no system turn")?;
    Ok(Prompt { reference_rows: (end + 2).min(rows.len()), rows })
}

/// The last line of a check that found nothing wrong. Every check leaves something out and names it here, so that nobody takes
/// it for checked.
pub(crate) fn last_line(compared: &str, left_out: &[String]) -> String {
    format!("PASS  {compared}; left out: {}", left_out.join("; "))
}

/// `compared`, and the optional path that was used for it: it says nothing about the usual one.
pub(crate) fn by_way_of(compared: String, optional: Option<&str>) -> String {
    match optional {
        Some(path) => format!("{compared}, with {path}, which is optional: this does not check the usual way"),
        None => compared,
    }
}

const FLOAT32: &str = "the decoder's convolutions in float32";

/// Draws and appends frames until end of speech or `limit`.
pub(crate) fn generate(runner: &mut Drama3Runner, params: &SamplerParams, limit: usize) -> Result<(Vec<Frame>, bool), String> {
    go_on(runner, params, 0, limit)
}

/// `generate` for a line that has `made` frames already.
fn go_on(runner: &mut Drama3Runner, params: &SamplerParams, made: usize, limit: usize) -> Result<(Vec<Frame>, bool), String> {
    let mut frames = Vec::with_capacity(limit - made);
    for i in made..limit {
        let frame = runner.sample(params, i as u32, None)?.frame;
        if frame[0] == runner.cfg().eos {
            return Ok((frames, true));
        }
        frames.push(frame);
        runner.advance(&[frame])?;
    }
    Ok((frames, false))
}

/// `drama3 --model-dir DIR --request request.json --out take.json`
pub fn run(model_dir: &str, request: &str, out: &str, max_seq: usize) -> Result<(), String> {
    let r: Request = read_json(Path::new(request))?;
    clear_output(Path::new(out), &inputs_of(model_dir, request, std::slice::from_ref(&r)))?;
    let params = r.sampler();
    params.validate()?;
    let (prompt, references, earlier_takes) = r.prompt(base_of(request), &Drama3Config::load(model_dir)?, &load_tokenizer(model_dir)?)?;
    let n = prompt.rows.len();
    let limit = frame_limit(r.max_new_frames, n, max_seq)?;
    let t = Instant::now();
    let mut runner = Drama3Runner::load(model_dir, max_seq)?;
    let load_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    runner.prefill(&prompt)?;
    let prefill_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let (frames, ended) = generate(&mut runner, &params, limit)?;
    let decode_s = t.elapsed().as_secs_f64();
    let finish = if ended { "stop" } else { "length" };
    let take = Take {
        text: &r.text, references: &references, earlier_takes: &earlier_takes, prompt: &prompt, params: &params, frame_limit: limit, max_seq,
        made: Made::alone_or_redone(&r.text, &earlier_takes), frames: &frames, ended,
    };
    write(Path::new(out), take.record().to_string().as_bytes())?;
    println!(
        "drama3: load {load_s:.1} s, prefill {n} rows {:.1} ms, {} frames {:.2} ms/frame, finish {finish}",
        prefill_s * 1e3, frames.len(), decode_s * 1e3 / frames.len().max(1) as f64
    );
    Ok(())
}

/// `drama3-prompt --request cases.json --out rows.json`: prompt rows of a list of requests,
/// without a GPU, for comparison with the reference's prompt builder.
pub fn run_prompt(model_dir: &str, request: &str, out: &str) -> Result<(), String> {
    let cases: Vec<Request> = read_json(Path::new(request))?;
    if cases.is_empty() {
        return Err(format!("{request}: no requests"));
    }
    clear_output(Path::new(out), &inputs_of(model_dir, request, &cases))?;
    let (cfg, tokenizer) = (Drama3Config::load(model_dir)?, load_tokenizer(model_dir)?);
    let rows: Vec<_> = cases.iter().map(|c| match c.prompt(base_of(request), &cfg, &tokenizer) {
        Ok((p, _, _)) => json!({"rows": p.rows}),
        Err(e) => json!({"error": e}),
    }).collect();
    write(Path::new(out), json!(rows).to_string().as_bytes())
}

/// `drama3-parity` appends every reference frame to the prompt. It needs two of them: lines have as many frames at most, and
/// stop in the middle to save their state.
fn parity_room(prompt_rows: usize, frames: usize, max_seq: usize) -> Result<(), String> {
    if frames < 2 {
        return Err(format!("frames.json has {frames} frames; with fewer than 2 nothing is compared"));
    }
    let rows = prompt_rows + frames;
    if rows > max_seq {
        return Err(format!("{prompt_rows} prompt rows and {frames} reference frames need a context of {rows}; --max-seq is {max_seq}"));
    }
    Ok(())
}

/// The last line of `drama3-parity`. For each seed: the frames of its line, and whether the line still spoke when its state was
/// to be saved in the middle.
fn parity_result(seeds: &[(usize, bool)]) -> Result<String, String> {
    let ended: Vec<usize> = seeds.iter().enumerate().filter(|(_, s)| !s.1).map(|(i, _)| i + 1).collect();
    if ended.len() == seeds.len() {
        return Err("no line spoke long enough to save its state in mid-speech; use more reference frames or another prompt".into());
    }
    let mut left_out = vec!["the reference's frames and logits, which are only written for a comparison outside".to_string()];
    if !ended.is_empty() {
        left_out.push(format!("a state in mid-speech for seeds {ended:?}, whose lines ended before it"));
    }
    Ok(last_line(&format!("{} frames of {} seeds after restored states", seeds.iter().map(|s| s.0).sum::<usize>(), seeds.len()), &left_out))
}

/// `drama3-parity --request DIR --out DIR`: reads prompt.json (rows) and frames.json (the
/// reference's greedy frames), writes every intermediate result of the prefill and all
/// teacher-forced logits, then checks snapshots and measures the frame time.
pub fn run_parity(model_dir: &str, input: &str, out: &str, max_seq: usize) -> Result<(), String> {
    let (input, out) = (Path::new(input), Path::new(out));
    let frames: Vec<Frame> = read_json(&input.join("frames.json"))?;
    let greedy = SamplerParams::greedy();
    let prompt = dumped_prompt(input, Drama3Config::load(model_dir)?.eos)?;
    parity_room(prompt.rows.len(), frames.len(), max_seq)?;
    let t = Instant::now();
    let mut runner = Drama3Runner::load(model_dir, max_seq)?;
    println!("load {:.1} s", t.elapsed().as_secs_f64());

    // The packed one-row products against the plain ones, on the real weights and state.
    runner.prefill(&prompt)?;
    let check = runner.check_row_products(model_dir)?;
    write(&out.join("rows.txt"), format!("{check:#?}").as_bytes())?;
    let product = check.products.iter().map(|p| p.1).fold(0.0, f64::max);
    let block = check.blocks.iter().map(|p| p.1).fold(0.0, f64::max);
    println!(
        "packed one-row products against plain ones: {} matrices, largest relative difference {product:.1e}; {} blocks, {block:.1e}",
        check.products.len(), check.blocks.len()
    );
    let mut bad: Vec<String> = check.products.iter().filter(|p| !(p.1 <= MAX_PRODUCT_DIFFERENCE)).map(|p| format!("{} {:.1e}", p.0, p.1)).collect();
    let (low, high) = MAX_BLOCK_DIFFERENCE;
    bad.extend(check.blocks.iter().filter(|p| !(p.1 <= p.2.clamp(low, high))).map(|p| format!("{} {:.1e}, last bits {:.1e}", p.0, p.1, p.2)));
    bad.extend(check.misplaced.iter().map(|name| format!("{name} is not added exactly")));
    if !bad.is_empty() {
        return Err(format!("the packed one-row products are wrong: {}", bad.join("; ")));
    }

    runner.trace = Some(Default::default());
    runner.prefill(&prompt)?;
    for (name, bytes) in runner.trace.take().unwrap() {
        write(&out.join(format!("prefill.{name}.bin")), &bytes)?;
    }
    runner.trace = Some(Default::default());
    let mut forced: Vec<Sampled> = Vec::new();
    for (i, f) in frames.iter().enumerate() {
        forced.push(runner.sample(&greedy, i as u32, Some(f))?);
        runner.advance(&[*f])?;
    }
    for (name, bytes) in runner.trace.take().unwrap() {
        write(&out.join(format!("forced.{name}.bin")), &bytes)?;
    }
    let forced: Vec<_> = forced.iter().map(|s| json!({"frame": s.frame, "top2": s.top2})).collect();
    write(&out.join("forced.json"), json!(forced).to_string().as_bytes())?;
    // Free running: every frame follows the engine's own codes.
    runner.prefill(&prompt)?;
    let (free, _) = generate(&mut runner, &greedy, frames.len())?;
    write(&out.join("free.json"), json!(free).to_string().as_bytes())?;

    // Tracing runs every kernel directly; without it the one-row passes replay captured graphs.
    let mut runs = Vec::new();
    for trace in [None, Some(Default::default())] {
        runner.prefill(&prompt)?;
        runner.trace = trace;
        let mut drawn = Vec::new();
        for i in 0..frames.len().min(16) {
            let sampled = runner.sample(&greedy, i as u32, None)?;
            let frame = sampled.frame;
            drawn.push(sampled);
            if frame[0] == runner.cfg().eos {
                break;
            }
            runner.advance(&[frame])?;
        }
        runner.trace = None;
        runs.push(drawn);
    }
    if runs[0] != runs[1] {
        return Err("captured graphs gave other codes or logits than direct launches".into());
    }
    if runs[0].len() < 2 {
        return Err("the greedy line ends with its first draw, so no frame after an appended one was compared; use another prompt".into());
    }
    println!("captured graphs equal direct launches: {} frames with their top logits", runs[0].len());

    // Sampled, because greedy output could hide a state that is slightly off.
    let limit = frames.len();
    let half = limit / 2;
    let same = |a: &[Frame], b: &[Frame]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let (mut saved, mut seeds) = (None, Vec::new());
    for seed in 1..=3 {
        let params = SamplerParams::with_seed(seed);
        runner.prefill(&prompt)?;
        let (fresh, _) = generate(&mut runner, &params, limit)?;
        if saved.is_none() {
            let voice = runner.voice(&prompt)?;
            runner.resume(&voice, &prompt)?;
            saved = Some((voice, runner.snapshot()?));
        }
        let (voice, after_prompt) = saved.as_ref().unwrap();
        runner.resume(voice, &prompt)?;
        let (a, _) = generate(&mut runner, &params, limit)?;
        runner.restore(after_prompt)?;
        let (mut b, ended) = generate(&mut runner, &params, half)?;
        // Nothing follows the end of a line.
        if !ended {
            let in_speech = runner.snapshot()?;
            runner.reset();
            runner.restore(&in_speech)?;
            b.extend(go_on(&mut runner, &params, half, limit)?.0);
        }
        seeds.push((fresh.len(), !ended));
        println!(
            "seed {seed}: {} fresh frames; equal after restoring at row {} ({} MB): {}, at row {}{}: {}",
            fresh.len(), prompt.reference_rows, voice.device_bytes() >> 20, same(&fresh, &a), prompt.rows.len(),
            if ended { ", not in mid-speech" } else { " and again in mid-speech" }, same(&fresh, &b)
        );
        if a != fresh || b != fresh {
            return Err("a restored state did not continue like a fresh run".into());
        }
    }
    drop(saved);
    println!("{}", parity_result(&seeds)?);
    Ok(())
}

/// `drama3-bench --request DIR --out FILE`: prefill and frame times on prompt.json. Hold the GPU alone.
pub fn run_bench(model_dir: &str, input: &str, out: &str, max_seq: usize) -> Result<(), String> {
    clear_output(Path::new(out), &[PathBuf::from(model_dir), Path::new(input).join("prompt.json")])?;
    const FRAMES: usize = 128;
    let t = Instant::now();
    let mut runner = Drama3Runner::load(model_dir, max_seq)?;
    let load_s = t.elapsed().as_secs_f64();
    let prompt = dumped_prompt(Path::new(input), runner.cfg().eos)?;
    let params = SamplerParams::with_seed(1);
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let median = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    let (mut prefills, mut samples, mut advances) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..5 {
        let t = Instant::now();
        runner.prefill(&prompt)?;
        prefills.push(ms(t));
    }
    for i in 0..FRAMES {
        let t = Instant::now();
        let f = runner.sample(&params, i as u32, None)?.frame;
        samples.push(ms(t));
        let t = Instant::now();
        runner.advance(&[f])?;
        advances.push(ms(t));
    }
    let frame = samples.iter().zip(&advances).map(|(a, b)| a + b).collect();
    let result = json!({
        "load_s": load_s, "prompt_rows": prompt.rows.len(), "prefill_ms": median(prefills),
        "frame_ms": median(frame), "tower_and_sampling_ms": median(samples), "backbone_ms": median(advances),
    });
    println!("{result}");
    write(Path::new(out), result.to_string().as_bytes())
}

#[derive(Deserialize)]
struct CodesFile {
    /// Ten lists of codes, as written by `drama3`.
    codes: Vec<Vec<u16>>,
}

fn read_codes(path: &Path) -> Result<Vec<[u16; NUM_CODEBOOKS]>, String> {
    codec_frames(&read_json::<CodesFile>(path)?.codes).map_err(|e| format!("{}: {e}", path.display()))
}

fn codec_frames(books: &[Vec<u16>]) -> Result<Vec<[u16; NUM_CODEBOOKS]>, String> {
    if books.len() != NUM_CODEBOOKS || books.iter().any(|b| b.len() != books[0].len()) {
        return Err(format!("expected {NUM_CODEBOOKS} lists of codes of equal length"));
    }
    if books[0].is_empty() {
        return Err("no frames".into());
    }
    if books[0].len() > MAX_FRAMES {
        return Err(format!("{} frames; the codec takes at most {MAX_FRAMES}", books[0].len()));
    }
    if let Some(code) = books.iter().flatten().find(|&&c| c as usize >= CODEBOOK_SIZE) {
        return Err(format!("code {code} is not one the model can draw; codes are below {CODEBOOK_SIZE}"));
    }
    Ok((0..books[0].len()).map(|t| std::array::from_fn(|c| books[c][t])).collect())
}

/// `drama3-wav --model-dir CODEC_DIR --request codes.json --out x.wav`: sound of the codes that
/// `drama3` wrote. x.wav.json records what the sound was made from. CODEC_DIR is written by
/// crates/drama3/scripts/drama3_codec_to_safetensors.py.
pub fn run_wav(codec_dir: &str, request: &str, out: &str) -> Result<(), String> {
    let record = format!("{out}.json");
    clear_outputs(&[Path::new(out), Path::new(&record)], &[request, codec_dir])?;
    let bytes = read_at_most(Path::new(request), MAX_JSON_BYTES)?;
    let codes: CodesFile = serde_json::from_slice(&bytes).map_err(|e| format!("{request}: {e}"))?;
    let frames = codec_frames(&codes.codes).map_err(|e| format!("{request}: {e}"))?;
    let t = Instant::now();
    let mut codec = Codec::load(codec_dir)?;
    let load_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let samples = codec.decode(&frames)?;
    let decode_ms = t.elapsed().as_secs_f64() * 1e3;
    let wav = wav_pcm16(&samples, SAMPLE_RATE);
    let name = Path::new(request).file_name().unwrap_or_default().to_string_lossy();
    let sound = sound_record(&name, &sha256(&bytes), samples.len(), &wav);
    write_all(&[(Path::new(out), &wav), (Path::new(&record), sound.to_string().as_bytes())])?;
    println!(
        "drama3-wav: load {load_s:.1} s, {} frames, {:.2} s of sound decoded in {decode_ms:.1} ms",
        frames.len(), samples.len() as f64 / SAMPLE_RATE as f64
    );
    Ok(())
}

type Codes = Vec<[u16; NUM_CODEBOOKS]>;

/// Every NAME.`extension` in a directory, by name. Fewer than `least` are an error: a check of nothing would pass.
fn files_in(input: &str, extension: &str, least: usize) -> Result<Vec<PathBuf>, String> {
    let fail = |e: std::io::Error| format!("read {input}: {e}");
    let mut paths = std::fs::read_dir(input).map_err(fail)?.map(|e| e.map(|e| e.path())).collect::<Result<Vec<_>, _>>().map_err(fail)?;
    paths.retain(|p| p.extension().is_some_and(|e| e == extension));
    if paths.len() < least {
        return Err(format!("{input}: {} files NAME.{extension}; needs at least {least}", paths.len()));
    }
    paths.sort();
    Ok(paths)
}

/// Name and codes of every NAME.json in a directory, shortest first. At least two, so that one can follow another.
fn read_cases(input: &str) -> Result<Vec<(String, Codes)>, String> {
    let mut cases = Vec::new();
    for path in files_in(input, "json", 2)? {
        cases.push((path.file_stem().unwrap().to_string_lossy().into_owned(), read_codes(&path)?));
    }
    cases.sort_by_key(|(_, f)| f.len());
    Ok(cases)
}

/// Whether the two longest of these lines, which come shortest first, have the frames that `drama3-stream-check` needs:
/// two pieces of 17 to measure a call after the first one, and one piece of 4.
fn enough_to_stream(frames: &[usize]) -> Result<(), String> {
    match frames {
        [.., second, first] if *first >= 2 * 17 && *second >= 4 => Ok(()),
        [.., second, first] => Err(format!("the two longest lines have {first} and {second} frames; the check needs at least 34 and 4")),
        _ => Err("the check needs two lines".into()),
    }
}

/// `frames` cut into pieces of these sizes, over and over.
fn pieces<'a>(frames: &'a [[u16; NUM_CODEBOOKS]], sizes: &'a [usize]) -> impl Iterator<Item = &'a [[u16; NUM_CODEBOOKS]]> {
    let (mut rest, mut sizes) = (frames, sizes.iter().cycle());
    std::iter::from_fn(move || {
        let (piece, after) = rest.split_at((*sizes.next()?).min(rest.len()));
        rest = after;
        (!piece.is_empty()).then_some(piece)
    })
}

fn joined(codec: &mut Codec, frames: &[[u16; NUM_CODEBOOKS]], sizes: &[usize]) -> Result<Vec<f32>, String> {
    let (mut stream, mut samples) = (codec.stream(), Vec::new());
    for piece in pieces(frames, sizes) {
        samples.extend(codec.decode_next(&mut stream, piece)?);
    }
    Ok(samples)
}

/// Relative difference between a stream decoded with others and alone; both round, in FP16.
const MAX_TOGETHER_DIFFERENCE: f64 = 2e-3;

/// Whether all these differences are within `MAX_TOGETHER_DIFFERENCE`. Two silent sounds and one with NaN give NaN, which is not.
fn all_near(differences: &[f64]) -> bool {
    !differences.is_empty() && differences.iter().all(|&d| d < MAX_TOGETHER_DIFFERENCE)
}

/// The last block that is float32 in both programs, and the most that pieces may differ from the whole there. The
/// rounding grows with the length of a line.
const LAST_FLOAT32_BLOCK: (&str, f64) = ("upsample.1", 1e-5);
/// The same for the sound, whose convolutions round in FP16: twice the largest of 540 measured sounds.
const MAX_SOUND_DIFFERENCE: f64 = 0.0068;
/// -50 dB. A sound with a lower RMS counts as this loud, so that rounding in near silence is not a large difference.
const LEAST_SOUND_RMS: f64 = 0.0031622776601683794;

/// RMS of the difference over the RMS of the whole. NaN if the sounds are empty or not equally long.
fn sound_difference(whole: &[f32], pieces: &[f32]) -> f64 {
    if whole.len() != pieces.len() {
        return f64::NAN;
    }
    let rms = |squares: f64| (squares / whole.len() as f64).sqrt();
    let error = rms(whole.iter().zip(pieces).map(|(&w, &p)| (w as f64 - p as f64).powi(2)).sum());
    error / rms(whole.iter().map(|&w| (w as f64).powi(2)).sum()).max(LEAST_SOUND_RMS)
}

/// What of a line in pieces is not within its limit. `blocks` has the difference of each block; a missing one, or one
/// that is not a number, is not within.
fn over_limits(line: &str, blocks: &serde_json::Map<String, Value>, sound: f64) -> Vec<String> {
    let (block, most) = LAST_FLOAT32_BLOCK;
    [(block, blocks.get(block).and_then(Value::as_f64), most), ("the sound", Some(sound), MAX_SOUND_DIFFERENCE)].into_iter()
        .filter(|&(_, difference, most)| !difference.is_some_and(|d| d <= most))
        .map(|(what, difference, most)| format!("{line}: {what} differs from the whole by {:.1e}, limit {most:e}", difference.unwrap_or(f64::NAN)))
        .collect()
}

/// `drama3-stream-check[-f32] --model-dir CODEC_DIR --request DIR --out DIR`: decodes every NAME.json with
/// codes in DIR as a whole and in pieces. The longest needs 34 frames and the next 4. Writes the samples (NAME.whole.bin and NAME.PIECES.bin,
/// float32) and per block the relative RMS of the joined pieces against the whole (blocks.json). Checks that
/// `upsample.1` and the sound are within their limits for every line and all PIECES, and that streams do not touch
/// each other, and measures. Hold the GPU alone for the times; with STREAM_ALONE set, the longest part of a whole
/// line has to be shorter than a frame.
pub fn run_stream_check(codec_dir: &str, input: &str, out: &str, float32: bool) -> Result<(), String> {
    clear_output(&Path::new(out).join("blocks.json"), &[Path::new(input).join("blocks.json")])?;
    const PIECES: [(&str, &[usize]); 5] = [("1", &[1]), ("4", &[4]), ("5", &[5]), ("17", &[17]), ("mixed", &[3, 1, 130, 17, 2, 64, 5])];
    let cases = read_cases(input)?;
    enough_to_stream(&cases.iter().map(|(_, frames)| frames.len()).collect::<Vec<_>>()).map_err(|e| format!("{input}: {e}"))?;
    let raw = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut codec = if float32 { Codec::load_float32(codec_dir)? } else { Codec::load(codec_dir)? };
    let (mut blocks, mut over, mut largest) = (serde_json::Map::new(), Vec::new(), 0.0f64);
    for (name, frames) in &cases {
        codec.trace = Some(Default::default());
        let sound = codec.decode(frames)?;
        let whole = codec.trace.take().unwrap();
        write(&Path::new(out).join(format!("{name}.whole.bin")), &raw(&sound))?;
        for (label, sizes) in PIECES {
            codec.trace = Some(Default::default());
            let samples = joined(&mut codec, frames, sizes)?;
            let trace = codec.trace.take().unwrap();
            write(&Path::new(out).join(format!("{name}.{label}.bin")), &raw(&samples))?;
            let mut errors = serde_json::Map::new();
            for (block, w) in &whole {
                let v = trace.get(block).filter(|v| v.len() == w.len()).ok_or(format!("{name} in pieces of {label}: {block} has another size"))?;
                let square = |x: f32| x as f64 * x as f64;
                let (error, size) = v.iter().zip(w).fold((0.0, 0.0), |(e, s), (&v, &w)| (e + square(v - w), s + square(w)));
                errors.insert(block.clone(), json!((error / size).sqrt()));
            }
            let (line, difference) = (format!("{name}.{label}"), sound_difference(&sound, &samples));
            over.extend(over_limits(&line, &errors, difference));
            largest = largest.max(difference);
            blocks.insert(line, errors.into());
        }
    }
    write(&Path::new(out).join("blocks.json"), json!(blocks).to_string().as_bytes())?;

    let [.., (_, second), (_, first)] = &cases[..] else { unreachable!("read_cases gives two at least") };
    let (timed, compared) = (std::env::var_os("STREAM_ALONE").is_some(), format!("{} lines in pieces and whole, streams of the two longest", cases.len()));
    let (mixed, fives): (&[usize], &[usize]) = (PIECES[4].1, PIECES[2].1);
    let alone = [joined(&mut codec, first, mixed)?, joined(&mut codec, second, fives)?];
    let mut failed = Vec::new();
    let mut verdict = |what: &str, good: bool| {
        println!("{what}: {}", if good { "PASS" } else { "FAIL" });
        if !good {
            failed.push(what.to_string());
        }
    };
    println!("largest difference of the sound in pieces from the whole: {largest:.1e}");
    for what in &over {
        verdict(what, false);
    }
    verdict(&format!("every line in pieces of {} is within the limits of the whole", PIECES.map(|p| p.0).join(", ")), over.is_empty());
    let (mut a, mut b) = (pieces(first, mixed), pieces(second, fives));
    let (mut streams, mut samples) = ([codec.stream(), codec.stream()], [Vec::new(), Vec::new()]);
    loop {
        let next = [a.next(), b.next()];
        for (i, piece) in next.iter().enumerate() {
            if let Some(piece) = piece {
                samples[i].extend(codec.decode_next(&mut streams[i], piece)?);
            }
        }
        if next == [None, None] {
            break;
        }
        // Whole lines use the same buffers.
        codec.decode(&second[..3])?;
    }
    verdict("two streams in turn give the bytes of each alone", (0..2).all(|i| raw(&samples[i]) == raw(&alone[i])));
    let bytes = streams[0].bytes();
    drop(streams);
    let mut cut = codec.stream();
    codec.decode_next(&mut cut, &first[..first.len().min(150)])?;
    drop(cut);
    verdict("a stream after a dropped one gives the bytes of the stream alone", raw(&joined(&mut codec, second, fives)?) == raw(&alone[1]));
    // A whole line with a stream, another line and a refused call in its pauses. The longest line there can be
    // shows how long a stream waits at most.
    let longest: Vec<_> = first.iter().chain(second).cycle().take(MAX_FRAMES).copied().collect();
    for (what, line) in [("a short line", &second[..second.len().min(100)]), ("a line", &first[..]), ("the longest line", &longest[..])] {
        let (plain, short) = (codec.decode(line)?, codec.decode(&second[..3])?);
        let (mut stream, mut rest, mut sound, mut others) = (codec.stream(), pieces(second, fives), Vec::new(), Ok(true));
        // Three streams in one call, one of them further on than the others.
        let start = |codec: &mut Codec| -> Result<Vec<StreamState>, String> {
            let mut streams: Vec<_> = (0..3).map(|_| codec.stream()).collect();
            codec.decode_next(&mut streams[1], &first[..7])?;
            Ok(streams)
        };
        let several = |codec: &mut Codec, streams: &mut [StreamState], step: usize| -> Result<Vec<f32>, String> {
            let mut call: Vec<_> = streams.iter_mut().enumerate().map(|(i, st)| (st, &longest[step * 4 + i * 9..][..4])).collect();
            Ok(codec.decode_together(&mut call)?.concat())
        };
        let (mut trio, mut trio_sound) = (start(&mut codec)?, Vec::new());
        let (mut pauses, mut longest_part, mut since) = (0, 0.0f64, Instant::now());
        let made = codec.decode_with(line, |codec| {
            longest_part = longest_part.max(since.elapsed().as_secs_f64() * 1e3);
            pauses += 1;
            let mut work = || -> Result<bool, String> {
                trio_sound.extend(several(codec, &mut trio, pauses - 1)?);
                if let Some(piece) = rest.next() {
                    sound.extend(codec.decode_next(&mut stream, piece)?);
                }
                let refused = codec.decode_next(&mut codec.stream(), &longest.repeat(2)).is_err();
                Ok(refused && raw(&codec.decode(&second[..3])?) == raw(&short))
            };
            others = work().and_then(|good| others.clone().map(|before| before && good));
            since = Instant::now();
        })?;
        longest_part = longest_part.max(since.elapsed().as_secs_f64() * 1e3);
        println!("{what} of {} frames: {pauses} pauses, longest part {longest_part:.1} ms", line.len());
        if timed {
            let frame = FRAME_SAMPLES as f64 / SAMPLE_RATE as f64 * 1e3;
            verdict(&format!("{what}: a stream waits {longest_part:.1} ms at most, less than a frame of {frame:.1}"), longest_part < frame);
        }
        verdict(&format!("{what} gives its bytes with other work in its pauses"), raw(&made) == raw(&plain));
        verdict(&format!("{what}: a stream in its pauses gives the bytes of the stream alone"), !sound.is_empty() && raw(&sound) == raw(&alone[1][..sound.len()]));
        verdict(&format!("{what}: another line in its pauses gives its bytes"), others? && pauses > 0);
        let (mut trio, mut without) = (start(&mut codec)?, Vec::new());
        for step in 0..pauses {
            without.extend(several(&mut codec, &mut trio, step)?);
        }
        verdict(&format!("{what}: three streams in one call in its pauses give the bytes they give without it"), raw(&trio_sound) == raw(&without));
    }
    // Several streams in one call: other neighbors change no byte, and the sound is that of the stream alone.
    // `before` frames came one call at a time; past 127 the attention window is full. With `changing`, every
    // other call leaves out the first stream.
    let cases = [1, 4].into_iter().flat_map(|size| [2, 5, 12].map(|lines| (size, lines, 0, false)));
    for (size, lines, before, changing) in cases.chain([(1, 12, 130, true), (4, 5, 130, true)]) {
        let steps = if before > 0 { 48 } else { second.len().min(48) } / size;
        let own: Vec<_> = second.iter().chain(first).cycle().take(before + steps * size).copied().collect();
        let run = |codec: &mut Codec, other: usize| -> Result<Vec<Vec<f32>>, String> {
            let mut streams: Vec<_> = (0..lines).map(|_| codec.stream()).collect();
            let mut samples = vec![Vec::new(); lines];
            for (i, st) in streams.iter_mut().enumerate() {
                // Neighbors that have been speaking for a while, and differ from run to run.
                let history = if i % 3 == 1 { &own[..before] } else { &first[..(i * 37 + other * 11) % first.len().min(200)] };
                codec.decode_next(st, history)?;
            }
            for step in 0..steps {
                let theirs = |i: usize| (step * size + i * 5 + other * 17) % (first.len() - size);
                let left_out = usize::from(changing && step % 2 == 1);
                let mut call: Vec<_> = streams.iter_mut().enumerate().skip(left_out).map(|(i, st)| {
                    (st, if i % 3 == 1 { &own[before + step * size..][..size] } else { &first[theirs(i)..][..size] })
                }).collect();
                for (all, new) in samples.iter_mut().skip(left_out).zip(codec.decode_together(&mut call)?) {
                    all.extend(new);
                }
            }
            Ok(samples)
        };
        let (a, b) = (run(&mut codec, 0)?, run(&mut codec, 1)?);
        let whole = joined(&mut codec, &own, &[size])?.split_off(before * FRAME_SAMPLES);
        let same = (1..lines).step_by(3).all(|i| raw(&a[i]) == raw(&b[i]));
        let differ = raw(&a[0]) != raw(&b[0]);
        let power = |v: &mut dyn Iterator<Item = f64>| v.map(|x| x * x).sum::<f64>();
        let far: Vec<f64> = (1..lines).step_by(3).map(|i| {
            assert_eq!(a[i].len(), whole.len());
            (power(&mut a[i].iter().zip(&whole).map(|(x, y)| (x - y) as f64)) / power(&mut whole.iter().map(|&x| x as f64))).sqrt()
        }).collect();
        let what = format!("{lines} streams of {size}{}", if changing { format!(", after {before} frames, one stream in every other call") } else { String::new() });
        println!("{what}: largest difference from the stream alone {:.1e} of its sound", far.iter().copied().fold(0.0, f64::max));
        verdict(&format!("{what}: other neighbors change no byte"), same && differ);
        verdict(&format!("{what}: the sound of the stream alone"), all_near(&far));
    }
    let mut full = codec.stream();
    let last = vec![first[0]; MAX_FRAMES];
    codec.decode_next(&mut full, &last)?;
    verdict("a stream ends at the last position", codec.decode_next(&mut full, &last[..1]).is_err() && full.frames() == MAX_FRAMES);
    drop(full);

    println!("state of a stream: {bytes} bytes");
    let median = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); (v[v.len() / 2], v[v.len() * 95 / 100], v[v.len() - 1]) };
    for (lines, size) in [(1, 1), (1, 4), (4, 1), (12, 1), (12, 4)] {
        let (mut streams, mut ms) = ((0..lines).map(|_| codec.stream()).collect::<Vec<_>>(), Vec::new());
        for piece in first.chunks_exact(size).take(40) {
            let t = Instant::now();
            codec.decode_together(&mut streams.iter_mut().map(|st| (st, piece)).collect::<Vec<_>>())?;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        println!("{lines} streams of {size} frames a call: median {:.2} ms", median(&mut ms).0);
    }
    for size in [1, 4, 5, 17] {
        let (mut starts, mut ms) = (Vec::new(), Vec::new());
        for _ in 0..3 {
            let mut stream = codec.stream();
            for piece in first.chunks_exact(size) {
                let t = Instant::now();
                codec.decode_next(&mut stream, piece)?;
                if stream.frames() == size { starts.push(t.elapsed().as_secs_f64() * 1e3) } else { ms.push(t.elapsed().as_secs_f64() * 1e3) }
            }
        }
        let seconds = (size * FRAME_SAMPLES) as f64 / SAMPLE_RATE as f64;
        let ((mid, high, max), calls) = (median(&mut ms), ms.len());
        println!(
            "{size} frames a call: median {mid:.2} ms, 95% within {high:.2}, longest {max:.2} ({calls} calls), {:.2} ms per second of speech; first call with its memory {:.2} ms",
            mid / seconds, median(&mut starts).0
        );
    }
    if !failed.is_empty() {
        return Err(failed.join("; "));
    }
    let mut left_out = vec!["the blocks other than upsample.1, which are only written to blocks.json".to_string()];
    if first.len() < DECODER_WINDOW {
        left_out.push(format!("the end of the attention window, which needs a line of {DECODER_WINDOW} frames"));
    }
    if !timed {
        left_out.push("whether a stream waits less than a frame for a whole line, which needs STREAM_ALONE and the GPU alone".into());
    }
    println!("{}", last_line(&by_way_of(compared, float32.then_some(FLOAT32)), &left_out));
    Ok(())
}

/// `drama3-codec-check[-f32] --model-dir CODEC_DIR --request DIR --out DIR`: for every NAME.json with
/// codes in DIR, two at least, writes NAME.BLOCK.bin (float32) after each block, which has no verdict, checks that the
/// samples do not depend on earlier calls, and measures decoding. Hold the GPU alone for the times.
pub fn run_codec_check(codec_dir: &str, input: &str, out: &str, float32: bool) -> Result<(), String> {
    let cases = read_cases(input)?;
    let raw = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let t = Instant::now();
    let mut codec = if float32 { Codec::load_float32(codec_dir)? } else { Codec::load(codec_dir)? };
    println!("load {:.2} s", t.elapsed().as_secs_f64());
    let mut first = Vec::new();
    for (name, frames) in &cases {
        codec.trace = Some(Default::default());
        let samples = codec.decode(frames)?;
        for (block, values) in codec.trace.take().unwrap() {
            write(&Path::new(out).join(format!("{name}.{block}.bin")), &raw(&values))?;
        }
        write(&Path::new(out).join(format!("{name}.audio.bin")), &raw(&samples))?;
        first.push(samples);
    }
    // Longest first now, so every call follows a different one than before.
    for ((name, frames), samples) in cases.iter().zip(&first).rev() {
        let mut ms = Vec::new();
        for _ in 0..5 {
            let t = Instant::now();
            let again = codec.decode(frames)?;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            if raw(&again) != raw(samples) {
                return Err(format!("{name}: the samples depend on earlier calls"));
            }
        }
        ms.sort_by(f64::total_cmp);
        let seconds = samples.len() as f64 / SAMPLE_RATE as f64;
        println!(
            "{name}: {} frames, repeats identical, median {:.2} ms ({:.2} to {:.2}), {:.2} ms per second of speech",
            frames.len(), ms[2], ms[0], ms[4], ms[2] / seconds
        );
    }
    let left_out = "whether the output of each block and the samples are right, as they are only written for a comparison outside".to_string();
    println!("{}", last_line(&by_way_of(format!("the samples of {} lines do not depend on earlier calls", cases.len()), float32.then_some(FLOAT32)), &[left_out]));
    Ok(())
}

/// Ten lists of codes, one entry per frame: the form `drama3` reads references in.
fn code_lists(frames: &[[u16; NUM_CODEBOOKS]]) -> Vec<Vec<u16>> {
    (0..NUM_CODEBOOKS).map(|c| frames.iter().map(|f| f[c]).collect()).collect()
}

fn read_clip(path: &Path) -> Result<Clip, String> {
    read_wav(&read_at_most(path, MAX_CLIP_BYTES)?).map_err(|e| format!("{}: {e}", path.display()))
}

/// `drama3-encode --model-dir CODEC_DIR --request clip.wav --out codes.json`: codes of a voice clip,
/// for the `references` of a `drama3` request.
pub fn run_encode(codec_dir: &str, request: &str, out: &str) -> Result<(), String> {
    clear_output(Path::new(out), &[request, codec_dir])?;
    let samples = read_clip(Path::new(request))?.to_mono_44k();
    let mut codec = Codec::load(codec_dir)?;
    let t = Instant::now();
    let frames = codec.encode(&samples)?;
    write(Path::new(out), json!(code_lists(&frames)).to_string().as_bytes())?;
    println!(
        "drama3-encode: {:.2} s of sound, {} frames, loaded and encoded in {:.1} ms",
        samples.len() as f64 / SAMPLE_RATE as f64, frames.len(), t.elapsed().as_secs_f64() * 1e3
    );
    Ok(())
}

/// `drama3-encode-as-sglang --model-dir CODEC_DIR --bf16-encoder DIR --request DIR --out DIR`: for every NAME.wav in DIR the codes
/// SGLang-Omni gives, as NAME.json in the output directory, with the samples as NAME.f32, each clip twice and with the time of the second.
pub fn run_encode_as_sglang(codec_dir: &str, library: Option<&str>, input: &str, out: &str) -> Result<(), String> {
    let library = library.ok_or("needs --bf16-encoder")?;
    let paths = files_in(input, "wav", 1)?;
    let mode = ClipMode::open(Some(Path::new(library)))?;
    let encoder = ClipEncoder::start(codec_dir, &mode)?;
    let encode = |samples: &ClipSamples| {
        let (sent, codes) = std::sync::mpsc::channel();
        encoder.encode(samples.clone(), move |c| { let _ = sent.send(c); })?;
        codes.recv().map_err(|_| "a clip was not encoded".to_string())?
    };
    for path in &paths {
        let (name, samples) = (path.file_stem().unwrap_or_default().to_string_lossy(), mode.samples(&read_clip(path)?)?);
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        write(&Path::new(out).join(format!("{name}.f32")), &bytes)?;
        let frames = encode(&samples)?;
        let start = Instant::now();
        if encode(&samples)? != frames {
            return Err(format!("{name}: the second run gives other codes"));
        }
        println!("{name}: {} frames, {:.2} ms", frames.len(), start.elapsed().as_secs_f64() * 1e3);
        write(&Path::new(out).join(format!("{name}.json")), json!(code_lists(&frames)).to_string().as_bytes())?;
    }
    Ok(())
}

/// `drama3-encode-cost --model-dir CODEC_DIR --bf16-encoder DIR --request DIR --out FILE`: what the clip encoder that rounds as
/// SGLang-Omni costs against the exact one, for the first 12 clips of DIR by name, in turns: start, memory, samples, one clip, and
/// all 12 handed over at once. Needs the GPU alone.
pub fn run_encode_cost(codec_dir: &str, library: Option<&str>, input: &str, out: &str) -> Result<(), String> {
    let library = library.ok_or("needs --bf16-encoder")?;
    let free = || -> Result<f64, String> {
        let all = std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
        let line = all.lines().find_map(|l| l.strip_prefix("MemAvailable:")).ok_or("no MemAvailable")?;
        Ok(line.trim().trim_end_matches(" kB").parse::<f64>().map_err(|e| e.to_string())? / 1024.0)
    };
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let paths = files_in(input, "wav", 1)?;
    clear_output(Path::new(out), &[&paths[..], &[codec_dir, library].map(PathBuf::from)].concat())?;
    let clips = paths.iter().take(12).map(|p| read_clip(p)).collect::<Result<Vec<_>, _>>()?;
    if clips.len() != 12 {
        return Err(format!("{} clips; needs 12", clips.len()));
    }
    let modes = [ClipMode::Exact, ClipMode::open(Some(Path::new(library)))?];
    ClipEncoder::start(codec_dir, &modes[0])?; // the first use of the GPU in the process is not a cost of either
    let (before, t) = (free()?, Instant::now());
    let exact = ClipEncoder::start(codec_dir, &modes[0])?;
    let (between, exact_start, t) = (free()?, ms(t), Instant::now());
    let bf16 = ClipEncoder::start(codec_dir, &modes[1])?;
    let bf16_start = ms(t);
    let mut report = json!({ "start_ms": [exact_start, bf16_start], "memory_mb": [before - between, between - free()?] });
    println!("exact, then BF16: start {exact_start:.0} and {bf16_start:.0} ms, memory {:.0} and {:.0} MB", report["memory_mb"][0], report["memory_mb"][1]);
    let encode = |encoder: &ClipEncoder, clips: &[ClipSamples]| -> Result<f64, String> {
        let (sent, codes) = std::sync::mpsc::channel();
        let clips = clips.to_vec();
        let t = Instant::now();
        for samples in clips {
            let sent = sent.clone();
            encoder.encode(samples, move |c| { let _ = sent.send(c); })?;
        }
        drop(sent);
        codes.iter().collect::<Result<Vec<_>, _>>()?;
        Ok(ms(t))
    };
    let mut rounds = Vec::new();
    for round in 0..8 {
        for mode in [round % 2, 1 - round % 2] {
            let (encoder, t) = (if mode == 0 { &exact } else { &bf16 }, Instant::now());
            let samples = clips.iter().map(|c| modes[mode].samples(c)).collect::<Result<Vec<_>, _>>()?;
            let resampled = ms(t);
            let one = samples.chunks(1).map(|c| encode(encoder, c)).collect::<Result<Vec<_>, _>>()?;
            let all = encode(encoder, &samples)?;
            println!("round {round} {}: samples {resampled:.1} ms, 12 clips at once {all:.1} ms, one at a time {one:.1?}", ["exact", "BF16"][mode]);
            rounds.push(json!({ "round": round, "mode": mode, "samples_ms": resampled, "all_ms": all, "one_ms": one }));
        }
    }
    report["rounds"] = json!(rounds);
    write(Path::new(out), report.to_string().as_bytes())
}

/// `drama3-encode-check --model-dir CODEC_DIR --request DIR --out DIR`: for every NAME.wav in DIR, two at least,
/// writes the 44.1 kHz samples (NAME.samples.bin, float32) and NAME.json, checks that the codes do not
/// depend on earlier calls, and measures `Codec::encode` alone, from samples in memory to codes: reading
/// and resampling the file are not in the times. If the output directory has a directory `blocks`,
/// NAME.BLOCK.bin (float32) goes there after each block. Hold the GPU alone for the times.
pub fn run_encode_check(codec_dir: &str, input: &str, out: &str) -> Result<(), String> {
    let mut cases = Vec::new();
    for path in files_in(input, "wav", 2)? {
        cases.push((path.file_stem().unwrap().to_string_lossy().into_owned(), read_clip(&path)?.to_mono_44k()));
    }
    cases.sort_by_key(|(_, s)| s.len());
    let raw = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let blocks = Path::new(out).join("blocks");
    let traced = blocks.is_dir();
    let mut codec = Codec::load(codec_dir)?;
    let mut first = Vec::new();
    for (name, samples) in &cases {
        codec.trace = traced.then(Default::default);
        let frames = codec.encode(samples)?;
        for (block, values) in codec.trace.take().unwrap_or_default() {
            write(&blocks.join(format!("{name}.{block}.bin")), &raw(&values))?;
        }
        write(&Path::new(out).join(format!("{name}.samples.bin")), &raw(samples))?;
        write(&Path::new(out).join(format!("{name}.json")), json!(code_lists(&frames)).to_string().as_bytes())?;
        first.push(frames);
    }
    // Longest first now, so every call follows a different one than before.
    for ((name, samples), frames) in cases.iter().zip(&first).rev() {
        let mut ms = Vec::new();
        for _ in 0..3 {
            let t = Instant::now();
            let again = codec.encode(samples)?;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            if again != *frames {
                return Err(format!("{name}: the codes depend on earlier calls"));
            }
        }
        ms.sort_by(f64::total_cmp);
        println!(
            "{name}: {:.2} s, {} frames, repeats identical, median {:.2} ms ({:.2} to {:.2})",
            samples.len() as f64 / SAMPLE_RATE as f64, frames.len(), ms[1], ms[0], ms[2]
        );
    }
    let left_out = [
        "the codes and the samples, which are only written for a comparison outside",
        if traced { "the output of each block, which is only written too" } else { "the output of each block, which is written only if the output directory has a directory blocks" },
    ].map(String::from);
    println!("{}", last_line(&format!("the codes of {} clips do not depend on earlier calls", cases.len()), &left_out));
    Ok(())
}

#[cfg(test)]
mod codec_tests {
    use super::{by_way_of, code_lists, codec_frames};

    #[test]
    fn the_last_line_names_an_optional_path() {
        assert_eq!(by_way_of("12 lines".into(), None), "12 lines");
        assert_eq!(by_way_of("12 lines".into(), Some("x")), "12 lines, with x, which is optional: this does not check the usual way");
    }

    #[test]
    fn code_lists_become_frames() {
        let books: Vec<Vec<u16>> = (0..10).map(|c| vec![c, 100 + c]).collect();
        let frames = codec_frames(&books).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[1], [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]);
        assert_eq!(code_lists(&frames), books);
    }

    #[test]
    fn uneven_missing_or_empty_lists_are_rejected() {
        assert!(codec_frames(&vec![vec![1]; 9]).is_err());
        let mut books = vec![vec![1, 2]; 10];
        books[4].pop();
        assert!(codec_frames(&books).is_err());
        assert!(codec_frames(&vec![vec![]; 10]).is_err());
    }

    #[test]
    fn only_codes_the_model_can_draw_are_taken() {
        let mut books = vec![vec![4095]; 10];
        assert_eq!(codec_frames(&books).unwrap(), [[4095; 10]]);
        books[9][0] = 4096;
        assert!(codec_frames(&books).unwrap_err().contains("code 4096"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A new directory, removed at the end.
    struct Dir(std::path::PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("fuego-drama3-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Dir(dir)
        }

        fn file(&self, name: &str, text: &str) -> String {
            std::fs::write(self.0.join(name), text).unwrap();
            self.0.join(name).to_str().unwrap().into()
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_failing_run_leaves_no_earlier_output() {
        let dir = Dir::new("stale");
        let none = dir.0.join("no-model").to_str().unwrap().to_string();
        let request = dir.file("request.json", r#"{"text":"Hi."}"#);
        let cases = dir.file("cases.json", r#"[{"text":"Hi."}]"#);
        let codes = dir.file("codes.json", &json!({"codes": vec![vec![1]; 10]}).to_string());
        let clip = dir.file("clip.wav", "");
        type Command = fn(&str, &str, &str) -> Result<(), String>;
        let commands: [(&str, Command, &str); 5] = [
            ("drama3", |m, r, o| run(m, r, o, 16384), &request), ("drama3-prompt", run_prompt, &cases),
            ("drama3-bench", |m, r, o| run_bench(m, r, o, 16384), &request),
            ("drama3-wav", run_wav, &codes), ("drama3-encode", run_encode, &clip),
        ];
        for (name, command, input) in commands {
            let (out, record) = (dir.file("out", "an earlier take"), dir.file("out.json", "its record"));
            assert!(command(&none, input, &out).is_err(), "{name}");
            assert!(!Path::new(&out).exists(), "{name} left the earlier output behind");
            assert_eq!(Path::new(&record).exists(), name != "drama3-wav", "{name}: only drama3-wav owns OUT.json");
        }
    }

    #[test]
    fn files_that_a_request_names_are_not_deleted() {
        let dir = Dir::new("named");
        let part = r#"{"text":"Hi.","earlier_takes":[{"text":"Hi.","codes":"take.json"}]"#;
        let (plain, misspelled) = (dir.file("plain.json", r#"{"text":"Hi."}"#), dir.file("misspelled.json", &format!(r#"{part},"sed":1}}"#)));
        let cases = dir.file("cases.json", &format!("[{part}}}]"));
        std::fs::create_dir(dir.0.join("model")).unwrap();
        std::fs::create_dir_all(dir.0.join("library/filters")).unwrap();
        let (here, model, library) = (dir.0.to_str().unwrap(), dir.0.join("model"), dir.0.join("library"));
        type Command<'a> = Box<dyn Fn(&str) -> Result<(), String> + 'a>;
        let commands: Vec<(&str, &str, Command)> = vec![
            ("drama3, a misspelled field", "take.json", Box::new(|out| run("none", &misspelled, out, 16384))),
            ("drama3, the model", "model/config.json", Box::new(|out| run(model.to_str().unwrap(), &plain, out, 16384))),
            ("drama3-prompt", "take.json", Box::new(|out| run_prompt("none", &cases, out))),
            ("drama3-bench", "prompt.json", Box::new(|out| run_bench("none", here, out, 16384))),
            ("drama3-batch-check", "take.json", Box::new(|out| crate::batch_check::run_check("none", &cases, out, 4096, false))),
            ("drama3-batch-bench", "take.json", Box::new(|out| crate::batch_check::run_bench("none", &cases, out, 4096, None, false))),
            ("drama3-overlap-check", "take.json", Box::new(|out| crate::overlap_check::run("none", &cases, out, 4096, Some("none"), None))),
            ("drama3-overlap-check, a file of --bf16-encoder", "library/library.so", Box::new(|out| crate::overlap_check::run("none", &cases, out, 4096, Some("none"), library.to_str()))),
            ("drama3-overlap-check, a file below --bf16-encoder", "library/filters/1.bin", Box::new(|out| crate::overlap_check::run("none", &cases, out, 4096, Some("none"), library.to_str()))),
        ];
        let mut deleted = Vec::new();
        for (name, input, command) in &commands {
            let out = dir.file(input, "[]");
            assert!(command(&out).is_err(), "{name}");
            if !Path::new(&out).exists() {
                deleted.push(name);
            }
        }
        assert!(deleted.is_empty(), "{deleted:?}");
    }

    #[test]
    fn the_cost_of_encoding_is_not_written_over_a_clip() {
        let dir = Dir::new("cost");
        let clip = dir.file("clip.wav", "");
        assert!(run_encode_cost("none", Some("none"), dir.0.to_str().unwrap(), &clip).unwrap_err().contains("is an input"));
    }

    #[test]
    fn an_input_is_never_replaced_by_the_output() {
        let dir = Dir::new("inputs");
        let take = dir.file("take.json", &json!({"codes": vec![vec![1]; 10]}).to_string());
        let request = dir.file("request.json", r#"{"text":"Hi.","earlier_takes":[{"text":"Hi.","codes":"take.json"}]}"#);
        let results = [
            run("none", &request, &take, 16384), run("none", &request, &request, 16384), run_wav("none", &take, &take),
            run_wav("none", &take, take.strip_suffix(".json").unwrap()), // its record would be take.json
        ];
        for result in results {
            assert!(result.unwrap_err().contains("is an input"));
        }
        assert!(Path::new(&take).exists() && Path::new(&request).exists());
    }

    #[test]
    fn parity_needs_frames_and_room_for_them() {
        assert_eq!(parity_room(100, 28, 128), Ok(()));
        for (rows, frames, max_seq) in [(127, 2, 128), (100, 29, 128)] {
            assert!(parity_room(rows, frames, max_seq).unwrap_err().contains("--max-seq"), "{rows} {frames}");
        }
        for frames in [0, 1] {
            assert!(parity_room(100, frames, 128).unwrap_err().contains("nothing is compared"), "{frames}");
        }
    }

    #[test]
    fn a_state_in_mid_speech_is_compared_or_named() {
        let all = parity_result(&[(40, true), (40, true)]).unwrap();
        assert!(all.starts_with("PASS  80 frames") && all.contains("left out: the reference's frames") && !all.contains("mid-speech"), "{all}");
        let some = parity_result(&[(40, true), (3, false)]).unwrap();
        assert!(some.contains("left out: the reference's frames") && some.contains("mid-speech for seeds [2]"), "{some}");
        assert!(parity_result(&[(3, false), (0, false)]).is_err());
    }

    #[test]
    fn a_difference_that_is_not_a_number_is_not_near() {
        assert!(all_near(&[0.0, 1e-3]));
        let not_near: [&[f64]; 4] = [&[], &[f64::NAN], &[1e-3, f64::NAN], &[1e-3, 1e-2]];
        for differences in not_near {
            assert!(!all_near(differences), "{differences:?}");
        }
    }

    #[test]
    fn a_line_in_pieces_has_a_limit_for_the_block_and_one_for_the_sound() {
        let blocks = |d: f64| json!({"upsample.1": d, "decoder.4": 1.0}).as_object().unwrap().clone();
        let over = |block: f64, whole: &[f32], pieces: &[f32]| over_limits("a.4", &blocks(block), sound_difference(whole, pieces));
        let loud = [0.5f32, -0.5, 0.5, -0.5];
        assert!(over(9e-6, &loud, &loud.map(|x| x * 1.0066)).is_empty());
        for (over, what) in [(over(1.1e-5, &loud, &loud), "a.4: upsample.1 "), (over(9e-6, &loud, &loud.map(|x| x * 1.007)), "a.4: the sound ")] {
            assert!(over.len() == 1 && over[0].starts_with(what), "{over:?}");
        }
        assert_eq!(over(1.1e-5, &loud, &loud.map(|x| x * 1.007)).len(), 2);
        // Below -50 dB (3.2e-3) the difference counts against that level.
        let quiet = [1e-3f32, -1e-3];
        assert!(over(0.0, &quiet, &quiet.map(|x| x * 1.02)).is_empty() && over(0.0, &[0.0; 2], &[2.1e-5; 2]).is_empty());
        assert_eq!(over(0.0, &quiet, &quiet.map(|x| x * 1.022)).len(), 1);
    }

    #[test]
    fn pieces_without_a_number_are_not_within_the_limits() {
        let sound = [0.5f32, -0.5];
        for blocks in [json!({}), json!({"upsample.1": f64::NAN}), json!({"upsample.1": f64::INFINITY})] {
            let over = over_limits("a.4", blocks.as_object().unwrap(), 0.0);
            assert!(over.len() == 1 && over[0].starts_with("a.4: upsample.1 "), "{blocks}: {over:?}");
        }
        let bad: [(&[f32], &[f32]); 7] = [
            (&sound, &[0.5, f32::NAN]), (&[0.5, f32::NAN], &sound), (&sound, &[0.5, f32::INFINITY]), (&[0.5, f32::INFINITY], &sound), (&sound, &sound[..1]), (&sound[..1], &sound), (&[], &[]),
        ];
        let blocks = json!({"upsample.1": 0.0});
        for (whole, pieces) in bad {
            let over = over_limits("a.4", blocks.as_object().unwrap(), sound_difference(whole, pieces));
            assert!(over.len() == 1 && over[0].starts_with("a.4: the sound "), "{whole:?} {pieces:?}: {over:?}");
        }
    }

    #[test]
    fn a_check_of_too_little_is_refused_before_anything_is_loaded() {
        let dir = Dir::new("little");
        let (no_line, one_line, out) = (dir.file("none.list", "[]"), dir.file("one.list", r#"[{"text":"Hi."}]"#), dir.0.join("out"));
        let (input, out) = (dir.0.to_str().unwrap(), out.to_str().unwrap());
        let refused = |name: &str, result: Result<(), String>, why: &str| {
            let e = result.unwrap_err();
            assert!(e.contains(why), "{name}: {e}");
        };
        refused("drama3-prompt", run_prompt("none", &no_line, out), "no requests");
        refused("drama3-batch-check", crate::batch_check::run_check("none", &one_line, out, 4096, false), "needs 12 lines");
        let bench = |request: &str| crate::batch_check::run_bench("none", request, out, 4096, None, false);
        refused("drama3-batch-bench", bench(&no_line), "no requests");
        refused("drama3-batch-bench", bench(&dir.file("clip.list", r#"[{"text":"Hi.","references":[{"text":"Hi.","codes":"a.json"}]},{"text":"Hi."}]"#)), "line 1 has no clip");
        refused("drama3-overlap-check", crate::overlap_check::run("none", &one_line, out, 4096, Some("none"), None), "needs 12 lines");
        // The codec's file and the mode of the clip encoder are looked at before the model.
        let twelve = dir.file("twelve.list", &json!(vec![json!({"text": "Hi.", "references": [{"text": "Hi.", "codes": "a.json"}]}); 12]).to_string());
        refused("drama3-batch-bench", crate::batch_check::run_bench("none", &twelve, out, 4096, Some("no-codec"), false), "no-codec/model.safetensors");
        refused("drama3-overlap-check", crate::overlap_check::run("none", &twelve, out, 4096, Some("no-codec"), None), "no-codec/model.safetensors");
        refused("drama3-overlap-check", crate::overlap_check::run("none", &twelve, out, 4096, Some("no-codec"), Some("no-mode")), "no-mode/filters/model.safetensors");
        refused("drama3-encode-as-sglang", run_encode_as_sglang("none", Some("none"), input, out), "0 files NAME.wav");
        for files in ["0 files", "1 files"] {
            refused("drama3-codec-check", run_codec_check("none", input, out, false), files);
            refused("drama3-stream-check", run_stream_check("none", input, out, false), files);
            refused("drama3-encode-check", run_encode_check("none", input, out), files);
            dir.file("a.json", &json!({"codes": vec![vec![1]; 10]}).to_string());
            dir.file("a.wav", "");
        }
    }

    #[test]
    fn lines_too_short_to_stream_are_refused_before_anything_is_loaded() {
        let dir = Dir::new("short");
        let check = |frames: [usize; 2]| {
            for (name, n) in ["a.json", "b.json"].into_iter().zip(frames) {
                dir.file(name, &json!({"codes": vec![vec![1; n]; 10]}).to_string());
            }
            run_stream_check("none", dir.0.to_str().unwrap(), dir.0.join("out").to_str().unwrap(), false).unwrap_err()
        };
        for frames in [[1, 1], [2, 3], [33, 33], [3, 34], [100, 3]] {
            let (first, second) = (frames[0].max(frames[1]), frames[0].min(frames[1]));
            let e = check(frames);
            assert!(e.contains(&format!("have {first} and {second} frames; the check needs at least 34 and 4")), "{e}");
        }
        // Enough: the next thing is the codec's file.
        assert!(check([4, 34]).contains("none/model.safetensors"));
    }

    /// A model directory as Hugging Face keeps it: links to files elsewhere.
    #[cfg(unix)]
    #[test]
    fn a_model_file_behind_a_link_is_not_deleted() {
        let dir = Dir::new("blobs");
        let (blob, request) = (dir.file("blob", "weights"), dir.file("request.json", r#"{"text":"Hi."}"#));
        let cases = dir.file("cases.json", r#"[{"text":"Hi."}]"#);
        let model = dir.0.join("model");
        std::fs::create_dir(&model).unwrap();
        let (linked, lost) = (model.join("model-00001-of-00015.safetensors"), model.join("config.json"));
        std::os::unix::fs::symlink("../blob", &linked).unwrap();
        std::os::unix::fs::symlink("../lost", &lost).unwrap();
        let other = dir.0.join("other");
        std::os::unix::fs::symlink("blob", &other).unwrap();
        let model = model.to_str().unwrap();
        for out in [Path::new(&blob), &linked, &lost, &other] {
            let name = out.to_str().unwrap();
            for result in [run(model, &request, name, 16384), run_prompt(model, &cases, name), run_bench(model, dir.0.to_str().unwrap(), name, 16384)] {
                assert!(result.unwrap_err().contains("is an input"), "{name}");
            }
            assert!(out.symlink_metadata().is_ok(), "{name}");
        }
        assert_eq!(std::fs::read(&blob).unwrap(), b"weights");
    }

    #[cfg(unix)]
    #[test]
    fn a_link_to_nothing_is_an_earlier_output_too() {
        let dir = Dir::new("lost");
        let (kept, out) = (dir.file("kept", "kept"), dir.0.join("out"));
        for target in [kept.as_str(), "nothing"] {
            std::os::unix::fs::symlink(target, &out).unwrap();
            clear_output(&out, &[] as &[&str]).unwrap();
            assert!(out.symlink_metadata().is_err(), "{target}");
        }
        assert_eq!(std::fs::read(&kept).unwrap(), b"kept");
    }

    /// The sound and its record are two files, also when one was a link to the other.
    #[cfg(unix)]
    #[test]
    fn a_sound_is_not_replaced_by_its_record() {
        let dir = Dir::new("sound");
        let codes = dir.file("codes.json", &json!({"codes": vec![vec![1]; 10]}).to_string());
        let (out, record) = (dir.0.join("x.wav"), dir.0.join("x.wav.json"));
        for (link, target) in [(&record, "x.wav"), (&out, "x.wav.json")] {
            let linked = || {
                dir.file(target, "an earlier output");
                std::os::unix::fs::symlink(target, link).unwrap();
            };
            linked();
            assert!(run_wav("none", &codes, out.to_str().unwrap()).is_err());
            assert!(out.symlink_metadata().is_err() && record.symlink_metadata().is_err(), "a link to {target} was left");
            linked(); // as if it came while the sound was made
            let wav = wav_pcm16(&[0.5; 100], SAMPLE_RATE);
            let sound = sound_record("codes.json", "", 100, &wav);
            write_all(&[(&out, &wav), (&record, sound.to_string().as_bytes())]).unwrap();
            assert_eq!(std::fs::read(&out).unwrap(), wav);
            let read: Value = read_json(&record).unwrap();
            assert!(read == sound && read.to_string().contains(&sha256(&std::fs::read(&out).unwrap())));
            assert!(!out.is_symlink() && !record.is_symlink());
            for path in [&out, &record] {
                std::fs::remove_file(path).unwrap();
            }
        }
    }

    #[test]
    fn an_output_is_not_removed_when_another_is_refused() {
        let dir = Dir::new("both");
        let take = dir.file("take.json", &json!({"codes": vec![vec![1]; 10]}).to_string());
        let out = dir.file("take", "an earlier sound"); // its record would be take.json
        assert!(run_wav("none", &take, &out).unwrap_err().contains("is an input"));
        assert_eq!(std::fs::read(&out).unwrap(), b"an earlier sound");
        // Nothing is put in its place unless both can be written.
        assert!(write_all(&[(Path::new(&out), b"new"), (&dir.0.join("none/x"), b"new")]).is_err());
        assert_eq!(std::fs::read(&out).unwrap(), b"an earlier sound");
        assert_eq!(dir.0.read_dir().unwrap().count(), 2, "a staged file was left behind");
    }

    #[test]
    fn no_sound_stays_without_its_record() {
        let dir = Dir::new("pair");
        let (out, record) = (dir.0.join("x.wav"), dir.0.join("x.wav.json"));
        std::fs::create_dir(&record).unwrap(); // as if it came while the sound was made
        assert!(write_all(&[(&out, b"sound"), (&record, b"record")]).unwrap_err().contains("x.wav.json"));
        assert_eq!(dir.0.read_dir().unwrap().count(), 1, "a file was left behind");
        std::fs::remove_dir(&record).unwrap();
        write_all(&[(&out, b"sound"), (&record, b"record")]).unwrap();
        assert!(std::fs::read(&out).unwrap() == b"sound" && std::fs::read(&record).unwrap() == b"record");
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_replaced_and_not_followed() {
        let dir = Dir::new("links");
        let (kept, out) = (dir.file("kept", "kept"), dir.0.join("out"));
        for target in [kept.as_str(), "nothing"] {
            std::os::unix::fs::symlink(target, &out).unwrap();
            write(&out, b"new").unwrap();
            assert!(!out.is_symlink() && std::fs::read(&out).unwrap() == b"new", "{target}");
            std::fs::remove_file(&out).unwrap();
        }
        assert_eq!(std::fs::read(&kept).unwrap(), b"kept");
        assert!(write(&dir.0, b"new").is_err() && dir.0.is_dir());
        write(Path::new("/dev/null"), b"new").unwrap();
        assert_eq!(dir.0.read_dir().unwrap().count(), 1, "a staged file was left behind");
    }

    #[test]
    fn files_are_read_up_to_their_limit() {
        let dir = Dir::new("limits");
        let (four, huge) = (PathBuf::from(dir.file("four", "1234")), PathBuf::from(dir.file("huge", "")));
        assert_eq!(read_at_most(&four, 4).unwrap(), b"1234");
        assert!(read_at_most(&four, 3).unwrap_err().contains("more than the 3 bytes"));
        std::fs::File::create(&huge).unwrap().set_len(1 << 40).unwrap();
        assert!(read_json::<Value>(&huge).unwrap_err().contains("more than"));
        assert!(read_clip(&huge).unwrap_err().contains("more than"));
        assert!(run_wav("none", huge.to_str().unwrap(), dir.0.join("x.wav").to_str().unwrap()).unwrap_err().contains("more than"));
        // The codes files of a request count together, those of its earlier takes too.
        let lists = format!("{}{}", json!(vec![vec![1]; 10]), " ".repeat(MAX_JSON_BYTES / 2));
        dir.file("half.json", &lists);
        let spoken = |references: usize, takes: usize| {
            let files = |n| vec![json!({"text": "Hi.", "codes": "half.json"}); n];
            let r: Request = serde_json::from_value(json!({"text": "Hi.", "references": files(references), "earlier_takes": files(takes)})).unwrap();
            r.spoken(&dir.0).err()
        };
        assert!(spoken(1, 0).is_none() && spoken(0, 1).is_none());
        for (references, takes) in [(2, 0), (0, 2), (1, 1)] {
            assert!(spoken(references, takes).unwrap().contains("more than"), "{references} {takes}");
        }
        #[cfg(unix)] // has no size and no end
        assert!(read_at_most(Path::new("/dev/zero"), 100).is_err());
    }

    #[test]
    fn more_frames_than_the_codec_takes_are_refused() {
        assert_eq!(codec_frames(&vec![vec![1; MAX_FRAMES]; 10]).unwrap().len(), MAX_FRAMES);
        assert!(codec_frames(&vec![vec![1; MAX_FRAMES + 1]; 10]).unwrap_err().contains("at most"));
    }

    #[cfg(unix)]
    #[test]
    fn a_file_in_a_subdirectory_of_an_input_is_not_deleted() {
        let dir = Dir::new("deep");
        let (library, blob) = (dir.0.join("library"), dir.file("blob", "filter"));
        std::fs::create_dir_all(library.join("filters/more")).unwrap();
        let (plain, linked, lost) = (library.join("filters/more/a.bin"), library.join("filters/b.bin"), library.join("filters/lost"));
        std::fs::write(&plain, "filter").unwrap();
        std::os::unix::fs::symlink(&blob, &linked).unwrap();
        std::os::unix::fs::symlink("nothing", &lost).unwrap();
        std::os::unix::fs::symlink("..", library.join("filters/circle")).unwrap();
        for out in [&plain, &linked, &lost, &PathBuf::from(&blob)] {
            assert!(clear_output(out, &[&library]).unwrap_err().contains("is an input"), "{}", out.display());
            assert!(out.symlink_metadata().is_ok(), "{}", out.display());
        }
        let other = PathBuf::from(dir.file("other", "an earlier output"));
        clear_output(&other, &[&library]).unwrap();
        assert!(!other.exists());
    }

    #[test]
    fn a_directory_in_the_place_of_an_output_is_refused_first() {
        let dir = Dir::new("folder");
        let codes = dir.file("codes.json", &json!({"codes": vec![vec![1]; 10]}).to_string());
        let out = dir.file("x.wav", "an earlier sound");
        std::fs::create_dir(dir.0.join("x.wav.json")).unwrap();
        assert!(run_wav("none", &codes, &out).unwrap_err().contains("is a directory"));
        assert_eq!(std::fs::read(&out).unwrap(), b"an earlier sound");
    }

    #[test]
    fn a_take_can_be_heard_again() {
        let dir = Dir::new("again");
        let lists = json!(vec![vec![1, 2]; 10]);
        let take = json!({"format": "fuego-drama3-take", "codes": lists.clone()}).to_string();
        dir.file("clip.json", &lists.to_string());
        dir.file("line01.json", &take);
        dir.file("other.json", r#"{"frames":[]}"#);
        let part = |codes: &str| SpokenFile { text: "Hi.".into(), codes: codes.into() };
        let (spoken, heard) = read_spoken(&dir.0, &[part("clip.json"), part("line01.json")], &mut MAX_JSON_BYTES.clone()).unwrap();
        assert_eq!(spoken[0], spoken[1]);
        assert_eq!(spoken[1].codes, vec![vec![1, 2]; 10]);
        assert_eq!((heard[1].codes.as_str(), &heard[1].sha256), ("line01.json", &sha256(take.as_bytes())));
        assert!(read_spoken(&dir.0, &[part("other.json")], &mut MAX_JSON_BYTES.clone()).is_err());
    }

    #[test]
    fn frame_limits_are_refused_instead_of_cut() {
        assert_eq!(frame_limit(None, 100, 16384), Ok(MAX_NEW_FRAMES));
        assert_eq!(frame_limit(None, 100, 150), Ok(50));
        assert_eq!(frame_limit(Some(50), 100, 150), Ok(50));
        assert_eq!(frame_limit(Some(MAX_NEW_FRAMES), 100, 16384), Ok(MAX_NEW_FRAMES));
        for (n, prompt, max_seq) in [(Some(0), 100, 16384), (Some(MAX_NEW_FRAMES + 1), 100, 16384), (Some(51), 100, 150), (None, 150, 150), (Some(1), 200, 150)] {
            assert!(frame_limit(n, prompt, max_seq).is_err(), "{n:?} {prompt} {max_seq}");
        }
    }
}
