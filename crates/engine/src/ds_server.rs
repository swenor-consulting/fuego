//! Production OpenAI-compatible HTTP/SSE server for DeepSeek-V4.1-Flash (DS1214) on 4 DGX Sparks
//! (Switch 1-Hop Direct AND Switchless Ring 2-Hop):
//! - `GET /health`, `GET /v1/models`, `POST /tokenize`, `POST /v1/chat/completions`, `POST /v1/completions`
//! - True token-by-token SSE streaming (`stream: true`) + full JSON mode (`stream: false`)
//! - Exact multi-turn Prefix KV Cache reuse (aligned to even ratio-2 Compressor boundary!)
//! - Official DS1214 chat template + optional `<think>` mode + OpenAI `tools` prompt injection
//! - DSpark 3-layer block-diffusion speculative decode with adaptive greedy drafts and copy-window

use crate::server::{
    chat_token_usage, check_token_ids, invalid_prompt_response, parse_tool_calls, requested_effort,
    speculative_finish_reason, zero_max_tokens_response, ChatCompletionReq, ChatMessage,
    CompletionPrompt, CompletionReq, StreamItem, Timings, TokenizeReq, ToolCall,
};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use fuego_model::deepseek_v41::{
    verify_rows_before_index_cutoff, DSparkDrafter, DeepSeekCheckpoint, DeepSeekV41Runner, DsKvSlot,
};
use fuego_rdma::{RdmaGroup, Topology};
use serde::Serialize;
use std::convert::Infallible;
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;

mod solo_archive;
use solo_archive::{ArchiveKey, ArchiveSwitch, PrefixArchive, RankArchive};

const DS_BOS: u32 = 0; // <｜begin▁of▁sentence｜>
const DS_EOS: u32 = 1; // <｜end▁of▁sentence｜>
const DS_USER: u32 = 128803; // <｜User｜>
const DS_ASSISTANT: u32 = 128804; // <｜Assistant｜>
const DS_THINK_START: u32 = 128821; // <think>
const DS_THINK_END: u32 = 128822; // </think>

const DS_MODEL_ID: &str = "deepseek-v4.1-flash";
const BATCH_MAX_SEQ: usize = 10240;

const MAX_VERIFY_T: usize = 16;

#[derive(Clone, Copy)]
struct DraftGain {
    accepted: f32,
    survival: f32,
    len: usize,
}

impl DraftGain {
    fn root() -> Self {
        Self { accepted: 1.0, survival: 1.0, len: 1 }
    }

    fn extend(&mut self, probability: f32) {
        self.survival *= probability;
        self.accepted += self.survival;
        self.len += 1;
    }

    fn rate(self) -> f32 {
        // TP4 Switch draft and verifier latencies, including the root row.
        const VERIFY_MS: [f32; MAX_VERIFY_T] = [
            14.5, 18.0, 21.5, 25.0, 28.5, 32.5, 36.0, 39.5,
            43.0, 46.5, 50.0, 53.5, 57.0, 60.5, 64.0, 67.5,
        ];
        self.accepted / (3.4 + VERIFY_MS[self.len - 1])
    }
}

fn greedy_verify_limit(max_tokens: usize, emitted: usize, max_seq: usize, kv_len: usize) -> usize {
    // Each verified input can produce one output, including the root's next token.
    MAX_VERIFY_T.min(max_tokens - emitted).min(max_seq - kv_len)
}

fn greedy_draft_gain(confs: &[f32], margins: &[f32], max_t: usize, bias: f32, ema_acc: f32) -> DraftGain {
    let bias = if ema_acc >= 3.5 { bias + 1.4 } else { bias };
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
    let mut gain = DraftGain::root();
    let mut best = gain;
    for (&conf, &margin) in confs.iter().zip(margins).take(max_t - 1) {
        gain.extend(0.65 * sigmoid(0.95 * margin + 0.10) + 0.35 * sigmoid(conf + bias));
        if gain.rate() > best.rate() {
            best = gain;
        }
    }
    best
}

struct DraftCopy {
    enabled: bool,
    max_t: usize,
    min_ng: usize,
}

impl DraftCopy {
    fn suffix<'a>(&self, block: &[u32], history: &'a [u32], max_t: usize) -> (&'a [u32], usize) {
        let max_t = self.max_t.min(max_t);
        if !self.enabled || block.len() >= max_t || history.len() < 10 {
            return (&[], 0);
        }
        for ng in (self.min_ng..=block.len().min(6)).rev() {
            let tail = &block[block.len() - ng..];
            // Exclude the last position, which has no following tokens to copy.
            for pos in (0..history.len() - ng).rev() {
                if history[pos..pos + ng] == *tail {
                    let start = pos + ng;
                    let len = (history.len() - start).min(4).min(max_t - block.len());
                    return (&history[start..start + len], ng);
                }
            }
        }
        (&[], 0)
    }

    fn profitable_suffix<'a>(
        &self, block: &[u32], history: &'a [u32], max_t: usize, mut gain: DraftGain,
    ) -> &'a [u32] {
        let (suffix, ng) = self.suffix(block, history, max_t);
        let probability = if ng >= 5 { 0.90 } else if ng == 4 { 0.82 } else { 0.70 };
        let mut best_rate = gain.rate();
        let mut best = 0;
        for i in 1..=suffix.len() {
            gain.extend(probability);
            let rate = gain.rate();
            if rate > best_rate {
                best_rate = rate;
                best = i;
            }
        }
        &suffix[..best]
    }
}

fn is_stop(token: u32, ignore_eos: bool) -> bool {
    token == DS_EOS && !ignore_eos
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RoundAction {
    Continue,
    Finish,
    Cancel,
}

fn round_action(abandoned: bool, finish_reason: Option<&str>) -> RoundAction {
    if abandoned {
        RoundAction::Cancel
    } else if finish_reason.is_some() {
        RoundAction::Finish
    } else {
        RoundAction::Continue
    }
}
fn broadcast_cancel(rdma: &mut Option<RdmaGroup>, rank: usize, abandoned: bool) -> bool {
    let mut cancel_buf = [0u8; 4];
    if rank == 0 && abandoned {
        cancel_buf = 1u32.to_le_bytes();
    }
    if let Some(grp) = rdma {
        rdma_bcast_bytes(grp, &mut cancel_buf, 4);
        let _ = grp.allreduce_argmax_f32(0, 0.0, 6);
    }
    matches!(round_action(u32::from_le_bytes(cancel_buf) != 0, None), RoundAction::Cancel)
}

fn ds_request_abandoned(
    stream_tx: &Option<tokio::sync::mpsc::UnboundedSender<StreamItem>>,
    reply_tx: &Option<tokio::sync::oneshot::Sender<DsGenOut>>,
) -> bool {
    stream_tx.as_ref().is_some_and(|tx| tx.is_closed())
        || reply_tx.as_ref().is_some_and(|tx| tx.is_closed())
}

fn batch_draft_width(use_spec: bool, batch_width: usize) -> usize {
    if use_spec { batch_width } else { 0 }
}

#[derive(Debug, PartialEq, Eq)]
struct BatchDecodePlan {
    use_varlen: bool,
    draft: bool,
}

fn batch_decode_plan(batch_width: usize, dspark_loaded: bool, any_opt_in: bool) -> BatchDecodePlan {
    let use_varlen = dspark_loaded && batch_width > 0;
    BatchDecodePlan {
        use_varlen,
        draft: use_varlen && any_opt_in,
    }
}

fn batch_row_plan(use_spec: &[bool], batch_width: usize) -> Vec<(usize, usize, usize)> {
    let mut offset = 0;
    use_spec
        .iter()
        .enumerate()
        .map(|(slot, &enabled)| {
            let rows = batch_draft_width(enabled, batch_width) + 1;
            let row = (slot, offset, rows);
            offset += rows;
            row
        })
        .collect()
}

struct DsJob {
    prompt_ids: Vec<u32>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    use_spec: bool,
    ignore_eos: bool,
    cache_salt: Option<String>,
    stream_tx: Option<tokio::sync::mpsc::UnboundedSender<StreamItem>>,
    reply_tx: Option<tokio::sync::oneshot::Sender<DsGenOut>>,
    prompt_logprobs_tx: Option<tokio::sync::oneshot::Sender<(Vec<Option<f64>>, u32, f64)>>,
}

impl DsJob {
    // Batch decode is greedy and cannot return prompt logprobs. Leave room in the slot.
    fn needs_exclusive(&self) -> bool {
        self.temperature > 1e-4
            || self.prompt_logprobs_tx.is_some()
            || self.prompt_ids.len().saturating_add(self.max_tokens) > BATCH_MAX_SEQ - 32
    }

    fn is_abandoned(&self) -> bool {
        self.stream_tx.as_ref().is_some_and(|tx| tx.is_closed())
            || self.reply_tx.as_ref().is_some_and(|tx| tx.is_closed())
            || self.prompt_logprobs_tx.as_ref().is_some_and(|tx| tx.is_closed())
    }
}

struct DsJobQueue {
    rx: mpsc::Receiver<DsJob>,
    // The first exclusive job is the head of the queue. Later arrivals stay
    // in the channel until this job gets its solo turn.
    deferred: Option<DsJob>,
}

impl DsJobQueue {
    fn new(rx: mpsc::Receiver<DsJob>) -> Self {
        Self { rx, deferred: None }
    }

    fn recv(&mut self) -> Result<DsJob, mpsc::RecvError> {
        if let Some(job) = self.deferred.take().filter(|job| !job.is_abandoned()) {
            return Ok(job);
        }
        loop {
            let job = self.rx.recv()?;
            if !job.is_abandoned() {
                return Ok(job);
            }
        }
    }

    fn recv_batch(&mut self, timeout: Option<Duration>) -> Option<DsJob> {
        if self.deferred.as_ref().is_some_and(DsJob::is_abandoned) {
            self.deferred = None;
        }
        if self.deferred.is_some() {
            return None;
        }
        let wait = timeout.map(|budget| (Instant::now(), budget));
        loop {
            let job = match wait {
                Some((start, budget)) => self.rx.recv_timeout(budget.saturating_sub(start.elapsed())).ok(),
                None => self.rx.try_recv().ok(),
            }?;
            if job.is_abandoned() {
                continue;
            }
            if job.needs_exclusive() {
                self.deferred = Some(job);
                return None;
            }
            return Some(job);
        }
    }
}

/// Deterministic xorshift64* PRNG synchronized identically across all TP ranks.
#[derive(Clone, Debug)]
struct SampleRng(u64);

impl SampleRng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

fn sample_from_probs(probs: &[(u32, f64)], rng: &mut SampleRng) -> u32 {
    if probs.is_empty() {
        return DS_EOS;
    }
    let u = rng.next_f64();
    let mut acc = 0.0f64;
    for &(id, p) in probs {
        acc += p;
        if u < acc {
            return id;
        }
    }
    probs.last().map(|&(id, _)| id).unwrap_or(DS_EOS)
}

/// Exact lossless speculative rejection sampling for a deterministic draft token `draft_tok`
/// against exact full-vocabulary nucleus distribution `probs` (Leviathan et al.):
/// - Accept `draft_tok` with probability `p(draft_tok)`.
/// - Otherwise sample from the exact residual `p(x | x != draft_tok)`.
/// Marginal output distribution equals `p(x)` identically.
fn verify_sampled_probs(probs: &[(u32, f64)], draft_tok: u32, rng: &mut SampleRng) -> Result<(), u32> {
    if probs.is_empty() {
        return Err(DS_EOS);
    }
    let p_draft = probs
        .iter()
        .find(|&&(id, _)| id == draft_tok)
        .map(|&(_, p)| p)
        .unwrap_or(0.0);
    let u1 = rng.next_f64();
    if u1 < p_draft {
        return Ok(());
    }
    let rem = 1.0 - p_draft;
    if rem <= 1e-12 {
        return Ok(());
    }
    let u2 = rng.next_f64() * rem;
    let mut acc = 0.0f64;
    let mut last_other = probs[0].0;
    for &(id, p) in probs {
        if id == draft_tok {
            continue;
        }
        last_other = id;
        acc += p;
        if u2 < acc {
            return Err(id);
        }
    }
    Err(last_other)
}

#[cfg(test)]
fn build_nucleus_probs(cands: &[(u32, f32)], temperature: f32, top_p: f32) -> Vec<(u32, f64)> {
    let mut sorted: Vec<(u32, f32)> = cands.iter().copied().filter(|&(_, v)| v.is_finite()).collect();
    if sorted.is_empty() {
        return vec![(DS_EOS, 1.0)];
    }
    sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let temp = (temperature.max(1e-4)) as f64;
    let max_l = sorted[0].1 as f64;
    let mut weights: Vec<(u32, f64)> = Vec::with_capacity(sorted.len());
    let mut sum_w = 0.0f64;
    for (id, l) in sorted {
        let w = ((l as f64 - max_l) / temp).exp();
        sum_w += w;
        weights.push((id, w));
    }
    let tp = (top_p.clamp(1e-4, 1.0)) as f64;
    let mut kept: Vec<(u32, f64)> = Vec::with_capacity(weights.len());
    let mut cum = 0.0f64;
    for (id, w) in weights {
        let p = w / sum_w;
        kept.push((id, p));
        cum += p;
        if cum >= tp {
            break;
        }
    }
    let norm: f64 = kept.iter().map(|&(_, p)| p).sum();
    if norm > 0.0 {
        for item in &mut kept {
            item.1 /= norm;
        }
    }
    kept
}

struct DsGenOut {
    token_ids: Vec<u32>,
    finish_reason: String,
    timings: Timings,
}

struct BatchReq {
    slot_id: usize,
    prompt_tokens: usize,
    cached_prefix_tokens: usize,
    max_tokens: usize,
    use_spec: bool,
    ignore_eos: bool,
    kv_len: usize,
    cur_tok: u32,
    out_ids: Vec<u32>,
    prefill_ms: f64,
    t_dec: Instant,
    rounds: usize,
    peak_accept_width: usize,
    draft_ms: f64,
    verify_ms: f64,
    stream_tx: Option<tokio::sync::mpsc::UnboundedSender<StreamItem>>,
    reply_tx: Option<tokio::sync::oneshot::Sender<DsGenOut>>,
}

impl BatchReq {
    fn is_abandoned(&self) -> bool {
        self.stream_tx.as_ref().is_some_and(|tx| tx.is_closed())
            || self.reply_tx.as_ref().is_some_and(|tx| tx.is_closed())
    }

    fn emit_speculative_round(&mut self, accepted: &[u32], hit_eos: bool) -> Option<&'static str> {
        let remaining = self.max_tokens - self.out_ids.len();
        for &tk in accepted.iter().take(remaining) {
            self.out_ids.push(tk);
            emit_tok(&self.stream_tx, tk);
            self.cur_tok = tk;
        }
        speculative_finish_reason(remaining, accepted.len(), hit_eos)
    }

    fn finish(self, reason: &str, mode: String, speculative: bool) {
        let decode_ms = self.t_dec.elapsed().as_secs_f64() * 1e3;
        let completion_tokens = self.out_ids.len();
        let finish_reason = reason.to_string();
        let timings = Timings {
            prompt_tokens: self.prompt_tokens,
            cached_prefix_tokens: self.cached_prefix_tokens,
            completion_tokens,
            prefill_ms: self.prefill_ms,
            decode_ms,
            tok_per_sec: if decode_ms > 0.0 { completion_tokens as f64 / (decode_ms * 1e-3) } else { 0.0 },
            rounds: self.rounds,
            avg_tok_per_round: if speculative && self.rounds > 0 {
                completion_tokens as f64 / self.rounds as f64
            } else {
                1.0
            },
            draft_ms_avg: if speculative && self.rounds > 0 { self.draft_ms / self.rounds as f64 } else { 0.0 },
            verify_ms_avg: if self.rounds > 0 {
                (if speculative { self.verify_ms } else { decode_ms }) / self.rounds as f64
            } else {
                0.0
            },
            saguaro_hits: 0,
            saguaro_misses: 0,
            mode,
        };
        if let Some(tx) = self.stream_tx {
            let _ = tx.send(StreamItem::Done(crate::server::GenerateOut {
                token_ids: self.out_ids,
                finish_reason,
                timings,
            }));
        } else if let Some(tx) = self.reply_tx {
            let _ = tx.send(DsGenOut { token_ids: self.out_ids, finish_reason, timings });
        }
    }
}
fn remove_abandoned_ds(active: &mut Vec<BatchReq>, free_slots: &mut Vec<usize>) -> usize {
    let mut removed = 0;
    let mut i = 0;
    while i < active.len() {
        if active[i].is_abandoned() {
            let req = active.remove(i);
            free_slots.push(req.slot_id);
            removed += 1;
        } else {
            i += 1;
        }
    }
    removed
}

#[derive(Clone)]
struct DsAppState {
    job_tx: mpsc::Sender<DsJob>,
    tokenizer: Arc<Tokenizer>,
    topo_label: String,
    max_seq: usize,
    prefill_chunk_tokens: usize,
    attention: Arc<DsAttentionGeometry>,
    vocab_size: usize,
    engram_loaded: bool,
    weights_checkpoint: Option<Arc<DeepSeekCheckpoint>>,
}

#[derive(serde::Serialize)]
struct DsAttentionGeometry {
    sliding_window: usize,
    index_topk: usize,
    compress_ratios: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DsDelta {
    None,
    Reasoning(String),
    Content(String),
}

/// Stateful DeepSeek `<think>...</think>` parser shared identically by streaming and non-streaming.
struct DsThinkParser {
    in_think: bool,
    rsn_ids: Vec<u32>,
    rsn_prev_len: usize,
    vis_ids: Vec<u32>,
    vis_prev_len: usize,
    reasoning_tokens: usize,
    visible_tokens: usize,
}

impl DsThinkParser {
    fn new(enable_thinking: bool) -> Self {
        Self {
            in_think: enable_thinking,
            rsn_ids: Vec::new(),
            rsn_prev_len: 0,
            vis_ids: Vec::new(),
            vis_prev_len: 0,
            reasoning_tokens: 0,
            visible_tokens: 0,
        }
    }

    fn utf8_delta(decoded: &str, prev_len: &mut usize) -> String {
        if decoded.ends_with('\u{FFFD}') || decoded.len() <= *prev_len {
            return String::new();
        }
        let mut s = (*prev_len).min(decoded.len());
        while s > 0 && !decoded.is_char_boundary(s) {
            s -= 1;
        }
        let d = decoded[s..].to_string();
        *prev_len = decoded.len();
        d
    }

    fn push_token<F>(&mut self, id: u32, decode: F) -> DsDelta
    where
        F: Fn(&[u32]) -> String,
    {
        if id == DS_EOS {
            return DsDelta::None;
        }
        let is_think_tok = if id == DS_THINK_START {
            self.in_think = true;
            true
        } else if id == DS_THINK_END && self.in_think {
            self.in_think = false;
            true
        } else {
            self.in_think
        };
        if is_think_tok {
            self.reasoning_tokens += 1;
            if id != DS_THINK_START && id != DS_THINK_END {
                self.rsn_ids.push(id);
            }
            let decoded = decode(&self.rsn_ids);
            let d = Self::utf8_delta(&decoded, &mut self.rsn_prev_len);
            if d.is_empty() {
                DsDelta::None
            } else {
                DsDelta::Reasoning(d)
            }
        } else {
            self.visible_tokens += 1;
            self.vis_ids.push(id);
            let decoded = decode(&self.vis_ids);
            let d = Self::utf8_delta(&decoded, &mut self.vis_prev_len);
            if d.is_empty() {
                DsDelta::None
            } else {
                DsDelta::Content(d)
            }
        }
    }

    fn finalize<F>(&self, decode: F) -> (Option<String>, String)
    where
        F: Fn(&[u32]) -> String,
    {
        let rsn = if self.rsn_ids.is_empty() {
            None
        } else {
            Some(decode(&self.rsn_ids))
        };
        let content = decode(&self.vis_ids);
        (rsn, content)
    }
}

fn parse_ds_tokens<F>(token_ids: &[u32], enable_thinking: bool, decode: F) -> (Option<String>, String, usize, usize)
where
    F: Fn(&[u32]) -> String,
{
    let mut parser = DsThinkParser::new(enable_thinking);
    for &id in token_ids {
        let _ = parser.push_token(id, &decode);
    }
    let (rsn, content) = parser.finalize(&decode);
    (rsn, content, parser.visible_tokens, parser.reasoning_tokens)
}

#[derive(Serialize)]
struct CompletionTokensDetails {
    reasoning_tokens: usize,
}

#[derive(Serialize)]
struct PromptTokensDetails {
    cached_tokens: usize,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: PromptTokensDetails,
    completion_tokens_details: CompletionTokensDetails,
}

#[derive(Serialize)]
struct ChatChoiceMsg {
    role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Serialize)]
struct ChatChoice {
    index: usize,
    message: ChatChoiceMsg,
    finish_reason: String,
}

#[derive(Serialize)]
struct ChatResp {
    id: String,
    object: String,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
    timings: Timings,
}

#[derive(Serialize)]
struct CompletionChoice {
    index: usize,
    text: String,
    finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<crate::server::CompletionLogprobs>,
}

#[derive(Serialize)]
struct CompletionResp {
    id: String,
    object: String,
    model: String,
    choices: Vec<CompletionChoice>,
    usage: Usage,
    timings: Timings,
}

fn format_ds1214_chat(
    tok: &Tokenizer,
    messages: &[ChatMessage],
    tools: &Option<Vec<serde_json::Value>>,
    enable_thinking: bool,
) -> Vec<u32> {
    let mut ids = Vec::with_capacity(256);
    ids.push(DS_BOS);

    let mut sys_parts: Vec<String> = Vec::new();
    for m in messages {
        if m.role == "system" {
            if let Some(ref c) = m.content {
                if !c.is_empty() {
                    sys_parts.push(c.clone());
                }
            }
        }
    }
    if let Some(ref tlist) = tools {
        if !tlist.is_empty() {
            let tools_json = serde_json::to_string(tlist).unwrap_or_default();
            sys_parts.push(format!(
                "You have access to the following tools (JSON schema):\n{}\nWhen calling a tool, respond with a JSON object {{\"name\": ..., \"arguments\": ...}}.",
                tools_json
            ));
        }
    }
    if !sys_parts.is_empty() {
        let sys_text = sys_parts.join("\n\n");
        if let Ok(enc) = tok.encode(sys_text, false) {
            ids.extend_from_slice(enc.get_ids());
        }
    }

    for m in messages {
        let content = m.content.as_deref().unwrap_or("");
        match m.role.as_str() {
            "system" => {}
            "user" | "tool" => {
                ids.push(DS_USER);
                if let Ok(enc) = tok.encode(content, false) {
                    ids.extend_from_slice(enc.get_ids());
                }
            }
            "assistant" => {
                ids.push(DS_ASSISTANT);
                ids.push(DS_THINK_END);
                if let Ok(enc) = tok.encode(content, false) {
                    ids.extend_from_slice(enc.get_ids());
                }
                ids.push(DS_EOS);
            }
            _ => {
                ids.push(DS_USER);
                if let Ok(enc) = tok.encode(content, false) {
                    ids.extend_from_slice(enc.get_ids());
                }
            }
        }
    }

    ids.push(DS_ASSISTANT);
    if enable_thinking {
        ids.push(DS_THINK_START);
    } else {
        ids.push(DS_THINK_END);
    }
    ids
}

fn rdma_bcast_bytes(grp: &mut RdmaGroup, data: &mut [u8], slot: usize) {
    let use_1hop = fuego_model::tp::use_switch_1hop_uma(grp);
    const MAX_CHUNK: usize = 4 * 1024 * 1024;
    let mut off = 0usize;
    while off < data.len() {
        let end = (off + MAX_CHUNK).min(data.len());
        if use_1hop {
            grp.broadcast_bytes_1hop(0, &mut data[off..end], slot);
        } else {
            grp.broadcast_bytes(0, &mut data[off..end], slot);
        }
        // Barrier between chunks so root never overwrites a slot before peers finish reading!
        if end < data.len() {
            let _ = grp.allreduce_argmax_f32(0, 0.0, 6);
        }
        off = end;
    }
}

#[derive(Debug, Default, PartialEq)]
struct JobHeader {
    prompt_len: usize,
    max_tokens: usize,
    reuse_len: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    use_spec: bool,
    want_prompt_lp: bool,
    direct_batch: bool,
    restore_snap: bool,
    ignore_eos: bool,
    archive: ArchiveSwitch,
}

impl JobHeader {
    fn encode(&self) -> [u8; 64] {
        let flags = u32::from(self.use_spec)
            | (u32::from(self.want_prompt_lp) << 1)
            | (u32::from(self.direct_batch) << 2)
            | (u32::from(self.restore_snap) << 3)
            | (u32::from(self.ignore_eos) << 4);
        let mut bytes = [0; 64];
        bytes[..4].copy_from_slice(&(self.prompt_len as u32).to_le_bytes());
        bytes[4..8].copy_from_slice(&(self.max_tokens as u32).to_le_bytes());
        bytes[8..12].copy_from_slice(&flags.to_le_bytes());
        bytes[12..16].copy_from_slice(&(self.reuse_len as u32).to_le_bytes());
        bytes[16..20].copy_from_slice(&self.temperature.to_le_bytes());
        bytes[20..24].copy_from_slice(&self.top_p.to_le_bytes());
        bytes[24..32].copy_from_slice(&self.seed.to_le_bytes());
        bytes[32..36].copy_from_slice(&self.archive.save.slot.to_le_bytes());
        bytes[36..40].copy_from_slice(&self.archive.load.slot.to_le_bytes());
        bytes[40..48].copy_from_slice(&self.archive.save.generation.to_le_bytes());
        bytes[48..56].copy_from_slice(&self.archive.load.generation.to_le_bytes());
        bytes[56..60].copy_from_slice(&self.archive.tokens.to_le_bytes());
        bytes
    }

    fn decode(bytes: [u8; 64]) -> Self {
        let word = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let long = |off: usize| u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        let flags = word(8);
        Self {
            prompt_len: word(0) as usize,
            max_tokens: word(4) as usize,
            reuse_len: word(12) as usize,
            temperature: f32::from_bits(word(16)),
            top_p: f32::from_bits(word(20)),
            seed: long(24),
            use_spec: flags & 1 != 0,
            want_prompt_lp: flags & 2 != 0,
            direct_batch: flags & 4 != 0,
            restore_snap: flags & 8 != 0,
            ignore_eos: flags & 16 != 0,
            archive: ArchiveSwitch {
                save: ArchiveKey { slot: word(32), generation: long(40) },
                load: ArchiveKey { slot: word(36), generation: long(48) },
                tokens: word(56),
            },
        }
    }
}

fn encode_batch_stop_mask(cmd: &mut [u8; 256], ignore_eos: impl Iterator<Item = bool>) {
    let mask = ignore_eos.enumerate().fold(0, |mask, (i, ignore)| mask | (u32::from(ignore) << i));
    cmd[12..16].copy_from_slice(&mask.to_le_bytes());
}

fn decode_batch_stop_mask(cmd: &[u8; 256]) -> impl Fn(usize) -> bool {
    let mask = u32::from_le_bytes(cmd[12..16].try_into().unwrap());
    move |i| mask & (1 << i) != 0
}
fn decode_batch_use_spec_mask(cmd: &[u8; 256]) -> impl Fn(usize) -> bool {
    let mask = u32::from_le_bytes(cmd[216..220].try_into().unwrap());
    move |i| mask & (1 << i) != 0
}

/// Broadcast the job header and prompt IDs from rank 0 to ranks 1..3.
fn sync_job_header(rdma: &mut RdmaGroup, rank: usize, prompt_ids: &mut Vec<u32>, header: &mut JobHeader) -> bool {
    let mut bytes = if rank == 0 { header.encode() } else { [0; 64] };
    rdma_bcast_bytes(rdma, &mut bytes, 4);
    let _ = rdma.allreduce_argmax_f32(0, 0.0, 6);
    if rank != 0 {
        *header = JobHeader::decode(bytes);
    }
    let plen = header.prompt_len;
    if plen == 0 {
        return false; // shutdown sentinel
    }

    let mut pbytes = vec![0u8; plen * 4];
    if rank == 0 {
        for (i, &t) in prompt_ids.iter().enumerate() {
            pbytes[i * 4..i * 4 + 4].copy_from_slice(&t.to_le_bytes());
        }
    }
    rdma_bcast_bytes(rdma, &mut pbytes, 5);
    // 12us all-rank barrier so slots 4/5 are 100% drained before Engram uses them during prefill!
    let _ = rdma.allreduce_argmax_f32(0, 0.0, 6);
    if rank != 0 {
        prompt_ids.clear();
        prompt_ids.reserve(plen);
        for i in 0..plen {
            prompt_ids.push(u32::from_le_bytes([
                pbytes[i * 4],
                pbytes[i * 4 + 1],
                pbytes[i * 4 + 2],
                pbytes[i * 4 + 3],
            ]));
        }
    }
    true
}

fn compute_even_prefix_reuse(
    cached: &[u32],
    snap_prompt: &[u32],
    prompt: &[u32],
    win: usize,
    has_dspark: bool,
) -> (usize, bool) {
    // 1. Prefer exact prompt-end window_kv snapshot if prompt shares a substantial prefix (>= 64 tok)
    //    with the snapshotted prompt (100% immune to sliding-window ring wrap from Turn 1 decode!).
    if snap_prompt.len() >= 64 && prompt.len() > 64 {
        let lim = (prompt.len() - 1).min(snap_prompt.len());
        let mut n = 0usize;
        while n < lim && snap_prompt[n] == prompt[n] {
            n += 1;
        }
        n &= !1usize;
        if n >= 64 && snap_prompt.len().saturating_sub(n) <= 2 {
            if has_dspark && n > 0 && prompt.len() - n == 0 {
                n = n.saturating_sub(2);
            }
            if n >= 64 {
                return (n, true);
            }
        }
    }
    // 2. Otherwise reuse live KV ONLY if >= 64 tokens match AND the entire trailing sliding window
    //    [n.saturating_sub(win)..n] is STILL unoverwritten in the ring buffer (cached.len() <= n + win
    //    and cached.len().saturating_sub(win) <= n.saturating_sub(win)).
    if prompt.len() <= 64 || cached.is_empty() {
        return (0, false);
    }
    let lim = (prompt.len() - 1).min(cached.len());
    let mut n = 0usize;
    while n < lim && cached[n] == prompt[n] {
        n += 1;
    }
    n &= !1usize;
    if n < 64 {
        return (0, false);
    }
    // Ring-buffer safety: slots [n.saturating_sub(win)..n] are intact iff cached.len().saturating_sub(win) <= n.saturating_sub(win)
    if cached.len().saturating_sub(win) > n.saturating_sub(win) {
        return (0, false);
    }
    if has_dspark && n > 0 && prompt.len() - n == 0 {
        n = n.saturating_sub(2);
    }
    if n >= 16 { (n, false) } else { (0, false) }
}

#[derive(Default)]
struct PrefixCache {
    live: Vec<u32>,
    snapshot: Vec<u32>,
    // Both records describe the same solo prefill; never sent to other ranks.
    salt: Option<String>,
    stopped: bool,
}

impl PrefixCache {
    fn match_even_prefix(
        &self,
        prompt: &[u32],
        win: usize,
        allow_reuse: bool,
        salt: Option<&str>,
    ) -> (usize, bool) {
        if allow_reuse && self.salt.as_deref() == salt {
            compute_even_prefix_reuse(&self.live, &self.snapshot, prompt, win, true)
        } else {
            (0, false)
        }
    }

    fn begin(&mut self, salt: Option<String>) {
        // Prefill can overwrite live KV even if decode never publishes a new prefix.
        self.live.clear();
        self.salt = salt;
        self.stopped = false;
    }

    fn parkable_tokens(&self) -> usize {
        if self.stopped { self.snapshot.len() } else { self.live.len().max(self.snapshot.len()) }
    }
}

fn emit_tok(stream_tx: &Option<tokio::sync::mpsc::UnboundedSender<StreamItem>>, tok: u32) {
    if let Some(ref tx) = stream_tx {
        let _ = tx.send(StreamItem::Token(tok));
    }
}

fn run_ds1214_worker_loop(
    mut runner: DeepSeekV41Runner,
    mut dspark: Option<DSparkDrafter>,
    rank: usize,
    topo_label: String,
    job_rx: Option<mpsc::Receiver<DsJob>>,
    saved_conversations: usize,
) {
    let conf_thresh: f32 = std::env::var("FUEGO_DSPARK_CONF_THRESH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(-1e9);
    let enable_copy_ext = std::env::var("FUEGO_DSPARK_COPY").as_deref() != Ok("0");
    let draft_copy = DraftCopy {
        enabled: enable_copy_ext,
        max_t: std::env::var("FUEGO_C1_SAM_MAX_T").ok().and_then(|s| s.parse().ok()).unwrap_or(8),
        min_ng: std::env::var("FUEGO_C1_SAM_MIN_NG").ok().and_then(|s| s.parse().ok()).unwrap_or(5),
    };
    let conf_bias = std::env::var("FUEGO_DSPARK_CONF_BIAS").ok().and_then(|s| s.parse().ok()).unwrap_or(2.2);
    let log_ero = std::env::var("FUEGO_LOG_ERO").as_deref() == Ok("1");
    const MAX_BATCH: usize = 16;
    let mut slot_pool: Vec<DsKvSlot> = (0..MAX_BATCH)
        .map(|_| runner.alloc_kv_slot(BATCH_MAX_SEQ))
        .collect();
    let mut jobs = job_rx.map(DsJobQueue::new);
    let max_t_chunk = runner.scratch.max_t;
    let mh_stride = runner.cfg.dspark_target_layer_ids.len() * runner.cfg.hidden_size * 2;
    let win_size = runner.cfg.sliding_window;
    let win_layer_bytes = win_size * runner.cfg.head_dim * 2;
    let win_ring_bytes = win_size * 2 * runner.cfg.head_dim * 2;
    let snap_backbone_win: Vec<fuego_kernels::DeviceBuf> = (0..runner.kv_states.len())
        .map(|_| fuego_kernels::DeviceBuf::alloc_zeroed(win_ring_bytes))
        .collect();
    let snap_dspark_win: Vec<fuego_kernels::DeviceBuf> = dspark
        .as_ref()
        .map(|ds| (0..ds.kv_windows.len()).map(|_| fuego_kernels::DeviceBuf::alloc_zeroed(win_layer_bytes)).collect())
        .unwrap_or_default();
    let mut prefix = PrefixCache::default();
    let mut prefix_archive = PrefixArchive::new(saved_conversations);
    let mut rank_archive = RankArchive::default();

    // Pre-warm cuBLASLt heuristics & T = 1..=8 CUDA graphs ONCE at server startup (eliminates +150-350 ms first-request stalls!)
    unsafe { fuego_kernels::fuego_cublaslt_prewarm_ds1214(runner.stream); }
    if runner.layout.tp_size == 4 && runner.rdma.is_some() {
        let warm_p = vec![DS_BOS, 100, 101, 102, 103, 104, 105, 106];
        let _ = runner.forward_tokens_gpu(&warm_p, 0);
        for wt in 1..=16usize {
            let wtoks = vec![100u32; wt];
            // 1st call sets ffn_warmed[wt-1] = true, 2nd call captures attn_graphs + ffn_graphs!
            let _ = runner.forward_tokens_gpu(&wtoks, warm_p.len());
            let _ = runner.forward_tokens_gpu(&wtoks, warm_p.len());
        }
        // Pre-warm SP4 4K prefill buffers, cuBLASLt plans, and RDMA TX/RX UMA pages once at startup!
        if std::env::var("FUEGO_PREWARM_SP4").map(|v| v != "0").unwrap_or(true) && !runner.profile_enabled {
            let w4k = vec![100u32; 4288];
            let _ = runner.forward_tokens_gpu(&w4k, 0);
        }
        if let Some(ref mut eh) = runner.engram_hash {
            eh.reset();
        }
        unsafe { fuego_kernels::spark_cuda_stream_sync(runner.stream); }
        if rank == 0 {
            println!("[Fuego serve-ds1214 TP4 {}] Pre-captured T=1..16 CUDA Graphs + 4K SP4 prewarm ready!", topo_label);
        }
    }

    loop {
        let mut prompt_ids = Vec::new();
        let mut header = JobHeader::default();
        let mut cache_salt = None;
        let mut stream_tx = None;
        let mut reply_tx = None;
        let mut prompt_logprobs_tx = None;

        let mut pending_batch: Vec<DsJob> = Vec::new();
        let mut can_start_batch = false;

        if rank == 0 {
            let jobs = jobs.as_mut().unwrap();
            match jobs.recv() {
                Ok(job) => {
                    // A one-token lead request does not need to start a batch.
                    can_start_batch = !job.needs_exclusive() && job.max_tokens > 1;
                    let second = if can_start_batch {
                        let coal_us: u64 = std::env::var("FUEGO_COALESCE_US")
                            .ok()
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(1500);
                        if coal_us > 0 {
                            jobs.recv_batch(Some(Duration::from_micros(coal_us)))
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    if let Some(second) = second {
                        // The first two requests coalesced; allow up to 2.5 ms to pack more.
                        pending_batch.push(job);
                        pending_batch.push(second);
                        let deadline = Instant::now() + Duration::from_micros(2500);
                        while pending_batch.len() < MAX_BATCH {
                            let rem = deadline.saturating_duration_since(Instant::now());
                            if rem.is_zero() {
                                break;
                            }
                            let Some(next) = jobs.recv_batch(Some(rem)) else { break };
                            pending_batch.push(next);
                        }
                        prompt_ids = vec![DS_BOS]; // Nonempty header sentinel for batch admission.
                        header.direct_batch = true;
                    } else {
                        if job.is_abandoned() {
                            continue;
                        }
                        prompt_ids = job.prompt_ids;
                        header.max_tokens = job.max_tokens.max(1);
                        header.temperature = job.temperature;
                        header.top_p = job.top_p;
                        header.seed = job.seed;
                        header.want_prompt_lp = job.prompt_logprobs_tx.is_some();
                        header.use_spec = !header.want_prompt_lp && job.use_spec && dspark.is_some();
                        header.ignore_eos = job.ignore_eos;
                        cache_salt = job.cache_salt;
                        stream_tx = job.stream_tx;
                        reply_tx = job.reply_tx;
                        prompt_logprobs_tx = job.prompt_logprobs_tx;
                    }
                }
                Err(_) => {
                    if let Some(ref mut grp) = runner.rdma {
                        let _ = sync_job_header(grp, 0, &mut prompt_ids, &mut header);
                    }
                    break;
                }
            }
        }

        if rank == 0 {
            header.prompt_len = prompt_ids.len();
            ((header.reuse_len, header.restore_snap), header.archive) = prefix_archive.plan(
                &prefix, &prompt_ids, win_size, header.use_spec, cache_salt.as_deref(),
                header.direct_batch,
            );
        }
        if let Some(grp) = &mut runner.rdma {
            if !sync_job_header(grp, rank, &mut prompt_ids, &mut header) {
                break;
            }
        }
        if header.archive.active() {
            let switch = header.archive;
            let local = rank_archive.execute(
                &mut runner, dspark.as_ref(), &snap_backbone_win, &snap_dspark_win, switch,
            );
            let (err, status) = match local {
                Err(err) => (err as u32, 2.0),
                Ok(false) if switch.save.generation != 0 => (0, 1.0),
                Ok(_) => (0, 0.0),
            };
            let (err, status) = runner.rdma.as_mut()
                .map_or((err, status), |grp| grp.allreduce_argmax_f32(err, status, 6));
            assert_ne!(status, 2.0, "DeepSeek solo archive CUDA operation failed: {err}");
            let saved = switch.save.generation != 0 && status == 0.0;
            rank_archive.finish_save(switch.save, saved);
            if rank == 0 {
                prefix_archive.apply(&mut prefix, switch, saved);
            }
        }
        if rank == 0 {
            prefix.begin(cache_salt);
        }
        let JobHeader {
            max_tokens, reuse_len, temperature, top_p, seed, use_spec, want_prompt_lp,
            direct_batch, restore_snap, ignore_eos, ..
        } = header;
        let mut rng = SampleRng::new(seed);
        let is_sampled = temperature > 1e-4;

        let mut first_tok: u32 = DS_EOS;
        let mut last_chunk_len = 0usize;
        let mut prefill_ms = 0.0f64;
        let mut enter_batch: u32 = if direct_batch { 2 } else { 0 };

        if !direct_batch {
        // 1. Prefill suffix [reuse_len..prompt_ids.len()] in <= max_t_chunk chunks!
        let t_pf = Instant::now();
        if restore_snap && reuse_len > 0 {
            unsafe {
                for (kv_st, snap) in runner.kv_states.iter().zip(snap_backbone_win.iter()) {
                    fuego_kernels::spark_cuda_memcpy_d2d_async(kv_st.window_kv.ptr, snap.ptr, win_ring_bytes, runner.stream);
                }
                if let Some(ref ds) = dspark {
                    for (kw, snap) in ds.kv_windows.iter().zip(snap_dspark_win.iter()) {
                        fuego_kernels::spark_cuda_memcpy_d2d_async(kw.ptr, snap.ptr, win_layer_bytes, runner.stream);
                    }
                }
            }
        }
        if reuse_len == 0 {
            if let Some(ref mut eh) = runner.engram_hash {
                eh.reset();
            }
        } else if let Some(ref mut eh) = runner.engram_hash {
            eh.truncate(reuse_len);
        }

        let suffix = &prompt_ids[reuse_len..];
        let mut off = 0usize;
        let mut dspark_seeded = false;
        let mut prompt_lps_out: Vec<Option<f64>> = if want_prompt_lp {
            let mut v = Vec::with_capacity(suffix.len());
            if !suffix.is_empty() {
                v.push(None);
            }
            v
        } else {
            Vec::new()
        };
        while off < suffix.len() {
            let end = (off + max_t_chunk).min(suffix.len());
            let chunk = &suffix[off..end];
            let pos = reuse_len + off;
            let rem_after = suffix.len() - end;
            let need_dspark = !want_prompt_lp && rem_after < win_size;
            let need_out = want_prompt_lp || rem_after == 0 || need_dspark;
            last_chunk_len = if need_out {
                runner.forward_tokens_gpu(chunk, pos).expect("ds1214 server prefill failed")
            } else {
                runner.forward_tokens_gpu_kv_only(chunk, pos).expect("ds1214 server prefill kv_only failed")
            };
            if want_prompt_lp {
                let m = if end < suffix.len() { chunk.len() } else { chunk.len().saturating_sub(1) };
                if m > 0 {
                    let targets = &suffix[off + 1..off + 1 + m];
                    let chunk_lps = runner
                        .prompt_logprobs_for_slice(targets)
                        .expect("ds1214 prompt_logprobs failed");
                    for lp in chunk_lps {
                        prompt_lps_out.push(Some(lp));
                    }
                }
            }
            if let Some(ref mut ds) = dspark {
                if need_dspark {
                    if !dspark_seeded && pos == 0 {
                        ds.seed_prefill_kv(
                            runner.scratch.main_hiddens.ptr,
                            chunk.len(),
                            runner.cos_win.ptr as *const f32,
                            runner.sin_win.ptr as *const f32,
                            &mut runner.scratch,
                            runner.stream,
                        );
                    } else {
                        ds.append_accepted_kv(
                            runner.scratch.main_hiddens.ptr,
                            chunk.len(),
                            pos,
                            runner.cos_win.ptr as *const f32,
                            runner.sin_win.ptr as *const f32,
                            &mut runner.scratch,
                            runner.stream,
                        );
                    }
                    dspark_seeded = true;
                }
            }
            off = end;
        }
        first_tok = if is_sampled {
            let probs = runner
                .nucleus_head_at(last_chunk_len - 1, temperature, top_p)
                .expect("prefill nucleus head failed");
            sample_from_probs(&probs, &mut rng)
        } else {
            runner.greedy_head_last_token(last_chunk_len).expect("prefill head failed").0
        };
        // Snapshot prompt-end window_kv (~10.5 MB GPU D2D, ~0.04 ms) so multi-turn prefix cache
        // stays 100% bit-exact even after Turn 1 generates hundreds of tokens and wraps the 256-slot ring!
        if prompt_ids.len() >= 64 && !want_prompt_lp {
            unsafe {
                for (kv_st, snap) in runner.kv_states.iter().zip(snap_backbone_win.iter()) {
                    fuego_kernels::spark_cuda_memcpy_d2d_async(snap.ptr, kv_st.window_kv.ptr, win_ring_bytes, runner.stream);
                }
                if let Some(ref ds) = dspark {
                    for (kw, snap) in ds.kv_windows.iter().zip(snap_dspark_win.iter()) {
                        fuego_kernels::spark_cuda_memcpy_d2d_async(snap.ptr, kw.ptr, win_layer_bytes, runner.stream);
                    }
                }
            }
            if rank == 0 {
                prefix.snapshot.clone_from(&prompt_ids);
            }
        } else {
            // Prefill overwrote compress_kv / index_k backing the old snapshot.
            prefix.snapshot.clear();
        }
        prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;
        if want_prompt_lp {
            if rank == 0 {
                if let Some(lptx) = prompt_logprobs_tx {
                    let _ = lptx.send((prompt_lps_out, first_tok, prefill_ms));
                }
            }
            continue;
        }
        if runner.profile_enabled && rank == 0 {
            runner.print_profile(&format!("prefill T={} reuse={}", suffix.len(), reuse_len));
            runner.reset_profile();
        }

        // Check if additional concurrent requests arrived during User 0's prefill -> Continuous Multi-User Batching!
        if rank == 0 && can_start_batch && !is_stop(first_tok, ignore_eos) {
            let jobs = jobs.as_mut().unwrap();
            while pending_batch.len() + 1 < MAX_BATCH {
                let Some(job) = jobs.recv_batch(None) else { break };
                pending_batch.push(job);
            }
            if !pending_batch.is_empty() {
                enter_batch = 1;
            }
        }
        if let Some(ref mut grp) = runner.rdma {
            let mut bflag = [0u8; 4];
            if rank == 0 {
                bflag = enter_batch.to_le_bytes();
            }
            rdma_bcast_bytes(grp, &mut bflag, 4);
            let _ = grp.allreduce_argmax_f32(0, 0.0, 6);
            enter_batch = u32::from_le_bytes(bflag);
        }
        }

        if enter_batch != 0 {
            let swapped_u0 = enter_batch == 1;
            let mut slot_seqs: Vec<Vec<u32>> = vec![Vec::new(); MAX_BATCH];
            if swapped_u0 {
                // Swap User 0's already-prefilled KV cache into slot_pool[0] in O(1) (zero GPU copy!)
                slot_seqs[0] = prompt_ids.clone();
                slot_seqs[0].push(first_tok);
                std::mem::swap(&mut runner.kv_states, &mut slot_pool[0].kv_states);
                std::mem::swap(&mut runner.engram_hash, &mut slot_pool[0].engram_hash);
                if let Some(ref ds) = dspark {
                    unsafe {
                        for (si, kw) in ds.kv_windows.iter().enumerate() {
                            fuego_kernels::spark_cuda_memcpy_d2d_async(
                                slot_pool[0].dspark_kv_windows[si].ptr,
                                kw.ptr,
                                win_layer_bytes,
                                runner.stream,
                            );
                        }
                        fuego_kernels::spark_cuda_memcpy_d2d_async(
                            slot_pool[0].dspark_pending_mh.ptr,
                            (runner.scratch.main_hiddens.ptr as *const u8).add((last_chunk_len - 1) * mh_stride)
                                as *const std::ffi::c_void,
                            mh_stride,
                            runner.stream,
                        );
                    }
                    slot_pool[0].dspark_pending_n = 0;
                }
            }

            let enable_batch_dspark = std::env::var("FUEGO_BATCH_DSPARK").map(|v| v != "0").unwrap_or(true);
            let batch_draft_len_env: Option<usize> = std::env::var("FUEGO_BATCH_DRAFT_LEN")
                .ok()
                .and_then(|s| s.parse().ok());

            let mut active: Vec<BatchReq> = Vec::with_capacity(MAX_BATCH);
            let mut free_slots: Vec<usize> = if swapped_u0 {
                (1..MAX_BATCH).rev().collect()
            } else {
                (0..MAX_BATCH).rev().collect()
            };
            if swapped_u0 && rank == 0 {
                emit_tok(&stream_tx, first_tok);
                active.push(BatchReq {
                    slot_id: 0,
                    prompt_tokens: prompt_ids.len(),
                    cached_prefix_tokens: reuse_len,
                    max_tokens,
                    use_spec,
                    ignore_eos,
                    kv_len: prompt_ids.len(),
                    cur_tok: first_tok,
                    out_ids: vec![first_tok],
                    prefill_ms,
                    t_dec: Instant::now(),
                    rounds: 0,
                    peak_accept_width: 0,
                    draft_ms: 0.0,
                    verify_ms: 0.0,
                    stream_tx,
                    reply_tx,
                });
            }

            loop {
                // 1. Admit any pending or newly arrived concurrent requests into free slots!
                if rank == 0 {
                    pending_batch.retain(|job| !job.is_abandoned());
                    let jobs = jobs.as_mut().unwrap();
                    while pending_batch.len() < free_slots.len() {
                        let Some(job) = jobs.recv_batch(None) else { break };
                        pending_batch.push(job);
                    }
                    let removed = remove_abandoned_ds(&mut active, &mut free_slots);
                    if removed > 0 {
                        eprintln!("[fuego] cancelled {removed} DeepSeek batch request(s)");
                    }
                }

                // Decide next lockstep command on rank 0: 1 = PACKED BATCH ADMIT, 2 = STEP, 0 = DONE
                let mut cmd_buf = [0u8; 256];
                let mut admit_jobs: Vec<(usize, DsJob)> = Vec::new();
                if rank == 0 {
                    if !pending_batch.is_empty() && !free_slots.is_empty() {
                        let mut tot_p = 0usize;
                        while !pending_batch.is_empty() && !free_slots.is_empty() {
                            let next_len = pending_batch[0].prompt_ids.len();
                            if !admit_jobs.is_empty() && (next_len > 256 || tot_p + next_len > max_t_chunk) {
                                break;
                            }
                            let job = pending_batch.remove(0);
                            let sid = free_slots.pop().unwrap();
                            tot_p += next_len;
                            admit_jobs.push((sid, job));
                            if next_len > 256 {
                                break;
                            }
                        }
                        cmd_buf[0..4].copy_from_slice(&1u32.to_le_bytes());
                        cmd_buf[4..8].copy_from_slice(&(admit_jobs.len() as u32).to_le_bytes());
                        for (i, (sid, job)) in admit_jobs.iter().enumerate() {
                            let off = 16 + i * 12;
                            cmd_buf[off..off + 4].copy_from_slice(&(*sid as u32).to_le_bytes());
                            cmd_buf[off + 4..off + 8].copy_from_slice(&(job.prompt_ids.len() as u32).to_le_bytes());
                        }
                    } else if !active.is_empty() {
                        let b = active.len();
                        let bs = if enable_batch_dspark && dspark.is_some() {
                            // Empirically optimal bs=3 across c=4..16 (cuts T=96->64 MoE unique experts & straggler spread: +20 tok/s at c=16!)
                            let default_bs = 3usize;
                            batch_draft_len_env.unwrap_or(default_bs).clamp(0, 7)
                        } else {
                            0
                        };
                        cmd_buf[0..4].copy_from_slice(&2u32.to_le_bytes());
                        cmd_buf[4..8].copy_from_slice(&(b as u32).to_le_bytes());
                        cmd_buf[8..12].copy_from_slice(&(bs as u32).to_le_bytes());
                        encode_batch_stop_mask(&mut cmd_buf, active.iter().map(|req| req.ignore_eos));
                        let use_spec_mask = active.iter().enumerate().fold(0u32, |mask, (i, req)| {
                            mask | (u32::from(req.use_spec) << i)
                        });
                        cmd_buf[216..220].copy_from_slice(&use_spec_mask.to_le_bytes());
                        for (i, req) in active.iter().enumerate() {
                            let off = 16 + i * 12;
                            cmd_buf[off..off + 4].copy_from_slice(&(req.slot_id as u32).to_le_bytes());
                            cmd_buf[off + 4..off + 8].copy_from_slice(&req.cur_tok.to_le_bytes());
                            cmd_buf[off + 8..off + 12].copy_from_slice(&(req.kv_len as u32).to_le_bytes());
                        }
                    } else {
                        cmd_buf[0..4].copy_from_slice(&0u32.to_le_bytes());
                    }
                }
                if let Some(ref mut grp) = runner.rdma {
                    rdma_bcast_bytes(grp, &mut cmd_buf, 4);
                    let _ = grp.allreduce_argmax_f32(0, 0.0, 6);
                }
                let cmd = u32::from_le_bytes([cmd_buf[0], cmd_buf[1], cmd_buf[2], cmd_buf[3]]);
                if cmd == 0 {
                    break;
                } else if cmd == 1 {
                    let n_admit = u32::from_le_bytes([cmd_buf[4], cmd_buf[5], cmd_buf[6], cmd_buf[7]]) as usize;
                    let mut a_sids = Vec::with_capacity(n_admit);
                    let mut a_plens = Vec::with_capacity(n_admit);
                    let mut tot_p = 0usize;
                    for i in 0..n_admit {
                        let off = 16 + i * 12;
                        let sid = u32::from_le_bytes([cmd_buf[off], cmd_buf[off + 1], cmd_buf[off + 2], cmd_buf[off + 3]]) as usize;
                        let plen = u32::from_le_bytes([cmd_buf[off + 4], cmd_buf[off + 5], cmd_buf[off + 6], cmd_buf[off + 7]]) as usize;
                        a_sids.push(sid);
                        a_plens.push(plen);
                        tot_p += plen;
                    }
                    let mut pbytes = vec![0u8; tot_p * 4];
                    if rank == 0 {
                        let mut cur = 0usize;
                        for (_, job) in &admit_jobs {
                            for &tk in &job.prompt_ids {
                                pbytes[cur * 4..cur * 4 + 4].copy_from_slice(&tk.to_le_bytes());
                                cur += 1;
                            }
                        }
                    }
                    if let Some(ref mut grp) = runner.rdma {
                        rdma_bcast_bytes(grp, &mut pbytes, 5);
                        let _ = grp.allreduce_argmax_f32(0, 0.0, 6);
                    }
                    let all_pids: Vec<u32> = (0..tot_p)
                        .map(|i| u32::from_le_bytes([pbytes[i * 4], pbytes[i * 4 + 1], pbytes[i * 4 + 2], pbytes[i * 4 + 3]]))
                        .collect();

                    // Packed Batched Prefill (short <= 256, zero window_kv ring collision) OR Full-Speed SP4 Chunked Prefill (> 256!)
                    let t_apf = Instant::now();
                    let first_preds: Vec<(u32, f32)> = if n_admit == 1 && a_plens[0] > 256 {
                        let sid = a_sids[0];
                        slot_seqs[sid] = all_pids.clone();
                        std::mem::swap(&mut runner.kv_states, &mut slot_pool[sid].kv_states);
                        std::mem::swap(&mut runner.engram_hash, &mut slot_pool[sid].engram_hash);
                        if let Some(ref mut eh) = runner.engram_hash {
                            eh.reset();
                        }
                        let mut off = 0usize;
                        let mut lcl = 0usize;
                        let mut ds_seeded = false;
                        while off < all_pids.len() {
                            let end = (off + max_t_chunk).min(all_pids.len());
                            let chunk = &all_pids[off..end];
                            let rem_after = all_pids.len() - end;
                            let need_ds = rem_after < win_size;
                            let need_out = rem_after == 0 || need_ds;
                            lcl = if need_out {
                                runner.forward_tokens_gpu(chunk, off).expect("batch sp4 long prefill failed")
                            } else {
                                runner.forward_tokens_gpu_kv_only(chunk, off).expect("batch sp4 long kv_only failed")
                            };
                            if let Some(ref mut ds) = dspark {
                                if need_ds {
                                    if !ds_seeded && off == 0 {
                                        ds.seed_prefill_kv(
                                            runner.scratch.main_hiddens.ptr,
                                            chunk.len(),
                                            runner.cos_win.ptr as *const f32,
                                            runner.sin_win.ptr as *const f32,
                                            &mut runner.scratch,
                                            runner.stream,
                                        );
                                    } else {
                                        ds.append_accepted_kv(
                                            runner.scratch.main_hiddens.ptr,
                                            chunk.len(),
                                            off,
                                            runner.cos_win.ptr as *const f32,
                                            runner.sin_win.ptr as *const f32,
                                            &mut runner.scratch,
                                            runner.stream,
                                        );
                                    }
                                    ds_seeded = true;
                                }
                            }
                            off = end;
                        }
                        let fp = runner.greedy_head_last_token(lcl).expect("batch sp4 long head failed");
                        if let Some(ref ds) = dspark {
                            unsafe {
                                for (si, kw) in ds.kv_windows.iter().enumerate() {
                                    fuego_kernels::spark_cuda_memcpy_d2d_async(
                                        slot_pool[sid].dspark_kv_windows[si].ptr,
                                        kw.ptr,
                                        win_layer_bytes,
                                        runner.stream,
                                    );
                                }
                                fuego_kernels::spark_cuda_memcpy_d2d_async(
                                    slot_pool[sid].dspark_pending_mh.ptr,
                                    (runner.scratch.main_hiddens.ptr as *const u8).add((lcl - 1) * mh_stride)
                                        as *const std::ffi::c_void,
                                    mh_stride,
                                    runner.stream,
                                );
                            }
                            slot_pool[sid].dspark_pending_n = 0;
                        }
                        std::mem::swap(&mut runner.kv_states, &mut slot_pool[sid].kv_states);
                        std::mem::swap(&mut runner.engram_hash, &mut slot_pool[sid].engram_hash);
                        slot_seqs[sid].push(fp.0);
                        vec![fp]
                    } else {
                        let mut slot_of_tok = Vec::with_capacity(tot_p);
                        let mut pos_of_tok = Vec::with_capacity(tot_p);
                        let mut eval_indices = Vec::with_capacity(n_admit);
                        let mut cur = 0usize;
                        for (local_i, &plen) in a_plens.iter().enumerate() {
                            let sid = a_sids[local_i];
                            slot_seqs[sid] = all_pids[cur..cur + plen].to_vec();
                            for p in 0..plen {
                                slot_of_tok.push(local_i);
                                pos_of_tok.push(p);
                            }
                            cur += plen;
                            eval_indices.push(cur - 1);
                        }
                        let mut pool_opts: Vec<Option<&mut DsKvSlot>> = slot_pool.iter_mut().map(Some).collect();
                        let mut admit_refs: Vec<&mut DsKvSlot> = a_sids.iter().map(|&sid| pool_opts[sid].take().unwrap()).collect();
                        for sr in &mut admit_refs {
                            if let Some(ref mut eh) = sr.engram_hash {
                                eh.reset();
                            }
                        }
                        let preds = runner
                            .forward_varlen_slots_gpu(&mut admit_refs, &all_pids, &slot_of_tok, &pos_of_tok, &eval_indices, true)
                            .expect("packed batch prefill failed");
                        if let Some(ref mut ds) = dspark {
                            ds.seed_batch_prefill_kv(
                                &mut admit_refs,
                                runner.scratch.main_hiddens.ptr,
                                &slot_of_tok,
                                &pos_of_tok,
                                &eval_indices,
                                runner.cos_win.ptr as *const f32,
                                runner.sin_win.ptr as *const f32,
                                &mut runner.scratch,
                                runner.stream,
                            );
                        }
                        drop(admit_refs);
                        for (local_i, &sid) in a_sids.iter().enumerate() {
                            slot_seqs[sid].push(preds[local_i].0);
                        }
                        preds
                    };
                    let apf_ms = t_apf.elapsed().as_secs_f64() * 1e3;

                    if rank == 0 {
                        for (i, (slot_id, job)) in admit_jobs.into_iter().enumerate() {
                            let plen = job.prompt_ids.len();
                            let ft = first_preds[i].0;
                            let mtok = job.max_tokens.max(1);
                            let hit_eos = is_stop(ft, job.ignore_eos);
                            if hit_eos || mtok == 1 {
                                let out_vec = if hit_eos { Vec::new() } else { emit_tok(&job.stream_tx, ft); vec![ft] };
                                let fr = if hit_eos { "stop" } else { "length" }.to_string();
                                let timings = Timings {
                                    prompt_tokens: plen,
                                    cached_prefix_tokens: 0,
                                    completion_tokens: out_vec.len(),
                                    prefill_ms: apf_ms,
                                    decode_ms: 0.0,
                                    tok_per_sec: 0.0,
                                    rounds: 0,
                                    avg_tok_per_round: 1.0,
                                    draft_ms_avg: 0.0,
                                    verify_ms_avg: 0.0,
                                    saguaro_hits: 0,
                                    saguaro_misses: 0,
                                    mode: format!("ds1214-tp4-{}-batch", topo_label),
                                };
                                if let Some(tx) = job.stream_tx {
                                    let _ = tx.send(StreamItem::Done(crate::server::GenerateOut {
                                        token_ids: out_vec,
                                        finish_reason: fr,
                                        timings,
                                    }));
                                } else if let Some(tx) = job.reply_tx {
                                    let _ = tx.send(DsGenOut { token_ids: out_vec, finish_reason: fr, timings });
                                }
                                free_slots.push(slot_id);
                            } else {
                                emit_tok(&job.stream_tx, ft);
                                active.push(BatchReq {
                                    slot_id,
                                    prompt_tokens: plen,
                                    cached_prefix_tokens: 0,
                                    max_tokens: mtok,
                                    use_spec: job.use_spec,
                                    ignore_eos: job.ignore_eos,
                                    kv_len: plen,
                                    cur_tok: ft,
                                    out_ids: vec![ft],
                                    prefill_ms: apf_ms,
                                    t_dec: Instant::now(),
                                    rounds: 0,
                                    peak_accept_width: 0,
                                    draft_ms: 0.0,
                                    verify_ms: 0.0,
                                    stream_tx: job.stream_tx,
                                    reply_tx: job.reply_tx,
                                });
                            }
                        }
                    }
                } else if cmd == 2 {
                    let b = u32::from_le_bytes([cmd_buf[4], cmd_buf[5], cmd_buf[6], cmd_buf[7]]) as usize;
                    let bs = u32::from_le_bytes([cmd_buf[8], cmd_buf[9], cmd_buf[10], cmd_buf[11]]) as usize;
                    let batch_ignores_eos = decode_batch_stop_mask(&cmd_buf);
                    let batch_uses_spec = decode_batch_use_spec_mask(&cmd_buf);
                    let any_batch_spec = (0..b).any(&batch_uses_spec);
                    let mut sids = Vec::with_capacity(b);
                    let mut ctoks = Vec::with_capacity(b);
                    let mut poss = Vec::with_capacity(b);
                    for i in 0..b {
                        let off = 16 + i * 12;
                        sids.push(u32::from_le_bytes([cmd_buf[off], cmd_buf[off + 1], cmd_buf[off + 2], cmd_buf[off + 3]]) as usize);
                        ctoks.push(u32::from_le_bytes([cmd_buf[off + 4], cmd_buf[off + 5], cmd_buf[off + 6], cmd_buf[off + 7]]));
                        poss.push(u32::from_le_bytes([cmd_buf[off + 8], cmd_buf[off + 9], cmd_buf[off + 10], cmd_buf[off + 11]]) as usize);
                    }
                    let mut pool_opts: Vec<Option<&mut DsKvSlot>> = slot_pool.iter_mut().map(Some).collect();
                    let mut slot_refs: Vec<&mut DsKvSlot> = sids.iter().map(|&sid| pool_opts[sid].take().unwrap()).collect();

                    let batch_plan = batch_decode_plan(bs, dspark.is_some(), any_batch_spec);
                    if batch_plan.use_varlen {
                        // Batched DSpark Speculative Step with Spark-Native Per-User Confidence Trimming!
                        // High-confidence code/JSON users verify up to 6 drafts while low-confidence prose users
                        // trim to 1-2 drafts, cutting total MoE verify T by ~35% while keeping ~98% of accepted tokens!
                        let (drafts, batch_confs, this_draft_ms) = if batch_plan.draft {
                            let ds = dspark.as_mut().unwrap();
                            let start_poss: Vec<usize> = poss.iter().map(|&p| p - 1).collect();
                            let td_b = Instant::now();
                            let (drafts, batch_confs) = ds.draft_batch_greedy(
                                &mut slot_refs,
                                &ctoks,
                                &start_poss,
                                bs,
                                runner.embed_w.as_ref().unwrap(),
                                runner.head_w.as_ref().unwrap(),
                                runner.cos_win.ptr as *const f32,
                                runner.sin_win.ptr as *const f32,
                                &mut runner.scratch,
                                runner.rdma.as_mut(),
                                runner.stream,
                            );
                            (drafts, batch_confs, td_b.elapsed().as_secs_f64() * 1e3)
                        } else {
                            (vec![Vec::new(); b], vec![vec![0.0; bs]; b], 0.0)
                        };
                        let batch_ero_max_b: usize = std::env::var("FUEGO_BATCH_ERO_MAX_B")
                            .ok()
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(16);
                        let use_batch_ero = std::env::var("FUEGO_BATCH_ERO").map(|v| v == "1").unwrap_or(false)
                            && b <= batch_ero_max_b;
                        let c4_max_t: usize = std::env::var("FUEGO_C4_MAX_T")
                            .ok()
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(0);
                        let straggler_boost = std::env::var("FUEGO_STRAGGLER_BOOST").map(|v| v != "0").unwrap_or(true);
                        let batch_conf_bias: f32 = std::env::var("FUEGO_BATCH_CONF_BIAS")
                            .ok()
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(3.0);
                        let batch_surv_min: f32 = std::env::var("FUEGO_BATCH_SURV_MIN")
                            .ok()
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(if b >= 8 { 0.25 } else { 0.35 });
                        let batch_conf_thresh: f32 = std::env::var("FUEGO_BATCH_CONF_THRESH")
                            .ok()
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(-1e9);
                        // Progress-Equalized Speculation: boost lagging stragglers to full bs=5 while throttling
                        // far-ahead users so total verify T drops ~25% and all users finish together with zero tail!
                        let progress_eq = std::env::var("FUEGO_PROGRESS_EQ").map(|v| v == "1").unwrap_or(false);
                        let min_seq_len = sids.iter().map(|&sid| slot_seqs[sid].len()).min().unwrap_or(0);
                        let max_seq_len = sids.iter().map(|&sid| slot_seqs[sid].len()).max().unwrap_or(0);
                        let mut ku_raw = vec![bs; b];
                        for i in 0..b {
                            let cur_len = slot_seqs[sids[i]].len();
                            let lead = cur_len.saturating_sub(min_seq_len);
                            let is_straggler = straggler_boost && b >= 2 && (cur_len + 6 < max_seq_len);
                            let mut ku = batch_draft_width(batch_uses_spec(i), bs);
                            if ku > 0 && use_batch_ero && !is_straggler {
                                let mut surv = 1.0f32;
                                ku = 1;
                                for j in 0..bs {
                                    let p = 1.0f32 / (1.0f32 + (-(batch_confs[i][j] + batch_conf_bias)).exp());
                                    surv *= p;
                                    if j == 0 || surv >= batch_surv_min {
                                        ku = j + 1;
                                    } else {
                                        break;
                                    }
                                }
                            } else if ku > 0 && !is_straggler && batch_conf_thresh > -1e8 {
                                for j in 1..bs {
                                    if batch_confs[i][j] < batch_conf_thresh {
                                        ku = j;
                                        break;
                                    }
                                }
                            }
                            if progress_eq && b >= 4 {
                                if lead >= 36 {
                                    ku = ku.min(1);
                                } else if lead >= 24 {
                                    ku = ku.min(2);
                                }
                            }
                            ku_raw[i] = verify_rows_before_index_cutoff(
                                poss[i], ku + 1, runner.cfg.index_topk, &runner.cfg.compress_ratios,
                            ) - 1;
                        }
                        // Stay under T <= 16 fast f16/k32_smallt cliff for b == 4 (kills +22 ms T=17 verify jump!)
                        if b == 4 && c4_max_t >= b && c4_max_t <= 16 {
                            let max_drafts_tot = c4_max_t - b;
                            while ku_raw.iter().sum::<usize>() > max_drafts_tot {
                                // Trim the single lowest-confidence tail draft token across the 4 users!
                                let mut worst_i = 0usize;
                                let mut worst_c = f32::INFINITY;
                                for i in 0..b {
                                    if ku_raw[i] > 1 {
                                        let cf = batch_confs[i][ku_raw[i] - 1];
                                        if cf < worst_c {
                                            worst_c = cf;
                                            worst_i = i;
                                        }
                                    }
                                }
                                if worst_c.is_infinite() { break; }
                                ku_raw[worst_i] -= 1;
                            }
                        }
                        let mut u_drafts: Vec<Vec<u32>> = Vec::with_capacity(b);
                        let mut k_user = Vec::with_capacity(b);
                        let mut u_base = Vec::with_capacity(b);
                        let mut ver_toks = Vec::with_capacity(b * (bs + 4));
                        let mut slot_of_tok = Vec::with_capacity(b * (bs + 4));
                        let mut pos_of_tok = Vec::with_capacity(b * (bs + 4));
                        let mut rem_c4_slack = if b == 4 && c4_max_t >= b && c4_max_t <= 16 {
                            c4_max_t.saturating_sub(b + ku_raw.iter().sum::<usize>())
                        } else {
                            usize::MAX
                        };
                        for i in 0..b {
                            let ku = ku_raw[i];
                            let mut d_vec = drafts[i][..ku].to_vec();
                            // Lockstep Per-User Fuego-SAM Copy Extension (4..6-gram suffix match, up to +3 free tokens!)
                            let sid = sids[i];
                            let seq = &slot_seqs[sid];
                            let max_ext = if enable_copy_ext && ku == bs && d_vec.len() >= 3 && seq.len() >= 10 {
                                let ext = (if b <= 4 { 3usize } else { 2usize }).min(rem_c4_slack);
                                verify_rows_before_index_cutoff(
                                    poss[i], ku + 1 + ext, runner.cfg.index_topk, &runner.cfg.compress_ratios,
                                ) - (ku + 1)
                            } else {
                                0
                            };
                            if max_ext > 0 && poss[i] + ku + max_ext + 2 < BATCH_MAX_SEQ {
                                let mut blk_tmp = Vec::with_capacity(d_vec.len() + 1);
                                blk_tmp.push(ctoks[i]);
                                blk_tmp.extend_from_slice(&d_vec);
                                let max_ng = blk_tmp.len().min(6);
                                'bng: for ng in (4..=max_ng).rev() {
                                    if seq.len() <= ng { continue; }
                                    let tail = &blk_tmp[blk_tmp.len() - ng..];
                                    let h_end = seq.len() - ng;
                                    for pos in (0..h_end).rev() {
                                        if seq[pos..pos + ng] == *tail {
                                            let avail = (seq.len() - (pos + ng)).min(max_ext);
                                            for j in 0..avail {
                                                d_vec.push(seq[pos + ng + j]);
                                            }
                                            if rem_c4_slack != usize::MAX {
                                                rem_c4_slack -= avail;
                                            }
                                            break 'bng;
                                        }
                                    }
                                }
                            }
                            let ku_ext = d_vec.len();
                            u_base.push(ver_toks.len());
                            k_user.push(ku_ext);
                            ver_toks.push(ctoks[i]);
                            slot_of_tok.push(i);
                            pos_of_tok.push(poss[i]);
                            for j in 0..ku_ext {
                                ver_toks.push(d_vec[j]);
                                slot_of_tok.push(i);
                                pos_of_tok.push(poss[i] + 1 + j);
                            }
                            u_drafts.push(d_vec);
                        }
                        let t_tot = ver_toks.len();
                        let eval_indices: Vec<usize> = (0..t_tot).collect();
                        let tv_b = Instant::now();
                        let preds = runner
                            .forward_varlen_slots_gpu(&mut slot_refs, &ver_toks, &slot_of_tok, &pos_of_tok, &eval_indices, false)
                            .expect("batch dspark verify failed");
                        let this_ver_ms = tv_b.elapsed().as_secs_f64() * 1e3;
                        if runner.profile_enabled && rank == 0 && matches!(active.first().map(|r| r.rounds).unwrap_or(99), 2 | 12) {
                            runner.print_profile(&format!("batch_verify b={} T={} (draft={:.2}ms ver={:.2}ms)", b, t_tot, this_draft_ms, this_ver_ms));
                            runner.reset_profile();
                        } else if runner.profile_enabled {
                            runner.reset_profile();
                        }

                        let spec_batch_width = k_user.iter().filter(|&&k| k > 0).count();
                        let mut accepted_all: Vec<(usize, Vec<u32>, bool, bool)> = Vec::with_capacity(b);
                        for i in 0..b {
                            let ignore_eos = batch_ignores_eos(i);
                            let base = u_base[i];
                            let ku = k_user[i];
                            let mut n_match = 0usize;
                            for j in 0..ku {
                                if u_drafts[i][j] == preds[base + j].0 {
                                    n_match += 1;
                                } else {
                                    break;
                                }
                            }
                            let mut emitted = Vec::with_capacity(n_match + 1);
                            let mut hit_eos = false;
                            for j in 0..n_match {
                                let tk = u_drafts[i][j];
                                if is_stop(tk, ignore_eos) {
                                    hit_eos = true;
                                    break;
                                }
                                emitted.push(tk);
                            }
                            let next_tok = preds[base + n_match].0;
                            if !hit_eos {
                                if is_stop(next_tok, ignore_eos) {
                                    hit_eos = true;
                                } else {
                                    emitted.push(next_tok);
                                }
                            }
                            let n_commit = if hit_eos { emitted.len() + 1 } else { n_match + 1 };
                            let sid = sids[i];
                            for &tk in &emitted {
                                slot_seqs[sid].push(tk);
                            }
                            runner.commit_batch_verify_slot(slot_refs[i], poss[i], n_commit, base);
                            accepted_all.push((n_commit, emitted, hit_eos, n_match > 0));
                        }
                        drop(slot_refs);

                        if rank == 0 {
                            let mut keep: Vec<BatchReq> = Vec::with_capacity(active.len());
                            for (i, mut req) in active.into_iter().enumerate() {
                                let (n_commit, emitted, hit_eos, matched_draft) = std::mem::take(&mut accepted_all[i]);
                                req.kv_len += n_commit;
                                req.rounds += 1;
                                if matched_draft {
                                    req.peak_accept_width = req.peak_accept_width.max(spec_batch_width);
                                }
                                req.draft_ms += this_draft_ms;
                                req.verify_ms += this_ver_ms;
                                let end = req.emit_speculative_round(&emitted, hit_eos);
                                if end.is_some() || req.kv_len + bs + 2 >= BATCH_MAX_SEQ {
                                    free_slots.push(req.slot_id);
                                    let mode = if req.use_spec {
                                        format!("ds1214-tp4-{topo_label}-bdspark{b}a{}", req.peak_accept_width)
                                    } else {
                                        format!("ds1214-tp4-{topo_label}-batch{b}")
                                    };
                                    let speculative = req.use_spec;
                                    req.finish(end.unwrap_or("length"), mode, speculative);
                                } else {
                                    keep.push(req);
                                }
                            }
                            active = keep;
                        }
                    } else {
                        let preds = runner
                            .forward_batch_decode_gpu(&mut slot_refs, &ctoks, &poss)
                            .expect("batch decode failed");
                        drop(slot_refs);

                        if rank == 0 {
                            let mut keep: Vec<BatchReq> = Vec::with_capacity(active.len());
                            for (i, mut req) in active.into_iter().enumerate() {
                                let nt = preds[i].0;
                                req.kv_len += 1;
                                req.rounds += 1;
                                let done_eos = is_stop(nt, batch_ignores_eos(i));
                                if !done_eos {
                                    req.out_ids.push(nt);
                                    emit_tok(&req.stream_tx, nt);
                                    req.cur_tok = nt;
                                }
                                let done_len = req.out_ids.len() >= req.max_tokens || req.kv_len + 2 >= BATCH_MAX_SEQ;
                                if done_eos || done_len {
                                    free_slots.push(req.slot_id);
                                    req.finish(if done_eos { "stop" } else { "length" }, format!("ds1214-tp4-{}-batch{}", topo_label, b), false);
                                } else {
                                    keep.push(req);
                                }
                            }
                            active = keep;
                        }
                    }
                }
            }

            // Restore runner's full max_seq=16384 kv_states from slot_pool[0] if swapped
            if swapped_u0 {
                std::mem::swap(&mut runner.kv_states, &mut slot_pool[0].kv_states);
                std::mem::swap(&mut runner.engram_hash, &mut slot_pool[0].engram_hash);
            }
            prefix.snapshot.clear();
            continue;
        }

        // 2. Single-user (c=1) Decode loop (DSpark speculative OR Plain AR)
        let t_dec = Instant::now();
        let mut out_ids: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut finish_reason = "length".to_string();
        let mut rounds = 0usize;
        let mut total_acc = 0usize;
        let mut draft_ms = 0.0f64;
        let mut cancelled = false;
        let mut verify_ms = 0.0f64;

        let mut full_seq: Vec<u32> = Vec::with_capacity(prompt_ids.len() + max_tokens + 8);
        full_seq.extend_from_slice(&prompt_ids);

        if is_stop(first_tok, ignore_eos) {
            finish_reason = "stop".to_string();
        } else {
            out_ids.push(first_tok);
            full_seq.push(first_tok);
            if rank == 0 {
                emit_tok(&stream_tx, first_tok);
            }

            let mut cur_tok = first_tok;
            let mut kv_len = prompt_ids.len();
            let mut last_mh_idx = last_chunk_len - 1;

            if use_spec {
                let ds = dspark.as_mut().unwrap();
                let mut pending_prev_n: usize = 0;
                let mut ema_acc: f32 = 4.2;
                while out_ids.len() < max_tokens && kv_len + 16 < runner.max_seq {
                    let td0 = Instant::now();
                    let mh_ptr = unsafe {
                        if pending_prev_n > 0 {
                            runner.scratch.main_hiddens.ptr as *const std::ffi::c_void
                        } else {
                            (runner.scratch.main_hiddens.ptr as *const u8).add(last_mh_idx * mh_stride)
                                as *const std::ffi::c_void
                        }
                    };
                    // Greedy uses FP8 Markov margins; sampled proposals keep their original arithmetic.
                    let (draft_toks, confs, margins) = ds.draft_block_deferred(
                        cur_tok,
                        mh_ptr,
                        pending_prev_n,
                        kv_len - 1,
                        runner.embed_w.as_ref().unwrap(),
                        runner.head_w.as_ref().unwrap(),
                        runner.cos_win.ptr as *const f32,
                        runner.sin_win.ptr as *const f32,
                        &mut runner.scratch,
                        runner.rdma.as_mut(),
                        runner.stream,
                        !is_sampled,
                    );
                    draft_ms += td0.elapsed().as_secs_f64() * 1e3;

                    let cutoff_limit = verify_rows_before_index_cutoff(
                        kv_len, usize::MAX, runner.cfg.index_topk, &runner.cfg.compress_ratios,
                    );
                    let max_t = greedy_verify_limit(max_tokens, out_ids.len(), runner.max_seq, kv_len)
                        .min(cutoff_limit);
                    let gain = (!is_sampled).then(|| greedy_draft_gain(&confs, &margins, max_t, conf_bias, ema_acc));
                    let k_ver = if let Some(gain) = gain {
                        gain.len - 1
                    } else if conf_thresh > -1e8 {
                        (1..confs.len()).find(|&j| confs[j] < conf_thresh).unwrap_or(confs.len())
                    } else {
                        draft_toks.len()
                    }.min(cutoff_limit - 1);
                    let mut blk = Vec::with_capacity(MAX_VERIFY_T);
                    blk.push(cur_tok);
                    blk.extend_from_slice(&draft_toks[..k_ver]);
                    let sam_ok = k_ver == draft_toks.len() || (k_ver >= 3 && confs[k_ver - 1] >= 0.0);
                    if sam_ok {
                        let suffix = if let Some(gain) = gain {
                            draft_copy.profitable_suffix(&blk, &full_seq, max_t, gain)
                        } else {
                            draft_copy.suffix(&blk, &full_seq, cutoff_limit).0
                        };
                        blk.extend_from_slice(suffix);
                    }
                    let draft_slice = &blk[1..];

                    let tv0 = Instant::now();
                    let (n_match, next_tok) = if is_sampled {
                        let nuc = runner
                            .verify_block_nucleus(&blk, kv_len, temperature, top_p)
                            .expect("verify nucleus failed");
                        let mut nm = 0usize;
                        let mut resampled: Option<u32> = None;
                        for i in 0..draft_slice.len() {
                            match verify_sampled_probs(&nuc[i], draft_slice[i], &mut rng) {
                                Ok(()) => nm += 1,
                                Err(tok) => {
                                    resampled = Some(tok);
                                    break;
                                }
                            }
                        }
                        let nt = match resampled {
                            Some(tok) => tok,
                            None => sample_from_probs(&nuc[nm], &mut rng),
                        };
                        (nm, nt)
                    } else {
                        let preds = runner.verify_block_greedy(&blk, kv_len).expect("verify failed");
                        let mut nm = 0usize;
                        for i in 0..draft_slice.len() {
                            if draft_slice[i] == preds[i].0 {
                                nm += 1;
                            } else {
                                break;
                            }
                        }
                        (nm, preds[nm].0)
                    };
                    let this_ver_ms = tv0.elapsed().as_secs_f64() * 1e3;
                    verify_ms += this_ver_ms;
                    if runner.profile_enabled && rank == 0 && matches!(rounds, 3 | 12) {
                        runner.print_profile(&format!("c1_verify T={} ({:.2}ms)", blk.len(), this_ver_ms));
                        runner.reset_profile();
                    } else if runner.profile_enabled {
                        runner.reset_profile();
                    }
                    if rank == 0 && !is_sampled && rounds < 6 && log_ero {
                        println!("[ERO r={}] k_ver={} blk={} match={} ver={:.1}ms confs={:?}", rounds, k_ver, blk.len(), n_match, this_ver_ms, confs);
                    }
                    let remaining = max_tokens - out_ids.len();
                    let mut hit_eos = false;
                    let mut accepted_match = 0usize;
                    for &tk in &draft_slice[..n_match] {
                        if is_stop(tk, ignore_eos) {
                            hit_eos = true;
                            break;
                        }
                        accepted_match += 1;
                        full_seq.push(tk);
                        if out_ids.len() < max_tokens {
                            out_ids.push(tk);
                            if rank == 0 {
                                emit_tok(&stream_tx, tk);
                            }
                        }
                    }
                    if !hit_eos {
                        if is_stop(next_tok, ignore_eos) {
                            hit_eos = true;
                        } else if out_ids.len() < max_tokens {
                            full_seq.push(next_tok);
                            out_ids.push(next_tok);
                            if rank == 0 {
                                emit_tok(&stream_tx, next_tok);
                            }
                        }
                    }
                    let accepted = accepted_match + usize::from(!hit_eos);
                    let end = speculative_finish_reason(remaining, accepted, hit_eos);
                    let n_commit = if hit_eos { accepted_match + 1 } else { n_match + 1 };
                    runner.commit_verify_state(kv_len, n_commit);
                    // Defer DSpark KV append so next round's single main_proj projects ALL n_commit rows at once!
                    pending_prev_n = n_commit - 1;
                    last_mh_idx = n_commit - 1;
                    cur_tok = next_tok;
                    kv_len += n_commit;
                    rounds += 1;
                    total_acc += n_commit;
                    ema_acc = 0.65 * ema_acc + 0.35 * (n_commit as f32);
                    if let Some(reason) = end {
                        finish_reason = reason.to_string();
                        break;
                    }
                    if broadcast_cancel(
                        &mut runner.rdma,
                        rank,
                        ds_request_abandoned(&stream_tx, &reply_tx),
                    ) {
                        cancelled = true;
                        break;
                    }
                }
                // Flush any deferred DSpark KV rows at end of response so multi-turn prefix reuse stays 100% exact!
                if pending_prev_n > 0 {
                    ds.append_accepted_kv(
                        runner.scratch.main_hiddens.ptr,
                        pending_prev_n + 1,
                        kv_len - (pending_prev_n + 1),
                        runner.cos_win.ptr as *const f32,
                        runner.sin_win.ptr as *const f32,
                        &mut runner.scratch,
                        runner.stream,
                    );
                }
                // Keep exact materialized prefix cached for instant multi-turn TTFT!
                // Note: kv_len tokens are materialized in both backbone & DSpark KV caches.
                if rank == 0 {
                    prefix.live.extend_from_slice(&full_seq[..full_seq.len().min(kv_len)]);
                }
            } else {
                while out_ids.len() < max_tokens && kv_len + 2 < runner.max_seq {
                    let tv0 = Instant::now();
                    let _ = runner.forward_tokens_gpu(&[cur_tok], kv_len).expect("ar step failed");
                    let nt = if is_sampled {
                        let probs = runner
                            .nucleus_head_at(0, temperature, top_p)
                            .expect("ar nucleus head failed");
                        sample_from_probs(&probs, &mut rng)
                    } else {
                        runner.greedy_head_last_token(1).expect("ar head failed").0
                    };
                    verify_ms += tv0.elapsed().as_secs_f64() * 1e3;
                    kv_len += 1;
                    rounds += 1;
                    total_acc += 1;
                    if is_stop(nt, ignore_eos) {
                        finish_reason = "stop".to_string();
                        break;
                    }
                    full_seq.push(nt);
                    out_ids.push(nt);
                    if rank == 0 {
                        emit_tok(&stream_tx, nt);
                    }
                    cur_tok = nt;
                    if broadcast_cancel(
                        &mut runner.rdma,
                        rank,
                        ds_request_abandoned(&stream_tx, &reply_tx),
                    ) {
                        cancelled = true;
                        break;
                    }
                }
            }
        }

        let decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        let tps = if decode_ms > 0.0 {
            out_ids.len() as f64 / (decode_ms * 1e-3)
        } else {
            0.0
        };
        if rank == 0 && !cancelled {
            let timings = Timings {
                prompt_tokens: prompt_ids.len(),
                cached_prefix_tokens: reuse_len,
                completion_tokens: out_ids.len(),
                prefill_ms,
                decode_ms,
                tok_per_sec: tps,
                rounds,
                avg_tok_per_round: if rounds > 0 { total_acc as f64 / rounds as f64 } else { 1.0 },
                draft_ms_avg: if rounds > 0 { draft_ms / rounds as f64 } else { 0.0 },
                verify_ms_avg: if rounds > 0 { verify_ms / rounds as f64 } else { 0.0 },
                saguaro_hits: 0,
                saguaro_misses: 0,
                mode: format!(
                    "ds1214-tp4-{}-{}",
                    topo_label,
                    if use_spec { "dspark" } else { "ar" }
                ),
            };
            let gen_out = DsGenOut {
                token_ids: out_ids,
                finish_reason,
                timings,
            };
            if let Some(tx) = stream_tx {
                let _ = tx.send(StreamItem::Done(crate::server::GenerateOut {
                    token_ids: gen_out.token_ids,
                    finish_reason: gen_out.finish_reason,
                    timings: gen_out.timings,
                }));
            } else if let Some(tx) = reply_tx {
                let _ = tx.send(gen_out);
            }
        } else if rank == 0 {
            // Keep the historically reusable live cut until it is overwritten.
            // If parked, a stopped request contributes only its prompt image.
            prefix.stopped = true;
            eprintln!("[fuego] cancelled DeepSeek request");
        }
    }
}

async fn handle_health(State(st): State<DsAppState>) -> impl IntoResponse {
    Json(serde_json::json!({
        "status": "ok",
        "engine": "fuego-ds1214",
        "tp_size": 4,
        "topology": st.topo_label,
        "model": DS_MODEL_ID,
        "max_model_len": st.max_seq,
        "prefill_chunk_tokens": st.prefill_chunk_tokens,
        "attention": st.attention.as_ref(),
        "engram": st.engram_loaded,
        "weights_checkpoint": st.weights_checkpoint.as_deref(),
        "default_reasoning_effort": "none",
        "supported_reasoning_efforts": ["none", "enabled"],
    }))
}

async fn handle_models(State(st): State<DsAppState>) -> impl IntoResponse {
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": DS_MODEL_ID,
            "object": "model",
            "owned_by": "fuego",
            "max_model_len": st.max_seq,
            "engram": st.engram_loaded,
            "weights_checkpoint": st.weights_checkpoint.as_deref(),
            "default_reasoning_effort": "none",
            "supported_reasoning_efforts": ["none", "enabled"],
        }]
    }))
}

async fn handle_chat(State(st): State<DsAppState>, Json(req): Json<ChatCompletionReq>) -> Response {
    if req.max_tokens == 0 {
        return zero_max_tokens_response();
    }
    let enable_thinking = matches!(
        requested_effort(req.reasoning_effort.as_deref(), req.chat_template_kwargs.as_ref()),
        Some("enabled") | Some("on") | Some("low") | Some("medium") | Some("high")
    );
    let prompt_ids = format_ds1214_chat(&st.tokenizer, &req.messages, &req.tools, enable_thinking);
    let max_allowed = st.max_seq.saturating_sub(16);
    if prompt_ids.len().saturating_add(req.max_tokens) > max_allowed {
        return crate::server::context_overflow_response(st.max_seq, prompt_ids.len(), req.max_tokens);
    }
    let effective_max_tokens = match (req.max_reasoning_tokens, enable_thinking && !req.ignore_eos) {
        (Some(rb), true) => req
            .max_tokens
            .saturating_add(rb)
            .min(max_allowed.saturating_sub(prompt_ids.len())),
        _ => req.max_tokens,
    };
    let model_name = req.model.unwrap_or_else(|| DS_MODEL_ID.to_string());
    let req_id = format!(
        "chatcmpl-fuego-ds-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
    );

    let req_seed = req.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64
    });
    let has_tools = req.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false);

    if req.stream {
        let (stx, srx) = tokio::sync::mpsc::unbounded_channel::<StreamItem>();
        let job = DsJob {
            prompt_ids,
            max_tokens: effective_max_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            seed: req_seed,
            use_spec: req.use_spec,
            ignore_eos: req.ignore_eos,
            cache_salt: req.cache_salt,
            stream_tx: Some(stx),
            reply_tx: None,
            prompt_logprobs_tx: None,
        };
        let _ = st.job_tx.send(job);
        let tok = st.tokenizer.clone();
        let mut parser = DsThinkParser::new(enable_thinking);

        let stream = UnboundedReceiverStream::new(srx).filter_map(move |item| {
            let payload_opt = match item {
                StreamItem::Token(id) => match parser.push_token(id, |ids| tok.decode(ids, true).unwrap_or_default()) {
                    DsDelta::None => None,
                    DsDelta::Reasoning(delta) => Some(
                        serde_json::json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": { "reasoning_content": delta },
                                "finish_reason": null,
                            }]
                        })
                        .to_string(),
                    ),
                    DsDelta::Content(delta) => Some(
                        serde_json::json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": { "content": delta },
                                "finish_reason": null,
                            }]
                        })
                        .to_string(),
                    ),
                },
                StreamItem::Done(out) => {
                    let (completion_tokens, total_tokens) = chat_token_usage(
                        &out.timings, parser.visible_tokens, parser.reasoning_tokens, req.ignore_eos,
                    );
                    Some(serde_json::json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": out.finish_reason,
                        }],
                        "usage": {
                            "prompt_tokens": out.timings.prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": total_tokens,
                            "prompt_tokens_details": {
                                "cached_tokens": out.timings.cached_prefix_tokens,
                            },
                            "completion_tokens_details": {
                                "reasoning_tokens": parser.reasoning_tokens,
                            },
                        },
                        "timings": out.timings,
                    }).to_string())
                }
            };
            payload_opt.map(|payload| Ok::<Event, Infallible>(Event::default().data(payload)))
        });
        let done_stream = tokio_stream::once(Ok::<Event, Infallible>(Event::default().data("[DONE]")));
        return Sse::new(stream.chain(done_stream))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let (rtx, rrx) = tokio::sync::oneshot::channel::<DsGenOut>();
    let job = DsJob {
        prompt_ids,
        max_tokens: effective_max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        seed: req_seed,
        use_spec: req.use_spec,
        ignore_eos: req.ignore_eos,
        cache_salt: req.cache_salt,
        stream_tx: None,
        reply_tx: Some(rtx),
        prompt_logprobs_tx: None,
    };
    let _ = st.job_tx.send(job);
    let Ok(out) = rrx.await else {
        return worker_reply_dropped();
    };
    let (reasoning_content, text, visible_tokens, reasoning_tokens) =
        parse_ds_tokens(&out.token_ids, enable_thinking, |ids| {
            st.tokenizer.decode(ids, true).unwrap_or_default()
        });
    let tool_calls = if has_tools {
        parse_tool_calls(&text, &text)
    } else {
        None
    };
    let finish_reason = if tool_calls.is_some() && !req.ignore_eos && out.finish_reason == "stop" {
        "tool_calls".to_string()
    } else {
        out.finish_reason
    };
    let msg_content = tool_calls.is_none().then_some(text);
    let (completion_tokens, total_tokens) =
        chat_token_usage(&out.timings, visible_tokens, reasoning_tokens, req.ignore_eos);
    let usage = Usage {
        prompt_tokens: out.timings.prompt_tokens,
        completion_tokens,
        total_tokens,
        prompt_tokens_details: PromptTokensDetails {
            cached_tokens: out.timings.cached_prefix_tokens,
        },
        completion_tokens_details: CompletionTokensDetails { reasoning_tokens },
    };
    Json(ChatResp {
        id: req_id,
        object: "chat.completion".to_string(),
        model: model_name,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatChoiceMsg {
                role: "assistant".to_string(),
                content: msg_content,
                reasoning_content,
                tool_calls,
            },
            finish_reason,
        }],
        usage,
        timings: out.timings,
    })
    .into_response()
}

fn worker_reply_dropped() -> Response {
    let body = serde_json::json!({
        "error": {
            "message": "DeepSeek worker dropped the reply",
            "type": "server_error"
        }
    });
    (StatusCode::INTERNAL_SERVER_ERROR, Json(body)).into_response()
}

fn encode_text(tokenizer: &Tokenizer, text: &str, add_special_tokens: bool) -> tokenizers::Result<Vec<u32>> {
    let enc = tokenizer.encode(text, false)?;
    let mut ids = Vec::new();
    if add_special_tokens {
        ids.push(DS_BOS);
    }
    ids.extend_from_slice(enc.get_ids());
    Ok(ids)
}

async fn handle_tokenize(State(st): State<DsAppState>, Json(req): Json<TokenizeReq>) -> Response {
    let Ok(ids) = encode_text(&st.tokenizer, &req.prompt, req.add_special_tokens) else {
        return invalid_prompt_response("could not tokenize prompt");
    };
    Json(serde_json::json!({
        "count": ids.len(),
        "max_model_len": st.max_seq,
        "tokens": ids,
        "token_strs": serde_json::Value::Null,
    }))
    .into_response()
}

async fn handle_completions(State(st): State<DsAppState>, Json(req): Json<CompletionReq>) -> Response {
    let prompt_ids = match &req.prompt {
        CompletionPrompt::Text(text) if text.is_empty() => Vec::new(),
        CompletionPrompt::Text(text) => match encode_text(&st.tokenizer, text, req.add_special_tokens) {
            Ok(ids) => ids,
            Err(_) => return invalid_prompt_response("could not tokenize prompt"),
        },
        CompletionPrompt::TokenIds(ids) => match check_token_ids(ids, st.vocab_size) {
            Some(ids) => ids,
            None => return invalid_prompt_response(&format!(
                "prompt token IDs must be integers from 0 to {}", st.vocab_size - 1
            )),
        },
    };
    if prompt_ids.is_empty() {
        return invalid_prompt_response("prompt must not be empty");
    }
    if prompt_ids.len().saturating_add(req.max_tokens) > st.max_seq.saturating_sub(16) {
        return crate::server::context_overflow_response(st.max_seq, prompt_ids.len(), req.max_tokens);
    }
    let model_name = req.model.unwrap_or_else(|| DS_MODEL_ID.to_string());
    let req_id = format!(
        "cmpl-fuego-ds-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
    );

    let want_prompt_lp = !req.stream && ((req.echo && req.logprobs.is_some()) || req.prompt_logprobs.is_some());
    if req.max_tokens == 0 && !want_prompt_lp {
        return zero_max_tokens_response();
    }
    if want_prompt_lp {
        let (lptx, lprx) = tokio::sync::oneshot::channel();
        let p_ids_clone = prompt_ids.clone();
        let job = DsJob {
            prompt_ids,
            max_tokens: req.max_tokens.min(1),
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            use_spec: false,
            ignore_eos: false,
            cache_salt: None,
            stream_tx: None,
            reply_tx: None,
            prompt_logprobs_tx: Some(lptx),
        };
        let _ = st.job_tx.send(job);
        let Ok((token_logprobs, first_tok, prefill_ms)) = lprx.await else {
            return worker_reply_dropped();
        };
        let gen_ids = if req.max_tokens > 0 && !is_stop(first_tok, req.ignore_eos) {
            vec![first_tok]
        } else {
            Vec::new()
        };
        let gen_text = st.tokenizer.decode(&gen_ids, true).unwrap_or_default();
        let text = if req.echo {
            let prompt_str = match req.prompt {
                CompletionPrompt::Text(text) => text,
                CompletionPrompt::TokenIds(_) => st.tokenizer.decode(&p_ids_clone, false).unwrap_or_default(),
            };
            prompt_str + &gen_text
        } else {
            gen_text
        };
        let tokens: Vec<String> = p_ids_clone
            .iter()
            .map(|&id| st.tokenizer.decode(&[id], false).unwrap_or_default())
            .collect();
        let p_n = p_ids_clone.len();
        let c_n = gen_ids.len();
        return Json(CompletionResp {
            id: req_id,
            object: "text_completion".to_string(),
            model: model_name,
            choices: vec![CompletionChoice {
                index: 0,
                text,
                finish_reason: if c_n == 0 { "stop".to_string() } else { "length".to_string() },
                logprobs: Some(crate::server::CompletionLogprobs { tokens, token_logprobs }),
            }],
            usage: Usage {
                prompt_tokens: p_n,
                completion_tokens: c_n,
                total_tokens: p_n + c_n,
                prompt_tokens_details: PromptTokensDetails { cached_tokens: 0 },
                completion_tokens_details: CompletionTokensDetails { reasoning_tokens: 0 },
            },
            timings: Timings {
                prompt_tokens: p_n,
                cached_prefix_tokens: 0,
                completion_tokens: c_n,
                prefill_ms,
                decode_ms: 0.0,
                tok_per_sec: 0.0,
                rounds: 1,
                avg_tok_per_round: 1.0,
                draft_ms_avg: 0.0,
                verify_ms_avg: prefill_ms,
                saguaro_hits: 0,
                saguaro_misses: 0,
                mode: format!("ds1214-tp4-{}-prompt-logprobs", st.topo_label),
            },
        })
        .into_response();
    }

    let cmpl_seed = req.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64
    });

    if req.stream {
        let (stx, srx) = tokio::sync::mpsc::unbounded_channel::<StreamItem>();
        let job = DsJob {
            prompt_ids,
            max_tokens: req.max_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            seed: cmpl_seed,
            use_spec: req.use_spec,
            ignore_eos: req.ignore_eos,
            cache_salt: req.cache_salt,
            stream_tx: Some(stx),
            reply_tx: None,
            prompt_logprobs_tx: None,
        };
        let _ = st.job_tx.send(job);
        let tok = st.tokenizer.clone();
        let mut acc_ids: Vec<u32> = Vec::new();
        let mut prev_len: usize = 0;

        let stream = UnboundedReceiverStream::new(srx).map(move |item| {
            let payload = match item {
                StreamItem::Token(id) => {
                    acc_ids.push(id);
                    let decoded = tok.decode(&acc_ids, true).unwrap_or_default();
                    let delta = if !decoded.ends_with('\u{FFFD}') && decoded.len() > prev_len {
                        let start = if decoded.is_char_boundary(prev_len) {
                            prev_len
                        } else {
                            let mut s = prev_len.min(decoded.len());
                            while s > 0 && !decoded.is_char_boundary(s) {
                                s -= 1;
                            }
                            s
                        };
                        let d = decoded[start..].to_string();
                        prev_len = decoded.len();
                        d
                    } else {
                        String::new()
                    };
                    serde_json::json!({
                        "id": req_id,
                        "object": "text_completion",
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "text": delta,
                            "finish_reason": null,
                        }]
                    })
                    .to_string()
                }
                StreamItem::Done(out) => serde_json::json!({
                    "id": req_id,
                    "object": "text_completion",
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "text": "",
                        "finish_reason": out.finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": out.timings.prompt_tokens,
                        "completion_tokens": out.timings.completion_tokens,
                        "total_tokens": out.timings.prompt_tokens + out.timings.completion_tokens,
                        "prompt_tokens_details": {
                            "cached_tokens": out.timings.cached_prefix_tokens,
                        },
                        "completion_tokens_details": {
                            "reasoning_tokens": 0,
                        },
                    },
                    "timings": out.timings,
                })
                .to_string(),
            };
            Ok::<Event, Infallible>(Event::default().data(payload))
        });
        let done_stream = tokio_stream::once(Ok::<Event, Infallible>(Event::default().data("[DONE]")));
        return Sse::new(stream.chain(done_stream))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let (rtx, rrx) = tokio::sync::oneshot::channel::<DsGenOut>();
    let job = DsJob {
        prompt_ids,
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        seed: cmpl_seed,
        use_spec: req.use_spec,
        ignore_eos: req.ignore_eos,
        cache_salt: req.cache_salt,
        stream_tx: None,
        reply_tx: Some(rtx),
        prompt_logprobs_tx: None,
    };
    let _ = st.job_tx.send(job);
    let Ok(out) = rrx.await else {
        return worker_reply_dropped();
    };
    let text = st.tokenizer.decode(&out.token_ids, true).unwrap_or_default();
    let usage = Usage {
        prompt_tokens: out.timings.prompt_tokens,
        completion_tokens: out.timings.completion_tokens,
        total_tokens: out.timings.prompt_tokens + out.timings.completion_tokens,
        prompt_tokens_details: PromptTokensDetails {
            cached_tokens: out.timings.cached_prefix_tokens,
        },
        completion_tokens_details: CompletionTokensDetails { reasoning_tokens: 0 },
    };
    Json(CompletionResp {
        id: req_id,
        object: "text_completion".to_string(),
        model: model_name,
        choices: vec![CompletionChoice {
            index: 0,
            text,
            finish_reason: out.finish_reason,
            logprobs: None,
        }],
        usage,
        timings: out.timings,
    })
    .into_response()
}

fn ds_router(state: DsAppState) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route("/tokenize", post(handle_tokenize))
        .route("/v1/chat/completions", post(handle_chat))
        .route("/v1/completions", post(handle_completions))
        .with_state(state)
}

struct DsWorkerSend(DeepSeekV41Runner, Option<DSparkDrafter>);
unsafe impl Send for DsWorkerSend {}
impl DsWorkerSend {
    fn run(self, topo_label: String, rx: mpsc::Receiver<DsJob>, saved_conversations: usize) {
        run_ds1214_worker_loop(self.0, self.1, 0, topo_label, Some(rx), saved_conversations);
    }
}

pub fn run_serve_ds1214(
    model_dir: &str,
    rank: usize,
    topo_str: &str,
    max_seq: usize,
    http_bind: Option<&str>,
    use_dspark: bool,
    use_engram: bool,
    saved_conversations: usize,
) {
    let topo = if topo_str == "ring" {
        Topology::DirectRing
    } else {
        Topology::Switch
    };
    let topo_label = if topo == Topology::DirectRing {
        "ring".to_string()
    } else {
        "switch".to_string()
    };
    let grp = crate::connect_tp4_flex_group(rank, topo, 8 * 1024 * 1024);
    if rank == 0 {
        println!(
            "[Fuego serve-ds1214 TP4 {}] Connected 4 Sparks! Loading 40 backbone layers{}...",
            topo_label,
            if use_dspark { " + 3 DSpark layers" } else { "" }
        );
    }
    let t0 = Instant::now();
    let all_layers: Vec<usize> = (0..40).collect();
    let max_t_alloc: usize = std::env::var("FUEGO_DS1214_MAX_T")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5632);
    let tokenizer = if rank == 0 {
        (|| {
            let bytes = std::fs::read(std::path::Path::new(model_dir).join("tokenizer.json"))
                .map_err(|e| format!("failed to read tokenizer.json: {e}"))?;
            let tokenizer = Tokenizer::from_bytes(&bytes).map_err(|e| format!("failed to parse tokenizer.json: {e}"))?;
            Ok(Some((tokenizer, bytes)))
        })()
    } else {
        Ok(None)
    };
    let tokenizer_json = tokenizer.as_ref()
        .map(|pair| pair.as_ref().map(|(_, bytes)| bytes.as_slice()))
        .map_err(String::as_str);
    let (mut runner, dspark) = DeepSeekV41Runner::load_layers(
        model_dir,
        &all_layers,
        rank,
        4,
        max_seq,
        max_t_alloc,
        true,
        use_engram,
        use_dspark,
        tokenizer_json,
        true,
        Some(grp),
    )
    .expect("DeepSeekV41Runner load failed");

    if rank != 0 {
        run_ds1214_worker_loop(runner, dspark, rank, topo_label, None, 0);
        return;
    }

    let tokenizer = Arc::new(tokenizer.expect("coordinated tokenizer load succeeded").expect("rank zero tokenizer").0);
    let engram_loaded = runner.engram_loaded();
    let loaded_secs = t0.elapsed().as_secs_f64();

    let (tx, rx) = mpsc::channel::<DsJob>();
    let tl_worker = topo_label.clone();
    let vocab_size = runner.cfg.vocab_size;
    let prefill_chunk_tokens = runner.scratch.max_t;
    let weights_checkpoint = runner.weights_checkpoint.take().map(Arc::new);
    let attention = Arc::new(DsAttentionGeometry {
        sliding_window: runner.cfg.sliding_window,
        index_topk: runner.cfg.index_topk,
        compress_ratios: runner.cfg.compress_ratios.clone(),
    });
    let worker_send = DsWorkerSend(runner, dspark);
    std::thread::spawn(move || {
        worker_send.run(tl_worker, rx, saved_conversations);
    });

    let state = DsAppState {
        job_tx: tx,
        tokenizer,
        topo_label,
        max_seq,
        prefill_chunk_tokens,
        attention,
        vocab_size,
        engram_loaded,
        weights_checkpoint,
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio rt");

    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(http_bind.expect("rank zero serves HTTP"))
            .await
            .expect("--http-bind: could not bind HTTP listener");
        let (endpoint, warning) =
            crate::cli::http_listener_start(listener.local_addr().expect("HTTP listener address"));
        println!(
            "[Fuego serve-ds1214 TP4 {}] Loaded in {loaded_secs:.2}s! Listening on {endpoint} (max_seq={max_seq}, DSpark={use_dspark}, Engram={engram_loaded})",
            state.topo_label
        );
        if let Some(warning) = warning {
            eprintln!("{warning}");
        }
        axum::serve(listener, ds_router(state)).await.expect("axum serve");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn greedy_job(seed: u64) -> DsJob {
        DsJob {
            prompt_ids: vec![DS_BOS],
            max_tokens: 2,
            temperature: 0.0,
            top_p: 1.0,
            seed,
            use_spec: true,
            ignore_eos: false,
            cache_salt: None,
            stream_tx: None,
            reply_tx: None,
            prompt_logprobs_tx: None,
        }
    }

    fn test_tokenizer() -> Arc<Tokenizer> {
        Arc::new(Tokenizer::new(
            tokenizers::models::wordlevel::WordLevel::builder()
                .vocab([("test".to_owned(), 100)].into_iter().collect())
                .build().unwrap(),
        ))
    }

    fn abandoned_batch_req(slot_id: usize, stream: bool) -> BatchReq {
        let (stream_tx, reply_tx) = if stream {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            drop(rx);
            (Some(tx), None)
        } else {
            let (tx, rx) = tokio::sync::oneshot::channel();
            drop(rx);
            (None, Some(tx))
        };
        BatchReq {
            slot_id,
            prompt_tokens: 1,
            cached_prefix_tokens: 0,
            max_tokens: 8,
            use_spec: true,
            ignore_eos: false,
            kv_len: 1,
            cur_tok: 1,
            out_ids: vec![1],
            prefill_ms: 0.0,
            t_dec: Instant::now(),
            rounds: 0,
            peak_accept_width: 0,
            draft_ms: 0.0,
            verify_ms: 0.0,
            stream_tx,
            reply_tx,
        }
    }

    #[test]
    fn ds_batch_rows_keep_plain_slots_to_one_token() {
        assert_eq!(
            batch_row_plan(&[true, false, true, true], 5),
            vec![(0, 0, 6), (1, 6, 1), (2, 7, 6), (3, 13, 6)]
        );
        assert_eq!(batch_row_plan(&[false, false, false, false], 5), vec![
            (0, 0, 1), (1, 1, 1), (2, 2, 1), (3, 3, 1)
        ]);
        assert_eq!(batch_row_plan(&[true, true, true], 5), vec![(0, 0, 6), (1, 6, 6), (2, 12, 6)]);
    }

    #[test]
    fn dspark_batch_decode_plan_covers_none_some_all_and_disabled() {
        let none = batch_decode_plan(5, true, false);
        assert_eq!(none, BatchDecodePlan { use_varlen: true, draft: false });

        let any = batch_decode_plan(5, true, true);
        assert_eq!(any, BatchDecodePlan { use_varlen: true, draft: true });

        let no_draft_model = batch_decode_plan(5, false, true);
        assert_eq!(no_draft_model, BatchDecodePlan { use_varlen: false, draft: false });

        let zero_width = batch_decode_plan(0, true, true);
        assert_eq!(zero_width, BatchDecodePlan { use_varlen: false, draft: false });
    }

    #[test]
    fn ds_abandoned_active_requests_release_their_slots() {
        for stream in [false, true] {
            let mut active = vec![abandoned_batch_req(0, stream)];
            let mut free_slots = Vec::new();
            assert_eq!(remove_abandoned_ds(&mut active, &mut free_slots), 1);
            assert!(active.is_empty());
            assert_eq!(free_slots, [0]);
        }

        let mut active = vec![abandoned_batch_req(0, true), abandoned_batch_req(1, false)];
        let mut free_slots = Vec::new();
        assert_eq!(remove_abandoned_ds(&mut active, &mut free_slots), 2);
        assert!(active.is_empty());
        assert_eq!(free_slots, [0, 1]);
    }

    #[test]
    fn ds_greedy_draft_gain_selects_short_or_full_trunk() {
        let margins = [0.0; 5];
        let low_conf = [-20.0; 5];
        assert_eq!(greedy_draft_gain(&low_conf, &margins, 16, 2.2, 4.2).len, 2);

        let high_conf = [4.0; 5];
        let wide_margins = [8.0; 5];
        assert_eq!(greedy_draft_gain(&high_conf, &wide_margins, 16, 2.2, 4.2).len, 6);
        assert_eq!(greedy_draft_gain(&high_conf, &wide_margins, 1, 2.2, 4.2).len, 1);
    }

    #[test]
    fn ds_greedy_draft_respects_output_and_context_limits() {
        let confs = [4.0; 5];
        let margins = [8.0; 5];
        for (emitted, kv_len, expected) in [(0, 100, 6), (98, 100, 2), (0, 126, 2), (0, 127, 1)] {
            let max_t = greedy_verify_limit(100, emitted, 128, kv_len);
            assert_eq!(greedy_draft_gain(&confs, &margins, max_t, 2.2, 4.2).len, expected);
        }
    }

    #[test]
    fn ds_greedy_copied_draft_must_pay_for_added_rows() {
        let policy = DraftCopy { enabled: true, max_t: 10, min_ng: 5 };
        let block = [1, 2, 3, 4, 5];
        let history = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let strong = greedy_draft_gain(&[4.0; 4], &[8.0; 4], 16, 2.2, 4.2);
        assert_eq!(policy.profitable_suffix(&block, &history, 7, strong), &[6, 7]);

        let mut weak = DraftGain::root();
        for p in [0.99, 0.99, 0.99, 0.20] {
            weak.extend(p);
        }
        assert!(policy.profitable_suffix(&block, &history, 10, weak).is_empty());
        assert!(policy.profitable_suffix(&block, &history, 5, strong).is_empty());
    }

    #[test]
    fn ds_job_header_preserves_flags_separately_from_reuse_length() {
        for flags in 0..32 {
            let header = JobHeader {
                prompt_len: 131_072,
                max_tokens: 400,
                reuse_len: (1 << 30) | (1 << 29) | (1 << 28) | 64,
                temperature: 0.8,
                top_p: 0.95,
                seed: 0x1234_5678_89ab_cdef,
                use_spec: flags & 1 != 0,
                want_prompt_lp: flags & 2 != 0,
                direct_batch: flags & 4 != 0,
                restore_snap: flags & 8 != 0,
                ignore_eos: flags & 16 != 0,
                archive: ArchiveSwitch {
                    save: ArchiveKey { slot: 2, generation: 1 << 34 },
                    load: ArchiveKey { slot: 0, generation: 1 << 33 },
                    tokens: 69_632,
                },
            };
            let encoded = header.encode();
            assert_eq!(encoded[8..12], (flags as u32).to_le_bytes());
            assert_eq!(JobHeader::decode(encoded), header);
        }
        assert_eq!(JobHeader::decode([0; 64]).prompt_len, 0);
    }

    #[test]
    fn ds_batch_step_stops_only_eos_enabled_requests() {
        let mut command = [0; 256];
        encode_batch_stop_mask(&mut command, (0..16).map(|i| i == 0 || i == 15));
        let ignore = decode_batch_stop_mask(&command);
        assert_eq!(command[12..16], 0x8001_u32.to_le_bytes());
        assert_eq!(
            (0..16).filter(|&i| !is_stop(DS_EOS, ignore(i))).collect::<Vec<_>>(),
            [0, 15],
        );
        assert!((0..16).all(|i| !is_stop(DS_BOS, ignore(i))));
    }

    #[test]
    fn ds_salt_gates_live_and_snapshot_independently() {
        let prompt = [42; 65];
        for snapshot in [false, true] {
            for (stored, requested, hit) in [
                (None, None, true),
                (Some("a"), Some("a"), true),
                (Some("a"), Some("b"), false),
                (Some("a"), None, false),
                (None, Some("a"), false),
                (None, Some(""), false),
            ] {
                let mut prefix = PrefixCache { salt: stored.map(str::to_owned), ..Default::default() };
                let record = if snapshot { &mut prefix.snapshot } else { &mut prefix.live };
                record.extend_from_slice(&prompt[..64]);
                let expected = if hit { (64, snapshot) } else { (0, false) };
                assert_eq!(
                    prefix.match_even_prefix(&prompt, 256, true, requested),
                    expected,
                );
            }
        }
    }

    fn test_attention_geometry() -> Arc<DsAttentionGeometry> {
        Arc::new(DsAttentionGeometry {
            sliding_window: 128,
            index_topk: 512,
            compress_ratios: vec![0, 4, 128],
        })
    }

    #[tokio::test]
    async fn ds_exact_prefill_http_inputs() {
        use std::io::{Read, Write};
        use std::net::TcpStream;
        use tokio::net::TcpListener;

        let (job_tx, mut job_rx) = mpsc::channel::<DsJob>();
        let state = DsAppState {
            job_tx,
            tokenizer: test_tokenizer(),
            topo_label: "switch".into(),
            max_seq: 131_089,
            prefill_chunk_tokens: 5632,
            attention: test_attention_geometry(),
            vocab_size: 129_280,
            engram_loaded: false,
            weights_checkpoint: None,
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, ds_router(state)).await.unwrap() });
        let post = |path: &'static str, body: serde_json::Value| {
            tokio::task::spawn_blocking(move || {
                let mut socket = TcpStream::connect(address).unwrap();
                socket.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                socket.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
                let body = body.to_string();
                write!(
                    socket,
                    "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len(),
                ).unwrap();
                let mut response = String::new();
                socket.read_to_string(&mut response).unwrap();
                response
            })
        };

        for (request, expected) in [
            (serde_json::json!({"prompt": "test"}), serde_json::json!([0, 100])),
            (serde_json::json!({"prompt": "test", "add_special_tokens": false}), serde_json::json!([100])),
        ] {
            let response = post("/tokenize", request).await.unwrap();
            assert!(response.starts_with("HTTP/1.1 200 "));
            let (_, body) = response.split_once("\r\n\r\n").unwrap();
            let result: serde_json::Value = serde_json::from_str(body).unwrap();
            assert_eq!(result["tokens"], expected);
        }

        for prompt in [
            serde_json::json!([]), serde_json::json!(""), serde_json::json!([-1]),
            serde_json::json!([1.5]), serde_json::json!([129_280]),
            serde_json::json!([4_294_967_296_u64]), serde_json::json!([18_446_744_073_709_551_616_f64]),
        ] {
            let response = post("/v1/completions", serde_json::json!({"prompt": prompt, "max_tokens": 1})).await.unwrap();
            assert!(response.starts_with("HTTP/1.1 400 "), "{response}");
        }

        for prompt in [
            serde_json::json!([1, "2"]), serde_json::json!([true]), serde_json::json!([null]),
            serde_json::json!([{}]), serde_json::json!([[1]]),
        ] {
            let response = post("/v1/completions", serde_json::json!({"prompt": prompt, "max_tokens": 1})).await.unwrap();
            assert!(response.starts_with("HTTP/1.1 422 "), "{response}");
        }

        for (prompt, expected) in [
            (serde_json::json!("test"), vec![DS_BOS, 100]),
            (serde_json::json!(vec![128_800; 131_072]), vec![128_800; 131_072]),
        ] {
            let request = post(
                "/v1/completions",
                serde_json::json!({"prompt": prompt, "max_tokens": 1, "cache_salt": "one", "ignore_eos": true}),
            );
            let (job, rx) = tokio::task::spawn_blocking(move || (job_rx.recv_timeout(Duration::from_secs(5)), job_rx))
                .await.unwrap();
            let job = job.unwrap();
            assert_eq!(job.prompt_ids, expected);
            assert!(job.ignore_eos);
            assert_eq!(job.cache_salt.as_deref(), Some("one"));
            drop(job);
            assert!(request.await.unwrap().starts_with("HTTP/1.1 500 "));
            job_rx = rx;
        }
        server.abort();
    }

    #[test]
    fn ds_solo_prefix_reuses_four_rotating_histories_at_their_isolated_offsets() {
        let histories = [11, 22, 33, 44].map(|agent| vec![agent; 20_000]);
        let request = |archive: &mut PrefixArchive, prefix: &mut PrefixCache, prompt: &[u32]| {
            let ((offset, _), switch) = archive.plan(prefix, prompt, 256, true, None, false);
            archive.apply(prefix, switch, switch.save.generation != 0);
            prefix.begin(None);
            prefix.snapshot = prompt.to_vec();
            // The live ring has wrapped past the prompt; this turn needs the prompt-end image.
            prefix.live = prompt.to_vec();
            prefix.live.extend([100; 500]);
            offset
        };
        let followups = histories.clone().map(|mut history| {
            history.extend([101; 64]);
            history
        });
        let isolated = std::array::from_fn::<_, 4, _>(|i| {
            let mut prefix = PrefixCache::default();
            let mut archive = PrefixArchive::new(0);
            assert_eq!(request(&mut archive, &mut prefix, &histories[i]), 0);
            request(&mut archive, &mut prefix, &followups[i])
        });
        assert_eq!(isolated, [20_000; 4]);

        let mut prefix = PrefixCache::default();
        let mut archive = PrefixArchive::new(3);
        for history in &histories {
            assert_eq!(request(&mut archive, &mut prefix, history), 0);
        }
        let rotated = followups.each_ref().map(|prompt| request(&mut archive, &mut prefix, prompt));
        assert_eq!(rotated, isolated);
    }

    #[test]
    fn ds_stopped_answer_can_reuse_only_the_prompt_end() {
        for capacity in [0, 3] {
            let prompt = vec![42; 20_000];
            let mut prefix = PrefixCache {
                live: prompt.clone(),
                snapshot: prompt.clone(),
                stopped: true,
                ..Default::default()
            };
            prefix.live.extend([43; 500]);
            let mut continue_prompt = prompt;
            continue_prompt.extend([44; 64]);
            let mut archive = PrefixArchive::new(capacity);
            let (reuse, plan) = archive.plan(&prefix, &continue_prompt, 256, true, None, false);
            assert_eq!(reuse, (20_000, true), "archive capacity {capacity}");
            assert!(!plan.active());

            if capacity != 0 {
                let (_, switch) = archive.plan(&prefix, &[55; 65], 256, true, None, false);
                assert_eq!(switch.tokens, 20_000, "only the completed prompt may be parked");
                archive.apply(&mut prefix, switch, true);
                let (reuse, _) = archive.plan(&prefix, &continue_prompt, 256, true, None, false);
                assert_eq!(reuse, (20_000, true), "parked stopped prompt lost its certified cut");
            }
        }
    }

    #[test]
    fn ds_stopped_live_cut_remains_usable_but_is_not_parked_without_a_snapshot() {
        let prompt = [42; 129];
        let prefix = PrefixCache { live: prompt[..128].to_vec(), stopped: true, ..Default::default() };
        for capacity in [0, 3] {
            let mut archive = PrefixArchive::new(capacity);
            let (reuse, plan) = archive.plan(&prefix, &prompt, 256, true, None, false);
            assert_eq!(reuse, (128, false), "archive capacity {capacity}");
            assert!(!plan.active());
            let (reuse, plan) = archive.plan(&prefix, &[43; 129], 256, true, None, false);
            assert_eq!(reuse, (0, false));
            assert!(!plan.active(), "stopped decode alone must not be parked");
        }
    }

    #[test]
    fn ds_live_prefix_is_consumed_before_prefill() {
        let prompt = [42; 65];
        for (allow_reuse, expected) in [(true, (64, false)), (false, (0, false))] {
            let mut prefix = PrefixCache { live: prompt[..64].to_vec(), ..Default::default() };
            assert_eq!(prefix.match_even_prefix(&prompt, 256, allow_reuse, None), expected);
            prefix.begin(None);

            // If decode exits without publishing a prefix, the old one must not be offered again.
            assert_eq!(prefix.match_even_prefix(&prompt, 256, true, None), (0, false));
        }
    }

    #[test]
    fn ds_batch_eligibility_respects_sampling_scoring_and_slot_limit() {
        let mut job = greedy_job(0);
        job.max_tokens = BATCH_MAX_SEQ - 33;
        job.temperature = 1e-4;
        assert!(!job.needs_exclusive(), "greedy request at the slot limit");

        job.temperature = 0.7;
        assert!(job.needs_exclusive(), "sampled request");
        job.temperature = 0.0;

        job.prompt_logprobs_tx = Some(tokio::sync::oneshot::channel().0);
        assert!(job.needs_exclusive(), "scoring request");
        job.prompt_logprobs_tx = None;

        job.max_tokens += 1;
        assert!(job.needs_exclusive(), "request one token over the slot limit");
    }

    #[test]
    fn ds_exclusive_jobs_block_later_batch_arrivals() {
        let (tx, rx) = mpsc::channel();
        let mut queue = DsJobQueue::new(rx);
        let mut sampled = greedy_job(2);
        sampled.temperature = 0.7;
        let mut scoring = greedy_job(4);
        let (scoring_tx, _scoring_rx) = tokio::sync::oneshot::channel();
        scoring.prompt_logprobs_tx = Some(scoring_tx);
        let mut long = greedy_job(6);
        long.max_tokens = BATCH_MAX_SEQ;
        for job in [greedy_job(0), greedy_job(1), sampled, greedy_job(3), scoring, greedy_job(5), long, greedy_job(7)] {
            assert!(tx.send(job).is_ok());
        }
        drop(tx);

        assert_eq!(queue.recv().unwrap().seed, 0);
        assert_eq!(queue.recv_batch(None).unwrap().seed, 1);
        for (exclusive, later) in [(2, 3), (4, 5), (6, 7)] {
            assert!(queue.recv_batch(None).is_none());
            assert!(queue.recv_batch(Some(Duration::ZERO)).is_none());
            assert_eq!(queue.recv().unwrap().seed, exclusive);
            assert_eq!(queue.recv_batch(None).unwrap().seed, later);
        }
        assert!(queue.recv().is_err());
    }

    #[test]
    fn ds_speculative_finish_at_output_limit() {
        // DSpark removes EOS before delivering the accepted text to the request.
        for (accepted, hit_eos, expected) in [
            (&[][..], true, "stop"),
            (&[30][..], true, "stop"),
            (&[30, 31][..], true, "length"),
            (&[30, 31, 32][..], true, "length"),
            (&[30, 31, 32, 33][..], false, "length"),
        ] {
            for stream in [false, true] {
                let (reply_tx, mut reply_rx) = tokio::sync::oneshot::channel();
                let (stream_tx, mut stream_rx) = tokio::sync::mpsc::unbounded_channel();
                let mut req = BatchReq {
                    slot_id: 0,
                    prompt_tokens: 4,
                    cached_prefix_tokens: 0,
                    max_tokens: 3,
                    use_spec: true,
                    ignore_eos: false,
                    kv_len: 4,
                    cur_tok: 29,
                    out_ids: vec![29],
                    prefill_ms: 0.0,
                    t_dec: Instant::now(),
                    rounds: 1,
                    peak_accept_width: 0,
                    draft_ms: 0.0,
                    verify_ms: 0.0,
                    stream_tx: stream.then_some(stream_tx),
                    reply_tx: (!stream).then_some(reply_tx),
                };
                let end = req.emit_speculative_round(accepted, hit_eos).unwrap();
                req.finish(end, "batch".to_string(), true);
                let text = &accepted[..accepted.len().min(2)];
                let (reason, ids) = if stream {
                    for &tk in text {
                        assert!(matches!(stream_rx.try_recv(), Ok(StreamItem::Token(got)) if got == tk));
                    }
                    let StreamItem::Done(out) = stream_rx.try_recv().unwrap() else {
                        panic!("expected stream completion");
                    };
                    (out.finish_reason, out.token_ids)
                } else {
                    let out = reply_rx.try_recv().unwrap();
                    (out.finish_reason, out.token_ids)
                };
                assert_eq!(reason, expected, "accepted {accepted:?}, stream {stream}");
                assert_eq!(&ids[1..], text);
            }
        }
    }

    #[tokio::test]
    async fn ds_speculative_length_reaches_both_http_endpoints() {
        let tool_text = r#"{"name":"lookup","arguments":{"id":7}}"#;
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab([("[UNK]".into(), 0), (tool_text.into(), 100)].into_iter().collect())
            .unk_token("[UNK]".into()).build().unwrap();
        let (job_tx, job_rx) = mpsc::channel::<DsJob>();
        let state = DsAppState {
            job_tx, tokenizer: Tokenizer::new(model).into(), topo_label: "switch".into(),
            max_seq: 1024, prefill_chunk_tokens: 512, attention: test_attention_geometry(), vocab_size: 128,
            engram_loaded: false, weights_checkpoint: None,
        };
        let worker = std::thread::spawn(move || {
            for job in job_rx {
                let mut req = BatchReq {
                    slot_id: 0, prompt_tokens: job.prompt_ids.len(), cached_prefix_tokens: 0,
                    max_tokens: job.max_tokens, use_spec: job.use_spec, ignore_eos: job.ignore_eos, kv_len: job.prompt_ids.len(),
                    cur_tok: 100, out_ids: Vec::new(), prefill_ms: 0.0, t_dec: Instant::now(),
                    rounds: 1, peak_accept_width: 0, draft_ms: 0.0, verify_ms: 0.0,
                    stream_tx: job.stream_tx, reply_tx: job.reply_tx,
                };
                let end = req.emit_speculative_round(&[100, 101], true).unwrap();
                req.finish(end, "test".into(), true);
            }
        });
        for stream in [false, true] {
            let chat = serde_json::from_value(serde_json::json!({
                "messages": [{"role":"user","content":"test"}], "reasoning_effort":"none",
                "tools": [{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],
                "stream": stream, "max_tokens": 1
            })).unwrap();
            let completion = serde_json::from_value(serde_json::json!({
                "prompt": [100], "stream": stream, "max_tokens": 1
            })).unwrap();
            let chat = crate::server::terminal_completion(handle_chat(State(state.clone()), Json(chat)).await, stream).await;
            if !stream {
                assert_eq!(chat["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "lookup");
            }
            let completion = crate::server::terminal_completion(
                handle_completions(State(state.clone()), Json(completion)).await, stream,
            ).await;
            for terminal in [chat, completion] {
                assert_eq!(terminal["choices"][0]["finish_reason"], "length");
                assert_eq!(terminal["timings"]["completion_tokens"], 1);
            }
        }
        drop(state);
        worker.join().unwrap();
    }

    #[test]
    fn ds_batch_finish_reports_reuse_from_prefill() {
        let prompt = [42; 65];
        let cached_prefix_tokens = 64;
        let (reply_tx, mut reply_rx) = tokio::sync::oneshot::channel();
        let (stream_tx, mut stream_rx) = tokio::sync::mpsc::unbounded_channel();
        for (stream_tx, reply_tx, speculative) in [
            (Some(stream_tx), None, true),
            (None, Some(reply_tx), false),
        ] {
            BatchReq {
                slot_id: 0,
                prompt_tokens: prompt.len(),
                cached_prefix_tokens,
                max_tokens: 2,
                use_spec: speculative,
                ignore_eos: false,
                kv_len: prompt.len() + 1,
                cur_tok: 43,
                out_ids: vec![42, 43],
                prefill_ms: 0.0,
                t_dec: Instant::now(),
                rounds: 1,
                peak_accept_width: 0,
                draft_ms: 0.0,
                verify_ms: 0.0,
                stream_tx,
                reply_tx,
            }
            .finish("length", "batch".to_string(), speculative);
        }

        let StreamItem::Done(out) = stream_rx.try_recv().unwrap() else {
            panic!("expected stream completion");
        };
        assert_eq!(out.timings.cached_prefix_tokens, 64);
        assert_eq!(reply_rx.try_recv().unwrap().timings.cached_prefix_tokens, 64);
    }

    #[test]
    fn ds_recv_skips_disconnected_clients_in_arrival_order() {
        let (tx, rx) = mpsc::channel();
        let mut queue = DsJobQueue::new(rx);
        let mut deferred = greedy_job(0);
        let (scoring_tx, scoring_rx) = tokio::sync::oneshot::channel();
        deferred.prompt_logprobs_tx = Some(scoring_tx);
        assert!(tx.send(deferred).is_ok());
        assert!(queue.recv_batch(None).is_none());
        drop(scoring_rx);

        let mut disconnected = greedy_job(1);
        disconnected.reply_tx = Some(tokio::sync::oneshot::channel().0);
        for job in [disconnected, greedy_job(2), greedy_job(3)] {
            assert!(tx.send(job).is_ok());
        }
        drop(tx);

        assert_eq!(queue.recv().unwrap().seed, 2);
        assert_eq!(queue.recv().unwrap().seed, 3);
        assert!(queue.recv().is_err());
    }

    #[test]
    fn ds_recv_batch_skips_disconnected_clients_in_arrival_order() {
        let (tx, rx) = mpsc::channel();
        let mut queue = DsJobQueue::new(rx);
        let mut deferred = greedy_job(0);
        deferred.temperature = 0.7;
        let (stream_tx, stream_rx) = tokio::sync::mpsc::unbounded_channel();
        deferred.stream_tx = Some(stream_tx);
        assert!(tx.send(deferred).is_ok());
        assert!(queue.recv_batch(None).is_none());
        drop(stream_rx);

        let mut disconnected = greedy_job(1);
        disconnected.reply_tx = Some(tokio::sync::oneshot::channel().0);
        for job in [disconnected, greedy_job(2), greedy_job(3)] {
            assert!(tx.send(job).is_ok());
        }
        drop(tx);

        assert_eq!(queue.recv_batch(Some(Duration::from_secs(1))).unwrap().seed, 2);
        assert_eq!(queue.recv_batch(None).unwrap().seed, 3);
        assert!(queue.recv_batch(None).is_none());
    }

    #[tokio::test]
    async fn ds_dropped_replies_return_internal_server_error() {
        let (job_tx, job_rx) = mpsc::channel::<DsJob>();
        let state = DsAppState {
            job_tx,
            tokenizer: test_tokenizer(),
            topo_label: "switch".to_owned(),
            max_seq: 1024,
            prefill_chunk_tokens: 512,
            attention: test_attention_geometry(),
            vocab_size: 128,
            engram_loaded: false,
            weights_checkpoint: None,
        };
        let worker = std::thread::spawn(move || {
            for job in job_rx {
                drop(job);
            }
        });

        for request in [
            serde_json::json!({"prompt": "test", "echo": true, "logprobs": 1, "max_tokens": 1}),
            serde_json::json!({"prompt": "test", "prompt_logprobs": 1, "max_tokens": 1}),
            serde_json::json!({"prompt": "test", "max_tokens": 1}),
        ] {
            let req = serde_json::from_value(request).unwrap();
            let response = handle_completions(State(state.clone()), Json(req)).await;
            assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        }

        let chat = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "test"}],
            "max_tokens": 1
        })).unwrap();
        let response = handle_chat(State(state), Json(chat)).await;
        worker.join().unwrap();
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }

    fn mock_decode(ids: &[u32]) -> String {
        let mut s = String::new();
        for &id in ids {
            match id {
                100 => s.push_str("Step 1. "),
                101 => s.push_str("Step 2."),
                200 => s.push_str("Answer: "),
                201 => s.push_str("42"),
                _ => {}
            }
        }
        s
    }

    #[test]
    fn ds_stream_and_nonstream_match_thinking_on() {
        let toks = vec![100, 101, DS_THINK_END, 200, 201, DS_EOS];
        let mut stream_p = DsThinkParser::new(true);
        let mut streamed_rsn = String::new();
        let mut streamed_vis = String::new();
        for &t in &toks {
            match stream_p.push_token(t, mock_decode) {
                DsDelta::Reasoning(d) => streamed_rsn.push_str(&d),
                DsDelta::Content(d) => streamed_vis.push_str(&d),
                DsDelta::None => {}
            }
        }
        let (batch_rsn, batch_vis, vis_n, rsn_n) = parse_ds_tokens(&toks, true, mock_decode);
        assert_eq!(streamed_rsn, "Step 1. Step 2.");
        assert_eq!(streamed_vis, "Answer: 42");
        assert_eq!(batch_rsn.as_deref(), Some("Step 1. Step 2."));
        assert_eq!(batch_vis, "Answer: 42");
        assert_eq!(stream_p.visible_tokens, vis_n);
        assert_eq!(stream_p.reasoning_tokens, rsn_n);
        assert_eq!(vis_n, 2);
        assert_eq!(rsn_n, 3); // 2 thought tokens + DS_THINK_END
    }

    #[test]
    fn ds_thinking_off_zero_reasoning() {
        let toks = vec![200, 201, DS_EOS];
        let (rsn, vis, vis_n, rsn_n) = parse_ds_tokens(&toks, false, mock_decode);
        assert!(rsn.is_none());
        assert_eq!(vis, "Answer: 42");
        assert_eq!(vis_n, 2);
        assert_eq!(rsn_n, 0);
    }

    #[test]
    fn ds_truncated_mid_thought_never_leaks() {
        let toks = vec![100, 101];
        let (rsn, vis, vis_n, rsn_n) = parse_ds_tokens(&toks, true, mock_decode);
        assert_eq!(rsn.as_deref(), Some("Step 1. Step 2."));
        assert_eq!(vis, "");
        assert_eq!(vis_n, 0);
        assert_eq!(rsn_n, 2);
    }

    #[test]
    fn ds_unexpected_think_while_off_is_isolated() {
        let toks = vec![DS_THINK_START, 100, DS_THINK_END, 200];
        let (rsn, vis, vis_n, rsn_n) = parse_ds_tokens(&toks, false, mock_decode);
        assert_eq!(rsn.as_deref(), Some("Step 1. "));
        assert_eq!(vis, "Answer: ");
        assert_eq!(vis_n, 1);
        assert_eq!(rsn_n, 3);
    }

    #[test]
    fn ds_lossless_speculative_sampling_matches_exact_target_distribution() {
        let cands = vec![(10u32, 2.0f32), (20u32, 1.4f32), (30u32, 0.8f32), (40u32, -5.0f32)];
        let temp = 0.6f32;
        let top_p = 0.95f32;
        let exact = build_nucleus_probs(&cands, temp, top_p);
        // Token 40 should be pruned by top_p=0.95
        assert!(exact.iter().all(|&(id, _)| id != 40));

        let mut rng = SampleRng::new(123456789);
        let mut counts = std::collections::HashMap::new();
        let n = 60_000usize;
        // Propose draft_tok = 20 every time; lossless rejection sampling must still match exact p(x)!
        for _ in 0..n {
            let emitted = match verify_sampled_probs(&exact, 20, &mut rng) {
                Ok(()) => 20,
                Err(tok) => tok,
            };
            *counts.entry(emitted).or_insert(0usize) += 1;
        }
        for &(id, p_exp) in &exact {
            let p_obs = *counts.get(&id).unwrap_or(&0) as f64 / n as f64;
            assert!(
                (p_obs - p_exp).abs() < 0.01,
                "tok {}: observed {:.4} != expected {:.4}",
                id,
                p_obs,
                p_exp
            );
        }
    }
}
