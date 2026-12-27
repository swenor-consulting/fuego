//! Production OpenAI-compatible HTTP/SSE server for DeepSeek-V4.1-Flash (DS1214) on 4 DGX Sparks
//! (Switch 1-Hop Direct AND Switchless Ring 2-Hop):
//! - `GET /health`, `GET /v1/models`, `POST /tokenize`, `POST /v1/chat/completions`, `POST /v1/completions`
//! - True token-by-token SSE streaming (`stream: true`) + full JSON mode (`stream: false`)
//! - Exact multi-turn Prefix KV Cache reuse (aligned to even ratio-2 Compressor boundary!)
//! - Official DS1214 chat template + optional `<think>` mode + OpenAI `tools` prompt injection
//! - DSpark 3-layer block-diffusion speculative decode with raw-logit confidence gating + copy-window

use crate::server::{
    chat_token_usage, check_token_ids, invalid_prompt_response, parse_tool_calls, requested_effort,
    zero_max_tokens_response, ChatCompletionReq, ChatMessage, CompletionPrompt, CompletionReq,
    StreamItem, Timings, TokenizeReq, ToolCall,
};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use fuego_model::deepseek_v41::{DSparkDrafter, DeepSeekV41Runner, DsKvSlot};
use fuego_rdma::{RdmaGroup, Topology};
use serde::Serialize;
use std::convert::Infallible;
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;

const DS_BOS: u32 = 0; // <｜begin▁of▁sentence｜>
const DS_EOS: u32 = 1; // <｜end▁of▁sentence｜>
const DS_SYSTEM: u32 = 128799; // <｜System｜>
const DS_USER: u32 = 128803; // <｜User｜>
const DS_ASSISTANT: u32 = 128804; // <｜Assistant｜>
const DS_THINK_START: u32 = 128821; // <think>
const DS_THINK_END: u32 = 128822; // </think>

const DS_MODEL_ID: &str = "deepseek-v4.1-flash";
const DS_DEFAULT_REASONING_EFFORT: &str = "none";
const DS_REASONING_EFFORTS: [(&str, Option<u8>); 8] = [
    (DS_DEFAULT_REASONING_EFFORT, None),
    ("enabled", Some(75)),
    ("on", Some(75)),
    ("low", Some(50)),
    ("medium", Some(75)),
    ("high", Some(75)),
    ("xhigh", Some(75)),
    ("max", Some(100)),
];
const BATCH_MAX_SEQ: usize = 10240;

fn ds_supported_efforts() -> [&'static str; DS_REASONING_EFFORTS.len()] {
    DS_REASONING_EFFORTS.map(|(name, _)| name)
}

fn ds_reasoning_effort(req: &ChatCompletionReq) -> Result<Option<u8>, &str> {
    let kwargs = req.chat_template_kwargs.as_ref();
    let requested = requested_effort(req.reasoning_effort.as_deref(), kwargs).or_else(|| {
        ["thinking", "enable_thinking"]
            .iter()
            .any(|key| kwargs.and_then(|kw| kw.get(key)).and_then(|v| v.as_bool()) == Some(true))
            .then_some("enabled")
    });
    let name = requested.unwrap_or(DS_DEFAULT_REASONING_EFFORT);
    DS_REASONING_EFFORTS
        .iter()
        .find_map(|&(candidate, score)| (candidate == name).then_some(score))
        .ok_or(name)
}

fn is_stop(token: u32, ignore_eos: bool) -> bool {
    token == DS_EOS && !ignore_eos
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
    ignore_eos: bool,
    kv_len: usize,
    cur_tok: u32,
    out_ids: Vec<u32>,
    prefill_ms: f64,
    t_dec: Instant,
    rounds: usize,
    draft_ms: f64,
    verify_ms: f64,
    stream_tx: Option<tokio::sync::mpsc::UnboundedSender<StreamItem>>,
    reply_tx: Option<tokio::sync::oneshot::Sender<DsGenOut>>,
}

impl BatchReq {
    fn finish(self, hit_eos: bool, mode: String, speculative: bool) {
        let decode_ms = self.t_dec.elapsed().as_secs_f64() * 1e3;
        let completion_tokens = self.out_ids.len();
        let finish_reason = if hit_eos { "stop" } else { "length" }.to_string();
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

#[derive(Clone)]
struct DsAppState {
    job_tx: mpsc::Sender<DsJob>,
    tokenizer: Arc<Tokenizer>,
    plain_tokenizer: Arc<Tokenizer>,
    topo_label: String,
    max_seq: usize,
    prefill_chunk_tokens: usize,
    vocab_size: usize,
    engram_loaded: bool,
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

fn ds_plain_tokenizer(tokenizer: &Tokenizer) -> Tokenizer {
    let mut plain = tokenizer.clone();
    plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
    plain
}

fn append_ds_plain(ids: &mut Vec<u32>, tok: &Tokenizer, text: &str) {
    if !text.is_empty() {
        if let Ok(enc) = tok.encode_fast(text, false) {
            ids.extend_from_slice(enc.get_ids());
        }
    }
}

fn append_ds_assistant(ids: &mut Vec<u32>, tok: &Tokenizer, content: &str) {
    // The official renderer only interprets grounding markers in old assistant text.
    const GROUNDING: [(&str, u32); 8] = [
        ("ref｜>", 129278),
        ("/ref｜>", 129277),
        ("box｜>", 129276),
        ("/box｜>", 129275),
        ("point｜>", 129274),
        ("/point｜>", 129273),
        ("polygon｜>", 129272),
        ("/polygon｜>", 129271),
    ];
    let mut start = 0;
    for (offset, marker) in content.match_indices("<｜") {
        let suffix = &content[offset + marker.len()..];
        if let Some(&(spelling, id)) = GROUNDING.iter().find(|&&(s, _)| suffix.starts_with(s)) {
            append_ds_plain(ids, tok, &content[start..offset]);
            ids.push(id);
            start = offset + marker.len() + spelling.len();
        }
    }
    append_ds_plain(ids, tok, &content[start..]);
}

fn format_ds1214_chat(
    tok: &Tokenizer,
    plain_tok: &Tokenizer,
    messages: &[ChatMessage],
    tools: &[serde_json::Value],
    effort: Option<u8>,
) -> Vec<u32> {
    if !tools.is_empty()
        || messages.iter().any(|m| {
            m.role == "tool"
                || matches!(&m.tool_calls, crate::server::OrderedJson::Array(calls) if !calls.is_empty())
        })
    {
        return format_legacy_ds1214_chat(tok, messages, tools, effort.is_some());
    }

    // DeepseekV41Encoding (deepseek-recipe-encoding 0.2.0) tokenizes each
    // contiguous plain-text span together, with added vocabulary disabled.
    let mut ids = Vec::with_capacity(256);
    ids.push(DS_BOS);
    let mut messages = messages.iter().peekable();
    if let Some(effort) = effort.filter(|_| messages.peek().is_some()) {
        ids.push(DS_SYSTEM);
        let mut text = format!(
            "Reasoning Effort: {effort} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        );
        if let Some(system) = messages.next_if(|m| m.role == "system") {
            text.push_str(system.content.as_deref().unwrap_or(""));
        }
        append_ds_plain(&mut ids, plain_tok, &text);
    }

    while let Some(message) = messages.next() {
        let content = message.content.as_deref().unwrap_or("");
        match message.role.as_str() {
            "system" => {
                ids.push(DS_SYSTEM);
                append_ds_plain(&mut ids, plain_tok, content);
            }
            "assistant" => {
                ids.extend([DS_ASSISTANT, DS_THINK_END]);
                append_ds_assistant(&mut ids, plain_tok, content);
                ids.push(DS_EOS);
            }
            "user" => {
                ids.push(DS_USER);
                if let Some(next) = messages.next_if(|m| m.role == "user") {
                    let mut joined = content.to_owned();
                    joined.push_str("\n\n");
                    joined.push_str(next.content.as_deref().unwrap_or(""));
                    while let Some(next) = messages.next_if(|m| m.role == "user") {
                        joined.push_str("\n\n");
                        joined.push_str(next.content.as_deref().unwrap_or(""));
                    }
                    append_ds_plain(&mut ids, plain_tok, &joined);
                } else {
                    append_ds_plain(&mut ids, plain_tok, content);
                }
            }
            _ => {
                ids.push(DS_USER);
                append_ds_plain(&mut ids, plain_tok, content);
            }
        }
    }
    ids.extend([DS_ASSISTANT, if effort.is_some() { DS_THINK_START } else { DS_THINK_END }]);
    ids
}

fn format_legacy_ds1214_chat(
    tok: &Tokenizer,
    messages: &[ChatMessage],
    tools: &[serde_json::Value],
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
    if !tools.is_empty() {
        let tools_json = serde_json::to_string(tools).unwrap_or_default();
        sys_parts.push(format!(
            "You have access to the following tools (JSON schema):\n{}\nWhen calling a tool, respond with a JSON object {{\"name\": ..., \"arguments\": ...}}.",
            tools_json
        ));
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
}

impl JobHeader {
    fn encode(&self) -> [u8; 32] {
        let flags = u32::from(self.use_spec)
            | (u32::from(self.want_prompt_lp) << 1)
            | (u32::from(self.direct_batch) << 2)
            | (u32::from(self.restore_snap) << 3)
            | (u32::from(self.ignore_eos) << 4);
        let mut bytes = [0; 32];
        bytes[..4].copy_from_slice(&(self.prompt_len as u32).to_le_bytes());
        bytes[4..8].copy_from_slice(&(self.max_tokens as u32).to_le_bytes());
        bytes[8..12].copy_from_slice(&flags.to_le_bytes());
        bytes[12..16].copy_from_slice(&(self.reuse_len as u32).to_le_bytes());
        bytes[16..20].copy_from_slice(&self.temperature.to_le_bytes());
        bytes[20..24].copy_from_slice(&self.top_p.to_le_bytes());
        bytes[24..].copy_from_slice(&self.seed.to_le_bytes());
        bytes
    }

    fn decode(bytes: [u8; 32]) -> Self {
        let word = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let flags = word(8);
        Self {
            prompt_len: word(0) as usize,
            max_tokens: word(4) as usize,
            reuse_len: word(12) as usize,
            temperature: f32::from_bits(word(16)),
            top_p: f32::from_bits(word(20)),
            seed: u64::from_le_bytes(bytes[24..].try_into().unwrap()),
            use_spec: flags & 1 != 0,
            want_prompt_lp: flags & 2 != 0,
            direct_batch: flags & 4 != 0,
            restore_snap: flags & 8 != 0,
            ignore_eos: flags & 16 != 0,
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

/// Broadcast the job header and prompt IDs from rank 0 to ranks 1..3.
fn sync_job_header(rdma: &mut RdmaGroup, rank: usize, prompt_ids: &mut Vec<u32>, header: &mut JobHeader) -> bool {
    let mut bytes = if rank == 0 { header.encode() } else { [0; 32] };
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
}

impl PrefixCache {
    fn take_even_prefix_reuse(
        &mut self,
        prompt: &[u32],
        win: usize,
        allow_reuse: bool,
        salt: Option<String>,
    ) -> (usize, bool) {
        let reuse = if allow_reuse && self.salt == salt {
            compute_even_prefix_reuse(&self.live, &self.snapshot, prompt, win, true)
        } else {
            (0, false)
        };
        // Prefill can overwrite live KV even if decode never publishes a new prefix.
        self.live.clear();
        self.salt = salt;
        reuse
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
) {
    let conf_thresh: f32 = std::env::var("FUEGO_DSPARK_CONF_THRESH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(-1e9);
    let enable_copy_ext = std::env::var("FUEGO_DSPARK_COPY").map(|v| v != "0").unwrap_or(true);
    let enable_tree = std::env::var("FUEGO_TREE_DSPARK").map(|v| v != "0").unwrap_or(true);
    let tree_margin: f32 = std::env::var("FUEGO_TREE_MARGIN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2.0);
    let tree_max_nodes: usize = std::env::var("FUEGO_TREE_MAX_NODES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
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
            (header.reuse_len, header.restore_snap) =
                prefix.take_even_prefix_reuse(&prompt_ids, win_size, header.use_spec, cache_salt);
        }
        if let Some(grp) = &mut runner.rdma {
            if !sync_job_header(grp, rank, &mut prompt_ids, &mut header) {
                break;
            }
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
                    ignore_eos,
                    kv_len: prompt_ids.len(),
                    cur_tok: first_tok,
                    out_ids: vec![first_tok],
                    prefill_ms,
                    t_dec: Instant::now(),
                    rounds: 0,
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
                                    ignore_eos: job.ignore_eos,
                                    kv_len: plen,
                                    cur_tok: ft,
                                    out_ids: vec![ft],
                                    prefill_ms: apf_ms,
                                    t_dec: Instant::now(),
                                    rounds: 0,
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

                    if bs > 0 && dspark.is_some() {
                        // Batched DSpark Speculative Step with Spark-Native Per-User Confidence Trimming!
                        // High-confidence code/JSON users verify up to 6 drafts while low-confidence prose users
                        // trim to 1-2 drafts, cutting total MoE verify T by ~35% while keeping ~98% of accepted tokens!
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
                        let this_draft_ms = td_b.elapsed().as_secs_f64() * 1e3;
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
                            let mut ku = bs;
                            if use_batch_ero && !is_straggler {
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
                            } else if !is_straggler && batch_conf_thresh > -1e8 {
                                for j in 1..bs {
                                    if batch_confs[i][j] < batch_conf_thresh {
                                        ku = j;
                                        break;
                                    }
                                }
                            }
                            if progress_eq && b >= 4 {
                                if lead >= 36 {
                                    ku = 1;
                                } else if lead >= 24 {
                                    ku = ku.min(2);
                                }
                            }
                            ku_raw[i] = ku;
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
                            let max_ext = (if b <= 4 { 3usize } else { 2usize }).min(rem_c4_slack);
                            if enable_copy_ext && max_ext > 0 && ku == bs && d_vec.len() >= 3 && seq.len() >= 10 && poss[i] + d_vec.len() + max_ext + 2 < BATCH_MAX_SEQ {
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

                        let mut accepted_all: Vec<(usize, Vec<u32>, bool)> = Vec::with_capacity(b);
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
                            accepted_all.push((n_commit, emitted, hit_eos));
                        }
                        drop(slot_refs);

                        if rank == 0 {
                            let mut keep: Vec<BatchReq> = Vec::with_capacity(active.len());
                            for (i, mut req) in active.into_iter().enumerate() {
                                let (n_commit, emitted, hit_eos) = std::mem::take(&mut accepted_all[i]);
                                req.kv_len += n_commit;
                                req.rounds += 1;
                                req.draft_ms += this_draft_ms;
                                req.verify_ms += this_ver_ms;
                                for tk in emitted {
                                    if req.out_ids.len() < req.max_tokens {
                                        req.out_ids.push(tk);
                                        emit_tok(&req.stream_tx, tk);
                                        req.cur_tok = tk;
                                    }
                                }
                                let done_len = req.out_ids.len() >= req.max_tokens || req.kv_len + bs + 2 >= BATCH_MAX_SEQ;
                                if hit_eos || done_len {
                                    free_slots.push(req.slot_id);
                                    req.finish(hit_eos, format!("ds1214-tp4-{}-bdspark{}", topo_label, b), true);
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
                                    req.finish(done_eos, format!("ds1214-tp4-{}-batch{}", topo_label, b), false);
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
                    if enable_tree && !is_sampled {
                        let draft = ds.draft_block_tree(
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
                            conf_thresh,
                            tree_margin,
                            tree_max_nodes,
                            enable_copy_ext,
                            &full_seq,
                            ema_acc,
                        );
                        draft_ms += td0.elapsed().as_secs_f64() * 1e3;

                        let tv0 = Instant::now();
                        let preds = runner
                            .verify_block_tree_greedy(&draft.tokens, &draft.parents, kv_len)
                            .expect("tree verify failed");
                        verify_ms += tv0.elapsed().as_secs_f64() * 1e3;

                        let mut accepted_nodes: Vec<usize> = Vec::with_capacity(draft.tokens.len());
                        let mut accepted_tokens: Vec<u32> = Vec::with_capacity(draft.tokens.len());
                        accepted_nodes.push(0);
                        accepted_tokens.push(draft.tokens[0]);
                        let mut cur_node = 0usize;
                        let mut hit_eos = false;
                        loop {
                            let pred_tok = preds[cur_node].0;
                            if is_stop(pred_tok, ignore_eos) {
                                finish_reason = "stop".to_string();
                                hit_eos = true;
                                break;
                            }
                            if let Some(child_idx) = (cur_node + 1..draft.tokens.len())
                                .find(|&j| draft.parents[j] == cur_node as i32 && draft.tokens[j] == pred_tok)
                            {
                                full_seq.push(pred_tok);
                                if out_ids.len() < max_tokens {
                                    out_ids.push(pred_tok);
                                    if rank == 0 {
                                        emit_tok(&stream_tx, pred_tok);
                                    }
                                }
                                accepted_nodes.push(child_idx);
                                accepted_tokens.push(pred_tok);
                                cur_node = child_idx;
                                if out_ids.len() >= max_tokens {
                                    break;
                                }
                            } else {
                                full_seq.push(pred_tok);
                                if out_ids.len() < max_tokens {
                                    out_ids.push(pred_tok);
                                    if rank == 0 {
                                        emit_tok(&stream_tx, pred_tok);
                                    }
                                }
                                break;
                            }
                        }
                        let next_tok = preds[cur_node].0;
                        let n_commit = accepted_nodes.len();
                        runner.commit_verify_tree_state(kv_len, &draft.parents, &accepted_nodes, &accepted_tokens);
                        // Defer DSpark KV append so next round's single main_proj projects ALL n_commit rows at once!
                        pending_prev_n = n_commit - 1;
                        last_mh_idx = n_commit - 1;
                        cur_tok = next_tok;
                        kv_len += n_commit;
                        rounds += 1;
                        total_acc += n_commit;
                        ema_acc = 0.65 * ema_acc + 0.35 * (n_commit as f32);
                        if hit_eos {
                            break;
                        }
                        continue;
                    }
                    let (draft_toks, confs) = ds.draft_block_greedy_deferred(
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
                        -1e9, // evaluate all draft confidences for ERO optimal verify length!
                    );
                    draft_ms += td0.elapsed().as_secs_f64() * 1e3;

                    // Adaptive Rolling-Acceptance ERO Controller:
                    // When this request is accepting well (ema_acc >= 3.3, e.g. code/JSON/agentic), keep full bs=5
                    // so noisy conf_dot never cuts high-acceptance rounds short; on low-acc prose (ema_acc < 3.3),
                    // dynamically trim uncertain tail drafts to save ~7 ms/round!
                    let ero_acc_thresh: f32 = std::env::var("FUEGO_DSPARK_ERO_ACC_THRESH")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(2.85);
                    let use_ero = std::env::var("FUEGO_DSPARK_ERO").map(|v| v == "1").unwrap_or(false)
                        && ema_acc < ero_acc_thresh;
                    let conf_bias: f32 = std::env::var("FUEGO_DSPARK_CONF_BIAS")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(3.8);
                    let ero_slope: f32 = std::env::var("FUEGO_DSPARK_ERO_SLOPE")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(3.3);
                    let mut k_ver = draft_toks.len();
                    if use_ero && !draft_toks.is_empty() {
                        const DRAFT_MS: f32 = 3.4;
                        const VER_BASE: f32 = 15.5;
                        let mut surv = 1.0f32;
                        let mut cur_exp = 1.0f32;
                        let mut best_tps = 1.0f32 / (DRAFT_MS + VER_BASE);
                        let mut best_k = 0usize;
                        for (j, &cf) in confs.iter().enumerate() {
                            let p = 1.0f32 / (1.0f32 + (-(cf + conf_bias)).exp());
                            surv *= p;
                            cur_exp += surv;
                            let t_n = (j + 2).min(16);
                            let ver_est = VER_BASE + ((t_n - 1) as f32) * ero_slope;
                            let tps = cur_exp / (DRAFT_MS + ver_est);
                            if tps > best_tps {
                                best_tps = tps;
                                best_k = j + 1;
                            }
                        }
                        if best_k == 0 && !confs.is_empty() {
                            let p0 = 1.0f32 / (1.0f32 + (-(confs[0] + conf_bias)).exp());
                            if p0 >= 0.25 {
                                best_k = 1;
                            }
                        }
                        k_ver = best_k.max(1).min(draft_toks.len());
                    } else if conf_thresh > -1e8 {
                        for j in 1..draft_toks.len() {
                            if confs[j] < conf_thresh {
                                k_ver = j;
                                break;
                            }
                        }
                    }
                    let mut blk = Vec::with_capacity(16);
                    blk.push(cur_tok);
                    blk.extend_from_slice(&draft_toks[..k_ver]);
                    // High-precision 4..6-gram Fuego-SAM prompt/output copy extension (up to T <= 16 inside CUDA Graph!)
                    // Gate strictly on raw conf >= 0.0 (kills dead copy tokens on low-conf prose like chat_tech!)
                    let c1_sam_max_t: usize = std::env::var("FUEGO_C1_SAM_MAX_T")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(8);
                    let sam_ok = k_ver == draft_toks.len()
                        || (k_ver >= 3 && confs.get(k_ver - 1).copied().unwrap_or(-10.0) >= 0.0);
                    let c1_sam_min_ng: usize = std::env::var("FUEGO_C1_SAM_MIN_NG")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(5);
                    if enable_copy_ext && sam_ok && blk.len() >= c1_sam_min_ng && blk.len() < c1_sam_max_t && full_seq.len() >= 10 {
                        let max_ng = blk.len().min(6);
                        'ng_loop: for ng in (c1_sam_min_ng..=max_ng).rev() {
                            if full_seq.len() <= ng { continue; }
                            let tail = &blk[blk.len() - ng..];
                            let h_end = full_seq.len() - ng;
                            for pos in (0..h_end).rev() {
                                if full_seq[pos..pos + ng] == *tail {
                                    let avail = (full_seq.len() - (pos + ng)).min(4).min(c1_sam_max_t - blk.len());
                                    for j in 0..avail {
                                        blk.push(full_seq[pos + ng + j]);
                                    }
                                    break 'ng_loop;
                                }
                            }
                        }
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
                    if rank == 0 && rounds < 6 && std::env::var("FUEGO_LOG_ERO").map(|v| v == "1").unwrap_or(false) {
                        println!("[ERO r={}] k_ver={} blk={} match={} ver={:.1}ms confs={:?}", rounds, k_ver, blk.len(), n_match, this_ver_ms, confs);
                    }
                    let mut hit_eos = false;
                    let mut emitted_match = 0usize;
                    for i in 0..n_match {
                        let tk = draft_slice[i];
                        if is_stop(tk, ignore_eos) {
                            finish_reason = "stop".to_string();
                            hit_eos = true;
                            break;
                        }
                        emitted_match += 1;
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
                            finish_reason = "stop".to_string();
                            hit_eos = true;
                        } else if out_ids.len() < max_tokens {
                            full_seq.push(next_tok);
                            out_ids.push(next_tok);
                            if rank == 0 {
                                emit_tok(&stream_tx, next_tok);
                            }
                        }
                    }
                    let n_commit = if hit_eos { emitted_match + 1 } else { n_match + 1 };
                    runner.commit_verify_state(kv_len, n_commit);
                    // Defer DSpark KV append so next round's single main_proj projects ALL n_commit rows at once!
                    pending_prev_n = n_commit - 1;
                    last_mh_idx = n_commit - 1;
                    cur_tok = next_tok;
                    kv_len += n_commit;
                    rounds += 1;
                    total_acc += n_commit;
                    ema_acc = 0.65 * ema_acc + 0.35 * (n_commit as f32);
                    if hit_eos {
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
                }
            }
        }

        let decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        let tps = if decode_ms > 0.0 {
            out_ids.len() as f64 / (decode_ms * 1e-3)
        } else {
            0.0
        };
        if rank == 0 {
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
        "engram": st.engram_loaded,
        "default_reasoning_effort": DS_DEFAULT_REASONING_EFFORT,
        "supported_reasoning_efforts": ds_supported_efforts(),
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
            "default_reasoning_effort": DS_DEFAULT_REASONING_EFFORT,
            "supported_reasoning_efforts": ds_supported_efforts(),
        }]
    }))
}

async fn handle_chat(State(st): State<DsAppState>, Json(req): Json<ChatCompletionReq>) -> Response {
    if req.max_tokens == 0 {
        return zero_max_tokens_response();
    }
    let effort = match ds_reasoning_effort(&req) {
        Ok(effort) => effort,
        Err(name) => {
            let valid = ds_supported_efforts().join(", ");
            return (StatusCode::BAD_REQUEST, Json(serde_json::json!({
                "error": {
                    "message": format!("Unsupported reasoning_effort '{name}'. Supported values: {valid}."),
                    "type": "invalid_request_error",
                    "param": "reasoning_effort",
                    "code": "invalid_value"
                }
            }))).into_response();
        }
    };
    let enable_thinking = effort.is_some();
    let tools = req.tools.as_deref().unwrap_or_default();
    let has_tools = !tools.is_empty();
    let prompt_ids = format_ds1214_chat(&st.tokenizer, &st.plain_tokenizer, &req.messages, tools, effort);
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
    let (msg_content, finish_reason) = if tool_calls.is_some() {
        (None, if req.ignore_eos { out.finish_reason } else { "tool_calls".to_string() })
    } else {
        (Some(text), out.finish_reason)
    };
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
    fn run(self, topo_label: String, rx: mpsc::Receiver<DsJob>) {
        run_ds1214_worker_loop(self.0, self.1, 0, topo_label, Some(rx));
    }
}

pub fn run_serve_ds1214(
    model_dir: &str,
    rank: usize,
    topo_str: &str,
    max_seq: usize,
    http_bind: &str,
    use_dspark: bool,
    use_engram: bool,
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
    let runner = DeepSeekV41Runner::load_layers(
        model_dir,
        &all_layers,
        rank,
        4,
        max_seq,
        max_t_alloc,
        true,
        use_engram,
        Some(grp),
    )
    .expect("DeepSeekV41Runner load failed");
    let dspark = if use_dspark {
        let mut ds = DSparkDrafter::load(model_dir, rank, 4, max_t_alloc).expect("DSpark load failed");
        ds.init_mxfp4_head(runner.head_w.as_ref().unwrap(), runner.stream);
        Some(ds)
    } else {
        None
    };

    if rank != 0 {
        run_ds1214_worker_loop(runner, dspark, rank, topo_label, None);
        return;
    }

    let tok_path = format!("{}/tokenizer.json", model_dir);
    let tokenizer = Arc::new(Tokenizer::from_file(&tok_path).expect("load DS1214 tokenizer.json"));
    let plain_tokenizer = Arc::new(ds_plain_tokenizer(&tokenizer));
    let engram_loaded = runner.engram_loaded();
    println!(
        "[Fuego serve-ds1214 TP4 {}] Loaded in {:.2}s! Listening on http://{} (max_seq={}, DSpark={}, Engram={})",
        topo_label,
        t0.elapsed().as_secs_f64(),
        http_bind,
        max_seq,
        use_dspark,
        engram_loaded
    );

    let (tx, rx) = mpsc::channel::<DsJob>();
    let tl_worker = topo_label.clone();
    let vocab_size = runner.cfg.vocab_size;
    let prefill_chunk_tokens = runner.scratch.max_t;
    let worker_send = DsWorkerSend(runner, dspark);
    std::thread::spawn(move || {
        worker_send.run(tl_worker, rx);
    });

    let state = DsAppState {
        job_tx: tx,
        tokenizer,
        plain_tokenizer,
        topo_label,
        max_seq,
        prefill_chunk_tokens,
        vocab_size,
        engram_loaded,
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio rt");

    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(http_bind).await.expect("bind HTTP");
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

    const QUESTION: &str = "What is 2 + 2?";
    const QUESTION_OFF: &[u32] = &[0, 128803, 3085, 344, 223, 20, 940, 223, 20, 33, 128804, 128822];
    const QUESTION_50: &[u32] = &[
        0, 128799, 77666, 288, 9504, 482, 28, 223, 1328, 343, 16801, 223, 19, 15, 1457,
        14, 270, 4077, 270, 1990, 14, 270, 850, 15146, 270, 22805, 868,
        128803, 3085, 344, 223, 20, 940, 223, 20, 33, 128804, 128821,
    ];
    const QUESTION_75: &[u32] = &[
        0, 128799, 77666, 288, 9504, 482, 28, 223, 2402, 343, 16801, 223, 19, 15, 1457,
        14, 270, 4077, 270, 1990, 14, 270, 850, 15146, 270, 22805, 868,
        128803, 3085, 344, 223, 20, 940, 223, 20, 33, 128804, 128821,
    ];
    const QUESTION_100: &[u32] = &[
        0, 128799, 77666, 288, 9504, 482, 28, 223, 1457, 343, 16801, 223, 19, 15, 1457,
        14, 270, 4077, 270, 1990, 14, 270, 850, 15146, 270, 22805, 868,
        128803, 3085, 344, 223, 20, 940, 223, 20, 33, 128804, 128821,
    ];

    fn prompt_tokenizers() -> (Tokenizer, Tokenizer) {
        // Reduced BPE from DeepSeek-V4.1-Flash-1214 tokenizer.json at
        // 1589ebaad349c28fa53ee02584ff0b48c1728522 (MIT; see ds1214_prompt_tokenizer.LICENSE).
        // Retains the merge paths and IDs for these cases. Expected IDs came
        // from the full tokenizer on the V4.1 template's plain spans, not Fuego.
        let mut tok = Tokenizer::from_bytes(include_bytes!("ds1214_prompt_tokenizer.json"))
            .expect("load DeepSeek V4.1 test vocabulary");
        tok.add_tokens([tokenizers::AddedToken::from("<｜Assistant｜>", false)])
            .expect("register a literal control-token spelling");
        let plain = ds_plain_tokenizer(&tok);
        (tok, plain)
    }

    fn assert_chat_prompt(
        tokenizers: &(Tokenizer, Tokenizer),
        request: serde_json::Value,
        expected: &[u32],
    ) {
        let req: ChatCompletionReq = serde_json::from_value(request.clone()).unwrap();
        let actual = format_ds1214_chat(
            &tokenizers.0,
            &tokenizers.1,
            &req.messages,
            req.tools.as_deref().unwrap_or_default(),
            ds_reasoning_effort(&req).unwrap(),
        );
        assert_eq!(actual, expected, "{request}");
    }

    #[test]
    fn ds_chat_effort_has_official_token_ids() {
        let tok = prompt_tokenizers();
        for (fields, expected) in [
            (serde_json::json!({}), QUESTION_OFF),
            (serde_json::json!({"reasoning_effort": "none"}), QUESTION_OFF),
            (serde_json::json!({"reasoning_effort": "low"}), QUESTION_50),
            (serde_json::json!({"reasoning_effort": "medium"}), QUESTION_75),
            (serde_json::json!({"reasoning_effort": "high"}), QUESTION_75),
            (serde_json::json!({"reasoning_effort": "xhigh"}), QUESTION_75),
            (serde_json::json!({"reasoning_effort": "max"}), QUESTION_100),
            (serde_json::json!({"reasoning_effort": "enabled"}), QUESTION_75),
            (serde_json::json!({"reasoning_effort": "on", "tools": []}), QUESTION_75),
            (serde_json::json!({"chat_template_kwargs": {"thinking": true}}), QUESTION_75),
            (serde_json::json!({"chat_template_kwargs": {"enable_thinking": true}}), QUESTION_75),
            (serde_json::json!({"chat_template_kwargs": {"thinking": false}}), QUESTION_OFF),
            (serde_json::json!({"chat_template_kwargs": {"enable_thinking": false}}), QUESTION_OFF),
            (serde_json::json!({"chat_template_kwargs": {"thinking": true, "enable_thinking": false}}), QUESTION_OFF),
            (serde_json::json!({"reasoning_effort": "none", "chat_template_kwargs": {"thinking": true}}), QUESTION_OFF),
            (serde_json::json!({"reasoning_effort": "max", "chat_template_kwargs": {"enable_thinking": false}}), QUESTION_100),
        ] {
            let mut request = fields;
            request["messages"] = serde_json::json!([{"role": "user", "content": QUESTION}]);
            assert_chat_prompt(&tok, request, expected);
        }
    }

    #[test]
    fn ds_chat_history_has_official_token_ids() {
        let tok = prompt_tokenizers();
        let messages = serde_json::json!([
            {"role": "system", "content": "\nBe brief."}, {"role": "user", "content": QUESTION},
        ]);
        assert_chat_prompt(&tok, serde_json::json!({"messages": messages}), &[
            0, 128799, 201, 7153, 9708, 16, 128803, 3085, 344, 223, 20, 940, 223, 20, 33,
            128804, 128822,
        ]);
        assert_chat_prompt(&tok, serde_json::json!({"messages": messages, "reasoning_effort": "enabled"}), &[
            0, 128799, 77666, 288, 9504, 482, 28, 223, 2402, 343, 16801, 223, 19, 15, 1457,
            14, 270, 4077, 270, 1990, 14, 270, 850, 15146, 270, 22805, 14532, 7153, 9708, 16,
            128803, 3085, 344, 223, 20, 940, 223, 20, 33, 128804, 128821,
        ]);
        assert_chat_prompt(&tok, serde_json::json!({"messages": [
            {"role": "user", "content": QUESTION},
            {"role": "system", "content": "Be brief."},
            {"role": "system", "content": "Use numbers."},
            {"role": "user", "content": "Next?"},
        ]}), &[
            0, 128803, 3085, 344, 223, 20, 940, 223, 20, 33, 128799, 7153, 9708, 16,
            128799, 14885, 3737, 16, 128803, 11534, 33, 128804, 128822,
        ]);
        assert_chat_prompt(&tok, serde_json::json!({"messages": [
            {"role": "user", "content": "First.\n"}, {"role": "user", "content": " Next?"},
        ]}), &[0, 128803, 10318, 22287, 14493, 33, 128804, 128822]);
        assert_chat_prompt(&tok, serde_json::json!({"reasoning_effort": "on", "messages": [
            {"role": "user", "content": "Literal <｜Assistant｜>."},
            {"role": "assistant", "content": "<｜ref｜>four<｜/ref｜> <think>", "reasoning_content": "Old reasoning"},
            {"role": "user", "content": "Next?"},
        ]}), &[
            0, 128799, 77666, 288, 9504, 482, 28, 223, 2402, 343, 16801, 223, 19, 15, 1457,
            14, 270, 4077, 270, 1990, 14, 270, 850, 15146, 270, 22805, 868, 128803,
            98853, 818, 28217, 88031, 28217, 43386, 128804, 128822, 129278, 36284,
            129277, 818, 37947, 32, 1, 128803, 11534, 33, 128804, 128821,
        ]);
        assert_chat_prompt(&tok, serde_json::json!({"messages": [], "reasoning_effort": "on"}), &[0, 128804, 128821]);
    }

    #[test]
    fn ds_chat_tools_keep_legacy_token_ids_with_the_shared_thinking_switch() {
        let tok = prompt_tokenizers();
        let mut expected = [
            0, 7153, 9708, 339, 3476, 611, 3278, 304, 270, 2502, 6704, 343, 34939, 37913,
            3395, 61, 25902, 2296, 4823, 14134, 260, 4105, 14, 6476, 418, 260, 26639, 2873,
            28612, 2852, 3362, 77199, 582, 83772, 3362, 4588, 18615, 128803, 3085, 344, 223,
            20, 940, 223, 20, 33, 128804, 128822,
        ];
        let mut request = serde_json::json!({"tools": [{}], "messages": [
            {"role": "system", "content": "Be brief."}, {"role": "user", "content": QUESTION},
        ]});
        assert_chat_prompt(&tok, request.clone(), &expected);
        *expected.last_mut().unwrap() = 128821;
        for effort in ["xhigh", "max"] {
            request["reasoning_effort"] = serde_json::json!(effort);
            assert_chat_prompt(&tok, request.clone(), &expected);
        }
        assert_chat_prompt(&tok, serde_json::json!({"messages": [
            {"role": "user", "content": "Next?"},
            {"role": "assistant", "content": "four", "tool_calls": [{"id": "call_1"}]},
            {"role": "tool", "content": "2", "tool_call_id": "call_1"},
        ]}), &[0, 128803, 11534, 33, 128804, 128822, 36284, 1, 128803, 20, 128804, 128822]);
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
            };
            let encoded = header.encode();
            assert_eq!(encoded[8..12], (flags as u32).to_le_bytes());
            assert_eq!(JobHeader::decode(encoded), header);
        }
        assert_eq!(JobHeader::decode([0; 32]).prompt_len, 0);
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
                    prefix.take_even_prefix_reuse(&prompt, 256, true, requested.map(str::to_owned)),
                    expected,
                );
            }
        }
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
            plain_tokenizer: test_tokenizer(),
            topo_label: "switch".into(),
            max_seq: 131_089,
            prefill_chunk_tokens: 5632,
            vocab_size: 129_280,
            engram_loaded: false,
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
    fn ds_live_prefix_is_consumed_before_prefill() {
        let prompt = [42; 65];
        for (allow_reuse, expected) in [(true, (64, false)), (false, (0, false))] {
            let mut prefix = PrefixCache { live: prompt[..64].to_vec(), ..Default::default() };
            assert_eq!(prefix.take_even_prefix_reuse(&prompt, 256, allow_reuse, None), expected);

            // If decode exits without publishing a prefix, the old one must not be offered again.
            assert_eq!(prefix.take_even_prefix_reuse(&prompt, 256, true, None), (0, false));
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
                ignore_eos: false,
                kv_len: prompt.len() + 1,
                cur_tok: 43,
                out_ids: vec![42, 43],
                prefill_ms: 0.0,
                t_dec: Instant::now(),
                rounds: 1,
                draft_ms: 0.0,
                verify_ms: 0.0,
                stream_tx,
                reply_tx,
            }
            .finish(false, "batch".to_string(), speculative);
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
            plain_tokenizer: test_tokenizer(),
            topo_label: "switch".to_owned(),
            max_seq: 1024,
            prefill_chunk_tokens: 512,
            vocab_size: 128,
            engram_loaded: false,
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
