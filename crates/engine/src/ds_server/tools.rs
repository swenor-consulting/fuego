//! DeepSeek's recipe owns prompt formatting and decoding. The adapter holds a
//! call until the recipe's JSON-close event is followed by the full invoke tag.

use super::{thinking_token, Usage, DS_EOS, DS_MODEL_ID, DS_THINK_END, DS_THINK_START};
use crate::server::{ChatMessage, OrderedJson, StreamItem, Timings, ToolCall, ToolCallFn};
use deepseek_recipe::openai::chat_completion::request::ChatCompletionRequest;
use deepseek_recipe::request::{ConversionOptions, ModelVersion, ProtocolRequest};
use deepseek_recipe::stream::{
    ChunkGenerator, InferenceChunk, InferenceFinishReason, OutputChunk, ParsingOptions,
    StreamProcessor, StreamTokenizer,
};
use deepseek_recipe_encoding::dsv41::DeepseekV41Encoding;
use deepseek_recipe_encoding::PromptEncoding;
use serde_json::{json, Value};
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::task::Poll;
use tokenizers::Tokenizer;
use tokio_stream::{Stream, StreamExt};

const DSML: &str = "｜DSML｜";
const INVOKE_END_SUFFIX: &str = " invoke>";

pub(super) fn has_history(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|message| {
        message.role == "tool"
            || (message.role == "assistant"
                && matches!(&message.tool_calls, OrderedJson::Array(calls) if !calls.is_empty()))
    })
}

pub(super) struct ToolPrompt {
    pub ids: Vec<u32>,
    pub parsing: ToolParsing,
}

pub(super) struct ToolParsing {
    options: ParsingOptions,
    history_ids: HashSet<String>,
}

pub(super) fn prepare(
    encoding: &DeepseekV41Encoding,
    messages: Vec<ChatMessage>,
    tools: Vec<OrderedJson>,
    enable_thinking: bool,
    effort: Option<&str>,
) -> Result<ToolPrompt, String> {
    let mut history_ids = HashSet::new();
    let messages: Vec<Value> = messages
        .into_iter()
        .map(|message| {
            let content = message.content.unwrap_or_default();
            match message.role.as_str() {
                "assistant" => {
                    let calls = Value::from(message.tool_calls);
                    if let Some(calls) = calls.as_array() {
                        for id in calls.iter().filter_map(|call| call["id"].as_str()) {
                            history_ids.insert(id.to_owned());
                        }
                    }
                    json!({
                        "role": "assistant", "content": content, "tool_calls": calls,
                        "reasoning_content": message.reasoning_content.or(message.reasoning),
                        "name": message.name,
                    })
                }
                "tool" => {
                    let id = message.tool_call_id.unwrap_or_default();
                    history_ids.insert(id.clone());
                    json!({"role": "tool", "content": content, "tool_call_id": id})
                }
                "system" => json!({"role": "system", "content": content, "name": message.name}),
                _ => json!({"role": "user", "content": content, "name": message.name}),
            }
        })
        .collect();
    let mut options =
        ConversionOptions::new().with_model_alias(DS_MODEL_ID, ModelVersion::DeepseekV41Flash);
    options.default_thinking_mode = false;
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": DS_MODEL_ID,
        "messages": messages,
        "tools": tools.into_iter().map(Value::from).collect::<Vec<_>>(),
        "thinking": {"type": if enable_thinking { "enabled" } else { "disabled" }},
        "reasoning_effort": if effort == Some("low") { "low" } else { "high" },
    }))
    .map_err(|error| error.to_string())?;
    // Fuego already negotiated tool_choice. Never ask the recipe to open an
    // invoke block (required) or to force a particular function.
    let request = request
        .convert(options)
        .map_err(|error| error.to_string())?;
    Ok(ToolPrompt {
        ids: encoding
            .encode(&request.conversation)
            .map_err(|error| error.to_string())?,
        parsing: ToolParsing {
            options: request.parsing_options,
            history_ids,
        },
    })
}

pub(super) enum ToolOutput {
    Content(String),
    Reasoning(String),
    Call(usize, ToolCall),
    Done {
        finish_reason: String,
        usage: Usage,
        timings: Timings,
    },
}

#[derive(Default)]
struct PendingCall {
    name: String,
    arguments: String,
    // Set only by the recipe's final JSON delta on a real DSML token. The
    // recipe advances its state at the closing prefix, before the tag name.
    invoke_end: Option<&'static str>,
}

struct OutputState {
    output: VecDeque<ToolOutput>,
    tok: Arc<Tokenizer>,
    dsml_id: Option<u32>,
    on_dsml: bool,
    history_ids: HashSet<String>,
    next_id: usize,
    calls: usize,
    pending: Option<PendingCall>,
    incomplete_call: bool,
    in_think: bool,
    reasoning_tokens: usize,
    visible_tokens: usize,
    done: Option<(String, Timings)>,
    ignore_eos: bool,
}

impl OutputState {
    fn before_token(&mut self, id: u32) {
        self.on_dsml = self.dsml_id == Some(id);
        match thinking_token(&mut self.in_think, id) {
            Some(true) => self.reasoning_tokens += 1,
            Some(false) => self.visible_tokens += 1,
            None => {}
        }
        let Some(pending) = self.pending.as_mut() else {
            return;
        };
        let Some(suffix) = pending.invoke_end else {
            return;
        };
        if self.tok.is_special_token(id) {
            pending.invoke_end = None;
            return;
        }
        let Ok(text) = self.tok.decode(&[id], false) else {
            pending.invoke_end = None;
            return;
        };
        if let Some(rest) = suffix
            .strip_prefix(text.as_str())
            .filter(|rest| !rest.is_empty())
        {
            pending.invoke_end = Some(rest);
        } else if text.starts_with(suffix) {
            let call = self.pending.take().unwrap();
            let id = loop {
                let id = format!("call_{}", self.next_id);
                self.next_id += 1;
                if !self.history_ids.contains(&id) {
                    break id;
                }
            };
            self.output.push_back(ToolOutput::Call(
                self.calls,
                ToolCall {
                    id,
                    kind: "function".into(),
                    function: ToolCallFn {
                        name: call.name,
                        arguments: call.arguments,
                    },
                },
            ));
            self.calls += 1;
        } else {
            pending.invoke_end = None;
        }
    }

    fn parsed(&mut self, chunk: OutputChunk) -> bool {
        let output = match chunk {
            OutputChunk::Content { content, .. } => ToolOutput::Content(content),
            OutputChunk::Reasoning { content, .. } => ToolOutput::Reasoning(content),
            OutputChunk::ToolCallBegin => {
                self.incomplete_call |= self.pending.replace(PendingCall::default()).is_some();
                return false;
            }
            OutputChunk::ToolCallNamed { tool_name } => {
                self.pending.as_mut().unwrap().name = tool_name;
                return false;
            }
            OutputChunk::ToolCallArgumentsDelta { arguments } => {
                let pending = self.pending.as_mut().unwrap();
                if self.on_dsml && matches!(arguments.as_str(), "}" | "{}") {
                    pending.invoke_end = Some(INVOKE_END_SUFFIX);
                }
                pending.arguments.push_str(&arguments);
                return false;
            }
            OutputChunk::Finish { .. } => {
                let Some((mut finish_reason, timings)) = self.done.take() else {
                    return false;
                };
                if self.incomplete_call || self.pending.is_some() {
                    finish_reason = "length".into();
                } else if finish_reason == "stop" && !self.ignore_eos && self.calls > 0 {
                    finish_reason = "tool_calls".into();
                }
                let usage = Usage::from_output(
                    &timings,
                    self.visible_tokens,
                    self.reasoning_tokens,
                    self.ignore_eos,
                );
                ToolOutput::Done {
                    finish_reason,
                    usage,
                    timings,
                }
            }
            OutputChunk::Start { .. } => return false,
        };
        self.output.push_back(output);
        true
    }
}

struct OutputAdapter(Arc<Mutex<OutputState>>);

impl ChunkGenerator for OutputAdapter {
    type Chunk = ();

    async fn generate(&mut self, chunk: OutputChunk) -> Vec<()> {
        // Yield control to the caller as soon as the recipe emits visible output.
        if self.0.lock().unwrap().parsed(chunk) {
            vec![()]
        } else {
            Vec::new()
        }
    }
}

impl ToolParsing {
    pub(super) fn decode(
        self,
        input: impl Stream<Item = StreamItem> + Send,
        tok: Arc<Tokenizer>,
        in_think: bool,
        ignore_eos: bool,
    ) -> impl Stream<Item = ToolOutput> + Send {
        let state = Arc::new(Mutex::new(OutputState {
            output: VecDeque::new(),
            dsml_id: tok.token_to_id(DSML).filter(|&id| tok.is_special_token(id)),
            tok: tok.clone(),
            on_dsml: false,
            history_ids: self.history_ids,
            next_id: 0,
            calls: 0,
            pending: None,
            incomplete_call: false,
            in_think,
            reasoning_tokens: 0,
            visible_tokens: 0,
            done: None,
            ignore_eos,
        }));
        // Supply exactly one token per recipe step, so the guard can associate
        // that step's final argument delta with the actual DSML token. The
        // remaining plain suffix is checked before the recipe reads more input.
        async_stream::stream! {
            let mut extra_thought = None;
            let input_state = state.clone();
            let inference = input.filter_map(|item| {
                let mut state = input_state.lock().unwrap();
                match item {
                    StreamItem::Token(id) => {
                        // The recipe can end its initial reasoning stage but cannot
                        // reenter it. Isolate a generated <think> in the content stage
                        // using the same token transition as the usage counters.
                        if id == DS_THINK_START && !state.in_think {
                            extra_thought = Some(tok.decode_stream(true));
                        }
                        state.before_token(id);
                        if let Some(decoder) = extra_thought.as_mut() {
                            match id {
                                DS_THINK_END => extra_thought = None,
                                DS_EOS | DS_THINK_START => {}
                                _ => {
                                    if let Ok(Some(text)) = decoder.step(id) {
                                        state.output.push_back(ToolOutput::Reasoning(text));
                                    }
                                }
                            }
                            return None;
                        }
                        (!matches!(id, DS_EOS | DS_THINK_START)).then(|| InferenceChunk::Tokens {
                            token_ids: vec![id],
                            logprobs: None,
                        })
                    }
                    StreamItem::Done(out) => {
                        state.on_dsml = false;
                        let finish_reason = if out.finish_reason == "length" {
                            InferenceFinishReason::Length
                        } else {
                            InferenceFinishReason::Stop
                        };
                        state.done = Some((out.finish_reason, out.timings));
                        Some(InferenceChunk::Finish { finish_reason })
                    }
                }
            });
            let processor = StreamProcessor::new(OutputAdapter(state.clone()), self.options)
                .with_tokenizer(tok.clone());
            // The HTTP body owns the processor and its input. Disconnecting
            // drops the job's receiver immediately, even before the first poll.
            let mut stream = std::pin::pin!(processor.into_protocol_stream(inference));
            let mut stopped = false;
            while let Some(output) = std::future::poll_fn(|cx| {
                loop {
                    if let Some(output) = state.lock().unwrap().output.pop_front() {
                        return Poll::Ready(Some(output));
                    }
                    if stopped {
                        return Poll::Ready(None);
                    }
                    match stream.as_mut().poll_next(cx) {
                        Poll::Ready(Some(Ok(()))) => {}
                        Poll::Ready(Some(Err(error))) => {
                            eprintln!("DeepSeek tool output decoding failed: {error}");
                            stopped = true;
                        }
                        Poll::Ready(None) => stopped = true,
                        Poll::Pending => {
                            return match state.lock().unwrap().output.pop_front() {
                                Some(output) => Poll::Ready(Some(output)),
                                None => Poll::Pending,
                            };
                        }
                    }
                }
            }).await {
                yield output;
            }
        }
    }
}

#[cfg(test)]
mod tests;
