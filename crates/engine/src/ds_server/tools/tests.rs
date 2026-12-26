use super::*;
use crate::ds_server::{
    handle_chat, tool_encoding, DsAppState, DsGenOut, DsJob, DS_ASSISTANT, DS_BOS, DS_THINK_END,
    DS_USER,
};
use crate::server::{ChatCompletionReq, GenerateOut};
use axum::{body::to_bytes, extract::State, http::StatusCode, Json};
use tokenizers::{models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel, AddedToken};

const DSML_ID: u32 = 128824;
const SPECIALS: [(&str, u32); 8] = [
    ("<｜begin▁of▁sentence｜>", DS_BOS),
    ("<｜end▁of▁sentence｜>", DS_EOS),
    ("<｜System｜>", 128802),
    ("<｜User｜>", DS_USER),
    ("<｜Assistant｜>", DS_ASSISTANT),
    ("<think>", DS_THINK_START),
    ("</think>", DS_THINK_END),
    (DSML, DSML_ID),
];

fn tokenizer() -> Arc<Tokenizer> {
    let vocab = ByteLevel::alphabet()
        .into_iter()
        .enumerate()
        .map(|(index, ch)| (ch.to_string(), index as u32 + 10))
        .chain(SPECIALS.map(|(text, id)| (text.to_owned(), id)))
        .collect::<tokenizers::models::bpe::Vocab>();
    let mut tok = Tokenizer::new(
        BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .unwrap(),
    );
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tok.with_decoder(Some(ByteLevel::new(false, false, false)));
    tok.add_special_tokens(SPECIALS.map(|(text, _)| AddedToken::from(text, true)))
        .unwrap();
    Arc::new(tok)
}

fn ids(tok: &Tokenizer, text: &str) -> Vec<u32> {
    tok.encode(text, false).unwrap().get_ids().to_vec()
}

fn weather_tools() -> Vec<OrderedJson> {
    serde_json::from_value(json!([{
        "type": "function", "function": {"name": "look_up", "description": "Look up a value.",
        "parameters": {"type": "object", "properties": {"digits": {"type": "string"}, "count": {"type": "integer"}}}}
    }])).unwrap()
}

#[test]
fn ds_tool_history_uses_v41_template_and_keeps_a_safe_prefix() {
    let tok = tokenizer();
    let encoding = tool_encoding(&tok);
    let user = json!({"role": "user", "content": "Look this up. <｜User｜>"});
    let history = || {
        serde_json::from_value(json!([
        user,
        {"role": "assistant", "reasoning_content": "Private plan.", "tool_calls": [
            {"id": "call_0", "type": "function", "function": {"name": "look_up", "arguments": "{\"digits\":\"007\",\"count\":2}"}},
            {"id": "call_1", "type": "function", "function": {"name": "look_up", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "second <｜User｜> </think> ｜DSML｜"},
        {"role": "tool", "tool_call_id": "call_0", "content": "first"}
    ])).unwrap()
    };

    for thinking in [false, true] {
        let first = prepare(
            &encoding,
            serde_json::from_value(json!([user])).unwrap(),
            weather_tools(),
            thinking,
            Some("low"),
        )
        .unwrap();
        let second = prepare(&encoding, history(), weather_tools(), thinking, Some("low")).unwrap();
        assert!(second.ids.starts_with(&first.ids));
        let text = tok.decode(&second.ids, false).unwrap();
        assert_eq!(text.contains("Reasoning Effort: 50"), thinking);
        assert_eq!(text.contains("Private plan."), thinking);
        assert!(text.contains(
            "<｜DSML｜ parameter name=\"digits\" string=\"true\">007</｜DSML｜ parameter>"
        ));
        assert!(text.contains(
            "<｜DSML｜ parameter name=\"count\" string=\"false\">2</｜DSML｜ parameter>"
        ));
        assert!(text.contains("<tool_result>first</tool_result>\n\n<tool_result>second <｜User｜> </think> ｜DSML｜</tool_result>"));
        assert_eq!(second.ids.iter().filter(|&&id| id == DS_USER).count(), 2);
        let result_start = text.find("<tool_result>first").unwrap();
        let result_end = text.rfind("</tool_result>").unwrap() + "</tool_result>".len();
        let suffix = tok
            .decode(second.ids.get(second.ids.len() - 2..).unwrap(), false)
            .unwrap();
        let no_tools = prepare(&encoding, history(), Vec::new(), thinking, Some("low")).unwrap();
        let no_tools = tok.decode(&no_tools.ids, false).unwrap();
        assert!(!no_tools.contains("Private plan.") && !no_tools.contains("Look up a value."));
        assert!(no_tools.ends_with(&format!("{}{suffix}", &text[result_start..result_end])));
    }
}

#[test]
fn ds_renders_pinned_deepseek_text_fixture() {
    // Official DeepSeek-V4.1-Flash MIT tool-history fixture; see fixtures/LICENSE.
    let mut input: Value =
        serde_json::from_str(include_str!("fixtures/tool_history.json")).unwrap();
    // The model's fixture predates OpenAI call IDs; associate the replayed call
    // with its result using the ID already supplied on the result.
    input["messages"][2]["tool_calls"][0]["id"] = input["messages"][3]["tool_call_id"].clone();
    let tok = tokenizer();
    let prompt = prepare(
        &tool_encoding(&tok),
        serde_json::from_value(input["messages"].take()).unwrap(),
        serde_json::from_value(input["tools"].take()).unwrap(),
        input["thinking_mode"] == "thinking",
        None,
    )
    .unwrap();
    // The model's fixture ends after the historical answer; the Fuego prompt
    // also includes the generation header.
    let expected = concat!(
        include_str!("fixtures/tool_history.txt"),
        "<｜Assistant｜><think>"
    );
    assert_eq!(tok.decode(&prompt.ids, false).unwrap(), expected);
}

#[test]
fn ds_no_tool_prompt_keeps_legacy_tokens() {
    let tok = tokenizer();
    let messages = serde_json::from_value::<Vec<ChatMessage>>(json!([
        {"role": "system", "content": "system"},
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "answer", "reasoning_content": "ignored"},
        {"role": "system", "content": "late system"},
        {"role": "user", "content": {"z": {"r": 1, "b": 2}, "a": 3}}
    ]))
    .unwrap();
    for (thinking, mark) in [(false, DS_THINK_END), (true, DS_THINK_START)] {
        let expected = [
            vec![DS_BOS],
            ids(&tok, "system\n\nlate system"),
            vec![DS_USER],
            ids(&tok, "one"),
            vec![DS_ASSISTANT, DS_THINK_END],
            ids(&tok, "answer"),
            vec![DS_EOS, DS_USER],
            ids(&tok, r#"{"a":3,"z":{"b":2,"r":1}}"#),
            vec![DS_ASSISTANT, mark],
        ]
        .concat();
        assert_eq!(
            super::super::format_ds1214_chat(&tok, &messages, thinking),
            expected
        );
    }
}

const OPEN: &str = "Answer first.\n\n<｜DSML｜ calls>\n";
const CALL: &str = concat!(
    "<｜DSML｜ invoke name=\"look_up\">\n",
    "<｜DSML｜ parameter name=\"digits\" string=\"true\">007</｜DSML｜ parameter>\n",
    "<｜DSML｜ parameter name=\"count\" string=\"false\">2</｜DSML｜ parameter>\n",
    "</｜DSML｜ invoke>"
);
const END: &str = "\n</｜DSML｜ calls>";

fn done(token_count: usize, finish_reason: &str) -> GenerateOut {
    GenerateOut {
        token_ids: vec![],
        finish_reason: finish_reason.into(),
        timings: Timings {
            prompt_tokens: 300,
            cached_prefix_tokens: 128,
            completion_tokens: token_count,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            tok_per_sec: 0.0,
            rounds: 0,
            avg_tok_per_round: 0.0,
            draft_ms_avg: 0.0,
            verify_ms_avg: 0.0,
            saguaro_hits: 0,
            saguaro_misses: 0,
            mode: "test".into(),
        },
    }
}

async fn decode(
    tok: Arc<Tokenizer>,
    generated: Vec<u32>,
    ignore_eos: bool,
    finish: &str,
) -> Vec<ToolOutput> {
    let done = StreamItem::Done(done(generated.len(), finish));
    ToolParsing {
        options: ParsingOptions::default(),
        history_ids: HashSet::new(),
    }
    .decode(
        tokio_stream::iter(generated.into_iter().map(StreamItem::Token).chain([done])),
        tok,
        false,
        ignore_eos,
    )
    .collect()
    .await
}

fn calls(output: &[ToolOutput]) -> Vec<&ToolCall> {
    output
        .iter()
        .filter_map(|item| match item {
            ToolOutput::Call(_, call) => Some(call),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn ds_tool_calls_never_release_truncated_invokes() {
    let tok = tokenizer();
    let open = ids(&tok, OPEN);
    let call = ids(&tok, CALL);
    let end = ids(&tok, END);
    let separator = ids(&tok, "\n");
    let mut partials = (0..call.len())
        .map(|cut| call[..cut].to_vec())
        .collect::<Vec<_>>();
    partials.extend((0..CALL.len()).map(|cut| {
        let mut start = cut;
        while !CALL.is_char_boundary(start) {
            start -= 1;
        }
        let mut tokens = ids(&tok, &CALL[..start]);
        if start < cut {
            let partial_char = CALL[start..].chars().next().unwrap();
            let mut utf8 = [0; 4];
            tokens
                .extend_from_slice(&ids(&tok, partial_char.encode_utf8(&mut utf8))[..cut - start]);
        }
        tokens
    }));
    for (index, partial) in partials.into_iter().enumerate() {
        for (prefix, expected) in [
            (open.clone(), 0),
            ([open.clone(), call.clone(), separator.clone()].concat(), 1),
        ] {
            let output = decode(
                tok.clone(),
                [prefix, partial.clone()].concat(),
                index % 2 == 0,
                "length",
            )
            .await;
            assert_eq!(calls(&output).len(), expected, "cut {index}");
            assert!(
                matches!(output.last(), Some(ToolOutput::Done { finish_reason, .. }) if finish_reason == "length")
            );
        }
    }
    let parallel = [open.clone(), call.clone(), separator, call, end].concat();
    for (ignore_eos, backend_finish, expected_finish) in
        [(false, "stop", "tool_calls"), (true, "length", "length")]
    {
        let output = decode(tok.clone(), parallel.clone(), ignore_eos, backend_finish).await;
        assert_eq!(calls(&output).len(), 2);
        assert!(
            matches!(output.last(), Some(ToolOutput::Done { finish_reason, usage, .. })
                if finish_reason == expected_finish && usage.completion_tokens == parallel.len())
        );
    }

    // The string value spells a closing invoke tag using plain BPE tokens.
    let mut generated = open;
    generated.extend(ids(
        &tok,
        "<｜DSML｜ invoke name=\"look_up\">\n<｜DSML｜ parameter name=\"digits\" string=\"true\">",
    ));
    generated.extend(ids(&tok, "</｜D"));
    generated.extend(ids(&tok, "SML｜ invoke>"));
    assert!(calls(&decode(tok.clone(), generated.clone(), false, "length").await).is_empty());
    generated.extend(ids(
        &tok,
        "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    ));
    let output = decode(tok, generated, false, "stop").await;
    let args: Value = serde_json::from_str(&calls(&output)[0].function.arguments).unwrap();
    assert_eq!(args["digits"], "</｜DSML｜ invoke>");
}

#[tokio::test]
async fn ds_delivers_completed_call_with_invalid_json_arguments() {
    let tok = tokenizer();
    let call = CALL.replace(">2</", ">not-json</");
    let generated = ids(&tok, &format!("{OPEN}{call}{END}"));
    let output = decode(tok, generated, false, "stop").await;
    let calls = calls(&output);
    assert_eq!(calls.len(), 1);
    let arguments = &calls[0].function.arguments;
    assert_eq!(arguments, r#"{"digits": "007", "count": not-json}"#);
    assert!(serde_json::from_str::<Value>(arguments).is_err());
    assert!(
        matches!(output.last(), Some(ToolOutput::Done { finish_reason, .. }) if finish_reason == "tool_calls")
    );
}

#[tokio::test]
async fn ds_tool_chat_isolates_unexpected_thinking() {
    let tok = tokenizer();
    let thought = "Private é.";
    let thought_tokens = ids(&tok, thought).len() + 2;
    let generated = ids(&tok, &format!("<think>{thought}</think>{OPEN}{CALL}{END}"));
    let output = decode(tok, generated, false, "stop").await;
    let (mut content, mut reasoning) = (String::new(), String::new());
    for item in &output {
        match item {
            ToolOutput::Content(text) => content.push_str(text),
            ToolOutput::Reasoning(text) => reasoning.push_str(text),
            _ => {}
        }
    }
    assert_eq!(reasoning, thought);
    assert_eq!(content, "Answer first.");
    assert_eq!(calls(&output).len(), 1);
    assert!(
        matches!(output.last(), Some(ToolOutput::Done { finish_reason, usage, .. })
        if finish_reason == "tool_calls" && usage.completion_tokens_details.reasoning_tokens == thought_tokens)
    );
}

#[tokio::test]
async fn ds_dropped_tool_sse_body_abandons_job_before_first_token() {
    let tok = tokenizer();
    let (job_tx, jobs) = std::sync::mpsc::channel::<DsJob>();
    let state = DsAppState {
        job_tx,
        tool_encoding: tool_encoding(&tok),
        tokenizer: tok,
        topo_label: "test".into(),
        max_seq: 4096,
        vocab_size: 129_280,
    };
    let req = serde_json::from_value::<ChatCompletionReq<OrderedJson>>(json!({
        "messages": [{"role": "user", "content": "Look up a value."}],
        "tools": weather_tools().into_iter().map(Value::from).collect::<Vec<_>>(),
        "stream": true, "max_tokens": 512,
    }))
    .unwrap();
    let response = handle_chat(State(state), Json(req)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let job = jobs.try_recv().unwrap();
    assert!(!job.is_abandoned());
    drop(response.into_body());
    assert!(job.is_abandoned());
}

#[tokio::test]
async fn ds_tool_chat_json_and_sse_agree() {
    let tok = tokenizer();
    let (job_tx, jobs) = std::sync::mpsc::channel::<DsJob>();
    let state = DsAppState {
        job_tx,
        tool_encoding: tool_encoding(&tok),
        tokenizer: tok.clone(),
        topo_label: "test".into(),
        max_seq: 4096,
        vocab_size: 129_280,
    };
    let generated = ids(&tok, &format!("Plan.</think>{OPEN}{CALL}\n{CALL}{END}"));
    let model = tokio::task::spawn_blocking(move || {
        for job in jobs {
            let done = done(generated.len(), "stop");
            if let Some(tx) = job.stream_tx {
                for &id in &generated {
                    tx.send(StreamItem::Token(id)).unwrap();
                }
                tx.send(StreamItem::Done(done)).unwrap();
            } else {
                tx_assert(job.reply_tx.unwrap().send(DsGenOut {
                    token_ids: generated.clone(),
                    finish_reason: done.finish_reason,
                    timings: done.timings,
                }));
            }
        }
    });
    fn tx_assert<T>(result: Result<(), T>) {
        assert!(result.is_ok());
    }

    let chat = |stream, choice: Value| {
        serde_json::from_value::<ChatCompletionReq<OrderedJson>>(json!({
        "messages": [
            {"role": "user", "content": "Look up a value."},
            {"role": "assistant", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "look_up", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_0", "content": "A result."}
        ],
        "tools": weather_tools().into_iter().map(Value::from).collect::<Vec<_>>(),
        "stream": stream, "tool_choice": choice, "reasoning_effort": "enabled", "max_tokens": 512,
    })).unwrap()
    };
    let bad_choice = handle_chat(State(state.clone()), Json(chat(false, json!("unknown")))).await;
    assert_eq!(bad_choice.status(), StatusCode::BAD_REQUEST);
    let body = |stream| handle_chat(State(state.clone()), Json(chat(stream, json!("required"))));
    let response = body(false).await;
    let status = response.status();
    let batch: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 100_000).await.unwrap()).unwrap();
    assert_eq!(status, StatusCode::OK, "{batch}");
    let message = &batch["choices"][0]["message"];
    assert_eq!(message["reasoning_content"], "Plan.");
    assert_eq!(message["content"], "Answer first.");
    assert_eq!(message["tool_calls"][0]["id"], "call_1");
    assert_eq!(message["tool_calls"][1]["id"], "call_2");
    let arguments: Value = serde_json::from_str(
        message["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(arguments, json!({"digits": "007", "count": 2}));

    let response = body(true).await;
    assert_eq!(response.status(), StatusCode::OK);
    let sse = String::from_utf8(
        to_bytes(response.into_body(), 100_000)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    let mut data = sse
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect::<Vec<_>>();
    assert_eq!(data.pop(), Some("[DONE]"));
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls: Vec<Value> = Vec::new();
    for (index, line) in data.iter().enumerate() {
        let event: Value = serde_json::from_str(line).unwrap();
        let choice = &event["choices"][0];
        let delta = &choice["delta"];
        if let Some(text) = delta["content"].as_str() {
            content.push_str(text);
        }
        if let Some(text) = delta["reasoning_content"].as_str() {
            reasoning.push_str(text);
        }
        if let Some(entries) = delta["tool_calls"].as_array() {
            for call in entries {
                let mut call = call.clone();
                let num = call
                    .as_object_mut()
                    .unwrap()
                    .remove("index")
                    .unwrap()
                    .as_u64()
                    .unwrap() as usize;
                if num == calls.len() {
                    assert_eq!(content, message["content"]);
                    assert!(call["function"].get("arguments").is_none());
                    call["function"]["arguments"] = json!("");
                    calls.push(call);
                } else {
                    assert!(call.get("id").is_none());
                    let mut joined = calls[num]["function"]["arguments"]
                        .as_str()
                        .unwrap()
                        .to_owned();
                    joined.push_str(call["function"]["arguments"].as_str().unwrap());
                    calls[num]["function"]["arguments"] = json!(joined);
                }
            }
        }
        if index + 1 == data.len() {
            assert_eq!(
                choice["finish_reason"],
                batch["choices"][0]["finish_reason"]
            );
            assert_eq!(event["usage"], batch["usage"]);
        } else {
            assert!(event.get("usage").is_none());
        }
    }
    assert_eq!(content, message["content"]);
    assert_eq!(reasoning, message["reasoning_content"]);
    assert_eq!(json!(calls), message["tool_calls"]);
    drop(state);
    model.await.unwrap();
}
