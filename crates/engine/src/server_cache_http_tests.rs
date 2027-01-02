use super::*;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

async fn request(addr: SocketAddr, route: &'static str, body: Option<serde_json::Value>) -> String {
    tokio::task::spawn_blocking(move || {
        let mut socket = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
        socket.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        // HTTP/1.0 closes the connection after the body, even for SSE.
        if let Some(body) = body {
            let body = body.to_string();
            write!(socket, "POST {route} HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        } else {
            write!(socket, "GET {route} HTTP/1.0\r\n\r\n").unwrap();
        }
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.0 200"), "{response}");
        body.to_owned()
    }).await.unwrap()
}

fn terminal(body: &str, stream: bool) -> serde_json::Value {
    if !stream {
        return serde_json::from_str(body).unwrap();
    }
    assert!(body.contains("data: [DONE]"));
    body.lines().filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str::<serde_json::Value>(data).unwrap())
        .find(|event| event["choices"][0]["finish_reason"].is_string()).unwrap()
}

fn finish_jobs(rx: mpsc::Receiver<GenerateJob>, policy: MuseCachePolicy) {
    let mut slots = [MuseSlot::Empty, MuseSlot::Empty];
    let mut solo_key: Option<std::sync::Arc<MuseCacheKey>> = None;
    while let Ok(first) = rx.recv() {
        // Substitute only inference: admit all jobs before releasing the batch's slots.
        let mut admitted = Vec::new();
        let alone = first.fifo_only;
        let second = (!alone).then(|| rx.recv_timeout(Duration::from_secs(5)).unwrap());
        for job in std::iter::once(first).chain(second) {
            let salt = job.cache_salt.as_deref();
            let len = job.prompt_ids.len();
            let solo_reuse = alone.then(|| solo_key.as_ref()
                .filter(|key| key.salt.as_deref() == salt && key.tokens == job.prompt_ids)
                .map_or(0, |_| len - 1));
            let (slot, cached, solo) = select_muse_scheduled_slot(&slots, &job.prompt_ids, salt, solo_reuse, policy).unwrap();
            slots[slot].reserve(if solo { 0 } else { cached });
            withdraw_muse_slot0_key(&mut solo_key, slot, solo);
            let mut seq = abandoned_muse_seq(slot, false);
            seq.solo = solo;
            seq.prompt_len = len;
            seq.cached_prefix = cached;
            seq.kv_len = len;
            seq.high_water = len;
            seq.committed_seq = job.prompt_ids;
            seq.cache_salt = job.cache_salt;
            seq.out_ids = vec![30];
            seq.stream_tx = job.stream_tx;
            seq.reply_tx = job.reply_tx;
            admitted.push(seq);
        }
        for mut seq in admitted {
            let len = seq.kv_len;
            if seq.solo {
                solo_key = Some(std::sync::Arc::new(MuseCacheKey {
                    tokens: std::mem::take(&mut seq.committed_seq), salt: seq.cache_salt.take(),
                }));
                slots[0] = MuseSlot::Empty;
                publish_muse_solo_prefix(&mut slots[0], solo_key.as_ref(), len, 0..len, policy);
            } else {
                release_muse_batch_slot(&mut slots, &mut seq, 0..len, policy);
            }
            EngineWorker::emit_tok(&seq.stream_tx, 30);
            seq.finish(1, "test");
        }
    }
}

async fn serve_case(chat: bool, stream: bool, policy: MuseCachePolicy, prime: Option<&str>, probe: Option<&str>, hit: bool, alone: bool) {
    let model = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab([("[UNK]".into(), 0), ("answer".into(), 30), ("sentinel".into(), 31)].into_iter().collect())
        .unk_token("[UNK]".into()).build().unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace));
    let (job_tx, job_rx) = mpsc::channel();
    let state = AppState {
        job_tx, tokenizer: tokenizer.into(),
        tp_size: 1, has_saguaro: false, max_seq: 256, vocab_size: 100, prefill_chunk_tokens: 512,
        exact_reuse: policy.exact, share_prefix_cache: policy.share_prefix_cache,
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, muse_router(state)).await.unwrap() });
    let worker = std::thread::spawn(move || finish_jobs(job_rx, policy));
    let route = if chat { "/v1/chat/completions" } else { "/v1/completions" };
    let send = |salt: Option<&str>, sentinel: bool| {
        let mut body = if chat {
            serde_json::json!({"messages": [{"role": "user", "content":
                if sentinel { "sentinel ".repeat(48) } else { "synthetic history ".repeat(48) }}], "reasoning_effort": "none"})
        } else {
            serde_json::json!({"prompt": vec![if sentinel { 31 } else { 30 }; 64]})
        };
        body["stream"] = stream.into();
        body["max_tokens"] = 1.into();
        if alone { body["scheduler"] = "fifo".into(); }
        if let Some(salt) = salt { body["cache_salt"] = salt.into(); }
        request(addr, route, Some(body))
    };
    let prime_reply = if alone { send(prime, false).await } else {
        tokio::join!(send(prime, false), send(Some("sentinel-key"), true)).0
    };
    let probe_reply = if alone { send(probe, false).await } else {
        tokio::join!(send(probe, false), send(Some("sentinel-key"), true)).0
    };
    assert_eq!(terminal(&prime_reply, stream)["timings"]["cached_prefix_tokens"], 0);
    let response = terminal(&probe_reply, stream);
    let expected = if hit { response["usage"]["prompt_tokens"].as_u64().unwrap() - 1 } else { 0 };
    let case = (chat, stream, policy.exact, policy.share_prefix_cache, prime, probe, alone);
    assert_eq!(response["usage"]["prompt_tokens_details"]["cached_tokens"], expected, "{case:?}");
    assert_eq!(response["timings"]["cached_prefix_tokens"], expected, "{case:?}");
    assert!(probe_reply.contains("answer") && !probe_reply.contains("sentinel"), "{probe_reply}");
    let health: serde_json::Value = serde_json::from_str(&request(addr, "/health", None).await).unwrap();
    assert_eq!(health["share_prefix_cache"], policy.share_prefix_cache);
    server.abort();
    assert!(server.await.unwrap_err().is_cancelled());
    worker.join().unwrap();
}

#[tokio::test]
async fn muse_http_default_unsalted_batch_is_not_reused() {
    for chat in [false, true] {
        for stream in [false, true] {
            serve_case(chat, stream, PRIVATE, None, None, false, false).await;
        }
    }
}

#[tokio::test]
async fn muse_http_shared_and_salted_batch_hits_and_legacy_solo_hits() {
    for chat in [false, true] {
        for stream in [false, true] {
            for policy in [PRIVATE, SHARED] {
                for (prime, probe, hit) in [(Some("secret"), Some("secret"), true),
                    (Some("secret"), Some("other"), false), (Some("secret"), None, false),
                    (None, Some("secret"), false), (None, Some(""), false),
                    (Some(""), Some(""), true)] {
                    serve_case(chat, stream, policy, prime, probe, hit, false).await;
                }
            }
            serve_case(chat, stream, SHARED, None, None, true, false).await;
            serve_case(chat, stream, PRIVATE, None, None, true, true).await;
        }
    }
}

#[tokio::test]
async fn muse_http_exact_does_not_reuse_batch_histories() {
    serve_case(false, false, MuseCachePolicy { share_prefix_cache: false, ..EXACT }, None, None, false, false).await;
    serve_case(false, false, EXACT, None, None, false, false).await;
    serve_case(false, false, EXACT, Some("secret"), Some("secret"), false, false).await;
}
