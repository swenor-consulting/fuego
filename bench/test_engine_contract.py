#!/usr/bin/env python3
"""Live HTTP/SSE contract and correctness regression suite for Fuego servers (Muse and DeepSeek).

Catches engine and telemetry bugs before trusting any benchmark run:
1. /health and /v1/models capability metadata (max_model_len, supported_reasoning_efforts, DeepSeek Engram).
2. Thinking-Off zero leakage: reasoning_content absent, usage.completion_tokens_details.reasoning_tokens == 0.
3. SSE vs non-streaming exact parity for content, reasoning_content, completion_tokens, and reasoning_tokens.
4. Thinking-On channel isolation: reasoning never leaks into visible content (including truncated mid-thought).
5. Context overflow rejection: oversized prompts return HTTP 400 context_length_exceeded (no silent truncation).
6. Loaded batched greedy correctness: concurrent c=4 outputs match solo greedy outputs token-for-token.
7. Multi-turn prefix cache reuse and A/B/A isolation correctness.
8. No reuse of a cached prefix whose KV has been overwritten, by other requests or by a longer chat.
9. max_tokens=0 does not stop the server from answering later requests.
10. SparkModelBench prefill and c4 request fields: /tokenize, token-ID prompts, ignore_eos, thinking switches, cache_salt.
11. DeepSeek causal sliding window across cached extensions and prefill chunk boundaries.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid


def http_json(url: str, path: str, payload: dict | None = None, timeout: float = 180.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{url.rstrip('/')}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return e.code, body


def open_sse(url: str, path: str, payload: dict, timeout: float):
    body = dict(payload, stream=True)
    req = urllib.request.Request(
        f"{url.rstrip('/')}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=timeout)


def http_sse(url: str, path: str, payload: dict, timeout: float = 180.0, *, started: threading.Event | None = None):
    content_parts = []
    reasoning_parts = []
    tool_calls = []
    usage = None
    timings = None
    finish_reason = None
    saw_done = False
    with open_sse(url, path, payload, timeout) as r:
        status = r.status
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            pl = line[5:].strip()
            if pl == "[DONE]":
                saw_done = True
                break
            obj = json.loads(pl)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            ch = obj.get("choices") or []
            if ch:
                if ch[0].get("finish_reason"):
                    finish_reason = ch[0]["finish_reason"]
                d = ch[0].get("delta") or {}
                if d.get("content"):
                    content_parts.append(d["content"])
                    if started is not None and not started.is_set():
                        started.set()
                if d.get("reasoning_content"):
                    reasoning_parts.append(d["reasoning_content"])
                tool_calls.extend(d.get("tool_calls") or [])
    return {
        "status": status,
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts) or None,
        "tool_calls": tool_calls,
        "usage": usage or {},
        "timings": timings or {},
        "finish_reason": finish_reason,
        "saw_done": saw_done,
    }


def cache_counts(resp: dict):
    usage = resp.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    timings_cached = (resp.get("timings") or {}).get("cached_prefix_tokens")
    return cached, timings_cached


def deepseek_engram_check(health: dict, *, no_engram: bool, model_info: dict | None = None):
    expected = not no_engram
    ok = health.get("engram") is expected
    detail = f"expected engram={expected!r}, /health={health.get('engram', 'missing')!r}"
    if model_info is not None:
        ok = ok and model_info.get("engram") is expected
        detail += f", /v1/models={model_info.get('engram', 'missing')!r}"
    if not ok:
        detail += "; use the harness --no-engram only when the server was started with --no-engram"
    return "deepseek_engram", ok, detail


def deepseek_window_checks(url: str, model_id: str, health: dict, *, baseline_chunk: int | None = None):
    """On an idle DeepSeek+DSpark server, the tail is shorter than the fixed SP4 cutoff."""
    started = time.monotonic()
    suffix = 300
    chunk = health.get("prefill_chunk_tokens")
    source = "/health"
    if baseline_chunk is not None:
        if "prefill_chunk_tokens" in health:
            return [("deepseek_window_fixture", False, "baseline override requires a server without prefill_chunk_tokens")]
        chunk = baseline_chunk
        source = "baseline override"
    config = f"chunk={chunk!r} ({source})"
    if type(chunk) is not int or chunk < suffix:
        return [("deepseek_window_fixture", False, f"{config}: need integer prefill_chunk_tokens >= {suffix}")]
    max_len = health.get("max_model_len")
    size = chunk + suffix
    if type(max_len) is not int or size + 1 > max_len - 16:
        return [("deepseek_window_fixture", False, f"{config}: {size} prompt tokens do not fit max_model_len={max_len!r} with the completion and context reserve")]

    def request(path, body):
        remaining = 59 - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("DeepSeek window checks exceeded their 59 s budget")
        return http_json(url, path, body, timeout=remaining)

    passage = (
        "Inventory report: the north depot received seventeen blue lanterns and four brass keys. "
        "The west depot received amber thread, three maple rulers, and a slate compass. "
        "The courier signed the receipt before the afternoon train departed.\n"
    )
    status, tokenized = request("/tokenize", {
        "model": model_id, "prompt": passage, "add_special_tokens": False,
    })
    cycle = tokenized.get("tokens") or []
    if status != 200 or not cycle or len(cycle) > chunk:
        return [("deepseek_window_fixture", False, f"{config}: tokenize_status={status} period={len(cycle)}")]

    # Compare cached and uncached completion text. This does not check the
    # early tail scores: the final prompt tokens can still give the same answer.
    # Keep the cold control's second chunk, if any, at most 64 tokens.
    prefix = min(200, max(64, chunk - suffix)) & ~1
    ids = [0] + (cycle * ((size + len(cycle) - 2) // len(cycle)))[:size - 1]
    completion = "/v1/completions"
    warm_salt = str(uuid.uuid4())
    greedy = {"model": model_id, "temperature": 0.0, "max_tokens": 8, "ignore_eos": True}
    followup = ids[:prefix + suffix]
    cold_status, cold = request(completion, dict(greedy, prompt=followup, cache_salt=str(uuid.uuid4())))
    prime_status, prime = request(completion, dict(greedy, prompt=ids[:prefix], cache_salt=warm_salt, max_tokens=1))
    warm_status, warm = request(completion, dict(greedy, prompt=followup, cache_salt=warm_salt))

    def text(resp):
        return (resp.get("choices") or [{}])[0].get("text")

    cold_cache, prime_cache, warm_cache = map(cache_counts, (cold, prime, warm))
    cold_usage, warm_usage = cold.get("usage") or {}, warm.get("usage") or {}
    warm_ok = (
        cold_status == prime_status == warm_status == 200
        and (prime.get("usage") or {}).get("prompt_tokens") == prefix
        and cold_cache == prime_cache == (0, 0) and warm_cache == (prefix, prefix)
        and cold_usage.get("prompt_tokens") == warm_usage.get("prompt_tokens") == prefix + suffix
        and cold_usage.get("completion_tokens") == warm_usage.get("completion_tokens") == greedy["max_tokens"]
        and bool(text(cold)) and text(cold) == text(warm)
    )
    warm_detail = (
        f"status={cold_status}/{prime_status}/{warm_status} cached={cold_cache}/{prime_cache}/{warm_cache} "
        f"{config} new={suffix} completions={cold_usage.get('completion_tokens')}/{warm_usage.get('completion_tokens')} "
        f"text_equal={text(cold) == text(warm)}"
    )

    score_status, scored = request(completion, {
        "model": model_id, "prompt": ids, "max_tokens": 1, "temperature": 0.0,
        "echo": True, "logprobs": 1,
    })
    choice = (scored.get("choices") or [{}])[0]
    scores = (choice.get("logprobs") or {}).get("token_logprobs") or []
    # The first tail token was scored by the preceding chunk. Compare the
    # next scores with the same token phases (whole periods earlier).
    period = len(cycle)
    band = min(suffix - 1, (chunk // period) * period)
    shift = ((band + period - 1) // period) * period
    begin, end = chunk + 1, chunk + 1 + band
    after = scores[begin:end]
    before = scores[begin - shift:end - shift]
    valid = (
        score_status == 200 and cache_counts(scored) == (0, 0)
        and (scored.get("usage") or {}).get("prompt_tokens") == size
        and len(scores) == size and len(before) == len(after) == band
        and all(type(v) in (float, int) and math.isfinite(v) for band in (before, after) for v in band)
    )
    delta = abs(sum(before) - sum(after)) / len(after) if valid else math.inf
    elapsed = time.monotonic() - started
    # Compressed memory can recover repeated text, so damage costs only ~0.1 NLL here.
    return [
        ("deepseek_cached_followup_matches_cold", warm_ok, warm_detail),
        ("deepseek_chunk_boundary_logprobs", valid and delta <= 0.03 and elapsed < 60,
         f"status={score_status} n={len(scores)} {config} tail={suffix} compared={band} "
         f"abs_mean_nll_delta={delta:.3f} elapsed={elapsed:.1f}s"),
    ]


def run_suite(url: str, skip_batch: bool = False, *, no_engram: bool = False):
    failures = []
    ran = []

    def check(name: str, cond: bool, detail: str = "", *, show_detail: bool = False):
        ran.append(name)
        if cond:
            print(f"PASS: {name}" + (f" ({detail})" if show_detail else ""), flush=True)
        else:
            msg = f"FAIL: {name}" + (f" ({detail})" if detail else "")
            print(msg, flush=True)
            failures.append(msg)

    def finish():
        print(f"\nCONTRACT CHECKS: {len(ran) - len(failures)}/{len(ran)} passed", flush=True)
        if failures:
            print(f"\nCONTRACT SUITE FAILED ({len(failures)} failures)", file=sys.stderr)
            sys.exit(1)
        print("\nALL ENGINE CONTRACT TESTS PASSED!", flush=True)

    # 1. Health & models metadata
    st_h, health = http_json(url, "/health")
    st_m, models = http_json(url, "/v1/models")
    check("health_200", st_h == 200 and health.get("status") == "ok", f"status={st_h} body={health}")
    model_info = (models.get("data") or [{}])[0]
    model_id = model_info.get("id", "")
    muse = model_id.startswith("muse")
    deepseek = model_id.startswith("deepseek")
    max_seq = int(model_info.get("max_model_len") or health.get("max_model_len") or 0)
    efforts = model_info.get("supported_reasoning_efforts") or health.get("supported_reasoning_efforts") or []
    check("models_metadata", st_m == 200 and bool(model_id) and max_seq >= 4096 and "none" in efforts, f"model={model_id} max_seq={max_seq} efforts={efforts}")
    if deepseek:
        name, ok, detail = deepseek_engram_check(health, no_engram=no_engram, model_info=model_info)
        check(name, ok, detail, show_detail=True)
        if not ok:
            finish()
        expected = ["none", "enabled", "on", "low", "medium", "high", "xhigh", "max"]
        defaults = [info.get("default_reasoning_effort") for info in (health, model_info)]
        advertised = [info.get("supported_reasoning_efforts") for info in (health, model_info)]
        check(
            "deepseek_effort_metadata",
            defaults == ["none", "none"] and all(
                isinstance(names, list) and all(isinstance(name, str) for name in names)
                and sorted(names) == sorted(expected) for names in advertised
            ),
            f"defaults={defaults!r} efforts={advertised!r}",
        )
        invalid = "not-a-reasoning-effort"
        st_bad, bad = http_json(url, "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 1,
            "reasoning_effort": invalid,
        })
        error = bad.get("error") or {}
        check(
            "deepseek_unknown_effort_http_400",
            st_bad == 400 and error.get("param") == "reasoning_effort"
            and error.get("type") == "invalid_request_error" and error.get("code") == "invalid_value"
            and invalid in error.get("message", ""),
            f"status={st_bad} body={bad}",
        )

    # 2. Thinking-Off SSE vs non-streaming exact parity & zero reasoning leakage
    prompt_off = "List the first 5 prime numbers separated by commas, then write one short sentence."
    req_off = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt_off}],
        "max_tokens": 64,
        "temperature": 0.0,
        "reasoning_effort": "none",
    }
    st_b, batch_off = http_json(url, "/v1/chat/completions", dict(req_off, stream=False))
    sse_off = http_sse(url, "/v1/chat/completions", req_off)
    b_msg = (batch_off.get("choices") or [{}])[0].get("message") or {}
    b_usage = batch_off.get("usage") or {}
    b_rtok = (b_usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    s_usage = sse_off["usage"]
    s_rtok = (s_usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    check("off_zero_reasoning_nonstream", st_b == 200 and b_msg.get("reasoning_content") is None and b_rtok == 0, f"rtok={b_rtok} rsn={b_msg.get('reasoning_content')!r}")
    check("off_zero_reasoning_sse", sse_off["saw_done"] and sse_off["reasoning_content"] is None and s_rtok == 0, f"rtok={s_rtok} rsn={sse_off['reasoning_content']!r}")
    check(
        "off_sse_equals_nonstream",
        (b_msg.get("content") or "") == sse_off["content"]
        and b_usage.get("completion_tokens") == s_usage.get("completion_tokens")
        and len(sse_off["content"]) > 0,
        f"batch_len={len(b_msg.get('content') or '')} sse_len={len(sse_off['content'])} b_ct={b_usage.get('completion_tokens')} s_ct={s_usage.get('completion_tokens')}",
    )

    # 3. Thinking-On channel isolation + SSE vs non-streaming parity + mid-thought truncation isolation
    think_effort = "enabled" if "enabled" in efforts else ("high" if "high" in efforts else ("low" if "low" in efforts else None))
    if think_effort:
        req_on_short = {
            "model": model_id,
            "messages": [{"role": "user", "content": "Prove step by step why sqrt(2) is irrational."}],
            "max_tokens": 24,
            "temperature": 0.0,
            "reasoning_effort": think_effort,
        }
        st_on, b_on = http_json(url, "/v1/chat/completions", dict(req_on_short, stream=False))
        s_on = http_sse(url, "/v1/chat/completions", req_on_short)
        b_on_msg = (b_on.get("choices") or [{}])[0].get("message") or {}
        b_on_usage = b_on.get("usage") or {}
        b_on_rtok = (b_on_usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        s_on_rtok = (s_on["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens")
        check(
            "on_mid_thought_no_leak",
            st_on == 200
            and isinstance(b_on_rtok, int)
            and b_on_rtok > 0
            and s_on_rtok == b_on_rtok
            and (b_on_msg.get("content") or "") == s_on["content"]
            and (b_on_msg.get("reasoning_content") or "") == (s_on["reasoning_content"] or "")
            and "to=self" not in s_on["content"]
            and "<think>" not in s_on["content"],
            f"b_rtok={b_on_rtok} s_rtok={s_on_rtok} b_vis={b_on_msg.get('content')!r} s_vis={s_on['content']!r}",
        )

        # Thinking-On with reasoning headroom reaches visible answer
        req_on_full = {
            "model": model_id,
            "messages": [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
            "max_tokens": 128,
            "max_reasoning_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": think_effort,
        }
        s_full = http_sse(url, "/v1/chat/completions", req_on_full)
        full_rtok = (s_full["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens")
        check(
            "on_reaches_visible_answer",
            bool(s_full["content"].strip()) and isinstance(full_rtok, int) and full_rtok > 0 and "391" in s_full["content"],
            f"rtok={full_rtok} content={s_full['content'][:120]!r}",
        )

    # 4. Context overflow rejection (HTTP 400 context_length_exceeded, zero silent truncation)
    if max_seq > 0:
        # ~3 tokens per repetition -> safely exceeds max_seq
        oversized = "alpha beta gamma " * (max_seq // 2 + 500)
        st_ov, ov_body = http_json(
            url,
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": oversized}],
                "max_tokens": 32,
                "temperature": 0.0,
                "reasoning_effort": "none",
            },
        )
        err_code = (ov_body.get("error") or {}).get("code")
        check("context_overflow_http_400", st_ov == 400 and err_code == "context_length_exceeded", f"status={st_ov} body={ov_body}")

    # 5. Loaded batched correctness (c=4 concurrent high-margin deterministic prompts match solo & expected answers, catching KV/slot races without false positives from open-ended BF16 tie-breaks)
    if not skip_batch:
        cases = [
            ("Compute 17 * 23. Reply with only the integer.", "391"),
            ("Compute 144 / 12. Reply with only the integer.", "12"),
            ("What is the capital of Japan? Reply with only the city name.", "Tokyo"),
            ("What is the chemical symbol for gold? Reply with only the 2-letter symbol.", "Au"),
        ]
        solo_outputs = []
        for p, _ in cases:
            r = http_sse(
                url,
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                },
            )
            solo_outputs.append(r["content"].strip())

        _ = http_sse(url, "/v1/chat/completions", {"model": model_id, "messages": [{"role": "user", "content": "Reset."}], "max_tokens": 4, "temperature": 0.0, "reasoning_effort": "none"})
        barrier = threading.Barrier(len(cases))
        batch_outputs = [None] * len(cases)
        batch_errs = []

        def worker(idx: int):
            try:
                barrier.wait(timeout=30)
                r = http_sse(
                    url,
                    "/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": cases[idx][0]}],
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "reasoning_effort": "none",
                    },
                )
                batch_outputs[idx] = r["content"].strip()
            except Exception as exc:
                batch_errs.append(f"slot {idx}: {exc}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(cases))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        matched = sum(
            1
            for (_, expected), solo, batch in zip(cases, solo_outputs, batch_outputs)
            if batch is not None and expected.lower() in batch.lower() and (batch == solo or expected.lower() in solo.lower())
        )
        check(
            "batched_c4_correctness",
            not batch_errs and matched == len(cases),
            f"matched={matched}/{len(cases)} solo={solo_outputs} batch={batch_outputs} errs={batch_errs}",
        )

    # 6. Multi-turn prefix cache reuse sanity
    long_prefix = "Prefix context line about distributed Blackwell GPU clusters and RDMA rings.\n" * 40
    r1 = http_sse(
        url,
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": long_prefix + "Summarize in one sentence."}],
            "max_tokens": 32,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
    )
    r2 = http_sse(
        url,
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [
                {"role": "user", "content": long_prefix + "Summarize in one sentence."},
                {"role": "assistant", "content": r1["content"]},
                {"role": "user", "content": "Now give one bullet point."},
            ],
            "max_tokens": 32,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
    )
    cached_t = int((r2["timings"] or {}).get("cached_prefix_tokens") or 0)
    cached_u = ((r2["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    check(
        "multiturn_prefix_cache_reused",
        cached_t > 200 and cached_u == cached_t and bool(r2["content"].strip()),
        f"cached_prefix_tokens={cached_t} usage_cached_tokens={cached_u}",
    )

    def warm_cache(resp: dict, prompt_tokens: int):
        cached, timings_cached = cache_counts(resp)
        return isinstance(cached, int) and cached == timings_cached and 0.9 * prompt_tokens < cached

    def in_ds_batch(resp: dict):
        mode = (resp.get("timings") or {}).get("mode", "")
        return mode.rsplit("-", 1)[-1].startswith(("batch", "bdspark"))

    cache_req = {
        "model": model_id,
        "messages": [{"role": "user", "content": uuid.uuid4().hex + "\n" + long_prefix + "Say OK."}],
        "max_tokens": 16,
        "temperature": 0.0,
        "reasoning_effort": "none",
    }
    chat_path = "/v1/chat/completions"
    cold_status, cold = http_json(url, chat_path, cache_req)
    warm_status, warm = http_json(url, chat_path, cache_req)
    warm_sse = http_sse(url, chat_path, cache_req)
    cold_cached, cold_timing = cache_counts(cold)
    prompt_tokens = (cold.get("usage") or {}).get("prompt_tokens", 0)
    cold_limit = 68 if muse else 0
    check(
        "prefix_cache_cold_then_warm",
        cold_status == warm_status == 200 and warm_sse["saw_done"]
        and prompt_tokens > 68
        and isinstance(cold_cached, int) and 0 <= cold_cached <= cold_limit and cold_cached == cold_timing
        and warm_cache(warm, prompt_tokens) and cache_counts(warm) == cache_counts(warm_sse),
        f"prompt_tokens={prompt_tokens} cold={cache_counts(cold)} warm={cache_counts(warm)} sse={cache_counts(warm_sse)}",
    )

    if deepseek and not skip_batch:
        first_turn = {"role": "user", "content": uuid.uuid4().hex + "\n" + long_prefix + "Reply with OK."}
        prime = dict(cache_req, messages=[first_turn], max_tokens=8)
        # Leave thousands of new tokens to prefill. The peers must arrive after
        # the initial coalescing window and before the solo prefill ends.
        next_turn = {"role": "user", "content":
                     "Rack telemetry is nominal after routine maintenance.\n" * 550
                     + "Count from one to thirty in digits, separated by commas."}
        peers = [dict(prime, messages=[{"role": "user", "content": f"Count from {n} to {n + 30} in digits."}],
                      max_tokens=16) for n in (41, 71, 101)]
        attempts = []
        joined_ok = False
        with ThreadPoolExecutor(max_workers=4) as pool:
            for stagger in (0.03, 0.08, 0.16):
                st_prime, primed = http_json(url, chat_path, prime)
                prime_tokens = (primed.get("usage") or {}).get("prompt_tokens", 0)
                reply = ((primed.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                extend = dict(prime, messages=[first_turn, {"role": "assistant", "content": reply}, next_turn],
                              max_tokens=64)
                lead = pool.submit(http_json, url, chat_path, extend)
                time.sleep(stagger)
                others = [pool.submit(http_json, url, chat_path, body) for body in peers]
                st_join, joined = lead.result()
                peer_results = [other.result() for other in others]
                timings = joined.get("timings") or {}
                completion_tokens = timings.get("completion_tokens", 0)
                lead_prompt = (joined.get("usage") or {}).get("prompt_tokens", 0)
                cached, timing_cached = cache_counts(joined)
                attempts.append({
                    "stagger_s": stagger, "prime_status": st_prime, "prime_tokens": prime_tokens,
                    "lead_status": st_join, "prompt_tokens": lead_prompt, "completion_tokens": completion_tokens,
                    "mode": timings.get("mode"), "prefill_ms": timings.get("prefill_ms"),
                    "cached": (cached, timing_cached), "peers": [
                        (status, cache_counts(resp), in_ds_batch(resp)) for status, resp in peer_results
                    ],
                })
                # DeepSeek rounds reuse down to an even token boundary.
                joined_ok = (
                    st_prime == st_join == 200 and prime_tokens > 68 and bool(reply.strip())
                    and prime_tokens < lead_prompt and lead_prompt + extend["max_tokens"] < 10_208
                    and completion_tokens > 1 and in_ds_batch(joined)
                    and isinstance(cached, int) and cached == timing_cached and cached >= (prime_tokens & ~1)
                    and all(status == 200 and in_ds_batch(resp) and cache_counts(resp) == (0, 0)
                            for status, resp in peer_results)
                )
                if joined_ok:
                    break
        check("warm_prefix_reuse_survives_batch_join", joined_ok, f"attempts={attempts}", show_detail=True)

    # 6b. Requests that finish during prefill (max_tokens=1) overwrite cached KV. A later request must not reuse it.
    def greedy_chat(prompt: str, max_tokens: int, timeout: float = 180.0):
        return http_json(
            url,
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "reasoning_effort": "none",
            },
            timeout=timeout,
        )

    colours = ["red", "blue", "green", "black", "white"]
    inventory = (
        "Inventory list. "
        + " ".join(f"Item {i} is a {colours[i % 5]} box." for i in range(60))
        + " What colour is item 7? Reply with only the colour."
    )
    cities = "Unrelated list. " + " ".join(f"City {i} has {i * 37 % 91} bridges." for i in range(70))
    iso_statuses = []
    iso_replies = []
    burst = threading.Barrier(2)

    def one_token(idx: int):
        burst.wait(timeout=30)
        iso_statuses.append(greedy_chat(f"{cities} Question {idx}: how many bridges has city 5?", 1)[0])

    # Only a burst that the server batches exercises this, so try a few times.
    for _ in range(3):
        iso_statuses.append(greedy_chat(inventory, 16)[0])
        burst_threads = [threading.Thread(target=one_token, args=(i,)) for i in range(2)]
        for t in burst_threads:
            t.start()
        for t in burst_threads:
            t.join()
        st_iso, iso = greedy_chat(inventory, 16)
        iso_statuses.append(st_iso)
        iso_replies.append(((iso.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    check(
        "prefix_cache_not_stale_after_one_token_burst",
        iso_statuses == [200] * 12 and all("green" in r.lower() for r in iso_replies),
        f"statuses={iso_statuses} replies={iso_replies!r}",
    )

    # 6c. A long chat overwrites early positions in sliding-window KV. A short chat that shares only the
    # template prefix must not reuse them, neither directly after it nor after a follow-up that reused part of it.
    records = [f"Record {i}: pump {i * 7 % 97} runs at {i * 13 % 89} bar.\n" for i in range(380)]
    long_chat = "Log.\n" + "".join(records) + "Say OK."
    follow_up = "Log.\n" + "".join(records[:245]) + "Say OK."

    def usage_of(resp: dict):
        u = resp.get("usage") or {}
        return u.get("prompt_tokens", 0), (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)

    def short_reply():
        st, resp = greedy_chat("Compute 17 * 23. Reply with only the integer.", 16)
        return st, ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""

    long_pt = usage_of(greedy_chat(long_chat, 4)[1])[0]
    st_short, short_txt = short_reply()
    check(
        "short_chat_correct_after_long_chat",
        long_pt > 4200 and st_short == 200 and "391" in short_txt,
        f"status={st_short} long_prompt_tokens={long_pt} reply={short_txt!r}",
    )
    greedy_chat(long_chat, 4)
    follow_cached = usage_of(greedy_chat(follow_up, 4)[1])[1]
    st_short, short_txt = short_reply()
    # Only Muse is known to reuse this much here; without the reuse the case is not reached.
    check(
        "short_chat_correct_after_shrinking_follow_up",
        st_short == 200 and "391" in short_txt and (follow_cached > 3000 or "muse" not in model_id),
        f"status={st_short} follow_up_cached_tokens={follow_cached} reply={short_txt!r}",
    )

    # 7. Real-world usability: temperature + top_p sampling works BEYOND token 1 (forced identical prefix, distinct seeds diverge past prefix, identical seed repeats)
    samp_prompt = "Begin your reply with the exact words 'The old lighthouse stood' and continue with two imaginative sentences."
    # Reusing a different number of cached tokens changes the logits slightly, which can change a sampled
    # token. Send the prompt once first so that all three requests below reuse the same prefix.
    greedy_chat(samp_prompt, 4)
    st_s1, samp1 = http_json(
        url,
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": samp_prompt}],
            "max_tokens": 64,
            "temperature": 0.8,
            "top_p": 0.95,
            "seed": 101,
            "reasoning_effort": "none",
        },
    )
    st_s2, samp2 = http_json(
        url,
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": samp_prompt}],
            "max_tokens": 64,
            "temperature": 0.8,
            "top_p": 0.95,
            "seed": 202,
            "reasoning_effort": "none",
        },
    )
    st_s3, samp3 = http_json(
        url,
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": samp_prompt}],
            "max_tokens": 64,
            "temperature": 0.8,
            "top_p": 0.95,
            "seed": 101,
            "reasoning_effort": "none",
        },
    )
    s1_txt = ((samp1.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    s2_txt = ((samp2.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    s3_txt = ((samp3.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    same_prefix = s1_txt.strip().startswith("The old lighthouse stood") and s2_txt.strip().startswith("The old lighthouse stood")
    check(
        "sampling_temp_top_p",
        st_s1 == 200 and st_s2 == 200 and st_s3 == 200
        and same_prefix
        and len(s1_txt.strip()) > 35 and len(s2_txt.strip()) > 35
        and s1_txt != s2_txt
        and s1_txt == s3_txt,
        f"same_prefix={same_prefix} s1={s1_txt[:70]!r} s2={s2_txt[:70]!r} s3_match={s1_txt == s3_txt}",
    )

    # 8. Real-world usability: OpenAI tool_calls response parsing
    st_tc, tc_resp = http_json(
        url,
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Call the get_weather tool for city 'Dorado' right now."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }],
            "max_tokens": 128,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
    )
    tc_ch = (tc_resp.get("choices") or [{}])[0]
    tc_list = (tc_ch.get("message") or {}).get("tool_calls") or []
    tc_ok = (
        st_tc == 200
        and len(tc_list) >= 1
        and (tc_list[0].get("function") or {}).get("name") == "get_weather"
        and "dorado" in str((tc_list[0].get("function") or {}).get("arguments", "")).lower()
    )
    check("tool_calls_parsed", tc_ok, f"finish={tc_ch.get('finish_reason')} tc={tc_list!r} content={(tc_ch.get('message') or {}).get('content')!r}")

    # Muse follows its own chat template for tools. DeepSeek uses a different tool format.
    if "muse" in model_id.lower():
        tools = [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
            for name, desc in (
                ("get_weather", "Get current weather for a city."),
                ("get_local_time", "Get the current local time in a city."),
            )
        ]

        def tool_chat(messages, effort):
            st, resp = http_json(
                url,
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": messages,
                    "tools": tools,
                    "max_tokens": 1024,
                    "temperature": 0.0,
                    "reasoning_effort": effort,
                },
            )
            ch = (resp.get("choices") or [{}])[0]
            return st, ch.get("message") or {}, ch.get("finish_reason")

        def call_list(msg):
            return [
                (c["function"]["name"], json.loads(c["function"]["arguments"]))
                for c in msg.get("tool_calls") or []
            ]

        for effort in ("none", "high"):
            ask = [{"role": "user", "content": "What is the weather in Dorado, and what time is it there?"}]
            st_a, msg_a, fin_a = tool_chat(ask, effort)
            calls = call_list(msg_a)
            check(
                f"tool_calls_parallel_{effort}",
                st_a == 200 and fin_a == "tool_calls"
                and sorted(n for n, _ in calls) == ["get_local_time", "get_weather"]
                and all("dorado" in str(a.get("city", "")).lower() for _, a in calls),
                f"finish={fin_a} calls={calls} content={msg_a.get('content')!r}",
            )

            results = {"get_weather": "31 C, sunny", "get_local_time": "14:05"}
            history = ask + [msg_a] + [
                {"role": "tool", "tool_call_id": c["id"], "content": results.get(c["function"]["name"], "")}
                for c in msg_a.get("tool_calls") or []
            ]
            st_b2, msg_b, fin_b = tool_chat(history, effort)
            answer = msg_b.get("content") or ""
            check(
                f"tool_results_used_{effort}",
                st_b2 == 200 and fin_b == "stop" and not msg_b.get("tool_calls") and "31" in answer,
                f"finish={fin_b} calls={call_list(msg_b)} content={answer!r}",
            )

            st_c, msg_c, fin_c = tool_chat([{"role": "user", "content": "What is 2 + 2?"}], effort)
            check(
                f"tools_offered_not_needed_{effort}",
                st_c == 200 and fin_c == "stop" and not msg_c.get("tool_calls") and "4" in (msg_c.get("content") or ""),
                f"finish={fin_c} calls={call_list(msg_c)} content={msg_c.get('content')!r}",
            )

        sse_tc = http_sse(
            url,
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "What is the weather in Dorado?"}],
                "tools": tools,
                "max_tokens": 1024,
                "temperature": 0.0,
                "reasoning_effort": "high",
            },
        )
        names = [c["function"]["name"] for c in sse_tc["tool_calls"]]
        check(
            "tool_calls_streamed",
            sse_tc["finish_reason"] == "tool_calls" and names == ["get_weather"],
            f"finish={sse_tc['finish_reason']} calls={sse_tc['tool_calls']}",
        )

        # tool_choice: "none" gives no calls, "required" works like "auto", and an unknown value is refused.
        choices = {}
        for choice in ("none", "required", "unknown"):
            st, resp = http_json(
                url,
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "What is the weather in Dorado?"}],
                    "tools": tools,
                    "tool_choice": choice,
                    "max_tokens": 1024,
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                },
            )
            choices[choice] = st, resp
        st_none, none_resp = choices["none"]
        none_ch = (none_resp.get("choices") or [{}])[0]
        none_msg = none_ch.get("message") or {}
        st_req, req_resp = choices["required"]
        req_ch = (req_resp.get("choices") or [{}])[0]
        st_bad, bad_resp = choices["unknown"]
        check(
            "tool_choice",
            st_none == 200 and none_ch.get("finish_reason") == "stop"
            and none_msg.get("content") and not none_msg.get("tool_calls")
            and st_req == 200 and req_ch.get("finish_reason") == "tool_calls"
            and [n for n, _ in call_list(req_ch.get("message") or {})] == ["get_weather"]
            and st_bad == 400 and (bad_resp.get("error") or {}).get("param") == "tool_choice",
            f"none={st_none} {none_ch} required={st_req} {req_ch} unknown={st_bad} {bad_resp}",
        )

    # 9. Real-world usability: 8K long-context needle retrieval accuracy
    filler = (
        "Log line: Distributed storage telemetry recorded nominal voltage, stable thermal headroom, "
        "and balanced queue depth across rack switches during routine background maintenance.\n"
    )
    haystack = (filler * 160) + "IMPORTANT RECORD: The secret calibration passkey is FUEGO-NEEDLE-7492.\n" + (filler * 160)
    st_n, n_resp = http_json(
        url,
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": haystack + "\nWhat is the exact secret calibration passkey mentioned above? Reply with only the passkey."}],
            "max_tokens": 32,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
    )
    n_txt = (((n_resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    n_pt = (n_resp.get("usage") or {}).get("prompt_tokens", 0)
    check("long_context_8k_needle", st_n == 200 and n_pt > 6000 and "FUEGO-NEEDLE-7492" in n_txt, f"pt={n_pt} reply={n_txt!r}")

    # 10. SparkModelBench Fidelity compatibility: /v1/completions echo=true, logprobs=1 returns exact teacher-forced prompt logprobs
    lp_prompt = (
        "The quick brown fox jumps over the lazy dog. "
        "In distributed computing, remote direct memory access allows low-latency transfers between nodes."
    )
    st_lp, lp_resp = http_json(
        url,
        "/v1/completions",
        {
            "model": model_id,
            "prompt": lp_prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "echo": True,
            "logprobs": 1,
        },
    )
    lp_ch = (lp_resp.get("choices") or [{}])[0]
    lp_obj = lp_ch.get("logprobs") or {}
    lp_vals = lp_obj.get("token_logprobs") or []
    lp_toks = lp_obj.get("tokens") or []
    lp_pt = (lp_resp.get("usage") or {}).get("prompt_tokens", 0)
    non_first = [v for v in lp_vals[1:] if isinstance(v, (int, float))]
    mean_nll = (-sum(non_first) / len(non_first)) if non_first else 999.0
    lp_ok = (
        st_lp == 200
        and lp_pt >= 15
        and len(lp_vals) == lp_pt
        and len(lp_toks) == lp_pt
        and lp_vals[0] is None
        and len(non_first) == lp_pt - 1
        and all(v <= 1e-6 for v in non_first)
        and 0.05 <= mean_nll <= 10.0
    )
    check(
        "prompt_logprobs_echo_nll",
        lp_ok,
        f"status={st_lp} pt={lp_pt} n_lp={len(lp_vals)} mean_nll={mean_nll:.3f}",
    )

    if deepseek:
        # Scoring requests explicitly disable prefix reuse. Token IDs hit each
        # requested length exactly, independent of the model's tokenizer.
        # Twelve runs just above the 1024-token W2-pipe threshold; two at
        # the other lengths keep the cold check inexpensive.
        target_runs = ((130, 2), (700, 2), (1100, 12), (6000, 2))
        cold_start = time.monotonic()
        st_ids, tokenized = http_json(
            url, "/tokenize", {"model": model_id, "prompt": lp_prompt, "add_special_tokens": False},
        )
        source_ids = tokenized.get("tokens") or []

        def cold_scores(status, response, n):
            usage = response.get("usage") or {}
            choice = (response.get("choices") or [{}])[0]
            vals = (choice.get("logprobs") or {}).get("token_logprobs") or []
            if (
                status == 200 and usage.get("prompt_tokens") == n
                and cache_counts(response) == (0, 0)
                and len(vals) == n and vals[0] is None
                and all(type(v) in (float, int) and math.isfinite(v) for v in vals[1:])
            ):
                return vals
            return None

        cases = []
        if st_ids == 200 and source_ids:
            for n, runs in target_runs:
                ids = (source_ids * ((n + len(source_ids) - 1) // len(source_ids)))[:n]
                request = {"model": model_id, "prompt": ids, "max_tokens": 1,
                           "temperature": 0.0, "echo": True, "logprobs": 1}
                baseline = cold_scores(*http_json(url, "/v1/completions", request), n)
                if baseline is None:
                    cases.append((n, 1, False, None))
                    continue
                for run in range(2, runs + 1):
                    scores = cold_scores(*http_json(url, "/v1/completions", request), n)
                    if scores != baseline:
                        mismatch = (
                            next(i for i, (x, y) in enumerate(zip(baseline, scores)) if x != y)
                            if scores is not None else None
                        )
                        cases.append((n, run, False, mismatch))
                        break
                else:
                    cases.append((n, runs, True, None))
        check(
            "deepseek_cold_prompt_logprobs_exact",
            len(cases) == len(target_runs) and all(ok for _, _, ok, _ in cases),
            f"tokenize_status={st_ids} elapsed={time.monotonic() - cold_start:.1f}s "
            f"(length, run, exact, first_mismatch)={cases}",
        )

        for name, ok, detail in deepseek_window_checks(url, model_id, health):
            check(name, ok, detail, show_detail=True)

    # 10b. Sampled and scoring requests wait for the active batch, then run alone.
    if muse or deepseek:
        def while_busy(send):
            """Returns send()'s result, or an error text if it failed or the background load did not run."""
            load = []
            started = threading.Event()
            ready = threading.Barrier(2)

            def background(i: int):
                body = {"model": model_id, "max_tokens": 512, "temperature": 0.0, "reasoning_effort": "none",
                        "ignore_eos": True, "messages": [{"role": "user", "content":
                            f"List every integer from {1 + i} through {2000 + i}, one per line. Do not skip any."}]}
                ready.wait(timeout=30)
                response = http_sse(url, chat_path, body, started=started)
                load.append((response["status"], response["saw_done"], response["usage"].get("completion_tokens")))

            busy = [threading.Thread(target=background, args=(i,)) for i in range(2)]
            for t in busy:
                t.start()
            started_busy = started.wait(timeout=30) and not load
            try:
                result = send() if started_busy else None
            except OSError as exc:
                result = repr(exc)
            for t in busy:
                t.join()
            return result if started_busy and load == [(200, True, 512)] * 2 else f"background load did not run: {load}"

        def with_seed(seed):
            status, response = http_json(
                url,
                chat_path,
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Write two sentences about an invented animal."}],
                    "max_tokens": 48,
                    "temperature": 1.0,
                    "seed": seed,
                    "reasoning_effort": "none",
                    # Compare cold prefills: Muse can sample differently from a reused prefix.
                    "cache_salt": str(uuid.uuid4()),
                },
            )
            choice = (response.get("choices") or [{}])[0]
            return status, (choice.get("message") or {}).get("content"), choice.get("finish_reason")

        def two_seeds():
            ready = threading.Barrier(2)

            def send(seed):
                ready.wait(timeout=30)
                return with_seed(seed)

            with ThreadPoolExecutor(max_workers=2) as pool:
                return list(pool.map(send, (1, 2)))

        solo = [with_seed(seed) for seed in (1, 2)]
        seeded = while_busy(two_seeds)
        check(
            "sampling_honored_under_load",
            all(status == 200 and text for status, text, _ in solo)
            and solo[0][1] != solo[1][1] and seeded == solo,
            f"solo={solo!r} loaded={seeded!r}",
        )
        busy_lp = while_busy(
            lambda: http_json(
                url,
                "/v1/completions",
                {"model": model_id, "prompt": lp_prompt, "max_tokens": 1, "temperature": 0.0, "echo": True, "logprobs": 1},
            )
        )
        busy_ok = isinstance(busy_lp, tuple) and busy_lp[0] == 200
        busy_choice = (busy_lp[1].get("choices") or [{}])[0] if busy_ok else {}
        busy_lps = (busy_choice.get("logprobs") or {}).get("token_logprobs") or []
        check(
            "prompt_logprobs_under_load",
            lp_ok and len(busy_lps) == lp_pt and busy_lps[0] is None
            and all(isinstance(a, (int, float)) and abs(a - b) < 0.05 for a, b in zip(busy_lps[1:], lp_vals[1:])),
            f"result={str(busy_lp)[:160]}",
        )

        def abandon():
            """Close an exclusive sampled request before its first token."""
            body = {"model": model_id, "max_tokens": 2048, "temperature": 0.7, "seed": 7,
                    "reasoning_effort": "none", "ignore_eos": True, "messages": [{"role": "user", "content":
                        "List every integer from 1 through 20000, one per line. Do not skip any."}]}
            try:
                with open_sse(url, chat_path, body, timeout=1.0) as response:
                    return "started" if any(line.startswith(b"data:") for line in response) else "no data"
            except TimeoutError:
                return "abandoned"

        def probe():
            return greedy_chat("Compute 17 * 23. Reply with only the integer.", 16, timeout=30)

        try:
            if deepseek:
                # The follow-up must actually join the running batch, rather than
                # merely finish eventually after the deferred job got its turn.
                def abandon_and_probe():
                    abandoned = abandon()
                    status, reply = probe()
                    return abandoned, status, in_ds_batch(reply)

                outcome = while_busy(abandon_and_probe)
                expected = ("abandoned", 200, True)
            else:
                outcome = (while_busy(abandon), probe()[0])
                expected = ("abandoned", 200)
        except OSError as exc:
            outcome = repr(exc)
        check("abandoned_request_does_not_block", outcome == expected, f"outcome={outcome}")

    # 11. SparkModelBench prefill and c4 compatibility
    if muse or deepseek:
        cmpl = {"model": model_id, "temperature": 0.0, "max_tokens": 16}
        text = "Remote direct memory access moves data between nodes without copying it through the kernel. " * 8
        st_t, tok = http_json(url, "/tokenize", {"model": model_id, "prompt": text, "add_special_tokens": False})
        _, tok_bos = http_json(url, "/tokenize", {"model": model_id, "prompt": text})
        ids = tok.get("tokens") or []
        check(
            "tokenize_shape",
            st_t == 200 and len(ids) > 64 and all(type(t) is int for t in ids)
            and tok.get("count") == len(ids) and tok.get("max_model_len") == max_seq
            and (tok_bos.get("tokens") or [])[1:] == ids
            and (not deepseek or tok_bos["tokens"][0] == 0),
            f"status={st_t} count={tok.get('count')} n={len(ids)}",
        )
        st_text, by_text = http_json(url, "/v1/completions", dict(cmpl, prompt=text, use_spec=False))
        st_i, by_ids = http_json(url, "/v1/completions", dict(cmpl, prompt=tok_bos.get("tokens"), use_spec=False))
        check(
            "token_id_prompt_equals_text_prompt",
            st_i == st_text == 200 and by_ids["choices"][0]["text"] == by_text["choices"][0]["text"]
            and by_ids["usage"]["prompt_tokens"] == tok_bos["count"],
            f"status={st_i} ids={by_ids} text={by_text}",
        )
        bad = {str(p): http_json(url, "/v1/completions", dict(cmpl, prompt=p))[0]
               for p in ([], "", [-1], [1.5], [10**7], [2**32], [2**64])}
        check("invalid_prompts_http_400", set(bad.values()) == {400}, f"{bad}")

        want = 48
        short = {
            "model": model_id,
            "messages": [{"role": "user", "content": "Compute 17 * 23. Reply with only the integer."}],
            "max_tokens": want,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        plain = http_sse(url, "/v1/chat/completions", short)
        effort_wins = http_sse(url, chat_path, dict(short, reasoning_effort=think_effort))
        enabled = (
            (effort_wins["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens", 0) > 0
            if deepseek else effort_wins["usage"].get("prompt_tokens") != plain["usage"].get("prompt_tokens")
        )
        check(
            "thinking_switch_maps_to_effort",
            plain["finish_reason"] == "stop" and "391" in plain["content"] and plain["reasoning_content"] is None
            and enabled,
            f"off={plain} explicit={effort_wins}",
        )
        forced = dict(short, ignore_eos=True)
        runs = {
            "speculative": http_sse(url, "/v1/chat/completions", forced),
            "plain": http_sse(url, "/v1/chat/completions", dict(forced, use_spec=False)),
            "sampled": http_sse(url, "/v1/chat/completions", dict(forced, temperature=0.8, seed=7)),
        }
        status, buffered = http_json(url, chat_path, forced)
        ready = threading.Barrier(4 if deepseek else 5)
        forced_started = threading.Event()

        def mixed_worker(i: int):
            if deepseek and i == 4:
                # Send the stopping request into active forced generation, not after it.
                if not forced_started.wait(timeout=30):
                    return None
            else:
                ready.wait(timeout=30)
            return http_sse(
                url, chat_path, dict(forced, max_tokens=want + i, ignore_eos=i < 4),
                started=forced_started if deepseek and i < 4 else None,
            )

        with ThreadPoolExecutor(max_workers=5) as pool:
            *slots, natural = pool.map(mixed_worker, range(5))
        counts = {k: r["usage"].get("completion_tokens") for k, r in runs.items()}
        counts["batched"] = [r["usage"].get("completion_tokens") for r in slots]
        greedy = [runs["speculative"], runs["plain"], *slots]
        check(
            "ignore_eos_runs_to_max_tokens",
            counts == {"speculative": want, "plain": want, "sampled": want, "batched": [want + i for i in range(4)]}
            and all(r["finish_reason"] == "length" and r["saw_done"] for r in [*runs.values(), *slots])
            and all(r["content"].startswith(plain["content"]) for r in greedy)
            and status == 200 and buffered["usage"]["completion_tokens"] == want
            and buffered["choices"][0]["finish_reason"] == "length"
            and natural is not None and natural["saw_done"]
            and natural["finish_reason"] == "stop" and natural["content"] == plain["content"]
            and (not deepseek or (in_ds_batch(natural) and any(in_ds_batch(r) for r in slots))),
            f"counts={counts} forced_modes={[r['timings'].get('mode') for r in slots]} "
            f"natural={None if natural is None else (natural['finish_reason'], natural['timings'].get('mode'))}",
        )

        def cached(salt):
            body = dict(cmpl, prompt=ids, ignore_eos=True, **({} if salt is None else {"cache_salt": salt}))
            _, r = http_json(url, "/v1/completions", body)
            return r["usage"]["prompt_tokens_details"]["cached_tokens"]

        hits = [cached(s) for s in ("a", "a", "b", "b", None, None, "a")]
        reused = len(ids) - 1
        if deepseek:
            reused &= ~1  # DeepSeek resumes at an even token boundary.
        check("cache_salt_isolates_prefix", hits == [0, reused, 0, reused, 0, reused, 0], f"cached={hits} want_reuse={reused}")

    # 12. max_tokens=0 must not take the engine down. Last, because a server that fails it answers nothing afterwards.
    zero_results = []
    for zero_path, zero_body in (
        ("/v1/completions", {"model": model_id, "prompt": "hello", "max_tokens": 0}),
        ("/v1/chat/completions", {"model": model_id, "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8, "reasoning_effort": "none"}),
    ):
        try:
            zero_results.append(http_json(url, zero_path, zero_body, timeout=30)[0])
        except OSError as exc:
            zero_results.append(repr(exc))
    check("max_tokens_zero_keeps_serving", zero_results[0] in (200, 400) and zero_results[1] == 200, f"zero, next={zero_results}")

    finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="Base URL of running Fuego server, e.g. http://127.0.0.1:8080")
    ap.add_argument("--skip-batch", action="store_true", help="Skip c=4 batch parity test")
    ap.add_argument("--no-engram", action="store_true", help="Require Engram off on a DeepSeek server started with --no-engram")
    ap.add_argument("--deepseek-window-only", action="store_true", help="Run the DeepSeek sliding-window regressions only")
    ap.add_argument("--deepseek-baseline-chunk", type=int, help="Override the prefill chunk only on an older DeepSeek baseline server")
    args = ap.parse_args()
    if args.deepseek_baseline_chunk is not None:
        if not args.deepseek_window_only:
            ap.error("--deepseek-baseline-chunk requires --deepseek-window-only")
        if args.no_engram:
            ap.error("--deepseek-baseline-chunk cannot verify --no-engram on an older baseline server")
    if args.deepseek_window_only:
        status, health = http_json(args.url, "/health", timeout=5)
        model_id = health.get("model", "")
        if status != 200 or not model_id.startswith("deepseek"):
            ap.error("--deepseek-window-only requires a DeepSeek server")
        results = []
        if args.deepseek_baseline_chunk is None:
            results.append(deepseek_engram_check(health, no_engram=args.no_engram))
        if all(ok for _, ok, _ in results):
            results.extend(deepseek_window_checks(args.url, model_id, health, baseline_chunk=args.deepseek_baseline_chunk))
        for name, ok, detail in results:
            print(f"{'PASS' if ok else 'FAIL'}: {name} ({detail})", flush=True)
        sys.exit(int(not all(ok for _, ok, _ in results)))
    run_suite(args.url, skip_batch=args.skip_batch, no_engram=args.no_engram)


if __name__ == "__main__":
    main()
