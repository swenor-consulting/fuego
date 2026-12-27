#!/usr/bin/env python3
"""Strict shared SSE chat-completion reader for Fuego benchmark scripts.

stream = any number of TEXT events, then exactly one LAST event, then exactly one "data: [DONE]" event, then nothing.
event = one "data:" line (removing at most one leading ASCII space) and one empty line behind it, with ":" comment lines (each followed by one empty line) allowed before and between events.
TEXT = one JSON object, exactly one choice (index 0 or absent), finish_reason null, the keys usage and timings are not there (null counts as there), no error.
LAST = one JSON object, exactly one choice (index 0 or absent), finish_reason "stop" or "length", usage and timings there as JSON objects, no error.
Other top-level keys (id, object, model, created) are ignored.
Every line must be strict UTF-8 ending in LF or CRLF only (no unterminated lines, CR-only streams, or bare CR anywhere).
Every JSON object must have no repeated keys at any depth and finite numbers only (no NaN, Infinity, or 1e309).
Token counts come only as exact ints from usage with no fallback to timings (equal reasoning_tokens when both usage.reasoning_tokens and completion_tokens_details.reasoning_tokens are present), and LAST requires exact whole-number usage/timings consistency (usage.prompt_tokens == timings.prompt_tokens, usage.prompt_tokens_details.cached_tokens == timings.cached_prefix_tokens <= prompt_tokens, usage.total_tokens == prompt_tokens + completion_tokens + reasoning_tokens, completion_tokens + reasoning_tokens <= timings.completion_tokens <= max_tokens + max_reasoning_tokens (0 if not sent)).
timings keeps only the 13 known fields with validated types and non-negative values, measured requests require visible content (unmeasured warm-up, reset, and calibration may end empty), and reasoning_effort "none" forbids the reasoning_content key (even empty or null) and non-zero reasoning_tokens.
"""
import json
import math
import time
import urllib.request

KNOWN_TIMINGS_INT_FIELDS = frozenset({
    "prompt_tokens",
    "cached_prefix_tokens",
    "completion_tokens",
    "rounds",
    "saguaro_hits",
    "saguaro_misses",
})

KNOWN_TIMINGS_NUM_FIELDS = frozenset({
    "prefill_ms",
    "decode_ms",
    "tok_per_sec",
    "avg_tok_per_round",
    "draft_ms_avg",
    "verify_ms_avg",
})

KNOWN_TIMINGS_FIELDS = (
    "mode",
    "prompt_tokens",
    "cached_prefix_tokens",
    "completion_tokens",
    "prefill_ms",
    "decode_ms",
    "tok_per_sec",
    "rounds",
    "avg_tok_per_round",
    "draft_ms_avg",
    "verify_ms_avg",
    "saguaro_hits",
    "saguaro_misses",
)


def _reject_json_constant(constant: str):
    raise json.JSONDecodeError(f"Non-standard JSON constant {constant!r}", constant, 0)


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise json.JSONDecodeError(f"Non-finite float {token!r}", token, 0)
    return val


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for key, val in pairs:
        if key in out:
            raise json.JSONDecodeError(f"Duplicate JSON key {key!r}", key, 0)
        out[key] = val
    return out


def loads_strict_json(text: str):
    """Parse JSON strictly: refuse repeated keys at any depth, NaN/Infinity, and non-finite floats (e.g. 1e309)."""
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        parse_float=_parse_finite_float,
        object_pairs_hook=_reject_duplicate_keys,
    )


def _require_obj(val, label: str) -> dict:
    if not isinstance(val, dict):
        raise RuntimeError(f"Expected JSON object for {label}, got {type(val).__name__}")
    return val


def detect_model_info(
    base_url: str,
    requested_model: str | None = None,
    api_key: str | None = None,
) -> tuple[str, int, list[str]]:
    """Query /v1/models and return (model_id, max_model_len, supported_reasoning_efforts)."""
    hdrs = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    mreq = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models", headers=hdrs)
    with urllib.request.urlopen(mreq, timeout=15) as r:
        try:
            mdata = loads_strict_json(r.read().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"/v1/models returned invalid JSON: {exc}") from exc
    if not isinstance(mdata, dict):
        raise RuntimeError(f"/v1/models expected JSON object, got {type(mdata).__name__}")
    entries = mdata.get("data")
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("/v1/models returned empty data")
    entry = None
    if requested_model:
        for item in entries:
            if isinstance(item, dict) and item.get("id") == requested_model:
                entry = item
                break
        if entry is None:
            raise RuntimeError(f"Model {requested_model!r} not found in /v1/models")
    else:
        entry = entries[0]
    if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not entry["id"]:
        raise RuntimeError("/v1/models entry missing model id")
    model = entry["id"]
    max_seq = entry.get("max_model_len")
    if type(max_seq) is not int or max_seq <= 0:
        raise RuntimeError(f"/v1/models entry for {model!r} missing valid max_model_len (got {max_seq!r})")
    efforts = entry.get("supported_reasoning_efforts")
    if not isinstance(efforts, list) or not efforts or not all(isinstance(e, str) and e for e in efforts):
        raise RuntimeError(
            f"/v1/models entry for {model!r} missing valid supported_reasoning_efforts (got {efforts!r})"
        )
    return model, max_seq, list(efforts)


def read_sse_stream(
    raw_lines,
    *,
    max_tokens: int,
    reasoning_effort: str | None = None,
    max_reasoning_tokens: int | None = None,
    allow_empty_completion: bool = False,
    t0: float | None = None,
) -> dict:
    if t0 is None:
        t0 = time.perf_counter()
    t_first = t_end = None
    text_parts: list[str] = []
    usage = timings = finish_reason = None
    phase = "text"  # "text" -> "last" -> "done"
    need_blank: str | None = None

    for raw in raw_lines:
        if not isinstance(raw, (bytes, bytearray)):
            raise RuntimeError(f"Expected bytes line in SSE stream, got {type(raw).__name__}")
        try:
            text = bytes(raw).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RuntimeError(f"Invalid UTF-8 in SSE stream: {exc}") from exc
        if text.endswith("\r\n"):
            line = text[:-2]
        elif text.endswith("\n"):
            line = text[:-1]
        else:
            if "\r" in text:
                raise RuntimeError(f"Bare CR in SSE line: {text!r}")
            raise RuntimeError(f"Unterminated SSE line (missing LF or CRLF): {text!r}")
        if "\r" in line:
            raise RuntimeError(f"Bare CR in SSE line: {line!r}")
        if "\n" in line:
            raise RuntimeError(f"Embedded LF in SSE line: {line!r}")

        if need_blank is not None:
            if line != "":
                raise RuntimeError(f"Expected empty line after SSE {need_blank} line, got {line!r}")
            need_blank = None
            continue
        if phase == "done":
            raise RuntimeError(f"Unexpected SSE line after [DONE]: {line!r}")
        if line.startswith(":"):
            need_blank = "comment"
            continue
        if line == "":
            raise RuntimeError("Unexpected empty line in SSE stream")
        if not line.startswith("data:"):
            raise RuntimeError(f"Unexpected SSE line: {line!r}")

        payload = line[6:] if line.startswith("data: ") else line[5:]
        need_blank = "data"
        if phase == "last":
            if payload != "[DONE]":
                raise RuntimeError(f"Expected [DONE] after LAST SSE event, got {payload!r}")
            phase = "done"
            t_end = time.perf_counter()
            continue
        if payload == "[DONE]":
            raise RuntimeError("Missing LAST event before [DONE] in SSE stream")

        try:
            obj = loads_strict_json(payload)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Malformed JSON in SSE data line: {exc}") from exc
        if not isinstance(obj, dict):
            raise RuntimeError(f"Expected JSON object in SSE data line, got {type(obj).__name__}")
        if "error" in obj:
            raise RuntimeError(f"Unexpected error key in SSE event: {obj['error']!r}")

        choices = obj.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise RuntimeError(f"Expected exactly one choice in SSE event, got {choices!r}")
        ch = _require_obj(choices[0], "SSE choices[0]")
        if "index" in ch and (type(ch["index"]) is not int or ch["index"] != 0):
            raise RuntimeError(f"Expected SSE choice index 0 or absent, got {ch['index']!r}")
        if "finish_reason" not in ch:
            raise RuntimeError("Missing finish_reason in SSE choice")
        fr = ch["finish_reason"]

        if fr is None:
            for key in ("usage", "timings"):
                if key in obj:
                    raise RuntimeError(f"Unexpected {key} key in TEXT SSE event")
        elif isinstance(fr, str) and fr in ("stop", "length"):
            if "usage" not in obj:
                raise RuntimeError("Missing usage in LAST SSE event")
            if "timings" not in obj:
                raise RuntimeError("Missing timings in LAST SSE event")
            usage = _require_obj(obj["usage"], "SSE usage")
            timings = _require_obj(obj["timings"], "SSE timings")
            finish_reason = fr
            phase = "last"
        else:
            raise RuntimeError(f"Invalid finish_reason in SSE stream: {fr!r}")

        if "delta" in ch:
            delta = _require_obj(ch["delta"], "SSE delta")
            if reasoning_effort == "none" and "reasoning_content" in delta:
                raise RuntimeError("Unexpected reasoning_content key in SSE delta while reasoning_effort='none'")
            for field in ("reasoning_content", "content"):
                val = delta.get(field)
                if val is not None:
                    if not isinstance(val, str):
                        raise RuntimeError(f"Expected string for SSE {field}, got {type(val).__name__}")
                    if val and field == "content":
                        if t_first is None:
                            t_first = time.perf_counter()
                        text_parts.append(val)

    if need_blank is not None:
        raise RuntimeError(f"Unterminated SSE {need_blank} (missing trailing empty line)")
    if phase != "done":
        raise RuntimeError("SSE stream ended prematurely without [DONE]")
    if t_first is None and not allow_empty_completion:
        raise RuntimeError("No visible content tokens received in SSE stream")

    ttft_ms = ((t_first - t0) * 1e3) if t_first is not None else ((t_end - t0) * 1e3)
    total_ms = (t_end - t0) * 1e3
    gen_s = max((t_end - t_first) if t_first is not None else 0.0, 1e-6)

    prompt_toks = usage.get("prompt_tokens")
    if prompt_toks is None:
        raise RuntimeError("Missing prompt_tokens in SSE usage")
    if type(prompt_toks) is not int or prompt_toks <= 0:
        raise RuntimeError(f"Expected positive prompt_tokens in SSE usage, got {prompt_toks!r}")

    comp_toks = usage.get("completion_tokens")
    if comp_toks is None:
        raise RuntimeError("Missing completion_tokens in SSE usage")
    if type(comp_toks) is not int or (comp_toks < 0 if allow_empty_completion else comp_toks <= 0):
        raise RuntimeError(f"Expected valid completion_tokens in SSE usage, got {comp_toks!r}")

    ctd = usage.get("completion_tokens_details")
    if ctd is not None:
        _require_obj(ctd, "completion_tokens_details")
    has_ctd = isinstance(ctd, dict) and "reasoning_tokens" in ctd
    has_top = "reasoning_tokens" in usage
    if not has_ctd and not has_top:
        raise RuntimeError("Missing reasoning_tokens in SSE usage")
    ctd_rt = ctd["reasoning_tokens"] if has_ctd else None
    top_rt = usage["reasoning_tokens"] if has_top else None
    for val in ([ctd_rt] if has_ctd else []) + ([top_rt] if has_top else []):
        if type(val) is not int or val < 0:
            raise RuntimeError(f"Invalid reasoning_tokens in SSE usage (expected non-negative int, got {val!r})")
    if has_ctd and has_top and ctd_rt != top_rt:
        raise RuntimeError(f"Conflicting reasoning_tokens in SSE usage: {top_rt} vs completion_tokens_details {ctd_rt}")
    reasoning_toks = ctd_rt if has_ctd else top_rt

    if "prompt_tokens_details" not in usage:
        raise RuntimeError("Missing prompt_tokens_details in SSE usage")
    ptd = _require_obj(usage["prompt_tokens_details"], "SSE usage.prompt_tokens_details")
    if "cached_tokens" not in ptd:
        raise RuntimeError("Missing prompt_tokens_details.cached_tokens in SSE usage")
    usage_cached = ptd["cached_tokens"]
    if type(usage_cached) is not int or usage_cached < 0:
        raise RuntimeError(f"Invalid prompt_tokens_details.cached_tokens in SSE usage (expected non-negative int, got {usage_cached!r})")

    if "total_tokens" not in usage:
        raise RuntimeError("Missing total_tokens in SSE usage")
    total_toks = usage["total_tokens"]
    if type(total_toks) is not int or total_toks < 0:
        raise RuntimeError(f"Invalid total_tokens in SSE usage (expected non-negative int, got {total_toks!r})")

    if reasoning_effort == "none" and reasoning_toks != 0:
        raise RuntimeError(f"Emitted reasoning_tokens={reasoning_toks} while reasoning_effort='none'")

    clean_timings: dict = {}
    for k in KNOWN_TIMINGS_FIELDS:
        if k not in timings:
            continue
        v = timings[k]
        if k == "mode":
            if not isinstance(v, str):
                raise RuntimeError(f"Invalid timings.mode (expected str, got {type(v).__name__})")
        elif k in KNOWN_TIMINGS_INT_FIELDS:
            if type(v) is not int or v < 0:
                raise RuntimeError(f"Invalid timings.{k} (expected non-negative int, got {v!r})")
        else:
            if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                raise RuntimeError(f"Invalid timings.{k} (expected finite non-negative number, got {v!r})")
        clean_timings[k] = v

    for req_k in ("prompt_tokens", "cached_prefix_tokens", "completion_tokens"):
        if req_k not in clean_timings:
            raise RuntimeError(f"Missing timings.{req_k} in LAST SSE event")

    if usage_cached > prompt_toks:
        raise RuntimeError(f"SSE cached_tokens ({usage_cached}) exceeds prompt_tokens ({prompt_toks})")
    if prompt_toks != clean_timings["prompt_tokens"]:
        raise RuntimeError(f"SSE usage.prompt_tokens ({prompt_toks}) != timings.prompt_tokens ({clean_timings['prompt_tokens']})")
    if usage_cached != clean_timings["cached_prefix_tokens"]:
        raise RuntimeError(
            f"SSE usage.prompt_tokens_details.cached_tokens ({usage_cached}) != timings.cached_prefix_tokens ({clean_timings['cached_prefix_tokens']})"
        )
    if total_toks != prompt_toks + comp_toks + reasoning_toks:
        raise RuntimeError(
            f"SSE usage.total_tokens ({total_toks}) != prompt_tokens + completion_tokens + reasoning_tokens ({prompt_toks + comp_toks + reasoning_toks})"
        )
    if comp_toks + reasoning_toks > clean_timings["completion_tokens"]:
        raise RuntimeError(
            f"SSE completion_tokens + reasoning_tokens ({comp_toks + reasoning_toks}) > timings.completion_tokens ({clean_timings['completion_tokens']})"
        )
    budget = max_tokens + (0 if max_reasoning_tokens is None else max_reasoning_tokens)
    if clean_timings["completion_tokens"] > budget:
        raise RuntimeError(
            f"SSE timings.completion_tokens ({clean_timings['completion_tokens']}) exceeds budget ({budget})"
        )

    decode_tps = ((comp_toks - 1) / gen_s) if comp_toks > 1 else (comp_toks / max(total_ms * 1e-3, 1e-6))
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "reasoning_tokens": reasoning_toks,
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "decode_tps": round(decode_tps, 2) if decode_tps >= 0.01 else float(f"{decode_tps:.6g}"),
        "finish_reason": finish_reason,
        "timings": clean_timings,
        "_text": "".join(text_parts),
    }


def sse_chat(
    base_url: str,
    model: str,
    messages,
    max_tokens: int,
    extra=None,
    api_key: str | None = None,
    *,
    timeout: float = 300,
    allow_empty_completion: bool = False,
) -> dict:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "stream": True}
    if extra:
        body.update(extra)
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    t0 = time.perf_counter()
    extra_d = extra or {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return read_sse_stream(
            resp,
            max_tokens=max_tokens,
            reasoning_effort=extra_d.get("reasoning_effort"),
            max_reasoning_tokens=extra_d.get("max_reasoning_tokens"),
            allow_empty_completion=allow_empty_completion,
            t0=t0,
        )
