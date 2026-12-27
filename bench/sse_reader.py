#!/usr/bin/env python3
"""Strict shared SSE chat-completion reader for Fuego benchmark scripts.

Accepts only streams matching:
1. Strict UTF-8 (no errors="replace"); LF or CRLF line endings only (CR-only streams
   and bare CR anywhere are refused); only "data:" (removing at most one leading ASCII
   space), empty lines, and ":" comments.
2. Every data line (except [DONE]) is one JSON object with no repeated keys at any depth,
   finite numbers only, and no non-null "error".
3. At most one choice per event (index 0 or absent); non-null finish_reason ("stop" or
   "length") once; usage once in or after that event; timings at most once in or after
   that event (no duplicates, even when equal).
4. No content or reasoning_content after the finish_reason event; then [DONE] once with
   nothing behind it (only SSE event-delimiter blank lines).
5. Whole-number token counts only from usage with no fallback to timings (if both
   usage.reasoning_tokens and completion_tokens_details.reasoning_tokens are present,
   they must be equal).
"""
import json
import math
import time
import urllib.request

VALID_EFFORTS = {"none", "low", "medium", "high", "xhigh", "enabled"}
MUSE_EFFORTS = {"none", "low", "medium", "high", "xhigh"}
DEEP_EFFORTS = {"none", "enabled"}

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


def allowed_efforts_for_model(model: str) -> set[str]:
    low = model.lower()
    if low.startswith("muse"):
        return MUSE_EFFORTS
    if low.startswith("deep"):
        return DEEP_EFFORTS
    return VALID_EFFORTS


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
    saw_finish = saw_done = False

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

        if saw_done:
            if line == "":
                continue
            raise RuntimeError(f"Unexpected SSE line after [DONE]: {line!r}")
        if line == "" or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            raise RuntimeError(f"Unexpected SSE line: {line!r}")

        payload = line[6:] if line.startswith("data: ") else line[5:]
        if payload == "[DONE]":
            saw_done = True
            t_end = time.perf_counter()
            continue

        try:
            obj = loads_strict_json(payload)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Malformed JSON in SSE data line: {exc}") from exc
        if not isinstance(obj, dict):
            raise RuntimeError(f"Expected JSON object in SSE data line, got {type(obj).__name__}")
        if obj.get("error") is not None:
            raise RuntimeError(f"Error object in SSE event: {obj['error']!r}")

        prev_finished = saw_finish
        choices = obj.get("choices")
        if choices is not None:
            if not isinstance(choices, list):
                raise RuntimeError(f"Expected JSON list for SSE choices, got {type(choices).__name__}")
            if len(choices) > 1:
                raise RuntimeError(f"Expected at most one choice per SSE event, got {len(choices)}")
            for ch in choices:
                _require_obj(ch, "SSE choices")
                if "index" in ch and (type(ch["index"]) is not int or ch["index"] != 0):
                    raise RuntimeError(f"Expected SSE choice index 0 or absent, got {ch['index']!r}")
                fr = ch.get("finish_reason")
                if fr is not None:
                    if saw_finish:
                        raise RuntimeError(f"Duplicate finish_reason in SSE stream: {fr!r} after {finish_reason!r}")
                    if not isinstance(fr, str) or fr not in ("stop", "length"):
                        raise RuntimeError(f"Invalid finish_reason in SSE stream: {fr!r}")
                    finish_reason, saw_finish = fr, True
                delta = ch.get("delta")
                if delta is not None:
                    _require_obj(delta, "SSE delta")
                    for field in ("reasoning_content", "content"):
                        val = delta.get(field)
                        if val is not None:
                            if not isinstance(val, str):
                                raise RuntimeError(f"Expected string for SSE {field}, got {type(val).__name__}")
                            if val:
                                if prev_finished:
                                    raise RuntimeError(f"Unexpected {field} after finish_reason in SSE stream")
                                if field == "reasoning_content":
                                    if reasoning_effort == "none":
                                        raise RuntimeError("Unexpected reasoning_content emitted while reasoning_effort='none'")
                                else:
                                    if t_first is None:
                                        t_first = time.perf_counter()
                                    text_parts.append(val)
                prev_finished = saw_finish

        for key in ("usage", "timings"):
            if key in obj and obj[key] is not None:
                val = _require_obj(obj[key], f"SSE {key}")
                if not saw_finish:
                    raise RuntimeError(f"Unexpected {key} before finish_reason in SSE stream")
                if (usage if key == "usage" else timings) is not None:
                    raise RuntimeError(f"Duplicate {key} in SSE stream")
                if key == "usage":
                    usage = val
                else:
                    timings = val

    if not saw_done:
        raise RuntimeError("SSE stream ended prematurely without [DONE]")
    if not saw_finish:
        raise RuntimeError("Missing finish_reason in SSE stream")
    if usage is None:
        raise RuntimeError("Missing usage in SSE stream")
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

    if reasoning_effort == "none" and reasoning_toks != 0:
        raise RuntimeError(f"Emitted reasoning_tokens={reasoning_toks} while reasoning_effort='none'")
    if max_reasoning_tokens is not None and comp_toks + reasoning_toks > max_tokens + max_reasoning_tokens:
        raise RuntimeError(f"Token total ({comp_toks} + {reasoning_toks}) exceeds {max_tokens + max_reasoning_tokens}")

    clean_timings: dict = {}
    if timings is not None:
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
