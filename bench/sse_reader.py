#!/usr/bin/env python3
"""Strict shared SSE chat-completion reader for Fuego benchmark scripts.

stream = any number of TEXT events, then exactly one LAST event, then exactly one "data: [DONE]" event, then nothing.
event = one "data:" line (removing at most one leading ASCII space) and one empty line behind it, with ":" comment lines (each followed by one empty line) allowed before and between events.
Every JSON object has a closed set of keys (any missing or unknown key stops):
TEXT = {id (non-empty str, equal in all events), object ("chat.completion.chunk"), model (requested model), choices ([choice])}.
LAST = {id, object, model, choices ([choice]), usage, timings}.
choice = {index (0), delta, finish_reason} (finish_reason is null in TEXT and "stop" or "length" in LAST).
delta = exactly one of content or reasoning_content (str) in TEXT, and {} in LAST.
usage = {prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details ({cached_tokens}), completion_tokens_details ({reasoning_tokens})}.
timings = the exact 13 fields of struct Timings (validated types, mode matching [a-z0-9-]{1,40} with setup tp<N> or ds1214-tp<N>-<topo>, non-negative values).
If our server gets a new field one day, the reader changes in the same PR.
Every line must be strict UTF-8 ending in LF or CRLF only (no unterminated lines, CR-only streams, or bare CR anywhere).
Every JSON object must have no repeated keys at any depth and finite numbers only (no NaN, Infinity, or 1e309).
Token counts come only as exact ints from usage with no fallback to timings, and LAST requires exact whole-number usage/timings consistency (usage.prompt_tokens == timings.prompt_tokens, usage.prompt_tokens_details.cached_tokens == timings.cached_prefix_tokens <= prompt_tokens, usage.total_tokens == prompt_tokens + completion_tokens + reasoning_tokens, completion_tokens + reasoning_tokens == timings.completion_tokens for ds1214-tp<N>-<topo>-... and <= timings.completion_tokens for tp<N>-... (any other timings.mode stops), with timings.completion_tokens <= max_tokens + max_reasoning_tokens (0 if not sent)).
Measured requests require visible content except sampled cuts and short answers (unmeasured warm-up, reset, and calibration may end empty), reasoning_effort "none" forbids reasoning_content in delta and non-zero reasoning_tokens, and refusal errors (including HTTPError and http.client.HTTPException in the shared HTTP wrapper) never echo server text, keys, or values.
"""
from contextlib import contextmanager
import http.client
import json
import math
import re
import time
import urllib.error
import urllib.request

TIMINGS_MODE_RE = re.compile(r"^[a-z0-9-]{1,40}\Z")
TIMINGS_MODE_DEEP_RE = re.compile(r"^(ds1214-tp[1-9][0-9]*-[a-z0-9]+)-[a-z0-9-]+\Z")
TIMINGS_MODE_MUSE_RE = re.compile(r"^(tp[1-9][0-9]*)-[a-z0-9-]+\Z")
_SETUP_MUSE_RE = re.compile(r"^muse([1-9][0-9]*)\Z")
_SETUP_DEEP_RE = re.compile(r"^deep([1-9][0-9]*)-([a-z0-9]+)\Z")


def mode_setup(mode: object) -> str | None:
    """Return the setup prefix of timings.mode ('tp<N>' or 'ds1214-tp<N>-<topo>'), else None."""
    if type(mode) is not str or not TIMINGS_MODE_RE.match(mode):
        return None
    m = TIMINGS_MODE_MUSE_RE.match(mode)
    if m:
        return m.group(1)
    m = TIMINGS_MODE_DEEP_RE.match(mode)
    if m:
        return m.group(1)
    return None


def expected_mode_setup(setup: object, topology: object = None) -> str | None:
    """Map CLI/registry (setup, topology) to expected mode_setup() prefix, else None."""
    if type(setup) is not str:
        return None
    if topology is not None and (type(topology) is not str or not topology):
        return None
    m = _SETUP_MUSE_RE.match(setup)
    if m:
        sparks = int(m.group(1))
        if topology is not None:
            if sparks == 1 and topology != "local":
                return None
            if sparks > 1 and topology not in ("switch", "ring"):
                return None
        return f"tp{sparks}"
    m = _SETUP_DEEP_RE.match(setup)
    if m:
        sparks = int(m.group(1))
        topo = m.group(2)
        if topology is not None and topology != topo:
            return None
        return f"ds1214-tp{sparks}-{topo}"
    return None


def timings_mode_family(mode: object) -> str | None:
    """Return 'deep' for ds1214-tp<N>-<topo>-... modes, 'muse' for tp<N>-... modes, else None."""
    setup = mode_setup(mode)
    if setup is None:
        return None
    return "deep" if setup.startswith("ds1214-") else "muse"


class HttpStatusError(RuntimeError):
    """HTTP error carrying only the status code (no server reason text or body)."""

    def __init__(self, code: int, ctx: str = ""):
        self.code = int(code)
        super().__init__(f"{ctx}: HTTP {self.code}" if ctx else f"HTTP {self.code}")


@contextmanager
def http_open(req, *, timeout: float, ctx: str):
    """Shared HTTP wrapper: turns HTTPError and http.client.HTTPException into fixed messages without server text."""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            yield resp
    except urllib.error.HTTPError as exc:
        raise HttpStatusError(exc.code, ctx) from None
    except http.client.HTTPException:
        raise RuntimeError(f"{ctx}: HTTP protocol error") from None

EVENT_TEXT_KEYS = frozenset({"id", "object", "model", "choices"})
EVENT_LAST_KEYS = frozenset({"id", "object", "model", "choices", "usage", "timings"})
CHOICE_KEYS = frozenset({"index", "delta", "finish_reason"})
RAW_CHOICE_KEYS = frozenset({"index", "text", "finish_reason"})
TEXT_DELTA_KEYS = frozenset({"content", "reasoning_content"})
USAGE_KEYS = frozenset({
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_tokens_details",
    "completion_tokens_details",
})
PROMPT_TOKENS_DETAILS_KEYS = frozenset({"cached_tokens"})
COMPLETION_TOKENS_DETAILS_KEYS = frozenset({"reasoning_tokens"})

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
TIMINGS_KEYS = frozenset(KNOWN_TIMINGS_FIELDS)


def _reject_json_constant(_constant: str):
    raise json.JSONDecodeError("Non-standard JSON constant", "", 0)


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise json.JSONDecodeError("Non-finite float", "", 0)
    return val


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for key, val in pairs:
        if key in out:
            raise json.JSONDecodeError("Duplicate JSON key", "", 0)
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


def strict_json_error_kind(exc: json.JSONDecodeError) -> str:
    """Return a fixed error label without echoing any server text, key, or value."""
    msg = exc.msg if isinstance(exc.msg, str) else ""
    if msg.startswith("Duplicate JSON key"):
        return "duplicate JSON key"
    if msg.startswith("Non-standard JSON constant"):
        return "non-standard JSON constant"
    if msg.startswith("Non-finite float"):
        return "non-finite float"
    return "malformed JSON"


def _require_closed_dict(val, required: frozenset[str], label: str, ctx: str) -> dict:
    if type(val) is not dict:
        raise RuntimeError(f"{ctx}: {label} must be dict, got {type(val).__name__}")
    missing = sorted(required - val.keys())
    if missing:
        raise RuntimeError(f"{ctx}: {label} missing required field {missing[0]}")
    if len(val) != len(required):
        raise RuntimeError(f"{ctx}: {label} has unknown key")
    return val


def validate_usage_and_timings(
    usage,
    timings,
    *,
    max_tokens: int,
    reasoning_effort: str | None = None,
    max_reasoning_tokens: int | None = None,
    allow_empty_completion: bool = False,
    ctx: str = "LAST",
) -> tuple[int, int, int, dict]:
    """Validate closed-key usage and timings objects and cross-check every token count."""
    u = _require_closed_dict(usage, USAGE_KEYS, "usage", ctx)

    prompt_toks = u["prompt_tokens"]
    if type(prompt_toks) is not int or prompt_toks <= 0:
        raise RuntimeError(f"{ctx}: usage.prompt_tokens must be positive int, got {type(prompt_toks).__name__}")

    comp_toks = u["completion_tokens"]
    if type(comp_toks) is not int or (comp_toks < 0 if allow_empty_completion else comp_toks <= 0):
        raise RuntimeError(f"{ctx}: usage.completion_tokens out of range or wrong type, got {type(comp_toks).__name__}")

    total_toks = u["total_tokens"]
    if type(total_toks) is not int or total_toks < 0:
        raise RuntimeError(f"{ctx}: usage.total_tokens must be non-negative int, got {type(total_toks).__name__}")

    ptd = _require_closed_dict(u["prompt_tokens_details"], PROMPT_TOKENS_DETAILS_KEYS, "usage.prompt_tokens_details", ctx)
    usage_cached = ptd["cached_tokens"]
    if type(usage_cached) is not int or usage_cached < 0:
        raise RuntimeError(
            f"{ctx}: usage.prompt_tokens_details.cached_tokens must be non-negative int, got {type(usage_cached).__name__}"
        )

    ctd = _require_closed_dict(
        u["completion_tokens_details"], COMPLETION_TOKENS_DETAILS_KEYS, "usage.completion_tokens_details", ctx
    )
    reasoning_toks = ctd["reasoning_tokens"]
    if type(reasoning_toks) is not int or reasoning_toks < 0:
        raise RuntimeError(
            f"{ctx}: usage.completion_tokens_details.reasoning_tokens must be non-negative int, got {type(reasoning_toks).__name__}"
        )

    if reasoning_effort == "none" and reasoning_toks != 0:
        raise RuntimeError(f"{ctx}: usage.completion_tokens_details.reasoning_tokens must be 0 when reasoning_effort is none")

    t = _require_closed_dict(timings, TIMINGS_KEYS, "timings", ctx)
    for k in KNOWN_TIMINGS_FIELDS:
        v = t[k]
        if k == "mode":
            if type(v) is not str or not TIMINGS_MODE_RE.match(v):
                raise RuntimeError(f"{ctx}: timings.mode must match [a-z0-9-]{{1,40}}, got {type(v).__name__}")
        elif k in KNOWN_TIMINGS_INT_FIELDS:
            if type(v) is not int or v < 0:
                raise RuntimeError(f"{ctx}: timings.{k} must be non-negative int, got {type(v).__name__}")
        else:
            if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                raise RuntimeError(f"{ctx}: timings.{k} must be finite non-negative number, got {type(v).__name__}")

    if usage_cached > prompt_toks:
        raise RuntimeError(f"{ctx}: usage.prompt_tokens_details.cached_tokens exceeds usage.prompt_tokens")
    if prompt_toks != t["prompt_tokens"]:
        raise RuntimeError(f"{ctx}: usage.prompt_tokens disagrees with timings.prompt_tokens")
    if usage_cached != t["cached_prefix_tokens"]:
        raise RuntimeError(f"{ctx}: usage.prompt_tokens_details.cached_tokens disagrees with timings.cached_prefix_tokens")
    if total_toks != prompt_toks + comp_toks + reasoning_toks:
        raise RuntimeError(
            f"{ctx}: usage.total_tokens disagrees with prompt_tokens + completion_tokens + reasoning_tokens"
        )
    family = timings_mode_family(t["mode"])
    if family is None:
        raise RuntimeError(f"{ctx}: timings.mode has unknown family")
    if family == "deep":
        if comp_toks + reasoning_toks != t["completion_tokens"]:
            raise RuntimeError(
                f"{ctx}: usage completion_tokens + reasoning_tokens disagrees with timings.completion_tokens"
            )
    elif comp_toks + reasoning_toks > t["completion_tokens"]:
        raise RuntimeError(f"{ctx}: usage completion_tokens + reasoning_tokens exceeds timings.completion_tokens")
    budget = max_tokens + (0 if max_reasoning_tokens is None else max_reasoning_tokens)
    if t["completion_tokens"] > budget:
        raise RuntimeError(f"{ctx}: timings.completion_tokens exceeds token budget")

    return prompt_toks, comp_toks, reasoning_toks, dict(t)


def detect_model_info(
    base_url: str,
    requested_model: str | None = None,
    api_key: str | None = None,
) -> tuple[str, int, list[str]]:
    """Query /v1/models and return (model_id, max_model_len, supported_reasoning_efforts)."""
    hdrs = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    mreq = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models", headers=hdrs)
    with http_open(mreq, timeout=15, ctx="/v1/models") as r:
        raw = r.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise RuntimeError("/v1/models: invalid UTF-8") from None
    err_kind = None
    try:
        mdata = loads_strict_json(text)
    except json.JSONDecodeError as exc:
        err_kind = strict_json_error_kind(exc)
    if err_kind is not None:
        raise RuntimeError(f"/v1/models: {err_kind}") from None
    if type(mdata) is not dict:
        raise RuntimeError(f"/v1/models: expected dict, got {type(mdata).__name__}")
    entries = mdata.get("data")
    if type(entries) is not list or not entries:
        raise RuntimeError(f"/v1/models: data must be non-empty list, got {type(entries).__name__}")
    entry = None
    if requested_model:
        for item in entries:
            if type(item) is dict and item.get("id") == requested_model:
                entry = item
                break
        if entry is None:
            raise RuntimeError("/v1/models: requested model not found")
    else:
        entry = entries[0]
    if type(entry) is not dict:
        raise RuntimeError(f"/v1/models: data entry must be dict, got {type(entry).__name__}")
    model = entry.get("id")
    if type(model) is not str or not model:
        raise RuntimeError(f"/v1/models: data.id must be non-empty str, got {type(model).__name__}")
    max_seq = entry.get("max_model_len")
    if type(max_seq) is not int or max_seq <= 0:
        raise RuntimeError(f"/v1/models: data.max_model_len must be positive int, got {type(max_seq).__name__}")
    efforts = entry.get("supported_reasoning_efforts")
    if type(efforts) is not list or not efforts or not all(type(e) is str and e for e in efforts):
        raise RuntimeError(
            f"/v1/models: data.supported_reasoning_efforts must be non-empty list of non-empty str, got {type(efforts).__name__}"
        )
    return model, max_seq, list(efforts)


def read_sse_stream(
    raw_lines,
    *,
    model: str,
    max_tokens: int,
    reasoning_effort: str | None = None,
    max_reasoning_tokens: int | None = None,
    allow_empty_completion: bool = False,
    sampled_trial: bool = False,
    t0: float | None = None,
    raw_completion: bool = False,
    include_interval: bool = False,
) -> dict:
    """Read the chat protocol above, or opt into raw text completion events with the same SSE envelope."""
    if type(model) is not str or not model:
        raise ValueError("model must be a non-empty str")
    if t0 is None:
        t0 = time.perf_counter()
    t_first = t_end = None
    text_parts: list[str] = []
    usage = timings = finish_reason = None
    stream_id: str | None = None
    last_ev_no = 0
    phase = "text"  # "text" -> "last" -> "done"
    need_blank: str | None = None
    line_no = 0
    ev_no = 0
    expected_object = "text_completion" if raw_completion else "chat.completion.chunk"

    for raw in raw_lines:
        line_no += 1
        if not isinstance(raw, (bytes, bytearray)):
            raise RuntimeError(f"line {line_no}: expected bytes in SSE stream, got {type(raw).__name__}")
        try:
            text = bytes(raw).decode("utf-8")
        except UnicodeDecodeError:
            raise RuntimeError(f"line {line_no}: invalid UTF-8 in SSE stream") from None
        if text.endswith("\r\n"):
            line = text[:-2]
        elif text.endswith("\n"):
            line = text[:-1]
        else:
            if "\r" in text:
                raise RuntimeError(f"line {line_no}: bare CR in SSE line")
            raise RuntimeError(f"line {line_no}: unterminated SSE line (missing LF or CRLF)")
        if "\r" in line:
            raise RuntimeError(f"line {line_no}: bare CR in SSE line")
        if "\n" in line:
            raise RuntimeError(f"line {line_no}: embedded LF in SSE line")

        if need_blank is not None:
            if line != "":
                raise RuntimeError(f"line {line_no}: expected empty line after SSE {need_blank} line")
            need_blank = None
            continue
        if phase == "done":
            raise RuntimeError(f"line {line_no}: unexpected SSE line after [DONE]")
        if line.startswith(":"):
            need_blank = "comment"
            continue
        if line == "":
            raise RuntimeError(f"line {line_no}: unexpected empty line in SSE stream")
        if not line.startswith("data:"):
            raise RuntimeError(f"line {line_no}: unexpected SSE line")

        ev_no += 1
        payload = line[6:] if line.startswith("data: ") else line[5:]
        need_blank = "data"
        if phase == "last":
            if payload != "[DONE]":
                raise RuntimeError(f"event {ev_no}: expected [DONE] after LAST SSE event")
            phase = "done"
            t_end = time.perf_counter()
            continue
        if payload == "[DONE]":
            raise RuntimeError(f"event {ev_no}: missing LAST event before [DONE]")

        err_kind = None
        try:
            obj = loads_strict_json(payload)
        except json.JSONDecodeError as exc:
            err_kind = strict_json_error_kind(exc)
        if err_kind is not None:
            raise RuntimeError(f"event {ev_no}: {err_kind} in SSE data line") from None

        ev_ctx = f"event {ev_no}"
        if type(obj) is not dict:
            raise RuntimeError(f"{ev_ctx}: event must be dict, got {type(obj).__name__}")
        if not obj.keys() <= EVENT_LAST_KEYS:
            raise RuntimeError(f"{ev_ctx}: event has unknown key")
        missing = sorted(EVENT_TEXT_KEYS - obj.keys())
        if missing:
            raise RuntimeError(f"{ev_ctx}: event missing required field {missing[0]}")

        ev_id = obj["id"]
        if type(ev_id) is not str or not ev_id:
            raise RuntimeError(f"{ev_ctx}: event.id must be non-empty str, got {type(ev_id).__name__}")
        if stream_id is None:
            stream_id = ev_id
        elif ev_id != stream_id:
            raise RuntimeError(f"{ev_ctx}: event.id mismatch")
        ev_object = obj["object"]
        if type(ev_object) is not str or ev_object != expected_object:
            raise RuntimeError(f"{ev_ctx}: event.object must be {expected_object!r}, got {type(ev_object).__name__}")
        ev_model = obj["model"]
        if type(ev_model) is not str or ev_model != model:
            raise RuntimeError(f"{ev_ctx}: event.model mismatch, got {type(ev_model).__name__}")

        choices = obj["choices"]
        if type(choices) is not list or len(choices) != 1:
            raise RuntimeError(f"{ev_ctx}: event.choices must be list of length 1, got {type(choices).__name__}")
        ch = _require_closed_dict(choices[0], RAW_CHOICE_KEYS if raw_completion else CHOICE_KEYS, "choice", ev_ctx)
        idx = ch["index"]
        if type(idx) is not int or idx != 0:
            raise RuntimeError(f"{ev_ctx}: choice.index must be 0, got {type(idx).__name__}")
        if raw_completion:
            val = ch["text"]
            if type(val) is not str:
                raise RuntimeError(f"{ev_ctx}: choice.text must be str, got {type(val).__name__}")
        else:
            delta = ch["delta"]
            if type(delta) is not dict:
                raise RuntimeError(f"{ev_ctx}: choice.delta must be dict, got {type(delta).__name__}")
        fr = ch["finish_reason"]

        if fr is None:
            for key in ("usage", "timings"):
                if key in obj:
                    raise RuntimeError(f"{ev_ctx}: unexpected {key} in TEXT event")
            if raw_completion:
                # Raw SSE can emit an empty delta for controls or a replacement for partial UTF-8.
                if not val or "\ufffd" in val:
                    raise RuntimeError(f"{ev_ctx}: token without visible text: control token or incomplete character")
            else:
                if not delta:
                    raise RuntimeError(f"{ev_ctx}: TEXT choice.delta must not be empty")
                if not delta.keys() <= TEXT_DELTA_KEYS:
                    raise RuntimeError(f"{ev_ctx}: TEXT choice.delta has unknown key")
                if len(delta) != 1:
                    raise RuntimeError(f"{ev_ctx}: TEXT choice.delta must have exactly one of content or reasoning_content")
                field = next(iter(delta))
                if reasoning_effort == "none" and field == "reasoning_content":
                    raise RuntimeError(f"{ev_ctx}: unexpected reasoning_content in choice.delta while reasoning_effort is none")
                val = delta[field]
                if type(val) is not str:
                    raise RuntimeError(f"{ev_ctx}: choice.delta.{field} must be str, got {type(val).__name__}")
                if field == "reasoning_content":
                    continue
            if val:
                if t_first is None:
                    t_first = time.perf_counter()
                text_parts.append(val)
        elif type(fr) is str and fr in ("stop", "length"):
            _require_closed_dict(obj, EVENT_LAST_KEYS, "LAST event", ev_ctx)
            if raw_completion:
                if val:
                    raise RuntimeError(f"{ev_ctx}: LAST choice.text must be empty")
            elif delta:
                raise RuntimeError(f"{ev_ctx}: LAST choice.delta must be empty")
            usage = obj["usage"]
            if type(usage) is not dict:
                raise RuntimeError(f"{ev_ctx}: usage must be dict, got {type(usage).__name__}")
            timings = obj["timings"]
            if type(timings) is not dict:
                raise RuntimeError(f"{ev_ctx}: timings must be dict, got {type(timings).__name__}")
            finish_reason = fr
            last_ev_no = ev_no
            phase = "last"
        else:
            raise RuntimeError(f"{ev_ctx}: choice.finish_reason invalid, got {type(fr).__name__}")

    if need_blank is not None:
        raise RuntimeError(f"line {line_no}: unterminated SSE {need_blank} (missing trailing empty line)")
    if phase != "done":
        raise RuntimeError(f"event {ev_no}: SSE stream ended prematurely without [DONE]")
    if t_first is None and not (allow_empty_completion or sampled_trial):
        raise RuntimeError(f"event {last_ev_no}: no visible content tokens received in SSE stream")

    prompt_toks, comp_toks, reasoning_toks, valid_timings = validate_usage_and_timings(
        usage,
        timings,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        max_reasoning_tokens=max_reasoning_tokens,
        allow_empty_completion=allow_empty_completion or sampled_trial,
        ctx=f"event {last_ev_no}",
    )
    if raw_completion:
        if reasoning_toks != 0 or comp_toks != valid_timings["completion_tokens"]:
            raise RuntimeError(f"event {last_ev_no}: raw completion usage must count all generated tokens and no reasoning")
        if last_ev_no - 1 != valid_timings["completion_tokens"]:
            raise RuntimeError(f"event {last_ev_no}: raw TEXT event count does not match generated tokens")

    ttft_ms = ((t_first - t0) * 1e3) if t_first is not None else ((t_end - t0) * 1e3)
    total_ms = (t_end - t0) * 1e3
    gen_s = max((t_end - t_first) if t_first is not None else 0.0, 1e-6)
    decode_tps = ((comp_toks - 1) / gen_s) if comp_toks > 1 else (comp_toks / max(total_ms * 1e-3, 1e-6))
    if sampled_trial and (t_first is None) != (comp_toks == 0):
        raise RuntimeError(f"event {last_ev_no}: visible content disagrees with usage.completion_tokens")
    result = {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "reasoning_tokens": reasoning_toks,
        "ttft_ms": None if sampled_trial and t_first is None else round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "decode_tps": (
            None if sampled_trial and comp_toks <= 1
            else round(decode_tps, 2) if decode_tps >= 0.01 else float(f"{decode_tps:.6g}")
        ),
        "finish_reason": finish_reason,
        "timings": valid_timings,
        "_text": "".join(text_parts),
    }
    if include_interval:
        result["interval"] = (t_first if t_first is not None else t_end, t_end)
    return result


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
    sampled_trial: bool = False,
    include_interval: bool = False,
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
    with http_open(req, timeout=timeout, ctx="/v1/chat/completions") as resp:
        return read_sse_stream(
            resp,
            model=model,
            max_tokens=max_tokens,
            reasoning_effort=extra_d.get("reasoning_effort"),
            max_reasoning_tokens=extra_d.get("max_reasoning_tokens"),
            allow_empty_completion=allow_empty_completion,
            sampled_trial=sampled_trial,
            t0=t0,
            include_interval=include_interval,
        )
