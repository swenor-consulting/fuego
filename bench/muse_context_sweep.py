#!/usr/bin/env python3
"""Long-context (1K / 8K / 32K) SSE streaming speed & TTFT sweep for released Fuego Muse setups.

Measures identical single-user streaming requests (max_tokens=256, temperature=0.0, reasoning_effort="none")
at 1024, 8192, and 32768 input tokens (including chat template), separating fresh cold prompts from
prefix-cached follow-ups with 3 repetitions per size.
"""
import argparse
import json
import re
import time
import urllib.request

HEX40 = re.compile(r"^[0-9a-f]{40}\Z")
ZERO_SHA = "0" * 40
VALID_EFFORTS = {"none", "low", "medium", "high", "xhigh", "enabled"}
MUSE_EFFORTS = {"none", "low", "medium", "high", "xhigh"}
DEEP_EFFORTS = {"none", "enabled"}


BASE_PARA = (
    "Paragraph {i}: Distributed inference on unified-memory Blackwell nodes balances memory bandwidth, "
    "NVFP4 weight compression, sliding-window attention rings, and dual-rail RoCEv2 collectives so "
    "long-context coding assistants sustain predictable first-token latency and steady streaming decode "
    "across multi-thousand-token repositories without losing greedy determinism.\n"
)

TASK_SUFFIX = (
    "\nUsing only the architectural themes above, write a clean Python module with a class "
    "`ClusterMonitor` that tracks node latency, computes p50/p95/p99 summaries, and includes a short "
    "usage example."
)

FOLLOWUP_Q = (
    "Extend `ClusterMonitor` with a `to_markdown_table()` method that formats the latency summary "
    "and adds an alert column when p99 exceeds a configurable threshold."
)


def detect_model_info(url: str) -> tuple[str, int]:
    with urllib.request.urlopen(f"{url.rstrip('/')}/v1/models", timeout=15) as r:
        data = json.loads(r.read().decode("utf-8"))
    entries = data.get("data")
    if not isinstance(entries, list) or not entries or not isinstance(entries[0], dict):
        raise RuntimeError("/v1/models returned empty data")
    entry = entries[0]
    model = entry.get("id")
    if not isinstance(model, str) or not model:
        raise RuntimeError("/v1/models entry missing model id")
    max_seq = entry.get("max_model_len")
    if type(max_seq) is not int or max_seq <= 0:
        raise RuntimeError(f"/v1/models entry for {model!r} missing valid max_model_len (got {max_seq!r})")
    return model, max_seq


def detect_model(url: str) -> str:
    return detect_model_info(url)[0]


def _reject_json_constant(constant: str):
    raise json.JSONDecodeError(f"Non-standard JSON constant {constant!r}", constant, 0)


def sse_chat(
    url: str,
    model: str,
    messages,
    max_tokens: int = 256,
    reasoning_effort: str = "none",
    max_reasoning_tokens: int | None = None,
    allow_empty_completion: bool = False,
):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "reasoning_effort": reasoning_effort,
    }
    if max_reasoning_tokens is not None:
        body["max_reasoning_tokens"] = max_reasoning_tokens
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    text_parts = []
    usage = {}
    timings = {}
    finish_reason = None
    saw_done = False
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                saw_done = True
                break
            try:
                obj = json.loads(payload, parse_constant=_reject_json_constant)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Malformed JSON in SSE data line: {exc}") from exc
            if not isinstance(obj, dict):
                raise RuntimeError(f"Expected JSON object in SSE data line, got {type(obj).__name__}")
            if obj.get("usage") is not None:
                if not isinstance(obj["usage"], dict):
                    raise RuntimeError(f"Expected JSON object for SSE usage, got {type(obj['usage']).__name__}")
                if obj["usage"]:
                    usage = obj["usage"]
            if obj.get("timings") is not None:
                if not isinstance(obj["timings"], dict):
                    raise RuntimeError(f"Expected JSON object for SSE timings, got {type(obj['timings']).__name__}")
                if obj["timings"]:
                    timings = obj["timings"]
            ch = obj.get("choices") or []
            if ch:
                if ch[0].get("finish_reason") is not None:
                    finish_reason = ch[0]["finish_reason"]
                delta = ch[0].get("delta") or {}
                if reasoning_effort == "none" and delta.get("reasoning_content"):
                    raise RuntimeError("Unexpected reasoning_content emitted while reasoning_effort='none'")
                content = delta.get("content") or ""
                if content:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    text_parts.append(content)
    t_end = time.perf_counter()
    if not saw_done:
        raise RuntimeError("SSE stream ended prematurely without [DONE]")
    if t_first is None and not allow_empty_completion:
        raise RuntimeError("No visible content tokens received in SSE stream")
    ttft_ms = ((t_first - t0) * 1e3) if t_first is not None else ((t_end - t0) * 1e3)
    total_ms = (t_end - t0) * 1e3
    gen_s = max((t_end - t_first) if t_first is not None else 0.0, 1e-6)
    if "completion_tokens" not in usage or usage["completion_tokens"] is None:
        raise RuntimeError("Missing completion_tokens in SSE usage")
    raw_comp = usage["completion_tokens"]
    if type(raw_comp) is not int or (raw_comp < 0 if allow_empty_completion else raw_comp <= 0):
        raise RuntimeError(f"Expected valid completion_tokens in SSE usage, got {raw_comp!r}")
    comp_toks = raw_comp
    if "prompt_tokens" not in usage or usage["prompt_tokens"] is None:
        raise RuntimeError("Missing prompt_tokens in SSE usage")
    raw_prompt = usage["prompt_tokens"]
    if type(raw_prompt) is not int or raw_prompt <= 0:
        raise RuntimeError(f"Expected positive prompt_tokens in SSE usage, got {raw_prompt!r}")
    prompt_toks = raw_prompt
    if "cached_prefix_tokens" not in timings:
        raise RuntimeError("Missing cached_prefix_tokens in timings")
    raw_cached = timings["cached_prefix_tokens"]
    if type(raw_cached) is not int or raw_cached < 0:
        raise RuntimeError(f"Invalid cached_prefix_tokens in timings (expected non-negative int, got {raw_cached!r})")
    cached_toks = raw_cached
    ctd = usage.get("completion_tokens_details")
    if ctd is not None and not isinstance(ctd, dict):
        raise RuntimeError(f"Expected JSON object for completion_tokens_details, got {type(ctd).__name__}")
    if isinstance(ctd, dict) and "reasoning_tokens" in ctd:
        raw_rt = ctd["reasoning_tokens"]
    elif "reasoning_tokens" in usage:
        raw_rt = usage["reasoning_tokens"]
    else:
        raise RuntimeError("Missing reasoning_tokens in SSE usage")
    if type(raw_rt) is not int or raw_rt < 0:
        raise RuntimeError(f"Invalid reasoning_tokens in SSE usage (expected non-negative int, got {raw_rt!r})")
    reasoning_toks = raw_rt
    if reasoning_effort == "none" and reasoning_toks != 0:
        raise RuntimeError(f"Emitted reasoning_tokens={reasoning_toks} while reasoning_effort='none'")
    if max_reasoning_tokens is not None and comp_toks + reasoning_toks > max_tokens + max_reasoning_tokens:
        raise RuntimeError(f"Token total ({comp_toks} + {reasoning_toks}) exceeds {max_tokens + max_reasoning_tokens}")
    decode_tps = ((comp_toks - 1) / gen_s) if comp_toks > 1 else (comp_toks / max(total_ms * 1e-3, 1e-6))
    if not isinstance(finish_reason, str) or not finish_reason:
        raise RuntimeError("Missing finish_reason in SSE stream")
    if finish_reason not in ("stop", "length"):
        raise RuntimeError(f"Invalid finish_reason in SSE stream: {finish_reason!r}")
    decode_tps_rounded = round(decode_tps, 2) if decode_tps >= 0.01 else float(f"{decode_tps:.6g}")
    rec = {
        "prompt_tokens": prompt_toks,
        "cached_prefix_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "reasoning_tokens": reasoning_toks,
        "ttft_ms": round(ttft_ms, 2),
        "decode_tps": decode_tps_rounded,
        "total_ms": round(total_ms, 2),
        "finish_reason": finish_reason,
        "mode": timings.get("mode", ""),
        "_text": "".join(text_parts),
    }
    return rec


def build_prompt_for_target(url: str, model: str, target_tokens: int, tag: str) -> str:
    # Fast 2-step calibration using max_tokens=1 and reasoning_effort="none" so actual prompt_tokens lands within +/-20 tokens of target!
    n_paras = max(1, (target_tokens - 110) // 62)
    def make_txt(np_):
        body = "".join(BASE_PARA.format(i=k) for k in range(np_))
        return f"[{tag}]\n{body}{TASK_SUFFIX}"
    txt = make_txt(n_paras)
    probe = sse_chat(
        url, model, [{"role": "user", "content": txt}],
        max_tokens=1, reasoning_effort="none", allow_empty_completion=True,
    )
    pt = probe["prompt_tokens"]
    if pt > 0 and abs(pt - target_tokens) > 25:
        toks_per_para = max((pt - 110) / max(n_paras, 1), 20.0)
        n_paras = max(1, int(round((target_tokens - 110) / toks_per_para)))
        txt = make_txt(n_paras)
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--setup", required=True)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--engine-revision", required=True)
    ap.add_argument("--sizes", default="1024,8192,32768")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--max-reasoning-tokens", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not HEX40.match(args.engine_revision) or args.engine_revision == ZERO_SHA:
        raise ValueError(f"--engine-revision must be a non-zero 40-char lowercase git SHA, got {args.engine_revision!r}")
    allowed_eff = MUSE_EFFORTS if args.setup.startswith("muse") else (DEEP_EFFORTS if args.setup.startswith("deep") else VALID_EFFORTS)
    if args.reasoning_effort not in allowed_eff:
        raise ValueError(f"--reasoning-effort must be one of {sorted(allowed_eff)} for setup {args.setup!r}, got {args.reasoning_effort!r}")
    if args.reasoning_effort == "none":
        if args.max_reasoning_tokens is not None:
            raise ValueError("--max-reasoning-tokens must not be set when --reasoning-effort is 'none'")
        max_reasoning_tokens = None
    else:
        if args.max_reasoning_tokens is None or not (1 <= args.max_reasoning_tokens <= 16384):
            raise ValueError("--max-reasoning-tokens (int in 1..16384) is required when --reasoning-effort != 'none'")
        max_reasoning_tokens = args.max_reasoning_tokens

    model, max_seq = detect_model_info(args.url)
    # Warmup
    _ = sse_chat(args.url, model, [{"role": "user", "content": "Say ready in one word."}], max_tokens=8, reasoning_effort="none")

    sweep = {
        "setup": args.setup,
        "topology": args.topology,
        "model": model,
        "engine_revision": args.engine_revision,
        "max_seq": max_seq,
        "output_budget": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "sizes": {},
    }
    if max_reasoning_tokens is not None:
        sweep["max_reasoning_tokens"] = max_reasoning_tokens
    observed_modes = set()

    for sz_str in [s.strip() for s in args.sizes.split(",") if s.strip()]:
        sz = int(sz_str)
        fresh_trials = []
        followup_trials = []
        # Calibrate paragraph count once per size
        cal_txt = build_prompt_for_target(args.url, model, sz, f"CAL_{sz}_{int(time.time())}")
        # Strip the calibration tag line so each trial gets its own unique cold prefix
        cal_body = cal_txt.split("\n", 1)[1]
        for rep in range(1, args.reps + 1):
            pid = f"ctx{sz}_fresh_r{rep}"
            cold_prompt = f"[FRESH_TRIAL_{args.setup}_{sz}_R{rep}_{int(time.time())}_{rep*137}]\n{cal_body}"
            # Reset prefix cache with a tiny 6-tok request before each fresh trial
            _ = sse_chat(args.url, model, [{"role": "user", "content": f"Reset {sz} {rep}."}], max_tokens=2, reasoning_effort="none", allow_empty_completion=True)
            res = sse_chat(
                args.url,
                model,
                [{"role": "user", "content": cold_prompt}],
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                max_reasoning_tokens=max_reasoning_tokens,
            )
            mode_val = res.get("mode") or ""
            if not mode_val:
                raise RuntimeError(f"Trial {pid} missing timings.mode")
            observed_modes.add(mode_val)
            if len(observed_modes) > 1:
                raise RuntimeError(f"Inconsistent timings.mode across sweep trials: {sorted(observed_modes)}")
            assistant_txt = res.pop("_text", "")
            rec = {
                "prompt_id": pid,
                "prompt_tokens": res["prompt_tokens"],
                "cached_prefix_tokens": res["cached_prefix_tokens"],
                "completion_tokens": res["completion_tokens"],
                "reasoning_tokens": res["reasoning_tokens"],
                "ttft_ms": res["ttft_ms"],
                "decode_tps": res["decode_tps"],
                "total_ms": res["total_ms"],
                "finish_reason": res["finish_reason"],
            }
            if max_reasoning_tokens is not None and rec["finish_reason"] != "stop":
                raise RuntimeError(
                    f"Trial {pid} ended with finish_reason={rec['finish_reason']!r} (must be 'stop' for thinking runs; budget reached)"
                )
            fresh_trials.append(rec)
            print(
                f"[{args.setup} ctx={sz} fresh r{rep}] ptok={rec['prompt_tokens']} cached={rec['cached_prefix_tokens']} "
                f"ctok={rec['completion_tokens']} rtok={rec.get('reasoning_tokens')} TTFT={rec['ttft_ms']:.1f}ms decode={rec['decode_tps']:.2f} tok/s total={rec['total_ms']:.1f}ms",
                flush=True,
            )

            # Immediate follow-up reusing the exact same prefix!
            fpid = f"ctx{sz}_followup_r{rep}"
            fres = sse_chat(
                args.url,
                model,
                [
                    {"role": "user", "content": cold_prompt},
                    {"role": "assistant", "content": assistant_txt},
                    {"role": "user", "content": FOLLOWUP_Q},
                ],
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                max_reasoning_tokens=max_reasoning_tokens,
            )
            fmode_val = fres.get("mode") or ""
            if not fmode_val:
                raise RuntimeError(f"Trial {fpid} missing timings.mode")
            observed_modes.add(fmode_val)
            if len(observed_modes) > 1:
                raise RuntimeError(f"Inconsistent timings.mode across sweep trials: {sorted(observed_modes)}")
            fres.pop("_text", None)
            frec = {
                "prompt_id": fpid,
                "prompt_tokens": fres["prompt_tokens"],
                "cached_prefix_tokens": fres["cached_prefix_tokens"],
                "completion_tokens": fres["completion_tokens"],
                "reasoning_tokens": fres["reasoning_tokens"],
                "ttft_ms": fres["ttft_ms"],
                "decode_tps": fres["decode_tps"],
                "total_ms": fres["total_ms"],
                "finish_reason": fres["finish_reason"],
            }
            if max_reasoning_tokens is not None and frec["finish_reason"] != "stop":
                raise RuntimeError(
                    f"Trial {fpid} ended with finish_reason={frec['finish_reason']!r} (must be 'stop' for thinking runs; budget reached)"
                )
            followup_trials.append(frec)
            print(
                f"[{args.setup} ctx={sz} fup   r{rep}] ptok={frec['prompt_tokens']} cached={frec['cached_prefix_tokens']} "
                f"ctok={frec['completion_tokens']} rtok={frec.get('reasoning_tokens')} TTFT={frec['ttft_ms']:.1f}ms decode={frec['decode_tps']:.2f} tok/s total={frec['total_ms']:.1f}ms",
                flush=True,
            )

        sweep["sizes"][str(sz)] = {"fresh": fresh_trials, "followup": followup_trials}

    if observed_modes:
        sweep["mode"] = next(iter(observed_modes))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sweep, f, indent=2)
        f.write("\n")
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
