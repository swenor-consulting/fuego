#!/usr/bin/env python3
"""Long-context (1K / 8K / 32K) SSE streaming speed & TTFT sweep for released Fuego Muse setups.

Measures identical single-user streaming requests (max_tokens=256, temperature=0.0, reasoning_effort="none")
at 1024, 8192, and 32768 input tokens (including chat template), separating fresh cold prompts from
follow-ups (where the request can use the prefix cache; hits are measured, not demanded) with 3 repetitions per size.
"""
import argparse
import json
import re
import time
import urllib.request

from sse_reader import detect_model_info, mode_setup, sse_chat as _sse_chat

HEX40 = re.compile(r"^[0-9a-f]{40}\Z")
ZERO_SHA = "0" * 40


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


def detect_model(url: str) -> str:
    return detect_model_info(url)[0]


def sse_chat(
    url: str,
    model: str,
    messages,
    max_tokens: int = 256,
    reasoning_effort: str = "none",
    max_reasoning_tokens: int | None = None,
    allow_empty_completion: bool = False,
):
    extra = {"reasoning_effort": reasoning_effort}
    if max_reasoning_tokens is not None:
        extra["max_reasoning_tokens"] = max_reasoning_tokens
    rec = _sse_chat(
        url,
        model,
        messages,
        max_tokens,
        extra=extra,
        timeout=600,
        allow_empty_completion=allow_empty_completion,
    )
    timings = rec["timings"]
    return {
        "prompt_tokens": rec["prompt_tokens"],
        "cached_prefix_tokens": timings["cached_prefix_tokens"],
        "completion_tokens": rec["completion_tokens"],
        "reasoning_tokens": rec["reasoning_tokens"],
        "ttft_ms": rec["ttft_ms"],
        "decode_tps": rec["decode_tps"],
        "total_ms": rec["total_ms"],
        "finish_reason": rec["finish_reason"],
        "mode": timings.get("mode", ""),
        "_text": rec["_text"],
    }


def build_prompt_for_target(
    url: str,
    model: str,
    target_tokens: int,
    tag: str,
    *,
    expected_setup: str | None = None,
) -> str:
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
    if expected_setup is not None and mode_setup(probe.get("mode")) != expected_setup:
        raise RuntimeError("Calibration timings.mode setup mismatch")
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
    if args.reasoning_effort == "none":
        if args.max_reasoning_tokens is not None:
            raise ValueError("--max-reasoning-tokens must not be set when --reasoning-effort is 'none'")
        max_reasoning_tokens = None
    else:
        if args.max_reasoning_tokens is None or not (1 <= args.max_reasoning_tokens <= 16384):
            raise ValueError("--max-reasoning-tokens (int in 1..16384) is required when --reasoning-effort != 'none'")
        max_reasoning_tokens = args.max_reasoning_tokens

    model, max_seq, supported_efforts = detect_model_info(args.url)
    if args.reasoning_effort not in supported_efforts:
        raise ValueError(f"--reasoning-effort {args.reasoning_effort!r} is not supported by the server")
    # Warmup (unmeasured; may end without visible text)
    _ = sse_chat(
        args.url, model, [{"role": "user", "content": "Say ready in one word."}],
        max_tokens=8, reasoning_effort="none", allow_empty_completion=True,
    )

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
    observed_setups = set()
    first_mode = None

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
            setup_val = mode_setup(mode_val)
            if setup_val is None:
                raise RuntimeError(f"Trial {pid} invalid timings.mode")
            if first_mode is None:
                first_mode = mode_val
            observed_setups.add(setup_val)
            if len(observed_setups) > 1:
                raise RuntimeError("Inconsistent timings.mode across sweep trials")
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
            fsetup_val = mode_setup(fmode_val)
            if fsetup_val is None:
                raise RuntimeError(f"Trial {fpid} invalid timings.mode")
            if first_mode is None:
                first_mode = fmode_val
            observed_setups.add(fsetup_val)
            if len(observed_setups) > 1:
                raise RuntimeError("Inconsistent timings.mode across sweep trials")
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

    if first_mode is not None:
        sweep["mode"] = first_mode
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sweep, f, indent=2)
        f.write("\n")
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
