#!/usr/bin/env python3
"""Long-context (1K / 8K / 32K) SSE streaming speed & TTFT sweep for released Fuego Muse setups.

Measures single-user streaming requests (256 visible-token budget, greedy for Thinking Off,
quality-manifest sampling for Thinking On) at 1024, 8192, and 32768 input tokens, separating fresh cold prompts from
follow-ups (where the request can use the prefix cache; hits are measured, not demanded) with 3 repetitions per size.
"""
import argparse
import re
import time
import urllib.request
from uuid import uuid4

from sse_reader import detect_model_info, mode_setup, sse_chat as _sse_chat
from stage3 import (CONTEXT_SIZES, SAMPLED_TRIAL_FIELDS, TRIAL_FIELDS, add_clock_args,
                    check_cache_salt, check_reasoning_budget, clock_from_args, context_seed, is_short_answer, metric, run_stage,
                    sampled_chat, sampled_metadata, summarize_arm)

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
    *,
    decoding: dict | None = None,
    seed: int | None = None,
    clock=None,
    cache_salt: str | None = None,
):
    extra = {"reasoning_effort": reasoning_effort}
    if cache_salt is not None:
        extra["cache_salt"] = cache_salt
    if max_reasoning_tokens is not None:
        extra["max_reasoning_tokens"] = max_reasoning_tokens
    if decoding is None:
        rec = _sse_chat(url, model, messages, max_tokens, extra=extra, timeout=600,
                        allow_empty_completion=allow_empty_completion)
    else:
        rec = sampled_chat(url, model, messages, max_tokens, extra=extra, decoding=decoding,
                           seed=seed, clock=clock, timeout=600, allow_short_answer=True)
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
        **({k: rec[k] for k in SAMPLED_TRIAL_FIELDS} if decoding is not None else {}),
    }


def trial_record(result, pid):
    return {
        "prompt_id": pid,
        "prompt_tokens": result["prompt_tokens"],
        "cached_prefix_tokens": result["cached_prefix_tokens"],
        **{k: result[k] for k in TRIAL_FIELDS},
        **{k: result[k] for k in SAMPLED_TRIAL_FIELDS if k in result},
    }


def print_trial(setup, size, kind, repeat, row):
    print(
        f"[{setup} ctx={size} {kind} r{repeat}] ptok={row['prompt_tokens']} cached={row['cached_prefix_tokens']} "
        f"ctok={row['completion_tokens']} rtok={row['reasoning_tokens']} TTFT={metric(row['ttft_ms'], '.1f')}ms "
        f"decode={metric(row['decode_tps'], '.2f')} tok/s total={row['total_ms']:.1f}ms"
        + (" | CUT" if row.get("cut") else " | SHORT ANSWER" if "cut" in row and is_short_answer(row) else ""),
        flush=True,
    )


def build_prompt_for_target(
    url: str,
    model: str,
    target_tokens: int,
    tag: str,
    *,
    expected_setup: str | None = None,
    cache_salt: str | None = None,
) -> str:
    # Fast 2-step calibration using max_tokens=1 and reasoning_effort="none" so actual prompt_tokens lands within +/-20 tokens of target!
    n_paras = max(1, (target_tokens - 110) // 62)
    def make_txt(np_):
        body = "".join(BASE_PARA.format(i=k) for k in range(np_))
        return f"[{tag}]\n{body}{TASK_SUFFIX}"
    txt = make_txt(n_paras)
    probe = sse_chat(
        url, model, [{"role": "user", "content": txt}],
        max_tokens=1, reasoning_effort="none", allow_empty_completion=True, cache_salt=cache_salt,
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
    add_clock_args(ap)
    args = ap.parse_args()
    check_reasoning_budget(args)
    sizes = [int(s.strip()) for s in args.sizes.split(",") if s.strip()]
    if args.reasoning_effort != "none" and (
        args.reps != 3 or args.max_tokens != 256 or set(sizes) != set(CONTEXT_SIZES) or len(sizes) != len(CONTEXT_SIZES)
    ):
        ap.error("Thinking On requires all three Stage 3 sizes, three repetitions, and a 256-token output budget")
    run_stage(args, clock_from_args(ap, args), lambda a, clock, sweep: run(a, clock, sweep, sizes), newline=True)


def run(args, clock, sweep, sizes):
    if not HEX40.match(args.engine_revision) or args.engine_revision == ZERO_SHA:
        raise ValueError(f"--engine-revision must be a non-zero 40-char lowercase git SHA, got {args.engine_revision!r}")
    max_reasoning_tokens = args.max_reasoning_tokens

    model, max_seq, supported_efforts = detect_model_info(args.url)
    if args.reasoning_effort not in supported_efforts:
        raise ValueError(f"--reasoning-effort {args.reasoning_effort!r} is not supported by the server")

    sampling = sampled_metadata(args.reasoning_effort)

    def trial(messages, size, followup, repeat):
        sampling_kwargs = {
            "decoding": sampling["decoding"], "seed": context_seed(size, followup, repeat),
            "clock": clock, "cache_salt": f"{namespace}:{context_seed(size, False, repeat)}",
        } if sampling else {}
        return sse_chat(args.url, model, messages, max_tokens=args.max_tokens,
                        reasoning_effort=args.reasoning_effort, max_reasoning_tokens=max_reasoning_tokens,
                        **sampling_kwargs)

    if sampling:
        namespace, sweep["cache_salt_check"] = check_cache_salt(args.url, model)

    # Warmup (unmeasured; may end without visible text)
    _ = sse_chat(
        args.url, model, [{"role": "user", "content": "Say ready in one word."}],
        max_tokens=8, reasoning_effort="none", allow_empty_completion=True,
        cache_salt=uuid4().hex if sampling else None,
    )

    sweep.update({
        "setup": args.setup,
        "topology": args.topology,
        "model": model,
        "engine_revision": args.engine_revision,
        "max_seq": max_seq,
        "output_budget": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "sizes": {},
    })
    if max_reasoning_tokens is not None:
        sweep["max_reasoning_tokens"] = max_reasoning_tokens
    sweep.update(sampling)
    observed_setups = set()
    first_mode = None
    short_answer_count = 0

    for sz in sizes:
        fresh_trials = []
        followup_trials = []
        sweep["sizes"][str(sz)] = {"fresh": fresh_trials, "followup": followup_trials}
        # Calibrate paragraph count once per size
        cal_tag = f"CAL_{sz}" if sampling else f"CAL_{sz}_{int(time.time())}"
        cal_txt = build_prompt_for_target(args.url, model, sz, cal_tag,
                                          cache_salt=f"{namespace}:cal:{sz}" if sampling else None)
        # Strip the calibration tag line so each trial gets its own unique cold prefix
        cal_body = cal_txt.split("\n", 1)[1]
        for rep in range(1, args.reps + 1):
            if clock is not None:
                clock.before(f"context-{sz}-r{rep}")
            pid = f"ctx{sz}_fresh_r{rep}"
            tag = (f"FRESH_TRIAL_{sz}_R{rep}" if sampling else
                   f"FRESH_TRIAL_{args.setup}_{sz}_R{rep}_{int(time.time())}_{rep*137}")
            cold_prompt = f"[{tag}]\n{cal_body}"
            # Reset prefix cache with a tiny 6-tok request before each fresh trial
            _ = sse_chat(args.url, model, [{"role": "user", "content": f"Reset {sz} {rep}."}],
                         max_tokens=2, reasoning_effort="none", allow_empty_completion=True,
                         cache_salt=f"{namespace}:reset:{sz}:{rep}" if sampling else None)
            res = trial([{"role": "user", "content": cold_prompt}], sz, False, rep)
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
            rec = trial_record(res, pid)
            fresh_trials.append(rec)
            print_trial(args.setup, sz, "fresh", rep, rec)

            # Use only the actual visible text, including from short, cut or empty replies.
            fpid = f"ctx{sz}_followup_r{rep}"
            fres = trial(
                [
                    {"role": "user", "content": cold_prompt},
                    {"role": "assistant", "content": assistant_txt},
                    {"role": "user", "content": FOLLOWUP_Q},
                ],
                sz, True, rep,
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
            frec = trial_record(fres, fpid)
            followup_trials.append(frec)
            print_trial(args.setup, sz, "fup  ", rep, frec)

        if sampling:
            for kind, trials in sweep["sizes"][str(sz)].items():
                stats = summarize_arm(trials)
                rate = stats["effective_tps"]
                headline = f"{rate:.2f} tok/s" if rate is not None else "not measurable"
                short_answer_count += stats["short_answer_count"]
                print(f"[{args.setup} ctx={sz} {kind}] median effective rate: {headline} "
                      f"({stats['cut_count']}/3 cut, {stats['short_answer_count']}/3 short answers)", flush=True)

    if short_answer_count:
        sweep["short_answer_count"] = short_answer_count
    if first_mode is not None:
        sweep["mode"] = first_mode


if __name__ == "__main__":
    main()
