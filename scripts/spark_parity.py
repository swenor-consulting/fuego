#!/usr/bin/env python3
"""Exercise greedy draft/AR parity across Spark decode boundaries, without saving answers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
import json
from pathlib import Path
import sys
import threading
import time
import urllib.request
import uuid

from ci_gate import GateError, model_family

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from sse_reader import http_open, mode_setup, sse_chat  # noqa: E402

REFRAIN = "The blue lantern marks the start of another watch."
PROMPTS = (
    "Write the log from a long night on a fictional island. Start every entry with the exact sentence "
    f"'{REFRAIN}' and then write one new short sentence. Write one entry per line and at least 100 entries. "
    "The previous watch looked like this:\n"
    + "\n".join(f"{REFRAIN} Watch {i} was quiet near the dock." for i in range(1, 21)),
    "Write a detailed field guide for an imaginary river valley. Invent 25 distinct plants or animals and give "
    "each one a habitat, a recognizable feature, and a short anecdote. Write at least 1,400 words.",
    "Design a command-line application for a community library. Give a complete Rust implementation with a "
    "catalog, a lending desk, search, a text-based store and several tests. Explain the tradeoffs after the code. "
    "Do not abbreviate the implementation or omit the tests.",
)
EOS_PROMPTS = (
    "Write a concise Python function to check if a number is prime.",
    "Explain in three sentences how TCP congestion control works.",
    "List the first 10 Fibonacci numbers separated by commas.",
    "What is the capital of France and why is it historically significant?",
    "Implement binary search in Rust.",
)
FILLER = "The depot received lanterns, rope and brass keys.\n"
MUSE_WINDOW = 2048
MARGIN = 64


def tokenize(url, text):
    req = urllib.request.Request(
        f"{url.rstrip('/')}/tokenize",
        data=json.dumps({"prompt": text, "add_special_tokens": False}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with http_open(req, timeout=10, ctx="/tokenize") as resp:
        count = json.load(resp)["count"]
    if type(count) is not int or count < 0:
        raise GateError("invalid /tokenize count")
    return count


def deepseek_boundaries(model_config):
    if model_config is None:
        raise GateError("DeepSeek parity needs --model-config pointing to the served checkpoint's config.json")
    cfg = model_config["text_config"]
    window, topk, ratios = cfg["sliding_window"], cfg["index_topk"], cfg["compress_ratios"]
    if (type(window) is not int or window <= 0 or type(topk) is not int or topk <= 0
            or type(ratios) is not list or any(type(r) is not int or r < 0 for r in ratios)
            or not any(ratios)):
        raise GateError("invalid DeepSeek compression/window configuration")
    # Match verify_rows_before_index_cutoff: the first long query completes group K+1.
    return window, sorted({topk * r + r - 1 for r in ratios if r})


def plan(url, family, model_config, muse_chunk):
    if family == "deepseek":
        window, index = deepseek_boundaries(model_config)
        # Use the known regression prompts. Take the longest input past every cutoff,
        # and the other two far enough past the first index cutoff to catch late drift.
        targets = (index[-1] + MARGIN, index[0] + 2 * MARGIN, index[0] + 2 * MARGIN)
        cases = [(p, max(320, target + 1 - tokenize(url, p))) for p, target in zip(PROMPTS, targets)]
        return cases, sorted({window, *index})
    if family != "muse":
        raise GateError("cannot plan parity for an unknown model family")
    if not 64 <= muse_chunk <= MUSE_WINDOW:
        raise GateError("Muse prefill chunk size must be between 64 and 2048")
    # Keep one short prefill, land one continuation across the SWA/draft window,
    # and prefill one prompt whose old history the drafter must discard.
    stride = tokenize(url, FILLER * 16)
    if stride <= 0:
        raise GateError("Muse parity filler did not tokenize")
    cases = [("Write 100 one-sentence entries in a fictional island lighthouse log.", 96)]
    for p, target, budget in zip(PROMPTS[1:], (MUSE_WINDOW - 160, MUSE_WINDOW + 64), (240, 96)):
        reps = max(0, ((target - tokenize(url, p)) * 16 + stride - 1) // stride)
        cases.append((FILLER * reps + "\n" + p, budget))
    return cases, [MUSE_WINDOW]


def generate(url, model, case, spec, barrier=None, *, force_length=True):
    prompt, budget = case
    if barrier is not None:
        barrier.wait(timeout=10)
    result = sse_chat(url, model, [{"role": "user", "content": prompt}], budget, extra={
        "reasoning_effort": "none", "use_spec": spec, "ignore_eos": force_length, "cache_salt": uuid.uuid4().hex,
    }, timeout=90)
    # Anchor the SSE parser's measured duration on the same clock for every peer.
    end = time.perf_counter()
    result["interval"] = (end - (result["total_ms"] - result["ttft_ms"]) / 1000, end)
    return result


def checked(result, setup, budget, *, spec, batch=False, force_length=True):
    t = result["timings"]
    mode = t["mode"]
    suffix = mode[len(setup) + 1:] if mode_setup(mode) == setup else "unknown"
    if not spec:
        right_path = suffix == "ar"
    elif setup.startswith("ds1214-"):
        right_path = suffix == "dspark" or (batch and suffix.startswith("bdspark"))
    else:
        right_path = suffix in ("dflash2", "saguaro") or (batch and suffix.startswith("dflash2-batch"))
    if not right_path:
        raise GateError(f"unexpected decode mode {mode}")
    if t["cached_prefix_tokens"] != 0:
        raise GateError("a cold comparison reused cached prompt tokens")
    if (result["prompt_tokens"] <= 0 or not result["_text"].strip()
            or (force_length and (result["finish_reason"] != "length"
                                  or result["completion_tokens"] != budget
                                  or t["completion_tokens"] != budget))):
        raise GateError(f"incomplete comparison: generated {result['completion_tokens']}/{budget} tokens")
    if spec and force_length:
        if suffix.startswith("bdspark"):
            # DeepSeek batch counts the prefill token in output, not as a round.
            accepted = t["completion_tokens"] - 1 > t["rounds"]
        else:
            accepted = t["avg_tok_per_round"] > 1
        if t["rounds"] <= 0 or not accepted:
            raise GateError("speculative request did not prove draft acceptance")
    return mode


def difference(url, ref, reply):
    if ref["prompt_tokens"] != reply["prompt_tokens"]:
        raise GateError("comparison arms reported different prompt lengths")
    x, y = ref["_text"], reply["_text"]
    if x == y:
        if ref["finish_reason"] != reply["finish_reason"] or ref["completion_tokens"] != reply["completion_tokens"]:
            position = ref["prompt_tokens"] + min(ref["completion_tokens"], reply["completion_tokens"])
            return f"stop or token count differs at context ~{position}"
        return None
    at = next(i for i, (a, b) in enumerate(zip_longest(x, y)) if a != b)
    # Chat does not expose generated token IDs or both candidates' logprobs.
    # Retokenizing the common visible prefix gives an approximate context position.
    position = ref["prompt_tokens"] + tokenize(url, x[:at])
    return f"first difference at context ~{position} (visible char {at}; candidate logprob gap unavailable)"


def batches(url, model, cases, plain, setup):
    outcomes = []
    failed = False
    # Every fixture runs at both widths. Duplicate one to fill each final group.
    for width, groups in ((2, ((0, 1), (2, 1))), (4, ((0, 1, 2, 1),))):
        matched = checked_count = 0
        details = []
        for group_no, group in enumerate(groups, 1):
            try:
                barrier = threading.Barrier(width)
                with ThreadPoolExecutor(max_workers=width) as pool:
                    futures = [pool.submit(generate, url, model, cases[i], True, barrier) for i in group]
                    replies = [f.result() for f in futures]
                modes = [checked(r, setup, cases[i][1], spec=True, batch=True) for i, r in zip(group, replies)]
                if setup.startswith("ds1214-"):
                    # DeepSeek reports width on the finishing step, before peers peel off.
                    covered = any(m == f"{setup}-bdspark{width}" for m in modes)
                else:
                    # Muse reports each request's peak width, even if it finishes alone.
                    covered = all(m == f"{setup}-dflash2-batch{width}" for m in modes)
                if not covered:
                    raise GateError(f"server did not prove speculative batch width {width}: {', '.join(modes)}")
                if max(r["interval"][0] for r in replies) >= min(r["interval"][1] for r in replies):
                    raise GateError("decode streams did not all overlap")
                for i, r in zip(group, replies):
                    diff = difference(url, plain[i], r)
                    checked_count += 1
                    if diff is None:
                        matched += 1
                    else:
                        details.append(f"group {group_no} prompt {i + 1}: {diff}")
            except (GateError, RuntimeError, OSError) as exc:
                failed = True
                details.append(f"group {group_no} batch coverage failed: {exc}")
        outcomes.append(f"C={width} {matched}/{checked_count} equal (measured, not required)"
                        + (": " + ", ".join(details) if details else ""))
    return failed, outcomes


def eos_controls(url, model, setup):
    # Forced length suppresses the stops we need to check in ordinary greedy requests.
    failures = []
    for i, prompt in enumerate(EOS_PROMPTS, 1):
        try:
            ar, spec = [generate(url, model, (prompt, 64), draft, force_length=False)
                        for draft in (False, True)]
            for result, draft in ((ar, False), (spec, True)):
                checked(result, setup, 64, spec=draft, force_length=False)
            diff = difference(url, ar, spec)
            if diff is not None:
                failures.append(f"prompt {i}: {diff}")
        except (GateError, RuntimeError, OSError) as exc:
            failures.append(f"prompt {i}: {exc}")
    return failures


def run(url, model, model_config=None, muse_chunk=1024):
    start = time.monotonic()
    family = model_family(model)
    cases, boundaries = plan(url, family, model_config, muse_chunk)
    coverage, single, plain = [], [], []
    setup = None
    for i, case in enumerate(cases, 1):
        ar, repeat, spec = [generate(url, model, case, draft) for draft in (False, False, True)]
        setup = setup or mode_setup(ar["timings"]["mode"])
        if setup is None or setup.startswith("ds1214-") != (family == "deepseek"):
            raise GateError("decode mode does not match the served model family")
        for result, draft in ((ar, False), (repeat, False), (spec, True)):
            checked(result, setup, case[1], spec=draft)
        begin = ar["prompt_tokens"]
        coverage.append((begin, begin + case[1] - 1))
        for name, result in (("repeat AR", repeat), ("spec vs AR", spec)):
            diff = difference(url, ar, result)
            if diff is not None:
                single.append(f"prompt {i} {name}: {diff}")
        plain.append(ar)
    summary = "C=1 contexts " + ", ".join(f"{lo}–{hi}" for lo, hi in coverage)
    summary += "; decode boundaries " + ", ".join(map(str, boundaries))
    missing = [k for k in boundaries if not any(lo < k and hi >= k + MARGIN for lo, hi in coverage)]
    if missing:
        single.append(f"did not decode through and at least {MARGIN} tokens past {missing}")
    if family == "muse":
        inputs = [lo for lo, _ in coverage]
        summary += f"; shared prefill chunk {muse_chunk}; draft-history prefill cutoff {MUSE_WINDOW}"
        if min(inputs) > muse_chunk or max(inputs) <= MUSE_WINDOW:
            single.append("did not exercise short and chunked prefill plus clipped draft history")
    summary += f"; {len(cases)} prompts, two plain requests and one draft request per prompt"
    if single:
        summary += "; " + "; ".join(single)
    batch_failed, outcomes = batches(url, model, cases, plain, setup)
    summary += "; " + "; ".join(outcomes)
    eos_failures = eos_controls(url, model, setup)
    summary += f"; default EOS {len(EOS_PROMPTS) - len(eos_failures)}/{len(EOS_PROMPTS)} equal (up to 64 tokens)"
    if eos_failures:
        summary += ": " + ", ".join(eos_failures)
    failed = single or batch_failed or eos_failures
    return ("failed" if failed else "passed"), f"{summary}; elapsed {time.monotonic() - start:.1f}s"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--model-config", type=Path)
    p.add_argument("--muse-prefill-chunk", type=int, default=1024)
    a = p.parse_args()
    try:
        config = json.loads(a.model_config.read_text()) if a.model_config else None
        status, detail = run(a.url, a.model, config, a.muse_prefill_chunk)
    except (GateError, RuntimeError, OSError, TypeError, KeyError, ValueError) as exc:
        status, detail = "failed", f"could not complete comparison: {exc}"
    print("parity", status, " ".join(detail.split()), sep="\t", flush=True)
    return int(status != "passed")


if __name__ == "__main__":
    sys.exit(main())
