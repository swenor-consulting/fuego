#!/usr/bin/env python3
"""Exercise greedy draft/AR parity across Spark decode boundaries, without saving answers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from itertools import zip_longest
import json
from pathlib import Path
import re
import sys
import threading
import time
import urllib.request
import uuid

from ci_gate import GateError, get_json, model_family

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
MARGIN = 64
QUALITY_BUDGET = 256
QUALITY_FLOOR = 22
QUALITY_MAX_DROP = 1
QUALITY_INSTRUCTION = "Show a brief calculation, then put only the final integer on its own last line."
PLAIN_QUALITY_LINE = re.compile(r"""[a-zA-Z0-9 .,:;=+\-−×÷*/()\[\]_`'"%$#>→]*""")
QUALITY_NUMBER = re.compile(r"\.?[0-9]+(?:[,.]+[0-9]+)*(?:[eE][+\-−]?[0-9]+)?")
PLAIN_QUALITY_NUMBER = re.compile(r"(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)")
UNUSUAL_NUMBER = object()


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


def deepseek_boundaries(health):
    cfg = health.get("attention")
    if not isinstance(cfg, dict):
        raise GateError("DeepSeek /health did not report the loaded attention geometry")
    window, topk, ratios = (cfg.get(key) for key in ("sliding_window", "index_topk", "compress_ratios"))
    if (type(window) is not int or window <= 0 or type(topk) is not int or topk <= 0
            or type(ratios) is not list or any(type(r) is not int or r < 0 for r in ratios)
            or not any(ratios)):
        raise GateError("invalid DeepSeek compression/window configuration")
    # Match verify_rows_before_index_cutoff: the first long query completes group K+1.
    return window, sorted({topk * r + r - 1 for r in ratios if r})


def plan(url, family):
    health = get_json(url, "/health")
    if not isinstance(health, dict):
        raise GateError("invalid /health geometry")
    if family == "deepseek":
        window, index = deepseek_boundaries(health)
        # Use the known regression prompts. Take the longest input past every cutoff,
        # and the other two far enough past the first index cutoff to catch late drift.
        targets = (index[-1] + MARGIN, index[0] + 2 * MARGIN, index[0] + 2 * MARGIN)
        cases = [(p, max(320, target + 1 - tokenize(url, p))) for p, target in zip(PROMPTS, targets)]
        return cases, sorted({window, *index}), None
    if family != "muse":
        raise GateError("cannot plan parity for an unknown model family")
    chunk, history = (health.get(key) for key in ("prefill_chunk_tokens", "draft_history_tokens"))
    if type(chunk) is not int or type(history) is not int or not 0 < chunk <= history:
        raise GateError("Muse /health did not report valid prefill and draft-history geometry")
    # Keep one short prefill, land one continuation across the SWA/draft window,
    # and prefill one prompt whose old history the drafter must discard.
    pad = prompt_padder(url)
    cases = [("Write 100 one-sentence entries in a fictional island lighthouse log.", 96)]
    for p, target, budget in zip(PROMPTS[1:], (history - 160, history + MARGIN), (240, 96)):
        cases.append((pad(p, target), budget))
    return cases, [history], chunk


def prompt_padder(url):
    stride = tokenize(url, FILLER * 16)
    if stride <= 0:
        raise GateError("parity filler did not tokenize")

    def pad(prompt, target):
        reps = max(0, ((target - tokenize(url, prompt)) * 16 + stride - 1) // stride)
        return FILLER * reps + "\n" + prompt

    return pad


def generate(url, model, case, spec, barrier=None, *, force_length=True, allow_empty=False):
    prompt, budget = case
    if barrier is not None:
        barrier.wait(timeout=10)
    result = sse_chat(url, model, [{"role": "user", "content": prompt}], budget, extra={
        "reasoning_effort": "none", "use_spec": spec, "ignore_eos": force_length, "cache_salt": uuid.uuid4().hex,
    }, timeout=90, allow_empty_completion=allow_empty)
    # Anchor the SSE parser's measured duration on the same clock for every peer.
    end = time.perf_counter()
    result["interval"] = (end - (result["total_ms"] - result["ttft_ms"]) / 1000, end)
    return result


def accepted_draft(result):
    t = result["timings"]
    if t["rounds"] <= 0:
        return False
    if "-bdspark" in t["mode"]:
        # DeepSeek batch counts the prefill token in output, not as a round.
        return t["completion_tokens"] - 1 > t["rounds"]
    return t["avg_tok_per_round"] > 1


def checked(result, setup, budget, *, spec, batch=False, force_length=True, allow_empty=False):
    t = result["timings"]
    mode = t["mode"]
    suffix = mode[len(setup) + 1:] if mode_setup(mode) == setup else "unknown"
    if not spec:
        right_path = suffix == "ar"
    elif setup.startswith("ds1214-"):
        right_path = suffix == "dspark" or (batch and suffix.startswith("bdspark"))
        prefill_path = batch and suffix == "batch"
    else:
        right_path = suffix in ("dflash2", "saguaro") or (batch and suffix.startswith("dflash2-batch"))
        prefill_path = suffix == "specsched"
    # A quality reply may stop in prefill, before there is a decode mode.
    # It counts as a wrong answer and cannot supply the C4 width witness.
    prefill_stop = (spec and allow_empty and not force_length and prefill_path
                    and result["finish_reason"] == "stop" and not result["_text"]
                    and result["completion_tokens"] == t["completion_tokens"] == t["rounds"] == 0)
    if not (right_path or prefill_stop):
        raise GateError(f"unexpected decode mode {mode}")
    if t["cached_prefix_tokens"] != 0:
        raise GateError("a cold comparison reused cached prompt tokens")
    if (result["prompt_tokens"] <= 0 or (not allow_empty and not result["_text"].strip())
            or (force_length and (result["finish_reason"] != "length"
                                  or result["completion_tokens"] != budget
                                  or t["completion_tokens"] != budget))):
        raise GateError(f"incomplete comparison: generated {result['completion_tokens']}/{budget} tokens")
    if spec and force_length and not accepted_draft(result):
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


def batch_replies(url, model, cases, setup, *, quality=False):
    width = len(cases)
    barrier = threading.Barrier(width)
    with ThreadPoolExecutor(max_workers=width) as pool:
        futures = [pool.submit(generate, url, model, case, True, barrier,
                               force_length=not quality, allow_empty=quality) for case in cases]
        replies = [f.result() for f in futures]
    modes = [checked(r, setup, budget, spec=True, batch=True, force_length=not quality, allow_empty=quality)
             for r, (_, budget) in zip(replies, cases)]
    # `aN` is the maximum number of drafted requests in a verify round in
    # which this request accepted a draft. Request-wide ratios cannot prove it.
    prefix = f"{setup}-" + ("bdspark" if setup.startswith("ds1214-") else "dflash2-batch")
    if not any(re.fullmatch(rf"{re.escape(prefix)}[1-9][0-9]*a{width}", mode) for mode in modes):
        raise GateError(f"server did not prove draft acceptance at speculative batch width {width}: {', '.join(modes)}")
    if not quality and max(r["interval"][0] for r in replies) >= min(r["interval"][1] for r in replies):
        raise GateError("decode streams did not all overlap")
    # Natural EOS can yield no visible token interval; use the server's numbered
    # widths, not visible token timestamps, for coverage in that arm.
    return replies


def batches(url, model, cases, plain, setup):
    outcomes = []
    failed = False
    # Every fixture runs at both widths. Duplicate one to fill each final group.
    for width, groups in ((2, ((0, 1), (2, 1))), (4, ((0, 1, 2, 1),))):
        matched = checked_count = 0
        details = []
        for group_no, group in enumerate(groups, 1):
            try:
                replies = batch_replies(url, model, [cases[i] for i in group], setup)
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
        outcomes.append(f"C={width} measured, not required: {matched} of {checked_count} texts equal"
                        + (": " + ", ".join(details) if details else ""))
    return failed, outcomes


def eos_controls(url, model, setup):
    # Forced length suppresses the stops we need to check in ordinary greedy requests.
    failures = []
    stopped = capped = 0
    budget = 64
    for i, prompt in enumerate(EOS_PROMPTS, 1):
        try:
            ar, spec = [generate(url, model, (prompt, budget), draft, force_length=False)
                        for draft in (False, True)]
            for result, draft in ((ar, False), (spec, True)):
                checked(result, setup, budget, spec=draft, force_length=False)
            diff = difference(url, ar, spec)
            if diff is not None:
                failures.append(f"prompt {i}: {diff}")
            elif ar["finish_reason"] == "stop":
                stopped += 1
            elif ar["finish_reason"] == "length" and ar["completion_tokens"] == budget:
                capped += 1
        except (GateError, RuntimeError, OSError) as exc:
            failures.append(f"prompt {i}: {exc}")
    detail = (f"default EOS {len(EOS_PROMPTS) - len(failures)}/{len(EOS_PROMPTS)} equal (up to {budget} tokens)"
              f"; matching pairs: {stopped} stopped naturally, {capped} reached the cap")
    if failures:
        detail += ": " + ", ".join(failures)
    return bool(failures), detail


def quality_tasks():
    """Three independent sets of the eight fixed, programmatically scored tasks."""
    short = []
    long = []
    for a, b, c, d, e, f, g, h in (
        (137, 268, 49, 17, 1440, 16, 28, 17),
        (254, 179, 36, 24, 1872, 24, 34, 26),
        (386, 247, 58, 13, 2530, 22, 42, 19),
    ):
        short.extend([
            (f"Add {a} and {b}.", a + b),
            (f"Multiply {c} by {d}.", c * d),
            (f"Divide {e} by {f}.", e // f),
            (f"Evaluate ({g} + {h}) × 9 − 36.", (g + h) * 9 - 36),
        ])
    for reverse, median, stock, multiples in (
        ([7, 3, 14, 9, 2, 11], [27, 11, 45, 19, 32, 14, 23], (62, 17, 24, 8, 13), [8, 15, 7, 21, 4, 12, 10]),
        ([4, 17, 8, 13, 6, 10], [38, 21, 16, 44, 31, 25, 50], (83, 14, 29, 19, 11), [11, 18, 8, 24, 7, 9, 13]),
        ([16, 5, 12, 19, 8, 4], [47, 37, 15, 34, 29, 42, 23], (95, 22, 34, 13, 17), [12, 14, 6, 19, 27, 10, 4]),
    ):
        start, a, b, c, d = stock
        long.extend([
            (f"Reverse {reverse} and report its third entry.", reverse[-3]),
            (f"Find the median of {median}.", sorted(median)[len(median) // 2]),
            (f"Stock starts at {start}. Add {a}, remove {b}, add {c}, then remove {d}. "
             "Report the final stock.", start + a - b + c - d),
            (f"From {multiples}, sum only the numbers divisible by 3.", sum(x for x in multiples if x % 3 == 0)),
        ])
    return short, long


def last_quality_number(text):
    if not PLAIN_QUALITY_LINE.fullmatch(text):
        return UNUSUAL_NUMBER
    last = None
    for match in QUALITY_NUMBER.finditer(text):
        last = match
    if last is None:
        return None
    digits = last[0]
    prefix = text[:last.start()]
    before = prefix.rstrip(" ")
    if before[-1:].isdigit() or not PLAIN_QUALITY_NUMBER.fullmatch(digits):
        return UNUSUAL_NUMBER
    negative = before.endswith(("-", "−")) and not before[:-1].rstrip(" ").endswith(tuple("0123456789)]"))
    if negative and len(prefix) - len(before) > 1:
        return UNUSUAL_NUMBER
    return Decimal(("-" if negative else "") + digits.replace(",", ""))


def quality_miss(result, answer):
    prior, _, last = result["_text"].rstrip(" \r\n").rpartition("\n")
    last = last.strip(" ")
    finish = result["finish_reason"]
    # A speculative block may find EOS after it has already filled the
    # output budget. Use generated tokens, not visible streamed tokens.
    if finish == "length" or result["timings"]["completion_tokens"] >= QUALITY_BUDGET:
        kind = "cut off at the budget"
    else:
        number = last_quality_number(last)
        previous = prior.rstrip(" \r\n").rpartition("\n")[2]
        if finish == "stop" and number == answer:
            return None
        if number is UNUSUAL_NUMBER:
            kind = "unusual form"
        elif number == answer or (number is None and last_quality_number(previous) == answer):
            kind = "right number, other form"
        else:
            kind = "no number" if number is None else "other number"
    return f"{kind}; last line {json.dumps(last[-80:])}"


def quality_scores(answers, alone, together):
    scores = []
    misses = []
    for arm, replies in (("C=1", alone), ("C=4", together)):
        score = 0
        # An incomplete run may have only a prefix of either arm.
        for i, (reply, key) in enumerate(zip(replies, answers), 1):
            miss = quality_miss(reply, key)
            if miss is None:
                score += 1
            else:
                misses.append(f"task {i} {arm} expected {key}: {miss}")
        scores.append(score)
    return scores, "; missed tasks: " + "; ".join(misses) if misses else ""


def quality_sentinel(url, model, setup, cutoff):
    start = time.monotonic()
    short, long = quality_tasks()
    pad = prompt_padder(url)
    count = len(short) + len(long)
    cases = [(f"{problem}\n{QUALITY_INSTRUCTION}", QUALITY_BUDGET) for problem, _ in short]
    for problem, _ in long:
        prompt = f"Ignore the depot log above and solve only this question:\n{problem}\n{QUALITY_INSTRUCTION}"
        cases.append((pad(prompt, cutoff + MARGIN), QUALITY_BUDGET))
    planned = time.monotonic()
    if setup is None:
        warm = generate(url, model, cases[0], True, force_length=False, allow_empty=True)
        setup = mode_setup(warm["timings"]["mode"])
        if setup is None or setup.startswith("ds1214-") != (model_family(model) == "deepseek"):
            raise GateError("quality warm-up decode mode does not match the served model family")
        checked(warm, setup, QUALITY_BUDGET, spec=True, force_length=False, allow_empty=True)
        warmup = f"standalone warm-up {time.monotonic() - planned:.1f}s (uncounted)"
    else:
        warmup = "warm-up covered by parity"
    solo_start = time.monotonic()
    alone, together = [], []
    answers = [answer for _, answer in short + long]
    for i, case in enumerate(cases, 1):
        try:
            reply = generate(url, model, case, True, force_length=False, allow_empty=True)
            checked(reply, setup, QUALITY_BUDGET, spec=True, force_length=False, allow_empty=True)
        except (GateError, RuntimeError, OSError) as exc:
            _, misses = quality_scores(answers, alone, together)
            raise GateError(f"C=1 quality task {i} incomplete: {exc}{misses}") from exc
        alone.append(reply)
    solo_end = time.monotonic()
    for i in range(0, count, 4):
        try:
            together.extend(batch_replies(url, model, cases[i:i + 4], setup, quality=True))
        except (GateError, RuntimeError, OSError) as exc:
            _, misses = quality_scores(answers, alone, together)
            raise GateError(f"C=4 quality group {i // 4 + 1} incomplete: {exc}{misses}") from exc
    solo_lengths, batch_lengths = ([r["prompt_tokens"] for r in arm] for arm in (alone, together))
    (solo_score, batch_score), misses = quality_scores(answers, alone, together)
    if solo_lengths != batch_lengths or min(solo_lengths[len(short):]) <= cutoff:
        raise GateError(f"sentinel did not prove matching prompt lengths beyond context {cutoff}: "
                        f"C=1 {solo_lengths}; C=4 {batch_lengths}{misses}")
    ok = min(solo_score, batch_score) >= QUALITY_FLOOR and solo_score - batch_score <= QUALITY_MAX_DROP
    detail = (f"quality sentinel, {count} short tasks: alone {solo_score}/{count}, four at a time {batch_score}/{count}"
              f" (need both ≥{QUALITY_FLOOR}/{count}, C=4 at most {QUALITY_MAX_DROP} below C=1); "
              f"C=1 and C=4 prompt lengths {solo_lengths}; six speculative C=4 groups; "
              f"{warmup}; quality planning {planned - start:.1f}s, "
              f"C=1 {solo_end - solo_start:.1f}s, C=4 {time.monotonic() - solo_end:.1f}s")
    return ok, detail + misses


def run(url, model):
    start = time.monotonic()
    family = model_family(model)
    cases, boundaries, muse_chunk = plan(url, family)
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
        summary += f"; shared prefill chunk {muse_chunk}; draft-history prefill cutoff {boundaries[-1]}"
        if min(inputs) > muse_chunk or max(inputs) <= boundaries[-1]:
            single.append("did not exercise short and chunked prefill plus clipped draft history")
    summary += f"; {len(cases)} prompts, two plain requests and one draft request per prompt"
    if single:
        summary += "; " + "; ".join(single)
    solo_end = time.monotonic()
    batch_failed, outcomes = batches(url, model, cases, plain, setup)
    summary += "; " + "; ".join(outcomes)
    batch_end = time.monotonic()
    eos_failed, eos_detail = eos_controls(url, model, setup)
    eos_end = time.monotonic()
    summary += f"; {eos_detail}"
    summary += (f"; parity C=1 long incl. planning {solo_end - start:.1f}s, "
                f"C=2/C=4 text {batch_end - solo_end:.1f}s, solo EOS {eos_end - batch_end:.1f}s")
    try:
        quality_ok, detail = quality_sentinel(url, model, setup, max(boundaries))
    except (GateError, RuntimeError, OSError, TypeError, KeyError, ValueError) as exc:
        quality_ok, detail = False, f"quality sentinel incomplete after {time.monotonic() - eos_end:.1f}s: {exc}"
    failed = single or batch_failed or eos_failed or not quality_ok
    return ("failed" if failed else "passed"), f"{summary}; {detail}; elapsed {time.monotonic() - start:.1f}s"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--quality-only", action="store_true", help="run the sentinel alone, not the full gate")
    a = p.parse_args()
    try:
        if a.quality_only:
            _, boundaries, _ = plan(a.url, model_family(a.model))
            ok, detail = quality_sentinel(a.url, a.model, None, max(boundaries))
            status = "passed" if ok else "failed"
        else:
            status, detail = run(a.url, a.model)
    except (GateError, RuntimeError, OSError, TypeError, KeyError, ValueError) as exc:
        status, detail = "failed", f"could not complete comparison: {exc}"
    print("quality" if a.quality_only else "parity", status, " ".join(detail.split()), sep="\t", flush=True)
    return int(status != "passed")


if __name__ == "__main__":
    sys.exit(main())
