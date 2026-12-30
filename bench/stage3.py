"""Local Stage 3 sampled decoding and trial evidence (not Stage 2 or Stage 4)."""

import json
import math
import re
import time
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

from sse_reader import loads_strict_json, sse_chat

SPEED_PROTOCOL_VERSION = 3
MIN_VISIBLE_ANSWER_TOKENS = 80
WORKLOAD_SEEDS = dict(zip(("code_python", "code_rust", "chat_tech", "json_struct", "agentic_edit"), range(101, 106)))
PREFILL_SEEDS = {512: 201, 1024: 202, 2048: 203, 4096: 204}
PREFIX_SEEDS = {"turn1": 301, "turn2": 302}
CONTEXT_SIZES = (1024, 8192, 32768)
TRIAL_FIELDS = ("completion_tokens", "reasoning_tokens", "ttft_ms", "decode_tps", "total_ms", "finish_reason")
SAMPLED_TRIAL_FIELDS = ("seed", "generated_tokens", "cut", "start_utc_ms", "end_utc_ms")
HOUR_MS = 3_600_000
# Touching the five-second guard counts as overlap, including at the exact millisecond edge.
GUARD_MS = 5_001
MAX_AVOID_LENGTH = 128
WINDOW_RE = re.compile(r"([0-5][0-9]):([0-5][0-9])-([0-5][0-9]):([0-5][0-9])")
STAGE_VOID_EXIT = 3


def utc_ms():
    return time.time_ns() // 1_000_000


class StageVoid(ValueError):
    def __init__(self, reason, seed, start, end):
        super().__init__(f"Stage 3 seed={seed}: {reason}")
        self.receipt = {"seed": seed, "start_utc_ms": start, "end_utc_ms": end}


class StageClock:
    """Admit whole units through the recurring UTC gaps; check actual request intervals."""

    def __init__(self, avoid: str, longest_unit_s: int):
        if type(longest_unit_s) is not int or not 1 <= longest_unit_s < 3600:
            raise ValueError("longest_unit_s must be a positive whole number of seconds below one hour")
        self.avoid = avoid
        self.longest_unit_s = longest_unit_s
        self.limit_ms = longest_unit_s * 1000
        self.held_seconds = 0.0
        self.intervals = {}

        if len(avoid) > MAX_AVOID_LENGTH:
            raise ValueError(f"avoid must fit in {MAX_AVOID_LENGTH} characters; combine overlapping windows")
        windows = []
        for window in avoid.split(","):
            match = WINDOW_RE.fullmatch(window)
            if match is None:
                raise ValueError("avoid must contain comma-separated UTC MM:SS-MM:SS windows")
            m1, s1, m2, s2 = map(int, match.groups())
            start, end = (60 * m1 + s1) * 1000, (60 * m2 + s2) * 1000
            if end == start:
                raise ValueError("avoid window endpoints must differ")
            if end < start:
                windows.extend(((start, HOUR_MS), (0, end)))
            else:
                windows.append((start, end))

        merged = []
        for start, end in sorted(windows):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))

        # Unwrap each gap until the next window, then border it with inclusive guard bands.
        self.gaps = []
        for i, (_, end) in enumerate(merged):
            next_start = merged[i + 1][0] if i + 1 < len(merged) else merged[0][0] + HOUR_MS
            lo, hi = end + GUARD_MS, next_start - GUARD_MS
            if lo <= hi:
                self.gaps.append((lo, hi))
        if not any(hi - lo >= self.limit_ms for lo, hi in self.gaps):
            raise ValueError("no avoid gap fits longest_unit_s and both five-second guards")

    def delay_ms(self, start: int, duration: int) -> int:
        delay = HOUR_MS
        for lo, hi in self.gaps:
            slack = hi - lo - duration
            if slack < 0:
                continue
            offset = (start - lo) % HOUR_MS
            if offset <= slack:
                return 0
            delay = min(delay, HOUR_MS - offset)
        return delay

    def before(self, unit: str) -> None:
        now = utc_ms()
        delay = self.delay_ms(now, self.limit_ms)
        if not delay:
            return
        start = monotonic()
        print(f"[stage3 hold unit={unit}] start_utc_ms={now}", flush=True)
        while delay:
            sleep(delay / 1000)
            now = utc_ms()
            delay = self.delay_ms(now, self.limit_ms)
        elapsed = monotonic() - start
        self.held_seconds += elapsed
        print(f"[stage3 hold unit={unit}] end_utc_ms={now} held_seconds={elapsed:.6f}", flush=True)

    def check_request(self, seed: int, start: int, end: int) -> None:
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            raise StageVoid("invalid UTC request interval", seed, start, end)
        if end - start > self.limit_ms:
            raise StageVoid("request exceeded longest_unit_s", seed, start, end)
        if self.delay_ms(start, end - start):
            raise StageVoid("request touched an avoid window or its five-second guard", seed, start, end)


def add_clock_args(parser):
    parser.add_argument("--avoid", help="Comma-separated recurring UTC MM:SS-MM:SS dashboard windows")
    parser.add_argument("--longest-unit-s", type=int, help="Longest independent measured unit (whole seconds)")


def check_reasoning_budget(args):
    budget = args.max_reasoning_tokens
    if args.reasoning_effort == "none":
        if budget is not None:
            raise ValueError("--max-reasoning-tokens must not be set when --reasoning-effort is 'none'")
    elif budget is None or not 1 <= budget <= 16384:
        raise ValueError("--max-reasoning-tokens (int in 1..16384) is required when --reasoning-effort != 'none'")


def clock_from_args(parser, args):
    if args.reasoning_effort == "none":
        if args.avoid is not None or args.longest_unit_s is not None:
            parser.error("--avoid and --longest-unit-s are only for Thinking On")
        return None
    if args.avoid is None or args.longest_unit_s is None:
        parser.error("Thinking On requires --avoid and --longest-unit-s")
    try:
        return StageClock(args.avoid, args.longest_unit_s)
    except ValueError as exc:
        parser.error(str(exc))


def run_stage(args, clock, run, *, newline=False):
    artifact = {}
    void = None
    try:
        run(args, clock, artifact)
    except StageVoid as exc:
        void = exc
        artifact["void"] = {"reason": str(exc), **exc.receipt, "request_intervals_utc_ms": clock.intervals}
    if clock is not None:
        artifact.update(avoid=clock.avoid, longest_unit_s=clock.longest_unit_s,
                        held_seconds=round(clock.held_seconds, 6))
    with open(args.out, "w", encoding="utf-8") as file:
        json.dump(artifact, file, indent=2)
        if newline:
            file.write("\n")
    if void is not None:
        print(f"VOID: {void}; evidence saved -> {args.out}", flush=True)
        raise SystemExit(STAGE_VOID_EXIT)
    print(f"Saved -> {args.out}", flush=True)


def context_seed(size: int, followup: bool, repeat: int) -> int:
    return 1000 + 100 * CONTEXT_SIZES.index(size) + 10 * followup + repeat


def concurrency_seed(users: int, slot: int) -> int:
    return 10000 + 1000 * users + slot


def decoding_from_manifest(manifest: dict) -> dict:
    decoding = {key: manifest["decoding"][key] for key in ("temperature", "top_p")}
    if not all(type(value) in (int, float) and math.isfinite(value) for value in decoding.values()):
        raise ValueError("Invalid Stage 3 sampling settings in quality manifest")
    if not (decoding["temperature"] > 0 and 0 < decoding["top_p"] <= 1):
        raise ValueError("Stage 3 Thinking On requires positive temperature and top_p in (0,1]")
    return decoding


def sampled_metadata(effort: str) -> dict:
    if effort == "none":
        return {}
    path = Path(__file__).with_name("results") / f"quality_v1_6_protocol_{effort}.json"
    manifest = loads_strict_json(path.read_text(encoding="utf-8"))
    if manifest["decoding"]["reasoning_effort"] != effort:
        raise ValueError("Stage 3 quality manifest effort mismatch")
    return {"speed_protocol_version": SPEED_PROTOCOL_VERSION, "decoding": decoding_from_manifest(manifest)}


MUSE_COLD_CACHED_TOKENS = 68


def cold_cache_counts(is_muse: bool) -> tuple[int, ...]:
    return (0, MUSE_COLD_CACHED_TOKENS) if is_muse else (0,)


_CACHE_SALT_CHECK_LOCATIONS = ("Kitchen shelves", "Pantry cabinets", "Storeroom racks")
CACHE_SALT_CHECK_ROUNDS = len(_CACHE_SALT_CHECK_LOCATIONS)


def valid_cache_salt_round(prompt_tokens: int, first: int, same_salt: int, different_salt: int) -> bool:
    return first == different_salt == 0 and MUSE_COLD_CACHED_TOKENS < same_salt < prompt_tokens


def check_cache_salt(url, model, *, api_key=None) -> tuple[str, dict[str, list[dict[str, int]]]]:
    """Check salt isolation on an exclusive server; return a fresh namespace and public counts."""
    exclusive = "Keep the server exclusive: no other clients from this check to the end of the run."
    namespace = uuid4().hex
    inventory = ("Keep this inventory in order: copper kettles, linen towels, glass jars, maple trays.\n" * 24
                 + "Name one item from the inventory.")
    rounds = []
    summaries = []
    for n, location in enumerate(_CACHE_SALT_CHECK_LOCATIONS, 1):
        messages = [{"role": "user", "content": f"{location} hold this inventory.\n{inventory}"}]
        counts = {}
        for label, key in (("first", "a"), ("same_salt", "a"), ("different_salt", "b")):
            try:
                result = sse_chat(url, model, messages, 4, extra={
                    "reasoning_effort": "none", "ignore_eos": True, "cache_salt": f"{namespace}:check:{n}:{key}",
                }, api_key=api_key, timeout=5, allow_empty_completion=True)
            except (RuntimeError, OSError) as exc:
                raise RuntimeError(f"Stage 3 cache_salt preflight could not complete: {exc}. {exclusive}") from exc
            counts[label] = result["timings"]["cached_prefix_tokens"]
            if label == "same_salt":
                counts["prompt_tokens"] = result["prompt_tokens"]
        rounds.append(counts)
        summaries.append(f"round={n}: first={counts['first']}, same-salt={counts['same_salt']}, "
                         f"different-salt={counts['different_salt']} (prompt_tokens={counts['prompt_tokens']})")
    receipt = "; ".join(summaries)
    if not all(valid_cache_salt_round(**counts) for counts in rounds):
        raise RuntimeError(f"Stage 3 cache_salt preflight failed: expected a real same-salt hit and cold first and different-salt requests in every round; {receipt}. {exclusive}")
    print(f"[stage3 cache_salt] {receipt}. {exclusive}", flush=True)
    return namespace, {"rounds": rounds}


def is_cut(finish_reason: str, generated_tokens: int, budget: int) -> bool:
    return finish_reason == "length" or generated_tokens == budget


def is_short_answer(trial: dict) -> bool:
    """Classify a sampled 256-token workload or context trial, not a diagnostic probe."""
    return not trial["cut"] and trial["finish_reason"] == "stop" and trial["completion_tokens"] < MIN_VISIBLE_ANSWER_TOKENS


def sampled_chat(url, model, messages, max_tokens, *, extra, decoding, seed, clock,
                 allow_short_answer=False, **kwargs):
    budget = max_tokens + extra["max_reasoning_tokens"]
    start = utc_ms()
    try:
        result = sse_chat(url, model, messages, max_tokens, extra={**extra, **decoding, "seed": seed},
                          sampled_trial=True, **kwargs)
    finally:
        end = utc_ms()
        clock.intervals[seed] = (start, end)
        clock.check_request(seed, start, end)
    print(f"[stage3 trial seed={seed}] start_utc_ms={start} end_utc_ms={end} mode={result['timings']['mode']}", flush=True)
    if len(messages) == 1:
        cached = result["timings"]["cached_prefix_tokens"]
        if cached not in cold_cache_counts(model.startswith("muse")):
            raise RuntimeError(f"Stage 3 cold trial seed={seed}: unexpected cached_prefix_tokens={cached}")
    result.update(seed=seed, start_utc_ms=start, end_utc_ms=end)
    result["generated_tokens"] = result["timings"]["completion_tokens"]
    result["cut"] = is_cut(result["finish_reason"], result["generated_tokens"], budget)
    if not result["cut"]:
        minimum = 0 if allow_short_answer else MIN_VISIBLE_ANSWER_TOKENS if max_tokens == 256 else 1
        if not minimum <= result["completion_tokens"] <= 16384:
            raise RuntimeError(f"Stage 3 trial seed={seed}: natural stop requires {minimum}..16384 visible tokens")
    return result


def metric(value, format_spec: str) -> str:
    return "not reached" if value is None else format(value, format_spec)


def summarize_arm(trials: list[dict]) -> dict:
    """Rank cuts and short answers last without using their partial timings."""
    cut_count = sum(trial["cut"] for trial in trials)
    complete = [trial for trial in trials if not trial["cut"] and not is_short_answer(trial)]
    result = {"cut_count": cut_count, "short_answer_count": len(trials) - cut_count - len(complete)}
    for key, values, reverse in (
        ("effective_tps", [1000 * t["completion_tokens"] / t["total_ms"] for t in complete], True),
        ("ttft_ms", [t["ttft_ms"] for t in complete], False),
        ("decode_tps", [t["decode_tps"] for t in complete], True),
    ):
        result[key] = sorted(values, reverse=reverse)[1] if len(values) >= 2 else None
    return result
