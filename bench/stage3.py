"""Local Stage 3 sampled decoding and trial evidence (not Stage 2 or Stage 4)."""

import math
import time
from pathlib import Path
from time import monotonic, sleep

from sse_reader import loads_strict_json, sse_chat

SPEED_PROTOCOL_VERSION = 2
WORKLOAD_SEEDS = dict(zip(("code_python", "code_rust", "chat_tech", "json_struct", "agentic_edit"), range(101, 106)))
PREFILL_SEEDS = {512: 201, 1024: 202, 2048: 203, 4096: 204}
PREFIX_SEEDS = {"turn1": 301, "turn2": 302}
CONTEXT_SIZES = (1024, 8192, 32768)
TRIAL_FIELDS = ("completion_tokens", "reasoning_tokens", "ttft_ms", "decode_tps", "total_ms", "finish_reason")
SAMPLED_TRIAL_FIELDS = ("seed", "generated_tokens", "cut")


class StageHold:
    """Wait for an external clock gate only between independent counted units."""

    def __init__(self, path: str | None):
        self.path = Path(path) if path is not None else None
        self.seconds = 0.0

    def before(self, unit: str) -> None:
        if self.path is None or not self.path.exists():
            return
        start = monotonic()
        print(f"[stage3 hold unit={unit}] start_unix_ns={time.time_ns()}", flush=True)
        while self.path.exists():
            sleep(0.25)
        elapsed = monotonic() - start
        self.seconds += elapsed
        print(f"[stage3 hold unit={unit}] end_unix_ns={time.time_ns()} held_seconds={elapsed:.6f}", flush=True)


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


def is_cut(finish_reason: str, generated_tokens: int, budget: int) -> bool:
    return finish_reason == "length" or generated_tokens == budget


def sampled_chat(url, model, messages, max_tokens, *, extra, decoding, seed, **kwargs):
    budget = max_tokens + extra["max_reasoning_tokens"]
    print(f"[stage3 trial seed={seed}] start_unix_ns={time.time_ns()}", flush=True)
    result = sse_chat(url, model, messages, max_tokens, extra={**extra, **decoding, "seed": seed},
                      sampled_trial=True, **kwargs)
    print(f"[stage3 trial seed={seed}] end_unix_ns={time.time_ns()} mode={result['timings']['mode']}", flush=True)
    result["seed"] = seed
    result["generated_tokens"] = result["timings"]["completion_tokens"]
    result["cut"] = is_cut(result["finish_reason"], result["generated_tokens"], budget)
    if not result["cut"]:
        minimum = 80 if max_tokens == 256 else 1
        if not minimum <= result["completion_tokens"] <= 16384:
            raise RuntimeError(f"Stage 3 trial seed={seed}: natural stop requires {minimum}..16384 visible tokens")
    return result


def metric(value, format_spec: str) -> str:
    return "not reached" if value is None else format(value, format_spec)


def summarize_arm(trials: list[dict]) -> dict:
    """Rank cuts last without inventing a numeric value for them."""
    complete = [trial for trial in trials if not trial["cut"]]
    result = {"cut_count": len(trials) - len(complete)}
    for key, values, reverse in (
        ("effective_tps", [1000 * t["completion_tokens"] / t["total_ms"] for t in complete], True),
        ("ttft_ms", [t["ttft_ms"] for t in complete], False),
        ("decode_tps", [t["decode_tps"] for t in complete], True),
    ):
        result[key] = sorted(values, reverse=reverse)[1] if len(values) >= 2 else None
    return result
