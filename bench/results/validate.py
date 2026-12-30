#!/usr/bin/env python3
"""Validate bench/results/v1.json and verify all committed artifact SHA-256 digests."""
import hashlib
import json
import math
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "bench/results/v1.json"

_BENCH_DIR = str(ROOT / "bench")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)
from sse_reader import loads_strict_json, mode_setup, timings_mode_family  # noqa: E402
from stage3 import (CACHE_SALT_CHECK_ROUNDS, CONTEXT_SIZES, PREFILL_SEEDS, PREFIX_SEEDS, SPEED_PROTOCOL_VERSION,
                    WORKLOAD_SEEDS, StageClock, cold_cache_counts, concurrency_seed, context_seed,
                    decoding_from_manifest, is_cut, is_short_answer, valid_cache_salt_round)  # noqa: E402


def load_strict_json_file(path: Path, ctx: str):
    try:
        return loads_strict_json(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{ctx}: invalid JSON ({exc})") from exc

PROFILES = {
    "muse1": ("muse", 1, "local"),
    "muse2": ("muse", 2, "switch"),
    "muse4": ("muse", 4, "switch"),
    "deep4-switch": ("deep", 4, "switch"),
    "deep4-ring": ("deep", 4, "ring"),
}
STATUSES = {"ready", "tuning", "planned"}
EFFORTS = {"none", "low", "medium", "high", "xhigh", "max", "adaptive", "enabled"}
MODEL_EFFORTS = {
    "muse": {"none", "low", "medium", "high", "xhigh"},
    "deep": {"none", "enabled"},
}
CLOUD_PROVIDERS = {"OpenAI", "Anthropic", "Google"}
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9.-]*\Z")
WORKLOADS = set(WORKLOAD_SEEDS)
SUITES = {"gsm8k", "humaneval", "mmlu_pro", "ifeval", "gpqa", "livecodebench"}
FIRE_SUITES = ("mmlu_pro", "gpqa", "livecodebench", "ifeval")
ISO_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\Z")
HEX64 = re.compile(r"^[0-9a-f]{64}\Z")
HEX40 = re.compile(r"^[0-9a-f]{40}\Z")
ZERO_SHA = "0" * 40
# Server keeps a context reserve before capping completions (Muse 32 tokens, DeepSeek 16);
# use one conservative 32-token reserve across both families so declared budgets always fit.
MAX_SEQ_SERVER_RESERVE = 32
URL_RE = re.compile(r"^https://\S+\Z")
LOOPBACK_URL_RE = re.compile(r"^http://(?:127\.0\.0\.1|localhost)(?::\d+)?\Z")

V15_MANIFEST_SHAS = {
    "none": "fb5f9e202a1b786993ec1c7efe5acb4b2bf33ea5175d865122de8ddb405e8e82",
    "adaptive": "04ba8b27cc13f6629f292882b337d555fea816035b75aea3d5bb2d44251dc833",
    "enabled": "550c13ef23bf0930337820447cd94ddce66a31fcac59ebb1e44842da138f8e51",
    "high": "d631f1421676692df687e02f1a0d756074da9f6361273f4efa3d563651f15ae8",
    "low": "0132936ff952773395ec96884e53382e42cbda22132f581ddacb8203efbb7387",
    "max": "6e2ec1ed1c40a9d5c5ee98a9225bf1b3cb64993b1c9d53d1e16717af82b89170",
    "medium": "201b64724d3e2769eb31dee2daaf2d088c9e49669614ad21f39e4386b20f8a43",
    "xhigh": "20c26657da6b50df8e33ad1d141ecabb3c559a6da95d79b183bfafc537d44f88",
}

V16_MANIFEST_SHAS = {
    "none": "07bdb6ca49329d68eedbbf0d158c55301b8654ce741f6b3f64c421c794d84cfe",
    "adaptive": "92c2404261bc0ca054d621da824ea3b1862ace718598a19dd8509f72053e3346",
    "enabled": "65ffdbee41dafea26854f9e1469e2d1d217dc10d983c02de125184ef5728cbb7",
    "high": "d1d5644ede96c2822244859a73f61b5bf152400a39d45746a40b72c7dcf4e4cd",
    "low": "4285d544b5e6baee6fce75d4dac14f789a483a79a48727bec1185c3ca0345509",
    "max": "78d151ecc52b98af3b5eb4a7e34f30d7d7e835590939cb69b83086ff9d7bcb93",
    "medium": "1a54ad4942d6ee484b5fe3eb5be6717fcfa4f33d8ab062ee2c94b4ebff5c1fc1",
    "xhigh": "30bdc60cb166d81032305e107a0bce7510373bdf0744564ba7adf00dbd77cfa8",
}
LOCAL_MANIFEST_SHAS = {"quality_v1_5": V15_MANIFEST_SHAS, "quality_v1_6": V16_MANIFEST_SHAS}

# Add the in-flight 1214 Thinking On and Muse low/medium evals in their publication PRs only; then this list is closed.
V15_ACCEPTED_EVALS = {
    "426c27ed984b0671b722c4ffb4b03f3c37d50768615f569b1d811ae3ea8b76e5",  # deep4-switch 1214 Thinking Off
    "cf838ca509868294d88b5d8ea084fde1fc378dda31356d5f99e5f59ea30f36a8",  # muse1-low frozen v1.5
    "b914d2ea75bdd5b9a4ae18c16c52144485690a6c6feffa3b0d46bf879e19f9ed",  # muse1-medium frozen v1.5
    "a2e2827c76318cce177d1a11de952f73c610a0da337cc3b7fd1e4b13495c6ee9",  # deep4-switch-enabled frozen v1.5
}

MAX_SHORT_TEXT = 128

# Declarative typed schema for every allowed field of every local and cloud artifact container.
# Primitive types: "int" (strict int), "number" (finite int/float, not bool),
# "bool" (strict bool), "short_text" (str <= MAX_SHORT_TEXT chars), "score_pair" ([int, int]).
# Container types: ("schema", name), ("dict_of", name), ("dict_of_prim", prim),
# ("list_of", name).
ARTIFACT_SCHEMAS = {
    "artifact_ref": {
        "artifact": "short_text",
        "sha256": "short_text",
    },
    "reasoning_usage": {
        "requests": "int",
        "reported": "int",
        "nonzero": "int",
        "total_tokens": "int",
        "max_tokens": "int",
    },
    "token_usage": {
        "requests": "int",
        "reported": "int",
        "input_tokens": "int",
        "output_tokens": "int",
        "max_input_tokens": "int",
    },
    "fire_suites_text": {sk: "short_text" for sk in FIRE_SUITES},
    "fire_suites_int": {sk: "int" for sk in FIRE_SUITES},
    "fire_suites_number": {sk: "number" for sk in FIRE_SUITES},
    "local_scores": {sk: "score_pair" for sk in ("mmlu_pro", "gpqa", "livecodebench", "ifeval", "gsm8k", "humaneval")},
    "cloud_scores": {sk: "score_pair" for sk in FIRE_SUITES},
    "solve_time": {
        "clock": "short_text",
        "requests": "int",
        "reported": "int",
        "total_ms": "number",
        "mean_ms": "number",
        "median_ms": "number",
        "p90_ms": "number",
        "by_suite_mean_ms": ("schema", "fire_suites_number"),
    },
    "index_v1": {
        "protocol_sha256": "short_text",
        "weights_revision": "short_text",
        "quantization": "short_text",
    },
    "stage1": {
        "label": "short_text",
        "model": "short_text",
        "mode": "short_text",
        "topology": "short_text",
        "reasoning_effort": "short_text",
        "temperature": "number",
        "engine_revision": "short_text",
        "gsm8k_correct": "int",
        "gsm8k_total": "int",
        "humaneval_pass": "int",
        "humaneval_total": "int",
        "exact_match_ar": "bool",
        "parity_matched": "int",
        "parity_total": "int",
        "parity_tokens": "int",
        "total_completion_tokens": "int",
        "total_decode_s": "number",
        "sustained_tok_per_sec": "number",
        "avg_tok_per_round": "number",
        "avg_draft_ms": "number",
        "avg_verify_ms": "number",
        "saguaro_hits": "int",
        "saguaro_misses": "int",
        "saguaro_hit_rate_pct": "number",
    },
    "eval": {
        "label": "short_text",
        "model": "short_text",
        "mode": "short_text",
        "topology": "short_text",
        "reasoning_effort": "short_text",
        "engine_revision": "short_text",
        "stage1": ("schema", "artifact_ref"),
        "scores": ("schema", "local_scores"),
        "truncated_count": ("schema", "fire_suites_int"),
        "reasoning_usage": ("schema", "reasoning_usage"),
        "token_usage": ("schema", "token_usage"),
        "task_ids_sha256": ("schema", "fire_suites_text"),
        "solve_time": ("schema", "solve_time"),
        "protocol_sha256": "short_text",
        "index_v1": ("schema", "index_v1"),
        "gsm8k_correct": "int",
        "gsm8k_total": "int",
        "humaneval_pass": "int",
        "humaneval_total": "int",
        "exact_match_ar": "bool",
        "parity_matched": "int",
        "parity_total": "int",
    },
    "timings": {
        "mode": "short_text",
        "prompt_tokens": "int",
        "cached_prefix_tokens": "int",
        "completion_tokens": "int",
        "prefill_ms": "number",
        "decode_ms": "number",
        "tok_per_sec": "number",
        "rounds": "int",
        "avg_tok_per_round": "number",
        "draft_ms_avg": "number",
        "verify_ms_avg": "number",
        "saguaro_hits": "int",
        "saguaro_misses": "int",
    },
    "workload": {
        "prompt_tokens": "int",
        "completion_tokens": "int",
        "reasoning_tokens": "int",
        "ttft_ms": "number",
        "total_ms": "number",
        "decode_tps": "number",
        "finish_reason": "short_text",
        "timings": ("schema", "timings"),
    },
    "prefill": {
        "prompt_tokens": "int",
        "cached_prefix_tokens": "int",
        "completion_tokens": "int",
        "finish_reason": "short_text",
        "ttft_ms": "number",
        "prefill_ms": "number",
        "prefill_tps": "number",
    },
    "prefix_cache": {
        "turn1_ttft_ms": "number",
        "turn2_ttft_ms": "number",
        "turn1_prompt_tokens": "int",
        "turn2_prompt_tokens": "int",
        "turn1_completion_tokens": "int",
        "turn2_completion_tokens": "int",
        "turn1_finish_reason": "short_text",
        "turn2_finish_reason": "short_text",
        "turn1_reasoning_tokens": "int",
        "turn2_reasoning_tokens": "int",
        "turn2_cached_tokens": "int",
        "speedup_x": "number",
    },
    "concurrency": {
        "users": "int",
        "total_tokens": "int",
        "wall_s": "number",
        "agg_tps": "number",
        "per_user_tps": "number",
        "avg_ttft_ms": "number",
        "avg_acc": "number",
        "avg_draft_ms": "number",
        "avg_verify_ms": "number",
    },
    "sweep_trial": {
        "prompt_id": "short_text",
        "prompt_tokens": "int",
        "cached_prefix_tokens": "int",
        "completion_tokens": "int",
        "reasoning_tokens": "int",
        "ttft_ms": "number",
        "decode_tps": "number",
        "total_ms": "number",
        "finish_reason": "short_text",
    },
    "sweep_size": {
        "fresh": ("list_of", "sweep_trial"),
        "followup": ("list_of", "sweep_trial"),
    },
    "context_sweep": {
        "setup": "short_text",
        "topology": "short_text",
        "model": "short_text",
        "mode": "short_text",
        "engine_revision": "short_text",
        "max_seq": "int",
        "output_budget": "int",
        "reasoning_effort": "short_text",
        "max_reasoning_tokens": "int",
        "sizes": ("dict_of", "sweep_size"),
    },
    "speed": {
        "label": "short_text",
        "url": "short_text",
        "model": "short_text",
        "topology": "short_text",
        "engine_revision": "short_text",
        "max_seq": "int",
        "reasoning_effort": "short_text",
        "max_reasoning_tokens": "int",
        "conc_tokens": "int",
        "workloads": ("dict_of", "workload"),
        "avg_decode_tps": "number",
        "prefill": ("dict_of", "prefill"),
        "prefix_cache": ("schema", "prefix_cache"),
        "concurrency": ("dict_of", "concurrency"),
        "context_sweep": ("schema", "context_sweep"),
    },
    "stage4_req": {
        "slot": "int",
        "prompt_id": "short_text",
        "prompt_tokens": "int",
        "cached_prefix_tokens": "int",
        "completion_tokens": "int",
        "reasoning_tokens": "int",
        "ttft_ms": "number",
        "decode_tps": "number",
        "total_ms": "number",
        "finish_reason": "short_text",
        "ok": "bool",
    },
    "stage4_repeat": {
        "repeat": "int",
        "requests": ("list_of", "stage4_req"),
        "wall_ms": "number",
    },
    "stage4_level": {
        "status": "short_text",
        "source": "short_text",
        "repeats": ("list_of", "stage4_repeat"),
        "recheck_initial_repeats": ("list_of", "stage4_repeat"),
        "rechecked": "bool",
        "reason": "short_text",
        "confirmed": "bool",
    },
    "stage4_size": {
        "levels": ("dict_of", "stage4_level"),
        "peak_concurrency": "int",
        "peak_confirmed": "bool",
        "stop_reason": "short_text",
    },
    "stage4": {
        "version": "int",
        "setup": "short_text",
        "model": "short_text",
        "topology": "short_text",
        "engine_revision": "short_text",
        "output_budget": "int",
        "reasoning_effort": "short_text",
        "max_seq": "int",
        "max_concurrent_slots": "int",
        "stop_rule": "short_text",
        "sizes": ("dict_of", "stage4_size"),
    },
    "cloud_eval": {
        "model_id": "short_text",
        "model_version": "short_text",
        "reasoning_effort": "short_text",
        "access_path": "short_text",
        "tools_enabled": "bool",
        "web_search_enabled": "bool",
        "measured_at": "short_text",
        "protocol_sha256": "short_text",
        "scores": ("schema", "cloud_scores"),
        "task_ids_sha256": ("schema", "fire_suites_text"),
        "reasoning_usage": ("schema", "reasoning_usage"),
        "token_usage": ("schema", "token_usage"),
        "solve_time": ("schema", "solve_time"),
    },
    "cloud_speed_trial": {
        "prompt_id": "short_text",
        "prompt_tokens": "int",
        "completion_tokens": "int",
        "reasoning_tokens": "int",
        "delivery": "short_text",
        "token_source": "short_text",
        "ttft_ms": "number",
        "decode_tps": "number",
        "total_ms": "number",
        "finish_reason": "short_text",
    },
    "cloud_speed_size": {
        "fresh": ("list_of", "cloud_speed_trial"),
    },
    "cloud_speed": {
        "model_id": "short_text",
        "model_version": "short_text",
        "reasoning_effort": "short_text",
        "access_path": "short_text",
        "tools_enabled": "bool",
        "web_search_enabled": "bool",
        "measured_at": "short_text",
        "output_budget": "int",
        "sizes": ("dict_of", "cloud_speed_size"),
    },
}

SAMPLED_TRIAL_SCHEMA = {
    "completion_tokens": "int",
    "reasoning_tokens": "int",
    "finish_reason": "short_text",
    "ttft_ms": "nullable_number",
    "decode_tps": "nullable_number",
    "total_ms": "number",
    "seed": "int",
    "generated_tokens": "int",
    "cut": "bool",
    "start_utc_ms": "int",
    "end_utc_ms": "int",
}
STAGE_CLOCK_SCHEMA = {
    "avoid": "short_text",
    "longest_unit_s": "int",
    "held_seconds": "nonnegative_number",
}
SAMPLED_METADATA_SCHEMA = {
    **STAGE_CLOCK_SCHEMA,
    "speed_protocol_version": "int",
    "decoding": ("schema", "stage3_decoding"),
    "cache_salt_check": ("schema", "stage3_cache_salt_check"),
    "max_reasoning_tokens": "int",
    "short_answer_count": "int",
}
ARTIFACT_SCHEMAS.update({
    "stage3_decoding": {"temperature": "number", "top_p": "number"},
    "stage3_cache_salt_check": {"rounds": ("list_of", "stage3_cache_salt_round")},
    "stage3_cache_salt_round": {"prompt_tokens": "int", "first": "int", "same_salt": "int", "different_salt": "int"},
    "sampled_workload": {**ARTIFACT_SCHEMAS["workload"], **SAMPLED_TRIAL_SCHEMA},
    "sampled_prefill": {**ARTIFACT_SCHEMAS["prefill"], **SAMPLED_TRIAL_SCHEMA},
    "sampled_prefix_cache": {
        **ARTIFACT_SCHEMAS["prefix_cache"],
        **{f"{turn}_{key}": kind for turn in PREFIX_SEEDS for key, kind in SAMPLED_TRIAL_SCHEMA.items()},
        "speedup_x": "nullable_number",
        "turn1_cached_tokens": "int",
    },
    "sampled_concurrency_trial": {"prompt_tokens": "int", "cached_prefix_tokens": "int", **SAMPLED_TRIAL_SCHEMA},
    "sampled_concurrency": {
        **ARTIFACT_SCHEMAS["concurrency"],
        "avg_ttft_ms": "nullable_number",
        "per_user_tps": "nullable_number",
        "trials": ("list_of", "sampled_concurrency_trial"),
    },
    "sampled_sweep_trial": {**ARTIFACT_SCHEMAS["sweep_trial"], **SAMPLED_TRIAL_SCHEMA},
    "sampled_sweep_size": {"fresh": ("list_of", "sampled_sweep_trial"), "followup": ("list_of", "sampled_sweep_trial")},
    "sampled_context_sweep": {
        **ARTIFACT_SCHEMAS["context_sweep"],
        **SAMPLED_METADATA_SCHEMA,
        "sizes": ("dict_of", "sampled_sweep_size"),
    },
    "sampled_speed": {
        **ARTIFACT_SCHEMAS["speed"],
        **SAMPLED_METADATA_SCHEMA,
        "workloads": ("dict_of", "sampled_workload"),
        "avg_decode_tps": "nullable_number",
        "prefill": ("dict_of", "sampled_prefill"),
        "prefix_cache": ("schema", "sampled_prefix_cache"),
        "concurrency": ("dict_of", "sampled_concurrency"),
        "context_sweep": ("schema", "sampled_context_sweep"),
    },
})

ARTIFACT_SCHEMAS["grader_environment"] = {
    "langdetect": "short_text",
    "langdetect_seed": "int",
    "nltk": "short_text",
    "nltk_tokenizer": "short_text",
}
ARTIFACT_SCHEMAS["raw_answers"] = {"count": "int", "sha256": "short_text"}
ARTIFACT_SCHEMAS["reply_tallies"] = {
    "modes": ("dict_of_prim", "int"),
    "finish_reasons": ("dict_of_prim", "int"),
    "seeded_requests": "int",
}
ARTIFACT_SCHEMAS["eval_v16"] = {
    **ARTIFACT_SCHEMAS["eval"],
    "grader_environment": ("schema", "grader_environment"),
    "raw_answers": ("schema", "raw_answers"),
    "reply_tallies": ("schema", "reply_tallies"),
}


# Optional schema keys allowed to be absent in check_artifact_schema, with the reason for each.
# Conditional presence (max_reasoning_tokens with thinking, status-specific Stage 4 level fields,
# streamed vs buffered cloud timing fields) is enforced immediately after by the stage checks.
OPTIONAL_ARTIFACT_KEYS: dict[str, dict[str, str]] = {
    "speed": {
        "max_reasoning_tokens": "needed iff reasoning_effort != 'none'",
    },
    "context_sweep": {
        "max_reasoning_tokens": "needed iff reasoning_effort != 'none'",
    },
    "sampled_speed": {
        "short_answer_count": "may be omitted only if no workload ended short",
        "cache_salt_check": "required for version 3 only",
    },
    "sampled_context_sweep": {
        "short_answer_count": "may be omitted only if no context trial ended short",
        "cache_salt_check": "required for version 3 only",
    },
    "sampled_concurrency_trial": {
        "cached_prefix_tokens": "required for version 3 by check_speed_run",
    },
    "sampled_prefix_cache": {
        "turn1_cached_tokens": "required for version 3 by check_speed_run",
    },
    "stage4": {
        "stop_rule": "present only on useful_v1.1 sweeps",
    },
    "stage4_level": {
        "source": "level 1 context_sweep_anchor only",
        "repeats": "tested status='ok' levels (c > 1) only",
        "recheck_initial_repeats": "rechecked status='ok' levels only",
        "rechecked": "rechecked status='ok' levels only",
        "reason": "status='capacity_exceeded' levels only",
        "confirmed": "status='capacity_exceeded' levels only",
    },
    "cloud_eval": {
        "solve_time": "optional in cloud eval protocol",
    },
    "cloud_speed_trial": {
        "ttft_ms": "streamed delivery only (omitted on buffered)",
        "decode_tps": "streamed delivery only (omitted on buffered)",
    },
}

# Exact SHA-256 digests of legacy published cloud speed files predating finish_reason.
LEGACY_CLOUD_SPEED_NO_FINISH_REASON_SHAS = frozenset({
    "f8fc6825c3eef2dc99851a5dbc2cbbe58d334ba3a91bab19b3544a8195eeaee8",  # claude-haiku-5-5-none/speed.json
})

# Published cloud eval.json (28/29) and claude-haiku-5-5-none speed.json (1/29) carry per-stage
# measured_at timestamps that differ from the single cloud_v1.json entry measured_at.
CLOUD_SHARED_FIELD_EXCEPTIONS = frozenset({"measured_at"})

ALLOWED_EVAL_KEYS = set(ARTIFACT_SCHEMAS["eval"])
ALLOWED_SPEED_KEYS = set(ARTIFACT_SCHEMAS["speed"])
ALLOWED_STAGE1_KEYS = set(ARTIFACT_SCHEMAS["stage1"])
ALLOWED_SWEEP_KEYS = set(ARTIFACT_SCHEMAS["context_sweep"])
ALLOWED_SWEEP_TRIAL_KEYS = set(ARTIFACT_SCHEMAS["sweep_trial"])
ALLOWED_TIMINGS_KEYS = set(ARTIFACT_SCHEMAS["timings"])
ALLOWED_STAGE4_KEYS = set(ARTIFACT_SCHEMAS["stage4"])
ALLOWED_STAGE4_SIZE_KEYS = set(ARTIFACT_SCHEMAS["stage4_size"])
ALLOWED_STAGE4_LEVEL_KEYS = set(ARTIFACT_SCHEMAS["stage4_level"])
ALLOWED_STAGE4_REPEAT_KEYS = set(ARTIFACT_SCHEMAS["stage4_repeat"])
ALLOWED_STAGE4_REQ_KEYS = set(ARTIFACT_SCHEMAS["stage4_req"])


def _check_prim(val, prim: str, ctx: str):
    if prim == "int":
        req(type(val) is int, f"{ctx}: expected int, got {type(val).__name__}")
    elif prim in ("number", "nullable_number", "nonnegative_number"):
        req((prim == "nullable_number" and val is None) or (type(val) in (int, float) and math.isfinite(val)),
            f"{ctx}: expected finite number, got {type(val).__name__}")
        if prim == "nonnegative_number":
            req(val >= 0, f"{ctx}: must be non-negative")
    elif prim == "bool":
        req(type(val) is bool, f"{ctx}: expected bool, got {type(val).__name__}")
    elif prim == "short_text":
        req(isinstance(val, str) and len(val) <= MAX_SHORT_TEXT,
            f"{ctx}: expected short text (<= {MAX_SHORT_TEXT} chars), got {type(val).__name__}")
    elif prim == "score_pair":
        req(isinstance(val, list) and len(val) == 2 and type(val[0]) is int and type(val[1]) is int,
            f"{ctx}: expected [int, int], got {type(val).__name__}")
    else:
        raise ValueError(f"{ctx}: unknown primitive type {prim!r}")


def check_artifact_schema(
    obj,
    schema_name: str,
    ctx: str,
    *,
    extra_optional: dict[str, frozenset[str]] | None = None,
):
    """Validate that an artifact object has all required keys, no unknown keys, and every value matches its declared type."""
    schema = ARTIFACT_SCHEMAS[schema_name]
    optional = set(OPTIONAL_ARTIFACT_KEYS.get(schema_name, ()))
    if extra_optional and schema_name in extra_optional:
        optional |= extra_optional[schema_name]
    req(isinstance(obj, dict), f"{ctx}: expected object ({schema_name}), got {type(obj).__name__}")
    extra = sorted(set(obj) - set(schema))
    req(not extra, f"{ctx}: unexpected keys {extra}")
    missing = sorted(set(schema) - set(obj) - optional)
    req(not missing, f"{ctx}: missing required keys {missing}")
    for k, val in obj.items():
        spec = schema[k]
        fctx = f"{ctx}.{k}"
        if isinstance(spec, str):
            _check_prim(val, spec, fctx)
        elif spec[0] == "schema":
            check_artifact_schema(val, spec[1], fctx, extra_optional=extra_optional)
        elif spec[0] == "dict_of":
            req(isinstance(val, dict), f"{fctx}: expected object, got {type(val).__name__}")
            for subk, subv in val.items():
                _check_prim(subk, "short_text", f"{fctx} key")
                check_artifact_schema(subv, spec[1], f"{fctx}.{subk}", extra_optional=extra_optional)
        elif spec[0] == "dict_of_prim":
            req(isinstance(val, dict), f"{fctx}: expected object, got {type(val).__name__}")
            for subk, subv in val.items():
                _check_prim(subk, "short_text", f"{fctx} key")
                _check_prim(subv, spec[1], f"{fctx}.{subk}")
        elif spec[0] == "list_of":
            req(isinstance(val, list), f"{fctx}: expected list, got {type(val).__name__}")
            for idx, item in enumerate(val):
                check_artifact_schema(item, spec[1], f"{fctx}[{idx}]", extra_optional=extra_optional)
        else:
            raise ValueError(f"{fctx}: unknown schema spec {spec!r}")


def check_local_eval_schema(artifact, ctx: str):
    digest = artifact.get("protocol_sha256") if isinstance(artifact, dict) else None
    schema = "eval_v16" if digest in V16_MANIFEST_SHAS.values() else "eval"
    check_artifact_schema(artifact, schema, ctx)


def check_shared_fields(
    expected: dict,
    actual: dict,
    ctx: str,
    *,
    skip: frozenset[str] = frozenset(),
):
    """Every top-level field present in both expected (registry/parent) and actual (artifact) must be equal."""
    for field in sorted((set(expected) & set(actual)) - skip):
        req(
            type(actual[field]) is type(expected[field]) and actual[field] == expected[field],
            f"{ctx}: artifact mismatch {field}",
        )


def resolve_repo_artifact(rel: str, ctx: str) -> Path:
    req(isinstance(rel, str) and len(rel) > 0 and not rel.startswith("/") and ".." not in Path(rel).parts,
        f"{ctx}: bad artifact path {rel!r}")
    root_resolved = ROOT.resolve()
    cur = ROOT
    for part in Path(rel).parts:
        cur = cur / part
        req(not cur.is_symlink(), f"{ctx}: artifact path must not traverse symlink ({rel})")
    req(cur.is_file(), f"{ctx}: missing artifact {rel}")
    req(cur.resolve().is_relative_to(root_resolved), f"{ctx}: artifact escapes repo root ({rel})")
    return cur

# Exact (eval_sha256, speed_sha256, max_off_nonzero_reasoning) tuples for published local ready
# pairs grandfathered before quality_v1_5 and strict per-stage engine_revision/stage1 fields.
# Applies only to profiles that are "ready" in main today (muse1, muse2, muse4) with their
# exact unmodified published pair; replacing either artifact requires the full pair to satisfy
# a current or frozen v1.5 local manifest and all strict checks without exception.
LEGACY_PUBLISHED_READY_PAIRS = {
    ("muse1", "19644d7eb970eb057a24af1583e890b7ed9a3726"): (
        "a3c712b903ef563d7423263a9bd93f81ae2cd13818a898aef26d8dbf53e73dd2",
        "b4676dcc705b591d9ceb4c8937383c6566c6cc95d99e18ffac212c2d7abe1bcd",
        0,
    ),
    ("muse2", "759188b9b1426bfe65225f4703b2a4f27db499d1"): (
        "232ec4394a71254de91b72c8fbaf87519e1d37c5abce061dbde084e09489dea3",
        "be981238a91c77a59c438640ea730e506985afef50085398b552242d757f6a9c",
        5,
    ),
    ("muse4", "b4e6acd4c4e437f16b6f13ee6459384b73409033"): (
        "4eea2fca9b341b2ac4d4d6e29950e13df19c6989a50557bf10669da3289bd616",
        "f25611ee3034279012665feea3be6739d5456113ec91a7d3048aba455e54ef43",
        0,
    ),
}


def load_local_protocol_manifest(revision: str, effort: str) -> dict:
    suffix = "" if effort == "none" else f"_{effort}"
    fname = f"{revision}_protocol{suffix}.json"
    path = resolve_repo_artifact(f"bench/results/{fname}", fname)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    req(digest == LOCAL_MANIFEST_SHAS[revision][effort], f"{fname}: manifest SHA-256 drifted from pinned digest")
    return load_strict_json_file(path, fname)


def pinned_protocol_sha_for_effort(effort: str) -> str:
    req(effort in EFFORTS, f"unknown reasoning_effort: {effort}")
    fname = "quality_v1_protocol.json" if effort == "none" else f"quality_v1_protocol_{effort}.json"
    p = ROOT / "bench/results" / fname
    req(p.is_file(), f"missing pinned protocol manifest {fname}")
    load_strict_json_file(p, fname)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def allowed_protocol_manifests_for_effort(effort: str) -> dict[str, Path]:
    req(effort in EFFORTS, f"unknown reasoning_effort: {effort}")
    fname = "quality_v1_protocol.json" if effort == "none" else f"quality_v1_protocol_{effort}.json"
    base = ROOT / "bench/results" / fname
    req(base.is_file(), f"missing pinned protocol manifest {fname}")
    out = {hashlib.sha256(base.read_bytes()).hexdigest(): base}
    for prefix in ("quality_v1_1_protocol", "quality_v1_2_protocol", "quality_v1_3_protocol", "quality_v1_4_protocol", "quality_v1_5_protocol"):
        alt_name = f"{prefix}.json" if effort == "none" else f"{prefix}_{effort}.json"
        p = ROOT / "bench/results" / alt_name
        if p.is_file():
            out[hashlib.sha256(p.read_bytes()).hexdigest()] = p
    return out


def allowed_protocol_shas_for_effort(effort: str) -> set[str]:
    return set(allowed_protocol_manifests_for_effort(effort))


SOLVE_CLOCKS = {"http_submit_to_body", "claude_launch_to_exit", "codex_turn_to_exit"}


def check_solve_time(st_obj, allowed_clocks: set[str], ctx: str):
    req(isinstance(st_obj, dict), f"{ctx}: solve_time must be object")
    req(
        set(st_obj) == {"clock", "requests", "reported", "total_ms", "mean_ms", "median_ms", "p90_ms", "by_suite_mean_ms"},
        f"{ctx}: invalid solve_time keys",
    )
    req(st_obj["clock"] in allowed_clocks, f"{ctx}: invalid solve_time.clock {st_obj['clock']!r}")
    req(type(st_obj["requests"]) is int and st_obj["requests"] == 240, f"{ctx}: solve_time.requests must be 240")
    req(type(st_obj["reported"]) is int and st_obj["reported"] == 240, f"{ctx}: solve_time.reported must be 240")
    for k in ("total_ms", "mean_ms", "median_ms", "p90_ms"):
        pos(st_obj[k], f"{ctx}.solve_time.{k}")
    req(float(st_obj["median_ms"]) <= float(st_obj["p90_ms"]), f"{ctx}.solve_time: median_ms cannot exceed p90_ms")
    req(float(st_obj["p90_ms"]) <= float(st_obj["total_ms"]), f"{ctx}.solve_time: p90_ms cannot exceed total_ms")
    req(abs(st_obj["total_ms"] / 240.0 - st_obj["mean_ms"]) <= 0.01, f"{ctx}: solve_time total_ms/240 != mean_ms")
    bs = st_obj["by_suite_mean_ms"]
    req(isinstance(bs, dict) and set(bs) == set(FIRE_SUITES), f"{ctx}: invalid solve_time.by_suite_mean_ms keys")
    for sk in FIRE_SUITES:
        pos(bs[sk], f"{ctx}.solve_time.by_suite_mean_ms.{sk}")
    suite_avg = sum(bs[sk] for sk in FIRE_SUITES) / 4.0
    req(abs(suite_avg - st_obj["mean_ms"]) <= 0.01, f"{ctx}: solve_time suite mean average != mean_ms")


def req(cond, msg):
    if not cond:
        raise ValueError(msg)


def is_exact_int(v) -> bool:
    return type(v) is int


def req_int(v, name: str, *, eq: int | None = None, lo: int | None = None, hi: int | None = None) -> int:
    req(type(v) is int, f"{name}: must be exact int, got {type(v).__name__}")
    if eq is not None:
        req(v == eq, f"{name}: must be {eq}, got {v!r}")
    if lo is not None:
        req(v >= lo, f"{name}: must be >= {lo}, got {v!r}")
    if hi is not None:
        req(v <= hi, f"{name}: must be <= {hi}, got {v!r}")
    return v


def pos(v, name):
    req(type(v) in (int, float) and math.isfinite(v) and v > 0, f"{name}: must be finite > 0")


def pos_int(v, name):
    req(type(v) is int and v > 0, f"{name}: must be positive int")


def check_reasoning_usage(ru, effort: str, ctx: str, *, max_off_nonzero: int = 0):
    req(isinstance(ru, dict) and set(ru) == {"requests", "reported", "nonzero", "total_tokens", "max_tokens"},
        f"{ctx}: eval artifact missing or malformed reasoning_usage")
    req_int(ru["requests"], f"{ctx}.reasoning_usage.requests", eq=240)
    req_int(ru["reported"], f"{ctx}.reasoning_usage.reported", eq=240)
    for rk in ("nonzero", "total_tokens", "max_tokens"):
        req_int(ru[rk], f"{ctx}.reasoning_usage.{rk}", lo=0)
    req(ru["nonzero"] <= 240 and ru["max_tokens"] <= ru["total_tokens"], f"{ctx}: inconsistent reasoning_usage bounds")
    if ru["nonzero"] == 0:
        req(ru["total_tokens"] == 0 and ru["max_tokens"] == 0, f"{ctx}: nonzero=0 requires 0 reasoning tokens")
    else:
        req(
            ru["total_tokens"] >= ru["max_tokens"] + (ru["nonzero"] - 1)
            and ru["total_tokens"] <= ru["nonzero"] * ru["max_tokens"]
            and ru["max_tokens"] >= 1,
            f"{ctx}: impossible reasoning_usage totals ({ru})",
        )
    if effort == "none":
        req(ru["nonzero"] <= max_off_nonzero, f"{ctx}: effort=none observed reasoning in {ru['nonzero']}/240 items (max {max_off_nonzero})")


def is_valid_iso_utc(val) -> bool:
    if not isinstance(val, str) or not ISO_UTC.match(val):
        return False
    try:
        datetime.strptime(val, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return False
    return True


def check_source(src, kinds, ctx):
    req(isinstance(src, dict), f"{ctx}: source must be object")
    req(set(src) <= {"kind", "sha256", "revision", "artifact", "measured_at"}, f"{ctx}: unexpected source keys")
    req(src.get("kind") in kinds, f"{ctx}: invalid kind {src.get('kind')}")
    req(isinstance(src.get("sha256"), str) and bool(HEX64.match(src["sha256"])), f"{ctx}: invalid sha256")
    if "revision" in src:
        req(isinstance(src["revision"], str) and bool(HEX40.match(src["revision"])) and src["revision"] != ZERO_SHA,
            f"{ctx}: revision must be non-zero 40-char git SHA")
    if "measured_at" in src:
        req(is_valid_iso_utc(src["measured_at"]), f"{ctx}: measured_at must be valid ISO-8601 UTC ending in Z")
    req("artifact" in src, f"{ctx}: source needs the artifact its numbers come from")
    art = resolve_repo_artifact(src["artifact"], ctx)
    digest = hashlib.sha256(art.read_bytes()).hexdigest()
    req(digest == src["sha256"], f"{ctx}: artifact sha256 mismatch ({digest} != {src['sha256']})")


def _is_legacy_pair(profile_key, sp_entry, q_entry, effort="none", is_variant=False) -> bool:
    if is_variant or effort != "none":
        return False
    if not (isinstance(sp_entry, dict) and isinstance(q_entry, dict)):
        return False
    sp_src = sp_entry.get("source")
    q_src = q_entry.get("source")
    if not (isinstance(sp_src, dict) and isinstance(q_src, dict)):
        return False
    rev = sp_src.get("revision")
    if not rev or rev != q_src.get("revision"):
        return False
    legacy = LEGACY_PUBLISHED_READY_PAIRS.get((profile_key, rev))
    return legacy is not None and legacy[0] == q_src.get("sha256") and legacy[1] == sp_src.get("sha256")


def _expected_mode_setup(key: str) -> str:
    model, sparks, topology = PROFILES[key]
    return f"tp{sparks}" if model == "muse" else f"ds1214-tp{sparks}-{topology}"


def _local_registry_fields(run: dict, key: str, section: str, effort: str | None = None) -> dict:
    model, _, topology = PROFILES[key]
    expected_model = {"muse": "muse-glimmer-1.5-30b-nvfp4", "deep": "deepseek-v4.1-flash"}[model]
    fields: dict = {
        "model": expected_model,
        "topology": topology,
        "setup": key,
    }
    src = run.get("source")
    if isinstance(src, dict) and "revision" in src:
        fields["engine_revision"] = src["revision"]
    if effort is not None:
        fields["reasoning_effort"] = effort
    if section == "quality":
        iv = run.get("index_v1")
        if isinstance(iv, dict) and "protocol_sha256" in iv:
            fields["protocol_sha256"] = iv["protocol_sha256"]
        for k in ("exact_match_ar", "index_v1"):
            if k in run:
                fields[k] = run[k]
    return fields


def check_artifact(run, key, section, ctx, effort=None):
    src = run["source"]
    art = load_strict_json_file(ROOT / src["artifact"], f"{ctx}.artifact")
    expected_setup = _expected_mode_setup(key)

    def match(field, actual, expected):
        req(actual == expected, f"{ctx}: artifact mismatch {field}")

    reg_fields = _local_registry_fields(run, key, section, effort=effort)
    check_shared_fields(reg_fields, art, ctx)
    if isinstance(art.get("context_sweep"), dict):
        check_shared_fields(reg_fields, art["context_sweep"], ctx)
        if "mode" in art["context_sweep"]:
            match("mode", mode_setup(art["context_sweep"]["mode"]), expected_setup)
    if section == "speed":
        for container_k in ("workloads", "prefill", "concurrency", "prefix_cache"):
            req(isinstance(art.get(container_k), dict), f"{ctx}: artifact {container_k} must be object")
        for sample in art["workloads"].values():
            req(isinstance(sample, dict) and isinstance(sample.get("timings"), dict), f"{ctx}: workload entry missing timings object")
            match("mode", mode_setup(sample["timings"].get("mode")), expected_setup)
        for wk, v in art["workloads"].items():
            req("decode_tps" in v, f"{ctx}: workload {wk} missing decode_tps")
        for pk, v in art["prefill"].items():
            req(isinstance(v, dict) and "prompt_tokens" in v and "prefill_tps" in v, f"{ctx}: prefill {pk} missing tokens/tps")
        for ck, v in art["concurrency"].items():
            req(isinstance(v, dict) and "agg_tps" in v and "avg_ttft_ms" in v, f"{ctx}: concurrency {ck} missing agg_tps/avg_ttft_ms")
        req("turn2_ttft_ms" in art["prefix_cache"] and "speedup_x" in art["prefix_cache"], f"{ctx}: prefix_cache missing turn2_ttft_ms/speedup_x")
        values = {
            "decode": {k: v["decode_tps"] for k, v in art["workloads"].items()},
            "prefill": {k: {"tokens": v["prompt_tokens"], "tps": v["prefill_tps"]} for k, v in art["prefill"].items()},
            "concurrency": {k: {"aggregate": v["agg_tps"], "ttft_ms": v["avg_ttft_ms"]} for k, v in art["concurrency"].items()},
            "prefix_ms": art["prefix_cache"]["turn2_ttft_ms"],
            "prefix_gain": art["prefix_cache"]["speedup_x"],
        }
    else:
        req("mode" in art, f"{ctx}: artifact missing mode")
        match("mode", mode_setup(art["mode"]), expected_setup)
        scores = dict(art.get("scores", {}))
        for suite, field in (("gsm8k", "gsm8k_correct"), ("humaneval", "humaneval_pass")):
            if field in art or suite + "_total" in art:
                req(field in art and suite + "_total" in art, f"{ctx}: incomplete {suite} diagnostic fields in artifact")
                req(is_exact_int(art[field]) and is_exact_int(art[suite + "_total"]),
                    f"{ctx}: {suite} diagnostic fields must be exact ints")
                value = [art[field], art[suite + "_total"]]
                if suite in scores:
                    match("scores", scores[suite], value)
                if value[1]:
                    scores[suite] = value
        if "protocol_sha256" in art and "index_v1" in run:
            match("protocol_sha256", art["protocol_sha256"], run["index_v1"]["protocol_sha256"])
        values = {"scores": scores}
        for field in ("exact_match_ar", "index_v1"):
            if field in art or field in run:
                values[field] = art.get(field)
    for field, value in values.items():
        match(field, run.get(field), value)


def check_speed_fields(run, ctx, sampled=False):
    req(set(run["decode"]) == WORKLOADS, f"{ctx}: incomplete workloads")
    req(set(run["prefill"]) == {"512", "1024", "2048", "4096"}, f"{ctx}: incomplete prefill")
    req({"1", "4"} <= set(run["concurrency"]), f"{ctx}: missing concurrency levels")
    for c, sample in run["concurrency"].items():
        req(set(sample) == {"aggregate", "ttft_ms"}, f"{ctx}.concurrency.{c}: bad keys")
        if sampled:
            req(type(sample["aggregate"]) in (int, float) and sample["aggregate"] >= 0,
                f"{ctx}.concurrency.{c}.aggregate: expected non-negative number")
        else:
            pos(sample["aggregate"], f"{ctx}.concurrency.{c}.aggregate")
        if not sampled or sample["ttft_ms"] is not None:
            pos(sample["ttft_ms"], f"{ctx}.concurrency.{c}.ttft_ms")
    if sampled:
        if run["prefix_ms"] is not None:
            pos(run["prefix_ms"], f"{ctx}.prefix_ms")
        gain = run["prefix_gain"]
        req(gain is None or (type(gain) in (int, float) and gain >= 0),
            f"{ctx}.prefix_gain: expected non-negative number or null")
    else:
        pos(run["prefix_ms"], f"{ctx}.prefix_ms")
        pos(run["prefix_gain"], f"{ctx}.prefix_gain")
    for wk, rate in run["decode"].items():
        if not sampled or rate is not None:
            pos(rate, f"{ctx}.decode.{wk}")
    for pl, pf in run.get("prefill", {}).items():
        req(pl in {"512", "1024", "2048", "4096"} and set(pf) == {"tokens", "tps"}, f"{ctx}.prefill.{pl}")
        pos_int(pf["tokens"], f"{ctx}.prefill.{pl}.tokens")
        req(int(pl) - 64 <= pf["tokens"] <= int(pl) + 256, f"{ctx}.prefill.{pl}.tokens out of calibrated range ({pf['tokens']})")
        pos(pf["tps"], f"{ctx}.prefill.{pl}.tps")


def check_decode_timing(total_ms, ttft_ms, completion_tokens: int, decode_tps, ctx: str):
    """Verify decode_tps matches (completion_tokens - 1) / ((total_ms - ttft_ms) / 1000)."""
    ms = float(total_ms) - float(ttft_ms)
    req(ms > 0.0, f"{ctx}: total_ms must exceed ttft_ms")
    toks = completion_tokens - 1
    rate = float(decode_tps)
    req(
        abs(ms * rate - 1000.0 * toks) <= ms * 0.005 + rate * 0.011,
        f"{ctx}: decode_tps ({decode_tps}) disagrees with elapsed time ({ms:.2f}ms for {completion_tokens} tokens)",
    )


def check_stage_clock(artifact, rows, ctx):
    try:
        clock = StageClock(artifact["avoid"], artifact["longest_unit_s"])
        for row, prefix in rows:
            clock.check_request(row[f"{prefix}seed"], row[f"{prefix}start_utc_ms"], row[f"{prefix}end_utc_ms"])
    except ValueError as exc:
        req(False, f"{ctx}: {exc}")


def speed_clock_rows(speed):
    for section in ("workloads", "prefill"):
        for row in speed[section].values():
            yield row, ""
    for turn in PREFIX_SEEDS:
        yield speed["prefix_cache"], f"{turn}_"
    for level in speed["concurrency"].values():
        for row in level["trials"]:
            yield row, ""


def context_clock_rows(sizes):
    for size in sizes.values():
        for arm in ("fresh", "followup"):
            for row in size[arm]:
                yield row, ""


# These three published v2 files used time-varying input; preserve their measurements unchanged.
PUBLISHED_SPEED_V2_SHAS = {
    "3806bccd992bee4728f4f6baaec3c5133694ec38cd39785600364345c4aff60f",
    "207ce55344f822943a86995a68d04ead821061adaa0dda6025473f6afbb7a557",
    "9ac3bc21ddaea690489265b3b8237b40f7ee47ab8fd11343757ab3ca56f51cf7",
}


def check_sampled_speed_schema(speed, effort, ctx, *, verified_sha=None):
    req("void" not in speed, f"{ctx}: VOID Stage 3 artifact")
    sweep = speed.get("context_sweep")
    if isinstance(sweep, dict):
        req("void" not in sweep, f"{ctx}.context_sweep: VOID Stage 3 artifact")
    check_artifact_schema(speed, "sampled_speed", ctx)
    expected = decoding_from_manifest(load_local_protocol_manifest("quality_v1_6", effort))
    version = 2 if verified_sha in PUBLISHED_SPEED_V2_SHAS else SPEED_PROTOCOL_VERSION
    for obj, rows, loc in ((speed, speed_clock_rows(speed), ctx),
                           (sweep, context_clock_rows(sweep["sizes"]), f"{ctx}.context_sweep")):
        req_int(obj["speed_protocol_version"], f"{loc}.speed_protocol_version", eq=version)
        if version == SPEED_PROTOCOL_VERSION:
            receipt = obj.get("cache_salt_check")
            req(receipt is not None and len(receipt["rounds"]) == CACHE_SALT_CHECK_ROUNDS,
                f"{loc}.cache_salt_check: require exactly {CACHE_SALT_CHECK_ROUNDS} rounds")
            for n, counts in enumerate(receipt["rounds"], 1):
                req(valid_cache_salt_round(**counts),
                    f"{loc}.cache_salt_check: round {n} requires first and different_salt to be 0 and 68 < same_salt < prompt_tokens")
        else:
            req("cache_salt_check" not in obj, f"{loc}.cache_salt_check: not allowed in version 2")
        req(obj["decoding"] == expected, f"{loc}: decoding must match the pinned quality manifest for {effort}")
        check_stage_clock(obj, rows, loc)


def check_short_answer_count(artifact, trials, ctx):
    count = sum(is_short_answer(row) for row in trials)
    req_int(artifact.get("short_answer_count", 0), f"{ctx}.short_answer_count", eq=count)


def check_sampled_trial(row, budget, seed, model_k, ctx, min_visible=1):
    req_int(row["seed"], f"{ctx}.seed", eq=seed)
    ct, rt, generated = (row[k] for k in ("completion_tokens", "reasoning_tokens", "generated_tokens"))
    req(ct >= 0 and rt >= 0, f"{ctx}: completion_tokens and reasoning_tokens must be non-negative")
    req(ct + rt <= generated <= budget and (model_k != "deep" or ct + rt == generated),
        f"{ctx}: generated_tokens must reconcile with completion_tokens + reasoning_tokens and fit budget {budget}")
    reason = row["finish_reason"]
    req(reason in {"length", "stop"}, f"{ctx}: invalid finish_reason {reason!r}")
    cut = is_cut(reason, generated, budget)
    req(row["cut"] == cut, f"{ctx}: cut disagrees with finish_reason or token budget")
    if not cut:
        req(min_visible <= ct <= 16384, f"{ctx}: thinking completion_tokens must be in {min_visible}..16384")
    total, ttft, rate = (row[k] for k in ("total_ms", "ttft_ms", "decode_tps"))
    pos(total, f"{ctx}.total_ms")
    if ct == 0:
        req(ttft is None, f"{ctx}: ttft_ms must be null when no visible token arrived")
    else:
        pos(ttft, f"{ctx}.ttft_ms")
        req(ttft <= total, f"{ctx}: ttft_ms cannot exceed total_ms")
    if ct <= 1:
        req(rate is None, f"{ctx}: decode_tps must be null with fewer than two visible tokens")
    else:
        pos(rate, f"{ctx}.decode_tps")
        check_decode_timing(total, ttft, ct, rate, ctx)


def check_context_sweep_fresh_trials(trials, sz: int, ctx: str, is_ready: bool, eff=None, model_k=None, cs_mrt=None, seen_pids=None, *, isolated=False):
    """Validate the 3 fresh context-sweep trials for one size. Shared by Stage 3 and Stage 4 anchor checks."""
    req(isinstance(trials, list) and len(trials) == 3, f"{ctx}: expected 3 trials")
    if seen_pids is None:
        seen_pids = set()
    for ti, tr in enumerate(trials):
        tctx = f"{ctx}[{ti}]"
        req(isinstance(tr, dict), f"{tctx}: trial must be object")
        sampled = eff not in (None, "none")
        if is_ready:
            check_artifact_schema(tr, "sampled_sweep_trial" if sampled else "sweep_trial", tctx)
        if sampled:
            check_sampled_trial(tr, 256 + cs_mrt, context_seed(sz, False, ti + 1), model_k, tctx, min_visible=0)
        else:
            ct_out = tr.get("completion_tokens")
            req(type(ct_out) is int and ct_out == 256, f"{tctx}: completion_tokens must be 256")
            pos(tr.get("ttft_ms"), f"{tctx}.ttft_ms")
            pos(tr.get("decode_tps"), f"{tctx}.decode_tps")
            pos(tr.get("total_ms"), f"{tctx}.total_ms")
            if is_ready:
                check_decode_timing(tr["total_ms"], tr["ttft_ms"], ct_out, tr["decode_tps"], tctx)
        if is_ready:
            pid = tr.get("prompt_id")
            req(isinstance(pid, str) and len(pid) > 0 and pid not in seen_pids, f"{tctx}: missing or duplicate prompt_id {pid!r}")
            seen_pids.add(pid)
            pt = tr.get("prompt_tokens")
            pos_int(pt, f"{tctx}.prompt_tokens")
            ct = tr.get("cached_prefix_tokens")
            req(type(ct) is int and 0 <= ct < pt, f"{tctx}: invalid cached_prefix_tokens {ct!r}")
            req(abs(pt - sz) <= 32, f"{tctx}: fresh prompt_tokens {pt} outside {sz}+/-32")
            fresh_cache_counts = cold_cache_counts(model_k == "muse", isolated=isolated)
            req(ct in fresh_cache_counts,
                f"{tctx}: fresh cached_prefix_tokens must be {' or '.join(map(str, fresh_cache_counts))}, got {ct!r}")
            if not sampled:
                req(tr.get("finish_reason") in {"length", "stop"}, f"{tctx}: invalid finish_reason {tr.get('finish_reason')!r}")
                rt = tr.get("reasoning_tokens")
                req(type(rt) is int and rt >= 0, f"{tctx}: missing reasoning_tokens")
                req(rt == 0, f"{tctx}: effort=none requires reasoning_tokens=0")


def check_context_sweep(cs, ctx, is_ready, expected_effort=None, profile_key=None, expected_revision=None, expected_max_reasoning_tokens=None, require_mode=False, expected_max_seq=None, is_legacy=False):
    req(isinstance(cs, dict), f"{ctx}: context_sweep must be object")
    if expected_effort is not None:
        req(
            cs.get("reasoning_effort") == expected_effort,
            f"{ctx}: context_sweep reasoning_effort mismatch (expected {expected_effort!r}, got {cs.get('reasoning_effort')!r})",
        )
    eff = expected_effort if expected_effort is not None else cs.get("reasoning_effort")
    sampled = eff not in (None, "none")
    cs_mrt = cs.get("max_reasoning_tokens")
    if sampled:
        req(type(cs_mrt) is int and 1 <= cs_mrt <= 16384, f"{ctx}: context_sweep requires max_reasoning_tokens in 1..16384, got {cs_mrt!r}")
    if is_ready:
        if not is_legacy:
            check_artifact_schema(cs, "sampled_context_sweep" if sampled else "context_sweep", f"{ctx}.context_sweep")
        req_int(cs.get("output_budget"), f"{ctx}.context_sweep.output_budget", eq=256)
        if not sampled:
            req("max_reasoning_tokens" not in cs, f"{ctx}: context_sweep must not set max_reasoning_tokens when effort='none'")
        elif expected_max_reasoning_tokens is not None:
            req(cs_mrt == expected_max_reasoning_tokens, f"{ctx}: context_sweep max_reasoning_tokens ({cs_mrt}) != speed artifact ({expected_max_reasoning_tokens})")
        if profile_key is not None:
            model_k, _, topo_k = PROFILES[profile_key]
            expected_model = {"muse": "muse-glimmer-1.5-30b-nvfp4", "deep": "deepseek-v4.1-flash"}[model_k]
            expected_setup = _expected_mode_setup(profile_key)
            req(cs.get("model") == expected_model, f"{ctx}: context_sweep missing or mismatched model")
            req(cs.get("setup") == profile_key, f"{ctx}: context_sweep missing or mismatched setup")
            req(cs.get("topology") == topo_k, f"{ctx}: context_sweep missing or mismatched topology")
            if require_mode or "mode" in cs:
                req(mode_setup(cs.get("mode")) == expected_setup, f"{ctx}: context_sweep missing or mismatched mode (expected setup {expected_setup!r}, got {cs.get('mode')!r})")
        if expected_revision is not None:
            req(cs.get("engine_revision") == expected_revision, f"{ctx}: context_sweep missing or mismatched engine_revision")
        if expected_max_seq is not None:
            pos_int(cs.get("max_seq"), f"{ctx}.context_sweep.max_seq")
            req(cs["max_seq"] == expected_max_seq, f"{ctx}: context_sweep max_seq ({cs['max_seq']}) != speed artifact ({expected_max_seq})")
        elif "max_seq" in cs:
            pos_int(cs.get("max_seq"), f"{ctx}.context_sweep.max_seq")
    sz_map = cs.get("sizes") if isinstance(cs.get("sizes"), dict) else {
        k: cs[k] for k in ("1024", "8192", "32768") if k in cs
    }
    req(set(sz_map) == {str(sz) for sz in CONTEXT_SIZES}, f"{ctx}: context_sweep must contain 1024, 8192, 32768 (got {sorted(sz_map)})")
    model_k = PROFILES[profile_key][0] if profile_key is not None else None
    seen_pids = set()
    for sz in CONTEXT_SIZES:
        sz_k = str(sz)
        entry = sz_map[sz_k]
        req(isinstance(entry, dict), f"{ctx}.context_sweep.{sz_k}: must be object")
        if is_ready:
            req(set(entry) == {"fresh", "followup"},
                f"{ctx}.context_sweep.{sz_k}: unexpected keys {sorted(set(entry) - {'fresh', 'followup'})}")
        fresh_list = entry.get("fresh")
        check_context_sweep_fresh_trials(
            fresh_list, sz, f"{ctx}.context_sweep.{sz_k}.fresh",
            is_ready=is_ready, eff=eff, model_k=model_k, cs_mrt=cs_mrt, seen_pids=seen_pids,
            isolated=sampled and cs.get("speed_protocol_version") == SPEED_PROTOCOL_VERSION,
        )
        trials = entry.get("followup")
        req(isinstance(trials, list) and len(trials) == 3, f"{ctx}.context_sweep.{sz_k}.followup: expected 3 trials")
        for ti, tr in enumerate(trials):
            tctx = f"{ctx}.context_sweep.{sz_k}.followup[{ti}]"
            req(isinstance(tr, dict), f"{tctx}: trial must be object")
            if is_ready:
                check_artifact_schema(tr, "sampled_sweep_trial" if sampled else "sweep_trial", tctx)
            if sampled:
                check_sampled_trial(tr, 256 + cs_mrt, context_seed(sz, True, ti + 1), model_k, tctx, min_visible=0)
            else:
                ct_out = tr.get("completion_tokens")
                req(type(ct_out) is int and ct_out == 256, f"{tctx}: completion_tokens must be 256")
                pos(tr.get("ttft_ms"), f"{tctx}.ttft_ms")
                pos(tr.get("decode_tps"), f"{tctx}.decode_tps")
                pos(tr.get("total_ms"), f"{tctx}.total_ms")
                if is_ready:
                    check_decode_timing(tr["total_ms"], tr["ttft_ms"], ct_out, tr["decode_tps"], tctx)
            if is_ready:
                pid = tr.get("prompt_id")
                req(isinstance(pid, str) and len(pid) > 0 and pid not in seen_pids, f"{tctx}: missing or duplicate prompt_id {pid!r}")
                seen_pids.add(pid)
                pt = tr.get("prompt_tokens")
                pos_int(pt, f"{tctx}.prompt_tokens")
                ct = tr.get("cached_prefix_tokens")
                req(type(ct) is int and 0 <= ct < pt, f"{tctx}: invalid cached_prefix_tokens {ct!r}")
                prev = fresh_list[ti]
                prev_pt = prev["prompt_tokens"]
                prev_out = prev["completion_tokens"]
                prev_rt = prev.get("reasoning_tokens")
                req(type(prev_rt) is int and prev_rt >= 0,
                    f"{tctx}: paired fresh trial missing reasoning_tokens")
                req(pt > prev_pt,
                    f"{tctx}: followup prompt_tokens ({pt}) must exceed fresh prompt_tokens ({prev_pt})")
                max_earlier = prev_pt + prev_out + prev_rt + 8
                req(ct <= max_earlier,
                    f"{tctx}: followup cached_prefix_tokens ({ct}) exceeds earlier conversation ({max_earlier})")
                if not sampled:
                    req(tr.get("finish_reason") in {"length", "stop"}, f"{tctx}: invalid finish_reason {tr.get('finish_reason')!r}")
                    rt = tr.get("reasoning_tokens")
                    req(type(rt) is int and rt >= 0, f"{tctx}: missing reasoning_tokens")
                    req(rt == 0, f"{tctx}: effort=none requires reasoning_tokens=0")
    if sampled:
        check_short_answer_count(cs, (row for row, _ in context_clock_rows(sz_map)),
                                 f"{ctx}.context_sweep")


def check_v16_evidence(ev_art: dict, manifest: dict, ctx: str):
    req(ev_art["grader_environment"] == manifest["dependencies"],
        f"{ctx}: grader_environment must match the pinned dependencies")
    answers = ev_art["raw_answers"]
    req(answers["count"] == 240 and HEX64.fullmatch(answers["sha256"]) and answers["sha256"] != "0" * 64,
        f"{ctx}: raw_answers must record 240 replies and their SHA-256")
    tallies = ev_art["reply_tallies"]
    req(tallies["modes"] == {ev_art["mode"]: 240},
        f"{ctx}: reply_tallies.modes must report the eval mode on all 240 replies")
    reasons = tallies["finish_reasons"]
    req(set(reasons) <= {"stop", "length"} and all(n > 0 for n in reasons.values()) and sum(reasons.values()) == 240,
        f"{ctx}: reply_tallies.finish_reasons must total 240 replies with stop or length")
    req(reasons.get("length", 0) == sum(ev_art["truncated_count"].values()),
        f"{ctx}: reply_tallies.finish_reasons length count must match truncated_count")
    expected_seeded = 240 if manifest["decoding"]["temperature"] > 0 else 0
    req(tallies["seeded_requests"] == expected_seeded,
        f"{ctx}: reply_tallies.seeded_requests must be {expected_seeded} for the manifest temperature")


def check_ready_run(sp_entry, q_entry, profile_key, effort, ctx, is_variant=False, stage1_registry=None):
    """Unified readiness gate shared by ready profiles (effort='none') and ready variants."""
    model_k, _, topo_k = PROFILES[profile_key]
    req(effort in MODEL_EFFORTS[model_k], f"{ctx}: reasoning_effort {effort!r} is not supported by {model_k}")
    expected_model = {"muse": "muse-glimmer-1.5-30b-nvfp4", "deep": "deepseek-v4.1-flash"}[model_k]

    # Sources and matching 40-char engine revisions
    check_source(sp_entry.get("source"), {"sse"}, f"{ctx}.speed")
    check_source(q_entry.get("source"), {"eval"}, f"{ctx}.quality")
    req("revision" in sp_entry["source"] and "revision" in q_entry["source"], f"{ctx}: requires source.revision on speed and quality")
    rev = sp_entry["source"]["revision"]
    req(rev == q_entry["source"]["revision"], f"{ctx}: speed and quality revisions must match")
    ev_sha = q_entry["source"]["sha256"]
    sp_sha = sp_entry["source"]["sha256"]
    legacy_pair = LEGACY_PUBLISHED_READY_PAIRS.get((profile_key, rev))
    is_legacy_pair = _is_legacy_pair(profile_key, sp_entry, q_entry, effort=effort, is_variant=is_variant)
    ev_art_rel = q_entry["source"].get("artifact")
    req(bool(ev_art_rel), f"{ctx}: requires quality artifact")
    ev_art = load_strict_json_file(ROOT / ev_art_rel, f"{ctx}.eval")
    sp_art_rel = sp_entry["source"].get("artifact")
    req(bool(sp_art_rel), f"{ctx}: requires speed artifact")
    sp_art = load_strict_json_file(ROOT / sp_art_rel, f"{ctx}.speed")
    sampled = effort != "none"
    if not is_legacy_pair:
        if sampled:
            check_sampled_speed_schema(sp_art, effort, f"{ctx}.speed", verified_sha=sp_sha)
        else:
            check_artifact_schema(sp_art, "speed", f"{ctx}.speed")
        check_local_eval_schema(ev_art, f"{ctx}.eval")

    # Quality entry fields, artifact consistency, 5/5 parity, 4x60 suites, task digests, reasoning_usage, truncated_count, and solve_time
    q_fields = set(q_entry) - {"model", "sparks", "topology", "source"}
    req(q_fields <= {"scores", "exact_match_ar", "reference_scores", "index_v1"}, f"{ctx}.quality: unexpected keys")
    check_artifact(q_entry, profile_key, "quality", f"{ctx}.quality", effort=effort)
    req("exact_match_ar" in q_entry and q_entry["exact_match_ar"] is True, f"{ctx}: requires exact_match_ar=true")
    req("index_v1" in q_entry, f"{ctx}: requires index_v1 FIRE Score v1")
    iv = q_entry["index_v1"]
    req(isinstance(iv, dict) and set(iv) == {"protocol_sha256", "weights_revision", "quantization"},
        f"{ctx}.quality.index_v1: invalid keys")
    req(isinstance(iv["protocol_sha256"], str) and bool(HEX64.match(iv["protocol_sha256"])), f"{ctx}.quality.index_v1.protocol_sha256 invalid")
    req(isinstance(iv["weights_revision"], str) and bool(HEX40.match(iv["weights_revision"])) and iv["weights_revision"] != ZERO_SHA, f"{ctx}.quality.index_v1.weights_revision invalid")
    req(isinstance(iv["quantization"], str) and len(iv["quantization"]) > 0, f"{ctx}.quality.index_v1.quantization invalid")

    proto_sha = iv["protocol_sha256"]
    revision = None
    if is_legacy_pair:
        manifests = allowed_protocol_manifests_for_effort(effort)
        req(proto_sha in manifests, f"{ctx}: protocol_sha256 mismatch for effort {effort}")
        proto_obj = load_strict_json_file(manifests[proto_sha], f"{ctx}.manifest")
    else:
        revision = next((name for name, shas in LOCAL_MANIFEST_SHAS.items() if shas[effort] == proto_sha), None)
        req(revision is not None, f"{ctx}: protocol_sha256 must match quality_v1_5 or quality_v1_6 for effort {effort}")
        proto_obj = load_local_protocol_manifest(revision, effort)

    scores = q_entry.get("scores")
    req(isinstance(scores, dict), f"{ctx}: missing quality scores")
    check_score_map(scores, f"{ctx}.quality.scores", allow_pct=False)
    for suite_k in ("mmlu_pro", "gpqa", "livecodebench", "ifeval"):
        sv = scores.get(suite_k)
        req(isinstance(sv, list) and len(sv) == 2 and sv[1] == 60, f"{ctx}: missing 60-item FIRE suite {suite_k}")
    # Stage 1 diagnostics (GSM8K/40, HumanEval/20) and 5/5 AR parity are required for every ready run,
    # including Thinking variants (reusing Stage 1 from the same setup and engine_revision with effort='none').
    for diag_k, diag_tot in (("gsm8k", 40), ("humaneval", 20)):
        dv = scores.get(diag_k)
        req(isinstance(dv, list) and len(dv) == 2 and dv[1] == diag_tot, f"{ctx}: missing diagnostic {diag_k}/{diag_tot}")
    if stage1_registry is not None:
        st1_key = (profile_key, rev)
        st1_scores = (tuple(scores["gsm8k"]), tuple(scores["humaneval"]))
        if st1_key in stage1_registry:
            req(stage1_registry[st1_key] == st1_scores,
                f"{ctx}: Stage 1 scores {st1_scores} conflict with existing ready run for {st1_key} ({stage1_registry[st1_key]})")
        else:
            stage1_registry[st1_key] = st1_scores
    req(ev_art.get("model") == expected_model, f"{ctx}: eval artifact missing or mismatched model")
    req(ev_art.get("topology") == topo_k, f"{ctx}: eval artifact missing or mismatched topology")
    req(is_exact_int(ev_art.get("gsm8k_total")) and ev_art.get("gsm8k_total") == 40
        and is_exact_int(ev_art.get("humaneval_total")) and ev_art.get("humaneval_total") == 20,
        f"{ctx}: eval artifact must record gsm8k_total=40 and humaneval_total=20")
    if not is_legacy_pair:
        req("measured_at" in sp_entry["source"] and "measured_at" in q_entry["source"],
            f"{ctx}: new ready run requires source.measured_at on speed and quality")
        req(ev_art.get("engine_revision") == rev, f"{ctx}: eval artifact requires engine_revision matching source.revision")
        st1 = ev_art.get("stage1")
        req(isinstance(st1, dict) and set(st1) == {"artifact", "sha256"},
            f"{ctx}: eval artifact requires stage1 with artifact and sha256")
        st1_rel = st1["artifact"]
        st1_sha = st1["sha256"]
        req(isinstance(st1_sha, str) and bool(HEX64.match(st1_sha)), f"{ctx}: invalid stage1.sha256")
        st1_path = resolve_repo_artifact(st1_rel, f"{ctx}.stage1")
        req(hashlib.sha256(st1_path.read_bytes()).hexdigest() == st1_sha, f"{ctx}: stage1 artifact sha256 mismatch")
        st1_art = load_strict_json_file(st1_path, f"{ctx}.stage1")
        check_artifact_schema(st1_art, "stage1", f"{ctx}.stage1")
        check_shared_fields(ev_art, st1_art, f"{ctx}.stage1", skip=frozenset({"label", "reasoning_effort", "mode"}))
        expected_setup = _expected_mode_setup(profile_key)
        req(st1_art.get("model") == expected_model, f"{ctx}: stage1 artifact model mismatch")
        req(st1_art.get("topology") == topo_k, f"{ctx}: stage1 artifact topology mismatch")
        req(mode_setup(st1_art.get("mode")) == expected_setup, f"{ctx}.stage1: artifact mismatch mode")
        req(st1_art.get("reasoning_effort") == "none", f"{ctx}: stage1 artifact reasoning_effort must be 'none'")
        st1_temp = st1_art.get("temperature")
        req(type(st1_temp) in (int, float) and math.isfinite(st1_temp) and st1_temp == 0,
            f"{ctx}: stage1 artifact requires temperature=0")
        req(st1_art.get("engine_revision") == rev, f"{ctx}: stage1 artifact engine_revision must match source.revision")
        req(is_exact_int(st1_art.get("gsm8k_total")) and st1_art.get("gsm8k_total") == 40
            and is_exact_int(st1_art.get("humaneval_total")) and st1_art.get("humaneval_total") == 20,
            f"{ctx}: stage1 artifact must record gsm8k_total=40 and humaneval_total=20")
        req(is_exact_int(st1_art.get("parity_matched")) and st1_art.get("parity_matched") == 5
            and is_exact_int(st1_art.get("parity_total")) and st1_art.get("parity_total") == 5
            and st1_art.get("exact_match_ar") is True,
            f"{ctx}: stage1 artifact must record 5/5 exact_match_ar=true")
        req(type(st1_art.get("parity_tokens")) is int and st1_art["parity_tokens"] == 64,
            f"{ctx}: stage1 artifact requires parity_tokens=64")
        req(is_exact_int(st1_art.get("gsm8k_correct")) and is_exact_int(ev_art.get("gsm8k_correct"))
            and st1_art.get("gsm8k_correct") == ev_art.get("gsm8k_correct") == scores["gsm8k"][0],
            f"{ctx}: stage1 artifact gsm8k_correct disagrees with eval.json")
        req(is_exact_int(st1_art.get("humaneval_pass")) and is_exact_int(ev_art.get("humaneval_pass"))
            and st1_art.get("humaneval_pass") == ev_art.get("humaneval_pass") == scores["humaneval"][0],
            f"{ctx}: stage1 artifact humaneval_pass disagrees with eval.json")
        pos_int(st1_art.get("total_completion_tokens"), f"{ctx}.stage1.total_completion_tokens")
        pos(st1_art.get("total_decode_s"), f"{ctx}.stage1.total_decode_s")
        pos(st1_art.get("sustained_tok_per_sec"), f"{ctx}.stage1.sustained_tok_per_sec")
        req(
            abs(st1_art["total_completion_tokens"] / float(st1_art["total_decode_s"]) - float(st1_art["sustained_tok_per_sec"]))
            <= 0.05 + 0.002 * float(st1_art["sustained_tok_per_sec"]),
            f"{ctx}: stage1 sustained_tok_per_sec disagrees with total_completion_tokens/total_decode_s",
        )
    req(ev_art.get("protocol_sha256") == proto_sha, f"{ctx}: eval artifact missing or mismatched protocol_sha256")
    expected_task_ids = {sk: proto_obj["suites"][sk]["task_ids_sha256"] for sk in FIRE_SUITES}
    req(ev_art.get("task_ids_sha256") == expected_task_ids, f"{ctx}: eval artifact task_ids_sha256 mismatch")
    req(is_exact_int(ev_art.get("parity_matched")) and ev_art.get("parity_matched") == 5
        and is_exact_int(ev_art.get("parity_total")) and ev_art.get("parity_total") == 5,
        f"{ctx}: eval artifact must record parity_matched=5, parity_total=5")
    req(
        ev_art.get("reasoning_effort") == effort,
        f"{ctx}: eval artifact reasoning_effort mismatch (expected {effort!r}, got {ev_art.get('reasoning_effort')!r})",
    )
    ru = ev_art.get("reasoning_usage")
    check_reasoning_usage(ru, effort, ctx, max_off_nonzero=legacy_pair[2] if is_legacy_pair else 0)
    tu = ev_art.get("token_usage")
    req(isinstance(tu, dict) and set(tu) == {"requests", "reported", "input_tokens", "output_tokens", "max_input_tokens"},
        f"{ctx}: eval artifact missing or malformed token_usage")
    req(all(type(n) is int and n >= 0 for n in tu.values()) and tu["requests"] == 240 and tu["reported"] == 240,
        f"{ctx}: token_usage must report all 240 items")
    peak_in = tu["max_input_tokens"]
    req(peak_in > 0 and peak_in + 239 <= tu["input_tokens"] <= peak_in * 240, f"{ctx}: inconsistent token_usage input bounds")
    suite_limits = proto_obj["decoding"]["max_tokens"]
    max_req_limit = max(int(suite_limits[sk]) for sk in FIRE_SUITES)
    total_req_limit = sum(60 * int(suite_limits[sk]) for sk in FIRE_SUITES)
    req(ru["max_tokens"] <= max_req_limit, f"{ctx}: reasoning_usage.max_tokens ({ru['max_tokens']}) exceeds manifest limit ({max_req_limit})")
    total_passed = sum(scores[sk][0] for sk in FIRE_SUITES)
    req(
        tu["output_tokens"] >= total_passed,
        f"{ctx}: token_usage.output_tokens ({tu['output_tokens']}) cannot be less than passed answers ({total_passed})",
    )
    req(
        tu["output_tokens"] + ru["total_tokens"] <= total_req_limit,
        f"{ctx}: combined output+reasoning tokens ({tu['output_tokens'] + ru['total_tokens']}) exceeds manifest limit ({total_req_limit})",
    )
    req("truncated_count" in ev_art, f"{ctx}: eval artifact missing truncated_count")
    tc = ev_art["truncated_count"]
    req(isinstance(tc, dict) and set(tc) == set(FIRE_SUITES), f"{ctx}: bad truncated_count keys")
    for sk in FIRE_SUITES:
        req(type(tc[sk]) is int and 0 <= tc[sk] <= 60, f"{ctx}: invalid truncated_count.{sk}")
    if revision == "quality_v1_6":
        check_v16_evidence(ev_art, proto_obj, ctx)
    req("solve_time" in ev_art, f"{ctx}: eval artifact missing solve_time")
    check_solve_time(ev_art["solve_time"], {"http_submit_to_body"}, ctx)
    if revision == "quality_v1_5":
        req(ev_sha in V15_ACCEPTED_EVALS,
            f"{ctx}: unlisted quality_v1_5 eval artifact SHA-256; new results require quality_v1_6")

    check_speed_run(sp_entry, sp_art, profile_key, effort, rev, ctx, is_legacy_pair)


def check_speed_run(sp_entry, sp_art, profile_key, effort, rev, ctx, is_legacy_pair=False):
    model_k, _, topo_k = PROFILES[profile_key]
    sampled = effort != "none"
    isolated = sampled and sp_art.get("speed_protocol_version") == SPEED_PROTOCOL_VERSION
    allowed_cold_cached = cold_cache_counts(model_k == "muse", isolated=isolated)
    cold_cache_description = " or ".join(map(str, allowed_cold_cached))
    expected_model = {"muse": "muse-glimmer-1.5-30b-nvfp4", "deep": "deepseek-v4.1-flash"}[model_k]
    sp_fields = set(sp_entry) - {"model", "sparks", "topology", "source"}
    req(sp_fields == {"decode", "prefill", "concurrency", "prefix_ms", "prefix_gain"},
        f"{ctx}.speed: incomplete sse fields")
    check_speed_fields(sp_entry, f"{ctx}.speed", sampled=sampled)
    check_artifact(sp_entry, profile_key, "speed", f"{ctx}.speed", effort=effort)
    req(sp_art.get("model") == expected_model, f"{ctx}.speed: artifact missing or mismatched model")
    req(sp_art.get("topology") == topo_k, f"{ctx}.speed: artifact missing or mismatched topology")
    sp_max_seq = None
    if not is_legacy_pair:
        req(sp_art.get("engine_revision") == rev, f"{ctx}.speed: artifact requires engine_revision matching source.revision")
        sp_max_seq = sp_art.get("max_seq")
        pos_int(sp_max_seq, f"{ctx}.speed.max_seq")
        req(isinstance(sp_art.get("url"), str) and bool(LOOPBACK_URL_RE.match(sp_art["url"])),
            f"{ctx}.speed: artifact url must be sanitized to loopback, got {sp_art.get('url')!r}")
        req(type(sp_art.get("conc_tokens")) is int and sp_art["conc_tokens"] == 128,
            f"{ctx}.speed: artifact requires conc_tokens=128 for publication, got {sp_art.get('conc_tokens')!r}")
    req(
        sp_art.get("reasoning_effort") == effort,
        f"{ctx}.speed: artifact reasoning_effort mismatch (expected {effort!r}, got {sp_art.get('reasoning_effort')!r})",
    )
    sp_mrt = sp_art.get("max_reasoning_tokens")
    if effort == "none":
        req("max_reasoning_tokens" not in sp_art, f"{ctx}.speed: artifact must not set max_reasoning_tokens when effort='none'")
    else:
        req(type(sp_mrt) is int and 1 <= sp_mrt <= 16384, f"{ctx}.speed: artifact requires max_reasoning_tokens in 1..16384, got {sp_mrt!r}")
    req(set(sp_art["workloads"]) == WORKLOADS, f"{ctx}.speed: incomplete workloads")
    for wk, sample in sp_art["workloads"].items():
        pos_int(sample.get("prompt_tokens"), f"{ctx}.speed.workloads.{wk}.prompt_tokens")
        wct = sample.get("completion_tokens")
        wrt = sample.get("reasoning_tokens")
        req(type(wrt) is int and wrt >= 0, f"{ctx}.speed.workloads.{wk}: missing reasoning_tokens")
        if sampled:
            check_sampled_trial(sample, 256 + sp_mrt, WORKLOAD_SEEDS[wk], model_k,
                                f"{ctx}.speed.workloads.{wk}", min_visible=0)
        else:
            req(is_exact_int(wct) and wct == 256, f"{ctx}.speed.workloads.{wk}: completion_tokens must be 256, got {wct!r}")
            req(wrt == 0, f"{ctx}.speed.workloads.{wk}: effort=none requires reasoning_tokens=0, got {wrt!r}")
            if "finish_reason" in sample or not is_legacy_pair:
                req(sample.get("finish_reason") in {"length", "stop"},
                    f"{ctx}.speed.workloads.{wk}: invalid finish_reason {sample.get('finish_reason')!r}")
        tm = sample.get("timings")
        req(isinstance(tm, dict), f"{ctx}.speed.workloads.{wk}: missing timings")
        if not is_legacy_pair:
            req(set(tm) <= ALLOWED_TIMINGS_KEYS,
                f"{ctx}.speed.workloads.{wk}.timings: unexpected keys {sorted(set(tm) - ALLOWED_TIMINGS_KEYS)}")
            for tk, tv in tm.items():
                req(type(tv) in (int, float, bool, str) and (not isinstance(tv, str) or len(tv) <= 64),
                    f"{ctx}.speed.workloads.{wk}.timings.{tk}: non-scalar or oversized telemetry value")
        req("prompt_tokens" in tm and is_exact_int(tm["prompt_tokens"]) and tm["prompt_tokens"] == sample["prompt_tokens"],
            f"{ctx}.speed.workloads.{wk}: timings.prompt_tokens missing or disagrees with prompt_tokens")
        req("completion_tokens" in tm, f"{ctx}.speed.workloads.{wk}: timings missing completion_tokens")
        tm_ct = tm["completion_tokens"]
        tm_family = timings_mode_family(tm.get("mode"))
        req(tm_family is not None, f"{ctx}.speed.workloads.{wk}: timings.mode has unknown family")
        cap = 256 if effort == "none" else 256 + sp_mrt
        if tm_family == "deep":
            req(
                type(tm_ct) is int and tm_ct == wct + wrt and tm_ct <= cap,
                f"{ctx}.speed.workloads.{wk}: timings.completion_tokens ({tm_ct}) must equal completion_tokens + reasoning_tokens ({wct + wrt}) and <= {cap}",
            )
        else:
            req(
                type(tm_ct) is int and wct + wrt <= tm_ct <= cap,
                f"{ctx}.speed.workloads.{wk}: timings.completion_tokens ({tm_ct}) disagrees with bounds {wct + wrt}..{cap}",
            )
        if sampled:
            req(tm_ct == sample["generated_tokens"],
                f"{ctx}.speed.workloads.{wk}: timings.completion_tokens must match generated_tokens")
        if not is_legacy_pair or "cached_prefix_tokens" in tm:
            req("cached_prefix_tokens" in tm,
                f"{ctx}.speed.workloads.{wk}: timings missing cached_prefix_tokens")
            tm_cached = tm["cached_prefix_tokens"]
            req(type(tm_cached) is int and 0 <= tm_cached < sample["prompt_tokens"],
                f"{ctx}.speed.workloads.{wk}: invalid timings.cached_prefix_tokens ({tm_cached!r})")
            if isolated:
                req(tm_cached in allowed_cold_cached,
                    f"{ctx}.speed.workloads.{wk}: cold timings.cached_prefix_tokens must be {cold_cache_description}, got {tm_cached!r}")
        if not sampled:
            pos(sample.get("ttft_ms"), f"{ctx}.speed.workloads.{wk}.ttft_ms")
            pos(sample.get("total_ms"), f"{ctx}.speed.workloads.{wk}.total_ms")
            check_decode_timing(sample["total_ms"], sample["ttft_ms"], wct, sample["decode_tps"], f"{ctx}.speed.workloads.{wk}")
    workloads = sp_art["workloads"].values()
    if sampled:
        check_short_answer_count(sp_art, workloads, f"{ctx}.speed")
    if sampled and any(w["cut"] or is_short_answer(w) for w in workloads):
        req(sp_art["avg_decode_tps"] is None, f"{ctx}.speed: avg_decode_tps must be null when a workload was cut or short")
    elif not is_legacy_pair or "avg_decode_tps" in sp_art:
        req("avg_decode_tps" in sp_art, f"{ctx}.speed: artifact missing avg_decode_tps")
        pos(sp_art["avg_decode_tps"], f"{ctx}.speed.avg_decode_tps")
        mean_dec = sum(w["decode_tps"] for w in sp_art["workloads"].values()) / len(sp_art["workloads"])
        req(abs(mean_dec - float(sp_art["avg_decode_tps"])) <= 0.02,
            f"{ctx}.speed: avg_decode_tps ({sp_art['avg_decode_tps']}) disagrees with workload mean ({mean_dec:.2f})")
    for pl, pf in sp_art["prefill"].items():
        if not is_legacy_pair:
            pf_cached = pf.get("cached_prefix_tokens")
            req(
                type(pf_cached) is int and pf_cached in allowed_cold_cached,
                f"{ctx}.speed.prefill.{pl}: cached_prefix_tokens must be {cold_cache_description}, got {pf_cached!r}",
            )
            req(
                pf_cached < pf["prompt_tokens"],
                f"{ctx}.speed.prefill.{pl}: cached_prefix_tokens ({pf_cached}) must be less than prompt_tokens ({pf['prompt_tokens']})",
            )
            if sampled:
                check_sampled_trial(pf, 4 + sp_mrt, PREFILL_SEEDS[int(pl)], model_k, f"{ctx}.speed.prefill.{pl}")
            else:
                pos_int(pf.get("completion_tokens"), f"{ctx}.speed.prefill.{pl}.completion_tokens")
                req(pf["completion_tokens"] <= 4,
                    f"{ctx}.speed.prefill.{pl}: completion_tokens ({pf['completion_tokens']}) exceeds budget (4)")
                req(pf.get("finish_reason") in {"length", "stop"},
                    f"{ctx}.speed.prefill.{pl}: invalid finish_reason {pf.get('finish_reason')!r}")
        else:
            pf_cached = 0
        pos(pf.get("prefill_ms"), f"{ctx}.speed.prefill.{pl}.prefill_ms")
        if not sampled or pf["ttft_ms"] is not None:
            pos(pf.get("ttft_ms"), f"{ctx}.speed.prefill.{pl}.ttft_ms")
            req(float(pf["ttft_ms"]) >= float(pf["prefill_ms"]) - 0.02,
                f"{ctx}.speed.prefill.{pl}: ttft_ms ({pf['ttft_ms']}) cannot be less than prefill_ms ({pf['prefill_ms']})")
        pf_computed = pf["prompt_tokens"] - pf_cached
        req(
            abs(float(pf["prefill_ms"]) * float(pf["prefill_tps"]) - 1000.0 * pf_computed)
            <= 0.006 * float(pf["prefill_tps"]) + 0.06 * float(pf["prefill_ms"]),
            f"{ctx}.speed.prefill.{pl}: prefill_tps disagrees with {'prompt_tokens/prefill_ms' if is_legacy_pair else '(prompt_tokens - cached_prefix_tokens)/prefill_ms'}",
        )
    pc = sp_art["prefix_cache"]
    if sampled:
        for turn, seed in PREFIX_SEEDS.items():
            row = {k: pc[f"{turn}_{k}"] for k in SAMPLED_TRIAL_SCHEMA}
            check_sampled_trial(row, 32 + sp_mrt, seed, model_k, f"{ctx}.speed.prefix_cache.{turn}")
    elif not is_legacy_pair:
        for turn in PREFIX_SEEDS:
            pos_int(pc.get(f"{turn}_completion_tokens"), f"{ctx}.speed.prefix_cache.{turn}_completion_tokens")
            fr = pc.get(f"{turn}_finish_reason")
            req(pc[f"{turn}_completion_tokens"] <= 32,
                f"{ctx}.speed.prefix_cache.{turn}_completion_tokens ({pc[f'{turn}_completion_tokens']}) exceeds 32")
            req(fr in {"length", "stop"}, f"{ctx}.speed.prefix_cache.{turn}_finish_reason: invalid {fr!r}")
            trt = pc.get(f"{turn}_reasoning_tokens")
            req(type(trt) is int and trt == 0,
                f"{ctx}.speed.prefix_cache.{turn}_reasoning_tokens must be present and 0")
    if not sampled:
        pos(pc.get("turn1_ttft_ms"), f"{ctx}.speed.prefix_cache.turn1_ttft_ms")
        pos(pc.get("turn2_ttft_ms"), f"{ctx}.speed.prefix_cache.turn2_ttft_ms")
    pos_int(pc.get("turn1_prompt_tokens"), f"{ctx}.speed.prefix_cache.turn1_prompt_tokens")
    if isolated:
        t1c = pc.get("turn1_cached_tokens")
        req(type(t1c) is int and t1c in allowed_cold_cached and t1c < pc["turn1_prompt_tokens"],
            f"{ctx}.speed.prefix_cache: cold turn1_cached_tokens must be {cold_cache_description} and less than turn1_prompt_tokens, got {t1c!r}")
    pos_int(pc.get("turn2_prompt_tokens"), f"{ctx}.speed.prefix_cache.turn2_prompt_tokens")
    req(pc["turn2_prompt_tokens"] > pc["turn1_prompt_tokens"], f"{ctx}.speed.prefix_cache: turn2_prompt_tokens must exceed turn1")
    t2c = pc.get("turn2_cached_tokens")
    req(type(t2c) is int and 0 <= t2c < pc["turn2_prompt_tokens"],
        f"{ctx}.speed.prefix_cache: invalid turn2_cached_tokens ({t2c!r})")
    if sampled and (pc["turn1_cut"] or pc["turn2_cut"]):
        req(pc["speedup_x"] is None, f"{ctx}.speed.prefix_cache: speedup_x must be null when a turn was cut")
    else:
        req(pc["speedup_x"] is not None and pc["speedup_x"] >= 0, f"{ctx}.speed.prefix_cache: expected measured speedup_x")
        req(abs(float(pc["turn1_ttft_ms"]) / max(float(pc["turn2_ttft_ms"]), 0.1) - float(pc["speedup_x"])) <= 0.02,
            f"{ctx}.speed.prefix_cache: speedup_x disagrees with turn1/turn2 ttft")
    for c_str, cv in sp_art["concurrency"].items():
        cctx = f"{ctx}.speed.concurrency.{c_str}"
        req(is_exact_int(cv.get("users")) and cv["users"] > 0 and str(cv["users"]) == c_str,
            f"{cctx}: users must match level {c_str}")
        pos(cv.get("wall_s"), f"{cctx}.wall_s")
        if sampled:
            trials = cv["trials"]
            req(len(trials) == cv["users"], f"{cctx}: expected one trial per user")
            for slot, trial in enumerate(trials):
                check_sampled_trial(trial, 128 + sp_mrt, concurrency_seed(cv["users"], slot), model_k, f"{cctx}.trials[{slot}]")
                pos_int(trial["prompt_tokens"], f"{cctx}.trials[{slot}].prompt_tokens")
                if isolated:
                    cached = trial.get("cached_prefix_tokens")
                    req(type(cached) is int and cached in allowed_cold_cached and cached < trial["prompt_tokens"],
                        f"{cctx}.trials[{slot}]: cold cached_prefix_tokens must be {cold_cache_description} and less than prompt_tokens, got {cached!r}")
                req(trial["total_ms"] <= cv["wall_s"] * 1000 + 1, f"{cctx}: trial exceeds wall_s")
            req(cv["total_tokens"] == sum(t["completion_tokens"] for t in trials), f"{cctx}: total_tokens must match trials")
            for aggregate, field, digits in (("per_user_tps", "decode_tps", 2), ("avg_ttft_ms", "ttft_ms", 1)):
                values = [t[field] for t in trials]
                expected = None if None in values else round(sum(values) / len(values), digits)
                req(cv[aggregate] == expected, f"{cctx}: {aggregate} disagrees with trials")
        else:
            pos_int(cv.get("total_tokens"), f"{cctx}.total_tokens")
            req(cv["users"] <= cv["total_tokens"] <= cv["users"] * 128,
                f"{cctx}: total_tokens ({cv['total_tokens']}) outside {cv['users']}..{cv['users'] * 128}")
            pos(cv.get("per_user_tps"), f"{cctx}.per_user_tps")
            pos(cv.get("avg_ttft_ms"), f"{cctx}.avg_ttft_ms")
            req(float(cv["avg_ttft_ms"]) <= float(cv["wall_s"]) * 1000.0 + 1.0,
                f"{cctx}: avg_ttft_ms ({cv['avg_ttft_ms']}) exceeds wall_s ({cv['wall_s']}s)")
        req(
            abs(float(cv["wall_s"]) * float(cv["agg_tps"]) - cv["total_tokens"])
            <= 0.0006 * float(cv["agg_tps"]) + 0.006 * float(cv["wall_s"]),
            f"{ctx}.speed.concurrency.{c_str}: agg_tps disagrees with total_tokens/wall_s",
        )
    req("context_sweep" in sp_art, f"{ctx}: speed artifact must include 18-trial context_sweep")
    if isinstance(sp_art["context_sweep"], dict):
        check_shared_fields(sp_art, sp_art["context_sweep"], f"{ctx}.speed.context_sweep",
                        skip=frozenset((*STAGE_CLOCK_SCHEMA, "short_answer_count", "cache_salt_check")))
    check_context_sweep(
        sp_art["context_sweep"],
        f"{ctx}.speed",
        is_ready=True,
        expected_effort=effort,
        profile_key=profile_key,
        expected_revision=rev,
        expected_max_reasoning_tokens=sp_mrt,
        require_mode=not is_legacy_pair,
        expected_max_seq=sp_max_seq,
        is_legacy=is_legacy_pair,
    )
    if not is_legacy_pair:
        cs_sizes = sp_art["context_sweep"].get("sizes") if isinstance(sp_art["context_sweep"].get("sizes"), dict) else sp_art["context_sweep"]
        all_prompts = (
            [w["prompt_tokens"] for w in sp_art["workloads"].values()]
            + [pf["prompt_tokens"] for pf in sp_art["prefill"].values()]
            + [pc["turn1_prompt_tokens"], pc["turn2_prompt_tokens"]]
            + [
                tr["prompt_tokens"]
                for sz_k in ("1024", "8192", "32768")
                for kind in ("fresh", "followup")
                for tr in cs_sizes[sz_k][kind]
            ]
        )
        if sampled:
            all_prompts.extend(t["prompt_tokens"] for level in sp_art["concurrency"].values() for t in level["trials"])
        max_prompt = max(all_prompts)
        whole_budget = 256 if effort == "none" else 256 + sp_mrt
        req(
            sp_max_seq >= max_prompt + whole_budget + MAX_SEQ_SERVER_RESERVE,
            f"{ctx}.speed: max_seq ({sp_max_seq}) must be >= largest prompt ({max_prompt}) + budget ({whole_budget}) + reserve ({MAX_SEQ_SERVER_RESERVE})",
        )


def check_score_map(scores, ctx, allow_pct=False):
    req(isinstance(scores, dict) and len(scores) > 0, f"{ctx}: scores must be non-empty object")
    req(set(scores) <= SUITES, f"{ctx}: unknown suites {set(scores) - SUITES}")
    for suite, val in scores.items():
        if isinstance(val, list):
            req(len(val) == 2 and type(val[0]) is int and type(val[1]) is int and 0 <= val[0] <= val[1] and val[1] > 0,
                f"{ctx}.{suite}: expected [passed, total]")
        elif allow_pct and type(val) in (int, float) and math.isfinite(val) and 0.0 <= val <= 100.0:
            pass
        else:
            raise ValueError(f"{ctx}.{suite}: invalid score format")


def check_concurrency_sweep_meta(meta, profile_key, ctx, expected_effort="none", expected_revision=None, anchor_speed=None):
    model_k, _, topo_k = PROFILES[profile_key]
    expected_model = {"muse": "muse-glimmer-1.5-30b-nvfp4", "deep": "deepseek-v4.1-flash"}[model_k]
    req(isinstance(meta, dict) and set(meta) == {"artifact", "sha256", "revision", "measured_at"},
        f"{ctx}: invalid keys")
    req(isinstance(meta["sha256"], str) and bool(HEX64.match(meta["sha256"])), f"{ctx}: invalid sha256")
    req(isinstance(meta["revision"], str) and bool(HEX40.match(meta["revision"])) and meta["revision"] != ZERO_SHA, f"{ctx}: invalid revision")
    req(isinstance(expected_revision, str) and bool(HEX40.match(expected_revision)) and expected_revision != ZERO_SHA,
        f"{ctx}: missing valid anchor speed revision")
    req(meta["revision"] == expected_revision, f"{ctx}: revision must match speed revision")
    req(is_valid_iso_utc(meta["measured_at"]), f"{ctx}: invalid measured_at")
    art = resolve_repo_artifact(meta["artifact"], ctx)
    req(hashlib.sha256(art.read_bytes()).hexdigest() == meta["sha256"], f"{ctx}: sha256 mismatch")
    art_obj = load_strict_json_file(art, ctx)
    check_artifact_schema(art_obj, "stage4", ctx)
    check_shared_fields(
        {
            "version": 1,
            "setup": profile_key,
            "model": expected_model,
            "topology": topo_k,
            "engine_revision": meta["revision"],
            "reasoning_effort": expected_effort,
        },
        art_obj,
        ctx,
    )
    req_int(art_obj.get("version"), f"{ctx}.version", eq=1)
    req(art_obj.get("setup") == profile_key and art_obj.get("engine_revision") == meta["revision"],
        f"{ctx}: artifact setup/revision mismatch")
    req(art_obj.get("model") == expected_model, f"{ctx}: artifact model mismatch")
    req(art_obj.get("topology") == topo_k, f"{ctx}: artifact topology mismatch")
    req(art_obj.get("reasoning_effort") == expected_effort,
        f"{ctx}: artifact reasoning_effort mismatch (expected {expected_effort!r}, got {art_obj.get('reasoning_effort')!r})")
    req_int(art_obj.get("output_budget"), f"{ctx}.output_budget", eq=256)
    req(type(art_obj.get("max_concurrent_slots")) is int and art_obj["max_concurrent_slots"] > 0,
        f"{ctx}: missing positive max_concurrent_slots")
    req(isinstance(art_obj.get("sizes"), dict) and len(art_obj["sizes"]) > 0,
        f"{ctx}: sizes must be non-empty")
    req(isinstance(anchor_speed, dict), f"{ctx}: missing anchor speed entry")
    req(anchor_speed.get("source", {}).get("revision") == meta["revision"],
        f"{ctx}: revision disagrees with anchor speed revision")
    anchor_rel = anchor_speed.get("source", {}).get("artifact")
    anchor_path = resolve_repo_artifact(anchor_rel, f"{ctx}.anchor")
    anchor_sp = load_strict_json_file(anchor_path, f"{ctx}.anchor")
    anchor_cs = anchor_sp.get("context_sweep")
    req(isinstance(anchor_cs, dict), f"{ctx}: anchor speed artifact missing context_sweep")
    check_shared_fields(anchor_cs, art_obj, f"{ctx}.anchor", skip=frozenset({"sizes", "max_seq"}))
    req(anchor_cs.get("model") == art_obj["model"] and anchor_cs.get("topology") == art_obj["topology"]
        and anchor_cs.get("setup") == art_obj["setup"]
        and anchor_cs.get("reasoning_effort") == art_obj["reasoning_effort"]
        and anchor_cs.get("engine_revision") == art_obj["engine_revision"]
        and is_exact_int(anchor_cs.get("output_budget")) and anchor_cs.get("output_budget") == 256,
        f"{ctx}: sweep metadata disagrees with Stage 3 context_sweep anchor")
    anchor_sizes = anchor_cs.get("sizes") if isinstance(anchor_cs.get("sizes"), dict) else anchor_cs
    anchor_seen_pids = set()
    for sz_k, sz_obj in art_obj["sizes"].items():
        req(sz_k in {"1024", "8192", "32768"}, f"{ctx}: invalid size {sz_k}")
        req(isinstance(sz_obj, dict) and set(sz_obj) <= ALLOWED_STAGE4_SIZE_KEYS,
            f"{ctx}.{sz_k}: unexpected keys")
        req(sz_k in anchor_sizes, f"{ctx}: size {sz_k} missing from Stage 3 context_sweep anchor")
        anchor_fresh = anchor_sizes[sz_k].get("fresh") if isinstance(anchor_sizes[sz_k], dict) else None
        sz_int = int(sz_k)
        # Validate Stage 4 anchor fresh trials with the exact same Stage 3 fresh-trial validator,
        # regardless of whether the profile's status is "ready" or "tuning".
        check_context_sweep_fresh_trials(
            anchor_fresh, sz_int, f"{ctx}.{sz_k}.anchor.fresh",
            is_ready=True, eff=expected_effort, model_k=model_k, cs_mrt=None, seen_pids=anchor_seen_pids,
        )
        l1_vals = [1000.0 * tr["completion_tokens"] / tr["total_ms"] for tr in anchor_fresh]
        ok_rates: list[tuple[int, float]] = [(1, float(statistics.median(l1_vals)))]
        req(sz_obj.get("stop_reason") in {"decline", "useful_decline", "capacity_exceeded", "safety_limit"},
            f"{ctx}.{sz_k}: invalid stop_reason")
        req(type(sz_obj.get("peak_confirmed")) is bool, f"{ctx}.{sz_k}: missing peak_confirmed")
        if sz_obj["stop_reason"] == "safety_limit":
            req(sz_obj["peak_confirmed"] is False, f"{ctx}.{sz_k}: safety_limit must have peak_confirmed=false")
        lvls = sz_obj.get("levels")
        req(isinstance(lvls, dict) and "1" in lvls, f"{ctx}.{sz_k}: missing level 1")
        req(lvls["1"].get("status") == "ok" and lvls["1"].get("source") == "context_sweep_anchor",
            f"{ctx}.{sz_k}: level 1 must be context_sweep_anchor")
        if sz_obj["stop_reason"] in {"decline", "useful_decline", "safety_limit"}:
            req({"1", "2", "4", "8"} <= set(lvls), f"{ctx}.{sz_k}: {sz_obj['stop_reason']} sweep must cover at least 1, 2, 4, 8")
        has_doubling_cap_level = False
        for c_str, lv in lvls.items():
            req(isinstance(c_str, str) and c_str.isdigit() and int(c_str) >= 1 and str(int(c_str)) == c_str,
                f"{ctx}.{sz_k}: invalid concurrency level key {c_str!r}")
            c_int = int(c_str)
            req(isinstance(lv, dict) and set(lv) <= ALLOWED_STAGE4_LEVEL_KEYS, f"{ctx}.{sz_k}.c{c_str}: unexpected keys")
            st = lv.get("status")
            req(st in {"ok", "capacity_exceeded"}, f"{ctx}.{sz_k}.c{c_str}: invalid status")
            if st == "capacity_exceeded":
                req(c_str != "1" and lv.get("reason") == "server_capacity" and lv.get("confirmed") is True,
                    f"{ctx}.{sz_k}.c{c_str}: capacity_exceeded must have reason=server_capacity and confirmed=true")
                if (c_int & (c_int - 1)) == 0:
                    has_doubling_cap_level = True
            elif c_str != "1":
                reps = lv.get("repeats")
                req(isinstance(reps, list) and len(reps) == 3, f"{ctx}.{sz_k}.c{c_str}: expected 3 repeats")
                rep_rates = []
                for ri, rep in enumerate(reps):
                    req(isinstance(rep, dict) and set(rep) <= ALLOWED_STAGE4_REPEAT_KEYS,
                        f"{ctx}.{sz_k}.c{c_str}.repeats[{ri}]: unexpected keys")
                    pos(rep.get("wall_ms"), f"{ctx}.{sz_k}.c{c_str}.repeats[{ri}].wall_ms")
                    reqs = rep.get("requests")
                    req(isinstance(reqs, list) and len(reqs) == int(c_str),
                        f"{ctx}.{sz_k}.c{c_str}.repeats[{ri}]: expected {c_str} slot requests")
                    for si, rq in enumerate(reqs):
                        rctx = f"{ctx}.{sz_k}.c{c_str}.repeats[{ri}].requests[{si}]"
                        req(isinstance(rq, dict) and set(rq) <= ALLOWED_STAGE4_REQ_KEYS, f"{rctx}: unexpected keys")
                        req(rq.get("ok") is True, f"{rctx}: request must have ok=true")
                        req(isinstance(rq.get("prompt_id"), str) and len(rq["prompt_id"]) > 0, f"{rctx}: missing prompt_id")
                        pos_int(rq.get("prompt_tokens"), f"{rctx}.prompt_tokens")
                        req(abs(rq["prompt_tokens"] - sz_int) <= 32, f"{rctx}: prompt_tokens outside {sz_int}+/-32")
                        rct = rq.get("cached_prefix_tokens")
                        req(type(rct) is int and (rct == 0 or (model_k != "deep" and rct == 68)),
                            f"{rctx}: invalid cached_prefix_tokens {rct!r}")
                        pos_int(rq.get("completion_tokens"), f"{rctx}.completion_tokens")
                        rrt = rq.get("reasoning_tokens")
                        req(type(rrt) is int and rrt >= 0, f"{rctx}: missing reasoning_tokens")
                        if expected_effort == "none":
                            req(rrt == 0, f"{rctx}: effort=none requires reasoning_tokens=0")
                        pos(rq.get("ttft_ms"), f"{rctx}.ttft_ms")
                        pos(rq.get("total_ms"), f"{rctx}.total_ms")
                        pos(rq.get("decode_tps"), f"{rctx}.decode_tps")
                        check_decode_timing(rq["total_ms"], rq["ttft_ms"], rq["completion_tokens"], rq["decode_tps"], rctx)
                    rep_rates.append(1000.0 * sum(r["completion_tokens"] for r in reqs) / rep["wall_ms"])
                ok_rates.append((int(c_str), float(statistics.median(rep_rates))))
        if sz_obj["stop_reason"] == "capacity_exceeded":
            req(has_doubling_cap_level,
                f"{ctx}.{sz_k}: stop_reason=capacity_exceeded requires at least one confirmed capacity_exceeded doubling level (2, 4, 8, ...)")
        else:
            req(not has_doubling_cap_level,
                f"{ctx}.{sz_k}: capacity_exceeded at doubling level requires stop_reason=capacity_exceeded (got {sz_obj['stop_reason']!r})")
        req("peak_concurrency" in sz_obj, f"{ctx}.{sz_k}: missing peak_concurrency")
        pk = sz_obj["peak_concurrency"]
        req(type(pk) is int and pk >= 1 and str(pk) in lvls and lvls[str(pk)].get("status") == "ok",
            f"{ctx}.{sz_k}: peak_concurrency ({pk!r}) must match a tested ok level")
        expected_peak, _ = max(ok_rates, key=lambda kv: (kv[1], -kv[0]))
        req(pk == expected_peak,
            f"{ctx}.{sz_k}: peak_concurrency ({pk}) disagrees with best ok level ({expected_peak})")


def validate():
    for revision, shas in LOCAL_MANIFEST_SHAS.items():
        for effort in shas:
            load_local_protocol_manifest(revision, effort)

    data = load_strict_json_file(REPORT, "v1.json")
    req({"version", "status", "references", "speed", "quality"} <= set(data) <= {"version", "status", "references", "speed", "quality", "concurrency_sweep", "variants"}, "Unexpected top-level keys")
    req_int(data.get("version"), "version", eq=1)

    # References
    refs = data["references"]
    req({"muse", "deep"} <= set(refs) <= {"muse", "deep", "deep4-ring"},
        "references must cover muse and deep; only deep4-ring may override a family reference")
    for model_key, r in refs.items():
        req(set(r) <= {"model_card", "drafter_card", "harness", "baselines"}, f"references.{model_key}: bad keys")
        mc = r.get("model_card", {})
        req(isinstance(mc, dict) and mc.get("label") and URL_RE.match(str(mc.get("url", ""))),
            f"references.{model_key}.model_card invalid")
        if "drafter_card" in r:
            dc = r["drafter_card"]
            req(isinstance(dc, dict) and dc.get("label") and URL_RE.match(str(dc.get("url", ""))),
                f"references.{model_key}.drafter_card invalid")
        h = r.get("harness", {})
        req(isinstance(h, dict) and h.get("speed") and h.get("quality"), f"references.{model_key}.harness incomplete")
        for hk in ("speed", "quality"):
            req((ROOT / h[hk]).is_file(), f"references.{model_key}.harness.{hk} missing file: {h[hk]}")

    # Status
    status = data["status"]
    req(set(status) == set(PROFILES), "status must define every profile")
    for k, st in status.items():
        req(st in STATUSES, f"status.{k}: invalid status {st}")

    # Speed
    speed = data["speed"]
    quality = data["quality"]
    req(set(speed) == set(PROFILES), "speed must cover every profile")
    for key, run in speed.items():
        model, sparks, topo = PROFILES[key]
        req(run.get("model") == model and is_exact_int(run.get("sparks")) and run.get("sparks") == sparks and run.get("topology") == topo,
            f"speed.{key}: hardware/model mismatch")
        fields = set(run) - {"model", "sparks", "topology", "source"}
        check_source(run["source"], {"sse"}, f"speed.{key}")
        art_rel = run.get("source", {}).get("artifact")
        art_data = load_strict_json_file(ROOT / art_rel, f"speed.{key}") if art_rel else None
        is_ready = status.get(key) == "ready"
        is_legacy = is_ready and _is_legacy_pair(key, run, quality.get(key))
        if is_ready and art_data is not None and not is_legacy:
            check_artifact_schema(art_data, "speed", f"speed.{key}")
        req(fields == {"decode", "prefill", "concurrency", "prefix_ms", "prefix_gain"},
            f"speed.{key}: incomplete sse fields")
        check_speed_fields(run, f"speed.{key}")
        check_artifact(run, key, "speed", f"speed.{key}", effort="none" if is_ready else None)
        if art_data is not None and "context_sweep" in art_data:
            check_context_sweep(
                art_data["context_sweep"],
                f"speed.{key}",
                is_ready=is_ready,
                expected_effort="none" if is_ready else None,
                profile_key=key,
                expected_revision=run["source"].get("revision") if is_ready else None,
                is_legacy=is_legacy,
            )

    # Quality
    req(set(quality) <= set(PROFILES), "quality contains unknown profile")
    for key, run in quality.items():
        model, sparks, topo = PROFILES[key]
        req(run.get("model") == model and is_exact_int(run.get("sparks")) and run.get("sparks") == sparks and run.get("topology") == topo,
            f"quality.{key}: hardware/model mismatch")
        check_source(run["source"], {"eval"}, f"quality.{key}")
        if status.get(key) == "ready" and not _is_legacy_pair(key, speed.get(key), run):
            check_local_eval_schema(load_strict_json_file(ROOT / run["source"]["artifact"], f"quality.{key}"), f"quality.{key}")
        check_artifact(run, key, "quality", f"quality.{key}", effort="none" if status.get(key) == "ready" else None)
        fields = set(run) - {"model", "sparks", "topology", "source"}
        req(fields <= {"scores", "exact_match_ar", "reference_scores", "index_v1"}, f"quality.{key}: unexpected keys")
        req("scores" in run, f"quality.{key}: missing scores")
        check_score_map(run["scores"], f"quality.{key}.scores", allow_pct=False)
        if status.get(key) == "ready":
            req("exact_match_ar" in run, f"quality.{key}: ready profile missing exact_match_ar")
        if "exact_match_ar" in run:
            req(type(run["exact_match_ar"]) is bool, f"quality.{key}.exact_match_ar must be bool")
        if "reference_scores" in run:
            check_score_map(run["reference_scores"], f"quality.{key}.reference_scores", allow_pct=True)
        if "index_v1" in run:
            iv = run["index_v1"]
            req(isinstance(iv, dict) and set(iv) == {"protocol_sha256", "weights_revision", "quantization"},
                f"quality.{key}.index_v1: invalid keys")
            req(isinstance(iv["protocol_sha256"], str) and bool(HEX64.match(iv["protocol_sha256"])), f"quality.{key}.index_v1.protocol_sha256 invalid")
            req(isinstance(iv["weights_revision"], str) and bool(HEX40.match(iv["weights_revision"])) and iv["weights_revision"] != ZERO_SHA, f"quality.{key}.index_v1.weights_revision invalid")
            req(isinstance(iv["quantization"], str) and len(iv["quantization"]) > 0, f"quality.{key}.index_v1.quantization invalid")
            req("revision" in run["source"], f"quality.{key}: index_v1 requires source.revision")

    # Optional Stage 4: Concurrency Sweep (required for shared-use streaks, optional for solo-only ready profiles)
    if "concurrency_sweep" in data:
        cs_map = data["concurrency_sweep"]
        req(isinstance(cs_map, dict) and set(cs_map) <= set(PROFILES), "concurrency_sweep contains unknown profile")
        for key, meta in cs_map.items():
            sp_entry = speed.get(key)
            req(isinstance(sp_entry, dict) and isinstance(sp_entry.get("source"), dict) and "revision" in sp_entry["source"],
                f"concurrency_sweep.{key}: requires speed.source.revision")
            check_concurrency_sweep_meta(
                meta, key, f"concurrency_sweep.{key}",
                expected_effort="none",
                expected_revision=sp_entry["source"]["revision"],
                anchor_speed=sp_entry,
            )

    # Readiness Gate (Stages 1-3 strictly enforced for every ready profile)
    stage1_registry: dict[tuple[str, str], tuple[tuple[int, int], tuple[int, int]]] = {}
    for key, st in status.items():
        if st == "ready":
            req(key in speed, f"ready profile {key} missing speed")
            req(key in quality and quality[key].get("scores"), f"ready profile {key} missing quality scores")
            model = PROFILES[key][0]
            req(model in refs, f"ready profile {key} missing references")
            check_ready_run(speed[key], quality[key], key, "none", f"ready profile {key}", stage1_registry=stage1_registry)

    # Optional multi-effort local variants
    if "variants" in data:
        variants = data["variants"]
        req(isinstance(variants, dict), "variants must be object")
        seen_pe = set()
        for slug, var in variants.items():
            req(bool(SLUG_RE.match(slug)), f"variants.{slug}: invalid slug")
            req(isinstance(var, dict), f"variants.{slug}: must be object")
            req("concurrency_sweep" not in var,
                f"variants.{slug}: concurrency_sweep is not supported for variants yet (planned for TASK-35)")
            req({"profile", "reasoning_effort", "status"} <= set(var) <= {"profile", "reasoning_effort", "status", "speed", "quality"},
                f"variants.{slug}: invalid keys")
            prof = var["profile"]
            eff = var["reasoning_effort"]
            vst = var["status"]
            req(prof in PROFILES, f"variants.{slug}: unknown profile {prof}")
            model_p, sparks_p, topo_p = PROFILES[prof]
            req(eff in MODEL_EFFORTS[model_p], f"variants.{slug}: reasoning_effort {eff!r} is not supported by {model_p}")
            req(vst in STATUSES, f"variants.{slug}: invalid status {vst}")
            req((prof, eff) not in seen_pe, f"variants.{slug}: duplicate (profile, reasoning_effort) {(prof, eff)}")
            seen_pe.add((prof, eff))
            for section in ("speed", "quality"):
                if section in var:
                    sec = var[section]
                    req(isinstance(sec, dict), f"variants.{slug}.{section}: must be object")
                    for hw_k, hw_exp in (("model", model_p), ("sparks", sparks_p), ("topology", topo_p)):
                        if hw_k in sec:
                            if hw_k == "sparks":
                                req(is_exact_int(sec[hw_k]) and sec[hw_k] == hw_exp, f"variants.{slug}.{section}: hardware/model mismatch")
                            else:
                                req(sec[hw_k] == hw_exp, f"variants.{slug}.{section}: hardware/model mismatch")
                    check_source(sec.get("source"), {"sse" if section == "speed" else "eval"}, f"variants.{slug}.{section}")
                    ctx = f"variants.{slug}.{section}"
                    if vst != "ready":
                        if section == "speed" and eff != "none":
                            source = sec["source"]
                            artifact = load_strict_json_file(ROOT / source["artifact"], ctx)
                            check_sampled_speed_schema(artifact, eff, ctx, verified_sha=source["sha256"])
                            req("revision" in source, f"{ctx}: requires source.revision")
                            check_speed_run(sec, artifact, prof, eff, source["revision"], f"variants.{slug}")
                        else:
                            check_artifact(sec, prof, section, ctx, effort=eff)
                    if section == "quality" and "scores" in sec:
                        check_score_map(sec["scores"], f"variants.{slug}.quality.scores", allow_pct=False)
            if vst == "ready":
                req("speed" in var and "quality" in var, f"variants.{slug}: ready variant requires speed and quality")
                req(model_p in refs, f"variants.{slug}: missing references for {model_p}")
                check_ready_run(var["speed"], var["quality"], prof, eff, f"variants.{slug}", is_variant=True, stage1_registry=stage1_registry)

    print(f"OK: {REPORT.relative_to(ROOT)} validated ({len(speed)} speed, {len(quality)} quality, ready={[k for k,v in status.items() if v=='ready']})")

    cloud_path = resolve_repo_artifact("bench/results/cloud_v1.json", "cloud_v1.json")
    validate_cloud(cloud_path)


def validate_cloud(cloud_path: Path):
    data = load_strict_json_file(cloud_path, "cloud_v1.json")
    req(set(data) == {"version", "protocol_sha256", "models"}, "cloud_v1.json: unexpected top-level keys")
    req_int(data.get("version"), "cloud_v1.json.version", eq=1)
    req(data["protocol_sha256"] == pinned_protocol_sha_for_effort("none"), "cloud_v1.json: top-level protocol_sha256 must match none protocol")
    models = data["models"]
    req(isinstance(models, dict), "cloud_v1.json: models must be object")
    seen_ident = set()
    defaults_per_model: dict[tuple[str, str], str] = {}
    for slug, entry in models.items():
        req(bool(SLUG_RE.match(slug)), f"cloud.{slug}: invalid slug")
        req(isinstance(entry, dict), f"cloud.{slug}: entry must be object")
        st = entry.get("status")
        req(st in STATUSES, f"cloud.{slug}: invalid status {st}")
        req(entry.get("provider") in CLOUD_PROVIDERS, f"cloud.{slug}: invalid provider")
        req(isinstance(entry.get("model_id"), str) and len(entry["model_id"]) > 0, f"cloud.{slug}: missing model_id")
        req(isinstance(entry.get("display_name"), str) and len(entry["display_name"]) > 0, f"cloud.{slug}: missing display_name")
        req(entry.get("access_path") == "subscription-cli", f"cloud.{slug}: access_path must be subscription-cli")
        req(entry.get("tools_enabled") is False and entry.get("web_search_enabled") is False, f"cloud.{slug}: tools and web_search must be false")
        if "is_default" in entry:
            req(type(entry["is_default"]) is bool, f"cloud.{slug}: is_default must be bool")
            if entry["is_default"] is True:
                mk = (entry["provider"], entry["model_id"])
                req(mk not in defaults_per_model, f"cloud.{slug}: duplicate is_default=true for {mk} (already {defaults_per_model.get(mk)})")
                defaults_per_model[mk] = slug
        if "context_limit" in entry:
            pos_int(entry["context_limit"], f"cloud.{slug}.context_limit")
        if "context_source_url" in entry:
            req(bool(URL_RE.match(str(entry["context_source_url"]))), f"cloud.{slug}: invalid context_source_url")
        eff = entry.get("reasoning_effort")
        req(eff in EFFORTS, f"cloud.{slug}: missing/invalid reasoning_effort {eff}")
        req(is_valid_iso_utc(entry.get("measured_at")), f"cloud.{slug}: invalid measured_at")
        expected_proto = pinned_protocol_sha_for_effort(eff)
        req(entry.get("protocol_sha256") == expected_proto, f"cloud.{slug}: protocol_sha256 mismatch for effort {eff}")
        mv = entry.get("model_version")
        req(isinstance(mv, str) and len(mv.strip()) > 0, f"cloud.{slug}: model_version must be non-empty string")
        ident = (entry["provider"], entry["model_id"], mv, eff)
        req(ident not in seen_ident, f"cloud.{slug}: duplicate (provider, model_id, version, effort) {ident}")
        seen_ident.add(ident)

        if st in ("ready", "tuning") and "eval_sha256" in entry:
            ev_path = resolve_repo_artifact(f"bench/results/runs/cloud/{slug}/eval.json", f"cloud.{slug}.eval")
            req(hashlib.sha256(ev_path.read_bytes()).hexdigest() == entry["eval_sha256"], f"cloud.{slug}: eval_sha256 mismatch")
            ev = load_strict_json_file(ev_path, f"cloud.{slug}.eval")
            check_artifact_schema(ev, "cloud_eval", f"cloud.{slug}.eval")
            check_shared_fields(entry, ev, f"cloud.{slug}.eval", skip=CLOUD_SHARED_FIELD_EXCEPTIONS)
            req(is_valid_iso_utc(ev["measured_at"]), f"cloud.{slug}.eval: invalid measured_at")
            for sk in FIRE_SUITES:
                sv = (ev.get("scores") or {}).get(sk)
                req(isinstance(sv, list) and len(sv) == 2 and is_exact_int(sv[0]) and is_exact_int(sv[1]) and 0 <= sv[0] <= 60 and sv[1] == 60,
                    f"cloud.{slug}: eval missing {sk}/60")
            check_reasoning_usage(ev.get("reasoning_usage"), eff, f"cloud.{slug}", max_off_nonzero=0)
            if "solve_time" in ev:
                expected_clk = {"claude_launch_to_exit"} if str(entry["provider"]).lower() == "anthropic" else {"codex_turn_to_exit"}
                check_solve_time(ev["solve_time"], expected_clk, f"cloud.{slug}")

        if st == "ready":
            req("eval_sha256" in entry and "speed_sha256" in entry, f"cloud.{slug}: ready entry requires eval_sha256 and speed_sha256")
            sp_path = resolve_repo_artifact(f"bench/results/runs/cloud/{slug}/speed.json", f"cloud.{slug}.speed")
            req(hashlib.sha256(sp_path.read_bytes()).hexdigest() == entry["speed_sha256"], f"cloud.{slug}: speed_sha256 mismatch")
            sp = load_strict_json_file(sp_path, f"cloud.{slug}.speed")
            sp_extra_opt = (
                {"cloud_speed_trial": frozenset({"finish_reason"})}
                if entry["speed_sha256"] in LEGACY_CLOUD_SPEED_NO_FINISH_REASON_SHAS
                else None
            )
            check_artifact_schema(sp, "cloud_speed", f"cloud.{slug}.speed", extra_optional=sp_extra_opt)
            check_shared_fields(entry, sp, f"cloud.{slug}.speed", skip=CLOUD_SHARED_FIELD_EXCEPTIONS)
            req(is_valid_iso_utc(sp["measured_at"]), f"cloud.{slug}.speed: invalid measured_at")
            req(is_exact_int(sp.get("output_budget")) and sp.get("output_budget") == 256,
                f"cloud.{slug}: speed output_budget must be 256")
            req(isinstance(sp.get("sizes"), dict) and len(sp["sizes"]) > 0, f"cloud.{slug}: speed sizes empty")
            prov = entry["provider"]
            if prov == "Anthropic":
                req({"1024", "8192", "32768"} <= set(sp["sizes"]),
                    f"cloud.{slug}: ready Anthropic speed requires sizes 1024, 8192, and 32768")
                expected_delivery = "streamed"
            elif prov == "OpenAI":
                req(set(sp["sizes"]) == {"8192", "32768"},
                    f"cloud.{slug}: ready OpenAI speed requires exactly sizes 8192 and 32768")
                expected_delivery = "buffered"
            else:
                raise ValueError(
                    f"cloud.{slug}: ready {prov} entry is refused until its speed sizes and delivery are specified in the protocol"
                )
            for sz_k, sz_v in sp["sizes"].items():
                req(sz_k in {"short", "1024", "8192", "32768"}, f"cloud.{slug}: bad speed size {sz_k}")
                req(isinstance(sz_v, dict), f"cloud.{slug}.{sz_k}: size entry must be object")
                trials = sz_v.get("fresh")
                req(isinstance(trials, list) and len(trials) == 3, f"cloud.{slug}.{sz_k}: expected 3 fresh trials")
                deliveries = set()
                seen_pids = set()
                for tr in trials:
                    req(isinstance(tr, dict), f"cloud.{slug}.{sz_k}: trial must be object")
                    pid = tr.get("prompt_id")
                    req(isinstance(pid, str) and len(pid) > 0 and pid not in seen_pids,
                        f"cloud.{slug}.{sz_k}: missing or duplicate prompt_id {pid!r}")
                    seen_pids.add(pid)
                    ct = tr.get("completion_tokens")
                    deliv = tr.get("delivery")
                    req(deliv in {"streamed", "buffered"}, f"cloud.{slug}.{sz_k}: invalid delivery {deliv}")
                    if expected_delivery is not None:
                        req(deliv == expected_delivery,
                            f"cloud.{slug}.{sz_k}: ready {prov} speed requires {expected_delivery!r} delivery, got {deliv!r}")
                    deliveries.add(deliv)
                    req(type(ct) is int and ct >= 80 and tr.get("token_source") == "provider",
                        f"cloud.{slug}.{sz_k}: >=80 visible tokens and provider provenance required")
                    rt = tr.get("reasoning_tokens")
                    req(type(rt) is int and rt >= 0, f"cloud.{slug}.{sz_k}: reasoning_tokens must be non-negative int")
                    if eff == "none":
                        req(rt == 0, f"cloud.{slug}.{sz_k}: effort=none trial must have reasoning_tokens=0")
                    pos_int(tr.get("prompt_tokens"), f"cloud.{slug}.{sz_k}.prompt_tokens")
                    if sz_k != "short":
                        req(abs(tr["prompt_tokens"] - int(sz_k)) <= 32, f"cloud.{slug}.{sz_k}: prompt_tokens outside +/-32")
                    pos(tr.get("total_ms"), f"cloud.{slug}.{sz_k}.total_ms")
                    if deliv == "streamed":
                        pos(tr.get("ttft_ms"), f"cloud.{slug}.{sz_k}.ttft_ms")
                        pos(tr.get("decode_tps"), f"cloud.{slug}.{sz_k}.decode_tps")
                        check_decode_timing(tr["total_ms"], tr["ttft_ms"], ct, tr["decode_tps"], f"cloud.{slug}.{sz_k}")
                    else:
                        req("ttft_ms" not in tr and "decode_tps" not in tr,
                            f"cloud.{slug}.{sz_k}: buffered delivery must omit ttft_ms and decode_tps")
                    if "finish_reason" in tr:
                        req(isinstance(tr["finish_reason"], str) and len(tr["finish_reason"]) > 0,
                            f"cloud.{slug}.{sz_k}: finish_reason must be non-empty string")
                req(len(deliveries) == 1, f"cloud.{slug}.{sz_k}: mixed delivery modes within a size")
        elif "observations_sha256" in entry:
            obs_path = resolve_repo_artifact(f"bench/results/runs/cloud/{slug}/observations.json", f"cloud.{slug}.observations")
            req(hashlib.sha256(obs_path.read_bytes()).hexdigest() == entry["observations_sha256"], f"cloud.{slug}: observations_sha256 mismatch")
            obs = load_strict_json_file(obs_path, f"cloud.{slug}.observations")
            req(isinstance(obs, dict), f"cloud.{slug}: observations artifact must be object")

    print(f"OK: {cloud_path.relative_to(ROOT)} validated ({len(models)} cloud entries)")


if __name__ == "__main__":
    try:
        validate()
    except Exception as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
