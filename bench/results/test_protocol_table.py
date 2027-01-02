#!/usr/bin/env python3
"""Table-driven verification of every claim and every named condition in bench/TESTING_PROTOCOL.md.

Parses "## What the program checks" directly from bench/TESTING_PROTOCOL.md and requires a
1-to-1 match between:
- Every semicolon-separated claim in "Checked by `validate.py`" and a list of
  (condition_name, mutate_fn, expected_error_regex) tuples in VALIDATE_CLAIM_CASES.
  Every condition is tested on a fresh valid new entry and must fail with assertRaisesRegex
  matching the exact reason for that claim (never an accidental checksum mismatch).
- Every semicolon-separated claim in "Stopped by the measuring program" and a list of
  (condition_name, check_fn) checks in PROGRAM_CLAIM_CASES, each asserting the specific
  refusal message via assertRaisesRegex (or exact return/output assertion for behavioral rules).
"""
import contextlib
import copy
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
import unittest
import urllib.error
from io import BytesIO
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "bench/results"))
sys.path.insert(0, str(REPO_ROOT / "bench"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ds1214_head_to_head  # noqa: E402
import eval_broad  # noqa: E402
import eval_fuego  # noqa: E402
import muse_concurrency_sweep  # noqa: E402
import muse_context_sweep  # noqa: E402
import sse_reader  # noqa: E402
import validate  # noqa: E402
from stage3_probe import probe_sampled_speed  # noqa: E402
from stage3_test_fixture import add_sampled_evidence  # noqa: E402

PROTOCOL_DOC = REPO_ROOT / "bench/TESTING_PROTOCOL.md"
NEW_REV = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2"
DEEP_REV = "c1d2e3f4a5b6c1d2e3f4a5b6c1d2e3f4a5b6c1d2"
WEIGHTS_REV = "10be8b0abc62ea899ac715f7d9ad29517b203604"


def parse_protocol_table(doc_path: Path = PROTOCOL_DOC) -> tuple[list[str], list[str]]:
    """Return (validate_claims, program_claims) from '## What the program checks'."""
    lines = doc_path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == "## What the program checks")
    val_claims: list[str] = []
    prog_claims: list[str] = []
    for line in lines[start:]:
        if not line.startswith("|") or line.startswith("| ---") or line.startswith("| Area |"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 4:
            raise AssertionError(f"Expected 4 table columns, got {len(cells)}: {line}")
        _, col_val, col_prog, _ = cells
        for item in col_val.split(";"):
            s = item.strip()
            if s:
                val_claims.append(s)
        if not col_prog.startswith("None"):
            for item in col_prog.split(";"):
                s = item.strip()
                if s:
                    prog_claims.append(s)
    return val_claims, prog_claims


class _FakeSSEResp:
    def __init__(self, lines: list[bytes]):
        self._lines = lines

    def __enter__(self):
        return iter(self._lines)

    def __exit__(self, *args):
        return False


class _FakeJsonResp:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _full_timings(
    *,
    prompt_tokens=100,
    cached_prefix_tokens=0,
    completion_tokens=32,
    prefill_ms=50.0,
    decode_ms=250.0,
    tok_per_sec=128.0,
    rounds=10,
    avg_tok_per_round=3.2,
    draft_ms_avg=2.0,
    verify_ms_avg=12.0,
    saguaro_hits=0,
    saguaro_misses=0,
    mode="tp1-dflash2",
) -> dict:
    return {
        "prompt_tokens": prompt_tokens,
        "cached_prefix_tokens": cached_prefix_tokens,
        "completion_tokens": completion_tokens,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "tok_per_sec": tok_per_sec,
        "rounds": rounds,
        "avg_tok_per_round": avg_tok_per_round,
        "draft_ms_avg": draft_ms_avg,
        "verify_ms_avg": verify_ms_avg,
        "saguaro_hits": saguaro_hits,
        "saguaro_misses": saguaro_misses,
        "mode": mode,
    }


def _full_usage(
    *,
    prompt_tokens=100,
    completion_tokens=32,
    rt=0,
    cached_tokens=0,
    total_tokens="__AUTO__",
) -> dict:
    u = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": (prompt_tokens + completion_tokens + rt) if total_tokens == "__AUTO__" else total_tokens,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": rt},
    }
    return u


def _sse_lines(
    prompt_tokens=100,
    completion_tokens=32,
    rt=0,
    finish_reason="stop",
    cached_prefix_tokens=0,
    prefill_ms=50.0,
    mode="tp1-dflash2",
    content="ok",
    reasoning_content="__ABSENT__",
    include_done=True,
    usage_cached="__AUTO__",
    usage_ptd="__AUTO__",
    total_tokens="__AUTO__",
    timings_prompt_tokens="__AUTO__",
    timings_completion_tokens="__AUTO__",
    last_delta=None,
    model="m",
    ev_id="spark-stream",
    ev_object="chat.completion.chunk",
    extra_timings: dict | None = None,
    extra_usage: dict | None = None,
    drop_timings: tuple[str, ...] = (),
):
    usage: dict = {}
    if prompt_tokens != "__MISSING__":
        usage["prompt_tokens"] = prompt_tokens
    if completion_tokens != "__MISSING__":
        usage["completion_tokens"] = completion_tokens
    if rt != "__MISSING__":
        usage["completion_tokens_details"] = {"reasoning_tokens": rt}
    if usage_ptd == "__AUTO__":
        uc = cached_prefix_tokens if usage_cached == "__AUTO__" else usage_cached
        if uc != "__MISSING__":
            usage["prompt_tokens_details"] = {"cached_tokens": uc}
    elif usage_ptd != "__MISSING__":
        usage["prompt_tokens_details"] = usage_ptd
    if total_tokens == "__AUTO__":
        usage["total_tokens"] = sum(x for x in (prompt_tokens, completion_tokens, rt) if type(x) is int)
    elif total_tokens != "__MISSING__":
        usage["total_tokens"] = total_tokens
    if extra_usage:
        usage.update(extra_usage)
    timings: dict = _full_timings(
        prompt_tokens=prompt_tokens if timings_prompt_tokens == "__AUTO__" else timings_prompt_tokens,
        cached_prefix_tokens=cached_prefix_tokens,
        completion_tokens=(
            (completion_tokens + rt if type(completion_tokens) is int and type(rt) is int else completion_tokens)
            if timings_completion_tokens == "__AUTO__"
            else timings_completion_tokens
        ),
        prefill_ms=prefill_ms,
        mode=mode,
    )
    if prompt_tokens == "__MISSING__" and timings_prompt_tokens == "__AUTO__":
        timings.pop("prompt_tokens", None)
    if timings_prompt_tokens == "__MISSING__":
        timings.pop("prompt_tokens", None)
    if cached_prefix_tokens == "__MISSING__":
        timings.pop("cached_prefix_tokens", None)
    if (completion_tokens == "__MISSING__" and timings_completion_tokens == "__AUTO__") or timings_completion_tokens == "__MISSING__":
        timings.pop("completion_tokens", None)
    if prefill_ms == "__MISSING__":
        timings.pop("prefill_ms", None)
    if mode == "__MISSING__":
        timings.pop("mode", None)
    for k in drop_timings:
        timings.pop(k, None)
    if extra_timings:
        timings.update(extra_timings)
    base_ev = {"id": ev_id, "object": ev_object, "model": model}
    lines: list[bytes] = []
    if reasoning_content != "__ABSENT__":
        rsn_rec = {**base_ev, "choices": [{"index": 0, "delta": {"reasoning_content": reasoning_content}, "finish_reason": None}]}
        lines.extend([f"data: {json.dumps(rsn_rec)}\n".encode("utf-8"), b"\n"])
    if content is not None:
        text_rec = {**base_ev, "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]}
        lines.extend([f"data: {json.dumps(text_rec)}\n".encode("utf-8"), b"\n"])
    choice: dict = {"index": 0, "delta": {} if last_delta is None else dict(last_delta)}
    if finish_reason != "__MISSING__":
        choice["finish_reason"] = finish_reason
    rec = {**base_ev, "choices": [choice], "usage": usage, "timings": timings}
    lines.extend([f"data: {json.dumps(rec)}\n".encode("utf-8"), b"\n"])
    if include_done:
        lines.extend([b"data: [DONE]\n", b"\n"])
    return lines


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class FixtureEnv:
    """Isolated temp copy of the repo containing valid NEW entries for:
    - muse1 (ready, effort=none) + stage1 + stage4 concurrency sweep
    - muse1-medium (ready variant, effort=medium)
    - deep4-switch (ready, effort=none) + stage1 + stage4 concurrency sweep
    - test-cloud-none (ready cloud streamed) & test-cloud-buf (ready cloud buffered)
    """

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        shutil.copytree(REPO_ROOT / "bench", self.root / "bench")
        shutil.copytree(REPO_ROOT / "scripts", self.root / "scripts")
        self._orig_root = validate.ROOT
        self._orig_report = validate.REPORT
        self._orig_v15_shas = dict(validate.V15_MANIFEST_SHAS)
        self._orig_v15_evals = validate.V15_ACCEPTED_EVALS
        validate.ROOT = self.root
        validate.REPORT = self.root / "bench/results/v1.json"

        self.v1 = json.loads(validate.REPORT.read_text(encoding="utf-8"))
        self.cloud = json.loads((self.root / "bench/results/cloud_v1.json").read_text(encoding="utf-8"))
        self._install_new_valid_entries()

    def close(self):
        validate.ROOT = self._orig_root
        validate.REPORT = self._orig_report
        validate.V15_MANIFEST_SHAS.clear()
        validate.V15_MANIFEST_SHAS.update(self._orig_v15_shas)
        validate.V15_ACCEPTED_EVALS = self._orig_v15_evals
        self.tmp.cleanup()

    def _write_json(self, rel: str, obj: dict) -> str:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        raw = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
        p.write_bytes(raw)
        return _sha256_bytes(raw)

    def _make_speed_art(self, profile: str, effort: str, rev: str) -> dict:
        model_k, sparks, topo = validate.PROFILES[profile]
        model_id = {"muse": "muse-glimmer-1.5-30b-nvfp4", "deep": "deepseek-v4.1-flash"}[model_k]
        mode = f"tp{sparks}-dflash2" if model_k == "muse" else f"ds1214-tp4-{topo}-dspark"
        is_think = effort != "none"
        mrt = 4096 if is_think else None
        max_seq = 49152 if is_think else 36864
        wct = 180 if is_think else 256
        wrt = 40 if is_think else 0
        wfr = "stop" if is_think else "length"
        ttft = 40.0
        total = 2590.0
        dtps = round(1000.0 * (wct - 1) / (total - ttft), 2)

        workloads = {}
        for wk in sorted(validate.WORKLOADS):
            workloads[wk] = {
                "prompt_tokens": 96,
                "completion_tokens": wct,
                "reasoning_tokens": wrt,
                "ttft_ms": ttft,
                "total_ms": total,
                "decode_tps": dtps,
                "finish_reason": wfr,
                "timings": {
                    "mode": mode,
                    "prompt_tokens": 96,
                    "cached_prefix_tokens": 0,
                    "completion_tokens": wct + wrt,
                    "prefill_ms": 20.0,
                    "decode_ms": 2550.0,
                    "tok_per_sec": dtps,
                    "rounds": 80,
                    "avg_tok_per_round": 2.75,
                    "draft_ms_avg": 3.0,
                    "verify_ms_avg": 10.0,
                    "saguaro_hits": 10,
                    "saguaro_misses": 2,
                },
            }
        prefill = {}
        pf_cached = 68 if model_k == "muse" else 0
        for sz in ("512", "1024", "2048", "4096"):
            pt = int(sz) + 12
            pf_ms = round(pt / 2.0, 2)
            prefill[sz] = {
                "prompt_tokens": pt,
                "cached_prefix_tokens": pf_cached,
                "completion_tokens": 4,
                "finish_reason": "length",
                "ttft_ms": round(pf_ms + 5.0, 2),
                "prefill_ms": pf_ms,
                "prefill_tps": round(1000.0 * (pt - pf_cached) / pf_ms, 1),
            }
        pc = {
            "turn1_ttft_ms": 200.0,
            "turn2_ttft_ms": 50.0,
            "turn1_prompt_tokens": 1000,
            "turn2_prompt_tokens": 1050,
            "turn1_completion_tokens": 24,
            "turn2_completion_tokens": 24,
            "turn1_finish_reason": "stop",
            "turn2_finish_reason": "stop",
            "turn1_reasoning_tokens": 10 if is_think else 0,
            "turn2_reasoning_tokens": 10 if is_think else 0,
            "turn2_cached_tokens": 1000,
            "speedup_x": 4.0,
        }
        conc = {}
        for c in ("1", "4"):
            u = int(c)
            tot = 128 * u
            wall = 2.0
            conc[c] = {
                "users": u,
                "total_tokens": tot,
                "wall_s": wall,
                "agg_tps": round(tot / wall, 2),
                "per_user_tps": round(128.0 / wall, 2),
                "avg_ttft_ms": 50.0,
                "avg_acc": 2.5,
                "avg_draft_ms": 3.0,
                "avg_verify_ms": 10.0,
            }
        cs_sizes = {}
        for sz_k in ("1024", "8192", "32768"):
            sz = int(sz_k)
            fresh = []
            followup = []
            for i in range(3):
                f_pt = sz
                f_ct = wct
                f_rt = wrt
                f_ttft = 50.0
                f_tot = 2600.0
                f_tps = round(1000.0 * (f_ct - 1) / (f_tot - f_ttft), 2)
                fresh.append({
                    "prompt_id": f"{profile}_{effort}_{sz_k}_f_{i}",
                    "prompt_tokens": f_pt,
                    "cached_prefix_tokens": 0,
                    "completion_tokens": f_ct,
                    "reasoning_tokens": f_rt,
                    "ttft_ms": f_ttft,
                    "decode_tps": f_tps,
                    "total_ms": f_tot,
                    "finish_reason": wfr,
                })
                fu_pt = f_pt + f_ct + 32
                fu_cached = f_pt if (model_k == "deep" or is_think) else (f_pt + f_ct)
                followup.append({
                    "prompt_id": f"{profile}_{effort}_{sz_k}_u_{i}",
                    "prompt_tokens": fu_pt,
                    "cached_prefix_tokens": fu_cached,
                    "completion_tokens": f_ct,
                    "reasoning_tokens": f_rt,
                    "ttft_ms": 30.0,
                    "decode_tps": round(1000.0 * (f_ct - 1) / (2580.0 - 30.0), 2),
                    "total_ms": 2580.0,
                    "finish_reason": wfr,
                })
            cs_sizes[sz_k] = {"fresh": fresh, "followup": followup}
        cs = {
            "setup": profile,
            "topology": topo,
            "model": model_id,
            "mode": mode,
            "engine_revision": rev,
            "max_seq": max_seq,
            "output_budget": 256,
            "reasoning_effort": effort,
            "sizes": cs_sizes,
        }
        sp_art = {
            "label": f"{profile}-{effort}",
            "url": "http://127.0.0.1:18080",
            "model": model_id,
            "topology": topo,
            "engine_revision": rev,
            "max_seq": max_seq,
            "reasoning_effort": effort,
            "conc_tokens": 128,
            "workloads": workloads,
            "avg_decode_tps": dtps,
            "prefill": prefill,
            "prefix_cache": pc,
            "concurrency": conc,
            "context_sweep": cs,
        }
        if is_think:
            sp_art["max_reasoning_tokens"] = mrt
            cs["max_reasoning_tokens"] = mrt
            add_sampled_evidence(sp_art)
        return sp_art

    def _make_stage1_art(self, profile: str, rev: str) -> dict:
        model_k, sparks, topo = validate.PROFILES[profile]
        model_id = {"muse": "muse-glimmer-1.5-30b-nvfp4", "deep": "deepseek-v4.1-flash"}[model_k]
        mode = f"tp{sparks}-dflash2" if model_k == "muse" else f"ds1214-tp4-{topo}-dspark"
        return {
            "label": f"{profile}-stage1",
            "model": model_id,
            "mode": mode,
            "topology": topo,
            "reasoning_effort": "none",
            "temperature": 0.0,
            "engine_revision": rev,
            "gsm8k_correct": 38,
            "gsm8k_total": 40,
            "humaneval_pass": 18,
            "humaneval_total": 20,
            "exact_match_ar": True,
            "parity_matched": 5,
            "parity_total": 5,
            "parity_tokens": 64,
            "total_completion_tokens": 10000,
            "total_decode_s": 100.0,
            "sustained_tok_per_sec": 100.0,
            "avg_tok_per_round": 2.5,
            "avg_draft_ms": 3.0,
            "avg_verify_ms": 10.0,
            "saguaro_hits": 100,
            "saguaro_misses": 20,
            "saguaro_hit_rate_pct": 83.3,
        }

    def _make_eval_art(self, profile: str, effort: str, rev: str, stage1_rel: str, stage1_sha: str) -> dict:
        model_k, sparks, topo = validate.PROFILES[profile]
        model_id = {"muse": "muse-glimmer-1.5-30b-nvfp4", "deep": "deepseek-v4.1-flash"}[model_k]
        mode = f"tp{sparks}-dflash2" if model_k == "muse" else f"ds1214-tp4-{topo}-dspark"
        proto_sha = validate.V15_MANIFEST_SHAS[effort]
        proto = validate.load_local_protocol_manifest("quality_v1_5", effort)
        task_ids = {sk: proto["suites"][sk]["task_ids_sha256"] for sk in validate.FIRE_SUITES}
        is_think = effort != "none"
        return {
            "label": f"{profile}-{effort}-eval",
            "model": model_id,
            "mode": mode,
            "topology": topo,
            "reasoning_effort": effort,
            "engine_revision": rev,
            "stage1": {"artifact": stage1_rel, "sha256": stage1_sha},
            "scores": {
                "mmlu_pro": [45, 60],
                "gpqa": [35, 60],
                "livecodebench": [30, 60],
                "ifeval": [50, 60],
                "gsm8k": [38, 40],
                "humaneval": [18, 20],
            },
            "truncated_count": {sk: 0 for sk in validate.FIRE_SUITES},
            "reasoning_usage": {
                "requests": 240,
                "reported": 240,
                "nonzero": 20 if is_think else 0,
                "total_tokens": 2000 if is_think else 0,
                "max_tokens": 200 if is_think else 0,
            },
            "token_usage": {
                "requests": 240,
                "reported": 240,
                "input_tokens": 48000,
                "output_tokens": 24000,
                "max_input_tokens": 1000,
            },
            "task_ids_sha256": task_ids,
            "solve_time": {
                "clock": "http_submit_to_body",
                "requests": 240,
                "reported": 240,
                "total_ms": 240000.0,
                "mean_ms": 1000.0,
                "median_ms": 1000.0,
                "p90_ms": 1000.0,
                "by_suite_mean_ms": {sk: 1000.0 for sk in validate.FIRE_SUITES},
            },
            "protocol_sha256": proto_sha,
            "index_v1": {
                "protocol_sha256": proto_sha,
                "weights_revision": WEIGHTS_REV,
                "quantization": "NVFP4",
            },
            "gsm8k_correct": 38,
            "gsm8k_total": 40,
            "humaneval_pass": 18,
            "humaneval_total": 20,
            "exact_match_ar": True,
            "parity_matched": 5,
            "parity_total": 5,
        }

    def _make_stage4_art(self, profile: str, rev: str) -> dict:
        model_k, _, topo = validate.PROFILES[profile]
        model_id = {"muse": "muse-glimmer-1.5-30b-nvfp4", "deep": "deepseek-v4.1-flash"}[model_k]

        def make_level(c: int, wall_ms: float) -> dict:
            reps = []
            for r in range(1, 4):
                reqs = []
                for s in range(c):
                    ttft = 50.0
                    tot = 2600.0
                    reqs.append({
                        "slot": s,
                        "prompt_id": f"{profile}_1024_c{c}_r{r}_s{s}",
                        "prompt_tokens": 1024,
                        "cached_prefix_tokens": 0,
                        "completion_tokens": 256,
                        "reasoning_tokens": 0,
                        "ttft_ms": ttft,
                        "decode_tps": round(1000.0 * 255 / (tot - ttft), 2),
                        "total_ms": tot,
                        "finish_reason": "length",
                        "ok": True,
                    })
                reps.append({"repeat": r, "wall_ms": wall_ms, "requests": reqs})
            return {"status": "ok", "repeats": reps}

        return {
            "version": 1,
            "setup": profile,
            "model": model_id,
            "topology": topo,
            "engine_revision": rev,
            "output_budget": 256,
            "reasoning_effort": "none",
            "max_seq": 36864,
            "max_concurrent_slots": 16,
            "sizes": {
                "1024": {
                    "stop_reason": "decline",
                    "peak_concurrency": 4,
                    "peak_confirmed": True,
                    "levels": {
                        "1": {"status": "ok", "source": "context_sweep_anchor"},
                        "2": make_level(2, 2600.0),
                        "4": make_level(4, 3000.0),
                        "8": make_level(8, 12000.0),
                    },
                }
            },
        }

    def _speed_summary(self, profile: str, sp_art: dict, rel: str, sha: str) -> dict:
        model_k, sparks, topo = validate.PROFILES[profile]
        return {
            "model": model_k,
            "sparks": sparks,
            "topology": topo,
            "source": {
                "kind": "sse",
                "sha256": sha,
                "revision": sp_art["engine_revision"],
                "artifact": rel,
                "measured_at": "2026-12-26T12:00:00Z",
            },
            "decode": {k: v["decode_tps"] for k, v in sp_art["workloads"].items()},
            "prefill": {k: {"tokens": v["prompt_tokens"], "tps": v["prefill_tps"]} for k, v in sp_art["prefill"].items()},
            "concurrency": {k: {"aggregate": v["agg_tps"], "ttft_ms": v["avg_ttft_ms"]} for k, v in sp_art["concurrency"].items()},
            "prefix_ms": sp_art["prefix_cache"]["turn2_ttft_ms"],
            "prefix_gain": sp_art["prefix_cache"]["speedup_x"],
        }

    def _quality_summary(self, profile: str, ev_art: dict, rel: str, sha: str) -> dict:
        model_k, sparks, topo = validate.PROFILES[profile]
        return {
            "model": model_k,
            "sparks": sparks,
            "topology": topo,
            "source": {
                "kind": "eval",
                "sha256": sha,
                "revision": ev_art["engine_revision"],
                "artifact": rel,
                "measured_at": "2026-12-26T12:00:00Z",
            },
            "scores": copy.deepcopy(ev_art["scores"]),
            "exact_match_ar": True,
            "index_v1": copy.deepcopy(ev_art["index_v1"]),
        }

    def _install_new_valid_entries(self):
        self.stage1_rel = "bench/results/runs/muse1/stage1_new.json"
        self.speed_none_rel = "bench/results/runs/muse1/speed_new.json"
        self.eval_none_rel = "bench/results/runs/muse1/eval_new.json"
        self.speed_med_rel = "bench/results/runs/muse1/speed_med_new.json"
        self.eval_med_rel = "bench/results/runs/muse1/eval_med_new.json"
        self.stage4_rel = "bench/results/runs/muse1/concurrency_sweep_new.json"

        self.deep_stage1_rel = "bench/results/runs/deep4-switch/stage1_new.json"
        self.deep_speed_rel = "bench/results/runs/deep4-switch/speed_new.json"
        self.deep_eval_rel = "bench/results/runs/deep4-switch/eval_new.json"
        self.deep_stage4_rel = "bench/results/runs/deep4-switch/concurrency_sweep_new.json"

        self.stage1_art = self._make_stage1_art("muse1", NEW_REV)
        self.speed_none_art = self._make_speed_art("muse1", "none", NEW_REV)
        self.speed_med_art = self._make_speed_art("muse1", "medium", NEW_REV)
        self.stage4_art = self._make_stage4_art("muse1", NEW_REV)

        st1_sha = self._write_json(self.stage1_rel, self.stage1_art)
        self.eval_none_art = self._make_eval_art("muse1", "none", NEW_REV, self.stage1_rel, st1_sha)
        self.eval_med_art = self._make_eval_art("muse1", "medium", NEW_REV, self.stage1_rel, st1_sha)

        self.deep_stage1_art = self._make_stage1_art("deep4-switch", DEEP_REV)
        self.deep_speed_art = self._make_speed_art("deep4-switch", "none", DEEP_REV)
        self.deep_stage4_art = self._make_stage4_art("deep4-switch", DEEP_REV)
        deep_st1_sha = self._write_json(self.deep_stage1_rel, self.deep_stage1_art)
        self.deep_eval_art = self._make_eval_art("deep4-switch", "none", DEEP_REV, self.deep_stage1_rel, deep_st1_sha)

        self.cloud_slug = "test-cloud-none"
        self.cloud_buf_slug = "test-cloud-buf"
        cloud_proto = validate.pinned_protocol_sha_for_effort("none")
        self.cloud_eval_art = {
            "model_id": "test-model-v1",
            "model_version": "test-model-v1-202612",
            "reasoning_effort": "none",
            "protocol_sha256": cloud_proto,
            "access_path": "subscription-cli",
            "tools_enabled": False,
            "web_search_enabled": False,
            "measured_at": "2026-12-26T12:00:00Z",
            "scores": {sk: [40, 60] for sk in validate.FIRE_SUITES},
            "task_ids_sha256": {sk: "a" * 64 for sk in validate.FIRE_SUITES},
            "reasoning_usage": {"requests": 240, "reported": 240, "nonzero": 0, "total_tokens": 0, "max_tokens": 0},
            "token_usage": {"requests": 240, "reported": 240, "input_tokens": 24000, "output_tokens": 24000, "max_input_tokens": 500},
            "solve_time": {
                "clock": "claude_launch_to_exit",
                "requests": 240,
                "reported": 240,
                "total_ms": 240000.0,
                "mean_ms": 1000.0,
                "median_ms": 1000.0,
                "p90_ms": 1000.0,
                "by_suite_mean_ms": {sk: 1000.0 for sk in validate.FIRE_SUITES},
            },
        }
        self.cloud_speed_art = {
            "model_id": "test-model-v1",
            "model_version": "test-model-v1-202612",
            "reasoning_effort": "none",
            "access_path": "subscription-cli",
            "tools_enabled": False,
            "web_search_enabled": False,
            "measured_at": "2026-12-26T12:00:00Z",
            "output_budget": 256,
            "sizes": {
                "short": {
                    "fresh": [
                        {
                            "prompt_id": f"cl_short_{i}",
                            "prompt_tokens": 45,
                            "completion_tokens": 120,
                            "reasoning_tokens": 0,
                            "token_source": "provider",
                            "delivery": "streamed",
                            "ttft_ms": 200.0,
                            "total_ms": 2200.0,
                            "decode_tps": round(1000.0 * 119 / 2000.0, 2),
                            "finish_reason": "end_turn",
                        }
                        for i in range(3)
                    ]
                },
                "1024": {
                    "fresh": [
                        {
                            "prompt_id": f"cl_1024_{i}",
                            "prompt_tokens": 1024,
                            "completion_tokens": 120,
                            "reasoning_tokens": 0,
                            "token_source": "provider",
                            "delivery": "streamed",
                            "ttft_ms": 200.0,
                            "total_ms": 2200.0,
                            "decode_tps": round(1000.0 * 119 / 2000.0, 2),
                            "finish_reason": "end_turn",
                        }
                        for i in range(3)
                    ]
                },
                "8192": {
                    "fresh": [
                        {
                            "prompt_id": f"cl_8192_{i}",
                            "prompt_tokens": 8192,
                            "completion_tokens": 120,
                            "reasoning_tokens": 0,
                            "token_source": "provider",
                            "delivery": "streamed",
                            "ttft_ms": 200.0,
                            "total_ms": 2200.0,
                            "decode_tps": round(1000.0 * 119 / 2000.0, 2),
                            "finish_reason": "end_turn",
                        }
                        for i in range(3)
                    ]
                },
                "32768": {
                    "fresh": [
                        {
                            "prompt_id": f"cl_32768_{i}",
                            "prompt_tokens": 32768,
                            "completion_tokens": 120,
                            "reasoning_tokens": 0,
                            "token_source": "provider",
                            "delivery": "streamed",
                            "ttft_ms": 200.0,
                            "total_ms": 2200.0,
                            "decode_tps": round(1000.0 * 119 / 2000.0, 2),
                            "finish_reason": "end_turn",
                        }
                        for i in range(3)
                    ]
                },
            },
        }
        self.cloud_entry = {
            "provider": "Anthropic",
            "status": "ready",
            "model_id": "test-model-v1",
            "model_version": "test-model-v1-202612",
            "display_name": "Test Cloud Model",
            "access_path": "subscription-cli",
            "tools_enabled": False,
            "web_search_enabled": False,
            "is_default": True,
            "context_limit": 200000,
            "context_source_url": "https://example.com/context",
            "reasoning_effort": "none",
            "measured_at": "2026-12-26T12:00:00Z",
            "protocol_sha256": cloud_proto,
        }
        self.cloud_buf_eval_art = copy.deepcopy(self.cloud_eval_art)
        self.cloud_buf_eval_art["model_id"] = "test-model-buf"
        self.cloud_buf_eval_art["model_version"] = "test-model-buf-202612"
        self.cloud_buf_eval_art["solve_time"]["clock"] = "codex_turn_to_exit"
        self.cloud_buf_speed_art = {
            "model_id": "test-model-buf",
            "model_version": "test-model-buf-202612",
            "reasoning_effort": "none",
            "access_path": "subscription-cli",
            "tools_enabled": False,
            "web_search_enabled": False,
            "measured_at": "2026-12-26T12:00:00Z",
            "output_budget": 256,
            "sizes": {
                "8192": {
                    "fresh": [
                        {
                            "prompt_id": f"cb_8192_{i}",
                            "prompt_tokens": 8192,
                            "completion_tokens": 120,
                            "reasoning_tokens": 0,
                            "token_source": "provider",
                            "delivery": "buffered",
                            "total_ms": 2200.0,
                            "finish_reason": "stop",
                        }
                        for i in range(3)
                    ]
                },
                "32768": {
                    "fresh": [
                        {
                            "prompt_id": f"cb_32768_{i}",
                            "prompt_tokens": 32768,
                            "completion_tokens": 120,
                            "reasoning_tokens": 0,
                            "token_source": "provider",
                            "delivery": "buffered",
                            "total_ms": 2200.0,
                            "finish_reason": "stop",
                        }
                        for i in range(3)
                    ]
                },
            },
        }
        self.cloud_buf_entry = {
            "provider": "OpenAI",
            "status": "ready",
            "model_id": "test-model-buf",
            "model_version": "test-model-buf-202612",
            "display_name": "Test Cloud Buffered",
            "access_path": "subscription-cli",
            "tools_enabled": False,
            "web_search_enabled": False,
            "is_default": True,
            "reasoning_effort": "none",
            "measured_at": "2026-12-26T12:00:00Z",
            "protocol_sha256": cloud_proto,
        }
        self.sync_all()

    def sync_all(self, *, keep_sources: bool = False):
        """Re-write all modified artifacts, refresh hashes, and write v1.json and cloud_v1.json."""
        st1_sha = self._write_json(self.stage1_rel, self.stage1_art)
        if isinstance(self.eval_none_art.get("stage1"), dict) and self.eval_none_art["stage1"].get("artifact") == self.stage1_rel:
            self.eval_none_art["stage1"]["sha256"] = st1_sha
        if isinstance(self.eval_med_art.get("stage1"), dict) and self.eval_med_art["stage1"].get("artifact") == self.stage1_rel:
            self.eval_med_art["stage1"]["sha256"] = st1_sha

        sp_none_sha = self._write_json(self.speed_none_rel, self.speed_none_art)
        ev_none_sha = self._write_json(self.eval_none_rel, self.eval_none_art)
        sp_med_sha = self._write_json(self.speed_med_rel, self.speed_med_art)
        ev_med_sha = self._write_json(self.eval_med_rel, self.eval_med_art)
        st4_sha = self._write_json(self.stage4_rel, self.stage4_art)

        deep_st1_sha = self._write_json(self.deep_stage1_rel, self.deep_stage1_art)
        if isinstance(self.deep_eval_art.get("stage1"), dict) and self.deep_eval_art["stage1"].get("artifact") == self.deep_stage1_rel:
            self.deep_eval_art["stage1"]["sha256"] = deep_st1_sha
        deep_sp_sha = self._write_json(self.deep_speed_rel, self.deep_speed_art)
        deep_ev_sha = self._write_json(self.deep_eval_rel, self.deep_eval_art)
        deep_st4_sha = self._write_json(self.deep_stage4_rel, self.deep_stage4_art)

        # These fixtures isolate the other ready-result checks from v1.5 admission.
        validate.V15_ACCEPTED_EVALS = self._orig_v15_evals | {ev_none_sha, ev_med_sha, deep_ev_sha}
        if not keep_sources:
            self.v1["status"]["muse1"] = "ready"
            self.v1["speed"]["muse1"] = self._speed_summary("muse1", self.speed_none_art, self.speed_none_rel, sp_none_sha)
            self.v1["quality"]["muse1"] = self._quality_summary("muse1", self.eval_none_art, self.eval_none_rel, ev_none_sha)
            self.v1.setdefault("concurrency_sweep", {})["muse1"] = {
                "artifact": self.stage4_rel,
                "sha256": st4_sha,
                "revision": self.speed_none_art["engine_revision"],
                "measured_at": "2026-12-26T12:00:00Z",
            }
            self.v1["status"]["deep4-switch"] = "ready"
            self.v1["speed"]["deep4-switch"] = self._speed_summary("deep4-switch", self.deep_speed_art, self.deep_speed_rel, deep_sp_sha)
            self.v1["quality"]["deep4-switch"] = self._quality_summary("deep4-switch", self.deep_eval_art, self.deep_eval_rel, deep_ev_sha)
            self.v1["concurrency_sweep"]["deep4-switch"] = {
                "artifact": self.deep_stage4_rel,
                "sha256": deep_st4_sha,
                "revision": self.deep_speed_art["engine_revision"],
                "measured_at": "2026-12-26T12:00:00Z",
            }
            self.v1["variants"] = {
                "muse1-medium": {
                    "profile": "muse1",
                    "reasoning_effort": "medium",
                    "status": "ready",
                    "speed": self._speed_summary("muse1", self.speed_med_art, self.speed_med_rel, sp_med_sha),
                    "quality": self._quality_summary("muse1", self.eval_med_art, self.eval_med_rel, ev_med_sha),
                }
            }
        self.write_registries()

    def write_registries(self, *, refresh_cloud_shas: bool = True):
        if refresh_cloud_shas:
            self.cloud_entry["eval_sha256"] = self._write_json(f"bench/results/runs/cloud/{self.cloud_slug}/eval.json", self.cloud_eval_art)
            self.cloud_entry["speed_sha256"] = self._write_json(f"bench/results/runs/cloud/{self.cloud_slug}/speed.json", self.cloud_speed_art)
            self.cloud_buf_entry["eval_sha256"] = self._write_json(f"bench/results/runs/cloud/{self.cloud_buf_slug}/eval.json", self.cloud_buf_eval_art)
            self.cloud_buf_entry["speed_sha256"] = self._write_json(f"bench/results/runs/cloud/{self.cloud_buf_slug}/speed.json", self.cloud_buf_speed_art)
        self.cloud["models"][self.cloud_slug] = self.cloud_entry
        self.cloud["models"][self.cloud_buf_slug] = self.cloud_buf_entry
        validate.REPORT.write_text(json.dumps(self.v1, indent=2) + "\n", encoding="utf-8")
        (self.root / "bench/results/cloud_v1.json").write_text(json.dumps(self.cloud, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Column 1: Checked by validate.py — every condition named in every claim,
# each with its own small mutation AND expected refusal regex (THE RIGHT REASON).
# ---------------------------------------------------------------------------

def _mut_v1_extra_top_key(f: FixtureEnv):
    f.v1["unexpected"] = True
    f.write_registries()

def _mut_v1_bad_version(f: FixtureEnv):
    f.v1["version"] = 2
    f.write_registries()

def _mut_unknown_status_profile(f: FixtureEnv):
    f.v1["status"]["muse8"] = "planned"
    f.write_registries()

def _mut_missing_speed_profile(f: FixtureEnv):
    f.v1["speed"].pop("deep4-ring")
    f.write_registries()

def _mut_unknown_quality_profile(f: FixtureEnv):
    f.v1["quality"]["muse8"] = copy.deepcopy(f.v1["quality"]["muse1"])
    f.write_registries()

def _mut_speed_wrong_model(f: FixtureEnv):
    f.v1["speed"]["muse1"]["model"] = "deep"
    f.write_registries()

def _mut_speed_wrong_sparks(f: FixtureEnv):
    f.v1["speed"]["muse1"]["sparks"] = 2
    f.write_registries()

def _mut_speed_wrong_topology(f: FixtureEnv):
    f.v1["speed"]["muse1"]["topology"] = "switch"
    f.write_registries()

def _mut_quality_wrong_hw(f: FixtureEnv):
    f.v1["quality"]["muse1"]["sparks"] = 4
    f.write_registries()

def _mut_status_bad_profile(f: FixtureEnv):
    f.v1["status"]["deep4-ring"] = "broken"
    f.write_registries()

def _mut_status_bad_variant(f: FixtureEnv):
    f.v1["variants"]["muse1-medium"]["status"] = "beta"
    f.write_registries()

def _mut_ref_bad_model_card(f: FixtureEnv):
    f.v1["references"]["muse"]["model_card"]["url"] = "http://insecure.example.com"
    f.write_registries()

def _mut_ref_bad_drafter_card(f: FixtureEnv):
    f.v1["references"]["muse"]["drafter_card"]["url"] = "ftp://example.com"
    f.write_registries()

def _mut_ref_missing_speed_harness(f: FixtureEnv):
    f.v1["references"]["muse"]["harness"]["speed"] = "bench/no_such_speed.py"
    f.write_registries()

def _mut_ref_missing_quality_harness(f: FixtureEnv):
    f.v1["references"]["muse"]["harness"]["quality"] = "scripts/no_such_eval.py"
    f.write_registries()

def _mut_disallowed_muse_effort(f: FixtureEnv):
    f.v1["variants"]["muse1-medium"]["reasoning_effort"] = "enabled"
    f.write_registries()

def _mut_disallowed_deep_effort(f: FixtureEnv):
    f.v1["variants"]["deep-bad"] = {"profile": "deep4-switch", "reasoning_effort": "medium", "status": "tuning"}
    f.write_registries()

def _mut_duplicate_variant_pe(f: FixtureEnv):
    f.v1["variants"]["muse1-dup"] = copy.deepcopy(f.v1["variants"]["muse1-medium"])
    f.write_registries()

def _mut_zero_source_rev(f: FixtureEnv):
    f.v1["speed"]["muse1"]["source"]["revision"] = "0" * 40
    f.write_registries()

def _mut_short_source_rev(f: FixtureEnv):
    f.v1["speed"]["muse1"]["source"]["revision"] = "deadbeef"
    f.write_registries()

def _mut_speed_quality_rev_mismatch(f: FixtureEnv):
    f.eval_none_art["engine_revision"] = "b" * 40
    f.stage1_art["engine_revision"] = "b" * 40
    f.eval_med_art["engine_revision"] = "b" * 40
    f.speed_med_art["engine_revision"] = "b" * 40
    f.speed_med_art["context_sweep"]["engine_revision"] = "b" * 40
    f.sync_all()

def _mut_eval_art_rev_mismatch(f: FixtureEnv):
    f.eval_none_art["engine_revision"] = "b" * 40
    ev_sha = f._write_json(f.eval_none_rel, f.eval_none_art)
    f.v1["quality"]["muse1"]["source"]["sha256"] = ev_sha
    f.write_registries()

def _mut_speed_art_rev_mismatch(f: FixtureEnv):
    f.speed_none_art["engine_revision"] = "b" * 40
    sp_sha = f._write_json(f.speed_none_rel, f.speed_none_art)
    f.v1["speed"]["muse1"]["source"]["sha256"] = sp_sha
    f.write_registries()

def _mut_cs_art_rev_mismatch(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["engine_revision"] = "b" * 40
    sp_sha = f._write_json(f.speed_none_rel, f.speed_none_art)
    f.v1["speed"]["muse1"]["source"]["sha256"] = sp_sha
    f.write_registries()

def _mut_stage1_rev_mismatch(f: FixtureEnv):
    f.stage1_art["engine_revision"] = "b" * 40
    f.sync_all()

def _mut_stage4_rev_mismatch(f: FixtureEnv):
    f.stage4_art["engine_revision"] = "b" * 40
    f.sync_all()

def _mut_eval_model_mismatch(f: FixtureEnv):
    f.eval_none_art["model"] = "deepseek-v4.1-flash"
    f.sync_all()

def _mut_eval_topology_mismatch(f: FixtureEnv):
    f.eval_none_art["topology"] = "switch"
    f.sync_all()

def _mut_eval_mode_mismatch(f: FixtureEnv):
    f.eval_none_art["mode"] = "tp2-dflash2"
    f.sync_all()

def _mut_speed_model_mismatch(f: FixtureEnv):
    f.speed_none_art["model"] = "deepseek-v4.1-flash"
    f.sync_all()

def _mut_speed_topology_mismatch(f: FixtureEnv):
    f.speed_none_art["topology"] = "switch"
    f.sync_all()

def _mut_speed_mode_mismatch(f: FixtureEnv):
    f.speed_none_art["workloads"]["code_python"]["timings"]["mode"] = "tp2-dflash2"
    f.sync_all()

def _mut_cs_mode_mismatch(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["mode"] = "tp2-dflash2"
    f.sync_all()

def _mut_artifact_symlink(f: FixtureEnv):
    link = f.root / "bench/results/runs/muse1/speed_sym.json"
    os.symlink(f.root / f.speed_none_rel, link)
    f.v1["speed"]["muse1"]["source"]["artifact"] = "bench/results/runs/muse1/speed_sym.json"
    f.write_registries()

def _mut_artifact_escape(f: FixtureEnv):
    f.v1["speed"]["muse1"]["source"]["artifact"] = "../escape.json"
    f.write_registries()

def _mut_artifact_sha_mismatch(f: FixtureEnv):
    f.v1["speed"]["muse1"]["source"]["sha256"] = "0" * 64
    f.write_registries()

def _mut_missing_speed_measured_at(f: FixtureEnv):
    f.v1["speed"]["muse1"]["source"].pop("measured_at")
    f.write_registries()

def _mut_missing_quality_measured_at(f: FixtureEnv):
    f.v1["quality"]["muse1"]["source"].pop("measured_at")
    f.write_registries()

def _mut_non_utc_measured_at(f: FixtureEnv):
    f.v1["speed"]["muse1"]["source"]["measured_at"] = "2026-12-26T12:00:00+00:00"
    f.write_registries()

def _mut_stage4_bad_measured_at(f: FixtureEnv):
    f.v1["concurrency_sweep"]["muse1"]["measured_at"] = "2026-12-26"
    f.write_registries()

def _mut_cloud_bad_measured_at(f: FixtureEnv):
    f.cloud_entry["measured_at"] = "2026-12-26 12:00:00"
    f.write_registries()

def _mut_invalid_calendar_speed_measured_at(f: FixtureEnv):
    f.v1["speed"]["muse1"]["source"]["measured_at"] = "2026-02-31T12:00:00Z"
    f.write_registries()

def _mut_invalid_calendar_quality_measured_at(f: FixtureEnv):
    f.v1["quality"]["muse1"]["source"]["measured_at"] = "2026-02-31T12:00:00Z"
    f.write_registries()

def _mut_invalid_calendar_stage4_measured_at(f: FixtureEnv):
    f.v1["concurrency_sweep"]["muse1"]["measured_at"] = "2026-02-31T12:00:00Z"
    f.write_registries()

def _mut_invalid_calendar_cloud_measured_at(f: FixtureEnv):
    f.cloud_entry["measured_at"] = "2026-02-31T12:00:00Z"
    f.write_registries()

def _mut_weights_rev_zero(f: FixtureEnv):
    f.eval_none_art["index_v1"]["weights_revision"] = "0" * 40
    f.sync_all()

def _mut_weights_rev_short(f: FixtureEnv):
    f.eval_none_art["index_v1"]["weights_revision"] = "abcd1234"
    f.sync_all()

def _mut_quantization_empty(f: FixtureEnv):
    f.eval_none_art["index_v1"]["quantization"] = ""
    f.sync_all()

def _mut_max_seq_speed_nonpositive(f: FixtureEnv):
    f.speed_none_art["max_seq"] = 0
    f.sync_all()

def _mut_max_seq_cs_nonpositive(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["max_seq"] = 0
    f.sync_all()

def _mut_max_seq_mismatch_cs(f: FixtureEnv):
    f.speed_med_art["context_sweep"]["max_seq"] = 40000
    f.sync_all()

def _mut_max_seq_none_below_reserve(f: FixtureEnv):
    # Largest prompt in muse1-none is 32768 + 256 + 32 = 33056; + 256 + 32 = 33344; 33343 fails
    f.speed_none_art["max_seq"] = 33343
    f.speed_none_art["context_sweep"]["max_seq"] = 33343
    f.stage4_art["max_seq"] = 33343
    f.sync_all()

def _mut_max_seq_think_below_reserve(f: FixtureEnv):
    # Largest prompt in muse1-medium is 32768 + 180 + 32 = 32980; + 256 + 4096 + 32 = 37364; 37363 fails
    f.speed_med_art["max_seq"] = 37363
    f.speed_med_art["context_sweep"]["max_seq"] = 37363
    f.sync_all()

def _mut_stage1_missing_ref(f: FixtureEnv):
    f.eval_none_art.pop("stage1")
    f.sync_all()

def _mut_stage1_symlink(f: FixtureEnv):
    link = f.root / "bench/results/runs/muse1/stage1_link.json"
    os.symlink(f.root / f.stage1_rel, link)
    f.eval_none_art["stage1"] = {"artifact": "bench/results/runs/muse1/stage1_link.json", "sha256": _sha256_bytes(link.read_bytes())}
    f.sync_all()

def _mut_stage1_sha_mismatch(f: FixtureEnv):
    f.eval_none_art["stage1"]["sha256"] = "0" * 64
    ev_sha = f._write_json(f.eval_none_rel, f.eval_none_art)
    f.v1["quality"]["muse1"]["source"]["sha256"] = ev_sha
    f.write_registries()

def _mut_stage1_wrong_model(f: FixtureEnv):
    f.stage1_art["model"] = "deepseek-v4.1-flash"
    f.sync_all()

def _mut_stage1_wrong_topology(f: FixtureEnv):
    f.stage1_art["topology"] = "switch"
    f.sync_all()

def _mut_stage1_wrong_mode(f: FixtureEnv):
    f.stage1_art["mode"] = "tp2-dflash2"
    f.sync_all()

def _mut_stage1_wrong_effort(f: FixtureEnv):
    f.stage1_art["reasoning_effort"] = "medium"
    f.sync_all()

def _mut_stage1_wrong_temp(f: FixtureEnv):
    f.stage1_art["temperature"] = 0.1
    f.sync_all()

def _mut_stage1_wrong_parity_tokens(f: FixtureEnv):
    f.stage1_art["parity_tokens"] = 32
    f.sync_all()

def _mut_stage1_wrong_parity_matched(f: FixtureEnv):
    f.stage1_art["parity_matched"] = 4
    f.sync_all()

def _mut_stage1_wrong_parity_total(f: FixtureEnv):
    f.stage1_art["parity_total"] = 4
    f.sync_all()

def _mut_stage1_exact_match_false(f: FixtureEnv):
    f.stage1_art["exact_match_ar"] = False
    f.sync_all()

def _mut_stage1_gsm8k_total(f: FixtureEnv):
    f.stage1_art["gsm8k_total"] = 39
    f.sync_all()

def _mut_stage1_humaneval_total(f: FixtureEnv):
    f.stage1_art["humaneval_total"] = 19
    f.sync_all()

def _mut_stage1_gsm8k_disagrees_eval(f: FixtureEnv):
    f.stage1_art["gsm8k_correct"] = 37
    f.sync_all()

def _mut_stage1_humaneval_disagrees_eval(f: FixtureEnv):
    f.stage1_art["humaneval_pass"] = 17
    f.sync_all()

def _mut_v1_gsm8k_disagrees_eval(f: FixtureEnv):
    f.v1["quality"]["muse1"]["scores"]["gsm8k"] = [37, 40]
    f.write_registries()

def _mut_variant_stage1_conflicts_profile(f: FixtureEnv):
    alt_st1 = copy.deepcopy(f.stage1_art)
    alt_st1["gsm8k_correct"] = 37
    alt_rel = "bench/results/runs/muse1/stage1_alt.json"
    alt_sha = f._write_json(alt_rel, alt_st1)
    f.eval_med_art["stage1"] = {"artifact": alt_rel, "sha256": alt_sha}
    f.eval_med_art["gsm8k_correct"] = 37
    f.eval_med_art["scores"]["gsm8k"] = [37, 40]
    f.sync_all()

def _mut_stage1_tokens_nonpos(f: FixtureEnv):
    f.stage1_art["total_completion_tokens"] = 0
    f.sync_all()

def _mut_stage1_decode_s_nonpos(f: FixtureEnv):
    f.stage1_art["total_decode_s"] = 0.0
    f.sync_all()

def _mut_stage1_rate_nonpos(f: FixtureEnv):
    f.stage1_art["sustained_tok_per_sec"] = 0.0
    f.sync_all()

def _mut_stage1_rate_disagrees(f: FixtureEnv):
    f.stage1_art["sustained_tok_per_sec"] = 250.0
    f.sync_all()

def _mut_proto_non_v15(f: FixtureEnv):
    old_sha = validate.pinned_protocol_sha_for_effort("none")
    f.eval_none_art["protocol_sha256"] = old_sha
    f.eval_none_art["index_v1"]["protocol_sha256"] = old_sha
    f.sync_all()

def _mut_proto_wrong_effort_v15(f: FixtureEnv):
    none_sha = validate.V15_MANIFEST_SHAS["none"]
    f.eval_med_art["protocol_sha256"] = none_sha
    f.eval_med_art["index_v1"]["protocol_sha256"] = none_sha
    f.sync_all()

def _mut_proto_eval_vs_index_mismatch(f: FixtureEnv):
    f.eval_none_art["protocol_sha256"] = "0" * 64
    f.sync_all()

def _mut_v15_manifest_drifted(f: FixtureEnv):
    mp = f.root / "bench/results/quality_v1_5_protocol.json"
    obj = json.loads(mp.read_text(encoding="utf-8"))
    obj["decoding"]["temperature"] = 0.2
    mp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")

def _mut_eval_effort_mismatch_variant(f: FixtureEnv):
    f.eval_med_art["reasoning_effort"] = "high"
    f.sync_all()

def _mut_eval_effort_mismatch_profile(f: FixtureEnv):
    f.eval_none_art["reasoning_effort"] = "medium"
    f.sync_all()

def _mut_fire_denom(suite: str):
    def _fn(f: FixtureEnv):
        f.eval_none_art["scores"][suite] = [30, 59]
        f.sync_all()
    return _fn

def _mut_fire_v1_mismatch(f: FixtureEnv):
    f.v1["quality"]["muse1"]["scores"]["gpqa"] = [34, 60]
    f.write_registries()

def _mut_task_id(suite: str):
    def _fn(f: FixtureEnv):
        f.eval_none_art["task_ids_sha256"][suite] = "0" * 64
        f.sync_all()
    return _fn

def _mut_ru_requests_239(f: FixtureEnv):
    f.eval_none_art["reasoning_usage"]["requests"] = 239
    f.sync_all()

def _mut_ru_reported_239(f: FixtureEnv):
    f.eval_none_art["reasoning_usage"]["reported"] = 239
    f.sync_all()

def _mut_ru_bounds_max_gt_total(f: FixtureEnv):
    f.eval_med_art["reasoning_usage"] = {"requests": 240, "reported": 240, "nonzero": 2, "total_tokens": 100, "max_tokens": 200}
    f.sync_all()

def _mut_ru_impossible_total(f: FixtureEnv):
    f.eval_med_art["reasoning_usage"] = {"requests": 240, "reported": 240, "nonzero": 2, "total_tokens": 500, "max_tokens": 100}
    f.sync_all()

def _mut_ru_nonzero_on_none(f: FixtureEnv):
    f.eval_none_art["reasoning_usage"] = {"requests": 240, "reported": 240, "nonzero": 1, "total_tokens": 10, "max_tokens": 10}
    f.sync_all()

def _mut_ru_exceeds_manifest_limit(f: FixtureEnv):
    f.eval_med_art["reasoning_usage"] = {"requests": 240, "reported": 240, "nonzero": 1, "total_tokens": 100000, "max_tokens": 100000}
    f.sync_all()

def _mut_tu_reported_239(f: FixtureEnv):
    f.eval_none_art["token_usage"]["reported"] = 239
    f.sync_all()

def _mut_tu_input_bounds(f: FixtureEnv):
    f.eval_none_art["token_usage"]["input_tokens"] = 1000
    f.eval_none_art["token_usage"]["max_input_tokens"] = 1000
    f.sync_all()

def _mut_tu_output_lt_passed(f: FixtureEnv):
    f.eval_none_art["token_usage"]["output_tokens"] = 10
    f.sync_all()

def _mut_tu_combined_exceeds_limit(f: FixtureEnv):
    f.eval_none_art["token_usage"]["output_tokens"] = 10_000_000
    f.sync_all()

def _mut_tc_missing_suite(f: FixtureEnv):
    f.eval_none_art["truncated_count"].pop("gpqa")
    f.sync_all()

def _mut_tc_gt_60(f: FixtureEnv):
    f.eval_none_art["truncated_count"]["gpqa"] = 61
    f.sync_all()

def _mut_tc_negative(f: FixtureEnv):
    f.eval_none_art["truncated_count"]["gpqa"] = -1
    f.sync_all()

def _mut_st_wrong_clock(f: FixtureEnv):
    f.eval_none_art["solve_time"]["clock"] = "claude_launch_to_exit"
    f.sync_all()

def _mut_st_reported_239(f: FixtureEnv):
    f.eval_none_art["solve_time"]["reported"] = 239
    f.sync_all()

def _mut_st_mean_mismatch(f: FixtureEnv):
    f.eval_none_art["solve_time"]["mean_ms"] = 1200.0
    f.sync_all()

def _mut_st_suite_avg_mismatch(f: FixtureEnv):
    f.eval_none_art["solve_time"]["by_suite_mean_ms"]["gpqa"] = 2000.0
    f.sync_all()

def _mut_st_median_gt_p90(f: FixtureEnv):
    f.eval_none_art["solve_time"]["median_ms"] = 1200.0
    f.eval_none_art["solve_time"]["p90_ms"] = 1000.0
    f.sync_all()

def _mut_st_p90_gt_total(f: FixtureEnv):
    f.eval_none_art["solve_time"]["p90_ms"] = f.eval_none_art["solve_time"]["total_ms"] + 1.0
    f.sync_all()

def _mut_missing_workload(f: FixtureEnv):
    f.speed_none_art["workloads"].pop("chat_tech")
    f.sync_all()

def _mut_missing_prefill_size(f: FixtureEnv):
    f.speed_none_art["prefill"].pop("4096")
    f.sync_all()

def _mut_missing_conc_4(f: FixtureEnv):
    f.speed_none_art["concurrency"].pop("4")
    f.sync_all()

def _mut_v1_speed_summary_mismatch(f: FixtureEnv):
    f.v1["speed"]["muse1"]["prefix_ms"] = 999.0
    f.write_registries()

def _mut_speed_effort_mismatch(f: FixtureEnv):
    f.speed_med_art["reasoning_effort"] = "high"
    f.sync_all()

def _mut_speed_mrt_on_none(f: FixtureEnv):
    f.speed_none_art["max_reasoning_tokens"] = 512
    f.sync_all()

def _mut_speed_mrt_out_of_range(f: FixtureEnv):
    f.speed_med_art["max_reasoning_tokens"] = 20000
    f.speed_med_art["context_sweep"]["max_reasoning_tokens"] = 20000
    f.sync_all()

def _mut_cs_mrt_mismatch_speed(f: FixtureEnv):
    f.speed_med_art["context_sweep"]["max_reasoning_tokens"] = 2048
    f.sync_all()

def _mut_cs_mrt_on_none(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["max_reasoning_tokens"] = 512
    f.sync_all()

def _mut_wl_none_ct_255(f: FixtureEnv):
    w = f.speed_none_art["workloads"]["code_python"]
    w["completion_tokens"] = 255
    w["timings"]["completion_tokens"] = 255
    w["decode_tps"] = round(1000.0 * 254 / (w["total_ms"] - w["ttft_ms"]), 2)
    f.sync_all()

def _mut_wl_none_rt_nonzero(f: FixtureEnv):
    w = f.speed_none_art["workloads"]["code_python"]
    w["reasoning_tokens"] = 2
    f.sync_all()

def _mut_wl_none_bad_fr(f: FixtureEnv):
    f.speed_none_art["workloads"]["code_python"]["finish_reason"] = "other"
    f.sync_all()

def _mut_wl_think_fr_length(f: FixtureEnv):
    f.speed_med_art["workloads"]["code_python"]["finish_reason"] = "length"
    f.sync_all()

def _mut_wl_think_over_budget(f: FixtureEnv):
    w = f.speed_med_art["workloads"]["code_python"]
    w["reasoning_tokens"] = 4300
    f.sync_all()

def _mut_wl_timings_pt_mismatch(f: FixtureEnv):
    f.speed_none_art["workloads"]["code_python"]["timings"]["prompt_tokens"] = 99
    f.sync_all()

def _mut_wl_timings_ct_mismatch(f: FixtureEnv):
    f.speed_none_art["workloads"]["code_python"]["timings"]["completion_tokens"] = 200
    f.sync_all()

def _mut_wl_timings_ct_exceeds_cap_none(f: FixtureEnv):
    f.speed_none_art["workloads"]["code_python"]["timings"]["completion_tokens"] = 257
    f.sync_all()

def _mut_wl_timings_ct_exceeds_cap_think(f: FixtureEnv):
    f.speed_med_art["workloads"]["code_python"]["timings"]["completion_tokens"] = 256 + f.speed_med_art["max_reasoning_tokens"] + 1
    f.sync_all()

def _mut_wl_timings_cached_bad(f: FixtureEnv):
    f.speed_none_art["workloads"]["code_python"]["timings"]["cached_prefix_tokens"] = 999
    f.sync_all()

def _mut_wl_decode_tps_mismatch(f: FixtureEnv):
    f.speed_none_art["workloads"]["code_python"]["decode_tps"] = 500.0
    f.speed_none_art["avg_decode_tps"] = round(sum(w["decode_tps"] for w in f.speed_none_art["workloads"].values()) / 5.0, 2)
    f.sync_all()

def _mut_wl_think_cut_mean(f: FixtureEnv):
    f.speed_med_art["workloads"]["code_python"].update(cut=True, finish_reason="length")
    f.sync_all()


def _mut_sampled_legacy_digest(f: FixtureEnv):
    original = json.loads((REPO_ROOT / "bench/results/v1.json").read_text())
    f.v1["variants"]["muse1-medium"].update(speed=original["speed"]["muse1"], quality=original["quality"]["muse1"])
    f.write_registries()


def _mut_sampled_wrong_version(f: FixtureEnv):
    f.speed_med_art["speed_protocol_version"] = 2
    f.speed_med_art["context_sweep"]["speed_protocol_version"] = 2
    f.sync_all()


def _mut_sampled_mixed_version(f: FixtureEnv):
    f.speed_med_art["context_sweep"]["speed_protocol_version"] = 2
    f.sync_all()


def _mut_sampled_missing_context_receipt(f: FixtureEnv):
    del f.speed_med_art["context_sweep"]["cache_salt_check"]
    f.sync_all()


def _mut_sampled_full_cache_receipt(f: FixtureEnv):
    f.speed_med_art["cache_salt_check"]["rounds"][2]["same_salt"] = 256
    f.sync_all()


def _mut_sampled_extra_cache_round(f: FixtureEnv):
    rounds = f.speed_med_art["cache_salt_check"]["rounds"]
    rounds.append(copy.deepcopy(rounds[0]))
    f.sync_all()


def _mut_sampled_warm_concurrency(f: FixtureEnv):
    trial = f.speed_med_art["concurrency"]["4"]["trials"][2]
    trial.update(prompt_tokens=100, cached_prefix_tokens=70)
    f.sync_all()


def _mut_sampled_warm_workload(f: FixtureEnv):
    f.speed_med_art["workloads"]["code_rust"]["timings"]["cached_prefix_tokens"] = 70
    f.sync_all()


def _mut_sampled_warm_turn1(f: FixtureEnv):
    f.speed_med_art["prefix_cache"]["turn1_cached_tokens"] = 70
    f.sync_all()


def _mut_sampled_wrong_temperature(f: FixtureEnv):
    f.speed_med_art["decoding"]["temperature"] = 0.0
    f.sync_all()


def _mut_sampled_wrong_top_p(f: FixtureEnv):
    f.speed_med_art["context_sweep"]["decoding"]["top_p"] = 1.0
    f.sync_all()


def _mut_sampled_wrong_seed(f: FixtureEnv):
    f.speed_med_art["workloads"]["code_python"]["seed"] = 102
    f.sync_all()


def _mut_sampled_missing_seed(f: FixtureEnv):
    f.speed_med_art["context_sweep"]["sizes"]["1024"]["followup"][0].pop("seed")
    f.sync_all()


def _mut_sampled_negative_hold(f: FixtureEnv):
    f.speed_med_art["context_sweep"]["held_seconds"] = -0.5
    f.sync_all()


def _mut_sampled_missing_avoid(f: FixtureEnv):
    f.speed_med_art["context_sweep"].pop("avoid")
    f.sync_all()


def _mut_sampled_missing_stamp(f: FixtureEnv):
    f.speed_med_art["prefix_cache"].pop("turn2_end_utc_ms")
    f.sync_all()


def _mut_sampled_overlap(f: FixtureEnv):
    row = f.speed_med_art["context_sweep"]["sizes"]["1024"]["fresh"][0]
    row.update(start_utc_ms=3_580_000, end_utc_ms=3_587_000)  # Touch the wrapped 59:52 UTC window.
    f.sync_all()


def _mut_sampled_reversed_stamp(f: FixtureEnv):
    row = f.speed_med_art["concurrency"]["4"]["trials"][0]
    row["end_utc_ms"] = row["start_utc_ms"] - 1
    f.sync_all()


def _mut_sampled_overlong_request(f: FixtureEnv):
    row = f.speed_med_art["prefill"]["512"]
    row["end_utc_ms"] = row["start_utc_ms"] + 60_001
    f.sync_all()


def _mut_sampled_void(f: FixtureEnv):
    f.speed_med_art["context_sweep"]["void"] = {"seed": 1001, "start_utc_ms": 3_580_000, "end_utc_ms": 3_587_000}
    f.sync_all()


def _mut_wl_avg_decode_tps_mismatch(f: FixtureEnv):
    f.speed_none_art["avg_decode_tps"] = 999.0
    f.sync_all()

def _mut_pf_pt_below_band(f: FixtureEnv):
    pf = f.speed_none_art["prefill"]["512"]
    pf["prompt_tokens"] = 512 - 65
    pf["prefill_tps"] = round(1000.0 * (pf["prompt_tokens"] - pf["cached_prefix_tokens"]) / pf["prefill_ms"], 1)
    f.sync_all()

def _mut_pf_pt_above_band(f: FixtureEnv):
    pf = f.speed_none_art["prefill"]["512"]
    pf["prompt_tokens"] = 512 + 257
    pf["prefill_tps"] = round(1000.0 * (pf["prompt_tokens"] - pf["cached_prefix_tokens"]) / pf["prefill_ms"], 1)
    f.sync_all()

def _mut_pf_cached_missing(f: FixtureEnv):
    f.speed_none_art["prefill"]["512"].pop("cached_prefix_tokens")
    f.sync_all()

def _mut_pf_cached_bad_muse(f: FixtureEnv):
    f.speed_none_art["prefill"]["512"]["cached_prefix_tokens"] = 69
    f.sync_all()

def _mut_pf_cached_68_on_deep(f: FixtureEnv):
    pf = f.deep_speed_art["prefill"]["512"]
    pf["cached_prefix_tokens"] = 68
    pf["prefill_tps"] = round(1000.0 * (pf["prompt_tokens"] - 68) / pf["prefill_ms"], 1)
    f.sync_all()

def _mut_pf_ct_exceeds_budget(f: FixtureEnv):
    f.speed_none_art["prefill"]["512"]["completion_tokens"] = 8
    f.sync_all()

def _mut_pf_bad_fr(f: FixtureEnv):
    f.speed_none_art["prefill"]["512"]["finish_reason"] = "error"
    f.sync_all()

def _mut_pf_ttft_lt_prefill(f: FixtureEnv):
    f.speed_none_art["prefill"]["512"]["ttft_ms"] = 1.0
    f.sync_all()

def _mut_pf_tps_mismatch(f: FixtureEnv):
    f.speed_none_art["prefill"]["512"]["prefill_tps"] = 99999.0
    f.sync_all()

def _mut_pf_old_formula_refused(f: FixtureEnv):
    pf = f.speed_none_art["prefill"]["512"]
    assert pf["cached_prefix_tokens"] == 68
    pf["prefill_tps"] = round(1000.0 * pf["prompt_tokens"] / pf["prefill_ms"], 1)
    f.sync_all()

def _mut_pc_none_ct_gt_32(f: FixtureEnv):
    f.speed_none_art["prefix_cache"]["turn1_completion_tokens"] = 40
    f.sync_all()

def _mut_pc_none_rt_nonzero(f: FixtureEnv):
    f.speed_none_art["prefix_cache"]["turn2_reasoning_tokens"] = 3
    f.sync_all()

def _mut_pc_none_bad_fr(f: FixtureEnv):
    f.speed_none_art["prefix_cache"]["turn1_finish_reason"] = "bad"
    f.sync_all()

def _mut_pc_think_fr_length(f: FixtureEnv):
    f.speed_med_art["prefix_cache"]["turn2_finish_reason"] = "length"
    f.sync_all()

def _mut_pc_think_over_budget(f: FixtureEnv):
    f.speed_med_art["prefix_cache"]["turn1_reasoning_tokens"] = 4120
    f.sync_all()

def _mut_pc_t2_le_t1(f: FixtureEnv):
    f.speed_none_art["prefix_cache"]["turn2_prompt_tokens"] = 900
    f.sync_all()

def _mut_pc_t2_cached_oob(f: FixtureEnv):
    f.speed_none_art["prefix_cache"]["turn2_cached_tokens"] = 2000
    f.sync_all()

def _mut_pc_speedup_mismatch(f: FixtureEnv):
    f.speed_none_art["prefix_cache"]["speedup_x"] = 9.9
    f.sync_all()

def _mut_conc_tokens_missing(f: FixtureEnv):
    f.speed_none_art.pop("conc_tokens")
    f.sync_all()

def _mut_conc_tokens_not_128(f: FixtureEnv):
    f.speed_none_art["conc_tokens"] = 64
    f.sync_all()

def _mut_conc_users_mismatch(f: FixtureEnv):
    f.speed_none_art["concurrency"]["4"]["users"] = 2
    f.sync_all()

def _mut_conc_total_tokens_gt_cap(f: FixtureEnv):
    c = f.speed_none_art["concurrency"]["4"]
    c["total_tokens"] = 4 * 129
    c["agg_tps"] = round(c["total_tokens"] / c["wall_s"], 2)
    f.sync_all()

def _mut_conc_ttft_gt_wall(f: FixtureEnv):
    f.speed_none_art["concurrency"]["4"]["avg_ttft_ms"] = 5000.0
    f.sync_all()

def _mut_conc_agg_tps_mismatch(f: FixtureEnv):
    f.speed_none_art["concurrency"]["4"]["agg_tps"] = 9999.0
    f.sync_all()

def _mut_cs_missing_size(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["sizes"].pop("32768")
    f.sync_all()

def _mut_cs_only_2_fresh(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"].pop()
    f.sync_all()

def _mut_cs_only_2_followup(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["sizes"]["1024"]["followup"].pop()
    f.sync_all()

def _mut_cs_dup_pid(f: FixtureEnv):
    fr = f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"]
    fr[1]["prompt_id"] = fr[0]["prompt_id"]
    f.sync_all()

def _mut_cs_bad_budget(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["output_budget"] = 128
    f.sync_all()

def _mut_cs_fresh_pt_oob(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["prompt_tokens"] = 900
    f.sync_all()

def _mut_cs_fresh_cached_muse_bad(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["cached_prefix_tokens"] = 12
    f.sync_all()

def _mut_cs_fresh_cached_deep_68(f: FixtureEnv):
    f.deep_speed_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["cached_prefix_tokens"] = 68
    f.sync_all()

def _mut_cs_fu_pt_le_fresh(f: FixtureEnv):
    fr = f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"][0]
    fu = f.speed_none_art["context_sweep"]["sizes"]["1024"]["followup"][0]
    fu["prompt_tokens"] = fr["prompt_tokens"]
    fu["cached_prefix_tokens"] = 0
    f.sync_all()

def _mut_cs_fu_ct_ge_pt(f: FixtureEnv):
    fu = f.speed_none_art["context_sweep"]["sizes"]["1024"]["followup"][0]
    fu["cached_prefix_tokens"] = fu["prompt_tokens"]
    f.sync_all()

def _mut_cs_fu_ct_neg(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["sizes"]["1024"]["followup"][0]["cached_prefix_tokens"] = -1
    f.sync_all()

def _mut_cs_fu_ct_gt_earlier_muse_off(f: FixtureEnv):
    fr = f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"][0]
    fu = f.speed_none_art["context_sweep"]["sizes"]["1024"]["followup"][0]
    fu["prompt_tokens"] = fr["prompt_tokens"] + fr["completion_tokens"] + 50
    fu["cached_prefix_tokens"] = fr["prompt_tokens"] + fr["completion_tokens"] + 9
    f.sync_all()

def _mut_cs_fu_ct_gt_earlier_muse_think(f: FixtureEnv):
    fr = f.speed_med_art["context_sweep"]["sizes"]["1024"]["fresh"][0]
    fu = f.speed_med_art["context_sweep"]["sizes"]["1024"]["followup"][0]
    fu["prompt_tokens"] = fr["prompt_tokens"] + fr["completion_tokens"] + fr["reasoning_tokens"] + 50
    fu["cached_prefix_tokens"] = fr["prompt_tokens"] + fr["completion_tokens"] + fr["reasoning_tokens"] + 9
    f.sync_all()

def _mut_cs_fu_ct_gt_earlier_deep(f: FixtureEnv):
    fr = f.deep_speed_art["context_sweep"]["sizes"]["1024"]["fresh"][0]
    fu = f.deep_speed_art["context_sweep"]["sizes"]["1024"]["followup"][0]
    fu["prompt_tokens"] = fr["prompt_tokens"] + fr["completion_tokens"] + 50
    fu["cached_prefix_tokens"] = fr["prompt_tokens"] + fr["completion_tokens"] + 9
    f.sync_all()

def _mut_cs_trial_none_ct_255(f: FixtureEnv):
    tr = f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"][0]
    tr["completion_tokens"] = 255
    tr["decode_tps"] = round(1000.0 * 254 / (tr["total_ms"] - tr["ttft_ms"]), 2)
    f.sync_all()

def _mut_cs_trial_none_rt_nonzero(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["reasoning_tokens"] = 1
    f.sync_all()

def _mut_cs_trial_none_bad_fr(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["finish_reason"] = "bad"
    f.sync_all()

def _mut_cs_trial_think_fr_length(f: FixtureEnv):
    f.speed_med_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["finish_reason"] = "length"
    f.sync_all()

def _mut_cs_trial_think_over_budget(f: FixtureEnv):
    f.speed_med_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["reasoning_tokens"] = 4300
    f.sync_all()

def _mut_cs_trial_decode_tps_mismatch(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["decode_tps"] = 999.0
    f.sync_all()

def _mut_stage4_in_variant(f: FixtureEnv):
    f.v1["variants"]["muse1-medium"]["concurrency_sweep"] = copy.deepcopy(f.v1["concurrency_sweep"]["muse1"])
    f.write_registries()

def _mut_stage4_sha_mismatch(f: FixtureEnv):
    f.v1["concurrency_sweep"]["muse1"]["sha256"] = "0" * 64
    f.write_registries()

def _mut_stage4_symlink(f: FixtureEnv):
    link = f.root / "bench/results/runs/muse1/cs4_sym.json"
    os.symlink(f.root / f.stage4_rel, link)
    f.v1["concurrency_sweep"]["muse1"]["artifact"] = "bench/results/runs/muse1/cs4_sym.json"
    f.write_registries()

def _mut_stage4_meta_rev_mismatch(f: FixtureEnv):
    f.v1["concurrency_sweep"]["muse1"]["revision"] = "b" * 40
    f.write_registries()

def _mut_stage4_setup_mismatch(f: FixtureEnv):
    f.stage4_art["setup"] = "muse2"
    f.sync_all()

def _mut_stage4_model_mismatch(f: FixtureEnv):
    f.stage4_art["model"] = "deepseek-v4.1-flash"
    f.sync_all()

def _mut_stage4_topology_mismatch(f: FixtureEnv):
    f.stage4_art["topology"] = "switch"
    f.sync_all()

def _mut_stage4_effort_mismatch(f: FixtureEnv):
    f.stage4_art["reasoning_effort"] = "medium"
    f.sync_all()

def _mut_stage4_budget_mismatch(f: FixtureEnv):
    f.stage4_art["output_budget"] = 128
    f.sync_all()

def _mut_stage4_slots_nonpos(f: FixtureEnv):
    f.stage4_art["max_concurrent_slots"] = 0
    f.sync_all()

def _mut_stage4_invalid_size(f: FixtureEnv):
    f.stage4_art["sizes"]["2048"] = copy.deepcopy(f.stage4_art["sizes"]["1024"])
    f.sync_all()

def _mut_stage4_bad_level1(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["levels"]["1"] = {"status": "ok", "source": "manual"}
    f.sync_all()

def _mut_stage4_tuning_anchor_budget_mismatch(f: FixtureEnv):
    # Profile is "tuning", so Stage 3 does not enforce output_budget; Stage 4 must catch it!
    f.speed_none_art["context_sweep"]["output_budget"] = 128
    f.sync_all()
    f.v1["status"]["muse1"] = "tuning"
    f.write_registries()

def _mut_stage4_tuning_anchor_fresh_pt(f: FixtureEnv):
    # Finding (a): profile is "tuning", anchor fresh trial has bad prompt_tokens; Stage 4 must catch it!
    f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["prompt_tokens"] = 900
    f.sync_all()
    f.v1["status"]["muse1"] = "tuning"
    f.write_registries()

def _mut_stage4_tuning_anchor_fresh_deep_cached_68(f: FixtureEnv):
    # Finding (a) on deep4-switch set to "tuning": cached_prefix_tokens=68 refused by shared Stage 3 check!
    f.deep_speed_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["cached_prefix_tokens"] = 68
    f.sync_all()
    f.v1["status"]["deep4-switch"] = "tuning"
    f.write_registries()

def _mut_stage4_tuning_anchor_fresh_tps(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["decode_tps"] = 999.0
    f.sync_all()
    f.v1["status"]["muse1"] = "tuning"
    f.write_registries()

def _mut_stage4_bad_stop_reason(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["stop_reason"] = "stopped"
    f.sync_all()

def _mut_stage4_missing_peak_confirmed(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"].pop("peak_confirmed")
    f.sync_all()

def _mut_stage4_safety_limit_peak_confirmed_true(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["stop_reason"] = "safety_limit"
    f.stage4_art["sizes"]["1024"]["peak_confirmed"] = True
    f.sync_all()

def _mut_stage4_decline_missing_8(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["levels"].pop("8")
    f.sync_all()

def _mut_stage4_cap_exceeded_zero_levels(f: FixtureEnv):
    # Finding (d): stop_reason="capacity_exceeded" with no capacity_exceeded level refused!
    f.stage4_art["sizes"]["1024"]["stop_reason"] = "capacity_exceeded"
    f.stage4_art["sizes"]["1024"]["levels"] = {"1": {"status": "ok", "source": "context_sweep_anchor"}}
    f.stage4_art["sizes"]["1024"]["peak_concurrency"] = 1
    f.sync_all()

def _mut_stage4_cap_bad_reason(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["stop_reason"] = "capacity_exceeded"
    f.stage4_art["sizes"]["1024"]["levels"] = {
        "1": {"status": "ok", "source": "context_sweep_anchor"},
        "2": {"status": "capacity_exceeded", "reason": "timeout", "confirmed": True},
    }
    f.stage4_art["sizes"]["1024"]["peak_concurrency"] = 1
    f.sync_all()

def _mut_stage4_cap_unconfirmed(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["stop_reason"] = "capacity_exceeded"
    f.stage4_art["sizes"]["1024"]["levels"] = {
        "1": {"status": "ok", "source": "context_sweep_anchor"},
        "2": {"status": "capacity_exceeded", "reason": "server_capacity", "confirmed": False},
    }
    f.stage4_art["sizes"]["1024"]["peak_concurrency"] = 1
    f.sync_all()

def _mut_stage4_cap_level_with_decline(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["stop_reason"] = "decline"
    f.stage4_art["sizes"]["1024"]["levels"]["16"] = {
        "status": "capacity_exceeded", "reason": "server_capacity", "confirmed": True,
    }
    f.sync_all()

def _mut_stage4_cap_level_with_safety_limit(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["stop_reason"] = "safety_limit"
    f.stage4_art["sizes"]["1024"]["peak_confirmed"] = False
    f.stage4_art["sizes"]["1024"]["levels"]["16"] = {
        "status": "capacity_exceeded", "reason": "server_capacity", "confirmed": True,
    }
    f.sync_all()

def _mut_stage4_cap_midpoint_only_with_cap_stop(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["stop_reason"] = "capacity_exceeded"
    f.stage4_art["sizes"]["1024"]["levels"]["6"] = {
        "status": "capacity_exceeded", "reason": "server_capacity", "confirmed": True,
    }
    f.sync_all()

def _mut_stage4_only_2_repeats(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["levels"]["2"]["repeats"].pop()
    f.sync_all()

def _mut_stage4_wrong_slot_count(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["levels"]["2"]["repeats"][0]["requests"].pop()
    f.sync_all()

def _mut_stage4_slot_ok_false(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["levels"]["2"]["repeats"][0]["requests"][0]["ok"] = False
    f.sync_all()

def _mut_stage4_slot_empty_pid(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["levels"]["2"]["repeats"][0]["requests"][0]["prompt_id"] = ""
    f.sync_all()

def _mut_stage4_slot_pt_oob(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["levels"]["2"]["repeats"][0]["requests"][0]["prompt_tokens"] = 900
    f.sync_all()

def _mut_stage4_slot_cached_bad(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["levels"]["2"]["repeats"][0]["requests"][0]["cached_prefix_tokens"] = 12
    f.sync_all()

def _mut_stage4_slot_deep_cached_68(f: FixtureEnv):
    f.deep_stage4_art["sizes"]["1024"]["levels"]["2"]["repeats"][0]["requests"][0]["cached_prefix_tokens"] = 68
    f.sync_all()

def _mut_stage4_slot_rt_nonzero(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["levels"]["2"]["repeats"][0]["requests"][0]["reasoning_tokens"] = 3
    f.sync_all()

def _mut_stage4_slot_tps_mismatch(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["levels"]["2"]["repeats"][0]["requests"][0]["decode_tps"] = 999.0
    f.sync_all()

def _mut_stage4_peak_wrong(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["peak_concurrency"] = 2
    f.sync_all()

def _mut_stage4_peak_tie_prefers_smaller_c(f: FixtureEnv):
    # c=2: 512 tokens / 2000ms = 256 tok/s; c=4: 1024 tokens / 4000ms = 256 tok/s -> exact tie, must pick c=2!
    for rep in f.stage4_art["sizes"]["1024"]["levels"]["2"]["repeats"]:
        rep["wall_ms"] = 2000.0
    for rep in f.stage4_art["sizes"]["1024"]["levels"]["4"]["repeats"]:
        rep["wall_ms"] = 4000.0
    f.stage4_art["sizes"]["1024"]["peak_concurrency"] = 4
    f.sync_all()

def _mut_cloud_extra_top_key(f: FixtureEnv):
    f.cloud["extra"] = 1
    f.write_registries()

def _mut_cloud_bad_version(f: FixtureEnv):
    f.cloud["version"] = 2
    f.write_registries()

def _mut_cloud_bad_top_proto(f: FixtureEnv):
    f.cloud["protocol_sha256"] = "0" * 64
    f.write_registries()

def _mut_cloud_bad_slug(f: FixtureEnv):
    f.cloud["models"]["BAD_SLUG"] = copy.deepcopy(f.cloud_entry)
    f.write_registries()

def _mut_cloud_bad_provider(f: FixtureEnv):
    f.cloud_entry["provider"] = "OtherProvider"
    f.write_registries()

def _mut_cloud_bad_status(f: FixtureEnv):
    f.cloud_entry["status"] = "broken"
    f.write_registries()

def _mut_cloud_empty_model_id(f: FixtureEnv):
    f.cloud_entry["model_id"] = ""
    f.write_registries()

def _mut_cloud_empty_display_name(f: FixtureEnv):
    f.cloud_entry["display_name"] = ""
    f.write_registries()

def _mut_cloud_bad_access_path(f: FixtureEnv):
    f.cloud_entry["access_path"] = "api"
    f.write_registries()

def _mut_cloud_tools_true(f: FixtureEnv):
    f.cloud_entry["tools_enabled"] = True
    f.write_registries()

def _mut_cloud_web_search_true(f: FixtureEnv):
    f.cloud_entry["web_search_enabled"] = True
    f.write_registries()

def _mut_cloud_bad_effort(f: FixtureEnv):
    f.cloud_entry["reasoning_effort"] = "ultra"
    f.write_registries()

def _mut_cloud_bad_entry_proto(f: FixtureEnv):
    f.cloud_entry["protocol_sha256"] = "0" * 64
    f.write_registries()

def _mut_cloud_dup_ident(f: FixtureEnv):
    # Set is_default=False so duplicate identity is what triggers (NOT duplicate is_default)!
    dup = copy.deepcopy(f.cloud_entry)
    dup["is_default"] = False
    f.cloud["models"]["test-cloud-dup-ident"] = dup
    f.write_registries()

def _mut_cloud_dup_default(f: FixtureEnv):
    # Use a different reasoning_effort so duplicate is_default is what triggers (NOT duplicate identity)!
    dup = copy.deepcopy(f.cloud_entry)
    dup["reasoning_effort"] = "high"
    dup["protocol_sha256"] = validate.pinned_protocol_sha_for_effort("high")
    dup["status"] = "planned"
    dup.pop("eval_sha256", None)
    dup.pop("speed_sha256", None)
    f.cloud["models"]["test-cloud-dup-default"] = dup
    f.write_registries()

def _mut_cloud_context_limit_zero(f: FixtureEnv):
    f.cloud_entry["context_limit"] = 0
    f.write_registries()

def _mut_cloud_context_url_http(f: FixtureEnv):
    f.cloud_entry["context_source_url"] = "http://insecure.example.com"
    f.write_registries()

def _mut_cloud_eval_symlink(f: FixtureEnv):
    p = f.root / f"bench/results/runs/cloud/{f.cloud_slug}/eval.json"
    real = f.root / f"bench/results/runs/cloud/{f.cloud_slug}/eval_real.json"
    p.rename(real)
    os.symlink(real, p)
    f.write_registries(refresh_cloud_shas=False)

def _mut_cloud_eval_sha_mismatch(f: FixtureEnv):
    f.cloud_entry["eval_sha256"] = "0" * 64
    f.write_registries(refresh_cloud_shas=False)

def _mut_cloud_eval_bad_suite_denom(f: FixtureEnv):
    f.cloud_eval_art["scores"]["gpqa"] = [40, 59]
    f.write_registries()

def _mut_cloud_eval_ru_reported_239(f: FixtureEnv):
    f.cloud_eval_art["reasoning_usage"]["reported"] = 239
    f.write_registries()

def _mut_cloud_eval_ru_nonzero_on_none(f: FixtureEnv):
    f.cloud_eval_art["reasoning_usage"]["nonzero"] = 1
    f.cloud_eval_art["reasoning_usage"]["total_tokens"] = 10
    f.cloud_eval_art["reasoning_usage"]["max_tokens"] = 10
    f.write_registries()

def _mut_cloud_eval_ru_total_nonzero_on_none(f: FixtureEnv):
    f.cloud_eval_art["reasoning_usage"]["total_tokens"] = 5
    f.write_registries()

def _mut_cloud_eval_ru_max_nonzero_on_none(f: FixtureEnv):
    f.cloud_eval_art["reasoning_usage"]["max_tokens"] = 5
    f.write_registries()

def _mut_cloud_eval_ru_bad_type_reported(f: FixtureEnv):
    f.cloud_eval_art["reasoning_usage"]["reported"] = 240.0
    f.write_registries()

def _mut_cloud_eval_ru_adaptive_bad_bounds(f: FixtureEnv):
    slug = next(s for s, e in f.cloud["models"].items() if e["status"] == "ready" and e["reasoning_effort"] == "adaptive")
    p = f.root / f"bench/results/runs/cloud/{slug}/eval.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["reasoning_usage"]["total_tokens"] = 1
    raw = json.dumps(obj).encode("utf-8")
    p.write_bytes(raw)
    f.cloud["models"][slug]["eval_sha256"] = _sha256_bytes(raw)
    f.write_registries(refresh_cloud_shas=False)

def _mut_cloud_missing_file(f: FixtureEnv):
    (f.root / "bench/results/cloud_v1.json").unlink()

def _mut_cloud_version_bool(f: FixtureEnv):
    f.cloud["version"] = True
    f.write_registries()

def _mut_cloud_version_float(f: FixtureEnv):
    f.cloud["version"] = 1.0
    f.write_registries()

def _mut_cloud_bad_model_version_type(f: FixtureEnv):
    f.cloud_entry["model_version"] = False
    f.write_registries()

def _mut_cloud_eval_model_version_mismatch(f: FixtureEnv):
    f.cloud_eval_art["model_version"] = "other-snapshot"
    f.write_registries()

def _mut_cloud_speed_model_version_mismatch(f: FixtureEnv):
    f.cloud_speed_art["model_version"] = "other-snapshot"
    f.write_registries()

def _mut_cloud_speed_anthropic_missing_size(f: FixtureEnv):
    del f.cloud_speed_art["sizes"]["32768"]
    f.write_registries()

def _mut_cloud_speed_openai_missing_size(f: FixtureEnv):
    del f.cloud_buf_speed_art["sizes"]["32768"]
    f.write_registries()

def _mut_cloud_speed_openai_streamed(f: FixtureEnv):
    for tr in f.cloud_buf_speed_art["sizes"]["8192"]["fresh"]:
        tr["delivery"] = "streamed"
        tr["ttft_ms"] = 200.0
        tr["decode_tps"] = round(1000.0 * (tr["completion_tokens"] - 1) / (tr["total_ms"] - 200.0), 2)
    f.write_registries()

def _mut_cloud_speed_google_ready(f: FixtureEnv):
    f.cloud_entry["provider"] = "Google"
    f.cloud_entry["model_id"] = "gemini-test"
    f.cloud_entry["model_version"] = "gemini-test"
    f.cloud_eval_art["model_id"] = "gemini-test"
    f.cloud_eval_art["model_version"] = "gemini-test"
    f.cloud_speed_art["model_id"] = "gemini-test"
    f.cloud_speed_art["model_version"] = "gemini-test"
    f.cloud_eval_art.pop("solve_time", None)
    f.write_registries()

def _mut_v1_version_bool(f: FixtureEnv):
    f.v1["version"] = True
    f.write_registries()

def _mut_v1_version_float(f: FixtureEnv):
    f.v1["version"] = 1.0
    f.write_registries()

def _mut_speed_sparks_bool(f: FixtureEnv):
    f.v1["speed"]["muse1"]["sparks"] = True
    f.write_registries()

def _mut_speed_sparks_float(f: FixtureEnv):
    f.v1["speed"]["muse1"]["sparks"] = 1.0
    f.write_registries()

def _mut_stage4_missing_version(f: FixtureEnv):
    del f.stage4_art["version"]
    f.sync_all()

def _mut_stage4_bad_version(f: FixtureEnv):
    f.stage4_art["version"] = 2
    f.sync_all()

def _mut_v16_unused_manifest_drifted(f: FixtureEnv):
    p = f.root / "bench/results/quality_v1_6_protocol_enabled.json"
    p.write_bytes(p.read_bytes() + b"\n")

def _mut_cloud_eval_wrong_provider_clock(f: FixtureEnv):
    f.cloud_eval_art["solve_time"]["clock"] = "codex_turn_to_exit"
    f.write_registries()

def _mut_cloud_speed_symlink(f: FixtureEnv):
    p = f.root / f"bench/results/runs/cloud/{f.cloud_slug}/speed.json"
    real = f.root / f"bench/results/runs/cloud/{f.cloud_slug}/speed_real.json"
    p.rename(real)
    os.symlink(real, p)
    f.write_registries(refresh_cloud_shas=False)

def _mut_cloud_speed_sha_mismatch(f: FixtureEnv):
    f.cloud_entry["speed_sha256"] = "0" * 64
    f.write_registries(refresh_cloud_shas=False)

def _mut_cloud_speed_bad_budget(f: FixtureEnv):
    f.cloud_speed_art["output_budget"] = 128
    f.write_registries()

def _mut_cloud_speed_2_trials(f: FixtureEnv):
    f.cloud_speed_art["sizes"]["1024"]["fresh"].pop()
    f.write_registries()

def _mut_cloud_speed_bad_size(f: FixtureEnv):
    f.cloud_speed_art["sizes"]["2048"] = copy.deepcopy(f.cloud_speed_art["sizes"]["1024"])
    f.write_registries()

def _mut_cloud_speed_openai_extra_1024(f: FixtureEnv):
    extra = copy.deepcopy(f.cloud_buf_speed_art["sizes"]["8192"])
    for i, tr in enumerate(extra["fresh"]):
        tr["prompt_id"] = f"c_buf_1024_{i}"
        tr["prompt_tokens"] = 1024
    f.cloud_buf_speed_art["sizes"]["1024"] = extra
    f.write_registries()

def _mut_cloud_speed_openai_extra_short(f: FixtureEnv):
    extra = copy.deepcopy(f.cloud_buf_speed_art["sizes"]["8192"])
    for i, tr in enumerate(extra["fresh"]):
        tr["prompt_id"] = f"c_buf_short_{i}"
        tr["prompt_tokens"] = 120
    f.cloud_buf_speed_art["sizes"]["short"] = extra
    f.write_registries()

def _mut_cloud_speed_dup_pid(f: FixtureEnv):
    fr = f.cloud_speed_art["sizes"]["1024"]["fresh"]
    fr[1]["prompt_id"] = fr[0]["prompt_id"]
    f.write_registries()

def _mut_cloud_speed_mixed_delivery(f: FixtureEnv):
    tr = f.cloud_speed_art["sizes"]["1024"]["fresh"][0]
    tr["delivery"] = "buffered"
    tr.pop("ttft_ms")
    tr.pop("decode_tps")
    f.write_registries()

def _mut_cloud_speed_streamed_bad_tps(f: FixtureEnv):
    f.cloud_speed_art["sizes"]["1024"]["fresh"][0]["decode_tps"] = 999.0
    f.write_registries()

def _mut_cloud_speed_buffered_has_ttft(f: FixtureEnv):
    f.cloud_buf_speed_art["sizes"]["8192"]["fresh"][0]["ttft_ms"] = 100.0
    f.write_registries()

def _mut_cloud_speed_ct_lt_80(f: FixtureEnv):
    f.cloud_speed_art["sizes"]["1024"]["fresh"][0]["completion_tokens"] = 79
    f.write_registries()

def _mut_cloud_speed_bad_token_source(f: FixtureEnv):
    f.cloud_speed_art["sizes"]["1024"]["fresh"][0]["token_source"] = "estimated"
    f.write_registries()

def _mut_cloud_speed_rt_neg(f: FixtureEnv):
    f.cloud_speed_art["sizes"]["1024"]["fresh"][0]["reasoning_tokens"] = -1
    f.write_registries()

def _mut_cloud_speed_rt_nonzero_none(f: FixtureEnv):
    f.cloud_speed_art["sizes"]["1024"]["fresh"][0]["reasoning_tokens"] = 5
    f.write_registries()

def _mut_cloud_speed_pt_oob(f: FixtureEnv):
    f.cloud_speed_art["sizes"]["1024"]["fresh"][0]["prompt_tokens"] = 900
    f.write_registries()

def _mut_cloud_speed_short_missing_pt(f: FixtureEnv):
    f.cloud_speed_art["sizes"]["short"]["fresh"][0].pop("prompt_tokens")
    f.write_registries()

def _mut_cloud_speed_short_zero_pt(f: FixtureEnv):
    f.cloud_speed_art["sizes"]["short"]["fresh"][0]["prompt_tokens"] = 0
    f.write_registries()

def _mut_cloud_tuning_obs_sha_mismatch(f: FixtureEnv):
    f.cloud_entry["status"] = "tuning"
    f.cloud_entry.pop("speed_sha256", None)
    obs_p = f.root / f"bench/results/runs/cloud/{f.cloud_slug}/observations.json"
    obs_p.write_text('{"note": "obs"}\n', encoding="utf-8")
    f.cloud_entry["observations_sha256"] = "0" * 64
    f.write_registries(refresh_cloud_shas=False)

def _mut_cloud_tuning_obs_symlink(f: FixtureEnv):
    f.cloud_entry["status"] = "tuning"
    f.cloud_entry.pop("speed_sha256", None)
    target = f.root / "bench/results/cloud_v1.json"
    obs_p = f.root / f"bench/results/runs/cloud/{f.cloud_slug}/observations.json"
    if obs_p.exists() or obs_p.is_symlink():
        obs_p.unlink()
    os.symlink(target, obs_p)
    f.cloud_entry["observations_sha256"] = _sha256_bytes(target.read_bytes())
    f.write_registries(refresh_cloud_shas=False)

def _mut_url_rfc1918(f: FixtureEnv):
    f.speed_none_art["url"] = "http://192.168.1.50:18080"
    f.sync_all()

def _mut_url_public(f: FixtureEnv):
    f.speed_none_art["url"] = "https://example.com"
    f.sync_all()

def _inject_text_once(path: Path, old: str, new: str) -> str:
    txt = path.read_text(encoding="utf-8")
    assert old in txt, f"Pattern {old!r} not found in {path}"
    raw = txt.replace(old, new, 1).encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)

def _mut_strict_json_v1_dup(f: FixtureEnv):
    _inject_text_once(f.root / "bench/results/v1.json", '"version": 1,', '"version": 2, "version": 1,')

def _mut_strict_json_cloud_v1_dup(f: FixtureEnv):
    _inject_text_once(f.root / "bench/results/cloud_v1.json", '"version": 1,', '"version": 2, "version": 1,')

def _mut_strict_json_manifest_v15_dup(f: FixtureEnv):
    mp = f.root / "bench/results/quality_v1_5_protocol.json"
    sha = _inject_text_once(mp, '"version":', '"version": "fake", "version":')
    validate.V15_MANIFEST_SHAS["none"] = sha
    f.eval_none_art["protocol_sha256"] = sha
    f.eval_none_art["index_v1"]["protocol_sha256"] = sha
    f.deep_eval_art["protocol_sha256"] = sha
    f.deep_eval_art["index_v1"]["protocol_sha256"] = sha
    f.sync_all()

def _mut_strict_json_manifest_cloud_nan(f: FixtureEnv):
    mp = f.root / "bench/results/quality_v1_protocol.json"
    _inject_text_once(mp, '"temperature": 0.0', '"temperature": NaN')

def _mut_strict_json_local_speed_1e309(f: FixtureEnv):
    sha = _inject_text_once(f.root / f.speed_none_rel, '"prefill_ms": 20.0', '"prefill_ms": 1e309')
    f.v1["speed"]["muse1"]["source"]["sha256"] = sha
    f.write_registries()

def _mut_strict_json_local_eval_inf(f: FixtureEnv):
    sha = _inject_text_once(f.root / f.eval_none_rel, '"mean_ms": 1000.0', '"mean_ms": Infinity')
    f.v1["quality"]["muse1"]["source"]["sha256"] = sha
    f.write_registries()

def _mut_strict_json_stage1_nan(f: FixtureEnv):
    sha = _inject_text_once(f.root / f.stage1_rel, '"avg_draft_ms": 3.0', '"avg_draft_ms": NaN')
    f.eval_none_art["stage1"]["sha256"] = sha
    f.eval_med_art["stage1"]["sha256"] = sha
    ev_none_sha = f._write_json(f.eval_none_rel, f.eval_none_art)
    ev_med_sha = f._write_json(f.eval_med_rel, f.eval_med_art)
    f.v1["quality"]["muse1"]["source"]["sha256"] = ev_none_sha
    f.v1["variants"]["muse1-medium"]["quality"]["source"]["sha256"] = ev_med_sha
    f.write_registries()

def _mut_strict_json_stage4_dup(f: FixtureEnv):
    sha = _inject_text_once(f.root / f.stage4_rel, '"version": 1,', '"version": 2, "version": 1,')
    f.v1["concurrency_sweep"]["muse1"]["sha256"] = sha
    f.write_registries()

def _mut_strict_json_cloud_eval_nan(f: FixtureEnv):
    p = f.root / f"bench/results/runs/cloud/{f.cloud_slug}/eval.json"
    sha = _inject_text_once(p, '"mean_ms": 1000.0', '"mean_ms": NaN')
    f.cloud_entry["eval_sha256"] = sha
    f.write_registries(refresh_cloud_shas=False)

def _mut_strict_json_cloud_speed_neg_inf(f: FixtureEnv):
    p = f.root / f"bench/results/runs/cloud/{f.cloud_slug}/speed.json"
    sha = _inject_text_once(p, '"total_ms": 2200.0', '"total_ms": -Infinity')
    f.cloud_entry["speed_sha256"] = sha
    f.write_registries(refresh_cloud_shas=False)

def _mut_strict_json_cloud_obs_dup(f: FixtureEnv):
    f.cloud_entry["status"] = "tuning"
    f.cloud_entry.pop("speed_sha256", None)
    obs_p = f.root / f"bench/results/runs/cloud/{f.cloud_slug}/observations.json"
    raw = b'{"note": "first", "note": "second"}\n'
    obs_p.write_bytes(raw)
    f.cloud_entry["observations_sha256"] = _sha256_bytes(raw)
    f.write_registries(refresh_cloud_shas=False)

def _mut_schema_unknown_key_eval(f: FixtureEnv):
    f.eval_none_art["raw_prompts"] = ["secret"]
    f.sync_all()

def _mut_schema_unknown_key_speed(f: FixtureEnv):
    f.speed_none_art["preview"] = "secret"
    f.sync_all()

def _mut_schema_unknown_key_stage1(f: FixtureEnv):
    f.stage1_art["extra"] = 1
    f.sync_all()

def _mut_schema_unknown_key_stage4(f: FixtureEnv):
    f.stage4_art["extra"] = 1
    f.sync_all()

def _mut_schema_obj_under_number(f: FixtureEnv):
    f.stage1_art["avg_tok_per_round"] = {"leaked": "object"}
    f.sync_all()

def _mut_schema_obj_under_int(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["levels"]["2"]["repeats"][0]["requests"][0]["slot"] = {"x": 1}
    f.sync_all()

def _mut_schema_bool_under_number(f: FixtureEnv):
    f.speed_none_art["concurrency"]["1"]["avg_acc"] = True
    f.sync_all()

def _mut_schema_str_under_bool(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["levels"]["2"]["rechecked"] = "yes"
    f.sync_all()

def _mut_schema_overlong_short_text(f: FixtureEnv):
    f.eval_none_art["label"] = "x" * (validate.MAX_SHORT_TEXT + 1)
    f.sync_all()

def _mut_schema_non_object_container(f: FixtureEnv):
    f.eval_none_art["solve_time"] = []
    f.sync_all()


VALIDATE_CLAIM_CASES: list[tuple[str, list[tuple[str, object, str]]]] = [
    # Row 1
    (
        "top-level keys and exact integer `version == 1`",
        [
            ("extra top-level key", _mut_v1_extra_top_key, r"Unexpected top-level keys"),
            ("version != 1", _mut_v1_bad_version, r"version: must be 1, got 2"),
            ("version == True", _mut_v1_version_bool, r"version: must be exact int, got bool"),
            ("version == 1.0", _mut_v1_version_float, r"version: must be exact int, got float"),
        ],
    ),
    (
        "fixed local profile keys (`muse1`, `muse2`, `muse4`, `deep4-switch`, `deep4-ring`) and `(model, sparks, topology)` match (exact integer `sparks`)",
        [
            ("unknown status profile", _mut_unknown_status_profile, r"status must define every profile"),
            ("missing speed profile", _mut_missing_speed_profile, r"speed must cover every profile"),
            ("unknown quality profile", _mut_unknown_quality_profile, r"quality contains unknown profile"),
            ("speed wrong model", _mut_speed_wrong_model, r"speed\.muse1: hardware/model mismatch"),
            ("speed wrong sparks", _mut_speed_wrong_sparks, r"speed\.muse1: hardware/model mismatch"),
            ("speed sparks == True", _mut_speed_sparks_bool, r"speed\.muse1: hardware/model mismatch"),
            ("speed sparks == 1.0", _mut_speed_sparks_float, r"speed\.muse1: hardware/model mismatch"),
            ("speed wrong topology", _mut_speed_wrong_topology, r"speed\.muse1: hardware/model mismatch"),
            ("quality wrong sparks", _mut_quality_wrong_hw, r"quality\.muse1: hardware/model mismatch"),
        ],
    ),
    (
        "`status` enum (`ready`, `tuning`, `planned`)",
        [
            ("invalid profile status", _mut_status_bad_profile, r"status\.deep4-ring: invalid status"),
            ("invalid variant status", _mut_status_bad_variant, r"variants\.muse1-medium: invalid status"),
        ],
    ),
    (
        "valid `references` (`model_card`, optional `drafter_card`) and existing `harness` paths",
        [
            ("non-https model_card", _mut_ref_bad_model_card, r"references\.muse\.model_card invalid"),
            ("non-https drafter_card", _mut_ref_bad_drafter_card, r"references\.muse\.drafter_card invalid"),
            ("missing harness.speed", _mut_ref_missing_speed_harness, r"references\.muse\.harness\.speed missing file"),
            ("missing harness.quality", _mut_ref_missing_quality_harness, r"references\.muse\.harness\.quality missing file"),
        ],
    ),
    (
        "model-allowed `reasoning_effort` and unique `(profile, reasoning_effort)` variants",
        [
            ("disallowed effort for muse", _mut_disallowed_muse_effort, r"reasoning_effort 'enabled' is not supported by muse"),
            ("disallowed effort for deep", _mut_disallowed_deep_effort, r"reasoning_effort 'medium' is not supported by deep"),
            ("duplicate (profile, reasoning_effort)", _mut_duplicate_variant_pe, r"duplicate \(profile, reasoning_effort\)"),
        ],
    ),
    (
        "identical non-zero 40-char `engine_revision` across `v1.json` sources and all stage artifacts",
        [
            ("all-zero source.revision", _mut_zero_source_rev, r"non-zero 40-char git SHA"),
            ("short source.revision", _mut_short_source_rev, r"non-zero 40-char git SHA"),
            ("speed vs quality revision mismatch", _mut_speed_quality_rev_mismatch, r"speed and quality revisions must match"),
            ("eval.json engine_revision mismatch", _mut_eval_art_rev_mismatch, r"artifact mismatch engine_revision"),
            ("speed.json engine_revision mismatch", _mut_speed_art_rev_mismatch, r"artifact mismatch engine_revision"),
            ("context_sweep engine_revision mismatch", _mut_cs_art_rev_mismatch, r"artifact mismatch engine_revision"),
            ("stage1.json engine_revision mismatch", _mut_stage1_rev_mismatch, r"stage1: artifact mismatch engine_revision"),
            ("concurrency_sweep.json engine_revision mismatch", _mut_stage4_rev_mismatch, r"concurrency_sweep\.muse1: artifact mismatch engine_revision"),
        ],
    ),
    (
        "exact `model` and `topology` across Stages 1–4, and matching `mode_setup` on Stage 1, Stage 2, and Stage 3 workloads and `context_sweep`",
        [
            ("stage1.json wrong model", _mut_stage1_wrong_model, r"stage1: artifact mismatch model"),
            ("stage1.json wrong topology", _mut_stage1_wrong_topology, r"stage1: artifact mismatch topology"),
            ("stage1.json wrong mode", _mut_stage1_wrong_mode, r"stage1: artifact mismatch mode"),
            ("eval.json wrong model", _mut_eval_model_mismatch, r"artifact mismatch model"),
            ("eval.json wrong topology", _mut_eval_topology_mismatch, r"artifact mismatch topology"),
            ("eval.json wrong mode", _mut_eval_mode_mismatch, r"artifact mismatch mode"),
            ("speed.json wrong model", _mut_speed_model_mismatch, r"artifact mismatch model"),
            ("speed.json wrong topology", _mut_speed_topology_mismatch, r"artifact mismatch topology"),
            ("speed.json workload wrong mode", _mut_speed_mode_mismatch, r"artifact mismatch mode"),
            ("context_sweep wrong mode", _mut_cs_mode_mismatch, r"speed\.muse1: artifact mismatch mode"),
            ("concurrency_sweep.json wrong model", _mut_stage4_model_mismatch, r"concurrency_sweep\.muse1: artifact mismatch model"),
            ("concurrency_sweep.json wrong topology", _mut_stage4_topology_mismatch, r"concurrency_sweep\.muse1: artifact mismatch topology"),
        ],
    ),
    (
        "non-symlink in-repo artifacts with matching SHA-256",
        [
            ("symlink artifact", _mut_artifact_symlink, r"must not traverse symlink"),
            ("repo-escaping path", _mut_artifact_escape, r"bad artifact path"),
            ("SHA-256 mismatch", _mut_artifact_sha_mismatch, r"artifact sha256 mismatch"),
        ],
    ),
    (
        "required valid calendar UTC `measured_at` on new ready `speed`/`quality` sources (and Stage 4 / cloud)",
        [
            ("missing speed.source.measured_at", _mut_missing_speed_measured_at, r"requires source\.measured_at"),
            ("missing quality.source.measured_at", _mut_missing_quality_measured_at, r"requires source\.measured_at"),
            ("non-UTC speed.source.measured_at", _mut_non_utc_measured_at, r"measured_at must be valid ISO-8601 UTC"),
            ("impossible calendar date on speed.source.measured_at (2026-02-31)", _mut_invalid_calendar_speed_measured_at, r"measured_at must be valid ISO-8601 UTC"),
            ("impossible calendar date on quality.source.measured_at (2026-02-31)", _mut_invalid_calendar_quality_measured_at, r"measured_at must be valid ISO-8601 UTC"),
            ("invalid Stage 4 measured_at", _mut_stage4_bad_measured_at, r"concurrency_sweep\.muse1: invalid measured_at"),
            ("impossible calendar date on Stage 4 measured_at (2026-02-31)", _mut_invalid_calendar_stage4_measured_at, r"concurrency_sweep\.muse1: invalid measured_at"),
            ("invalid cloud measured_at", _mut_cloud_bad_measured_at, r"cloud\.test-cloud-none: invalid measured_at"),
            ("impossible calendar date on cloud measured_at (2026-02-31)", _mut_invalid_calendar_cloud_measured_at, r"cloud\.test-cloud-none: invalid measured_at"),
        ],
    ),
    (
        "`index_v1.weights_revision` (non-zero 40-char) and non-empty `quantization`",
        [
            ("all-zero weights_revision", _mut_weights_rev_zero, r"index_v1\.weights_revision invalid"),
            ("short weights_revision", _mut_weights_rev_short, r"index_v1\.weights_revision invalid"),
            ("empty quantization", _mut_quantization_empty, r"index_v1\.quantization invalid"),
        ],
    ),
    (
        "matching positive `max_seq` in `speed.json` and `context_sweep` `>= largest prompt + whole budget + 32` (one 32-token reserve for Muse 32 and DeepSeek 16)",
        [
            ("speed.json max_seq <= 0", _mut_max_seq_speed_nonpositive, r"speed\.max_seq: must be positive int"),
            ("context_sweep max_seq <= 0", _mut_max_seq_cs_nonpositive, r"context_sweep\.max_seq: must be positive int"),
            ("context_sweep max_seq != speed", _mut_max_seq_mismatch_cs, r"speed\.context_sweep: artifact mismatch max_seq"),
            ("effort=none max_seq below +32 reserve", _mut_max_seq_none_below_reserve, r"must be >= largest prompt .* \+ reserve \(32\)"),
            ("Thinking On max_seq below +32 reserve", _mut_max_seq_think_below_reserve, r"must be >= largest prompt .* \+ reserve \(32\)"),
        ],
    ),
    # Row 2
    (
        "`eval.json` references non-symlink `stage1.json` (`artifact` + `sha256`)",
        [
            ("missing stage1 reference", _mut_stage1_missing_ref, r"missing required keys \['stage1'\]"),
            ("symlink stage1.json", _mut_stage1_symlink, r"must not traverse symlink"),
            ("stage1.sha256 mismatch", _mut_stage1_sha_mismatch, r"stage1 artifact sha256 mismatch"),
        ],
    ),
    (
        "`stage1.json` matching `model`, `topology`, `mode_setup`, and `engine_revision`",
        [
            ("wrong model", _mut_stage1_wrong_model, r"stage1: artifact mismatch model"),
            ("wrong topology", _mut_stage1_wrong_topology, r"stage1: artifact mismatch topology"),
            ("wrong mode", _mut_stage1_wrong_mode, r"stage1: artifact mismatch mode"),
            ("wrong engine_revision", _mut_stage1_rev_mismatch, r"stage1: artifact mismatch engine_revision"),
        ],
    ),
    (
        '`stage1.json` `reasoning_effort == "none"`, `temperature == 0`, `parity_tokens == 64`, `parity_matched == 5`, `parity_total == 5`, and `exact_match_ar == true`',
        [
            ("reasoning_effort != none", _mut_stage1_wrong_effort, r"stage1 artifact reasoning_effort must be 'none'"),
            ("temperature != 0", _mut_stage1_wrong_temp, r"stage1 artifact requires temperature=0"),
            ("parity_tokens != 64", _mut_stage1_wrong_parity_tokens, r"stage1 artifact requires parity_tokens=64"),
            ("parity_matched != 5", _mut_stage1_wrong_parity_matched, r"stage1: artifact mismatch parity_matched"),
            ("parity_total != 5", _mut_stage1_wrong_parity_total, r"stage1: artifact mismatch parity_total"),
            ("exact_match_ar == false", _mut_stage1_exact_match_false, r"stage1: artifact mismatch exact_match_ar"),
        ],
    ),
    (
        "`gsm8k_total == 40` and `humaneval_total == 20` with matching counts across `stage1.json`, `eval.json`, `v1.json`, and ready entries sharing `(profile, engine_revision)`",
        [
            ("stage1 gsm8k_total != 40", _mut_stage1_gsm8k_total, r"stage1: artifact mismatch gsm8k_total"),
            ("stage1 humaneval_total != 20", _mut_stage1_humaneval_total, r"stage1: artifact mismatch humaneval_total"),
            ("stage1 gsm8k_correct != eval.json", _mut_stage1_gsm8k_disagrees_eval, r"stage1: artifact mismatch gsm8k_correct"),
            ("stage1 humaneval_pass != eval.json", _mut_stage1_humaneval_disagrees_eval, r"stage1: artifact mismatch humaneval_pass"),
            ("v1.json gsm8k != eval.json", _mut_v1_gsm8k_disagrees_eval, r"artifact mismatch scores"),
            ("variant conflicts with profile sharing (profile, rev)", _mut_variant_stage1_conflicts_profile, r"Stage 1 scores .* conflict with existing ready run"),
        ],
    ),
    (
        "`stage1.json` positive `total_completion_tokens`, `total_decode_s`, and `sustained_tok_per_sec` cross-check",
        [
            ("total_completion_tokens <= 0", _mut_stage1_tokens_nonpos, r"stage1\.total_completion_tokens: must be positive int"),
            ("total_decode_s <= 0", _mut_stage1_decode_s_nonpos, r"stage1\.total_decode_s: must be finite > 0"),
            ("sustained_tok_per_sec <= 0", _mut_stage1_rate_nonpos, r"stage1\.sustained_tok_per_sec: must be finite > 0"),
            ("sustained_tok_per_sec disagrees with ratio", _mut_stage1_rate_disagrees, r"sustained_tok_per_sec disagrees"),
        ],
    ),
    # Row 3
    (
        "the eight manifests for each local revision (`quality_v1_5` and `quality_v1_6`) verified against their pinned digests on every `validate.py` run, and `protocol_sha256` in `v1.json` `index_v1` and `eval.json` matches a pinned local manifest for the entry's `reasoning_effort`",
        [
            ("unused on-disk quality_v1_6 manifest drifted", _mut_v16_unused_manifest_drifted, r"manifest SHA-256 drifted"),
            ("unsupported local protocol SHA-256", _mut_proto_non_v15, r"protocol_sha256 must match quality_v1_5 or quality_v1_6"),
            ("wrong-effort v1.5 protocol_sha256", _mut_proto_wrong_effort_v15, r"protocol_sha256 must match quality_v1_5 or quality_v1_6"),
            ("eval.json vs index_v1 protocol_sha256 mismatch", _mut_proto_eval_vs_index_mismatch, r"artifact mismatch protocol_sha256"),
            ("on-disk quality_v1_5 manifest drifted", _mut_v15_manifest_drifted, r"manifest SHA-256 drifted"),
        ],
    ),
    (
        "matching `reasoning_effort` in `eval.json`",
        [
            ("variant eval.json effort mismatch", _mut_eval_effort_mismatch_variant, r"quality: artifact mismatch reasoning_effort"),
            ("profile eval.json effort mismatch", _mut_eval_effort_mismatch_profile, r"quality\.muse1: artifact mismatch reasoning_effort"),
        ],
    ),
    (
        "all 4 FIRE pillars (`mmlu_pro`, `gpqa`, `livecodebench`, `ifeval`) have denominator `60` and match `eval.json`",
        [
            ("mmlu_pro denom != 60", _mut_fire_denom("mmlu_pro"), r"missing 60-item FIRE suite mmlu_pro"),
            ("gpqa denom != 60", _mut_fire_denom("gpqa"), r"missing 60-item FIRE suite gpqa"),
            ("livecodebench denom != 60", _mut_fire_denom("livecodebench"), r"missing 60-item FIRE suite livecodebench"),
            ("ifeval denom != 60", _mut_fire_denom("ifeval"), r"missing 60-item FIRE suite ifeval"),
            ("v1.json score != eval.json", _mut_fire_v1_mismatch, r"artifact mismatch scores"),
        ],
    ),
    (
        "all 4 `task_ids_sha256` in `eval.json` match the manifest",
        [
            ("mmlu_pro task_ids_sha256", _mut_task_id("mmlu_pro"), r"task_ids_sha256 mismatch"),
            ("gpqa task_ids_sha256", _mut_task_id("gpqa"), r"task_ids_sha256 mismatch"),
            ("livecodebench task_ids_sha256", _mut_task_id("livecodebench"), r"task_ids_sha256 mismatch"),
            ("ifeval task_ids_sha256", _mut_task_id("ifeval"), r"task_ids_sha256 mismatch"),
        ],
    ),
    (
        "`reasoning_usage` (`240/240`, internal bounds, `nonzero == 0` for `none`, `max_tokens <= manifest limit`)",
        [
            ("requests != 240", _mut_ru_requests_239, r"reasoning_usage\.requests: must be 240"),
            ("reported != 240", _mut_ru_reported_239, r"reasoning_usage\.reported: must be 240"),
            ("max_tokens > total_tokens", _mut_ru_bounds_max_gt_total, r"inconsistent reasoning_usage bounds"),
            ("total_tokens > nonzero * max_tokens", _mut_ru_impossible_total, r"impossible reasoning_usage totals"),
            ("nonzero > 0 on effort=none", _mut_ru_nonzero_on_none, r"effort=none observed reasoning"),
            ("max_tokens > manifest limit", _mut_ru_exceeds_manifest_limit, r"reasoning_usage\.max_tokens .* exceeds manifest limit"),
        ],
    ),
    (
        "`token_usage` (`240/240`, input/output/combined bounds against manifest limit)",
        [
            ("reported != 240", _mut_tu_reported_239, r"token_usage must report all 240 items"),
            ("inconsistent input bounds", _mut_tu_input_bounds, r"inconsistent token_usage input bounds"),
            ("output_tokens < total_passed", _mut_tu_output_lt_passed, r"cannot be less than passed answers"),
            ("combined output+reasoning > limit", _mut_tu_combined_exceeds_limit, r"combined output\+reasoning tokens .* exceeds manifest limit"),
        ],
    ),
    (
        "`truncated_count` (`4` suites in `0..60`)",
        [
            ("missing suite key", _mut_tc_missing_suite, r"truncated_count: missing required keys \['gpqa'\]"),
            ("count > 60", _mut_tc_gt_60, r"invalid truncated_count\.gpqa"),
            ("negative count", _mut_tc_negative, r"invalid truncated_count\.gpqa"),
        ],
    ),
    (
        "`solve_time` (`http_submit_to_body`, `240/240`, `by_suite_mean_ms` average matches `mean_ms`, `mean_ms == total_ms / 240`, `0 < median_ms <= p90_ms <= total_ms`)",
        [
            ("wrong clock", _mut_st_wrong_clock, r"invalid solve_time\.clock"),
            ("reported != 240", _mut_st_reported_239, r"solve_time\.reported must be 240"),
            ("total_ms/240 != mean_ms", _mut_st_mean_mismatch, r"solve_time total_ms/240 != mean_ms"),
            ("suite mean average != mean_ms", _mut_st_suite_avg_mismatch, r"solve_time suite mean average != mean_ms"),
            ("median_ms > p90_ms", _mut_st_median_gt_p90, r"median_ms cannot exceed p90_ms"),
            ("p90_ms > total_ms", _mut_st_p90_gt_total, r"p90_ms cannot exceed total_ms"),
        ],
    ),
    # Row 4
    (
        'exact 5 workloads, 4 prefill sizes (`512/1024/2048/4096`), `prefix_cache`, baseline `concurrency` (`{"1", "4"} <= keys`), and `v1.json` summary match',
        [
            ("missing workload", _mut_missing_workload, r"incomplete workloads"),
            ("missing prefill size", _mut_missing_prefill_size, r"incomplete prefill"),
            ("missing concurrency level 4", _mut_missing_conc_4, r"missing concurrency levels"),
            ("v1.json summary disagrees with artifact", _mut_v1_speed_summary_mismatch, r"artifact mismatch prefix_ms"),
        ],
    ),
    (
        "`reasoning_effort` and `max_reasoning_tokens` (`1..16384` Thinking On, forbidden for `none`, matching `context_sweep`)",
        [
            ("speed reasoning_effort mismatch", _mut_speed_effort_mismatch, r"speed: artifact mismatch reasoning_effort"),
            ("speed max_reasoning_tokens set for none", _mut_speed_mrt_on_none, r"must not set max_reasoning_tokens when effort='none'"),
            ("speed max_reasoning_tokens out of 1..16384", _mut_speed_mrt_out_of_range, r"requires max_reasoning_tokens in 1\.\.16384"),
            ("context_sweep max_reasoning_tokens != speed", _mut_cs_mrt_mismatch_speed, r"speed\.context_sweep: artifact mismatch max_reasoning_tokens"),
            ("context_sweep max_reasoning_tokens set for none", _mut_cs_mrt_on_none, r"context_sweep must not set max_reasoning_tokens"),
        ],
    ),
    (
        'workload tokens/reasoning/`finish_reason` and cut or short-answer evidence (`256` & `rt == 0` for `none`, or `80..16384` visible for completed Thinking On trials)',
        [
            ("none completion_tokens != 256", _mut_wl_none_ct_255, r"completion_tokens must be 256"),
            ("none reasoning_tokens != 0", _mut_wl_none_rt_nonzero, r"effort=none requires reasoning_tokens=0"),
            ("none invalid finish_reason", _mut_wl_none_bad_fr, r"invalid finish_reason"),
            ("Thinking On mislabeled cut", _mut_wl_think_fr_length, r"cut disagrees with finish_reason or token budget"),
            ("Thinking On ct + rt > 256 + mrt", _mut_wl_think_over_budget, r"generated_tokens must reconcile"),
        ],
    ),
    (
        "workload `timings` reconciliation (`prompt_tokens`, `completion_tokens` exact `== completion_tokens + reasoning_tokens` for `ds1214-...` and `<=` for `tp<N>-...`, `cached_prefix_tokens`), `decode_tps` formula, and `avg_decode_tps` (null when a workload was cut or short)",
        [
            ("timings.prompt_tokens disagrees", _mut_wl_timings_pt_mismatch, r"timings\.prompt_tokens missing or disagrees"),
            ("timings.completion_tokens < completion+reasoning", _mut_wl_timings_ct_mismatch, r"timings\.completion_tokens .* disagrees"),
            ("DeepSeek timings.completion_tokens > completion+reasoning", lambda f: (f.deep_speed_art["workloads"]["code_python"]["timings"].__setitem__("completion_tokens", 258), f.sync_all()), r"timings\.completion_tokens \(258\) must equal completion_tokens \+ reasoning_tokens \(256\)"),
            ("timings.completion_tokens > cap (none)", _mut_wl_timings_ct_exceeds_cap_none, r"timings\.completion_tokens .* disagrees"),
            ("timings.completion_tokens > cap (thinking)", _mut_wl_timings_ct_exceeds_cap_think, r"timings\.completion_tokens .* disagrees"),
            ("timings.cached_prefix_tokens invalid", _mut_wl_timings_cached_bad, r"invalid timings\.cached_prefix_tokens"),
            ("decode_tps formula disagrees", _mut_wl_decode_tps_mismatch, r"decode_tps .* disagrees with elapsed time"),
            ("avg_decode_tps disagrees", _mut_wl_avg_decode_tps_mismatch, r"avg_decode_tps .* disagrees with workload mean"),
            ("cut workload cannot have a mean", _mut_wl_think_cut_mean, r"avg_decode_tps must be null"),
        ],
    ),
    (
        "prefill `prompt_tokens` calibration band (`target - 64 .. target + 256`), `cached_prefix_tokens` (`0`, with `68` also allowed on Muse for Thinking Off and version 2), `completion_tokens`/`finish_reason` bounds, `ttft_ms >= prefill_ms`, and `prefill_tps = 1000 * (prompt_tokens - cached_prefix_tokens) / prefill_ms`",
        [
            ("prefill prompt_tokens below target - 64", _mut_pf_pt_below_band, r"prefill\.512\.tokens out of calibrated range"),
            ("prefill prompt_tokens above target + 256", _mut_pf_pt_above_band, r"prefill\.512\.tokens out of calibrated range"),
            ("prefill cached_prefix_tokens missing", _mut_pf_cached_missing, r"prefill\.512: missing required keys \['cached_prefix_tokens'\]"),
            ("prefill cached_prefix_tokens invalid on Muse", _mut_pf_cached_bad_muse, r"cached_prefix_tokens must be 0 or 68"),
            ("prefill cached_prefix_tokens=68 on DeepSeek", _mut_pf_cached_68_on_deep, r"cached_prefix_tokens must be 0"),
            ("prefill completion_tokens > budget", _mut_pf_ct_exceeds_budget, r"completion_tokens .* exceeds budget"),
            ("prefill invalid finish_reason", _mut_pf_bad_fr, r"invalid finish_reason"),
            ("ttft_ms < prefill_ms", _mut_pf_ttft_lt_prefill, r"ttft_ms .* cannot be less than prefill_ms"),
            ("prefill_tps disagrees", _mut_pf_tps_mismatch, r"prefill_tps disagrees"),
            ("old prompt_tokens/prefill_ms formula refused on new entry", _mut_pf_old_formula_refused, r"prefill_tps disagrees with \(prompt_tokens - cached_prefix_tokens\)/prefill_ms"),
        ],
    ),
    (
        "`prefix_cache` per-turn tokens/reasoning/`finish_reason`, `turn2_prompt_tokens > turn1_prompt_tokens`, `turn2_cached_tokens`, and `speedup_x`",
        [
            ("none turn1_completion_tokens > 32", _mut_pc_none_ct_gt_32, r"turn1_completion_tokens .* exceeds 32"),
            ("none turn2_reasoning_tokens != 0", _mut_pc_none_rt_nonzero, r"turn2_reasoning_tokens must be present and 0"),
            ("none turn1_finish_reason invalid", _mut_pc_none_bad_fr, r"turn1_finish_reason: invalid"),
            ("Thinking On mislabeled prefix cut", _mut_pc_think_fr_length, r"cut disagrees with finish_reason or token budget"),
            ("Thinking On turn1 ct+rt > 32+mrt", _mut_pc_think_over_budget, r"generated_tokens must reconcile"),
            ("turn2_prompt_tokens <= turn1_prompt_tokens", _mut_pc_t2_le_t1, r"turn2_prompt_tokens must exceed turn1"),
            ("turn2_cached_tokens >= turn2_prompt_tokens", _mut_pc_t2_cached_oob, r"invalid turn2_cached_tokens"),
            ("speedup_x disagrees", _mut_pc_speedup_mismatch, r"speedup_x disagrees"),
        ],
    ),
    (
        "baseline `concurrency` `conc_tokens == 128`, `users`, `total_tokens` cap, `avg_ttft_ms <= wall_s`, and `agg_tps` formula",
        [
            ("missing conc_tokens", _mut_conc_tokens_missing, r"missing required keys \['conc_tokens'\]"),
            ("diagnostic conc_tokens=64 refused for publication", _mut_conc_tokens_not_128, r"artifact requires conc_tokens=128"),
            ("users != concurrency level", _mut_conc_users_mismatch, r"users must match level"),
            ("total_tokens exceeds cap", _mut_conc_total_tokens_gt_cap, r"total_tokens .* outside"),
            ("avg_ttft_ms > wall_s", _mut_conc_ttft_gt_wall, r"avg_ttft_ms .* exceeds wall_s"),
            ("agg_tps disagrees with total_tokens/wall_s", _mut_conc_agg_tps_mismatch, r"agg_tps disagrees"),
        ],
    ),
    (
        "`context_sweep` `1024/8192/32768` x `3` fresh + `3` followup (`18` trials), unique `prompt_id`, and `output_budget == 256`",
        [
            ("missing size 32768", _mut_cs_missing_size, r"context_sweep must contain 1024, 8192, 32768"),
            ("only 2 fresh trials", _mut_cs_only_2_fresh, r"fresh: expected 3 trials"),
            ("only 2 followup trials", _mut_cs_only_2_followup, r"followup: expected 3 trials"),
            ("duplicate prompt_id", _mut_cs_dup_pid, r"missing or duplicate prompt_id"),
            ("output_budget != 256", _mut_cs_bad_budget, r"context_sweep\.output_budget: must be 256"),
        ],
    ),
    (
        "`context_sweep` fresh `prompt_tokens` (`+/- 32`) and `cached_prefix_tokens` (`0`, with `68` also allowed on Muse for Thinking Off and version 2)",
        [
            ("fresh prompt_tokens outside +/- 32", _mut_cs_fresh_pt_oob, r"fresh prompt_tokens 900 outside 1024\+/-32"),
            ("Muse fresh cached_prefix_tokens not 0/68", _mut_cs_fresh_cached_muse_bad, r"fresh cached_prefix_tokens must be 0 or 68"),
            ("DeepSeek fresh cached_prefix_tokens == 68", _mut_cs_fresh_cached_deep_68, r"fresh cached_prefix_tokens must be 0"),
        ],
    ),
    (
        "`context_sweep` follow-up prompt/cache rules (`followup prompt_tokens > fresh prompt_tokens`, `0 <= cached_prefix_tokens < followup prompt_tokens`, `cached_prefix_tokens <= fresh prompt_tokens + completion_tokens + reasoning_tokens + 8`)",
        [
            ("followup prompt_tokens <= fresh prompt_tokens", _mut_cs_fu_pt_le_fresh, r"followup prompt_tokens .* must exceed fresh prompt_tokens"),
            ("followup cached_prefix_tokens >= prompt_tokens", _mut_cs_fu_ct_ge_pt, r"invalid cached_prefix_tokens"),
            ("followup cached_prefix_tokens < 0", _mut_cs_fu_ct_neg, r"invalid cached_prefix_tokens"),
            ("Muse Off followup cache exceeds earlier conversation", _mut_cs_fu_ct_gt_earlier_muse_off, r"exceeds earlier conversation"),
            ("Muse Thinking On followup cache exceeds earlier conversation", _mut_cs_fu_ct_gt_earlier_muse_think, r"exceeds earlier conversation"),
            ("DeepSeek followup cache exceeds earlier conversation", _mut_cs_fu_ct_gt_earlier_deep, r"exceeds earlier conversation"),
        ],
    ),
    (
        "`context_sweep` per-trial token/reasoning/`finish_reason` rules and `decode_tps` formula",
        [
            ("none completion_tokens != 256", _mut_cs_trial_none_ct_255, r"completion_tokens must be 256"),
            ("none reasoning_tokens != 0", _mut_cs_trial_none_rt_nonzero, r"effort=none requires reasoning_tokens=0"),
            ("none invalid finish_reason", _mut_cs_trial_none_bad_fr, r"invalid finish_reason"),
            ("Thinking On mislabeled context cut", _mut_cs_trial_think_fr_length, r"cut disagrees with finish_reason or token budget"),
            ("Thinking On ct + rt > 256 + mrt", _mut_cs_trial_think_over_budget, r"generated_tokens must reconcile"),
            ("decode_tps formula mismatch", _mut_cs_trial_decode_tps_mismatch, r"decode_tps .* disagrees with elapsed time"),
        ],
    ),
    (
        "sampled Stage 3 version, manifest decoding, exact per-trial seeds and non-negative `held_seconds` on both artifacts",
        [
            ("old speed digest cannot substitute for sampled evidence", _mut_sampled_legacy_digest, r"missing required keys .*speed_protocol_version"),
            ("unpublished speed cannot use v2", _mut_sampled_wrong_version, r"speed_protocol_version: must be 3"),
            ("context version cannot differ from speed", _mut_sampled_mixed_version, r"context_sweep.speed_protocol_version: must be 3"),
            ("v3 refuses a warm workload", _mut_sampled_warm_workload, r"workloads\.code_rust: cold timings.cached_prefix_tokens"),
            ("v3 refuses a warm first turn", _mut_sampled_warm_turn1, r"prefix_cache: cold turn1_cached_tokens"),
            ("v3 requires the context preflight receipt", _mut_sampled_missing_context_receipt, r"context_sweep\.cache_salt_check: require"),
            ("v3 requires the same-salt hit below the prompt length in every round", _mut_sampled_full_cache_receipt, r"speed\.cache_salt_check: round 3 requires"),
            ("v3 requires exactly three preflight rounds", _mut_sampled_extra_cache_round, r"speed\.cache_salt_check: require exactly 3 rounds"),
            ("v3 refuses a warm concurrency slot", _mut_sampled_warm_concurrency, r"concurrency\.4\.trials\[2\]: cold cached_prefix_tokens"),
            ("wrong temperature", _mut_sampled_wrong_temperature, r"decoding must match the pinned quality manifest"),
            ("wrong context top_p", _mut_sampled_wrong_top_p, r"context_sweep: decoding must match the pinned quality manifest"),
            ("wrong workload seed", _mut_sampled_wrong_seed, r"seed: must be 101"),
            ("missing follow-up seed", _mut_sampled_missing_seed, r"missing required keys \['seed'\]"),
            ("negative hold duration", _mut_sampled_negative_hold, r"held_seconds: must be non-negative"),
            ("missing dashboard windows", _mut_sampled_missing_avoid, r"missing required keys \['avoid'\]"),
            ("missing prefix timing stamp", _mut_sampled_missing_stamp, r"missing required keys \['turn2_end_utc_ms'\]"),
            ("request meets five-second edge of wrapped window", _mut_sampled_overlap, r"request touched an avoid window"),
            ("edited end stamp precedes start", _mut_sampled_reversed_stamp, r"invalid UTC request interval"),
            ("request too long outside any window", _mut_sampled_overlong_request, r"request exceeded longest_unit_s"),
            ("void stage cannot publish", _mut_sampled_void, r"context_sweep: VOID Stage 3 artifact"),
        ],
    ),
    # Row 5
    (
        'refuses `"concurrency_sweep"` in any variant (`planned: TASK-35`)',
        [
            ("variant includes concurrency_sweep", _mut_stage4_in_variant, r"concurrency_sweep is not supported for variants"),
        ],
    ),
    (
        'main-profile artifact SHA-256, non-symlink path, exact integer `version == 1`, matching `revision`, `setup`, `model`, `topology`, `reasoning_effort == "none"`, `output_budget == 256`, and positive `max_concurrent_slots`',
        [
            ("artifact SHA-256 mismatch", _mut_stage4_sha_mismatch, r"concurrency_sweep\.muse1: sha256 mismatch"),
            ("symlink artifact", _mut_stage4_symlink, r"must not traverse symlink"),
            ("artifact missing version", _mut_stage4_missing_version, r"missing required keys \['version'\]"),
            ("artifact version != 1", _mut_stage4_bad_version, r"concurrency_sweep\.muse1: artifact mismatch version"),
            ("meta.revision != speed revision", _mut_stage4_meta_rev_mismatch, r"revision must match speed revision"),
            ("artifact setup mismatch", _mut_stage4_setup_mismatch, r"concurrency_sweep\.muse1: artifact mismatch setup"),
            ("artifact model mismatch", _mut_stage4_model_mismatch, r"concurrency_sweep\.muse1: artifact mismatch model"),
            ("artifact topology mismatch", _mut_stage4_topology_mismatch, r"concurrency_sweep\.muse1: artifact mismatch topology"),
            ("artifact reasoning_effort != none", _mut_stage4_effort_mismatch, r"concurrency_sweep\.muse1: artifact mismatch reasoning_effort"),
            ("artifact output_budget != 256", _mut_stage4_budget_mismatch, r"output_budget: must be 256"),
            ("max_concurrent_slots <= 0", _mut_stage4_slots_nonpos, r"missing positive max_concurrent_slots"),
        ],
    ),
    (
        "sizes subset of `1024/8192/32768` and Level 1 `context_sweep_anchor` verified against registered Stage 3 speed artifact (labels, `engine_revision`, `output_budget`, and all 3 fresh trials via the Stage 3 fresh-trial validator regardless of profile status)",
        [
            ("invalid size 2048", _mut_stage4_invalid_size, r"invalid size 2048"),
            ("level 1 not context_sweep_anchor", _mut_stage4_bad_level1, r"level 1 must be context_sweep_anchor"),
            ("tuning profile anchor output_budget mismatch", _mut_stage4_tuning_anchor_budget_mismatch, r"concurrency_sweep\.muse1\.anchor: artifact mismatch output_budget"),
            ("tuning profile anchor fresh prompt_tokens oob", _mut_stage4_tuning_anchor_fresh_pt, r"concurrency_sweep\.muse1\.1024\.anchor\.fresh\[0\]: fresh prompt_tokens 900 outside 1024\+/-32"),
            ("tuning DeepSeek anchor fresh cached == 68", _mut_stage4_tuning_anchor_fresh_deep_cached_68, r"concurrency_sweep\.deep4-switch\.1024\.anchor\.fresh\[0\]: fresh cached_prefix_tokens must be 0"),
            ("tuning profile anchor fresh decode_tps mismatch", _mut_stage4_tuning_anchor_fresh_tps, r"concurrency_sweep\.muse1\.1024\.anchor\.fresh\[0\]: decode_tps .* disagrees with elapsed time"),
        ],
    ),
    (
        'valid `stop_reason` and `peak_confirmed` (`false` on `safety_limit`) with `1, 2, 4, 8` coverage unless `stop_reason == "capacity_exceeded"`',
        [
            ("invalid stop_reason", _mut_stage4_bad_stop_reason, r"invalid stop_reason"),
            ("missing peak_confirmed", _mut_stage4_missing_peak_confirmed, r"missing required keys \['peak_confirmed'\]"),
            ("safety_limit with peak_confirmed=true", _mut_stage4_safety_limit_peak_confirmed_true, r"safety_limit must have peak_confirmed=false"),
            ("decline missing level 8", _mut_stage4_decline_missing_8, r"decline sweep must cover at least 1, 2, 4, 8"),
        ],
    ),
    (
        '`stop_reason == "capacity_exceeded"` if and only if at least one confirmed `capacity_exceeded` doubling level (`2, 4, 8, ...`, `reason == "server_capacity"`, `confirmed == true`) is present (midpoint `capacity_exceeded` levels allowed with any `stop_reason`)',
        [
            ("capacity_exceeded with zero capacity_exceeded levels", _mut_stage4_cap_exceeded_zero_levels, r"requires at least one confirmed capacity_exceeded doubling level"),
            ("capacity_exceeded with only midpoint c=6 capacity_exceeded", _mut_stage4_cap_midpoint_only_with_cap_stop, r"requires at least one confirmed capacity_exceeded doubling level"),
            ("capacity_exceeded wrong reason", _mut_stage4_cap_bad_reason, r"must have reason=server_capacity and confirmed=true"),
            ("capacity_exceeded confirmed=false", _mut_stage4_cap_unconfirmed, r"must have reason=server_capacity and confirmed=true"),
            ("capacity_exceeded doubling level with stop_reason=decline", _mut_stage4_cap_level_with_decline, r"capacity_exceeded at doubling level requires stop_reason=capacity_exceeded \(got 'decline'\)"),
            ("capacity_exceeded doubling level with stop_reason=safety_limit", _mut_stage4_cap_level_with_safety_limit, r"capacity_exceeded at doubling level requires stop_reason=capacity_exceeded \(got 'safety_limit'\)"),
        ],
    ),
    (
        "`3` repeats x `c` slots with `ok == true`, non-empty `prompt_id`, `prompt_tokens` (`+/- 32`), `cached_prefix_tokens` (`0`, or `0`/`68` Muse), `reasoning_tokens == 0`, and `decode_tps` formula",
        [
            ("only 2 repeats", _mut_stage4_only_2_repeats, r"expected 3 repeats"),
            ("wrong slot count", _mut_stage4_wrong_slot_count, r"expected 2 slot requests"),
            ("slot ok == false", _mut_stage4_slot_ok_false, r"request must have ok=true"),
            ("slot empty prompt_id", _mut_stage4_slot_empty_pid, r"missing prompt_id"),
            ("slot prompt_tokens oob", _mut_stage4_slot_pt_oob, r"prompt_tokens outside 1024\+/-32"),
            ("Muse slot cached_prefix_tokens == 12", _mut_stage4_slot_cached_bad, r"invalid cached_prefix_tokens"),
            ("DeepSeek slot cached_prefix_tokens == 68", _mut_stage4_slot_deep_cached_68, r"invalid cached_prefix_tokens"),
            ("slot reasoning_tokens != 0", _mut_stage4_slot_rt_nonzero, r"effort=none requires reasoning_tokens=0"),
            ("slot decode_tps formula mismatch", _mut_stage4_slot_tps_mismatch, r"decode_tps .* disagrees with elapsed time"),
        ],
    ),
    (
        "recomputed `peak_concurrency` across all `ok` levels by unrounded `(median_total_tps, -c)`",
        [
            ("wrong peak_concurrency", _mut_stage4_peak_wrong, r"peak_concurrency \(2\) disagrees with best ok level \(4\)"),
            ("tie must prefer smaller c", _mut_stage4_peak_tie_prefers_smaller_c, r"peak_concurrency \(4\) disagrees with best ok level \(2\)"),
        ],
    ),
    # Row 6
    (
        "required `cloud_v1.json` with exact top-level keys, exact integer `version == 1`, and the digest of the manifest in this repository for `none`",
        [
            ("missing cloud_v1.json", _mut_cloud_missing_file, r"cloud_v1\.json: missing artifact"),
            ("unexpected top-level key", _mut_cloud_extra_top_key, r"cloud_v1\.json: unexpected top-level keys"),
            ("version != 1", _mut_cloud_bad_version, r"cloud_v1\.json\.version: must be 1, got 2"),
            ("version == True", _mut_cloud_version_bool, r"cloud_v1\.json\.version: must be exact int, got bool"),
            ("version == 1.0", _mut_cloud_version_float, r"cloud_v1\.json\.version: must be exact int, got float"),
            ("top-level protocol_sha256 mismatch", _mut_cloud_bad_top_proto, r"top-level protocol_sha256 must match none protocol"),
        ],
    ),
    (
        "valid slug, provider, `status`, `model_id`, and `display_name`",
        [
            ("invalid slug", _mut_cloud_bad_slug, r"cloud\.BAD_SLUG: invalid slug"),
            ("invalid provider", _mut_cloud_bad_provider, r"invalid provider"),
            ("invalid status", _mut_cloud_bad_status, r"invalid status"),
            ("empty model_id", _mut_cloud_empty_model_id, r"missing model_id"),
            ("empty display_name", _mut_cloud_empty_display_name, r"missing display_name"),
        ],
    ),
    (
        '`access_path == "subscription-cli"`, `tools_enabled == false`, and `web_search_enabled == false`',
        [
            ("wrong access_path", _mut_cloud_bad_access_path, r"access_path must be subscription-cli"),
            ("tools_enabled == true", _mut_cloud_tools_true, r"tools and web_search must be false"),
            ("web_search_enabled == true", _mut_cloud_web_search_true, r"tools and web_search must be false"),
        ],
    ),
    (
        "valid calendar UTC `measured_at`, valid `reasoning_effort`, and the digest of the manifest in this repository for each effort",
        [
            ("non-UTC measured_at", _mut_cloud_bad_measured_at, r"invalid measured_at"),
            ("impossible calendar date measured_at (2026-02-31)", _mut_invalid_calendar_cloud_measured_at, r"invalid measured_at"),
            ("invalid reasoning_effort", _mut_cloud_bad_effort, r"missing/invalid reasoning_effort"),
            ("mismatched protocol_sha256", _mut_cloud_bad_entry_proto, r"protocol_sha256 mismatch for effort"),
        ],
    ),
    (
        "non-empty string `model_version` matching `eval.json` and `speed.json`, unique `(provider, model_id, model_version, reasoning_effort)`, and unique `is_default: true` per `(provider, model_id)`",
        [
            ("non-string model_version", _mut_cloud_bad_model_version_type, r"model_version must be non-empty string"),
            ("eval model_version mismatch", _mut_cloud_eval_model_version_mismatch, r"cloud\.test-cloud-none\.eval: artifact mismatch model_version"),
            ("speed model_version mismatch", _mut_cloud_speed_model_version_mismatch, r"cloud\.test-cloud-none\.speed: artifact mismatch model_version"),
            ("duplicate (provider, model_id, version, effort)", _mut_cloud_dup_ident, r"duplicate \(provider, model_id, version, effort\)"),
            ("duplicate is_default=true", _mut_cloud_dup_default, r"duplicate is_default=true"),
        ],
    ),
    (
        "optional positive `context_limit` and `https://` `context_source_url`",
        [
            ("context_limit <= 0", _mut_cloud_context_limit_zero, r"context_limit: must be positive int"),
            ("http context_source_url", _mut_cloud_context_url_http, r"invalid context_source_url"),
        ],
    ),
    (
        "closed-key typed schema (`check_artifact_schema`, including closed 4-suite `scores` and required `finish_reason` with SHA-256-pinned legacy exception for `claude-haiku-5-5-none`) and shared top-level registry-to-artifact field equality (`check_shared_fields`, excluding `measured_at`, which is validated as UTC ISO-8601 on each file because 28/29 published cloud `eval.json` files and `claude-haiku-5-5-none` `speed.json` carry per-stage timestamps) on cloud `eval.json` and `speed.json`",
        [
            ("unknown key in cloud eval.json", lambda f: (f.cloud_eval_art.__setitem__("extra", 1), f.sync_all()), r"cloud\.test-cloud-none\.eval: unexpected keys \['extra'\]"),
            ("missing required key in cloud eval.json", lambda f: (f.cloud_eval_art.pop("token_usage"), f.sync_all()), r"cloud\.test-cloud-none\.eval: missing required keys \['token_usage'\]"),
            ("extra suite in cloud eval scores", lambda f: (f.cloud_eval_art["scores"].__setitem__("gsm8k", [40, 40]), f.sync_all()), r"cloud\.test-cloud-none\.eval\.scores: unexpected keys \['gsm8k'\]"),
            ("unknown key in cloud speed.json", lambda f: (f.cloud_speed_art.__setitem__("extra", 1), f.sync_all()), r"cloud\.test-cloud-none\.speed: unexpected keys \['extra'\]"),
            ("missing required key in cloud speed.json", lambda f: (f.cloud_speed_art.pop("measured_at"), f.sync_all()), r"cloud\.test-cloud-none\.speed: missing required keys \['measured_at'\]"),
            ("missing finish_reason on new cloud speed trial", lambda f: (f.cloud_speed_art["sizes"]["1024"]["fresh"][0].pop("finish_reason"), f.sync_all()), r"cloud\.test-cloud-none\.speed\.sizes\.1024\.fresh\[0\]: missing required keys \['finish_reason'\]"),
            ("cloud speed access_path mismatch", lambda f: (f.cloud_speed_art.__setitem__("access_path", "api"), f.sync_all()), r"cloud\.test-cloud-none\.speed: artifact mismatch access_path"),
            ("cloud speed tools_enabled mismatch", lambda f: (f.cloud_speed_art.__setitem__("tools_enabled", True), f.sync_all()), r"cloud\.test-cloud-none\.speed: artifact mismatch tools_enabled"),
            ("cloud speed web_search_enabled mismatch", lambda f: (f.cloud_speed_art.__setitem__("web_search_enabled", True), f.sync_all()), r"cloud\.test-cloud-none\.speed: artifact mismatch web_search_enabled"),
            ("cloud eval invalid measured_at", lambda f: (f.cloud_eval_art.__setitem__("measured_at", "not-a-date"), f.sync_all()), r"cloud\.test-cloud-none\.eval: invalid measured_at"),
            ("cloud speed invalid measured_at", lambda f: (f.cloud_speed_art.__setitem__("measured_at", "2026-02-31T00:00:00Z"), f.sync_all()), r"cloud\.test-cloud-none\.speed: invalid measured_at"),
        ],
    ),
    (
        "cloud `eval.json` non-symlink SHA-256, 4x60 suites, `reasoning_usage` (`240/240`, exact integer counts and bounds, `nonzero == 0`, `total_tokens == 0`, and `max_tokens == 0` for `none`), and optional provider-matched `solve_time`",
        [
            ("symlink cloud eval.json", _mut_cloud_eval_symlink, r"must not traverse symlink"),
            ("eval_sha256 mismatch", _mut_cloud_eval_sha_mismatch, r"eval_sha256 mismatch"),
            ("suite denominator != 60", _mut_cloud_eval_bad_suite_denom, r"eval missing gpqa/60"),
            ("reasoning_usage reported != 240", _mut_cloud_eval_ru_reported_239, r"reasoning_usage\.reported: must be 240"),
            ("reasoning_usage reported float 240.0", _mut_cloud_eval_ru_bad_type_reported, r"reasoning_usage\.reported: expected int, got float"),
            ("reasoning_usage nonzero != 0 for none", _mut_cloud_eval_ru_nonzero_on_none, r"effort=none observed reasoning"),
            ("reasoning_usage total_tokens != 0 for none", _mut_cloud_eval_ru_total_nonzero_on_none, r"nonzero=0 requires 0 reasoning tokens"),
            ("reasoning_usage max_tokens != 0 for none", _mut_cloud_eval_ru_max_nonzero_on_none, r"inconsistent reasoning_usage bounds"),
            ("adaptive reasoning_usage total < max_tokens", _mut_cloud_eval_ru_adaptive_bad_bounds, r"inconsistent reasoning_usage bounds"),
            ("wrong provider solve_time clock", _mut_cloud_eval_wrong_provider_clock, r"invalid solve_time\.clock"),
        ],
    ),
    (
        'cloud ready `speed.json` non-symlink SHA-256, `output_budget == 256`, required provider sizes and delivery (`Anthropic` `1024/8192/32768` `streamed` with decode timing and optional `short`, `OpenAI` exact `8192/32768` `buffered` omitting `ttft_ms`/`decode_tps`, ready `Google` entries refused until sizes and delivery are specified while `"tuning"` stays allowed), 3 fresh trials per size, unique `prompt_id` per size, `completion_tokens >= 80`, `token_source == "provider"`, `reasoning_tokens >= 0` (`0` for `none`), and positive `prompt_tokens` (`+/- 32` on non-`short`, tolerance skipped on `short`)',
        [
            ("symlink cloud speed.json", _mut_cloud_speed_symlink, r"must not traverse symlink"),
            ("speed_sha256 mismatch", _mut_cloud_speed_sha_mismatch, r"speed_sha256 mismatch"),
            ("output_budget != 256", _mut_cloud_speed_bad_budget, r"speed output_budget must be 256"),
            ("Anthropic missing required 32768", _mut_cloud_speed_anthropic_missing_size, r"ready Anthropic speed requires sizes 1024, 8192, and 32768"),
            ("OpenAI missing required 32768", _mut_cloud_speed_openai_missing_size, r"ready OpenAI speed requires exactly sizes 8192 and 32768"),
            ("OpenAI extra third size 1024", _mut_cloud_speed_openai_extra_1024, r"ready OpenAI speed requires exactly sizes 8192 and 32768"),
            ("OpenAI extra third size short", _mut_cloud_speed_openai_extra_short, r"ready OpenAI speed requires exactly sizes 8192 and 32768"),
            ("Google ready entry refused", _mut_cloud_speed_google_ready, r"ready Google entry is refused until its speed sizes and delivery are specified"),
            ("only 2 fresh trials", _mut_cloud_speed_2_trials, r"expected 3 fresh trials"),
            ("invalid speed size 2048", _mut_cloud_speed_bad_size, r"bad speed size 2048"),
            ("duplicate prompt_id", _mut_cloud_speed_dup_pid, r"missing or duplicate prompt_id"),
            ("Anthropic buffered delivery refused", _mut_cloud_speed_mixed_delivery, r"ready Anthropic speed requires 'streamed' delivery"),
            ("OpenAI streamed delivery refused", _mut_cloud_speed_openai_streamed, r"ready OpenAI speed requires 'buffered' delivery"),
            ("streamed decode_tps mismatch", _mut_cloud_speed_streamed_bad_tps, r"decode_tps .* disagrees with elapsed time"),
            ("buffered includes ttft_ms", _mut_cloud_speed_buffered_has_ttft, r"buffered delivery must omit ttft_ms and decode_tps"),
            ("completion_tokens < 80", _mut_cloud_speed_ct_lt_80, r">=80 visible tokens and provider provenance required"),
            ("token_source != provider", _mut_cloud_speed_bad_token_source, r">=80 visible tokens and provider provenance required"),
            ("reasoning_tokens < 0", _mut_cloud_speed_rt_neg, r"reasoning_tokens must be non-negative int"),
            ("reasoning_tokens != 0 for none", _mut_cloud_speed_rt_nonzero_none, r"effort=none trial must have reasoning_tokens=0"),
            ("prompt_tokens outside +/- 32", _mut_cloud_speed_pt_oob, r"prompt_tokens outside \+/-32"),
            ("short missing prompt_tokens", _mut_cloud_speed_short_missing_pt, r"missing required keys \['prompt_tokens'\]"),
            ("short zero prompt_tokens", _mut_cloud_speed_short_zero_pt, r"short\.prompt_tokens: must be positive int"),
        ],
    ),
    (
        "optional tuning `observations.json` non-symlink SHA-256",
        [
            ("tuning observations_sha256 mismatch", _mut_cloud_tuning_obs_sha_mismatch, r"observations_sha256 mismatch"),
            ("tuning observations.json symlink", _mut_cloud_tuning_obs_symlink, r"must not traverse symlink"),
        ],
    ),
    # Row 7
    (
        "`http://127.0.0.1`-sanitized `url` on new ready `speed.json`",
        [
            ("RFC1918 LAN IP", _mut_url_rfc1918, r"artifact url must be sanitized to loopback"),
            ("public hostname", _mut_url_public, r"artifact url must be sanitized to loopback"),
        ],
    ),
    (
        "one strict JSON loader across every validated file (`v1.json`, `cloud_v1.json`, manifests, `speed.json`, `eval.json`, `stage1.json`, `concurrency_sweep.json`, anchor, and `observations.json`) refusing repeated keys, `NaN`, `Infinity`, and `1e309`",
        [
            ("v1.json duplicate key (raw text)", _mut_strict_json_v1_dup, r"v1\.json: invalid JSON \(Duplicate JSON key"),
            ("cloud_v1.json duplicate key (raw text)", _mut_strict_json_cloud_v1_dup, r"cloud_v1\.json: invalid JSON \(Duplicate JSON key"),
            ("v1_5 manifest duplicate key (raw text)", _mut_strict_json_manifest_v15_dup, r"quality_v1_5_protocol\.json: invalid JSON \(Duplicate JSON key"),
            ("cloud manifest NaN (raw text)", _mut_strict_json_manifest_cloud_nan, r"quality_v1_protocol\.json: invalid JSON \(Non-standard JSON constant"),
            ("local speed.json 1e309 (raw text)", _mut_strict_json_local_speed_1e309, r"speed\.muse1(?:\.artifact)?: invalid JSON \(Non-finite float"),
            ("local eval.json Infinity (raw text)", _mut_strict_json_local_eval_inf, r"quality\.muse1(?:\.artifact)?: invalid JSON \(Non-standard JSON constant"),
            ("stage1.json NaN (raw text)", _mut_strict_json_stage1_nan, r"stage1: invalid JSON \(Non-standard JSON constant"),
            ("concurrency_sweep.json duplicate key (raw text)", _mut_strict_json_stage4_dup, r"concurrency_sweep\.muse1: invalid JSON \(Duplicate JSON key"),
            ("cloud eval.json NaN (raw text)", _mut_strict_json_cloud_eval_nan, r"cloud\.test-cloud-none\.eval: invalid JSON \(Non-standard JSON constant"),
            ("cloud speed.json -Infinity (raw text)", _mut_strict_json_cloud_speed_neg_inf, r"cloud\.test-cloud-none\.speed: invalid JSON \(Non-standard JSON constant"),
            ("cloud observations.json duplicate key (raw text)", _mut_strict_json_cloud_obs_dup, r"cloud\.test-cloud-none\.observations: invalid JSON \(Duplicate JSON key"),
        ],
    ),
    (
        'one closed-key typed schema check (`check_artifact_schema`, refusing missing required keys, unknown keys, and wrong types before any other field access, with closed `scores` — 4 FIRE suites on cloud, plus `gsm8k` and `humaneval` on local — and SHA-256-pinned legacy exceptions) and one shared top-level field equality check (`check_shared_fields`) across every new `"ready"` local artifact, Stage 4 `concurrency_sweep` artifact, and cloud `eval.json`/`speed.json` artifact (int, finite number, bool, short text `<= 128` chars, `[int, int]` score pair, or named container, with legacy published pairs grandfathered)',
        [
            ("unknown key in eval.json", _mut_schema_unknown_key_eval, r"quality\.muse1: unexpected keys \['raw_prompts'\]"),
            ("unknown key in speed.json", _mut_schema_unknown_key_speed, r"speed\.muse1: unexpected keys \['preview'\]"),
            ("unknown key in stage1.json", _mut_schema_unknown_key_stage1, r"\.stage1: unexpected keys \['extra'\]"),
            ("unknown key in concurrency_sweep.json", _mut_schema_unknown_key_stage4, r"unexpected keys \['extra'\]"),
            ("missing scores.gsm8k in local eval.json", lambda f: (f.eval_none_art["scores"].pop("gsm8k"), f.sync_all()), r"quality\.muse1\.scores: missing required keys \['gsm8k'\]"),
            ("missing scores.humaneval in local eval.json", lambda f: (f.eval_none_art["scores"].pop("humaneval"), f.sync_all()), r"quality\.muse1\.scores: missing required keys \['humaneval'\]"),
            ("object under number field", _mut_schema_obj_under_number, r"avg_tok_per_round: expected finite number, got dict"),
            ("object under int field", _mut_schema_obj_under_int, r"slot: expected int, got dict"),
            ("bool under number field", _mut_schema_bool_under_number, r"avg_acc: expected finite number, got bool"),
            ("str under bool field", _mut_schema_str_under_bool, r"rechecked: expected bool, got str"),
            ("overlong string under short_text", _mut_schema_overlong_short_text, r"label: expected short text"),
            ("list under named container", _mut_schema_non_object_container, r"solve_time: expected object \(solve_time\), got list"),
        ],
    ),
]


# ---------------------------------------------------------------------------
# Column 2: Stopped by the measuring program — every condition named in every
# claim, each asserting the exact refusal reason via assertRaisesRegex.
# ---------------------------------------------------------------------------

def _p_reject_bad_engine_rev(tc: unittest.TestCase, tmp: Path):
    for bad in ("0" * 40, "not-a-sha"):
        for mod, argv in (
            (eval_fuego, ["eval_fuego.py", "--engine-revision", bad, "--gsm8k", "0", "--humaneval", "0", "--parity-prompts", "0"]),
            (ds1214_head_to_head, ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--label", "t", "--out", str(tmp / "a.json"), "--engine-revision", bad]),
            (muse_context_sweep, ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--out", str(tmp / "b.json"), "--engine-revision", bad]),
        ):
            with mock.patch.object(sys, "argv", argv):
                with tc.assertRaisesRegex(ValueError, r"--engine-revision must be a non-zero 40-char"):
                    mod.main()

def _p_stage3_max_model_len(tc: unittest.TestCase, tmp: Path):
    effs = ["none", "low", "medium", "high", "xhigh"]
    for mod in (ds1214_head_to_head, muse_context_sweep):
        for bad_entry in (
            {"id": "m", "supported_reasoning_efforts": effs},
            {"id": "m", "max_model_len": 0, "supported_reasoning_efforts": effs},
            {"id": "m", "max_model_len": "36864", "supported_reasoning_efforts": effs},
            {"id": "m", "max_model_len": True, "supported_reasoning_efforts": effs},
        ):
            with mock.patch.object(mod.urllib.request, "urlopen", return_value=_FakeJsonResp({"data": [bad_entry]})):
                with tc.assertRaisesRegex(RuntimeError, r"data\.max_model_len must be positive int"):
                    mod.detect_model_info("http://127.0.0.1:18080")
        with mock.patch.object(mod.urllib.request, "urlopen", return_value=_FakeJsonResp({"data": [{"id": "m", "max_model_len": 36864, "supported_reasoning_efforts": effs}]})):
            tc.assertEqual(mod.detect_model_info("http://127.0.0.1:18080"), ("m", 36864, effs))

def _p_cs_timings_mode(tc: unittest.TestCase, tmp: Path):
    # Call 1 is warmup (ignores mode); calls 2+ are the reset/fresh/followup trials.
    # Same mode_setup with different execution way (tp1-dflash2 then tp1-specsched) is accepted.
    ok_modes = iter(["tp1-dflash2", "tp1-specsched"])
    ok_n = [0]
    def ok_sse(url, model, msgs, max_tokens=256, reasoning_effort="none", max_reasoning_tokens=None, allow_empty_completion=False, *, cache_salt=None):
        ok_n[0] += 1
        if ok_n[0] == 1 or allow_empty_completion:
            return {"prompt_tokens": 6, "cached_prefix_tokens": 0, "completion_tokens": 2, "reasoning_tokens": 0, "ttft_ms": 1.0, "decode_tps": 10.0, "total_ms": 2.0, "finish_reason": "stop", "mode": "tp1-specsched", "_text": "ok"}
        return {"prompt_tokens": 1024, "cached_prefix_tokens": 0, "completion_tokens": 256, "reasoning_tokens": 0, "ttft_ms": 50.0, "decode_tps": 100.0, "total_ms": 2600.0, "finish_reason": "length", "mode": next(ok_modes, "tp1-dflash2"), "_text": "answer"}
    out_ok = tmp / "cs_mode_ok.json"
    with mock.patch.object(sys, "argv", ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--engine-revision", NEW_REV, "--sizes", "1024", "--reps", "1", "--out", str(out_ok)]), \
         mock.patch.object(muse_context_sweep, "detect_model_info", return_value=("m", 36864, ["none"])), \
         mock.patch.object(muse_context_sweep, "build_prompt_for_target", return_value="CAL\nbody"), \
         mock.patch.object(muse_context_sweep, "sse_chat", side_effect=ok_sse):
        muse_context_sweep.main()
    tc.assertEqual(json.loads(out_ok.read_text(encoding="utf-8"))["mode"], "tp1-dflash2")

    for trial_modes, pat in (
        ([""], r"missing timings\.mode"),
        (["tp1-dflash2", "tp2-dflash2"], r"Inconsistent timings\.mode"),
    ):
        call_n = [0]
        modes = iter(trial_modes)
        def fake_sse(url, model, msgs, max_tokens=256, reasoning_effort="none", max_reasoning_tokens=None, allow_empty_completion=False, *, cache_salt=None, _m=modes, _n=call_n):
            _n[0] += 1
            if _n[0] == 1 or allow_empty_completion:
                return {"prompt_tokens": 6, "cached_prefix_tokens": 0, "completion_tokens": 2, "reasoning_tokens": 0, "ttft_ms": 1.0, "decode_tps": 10.0, "total_ms": 2.0, "finish_reason": "stop", "mode": "tp1-dflash2", "_text": "ok"}
            return {"prompt_tokens": 1024, "cached_prefix_tokens": 0, "completion_tokens": 256, "reasoning_tokens": 0, "ttft_ms": 50.0, "decode_tps": 100.0, "total_ms": 2600.0, "finish_reason": "length", "mode": next(_m, "tp1-dflash2"), "_text": "answer"}
        with mock.patch.object(sys, "argv", ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--engine-revision", NEW_REV, "--sizes", "1024", "--reps", "1", "--out", str(tmp / "cs_mode.json")]), \
             mock.patch.object(muse_context_sweep, "detect_model_info", return_value=("m", 36864, ["none"])), \
             mock.patch.object(muse_context_sweep, "build_prompt_for_target", return_value="CAL\nbody"), \
             mock.patch.object(muse_context_sweep, "sse_chat", side_effect=fake_sse):
            with tc.assertRaisesRegex(RuntimeError, pat):
                muse_context_sweep.main()

def _p_eval_fuego_bad_temp(tc: unittest.TestCase, tmp: Path):
    for bad in ("-0.1", "nan", "inf"):
        with mock.patch.object(sys, "argv", ["eval_fuego.py", "--temperature", bad, "--gsm8k", "0", "--humaneval", "0", "--parity-prompts", "0"]):
            with tc.assertRaisesRegex(ValueError, r"--temperature must be finite >= 0"):
                eval_fuego.main()

def _p_eval_fuego_diag_validation(tc: unittest.TestCase, tmp: Path):
    ed = tmp / "ef_diag"
    ed.mkdir(exist_ok=True)
    (ed / "gsm8k_test.jsonl").write_text(json.dumps({"question": "1+1?", "answer": "#### 2"}) + "\n" + json.dumps({"question": "2+2?", "answer": "#### 4"}) + "\n", encoding="utf-8")
    good_t = _full_timings(prompt_tokens=20, cached_prefix_tokens=0, completion_tokens=10, prefill_ms=15.0, decode_ms=100.0, rounds=5, draft_ms_avg=1.0, verify_ms_avg=1.0, tok_per_sec=100.0, avg_tok_per_round=2.0)
    good_u = _full_usage(prompt_tokens=20, completion_tokens=10, rt=0, cached_tokens=0)
    zero_t = _full_timings(prompt_tokens=20, cached_prefix_tokens=0, completion_tokens=0, prefill_ms=0.0, decode_ms=0.0, rounds=0, draft_ms_avg=0.0, verify_ms_avg=0.0, tok_per_sec=0.0, avg_tok_per_round=0.0)
    zero_u = _full_usage(prompt_tokens=20, completion_tokens=0, rt=0, cached_tokens=0)
    two_u = _full_usage(prompt_tokens=20, completion_tokens=2, rt=0, cached_tokens=0)
    # Positive: tp1-dflash2 followed by an empty answer with tp1-specsched is accepted (same mode_setup).
    ok_replies = iter([
        {"choices": [{"message": {"content": "#### 2"}}], "usage": good_u, "timings": {**good_t, "mode": "tp1-dflash2"}},
        {"choices": [{"message": {"content": ""}}], "usage": zero_u, "timings": {**zero_t, "mode": "tp1-specsched"}},
    ])
    out_ok = tmp / "ef_diag_specsched.json"
    with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--evaldata", str(ed), "--gsm8k", "2", "--humaneval", "0", "--parity-prompts", "0", "--out", str(out_ok)]), \
         mock.patch.object(eval_fuego, "post_chat", side_effect=lambda *a, **k: next(ok_replies)):
        eval_fuego.main()
    ok_sum = json.loads(out_ok.read_text(encoding="utf-8"))
    tc.assertEqual(ok_sum["gsm8k_correct"], 1)
    tc.assertEqual(ok_sum["gsm8k_total"], 2)
    tc.assertEqual(ok_sum["mode"], "tp1-dflash2")

    cases = [
        ("mixed diagnostic setup (tp1 then tp4)", [{"choices": [{"message": {"content": "#### 2"}}], "usage": good_u, "timings": {**good_t, "mode": "tp1-dflash2"}}, {"choices": [{"message": {"content": "#### 4"}}], "usage": good_u, "timings": {**good_t, "mode": "tp4-dflash2"}}], r"inconsistent timings\.mode"),
        ("missing content key", [{"choices": [{"message": {}}], "usage": good_u, "timings": good_t}], r"message missing required field content"),
        ("null content value", [{"choices": [{"message": {"content": None}}], "usage": good_u, "timings": good_t}], r"message\.content must be str, got NoneType"),
        ("reasoning-only with none", [{"choices": [{"message": {"content": "", "reasoning_content": "#### 2"}}], "usage": good_u, "timings": good_t}], r"unexpected reasoning_content key while reasoning_effort is none"),
        ("empty reasoning_content key with none", [{"choices": [{"message": {"content": "#### 2", "reasoning_content": ""}}], "usage": good_u, "timings": good_t}], r"unexpected reasoning_content key while reasoning_effort is none"),
        ("null reasoning_content key with none", [{"choices": [{"message": {"content": "#### 2", "reasoning_content": None}}], "usage": good_u, "timings": good_t}], r"unexpected reasoning_content key while reasoning_effort is none"),
        ("unknown key in timings", [{"choices": [{"message": {"content": "#### 2"}}], "usage": good_u, "timings": {**good_t, "reasoning_tokens": 40}}], r"timings has unknown key"),
        ("unknown key in usage", [{"choices": [{"message": {"content": "#### 2"}}], "usage": {**good_u, "reasoning_tokens": 40}, "timings": good_t}], r"usage has unknown key"),
        ("usage/timings prompt_tokens mismatch", [{"choices": [{"message": {"content": "#### 2"}}], "usage": good_u, "timings": {**good_t, "prompt_tokens": 21}}], r"usage\.prompt_tokens disagrees with timings\.prompt_tokens"),
        ("negative prefill_ms", [{"choices": [{"message": {"content": "#### 2"}}], "usage": good_u, "timings": {**good_t, "prefill_ms": -1.0}}], r"timings\.prefill_ms must be finite non-negative number"),
        ("missing prefill_ms", [{"choices": [{"message": {"content": "#### 2"}}], "usage": good_u, "timings": {k: v for k, v in good_t.items() if k != "prefill_ms"}}], r"timings missing required field prefill_ms"),
        ("nan prefill_ms", [{"choices": [{"message": {"content": "#### 2"}}], "usage": good_u, "timings": {**good_t, "prefill_ms": float("nan")}}], r"timings\.prefill_ms must be finite non-negative number"),
        ("bool prefill_ms", [{"choices": [{"message": {"content": "#### 2"}}], "usage": good_u, "timings": {**good_t, "prefill_ms": True}}], r"timings\.prefill_ms must be finite non-negative number"),
        ("negative decode_ms", [{"choices": [{"message": {"content": "#### 2"}}], "usage": good_u, "timings": {**good_t, "decode_ms": -100.0}}], r"timings\.decode_ms must be finite non-negative number"),
        ("negative decode_ms on empty reply", [{"choices": [{"message": {"content": ""}}], "usage": zero_u, "timings": {**zero_t, "decode_ms": -0.1}}], r"timings\.decode_ms must be finite non-negative number"),
        ("negative completion_tokens", [{"choices": [{"message": {"content": ""}}], "usage": zero_u, "timings": {**zero_t, "completion_tokens": -1}}], r"timings\.completion_tokens must be non-negative int"),
        ("bool completion_tokens", [{"choices": [{"message": {"content": ""}}], "usage": zero_u, "timings": {**zero_t, "completion_tokens": True}}], r"timings\.completion_tokens must be non-negative int"),
        ("negative rounds", [{"choices": [{"message": {"content": ""}}], "usage": zero_u, "timings": {**zero_t, "rounds": -1}}], r"timings\.rounds must be non-negative int"),
        ("zero rounds with ct>=2", [{"choices": [{"message": {"content": "#### 2"}}], "usage": two_u, "timings": {**good_t, "completion_tokens": 2, "rounds": 0}}], r"timings\.rounds must be positive int when completion_tokens >= 2"),
        ("zero decode_ms with ct>=2", [{"choices": [{"message": {"content": "#### 2"}}], "usage": two_u, "timings": {**good_t, "completion_tokens": 2, "decode_ms": 0.0}}], r"timings\.decode_ms must be finite > 0 when completion_tokens >= 2"),
        ("zero tok_per_sec with ct>=2", [{"choices": [{"message": {"content": "#### 2"}}], "usage": two_u, "timings": {**good_t, "completion_tokens": 2, "tok_per_sec": 0.0}}], r"timings\.tok_per_sec must be finite > 0 when completion_tokens >= 2"),
        ("negative avg_tok_per_round", [{"choices": [{"message": {"content": "#### 2"}}], "usage": good_u, "timings": {**good_t, "avg_tok_per_round": -1.0}}], r"timings\.avg_tok_per_round must be finite non-negative number"),
    ]
    for label, replies, pat in cases:
        it = iter(replies)
        with tc.subTest(diag_case=label):
            with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--evaldata", str(ed), "--gsm8k", str(len(replies)), "--humaneval", "0", "--parity-prompts", "0"]), \
                 mock.patch.object(eval_fuego, "post_chat", side_effect=lambda *a, **k: next(it)):
                with tc.assertRaisesRegex(RuntimeError, pat):
                    eval_fuego.main()

def _p_eval_fuego_parity_empty_or_mismatch(tc: unittest.TestCase, tmp: Path):
    out_p = tmp / "ef_parity.json"
    calls = []
    def fake_post(url, model, msgs, max_tokens=512, temperature=0.0, use_spec=True, reasoning_effort="none"):
        calls.append((temperature, use_spec))
        content = ("a" if not use_spec else "b") if len(calls) <= 2 else ("" if not use_spec else "b")
        ct = 0 if not content else 1
        return {
            "choices": [{"message": {"content": content}}],
            "usage": _full_usage(prompt_tokens=20, completion_tokens=ct, rt=0, cached_tokens=0),
            "timings": _full_timings(prompt_tokens=20, cached_prefix_tokens=0, completion_tokens=ct, mode="tp1-dflash2" if use_spec else "tp1-ar"),
        }
    with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--temperature", "0.5", "--gsm8k", "0", "--humaneval", "0", "--parity-prompts", "2", "--parity-tokens", "64", "--out", str(out_p)]), \
         mock.patch.object(eval_fuego, "post_chat", side_effect=fake_post):
        eval_fuego.main()
    summary = json.loads(out_p.read_text(encoding="utf-8"))
    tc.assertEqual(summary["temperature"], 0.5)
    tc.assertEqual(summary["parity_tokens"], 64)
    tc.assertFalse(summary["exact_match_ar"])
    tc.assertEqual(summary["parity_matched"], 0)
    tc.assertEqual(calls, [(0.0, False), (0.0, True), (0.0, False), (0.0, True)])

    # Positive: parity accepts tp1-dflash2 then tp1-specsched on spec arm (same mode_setup), while stopping on tp1 then tp4.
    mix_calls = [0]
    def mix_spec_parity(url, model, msgs, max_tokens=512, temperature=0.0, use_spec=True, reasoning_effort="none"):
        mix_calls[0] += 1
        if not use_spec:
            m = "tp1-ar"
        else:
            m = "tp1-dflash2" if mix_calls[0] <= 2 else "tp1-specsched"
        return {
            "choices": [{"message": {"content": "same"}}],
            "usage": _full_usage(prompt_tokens=20, completion_tokens=4, rt=0, cached_tokens=0),
            "timings": _full_timings(prompt_tokens=20, cached_prefix_tokens=0, completion_tokens=4, mode=m),
        }
    out_mix = tmp / "ef_parity_mix.json"
    with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--gsm8k", "0", "--humaneval", "0", "--parity-prompts", "2", "--out", str(out_mix)]), \
         mock.patch.object(eval_fuego, "post_chat", side_effect=mix_spec_parity):
        eval_fuego.main()
    tc.assertTrue(json.loads(out_mix.read_text(encoding="utf-8"))["exact_match_ar"])

    # Thinking-on parity compares both content and reasoning_content:
    # - thinking text equal and content empty -> match
    # - thinking text different (content empty or equal) -> mismatch
    for tag, ar_msg, sp_msg, ct, rt, want_match in (
        ("reasoning_only_match", {"content": "", "reasoning_content": "step 1"}, {"content": "", "reasoning_content": "step 1"}, 0, 12, True),
        ("reasoning_only_diff", {"content": "", "reasoning_content": "step 1"}, {"content": "", "reasoning_content": "step 2"}, 0, 12, False),
        ("reasoning_diff_with_content", {"content": "ok", "reasoning_content": "step 1"}, {"content": "ok", "reasoning_content": "step 2"}, 2, 12, False),
    ):
        def think_parity(url, model, msgs, max_tokens=512, temperature=0.0, use_spec=True, reasoning_effort="low", _a=ar_msg, _s=sp_msg, _ct=ct, _rt=rt):
            return {
                "choices": [{"message": dict(_s if use_spec else _a)}],
                "usage": _full_usage(prompt_tokens=20, completion_tokens=_ct, rt=_rt, cached_tokens=0),
                "timings": _full_timings(prompt_tokens=20, cached_prefix_tokens=0, completion_tokens=_ct + _rt, mode="tp4-dflash2" if use_spec else "tp4-ar"),
            }
        out_th = tmp / f"ef_parity_think_{tag}.json"
        with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--reasoning-effort", "low", "--gsm8k", "0", "--humaneval", "0", "--parity-prompts", "1", "--out", str(out_th)]), \
             mock.patch.object(eval_fuego, "post_chat", side_effect=think_parity):
            eval_fuego.main()
        tc.assertEqual(json.loads(out_th.read_text(encoding="utf-8"))["exact_match_ar"], want_match, tag)

    # Both parts empty on both arms (nothing compared) must stop with a clear message, neither equal nor different.
    for tag, effort, msg_obj in (
        ("both_empty_low", "low", {"content": "", "reasoning_content": ""}),
        ("both_empty_none", "none", {"content": ""}),
    ):
        def empty_pair_parity(url, model, msgs, max_tokens=512, temperature=0.0, use_spec=True, reasoning_effort=effort, _m=msg_obj):
            return {
                "choices": [{"message": dict(_m)}],
                "usage": _full_usage(prompt_tokens=20, completion_tokens=0, rt=0, cached_tokens=0),
                "timings": _full_timings(prompt_tokens=20, cached_prefix_tokens=0, completion_tokens=0, mode="tp4-dflash2" if use_spec else "tp4-ar"),
            }
        with tc.subTest(empty_pair=tag):
            with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--reasoning-effort", effort, "--gsm8k", "0", "--humaneval", "0", "--parity-prompts", "1"]), \
                 mock.patch.object(eval_fuego, "post_chat", side_effect=empty_pair_parity):
                with tc.assertRaisesRegex(RuntimeError, r"empty content and reasoning_content in both arms; nothing compared"):
                    eval_fuego.main()

    # Parity refuses identical AR mode on both arms, spec mode on AR arm, or mismatched setup prefixes.
    for ar_mode, sp_mode, pat in (
        ("tp1-ar", "tp1-ar", r"speculative parity arm reported AR mode"),
        ("tp1-dflash2", "tp1-dflash2", r"autoregressive parity arm reported non-AR mode"),
        ("tp1-ar", "tp4-dflash2", r"mismatched setup prefix across timings\.mode"),
        ("ds1214-tp4-switch-ar", "ds1214-tp4-ring-dspark", r"mismatched setup prefix across timings\.mode"),
    ):
        def bad_parity(url, model, msgs, max_tokens=512, temperature=0.0, use_spec=True, reasoning_effort="none", _a=ar_mode, _s=sp_mode):
            return {
                "choices": [{"message": {"content": "same"}}],
                "usage": _full_usage(prompt_tokens=20, completion_tokens=4, rt=0, cached_tokens=0),
                "timings": _full_timings(prompt_tokens=20, cached_prefix_tokens=0, completion_tokens=4, mode=_s if use_spec else _a),
            }
        with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--gsm8k", "0", "--humaneval", "0", "--parity-prompts", "1"]), \
             mock.patch.object(eval_fuego, "post_chat", side_effect=bad_parity):
            with tc.assertRaisesRegex(RuntimeError, pat):
                eval_fuego.main()
    # Diagnostic mode setup prefix must also match parity arms (e.g. ds1214-tp4-switch vs ds1214-tp4-ring).
    ed_prefix = tmp / "evaldata_prefix"
    ed_prefix.mkdir(exist_ok=True)
    (ed_prefix / "gsm8k_test.jsonl").write_text(json.dumps({"question": "1+1?", "answer": "#### 2"}) + "\n", encoding="utf-8")
    p_calls = [0]
    def mismatch_diag_parity(url, model, msgs, max_tokens=512, temperature=0.0, use_spec=True, reasoning_effort="none"):
        p_calls[0] += 1
        if p_calls[0] == 1:
            mode = "ds1214-tp4-switch-dspark"
        else:
            mode = "ds1214-tp4-ring-dspark" if use_spec else "ds1214-tp4-ring-ar"
        return {
            "choices": [{"message": {"content": "#### 2"}}],
            "usage": _full_usage(prompt_tokens=20, completion_tokens=4, rt=0, cached_tokens=0),
            "timings": _full_timings(prompt_tokens=20, cached_prefix_tokens=0, completion_tokens=4, mode=mode),
        }
    with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--evaldata", str(ed_prefix), "--gsm8k", "1", "--humaneval", "0", "--parity-prompts", "1"]), \
         mock.patch.object(eval_fuego, "post_chat", side_effect=mismatch_diag_parity):
        with tc.assertRaisesRegex(RuntimeError, r"mismatched setup prefix across timings\.mode"):
            eval_fuego.main()
    # Parity also forbids the reasoning_content key (non-empty, empty, or null) when reasoning_effort="none".
    for rc_val in ("step", "", None):
        def bad_parity_rc(url, model, msgs, max_tokens=512, temperature=0.0, use_spec=True, reasoning_effort="none", _rc=rc_val):
            return {
                "choices": [{"message": {"content": "same", "reasoning_content": _rc}}],
                "usage": _full_usage(prompt_tokens=20, completion_tokens=4, rt=0, cached_tokens=0),
                "timings": _full_timings(prompt_tokens=20, cached_prefix_tokens=0, completion_tokens=4, mode="tp1-dflash2" if use_spec else "tp1-ar"),
            }
        with tc.subTest(parity_rc=rc_val):
            with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--gsm8k", "0", "--humaneval", "0", "--parity-prompts", "1"]), \
                 mock.patch.object(eval_fuego, "post_chat", side_effect=bad_parity_rc):
                with tc.assertRaisesRegex(RuntimeError, r"unexpected reasoning_content key while reasoning_effort is none"):
                    eval_fuego.main()

def _p_eval_fuego_short_dataset(tc: unittest.TestCase, tmp: Path):
    ed = tmp / "evaldata"
    ed.mkdir(exist_ok=True)
    (ed / "gsm8k_test.jsonl").write_text(json.dumps({"question": "1+1", "answer": "#### 2"}) + "\n", encoding="utf-8")
    (ed / "humaneval.jsonl").write_text(json.dumps({"prompt": "def f():", "test": "", "entry_point": "f"}) + "\n", encoding="utf-8")
    with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--evaldata", str(ed), "--gsm8k", "5", "--humaneval", "0", "--parity-prompts", "0"]):
        with tc.assertRaisesRegex(ValueError, r"gsm8k_test\.jsonl has only 1 rows"):
            eval_fuego.main()
    with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--evaldata", str(ed), "--gsm8k", "0", "--humaneval", "5", "--parity-prompts", "0"]):
        with tc.assertRaisesRegex(ValueError, r"humaneval\.jsonl has only 1 rows"):
            eval_fuego.main()

def _p_eval_broad_harness_sha(tc: unittest.TestCase, tmp: Path):
    proto = validate.load_local_protocol_manifest("quality_v1_6", "none")
    proto["harness_sha256"] = "0" * 64
    args = mock.MagicMock(reasoning_effort="none", temperature=0.0, top_p=1.0, mmlu_pro=60, gpqa=60, livecodebench=60, ifeval=60)
    with tc.assertRaisesRegex(RuntimeError, r"harness_sha256 mismatch"):
        eval_broad.enforce_protocol(proto, args)

def _p_eval_broad_deps(tc: unittest.TestCase, tmp: Path):
    deps = validate.load_local_protocol_manifest("quality_v1_6", "none")["dependencies"]
    for missing in ("langdetect", "nltk"):
        modules = {dep: None if dep == missing else object() for dep in ("langdetect", "nltk")}
        with mock.patch.multiple(eval_broad, **modules), \
             mock.patch.object(eval_broad, "version", side_effect=deps.__getitem__), \
             tc.assertRaisesRegex(RuntimeError, rf"requires {missing}==.*; found not importable"):
            eval_broad.verify_grader(deps)

def _p_eval_broad_decoding_and_counts(tc: unittest.TestCase, tmp: Path):
    proto = validate.load_local_protocol_manifest("quality_v1_6", "none")
    for bad_kwargs, pat in (
        ({"reasoning_effort": "medium"}, r"reasoning_effort .* != protocol"),
        ({"temperature": 0.5}, r"temperature .* != protocol"),
        ({"temperature": float("nan")}, r"temperature .* != protocol"),
        ({"mmlu_pro": 59}, r"requires mmlu_pro=60"),
        ({"gpqa": 59}, r"requires gpqa=60"),
        ({"livecodebench": 59}, r"requires livecodebench=60"),
        ({"ifeval": 59}, r"requires ifeval=60"),
    ):
        base = dict(reasoning_effort="none", temperature=0.0, top_p=1.0, mmlu_pro=60, gpqa=60, livecodebench=60, ifeval=60)
        base.update(bad_kwargs)
        with tc.assertRaisesRegex(RuntimeError, pat):
            eval_broad.enforce_protocol(proto, mock.MagicMock(**base))

def _p_eval_broad_task_ids(tc: unittest.TestCase, tmp: Path):
    proto = validate.load_local_protocol_manifest("quality_v1_6", "none")
    bad_rows = [{"question_id": str(i)} for i in range(60)]
    with tc.assertRaisesRegex(RuntimeError, r"task_ids_sha256 .* != protocol"):
        eval_broad.verify_task_ids_digest("mmlu_pro", bad_rows, proto)
    with tc.assertRaisesRegex(RuntimeError, r"count 1 != protocol total 60"):
        eval_broad.verify_task_ids_digest("mmlu_pro", bad_rows[:1], proto)

def _p_eval_broad_post_chat_fields(tc: unittest.TestCase, tmp: Path):
    # Verify --protocol sends each suite's manifest max_tokens, use_spec=True, and never max_reasoning_tokens.
    mini_proto = validate.load_local_protocol_manifest("quality_v1_6", "none")
    ed = tmp / "eb_evaldata"
    ed.mkdir(exist_ok=True)
    suite_rows = {
        "gpqa": ([{"problem": "Q?", "solution": "\\boxed{A}"}], "gpqa_v1_60.jsonl"),
        "mmlu_pro": ([{"question_id": "1", "question": "Q?", "options": ["x", "y"], "answer": "A"}], "mmlu_pro_v1_60.jsonl"),
        "ifeval": ([{"key": "1", "prompt": "Say ok", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}], "ifeval_v1_60.jsonl"),
        "livecodebench": ([{"question_id": "1", "question_content": "print 1", "public_test_cases": "[]", "private_test_cases": "[]"}], "livecodebench_v1_60.jsonl"),
    }
    mini_proto["decoding"]["max_tokens"] = {"gpqa": 1111, "mmlu_pro": 2222, "ifeval": 3333, "livecodebench": 4444}
    for sk, (rows, fname) in suite_rows.items():
        raw = ("\n".join(json.dumps(r) for r in rows) + "\n").encode()
        (ed / fname).write_bytes(raw)
        mini_proto["suites"][sk]["total"] = 1
        mini_proto["suites"][sk]["question_file_sha256"] = _sha256_bytes(raw)
        mini_proto["suites"][sk]["task_ids_sha256"] = eval_broad.verify_task_ids_digest(sk, rows, None)
    proto_p = tmp / "mini_proto.json"
    proto_p.write_text(json.dumps(mini_proto), encoding="utf-8")

    sent = []
    def fake_urlopen(req, timeout=None):
        sent.append(json.loads(req.data.decode("utf-8")))
        return _FakeJsonResp({
            "choices": [{"message": {"content": "\\boxed{A}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "completion_tokens_details": {"reasoning_tokens": 0}},
            "timings": {"mode": "tp1-dflash2"},
        })

    with mock.patch.object(sys, "argv", [
        "eval_broad.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--evaldata", str(ed),
        "--protocol", str(proto_p), "--gpqa", "1", "--mmlu-pro", "1", "--ifeval", "1", "--livecodebench", "1",
        "--max-tokens", "99", "--out", str(tmp / "eb_out.json"), "--raw-answers-out", str(tmp / "replies.jsonl"),
    ]), \
         mock.patch.object(eval_broad, "langdetect", object()), \
         mock.patch.object(eval_broad, "nltk", object()), \
         mock.patch.object(eval_broad, "version", side_effect=mini_proto["dependencies"].__getitem__), \
         mock.patch.object(eval_broad, "_nltk_sent_tokenize"), \
         mock.patch.object(eval_broad.urllib.request, "urlopen", side_effect=fake_urlopen):
        eval_broad.main()
    tc.assertEqual([p["max_tokens"] for p in sent], [1111, 2222, 3333, 4444])
    for payload in sent:
        tc.assertIs(payload["use_spec"], True)
        tc.assertNotIn("max_reasoning_tokens", payload)

    sent.clear()
    with mock.patch.object(eval_broad.urllib.request, "urlopen", side_effect=fake_urlopen):
        eval_broad.post_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], reasoning_effort="high")
    tc.assertEqual(len(sent), 1)
    tc.assertIs(sent[0]["use_spec"], True)
    tc.assertNotIn("max_reasoning_tokens", sent[0])

def _p_stage3_temp_and_effort_args(tc: unittest.TestCase, tmp: Path):
    # No fixed per-family effort tables left in sse_reader.py.
    for removed in ("VALID_EFFORTS", "MUSE_EFFORTS", "DEEP_EFFORTS", "allowed_efforts_for_model"):
        tc.assertFalse(hasattr(sse_reader, removed), f"sse_reader should not define {removed}")

    sent = []
    def cap(req, timeout=None):
        sent.append(json.loads(req.data.decode("utf-8")))
        return _FakeSSEResp(_sse_lines())
    with mock.patch.object(sse_reader.urllib.request, "urlopen", side_effect=cap):
        ds1214_head_to_head.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, extra={"reasoning_effort": "none"})
        muse_context_sweep.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, reasoning_effort="none")
    tc.assertEqual([p["temperature"] for p in sent], [0.0, 0.0])

    h2h_base = ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--label", "t", "--out", str(tmp / "x.json"), "--engine-revision", NEW_REV]
    cs_base = ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--out", str(tmp / "y.json"), "--engine-revision", NEW_REV]
    for mod, base in ((ds1214_head_to_head, h2h_base), (muse_context_sweep, cs_base)):
        for extra_args, pat in (
            (["--reasoning-effort", "none", "--max-reasoning-tokens", "100"], r"--max-reasoning-tokens must not be set when --reasoning-effort is 'none'"),
            (["--reasoning-effort", "medium"], r"--max-reasoning-tokens .* is required"),
            (["--reasoning-effort", "medium", "--max-reasoning-tokens", "0"], r"--max-reasoning-tokens .* is required"),
            (["--reasoning-effort", "medium", "--max-reasoning-tokens", "16385"], r"--max-reasoning-tokens .* is required"),
        ):
            with mock.patch.object(sys, "argv", base + extra_args):
                with tc.assertRaisesRegex(ValueError, pat):
                    mod.main()

    # /v1/models supported_reasoning_efforts: missing, non-list, empty, or non-string items stop.
    for bad_entry in (
        {"id": "m", "max_model_len": 36864},
        {"id": "m", "max_model_len": 36864, "supported_reasoning_efforts": None},
        {"id": "m", "max_model_len": 36864, "supported_reasoning_efforts": "none"},
        {"id": "m", "max_model_len": 36864, "supported_reasoning_efforts": {"none": True}},
        {"id": "m", "max_model_len": 36864, "supported_reasoning_efforts": []},
        {"id": "m", "max_model_len": 36864, "supported_reasoning_efforts": [123]},
        {"id": "m", "max_model_len": 36864, "supported_reasoning_efforts": [""]},
        {"id": "m", "max_model_len": 36864, "supported_reasoning_efforts": [True]},
    ):
        for mod, base in ((ds1214_head_to_head, h2h_base), (muse_context_sweep, cs_base)):
            with mock.patch.object(sys, "argv", base), \
                 mock.patch.object(mod.urllib.request, "urlopen", return_value=_FakeJsonResp({"data": [bad_entry]})):
                with tc.assertRaisesRegex(RuntimeError, r"data\.supported_reasoning_efforts must be non-empty list"):
                    mod.main()

    # Effort not in the server's supported_reasoning_efforts stops in both Stage 3 programs without leaking server model/efforts.
    for detected_model, server_effs, bad_eff in (
        ("deepseek-v4.1-flash", ["none", "enabled"], "xhigh"),
        ("deepseek-v4.1-flash", ["none", "enabled"], "medium"),
        ("muse-glimmer-1.5-30b-nvfp4", ["none", "low", "medium", "high", "xhigh"], "enabled"),
        ("SECRET_MODEL_991", ["none", "SECRET_EFFORT_991"], "ultra"),
    ):
        for mod, base in ((ds1214_head_to_head, h2h_base), (muse_context_sweep, cs_base)):
            with mock.patch.object(sys, "argv", [*base, "--reasoning-effort", bad_eff, "--max-reasoning-tokens", "256",
                                                 "--avoid", "59:52-02:00", "--longest-unit-s", "60"]), \
                 mock.patch.object(mod.urllib.request, "urlopen", return_value=_FakeJsonResp({"data": [{"id": detected_model, "max_model_len": 36864, "supported_reasoning_efforts": server_effs}]})):
                with tc.assertRaisesRegex(ValueError, r"--reasoning-effort .* is not supported by the server") as cm:
                    mod.main()
                tc.assertNotIn(detected_model, str(cm.exception))
                for se in server_effs:
                    if se != bad_eff:
                        tc.assertNotIn(se, str(cm.exception))

def _mark_bad_stream(lines: list[bytes], marker: str) -> list[bytes]:
    """Embed marker into a bad SSE stream (in content/reasoning text or failing line) without changing its error kind."""
    out: list[bytes] = []
    injected = False
    m_bytes = marker.encode("utf-8")
    for raw in lines:
        if raw.startswith(b"data: ") or raw.startswith(b"data:"):
            prefix = b"data: " if raw.startswith(b"data: ") else b"data:"
            ending = b"\r\n" if raw.endswith(b"\r\n") else (b"\n" if raw.endswith(b"\n") else (b"\r" if raw.endswith(b"\r") else b""))
            body = raw[len(prefix) : len(raw) - len(ending)]
            if b'"content":"' in body or b'"content": "' in body:
                new_body = body.replace(b'"content":"', b'"content":"' + m_bytes + b' ', 1).replace(b'"content": "', b'"content": "' + m_bytes + b' ', 1)
                out.append(prefix + new_body + ending)
                injected = True
                continue
            if b'"reasoning_content":"' in body or b'"reasoning_content": "' in body:
                new_body = body.replace(b'"reasoning_content":"', b'"reasoning_content":"' + m_bytes + b' ', 1).replace(b'"reasoning_content": "', b'"reasoning_content": "' + m_bytes + b' ', 1)
                out.append(prefix + new_body + ending)
                injected = True
                continue
            if b"error" in body and b'"' in body:
                out.append(prefix + body.replace(b"error", m_bytes + b"_error", 1) + ending)
                injected = True
                continue
            if body.startswith(b"{bad"):
                out.append(prefix + b"{bad_" + m_bytes + ending)
                injected = True
                continue
            if b"\xff" in body:
                out.append(prefix + m_bytes + b" " + body + ending)
                injected = True
                continue
        if raw.startswith(b"event:"):
            out.append(raw.replace(b"error", m_bytes, 1) if b"error" in raw else (b"event: " + m_bytes + b"\n"))
            injected = True
            continue
        if raw.startswith(b":") and b"\r" in raw:
            out.append(raw.replace(b"keep-alive", m_bytes, 1) if b"keep-alive" in raw else (b":" + m_bytes + raw[1:]))
            injected = True
            continue
        if raw.startswith(b": "):
            out.append(b": " + m_bytes + b" " + raw[2:])
            injected = True
            continue
        out.append(raw)
    if not injected:
        # Insert marker into the first non-empty line (or append a marker comment/line after [DONE] or in first data JSON).
        for idx, raw in enumerate(out):
            if raw == b"   \n":
                out[idx] = b"   " + m_bytes + b"\n"
                injected = True
                break
            if raw.startswith(b"data: ") and raw.rstrip(b"\r\n") != b"data: [DONE]":
                ending = b"\r\n" if raw.endswith(b"\r\n") else (b"\n" if raw.endswith(b"\n") else b"")
                body = raw[6 : len(raw) - len(ending)]
                if b'"spark-stream"' in body:
                    out[idx] = b"data: " + body.replace(b'"spark-stream"', b'"' + m_bytes + b'"', 1) + ending
                    injected = True
                    break
                if b'{"' in body:
                    out[idx] = b"data: " + body.replace(b'{"', b'{"' + m_bytes + b'":1,"', 1) if b"unknown" in body else b"data: " + body.replace(b"1", b"1", 1) + ending
                    if m_bytes in out[idx]:
                        injected = True
                        break
            if b"\xff" in raw:
                out[idx] = m_bytes + raw
                injected = True
                break
        if not injected:
            # Put marker inside a harmless SSE comment before the failing line (or inside an id string).
            if out and out[0] == b"\n":
                # Leading empty line fails on line 1, so put marker in line 2 (which is still in the stream).
                out.append(b": " + m_bytes + b"\n")
            else:
                out = [b": " + m_bytes + b"\n", b"\n"] + out
    return out


def _p_sse_reader_contract(tc: unittest.TestCase, tmp: Path):
    # 0. The SSE stream rule stands word for word the same in bench/sse_reader.py's header and bench/TESTING_PROTOCOL.md.
    header_rule = " ".join((sse_reader.__doc__ or "").split("\n\n", 1)[1].split())
    tc.assertIn("If our server gets a new field one day, the reader changes in the same PR.", header_rule)
    _, prog_claims = parse_protocol_table()
    sse_claim = next(c for c in prog_claims if c.startswith("`bench/sse_reader.py`"))
    doc_rule = sse_claim.split("accepts only streams matching this rule: ", 1)[1]
    tc.assertEqual(header_rule, doc_rule)

    def _ev(obj: dict) -> list[bytes]:
        return [f"data: {json.dumps(obj)}\n".encode("utf-8"), b"\n"]

    def _raw(s: str) -> bytes:
        return f"data: {s}\n".encode("utf-8")

    base_ev = {"id": "spark-stream", "object": "chat.completion.chunk", "model": "m"}
    valid_usage = _full_usage(prompt_tokens=100, completion_tokens=32, rt=0, cached_tokens=0)
    valid_timings = _full_timings(prompt_tokens=100, cached_prefix_tokens=0, completion_tokens=32, prefill_ms=20.0)
    tok_ev = _ev({**base_ev, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]})
    done_ev = _ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": valid_timings})
    done_term = [b"data: [DONE]\n", b"\n"]

    # 1. Exact good streams from both Fuego servers (server.rs StreamItem::Done; ds_server.rs:2231)
    #    plus comments before/between events (including between LAST and [DONE]) and allow_empty_completion=True.
    muse_server_stream = [
        b": keep-alive-text\n",
        b"\n",
        *_ev({"id": "spark-stream", "object": "chat.completion.chunk", "model": "muse-glimmer-1.5-30b-nvfp4", "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}]}),
        *_ev({
            "id": "spark-stream", "object": "chat.completion.chunk", "model": "muse-glimmer-1.5-30b-nvfp4",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 32, "total_tokens": 132, "prompt_tokens_details": {"cached_tokens": 68}, "completion_tokens_details": {"reasoning_tokens": 0}},
            "timings": {"prompt_tokens": 100, "cached_prefix_tokens": 68, "completion_tokens": 32, "prefill_ms": 20.5, "decode_ms": 250.0, "tok_per_sec": 128.0, "rounds": 10, "avg_tok_per_round": 3.2, "draft_ms_avg": 2.0, "verify_ms_avg": 12.0, "saguaro_hits": 5, "saguaro_misses": 1, "mode": "tp1-dflash2"},
        }),
        b": keep-alive-text\n",
        b"\n",
        *done_term,
    ]
    muse_think_stream = [
        *_ev({"id": "spark-stream", "object": "chat.completion.chunk", "model": "muse-glimmer-1.5-30b-nvfp4", "choices": [{"index": 0, "delta": {"reasoning_content": "step"}, "finish_reason": None}]}),
        *_ev({"id": "spark-stream", "object": "chat.completion.chunk", "model": "muse-glimmer-1.5-30b-nvfp4", "choices": [{"index": 0, "delta": {"content": "answer"}, "finish_reason": None}]}),
        *_ev({
            "id": "spark-stream", "object": "chat.completion.chunk", "model": "muse-glimmer-1.5-30b-nvfp4",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 32, "total_tokens": 161, "prompt_tokens_details": {"cached_tokens": 68}, "completion_tokens_details": {"reasoning_tokens": 9}},
            "timings": {"prompt_tokens": 120, "cached_prefix_tokens": 68, "completion_tokens": 43, "prefill_ms": 30.0, "decode_ms": 300.0, "tok_per_sec": 143.3, "rounds": 15, "avg_tok_per_round": 2.87, "draft_ms_avg": 2.5, "verify_ms_avg": 11.0, "saguaro_hits": 4, "saguaro_misses": 1, "mode": "tp1-dflash2"},
        }),
        *done_term,
    ]
    ds_server_stream = [
        *_ev({"id": "chatcmpl-fuego-ds-1700000000000", "object": "chat.completion.chunk", "model": "deepseek-v4.1-flash", "choices": [{"index": 0, "delta": {"reasoning_content": "step"}, "finish_reason": None}]}),
        *_ev({"id": "chatcmpl-fuego-ds-1700000000000", "object": "chat.completion.chunk", "model": "deepseek-v4.1-flash", "choices": [{"index": 0, "delta": {"content": "answer"}, "finish_reason": None}]}),
        *_ev({
            "id": "chatcmpl-fuego-ds-1700000000000", "object": "chat.completion.chunk", "model": "deepseek-v4.1-flash",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 32, "total_tokens": 161, "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 9}},
            "timings": {"prompt_tokens": 120, "cached_prefix_tokens": 0, "completion_tokens": 41, "prefill_ms": 30.0, "decode_ms": 300.0, "tok_per_sec": 173.3, "rounds": 15, "avg_tok_per_round": 3.47, "draft_ms_avg": 2.5, "verify_ms_avg": 11.0, "saguaro_hits": 0, "saguaro_misses": 0, "mode": "ds1214-tp4-switch-dspark"},
        }),
        *done_term,
    ]
    m_res = sse_reader.read_sse_stream(muse_server_stream, model="muse-glimmer-1.5-30b-nvfp4", max_tokens=256, reasoning_effort="none")
    tc.assertEqual((m_res["prompt_tokens"], m_res["completion_tokens"], m_res["reasoning_tokens"], m_res["finish_reason"], m_res["_text"]), (100, 32, 0, "stop", "Hello"))
    mt_res = sse_reader.read_sse_stream(muse_think_stream, model="muse-glimmer-1.5-30b-nvfp4", max_tokens=256, reasoning_effort="medium", max_reasoning_tokens=512)
    tc.assertEqual((mt_res["prompt_tokens"], mt_res["completion_tokens"], mt_res["reasoning_tokens"], mt_res["timings"]["completion_tokens"], mt_res["_text"]), (120, 32, 9, 43, "answer"))
    d_res = sse_reader.read_sse_stream(ds_server_stream, model="deepseek-v4.1-flash", max_tokens=256, reasoning_effort="enabled", max_reasoning_tokens=512)
    tc.assertEqual((d_res["prompt_tokens"], d_res["completion_tokens"], d_res["reasoning_tokens"], d_res["timings"]["completion_tokens"], d_res["finish_reason"], d_res["_text"]), (120, 32, 9, 41, "stop", "answer"))
    empty_ok = sse_reader.read_sse_stream(
        [*_ev({
            **base_ev,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": _full_usage(prompt_tokens=10, completion_tokens=0, rt=0, cached_tokens=0),
            "timings": _full_timings(prompt_tokens=10, cached_prefix_tokens=0, completion_tokens=1),
        }), *done_term],
        model="m", max_tokens=16, reasoning_effort="none", allow_empty_completion=True,
    )
    tc.assertEqual(empty_ok["completion_tokens"], 0)

    # Good streams at the exact budget limit, with and without thinking (and with uncounted header/EOS tokens).
    at_limit_off = sse_reader.read_sse_stream(
        _sse_lines(prompt_tokens=100, completion_tokens=256, rt=0, timings_completion_tokens=256),
        model="m", max_tokens=256, reasoning_effort="none",
    )
    tc.assertEqual(at_limit_off["timings"]["completion_tokens"], 256)
    at_limit_off_hdr = sse_reader.read_sse_stream(
        _sse_lines(prompt_tokens=100, completion_tokens=250, rt=0, timings_completion_tokens=256),
        model="m", max_tokens=256, reasoning_effort="none",
    )
    tc.assertEqual(at_limit_off_hdr["timings"]["completion_tokens"], 256)
    at_limit_think = sse_reader.read_sse_stream(
        _sse_lines(prompt_tokens=100, completion_tokens=200, rt=120, timings_completion_tokens=320),
        model="m", max_tokens=256, reasoning_effort="enabled", max_reasoning_tokens=64,
    )
    tc.assertEqual(at_limit_think["timings"]["completion_tokens"], 320)
    at_limit_think_hdr = sse_reader.read_sse_stream(
        _sse_lines(prompt_tokens=100, completion_tokens=180, rt=100, timings_completion_tokens=320),
        model="m", max_tokens=256, reasoning_effort="medium", max_reasoning_tokens=64,
    )
    tc.assertEqual(at_limit_think_hdr["timings"]["completion_tokens"], 320)

    # CRLF line endings and data: with zero leading space.
    crlf_stream = [
        b": keep-alive\r\n",
        b"\r\n",
        f'data:{json.dumps({**base_ev, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]})}\r\n'.encode("utf-8"),
        b"\r\n",
        f'data: {json.dumps({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": valid_timings})}\r\n'.encode("utf-8"),
        b"\r\n",
        b"data:[DONE]\r\n",
        b"\r\n",
    ]
    c_res = sse_reader.read_sse_stream(crlf_stream, model="m", max_tokens=256, reasoning_effort="none")
    tc.assertEqual(c_res["timings"], valid_timings)
    tc.assertEqual(set(sse_reader.KNOWN_TIMINGS_FIELDS), set(validate.ARTIFACT_SCHEMAS["timings"]))

    # 2. ONE table of bad streams against the single reader, each with its exact refusal message.
    bad_streams: list[tuple[str, list[bytes], dict, str]] = [
        # Event framing rules
        ("two data lines without empty line between them", [tok_ev[0], done_ev[0], b"\n", *done_term], {}, r"expected empty line after SSE data line"),
        ("LAST and [DONE] without empty line between them", [*tok_ev, done_ev[0], *done_term], {}, r"expected empty line after SSE data line"),
        ("comment without empty line behind it", [b": keep-alive\n", *tok_ev, *done_ev, *done_term], {}, r"expected empty line after SSE comment line"),
        ("leading empty line", [b"\n", *tok_ev, *done_ev, *done_term], {}, r"unexpected empty line in SSE stream"),
        ("double empty line between events", [*tok_ev, b"\n", *done_ev, *done_term], {}, r"unexpected empty line in SSE stream"),
        ("[DONE] missing trailing empty line", [*tok_ev, *done_ev, b"data: [DONE]\n"], {}, r"unterminated SSE data \(missing trailing empty line\)"),
        ("extra empty line after [DONE] event", [*tok_ev, *done_ev, *done_term, b"\n"], {}, r"unexpected SSE line after \[DONE\]"),
        ("unterminated [DONE] without LF", [*tok_ev, *done_ev, b"data: [DONE]"], {}, r"unterminated SSE line"),
        # Closed-key rules: event, choice, delta, usage, timings
        ("timings.reasoning_tokens unknown key", _sse_lines(extra_timings={"reasoning_tokens": 40}), {}, r"timings has unknown key"),
        ("timings debug_secret unknown key", _sse_lines(extra_timings={"debug_secret": "drop-me"}), {}, r"timings has unknown key"),
        ("timings missing field decode_ms", _sse_lines(drop_timings=("decode_ms",)), {}, r"timings missing required field decode_ms"),
        ("usage.reasoning_tokens unknown key (conflicting)", _sse_lines(extra_usage={"reasoning_tokens": 40}), {}, r"usage has unknown key"),
        ("usage.reasoning_tokens unknown key (equal)", _sse_lines(extra_usage={"reasoning_tokens": 0}), {}, r"usage has unknown key"),
        ("usage.prompt_tokens_details unknown key", _sse_lines(usage_ptd={"cached_tokens": 0, "extra": 1}), {}, r"usage\.prompt_tokens_details has unknown key"),
        ("usage.completion_tokens_details unknown key", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {**valid_usage, "completion_tokens_details": {"reasoning_tokens": 0, "extra": 1}}, "timings": valid_timings}), *done_term], {}, r"usage\.completion_tokens_details has unknown key"),
        ("event unknown top-level key created", [*_ev({**base_ev, "created": 123, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]}), *done_ev, *done_term], {}, r"event has unknown key"),
        ("event missing id", [*_ev({"object": "chat.completion.chunk", "model": "m", "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]}), *done_ev, *done_term], {}, r"event missing required field id"),
        ("event missing object", [*_ev({"id": "spark-stream", "model": "m", "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]}), *done_ev, *done_term], {}, r"event missing required field object"),
        ("event missing model", [*_ev({"id": "spark-stream", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]}), *done_ev, *done_term], {}, r"event missing required field model"),
        ("event empty id", _sse_lines(ev_id=""), {}, r"event\.id must be non-empty str"),
        ("event wrong object", _sse_lines(ev_object="chat.completion"), {}, r"event\.object must be 'chat\.completion\.chunk'"),
        ("event wrong model", _sse_lines(model="other-model"), {}, r"event\.model mismatch"),
        ("choice missing index", [*_ev({**base_ev, "choices": [{"delta": {"content": "ok"}, "finish_reason": None}]}), *done_ev, *done_term], {}, r"choice missing required field index"),
        ("choice missing delta", [*_ev({**base_ev, "choices": [{"index": 0, "finish_reason": None}]}), *done_ev, *done_term], {}, r"choice missing required field delta"),
        ("choice unknown key", [*_ev({**base_ev, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None, "logprobs": None}]}), *done_ev, *done_term], {}, r"choice has unknown key"),
        ("TEXT empty delta", [*_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": None}]}), *done_ev, *done_term], {}, r"TEXT choice\.delta must not be empty"),
        ("TEXT delta both content and reasoning_content", [*_ev({**base_ev, "choices": [{"index": 0, "delta": {"content": "ok", "reasoning_content": "step"}, "finish_reason": None}]}), *done_ev, *done_term], {"reasoning_effort": "medium", "max_reasoning_tokens": 512}, r"TEXT choice\.delta must have exactly one of content or reasoning_content"),
        ("TEXT delta unknown key", [*_ev({**base_ev, "choices": [{"index": 0, "delta": {"tool_calls": []}, "finish_reason": None}]}), *done_ev, *done_term], {}, r"TEXT choice\.delta has unknown key"),
        ("TEXT delta non-string content", [*_ev({**base_ev, "choices": [{"index": 0, "delta": {"content": 123}, "finish_reason": None}]}), *done_ev, *done_term], {}, r"choice\.delta\.content must be str"),
        ("LAST delta non-empty content", _sse_lines(last_delta={"content": "late"}), {}, r"LAST choice\.delta must be empty"),
        ("LAST delta empty string content", _sse_lines(last_delta={"content": ""}), {}, r"LAST choice\.delta must be empty"),
        # Split-usage, null usage/timings/error, missing timings, zero choices, missing finish_reason
        ("split-usage stream (formerly accepted)", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}), *_ev({**base_ev, "choices": [], "usage": valid_usage, "timings": valid_timings}), *done_term], {}, r"LAST event missing required field timings"),
        ("stream without timings in LAST", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage}), *done_term], {}, r"LAST event missing required field timings"),
        ("LAST with timings: null", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": None}), *done_term], {}, r"timings must be dict"),
        ("LAST with usage: null", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": None, "timings": valid_timings}), *done_term], {}, r"usage must be dict"),
        ("TEXT with usage: null", [*_ev({**base_ev, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}], "usage": None}), *done_ev, *done_term], {}, r"unexpected usage in TEXT event"),
        ("TEXT with timings: null", [*_ev({**base_ev, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}], "timings": None}), *done_ev, *done_term], {}, r"unexpected timings in TEXT event"),
        ("TEXT with error: null", [*_ev({**base_ev, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}], "error": None}), *done_ev, *done_term], {}, r"event has unknown key"),
        ("LAST with error: null", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": valid_timings, "error": None}), *done_term], {}, r"event has unknown key"),
        ("zero choices in TEXT", [*_ev({**base_ev, "choices": []}), *done_ev, *done_term], {}, r"event\.choices must be list of length 1"),
        ("missing finish_reason key in TEXT", [*_ev({**base_ev, "choices": [{"index": 0, "delta": {"content": "ok"}}]}), *done_ev, *done_term], {}, r"choice missing required field finish_reason"),
        # Event id consistency across stream
        ("event.id changes between TEXT and LAST", [*tok_ev, *_ev({**base_ev, "id": "other-stream", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": valid_timings}), *done_term], {}, r"event\.id mismatch"),
        # Timings field validation
        ("non-string timings.mode", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": {**valid_timings, "mode": 7}}), *done_term], {}, r"timings\.mode must match"),
        ("empty string timings.mode", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": {**valid_timings, "mode": ""}}), *done_term], {}, r"timings\.mode must match"),
        ("uppercase timings.mode", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": {**valid_timings, "mode": "TP1-dflash2"}}), *done_term], {}, r"timings\.mode must match"),
        ("spaces in timings.mode", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": {**valid_timings, "mode": "tp1 dflash2"}}), *done_term], {}, r"timings\.mode must match"),
        ("overlong timings.mode (>40 chars)", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": {**valid_timings, "mode": "a" * 41}}), *done_term], {}, r"timings\.mode must match"),
        ("unknown family timings.mode", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": {**valid_timings, "mode": "other-mode"}}), *done_term], {}, r"timings\.mode has unknown family"),
        ("tp0 timings.mode rejected", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": {**valid_timings, "mode": "tp0-dflash2"}}), *done_term], {}, r"timings\.mode has unknown family"),
        ("bare ds1214- timings.mode rejected", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": {**valid_timings, "mode": "ds1214-"}}), *done_term], {}, r"timings\.mode has unknown family"),
        ("bare tp1- timings.mode rejected", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": {**valid_timings, "mode": "tp1-"}}), *done_term], {}, r"timings\.mode has unknown family"),
        ("bool timings.cached_prefix_tokens", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": {**valid_timings, "cached_prefix_tokens": True}}), *done_term], {}, r"timings\.cached_prefix_tokens must be non-negative int"),
        ("negative timings.prefill_ms", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": {**valid_timings, "prefill_ms": -1.0}}), *done_term], {}, r"timings\.prefill_ms must be finite non-negative number"),
        # Line, encoding, and JSON rules
        ("bare CR inside comment hiding event line", [b": keep-alive\revent: error\n", b"\n", *tok_ev, *done_ev, *done_term], {}, r"bare CR in SSE line"),
        ("CR-only line ending on data line", [b'data: {"choices":[]}\r', b"\n", *done_term], {}, r"bare CR in SSE line"),
        ("CR-only line ending on [DONE]", [*tok_ev, *done_ev, b"data: [DONE]\r", b"\n"], {}, r"bare CR in SSE line"),
        ("bare CR before CRLF", [b": ok\r\r\n", b"\r\n", *tok_ev, *done_ev, *done_term], {}, r"bare CR in SSE line"),
        ("non-breaking space after 'data: '", ['data: \u00a0{"choices":[]}\n'.encode("utf-8"), b"\n", *done_term], {}, r"malformed JSON in SSE data line"),
        ("non-breaking space directly after 'data:'", ['data:\u00a0{"choices":[]}\n'.encode("utf-8"), b"\n", *done_term], {}, r"malformed JSON in SSE data line"),
        ("trailing non-breaking space after JSON", ['data: {"choices":[]}\u00a0\n'.encode("utf-8"), b"\n", *done_term], {}, r"malformed JSON in SSE data line"),
        ("trailing space on [DONE]", [*tok_ev, *done_ev, b"data: [DONE] \n", b"\n"], {}, r"expected \[DONE\] after LAST SSE event"),
        ("two spaces before [DONE]", [*tok_ev, *done_ev, b"data:  [DONE]\n", b"\n"], {}, r"expected \[DONE\] after LAST SSE event"),
        ("unexpected event: line", [b"event: error\n", b"\n", *tok_ev, *done_ev, *done_term], {}, r"unexpected SSE line"),
        ("whitespace-only non-empty line", [b"   \n", *tok_ev, *done_ev, *done_term], {}, r"unexpected SSE line"),
        ("bad UTF-8 bytes", [b"data: \xff\xfe\n", b"\n", *done_term], {}, r"invalid UTF-8 in SSE stream"),
        ("bad UTF-8 after [DONE]", [*tok_ev, *done_ev, *done_term, b"\xff\n"], {}, r"invalid UTF-8 in SSE stream"),
        ("malformed JSON", [b"data: {bad\n", b"\n", *done_term], {}, r"malformed JSON in SSE data line"),
        ("non-object JSON", [b"data: [1,2]\n", b"\n", *done_term], {}, r"event must be dict"),
        ("repeated finish_reason key in one event", [*tok_ev, _raw('{"id":"spark-stream","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"error","finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":32,"total_tokens":132,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":0}},"timings":{"mode":"tp1-dflash2"}}'), b"\n", *done_term], {}, r"duplicate JSON key in SSE data line"),
        ("repeated completion_tokens key in one event", [*tok_ev, _raw('{"id":"spark-stream","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":900,"completion_tokens":2,"total_tokens":102,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":0}},"timings":{"mode":"tp1-dflash2"}}'), b"\n", *done_term], {}, r"duplicate JSON key in SSE data line"),
        ("error object between text and end", [*tok_ev, *_ev({"error": {"message": "server failed"}}), *done_ev, *done_term], {}, r"event has unknown key"),
        ("two choices in one event", [*_ev({**base_ev, "choices": [{"index": 0, "delta": {"content": "a"}, "finish_reason": None}, {"index": 1, "delta": {"content": "b"}, "finish_reason": None}]}), *done_ev, *done_term], {}, r"event\.choices must be list of length 1"),
        ("non-zero choice index", [*_ev({**base_ev, "choices": [{"index": 1, "delta": {"content": "a"}, "finish_reason": None}]}), *done_ev, *done_term], {}, r"choice\.index must be 0"),
        ("1e309 float overflow", [*tok_ev, _raw('{"id":"spark-stream","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":32,"total_tokens":132,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":0}},"timings":{"prefill_ms":1e309}}'), b"\n", *done_term], {}, r"non-finite float in SSE data line"),
        ("-1e309 negative float overflow", [*tok_ev, _raw('{"id":"spark-stream","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":32,"total_tokens":132,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":0}},"timings":{"prefill_ms":-1e309}}'), b"\n", *done_term], {}, r"non-finite float in SSE data line"),
        ("NaN constant", [b'data: {"timings":{"prefill_ms":NaN}}\n', b"\n", *done_term], {}, r"non-standard JSON constant in SSE data line"),
        ("Infinity constant", [b'data: {"timings":{"prefill_ms":Infinity}}\n', b"\n", *done_term], {}, r"non-standard JSON constant in SSE data line"),
        ("-Infinity constant", [b'data: {"timings":{"prefill_ms":-Infinity}}\n', b"\n", *done_term], {}, r"non-standard JSON constant in SSE data line"),
        ("error then stop finish_reason", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}], "usage": valid_usage, "timings": valid_timings}), *done_ev, *done_term], {}, r"choice\.finish_reason invalid"),
        ("length then stop finish_reason", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}], "usage": valid_usage, "timings": valid_timings}), *done_ev, *done_term], {}, r"expected \[DONE\] after LAST SSE event"),
        ("duplicate equal finish_reason", [*tok_ev, *done_ev, *done_ev, *done_term], {}, r"expected \[DONE\] after LAST SSE event"),
        ("missing LAST event before [DONE]", [*tok_ev, *done_term], {}, r"missing LAST event before \[DONE\]"),
        ("empty string finish_reason", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": ""}], "usage": valid_usage, "timings": valid_timings}), *done_term], {}, r"choice\.finish_reason invalid"),
        ("non-string finish_reason", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": 123}], "usage": valid_usage, "timings": valid_timings}), *done_term], {}, r"choice\.finish_reason invalid"),
        ("usage in TEXT before LAST", [*_ev({**base_ev, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}], "usage": valid_usage}), *done_ev, *done_term], {}, r"unexpected usage in TEXT event"),
        ("two equal usage objects", [*tok_ev, *done_ev, *_ev({**base_ev, "choices": [], "usage": valid_usage}), *done_term], {}, r"expected \[DONE\] after LAST SSE event"),
        ("missing usage in LAST", [*tok_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "timings": valid_timings}), *done_term], {}, r"LAST event missing required field usage"),
        ("timings in TEXT before LAST", [*_ev({**base_ev, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}], "timings": valid_timings}), *done_ev, *done_term], {}, r"unexpected timings in TEXT event"),
        ("two equal timings objects", [*tok_ev, *done_ev, *_ev({**base_ev, "choices": [], "timings": valid_timings}), *done_term], {}, r"expected \[DONE\] after LAST SSE event"),
        ("text after LAST", [*tok_ev, *done_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {"content": "late"}, "finish_reason": None}]}), *done_term], {}, r"expected \[DONE\] after LAST SSE event"),
        ("reasoning after LAST", [*tok_ev, *done_ev, *_ev({**base_ev, "choices": [{"index": 0, "delta": {"reasoning_content": "late"}, "finish_reason": None}]}), *done_term], {"reasoning_effort": "medium", "max_reasoning_tokens": 512}, r"expected \[DONE\] after LAST SSE event"),
        ("no [DONE]", [*tok_ev, *done_ev], {}, r"prematurely without \[DONE\]"),
        ("duplicate [DONE]", [*tok_ev, *done_ev, *done_term, *done_term], {}, r"unexpected SSE line after \[DONE\]"),
        ("data behind [DONE]", [*tok_ev, *done_ev, *done_term, *_ev({**base_ev, "choices": []})], {}, r"unexpected SSE line after \[DONE\]"),
        ("comment behind [DONE]", [*tok_ev, *done_ev, *done_term, b": trailing\n", b"\n"], {}, r"unexpected SSE line after \[DONE\]"),
        ("garbage behind [DONE]", [*tok_ev, *done_ev, *done_term, b"trailing\n"], {}, r"unexpected SSE line after \[DONE\]"),
        ("zero visible tokens on measured request", [*_ev({**base_ev, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": valid_usage, "timings": valid_timings}), *done_term], {}, r"no visible content tokens received"),
        ("missing prompt_tokens with timings fallback present", _sse_lines(prompt_tokens="__MISSING__", timings_prompt_tokens=100), {}, r"usage missing required field prompt_tokens"),
        ("null prompt_tokens with timings fallback present", _sse_lines(prompt_tokens=None, timings_prompt_tokens=100, rt=40), {"reasoning_effort": "medium", "max_reasoning_tokens": 512}, r"usage\.prompt_tokens must be positive int"),
        ("zero prompt_tokens", _sse_lines(prompt_tokens=0, timings_prompt_tokens=100), {}, r"usage\.prompt_tokens must be positive int"),
        ("bool prompt_tokens", _sse_lines(prompt_tokens=True, timings_prompt_tokens=100), {}, r"usage\.prompt_tokens must be positive int"),
        ("missing completion_tokens with timings fallback present", _sse_lines(completion_tokens="__MISSING__", timings_completion_tokens=300), {}, r"usage missing required field completion_tokens"),
        ("null completion_tokens with timings fallback present", _sse_lines(completion_tokens=None, timings_completion_tokens=300, rt=40), {"reasoning_effort": "medium", "max_reasoning_tokens": 512}, r"usage\.completion_tokens out of range or wrong type"),
        ("zero completion_tokens", _sse_lines(completion_tokens=0, timings_completion_tokens=300), {}, r"usage\.completion_tokens out of range or wrong type"),
        ("bool completion_tokens", _sse_lines(completion_tokens=True, timings_completion_tokens=300), {}, r"usage\.completion_tokens out of range or wrong type"),
        ("missing reasoning_tokens", _sse_lines(rt="__MISSING__"), {}, r"usage missing required field completion_tokens_details"),
        ("negative reasoning_tokens", _sse_lines(rt=-1), {}, r"usage\.completion_tokens_details\.reasoning_tokens must be non-negative int"),
        ("bool reasoning_tokens", _sse_lines(rt=False), {}, r"usage\.completion_tokens_details\.reasoning_tokens must be non-negative int"),
        ("reasoning_content when effort=none", _sse_lines(reasoning_content="thought"), {"reasoning_effort": "none"}, r"unexpected reasoning_content in choice\.delta while reasoning_effort is none"),
        ("empty reasoning_content key when effort=none", _sse_lines(reasoning_content=""), {"reasoning_effort": "none"}, r"unexpected reasoning_content in choice\.delta while reasoning_effort is none"),
        ("null reasoning_content key when effort=none", _sse_lines(reasoning_content=None), {"reasoning_effort": "none"}, r"unexpected reasoning_content in choice\.delta while reasoning_effort is none"),
        ("empty reasoning_content key in LAST delta when effort=none", _sse_lines(last_delta={"reasoning_content": ""}), {"reasoning_effort": "none"}, r"LAST choice\.delta must be empty"),
        ("null reasoning_content key in LAST delta when effort=none", _sse_lines(last_delta={"reasoning_content": None}), {"reasoning_effort": "none"}, r"LAST choice\.delta must be empty"),
        ("non-zero reasoning_tokens when effort=none", _sse_lines(rt=4), {"reasoning_effort": "none"}, r"usage\.completion_tokens_details\.reasoning_tokens must be 0 when reasoning_effort is none"),
        ("Thinking On over budget", _sse_lines(completion_tokens=40, rt=100), {"max_tokens": 32, "reasoning_effort": "medium", "max_reasoning_tokens": 64}, r"timings\.completion_tokens exceeds token budget"),
        ("timings.completion_tokens exceeds max_tokens without thinking", _sse_lines(prompt_tokens=100, completion_tokens=256, rt=0, timings_completion_tokens=300), {"max_tokens": 256, "reasoning_effort": "none"}, r"timings\.completion_tokens exceeds token budget"),
        ("timings.completion_tokens exceeds max_tokens + max_reasoning_tokens with thinking", _sse_lines(prompt_tokens=100, completion_tokens=200, rt=100, timings_completion_tokens=321), {"max_tokens": 256, "reasoning_effort": "enabled", "max_reasoning_tokens": 64}, r"timings\.completion_tokens exceeds token budget"),
        # LAST usage/timings cross-checks: one bad stream per equation with two values each valid alone
        ("usage.prompt_tokens != timings.prompt_tokens", _sse_lines(prompt_tokens=100, timings_prompt_tokens=99), {}, r"usage\.prompt_tokens disagrees with timings\.prompt_tokens"),
        ("usage.prompt_tokens_details.cached_tokens != timings.cached_prefix_tokens", _sse_lines(prompt_tokens=100, usage_cached=68, cached_prefix_tokens=0), {}, r"usage\.prompt_tokens_details\.cached_tokens disagrees with timings\.cached_prefix_tokens"),
        ("usage.total_tokens != prompt + completion + reasoning (none)", _sse_lines(prompt_tokens=100, completion_tokens=32, rt=0, total_tokens=133), {}, r"usage\.total_tokens disagrees with prompt_tokens \+ completion_tokens \+ reasoning_tokens"),
        ("usage.total_tokens != prompt + completion + reasoning (thinking)", _sse_lines(prompt_tokens=100, completion_tokens=32, rt=9, total_tokens=132, timings_completion_tokens=41), {"max_tokens": 64, "reasoning_effort": "enabled", "max_reasoning_tokens": 64}, r"usage\.total_tokens disagrees with prompt_tokens \+ completion_tokens \+ reasoning_tokens"),
        ("completion_tokens + reasoning_tokens > timings.completion_tokens", _sse_lines(prompt_tokens=100, completion_tokens=32, rt=9, timings_completion_tokens=40), {"max_tokens": 64, "reasoning_effort": "enabled", "max_reasoning_tokens": 64}, r"usage completion_tokens \+ reasoning_tokens exceeds timings\.completion_tokens"),
        ("DeepSeek completion_tokens + reasoning_tokens < timings.completion_tokens (32 + 9 vs 43)", _sse_lines(prompt_tokens=100, completion_tokens=32, rt=9, timings_completion_tokens=43, mode="ds1214-tp4-switch-dspark"), {"max_tokens": 64, "reasoning_effort": "enabled", "max_reasoning_tokens": 64}, r"usage completion_tokens \+ reasoning_tokens disagrees with timings\.completion_tokens"),
        ("DeepSeek completion_tokens + reasoning_tokens > timings.completion_tokens", _sse_lines(prompt_tokens=100, completion_tokens=32, rt=9, timings_completion_tokens=40, mode="ds1214-tp4-switch-dspark"), {"max_tokens": 64, "reasoning_effort": "enabled", "max_reasoning_tokens": 64}, r"usage completion_tokens \+ reasoning_tokens disagrees with timings\.completion_tokens"),
        ("DeepSeek Off completion_tokens != timings.completion_tokens", _sse_lines(prompt_tokens=100, completion_tokens=32, rt=0, timings_completion_tokens=33, mode="ds1214-tp4-switch-dspark"), {"max_tokens": 64, "reasoning_effort": "none"}, r"usage completion_tokens \+ reasoning_tokens disagrees with timings\.completion_tokens"),
        ("cached_tokens > prompt_tokens", _sse_lines(prompt_tokens=100, usage_cached=101, cached_prefix_tokens=101), {}, r"usage\.prompt_tokens_details\.cached_tokens exceeds usage\.prompt_tokens"),
        # Required LAST usage/timings fields and exact whole-number checks
        ("missing usage.prompt_tokens_details", _sse_lines(usage_ptd="__MISSING__"), {}, r"usage missing required field prompt_tokens_details"),
        ("null usage.prompt_tokens_details", _sse_lines(usage_ptd=None), {}, r"usage\.prompt_tokens_details must be dict"),
        ("missing usage.prompt_tokens_details.cached_tokens", _sse_lines(usage_ptd={}), {}, r"usage\.prompt_tokens_details missing required field cached_tokens"),
        ("bool usage.prompt_tokens_details.cached_tokens", _sse_lines(usage_cached=False), {}, r"usage\.prompt_tokens_details\.cached_tokens must be non-negative int"),
        ("float usage.prompt_tokens_details.cached_tokens", _sse_lines(usage_cached=0.0), {}, r"usage\.prompt_tokens_details\.cached_tokens must be non-negative int"),
        ("missing usage.total_tokens", _sse_lines(total_tokens="__MISSING__"), {}, r"usage missing required field total_tokens"),
        ("bool usage.total_tokens", _sse_lines(total_tokens=True), {}, r"usage\.total_tokens must be non-negative int"),
        ("float usage.total_tokens", _sse_lines(total_tokens=132.0), {}, r"usage\.total_tokens must be non-negative int"),
        ("missing timings.prompt_tokens", _sse_lines(timings_prompt_tokens="__MISSING__"), {}, r"timings missing required field prompt_tokens"),
        ("missing timings.cached_prefix_tokens", _sse_lines(cached_prefix_tokens="__MISSING__", usage_cached=0), {}, r"timings missing required field cached_prefix_tokens"),
        ("missing timings.completion_tokens", _sse_lines(timings_completion_tokens="__MISSING__"), {}, r"timings missing required field completion_tokens"),
    ]
    marker = "FUEGO_CANARY_NO_LEAK_74921"
    for name, lines, kw, pat in bad_streams:
        opts = {"model": "m", "max_tokens": 32, "reasoning_effort": "none"}
        opts.update(kw)
        with tc.subTest(bad_stream=name):
            with tc.assertRaisesRegex(RuntimeError, pat):
                sse_reader.read_sse_stream(lines, **opts)
        # Every bad stream once with a marker word: must not appear in message, traceback, or stdout/stderr.
        marked = _mark_bad_stream(lines, marker)
        tc.assertIn(marker.encode("utf-8"), b"".join(marked), f"marker not injected into {name}")
        with tc.subTest(bad_stream_no_leak=name):
            out_buf, err_buf = io.StringIO(), io.StringIO()
            tb_text = ""
            err_msg = ""
            cause = "UNSET"
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                try:
                    sse_reader.read_sse_stream(marked, **opts)
                except RuntimeError as exc:
                    err_msg = str(exc)
                    cause = exc.__cause__
                    tb_text = traceback.format_exc()
                else:
                    tc.fail(f"Expected RuntimeError for marked bad stream: {name}")
            tc.assertRegex(err_msg, pat)
            tc.assertIsNone(cause)
            tc.assertNotIn(marker, err_msg)
            tc.assertNotIn(marker, tb_text)
            tc.assertNotIn(marker, out_buf.getvalue())
            tc.assertNotIn(marker, err_buf.getvalue())

    # Marker non-leakage in detect_model_info, eval_fuego.py, and Stage 4 fatal error collection.
    class _FakeRawResp:
        def __init__(self, raw: bytes):
            self._raw = raw
        def read(self):
            return self._raw
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    for raw_models in (
        f'{{"data":[{{"id":"{marker}","max_model_len":"{marker}","supported_reasoning_efforts":["none"]}}]}}'.encode("utf-8"),
        f'{{"data":[{{"id":"{marker}","max_model_len":36864,"supported_reasoning_efforts":["{marker}",123]}}]}}'.encode("utf-8"),
        f'{{"{marker}":1,"{marker}":2}}'.encode("utf-8"),
        f'{{{marker}'.encode("utf-8"),
        marker.encode("utf-8") + b"\xff\xfe",
    ):
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf), \
             mock.patch.object(sse_reader.urllib.request, "urlopen", return_value=_FakeRawResp(raw_models)):
            try:
                sse_reader.detect_model_info("http://127.0.0.1:18080")
            except RuntimeError as exc:
                tb_text = traceback.format_exc()
                tc.assertIsNone(exc.__cause__)
                tc.assertNotIn(marker, str(exc))
                tc.assertNotIn(marker, tb_text)
                tc.assertNotIn(marker, out_buf.getvalue())
                tc.assertNotIn(marker, err_buf.getvalue())
            else:
                tc.fail("Expected detect_model_info to fail")

    for raw_chat in (f'{{{marker}'.encode("utf-8"), f'{{"{marker}":1,"{marker}":2}}'.encode("utf-8"), marker.encode("utf-8") + b"\xff"):
        with mock.patch.object(eval_fuego.urllib.request, "urlopen", return_value=_FakeRawResp(raw_chat)):
            try:
                eval_fuego.post_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}])
            except RuntimeError as exc:
                tb_text = traceback.format_exc()
                tc.assertIsNone(exc.__cause__)
                tc.assertNotIn(marker, str(exc))
                tc.assertNotIn(marker, tb_text)
            else:
                tc.fail("Expected eval_fuego.post_chat to fail")

    bad_eval_replies = [
        {"choices": [{"message": {"content": marker}}], "usage": valid_usage, "timings": {**valid_timings, "mode": marker}},
        {"choices": [{"message": {"content": marker}}], "usage": valid_usage, "timings": {**valid_timings, marker: 1}},
        {"choices": [{"message": {"content": [marker]}}], "usage": valid_usage, "timings": valid_timings},
    ]
    for rep in bad_eval_replies:
        try:
            eval_fuego._extract_diag_reply(rep, max_tokens=32, reasoning_effort="none", expected_mode="tp1-dflash2", ctx="GSM8K #1")
        except RuntimeError as exc:
            tb_text = traceback.format_exc()
            tc.assertNotIn(marker, str(exc))
            tc.assertNotIn(marker, tb_text)
        else:
            tc.fail("Expected eval_fuego._extract_diag_reply to fail")

    # HTTP errors and http.client.HTTPException (e.g. BadStatusLine, IncompleteRead) from the shared wrapper
    # never echo server reason phrase, status line, or body.
    http_err = urllib.error.HTTPError("http://127.0.0.1:18080/v1/models", 502, marker, {}, BytesIO(marker.encode("utf-8")))
    for err, expected_substr in (
        (http_err, "HTTP 502"),
        (http.client.BadStatusLine(marker), "HTTP protocol error"),
        (http.client.IncompleteRead(marker.encode("utf-8")), "HTTP protocol error"),
    ):
        for call_fn in (
            lambda: sse_reader.detect_model_info("http://127.0.0.1:18080"),
            lambda: sse_reader.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 16),
            lambda: eval_fuego.post_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}]),
        ):
            with mock.patch.object(urllib.request, "urlopen", side_effect=err):
                try:
                    call_fn()
                except RuntimeError as exc:
                    tb_text = traceback.format_exc()
                    tc.assertIn(expected_substr, str(exc))
                    tc.assertIsNone(exc.__cause__)
                    tc.assertNotIn(marker, str(exc))
                    tc.assertNotIn(marker, tb_text)
                else:
                    tc.fail("Expected HTTP error to raise RuntimeError")
    for raw_json in (f'{{"{marker}": 1, "{marker}": 2}}', '{"x": NaN}', '{"x": 1e309}'):
        try:
            sse_reader.loads_strict_json(raw_json)
        except json.JSONDecodeError as exc:
            tc.assertNotIn(marker, str(exc))
            tc.assertNotIn("NaN", str(exc))
            tc.assertNotIn("1e309", str(exc))
        else:
            tc.fail("Expected loads_strict_json to fail")

    for stage4_side_effect in (
        [_FakeSSEResp(_sse_lines(prompt_tokens=10, completion_tokens=2)), _FakeSSEResp([f'data: {{"choices":[{{"content":"{marker}"}}\n'.encode("utf-8"), b"\n"])],
        [_FakeSSEResp(_sse_lines(prompt_tokens=10, completion_tokens=2)), urllib.error.HTTPError("http://127.0.0.1:18080", 500, marker, {}, BytesIO(marker.encode("utf-8")))],
        [_FakeSSEResp(_sse_lines(prompt_tokens=10, completion_tokens=2)), ValueError(marker)],
    ):
        with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", side_effect=stage4_side_effect):
            try:
                muse_concurrency_sweep.run_level_repeat("http://127.0.0.1:18080", "m", "muse1", 1024, "body", 1, 1, 1, 256)
            except RuntimeError as exc:
                tb_text = traceback.format_exc()
                tc.assertNotIn(marker, str(exc))
                tc.assertNotIn(marker, tb_text)
            else:
                tc.fail("Expected Stage 4 run_level_repeat to fail")

    # 3. One test each proving both Stage 3 programs use bench/sse_reader.py
    #    (and that unmeasured warm-up requests pass without visible text).
    tc.assertIs(ds1214_head_to_head.sse_chat, sse_reader.sse_chat)
    with mock.patch.object(sse_reader, "read_sse_stream", wraps=sse_reader.read_sse_stream) as spy:
        with mock.patch.object(sse_reader.urllib.request, "urlopen", return_value=_FakeSSEResp(muse_server_stream)):
            ds1214_head_to_head.sse_chat("http://127.0.0.1:18080", "muse-glimmer-1.5-30b-nvfp4", [{"role": "user", "content": "hi"}], 256, extra={"reasoning_effort": "none"})
        with mock.patch.object(sse_reader.urllib.request, "urlopen", return_value=_FakeSSEResp(muse_server_stream)):
            muse_context_sweep.sse_chat("http://127.0.0.1:18080", "muse-glimmer-1.5-30b-nvfp4", [{"role": "user", "content": "hi"}], 256, reasoning_effort="none")
        tc.assertEqual(spy.call_count, 2)

    # Warm-up with empty visible text (content=None, completion_tokens=0) succeeds in both Stage 3 programs.
    empty_warmup = _sse_lines(content=None, completion_tokens=0, prompt_tokens=12)
    h2h_calls = [0]
    def h2h_warmup_http(req, timeout=None):
        h2h_calls[0] += 1
        if h2h_calls[0] == 1:
            return _FakeSSEResp(empty_warmup)
        body = json.loads(req.data.decode("utf-8"))
        return _FakeSSEResp(_sse_lines(completion_tokens=body["max_tokens"]))
    with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--label", "t", "--engine-revision", NEW_REV, "--concurrency", "1", "--out", str(tmp / "wu_h2h.json")]), \
         mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864, ["none"])), \
         mock.patch.object(sse_reader.urllib.request, "urlopen", side_effect=h2h_warmup_http):
        ds1214_head_to_head.main()

    cs_calls = [0]
    def cs_warmup_http(req, timeout=None):
        cs_calls[0] += 1
        if cs_calls[0] in (1, 2):
            return _FakeSSEResp(empty_warmup)
        return _FakeSSEResp(_sse_lines(prompt_tokens=1024, completion_tokens=256))
    with mock.patch.object(sys, "argv", ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--engine-revision", NEW_REV, "--sizes", "1024", "--reps", "1", "--out", str(tmp / "wu_cs.json")]), \
         mock.patch.object(muse_context_sweep, "detect_model_info", return_value=("m", 36864, ["none"])), \
         mock.patch.object(muse_context_sweep, "build_prompt_for_target", return_value="CAL\nbody"), \
         mock.patch.object(sse_reader.urllib.request, "urlopen", side_effect=cs_warmup_http):
        muse_context_sweep.main()

def _p_cached_prefix_required(tc: unittest.TestCase, tmp: Path):
    # 1. Context sweep sse_chat requires timings.cached_prefix_tokens (enforced in read_sse_stream)
    bad = _sse_lines(cached_prefix_tokens="__MISSING__", usage_cached=0)
    with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", return_value=_FakeSSEResp(bad)):
        with tc.assertRaisesRegex(RuntimeError, r"timings missing required field cached_prefix_tokens"):
            muse_context_sweep.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, reasoning_effort="none")
    # 2. ds1214_head_to_head workloads (call 2) and prefix probe Turn 2 (call 12) require timings.cached_prefix_tokens
    for target_call in (2, 12):
        calls = [0]
        def h2h_http(req, timeout=None, _t=target_call):
            calls[0] += 1
            mt = json.loads(req.data.decode("utf-8"))["max_tokens"]
            return _FakeSSEResp(_sse_lines(cached_prefix_tokens="__MISSING__" if calls[0] == _t else 0, usage_cached=0, completion_tokens=mt))
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", NEW_REV, "--concurrency", "1", "--out", str(tmp / "c.json")]), \
             mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864, ["none"])), \
             mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=h2h_http):
            with tc.assertRaisesRegex(RuntimeError, r"timings missing required field cached_prefix_tokens"):
                ds1214_head_to_head.main()

def _p_prefill_ms_required(tc: unittest.TestCase, tmp: Path):
    for bad_pf, pat in (
        ("__MISSING__", r"timings missing required field prefill_ms"),
        (0.0, r"missing measured timings\.prefill_ms"),
    ):
        calls = [0]
        def h2h_http(req, timeout=None, _pf=bad_pf):
            calls[0] += 1
            body = json.loads(req.data.decode("utf-8"))
            return _FakeSSEResp(_sse_lines(model=body["model"], prefill_ms=_pf if calls[0] == 7 else 50.0, completion_tokens=body["max_tokens"]))
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "deepseek-v4.1-flash", "--label", "t", "--engine-revision", NEW_REV, "--concurrency", "1", "--out", str(tmp / "p.json")]), \
             mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("deepseek-v4.1-flash", 36864, ["none", "enabled"])), \
             mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=h2h_http):
            with tc.assertRaisesRegex(RuntimeError, pat):
                ds1214_head_to_head.main()
    # Cold prefill cached_prefix_tokens: non-Muse allows only 0; Muse allows 0 or 68.
    for model_name, bad_cached, pat in (
        ("deepseek-v4.1-flash", "__MISSING__", r"timings missing required field cached_prefix_tokens"),
        ("deepseek-v4.1-flash", 68, r"Prefill ~512 timings\.cached_prefix_tokens must be 0"),
        ("deepseek-v4.1-flash", False, r"timings\.cached_prefix_tokens must be non-negative int"),
        ("muse-glimmer-1.5-30b-nvfp4", "__MISSING__", r"timings missing required field cached_prefix_tokens"),
        ("muse-glimmer-1.5-30b-nvfp4", 69, r"Prefill ~512 timings\.cached_prefix_tokens must be 0 or 68"),
    ):
        calls = [0]
        def h2h_http_cached(req, timeout=None, _c=bad_cached):
            calls[0] += 1
            body = json.loads(req.data.decode("utf-8"))
            uc = 0 if _c in ("__MISSING__", False) else _c
            return _FakeSSEResp(_sse_lines(model=body["model"], cached_prefix_tokens=_c if calls[0] == 7 else 0, usage_cached=uc if calls[0] == 7 else 0, completion_tokens=body["max_tokens"]))
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", model_name, "--label", "t", "--engine-revision", NEW_REV, "--concurrency", "1", "--out", str(tmp / "pcached.json")]), \
             mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=(model_name, 36864, ["none"])), \
             mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=h2h_http_cached):
            with tc.assertRaisesRegex(RuntimeError, pat) as cm:
                ds1214_head_to_head.main()
            if bad_cached in (68, 69):
                tc.assertNotIn(str(bad_cached), str(cm.exception))
    # Muse cold prefill where cached_prefix_tokens >= prompt_tokens also omits server values in the error.
    calls = [0]
    def h2h_http_cached_ge(req, timeout=None):
        calls[0] += 1
        body = json.loads(req.data.decode("utf-8"))
        if calls[0] == 7:
            return _FakeSSEResp(_sse_lines(model=body["model"], prompt_tokens=68, cached_prefix_tokens=68, completion_tokens=4))
        return _FakeSSEResp(_sse_lines(model=body["model"], cached_prefix_tokens=0, completion_tokens=body["max_tokens"]))
    with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "muse-glimmer-1.5-30b-nvfp4", "--label", "t", "--engine-revision", NEW_REV, "--concurrency", "1", "--out", str(tmp / "pcached_ge.json")]), \
         mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("muse-glimmer-1.5-30b-nvfp4", 36864, ["none"])), \
         mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=h2h_http_cached_ge):
        with tc.assertRaisesRegex(RuntimeError, r"Prefill ~512 cached_prefix_tokens must be less than prompt_tokens\Z") as cm:
            ds1214_head_to_head.main()
        tc.assertNotIn("68", str(cm.exception))
    # Muse cold prefill with cached_prefix_tokens=68 passes, and all 4 prefill prompts start with distinct leading chars.
    seen_prefill_prompts = []
    calls = [0]
    def h2h_http_muse68(req, timeout=None):
        calls[0] += 1
        body = json.loads(req.data.decode("utf-8"))
        if 7 <= calls[0] <= 10:
            seen_prefill_prompts.append(body["messages"][0]["content"])
            return _FakeSSEResp(_sse_lines(model=body["model"], cached_prefix_tokens=68, completion_tokens=4))
        return _FakeSSEResp(_sse_lines(model=body["model"], cached_prefix_tokens=0, completion_tokens=body["max_tokens"]))
    with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "muse-glimmer-1.5-30b-nvfp4", "--label", "t", "--engine-revision", NEW_REV, "--concurrency", "1", "--out", str(tmp / "pmuse68.json")]), \
         mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("muse-glimmer-1.5-30b-nvfp4", 36864, ["none", "low", "medium", "high", "xhigh"])), \
         mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=h2h_http_muse68):
        ds1214_head_to_head.main()
    tc.assertEqual(len({p[0] for p in seen_prefill_prompts}), 4)
    out_muse68 = json.loads((tmp / "pmuse68.json").read_text(encoding="utf-8"))
    for sz in ("512", "1024", "2048", "4096"):
        pf = out_muse68["prefill"][sz]
        tc.assertEqual(pf["cached_prefix_tokens"], 68)
        tc.assertEqual(pf["prefill_tps"], round((100 - 68) / 0.05, 1))

def _p_prefix_full_turn2(tc: unittest.TestCase, tmp: Path):
    long_reply = "A" * 700
    seen_msgs = []
    calls = [0]
    def h2h_http(req, timeout=None):
        calls[0] += 1
        body = json.loads(req.data.decode("utf-8"))
        seen_msgs.append(body["messages"])
        if calls[0] == 11:
            return _FakeSSEResp(_sse_lines(completion_tokens=32, content=long_reply))
        return _FakeSSEResp(_sse_lines(completion_tokens=body["max_tokens"]))
    with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", NEW_REV, "--concurrency", "1", "--out", str(tmp / "pc.json")]), \
         mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864, ["none"])), \
         mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=h2h_http):
        ds1214_head_to_head.main()
    tc.assertEqual(seen_msgs[11][1]["role"], "assistant")
    tc.assertEqual(seen_msgs[11][1]["content"], long_reply)

def _p_h2h_conc_tokens_recorded(tc: unittest.TestCase, tmp: Path):
    for extra_args, expected_ct in (
        ([], 128),
        (["--conc-tokens", "64"], 64),
    ):
        out_p = tmp / f"conc_{expected_ct}.json"
        def fake_http(req, timeout=None, _ct=expected_ct):
            body = json.loads(req.data.decode("utf-8"))
            return _FakeSSEResp(_sse_lines(completion_tokens=body["max_tokens"]))
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", NEW_REV, "--concurrency", "1", "--out", str(out_p)] + extra_args), \
             mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864, ["none"])), \
             mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=fake_http):
            ds1214_head_to_head.main()
        data = json.loads(out_p.read_text(encoding="utf-8"))
        tc.assertEqual(data["conc_tokens"], expected_ct)

    # Balanced over-budget concurrency slot (192 + 64 + 128 + 128 = 512) must be rejected per request.
    def unbalanced_conc_http(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        last = body["messages"][-1]["content"]
        ct = body["max_tokens"]
        if last.startswith("[CONC_C4_U0_"):
            ct += 64
        elif last.startswith("[CONC_C4_U1_"):
            ct -= 64
        return _FakeSSEResp(_sse_lines(completion_tokens=ct))
    with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", NEW_REV, "--concurrency", "4", "--out", str(tmp / "conc_over.json")]), \
         mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864, ["none"])), \
         mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=unbalanced_conc_http):
        with tc.assertRaisesRegex(RuntimeError, r"timings\.completion_tokens exceeds token budget"):
            ds1214_head_to_head.main()

def _p_stage4_mode_setup_check(tc: unittest.TestCase, tmp: Path):
    # Stage 4 checks mode_setup(timings.mode) against --setup and --topology on every reply.
    # The strict SSE reader and stage 4 accept different batch widths within the same setup.
    batch_modes = iter(("tp1-dflash2-batch2", "tp1-dflash2-batch4a4", "tp1-dflash2-batch16a8", "tp1-specsched-batch"))
    def ok_http(req, timeout=None):
        if json.loads(req.data)["max_tokens"] == 2:
            return _FakeSSEResp(_sse_lines(prompt_tokens=10, completion_tokens=2, mode="tp1-specsched"))
        return _FakeSSEResp(_sse_lines(prompt_tokens=1024, completion_tokens=256, mode=next(batch_modes)))
    with mock.patch.object(sse_reader.urllib.request, "urlopen", side_effect=ok_http):
        rep, cap = muse_concurrency_sweep.run_level_repeat(
            "http://127.0.0.1:18080", "m", "muse1", 1024, "body", 4, 1, 1, 256, topology="local"
        )
    tc.assertFalse(cap)
    tc.assertEqual(len(rep["requests"]), 4)

    # Wrong setup on slot reply (tp4-dflash2 when setup is muse1/local) stops.
    calls_bad = [0]
    def bad_slot_http(req, timeout=None):
        calls_bad[0] += 1
        if calls_bad[0] == 1:
            return _FakeSSEResp(_sse_lines(prompt_tokens=10, completion_tokens=2, mode="tp1-dflash2"))
        return _FakeSSEResp(_sse_lines(prompt_tokens=1024, completion_tokens=256, mode="tp4-dflash2"))
    with mock.patch.object(sse_reader.urllib.request, "urlopen", side_effect=bad_slot_http):
        with tc.assertRaisesRegex(RuntimeError, r"timings\.mode setup mismatch"):
            muse_concurrency_sweep.run_level_repeat(
                "http://127.0.0.1:18080", "m", "muse1", 1024, "body", 1, 1, 1, 256, topology="local"
            )

    # Wrong setup on reset reply (tp4-specsched when setup is muse1/local) stops.
    with mock.patch.object(sse_reader.urllib.request, "urlopen", return_value=_FakeSSEResp(_sse_lines(prompt_tokens=10, completion_tokens=2, mode="tp4-specsched"))):
        with tc.assertRaisesRegex(RuntimeError, r"timings\.mode setup mismatch"):
            muse_concurrency_sweep.run_level_repeat(
                "http://127.0.0.1:18080", "m", "muse1", 1024, "body", 1, 1, 1, 256, topology="local"
            )

    # Mismatched CLI --setup / --topology stops before issuing requests.
    with mock.patch.object(sys, "argv", ["muse_concurrency_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "deep4-switch", "--topology", "ring", "--engine-revision", NEW_REV, "--anchor-speed-json", str(tmp / "none.json"), "--out", str(tmp / "s4.json")]):
        with tc.assertRaisesRegex(ValueError, r"Unknown or mismatched --setup/--topology"):
            muse_concurrency_sweep.main()

    # Warmup reply with wrong setup (tp1-dflash2 when --setup muse4 --topology switch) stops.
    with mock.patch.object(sys, "argv", ["muse_concurrency_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse4", "--topology", "switch", "--engine-revision", NEW_REV, "--anchor-speed-json", str(tmp / "none.json"), "--out", str(tmp / "s4.json")]), \
         mock.patch.object(muse_concurrency_sweep, "detect_model", return_value="m"), \
         mock.patch.object(sse_reader.urllib.request, "urlopen", return_value=_FakeSSEResp(_sse_lines(prompt_tokens=10, completion_tokens=2, mode="tp1-dflash2"))):
        with tc.assertRaisesRegex(RuntimeError, r"Warmup timings\.mode setup mismatch"):
            muse_concurrency_sweep.main()


def _p_stage4_routes_through_sse_chat(tc: unittest.TestCase, tmp: Path):
    tc.assertIs(muse_concurrency_sweep.sse_chat, muse_context_sweep.sse_chat)
    sent_temps = []
    calls = [0]
    def fake_http(req, timeout=None):
        calls[0] += 1
        sent_temps.append(json.loads(req.data.decode("utf-8"))["temperature"])
        if calls[0] == 1:
            return _FakeSSEResp(_sse_lines(content=None, prompt_tokens=10, completion_tokens=0))
        return _FakeSSEResp([b"data: {broken\n", b"\n", b"data: [DONE]\n", b"\n"])
    with mock.patch.object(sse_reader, "read_sse_stream", wraps=sse_reader.read_sse_stream) as spy, \
         mock.patch.object(sse_reader.urllib.request, "urlopen", side_effect=fake_http):
        with tc.assertRaisesRegex(RuntimeError, r"malformed JSON in SSE data line"):
            muse_concurrency_sweep.run_level_repeat("http://127.0.0.1:18080", "m", "muse1", 1024, "body", 1, 1, 1, 256)
    tc.assertEqual(spy.call_count, 2)
    tc.assertTrue(all(t == 0.0 for t in sent_temps))

def _p_stage4_anchor_meta_and_count(tc: unittest.TestCase, tmp: Path):
    base = {
        "model": "m",
        "topology": "local",
        "context_sweep": {
            "setup": "muse1",
            "topology": "local",
            "model": "m",
            "engine_revision": NEW_REV,
            "sizes": {"1024": {"fresh": [{"completion_tokens": 256, "total_ms": 1000.0} for _ in range(3)]}},
        },
    }
    cases = [
        (lambda d: d.update({"model": "other"}), r"Anchor speed\.json model mismatch"),
        (lambda d: d.update({"topology": "switch"}), r"Anchor speed\.json topology mismatch"),
        (lambda d: d["context_sweep"].update({"engine_revision": "b" * 40}), r"Anchor context_sweep metadata mismatch"),
        (lambda d: d["context_sweep"].update({"model": "other"}), r"Anchor context_sweep model mismatch"),
        (lambda d: d["context_sweep"]["sizes"]["1024"]["fresh"].pop(), r"expected 3 trials"),
    ]
    for idx, (mut, pat) in enumerate(cases):
        d = copy.deepcopy(base)
        mut(d)
        p = tmp / f"anchor_{idx}.json"
        p.write_text(json.dumps(d), encoding="utf-8")
        with tc.assertRaisesRegex(RuntimeError, pat):
            muse_concurrency_sweep.load_level1_anchor_tps(str(p), "muse1", "m", "local", NEW_REV, "1024")

def _p_stage4_checkpoint_binding(tc: unittest.TestCase, tmp: Path):
    ckpt = tmp / "ckpt.json"
    muse_concurrency_sweep.load_or_init_checkpoint(ckpt, {"setup": "muse1", "harness_sha256": "aaa"})
    for bad_meta in (
        {"setup": "muse2", "harness_sha256": "aaa"},
        {"setup": "muse1", "harness_sha256": "bbb"},
    ):
        with tc.assertRaisesRegex(RuntimeError, r"Checkpoint metadata mismatch"):
            muse_concurrency_sweep.load_or_init_checkpoint(ckpt, bad_meta)
    # Raw TEXT strict JSON checks on checkpoint (repeated key, NaN, Infinity, 1e309).
    for label, raw_txt, pat in (
        ("dup key", '{"_meta": {"a": 1, "a": 2}, "sizes": {}}\n', r"Duplicate JSON key"),
        ("NaN", '{"_meta": {"x": NaN}, "sizes": {}}\n', r"Non-standard JSON constant"),
        ("Infinity", '{"_meta": {"x": Infinity}, "sizes": {}}\n', r"Non-standard JSON constant"),
        ("1e309", '{"_meta": {"x": 1e309}, "sizes": {}}\n', r"Non-finite float"),
    ):
        bad_ckpt = tmp / f"bad_ckpt_{label.replace(' ', '_')}.json"
        bad_ckpt.write_text(raw_txt, encoding="utf-8")
        with tc.assertRaisesRegex(RuntimeError, pat):
            muse_concurrency_sweep.load_or_init_checkpoint(bad_ckpt, {"setup": "muse1"})

def _p_stage4_capacity_reproducible_and_noncap(tc: unittest.TestCase, tmp: Path):
    # 1. Two consecutive capacity hits -> confirmed capacity_exceeded
    with mock.patch.object(muse_concurrency_sweep, "run_level_repeat", side_effect=[(None, True), (None, True)]):
        entry, tps = muse_concurrency_sweep.measure_pass_resumable("http://127.0.0.1:18080", "m", "muse1", 1024, "body", 2, 1, 3, 256, {"_meta": {}, "sizes": {}}, None)
    tc.assertEqual(entry, {"status": "capacity_exceeded", "reason": "server_capacity", "confirmed": True})
    tc.assertEqual(tps, 0.0)
    # 2. First capacity hit then ok -> non-reproducible aborts
    ok_rep = ({"repeat": 1, "wall_ms": 1000.0, "requests": [{"completion_tokens": 256, "total_ms": 1000.0}]}, False)
    with mock.patch.object(muse_concurrency_sweep, "run_level_repeat", side_effect=[(None, True), ok_rep]):
        with tc.assertRaisesRegex(RuntimeError, r"Non-reproducible capacity error"):
            muse_concurrency_sweep.measure_pass_resumable("http://127.0.0.1:18080", "m", "muse1", 1024, "body", 2, 1, 3, 256, {"_meta": {}, "sizes": {}}, None)
    # 3. Non-capacity HTTP 500 and HTTP 503 (even with capacity-like text) abort immediately; 429/507 are capacity.
    tc.assertTrue(muse_concurrency_sweep.is_server_capacity_http_error(urllib.error.HTTPError("http://127.0.0.1:18080", 429, "Too Many", {}, BytesIO(b""))))
    tc.assertTrue(muse_concurrency_sweep.is_server_capacity_http_error(urllib.error.HTTPError("http://127.0.0.1:18080", 507, "Insufficient", {}, BytesIO(b""))))
    tc.assertFalse(muse_concurrency_sweep.is_server_capacity_http_error(urllib.error.HTTPError("http://127.0.0.1:18080", 503, "Unavailable", {}, BytesIO(b"capacity planning service not available"))))
    for code, body, pat in (
        (500, b"boom", r"HTTP 500"),
        (503, b"capacity planning service not available", r"HTTP 503"),
    ):
        calls = [0]
        def err_http(req, timeout=None, _c=code, _b=body):
            calls[0] += 1
            mt = json.loads(req.data.decode("utf-8"))["max_tokens"]
            if calls[0] == 2:
                raise urllib.error.HTTPError("http://127.0.0.1:18080/v1/chat/completions", _c, "Err", {}, BytesIO(_b))
            return _FakeSSEResp(_sse_lines(prompt_tokens=1024, completion_tokens=mt))
        with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", side_effect=err_http):
            with tc.assertRaisesRegex(RuntimeError, pat):
                muse_concurrency_sweep.run_level_repeat("http://127.0.0.1:18080", "m", "muse1", 1024, "body", 1, 1, 1, 256)

def _p_stage4_invalid_slot_fields(tc: unittest.TestCase, tmp: Path):
    for max_toks, allow_nat, bad_kw, pat in (
        (256, False, {"prompt_tokens": 1024, "completion_tokens": 200, "cached_prefix_tokens": 0}, r"completion_tokens does not match output budget"),
        (128, False, {"prompt_tokens": 1024, "completion_tokens": 100, "cached_prefix_tokens": 0}, r"completion_tokens does not match output budget"),
        (128, False, {"prompt_tokens": 1024, "completion_tokens": 256, "cached_prefix_tokens": 0}, r"timings\.completion_tokens exceeds token budget"),
        (256, True, {"prompt_tokens": 1024, "completion_tokens": 50, "finish_reason": "stop", "cached_prefix_tokens": 0}, r"completion_tokens or finish_reason invalid"),
        (128, True, {"prompt_tokens": 1024, "completion_tokens": 129, "finish_reason": "stop", "cached_prefix_tokens": 0}, r"timings\.completion_tokens exceeds token budget"),
        (256, True, {"prompt_tokens": 1024, "completion_tokens": 120, "finish_reason": "length", "cached_prefix_tokens": 0}, r"completion_tokens or finish_reason invalid"),
        (256, False, {"prompt_tokens": 900, "completion_tokens": 256, "cached_prefix_tokens": 0}, r"prompt_tokens outside target \+/-32"),
        (256, False, {"prompt_tokens": 1024, "completion_tokens": 256, "cached_prefix_tokens": 12}, r"cached_prefix_tokens not in \{0, 68\}"),
    ):
        calls = [0]
        def bad_slot(req, timeout=None, _kw=bad_kw):
            calls[0] += 1
            if calls[0] == 1:
                return _FakeSSEResp(_sse_lines(prompt_tokens=10, completion_tokens=2))
            return _FakeSSEResp(_sse_lines(**_kw))
        with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", side_effect=bad_slot):
            with tc.assertRaisesRegex(RuntimeError, pat):
                muse_concurrency_sweep.run_level_repeat("http://127.0.0.1:18080", "m", "muse1", 1024, "body", 1, 1, 1, max_toks, allow_natural_stop=allow_nat)

def _p_stage4_recheck_doubling_midpoint(tc: unittest.TestCase, tmp: Path):
    anchor = tmp / "s4_anchor.json"
    anchor.write_text(json.dumps({
        "model": "m",
        "topology": "local",
        "context_sweep": {
            "setup": "muse1",
            "topology": "local",
            "engine_revision": NEW_REV,
            "sizes": {"1024": {"fresh": [{"completion_tokens": 256, "total_ms": 2560.0} for _ in range(3)]}},
        },
    }), encoding="utf-8")
    out_p = tmp / "s4_out.json"
    target_tps = {2: 200.0, 4: 150.0, 8: 120.0, 3: 180.0}
    def fake_repeat(url, model, setup, sz, cal_body, c, pass_idx, rep, max_tokens, **kw):
        wall_ms = round(1000.0 * (256 * c) / target_tps[c], 2)
        reqs = [{"slot": s, "prompt_id": f"p{c}_{pass_idx}_{rep}_{s}", "prompt_tokens": 1024, "cached_prefix_tokens": 0, "completion_tokens": 256, "reasoning_tokens": 0, "finish_reason": "length", "ttft_ms": 50.0, "decode_tps": 100.0, "total_ms": 2600.0, "ok": True} for s in range(c)]
        return {"repeat": rep, "wall_ms": wall_ms, "requests": reqs}, False
    with mock.patch.object(sys, "argv", ["muse_concurrency_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--engine-revision", NEW_REV, "--anchor-speed-json", str(anchor), "--sizes", "1024", "--out", str(out_p)]), \
         mock.patch.object(muse_concurrency_sweep, "detect_model", return_value="m"), \
         mock.patch.object(muse_concurrency_sweep, "sse_chat", return_value={"prompt_tokens": 6, "cached_prefix_tokens": 0, "completion_tokens": 8, "reasoning_tokens": 0, "ttft_ms": 1.0, "decode_tps": 10.0, "total_ms": 2.0, "finish_reason": "stop", "mode": "tp1-dflash2", "_text": "ready"}), \
         mock.patch.object(muse_concurrency_sweep, "build_prompt_for_target", return_value="CAL\nbody"), \
         mock.patch.object(muse_concurrency_sweep, "run_level_repeat", side_effect=fake_repeat):
        muse_concurrency_sweep.main()
    res = json.loads(out_p.read_text(encoding="utf-8"))["sizes"]["1024"]
    tc.assertEqual(res["stop_reason"], "decline")
    tc.assertEqual(set(res["levels"]), {"1", "2", "3", "4", "8"})
    tc.assertTrue(res["levels"]["4"].get("rechecked"))
    tc.assertEqual(len(res["levels"]["4"]["recheck_initial_repeats"]), 3)
    tc.assertEqual(len(res["levels"]["4"]["repeats"]), 3)
    tc.assertTrue(res["levels"]["8"].get("rechecked"))
    tc.assertEqual(res["peak_concurrency"], 2)

def _p_scripts_omit_text_and_preview(tc: unittest.TestCase, tmp: Path):
    secret = "SECRET_GENERATED_TEXT_MARKER"
    out_h2h = tmp / "priv_h2h.json"
    out_cs = tmp / "priv_cs.json"
    out_s4 = tmp / "priv_s4.json"
    def fake_http(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        return _FakeSSEResp(_sse_lines(prompt_tokens=1024, completion_tokens=body["max_tokens"], content=secret))
    with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", NEW_REV, "--concurrency", "1", "--out", str(out_h2h)]), \
         mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864, ["none"])), \
         mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=fake_http):
        ds1214_head_to_head.main()
    with mock.patch.object(sys, "argv", ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--engine-revision", NEW_REV, "--sizes", "1024", "--reps", "1", "--out", str(out_cs)]), \
         mock.patch.object(muse_context_sweep, "detect_model_info", return_value=("m", 36864, ["none"])), \
         mock.patch.object(muse_context_sweep, "build_prompt_for_target", return_value="CAL\nbody"), \
         mock.patch.object(muse_context_sweep.urllib.request, "urlopen", side_effect=fake_http):
        muse_context_sweep.main()
    with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", side_effect=fake_http):
        rep_rec, cap = muse_concurrency_sweep.run_level_repeat("http://127.0.0.1:18080", "m", "muse1", 1024, "body", 1, 1, 1, 256)
    tc.assertFalse(cap)
    out_s4.write_text(json.dumps(rep_rec), encoding="utf-8")
    for p in (out_h2h, out_cs, out_s4):
        raw = p.read_text(encoding="utf-8")
        tc.assertNotIn(secret, raw)
        tc.assertNotIn('"preview"', raw)
        tc.assertNotIn('"_text"', raw)


PROGRAM_CLAIM_CASES: list[tuple[str, object]] = [
    # Row 1
    ("`eval_fuego.py` (when `--engine-revision` is passed), `ds1214_head_to_head.py`, and `muse_context_sweep.py` reject invalid or all-zero `--engine-revision`", _p_reject_bad_engine_rev),
    ("both Stage 3 programs read `max_model_len` from `/v1/models`, write `max_seq`, and stop if missing or invalid", _p_stage3_max_model_len),
    ("`muse_context_sweep.py` stops if `timings.mode` is missing or its `mode_setup` changes across trials", _p_cs_timings_mode),
    # Row 2
    ("`eval_fuego.py` rejects negative or non-finite `--temperature`", _p_eval_fuego_bad_temp),
    ('`eval_fuego.py` validates every diagnostic reply before scoring (shared `usage`/`timings` check with `bench/sse_reader.py`, required string `message.content` key where empty string stays a wrong answer, consistent `mode_setup(timings.mode)`, no `reasoning_content` key (even empty or null) when `reasoning_effort == "none"`, and positive `rounds`/`decode_ms`/`tok_per_sec` when `completion_tokens >= 2`)', _p_eval_fuego_diag_validation),
    ('`eval_fuego.py` writes `temperature` and `parity_tokens`, runs parity at `temperature = 0.0` (`use_spec=False` vs `True`), verifies each arm reports the requested way (AR vs non-AR) with the same `mode_setup` across both arms and diagnostic replies, compares both `content` and `reasoning_content`, stops when a pair is empty in both parts, and sets `exact_match_ar = false` on mismatched outputs', _p_eval_fuego_parity_empty_or_mismatch),
    ("`eval_fuego.py` stops if `gsm8k_test.jsonl` or `humaneval.jsonl` has fewer rows than requested", _p_eval_fuego_short_dataset),
    # Row 3
    ("`eval_broad.py --protocol` stops on `harness_sha256` mismatch against the manifest", _p_eval_broad_harness_sha),
    ("`eval_broad.py --protocol` stops if `langdetect` or `nltk` is missing", _p_eval_broad_deps),
    ("`eval_broad.py --protocol` stops on `reasoning_effort`, `temperature`, or `60`-item count mismatch against the manifest", _p_eval_broad_decoding_and_counts),
    ("`eval_broad.py --protocol` stops on runtime `task_ids_sha256` or row-count mismatch", _p_eval_broad_task_ids),
    ("`eval_broad.py --protocol` uses each suite's manifest `max_tokens`, sends `use_spec = true`, and never sends `max_reasoning_tokens` in `post_chat`", _p_eval_broad_post_chat_fields),
    # Row 4
    ("both Stage 3 programs keep `temperature = 0.0` for Thinking Off and check `--reasoning-effort` against `/v1/models` `supported_reasoning_efforts` (stopping if missing, not a list, or effort not in it) and `--max-reasoning-tokens` (`1..16384`, forbidden for `none`)", _p_stage3_temp_and_effort_args),
    ('`bench/sse_reader.py` (used by both Stage 3 programs and through `muse_context_sweep.py` by Stage 4) accepts only streams matching this rule: stream = any number of TEXT events, then exactly one LAST event, then exactly one "data: [DONE]" event, then nothing. event = one "data:" line (removing at most one leading ASCII space) and one empty line behind it, with ":" comment lines (each followed by one empty line) allowed before and between events. Every JSON object has a closed set of keys (any missing or unknown key stops): TEXT = {id (non-empty str, equal in all events), object ("chat.completion.chunk"), model (requested model), choices ([choice])}. LAST = {id, object, model, choices ([choice]), usage, timings}. choice = {index (0), delta, finish_reason} (finish_reason is null in TEXT and "stop" or "length" in LAST). delta = exactly one of content or reasoning_content (str) in TEXT, and {} in LAST. usage = {prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details ({cached_tokens}), completion_tokens_details ({reasoning_tokens})}. timings = the exact 13 fields of struct Timings (validated types, mode matching [a-z0-9-]{1,40} with setup tp<N> or ds1214-tp<N>-<topo>, non-negative values). If our server gets a new field one day, the reader changes in the same PR. Every line must be strict UTF-8 ending in LF or CRLF only (no unterminated lines, CR-only streams, or bare CR anywhere). Every JSON object must have no repeated keys at any depth and finite numbers only (no NaN, Infinity, or 1e309). Token counts come only as exact ints from usage with no fallback to timings, and LAST requires exact whole-number usage/timings consistency (usage.prompt_tokens == timings.prompt_tokens, usage.prompt_tokens_details.cached_tokens == timings.cached_prefix_tokens <= prompt_tokens, usage.total_tokens == prompt_tokens + completion_tokens + reasoning_tokens, completion_tokens + reasoning_tokens == timings.completion_tokens for ds1214-tp<N>-<topo>-... and <= timings.completion_tokens for tp<N>-... (any other timings.mode stops), with timings.completion_tokens <= max_tokens + max_reasoning_tokens (0 if not sent)). Measured requests require visible content except sampled cuts and short answers (unmeasured warm-up, reset, and calibration may end empty), reasoning_effort "none" forbids reasoning_content in delta and non-zero reasoning_tokens, and refusal errors (including HTTPError and http.client.HTTPException in the shared HTTP wrapper) never echo server text, keys, or values.', _p_sse_reader_contract),
    ("`timings.cached_prefix_tokens` is required in workloads, prefix probe Turn 2, and every context-sweep request", _p_cached_prefix_required),
    ("`timings.prefill_ms` and cold `timings.cached_prefix_tokens` (`0`, with `68` also allowed on Muse for Thinking Off and version 2) are required in every prefill request, recording `cached_prefix_tokens` and `prefill_tps = 1000 * (prompt_tokens - cached_prefix_tokens) / prefill_ms`", _p_prefill_ms_required),
    ("Thinking On sends manifest decoding and fixed seeds, preserves cuts and short answers without retry, reports separate counts and excludes both from speed medians, keeps missing visible timing null, and records clock holds only between independent units", probe_sampled_speed),
    ("prefix probe Turn 2 sends the full Turn 1 answer", _p_prefix_full_turn2),
    ("`ds1214_head_to_head.py` enforces the `--conc-tokens` budget per request before summing and records it as `conc_tokens` (diagnostic budgets are allowed, publication requires `128` in `validate.py`)", _p_h2h_conc_tokens_recorded),
    # Row 5
    ("`muse_concurrency_sweep.py` routes every request through `muse_context_sweep.sse_chat` (`bench/sse_reader.py`, `temperature = 0.0`)", _p_stage4_routes_through_sse_chat),
    ("`muse_concurrency_sweep.py` checks `mode_setup(timings.mode)` against `--setup` and `--topology` on every reply, stopping on mismatch", _p_stage4_mode_setup_check),
    ("`muse_concurrency_sweep.py` confirms HTTP `429`/`507` server capacity rejections twice and stops on non-reproducible capacity rejections or any `5xx` / other non-capacity error", _p_stage4_capacity_reproducible_and_noncap),
    ('`muse_concurrency_sweep.py` stops on invalid `completion_tokens` (must match `--max-tokens`, or with `--allow-natural-stop`, `64..--max-tokens` with `finish_reason == "stop"` below `--max-tokens` and `"stop"` or `"length"` at `--max-tokens`, where publication requires `output_budget == 256` in `validate.py`), `prompt_tokens` (`+/- 32`), or `cached_prefix_tokens` (not `0` or `68`)', _p_stage4_invalid_slot_fields),
    # Row 7
    ("Stage 3 and Stage 4 scripts omit generated text and `preview` from output JSON artifacts", _p_scripts_omit_text_and_preview),
]


class TestProtocolTableClaims(unittest.TestCase):
    def test_stage3a_greedy_muse_concurrency_isolates_each_request(self):
        model = "muse-glimmer-1.5-30b-nvfp4"
        salts = []
        prompts = []

        def reply(req, timeout=None):
            body = json.loads(req.data)
            prompt = body["messages"][-1]["content"]
            if prompt.startswith("[CONC_"):
                prompts.append(prompt)
                salts.append(body.get("cache_salt"))
            return _FakeSSEResp(_sse_lines(model=model, completion_tokens=body["max_tokens"]))

        with tempfile.TemporaryDirectory() as work, \
             mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080",
                                            "--model", model, "--label", "t", "--engine-revision", NEW_REV,
                                            "--concurrency", "4,4", "--out", str(Path(work) / "speed.json")]), \
             mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=(model, 36864, ["none"])), \
             mock.patch.object(ds1214_head_to_head.time, "time", return_value=1798895700), \
             mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=reply):
            ds1214_head_to_head.main()
        self.assertEqual(len(prompts), 8)
        self.assertEqual(len(set(prompts)), 4)
        self.assertTrue(all(isinstance(salt, str) and len(salt) >= 32 for salt in salts))
        self.assertEqual(len(set(salts)), 8)

    def test_stage4_fresh_requests_do_not_reuse_retained_slots(self):
        # The reset touches slot 0 only; simulate retained prefixes and check attempts stay distinct.
        retained_salts = {None}
        lock = threading.Lock()

        def reply(req, timeout=None):
            body = json.loads(req.data)
            if body["max_tokens"] == 2:
                return _FakeSSEResp(_sse_lines(prompt_tokens=10, completion_tokens=2))
            salt = body.get("cache_salt")
            self.assertIsInstance(salt, str)
            self.assertGreaterEqual(len(salt), 32)
            with lock:
                cached = 800 if salt in retained_salts else 0
                retained_salts.add(salt)
            return _FakeSSEResp(_sse_lines(prompt_tokens=1024, completion_tokens=256,
                                          cached_prefix_tokens=cached))

        with mock.patch.object(sse_reader.urllib.request, "urlopen", side_effect=reply):
            # Two repeats plus a retry of the first measurement's bookkeeping coordinates.
            for repeat in (1, 2, 1):
                rec, _ = muse_concurrency_sweep.run_level_repeat(
                    "http://127.0.0.1:18080", "m", "muse1", 1024, "body",
                    2, 1, repeat, 256, topology="local"
                )
                self.assertEqual([r["cached_prefix_tokens"] for r in rec["requests"]], [0, 0])

    def test_table_and_test_lists_match_one_to_one(self):
        val_claims, prog_claims = parse_protocol_table()
        val_listed = [c for c, _ in VALIDATE_CLAIM_CASES]
        prog_listed = [c for c, _ in PROGRAM_CLAIM_CASES]
        self.assertEqual(len(val_claims), len(set(val_claims)), "Duplicate claims in validate.py column")
        self.assertEqual(len(prog_claims), len(set(prog_claims)), "Duplicate claims in measuring program column")
        self.assertEqual(val_claims, val_listed, "Column 1 claims in TESTING_PROTOCOL.md must match VALIDATE_CLAIM_CASES 1-to-1")
        self.assertEqual(prog_claims, prog_listed, "Column 2 claims in TESTING_PROTOCOL.md must match PROGRAM_CLAIM_CASES 1-to-1")

    def test_every_validate_claim_condition_fails_for_the_right_reason(self):
        base = FixtureEnv()
        try:
            validate.validate()
            # Stage 4 max_seq is an operator choice and not compared against anchor context_sweep.
            base.stage4_art["max_seq"] = 49152
            # Same mode_setup with another execution way (tp1-specsched) is accepted across stages.
            base.stage1_art["mode"] = "tp1-specsched"
            base.eval_none_art["mode"] = "tp1-specsched"
            base.speed_none_art["workloads"]["code_python"]["timings"]["mode"] = "tp1-specsched"
            base.speed_none_art["context_sweep"]["mode"] = "tp1-specsched"
            base.sync_all()
            validate.validate()
        finally:
            base.close()

        for claim, conditions in VALIDATE_CLAIM_CASES:
            self.assertGreater(len(conditions), 0, f"Claim has no mutations: {claim}")
            for cond_name, mutate_fn, expected_regex in conditions:
                with self.subTest(claim=claim, condition=cond_name):
                    env = FixtureEnv()
                    try:
                        mutate_fn(env)
                        with self.assertRaisesRegex(
                            ValueError,
                            expected_regex,
                            msg=f"Wrong or missing refusal for [{claim}] ({cond_name})",
                        ):
                            validate.validate()
                    finally:
                        env.close()

    def test_every_program_claim_stops_for_the_right_reason(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for claim, check_fn in PROGRAM_CLAIM_CASES:
                with self.subTest(claim=claim):
                    check_fn(self, tmp)

    def test_unified_schema_refuses_objects_and_long_strings_across_all_artifacts(self):
        def _skeleton(sname: str) -> dict:
            out = {}
            opt = validate.OPTIONAL_ARTIFACT_KEYS.get(sname, {})
            for k, sp in validate.ARTIFACT_SCHEMAS[sname].items():
                if k in opt:
                    continue
                if sp == "int":
                    out[k] = 1
                elif sp in ("number", "nonnegative_number"):
                    out[k] = 1.0
                elif sp == "nullable_number":
                    out[k] = None
                elif sp == "bool":
                    out[k] = False
                elif sp == "short_text":
                    out[k] = "x"
                elif sp == "score_pair":
                    out[k] = [1, 1]
                elif sp[0] == "schema":
                    out[k] = _skeleton(sp[1])
                elif sp[0] in ("dict_of", "dict_of_prim"):
                    out[k] = {}
                elif sp[0] == "list_of":
                    out[k] = []
            return out

        for schema_name, fields in validate.ARTIFACT_SCHEMAS.items():
            base = _skeleton(schema_name)
            for field, spec in fields.items():
                if isinstance(spec, str):
                    with self.subTest(schema=schema_name, field=field):
                        with self.assertRaisesRegex(ValueError, r"expected .*, got dict"):
                            validate.check_artifact_schema({**base, field: {"bad": 1}}, schema_name, schema_name)
                        if spec == "short_text":
                            with self.assertRaisesRegex(ValueError, r"expected short text"):
                                validate.check_artifact_schema({**base, field: "x" * (validate.MAX_SHORT_TEXT + 1)}, schema_name, schema_name)
                        elif spec in ("int", "number", "nullable_number", "nonnegative_number"):
                            with self.assertRaisesRegex(ValueError, r"expected .*, got bool"):
                                validate.check_artifact_schema({**base, field: True}, schema_name, schema_name)

    def test_missing_key_removal_accepts_only_optional(self):
        """Remove every key of every new ready artifact once; zero KeyErrors and only OPTIONAL removals pass."""
        env = FixtureEnv()
        try:
            root = env.root
            reg = [validate.REPORT, root / "bench/results/cloud_v1.json"]
            arts = {
                k: root / getattr(env, k)
                for k in (
                    "stage1_rel", "speed_none_rel", "speed_med_rel", "eval_none_rel", "eval_med_rel",
                    "stage4_rel", "deep_stage1_rel", "deep_speed_rel", "deep_eval_rel", "deep_stage4_rel",
                )
            }
            for slug, label in ((env.cloud_slug, "cloud"), (env.cloud_buf_slug, "cloud_buf")):
                for kind in ("eval", "speed"):
                    arts[f"{label}_{kind}"] = root / f"bench/results/runs/cloud/{slug}/{kind}.json"
            files = list(arts.values()) + reg
            orig = {p: p.read_bytes() for p in files}

            def _paths(o, p=()):
                if isinstance(o, dict):
                    for k in o:
                        yield p + (k,)
                        yield from _paths(o[k], p + (k,))
                elif isinstance(o, list) and o:
                    for i in sorted({0, len(o) - 1}):
                        yield from _paths(o[i], p + (i,))

            def _swap(p, new_bytes):
                cur = {q: orig[q] for q in files}
                cur[p] = new_bytes
                pend = [(hashlib.sha256(orig[p]).hexdigest().encode(), hashlib.sha256(new_bytes).hexdigest().encode())]
                while pend:
                    a, b = pend.pop()
                    for q in files:
                        if a in cur[q]:
                            old = cur[q]
                            cur[q] = old.replace(a, b)
                            if q not in reg:
                                pend.append((hashlib.sha256(old).hexdigest().encode(), hashlib.sha256(cur[q]).hexdigest().encode()))
                for q in files:
                    if q.read_bytes() != cur[q]:
                        q.write_bytes(cur[q])
                touched_evals = (arts[k] for k in ("eval_none_rel", "eval_med_rel", "deep_eval_rel"))
                return {hashlib.sha256(cur[q]).hexdigest() for q in touched_evals if cur[q] != orig[q]}

            accepted = set()
            crashes = []
            for name, p in arts.items():
                obj = json.loads(orig[p])
                for path in _paths(obj):
                    mut = copy.deepcopy(obj)
                    q = mut
                    for step in path[:-1]:
                        q = q[step]
                    del q[path[-1]]
                    digests = _swap(p, (json.dumps(mut, indent=2) + "\n").encode("utf-8"))
                    label = name.replace("_rel", "") + ": " + ".".join("*" if isinstance(s, int) else str(s) for s in path)
                    try:
                        with mock.patch.object(validate, "V15_ACCEPTED_EVALS", validate.V15_ACCEPTED_EVALS | digests), \
                             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                            validate.validate()
                        accepted.add(label)
                    except ValueError:
                        pass
                    except Exception as exc:
                        crashes.append(f"{label} ({type(exc).__name__}: {exc})")
                    finally:
                        for qf in files:
                            if qf.read_bytes() != orig[qf]:
                                qf.write_bytes(orig[qf])

            self.assertEqual(crashes, [], f"Unexpected non-ValueError crashes on missing keys: {crashes}")
            expected_optional = {
                "cloud_eval: solve_time",
                "cloud_buf_eval: solve_time",
                "cloud_speed: sizes.short",
            }
            self.assertEqual(accepted, expected_optional)
        finally:
            env.close()

    def test_legacy_haiku_finish_reason_exception_is_sha256_bound(self):
        """Committed claude-haiku-5-5-none/speed.json passes without finish_reason only at its exact SHA-256."""
        env = FixtureEnv()
        try:
            haiku_path = env.root / "bench/results/runs/cloud/claude-haiku-5-5-none/speed.json"
            raw = haiku_path.read_bytes()
            self.assertIn(hashlib.sha256(raw).hexdigest(), validate.LEGACY_CLOUD_SPEED_NO_FINISH_REASON_SHAS)
            validate.validate()

            # Mutating one trailing whitespace byte changes its SHA-256 -> exception no longer applies.
            mut_raw = raw + b"\n"
            haiku_path.write_bytes(mut_raw)
            env.cloud["models"]["claude-haiku-5-5-none"]["speed_sha256"] = hashlib.sha256(mut_raw).hexdigest()
            (env.root / "bench/results/cloud_v1.json").write_text(json.dumps(env.cloud, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"cloud\.claude-haiku-5-5-none\.speed\.sizes\.1024\.fresh\[0\]: missing required keys \['finish_reason'\]"):
                validate.validate()
        finally:
            env.close()

    def test_stage4_capacity_exceeded_passes_with_confirmed_level(self):
        env = FixtureEnv()
        try:
            env.stage4_art["sizes"]["1024"]["stop_reason"] = "capacity_exceeded"
            env.stage4_art["sizes"]["1024"]["levels"] = {
                "1": {"status": "ok", "source": "context_sweep_anchor"},
                "2": {"status": "capacity_exceeded", "reason": "server_capacity", "confirmed": True},
            }
            env.stage4_art["sizes"]["1024"]["peak_concurrency"] = 1
            env.sync_all()
            validate.validate()
        finally:
            env.close()

    def test_stage4_real_program_midpoint_capacity_exceeded_accepted(self):
        """Real muse_concurrency_sweep.main() output where doubling ends in decline or safety_limit
        and midpoint refinement (c=6) hits confirmed capacity_exceeded must be accepted by validate.py."""
        import time
        import urllib.error

        for scenario, max_safe, wall_by_c, expected_stop, expected_peak in (
            # 1, 2, 4 rise (anchor ~40 tok/s; c=2 -> ~12800, c=4 -> ~25600), c=8 declines (~12800 <= 25600),
            # then midpoint c=3 succeeds and midpoint c=6 hits HTTP 507 twice.
            ("decline", 32, {2: 0.04, 4: 0.04, 8: 0.16, 3: 0.05}, "decline", 4),
            # 1, 2, 4, 8 rise until safety_limit=8, then midpoint c=6 hits HTTP 507 twice.
            ("safety_limit", 8, {2: 0.08, 4: 0.06, 8: 0.04}, "safety_limit", 8),
        ):
            with self.subTest(scenario=scenario):
                env = FixtureEnv()
                try:
                    anchor_path = env.root / env.speed_none_rel
                    out_path = env.root / f"real_stage4_{scenario}.json"
                    model = env.speed_none_art["model"]
                    rev = env.speed_none_art["engine_revision"]

                    class _TimedSSE:
                        def __init__(self, lines, delay_s):
                            self._lines = lines
                            self._delay_s = delay_s
                        def __enter__(self):
                            def gen():
                                if self._delay_s > 0:
                                    time.sleep(self._delay_s / 2.0)
                                yield self._lines[0]
                                yield self._lines[1]
                                if self._delay_s > 0:
                                    time.sleep(self._delay_s / 2.0)
                                for ln in self._lines[2:]:
                                    yield ln
                            return gen()
                        def __exit__(self, *a):
                            return False

                    def fake_urlopen(req, timeout=None):
                        body = json.loads(req.data.decode("utf-8"))
                        user_msg = body["messages"][0]["content"]
                        if user_msg.startswith(("Say ready", "Reset conc ", "[CONC_CAL_")):
                            return _FakeSSEResp(_sse_lines(model=body["model"], prompt_tokens=1024 if user_msg.startswith("[CONC_CAL_") else 10, completion_tokens=0, content=None))
                        m = re.search(r"_C(\d+)_", user_msg)
                        assert m, f"Unexpected prompt: {user_msg[:80]}"
                        c_val = int(m.group(1))
                        if c_val == 6:
                            raise urllib.error.HTTPError(req.full_url, 507, "Insufficient Storage", {}, None)
                        return _TimedSSE(
                            _sse_lines(model=body["model"], prompt_tokens=1024, completion_tokens=256, finish_reason="length"),
                            wall_by_c[c_val],
                        )

                    argv = [
                        "muse_concurrency_sweep.py",
                        "--url", "http://127.0.0.1:18080",
                        "--setup", "muse1",
                        "--topology", "local",
                        "--engine-revision", rev,
                        "--anchor-speed-json", str(anchor_path),
                        "--sizes", "1024",
                        "--reps", "3",
                        "--max-tokens", "256",
                        "--max-safe-concurrency", str(max_safe),
                        "--out", str(out_path),
                    ]
                    with mock.patch.object(sys, "argv", argv), \
                         mock.patch.object(muse_concurrency_sweep, "detect_model", return_value=model), \
                         mock.patch.object(sse_reader.urllib.request, "urlopen", side_effect=fake_urlopen):
                        muse_concurrency_sweep.main()

                    produced = json.loads(out_path.read_text(encoding="utf-8"))
                    sz_out = produced["sizes"]["1024"]
                    self.assertEqual(sz_out["stop_reason"], expected_stop)
                    self.assertEqual(sz_out["peak_concurrency"], expected_peak)
                    self.assertEqual(
                        sz_out["levels"]["6"],
                        {"status": "capacity_exceeded", "reason": "server_capacity", "confirmed": True},
                    )
                    # Validate the exact file produced by muse_concurrency_sweep.main() through validate.py
                    env.stage4_art = produced
                    env.sync_all()
                    validate.validate()
                finally:
                    env.close()

    def test_stage4_helper_behaviors(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _p_stage4_anchor_meta_and_count(self, tmp)
            _p_stage4_checkpoint_binding(self, tmp)
            _p_stage4_recheck_doubling_midpoint(self, tmp)

    def test_strict_json_anchor_in_validator_and_stage4_raw_text(self):
        # Directly exercise the anchor loader in both validate.check_concurrency_sweep_meta
        # and muse_concurrency_sweep.load_level1_anchor_tps using raw TEXT (not Python dicts).
        bad_cases = [
            ("dup_key", '"model": "muse-glimmer-1.5-30b-nvfp4",', '"model": "other", "model": "muse-glimmer-1.5-30b-nvfp4",', r"Duplicate JSON key"),
            ("nan", '"prefill_ms": 20.0', '"prefill_ms": NaN', r"Non-standard JSON constant"),
            ("infinity", '"prefill_ms": 20.0', '"prefill_ms": Infinity', r"Non-standard JSON constant"),
            ("1e309", '"prefill_ms": 20.0', '"prefill_ms": 1e309', r"Non-finite float"),
        ]
        for name, old, new, pat in bad_cases:
            with self.subTest(anchor_case=name):
                env = FixtureEnv()
                try:
                    anchor_path = env.root / env.speed_none_rel
                    _inject_text_once(anchor_path, old, new)
                    meta = env.v1["concurrency_sweep"]["muse1"]
                    sp_entry = env.v1["speed"]["muse1"]
                    with self.assertRaisesRegex(ValueError, pat):
                        validate.check_concurrency_sweep_meta(
                            meta, "muse1", "concurrency_sweep.muse1",
                            expected_effort="none",
                            expected_revision=sp_entry["source"]["revision"],
                            anchor_speed=sp_entry,
                        )
                    with self.assertRaisesRegex(RuntimeError, pat):
                        muse_concurrency_sweep.load_level1_anchor_tps(
                            str(anchor_path), "muse1", "muse-glimmer-1.5-30b-nvfp4", "local", NEW_REV, "1024"
                        )
                finally:
                    env.close()

    def test_eval_fuego_empty_answer_counts_wrong_and_continues(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ed = tmp / "ef_40"
            ed.mkdir()
            rows = [json.dumps({"question": f"What is {i}+{i}?", "answer": f"#### {2 * i}"}) for i in range(40)]
            (ed / "gsm8k_test.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
            out_p = tmp / "stage1_40.json"
            replies = []
            for i in range(40):
                if i == 17:
                    # Immediate EOS: empty answer, 0 completion tokens, 0 rounds, 0 decode_ms/tok_per_sec.
                    replies.append({
                        "choices": [{"message": {"content": ""}}],
                        "usage": _full_usage(prompt_tokens=20, completion_tokens=0, rt=0, cached_tokens=0),
                        "timings": _full_timings(
                            prompt_tokens=20, cached_prefix_tokens=0, completion_tokens=0,
                            rounds=0, prefill_ms=0.0, decode_ms=0.0, tok_per_sec=0.0,
                            avg_tok_per_round=1.0, draft_ms_avg=0.0, verify_ms_avg=0.0,
                            saguaro_hits=0, saguaro_misses=0, mode="tp1-dflash2",
                        ),
                    })
                elif i < 20:
                    replies.append({
                        "choices": [{"message": {"content": f"#### {2 * i}"}}],
                        "usage": _full_usage(prompt_tokens=20, completion_tokens=10, rt=0, cached_tokens=0),
                        "timings": _full_timings(
                            prompt_tokens=20, cached_prefix_tokens=0, completion_tokens=10,
                            rounds=5, prefill_ms=10.0, decode_ms=100.0, tok_per_sec=100.0,
                            avg_tok_per_round=2.0, draft_ms_avg=1.0, verify_ms_avg=2.0,
                            saguaro_hits=1, saguaro_misses=1, mode="tp1-dflash2",
                        ),
                    })
                else:
                    replies.append({
                        "choices": [{"message": {"content": f"#### {2 * i}"}}],
                        "usage": _full_usage(prompt_tokens=20, completion_tokens=30, rt=0, cached_tokens=0),
                        "timings": _full_timings(
                            prompt_tokens=20, cached_prefix_tokens=0, completion_tokens=30,
                            rounds=10, prefill_ms=12.0, decode_ms=150.0, tok_per_sec=200.0,
                            avg_tok_per_round=3.0, draft_ms_avg=1.0, verify_ms_avg=2.0,
                            saguaro_hits=2, saguaro_misses=0, mode="tp1-dflash2",
                        ),
                    })
            it = iter(replies)
            with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--evaldata", str(ed), "--gsm8k", "40", "--humaneval", "0", "--parity-prompts", "0", "--out", str(out_p)]), \
                 mock.patch.object(eval_fuego, "post_chat", side_effect=lambda *a, **k: next(it)):
                eval_fuego.main()
            summary = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(summary["gsm8k_correct"], 39)
            self.assertEqual(summary["gsm8k_total"], 40)
            # 19 * 10 + 20 * 30 + 0 = 790 tokens; 19 * 0.1 + 20 * 0.15 + 0 = 4.9 s; 790 / 4.9 = 161.22 tok/s.
            self.assertEqual(summary["total_completion_tokens"], 790)
            self.assertEqual(summary["total_decode_s"], 4.9)
            self.assertEqual(summary["sustained_tok_per_sec"], round(790 / 4.9, 2))
            self.assertEqual(summary["avg_tok_per_round"], round(790 / (19 * 5 + 20 * 10), 2))

            # Also accept 1-token immediate stop (rounds=0, decode_ms=0, tok_per_sec=0) and avg_tok_per_round=0.0.
            one_tok_resp = {
                "choices": [{"message": {"content": "0"}}],
                "usage": _full_usage(prompt_tokens=20, completion_tokens=1, rt=0, cached_tokens=0),
                "timings": _full_timings(
                    prompt_tokens=20, cached_prefix_tokens=0, completion_tokens=1,
                    rounds=0, prefill_ms=5.0, decode_ms=0.0, tok_per_sec=0.0,
                    avg_tok_per_round=0.0, draft_ms_avg=0.0, verify_ms_avg=0.0,
                    saguaro_hits=0, saguaro_misses=0, mode="ds1214-tp4-switch-dspark",
                ),
            }
            ans, t, mode = eval_fuego._extract_diag_reply(
                one_tok_resp, reasoning_effort="none", expected_mode=None, ctx="GSM8K #1",
            )
            self.assertEqual(ans, "0")
            self.assertEqual(t["completion_tokens"], 1)
            self.assertEqual(mode, "ds1214-tp4-switch-dspark")

            two_tok_zero_avg = {
                "choices": [{"message": {"content": "#### 2"}}],
                "usage": _full_usage(prompt_tokens=20, completion_tokens=2, rt=0, cached_tokens=0),
                "timings": _full_timings(
                    prompt_tokens=20, cached_prefix_tokens=0, completion_tokens=2,
                    rounds=1, prefill_ms=8.0, decode_ms=12.5, tok_per_sec=160.0,
                    avg_tok_per_round=0.0, draft_ms_avg=0.0, verify_ms_avg=12.5,
                    saguaro_hits=0, saguaro_misses=0, mode="ds1214-tp4-switch-ar",
                ),
            }
            ans2, _, _ = eval_fuego._extract_diag_reply(
                two_tok_zero_avg, reasoning_effort="none", expected_mode="ds1214-tp4-switch-ar", ctx="GSM8K #2",
            )
            self.assertEqual(ans2, "#### 2")

    def test_accepts_reencoded_followups_channel_headers_and_tuning_google(self):
        env = FixtureEnv()
        try:
            # 1. Context-sweep follow-ups across Muse Off, Muse Thinking On, and DeepSeek accept
            #    fewer or more re-encoded tokens, earlier/zero/odd cached prefixes, and exact +8 bound.
            for art in (env.speed_none_art, env.speed_med_art, env.deep_speed_art):
                fr0 = art["context_sweep"]["sizes"]["1024"]["fresh"][0]
                fu0 = art["context_sweep"]["sizes"]["1024"]["followup"][0]
                fu0["prompt_tokens"] = fr0["prompt_tokens"] + 20  # re-encoded shorter than prev_pt + prev_out
                fu0["cached_prefix_tokens"] = 0  # earlier cache break
                fr1 = art["context_sweep"]["sizes"]["1024"]["fresh"][1]
                fu1 = art["context_sweep"]["sizes"]["1024"]["followup"][1]
                fu1["prompt_tokens"] = fr1["prompt_tokens"] + fr1["completion_tokens"] + fr1["reasoning_tokens"] + 200
                fu1["cached_prefix_tokens"] = fr1["prompt_tokens"] + fr1["completion_tokens"] + fr1["reasoning_tokens"] + 8
                fr2 = art["context_sweep"]["sizes"]["1024"]["fresh"][2]
                fu2 = art["context_sweep"]["sizes"]["1024"]["followup"][2]
                fu2["cached_prefix_tokens"] = fr2["prompt_tokens"] - 17  # odd and >2 below fresh prompt

            # 2. Truncated Muse eval stopping inside channel headers (low output+reasoning tokens) passes.
            env.eval_none_art["truncated_count"] = {sk: 60 for sk in validate.FIRE_SUITES}
            env.eval_none_art["token_usage"]["output_tokens"] = 165

            # 3. Workload timings.completion_tokens > completion+reasoning+32 (uncounted header tokens <= cap) passes.
            w = env.speed_med_art["workloads"]["code_python"]
            w["generated_tokens"] = w["timings"]["completion_tokens"] = w["completion_tokens"] + w["reasoning_tokens"] + 48

            # 4. Tuning Google cloud entry is allowed (only "ready" Google entries are refused).
            env.cloud["models"]["gemini-tuning-none"] = {
                "status": "tuning",
                "provider": "Google",
                "model_id": "gemini-test",
                "model_version": "gemini-test",
                "display_name": "Gemini Test",
                "reasoning_effort": "none",
                "access_path": "subscription-cli",
                "tools_enabled": False,
                "web_search_enabled": False,
                "measured_at": "2026-12-26T12:00:00Z",
                "protocol_sha256": validate.pinned_protocol_sha_for_effort("none"),
            }
            env.sync_all()
            validate.validate()
        finally:
            env.close()

    def test_committed_validate_cli_exits_zero(self):
        res = subprocess.run([sys.executable, str(REPO_ROOT / "bench/results/validate.py")], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=res.stderr)


if __name__ == "__main__":
    unittest.main()
