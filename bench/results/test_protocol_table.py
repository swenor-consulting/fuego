#!/usr/bin/env python3
"""Table-driven verification of every claim in bench/TESTING_PROTOCOL.md.

Parses the "## What the program checks" table directly from bench/TESTING_PROTOCOL.md
and requires a 1-to-1 mapping between:
- Every semicolon-separated claim in "Checked by `validate.py`" and a minimal failing
  mutation of a valid new entry in VALIDATE_CLAIM_CASES.
- Every semicolon-separated claim in "Stopped by the measuring program" and a bad
  mock-server answer or bad CLI/fixture input in PROGRAM_CLAIM_CASES.

Nobody can add or edit a claim in the protocol table without a matching test case.
"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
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
import validate  # noqa: E402

PROTOCOL_DOC = REPO_ROOT / "bench/TESTING_PROTOCOL.md"
NEW_REV = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2"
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


def _sse_lines(
    prompt_tokens=100,
    completion_tokens=32,
    rt=0,
    finish_reason="stop",
    cached_prefix_tokens=0,
    prefill_ms=50.0,
    mode="tp1-dflash2",
    content="ok",
    reasoning_content=None,
    include_done=True,
):
    usage: dict = {}
    if prompt_tokens != "__MISSING__":
        usage["prompt_tokens"] = prompt_tokens
    if completion_tokens != "__MISSING__":
        usage["completion_tokens"] = completion_tokens
    if rt != "__MISSING__":
        usage["completion_tokens_details"] = {"reasoning_tokens": rt}
    delta: dict = {}
    if content is not None:
        delta["content"] = content
    if reasoning_content is not None:
        delta["reasoning_content"] = reasoning_content
    timings: dict = {}
    if mode != "__MISSING__":
        timings["mode"] = mode
    if prefill_ms != "__MISSING__":
        timings["prefill_ms"] = prefill_ms
    if cached_prefix_tokens != "__MISSING__":
        timings["cached_prefix_tokens"] = cached_prefix_tokens
    choice: dict = {"delta": delta}
    if finish_reason != "__MISSING__":
        choice["finish_reason"] = finish_reason
    rec = {"choices": [choice], "usage": usage, "timings": timings}
    lines = [f"data: {json.dumps(rec)}\n".encode("utf-8")]
    if include_done:
        lines.append(b"data: [DONE]\n")
    return lines


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class FixtureEnv:
    """Isolated temp copy of the repo containing a valid NEW ready profile, Thinking variant,
    Stage 4 concurrency sweep (and tuning profile sweep), and Cloud reference entry.
    """

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        shutil.copytree(REPO_ROOT / "bench", self.root / "bench")
        shutil.copytree(REPO_ROOT / "scripts", self.root / "scripts")
        self._orig_root = validate.ROOT
        self._orig_report = validate.REPORT
        validate.ROOT = self.root
        validate.REPORT = self.root / "bench/results/v1.json"

        self.v1 = json.loads(validate.REPORT.read_text(encoding="utf-8"))
        self.cloud = json.loads((self.root / "bench/results/cloud_v1.json").read_text(encoding="utf-8"))
        self.stage1_art: dict = {}
        self.speed_none_art: dict = {}
        self.eval_none_art: dict = {}
        self.speed_med_art: dict = {}
        self.eval_med_art: dict = {}
        self.stage4_art: dict = {}
        self.cloud_slug = "test-cloud-none"
        self.cloud_eval_art: dict = {}
        self.cloud_speed_art: dict = {}
        self._install_new_valid_entries()

    def close(self):
        validate.ROOT = self._orig_root
        validate.REPORT = self._orig_report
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
        for sz in ("512", "1024", "2048", "4096"):
            pt = int(sz) + 12
            pf_ms = round(pt / 2.0, 2)
            prefill[sz] = {
                "prompt_tokens": pt,
                "completion_tokens": 4,
                "finish_reason": "length",
                "ttft_ms": round(pf_ms + 5.0, 2),
                "prefill_ms": pf_ms,
                "prefill_tps": round(1000.0 * pt / pf_ms, 1),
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
                if model_k == "deep":
                    fu_cached = f_pt
                elif is_think:
                    fu_cached = f_pt
                else:
                    fu_cached = f_pt + f_ct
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
        proto_sha, proto_path = validate.v15_protocol_manifest_for_effort(effort)
        proto = json.loads(proto_path.read_text(encoding="utf-8"))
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
        # Replace muse1 with a brand-new (non-legacy) v1.5 ready profile + Stage 1 + Stage 4 + medium variant
        self.stage1_rel = "bench/results/runs/muse1/stage1_new.json"
        self.speed_none_rel = "bench/results/runs/muse1/speed_new.json"
        self.eval_none_rel = "bench/results/runs/muse1/eval_new.json"
        self.speed_med_rel = "bench/results/runs/muse1/speed_med_new.json"
        self.eval_med_rel = "bench/results/runs/muse1/eval_med_new.json"
        self.stage4_rel = "bench/results/runs/muse1/concurrency_sweep_new.json"

        self.stage1_art = self._make_stage1_art("muse1", NEW_REV)
        self.speed_none_art = self._make_speed_art("muse1", "none", NEW_REV)
        self.speed_med_art = self._make_speed_art("muse1", "medium", NEW_REV)
        self.stage4_art = self._make_stage4_art("muse1", NEW_REV)

        st1_sha = self._write_json(self.stage1_rel, self.stage1_art)
        self.eval_none_art = self._make_eval_art("muse1", "none", NEW_REV, self.stage1_rel, st1_sha)
        self.eval_med_art = self._make_eval_art("muse1", "medium", NEW_REV, self.stage1_rel, st1_sha)

        # Build a clean ready cloud entry too
        cloud_proto = validate.pinned_protocol_sha_for_effort("none")
        self.cloud_eval_art = {
            "model_id": "test-model-v1",
            "reasoning_effort": "none",
            "protocol_sha256": cloud_proto,
            "access_path": "subscription-cli",
            "tools_enabled": False,
            "web_search_enabled": False,
            "scores": {sk: [40, 60] for sk in validate.FIRE_SUITES},
            "reasoning_usage": {"requests": 240, "reported": 240, "nonzero": 0, "total_tokens": 0, "max_tokens": 0},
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
            "reasoning_effort": "none",
            "output_budget": 256,
            "sizes": {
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
                        }
                        for i in range(3)
                    ]
                }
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
        self.sync_all()

    def sync_all(self):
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

        self.v1["status"]["muse1"] = "ready"
        self.v1["speed"]["muse1"] = self._speed_summary("muse1", self.speed_none_art, self.speed_none_rel, sp_none_sha)
        self.v1["quality"]["muse1"] = self._quality_summary("muse1", self.eval_none_art, self.eval_none_rel, ev_none_sha)
        self.v1.setdefault("concurrency_sweep", {})["muse1"] = {
            "artifact": self.stage4_rel,
            "sha256": st4_sha,
            "revision": NEW_REV,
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

    def write_registries(self):
        cev_sha = self._write_json(f"bench/results/runs/cloud/{self.cloud_slug}/eval.json", self.cloud_eval_art)
        csp_sha = self._write_json(f"bench/results/runs/cloud/{self.cloud_slug}/speed.json", self.cloud_speed_art)
        self.cloud_entry["eval_sha256"] = cev_sha
        self.cloud_entry["speed_sha256"] = csp_sha
        self.cloud["models"][self.cloud_slug] = self.cloud_entry
        validate.REPORT.write_text(json.dumps(self.v1, indent=2) + "\n", encoding="utf-8")
        (self.root / "bench/results/cloud_v1.json").write_text(json.dumps(self.cloud, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Column 1: Checked by validate.py — one small mutation per claim
# ---------------------------------------------------------------------------

def _m_profile_keys_and_hw(f: FixtureEnv):
    f.v1["speed"]["muse1"]["sparks"] = 2
    f.write_registries()

def _m_status_enum(f: FixtureEnv):
    f.v1["status"]["deep4-ring"] = "broken"
    f.write_registries()

def _m_references_and_harness(f: FixtureEnv):
    f.v1["references"]["muse"]["harness"]["speed"] = "bench/does_not_exist.py"
    f.write_registries()

def _m_model_efforts_and_unique_variants(f: FixtureEnv):
    f.v1["variants"]["muse1-dup"] = copy.deepcopy(f.v1["variants"]["muse1-medium"])
    f.write_registries()

def _m_engine_revision_across_stages(f: FixtureEnv):
    f.eval_none_art["engine_revision"] = "b" * 40
    f.sync_all()

def _m_model_topology_mode_across_stages(f: FixtureEnv):
    f.speed_none_art["workloads"]["code_python"]["timings"]["mode"] = "tp2-dflash2"
    f.sync_all()

def _m_non_symlink_and_sha(f: FixtureEnv):
    f.v1["speed"]["muse1"]["source"]["sha256"] = "0" * 64
    f.write_registries()

def _m_required_measured_at(f: FixtureEnv):
    f.v1["speed"]["muse1"]["source"].pop("measured_at")
    f.write_registries()

def _m_weights_rev_and_quant(f: FixtureEnv):
    f.eval_none_art["index_v1"]["weights_revision"] = "0" * 40
    f.sync_all()

def _m_max_seq_reserve(f: FixtureEnv):
    # Largest prompt in muse1-none is 32768 + 256 + 32 = 33056; budget = 256; reserve = 32 -> needs 33344
    f.speed_none_art["max_seq"] = 33343
    f.speed_none_art["context_sweep"]["max_seq"] = 33343
    f.sync_all()

def _m_stage1_ref(f: FixtureEnv):
    link = f.root / "bench/results/runs/muse1/stage1_link.json"
    os.symlink(f.root / f.stage1_rel, link)
    f.eval_none_art["stage1"] = {"artifact": "bench/results/runs/muse1/stage1_link.json", "sha256": _sha256_bytes(link.read_bytes())}
    f.sync_all()

def _m_stage1_meta(f: FixtureEnv):
    f.stage1_art["mode"] = "tp2-dflash2"
    f.sync_all()

def _m_stage1_parity_and_temp(f: FixtureEnv):
    f.stage1_art["parity_tokens"] = 32
    f.sync_all()

def _m_stage1_diag_counts_match(f: FixtureEnv):
    # Mismatch between ready profile and ready variant sharing (muse1, NEW_REV)
    f.eval_med_art["gsm8k_correct"] = 37
    f.eval_med_art["scores"]["gsm8k"] = [37, 40]
    f.sync_all()

def _m_stage1_rate_crosscheck(f: FixtureEnv):
    f.stage1_art["sustained_tok_per_sec"] = 250.0
    f.sync_all()

def _m_v15_protocol_sha(f: FixtureEnv):
    # Point a new ready entry at an old quality_v1_4 protocol manifest instead of quality_v1_5
    old_sha = validate.pinned_protocol_sha_for_effort("none")
    f.eval_none_art["protocol_sha256"] = old_sha
    f.eval_none_art["index_v1"]["protocol_sha256"] = old_sha
    f.sync_all()

def _m_eval_reasoning_effort(f: FixtureEnv):
    f.eval_med_art["reasoning_effort"] = "high"
    f.sync_all()

def _m_fire_pillars_60(f: FixtureEnv):
    f.eval_none_art["scores"]["gpqa"] = [35, 59]
    f.sync_all()

def _m_task_ids_sha256(f: FixtureEnv):
    f.eval_none_art["task_ids_sha256"]["gpqa"] = "0" * 64
    f.sync_all()

def _m_reasoning_usage(f: FixtureEnv):
    f.eval_none_art["reasoning_usage"]["nonzero"] = 1
    f.eval_none_art["reasoning_usage"]["total_tokens"] = 10
    f.eval_none_art["reasoning_usage"]["max_tokens"] = 10
    f.sync_all()

def _m_token_usage(f: FixtureEnv):
    f.eval_none_art["token_usage"]["output_tokens"] = 10
    f.sync_all()

def _m_truncated_count(f: FixtureEnv):
    f.eval_none_art["truncated_count"]["gpqa"] = 60
    f.sync_all()

def _m_solve_time(f: FixtureEnv):
    f.eval_none_art["solve_time"]["median_ms"] = 2000.0
    f.eval_none_art["solve_time"]["p90_ms"] = 1500.0
    f.sync_all()

def _m_stage3_shape_and_summary(f: FixtureEnv):
    f.v1["speed"]["muse1"]["prefix_ms"] = 999.0
    f.write_registries()

def _m_stage3_effort_and_mrt(f: FixtureEnv):
    f.speed_none_art["max_reasoning_tokens"] = 512
    f.sync_all()

def _m_workload_tokens_rsn_fr(f: FixtureEnv):
    f.speed_med_art["workloads"]["code_python"]["finish_reason"] = "length"
    f.sync_all()

def _m_workload_timings_and_avg(f: FixtureEnv):
    f.speed_none_art["avg_decode_tps"] = 999.0
    f.sync_all()

def _m_prefill_bounds_and_formula(f: FixtureEnv):
    f.speed_none_art["prefill"]["512"]["ttft_ms"] = 1.0
    f.sync_all()

def _m_prefix_cache_rules(f: FixtureEnv):
    f.speed_none_art["prefix_cache"]["turn2_prompt_tokens"] = 900
    f.sync_all()

def _m_baseline_concurrency_rules(f: FixtureEnv):
    f.speed_none_art["concurrency"]["4"]["agg_tps"] = 9999.0
    f.sync_all()

def _m_cs_shape_pids_budget(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"][1]["prompt_id"] = (
        f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["prompt_id"]
    )
    f.sync_all()

def _m_cs_fresh_prompt_and_cache(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["prompt_tokens"] = 900
    f.sync_all()

def _m_cs_followup_rules(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["sizes"]["1024"]["followup"][0]["cached_prefix_tokens"] = 0
    f.sync_all()

def _m_cs_trial_tokens_and_formula(f: FixtureEnv):
    f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["decode_tps"] = 999.0
    f.sync_all()

def _m_stage4_refused_in_variant(f: FixtureEnv):
    f.v1["variants"]["muse1-medium"]["concurrency_sweep"] = copy.deepcopy(f.v1["concurrency_sweep"]["muse1"])
    f.write_registries()

def _m_stage4_main_meta(f: FixtureEnv):
    f.stage4_art["max_concurrent_slots"] = 0
    f.sync_all()

def _m_stage4_anchor_checked_even_when_tuning(f: FixtureEnv):
    # Finding (a): set profile status to "tuning" and corrupt an anchor fresh trial;
    # Stage 4 must STILL reject it via the shared Stage 3 fresh-trial validator.
    f.speed_none_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["prompt_tokens"] = 900
    f.sync_all()
    f.v1["status"]["muse1"] = "tuning"
    f.write_registries()

def _m_stage4_stop_reason_and_coverage(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["levels"].pop("8")
    f.sync_all()

def _m_stage4_capacity_exceeded_requires_level(f: FixtureEnv):
    # Finding (d): stop_reason == "capacity_exceeded" with zero capacity_exceeded levels must fail.
    f.stage4_art["sizes"]["1024"]["stop_reason"] = "capacity_exceeded"
    f.stage4_art["sizes"]["1024"]["levels"] = {"1": {"status": "ok", "source": "context_sweep_anchor"}}
    f.stage4_art["sizes"]["1024"]["peak_concurrency"] = 1
    f.sync_all()

def _m_stage4_slots_and_timing(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["levels"]["2"]["repeats"][0]["requests"][0]["cached_prefix_tokens"] = 12
    f.sync_all()

def _m_stage4_peak_recomputation(f: FixtureEnv):
    f.stage4_art["sizes"]["1024"]["peak_concurrency"] = 2
    f.sync_all()

def _m_cloud_top_level(f: FixtureEnv):
    f.cloud["version"] = 2
    f.write_registries()

def _m_cloud_slug_provider_status(f: FixtureEnv):
    f.cloud_entry["provider"] = "OtherProvider"
    f.write_registries()

def _m_cloud_access_and_flags(f: FixtureEnv):
    f.cloud_entry["tools_enabled"] = True
    f.write_registries()

def _m_cloud_measured_at_effort_proto(f: FixtureEnv):
    f.cloud_entry["measured_at"] = "2026-12-26 12:00:00"
    f.write_registries()

def _m_cloud_unique_ident_and_default(f: FixtureEnv):
    dup = copy.deepcopy(f.cloud_entry)
    f.cloud["models"]["test-cloud-dup"] = dup
    f.write_registries()

def _m_cloud_context_limit_and_url(f: FixtureEnv):
    f.cloud_entry["context_source_url"] = "http://insecure.example.com"
    f.write_registries()

def _m_cloud_eval_checks(f: FixtureEnv):
    f.cloud_eval_art["reasoning_usage"]["nonzero"] = 1
    f.write_registries()

def _m_cloud_speed_checks(f: FixtureEnv):
    f.cloud_speed_art["sizes"]["1024"]["fresh"][0]["completion_tokens"] = 50
    f.write_registries()

def _m_speed_loopback_url(f: FixtureEnv):
    f.speed_none_art["url"] = "http://192.168.1.50:18080"
    f.sync_all()

def _m_unified_typed_schema(f: FixtureEnv):
    # Finding (c): object under a number field (avg_tok_per_round in stage1.json) must be refused.
    f.stage1_art["avg_tok_per_round"] = {"leaked": "object"}
    f.sync_all()

def _m_committed_validate_exits_0(f: FixtureEnv):
    # Corrupting v1.json makes validate.py fail (complemented by explicit committed-repo exit-0 test).
    f.v1["version"] = 99
    f.write_registries()


VALIDATE_CLAIM_CASES: list[tuple[str, object]] = [
    # Row 1
    ("fixed local profile keys (`muse1`, `muse2`, `muse4`, `deep4-switch`, `deep4-ring`) and `(model, sparks, topology)` match", _m_profile_keys_and_hw),
    ("`status` enum (`ready`, `tuning`, `planned`)", _m_status_enum),
    ("valid `references` (`model_card`, optional `drafter_card`) and existing `harness` paths", _m_references_and_harness),
    ("model-allowed `reasoning_effort` and unique `(profile, reasoning_effort)` variants", _m_model_efforts_and_unique_variants),
    ("identical non-zero 40-char `engine_revision` across `v1.json` sources and all stage artifacts", _m_engine_revision_across_stages),
    ("exact `model`, `topology`, and `mode` across stages", _m_model_topology_mode_across_stages),
    ("non-symlink in-repo artifacts with matching SHA-256", _m_non_symlink_and_sha),
    ("required UTC `measured_at` on new ready `speed`/`quality` sources (and Stage 4 / cloud)", _m_required_measured_at),
    ("`index_v1.weights_revision` (non-zero 40-char) and non-empty `quantization`", _m_weights_rev_and_quant),
    ("matching positive `max_seq` in `speed.json` and `context_sweep` `>= largest prompt + whole budget + 32` (one 32-token reserve for Muse 32 and DeepSeek 16)", _m_max_seq_reserve),
    # Row 2
    ("`eval.json` references non-symlink `stage1.json` (`artifact` + `sha256`)", _m_stage1_ref),
    ("`stage1.json` matching `model`, `topology`, `mode`, and `engine_revision`", _m_stage1_meta),
    ('`stage1.json` `reasoning_effort == "none"`, `temperature == 0`, `parity_tokens == 64`, `parity_matched == 5`, `parity_total == 5`, and `exact_match_ar == true`', _m_stage1_parity_and_temp),
    ("`gsm8k_total == 40` and `humaneval_total == 20` with matching counts across `stage1.json`, `eval.json`, `v1.json`, and ready entries sharing `(profile, engine_revision)`", _m_stage1_diag_counts_match),
    ("`stage1.json` positive `total_completion_tokens`, `total_decode_s`, and `sustained_tok_per_sec` cross-check", _m_stage1_rate_crosscheck),
    # Row 3
    ("`protocol_sha256` in `v1.json` `index_v1` and `eval.json` matches the pinned `quality_v1_5` manifest for the entry's `reasoning_effort` (on-disk manifest verified against `V15_MANIFEST_SHAS`)", _m_v15_protocol_sha),
    ("matching `reasoning_effort` in `eval.json`", _m_eval_reasoning_effort),
    ("all 4 FIRE pillars (`mmlu_pro`, `gpqa`, `livecodebench`, `ifeval`) have denominator `60` and match `eval.json`", _m_fire_pillars_60),
    ("all 4 `task_ids_sha256` in `eval.json` match the manifest", _m_task_ids_sha256),
    ("`reasoning_usage` (`240/240`, internal bounds, `nonzero == 0` for `none`, `max_tokens <= manifest limit`)", _m_reasoning_usage),
    ("`token_usage` (`240/240`, input/output/combined bounds against manifest limit)", _m_token_usage),
    ("`truncated_count` (`4` suites in `0..60`, lower-bounded by output+reasoning tokens)", _m_truncated_count),
    ("`solve_time` (`http_submit_to_body`, `240/240`, necessary bounds for mean, median and p90)", _m_solve_time),
    # Row 4
    ('exact 5 workloads, 4 prefill sizes (`512/1024/2048/4096`), `prefix_cache`, baseline `concurrency` (`{"1", "4"} <= keys`), and `v1.json` summary match', _m_stage3_shape_and_summary),
    ("`reasoning_effort` and `max_reasoning_tokens` (`1..16384` Thinking On, forbidden for `none`, matching `context_sweep`)", _m_stage3_effort_and_mrt),
    ('workload tokens/reasoning/`finish_reason` (`256` & `rt == 0` for `none`, or `80..16384` + `finish_reason == "stop"` + `ct + rt <= 256 + mrt` for Thinking On)', _m_workload_tokens_rsn_fr),
    ("workload `timings` reconciliation (`prompt_tokens`, `completion_tokens`, `cached_prefix_tokens`), `decode_tps` formula, and `avg_decode_tps`", _m_workload_timings_and_avg),
    ("prefill `completion_tokens`/`finish_reason` bounds, `ttft_ms >= prefill_ms`, and `prefill_tps` formula", _m_prefill_bounds_and_formula),
    ("`prefix_cache` per-turn tokens/reasoning/`finish_reason`, `turn2_prompt_tokens > turn1_prompt_tokens`, `turn2_cached_tokens`, and `speedup_x`", _m_prefix_cache_rules),
    ("baseline `concurrency` `users`, `total_tokens` cap, `avg_ttft_ms <= wall_s`, and `agg_tps` formula", _m_baseline_concurrency_rules),
    ("`context_sweep` `1024/8192/32768` x `3` fresh + `3` followup (`18` trials), unique `prompt_id`, and `output_budget == 256`", _m_cs_shape_pids_budget),
    ("`context_sweep` fresh `prompt_tokens` (`+/- 32`) and `cached_prefix_tokens` (`0`, or `0`/`68` Muse)", _m_cs_fresh_prompt_and_cache),
    ("`context_sweep` follow-up prompt/cache rules (DeepSeek, Muse Off, Muse Thinking On SWA intact/wrapped & zero-reasoning)", _m_cs_followup_rules),
    ("`context_sweep` per-trial token/reasoning/`finish_reason` rules and `decode_tps` formula", _m_cs_trial_tokens_and_formula),
    # Row 5
    ('refuses `"concurrency_sweep"` in any variant (`planned: TASK-35`)', _m_stage4_refused_in_variant),
    ('main-profile artifact SHA-256, non-symlink path, matching `revision`, `setup`, `model`, `topology`, `reasoning_effort == "none"`, `output_budget == 256`, and positive `max_concurrent_slots`', _m_stage4_main_meta),
    ("sizes subset of `1024/8192/32768` and Level 1 `context_sweep_anchor` verified against registered Stage 3 speed artifact (labels, `engine_revision`, `output_budget`, and all 3 fresh trials via the Stage 3 fresh-trial validator regardless of profile status)", _m_stage4_anchor_checked_even_when_tuning),
    ('valid `stop_reason` and `peak_confirmed` (`false` on `safety_limit`) with `1, 2, 4, 8` coverage unless `stop_reason == "capacity_exceeded"`', _m_stage4_stop_reason_and_coverage),
    ('`stop_reason == "capacity_exceeded"` requires at least one confirmed `capacity_exceeded` level (`c != 1`, `reason == "server_capacity"`, `confirmed == true`)', _m_stage4_capacity_exceeded_requires_level),
    ("`3` repeats x `c` slots with `ok == true`, non-empty `prompt_id`, `prompt_tokens` (`+/- 32`), `cached_prefix_tokens` (`0`, or `0`/`68` Muse), `reasoning_tokens == 0`, and `decode_tps` formula", _m_stage4_slots_and_timing),
    ("recomputed `peak_concurrency` across all `ok` levels by unrounded `(median_total_tps, -c)`", _m_stage4_peak_recomputation),
    # Row 6
    ("top-level keys, `version == 1`, and `none` `protocol_sha256`", _m_cloud_top_level),
    ("valid slug, provider, `status`, `model_id`, and `display_name`", _m_cloud_slug_provider_status),
    ('`access_path == "subscription-cli"`, `tools_enabled == false`, and `web_search_enabled == false`', _m_cloud_access_and_flags),
    ("UTC `measured_at`, valid `reasoning_effort`, and matching per-effort `protocol_sha256`", _m_cloud_measured_at_effort_proto),
    ("unique `(provider, model_id, model_version, reasoning_effort)` and unique `is_default: true` per `(provider, model_id)`", _m_cloud_unique_ident_and_default),
    ("optional positive `context_limit` and `https://` `context_source_url`", _m_cloud_context_limit_and_url),
    ("cloud `eval.json` non-symlink SHA-256, 4x60 suites, `reasoning_usage` (`240/240`, `nonzero == 0` & `total_tokens == 0` for `none`), and optional provider-matched `solve_time`", _m_cloud_eval_checks),
    ('cloud ready `speed.json` non-symlink SHA-256, `output_budget == 256`, 3 fresh trials per size (`short/1024/8192/32768`), unique `prompt_id` per size, uniform `delivery` (`streamed` with decode timing or `buffered` omitting `ttft_ms`/`decode_tps`), `completion_tokens >= 80`, `token_source == "provider"`, `reasoning_tokens >= 0` (`0` for `none`), and `prompt_tokens` (`+/- 32` non-`short`)', _m_cloud_speed_checks),
    # Row 7
    ("loopback-sanitized `url` on new ready `speed.json`", _m_speed_loopback_url),
    ("one typed schema check across every allowed field of every new local artifact (int, finite number, bool, short text `<= 128` chars, or named container, refusing unknown keys and wrong types such as objects under number fields)", _m_unified_typed_schema),
    ("`python3 bench/results/validate.py` exits 0 on committed registries", _m_committed_validate_exits_0),
]


# ---------------------------------------------------------------------------
# Column 2: Stopped by the measuring program — bad mock-server answer / input
# ---------------------------------------------------------------------------

def _p_reject_bad_engine_rev(tc: unittest.TestCase, tmp: Path):
    for mod, argv in (
        (eval_fuego, ["eval_fuego.py", "--engine-revision", "0" * 40, "--gsm8k", "0", "--humaneval", "0", "--parity-prompts", "0"]),
        (ds1214_head_to_head, ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--label", "t", "--out", str(tmp / "a.json"), "--engine-revision", "0" * 40]),
        (muse_context_sweep, ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--out", str(tmp / "b.json"), "--engine-revision", "not-a-sha"]),
    ):
        with mock.patch.object(sys, "argv", argv):
            with tc.assertRaises(ValueError):
                mod.main()

def _p_stage3_max_model_len(tc: unittest.TestCase, tmp: Path):
    for mod in (ds1214_head_to_head, muse_context_sweep):
        with mock.patch.object(mod.urllib.request, "urlopen", return_value=_FakeJsonResp({"data": [{"id": "m", "max_model_len": 0}]})):
            with tc.assertRaises(RuntimeError):
                mod.detect_model_info("http://127.0.0.1:18080")

def _p_cs_timings_mode(tc: unittest.TestCase, tmp: Path):
    modes = iter(["tp1-dflash2", "tp2-dflash2"])
    def fake_sse(url, model, msgs, max_tokens=256, reasoning_effort="none", max_reasoning_tokens=None, allow_empty_completion=False):
        if allow_empty_completion:
            return {"prompt_tokens": 6, "cached_prefix_tokens": 0, "completion_tokens": 2, "reasoning_tokens": 0, "ttft_ms": 1.0, "decode_tps": 10.0, "total_ms": 2.0, "finish_reason": "stop", "mode": "tp1-dflash2", "_text": "ok"}
        return {"prompt_tokens": 1024, "cached_prefix_tokens": 0, "completion_tokens": 256, "reasoning_tokens": 0, "ttft_ms": 50.0, "decode_tps": 100.0, "total_ms": 2600.0, "finish_reason": "length", "mode": next(modes, "tp1-dflash2"), "_text": "answer"}
    with mock.patch.object(sys, "argv", ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--engine-revision", NEW_REV, "--sizes", "1024", "--reps", "1", "--out", str(tmp / "cs_mode.json")]), \
         mock.patch.object(muse_context_sweep, "detect_model_info", return_value=("m", 36864)), \
         mock.patch.object(muse_context_sweep, "build_prompt_for_target", return_value="CAL\nbody"), \
         mock.patch.object(muse_context_sweep, "sse_chat", side_effect=fake_sse):
        with tc.assertRaisesRegex(RuntimeError, "Inconsistent timings.mode"):
            muse_context_sweep.main()

def _p_eval_fuego_bad_temp(tc: unittest.TestCase, tmp: Path):
    with mock.patch.object(sys, "argv", ["eval_fuego.py", "--temperature", "-0.1", "--gsm8k", "0", "--humaneval", "0", "--parity-prompts", "0"]):
        with tc.assertRaises(ValueError):
            eval_fuego.main()

def _p_eval_fuego_parity_empty_or_mismatch(tc: unittest.TestCase, tmp: Path):
    out_p = tmp / "ef_parity.json"
    calls = []
    def fake_post(url, model, msgs, max_tokens=512, temperature=0.0, use_spec=True, reasoning_effort="none"):
        calls.append((temperature, use_spec))
        content = "" if len(calls) <= 2 else ("a" if not use_spec else "b")
        return {"choices": [{"message": {"content": content}}], "timings": {"mode": "tp1-dflash2"}}
    with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--gsm8k", "0", "--humaneval", "0", "--parity-prompts", "2", "--parity-tokens", "64", "--out", str(out_p)]), \
         mock.patch.object(eval_fuego, "post_chat", side_effect=fake_post):
        eval_fuego.main()
    summary = json.loads(out_p.read_text(encoding="utf-8"))
    tc.assertEqual(summary["temperature"], 0.0)
    tc.assertEqual(summary["parity_tokens"], 64)
    tc.assertFalse(summary["exact_match_ar"])
    tc.assertEqual(summary["parity_matched"], 0)
    tc.assertTrue(all(t == 0.0 for t, _ in calls))

def _p_eval_fuego_short_dataset(tc: unittest.TestCase, tmp: Path):
    ed = tmp / "evaldata"
    ed.mkdir(exist_ok=True)
    (ed / "gsm8k_test.jsonl").write_text(json.dumps({"question": "1+1", "answer": "#### 2"}) + "\n", encoding="utf-8")
    with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--evaldata", str(ed), "--gsm8k", "5", "--humaneval", "0", "--parity-prompts", "0"]):
        with tc.assertRaisesRegex(ValueError, "has only 1 rows"):
            eval_fuego.main()

def _p_eval_broad_harness_sha(tc: unittest.TestCase, tmp: Path):
    proto = json.loads((REPO_ROOT / "bench/results/quality_v1_5_protocol.json").read_text(encoding="utf-8"))
    proto["harness_sha256"] = "0" * 64
    args = mock.MagicMock(reasoning_effort="none", temperature=0.0, top_p=1.0, mmlu_pro=60, gpqa=60, livecodebench=60, ifeval=60)
    with tc.assertRaisesRegex(RuntimeError, "harness_sha256 mismatch"):
        eval_broad.enforce_protocol(proto, args)

def _p_eval_broad_deps(tc: unittest.TestCase, tmp: Path):
    proto = json.loads((REPO_ROOT / "bench/results/quality_v1_5_protocol.json").read_text(encoding="utf-8"))
    args = mock.MagicMock(reasoning_effort="none", temperature=0.0, top_p=1.0, mmlu_pro=60, gpqa=60, livecodebench=60, ifeval=60)
    with mock.patch.object(eval_broad, "langdetect", None):
        with tc.assertRaisesRegex(RuntimeError, "langdetect and nltk"):
            eval_broad.enforce_protocol(proto, args)

def _p_eval_broad_decoding_and_counts(tc: unittest.TestCase, tmp: Path):
    proto = json.loads((REPO_ROOT / "bench/results/quality_v1_5_protocol.json").read_text(encoding="utf-8"))
    with mock.patch.object(eval_broad, "langdetect", object()), mock.patch.object(eval_broad, "nltk", object()):
        for bad_kwargs in (
            {"reasoning_effort": "medium"},
            {"temperature": 0.5},
            {"top_p": 0.9},
            {"gpqa": 59},
        ):
            base = dict(reasoning_effort="none", temperature=0.0, top_p=1.0, mmlu_pro=60, gpqa=60, livecodebench=60, ifeval=60)
            base.update(bad_kwargs)
            with tc.assertRaises(RuntimeError):
                eval_broad.enforce_protocol(proto, mock.MagicMock(**base))

def _p_eval_broad_task_ids(tc: unittest.TestCase, tmp: Path):
    proto = json.loads((REPO_ROOT / "bench/results/quality_v1_5_protocol.json").read_text(encoding="utf-8"))
    bad_rows = [{"question_id": str(i)} for i in range(60)]
    with tc.assertRaisesRegex(RuntimeError, "task_ids_sha256"):
        eval_broad.verify_task_ids_digest("mmlu_pro", bad_rows, proto)
    with tc.assertRaisesRegex(RuntimeError, "count 1 != protocol total 60"):
        eval_broad.verify_task_ids_digest("mmlu_pro", bad_rows[:1], proto)

def _p_eval_broad_empty_ifeval(tc: unittest.TestCase, tmp: Path):
    tc.assertFalse(eval_broad.check_ifeval_instruction("punctuation:no_comma", {}, "   "))

def _p_eval_broad_lcb_isolated(tc: unittest.TestCase, tmp: Path):
    row = {
        "public_test_cases": json.dumps([{"input": "2\n", "output": "4\n", "testtype": "stdin"}]),
        "private_test_cases": "[]",
        "metadata": "{}",
    }
    tc.assertTrue(eval_broad.check_livecodebench(row, "print(int(input()) * 2)"))
    tc.assertFalse(eval_broad.check_livecodebench(row, "print(int(input()) + 1)"))

def _p_eval_broad_no_mrt(tc: unittest.TestCase, tmp: Path):
    sent = []
    def fake_urlopen(req, timeout=None):
        sent.append(json.loads(req.data.decode("utf-8")))
        return _FakeJsonResp({"choices": [{"message": {"content": "ok"}}]})
    with mock.patch.object(eval_broad.urllib.request, "urlopen", side_effect=fake_urlopen):
        eval_broad.post_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], reasoning_effort="high")
    tc.assertEqual(len(sent), 1)
    tc.assertNotIn("max_reasoning_tokens", sent[0])

def _p_stage3_temp_and_effort_args(tc: unittest.TestCase, tmp: Path):
    sent = []
    def cap(req, timeout=None):
        sent.append(json.loads(req.data.decode("utf-8")))
        return _FakeSSEResp(_sse_lines())
    with mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=cap):
        ds1214_head_to_head.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, extra={"reasoning_effort": "none"})
    with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", side_effect=cap):
        muse_context_sweep.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, reasoning_effort="none")
    tc.assertEqual([p["temperature"] for p in sent], [0.0, 0.0])
    for argv, mod in (
        (["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--label", "t", "--out", str(tmp / "x.json"), "--engine-revision", NEW_REV, "--reasoning-effort", "none", "--max-reasoning-tokens", "100"], ds1214_head_to_head),
        (["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--out", str(tmp / "y.json"), "--engine-revision", NEW_REV, "--reasoning-effort", "medium"], muse_context_sweep),
    ):
        with mock.patch.object(sys, "argv", argv):
            with tc.assertRaises(ValueError):
                mod.main()

def _p_sse_malformed_json(tc: unittest.TestCase, tmp: Path):
    for bad in ([b"data: {bad\n", b"data: [DONE]\n"], [b"data: [1,2]\n", b"data: [DONE]\n"]):
        with mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", return_value=_FakeSSEResp(bad)):
            with tc.assertRaises(RuntimeError):
                ds1214_head_to_head.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, extra={"reasoning_effort": "none"})
        with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", return_value=_FakeSSEResp(bad)):
            with tc.assertRaises(RuntimeError):
                muse_context_sweep.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, reasoning_effort="none")

def _p_sse_premature_eof(tc: unittest.TestCase, tmp: Path):
    bad = _sse_lines(include_done=False)
    with mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", return_value=_FakeSSEResp(bad)):
        with tc.assertRaisesRegex(RuntimeError, r"without \[DONE\]"):
            ds1214_head_to_head.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, extra={"reasoning_effort": "none"})
    with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", return_value=_FakeSSEResp(bad)):
        with tc.assertRaisesRegex(RuntimeError, r"without \[DONE\]"):
            muse_context_sweep.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, reasoning_effort="none")

def _p_sse_zero_visible(tc: unittest.TestCase, tmp: Path):
    bad = _sse_lines(content=None)
    with mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", return_value=_FakeSSEResp(bad)):
        with tc.assertRaisesRegex(RuntimeError, "No visible content tokens"):
            ds1214_head_to_head.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, extra={"reasoning_effort": "none"})
    with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", return_value=_FakeSSEResp(bad)):
        with tc.assertRaisesRegex(RuntimeError, "No visible content tokens"):
            muse_context_sweep.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, reasoning_effort="none")

def _p_sse_missing_usage_or_fr(tc: unittest.TestCase, tmp: Path):
    for kw in (
        {"prompt_tokens": "__MISSING__"},
        {"completion_tokens": "__MISSING__"},
        {"rt": "__MISSING__"},
        {"finish_reason": "__MISSING__"},
    ):
        bad = _sse_lines(**kw)
        with mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", return_value=_FakeSSEResp(bad)):
            with tc.assertRaises(RuntimeError):
                ds1214_head_to_head.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, extra={"reasoning_effort": "none"})
        with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", return_value=_FakeSSEResp(bad)):
            with tc.assertRaises(RuntimeError):
                muse_context_sweep.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, reasoning_effort="none")

def _p_sse_none_reasoning_forbidden(tc: unittest.TestCase, tmp: Path):
    for bad in (_sse_lines(reasoning_content="thought"), _sse_lines(rt=4)):
        with mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", return_value=_FakeSSEResp(bad)):
            with tc.assertRaises(RuntimeError):
                ds1214_head_to_head.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, extra={"reasoning_effort": "none"})
        with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", return_value=_FakeSSEResp(bad)):
            with tc.assertRaises(RuntimeError):
                muse_context_sweep.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, reasoning_effort="none")

def _p_sse_thinking_over_budget(tc: unittest.TestCase, tmp: Path):
    bad = _sse_lines(completion_tokens=40, rt=100)
    with mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", return_value=_FakeSSEResp(bad)):
        with tc.assertRaisesRegex(RuntimeError, "exceeds"):
            ds1214_head_to_head.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, extra={"reasoning_effort": "medium", "max_reasoning_tokens": 64})
    with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", return_value=_FakeSSEResp(bad)):
        with tc.assertRaisesRegex(RuntimeError, "exceeds"):
            muse_context_sweep.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, reasoning_effort="medium", max_reasoning_tokens=64)

def _p_cached_prefix_required(tc: unittest.TestCase, tmp: Path):
    # Context sweep sse_chat requires timings.cached_prefix_tokens on every request
    bad = _sse_lines(cached_prefix_tokens="__MISSING__")
    with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", return_value=_FakeSSEResp(bad)):
        with tc.assertRaisesRegex(RuntimeError, "cached_prefix_tokens"):
            muse_context_sweep.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, reasoning_effort="none")
    # ds1214_head_to_head workload requires timings.cached_prefix_tokens
    calls = [0]
    def h2h_http(req, timeout=None):
        calls[0] += 1
        return _FakeSSEResp(_sse_lines(cached_prefix_tokens="__MISSING__" if calls[0] == 2 else 0, completion_tokens=256))
    with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", NEW_REV, "--concurrency", "1", "--out", str(tmp / "c.json")]), \
         mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864)), \
         mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=h2h_http):
        with tc.assertRaisesRegex(RuntimeError, "cached_prefix_tokens"):
            ds1214_head_to_head.main()

def _p_prefill_ms_required(tc: unittest.TestCase, tmp: Path):
    calls = [0]
    def h2h_http(req, timeout=None):
        calls[0] += 1
        return _FakeSSEResp(_sse_lines(prefill_ms="__MISSING__" if calls[0] == 7 else 50.0, completion_tokens=256))
    with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", NEW_REV, "--concurrency", "1", "--out", str(tmp / "p.json")]), \
         mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864)), \
         mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=h2h_http):
        with tc.assertRaisesRegex(RuntimeError, "timings.prefill_ms"):
            ds1214_head_to_head.main()

def _p_thinking_finish_reason_stop(tc: unittest.TestCase, tmp: Path):
    calls = [0]
    def h2h_http(req, timeout=None):
        calls[0] += 1
        rt = 0 if calls[0] == 1 else 10
        fr = "length" if calls[0] == 2 else "stop"
        return _FakeSSEResp(_sse_lines(completion_tokens=120, rt=rt, finish_reason=fr))
    with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", NEW_REV, "--reasoning-effort", "medium", "--max-reasoning-tokens", "512", "--concurrency", "1", "--out", str(tmp / "th.json")]), \
         mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 49152)), \
         mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=h2h_http):
        with tc.assertRaisesRegex(RuntimeError, "finish_reason='length'"):
            ds1214_head_to_head.main()

def _p_prefix_full_turn2_and_zero_conc(tc: unittest.TestCase, tmp: Path):
    # Verify Turn 2 sends full Turn 1 text (> 600 chars) and zero concurrency tokens stops
    long_reply = "A" * 700
    seen_msgs = []
    calls = [0]
    def h2h_http(req, timeout=None):
        calls[0] += 1
        body = json.loads(req.data.decode("utf-8"))
        seen_msgs.append(body["messages"])
        if calls[0] == 11:
            return _FakeSSEResp(_sse_lines(completion_tokens=32, content=long_reply))
        if calls[0] == 13:
            return _FakeSSEResp(_sse_lines(completion_tokens=0))
        return _FakeSSEResp(_sse_lines(completion_tokens=256 if 2 <= calls[0] <= 6 else 32))
    with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", NEW_REV, "--concurrency", "1", "--out", str(tmp / "pc.json")]), \
         mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864)), \
         mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=h2h_http):
        with tc.assertRaises(RuntimeError):
            ds1214_head_to_head.main()
    # Call 12 (index 11) is Turn 2 of prefix probe
    tc.assertEqual(seen_msgs[11][1]["role"], "assistant")
    tc.assertEqual(seen_msgs[11][1]["content"], long_reply)

def _p_stage4_routes_through_sse_chat(tc: unittest.TestCase, tmp: Path):
    calls = [0]
    def bad_http(req, timeout=None):
        calls[0] += 1
        if calls[0] == 2:
            return _FakeSSEResp(_sse_lines(rt=2, prompt_tokens=1024, completion_tokens=256))
        return _FakeSSEResp(_sse_lines(prompt_tokens=1024, completion_tokens=256))
    with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", side_effect=bad_http):
        with tc.assertRaisesRegex(RuntimeError, "Emitted reasoning_tokens=2"):
            muse_concurrency_sweep.run_level_repeat("http://127.0.0.1:18080", "m", "muse1", 1024, "body", 1, 1, 1, 256)

def _p_stage4_anchor_meta_and_count(tc: unittest.TestCase, tmp: Path):
    bad_anchor = tmp / "anchor.json"
    bad_anchor.write_text(json.dumps({"model": "m", "topology": "local", "context_sweep": {"setup": "muse1", "topology": "local", "engine_revision": NEW_REV, "sizes": {"1024": {"fresh": [{"completion_tokens": 256, "total_ms": 1000.0}]}}}}), encoding="utf-8")
    with tc.assertRaisesRegex(RuntimeError, "expected 3 trials"):
        muse_concurrency_sweep.load_level1_anchor_tps(str(bad_anchor), "muse1", "m", "local", NEW_REV, "1024")

def _p_stage4_checkpoint_binding(tc: unittest.TestCase, tmp: Path):
    ckpt = tmp / "ckpt.json"
    muse_concurrency_sweep.load_or_init_checkpoint(ckpt, {"setup": "muse1", "harness_sha256": "aaa"})
    with tc.assertRaisesRegex(RuntimeError, "Checkpoint metadata mismatch"):
        muse_concurrency_sweep.load_or_init_checkpoint(ckpt, {"setup": "muse1", "harness_sha256": "bbb"})

def _p_stage4_capacity_reproducible_and_noncap(tc: unittest.TestCase, tmp: Path):
    # First attempt gets 429 capacity, second attempt succeeds -> non-reproducible capacity error aborts
    attempts = [0]
    def fake_repeat(*args, **kwargs):
        attempts[0] += 1
        if attempts[0] == 1:
            return None, True
        return {"repeat": 1, "wall_ms": 1000.0, "requests": [{"completion_tokens": 256, "total_ms": 1000.0}]}, False
    ckpt = {"_meta": {}, "sizes": {}}
    with mock.patch.object(muse_concurrency_sweep, "run_level_repeat", side_effect=fake_repeat):
        with tc.assertRaisesRegex(RuntimeError, "Non-reproducible capacity error"):
            muse_concurrency_sweep.measure_pass_resumable("http://127.0.0.1:18080", "m", "muse1", 1024, "body", 2, 1, 3, 256, ckpt, None)
    # Non-capacity HTTP 500 aborts immediately
    calls = [0]
    def err500(req, timeout=None):
        calls[0] += 1
        if calls[0] == 2:
            raise urllib.error.HTTPError("http://127.0.0.1:18080/v1/chat/completions", 500, "Internal", {}, BytesIO(b"boom"))
        return _FakeSSEResp(_sse_lines(prompt_tokens=1024, completion_tokens=256))
    with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", side_effect=err500):
        with tc.assertRaisesRegex(RuntimeError, "HTTP Error 500"):
            muse_concurrency_sweep.run_level_repeat("http://127.0.0.1:18080", "m", "muse1", 1024, "body", 1, 1, 1, 256)

def _p_stage4_invalid_slot_fields(tc: unittest.TestCase, tmp: Path):
    for bad_kw in (
        {"prompt_tokens": 1024, "completion_tokens": 200, "cached_prefix_tokens": 0},
        {"prompt_tokens": 900, "completion_tokens": 256, "cached_prefix_tokens": 0},
        {"prompt_tokens": 1024, "completion_tokens": 256, "cached_prefix_tokens": 12},
    ):
        calls = [0]
        def bad_slot(req, timeout=None, _kw=bad_kw):
            calls[0] += 1
            if calls[0] == 1:
                return _FakeSSEResp(_sse_lines(prompt_tokens=10, completion_tokens=2))
            return _FakeSSEResp(_sse_lines(**_kw))
        with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", side_effect=bad_slot):
            with tc.assertRaises(RuntimeError):
                muse_concurrency_sweep.run_level_repeat("http://127.0.0.1:18080", "m", "muse1", 1024, "body", 1, 1, 1, 256)

def _p_stage4_recheck_doubling_midpoint(tc: unittest.TestCase, tmp: Path):
    # Anchor L1 = 100 tok/s; c=2 gets 200, c=4 gets 150 (dip -> recheck -> still 150, STILL doubles to c=8!),
    # c=8 gets 120 (dip -> recheck -> stops with decline); midpoint between best=2 and neighbors (1, 4) -> tests c=3!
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
    tc.assertTrue(res["levels"]["8"].get("rechecked"))
    tc.assertEqual(res["peak_concurrency"], 2)

def _p_scripts_omit_text_and_preview(tc: unittest.TestCase, tmp: Path):
    secret = "SECRET_GENERATED_TEXT_MARKER"
    out_h2h = tmp / "priv_h2h.json"
    out_cs = tmp / "priv_cs.json"
    def fake_http(req, timeout=None):
        return _FakeSSEResp(_sse_lines(prompt_tokens=1024, completion_tokens=256, content=secret))
    with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", NEW_REV, "--concurrency", "1", "--out", str(out_h2h)]), \
         mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864)), \
         mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=fake_http):
        ds1214_head_to_head.main()
    with mock.patch.object(sys, "argv", ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--engine-revision", NEW_REV, "--sizes", "1024", "--reps", "1", "--out", str(out_cs)]), \
         mock.patch.object(muse_context_sweep, "detect_model_info", return_value=("m", 36864)), \
         mock.patch.object(muse_context_sweep, "build_prompt_for_target", return_value="CAL\nbody"), \
         mock.patch.object(muse_context_sweep.urllib.request, "urlopen", side_effect=fake_http):
        muse_context_sweep.main()
    for p in (out_h2h, out_cs):
        raw = p.read_text(encoding="utf-8")
        tc.assertNotIn(secret, raw)
        tc.assertNotIn('"preview"', raw)
        tc.assertNotIn('"_text"', raw)


PROGRAM_CLAIM_CASES: list[tuple[str, object]] = [
    # Row 1
    ("`eval_fuego.py` (when `--engine-revision` is passed), `ds1214_head_to_head.py`, and `muse_context_sweep.py` reject invalid or all-zero `--engine-revision`", _p_reject_bad_engine_rev),
    ("both Stage 3 programs read `max_model_len` from `/v1/models`, write `max_seq`, and stop if missing or invalid", _p_stage3_max_model_len),
    ("`muse_context_sweep.py` stops if `timings.mode` is missing or changes across trials", _p_cs_timings_mode),
    # Row 2
    ("`eval_fuego.py` rejects negative or non-finite `--temperature`", _p_eval_fuego_bad_temp),
    ("`eval_fuego.py` writes `temperature` and `parity_tokens`, runs parity at `temperature = 0.0` (`use_spec=False` vs `True`), and sets `exact_match_ar = false` on empty or mismatched outputs", _p_eval_fuego_parity_empty_or_mismatch),
    ("`eval_fuego.py` stops if `gsm8k_test.jsonl` or `humaneval.jsonl` has fewer rows than requested", _p_eval_fuego_short_dataset),
    # Row 3
    ("`eval_broad.py --protocol` stops on `harness_sha256` mismatch against the manifest", _p_eval_broad_harness_sha),
    ("`eval_broad.py --protocol` stops if `langdetect` or `nltk` is missing", _p_eval_broad_deps),
    ("`eval_broad.py --protocol` stops on `reasoning_effort`, `temperature`, `top_p`, or `60`-item count mismatch against the manifest", _p_eval_broad_decoding_and_counts),
    ("`eval_broad.py --protocol` stops on runtime `task_ids_sha256` or row-count mismatch before scoring", _p_eval_broad_task_ids),
    ("`eval_broad.py` rejects empty IFEval responses", _p_eval_broad_empty_ifeval),
    ("`eval_broad.py` grades LiveCodeBench in isolated resource-limited subprocesses", _p_eval_broad_lcb_isolated),
    ("`eval_broad.py` never sends `max_reasoning_tokens` in `post_chat`", _p_eval_broad_no_mrt),
    # Row 4
    ("both Stage 3 programs hardcode `temperature = 0.0` and reject invalid `--reasoning-effort` or `--max-reasoning-tokens` (`1..16384`, forbidden for `none`)", _p_stage3_temp_and_effort_args),
    ("`sse_chat` in both Stage 3 programs stops on malformed or non-object SSE JSON", _p_sse_malformed_json),
    ("`sse_chat` in both Stage 3 programs stops on premature EOF without `[DONE]`", _p_sse_premature_eof),
    ("`sse_chat` in both Stage 3 programs stops on zero visible tokens on measured requests (never substituting stream-end for TTFT)", _p_sse_zero_visible),
    ("`sse_chat` in both Stage 3 programs stops on missing or invalid `prompt_tokens`, `completion_tokens`, `reasoning_tokens`, or `finish_reason`", _p_sse_missing_usage_or_fr),
    ('`sse_chat` in both Stage 3 programs stops on `reasoning_content` or non-zero `reasoning_tokens` when `reasoning_effort == "none"`', _p_sse_none_reasoning_forbidden),
    ("`sse_chat` in both Stage 3 programs stops on Thinking On over-budget totals (`completion_tokens + reasoning_tokens > max_tokens + max_reasoning_tokens`)", _p_sse_thinking_over_budget),
    ("`timings.cached_prefix_tokens` is required in workloads, prefix probe Turn 2, and every context-sweep request", _p_cached_prefix_required),
    ("`timings.prefill_ms` is required in every prefill request", _p_prefill_ms_required),
    ('Thinking On `finish_reason != "stop"` stops in workloads, prefix probe, and context-sweep trials', _p_thinking_finish_reason_stop),
    ("prefix probe Turn 2 sends the full Turn 1 answer, and zero baseline concurrency tokens stops", _p_prefix_full_turn2_and_zero_conc),
    # Row 5
    ("`muse_concurrency_sweep.py` routes every request through `muse_context_sweep.sse_chat` (`temperature = 0.0`, stopping on malformed SSE JSON, premature EOF, missing/invalid usage or `finish_reason`, `reasoning_content`, or non-zero `reasoning_tokens`)", _p_stage4_routes_through_sse_chat),
    ("`muse_concurrency_sweep.py` verifies Level 1 anchor metadata and 3-trial count", _p_stage4_anchor_meta_and_count),
    ("`muse_concurrency_sweep.py` binds `--checkpoint` to full run and script SHA-256 metadata", _p_stage4_checkpoint_binding),
    ("`muse_concurrency_sweep.py` confirms server capacity rejections twice and stops on non-reproducible capacity rejections or non-capacity errors", _p_stage4_capacity_reproducible_and_noncap),
    ('`muse_concurrency_sweep.py` stops on invalid `completion_tokens` (must be `256`, or `64..256` + `finish_reason == "stop"` with `--allow-natural-stop`), `prompt_tokens` (`+/- 32`), or `cached_prefix_tokens` (not `0` or `68`)', _p_stage4_invalid_slot_fields),
    ("`muse_concurrency_sweep.py` runs 3-repeat dip/tie rechecks and enforces `1, 2, 4, 8` doubling plus midpoint refinement", _p_stage4_recheck_doubling_midpoint),
    # Row 7
    ("Stage 3 and Stage 4 scripts omit generated text and `preview` from output JSON artifacts", _p_scripts_omit_text_and_preview),
]


class TestProtocolTableClaims(unittest.TestCase):
    def test_table_and_test_lists_match_one_to_one(self):
        val_claims, prog_claims = parse_protocol_table()
        val_listed = [c for c, _ in VALIDATE_CLAIM_CASES]
        prog_listed = [c for c, _ in PROGRAM_CLAIM_CASES]
        self.assertEqual(len(val_claims), len(set(val_claims)), "Duplicate claims in validate.py column")
        self.assertEqual(len(prog_claims), len(set(prog_claims)), "Duplicate claims in measuring program column")
        self.assertEqual(val_claims, val_listed, "Column 1 claims in TESTING_PROTOCOL.md must match VALIDATE_CLAIM_CASES 1-to-1")
        self.assertEqual(prog_claims, prog_listed, "Column 2 claims in TESTING_PROTOCOL.md must match PROGRAM_CLAIM_CASES 1-to-1")

    def test_every_validate_claim_has_failing_mutation(self):
        # Verify unmutated baseline passes once, then mutate a fresh fixture for every claim.
        base = FixtureEnv()
        try:
            validate.validate()
        finally:
            base.close()

        for claim, mutate_fn in VALIDATE_CLAIM_CASES:
            with self.subTest(claim=claim):
                env = FixtureEnv()
                try:
                    mutate_fn(env)
                    with self.assertRaises(ValueError, msg=f"validate.py did NOT reject mutation for claim: {claim}"):
                        validate.validate()
                finally:
                    env.close()

    def test_every_program_claim_stops_on_bad_input(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for claim, check_fn in PROGRAM_CLAIM_CASES:
                with self.subTest(claim=claim):
                    check_fn(self, tmp)

    def test_unified_schema_refuses_objects_and_long_strings_across_all_artifacts(self):
        # Every allowed field in ARTIFACT_SCHEMAS is typed; objects under scalar fields and >128-char text are refused.
        for schema_name, fields in validate.ARTIFACT_SCHEMAS.items():
            for field, spec in fields.items():
                if isinstance(spec, str):
                    with self.subTest(schema=schema_name, field=field):
                        with self.assertRaises(ValueError):
                            validate.check_artifact_schema({field: {"bad": 1}}, schema_name, f"{schema_name}")
                        if spec == "short_text":
                            with self.assertRaises(ValueError):
                                validate.check_artifact_schema({field: "x" * (validate.MAX_SHORT_TEXT + 1)}, schema_name, f"{schema_name}")
                        elif spec in ("int", "number"):
                            with self.assertRaises(ValueError):
                                validate.check_artifact_schema({field: True}, schema_name, f"{schema_name}")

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

    def test_committed_validate_cli_exits_zero(self):
        res = subprocess.run([sys.executable, str(REPO_ROOT / "bench/results/validate.py")], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=res.stderr)


if __name__ == "__main__":
    unittest.main()
