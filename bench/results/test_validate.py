#!/usr/bin/env python3
"""Automated unit tests for bench/results/validate.py and committed benchmark registries."""
import copy
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

RESULTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RESULTS_DIR))
import validate  # noqa: E402


class TestValidateCommitted(unittest.TestCase):
    def test_committed_registries_pass(self):
        validate.validate()

    def test_pinned_protocol_hashes_exist_for_all_efforts(self):
        for effort in validate.EFFORTS:
            sha = validate.pinned_protocol_sha_for_effort(effort)
            self.assertRegex(sha, r"^[0-9a-f]{64}$")


class TestValidateGuards(unittest.TestCase):
    def test_rejects_bad_cloud_reasoning_on_none(self):
        orig_root = validate.ROOT
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bench/results/runs/cloud/test-none").mkdir(parents=True)
            # Copy none protocol
            proto_src = orig_root / "bench/results/quality_v1_protocol.json"
            proto_dst = root / "bench/results/quality_v1_protocol.json"
            proto_bytes = proto_src.read_bytes()
            proto_dst.write_bytes(proto_bytes)
            proto_sha = hashlib.sha256(proto_bytes).hexdigest()

            eval_obj = {
                "model_id": "test-model",
                "model_version": "test-model-202612",
                "reasoning_effort": "none",
                "protocol_sha256": proto_sha,
                "access_path": "subscription-cli",
                "tools_enabled": False,
                "web_search_enabled": False,
                "measured_at": "2026-12-25T12:00:00Z",
                "scores": {"mmlu_pro": [50, 60], "gpqa": [40, 60], "livecodebench": [45, 60], "ifeval": [55, 60]},
                "task_ids_sha256": {sk: "a" * 64 for sk in validate.FIRE_SUITES},
                "reasoning_usage": {"requests": 240, "reported": 240, "nonzero": 1, "total_tokens": 12, "max_tokens": 12},
                "token_usage": {"requests": 240, "reported": 240, "input_tokens": 24000, "output_tokens": 24000, "max_input_tokens": 500},
            }
            ev_path = root / "bench/results/runs/cloud/test-none/eval.json"
            ev_bytes = json.dumps(eval_obj).encode("utf-8")
            ev_path.write_bytes(ev_bytes)
            cloud = {
                "version": 1,
                "protocol_sha256": proto_sha,
                "models": {
                    "test-none": {
                        "status": "tuning",
                        "provider": "Anthropic",
                        "model_id": "test-model",
                        "model_version": "test-model-202612",
                        "display_name": "Test Model",
                        "access_path": "subscription-cli",
                        "tools_enabled": False,
                        "web_search_enabled": False,
                        "reasoning_effort": "none",
                        "measured_at": "2026-12-25T12:00:00Z",
                        "protocol_sha256": proto_sha,
                        "eval_sha256": hashlib.sha256(ev_bytes).hexdigest(),
                    }
                },
            }
            cp = root / "bench/results/cloud_v1.json"
            cp.write_text(json.dumps(cloud), encoding="utf-8")
            validate.ROOT = root
            try:
                with self.assertRaisesRegex(ValueError, "effort=none observed reasoning"):
                    validate.validate_cloud(cp)
            finally:
                validate.ROOT = orig_root

    def test_rejects_buffered_trial_claiming_streamed_speed(self):
        orig_root = validate.ROOT
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bench/results/runs/cloud/test-buf").mkdir(parents=True)
            proto_src = orig_root / "bench/results/quality_v1_protocol.json"
            proto_dst = root / "bench/results/quality_v1_protocol.json"
            proto_bytes = proto_src.read_bytes()
            proto_dst.write_bytes(proto_bytes)
            proto_sha = hashlib.sha256(proto_bytes).hexdigest()

            eval_obj = {
                "model_id": "test-model",
                "model_version": "test-model-202612",
                "reasoning_effort": "none",
                "protocol_sha256": proto_sha,
                "access_path": "subscription-cli",
                "tools_enabled": False,
                "web_search_enabled": False,
                "measured_at": "2026-12-25T12:00:00Z",
                "scores": {"mmlu_pro": [50, 60], "gpqa": [40, 60], "livecodebench": [45, 60], "ifeval": [55, 60]},
                "task_ids_sha256": {sk: "a" * 64 for sk in validate.FIRE_SUITES},
                "reasoning_usage": {"requests": 240, "reported": 240, "nonzero": 0, "total_tokens": 0, "max_tokens": 0},
                "token_usage": {"requests": 240, "reported": 240, "input_tokens": 24000, "output_tokens": 24000, "max_input_tokens": 500},
            }
            ev_bytes = json.dumps(eval_obj).encode("utf-8")
            (root / "bench/results/runs/cloud/test-buf/eval.json").write_bytes(ev_bytes)

            speed_obj = {
                "model_id": "test-model",
                "model_version": "test-model-202612",
                "reasoning_effort": "none",
                "access_path": "subscription-cli",
                "tools_enabled": False,
                "web_search_enabled": False,
                "measured_at": "2026-12-25T12:00:00Z",
                "output_budget": 256,
                "sizes": {
                    "8192": {
                        "fresh": [
                            {
                                "prompt_id": f"p{i}",
                                "prompt_tokens": 8192,
                                "completion_tokens": 200,
                                "reasoning_tokens": 0,
                                "delivery": "buffered",
                                "token_source": "provider",
                                "ttft_ms": 500.0,
                                "decode_tps": 90.0,
                                "total_ms": 2700.0,
                                "finish_reason": "stop",
                            }
                            for i in range(3)
                        ]
                    },
                    "32768": {
                        "fresh": [
                            {
                                "prompt_id": f"p32_{i}",
                                "prompt_tokens": 32768,
                                "completion_tokens": 200,
                                "reasoning_tokens": 0,
                                "delivery": "buffered",
                                "token_source": "provider",
                                "total_ms": 2700.0,
                                "finish_reason": "stop",
                            }
                            for i in range(3)
                        ]
                    },
                },
            }
            sp_bytes = json.dumps(speed_obj).encode("utf-8")
            (root / "bench/results/runs/cloud/test-buf/speed.json").write_bytes(sp_bytes)

            cloud = {
                "version": 1,
                "protocol_sha256": proto_sha,
                "models": {
                    "test-buf": {
                        "status": "ready",
                        "provider": "OpenAI",
                        "model_id": "test-model",
                        "model_version": "test-model-202612",
                        "display_name": "Test Buffered",
                        "access_path": "subscription-cli",
                        "tools_enabled": False,
                        "web_search_enabled": False,
                        "reasoning_effort": "none",
                        "measured_at": "2026-12-25T12:00:00Z",
                        "protocol_sha256": proto_sha,
                        "eval_sha256": hashlib.sha256(ev_bytes).hexdigest(),
                        "speed_sha256": hashlib.sha256(sp_bytes).hexdigest(),
                    }
                },
            }
            cp = root / "bench/results/cloud_v1.json"
            cp.write_text(json.dumps(cloud), encoding="utf-8")
            validate.ROOT = root
            try:
                with self.assertRaisesRegex(ValueError, "buffered delivery must omit ttft_ms and decode_tps"):
                    validate.validate_cloud(cp)
            finally:
                validate.ROOT = orig_root


class TestArtifactClaims(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        shutil.copytree(validate.ROOT / "bench", self.root / "bench")
        shutil.copytree(validate.ROOT / "scripts", self.root / "scripts")
        self.original_root, self.original_report = validate.ROOT, validate.REPORT
        validate.ROOT = self.root
        validate.REPORT = self.root / "bench/results/v1.json"
        self.addCleanup(self.restore)
        self.data = json.loads(validate.REPORT.read_text())

    def restore(self):
        validate.ROOT, validate.REPORT = self.original_root, self.original_report

    def reject(self, message):
        validate.REPORT.write_text(json.dumps(self.data))
        with self.assertRaisesRegex(ValueError, message):
            validate.validate()

    def test_decode(self):
        self.data["speed"]["muse1"]["decode"]["code_python"] = 999.0
        self.reject("speed.muse1: artifact mismatch decode")

    def test_prefill(self):
        self.data["speed"]["muse1"]["prefill"]["512"]["tps"] = 999.0
        self.reject("speed.muse1: artifact mismatch prefill")

    def test_concurrency(self):
        self.data["speed"]["muse1"]["concurrency"]["1"]["aggregate"] = 999.0
        self.reject("speed.muse1: artifact mismatch concurrency")

    def test_prefix_ms(self):
        self.data["speed"]["muse1"]["prefix_ms"] = 999.0
        self.reject("speed.muse1: artifact mismatch prefix_ms")

    def test_prefix_gain(self):
        self.data["speed"]["muse1"]["prefix_gain"] = 999.0
        self.reject("speed.muse1: artifact mismatch prefix_gain")

    def test_scores(self):
        self.data["quality"]["muse1"]["scores"]["gpqa"] = [60, 60]
        self.reject("quality.muse1: artifact mismatch scores")

    def test_revision(self):
        self.data["status"]["muse1"] = "tuning"
        for section in ("speed", "quality"):
            self.data[section]["muse1"]["source"]["revision"] = "f" * 40
        self.reject("speed.muse1: artifact mismatch engine_revision")

    def test_profile(self):
        self.data["status"]["muse1"] = "tuning"
        for section in ("speed", "quality"):
            src = self.data[section]["muse1"]["source"]
            other = self.data[section]["muse4"]["source"]
            src.update(artifact=other["artifact"], sha256=other["sha256"])
        self.reject("speed.muse1: artifact mismatch topology")

    def mutate_artifact(self, section, field, value):
        self.data["status"]["muse1"] = "tuning"
        src = self.data[section]["muse1"]["source"]
        path = self.root / src["artifact"]
        artifact = json.loads(path.read_text())
        artifact[field] = value
        raw = json.dumps(artifact).encode()
        path.write_bytes(raw)
        src["sha256"] = hashlib.sha256(raw).hexdigest()

    def test_model(self):
        self.mutate_artifact("quality", "model", "another-model")
        self.reject("quality.muse1: artifact mismatch model")

    def test_topology(self):
        self.mutate_artifact("quality", "topology", "switch")
        self.reject("quality.muse1: artifact mismatch topology")

    def test_mode(self):
        self.mutate_artifact("quality", "mode", "tp4-dflash2")
        self.reject("quality.muse1: artifact mismatch mode")

    def test_eval_revision(self):
        self.mutate_artifact("quality", "engine_revision", "f" * 40)
        self.reject("quality.muse1: artifact mismatch engine_revision")

    def test_artifact_protocol(self):
        self.mutate_artifact("quality", "protocol_sha256", "0" * 64)
        self.reject("quality.muse1: artifact mismatch protocol_sha256")

    def test_index(self):
        self.data["quality"]["muse1"]["index_v1"]["weights_revision"] = "0" * 40
        self.reject("quality.muse1: artifact mismatch index_v1")

    def test_index_quantization(self):
        self.data["quality"]["muse1"]["index_v1"]["quantization"] = "other"
        self.reject("quality.muse1: artifact mismatch index_v1")

    def test_index_protocol(self):
        self.data["status"]["muse1"] = "tuning"
        src = self.data["quality"]["muse1"]["source"]
        path = self.root / src["artifact"]
        artifact = json.loads(path.read_text())
        artifact.pop("protocol_sha256", None)
        raw = json.dumps(artifact).encode()
        path.write_bytes(raw)
        src["sha256"] = hashlib.sha256(raw).hexdigest()
        self.data["quality"]["muse1"]["index_v1"]["protocol_sha256"] = "0" * 64
        self.reject("quality.muse1: artifact mismatch index_v1")

    def test_exact_match(self):
        self.data["status"]["muse1"] = "tuning"
        src = self.data["quality"]["muse1"]["source"]
        path = self.root / src["artifact"]
        artifact = json.loads(path.read_text())
        artifact["exact_match_ar"] = False
        raw = json.dumps(artifact).encode()
        path.write_bytes(raw)
        src["sha256"] = hashlib.sha256(raw).hexdigest()
        self.reject("quality.muse1: artifact mismatch exact_match_ar")

    def test_missing_artifact(self):
        self.data["speed"]["deep4-ring"]["source"].pop("artifact")
        self.data["speed"]["deep4-ring"]["decode"]["code_python"] = 999.0
        self.reject("speed.deep4-ring: source needs the artifact")

    def test_missing_quality_artifact(self):
        self.data["status"]["muse1"] = "tuning"
        self.data["quality"]["muse1"]["source"].pop("artifact")
        self.reject("quality.muse1: source needs the artifact")

    def test_missing_variant_artifact(self):
        speed = copy.deepcopy(self.data["speed"]["muse1"])
        speed["source"].pop("artifact")
        self.data["variants"] = {"muse1-low": {"profile": "muse1", "reasoning_effort": "low", "status": "tuning", "speed": speed}}
        self.reject("variants.muse1-low.speed: source needs the artifact")

    def test_uncheckable_source_kind(self):
        self.data["speed"]["muse1"]["source"]["kind"] = "cli"
        self.reject("speed.muse1: invalid kind cli")

    def _build_v15_pair(self, effort, tag, include_diagnostics=True, *, admit_eval=True):
        proto_name = "quality_v1_5_protocol.json" if effort == "none" else f"quality_v1_5_protocol_{effort}.json"
        proto_sha = hashlib.sha256((validate.ROOT / "bench/results" / proto_name).read_bytes()).hexdigest()

        base_q = copy.deepcopy(self.data["quality"]["muse1"])
        base_sp = copy.deepcopy(self.data["speed"]["muse1"])
        rev = base_q["source"]["revision"]
        ev_art = json.loads((self.root / base_q["source"]["artifact"]).read_text())
        sp_art = json.loads((self.root / base_sp["source"]["artifact"]).read_text())

        ev_art["reasoning_effort"] = effort
        ev_art["protocol_sha256"] = proto_sha
        ev_art["index_v1"]["protocol_sha256"] = proto_sha
        ev_art["engine_revision"] = rev
        st1_art = {
            "label": f"muse1-{tag}-stage1",
            "model": "muse-glimmer-1.5-30b-nvfp4",
            "mode": "tp1-dflash2",
            "topology": "local",
            "reasoning_effort": "none",
            "temperature": 0.0,
            "engine_revision": rev,
            "gsm8k_correct": ev_art["gsm8k_correct"],
            "gsm8k_total": 40,
            "humaneval_pass": ev_art["humaneval_pass"],
            "humaneval_total": 20,
            "exact_match_ar": True,
            "parity_matched": 5,
            "parity_total": 5,
            "parity_tokens": 64,
            "total_completion_tokens": 6271,
            "total_decode_s": 79.682,
            "sustained_tok_per_sec": 78.7,
            "avg_tok_per_round": 8.46,
            "avg_draft_ms": 14.77,
            "avg_verify_ms": 92.72,
            "saguaro_hits": 0,
            "saguaro_misses": 0,
            "saguaro_hit_rate_pct": 0.0,
        }
        st1_rel = f"bench/results/runs/muse1/stage1_{tag}.json"
        st1_raw = json.dumps(st1_art).encode()
        (self.root / st1_rel).write_bytes(st1_raw)
        ev_art["stage1"] = {"artifact": st1_rel, "sha256": hashlib.sha256(st1_raw).hexdigest()}
        if effort != "none":
            ev_art["truncated_count"] = {sk: 0 for sk in validate.FIRE_SUITES}
        if not include_diagnostics:
            ev_art["scores"].pop("gsm8k", None)
            ev_art["scores"].pop("humaneval", None)
            for dk in ("gsm8k_correct", "gsm8k_total", "humaneval_pass", "humaneval_total"):
                ev_art.pop(dk, None)

        sp_art["engine_revision"] = rev
        sp_art["max_seq"] = 36864 if effort == "none" else 49152
        sp_art["reasoning_effort"] = effort
        sp_art["conc_tokens"] = 128
        sp_art["context_sweep"]["engine_revision"] = rev
        sp_art["context_sweep"]["max_seq"] = 36864 if effort == "none" else 49152
        sp_art["context_sweep"]["reasoning_effort"] = effort
        sp_art["context_sweep"]["mode"] = "tp1-dflash2"
        if effort == "none":
            sp_art.pop("max_reasoning_tokens", None)
            sp_art["context_sweep"].pop("max_reasoning_tokens", None)
        else:
            sp_art["max_reasoning_tokens"] = 4096
            sp_art["context_sweep"]["max_reasoning_tokens"] = 4096
        for sample in sp_art["workloads"].values():
            sample["reasoning_tokens"] = 0 if effort == "none" else 146
            if effort == "none":
                sample["finish_reason"] = "length"
            else:
                sample["completion_tokens"] = 803
                sample["finish_reason"] = "stop"
                ms = sample["total_ms"] - sample["ttft_ms"]
                sample["decode_tps"] = round(1000.0 * (sample["completion_tokens"] - 1) / ms, 2)
            sample["timings"]["completion_tokens"] = sample["completion_tokens"] + sample["reasoning_tokens"]
        sp_art["avg_decode_tps"] = round(
            sum(w["decode_tps"] for w in sp_art["workloads"].values()) / len(sp_art["workloads"]), 2
        )
        for pf in sp_art["prefill"].values():
            pf["cached_prefix_tokens"] = 0
            pf["completion_tokens"] = 4
            pf["finish_reason"] = "length"
        pc = sp_art["prefix_cache"]
        pc["turn1_completion_tokens"] = 32
        pc["turn2_completion_tokens"] = 32
        pc["turn1_finish_reason"] = "length" if effort == "none" else "stop"
        pc["turn2_finish_reason"] = "length" if effort == "none" else "stop"
        if effort == "none":
            pc["turn1_reasoning_tokens"] = 0
            pc["turn2_reasoning_tokens"] = 0
        else:
            pc["turn1_reasoning_tokens"] = 40
            pc["turn2_reasoning_tokens"] = 35
        for sz_k, sz_entry in sp_art["context_sweep"]["sizes"].items():
            for ti in range(len(sz_entry["fresh"])):
                fr = sz_entry["fresh"][ti]
                fu = sz_entry["followup"][ti]
                if effort == "none":
                    fr["reasoning_tokens"] = 0
                    fu["reasoning_tokens"] = 0
                else:
                    # Use real observed Thinking On prompt/cache/token relationship:
                    # Muse strips past reasoning on follow-ups, so cached = prev_pt + 1 when SWA is intact
                    # and followup prompt_tokens = prev_pt + prev_out + 42.
                    fr["reasoning_tokens"] = 116 if sz_k == "1024" else 47
                    fr["completion_tokens"] = 1457 if sz_k == "1024" else 1254
                    fr["finish_reason"] = "stop"
                    fr["ttft_ms"] = 3847.0 if sz_k == "1024" else 5211.6
                    fr["total_ms"] = 29251.5 if sz_k == "1024" else 31267.8
                    fr["decode_tps"] = round(1000.0 * (fr["completion_tokens"] - 1) / (fr["total_ms"] - fr["ttft_ms"]), 2)

                    fu["prompt_tokens"] = fr["prompt_tokens"] + fr["completion_tokens"] + 42
                    fu["cached_prefix_tokens"] = fr["prompt_tokens"] + 1
                    fu["reasoning_tokens"] = 166 if sz_k == "1024" else 142
                    fu["completion_tokens"] = 1773
                    fu["finish_reason"] = "stop"
                    fu["ttft_ms"] = 6332.9
                    fu["total_ms"] = 26382.3
                    fu["decode_tps"] = round(1000.0 * (fu["completion_tokens"] - 1) / (fu["total_ms"] - fu["ttft_ms"]), 2)

        ev_rel = f"bench/results/runs/muse1/eval_{tag}.json"
        sp_rel = f"bench/results/runs/muse1/speed_{tag}.json"
        ev_raw = json.dumps(ev_art).encode()
        sp_raw = json.dumps(sp_art).encode()
        (self.root / ev_rel).write_bytes(ev_raw)
        (self.root / sp_rel).write_bytes(sp_raw)

        q = copy.deepcopy(base_q)
        q["scores"] = copy.deepcopy(ev_art["scores"])
        q["index_v1"]["protocol_sha256"] = proto_sha
        q["source"]["artifact"] = ev_rel
        q["source"]["sha256"] = hashlib.sha256(ev_raw).hexdigest()
        if admit_eval:
            self._admit_fixture_eval(q["source"]["sha256"])

        sp = copy.deepcopy(base_sp)
        sp["decode"] = {k: v["decode_tps"] for k, v in sp_art["workloads"].items()}
        sp["source"]["artifact"] = sp_rel
        sp["source"]["sha256"] = hashlib.sha256(sp_raw).hexdigest()
        return sp, q, sp_art, ev_art

    def _admit_fixture_eval(self, digest):
        # Admission is orthogonal to the validation rules exercised by these fixtures.
        if not hasattr(self, "_fixture_evals"):
            self._fixture_evals = set()
            self.enterContext(patch.object(validate, "V15_ACCEPTED_EVALS",
                                           validate.V15_ACCEPTED_EVALS.copy()))
        self._fixture_evals.add(digest)
        validate.V15_ACCEPTED_EVALS.add(digest)

    def _rewrite_section(self, section_obj, art_obj, rel_path):
        source = section_obj["source"]
        was_admitted_fixture = source["sha256"] in getattr(self, "_fixture_evals", ())
        raw = json.dumps(art_obj).encode()
        (self.root / rel_path).write_bytes(raw)
        source["artifact"] = rel_path
        source["sha256"] = hashlib.sha256(raw).hexdigest()
        if was_admitted_fixture:
            self._admit_fixture_eval(source["sha256"])

    def test_v15_ready_profile_and_variants_require_exact_eval_digest(self):
        # Listed v1.5 evals can still publish on a ready profile or variant.
        original_speed = self.data["speed"]["muse1"]
        original_quality = self.data["quality"]["muse1"]
        sp_none, q_none, _, ev_none = self._build_v15_pair("none", "v15_prof_none", admit_eval=False)
        self.data["speed"]["muse1"] = sp_none
        self.data["quality"]["muse1"] = q_none
        # 2. v1_5 result without Thinking on a ready variant passes (Off requires diagnostics).
        sp_vnone, q_vnone, _, _ = self._build_v15_pair("none", "v15_var_none", admit_eval=False)
        # 3. v1_5 result with Thinking (medium) on a ready variant with real-shaped Muse follow-ups
        # (including intact prefix reuse at 1K/8K, SWA ring wrap cached=0 at 32K, and zero-reasoning fresh trial) passes.
        sp_med, q_med, sp_med_art, ev_med = self._build_v15_pair("medium", "v15_var_med", admit_eval=False)
        # Make 32768 trial 0 wrap SWA ring (prev_pt + prev_rt + prev_out + 16 > prev_pt - 2048 + 4096 -> cached=0)
        fr32 = sp_med_art["context_sweep"]["sizes"]["32768"]["fresh"][0]
        fu32 = sp_med_art["context_sweep"]["sizes"]["32768"]["followup"][0]
        fr32["reasoning_tokens"] = 400
        fr32["completion_tokens"] = 1900
        fr32["decode_tps"] = round(1000.0 * (fr32["completion_tokens"] - 1) / (fr32["total_ms"] - fr32["ttft_ms"]), 2)
        fu32["prompt_tokens"] = fr32["prompt_tokens"] + fr32["completion_tokens"] + 42
        fu32["cached_prefix_tokens"] = 0
        # Make 32768 trial 1 have 0 reasoning tokens on fresh (falls back to full prompt+answer prefix reuse rule)
        fr32_1 = sp_med_art["context_sweep"]["sizes"]["32768"]["fresh"][1]
        fu32_1 = sp_med_art["context_sweep"]["sizes"]["32768"]["followup"][1]
        fr32_1["reasoning_tokens"] = 0
        fr32_1["completion_tokens"] = 200
        fr32_1["decode_tps"] = round(1000.0 * (fr32_1["completion_tokens"] - 1) / (fr32_1["total_ms"] - fr32_1["ttft_ms"]), 2)
        fu32_1["prompt_tokens"] = fr32_1["prompt_tokens"] + fr32_1["completion_tokens"] + 42
        fu32_1["cached_prefix_tokens"] = fr32_1["prompt_tokens"] + fr32_1["completion_tokens"]
        self._rewrite_section(sp_med, sp_med_art, "bench/results/runs/muse1/speed_v15_var_med.json")
        self.data["variants"] = {
            "muse1-none": {
                "profile": "muse1",
                "reasoning_effort": "none",
                "status": "ready",
                "speed": sp_vnone,
                "quality": q_vnone,
            },
            "muse1-medium": {
                "profile": "muse1",
                "reasoning_effort": "medium",
                "status": "ready",
                "speed": sp_med,
                "quality": q_med,
            },
        }
        accepted = validate.V15_ACCEPTED_EVALS | {q["source"]["sha256"] for q in (q_none, q_vnone, q_med)}
        with patch.object(validate, "V15_ACCEPTED_EVALS", accepted):
            validate.REPORT.write_text(json.dumps(self.data))
            validate.validate()

        # Use the production allowlist to refuse new evals, independent of the fixture admissions.
        variants = self.data.pop("variants")
        self._rewrite_section(q_none, {**ev_none, "label": "changed quality run"}, q_none["source"]["artifact"])
        self.reject("muse1: unlisted quality_v1_5 eval artifact SHA-256; new results require quality_v1_6")
        self.data["speed"]["muse1"] = original_speed
        self.data["quality"]["muse1"] = original_quality
        self.data["variants"] = {"muse1-medium": variants["muse1-medium"]}
        self._rewrite_section(q_med, {**ev_med, "label": "changed quality run"}, q_med["source"]["artifact"])
        self.reject("variants.muse1-medium: unlisted quality_v1_5 eval artifact SHA-256; new results require quality_v1_6")

    def test_v16_requires_closed_evidence_and_consistent_reply_tallies(self):
        sp, q, _, ev = self._build_v15_pair("none", "v16", admit_eval=False)
        sha = validate.V16_MANIFEST_SHAS["none"]
        ev["protocol_sha256"] = sha
        ev["index_v1"]["protocol_sha256"] = sha
        q["index_v1"]["protocol_sha256"] = sha
        ev["grader_environment"] = copy.deepcopy(validate.load_local_protocol_manifest("quality_v1_6", "none")["dependencies"])
        ev["raw_answers"] = {"count": 240, "sha256": "a" * 64}
        truncated = sum(ev["truncated_count"].values())
        ev["reply_tallies"] = {
            "modes": {ev["mode"]: 240}, "finish_reasons": {"stop": 240 - truncated}, "seeded_requests": 0,
        }
        if truncated:
            ev["reply_tallies"]["finish_reasons"]["length"] = truncated

        def install(artifact):
            self._rewrite_section(q, artifact, "bench/results/runs/muse1/eval_v16.json")
            self.data["speed"]["muse1"] = sp
            self.data["quality"]["muse1"] = q

        install(ev)
        validate.REPORT.write_text(json.dumps(self.data))
        validate.validate()

        for key in ("grader_environment", "raw_answers", "reply_tallies"):
            with self.subTest(missing=key):
                bad = dict(ev)
                bad.pop(key)
                install(bad)
                self.reject(rf"missing required keys \['{key}'\]")
        for key, update, error in (
            ("grader_environment", {"nltk": "3.10.4"}, "grader_environment must match"),
            ("raw_answers", {"count": 239}, "raw_answers must record 240 replies"),
            ("raw_answers", {"sha256": "invalid"}, "raw_answers must record 240 replies"),
            ("raw_answers", {"path": "private.jsonl"}, r"raw_answers: unexpected keys \['path'\]"),
            ("reply_tallies", {"modes": {ev["mode"]: 239, "tp1-ar": 1}}, "modes must report the eval mode"),
            ("reply_tallies", {"modes": {"tp1-ar": 240}}, "modes must report the eval mode"),
            ("reply_tallies", {"finish_reasons": {"stop": 239}}, "finish_reasons must total 240 replies"),
            ("reply_tallies", {"finish_reasons": {"length": 240}}, "length count must match truncated_count"),
            ("reply_tallies", {"seeded_requests": 1}, "seeded_requests must be 0"),
        ):
            with self.subTest(update=update):
                bad = {**ev, key: {**ev[key], **update}}
                install(bad)
                self.reject(error)

    def test_v15_wrong_effort_digest_rejected(self):
        low_sha = hashlib.sha256((validate.ROOT / "bench/results/quality_v1_5_protocol_low.json").read_bytes()).hexdigest()
        med_sha = hashlib.sha256((validate.ROOT / "bench/results/quality_v1_5_protocol_medium.json").read_bytes()).hexdigest()

        # Variant: medium variant using v1_5 low digest is refused.
        sp_med, q_med, _, ev_art = self._build_v15_pair("medium", "wrong_eff_var")
        ev_art["protocol_sha256"] = low_sha
        ev_art["index_v1"]["protocol_sha256"] = low_sha
        q_med["index_v1"]["protocol_sha256"] = low_sha
        self._rewrite_section(q_med, ev_art, "bench/results/runs/muse1/eval_wrong_eff_var.json")
        self.data["variants"] = {
            "muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp_med, "quality": q_med}
        }
        self.reject("variants.muse1-medium: protocol_sha256 must match quality_v1_5 or quality_v1_6 for effort medium")

        # Profile: none profile using v1_5 medium digest is refused.
        self.data.pop("variants", None)
        sp_none, q_none, _, ev_none = self._build_v15_pair("none", "wrong_eff_prof", include_diagnostics=True)
        ev_none["protocol_sha256"] = med_sha
        ev_none["index_v1"]["protocol_sha256"] = med_sha
        q_none["index_v1"]["protocol_sha256"] = med_sha
        self._rewrite_section(q_none, ev_none, "bench/results/runs/muse1/eval_wrong_eff_prof.json")
        self.data["speed"]["muse1"] = sp_none
        self.data["quality"]["muse1"] = q_none
        self.reject("ready profile muse1: protocol_sha256 must match quality_v1_5 or quality_v1_6 for effort none")

    def test_ready_variant_and_profile_quality_rules(self):
        # Missing quality artifact
        sp, q, _, ev = self._build_v15_pair("medium", "q_noart")
        q["source"].pop("artifact")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("variants.muse1-medium.quality: source needs the artifact")

        # 1/1 parity even with exact_match_ar=True
        sp, q, _, ev = self._build_v15_pair("medium", "q_p1")
        ev["parity_matched"] = 1
        ev["parity_total"] = 1
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_p1.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("variants.muse1-medium.stage1: artifact mismatch parity_matched")

        # Suite with 59 items instead of 60
        sp, q, _, ev = self._build_v15_pair("medium", "q_59")
        ev["scores"]["gpqa"] = [40, 59]
        q["scores"]["gpqa"] = [40, 59]
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_59.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("variants.muse1-medium: missing 60-item FIRE suite gpqa")

        # Scores mismatch between variant entry and quality artifact
        sp, q, _, ev = self._build_v15_pair("medium", "q_mismatch")
        q["scores"]["gpqa"] = [60, 60]
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("variants.muse1-medium.quality: artifact mismatch scores")

        # Missing truncated_count
        sp, q, _, ev = self._build_v15_pair("medium", "q_notrunc")
        ev.pop("truncated_count")
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_notrunc.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['truncated_count'\]")

        # Invalid truncated_count (> 60)
        sp, q, _, ev = self._build_v15_pair("medium", "q_badtrunc")
        ev["truncated_count"]["gpqa"] = 61
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_badtrunc.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("variants.muse1-medium: invalid truncated_count.gpqa")

        # Missing solve_time
        sp, q, _, ev = self._build_v15_pair("medium", "q_nosolve")
        ev.pop("solve_time")
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_nosolve.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['solve_time'\]")

        # Missing / mismatched reasoning_effort in eval artifact
        sp, q, _, ev = self._build_v15_pair("medium", "q_noeff")
        ev.pop("reasoning_effort")
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_noeff.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['reasoning_effort'\]")

        # Missing top-level protocol_sha256 in eval artifact
        sp, q, _, ev = self._build_v15_pair("medium", "q_noproto")
        ev.pop("protocol_sha256")
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_noproto.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['protocol_sha256'\]")

        # Missing or wrong task_ids_sha256 in eval artifact
        sp, q, _, ev = self._build_v15_pair("medium", "q_notasks")
        ev.pop("task_ids_sha256")
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_notasks.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['task_ids_sha256'\]")

        sp, q, _, ev = self._build_v15_pair("medium", "q_badtask")
        ev["task_ids_sha256"]["gpqa"] = "0" * 64
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_badtask.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("variants.muse1-medium: eval artifact task_ids_sha256 mismatch")

        # v1_5 Thinking Off variant with nonzero reasoning_usage must be refused
        sp, q, _, ev = self._build_v15_pair("none", "q_off_rsn", include_diagnostics=True)
        ev["reasoning_usage"] = {"requests": 240, "reported": 240, "nonzero": 1, "total_tokens": 10, "max_tokens": 10}
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_off_rsn.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp, "quality": q}}
        self.reject("variants.muse1-none: effort=none observed reasoning")

        # Impossible reasoning_usage (240 nonzero, 300 total, max=1 -> max*nonzero < total)
        sp, q, _, ev = self._build_v15_pair("medium", "q_bad_ru")
        ev["reasoning_usage"] = {"requests": 240, "reported": 240, "nonzero": 240, "total_tokens": 300, "max_tokens": 1}
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_bad_ru.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("impossible reasoning_usage totals")

        # Impossible solve_time (median_ms > p90_ms)
        sp, q, _, ev = self._build_v15_pair("medium", "q_bad_st")
        ev["solve_time"]["median_ms"] = 999999.0
        ev["solve_time"]["p90_ms"] = 1.0
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_bad_st.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("median_ms cannot exceed p90_ms")

        # Impossible solve_time (p90_ms > total_ms)
        sp, q, _, ev = self._build_v15_pair("medium", "q_bad_st_p90_gt_tot")
        ev["solve_time"]["total_ms"] = 240.0
        ev["solve_time"]["mean_ms"] = 1.0
        ev["solve_time"]["median_ms"] = 100.0
        ev["solve_time"]["p90_ms"] = 241.0
        ev["solve_time"]["by_suite_mean_ms"] = {s: 1.0 for s in validate.FIRE_SUITES}
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_bad_st_p90_gt_tot.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("p90_ms cannot exceed total_ms")

        # Valid solve_time with exact identities (0 < median <= p90 <= total, mean=total/240, suite avg=mean) MUST pass.
        sp, q, _, ev = self._build_v15_pair("medium", "q_ok_st_round")
        s1 = round((59 * 100.02151 + 0.0001) / 60.0, 3)
        s3 = round((3 * 100.02151 + 57 * 0.001) / 60.0, 3)
        s4 = 0.001
        tot_r = round(60 * (s1 + s1 + s3 + s4), 3)
        ev["solve_time"]["total_ms"] = tot_r
        ev["solve_time"]["mean_ms"] = round(tot_r / 240.0, 3)
        ev["solve_time"]["median_ms"] = 100.022
        ev["solve_time"]["p90_ms"] = 100.022
        ev["solve_time"]["by_suite_mean_ms"] = {"gpqa": s1, "mmlu_pro": s1, "ifeval": s3, "livecodebench": s4}
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_ok_st_round.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        validate.REPORT.write_text(json.dumps(self.data))
        validate.validate()

        # Numeric JSON integer revision (40 ones) must be refused.
        sp, q, sp_art, ev = self._build_v15_pair("medium", "q_int_sha")
        int_rev = int("1" * 40)
        sp["source"]["revision"] = int_rev
        q["source"]["revision"] = int_rev
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("revision must be non-zero 40-char git SHA")

        # New ready eval.json omitting top-level engine_revision or stage1 must be refused (P1.2 + P1.3).
        sp, q, _, ev = self._build_v15_pair("medium", "q_no_engrev")
        ev.pop("engine_revision", None)
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_no_engrev.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['engine_revision'\]")

        sp, q, _, ev = self._build_v15_pair("medium", "q_no_stage1")
        ev.pop("stage1", None)
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_no_stage1.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['stage1'\]")

        sp, q, _, ev = self._build_v15_pair("medium", "q_bad_stage1_rev")
        st1_p = self.root / ev["stage1"]["artifact"]
        st1_obj = json.loads(st1_p.read_text())
        st1_obj["engine_revision"] = "f" * 40
        st1_raw = json.dumps(st1_obj).encode()
        st1_p.write_bytes(st1_raw)
        ev["stage1"]["sha256"] = hashlib.sha256(st1_raw).hexdigest()
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_bad_stage1_rev.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("variants.muse1-medium.stage1: artifact mismatch engine_revision")

        sp, q, _, ev = self._build_v15_pair("medium", "q_bad_stage1_eff")
        st1_p = self.root / ev["stage1"]["artifact"]
        st1_obj = json.loads(st1_p.read_text())
        st1_obj["reasoning_effort"] = "medium"
        st1_raw = json.dumps(st1_obj).encode()
        st1_p.write_bytes(st1_raw)
        ev["stage1"]["sha256"] = hashlib.sha256(st1_raw).hexdigest()
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_bad_stage1_eff.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("stage1 artifact reasoning_effort must be 'none'")

        # Thinking variant omitting Stage 1 GSM8K/40 or HumanEval/20 must be refused (P1.2).
        sp, q, _, ev = self._build_v15_pair("medium", "q_med_nodiag", include_diagnostics=False)
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['gsm8k_correct', 'gsm8k_total', 'humaneval_pass', 'humaneval_total'\]")

        # Non-legacy ready run using old quality_v1_4 manifest must be refused (P1.4).
        v14_sha = hashlib.sha256((validate.ROOT / "bench/results/quality_v1_4_protocol_medium.json").read_bytes()).hexdigest()
        sp, q, _, ev = self._build_v15_pair("medium", "q_old_v14")
        ev["protocol_sha256"] = v14_sha
        ev["index_v1"]["protocol_sha256"] = v14_sha
        q["index_v1"]["protocol_sha256"] = v14_sha
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_old_v14.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("protocol_sha256 must match quality_v1_5")

        # Even a mutated copy of a published v1_4 Off profile (different SHA) cannot use v1_4 or 1/240 reasoning (P1.4).
        v14_none_sha = hashlib.sha256((validate.ROOT / "bench/results/quality_v1_4_protocol.json").read_bytes()).hexdigest()
        sp, q, _, ev = self._build_v15_pair("none", "q_new_v14_off", include_diagnostics=True)
        ev["protocol_sha256"] = v14_none_sha
        ev["index_v1"]["protocol_sha256"] = v14_none_sha
        q["index_v1"]["protocol_sha256"] = v14_none_sha
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_new_v14_off.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp, "quality": q}}
        self.reject("protocol_sha256 must match quality_v1_5")

        # Zero visible output_tokens with positive passing answers must be refused.
        sp, q, _, ev = self._build_v15_pair("medium", "q_zero_out")
        ev["token_usage"]["output_tokens"] = 0
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_zero_out.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("cannot be less than passed answers")

        # Trailing newline in 40-char SHA must be refused.
        sp, q, sp_art, ev = self._build_v15_pair("medium", "q_nl_sha")
        nl_rev = sp["source"]["revision"] + "\n"
        sp["source"]["revision"] = nl_rev
        q["source"]["revision"] = nl_rev
        sp_art["context_sweep"]["engine_revision"] = nl_rev
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_q_nl_sha.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("revision must be non-zero 40-char git SHA")

        # Missing token_usage in eval artifact must be refused
        sp, q, _, ev = self._build_v15_pair("medium", "q_notu")
        ev.pop("token_usage")
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_notu.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['token_usage'\]")

        # reasoning_usage.max_tokens exceeding manifest limit (16385 > 16384) must be refused
        sp, q, _, ev = self._build_v15_pair("medium", "q_overlim")
        ev["reasoning_usage"] = {"requests": 240, "reported": 240, "nonzero": 1, "total_tokens": 16385, "max_tokens": 16385}
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_q_overlim.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("exceeds manifest limit")

        # Off variant omitting Stage 1 diagnostics must be refused (same rule as base Off profile)
        sp, q, _, ev = self._build_v15_pair("none", "q_off_nodiag", include_diagnostics=False)
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['gsm8k_correct', 'gsm8k_total', 'humaneval_pass', 'humaneval_total'\]")

        # Ready profile missing GSM8K/40 diagnostic is refused.
        self.data.pop("variants", None)
        sp_p, q_p, _, ev_p = self._build_v15_pair("none", "prof_nodiag", include_diagnostics=False)
        self.data["speed"]["muse1"] = sp_p
        self.data["quality"]["muse1"] = q_p
        self.reject(r"missing required keys \['gsm8k_correct', 'gsm8k_total', 'humaneval_pass', 'humaneval_total'\]")

    def test_ready_variant_and_profile_speed_rules(self):
        def check_variant_speed_mutation(tag, mutate_fn, expected_err):
            sp, q, sp_art, _ = self._build_v15_pair("medium", tag)
            mutate_fn(sp, q, sp_art)
            if "artifact" in sp["source"]:
                self._rewrite_section(sp, sp_art, f"bench/results/runs/muse1/speed_{tag}.json")
            self.data["variants"] = {
                "muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}
            }
            self.reject(expected_err)

        # Missing speed artifact
        check_variant_speed_mutation("sp_noart", lambda sp, q, art: sp["source"].pop("artifact"), "variants.muse1-medium.speed: source needs the artifact")
        # Speed / quality revision mismatch
        def bad_rev(sp, q, art):
            sp["source"]["revision"] = "f" * 40
            art["engine_revision"] = "f" * 40
            art["context_sweep"]["engine_revision"] = "f" * 40
        check_variant_speed_mutation("sp_rev", bad_rev, "variants.muse1-medium: speed and quality revisions must match")
        # Missing top-level engine_revision on new ready speed.json (P1.3)
        check_variant_speed_mutation("sp_no_engrev", lambda sp, q, art: art.pop("engine_revision"), r"missing required keys \['engine_revision'\]")
        # Top-level speed reasoning_effort mismatch (e.g. none workloads paired with medium context_sweep)
        check_variant_speed_mutation("sp_top_eff", lambda sp, q, art: art.__setitem__("reasoning_effort", "none"), "variants.muse1-medium.speed: artifact mismatch reasoning_effort")
        # context_sweep reasoning_effort mismatch
        check_variant_speed_mutation("sp_cs_eff", lambda sp, q, art: art["context_sweep"].__setitem__("reasoning_effort", "none"), "variants.muse1-medium.speed: artifact mismatch reasoning_effort")
        # Missing context_sweep
        check_variant_speed_mutation("sp_nocs", lambda sp, q, art: art.pop("context_sweep"), r"missing required keys \['context_sweep'\]")
        # Empty context_sweep: {}
        check_variant_speed_mutation("sp_emptycs", lambda sp, q, art: art.__setitem__("context_sweep", {}), r"context_sweep: missing required keys")
        # Bad output_budget
        check_variant_speed_mutation("sp_budget", lambda sp, q, art: art["context_sweep"].__setitem__("output_budget", 128), "output_budget: must be 256")
        # Fresh prompt_tokens out of +/- 32 range
        check_variant_speed_mutation("sp_pt", lambda sp, q, art: art["context_sweep"]["sizes"]["1024"]["fresh"][0].__setitem__("prompt_tokens", 100), "fresh prompt_tokens 100 outside 1024")
        # Fresh cached_prefix_tokens invalid (500)
        check_variant_speed_mutation("sp_fresh_ct", lambda sp, q, art: art["context_sweep"]["sizes"]["1024"]["fresh"][0].__setitem__("cached_prefix_tokens", 500), "fresh cached_prefix_tokens must be 0 or 68")
        # Followup cached_prefix_tokens exceeding the earlier conversation (while still < pt) must fail
        def bad_fup_gt_earlier(sp, q, art):
            fr = art["context_sweep"]["sizes"]["1024"]["fresh"][0]
            fu = art["context_sweep"]["sizes"]["1024"]["followup"][0]
            fu["prompt_tokens"] = fr["prompt_tokens"] + fr["completion_tokens"] + fr["reasoning_tokens"] + 30
            fu["cached_prefix_tokens"] = fr["prompt_tokens"] + fr["completion_tokens"] + fr["reasoning_tokens"] + 9
        check_variant_speed_mutation("sp_fup_ct_high", bad_fup_gt_earlier, "exceeds earlier conversation")
        # Followup prompt_tokens <= fresh prompt_tokens must fail
        def bad_fup_pt(sp, q, art):
            tr = art["context_sweep"]["sizes"]["1024"]["followup"][0]
            tr["prompt_tokens"] = 500
            tr["cached_prefix_tokens"] = 400
        check_variant_speed_mutation("sp_fup_pt", bad_fup_pt, "must exceed fresh prompt_tokens")
        # Missing or 'length' finish_reason on thinking sweep trial
        check_variant_speed_mutation("sp_nofr", lambda sp, q, art: art["context_sweep"]["sizes"]["1024"]["fresh"][0].pop("finish_reason"), r"missing required keys \['finish_reason'\]")
        check_variant_speed_mutation("sp_lenfr", lambda sp, q, art: art["context_sweep"]["sizes"]["1024"]["fresh"][0].__setitem__("finish_reason", "length"), "must end with finish_reason='stop'")
        # Missing reasoning_tokens
        check_variant_speed_mutation("sp_nort", lambda sp, q, art: art["context_sweep"]["sizes"]["1024"]["fresh"][0].pop("reasoning_tokens"), r"missing required keys \['reasoning_tokens'\]")
        # Thinking sweep missing/mismatched max_reasoning_tokens, exceeding 256+max_reasoning_tokens, or below 80 visible tokens
        check_variant_speed_mutation("sp_nomrt", lambda sp, q, art: art.pop("max_reasoning_tokens"), "artifact requires max_reasoning_tokens")
        check_variant_speed_mutation("sp_cs_nomrt", lambda sp, q, art: art["context_sweep"].pop("max_reasoning_tokens"), "context_sweep requires max_reasoning_tokens")
        check_variant_speed_mutation("sp_cs_diffmrt", lambda sp, q, art: art["context_sweep"].__setitem__("max_reasoning_tokens", 2048), "variants.muse1-medium.speed.context_sweep: artifact mismatch max_reasoning_tokens")
        def bad_sweep_rsn_limit(sp, q, art):
            tr = art["context_sweep"]["sizes"]["1024"]["fresh"][0]
            tr["reasoning_tokens"] = 4353 - tr["completion_tokens"]
        check_variant_speed_mutation("sp_sweep_rsn_lim", bad_sweep_rsn_limit, "exceeds 256 \\+ max_reasoning_tokens")
        def bad_sweep_short(sp, q, art):
            tr = art["context_sweep"]["sizes"]["1024"]["fresh"][0]
            tr["completion_tokens"] = 79
            tr["decode_tps"] = round(1000.0 * 78 / (tr["total_ms"] - tr["ttft_ms"]), 2)
        check_variant_speed_mutation("sp_sweep_short", bad_sweep_short, "thinking completion_tokens must be in 80..16384")
        # max_reasoning_tokens > 16384 rejected in validator (P2)
        def bad_mrt_over(sp, q, art):
            art["max_reasoning_tokens"] = 16385
            art["context_sweep"]["max_reasoning_tokens"] = 16385
        check_variant_speed_mutation("sp_mrt_over", bad_mrt_over, "max_reasoning_tokens in 1..16384")
        # Duplicate prompt_id across fresh and followup
        check_variant_speed_mutation(
            "sp_duppid",
            lambda sp, q, art: art["context_sweep"]["sizes"]["1024"]["followup"][0].__setitem__("prompt_id", art["context_sweep"]["sizes"]["1024"]["fresh"][0]["prompt_id"]),
            "missing or duplicate prompt_id",
        )
        # ttft_ms >= total_ms
        check_variant_speed_mutation(
            "sp_ttft",
            lambda sp, q, art: art["context_sweep"]["sizes"]["1024"]["fresh"][0].__setitem__("ttft_ms", art["context_sweep"]["sizes"]["1024"]["fresh"][0]["total_ms"] + 10.0),
            "total_ms must exceed ttft_ms",
        )
        # Followup absurd prompt_tokens (1000000) exceeds max_seq
        def bad_fup_huge(sp, q, art):
            tr = art["context_sweep"]["sizes"]["1024"]["followup"][0]
            tr["prompt_tokens"] = 1000000
            tr["cached_prefix_tokens"] = 1
        check_variant_speed_mutation("sp_fup_huge", bad_fup_huge, r"max_seq .* must be >= largest prompt \(1000000\)")
        # Removing required context_sweep metadata (model / setup / topology / engine_revision)
        check_variant_speed_mutation("sp_nomodel", lambda sp, q, art: art["context_sweep"].pop("model"), r"context_sweep: missing required keys \['model'\]")
        check_variant_speed_mutation("sp_nosetup", lambda sp, q, art: art["context_sweep"].pop("setup"), r"context_sweep: missing required keys \['setup'\]")
        # Workload with 0 visible completion_tokens, missing timestamps, negative TTFT, missing reasoning_tokens, or over-limit reasoning
        check_variant_speed_mutation("sp_wl0", lambda sp, q, art: art["workloads"]["code_python"].__setitem__("completion_tokens", 0), "thinking completion_tokens must be in 80..16384")
        check_variant_speed_mutation("sp_wl_notimes", lambda sp, q, art: (art["workloads"]["code_python"].pop("ttft_ms"), art["workloads"]["code_python"].pop("total_ms")), r"missing required keys \['total_ms', 'ttft_ms'\]")
        check_variant_speed_mutation("sp_wl_negttft", lambda sp, q, art: art["workloads"]["code_python"].__setitem__("ttft_ms", -100.0), "ttft_ms: must be finite > 0")
        check_variant_speed_mutation("sp_wl_nort", lambda sp, q, art: art["workloads"]["code_python"].pop("reasoning_tokens"), r"missing required keys \['reasoning_tokens'\]")
        check_variant_speed_mutation("sp_wl_lenfr", lambda sp, q, art: art["workloads"]["code_python"].__setitem__("finish_reason", "length"), "must end with finish_reason='stop'")
        check_variant_speed_mutation("sp_wl_budget", lambda sp, q, art: art["workloads"]["code_python"].__setitem__("reasoning_tokens", 4129), "exceeds 256 \\+ max_reasoning_tokens")
        # Workload decode_tps contradicting elapsed time, or missing prompt_tokens
        def bad_wl_rate(sp, q, art):
            art["workloads"]["code_rust"]["decode_tps"] = 99999.0
            sp["decode"]["code_rust"] = 99999.0
        check_variant_speed_mutation("sp_wl_rate", bad_wl_rate, "disagrees with elapsed time")
        check_variant_speed_mutation("sp_wl_nopt", lambda sp, q, art: art["workloads"]["code_rust"].pop("prompt_tokens"), r"missing required keys \['prompt_tokens'\]")
        # Bogus 1-token prefill
        def bad_prefill(sp, q, art):
            sp["prefill"]["512"]["tokens"] = 1
            art["prefill"]["512"]["prompt_tokens"] = 1
        check_variant_speed_mutation("sp_pf1", bad_prefill, "tokens out of calibrated range")

        # Near-target prefill (511 for nominal 512) must PASS.
        sp_near, q_near, sp_near_art, _ = self._build_v15_pair("none", "v15_prefill_511", include_diagnostics=True)
        pf512_tps = round(511 / (sp_near_art["prefill"]["512"]["prefill_ms"] / 1000.0), 1)
        sp_near["prefill"]["512"]["tokens"] = 511
        sp_near["prefill"]["512"]["tps"] = pf512_tps
        sp_near_art["prefill"]["512"]["prompt_tokens"] = 511
        sp_near_art["prefill"]["512"]["prefill_tps"] = pf512_tps
        self._rewrite_section(sp_near, sp_near_art, "bench/results/runs/muse1/speed_v15_prefill_511.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp_near, "quality": q_near}}
        validate.REPORT.write_text(json.dumps(self.data))
        validate.validate()

        # Thinking Off workload with nonzero reasoning_tokens must be refused.
        sp_near_art["workloads"]["code_python"]["reasoning_tokens"] = 4
        self._rewrite_section(sp_near, sp_near_art, "bench/results/runs/muse1/speed_v15_off_wl_rt.json")
        self.reject("effort=none requires reasoning_tokens=0")

        # Thinking Off speed artifact or context_sweep must NOT carry max_reasoning_tokens.
        sp_off_mrt, q_off_mrt, sp_off_mrt_art, _ = self._build_v15_pair("none", "v15_off_mrt", include_diagnostics=True)
        sp_off_mrt_art["max_reasoning_tokens"] = 4096
        self._rewrite_section(sp_off_mrt, sp_off_mrt_art, "bench/results/runs/muse1/speed_v15_off_mrt.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp_off_mrt, "quality": q_off_mrt}}
        self.reject("artifact must not set max_reasoning_tokens when effort='none'")

        sp_off_csmrt, q_off_csmrt, sp_off_csmrt_art, _ = self._build_v15_pair("none", "v15_off_csmrt", include_diagnostics=True)
        sp_off_csmrt_art["context_sweep"]["max_reasoning_tokens"] = 4096
        self._rewrite_section(sp_off_csmrt, sp_off_csmrt_art, "bench/results/runs/muse1/speed_v15_off_csmrt.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp_off_csmrt, "quality": q_off_csmrt}}
        self.reject("context_sweep must not set max_reasoning_tokens when effort='none'")

        # v1_5 Off variant cannot bypass reasoning_tokens check via legacy revision SHA.
        sp_leg, q_leg, sp_leg_art, ev_leg = self._build_v15_pair("none", "v15_legacy_bypass", include_diagnostics=True)
        leg_sha = "949a7f0131be04e5971aac006130ddaf66b24d58"
        sp_leg["source"]["revision"] = leg_sha
        q_leg["source"]["revision"] = leg_sha
        ev_leg["engine_revision"] = leg_sha
        st1_p = self.root / ev_leg["stage1"]["artifact"]
        st1_obj = json.loads(st1_p.read_text())
        st1_obj["engine_revision"] = leg_sha
        st1_raw = json.dumps(st1_obj).encode()
        st1_p.write_bytes(st1_raw)
        ev_leg["stage1"]["sha256"] = hashlib.sha256(st1_raw).hexdigest()
        sp_leg_art["engine_revision"] = leg_sha
        sp_leg_art["context_sweep"]["engine_revision"] = leg_sha
        sp_leg_art["context_sweep"]["sizes"]["1024"]["fresh"][0].pop("reasoning_tokens")
        self._rewrite_section(sp_leg, sp_leg_art, "bench/results/runs/muse1/speed_v15_legacy_bypass.json")
        self._rewrite_section(q_leg, ev_leg, "bench/results/runs/muse1/eval_v15_legacy_bypass.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp_leg, "quality": q_leg}}
        self.reject(r"missing required keys \['reasoning_tokens'\]")

        # Profile-level check: ready effort='none' profile rejects nonzero reasoning_tokens and top-level effort mismatch.
        self.data.pop("variants", None)
        sp_p, q_p, sp_art, _ = self._build_v15_pair("none", "prof_rt", include_diagnostics=True)
        sp_art["context_sweep"]["sizes"]["1024"]["fresh"][0]["reasoning_tokens"] = 5
        self._rewrite_section(sp_p, sp_art, "bench/results/runs/muse1/speed_prof_rt.json")
        self.data["speed"]["muse1"] = sp_p
        self.data["quality"]["muse1"] = q_p
        self.reject("effort=none requires reasoning_tokens=0")

        sp_p2, q_p2, sp_art2, _ = self._build_v15_pair("none", "prof_eff", include_diagnostics=True)
        sp_art2["reasoning_effort"] = "low"
        self._rewrite_section(sp_p2, sp_art2, "bench/results/runs/muse1/speed_prof_eff.json")
        self.data["speed"]["muse1"] = sp_p2
        self.data["quality"]["muse1"] = q_p2
        self.reject("speed.muse1: artifact mismatch reasoning_effort")

    def test_speed_scripts_require_explicit_max_reasoning_tokens_and_reject_cut_thinking(self):
        from unittest import mock
        bench_dir = validate.ROOT / "bench"
        if str(bench_dir) not in sys.path:
            sys.path.insert(0, str(bench_dir))
        import ds1214_head_to_head  # noqa: E402
        import muse_context_sweep  # noqa: E402

        rev = "a" * 40
        # Missing or invalid --engine-revision fails closed in both scripts (P1.3).
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--label", "t", "--out", "/tmp/x.json"]):
            with self.assertRaises(SystemExit):
                ds1214_head_to_head.main()
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--label", "t", "--engine-revision", "not-a-sha", "--out", "/tmp/x.json"]):
            with self.assertRaisesRegex(ValueError, "40-char lowercase git SHA"):
                ds1214_head_to_head.main()
        with mock.patch.object(sys, "argv", ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--engine-revision", "not-a-sha", "--out", "/tmp/x.json"]):
            with self.assertRaisesRegex(ValueError, "40-char lowercase git SHA"):
                muse_context_sweep.main()

        # Missing --max-reasoning-tokens on Thinking On fails closed (no silent default).
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--label", "t", "--engine-revision", rev, "--out", "/tmp/x.json", "--reasoning-effort", "medium"]):
            with self.assertRaisesRegex(ValueError, "required when --reasoning-effort"):
                ds1214_head_to_head.main()
        with mock.patch.object(sys, "argv", ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--engine-revision", rev, "--out", "/tmp/x.json", "--reasoning-effort", "medium"]):
            with self.assertRaisesRegex(ValueError, "required when --reasoning-effort"):
                muse_context_sweep.main()

        # Passing --max-reasoning-tokens > 16384 fails closed in both scripts (P2).
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--label", "t", "--engine-revision", rev, "--out", "/tmp/x.json", "--reasoning-effort", "medium", "--max-reasoning-tokens", "16385"]):
            with self.assertRaisesRegex(ValueError, "1..16384"):
                ds1214_head_to_head.main()
        with mock.patch.object(sys, "argv", ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--engine-revision", rev, "--out", "/tmp/x.json", "--reasoning-effort", "medium", "--max-reasoning-tokens", "16385"]):
            with self.assertRaisesRegex(ValueError, "1..16384"):
                muse_context_sweep.main()

        # Passing --max-reasoning-tokens on effort='none' fails closed.
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--label", "t", "--engine-revision", rev, "--out", "/tmp/x.json", "--reasoning-effort", "none", "--max-reasoning-tokens", "4096"]):
            with self.assertRaisesRegex(ValueError, "must not be set"):
                ds1214_head_to_head.main()
        with mock.patch.object(sys, "argv", ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--engine-revision", rev, "--out", "/tmp/x.json", "--reasoning-effort", "none", "--max-reasoning-tokens", "4096"]):
            with self.assertRaisesRegex(ValueError, "must not be set"):
                muse_context_sweep.main()

        # Budget-cut trial (finish_reason='length') fails in both scripts.
        cut_resp = {
            "prompt_tokens": 100, "cached_prefix_tokens": 0, "completion_tokens": 100,
            "reasoning_tokens": 500, "ttft_ms": 500.0, "decode_tps": 40.0, "total_ms": 3000.0,
            "finish_reason": "length", "timings": {"mode": "tp1-dflash2", "cached_prefix_tokens": 0}, "mode": "tp1-dflash2", "_text": "x",
        }
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", rev, "--out", "/tmp/x.json", "--reasoning-effort", "medium", "--max-reasoning-tokens", "4096"]), \
             mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 49152, ["none", "medium"])), \
             mock.patch.object(ds1214_head_to_head, "sse_chat", return_value=dict(cut_resp)):
            with self.assertRaisesRegex(RuntimeError, "must be 'stop'"):
                ds1214_head_to_head.main()
        with mock.patch.object(sys, "argv", ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--engine-revision", rev, "--sizes", "1024", "--reps", "1", "--out", "/tmp/x.json", "--reasoning-effort", "medium", "--max-reasoning-tokens", "4096"]), \
             mock.patch.object(muse_context_sweep, "detect_model_info", return_value=("m", 49152, ["none", "medium"])), \
             mock.patch.object(muse_context_sweep, "build_prompt_for_target", return_value="tag\nbody"), \
             mock.patch.object(muse_context_sweep, "sse_chat", return_value=dict(cut_resp)):
            with self.assertRaisesRegex(RuntimeError, "must be 'stop'"):
                muse_context_sweep.main()

        # Valid ds1214_head_to_head run writes top-level engine_revision and max_seq (P1.3).
        ok_resp = {
            "prompt_tokens": 100, "cached_prefix_tokens": 0, "completion_tokens": 256,
            "reasoning_tokens": 0, "ttft_ms": 100.0, "decode_tps": 50.0, "total_ms": 5200.0,
            "finish_reason": "stop", "timings": {"prefill_ms": 50.0, "cached_prefix_tokens": 0}, "_text": "ok",
        }
        out_p = self.root / "h2h_ok.json"
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", rev, "--concurrency", "1", "--out", str(out_p)]), \
             mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864, ["none"])), \
             mock.patch.object(ds1214_head_to_head, "sse_chat", side_effect=lambda *a, **k: {**ok_resp, "completion_tokens": min(a[3], 256)}):
            ds1214_head_to_head.main()
        written = json.loads(out_p.read_text(encoding="utf-8"))
        self.assertEqual(written["engine_revision"], rev)
        self.assertEqual(written["max_seq"], 36864)

    def test_p1_1_muse_thinking_followup_measured_cached_prefix(self):
        # With thinking on Muse, any measured cached_prefix_tokens between 0 and the earlier conversation passes.
        sp, q, sp_art, _ = self._build_v15_pair("low", "p11_think", include_diagnostics=True)
        fr = sp_art["context_sweep"]["sizes"]["8192"]["fresh"][0]
        fu = sp_art["context_sweep"]["sizes"]["8192"]["followup"][0]
        fr["prompt_tokens"] = 8191
        fr["reasoning_tokens"] = 100
        fr["completion_tokens"] = 1932
        fr["decode_tps"] = round(1000.0 * (fr["completion_tokens"] - 1) / (fr["total_ms"] - fr["ttft_ms"]), 2)
        fu["prompt_tokens"] = 8191 + 1932 + 100 + 42
        for idx, ct_val in enumerate((0, 68, 8191, 8192, 8200, 8191 + 1932, 8191 + 1932 + 100 + 8)):
            fu["cached_prefix_tokens"] = ct_val
            self._rewrite_section(sp, sp_art, f"bench/results/runs/muse1/speed_p11_ok_{idx}.json")
            self.data["variants"] = {"muse1-low": {"profile": "muse1", "reasoning_effort": "low", "status": "ready", "speed": sp, "quality": q}}
            validate.REPORT.write_text(json.dumps(self.data))
            validate.validate()
        # Cached prefix beyond prompt + completion + reasoning + 8 (while still < pt) must fail.
        fu["cached_prefix_tokens"] = 8191 + 1932 + 100 + 9
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_p11_bad.json")
        validate.REPORT.write_text(json.dumps(self.data))
        self.reject("exceeds earlier conversation")

    def test_historical_deep4_switch_artifacts_cannot_be_promoted(self):
        # The old 1017 artifacts are retained, but do not qualify for the legacy exemption.
        for section, name in (("speed", "speed"), ("quality", "eval")):
            artifact = f"bench/results/runs/deep4-switch/{name}.json"
            self.data[section]["deep4-switch"]["source"].update(
                artifact=artifact,
                sha256=hashlib.sha256((self.root / artifact).read_bytes()).hexdigest(),
                revision="8c14c41285c1558466fdf0a5c516d3205dde5da1",
            )
        self.data["status"]["deep4-switch"] = "ready"
        self.reject(r"speed\.deep4-switch: missing required keys")

    def test_p1_2_thinking_variant_requires_stage1_diagnostics_and_provenance(self):
        sp, q, _, ev = self._build_v15_pair("high", "p12_nodiag", include_diagnostics=False)
        self.data["variants"] = {"muse1-high": {"profile": "muse1", "reasoning_effort": "high", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['gsm8k_correct', 'gsm8k_total', 'humaneval_pass', 'humaneval_total'\]")

        sp, q, _, ev = self._build_v15_pair("high", "p12_nostage1", include_diagnostics=True)
        ev.pop("stage1")
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_p12_nostage1.json")
        self.data["variants"] = {"muse1-high": {"profile": "muse1", "reasoning_effort": "high", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['stage1'\]")

    def test_p1_3_new_ready_run_requires_engine_revision_in_all_stages(self):
        sp, q, sp_art, ev = self._build_v15_pair("medium", "p13_sp_rev", include_diagnostics=True)
        sp_art.pop("engine_revision")
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_p13_sp_rev.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['engine_revision'\]")

        sp, q, sp_art, ev = self._build_v15_pair("medium", "p13_ev_rev", include_diagnostics=True)
        ev.pop("engine_revision")
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_p13_ev_rev.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['engine_revision'\]")

    def test_p1_4_legacy_exceptions_limited_to_published_artifact_shas(self):
        # Copying published legacy muse2 (v1_4 + 1/240 reasoning + no engine_revision/stage1) into a variant must fail.
        self.data["variants"] = {
            "muse2-none": {
                "profile": "muse2",
                "reasoning_effort": "none",
                "status": "ready",
                "speed": copy.deepcopy(self.data["speed"]["muse2"]),
                "quality": copy.deepcopy(self.data["quality"]["muse2"]),
            }
        }
        self.reject(r"variants\.muse2-none\.speed: missing required keys")

    def test_p2_max_reasoning_tokens_bounds_1_to_16384(self):
        from unittest import mock
        bench_dir = validate.ROOT / "bench"
        if str(bench_dir) not in sys.path:
            sys.path.insert(0, str(bench_dir))
        import ds1214_head_to_head  # noqa: E402
        import muse_context_sweep  # noqa: E402

        rev = "a" * 40
        for bad in ("0", "-1", "16385"):
            with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--label", "t", "--engine-revision", rev, "--out", "/tmp/x.json", "--reasoning-effort", "low", "--max-reasoning-tokens", bad]):
                with self.assertRaisesRegex(ValueError, "1..16384"):
                    ds1214_head_to_head.main()
            with mock.patch.object(sys, "argv", ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--engine-revision", rev, "--out", "/tmp/x.json", "--reasoning-effort", "low", "--max-reasoning-tokens", bad]):
                with self.assertRaisesRegex(ValueError, "1..16384"):
                    muse_context_sweep.main()
        # Upper boundary 16384 passes validator (with max_seq large enough for 32K followup + 256 + 16384)
        sp, q, sp_art, _ = self._build_v15_pair("low", "p2_16384", include_diagnostics=True)
        sp_art["max_reasoning_tokens"] = 16384
        sp_art["context_sweep"]["max_reasoning_tokens"] = 16384
        sp_art["max_seq"] = 65536
        sp_art["context_sweep"]["max_seq"] = 65536
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_p2_16384.json")
        self.data["variants"] = {"muse1-low": {"profile": "muse1", "reasoning_effort": "low", "status": "ready", "speed": sp, "quality": q}}
        validate.REPORT.write_text(json.dumps(self.data))
        validate.validate()
        # 16385 fails validator
        sp_art["max_reasoning_tokens"] = 16385
        sp_art["context_sweep"]["max_reasoning_tokens"] = 16385
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_p2_16385.json")
        self.reject("max_reasoning_tokens in 1..16384")

    def test_audit_hardening_speed_reconciliation_efforts_provenance_privacy(self):
        from unittest import mock
        bench_dir = validate.ROOT / "bench"
        if str(bench_dir) not in sys.path:
            sys.path.insert(0, str(bench_dir))
        import ds1214_head_to_head  # noqa: E402
        import muse_context_sweep  # noqa: E402

        # 1. Contradictory speed evidence: Off finish_reason='error', timings.completion_tokens=1, concurrency users/tokens=0.
        sp, q, sp_art, _ = self._build_v15_pair("none", "aud_fr", include_diagnostics=True)
        sp_art["workloads"]["code_python"]["finish_reason"] = "error"
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_aud_fr.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp, "quality": q}}
        self.reject("invalid finish_reason")

        sp, q, sp_art, _ = self._build_v15_pair("none", "aud_tmct", include_diagnostics=True)
        sp_art["workloads"]["code_python"]["timings"]["completion_tokens"] = 1
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_aud_tmct.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp, "quality": q}}
        self.reject("timings.completion_tokens .* disagrees")

        sp, q, sp_art, _ = self._build_v15_pair("none", "aud_conc0", include_diagnostics=True)
        sp_art["concurrency"]["1"]["users"] = 0
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_aud_conc0.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp, "quality": q}}
        self.reject("users must match level 1")

        sp, q, sp_art, _ = self._build_v15_pair("none", "aud_conctot0", include_diagnostics=True)
        sp_art["concurrency"]["1"]["total_tokens"] = 0
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_aud_conctot0.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp, "quality": q}}
        self.reject("total_tokens: must be positive int")

        # 2. Unsupported model efforts rejected in validator and both CLIs.
        sp, q, _, _ = self._build_v15_pair("adaptive", "aud_adap", include_diagnostics=True)
        self.data["variants"] = {"muse1-adaptive": {"profile": "muse1", "reasoning_effort": "adaptive", "status": "ready", "speed": sp, "quality": q}}
        self.reject("not supported by muse")

        rev = "a" * 40
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--label", "t", "--engine-revision", rev, "--out", "/tmp/x.json", "--reasoning-effort", "bogus", "--max-reasoning-tokens", "4096"]), \
             mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864, ["none", "enabled"])):
            with self.assertRaisesRegex(ValueError, "is not supported by the server"):
                ds1214_head_to_head.main()
        with mock.patch.object(sys, "argv", ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "deep4-switch", "--topology", "switch", "--engine-revision", rev, "--out", "/tmp/x.json", "--reasoning-effort", "xhigh", "--max-reasoning-tokens", "4096"]), \
             mock.patch.object(muse_context_sweep, "detect_model_info", return_value=("deepseek-v4.1-flash", 36864, ["none", "enabled"])):
            with self.assertRaisesRegex(ValueError, "is not supported by the server"):
                muse_context_sweep.main()

        # 3. All-zero SHA rejected in validator and both CLIs; conflicting Stage 1 scores for same (profile, rev) rejected.
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--label", "t", "--engine-revision", "0" * 40, "--out", "/tmp/x.json"]):
            with self.assertRaisesRegex(ValueError, "non-zero 40-char"):
                ds1214_head_to_head.main()
        sp, q, sp_art, ev = self._build_v15_pair("medium", "aud_zsha", include_diagnostics=True)
        sp["source"]["revision"] = "0" * 40
        q["source"]["revision"] = "0" * 40
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("non-zero 40-char git SHA")

        sp, q, _, ev = self._build_v15_pair("medium", "aud_st1_conflict", include_diagnostics=True)
        ev["gsm8k_correct"] = 0
        ev["scores"]["gsm8k"] = [0, 40]
        q["scores"]["gsm8k"] = [0, 40]
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_aud_st1_conflict.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("Stage 1 scores .* conflict with existing ready run")

        # 4. Legal zero-reasoning Muse Thinking On multi-block turn (8192 fresh ctok=1254 rtok=0 -> cached=8395) PASSES.
        sp, q, sp_art, _ = self._build_v15_pair("low", "aud_mb_zero", include_diagnostics=True)
        fr = sp_art["context_sweep"]["sizes"]["8192"]["fresh"][0]
        fu = sp_art["context_sweep"]["sizes"]["8192"]["followup"][0]
        fr["prompt_tokens"] = 8192
        fr["reasoning_tokens"] = 0
        fr["completion_tokens"] = 1254
        fr["decode_tps"] = round(1000.0 * (fr["completion_tokens"] - 1) / (fr["total_ms"] - fr["ttft_ms"]), 2)
        fu["prompt_tokens"] = 8192 + 1254 + 42
        fu["cached_prefix_tokens"] = 8395
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_aud_mb_zero.json")
        self.data["variants"] = {"muse1-low": {"profile": "muse1", "reasoning_effort": "low", "status": "ready", "speed": sp, "quality": q}}
        validate.REPORT.write_text(json.dumps(self.data))
        validate.validate()

        # 5. Mixing new speed artifact with pinned legacy v1_4 eval artifact is rejected (coupled pair rule).
        orig_muse1_sp = copy.deepcopy(self.data["speed"]["muse1"])
        self.data.pop("variants", None)
        sp_new, _, _, _ = self._build_v15_pair("none", "aud_mix_sp", include_diagnostics=True)
        self.data["speed"]["muse1"] = sp_new
        self.reject(r"quality\.muse1: missing required keys \['stage1'\]")

        # 6. Privacy checks: private LAN url, preview in speed.json, raw_answers in eval.json all rejected.
        self.data["speed"]["muse1"] = orig_muse1_sp
        sp, q, sp_art, _ = self._build_v15_pair("medium", "aud_lan", include_diagnostics=True)
        sp_art["url"] = "http://192.0.2.10:18080"
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_aud_lan.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("url must be sanitized to loopback")

        sp, q, sp_art, _ = self._build_v15_pair("medium", "aud_prev", include_diagnostics=True)
        sp_art["workloads"]["code_python"]["preview"] = "leaked text"
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_aud_prev.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("unexpected keys")

        sp, q, sp_art, _ = self._build_v15_pair("medium", "aud_wl_raw", include_diagnostics=True)
        sp_art["workloads"]["code_python"]["raw_responses"] = ["secret"]
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_aud_wl_raw.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("unexpected keys")

        sp, q, _, ev = self._build_v15_pair("medium", "aud_raw", include_diagnostics=True)
        ev["messages"] = [{"role": "user", "content": "secret"}]
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_aud_raw.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"\.(?:eval|quality): unexpected keys")

        # 7. Truncated Muse eval with low output tokens (header stops) passes; negative turn2_cached_tokens, timings bounds, variant concurrency_sweep, and manifest drift fail.
        sp, q, _, ev = self._build_v15_pair("none", "aud_trunc_tok", include_diagnostics=True)
        ev["truncated_count"] = {sk: 60 for sk in validate.FIRE_SUITES}
        ev["token_usage"]["output_tokens"] = 165
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_aud_trunc_tok.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp, "quality": q}}
        validate.REPORT.write_text(json.dumps(self.data))
        validate.validate()

        sp, q, sp_art, _ = self._build_v15_pair("none", "aud_t2c_neg", include_diagnostics=True)
        sp_art["prefix_cache"]["turn2_cached_tokens"] = -1
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_aud_t2c_neg.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp, "quality": q}}
        self.reject("invalid turn2_cached_tokens")

        sp, q, sp_art, _ = self._build_v15_pair("none", "aud_tm_cached", include_diagnostics=True)
        sp_art["workloads"]["code_python"]["timings"]["cached_prefix_tokens"] = 999999
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_aud_tm_cached.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp, "quality": q}}
        self.reject("invalid timings.cached_prefix_tokens")

        sp, q, sp_art, _ = self._build_v15_pair("none", "aud_tm_only_mode", include_diagnostics=True)
        sp_art["workloads"]["code_python"]["timings"] = {"mode": "tp1-dflash2"}
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_aud_tm_only_mode.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"timings: missing required keys")

        # Variant concurrency_sweep is refused with a clear message (planned for TASK-35).
        sp, q, _, _ = self._build_v15_pair("medium", "aud_var_cs", include_diagnostics=True)
        self.data["variants"] = {
            "muse1-medium": {
                "profile": "muse1",
                "reasoning_effort": "medium",
                "status": "ready",
                "speed": sp,
                "quality": q,
                "concurrency_sweep": {
                    "artifact": "bench/results/runs/muse1/does_not_exist.json",
                    "sha256": "a" * 64,
                    "revision": sp["source"]["revision"],
                    "measured_at": "2026-12-26T12:00:00Z",
                },
            }
        }
        self.reject("concurrency_sweep is not supported for variants")

        # Zero-reasoning multi-block Muse Thinking On turn with 1900 visible tokens wrapping SWA (cached=0) passes.
        sp, q, sp_art, _ = self._build_v15_pair("low", "aud_mb_wrap", include_diagnostics=True)
        fr = sp_art["context_sweep"]["sizes"]["8192"]["fresh"][0]
        fu = sp_art["context_sweep"]["sizes"]["8192"]["followup"][0]
        fr["prompt_tokens"] = 8192
        fr["reasoning_tokens"] = 0
        fr["completion_tokens"] = 1900
        fr["decode_tps"] = round(1000.0 * (fr["completion_tokens"] - 1) / (fr["total_ms"] - fr["ttft_ms"]), 2)
        fu["prompt_tokens"] = 8192 + 1900 + 42
        fu["cached_prefix_tokens"] = 0
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_aud_mb_wrap.json")
        self.data["variants"] = {"muse1-low": {"profile": "muse1", "reasoning_effort": "low", "status": "ready", "speed": sp, "quality": q}}
        validate.REPORT.write_text(json.dumps(self.data))
        validate.validate()

        # Drifted quality_v1_5 manifest fails pinned digest check.
        m_path = self.root / "bench/results/quality_v1_5_protocol_low.json"
        m_obj = json.loads(m_path.read_text(encoding="utf-8"))
        m_obj["decoding"]["temperature"] = 0.1
        m_raw = json.dumps(m_obj).encode("utf-8")
        m_path.write_bytes(m_raw)
        self.reject("manifest SHA-256 drifted")

    def test_rev23e_1_prefix_probe_thinking_and_no_end_of_stream_ttft(self):
        from unittest import mock
        import io
        bench_dir = validate.ROOT / "bench"
        if str(bench_dir) not in sys.path:
            sys.path.insert(0, str(bench_dir))
        import ds1214_head_to_head  # noqa: E402

        # 1. sse_chat MUST raise (never substitute stream-end for TTFT) when reasoning-only SSE produces 0 visible content.
        sse_lines = [
            b'data: {"id":"spark-stream","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"reasoning_content":"thinking..."},"finish_reason":null}]}\n',
            b"\n",
            b'data: {"id":"spark-stream","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":20,"completion_tokens":0,"total_tokens":52,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":32}},"timings":{"mode":"tp1-dflash2","prefill_ms":10.0,"decode_ms":100.0,"tok_per_sec":50.0,"rounds":8,"avg_tok_per_round":4.0,"draft_ms_avg":1.0,"verify_ms_avg":2.0,"saguaro_hits":0,"saguaro_misses":0,"prompt_tokens":20,"cached_prefix_tokens":0,"completion_tokens":32}}\n',
            b"\n",
            b"data: [DONE]\n",
            b"\n",
        ]
        class _FakeResp:
            def __enter__(self): return iter(sse_lines)
            def __exit__(self, *a): return False
        with mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", return_value=_FakeResp()):
            with self.assertRaisesRegex(RuntimeError, "no visible content tokens received"):
                ds1214_head_to_head.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32, extra={"reasoning_effort": "medium"})

        # 2. ds1214_head_to_head.main passes max_reasoning_tokens to BOTH prefix_cache turns and records completion_tokens + finish_reason.
        rev = "a" * 40
        seen_extras = []
        def fake_sse(url, model, msgs, max_tokens, extra=None, api_key=None, allow_empty_completion=False):
            seen_extras.append((max_tokens, dict(extra) if extra else None))
            return {
                "prompt_tokens": 100 if len(msgs) == 1 else 142,
                "cached_prefix_tokens": 0 if len(msgs) == 1 else 101,
                "completion_tokens": 120 if max_tokens == 256 else 16,
                "reasoning_tokens": 20,
                "ttft_ms": 120.0,
                "decode_tps": 50.0,
                "total_ms": 2500.0,
                "finish_reason": "stop",
                "timings": {"prefill_ms": 50.0, "cached_prefix_tokens": 0 if len(msgs) == 1 else 101},
                "_text": "ok",
            }
        out_p = self.root / "h2h_think_ok.json"
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", rev, "--reasoning-effort", "medium", "--max-reasoning-tokens", "4096", "--concurrency", "1", "--out", str(out_p)]), \
             mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 49152, ["none", "medium"])), \
             mock.patch.object(ds1214_head_to_head, "sse_chat", side_effect=fake_sse):
            ds1214_head_to_head.main()
        # Every measured call after warmup (index 1..end) must carry max_reasoning_tokens=4096 (including prefill, both prefix turns, concurrency).
        for mt, ex in seen_extras[1:]:
            self.assertEqual((ex or {}).get("max_reasoning_tokens"), 4096)
        written = json.loads(out_p.read_text(encoding="utf-8"))
        self.assertEqual(written["prefix_cache"]["turn1_finish_reason"], "stop")
        self.assertEqual(written["prefix_cache"]["turn2_finish_reason"], "stop")
        self.assertEqual(written["prefix_cache"]["turn1_completion_tokens"], 16)
        self.assertEqual(written["prefix_cache"]["turn2_completion_tokens"], 16)

        # 3. Validator rejects missing/cut prefix_cache turns on Thinking On.
        sp, q, sp_art, _ = self._build_v15_pair("medium", "r23e_pc_cut", include_diagnostics=True)
        sp_art["prefix_cache"]["turn2_finish_reason"] = "length"
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_r23e_pc_cut.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("turn2_finish_reason must be 'stop'")

        sp, q, sp_art, _ = self._build_v15_pair("medium", "r23e_pc_0tok", include_diagnostics=True)
        sp_art["prefix_cache"]["turn1_completion_tokens"] = 0
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_r23e_pc_0tok.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("turn1_completion_tokens: must be positive int")

    def test_rev23e_2_stage1_artifact_verified_against_eval_and_setup(self):
        # 1. Stage 1 artifact from a wrong setup (tp4-dflash2 instead of tp1-dflash2) is rejected.
        sp, q, _, ev = self._build_v15_pair("medium", "r23e_st1_mode", include_diagnostics=True)
        st1_p = self.root / ev["stage1"]["artifact"]
        st1_obj = json.loads(st1_p.read_text())
        st1_obj["mode"] = "tp4-dflash2"
        st1_raw = json.dumps(st1_obj).encode()
        st1_p.write_bytes(st1_raw)
        ev["stage1"]["sha256"] = hashlib.sha256(st1_raw).hexdigest()
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_r23e_st1_mode.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("stage1: artifact mismatch mode")

        # 2. Stage 1 artifact count disagreeing with eval.json is rejected.
        sp, q, _, ev = self._build_v15_pair("medium", "r23e_st1_cnt", include_diagnostics=True)
        st1_p = self.root / ev["stage1"]["artifact"]
        st1_obj = json.loads(st1_p.read_text())
        st1_obj["gsm8k_correct"] = 38
        st1_raw = json.dumps(st1_obj).encode()
        st1_p.write_bytes(st1_raw)
        ev["stage1"]["sha256"] = hashlib.sha256(st1_raw).hexdigest()
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_r23e_st1_cnt.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("stage1: artifact mismatch gsm8k_correct")

        # 3. Two variants of the same setup and revision sharing one stage1.json artifact PASS.
        sp_low, q_low, _, ev_low = self._build_v15_pair("low", "r23e_shared_low", include_diagnostics=True)
        sp_med, q_med, _, ev_med = self._build_v15_pair("medium", "r23e_shared_med", include_diagnostics=True)
        ev_med["stage1"] = copy.deepcopy(ev_low["stage1"])
        self._rewrite_section(q_med, ev_med, "bench/results/runs/muse1/eval_r23e_shared_med.json")
        self.data["variants"] = {
            "muse1-low": {"profile": "muse1", "reasoning_effort": "low", "status": "ready", "speed": sp_low, "quality": q_low},
            "muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp_med, "quality": q_med},
        }
        validate.REPORT.write_text(json.dumps(self.data))
        validate.validate()

    def test_rev23e_3_stage4_concurrency_sweep_matches_anchor(self):
        # Main-profile Stage 4 concurrency_sweep whose reasoning_effort or revision disagrees with its anchor is rejected.
        orig_cs = copy.deepcopy(self.data["concurrency_sweep"]["muse1"])
        cs_art = json.loads((self.root / "bench/results/runs/muse1/concurrency_sweep.json").read_text())
        cs_art["reasoning_effort"] = "medium"
        cs_rel = "bench/results/runs/muse1/cs_r23e_wrong_eff.json"
        cs_raw = json.dumps(cs_art).encode()
        (self.root / cs_rel).write_bytes(cs_raw)
        self.data["concurrency_sweep"]["muse1"] = {
            "artifact": cs_rel,
            "sha256": hashlib.sha256(cs_raw).hexdigest(),
            "revision": self.data["speed"]["muse1"]["source"]["revision"],
            "measured_at": "2026-12-26T12:00:00Z",
        }
        self.reject("concurrency_sweep.muse1: artifact mismatch reasoning_effort")

        # Matching model/topology/effort/revision passes Stage 4 anchor validation.
        cs_art["reasoning_effort"] = "none"
        cs_raw_ok = json.dumps(cs_art).encode()
        (self.root / cs_rel).write_bytes(cs_raw_ok)
        self.data["concurrency_sweep"]["muse1"]["sha256"] = hashlib.sha256(cs_raw_ok).hexdigest()
        validate.REPORT.write_text(json.dumps(self.data))
        validate.validate()
        self.data["concurrency_sweep"]["muse1"] = orig_cs

    def test_provenance_audit_hardening_mode_symlinks_stage4_and_eof(self):
        from unittest import mock
        bench_dir = validate.ROOT / "bench"
        scripts_dir = validate.ROOT / "scripts"
        for d in (bench_dir, scripts_dir):
            if str(d) not in sys.path:
                sys.path.insert(0, str(d))
        import ds1214_head_to_head  # noqa: E402
        import muse_context_sweep  # noqa: E402
        import eval_fuego  # noqa: E402

        # 1. Context sweep wrong mode_setup rejected; same-setup variant mode (tp1-specsched) accepted.
        sp, q, sp_art, _ = self._build_v15_pair("medium", "pa_mode_ok", include_diagnostics=True)
        sp_art["context_sweep"]["mode"] = "tp1-specsched"
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_pa_mode_ok.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        validate.REPORT.write_text(json.dumps(self.data))
        validate.validate()

        sp, q, sp_art, _ = self._build_v15_pair("medium", "pa_mode", include_diagnostics=True)
        sp_art["context_sweep"]["mode"] = "tp4-dflash2"
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_pa_mode.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("variants.muse1-medium.speed: artifact mismatch mode")

        # 2. Extra keys in timings or context_sweep size dict rejected; symlink stage1 rejected.
        sp, q, sp_art, _ = self._build_v15_pair("medium", "pa_tmkey", include_diagnostics=True)
        sp_art["workloads"]["code_python"]["timings"]["raw_answers"] = "secret"
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_pa_tmkey.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("timings: unexpected keys")

        sp, q, sp_art, _ = self._build_v15_pair("medium", "pa_szkey", include_diagnostics=True)
        sp_art["context_sweep"]["sizes"]["1024"]["raw_answers"] = ["secret"]
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_pa_szkey.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"context_sweep\.sizes\.1024: unexpected keys")

        sp, q, _, ev = self._build_v15_pair("medium", "pa_sym", include_diagnostics=True)
        sym_rel = "bench/results/runs/muse1/stage1_sym.json"
        (self.root / sym_rel).symlink_to(self.root / ev["stage1"]["artifact"])
        ev["stage1"]["artifact"] = sym_rel
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_pa_sym.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("must not traverse symlink")

        # 3. Budget caps on Thinking Off prefix_cache and concurrency avg_ttft_ms > wall_s rejected.
        sp, q, sp_art, _ = self._build_v15_pair("none", "pa_pc_cap", include_diagnostics=True)
        sp_art["prefix_cache"]["turn1_completion_tokens"] = 999
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_pa_pc_cap.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp, "quality": q}}
        self.reject("turn1_completion_tokens .* exceeds 32")

        sp, q, sp_art, _ = self._build_v15_pair("none", "pa_ttft_wall", include_diagnostics=True)
        bad_ttft = round(sp_art["concurrency"]["1"]["wall_s"] * 1000.0 + 500.0, 1)
        sp_art["concurrency"]["1"]["avg_ttft_ms"] = bad_ttft
        sp["concurrency"]["1"]["ttft_ms"] = bad_ttft
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_pa_ttft_wall.json")
        self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp, "quality": q}}
        self.reject("avg_ttft_ms .* exceeds wall_s")

        # 4. Main-profile Stage 4 empty slot dicts rejected.
        self.data.pop("variants", None)
        orig_cs = copy.deepcopy(self.data["concurrency_sweep"]["muse1"])
        cs_art = json.loads((self.root / "bench/results/runs/muse1/concurrency_sweep.json").read_text())
        cs_art["sizes"]["1024"]["levels"]["2"]["repeats"][0]["requests"] = [{}, {}]
        cs_rel = "bench/results/runs/muse1/cs_pa_empty.json"
        cs_raw = json.dumps(cs_art).encode()
        (self.root / cs_rel).write_bytes(cs_raw)
        self.data["concurrency_sweep"]["muse1"] = {
            "artifact": cs_rel,
            "sha256": hashlib.sha256(cs_raw).hexdigest(),
            "revision": self.data["speed"]["muse1"]["source"]["revision"],
            "measured_at": "2026-12-26T12:00:00Z",
        }
        self.reject(r"missing required keys")
        self.data["concurrency_sweep"]["muse1"] = orig_cs

        # 5. Premature EOF without [DONE] rejected in both SSE helpers; calibration allows empty completion.
        eof_lines = [
            b'data: {"id":"spark-stream","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}\n',
            b"\n",
            b'data: {"id":"spark-stream","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":0}},"timings":{"prompt_tokens":10,"cached_prefix_tokens":0,"completion_tokens":1,"prefill_ms":5.0,"decode_ms":10.0,"tok_per_sec":100.0,"rounds":1,"avg_tok_per_round":1.0,"draft_ms_avg":1.0,"verify_ms_avg":2.0,"saguaro_hits":0,"saguaro_misses":0,"mode":"tp1-dflash2"}}\n',
            b"\n",
        ]
        cal_empty_done = [
            b'data: {"id":"spark-stream","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1024,"completion_tokens":0,"total_tokens":1024,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":0}},"timings":{"prompt_tokens":1024,"cached_prefix_tokens":0,"completion_tokens":1,"prefill_ms":5.0,"decode_ms":0.0,"tok_per_sec":0.0,"rounds":0,"avg_tok_per_round":0.0,"draft_ms_avg":0.0,"verify_ms_avg":0.0,"saguaro_hits":0,"saguaro_misses":0,"mode":"tp1-dflash2"}}\n',
            b"\n",
            b"data: [DONE]\n",
            b"\n",
        ]
        class _FakeResp:
            def __init__(self, lines): self._lines = lines
            def __enter__(self): return iter(self._lines)
            def __exit__(self, *a): return False
        with mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", return_value=_FakeResp(eof_lines)):
            with self.assertRaisesRegex(RuntimeError, "without \\[DONE\\]"):
                ds1214_head_to_head.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32)
        with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", return_value=_FakeResp(eof_lines)):
            with self.assertRaisesRegex(RuntimeError, "without \\[DONE\\]"):
                muse_context_sweep.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 32)
        with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", return_value=_FakeResp(cal_empty_done)):
            cal_res = muse_context_sweep.sse_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], 1, allow_empty_completion=True)
            self.assertEqual(cal_res["prompt_tokens"], 1024)

        # 6. eval_fuego rejects short dataset instead of misreporting requested total.
        ed = self.root / "short_evaldata"
        ed.mkdir()
        (ed / "gsm8k_test.jsonl").write_text('{"question":"1+1?","answer":"#### 2"}\n', encoding="utf-8")
        (ed / "humaneval.jsonl").write_text("", encoding="utf-8")
        with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--evaldata", str(ed), "--gsm8k", "40", "--humaneval", "0"]), \
             mock.patch.object(eval_fuego, "post_chat"):
            with self.assertRaisesRegex(ValueError, "has only 1 rows"):
                eval_fuego.main()

    def test_rev23f_required_fields_and_stage4_peak_recomputation(self):
        # 1. P1: removing stage1 parity_tokens (or setting != 64) on a new ready run must fail.
        sp, q, _, ev = self._build_v15_pair("medium", "r23f_no_ptok", include_diagnostics=True)
        st1_p = self.root / ev["stage1"]["artifact"]
        st1_obj = json.loads(st1_p.read_text())
        st1_obj.pop("parity_tokens")
        st1_raw = json.dumps(st1_obj).encode()
        st1_p.write_bytes(st1_raw)
        ev["stage1"]["sha256"] = hashlib.sha256(st1_raw).hexdigest()
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_r23f_no_ptok.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['parity_tokens'\]")

        st1_obj["parity_tokens"] = 32
        st1_raw2 = json.dumps(st1_obj).encode()
        st1_p.write_bytes(st1_raw2)
        ev["stage1"]["sha256"] = hashlib.sha256(st1_raw2).hexdigest()
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_r23f_bad_ptok.json")
        self.reject("stage1 artifact requires parity_tokens=64")

        # 2. Removing timings.cached_prefix_tokens in decode on a new ready run must fail.
        sp, q, sp_art, _ = self._build_v15_pair("medium", "r23f_no_tmcache", include_diagnostics=True)
        sp_art["workloads"]["code_python"]["timings"].pop("cached_prefix_tokens")
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_r23f_no_tmcache.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['cached_prefix_tokens'\]")

        # 3. Removing avg_decode_tps on a new ready run must fail.
        sp, q, sp_art, _ = self._build_v15_pair("medium", "r23f_no_avg", include_diagnostics=True)
        sp_art.pop("avg_decode_tps")
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_r23f_no_avg.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['avg_decode_tps'\]")

        # 4. Removing exact_match_ar from a ready profile or ready variant in v1.json must fail.
        sp, q, _, ev = self._build_v15_pair("medium", "r23f_no_emar_var", include_diagnostics=True)
        ev.pop("exact_match_ar", None)
        q.pop("exact_match_ar", None)
        self._rewrite_section(q, ev, "bench/results/runs/muse1/eval_r23f_no_emar_var.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['exact_match_ar'\]")

        orig_sp_m1 = copy.deepcopy(self.data["speed"]["muse1"])
        orig_q_m1 = copy.deepcopy(self.data["quality"]["muse1"])
        self.data.pop("variants", None)
        sp_p, q_p, _, ev_p = self._build_v15_pair("none", "r23f_no_emar_prof", include_diagnostics=True)
        ev_p.pop("exact_match_ar", None)
        q_p.pop("exact_match_ar", None)
        self._rewrite_section(q_p, ev_p, "bench/results/runs/muse1/eval_r23f_no_emar_prof.json")
        self.data["speed"]["muse1"] = sp_p
        self.data["quality"]["muse1"] = q_p
        self.reject(r"quality\.muse1: missing required keys \['exact_match_ar'\]")
        self.data["speed"]["muse1"] = orig_sp_m1
        self.data["quality"]["muse1"] = orig_q_m1

        # 5. P2: Main-profile Stage 4 peak_concurrency is required, recomputed across all ok levels (including above
        #    max_concurrent_slots), passes with 8 live slots and best raw throughput at 16, and fails if
        #    missing or wrong.
        orig_cs = copy.deepcopy(self.data["concurrency_sweep"]["muse1"])
        cs_art = json.loads((self.root / "bench/results/runs/muse1/concurrency_sweep.json").read_text())
        cs_art["max_concurrent_slots"] = 8
        cs_rel = "bench/results/runs/muse1/cs_r23f_slots8_peak16.json"
        cs_raw = json.dumps(cs_art).encode()
        (self.root / cs_rel).write_bytes(cs_raw)
        self.data["concurrency_sweep"]["muse1"] = {
            "artifact": cs_rel,
            "sha256": hashlib.sha256(cs_raw).hexdigest(),
            "revision": self.data["speed"]["muse1"]["source"]["revision"],
            "measured_at": "2026-12-26T12:00:00Z",
        }
        validate.REPORT.write_text(json.dumps(self.data))
        validate.validate()

        # Wrong peak_concurrency (claiming 8 when raw best is 16) must fail.
        cs_wrong = copy.deepcopy(cs_art)
        cs_wrong["sizes"]["1024"]["peak_concurrency"] = 8
        cs_wrong_raw = json.dumps(cs_wrong).encode()
        (self.root / cs_rel).write_bytes(cs_wrong_raw)
        self.data["concurrency_sweep"]["muse1"]["sha256"] = hashlib.sha256(cs_wrong_raw).hexdigest()
        self.reject("peak_concurrency \\(8\\) disagrees with best ok level \\(16\\)")

        # Missing peak_concurrency must fail.
        cs_nopk = copy.deepcopy(cs_art)
        cs_nopk["sizes"]["1024"].pop("peak_concurrency")
        cs_nopk_raw = json.dumps(cs_nopk).encode()
        (self.root / cs_rel).write_bytes(cs_nopk_raw)
        self.data["concurrency_sweep"]["muse1"]["sha256"] = hashlib.sha256(cs_nopk_raw).hexdigest()
        self.reject(r"missing required keys \['peak_concurrency'\]")
        self.data["concurrency_sweep"]["muse1"] = orig_cs

    def test_rev23g_no_silent_defaults_in_validator_or_producers(self):
        from unittest import mock
        bench_dir = validate.ROOT / "bench"
        if str(bench_dir) not in sys.path:
            sys.path.insert(0, str(bench_dir))
        import ds1214_head_to_head  # noqa: E402
        import muse_concurrency_sweep  # noqa: E402
        import muse_context_sweep  # noqa: E402

        # 1. Validator requires turn1_reasoning_tokens and turn2_reasoning_tokens == 0 on Thinking Off new runs.
        for key in ("turn1_reasoning_tokens", "turn2_reasoning_tokens"):
            sp, q, sp_art, _ = self._build_v15_pair("none", f"r23g_no_{key}", include_diagnostics=True)
            sp_art["prefix_cache"].pop(key)
            self._rewrite_section(sp, sp_art, f"bench/results/runs/muse1/speed_r23g_no_{key}.json")
            self.data["variants"] = {"muse1-none": {"profile": "muse1", "reasoning_effort": "none", "status": "ready", "speed": sp, "quality": q}}
            self.reject(rf"missing required keys \['{key}'\]")

        # 2. ds1214_head_to_head requires reasoning_tokens and timings.cached_prefix_tokens (no silent 0/omission)
        #    and sse_chat rejects missing prompt_tokens / completion_tokens instead of falling back to 0 / chunks.
        rev = "a" * 40
        out_p = self.root / "h2h_r23g.json"

        def make_ok_resp():
            return {
                "prompt_tokens": 100, "cached_prefix_tokens": 0, "completion_tokens": 256,
                "reasoning_tokens": 0, "ttft_ms": 100.0, "decode_tps": 50.0, "total_ms": 5200.0,
                "finish_reason": "stop", "timings": {"prefill_ms": 50.0, "cached_prefix_tokens": 0}, "_text": "ok",
            }

        # Missing reasoning_tokens on prefix_cache turn2 raises via real sse_chat
        class _FakeResp:
            def __init__(self, lines): self._lines = lines
            def __enter__(self): return iter(self._lines)
            def __exit__(self, *a): return False

        def make_sse_lines(prompt_tokens=100, completion_tokens=256, reasoning_tokens=0, finish_reason="stop", cached_prefix_tokens=0, prefill_ms=50.0, mode="tp1-dflash2", model="m"):
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens + (reasoning_tokens or 0),
                "prompt_tokens_details": {"cached_tokens": 0 if cached_prefix_tokens is None else cached_prefix_tokens},
            }
            if reasoning_tokens is not None:
                usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
            timings = {
                "mode": mode,
                "prefill_ms": prefill_ms,
                "decode_ms": 250.0,
                "tok_per_sec": 128.0,
                "rounds": 10,
                "avg_tok_per_round": 3.2,
                "draft_ms_avg": 2.0,
                "verify_ms_avg": 12.0,
                "saguaro_hits": 0,
                "saguaro_misses": 0,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens + (reasoning_tokens or 0),
            }
            if cached_prefix_tokens is not None:
                timings["cached_prefix_tokens"] = cached_prefix_tokens
            base_ev = {"id": "spark-stream", "object": "chat.completion.chunk", "model": model}
            text_rec = {**base_ev, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]}
            rec = {
                **base_ev,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "usage": usage,
                "timings": timings,
            }
            return [
                f"data: {json.dumps(text_rec)}\n".encode("utf-8"),
                b"\n",
                f"data: {json.dumps(rec)}\n".encode("utf-8"),
                b"\n",
                b"data: [DONE]\n",
                b"\n",
            ]

        calls = [0]
        def missing_pc_rt_http(req, timeout=None):
            calls[0] += 1
            mt = json.loads(req.data.decode("utf-8"))["max_tokens"]
            rt = None if calls[0] == 12 else 0  # 1 warmup + 5 workloads + 4 prefill + turn1 + turn2
            return _FakeResp(make_sse_lines(completion_tokens=mt, reasoning_tokens=rt))
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", rev, "--concurrency", "1", "--out", str(out_p)]), \
             mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864, ["none"])), \
             mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=missing_pc_rt_http):
            with self.assertRaisesRegex(RuntimeError, r"usage missing required field completion_tokens_details"):
                ds1214_head_to_head.main()

        # Missing timings.cached_prefix_tokens on prefix_cache turn2 raises via real sse_chat (no fallback to 0)
        calls = [0]
        def missing_t2_cached_http(req, timeout=None):
            calls[0] += 1
            mt = json.loads(req.data.decode("utf-8"))["max_tokens"]
            return _FakeResp(make_sse_lines(completion_tokens=mt, cached_prefix_tokens=None if calls[0] == 12 else 0))
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", rev, "--concurrency", "1", "--out", str(out_p)]), \
             mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864, ["none"])), \
             mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=missing_t2_cached_http):
            with self.assertRaisesRegex(RuntimeError, r"timings missing required field cached_prefix_tokens"):
                ds1214_head_to_head.main()

        # Missing reasoning_tokens on Thinking Off workload raises via real sse_chat
        calls = [0]
        def missing_wl_rt_http(req, timeout=None):
            calls[0] += 1
            mt = json.loads(req.data.decode("utf-8"))["max_tokens"]
            rt = None if calls[0] == 2 else 0
            return _FakeResp(make_sse_lines(completion_tokens=mt, reasoning_tokens=rt))
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", rev, "--concurrency", "1", "--out", str(out_p)]), \
             mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864, ["none"])), \
             mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=missing_wl_rt_http):
            with self.assertRaisesRegex(RuntimeError, r"usage missing required field completion_tokens_details"):
                ds1214_head_to_head.main()

        # 3. muse_context_sweep raises on missing reasoning_tokens even for effort='none' via real sse_chat.
        calls = [0]
        def cs_missing_rt_http(req, timeout=None):
            calls[0] += 1
            mt = json.loads(req.data.decode("utf-8"))["max_tokens"]
            # 1 warmup + 1 reset + 1st fresh trial
            rt = None if calls[0] == 3 else 0
            return _FakeResp(make_sse_lines(prompt_tokens=1024, completion_tokens=mt, reasoning_tokens=rt, finish_reason="length"))
        with mock.patch.object(sys, "argv", ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--engine-revision", rev, "--sizes", "1024", "--reps", "1", "--out", str(self.root / "cs_r23g.json")]), \
             mock.patch.object(muse_context_sweep, "detect_model_info", return_value=("m", 36864, ["none"])), \
             mock.patch.object(muse_context_sweep, "build_prompt_for_target", return_value="tag\nbody"), \
             mock.patch.object(muse_context_sweep.urllib.request, "urlopen", side_effect=cs_missing_rt_http):
            with self.assertRaisesRegex(RuntimeError, r"usage missing required field completion_tokens_details"):
                muse_context_sweep.main()

        # 4. muse_concurrency_sweep rejects missing reasoning_tokens or finish_reason via real sse_chat.
        calls = [0]
        def conc_missing_rt_http(req, timeout=None):
            calls[0] += 1
            mt = json.loads(req.data.decode("utf-8"))["max_tokens"]
            rt = None if calls[0] == 2 else 0  # call 1 is reset, call 2 is slot 0
            return _FakeResp(make_sse_lines(prompt_tokens=1024, completion_tokens=mt, reasoning_tokens=rt, finish_reason="length"))
        with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", side_effect=conc_missing_rt_http):
            with self.assertRaisesRegex(RuntimeError, r"usage missing required field completion_tokens_details"):
                muse_concurrency_sweep.run_level_repeat("http://127.0.0.1:18080", "m", "muse1", 1024, "body", 1, 1, 1, 256)

        calls = [0]
        def conc_missing_fr_http(req, timeout=None):
            calls[0] += 1
            mt = json.loads(req.data.decode("utf-8"))["max_tokens"]
            fr = None if calls[0] == 2 else "length"
            return _FakeResp(make_sse_lines(prompt_tokens=1024, completion_tokens=mt, reasoning_tokens=0, finish_reason=fr))
        with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", side_effect=conc_missing_fr_http):
            with self.assertRaisesRegex(RuntimeError, r"unexpected usage in TEXT event"):
                muse_concurrency_sweep.run_level_repeat("http://127.0.0.1:18080", "m", "muse1", 1024, "body", 1, 1, 1, 256)

        # 5. Validator check_context_sweep line 426 rejects missing reasoning_tokens on paired fresh trial without defaulting to 0.
        sp_cs, q_cs, sp_cs_art, _ = self._build_v15_pair("medium", "r23g_prev_nort", include_diagnostics=True)
        sp_cs_art["context_sweep"]["sizes"]["1024"]["fresh"][0].pop("reasoning_tokens")
        self._rewrite_section(sp_cs, sp_cs_art, "bench/results/runs/muse1/speed_r23g_prev_nort.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp_cs, "quality": q_cs}}
        self.reject(r"missing required keys \['reasoning_tokens'\]")

    def test_rev23h_variant_cs_refused_temperature_max_seq_and_full_prefix_turn2(self):
        from unittest import mock
        bench_dir = validate.ROOT / "bench"
        scripts_dir = validate.ROOT / "scripts"
        for d in (bench_dir, scripts_dir):
            if str(d) not in sys.path:
                sys.path.insert(0, str(d))
        import ds1214_head_to_head  # noqa: E402
        import eval_fuego  # noqa: E402
        import muse_context_sweep  # noqa: E402

        # 1. Variant concurrency_sweep is refused for both tuning and ready variants.
        for vst in ("tuning", "ready"):
            sp, q, _, _ = self._build_v15_pair("medium", f"r23h_vcs_{vst}", include_diagnostics=True)
            self.data["variants"] = {
                "muse1-medium": {
                    "profile": "muse1",
                    "reasoning_effort": "medium",
                    "status": vst,
                    "speed": sp,
                    "quality": q,
                    "concurrency_sweep": {
                        "artifact": "bench/results/runs/muse1/concurrency_sweep.json",
                        "sha256": "a" * 64,
                        "revision": sp["source"]["revision"],
                        "measured_at": "2026-12-26T12:00:00Z",
                    },
                }
            }
            self.reject("concurrency_sweep is not supported for variants")

        # 2. eval_fuego writes temperature into summary; validator requires stage1.temperature == 0 on new ready runs.
        for temp_arg, expected_t in (("0.0", 0.0), ("0.7", 0.7)):
            out_s1 = self.root / f"stage1_t_{temp_arg}.json"
            with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--gsm8k", "0", "--humaneval", "0", "--parity-prompts", "0", "--temperature", temp_arg, "--out", str(out_s1)]):
                eval_fuego.main()
            s1_written = json.loads(out_s1.read_text(encoding="utf-8"))
            self.assertEqual(s1_written["temperature"], expected_t)
        with mock.patch.object(sys, "argv", ["eval_fuego.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--gsm8k", "0", "--humaneval", "0", "--temperature", "-0.1"]):
            with self.assertRaisesRegex(ValueError, "--temperature"):
                eval_fuego.main()

        for bad_temp in ("__MISSING__", 0.1, False):
            sp, q, _, ev = self._build_v15_pair("medium", f"r23h_t_{bad_temp}", include_diagnostics=True)
            st1_p = self.root / ev["stage1"]["artifact"]
            st1_obj = json.loads(st1_p.read_text(encoding="utf-8"))
            if bad_temp == "__MISSING__":
                st1_obj.pop("temperature")
            else:
                st1_obj["temperature"] = bad_temp
            st1_raw = json.dumps(st1_obj).encode()
            st1_p.write_bytes(st1_raw)
            ev["stage1"]["sha256"] = hashlib.sha256(st1_raw).hexdigest()
            self._rewrite_section(q, ev, f"bench/results/runs/muse1/eval_r23h_t_{bad_temp}.json")
            self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
            self.reject(r"(?:stage1 artifact requires temperature=0|stage1\.temperature: expected finite number, got bool|missing required keys \['temperature'\])")

        # 3. Both Stage 3 programs read max_model_len from /v1/models, write max_seq, and stop if missing.
        class _JsonResp:
            def __init__(self, obj):
                self._raw = json.dumps(obj).encode("utf-8")
            def read(self):
                return self._raw
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        rev = "a" * 40
        effs = ["none", "low", "medium", "high", "xhigh"]
        with mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", return_value=_JsonResp({"data": [{"id": "m", "max_model_len": 49152, "supported_reasoning_efforts": effs}]})):
            self.assertEqual(ds1214_head_to_head.detect_model_info("http://127.0.0.1:18080", requested_model="m"), ("m", 49152, effs))
        with mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", return_value=_JsonResp({"data": [{"id": "m", "supported_reasoning_efforts": effs}]})):
            with self.assertRaisesRegex(RuntimeError, "max_model_len"):
                ds1214_head_to_head.detect_model_info("http://127.0.0.1:18080", requested_model="m")
        with mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", return_value=_JsonResp({"data": [{"id": "other", "max_model_len": 36864, "supported_reasoning_efforts": effs}]})):
            with self.assertRaisesRegex(RuntimeError, r"/v1/models: requested model not found"):
                ds1214_head_to_head.detect_model_info("http://127.0.0.1:18080", requested_model="m")
        with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", return_value=_JsonResp({"data": [{"id": "m", "max_model_len": 36864, "supported_reasoning_efforts": effs}]})):
            self.assertEqual(muse_context_sweep.detect_model_info("http://127.0.0.1:18080"), ("m", 36864, effs))
        with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", return_value=_JsonResp({"data": [{"id": "m", "max_model_len": 0, "supported_reasoning_efforts": effs}]})):
            with self.assertRaisesRegex(RuntimeError, "max_model_len"):
                muse_context_sweep.detect_model_info("http://127.0.0.1:18080")

        # muse_context_sweep writes max_seq from /v1/models into sweep JSON.
        cs_out = self.root / "cs_r23h_maxseq.json"
        cs_trial = {
            "prompt_tokens": 1024, "cached_prefix_tokens": 0, "completion_tokens": 256,
            "reasoning_tokens": 0, "ttft_ms": 100.0, "decode_tps": 50.0, "total_ms": 5200.0,
            "finish_reason": "length", "mode": "tp1-dflash2", "_text": "full answer",
        }
        with mock.patch.object(sys, "argv", ["muse_context_sweep.py", "--url", "http://127.0.0.1:18080", "--setup", "muse1", "--topology", "local", "--engine-revision", rev, "--sizes", "1024", "--reps", "1", "--out", str(cs_out)]), \
             mock.patch.object(muse_context_sweep.urllib.request, "urlopen", return_value=_JsonResp({"data": [{"id": "m", "max_model_len": 49152, "supported_reasoning_efforts": effs}]})), \
             mock.patch.object(muse_context_sweep, "build_prompt_for_target", return_value="tag\nbody"), \
             mock.patch.object(muse_context_sweep, "sse_chat", side_effect=lambda *a, **k: dict(cs_trial)):
            muse_context_sweep.main()
        cs_written = json.loads(cs_out.read_text(encoding="utf-8"))
        self.assertEqual(cs_written["max_seq"], 49152)

        # Validator checks max_seq presence, equality between speed and context_sweep, and >= max_prompt + whole_budget.
        sp, q, sp_art, _ = self._build_v15_pair("medium", "r23h_noms", include_diagnostics=True)
        sp_art.pop("max_seq")
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_r23h_noms.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"missing required keys \['max_seq'\]")

        sp, q, sp_art, _ = self._build_v15_pair("medium", "r23h_nocsms", include_diagnostics=True)
        sp_art["context_sweep"].pop("max_seq")
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_r23h_nocsms.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject(r"context_sweep: missing required keys \['max_seq'\]")

        sp, q, sp_art, _ = self._build_v15_pair("medium", "r23h_diffms", include_diagnostics=True)
        sp_art["context_sweep"]["max_seq"] = 65536
        self._rewrite_section(sp, sp_art, "bench/results/runs/muse1/speed_r23h_diffms.json")
        self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
        self.reject("variants.muse1-medium.speed.context_sweep: artifact mismatch max_seq")

        # Exact boundary check with 32-token server reserve: +32 passes, +31 fails on both Thinking On and Thinking Off.
        for eff, budget in (("medium", 256 + 4096), ("none", 256)):
            sp, q, sp_art, _ = self._build_v15_pair(eff, f"r23h_bound_{eff}", include_diagnostics=True)
            cs_sz = sp_art["context_sweep"]["sizes"]
            max_p = max(
                tr["prompt_tokens"]
                for sz_k in ("1024", "8192", "32768")
                for kind in ("fresh", "followup")
                for tr in cs_sz[sz_k][kind]
            )
            sp_art["max_seq"] = max_p + budget + 32
            sp_art["context_sweep"]["max_seq"] = max_p + budget + 32
            self._rewrite_section(sp, sp_art, f"bench/results/runs/muse1/speed_r23h_ok_{eff}.json")
            self.data["variants"] = {f"muse1-{eff}": {"profile": "muse1", "reasoning_effort": eff, "status": "ready", "speed": sp, "quality": q}}
            validate.REPORT.write_text(json.dumps(self.data))
            validate.validate()

            sp_art["max_seq"] = max_p + budget + 31
            sp_art["context_sweep"]["max_seq"] = max_p + budget + 31
            self._rewrite_section(sp, sp_art, f"bench/results/runs/muse1/speed_r23h_short_{eff}.json")
            self.reject("max_seq .* must be >= largest prompt .* \\+ reserve \\(32\\)")

        # 4. Prefix probe Turn 2 receives the FULL Turn 1 answer (>160 chars, newlines + literal \n), and no text/preview enters the artifact.
        long_turn1 = ("Line 1 with literal \\n token.\n" + "A" * 220 + "\nTAIL_MARKER_END")
        self.assertGreater(len(long_turn1), 240)
        captured_msgs = []
        def fake_sse_full(url, model, msgs, max_tokens, extra=None, api_key=None, allow_empty_completion=False):
            captured_msgs.append(msgs)
            return {
                "prompt_tokens": 100 if len(msgs) == 1 else 260,
                "cached_prefix_tokens": 0 if len(msgs) == 1 else 100,
                "completion_tokens": 256 if max_tokens == 256 else 32,
                "reasoning_tokens": 0,
                "ttft_ms": 100.0,
                "decode_tps": 50.0,
                "total_ms": 5200.0,
                "finish_reason": "stop",
                "timings": {"prefill_ms": 50.0, "cached_prefix_tokens": 0 if len(msgs) == 1 else 100},
                "_text": long_turn1,
            }
        h2h_out = self.root / "h2h_r23h_full.json"
        with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", rev, "--concurrency", "1", "--out", str(h2h_out)]), \
             mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", return_value=_JsonResp({"data": [{"id": "m", "max_model_len": 36864, "supported_reasoning_efforts": ["none"]}]})), \
             mock.patch.object(ds1214_head_to_head, "sse_chat", side_effect=fake_sse_full):
            ds1214_head_to_head.main()
        # Find the multi-turn prefix probe Turn 2 call (3 messages: user, assistant, user)
        turn2_calls = [m for m in captured_msgs if len(m) == 3]
        self.assertEqual(len(turn2_calls), 1)
        self.assertEqual(turn2_calls[0][1]["role"], "assistant")
        self.assertEqual(turn2_calls[0][1]["content"], long_turn1)
        raw_h2h = h2h_out.read_text(encoding="utf-8")
        self.assertNotIn("TAIL_MARKER_END", raw_h2h)
        self.assertNotIn('"_text"', raw_h2h)
        self.assertNotIn('"preview"', raw_h2h)
        parsed_h2h = json.loads(raw_h2h)
        self.assertEqual(parsed_h2h["max_seq"], 36864)

        # 5. Cloud validator enforces reported==240 on Thinking entries and decode_tps formula on streamed trials.
        self.data.pop("variants", None)
        validate.REPORT.write_text(json.dumps(self.data))
        cloud_p = self.root / "bench/results/cloud_v1.json"
        cloud_data = json.loads(cloud_p.read_text(encoding="utf-8"))
        # Pick a streamed Claude Thinking entry
        slug = "claude-sonnet-5-6-medium"
        ev_c_p = self.root / "bench/results/runs/cloud" / slug / "eval.json"
        orig_ev_raw = ev_c_p.read_bytes()
        ev_c = json.loads(orig_ev_raw.decode("utf-8"))
        ev_c["reasoning_usage"]["reported"] = 239
        bad_ev_raw = json.dumps(ev_c).encode("utf-8")
        ev_c_p.write_bytes(bad_ev_raw)
        cloud_data["models"][slug]["eval_sha256"] = hashlib.sha256(bad_ev_raw).hexdigest()
        cloud_p.write_text(json.dumps(cloud_data))
        with self.assertRaisesRegex(ValueError, r"reasoning_usage\.reported: must be 240"):
            validate.validate()
        ev_c_p.write_bytes(orig_ev_raw)
        cloud_data["models"][slug]["eval_sha256"] = hashlib.sha256(orig_ev_raw).hexdigest()

        sp_c_p = self.root / "bench/results/runs/cloud" / slug / "speed.json"
        orig_sp_raw = sp_c_p.read_bytes()
        sp_c = json.loads(orig_sp_raw.decode("utf-8"))
        sp_c["sizes"]["1024"]["fresh"][0]["decode_tps"] = 99999.0
        bad_sp_raw = json.dumps(sp_c).encode("utf-8")
        sp_c_p.write_bytes(bad_sp_raw)
        cloud_data["models"][slug]["speed_sha256"] = hashlib.sha256(bad_sp_raw).hexdigest()
        cloud_p.write_text(json.dumps(cloud_data))
        with self.assertRaisesRegex(ValueError, "decode_tps .* disagrees"):
            validate.validate()
        sp_c_p.write_bytes(orig_sp_raw)
        cloud_data["models"][slug]["speed_sha256"] = hashlib.sha256(orig_sp_raw).hexdigest()
        cloud_p.write_text(json.dumps(cloud_data))

    def test_rev23i_reserve_sse_chat_gate_and_measured_at(self):
        from unittest import mock
        bench_dir = validate.ROOT / "bench"
        if str(bench_dir) not in sys.path:
            sys.path.insert(0, str(bench_dir))
        import ds1214_head_to_head  # noqa: E402
        import muse_concurrency_sweep  # noqa: E402
        import muse_context_sweep  # noqa: E402

        class _FakeResp:
            def __init__(self, lines): self._lines = lines
            def __enter__(self): return iter(self._lines)
            def __exit__(self, *a): return False

        def make_lines(prompt_tokens=100, completion_tokens=32, rt="__ZERO__", finish_reason="stop", cached_prefix_tokens=0, prefill_ms=50.0, mode="tp1-dflash2", model="m"):
            rt_int = 0 if rt in ("__ZERO__", "__MISSING__") else rt
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens + rt_int,
                "prompt_tokens_details": {"cached_tokens": cached_prefix_tokens},
            }
            if rt == "__ZERO__":
                usage["completion_tokens_details"] = {"reasoning_tokens": 0}
            elif rt != "__MISSING__":
                usage["completion_tokens_details"] = {"reasoning_tokens": rt}
            base_ev = {"id": "spark-stream", "object": "chat.completion.chunk", "model": model}
            text_rec = {**base_ev, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]}
            rec = {
                **base_ev,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "usage": usage,
                "timings": {
                    "mode": mode, "prefill_ms": prefill_ms,
                    "decode_ms": 250.0, "tok_per_sec": 128.0, "rounds": 10,
                    "avg_tok_per_round": 3.2, "draft_ms_avg": 2.0, "verify_ms_avg": 12.0,
                    "saguaro_hits": 0, "saguaro_misses": 0,
                    "prompt_tokens": prompt_tokens, "cached_prefix_tokens": cached_prefix_tokens,
                    "completion_tokens": completion_tokens + rt_int,
                },
            }
            return [
                f"data: {json.dumps(text_rec)}\n".encode("utf-8"),
                b"\n",
                f"data: {json.dumps(rec)}\n".encode("utf-8"),
                b"\n",
                b"data: [DONE]\n",
                b"\n",
            ]

        # 1. End-to-end ds1214_head_to_head.main() stops when prefill OR baseline concurrency gets a server
        #    that omits reasoning_tokens, emits non-zero reasoning_tokens with effort='none', or emits bad SSE JSON.
        rev = "a" * 40
        out_p = self.root / "h2h_r23i.json"
        # Call order: 1=warmup, 2..6=workloads, 7..10=prefill, 11..12=prefix probe, 13=concurrency c=1
        for target_call, mode_kind, expected_err in (
            (7, "missing_rt", r"usage missing required field completion_tokens_details"),
            (13, "missing_rt", r"usage missing required field completion_tokens_details"),
            (7, "nonzero_rt", r"usage\.completion_tokens_details\.reasoning_tokens must be 0 when reasoning_effort is none"),
            (13, "nonzero_rt", r"usage\.completion_tokens_details\.reasoning_tokens must be 0 when reasoning_effort is none"),
            (7, "bad_json", r"malformed JSON in SSE data line"),
            (13, "bad_json", r"malformed JSON in SSE data line"),
        ):
            calls = [0]
            def fake_http(req, timeout=None, _target=target_call, _kind=mode_kind):
                calls[0] += 1
                mt = json.loads(req.data.decode("utf-8"))["max_tokens"]
                if calls[0] == _target:
                    if _kind == "missing_rt":
                        return _FakeResp(make_lines(completion_tokens=mt, rt="__MISSING__"))
                    if _kind == "nonzero_rt":
                        return _FakeResp(make_lines(completion_tokens=mt, rt=2))
                    return _FakeResp([b"data: {broken\n", b"\n", b"data: [DONE]\n", b"\n"])
                return _FakeResp(make_lines(completion_tokens=mt))
            with mock.patch.object(sys, "argv", ["ds1214_head_to_head.py", "--url", "http://127.0.0.1:18080", "--model", "m", "--label", "t", "--engine-revision", rev, "--concurrency", "1", "--out", str(out_p)]), \
                 mock.patch.object(ds1214_head_to_head, "detect_model_info", return_value=("m", 36864, ["none"])), \
                 mock.patch.object(ds1214_head_to_head.urllib.request, "urlopen", side_effect=fake_http):
                with self.assertRaisesRegex(RuntimeError, expected_err):
                    ds1214_head_to_head.main()

        # 2. muse_concurrency_sweep also stops on malformed SSE JSON via shared muse_context_sweep.sse_chat.
        calls = [0]
        def conc_bad_json(req, timeout=None):
            calls[0] += 1
            mt = json.loads(req.data.decode("utf-8"))["max_tokens"]
            if calls[0] == 2:
                return _FakeResp([b"data: {broken\n", b"\n", b"data: [DONE]\n", b"\n"])
            return _FakeResp(make_lines(prompt_tokens=1024, completion_tokens=mt, finish_reason="length"))
        with mock.patch.object(muse_context_sweep.urllib.request, "urlopen", side_effect=conc_bad_json):
            with self.assertRaisesRegex(RuntimeError, r"malformed JSON in SSE data line"):
                muse_concurrency_sweep.run_level_repeat("http://127.0.0.1:18080", "m", "muse1", 1024, "body", 1, 1, 1, 256)

        # 3. P2b: measured_at is REQUIRED on speed.source and quality.source for every new ready entry (variant & profile).
        for missing_sec in ("speed", "quality"):
            sp, q, _, _ = self._build_v15_pair("medium", f"r23i_nom_{missing_sec}", include_diagnostics=True)
            (sp if missing_sec == "speed" else q)["source"].pop("measured_at", None)
            self.data["variants"] = {"muse1-medium": {"profile": "muse1", "reasoning_effort": "medium", "status": "ready", "speed": sp, "quality": q}}
            self.reject("new ready run requires source.measured_at")

        orig_sp_m1 = copy.deepcopy(self.data["speed"]["muse1"])
        orig_q_m1 = copy.deepcopy(self.data["quality"]["muse1"])
        self.data.pop("variants", None)
        for missing_sec in ("speed", "quality"):
            sp_p, q_p, _, _ = self._build_v15_pair("none", f"r23i_prof_nom_{missing_sec}", include_diagnostics=True)
            (sp_p if missing_sec == "speed" else q_p)["source"].pop("measured_at", None)
            self.data["speed"]["muse1"] = sp_p
            self.data["quality"]["muse1"] = q_p
            self.reject("new ready run requires source.measured_at")
        self.data["speed"]["muse1"] = orig_sp_m1
        self.data["quality"]["muse1"] = orig_q_m1


if __name__ == "__main__":
    unittest.main()
