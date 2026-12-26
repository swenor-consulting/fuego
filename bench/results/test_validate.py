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
                "reasoning_effort": "none",
                "protocol_sha256": proto_sha,
                "access_path": "subscription-cli",
                "tools_enabled": False,
                "web_search_enabled": False,
                "scores": {"mmlu_pro": [50, 60], "gpqa": [40, 60], "livecodebench": [45, 60], "ifeval": [55, 60]},
                "reasoning_usage": {"requests": 240, "reported": 240, "nonzero": 1, "total_tokens": 12, "max_tokens": 12},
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
                with self.assertRaisesRegex(ValueError, "0 observed reasoning tokens"):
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
                "reasoning_effort": "none",
                "protocol_sha256": proto_sha,
                "access_path": "subscription-cli",
                "tools_enabled": False,
                "web_search_enabled": False,
                "scores": {"mmlu_pro": [50, 60], "gpqa": [40, 60], "livecodebench": [45, 60], "ifeval": [55, 60]},
                "reasoning_usage": {"requests": 240, "reported": 240, "nonzero": 0, "total_tokens": 0, "max_tokens": 0},
            }
            ev_bytes = json.dumps(eval_obj).encode("utf-8")
            (root / "bench/results/runs/cloud/test-buf/eval.json").write_bytes(ev_bytes)

            speed_obj = {
                "model_id": "test-model",
                "reasoning_effort": "none",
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
                            }
                            for i in range(3)
                        ]
                    }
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
                with self.assertRaises(ValueError):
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
        for section in ("speed", "quality"):
            self.data[section]["muse1"]["source"]["revision"] = "0" * 40
        self.reject("speed.muse1: artifact mismatch engine_revision")

    def test_profile(self):
        for section in ("speed", "quality"):
            src = self.data[section]["muse1"]["source"]
            other = self.data[section]["muse4"]["source"]
            src.update(artifact=other["artifact"], sha256=other["sha256"])
        self.reject("speed.muse1: artifact mismatch topology")

    def mutate_artifact(self, section, field, value):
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
        self.mutate_artifact("quality", "engine_revision", "0" * 40)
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

    def test_checkpoint_sessions(self):
        self.mutate_artifact("quality", "checkpoint_sessions", 2)
        validate.REPORT.write_text(json.dumps(self.data))
        validate.validate()
        for bad in (0, -1, True, "2"):
            self.mutate_artifact("quality", "checkpoint_sessions", bad)
            self.reject("invalid checkpoint_sessions")


if __name__ == "__main__":
    unittest.main()
