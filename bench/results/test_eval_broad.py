#!/usr/bin/env python3
"""Unit tests for FIRE answer extraction, timeout, and checkpointing in scripts/eval_broad.py."""
import hashlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_broad  # noqa: E402
sys.path.insert(0, str(ROOT / "bench/results"))
import validate  # noqa: E402


class TestExtractChoice(unittest.TestCase):
    def test_standard_boxed_forms(self):
        self.assertEqual(eval_broad.extract_choice(r"Thus \boxed{B}.", "ABCD"), "B")
        self.assertEqual(eval_broad.extract_choice(r"Result: \boxed{(C)}", "ABCDEFGHIJ"), "C")
        self.assertEqual(eval_broad.extract_choice(r"\(\boxed{\text{A}}\)", "ABCDEFGHIJ"), "A")
        self.assertEqual(eval_broad.extract_choice(r"\[\boxed{\textbf{H}}\]", "ABCDEFGHIJ"), "H")
        self.assertEqual(eval_broad.extract_choice(r"\[\boxed{\mathrm{(D)}}\]", "ABCD"), "D")

    def test_boxed_letter_with_option_text(self):
        self.assertEqual(eval_broad.extract_choice(r"\[\boxed{(A)\ 4}\]", "ABCDEFGHIJ"), "A")
        self.assertEqual(eval_broad.extract_choice(r"\[\boxed{\text{(B) }0.19634}\]", "ABCDEFGHIJ"), "B")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{(C) -4.5}", "ABCDEFGHIJ"), "C")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{C) 2.8108}", "ABCDEFGHIJ"), "C")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{\text{Option G}}", "ABCDEFGHIJ"), "G")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{Choice (F)}", "ABCDEFGHIJ"), "F")

    def test_uses_last_valid_boxed_choice(self):
        text = r"First we check \boxed{E = mc^2}, then conclude \boxed{\text{(B) }0.19634}."
        self.assertEqual(eval_broad.extract_choice(text, "ABCDEFGHIJ"), "B")

    def test_rejects_math_expressions_and_english_words(self):
        self.assertEqual(eval_broad.extract_choice(r"\boxed{E = mc^2}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{A + B = 5}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{(A)+B}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{(B)^2}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{(A) = 2}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{(A) + B}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{(A) - B}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{(A)\times 2}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{\text{An apple}}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{D/2}", "ABCD"), "")

    def test_fallback_patterns(self):
        self.assertEqual(eval_broad.extract_choice("Therefore the final answer is **C**.", "ABCD"), "C")
        self.assertEqual(eval_broad.extract_choice("Reasoning...\n(D)", "ABCD"), "D")


class TestTimeoutAndCheckpoint(unittest.TestCase):
    def _base_header(self, **overrides):
        hdr = {
            "kind": "header",
            "version": 1,
            "harness_sha256": "a" * 64,
            "protocol_sha256": None,
            "url_sha256": hashlib.sha256(b"http://127.0.0.1:18080").hexdigest(),
            "health_fingerprint": None,
            "model": "muse-glimmer-1.5-30b-nvfp4",
            "topology": "local",
            "reasoning_effort": "medium",
            "temperature": 1.0,
            "top_p": 0.95,
            "max_tokens": {"mmlu_pro": 16384, "gpqa": 16384, "livecodebench": 16384, "ifeval": 16384},
            "counts": {"gpqa": 2, "mmlu_pro": 2, "ifeval": 0, "livecodebench": 0},
            "weights_revision": None,
            "quantization": None,
            "engine_revision": "cf561d3332ee9adbac5552023c09247365f4e9bf",
        }
        hdr.update(overrides)
        return hdr

    def test_post_chat_forwards_timeout_and_rejects_nonpositive(self):
        fake_resp = mock.MagicMock()
        fake_resp.__enter__.return_value.read.return_value = b'{"choices":[{"message":{"content":"ok"}}]}'
        with mock.patch("urllib.request.urlopen", return_value=fake_resp) as m_open:
            resp, elapsed = eval_broad.post_chat(
                "http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], timeout=1800.0
            )
            self.assertEqual(resp["choices"][0]["message"]["content"], "ok")
            self.assertGreaterEqual(elapsed, 0.0)
            self.assertEqual(m_open.call_args.kwargs["timeout"], 1800.0)
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                eval_broad.post_chat("http://127.0.0.1:18080", "m", [], timeout=bad)

    def test_checkpoint_identity_guards_and_trailing_trim(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "run.jsonl"
            hdr = self._base_header()
            rsha0 = eval_broad.row_digest({"problem": "Q0", "solution": r"\boxed{A}"})
            rsha1 = eval_broad.row_digest({"problem": "Q1", "solution": r"\boxed{B}"})
            resp = {
                "choices": [{"finish_reason": "stop", "message": {"content": r"\boxed{A}"}}],
                "timings": {"mode": "tp1-dflash2"},
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 5}},
            }
            with eval_broad.CheckpointStore(ckpt_path, hdr, resume=False) as store:
                self.assertEqual(stat.S_IMODE(ckpt_path.stat().st_mode), 0o600)
                store.put("gpqa", 0, "digest_gpqa", rsha0, 1234.5, True, resp)
                # Overlapping resume while locked must fail closed.
                with self.assertRaises(RuntimeError):
                    eval_broad.CheckpointStore(ckpt_path, hdr, resume=True)

            # Missing file on --resume must fail closed instead of starting fresh.
            with self.assertRaises(RuntimeError):
                eval_broad.CheckpointStore(Path(td) / "missing.jsonl", hdr, resume=True)

            # Overwriting without --resume must fail closed.
            with self.assertRaises(RuntimeError):
                eval_broad.CheckpointStore(ckpt_path, hdr, resume=False)

            # Identity mismatches must fail closed without printing raw URLs.
            for field, val in [
                ("url_sha256", hashlib.sha256(b"http://private-host.lan:18081").hexdigest()),
                ("model", "deepseek-v4.1-flash"),
                ("reasoning_effort", "high"),
                ("engine_revision", "0" * 40),
                ("temperature", 0.0),
                ("harness_sha256", "b" * 64),
            ]:
                with self.assertRaises(RuntimeError) as ctx:
                    eval_broad.CheckpointStore(ckpt_path, self._base_header(**{field: val}), resume=True)
                self.assertNotIn("private-host.lan", str(ctx.exception))

            # Simulate SIGKILL mid-write on trailing line without newline.
            with open(ckpt_path, "a", encoding="utf-8") as f:
                f.write('{"kind":"item","suite":"gpqa","index":1')

            with eval_broad.CheckpointStore(ckpt_path, hdr, resume=True) as resumed:
                self.assertEqual(len(resumed.items), 1)
                rec = resumed.get("gpqa", 0, "digest_gpqa", rsha0)
                self.assertIsNotNone(rec)
                self.assertEqual(rec["elapsed_ms"], 1234.5)
                self.assertTrue(rec["passed"])

                # Wrong task_ids_sha256 or changed row content must fail closed.
                with self.assertRaises(RuntimeError):
                    resumed.get("gpqa", 0, "wrong_digest", rsha0)
                with self.assertRaises(RuntimeError):
                    resumed.get("gpqa", 0, "digest_gpqa", rsha1)

                # Subsequent put after trim writes cleanly on a new line.
                resumed.put("gpqa", 1, "digest_gpqa", rsha1, 2345.0, False, resp)

            with eval_broad.CheckpointStore(ckpt_path, hdr, resume=True) as resumed2:
                self.assertEqual(len(resumed2.items), 2)

    def test_checkpoint_resume_matches_uninterrupted_summary(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gpqa_rows = [
                {"problem": "Q0", "solution": r"\boxed{A}"},
                {"problem": "Q1", "solution": r"\boxed{B}"},
            ]
            mmlu_rows = [
                {"question_id": 10, "question": "M0", "options": ["x", "y"], "answer": "B"},
                {"question_id": 11, "question": "M1", "options": ["x", "y"], "answer": "A"},
            ]
            (td_path / "gpqa_v1_60.jsonl").write_text("\n".join(json.dumps(r) for r in gpqa_rows) + "\n", encoding="utf-8")
            (td_path / "mmlu_pro_v1_60.jsonl").write_text("\n".join(json.dumps(r) for r in mmlu_rows) + "\n", encoding="utf-8")

            canned = [
                ({"choices": [{"finish_reason": "stop", "message": {"content": r"\boxed{A}"}}], "timings": {"mode": "tp4-dflash2"}, "usage": {"prompt_tokens": 10, "completion_tokens": 12, "completion_tokens_details": {"reasoning_tokens": 4}}}, 100.0),
                ({"choices": [{"finish_reason": "length", "message": {"content": r"\boxed{C}"}}], "timings": {"mode": "tp4-dflash2"}, "usage": {"prompt_tokens": 15, "completion_tokens": 50, "completion_tokens_details": {"reasoning_tokens": 20}}}, 250.0),
                ({"choices": [{"finish_reason": "stop", "message": {"content": r"\boxed{B}"}}], "timings": {"mode": "tp4-dflash2"}, "usage": {"prompt_tokens": 20, "completion_tokens": 14, "completion_tokens_details": {"reasoning_tokens": 0}}}, 150.0),
                ({"choices": [{"finish_reason": "stop", "message": {"content": r"\boxed{A}"}}], "timings": {"mode": "tp4-dflash2"}, "usage": {"prompt_tokens": 18, "completion_tokens": 16, "completion_tokens_details": {"reasoning_tokens": 8}}}, 200.0),
            ]

            def run_once(argv, responses):
                it = iter(responses)
                def fake_post(*a, **kw):
                    return next(it)
                with mock.patch.object(sys, "argv", ["eval_broad.py"] + argv), \
                     mock.patch.object(eval_broad, "post_chat", side_effect=fake_post), \
                     mock.patch("sys.stdout", new=io.StringIO()):
                    eval_broad.main()

            out_full = td_path / "full.json"
            base_args = [
                "--model", "muse-glimmer-1.5-30b-nvfp4",
                "--evaldata", str(td_path),
                "--gpqa", "2", "--mmlu-pro", "2",
                "--temperature", "1.0", "--top-p", "0.95",
                "--reasoning-effort", "medium", "--topology", "switch",
                "--engine-revision", "cf561d3332ee9adbac5552023c09247365f4e9bf",
                "--request-timeout", "1800",
            ]
            run_once(base_args + ["--out", str(out_full)], canned)

            ckpt = td_path / "ckpt.jsonl"
            out_resumed = td_path / "resumed.json"
            # Crash right after 2 completed questions.
            def crash_after_two(*a, **kw):
                idx = crash_after_two.calls
                crash_after_two.calls += 1
                if idx == 2:
                    raise TimeoutError("simulated timeout")
                return canned[idx]
            crash_after_two.calls = 0

            with self.assertRaises(TimeoutError):
                with mock.patch.object(sys, "argv", ["eval_broad.py"] + base_args + ["--checkpoint", str(ckpt), "--out", str(out_resumed)]), \
                     mock.patch.object(eval_broad, "post_chat", side_effect=crash_after_two), \
                     mock.patch("sys.stdout", new=io.StringIO()):
                    eval_broad.main()

            # Resume should only query the remaining 2 items and match uninterrupted output except checkpoint_sessions.
            run_once(base_args + ["--checkpoint", str(ckpt), "--resume", "--out", str(out_resumed)], canned[2:])
            full_obj = json.loads(out_full.read_text(encoding="utf-8"))
            resumed_obj = json.loads(out_resumed.read_text(encoding="utf-8"))
            self.assertEqual(resumed_obj.pop("checkpoint_sessions"), 2)
            self.assertEqual(full_obj, resumed_obj)
            self.assertEqual(resumed_obj["engine_revision"], "cf561d3332ee9adbac5552023c09247365f4e9bf")
            self.assertNotIn("127.0.0.1", ckpt.read_text(encoding="utf-8"))

            # Uninterrupted checkpointed run records checkpoint_sessions == 1.
            ckpt_single = td_path / "ckpt_single.jsonl"
            out_single = td_path / "single.json"
            run_once(base_args + ["--checkpoint", str(ckpt_single), "--out", str(out_single)], canned)
            single_obj = json.loads(out_single.read_text(encoding="utf-8"))
            self.assertEqual(single_obj.pop("checkpoint_sessions"), 1)
            self.assertEqual(full_obj, single_obj)

            # Resuming an already-complete checkpoint does not inflate checkpoint_sessions.
            out_single_re = td_path / "single_re.json"
            run_once(base_args + ["--checkpoint", str(ckpt_single), "--resume", "--out", str(out_single_re)], [])
            self.assertEqual(json.loads(out_single_re.read_text(encoding="utf-8"))["checkpoint_sessions"], 1)

            # Resuming against a different server mode must fail closed.
            ckpt_bad_mode = td_path / "ckpt_mode.jsonl"
            with open(ckpt_bad_mode, "w", encoding="utf-8") as f:
                lines = ckpt.read_text(encoding="utf-8").splitlines(keepends=True)
                # Keep header, session 1, and first 2 gpqa items (tp4-dflash2).
                f.writelines(lines[:4])
            wrong_mode_resp = (
                {"choices": [{"finish_reason": "stop", "message": {"content": r"\boxed{B}"}}], "timings": {"mode": "tp1-dflash2"}, "usage": {"prompt_tokens": 20, "completion_tokens": 14}},
                150.0,
            )
            with self.assertRaises(RuntimeError):
                run_once(base_args + ["--checkpoint", str(ckpt_bad_mode), "--resume"], [wrong_mode_resp])

            # Resuming against a different endpoint URL must fail closed without leaking the URL.
            with self.assertRaises(RuntimeError) as url_ctx:
                run_once(base_args + ["--url", "http://secret-spark.lan:18081", "--checkpoint", str(ckpt_bad_mode), "--resume"], canned[2:])
            self.assertNotIn("secret-spark.lan", str(url_ctx.exception))

            # Checkpoint requires a valid 40-char hex --engine-revision.
            no_rev_args = [a for i, a in enumerate(base_args) if a != "--engine-revision" and (i == 0 or base_args[i - 1] != "--engine-revision")]
            for bad_rev in ([], ["--engine-revision", "not-a-sha"], ["--engine-revision", "A" * 40]):
                with self.assertRaises(RuntimeError):
                    run_once(no_rev_args + bad_rev + ["--checkpoint", str(td_path / "norev.jsonl")], canned)

            # Checkpoint and --out must not resolve to the same file or share an inode via hard link.
            same_path = td_path / "same.jsonl"
            with self.assertRaises(RuntimeError):
                run_once(base_args + ["--checkpoint", str(same_path), "--out", str(same_path)], canned)
            hardlink_out = td_path / "hardlink_out.json"
            os.link(ckpt, hardlink_out)
            with self.assertRaises(RuntimeError):
                run_once(base_args + ["--checkpoint", str(ckpt), "--resume", "--out", str(hardlink_out)], [])

            # Existing --out file permissions (e.g. 0600) are preserved on atomic replace.
            priv_out = td_path / "private_out.json"
            priv_out.write_text("{}", encoding="utf-8")
            os.chmod(priv_out, 0o600)
            run_once(base_args + ["--checkpoint", str(ckpt_single), "--resume", "--out", str(priv_out)], [])
            self.assertEqual(stat.S_IMODE(priv_out.stat().st_mode), 0o600)

            # /health fingerprinting works for current Muse and DeepSeek /health shapes (without engine_revision)
            # and rejects mismatched engine_revision when a server exposes it.
            rev = "cf561d3332ee9adbac5552023c09247365f4e9bf"
            muse_health = {"status": "ok", "engine": "fuego", "version": "1.0.0", "model": "muse-glimmer-1.5-30b-nvfp4", "tp_size": 4, "max_model_len": 36864, "saguaro": False}
            ds_health = {"status": "ok", "engine": "fuego", "version": "1.0.0", "model": "deepseek-v4.1-flash", "tp_size": 4, "max_model_len": 36864}
            self.assertEqual(eval_broad.health_fingerprint(muse_health, rev)["tp_size"], 4)
            self.assertEqual(eval_broad.health_fingerprint(ds_health, rev)["model"], "deepseek-v4.1-flash")
            with self.assertRaises(RuntimeError):
                eval_broad.health_fingerprint(dict(muse_health, engine_revision="0" * 40), rev)
            self.assertEqual(eval_broad.health_fingerprint(dict(muse_health, engine_revision=rev), rev)["engine_revision"], rev)

            # End-to-end --protocol --checkpoint + --resume works against current Muse /health shape
            # and rejects a server /health change (e.g. tp_size 4 -> 1) on resume.
            proto_path = td_path / "mini_proto.json"
            harness_sha = hashlib.sha256((ROOT / "scripts/eval_broad.py").read_bytes()).hexdigest()
            gpqa_digest = eval_broad.verify_task_ids_digest("gpqa", gpqa_rows, None)
            mmlu_digest = eval_broad.verify_task_ids_digest("mmlu_pro", mmlu_rows, None)
            empty_digest = hashlib.sha256(b"[]").hexdigest()
            proto_obj = {
                "harness_sha256": harness_sha,
                "decoding": {
                    "reasoning_effort": "medium",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "max_tokens": {"mmlu_pro": 16384, "gpqa": 16384, "livecodebench": 16384, "ifeval": 16384},
                },
                "suites": {
                    "gpqa": {"total": 2, "task_ids_sha256": gpqa_digest},
                    "mmlu_pro": {"total": 2, "task_ids_sha256": mmlu_digest},
                    "ifeval": {"total": 0, "task_ids_sha256": empty_digest},
                    "livecodebench": {"total": 0, "task_ids_sha256": empty_digest},
                },
            }
            proto_path.write_text(json.dumps(proto_obj), encoding="utf-8")
            p_ckpt = td_path / "proto_ckpt.jsonl"
            p_out = td_path / "proto_out.json"
            p_calls = {"n": 0}
            def crash_proto(*a, **kw):
                idx = p_calls["n"]
                p_calls["n"] += 1
                if idx == 2:
                    raise TimeoutError("simulated timeout")
                return canned[idx]
            with mock.patch.object(eval_broad, "langdetect", object()), \
                 mock.patch.object(eval_broad, "nltk", object()), \
                 mock.patch.object(eval_broad, "detect_health", return_value=muse_health):
                with self.assertRaises(TimeoutError):
                    with mock.patch.object(sys, "argv", ["eval_broad.py"] + base_args + ["--protocol", str(proto_path), "--checkpoint", str(p_ckpt), "--out", str(p_out)]), \
                         mock.patch.object(eval_broad, "post_chat", side_effect=crash_proto), \
                         mock.patch("sys.stdout", new=io.StringIO()):
                        eval_broad.main()
                # Resuming against same Muse /health succeeds and records checkpoint_sessions == 2.
                run_once(base_args + ["--protocol", str(proto_path), "--checkpoint", str(p_ckpt), "--resume", "--out", str(p_out)], canned[2:])
                self.assertEqual(json.loads(p_out.read_text(encoding="utf-8"))["checkpoint_sessions"], 2)
            # Resuming against a changed /health (tp_size 4 -> 1) fails closed.
            with mock.patch.object(eval_broad, "langdetect", object()), \
                 mock.patch.object(eval_broad, "nltk", object()), \
                 mock.patch.object(eval_broad, "detect_health", return_value=dict(muse_health, tp_size=1)):
                with self.assertRaises(RuntimeError):
                    run_once(base_args + ["--protocol", str(proto_path), "--checkpoint", str(p_ckpt), "--resume", "--out", str(p_out)], [])

            # If /health changes mid-run before saving an item, that item must NOT be written to the checkpoint.
            p_ckpt_mid = td_path / "proto_ckpt_mid.jsonl"
            health_seq = iter([muse_health, muse_health, dict(muse_health, tp_size=1)])
            with mock.patch.object(eval_broad, "langdetect", object()), \
                 mock.patch.object(eval_broad, "nltk", object()), \
                 mock.patch.object(eval_broad, "detect_health", side_effect=lambda *_: next(health_seq)):
                with self.assertRaises(RuntimeError):
                    run_once(base_args + ["--protocol", str(proto_path), "--checkpoint", str(p_ckpt_mid), "--out", str(p_out)], canned)
            # Only item 0 was saved before /health drifted on item 1.
            saved_items = [
                json.loads(line)
                for line in p_ckpt_mid.read_text(encoding="utf-8").splitlines()
                if json.loads(line).get("kind") == "item"
            ]
            self.assertEqual([(it["suite"], it["index"]) for it in saved_items], [("gpqa", 0)])

            # Mutating grading content (same question_id) between runs must fail closed on resume.
            mutated_mmlu = [
                {"question_id": 10, "question": "M0", "options": ["x", "y"], "answer": "A"},
                {"question_id": 11, "question": "M1", "options": ["x", "y"], "answer": "A"},
            ]
            (td_path / "mmlu_pro_v1_60.jsonl").write_text("\n".join(json.dumps(r) for r in mutated_mmlu) + "\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_once(base_args + ["--checkpoint", str(ckpt), "--resume", "--out", str(out_resumed)], [])

    def test_quality_v1_5_manifests_match_harness_and_validator(self):
        harness_sha = hashlib.sha256((ROOT / "scripts/eval_broad.py").read_bytes()).hexdigest()
        efforts = ("none", "low", "medium", "high", "xhigh", "max", "adaptive", "enabled")
        for eff in efforts:
            fname = "quality_v1_5_protocol.json" if eff == "none" else f"quality_v1_5_protocol_{eff}.json"
            p = ROOT / "bench/results" / fname
            self.assertTrue(p.is_file(), f"missing {fname}")
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(data["protocol"], "quality_v1_5")
            self.assertEqual(data["harness_sha256"], harness_sha)
            self.assertEqual(data["decoding"]["reasoning_effort"], eff)
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertIn(digest, validate.allowed_protocol_shas_for_effort(eff))


if __name__ == "__main__":
    unittest.main()
