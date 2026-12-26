#!/usr/bin/env python3
"""Unit tests for FIRE answer extraction and request timeout in scripts/eval_broad.py."""
import hashlib
import io
import json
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


class TestRequestTimeoutAndManifests(unittest.TestCase):
    def test_post_chat_default_and_explicit_timeout(self):
        fake_resp = mock.MagicMock()
        fake_resp.__enter__.return_value.read.return_value = b'{"choices":[{"message":{"content":"ok"}}]}'
        with mock.patch("urllib.request.urlopen", return_value=fake_resp) as m_open:
            resp, elapsed = eval_broad.post_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}])
            self.assertEqual(resp["choices"][0]["message"]["content"], "ok")
            self.assertGreaterEqual(elapsed, 0.0)
            self.assertEqual(m_open.call_args.kwargs["timeout"], 1800.0)
            eval_broad.post_chat("http://127.0.0.1:18080", "m", [{"role": "user", "content": "hi"}], timeout=900.0)
            self.assertEqual(m_open.call_args.kwargs["timeout"], 900.0)
        for bad in (0, -1, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                eval_broad.post_chat("http://127.0.0.1:18080", "m", [], timeout=bad)

    def test_cli_forwards_request_timeout_to_all_suites_and_rejects_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            (td_path / "gpqa_v1_60.jsonl").write_text(json.dumps({"problem": "Q", "solution": r"\boxed{A}"}) + "\n", encoding="utf-8")
            (td_path / "mmlu_pro_v1_60.jsonl").write_text(json.dumps({"question_id": 1, "question": "M", "options": ["x", "y"], "answer": "A"}) + "\n", encoding="utf-8")
            (td_path / "ifeval_v1_60.jsonl").write_text(json.dumps({"key": 1, "prompt": "Say hi", "instruction_id_list": [], "kwargs": []}) + "\n", encoding="utf-8")
            (td_path / "livecodebench_v1_60.jsonl").write_text(json.dumps({"question_id": "lcb1", "question_content": "Echo", "starter_code": "", "public_test_cases": "[]", "private_test_cases": ""}) + "\n", encoding="utf-8")

            seen_timeouts = []
            def fake_post(*a, **kw):
                seen_timeouts.append(kw.get("timeout"))
                return ({"choices": [{"finish_reason": "stop", "message": {"content": r"\boxed{A}"}}], "timings": {"mode": "tp1-dflash2"}, "usage": {"prompt_tokens": 5, "completion_tokens": 5}}, 50.0)

            argv = [
                "eval_broad.py", "--model", "m", "--evaldata", str(td_path),
                "--gpqa", "1", "--mmlu-pro", "1", "--ifeval", "1", "--livecodebench", "1",
                "--request-timeout", "1234.5",
            ]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(eval_broad, "post_chat", side_effect=fake_post), \
                 mock.patch.object(eval_broad, "check_livecodebench", return_value=True), \
                 mock.patch("sys.stdout", new=io.StringIO()):
                eval_broad.main()
            self.assertEqual(seen_timeouts, [1234.5, 1234.5, 1234.5, 1234.5])

            for bad in ("0", "-5", "nan", "inf"):
                with mock.patch.object(sys, "argv", ["eval_broad.py", "--model", "m", "--request-timeout", bad]):
                    with self.assertRaises(ValueError):
                        eval_broad.main()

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
