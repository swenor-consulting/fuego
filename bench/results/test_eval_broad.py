#!/usr/bin/env python3
"""Unit tests for FIRE answer extraction and request timeout in scripts/eval_broad.py."""
import hashlib
import io
import json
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

    def test_v16_manifests_pin_current_harness_without_changing_scoring(self):
        harness_sha = hashlib.sha256((ROOT / "scripts/eval_broad.py").read_bytes()).hexdigest()
        for effort in validate.EFFORTS:
            with self.subTest(effort=effort):
                v15 = validate.load_local_protocol_manifest("quality_v1_5", effort)
                v16 = validate.load_local_protocol_manifest("quality_v1_6", effort)
                self.assertEqual(v16["harness_sha256"], harness_sha)
                for key in ("version", "protocol", "protocol_id", "harness_sha256"):
                    v16[key] = v15[key]
                for suite, spec in v16["suites"].items():
                    self.assertRegex(spec.pop("question_file_sha256"), r"\A[0-9a-f]{64}\Z")
                gpqa = v16["suites"]["gpqa"]
                self.assertEqual(gpqa["dataset"], "hendrydong/gpqa_diamond_mc")
                self.assertEqual(gpqa["dataset_revision"], "284143babc24a94fbac45d143333b2307e64ff80")
                for key in ("dataset", "dataset_url", "dataset_revision"):
                    gpqa[key] = v15["suites"]["gpqa"][key]
                self.assertEqual(v16, v15)


class TestProtocolCLI(unittest.TestCase):
    def setUp(self):
        td = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(td)
        self.answers = self.root / "private.jsonl"
        self.summary = self.root / "eval.json"
        manifest_path = self.root / "protocol.json"
        manifest = validate.load_local_protocol_manifest("quality_v1_6", "enabled")
        self.argv = [
            "eval_broad.py", "--protocol", str(manifest_path), "--evaldata", td,
            "--out", str(self.summary), "--reasoning-effort", "enabled",
            "--temperature", "1.0", "--top-p", "0.95",
        ]
        rows_and_ids = {
            "gpqa": ({"problem": "Synthetic choice", "solution": r"\boxed{A}"},
                     hashlib.sha256(b"Synthetic choice").hexdigest()[:16]),
            "mmlu_pro": ({"question_id": 1, "question": "Synthetic knowledge", "options": ["x", "y"], "answer": "A"}, "1"),
            "ifeval": ({"key": 2, "prompt": "Synthetic instruction", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}, "2"),
            "livecodebench": ({"question_id": "code1", "question_content": "Synthetic code", "public_test_cases": "[]", "private_test_cases": "[]"}, "code1"),
        }
        for suite, (row, task_id) in rows_and_ids.items():
            raw = (json.dumps(row) + "\n").encode()
            (self.root / f"{suite}_v1_60.jsonl").write_bytes(raw)
            manifest["suites"][suite].update(
                total=1,
                question_file_sha256=hashlib.sha256(raw).hexdigest(),
                task_ids_sha256=hashlib.sha256(json.dumps([task_id]).encode()).hexdigest(),
            )
            self.argv.extend([f"--{suite.replace('_', '-')}", "1"])
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.enterContext(mock.patch.object(eval_broad, "langdetect", object()))
        self.enterContext(mock.patch.object(eval_broad, "nltk", object()))
        self.tokenize = self.enterContext(mock.patch.object(eval_broad, "_nltk_sent_tokenize"))
        self.versions = {"langdetect": "1.0.9", "nltk": "3.9.1"}
        self.enterContext(mock.patch.object(eval_broad, "version", side_effect=self.versions.__getitem__))
        self.stdout = self.enterContext(mock.patch("sys.stdout", new=io.StringIO()))
        self.http = self.enterContext(mock.patch("urllib.request.urlopen"))

    def run_cli(self, *args, with_capture=True):
        capture = ["--raw-answers-out", str(self.answers)] if with_capture else []
        with mock.patch.object(sys, "argv", self.argv + capture + list(args)):
            eval_broad.main()

    def test_one_changed_byte_in_last_question_file_prevents_all_http_requests(self):
        path = self.root / "livecodebench_v1_60.jsonl"
        path.write_bytes(path.read_bytes().replace(b"Synthetic code", b"Synthetic Code"))
        with self.assertRaisesRegex(RuntimeError, r"livecodebench_v1_60\.jsonl: question_file_sha256"):
            self.run_cli()
        self.http.assert_not_called()
        self.assertFalse(self.summary.exists())

    def test_wrong_nltk_version_stops_before_request(self):
        self.versions["nltk"] = "3.10.4"
        with self.assertRaisesRegex(RuntimeError, r"requires nltk==3\.9\.1; found 3\.10\.4"):
            self.run_cli()
        self.http.assert_not_called()

    def test_missing_punkt_tab_stops_before_request(self):
        self.tokenize.side_effect = LookupError("missing test resource")
        with self.assertRaisesRegex(RuntimeError, "requires NLTK's English punkt_tab tokenizer data"):
            self.run_cli()
        self.http.assert_not_called()

    def test_missing_capture_path_stops_before_request(self):
        stderr = io.StringIO()
        with mock.patch("sys.stderr", new=stderr), self.assertRaises(SystemExit) as exc:
            self.run_cli(with_capture=False)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("--protocol requires --raw-answers-out", stderr.getvalue())
        self.http.assert_not_called()

    def test_existing_capture_is_not_overwritten(self):
        self.answers.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            self.run_cli()
        self.assertEqual(self.answers.read_bytes(), b"keep")
        self.http.assert_not_called()

    def fake_replies(self, advance):
        bodies = []
        requests = []

        def urlopen(request, **_):
            i = len(requests)
            requests.append(json.loads(request.data))
            reply = {
                "choices": [{"message": {"content": r"\boxed{A}", "reasoning_content": "private fixture reasoning"},
                             "finish_reason": "length" if i == 2 else "stop"}],
                "timings": {"mode": "tp1-dflash2"},
                "usage": {"prompt_tokens": 10, "completion_tokens": 3, "reasoning_tokens": 5},
            }
            body = json.dumps(reply) + "\n"
            bodies.append(body)
            advance(0.125)
            return io.BytesIO(body.encode())

        self.http.side_effect = urlopen
        return requests, bodies

    def test_capture_is_private_complete_and_outside_solve_clock(self):
        clock = 0.0

        def advance(seconds):
            nonlocal clock
            clock += seconds

        requests, bodies = self.fake_replies(advance)
        open_capture = eval_broad.open_private_answers

        def slow_open(*args):
            file = open_capture(*args)
            write_line = file.write

            def slow_write(data):
                advance(0.5)
                return write_line(data)

            file.write = slow_write
            return file

        with mock.patch.object(eval_broad.time, "monotonic", side_effect=lambda: clock), \
             mock.patch.object(eval_broad, "open_private_answers", side_effect=slow_open):
            self.run_cli("--model", "m")
        self.assertEqual(clock, 2.5)  # Four 125ms replies and four 500ms writes.
        summary_text = self.summary.read_text()
        summary = json.loads(summary_text)
        self.assertEqual(summary["solve_time"]["total_ms"], 500.0)
        self.assertEqual(summary["solve_time"]["by_suite_mean_ms"], dict.fromkeys(eval_broad.SUITES, 125.0))
        self.assertEqual(summary["grader_environment"], {**self.versions, "langdetect_seed": 0, "nltk_tokenizer": "punkt_tab"})
        self.assertEqual(summary["reply_tallies"], {
            "modes": {"tp1-dflash2": 4}, "finish_reasons": {"stop": 3, "length": 1}, "seeded_requests": 4,
        })
        raw = self.answers.read_bytes()
        self.assertEqual(stat.S_IMODE(self.answers.stat().st_mode), 0o600)
        self.assertEqual([json.loads(line) for line in raw.splitlines()], [
            {"index": i, "request": request, "reply": body}
            for i, (request, body) in enumerate(zip(requests, bodies, strict=True))
        ])
        self.assertEqual(summary["raw_answers"], {"count": 4, "sha256": hashlib.sha256(raw).hexdigest()})
        for private in ("Synthetic", "private fixture reasoning", str(self.answers)):
            self.assertNotIn(private, summary_text + self.stdout.getvalue())

    def test_changed_capture_is_not_published(self):
        for change in ("size", "contents", "identity"):
            with self.subTest(change=change):
                self.answers = self.root / f"{change}.jsonl"
                self.fake_replies(lambda _: None)

                def alter_file(*_):
                    raw = self.answers.read_bytes()
                    if change == "size":
                        self.answers.write_bytes(raw[:-1])
                    elif change == "contents":
                        self.answers.write_bytes(b" " + raw[1:])
                    else:
                        self.answers.rename(self.root / "original.jsonl")
                        self.answers.write_bytes(raw)
                        self.answers.chmod(0o600)
                    return False

                with mock.patch.object(eval_broad, "check_livecodebench", side_effect=alter_file), \
                     self.assertRaisesRegex(RuntimeError, "Private raw answers changed before summary"):
                    self.run_cli("--model", "m")
                self.assertFalse(self.summary.exists())

    def test_capture_write_failure_aborts_without_summary(self):
        self.fake_replies(lambda _: None)
        open_capture = eval_broad.open_private_answers

        def full_disk(*args):
            file = open_capture(*args)
            file.write = mock.Mock(side_effect=OSError("test disk full"))
            return file

        with mock.patch.object(eval_broad, "open_private_answers", side_effect=full_disk), \
             self.assertRaisesRegex(OSError, "test disk full"):
            self.run_cli("--model", "m")
        self.assertEqual(self.http.call_count, 1)
        self.assertFalse(self.summary.exists())
        self.assertNotIn("SUMMARY_JSON:", self.stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
