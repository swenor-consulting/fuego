"""Synthetic DeepSeek replies for the live contract CLI; no server or GPU required."""
from contextlib import redirect_stderr, redirect_stdout
import io
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench import test_engine_contract as contract


MODEL = "deepseek-v4.1-flash"
CHUNK = 320
HEALTH = {"status": "ok", "model": MODEL, "max_model_len": 4096}


class MixedStopContentTest(unittest.TestCase):
    def test_batch_format_is_independent_of_greedy_solo_prefix(self):
        runs = {"speculative": {"content": "391\nmore"}, "plain": {"content": "391\nmore"}}
        slots = [{"content": "\n391 more"}] * 4
        self.assertTrue(contract.valid_mixed_stop_content(runs, slots, {"content": "\n391 \n"}, "391"))
        self.assertFalse(contract.valid_mixed_stop_content(runs, slots, {"content": "3912"}, "391"))
        self.assertFalse(contract.valid_mixed_stop_content(runs, [*slots[:3], {"content": " "}],
                                                           {"content": "391"}, "391"))
        wrong_solo = runs | {"plain": {"content": "392"}}
        self.assertFalse(contract.valid_mixed_stop_content(wrong_solo, slots, {"content": "391"}, "391"))

    def test_budget_counts_generated_tokens_and_requires_a_natural_stop(self):
        def reply(generated, finish="length", *, visible=None):
            return {"timings": {"completion_tokens": generated},
                    "usage": {"completion_tokens": generated if visible is None else visible},
                    "finish_reason": finish, "saw_done": True}

        runs = {arm: reply(48) for arm in ("speculative", "plain", "sampled")}
        slots = [reply(n) for n in range(48, 52)]
        natural = reply(51, "stop", visible=50)
        buffered = {"choices": [{"finish_reason": "length"}], "timings": {"completion_tokens": 48},
                    "usage": {"completion_tokens": 48}}
        self.assertTrue(contract.valid_mixed_stop_budget(runs, slots, natural, buffered, 48))
        self.assertFalse(contract.valid_mixed_stop_budget(runs, slots, reply(52, "stop"), buffered, 48))
        for bad in (reply(47, visible=48), reply(48.0, visible=48), reply(48, visible=47)):
            self.assertFalse(contract.valid_mixed_stop_budget(runs | {"plain": bad}, slots, natural, buffered, 48))
        self.assertFalse(contract.valid_mixed_stop_budget(runs, [reply(48, visible=47), *slots[1:]], natural,
                                                         buffered, 48))
        self.assertFalse(contract.valid_mixed_stop_budget(
            runs, slots, natural, buffered | {"usage": {"completion_tokens": 47}}, 48))


class DeepSeekContractTest(unittest.TestCase):
    def run_cli(self, reply, *args):
        output = io.StringIO()
        argv = ["test_engine_contract.py", "--url", "http://unused", *args]
        with (
            patch.object(sys, "argv", argv),
            patch.object(contract, "http_json", new=reply),
            patch.object(contract, "time", SimpleNamespace(monotonic=lambda: 0.0)),
            redirect_stdout(output),
            redirect_stderr(output),
            self.assertRaises(SystemExit) as exited,
        ):
            contract.main()
        return exited.exception.code, output.getvalue()

    def test_engram_requires_an_explicit_matching_boolean(self):
        for no_engram, fields, accepted in (
            (False, {}, False),
            (False, {"engram": False}, False),
            (False, {"engram": 1}, False),
            (False, {"engram": "true"}, False),
            (False, {"engram": True}, True),
            (True, {}, False),
            (True, {"engram": True}, False),
            (True, {"engram": 0}, False),
            (True, {"engram": False}, True),
        ):
            with self.subTest(no_engram=no_engram, health=fields):
                def reply(url, path, body=None, *, timeout=None):
                    if path == "/health":
                        return 200, HEALTH | fields
                    if path == "/v1/models":
                        return 200, {"data": [{"id": MODEL, "supported_reasoning_efforts": ["none"], "engram": not no_engram}]}
                    if path == "/v1/chat/completions":
                        raise SystemExit("inference reached")
                    self.fail(f"unexpected request: {path}")

                args = ["--no-engram"] if no_engram else []
                code, output = self.run_cli(reply, *args)
                self.assertEqual(code, "inference reached" if accepted else 1, output)
                self.assertIn(f"{'PASS' if accepted else 'FAIL'}: deepseek_engram", output)

    def test_full_suite_requires_matching_engram_state_in_models(self):
        for fields, detail in [({}, "'missing'"), ({"engram": False}, "False")]:
            with self.subTest(model=fields):
                def reply(url, path, body=None, *, timeout=None):
                    if path == "/health":
                        return 200, HEALTH | {"engram": True}
                    if path == "/v1/models":
                        return 200, {"data": [{"id": MODEL, "supported_reasoning_efforts": ["none"]} | fields]}
                    self.fail(f"unexpected request: {path}")

                code, output = self.run_cli(reply)
                self.assertEqual(code, 1, output)
                self.assertIn(f"/v1/models={detail}", output)

    def window_reply(self, health, tail_delta):
        prime_salt, prime_tokens = None, 0

        def reply(url, path, body=None, *, timeout=None):
            nonlocal prime_salt, prime_tokens
            if path == "/health":
                return 200, health
            if path == "/tokenize":
                return 200, {"tokens": [7]}
            self.assertEqual(path, "/v1/completions")
            tokens = len(body["prompt"])
            count = body["max_tokens"]
            cached = prime_tokens if body.get("cache_salt") == prime_salt else 0
            if body.get("echo"):
                scores = [-2.0] * (CHUNK + 1) + [-2.0 + tail_delta] * (tokens - CHUNK - 1)
                choice = {"logprobs": {"token_logprobs": scores}}
            else:
                if count == 1:
                    prime_salt, prime_tokens = body["cache_salt"], tokens
                choice = {"text": "synthetic completion"}
            return 200, {
                "choices": [choice],
                "usage": {
                    "prompt_tokens": tokens,
                    "completion_tokens": count,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
                "timings": {"cached_prefix_tokens": cached},
            }

        return reply

    def test_chunk_boundary_rejects_drift_in_both_directions(self):
        health = HEALTH | {"prefill_chunk_tokens": CHUNK, "engram": True}
        for tail_delta, exit_status in ((-0.125, 1), (0.125, 1), (-0.015625, 0), (0.015625, 0)):
            with self.subTest(tail_delta=tail_delta):
                code, output = self.run_cli(self.window_reply(health, tail_delta), "--deepseek-window-only")
                self.assertEqual(code, exit_status, output)
                self.assertIn(f"{'FAIL' if exit_status else 'PASS'}: deepseek_chunk_boundary_logprobs", output)

    def test_baseline_override_allows_only_window_replay_without_engram_metadata(self):
        reply = self.window_reply(HEALTH, 0.0)
        baseline_args = ["--deepseek-baseline-chunk", str(CHUNK)]
        code, output = self.run_cli(reply, "--deepseek-window-only", *baseline_args)
        self.assertEqual(code, 0, output)
        self.assertIn("PASS: deepseek_chunk_boundary_logprobs", output)

        code, output = self.run_cli(reply, "--deepseek-window-only")
        self.assertEqual(code, 1, output)
        self.assertIn("FAIL: deepseek_engram", output)

        code, output = self.run_cli(reply, *baseline_args)
        self.assertEqual(code, 2, output)
        self.assertIn("requires --deepseek-window-only", output)
