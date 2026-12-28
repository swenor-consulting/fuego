"""Loopback HTTP/SSE acceptance probe, called by the protocol conformance test."""

import json
import re
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import ds1214_head_to_head as head
import muse_context_sweep as context
import validate
from stage3 import summarize_arm

REVISION = "a" * 40


def probe_sampled_speed(test, tmp):
    for profile, model, mode, topology, effort in (
        ("muse1", "muse-glimmer-1.5-30b-nvfp4", "tp1-dflash2", "local", "medium"),
        ("deep4-switch", "deepseek-v4.1-flash", "ds1214-tp4-switch-dspark", "switch", "enabled"),
    ):
        with test.subTest(profile=profile):
            _probe_profile(test, tmp, profile, model, mode, topology, effort)


def _probe_profile(test, tmp, profile, model, mode, topology, effort):
    requests = []
    seen_text = {}
    cap = 4096

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            assert self.path == "/v1/models"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": model, "max_model_len": 69632,
                                              "supported_reasoning_efforts": ["none", effort]}]}).encode())

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            seed = body.get("seed")
            prompt = body["messages"][0]["content"]
            target = re.match(r"(?:\[CAL_(\d+)_|\[FRESH_TRIAL_.*?_(\d+)_R|(\d+) \[COLD_RUN)", prompt)
            pt = int(next(i for i in target.groups() if i)) if target else 100
            if len(body["messages"]) == 3:
                pt += 140
            cached = 0
            budget = body["max_tokens"] + body.get("max_reasoning_tokens", 0)
            ct = min(body["max_tokens"], 100) if seed is None else 100 + seed % 10
            rt = 0 if seed is None else 25
            finish = "stop"
            if seed in (101, 301, 1101, 1201, 14000, 14001, 14002, 14003):
                ct, rt, finish = 0, budget, "length"
            elif seed in (201, 1111):
                ct, rt, finish = 1, budget - 1, "length"
            elif seed == 1202:
                # Muse can count a generated control token outside visible/reasoning usage.
                ct, rt = 41, budget - 41 - (effort == "medium")
            generated = budget if seed == 1202 else ct + rt
            visible = f"synthetic visible {seed}" if ct else ""
            if seed is not None:
                seen_text[seed] = visible
            hdr = {"id": "stage3-probe", "object": "chat.completion.chunk", "model": model}

            def event(delta, reason, **fields):
                obj = {**hdr, "choices": [{"index": 0, "delta": delta, "finish_reason": reason}], **fields}
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if rt:
                event({"reasoning_content": "synthetic private thought"}, None)
            if ct:
                event({"content": visible}, None)
            time.sleep(0.003)  # Keep a measurable visible-writing interval on the real HTTP clock.
            event({}, finish, usage={"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct + rt,
                  "prompt_tokens_details": {"cached_tokens": cached}, "completion_tokens_details": {"reasoning_tokens": rt}},
                  timings={"mode": mode, "prompt_tokens": pt, "completion_tokens": generated, "cached_prefix_tokens": cached,
                           "prefill_ms": 0.01, "decode_ms": 10.0, "tok_per_sec": 100.0, "rounds": 1, "avg_tok_per_round": 2.0,
                           "draft_ms_avg": 1.0, "verify_ms_avg": 1.0, "saguaro_hits": 0, "saguaro_misses": 0})
            self.wfile.write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        h2h, sweep = tmp / "speed.json", tmp / "context.json"
        common = ["--url", url, "--topology", topology, "--reasoning-effort", effort,
                  "--max-reasoning-tokens", str(cap), "--engine-revision", REVISION]
        with patch.object(sys, "argv", ["head", *common, "--label", profile, "--concurrency", "1,4", "--out", str(h2h)]):
            head.main()
        with patch.object(sys, "argv", ["context", *common, "--setup", profile, "--out", str(sweep)]):
            context.main()
    finally:
        server.shutdown()
        thread.join()
        server.server_close()

    measured = [body for body in requests if body["reasoning_effort"] != "none"]
    expected_seeds = [101, 102, 103, 104, 105, 201, 202, 203, 204, 301, 302, 11000, 14000, 14001, 14002, 14003,
                      1001, 1002, 1003, 1011, 1012, 1013, 1101, 1102, 1103, 1111, 1112, 1113, 1201, 1202, 1203, 1211, 1212, 1213]
    test.assertEqual(Counter(body["seed"] for body in measured), Counter(expected_seeds))
    for body in requests:
        if body["reasoning_effort"] == "none":
            test.assertEqual(body["temperature"], 0.0)
            test.assertFalse({"seed", "top_p", "max_reasoning_tokens"} & body.keys())
        else:
            test.assertEqual((body["temperature"], body["top_p"], body["max_reasoning_tokens"]), (1.0, 0.95, cap))
    by_seed = {body["seed"]: body for body in measured}
    for fresh, follow in ((301, 302), (1101, 1111), (1202, 1212)):
        test.assertEqual(by_seed[follow]["messages"][1], {"role": "assistant", "content": seen_text[fresh]})

    speed = json.loads(h2h.read_text())
    speed["context_sweep"] = json.loads(sweep.read_text())
    combined = json.dumps(speed)
    test.assertNotIn("synthetic visible", combined)
    test.assertNotIn("synthetic private thought", combined)
    h2h.write_text(combined)
    test.assertIsNone(speed["avg_decode_tps"])
    test.assertIsNone(speed["prefix_cache"]["speedup_x"])
    test.assertIsNone(speed["prefill"]["512"]["decode_tps"])
    test.assertGreater(speed["prefill"]["512"]["ttft_ms"], 0)
    test.assertEqual(speed["concurrency"]["4"]["agg_tps"], 0)

    sizes = speed["context_sweep"]["sizes"]
    for size, ncuts in (("1024", 0), ("8192", 1), ("32768", 2)):
        arm = sizes[size]["fresh"]
        summary = summarize_arm(arm)
        test.assertEqual(summary["cut_count"], ncuts)
        rates = sorted((1000 * row["completion_tokens"] / row["total_ms"] for row in arm if not row["cut"]), reverse=True)
        test.assertEqual(summary["effective_tps"], rates[1] if ncuts < 2 else None)
    no_text, partial, _ = sizes["32768"]["fresh"]
    test.assertEqual((no_text["ttft_ms"], no_text["decode_tps"]), (None, None))
    test.assertGreater(no_text["total_ms"], 0)
    test.assertEqual(partial["finish_reason"], "stop")
    test.assertTrue(partial["cut"])
    test.assertGreater(partial["ttft_ms"], 0)
    test.assertGreater(partial["decode_tps"], 0)

    summary = {
        "source": {"artifact": h2h.name, "revision": REVISION},
        "decode": {k: v["decode_tps"] for k, v in speed["workloads"].items()},
        "prefill": {k: {"tokens": v["prompt_tokens"], "tps": v["prefill_tps"]} for k, v in speed["prefill"].items()},
        "concurrency": {k: {"aggregate": v["agg_tps"], "ttft_ms": v["avg_ttft_ms"]} for k, v in speed["concurrency"].items()},
        "prefix_ms": speed["prefix_cache"]["turn2_ttft_ms"], "prefix_gain": speed["prefix_cache"]["speedup_x"],
    }
    validate.check_sampled_speed_schema(speed, effort, "loopback")
    with patch.object(validate, "ROOT", tmp):
        validate.check_speed_run(summary, speed, profile, effort, REVISION, "loopback")
