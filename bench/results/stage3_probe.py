"""Loopback HTTP/SSE acceptance probe, called by the protocol conformance test."""

import json
import re
import sys
import threading
import time
from collections import Counter
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from unittest.mock import patch

import ds1214_head_to_head as head
import muse_context_sweep as context
import stage3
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
    cap = 4096 if effort == "medium" else 16384
    use_wait = profile == "muse1"
    wall = 1_795_000 if use_wait else 1_200_000
    wait_ms = 0
    holds_after = []
    overrun_seed = None
    warm_seed = None
    cache_behavior = "honor"
    previous_probe = None
    eviction_after = None
    probes_seen = 0
    avoid = "30:00-30:10"
    hour = 3_600_000

    def advance_clock(seconds):
        nonlocal wall, wait_ms
        elapsed = round(seconds * 1000)
        wall += elapsed
        wait_ms += elapsed
        holds_after.append(next((row["seed"] for row in reversed(requests) if "seed" in row), None))

    before = stage3.StageClock.before

    def place_pair_at_last_start(clock, unit):
        nonlocal wall
        if use_wait and unit in ("prefix", "context-1024-r1"):
            last_start = wall // hour * hour + 1_784_999
            wall = last_start if last_start >= wall else last_start + hour
        before(clock, unit)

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
            nonlocal wall, previous_probe, probes_seen
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            seed = body.get("seed")
            if use_wait and seed in (301, 1001):
                wall += 2_000  # The next unit would wait, but the paired turn must start now.
            if seed is not None and seed == overrun_seed:
                wall += 8_001  # This request is short enough alone but touches the five-second guard.
            prompt = body["messages"][0]["content"]
            line_end = prompt.find("\n")
            tag = prompt if line_end == -1 else prompt[:line_end]
            fresh_prefix = "[FRESH_TRIAL_" if seed is not None else f"[FRESH_TRIAL_{profile}_"
            if tag.startswith("[CAL_"):
                pt = int(tag.removeprefix("[CAL_").split("_", 1)[0].removesuffix("]"))
            elif tag.startswith(fresh_prefix):
                pt = int(tag.removeprefix(fresh_prefix).split("_", 1)[0])
            elif " [COLD_RUN_" in tag:
                pt = int(tag.partition(" ")[0])
            else:
                pt = 100
            if len(body["messages"]) == 3:
                pt += 140
            cached = 0
            if body.get("ignore_eos") and "cache_salt" in body:
                pt = 256
                key = (prompt, body["cache_salt"] if cache_behavior in ("honor", "full_hit") else None)
                if cache_behavior != "disabled" and previous_probe == key:
                    cached = pt if cache_behavior == "full_hit" else 120
                # A foreign request evicts the salt-ignoring server's snapshot after the A hit.
                previous_probe = None if cache_behavior == "interrupted" and cached else key
                probes_seen += 1
                if eviction_after == probes_seen:
                    previous_probe = None
            elif cache_behavior == "interrupted" and seed in (101, 1001):
                cached = 70
            elif use_wait and seed is not None and seed == warm_seed:
                cached = 68
            budget = body["max_tokens"] + body.get("max_reasoning_tokens", 0)
            ct = body["max_tokens"] if seed is None else 100 + seed % 10
            rt = 0 if seed is None else 25
            finish = "stop"
            if (seed == 101 and use_wait) or seed in (301, 1101, 1201, 14000, 14001, 14002, 14003):
                ct, rt, finish = 0, budget, "length"
            elif seed in (201, 1111):
                ct, rt, finish = 1, budget - 1, "length"
            elif seed == 1202:
                # Muse can count a generated control token outside visible/reasoning usage.
                ct, rt = 41, budget - 41 - (effort == "medium")
            elif seed in (102, 1001, 1102, 1212):
                ct = 79
            elif seed in (103, 1002):
                ct = 80
            elif seed == 1211:
                ct = 0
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
        h2h, sweep = tmp / "speed.json", tmp / "context-raw.json"
        off_sweep = tmp / "context-off.json"
        common = ["--url", url, "--topology", topology, "--reasoning-effort", effort,
                  "--max-reasoning-tokens", str(cap), "--engine-revision", REVISION]
        schedule = ["--avoid", avoid, "--longest-unit-s", "10"]
        log = StringIO()
        head_args = ["head", *common, "--label", profile, "--concurrency", "1,4"]
        context_args = ["context", *common, "--setup", profile]

        def invoke(main, args, out, clock_args=schedule):
            with patch.object(sys, "argv", [*args, *clock_args, "--out", str(out)]):
                main()

        def assert_repeatable():
            nonlocal wall
            at = len(requests)
            # Shift both clocks by one hour without changing the dashboard schedule.
            wall = initial_wall + hour
            with patch.object(time, "time", lambda: wall / 1000):
                invoke(head.main, head_args, tmp / "repeat-speed.json")
                invoke(context.main, context_args, tmp / "repeat-context.json")
            original, repeated = requests[:at], requests[at:]
            del requests[at:]
            first = {row["seed"]: row for row in original if "seed" in row}
            second = {row["seed"]: row for row in repeated if "seed" in row}
            test.assertEqual(first.keys(), second.keys())
            changed = sorted(seed for seed in first if first[seed]["messages"] != second[seed]["messages"])
            test.assertEqual(changed, [], "same seeds carried different message bytes across clocks")
            test.assertEqual(
                [{k: v for k, v in first[seed].items() if k != "cache_salt"} for seed in sorted(first)],
                [{k: v for k, v in second[seed].items() if k != "cache_salt"} for seed in sorted(second)],
            )
            pairs = [(301, 302), *((seed, seed + 10) for seed in
                                   (1001, 1002, 1003, 1101, 1102, 1103, 1201, 1202, 1203))]
            maintenance_salts = []
            for rows, by_seed in ((original, first), (repeated, second)):
                unmeasured = [row for row in rows if "seed" not in row]
                probes = [row for row in unmeasured if row.get("ignore_eos")]
                maintenance = [row for row in unmeasured if not row.get("ignore_eos")]
                test.assertEqual(len(probes), 18)
                test.assertEqual(len(maintenance), 14)  # Two warmups, three calibrations, nine resets.
                for i, row in enumerate(unmeasured):
                    if row["messages"][0]["content"].startswith(("Say hello", "Say ready")):
                        test.assertTrue(all(preflight.get("ignore_eos") for preflight in unmeasured[i - 9:i]))
                        test.assertGreaterEqual(i, 9)
                test.assertTrue(all("cache_salt" in row for row in maintenance), "unsalted maintenance")
                extra_salts = {row["cache_salt"] for row in maintenance}
                test.assertEqual(len(extra_salts), len(maintenance))
                maintenance_salts.append(extra_salts)
                probe_salts = [row["cache_salt"] for row in probes]
                test.assertEqual(len(set(probe_salts)), 12)
                for start in range(0, len(probes), 9):
                    trial_prompts = set()
                    for i in range(start, start + 9, 3):
                        a, again, b = probe_salts[i:i + 3]
                        test.assertEqual(a, again)
                        test.assertNotEqual(a, b)
                        prompt, repeat, other = (row["messages"][0]["content"] for row in probes[i:i + 3])
                        test.assertEqual(prompt, repeat)
                        test.assertEqual(prompt, other)
                        trial_prompts.add(prompt)
                    test.assertEqual(len(trial_prompts), 3)
                salts = {row["cache_salt"] for row in by_seed.values()}
                test.assertTrue(salts.isdisjoint(probe_salts))
                test.assertTrue(extra_salts.isdisjoint(salts.union(probe_salts)))
                test.assertEqual(len(salts), len(by_seed) - len(pairs))
                for fresh, follow in pairs:
                    test.assertEqual(by_seed[fresh]["cache_salt"], by_seed[follow]["cache_salt"])
            test.assertTrue({row["cache_salt"] for row in first.values()}.isdisjoint(
                row["cache_salt"] for row in second.values()))

            test.assertTrue(maintenance_salts[0].isdisjoint(maintenance_salts[1]))

            def calibration(rows):
                return [r["messages"] for r in rows if r["messages"][0]["content"].startswith("[CAL_")]

            test.assertEqual(calibration(original), calibration(repeated))

        with (redirect_stdout(log), patch.object(stage3, "sleep", advance_clock),
              patch.object(stage3, "monotonic", lambda: wait_ms / 1000),
              patch.object(stage3, "utc_ms", lambda: wall),
              patch.object(stage3.StageClock, "before", place_pair_at_last_start)):
            initial_wall = wall
            with patch.object(time, "time", lambda: wall / 1000):
                invoke(head.main, head_args, h2h)
                invoke(context.main, context_args, sweep)
            if use_wait:
                test.assertEqual(holds_after, [None, 302, 1011])
            with test.subTest(case="salt isolation for unmeasured requests"):
                assert_repeatable()
            if use_wait:
                with test.subTest(case="distinct concurrency salts despite equal seeds"):
                    at = len(requests)
                    args = [*head_args[:-1], "1001,1002"]
                    with patch.object(head.concurrent.futures, "ThreadPoolExecutor") as executor:
                        executor.return_value.__enter__.return_value.map.side_effect = (
                            lambda run_one, slots: [run_one(1000 if len(slots) == 1001 else 0)]
                        )
                        invoke(head.main, args, tmp / "collision-speed.json")
                    rows = [row for row in requests[at:] if row.get("seed") == 1012000]
                    del requests[at:]
                    test.assertEqual(len(rows), 2)
                    test.assertNotEqual(rows[0]["cache_salt"], rows[1]["cache_salt"])
            for cache_behavior in ("ignore", "disabled", "full_hit"):
                for main, args in ((head.main, head_args), (context.main, context_args)):
                    previous_probe = None
                    at = len(requests)
                    out = tmp / f"refused-{main.__module__}.json"
                    counts = (r"first=0, same-salt=256, different-salt=0" if cache_behavior == "full_hit"
                              else r"same-salt.*different-salt")
                    with test.assertRaisesRegex(RuntimeError, rf"cache_salt.*{counts}"):
                        invoke(main, args, out)
                    test.assertFalse(out.exists())
                    test.assertFalse(any("seed" in row for row in requests[at:]))
                    del requests[at:]
            cache_behavior = "ignore"
            for position in range(10):
                for main, args in ((head.main, head_args), (context.main, context_args)):
                    with test.subTest(case="one foreign eviction", after=position, runner=main.__module__):
                        eviction_after, probes_seen, previous_probe = position, 0, None
                        at = len(requests)
                        out = tmp / f"one-eviction-{main.__module__}.json"
                        try:
                            with test.assertRaisesRegex(RuntimeError, r"cache_salt preflight failed"):
                                invoke(main, args, out)
                            test.assertFalse(out.exists())
                            test.assertFalse(any("seed" in row for row in requests[at:]))
                        finally:
                            del requests[at:]
                            out.unlink(missing_ok=True)
            eviction_after = None
            cache_behavior = "interrupted"
            for main, args, seed in ((head.main, head_args, 101), (context.main, context_args, 1001)):
                with test.subTest(case="false-positive preflight", seed=seed):
                    previous_probe = None
                    at = len(requests)
                    out = tmp / f"interrupted-{seed}.json"
                    with test.assertRaisesRegex(RuntimeError, rf"cold trial seed={seed}: .*cached_prefix_tokens=70"):
                        invoke(main, args, out)
                    test.assertFalse(out.exists())
                    test.assertEqual([body["seed"] for body in requests[at:] if "seed" in body], [seed])
                    del requests[at:]
            cache_behavior = "honor"
            if use_wait:
                for main, args, seed in (
                    (head.main, head_args, 102), (head.main, head_args, 202), (head.main, head_args, 301),
                    (context.main, context_args, 1002), (head.main, head_args, 14000),
                ):
                    with test.subTest(case="68 warm runner tokens", seed=seed):
                        at = len(requests)
                        out = tmp / f"warm-{seed}.json"
                        warm_seed = seed
                        try:
                            with test.assertRaisesRegex(RuntimeError, rf"cold trial seed={seed}: .*cached_prefix_tokens=68"):
                                invoke(main, args, out)
                            test.assertFalse(out.exists())
                        finally:
                            warm_seed = None
                            del requests[at:]
            with test.subTest(case="duplicate concurrency levels"):
                at = len(requests)
                out = tmp / "duplicate-concurrency.json"
                try:
                    with test.assertRaisesRegex(ValueError, "distinct --concurrency levels"):
                        invoke(head.main, [*head_args, "--concurrency", "1,01,4"], out)
                    test.assertEqual(len(requests), at)
                    test.assertFalse(out.exists())
                finally:
                    del requests[at:]
            if use_wait:
                for main, args, seed in ((head.main, head_args, 302), (context.main, context_args, 1011)):
                    at = len(requests)
                    out = tmp / f"void-{seed}.json"
                    overrun_seed = seed
                    with test.assertRaises(SystemExit) as exc:
                        invoke(main, args, out)
                    test.assertEqual(exc.exception.code, 3)
                    packet = json.loads(out.read_text())
                    test.assertEqual(packet["void"]["seed"], seed)
                    test.assertEqual(packet["void"]["end_utc_ms"] % hour, 1_795_000)
                    test.assertIn("touched an avoid window", packet["void"]["reason"])
                    counted = [body["seed"] for body in requests[at:] if "seed" in body]
                    test.assertEqual(counted[-2:], [301 if seed == 302 else 1001, seed])
                    test.assertEqual(set(packet["void"]["request_intervals_utc_ms"]), set(map(str, counted)))
                    del requests[at:]
                at = len(requests)
                for main, args, schedule_args in (
                    (head.main, head_args, ["--avoid", "00:00-59:40", "--longest-unit-s", "10"]),
                    (context.main, context_args, []),
                ):
                    with test.assertRaises(SystemExit) as exc:
                        invoke(main, args, tmp / "refused.json", schedule_args)
                    test.assertEqual(exc.exception.code, 2)
                test.assertEqual(len(requests), at)  # Reject bad schedules before any HTTP request.
            else:
                invoke(context.main,
                       ["context", "--url", url, "--setup", profile, "--topology", topology,
                        "--reasoning-effort", "none", "--engine-revision", REVISION],
                       off_sweep, [])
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
    for fresh, follow in ((301, 302), (1001, 1011), (1101, 1111), (1102, 1112), (1202, 1212)):
        test.assertEqual(by_seed[follow]["messages"][1], {"role": "assistant", "content": seen_text[fresh]})

    speed = json.loads(h2h.read_text())
    speed["context_sweep"] = json.loads(sweep.read_text())
    marks = re.findall(r"^\[stage3 hold unit=(\S+)] (start|end)_utc_ms=\d+", log.getvalue(), re.MULTILINE)
    units = ["code_python", "concurrency-1", "context-1024-r2"] if use_wait else []
    test.assertEqual(marks[: len(units) * 2], [(unit, phase) for unit in units for phase in ("start", "end")])
    test.assertEqual(speed["held_seconds"], 48.003 if use_wait else 0.0)
    test.assertEqual(speed["context_sweep"]["held_seconds"], 28.002 if use_wait else 0.0)
    combined = json.dumps(speed)
    test.assertNotIn("synthetic visible", combined)
    test.assertNotIn("synthetic private thought", combined)
    test.assertNotIn('"cache_salt":', combined)
    for artifact in (speed, speed["context_sweep"]):
        test.assertEqual(artifact["cache_salt_check"],
                         {"rounds": [{"prompt_tokens": 256, "first": 0, "same_salt": 120, "different_salt": 0}] * 3})
    test.assertEqual(speed["concurrency"]["4"]["trials"][0]["cached_prefix_tokens"], 0)
    h2h.write_text(combined)
    test.assertEqual(speed["short_answer_count"], 1)
    test.assertIsNone(speed["avg_decode_tps"])
    test.assertIn("1/5 short answers", log.getvalue())
    test.assertIsNone(speed["prefix_cache"]["speedup_x"])
    test.assertEqual(speed["prefix_cache"]["turn1_cached_tokens"], 0)
    test.assertIsNone(speed["prefill"]["512"]["decode_tps"])
    test.assertGreater(speed["prefill"]["512"]["ttft_ms"], 0)
    test.assertEqual(speed["concurrency"]["4"]["agg_tps"], 0)

    test.assertEqual(speed["context_sweep"]["short_answer_count"], 4)
    sizes = speed["context_sweep"]["sizes"]
    short, boundary, complete = sizes["1024"]["fresh"]
    test.assertEqual((short["completion_tokens"], short["finish_reason"], short["cut"]), (79, "stop", False))
    test.assertEqual((boundary["completion_tokens"], boundary["finish_reason"], boundary["cut"]), (80, "stop", False))
    for size, kind, ncuts, nshort in (("1024", "fresh", 0, 1), ("8192", "fresh", 1, 1),
                                       ("32768", "fresh", 2, 0), ("32768", "followup", 0, 2)):
        stats = summarize_arm(sizes[size][kind])
        test.assertEqual((stats["cut_count"], stats["short_answer_count"]), (ncuts, nshort))
        if (size, kind) == ("1024", "fresh"):
            rates = [1000 * row["completion_tokens"] / row["total_ms"] for row in (boundary, complete)]
            test.assertEqual(stats["effective_tps"], min(rates))
            test.assertEqual(stats["decode_tps"], min(boundary["decode_tps"], complete["decode_tps"]))
            test.assertEqual(stats["ttft_ms"], max(boundary["ttft_ms"], complete["ttft_ms"]))
        else:
            test.assertEqual((stats["effective_tps"], stats["decode_tps"], stats["ttft_ms"]), (None, None, None))
        test.assertRegex(log.getvalue(), rf"ctx={size} {kind}\] median effective rate: .+ "
                                         rf"\({ncuts}/3 cut, {nshort}/3 short answers\)")
    zero = sizes["32768"]["followup"][0]
    test.assertEqual((zero["completion_tokens"], zero["finish_reason"], zero["cut"]), (0, "stop", False))
    test.assertEqual((zero["ttft_ms"], zero["decode_tps"]), (None, None))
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
        def validate_run():
            validate.check_speed_run(summary, speed, profile, effort, REVISION, "loopback")

        validate_run()
        if use_wait:
            prefill = speed["prefill"]["1024"]
            # Keep the prefill rate internally consistent so only the cold requirement can fail.
            original_rate = prefill["prefill_tps"]
            for row, key, location in (
                (speed["workloads"]["chat_tech"]["timings"], "cached_prefix_tokens", r"workloads\.chat_tech"),
                (prefill, "cached_prefix_tokens", r"prefill\.1024"),
                (speed["prefix_cache"], "turn1_cached_tokens", r"prefix_cache"),
                (sizes["1024"]["fresh"][0], "cached_prefix_tokens", r"fresh\[0\]"),
                (speed["concurrency"]["4"]["trials"][0], "cached_prefix_tokens", r"concurrency\.4\.trials\[0\]"),
            ):
                with test.subTest(case="68 warm registry tokens", location=location):
                    row[key] = 68
                    if row is prefill:
                        prefill["prefill_tps"] = (prefill["prompt_tokens"] - 68) * 1000 / prefill["prefill_ms"]
                    try:
                        with test.assertRaisesRegex(ValueError, location + r".*cached.*0"):
                            validate_run()
                    finally:
                        row[key] = 0
                        if row is prefill:
                            prefill["prefill_tps"] = original_rate
        for artifact, required in ((speed, 1), (speed["context_sweep"], 4)):
            with test.subTest(stage_count=required):
                artifact.pop("short_answer_count")
                with test.assertRaisesRegex(ValueError, rf"short_answer_count: must be {required}, got 0"):
                    validate_run()
                artifact["short_answer_count"] = required + 1
                with test.assertRaisesRegex(ValueError, rf"short_answer_count: must be {required}, got {required + 1}"):
                    validate_run()
                artifact["short_answer_count"] = required

    if not use_wait:
        off = json.loads(off_sweep.read_text())
        validate.check_context_sweep(off, "greedy", is_ready=True, expected_effort="none", profile_key=profile)
        test.assertNotIn("short_answer_count", off)
        off["sizes"]["1024"]["fresh"][0]["completion_tokens"] = 79
        with test.assertRaisesRegex(ValueError, "completion_tokens must be 256"):
            validate.check_context_sweep(off, "greedy", is_ready=True, expected_effort="none", profile_key=profile)
