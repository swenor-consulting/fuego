#!/usr/bin/env python3
"""Tests for scripts/ci_gate.py and the ci_spark.sh run around it. No GPU, no cargo, no network."""
import ast
import hashlib
import http.client
import io
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ci_gate  # noqa: E402
import spark_parity  # noqa: E402
import spark_speed  # noqa: E402

PASSED = {g: ("passed", "") for g in ci_gate.HOST_GATES + ci_gate.LIVE_GATES}
BOTH = ["muse", "deepseek"]
GIT_ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
GIT_ENV.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
for role in ("AUTHOR", "COMMITTER"):
    GIT_ENV.update({f"GIT_{role}_NAME": "t", f"GIT_{role}_EMAIL": "t@example.invalid"})


def muse_wire_stream(kind):
    return (ROOT / "scripts" / "fixtures" / f"muse_{kind}.sse").read_bytes()


def muse_wire_events(kind):
    return [json.loads(event.removeprefix(b"data: ")) for event in muse_wire_stream(kind).split(b"\n\n")[:3]]


def sse_events(*events):
    return b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events) + b"data: [DONE]\n\n"


class TestPolicyInputs(unittest.TestCase):
    def setUp(self):
        self.shell = (ROOT / "scripts/ci_spark.sh").read_text(encoding="utf-8")
        registry = re.search(r"^if ([^\n]+(?:\n +&& [^\n]+)*); then\n    record registry passed ", self.shell, re.M)
        self.assertIsNotNone(registry, "can't find the registry check in ci_spark.sh")
        self.registry = registry

    def test_registry_commands_also_run_in_host_ci(self):
        commands = re.split(r" \\\n +&& ", self.registry[1])
        workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        ci = re.search(r"^      - name: Validate registries and test the Spark gate\n"
                       r"        run: \|\n((?: {10}\S[^\n]*\n)+)", workflow, re.M)
        self.assertIsNotNone(ci, "can't find the registry check in the CI workflow")
        # The CUDA workspace test is hardware-only; its inputs are classified by Cargo reach.
        self.assertEqual([line.removeprefix(" " * 10) for line in ci[1].splitlines()][:len(commands)], commands)

    def test_live_programs_and_imports_require_all_profiles(self):
        start, end = self.registry.span(1)
        shell = self.shell[:start] + self.shell[end:]
        pending = set()
        for target in re.findall(r'\bpython3[ \t]+(?:-[IEB][ \t]+)*(?:-m[ \t]+unittest[ \t]+)?("[^"]+"|[^\s;|&)]+)', shell):
            if target == '"$SCOPE_GATE"':
                pending.add(Path(ci_gate.SCOPE_GATE))
            elif target not in ('-', '-c', '"$SMB_CLONE/run.py"'):
                self.assertRegex(target, r'^(?:[\w.-]+/)*[\w.-]+\.py$')
                pending.add(Path(target))
        visited = set()
        while pending:
            path = pending.pop()
            visited.add(path)
            imports = ast.walk(ast.parse((ROOT / path).read_text(encoding="utf-8")))
            for node in imports:
                directories = (path.parent, Path("."), Path("bench"), Path("scripts"))
                if isinstance(node, ast.Import):
                    names = [entry.name for entry in node.names]
                elif isinstance(node, ast.ImportFrom):
                    prefix = f"{node.module}." if node.module else ""
                    names = [node.module, *(prefix + entry.name for entry in node.names)]
                    if node.level:
                        directories = (path.parents[node.level - 1],)
                else:
                    continue
                for directory in directories:
                    for name in filter(None, names):
                        parts = tuple(name.split("."))
                        for i in range(1, len(parts) + 1):
                            module = directory.joinpath(*parts[:i])
                            for imported in (module.with_suffix(".py"), module / "__init__.py"):
                                if imported not in visited and (ROOT / imported).is_file():
                                    pending.add(imported)
        self.assertEqual(sorted(p.as_posix() for p in visited if p.as_posix() not in ci_gate.POLICY_FILES), [],
                         "live or decision Python files need all ready profiles")


class TestTierDocs(unittest.TestCase):
    def test_both_published_tier_tables_match_policy(self):
        policy = tomllib.loads((ROOT / "spark-tiers.toml").read_text(encoding="utf-8"))
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        ci_gate.tier_policy(policy, (head,))
        tiers = policy["tiers"]
        expected = {
            (key, entry.get("setup", "—"), ci_gate.SHIPPED_CRATE if entry["status"] == "ready" else "—",
             entry.get("profile", "—"), entry["status"])
            for key, entry in tiers.items()
        }
        heading = "| Sparks | Recommended setup | Crate | Profile | Status |"
        for path in ("README.md", "docs/design-brief.md"):
            with self.subTest(path=path):
                lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
                start, = (i + 2 for i, line in enumerate(lines) if line.startswith(heading))
                rows = []
                for line in lines[start:]:
                    if not line.startswith("|"):
                        break
                    cells = line.strip("|").split("|")
                    rows.append(tuple(cell.strip().strip("`") for cell in cells[:5]))
                self.assertCountEqual(rows, expected)

    def test_model_exceptions_do_not_name_another_models_module(self):
        exceptions = ci_gate.SHARED_CRATE_EXCEPTIONS
        # A guard for explicit and grouped paths, not Rust name resolution:
        # aliases, re-exports and indirect calls still need source review.
        for path, model in exceptions.items():
            source = (ROOT / path).read_text(encoding="utf-8")
            for other, other_model in exceptions.items():
                if model != other_model:
                    with self.subTest(path=path, other=other):
                        stem = re.escape(Path(other).stem)
                        self.assertNotRegex(source, rf"\b{stem}(?:\s*(?:::|[,}}])|\s+as\b)",
                                            f"{path} depends on excepted module {other}")

    def test_crate_upward_paths_match_reviewed_inventory(self):
        grep = subprocess.run(["git", "grep", "-I", "-F", "-e", "../", "--", "crates/"],
                              cwd=ROOT, env=GIT_ENV, capture_output=True, check=True)
        inventory = (ROOT / "scripts/fixtures/crate-upward-paths.txt").read_bytes()
        self.assertEqual(sorted(grep.stdout.splitlines()), inventory.splitlines(),
                         "review new upward paths as possible cross-crate build inputs")


class TestVerdict(unittest.TestCase):
    def verdict(self, required=BOTH, gates=PASSED, served="muse", dirty=0):
        v = ci_gate.verdict(required, gates, served, dirty, primary="muse")
        return v["overall_status"], v["missing_gates"], v["verified_profiles"], v["pending_maintainer_profiles"]

    def test_muse_proof_leaves_deepseek_pending(self):
        self.assertEqual(self.verdict(), ("PASSED", [], ["muse"], ["deepseek"]))

    def test_deepseek_proof_leaves_muse_pending(self):
        self.assertEqual(self.verdict(served="deepseek"), ("PASSED", [], ["deepseek"], ["muse"]))

    def test_each_gate_is_required(self):
        for gate in PASSED:
            for state in (None, ("failed", "why")):
                gates = {g: s for g, s in PASSED.items() if g != gate}
                if state:
                    gates[gate] = state
                status, missing, verified, pending = self.verdict(gates=gates)
                want = f"{gate}: failed (why)" if state else f"{gate}: not run"
                self.assertEqual((status, missing, verified, pending), ("INCOMPLETE", [want], [], ["deepseek"]))

    def test_no_server(self):
        gates = {g: PASSED[g] for g in ci_gate.HOST_GATES}
        self.assertEqual(self.verdict(gates=gates, served="")[0], "INCOMPLETE")
        self.assertEqual(self.verdict(["deepseek"], gates, ""), ("PASSED", [], [], ["deepseek"]))
        self.assertEqual(self.verdict(["deepseek"], {"registry": ("passed", "")}, "")[1], ["cargo: not run"])

    def test_incomplete_optional_model_does_not_prove_muse(self):
        gates = {name: result for name, result in PASSED.items() if name != "parity"}
        self.assertEqual(self.verdict(["muse"], gates, "deepseek"),
                         ("INCOMPLETE", ["contract/parity/speed: not run against muse"], [], []))

    def test_dirty_tree(self):
        self.assertEqual(self.verdict(dirty=2), ("INCOMPLETE", ["clean commit: 2 uncommitted files"], [], ["deepseek"]))

    def test_non_engine(self):
        self.assertEqual(self.verdict([], {"registry": ("passed", "")}, "")[0], "PASSED")
        self.assertEqual(self.verdict([], {}, "")[0], "INCOMPLETE")
        self.assertEqual(self.verdict([], {**PASSED, "contract": ("failed", "1/2")})[0], "INCOMPLETE")

    def test_failed_optional_benchmark(self):
        gates = {**PASSED, "sparkmodelbench": ("failed", "decode")}
        self.assertEqual(self.verdict(gates=gates)[:2], ("INCOMPLETE", ["sparkmodelbench: failed (decode)"]))


class TestProfile(unittest.TestCase):
    def test_profile_must_match_server(self):
        policy = tomllib.loads((ROOT / "spark-tiers.toml").read_text(encoding="utf-8"))
        profiles, _, _ = ci_gate.profile_definitions(policy, ci_gate.tier_policy(policy)[0])
        settings = {"max_model_len": 36864, "default_reasoning_effort": "none",
                    "supported_reasoning_efforts": ["none"]}
        muse = {**settings, "model": "muse-glimmer-1.5-30b-nvfp4", "tp_size": 1, "saguaro": False}
        deep = {**settings, "model": "deepseek-v4.1-flash", "tp_size": 4, "topology": "switch",
                "engram": True, "weights_checkpoint": CHECKPOINT_1214}
        self.assertIn("not applicable", ci_gate.check_server("muse1", profiles, muse))
        self.assertIn("not reported", ci_gate.check_server("muse2", profiles, {**muse, "tp_size": 2}))
        self.assertIn("not reported", ci_gate.check_server("muse4", profiles, {**muse, "tp_size": 4}))
        self.assertEqual(ci_gate.check_server("deep4-switch", profiles, deep), "switch (observed)")
        self.assertEqual(ci_gate.check_server("deep4-ring", profiles, {**deep, "topology": "ring"}), "ring (observed)")
        for profile, health in (("muse2", muse), ("muse4", deep), ("deep4-ring", deep), ("muse1", {}),
                                ("deep4-switch", {**deep, "model": "other-deepseek-v4.1"}),
                                ("deep4-switch", {**deep, "tp_size": 4.0}),
                                ("muse2", {**muse, "tp_size": 2, "topology": "ring"})):
            with self.assertRaises(ci_gate.GateError):
                ci_gate.check_server(profile, profiles, health)


CHECKPOINT_1214 = {
    "release": "DeepSeek-V4.1-Flash-1214",
    "index_sha256": "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e",
    "attested_commit": "1589ebaad349c28fa53ee02584ff0b48c1728522",
}


def sessions(commits=None, slow=1.0, order=spark_speed.ORDER):
    """A clean measurement: 1% spread; head runs `slow` times as fast as base."""
    commits = commits or {"base": "b" * 40, "head": "a" * 40}
    out = []
    for i, build in enumerate(order):
        samples = []
        for rnd in range(0 if build == "warmup" else spark_speed.ROUNDS):
            speed = (slow if build == "head" else 1.0) * (1 + 0.01 * rnd)
            for name, _, _ in spark_speed.WORKLOADS:
                samples.append({
                    "workload": name, "prompt_sha256": name, "prompt_tokens": 95, "completion_tokens": 256,
                    "generated_tokens": 256, "finish_reason": "length", "decode_mode": "tp1-dflash2",
                    "cached_prefix_tokens": 68, "rounds": 44, "decode_tps": 50.0 * speed, "rounds_per_s": 9.4 * speed,
                })
        out.append({
            "build": build, "commit": commits["base" if build == "warmup" else build],
            "started": 1000.0 + 100 * i, "machine": "m", "server_pid": 100 + i,
            "binary_sha256": "base" if build == "warmup" else build,
            "model": "muse-glimmer-1.5-30b-nvfp4", "tp_size": 1, "topology": None, "saguaro": False,
            "max_model_len": 36864, "default_reasoning_effort": "medium",
            "supported_reasoning_efforts": ["none", "low", "medium", "high", "xhigh"], "samples": samples,
        })
        if build == "warmup":
            out[-1]["warmup_workloads"] = [name for name, _, _ in spark_speed.WORKLOADS] * spark_speed.WARMUP_ROUNDS
        else:
            out[-1]["warmup_samples"] = [dict(x) for x in samples[:len(spark_speed.WORKLOADS)]]
    return out


class TestSpeed(unittest.TestCase):
    def check(self, status, text, data, **kw):
        got = spark_speed.compare(data, ci_gate.DEFAULT_MAX_DROP_PCT, **kw)
        self.assertEqual(got[0], status, got)
        self.assertIn(text, got[1])

    def test_limit(self):
        self.check("passed", "worst: code_python", sessions())
        self.check("passed", "(-1.9%)", sessions(slow=0.981))
        self.check("failed", "(-2.1%)", sessions(slow=0.979))

    def test_accepted_tokens_cannot_hide_slow_rounds(self):
        data = sessions(slow=0.9)
        for s in data:
            for x in s["samples"]:
                x["decode_tps"] = 50.0
        self.check("failed", "rounds/s (-10.0%)", data)

    def test_fewer_accepted_tokens_fail(self):
        data = sessions(slow=0.9)
        for s in data:
            for x in s["samples"]:
                x["rounds_per_s"] = 9.4
        self.check("failed", "tok/s (-10.0%)", data)

    def test_session_order(self):
        for order in ((), ("base", "head", "head", "base"), ("warmup", "base", "head"),
                      ("warmup", "head", "base", "base", "head")):
            self.check("inconclusive", "needs sessions in the order", sessions(order=order))
        data = sessions()
        data[-1]["started"] += 3 * 3600
        self.check("inconclusive", "within two hours", data)
        data = sessions()
        data[0]["started"] = data[-1]["started"]
        self.check("inconclusive", "time order", data)

    def test_sessions_must_match(self):
        for key in ("machine", "model", "tp_size", "commit", "binary_sha256"):
            data = sessions()
            data[1][key] = "other"
            self.check("inconclusive", "", data)

    def test_throwaway_session_must_warm_the_exact_base_without_samples(self):
        for key in ("commit", "binary_sha256"):
            data = sessions()
            data[0][key] = "other"
            self.check("inconclusive", "warmup did not run the measured base binary", data)
        data = sessions()
        data[0]["samples"].append(data[1]["samples"][0])
        self.check("inconclusive", "unmeasured workload passes", data)
        data[0]["samples"].clear()
        data[0]["warmup_workloads"].pop()
        self.check("inconclusive", "unmeasured workload passes", data)

    def test_process_warmup_is_required_and_validated_but_its_speed_does_not_count(self):
        data = sessions()
        data[1]["warmup_samples"][0].update(decode_tps=5.0, rounds_per_s=1.0)
        data[2]["host_activity"] = {"load_average_start": [9, 8, 7], "processes_started": 60000}
        self.check("passed", "process warm-ups excluded", data)
        data[1]["warmup_samples"][0]["cached_prefix_tokens"] += 1
        self.check("inconclusive", "process warm-up does not match", data)
        data[1]["warmup_samples"][0].update(cached_prefix_tokens=68, generated_tokens=255)
        self.check("inconclusive", "generated 255/256", data)
        data[2].pop("warmup_samples")
        self.check("inconclusive", "needs one unmeasured process warm-up pass", data)

    def test_measured_base_must_restart_after_warmup(self):
        data = sessions()
        data[1]["server_pid"] = data[0]["server_pid"]
        self.check("inconclusive", "separate server process", data)

    def test_requests_must_match(self):
        for key in ("prompt_sha256", "prompt_tokens", "completion_tokens", "cached_prefix_tokens"):
            for value in ((7,) if key == "completion_tokens" else (7, None)):
                data = sessions()
                for s in data:
                    if s["build"] == "head":
                        for x in s["samples"]:
                            x[key] = value
                self.check("inconclusive", f"code_python: requests differ in {key}", data)
        data = sessions()
        data[2]["samples"].pop()
        self.check("inconclusive", "every workload", data)

    def test_speed_receipt_rejects_unproven_or_mismatched_generated_lengths(self):
        for generated, finish, detail in (
            (None, "length", "generated None/256"),
            (255, "length", "generated 255/256"),
            (257, "stop", "generated 257/256"),
            (255, "stop", "requests differ in generated_tokens"),
        ):
            with self.subTest(generated=generated, finish=finish):
                data = sessions()
                data[1]["samples"][0].update(generated_tokens=generated, finish_reason=finish)
                for s in data[1:]:
                    for sample in s["samples"]:
                        sample["completion_tokens"] = 255
                self.check("inconclusive", detail, data)
        data = sessions()
        for s in data[1:]:
            for sample in s["samples"]:
                sample["completion_tokens"] = 257
        self.check("inconclusive", "inconsistent completion: visible count 257, generated 256", data)

    def test_spread(self):
        for field, label in (("decode_tps", "tok/s"), ("rounds_per_s", "rounds/s")):
            data = sessions()
            data[1]["samples"][0][field] *= 0.95
            self.check("inconclusive", f"code_python: base {label} varies by", data)
            data[1]["samples"][0][field] = 0
            self.check("inconclusive", "no usable timing", data)

    def test_expected_builds(self):
        want = {"base": "b" * 40, "head": "a" * 40}
        self.check("passed", "", sessions(), expected=want)
        for build in want:
            self.check("inconclusive", f"{build} was measured at", sessions(), expected={**want, build: "c" * 40})
        data = sessions()
        for s in data:
            s["binary_sha256"] = "same"
        self.check("passed", "", data)
        self.check("inconclusive", "base and head programs are byte-identical", data, same_binary_ok=False)

    def test_only_the_server_may_use_the_gpu(self):
        for out, ok in (("12\n", True), ("12\n13\n", False), ("", False)):
            done = subprocess.CompletedProcess([], 0, stdout=out)
            with mock.patch.object(spark_speed.subprocess, "run", return_value=done):
                if ok:
                    self.assertEqual(spark_speed.server_pid(), 12)
                else:
                    self.assertRaises(ci_gate.GateError, spark_speed.server_pid)

    def test_muse_sse_on_server_wire_bytes(self):
        import sse_reader

        for transport, request in (("chat", spark_speed.speed_chat), ("raw", spark_speed.sse_muse_raw)):
            wire = muse_wire_stream(transport)
            with self.subTest(transport=transport), \
                 mock.patch.object(sse_reader.urllib.request, "urlopen", return_value=io.BytesIO(wire)):
                reply = request("http://127.0.0.1:18080", "muse-glimmer-1.5-30b-nvfp4", "unused", 2)
                self.assertEqual((reply["_text"], reply["completion_tokens"], reply["finish_reason"]),
                                 ("answer line", 2, "length"))

    def test_parity_interval_uses_wire_events_not_response_teardown(self):
        import sse_reader

        model = "muse-glimmer-1.5-30b-nvfp4"
        with mock.patch.object(sse_reader.urllib.request, "urlopen",
                               return_value=io.BytesIO(muse_wire_stream("chat"))), \
             mock.patch.object(sse_reader.time, "perf_counter",
                               side_effect=[100.0, 100.002, 100.003, 110.0]):
            reply = spark_parity.generate("http://127.0.0.1:18080", model, ("unused", 2),
                                          True, threading.Barrier(1))
        self.assertEqual(reply["interval"], (100.002, 100.003))

    def test_muse_raw_requires_one_visible_event_per_generated_token(self):
        import sse_reader

        first, second, last = muse_wire_events("raw")

        def token(text):
            return {**second, "choices": [{**second["choices"][0], "text": text}]}

        for label, inserted, error in (
            ("explicit-self", ("", "assistant to=self", ""), "event 2: token without visible text"),
            ("empty-header", ("", ""), "event 2: token without visible text"),
            ("bare-eom", ("",), "event 2: token without visible text"),
            ("replacement-character", (" \ufffd fragment",), "event 2: token without visible text"),
            ("merged-events", (), "raw TEXT event count does not match generated tokens"),
        ):
            generated = len(inserted) + 2 if inserted else 3
            terminal = {
                **last,
                "timings": {**last["timings"], "completion_tokens": generated},
                "usage": {**last["usage"], "completion_tokens": generated, "total_tokens": generated + 1},
            }
            wire = sse_events(first, *(token(text) for text in inserted), second, terminal)
            with self.subTest(label=label), \
                 mock.patch.object(sse_reader.urllib.request, "urlopen", return_value=io.BytesIO(wire)), \
                 self.assertRaisesRegex(RuntimeError, error):
                spark_speed.sse_muse_raw("http://127.0.0.1:18080", "muse-glimmer-1.5-30b-nvfp4", "unused", generated)

    def test_muse_raw_rejects_bad_choice_index_at_either_event(self):
        import sse_reader

        events = muse_wire_events("raw")
        for position in (0, 2):
            for bad in (None, False, 1, 0.0):
                changed = list(events)
                event = events[position]
                choice = dict(event["choices"][0])
                if bad is None:
                    del choice["index"]
                else:
                    choice["index"] = bad
                changed[position] = {**event, "choices": [choice]}
                with self.subTest(position=position, index=bad), \
                     mock.patch.object(sse_reader.urllib.request, "urlopen",
                                       return_value=io.BytesIO(sse_events(*changed))), \
                     self.assertRaisesRegex(RuntimeError, "choice.*index"):
                    spark_speed.sse_muse_raw("http://127.0.0.1:18080", "muse-glimmer-1.5-30b-nvfp4", "unused", 2)

    def test_fresh_process_logs_its_first_pass_but_only_counts_the_next_two(self):
        import sse_reader  # noqa: E402

        class _FakeSSEResp:
            def __init__(self, lines):
                self._lines = lines
            def __enter__(self):
                return iter(self._lines)
            def __exit__(self, *a):
                return False

        served_model = "muse"
        wire = {raw: muse_wire_events("raw" if raw else "chat") for raw in (False, True)}

        def make_stream(empty: bool, max_tok: int, cold=False, cached=0, short=False, *, raw=False, prompt_tokens=16):
            generated = 0 if empty else max_tok - short
            text, _, last = wire[raw]
            text_line = b"data: " + json.dumps({**text, "model": served_model}).encode() + b"\n\n"
            terminal = {
                **last,
                "model": served_model,
                "choices": [{**last["choices"][0], "finish_reason": "stop" if empty else "length"}],
                "usage": {
                    **last["usage"],
                    "prompt_tokens": prompt_tokens, "completion_tokens": generated, "total_tokens": prompt_tokens + generated,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
                "timings": {
                    **last["timings"],
                    "mode": "tp1-dflash2" if served_model == "muse" else "ds1214-tp4-switch-dspark",
                    "prompt_tokens": prompt_tokens, "cached_prefix_tokens": cached,
                    "completion_tokens": generated,
                    "decode_ms": 100.0 if not empty else 0.0, "tok_per_sec": 50.0 if not empty else 0.0,
                    "rounds": (99 if cold else 10) if not empty else 0,
                    "avg_tok_per_round": 2.0 if not empty else 0.0,
                    "draft_ms_avg": 1.0 if not empty else 0.0, "verify_ms_avg": 2.0 if not empty else 0.0,
                },
            }
            return ((text_line * generated) + sse_events(terminal)).splitlines(keepends=True)

        seen = set()
        has_prefix = False
        chat_tokens = 16
        raw_requests = []

        def fake_urlopen(req, timeout=None):
            nonlocal has_prefix
            body = json.loads(req.data.decode("utf-8"))
            raw = req.full_url.endswith("/v1/completions")
            if body.get("use_spec") is False:
                self.assertFalse(raw)
                has_prefix = False
                return _FakeSSEResp(make_stream(empty=True, max_tok=1))
            if raw:
                raw_requests.append(body)
            else:
                self.assertEqual(req.full_url, "http://127.0.0.1:18080/v1/chat/completions")
                self.assertEqual(body["reasoning_effort"], "none")
            prompt = body["prompt"] if raw else body["messages"][0]["content"]
            cold = prompt not in seen
            seen.add(prompt)
            cached = 8 if has_prefix else 0
            has_prefix = True
            return _FakeSSEResp(make_stream(empty=False, max_tok=body["max_tokens"], cold=cold, cached=cached,
                                            raw=raw, prompt_tokens=16 if raw else chat_tokens))

        with mock.patch.object(spark_speed, "server_pid", return_value=os.getpid()), \
             mock.patch.object(spark_speed, "get_health", return_value={"model": "muse", "tp_size": 1}) as health, \
             mock.patch.object(spark_speed, "detect_model_info", return_value=("muse", 36864, ["none"])) as model_info, \
             mock.patch.object(spark_speed, "host_activity", side_effect=[
                 (None, None), (None, None), ((0.1, 0.2, 0.3), 1000), ((1.1, 1.2, 1.3), 1750),
                 *((None, None),) * 8,
             ]), \
             mock.patch.object(sse_reader.time, "perf_counter", side_effect=itertools.count(0, 0.01)), \
             mock.patch.object(sse_reader.urllib.request, "urlopen", side_effect=fake_urlopen), \
             mock.patch("builtins.print"):
            measured = []
            for i, build in enumerate(spark_speed.ORDER):
                seen.clear()  # Fresh process for every session.
                chat_tokens = 22 if build == "head" else 16
                _, session = spark_speed.measure("http://127.0.0.1:18080", build, ("a" if build == "head" else "b") * 40)
                session["server_pid"] = 100 + i
                measured.append(session)
            muse_request_count = len(raw_requests)
            served_model = "deepseek-v4.1-flash-1214"
            model_info.return_value = (served_model, 36864, ["none"])
            with self.assertRaisesRegex(ci_gate.GateError, "/health model 'muse' differs from /v1/models"):
                spark_speed.measure("http://127.0.0.1:18080", "base", "b" * 40)
            health.return_value = {"model": served_model, "tp_size": 4, "topology": "switch"}
            _, deep = spark_speed.measure("http://127.0.0.1:18080", "base", "b" * 40)
        self.assertEqual((deep["model"], deep["tp_size"], deep["topology"]),
                         ("deepseek-v4.1-flash-1214", 4, "switch"))
        self.assertEqual(len(raw_requests), muse_request_count)
        for key in ("samples", "warmup_samples"):
            self.assertEqual({x["decode_mode"] for x in measured[-1][key]}, {"tp1-dflash2"})
            self.assertEqual({x["decode_mode"] for x in deep[key]}, {"ds1214-tp4-switch-dspark"})
        self.assertEqual(deep["samples"][0]["prompt_sha256"],
                         hashlib.sha256(spark_speed.WORKLOADS[0][1].encode()).hexdigest())
        served_model = "muse"
        warmup, sess = measured[:2]
        self.check("passed", "", measured)
        golden = (ROOT / "scripts" / "fixtures" / "muse_speed_prompt.txt").read_bytes()
        first = raw_requests[0]
        self.assertEqual(first["prompt"].encode(), golden)
        self.assertEqual(sess["samples"][0]["prompt_sha256"], hashlib.sha256(golden).hexdigest())
        self.assertEqual({key: first[key] for key in ("add_special_tokens", "use_spec", "temperature", "top_p",
                                                       "ignore_eos", "stream", "max_tokens")},
                         {"add_special_tokens": False, "use_spec": True, "temperature": 0.0, "top_p": 1.0,
                          "ignore_eos": False, "stream": True, "max_tokens": 256})
        self.assertEqual(warmup["samples"], [])
        names = [name for name, _, _ in spark_speed.WORKLOADS]
        self.assertEqual(warmup["warmup_workloads"], names * spark_speed.WARMUP_ROUNDS)
        self.assertEqual([(x["workload"], x["rounds"]) for x in sess["warmup_samples"]],
                         [(name, 99) for name in names])
        self.assertEqual(sess["host_activity"], {
            "load_average_start": (0.1, 0.2, 0.3), "load_average_end": (1.1, 1.2, 1.3), "processes_started": 750,
        })
        self.assertEqual(
            [(s["workload"], s["rounds"], s["cached_prefix_tokens"], s["completion_tokens"], s["generated_tokens"])
             for s in sess["samples"]],
            [(name, 10, 8 if i else 0, 256, 256) for _ in range(2) for i, name in enumerate(names)],
        )
        # A measured workload returning empty completion must still fail.
        def invalid_workload(kind):
            def fake(req, timeout=None):
                body = json.loads(req.data.decode("utf-8"))
                reset = body.get("use_spec") is False
                return _FakeSSEResp(make_stream(empty=reset or kind == "empty", max_tok=body["max_tokens"],
                                                raw=req.full_url.endswith("/v1/completions"),
                                                short=not reset and kind == "short"))
            return fake
        with mock.patch.object(spark_speed, "server_pid", return_value=os.getpid()), \
             mock.patch.object(spark_speed, "get_health", return_value={"model": "muse", "tp_size": 1}), \
             mock.patch.object(spark_speed, "detect_model_info", return_value=("muse", 36864, ["none"])), \
             mock.patch.object(sse_reader.urllib.request, "urlopen", side_effect=invalid_workload("empty")):
            with self.assertRaisesRegex(ci_gate.GateError, "head pass 0 code_python: .*no visible content tokens received"):
                spark_speed.measure("http://127.0.0.1:18080", "head", "a" * 40)
        with mock.patch.object(spark_speed, "server_pid", return_value=os.getpid()), \
             mock.patch.object(spark_speed, "get_health", return_value={"model": "muse", "tp_size": 1}), \
             mock.patch.object(spark_speed, "detect_model_info", return_value=("muse", 36864, ["none"])), \
             mock.patch.object(sse_reader.urllib.request, "urlopen", side_effect=invalid_workload("short")):
            for build in ("warmup", "head"):
                with self.subTest(build=build), self.assertRaisesRegex(ci_gate.GateError, "generated 255/256"):
                    spark_speed.measure("http://127.0.0.1:18080", build, "a" * 40)

        # Raw transport must not silently accept chat-shaped events.
        lines = make_stream(False, 256)
        with mock.patch.object(sse_reader.urllib.request, "urlopen", return_value=_FakeSSEResp(lines)):
            with self.assertRaisesRegex(RuntimeError, r"event.object must be 'text_completion'"):
                spark_speed.sse_muse_raw("http://127.0.0.1:18080", "muse", "framed", 256)

    def test_muse_transport_parity_compares_all_passes_and_rejects_changes(self):
        for mismatch in (None, "answer", "control"):
            seen = []

            def request(transport, budget):
                seen.append(transport)
                if transport == "raw" and mismatch == "control":
                    raise RuntimeError("event 2: token without visible text: control token or incomplete character")
                return {
                    "prompt_tokens": 16, "completion_tokens": budget, "finish_reason": "length",
                    "timings": {"completion_tokens": budget, "cached_prefix_tokens": 12, "rounds": 44},
                    "_text": "candidate" if transport == "raw" and mismatch == "answer" else "reference",
                    "decode_tps": 50.0,
                }

            with self.subTest(mismatch=mismatch), \
                 mock.patch.object(spark_speed, "detect_model_info", return_value=("muse", 36864, ["none"])), \
                 mock.patch.object(spark_speed, "server_pid", return_value=1234), \
                 mock.patch.object(spark_speed, "reset_cache", side_effect=lambda *_: seen.append("reset")), \
                 mock.patch.object(spark_speed, "speed_chat", side_effect=lambda *_args: request("chat", _args[-1])), \
                 mock.patch.object(spark_speed, "sse_muse_raw", side_effect=lambda *_args: request("raw", _args[-1])), \
                 mock.patch.object(sys, "argv", ["spark_speed.py", "muse-parity", "--url", "http://127.0.0.1"]), \
                 mock.patch("sys.stdout", new_callable=io.StringIO) as stdout, \
                 mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
                self.assertEqual(spark_speed.main(), int(mismatch is not None))
            expected = [step for mode in ("chat", "raw", "raw", "chat")
                        for step in ["reset"] + [mode] * len(spark_speed.WORKLOADS)]
            if mismatch == "control":
                self.assertEqual(seen, expected[:len(spark_speed.WORKLOADS) + 3])
                self.assertIn("FAIL: raw code_python: event 2: token without visible text", stderr.getvalue())
            elif mismatch == "answer":
                self.assertEqual(seen, expected)
                self.assertIn("FAIL: raw code_python answer_sha256", stderr.getvalue())
            else:
                self.assertEqual(seen, expected)
                self.assertIn("PASS: Muse chat and raw speed workloads match", stdout.getvalue())
            self.assertNotIn("candidate", stdout.getvalue() + stderr.getvalue())
            self.assertNotIn("reference", stdout.getvalue() + stderr.getvalue())

    def test_spark_speed_strict_health_and_detect_model_info(self):
        import sse_reader  # noqa: E402

        class _FakeRawResp:
            def __init__(self, raw: bytes):
                self._raw = raw
            def read(self):
                return self._raw
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        self.assertIs(spark_speed.detect_model_info, sse_reader.detect_model_info)
        for bad_raw, pat in (
            (b'{"model":"muse","model":"other","tp_size":1}', r"duplicate JSON key"),
            (b'{"model":"muse","tp_size":NaN}', r"non-standard JSON constant"),
            (b'{"model":"muse","tp_size":1e309}', r"non-finite float"),
            (b'\xff\xfe', r"invalid UTF-8"),
        ):
            with mock.patch.object(spark_speed.urllib.request, "urlopen", return_value=_FakeRawResp(bad_raw)):
                with self.assertRaisesRegex(ci_gate.GateError, pat):
                    spark_speed.get_health("http://127.0.0.1:18080")
        with mock.patch.object(spark_speed, "server_pid", return_value=os.getpid()), \
             mock.patch.object(spark_speed, "get_health", return_value={"model": "muse", "tp_size": 1}), \
             mock.patch.object(
                 sse_reader.urllib.request,
                 "urlopen",
                 return_value=_FakeRawResp(b'{"data":[{"id":"muse","id":"dup","max_model_len":36864,"supported_reasoning_efforts":["none"]}]}'),
             ):
            with self.assertRaisesRegex(RuntimeError, r"/v1/models: duplicate JSON key"):
                spark_speed.measure("http://127.0.0.1:18080", "head", "a" * 40)
        canary = "GATE_HTTP_REASON_CANARY_9012"
        http_err = urllib.error.HTTPError("http://127.0.0.1:18080/health", 503, canary, {}, io.BytesIO(canary.encode("utf-8")))
        for err, pat in (
            (http_err, r"HTTP 503"),
            (http.client.BadStatusLine(canary), r"HTTP protocol error"),
        ):
            for fn in (
                lambda: spark_speed.get_health("http://127.0.0.1:18080"),
                lambda: ci_gate.get_json("http://127.0.0.1:18080", "/health"),
            ):
                with mock.patch.object(urllib.request, "urlopen", side_effect=err):
                    with self.assertRaisesRegex(ci_gate.GateError, pat) as cm:
                        fn()
                    self.assertNotIn(canary, str(cm.exception))


class FakeServer(BaseHTTPRequestHandler):
    model = "muse-glimmer-1.5-30b-nvfp4"
    deep_model = "deepseek-v4.1-flash"
    quality_keys = dict(zip(
        (problem for arm in spark_parity.quality_tasks() for problem, _ in arm),
        (405, 833, 90, 369, 433, 864, 78, 504, 633, 754, 115, 513,
         9, 23, 50, 48, 13, 31, 76, 51, 19, 34, 79, 45),
        strict=True,
    ))

    def reply(self, body):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        model = self.server.model
        deep = model == self.deep_model
        if self.path == "/health":
            health = {"model": model, "tp_size": self.server.tp_size, "max_model_len": 36864,
                      "default_reasoning_effort": "none" if deep else "medium",
                      "supported_reasoning_efforts": ["none", "enabled"] if deep else
                      ["none", "low", "medium", "high", "xhigh"]}
            if deep:
                if self.server.scenario != "no-attention":
                    health["attention"] = {"index_topk": 512, "compress_ratios": [0, 1, 2], "sliding_window": 128}
                if self.server.topology is not None:
                    health["topology"] = self.server.topology
                health["engram"] = True
                if self.server.scenario != "no-checkpoint":
                    health["weights_checkpoint"] = "fixture-1017" if self.server.scenario == "1017" else CHECKPOINT_1214
            if not deep:
                health.update(prefill_chunk_tokens=1024, draft_history_tokens=2048)
                if self.server.saguaro is not None:
                    health["saguaro"] = self.server.saguaro
            if self.server.health_override is not None and not self.server.health_override(self.server, health):
                self.send_error(503)
                return
            self.reply(health)
        else:
            self.reply({"data": [{"id": model}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self.reply({"count": len(body["prompt"].split())})
            return
        model, scenario = self.server.model, self.server.scenario
        with self.server.arrival_lock:
            n = self.server.arrivals
            self.server.arrivals += 1
        spec = body["use_spec"]
        ct = body["max_tokens"]
        prompt = body["messages"][0]["content"]
        pt = len(prompt.split()) + 8
        setup, draft = ((f"ds1214-tp4-{self.server.topology}", "dspark") if model == self.deep_model
                        else (f"tp{self.server.tp_size}", "dflash2"))
        forced = body["ignore_eos"]
        quality = not forced and ct == 256
        quality_index = n - (1 if scenario == "quality-only" else 27)
        if quality:
            if not (spec and body["temperature"] == 0 and body["reasoning_effort"] == "none"):
                self.send_error(400)
                return
            width = 4 if quality_index >= 24 else 1
        else:
            width = 4 if forced and n >= 13 else (2 if forced and n >= 9 else 1)
        if width == 1 or scenario == "no-batch":
            suffix = draft if spec else "ar"
        else:
            wrong_width = scenario == ("quality-width3" if quality else "c4-width3")
            actual_width = 3 if (wrong_width or scenario == "earlier-width4") and width == 4 else width
            accepted_width = 1 if quality and scenario == "quality-narrower-acceptance" else actual_width
            if scenario == "earlier-width4" and width == 4:
                accepted_width = 4
            mode = "bdspark" if model == self.deep_model else "dflash2-batch"
            suffix = f"{mode}{actual_width}a{accepted_width}"
        if (scenario == "chat-tp1" or (scenario == "solo-chat-tp1" and spec and forced and width == 1)
                or (scenario == "batch-chat-tp1" and forced and width > 1)):
            setup = "tp1"
        mismatch = ((scenario == "late-repeat" and n == 1)
                    or (scenario == "spec-only" and forced and spec and width == 1)
                    or (scenario == "c4-only" and width == 4))
        finish = "length"
        if not forced and (n == 17 or (n == 18 and scenario != "eos-only")):
            ct -= 1
            finish = "stop"
        eos_pair = not forced and ct == 64 and n in (19, 20)
        if scenario == "batch-paths" and forced:
            suffix = ({
                9: "batch2", 10: "bdspark2a2", 11: "bdspark1a0", 12: "bdspark1a2", 13: "dspark",
            } if model == self.deep_model else {
                9: "dflash2-batch", 10: "dflash2-batch2a2", 11: "specsched-batch", 12: "dflash2-batch2a2",
                13: "dflash2-batch4a0", 14: "dflash2",
            }).get(n, suffix)
        if spec and ((scenario == "eos-saguaro" and n == 18)
                     or (scenario == "batch-peer-saguaro" and forced and n == 9)
                     or (scenario == "quality-saguaro" and quality and quality_index == 0)):
            suffix = "saguaro"
        if quality:
            question = prompt.splitlines()[-2]
            key = self.quality_keys[question]
            finish, text, ct = "stop", f"Calculation.\n{key}\n", 12
            if scenario == "quality-one-loss" and quality_index >= 24 and key == 405:
                text = " "
            if scenario in ("quality-prefill-stop", "quality-invalid-prefill-stop") and (
                (width == 4 and key == 405) if model == self.deep_model else quality_index == 0
            ):
                suffix, ct, text = ("batch" if model == self.deep_model else "specsched"), 0, ""
                if scenario == "quality-invalid-prefill-stop":
                    finish = "length"
            if scenario == "quality-two-loss" and quality_index >= 24 and key == 405:
                finish, ct = "length", 256
            if scenario == "quality-two-loss" and quality_index >= 24 and key == 833:
                text = f"The answer is {key}. Check 2."
            if scenario == "quality-unsupported-form" and quality_index >= 24 and key in (405, 833):
                text = f"= -**{key}**" if key == 405 else f": −**{key}**"
            if scenario == "quality-partial":
                if quality_index >= 24 and key == 433:
                    self.send_error(503)
                    return
                if (quality_index < 24 and key == 405) or (quality_index >= 24 and key == 833):
                    text = "1"
            if scenario == "quality-low" and quality_index % 24 < 3:
                text = f"{key + 1}"
        else:
            if eos_pair and scenario in ("eos-short-cap", "eos-hidden-cap", "eos-stop-at-cap", "eos-generated-difference"):
                ct = 63
                if scenario in ("eos-stop-at-cap", "eos-generated-difference"):
                    finish = "stop"
            text = "word " * (ct - 1) + ("other" if mismatch else "word")
        if scenario == "batch-paths" and model != self.deep_model and n in (17, 18):
            ct, text = 0, ""
            if spec:
                suffix = "specsched"
        generated = ct
        if quality and scenario == "quality-zero-count" and quality_index >= 24 and key == 405:
            generated = ct = 0
        if quality and scenario == "quality-zero-visible" and quality_index == 0:
            ct = 0
        if quality and scenario == "quality-zero-rounds" and quality_index == 0:
            generated, ct, text = 0, 0, ""
        if eos_pair and (scenario in ("eos-hidden-cap", "eos-stop-at-cap")
                         or (scenario == "eos-generated-difference" and spec)):
            generated = 64
        if quality and scenario == "quality-stop-at-budget" and quality_index >= 24 and key in (405, 833):
            generated = 256
            ct = 255 if key == 405 else generated  # Muse can hide a generated control token.
        rounds = ct // 2 if spec else ct
        if quality and scenario == "quality-zero-rounds" and quality_index == 0:
            rounds = 1
        avg = (2.0 if spec else 1.0) if ct else 0.0
        if suffix in ("specsched", "specsched-batch", "dflash2-batch", "batch2") or suffix.endswith("a0"):
            rounds = ct if model != self.deep_model else ct - 1
            avg = 1.0
        if scenario == "no-batch-accepts" and suffix.startswith("bdspark"):
            rounds = ct - 1
            avg = ct / rounds
        common = {"id": "test", "object": "chat.completion.chunk", "model": model}
        first = common | {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}
        last = common | {
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct,
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
            "timings": {
                "mode": f"{setup}-{suffix}", "prompt_tokens": pt, "cached_prefix_tokens": 0,
                "completion_tokens": generated, "prefill_ms": 5.0, "decode_ms": 100.0,
                "tok_per_sec": 50.0, "rounds": rounds,
                "avg_tok_per_round": avg, "draft_ms_avg": 1.0 if spec and rounds else 0.0,
                "verify_ms_avg": 2.0 if rounds else 0.0, "saguaro_hits": 0, "saguaro_misses": 0,
            },
        }
        if quality and scenario == "quality-http-error" and quality_index == 0:
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        if width > 1 and not quality:
            wave = (n - 9) // 2 if width == 2 else 2
            # A barrier proves the mock peers reached the same wave. The test
            # clock gives that wave a defined interval, independent of OS timing.
            self.server.waves[wave].wait(timeout=10)
            start = n if scenario == "no-overlap" else wave
            self.send_header("X-Test-Decode-Interval", f"{start},{start + 1}")
        self.end_headers()
        if text:
            self.wfile.write(f"data: {json.dumps(first)}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(f"data: {json.dumps(last)}\n\ndata: [DONE]\n\n".encode())

    def log_message(self, *args):
        pass


class TestQualityScoring(unittest.TestCase):
    def test_last_line_requires_a_bare_answer_or_explicit_assignment(self):
        other = "other form or number"
        for text, finish, kind in (
            ("405", "stop", None),
            ("137 + 268 = 405\r\n \r\n", "stop", None),
            ("Workings.\nResult: 405", "stop", None),
            ("405\nNo final answer.", "stop", other),
            ("405\n3", "stop", other),
            ("405 then 2", "stop", other),
            ("-405", "stop", other),
            ("- 405", "stop", other),
            ("= -405", "stop", other),
            ("x = - 405", "stop", other),
            ("-**405**", "stop", other),
            ("**405**", "stop", other),
            ("1,405", "stop", other),
            (r"1\,405", "stop", other),
            ("1e+405", "stop", other),
            ("405.5", "stop", other),
            (".405", "stop", other),
            ("405.", "stop", other),
            ("The result is 405", "stop", other),
            ("= 0405", "stop", other),
            ("1 405", "stop", other),
            ("x = 1 405", "stop", other),
            (r"-\boxed{405}", "stop", other),
            ("٤٠٥", "stop", other),
            ("４05", "stop", other),
            ("1\u00a0405", "stop", other),
            (" 405", "stop", other),
            ("405\t", "stop", other),
            ("", "stop", other),
            ("405", "length", "cut off at the budget"),
        ):
            with self.subTest(text=text, finish=finish):
                result = {"_text": text, "finish_reason": finish, "timings": {"completion_tokens": 255}}
                miss = spark_parity.quality_miss(result, 405)
                self.assertEqual(miss.split("; last line ")[0] if miss else None, kind)

    def test_miss_preview_is_bounded_and_escaped(self):
        text = "discard this line\n" + ("x" * 100) + "\t3"
        result = {"_text": text, "finish_reason": "stop", "timings": {"completion_tokens": 12}}
        miss = spark_parity.quality_miss(result, 405)
        self.assertEqual(json.loads(miss.split("; last line ")[1]), ("x" * 78) + "\t3")
        self.assertNotIn("\t", miss)


class TestScript(unittest.TestCase):
    """The real ci_spark.sh in a throwaway repository, with the compiler, suites and server faked."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.repo = self.tmp / "repo"
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        # A PATH with only these tools, so that a host's own cargo or GPU cannot change a result.
        for tool in ("bash", "git", "dirname", "wc", "tr", "uname", "head", "grep", "date", "mktemp", "rm", "cat", "sed", "tee", "realpath"):
            (self.bin / tool).symlink_to(shutil.which(tool))
        self.tool("python3", f'exec "{sys.executable}" "$@"')
        self.tool("cargo", "exit 0")
        self.tool("nvcc", "echo 'release 13.0'")

        script = (ROOT / "scripts/ci_spark.sh").read_text(encoding="utf-8")
        nvcc = "/usr/local/cuda/bin/nvcc"
        self.assertEqual(script.count(nvcc), 1)
        self.write("scripts/ci_spark.sh", script.replace(nvcc, str(self.bin / "nvcc")))
        for name in ("scripts/ci_gate.py", "scripts/spark_speed.py", "scripts/spark_parity.py",
                     "bench/ds1214_head_to_head.py", "bench/sse_reader.py", "bench/stage3.py", "bench/results/v1.json",
                     "spark-tiers.toml"):
            self.write(name, (ROOT / name).read_text(encoding="utf-8"))
        reader = self.repo / "bench/sse_reader.py"
        with reader.open("a", encoding="utf-8") as out:
            out.write('''

# Use fixture timing for this local fake server only, after validating real SSE.
_parse_fixture_stream = read_sse_stream

def read_sse_stream(raw_lines, **options):
    result = _parse_fixture_stream(raw_lines, **options)
    if options.get("include_interval"):
        interval = raw_lines.headers.get("X-Test-Decode-Interval")
        if interval is not None:
            result["interval"] = tuple(map(float, interval.split(",")))
    return result
''')
        self.write("DESIGN.md", "# Design\n")
        self.write("bench/results/validate.py", "")
        for test in ("bench/results/test_validate.py", "scripts/test_ci_gate.py"):
            self.write(test, "import unittest\nclass T(unittest.TestCase):\n    def test(self): pass\n")
        self.write("bench/test_engine_contract.py", "print('CONTRACT CHECKS: 15/15 passed')\n")
        self.write("crates/kernels/old.cu", "one\ntwo\nthree\n")
        self.write("Cargo.lock", "locked\n")
        self.write("Cargo.toml", '[workspace]\nmembers = ["crates/engine", "crates/model", "crates/h3",'
                   ' "crates/drama3", "crates/magi2", "crates/kernels", "crates/cuda-build", "crates/rdma"]\n')
        self.write("crates/engine/Cargo.toml", '[package]\nname = "fuego"\n[dependencies]\n'
                   'model = { path = "../model" }\nkernels = { path = "../kernels" }\nrdma = { path = "../rdma" }\n')
        self.write("crates/rdma/Cargo.toml", '[package]\nname = "rdma"\n')
        self.write("crates/model/Cargo.toml", '[package]\nname = "model"\n')
        self.write("crates/kernels/Cargo.toml", '[package]\nname = "kernels"\n[build-dependencies]\n'
                   'cuda-build = { path = "../cuda-build" }\n')
        self.write("crates/cuda-build/Cargo.toml", '[package]\nname = "cuda-build"\n')
        self.write("crates/h3/Cargo.toml", '[package]\nname = "fuego-h3"\n')
        self.write("crates/h3/block.cu", "block\n")
        self.write("crates/drama3/Cargo.toml", '[package]\nname = "fuego-drama3"\n')
        self.write("crates/magi2/Cargo.toml", '[package]\nname = "fuego-magi2"\n')
        for path in (
            "crates/model/src/tp.rs", "crates/model/src/muse.rs", "crates/model/src/dflash2.rs",
            "crates/model/src/engram.rs", "crates/engine/src/main.rs", "crates/engine/src/server.rs",
            "crates/engine/src/cli.rs", "crates/engine/src/saguaro.rs", "crates/engine/src/ds_server.rs",
            ".github/spark-proofs/h3.md", ".github/spark-proofs/drama3.md", ".github/spark-proofs/magi2.md",
        ):
            self.write(path, "fixture\n")
        self.write(".gitignore", "__pycache__/\n")
        self.git("init", "-q", "-b", "main")
        self.commit()
        self.git("switch", "-q", "-c", "work")
        self.receipt = self.tmp / "proof.json"

    def tool(self, name, body):
        path = self.bin / name
        path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        path.chmod(0o755)

    def write(self, name, text):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def git(self, *args):
        r = subprocess.run(["git", *args], cwd=self.repo, env=GIT_ENV, check=True, stdout=subprocess.PIPE, text=True)
        return r.stdout.strip()

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "x")

    def change(self, name="crates/kernels/new.cu", text="x\n"):
        self.write(name, text)
        self.commit()

    def serve(self, *, scenario="equal", deep=False, topology="switch", tp_size=None, saguaro=False, health_override=None):
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
        server.model = FakeServer.deep_model if deep else FakeServer.model
        server.scenario = scenario
        server.topology = topology
        server.health_override = health_override
        server.tp_size = (4 if deep else 1) if tp_size is None else tp_size
        server.saguaro = saguaro
        server.arrival_lock = threading.Lock()
        server.arrivals = 0
        server.waves = [threading.Barrier(n) for n in (2, 2, 4)]
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return ["--url", f"http://127.0.0.1:{server.server_port}"]

    def speed(self, slow=1.0, *, deep=False, topology="switch", tp_size=1, same_binary=False, **commits):
        """Arguments with a measurement of main against HEAD."""
        built = {"base": self.git("rev-parse", "main"), "head": self.git("rev-parse", "HEAD"), **commits}
        path = self.tmp / "speed.json"
        data = sessions(built, slow)
        if deep:
            for session in data:
                session.pop("saguaro")
                session.update(model=FakeServer.deep_model, tp_size=4, topology=topology, engram=True,
                               weights_checkpoint=CHECKPOINT_1214,
                               default_reasoning_effort="none", supported_reasoning_efforts=["none", "enabled"])
                if topology is None:
                    del session["topology"]
        else:
            for session in data:
                session["tp_size"] = tp_size
        mode = f"ds1214-tp4-{topology}-dspark" if deep else f"tp{tp_size}-dflash2"
        for session in data:
            if same_binary:
                session["binary_sha256"] = "a" * 64
            for sample in session["samples"] + session.get("warmup_samples", []):
                sample["decode_mode"] = mode
        path.write_text(json.dumps({"sessions": data}), encoding="utf-8")
        return ["--speed-file", str(path)]

    def run_gate(self, *args, base="main"):
        r = subprocess.run(
            ["bash", str(self.repo / "scripts/ci_spark.sh"), "--base", base, "--proof-out", str(self.receipt), *args],
            env={**GIT_ENV, "PATH": str(self.bin)}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
        )
        receipt = json.loads(self.receipt.read_text(encoding="utf-8")) if self.receipt.exists() else None
        return r.returncode, r.stdout, receipt

    def assert_refused(self, message, *args, **kw):
        code, out, receipt = self.run_gate(*args, **kw)
        self.assertEqual((code, receipt), (2, None), out)
        self.assertIn(message, out)

    def assert_incomplete(self, missing, *args):
        code, out, receipt = self.run_gate(*args)
        self.assertEqual((code, receipt["overall_status"], receipt["missing_gates"]), (1, "INCOMPLETE", missing), out)
        self.assertEqual(receipt["verified_models"], [])
        self.assertIn("INCOMPLETE", out)
        self.assertNotIn("GATES PASSED", out)
        return receipt

    def test_all_gates_pass(self):
        self.change()
        code, out, receipt = self.run_gate(*self.serve(), "--profile", "muse1", *self.speed())
        self.assertEqual((code, receipt["overall_status"]), (0, "PASSED"), out)
        self.assertEqual(receipt["verified_models"], ["muse"])
        self.assertEqual(receipt["engine_contract_suite"], "passed (15/15)")
        parity = receipt["exact_ar_parity"]
        self.assertIn("passed (C=1 contexts", parity)
        self.assertIn("one draft request per prompt (tp1-dflash2)", parity)
        self.assertIn("decode boundaries 2048; shared prefill chunk 1024; draft-history prefill cutoff 2048", parity)
        self.assertIn("C=2 measured, not required: 4 of 4 texts equal; C=4 measured, not required: 4 of 4 texts equal",
                      parity)
        self.assertIn("default EOS 5/5 equal (up to 64 tokens); matching pairs: 1 stopped naturally, 4 reached the cap",
                      parity)
        self.assertIn("quality sentinel, 24 short tasks: alone 24/24, four at a time 24/24", parity)
        self.assertIn("passed (head against base, 5 workloads", receipt["decode_speed_check"])
        self.assertNotIn("max_drop_pct", receipt)

    def test_parity_accepts_real_speculative_mode_tags_on_higher_tiers(self):
        self.change()
        # Literal mode tags from the published muse2 and deep4-switch SSE speed artifacts.
        for profile, tp_size, deep, mode in (("muse2", 2, False, "tp2-dflash2"),
                                            ("deep4-switch", 4, True, "ds1214-tp4-switch-dspark")):
            with self.subTest(profile=profile):
                code, out, receipt = self.run_gate(*self.serve(tp_size=tp_size, deep=deep), "--profile", profile,
                                                   *self.speed(tp_size=tp_size, deep=deep))
                self.assertEqual((code, receipt["verified_profiles"]), (0, [profile]), out)
                self.assertIn(f"one draft request per prompt ({mode})", receipt["exact_ar_parity"])

    def test_tp2_parity_refuses_wrong_ranks_in_each_witness(self):
        self.change()
        for scenario, seen in (("chat-tp1", "tp1-ar"), ("solo-chat-tp1", "tp1-dflash2"),
                               ("batch-chat-tp1", "tp1-dflash2-batch2a2")):
            with self.subTest(scenario=scenario):
                code, out, receipt = self.run_gate(*self.serve(tp_size=2, scenario=scenario),
                                                   "--profile", "muse2", *self.speed(tp_size=2))
                self.assertEqual((code, receipt["verified_profiles"]), (1, []), out)
                self.assertTrue(receipt["decode_speed_check"].startswith("passed"), out)
                self.assertIn(f"expected setup tp2, observed {seen}", receipt["exact_ar_parity"])

    def test_batch_parity_allows_server_fallback_peers_but_still_proves_width(self):
        self.change()
        for profile, tp_size, deep in (("muse1", 1, False), ("muse2", 2, False), ("deep4-switch", 4, True)):
            with self.subTest(profile=profile):
                code, out, receipt = self.run_gate(*self.serve(tp_size=tp_size, deep=deep, scenario="batch-paths"),
                                                   "--profile", profile, *self.speed(tp_size=tp_size, deep=deep))
                self.assertEqual((code, receipt["verified_profiles"]), (0, [profile]), out)
                self.assertIn("C=2 measured, not required: 4 of 4 texts equal", receipt["exact_ar_parity"])
                self.assertIn("default EOS 5/5 equal", receipt["exact_ar_parity"])

    def test_tp2_parity_refuses_saguaro_witnesses(self):
        self.change()
        for scenario, detail in (("eos-saguaro", "prompt 1"), ("batch-peer-saguaro", "group 1 batch coverage failed"),
                                 ("quality-saguaro", "C=1 quality task 1 incomplete")):
            with self.subTest(scenario=scenario):
                code, out, receipt = self.run_gate(*self.serve(tp_size=2, scenario=scenario),
                                                   "--profile", "muse2", *self.speed(tp_size=2))
                self.assertEqual((code, receipt["verified_profiles"]), (1, []), out)
                self.assertIn(f"{detail}: unexpected decode mode tp2-saguaro", receipt["exact_ar_parity"])
                self.assertTrue(receipt["decode_speed_check"].startswith("passed"), out)

    def test_speed_thinking_options_can_expand_only_on_head(self):
        self.change()

        def new_live_options(server, health):
            health["supported_reasoning_efforts"].append("auto")
            health["default_reasoning_effort"] = "auto"
            return True

        for mismatch, expected in ((None, None), ("base", "base speed session must report supported Thinking Off"),
                                   ("head", "head speed session supported_reasoning_efforts")):
            with self.subTest(mismatch=mismatch):
                speed = self.speed()
                path = Path(speed[1])
                data = json.loads(path.read_text(encoding="utf-8"))
                for session in data["sessions"]:
                    if session["build"] == "head":
                        session["default_reasoning_effort"] = "auto"
                        if mismatch != "head":
                            session["supported_reasoning_efforts"].append("auto")
                        else:
                            session["supported_reasoning_efforts"] = ["none", "auto"]
                    if session["build"] == "base" and mismatch == "base":
                        session["supported_reasoning_efforts"].remove("none")
                path.write_text(json.dumps(data), encoding="utf-8")
                code, out, receipt = self.run_gate(*self.serve(health_override=new_live_options),
                                                   "--profile", "muse1", *speed)
                self.assertEqual((code, receipt["verified_profiles"]), (1, []) if expected else (0, ["muse1"]), out)
                if expected:
                    self.assertIn(expected, out)

    def test_repeat_ar_that_differs_late_fails_at_its_context(self):
        self.change()
        code, out, receipt = self.run_gate(*self.serve(scenario="late-repeat", deep=True),
                                           "--profile", "deep4-switch", *self.speed(deep=True))
        parity = receipt["exact_ar_parity"]
        self.assertEqual(code, 1, out)
        self.assertIn("decode boundaries 128, 512, 1025", parity)
        self.assertIn("prompt 1 repeat AR: first difference at context ~1097", parity)

    def test_deepseek_cannot_prove_boundaries_without_live_attention_geometry(self):
        self.change()
        code, out, receipt = self.run_gate(*self.serve(scenario="no-attention", deep=True),
                                           "--profile", "deep4-switch", *self.speed(deep=True))
        self.assertEqual(code, 1, out)
        self.assertIn("DeepSeek /health did not report the loaded attention geometry", receipt["exact_ar_parity"])

    def test_late_speculative_only_difference_fails(self):
        self.change()
        code, out, receipt = self.run_gate(*self.serve(scenario="spec-only", deep=True),
                                           "--profile", "deep4-switch", *self.speed(deep=True))
        self.assertEqual(code, 1, out)
        self.assertIn("prompt 1 spec vs AR: first difference at context ~1097", receipt["exact_ar_parity"])
        self.assertNotIn("repeat AR:", receipt["exact_ar_parity"])

    def test_four_request_difference_is_measured_but_not_required(self):
        self.change()
        code, out, receipt = self.run_gate(*self.serve(scenario="c4-only"), "--profile", "muse1", *self.speed())
        self.assertEqual(code, 0, out)
        parity = receipt["exact_ar_parity"]
        self.assertIn("C=2 measured, not required: 4 of 4 texts equal", parity)
        self.assertIn("C=4 measured, not required: 0 of 4 texts equal: group 1 prompt 1: first difference at context",
                      parity)

    def test_standalone_quality_does_not_count_its_warmup_as_an_answer(self):
        result = subprocess.run(
            [sys.executable, "scripts/spark_parity.py", *self.serve(scenario="quality-only"),
             "--model", FakeServer.model, "--quality-only"],
            cwd=self.repo, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, (result.stdout, result.stderr))
        self.assertIn("quality\tpassed\tquality sentinel, 24 short tasks: alone 24/24, four at a time 24/24",
                      result.stdout)
        self.assertIn("(uncounted)", result.stdout)

    def test_quality_limit_and_unscorable_responses(self):
        self.change()
        for scenario, expected, scores in (
            ("quality-one-loss", 0, "alone 24/24, four at a time 23/24"),
            ("quality-prefill-stop", 0, "alone 23/24, four at a time 24/24"),
            ("quality-two-loss", 1, "alone 24/24, four at a time 22/24"),
            ("quality-stop-at-budget", 1, "alone 24/24, four at a time 22/24"),
            ("quality-unsupported-form", 1, "alone 24/24, four at a time 22/24"),
            ("quality-low", 1, "alone 21/24, four at a time 21/24"),
        ):
            with self.subTest(scenario=scenario):
                code, out, receipt = self.run_gate(*self.serve(scenario=scenario), "--profile", "muse1", *self.speed())
                self.assertEqual(code, expected, out)
                self.assertIn(scores, receipt["exact_ar_parity"])
                if scenario == "quality-one-loss":
                    self.assertIn('task 1 C=4 expected 405: other form or number; last line ""', receipt["exact_ar_parity"])
                if scenario == "quality-stop-at-budget":
                    for task in ("task 1 C=4 expected 405", "task 2 C=4 expected 833"):
                        self.assertIn(f"{task}: cut off at the budget", receipt["exact_ar_parity"])
                if scenario == "quality-two-loss":
                    self.assertIn("task 1 C=4 expected 405: cut off at the budget", receipt["exact_ar_parity"])
                    self.assertIn('task 2 C=4 expected 833: other form or number; last line "The answer is 833. Check 2."',
                                  receipt["exact_ar_parity"])

    def test_quality_sentinel_requires_server_success_and_verified_c4(self):
        self.change()
        for scenario, detail in (
            ("quality-http-error", "HTTP 503"),
            ("quality-zero-visible", "C=1 quality task 1 incomplete: inconsistent completion: visible count 0, generated 12"),
            ("quality-zero-rounds", "C=1 quality task 1 incomplete: inconsistent completion: zero generated tokens with 1 rounds"),
            ("quality-invalid-prefill-stop", "incomplete comparison: generated 0/256 tokens with finish_reason='length'"),
            ("quality-width3", "C=4 quality group 1 incomplete: server did not prove draft acceptance at speculative batch width 4"),
        ):
            with self.subTest(scenario=scenario):
                code, out, receipt = self.run_gate(*self.serve(scenario=scenario), "--profile", "muse1", *self.speed())
                self.assertEqual(code, 1, out)
                self.assertEqual(receipt["overall_status"], "INCOMPLETE")
                self.assertIn(detail, receipt["exact_ar_parity"])

    def test_quality_requires_generated_evidence_for_visible_answers_but_allows_empty_stops(self):
        self.change()
        for deep, profile in ((False, "muse1"), (True, "deep4-switch")):
            with self.subTest(profile=profile):
                code, out, receipt = self.run_gate(*self.serve(scenario="quality-zero-count", deep=deep),
                                                   "--profile", profile, *self.speed(deep=deep))
                self.assertEqual(code, 1, out)
                self.assertIn("C=4 quality group 1 incomplete: inconsistent completion: visible count 0, generated 0",
                              receipt["exact_ar_parity"])
        code, out, receipt = self.run_gate(*self.serve(scenario="quality-prefill-stop", deep=True),
                                           "--profile", "deep4-switch", *self.speed(deep=True))
        self.assertEqual(code, 0, out)
        self.assertIn("alone 24/24, four at a time 23/24", receipt["exact_ar_parity"])

    def test_quality_incomplete_group_keeps_previously_scored_misses(self):
        self.change()
        code, out, receipt = self.run_gate(*self.serve(scenario="quality-partial"), "--profile", "muse1", *self.speed())
        self.assertEqual(code, 1, out)
        self.assertEqual(receipt["overall_status"], "INCOMPLETE")
        detail = receipt["exact_ar_parity"]
        self.assertIn("C=4 quality group 2 incomplete: /v1/chat/completions: HTTP 503", detail)
        self.assertIn('task 1 C=1 expected 405: other form or number; last line "1"', detail)
        self.assertIn('task 2 C=4 expected 833: other form or number; last line "1"', detail)

    def test_quality_requires_acceptance_at_width_not_just_any_round(self):
        self.change()
        for deep, profile, mode in (
            (False, "muse1", "tp1-dflash2-batch4a1"),
            (True, "deep4-switch", "ds1214-tp4-switch-bdspark4a1"),
        ):
            with self.subTest(profile=profile):
                code, out, receipt = self.run_gate(*self.serve(scenario="quality-narrower-acceptance", deep=deep),
                                                   "--profile", profile, *self.speed(deep=deep))
                self.assertEqual(code, 1, out)
                self.assertIn(f"draft acceptance at speculative batch width 4: {mode}", receipt["exact_ar_parity"])

    def test_normally_stopping_early_fails_even_with_forced_length_parity(self):
        self.change()
        code, out, receipt = self.run_gate(*self.serve(scenario="eos-only"), "--profile", "muse1", *self.speed())
        self.assertEqual(code, 1, out)
        self.assertIn("default EOS 4/5 equal (up to 64 tokens); matching pairs: 0 stopped naturally, "
                      "4 reached the cap: prompt 1: first difference",
                      receipt["exact_ar_parity"])

    def test_short_eos_uses_generated_budget_and_stop_counts(self):
        self.change()
        for scenario, expected, detail in (
            ("eos-short-cap", 1, "3 reached the cap: prompt 2: incomplete comparison: generated 63/64"),
            ("eos-hidden-cap", 0, "1 stopped naturally, 4 reached the cap"),
            ("eos-stop-at-cap", 0, "1 stopped naturally, 4 reached the cap"),
            ("eos-generated-difference", 1, "3 reached the cap: prompt 2: stop or token count differs"),
        ):
            with self.subTest(scenario=scenario):
                code, out, receipt = self.run_gate(*self.serve(scenario=scenario), "--profile", "muse1", *self.speed())
                self.assertEqual(code, expected, out)
                self.assertIn(detail, receipt["exact_ar_parity"])

    def test_batch_width_does_not_replace_overlapping_intervals(self):
        self.change()
        code, out, receipt = self.run_gate(*self.serve(scenario="no-overlap"), "--profile", "muse1", *self.speed())
        self.assertEqual((code, receipt["verified_profiles"]), (1, []), out)
        self.assertIn("decode streams did not all overlap", receipt["exact_ar_parity"])

    def test_overlapping_muse_requests_do_not_prove_speculative_batch_width(self):
        self.change()
        for scenario, width, mode in (("no-batch", 2, "tp1-dflash2"),
                                      ("c4-width3", 4, "tp1-dflash2-batch3a3"),
                                      ("earlier-width4", 4, "tp1-dflash2-batch3a4")):
            with self.subTest(scenario=scenario):
                code, out, receipt = self.run_gate(*self.serve(scenario=scenario), "--profile", "muse1", *self.speed())
                self.assertEqual(code, 1, out)
                self.assertIn(f"draft acceptance at speculative batch width {width}: {mode}", receipt["exact_ar_parity"])

    def test_live_identity_is_rechecked_after_the_suites(self):
        self.change()
        marker = self.tmp / "build-completed"
        self.tool("cargo", f': > "{marker}"')
        for change, expected in (("ring", "needs topology 'switch'"),
                                 ("limit", "live /health changed during the gate: prefill_chunk_tokens"),
                                 ("unreachable", "HTTP 503")):
            with self.subTest(change=change):
                marker.unlink(missing_ok=True)

                def after_build(server, health):
                    built = marker.is_file()
                    if change == "ring" and built:
                        server.topology = health["topology"] = "ring"
                    if change == "limit":
                        health["prefill_chunk_tokens"] = 4096 if built else 5632
                    return change != "unreachable" or server.arrivals < 27

                url = self.serve(deep=True, health_override=after_build)
                code, out, receipt = self.run_gate(*url, "--profile", "deep4-switch", *self.speed(deep=True))
                self.assertEqual((code, receipt["overall_status"], receipt["verified_profiles"]),
                                 (1, "INCOMPLETE", []), out)
                if change == "ring":
                    self.assertIn("expected setup ds1214-tp4-switch, observed ds1214-tp4-ring-ar",
                                  receipt["exact_ar_parity"])
                else:
                    self.assertTrue(receipt["exact_ar_parity"].startswith("passed"), out)
                self.assertIn(expected, receipt["live_server_identity"])

    def test_omitting_topology_cannot_accept_a_live_or_measured_topology(self):
        path = "spark-tiers.toml"
        policy = (self.repo / path).read_text(encoding="utf-8")
        self.main_change(path, policy.replace(', topology = "switch"', ""))
        self.git("merge", "-q", "--ff-only", "main")
        self.change()
        self.assert_refused("expected no topology report", *self.serve(deep=True, topology="ring"),
                            "--profile", "deep4-switch", *self.speed(deep=True))
        code, out, receipt = self.run_gate(*self.serve(deep=True, topology=None), "--profile", "deep4-switch",
                                           *self.speed(deep=True))
        self.assertEqual((code, receipt["verified_profiles"]), (1, []), out)
        self.assertIn("speed session reports 'switch'", out)

    def test_switch_profile_refuses_wrong_or_missing_live_topology(self):
        self.change()
        for topology in ("ring", "unknown", None):
            with self.subTest(topology=topology):
                self.assert_refused(f"needs topology 'switch'", *self.serve(deep=True, topology=topology),
                                    "--profile", "deep4-switch", *self.speed(deep=True))

    def test_switch_profile_requires_switch_speed_sessions(self):
        self.change()
        for topology in ("ring", None):
            with self.subTest(topology=topology):
                code, out, receipt = self.run_gate(*self.serve(deep=True), "--profile", "deep4-switch",
                                                   *self.speed(deep=True, topology=topology))
                self.assertEqual((code, receipt["verified_profiles"]), (1, []), out)
                self.assertIn("needs topology 'switch'", out)

    def test_saguaro_cannot_count_as_plain_muse(self):
        self.change()
        for rank, worker in ((1, True), (2, True), (1, None)):
            with self.subTest(rank=rank, saguaro=worker):
                self.receipt.unlink(missing_ok=True)
                self.assert_refused("needs saguaro False", *self.serve(tp_size=rank, saguaro=worker),
                                    "--profile", f"muse{rank}", *self.speed())

    def test_saguaro_cannot_count_in_speed_session(self):
        self.change()
        speed = self.speed()
        path = Path(speed[1])
        data = json.loads(path.read_text(encoding="utf-8"))
        data["sessions"][-1]["saguaro"] = True
        path.write_text(json.dumps(data), encoding="utf-8")
        code, out, receipt = self.run_gate(*self.serve(), "--profile", "muse1", *speed)
        self.assertEqual((code, receipt["verified_profiles"]), (1, []), out)
        self.assertIn("base speed session", out)
        self.assertIn("needs saguaro False", out)

    def test_switch_live_server_must_report_the_attested_checkpoint(self):
        self.change()
        for scenario in ("no-checkpoint", "1017"):
            with self.subTest(scenario=scenario):
                self.assert_refused("needs weights_checkpoint", *self.serve(deep=True, scenario=scenario),
                                    "--profile", "deep4-switch")

    def test_switch_speed_session_must_match_engram_and_checkpoint(self):
        self.change()
        for key, value in (("engram", False), ("weights_checkpoint", "fixture-1017"), ("weights_checkpoint", None)):
            with self.subTest(key=key, value=value):
                speed = self.speed(deep=True)
                path = Path(speed[1])
                data = json.loads(path.read_text(encoding="utf-8"))
                data["sessions"][-1][key] = value
                path.write_text(json.dumps(data), encoding="utf-8")
                code, out, receipt = self.run_gate(*self.serve(deep=True), "--profile", "deep4-switch", *speed)
                self.assertEqual((code, receipt["verified_profiles"]), (1, []), out)
                self.assertIn(f"needs {key}", out)

    def test_dspark_speed_requires_observed_speculation(self):
        self.change()
        for value in (None, "ds1214-tp4-switch-ar"):
            with self.subTest(mode=value):
                speed = self.speed(deep=True)
                path = Path(speed[1])
                data = json.loads(path.read_text(encoding="utf-8"))
                data["sessions"][-1]["samples"][0]["decode_mode"] = value
                path.write_text(json.dumps(data), encoding="utf-8")
                code, out, receipt = self.run_gate(*self.serve(deep=True), "--profile", "deep4-switch", *speed)
                self.assertEqual((code, receipt["verified_profiles"]), (1, []), out)
                self.assertIn("needs decode_mode", out)

    def test_switch_speed_session_context_must_match_live(self):
        self.change()
        speed = self.speed(deep=True)
        path = Path(speed[1])
        data = json.loads(path.read_text(encoding="utf-8"))
        data["sessions"][-1]["max_model_len"] = 40960
        path.write_text(json.dumps(data), encoding="utf-8")
        code, out, receipt = self.run_gate(*self.serve(deep=True), "--profile", "deep4-switch", *speed)
        self.assertEqual((code, receipt["verified_profiles"]), (1, []), out)
        self.assertIn("max_model_len 40960 differs from live /health 36864", out)

    def test_deepseek_uses_accepted_width_even_if_the_batch_has_shrunk(self):
        self.change()
        for scenario, expected, detail in (
            ("earlier-width4", 0, "C=4 measured, not required: 4 of 4 texts equal"),
            ("c4-width3", 1, "draft acceptance at speculative batch width 4: ds1214-tp4-switch-bdspark3a3"),
        ):
            with self.subTest(scenario=scenario):
                code, out, receipt = self.run_gate(*self.serve(scenario=scenario, deep=True),
                                                   "--profile", "deep4-switch", *self.speed(deep=True))
                self.assertEqual(code, expected, out)
                self.assertIn(detail, receipt["exact_ar_parity"])
                if expected == 0:
                    self.assertEqual(receipt["verified_profiles"], ["deep4-switch"])
                    self.assertEqual(receipt["server_profile"]["topology"], "switch")
                    self.assertEqual(receipt["server_profile"]["topology_check"], "switch (observed)")

    def test_deepseek_prefill_token_is_not_an_accepted_batch_draft(self):
        self.change()
        code, out, receipt = self.run_gate(*self.serve(scenario="no-batch-accepts", deep=True),
                                           "--profile", "deep4-switch", *self.speed(deep=True))
        self.assertEqual(code, 1, out)
        self.assertIn("batch coverage failed: server did not prove draft acceptance at speculative batch width 2",
                      receipt["exact_ar_parity"])

    def smb_metadata(self):
        path = self.tmp / "smb-meta.json"
        path.write_text(json.dumps({
            "hardware": "fixture Spark", "topology": "single", "model": "fixture model", "model_revision": "fixture rev",
            "quantisation": "FP4", "kv_cache_dtype": "BF16", "serving_engine": "Fuego",
            "context_limit": 36864, "competing_traffic": "none",
        }), encoding="utf-8")
        return path

    def test_smb_metadata_is_required_before_any_gate(self):
        path = self.tmp / "smb-meta.json"
        required = ("hardware, topology, model, model_revision, quantisation, "
                    "kv_cache_dtype, serving_engine, context_limit, competing_traffic")
        for value, error in (
            (None, "--sparkmodelbench requires --smb-metadata FILE"),
            ('{"hardware":"Spark","engine":"Fuego","name":"trial"}', "--smb-metadata is missing: topology, model"),
            ("[", "--smb-metadata must be readable, valid JSON"),
            ("[]", "--smb-metadata must contain a JSON object"),
        ):
            with self.subTest(error=error):
                args = ["--sparkmodelbench", "--url", "http://127.0.0.1:1", "--profile", "muse1"]
                if value is not None:
                    path.write_text(value, encoding="utf-8")
                    args += ["--smb-metadata", str(path)]
                code, out, receipt = self.run_gate(*args)
                self.assertEqual((code, receipt), (2, None), out)
                self.assertIn(error, out)
                self.assertIn(f"Required JSON fields: {required}", out)
                self.assertNotIn("CI Gate", out)

    def test_smb_checkout_must_exist_before_any_gate(self):
        path = self.smb_metadata()
        missing = self.tmp / "missing-checkout"
        code, out, receipt = self.run_gate("--sparkmodelbench", "--url", "http://127.0.0.1:1", "--profile", "muse1",
                                           "--smb-dir", str(missing), "--smb-metadata", str(path))
        self.assertEqual((code, receipt), (2, None), out)
        self.assertIn("--smb-dir must be an existing SparkModelBench checkout with run.py", out)
        self.assertNotIn("CI Gate", out)
        self.assertFalse(missing.exists())

    def test_smb_runs_the_pinned_checkout_and_records_needles_as_measurement(self):
        self.change()
        origin, smb = self.tmp / "smb-origin", self.tmp / "smb"
        origin.mkdir()
        runner = origin / "run.py"
        runner.write_text(
            "import json, sys\nfrom pathlib import Path\n"
            "meta = Path(sys.argv[sys.argv.index('--metadata') + 1])\n"
            "assert json.loads(meta.read_text())['serving_engine'] == 'Fuego'\n"
            "print('Needles: 6/12')\n", encoding="utf-8")
        self.git("-C", str(origin), "init", "-q", "-b", "main")
        self.git("-C", str(origin), "add", "run.py")
        self.git("-C", str(origin), "commit", "-qm", "approved runner")
        approved = self.git("-C", str(origin), "rev-parse", "HEAD")
        self.git("clone", "-q", str(origin), str(smb))
        runner.write_text("raise SystemExit('unexpected runner update')\n", encoding="utf-8")
        self.git("-C", str(origin), "commit", "-qam", "newer incompatible runner")
        self.assertNotEqual(self.git("-C", str(origin), "rev-parse", "HEAD"), approved)

        options = ["--sparkmodelbench", "--smb-dir", str(smb), "--smb-metadata", str(self.smb_metadata())]
        code, out, receipt = self.run_gate("--url", "http://127.0.0.1:1", *options, "--smb-out", str(smb))
        self.assertEqual((code, receipt), (2, None), out)
        self.assertIn("--smb-out must not overwrite either checkout or the metadata", out)
        self.assertNotIn("CI Gate", out)

        code, out, receipt = self.run_gate(*self.serve(), "--profile", "muse1", *self.speed(), *options,
                                           "--smb-out", str(self.tmp / "smb-out"), "--smb-lanes", "needles")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.git("-C", str(smb), "rev-parse", "HEAD"), approved)
        self.assertIn(f"SparkModelBench checkout: {approved}", out)
        self.assertIn(f"- Sparkmodelbench: `passed (runner completed: needles; commit {approved})`", out)
        self.assertIn("Needles: 6/12", out)
        self.assertEqual(receipt["sparkmodelbench"], f"passed (runner completed: needles; commit {approved})")
        self.assertEqual(receipt["needles"], "measured (no base comparison or quality threshold)")

    def test_smb_runs_only_committed_runner_inputs(self):
        self.change()
        for hidden in ("assume-unchanged", "ignored module"):
            with self.subTest(hidden=hidden):
                self.receipt.unlink(missing_ok=True)
                smb = self.tmp / ("smb-" + hidden.replace(" ", "-"))
                smb.mkdir()
                runner = smb / "run.py"
                runner.write_text(
                    "from pathlib import Path\n"
                    "try:\n    import local_override\nexcept ModuleNotFoundError:\n    pass\n"
                    "print('Runner path:', Path(__file__).parent)\n"
                    "print('committed runner completed')\n", encoding="utf-8")
                self.git("-C", str(smb), "init", "-q", "-b", "main")
                self.git("-C", str(smb), "add", "run.py")
                self.git("-C", str(smb), "commit", "-qm", "approved runner")
                if hidden == "assume-unchanged":
                    self.git("-C", str(smb), "update-index", "--assume-unchanged", "run.py")
                    runner.write_text("print('unapproved runner completed')\n", encoding="utf-8")
                else:
                    (smb / ".git/info/exclude").write_text("local_override.py\n", encoding="utf-8")
                    (smb / "local_override.py").write_text("print('unapproved import completed')\n", encoding="utf-8")
                self.assertEqual(self.git("-C", str(smb), "status", "--porcelain"), "")

                code, out, receipt = self.run_gate(
                    *self.serve(), "--profile", "muse1", *self.speed(), "--sparkmodelbench", "--smb-dir", str(smb),
                    "--smb-metadata", str(self.smb_metadata()), "--smb-out", str(self.tmp / "smb-out"),
                )
                self.assertEqual((code, receipt["overall_status"]), (0, "PASSED"), out)
                self.assertIn("\ncommitted runner completed\n", out)
                self.assertNotIn("unapproved", out)
                staged = Path(re.search(r"^Runner path: (.+)$", out, re.M)[1])
                self.assertNotEqual(staged, smb)
                self.assertFalse(staged.exists(), out)

    def test_smb_refuses_missing_gitlink_before_live_gates(self):
        smb = self.tmp / "smb"
        smb.mkdir()
        (smb / "run.py").write_text("raise SystemExit('must not start')\n", encoding="utf-8")
        self.git("-C", str(smb), "init", "-q", "-b", "main")
        self.git("-C", str(smb), "add", "run.py")
        self.git("-C", str(smb), "commit", "-qm", "runner")
        self.git("-C", str(smb), "update-index", "--add", "--cacheinfo",
                 "160000,aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa,upstream/missing")
        self.git("-C", str(smb), "commit", "-qm", "pin dependency")
        (smb / "upstream/missing").mkdir(parents=True)
        code, out, receipt = self.run_gate("--url", "http://127.0.0.1:1", "--profile", "muse1", "--sparkmodelbench",
                                           "--smb-dir", str(smb), "--smb-metadata", str(self.smb_metadata()),
                                           "--smb-out", str(self.tmp / "smb-out"))
        self.assertEqual((code, receipt), (2, None), out)
        self.assertIn("upstream/missing at aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", out)
        self.assertNotIn("CI Gate", out)

    def test_smb_preserves_existing_output(self):
        output = self.tmp / "smb-out"
        output.mkdir()
        (output / "evidence").write_text("previous receipt", encoding="utf-8")
        smb = self.tmp / "smb"
        smb.mkdir()
        (smb / "run.py").write_text("print('runner ran')\n", encoding="utf-8")
        self.git("-C", str(smb), "init", "-q", "-b", "main")
        self.git("-C", str(smb), "add", "run.py")
        self.git("-C", str(smb), "commit", "-qm", "approved runner")
        self.change()
        code, out, receipt = self.run_gate(
            *self.serve(), "--profile", "muse1", *self.speed(), "--sparkmodelbench", "--smb-dir", str(smb),
            "--smb-metadata", str(self.smb_metadata()), "--smb-out", str(output),
        )
        self.assertEqual((code, receipt), (2, None), out)
        self.assertIn("--smb-out must be a new path (does not exist)", out)
        self.assertNotIn("CI Gate", out)
        self.assertEqual((output / "evidence").read_text(encoding="utf-8"), "previous receipt")

    def test_speed_needs_a_measurement_of_these_builds(self):
        self.change()

        def server():
            return [*self.serve(), "--profile", "muse1"]

        self.assert_refused("not found", *server(), "--speed-file", str(self.tmp / "missing.json"))
        self.assert_incomplete(["speed: not run"], *server())
        head = self.git("rev-parse", "HEAD")[:12]
        old = self.speed(head="c" * 40)
        self.assert_incomplete([f"speed: inconclusive (head was measured at cccccccccccc, this run needs {head})"], *server(), *old)
        (self.tmp / "speed.json").write_text("{}", encoding="utf-8")
        self.assert_incomplete(["speed: failed (check stopped with an error, see log)"], *server(), *old)

    def test_speed_base_is_the_merge_base(self):
        self.change()
        speed = self.speed()
        self.git("switch", "-q", "main")
        self.change("later.txt")
        self.git("switch", "-q", "work")
        code, out, _ = self.run_gate(*self.serve(), "--profile", "muse1", *speed)
        self.assertEqual(code, 0, out)

    def test_no_cargo_no_server(self):
        self.change()
        (self.bin / "cargo").unlink()
        self.assert_incomplete(["cargo: not run", "contract/parity/speed: not run against muse1"])

    def test_no_nvcc(self):
        self.change()
        (self.bin / "nvcc").unlink()
        self.assert_incomplete(["cargo: not run"], *self.serve(), "--profile", "muse1", *self.speed())

    def test_failures_are_all_reported(self):
        self.tool("cargo", "exit 1")
        self.change("bench/test_engine_contract.py", "print('CONTRACT CHECKS: 13/15 passed')\nraise SystemExit(1)\n")
        slow = "; ".join(
            f"{name} 50.25 -> 45.23 tok/s (-10.0%); {name} 9.45 -> 8.50 rounds/s (-10.0%)" for name, _, _ in spark_speed.WORKLOADS
        )
        receipt = self.assert_incomplete(
            ["cargo: failed (see log)", "contract: failed (13/15)", f"speed: failed ({slow}; limit -2%)"],
            *self.serve(), "--profile", "muse1", *self.speed(slow=0.9),
        )
        self.assertTrue(receipt["exact_ar_parity"].startswith("passed ("))

    def test_contract_suite_without_summary(self):
        self.change("bench/test_engine_contract.py", "")
        self.assert_incomplete(["contract: failed (suite stopped before its summary)"], *self.serve(), "--profile", "muse1", *self.speed())

    def test_skip_flags(self):
        self.change()
        server = self.serve()
        self.assert_incomplete(["parity: not run", "speed: not run"], *server, "--profile", "muse1", "--skip-regression")
        self.assert_incomplete(["cargo: not run"], *server, "--profile", "muse1", "--skip-cargo", *self.speed())

    def test_max_drop_pct_is_recorded(self):
        self.change()
        code, out, receipt = self.run_gate(*self.serve(), "--profile", "muse1", *self.speed(slow=0.8), "--max-drop-pct", "50")
        self.assertEqual((code, receipt["max_drop_pct"]), (0, 50.0), out)
        self.assertIn("non-default `--max-drop-pct 50`", out)

    def test_bad_arguments(self):
        self.change()
        server = self.serve()
        self.assert_refused("--url needs --profile", *server)
        self.assert_refused("unknown --profile 'muse11'", *server, "--profile", "muse11")
        self.assert_refused("needs tp_size 2, but /health reports 1", *server, "--profile", "muse2")
        self.assert_refused("--max-drop-pct", *server, "--profile", "muse1", "--max-drop-pct", "nan")

    def test_dirty_tree(self):
        self.change()
        self.write("untracked.txt", "x")
        self.assert_refused("uncommitted")
        self.assert_incomplete(["clean commit: 1 uncommitted files"], *self.serve(), "--profile", "muse1", "--allow-dirty", *self.speed())

    def scope(self, gate=None):
        output = subprocess.check_output(
            [sys.executable, "-I", str(gate or self.repo / "scripts/ci_gate.py"), "scope", "--base", "main"],
            cwd=self.repo, env=GIT_ENV, text=True,
        )
        return json.loads(output)

    def assert_scope(self, name, models, proof=None, gate=None):
        result = self.scope(gate)
        self.assertEqual((result["scope"], result["required_models"], result.get("required_crate_proof")),
                         (name, models, proof))

    def test_drama3_only_and_markdown(self):
        self.change("crates/drama3/src/engine.rs")
        self.change("docs/decision-rights.md")
        proof = ".github/spark-proofs/drama3.md"
        self.assert_scope("drama3-only", [], proof)
        self.change("crates/h3/block.cu")
        result = self.scope()
        self.assertEqual((result["required_profiles"], result["required_crate_proofs"]),
                         ([], [".github/spark-proofs/h3.md", ".github/spark-proofs/drama3.md"]))

    def test_magi2_only_and_markdown(self):
        self.change("crates/magi2/cuda/magi2_attention.cu")
        self.change("docs/magi2.md")
        self.assert_scope("magi2-only", [], ".github/spark-proofs/magi2.md")

    def test_h3_only_and_markdown_with_unrelated_server_build_dep(self):
        self.change("crates/h3/build.rs")
        proof = ".github/spark-proofs/h3.md"
        self.assert_scope("h3-only", [], proof)
        self.change("DESIGN.md")
        trusted = self.tmp / "base_gate.py"
        trusted.write_text(self.git("show", "main:scripts/ci_gate.py") + "\n", encoding="utf-8")
        self.assert_scope("h3-only", [], proof, gate=trusted)
        self.assert_refused(f"use the DGX Spark proof in {proof}")

    def test_h3_mixed_changes_stay_shared(self):
        for path in ("crates/kernels/old.cu", "Cargo.lock", "Cargo.toml", "crates/new_crate/src/lib.rs"):
            with self.subTest(path=path):
                self.git("reset", "-q", "--hard", "main")
                self.change("crates/h3/block.cu")
                self.change(path)
                self.assert_scope("shared", BOTH)

    def test_harness_and_isolated_changes_require_both_proof_types(self):
        for path in ("bench/TESTING_PROTOCOL.md", "scripts/eval_broad.py"):
            with self.subTest(path=path):
                self.git("reset", "-q", "--hard", "main")
                self.change("crates/h3/block.cu")
                self.change(path)
                result = self.scope()
                self.assertEqual((result["required_profiles"], result["required_crate_proofs"]),
                                 (["muse1"], [".github/spark-proofs/h3.md"]))

    def test_h3_rename_and_delete_use_both_sides_of_the_diff(self):
        self.git("mv", "crates/kernels/old.cu", "crates/h3/moved.cu")
        self.commit()
        self.assert_scope("shared", BOTH)
        self.git("reset", "-q", "--hard", "main")
        self.git("rm", "crates/h3/block.cu")
        self.commit()
        self.assert_scope("h3-only", [], ".github/spark-proofs/h3.md")
        self.git("rm", "crates/h3/Cargo.toml")
        self.commit()
        self.assert_scope("shared", BOTH)

    def test_committed_server_edges_disable_h3_scope(self):
        direct = ("crates/engine/Cargo.toml", '[dev-dependencies]\nfilm = { path = "../h3", package = "fuego-h3" }\n')
        indirect = ("crates/model/Cargo.toml",
                    '[target."cfg(target_arch = \\"aarch64\\")".build-dependencies]\nfilm = { workspace = true }\n')
        optional = ("crates/model/Cargo.toml",
                    '[dependencies]\nfilm = { path = "../h3", package = "fuego-h3", optional = true }\n')
        unresolved = ("crates/model/Cargo.toml", '[dependencies]\nmissing = { path = "../absent" }\n')
        for path, edge in (direct, indirect, optional, unresolved):
            with self.subTest(edge=edge):
                original = self.git("rev-parse", "main")
                baseline = (self.repo / path).read_text(encoding="utf-8")
                if edge == indirect[1]:
                    workspace = (self.repo / "Cargo.toml").read_text(encoding="utf-8")
                    self.write("Cargo.toml", workspace + '[workspace.dependencies]\n'
                               'film = { path = "crates/h3", package = "fuego-h3" }\n')
                self.change(path, baseline + "\n" + edge)
                # Isolate the graph guard from the mixed-path rule: only H3 now differs.
                self.git("branch", "-f", "main", "HEAD")
                self.change("crates/h3/block.cu")
                self.write(path, baseline)  # The uncommitted manifest cannot hide a committed edge.
                self.assert_scope("shared", BOTH)
                self.git("branch", "-f", "main", original)
                self.git("reset", "-q", "--hard", "main")

    def test_scope_gate_cannot_nominate_a_crate_in_its_own_pr(self):
        trusted = self.tmp / "base_gate.py"
        trusted.write_text(self.git("show", "main:scripts/ci_gate.py") + "\n", encoding="utf-8")
        tier_file = self.repo / "spark-tiers.toml"
        self.change("spark-tiers.toml", tier_file.read_text(encoding="utf-8")
                    + '\n[crate_proofs.new_crate]\ncrate = "crates/new_crate"\nproof = ".github/spark-proofs/h3.md"\n')
        self.change("crates/new_crate/src/lib.rs")
        self.assert_scope("shared", BOTH, gate=trusted)
        self.assert_scope("shared", BOTH)

    def test_receipt_uses_the_same_scope_as_the_documented_trusted_gate(self):
        path = "scripts/ci_gate.py"
        gate = (self.repo / path).read_text(encoding="utf-8")
        base = self.git("rev-parse", "main")
        trusted = self.tmp / "trusted_gate.py"
        trusted.write_bytes(subprocess.check_output(
            ["git", "--no-replace-objects", "show", f"{base}:{path}"], cwd=self.repo, env=GIT_ENV))
        for name, candidate in (
            ("comment", gate + "\n# comment-only change\n"),
            ("asks for nothing", gate.replace("            print(json.dumps(decision))",
                                              '            print(json.dumps({"required_profiles": [], "same_binary_ok": True}))')),
        ):
            with self.subTest(candidate=name):
                self.git("reset", "-q", "--hard", base)
                self.change(path, candidate)
                documented = json.loads(subprocess.check_output(
                    [sys.executable, "-I", str(trusted), "scope", "--base", base],
                    cwd=self.repo, env=GIT_ENV, text=True))
                code, out, receipt = self.run_gate(*self.serve(), "--profile", "muse1", *self.speed(same_binary=True))
                self.assertEqual(code, 0, out)
                actual = json.loads(next(line.removeprefix("Scope: ") for line in out.splitlines()
                                         if line.startswith("Scope: ")))
                self.assertEqual(actual, documented)
                self.assertEqual((receipt["required_profiles"], receipt["verified_profiles"], actual["same_binary_ok"]),
                                 (["muse1", "muse2", "deep4-switch"], ["muse1"], True))

    def test_receipt_stops_if_the_installed_base_gate_cannot_answer(self):
        path = "scripts/ci_gate.py"
        gate = (self.repo / path).read_text(encoding="utf-8")
        for broken, error in ((None, "cannot extract the trusted scope gate"),
                              ('raise SystemExit("unavailable trusted scope")\n', "unavailable trusted scope")):
            with self.subTest(error=error):
                base = self.git("rev-parse", "main")
                if broken is None:
                    (self.repo / path).unlink()
                else:
                    self.write(path, broken)
                self.commit()
                self.git("branch", "-f", "main", "HEAD")
                self.change(path, gate)
                self.assert_refused(error)
                self.git("branch", "-f", "main", base)
                self.git("reset", "-q", "--hard", base)

    def test_first_install_requires_the_fixed_profile_set(self):
        path = "spark-tiers.toml"
        policy = (ROOT / path).read_text(encoding="utf-8")
        self.git("checkout", "--orphan", "pre-install")
        (self.repo / path).unlink()
        self.commit()
        base = self.git("rev-parse", "HEAD")
        no_tp2 = policy[:policy.index('[tiers."2"]')] + policy[policy.index('[tiers."4"]'):]
        for invalid in (no_tp2, policy.replace('profile = "muse2"', 'profile = "muse2-other"')):
            self.git("reset", "-q", "--hard", base)
            self.change(path, invalid)
            self.assert_refused("first installation requires exactly muse1, muse2, deep4-switch", base=base)
        self.git("reset", "-q", "--hard", base)
        self.change(path, policy.replace('model = "deepseek-v4.1-flash"', 'model = "muse-other"'))
        self.assert_refused("first installation must retain every legacy text model", base=base)
        self.git("reset", "-q", "--hard", base)
        self.change(path, policy)
        gate = (self.repo / "scripts/ci_gate.py").read_text(encoding="utf-8")
        self.change("scripts/ci_gate.py", gate.replace("required[:] = INSTALL_PROFILES", 'required[:] = ["muse1", "deep4-switch"]'))
        self.assert_refused("first installation requires exactly muse1, muse2, deep4-switch", base=base)
        self.git("reset", "-q", "--hard", base)
        self.change(path, policy)
        code, out, receipt = self.run_gate(*self.serve(), "--profile", "muse1",
                                           *self.speed(base=base, same_binary=True), base=base)
        self.assertEqual((code, receipt["required_profiles"]), (0, ["muse1", "muse2", "deep4-switch"]), out)

    def test_first_install_equal_speed_binaries_require_operator_verification(self):
        path = "spark-tiers.toml"
        policy = (ROOT / path).read_text(encoding="utf-8")
        self.git("checkout", "--orphan", "pre-install")
        (self.repo / path).unlink()
        readme = "crates/engine/README.md"
        self.change(readme, "# Server before installation\n")
        base = self.git("rev-parse", "HEAD")
        self.write(readme, "# Server with the gate installed\n")
        self.change(path, policy)
        flag = "--identical-programs-verified"
        self.assert_refused(f"{flag} requires the live speed check", flag, base=base)
        warning = ("speed: inconclusive (base and head programs are byte-identical; verify that both revisions were "
                   "built, then rerun with --identical-programs-verified)")
        confirmation = "base and head programs are byte-identical; both builds verified by the operator"
        for source in (False, True):
            if source:
                self.change("crates/engine/src/main.rs")
            head = self.git("rev-parse", "HEAD")
            for flag_given, equal in ((False, True), (True, True), (True, False)):
                with self.subTest(source=source, flag=flag_given, equal=equal):
                    code, out, receipt = self.run_gate(*self.serve(), "--profile", "muse1",
                                                       *self.speed(base=base, same_binary=equal),
                                                       *([flag] if flag_given else []), base=base)
                    verified = flag_given and equal
                    self.assertEqual(code, 0 if verified else 1, out)
                    self.assertEqual(receipt["required_profiles"], ["muse1", "muse2", "deep4-switch"])
                    self.assertEqual(receipt["verified_profiles"], ["muse1"] if verified else [])
                    if verified:
                        self.assertEqual(receipt["identical_programs"], {
                            "statement": confirmation, "binary_sha256": "a" * 64, "base_commit": base, "head_commit": head,
                        })
                        self.assertIn(f"- Identical programs: {confirmation}; SHA-256 `{'a' * 64}`, "
                                      f"base `{base}`, head `{head}`", out.partition("COPY-PASTE SPARK CI PROOF FOR PR")[2])
                    else:
                        self.assertNotIn("identical_programs", receipt)
                        self.assertEqual(receipt["missing_gates"], [warning if equal else
                                         "speed: inconclusive (--identical-programs-verified requires identical executable digests)"])

    def test_changed_harness_accepts_equal_digests_but_build_inputs_do_not(self):
        path = "scripts/ci_spark.sh"
        self.change(path, (self.repo / path).read_text(encoding="utf-8") + "\n# harness-only delta\n")
        harness = self.git("rev-parse", "HEAD")
        code, out, receipt = self.run_gate(*self.serve(), "--profile", "muse1", *self.speed(same_binary=True))
        self.assertEqual((code, receipt["verified_profiles"], receipt["required_profiles"]),
                         (0, ["muse1"], ["muse1", "muse2", "deep4-switch"]), out)
        for build_input in ("Cargo.lock", "crates/kernels/new.cu", "docs/.gitattributes"):
            with self.subTest(build_input=build_input):
                self.git("reset", "-q", "--hard", harness)
                self.change(build_input)
                self.assert_incomplete(["speed: inconclusive (base and head programs are byte-identical; verify that both "
                                         "revisions were built, then rerun with --identical-programs-verified)"],
                                       *self.serve(), "--profile", "muse1", *self.speed(same_binary=True))

    def test_invalid_installed_policy_cannot_grant_relief(self):
        path = "spark-tiers.toml"
        policy = (self.repo / path).read_text(encoding="utf-8")
        for label, injection in (("exception owners", 'exception_models = ["muse"]\n' + policy),
                                 ("source exceptions", policy + '\n[shared_crate_exceptions]\n"crates/model/src/tp.rs" = ["muse"]\n'),
                                 ("unknown table", policy + "\n[unknown]\n")):
            with self.subTest(label=label):
                self.git("reset", "-q", "--hard", "main")
                self.main_change(path, injection)
                self.git("merge", "-q", "--no-edit", "main")
                self.change("crates/model/src/engram.rs")
                self.assert_refused("require all models: unknown or missing key")
                self.main_change(path, policy)

    def test_crate_proof_binding_cannot_be_removed_or_narrowed(self):
        path = "spark-tiers.toml"
        policy = (self.repo / path).read_text(encoding="utf-8")
        proof = ".github/spark-proofs/drama3.md"
        self.change("crates/drama3/build-commit/Cargo.toml", '[package]\nname = "build-commit"\n')
        self.git("branch", "-f", "main", "HEAD")
        for label, edited in (("nested crate", policy.replace('crate = "crates/drama3"', 'crate = "crates/drama3/build-commit"')),
                              ("removed", policy.replace(f'[crate_proofs.drama3]\ncrate = "crates/drama3"\nproof = "{proof}"\n\n', "")),
                              ("different proof", policy.replace(proof, ".github/spark-proofs/magi2.md"))):
            with self.subTest(label=label):
                self.git("reset", "-q", "--hard", "main")
                self.change(path, edited)
                self.assert_refused("cannot change or remove crate proof 'drama3'; land the gate change in an earlier pull request")
                self.git("reset", "-q", "--hard", "main")
                self.change("crates/drama3/src/codec/bf16.rs")
                self.assert_scope("drama3-only", [], proof)

    def test_new_crate_binding_applies_to_following_changes(self):
        manifest = (self.repo / "Cargo.toml").read_text(encoding="utf-8").replace(
            '"crates/magi2",', '"crates/magi2", "crates/audio-fixture",')
        self.write("Cargo.toml", manifest)
        self.write("crates/audio-fixture/Cargo.toml", '[package]\nname = "audio-fixture"\n')
        proof = ".github/spark-proofs/audio-fixture.md"
        self.change(proof, "# Audio fixture proof\n")
        self.git("branch", "-f", "main", "HEAD")
        path = "spark-tiers.toml"
        policy = (self.repo / path).read_text(encoding="utf-8")
        self.change(path, policy + f'\n[crate_proofs.audio-fixture]\ncrate = "crates/audio-fixture"\nproof = "{proof}"\n')
        self.assertEqual(self.scope()["required_profiles"], ["muse1", "muse2", "deep4-switch"])
        self.git("branch", "-f", "main", "HEAD")
        self.change("crates/audio-fixture/src/lib.rs")
        self.assert_scope("audio-fixture-only", [], proof)

    def test_weight_tools_require_deepseek_without_a_new_engine_binary(self):
        for path in ("scripts/shard_ds1214_tp4.py", "scripts/export_engram_token_map.py"):
            with self.subTest(path=path):
                self.git("reset", "-q", "--hard", "main")
                self.change(path, "# weight pack fixture\n")
                code, out, receipt = self.run_gate(*self.serve(deep=True), "--profile", "deep4-switch",
                                                    *self.speed(deep=True, same_binary=True))
                scope = json.loads(next(line.removeprefix("Scope: ") for line in out.splitlines()
                                        if line.startswith("Scope: ")))
                self.assertEqual((code, receipt["required_profiles"], receipt["verified_profiles"], scope["same_binary_ok"]),
                                 (0, ["deep4-switch"], ["deep4-switch"], True), out)
                self.assertTrue(receipt["decode_speed_check"].startswith("passed"), out)

    def test_complete_optional_deepseek_run_credits_only_deepseek(self):
        for path, required in (("docs/explanation.md", []), ("crates/model/src/muse.rs", ["muse1", "muse2"])):
            with self.subTest(path=path):
                self.git("reset", "-q", "--hard", "main")
                self.change(path)
                code, out, receipt = self.run_gate(*self.serve(deep=True), "--profile", "deep4-switch", *self.speed(deep=True))
                self.assertEqual((code, receipt["verified_profiles"], receipt["verified_models"],
                                  receipt["required_profiles"], receipt["pending_maintainer_profiles"]),
                                 (0, ["deep4-switch"], ["deepseek"], required, required), out)
                self.assertEqual(receipt["profile_sources"]["deep4-switch"], "trusted base")
                self.assertIn("- Verified profiles: `deep4-switch`", out)

    def test_new_profile_cannot_drop_checkpoint_attestation(self):
        path = "spark-tiers.toml"
        policy = (self.repo / path).read_text(encoding="utf-8").replace('profile = "deep4-switch"', 'profile = "deep4-candidate"')
        for count, error in ((1, "inconsistent"), (0, "cannot drop")):
            with self.subTest(count=count):
                self.git("reset", "-q", "--hard", "main")
                self.change(path, re.sub(r", weights_checkpoint = \{[^}]+\}", "", policy, count=count))
                self.assert_refused(f"{error} weights_checkpoint for deepseek-v4.1-flash", "--profile", "deep4-candidate")

    def test_existing_profile_name_cannot_change_topology(self):
        path = "spark-tiers.toml"
        policy = (self.repo / path).read_text(encoding="utf-8")
        self.change(path, policy.replace('topology = "switch"', 'topology = "ring"'))
        self.assert_refused("profile 'deep4-switch' changed definition")

    def test_tier_swap_requires_a_profile_already_on_the_trusted_base(self):
        path = "spark-tiers.toml"
        policy = (self.repo / path).read_text(encoding="utf-8")
        original = policy.split('[tiers."4"]\n', 1)[1].split('[tiers."8"]', 1)[0]
        aux = policy.split("[auxiliary_profiles.deep4-ring]\n", 1)[1].split("[crate_proofs.h3]", 1)[0]
        ring = (original.replace('(switch)', '(ring)').replace('"deep4-switch"', '"deep4-ring"')
                .replace('topology = "switch"', 'topology = "ring"')
                .replace("ds1214-tp4-switch-dspark", "ds1214-tp4-ring-dspark"))
        unregistered = policy.replace("[auxiliary_profiles.deep4-ring]\n" + aux, "")
        swap = unregistered.replace(original, ring)
        self.main_change(path, unregistered)
        self.git("reset", "-q", "--hard", "main")
        self.change(path, swap)
        self.assert_refused("tier profiles not on the trusted base: deep4-ring; stage them first")
        self.git("reset", "-q", "--hard", "main")
        self.change(path, policy)
        staged = subprocess.run([sys.executable, "-I", "scripts/ci_gate.py", "scope", "--base", "main"],
                                cwd=self.repo, env=GIT_ENV, capture_output=True, text=True, check=True)
        scope = json.loads(staged.stdout)
        self.assertEqual(scope["required_profiles"], ["muse1", "muse2", "deep4-switch"])
        self.assertEqual(scope["staged_profiles"], ["deep4-ring"])
        self.assertEqual(staged.stderr, "staged, not proven: deep4-ring\n")
        self.git("branch", "-f", "main", "HEAD")
        self.change("crates/model/src/new_model.rs")
        self.change(path, swap)
        self.assert_refused("tier swap cannot change build inputs")
        self.git("reset", "-q", "--hard", "main")
        self.change(path, swap)
        scope = self.scope()
        self.assertEqual(scope["required_profiles"], ["muse1", "muse2", "deep4-switch", "deep4-ring"])
        self.assertEqual(scope["staged_profiles"], [])
        for topology in ("switch", "ring"):
            with self.subTest(topology=topology):
                profile = f"deep4-{topology}"
                code, out, receipt = self.run_gate(*self.serve(deep=True, topology=topology), "--profile", profile,
                                                    *self.speed(deep=True, topology=topology, same_binary=True))
                self.assertEqual((code, receipt["verified_profiles"]), (0, [profile]), out)
                self.assertEqual(receipt["profile_sources"][profile], "trusted base")
                self.assertIn("deep4-ring" if topology == "switch" else "deep4-switch",
                              receipt["pending_maintainer_profiles"])
        self.git("branch", "-f", "main", "HEAD")
        self.change("crates/kernels/new.cu")
        self.assertEqual(self.scope()["required_profiles"], ["muse1", "muse2", "deep4-ring"])

    def test_tier_file_cannot_select_another_shipped_package(self):
        path = "spark-tiers.toml"
        policy = (self.repo / path).read_text(encoding="utf-8")
        auxiliary = "[auxiliary_profiles.deep4-ring]\n"
        before, tail = policy.split(auxiliary, 1)
        self.main_change(path, before + tail[tail.index("[crate_proofs.h3]"):])
        self.git("reset", "-q", "--hard", "main")
        for section, error in ((auxiliary, "invalid auxiliary profile deep4-ring"), ('[tiers."4"]\n', "invalid Spark tier 4")):
            for field in ('crate = "crates/h3"\n', 'package = "fuego-h3"\n'):
                with self.subTest(section=section, field=field):
                    self.git("reset", "-q", "--hard", "main")
                    self.change(path, policy.replace(section, section + field))
                    self.assert_refused(error)

    def test_ready_tier_requires_same_model_replacement(self):
        path = "spark-tiers.toml"
        policy = (self.repo / path).read_text(encoding="utf-8")
        slot = '[tiers."4"]\n'
        original = policy.split(slot, 1)[1].split('[tiers."8"]', 1)[0]
        auxiliary = "[auxiliary_profiles.muse4]\n"
        staged_muse = policy.split(auxiliary, 1)[1].split("[auxiliary_profiles.deep4-ring]", 1)[0]
        switch_model = policy.replace(auxiliary + staged_muse, "").replace(
            original, 'status = "ready"\nprofile = "muse4"\n' + staged_muse)
        for label, candidate in (("opened", policy.replace(original, 'status = "open"\n\n')),
                                 ("deleted", policy.replace(slot + original, "")),
                                 ("different model", switch_model)):
            with self.subTest(label=label):
                self.git("reset", "-q", "--hard", "main")
                self.change(path, candidate)
                self.assert_refused("cannot retire ready Spark tier 4 (deep4-switch); land the gate change in an earlier pull request")

    def test_damaged_base_is_not_a_first_installation(self):
        path = "spark-tiers.toml"
        correct = (self.repo / path).read_text(encoding="utf-8")
        self.main_change(path, "this is not valid TOML\n")
        self.git("merge", "-q", "--no-edit", "main")
        self.change(path, correct)
        self.assert_refused("cannot read the scope policy")
        self.git("rm", path)
        self.commit()
        self.git("branch", "-f", "main", "HEAD")
        self.write(path, correct)
        self.change("scripts/ci_gate.py", 'raise SystemExit("candidate must not be used")\n')
        self.assert_refused("missing on the trusted base after installation")

    def test_scope_follows_reach_and_model_exceptions_for_all_tiers(self):
        cases = (
            ("crates/model/src/dflash2.rs", ["muse1", "muse2"]),
            ("crates/model/src/engram.rs", ["deep4-switch"]),
            ("crates/kernels/csrc/nvfp4_gemm.cu", ["muse1", "muse2", "deep4-switch"]),
            ("crates/engine/src/cli/tests.rs", ["muse1", "muse2", "deep4-switch"]),
            ("DESIGN.md", []),
        )
        for path, profiles in cases:
            with self.subTest(path=path):
                self.git("reset", "-q", "--hard", "main")
                self.change(path)
                self.assertEqual(self.scope()["required_profiles"], profiles)

    def proven_h3(self, *, h3_dependencies=""):
        self.write("rust-toolchain.toml", '[toolchain]\nchannel = "stable"\n')
        self.write("crates/h3/input.cu", "proof input\n")
        self.write("crates/h3/Cargo.toml", '[package]\nname = "fuego-h3"\n' + h3_dependencies)
        self.write("crates/cuda-build/src/lib.rs", "build helper\n")
        self.write("CONTRIBUTING.md", "# Contributing\n")
        self.write(".github/spark-proofs/h3.md", "# H3 Spark proof\n\nRun h3-check.\n")
        self.write(".github/spark-proofs/drama3.md", "# Drama 3 Spark proof\n\nRun speech-check.\n")
        self.commit()
        self.git("branch", "-f", "main", "HEAD")
        self.change("crates/h3/block.cu")
        return self.git("rev-parse", "HEAD")

    def main_change(self, path, text):
        self.git("switch", "-q", "main")
        self.change(path, text)
        self.git("switch", "-q", "work")

    def carry(self, proven, *, valid, reason, repo=None):
        trusted = self.tmp / "trusted_gate.py"
        trusted.write_text(self.git("show", "main:scripts/ci_gate.py") + "\n", encoding="utf-8")
        run = subprocess.run(
            [sys.executable, "-I", str(trusted), "crate-proof", "--base", "main", "--proven", proven],
            cwd=repo or self.repo, env=GIT_ENV, capture_output=True, text=True,
        )
        self.assertEqual(run.returncode, 0 if valid else 1, run.stdout + run.stderr)
        result = json.loads(run.stdout)
        self.assertEqual(result["status"], "VALID" if valid else "NOT VALID")
        self.assertIn(reason, result["reason"])
        return result

    def test_crate_proof_survives_unrelated_main_sync(self):
        proven = self.proven_h3()
        gate = (self.repo / "scripts/ci_gate.py").read_text(encoding="utf-8")
        self.main_change("scripts/ci_gate.py", gate.replace("DEFAULT_MAX_DROP_PCT = 2.0", "DEFAULT_MAX_DROP_PCT = 2.1"))
        self.main_change(".github/spark-proofs/drama3.md", "# Drama 3 Spark proof\n\nRun speech-check --new-option.\n")
        self.main_change("crates/drama3/build.rs", "fn main() {}\n")
        self.git("merge", "-q", "--no-edit", "main")
        result = self.carry(proven, valid=True, reason="inputs unchanged")
        self.assertEqual((result["proven"], result["head"], result["base"], result["crate"]),
                         (proven, self.git("rev-parse", "HEAD"), self.git("rev-parse", "main"), "crates/h3"))
        self.assertEqual(result["changed_paths"],
                         [".github/spark-proofs/drama3.md", "crates/drama3/build.rs", "scripts/ci_gate.py"])
        self.assertEqual(result["not_checked"],
                         ["same pull request", "Spark receipt", "build inputs outside Git",
                          "The reviewer checks external sources reached by #[path], include!, include_bytes!,"
                          " include_str!, or build scripts; the gate does not follow them."])

    def test_crate_proof_refuses_a_proven_head_with_shared_scope(self):
        self.proven_h3()
        self.change("crates/h3/.gitattributes", "*.cu text\n")
        self.assertEqual(self.scope()["required_profiles"], ["muse1", "muse2", "deep4-switch"])
        self.carry(self.git("rev-parse", "HEAD"), valid=False, reason="head scope is shared")

    def test_crate_proof_refuses_unchanged_crate_symlink(self):
        path = "crates/h3/alias.cu"
        (self.repo / path).symlink_to("block.cu")
        proven = self.proven_h3()
        self.carry(proven, valid=False, reason=f"{path!r} is not a regular committed file at {proven}")

    def test_crate_proof_refuses_unchanged_dependency_symlink(self):
        path = "crates/cuda-build/alias.rs"
        (self.repo / path).symlink_to("src/lib.rs")
        proven = self.proven_h3(h3_dependencies='[build-dependencies]\nhelper = { path = "../cuda-build" }\n')
        self.carry(proven, valid=False, reason=f"{path!r} is not a regular committed file at {proven}")

    def test_crate_proof_identifies_the_commit_with_a_one_sided_symlink(self):
        path = "crates/h3/input.cu"
        original = self.proven_h3()
        for side in ("proven", "final"):
            with self.subTest(side=side):
                self.git("reset", "-q", "--hard", original)
                (self.repo / path).unlink()
                (self.repo / path).symlink_to("block.cu")
                self.commit()
                linked = self.git("rev-parse", "HEAD")
                if side == "proven":
                    (self.repo / path).unlink()
                    self.change(path, "proof input\n")
                self.carry(original if side == "final" else linked, valid=False,
                           reason=f"{path!r} is not a regular committed file at {linked}")

    def test_crate_proof_refuses_unchanged_submodule(self):
        path = "crates/h3/nested"
        parent = self.proven_h3()
        self.git("update-index", "--add", "--cacheinfo", f"160000,{parent},{path}")
        self.git("commit", "-q", "-m", "Record nested repository")
        proven = self.git("rev-parse", "HEAD")
        self.git("commit", "-q", "--allow-empty", "-m", "New head")
        self.carry(proven, valid=False, reason=f"{path!r} is not a regular committed file at {proven}")

    def test_crate_proof_identifies_workspace_config_symlink(self):
        path = ".cargo/config.toml"
        (self.repo / ".cargo").mkdir()
        (self.repo / path).symlink_to("../Cargo.toml")
        proven = self.proven_h3()
        self.carry(proven, valid=False, reason=f"{path!r} is not a regular committed file at {proven}")

    def test_crate_proof_refuses_missing_blobs_without_hydrating_partial_clone(self):
        proven = self.proven_h3()
        self.main_change("README.md", "unrelated main change\n")
        self.git("merge", "-q", "--no-edit", "main")
        bare = self.tmp / "origin.git"
        self.git("clone", "-q", "--bare", str(self.repo), str(bare))
        self.git("--git-dir", str(bare), "config", "uploadpack.allowFilter", "true")
        files = set(self.git("ls-tree", "-r", "--name-only", "HEAD").splitlines())
        for n, (path, reason) in enumerate((
                ("crates/h3/input.cu", "cannot verify proof-input blobs"),
                ("crates/engine/Cargo.toml", "cannot read committed blob"))):
            with self.subTest(path=path):
                partial = self.tmp / f"partial-{n}"
                self.git("clone", "-q", "--no-checkout", "--filter=blob:none", "--branch", "work",
                         bare.as_uri(), str(partial))
                self.git("-C", str(partial), "branch", "main", "origin/main")
                self.git("-C", str(partial), "restore", "--source=HEAD", "--worktree", "--", *sorted(files - {path}))
                # Scope reads both sides of the diff; omit only the intended input.
                self.git("-C", str(partial), "cat-file", "blob", "main:crates/h3/block.cu")
                oid = self.git("rev-parse", f"HEAD:{path}")

                def missing():
                    return self.git("-C", str(partial), "rev-list", "--objects", "--all", "--missing=print").splitlines()

                self.assertIn(f"?{oid}", missing())
                result = self.carry(proven, valid=False, reason=reason, repo=partial)
                self.assertIn(oid, result["reason"])
                self.assertIn(f"?{oid}", missing())

    def test_crate_proof_refuses_changed_main_inputs(self):
        proven = self.proven_h3(h3_dependencies='[target."cfg(unix)".dev-dependencies]\n'
                               'kernels = { path = "../kernels" }\n')
        old_main = self.git("rev-parse", "main")
        for path in ("crates/h3/input.cu", "crates/kernels/old.cu", "crates/cuda-build/src/lib.rs",
                     "Cargo.lock", "rust-toolchain.toml", "crates/kernels/build.rs"):
            with self.subTest(path=path):
                self.git("reset", "-q", "--hard", proven)
                self.git("branch", "-f", "main", old_main)
                self.main_change(path, "changed input\n")
                self.git("merge", "-q", "--no-edit", "main")
                self.carry(proven, valid=False, reason=f"proof input changed: {path}")

    def test_crate_proof_checks_ancestor_inputs(self):
        root = (self.repo / "Cargo.toml").read_text(encoding="utf-8")
        self.write("Cargo.toml", root + 'exclude = ["crates/support/helper"]\n')
        parent = '[package]\nname = "support"\nversion = "{}"\nedition = "2021"\n'
        self.write("crates/support/Cargo.toml", parent.format("0.1.0"))
        self.write("crates/support/helper/Cargo.toml", '[package]\nname = "helper"\n')
        self.write("crates/support/helper/src/lib.rs", "pub fn helper() {}\n")
        self.write("crates/h3/build-commit/Cargo.toml", '[package]\nname = "build-commit"\n')
        proven = self.proven_h3(h3_dependencies='[dependencies]\nhelper = { path = "../support/helper" }\n'
                               '[build-dependencies]\nbuild-commit = { path = "build-commit" }\n')
        old_main = self.git("rev-parse", "main")
        attrs = "* text eol=crlf\n"
        for path, content, valid in (
            (".gitattributes", attrs, False),
            ("crates/.gitattributes", attrs, False),
            ("crates/support/.gitattributes", attrs, False),
            ("crates/supp/.gitattributes", attrs, True),
            ("crates/support/Cargo.toml", parent.format("0.2.0"), False),
        ):
            with self.subTest(path=path):
                self.git("reset", "-q", "--hard", proven)
                self.git("branch", "-f", "main", old_main)
                self.main_change(path, content)
                self.git("merge", "-q", "--no-edit", "main")
                reason = "inputs unchanged" if valid else f"proof input changed: {path}"
                self.carry(proven, valid=valid, reason=reason)

    def test_crate_proof_refuses_nested_workspaces(self):
        start = self.git("rev-parse", "HEAD")
        for workspace_at in ("crates/support/Cargo.toml", "ancestor pointer", "crate pointer"):
            with self.subTest(workspace_at=workspace_at):
                self.git("reset", "-q", "--hard", start)
                root = (self.repo / "Cargo.toml").read_text(encoding="utf-8")
                self.write("Cargo.toml", root + 'exclude = ["crates/support/helper", "crates/support/actual"]\n'
                           '[workspace.dependencies]\nleaf = { package = "stub", path = "crates/stub" }\n')
                self.write("crates/stub/Cargo.toml", '[package]\nname = "stub"\n')
                self.write("crates/support/actual/Cargo.toml", '[package]\nname = "actual"\n')
                helper = '[package]\nname = "helper"\n'
                if workspace_at == "crates/support/Cargo.toml":
                    self.write(workspace_at, '[workspace]\nmembers = ["helper", "actual"]\n'
                               '[workspace.dependencies]\nleaf = { package = "actual", path = "actual" }\n')
                    offending = workspace_at
                else:
                    self.write("crates/settings/Cargo.toml",
                               '[workspace]\nmembers = ["../support/helper", "../support/actual"]\n'
                               '[workspace.dependencies]\nleaf = { package = "actual", path = "../support/actual" }\n')
                    if workspace_at == "ancestor pointer":
                        offending = "crates/support/Cargo.toml"
                        self.write(offending, '[package]\nname = "support"\nworkspace = "../settings"\n')
                    else:
                        offending = "crates/support/helper/Cargo.toml"
                        helper += 'workspace = "../../settings"\n'
                self.write("crates/support/helper/Cargo.toml", helper + '[dependencies]\nleaf.workspace = true\n')
                proven = self.proven_h3(h3_dependencies='[dependencies]\nhelper = { path = "../support/helper" }\n')
                self.main_change("crates/support/actual/src/lib.rs", "pub fn changed() {}\n")
                self.git("merge", "-q", "--no-edit", "main")
                self.carry(proven, valid=False, reason=f"nested Cargo workspace, proof cannot carry: {offending}")

    def test_crate_proof_refuses_explicit_targets_outside_their_crate(self):
        start = self.git("rev-parse", "HEAD")
        outside = "../support/target.rs"
        cases = [
            (f'build = "{outside}"\n', outside, False),
            ('build = "/tmp/fuego-fixture.rs"\n', "/tmp/fuego-fixture.rs", False),
            (f'\n[lib]\npath = "{outside}"\n', outside, False),
            *[(f'\n[[{kind}]]\nname = "fixture"\npath = "{outside}"\n', outside, False)
              for kind in ("bin", "test", "bench", "example")],
            ('build = false\n\n[[bin]]\nname = "fixture"\npath = "src/./bin/../target.rs"\n',
             "src/./bin/../target.rs", True),
        ]
        for manifest, path, valid in cases:
            with self.subTest(manifest=manifest):
                self.git("reset", "-q", "--hard", start)
                self.git("branch", "-f", "main", start)
                self.write("crates/support/target.rs", "fn main() {}\n")
                self.write("crates/h3/src/bin/.gitkeep", "")
                self.write("crates/h3/src/target.rs", "fn main() {}\n")
                proven = self.proven_h3(h3_dependencies=manifest)
                self.main_change("crates/support/target.rs", "fn main() { println!(\"changed\"); }\n")
                self.git("merge", "-q", "--no-edit", "main")
                reason = "inputs unchanged" if valid else f"explicit Cargo source path {path!r} leaves crates/h3"
                self.carry(proven, valid=valid, reason=reason)

    def test_crate_proof_refuses_changed_candidate_inputs(self):
        proven = self.proven_h3(h3_dependencies='[dependencies]\nkernels = { path = "../kernels", optional = true }\n')
        self.change("crates/h3/input.cu", "changed candidate input\n")
        self.carry(proven, valid=False, reason="proof input changed: crates/h3/input.cu")
        for path in ("crates/kernels/old.cu", "crates/cuda-build/src/lib.rs"):
            with self.subTest(path=path):
                self.git("reset", "-q", "--hard", proven)
                self.change(path, "changed candidate input\n")
                self.carry(proven, valid=False, reason="head scope is shared")

    def test_crate_proof_checks_dependencies_from_both_heads(self):
        package = '[package]\nname = "fuego-h3"\n'
        dependent = package + '[build-dependencies]\nhelper = { path = "../cuda-build" }\n'
        for first, last in ((dependent, package), (package, dependent)):
            with self.subTest(h3_manifest_at_head=last):
                self.git("reset", "-q", "--hard", "main")
                proven = self.proven_h3(h3_dependencies=first.removeprefix(package))
                self.main_change("crates/h3/Cargo.toml", last)
                self.main_change("crates/cuda-build/src/lib.rs", "new helper\n")
                # The dependency's path sorts before the changed manifest. This checks
                # that both graphs are consulted, not just that the manifest is protected.
                self.git("merge", "-q", "--no-edit", "main")
                self.carry(proven, valid=False, reason="proof input changed: crates/cuda-build/src/lib.rs")

    def test_crate_proof_ignores_contributing_changes_but_compares_whole_proof(self):
        path = ".github/spark-proofs/h3.md"
        proof = "# H3 Spark proof\n\n<!--\n### Not a section boundary\n-->\n\nRequire 6/6 passes.\n"
        self.proven_h3()
        self.main_change(path, proof)
        self.git("merge", "-q", "--no-edit", "main")
        proven = self.git("rev-parse", "HEAD")
        self.main_change("CONTRIBUTING.md", "# Contributing\n\nGeneral contribution advice.\n")
        self.git("merge", "-q", "--no-edit", "main")
        self.carry(proven, valid=True, reason="inputs unchanged")
        self.main_change(path, proof.replace("6/6", "5/6"))
        self.git("merge", "-q", "--no-edit", "main")
        self.carry(proven, valid=False, reason=f"proof file changed: {path}")

    def test_crate_proof_refuses_missing_empty_or_symlink_proof_file(self):
        path = ".github/spark-proofs/h3.md"
        proven = self.proven_h3()
        old_main = self.git("rev-parse", "main")
        for case in ("missing", "empty", "symlink"):
            with self.subTest(case=case):
                self.git("reset", "-q", "--hard", proven)
                self.git("branch", "-f", "main", old_main)
                self.git("switch", "-q", "main")
                file = self.repo / path
                file.unlink()
                if case == "empty":
                    file.write_text(" \n", encoding="utf-8")
                elif case == "symlink":
                    file.symlink_to("drama3.md")
                self.commit()
                self.git("switch", "-q", "work")
                self.git("merge", "-q", "--no-edit", "main")
                reason = "empty proof file" if case == "empty" else "not a regular committed file"
                self.carry(proven, valid=False, reason=reason)
                self.carry(self.git("rev-parse", "HEAD"), valid=False, reason=reason)

    def test_proof_file_changes_require_both_models(self):
        self.change(".github/spark-proofs/h3.md", "# Replacement proof\n")
        self.assert_scope("shared", BOTH)
        self.change("crates/h3/block.cu")
        self.assert_scope("shared", BOTH)

    def test_crate_proof_refuses_changed_proof_entry(self):
        path = ".github/spark-proofs/h3.md"
        self.main_change(".github/spark-proofs/h3-new.md", "# H3 Spark proof\n\nRun h3-check.\n")
        self.git("merge", "-q", "--no-edit", "main")
        proven = self.proven_h3()
        policy = (self.repo / "spark-tiers.toml").read_text(encoding="utf-8")
        self.main_change("spark-tiers.toml", policy.replace(path, ".github/spark-proofs/h3-new.md"))
        self.git("merge", "-q", "--no-edit", "main")
        self.carry(proven, valid=False, reason="crates/h3 entry changed in spark-tiers.toml")

    def test_docs_only_change_does_not_require_sparks(self):
        for path in ("README.md", "DESIGN.md", "docs/design-brief.md", ".github/review-policy.md"):
            self.change(path, "# Editorial revision\n")
            result = self.scope()
            self.assertEqual((result["scope"], result["required_profiles"], result["required_crate_proofs"]),
                             ("non-engine", [], []), result)
        self.change("crates/h3/block.cu")
        self.assert_scope("h3-only", [], ".github/spark-proofs/h3.md")

    def test_review_and_ci_readers_do_not_require_hardware(self):
        self.change("DESIGN.md")
        self.change(".github/workflows/doc.yml", "run: cat DESIGN.md\n")
        self.assert_scope("non-engine", [])
        self.git("reset", "-q", "--hard", "main")
        self.change("DESIGN.md")
        self.change(".github/review-policy.md")
        self.change(".omp/skills/fleet/SKILL.md")
        self.assert_scope("non-engine", [])
        self.change("crates/h3/block.cu")
        self.assert_scope("h3-only", [], ".github/spark-proofs/h3.md")

    def test_readme_needs_text_model_proof_if_its_crate_is_reached(self):
        manifest = self.repo / "Cargo.toml"
        self.write("Cargo.toml", manifest.read_text(encoding="utf-8").replace(
            '"crates/engine",', '"crates/engine", "crates/bundle",'))
        path = "crates/engine/Cargo.toml"
        self.write(path, (self.repo / path).read_text(encoding="utf-8") + 'fuego-bundle = { path = "../bundle" }\n')
        self.main_change("crates/bundle/Cargo.toml", '[package]\nname = "fuego-bundle"\n')
        self.git("merge", "-q", "--ff-only", "main")
        for path, profiles, proofs, same_binary in (
            ("crates/bundle/README.md", ["muse1", "muse2", "deep4-switch"], [], False),
            ("crates/h3/README.md", [], [".github/spark-proofs/h3.md"], True),
        ):
            with self.subTest(path=path):
                self.git("reset", "-q", "--hard", "main")
                self.change(path, "# Crate\n")
                scope = self.scope()
                self.assertEqual((scope["required_profiles"], scope["required_crate_proofs"], scope["same_binary_ok"]),
                                 (profiles, proofs, same_binary))

    def test_source_only_change_in_reached_benchmark_crate_is_build_input(self):
        root = (self.repo / "Cargo.toml").read_text(encoding="utf-8")
        self.write("Cargo.toml", root.replace('"crates/engine",', '"crates/engine", "bench/helper",'))
        path = "crates/engine/Cargo.toml"
        self.write(path, (self.repo / path).read_text(encoding="utf-8") + 'helper = { path = "../../bench/helper" }\n')
        self.write("bench/helper/Cargo.toml", '[package]\nname = "helper"\n')
        source = "bench/helper/src/lib.rs"
        self.main_change(source, "pub const WIDTH: usize = 1;\n")
        self.git("merge", "-q", "--ff-only", "main")
        self.change(source, "pub const WIDTH: usize = 2;\n")
        scope = self.scope()
        self.assertEqual((scope["required_profiles"], scope["same_binary_ok"]),
                         (["muse1", "muse2", "deep4-switch"], False))

    def test_protocol_alone_requires_primary_profile(self):
        self.change("bench/TESTING_PROTOCOL.md")
        self.assert_scope("gate-scripts", ["muse"])

    def test_crate_proof_counts_dependency_contract(self):
        self.write("crates/bundle/Cargo.toml", '[package]\nname = "fuego-bundle"\n')
        contract = "crates/bundle/README.md"
        self.write(contract, "# Bundle contract\n")
        proven = self.proven_h3(h3_dependencies='[dependencies]\nfuego-bundle = { path = "../bundle" }\n')
        self.main_change(contract, "# Revised bundle contract\n")
        self.git("merge", "-q", "--no-edit", "main")
        self.carry(proven, valid=False, reason=f"proof input changed: {contract}")

    def test_crate_proof_refuses_renames_on_main_into_and_out_of_crate(self):
        proven = self.proven_h3()
        old_main = self.git("rev-parse", "main")
        for src, dst in (("crates/kernels/old.cu", "crates/h3/moved.cu"),
                         ("crates/h3/input.cu", "crates/kernels/moved.cu")):
            with self.subTest(src=src):
                self.git("reset", "-q", "--hard", proven)
                self.git("branch", "-f", "main", old_main)
                self.git("switch", "-q", "main")
                self.git("mv", src, dst)
                self.commit()
                self.git("switch", "-q", "work")
                self.git("merge", "-q", "--no-edit", "main")
                result = self.carry(proven, valid=False, reason="proof input changed: crates/h3/")
                self.assertEqual(result["changed_paths"], sorted([src, dst]))

    def test_crate_proof_requires_current_base_and_proven_ancestor(self):
        proven = self.proven_h3()
        self.main_change("README.md", "new main\n")
        self.carry(proven, valid=False, reason="head is not up to date with base")
        self.assert_scope("shared", BOTH)
        self.git("reset", "-q", "--hard", "main")
        self.change("crates/h3/block.cu")
        self.carry(proven, valid=False, reason="proven commit is not a verified ancestor of head")

    def test_crate_proof_refuses_unreadable_inputs(self):
        for dependencies in ('[dependencies]\nmissing = { path = "../absent" }\n',
                             '[dependencies]\ninvalid = { path = 3 }\n'):
            with self.subTest(dependencies=dependencies):
                self.git("reset", "-q", "--hard", "main")
                proven = self.proven_h3(h3_dependencies=dependencies)
                self.carry(proven, valid=False, reason="Cargo.toml")

    def test_policy_changes_always_require_all_ready_profiles(self):
        trusted = self.tmp / "trusted_gate.py"
        trusted.write_text(self.git("show", "main:scripts/ci_gate.py") + "\n", encoding="utf-8")
        for path in ("scripts/ci_gate.py", "scripts/ci_spark.sh", "scripts/spark_speed.py",
                     "scripts/spark_parity.py", "scripts/test_ci_gate.py", "scripts/fixtures/muse_raw.sse",
                     "CONTRIBUTING.md", "bench/sse_reader.py", "bench/test_engine_contract.py",
                     "bench/ds1214_head_to_head.py", "bench/stage3.py"):
            with self.subTest(path=path):
                self.git("reset", "-q", "--hard", "main")
                self.change(path)
                result = self.scope(trusted)
                self.assertEqual((result["required_profiles"], result["reason"], result["same_binary_ok"]),
                                 (["muse1", "muse2", "deep4-switch"], "gate policy changed", True))

    def test_host_only_registry_inputs_require_primary_profile(self):
        for path in ("bench/results/validate.py", "bench/results/test_validate.py", "bench/results/stage3_test_fixture.py",
                     "bench/muse_context_sweep.py", "bench/muse_concurrency_sweep.py", "scripts/eval_fuego.py"):
            with self.subTest(path=path):
                self.git("reset", "-q", "--hard", "main")
                self.change(path)
                result = self.scope()
                self.assertEqual((result["required_profiles"], result["reason"], result["same_binary_ok"]),
                                 (["muse1"], "gate harness changed", True))

    def test_lock_workspace_and_feature_changes_require_all_ready_profiles(self):
        manifest = (self.repo / "Cargo.toml").read_text(encoding="utf-8")
        for path, text in (
            ("Cargo.lock", "updated lock\n"),
            ("Cargo.toml", manifest.replace('"crates/model"', '"crates/model", "crates/extra"')),
            ("crates/rdma/Cargo.toml", (self.repo / "crates/rdma/Cargo.toml").read_text(encoding="utf-8")
             + '[features]\ndefault = ["rdma"]\nrdma = []\n'),
        ):
            with self.subTest(path=path):
                self.git("reset", "-q", "--hard", "main")
                self.change(path, text)
                result = self.scope()
                self.assertEqual((result["required_profiles"], result["same_binary_ok"]),
                                 (["muse1", "muse2", "deep4-switch"], False))

    def test_isolated_crate_manifest_keeps_only_its_proof_unless_lock_changes(self):
        path = "crates/h3/Cargo.toml"
        self.change(path, (self.repo / path).read_text(encoding="utf-8") + '\n[[bin]]\nname = "aux"\n')
        scope = self.scope()
        self.assertEqual((scope["required_profiles"], scope["required_crate_proofs"]),
                         ([], [".github/spark-proofs/h3.md"]))
        self.change("Cargo.lock", "updated lock\n")
        scope = self.scope()
        self.assertEqual((scope["required_profiles"], scope["required_crate_proofs"]),
                         (["muse1", "muse2", "deep4-switch"], [".github/spark-proofs/h3.md"]))

    def test_manifest_crossing_shipped_reach_is_a_shared_input(self):
        h3, model = "crates/h3/Cargo.toml", "crates/model/Cargo.toml"
        original = (self.repo / model).read_text(encoding="utf-8")
        with_edge = original + '\n[dependencies]\nfuego-h3 = { path = "../h3" }\n'
        for entering in (True, False):
            with self.subTest(entering=entering):
                if not entering:
                    self.git("reset", "-q", "--hard", "main")
                    self.main_change(model, with_edge)
                    self.git("merge", "-q", "--ff-only", "main")
                self.write(model, with_edge if entering else original)
                self.change(h3, (self.repo / h3).read_text(encoding="utf-8") + '\n[[bin]]\nname = "aux"\n')
                scope = self.scope()
                self.assertEqual((scope["required_profiles"], scope["required_crate_proofs"], scope["reason"]),
                                 (["muse1", "muse2", "deep4-switch"], [".github/spark-proofs/h3.md"],
                                  "shared build input: crates/h3/Cargo.toml"))

    def test_tp1_receipt_leaves_tp2_pending_for_the_same_model(self):
        self.change("crates/model/src/tp.rs")
        code, out, receipt = self.run_gate(*self.serve(), "--profile", "muse1", *self.speed())
        self.assertEqual((code, receipt["verified_profiles"], receipt["pending_maintainer_profiles"]),
                         (0, ["muse1"], ["muse2", "deep4-switch"]), out)

    def test_scope_reports_unprovable_build_inputs(self):
        root = (self.repo / "Cargo.toml").read_text(encoding="utf-8")
        engine = (self.repo / "crates/engine/Cargo.toml").read_text(encoding="utf-8")
        model = (self.repo / "crates/model/Cargo.toml").read_text(encoding="utf-8")
        cases = (
            ("renamed package", "crates/model/Cargo.toml", model.replace('"model"', '"rebranded-model"'),
             "package name"),
            ("path outside workspace", "crates/engine/Cargo.toml", engine + 'other = { path = "../../../elsewhere" }\n',
             "dependency path"),
            ("patch table", "Cargo.toml", root + '\n[patch.crates-io]\ntokio = { path = "crates/model" }\n',
             "Cargo.toml"),
            ("Cargo config override", ".cargo/config.toml", "[build]\nrustflags = []\n",
             ".cargo/config.toml"),
            ("changed profile", "Cargo.toml", root + '\n[profile.release]\nlto = true\n',
             "Cargo.toml"),
        )
        for case, path, text, reason in cases:
            with self.subTest(case=case):
                self.git("reset", "-q", "--hard", "main")
                self.change(path, text)
                result = self.scope()
                self.assertEqual((result["scope"], result["required_profiles"]),
                                 ("shared", ["muse1", "muse2", "deep4-switch"]))
                self.assertIn(reason, result.get("reason", ""))

    def test_base_ref(self):
        self.assert_refused("no committed changes")
        self.change()
        self.assert_refused("not found", base="origin/missing")

    def test_rename_out_of_crates_and_non_ascii_name(self):
        self.git("mv", "crates/kernels/old.cu", "moved.txt")
        self.commit()
        self.assertEqual(self.scope()["required_profiles"], ["muse1", "muse2", "deep4-switch"])
        self.git("reset", "-q", "--hard", "main")
        self.change("crates/kernels/ø.cu")
        self.assertEqual(self.run_gate()[2]["diff_scope"], "shared")


if __name__ == "__main__":
    unittest.main()
