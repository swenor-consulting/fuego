#!/usr/bin/env python3
"""Tests for scripts/ci_gate.py and the ci_spark.sh run around it. No GPU, no cargo, no network."""
import http.client
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ci_gate  # noqa: E402
import spark_speed  # noqa: E402

PASSED = {g: ("passed", "") for g in ci_gate.HOST_GATES + ci_gate.LIVE_GATES}
BOTH = ["muse", "deepseek"]
GIT_ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
GIT_ENV.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
for role in ("AUTHOR", "COMMITTER"):
    GIT_ENV.update({f"GIT_{role}_NAME": "t", f"GIT_{role}_EMAIL": "t@example.invalid"})


class TestClassify(unittest.TestCase):
    def check(self, scope, required, *files):
        got = ci_gate.classify(files)
        self.assertEqual((got["scope"], got["required_models"]), (scope, required), files)

    def test_single_model_files(self):
        self.check("muse-only", ["muse"], "crates/model/src/muse.rs", "README.md")
        self.check("deepseek-only", ["deepseek"], "crates/engine/src/ds_server.rs")
        self.check("shared", BOTH, "crates/model/src/muse.rs", "crates/model/src/engram.rs")

    def test_shared_files(self):
        for f in (
            "crates/engine/src/server.rs",
            "crates/kernels/csrc/muse_ops.cu",
            "crates/new_crate/src/lib.rs",
            "Cargo.toml",
            "Cargo.lock",
            ".cargo/config.toml",
            "rust-toolchain",
            "rust-toolchain.toml",
        ):
            self.check("shared", BOTH, f)

    def test_gate_files_need_muse(self):
        for f in ci_gate.GATE_FILES:
            self.assertTrue((ROOT / f).is_file(), f)
            self.check("gate-scripts", ["muse"], f)
        self.check("shared", BOTH, "scripts/ci_spark.sh", "crates/model/src/engram.rs")

    def test_other_files_need_nothing(self):
        self.check("non-engine", [], "README.md", "scripts/eval_broad.py", "bench/results/v1.json")


class TestVerdict(unittest.TestCase):
    def verdict(self, required=BOTH, gates=PASSED, served="muse", dirty=0):
        v = ci_gate.verdict(required, gates, served, dirty)
        return v["overall_status"], v["missing_gates"], v["verified_models"], v["pending_maintainer_models"]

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

    def test_wrong_model_does_not_prove_muse(self):
        status, missing, _, pending = self.verdict(["muse"], served="deepseek")
        self.assertEqual((status, missing, pending), ("INCOMPLETE", ["contract/parity/speed: not run against muse"], []))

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
        profiles = ci_gate.load_profiles()
        muse = {"model": "muse-glimmer-1.5-30b-nvfp4", "tp_size": 1}
        deep = {"model": "deepseek-v4.1-flash", "tp_size": 4}
        ci_gate.check_server("muse1", profiles, muse)
        ci_gate.check_server("deep4-switch", profiles, deep)
        for profile, health in (("muse2", muse), ("muse4", deep), ("deep4-ring", muse), ("muse1", {})):
            with self.assertRaises(ci_gate.GateError):
                ci_gate.check_server(profile, profiles, health)


def sessions(commits=None, slow=1.0, order=spark_speed.ORDER):
    """A clean measurement: 1% spread; head runs `slow` times as fast as base."""
    commits = commits or {"base": "b" * 40, "head": "a" * 40}
    out = []
    for i, build in enumerate(order):
        samples = []
        for rnd in range(spark_speed.ROUNDS):
            speed = (slow if build == "head" else 1.0) * (1 + 0.01 * rnd)
            for name, _, _ in spark_speed.WORKLOADS:
                samples.append({
                    "workload": name, "prompt_sha256": name, "prompt_tokens": 95, "completion_tokens": 256,
                    "cached_prefix_tokens": 68, "rounds": 44, "decode_tps": 50.0 * speed, "rounds_per_s": 9.4 * speed,
                })
        out.append({
            "build": build, "commit": commits[build], "started": 1000.0 + 100 * i, "machine": "m",
            "binary_sha256": build, "model": "muse-glimmer-1.5-30b-nvfp4", "tp_size": 1, "samples": samples,
        })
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
        for order in ([], ["base"] * 4, ["base", "head"], ["base", "base", "head", "head"], ["base", "head", "head"]):
            self.check("inconclusive", "needs sessions in the order", sessions(order=order))
        data = sessions()
        data[3]["started"] += 3 * 3600
        self.check("inconclusive", "within two hours", data)
        self.check("inconclusive", "time order", sessions()[::-1])

    def test_sessions_must_match(self):
        for key in ("machine", "model", "tp_size", "commit", "binary_sha256"):
            data = sessions()
            data[1][key] = "other"
            self.check("inconclusive", "", data)

    def test_requests_must_match(self):
        for key in ("prompt_sha256", "prompt_tokens", "completion_tokens", "cached_prefix_tokens"):
            for value in (7, None):
                data = sessions()
                for s in data:
                    if s["build"] == "head":
                        for x in s["samples"]:
                            x[key] = value
                self.check("inconclusive", f"code_python: requests differ in {key}", data)
        data = sessions()
        data[2]["samples"].pop()
        self.check("inconclusive", "every workload", data)

    def test_spread(self):
        for field, label in (("decode_tps", "tok/s"), ("rounds_per_s", "rounds/s")):
            data = sessions()
            data[0]["samples"][0][field] *= 0.95
            self.check("inconclusive", f"code_python: base {label} varies by", data)
            data[0]["samples"][0][field] = 0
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
        self.check("inconclusive", "same binary", data, same_binary_ok=False)

    def test_only_the_server_may_use_the_gpu(self):
        for out, ok in (("12\n", True), ("12\n13\n", False), ("", False)):
            done = subprocess.CompletedProcess([], 0, stdout=out)
            with mock.patch.object(spark_speed.subprocess, "run", return_value=done):
                if ok:
                    self.assertEqual(spark_speed.server_pid(), 12)
                else:
                    self.assertRaises(ci_gate.GateError, spark_speed.server_pid)

    def test_measure_allows_empty_reset_and_warmup(self):
        import sse_reader  # noqa: E402

        class _FakeSSEResp:
            def __init__(self, lines):
                self._lines = lines
            def __enter__(self):
                return iter(self._lines)
            def __exit__(self, *a):
                return False

        def make_stream(empty: bool, max_tok: int):
            ct = 0 if empty else max_tok
            lines = []
            if not empty:
                text_ev = {
                    "id": "spark-stream",
                    "object": "chat.completion.chunk",
                    "model": "muse",
                    "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}],
                }
                lines.extend([f"data: {json.dumps(text_ev)}\n".encode("utf-8"), b"\n"])
            last = {
                "id": "spark-stream",
                "object": "chat.completion.chunk",
                "model": "muse",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 16, "completion_tokens": ct, "total_tokens": 16 + ct,
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
                "timings": {
                    "mode": "tp1-dflash2", "prompt_tokens": 16, "cached_prefix_tokens": 0,
                    "completion_tokens": ct + (1 if empty else 0),
                    "prefill_ms": 5.0, "decode_ms": 100.0 if not empty else 0.0,
                    "tok_per_sec": 50.0 if not empty else 0.0,
                    "rounds": 10 if not empty else 0, "avg_tok_per_round": 2.0 if not empty else 0.0,
                    "draft_ms_avg": 1.0 if not empty else 0.0, "verify_ms_avg": 2.0 if not empty else 0.0,
                    "saguaro_hits": 0, "saguaro_misses": 0,
                },
            }
            lines.extend([f"data: {json.dumps(last)}\n".encode("utf-8"), b"\n", b"data: [DONE]\n", b"\n"])
            return lines

        calls = [0]
        def fake_urlopen(req, timeout=None):
            calls[0] += 1
            body = json.loads(req.data.decode("utf-8"))
            # Call 1 = 1-token AR reset (empty ok), call 2 = unmeasured warmup (empty ok), calls 3.. = measured
            return _FakeSSEResp(make_stream(empty=(calls[0] <= 2), max_tok=body["max_tokens"]))

        with mock.patch.object(spark_speed, "server_pid", return_value=os.getpid()), \
             mock.patch.object(spark_speed, "get_health", return_value={"model": "muse", "tp_size": 1}), \
             mock.patch.object(spark_speed, "detect_model_info", return_value=("muse", 36864, ["none"])), \
             mock.patch.object(sse_reader.urllib.request, "urlopen", side_effect=fake_urlopen):
            pid, sess = spark_speed.measure("http://127.0.0.1:18080", "head", "a" * 40)
        self.assertEqual(pid, os.getpid())
        self.assertEqual(len(sess["samples"]), len(spark_speed.WORKLOADS) * spark_speed.ROUNDS)
        # A measured workload returning empty completion must still fail.
        calls[0] = 0
        def empty_measured_urlopen(req, timeout=None):
            calls[0] += 1
            body = json.loads(req.data.decode("utf-8"))
            return _FakeSSEResp(make_stream(empty=(calls[0] == 3), max_tok=body["max_tokens"]))
        with mock.patch.object(spark_speed, "server_pid", return_value=os.getpid()), \
             mock.patch.object(spark_speed, "get_health", return_value={"model": "muse", "tp_size": 1}), \
             mock.patch.object(spark_speed, "detect_model_info", return_value=("muse", 36864, ["none"])), \
             mock.patch.object(sse_reader.urllib.request, "urlopen", side_effect=empty_measured_urlopen):
            with self.assertRaisesRegex(RuntimeError, "no visible content tokens received"):
                spark_speed.measure("http://127.0.0.1:18080", "head", "a" * 40)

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
    def reply(self, body):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        model = "muse-glimmer-1.5-30b-nvfp4"
        self.reply({"model": model, "tp_size": 1} if self.path == "/health" else {"data": [{"id": model}]})

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.reply({"choices": [{"message": {"content": "x"}}], "timings": {}})

    def log_message(self, *args):
        pass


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
        for name in ("scripts/ci_gate.py", "scripts/spark_speed.py", "bench/ds1214_head_to_head.py", "bench/sse_reader.py", "bench/results/v1.json"):
            self.write(name, (ROOT / name).read_text(encoding="utf-8"))
        self.write("bench/results/validate.py", "")
        for test in ("bench/results/test_validate.py", "scripts/test_ci_gate.py"):
            self.write(test, "import unittest\nclass T(unittest.TestCase):\n    def test(self): pass\n")
        self.write("bench/test_engine_contract.py", "print('CONTRACT CHECKS: 15/15 passed')\n")
        self.write("crates/kernels/old.cu", "one\ntwo\nthree\n")
        self.write("Cargo.toml", '[workspace]\nmembers = ["crates/engine", "crates/model", "crates/h3",'
                   ' "crates/kernels", "crates/cuda-build"]\n')
        self.write("crates/engine/Cargo.toml", '[package]\nname = "fuego"\n[dependencies]\n'
                   'model = { path = "../model" }\nkernels = { path = "../kernels" }\n')
        self.write("crates/model/Cargo.toml", '[package]\nname = "model"\n')
        self.write("crates/kernels/Cargo.toml", '[package]\nname = "kernels"\n[build-dependencies]\n'
                   'cuda-build = { path = "../cuda-build" }\n')
        self.write("crates/cuda-build/Cargo.toml", '[package]\nname = "cuda-build"\n')
        self.write("crates/h3/Cargo.toml", '[package]\nname = "fuego-h3"\n')
        self.write("crates/h3/block.cu", "block\n")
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

    def serve(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return ["--url", f"http://127.0.0.1:{server.server_port}"]

    def speed(self, slow=1.0, **commits):
        """Arguments with a measurement of main against HEAD."""
        built = {"base": self.git("rev-parse", "main"), "head": self.git("rev-parse", "HEAD"), **commits}
        path = self.tmp / "speed.json"
        path.write_text(json.dumps({"sessions": sessions(built, slow)}), encoding="utf-8")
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
        self.assertEqual((receipt["verified_models"], receipt["pending_maintainer_models"]), (["muse"], ["deepseek"]))
        self.assertEqual(receipt["engine_contract_suite"], "passed (15/15)")
        self.assertIn("passed (head against base, 5 workloads", receipt["decode_speed_check"])
        self.assertNotIn("max_drop_pct", receipt)

    def test_speed_needs_a_measurement_of_these_builds(self):
        self.change()
        server = [*self.serve(), "--profile", "muse1"]
        self.assert_refused("not found", *server, "--speed-file", str(self.tmp / "missing.json"))
        self.assert_incomplete(["speed: not run"], *server)
        head = self.git("rev-parse", "HEAD")[:12]
        old = self.speed(head="c" * 40)
        self.assert_incomplete([f"speed: inconclusive (head was measured at cccccccccccc, this run needs {head})"], *server, *old)
        (self.tmp / "speed.json").write_text("{}", encoding="utf-8")
        self.assert_incomplete(["speed: failed (check stopped with an error, see log)"], *server, *old)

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
        self.assert_incomplete(["cargo: not run", "contract/parity/speed: not run against muse"])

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
        self.assertEqual(receipt["exact_ar_parity"], "passed (5/5 exact AR)")

    def test_contract_suite_without_summary(self):
        self.change("bench/test_engine_contract.py", "")
        self.assert_incomplete(["contract: failed (suite stopped before its summary)"], *self.serve(), "--profile", "muse1", *self.speed())

    def test_skip_flags(self):
        self.change()
        server = self.serve()
        self.assert_incomplete(["parity: not run", "speed: not run"], *server, "--skip-regression")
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
        self.assert_refused("tp_size 1", *server, "--profile", "muse2")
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

    def test_h3_only_and_markdown_with_unrelated_server_build_dep(self):
        self.change("crates/h3/build.rs")
        proof = "CONTRIBUTING.md#h3-isolated-crate-proof"
        self.assert_scope("h3-only", [], proof)
        self.change("docs/film.md")
        trusted = self.tmp / "base_gate.py"
        trusted.write_text(self.git("show", "main:scripts/ci_gate.py") + "\n", encoding="utf-8")
        self.assert_scope("h3-only", [], proof, gate=trusted)
        self.assert_refused(f"use the DGX Spark proof in {proof}")

    def test_h3_mixed_changes_stay_shared(self):
        for path in ("crates/kernels/old.cu", "Cargo.lock", "Cargo.toml", "scripts/eval_broad.py",
                     "crates/new_crate/src/lib.rs", "bench/results/v1.json", "CONTRIBUTING.md"):
            with self.subTest(path=path):
                self.git("reset", "-q", "--hard", "main")
                self.change("crates/h3/block.cu")
                self.change(path)
                self.assert_scope("shared", BOTH)

    def test_h3_rename_and_delete_use_both_sides_of_the_diff(self):
        self.git("mv", "crates/kernels/old.cu", "crates/h3/moved.cu")
        self.commit()
        self.assert_scope("shared", BOTH)
        self.git("reset", "-q", "--hard", "main")
        self.git("rm", "crates/h3/block.cu")
        self.commit()
        self.assert_scope("h3-only", [], "CONTRIBUTING.md#h3-isolated-crate-proof")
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
        gate = "scripts/ci_gate.py"
        base_source = (self.repo / gate).read_text(encoding="utf-8")
        trusted = self.tmp / "base_gate.py"
        trusted.write_text(base_source, encoding="utf-8")
        self.change(gate, base_source.replace("crates/h3", "crates/new_crate"))
        self.assert_scope("shared", BOTH, gate=trusted)
        self.change("crates/new_crate/src/lib.rs")
        self.assert_scope("shared", BOTH, gate=trusted)
        self.assert_scope("shared", BOTH)

    def test_installing_scope_keeps_the_pre_isolation_bases_muse_proof(self):
        gate = "scripts/ci_gate.py"
        new_source = (self.repo / gate).read_text(encoding="utf-8")
        self.change(gate, "def classify(files): pass\n")
        self.git("branch", "-f", "main", "HEAD")
        self.change(gate, new_source)
        self.assert_scope("gate-scripts", ["muse"])

    def test_base_ref(self):
        self.assert_refused("no committed changes")
        self.change()
        self.assert_refused("not found", base="origin/missing")

    def test_rename_out_of_crates_and_non_ascii_name(self):
        self.git("mv", "crates/kernels/old.cu", "moved.txt")
        self.commit()
        self.assertEqual(self.run_gate()[2]["diff_scope"], "shared")
        self.git("reset", "-q", "--hard", "main")
        self.change("crates/kernels/ø.cu")
        self.assertEqual(self.run_gate()[2]["diff_scope"], "shared")


if __name__ == "__main__":
    unittest.main()
