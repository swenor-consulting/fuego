#!/usr/bin/env python3
"""Compare the single-stream decode speed of two builds on the same Spark: merge base against PR head.

  run      1 Spark: run a throwaway base session, then measure separate base, head, head, base sessions.
  measure  Append one session of a server you started yourself (2 or 4 Sparks) to a measurement file.
  compare  Decide from a measurement file. scripts/ci_spark.sh --speed-file does the same for its speed gate.

Tokens per second is rounds per second times tokens per round. Tokens per round depends on the exact
numerics: the same prompt after another cached prefix can need 80 rounds instead of 60. Therefore each
session clears the prefix cache and sends the workloads in one fixed order, and compare limits the loss of
both tokens per second and rounds per second.
"""
import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "scripts")]
from ci_gate import DEFAULT_MAX_DROP_PCT, GateError, check_generation, check_server, git, load_profiles  # noqa: E402
from ds1214_head_to_head import WORKLOADS, sse_chat  # noqa: E402
from sse_reader import detect_model_info, http_open, loads_strict_json, strict_json_error_kind  # noqa: E402

ORDER = ("warmup", "base", "head", "head", "base")
ROUNDS = 2
WARMUP_ROUNDS = 3
MAX_SPAN_S = 2 * 3600
METRICS = {"tok/s": "decode_tps", "rounds/s": "rounds_per_s"}


def server_pid():
    """The one process that uses the GPU. Any other one makes the measurement worthless."""
    r = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], stdout=subprocess.PIPE, text=True, check=True
    )
    pids = r.stdout.split()
    if len(pids) != 1:
        raise GateError(f"{len(pids)} processes use the GPU; the measured server must be the only one")
    return int(pids[0])


def get_health(url):
    try:
        with http_open(f"{url.rstrip('/')}/health", timeout=10, ctx=f"cannot read {url}/health") as r:
            raw = r.read()
    except RuntimeError as e:
        raise GateError(str(e)) from None
    except OSError as e:
        raise GateError(f"cannot read {url}/health: {type(e).__name__}") from None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise GateError(f"{url}/health: invalid UTF-8") from None
    err_kind = None
    try:
        data = loads_strict_json(text)
    except json.JSONDecodeError as e:
        err_kind = strict_json_error_kind(e)
    if err_kind is not None:
        raise GateError(f"{url}/health: {err_kind}") from None
    if type(data) is not dict:
        raise GateError(f"{url}/health: expected dict, got {type(data).__name__}")
    return data


def measure(url, build, commit):
    pid = server_pid()
    health = get_health(url)
    model = detect_model_info(url)[0]
    session = {
        "build": build,
        "commit": commit,
        "started": time.time(),
        "machine": hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest()[:12],
        "server_pid": pid,
        "binary_sha256": hashlib.sha256(Path(f"/proc/{pid}/exe").read_bytes()).hexdigest(),
        "model": health.get("model"),
        "tp_size": health.get("tp_size"),
        "samples": [],
    }
    warmup = build == "warmup"
    started = time.monotonic()
    if warmup:
        session["warmup_workloads"] = []
    for pass_no in range(1, (WARMUP_ROUNDS if warmup else ROUNDS) + 1):
        # A plain AR request clears the prefix cache. Start each pass the
        # same way: pass 1 must not be colder in cache state than pass 2.
        reset = sse_chat(
            url, model, [{"role": "user", "content": "Say hello."}], 1,
            extra={"reasoning_effort": "none", "use_spec": False}, allow_empty_completion=True,
        )
        check_generation(reset["finish_reason"], reset["timings"]["completion_tokens"], 1)
        for name, prompt, max_tokens in WORKLOADS:
            r = sse_chat(
                url, model, [{"role": "user", "content": prompt}], max_tokens,
                extra={"reasoning_effort": "none"},
            )
            t = r["timings"]
            check_generation(r["finish_reason"], t["completion_tokens"], max_tokens)
            if server_pid() != pid:
                raise GateError("the server changed during the measurement")
            if warmup:
                session["warmup_workloads"].append(name)
                continue
            rounds = t["rounds"]
            sample = {
                "workload": name,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "generated_tokens": t["completion_tokens"],
                "finish_reason": r["finish_reason"],
                "cached_prefix_tokens": t["cached_prefix_tokens"],
                "rounds": rounds,
                "decode_tps": r["decode_tps"],
                "rounds_per_s": round(1e3 * rounds / max(r["total_ms"] - r["ttft_ms"], 1e-3), 4),
            }
            session["samples"].append(sample)
            print(f"  [{build} pass {pass_no} {name:12s}] {sample['decode_tps']:6.2f} tok/s"
                  f" | {rounds} rounds at {sample['rounds_per_s']:.3f}/s", flush=True)
    if warmup:
        print(f"  [base warmup] {WARMUP_ROUNDS} unmeasured passes: {time.monotonic() - started:.1f}s", flush=True)
    return pid, session


def save(path, sessions):
    Path(path).write_text(json.dumps({"sessions": sessions}, indent=1) + "\n", encoding="utf-8")


def load(path):
    try:
        return loads_strict_json(Path(path).read_text(encoding="utf-8"))["sessions"]
    except json.JSONDecodeError as e:
        raise GateError(f"cannot read measurement file {path}: {strict_json_error_kind(e)}") from None
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise GateError(f"cannot read measurement file {path}: {type(e).__name__}") from None


def problem(sessions, max_drop_pct, expected=None, same_binary_ok=True):
    """Why these sessions prove nothing, or None."""
    builds = tuple(s["build"] for s in sessions)
    if builds != ORDER:
        return f"needs sessions in the order {', '.join(ORDER)}; got {', '.join(builds) or 'none'}"
    started = [s["started"] for s in sessions]
    if started != sorted(started) or started[-1] - started[0] > MAX_SPAN_S:
        return "sessions are not in time order within two hours"
    for key in ("machine", "model", "tp_size"):
        if len({s[key] for s in sessions}) != 1:
            return f"sessions differ in {key}"
    pids = {s.get("server_pid") for s in sessions}
    if None in pids or len(pids) != len(sessions):
        return "each session needs a separate server process"
    binaries = {}
    for build in ("base", "head"):
        mine = [s for s in sessions if s["build"] == build]
        if len({(s["commit"], s["binary_sha256"]) for s in mine}) != 1:
            return f"the {build} sessions are not all of one build"
        binaries[build] = mine[0]["binary_sha256"]
        if expected and mine[0]["commit"] != expected[build]:
            return f"{build} was measured at {mine[0]['commit'][:12]}, this run needs {expected[build][:12]}"
    if not same_binary_ok and binaries["base"] == binaries["head"]:
        return "both builds are the same binary although engine code changed"

    names = [w[0] for w in WORKLOADS]
    warmup, first_base = sessions[0], sessions[1]
    if (warmup["commit"], warmup["binary_sha256"]) != (first_base["commit"], first_base["binary_sha256"]):
        return "the throwaway warmup did not run the measured base binary"
    if warmup["samples"] or warmup.get("warmup_workloads") != names * WARMUP_ROUNDS:
        return "the throwaway base session did not complete all unmeasured workload passes"
    for s in sessions:
        if s is not warmup and [x["workload"] for x in s["samples"]] != names * ROUNDS:
            return "a session does not hold every workload"
    for name, _, budget in WORKLOADS:
        samples = [x for s in sessions for x in s["samples"] if x["workload"] == name]
        for x in samples:
            try:
                check_generation(x.get("finish_reason"), x.get("generated_tokens"), budget)
            except GateError as exc:
                return f"{name}: {exc}"
        # The visible count is the numerator of client-observed tokens/s;
        # independently match generated work even if some tokens were hidden.
        for key in ("prompt_sha256", "prompt_tokens", "generated_tokens", "completion_tokens", "cached_prefix_tokens"):
            seen = {x[key] for x in samples}
            if len(seen) != 1 or None in seen:
                return f"{name}: requests differ in {key}: {', '.join(sorted(map(str, seen)))}"
        if any(type(x["completion_tokens"]) is not int or not 0 < x["completion_tokens"] <= x["generated_tokens"]
               for x in samples):
            return f"{name}: visible count exceeds generated work or is not a positive integer"
        if any(x["rounds"] <= 0 or any(not (math.isfinite(x[f]) and x[f] > 0) for f in METRICS.values())
               for x in samples):
            return f"{name}: a request has no usable timing"
        for build in ("base", "head"):
            for label, field in METRICS.items():
                pct = spread(sessions, build, name, field)
                if pct > max_drop_pct:
                    return f"{name}: {build} {label} varies by {pct:.1f}%, more than the {max_drop_pct:g}% limit"
    return None


def values(sessions, build, name, field):
    return [x[field] for s in sessions if s["build"] == build for x in s["samples"] if x["workload"] == name]


def spread(sessions, build, name, field):
    v = values(sessions, build, name, field)
    return 100.0 * (max(v) - min(v)) / statistics.median(v)


def changes(sessions):
    """{(workload, metric): (base median, head median, change in %)}"""
    out = {}
    for name, _, _ in WORKLOADS:
        for label, field in METRICS.items():
            b, h = (statistics.median(values(sessions, build, name, field)) for build in ("base", "head"))
            out[name, label] = (b, h, 100.0 * (h - b) / b)
    return out


def compare(sessions, max_drop_pct, expected=None, same_binary_ok=True):
    """Return (status, detail); status is 'passed', 'failed' or 'inconclusive'."""
    why = problem(sessions, max_drop_pct, expected, same_binary_ok)
    if why:
        return "inconclusive", why
    delta = changes(sessions)

    def show(key):
        b, h, pct = delta[key]
        return f"{key[0]} {b:.2f} -> {h:.2f} {key[1]} ({pct:+.1f}%)"

    slow = [k for k, (_, _, pct) in delta.items() if pct < -max_drop_pct]
    if slow:
        return "failed", f"{'; '.join(map(show, slow))}; limit -{max_drop_pct:g}%"
    worst = min(delta, key=lambda k: delta[k][2])
    return ("passed", f"head against base, {len(WORKLOADS)} workloads, worst: {show(worst)};"
            f" limit -{max_drop_pct:g}%; throwaway base excluded")


def print_table(sessions):
    for (name, label), (b, h, pct) in changes(sessions).items():
        s = [spread(sessions, build, name, METRICS[label]) for build in ("base", "head")]
        rounds = [statistics.median(values(sessions, build, name, "rounds")) for build in ("base", "head")]
        print(f"  {name:12s} {label:8s} base {b:8.3f} (spread {s[0]:.2f}%)  head {h:8.3f} (spread {s[1]:.2f}%)  {pct:+.2f}%  rounds {rounds[0]:g} -> {rounds[1]:g}")


def build_at(commit, directory):
    if (directory / ".git").exists():
        git("-C", str(directory), "checkout", "-q", "--detach", commit)
    else:
        git("worktree", "add", "-q", "--detach", str(directory), commit)
    subprocess.run(["cargo", "build", "--locked", "--release", "-p", "fuego"], cwd=directory, check=True)
    return directory / "target/release/fuego"


def run(base, port, out, serve_args):
    head_commit = git("rev-parse", "HEAD").strip()
    commits = {"base": git("merge-base", base, "HEAD").strip(), "head": head_commit}
    # Both builds come from clean checkouts under target/, which git ignores.
    binaries = {b: build_at(c, ROOT / f"target/speed-{b}") for b, c in commits.items()}
    url = f"http://127.0.0.1:{port}"
    sessions = []
    for index, build in enumerate(ORDER, 1):
        revision = "base" if build == "warmup" else build
        print(f"=== {build} {commits[revision][:12]} ===", flush=True)
        log = Path(f"{out}.{index:02d}-{build}.log")
        with log.open("w", encoding="utf-8") as f:
            server = subprocess.Popen(
                [binaries[revision], "serve", *serve_args, "--http-bind", f"127.0.0.1:{port}"],
                stdout=f, stderr=subprocess.STDOUT,
            )
        try:
            deadline = time.monotonic() + 300
            while True:
                if server.poll() is not None or time.monotonic() > deadline:
                    raise GateError(f"the {build} server did not start, see {log}")
                try:
                    get_health(url)
                    break
                except GateError:
                    time.sleep(1)
            pid, session = measure(url, build, commits[revision])
            if pid != server.pid:
                raise GateError("another process serves the model")
            sessions.append(session)
        finally:
            server.kill()
            server.wait()
        save(out, sessions)
    return sessions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--base", default="origin/main")
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--out", required=True)
    p.add_argument("--max-drop-pct", type=float, default=DEFAULT_MAX_DROP_PCT)
    p.add_argument("serve_args", nargs="+", metavar="-- SERVE_ARGS", help="arguments of 'fuego serve' without --http-bind")
    p = sub.add_parser("measure")
    p.add_argument("--url", required=True)
    p.add_argument("--build", choices=("warmup", "base", "head"), required=True,
                   help="warmup runs the base binary without keeping samples")
    p.add_argument("--commit", required=True, help="the commit this server was built from")
    p.add_argument("--out", required=True)
    p = sub.add_parser("compare")
    p.add_argument("--file", required=True)
    p.add_argument("--max-drop-pct", type=float, default=DEFAULT_MAX_DROP_PCT)
    p.add_argument("--scope", help="gate mode: the JSON of 'ci_gate.py scope'; prints one line for the gate list")
    p.add_argument("--commit", help="gate mode: the PR head")
    p.add_argument("--profile", help="gate mode: the profile of the running server")
    a = ap.parse_args()
    try:
        if a.cmd == "measure":
            sessions = load(a.out) if Path(a.out).exists() else []
            builds = tuple(s["build"] for s in sessions) + (a.build,)
            if builds != ORDER[:len(builds)]:
                raise GateError(f"append sessions in the order {', '.join(ORDER)}; got {', '.join(builds)}")
            commit = git("rev-parse", "--verify", "--end-of-options", f"{a.commit}^{{commit}}").strip()
            sessions.append(measure(a.url, a.build, commit)[1])
            save(a.out, sessions)
            return 0
        if a.cmd == "compare" and a.scope:
            scope = loads_strict_json(a.scope)
            sessions = load(a.file)
            for s in sessions:
                check_server(a.profile, load_profiles(), s)
            expected = {"base": scope["merge_base"], "head": a.commit}
            status, detail = compare(sessions, a.max_drop_pct, expected, scope["scope"] in ("gate-scripts", "non-engine"))
            print("speed", status, detail, sep="\t")
            return 0
        sessions = run(a.base, a.port, a.out, a.serve_args) if a.cmd == "run" else load(a.file)
        status, detail = compare(sessions, a.max_drop_pct)
        if status != "inconclusive":
            print_table(sessions)
        print(f"{status}: {detail}")
        return 0 if status == "passed" else 1
    except (GateError, OSError, subprocess.CalledProcessError, KeyError, TypeError, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
