#!/usr/bin/env python3
"""Compare the single-stream decode speed of two builds on the same Spark: merge base against PR head.

  run      1 Spark: run a throwaway base session, then measure separate base, head, head, base sessions.
  measure  Append one session of a server you started yourself (2 or 4 Sparks) to a measurement file.
  compare  Decide from a measurement file. scripts/ci_spark.sh --speed-file does the same for its speed gate.
  muse-parity  Check raw/chat equivalence on one unchanged Muse base server, without comparing speed.

Tokens per second is rounds per second times tokens per round. Tokens per round depends on the exact
numerics: the same prompt after another cached prefix can need 80 rounds instead of 60. Therefore each
session clears the prefix cache and sends the workloads in one fixed order, and compare limits the loss of
both tokens per second and rounds per second.
"""
import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "scripts")]
from ci_gate import (DEFAULT_MAX_DROP_PCT, GateError, check_generation, check_reply, check_server,  # noqa: E402
                     git, model_family, OPTIONAL_SERVER_FIELDS, server_observation, SHIPPED_PACKAGE)
from ds1214_head_to_head import WORKLOADS, sse_chat  # noqa: E402
from sse_reader import detect_model_info, http_open, loads_strict_json, read_sse_stream, strict_json_error_kind  # noqa: E402

ORDER = ("warmup", "base", "head", "head", "base")
ROUNDS = 2
WARMUP_ROUNDS = 3
MAX_SPAN_S = 2 * 3600
METRICS = {"tok/s": "decode_tps", "rounds/s": "rounds_per_s"}


def host_activity():
    """Best-effort Linux diagnostics; absence or activity does not decide the gate."""
    load = processes = None
    try:
        load = os.getloadavg()
    except OSError:
        pass
    try:
        with Path("/proc/stat").open() as stat:
            for line in stat:
                if line.startswith("processes "):
                    processes = int(line.split()[1])
                    break
    except (OSError, ValueError):
        pass
    return load, processes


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


def muse_speed_prompt(user_text):
    """Freeze the legacy Muse thinking-off framing for the speed gate, not the live chat API."""
    return (
        "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\n"
        "Reasoning strength: 0.\n\nUse the appropriate recipient for each message:\n\n"
        '- "self": private reasoning and tool planning.\n- "user": final response to the user.\n\n'
        '# Valid recipients: "self", "user".<|eot|><|start|>user<|message|>'
        + user_text.replace("<|", "< |")
        + "<|eot|><|start|>assistant to=user<|message|>"
    )


def sse_muse_raw(url, model, prompt, max_tokens):
    # Match the thinking-off chat GenerateJob. The prompt already includes the special tokens.
    body = {
        "model": model, "prompt": prompt, "add_special_tokens": False, "max_tokens": max_tokens,
        "temperature": 0.0, "top_p": 1.0, "use_spec": True, "ignore_eos": False, "stream": True,
    }
    path = "/v1/completions"
    req = urllib.request.Request(
        url.rstrip("/") + path, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    t0 = time.perf_counter()
    with http_open(req, timeout=300, ctx=path) as resp:
        return read_sse_stream(resp, model=model, max_tokens=max_tokens, t0=t0, raw_completion=True)


def speed_chat(url, model, prompt, max_tokens):
    return sse_chat(url, model, [{"role": "user", "content": prompt}], max_tokens,
                    extra={"reasoning_effort": "none"})


def reset_cache(url, model):
    # With one token and no drafts, both builds use plain AR and invalidate the prefix cache.
    reset = sse_chat(
        url, model, [{"role": "user", "content": "Say hello."}], 1,
        extra={"reasoning_effort": "none", "use_spec": False}, allow_empty_completion=True,
    )
    check_reply(reset, 1)


def muse_transport_parity(url):
    """Compare four alternating passes on one base server, with the normal reset before each pass."""
    model = detect_model_info(url)[0]
    if model_family(model) != "muse":
        raise GateError("muse-parity needs a Muse base server")
    pid = server_pid()
    reference = {}
    mismatches = []
    for transport in ("chat", "raw", "raw", "chat"):
        reset_cache(url, model)
        for name, text, budget in WORKLOADS:
            if transport == "chat":
                reply = speed_chat(url, model, text, budget)
            else:
                try:
                    reply = sse_muse_raw(url, model, muse_speed_prompt(text), budget)
                except RuntimeError as exc:
                    raise GateError(f"raw {name}: {exc}") from None
            check_reply(reply, budget)
            if server_pid() != pid:
                raise GateError("the server changed during the parity check")
            timings = reply["timings"]
            sample = {
                "prompt_tokens": reply["prompt_tokens"],
                "generated_tokens": timings["completion_tokens"],
                "completion_tokens": reply["completion_tokens"],
                "cached_prefix_tokens": timings["cached_prefix_tokens"],
                "rounds": timings["rounds"],
                "finish_reason": reply["finish_reason"],
                "answer_sha256": hashlib.sha256(reply["_text"].encode("utf-8")).hexdigest(),
            }
            if sample["rounds"] <= 0:
                raise GateError(f"{transport} {name}: no decode rounds")
            expected = reference.setdefault(name, sample)
            for key, value in sample.items():
                if value != expected[key]:
                    mismatches.append(f"{transport} {name} {key}: {value} != {expected[key]}")
            print(f"{transport} {name}: {sample}; {reply['decode_tps']} tok/s", flush=True)
    if mismatches:
        raise GateError("; ".join(mismatches))


def measure(url, build, commit):
    pid = server_pid()
    health = get_health(url)
    model = detect_model_info(url)[0]
    if health.get("model") != model:
        raise GateError(f"/health model {health.get('model')!r} differs from /v1/models {model!r}")
    muse = model_family(model) == "muse"
    request = sse_muse_raw if muse else speed_chat
    workloads = []
    for name, text, budget in WORKLOADS:
        prompt = muse_speed_prompt(text) if muse else text
        workloads.append((name, prompt, budget, hashlib.sha256(prompt.encode("utf-8")).hexdigest()))
    session = {
        "build": build,
        "commit": commit,
        "started": time.time(),
        "machine": hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest()[:12],
        "server_pid": pid,
        "binary_sha256": hashlib.sha256(Path(f"/proc/{pid}/exe").read_bytes()).hexdigest(),
        **server_observation(health),
        "samples": [],
    }
    thermal = build == "warmup"
    load_start, processes_start = host_activity()
    started = time.monotonic()
    if thermal:
        session["warmup_workloads"] = []
    else:
        session["warmup_samples"] = []
    for pass_no in range(WARMUP_ROUNDS if thermal else ROUNDS + 1):
        reset_cache(url, model)
        for name, prompt, max_tokens, prompt_sha256 in workloads:
            try:
                r = request(url, model, prompt, max_tokens)
            except RuntimeError as exc:
                raise GateError(f"{build} pass {pass_no} {name}: {exc}") from None
            t = r["timings"]
            check_reply(r, max_tokens)
            if server_pid() != pid:
                raise GateError("the server changed during the measurement")
            if thermal:
                session["warmup_workloads"].append(name)
                continue
            rounds = t["rounds"]
            sample = {
                "workload": name,
                "prompt_sha256": prompt_sha256,
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "generated_tokens": t["completion_tokens"],
                "finish_reason": r["finish_reason"],
                "cached_prefix_tokens": t["cached_prefix_tokens"],
                "decode_mode": t["mode"],
                "rounds": rounds,
                "decode_tps": r["decode_tps"],
                "rounds_per_s": round(1e3 * rounds / max(r["total_ms"] - r["ttft_ms"], 1e-3), 4),
            }
            unmeasured = pass_no == 0
            session["warmup_samples" if unmeasured else "samples"].append(sample)
            label = "process warm-up (unmeasured)" if unmeasured else f"pass {pass_no}"
            print(f"  [{build} {label} {name:12s}] {sample['decode_tps']:6.2f} tok/s"
                  f" | {rounds} rounds at {sample['rounds_per_s']:.3f}/s"
                  f" | {sample['generated_tokens']} generated ({sample['finish_reason']})"
                  f", {sample['cached_prefix_tokens']} cached", flush=True)
        if not thermal and pass_no == 0:
            print(f"  [{build} process warm-up] 1 unmeasured pass: {time.monotonic() - started:.1f}s", flush=True)
    if thermal:
        print(f"  [base warmup] {WARMUP_ROUNDS} unmeasured passes: {time.monotonic() - started:.1f}s", flush=True)
    load_end, processes_end = host_activity()
    session["host_activity"] = {
        "load_average_start": load_start,
        "load_average_end": load_end,
        "processes_started": (processes_end - processes_start if processes_start is not None
                              and processes_end is not None and processes_end >= processes_start else None),
    }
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


def problem(sessions, max_drop_pct, expected=None, same_binary_ok=True, *, identical_programs_verified=False):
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
    if identical_programs_verified:
        if binaries["base"] != binaries["head"]:
            return "--identical-programs-verified requires identical executable digests"
        if not isinstance(binaries["base"], str) or not re.fullmatch(r"[0-9a-f]{64}", binaries["base"]):
            return "--identical-programs-verified needs the executable's SHA-256 digest"
    elif not same_binary_ok and binaries["base"] == binaries["head"]:
        return ("base and head programs are byte-identical; verify that both revisions were built, "
                "then rerun with --identical-programs-verified")

    names = [w[0] for w in WORKLOADS]
    warmup, first_base = sessions[0], sessions[1]
    if (warmup["commit"], warmup["binary_sha256"]) != (first_base["commit"], first_base["binary_sha256"]):
        return "the throwaway warmup did not run the measured base binary"
    if warmup["samples"] or warmup.get("warmup_workloads") != names * WARMUP_ROUNDS:
        return "the throwaway base session did not complete all unmeasured workload passes"
    measured = sessions[1:]
    for s in measured:
        if [x["workload"] for x in s["samples"]] != names * ROUNDS:
            return "a session does not hold every workload"
        if [x["workload"] for x in s.get("warmup_samples", [])] != names:
            return "a measured session needs one unmeasured process warm-up pass through every workload"
    identity = ("prompt_sha256", "prompt_tokens", "generated_tokens", "completion_tokens", "cached_prefix_tokens")
    for i, (name, _, budget) in enumerate(WORKLOADS):
        samples = [x for s in measured for x in s["samples"] if x["workload"] == name]
        process_warmups = [s["warmup_samples"][i] for s in measured]
        for x in (*samples, *process_warmups):
            try:
                check_generation(x.get("finish_reason"), x.get("generated_tokens"), budget,
                                 visible=x.get("completion_tokens"), rounds=x.get("rounds"), has_text=True)
            except GateError as exc:
                return f"{name}: {exc}"
        # The visible count is the numerator of client-observed tokens/s;
        # independently match generated work even if some tokens were hidden.
        for key in identity:
            seen = {x[key] for x in samples}
            if len(seen) != 1 or None in seen:
                return f"{name}: requests differ in {key}: {', '.join(sorted(map(str, seen)))}"
        if any(x.get(key) != samples[0][key] for x in process_warmups for key in identity):
            return f"{name}: process warm-up does not match the measured prompt, token counts or cached prefix"
        if any(x["rounds"] <= 0 or any(not (math.isfinite(x[f]) and x[f] > 0) for f in METRICS.values())
               for x in (*samples, *process_warmups)):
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


def compare(sessions, max_drop_pct, expected=None, same_binary_ok=True, *, identical_programs_verified=False):
    """Return (status, detail); status is 'passed', 'failed' or 'inconclusive'."""
    why = problem(sessions, max_drop_pct, expected, same_binary_ok, identical_programs_verified=identical_programs_verified)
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
            f" limit -{max_drop_pct:g}%; thermal and process warm-ups excluded")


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
    subprocess.run(["cargo", "build", "--locked", "--release", "-p", SHIPPED_PACKAGE], cwd=directory, check=True)
    return directory / "target/release" / SHIPPED_PACKAGE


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
    p.add_argument("--server-file", help="gate mode: observed live server identity from preflight")
    p.add_argument("--identical-programs-verified", action="store_true", help="gate mode: operator verified both builds")
    p = sub.add_parser("muse-parity", help="compare old chat and raw speed requests on the same Muse base build")
    p.add_argument("--url", required=True)
    a = ap.parse_args()
    try:
        if a.cmd == "muse-parity":
            muse_transport_parity(a.url)
            print("PASS: Muse chat and raw speed workloads match")
            return 0
        if a.cmd == "measure":
            sessions = load(a.out) if Path(a.out).exists() else []
            builds = tuple(s["build"] for s in sessions) + (a.build,)
            if builds != ORDER[:len(builds)]:
                raise GateError(f"append sessions in the order {', '.join(ORDER)}; got {', '.join(builds)}")
            commit = git("rev-parse", "--verify", "--end-of-options", f"{a.commit}^{{commit}}").strip()
            sessions.append(measure(a.url, a.build, commit)[1])
            save(a.out, sessions)
            return 0
        if a.cmd == "compare" and a.identical_programs_verified and not a.scope:
            raise GateError("--identical-programs-verified requires gate scope")
        if a.cmd == "compare" and a.scope:
            scope = loads_strict_json(a.scope)
            sessions = load(a.file)
            if a.profile:
                if not a.server_file:
                    raise GateError("gate speed comparison needs --server-file with the live profile")
                live = loads_strict_json(Path(a.server_file).read_text(encoding="utf-8"))
                profiles = scope["profile_definitions"]
                for s in sessions:
                    source = f"{s['build']} speed session"
                    is_head = s["build"] == "head"
                    check_server(a.profile, profiles, s, source=source, require_default=is_head)
                    if "topology" not in s:
                        raise GateError(f"{source} did not record topology; make a new speed receipt")
                    keys = ("max_model_len",)
                    if is_head:
                        keys += ("default_reasoning_effort", "supported_reasoning_efforts", *OPTIONAL_SERVER_FIELDS)
                    for key in keys:
                        if (key in s) != (key in live) or type(s.get(key)) is not type(live.get(key)) or s.get(key) != live.get(key):
                            raise GateError(f"{source} {key} {s.get(key)!r} differs from live /health {live.get(key)!r}")
                mode = profiles[a.profile].get("decode_mode")
                if mode is not None:
                    suffix = mode.startswith("-")
                    for s in sessions:
                        if s["build"] == "warmup":
                            continue
                        for kind in ("samples", "warmup_samples"):
                            for sample in s.get(kind, []):
                                observed = sample.get("decode_mode")
                                if not isinstance(observed, str) or not (observed.endswith(mode) if suffix else observed == mode):
                                    raise GateError(f"{s['build']} speed session {kind} {sample['workload']}: "
                                                    f"needs decode_mode {mode!r}; observed {observed!r}")
            expected = {"base": scope["merge_base"], "head": a.commit}
            status, detail = compare(sessions, a.max_drop_pct, expected, scope["same_binary_ok"],
                                     identical_programs_verified=a.identical_programs_verified)
            print("speed", status, detail, sep="\t")
            if a.identical_programs_verified and status != "inconclusive":
                attested = dict(statement="base and head programs are byte-identical; both builds verified by the operator",
                                binary_sha256=sessions[1]["binary_sha256"], base_commit=expected["base"],
                                head_commit=expected["head"])
                print("identical_programs", "passed", json.dumps(attested), sep="\t")
            return 0
        sessions = run(a.base, a.port, a.out, a.serve_args) if a.cmd == "run" else load(a.file)
        status, detail = compare(sessions, a.max_drop_pct)
        if status != "inconclusive":
            print_table(sessions)
        print(f"{status}: {detail}")
        return 0 if status == "passed" else 1
    except (GateError, OSError, subprocess.CalledProcessError, KeyError, TypeError, RuntimeError) as e:
        if a.cmd == "muse-parity":
            print(f"FAIL: {e}", file=sys.stderr)
            return 1
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
