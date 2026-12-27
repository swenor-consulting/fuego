#!/usr/bin/env python3
"""Scope and verdict decisions for scripts/ci_spark.sh. Needs no GPU; tested by scripts/test_ci_gate.py."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

_BENCH_DIR = str(Path(__file__).resolve().parents[1] / "bench")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)
from sse_reader import http_open  # noqa: E402

V1_PATH = Path(__file__).resolve().parents[1] / "bench/results/v1.json"
DEFAULT_MAX_DROP_PCT = 2.0

# server.rs is not Muse-only: ds_server.rs uses its request types, tool parser and overflow response.
MUSE_ONLY = {
    "crates/model/src/muse.rs",
    "crates/model/src/dflash2.rs",
    "crates/engine/src/saguaro.rs",
}
DEEPSEEK_ONLY = {
    "crates/model/src/deepseek_v41.rs",
    "crates/model/src/engram.rs",
    "crates/engine/src/ds_server.rs",
}
GATE_FILES = {
    "scripts/ci_spark.sh",
    "scripts/ci_gate.py",
    "scripts/spark_speed.py",
    "scripts/spark_parity.py",
    "scripts/test_ci_gate.py",
    "bench/ds1214_head_to_head.py",
    "bench/sse_reader.py",
    "bench/test_engine_contract.py",
    "bench/results/validate.py",
    "bench/results/test_validate.py",
}
BUILD_FILES = {"Cargo.toml", "Cargo.lock"}
SHARED_PREFIXES = ("crates/", ".cargo/", "rust-toolchain")

HOST_GATES = ("registry", "cargo")
LIVE_GATES = ("contract", "parity", "speed")


class GateError(Exception):
    """The run cannot start or continue: bad arguments, base ref or server."""


def classify(files):
    muse = any(f in MUSE_ONLY for f in files)
    deepseek = any(f in DEEPSEEK_ONLY for f in files)
    gate = any(f in GATE_FILES for f in files)
    shared = any(
        f in BUILD_FILES or (f.startswith(SHARED_PREFIXES) and f not in MUSE_ONLY | DEEPSEEK_ONLY)
        for f in files
    )
    if shared or (deepseek and (muse or gate)):
        scope, required = "shared", ["muse", "deepseek"]
    elif deepseek:
        scope, required = "deepseek-only", ["deepseek"]
    elif muse:
        scope, required = "muse-only", ["muse"]
    elif gate:
        scope, required = "gate-scripts", ["muse"]
    else:
        scope, required = "non-engine", []
    return {"scope": scope, "required_models": required, "changed_files": len(files)}


def git(*args):
    r = subprocess.run(["git", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise GateError(f"git {' '.join(args)}: {os.fsdecode(r.stderr).strip()}")
    return os.fsdecode(r.stdout)


def diff_scope(base):
    try:
        base_commit = git("rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}").strip()
    except GateError as e:
        raise GateError(f"base ref {base!r} not found; fetch it or pass --base <ref> ({e})") from None
    files = [f for f in git("diff", "-z", "--no-renames", "--name-only", f"{base_commit}...HEAD").split("\0") if f]
    if not files:
        raise GateError(f"no committed changes between {base!r} and HEAD; pass --base <ref> to name what this run must prove")
    merge_base = git("merge-base", base_commit, "HEAD").strip()
    return {**classify(files), "base": base, "base_commit": base_commit, "merge_base": merge_base}


def model_family(model_id):
    return next((fam for fam in ("deepseek", "muse") if fam in model_id.lower()), "")


def load_profiles():
    speed = json.loads(V1_PATH.read_text(encoding="utf-8"))["speed"]
    return {
        name: ({"deep": "deepseek"}.get(p["model"], p["model"]), p["sparks"])
        for name, p in speed.items()
        if (p.get("decode") or {}).get("code_python")
    }


def check_profile(profile, profiles):
    if profile and profile not in profiles:
        raise GateError(f"unknown --profile {profile!r}; choose one of: {', '.join(sorted(profiles))}")


def check_server(profile, profiles, health):
    if not profile:
        return
    served = (model_family(str(health.get("model") or "")), health.get("tp_size"))
    if served != profiles[profile]:
        raise GateError(
            f"--profile {profile} needs {profiles[profile][0]} with tp_size {profiles[profile][1]}, "
            f"but /health reports model {health.get('model')!r} with tp_size {health.get('tp_size')!r}"
        )


def get_json(url, path):
    try:
        with http_open(f"{url.rstrip('/')}{path}", timeout=10, ctx=f"cannot read {url}{path}") as r:
            return json.loads(r.read())
    except RuntimeError as e:
        raise GateError(str(e)) from None
    except (OSError, ValueError) as e:
        raise GateError(f"cannot read {url}{path}: {type(e).__name__}") from None


def preflight(url, profile, skip_regression, max_drop_pct):
    """Return the served model id, or '' without a server."""
    if not (math.isfinite(max_drop_pct) and max_drop_pct >= 0):
        raise GateError("--max-drop-pct must be a finite number >= 0")
    profiles = load_profiles()
    check_profile(profile, profiles)
    if not url:
        return ""
    if not profile and not skip_regression:
        raise GateError(f"--url needs --profile <{'|'.join(sorted(profiles))}> (or --skip-regression)")
    check_server(profile, profiles, get_json(url, "/health"))
    try:
        return get_json(url, "/v1/models")["data"][0]["id"]
    except (KeyError, IndexError, TypeError):
        raise GateError(f"{url}/v1/models lists no model") from None


def verdict(required, gates, served, dirty):
    """Decide the run from {gate: (status, detail)}; status is 'passed', 'failed' or
    'inconclusive', absent means not run."""

    def problem(gate):
        status, detail = gates.get(gate, ("not run", ""))
        return None if status == "passed" else f"{gate}: {status}" + (f" ({detail})" if detail else "")

    # One run proves one model. Every Spark can run Muse, so only DeepSeek may be left to the maintainer.
    target = served if served in required else ("muse" if "muse" in required else None)
    needed = ["registry"] + (["cargo"] if required else [])
    missing = []
    if target and target != served:
        missing.append(f"{'/'.join(LIVE_GATES)}: not run against {target}")
    elif target:
        needed += LIVE_GATES
    needed += [g for g, (status, _) in gates.items()
               if (g, status) != ("needles", "measured") and status != "passed" and g not in needed]
    missing = [p for p in map(problem, needed) if p] + missing
    if dirty:
        missing.append(f"clean commit: {dirty} uncommitted files")

    proven = served and not dirty and not any(problem(g) for g in HOST_GATES + LIVE_GATES)
    verified = [served] if proven else []
    return {
        "overall_status": "INCOMPLETE" if missing else "PASSED",
        "missing_gates": missing,
        "verified_models": verified,
        "pending_maintainer_models": [m for m in required if m != target],
    }


def read_gates(path):
    rows = (ln.split("\t") for ln in Path(path).read_text(encoding="utf-8").splitlines())
    return {gate: (status, detail) for gate, status, detail in rows}


def report(a):
    scope = json.loads(a.scope)
    gates = read_gates(a.gates)
    v = verdict(scope["required_models"], gates, model_family(a.model), a.dirty)

    def show(gate):
        status, detail = gates.get(gate, ("skipped", ""))
        return status + (f" ({detail})" if detail else "")

    receipt = {
        "overall_status": v["overall_status"],
        "missing_gates": v["missing_gates"],
        "commit": a.commit,
        "base_ref": scope["base"],
        "base_commit": scope["base_commit"],
        "dirty_files": a.dirty,
        "measured_at_utc": a.timestamp,
        "diff_scope": scope["scope"],
        "required_models": scope["required_models"],
        "verified_models": v["verified_models"],
        "pending_maintainer_models": v["pending_maintainer_models"],
        "arch": a.arch,
        "gpu": a.gpu,
        "cuda": a.cuda,
        "model": a.model or None,
        "profile": a.profile or None,
        "registry_and_validator": show("registry"),
        "cargo_test": show("cargo"),
        "engine_contract_suite": show("contract"),
        "exact_ar_parity": show("parity"),
        "decode_speed_check": show("speed"),
        "sparkmodelbench": show("sparkmodelbench"),
        "needles": show("needles"),
    }
    custom_drop = a.max_drop_pct != DEFAULT_MAX_DROP_PCT
    if custom_drop:
        receipt["max_drop_pct"] = a.max_drop_pct
    raw = json.dumps(receipt, indent=2) + "\n"
    Path(a.out).write_text(raw, encoding="utf-8")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def names(models):
        return ", ".join(models) or "none"

    print("\n=== COPY-PASTE SPARK CI PROOF FOR PR ===")
    print(f"- Overall: `{v['overall_status']}`")
    for m in v["missing_gates"]:
        print(f"  - Missing: `{m}`")
    print(f"- Commit: `{a.commit}` (dirty files: `{a.dirty}`)")
    print(f"- Diff Scope: `{scope['scope']}` against `{scope['base']}` `{scope['base_commit'][:12]}` (required models: `{names(scope['required_models'])}`)")
    print(f"- Verified Model(s): `{names(v['verified_models'])}` | Pending Maintainer Check: `{names(v['pending_maintainer_models'])}`")
    print(f"- Hardware: `{a.arch}` / `{a.gpu}` / CUDA `{a.cuda}`")
    print(f"- Timestamp (UTC): `{a.timestamp}`")
    print(f"- Registry & Validator: `{show('registry')}`")
    print(f"- Rust Workspace Tests (`cargo test --workspace`): `{show('cargo')}`")
    print(f"- Live Contract Suite (`bench/test_engine_contract.py`): `{show('contract')}` (model: `{a.model or 'n/a'}`)")
    print(f"- Exact AR Parity: `{show('parity')}`")
    print(f"- Decode Speed Check: `{show('speed')}`" + (f" (non-default `--max-drop-pct {a.max_drop_pct:g}`)" if custom_drop else ""))
    print(f"- SparkModelBench Protocol 4: `{show('sparkmodelbench')}`")
    print(f"- SparkModelBench Needles quality: `{show('needles')}`")
    print(f"- Receipt: `{a.out}` (sha256 prefix `{digest}`)")
    print("========================================")

    if v["missing_gates"]:
        print("=== [FUEGO CI INCOMPLETE: this is not a passing proof] ===")
        for m in v["missing_gates"]:
            print(f"  - {m}")
        return 1
    if v["pending_maintainer_models"]:
        print(f"=== [FUEGO CI GATES PASSED; still pending: {names(v['pending_maintainer_models'])}] ===")
    else:
        print("=== [ALL FUEGO CI GATES PASSED] ===")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("scope")
    p.add_argument("--base", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--url", default="")
    p.add_argument("--profile", default="")
    p.add_argument("--skip-regression", action="store_true")
    p.add_argument("--max-drop-pct", type=float, required=True)
    p = sub.add_parser("report")
    for name in ("out", "gates", "scope", "commit", "arch", "gpu", "cuda", "timestamp", "model", "profile"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--dirty", type=int, required=True)
    p.add_argument("--max-drop-pct", type=float, required=True)
    a = ap.parse_args()
    try:
        if a.cmd == "scope":
            print(json.dumps(diff_scope(a.base)))
        elif a.cmd == "preflight":
            print(preflight(a.url, a.profile, a.skip_regression, a.max_drop_pct))
        else:
            return report(a)
    except GateError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
