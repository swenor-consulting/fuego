#!/usr/bin/env python3
"""Scope and verdict decisions for scripts/ci_spark.sh. Needs no GPU; tested by scripts/test_ci_gate.py."""
import argparse
import ast
import hashlib
import json
import math
import os
import subprocess
import sys
import tomllib
from pathlib import Path, PurePosixPath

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
    "bench/stage3.py",
    "bench/test_engine_contract.py",
    "bench/results/validate.py",
    "bench/results/test_validate.py",
}
BUILD_FILES = {"Cargo.toml", "Cargo.lock"}
SHARED_PREFIXES = ("crates/", ".cargo/", "rust-toolchain", ".github/spark-proofs/")
SCOPE_GATE = "scripts/ci_gate.py"
ISOLATED_CRATES = {
    "crates/h3": ("h3-only", ".github/spark-proofs/h3.md"),
    "crates/drama3": ("drama3-only", ".github/spark-proofs/drama3.md"),
    "crates/magi2": ("magi2-only", ".github/spark-proofs/magi2.md"),
}
SERVER_CRATE = "crates/engine"
DEPENDENCY_TABLES = (
    "dependencies", "build-dependencies", "dev-dependencies",
    "build_dependencies", "dev_dependencies",
)

HOST_GATES = ("registry", "cargo")
LIVE_GATES = ("contract", "parity", "speed")


class GateError(Exception):
    """The run cannot start or continue: bad arguments, base ref or server."""


def check_generation(finish, generated, budget, *, visible, rounds, has_text):
    """Validate the budget and cross-check visible output against generated work."""
    if (finish not in ("stop", "length") or type(generated) is not int or not 0 <= generated <= budget
            or (finish == "length" and generated != budget)):
        raise GateError(f"incomplete comparison: generated {generated}/{budget} tokens with finish_reason={finish!r}")
    if type(visible) is not int or not int(has_text) <= visible <= generated:
        raise GateError(f"inconsistent completion: visible count {visible!r}, generated {generated}, text present {has_text}")
    if generated == 0 and (rounds != 0 or finish != "stop"):
        raise GateError(f"inconsistent completion: zero generated tokens with {rounds} rounds and finish_reason={finish!r}")


def check_reply(reply, budget):
    timings = reply["timings"]
    check_generation(reply["finish_reason"], timings["completion_tokens"], budget,
                     visible=reply["completion_tokens"], rounds=timings["rounds"], has_text=bool(reply["_text"]))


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


def git(*args, input=None):
    r = subprocess.run(
        ["git", "--no-replace-objects", "--literal-pathspecs", *args],
        # Older Git may still attempt a lazy fetch; deny every transport there too.
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""},
        input=input, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if r.returncode != 0:
        raise GateError(f"git {' '.join(args)}: {os.fsdecode(r.stderr).strip()}")
    return os.fsdecode(r.stdout)


def committed_blob(head, path):
    entry = git("ls-tree", "--full-tree", head, "--", path)
    if not entry.startswith(("100644 blob ", "100755 blob ")):
        raise ValueError(f"{path!r} is not a regular committed file at {head}")
    return entry.split(maxsplit=3)[2]


def committed_file(head, path):
    oid = committed_blob(head, path)
    try:
        return git("cat-file", "blob", oid)
    except GateError as e:
        raise GateError(f"cannot read committed blob for {path!r} at {head}: {e}") from None


def committed_manifest(head, folder):
    return tomllib.loads(committed_file(head, (PurePosixPath(folder) / "Cargo.toml").as_posix()))


def local_dependency(parent, path):
    parts = list(PurePosixPath(parent).parts)
    child = PurePosixPath(path)
    if not path or child.is_absolute() or "\\" in path:
        raise ValueError("not a repository-relative Cargo dependency")
    # A parent traversal after descending can hide a symlink or missing directory.
    descending = False
    for part in child.parts:
        if part == "..":
            if descending or not parts:
                raise ValueError("cannot resolve Cargo dependency path from Git")
            parts.pop()
        else:
            descending = True
            parts.append(part)
    return PurePosixPath(*parts).as_posix()


def check_workspace_manifest(folder, manifest):
    if "workspace" in manifest or "workspace" in manifest.get("package", {}):
        raise ValueError(f"nested Cargo workspace, proof cannot carry: {folder}/Cargo.toml")


def check_source_path(folder, path):
    if not isinstance(path, str):
        raise ValueError(f"invalid explicit Cargo source path in {folder}/Cargo.toml")
    normalized = PurePosixPath(os.path.normpath(path))
    if normalized.is_absolute() or normalized.parts[:1] == ("..",) or "\\" in path:
        raise ValueError(f"explicit Cargo source path {path!r} leaves {folder}")


def check_source_paths(folder, manifest, package):
    build = package.get("build", False)
    if not isinstance(build, bool):
        check_source_path(folder, build)
    library = manifest.get("lib", {})
    if "path" in library:
        check_source_path(folder, library["path"])
    for kind in ("bin", "test", "bench", "example"):
        for target in manifest.get(kind, ()):
            if "path" in target:
                check_source_path(folder, target["path"])


def local_crates(head, crate, *, check_targets=False):
    """Walk committed path dependencies regardless of features, target or dependency kind."""
    root = committed_manifest(head, ".")
    if "patch" in root or "replace" in root or git("ls-tree", "--full-tree", head, "--", ".cargo"):
        raise ValueError("Cargo source/path overrides are not supported")
    inherited = root["workspace"].get("dependencies", {})
    todo = [crate]
    seen = set()
    checked_workspaces = {PurePosixPath(".")}
    while todo:
        folder = todo.pop()
        if folder in seen:
            continue
        seen.add(folder)
        manifest = committed_manifest(head, folder)
        check_workspace_manifest(folder, manifest)
        directory = PurePosixPath(folder)
        for parent in directory.parents:
            if parent in checked_workspaces:
                break
            if git("ls-tree", "--full-tree", head, "--", (parent / "Cargo.toml").as_posix()):
                check_workspace_manifest(parent, committed_manifest(head, parent))
            checked_workspaces.add(parent)
        checked_workspaces.add(directory)
        package = manifest["package"]
        name = package["name"]
        if not isinstance(name, str) or (folder == SERVER_CRATE and name != "fuego"):
            raise ValueError(f"unexpected package name in {folder}/Cargo.toml")
        if check_targets:
            check_source_paths(folder, manifest, package)
        for table in (manifest, *manifest.get("target", {}).values()):
            for key in DEPENDENCY_TABLES:
                for name, spec in table.get(key, {}).items():
                    parent = folder
                    if isinstance(spec, dict) and "workspace" in spec:
                        if spec["workspace"] is not True:
                            raise ValueError(f"invalid workspace dependency {name} in {folder}/Cargo.toml")
                        spec, parent = inherited[name], "."
                    if isinstance(spec, str):
                        continue  # Registry version; not a local edge.
                    if not isinstance(spec, dict) or "git" in spec or "workspace" in spec:
                        raise ValueError(f"unsupported dependency {name} in {folder}/Cargo.toml")
                    if "path" in spec:
                        if not isinstance(spec["path"], str):
                            raise ValueError(f"invalid path of {name} in {folder}/Cargo.toml")
                        todo.append(local_dependency(parent, spec["path"]))
                    elif not isinstance(spec["version"], str):
                        raise ValueError(f"invalid version of {name} in {folder}/Cargo.toml")
    return seen


def server_isolated(head, crate, *, explain_git_error=False):
    """Prove non-reachability in the committed local graph, not in Cargo's active feature set."""
    try:
        if not isinstance(committed_manifest(head, crate)["package"]["name"], str):
            return False
        return not any(path == crate or path.startswith(crate + "/") for path in local_crates(head, SERVER_CRATE))
    except (GateError, ValueError, TypeError, KeyError, AttributeError) as e:
        if explain_git_error and isinstance(e, GateError):
            raise
        return False


def is_documentation(path):
    return path != "CONTRIBUTING.md" and path.endswith(".md") and ("/" not in path or path.startswith("docs/"))


def diff_scope(base, *, head=None, explain_git_error=False):
    try:
        base_commit = git("rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}").strip()
    except GateError as e:
        raise GateError(f"base ref {base!r} not found; fetch it or pass --base <ref> ({e})") from None
    head = head or git("rev-parse", "--verify", "HEAD").strip()
    merge_base = git("merge-base", base_commit, head).strip()
    files = [
        f for f in git("diff", "-z", "--no-renames", "--no-relative", "--name-only", merge_base, head).split("\0")
        if f
    ]
    if not files:
        raise GateError(f"no committed changes between {base!r} and HEAD; pass --base <ref> to name what this run must prove")
    result = {**classify(files), "base": base, "base_commit": base_commit, "merge_base": merge_base}
    if result["scope"] != "shared" and SCOPE_GATE not in files:
        return result

    # A different policy cannot grant its own relief. Maintainers run this scope
    # command from a trusted copy of the base gate, not from the candidate's code.
    try:
        base_source = git("show", f"{base_commit}:{SCOPE_GATE}")
        if SCOPE_GATE in files:
            # The pre-isolation base still requires its original Muse gate-script proof.
            if any(isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "ISOLATED_CRATES" for t in node.targets)
                   for node in ast.parse(base_source).body):
                result.update(scope="shared", required_models=["muse", "deepseek"])
            return result
        if merge_base != base_commit or base_source != Path(__file__).read_text(encoding="utf-8"):
            return result
    except (GateError, OSError, SyntaxError, UnicodeError) as e:
        if explain_git_error and isinstance(e, GateError):
            raise
        return {**result, "scope": "shared", "required_models": ["muse", "deepseek"]}
    for crate, (scope, proof) in ISOLATED_CRATES.items():
        prefix = crate + "/"
        if (any(f.startswith(prefix) for f in files)
                and all(f.startswith(prefix) or is_documentation(f) for f in files)
                and server_isolated(head, crate, explain_git_error=explain_git_error)):
            result.update(scope=scope, required_models=[], required_crate_proof=proof)
            break
    return result


def proof_entry(head, crate):
    entries = [
        node.value for node in ast.parse(committed_file(head, SCOPE_GATE)).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "ISOLATED_CRATES" for t in node.targets)
    ]
    if len(entries) != 1 or not isinstance(entries[0], ast.Dict):
        raise ValueError(f"cannot read the isolated-crate list in {SCOPE_GATE}")
    values = [
        ast.literal_eval(value) for key, value in zip(entries[0].keys, entries[0].values)
        if isinstance(key, ast.Constant) and key.value == crate
    ]
    if len(values) != 1:
        raise ValueError(f"cannot read the {crate} entry in {SCOPE_GATE}")
    return values[0]


def proof_file(head, path):
    contents = committed_file(head, path)
    if not contents.strip():
        raise ValueError(f"empty proof file {path!r} at {head}")
    return contents


def proof_input(path, crates):
    if path in BUILD_FILES or path == ".cargo" or path.startswith((".cargo/", "rust-toolchain")):
        return True
    if any(path == crate or path.startswith(crate + "/") for crate in crates):
        return True
    # Ancestor attributes affect checkout; ancestor manifests can supply Cargo workspace settings.
    if path == ".gitattributes" or path.endswith(("/.gitattributes", "/Cargo.toml")):
        prefix = path[:path.rfind("/") + 1]
        return any(crate.startswith(prefix) for crate in crates)
    return False


def check_proof_modes(commit, entries, crates):
    for entry in entries:
        if entry and not entry.startswith(("100644 blob ", "100755 blob ")):
            path = entry.split("\t", 1)[1]
            if proof_input(path, crates):
                raise ValueError(f"{path!r} is not a regular committed file at {commit}")


def check_proof_blobs(commit, entries, crates):
    # With no proof-input diff, checking the final tree also covers the proven blobs.
    blobs = {}
    for entry in entries:
        if entry:
            metadata, path = entry.split("\t", 1)
            if proof_input(path, crates):
                blobs.setdefault(metadata.rsplit(" ", 1)[1], path)
    try:
        checks = git("cat-file", "--batch-check=%(objecttype) %(objectname)",
                     input="".join(f"{oid}\n" for oid in blobs).encode("ascii"))
    except GateError as e:
        raise GateError(f"cannot verify proof-input blobs at {commit}: {e}") from None
    for (oid, path), check in zip(blobs.items(), checks.splitlines(), strict=True):
        if check != f"blob {oid}":
            raise ValueError(f"cannot verify proof-input blobs at {commit}: missing or invalid {oid} for {path!r}")


def crate_proof(proven, base):
    result = dict(proven=None, head=None, base=None, crate=None, changed_paths=None, status="NOT VALID",
                  not_checked=["same pull request", "Spark receipt", "build inputs outside Git",
                               "The reviewer checks external sources reached by #[path], include!, include_bytes!,"
                               " include_str!, or build scripts; the gate does not follow them."])
    try:
        for key, ref in (("proven", proven), ("head", "HEAD"), ("base", base)):
            result[key] = git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").strip()
        p, h, b = result["proven"], result["head"], result["base"]
        paths = git("diff", "-z", "--no-renames", "--no-relative", "--ignore-submodules=none",
                    "--name-only", p, h).split("\0")[:-1]
        result["changed_paths"] = paths
        proven_tree = git("ls-tree", "-r", "-z", "--full-tree", p).split("\0")
        head_tree = proven_tree if p == h else git("ls-tree", "-r", "-z", "--full-tree", h).split("\0")
        # Give a path and commit for workspace inputs before Cargo can reject isolation.
        check_proof_modes(p, proven_tree, ())
        if p != h:
            check_proof_modes(h, head_tree, ())
        scope = diff_scope(b, head=h, explain_git_error=True)
        if scope["merge_base"] != b:
            raise ValueError("head is not up to date with base")
        crate = next((path for path, (name, _) in ISOLATED_CRATES.items() if name == scope["scope"]), None)
        if not crate:
            raise ValueError(f"head scope is {scope['scope']}, not an isolated crate")
        result["crate"] = crate
        try:
            git("merge-base", "--is-ancestor", p, h)
        except GateError as e:
            raise ValueError(f"proven commit is not a verified ancestor of head ({e})") from None
        crates = local_crates(p, crate, check_targets=True)
        if p != h:
            crates |= local_crates(h, crate, check_targets=True)
        check_proof_modes(p, proven_tree, crates)
        if p != h:
            check_proof_modes(h, head_tree, crates)
        for path in paths:
            if proof_input(path, crates):
                raise ValueError(f"proof input changed: {path}")
        # The lockfile must be present in the tree as well as readable without a fetch.
        committed_blob(h, "Cargo.lock")
        check_proof_blobs(h, head_tree, crates)
        entry = ISOLATED_CRATES[crate]
        proof = entry[1]
        if proof_file(p, proof) != proof_file(h, proof):
            raise ValueError(f"proof file changed: {proof}")
        if proof_entry(p, crate) != entry:
            raise ValueError(f"{crate} entry changed in {SCOPE_GATE}")
    except (GateError, ValueError, TypeError, KeyError, AttributeError, SyntaxError, OSError) as e:
        return {**result, "reason": str(e)}
    return {**result, "status": "VALID", "reason": "crate proof inputs unchanged"}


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
    # The base scope probe must not import code from the candidate checkout.
    bench_dir = str(V1_PATH.parents[1])
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    from sse_reader import http_open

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
    p = sub.add_parser("crate-proof", help="check whether isolated-crate proof inputs match an earlier head")
    p.add_argument("--base", required=True)
    p.add_argument("--proven", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--scope", required=True)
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
        if a.cmd in ("preflight", "report"):
            proof = json.loads(a.scope).get("required_crate_proof")
            if proof:
                raise GateError(f"text-model gate does not prove this scope; use the DGX Spark proof in {proof}")
        if a.cmd == "scope":
            print(json.dumps(diff_scope(a.base)))
        elif a.cmd == "crate-proof":
            result = crate_proof(a.proven, a.base)
            print(json.dumps(result))
            return 0 if result["status"] == "VALID" else 1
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
