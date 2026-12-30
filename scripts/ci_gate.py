#!/usr/bin/env python3
"""Scope and verdict decisions for scripts/ci_spark.sh. Needs no GPU; tested by scripts/test_ci_gate.py."""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tomllib
from collections import defaultdict
from pathlib import Path, PurePosixPath

V1_PATH = Path(__file__).resolve().parents[1] / "bench/results/v1.json"
DEFAULT_MAX_DROP_PCT = 2.0

TIERS = "spark-tiers.toml"
RESULTS = "bench/results/v1.json"
FIRST_INSTALL = "first installation: profile definitions from this change, to be confirmed by the reviewer"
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
    "bench/TESTING_PROTOCOL.md",
}
BUILD_FILES = {"Cargo.toml", "Cargo.lock"}
SCOPE_GATE = "scripts/ci_gate.py"
SHARED_PREFIXES = (".cargo/", "rust-toolchain", ".github/spark-proofs/", "crates/cuda-build/")
REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"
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


def tier_policy(policy):
    tiers = {key: policy["tiers"][key] for key in sorted(policy["tiers"], key=int)
             if policy["tiers"][key]["status"] != "open"}
    for key, tier in tiers.items():
        if tier["status"] != "ready" or not all(isinstance(tier[field], str) and tier[field]
                                                for field in ("model", "crate", "package", "profile", "setup", "model_id")):
            raise ValueError(f"invalid Spark tier {key}")
        if (int(key) < 1 or tier.get("topology_source") not in (None, "fixed")
                or (int(key) > 1 and tier.get("topology_source") != "fixed"
                    and not (isinstance(tier.get("topology"), str) and tier["topology"]))):
            raise ValueError(f"invalid run settings for Spark tier {key}")
    if not tiers or len({tier["profile"] for tier in tiers.values()}) != len(tiers):
        raise ValueError("the Spark tier policy needs distinct active profiles")
    return tiers, policy["shared_crate_exceptions"], policy["crate_proofs"]


def git(*args, input=None, allow_no_match=False):
    r = subprocess.run(
        ["git", "--no-replace-objects", "--literal-pathspecs", *args],
        # Older Git may still attempt a lazy fetch; deny every transport there too.
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""},
        input=input, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if r.returncode != 0 and not (allow_no_match and r.returncode == 1):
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
        raise ValueError(f"not a repository-relative Cargo dependency path: {path!r}")
    # A parent traversal after descending can hide a symlink or missing directory.
    descending = False
    for part in child.parts:
        if part == "..":
            if descending or not parts:
                raise ValueError(f"cannot resolve Cargo dependency path {path!r} from Git")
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


def local_crates(head, crate, *, check_targets=False, manifests=None, verify_names=False):
    """Walk committed path dependencies regardless of features, target or dependency kind."""
    if manifests is None:
        manifests = {}

    def read(folder):
        if folder not in manifests:
            manifests[folder] = committed_manifest(head, folder)
        return manifests[folder]

    root = read(".")
    if "patch" in root or "replace" in root or git("ls-tree", "--full-tree", head, "--", ".cargo"):
        raise ValueError("Cargo source/path overrides are not supported")
    inherited = root["workspace"].get("dependencies", {})
    todo = [crate]
    seen = set()
    expected = []
    checked_workspaces = {PurePosixPath(".")}
    while todo:
        folder = todo.pop()
        if folder in seen:
            continue
        seen.add(folder)
        manifest = read(folder)
        check_workspace_manifest(folder, manifest)
        directory = PurePosixPath(folder)
        for parent in directory.parents:
            if parent in checked_workspaces:
                break
            if git("ls-tree", "--full-tree", head, "--", (parent / "Cargo.toml").as_posix()):
                check_workspace_manifest(parent, read(parent.as_posix()))
            checked_workspaces.add(parent)
        checked_workspaces.add(directory)
        package = manifest["package"]
        name = package["name"]
        if not isinstance(name, str):
            raise ValueError(f"unexpected package name in {folder}/Cargo.toml")
        if check_targets:
            check_source_paths(folder, manifest, package)
        for table in (manifest, *manifest.get("target", {}).values()):
            for key in DEPENDENCY_TABLES:
                for name, spec in table.get(key, {}).items():
                    parent = folder
                    if isinstance(spec, dict) and "workspace" in spec:
                        if spec["workspace"] is not True or (verify_names and spec.keys() - {
                                "workspace", "features", "optional", "default-features", "default_features", "public"}):
                            raise ValueError(f"invalid workspace dependency {name} in {folder}/Cargo.toml")
                        spec, parent = inherited[name], "."
                    if isinstance(spec, str):
                        continue  # Registry version; not a local edge.
                    if not isinstance(spec, dict) or spec.keys() & {"git", "workspace", "registry", "artifact", "base"}:
                        raise ValueError(f"unsupported dependency {name} in {folder}/Cargo.toml")
                    if "path" in spec:
                        if not isinstance(spec["path"], str):
                            raise ValueError(f"invalid dependency path of {name} in {folder}/Cargo.toml")
                        dependency = local_dependency(parent, spec["path"])
                        todo.append(dependency)
                        if verify_names:
                            expected.append((dependency, spec.get("package", name)))
                    elif not isinstance(spec["version"], str):
                        raise ValueError(f"invalid version of {name} in {folder}/Cargo.toml")
    for folder, name in expected:
        if read(folder)["package"]["name"] != name:
            raise ValueError(f"unexpected package name in {folder}/Cargo.toml: expected {name!r}")
    return seen


def is_documentation(path):
    if path.startswith((".omp/", "docs/")):
        return True
    folder = PurePosixPath(path).parent.as_posix()
    return folder in (".", ".github") and path.endswith(".md")


RUST_PATH = re.compile(r'\binclude(?:_str|_bytes)?\s*!\s*[\(\{\[]\s*|#\s*\[\s*path\s*=\s*')
PATH_LITERAL = re.compile(r'"([^"\\\n]+)"')
UPWARD_LITERAL = re.compile(r'"(?:cargo::?rerun-if-changed=)?((?:\.\./)+[^"\\\n]*)"')


def external_inputs(commit, crates, *, manifests=None):
    """Collect literal Git inputs outside their owning crate; no build execution."""
    if not crates:
        return {}
    if manifests is None:
        manifests = {}
    builds = set()
    for crate in crates:
        manifest = manifests.get(crate)
        if manifest is None:
            manifest = committed_manifest(commit, crate)
        build = manifest["package"].get("build", True)
        if build is not False:
            builds.add(f"{crate}/{build if isinstance(build, str) else 'build.rs'}")
    sources = [path for path in git("ls-tree", "-r", "--name-only", "-z", "--full-tree", commit,
                                    "--", *sorted(crates)).split("\0")
               if path.endswith(".rs") or path in builds]
    if not sources:
        return {}
    refs = git("grep", "-l", "-z", "-I", "-E",
               "-e", r'include(_str|_bytes)?[[:space:]]*!|#[[:space:]]*\[[[:space:]]*path[[:space:]]*=',
               "-e", r'\.\./', commit, "--", *sources, allow_no_match=True)
    inputs = defaultdict(set)
    locations = sorted(crates, key=lambda crate: (-len(crate), crate))
    for ref in refs.split("\0")[:-1]:
        source = ref.removeprefix(commit + ":")
        owner = next(crate for crate in locations if under(source, crate))
        directory = PurePosixPath(source).parent.as_posix()
        contents = committed_file(commit, source)

        def record(literal, parent, *, compiler):
            path = local_dependency(parent, literal)
            if under(path, owner) or path in BUILD_FILES:
                return
            # A build script can pass directories to commands such as git
            # status for provenance. Only direct file reads are extracted here.
            entry = git("ls-tree", "--full-tree", commit, "--", path)
            if not compiler and entry.startswith("040000 tree "):
                return
            committed_blob(commit, path)
            inputs[path].add(owner)

        for match in RUST_PATH.finditer(contents):
            literal = PATH_LITERAL.match(contents, match.end())
            if literal is None:
                raise ValueError(f"unresolved compiler input in {source}")
            record(literal[1], directory, compiler=True)
        if source in builds:
            for literal in UPWARD_LITERAL.findall(contents):
                record(literal, owner, compiler=False)
    return inputs


def changed_paths(base, head):
    return git("diff", "-z", "--no-renames", "--no-relative", "--no-ext-diff",
               "--ignore-submodules=none", "--name-only", base, head).split("\0")[:-1]


def under(path, folder):
    return path == folder or path.startswith(folder + "/")


def tier_trigger(tier, files):
    return any(path == item or (item.endswith("/") and under(path, item[:-1]))
               for item in tier.get("requires_on", ()) for path in files)


def scope_result(tiers, files, affected, *, reason, gate_only=False, proof=None):
    primary = next(iter(tiers.values()))["profile"]
    selected = {t["profile"]: t["model"] for key, t in tiers.items()
                if (key in affected and "requires_on" not in t) or tier_trigger(t, files)}
    required = list(dict.fromkeys(selected.values()))
    if proof:
        name, path = proof
        scope = f"{name}-only"
    elif not required:
        scope = "non-engine"
    elif gate_only:
        scope = "gate-scripts"
    elif len(required) == 1:
        scope = f"{required[0]}-only"
    else:
        scope = "shared"
    return dict(scope=scope, required_models=required, required_profiles=list(selected),
                profile_models=selected, primary_profile=primary, changed_files=len(files), reason=reason,
                **({"required_crate_proof": path} if proof else {}))


def workspace_inputs(base_root, head_root):
    members = []
    remaining = []
    for root in (base_root, head_root):
        if root.keys() & {"patch", "replace", "package", "cargo-features"}:
            raise ValueError("unsupported root patch, replace, package or cargo-features table")
        workspace = root["workspace"]
        paths = workspace["members"]
        if not isinstance(paths, list) or any(
                not isinstance(p, str) or not p or ".." in PurePosixPath(p).parts
                or p != PurePosixPath(p).as_posix() or p in {".", ".."} or any(c in p for c in "*?[]")
                or local_dependency(".", p) != p for p in paths):
            raise ValueError("workspace members must be literal repository paths")
        members.append(set(paths))
        remaining.append({**root, "workspace": {k: v for k, v in workspace.items() if k != "members"}})
    for key in sorted(remaining[0].keys() | remaining[1].keys()):
        if json.dumps(remaining[0].get(key), sort_keys=True) != json.dumps(remaining[1].get(key), sort_keys=True):
            raise ValueError(f"root Cargo.toml {key} settings changed")
    return members


def lock_index(commit):
    lock = tomllib.loads(committed_file(commit, "Cargo.lock"))
    if set(lock) != {"version", "package"} or lock["version"] != 4:
        raise ValueError("unsupported Cargo.lock format")
    names = defaultdict(set)
    rows = {}
    for package in lock["package"]:
        if package.keys() - {"name", "version", "source", "checksum", "dependencies"}:
            raise ValueError("unsupported Cargo.lock package fields")
        key = (package["name"], package["version"], package.get("source", ""))
        checksum = package.get("checksum")
        dependencies = package.get("dependencies", [])
        if (not all(isinstance(part, str) for part in key) or key in rows
                or key[2] not in ("", REGISTRY) or not isinstance(dependencies, list)
                or (key[2] == REGISTRY and (not isinstance(checksum, str) or len(checksum) != 64
                                           or any(c not in "0123456789abcdef" for c in checksum)))
                or (not key[2] and checksum is not None)):
            raise ValueError(f"unsupported or ambiguous Cargo.lock package {key!r}")
        names[key[0]].add(key)
        rows[key] = (checksum, dependencies)
    return names, rows


def locked_inputs(index, manifests, crates):
    names, rows = index

    def unique(name, version=None, source=None):
        keys = [key for key in names.get(name, ()) if
                (version is None or key[1] == version) and (source is None or key[2] == source)]
        if len(keys) != 1:
            raise ValueError(f"unresolved Cargo.lock package {name} (version={version!r}, source={source!r})")
        return keys[0]

    pending = []
    for path in crates:
        package = manifests[path]["package"]
        version = package.get("version", "0.0.0")
        if version == {"workspace": True}:
            version = manifests["."]["workspace"]["package"]["version"]
        if not isinstance(version, str):
            raise ValueError(f"unresolved Cargo version for {path}")
        pending.append(unique(package["name"], version, ""))
    result = {}
    while pending:
        key = pending.pop()
        if key in result:
            continue
        checksum, dependencies = rows[key]
        edges = set()
        for spelling in dependencies:
            parts = spelling.split(" ")
            if not 1 <= len(parts) <= 3 or (len(parts) == 3 and not
                                            (parts[2].startswith("(") and parts[2].endswith(")"))):
                raise ValueError(f"invalid Cargo.lock dependency {spelling!r}")
            edges.add(unique(parts[0], parts[1] if len(parts) >= 2 else None,
                             parts[2][1:-1] if len(parts) == 3 else None))
        result[key] = (checksum, edges)
        pending.extend(edges - result.keys())
    return result


def compare_inputs(base, head, files, policy, proof_hits):
    """Compare committed inputs for the explicitly selected release packages, not workspace builds."""
    tiers, exceptions, _ = policy
    affected = set()
    reasons = []
    commits = (base, head)
    roots = [committed_manifest(commit, ".") for commit in commits]
    members = workspace_inputs(*roots)
    manifests = [{".": root} for root in roots]
    by_package = {}
    # The lock does not store feature choices. Requests are in the local manifests;
    # all normal, build, dev, optional and target-specific edges are included.
    lock_changed = "Cargo.lock" in files
    locks = [lock_index(commit) for commit in commits] if lock_changed else None
    local = set()
    reached = {}
    for key, tier in tiers.items():
        crate = tier["crate"]
        if crate not in by_package:
            by_package[crate] = [local_crates(commit, crate, check_targets=True, manifests=parsed, verify_names=True)
                                 for commit, parsed in zip(commits, manifests, strict=True)]
        before, after = by_package[crate]
        for parsed in manifests:
            if parsed[crate]["package"]["name"] != tier["package"]:
                raise ValueError(f"unexpected selected package name in {crate}/Cargo.toml")
        reached[key] = before | after
        local |= reached[key]
        if before != after:
            affected.add(key)
            reasons.append(f"{tier['profile']} local dependency closure changed")
        if locks and locked_inputs(locks[0], manifests[0], before) != locked_inputs(locks[1], manifests[1], after):
            affected.add(key)
            reasons.append(f"{tier['profile']} locked dependency inputs changed")
    changed_members = members[0] ^ members[1]
    if any(under(crate, member) or under(member, crate) for crate in local for member in changed_members):
        raise ValueError("selected workspace membership changed")
    external_changes = {}
    for i, (commit, declared, parsed) in enumerate(zip(commits, members, manifests, strict=True)):
        check_crates = declared | set().union(*(pair[i] for pair in by_package.values()))
        external = external_inputs(commit, check_crates, manifests=parsed)
        for path in files:
            if path in external:
                external_changes.setdefault(path, set()).update(external[path])
    if external_changes:
        owners = set().union(*external_changes.values())
        proof_hits.update({key: entry for key, entry in policy[2].items()
                           if any(under(crate, entry["crate"]) for crate in owners)})
        raise ValueError(f"external crate input changed: {', '.join(external_changes)}")
    # Count registered crate changes, but retain the existing both-model fallback
    # when more than one proof or mixed isolated/non-isolated work is required.
    isolated = None
    if proof_hits:
        if len(proof_hits) != 1:
            raise ValueError("multiple isolated crate proofs changed")
        name, entry = next(iter(proof_hits.items()))
        crate = entry["crate"]
        if (any(under(path, crate) for path in local) or not all(
                under(path, crate) or path in BUILD_FILES or is_documentation(path) for path in files)):
            raise ValueError(f"mixed changes or selected dependency for {crate}")
        committed_manifest(head, crate)
        isolated = (name, entry["proof"])

    gate_only = False
    known_members = members[0] | members[1]
    # Check changed unselected member manifests as well: an unsupported build
    # directive or unresolved path is not a basis for reducing Spark coverage.
    for commit, declared, parsed in zip(commits, members, manifests, strict=True):
        for folder in declared - local:
            if folder in changed_members or any(under(path, folder) and path.endswith("/Cargo.toml") for path in files):
                local_crates(commit, folder, check_targets=True, manifests=parsed, verify_names=True)
    for path in files:
        if path in GATE_FILES:
            gate_only = True
            continue
        owners = {key for key, crates in reached.items()
                  if any(under(path, crate) or (path.endswith("/Cargo.toml") and
                                                under(crate, path.removesuffix("/Cargo.toml")))
                         for crate in crates)}
        if owners:
            owners.intersection_update(exceptions.get(path, owners))
            affected.update(owners)
            reasons.append(path)
        elif not (path in BUILD_FILES or is_documentation(path) or path == ".gitignore"
                  or path.startswith(("bench/", ".github/workflows/"))
                  or path == "scripts/eval_broad.py" or any(under(path, folder) for folder in known_members)
                  or (isolated and under(path, proof_hits[isolated[0]]["crate"]))):
            raise ValueError(f"unclassified path: {path}")
    if gate_only:
        if not affected:
            reasons.append("gate harness changed")
        affected.add(next(iter(tiers)))
    if isolated and affected:
        raise ValueError("isolated proof and selected build inputs both changed")
    if affected != set(tiers):
        for commit in reversed(commits):
            committed_blob(commit, "Cargo.lock")
            entries = git("ls-tree", "-r", "-z", "--full-tree", commit).split("\0")
            check_proof_modes(commit, entries, local)
            check_proof_blobs(commit, entries, local)
    return scope_result(tiers, files, affected, reason="; ".join(dict.fromkeys(reasons)) or
                        (f"{isolated[0]} proof inputs changed" if isolated else "selected build inputs unchanged"),
                        gate_only=gate_only and len(affected) == 1, proof=isolated if not affected else None)


SCOPE_ERRORS = (GateError, ValueError, TypeError, KeyError, AttributeError, OSError)


def changed_proofs(proofs, files):
    return {key: entry for key, entry in proofs.items()
            if any(under(path, entry["crate"]) for path in files)}


def classify_commits(base, head, files, policy):
    tiers, _, proofs = policy
    proof_hits = changed_proofs(proofs, files)
    try:
        for path in files:
            if (path in {TIERS, SCOPE_GATE, ".cargo", ".gitattributes", "crates/cuda-build"}
                    or path.startswith(SHARED_PREFIXES) or path.endswith("/.gitattributes")):
                raise ValueError(f"shared build or policy input changed: {path}")
        result = compare_inputs(base, head, files, policy, proof_hits)
    except SCOPE_ERRORS as e:
        result = scope_result(tiers, files, tiers, reason=str(e))
    result["required_crate_proofs"] = [entry["proof"] for entry in proof_hits.values()]
    return result


def profile_definition(key, tier):
    return {**{field: tier[field] for field in ("model", "crate", "package", "setup", "model_id")},
            "sparks": int(key), "topology": tier.get("topology"), "topology_source": tier.get("topology_source")}


def active_profiles(tiers):
    return {tier["profile"]: profile_definition(key, tier) for key, tier in tiers.items()}


def registry_profiles(policy, active, speed):
    models = {rule["model"]: rule["model_id"] for rule in active.values()}
    auxiliary = policy.get("auxiliary_profiles", {})
    profiles = {}
    for name, result in speed.items():
        family = {"deep": "deepseek"}.get(result["model"], result["model"])
        if family in models and (result.get("decode") or {}).get("code_python"):
            opt = auxiliary.get(name, {})
            profiles[name] = {
                "model": family, "model_id": models[family], "sparks": result["sparks"],
                "topology": result.get("topology"), "topology_source": opt.get("topology_source"),
            }
    return profiles | active


def attach_profiles(decision, policy, tiers, speed, proposed, first_install):
    active = active_profiles(tiers)
    baseline = registry_profiles(policy, active, speed)
    definitions = dict(baseline)
    sources = {}
    required = decision["required_profiles"]
    if first_install:
        families = {{"deep": "deepseek"}.get(r["model"], r["model"]) for r in speed.values()
                    if (r.get("decode") or {}).get("code_python")}
        if not families or not families <= set(decision["required_models"]):
            raise ValueError("first installation must retain every legacy text model")
        sources.update(dict.fromkeys(definitions, FIRST_INSTALL))
    elif proposed is not None:
        for name, rule in proposed.items():
            existing = baseline.get(name)
            if existing is not None and any(rule[key] != value for key, value in existing.items()):
                raise ValueError(f"profile {name!r} changed definition; choose a new profile name")
            if name not in active:
                definitions[name] = rule
                sources[name] = "defined by this change"
        # A replaced or newly open slot must still prove its old setup, even
        # when the old tier normally only runs on a network or split change.
        required.extend(name for name in active if name not in proposed and name not in required)
        required.extend(name for name in proposed if name not in active)
    decision["required_models"] = list(dict.fromkeys(definitions[name]["model"] for name in required))
    decision["profile_models"].update({name: definitions[name]["model"] for name in required})
    decision["profile_definitions"] = definitions
    decision["profile_sources"] = {name: sources.get(name, "trusted base") for name in definitions}


def diff_scope(base, *, head=None):
    try:
        base_commit = git("rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}").strip()
    except GateError as e:
        raise GateError(f"base ref {base!r} not found; fetch it or pass --base <ref> ({e})") from None
    head = head or git("rev-parse", "--verify", "HEAD").strip()
    merge_base = git("merge-base", base_commit, head).strip()
    files = changed_paths(merge_base, head)
    if not files:
        raise GateError(f"no committed changes between {base!r} and HEAD; pass --base <ref> to name what this run must prove")
    try:
        first_install = not git("ls-tree", "--full-tree", base_commit, "--", TIERS)
        if first_install and (git("rev-parse", "--is-shallow-repository").strip() != "false"
                              or git("rev-list", "-1", "--full-history", base_commit, "--", TIERS)):
            raise ValueError(f"{TIERS} missing on the trusted base after installation, or its history is incomplete")
        raw_policy = tomllib.loads(committed_file(head if first_install else base_commit, TIERS))
        policy = tier_policy(raw_policy)
        speed = json.loads(committed_file(base_commit, RESULTS))["speed"]
        if first_install or merge_base != base_commit or (
                committed_file(base_commit, SCOPE_GATE) != Path(__file__).read_text(encoding="utf-8")):
            decision = scope_result(policy[0], files, policy[0],
                                    reason=FIRST_INSTALL if first_install else "trusted current base policy unavailable")
            decision["required_crate_proofs"] = [entry["proof"] for entry in changed_proofs(policy[2], files).values()]
        else:
            decision = classify_commits(base_commit, head, files, policy)
        proposed = None
        if not first_install and TIERS in files:
            proposed = active_profiles(tier_policy(tomllib.loads(committed_file(head, TIERS)))[0])
        attach_profiles(decision, raw_policy, policy[0], speed, proposed, first_install)
    except SCOPE_ERRORS as e:
        raise GateError(f"cannot read the scope policy; require all models: {e}") from None
    return {**decision, "base": base, "base_commit": base_commit, "merge_base": merge_base}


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
                               "computed or indirect build-script inputs; review follows the actual build commands"])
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
        scope = diff_scope(b, head=h)
        if scope["merge_base"] != b:
            raise ValueError("head is not up to date with base")
        if not scope.get("required_crate_proof"):
            raise ValueError(f"head scope is {scope['scope']}, not an isolated crate: {scope['reason']}")
        _, _, proofs = tier_policy(tomllib.loads(committed_file(b, TIERS)))
        name = scope["scope"].removesuffix("-only")
        entry = proofs[name]
        crate = result["crate"] = entry["crate"]
        try:
            git("merge-base", "--is-ancestor", p, h)
        except GateError as e:
            raise ValueError(f"proven commit is not a verified ancestor of head ({e})") from None
        crates = local_crates(p, crate, check_targets=True)
        external = set(external_inputs(p, crates))
        if p != h:
            head_crates = local_crates(h, crate, check_targets=True)
            crates |= head_crates
            external.update(external_inputs(h, head_crates))
        check_proof_modes(p, proven_tree, crates)
        if p != h:
            check_proof_modes(h, head_tree, crates)
        for path in paths:
            if proof_input(path, crates) or path in external:
                raise ValueError(f"proof input changed: {path}")
        # The lockfile must be present in the tree as well as readable without a fetch.
        committed_blob(h, "Cargo.lock")
        check_proof_blobs(h, head_tree, crates)
        proof = entry["proof"]
        if proof_file(p, proof) != proof_file(h, proof):
            raise ValueError(f"proof file changed: {proof}")
        _, _, proven_proofs = tier_policy(tomllib.loads(committed_file(p, TIERS)))
        if proven_proofs.get(name) != entry:
            raise ValueError(f"{crate} entry changed in {TIERS}")
    except SCOPE_ERRORS as e:
        return {**result, "reason": str(e)}
    return {**result, "status": "VALID", "reason": "crate proof inputs unchanged"}


# Benchmark protocol dispatch; this does not select required Spark tiers.
def model_family(model_id):
    return next((fam for fam in ("deepseek", "muse") if fam in model_id.lower()), "")


def check_profile(profile, profiles):
    if profile and profile not in profiles:
        raise GateError(f"unknown --profile {profile!r}; choose one of: {', '.join(sorted(profiles))}")


SERVER_FIELDS = ("model", "tp_size", "topology", "max_model_len",
                 "default_reasoning_effort", "supported_reasoning_efforts")
OPTIONAL_SERVER_FIELDS = ("saguaro", "engram", "weights_checkpoint")


def server_observation(health):
    return {**{key: health.get(key) for key in SERVER_FIELDS},
            **{key: health[key] for key in OPTIONAL_SERVER_FIELDS if key in health}}


def check_server(profile, profiles, health, *, source="/health"):
    if not profile:
        return None
    check_profile(profile, profiles)
    rule = profiles[profile]
    model, sparks = rule["model_id"], rule["sparks"]
    if health.get("model") != model or type(health.get("tp_size")) is not int or health["tp_size"] != sparks:
        raise GateError(
            f"--profile {profile} needs {model} with tp_size {sparks}, "
            f"but {source} reports model {health.get('model')!r} with tp_size {health.get('tp_size')!r}"
        )
    # The Muse protocol always advertises its optional extra worker. The
    # DeepSeek protocol has no Saguaro path and omits the field.
    if (model_family(model) == "muse" or "saguaro" in health) and health.get("saguaro") is not False:
        raise GateError(f"--profile {profile} needs saguaro false, but {source} reports {health.get('saguaro')!r}")
    expected, seen = rule.get("topology"), health.get("topology")
    if sparks == 1:
        topology = "not applicable (one Spark)"
    elif rule.get("topology_source") == "fixed":
        if seen is not None:
            raise GateError(f"--profile {profile} expected no topology report, but {source} reports {seen!r}")
        topology = f"topology not reported by the server; this engine has one path for {sparks} Sparks"
    else:
        if not expected or seen != expected:
            raise GateError(f"--profile {profile} needs topology {expected!r}, but {source} reports {seen!r}")
        topology = f"{seen} (observed)"
    context = health.get("max_model_len")
    if type(context) is not int or context <= 0:
        raise GateError(f"{source} must report a positive max_model_len, got {context!r}")
    efforts = health.get("supported_reasoning_efforts")
    if not isinstance(efforts, list) or "none" not in efforts or health.get("default_reasoning_effort") not in efforts:
        raise GateError(f"{source} must report supported Thinking Off and a valid default reasoning effort")
    return topology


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


def preflight(scope, url, profile, skip_regression, max_drop_pct, server_out):
    """Return the served model id and write the observed profile inputs."""
    if not (math.isfinite(max_drop_pct) and max_drop_pct >= 0):
        raise GateError("--max-drop-pct must be a finite number >= 0")
    profiles = scope["profile_definitions"]
    check_profile(profile, profiles)
    served = {}
    model = ""
    if url:
        if not profile and not skip_regression:
            raise GateError(f"--url needs --profile <{'|'.join(sorted(profiles))}> (or --skip-regression)")
        served = server_observation(get_json(url, "/health"))
        served["topology_check"] = check_server(profile, profiles, served)
        try:
            model = get_json(url, "/v1/models")["data"][0]["id"]
        except (KeyError, IndexError, TypeError):
            raise GateError(f"{url}/v1/models lists no model") from None
        if profile and model != served["model"]:
            raise GateError(f"/v1/models reports {model!r}, but /health reports {served['model']!r}")
    Path(server_out).write_text(json.dumps(served), encoding="utf-8")
    return model


def verdict(required, gates, served, dirty, *, primary):
    """Decide the run from {gate: (status, detail)}; status is 'passed', 'failed' or
    'inconclusive', absent means not run."""

    def problem(gate):
        status, detail = gates.get(gate, ("not run", ""))
        return None if status == "passed" else f"{gate}: {status}" + (f" ({detail})" if detail else "")

    # A run verifies one exact profile. Additional profiles remain pending;
    # every Spark can at least run the primary tier.
    target = served if served in required else (primary if primary in required else None)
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

    proven = served in required and not dirty and not any(problem(g) for g in HOST_GATES + LIVE_GATES)
    verified = [served] if proven else []
    return {
        "overall_status": "INCOMPLETE" if missing else "PASSED",
        "missing_gates": missing,
        "verified_profiles": verified,
        "pending_maintainer_profiles": [profile for profile in required if profile != target],
    }


def read_gates(path):
    rows = (ln.split("\t") for ln in Path(path).read_text(encoding="utf-8").splitlines())
    return {gate: (status, detail) for gate, status, detail in rows}


def report(a):
    scope = json.loads(a.scope)
    gates = read_gates(a.gates)
    server = json.loads(Path(a.server_file).read_text(encoding="utf-8"))
    profile = a.profile if a.model else ""
    if profile:
        if a.model != server.get("model"):
            raise GateError("the receipt model differs from live /health")
        check_server(profile, scope["profile_definitions"], server)
    v = verdict(scope["required_profiles"], gates, profile, a.dirty, primary=scope["primary_profile"])

    def models(profiles):
        return list(dict.fromkeys(scope["profile_models"][profile] for profile in profiles))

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
        "verified_models": models(v["verified_profiles"]),
        "pending_maintainer_models": models(v["pending_maintainer_profiles"]),
        "required_profiles": scope["required_profiles"],
        "required_crate_proofs": scope.get("required_crate_proofs", []),
        "verified_profiles": v["verified_profiles"],
        "pending_maintainer_profiles": v["pending_maintainer_profiles"],
        "arch": a.arch,
        "gpu": a.gpu,
        "cuda": a.cuda,
        "model": a.model or None,
        "profile": a.profile or None,
        "server_profile": server or None,
        "profile_definitions": {name: scope["profile_definitions"][name] for name in scope["required_profiles"]},
        "profile_sources": {name: scope["profile_sources"][name] for name in scope["required_profiles"]},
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

    def names(profiles):
        return ", ".join(profiles) or "none"

    print("\n=== COPY-PASTE SPARK CI PROOF FOR PR ===")
    print(f"- Overall: `{v['overall_status']}`")
    for m in v["missing_gates"]:
        print(f"  - Missing: `{m}`")
    print(f"- Commit: `{a.commit}` (dirty files: `{a.dirty}`)")
    print(f"- Diff Scope: `{scope['scope']}` against `{scope['base']}` `{scope['base_commit'][:12]}` (required profiles: `{names(scope['required_profiles'])}`)")
    print(f"- Verified Profiles: `{names(v['verified_profiles'])}` | Pending Maintainer Check: `{names(v['pending_maintainer_profiles'])}`")
    if receipt["required_crate_proofs"]:
        print(f"- Separate Crate Proofs Required: `{names(receipt['required_crate_proofs'])}`")
    print(f"- Hardware: `{a.arch}` / `{a.gpu}` / CUDA `{a.cuda}`")
    print(f"- Timestamp (UTC): `{a.timestamp}`")
    print(f"- Registry & Validator: `{show('registry')}`")
    print(f"- Rust Workspace Tests (`cargo test --workspace`): `{show('cargo')}`")
    print(f"- Live Contract Suite (`bench/test_engine_contract.py`): `{show('contract')}` (model: `{a.model or 'n/a'}`)")
    if server.get("topology_check"):
        print(f"- Server topology: {server['topology_check']}")
    if profile:
        print(f"- Profile definition: {scope['profile_sources'][profile]}")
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
    pending = v["pending_maintainer_profiles"] + receipt["required_crate_proofs"]
    if pending:
        print(f"=== [FUEGO CI GATES PASSED; still pending: {names(pending)}] ===")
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
    p.add_argument("--server-out", required=True)
    p.add_argument("--url", default="")
    p.add_argument("--profile", default="")
    p.add_argument("--skip-regression", action="store_true")
    p.add_argument("--max-drop-pct", type=float, required=True)
    p = sub.add_parser("report")
    p.add_argument("--server-file", required=True)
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
            print(preflight(json.loads(a.scope), a.url, a.profile, a.skip_regression, a.max_drop_pct, a.server_out))
        else:
            return report(a)
    except GateError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
