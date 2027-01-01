#!/usr/bin/env python3
"""Scope and verdict decisions for scripts/ci_spark.sh. Needs no GPU; tested by scripts/test_ci_gate.py."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tomllib
from pathlib import Path, PurePosixPath

DEFAULT_MAX_DROP_PCT = 2.0
TIERS = "spark-tiers.toml"
RESULTS = "bench/results/v1.json"
FIRST_INSTALL = "first installation: maintainers must confirm the fixed profiles and their definitions"
INSTALL_PROFILES = ("muse1", "muse2", "deep4-switch")
SCOPE_GATE = "scripts/ci_gate.py"
POLICY_FILES = {SCOPE_GATE, "scripts/ci_spark.sh", "scripts/spark_speed.py", "scripts/spark_parity.py",
                "scripts/test_ci_gate.py", "CONTRIBUTING.md"}
SHARED_FILES = {"Cargo.toml", "Cargo.lock", ".cargo"}
SHARED_PREFIXES = (".cargo/", "rust-toolchain", "crates/cuda-build/")
NATIVE_INCLUDES = {".h", ".hh", ".hpp", ".hxx", ".cuh", ".inc", ".inl", ".ipp"}
DEPENDENCY_TABLES = ("dependencies", "build-dependencies", "dev-dependencies", "build_dependencies", "dev_dependencies")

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


def git(*args, input=None):
    # Deny every transport: older Git may ignore GIT_NO_LAZY_FETCH.
    r = subprocess.run(["git", "--no-replace-objects", "--literal-pathspecs", *args], input=input, capture_output=True,
                       env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""})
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


def check_source_paths(folder, manifest, package):
    build = package.get("build", False)
    targets = (manifest.get("lib", {}), *(t for key in ("bin", "test", "bench", "example") for t in manifest.get(key, ())))
    paths = ([] if isinstance(build, bool) else [build]) + [t["path"] for t in targets if "path" in t]
    for path in paths:
        if not isinstance(path, str):
            raise ValueError(f"invalid explicit Cargo source path in {folder}/Cargo.toml")
        normalized = PurePosixPath(os.path.normpath(path))
        if normalized.is_absolute() or normalized.parts[:1] == ("..",) or "\\" in path:
            raise ValueError(f"explicit Cargo source path {path!r} leaves {folder}")


def local_crates(head, crate, *, package_name=None, build_scripts=None):
    """Walk all committed path edges, regardless of features, target or dependency kind."""
    root = committed_manifest(head, ".")
    if root.keys() & {"patch", "replace"} or git("ls-tree", "--full-tree", head, "--", ".cargo"):
        raise ValueError("Cargo source/path overrides are not supported")
    inherited = root["workspace"].get("dependencies", {})
    todo = [(crate, package_name)]
    seen = {}
    checked_workspaces = {PurePosixPath(".")}
    while todo:
        folder, expected = todo.pop()
        if folder in seen:
            if expected is not None and seen[folder] != expected:
                raise ValueError(f"unexpected package name in {folder}/Cargo.toml: expected {expected!r}")
            continue
        manifest = committed_manifest(head, folder)
        check_workspace_manifest(folder, manifest)
        directory = PurePosixPath(folder)
        for parent in directory.parents:
            if parent in checked_workspaces:
                break
            if git("ls-tree", "--full-tree", head, "--", (parent / "Cargo.toml").as_posix()):
                check_workspace_manifest(parent, committed_manifest(head, parent.as_posix()))
            checked_workspaces.add(parent)
        checked_workspaces.add(directory)
        package = manifest["package"]
        name = package["name"]
        if not isinstance(name, str) or (expected is not None and name != expected):
            raise ValueError(f"unexpected package name in {folder}/Cargo.toml: expected {expected!r}")
        seen[folder] = name
        check_source_paths(folder, manifest, package)
        if build_scripts is not None and isinstance(build := package.get("build", "build.rs"), str):
            build_scripts.add(os.path.normpath(f"{folder}/{build}"))
        for table in (manifest, *manifest.get("target", {}).values()):
            for key in DEPENDENCY_TABLES:
                for name, spec in table.get(key, {}).items():
                    parent = folder
                    if isinstance(spec, dict) and "workspace" in spec:
                        if spec["workspace"] is not True or spec.keys() - {
                                "workspace", "features", "optional", "default-features", "default_features", "public"}:
                            raise ValueError(f"invalid workspace dependency {name} in {folder}/Cargo.toml")
                        spec, parent = inherited[name], "."
                    if isinstance(spec, str):
                        continue  # Registry version; not a local edge.
                    if not isinstance(spec, dict) or spec.keys() & {"git", "workspace", "registry", "artifact", "base"}:
                        raise ValueError(f"unsupported dependency {name} in {folder}/Cargo.toml")
                    if "path" in spec:
                        if not isinstance(spec["path"], str):
                            raise ValueError(f"invalid dependency path of {name} in {folder}/Cargo.toml")
                        todo.append((local_dependency(parent, spec["path"]),
                                     spec.get("package", name) if package_name is not None else None))
                    elif not isinstance(spec["version"], str):
                        raise ValueError(f"invalid version of {name} in {folder}/Cargo.toml")
    return set(seen)


def non_build(path):
    return PurePosixPath(path).name != ".gitattributes" and (
        path == TIERS or path.startswith(("scripts/", "bench/", ".omp/", "docs/", ".github/workflows/", ".github/spark-proofs/"))
        or (path.endswith(".md") and (PurePosixPath(path).parent.as_posix() in (".", ".github")
                                     or PurePosixPath("/" + path).match("/crates/*/README.md"))))


def under(path, folder):
    return path == folder or path.startswith(folder + "/")


def strings(values):
    return type(values) is list and bool(values) and all(type(v) is str and v for v in values)


def tier_policy(policy, commits=()):
    if policy.keys() != {"exception_models", "tiers", "shared_crate_exceptions", "crate_proofs", "auxiliary_profiles"}:
        raise ValueError(f"unknown or missing key in {TIERS}")
    if not strings(policy["exception_models"]):
        raise ValueError("invalid exception model names")
    tiers, profiles, paths = {}, set(), set()
    fields = {"status", "model", "setup", "crate", "package", "profile", "health", "decode_mode"}
    for key, tier in sorted(policy["tiers"].items(), key=lambda item: int(item[0])):
        if int(key) < 1 or str(int(key)) != key:
            raise ValueError(f"invalid Spark count {key!r}")
        if tier == {"status": "open"}:
            continue
        if (tier.keys() - (fields | {"requires_on", "unreported"}) or not fields <= tier.keys()
                or tier["status"] != "ready" or not strings([tier[k] for k in fields - {"health"}])
                or tier["health"]["tp_size"] != int(key) or tier["profile"] in profiles
                or not tier["crate"].startswith("crates/")):
            raise ValueError(f"invalid Spark tier {key}")
        validate_health(tier["health"], tier.get("unreported", []))
        profiles.add(tier["profile"])
        paths.add(tier["crate"] + "/")
        if "requires_on" in tier:
            if not strings(tier["requires_on"]):
                raise ValueError(f"invalid trigger list for Spark tier {key}")
            paths.update(tier["requires_on"])
        tiers[key] = tier
    primary_models = {t["model"] for t in tiers.values() if "requires_on" not in t}
    if not tiers or "requires_on" in next(iter(tiers.values())) or primary_models != {t["model"] for t in tiers.values()}:
        raise ValueError("the lowest ready tier and at least one ready tier per model must have no requires_on")
    exceptions, proofs = policy["shared_crate_exceptions"], policy["crate_proofs"]
    members = set()
    for commit in commits:
        try:
            members.update(committed_manifest(commit, ".")["workspace"]["members"])
        except SCOPE_ERRORS:
            continue  # Scope checks the unreadable tree separately and cannot narrow on it.
    for path, refs in exceptions.items():
        parts = PurePosixPath(path).parts
        if (len(parts) < 4 or parts[0] != "crates" or parts[2] != "src"
                or not path.endswith(".rs") or parts[-1] == "build.rs"
                or (commits and "/".join(parts[:2]) not in members)
                or not strings(refs) or any(model not in policy["exception_models"] for model in refs)):
            raise ValueError(f"invalid shared crate exception: {path}")
        paths.add(path)
    for name, entry in proofs.items():
        if (entry.keys() != {"crate", "proof"} or not strings([entry["crate"], entry["proof"]])
                or not entry["crate"].startswith("crates/") or not entry["proof"].startswith(".github/spark-proofs/")):
            raise ValueError(f"invalid crate proof {name}")
        paths.update((entry["crate"] + "/", entry["proof"]))
    for name, rule in policy["auxiliary_profiles"].items():
        if (name in profiles or rule.keys() - {"health", "decode_mode", "unreported"}
                or not strings([rule["decode_mode"]])):
            raise ValueError(f"invalid auxiliary profile {name}")
        validate_health(rule["health"], rule.get("unreported", []))
    for path in sorted(paths):
        file = path[:-1] if path.endswith("/") else path
        if local_dependency(".", file) != file or (commits and not any(
                git("ls-tree", "--full-tree", commit, "--", file).startswith(
                    ("040000 tree ",) if path.endswith("/") else ("100644 blob ", "100755 blob "))
                for commit in commits)):
            raise ValueError(f"invalid tier path: {path}")
    active = {tier["model"] for tier in tiers.values()}
    return tiers, {path: refs for path, refs in exceptions.items() if not active.isdisjoint(refs)}, proofs


def validate_health(health, unreported):
    keys = dict(model=str, tp_size=int, topology=str, saguaro=bool, engram=bool, weights_checkpoint=dict)
    if (not {"model", "tp_size"} <= health.keys() or health.keys() - keys.keys()
            or any(type(v) is not keys[k] or v == "" for k, v in health.items())
            or type(unreported) is not list or set(unreported) - keys.keys() or health.keys() & set(unreported)):
        raise ValueError("invalid profile health expectations")
    if (checkpoint := health.get("weights_checkpoint")) is not None and (
            checkpoint.keys() != {"release", "index_sha256", "attested_commit"} or not strings(list(checkpoint.values()))):
        raise ValueError("invalid checkpoint expectations")


def changes(base, head):
    raw = iter(git("diff", "--raw", "--no-abbrev", "--find-renames", "-z", "--no-relative",
                   "--no-ext-diff", "--ignore-submodules=none", base, head).split("\0"))
    while meta := next(raw):
        old, new, old_blob, new_blob, status = meta[1:].split()
        before = next(raw)
        after = next(raw) if status.startswith("R") else before
        yield before, after, ((old, old_blob), (new, new_blob))


def changed_paths(base, head):
    return list(dict.fromkeys(path for before, after, _ in changes(base, head) for path in (before, after)))


def classify_commits(base, head, files, policy, *, fallback=None):
    tiers, exceptions, proofs = policy
    primary = next(iter(tiers.values()))["profile"]
    hits = {name: entry["proof"] for name, entry in proofs.items()
            if any(under(path, entry["crate"]) for path in files)}
    all_profiles = {tier["profile"] for tier in tiers.values()}
    required, reason, same_binary = set(), "committed crate paths", False
    try:
        blobs = set()
        for before, after, blobs_and_modes in changes(base, head):
            if (before.startswith("crates/") or after.startswith("crates/")) and before.split("/", 2)[:2] != after.split("/", 2)[:2]:
                raise ValueError(f"rename across crates: {before} -> {after}")
            for mode, blob in blobs_and_modes:
                if mode not in ("000000", "100644", "100755"):
                    raise ValueError(f"not a regular committed file: {before}")
                if mode != "000000":
                    blobs.add(blob)
        types = git("cat-file", "--batch-check=%(objecttype)",
                    input="".join(f"{oid}\n" for oid in blobs).encode()).splitlines()
        if len(types) != len(blobs) or set(types) - {"blob"}:
            raise ValueError("unreadable changed object")
        members = [committed_manifest(c, ".")["workspace"]["members"] for c in (base, head)]
        if any(m != [] and not strings(m) for m in members):
            raise ValueError("invalid workspace members in Cargo.toml")
        known = set(members[0]) | set(members[1])
        same_binary = all(map(non_build, files))
        if fallback:
            raise ValueError(fallback)
        shared = ""
        for path in files:
            if path in SHARED_FILES or path.startswith(SHARED_PREFIXES) or PurePosixPath(path).name == ".gitattributes":
                shared = shared or path
            elif not (non_build(path) or any(under(path, crate) for crate in known)):
                raise ValueError(f"unknown input: {path}")
            if path.endswith("/Cargo.toml") and (folder := path.removesuffix("/Cargo.toml")) in members[1]:
                committed_manifest(head, folder)
        if not shared:
            reach, scripts = {}, {}
            for crate, name in {(t["crate"], t["package"]) for t in tiers.values()}:
                tracked = scripts[crate, name] = set()
                reach[crate, name] = (local_crates(base, crate, package_name=name, build_scripts=tracked)
                                      | local_crates(head, crate, package_name=name, build_scripts=tracked))
            shared = next((p for p in files if p.endswith("/Cargo.toml")
                           and any(p.removesuffix("/Cargo.toml") in crates for crates in reach.values())), "")
        if shared:
            # Path reach alone cannot rule out changes to build features of reached packages.
            required, reason = all_profiles, f"shared build input: {shared}"
        else:
            for tier in tiers.values():
                key = tier["crate"], tier["package"]
                triggers = tier.get("requires_on", ())
                for path in files:
                    reaches = not non_build(path) and any(under(path, crate) for crate in reach[key])
                    if triggers:
                        hit = (any(path == p or (p.endswith("/") and under(path, p[:-1])) for p in triggers)
                               or (reaches and (path in scripts[key] or PurePosixPath(path).suffix in NATIVE_INCLUDES)))
                    else:
                        hit = (path.startswith(".github/spark-proofs/") or
                               (reaches and (path not in exceptions or tier["model"] in exceptions[path])))
                    if hit:
                        required.add(tier["profile"])
                        break
        if TIERS in files or any(path in POLICY_FILES or path.startswith("scripts/fixtures/") for path in files):
            required, reason = all_profiles, "tier policy changed" if TIERS in files else "gate policy changed"
        elif any(path == "scripts/eval_broad.py" or path.startswith("bench/") for path in files):
            required.add(primary)
            if reason == "committed crate paths":
                reason = "gate harness changed"
    except SCOPE_ERRORS as e:
        required = all_profiles
        same_binary = same_binary and fallback == FIRST_INSTALL
        reason = str(e)
    selected = {t["profile"]: t["model"] for t in tiers.values() if t["profile"] in required}
    models = list(dict.fromkeys(selected.values()))
    proof = next(iter(hits.items())) if len(hits) == 1 and not models else None
    scope = (f"{proof[0]}-only" if proof else "non-engine" if not models else
             "gate-scripts" if reason == "gate harness changed" and required == {primary} else
             f"{models[0]}-only" if len(models) == 1 else "shared")
    return dict(scope=scope, required_models=models, required_profiles=list(selected), profile_models=selected,
                primary_profile=primary, changed_files=len(files), reason=reason,
                same_binary_ok=same_binary, required_crate_proofs=list(hits.values()),
                **({"required_crate_proof": proof[1]} if proof else {}))


SCOPE_ERRORS = (GateError, ValueError, TypeError, KeyError, AttributeError, OSError)


def profile_definitions(policy, tiers, speed):
    keys = ("model", "crate", "package", "setup", "health", "decode_mode")
    profiles = {t["profile"]: dict(((k, t[k]) for k in keys), sparks=int(key), unreported=t.get("unreported", []),
                                   requires_on=sorted(t.get("requires_on", []))) for key, t in tiers.items()}
    for name, rule in policy["auxiliary_profiles"].items():
        result = speed[name]
        profiles[name] = {**rule, "model": {"deep": "deepseek"}.get(result["model"], result["model"]), "sparks": result["sparks"]}
    with_checkpoint, without = set(), set()
    for rule in profiles.values():
        health = rule["health"]
        (with_checkpoint if "weights_checkpoint" in health else without).add(health["model"])
    if with_checkpoint & without:
        raise ValueError(f"inconsistent weights_checkpoint for {', '.join(sorted(with_checkpoint & without))}")
    return profiles, with_checkpoint, without


def attach_profiles(decision, baseline, proposed, legacy_speed=None):
    active = {name for name, rule in baseline.items() if "requires_on" in rule}
    required = decision["required_profiles"]
    if legacy_speed is not None:
        if active != set(INSTALL_PROFILES):
            raise ValueError(f"first installation requires exactly {', '.join(INSTALL_PROFILES)}")
        families = {{"deep": "deepseek"}.get(r["model"], r["model"]) for r in legacy_speed.values()
                    if (r.get("decode") or {}).get("code_python")}
        if not families or not families <= {baseline[name]["model"] for name in INSTALL_PROFILES}:
            raise ValueError("first installation must retain every legacy text model")
        required[:] = INSTALL_PROFILES
    elif proposed is not None:
        if unstaged := proposed.keys() - baseline.keys():
            raise ValueError(f"tier profiles not on the trusted base: {', '.join(sorted(unstaged))}; stage them first")
        if active != proposed.keys() and not decision["same_binary_ok"]:
            raise ValueError("tier swap cannot change build inputs; stage the new profile in a separate pull request")
        for name, rule in proposed.items():
            existing = baseline[name]
            if any(rule[k] != v for k, v in existing.items() if k != "requires_on"):
                raise ValueError(f"profile {name!r} changed definition; stage a new profile name first")
            if name in active:
                if rule["requires_on"] != existing["requires_on"]:
                    decision["reason"] += f"; requires_on changed for {name}"
            else:
                required.append(name)
    models = {name: baseline[name]["model"] for name in required}
    decision.update(required_models=list(dict.fromkeys(models.values())), profile_models=models,
                    profile_definitions=baseline,
                    profile_sources=dict.fromkeys(baseline, FIRST_INSTALL if legacy_speed is not None else "trusted base"))


def resolve(ref):
    return git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").strip()


def diff_scope(base, *, head=None):
    try:
        base_commit = resolve(base)
    except GateError as e:
        raise GateError(f"base ref {base!r} not found ({e})") from None
    head = head or resolve("HEAD")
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
        policy = tier_policy(raw_policy, (base_commit, head))
        speed = json.loads(committed_file(base_commit, RESULTS))["speed"]
        baseline, checkpointed, _ = profile_definitions(raw_policy, policy[0], speed)
        fallback = FIRST_INSTALL if first_install else None
        if not first_install and (merge_base != base_commit or committed_file(base_commit, SCOPE_GATE) != Path(__file__).read_text(encoding="utf-8")):
            fallback = "trusted current base policy unavailable"
        decision = classify_commits(merge_base, head, files, policy, fallback=fallback)
        proposed = None
        if not first_install and TIERS in files:
            raw = tomllib.loads(committed_file(head, TIERS))
            candidate_speed = json.loads(committed_file(head, RESULTS))["speed"]
            candidate, _, unattested = profile_definitions(raw, tier_policy(raw, (base_commit, head))[0], candidate_speed)
            if checkpointed & unattested:
                raise ValueError(f"cannot drop weights_checkpoint for {', '.join(sorted(checkpointed & unattested))}")
            proposed = {name: rule for name, rule in candidate.items() if "requires_on" in rule}
        attach_profiles(decision, baseline, proposed, speed if first_install else None)
    except SCOPE_ERRORS as e:
        raise GateError(f"cannot read the scope policy; require all models: {e}") from None
    return {**decision, "base": base, "base_commit": base_commit, "merge_base": merge_base}


def proof_input(path, crates):
    if path in {"Cargo.toml", "Cargo.lock", ".cargo"} or path.startswith((".cargo/", "rust-toolchain")):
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
    blobs = {meta.rsplit(" ", 1)[1]: path for meta, path in (e.split("\t", 1) for e in entries if e)
             if proof_input(path, crates)}
    try:
        checks = git("cat-file", "--batch-check=%(objecttype) %(objectname)",
                     input="".join(f"{oid}\n" for oid in blobs).encode("ascii")).splitlines()
        for (oid, path), check in zip(blobs.items(), checks, strict=True):
            if check != f"blob {oid}":
                raise ValueError(f"missing or invalid {oid} for {path!r}")
    except (GateError, ValueError) as e:
        raise GateError(f"cannot verify proof-input blobs at {commit}: {e}") from None


def crate_proof(proven, base):
    result = dict.fromkeys(("proven", "head", "base", "crate", "changed_paths"))
    result.update(status="NOT VALID", not_checked=[
        "same pull request", "Spark receipt", "build inputs outside Git",
        "The reviewer checks external sources reached by #[path], include!, include_bytes!,"
        " include_str!, or build scripts; the gate does not follow them."])
    try:
        for key, ref in (("proven", proven), ("head", "HEAD"), ("base", base)):
            result[key] = resolve(ref)
        p, h, b = (result[k] for k in ("proven", "head", "base"))
        paths = git("diff", "-z", "--no-renames", "--no-relative", "--ignore-submodules=none",
                    "--name-only", p, h).split("\0")[:-1]
        result["changed_paths"] = paths
        proven_tree = git("ls-tree", "-r", "-z", "--full-tree", p).split("\0")
        head_tree = proven_tree if p == h else git("ls-tree", "-r", "-z", "--full-tree", h).split("\0")
        # Give a path and commit for workspace inputs before Cargo can reject isolation.
        check_proof_modes(p, proven_tree, ())
        if p != h:
            check_proof_modes(h, head_tree, ())
        if git("merge-base", b, h).strip() != b:
            raise ValueError("head is not up to date with base")
        _, _, proofs = tier_policy(tomllib.loads(committed_file(b, TIERS)))
        files = changed_paths(b, h)
        eligible = [(name, entry) for name, entry in proofs.items()
                    if any(under(path, entry["crate"]) for path in files)]
        if len(eligible) != 1:
            raise ValueError("head scope is shared, not an isolated crate")
        name, entry = eligible[0]
        crate = result["crate"] = entry["crate"]
        try:
            git("merge-base", "--is-ancestor", p, h)
        except GateError as e:
            raise ValueError(f"proven commit is not a verified ancestor of head ({e})") from None
        crates = local_crates(p, crate) | (local_crates(h, crate) if p != h else set())
        check_proof_modes(p, proven_tree, crates)
        if p != h:
            check_proof_modes(h, head_tree, crates)
        proof = entry["proof"]
        prior, current = (committed_file(commit, proof) for commit in (p, h))
        scope = diff_scope(b, head=h)
        if scope.get("required_crate_proof") != proof:
            raise ValueError(f"head scope is {scope['scope']}, not an isolated crate: {scope['reason']}")
        for path in paths:
            if proof_input(path, crates):
                raise ValueError(f"proof input changed: {path}")
        committed_blob(h, "Cargo.lock")
        check_proof_blobs(h, head_tree, crates)
        if not (prior.strip() and current.strip()):
            raise ValueError(f"empty proof file {proof!r}")
        if prior != current:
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
LIVE_IDENTITY_FIELDS = ("prefill_chunk_tokens", "draft_history_tokens")


def server_observation(health):
    return {**{key: health.get(key) for key in SERVER_FIELDS},
            **{key: health[key] for key in OPTIONAL_SERVER_FIELDS if key in health}}


def check_server(profile, profiles, health, *, source="/health"):
    if not profile:
        return None
    check_profile(profile, profiles)
    rule = profiles[profile]
    for key, expected in rule["health"].items():
        seen = health.get(key)
        if type(seen) is not type(expected) or seen != expected:
            raise GateError(f"--profile {profile} needs {key} {expected!r}, but {source} reports {seen!r}")
    for key in ("topology", *OPTIONAL_SERVER_FIELDS):
        if key not in rule["health"] and health.get(key) is not None:
            raise GateError(f"--profile {profile} expected no {key} report, but {source} reports {health[key]!r}")
    topology = (f"{health['topology']} (observed)" if "topology" in rule["health"] else
                "not applicable (one Spark)" if rule["sparks"] == 1 else
                f"topology not reported by the server; this engine has one path for {rule['sparks']} Sparks")
    context = health.get("max_model_len")
    if type(context) is not int or context <= 0:
        raise GateError(f"{source} must report a positive max_model_len, got {context!r}")
    efforts = health.get("supported_reasoning_efforts")
    if not isinstance(efforts, list) or "none" not in efforts or health.get("default_reasoning_effort") not in efforts:
        raise GateError(f"{source} must report supported Thinking Off and a valid default reasoning effort")
    return topology


def get_json(url, path):
    # The base scope probe must not import code from the candidate checkout.
    bench_dir = str(Path(__file__).resolve().parents[1] / "bench")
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


def preflight(scope, url, profile, skip_regression, max_drop_pct, server_out, recheck=False):
    """Return the served model id and write the observed profile inputs."""
    if not (math.isfinite(max_drop_pct) and max_drop_pct >= 0):
        raise GateError("--max-drop-pct must be a finite number >= 0")
    profiles = scope["profile_definitions"]
    check_profile(profile, profiles)
    served, model = {}, ""
    if url and not profile and not skip_regression:
        raise GateError(f"--url needs --profile <{'|'.join(sorted(profiles))}> (or --skip-regression)")
    if url:
        health = get_json(url, "/health")
        if not isinstance(health, dict):
            raise GateError("/health must return an object")
        served = {**server_observation(health), **{k: health[k] for k in LIVE_IDENTITY_FIELDS if k in health}}
        served["topology_check"] = check_server(profile, profiles, served)
        try:
            model = get_json(url, "/v1/models")["data"][0]["id"]
        except (KeyError, IndexError, TypeError):
            raise GateError(f"{url}/v1/models lists no model") from None
        if profile and model != served["model"]:
            raise GateError(f"/v1/models reports {model!r}, but /health reports {served['model']!r}")
    if recheck:
        before = json.loads(Path(server_out).read_text(encoding="utf-8"))
        changed = [key for key in sorted(before.keys() | served.keys())
                   if key not in before or key not in served
                   or type(before[key]) is not type(served[key]) or before[key] != served[key]]
        if changed:
            raise GateError(f"live /health changed during the gate: {', '.join(changed)}")
    else:
        Path(server_out).write_text(json.dumps(served), encoding="utf-8")
    return model


def verdict(required, gates, served, dirty, *, primary):
    """Decide the run from {gate: (status, detail)}; status is 'passed', 'failed' or
    'inconclusive', absent means not run."""

    def problem(gate):
        status, detail = gates.get(gate, ("not run", ""))
        return None if status == "passed" else f"{gate}: {status}" + (f" ({detail})" if detail else "")

    # Each run verifies one exact profile.
    target = served if served in required else (primary if primary in required else None)
    needed = list(HOST_GATES if required else ("registry",))
    if target and target == served:
        needed.extend(LIVE_GATES)
    needed.extend(g for g, (status, _) in gates.items()
                  if (g, status) != ("needles", "measured") and status != "passed" and g not in needed)
    missing = [p for p in map(problem, needed) if p]
    if target and target != served:
        missing.append(f"{'/'.join(LIVE_GATES)}: not run against {target}")
    if dirty:
        missing.append(f"clean commit: {dirty} uncommitted files")

    proven = served in required and not missing
    return dict(overall_status="INCOMPLETE" if missing else "PASSED", missing_gates=missing,
                verified_profiles=[served] if proven else [],
                pending_maintainer_profiles=[profile for profile in required if profile != target])


def report(a):
    scope = json.loads(a.scope)
    gates = {gate: (status, detail) for gate, status, detail in
             (line.split("\t") for line in Path(a.gates).read_text(encoding="utf-8").splitlines())}
    server, profile = json.loads(Path(a.server_file).read_text(encoding="utf-8")), a.profile if a.model else ""
    if profile and a.model != server.get("model"):
        raise GateError("the receipt model differs from live /health")
    check_server(profile, scope["profile_definitions"], server)
    v = verdict(scope["required_profiles"], gates, profile, a.dirty, primary=scope["primary_profile"])

    def models(profiles):
        return list(dict.fromkeys(scope["profile_models"][profile] for profile in profiles))

    fields = dict(registry="registry_and_validator", cargo="cargo_test", contract="engine_contract_suite",
                  parity="exact_ar_parity", speed="decode_speed_check", sparkmodelbench="sparkmodelbench",
                  needles="needles", identity="live_server_identity")
    receipt = dict(v, commit=a.commit, base_ref=scope["base"], dirty_files=a.dirty, measured_at_utc=a.timestamp,
                   diff_scope=scope["scope"], verified_models=models(v["verified_profiles"]),
                   pending_maintainer_models=models(v["pending_maintainer_profiles"]),
                   arch=a.arch, gpu=a.gpu, cuda=a.cuda, model=a.model or None, profile=a.profile or None,
                   server_profile=server or None)
    for gate, field in fields.items():
        status, detail = gates.get(gate, ("skipped", ""))
        receipt[field] = f"{status} ({detail})" if detail else status
    receipt.update({k: scope[k] for k in ("base_commit", "required_models", "required_profiles", "required_crate_proofs")})
    receipt.update({k: {name: scope[k][name] for name in scope["required_profiles"]}
                    for k in ("profile_definitions", "profile_sources")})
    if a.max_drop_pct != DEFAULT_MAX_DROP_PCT:
        receipt["max_drop_pct"] = a.max_drop_pct
    raw = json.dumps(receipt, indent=2) + "\n"
    Path(a.out).write_text(raw, encoding="utf-8")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    print("\n=== COPY-PASTE SPARK CI PROOF FOR PR ===")
    print(f"- Commit: `{a.commit}` against `{scope['base_commit']}`; {a.arch}, {a.gpu}, CUDA {a.cuda}; {a.timestamp}")
    for key in ("overall_status", "diff_scope", "dirty_files", *fields.values()):
        print(f"- {key.replace('_', ' ').capitalize()}: `{receipt[key]}`")
    for key in ("required_profiles", "required_crate_proofs", "verified_profiles", "pending_maintainer_profiles"):
        print(f"- {key.replace('_', ' ').capitalize()}: `{', '.join(receipt[key]) or 'none'}`")
    if profile:
        print(f"- Profile definition: {scope['profile_sources'][profile]}; {server['topology_check']}")
    if a.max_drop_pct != DEFAULT_MAX_DROP_PCT:
        print(f"- non-default `--max-drop-pct {a.max_drop_pct:g}`")
    print(f"- Receipt: `{a.out}` (sha256 prefix `{digest}`)")

    if v["missing_gates"]:
        print("=== [FUEGO CI INCOMPLETE: this is not a passing proof] ===")
        for m in v["missing_gates"]:
            print(f"  - {m}")
        return 1
    pending = v["pending_maintainer_profiles"] + receipt["required_crate_proofs"]
    print(f"=== [FUEGO CI GATES PASSED; still pending: {', '.join(pending)}] ===" if pending
          else "=== [ALL FUEGO CI GATES PASSED] ===")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd, required in (("scope", "base"), ("crate-proof", "base proven"), ("preflight", "scope server-out"),
                          ("report", "server-file out gates scope commit arch gpu cuda timestamp model profile")):
        p = sub.add_parser(cmd)
        for name in required.split():
            p.add_argument(f"--{name}", required=True)
        if cmd in ("preflight", "report"):
            p.add_argument("--max-drop-pct", type=float, required=True)
        if cmd == "preflight":
            p.add_argument("--url", default="")
            p.add_argument("--profile", default="")
            p.add_argument("--skip-regression", action="store_true")
            p.add_argument("--recheck", action="store_true")
        if cmd == "report":
            p.add_argument("--dirty", type=int, required=True)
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
            print(preflight(json.loads(a.scope), a.url, a.profile, a.skip_regression, a.max_drop_pct, a.server_out, a.recheck))
        else:
            return report(a)
    except GateError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
