#!/usr/bin/env python3
# Copyright Fuego contributors. SPDX-License-Identifier: Apache-2.0
"""Operator-only mutation receipts. Run from a checkout containing PROBE_HEAD."""

import argparse
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

PROBE_HEAD = "652882363969ab73f889d349a09439f10497d00d"
BACK = "crates/h3/cuda/back.cuh"
BLOCK = "crates/h3/cuda/block.cu"
BLOCK_TEST = "block_affine_and_residual_rounding"
MUTANTS = (
    ("M1", BACK, "__hadd(__hmul_rn(normed, scale), coeff[c])",
     "__hfma(normed, scale, coeff[c])", "audio_head_sharpness_singularity",
     "Singularity video head FMA"),
    ("M2", BACK, "__fadd_rn(__fmul_rn(__bfloat162float(normed), scale), coeff[c])",
     "__fmaf_rn(__bfloat162float(normed), scale, coeff[c])", "audio_head_sharpness_fl2va",
     "Fl2va video head FMA"),
    ("M3", BLOCK, "__hadd(__hmul_rn(normed, scale), mod[i])",
     "__hfma(normed, scale, mod[i])", BLOCK_TEST, "Fl2va rounding at branch output 10"),
    ("M4", BLOCK, "change = __bfloat162float(gate[i]) * change;",
     "change = __bfloat162float(__float2bfloat16(__bfloat162float(gate[i]) * change));",
     BLOCK_TEST, "Fl2va rounding at branch output 10"),
    ("M5", BLOCK, "normed[d] = __bfloat162float(out);",
     "normed[d] = normalized;", "qk_norm_rounds_before_rotation",
     "Q/K norm rounding before rotation"),
)


def changed(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected exactly one occurrence of {old!r}")
    return source.replace(old, new, 1)


def caught(returncode, output, test, marker):
    return (returncode == 101 and "test result: FAILED." in output
            and f"::{test} ... FAILED" in output and marker in output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path, help="operator-owned directory for the disposable build")
    args = parser.parse_args()
    if os.environ.get("FUEGO_SKIP_CUDA") == "1":
        parser.error("disable FUEGO_SKIP_CUDA for native mutation proof")
    count = 0
    with tempfile.TemporaryDirectory(prefix="h3-rounding-", dir=args.scratch.resolve()) as temp:
        temp = Path(temp)
        tree = temp / "source"
        tree.mkdir()
        archive = temp / "source.tar"
        subprocess.run(["git", "archive", "--format=tar", "-o", archive, PROBE_HEAD], check=True)
        with tarfile.open(archive, "r:") as content:
            content.extractall(tree, filter="data")
        archive.unlink()
        env = dict(os.environ, CARGO_TARGET_DIR=str(temp / "target"))
        for name, file, old, new, test, marker in MUTANTS:
            path = tree / file
            original = path.read_bytes()
            try:
                mutant = changed(original, old.encode(), new.encode())
            except ValueError as exc:
                print(f"{name} NOT CAUGHT: {exc}", flush=True)
                break
            path.write_bytes(mutant)
            try:
                result = subprocess.run(
                    ["nice", "-n", "10", "cargo", "test", "--offline", "--locked", "--release",
                     "-p", "fuego-h3", "--features", "cuda", "--lib", "-j", "4", test,
                     "--", "--ignored", "--nocapture"],
                    cwd=tree, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, check=False,
                )
            finally:
                path.write_bytes(original)
            matched = caught(result.returncode, result.stdout, test, marker)
            count += matched
            reason = "" if matched else f" (exit {result.returncode}; expected assertion not observed)"
            print(f"{name} {'caught' if matched else 'NOT CAUGHT'}{reason}", flush=True)
    print(f"{count}/{len(MUTANTS)} caught", flush=True)
    return 0 if count == len(MUTANTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
