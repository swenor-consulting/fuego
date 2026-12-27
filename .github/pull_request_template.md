## Summary

Describe what changed and why.

## Checks

- [ ] Public GitHub Actions CI (`Registry, Protocol & Harness Checks`) is green
- [ ] No secrets, personal hostnames, or private LAN/tailnet IPs added

## DGX Spark & Cross-Model Regression Proof

All model, kernel, RDMA, and server PRs must prove they run cleanly and do not regress other models:
- **Muse-only PRs** and changes to other gate scripts or validators: require Muse Spark proof.
- **Isolated crate PRs** (as classified by the trusted base gate): follow the crate proof linked by that gate instead of the text-model instructions below.
- **DeepSeek-only PRs:** require DeepSeek 4-Spark proof.
- **Shared PRs** (`crates/kernels/`, `crates/rdma/`, `crates/spec/`, `server.rs`, `main.rs`, build configuration, the scope gate or its list, or both models): require **both Muse and DeepSeek** proofs before merge to `main`.

Measure the decode speed of your commit against its merge base with `scripts/spark_speed.py` (see [CONTRIBUTING.md](https://github.com/swenor-consulting/fuego/blob/main/CONTRIBUTING.md#4-spark-hardware--sparkmodelbench-ci-gate)), then run `./scripts/ci_spark.sh --url http://127.0.0.1:18080 --profile <muse1|muse2|muse4|deep4-switch|deep4-ring> --speed-file <file>` against a clean commit on every model that fits on your Spark (e.g. `muse1` on a 1-Spark setup; add `--sparkmodelbench` for kernel, sampling, or serving changes) and paste the generated proof block below. A block marked `INCOMPLETE` is not a passing proof; explain each gate it lists. Any remaining multi-Spark model listed under `Pending Maintainer Check` will be verified by the maintainer on the 4-Spark cluster before merge.

```text
<!-- Paste the "COPY-PASTE SPARK CI PROOF FOR PR" output from ./scripts/ci_spark.sh here -->
```
