## Summary

Describe what changed and why.

## Checks

- [ ] Public GitHub Actions CI (`Registry, Protocol & Harness Checks`) is green
- [ ] No secrets, personal hostnames, or private LAN/tailnet IPs added

## DGX Spark & Cross-Model Regression Proof

Run `scope` from the trusted base revision as shown in [CONTRIBUTING.md](https://github.com/swenor-consulting/fuego/blob/main/CONTRIBUTING.md#4-spark-hardware--sparkmodelbench-ci-gate). Follow every crate proof listed in `required_crate_proofs`. Use the exact names returned in `required_profiles`, not the model families.

`staged, not proven` registers an auxiliary definition, not evidence that the setup runs. Include the usual Spark evidence for any accompanying behavior change. For tier promotion, both the old and new profiles need exact-head receipts.

For each required profile you can serve, measure speed against the merge base with `scripts/spark_speed.py` and run `./scripts/ci_spark.sh --url http://127.0.0.1:18080 --profile <profile> --speed-file <file>` on the clean PR head. For kernel, sampling, or serving changes, add `--sparkmodelbench --smb-dir <approved-checkout> --smb-metadata <file>`. Paste the generated proof below. An `INCOMPLETE` block is not a passing proof.

Before merging, the maintainer compares trusted scope with the exact-head receipts: every `required_profiles` entry must appear in `verified_profiles`, each `pending_maintainer_profiles` entry needs its own passing receipt, and every `required_crate_proofs` entry needs separate crate evidence.

```text
<!-- Paste the "COPY-PASTE SPARK CI PROOF FOR PR" output from ./scripts/ci_spark.sh here -->
```
