# Contributing to Fuego

Welcome! Fuego is an opinionated LLM inference engine and benchmark suite built exclusively for **NVIDIA DGX Spark** (GB10, `sm_121a`).

## Prerequisites

- **For Rust / CUDA engine development:** An NVIDIA DGX Spark (GB10, `arm64`, CUDA 13+, `nvcc`, `libibverbs-dev`, Rust stable toolchain).
- **For benchmark, validator, and protocol work (CPU-only):** Python 3.12+.

## Building and Running Tests

### 1. Fast CPU & Registry Checks (automatic on every PR)

These checks run on GitHub-hosted `ubuntu-latest` runners for every PR, for `main` and in the merge queue. For contributors without write access, a maintainer approves each run first. Rust and CUDA checks need a DGX Spark and are not part of this CI; run `scripts/ci_spark.sh` on your own Spark (see below).

Run the exact same checks locally before opening a PR:

```bash
python3 bench/results/validate.py
python3 -m unittest bench/results/test_validate.py -v
```

### Pull Request Process (External Contributors)

1. Fork `swenor-consulting/fuego` and open a PR against `main`.
2. Confirm the public GitHub Actions check (`Registry, Protocol & Harness Checks` on `ubuntu-latest`) passes green.
3. For any Rust, CUDA, or server change, run `./scripts/ci_spark.sh --url http://127.0.0.1:18080` against your clean PR commit on your own DGX Spark (add `--sparkmodelbench` for kernel, sampling, or serving changes) and paste the generated **Spark CI Proof** block into the PR description.
4. Once your Spark proof and public CI are green, the maintainer reads the diff, confirms it on their Sparks and merges to `main`.

### 2. Rust Unit Tests & Release Build (on DGX Spark)

```bash
cargo test -p fuego -p fuego-model
cargo build --release -p fuego
```

Unit tests cover channel isolation (`MuseChannelParser`, `DsThinkParser`), HTTP 400 context overflow, `tool_calls` parsing, exact full-vocabulary multi-shard `top_p` nucleus fallback, and a 60,000-draw Monte Carlo verification of lossless speculative rejection sampling.

### 3. Live Engine Contract Suite (required before trusting any benchmark run)

Start a Fuego server (see [README.md](README.md) for 1, 2, or 4 Spark commands), then run:

```bash
python3 bench/test_engine_contract.py --url http://127.0.0.1:18080
```

This checks 13 live HTTP/SSE invariants including SSE/non-stream parity, reasoning-off zero thinking tokens, mid-thought truncation isolation, HTTP 400 overflow, C=4 batched greedy correctness, multi-turn prefix cache reuse, forced-prefix `temperature` + `top_p` sampling past token 1, deterministic seed repeatability, `tool_calls` parsing, and 8K long-context needle retrieval.

### 4. Spark Hardware + SparkModelBench CI Gate

```bash
./scripts/ci_spark.sh --url http://127.0.0.1:18080
# Or include Enntity/sparkmodelbench Protocol 4 lanes:
./scripts/ci_spark.sh --url http://127.0.0.1:18080 --sparkmodelbench
```

## Repo Rules & Standards

- **Never commit secrets, credentials, personal hostnames, or private LAN/tailnet IPs.** Keep all configs and examples generic (`10.0.0.11`, `/path/to/model`, `http://127.0.0.1:18080`).
- **Never hand-edit benchmark numbers.** All results in `bench/results/` must come directly from raw runner outputs with matching SHA-256 digests and exact 40-character engine revisions verified by `bench/results/validate.py`.
- **Keep speculative decoding and sampling lossless.** Any optimization that alters the target distribution must be disclosed and tested separately; default paths must pass exact AR parity (`5/5`) and exact full-vocabulary `top_p` checks.
- **No silent regressions in usability.** Maintain `default_max_tokens = 4096`, HTTP 400 on context overflow, clean reasoning/content separation, and valid OpenAI-compatible JSON schemas.
- **Original Spark-native work.** Build clean first-principles kernels and runtime code; do not copy third-party engine code without compatible licensing and attribution.
