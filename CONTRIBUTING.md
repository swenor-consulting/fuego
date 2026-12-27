# Contributing to Fuego

Welcome! Fuego is an opinionated LLM inference engine and benchmark suite built exclusively for **NVIDIA DGX Spark** (GB10, `sm_121a`).

## Prerequisites

- **For Rust type checks and pure-logic tests without CUDA:** Linux with the Rust stable toolchain, `gcc`, `ar`, and `libibverbs-dev`.
- **For CUDA builds and GPU testing:** An NVIDIA DGX Spark (GB10, `arm64`, CUDA 13+, `nvcc`, `libibverbs-dev`, Rust stable toolchain).
- **For benchmark, validator, and protocol work (CPU-only):** Python 3.12+.

## Building and Running Tests

### 1. Fast CPU & Registry Checks (automatic on every PR)

These checks run on GitHub-hosted `ubuntu-latest` runners for every PR, for `main` and in the merge queue. For contributors without write access, a maintainer approves each run first. GPU checks need a DGX Spark; run `scripts/ci_spark.sh` on your own Spark when required (see below).

Run the registry checks locally before opening a PR. The workflow in [ci.yml](.github/workflows/ci.yml) is the authoritative list of public CI checks:

```bash
python3 bench/results/validate.py
python3 -m unittest bench/results/test_validate.py -v
```

### Pull Request Process (External Contributors)

1. Fork `swenor-consulting/fuego` and open a PR against `main`.
2. Confirm the public GitHub Actions check (`Registry, Protocol & Harness Checks` on `ubuntu-latest`) passes green.
3. For any Rust, CUDA, or server change, first measure the speed against the merge base, then run `./scripts/ci_spark.sh --url http://127.0.0.1:18080 --profile muse1 --speed-file /tmp/fuego_speed.json` (the profile of the server you started) against your clean PR commit on your own DGX Spark ([section 4](#4-spark-hardware--sparkmodelbench-ci-gate); add `--sparkmodelbench` for kernel, sampling, or serving changes) and paste the generated **Spark CI Proof** block into the PR description.
4. A pasted proof block is your claim, not independent verification. The maintainer reads the diff and runs their own checks on their Sparks; that run is the gate before merging to `main`.

### 2. Rust Unit Tests & Release Build

With the Linux prerequisites above, the public CI commands check workspace types and test pure Rust logic without CUDA:

```bash
FUEGO_SKIP_CUDA=1 cargo check --locked --workspace
FUEGO_SKIP_CUDA=1 RUSTFLAGS="-C link-arg=-Wl,--unresolved-symbols=ignore-all" \
  cargo test --locked -p fuego -p fuego-model
```

The test linker flag allows unresolved CUDA symbols. These commands do not build or run GPU code, and do not replace Spark proof. Do not use the flag for an engine build or call CUDA from these tests.

On a DGX Spark, leave `FUEGO_SKIP_CUDA` and the test linker flag unset for the CUDA build and tests:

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

The DeepSeek contract needs a server whose prefill chunk is at least 300 tokens and whose context holds at least `chunk + 300 + 1 + 16` tokens (one chunk, 300 suffix tokens, 1 completion token, and the 16-token reserve); the defaults do.

This checks live HTTP/SSE invariants and prints how many checks ran and passed, including SSE/non-stream parity, reasoning-off zero thinking tokens, mid-thought truncation isolation, HTTP 400 overflow, C=4 batched greedy correctness, multi-turn prefix cache reuse, forced-prefix `temperature` + `top_p` sampling past token 1, deterministic seed repeatability, `tool_calls` parsing, and 8K long-context needle retrieval.

### 4. Spark Hardware + SparkModelBench CI Gate

Running `ci_spark.sh` on a pull request executes that pull request’s code as your user, including `validate.py`, tests and `build.rs`. Read the diff first and use an account without credentials.

First compare the decode speed of your commit with its merge base. Nothing else may use the GPU, so stop your own server. On 1 Spark this command builds both commits under `target/`, starts their servers in turn and measures them:

```bash
python3 scripts/spark_speed.py run --out /tmp/fuego_speed.json -- \
  --tp 1 --model-dir /path/to/muse --draft-dir /path/to/muse-draft --max-seq 36864
```

On 2 or 4 Sparks, start the servers yourself in the order base, head, head, base, and run this on the Spark that serves HTTP after each start. It adds one session to the file:

```bash
python3 scripts/spark_speed.py measure --url http://127.0.0.1:18080 --build base --commit "$(git merge-base origin/main HEAD)" --out /tmp/fuego_speed.json
python3 scripts/spark_speed.py measure --url http://127.0.0.1:18080 --build head --commit HEAD --out /tmp/fuego_speed.json
```

Then start the server of your commit and run the gate:

```bash
./scripts/ci_spark.sh --url http://127.0.0.1:18080 --profile muse1 --speed-file /tmp/fuego_speed.json
# Or include Enntity/sparkmodelbench Protocol 4 lanes:
./scripts/ci_spark.sh --url http://127.0.0.1:18080 --profile muse1 --speed-file /tmp/fuego_speed.json --sparkmodelbench
```

Each speed session warms all five workloads before timing them. Remeasure both builds if your speed file was produced without those warmups. The speed check fails when a workload loses more than 2% of its tokens per second or of its speculative rounds per second. On one Spark, four comparisons of a build with itself differed by at most 0.4% per workload, so the check reliably detects a single-stream slowdown of about 2.5% or more. It says nothing about prefill or concurrent requests. If only tokens per second falls, the builds accept a different number of draft tokens per round; explain why in the PR.

`--profile` must match the running server (`muse1`, `muse2`, `muse4`, `deep4-switch` or `deep4-ring`). DeepSeek attention boundaries come from the loaded checkpoint's settings reported by `/health`; a server that does not report them cannot pass the parity gate. For Muse with a non-default prefill chunk size, pass the effective size as `--muse-prefill-chunk`. The diff is taken against `origin/main`; pass `--base <ref>` for another base. The script refuses uncommitted files.

Long parity requires two single-request greedy AR runs and one speculative run to return identical text for each prompt. Short single-request controls also check text and stopping with EOS enabled. The receipt records decoded context ranges and the approximate token position of any first visible difference. Run the gate on an idle server: it requires overlapping speculative runs, server evidence of decoding at widths two and four, and evidence of draft acceptance. Batch text parity against solo AR is measured, not required. The optional SparkModelBench needles lane measures recall without a base comparison; runner success is not a quality pass.

It exits 0 only when every gate your diff needs ran and passed. Otherwise it prints `INCOMPLETE` with the missing or failed gates, writes them to the receipt and exits 1. It exits 2 when the run cannot start. Skipping a required gate, or `--allow-dirty`, always gives `INCOMPLETE`. So does a speed measurement that proves nothing: other builds than the merge base and your commit, a missing session, requests that differ in prompt, token count or cached prefix, or more spread within one build than the limit (measure again on an idle Spark). A DeepSeek proof you cannot produce is listed as pending and does not make a Muse run incomplete.

## Repo Rules & Standards

- **Never commit secrets, credentials, personal hostnames, or private LAN/tailnet IPs.** Keep all configs and examples generic (`10.0.0.11`, `/path/to/model`, `http://127.0.0.1:18080`).
- **Never hand-edit benchmark numbers.** All results in `bench/results/` must come directly from raw runner outputs with matching SHA-256 digests and exact 40-character engine revisions verified by `bench/results/validate.py`.
- **Keep speculative decoding and sampling lossless.** Any optimization that alters the target distribution must be disclosed and tested separately; default paths must pass the long single-request AR parity gate and exact full-vocabulary `top_p` checks.
- **No silent regressions in usability.** Maintain `default_max_tokens = 4096`, HTTP 400 on context overflow, clean reasoning/content separation, and valid OpenAI-compatible JSON schemas.
- **Original Spark-native work.** Build clean first-principles kernels and runtime code; do not copy third-party engine code without compatible licensing and attribution.
