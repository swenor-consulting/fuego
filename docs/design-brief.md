# Fuego design brief

Written by Fleet Main at adoption on 2026-12-25 from the owner's request, the README and the [testing protocol](../bench/TESTING_PROTOCOL.md). The owner may correct it at any time.

## Product

Fuego is an opinionated multi-model inference engine and benchmark suite in Rust and CUDA C++, exclusively for NVIDIA DGX Spark (GB10, `sm_121a`). Text serving and benchmarks are available today; decision models for classification and routing, image, video and voice inference are planned in this repository. Results are published at enfuego.dev; the website is not part of this repository.

Users are DGX Spark owners who want one tested command, power users who override flags, and operators who want to run their media models locally. Existing LLM commands and the OpenAI-compatible HTTP/SSE API stay.

Correctness work comes first. Video is the first native media target; the first model family is a separately decided integration. See [the architecture](../DESIGN.md#multi-model-architecture) for the integration order and open gates.

### Recommended LLM setups

The [Spark tier file](../spark-tiers.toml) owns the recommendations and Spark gate profiles. See the [README](../README.md#pick-your-sparks) for the corresponding measurements and the [review policy](../.github/review-policy.md#required-ci) for when each profile runs.

| Sparks | Recommended setup | Crate | Profile | Status |
| --- | --- | --- | --- | --- |
| 1 | Muse Glimmer 1.5 30B NVFP4 + DFlash-2 | `crates/engine` | `muse1` | ready |
| 2 | Muse Glimmer 1.5 30B NVFP4 + DFlash-2 | `crates/engine` | `muse2` | ready |
| 4 | DeepSeek V4.1 Flash 1214 + DSpark (switch) | `crates/engine` | `deep4-switch` | ready |
| 8 | — | — | — | open |

## Non-negotiables

Changing one of these needs the owner's approval and a `Gate:` line in the pull request.

1. **Real value over synthetic numbers.** Defaults are tuned for answers that are fast, coherent and free of repetition loops.
2. **Lossless speculative decoding for one request.** For one greedy request with no reused prefix, drafts on and drafts off must produce exactly the same text, including across long-context path changes. On Muse, an answer after prefix reuse can be worded differently. When requests run together, the Spark gate reports text equality against a single request but does not require it. A fixed 24-task quality sentinel checks for a drop at four requests; it is not proof of equal quality. A separate comparison with the full 240 questions, alone and together, is planned.
3. **Every published number can be checked.** It belongs to one committed 40-character revision and to checksummed files in `bench/results/`, produced as the testing protocol says. No estimates, no mixed revisions, no skipped suites. Never edit a result by hand to make a check pass.
4. **DGX Spark only.** No work for other hardware.
5. **Public repository, no private data.** The repository is public under Apache-2.0 since 2026-12-25. Secrets, personal hostnames, private addresses, raw prompts, raw answers and private metadata never go into Git, issues or pull requests.

## Architecture

[DESIGN.md](../DESIGN.md) describes the architecture, the measurement model and the roadmap; the README shows how to run each setup. Where they differ from the code, the code decides. [CONTRIBUTING.md](../CONTRIBUTING.md) holds the rules for all contributors.

## Toolchain and verification

| What | Where it runs | Command |
|---|---|---|
| Registry, protocol and checksum checks | Anywhere with Python 3.12 | `python3 bench/results/validate.py` and `python3 -m unittest bench/results/test_validate.py -v` |
| Speculation core | Anywhere with Rust | `cargo test --locked -p fuego-spec` |
| RDMA transport | Host with libibverbs headers; tests need the network hardware | `cargo build --locked -p fuego-rdma` |
| Workspace Rust types | Linux with Rust, `gcc`, `ar`, and `libibverbs-dev`, no CUDA | `FUEGO_SKIP_CUDA=1 cargo check --locked --workspace` |
| Model and engine pure Rust logic | Linux with Rust, `gcc`, `ar`, and `libibverbs-dev`, no CUDA | `FUEGO_SKIP_CUDA=1 RUSTFLAGS="-C link-arg=-Wl,--unresolved-symbols=ignore-all" cargo test --locked -p fuego -p fuego-model -p fuego-drama3` |
| Kernels, model, engine with CUDA | DGX Spark with CUDA 13.0 | `cargo test --locked -p fuego -p fuego-model -p fuego-drama3` |
| Live HTTP and SSE contract | DGX Spark with a running server | `scripts/ci_spark.sh --url URL` |

The Fleet lanes have no CUDA compiler. The CPU checks cover Rust types and pure logic; they do not build or run GPU code or replace Spark proof. Run the Spark checks without the skip switch or the test linker flag. A change to GPU code, the model, the engine or the transport is not verified until it ran on a Spark. Say so in the pull request instead of claiming it, and keep the pull request open until Main has arranged the run.

## Using the Sparks

The Sparks are shared, and benchmark runs need them without any other load. Builders never log in to a Spark, start a GPU job or stop a process there on their own. Main books a named Spark and a time slot with the operator for each job and records the answer on the Pad task.

## Plan

Pad `PLAN-1` owns scope, order and open questions.
