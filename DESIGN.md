# Fuego Architecture & Design

**All Sparks. Only Sparks.**

Fuego is an opinionated, Spark-native LLM inference engine and reproducible benchmark suite built exclusively for **NVIDIA DGX Spark** (GB10, `sm_121a`, 128 GB unified LPDDR5X per box, 20-core Grace ARM CPU, dual 200GbE ConnectX-7 RoCEv2).

## 1. Philosophy (The Fuego Constitution)

1. **Opinionated for DGX Sparks ("You can't tame the Fuego").** Pick a supported Spark count (1, 2, or 4) and model, and Fuego gives you the single best tested configuration and copy-paste command out of the box. Advanced knobs exist, but the default setup is the one we actually run.
2. **Fastest real-world value, not chasing synthetic numbers.** We optimize for usable everyday quality and real problem-solving speed, not inflated short-prompt `tok/s` or artificial output caps. Defaults are usable out of the box (`max_tokens=4096`, clean channel isolation, HTTP 400 on context overflow, real `tool_calls` parsing, lossless sampling for a request that runs alone).
3. **Open, checksummed proof for every score.** Every benchmark artifact in `bench/results/` is pinned by SHA-256 checksum, exact 40-character engine revision, model weights revision, and protocol manifest. Public scores on [enfuego.dev](https://enfuego.dev) are ingested directly from these verified artifacts.

## 2. Target Hardware & Topologies

| Setup | Hardware | Topology | Primary Models |
| --- | --- | --- | --- |
| **1 Spark** | 1x DGX Spark (128 GB) | Local | Muse Glimmer 1.5 30B NVFP4 + DFlash2 |
| **2 Sparks** | 2x DGX Spark (256 GB) | Dual-rail 200GbE ConnectX-7 RoCEv2 | Muse Glimmer 1.5 30B NVFP4 + DFlash2 |
| **4 Sparks** | 4x DGX Spark (512 GB) | Switch 1-Hop Direct / Direct Ring RoCEv2 | DeepSeek-V4.1-Flash (FP8+MXFP4 + DSpark + Engram), Muse Glimmer 1.5 30B NVFP4 + DFlash2 |
| **8 Sparks** | 8x DGX Spark (1 TB) | Switch fabric (in progress) | Not supported for serving |

These code paths are not part of any published setup:

- **Dedicated Saguaro drafter Spark:** `saguaro-worker` runs the drafter on a separate node ([`saguaro.rs`](crates/engine/src/saguaro.rs)).
- **Muse on 3 Sparks:** `run_serve` with `--tp 3` and the `tp3` workers split the target model across all three ranks ([`main.rs`](crates/engine/src/main.rs)); this is separate from the dedicated Saguaro worker.
- **UniVer tree verification:** The UniVer verifier is exercised only by `bench1`, not by the HTTP server ([`main.rs`](crates/engine/src/main.rs)).
- **SpecSched planner:** With the Muse drafter loaded, `FUEGO_MUSE_BATCH_SPEC=0` selects the fallback single-drafter planner ([`server.rs`](crates/engine/src/server.rs)).
- **DeepSeek on 8 Sparks:** The weight layout can split across eight ranks ([`arch.rs`](crates/model/src/arch.rs)), but `serve-ds1214` uses a fixed four-rank transport ([`ds_server.rs`](crates/engine/src/ds_server.rs)).

## 3. Workspace Layout

- **`crates/kernels`**: Custom CUDA `sm_121a` kernels compiled via `nvcc` in `build.rs`:
  - `W4A16_NVFP4` and `MXFP4` / `FP8` GEMMs tuned for GB10's unified memory bandwidth and tensor cores.
  - Fused RMSNorm, SwiGLU, sliding-window RoPE and global NoPE attention, DeepSeek MLA / compressed KV attention, and logit softcapping.
- **`crates/rdma`**: Zero-NCCL, one-sided `libibverbs` `RDMA_WRITE` collectives with UMA trailing-flag polling:
  - The host AllReduce selector uses Switch 1-Hop Direct through 45 KiB. On a four-rank switch, DeepSeek's generic BF16 GPU helper (`allreduce_bf16_inplace_slot`) uses 1-hop below 327,680 elements and a bandwidth-oriented ring at or above that cutoff. The separate short FFN prefill path can use a 1-hop FP8 exchange instead.
  - Dual-rail 200GbE striping and direct ring fallback for switchless clusters.
- **`crates/spec`**: Exact lossless speculative verification primitives (`UniVer` tree verification, `Saguaro` async pre-draft cache, continuous batch scheduler).
- **`crates/model`**: Safetensors weight loaders and GPU forward-pass runners:
  - `muse.rs` + `dflash2.rs`: `Muse-Glimmer-1.5-30B-NVFP4` (52 dense layers, 3 sliding-2048 + 1 global NoPE) + 5-layer `DFlash2` drafter (`block_size=16`, CUDA-graphed `T=1`, `T=16`, and batched decode).
  - `deepseek_v41.rs` + `engram.rs`: `DeepSeek-V4.1-Flash` (40 layers, FP8 dense + MXFP4 routed experts, compressed KV indexer, `Engram` table, 3-layer `DSpark` drafter).
  - Exact full-vocabulary multi-shard `top_p` nucleus sampler (`try_nucleus_from_shard_summaries` with exact shard `(max, sum_exp)` -> `Z_full` and automatic full-vocabulary fallback on flat distributions).
- **`crates/engine`**: OpenAI-compatible HTTP/SSE servers for Muse and DeepSeek (`GET /health`, `GET /v1/models`, `POST /tokenize`, `POST /v1/chat/completions`, `POST /v1/completions`).
  - **Trusted networks only:** The server has no login or TLS. Do not expose it directly to the internet.
  - Both servers separate reasoning from visible content and report `usage.completion_tokens_details.reasoning_tokens` and `usage.prompt_tokens_details.cached_tokens`. On DeepSeek, a request that starts in a batch reuses no prefix; one prefilled alone reports any reuse even if it later moves into a batch. Both reject requests that exceed the configured context with HTTP 400 `context_length_exceeded`.
  - Muse emits structured `tool_calls` in both SSE and non-streaming chat responses. DeepSeek emits structured `tool_calls` only in non-streaming chat responses. On Muse, `tool_choice: "none"` leaves the tools out of the prompt. Muse accepts `"required"`, `"any"` and objects such as a named function or `allowed_tools`, but does not enforce them: they work like `"auto"`. DeepSeek ignores `tool_choice`.
  - Both servers support prompt logprobs for standalone, non-streaming `POST /v1/completions` requests with `echo: true` and `logprobs` set.
  - Both servers accept exact token IDs on `/v1/completions`, match `cache_salt` when reusing a prefix, and support `ignore_eos` to generate the full token budget. An explicit `reasoning_effort` takes precedence over a false `thinking` or `enable_thinking` in `chat_template_kwargs`.
  - Greedy speculative decoding preserves plain autoregressive output. Both servers run sampled and prompt-scoring requests alone after the active batch finishes; Muse does the same for FIFO requests. On Muse, later requests of the same or lower priority wait behind them; higher priorities go first and can delay them without limit. DeepSeek admits requests in arrival order, without priorities. Both servers drop requests whose clients disconnect while waiting; requests already running continue to completion.
  - DeepSeek's batch slots hold 10,240 tokens (`BATCH_MAX_SEQ`); admission reserves 32 tokens, leaving up to 10,208 for the prompt plus requested output. The DeepSeek fast paths also have separate limits: GPU top-k uses a cutoff of 40,960 compressed positions, and an SP4 prefill that starts at a nonzero offset must end at or below 40,960 tokens. These are not the server's overall context limit.
- **`scripts/` & `bench/`**:
  - `bench/test_engine_contract.py`: Live HTTP/SSE contract gate (channel isolation, forced-prefix sampling past token 1, seed repeatability, HTTP 400 overflow, batched C=4 correctness, prefix cache reuse, `tool_calls`, 8K needle retrieval).
  - `scripts/eval_fuego.py` & `scripts/eval_broad.py`: Deterministic FIRE quality evaluator (240 items: 60 GPQA Diamond, 60 MMLU-Pro, 60 IFEval, 60 LiveCodeBench) with exact per-question monotonic `solve_time` and `truncated_count` tracking.
  - `bench/muse_context_sweep.py` & `bench/muse_concurrency_sweep.py`: 1K/8K/32K solo speed and multi-user concurrency sweeps.
  - `bench/results/validate.py` & `test_validate.py`: Strict registry, hash, protocol, and telemetry validator run in CI on every push.
  - `scripts/ci_spark.sh`: Spark hardware and SparkModelBench Protocol 4 CI script.

## 4. Measurement & Ranking Model

- **Quality Score (FIRE):** Accuracy across 240 stratified tasks (60 GPQA Diamond, 60 MMLU-Pro, 60 IFEval, 60 LiveCodeBench). The current `quality_v1_5_protocol*.json` manifests use `max_tokens=4096, temperature=0.0, top_p=1.0` for Thinking Off and `max_tokens=16384, temperature=1.0, top_p=0.95` with deterministic per-item seeds for Thinking On. Published results keep the manifest used to measure them.
- **Solve Speed (headline):** `100 * 10 / (mean_solve_s + 10)`, where `mean_solve_s` is the mean wall-clock solve time in seconds across the 240 FIRE questions.
- **Token Speed & Team Speed:** Measured separately at 1K, 8K, and 32K input sizes; see the [testing protocol](bench/TESTING_PROTOCOL.md) for the score definitions.
- **Best Value (Fuego's Pick):** For every model (local and cloud), Fuego tests all supported thinking levels and picks the highest combined `0.5 * Quality + 0.5 * Speed` setting as its opinionated recommendation.

## 5. Active Roadmap

1. **Complete Solve Speed + Thinking sweeps** across DeepSeek 4-Spark (Off + On) and Muse 1/2/4-Spark (Off + Low/Medium/High) using the `quality_v1_5_protocol*.json` manifests.
2. **SparkModelBench Protocol 4 readiness** (`Enntity/sparkmodelbench`):
   - Batched context > 16K for Staggered C4 and expanded DeepSeek context (64K/128K) for 2-hop needles.
   - Streaming `tool_calls` on DeepSeek and multi-slot prefix cache for concurrent agent loops.
3. **DeepSeek 4-Spark speed optimization & 8-Spark scaling**: GPU-fused nucleus sampling, faster prefill/decode kernels, and 8-Spark fabric support.
