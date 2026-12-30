# Fuego Architecture & Design

**All Sparks. Only Sparks.**

Fuego is an opinionated, Spark-native inference engine and reproducible benchmark suite built exclusively for **NVIDIA DGX Spark** (GB10, `sm_121a`, 128 GB unified LPDDR5X per box, 20-core Grace ARM CPU, dual 200GbE ConnectX-7 RoCEv2). It serves LLMs today; decision models, image, video and voice are planned.

## 1. Philosophy (The Fuego Constitution)

1. **Opinionated for DGX Sparks ("You can't tame the Fuego").** Pick a supported Spark count (1, 2, or 4), and Fuego gives you the [single best tested model and configuration](README.md#pick-your-sparks) and copy-paste command out of the box. Advanced knobs exist, but the default setup is the one we actually run.
2. **Fastest real-world value, not chasing synthetic numbers.** We optimize for usable everyday quality and real problem-solving speed, not inflated short-prompt `tok/s` or artificial output caps. Defaults are usable out of the box (`max_tokens=4096`, clean channel isolation, HTTP 400 on context overflow, real `tool_calls` parsing, lossless sampling for a request that runs alone).
3. **Open, checksummed proof for every score.** Every benchmark artifact in `bench/results/` is pinned by SHA-256 checksum, exact 40-character engine revision, model weights revision, and protocol manifest. Public scores on [enfuego.dev](https://enfuego.dev) are ingested directly from these verified artifacts.

## 2. Target Hardware & Topologies

See the [README](README.md#pick-your-sparks) for the recommended setup at each Spark count. The table here describes hardware and serving support, not alternative recommendations.

| Setup | Hardware | Topology |
| --- | --- | --- |
| **1 Spark** | 1x DGX Spark (128 GB) | Local |
| **2 Sparks** | 2x DGX Spark (256 GB) | Dual-rail 200GbE ConnectX-7 RoCEv2 |
| **4 Sparks** | 4x DGX Spark (512 GB) | Switch 1-Hop Direct; direct ring RoCEv2 also works, but has no published 1214 result |
| **8 Sparks** | 8x DGX Spark (1 TB) | Switch fabric work planned; not supported for serving |

These code paths are not part of any published setup:

- **Dedicated Saguaro drafter Spark:** `saguaro-worker` runs the drafter on a separate node ([`saguaro.rs`](crates/engine/src/saguaro.rs)).
- **Muse on 3 Sparks:** `run_serve` with `--tp 3` and the `tp3` workers split the target model across all three ranks ([`main.rs`](crates/engine/src/main.rs)); this is separate from the dedicated Saguaro worker.
- **UniVer tree verification:** The UniVer verifier is exercised only by `bench1`, not by the HTTP server ([`main.rs`](crates/engine/src/main.rs)).
- **SpecSched planner:** With the Muse drafter loaded, `FUEGO_MUSE_BATCH_SPEC=0` selects the fallback single-drafter planner ([`server.rs`](crates/engine/src/server.rs)).
- **DeepSeek on 8 Sparks:** The weight layout can split across eight ranks ([`arch.rs`](crates/model/src/arch.rs)), but `serve-ds1214` uses a fixed four-rank transport ([`ds_server.rs`](crates/engine/src/ds_server.rs)).

## 3. Workspace Layout

- **`crates/cuda-build`**: A shared `nvcc` step for the `build.rs` of crates with CUDA kernels. It builds and links one static library per crate, so library names must differ.
- **`crates/kernels`**: Custom CUDA `sm_121a` kernels compiled via `nvcc` in `build.rs`:
  - `W4A16_NVFP4` and `MXFP4` / `FP8` GEMMs tuned for GB10's unified memory bandwidth and tensor cores.
  - Fused RMSNorm, SwiGLU, sliding-window RoPE and global NoPE attention, DeepSeek MLA / compressed KV attention, and logit softcapping.
- **`crates/rdma`**: Zero-NCCL, one-sided `libibverbs` `RDMA_WRITE` collectives with UMA trailing-flag polling:
  - The host AllReduce selector uses Switch 1-Hop Direct through 45 KiB. On a four-rank switch, DeepSeek's generic BF16 GPU helper (`allreduce_bf16_inplace_slot`) uses 1-hop below 327,680 elements and a bandwidth-oriented ring at or above that cutoff. The separate short FFN prefill path can use a 1-hop FP8 exchange instead.
  - Dual-rail 200GbE striping and direct ring fallback for switchless clusters.
- **`crates/spec`**: Exact lossless speculative verification primitives (`UniVer` tree verification, `Saguaro` async pre-draft cache, continuous batch scheduler).
- **`crates/model`**: Safetensors weight loaders and GPU forward-pass runners:
  - `muse.rs` + `dflash2.rs`: `Muse-Glimmer-1.5-30B-NVFP4` (52 dense layers, 3 sliding-2048 + 1 global NoPE) + 5-layer `DFlash2` drafter (`block_size=16`, CUDA-graphed `T=1`, `T=16`, and batched decode).
  - `deepseek_v41.rs` + `engram.rs`: `DeepSeek-V4.1-Flash` (40 layers, compressed KV indexer, `Engram` table, 3-layer `DSpark` drafter). The target keeps the checkpoint’s FP8 attention and shared-expert projections, BF16 vocabulary head, and MXFP4 routed experts. Avoiding a second rounding of dense weights reduces thinking loops. DSpark retains its separate draft-head and Markov paths.
  - Exact full-vocabulary multi-shard `top_p` nucleus sampler (`try_nucleus_from_shard_summaries` with exact shard `(max, sum_exp)` -> `Z_full` and automatic full-vocabulary fallback on flat distributions).
- **`crates/drama3`**: Drama 3 speech model with its own kernels and program, `fuego-drama3`. Opt-in and experimental; no other crate depends on it. See its [README](crates/drama3/README.md).
- **`crates/engine`**: OpenAI-compatible HTTP/SSE servers for Muse and DeepSeek (`GET /health`, `GET /v1/models`, `POST /tokenize`, `POST /v1/chat/completions`, `POST /v1/completions`).
  - **Trusted networks only:** The server has no login or TLS. Do not expose it directly to the internet.
  - Both servers separate reasoning from visible content and report `usage.completion_tokens_details.reasoning_tokens` and `usage.prompt_tokens_details.cached_tokens`. On DeepSeek, a request that starts in a batch reuses no prefix; one prefilled alone reports any reuse even if it later moves into a batch. Both reject requests that exceed the configured context with HTTP 400 `context_length_exceeded`.
  - Muse emits structured `tool_calls` in both SSE and non-streaming chat responses. DeepSeek emits structured `tool_calls` only in non-streaming chat responses. On Muse, `tool_choice: "none"` leaves the tools out of the prompt. Muse accepts `"required"`, `"any"` and objects such as a named function or `allowed_tools`, but does not enforce them: they work like `"auto"`. DeepSeek ignores `tool_choice`.
  - Both servers support prompt logprobs for standalone, non-streaming `POST /v1/completions` requests with `echo: true` and `logprobs` set.
  - Both servers accept exact token IDs on `/v1/completions`, match `cache_salt` when reusing a prefix, and support `ignore_eos` to generate the full token budget. An explicit `reasoning_effort` takes precedence over a false `thinking` or `enable_thinking` in `chat_template_kwargs`.
  - Greedy speculative decoding preserves plain autoregressive output for a request that runs alone. For concurrent requests, the Spark gate reports text equality and checks answer quality; it does not require the same text as a single request. Both servers run sampled and prompt-scoring requests alone after the active batch finishes; Muse does the same for FIFO requests. On Muse, later requests of the same or lower priority wait behind them; higher priorities go first and can delay them without limit. DeepSeek admits requests in arrival order, without priorities. Both servers drop requests whose clients disconnect while waiting; requests already running continue to completion.
  - DeepSeek's batch slots hold 10,240 tokens (`BATCH_MAX_SEQ`); admission reserves 32 tokens, leaving up to 10,208 for the prompt plus requested output. The DeepSeek fast paths also have separate limits: GPU top-k uses a cutoff of 40,960 compressed positions, and an SP4 prefill that starts at a nonzero offset must end at or below 40,960 tokens. These are not the server's overall context limit.
- **`scripts/` & `bench/`**:
  - `bench/test_engine_contract.py`: Live HTTP/SSE contract gate (channel isolation, forced-prefix sampling past token 1, seed repeatability, HTTP 400 overflow, batched C=4 correctness, prefix cache reuse, `tool_calls`, 8K needle retrieval).
  - `scripts/eval_fuego.py` & `scripts/eval_broad.py`: Deterministic FIRE quality evaluator (240 items: 60 GPQA Diamond, 60 MMLU-Pro, 60 IFEval, 60 LiveCodeBench) with exact per-question monotonic `solve_time` and `truncated_count` tracking.
  - `bench/muse_context_sweep.py` & `bench/muse_concurrency_sweep.py`: 1K/8K/32K solo speed and multi-user concurrency sweeps.
  - `bench/results/validate.py` & `test_validate.py`: Strict registry, hash, protocol, and telemetry validator run in CI on every push.
  - `scripts/ci_spark.sh`: Spark hardware and SparkModelBench Protocol 4 CI script.

## 4. Measurement & Ranking Model

- **Quality Score (FIRE):** Accuracy across 240 stratified tasks (60 GPQA Diamond, 60 MMLU-Pro, 60 IFEval, 60 LiveCodeBench). The current `quality_v1_6_protocol*.json` manifests use `max_tokens=4096, temperature=0.0, top_p=1.0` for Thinking Off and `max_tokens=16384, temperature=1.0, top_p=0.95` with deterministic per-item seeds for Thinking On. Published results keep the manifest used to measure them.
- **Solve Speed (headline):** `100 * 10 / (mean_solve_s + 10)`, where `mean_solve_s` is the mean wall-clock solve time in seconds across the 240 FIRE questions.
- **Token Speed & Team Speed:** Measured separately at 1K, 8K, and 32K input sizes; see the [testing protocol](bench/TESTING_PROTOCOL.md) for the score definitions.
- **Best Value (Fuego's Pick):** For every model (local and cloud), Fuego tests all supported thinking levels and picks the highest combined `0.5 * Quality + 0.5 * Speed` setting as its opinionated recommendation. This chooses a thinking level within a model, not the model for a Spark count.

## 5. Active Roadmap

1. **Solve Speed + Thinking sweeps** use the `quality_v1_6_protocol*.json` manifests on the recommended setups in the [README](README.md#pick-your-sparks).
2. **SparkModelBench Protocol 4 readiness** (`Enntity/sparkmodelbench`):
   - Batched context > 16K for Staggered C4 and expanded DeepSeek context (64K/128K) for 2-hop needles.
   - Streaming `tool_calls` on DeepSeek and multi-slot prefix cache for concurrent agent loops.
3. **DeepSeek 4-Spark speed optimization & 8-Spark scaling**: GPU-fused nucleus sampling, faster prefill/decode kernels, and 8-Spark fabric support.

## Multi-model architecture

This is a plan, not a list of supported media models or routes.

| Decision | Why, and what we ruled out |
| --- | --- |
| **Share only what repeats.** [Muse](crates/engine/src/server.rs) and [DeepSeek](crates/engine/src/ds_server.rs) each queue worker jobs, drop abandoned queued work, admit context and batch slots, populate timings, report token usage and frame SSE deltas and termination. They already share types like `Timings` and `StreamItem` and the `chat_token_usage` helper. Keep both servers unchanged; extract only pieces two working backends actually need. | Reuse queue mechanics, admission plumbing, clocks, usage reporting or event delivery where the contracts match; don't replace model policies such as Muse priority versus DeepSeek FIFO, cache rules or token accounting with a universal scheduler. |
| **Type each backend at the boundary.** Text takes prompts/token IDs and returns tokens with token deltas; image/video take typed prompts and media references and return artifacts with step or stage progress; voice takes text and voice settings and returns audio with synthesis progress. Decision takes an input and a closed list of choices; it returns one allowed choice and a probability for each choice, normalized over that list, without streaming. An out-of-list answer is an error. | Typed results let callers validate dimensions, duration and usage in the right units; reject a generic blob-in/blob-out API. |
| **One selected media bundle and one active job per Spark initially.** Do not colocate with an LLM or a second media bundle until the combination is measured and admitted. Reserve before loading, make weights available only after validation and transfer succeed, retain idle weights only for the next use of the same phase, and unload only after work and transfers drain; discard partial loads on failure. | Spark's 128 GB is shared, not a dedicated VRAM quota; refuse requests larger than configured capacity with a memory-limit error and return a retryable capacity error for temporary contention instead of allocating until OOM or evicting active work. Benchmarks own their Sparks exclusively. |
| **Read and transfer weights in bounded chunks.** Use checked file ranges and one reusable staging buffer with a fixed cap. The current `SafetensorsStore` read and `upload_bytes` path reads a tensor into memory before copying it. | Bound peak staging independently of tensor size; replace whole-tensor staging for the new bundle, not the existing loaders. This is a memory change, not a speed claim. |
| **Local adapter only as an explicit opt-in.** Use it for missing native components when the operator provides a permitted, pinned local program/model. Use a fixed executable and argument layout without a shell, bounded IPC, wall-time and memory limits, and terminate and reap the whole process tree on cancel, timeout or shutdown. Charge it to the same Spark budget. | This fills component gaps without making an external runtime the default; attribute its results to the adapter, not Fuego. Leave it disabled until its own slice verifies that the operator can enforce [the process boundary](.github/review-policy.md#planned-media-boundaries). |
| **Compatibility at the HTTP edge.** Plan `POST /v1/images/generations`, `POST /v1/images/edits` and `POST /v1/audio/speech`. Speech takes one text and one voice and returns one result; multi-speaker scenes get a separate route later. Reuse route names from the [historical OpenAI Videos API](https://developers.openai.com/api/reference/resources/videos/): `POST /v1/videos` returns `202` and a job ID; `GET /v1/videos/{id}` reports state and progress; `GET /v1/videos/{id}/content` serves only a completed artifact. Fuego extends `DELETE /v1/videos/{id}` to remove queued jobs and stop running jobs at the next safe boundary, in addition to deleting terminal jobs and their artifacts. | A job survives a disconnected client without a long-lived request. No separate cancel route or job listing; no partial artifacts or completed cancellation status before work stops. Job IDs are bearer keys, not user accounts. |
| **Prove equivalence before reporting speed.** Fix revisions, variant, input, seed/noise, dtype and schedule. “Exact” means bit equality of like-for-like tensors and of canonical decoded media: pixels for images, ordered frames and timestamps for video, PCM samples with the same rate and channel layout for audio. | Encoded container bytes can differ without changing media; if arithmetic is not bit-exact, declare tensor tolerances before the run and call it a tolerance match, not exact. |

Decision models target classification and routing with a small model that answers in one step or a few tokens. Start with a typed route over an existing text backend's prompt log-probability scoring; add a separate backend only when a model needs it. Measure low latency rather than promising it.

### New model families

Each new family gets its own crate, with its own kernels, licence notice, GPU-free tests, CUDA-free CI build and named maintainer. It starts off by default; no generic crate or other family depends on it. Move code into the core only once a second family actually uses it. A small shared `nvcc` helper may start with `fuego-kernels` as its first user. Muse, DeepSeek and existing commands stay unchanged.

An experimental standalone program needs exclusive use of its Spark. Wire supported families into the `fuego` command, not the generic libraries, so admission sees every loaded model. Promote a family into the default build case by case, only if it passes the testing protocol, can be recommended and has an active maintainer. Remove broken crates if nobody repairs them.

### Shared memory budget

For admission, reserve OS/driver headroom out of **128 GB per Spark**, then cap resident weights and caches, staging, decoded media buffers, activations/workspace and any adapter peak within the remaining operator budget. Refuse colocation before loading. Reserve the peak for each phase, including overlaps during transitions, and refuse loads or jobs without a known bound. We expect the transformer to dominate runtime, so make it native first. Keep text encoding and video/audio decoding external initially; only an approved adapter may run them as part of a Fuego job and must fit the same phase budget. Load one phase at a time, unload it before moving to the next, and carry only bounded intermediates. No all-resident pipeline; validate the reservations on Spark before declaring supported input sizes.

### First native video slices

Keep the bundle format, bounded loader, admission, lifecycle and CUDA building blocks model-agnostic in Fuego. The shared `fuego-bundle` loader is the exception to waiting for a second working family: its first two planned users are the native video transformer and a contributor's voice backend. Publishing a restricted family's crate is a separate owner decision. MiniMax H3 and Singularity V3 video are a separately decided integration, not a recommendation or a commitment to publish that crate. Any such integration is opt-in with operator-licensed weights; Fuego ships neither those weights nor sample media. Qwen Image 2512, Qwen Image Edit 2511 and Qwen3-TTS 1.7B (Base, VoiceDesign and tokenizer) are Apache-2.0 candidates, not current support. Drama 3 is at most an opt-in, independently written integration in a crate of its own, separately decided, for operator-licensed weights; not a recommendation.

1. **Load one checked model bundle through the generic loading path.** Exercise the [local bundle contract](#local-bundle-format-and-admission) with synthetic data, not a model family. CPU proof: corrupt or truncated components, same-shape wrong variants and bounded reads. Spark proof: destination bytes match, staging stays within the reservation and failed loads release their allocations.
2. **Run one diffusion transformer step.** The owner approved publishing the opt-in family crate on 2026-12-26 under the conditions above. After slice 1, start with one BF16 block in parallel with the DeepSeek correctness work. The standalone H3 block check accepts up to 55,730 packed rows; the independent dense attention witness is limited to 4,096 rows. The packed stack runs all 50 blocks, not a full denoise step, and does not serve requests. Bind the recipe, modulation adapter and transformer together by full digests. Compare named intermediate and output tensors against the pinned reference on a small fixed input on Spark; check tensor names, shapes and precision on CPU. Share only the transformer operations shown to match, not variant-specific modulation weights.
3. **Wire conditioning and schedules separately.** FL2VA takes a first and/or last keyframe, not audio. Ref2VA takes a semantically ordered mix of image, video and audio references. Both produce video and audio: each transformer call advances separate video and audio schedules. Keep each variant's conditioning and modulation weights distinct. Pin recipe counts after a reference run: Diffusers counts sigma grid points, one more than model evaluations. Prove input rejection, reference order, step order and cancellation on CPU, and fixed-input conditioning and both latent traces on Spark. Text encoding and video/audio decoding are subsequent phases, not part of this latent-only slice.

Start with Diffusers at its pinned revision: [H3 transformer](https://github.com/huggingface/diffusers/blob/0fe91f0368fa636e43701120873fd4270a2e0915/src/diffusers/models/transformers/transformer_minimax_h3.py) for slice 2, and the [pipeline reference](https://github.com/huggingface/diffusers/blob/0fe91f0368fa636e43701120873fd4270a2e0915/docs/source/en/api/pipelines/minimax_h3.md) and [modular pipeline sources](https://github.com/huggingface/diffusers/tree/0fe91f0368fa636e43701120873fd4270a2e0915/src/diffusers/modular_pipelines/minimax_h3) for slice 3. The secondary transformer reference is TensorFold's BF16 CUDA implementation, limited to [the H3 sources](https://github.com/cswenor/TensorFold/tree/7dc84af79a3cc9aa12cf310e49698b60ddd6df25/zig/src/families/h3) and [the CUDA recipe](https://github.com/cswenor/TensorFold/blob/7dc84af79a3cc9aa12cf310e49698b60ddd6df25/docs/recipes/minimax-h3-cuda.md). Check each file's Apache-2.0 header and applicable NOTICE before porting and keep required attribution. Otherwise use only model cards, configs and weight tensor names; don't read or port ComfyUI, its nodes or the publisher's unlicensed implementation.

CPU checks must cover reservation/refusal, lifecycle transitions, media limits, job ownership and adapter cleanup without CUDA. A Spark run must prove step parity, then decoded-media parity when the full pipeline exists, and record load time and per-phase peak shared memory on the exact revision. **Open, not an implementation slice:** measure Fuego's disk reads and device copies separately with cold and warm file caches before testing parallel reads or other loading optimizations. Publish no media or loading benchmark numbers until the [testing protocol](bench/TESTING_PROTOCOL.md) defines those measurements, fixtures and validation; never present private baselines or other programs' results as Fuego numbers.

### Local bundle format and admission

The operator supplies a trusted `bundle.json` and its local files, and keeps the directory layout stable during loading. The manifest is not a signature; the loader does not fetch models. Version 1 requires `identity` (recipe, variant, upstream `owner/repo` and full revision, licence name and nonempty local licence file), `files` (relative path, byte size and full lowercase SHA-256, with at least one nonempty component marked `config: true`), and a nonempty `tensors` index (file plus named tensor with dtype, shape, absolute byte offset and byte size). Configuration files may total at most 1 MiB. The loader rejects links and undeclared entries and checks the recipe and variant against the caller's expected pair, even when tensor shapes match. See the [synthetic bundle](crates/bundle/src/tests.rs) for a complete example.

Before requesting staging or allocating weights, the loader checks inventory, sizes, tensor ranges and the caller's memory budget. During upload it reads component bytes once using a reusable 1 MiB staging buffer, hashes them, and copies indexed ranges before reusing the buffer. It returns weights and configuration only after full SHA-256 verification of every component. The digest proves the bytes of a configuration, not its syntax or schema: `VerifiedBundle::config` parses it and returns the error, and a recipe reads its configuration before it uses the weights. Positional reads create no file mappings; `MemoryBudget::system` uses Linux `MemAvailable` to account for reclaimable file cache. The reservation calculator includes the original, replacement and workspace while they overlap in a future adapter merge, assuming each original is released when its replacement completes. This slice does not perform merges.
