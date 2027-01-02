# Fuego

**From DGX Spark to Fuego. You can't tame the Fuego.**

Fuego is an opinionated, Blackwell-native (`sm_121a`) LLM inference engine written in Rust and CUDA C++ exclusively for NVIDIA DGX Spark (GB10) clusters.

Most inference stacks hand you fifty knobs and leave you to guess which model, quantization, drafter, and transport actually work well together. Fuego takes the opposite stance: we benchmark the hardware, pick the best stack for your Spark count, and tell you what to run, with full proof published live at [enfuego.dev](https://enfuego.dev).

Our rule is simple: **fastest real value from the models, not chasing synthetic numbers.** We tune defaults so models feel fast, stay coherent, avoid repetition loops, and handle real work reliably out of the box.

- **You have 1 Spark:** run this.
- **You have 2 Sparks:** run this.
- **You have 4 Sparks:** run this.
- **You have 8 Sparks:** open until we have measured it.

Power users can still override flags, swap thinking levels, or dig into raw latency traces. Everyone else gets our best tested setup on the first command.

## Pick Your Sparks

Live Quality Score (FIRE) and Speed Score comparisons against frontier cloud models are published at [enfuego.dev](https://enfuego.dev).

The [Spark tier file](spark-tiers.toml) defines one recommendation per measured Spark count. Thinking is a per-request choice within that model, not a separate recommendation.

| Sparks | Recommended setup | Crate | Profile | Status | FIRE quality (correct out of 240) | One user (tok/s, Thinking Off) |
| --- | --- | --- | --- | --- | --- | ---: |
| 1 | Muse Glimmer 1.5 30B NVFP4 + DFlash-2 | `crates/engine` | `muse1` | ready | 158/240 off; 188/240 with medium thinking | 45.38 |
| 2 | Muse Glimmer 1.5 30B NVFP4 + DFlash-2 | `crates/engine` | `muse2` | ready | 157/240 off | 61.52 |
| 4 | DeepSeek V4.1 Flash 1214 + DSpark (switch) | `crates/engine` | `deep4-switch` | ready | 185/240 off; 198/240 on | 89.99 |
| 8 | — | — | — | open | — | — |

The measured setups used context limits of 36,864 tokens with Thinking Off for Muse on one and two Sparks and 49,152 with medium thinking on one Spark. On four Sparks, DeepSeek used 40,960 with Thinking Off and 69,632 with Thinking On.

For one user with DeepSeek Thinking On, the first visible text took about 30 s in new conversations: the medians of three trials each at 1K, 8K and 32K were 30.2, 28.5 and 34.5 s, versus 0.43, 2.09 and 8.96 s with Thinking Off. Individual waits varied widely, and follow-ups took longer with Thinking On; mean FIRE solve time was 6.71 s off and 44.38 s on.

One-user speed is the mean across the five decode workloads in the [results registry](bench/results/v1.json). To replace a recommendation, measure the candidate's quality and speed on that Spark count using the [published protocols](bench/TESTING_PROTOCOL.md) and follow the [two-pull-request tier procedure](CONTRIBUTING.md#4-spark-hardware--sparkmodelbench-ci-gate).

In the historical four-Spark comparison, DeepSeek 1214 scored higher on FIRE than Muse (164/240 off on 2026-12-26) at similar one-user speed (88.01 tok/s for Muse). In the Thinking Off **128-token probe**, Muse reached 161.02 tok/s in aggregate at four concurrent requests versus 117.63 for DeepSeek 1214 on the switch, and reached 340.11 tok/s at 16. The 1214 probe stopped at four; the older 1017 runs above four used different weights. Muse TP4 results remain in the registry.

## Quick Start

**Trusted networks only:** The server has no login or TLS, and the examples below bind its HTTP API to all interfaces (`0.0.0.0`).

Build on a DGX Spark (CUDA 13.0 + Rust):

```bash
cargo build --release -p fuego
cargo test -p fuego
```

### 1 Spark

```bash
./target/release/fuego serve \
  --tp 1 \
  --model-dir /path/to/muse-glimmer-1.5-nvfp4 \
  --draft-dir /path/to/muse-glimmer-1.5-dflash2 \
  --max-seq 36864 \
  --http-bind 0.0.0.0:18080
```

### 2 Sparks (Dual-Rail 200GbE RoCEv2)

```bash
# Rank 0 (coordinator + HTTP API):
./target/release/fuego serve \
  --tp 2 \
  --model-dir /path/to/muse-glimmer-1.5-nvfp4 \
  --draft-dir /path/to/muse-glimmer-1.5-dflash2 \
  --addr 10.0.0.11 --port 29500 \
  --max-seq 36864 \
  --http-bind 0.0.0.0:18080

# Rank 1 (worker):
./target/release/fuego tp2 \
  --rank 1 \
  --model-dir /path/to/muse-glimmer-1.5-nvfp4 \
  --draft-dir /path/to/muse-glimmer-1.5-dflash2 \
  --addr 10.0.0.11 --port 29500 \
  --max-seq 36864
```

### 4 Sparks (DeepSeek-V4.1-Flash-1214, Switch 1-Hop Direct)

Download the pinned official checkpoint with the Hugging Face CLI, then build
a TP4 pack. The sharder requires Python `numpy` and `tokenizers==0.22.2`.
Use the same snapshot for all weights, Engram tables, and the tokenizer.

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --include 'model-*.safetensors' --include 'model.safetensors.index.json' \
  --include 'config.json' --include 'tokenizer.json' --include 'tokenizer_config.json' \
  --local-dir /models/official-deepseek-1214

python3 scripts/shard_ds1214_tp4.py --src-dir /models/official-deepseek-1214 \
  --out-root /models/deepseek-1214-tp4 --engram-rank 0
```

Use a new or empty `--out-root` for a full build; the packer will not overwrite
an existing pack.

Deploy `r0`–`r3` to their corresponding ranks. Every rank needs the small Engram
weights and its token map. Only `--engram-rank` needs the two large table shards.
The Engram tables (about 190 GB) are copied and stamped by default; use
`--link-engram-tables` to save disk space on the owner, keep the source snapshot
accessible, and accept an unknown release when serving with those tables.
Keep the `pack-build-*.log` file saved next to the rank directories.

The packer and Engram repair verify the complete contents of the official
1214 files they use against the pinned SHA-256 manifest. A mismatch stops the
operation before it writes stamped weights. Use `--allow-unverified` for
other releases or to deliberately skip verification; new files then carry no
stamp and are served as release unknown. The pack build log records how long
verification took.

Verified weights, rank indexes and Engram token maps carry the original index
SHA-256, Hugging Face commit, rank and TP size. Startup reads the stamps
without hashing tensors and refuses either conflicting stamps or active
weights from the wrong rank. `/health` and the model entry in `/v1/models`
report `weights_checkpoint` with the release, index digest and
`attested_commit` only when all active components agree. Missing stamps
produce a warning and `weights_checkpoint: null`.
An Engram repair that rewrites `config.json` also leaves the release unknown.
On the Engram table owner, the loaded 1214 token mapping must also match the
mapping derived from the official tokenizer, regardless of JSON formatting.

Start all ranks with the same model options and `FUEGO_` settings. Start-up
rejects mismatches, including a setting left unset on one rank but set to its
default on another. Rank-local network/device and model paths, diagnostic-only
switches, and Engram memory settings may differ. Mismatch logs list setting
names without printing values.

To repair an existing pack when only rank 2 has its exact source snapshot, stop
all ranks. Repair rank 2 first so the new owner is ready before the other ranks
drop any old table references. On rank 2, repair its pack, link the tables,
and extract the two transfer files:

```bash
python3 scripts/shard_ds1214_tp4.py --src-dir /models/official-deepseek-1214 \
  --out-root /models/deepseek-1214-tp4 --repair-engram --repair-rank 2 --engram-rank 2 \
  --link-engram-tables --export-engram-small /tmp/deepseek-engram
```

Transfer only `engram-small.safetensors` and `engram_token_map.json` from that
directory to `/tmp/deepseek-engram` on each non-owner. On rank 0, run:

```bash
python3 scripts/shard_ds1214_tp4.py --engram-small-from /tmp/deepseek-engram \
  --out-root /models/deepseek-1214-tp4 --repair-engram --repair-rank 0 --engram-rank 2
```

Repeat on ranks 1 and 3 with their own `--repair-rank` and the same
`--engram-rank 2`. The non-owners need no snapshot. Repair validates the
transferred files before updating the index and does not rewrite any backbone shards.
Single-rank repairs keep any former table files in place. If repair lists old
files, remove them only after all ranks have started with the new owner.

Startup fails if any rank lacks valid Engram data, or if there is not exactly
one table owner. Pass `--no-engram` on **all** ranks to intentionally run without it.

```bash
export FUEGO_TP4_IPS="10.0.0.11,10.0.0.12,10.0.0.13,10.0.0.14"

# Rank 0: on a trusted network only.
./target/release/fuego serve-ds1214 \
  --model-dir /models/deepseek-1214-tp4/r0 \
  --rank 0 --topo switch --max-seq 36864 \
  --http-bind 0.0.0.0:18080
```

Run the same command on ranks 1–3 with their own `--rank` and matching
`r1`, `r2`, or `r3` directory; omit `--http-bind` on those ranks. Once all
ranks are up, check `/health` on rank 0: `engram` should be `true` and
`weights_checkpoint` should name `DeepSeek-V4.1-Flash-1214` and the commit
pinned above. A launch using linked tables or unverified inputs without
release attestation is not a verified 1214 run.

Direct ring is also possible, but the verified 1214 results and the
recommendation are for the switch, not direct ring.

### 4 Sparks (Muse TP4, legacy setup)

This still works, but is not recommended and is no longer retested.

```bash
export FUEGO_TP4_IPS="10.0.0.11,10.0.0.12,10.0.0.13,10.0.0.14"

# Ranks 1..3 (workers):
./target/release/fuego tp4 \
  --rank 1 \
  --model-dir /path/to/muse-glimmer-1.5-nvfp4 \
  --draft-dir /path/to/muse-glimmer-1.5-dflash2 \
  --max-seq 36864

# Rank 0 (coordinator + HTTP API):
./target/release/fuego serve \
  --tp 4 \
  --model-dir /path/to/muse-glimmer-1.5-nvfp4 \
  --draft-dir /path/to/muse-glimmer-1.5-dflash2 \
  --max-seq 36864 \
  --http-bind 0.0.0.0:18080
```

### HTTP API

Both servers listen on `127.0.0.1:8080` by default. If you relied on the
old network-wide default, pass `--http-bind 0.0.0.0:8080` explicitly on the
HTTP-serving rank, and do so only on a trusted network: Fuego has no login or
TLS. The startup line reports the actual loopback URL or the bound port and
network scope without logging a non-loopback address. Run `fuego --help`,
`fuego serve --help`, or `fuego serve-ds1214 --help` to see the available options.

Both servers expose `/health`, `/v1/models`, `/tokenize`, `/v1/completions`, and `/v1/chat/completions`.
DeepSeek’s `/health` includes `prefill_chunk_tokens`, the maximum number of prompt tokens processed per prefill chunk.
DeepSeek’s `/health` and `/v1/models` report `engram: true` when Engram is loaded and `engram: false` when it is off.
The DeepSeek contract harness expects Engram by default; pass `--no-engram` to the harness only when testing an intentionally disabled server.

- `POST /tokenize` takes `prompt` text and optional `add_special_tokens` (default `true`). On DeepSeek this prepends BOS. The response includes `tokens`, `count`, and `max_model_len`.
- `POST /v1/completions` accepts text or a nonempty array of vocabulary token IDs as `prompt`. IDs are used exactly as supplied, with no automatic BOS. Empty text, empty arrays, and invalid numeric IDs (negative, fractional, or outside the vocabulary) return HTTP 400. Arrays with nonnumeric elements are rejected during JSON deserialization with HTTP 422.
- On both generation endpoints, Muse can reuse a matching `cache_salt` across slots; use a distinct, unguessable value per program or person that needs a separate cache. Without a salt, Muse retains the legacy behavior: reuse is limited to requests run alone in slot 0, and a batch clears that history. `fuego serve --share-prefix-cache` enables cross-slot reuse for unsalted Muse requests, letting anyone who can reach the server learn whether another caller sent a matching prefix. Muse `/health` reports `share_prefix_cache`.
- Set `ignore_eos: true` to generate `max_tokens` tokens, count them all in usage, and finish with `length`. Prompt logprob scoring still returns at most one generated token.
- Muse uses the same prefill chunk budget for plain generation, speculative generation, and prompt scoring. `FUEGO_MUSE_PREFILL_CHUNK` defaults to 1024 tokens; the server caps it at 2048 and rounds it down to a multiple of eight after applying the 64-token minimum.
- In chat, set `chat_template_kwargs.thinking` or `chat_template_kwargs.enable_thinking` to `false` to disable thinking. An explicit `reasoning_effort` wins. DeepSeek defaults to thinking off.
- Muse accepts `reasoning_effort` strings `none` (`0`), `low` (`8`), `medium` (`32`, default when omitted), `high` (`256`), and `xhigh` (`512`), or a non-negative integer written as a string, such as `"64"`. Unknown names return HTTP 400. These follow the official Muse chat template and use less thinking than earlier builds (`low` 256 → 8, `medium` 512 → 32, `high` 1024 → 256, and the omitted effort defaults to 32 instead of 256).

Muse `fuego serve --exact-reuse` reuses only whole 1,024-token chunks that were processed on their own, so a greedy request running alone can match a fresh read. A conversation is read again if it has no full matching chunk. Concurrent answers can still differ, and other prefill chunk sizes disable reuse in exact mode. `--exact-reuse` cannot be used with `--saguaro-addr`. Muse `/health` reports the flag as `exact_reuse`.

## Proof and Automated Tests

Every number published on [enfuego.dev](https://enfuego.dev) is tied to a 40-character git revision and SHA-256 checksummed benchmark artifacts under `bench/results/`.

The [results registry](bench/results/v1.json) records separate one-user Thinking
Off (`deep4-switch`) and Thinking On (`deep4-switch-enabled`) runs on the
verified `DeepSeek-V4.1-Flash-1214` pack with Engram enabled. The older 1017
speed runs used an MXFP4 copy of the dense weights; the 1214 pack keeps FP8
attention and shared-expert projections and a BF16 output head.

**[DeepSeek benchmark erratum (2026-12-27)](bench/results/runs/deep4-switch/ERRATUM.md):**
The December 24–25 runs used
[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518)
without Engram. That is also the checkpoint for the historical `deep4-ring`
result, which remains `tuning`; the 1214 model card describes the new switch
result. The original artifacts and their recorded metadata are unchanged.

Before trusting a build or publishing benchmark results, run the automated test suites:

```bash
# 1. Rust unit tests (streaming vs non-streaming parity, reasoning isolation, HTTP 400 overflow)
cargo test -p fuego

# 2. Benchmark registry and schema validator tests
python3 -m unittest bench/results/test_validate.py -v
python3 bench/results/validate.py

# 3. Live HTTP/SSE contract suite against a running Fuego server
python3 bench/test_engine_contract.py --url http://127.0.0.1:18080
```

The live contract suite checks `/health` and `/v1/models` capabilities, thinking-off zero leakage, byte-for-byte SSE vs non-streaming parity, thinking-on channel isolation (including mid-thought truncation), HTTP 400 `context_length_exceeded` rejection on oversized prompts, concurrent `c=4` batched correctness, and multi-turn prefix cache reuse.

## Engine Architecture

- **Blackwell `sm_121a` CUDA kernels (`fuego-kernels`):**
  - Native NVFP4 1x16 GEMV for single-stream decode at the GB10 memory-bandwidth ceiling
  - Native Blackwell BF16 Tensor Core MMA (`m16n8k16`) for speculative verification and sparse MLA attention
  - L2-tiled `FP8xFP8` cuBLASLt prefill and GPU radix top-k sparse indexing
  - Single-pass `uint4` register-cached RMSNorm, fused post-norm + residual + TP reduction, and vectorized SwiGLU
- **Compact long-context KV cache (`fuego-model`):**
  - Muse: hybrid 4096-slot BF16 SWA ring buffer + global NVFP4 1x16 KV cache
  - DeepSeek-V4.1-Flash: compressed MLA + 256-slot sliding-window ring + GPU sparse top-512 indexer across 36K context
- **Zero-NCCL dual-rail 200GbE RoCEv2 (`fuego-rdma`):**
  - Direct `libibverbs` UMA RDMA with dual-rail striping, Switch 1-Hop Direct collectives (`TP = 1, 2, 4`), and zero GPU idle spin on worker ranks
- **Speculative decoding, scheduling, and OpenAI API (`fuego-spec` + `fuego`):**
  - DFlash-2 (Muse) and DSpark (DeepSeek) block-diffusion speculative decoding match autoregressive greedy output for a request running alone. The Spark gate measures concurrent text equality without requiring it and checks answer quality. For single-request greedy decoding, DSpark chooses the length of its linear draft by expected throughput and can extend it by copying a matching suffix. `use_spec=false` accepts no drafts for that request; other requests in the batch keep their drafts.
  - Continuous multi-user batching, multi-turn prefix KV cache reuse, channel-isolated SSE streaming (`reasoning_content` + `completion_tokens_details.reasoning_tokens`), and native tool-call parsing

## Workspace Layout

- `crates/cuda-build`: A shared `nvcc` step for the `build.rs` of crates with CUDA kernels (`fuego-cuda-build`)
- `crates/kernels`: Blackwell `sm_121a` CUDA C++ kernels and C ABI FFI (`fuego-kernels`)
- `crates/rdma`: Zero-NCCL dual-rail 200GbE RoCEv2 transport and Switch collectives (`fuego-rdma`)
- `crates/spec`: UniVer lossless tree verifier and SpecSched scheduler (`fuego-spec`)
- `crates/model`: Safetensors loader, model runners, KV cache, and drafters (`fuego-model`)
- `crates/engine`: `fuego` CLI, multi-rank TP coordinator, and OpenAI HTTP/SSE server (`fuego`)
- `crates/drama3`: Drama 3 speech model, opt-in: a plain `cargo build` compiles nothing of it ([README](crates/drama3/README.md)) (`fuego-drama3`)
- `bench/`: Context sweeps, concurrency sweeps, live HTTP/SSE contract tests, and checksummed `bench/results/`
- `scripts/`: FIRE Score v1 and diagnostic evaluation harnesses
