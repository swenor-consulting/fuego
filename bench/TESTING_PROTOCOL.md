# Fuego Model Testing & Publication Protocol (v1)

This document defines the exact, repeatable procedure for testing every model and hardware configuration in Fuego before publishing results to `bench/results/v1.json` (local DGX Spark setups) or `bench/results/cloud_v1.json` (cloud reference points).

Every published `"ready"` configuration must pass all gates below on a **single committed 40-character engine revision** with zero unverified estimates, zero skipped suites, and zero private metadata.

---

## 1. Test Dimensions & Hardware Matrix

### A. Local DGX Spark Profiles (`bench/results/v1.json`)
Each profile is uniquely keyed by model family, Spark count, and interconnect topology:
- `1 Spark`: `local` (single DGX Spark, no RDMA)
- `2 Sparks`: `switch` (200GbE dual-rail ConnectX-7 per Spark via 400GbE switch fabric) and `ring` (direct 200GbE dual-rail QSFP cable)
- `4 Sparks`: `switch` (200GbE dual-rail ConnectX-7 per Spark via 400GbE switch fabric, 1-hop full mesh) and `ring` (physical 4-node direct QSFP ring)
- `8 Sparks`: reserved (`planned`)

### B. Pre-Flight Environment & Contract Checks (Mandatory Before Every Run)
1. **Clean release binary & unit tests**: Built from a clean git checkout of the exact committed 40-char `engine_revision` (`cargo build --release -p fuego && cargo test -p fuego`, zero WIP diffs mixed in).
2. **Live HTTP/SSE contract gate**: Run `python3 bench/test_engine_contract.py --url <server_url>` against the running engine to verify `/health` and `/v1/models` capabilities, thinking-off zero leakage, byte-for-byte SSE vs non-streaming parity, thinking-on channel isolation (including mid-thought truncation), HTTP 400 `context_length_exceeded` rejection on oversized prompts, concurrent `c=4` batched correctness, and multi-turn prefix cache reuse. The DeepSeek contract needs a server whose prefill chunk is at least 300 tokens and whose context holds one chunk plus 300 tokens and the reserve; the defaults do.
3. **Zero GPU contention**: Verify `0%` GPU utilization and no competing training/inference processes on every participating Spark before starting. If contention occurs mid-run, abort immediately and discard all speed timings from that run.
4. **Production service protection**: Any run that temporarily stops a shared cluster service must wrap execution in bounded windows with `timeout` + `trap cleanup EXIT` and verify HTTP 200 `/health` restoration after completion.
5. **Exact launch provenance**: Record exact `--max-seq` (standard `36864` for Thinking Off 32K sweeps; `49152` or higher when Thinking On 32K follow-ups need room for long thinking plus visible output), `model` ID, `mode` (e.g. `tp1-dflash2`, `tp2-dflash2`, `tp4-dflash2`, `ds1214-tp4-switch-dspark`), explicit top-level `topology`, weights Hugging Face commit SHA (`weights_revision`), and `quantization`.

---

## 2. Standard Test Suite (Every Local Model Release)

Run Stages 1-3 for every solo `"ready"` release (plus Stage 4 for shared-use concurrency results) on the **same `engine_revision`** with deterministic greedy decoding (`temperature = 0.0`, `reasoning_effort = "none"` unless a thinking profile is explicitly being defined as a separate protocol):

### Stage 1: Exactness Parity & Diagnostic Sanity (`scripts/eval_fuego.py`)
- **Exact AR Parity**: `5 / 5` prompts (`--parity-prompts 5 --parity-tokens 64`) comparing speculative decode (`use_spec = true`) against plain autoregressive decode (`use_spec = false`).
  - **Release gate**: `exact_match_ar == true` (`parity_matched == 5`, `parity_total == 5`). Any mismatch keeps the profile in `"tuning"`.
- **Diagnostics**: `GSM8K (40)` and `HumanEval (20)` preserved in `eval.json` alongside FIRE Score v1. Every new `"ready"` run (including Thinking variants) requires committing the Stage 1 `eval_fuego.py` summary artifact (`bench/results/runs/<profile>/stage1.json`, numbers and metadata only, with `reasoning_effort = "none"` and `--engine-revision`) and referencing it in `eval.json` under `stage1: {"artifact": "...", "sha256": "..."}`; Thinking variants of the same setup and `engine_revision` may point to the same committed `stage1.json`.

### Stage 2: Official FIRE Score v1 (`scripts/eval_broad.py --protocol bench/results/quality_v1_5_protocol.json`)
- **Pinned protocol**: `protocol_sha256 = fb5f9e202a1b786993ec1c7efe5acb4b2bf33ea5175d865122de8ddb405e8e82` (the original `quality_v1_protocol.json` and earlier `quality_v1_*` manifests remain pinned only for reproducing historical results)
- **Pinned grader**: `harness_sha256 = 953a8e7458db5abd4b89420e39f6481a84d4e67d05db340c04486728801ccda8`
- **Pinned grader environment**: `/tmp/fire_venv` (`langdetect==1.0.9`, `nltk==3.9.1` with `punkt_tab`, seeded `DetectorFactory.seed = 0`).
- **Four equally weighted pillars (240 questions total, 25% each)**:
  1. **Knowledge**: `MMLU-Pro` (`60` stratified across all 14 categories)
  2. **Reasoning**: `GPQA Diamond` (`60` deterministic hash sample of 198)
  3. **Coding**: `LiveCodeBench v6` (`60`: 30 AtCoder stdin + 30 LeetCode functional; 10 easy / 10 medium / 10 hard each; all public + private tests in isolated resource-limited subprocesses)
  4. **Instruction Following**: `IFEval` (`60` strict prompt accuracy covering all 25 instruction types; empty responses rejected)
- **Rules**:
  - Never reuse responses from a different `engine_revision`.
  - Keep raw per-question responses privately outside git (`/tmp/...`) for cross-TP and cross-build root-cause diffs; never commit raw prompts or answers.
  - Merge Stage 1 diagnostic + parity counts into `bench/results/runs/<profile>/eval.json` with all 4 `task_ids_sha256` digests, `index_v1`, top-level `engine_revision`, and `stage1: {"artifact": "...", "sha256": "..."}` pointing to the committed `stage1.json` from `eval_fuego.py`. Top-level `engine_revision` in `eval.json` and `stage1.json` are operator-recorded provenance statements written when running and assembling the parts rather than server-signed proof (server `/health` revision proof is planned separately).

### Stage 3: Single-User Speed & Long-Context Sweep (`bench/ds1214_head_to_head.py` + `bench/muse_context_sweep.py`)
1. **5-Workload SSE Decode**: `code_python`, `code_rust`, `chat_tech`, `json_struct`, `agentic_edit` (`256`-token output budget for `reasoning_effort = "none"` with exact `256` visible tokens; for Thinking On, an explicit `--max-reasoning-tokens` integer in `1..16384` such as `4096` is required as extra room so the engine budget becomes `output_budget + max_reasoning_tokens`, recorded once as `max_reasoning_tokens` in `speed.json` and forbidden for `"none"`; because of that extra room the visible answer may exceed `256`, requiring `80..16384` visible tokens matching cloud Thinking runs, `finish_reason == "stop"` on every trial so any `"length"`-cut trial fails immediately, and `completion_tokens + reasoning_tokens <= output_budget + max_reasoning_tokens`; FIRE quality runs have no `max_reasoning_tokens` limit), cold prefill (`512`, `1024`, `2048`, `4096`), prefix cache speedup (both turns receive `max_reasoning_tokens` on Thinking On, record visible `completion_tokens` and `finish_reason`, and never substitute stream-end time for TTFT when no visible token arrives), baseline concurrency sanity, and top-level `engine_revision` matching `source.revision`.
2. **1K / 8K / 32K Long-Context Sweep** (embedded as nested `context_sweep.sizes` inside `bench/results/runs/<profile>/speed.json`):
   - Target input lengths: `1024`, `8192`, `32768` (`prompt_tokens` calibrated within `+/- 32` tokens).
   - `3` fresh cold trials (`cached_prefix_tokens` strictly `0` or `68`) + `3` prefix-cached follow-up trials per length (`18` trials total). After long thinking on Muse, a follow-up may exceed the sliding-window ring and have no cached prefix (`cached_prefix_tokens == 0`), and that measured value is published as it is.
   - `256`-token `output_budget` per trial (exact `256` visible output tokens for `reasoning_effort == "none"`; for Thinking On, an explicit `--max-reasoning-tokens` integer in `1..16384` such as `4096` is required as extra room and stored beside `output_budget` in `context_sweep` matching `speed.json` and forbidden for `"none"`, allowing `80..16384` visible output tokens matching cloud Thinking runs, requiring `finish_reason == "stop"` on every trial so any `"length"`-cut trial is rejected, and `completion_tokens + reasoning_tokens <= output_budget + max_reasoning_tokens`), recording unique `prompt_id`, `prompt_tokens`, `cached_prefix_tokens`, `completion_tokens`, `reasoning_tokens` (mandatory on all ready runs; `0` for `reasoning_effort == "none"`), `ttft_ms`, `decode_tps`, `total_ms`, and `finish_reason`.
   - Metadata fields: `model`, `setup`, `topology`, `engine_revision`, `output_budget: 256`, `reasoning_effort`.

### Stage 4: Adaptive Multi-User Concurrency Sweep (`bench/muse_concurrency_sweep.py`, separately required for shared-use results; optional for solo-only `"ready"` releases)
- Output artifact: `bench/results/runs/<profile>/concurrency_sweep.json`, referenced from top-level `v1.json` `"concurrency_sweep"`.
- Target sizes: `1024`, `8192`, `32768` (starting with `8192`).
- **Level 1**: Anchored directly to validated Stage 3 `context_sweep` fresh trials (`{"status": "ok", "source": "context_sweep_anchor"}`), verifying matching `setup`, `model`, `topology`, `reasoning_effort`, `engine_revision`, and tested input sizes.
- **Adaptive search (`1, 2, 4, 8, ...`)**:
  - Minimum doubling sweep is `1, 2, 4, 8` wherever safe (stopping earlier ONLY on confirmed `capacity_exceeded`).
  - Balanced unique fresh prompts per concurrent slot (unique `prompt_id` per pass/recheck, calibrated within `+/- 32` of target length, `cached_prefix_tokens` strictly `0` or `68`, `256` visible output tokens per user).
  - Exactly `3` full repeats (`repeat: 1..3`) per level, starting `wall_ms` cleanly at simultaneous barrier release and recording every slot's individual `ttft_ms`, `decode_tps`, `total_ms` (measured from submission including any queueing), `prompt_tokens`, `cached_prefix_tokens`, `completion_tokens`, and `ok`.
  - Score per repeat = unrounded `1000.0 * sum(completion_tokens) / wall_ms`; level score = unrounded median across the 3 repeats. Maintain a running best across all completed doublings, breaking exact ties strictly toward smaller `c` via `(rate, -c)`.
  - On any dip or tie against the running best, run a fresh 3-repeat confirmation recheck (retain initial 3 repeats in `recheck_initial_repeats`, store final 3 repeats in `repeats`, set `rechecked: true`). At `c = 2` and `c = 4`, ALWAYS continue doubling even after a confirmed dip (no arbitrary noise cutoff). At `c >= 8`, a confirmed dip or tie stops doubling (`stop_reason = "decline"`).
  - Only reproducible explicit server capacity rejections (confirmed across two independent attempts) record `{"status": "capacity_exceeded", "reason": "server_capacity", "confirmed": true}` (zero raw exception strings) and stop doubling early. Any malformed token count, cache violation, missing usage field, or network error aborts the sweep.
  - Once doubling stops, refine midpoints between the best doubling and its nearest tested doubling neighbors on each side (including a rejected/declined upper boundary), then recompute `peak_concurrency` across all `status == "ok"` levels by unrounded `(rate, -c)`.
  - Retain all tested qualifying levels including the decline; omit higher unattempted levels after a hard `capacity_exceeded` or `safety_limit` stop. Interrupted sweeps must resume to completion before publishing.
  - Include top-level `max_concurrent_slots` (for transparent queue disclosure) and per-size `stop_reason` (`"decline" | "capacity_exceeded" | "safety_limit"`), `peak_concurrency`, and `peak_confirmed` (`false` on `safety_limit`).
  - Publish only completed sweeps, never partial levels. Keep controlled serial-vs-batch diagnostics separate from scored sweeps.
- **Speed Scores (0 to 100, higher is better)**:
  - **Solve Speed (headline):** `100 * 10 / (mean_solve_s + 10)`, where `mean_solve_s` is the mean wall-clock solve time in seconds across the 240 FIRE questions.
  - **Token Speed (1 person; local and cloud side-by-side at 1K, 8K, and 32K where available)**:
    - For each fresh trial, compute end-to-end effective visible rate `r = 1000.0 * completion_tokens / total_ms` (measured from request submission to completion, including thinking and wait).
    - Let `R` be the median `r` across the 3 fresh trials.
    - `Token Speed = 100 * R / (R + 50)` (half-credit at `50` effective visible tok/s).
    - Uses the exact same end-to-end formula for both streamed and buffered clients (zero fabricated TTFT or decode rate; streamed-only TTFT, writing rate, and standardized 256-token time appear in the proof drawer).
    - Use Token Speed at 8K in place of Solve Speed while any compared setup lacks complete solve timings.
    - Any setup that lacks an 8K result stays off the 8K headline comparison (and Best Value) and appears only on its measured sizes.
  - **Team Speed Score v2 (shared DGX Spark box)**:
    - Fixed real-world interactive wait targets per input size: `2.0s` at `1024`, `5.0s` at `8192`, `15.0s` at `32768`; writing speed target: `>= 10.0 tok/s` per user.
    - Group sweep evidence must cover at least `c = 1, 2, 4, 8` or confirmed `capacity_exceeded`. Safety-limited sweeps with full `1, 2, 4, 8` coverage are eligible (labeled by their tested range, never claiming a theoretical peak).
    - Let `C` be the largest tested simultaneous group within live slots where every request across all 3 repeats starts within the wait target and writes at `>= 10.0 tok/s`, and let `G` be the median actual aggregate throughput (tok/s) at `C`.
    - `Team Speed Score v2 = 60 * G / (G + 100) + 40 * C / (C + 4)` (half-credit at `100 tok/s` aggregate goodput and `4` simultaneous responsive users).
    - For new sweeps, `stop_rule = "useful_v1.1"` (`stop_reason = "useful_decline"` or `"capacity_exceeded"`) and natural stops (`64..256` visible tokens with `finish_reason == "stop"` below 256) are supported without raw-throughput plateau locks.

---

## 3. Cloud Reference Protocol (`bench/results/cloud_v1.json`)

Cloud frontier reference models are kept strictly separate from local Spark profiles:
- **Zero paid APIs**: Subscription-CLI access only (`access_path: "subscription-cli"`).
- **Pure weights only**: `tools_enabled: false`, `web_search_enabled: false`.
- **Snapshot, effort, and default tracking**: Record UTC `measured_at` (`Z`), `reasoning_effort`, matching per-effort `protocol_sha256`, optional `model_version`, optional unique per-model `is_default: true` (verified as-shipped CLI default only), and optional `context_limit` + `context_source_url`.
- **Quality**: Exact same 240-question FIRE Score v1 protocol for the corresponding effort (`bench/results/quality_v1_protocol*.json`), graded via `scripts/eval_broad.py`, with complete `reasoning_usage` (`requests: 240`, `reported: 240`, `nonzero == 0` required for `none`).
- **Speed (`status: "ready"` vs `status: "tuning"`)**:
  - **`status: "ready"` (plotted on chart)**: Requires pinned `eval.json` plus `bench/results/runs/cloud/<slug>/speed.json` with `output_budget: 256` and `3` distinct fresh trials (unique `prompt_id`) per supported size (`1024`, `8192`, `32768`; Codex CLI uses `8192` and `32768` only due to built-in prompt overhead). Every trial must record `prompt_tokens` within `+/- 32` of target (inclusive of CLI overhead), visible `completion_tokens >= 80`, non-negative integer `reasoning_tokens` (`0` for `none`), `token_source: "provider"`, `total_ms`, and uniform `delivery` per size:
    - `"streamed"` (Anthropic Claude CLI): includes real `ttft_ms` (to first visible text, including thinking) and `decode_tps = 1000 * (completion_tokens - 1) / (total_ms - ttft_ms)`.
    - `"buffered"` (OpenAI Codex CLI): strictly omits `ttft_ms` and `decode_tps` (never fabricated from buffered replay).
  - **`status: "tuning"` (off chart)**: Used for FIRE-only or incomplete runs. Optional `observations.json` remains unscored diagnostic evidence.

---

## 4. Controlled Diagnostics & Active Tuning Rules

1. **Keep active work in `"tuning"`**: Any engine/model under active kernel or scheduler optimization stays `"tuning"` in `v1.json` (never displayed as ready on `enfuego.dev`).
2. **Never regress intelligence**: Every engine optimization must pass GSM8K, HumanEval, and `5/5` exact AR parity before keeping. Revert anything that lowers accuracy or breaks parity.
3. **Controlled A/B diagnostics only**: Never infer causality from mixed prompt sets (e.g., comparing single-prompt `c=1` against multi-prompt `c=4`). Isolate scheduler or kernel effects using identical fixed prompts, matched cache state, matched input/output lengths, and repeated trials.

---

## 5. Pre-Publish Validation & Privacy Checklist

Before every commit to `bench/results/`:
1. Sanitize `speed.json`: replace any LAN IP with `http://127.0.0.1:18080`, strip any generated text previews.
2. Verify privacy audit: zero private RFC1918 LAN IPs, zero personal hostnames, zero credentials, zero raw prompts.
3. Run `python3 bench/results/validate.py` and confirm exit code `0` (verifies all artifact SHA-256 digests, matching revisions, 18/18 context sweep trials, `index_v1`, and readiness gates).
4. Commit only validated `bench/results/` artifacts, push to `origin main`, and let `enfuego.dev` auto-validate and publish.
