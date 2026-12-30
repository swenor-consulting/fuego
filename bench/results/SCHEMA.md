# Fuego Official Benchmark and Quality Standard (v1)

Every model recipe published on `enfuego.dev` is generated automatically from `bench/results/v1.json` in this repository. No benchmark number or readiness badge is hand-edited into the website.

## Directory Layout

- `bench/results/v1.json`: Canonical machine-readable registry pulled by `fuego-site/tools/benchmarks.py --pull <SHA>`.
- `bench/results/SCHEMA.md`: This specification.
- `bench/results/validate.py`: Strict validator run before committing any benchmark update.
- `bench/results/runs/<profile>/`: Sanitized, immutable raw run outputs (`speed.json`, `eval.json`) whose exact byte SHA-256 is recorded in `v1.json`.

## Sanitization Rule

Raw artifacts committed under `bench/results/runs/` must never contain private LAN IPs, personal hostnames, credentials, or prompt/output text previews. Only sanitized numeric timings, token counts, modes, and evaluation scores are stored.

## Publishing Gate (`status`)

Each profile (`muse1`, `muse2`, `muse4`, `deep4-switch`, `deep4-ring`) carries a top-level status:

- `ready`: Verified speed run AND verified quality evaluation (`exact_match_ar` plus at least one standard suite from the six standard quality suites) AND complete model card and harness references, with every artifact SHA-256 verified against the committed file.
- `tuning`: Active optimization or incomplete evidence (for example, speed is verified while quality evals are pending, or a topology is still being tuned).
- `planned`: No published recipe yet.

## Standard Quality Suites

Quality records use exact `[passed, total]` integer pairs across the six standard suites:

- `gsm8k`: Grade-school math reasoning (GSM8K)
- `humaneval`: Python code synthesis (HumanEval)
- `mmlu_pro`: Multi-domain reasoning (MMLU-Pro)
- `ifeval`: Instruction following (IFEval)
- `gpqa`: Graduate-level science reasoning (GPQA Diamond)
- `livecodebench`: Competitive coding (LiveCodeBench)

**GPQA source correction.** Manifests through v1.5 named `fingertap/GPQA-Diamond`, which has the same question stems, options, and correct answers but a different option order and prompt layout. v1.6 names the actual source, `hendrydong/gpqa_diamond_mc`. The questions, scores, and frozen manifest bytes are unchanged.

### Stage 2 question files

v1.6 pins the exact bytes of all four existing JSONL files under each suite's `question_file_sha256`. The selection key in the reproduced recipes is ascending SHA-256 of the UTF-8 string `fuego-quality-v1:` followed by the identifier. Write one JSON object per line, including a final LF.

| File | Pinned source and split | Selection, order and writing |
| --- | --- | --- |
| `gpqa_v1_60.jsonl` | [`hendrydong/gpqa_diamond_mc@284143b`](https://huggingface.co/datasets/hendrydong/gpqa_diamond_mc/tree/284143babc24a94fbac45d143333b2307e64ff80), `test` | Identifier: the 64 lowercase hex characters of SHA-256 of the UTF-8 `problem`. First 60 of 198 by selection key; write `solution`, `problem`, `domain` in that order with Python's default `json.dumps`. Reproduced byte for byte. |
| `mmlu_pro_v1_60.jsonl` | [`TIGER-Lab/MMLU-Pro@b189ec7`](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be), `test-00000-of-00001.parquet` | Identifier: `question_id`. In order: math (5), physics (5), chemistry (5), law (5), engineering (4), other (4), economics (4), health (4), psychology (4), business (4), biology (4), philosophy (4), computer science (4), history (4). Take the first listed count in each category by selection key. Read rows with PyArrow `to_pylist()`; retain all source fields in source order and write with Python's default `json.dumps`. Reproduced byte for byte. |
| `ifeval_v1_60.jsonl` | [`google/IFEval@966cd89`](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84), `train` | Identifier: `key`. First 60 of 541 by selection key; retain upstream fields and field order, using Python's default `json.dumps`. Reproduced byte for byte. |
| `livecodebench_v1_60.jsonl` | [`livecodebench/code_generation_lite@0fe84c3`](https://huggingface.co/datasets/livecodebench/code_generation_lite/tree/0fe84c3912ea0c4d4a78037083943e8f0c4dd505), `test6` | Identifier: `question_id`. AtCoder then LeetCode; within each platform, easy then medium then hard. First 10 per group by selection key; retain upstream fields and field order, using Python's default `json.dumps`. Reproduced byte for byte. |

`exact_match_ar` (boolean) records verified token-for-token greedy parity against standard autoregressive decoding and is kept distinct from task quality scores. Optional `reference_scores` record published upstream model-card numbers for the same suites.

## Local Stage 3 speed, protocol v1.1

Thinking Off retains the greedy format and existing checks. This includes the historical `deep4-ring` artifact, which has no effort field. Cloud and Stage 4 artifacts do not use this version.

A new local sampled `speed.json` and its embedded `context_sweep` each carry integer `speed_protocol_version: 3` and `decoding: {"temperature": 1.0, "top_p": 0.95}` (validated against the pinned quality manifest for the effort). The three published version 2 speed files remain valid at their pinned digests. Version 3 requires the cold workloads, prefill, first prefix turn (`prefix_cache.turn1_cached_tokens`) and fresh context to report zero cached tokens, or exactly 68 on Muse. Each stage also records its own `avoid` (comma-separated recurring UTC `MM:SS-MM:SS` dashboard windows, including windows that wrap), integer `longest_unit_s`, and finite non-negative `held_seconds` (clock waiting outside measured units, zero if there was none). Thinking Off has none of these clock fields. Keep all existing fields and add:

| Object | Sampled evidence |
| --- | --- |
| `workloads.<name>` | `seed`, `generated_tokens`, `cut` |
| `prefill.<size>` | `seed`, `generated_tokens`, `cut`, `reasoning_tokens`, `total_ms`, `decode_tps` |
| `prefix_cache` | `turn1_` and `turn2_` versions of `seed`, `generated_tokens`, `cut`, `total_ms`, `decode_tps` |
| `concurrency.<users>.trials[]` | Ordered by zero-based slot. Each row has `seed`, `generated_tokens`, `cut`, `prompt_tokens`, `completion_tokens`, `reasoning_tokens`, `finish_reason`, `ttft_ms`, `total_ms`, `decode_tps`, and in v3, `cached_prefix_tokens` (zero or exactly 68 on Muse, below `prompt_tokens`). |
| `context_sweep.sizes.<size>.{fresh,followup}[]` | `seed`, `generated_tokens`, `cut` on each existing trial record. Each arm has three trials in repeat order. |

Only v3 requires a `cache_salt_check` on both `speed.json` and its embedded `context_sweep`: each reports exactly three `rounds` of integer `prompt_tokens`, `first`, `same_salt` and `different_salt`, with `first` and `different_salt` zero and `68 < same_salt < prompt_tokens`. The receipt records the early check for a server that ignores salts; it does not prove exclusive access or replace the recorded cache count required for every cold workload, prefill, first prefix turn, fresh context or concurrency request.

Every sampled trial has integer Unix UTC millisecond `start_utc_ms` and `end_utc_ms` (prefix adds the corresponding `turn1_` or `turn2_` prefix). The validator requires an ordered interval at most `longest_unit_s` long, with no contact, including at the boundary, between the interval expanded by five seconds at each end and any window in that stage's `avoid`. A producer that detects a violation preserves a partial diagnostic with a `void` object (reason, offending seed and UTC stamps, and all attempted counted intervals keyed by seed) and exits 3; that file is never accepted as public evidence.

`generated_tokens` is the server's `timings.completion_tokens` (includes reasoning), not the displayed answer length. The validator reconciles it with usage and checks it against the request budget. `cut` is true exactly when the finish reason is `length` or the server count reached the budget. The raw finish reason is not changed. Fields that can be unavailable remain present with JSON `null`. No request or response text, credentials, or operator logs belong in `speed.json`.

**CHANGED 2026-12-30 (TASK-96):** A sampled 256-token workload or context trial with `finish_reason: "stop"`, `cut: false` and fewer than 80 visible `completion_tokens` is a short answer. The rule changed after the DeepSeek 1214 stage aborted on a short natural answer at 8K fresh seed `1102`. Preserve the raw row and reached timings. `speed.json.short_answer_count` counts only its five workloads; `context_sweep.short_answer_count` counts its 18 trials across both arms and all sizes. Each count must be an exact integer matching the evidence; omission is equivalent to zero and fails validation if any trial ended short. Do not copy one stage's count to the other or add counts to Thinking Off artifacts.

The registry keeps its existing keys. Copy workload rates to `decode`, prefill tokens and rates to `prefill`, per-level `agg_tps` and `avg_ttft_ms` to `concurrency`, and `turn2_ttft_ms` and `speedup_x` to `prefix_ms` and `prefix_gain` respectively, preserving nulls. The version and decoding metadata are read from the referenced artifact, not invented from registry averages.

### Stage 3 site renderer contract

- Label unversioned local Thinking Off results **“Greedy (Thinking Off)”** and sampled results **“Sampled (temperature 1.0, top-p 0.95; fixed seeds)”**, interpolating values from `decoding`. A preserved historical greedy Thinking On measurement, if mentioned in prose, is **“Greedy (legacy Stage 3)”**, never displayed as a sampled result. Do not mix the two methods without labels. Do not relabel cloud references.
- Per size and arm, show all three measured rows beside the median: seed, first visible token latency (including thinking), writing rate, elapsed time, visible and reasoning token counts. Mark **“Cut — token limit”** or **“Short answer — fewer than 80 visible tokens”** as applicable, and show separate cut and short-answer counts for the arm. A null first-token or writing value is **“Not reached”**; keep observed partial timings in the marked evidence row only.
- Use the existing end-to-end visible rate formula on complete trials. For each per-arm median, rank every cut and short answer after every complete trial regardless of partial timing (higher rates and lower times are better). One cut or short answer yields the worse of the two complete values, not their average. At two or more combined show **“Not measurable — fewer than two trials completed”**. No score, estimate, or Best Value entry for an unmeasurable fresh 8K arm; other fresh sizes still show if measurable. An unmeasurable follow-up arm does not suppress the fresh score. If displaying a derived standardized time, only compute it from a completed trial with the requisite measured inputs.
- Show all five workloads, but no five-workload mean if any was cut or short (`avg_decode_tps: null`). Show the short-answer count separately from cuts. Preserve cold prefill throughput. Do not display a prefix speedup when either turn was cut (`speedup_x: null`). Baseline 3a concurrency sanity is diagnostic: show observed aggregate throughput, not a standardized score, and report missing timing if any slot lacked that metric.
- Muse low/medium replacement disclosure (fill both means from the original accepted artifacts at publication): “We first measured Muse low and medium with greedy decoding. We changed the protocol after DeepSeek 1214 kept thinking until the token limit under greedy decoding, before repeating Muse's speed tests. The original greedy five-workload means were [low] and [medium] tok/s, respectively. We repeated only the speed stages on the same engine; the quality measurements are unchanged.”

## References

Top-level `references` maps each model key (`muse`, `deep`) to the common reference. Prefer `references.deep4-ring` for the historical ring profile: it measured the 1017 checkpoint, not the current 1214 checkpoint. Each reference has:

- `model_card`: Official upstream Hugging Face or release page (`label`, `url`), plus optional `drafter_card` when a separate draft checkpoint is required.
- `harness`: Exact repository paths to the speed and quality harnesses (`speed`, `quality`).
