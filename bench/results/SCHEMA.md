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

**GPQA source correction.** The frozen `quality_v1_*_protocol*.json` manifests name `fingertap/GPQA-Diamond` in `dataset`, `dataset_url`, and `dataset_revision`. The actual source was [`hendrydong/gpqa_diamond_mc` at `284143babc24a94fbac45d143333b2307e64ff80`](https://huggingface.co/datasets/hendrydong/gpqa_diamond_mc/tree/284143babc24a94fbac45d143333b2307e64ff80): the same question stems, options, and correct answers, with a different option order and prompt layout. The 60-row file was reproduced byte for byte: sort the 198 source rows by ascending SHA-256 of `fuego-quality-v1:` followed by the 64-character lowercase SHA-256 of the UTF-8 `problem` text, take the first 60, and write `solution`, `problem`, and `domain` in that order using Python's default `json.dumps` with a newline after every row. The file SHA-256 is `0fdf5c9ccd2283778103f96783354e731721be5466103d5e302daa11eb0c9d2b`. This corrects attribution only; the inputs, scores, and frozen manifest bytes are unchanged. The next protocol version will name the correct source and verify the full digest of each question file.

`exact_match_ar` (boolean) records verified token-for-token greedy parity against standard autoregressive decoding and is kept distinct from task quality scores. Optional `reference_scores` record published upstream model-card numbers for the same suites.

## References

Top-level `references` maps each model key (`muse`, `deep`) to:

- `model_card`: Official upstream Hugging Face or release page (`label`, `url`), plus optional `drafter_card` when a separate draft checkpoint is required.
- `harness`: Exact repository paths to the speed and quality harnesses (`speed`, `quality`).
