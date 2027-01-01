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
3. For any Rust, CUDA, or server change, submit the DGX Spark proof for your exact, clean PR head ([section 4](#4-spark-hardware--sparkmodelbench-ci-gate)). Unless the base gate assigns an isolated-crate proof, measure against the merge base, then run `ci_spark.sh` with the profile you served and paste its **Spark CI Proof** block into the PR description (add `--sparkmodelbench` for kernel, sampling, or serving changes).
4. A pasted proof block is your claim, not independent verification. The maintainer reads the diff and runs their own checks on their Sparks; that run is the gate before merging to `main`.

### 2. Rust Unit Tests & Release Build

With the Linux prerequisites above, the public CI commands check workspace types and test pure Rust logic without CUDA:

```bash
FUEGO_SKIP_CUDA=1 cargo check --locked --workspace
FUEGO_SKIP_CUDA=1 RUSTFLAGS="-C link-arg=-Wl,--unresolved-symbols=ignore-all" \
  cargo test --locked -p fuego -p fuego-model -p fuego-drama3
```

The test linker flag allows unresolved CUDA symbols. These commands do not build or run GPU code, and do not replace Spark proof. Do not use the flag for an engine build or call CUDA from these tests.

On a DGX Spark, leave `FUEGO_SKIP_CUDA` and the test linker flag unset for the CUDA build and tests:

```bash
cargo test -p fuego -p fuego-model -p fuego-drama3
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

The text-model commands below do not apply when the [base gate classifies the PR as isolated](.github/review-policy.md#required-ci). From the candidate repository root, fetch upstream `main` and run its gate from a temporary directory, not from the candidate's copy:

```bash
git fetch https://github.com/swenor-consulting/fuego.git main &&
base=$(git rev-parse FETCH_HEAD) &&
trusted=$(mktemp -d) &&
git --no-replace-objects show "${base}:scripts/ci_gate.py" > "$trusted/ci_gate.py" &&
python3 -I "$trusted/ci_gate.py" scope --base "$base"
```

Read the proof and any instructions it references from that same base. `ci_spark.sh --base "$base"` extracts that same gate for scope, then reuses its decision for the speed check and receipt. For the first installation, maintainers require `muse1`, `muse2` and `deep4-switch` and check those definitions and the trusted legacy gate's requirements by hand; the candidate only supplies definitions for the fixed set. Run the checks on the exact candidate head, or reuse an earlier isolated-crate proof as described below.

Scope uses [the trusted base's Spark tier file](spark-tiers.toml). A crate change requires every ready profile that reaches it through committed Cargo path dependencies (including build, dev and target dependencies on either side), plus its registered proof. Every file in a reached crate is a build input, even its README. The gate's model-only source exceptions require only their named models' profiles. The root manifest, lockfile, global build inputs and manifests in reach on either side require all ready profiles. Unreachable crate manifests do not require text-model proofs because the shipped build uses `-p fuego`, not `--workspace`. Unclassifiable inputs, stale bases and changes to the gate, its fixtures, the tier file or this procedure also require all ready profiles. A complete run credits only its selected profile, even when scope did not require it; other required proofs remain pending.

All profiles use the shipped `fuego` package in `crates/engine`. Adding another server program requires a gate change. Before retiring a ready tier or changing or removing a registered crate-proof binding, land the gate change in an earlier pull request: the trusted base gate refuses the data edit until then. To swap a ready tier, first register a replacement for the same model beside the old setup as an auxiliary profile. `staged, not proven` means the definition is registered, not that the setup runs. Any accompanying behavior change still needs the Spark evidence in the [review policy](.github/review-policy.md#required-ci). In a separate pull request, promote the existing profile without changing its definition or any build inputs, and run both profiles on the exact promotion head against a base that can serve both.

Prose and review tooling outside this procedure and outside reached crates do not require a Spark run. Code loaded by live checks or the scope decision requires all ready profiles; outside reached crates, code used only by the registry checks that also run in GitHub CI, benchmark data, protocols and benchmark tools that scope selects require the primary profile. Mixed changes require the union of their proofs. CI checks the list of literal `../` references under `crates/`; review new entries as possible build inputs outside a crate, and check computed and off-tree paths.

Changing `scripts/shard_ds1214_tp4.py` or `scripts/export_engram_token_map.py` requires the ready DeepSeek profile on a newly made pack, even if the `fuego` binary is unchanged. For packer changes inside Drama 3 or MAGI-2, run that crate's registered proof with the affected inputs made by the changed packer. State in the PR that the affected pack or converted inputs were newly made for the run; the gate cannot verify when or how they were made.

Live and speed runs must match the profile's `/health` values for model, rank count, topology, Saguaro, Engram and checkpoint. A reported value outside the profile is not accepted. The DeepSeek 1214 profile requires the attested checkpoint. The gate checks reported server settings and limits before and after the suites. The gate cannot detect a restart with identical settings; the operator records the running binary's digest for every session. Each parity reply must name the selected setup and an allowed decode path, including every EOS, quality and batch reply. A batch peer may take plain steps, but only a numbered speculative reply can prove draft acceptance at the required width. Speed samples must report the profile's actual decode mode; AR does not prove DSpark. Both speed builds must match the live context limit and support Thinking Off, which regression requests select explicitly; only the head speed sessions must match the live head's complete thinking options and default. Matching `/health` does not attest the executable or draft artifact; maintainers verify the built program separately.

First compare the decode speed of your commit with its merge base. Nothing else may use the GPU, so stop your own server. On 1 Spark this command builds both commits under `target/`, starts their servers in turn and measures them:

```bash
python3 scripts/spark_speed.py run --out /tmp/fuego_speed.json -- \
  --tp 1 --model-dir /path/to/muse --draft-dir /path/to/muse-draft --max-seq 36864
```

On 2 or 4 Sparks, start with one throwaway session on the base binary, then restart the servers separately in the measured order base, head, head, base. Run the matching command on the Spark that serves HTTP after each start. Use a new measurement file:

```bash
python3 scripts/spark_speed.py measure --url http://127.0.0.1:18080 --build warmup --commit "$(git merge-base origin/main HEAD)" --out /tmp/fuego_speed.json
python3 scripts/spark_speed.py measure --url http://127.0.0.1:18080 --build base --commit "$(git merge-base origin/main HEAD)" --out /tmp/fuego_speed.json
python3 scripts/spark_speed.py measure --url http://127.0.0.1:18080 --build head --commit HEAD --out /tmp/fuego_speed.json
```

Then start the server of your commit and run the gate:

```bash
./scripts/ci_spark.sh --url http://127.0.0.1:18080 --profile muse1 --speed-file /tmp/fuego_speed.json
# Or include Enntity/sparkmodelbench Protocol 4 lanes:
./scripts/ci_spark.sh --url http://127.0.0.1:18080 --profile muse1 --speed-file /tmp/fuego_speed.json \
  --sparkmodelbench --smb-dir /path/to/approved/sparkmodelbench --smb-metadata /path/to/metadata.json
```

For SparkModelBench, prepare the approved Protocol 4 runner checkout with its pinned submodules initialized. Before any gate, the script clones the runner and its pinned submodules from local Git objects into temporary checkouts, without network access or changes to your checkout. It runs the temporary copy and records its commit beside the result. Supply a JSON object with `hardware`, `topology`, `model`, `model_revision`, `quantisation`, `kv_cache_dtype`, `serving_engine`, `context_limit`, and `competing_traffic`. Keep the checkout and metadata unchanged during the run. Give `--smb-out` a new path separate from both; existing output is never removed.

If scope cannot rule out a change to the executable and the digests match, verify both builds before rerunning `ci_spark.sh` with `--identical-programs-verified`; the flag is refused for different digests. In the PR’s Spark proof, link the build log showing both revisions and how you checked their digests, alongside the flag’s receipt entry.

The throwaway base session runs three unmeasured passes of all five workloads to warm the hardware. Each new measured server first runs and logs one unmeasured pass of the same workloads to warm that process, then runs two measured passes. Start every pass with the same prefix-cache reset. Neither warm-up enters the comparison. The speed file records local process starts and load averages for diagnosis, not as pass/fail limits. For multiple Sparks, record the same diagnostics on the other ranks. On DGX Spark, NVIDIA's `dgx-dashboard-admin.service` checks for updates hourly at a minute that depends on boot time and can disturb speed measurements by up to 5%. Schedule speed sessions between checks; for a multi-Spark run, use a quiet window shared by every participating Spark. The comparison is inconclusive if either build varies by more than 2% on either metric. It fails if the head loses more than 2% in tokens per second or speculative rounds per second on any workload. It says nothing about prefill or concurrent requests. If only tokens per second falls, the builds accept a different number of draft tokens per round; explain why in the PR.

`--profile` must match the running server (`muse1`, `muse2`, `muse4`, `deep4-switch` or `deep4-ring`). The gate uses the running server's `/health` to choose context lengths: DeepSeek reports attention geometry from the loaded checkpoint; Muse reports its effective prefill chunk and draft-history cutoff. Missing geometry cannot pass the gate. The diff is taken against `origin/main`; pass `--base <ref>` for another base. The script refuses uncommitted files.

Long parity requires two single-request greedy AR runs and one speculative run to return identical text for each prompt. Short single-request controls also check text and stopping with EOS enabled. The receipt records how many matching pairs stopped naturally or reached the token cap, decoded context ranges, and the approximate position of first visible differences. Run the gate on an idle server: it requires overlapping speculative runs and server evidence of draft acceptance while decoding at widths two and four. Text equality between concurrent requests and solo AR is measured, not required.

A separate quality sentinel runs the same 24 fixed, short-answer tasks alone and four at a time, with drafts on in both cases. Twelve tasks have inputs beyond the model's long-context test boundaries. A response must stop naturally before the token cap; its last nonempty line must end with the exact answer digits, either alone or immediately after `= ` or `: `, without leading zeros. Each arm must get at least 22 right, and the four-request arm may get at most one fewer right than the solo arm. The receipt lists misses by task and arm, with the expected answer, reason and up to 80 characters from the final line. A missing response or unproven batch makes the gate incomplete. This is a regression check, not proof of equal quality. A separate comparison with the full 240 questions, alone and together, is planned. The optional SparkModelBench needles lane measures recall without a base comparison; runner success is not a quality pass.

Exit 0 means the checks required for this invocation passed; the pull request still needs every proof listed by scope. Otherwise it prints `INCOMPLETE` with the missing or failed gates, writes them to the receipt and exits 1. It exits 2 when the run cannot start. Skipping a required gate, or `--allow-dirty`, always gives `INCOMPLETE`. So does a speed measurement that proves nothing: other builds than the merge base and your commit, a missing session, a length claim without a full generated count, requests that differ in prompt, generated or visible token count, or cached prefix, or more spread within one build than the limit (measure again on an idle Spark). A DeepSeek proof you cannot produce is listed as pending and does not make a Muse run incomplete.

### Reusing an isolated-crate proof after updating a PR

Before updating the branch, post the clean proven head's SHA and Spark receipt on the PR. Merge `main` into the PR branch rather than rebasing: if the proven commit is no longer in the branch history, its proof cannot carry. Fetch and extract the current gate again as shown above. From the final head, set `proven` to the recorded SHA and run:

```bash
python3 -I "$trusted/ci_gate.py" crate-proof --proven "$proven" --base "$base"
```

A Spark proof from an earlier head of this same PR can carry only if the command returns `VALID`: the final head must still be isolated, contain the proven commit, and match its crate, local dependencies, build inputs and proof requirements. Inputs include `.gitattributes` and `Cargo.toml` files above or inside the counted crates; nested Cargo workspaces or workspace pointers prevent carry. The gate requires regular committed files at both heads and refuses symlinks, submodules, and missing objects without fetching. Include the two head SHAs and the command's full output in the PR with the original Spark proof.

`VALID` alone does not authorize carry. Before approval to merge, the reviewer and maintainer must verify that the proven commit was a published head of this PR and that the Spark receipt recorded on this PR names that commit, the required commands, and the Rust and CUDA versions. They must also verify that other inputs have not changed in ways that affect the proof: Git metadata, packages pinned in `Cargo.lock`, installed Rust, C/C++ and CUDA toolchains, system libraries, and any extra files read by build scripts, such as generated headers. Review and required CI still run on the exact final head. The reviewer also reads the changes between the proven and final heads. Text-model proofs cannot carry over under this rule.

The gate compares the entire committed proof file and files in each counted crate, including its contract documentation. A proof from a commit without those inputs cannot carry. A crate proof made before the tier file was installed cannot carry across installation; rerun it after syncing.

### H3 isolated-crate proof

Follow the [H3 Spark proof requirements](.github/spark-proofs/h3.md).

### Drama 3 isolated-crate proof

Follow the [Drama 3 Spark proof requirements](.github/spark-proofs/drama3.md).

### MAGI-2 isolated-crate proof

Follow the [MAGI-2 Spark proof requirements](.github/spark-proofs/magi2.md).

## Repo Rules & Standards

- **Never commit secrets, credentials, personal hostnames, or private LAN/tailnet IPs.** Keep all configs and examples generic (`10.0.0.11`, `/path/to/model`, `http://127.0.0.1:18080`).
- **Never hand-edit benchmark numbers.** All results in `bench/results/` must come directly from raw runner outputs with matching SHA-256 digests and exact 40-character engine revisions verified by `bench/results/validate.py`.
- **Keep speculative decoding and sampling lossless.** Any optimization that alters the target distribution must be disclosed and tested separately; default paths must pass the long single-request AR parity gate and exact full-vocabulary `top_p` checks.
- **No silent regressions in usability.** Maintain `default_max_tokens = 4096`, HTTP 400 on context overflow, clean reasoning/content separation, and valid OpenAI-compatible JSON schemas.
- **Original Spark-native work.** Build clean first-principles kernels and runtime code; do not copy third-party engine code without compatible licensing and attribution.
