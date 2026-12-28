# H3 block check

Maintainer: [@cswenor](https://github.com/cswenor). This experimental crate is
not part of the server build. It runs one BF16 transformer block on an exclusive
DGX Spark, for FL2VA or Singularity. It does not generate video or audio. The
operator must have a licence for the weights and comply with its territorial
restrictions (including the USA, EU, UK and South Korea). Fuego includes no weights,
adapters, model downloads, inputs or media. See [NOTICE](NOTICE) for code attribution.

## Run on a Spark

With CUDA 13.0 and local, licensed adapter-applied weights:

```sh
cargo run --locked --release -p fuego-h3 --features cuda --bin h3-block-check -- \
  CASE CASE-SHA256 BUNDLE FIXTURE FP32 BF16 BUDGET-MiB RUNS
```

- `CASE` is a JSON object with `recipe` (`fl2va` or `singularity`), `block`
  (0–49), `source_revision` (full upstream commit matching the bundle),
  `row_runs`, and full lowercase SHA-256 fields `bundle_sha256` (the
  `bundle.json` file), `fixture_sha256`, `fp32_sha256`, and `bf16_sha256`
  (the three complete safetensors files). Independently identify the intended
  block by its tensor names in the original checkpoint and adapter, verify
  the exports against those sources, then record the file digests. Do not
  produce this record from the exporter's labels. Pass the digest of that
  trusted record as `CASE-SHA256`. Keep the local files stable while loading.
- `BUNDLE` follows the [local bundle contract](../../DESIGN.md#local-bundle-format-and-admission):
  identity recipe `h3`, variant equal to `RECIPE`, a digest-checked `block.json` marked
  as configuration containing `{"block":0}` for block 0, and the ten indexed
  tensors below. Weights already include the desired adapter strength. The loader
  retains an open descriptor per component during load so it copies the checked
  file. If it hits the process descriptor limit (`EMFILE`), combine small components
  and rebuild the index, or raise the process's open-file limit.

| Local tensor name | Shape | Dtype |
|---|---|---|
| `norm1.weight`, `norm2.weight` | `[5376]` each | BF16 |
| `attn.qkv_proj.weight` | `[21504,5376]`, Q then K then V | BF16 |
| `attn.norm_q.weight`, `attn.norm_k.weight` | `[128]` each | BF16 |
| `attn.out_proj.weight` | `[5376,7168]` | BF16 |
| `mlp.fc1.weight` | `[28672,5376]`, gate then value | BF16 |
| `mlp.fc2.weight` | `[5376,14336]` | BF16 |
| `adaln_proj.linear.weight` | `[96768,8]` for FL2VA; `[96768,2688]` for Singularity | F16 / BF16 |
| `adaln_proj.linear.bias` | `[96768]` | F16 / BF16 |

- `FIXTURE` is local safetensors containing `bBLOCK.in` (BF16 `[rows,5376]`),
  `positions` (BF16 `[1,rows,1,48,2,2]`, `[cos,-sin;sin,cos]`), `time` (F32 `[1]`),
  `levels` (F32 `[2]`), and `modulation` (FL2VA F32 `[2,8]` after activation;
  Singularity BF16 `[2,2688]` before SiLU). This is a packed input after conditioning.
  The block consumes the supplied modulation coordinates rather than recomputing
  them from time and levels. The Singularity capture supplies BF16 at the block
  boundary before SiLU; Diffusers applies SiLU to its FP32 embedding and rounds
  afterwards. Embedding generation and that rounding choice are not part of this check.
  Attention processes every pair of rows in one unmasked, noncausal document, up
  to 55,730 rows. It normalizes Q and K in FP32 and rounds to BF16, then rotates
  in FP32 and rounds the rotated channels back to BF16. Scores are computed in
  FP32. The value product uses BF16 exponentials and
  BF16 values with FP32 sums; online softmax tracks an FP32 normalizer over
  the same rounded exponentials. The FP32 value-product comparison and the
  materialized FP32-score witness are test-only; the latter stops at 4,096 rows.
- `FP32` and `BF16` are separate local safetensors files, each containing `bBLOCK.out`
  with the matching shape, from the same input and effective weights. Use an
  independent no-TF32 FP32 reference and the original's BF16 SDPA path, not an INT8 output.
  Each of the three safetensors headers is limited to 8 KiB; the initial host
  admission includes 256 KiB for header parsing, the case record and hashing.
- Case field `row_runs` is a comma-separated list of `count:tag`. The tag is `level*3+kind`
  (video 0, text 1, audio 2); all rows must be covered exactly once in packed order.
- `BUDGET-MiB` is the available operator budget after OS and CUDA driver headroom.
  `RUNS` is 5–1,000. The command only records times at 384, 42,837, or 55,730
  rows after the parity gate passes. The numbers are isolated block measurements, not step
  or video speed.

Stdout starts with the verified case SHA-256. The next four lines are relative L2, largest absolute error
and cosine for Fuego output, original BF16 output, Fuego update and original BF16
update, each against FP32. An update is output minus the supplied input. If the
original BF16 passes the output gate (relative L2 at most 1.5%, cosine at least
0.9998 and largest error at most 5% of the FP32 peak), Fuego must pass the same
gate. Otherwise, Fuego may have at most 1.25× the original relative L2 and
1.5625× its cosine distance (`1 - cosine`); the 5% peak bound is unchanged.
Update relative L2 must always be at most 1.25× the original. The reference
bundle is rejected for nonfinite values, original BF16 output relative L2 or
peak-relative largest error above 5%, or original BF16 update relative L2
above 10%. The sixth line is the parity verdict (`1` pass or `0` fail) and
accounted peak buffer bytes, including fixture buffers, the 12 MiB FP32 score
GEMM workspace and the separate BF16 projection workspace. Admission charges
both workspaces before uploading weights; the count excludes OS and CUDA
context overhead. If timed, the seventh line is median, min and max device
milliseconds, run count and warmup count.
Exit 1 is a parity failure; exit 2 is an input or runtime error (stderr). Keep these
results private; Fuego's testing protocol does not yet cover media benchmarks.

CPU-only: `cargo test --locked -p fuego-h3` checks the local contracts and synthetic
scalar calculations without compiling CUDA. On an exclusive Spark, run the
public comparison without model weights or fixtures:

```sh
cargo test --locked --release -p fuego-h3 --features cuda \
  synthetic_block_matches_scalar_oracle -- --ignored --nocapture
```

The test allocates one model-sized synthetic block at a time, compares both
recipes to the scalar FP64 implementation at 529 rows, and prints elapsed time
for each recipe including synthetic weight creation and upload.

The attention-only CUDA tests compare both tiled value products with the dense
witness on identical BF16-exact operands. They also check selected queries
against every key at 4,097 and 55,730 rows, and verify that the BF16 path
normalizes the same weights that enter the value product:

```sh
cargo test --locked --release -p fuego-h3 --features cuda \
  cuda::spark_test::attention_ -- --ignored --nocapture --test-threads=1
```

## Packed 50-block stack

Keep one recipe per root. `stack.json` is version `1` and contains `recipe`,
`mode` (only `"merged"` is accepted), `upstream_repository`, `upstream_revision`,
`adapter_sha256`, and `blocks`. `blocks` holds exactly 50 entries in ordinal
order, each with integer `block` and the lowercase `bundle_sha256` of that
block's `bundle.json`. `b00/` through `b49/` use the standalone block-bundle
format above, with the corresponding ordinal in `block.json`. Export the same
effective weights as the original (add the adapter, round once); loading
never merges or casts weights. Use stable local files and pin the SHA-256 of
the regular `stack.json` file independently.

```sh
cargo run --locked --release -p fuego-h3 --bin h3-stack-check -- \
  verify STACK_ROOT STACK_SHA256
```

This CPU command preflights every block, then checks every component digest
without storing weight payloads. It prints the stack digest and the accounted
resident bytes. A missing, wrong, corrupted or misordered block is an error.

```sh
cargo run --locked --release -p fuego-h3 --features cuda --bin h3-stack-check -- \
  run STACK_ROOT STACK_SHA256 FIXTURE FIXTURE_SHA256 ROW_RUNS \
  BUDGET-MiB NEW_OUTPUT_DIR none
```

The packed fixture uses `b0.in`, `positions`, `modulation`, `time`, and `levels`
as above; `ROW_RUNS` supplies the exact packed row tags. This command admits
the complete resident stack and workspace before upload, then runs blocks
0–49 once with alternating BF16 states. It writes the final state to
`b49.bf16` in the new output directory (little-endian BF16 `[rows,5376]`,
no header), and reports its SHA-256 and accounted memory peak. Replace `none`
with `digest` to report checkpoints from blocks 0, 25 and 49, or `files` to
also save those states. Runs with checkpoints do not report timing. The
`none` timing is one packed pass without file transfer, not a sampled film
or an independent parity result.

## Latent step layout

`layout::Layout` builds packed row ranges and FP64 `(t, h, w)` positions
for text, prepared keyframes or ordered references, target stereo audio,
and target video. Text tokens can have visual modulation tags without
moving out of the text segment. `Layout::routing` sorts the active times
and selects modulation rows by time and modality; `Layout::rope_pairs`
emits axis-major BF16 rotary pairs. `time_embedding::TimeWeights` emits
interpolated FP32 FL2VA coordinates or BF16 Singularity embeddings for
those active times. They support prepared reference inputs without a noise
draw or denoise mask. The packed block and stack APIs accept 1–4 active
levels; their existing fixture commands still read the two-level format.

### Front/back weight export

The latent step root extends the packed stack with `ends/` and an
independently pinned `step.json` (`version: 1`, `stack_sha256`,
`ends_sha256`). The digests bind the exact `stack.json` and
`ends/bundle.json` bytes. `ends` uses the indexed bundle format and matches
the stack's variant and upstream identity. Its hashed `ends.json` records
`mode: "merged"` and the same `adapter_sha256`. Export the eight effective
BF16 text-refiner matrices with the adapter already merged, not side
adapter tensors. `h3-stack-check verify-step STEP_ROOT STEP_SHA256`
preflights the joined inventory and hashes every component without CUDA.

`latent_rows` packs FP32 video and audio into their projection rows and
reverses that mapping for the raw velocities. Video requires even latent
height and width; audio places all left-side rows before the right side.

`cuda::Denoiser` uses those rows to implement `sampler::Step`. It reuses the
prepared text and reference latents and runs all 50 blocks. The heads produce
raw FP32 `x0 - noise`; at model exit, the velocity rounds once to BF16 and
returns in original latent order as FP32 with its sign unchanged.

`h3-latent-check STEP_ROOT CASE_JSON CASE_SHA256 CALIBRATION_JSON ORIGINAL_BF16 ATTENTION_CONTROL FP32 BUDGET_MIB`
checks one held-out step. The maintainer independently pins the case JSON:
`recipe` (`fl2va` or `singularity`), `step_sha256` (for `step.json`), `seed`,
`video_sigma`, `audio_sigma`, `bf16_sha256`, `attention_sha256`,
`fp32_sha256`, and `calibration_sha256`. Keep the records and captures
private and unmodified. The recipe and video sigma identify the supported
geometry and phase, not a velocity threshold.

Capture stock BF16 A, alternate exact BF16 attention B and stock A again
in one process on the same input. A and B files carry identical target
latents, BF16 text, text tags, FP64 positions, BF16 rotary matrices and
`input.sigmas` (F32 `[2]`, video then audio). Supply **prepared** FP32
conditioning as `input.prepared_cond_video_0` and `_1` for FL2VA or
`input.prepared_ref_img_0` through `_2` for Singularity, not the
pre-augmentation references. A and the FP32 witness carry `proof.t_emb`,
`state.b0.in`, `state.b0.out` and `state.b25.out`. All three captures
carry raw packed FP32 `output.video_vel` and `output.audio_vel`.
`ATTENTION_CONTROL` also carries the repeated A velocities as
`repeat_a.video_vel` and `repeat_a.audio_vel`; they must match A byte for byte.

Before opening the holdout, pin the calibration JSON with `recipe`,
`step_sha256`, `video_sigma`, `holdout_seed`, and two `samples`, each with
a different calibration `seed` and stock A-to-B relative L2 `video` and
`audio` distances. For each stream, a held-out control whose relative L2 `s`
exceeds twice the larger calibration distance is inconclusive. Use A as
the denominator for both comparisons. The candidate must be within
`1.25*s` of A for each stream; this limit uses the held-out control, not
the ceiling. The FP32 block check is independent. The checker prints
scalar results only and does not gate free-running films.

### Exact film exchange

`h3-film STEP_ROOT STEP_SHA256 INPUT SHA256 OUTPUT BUDGET_MIB TEXT_KINDS
KEYFRAME_PIXELS` runs the pinned four- or eight-pass sampler and writes a
new private safetensors file. It does not decode media. The input tensors
are FP32: `video_noise [1,24,T,H,W]`, `audio_noise [1,32,2,Ta]`,
`text_embedding [1,L,5120]`, and `sigmas [passes+1]` on the exact video
schedule. Optional prepared references use `optional_cond_video_i
[1,24,Tr,Hr,Wr]` and `optional_cond_audio_i [1,32,2,Tra]`, indexed
consecutively from zero. Singularity groups video and audio with the same
index. FL2VA accepts only single-frame video references at target spatial
size and requires one comma-separated pixel frame index per reference,
within the target latent timeline.
Use `-` for no keyframe indices and `text` for all-text embeddings, or
supply one `T` (text) or `V` (visual) per token in order.

The output contains FP32 `video_latent` and `audio_latent` with the shapes
and axis order of the input noise. A failed sample does not publish an
output. An existing output is never replaced.

## Sampler

`fuego_h3::sampler` is CPU-only. It accepts the exact four- or eight-pass
video sigma grid (shift 12), derives the audio grid (shift 3) from the
rounded FP32 video sigmas, and calls a supplied `Step` once per pass.
The model receives both noise levels and returns `clean − noise` velocities
in the order of its input.
The sampler implements the four-/eight-pass H3 turbo recipe: Euler first,
a second-order exponential history update thereafter, and direct assignment
of the denoised estimate at terminal zero. Audio state advances on the video
grid in rescaled coordinates and is returned in its original coordinates.
This is not the Diffusers Euler sampler. The CPU tests check both trajectories
against independently calculated inputs and velocities. The library does not
provide a denoiser, encoder, decoder or film-file command.

Run `h3-sampler-check TRACE SHA256 4|8 VIDEO_ELEMENTS AUDIO_ELEMENTS` to
replay an operator capture on CPU. Keep the safetensors file private. The
F32 `schedule` tensor is `[passes+1, 2]` (video then audio sigma, with
terminal zeros). For each zero-based pass `i` and stream `video` or `audio`,
the F32 `step.{i}.{stream}.{before,velocity_raw,velocity,after}` vectors are
flattened in original latent order:

- `before`: model input before its BF16 cast.
- `velocity_raw`: raw FP32 `clean − noise` from the heads, unpacked.
- `velocity`: `clean − noise` actually consumed by the sampler: round
  `velocity_raw` to BF16 at model exit and widen to FP32 without a sign flip.
- `after`: post-update state in next-call coordinates, or returned latents
  at terminal zero.

The checker verifies and replays one bounded in-memory snapshot of the file.
Each tensor must occupy its own data range. The checker verifies the exit
rounding, feeds `velocity` into the production sampler, and checks both
states at every pass, including the final output. It requires bit-exact
video and audio sigmas for both schedules, including terminal zeros.
The latent check uses `1e-5 + 2e-5 * |expected|`.
It reports the worst fraction of that tolerance, not latent contents.
