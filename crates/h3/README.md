# H3 block check

Maintainer: [@cswenor](https://github.com/cswenor). This experimental crate is
not part of the server build. It checks one BF16 transformer block or runs a
packed 50-block pass on an exclusive DGX Spark for FL2VA or Singularity.
It does not generate video or audio. The operator must have a licence for the
weights and comply with its territorial restrictions (including the USA, EU,
UK and South Korea). Fuego includes no weights, adapters, model downloads,
inputs or media. See [NOTICE](NOTICE) for code attribution.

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
  to 55,730 rows. It normalizes and rotates Q and K in FP32, rounds them once to
  BF16, and computes FP32 scores. One fused kernel runs online softmax and the
  value product without storing scores or probabilities in global memory.
  The value product uses BF16 exponentials and BF16 values. It accumulates
  each key tile separately, then adds the partials to the running FP32 sum
  so small terms are not repeatedly rounded against that sum. The FP32
  normalizer uses the same rounded exponentials. Both tiled value
  products and the materialized FP32-score witness remain as test references;
  the dense witness stops at 4,096 rows.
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
accounted peak buffer bytes, including the fixture and the separate BF16
projection workspace. There is no score workspace. Projection slabs of up
to 4,096 rows need more scratch, so total peak memory can be higher than
with the former tiled block at long sequence lengths. Admission charges
these buffers before uploading weights; the count excludes OS and CUDA
context overhead. The block checker fills judged attention and block outputs
with NaNs first; neither timed forwards nor the 50-block stack do this.
If timed, the seventh line is median, min and max device milliseconds, run count
and warmup count.
Exit 1 is a parity failure; exit 2 is an input or runtime error (stderr). Keep these
results private; Fuego's testing protocol does not yet cover media benchmarks.

CPU-only: `cargo test --locked -p fuego-h3` checks the local contracts and synthetic
scalar calculations without compiling CUDA. On an exclusive Spark, run the
public comparison without model weights or fixtures:

```sh
cargo test --locked --release -p fuego-h3 --features cuda \
  synthetic_block_matches_scalar_oracle -- --ignored --nocapture
```

The test allocates one model-sized synthetic block at a time and compares both
recipes to the scalar FP64 implementation at 4,161 rows. It checks the entire
block and the 65-row tail separately. Reported time includes synthetic weight
creation and upload.

The attention-only CUDA tests compare fused attention and both tiled references
with the dense witness on identical BF16-exact operands. At 4,097 and 55,730 rows
they check every query, head and output component against an all-key FP64
oracle, with component-relative limits of 0.004 for FP32 and 0.008 for BF16 value
products. The CUDA tests prefill outputs with NaN and check a guard row after
the output for overwrites. The FP64 oracle rejects a fused kernel that drops
the last real key or leaves the last query tile unwritten. The tests also check
that BF16 value products normalize by the same rounded weights they multiply.
A separate 42,837-row witness checks retention of small value products before
the BF16 store, with a relative gain tolerance of 2e-6:

```sh
cargo test --locked --release -p fuego-h3 --features cuda \
  cuda::spark_test::attention_ -- --ignored --nocapture --test-threads=1
```

## Packed 50-block stack

Keep one recipe per root. `stack.json` is version `1` and contains `recipe`,
`mode` (only `"merged"` is accepted), `upstream_repository`, `upstream_revision`,
`adapter_sha256`, `merge_formula: "bf16_delta_then_bf16_add"`, and `blocks`.
`blocks` holds exactly 50 entries in ordinal order, each with integer `block`
and the lowercase `bundle_sha256` of that block's `bundle.json`. `b00/` through
`b49/` use the block-bundle format above. Write `block`, `mode: "merged"`,
`adapter_sha256`, and the same `merge_formula` to each digest-checked
`block.json`. Declare the adapter and formula actually used, not values copied
from an existing index. Before upload, every child must match the stack's
formula, adapter, base repository, and revision. Re-export bundles lacking
these fields; do not retrofit declarations onto old weights. Standalone
block cases can still use ordinal-only `block.json` pinned by the case.

This merged export uses `w = w_base(BF16) + bf16(scale * B A)`, with the sum
in BF16. The loader consumes the effective weights as stored; it neither
merges nor casts them. The original's forced full load instead computes
`bf16(fp32(w_base) + fp32(scale * B A))`. On the tensor measured
(`blocks.0.attn.qkv_proj.weight` of one recipe) the other formula gives
0.094 percent different elements, each by one BF16 step; all 208 adapter
targets differ between the two. Use one export for a comparison and never
mix. Compare engines only on bit-for-bit equal weights; different
loading states can change effective weights and visibly change outputs.
Use stable local files and pin the SHA-256 of the regular `stack.json` file
independently.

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
