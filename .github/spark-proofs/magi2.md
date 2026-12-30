# MAGI-2 Spark proof

Use exclusive DGX Sparks with CUDA enabled and a clean, exact PR revision. Build the locked CUDA checker:

```sh
cargo build --locked --release -p fuego-magi2 --features cuda --bin fuego-magi2
```

Follow the [checker guide](../../crates/magi2/README.md#check-a-captured-block). The operator pins the capture, pack, and stage-reference digests before execution. Outside contributors can run the public CPU tests and request the private case run in the PR. Keep raw captures, weights, topology, prompts and tensor dumps private.

## Block and fixed-input L02 stage proof

Use the maintainers' pinned set of cases, named by digest before the run. For each input, use the matching cases for L00 and L02 and the same L02 case file in the third command:

```sh
fuego-magi2 check-block "$L00_CASE" "$L00_SHA" --attn exact --experts exact --json
fuego-magi2 check-block "$L02_CASE" "$L02_SHA" --attn exact --experts exact --json
fuego-magi2 check-stage "$L02_CASE" "$L02_SHA" "$L02_STAGE" "$L02_STAGE_SHA"
```

All three must exit 0 for every case in the pinned set. A partial set of comparisons, an approximate mode, CPU tests or source review cannot replace the proof. Require a new held-out set only when the rule itself or its numerical bounds change. Do not select or substitute cases after candidate results are read.

1. Block: on L00 float taps and L02 through `tap.mlp.split`, FP32-relative L2 must be at most `1.10 ×` the larger A or MATH error on the same input and tap. The committed original-only `stage-broad-guard.json` bounds visible maxima and visible L02 taps after `tap.mlp.split`; it is a guard, not an accuracy claim. The per-group router-ID mismatch maximum cannot fail by construction (the bound is 1, the largest possible mismatch), so it is diagnostic only. Report fused taps that cannot be observed separately.
2. Router: observe the candidate router once on A's split. Keep the existing FP64 score and weight intervals, require overlap for cutoff changes against A, and report the reference blind share. A's sigmoids are not captured, so judge A's weights by the intervals only. The empirical intervals are not worst-case bounds.
3. Experts: on A's split, IDs and weights, require whole relative L2 and row q95 at most `1.10 ×` A's corresponding FP32 error, and largest row and row/head errors at most `1.5 ×` A's corresponding maxima. Floor the denominator at 1% of the median reference norm separately for rows and row/heads; report counts and q95/q99.9. For each (head, expert) with at least eight selected rows, require pooled head-output error at most `1.25 ×` A on the same rows. Report smaller cohorts without using them to decide. These checks do not prove a specific rounding sequence, sensitivity to rarely selected experts, or accuracy of the merge in isolation.

- **A's split → native sigmoid:** compare every entry with independent FP64 rounded to F32, within `radius / 25`.
- **Native sigmoid + device bias → biased score:** require exact numeric FP32 equality at every row, head and expert, including subnormals. The crate's NVCC invocation does not enable fast math or flush-to-zero; an addition has no product to contract. Report `router.score_consistency_faults` first, and require zero.
- **Biased scores → IDs:** recompute the ordered top eight, breaking ties by lower expert index, and require exact ID and slot agreement.
- **Sigmoids at those IDs → weights:** recompute each normalized weight in FP64 with one shared floored sum. The existing relative allowance, `8 × f32::EPSILON`, covers the seven effective FP32 additions, correctly rounded division and multiplication. Report the largest relative deviation.
- **A's split, IDs and weights → routed output:** replay one fixed selection, comparing corresponding row/head channels with the pinned FP32 reference. The candidate's own routes are not used in that replay.

The block check takes all visible taps from one candidate run and compares each at the same dtype-decoded coordinate or row/head ID group of its pinned A, MATH and FP32 captures; unobserved fused taps are diagnostics only.

Before sealing a stage manifest, the original-reference generator—not a person editing JSON—must replay the captured A expert stage bit for bit and then verify the FP32 output digest from the same in-memory operands against the previously sealed FP32 file; the generator writes the case digest, five unchanged stage file digests and raw A split, ID and weight digests.

An out-of-guard L02 routed control refuses the reference, not the candidate: `check-stage` checks A against its FP32 replay; `check-block` checks both A and MATH against the full-block FP32 routed tap using the same committed L02 routed bounds. Equal stored block inputs exclude a capture with different input bytes, but not a mislabeled or spliced output on identical stored inputs.

## What binds each comparison

The operator pins the input set and verifies the roles and production of the original captures, reference calculations and pack sources before sealing. A digest or a numerical control cannot prove how a correctly hashed file was produced. For F32 stage blobs, the checker checks SHA-256, exact F32 element count and finiteness; `[row, head, expert]` and `[row, channel]` layouts are part of the generator contract.

| Input to the decision | Byte identity | Binding to this input | Role | If wrong |
|---|---|---|---|---|
| Block case (all three commands) | Required case SHA-256 and typed JSON | Case pins capture digests, layer, rows and solo pack files; stage manifest and four-rank peers must agree with case identity | Operator pins case for the designated input and layer | Reject bad digest/schema, incompatible layer or rows, or differing peer/stage case; a consistently relabeled case is an operator error |
| A block capture | Case pins safetensors SHA-256; checker validates layout and tap shapes/dtypes | `check-block` compares stored hidden, modality, coords and RoPE with MATH and FP32; stage and ring use A's actual replay inputs | Original BF16 A; operator attests capture from designated original mode | Reject digest, geometry, nonfinite compared values or mismatched consumed inputs; routed reference control catches large L02 scatter, not all role errors |
| MATH block capture | Case pins safetensors SHA-256; same structural checks | Stored block input bytes must equal A for `check-block` | Original BF16 MATH; operator attests mode | Reject digest, geometry, nonfinite compared values or mismatched inputs; same-input L02 routed control refuses excessive MATH vs FP32 error |
| FP32 block capture | Case pins safetensors SHA-256; FP32 tap types where specified | Stored block input bytes must equal A for `check-block` | Full-block original FP32, distinct from fixed-route stage FP32; operator attests mode | Reject digest, geometry, nonfinite compared values or mismatched inputs; refuse excessive A/MATH vs FP32 L02 routed error |
| Online block taps, geometry and modes | Captured by the checker from the running binary; JSON pins each visible tap's candidate-byte digest | Case fixes dimensions; same per-tap coordinate or row/head group; one modality-sorted run, with ID/weight layout converted from device order | Explicit attention/expert flags; only exact/exact counts; fused taps have no candidate verdict | Reject invalid mode, shape, duplicate/missing tap or invalid compared value; alternate modes are not accepted as proof |
| Stage manifest | Required stage SHA-256 and typed JSON | Exact block case SHA-256 plus generator's three raw operand SHA-256 values | Generator names the five independent blob pins and the routed operand pins | Reject wrong case, missing operand field or mismatched operand digest before reading the stage blobs |
| `a_scores` | Stage manifest pins blob | Same rows/heads/experts as A's captured ID/weight groups | Original A's biased router scores; unchanged A checks selection and admissible weights; operator attests export | Reject bad blob or failing A router control; the control does not prove producer identity |
| `fp64_scores_f32` | Stage manifest pins blob | Generated from A's split and the original router parameters, attested by operator | Independent reference biased scores for cutoff, blind share and score intervals | Reject bad blob or failing original control; a within-control reference still needs attested provenance |
| `fp64_sigmoid_f32` | Stage manifest pins blob | Same split, parameters and expert order as FP64 scores, attested by operator | Independent sigmoid reference for weight intervals and native sigmoid | Reject bad blob or failing original control; unchanged A has no captured sigmoid to compare entry by entry |
| `score_radius` | Stage manifest pins blob | Same rows/heads/experts in the original-only router calibration, attested by operator | Finite nonnegative empirical per-entry FP64 score/sigmoid radius; policy divides by `25` | Reject invalid radius/blob or failing control; valid but wrong radii can change decisions, so pin and attest the calibrated export |
| `fp32_routed` | Stage manifest pins blob; generator compares its recomputed digest to the previously sealed digest | Same in-memory A split, IDs and weights as the bitwise-verified A replay; checker compares all three captured raw operand digests | Independent fixed-route FP32 output, not the FP32 block's own routes | Refuse missing/mismatched bindings or excessive A-vs-FP32 original scatter; operator attests successful generation run |
| Stage operands and unchanged A runtime control | A capture pins raw little-endian BF16 split, I64 IDs, F32 weights and BF16 routed output | Read from the same verified A capture, hashed before conversion/transposition; replay uses the same rows, heads and selected experts | Original router and expert control; A IDs also define cohorts | Reject invalid values/routes or failed unchanged-A qualification before any candidate verdict |
| Native stage outputs and device bias | Observed by checker from the same exact-mode execution and allocation, not supplied by an operator file | Native router consumes A split; native expert replay consumes A split, A IDs and A weights, not the native router's selections | Native sigmoid, bias, scores, ordered IDs, normalized weights and routed values | Reject invalid shape/value or rule violation; the candidate's output never supplies an original error allowance |
| Router policy and routed-stage allowances | Committed checker source at the recorded build | Apply to corresponding groups/channels; stage denominators and cohorts come from FP32 reference and A IDs; A supplies original errors | Router interval/divisor, cutoff, ordered tie break and normalization allowance; original-relative stage aggregate/tail/cohort rules above | Refuse failed control/candidate as applicable; changing policy requires disclosure and new held-out proof |
| Block same-input average rule | Committed checker source at the recorded build | A and MATH errors against FP32 on that input and tap | `1.10 × max(A, MATH)` on the designated visible taps only | Mark the first candidate accuracy failure; no candidate value sets the allowance |
| Original-only `stage-broad-guard.json` | Embedded in the recorded build | Committed per layer, tap and metric; not set by the current input or candidate | Block candidate guard and L02 routed reference refusal; not a substitute for same-input accuracy | Fail the candidate guard or refuse the reference, respectively; changing bounds requires new held-out proof |
| Archived `limits` and `limits_vs_fp32` | Optional case fields, bound by case SHA-256 | Original-limits tool compares input bytes before measuring original scatter | Archival measurements only, not thresholds used by the current checker | Reject malformed archival fields at case load; well-formed values cannot set a candidate veto |
| Solo pack manifest | Case pins manifest SHA-256 | Manifest identifies rank 0/world 1 and binds the case's pack SHA-256 and source checksum list | Loader validates manifest/model layout for the selected block | Reject inconsistent rank/world, pack SHA or layout; operator attests source checksum list |
| Solo pack | Independent SHA-256 in the case; verified file handle also used for load | Same case and model source list for block, stage and solo ring run | Single-rank exact weights for the selected layer | Reject bad digest or load/layout failure; pack conversion/source identity still needs operator attestation |
| Four rank pack manifests | Loader parses each local manifest, checks rank/world, source checksum list digest and the independently pinned pack SHA; operator pins manifest bytes separately | Rank and source list must match requested rank and solo case provenance | Describe local shards and geometry; the loader checks consistency, not who produced the manifest | Reject inconsistencies; a consistently falsified manifest is outside the runtime check |
| Four rank packs | Each pack SHA-256 pinned independently and verified on load | Manifest links each requested rank to the same source list, case selects layer | Rank-local source weights | Reject wrong file/digest/layout; operator attests original conversion and rank assignment |
| Ring inputs, slicing, modes and topology | Case and pack checks above; checker uses explicit exact tiers and fixed row slicing; endpoint config is operator-supplied | Same case SHA and row count across ranks; contiguous rank slices of A hidden, modality and RoPE, with matching solo pieces and no padding | Solo and four-rank executions on the designated Sparks | Reject case/rank/geometry errors, invalid used inputs or failed rank agreement; operator attests setup and peer placement |
| Four rank dumps | Each required gather SHA covers both header and payload | Header must match requested case digest, total rows, rank and implied shard size | Ordered little-endian BF16 shards from the exact four-rank run; operator pins dump receipts | Reject wrong digest, case, rank, length or nonfinite payload; gather alone does not establish parity or producer identity |
| Gathered and solo BF16 outputs | Gather emits SHA-256 of concatenated payload; solo dump emits its payload SHA-256 | Gather derives order and row count from verified shard headers; solo is a raw output, linked by its pinned dump receipt | Operator keeps separate solo/ring repetitions and compares corresponding coordinates | Gather rejects invalid shards; operator rejects wrong receipt, nonrepeatability or out-of-limit parity |
| Ring parity/repeatability limits | Operator pins the relative and maximum limits and exact comparison procedure before execution | Applied to the paired solo/gather outputs of the same case and build | Separate ring proof, not a local gather verdict | Missing pins or failed comparison invalidate the proof |

## Ring changes

For each captured block (L00 and L02), compare one Spark with four using packs from the same model checksum list. The checker uses exact attention and experts. In the solo dump, grouped W4 projections and the FP32 attention gate use the same contiguous row pieces as the four ranks, intersected with each operation's modality groups. Solo still uses its own weight/head plan and no RDMA.

```sh
fuego-magi2 check-ring dump "$CASE" "$CASE_SHA" solo.bf16
# On each of the four ranks with FUEGO_MAGI2_RING set:
fuego-magi2 check-ring dump "$CASE" "$CASE_SHA" "rank$RANK.dump" "$RANK" "$PACK" "$PACK_SHA" "$MANIFEST"
# Copy all four dumps to rank 0; SHA0 through SHA3 come from the dump receipts.
fuego-magi2 check-ring gather "$CASE_SHA" ring.bf16 rank0.dump "$SHA0" rank1.dump "$SHA1" rank2.dump "$SHA2" rank3.dump "$SHA3"
```

Use the independently pinned SHA-256 of each rank's pack. Both `.bf16` outputs are little-endian BF16 `[case rows, 24576]` in original capture order. Rows must be divisible by four; neither run pads. Run solo and ring twice per case, require whole-output byte repeatability within each path, and compare solo against ring with the operator's relative and maximum limits fixed before execution. Report any change to the reference computation after a result, even if the limits stay fixed.

Record the clean revision, hardware, Rust and CUDA versions, binary and case/pack/reference digests, commands, results, and receipt digests on the PR. Keep old/new equivalence checks for checker-only changes separate from this accuracy proof: compare visible candidate tap hashes (not verdict receipt bytes), raw ring bytes and raw served exact outputs on the same pins.
