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

The block check takes all visible taps from one candidate run and compares each at the same dtype-decoded coordinate or row/head ID group of its pinned A, MATH and FP32 captures; unobserved fused taps are not compared.

Digests bind bytes, not roles. Before sealing the references, the operator verifies which file is A, MATH, FP32 or FP64.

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
