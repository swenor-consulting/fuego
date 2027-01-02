# MAGI-2 on DGX Spark

This crate takes over the MAGI-2 packer, CUDA transformer, and resident daemon prototype. It targets the MAGI-2 INT4 ConvRot checkpoint format and uses captures from the published MAGI-2 implementation for comparison. No weights or captures are included. The model weights are under the **MAGI Model Community License v1.0, non-commercial**; the repository's code license does not apply to them.

## Build and pack

```sh
cargo build --locked --release -p fuego-magi2 --bin fuego-magi2-pack
cargo test --locked -p fuego-magi2
```

Supply the model directory and a trusted `sha256sum` list with bare filenames for the index, audio statistics, and every shard. The packer checks them before creating either output file, even when packing only a subset of layers. Keep the inputs unchanged while packing.

```sh
fuego-magi2-pack "$MODEL_DIR" "$PACK_DIR" 0 1 "$SHA256SUMS" --layers 0,2
```

For a resident four-rank deployment, pack ranks 0 through 3 with world size 4, without `--layers`. The daemon checks the header against the manifest at startup without hashing all tensor bytes. For a full-file integrity check, run `fuego-magi2-pack verify "$PACK_FILE" "$MANIFEST_FILE"` before deployment.

### Packs from before

The daemon refuses `FMAGI2P1` packs. Make V2 packs and manifests from the trusted checkpoint in a new directory; the packer never overwrites existing outputs.

To reuse a legacy full rank pack, first stop all readers. Obtain the V2 manifest and full-file `pack_sha256` from a V2 pack made from the trusted source for the same rank and world size. Check the legacy file's length and V1 magic. Hash the proposed V2 header (the eight bytes `FMAGI2P2` followed by the 32 binary bytes of `pack_id`) followed by the legacy bytes at offset 40 through EOF. If the digest differs from the trusted `pack_sha256`, do not write anything; rebuild instead. On a match, replace exactly the first 40 bytes, install the matching V2 manifest, and run `fuego-magi2-pack verify "$PACK_FILE" "$MANIFEST_FILE"` before serving. Repeat for each rank. Never convert in place on storage where writes are prohibited.

## Run on a Spark

```sh
cargo build --locked --release -p fuego-magi2 --features cuda --bin fuego-magi2 --bin fuego-magi2-bench
```

Attention, grouped INT4 projections, and routed experts are independent. `--attn exact --projections exact --experts exact` is the default and the only combination accepted by `check-block --proof`; the names do not assert reference parity. `--experts exact` uses the snap1 BF16-activation W4A16 expert path, while `--experts int8` uses the snap2 W4A8 expert path. `--attn fp8`, `--attn sol`, `--projections fp8`, and `--experts int8` are **approximate, quality not proven**.

To reproduce the previous combined behavior, keep `--attn fp8` (or `--attn sol`) and your existing expert setting, and add `--projections fp8` (`PROJECTION_MODE=fp8` in the launcher). Use `fp8`, not `exact-fp8`, for the FP8 attention mode in both flags and client requests.

At job start each rank logs its modality counts and, for each grouped projection slice, how many layers select each kernel: FP8, fused W4A16, and unpacked BF16. With `--projections fp8`, slices that outgrow projection scratch still use unpacked BF16, and eligible small slices still use fused W4A16. The log shows kernel selection, not successful GPU execution.

For four ranks, copy [the topology example](scripts/ring.example.json) outside the checkout, set the bootstrap IPv4 address and port for each edge, and fill in each endpoint's two local RDMA devices and GID indices. The edges are in order `0–1`, `1–2`, `2–3`, `3–0`; even ranks listen and odd ranks connect. Copy the completed file to the ranks and set `FUEGO_MAGI2_RING` to the local path on each rank. For a synthetic ring check, use `bench-ring <rank> --device` on all four ranks. `--device-no-credits` is the negative control: it deliberately restores the old racy exchange and must never be used for inference. Do not mix flags or run the probe alongside a resident daemon.

To start the daemon, fill in a private copy of [the launcher config](scripts/launch_4spark_serve.example.sh) and run `bash crates/magi2/scripts/launch_4spark_serve.sh "$LAUNCH_CONFIG"`. Set `LAUNCH_DIAGNOSTICS_FILE` to a new path in an existing private local directory. The launcher creates it with mode `0600` and refuses an existing path, including a symlink. Keep it private: raw SSH and remote launch diagnostics can contain endpoints and paths. Terminal reports identify only the rank and step. The launcher starts ranks 1–3, then rank 0, and separately creates a new owner-only daemon log per rank. Liveness after three seconds does not mean readiness; check rank 0's daemon log.

Run the same build on all four Sparks: the routed expert weights alone take 216 GiB on one. Use numeric IP addresses and ports for all endpoints. Before loading weights, rank 0 sends a fresh instance tag over the RDMA ring. Before accepting jobs, the ranks check that their TCP control peers came from that ring, along with protocol version, rank ordering, world size, source checksum list, all three modes, and row limit. The ring tag catches mismatched deployments; it is not authentication. Use only a trusted, isolated network: the coordinator's client port and the workers' control ports have no authentication or TLS. A job may request 1–64 denoising steps; the model normally uses 16. The request's attention mode must match the daemon. The operator sets projections and experts, not the client. After inference the reply JSON includes `modes.attention`, `modes.projections`, and `modes.experts` from the resident engine, with `modes.quality` set to `"approximate, quality not proven"` if any of the three modes is approximate. This reports the selected projection mode, not the kernel chosen for every slice. Requests refused before inference do not report executed modes. The client has 60 seconds each to send a complete request and receive its response, excluding inference.

A request puts the `video_rows` clip rows first, then `audio_rows` audio rows. The remaining rows up to `valid` are text followed by reference-image rows tagged as video.
From `valid` to `total_rows`, padding is tagged as text and counts toward `text_rows` along with the actual text.
For Sol attention, the server caps `keep_tail_block` at `video_rows / 64` rounded down when conditioning follows the video, so a tile shared with audio, text or references is protected. Without conditioning, the cap is `valid / 64` rounded up, excluding padding. Earlier cutoffs stay in effect; rank 0 logs the requested and applied values when it lowers a cutoff.

`MAX_ROWS` limits the total padded request rows and tensor frames. For four ranks, set a multiple of four from 4 through 131,008. This is one 64-row tile below Sol attention's 2,048-tile limit so even the routed hidden element count stays below the signed 32-bit boundary. Single-rank block diagnostics still stop at 65,535 rows: the local mHC row count occupies CUDA grid Y. Attention handles partial tiles. These are geometry limits, not guarantees of available memory or throughput.

Set `FUEGO_MAGI2_CUDA_WAIT=blocking` in the launcher config to let the CPU sleep at CUDA synchronization points. For manual launches set it in every rank's `serve` environment before startup. `auto` or unset leaves CUDA's default scheduling unchanged. Restart all ranks to change modes. This switch does not change CUDA kernels or RDMA polling and has no effect on checker or benchmark commands.

To stop the deployment, stop submitting jobs and wait for any active job to finish. Send `SIGTERM` to the operator-owned coordinator; workers stop when its control channels close. Confirm all four processes have exited before restarting, and signal any remaining operator-owned processes manually if startup was incomplete. The job protocol cannot stop the deployment, and the launcher does not stop existing processes.

Invalid input, including a latent or text value that rounds to infinity in BF16, is refused before dispatch. If inference detects a numerical failure, the affected rank finishes the current step's collectives with safe substitute values where needed. All ranks exchange a fixed-size status at the end of the step, including the last step and single-step jobs. If any rank failed, the coordinator returns an error without tensor output and the same deployment accepts the next job.

For a refused request, the daemon discards the remaining announced frames within its existing ingress time and size limits before responding. A client that sends an incomplete or oversized frame is not guaranteed an orderly close. Before reading the text body, `text_rows` must be between `total_rows - valid` and `total_rows - video_rows - audio_rows`, inclusive, and the text frame length must exactly match it. The daemon checks the actual tag count and layout after reading the tags. There is no separate text memory budget.

During a job, the watchdog limits silence to 120 seconds, not the total job duration. Bytes moved on worker control connections and milestones in context setup, denoising, cleanup and reply handling renew the deadline. Layer milestones mark returns from host layer calls, not individual GPU completions. The coordinator transfers proportional pieces in rank order, with at most one 16 KiB read or write per turn, to keep workers near the same point in dispatch and gather; this does not guarantee simultaneous delivery. Workers waiting for the first job byte have no job deadline. Client ingress and egress retain their separate deadlines.

Each control connection needs at least 1 Mbit/s of sustained data progress during transfers. In the four-rank deployment, with up to 4 MiB of queued send data per connection, draining the full queue plus a 16 KiB turn at that rate takes under 34 seconds per connection. Even two such turns ahead of a ready worker take under 68 seconds, without relying on Linux waking the writer before the queue fully drains. This is a transfer budget, not a scheduling or TCP delivery guarantee. Below that rate, or during prolonged pauses, the watchdog may end a job.

The healthy timing check uses the 53,880-row deployment shape. The longest healthy silence has not been measured for larger shapes.

Peer control closure stops the deployment even during a blocked collective. A fault that prevents validation of a complete result closes the client connection without a successful answer. A reply is committed when the daemon enters the reply phase, before it writes any bytes. If the watchdog records a fatal event earlier, no reply starts. A later rank failure stops the deployment but may not prevent delivery of an already committed reply. Status 75 means the watchdog or the daemon's own fatal path ended the process; CUDA, RDMA and startup errors need not exit with that status. Fatal diagnostics identify the rank, phase and, during denoising, step and last completed layer, unless the log sink is blocked. A process suspended by the OS cannot run its watchdog: continue or kill it and confirm every rank has exited before restarting.

### Approximate denoising step cache (off by default)

For ordinary denoising, omit `compute_steps` and `cache_order` to run the model on every step without allocating a velocity cache. The `single_step_only` diagnostic still computes only step 0. To try approximate denoising, add these fields to the existing request JSON (example for `steps: 16`):

```json
{"compute_steps":[0,1,2,3,5,7,9,11,13,15],"cache_order":2}
```

The list contains zero-based model steps, must start at 0, and must be strictly increasing with all indices below `steps`. The final step may be omitted. `single_step_only` cannot be combined with a list. `cache_order` requires a list and can be 0 (hold), 1 (linear), or 2 (quadratic, the default). Skipped steps still take an Euler update, using separate velocity extrapolations on the video and audio grids. With too few or nearly coincident sample times, that modality uses a lower order. No prediction is kept as a history sample. The cache retains up to three past velocity fields per rank in addition to the current computed field.

An admitted explicit plan adds `step_cache` to the job response alongside `modes`. It reports `compute_steps`, `cache_order` (requested maximum order), and `approximate` (true if the plan omits steps). On success, `step_times_s` still contains a time for every denoising step. Mixed control protocol versions are refused before jobs are accepted; upgrade all ranks together. Approximate denoising can change picture and sound. Compare it against all-step denoising on your own inputs before relying on it.

## Check a captured block

```sh
fuego-magi2 check-block "$CASE_JSON" "$CASE_SHA256" --attn exact --projections exact --experts exact --proof
fuego-magi2 check-block "$CASE_JSON" "$CASE_SHA256" --attn snap1 --experts exact
fuego-magi2 check-block "$CASE_JSON" "$CASE_SHA256" --attn snap1-block --experts exact
```

The case JSON identifies `layer` (0 or 2), `rows`, and five files, each as `{"path":"relative/file","sha256":"…"}`: `bf16_a`, `bf16_b_math`, `fp32`, `pack`, and `pack_manifest`. Keep the case and its files unchanged during the run. Use a single-rank pack with the selected layer and matching weights; take the case digest from the approved run inputs. `snap1` substitutes only the historical exact SDPA kernel. `snap1-block` is a historical diagnostic preset: it fixes projections to `exact` and refuses `--projections fp8`. It restores the historical unfused mHC projection and BF16 unpack-plus-GEMM for small modality slices, while retaining the current stream-mix kernels. These are diagnostic ablations, not a byte-for-byte reconstruction of the snap1 binary. Use a separate comparison with `--experts int8` to change the expert path without changing attention.

`check-block` gates relative L2 error against FP32 at 110% of the worse original error (A or MATH), on every L00 float tap and on L02 through `tap.mlp.split`. The original-only broad guard bounds the maxima and the visible L02 taps after the split; it is not an accuracy claim. Fused taps have no candidate metric in this command. Exit 0 means the block checks passed, 1 means a bound was exceeded, and 2 means the check could not run or report. Historical `limits` and `limits_vs_fp32` in case files do not decide the new check.

Add `--json` last for unrounded metrics and a SHA-256 of every visible candidate tap. Compare those hashes across runs to check byte repeatability. Text and JSON report the maximum absolute deviation of each visible float tap against A and FP32, with zero-based row, column (flattened within the row), and the four values at each position. Keep these diagnostic reports private; share only approved summaries.

For L02, run both checks with the same pinned case and check both receipts. Neither command reads the other's receipt; `check-stage` binds its reference to the case it was given:

```sh
fuego-magi2 check-stage "$CASE_JSON" "$CASE_SHA256" "$STAGE_JSON" "$STAGE_SHA256"
```

The stage reads A’s biased router scores from the pinned capture. The stage manifest binds the case SHA-256, FP64 biased scores and unbiased sigmoids rounded once to F32, the score radii, and the original FP32 routed output. It requires `fp32_routed_inputs: {"split":"…","ids":"…","weights":"…"}`: the generator’s SHA-256 digests of the exact little-endian tensor payloads read from A before any conversion or transposition. Missing or mismatched bindings and obsolete extra fields refuse the reference. The router checks every score and sigmoid against the empirical interval (radius ÷ 25), checks cutoff changes against overlapping intervals, and checks weights by expert ID. The receipt reports the reference cutoff overlap share.

The existing original-only L02 routed bounds qualify A against the stage FP32 reference and both A and MATH against the block FP32 capture. A reference outside those bounds produces `reference not accepted`, not a candidate verdict. A stage receipt reports A’s maximum absolute routed deviation and the number of eligible expert cohorts; zero eligible cohorts cannot pass.

With A’s split, IDs and weights fixed, whole relative L2 and the row 95th percentile must be at most 110% of the original’s own error against FP32 on that input. The largest row and row/head errors must each be at most 150% of the respective A maximum. Their denominators are floored at 1% of the respective median reference norm. A cohort of at least eight rows using a given expert in a given head must stay within 125% of its A error. This measures the combined head output, not the isolated expert. The checks do not establish rounding-step parity, sensitivity to a 1% error in a rarely used expert, or merge accuracy in isolation.

The receipt reports a count and the worst nonempty small cohort, not individual small or unused cohorts. A’s sigmoid and shared-sum checks are unavailable, not zero-fault observations. `harmless_swaps` counts expert replacements, not row/head groups. Zero reference norm with no positive floor falls back to absolute L2. Routed q95/q99.9 are linearly interpolated; router score q95 is a nearest-rank diagnostic, not a gate.

`fuego-magi2 time-block "$CASE_JSON" "$CASE_SHA256" 53760 --attn exact --experts exact` times one L02 block on one Spark. It repeats captured input rows and their RoPE values; it does not measure a real 53,760-row clip. The receipt contains one untimed warmup, five synchronized wall times, and their median. Repeat with `--experts int8` for the independent approximation. These timings do not establish parity or measure the complete model.

`check-ring` produces the solo and gathered four-rank output files for the operator’s comparison, using exact attention and experts on the same captured rows and source weights. Four-rank dump takes a pack digest, not a manifest digest; the operator checks the manifest, and the case’s solo pack and manifest paths must resolve on every rank. Gather verifies shard structure and digests, not parity or that the shards came from one execution. The solo dump splits grouped W4 projections and the FP32 attention-gate GEMM at the four-rank row boundaries, preserving modality order. It still uses a one-rank weight/head layout and no RDMA. On four ranks, numerical failure is agreed across ranks before any shard is written. This diagnostic does not change `check-block` or serving projections.

The CPU tests exercise capture comparison, packer inputs, INT4 order and scale, rotation, routing, the sampler grid, and a model of ring-slot reuse. They do not execute CUDA or establish four-rank versus one-rank block parity. See the MAGI-2 proof in [CONTRIBUTING.md](../../CONTRIBUTING.md) for the block comparison. Performance work and encoders are outside this takeover.
