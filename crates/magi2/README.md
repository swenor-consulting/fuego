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

Attention and routed expert modes are independent. `--attn exact --experts exact` is the default and the pair in scope for fidelity checks; the names do not assert reference parity. `--experts exact` uses the snap1 BF16-activation W4A16 expert path, while `--experts int8` uses the snap2 W4A8 expert path. `--attn fp8`, `--attn sol`, and `--experts int8` are **approximate, quality not proven**. The film workflow retains the snap2 fast paths with `--attn fp8 --experts int8` (`ATTN_MODE=fp8`, `EXPERT_MODE=int8` in the launcher). At job start each rank logs its modality counts and which grouped projections select FP8. With FP8 or Sol attention, grouped projections still use BF16 when a slice exceeds the projection scratch space and use fused W4A16 for eligible small slices. The log shows kernel selection, not successful GPU execution.

For four ranks, copy [the topology example](scripts/ring.example.json) outside the checkout, set the bootstrap IPv4 address and port for each edge, and fill in each endpoint's two local RDMA devices and GID indices. The edges are in order `0–1`, `1–2`, `2–3`, `3–0`; even ranks listen and odd ranks connect. Copy the completed file to the ranks and set `FUEGO_MAGI2_RING` to the local path on each rank. For a synthetic ring check, use `bench-ring <rank> --device` on all four ranks. `--device-no-credits` is the negative control: it deliberately restores the old racy exchange and must never be used for inference. Do not mix flags or run the probe alongside a resident daemon.

To start the daemon, fill in a private copy of [the launcher config](scripts/launch_4spark_serve.example.sh) and run `bash crates/magi2/scripts/launch_4spark_serve.sh "$LAUNCH_CONFIG"`. Set `LAUNCH_DIAGNOSTICS_FILE` to a new path in an existing private local directory. The launcher creates it with mode `0600` and refuses an existing path, including a symlink. Keep it private: raw SSH and remote launch diagnostics can contain endpoints and paths. Terminal reports identify only the rank and step. The launcher starts ranks 1–3, then rank 0, and separately creates a new owner-only daemon log per rank. Liveness after three seconds does not mean readiness; check rank 0's daemon log.

Run the same build on all four Sparks: the routed expert weights alone take 216 GiB on one. Use numeric IP addresses and ports for all endpoints. Before loading weights, rank 0 sends a fresh instance tag over the RDMA ring. Before accepting jobs, the ranks check that their TCP control peers came from that ring, along with protocol version, rank ordering, world size, source checksum list, attention and expert modes, and row limit. The ring tag catches mismatched deployments; it is not authentication. Use only a trusted, isolated network: the coordinator's client port and the workers' control ports have no authentication or TLS. A job may request 1–64 denoising steps; the model normally uses 16. The request's attention mode must match the daemon. The client has 60 seconds each to send a complete request and receive its response, excluding inference.

`MAX_ROWS` limits the total padded request rows and tensor frames. For four ranks, set a multiple of four from 4 through 131,008. This is one 64-row tile below Sol attention's 2,048-tile limit so even the routed hidden element count stays below the signed 32-bit boundary. Single-rank block diagnostics still stop at 65,535 rows: the local mHC row count occupies CUDA grid Y. Attention handles partial tiles. These are geometry limits, not guarantees of available memory or throughput.

To stop the deployment, stop submitting jobs and wait for any active job to finish. Send `SIGTERM` to the operator-owned coordinator; workers stop when its control channels close. Confirm all four processes have exited before restarting, and signal any remaining operator-owned processes manually if startup was incomplete. The job protocol cannot stop the deployment, and the launcher does not stop existing processes.

Invalid input, including a latent or text value that rounds to infinity in BF16, is refused before dispatch. If inference detects a numerical failure, the affected rank finishes the current step's collectives with safe substitute values where needed. All ranks exchange a fixed-size status at the end of the step, including the last step and single-step jobs. If any rank failed, the coordinator returns an error without tensor output and the same deployment accepts the next job.

CUDA, RDMA and worker control channel errors still end the deployment. When a control peer exits, the other ranks also terminate, even if they are blocked in a collective.

Known limits: ring waits and worker control traffic have no job deadline; a hung worker can leave its TCP connection open. Logs can block if their sink stops draining. Text frames are bounded by the admitted row count, not a separate memory budget. cuBLAS setup does not check every initialization status.

## Check a captured block

```sh
fuego-magi2 check-block "$CASE_JSON" "$CASE_SHA256" --attn exact --experts exact
fuego-magi2 check-block "$CASE_JSON" "$CASE_SHA256" --attn snap1 --experts exact
fuego-magi2 check-block "$CASE_JSON" "$CASE_SHA256" --attn snap1-block --experts exact
```

The case JSON identifies `layer` (0 or 2), `rows`, and five files, each as `{"path":"relative/file","sha256":"…"}`: `bf16_a`, `bf16_b_math`, `fp32`, `pack`, and `pack_manifest`. Keep the case and its files unchanged during the run. Use a single-rank pack with the selected layer and matching weights; take the case digest from the approved run inputs. `snap1` substitutes only the historical exact SDPA kernel. `snap1-block` also restores the historical unfused mHC projection and BF16 unpack-plus-GEMM for small modality slices, while retaining the current stream-mix kernels. These are diagnostic ablations, not a byte-for-byte reconstruction of the snap1 binary. Use a separate comparison with `--experts int8` to change the expert path without changing attention.

The tool reports candidate vs BF16 A, BF16 MATH vs A, A vs FP32, and candidate vs FP32 in execution order. Fused taps have no candidate metrics or verdict. For held-out checks, configure `limits` (rule 1, candidate vs BF16 A) and `limits_vs_fp32` (rule 2, candidate vs FP32). Use `{rel_l2,max_abs}` for float taps and `{set_mismatch,max_set_mismatch}` for router IDs. `check-block` exits 0 only when both rules are configured and pass; it reports the first tap over each configured rule and exits 1 if any is over. Exit 2 means the check could not run or report. With missing rules and no over-limit tap, it exits 3 and reports “measured, not a proof”; for example, omit both rules for development measurements and handle exit 3 in automation. Rule 2 was fixed after seeing the development values, before input 3 was available. Do not tune either rule after the held-out run. Random inputs do not prove expert-block parity: tokens near the routing boundary can select different experts.

Add `--json` last for unrounded metrics and a SHA-256 of every visible candidate tap. Compare those hashes across runs to check byte repeatability. Text and JSON report the maximum absolute deviation of each visible float tap against A and FP32, with zero-based row, column (flattened within the row), and the four values at each position. Keep these diagnostic reports private; share only approved summaries.

Before running the candidate, use the CPU-only limits tool with the independently approved SHA-256 of the uncalibrated case. It reads only the three pinned originals for that input, not the pack or a candidate. Rule 1 uses 1.25 times the larger of MATH vs A and A vs FP32; rule 2 uses 1.25 times A vs FP32. Both floor `max_abs` for BF16 taps at one BF16 step at the largest absolute A value. Rule 2 was fixed after seeing the development values, before input 3 was available. Preserve the receipt and approve the new case digest before the held-out run. Keep both cases in the same directory so relative capture paths do not change.

```sh
fuego-magi2-original-limits "$CASE_JSON" "$CASE_SHA256" > "$SCATTER_JSON" &&
    jq -e '{limits, limits_vs_fp32}' "$SCATTER_JSON" > "$LIMITS_JSON" &&
    jq --slurpfile bounds "$LIMITS_JSON" '. + $bounds[0]' "$CASE_JSON" > "$CALIBRATED_CASE_JSON"
```

`fuego-magi2 time-block "$CASE_JSON" "$CASE_SHA256" 53760 --attn exact --experts exact` times one L02 block on one Spark. It repeats captured input rows and their RoPE values; it does not measure a real 53,760-row clip. The receipt contains one untimed warmup, five synchronized wall times, and their median. Repeat with `--experts int8` for the independent approximation. These timings do not establish parity or measure the complete model.

`check-ring` compares the raw block output from one rank with the gathered output from four ranks, using exact attention and experts on the same captured rows and source weights. The solo dump splits grouped W4 projections and the FP32 attention-gate GEMM at the four-rank row boundaries, preserving modality order. It still uses a one-rank weight/head layout and no RDMA. On four ranks, numerical failure is agreed across ranks before any shard is written. This diagnostic does not change `check-block` or serving projections.

The CPU tests exercise capture comparison, packer inputs, INT4 order and scale, rotation, routing, the sampler grid, and a model of ring-slot reuse. They do not execute CUDA or establish four-rank versus one-rank block parity. See the MAGI-2 proof in [CONTRIBUTING.md](../../CONTRIBUTING.md) for the block comparison. Performance work and encoders are outside this takeover.
