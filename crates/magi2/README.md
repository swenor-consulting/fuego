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

For a resident four-rank deployment, pack ranks 0 through 3 with world size 4, without `--layers`.

## Run on a Spark

```sh
cargo build --locked --release -p fuego-magi2 --features cuda --bin fuego-magi2 --bin fuego-magi2-bench
```

`exact` is the default and is the only mode in scope for fidelity checks. `fp8` and `sol` are opt-in: **approximate, quality not proven**. The mode names describe the attention path, not end-to-end equivalence to the reference.

For four ranks, copy [the topology example](scripts/ring.example.json) outside the checkout, set the bootstrap IPv4 address and port for each edge, and fill in each endpoint's two local RDMA devices and GID indices. The edges are in order `0–1`, `1–2`, `2–3`, `3–0`; even ranks listen and odd ranks connect. Copy the completed file to the ranks and set `FUEGO_MAGI2_RING` to the local path on each rank. `bench-ring <rank>` uses the same topology.

To start the daemon, fill in a private copy of [the launcher config](scripts/launch_4spark_serve.example.sh) and run `bash crates/magi2/scripts/launch_4spark_serve.sh "$LAUNCH_CONFIG"`. The script starts ranks 1–3, then rank 0; inspect the per-rank logs for readiness. It does not stop existing processes. The coordinator and worker TCP ports have no authentication or TLS. Bind them only on an isolated, trusted operator network; never expose them to the Internet.

The CPU tests exercise the packer and Rust routing/sampler logic, including scalar INT4, rotation, and router reference checks. They do not execute CUDA. Four-rank versus one-rank parity, performance work, and encoders are outside this takeover.
