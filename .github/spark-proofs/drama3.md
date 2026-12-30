On an exclusive DGX Spark with CUDA enabled and at the exact, clean PR head:

```bash
cargo build --locked --release -p fuego-drama3
cargo test --locked --release -p fuego-drama3
cargo test --locked --release -p fuego-drama3 -- --ignored --skip clips_get_the_codes_of_sglang --skip server:: --test-threads=1
cargo test --locked --release -p fuego-drama3 server::tests:: -- --ignored --test-threads=1
```

With the published weights, `fuego-drama3 drama3-batch-check` must give every line its own bytes alone and together with others, and `crates/drama3/scripts/check_server.py` must pass against the running server. Follow the [Drama 3 README](../../crates/drama3/README.md) for both. A change that is meant to alter codes or sound says so and shows a comparison with SGLang-Omni. The test skipped by name needs codes made by SGLang-Omni; run it when they are at hand and say so if not. Record the revision, hardware, Rust and CUDA versions, commands and results in the PR, without voice clips, spoken texts or recordings.
