mod batch_check;
mod commands;
mod overlap_check;
mod server;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(mode) = args.get(1).map(String::as_str) else {
        fail("fuego-drama3", "needs a command; see crates/drama3/README.md")
    };
    if matches!(mode, "-h" | "--help" | "help") && args.get(2).map(String::as_str) == Some("serve") {
        print!("{}", server::usage());
        return;
    }
    if mode == "serve" {
        if server::help_requested(&args[2..]) {
            print!("{}", server::usage());
            return;
        }
        let options = match server::Options::read(&args[2..]) {
            Ok(options) => options,
            Err(e) => usage(mode, &e),
        };
        // Before any CUDA context exists, as in the `fuego` binary.
        unsafe { let _ = fuego_kernels::spark_cuda_init_spin(); }
        if let Err(e) = server::serve(options) {
            fail(mode, &e);
        }
        return;
    }
    // Before any CUDA context exists, as in the `fuego` binary.
    unsafe { let _ = fuego_kernels::spark_cuda_init_spin(); }
    let mut model_dir = std::env::var("FUEGO_MODEL_DIR").unwrap_or_default();
    let mut joined = false;
    let (mut request, mut out, mut codec_dir, mut bf16_encoder, mut max_seq) = (None, None, None, None, fuego_drama3::DEFAULT_MAX_SEQ);
    let mut i = 2;
    while i < args.len() {
        let value = args.get(i + 1).cloned().unwrap_or_else(|| fail(mode, &format!("{} needs a value", args[i])));
        match args[i].as_str() {
            "--model-dir" => model_dir = value,
            "--request" => request = Some(value),
            "--out" => out = Some(value),
            "--codec-dir" => codec_dir = Some(value),
            "--bf16-encoder" => bf16_encoder = Some(value),
            "--prompt-products" if mode.starts_with("drama3-batch-") => joined = server::joined_products(&value).unwrap_or_else(|e| fail(mode, &e)),
            "--max-seq" => max_seq = value.parse().unwrap_or_else(|_| fail(mode, "--max-seq needs a number")),
            other => fail(mode, &format!("unknown option {other}")),
        }
        i += 2;
    }
    let (Some(request), Some(out)) = (request, out) else { fail(mode, "needs --request and --out") };
    if model_dir.is_empty() {
        fail(mode, "needs --model-dir");
    }
    let result = match mode {
        "drama3" => commands::run(&model_dir, &request, &out, max_seq),
        "drama3-prompt" => commands::run_prompt(&model_dir, &request, &out),
        "drama3-parity" => commands::run_parity(&model_dir, &request, &out, max_seq),
        "drama3-bench" => commands::run_bench(&model_dir, &request, &out, max_seq),
        "drama3-batch-check" => batch_check::run_check(&model_dir, &request, &out, max_seq, joined),
        "drama3-batch-bench" => batch_check::run_bench(&model_dir, &request, &out, max_seq, codec_dir.as_deref(), joined),
        "drama3-overlap-check" => overlap_check::run(&model_dir, &request, &out, max_seq, codec_dir.as_deref(), bf16_encoder.as_deref()),
        "drama3-wav" => commands::run_wav(&model_dir, &request, &out),
        "drama3-encode" => commands::run_encode(&model_dir, &request, &out),
        "drama3-encode-cost" => commands::run_encode_cost(&model_dir, bf16_encoder.as_deref(), &request, &out),
        "drama3-encode-as-sglang" => commands::run_encode_as_sglang(&model_dir, bf16_encoder.as_deref(), &request, &out),
        "drama3-encode-check" => commands::run_encode_check(&model_dir, &request, &out),
        "drama3-codec-check" | "drama3-codec-check-f32" => commands::run_codec_check(&model_dir, &request, &out, mode.ends_with("-f32")),
        "drama3-stream-check" | "drama3-stream-check-f32" => commands::run_stream_check(&model_dir, &request, &out, mode.ends_with("-f32")),
        _ => Err("unknown command; see crates/drama3/README.md".into()),
    };
    if let Err(e) = result {
        fail(mode, &e);
    }
}

fn usage(mode: &str, message: &str) -> ! {
    eprintln!("{mode}: {message}");
    std::process::exit(2);
}

fn fail(mode: &str, message: &str) -> ! {
    eprintln!("{mode}: {message}");
    std::process::exit(1);
}
