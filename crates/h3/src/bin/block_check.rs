use fuego_bundle::{Dtype, MemoryBudget};
use fuego_h3::{
    case::Case,
    cuda::{bf16_values, Input, Job},
    fixture::{rope_pairs, route_rows, Fixture, FIXTURE_HEADER_BUDGET},
    metrics::Difference,
};
use std::{env, path::Path, process::ExitCode};

fn print_difference(diff: Difference) {
    println!(
        "{:.9} {:.9} {:.9}",
        diff.relative_l2, diff.max_absolute, diff.cosine
    );
}

fn f32_values(raw: &[u8]) -> impl Iterator<Item = f32> + '_ {
    raw.chunks_exact(4)
        .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
}

fn run(args: &[String]) -> Result<bool, String> {
    #[cfg(feature = "attention-diagnostic")]
    let (diagnostic, args) = match args.split_first() {
        Some((flag, rest)) if flag == "--attention-diagnostic" => (true, rest),
        _ => (false, args),
    };
    let [case, case_sha256, bundle, fixture, fp32, bf16, mib, runs] = args else {
        let diagnostic_flag = if cfg!(feature = "attention-diagnostic") {
            "[--attention-diagnostic] "
        } else {
            ""
        };
        return Err(format!(
            "usage: h3-block-check {diagnostic_flag}CASE CASE-SHA256 BUNDLE FIXTURE FP32 BF16 BUDGET-MiB RUNS"
        ));
    };
    let bytes = mib
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(1 << 20))
        .ok_or("invalid memory budget")?;
    let budget = MemoryBudget::system(bytes)?;
    budget.admit(fuego_bundle::Reservation {
        load_peak_bytes: FIXTURE_HEADER_BUDGET,
        peak_bytes: FIXTURE_HEADER_BUDGET,
    })?;
    let case = Case::open(Path::new(case), case_sha256)?;
    let index = case.block;
    let in_name = format!("b{index}.in");
    let out_name = format!("b{index}.out");
    let mut fixture = Fixture::open(Path::new(fixture), &case.fixture_sha256, "H3 input fixture")?;
    const WIDTH: usize = 5376;
    let rows = fixture.rows(&in_name, WIDTH)?;
    // Refuse the bounded host fixture reads before allocating their payloads.
    let (mod_dtype, mod_width) = case.recipe.modulation_input();
    let host_peak = FIXTURE_HEADER_BUDGET
        + rows as u64 * (12 * WIDTH as u64 + 48 * 12 + 1)
        + (mod_width as u64) * 8
        + 12;
    budget.admit(fuego_bundle::Reservation {
        load_peak_bytes: host_peak,
        peak_bytes: host_peak,
    })?;
    let tags = route_rows(&case.row_runs, rows)?;
    let shape = [rows, WIDTH];
    let hidden = fixture.read(&in_name, "BF16", &shape)?;
    let modulation = fixture.read(
        "modulation",
        if mod_dtype == Dtype::F32 {
            "F32"
        } else {
            "BF16"
        },
        &[2, mod_width],
    )?;
    let time = f32_values(&fixture.read("time", "F32", &[1])?)
        .next()
        .unwrap();
    let levels: [f32; 2] = {
        let raw = fixture.read("levels", "F32", &[2])?;
        let mut levels = f32_values(&raw);
        [levels.next().unwrap(), levels.next().unwrap()]
    };
    let rope = rope_pairs(fixture.read("positions", "BF16", &[1, rows, 1, 48, 2, 2])?)?;
    drop(fixture);
    let input = Input {
        hidden: &hidden,
        modulation: &modulation,
        tags: &tags,
        rope: &rope,
        time,
        levels,
    };
    let runs = runs.parse().map_err(|_| "invalid run count")?;
    #[cfg(feature = "attention-diagnostic")]
    if diagnostic {
        // Check the reference pins without decoding two block-sized tensors:
        // the replay measures attention only, not the full-block parity gate.
        Fixture::open(Path::new(fp32), &case.fp32_sha256, "H3 FP32 reference")?;
        Fixture::open(Path::new(bf16), &case.bf16_sha256, "H3 BF16 reference")?;
        println!("{case_sha256}");
        fuego_h3::cuda::attention_diagnostic(
            Path::new(bundle),
            &case,
            &input,
            MemoryBudget::system(bytes)?,
            runs,
        )?;
        return Ok(true);
    }
    let truth: Vec<_> = f32_values(
        &Fixture::open(Path::new(fp32), &case.fp32_sha256, "H3 FP32 reference")?
            .read(&out_name, "F32", &shape)?,
    )
    .collect();
    let baseline: Vec<_> = bf16_values(
        &Fixture::open(Path::new(bf16), &case.bf16_sha256, "H3 BF16 reference")?
            .read(&out_name, "BF16", &shape)?,
    )
    .collect();
    let job = Job {
        root: Path::new(bundle),
        case: &case,
        input,
        fp32: &truth,
        original_bf16: &baseline,
        budget: MemoryBudget::system(bytes)?,
        runs,
    };
    let report = job.run()?;
    let passed = report.parity.passes();
    println!("{case_sha256}");
    print_difference(report.parity.candidate);
    print_difference(report.parity.baseline);
    print_difference(report.parity.update);
    print_difference(report.parity.baseline_update);
    println!("{} {}", u8::from(passed), report.peak_buffer_bytes);
    if let Some(t) = report.timing {
        println!(
            "{:.6} {:.6} {:.6} {} {}",
            t.median_ms, t.min_ms, t.max_ms, t.runs, t.warmups
        );
    }
    Ok(passed)
}

fn main() -> ExitCode {
    match run(&env::args().skip(1).collect::<Vec<_>>()) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(error) => {
            eprintln!("{error}");
            ExitCode::from(2)
        }
    }
}
