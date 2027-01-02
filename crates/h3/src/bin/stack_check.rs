use fuego_h3::{ends::StepBundle, stack::Stack};
use std::{env, path::Path, process::ExitCode};

fn run(args: &[String]) -> Result<(), String> {
    match args {
        [command, root, digest] if command == "verify" => {
            let stack = Stack::open(Path::new(root), digest)?;
            stack.verify()?;
            println!("{digest} {}", stack.resident_bytes());
            Ok(())
        }
        [command, root, digest] if command == "verify-step" => {
            StepBundle::open(Path::new(root), digest)?.verify()?;
            println!("{digest}");
            Ok(())
        }
        #[cfg(feature = "cuda")]
        [command, root, digest, fixture, fixture_digest, row_runs, mib, output, checkpoints]
            if command == "run" =>
        {
            gpu::run(
                root,
                digest,
                fixture,
                fixture_digest,
                row_runs,
                mib,
                output,
                checkpoints,
            )
        }
        _ => Err(concat!(
            "usage: h3-stack-check verify STACK_ROOT STACK_SHA256\n",
            "       h3-stack-check verify-step STEP_ROOT STEP_SHA256\n",
            "       h3-stack-check run STACK_ROOT STACK_SHA256 FIXTURE FIXTURE_SHA256 ROW_RUNS ",
            "BUDGET-MiB NEW_OUTPUT_DIR none|digest|files (requires --features cuda)"
        )
        .into()),
    }
}

fn main() -> ExitCode {
    match run(&env::args().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(2)
        }
    }
}

#[cfg(feature = "cuda")]
mod gpu {
    use super::*;
    use fuego_bundle::{Dtype, MemoryBudget, Reservation};
    use fuego_h3::{
        cuda::{Checkpoints, Input, StackRun},
        fixture::{rope_pairs, route_rows, Fixture, FIXTURE_HEADER_BUDGET},
    };

    pub(super) fn run(
        root: &str,
        digest: &str,
        fixture: &str,
        fixture_digest: &str,
        row_runs: &str,
        mib: &str,
        output: &str,
        checkpoints: &str,
    ) -> Result<(), String> {
        let bytes = mib
            .parse::<u64>()
            .ok()
            .and_then(|n| n.checked_mul(1 << 20))
            .ok_or("invalid memory budget")?;
        let checkpoints = match checkpoints {
            "none" => Checkpoints::None,
            "digest" => Checkpoints::Digest,
            "files" => Checkpoints::Files,
            _ => return Err("H3 checkpoints must be none, digest, or files".into()),
        };
        let budget = MemoryBudget::system(bytes)?;
        admit(budget, FIXTURE_HEADER_BUDGET)?;
        let stack = Stack::open(Path::new(root), digest)?;
        let mut fixture = Fixture::open(Path::new(fixture), fixture_digest, "H3 packed fixture")?;
        let rows = fixture.rows("b0.in", 5376)?;
        let (dtype, dim) = stack.recipe().modulation_input();
        let (dtype, scalar_bytes) = if dtype == Dtype::F32 {
            ("F32", 4)
        } else {
            ("BF16", 2)
        };
        let host_peak = FIXTURE_HEADER_BUDGET
            + (rows * (5376 * 2 + 48 * 12 + 1) + 2 * dim * scalar_bytes + 12) as u64;
        admit(budget, host_peak)?;
        let hidden = fixture.read("b0.in", "BF16", &[rows, 5376])?;
        let modulation = fixture.read("modulation", dtype, &[2, dim])?;
        let tags = route_rows(row_runs, rows)?;
        let rope = rope_pairs(fixture.read("positions", "BF16", &[1, rows, 1, 48, 2, 2])?)?;
        let time = f32::from_le_bytes(fixture.read("time", "F32", &[1])?.try_into().unwrap());
        let levels = fixture.read("levels", "F32", &[2])?;
        drop(fixture);
        let input = Input {
            hidden: &hidden,
            modulation: &modulation,
            tags: &tags,
            rope: &rope,
            time,
            levels: &std::array::from_fn::<_, 2, _>(|i| {
                f32::from_le_bytes(levels[4 * i..4 * i + 4].try_into().unwrap())
            }),
        };
        let report = StackRun {
            stack: &stack,
            input,
            budget,
            output_dir: Path::new(output),
            checkpoints,
        }
        .run()?;
        let hex = |is: &[u8; 64]| String::from_utf8_lossy(is).into_owned();
        println!(
            "stack {digest}\nrows {rows}\npeak_buffer_bytes {}",
            report.peak_buffer_bytes
        );
        for (block, checkpoint) in report.checkpoints {
            println!("b{block:02} {}", hex(&checkpoint));
        }
        println!("final {}", hex(&report.final_digest));
        if let Some(ms) = report.device_ms {
            println!("device_ms {ms:.3}");
        }
        Ok(())
    }

    fn admit(budget: MemoryBudget, bytes: u64) -> Result<(), String> {
        budget.admit(Reservation {
            load_peak_bytes: bytes,
            peak_bytes: bytes,
        })
    }
}
