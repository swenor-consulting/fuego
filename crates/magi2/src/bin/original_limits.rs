use fuego_magi2::check::write_original_limits;
use std::{env, io, path::Path, process::ExitCode};

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [path, sha256] = args.as_slice() else {
        eprintln!("Usage: fuego-magi2-original-limits <original-case.json> <approved-case-sha256>");
        return ExitCode::from(2);
    };
    let result = sha256.to_str().ok_or_else(|| "case SHA-256 must be ASCII".into())
        .and_then(|sha256| write_original_limits(Path::new(path), sha256, io::stdout().lock()));
    if let Err(error) = result {
        eprintln!("{error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
