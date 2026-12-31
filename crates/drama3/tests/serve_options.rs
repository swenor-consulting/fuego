use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fuego-drama3"))
        .args(args)
        .output()
        .expect("run fuego-drama3")
}

#[test]
fn serve_usage_errors_exit_two() {
    for (args, expected) in [
        (&["serve"][..], "needs --model-dir and --codec-dir"),
        (&["serve", "--unknown"][..], "unknown option \"--unknown\""),
        (&["serve", "--model-dir"][..], "missing value for \"--model-dir\""),
        (&["serve", "--model-dir", "m", "--codec-dir", "c", "--max-seq", "nope"][..], "invalid value for \"--max-seq\""),
    ] {
        let output = run(args);
        assert_eq!(output.status.code(), Some(2), "{args:?}: {}", String::from_utf8_lossy(&output.stderr));
        assert!(output.stdout.is_empty(), "{args:?}");
        assert!(String::from_utf8_lossy(&output.stderr).contains(expected), "{args:?}: {}", String::from_utf8_lossy(&output.stderr));
    }
}

#[test]
fn serve_help_exits_zero_without_loading_directories() {
    let cases: &[&[&str]] = &[
        &["serve", "--help"], &["serve", "-h"], &["serve", "help"],
        &["--help", "serve"], &["help", "serve"],
    ];
    for &args in cases {
        let output = run(args);
        assert_eq!(output.status.code(), Some(0), "{args:?}: {}", String::from_utf8_lossy(&output.stderr));
        assert!(String::from_utf8_lossy(&output.stdout).starts_with("Usage: fuego-drama3 serve "), "{args:?}");
        assert!(output.stderr.is_empty(), "{args:?}");
    }
}
