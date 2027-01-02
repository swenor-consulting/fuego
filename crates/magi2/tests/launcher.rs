use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::PathBuf,
    process::Command,
};

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn launcher_notices_implicit_exact_projections_once() {
    let dir = std::env::temp_dir().join(format!("fuego-magi2-launcher-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let fixture = Fixture(dir);
    // Exercise the real launcher without contacting Sparks or waiting for the liveness check.
    for (name, body) in [
        ("ssh", "#!/bin/bash\nread -r first\ncat >/dev/null\nif [[ $first == 'set -e' ]]; then echo 123; fi\n"),
        ("sleep", "#!/bin/bash\nexit 0\n"),
    ] {
        let path = fixture.0.join(name);
        fs::write(&path, body).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    }
    let launcher = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/launch_4spark_serve.sh");
    let path = format!("{}:/usr/bin:/bin", fixture.0.display());
    for (i, (attention, projection, notice)) in [
        ("fp8", "unset PROJECTION_MODE", true),
        ("sol", "PROJECTION_MODE=", true),
        ("fp8", "PROJECTION_MODE=exact", false),
        ("sol", "PROJECTION_MODE=fp8", false),
        ("exact", "unset PROJECTION_MODE", false),
    ].into_iter().enumerate() {
        let cfg = fixture.0.join("config");
        fs::write(&cfg, format!("\
MAGI2_BIN=bin PACK_DIR=packs LOG_DIR=logs RING_FILE=ring MAX_ROWS=4
LAUNCH_DIAGNOSTICS_FILE=diagnostics-{i}
HOSTS=(local local local local) BINDS=(a b c d) WORKERS=(b c d)
ATTN_MODE={attention}
{projection}
")).unwrap();
        let output = Command::new("/bin/bash").arg(launcher).arg(cfg)
            .env_clear().env("PATH", &path).current_dir(&fixture.0).output().unwrap();
        assert!(output.status.success(), "{output:?}");
        let expected = if notice {
            format!("ATTN_MODE={attention} uses exact projections by default; set PROJECTION_MODE=fp8 to restore FP8 projections.\n")
        } else {
            String::new()
        };
        assert_eq!(String::from_utf8(output.stderr).unwrap(), expected);
    }
}
