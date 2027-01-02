use super::*;

fn invoke(
    args: &[&str],
    env: impl Fn(&str) -> Option<OsString>,
    start: impl FnOnce(Config<'_>),
) -> (u8, String, String) {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let status = run(args, env, &mut out, &mut err, start);
    (
        status,
        String::from_utf8(out).unwrap(),
        String::from_utf8(err).unwrap(),
    )
}

fn no_start(_: Config<'_>) {
    panic!("start called before successful parsing");
}

fn rejected_with(args: &[&str], env: impl Fn(&str) -> Option<OsString>, expected: &str) -> String {
    let (status, out, err) = invoke(args, env, no_start);
    assert_eq!(status, 2, "{args:?}: {err}");
    assert!(out.is_empty(), "{args:?}: {out}");
    assert_eq!(err.lines().count(), 1, "{args:?}: {err}");
    assert!(err.contains(expected), "{args:?}: {err}");
    assert!(
        err.strip_suffix('\n')
            .unwrap()
            .chars()
            .all(|c| !c.is_control()),
        "{err:?}"
    );
    err
}

#[test]
fn invalid_input_never_starts() {
    for (args, expected) in [
        (
            &["serve", "--http_bind", "127.0.0.1:8080"][..],
            "unknown option \"--http_bind\"",
        ),
        (
            &["serve-ds1214", "--http_bind", "127.0.0.1:8080"],
            "unknown option \"--http_bind\"",
        ),
        (
            &["serve", "--http-bind"],
            "missing value for \"--http-bind\"",
        ),
        (
            &["serve", "--model-dir", "--http-bind", "localhost:8080"],
            "missing value for \"--model-dir\"",
        ),
        (
            &["serve", "--max-seq", "eight"],
            "invalid value for \"--max-seq\"",
        ),
        (&["serve", "--max-seq", "0"], "positive sequence length"),
        (&["serve", "--tp", "5"], "size from 1 to 4"),
        (&["serve", "--tp=1"], "unknown option \"--tp\""),
        (&["serve", "--tp", "2", "--port", "65536"], "\"--port\""),
        (&["serve", "--http-bind", "localhost"], "\"--http-bind\""),
        (
            &["serve", "--http-bind", "999.999.999.999:8000"],
            "\"--http-bind\"",
        ),
        (&["serve", "--http-bind", "[::1]:bad"], "\"--http-bind\""),
        (&["serve", "--http-bind", ":8080"], "\"--http-bind\""),
        (&["serve", "--draft-dir", ""], "\"--draft-dir\""),
        (&["serve", "--potato\n\x1b"], "unknown option at argument 2"),
        (&["serv\n\x1b"], "unknown mode at argument 1"),
        (
            &["serve", "--no-dspark"],
            "option \"--no-dspark\" is not used by serve",
        ),
        (&["serve", "1,2"], "unexpected argument 2"),
        (&["longctx", "--prompt", "1,2"], "\"--prompt\" is not used"),
        (&["rdma-bench4", "1,2"], "unexpected argument 2"),
        (&["bench1", "1,broken,2"], "invalid prompt at argument 2"),
        (&["bench1", "--prompt", "1,,3"], "\"--prompt\""),
        (&["ds1214-parity", "--layers", ","], "\"--layers\""),
        (
            &["ds1214-tp4", "--topo", "swich"],
            "expected switch or ring",
        ),
    ] {
        rejected_with(args, |_| None, expected);
    }
    for (mode, first_bad_rank) in [
        ("tp2", "2"),
        ("tp3", "3"),
        ("tp4", "4"),
        ("rdma-test3", "3"),
        ("rdma-bench4", "4"),
        ("ds1214-tp4", "4"),
        ("serve-ds1214", "4"),
    ] {
        rejected_with(&[mode, "--rank", first_bad_rank], |_| None, "\"--rank\"");
    }
}

#[test]
fn exact_reuse_is_opt_in_for_muse_serve_only() {
    starts(&["serve"], |cfg| assert!(!cfg.exact_reuse));
    starts(&["serve", "--exact-reuse"], |cfg| assert!(cfg.exact_reuse));
    starts(&["serve", "--tp", "2", "--exact-reuse"], |cfg| assert!(cfg.exact_reuse));
    rejected_with(&["serve-ds1214", "--exact-reuse"], |_| None, "\"--exact-reuse\"");
    rejected_with(&["serve", "--exact-reuse=false"], |_| None, "\"--exact-reuse\"");
    let (status, out, err) = invoke(&["serve", "--help"], |_| None, no_start);
    assert_eq!(status, 0);
    assert!(err.is_empty());
    assert!(out.contains("concurrent answers can differ. Cannot be used with --saguaro-addr (default: fast reuse)"));
}

#[test]
fn shared_prefix_cache_is_an_explicit_muse_serve_choice() {
    starts(&["serve"], |cfg| assert!(!cfg.share_prefix_cache));
    starts(&["serve", "--share-prefix-cache", "--exact-reuse"], |cfg| {
        assert!(cfg.share_prefix_cache && cfg.exact_reuse);
    });
    rejected_with(&["serve-ds1214", "--share-prefix-cache"], |_| None, "\"--share-prefix-cache\"");
    rejected_with(&["serve", "--share-prefix-cache=false"], |_| None, "\"--share-prefix-cache\"");
    let (status, out, err) = invoke(&["serve", "--help"], |_| None, no_start);
    assert_eq!(status, 0);
    assert!(err.is_empty());
    assert!(out.contains("anyone who can reach the server may learn whether another caller sent a matching prefix"));
}

#[test]
fn exact_reuse_rejects_saguaro_before_startup() {
    for args in [
        &["serve", "--exact-reuse", "--saguaro-addr", "127.0.0.1"][..],
        &["serve", "--tp", "2", "--saguaro-addr", "127.0.0.1", "--exact-reuse"],
    ] {
        rejected_with(args, |_| None, "cannot be used with --saguaro-addr");
    }
    starts(&["serve", "--saguaro-addr", "127.0.0.1"], |cfg| {
        assert_eq!(cfg.sag_addr, Some("127.0.0.1"));
    });
}

#[test]
fn diagnostics_do_not_echo_rejected_values() {
    for value in [
        "192.0.2.19:not-a-port",
        "operator.example.invalid",
        "/synthetic/private/path",
    ] {
        let cases = [
            (
                &["serve", "--http-bind", value][..],
                "invalid value for \"--http-bind\"",
            ),
            (
                &["serve", &format!("--unknown={value}")],
                "unknown option \"--unknown\"",
            ),
            (
                &["serve", &format!("--{value}")],
                "unknown option at argument 2",
            ),
            (&["serve", value], "unexpected argument 2"),
            (
                &["bench1", &format!("1,{value}")],
                "invalid prompt at argument 2",
            ),
            (&["help", value], "unknown mode at argument 2"),
        ];
        for (args, reason) in cases {
            assert!(!rejected_with(args, |_| None, reason).contains(value));
        }
        let err = rejected_with(
            &["serve", "--tp", "2"],
            |name| (name == "FUEGO_ADDR").then(|| value.into()),
            "invalid FUEGO_ADDR",
        );
        assert!(!err.contains(value));
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        let err = rejected_with(
            &["serve"],
            |name| {
                (name == "FUEGO_MODEL_DIR")
                    .then(|| OsString::from_vec(b"\xffsynthetic-private".to_vec()))
            },
            "invalid FUEGO_MODEL_DIR: expected UTF-8",
        );
        assert!(!err.contains("synthetic-private"));
    }
}

#[test]
fn conditional_options_require_their_consumer() {
    for (flag, val) in [
        ("--addr", "127.0.0.1"),
        ("--port", "1234"),
        ("--dev0", "rdma0"),
        ("--dev1", "rdma1"),
        ("--gid0", "2"),
        ("--gid1", "4"),
    ] {
        for tp in ["1", "3", "4"] {
            rejected_with(
                &["serve", flag, val, "--tp", tp],
                |_| None,
                &format!("{flag:?} requires --tp 2"),
            );
        }
    }
    for (flag, val) in [
        ("--saguaro-port", "1234"),
        ("--saguaro-dev0", "rdma0"),
        ("--saguaro-dev1", "rdma1"),
        ("--saguaro-gid0", "2"),
        ("--saguaro-gid1", "4"),
    ] {
        for mode in ["serve", "tp2"] {
            rejected_with(
                &[mode, flag, val],
                |_| None,
                &format!("{flag:?} requires --saguaro-addr"),
            );
        }
        rejected_with(
            &["tp2", flag, val, "--rank", "1"],
            |_| None,
            &format!("{flag:?} requires --rank 0"),
        );
    }
    rejected_with(
        &["tp2", "--saguaro-addr", "127.0.0.1", "--rank", "1"],
        |_| None,
        "\"--saguaro-addr\" requires --rank 0",
    );
    for rank in ["1", "2", "3"] {
        rejected_with(
            &[
                "serve-ds1214",
                "--http-bind",
                "127.0.0.1:8080",
                "--rank",
                rank,
            ],
            |_| None,
            "\"--http-bind\" requires --rank 0",
        );
    }
}

#[test]
fn help_never_starts_or_reads_configuration() {
    let no_env = |_: &str| panic!("help read an environment variable");
    let (status, out, err) = invoke(&[], no_env, no_start);
    assert_eq!(status, 2);
    assert!(out.is_empty());
    assert!(err.starts_with("Usage: fuego <MODE>"));
    for help in ["-h", "--help", "help"] {
        let (status, out, err) = invoke(&[help], no_env, no_start);
        assert_eq!(status, 0);
        assert!(out.starts_with("Usage: fuego <MODE>"));
        assert!(err.is_empty());
        for name in [
            "bench1",
            "longctx",
            "tp2",
            "tp3",
            "tp4",
            "saguaro-worker",
            "serve",
            "rdma-test3",
            "rdma-bench4",
            "ds1214-parity",
            "ds1214-tp4",
            "serve-ds1214",
        ] {
            for args in [
                [help, name, "--unrecognized"],
                [name, "--unrecognized", help],
            ] {
                let (status, out, err) = invoke(&args, no_env, no_start);
                assert_eq!(status, 0, "{args:?}: {err}");
                assert!(out.starts_with(&format!("Usage: fuego {name} ")));
                assert!(err.is_empty());
                assert_eq!(
                    out.contains("--http-bind"),
                    matches!(name, "serve" | "serve-ds1214")
                );
            }
        }
    }
}

#[test]
fn help_shows_the_same_defaults_as_startup() {
    fn check_help(mode: Mode, expected: &[(&str, String)]) {
        let (status, out, err) = invoke(&[mode.name(), "--help"], |_| None, no_start);
        assert_eq!(status, 0, "{err}");
        for (name, value) in expected {
            let suffix = format!(" (default: {value})");
            assert!(
                out.lines().any(|line| {
                    line.trim_start()
                        .strip_prefix(name)
                        .is_some_and(|rest| rest.starts_with([' ', ',']) && rest.ends_with(&suffix))
                }),
                "{name} lacks {suffix:?} in {out}"
            );
        }
    }

    let c = Config::new(Serve);
    check_help(
        Serve,
        &[
            ("--model-dir", c.model_dir.into_owned()),
            ("--draft-dir", c.draft_dir.into_owned()),
            ("--tp", c.tp_size.to_string()),
            ("--max-seq", c.max_seq.to_string()),
            ("--http-bind", c.http_bind.unwrap().to_string()),
            ("--addr", c.addr.into_owned()),
            ("--port", c.port.to_string()),
            ("--dev0", c.dev0.to_string()),
            ("--gid0", c.gid0.to_string()),
            ("--dev1", c.dev1.to_string()),
            ("--gid1", c.gid1.to_string()),
            (
                "--saguaro-addr",
                c.sag_addr.unwrap_or("disabled").to_string(),
            ),
            ("--saguaro-port", c.sag_port.to_string()),
            ("--saguaro-dev0", c.sag_dev0.to_string()),
            ("--saguaro-gid0", c.sag_gid0.to_string()),
            ("--saguaro-dev1", c.sag_dev1.to_string()),
            ("--saguaro-gid1", c.sag_gid1.to_string()),
        ],
    );

    let c = Config::new(DsTp4);
    check_help(
        DsTp4,
        &[
            ("--rank", c.rank.to_string()),
            ("--tokens", c.n_gen.to_string()),
            ("--topo", c.topo.to_string()),
            ("--prompt", format!("{:?}", c.prompt)),
            (
                "--no-dspark",
                if c.use_dspark { "enabled" } else { "disabled" }.to_string(),
            ),
            (
                "--no-engram",
                if c.use_engram { "enabled" } else { "disabled" }.to_string(),
            ),
        ],
    );
    let c = Config::new(DsParity);
    check_help(
        DsParity,
        &[
            ("--layers", format!("{:?}", c.layers)),
            ("--out-bin", c.out_bin.unwrap_or("none").to_string()),
        ],
    );
}

fn starts(args: &[&str], check: impl FnOnce(Config<'_>)) {
    let mut started = false;
    let (status, out, err) = invoke(
        args,
        |_| None,
        |cfg| {
            started = true;
            check(cfg);
        },
    );
    assert_eq!(status, 0, "{args:?}: {err}");
    assert!(
        started && out.is_empty() && err.is_empty(),
        "{args:?}: {out} {err}"
    );
}

#[test]
fn readme_server_and_worker_commands_keep_their_values() {
    // Arguments from the README's Muse and DeepSeek launch examples.
    let muse = "/path/to/muse-glimmer-1.5-nvfp4";
    let draft = "/path/to/muse-glimmer-1.5-dflash2";
    let bind = "0.0.0.0:18080";
    for (tp, transport) in [
        ("1", &[][..]),
        ("2", &["--addr", "10.0.0.11", "--port", "29500"]),
        ("4", &[]),
    ] {
        let mut args = vec![
            "serve",
            "--tp",
            tp,
            "--model-dir",
            muse,
            "--draft-dir",
            draft,
        ];
        args.extend(transport);
        args.extend(["--max-seq", "36864", "--http-bind", bind]);
        starts(&args, |c| {
            assert_eq!(c.mode, Serve);
            assert_eq!(
                (c.rank, c.tp_size, c.max_seq),
                (0, tp.parse().unwrap(), 36864)
            );
            assert_eq!(
                (c.model_dir.as_ref(), c.draft_dir.as_ref(), c.http_bind),
                (muse, draft, Some(bind))
            );
            if tp == "2" {
                assert_eq!((c.addr.as_ref(), c.port), ("10.0.0.11", 29500));
            }
        });
    }
    for (mode, name, transport) in [
        (Tp2, "tp2", &["--addr", "10.0.0.11", "--port", "29500"][..]),
        (Tp4, "tp4", &[][..]),
    ] {
        let mut args = vec![
            name,
            "--rank",
            "1",
            "--model-dir",
            muse,
            "--draft-dir",
            draft,
        ];
        args.extend(transport);
        args.extend(["--max-seq", "36864"]);
        starts(&args, |c| {
            assert_eq!(
                (c.mode, c.rank, c.max_seq, c.http_bind),
                (mode, 1, 36864, None)
            );
            assert_eq!((c.model_dir.as_ref(), c.draft_dir.as_ref()), (muse, draft));
            if mode == Tp2 {
                assert_eq!((c.addr.as_ref(), c.port), ("10.0.0.11", 29500));
            }
        });
    }
    for (rank, directory) in [
        ("0", "/models/deepseek-1214-tp4/r0"),
        ("1", "/models/deepseek-1214-tp4/r1"),
        ("2", "/models/deepseek-1214-tp4/r2"),
        ("3", "/models/deepseek-1214-tp4/r3"),
    ] {
        let mut args = vec![
            "serve-ds1214",
            "--model-dir",
            directory,
            "--rank",
            rank,
            "--topo",
            "switch",
            "--max-seq",
            "36864",
        ];
        if rank == "0" {
            args.extend(["--http-bind", bind]);
        }
        starts(&args, |c| {
            assert_eq!(
                (c.mode, c.rank, c.model_dir.as_ref(), c.topo, c.max_seq),
                (ServeDs, rank.parse().unwrap(), directory, "switch", 36864)
            );
            assert_eq!(c.http_bind, (rank == "0").then_some(bind));
            assert!(c.use_engram && c.use_dspark);
        });
    }
}

#[test]
fn default_bind_and_exposure_depend_on_the_listener_address() {
    for mode in ["serve", "serve-ds1214"] {
        starts(&[mode], |c| assert_eq!(c.http_bind, Some("127.0.0.1:8080")));
        for addr in [
            "localhost:0",
            "[::1]:8080",
            "127.42.0.1:8080",
            "0.0.0.0:8080",
            "[::]:8080",
            "192.0.2.1:8080",
        ] {
            starts(&[mode, "--http-bind", addr], |c| {
                assert_eq!(c.http_bind, Some(addr))
            });
        }
    }
    let all = "port 8080 on all network interfaces";
    let one = "port 8080 on one network interface (address not logged)";
    let warning = "Warning: no login, no TLS, reachable from the network.";
    let mut failures = Vec::new();
    for (addr, endpoint, expected_warning) in [
        ("127.0.0.1:8080", "http://127.0.0.1:8080", None),
        ("[::1]:8080", "http://[::1]:8080", None),
        (
            "[::ffff:127.0.0.1]:8080",
            "http://[::ffff:127.0.0.1]:8080",
            None,
        ),
        ("0.0.0.0:8080", all, Some(warning)),
        ("[::]:8080", all, Some(warning)),
        ("[::ffff:0.0.0.0]:8080", all, Some(warning)),
        ("10.254.253.252:8080", one, Some(warning)),
        ("[fd00::254]:8080", one, Some(warning)),
        ("[::ffff:10.254.253.252]:8080", one, Some(warning)),
    ] {
        let addr: SocketAddr = addr.parse().unwrap();
        let actual = http_listener_start(addr);
        if (actual.0.as_str(), actual.1) != (endpoint, expected_warning) {
            failures.push(format!("{addr}: {actual:?}"));
        }
    }
    assert!(failures.is_empty(), "unexpected startup log: {failures:?}");
}

#[tokio::test]
async fn http_preflight_accepts_ipv4_spellings_that_can_bind() {
    // Port zero exercises the same address resolution without reserving a fixed port.
    for host in ["127.0.0.01", "127.1", "127.0.1", "2130706433"] {
        let address = format!("{host}:0");
        let listener = tokio::net::TcpListener::bind(address.as_str()).await.unwrap();
        assert_eq!(listener.local_addr().unwrap().ip(), Ipv4Addr::LOCALHOST);

        let address = format!("{host}:8080");
        for mode in ["serve", "serve-ds1214"] {
            starts(&[mode, "--http-bind", &address], |cfg| {
                assert_eq!(cfg.http_bind, Some(address.as_str()));
            });
        }
    }
}

#[test]
fn http_preflight_refuses_invalid_numeric_ipv4_and_keeps_hostnames() {
    for mode in ["serve", "serve-ds1214"] {
        for invalid in [
            "127.16777216:8080",
            "127.0.0.08:8080",
            "127.0.0.09:8080",
            "256.0.0.1:8080",
            "127.0.0.1.:8080",
            "127..1:8080",
            "127.0.0.0.1:8080",
            "4294967296:8080",
        ] {
            let err = rejected_with(
                &[mode, "--http-bind", invalid],
                |_| None,
                "invalid value for \"--http-bind\": expected an IP address or hostname with a numeric port",
            );
            assert!(!err.contains(invalid));
        }
        let hostname = "example.invalid.:8080";
        starts(&[mode, "--http-bind", hostname], |cfg| {
            assert_eq!(cfg.http_bind, Some(hostname));
        });
    }
}

#[test]
fn bench1_rejects_prompts_larger_than_its_draft_scratch_before_start() {
    let fits = "1,".repeat(1023) + "1";
    starts(&["bench1", "--prompt", &fits], |cfg| {
        assert_eq!(cfg.prompt.len(), 1024);
    });
    for len in [1025, 4097] {
        let oversized = "1,".repeat(len - 1) + "1";
        for args in [
            &["bench1", "--prompt", oversized.as_str(), "--tokens", "1"][..],
            &["bench1", oversized.as_str(), "--tokens", "1"],
        ] {
            let err = rejected_with(args, |_| None, "\"--prompt\": exceeds 1024 token limit");
            assert!(!err.contains(&oversized));
        }
    }
}

#[test]
fn bench1_generation_reserves_space_for_a_full_verification_block() {
    let prompt = "1,".repeat(1023) + "1";
    starts(&["bench1", "--prompt", &prompt, "--tokens", "3058"], |cfg| {
        assert_eq!(cfg.n_gen, 3058);
    });
    for tokens in ["3059", &usize::MAX.to_string()] {
        rejected_with(
            &["bench1", "--prompt", &prompt, "--tokens", tokens],
            |_| None,
            "\"--prompt\" and \"--tokens\" exceed the 4096-position context",
        );
    }
}

#[test]
fn muse_start_requires_space_for_the_startup_graph() {
    rejected_with(
        &["serve", "--tp", "2", "--max-seq", "1"],
        |_| None,
        "\"--max-seq\": startup requires at least 17 tokens",
    );
    for args in [
        &["serve", "--tp", "2"][..],
        &["serve"],
        &["serve", "--tp", "3"],
        &["serve", "--tp", "4"],
        &["tp2", "--rank", "1"],
        &["tp3", "--rank", "2"],
        &["tp4", "--rank", "3"],
    ] {
        let mut args = args.to_vec();
        args.extend(["--max-seq", "16"]);
        rejected_with(
            &args,
            |_| None,
            "\"--max-seq\": startup requires at least 17 tokens",
        );
        *args.last_mut().unwrap() = "17";
        starts(&args, |cfg| assert_eq!(cfg.max_seq, 17));
    }

    // DeepSeek has no Muse startup graph or fixed parity prompt.
    for mode in ["ds1214-tp4", "serve-ds1214"] {
        starts(&[mode, "--max-seq", "1"], |cfg| assert_eq!(cfg.max_seq, 1));
    }
}

#[test]
fn ranked_muse_help_describes_the_coordinator_and_each_transport() {
    for (mode, transport) in [
        ("tp2", "RDMA: rank 0 listens at --addr/--port; rank 1 connects."),
        ("tp3", "RDMA: rank 0 is the hub; FUEGO_HUB_IP1 and FUEGO_HUB_IP2 select its link addresses."),
        ("tp4", "RDMA: switch full mesh; FUEGO_TP4_IPS supplies the rank IP list."),
    ] {
        let (status, out, err) = invoke(&[mode, "--help"], |_| None, no_start);
        assert_eq!(status, 0, "{err}");
        for expected in [
            "Positional TOKEN_IDS and the prompt and generation options require --rank 0.",
            "--prompt TOKEN_IDS  Comma-separated token IDs (rank 0 only)",
            "--tokens, --n-gen N  Positive generation token count (rank 0 only)",
            "--draft-dir PATH  Draft model directory (used by rank 0; overrides FUEGO_DRAFT_DIR)",
            "--max-seq N  Maximum sequence length (at least 17 for startup)",
            transport,
        ] {
            assert!(out.contains(expected), "{mode} help missing {expected:?}");
        }
    }
}

#[test]
fn prompt_aliases_and_saguaro_values_reach_start() {
    for name in ["bench1", "tp2", "tp3", "tp4", "ds1214-tp4"] {
        starts(
            &[
                name, "--prompt", "4", "1, 2,3", "--tokens", "5", "--n-gen", "1",
            ],
            |c| {
                assert_eq!((c.prompt.as_ref(), c.n_gen), (&[1, 2, 3][..], 1));
            },
        );
    }
    for name in ["bench1", "tp2", "tp3", "tp4", "ds1214-tp4"] {
        for flag in ["--tokens", "--n-gen"] {
            rejected_with(
                &[name, flag, "0"],
                |_| None,
                "expected a positive token count",
            );
        }
    }
    starts(
        &[
            "ds1214-parity",
            "--layers",
            "3, 5",
            "1,2",
            "--out-bin",
            "help",
        ],
        |c| {
            assert_eq!(
                (c.layers.as_ref(), c.prompt.as_ref(), c.out_bin),
                (&[3, 5][..], &[1, 2][..], Some("help"))
            );
        },
    );
    starts(
        &[
            "serve-ds1214",
            "--topo",
            "ring",
            "--no-dspark",
            "--no-engram",
        ],
        |c| {
            assert_eq!((c.topo, c.use_dspark, c.use_engram), ("ring", false, false));
        },
    );
    starts(
        &[
            "serve",
            "--dev0",
            "rail0",
            "--dev1",
            "rail1",
            "--gid0",
            "2",
            "--gid1",
            "4",
            "--tp",
            "2",
            "--saguaro-dev0",
            "s0",
            "--saguaro-dev1",
            "s1",
            "--saguaro-port",
            "9999",
            "--saguaro-gid0",
            "5",
            "--saguaro-gid1",
            "6",
            "--saguaro-addr",
            "192.0.2.1",
        ],
        |c| {
            assert_eq!((c.dev0, c.dev1, c.gid0, c.gid1), ("rail0", "rail1", 2, 4));
            assert_eq!(
                (c.sag_addr, c.sag_port, c.sag_dev0, c.sag_dev1, c.sag_gid0, c.sag_gid1),
                (Some("192.0.2.1"), 9999, "s0", "s1", 5, 6)
            );
        },
    );
}

#[test]
fn rdma_gid_and_port_ranges_are_checked_before_start() {
    for flag in ["--gid0", "--gid1", "--saguaro-gid0", "--saguaro-gid1"] {
        rejected_with(
            &["tp2", "--saguaro-addr", "192.0.2.1", flag, "-1"],
            |_| None,
            flag,
        );
    }
    for flag in ["--port", "--saguaro-port"] {
        rejected_with(
            &["tp2", "--saguaro-addr", "192.0.2.1", flag, "0"],
            |_| None,
            flag,
        );
    }
}

#[test]
fn transport_preflight_follows_the_mode_and_rank() {
    for (name, args, bad) in [
        (
            "FUEGO_TP4_IPS",
            &["serve", "--tp", "4"][..],
            "192.0.2.1,192.0.2.2,192.0.2.3",
        ),
        (
            "FUEGO_TP4_IPS",
            &["tp4", "--rank", "3"],
            "192.0.2.1,192.0.2.2,192.0.2.3,192.0.2.4,192.0.2.5",
        ),
        (
            "FUEGO_TP4_IPS",
            &["rdma-bench4"],
            "not-ipv4,192.0.2.2,192.0.2.3,192.0.2.4",
        ),
        (
            "FUEGO_TP4_DEVS",
            &["ds1214-tp4", "--topo", "ring", "--rank", "3"],
            "d0:d1,d2:d3,d4:d5,d6:d7:d8",
        ),
        (
            "FUEGO_TP4_DEVS",
            &["serve-ds1214", "--rank", "3"],
            "d0:d1,d2:d3,d4:d5,:d7",
        ),
        ("FUEGO_TP4_GID", &["ds1214-tp4"], "not-an-integer"),
        ("FUEGO_HUB_IP1", &["serve", "--tp", "3"], "not-ipv4"),
        ("FUEGO_HUB_IP2", &["serve", "--tp", "3"], "not-ipv4"),
    ] {
        rejected_with(args, |var| (var == name).then(|| bad.into()), name);
    }
    for mode in ["rdma-bench4", "ds1214-tp4", "serve-ds1214"] {
        for (rank, devices) in [("0", "d0:d1"), ("2", "ignored,,d0:d1")] {
            let mut started = false;
            let (code, _, err) = invoke(
                &[mode, "--rank", rank],
                |var| (var == "FUEGO_TP4_DEVS").then(|| devices.into()),
                |_| started = true,
            );
            assert_eq!(code, 0, "{err}");
            assert!(started);
        }
        rejected_with(
            &[mode, "--rank", "3"],
            |var| (var == "FUEGO_TP4_DEVS").then(|| "d0:d1".into()),
            "expected a DEVICE:DEVICE pair for this rank",
        );
        rejected_with(
            &[mode],
            |var| (var == "FUEGO_TP4_GID").then(|| "-1".into()),
            "expected a nonnegative GID index",
        );
    }
    for mode in ["tp3", "rdma-test3"] {
        for (rank, used, unused) in [
            ("1", "FUEGO_HUB_IP1", "FUEGO_HUB_IP2"),
            ("2", "FUEGO_HUB_IP2", "FUEGO_HUB_IP1"),
        ] {
            let args = [mode, "--rank", rank];
            rejected_with(
                &args,
                |name| (name == used).then(|| "not-ipv4".into()),
                used,
            );
            let mut started = false;
            let (code, _, err) = invoke(
                &args,
                |name| match name {
                    n if n == used => Some("192.0.2.1".into()),
                    n if n == unused => panic!("read transport env that rank {rank} does not use"),
                    _ => None,
                },
                |_| started = true,
            );
            assert_eq!(code, 0, "{err}");
            assert!(started);
        }
    }
}

#[test]
fn tp4_preflight_checks_only_rank_used_addresses() {
    let topologies: &[(&str, &[(usize, usize)])] = &[
        ("ring", &[(0usize, 1usize), (1, 2), (2, 3), (0, 3)]),
        (
            "switch",
            &[(0usize, 1usize), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
        ),
    ];
    for (topo, edges) in topologies {
        for rank in 0..4 {
            let used: Vec<usize> = edges
                .iter()
                .filter_map(|&(lo, hi)| (rank == lo || rank == hi).then_some(lo))
                .collect();
            for bad_index in used.iter().copied() {
                let mut ips = ["192.0.2.1", "192.0.2.2", "192.0.2.3", "192.0.2.4"];
                ips[bad_index] = "not-an-ipv4";
                let value = ips.join(",");
                let args = ["rdma-bench4", "--topo", topo, "--rank", &rank.to_string()];
                let err = rejected_with(
                    &args,
                    |name| (name == "FUEGO_TP4_IPS").then(|| value.clone().into()),
                    "FUEGO_TP4_IPS",
                );
                assert!(!err.contains("not-an-ipv4"), "{err}");
            }
            for unused in (0..4).filter(|index| !used.contains(index)) {
                let mut ips = ["192.0.2.1", "192.0.2.2", "192.0.2.3", "192.0.2.4"];
                ips[unused] = "unused-entry";
                let value = ips.join(",");
                let args = ["rdma-bench4", "--topo", topo, "--rank", &rank.to_string()];
                let mut started = false;
                let (status, _, err) = invoke(
                    &args,
                    |name| (name == "FUEGO_TP4_IPS").then(|| value.clone().into()),
                    |_| started = true,
                );
                assert_eq!(status, 0, "{err}");
                assert!(started);
            }
        }
    }
}

#[test]
fn worker_ranks_reject_ignored_benchmark_inputs_and_long_prompts() {
    for (mode, ranks) in [
        ("tp2", &["1"][..]),
        ("tp3", &["1", "2"][..]),
        ("tp4", &["1", "2", "3"][..]),
    ] {
        for rank in ranks {
            for flag in ["--prompt", "--tokens"] {
                let err = rejected_with(
                    &[mode, flag, "1", "--rank", rank],
                    |_| None,
                    "requires --rank 0",
                );
                assert!(!err.contains("1"), "{err}");
            }
            let err = rejected_with(
                &[mode, "1,2,3", "--rank", rank],
                |_| None,
                "token list requires --rank 0",
            );
            assert!(!err.contains("1,2,3"), "{err}");
        }
    }
    let prompt_2048 = std::iter::repeat_n("1", 2048).collect::<Vec<_>>().join(",");
    let prompt_2049 = std::iter::repeat_n("1", 2049).collect::<Vec<_>>().join(",");
    for mode in ["tp2", "tp3", "tp4"] {
        let args = [mode, "--prompt", prompt_2048.as_str(), "--rank", "0"];
        let mut started = false;
        let (status, _, err) = invoke(&args, |_| None, |_| started = true);
        assert_eq!(status, 0, "{err}");
        assert!(started);
        let args = [mode, "--prompt", prompt_2049.as_str(), "--rank", "0"];
        let err = rejected_with(&args, |_| None, "prompt exceeds 2048 token limit");
        assert!(!err.contains(&prompt_2049), "{err}");
    }
}

#[test]
fn environment_is_checked_only_when_used() {
    for (args, var, invalid) in [
        (&["bench1"][..], "FUEGO_MODEL_DIR", ""),
        (&["longctx"], "FUEGO_DRAFT_DIR", ""),
        (&["serve", "--tp", "2"], "FUEGO_ADDR", "bad\naddr"),
    ] {
        rejected_with(args, |name| (name == var).then(|| invalid.into()), var);
    }
    for (mode, rank) in [("tp2", "1"), ("tp3", "2"), ("tp4", "3")] {
        let mut started = false;
        let (code, _, err) = invoke(
            &[mode, "--rank", rank],
            |name| {
                assert_ne!(
                    name, "FUEGO_DRAFT_DIR",
                    "worker should not read the draft fallback"
                );
                None
            },
            |_| started = true,
        );
        assert_eq!(code, 0, "{err}");
        assert!(started);
    }
    for mode in ["tp2", "tp3", "tp4", "saguaro-worker"] {
        rejected_with(
            &[mode],
            |name| (name == "FUEGO_DRAFT_DIR").then(OsString::new),
            "FUEGO_DRAFT_DIR",
        );
    }
    let env = |name: &str| match name {
        "FUEGO_ADDR" => Some("192.0.2.5".into()),
        "FUEGO_MODEL_DIR" => Some("model".into()),
        "FUEGO_DRAFT_DIR" => Some("draft".into()),
        _ => panic!("unexpected environment lookup: {name}"),
    };
    let (status, _, err) = invoke(
        &["serve", "--tp", "2", "--model-dir", MODEL_DEFAULT],
        env,
        |c| {
            assert_eq!(
                (c.addr.as_ref(), c.model_dir.as_ref(), c.draft_dir.as_ref()),
                ("192.0.2.5", MODEL_DEFAULT, "draft")
            );
        },
    );
    assert_eq!(status, 0, "{err}");
    let (status, _, err) = invoke(
        &["serve"],
        |name| {
            assert_ne!(name, "FUEGO_ADDR");
            None
        },
        |_| {},
    );
    assert_eq!(status, 0, "{err}");
    let (status, _, err) = invoke(
        &["rdma-test3"],
        |name| {
            assert!(
                matches!(name, "FUEGO_HUB_IP1" | "FUEGO_HUB_IP2"),
                "unused environment lookup: {name}"
            );
            None
        },
        |_| {},
    );
    assert_eq!(status, 0, "{err}");
}
