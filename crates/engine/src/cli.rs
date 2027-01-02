use std::borrow::Cow;
use std::ffi::OsString;
use std::io::Write;
use std::net::{Ipv4Addr, SocketAddr};
use std::str::FromStr;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Bench1,
    Longctx,
    Tp2,
    Tp3,
    Tp4,
    SaguaroWorker,
    Serve,
    RdmaTest3,
    RdmaBench4,
    DsParity,
    DsTp4,
    ServeDs,
}

use Mode::*;

const MODES: &[(Mode, &str, &str)] = &[
    (Bench1, "bench1", "Benchmark Muse on one Spark"),
    (Longctx, "longctx", "Run the Muse long-context benchmark"),
    (Tp2, "tp2", "Run the two-rank Muse benchmark or worker"),
    (Tp3, "tp3", "Run the three-rank Muse benchmark or worker"),
    (Tp4, "tp4", "Run the four-rank Muse benchmark or worker"),
    (
        SaguaroWorker,
        "saguaro-worker",
        "Run the Saguaro draft worker",
    ),
    (Serve, "serve", "Serve the Muse HTTP API"),
    (
        RdmaTest3,
        "rdma-test3",
        "Test the three-rank RDMA transport",
    ),
    (
        RdmaBench4,
        "rdma-bench4",
        "Benchmark the four-rank RDMA transport",
    ),
    (DsParity, "ds1214-parity", "Run DeepSeek 1214 parity checks"),
    (
        DsTp4,
        "ds1214-tp4",
        "Run the four-rank DeepSeek 1214 benchmark",
    ),
    (
        ServeDs,
        "serve-ds1214",
        "Serve DeepSeek 1214 or run a worker rank",
    ),
];

impl Mode {
    const fn bit(self) -> u16 {
        1 << self as u16
    }

    const fn ranked(self) -> usize {
        match self {
            Tp2 => 2,
            Tp3 | RdmaTest3 => 3,
            Tp4 | RdmaBench4 | DsTp4 | ServeDs => 4,
            _ => 0,
        }
    }

    fn name(self) -> &'static str {
        MODES[self as usize].1
    }

    fn uses(self, modes: u16) -> bool {
        self.bit() & modes != 0
    }

    fn is_muse_tp_benchmark(self) -> bool {
        matches!(self, Tp2 | Tp3 | Tp4)
    }

    fn has_muse_startup_graph(self) -> bool {
        self == Serve || self.is_muse_tp_benchmark()
    }
}

const MUSE: u16 = Bench1.bit()
    | Longctx.bit()
    | Tp2.bit()
    | Tp3.bit()
    | Tp4.bit()
    | SaguaroWorker.bit()
    | Serve.bit();
const DEEP: u16 = DsTp4.bit() | ServeDs.bit();
const TOKENS: u16 = Bench1.bit() | Tp2.bit() | Tp3.bit() | Tp4.bit() | DsTp4.bit();
const PROMPT: u16 = TOKENS | DsParity.bit();
const SEQ: u16 = Tp2.bit() | Tp3.bit() | Tp4.bit() | Serve.bit() | DEEP;
const RANK: u16 = Tp2.bit() | Tp3.bit() | Tp4.bit() | RdmaTest3.bit() | RdmaBench4.bit() | DEEP;
const HTTP: u16 = Serve.bit() | ServeDs.bit();
const RDMA: u16 = Tp2.bit() | SaguaroWorker.bit() | Serve.bit();
const SAGUARO: u16 = Tp2.bit() | Serve.bit();
const HTTP_DEFAULT: &str = "127.0.0.1:8080";
const MODEL_DEFAULT: &str = "./models/muse-glimmer-1.5-nvfp4";
const DRAFT_DEFAULT: &str = "./models/muse-glimmer-1.5-dflash2";
const ADDR_DEFAULT: &str = "127.0.0.1";
// Muse captures a 16-token block into KV positions 1 through 16 before
// serving requests or running parity checks, including on worker ranks.
const MUSE_STARTUP_MIN_SEQ: usize = 17;

#[derive(Debug)]
pub(crate) struct Config<'a> {
    pub mode: Mode,
    pub model_dir: Cow<'a, str>,
    pub draft_dir: Cow<'a, str>,
    pub prompt: Cow<'a, [u32]>,
    pub layers: Cow<'a, [usize]>,
    pub out_bin: Option<&'a str>,
    pub topo: &'a str,
    pub use_dspark: bool,
    pub use_engram: bool,
    pub exact_reuse: bool,
    pub share_prefix_cache: bool,
    pub n_gen: usize,
    pub tp_size: usize,
    pub rank: usize,
    pub max_seq: usize,
    pub http_bind: Option<&'a str>,
    pub addr: Cow<'a, str>,
    pub port: u16,
    pub dev0: &'a str,
    pub gid0: i32,
    pub dev1: &'a str,
    pub gid1: i32,
    pub sag_addr: Option<&'a str>,
    pub sag_port: u16,
    pub sag_dev0: &'a str,
    pub sag_gid0: i32,
    pub sag_dev1: &'a str,
    pub sag_gid1: i32,
}

impl Config<'_> {
    fn new(mode: Mode) -> Self {
        Self {
            mode,
            model_dir: MODEL_DEFAULT.into(),
            draft_dir: DRAFT_DEFAULT.into(),
            prompt: Cow::Borrowed(if mode.uses(DEEP | DsParity.bit()) {
                &[0, 954, 7963, 323, 11698, 373]
            } else {
                &[200000, 954, 7963, 323, 11698, 373]
            }),
            layers: Cow::Borrowed(&[0]),
            out_bin: None,
            topo: "switch",
            use_dspark: true,
            use_engram: true,
            exact_reuse: false,
            share_prefix_cache: false,
            n_gen: 128,
            tp_size: 1,
            rank: 0,
            max_seq: 16384,
            http_bind: mode.uses(HTTP).then_some(HTTP_DEFAULT),
            addr: ADDR_DEFAULT.into(),
            port: 29500,
            dev0: "rocep1s0f1",
            gid0: 3,
            dev1: "roceP2p1s0f1",
            gid1: 3,
            sag_addr: None,
            sag_port: 29600,
            sag_dev0: "rocep1s0f0",
            sag_gid0: 3,
            sag_dev1: "roceP2p1s0f0",
            sag_gid1: 3,
        }
    }

    fn uses_rdma_options(&self) -> bool {
        self.mode.uses(RDMA) && (self.mode != Serve || self.tp_size == 2)
    }

    fn uses_draft_env(&self) -> bool {
        self.mode.uses(MUSE) && (!self.mode.is_muse_tp_benchmark() || self.rank == 0)
    }

    fn serves_http(&self) -> bool {
        self.mode.uses(HTTP) && self.rank == 0
    }
}

#[derive(Clone, Copy)]
enum Requirement {
    None,
    Http,
    Rdma,
    Saguaro,
    SaguaroAddr,
    ExactReuse,
}

impl Requirement {
    fn check(self, cfg: &Config<'_>) -> Result<(), &'static str> {
        match self {
            Self::Http if !cfg.serves_http() => Err("requires --rank 0"),
            Self::Rdma if !cfg.uses_rdma_options() => Err("requires --tp 2 in serve mode"),
            Self::Saguaro | Self::SaguaroAddr if cfg.mode == Tp2 && cfg.rank != 0 => {
                Err("requires --rank 0 in tp2 mode")
            }
            Self::SaguaroAddr if cfg.sag_addr.is_none() => Err("requires --saguaro-addr"),
            Self::ExactReuse if cfg.sag_addr.is_some() => Err("cannot be used with --saguaro-addr"),
            _ => Ok(()),
        }
    }
}

type SetOption = for<'a> fn(&mut Config<'a>, &'a str) -> Result<(), &'static str>;
type WriteDefault = fn(&Config<'_>, &mut dyn Write) -> std::io::Result<()>;

struct OptionSpec {
    names: &'static [&'static str],
    value: Option<&'static str>,
    modes: u16,
    requirement: Requirement,
    help: &'static str,
    set: SetOption,
    write_default: WriteDefault,
}

// One entry per option (aliases share an entry), used for parsing and help.
macro_rules! options {
    ($( $names:expr, $value:expr, $modes:expr, $requires:ident, $help:expr,
        $set:expr, $fmt:literal, |$cfg:ident| $default:expr; )+) => {
        const OPTIONS: &[OptionSpec] = &[$(OptionSpec {
            names: $names, value: $value, modes: $modes, requirement: Requirement::$requires,
            help: $help, set: $set,
            write_default: |$cfg, out| writeln!(out, concat!(" (default: ", $fmt, ")"), $default),
        }),+];
    };
}

options! {
    &["--model-dir"], Some("PATH"), MUSE | DEEP | DsParity.bit(), None, "Model directory (overrides FUEGO_MODEL_DIR)",
        |c, v| { c.model_dir = v.into(); Ok(()) }, "{}", |c| c.model_dir;
    &["--draft-dir"], Some("PATH"), MUSE, None, "Draft model directory (overrides FUEGO_DRAFT_DIR)",
        |c, v| { c.draft_dir = v.into(); Ok(()) }, "{}", |c| c.draft_dir;
    &["--prompt"], Some("TOKEN_IDS"), PROMPT, None, "Comma-separated token IDs",
        |c, v| { c.prompt = csv(v)?.into(); Ok(()) }, "{:?}", |c| c.prompt;
    &["--layers"], Some("LAYER_IDS"), DsParity.bit(), None, "Comma-separated layer indices",
        |c, v| { c.layers = csv(v)?.into(); Ok(()) }, "{:?}", |c| c.layers;
    &["--out-bin"], Some("PATH"), DsParity.bit(), None, "Write the parity output to this file",
        |c, v| { c.out_bin = Some(v); Ok(()) }, "{}", |c| c.out_bin.unwrap_or("none");
    &["--topo"], Some("switch|ring"), DEEP | RdmaBench4.bit(), None, "Four-rank RDMA topology",
        |c, v| match v { "ring" | "switch" => { c.topo = v; Ok(()) }, _ => Err("expected switch or ring") },
        "{}", |c| c.topo;
    &["--no-dspark"], None, DEEP, None, "Disable DSpark speculation",
        |c, _| { c.use_dspark = false; Ok(()) }, "{}", |c| if c.use_dspark { "enabled" } else { "disabled" };
    &["--no-engram"], None, DEEP, None, "Disable Engram",
        |c, _| { c.use_engram = false; Ok(()) }, "{}", |c| if c.use_engram { "enabled" } else { "disabled" };
    &["--tokens", "--n-gen"], Some("N"), TOKENS, None, "Positive generation token count",
        |c, v| { c.n_gen = bounded(v, 1.., "expected a positive token count")?; Ok(()) }, "{}", |c| c.n_gen;
    &["--tp"], Some("N"), Serve.bit(), None, "Muse tensor-parallel size (1–4)",
        |c, v| { c.tp_size = bounded(v, 1..=4, "expected a size from 1 to 4")?; Ok(()) }, "{}", |c| c.tp_size;
    &["--exact-reuse"], None, Serve.bit(), ExactReuse, "Exact reuse: match a fresh read for one greedy Muse request at a time by reusing only whole 1024-token chunks written on their own. Conversations without a full matching chunk are read again. Other prefill chunk sizes disable reuse; concurrent answers can differ. Cannot be used with --saguaro-addr",
        |c, _| { c.exact_reuse = true; Ok(()) }, "{}", |c| if c.exact_reuse { "exact reuse" } else { "fast reuse" };
    &["--share-prefix-cache"], None, Serve.bit(), None, "Allow unsalted Muse requests to reuse prefixes across slots; anyone who can reach the server may learn whether another caller sent a matching prefix",
        |c, _| { c.share_prefix_cache = true; Ok(()) }, "{}", |c| c.share_prefix_cache;
    &["--rank"], Some("N"), RANK, None, "Zero-based rank",
        |c, v| { c.rank = bounded(v, 0..c.mode.ranked(), "rank is outside this mode's rank count")?; Ok(()) }, "{}", |c| c.rank;
    &["--max-seq"], Some("N"), SEQ, None, "Maximum sequence length",
        |c, v| { c.max_seq = bounded(v, 1.., "expected a positive sequence length")?; Ok(()) }, "{}", |c| c.max_seq;
    &["--http-bind"], Some("HOST:PORT"), HTTP, Http, "HTTP listener address (rank 0 only)",
        |c, v| { check_http_addr(v)?; c.http_bind = Some(v); Ok(()) }, "{}", |c| c.http_bind.unwrap_or("none");
    &["--addr"], Some("IPV4"), RDMA, Rdma, "RDMA address (serve: TP2 only; overrides FUEGO_ADDR)",
        |c, v| { check_ipv4(v)?; c.addr = v.into(); Ok(()) }, "{}", |c| c.addr;
    &["--port"], Some("PORT"), RDMA, Rdma, "RDMA port (serve: TP2 only)",
        |c, v| { c.port = rdma_port(v)?; Ok(()) }, "{}", |c| c.port;
    &["--dev0"], Some("DEVICE"), RDMA, Rdma, "RDMA rail 0 device (serve: TP2 only)",
        |c, v| { c.dev0 = v; Ok(()) }, "{}", |c| c.dev0;
    &["--gid0"], Some("INDEX"), RDMA, Rdma, "RDMA rail 0 GID index (serve: TP2 only)",
        |c, v| { c.gid0 = gid_index(v)?; Ok(()) }, "{}", |c| c.gid0;
    &["--dev1"], Some("DEVICE"), RDMA, Rdma, "RDMA rail 1 device (serve: TP2 only)",
        |c, v| { c.dev1 = v; Ok(()) }, "{}", |c| c.dev1;
    &["--gid1"], Some("INDEX"), RDMA, Rdma, "RDMA rail 1 GID index (serve: TP2 only)",
        |c, v| { c.gid1 = gid_index(v)?; Ok(()) }, "{}", |c| c.gid1;
    &["--saguaro-addr"], Some("IPV4"), SAGUARO, Saguaro, "Enable Saguaro at this address (tp2: rank 0 only)",
        |c, v| { check_ipv4(v)?; c.sag_addr = Some(v); Ok(()) }, "{}", |c| c.sag_addr.unwrap_or("disabled");
    &["--saguaro-port"], Some("PORT"), SAGUARO, SaguaroAddr, "Saguaro port (requires --saguaro-addr)",
        |c, v| { c.sag_port = rdma_port(v)?; Ok(()) }, "{}", |c| c.sag_port;
    &["--saguaro-dev0"], Some("DEVICE"), SAGUARO, SaguaroAddr, "Saguaro rail 0 device (requires --saguaro-addr)",
        |c, v| { c.sag_dev0 = v; Ok(()) }, "{}", |c| c.sag_dev0;
    &["--saguaro-gid0"], Some("INDEX"), SAGUARO, SaguaroAddr, "Saguaro rail 0 GID index (requires --saguaro-addr)",
        |c, v| { c.sag_gid0 = gid_index(v)?; Ok(()) }, "{}", |c| c.sag_gid0;
    &["--saguaro-dev1"], Some("DEVICE"), SAGUARO, SaguaroAddr, "Saguaro rail 1 device (requires --saguaro-addr)",
        |c, v| { c.sag_dev1 = v; Ok(()) }, "{}", |c| c.sag_dev1;
    &["--saguaro-gid1"], Some("INDEX"), SAGUARO, SaguaroAddr, "Saguaro rail 1 GID index (requires --saguaro-addr)",
        |c, v| { c.sag_gid1 = gid_index(v)?; Ok(()) }, "{}", |c| c.sag_gid1;
}

fn number<T: FromStr>(text: &str) -> Result<T, &'static str> {
    text.parse().map_err(|_| "expected an integer in range")
}

fn bounded<T: FromStr + PartialOrd>(
    text: &str,
    range: impl std::ops::RangeBounds<T>,
    error: &'static str,
) -> Result<T, &'static str> {
    let n = number(text)?;
    range.contains(&n).then_some(n).ok_or(error)
}

fn csv<T: FromStr>(text: &str) -> Result<Vec<T>, &'static str> {
    text.split(',')
        .map(|s| {
            s.trim()
                .parse()
                .map_err(|_| "expected a nonempty comma-separated list of integers in range")
        })
        .collect()
}

fn gid_index(value: &str) -> Result<i32, &'static str> {
    bounded(value, 0.., "expected a nonnegative GID index")
}

fn rdma_port(value: &str) -> Result<u16, &'static str> {
    bounded(value, 1.., "expected an RDMA port from 1 to 65535")
}

fn check_ipv4(text: &str) -> Result<(), &'static str> {
    text.parse::<Ipv4Addr>()
        .map(|_| ())
        .map_err(|_| "expected an IPv4 address")
}

fn valid_numeric_ipv4(host: &str) -> bool {
    fn number(label: &str) -> Option<u32> {
        let radix = if label.starts_with('0') { 8 } else { 10 };
        u32::from_str_radix(label, radix).ok()
    }

    // The system IPv4 parser accepts one to four components; all but the
    // last consume one byte each. The last fills the remaining bytes.
    let mut labels = host.rsplit('.');
    let Some(last) = labels.next().and_then(number) else {
        return false;
    };
    let mut prefix_bits = 0;
    for label in labels {
        prefix_bits += 8;
        if prefix_bits == u32::BITS || !number(label).is_some_and(|part| part <= 255) {
            return false;
        }
    }
    last.leading_zeros() >= prefix_bits
}

fn check_http_addr(text: &str) -> Result<(), &'static str> {
    if text.parse::<SocketAddr>().is_ok() {
        return Ok(());
    }
    if let Some((host, port)) = text.rsplit_once(':') {
        let numeric_port = port.parse::<u16>().is_ok();
        if host.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
            return if numeric_port && valid_numeric_ipv4(host) {
                Ok(())
            } else {
                Err("expected an IP address or hostname with a numeric port; numeric IPv4 address or port is invalid")
            };
        }
        // Defer hostname lookups to the listener.
        let labels = host.strip_suffix('.').unwrap_or(host);
        if labels.split('.').all(|label| {
            !label.is_empty()
                && label
                    .chars()
                    .all(|c| c.is_alphanumeric() || matches!(c, '-' | '_'))
        })
            && numeric_port
        {
            return Ok(());
        }
    }
    Err("expected an IP address or hostname with a numeric port (bracket IPv6)")
}

fn env_value(
    name: &str,
    env: &impl Fn(&str) -> Option<OsString>,
    check: impl FnOnce(&str) -> Result<(), &'static str>,
) -> Result<Option<String>, String> {
    let Some(value) = env(name) else {
        return Ok(None);
    };
    let value = value
        .into_string()
        .map_err(|_| format!("invalid {name}: expected UTF-8"))?;
    let checked = if value.is_empty() {
        Err("expected a nonempty value")
    } else {
        check(&value)
    };
    checked.map_err(|error| format!("invalid {name}: {error}"))?;
    Ok(Some(value))
}

pub(crate) fn tp4_edges(topo: &str) -> &'static [(usize, usize)] {
    if topo == "ring" {
        &[(0, 1), (1, 2), (2, 3), (0, 3)]
    } else {
        &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    }
}

fn check_tp4_ips(text: &str, rank: usize, topo: &str) -> Result<(), &'static str> {
    let parts: Vec<_> = text.split(',').map(str::trim).collect();
    if parts.len() != 4 {
        return Err("expected four comma-separated IPv4 addresses");
    }
    for &(lo, hi) in tp4_edges(topo) {
        if rank == lo || rank == hi {
            check_ipv4(parts[lo])?;
        }
    }
    Ok(())
}

fn check_transport_env(
    cfg: &Config<'_>,
    env: &impl Fn(&str) -> Option<OsString>,
) -> Result<(), String> {
    let flex_tp4 = cfg.mode.uses(DEEP | RdmaBench4.bit());
    if flex_tp4 || cfg.mode == Tp4 || (cfg.mode == Serve && cfg.tp_size == 4) {
        env_value("FUEGO_TP4_IPS", env, |value| {
            check_tp4_ips(value, cfg.rank, cfg.topo)
        })?;
    }
    if flex_tp4 {
        env_value("FUEGO_TP4_DEVS", env, |value| {
            let pair = value.split(',').nth(cfg.rank).map(str::trim);
            if pair
                .and_then(|pair| pair.split_once(':'))
                .is_some_and(|(first, second)| {
                    !first.is_empty()
                        && !second.is_empty()
                        && !second.contains(':')
                        && !first.chars().chain(second.chars()).any(char::is_whitespace)
                })
            {
                Ok(())
            } else {
                Err("expected a DEVICE:DEVICE pair for this rank")
            }
        })?;
        env_value("FUEGO_TP4_GID", env, |value| gid_index(value).map(|_| ()))?;
    }
    if matches!(cfg.mode, Tp3 | RdmaTest3) || (cfg.mode == Serve && cfg.tp_size == 3) {
        if cfg.rank != 2 {
            env_value("FUEGO_HUB_IP1", env, check_ipv4)?;
        }
        if cfg.rank != 1 {
            env_value("FUEGO_HUB_IP2", env, check_ipv4)?;
        }
    }
    Ok(())
}

fn unknown_argument(kind: &str, arg: &str, position: usize) -> String {
    let name = arg.split('=').next().unwrap_or_default();
    if !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        format!("unknown {kind} {name:?}")
    } else {
        format!("unknown {kind} at argument {position}")
    }
}

fn parse<'a>(
    mode: Mode,
    args: &'a [impl AsRef<str>],
    env: impl Fn(&str) -> Option<OsString>,
) -> Result<Config<'a>, String> {
    let mut cfg = Config::new(mode);
    let mut seen = [None; OPTIONS.len()];
    let mut ignored_worker_arg = None;
    let mut args = args.iter().map(AsRef::as_ref).zip(2..);
    while let Some((arg, position)) = args.next() {
        if let Some((index, spec)) = OPTIONS
            .iter()
            .enumerate()
            .find(|(_, spec)| spec.names.contains(&arg))
        {
            if !mode.uses(spec.modes) {
                return Err(format!("option {arg:?} is not used by {}", mode.name()));
            }
            let value = if spec.value.is_some() {
                args.next()
                    .map(|(value, _)| value)
                    .filter(|v| !v.starts_with("--"))
                    .ok_or_else(|| format!("missing value for {arg:?}"))?
            } else {
                ""
            };
            if mode.is_muse_tp_benchmark() && matches!(arg, "--prompt" | "--tokens" | "--n-gen") {
                ignored_worker_arg = Some(arg);
            }
            let set = if spec.value.is_some() && value.is_empty() {
                Err("expected a nonempty value")
            } else {
                (spec.set)(&mut cfg, value)
            };
            set.map_err(|error| format!("invalid value for {arg:?}: {error}"))?;
            seen[index] = Some(arg);
        } else if arg.starts_with('-') {
            return Err(unknown_argument("option", arg, position));
        } else if mode.uses(PROMPT) && arg.contains(',') {
            if mode.is_muse_tp_benchmark() {
                ignored_worker_arg = Some("token list");
            }
            cfg.prompt = csv(arg)
                .map_err(|err| format!("invalid prompt at argument {position}: {err}"))?
                .into();
        } else {
            return Err(format!("unexpected argument {position} in {}", mode.name()));
        }
    }
    for (spec, arg) in OPTIONS.iter().zip(seen) {
        if let Some(arg) = arg {
            spec.requirement
                .check(&cfg)
                .map_err(|error| format!("option {arg:?} {error}"))?;
        }
    }
    if mode.is_muse_tp_benchmark() && cfg.rank > 0 {
        if let Some(arg) = ignored_worker_arg {
            return Err(format!("{arg} requires --rank 0"));
        }
    }
    if mode == Bench1 {
        let prompt_len = cfg.prompt.len();
        if prompt_len > crate::BENCH1_MAX_PROMPT {
            return Err(format!(
                "invalid value for \"--prompt\": exceeds {} token limit",
                crate::BENCH1_MAX_PROMPT
            ));
        }
        let block = fuego_model::DFlash2Config::muse_1_5_assistant()
            .block_size
            .max(crate::BENCH1_TREE_TOKENS);
        // Prefill predicts the first token. The last possible verification
        // starts with n_gen - 1 tokens emitted, only n_gen - 2 of them in KV.
        let max_generated = crate::BENCH1_MAX_SEQ - prompt_len - (block - 2);
        if cfg.n_gen > max_generated {
            return Err(format!(
                "\"--prompt\" and \"--tokens\" exceed the {}-position context with a {block}-token verification block",
                crate::BENCH1_MAX_SEQ
            ));
        }
    }
    if mode.has_muse_startup_graph() && cfg.max_seq < MUSE_STARTUP_MIN_SEQ {
        return Err(format!(
            "invalid value for \"--max-seq\": startup requires at least {MUSE_STARTUP_MIN_SEQ} tokens"
        ));
    }
    if mode.is_muse_tp_benchmark()
        && cfg.rank == 0
        && cfg.prompt.len() > crate::TpCtrl::MAX_PROMPT_TOKENS
    {
        return Err(format!(
            "prompt exceeds {} token limit",
            crate::TpCtrl::MAX_PROMPT_TOKENS
        ));
    }
    if !cfg.serves_http() {
        cfg.http_bind = None;
    }
    // Explicit options take precedence over their environment fallback.
    let provided = |name| seen.contains(&Some(name));
    if mode.uses(MUSE | DEEP | DsParity.bit()) && !provided("--model-dir") {
        if let Some(value) = env_value("FUEGO_MODEL_DIR", &env, |_| Ok(()))? {
            cfg.model_dir = value.into();
        }
    }
    if cfg.uses_draft_env() && !provided("--draft-dir") {
        if let Some(value) = env_value("FUEGO_DRAFT_DIR", &env, |_| Ok(()))? {
            cfg.draft_dir = value.into();
        }
    }
    if cfg.uses_rdma_options() && !provided("--addr") {
        if let Some(value) = env_value("FUEGO_ADDR", &env, check_ipv4)? {
            cfg.addr = value.into();
        }
    }
    check_transport_env(&cfg, &env)?;
    Ok(cfg)
}

fn is_help(arg: &str) -> bool {
    matches!(arg, "-h" | "--help" | "help")
}

fn requests_mode_help(args: &[impl AsRef<str>]) -> bool {
    let mut expects_value = false;
    for arg in args.iter().map(AsRef::as_ref) {
        if matches!(arg, "-h" | "--help") || (arg == "help" && !expects_value) {
            return true;
        }
        expects_value = (!expects_value || arg.starts_with("--"))
            && OPTIONS
                .iter()
                .any(|spec| spec.value.is_some() && spec.names.contains(&arg));
    }
    false
}

fn print_help(out: &mut impl Write, mode: Option<Mode>) -> std::io::Result<()> {
    if let Some(mode) = mode {
        writeln!(
            out,
            "Usage: fuego {} [OPTIONS]{}",
            mode.name(),
            if mode.uses(PROMPT) {
                " [TOKEN_IDS]"
            } else {
                ""
            }
        )?;
        if mode.is_muse_tp_benchmark() {
            writeln!(
                out,
                "Positional TOKEN_IDS and the prompt and generation options require --rank 0."
            )?;
            let transport = match mode {
                Tp2 => "RDMA: rank 0 listens at --addr/--port; rank 1 connects.",
                Tp3 => "RDMA: rank 0 is the hub; FUEGO_HUB_IP1 and FUEGO_HUB_IP2 select its link addresses.",
                Tp4 => "RDMA: switch full mesh; FUEGO_TP4_IPS supplies the rank IP list.",
                _ => unreachable!(),
            };
            writeln!(out, "{transport}")?;
        }
        let defaults = Config::new(mode);
        writeln!(out, "Options:")?;
        for spec in OPTIONS.iter().filter(|spec| mode.uses(spec.modes)) {
            let help = match (mode.is_muse_tp_benchmark(), spec.names[0]) {
                (true, "--prompt") => "Comma-separated token IDs (rank 0 only)",
                (true, "--tokens") => "Positive generation token count (rank 0 only)",
                (true, "--draft-dir") => {
                    "Draft model directory (used by rank 0; overrides FUEGO_DRAFT_DIR)"
                }
                _ => spec.help,
            };
            write!(
                out,
                "  {}{}{}  {}",
                spec.names.join(", "),
                if spec.value.is_some() { " " } else { "" },
                spec.value.unwrap_or(""),
                help
            )?;
            if mode.has_muse_startup_graph() && spec.names[0] == "--max-seq" {
                write!(out, " (at least {MUSE_STARTUP_MIN_SEQ} for startup)")?;
            }
            (spec.write_default)(&defaults, out)?;
        }
    } else {
        writeln!(out, "Usage: fuego <MODE> [OPTIONS]\nModes:")?;
        for (_, name, help) in MODES {
            writeln!(out, "  {name:16} {help}")?;
        }
        writeln!(out, "Use 'fuego help <MODE>' for mode options.")?;
    }
    writeln!(out, "  -h, --help, help  Show help")
}

pub(crate) fn run(
    args: &[impl AsRef<str>],
    env: impl Fn(&str) -> Option<OsString>,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
    start: impl FnOnce(Config<'_>),
) -> u8 {
    let Some((first, rest)) = args.split_first() else {
        let _ = print_help(stderr, None);
        return 2;
    };
    let (name, help, position) = if is_help(first.as_ref()) {
        // Flags alongside global help do not turn it into a start request.
        let name = rest
            .first()
            .map(AsRef::as_ref)
            .filter(|s| !s.starts_with('-') && !is_help(s));
        (name, true, 2)
    } else {
        (Some(first.as_ref()), requests_mode_help(rest), 1)
    };
    let mode = name.and_then(|name| {
        MODES
            .iter()
            .find(|(_, spelling, _)| *spelling == name)
            .map(|row| row.0)
    });
    if let (Some(name), None) = (name, mode) {
        let error = unknown_argument("mode", name, position);
        let _ = writeln!(stderr, "{error}; see 'fuego --help'");
        return 2;
    }
    if help {
        let _ = print_help(stdout, mode);
        return 0;
    }
    match parse(mode.expect("a start request has a mode"), rest, env) {
        Ok(cfg) => {
            start(cfg);
            0
        }
        Err(error) => {
            let _ = writeln!(stderr, "{error}");
            2
        }
    }
}

pub(crate) fn http_listener_start(addr: SocketAddr) -> (String, Option<&'static str>) {
    let ip = addr.ip().to_canonical();
    if ip.is_loopback() {
        return (format!("http://{addr}"), None);
    }
    let port = addr.port();
    let endpoint = if ip.is_unspecified() {
        format!("port {port} on all network interfaces")
    } else {
        format!("port {port} on one network interface (address not logged)")
    };
    (
        endpoint,
        Some("Warning: no login, no TLS, reachable from the network."),
    )
}
