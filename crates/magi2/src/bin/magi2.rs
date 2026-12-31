//! `fuego-magi2`: Native 4-Ring-Spark Blackwell SM121a MAGI-2 Transformer Runtime.
//!
//! Subcommands:
//!   1. `check-block <case.json> <sha256> [--attn exact|snap1|snap1-block|fp8|sol] [--experts exact|int8] [--proof] [--json]`
//!      Compares single-layer taps to digest-verified original block captures.
//!   2. `time-block <case.json> <sha256> <total_rows> [--attn exact|snap1|snap1-block|fp8|sol] [--experts exact|int8]`
//!      Times the L02 block on synthetic repeats of captured rows.
//!   3. `bench-ring <rank>`
//!      Checks 4-Spark dual-rail RoCEv2 RingAllToAll correctness and bandwidth.
//!   4. `serve <pack.fpack> <manifest.json> <rank> <world_size> <max_rows> <bind> [worker endpoints]`
//!      Keeps all 40 layers resident in GB10 unified memory for denoising requests.
//!
//! Four-rank commands read the RDMA topology file named by `FUEGO_MAGI2_RING`.

use fuego_magi2::{
    check::{open_verified, BlockCase, BlockCaseMetadata, CheckStatus, Tap},
    config::*,
    cuda_ffi::*,
    engine::{Magi2Engine, SeqContext},
    pack::RankPackManifest,
    ring_a2a::RingAllToAll,
    serve::run_daemon,
    weights::CheckedRankPack,
};
use fuego_rdma::RdmaPeer;
use serde::Deserialize;
use std::{
    env, fs,
    fs::File,
    io::{self, Write},
    net::{SocketAddr, TcpListener},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Deserialize)]
struct RingEdge {
    server_ip: std::net::Ipv4Addr,
    port: u16,
    even: [Rail; 2],
    odd: [Rail; 2],
}

#[derive(Deserialize)]
struct Rail {
    device: String,
    gid: i32,
}

fn connect_ring4(rank: usize, max_payload: usize) -> Result<RingAllToAll, String> {
    if rank >= 4 {
        return Err(format!("invalid ring4 rank {rank}"));
    }
    let path = env::var_os("FUEGO_MAGI2_RING")
        .ok_or("set FUEGO_MAGI2_RING to the path of a four-rank topology JSON file")?;
    let topology = fs::read(path).map_err(|_| format!("rank {rank}: cannot read ring topology"))?;
    let edges: [RingEdge; 4] = serde_json::from_slice(&topology)
        .map_err(|_| format!("rank {rank}: invalid ring topology"))?;
    let is_server = rank % 2 == 0;
    let connect = |edge_idx: usize| {
        let edge = &edges[edge_idx];
        let [first, second] = if is_server { &edge.even } else { &edge.odd };
        RdmaPeer::connect(
            is_server,
            &edge.server_ip.to_string(),
            edge.port,
            &first.device,
            first.gid,
            Some((&second.device, second.gid)),
            max_payload,
        )
        .map_err(|_| format!("rank {rank}: failed to connect ring edge {edge_idx}"))
    };
    let back_edge = (rank + 3) % 4;

    // Start both sides of each bootstrap edge in the same order as the original ring.
    let (cw, ccw) = if rank == 0 {
        (connect(rank)?, connect(back_edge)?)
    } else {
        let back = connect(back_edge)?;
        (connect(rank)?, back)
    };
    RingAllToAll::new_ring4(rank, cw, ccw)
}

fn read_case_pack_manifest(case: &BlockCaseMetadata, command: &str) -> Result<RankPackManifest, String> {
    let manifest = open_verified(&case.pack_manifest.path, &case.pack_manifest.sha256)?;
    let manifest = RankPackManifest::read(io::BufReader::new(manifest))?;
    if manifest.rank != 0 || manifest.world_size != 1 {
        return Err(format!("{command} requires a single-rank pack"));
    }
    manifest.verify_pack_sha256(&case.pack.sha256)?;
    Ok(manifest)
}

fn check_block_pack(case: &BlockCaseMetadata, command: &str) -> Result<CheckedRankPack, String> {
    let manifest = read_case_pack_manifest(case, command)?;
    let pack = open_verified(&case.pack.path, &case.pack.sha256)?;
    CheckedRankPack::new(pack, manifest)
}

fn bind_case(
    case: BlockCaseMetadata,
    check_pack: impl FnOnce(&BlockCaseMetadata) -> Result<CheckedRankPack, String>,
) -> Result<(BlockCase, CheckedRankPack), String> {
    let pack = check_pack(&case)?;
    Ok((case.open_captures()?, pack))
}

fn block_modes(flags: &[String]) -> Result<(AttentionTier, ExpertTier, bool), String> {
    let (flags, json) = match flags {
        [flags @ .., last] if last == "--json" => (flags, true),
        flags => (flags, false),
    };
    let (flags, proof) = match flags {
        [flags @ .., last] if last == "--proof" => (flags, true),
        _ => (flags, false),
    };
    let (attn, experts) = parse_modes(flags)?;
    if proof && !matches!((attn, experts), (AttentionTier::Exact, ExpertTier::Exact)) {
        return Err("check-block --proof requires exact attention and experts".into());
    }
    Ok((attn, experts, json))
}

fn cmd_check_block(args: &[String]) -> Result<CheckStatus, String> {
    if args.len() < 2 {
        return Err("Usage: fuego-magi2 check-block <case.json> <sha256> [--attn exact|snap1|snap1-block|fp8|sol] [--experts exact|int8] [--proof] [--json]".into());
    }
    let (attn, experts, json) = block_modes(&args[2..])?;
    let mode = format!("attn={} experts={}", attn.label(), experts.label());
    let case = BlockCaseMetadata::open(Path::new(&args[0]), &args[1])?;
    let (mut case, pack) = bind_case(case, |case| check_block_pack(case, "check-block"))?;
    case.check_coords()?;
    let rows = case.rows;
    let layer_idx = case.layer;
    let hidden = case.read_hidden()?;
    let rope = case.read_rope()?;
    let rope_dim = rope.len() / (rows * size_of::<f32>());
    let modality = case.read_modality()?;
    if modality.windows(2).any(|w| w[0] > w[1]) {
        return Err("captured block input must be modality-sorted".into());
    }
    let mut sizes = [0; NUM_MODALITY];
    for m in modality {
        sizes[usize::from(m)] += 1;
    }

    let weights = pack.load(Some(layer_idx))?;
    let layer = *weights.layers.first().ok_or("pack lacks the selected block")?;
    let mut engine = Magi2Engine::new(weights, rows, RingAllToAll::single_rank(), attn, experts)?;
    let ctx = identity_context(rows, rows, sizes, &rope, rope_dim)?;
    engine.ws.hidden_a.upload(&hidden)?;
    drop(hidden);
    drop(rope);

    let mut bytes = Vec::new();
    let mut row_major = Vec::new();
    engine.run_layer_with_taps(layer, &ctx, &mut |tap: Tap, dev: &DevBuf| {
        bytes.resize(tap.candidate_bytes(rows), 0);
        dev.download(&mut bytes)?;
        if matches!(tap, Tap::RouterIds | Tap::RouterWeights) {
            // The one-rank router emits [head,row,8]; the captures use [row,head,8].
            let chunk = MOE_TOP_K * size_of::<i32>();
            row_major.resize(bytes.len(), 0);
            for h in 0..MOE_NUM_HEADS {
                for row in 0..rows {
                    let src = (h * rows + row) * chunk;
                    let dst = (row * MOE_NUM_HEADS + h) * chunk;
                    row_major[dst..dst + chunk].copy_from_slice(&bytes[src..src + chunk]);
                }
            }
            case.observe(tap, &row_major)
        } else {
            case.observe(tap, &bytes)
        }
    })?;
    let mut out = io::stdout().lock();
    let verdicts = if json {
        case.report_json(&mut out, &mode, &args[1])?
    } else {
        writeln!(out, "layer={layer_idx} rows={rows} rope_dim={rope_dim} {mode}")
            .map_err(|e| e.to_string())?;
        case.report(&mut out, &mode)?
    };
    out.flush().map_err(|e| format!("write block comparison: {e}"))?;
    if let Some(message) = verdicts.over_limit_message(&mode) {
        eprintln!("ERROR: {message}");
    }
    Ok(verdicts.status())
}

fn replay_counts(modality: &[u8], rows: usize) -> ([usize; NUM_MODALITY], [usize; NUM_MODALITY]) {
    let mut source_counts = [0; NUM_MODALITY];
    let mut output_counts = [0; NUM_MODALITY];
    let cycles = rows / modality.len();
    let remainder = rows % modality.len();
    // Take whole passes over the capture and a prefix of the last pass, then bucket by modality.
    for (row, &m) in modality.iter().enumerate() {
        let m = usize::from(m);
        source_counts[m] += 1;
        output_counts[m] += cycles + usize::from(row < remainder);
    }
    (source_counts, output_counts)
}

fn replay_inputs(
    modality: &[u8],
    source_counts: [usize; NUM_MODALITY],
    output_counts: [usize; NUM_MODALITY],
    inputs: [(&[u8], &DevBuf); 2],
) -> Result<(), String> {
    let inputs = inputs.map(|(src, dst)| (src, dst, src.len() / modality.len()));
    let mut start = 0;
    for (m, (&source_count, &output_count)) in source_counts.iter().zip(&output_counts).enumerate() {
        if output_count == 0 {
            continue;
        }
        // Upload only the first pass, coalescing adjacent source rows. Hidden and RoPE use the
        // same ranges so repeated tokens retain their captured rotations.
        let first = source_count.min(output_count);
        let mut written = 0;
        let mut src_start = 0;
        for run in modality.chunk_by(|a, b| a == b) {
            if usize::from(run[0]) == m {
                let count = run.len().min(first - written);
                for (src, dst, stride) in inputs {
                    dst.upload_at(
                        (start + written) * stride,
                        &src[src_start * stride..(src_start + count) * stride],
                    )?;
                }
                written += count;
                if written == first {
                    break;
                }
            }
            src_start += run.len();
        }
        // Double the initialized part in-place with nonoverlapping device copies.
        while written < output_count {
            let count = written.min(output_count - written);
            for (_, dst, stride) in inputs {
                dst.copy_from((start + written) * stride, dst, start * stride, count * stride)?;
            }
            written += count;
        }
        start += output_count;
    }
    Ok(())
}

fn checked_rows(value: &str, world: usize, name: &str) -> Result<usize, String> {
    let rows = value.parse().map_err(|_| format!("bad {name}"))?;
    validate_row_count(rows, world, name)?;
    Ok(rows)
}

fn cmd_time_block(args: &[String]) -> Result<(), String> {
    let [case_path, case_sha256, rows, flags @ ..] = args else {
        return Err("Usage: fuego-magi2 time-block <case.json> <sha256> <total_rows> [--attn exact|snap1|snap1-block|fp8|sol] [--experts exact|int8]".into());
    };
    let rows = checked_rows(rows, 1, "total_rows")?;
    let (attn, experts) = parse_modes(flags)?;
    let case = BlockCaseMetadata::open(Path::new(case_path), case_sha256)?;
    if case.layer != 2 {
        return Err("time-block requires an L02 capture".into());
    }
    let (case, pack) = bind_case(case, |case| check_block_pack(case, "time-block"))?;
    let hidden = case.read_hidden()?;
    let rope = case.read_rope()?;
    let modality = case.read_modality()?;
    let (source_counts, output_counts) = replay_counts(&modality, rows);
    let hidden_seed = DevBuf::alloc(rows * (hidden.len() / case.rows))?;
    let rope_stride = rope.len() / case.rows;
    let rope_seed = DevBuf::alloc(rows * rope_stride)?;
    replay_inputs(
        &modality,
        source_counts,
        output_counts,
        [(&hidden, &hidden_seed), (&rope, &rope_seed)],
    )?;
    drop((hidden, rope, modality));

    let weights = pack.load(Some(case.layer))?;
    let layer = *weights.layers.first().ok_or("pack lacks the selected block")?;
    let mut engine = Magi2Engine::new(weights, rows, RingAllToAll::single_rank(), attn, experts)?;
    let ctx = identity_device_context(rows, rows, output_counts, rope_seed, rope_stride / size_of::<f32>())?;
    let sync = || {
        let rc = unsafe { cudaDeviceSynchronize() };
        if rc == 0 { Ok(()) } else { Err(format!("time-block cudaDeviceSynchronize failed rc={rc}")) }
    };
    let restore = |engine: &Magi2Engine| {
        engine.ws.hidden_a.copy_from(0, &hidden_seed, 0, hidden_seed.bytes)?;
        sync()
    };

    restore(&engine)?;
    engine.run_layer(layer, &ctx)?;
    sync()?;

    let mut wall_ms = [0.0; 5];
    for ms in &mut wall_ms {
        restore(&engine)?;
        let start = Instant::now();
        engine.run_layer(layer, &ctx)?;
        sync()?;
        *ms = start.elapsed().as_secs_f64() * 1e3;
    }
    // Validate the final output after the warm sequence, outside all timed windows.
    let output = &engine.ws.hidden_a;
    let mut validation = vec![0_u8; output.bytes.min(4 * 1024 * 1024)];
    for offset in (0..output.bytes).step_by(validation.len()) {
        let bytes = (output.bytes - offset).min(validation.len());
        let window = &mut validation[..bytes];
        output.download_at(offset, window)?;
        if let Some(i) = window.chunks_exact(2)
            .position(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7f80 == 0x7f80)
        {
            return Err(format!("time-block nonfinite output at BF16 element {}", offset / 2 + i));
        }
    }

    let mut ordered = wall_ms;
    ordered.sort_unstable_by(f64::total_cmp);

    let receipt = serde_json::json!({
        "input_kind": "synthetic_repeated_captured_rows",
        "case_sha256": case_sha256.to_ascii_lowercase(),
        "pack_sha256": case.pack.sha256.to_ascii_lowercase(),
        "pack_manifest_sha256": case.pack_manifest.sha256.to_ascii_lowercase(),
        "layer": case.layer,
        "source_rows": case.rows,
        "rows": rows,
        "source_modality_counts": source_counts,
        "output_modality_counts": output_counts,
        "attn": match attn {
            AttentionTier::Exact => "exact",
            AttentionTier::Snap1 => "snap1",
            AttentionTier::Snap1Block => "snap1-block",
            AttentionTier::ExactFp8 => "fp8",
            AttentionTier::SolSparse { .. } => "sol",
        },
        "experts": match experts {
            ExpertTier::Exact => "exact",
            ExpertTier::Int8 => "int8",
        },
        "attn_label": attn.label(),
        "experts_label": experts.label(),
        "warmup_count": 1,
        "repeat_count": wall_ms.len(),
        "final_output_finite": true,
        "wall_ms": wall_ms,
        "median_ms": ordered[ordered.len() / 2],
    });
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &receipt).map_err(|e| e.to_string())?;
    writeln!(out).map_err(|e| e.to_string())
}

mod check_ring;
mod check_stage;
mod ring_probe;

fn cmd_bench_ring(args: &[String]) -> Result<(), String> {
    let (rank, device_credits) = match args {
        [rank] => (rank, None),
        [rank, flag] if flag == "--device" => (rank, Some(true)),
        [rank, flag] if flag == "--device-no-credits" => (rank, Some(false)),
        _ => return Err("Usage: fuego-magi2 bench-ring <rank> [--device | --device-no-credits]".into()),
    };
    let rank: usize = rank.parse().map_err(|_| "bad rank")?;
    let max_slot = 32 * 1024 * 1024; // 32 MiB RDMA slot (Clip1 Q fits in 1 round-trip, Clip2 Q in 2!)
    println!("[rank {rank}] Connecting 4-Ring dual-rail 200 GbE RoCEv2...");
    let mut ring = connect_ring4(rank, max_slot)?;
    println!("[rank {rank}] Connected!");
    if let Some(credits) = device_credits {
        return ring_probe::run(&mut ring, rank, max_slot, credits);
    }

    // Test exact MAGI-2 All-to-All payload sizes:
    //   Clip 1 Q: 4352 * 16 * 128 * 2 = 17.8 MB/chunk
    //   Clip 2 Q: 13437 * 16 * 128 * 2 = 55.0 MB/chunk
    for &(chunk_bytes, label) in &[
        (17_825_792usize, "Clip1 Q (17.8 MB/chunk, 71 MB total)"),
        (55_037_952usize, "Clip2 Q (55.0 MB/chunk, 220 MB total)"),
    ] {
        let mut send_bufs: Vec<Vec<u8>> = (0..4)
            .map(|dst| vec![((rank * 17 + dst * 31 + 7) & 0xFF) as u8; chunk_bytes])
            .collect();
        let mut recv_bufs: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; chunk_bytes]).collect();
        // Stamp unique edge markers
        for dst in 0..4 {
            send_bufs[dst][0] = (rank * 10 + dst) as u8;
            send_bufs[dst][chunk_bytes - 1] = (dst * 10 + rank) as u8;
        }
        let tx_refs: Vec<&[u8]> = send_bufs.iter().map(|v| v.as_slice()).collect();
        let mut rx_refs: Vec<&mut [u8]> = recv_bufs.iter_mut().map(|v| v.as_mut_slice()).collect();

        // Warmup + correctness verify
        ring.all_to_all(&tx_refs, &mut rx_refs);
        for src in 0..4 {
            let exp_fill = ((src * 17 + rank * 31 + 7) & 0xFF) as u8;
            assert_eq!(rx_refs[src][0], (src * 10 + rank) as u8, "head marker mismatch from src {src}");
            assert_eq!(rx_refs[src][chunk_bytes / 2], exp_fill, "mid marker mismatch from src {src}");
            assert_eq!(rx_refs[src][chunk_bytes - 1], (rank * 10 + src) as u8, "tail marker mismatch from src {src}");
        }

        let t0 = Instant::now();
        let iters = 10;
        for _ in 0..iters {
            ring.all_to_all(&tx_refs, &mut rx_refs);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);
        let eff_gbps = (3.0 * chunk_bytes as f64) / (ms * 1e6);
        println!("[rank {rank}] PASS {label}: {ms:.2} ms ({eff_gbps:.1} GB/s effective payload)");
    }
    Ok(())
}

fn parse_modes(args: &[String]) -> Result<(AttentionTier, ExpertTier), String> {
    let mut attn = AttentionTier::Exact;
    let mut experts = ExpertTier::Exact;
    let mut flags = args.chunks_exact(2);
    for flag in &mut flags {
        match (flag[0].as_str(), flag[1].as_str()) {
            ("--attn", "exact") => attn = AttentionTier::Exact,
            ("--attn", "snap1") => attn = AttentionTier::Snap1,
            ("--attn", "snap1-block") => attn = AttentionTier::Snap1Block,
            ("--attn", "fp8" | "exact-fp8") => attn = AttentionTier::ExactFp8,
            ("--attn", "sol") => attn = AttentionTier::SolSparse { alpha: 1000 },
            ("--experts", "exact") => experts = ExpertTier::Exact,
            ("--experts", "int8") => experts = ExpertTier::Int8,
            (name, value) => return Err(format!("invalid option: {name} {value}")),
        }
    }
    if let [name] = flags.remainder() {
        return Err(format!("missing value for {name}"));
    }
    Ok((attn, experts))
}

fn identity_context(
    total: usize,
    local: usize,
    sizes: [usize; 3],
    rope: &[u8],
    rope_dim: usize,
) -> Result<SeqContext, String> {
    let rope_dev = DevBuf::alloc(rope.len())?;
    rope_dev.upload(rope)?;
    identity_device_context(total, local, sizes, rope_dev, rope_dim)
}

fn identity_device_context(
    total: usize,
    local: usize,
    sizes: [usize; NUM_MODALITY],
    rope_dev: DevBuf,
    rope_dim: usize,
) -> Result<SeqContext, String> {
    let permutation: Vec<u8> = (0..local as i32).flat_map(i32::to_le_bytes).collect();
    let perm_dev = DevBuf::alloc(permutation.len())?;
    perm_dev.upload(&permutation)?;
    let inv_perm_dev = DevBuf::alloc(permutation.len())?;
    inv_perm_dev.upload(&permutation)?;
    Ok(SeqContext {
        total_rows: total,
        local_rows: local,
        valid: total,
        keep_tail_block: sizes[0] / 64,
        sizes,
        perm_dev,
        inv_perm_dev,
        rope_dev,
        rope_dim,
    })
}

fn deployment_pack(pack: &Path, manifest: &Path, rank: usize, world: usize) -> Result<CheckedRankPack, String> {
    let manifest = File::open(manifest).map_err(|e| format!("open pack manifest: {e}"))?;
    let manifest = RankPackManifest::read(io::BufReader::new(manifest))?;
    if (manifest.rank, manifest.world_size) != (rank, world) {
        return Err(format!(
            "pack rank/world {}/{} does not match configured {rank}/{world}",
            manifest.rank, manifest.world_size,
        ));
    }
    let pack = File::open(pack).map_err(|e| format!("open rank pack: {e}"))?;
    CheckedRankPack::new(pack, manifest)
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    if args.len() < 6 {
        return Err(
            "Usage: fuego-magi2 serve <pack.fpack> <manifest.json> <rank> <world_size> <max_rows> <client_bind_or_ctrl_bind> [worker1:port worker2:port worker3:port] [--attn exact|fp8|sol] [--experts exact|int8]".into(),
        );
    }
    let pack = PathBuf::from(&args[0]);
    let manifest = PathBuf::from(&args[1]);
    let rank: usize = args[2].parse().map_err(|_| "bad rank")?;
    let world: usize = args[3].parse().map_err(|_| "bad world")?;
    if world == 1 {
        return Err("full serving needs four Sparks; the routed expert weights alone need 216 GiB on one Spark. Use a single-block command for one-Spark checks.".into());
    }
    if world != 4 || rank >= world {
        return Err("serve requires world size 4 and ranks 0 through 3".into());
    }
    let max_rows = checked_rows(&args[4], world, "max_rows")?;
    let bind_addr: SocketAddr = args[5].parse().map_err(|_| "bind endpoint must be an IP address and port")?;
    let tail = &args[6..];
    let flag_start = tail.iter().position(|v| v.starts_with("--")).unwrap_or(tail.len());
    let (workers, flags) = tail.split_at(flag_start);
    let (attn, experts) = parse_modes(flags)?;
    if matches!(attn, AttentionTier::Snap1 | AttentionTier::Snap1Block) {
        return Err("snap1 attention is available only for single-rank block checks and profiles".into());
    }
    if workers.len() != if rank == 0 { world - 1 } else { 0 } {
        return Err("only rank 0 takes the worker endpoints, one for each other rank".into());
    }
    let workers: Vec<SocketAddr> = workers.iter().enumerate().map(|(i, addr)| {
        addr.parse().map_err(|_| format!("rank {} control endpoint must be an IP address and port", i + 1))
    }).collect::<Result<_, _>>()?;
    let mode = format!("attn={} experts={}", attn.label(), experts.label());

    let pack = deployment_pack(&pack, &manifest, rank, world)?;
    let listener = TcpListener::bind(bind_addr).map_err(|e| format!("rank {rank}: cannot bind configured endpoint: {e}"))?;
    println!("[rank {rank}/{world} {mode}] Connecting 4-Ring dual-rail 200 GbE RoCEv2...");
    let mut ring = connect_ring4(rank, 32 * 1024 * 1024)?;
    let ring_instance = fuego_magi2::serve::exchange_ring_instance(&mut ring, rank)?;
    let t0 = Instant::now();
    println!("[rank {rank}/{world} {mode}] Loading resident MAGI-2 pack...");
    let source = pack.source_checksums_sha256().to_owned();
    let weights = pack.load(None)?;
    println!(
        "[rank {rank}/{world} {mode}] Loaded {:.2} GB in {:.1}s",
        weights.total_device_bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );

    let mut engine = Magi2Engine::new(weights, max_rows, ring, attn, experts)?;
    if let Err(error) = run_daemon(&mut engine, listener, &workers, max_rows, &source, ring_instance) {
        eprintln!("[rank {rank} {mode}] Stopping resident daemon: {error}");
        // A different rank can still be in a collective. Close the control
        // sockets before any possibly blocking GPU or RDMA teardown.
        unsafe { libc::_exit(1) };
    }
    Ok(())
}

fn cmd_profile_layer(args: &[String]) -> Result<(), String> {
    if args.len() < 4 {
        return Err("Usage: fuego-magi2 profile-layer <pack.fpack> <manifest.json> <layer_idx> <total_rows> [--attn exact|snap1|snap1-block|fp8|sol] [--experts exact|int8]".into());
    }
    let pack = PathBuf::from(&args[0]);
    let manifest = PathBuf::from(&args[1]);
    let layer_idx: usize = args[2].parse().map_err(|_| "bad layer_idx")?;
    let total_rows = checked_rows(&args[3], 1, "total_rows")?;
    let (attn, experts) = parse_modes(&args[4..])?;
    let weights = deployment_pack(&pack, &manifest, 0, 1)?.load(Some(layer_idx))?;
    let lr = total_rows;
    let mut engine = Magi2Engine::new(weights, total_rows, RingAllToAll::single_rank(), attn, experts)?;

    // Synthetic profile uses the identity rotation: sin(0) = 0, cos(0) = 1.
    const DIM: usize = 96;
    let mut rope = vec![0; lr * DIM * size_of::<f32>()];
    for row in rope.chunks_exact_mut(DIM * size_of::<f32>()) {
        for cos in row[DIM * size_of::<f32>() / 2..].chunks_exact_mut(size_of::<f32>()) {
            cos.copy_from_slice(&1.0f32.to_le_bytes());
        }
    }
    let text = lr.min(64);
    let audio = (lr - text).min(64);
    let mut ctx = identity_context(total_rows, lr, [lr - text - audio, audio, text], &rope, DIM)?;
    ctx.keep_tail_block = total_rows.saturating_sub(512) / 64;
    let layer = engine.weights.layers[0];
    let mode = format!("attn={} experts={}", attn.label(), experts.label());
    println!("--- PROFILE ({mode}) ---");
    engine.ws.hidden_a.zero()?;
    engine.profile_layer_breakdown(layer, &ctx)?;
    println!("--- WARM RUN ({mode}) ---");
    engine.ws.hidden_a.zero()?;
    engine.profile_layer_breakdown(layer, &ctx)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fuego_magi2::pack::PACK_MAGIC;
    use sha2::{Digest, Sha256};

    #[test]
    fn diagnostic_preflight_rejects_bad_pack_before_opening_captures() {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = env::temp_dir().join(format!("fuego-check-pack-{}-{stamp}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let pin = |name: &str, bytes: &[u8]| {
            fs::write(dir.join(name), bytes).unwrap();
            let sha = fuego_bundle::digest_hex(Sha256::digest(bytes).as_ref());
            serde_json::json!({"path": name, "sha256": std::str::from_utf8(&sha).unwrap()})
        };
        let mut pack = [0; 40];
        pack[..PACK_MAGIC.len()].copy_from_slice(PACK_MAGIC);
        let pack = pin("pack.fpack", &pack);
        let manifest = RankPackManifest {
            rank: 0,
            world_size: 1,
            num_layers: NUM_LAYERS,
            expert_start: 0,
            local_experts: MOE_TOTAL_EXPERTS,
            total_bytes: 41,
            source_checksums_sha256: "1".repeat(64),
            pack_id: "2".repeat(64),
            pack_sha256: pack["sha256"].as_str().unwrap().to_owned(),
            tensors: vec![],
        };
        let manifest = pin("manifest.json", &serde_json::to_vec(&manifest).unwrap());
        let missing = serde_json::json!({"path": "missing.safetensors", "sha256": "3".repeat(64)});
        let case = pin("case.json", &serde_json::to_vec(&serde_json::json!({
            "rows": 4,
            "layer": 2,
            "pack": pack,
            "pack_manifest": manifest,
            "bf16_a": missing,
            "bf16_b_math": missing,
            "fp32": missing,
        })).unwrap());
        let metadata = BlockCaseMetadata::open(&dir.join("case.json"), case["sha256"].as_str().unwrap()).unwrap();
        let result = bind_case(metadata, |case| check_block_pack(case, "check-block"));
        fs::remove_dir_all(dir).unwrap();

        assert_eq!(result.err().unwrap(), "pack size mismatch for manifest rank 0/1: expected 41 bytes, got 40");
    }

    #[test]
    fn block_proof_refuses_approximate_modes() {
        let exact = ["--attn", "exact", "--experts", "exact", "--proof", "--json"].map(str::to_owned);
        assert!(matches!(block_modes(&exact), Ok((AttentionTier::Exact, ExpertTier::Exact, true))));
        for (flag, value) in [
            ("--attn", "snap1"),
            ("--attn", "snap1-block"),
            ("--attn", "fp8"),
            ("--attn", "sol"),
            ("--experts", "int8"),
        ] {
            let args = [flag, value, "--proof", "--json"].map(str::to_owned);
            assert_eq!(
                block_modes(&args).err().unwrap(),
                "check-block --proof requires exact attention and experts"
            );
            assert!(block_modes(&args[..2]).is_ok());
        }
    }

    #[test]
    fn diagnostic_row_count_stops_at_kernel_grid_limit() {
        assert_eq!(checked_rows("65535", 1, "total_rows"), Ok(65_535));
        for value in ["0", "65536", "87382"] {
            assert_eq!(checked_rows(value, 1, "total_rows").unwrap_err(), "total_rows must be in 1..=65535");
        }
    }

    #[test]
    fn ring_row_limit_accepts_large_clips_and_rejects_bad_geometry() {
        for rows in [4, 113_040, 115_968, 123_864, 131_008] {
            assert_eq!(checked_rows(&rows.to_string(), 4, "max_rows"), Ok(rows));
        }
        for value in ["0", "123861", "131007", "131009", "131012", "131072"] {
            assert_eq!(checked_rows(value, 4, "max_rows").unwrap_err(),
                       "max_rows must be in 4..=131008 and divisible by 4");
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: fuego-magi2 <check-block|check-stage|check-ring|time-block|profile-layer|bench-ring|serve> ...");
        std::process::exit(2);
    }
    let res = match args[1].as_str() {
        "check-block" => match cmd_check_block(&args[2..]) {
            Ok(CheckStatus::Pass) => return,
            Ok(status) => std::process::exit(status as i32),
            Err(error) => {
                eprintln!("ERROR: {error}");
                std::process::exit(2);
            }
        },
        "check-ring" => check_ring::run(&args[2..]),
        "check-stage" => check_stage::run(&args[2..]),
        "time-block" => cmd_time_block(&args[2..]),
        "profile-layer" => cmd_profile_layer(&args[2..]),
        "bench-ring" => cmd_bench_ring(&args[2..]),
        "serve" => cmd_serve(&args[2..]),
        other => Err(format!("unknown subcommand: {other}")),
    };
    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
