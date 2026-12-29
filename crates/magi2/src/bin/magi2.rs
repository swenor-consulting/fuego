//! `fuego-magi2`: Native 4-Ring-Spark Blackwell SM121a MAGI-2 Transformer Runtime.
//!
//! Subcommands:
//!   1. `check-block <case.json> <sha256> [--attn exact|snap1|snap1-block|fp8|sol] [--experts exact|int8]`
//!      Compares single-layer taps to digest-verified original block captures.
//!   2. `bench-ring <rank>`
//!      Checks 4-Spark dual-rail RoCEv2 RingAllToAll correctness and bandwidth.
//!   3. `serve <pack.fpack> <manifest.json> <rank> <world_size> <max_rows> <bind> [worker endpoints]`
//!      Keeps all 40 layers resident in GB10 unified memory for denoising requests.
//!
//! Four-rank commands read the RDMA topology file named by `FUEGO_MAGI2_RING`.

use fuego_magi2::{
    check::{open_verified, BlockCase, Tap},
    config::*,
    cuda_ffi::*,
    engine::{Magi2Engine, SeqContext},
    pack::RankPackManifest,
    ring_a2a::RingAllToAll,
    serve::run_daemon,
    weights::ResidentWeights,
};
use fuego_rdma::RdmaPeer;
use serde::Deserialize;
use std::{
    env, fs, io,
    path::{Path, PathBuf},
    time::Instant,
};

fn read_bytes(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))
}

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
    let edges: [RingEdge; 4] = serde_json::from_slice(&read_bytes(Path::new(&path))?)
        .map_err(|e| format!("invalid ring topology: {e}"))?;
    let is_server = rank % 2 == 0;
    let connect = |edge: &RingEdge| {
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
    };
    let cw = &edges[rank];
    let ccw = &edges[(rank + 3) % 4];

    // Start both sides of each bootstrap edge in the same order as the original ring.
    let (cw, ccw) = if rank == 0 {
        (connect(cw)?, connect(ccw)?)
    } else {
        let back = connect(ccw)?;
        (connect(cw)?, back)
    };
    RingAllToAll::new_ring4(rank, cw, ccw)
}

fn cmd_check_block(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("Usage: fuego-magi2 check-block <case.json> <sha256> [--attn exact|snap1|snap1-block|fp8|sol] [--experts exact|int8]".into());
    }
    let (attn, experts) = parse_modes(&args[2..])?;
    let mode = format!("attn={} experts={}", attn.label(), experts.label());
    let mut case = BlockCase::open(Path::new(&args[0]), &args[1])?;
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

    let manifest = open_verified(&case.pack_manifest.path, &case.pack_manifest.sha256)?;
    let manifest: RankPackManifest = serde_json::from_reader(io::BufReader::new(manifest))
        .map_err(|e| format!("parse checked pack manifest: {e}"))?;
    if manifest.rank != 0 || manifest.world_size != 1 {
        return Err("check-block requires a single-rank pack".into());
    }
    let pack = open_verified(&case.pack.path, &case.pack.sha256)?;
    let weights = ResidentWeights::load_pack(pack, manifest, Some(layer_idx))?;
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
    use io::Write as _;
    writeln!(out, "layer={layer_idx} rows={rows} rope_dim={rope_dim} {mode}").map_err(|e| e.to_string())?;
    if let Some(first) = case.report(&mut out, &mode)? {
        return Err(format!("{mode}: first tap over limit: {}", first.name()));
    }
    Ok(())
}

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
    let permutation: Vec<u8> = (0..local as i32).flat_map(i32::to_le_bytes).collect();
    let perm_dev = DevBuf::alloc(permutation.len())?;
    perm_dev.upload(&permutation)?;
    let inv_perm_dev = DevBuf::alloc(permutation.len())?;
    inv_perm_dev.upload(&permutation)?;
    let rope_dev = DevBuf::alloc(rope.len())?;
    rope_dev.upload(rope)?;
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
    let max_rows: usize = args[4].parse().map_err(|_| "bad max_rows")?;
    let bind_addr = &args[5];
    let tail = &args[6..];
    let flag_start = tail.iter().position(|v| v.starts_with("--")).unwrap_or(tail.len());
    let (workers, flags) = tail.split_at(flag_start);
    let (attn, experts) = parse_modes(flags)?;
    if matches!(attn, AttentionTier::Snap1 | AttentionTier::Snap1Block) {
        return Err("snap1 attention is available only for single-rank block checks and profiles".into());
    }
    if !matches!(world, 1 | 4) || rank >= world || max_rows == 0 || max_rows > i32::MAX as usize {
        return Err("serve requires a valid rank in world size 1 or 4 and positive max_rows".into());
    }
    if workers.len() != if rank == 0 { world - 1 } else { 0 } {
        return Err("only rank 0 takes the worker endpoints, one for each other rank".into());
    }
    let mode = format!("attn={} experts={}", attn.label(), experts.label());

    let ring = if world == 4 {
        println!("[rank {rank}/{world} {mode}] Connecting 4-Ring dual-rail 200 GbE RoCEv2 before weight load...");
        connect_ring4(rank, 32 * 1024 * 1024)?
    } else {
        RingAllToAll::single_rank()
    };
    if world == 4 {
        println!("[rank {rank}/{world} {mode}] 4-Ring RDMA connected");
    }

    let t0 = Instant::now();
    println!("[rank {rank}/{world} {mode}] Loading resident MAGI-2 pack {}...", pack.display());
    let weights = ResidentWeights::load(&pack, &manifest, None)?;
    if weights.plan.rank != rank || weights.plan.world_size != world {
        return Err("pack rank/world does not match the serve options".into());
    }
    println!(
        "[rank {rank}/{world} {mode}] Loaded {:.2} GB in {:.1}s",
        weights.total_device_bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );

    let mut engine = Magi2Engine::new(weights, max_rows, ring, attn, experts)?;
    run_daemon(&mut engine, bind_addr, bind_addr, workers, max_rows)
}

fn cmd_profile_layer(args: &[String]) -> Result<(), String> {
    if args.len() < 4 {
        return Err("Usage: fuego-magi2 profile-layer <pack.fpack> <manifest.json> <layer_idx> <total_rows> [--attn exact|snap1|snap1-block|fp8|sol] [--experts exact|int8]".into());
    }
    let pack = PathBuf::from(&args[0]);
    let manifest = PathBuf::from(&args[1]);
    let layer_idx: usize = args[2].parse().map_err(|_| "bad layer_idx")?;
    let total_rows: usize = args[3].parse().map_err(|_| "bad total_rows")?;
    let (attn, experts) = parse_modes(&args[4..])?;

    let weights = ResidentWeights::load(&pack, &manifest, Some(layer_idx))?;
    let world = weights.plan.world_size;
    if world != 1 || total_rows == 0 || total_rows > i32::MAX as usize {
        return Err("profile requires a single-rank pack and a positive i32 row count".into());
    }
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

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: fuego-magi2 <check-block|profile-layer|bench-ring|serve> ...");
        std::process::exit(2);
    }
    let res = match args[1].as_str() {
        "check-block" => cmd_check_block(&args[2..]),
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
