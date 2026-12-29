//! `fuego-magi2`: Native 4-Ring-Spark Blackwell SM121a MAGI-2 Transformer Runtime.
//!
//! Subcommands:
//!   1. `check-block <pack.fpack> <manifest.json> <layer_idx> <fixture_dir> [--attn exact|fp8|sol]`
//!      Compares single-layer output to a BF16 capture and measures the block.
//!   2. `bench-ring <rank>`
//!      Checks 4-Spark dual-rail RoCEv2 RingAllToAll correctness and bandwidth.
//!   3. `serve <pack.fpack> <manifest.json> <rank> <world_size> <max_rows> <bind> [worker endpoints]`
//!      Keeps all 40 layers resident in GB10 unified memory for denoising requests.
//!
//! Four-rank commands read the RDMA topology file named by `FUEGO_MAGI2_RING`.

use fuego_magi2::{
    bf16_to_f32,
    config::*,
    cuda_ffi::*,
    engine::{Magi2Engine, SeqContext},
    ring_a2a::RingAllToAll,
    serve::run_daemon,
    weights::ResidentWeights,
};
use fuego_rdma::RdmaPeer;
use serde::Deserialize;
use std::{
    env, fs,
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

#[derive(Deserialize)]
struct BlockFixtureMeta {
    rows: usize,
    valid: usize,
    sizes: [usize; 3],
    keep_tail_block: Option<usize>,
}

fn cmd_check_block(args: &[String]) -> Result<(), String> {
    if args.len() < 4 {
        return Err("Usage: fuego-magi2 check-block <pack.fpack> <manifest.json> <layer_idx> <fixture_dir> [--attn exact|fp8|sol]".into());
    }
    let pack = PathBuf::from(&args[0]);
    let manifest = PathBuf::from(&args[1]);
    let layer_idx: usize = args[2].parse().map_err(|_| "bad layer_idx")?;
    let fix_dir = PathBuf::from(&args[3]);
    let attn_tier = parse_attn_tier(&args[4..]);

    let meta: BlockFixtureMeta =
        serde_json::from_str(&fs::read_to_string(fix_dir.join("meta.json")).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;

    let t0 = Instant::now();
    let weights = ResidentWeights::load(&pack, &manifest, Some(layer_idx))?;
    println!(
        "Loaded layer {layer_idx} ({:.2} GB) in {:.2}s",
        weights.total_device_bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    let mut engine = Magi2Engine::new(weights, meta.rows, RingAllToAll::single_rank(), attn_tier)?;

    let hidden_in = read_bytes(&fix_dir.join("hidden_in.bf16"))?;
    let rope_bytes = read_bytes(&fix_dir.join("rope.f32"))?;
    let perm_bytes = read_bytes(&fix_dir.join("perm.i32"))?;
    let inv_perm_bytes = read_bytes(&fix_dir.join("inv_perm.i32"))?;

    engine.ws.hidden_a.upload(&hidden_in)?;
    let perm_dev = DevBuf::alloc(perm_bytes.len())?;
    perm_dev.upload(&perm_bytes)?;
    let inv_perm_dev = DevBuf::alloc(inv_perm_bytes.len())?;
    inv_perm_dev.upload(&inv_perm_bytes)?;
    let rope_dev = DevBuf::alloc(rope_bytes.len())?;
    rope_dev.upload(&rope_bytes)?;

    let ctx = SeqContext {
        total_rows: meta.rows,
        local_rows: meta.rows,
        valid: meta.valid,
        keep_tail_block: meta.keep_tail_block.unwrap_or(meta.valid / 64),
        sizes: meta.sizes,
        perm_dev,
        inv_perm_dev,
        rope_dev,
    };

    let layer = engine.weights.layers[0];
    // Warmup + parity run
    let t_run = Instant::now();
    engine.run_layer(layer, &ctx)?;
    unsafe { cudaDeviceSynchronize() };
    let dt_ms = t_run.elapsed().as_secs_f64() * 1e3;

    let mut got_bytes = vec![0u8; hidden_in.len()];
    engine.ws.hidden_a.download(&mut got_bytes)?;
    let _ = fs::write(fix_dir.join("got.bf16"), &got_bytes);

    let ref_bf16 = read_bytes(&fix_dir.join("out_ref.bf16"))?;
    let (max_abs, rel_l2, cos) = compare_bf16(&got_bytes, &ref_bf16);
    println!(
        "[COMPARISON L{:02} {}] rows={} | time={:.2}ms | vs ref_bf16: max_abs={:.5}, rel_L2={:.4}%, cos={:.7}",
        layer_idx, attn_tier.label(), meta.rows, dt_ms, max_abs, rel_l2 * 100.0, cos
    );

    // 3 timed warm repeats
    let mut times = Vec::new();
    for _ in 0..3 {
        engine.ws.hidden_a.upload(&hidden_in)?;
        unsafe { cudaDeviceSynchronize() };
        let s = Instant::now();
        engine.run_layer(layer, &ctx)?;
        unsafe { cudaDeviceSynchronize() };
        times.push(s.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("[TIMING L{:02} {}] 3 warm repeats = {:?} ms (median {:.2} ms)", layer_idx, attn_tier.label(), times, times[1]);
    Ok(())
}

fn cmd_bench_ring(args: &[String]) -> Result<(), String> {
    if args.len() < 1 {
        return Err("Usage: fuego-magi2 bench-ring <rank>".into());
    }
    let rank: usize = args[0].parse().map_err(|_| "bad rank")?;
    let max_slot = 32 * 1024 * 1024; // 32 MiB RDMA slot (Clip1 Q fits in 1 round-trip, Clip2 Q in 2!)
    println!("[rank {rank}] Connecting 4-Ring dual-rail 200 GbE RoCEv2...");
    let mut ring = connect_ring4(rank, max_slot)?;
    println!("[rank {rank}] Connected!");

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

fn compare_bf16(a: &[u8], b: &[u8]) -> (f64, f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut max_abs = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut a_sq = 0.0f64;
    let mut b_sq = 0.0f64;
    let mut dot = 0.0f64;
    for (ca, cb) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
        let va = bf16_to_f32(u16::from_le_bytes([ca[0], ca[1]])) as f64;
        let vb = bf16_to_f32(u16::from_le_bytes([cb[0], cb[1]])) as f64;
        let d = (va - vb).abs();
        if d > max_abs { max_abs = d; }
        diff_sq += d * d;
        a_sq += va * va;
        b_sq += vb * vb;
        dot += va * vb;
    }
    let rel_l2 = (diff_sq / b_sq.max(1e-12)).sqrt();
    let cos = dot / (a_sq.sqrt() * b_sq.sqrt()).max(1e-12);
    (max_abs, rel_l2, cos)
}

fn parse_attn_tier(args: &[String]) -> AttentionTier {
    for i in 0..args.len() {
        if args[i] == "--attn" && i + 1 < args.len() {
            match args[i + 1].as_str() {
                "sol" => return AttentionTier::SolSparse { alpha: 1000 },
                "fp8" | "exact-fp8" => return AttentionTier::ExactFp8,
                _ => return AttentionTier::Exact,
            }
        }
    }
    AttentionTier::Exact
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    if args.len() < 6 {
        return Err(
            "Usage: fuego-magi2 serve <pack.fpack> <manifest.json> <rank> <world_size> <max_rows> <client_bind_or_ctrl_bind> [worker1:port worker2:port worker3:port]".into(),
        );
    }
    let pack = PathBuf::from(&args[0]);
    let manifest = PathBuf::from(&args[1]);
    let rank: usize = args[2].parse().map_err(|_| "bad rank")?;
    let world: usize = args[3].parse().map_err(|_| "bad world")?;
    let max_rows: usize = args[4].parse().map_err(|_| "bad max_rows")?;
    let bind_addr = &args[5];
    let worker_addrs: Vec<String> = args[6..].to_vec();

    let ring = if world == 4 {
        println!("[rank {rank}/{world}] Connecting 4-Ring dual-rail 200 GbE RoCEv2 BEFORE weight load...");
        connect_ring4(rank, 32 * 1024 * 1024)?
    } else {
        RingAllToAll::single_rank()
    };
    println!("[rank {rank}/{world}] 4-Ring RDMA connected!");

    let t0 = Instant::now();
    println!("[rank {rank}/{world}] Loading resident MAGI-2 pack {}...", pack.display());
    let weights = ResidentWeights::load(&pack, &manifest, None)?;
    println!(
        "[rank {rank}/{world}] Loaded {:.2} GB (all 40 layers resident!) in {:.1}s",
        weights.total_device_bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );

    let mut engine = Magi2Engine::new(weights, max_rows, ring, AttentionTier::Exact)?;
    run_daemon(&mut engine, bind_addr, bind_addr, &worker_addrs)
}

fn cmd_profile_layer(args: &[String]) -> Result<(), String> {
    if args.len() < 4 {
        return Err("Usage: fuego-magi2 profile-layer <pack.fpack> <manifest.json> <layer_idx> <total_rows> [--attn exact|fp8|sol]".into());
    }
    let pack = PathBuf::from(&args[0]);
    let manifest = PathBuf::from(&args[1]);
    let layer_idx: usize = args[2].parse().map_err(|_| "bad layer_idx")?;
    let total_rows: usize = args[3].parse().map_err(|_| "bad total_rows")?;
    let attn_tier = parse_attn_tier(&args[4..]);

    let weights = ResidentWeights::load(&pack, &manifest, Some(layer_idx))?;
    let lr = total_rows / weights.plan.world_size;
    let mut engine = Magi2Engine::new(weights, total_rows, RingAllToAll::single_rank(), attn_tier)?;

    let perm: Vec<i32> = (0..lr as i32).collect();
    let perm_dev = DevBuf::alloc(lr * 4)?;
    perm_dev.upload(unsafe { std::slice::from_raw_parts(perm.as_ptr().cast(), lr * 4) })?;
    let inv_perm_dev = DevBuf::alloc(lr * 4)?;
    inv_perm_dev.upload(unsafe { std::slice::from_raw_parts(perm.as_ptr().cast(), lr * 4) })?;
    let rope_dev = DevBuf::alloc(lr * 96 * 4)?;
    let ctx = SeqContext {
        total_rows,
        local_rows: lr,
        valid: total_rows,
        keep_tail_block: (total_rows - 512) / 64,
        sizes: [lr - 128, 64, 64],
        perm_dev,
        inv_perm_dev,
        rope_dev,
    };
    let layer = engine.weights.layers[0];
    // Warmup once, then profile!
    println!("--- PROFILE ({}) ---", attn_tier.label());
    engine.profile_layer_breakdown(layer, &ctx)?;
    println!("--- WARM RUN ({}) ---", attn_tier.label());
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
