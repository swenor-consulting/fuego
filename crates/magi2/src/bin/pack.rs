use fuego_magi2::{
    config::ShardPlan,
    pack::{REPACK_COMMAND, RankPackManifest, build_rank_pack},
};
use std::{env, fs::File, io::BufReader, path::PathBuf, time::Instant};

const VERIFY_COMMAND: &str = "fuego-magi2-pack verify <pack.fpack> <manifest.json>";

fn verify(pack_path: &str, manifest_path: &str) -> Result<(), String> {
    let manifest = File::open(manifest_path).map_err(|e| format!("open {manifest_path}: {e}"))?;
    let manifest = RankPackManifest::read(BufReader::new(manifest))
        .map_err(|e| format!("{manifest_path}: {e}"))?;
    let mut pack = File::open(pack_path).map_err(|e| format!("open {pack_path}: {e}"))?;
    manifest
        .verify_pack(&mut pack)
        .map_err(|e| format!("{pack_path}: {e}"))?;
    println!("Verified {pack_path}: SHA-256 {}", manifest.pack_sha256);
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.get(1).is_some_and(|arg| arg == "verify") {
        if args.len() != 4 {
            eprintln!("Usage: {VERIFY_COMMAND}");
            std::process::exit(2);
        }
        if let Err(e) = verify(&args[2], &args[3]) {
            eprintln!("ERROR: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.len() != 6 && (args.len() != 8 || args[6] != "--layers") {
        eprintln!("Usage: {REPACK_COMMAND}\n       {VERIFY_COMMAND}");
        std::process::exit(2);
    }
    let model_dir = PathBuf::from(&args[1]);
    let out_dir = PathBuf::from(&args[2]);
    let rank: usize = args[3].parse().expect("rank");
    let world_size: usize = args[4].parse().expect("world_size");
    let checksums = PathBuf::from(&args[5]);
    let only_layers: Option<Vec<usize>> = args
        .get(7)
        .map(|layers| layers.split(',').map(|s| s.parse().expect("layer idx")).collect());
    let plan = ShardPlan::new(rank, world_size).expect("valid shard plan");

    std::fs::create_dir_all(&out_dir).expect("create out_dir");
    let data_path = out_dir.join(format!("magi2_rank{rank}_of_{world_size}.fpack"));
    let manifest_path = out_dir.join(format!("magi2_rank{rank}_of_{world_size}.manifest.json"));

    let t0 = Instant::now();
    let manifest = build_rank_pack(&model_dir, &checksums, &data_path, &manifest_path, plan, only_layers.as_deref())
        .unwrap_or_else(|e| {
            eprintln!("ERROR: {e}");
            std::process::exit(1);
        });
    println!(
        "Packed rank {}/{} -> {} ({:.2} GB, {} tensors) in {:.1}s",
        rank,
        world_size,
        data_path.display(),
        manifest.total_bytes as f64 / 1e9,
        manifest.tensors.len(),
        t0.elapsed().as_secs_f64()
    );
}
