use super::{connect_ring4, identity_device_context, load_checked_block};
use fuego_magi2::{
    check::{open_verified, BlockCase},
    config::{AttentionTier, ExpertTier, MAX_SINGLE_RANK_ROWS, MOD_VIDEO, NUM_MODALITY, WIDE_HIDDEN},
    cuda_ffi::DevBuf,
    engine::Magi2Engine,
    pack::RankPackManifest,
    ring_a2a::RingAllToAll,
    weights::ResidentWeights,
};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{BufReader, Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::Path,
};

const WORLD: usize = 4;
const ROW_BYTES: usize = WIDE_HIDDEN * 2;
const MAGIC: &[u8; 8] = b"FMAGI2R1";
const HEADER_BYTES: usize = 13 + 64;

pub(super) fn run(args: &[String]) -> Result<(), String> {
    match args {
        [cmd, case, sha, out, rank_pack @ ..] if cmd == "dump" => dump(case, sha, out, rank_pack),
        [cmd, sha, out, shards @ ..] if cmd == "gather" && shards.len() == 2 * WORLD => {
            gather(sha, out, shards)
        }
        _ => Err("Usage: fuego-magi2 check-ring dump <case.json> <case_sha256> <out> [<rank> <pack> <pack_sha256> <manifest>]\n       fuego-magi2 check-ring gather <case_sha256> <out> <rank0> <sha0> <rank1> <sha1> <rank2> <sha2> <rank3> <sha3>".into()),
    }
}

fn dump(case_path: &str, sha: &str, out: &str, rank_pack: &[String]) -> Result<(), String> {
    let (rank, world) = match rank_pack {
        [] => (0, 1),
        [rank, ..] if rank_pack.len() == 4 => {
            let rank = rank.parse::<usize>().map_err(|_| "invalid rank")?;
            if rank >= WORLD { return Err("rank must be in 0..4".into()); }
            (rank, WORLD)
        }
        _ => return Err("supply rank, pack, pack SHA-256 and manifest together".into()),
    };
    let case = BlockCase::open(Path::new(case_path), sha)?;
    if case.rows % world != 0 {
        return Err(format!("capture row count must be divisible by {world}"));
    }
    let local = case.rows / world;
    let rows = rank * local..(rank + 1) * local;
    let modality = case.read_modality()?;
    if modality.windows(2).any(|w| w[0] > w[1]) {
        return Err("captured block input must be modality-sorted".into());
    }
    let mut sizes = [0; NUM_MODALITY];
    for &m in &modality[rows.clone()] { sizes[usize::from(m)] += 1; }
    let rope = case.read_rope()?;
    let stride = rope.len() / case.rows;
    let rope_dev = DevBuf::alloc(local * stride)?;
    rope_dev.upload(&rope[rows.start * stride..rows.end * stride])?;
    drop(rope);
    let mut ctx = identity_device_context(case.rows, local, sizes, rope_dev, stride / size_of::<f32>())?;
    ctx.keep_tail_block = modality.partition_point(|&m| m == MOD_VIDEO) / 64;
    let hidden = case.read_hidden()?;

    let (weights, pack_sha, ring) = if let [_, pack, digest, manifest] = rank_pack {
        let weights = load_rank(&case, rank, pack, digest, manifest)?;
        (weights, digest.as_str(), connect_ring4(rank, 32 * 1024 * 1024)?)
    } else {
        (load_checked_block(&case, "check-ring")?, case.pack.sha256.as_str(), RingAllToAll::single_rank())
    };
    let layer = weights.layers[0];
    let mut engine = Magi2Engine::new(weights, case.rows, ring, AttentionTier::Exact, ExpertTier::Exact)?;
    engine.ws.hidden_a.upload(&hidden[rows.start * ROW_BYTES..rows.end * ROW_BYTES])?;
    drop(hidden);
    engine.run_layer(layer, &ctx)?;
    let mut bytes = vec![0; rows.len() * ROW_BYTES];
    engine.ws.hidden_a.download(&mut bytes)?;
    finite(&bytes).map_err(|e| format!("rank {rank}: {e}"))?;
    let header = header(case.rows, rank, &sha.to_ascii_lowercase());
    let prefix = if world == WORLD { &header[..] } else { &[] };
    write_output(out, |file| file.write_all(prefix).and_then(|_| file.write_all(&bytes)))?;
    let mut hash = Sha256::new();
    hash.update(prefix);
    hash.update(&bytes);
    let digest = fuego_bundle::digest_hex(hash.finalize().as_ref());
    println!("case_sha256={sha} layer={} rank={rank}/{world} rows={} pack_sha256={pack_sha} sha256={}",
        case.layer, rows.len(), std::str::from_utf8(&digest).expect("hex is ASCII"));
    Ok(())
}

fn load_rank(case: &BlockCase, rank: usize, pack: &str, digest: &str, manifest: &str) -> Result<ResidentWeights, String> {
    let reference = open_verified(&case.pack_manifest.path, &case.pack_manifest.sha256)?;
    let reference = RankPackManifest::read(BufReader::new(reference))?;
    reference.verify_pack_sha256(&case.pack.sha256)?;
    let local = RankPackManifest::read(BufReader::new(File::open(manifest).map_err(|e| format!("{manifest}: {e}"))?))?;
    if (reference.rank, reference.world_size) != (0, 1) || (local.rank, local.world_size) != (rank, WORLD)
        || local.source_checksums_sha256 != reference.source_checksums_sha256
    {
        return Err("rank pack must match the requested rank/world and the case pack's source checksums".into());
    }
    local.verify_pack_sha256(digest)?;
    let file = open_verified(Path::new(pack), digest)?;
    ResidentWeights::load_pack(file, local, Some(case.layer))
}

fn header(rows: usize, rank: usize, case_sha: &str) -> [u8; HEADER_BYTES] {
    let mut bytes = [0; HEADER_BYTES];
    bytes[..8].copy_from_slice(MAGIC);
    bytes[8] = rank as u8;
    bytes[9..13].copy_from_slice(&(rows as u32).to_le_bytes());
    bytes[13..].copy_from_slice(case_sha.as_bytes());
    bytes
}

fn gather(sha: &str, out: &str, paths: &[String]) -> Result<(), String> {
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("expected a 64-digit case SHA-256 digest".into());
    }
    let sha = sha.to_ascii_lowercase();
    let mut files = Vec::with_capacity(WORLD);
    let mut rows = 0;
    for (rank, pair) in paths.chunks_exact(2).enumerate() {
        let mut file = open_verified(Path::new(&pair[0]), &pair[1])?;
        let mut found = [0; HEADER_BYTES];
        file.read_exact(&mut found).map_err(|e| format!("rank {rank}: {e}"))?;
        if rank == 0 { rows = u32::from_le_bytes(found[9..13].try_into().unwrap()) as usize; }
        let bytes = rows / WORLD * ROW_BYTES;
        // Shards come from a case that also supports the single-rank dump.
        if !(1..=MAX_SINGLE_RANK_ROWS).contains(&rows) || rows % WORLD != 0 || found != header(rows, rank, &sha)
            || file.metadata().map_err(|e| e.to_string())?.len() != (HEADER_BYTES + bytes) as u64
        {
            return Err(format!("rank {rank}: wrong case, rank or shard geometry"));
        }
        files.push((file, bytes));
    }
    let mut hash = Sha256::new();
    write_output(out, |out| {
        let mut buf = [0; 64 * 1024];
        for (mut file, mut left) in files {
            while left != 0 {
                let size = left.min(buf.len());
                let chunk = &mut buf[..size];
                file.read_exact(chunk)?;
                finite(chunk)?;
                out.write_all(chunk)?;
                hash.update(chunk);
                left -= size;
            }
        }
        Ok(())
    })?;
    let digest = fuego_bundle::digest_hex(hash.finalize().as_ref());
    println!("case_sha256={sha} rows={rows} sha256={}", std::str::from_utf8(&digest).expect("hex is ASCII"));
    Ok(())
}

fn finite(bytes: &[u8]) -> std::io::Result<()> {
    if bytes.chunks_exact(2).any(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7f80 == 0x7f80) {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "nonfinite BF16 output"));
    }
    Ok(())
}

fn write_output(path: &str, write: impl FnOnce(&mut File) -> std::io::Result<()>) -> Result<(), String> {
    let mut file = OpenOptions::new().write(true).create_new(true).mode(0o600)
        .open(path).map_err(|e| format!("{path}: {e}"))?;
    write(&mut file).map_err(|e| {
        drop(file);
        let _ = fs::remove_file(path);
        format!("{path}: {e}")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gathers_in_capture_order_and_refuses_a_misplaced_shard() {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("fuego-check-ring-{}-{stamp}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let sha = "1".repeat(64);
        let mut paths = Vec::new();
        for rank in 0..4 {
            let path = dir.join(format!("rank{rank}"));
            let mut shard = header(8, rank, &sha).to_vec();
            for row in 0..2 {
                let bits = 0x3f80u16 + (rank * 2 + row) as u16;
                shard.extend(bits.to_le_bytes().repeat(WIDE_HIDDEN));
            }
            fs::write(&path, &shard).unwrap();
            let digest = fuego_bundle::digest_hex(Sha256::digest(shard).as_ref());
            paths.push(path.to_str().unwrap().to_owned());
            paths.push(std::str::from_utf8(&digest).unwrap().to_owned());
        }
        let out = dir.join("ordered");
        gather(&sha, out.to_str().unwrap(), &paths).unwrap();
        let result = fs::read(out).unwrap();
        assert_eq!(result.len(), 8 * ROW_BYTES);
        for (row, bytes) in result.chunks_exact(ROW_BYTES).enumerate() {
            assert_eq!(bytes, (0x3f80u16 + row as u16).to_le_bytes().repeat(WIDE_HIDDEN));
        }
        paths.rotate_left(2);
        let out = dir.join("misordered");
        assert_eq!(gather(&sha, out.to_str().unwrap(), &paths).unwrap_err(), "rank 0: wrong case, rank or shard geometry");
        assert!(!out.exists());
        fs::remove_dir_all(dir).unwrap();
    }
}
