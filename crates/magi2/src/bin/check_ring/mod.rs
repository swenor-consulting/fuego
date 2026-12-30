use super::{bind_case, check_block_pack, connect_ring4, identity_device_context, read_case_pack_manifest};
use fuego_magi2::{
    check::{open_verified, BlockCase, BlockCaseMetadata},
    config::{AttentionTier, ExpertTier, MOD_VIDEO, NUM_MODALITY, WIDE_HIDDEN},
    cuda_ffi::DevBuf,
    engine::{Magi2Engine, SeqContext},
    pack::RankPackManifest,
    ring_a2a::RingAllToAll,
    weights::CheckedRankPack,
};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{BufReader, Read, Write},
    num::NonZeroUsize,
    ops::Range,
    os::unix::fs::OpenOptionsExt,
    path::Path,
};

const WORLD: usize = 4;
const ROW_BYTES: usize = WIDE_HIDDEN * 2;
const MAGIC: &[u8; 8] = b"FMAGI2R1";
const HEADER_BYTES: usize = 13 + 64;
type CaseIdentity = [u8; 4 + 64]; // little-endian total rows, lowercase verified SHA-256
const INVALID_CASE: CaseIdentity = [0; 4 + 64];

pub(super) fn run(args: &[String]) -> Result<(), String> {
    match args {
        [cmd, case, sha, out, rank_pack @ ..] if cmd == "dump" => dump(case, sha, out, rank_pack),
        [cmd, case, sha, out, shards @ ..] if cmd == "gather" && shards.len() == 2 * WORLD => {
            gather(Path::new(case), sha, out, shards)
        }
        _ => Err("Usage: fuego-magi2 check-ring dump <case.json> <case_sha256> <out> [<rank> <pack> <pack_sha256> <manifest>]\n       fuego-magi2 check-ring gather <case.json> <case_sha256> <out> <rank0> <sha0> <rank1> <sha1> <rank2> <sha2> <rank3> <sha3>".into()),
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
    let case = BlockCaseMetadata::open(Path::new(case_path), sha).and_then(|case| {
        if case.rows % WORLD != 0 {
            return Err(format!("capture row count must be divisible by {WORLD}"));
        }
        Ok(case)
    });
    let identity = case.as_ref().map_or(INVALID_CASE, |case| case_identity(case.rows, sha));
    let (mut ring, agreement) = if world == WORLD {
        // Even a rank with a bad local case participates so its peers can refuse too.
        let mut ring = connect_ring4(rank, 32 * 1024 * 1024)?;
        let agreement = agree_case(&exchange(&mut ring, &identity));
        (ring, agreement)
    } else {
        (RingAllToAll::single_rank(), Ok(()))
    };

    let case = case?;
    agreement?;
    let layer_idx = case.layer;
    let local = case.rows / world;
    let rows = rank * local..(rank + 1) * local;
    let prepared = bind_case(case, |case| {
        if let [_, pack, digest, manifest] = rank_pack {
            check_rank_pack(case, rank, pack, digest, manifest)
        } else {
            check_block_pack(case, "check-ring")
        }
    }).and_then(|(case, pack)| prepare_dump(case, pack, &rows));
    let (mut engine, ctx, case_pack_sha) = agreed(prepared, "prepare check-ring dump", |status| {
        if world == WORLD { failed_rank(exchange(&mut ring, &status)) } else { None }
    })?;
    engine.ring = ring;
    let layer = engine.weights.layers[0];
    let peer_rows = NonZeroUsize::new(ctx.total_rows / WORLD).expect("validated four-rank row count");
    let invalid_route = engine.run_ring_comparison_layer(layer, &ctx, peer_rows)?;
    let local_output = if invalid_route {
        Err(format!("rank {rank}: nonfinite router scores in check-ring dump"))
    } else {
        let mut bytes = vec![0; local * ROW_BYTES];
        engine.ws.hidden_a.download(&mut bytes)
            .and_then(|()| finite(&bytes).map_err(|e| e.to_string()))
            .map(|()| bytes)
            .map_err(|e| format!("rank {rank}: {e}"))
    };
    let bytes = agreed(local_output, "complete check-ring dump", |status| {
        if world == WORLD { failed_rank(exchange(&mut engine.ring, &status)) } else { None }
    })?;
    let header = header(rank, &identity);
    let prefix = if world == WORLD { &header[..] } else { &[] };
    write_output(out, |file| file.write_all(prefix).and_then(|_| file.write_all(&bytes)))?;
    let mut hash = Sha256::new();
    hash.update(prefix);
    hash.update(&bytes);
    let digest = fuego_bundle::digest_hex(hash.finalize().as_ref());
    let pack_sha = rank_pack.get(2).map_or(case_pack_sha.as_str(), String::as_str);
    println!("case_sha256={sha} layer={layer_idx} rank={rank}/{world} rows={local} pack_sha256={pack_sha} sha256={}",
        std::str::from_utf8(&digest).expect("hex is ASCII"));
    Ok(())
}

// Even a failed rank reports to peers before returning. Successful ranks
// cannot start the next phase or write a shard after a refused vote.
fn agreed<T>(
    local: Result<T, String>, action: &str, vote: impl FnOnce([u8; 1]) -> Option<usize>,
) -> Result<T, String> {
    let peer = vote([u8::from(local.is_ok())]);
    let value = local?;
    if let Some(rank) = peer {
        return Err(format!("rank {rank}: could not {action}"));
    }
    Ok(value)
}

fn failed_rank(status: [[u8; 1]; WORLD]) -> Option<usize> {
    status.iter().position(|&word| word != [1])
}

fn case_identity(rows: usize, sha: &str) -> CaseIdentity {
    let mut bytes = INVALID_CASE;
    bytes[..4].copy_from_slice(&(rows as u32).to_le_bytes());
    bytes[4..].copy_from_slice(sha.as_bytes());
    bytes[4..].make_ascii_lowercase();
    bytes
}

fn exchange<const N: usize>(ring: &mut RingAllToAll, local: &[u8; N]) -> [[u8; N]; WORLD] {
    let mut received = [[0; N]; WORLD];
    let [r0, r1, r2, r3] = &mut received;
    ring.all_to_all(&[local.as_slice(); WORLD], &mut [r0, r1, r2, r3]);
    received
}

fn agree_case(identities: &[CaseIdentity; WORLD]) -> Result<(), String> {
    if let Some(peer) = identities.iter().position(|identity| *identity == INVALID_CASE) {
        return Err(format!("rank {peer}: invalid check-ring case"));
    }
    if identities[1..].iter().any(|identity| *identity != identities[0]) {
        return Err("check-ring case SHA-256 or row count differs across ranks".into());
    }
    Ok(())
}

fn check_rank_pack(case: &BlockCaseMetadata, rank: usize, pack: &str, digest: &str, manifest: &str) -> Result<CheckedRankPack, String> {
    let reference = read_case_pack_manifest(case, "check-ring")?;
    let local = RankPackManifest::read(BufReader::new(File::open(manifest).map_err(|e| format!("{manifest}: {e}"))?))?;
    if (local.rank, local.world_size) != (rank, WORLD)
        || local.source_checksums_sha256 != reference.source_checksums_sha256
    {
        return Err("rank pack must match the requested rank/world and the case pack's source checksums".into());
    }
    local.verify_pack_sha256(digest)?;
    let file = open_verified(Path::new(pack), digest)?;
    CheckedRankPack::new(file, local)
}

fn prepare_dump(case: BlockCase, pack: CheckedRankPack, rows: &Range<usize>) -> Result<(Magi2Engine, SeqContext, String), String> {
    let modality = case.read_modality()?;
    if modality.windows(2).any(|w| w[0] > w[1]) {
        return Err("captured block input must be modality-sorted".into());
    }
    let mut sizes = [0; NUM_MODALITY];
    for &m in &modality[rows.clone()] { sizes[usize::from(m)] += 1; }
    let rope = case.read_rope()?;
    let stride = rope.len() / case.rows;
    let rope_dev = DevBuf::alloc(rows.len() * stride)?;
    rope_dev.upload(&rope[rows.start * stride..rows.end * stride])?;
    drop(rope);
    let mut ctx = identity_device_context(case.rows, rows.len(), sizes, rope_dev, stride / size_of::<f32>())?;
    ctx.keep_tail_block = modality.partition_point(|&m| m == MOD_VIDEO) / 64;
    let hidden = case.read_hidden()?;

    let weights = pack.load(Some(case.layer))?;
    let engine = Magi2Engine::new(weights, case.rows, RingAllToAll::single_rank(), AttentionTier::Exact, ExpertTier::Exact)?;
    engine.ws.hidden_a.upload(&hidden[rows.start * ROW_BYTES..rows.end * ROW_BYTES])?;
    Ok((engine, ctx, case.pack.sha256))
}

fn header(rank: usize, identity: &CaseIdentity) -> [u8; HEADER_BYTES] {
    let mut bytes = [0; HEADER_BYTES];
    bytes[..8].copy_from_slice(MAGIC);
    bytes[8] = rank as u8;
    bytes[9..].copy_from_slice(identity);
    bytes
}

fn gather(case: &Path, sha: &str, out: &str, paths: &[String]) -> Result<(), String> {
    let rows = BlockCaseMetadata::open(case, sha)?.rows;
    if rows % WORLD != 0 {
        return Err(format!("capture row count must be divisible by {WORLD}"));
    }
    let identity = case_identity(rows, sha);
    let bytes = rows / WORLD * ROW_BYTES;
    let mut files = Vec::with_capacity(WORLD);
    for (rank, pair) in paths.chunks_exact(2).enumerate() {
        let mut file = open_verified(Path::new(&pair[0]), &pair[1])?;
        let mut found = [0; HEADER_BYTES];
        file.read_exact(&mut found).map_err(|e| format!("rank {rank}: {e}"))?;
        if found != header(rank, &identity)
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
    fn four_rank_case_agreement_refuses_mismatched_digest_or_rows() {
        let lower = "a".repeat(64);
        let upper = "A".repeat(64);
        let baseline = case_identity(8, &lower);
        let mut ranks = [baseline; WORLD];
        ranks[3] = case_identity(8, &upper);
        assert_eq!(agree_case(&ranks), Ok(()));

        let other_case = "b".repeat(64);
        for mismatched in [case_identity(8, &other_case), case_identity(12, &lower)] {
            // Rank 0 can be the outlier too; every rank sees this source-ordered view.
            for rank in [0, 3] {
                ranks[rank] = mismatched;
                assert_eq!(
                    agree_case(&ranks).unwrap_err(),
                    "check-ring case SHA-256 or row count differs across ranks",
                );
                ranks[rank] = baseline;
            }
        }
        ranks[2] = INVALID_CASE;
        assert_eq!(agree_case(&ranks).unwrap_err(), "rank 2: invalid check-ring case");
    }

    #[test]
    fn numerical_failure_refuses_every_ranks_output_before_writing() {
        for failed in 0..WORLD {
            let mut statuses = [[1]; WORLD];
            statuses[failed] = [0];
            for rank in 0..WORLD {
                let output = if rank == failed { Err("nonfinite BF16 output".into()) } else { Ok(rank) };
                let result = agreed(output, "complete check-ring dump", |status| {
                    let mut ranks = statuses;
                    ranks[rank] = status;
                    failed_rank(ranks)
                });
                let expected = if rank == failed {
                    "nonfinite BF16 output".into()
                } else {
                    format!("rank {failed}: could not complete check-ring dump")
                };
                assert_eq!(result, Err(expected));
            }
        }
        let accepted = agreed(Ok(3), "complete check-ring dump", |status| failed_rank([status; WORLD]));
        assert_eq!(accepted, Ok(3));
    }

    #[test]
    fn gathers_in_capture_order_and_refuses_a_misplaced_shard() {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("fuego-check-ring-{}-{stamp}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let case = dir.join("case.json");
        let pin = serde_json::json!({"path": "placeholder", "sha256": "1".repeat(64)});
        let metadata = serde_json::json!({
            "layer": 2, "rows": 8, "pack": pin, "pack_manifest": pin,
            "bf16_a": pin, "bf16_b_math": pin, "fp32": pin,
        }).to_string();
        fs::write(dir.join("placeholder"), []).unwrap();
        fs::write(&case, &metadata).unwrap();
        let digest = fuego_bundle::digest_hex(Sha256::digest(metadata.as_bytes()).as_ref());
        let sha = std::str::from_utf8(&digest).unwrap();
        let shards = |rows| {
            let mut paths = Vec::new();
            for rank in 0..WORLD {
                let path = dir.join(format!("rank{rank}"));
                let mut shard = header(rank, &case_identity(rows, sha)).to_vec();
                for row in 0..rows / WORLD {
                    let bits = 0x3f80u16 + (rank * rows / WORLD + row) as u16;
                    shard.extend(bits.to_le_bytes().repeat(WIDE_HIDDEN));
                }
                fs::write(&path, &shard).unwrap();
                let digest = fuego_bundle::digest_hex(Sha256::digest(shard).as_ref());
                paths.push(path.to_str().unwrap().to_owned());
                paths.push(std::str::from_utf8(&digest).unwrap().to_owned());
            }
            paths
        };
        let mut paths = shards(8);
        let out = dir.join("ordered");
        gather(&case, sha, out.to_str().unwrap(), &paths).unwrap();
        let result = fs::read(out).unwrap();
        assert_eq!(result.len(), 8 * ROW_BYTES);
        for (row, bytes) in result.chunks_exact(ROW_BYTES).enumerate() {
            assert_eq!(bytes, (0x3f80u16 + row as u16).to_le_bytes().repeat(WIDE_HIDDEN));
        }
        paths.rotate_left(2);
        let out = dir.join("misordered");
        assert_eq!(gather(&case, sha, out.to_str().unwrap(), &paths).unwrap_err(), "rank 0: wrong case, rank or shard geometry");
        assert!(!out.exists());

        // All four shards agree with one another and name the right case hash, but not its rows.
        let out = dir.join("wrong-rows");
        assert_eq!(
            gather(&case, sha, out.to_str().unwrap(), &shards(4)).unwrap_err(),
            "rank 0: wrong case, rank or shard geometry"
        );
        assert!(!out.exists());
        fs::remove_dir_all(dir).unwrap();
    }
}
