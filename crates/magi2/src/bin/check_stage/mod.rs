use super::{bind_case, check_block_pack};
use fuego_magi2::{
    bf16_to_f32,
    check::{BlockCaseMetadata, Tap},
    config::{AttentionTier, ExpertTier, MOE_NUM_HEADS, MOE_TOP_K},
    engine::Magi2Engine,
    ring_a2a::RingAllToAll,
    stage::{
        RoutedReport, RouterBlindShare, RouterReport, Routes, StageOutput, StageReference,
        check_original_router, check_router, routed_distance, router_blind_share, transpose_heads,
        validate_routes,
    },
};
use serde::Serialize;
use std::{
    io::{self, Write},
    path::Path,
};

fn decode<T, const N: usize>(bytes: &[u8], decode: impl Fn([u8; N]) -> T) -> Vec<T> {
    bytes
        .chunks_exact(N)
        .map(|c| decode(c.try_into().unwrap()))
        .collect()
}

fn bf16(bytes: &[u8]) -> Vec<f32> {
    decode(bytes, |b| bf16_to_f32(u16::from_le_bytes(b)))
}

#[derive(Serialize)]
struct Receipt<'a> {
    case_sha256: &'a str,
    stage_reference_sha256: &'a str,
    rows: usize,
    router_blind_share: RouterBlindShare,
    unchanged_a_router: RouterReport,
    unchanged_a_routed: RoutedReport,
    router: RouterReport,
    routed: RoutedReport,
    passed: bool,
}

pub(super) fn run(args: &[String]) -> Result<(), String> {
    let [case_path, case_digest, ref_path, ref_digest] = args else {
        return Err(
            "Usage: fuego-magi2 check-stage CASE CASE_SHA256 STAGE_JSON STAGE_SHA256".into(),
        );
    };
    let metadata = BlockCaseMetadata::open(Path::new(case_path), case_digest)?;
    if metadata.layer != 2 {
        return Err("check-stage supports only L02".into());
    }
    let (case, pack) = bind_case(metadata, |case| check_block_pack(case, "check-stage"))?;
    let rows = case.rows;
    let reference = StageReference::open(Path::new(ref_path), ref_digest, case_digest, rows)?;
    let blind_share = router_blind_share(&reference.scores, &reference.radius)?;
    let split = case.read_a_tap(Tap::MlpSplit)?;
    if split
        .chunks_exact(2)
        .any(|x| !bf16_to_f32(u16::from_le_bytes(x.try_into().unwrap())).is_finite())
    {
        return Err("nonfinite A split".into());
    }
    let a_ids = decode(&case.read_a_tap(Tap::RouterIds)?, i64::from_le_bytes)
        .into_iter()
        .map(|id| i32::try_from(id).map_err(|_| "A router ID out of range"))
        .collect::<Result<Vec<_>, _>>()?;
    let a_weights = decode(&case.read_a_tap(Tap::RouterWeights)?, f32::from_le_bytes);
    let a_routed = bf16(&case.read_a_tap(Tap::RoutedOut)?);
    validate_routes(&a_ids, &a_weights)?;
    let ids = transpose_heads(&a_ids, rows, MOE_NUM_HEADS)
        .flat_map(i32::to_le_bytes)
        .collect::<Vec<_>>();
    let weights = transpose_heads(&a_weights, rows, MOE_NUM_HEADS)
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let a = || Routes {
        scores: &reference.a_scores,
        ids: &a_ids,
        weights: &a_weights,
    };
    let control = check_original_router(a(), &reference)?;
    let routed_control = routed_distance(&a_routed, &a_routed, &reference.routed, &a_ids)?;
    if !control.passes() || !routed_control.passes() {
        return Err("unchanged original A did not pass stage qualification".into());
    }

    let weights_pack = pack.load(Some(case.layer))?;
    let layer = *weights_pack.layers.first().ok_or("pack lacks L02")?;
    let mut engine = Magi2Engine::new(
        weights_pack,
        rows,
        RingAllToAll::single_rank(),
        AttentionTier::Exact,
        ExpertTier::Exact,
    )?;
    let (mut scores, mut sigmoid, mut native_ids, mut native_weights, mut routed) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut bytes = Vec::new();
    engine.check_l02_stages(layer, rows, &split, &ids, &weights, &mut |output, dev| {
        let storage = match output {
            StageOutput::Block(tap) => tap,
            StageOutput::Sigmoid => Tap::RouterScores,
        };
        bytes.resize(storage.candidate_bytes(rows), 0);
        dev.download(&mut bytes)?;
        match output {
            StageOutput::Sigmoid => {
                sigmoid = transpose_heads(&decode(&bytes, f32::from_le_bytes), MOE_NUM_HEADS, rows)
                    .collect()
            }
            StageOutput::Block(Tap::RouterScores) => {
                scores = transpose_heads(&decode(&bytes, f32::from_le_bytes), MOE_NUM_HEADS, rows)
                    .collect()
            }
            StageOutput::Block(Tap::RouterIds) => {
                native_ids =
                    transpose_heads(&decode(&bytes, i32::from_le_bytes), MOE_NUM_HEADS, rows)
                        .collect()
            }
            StageOutput::Block(Tap::RouterWeights) => {
                native_weights =
                    transpose_heads(&decode(&bytes, f32::from_le_bytes), MOE_NUM_HEADS, rows)
                        .collect()
            }
            StageOutput::Block(Tap::RoutedOut) => routed = bf16(&bytes),
            _ => return Err("unexpected L02 stage output".into()),
        }
        Ok(())
    })?;
    if native_ids.len() != rows * MOE_NUM_HEADS * MOE_TOP_K {
        return Err("wrong number of native router IDs".into());
    }
    let router = check_router(
        a(),
        Routes {
            scores: &scores,
            ids: &native_ids,
            weights: &native_weights,
        },
        &sigmoid,
        &reference,
    )?;
    let routed = routed_distance(&a_routed, &routed, &reference.routed, &a_ids)?;
    let passed = router.passes() && routed.passes();
    let receipt = Receipt {
        case_sha256: case_digest,
        stage_reference_sha256: ref_digest,
        rows,
        router_blind_share: blind_share,
        unchanged_a_router: control,
        unchanged_a_routed: routed_control,
        router,
        routed,
        passed,
    };
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &receipt).map_err(|e| e.to_string())?;
    writeln!(out).map_err(|e| e.to_string())?;
    if !passed {
        return Err("L02 stage failed".into());
    }
    Ok(())
}
