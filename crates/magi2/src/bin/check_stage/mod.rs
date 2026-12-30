use super::{bind_case, check_block_pack};
use fuego_magi2::{
    bf16_to_f32,
    check::{BlockCaseMetadata, Tap},
    config::{AttentionTier, ExpertTier, MOE_NUM_HEADS, MOE_TOP_K},
    engine::Magi2Engine,
    ring_a2a::RingAllToAll,
    stage::{
        RoutedInputs, RoutedReport, RouterBlindShare, RouterReport, Routes, StageOutput, StageReference,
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
    router: RouterReport,
    case_sha256: &'a str,
    stage_reference_sha256: &'a str,
    rows: usize,
    router_blind_share: RouterBlindShare,
    unchanged_a_router: RouterReport,
    unchanged_a_routed: RoutedReport,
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
    let split = case.read_a_tap(Tap::MlpSplit)?;
    let raw_ids = case.read_a_tap(Tap::RouterIds)?;
    let raw_weights = case.read_a_tap(Tap::RouterWeights)?;
    let reference = StageReference::open(
        Path::new(ref_path),
        ref_digest,
        case_digest,
        rows,
        RoutedInputs {
            split: &split,
            ids: &raw_ids,
            weights: &raw_weights,
        },
    )?;
    let blind_share = router_blind_share(&reference.scores, &reference.radius)?;
    if split
        .chunks_exact(2)
        .any(|x| !bf16_to_f32(u16::from_le_bytes(x.try_into().unwrap())).is_finite())
    {
        return Err("nonfinite A split".into());
    }
    let a_ids = decode(&raw_ids, i64::from_le_bytes)
        .into_iter()
        .map(|id| i32::try_from(id).map_err(|_| "A router ID out of range"))
        .collect::<Result<Vec<_>, _>>()?;
    let a_weights = decode(&raw_weights, f32::from_le_bytes);
    drop(raw_ids);
    drop(raw_weights);
    let a_scores = decode(&case.read_a_tap(Tap::RouterScores)?, f32::from_le_bytes);
    let a_routed = bf16(&case.read_a_tap(Tap::RoutedOut)?);
    validate_routes(&a_ids, &a_weights)?;
    let ids = transpose_heads(&a_ids, rows, MOE_NUM_HEADS)
        .flat_map(i32::to_le_bytes)
        .collect::<Vec<_>>();
    let weights = transpose_heads(&a_weights, rows, MOE_NUM_HEADS)
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let a = || Routes {
        scores: &a_scores,
        ids: &a_ids,
        weights: &a_weights,
    };
    let routed_control = routed_distance(&a_routed, &a_routed, &reference.routed, &a_ids)?;
    let control = check_original_router(a(), &reference)?;
    if !control.passes() || !routed_control.passes() {
        return Err("unchanged original A did not pass stage qualification".into());
    }

    let weights_pack = pack.load(Some(case.layer))?;
    let mut engine = Magi2Engine::new(
        weights_pack,
        rows,
        RingAllToAll::single_rank(),
        AttentionTier::Exact,
        ExpertTier::Exact,
    )?;
    let (mut scores, mut sigmoid, mut native_ids, mut native_weights, mut routed) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut bias = Vec::new();
    engine.check_l02_stages(rows, &split, &ids, &weights, &mut |output, bytes| {
        match output {
            StageOutput::RouterBias => bias = decode(bytes, f32::from_le_bytes),
            StageOutput::Sigmoid => {
                sigmoid = transpose_heads(&decode(bytes, f32::from_le_bytes), MOE_NUM_HEADS, rows)
                    .collect()
            }
            StageOutput::Block(Tap::RouterScores) => {
                scores = transpose_heads(&decode(bytes, f32::from_le_bytes), MOE_NUM_HEADS, rows)
                    .collect()
            }
            StageOutput::Block(Tap::RouterIds) => {
                native_ids = transpose_heads(&decode(bytes, i32::from_le_bytes), MOE_NUM_HEADS, rows)
                    .collect()
            }
            StageOutput::Block(Tap::RouterWeights) => {
                native_weights =
                    transpose_heads(&decode(bytes, f32::from_le_bytes), MOE_NUM_HEADS, rows)
                        .collect()
            }
            StageOutput::Block(Tap::RoutedOut) => routed = bf16(bytes),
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
        &bias,
        &reference,
    )?;
    let routed = routed_distance(&a_routed, &routed, &reference.routed, &a_ids)?;
    let eligible_cohort = routed.cohorts.eligible_groups != 0;
    let passed = router.passes() && routed.passes() && eligible_cohort;
    let receipt = Receipt {
        router,
        case_sha256: case_digest,
        stage_reference_sha256: ref_digest,
        rows,
        router_blind_share: blind_share,
        unchanged_a_router: control,
        unchanged_a_routed: routed_control,
        routed,
        passed,
    };
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &receipt).map_err(|e| e.to_string())?;
    writeln!(out).map_err(|e| e.to_string())?;
    if !eligible_cohort {
        return Err("L02 stage failed: no eligible routed expert cohort".into());
    }
    if !passed {
        return Err("L02 stage failed".into());
    }
    Ok(())
}
