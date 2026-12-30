//! Numeric rules for same-input L02 offline replay. No serving entry point.
use crate::{
    check::{FileSpec, Tap, accuracy::ROUTER_RADIUS_DIVISOR, open_verified},
    config::{MOE_EXPERTS_PER_HEAD, MOE_NUM_HEADS, MOE_ROUTE_SCALE, MOE_SPLIT_DIM, MOE_TOP_K},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{io::Read, path::Path};

pub enum StageOutput {
    Block(Tap),
    Sigmoid,
    RouterBias,
}

mod routed;
pub use routed::{RoutedReport, routed_distance};

fn effective_radius(radius: f32) -> f64 {
    f64::from(radius) / ROUTER_RADIUS_DIVISOR
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    case_sha256: String,
    fp64_scores_f32: FileSpec,
    fp64_sigmoid_f32: FileSpec,
    score_radius: FileSpec,
    fp32_routed: FileSpec,
    fp32_routed_inputs: RoutedInputDigests,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RoutedInputDigests {
    split: String,
    ids: String,
    weights: String,
}

/// Exact, undecoded tensor payloads read from the pinned BF16 A capture.
pub struct RoutedInputs<'a> {
    pub split: &'a [u8],
    pub ids: &'a [u8],
    pub weights: &'a [u8],
}

pub struct StageReference {
    pub scores: Vec<f32>,
    pub sigmoid: Vec<f32>,
    pub radius: Vec<f32>,
    pub routed: Vec<f32>,
}

fn read_f32(spec: FileSpec, directory: &Path, elems: usize) -> Result<Vec<f32>, String> {
    let spec = spec.resolve(directory)?;
    let mut file = open_verified(&spec.path, &spec.sha256)?;
    let failure = |error: &dyn std::fmt::Display| format!("{}: {error}", spec.path.display());
    if file.metadata().map_err(|e| failure(&e))?.len() != elems as u64 * 4 {
        return Err(failure(&"wrong number of F32 elements"));
    }
    let mut values = Vec::with_capacity(elems);
    let mut bytes = [0; 65536];
    while values.len() < elems {
        let n = (elems - values.len()).min(bytes.len() / 4) * 4;
        file.read_exact(&mut bytes[..n]).map_err(|e| failure(&e))?;
        values.extend(
            bytes[..n]
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap())),
        );
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(failure(&"nonfinite stage reference"));
    }
    Ok(values)
}

impl StageReference {
    pub fn open(
        path: &Path,
        digest: &str,
        case_digest: &str,
        rows: usize,
        inputs: RoutedInputs<'_>,
    ) -> Result<Self, String> {
        let file = open_verified(path, digest)?;
        if file.metadata().map_err(|e| e.to_string())?.len() > 65536 {
            return Err("oversized stage manifest".into());
        }
        let spec: Manifest = serde_json::from_reader(file)
            .map_err(|e| format!("reference not accepted: parse stage manifest: {e}"))?;
        if !spec.case_sha256.eq_ignore_ascii_case(case_digest) {
            return Err("stage reference belongs to a different block case".into());
        }
        let expected = spec.fp32_routed_inputs;
        for (name, bytes, digest) in [
            ("split", inputs.split, expected.split),
            ("ids", inputs.ids, expected.ids),
            ("weights", inputs.weights, expected.weights),
        ] {
            let actual = fuego_bundle::digest_hex(Sha256::digest(bytes).as_ref());
            if !actual.eq_ignore_ascii_case(digest.as_bytes()) {
                return Err(format!("reference not accepted: FP32 routed {name} SHA-256 differs from A capture"));
            }
        }
        let directory = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .canonicalize()
            .map_err(|e| format!("resolve stage directory: {e}"))?;
        let n = rows
            .checked_mul(MOE_NUM_HEADS * MOE_EXPERTS_PER_HEAD)
            .ok_or("stage size overflow")?;
        Ok(Self {
            scores: read_f32(spec.fp64_scores_f32, &directory, n)?,
            sigmoid: read_f32(spec.fp64_sigmoid_f32, &directory, n)?,
            radius: read_f32(spec.score_radius, &directory, n)?,
            routed: read_f32(spec.fp32_routed, &directory, rows * MOE_SPLIT_DIM)?,
        })
    }
}

#[derive(Debug, PartialEq, Serialize)]
pub struct RouterBlindShare {
    pub overlapping_groups: usize,
    pub total_groups: usize,
    pub share: f64,
}

/// Count groups whose eighth and ninth biased reference score intervals touch or overlap.
/// The ranking and intervals depend on the independent reference, never on A or native routes.
pub fn router_blind_share(scores: &[f32], radius: &[f32]) -> Result<RouterBlindShare, String> {
    let width = MOE_EXPERTS_PER_HEAD;
    if scores.len() != radius.len()
        || scores.is_empty()
        || !scores.len().is_multiple_of(width * MOE_NUM_HEADS)
        || scores.iter().any(|v| !v.is_finite())
        || radius.iter().any(|&v| !v.is_finite() || v < 0.0)
    {
        return Err("invalid router reference scores or radii for blind share".into());
    }
    let mut ids: [usize; MOE_EXPERTS_PER_HEAD] = std::array::from_fn(|i| i);
    let mut overlapping_groups = 0;
    for (scores, radii) in scores.chunks_exact(width).zip(radius.chunks_exact(width)) {
        let rank = |&a: &usize, &b: &usize| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap()
                .then_with(|| a.cmp(&b))
        };
        let (top, ninth, _) = ids.select_nth_unstable_by(MOE_TOP_K, rank);
        let eighth = *top.iter().max_by(|a, b| rank(a, b)).unwrap();
        let ninth = *ninth;
        let gap = f64::from(scores[eighth]) - f64::from(scores[ninth]);
        if gap <= effective_radius(radii[eighth]) + effective_radius(radii[ninth]) {
            overlapping_groups += 1;
        }
    }
    let total_groups = scores.len() / width;
    Ok(RouterBlindShare {
        overlapping_groups,
        total_groups,
        share: overlapping_groups as f64 / total_groups as f64,
    })
}

/// Exchange the first two axes of a contiguous 3D tensor without touching slots.
pub fn transpose_heads<T: Copy>(
    values: &[T],
    outer: usize,
    inner: usize,
) -> impl Iterator<Item = T> + '_ {
    let width = values.len() / (outer * inner);
    (0..inner).flat_map(move |i| {
        (0..outer).flat_map(move |o| {
            let start = (o * inner + i) * width;
            values[start..start + width].iter().copied()
        })
    })
}

pub fn validate_routes(ids: &[i32], weights: &[f32]) -> Result<(), String> {
    if ids.len() != weights.len() || !ids.len().is_multiple_of(MOE_TOP_K) || ids.is_empty() {
        return Err("invalid route shape".into());
    }
    for (group, (ids, weights)) in ids
        .chunks_exact(MOE_TOP_K)
        .zip(weights.chunks_exact(MOE_TOP_K))
        .enumerate()
    {
        let mut seen = [false; MOE_EXPERTS_PER_HEAD];
        for (&id, &weight) in ids.iter().zip(weights) {
            if !(0..MOE_EXPERTS_PER_HEAD as i32).contains(&id)
                || !weight.is_finite()
                || weight < 0.0
            {
                return Err(format!("invalid expert ID or weight at group {group}"));
            }
            if std::mem::replace(&mut seen[id as usize], true) {
                return Err(format!("duplicate expert ID at group {group}"));
            }
        }
    }
    Ok(())
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Distance {
    pub a: f64,
    pub candidate: f64,
    pub limit: f64,
}

impl Distance {
    fn new(a: f64, candidate: f64, limit: f64) -> Self {
        Self {
            a,
            candidate,
            limit,
        }
    }

    pub fn passes(&self) -> bool {
        self.candidate <= self.limit
    }
}

#[derive(Debug, PartialEq, Serialize)]
pub struct StageDistance {
    pub rel_l2: Distance,
    pub row_q95: Distance,
    pub a_max_abs: f64,
    pub candidate_max_abs: f64,
}

fn relative(error_sq: f64, norm_sq: f64) -> f64 {
    if norm_sq == 0.0 {
        error_sq.sqrt()
    } else {
        (error_sq / norm_sq).sqrt()
    }
}

fn q95(rows: &mut [f64]) -> f64 {
    let index = (rows.len() * 95).div_ceil(100) - 1;
    *rows.select_nth_unstable_by(index, f64::total_cmp).1
}

fn distance(
    a: &[f32],
    candidate: &[f32],
    reference: &[f32],
    row_width: usize,
    floor: impl Fn(usize, f32) -> f64,
) -> Result<StageDistance, String> {
    if row_width == 0
        || a.is_empty()
        || a.len() != candidate.len()
        || a.len() != reference.len()
        || !a.len().is_multiple_of(row_width)
    {
        return Err("invalid stage distance shape".into());
    }
    let mut total = [0.0; 4];
    let mut maxima = [0.0f64; 2];
    let rows = a.len() / row_width;
    let mut q = [(); 3].map(|()| Vec::with_capacity(rows));
    for start in (0..a.len()).step_by(row_width) {
        let mut row = [0.0; 4];
        for i in start..start + row_width {
            let (a, c, r) = (a[i], candidate[i], reference[i]);
            let f = floor(i, r);
            if !a.is_finite() || !c.is_finite() || !r.is_finite() || !f.is_finite() || f < 0.0 {
                return Err(format!("invalid stage tensor value at {i}"));
            }
            let (da, dc) = (f64::from(a) - f64::from(r), f64::from(c) - f64::from(r));
            maxima[0] = maxima[0].max(da.abs());
            maxima[1] = maxima[1].max(dc.abs());
            for (s, v) in row.iter_mut().zip([da, dc, f, f64::from(r)]) {
                *s += v * v;
            }
        }
        for (sum, v) in total.iter_mut().zip(row) {
            *sum += v;
        }
        for (vals, v) in q.iter_mut().zip(row) {
            vals.push(relative(v, row[3]));
        }
    }
    let rel = total.map(|v| relative(v, total[3]));
    let high = q.each_mut().map(|vals| q95(vals));
    Ok(StageDistance {
        rel_l2: Distance::new(rel[0], rel[1], rel[2]),
        row_q95: Distance::new(high[0], high[1], high[2]),
        a_max_abs: maxima[0],
        candidate_max_abs: maxima[1],
    })
}

pub struct Routes<'a> {
    pub scores: &'a [f32],
    pub ids: &'a [i32],
    pub weights: &'a [f32],
}

#[derive(Debug, Serialize)]
pub struct RouterReport {
    pub score_consistency_faults: usize,
    pub scores: StageDistance,
    pub a_weight_max_abs: f64,
    pub candidate_weight_max_abs: f64,
    /// Relative to the weight computed from native sigmoids; JSON null if
    /// unavailable or unbounded (a nonzero weight with zero expected).
    pub candidate_weight_max_relative_deviation: Option<f64>,
    pub outside_score_bounds: usize,
    pub outside_sigmoid_bounds: usize,
    pub harmless_swaps: usize,
    pub invalid_groups: usize,
    pub weight_faults: usize,
}

impl RouterReport {
    pub fn passes(&self) -> bool {
        self.score_consistency_faults == 0
            && self.outside_score_bounds == 0
            && self.invalid_groups == 0
            && self.weight_faults == 0
            && self.outside_sigmoid_bounds == 0
    }
}

fn selected_scores_valid(ids: &[i32], scores: &[f32]) -> bool {
    let cutoff = ids
        .iter()
        .map(|&id| scores[id as usize])
        .fold(f32::INFINITY, f32::min);
    scores
        .iter()
        .enumerate()
        .all(|(id, &score)| score <= cutoff || ids.contains(&(id as i32)))
}

fn ordered_top_k_matches(ids: &[i32], scores: &[f32]) -> bool {
    let mut ranked: [i32; MOE_EXPERTS_PER_HEAD] = std::array::from_fn(|i| i as i32);
    let order = |&a: &i32, &b: &i32| {
        // Scores have already been checked finite. Numeric comparison
        // treats +0 and -0 as tied, as the CUDA comparisons do.
        scores[b as usize]
            .partial_cmp(&scores[a as usize])
            .unwrap()
            .then_with(|| a.cmp(&b))
    };
    let (top, _, _) = ranked.select_nth_unstable_by(MOE_TOP_K, order);
    top.sort_unstable_by(order);
    top == ids
}

fn score_in_bounds(got: f32, exact: f32, radius: f32) -> bool {
    (f64::from(got) - f64::from(exact)).abs() <= effective_radius(radius)
}

fn swaps(old: &[i32], new: &[i32], scores: &[f32], radius: &[f32]) -> Option<usize> {
    let mut lo = f64::NEG_INFINITY;
    let mut hi = f64::INFINITY;
    let mut removed = 0;
    for (&id, other) in old
        .iter()
        .map(|i| (i, new))
        .chain(new.iter().map(|i| (i, old)))
    {
        if !other.contains(&id) {
            let i = id as usize;
            lo = lo.max(f64::from(scores[i]) - effective_radius(radius[i]));
            hi = hi.min(f64::from(scores[i]) + effective_radius(radius[i]));
            removed += 1;
        }
    }
    (lo <= hi).then_some(removed / 2)
}

const NORMALIZER_FLOOR: f64 = 1e-12f32 as f64;
// MAGI-2 uses NVCC's default precise division. Seven effective positive-sum
// additions, a division and a multiplication fit within 16 FP32 unit
// roundoffs, including a different summation order.
const WEIGHT_REL_SLACK: f64 = 8.0 * f32::EPSILON as f64;

fn weight_intervals(ids: &[i32], sigmoid: &[f32], radii: &[f32]) -> [(f64, f64, f64); MOE_TOP_K] {
    let mut parts = [(0.0, 0.0, 0.0); MOE_TOP_K];
    let mut sums = [0.0; 3];
    for (&id, part) in ids.iter().zip(&mut parts) {
        let (p, r) = (
            f64::from(sigmoid[id as usize]),
            effective_radius(radii[id as usize]),
        );
        *part = (p, (p - r).max(0.0), (p + r).min(1.0));
        sums[0] += part.0;
        sums[1] += part.1;
        sums[2] += part.2;
    }
    let scale = f64::from(MOE_ROUTE_SCALE);
    parts.map(|(p, lo, hi)| {
        let center = scale * p / sums[0].max(NORMALIZER_FLOOR);
        let lower = scale * lo / (lo + sums[2] - hi).max(NORMALIZER_FLOOR);
        let upper = scale * hi / (hi + sums[1] - lo).max(NORMALIZER_FLOOR);
        (
            center,
            lower * (1.0 - WEIGHT_REL_SLACK),
            upper * (1.0 + WEIGHT_REL_SLACK),
        )
    })
}

pub fn check_original_router(
    a: Routes<'_>,
    reference: &StageReference,
) -> Result<RouterReport, String> {
    // A's sigmoids were not captured; judge its weights only by the intervals.
    check_router_impl(&a, &a, None, reference)
}

pub fn check_router(
    a: Routes<'_>,
    candidate: Routes<'_>,
    candidate_sigmoid: &[f32],
    router_bias: &[f32],
    reference: &StageReference,
) -> Result<RouterReport, String> {
    check_router_impl(
        &a,
        &candidate,
        Some((candidate_sigmoid, router_bias)),
        reference,
    )
}

fn check_router_impl(
    a: &Routes<'_>,
    candidate: &Routes<'_>,
    native_inputs: Option<(&[f32], &[f32])>,
    reference: &StageReference,
) -> Result<RouterReport, String> {
    validate_routes(a.ids, a.weights)?;
    if native_inputs.is_some() {
        validate_routes(candidate.ids, candidate.weights)?;
    }
    let e = MOE_EXPERTS_PER_HEAD;
    let k = MOE_TOP_K;
    let expected = a.ids.len() / k * e;
    if a.ids.len() != candidate.ids.len()
        || !a.ids.len().is_multiple_of(MOE_NUM_HEADS * k)
        || [
            a.scores,
            candidate.scores,
            &reference.scores,
            &reference.sigmoid,
            &reference.radius,
        ]
        .iter()
        .any(|b| b.len() != expected)
        || native_inputs.is_some_and(|(sigmoid, bias)| {
            sigmoid.len() != expected || bias.len() != MOE_NUM_HEADS * e
        })
        || reference.sigmoid.iter().any(|v| !(0.0..=1.0).contains(v))
    {
        return Err("router stage shapes or probabilities invalid".into());
    }
    let scores = distance(
        a.scores,
        candidate.scores,
        &reference.scores,
        MOE_NUM_HEADS * e,
        |i, _| effective_radius(reference.radius[i]),
    )?;
    let mut out = RouterReport {
        score_consistency_faults: 0,
        scores,
        a_weight_max_abs: 0.0,
        candidate_weight_max_abs: 0.0,
        candidate_weight_max_relative_deviation: None,
        outside_score_bounds: 0,
        outside_sigmoid_bounds: 0,
        harmless_swaps: 0,
        invalid_groups: 0,
        weight_faults: 0,
    };
    for group in 0..a.ids.len() / k {
        let route = group * k..(group + 1) * k;
        let bounds = group * e..(group + 1) * e;
        let a_ids = &a.ids[route.clone()];
        let ids = &candidate.ids[route.clone()];
        let original = &a.scores[bounds.clone()];
        let native = &candidate.scores[bounds.clone()];
        let r = &reference.scores[bounds.clone()];
        let radius = &reference.radius[bounds.clone()];
        let native_inputs = native_inputs.map(|(sigmoid, bias)| {
            let head = group % MOE_NUM_HEADS;
            (&sigmoid[bounds.clone()], &bias[head * e..(head + 1) * e])
        });
        let sigmoid = &reference.sigmoid[bounds];
        if !selected_scores_valid(a_ids, original)
            || !(0..e).all(|i| score_in_bounds(original[i], r[i], radius[i]))
        {
            return Err(format!(
                "A score intervals or top-8 invalid at group {group}"
            ));
        }
        let outside = (0..e)
            .filter(|&i| !score_in_bounds(native[i], r[i], radius[i]))
            .count();
        out.outside_score_bounds += outside;
        let selection_valid = if let Some((native_sigmoid, bias)) = native_inputs {
            out.outside_sigmoid_bounds += (0..e)
                .filter(|&i| {
                    !(0.0..=1.0).contains(&native_sigmoid[i])
                        || !score_in_bounds(native_sigmoid[i], sigmoid[i], radius[i])
                })
                .count();
            // The CUDA build preserves subnormals, and sc + bias has no
            // multiply to contract. Check the same single FP32 addition.
            let faults = (0..e)
                .filter(|&i| native[i] != native_sigmoid[i] + bias[i])
                .count();
            out.score_consistency_faults += faults;
            faults == 0 && ordered_top_k_matches(ids, native)
        } else {
            // The original may emit a different order within its top-8 set.
            true
        };
        match swaps(a_ids, ids, r, radius) {
            Some(n) if outside == 0 && selection_valid => out.harmless_swaps += n,
            _ => out.invalid_groups += 1,
        }
        let old_intervals = weight_intervals(a_ids, sigmoid, radius);
        let intervals = weight_intervals(ids, sigmoid, radius);
        let native_normalizer = native_inputs.and_then(|(sigmoid, _)| {
            let sum = ids.iter().try_fold(0.0, |sum, &id| {
                let p = f64::from(sigmoid[id as usize]);
                (0.0..=1.0).contains(&p).then_some(sum + p)
            })?;
            Some((sigmoid, sum.max(NORMALIZER_FLOOR)))
        });
        let original_weights = a.weights[route.clone()].iter().zip(&old_intervals);
        let candidate_weights = candidate.weights[route].iter().zip(&intervals);
        for (slot, ((&w, &(center, lo, hi)), (&got, &(expected, c_lo, c_hi)))) in
            original_weights.zip(candidate_weights).enumerate()
        {
            let w = f64::from(w);
            let got = f64::from(got);
            if w < lo || w > hi {
                return Err(format!("A weight outside FP32 bound at group {group}"));
            }
            out.a_weight_max_abs = out.a_weight_max_abs.max((w - center).abs());
            out.candidate_weight_max_abs = out.candidate_weight_max_abs.max((got - expected).abs());
            let mut weight_fault = got < c_lo || got > c_hi;
            if let Some((sigmoid, denominator)) = native_normalizer {
                let normalized =
                    f64::from(MOE_ROUTE_SCALE) * f64::from(sigmoid[ids[slot] as usize]) / denominator;
                let rel = if got == normalized {
                    0.0
                } else {
                    (got - normalized).abs() / normalized
                };
                let max = out.candidate_weight_max_relative_deviation.get_or_insert(0.0);
                *max = max.max(rel);
                weight_fault |= rel > WEIGHT_REL_SLACK;
            }
            out.weight_faults += usize::from(weight_fault);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_router(
        a: Routes<'_>,
        candidate: Routes<'_>,
        sigmoid: &[f32],
        reference: &StageReference,
    ) -> Result<RouterReport, String> {
        super::check_router(
            a,
            candidate,
            sigmoid,
            &[0.0; MOE_NUM_HEADS * MOE_EXPERTS_PER_HEAD],
            reference,
        )
    }

    fn fixture() -> (StageReference, Vec<i32>, Vec<f32>) {
        let mut scores = vec![0.01; MOE_NUM_HEADS * MOE_EXPERTS_PER_HEAD];
        for group in scores.chunks_exact_mut(MOE_EXPERTS_PER_HEAD) {
            group[..8].copy_from_slice(&[0.91, 0.83, 0.75, 0.67, 0.59, 0.51, 0.43, 0.35]);
            group[8] = 0.3499999;
        }
        let ids = (0..8)
            .cycle()
            .take(MOE_NUM_HEADS * MOE_TOP_K)
            .collect::<Vec<_>>();
        let mut weights = Vec::new();
        for group in scores.chunks_exact(MOE_EXPERTS_PER_HEAD) {
            let sum: f32 = group[..8].iter().sum();
            weights.extend(group[..8].iter().map(|p| p * (MOE_ROUTE_SCALE / sum)));
        }
        let reference = StageReference {
            scores: scores.clone(),
            sigmoid: scores,
            radius: vec![0.000125; MOE_NUM_HEADS * MOE_EXPERTS_PER_HEAD],
            routed: Vec::new(),
        };
        (reference, ids, weights)
    }

    fn routes<'a>(scores: &'a [f32], ids: &'a [i32], weights: &'a [f32]) -> Routes<'a> {
        Routes {
            scores,
            ids,
            weights,
        }
    }

    #[test]
    fn unchanged_a_passes_at_exactly_a_distance() {
        let (reference, ids, weights) = fixture();
        let mut captured = reference.scores.clone();
        captured[0] += 0.000001;
        let a = || routes(&captured, &ids, &weights);
        let report = check_original_router(a(), &reference).unwrap();
        assert!(report.passes(), "{report:?}");
        assert!(report.scores.rel_l2.a > 0.0);
        assert_eq!(report.scores.rel_l2.a, report.scores.rel_l2.candidate);
        assert_eq!(report.a_weight_max_abs, report.candidate_weight_max_abs);
    }

    #[test]
    fn original_router_rejects_an_unselected_captured_score_outside_the_interval() {
        let (reference, ids, weights) = fixture();
        let mut captured = reference.scores.clone();
        captured[119] = 0.02; // Not selected; the original IDs and weights are still correct.
        let error = check_original_router(routes(&captured, &ids, &weights), &reference).unwrap_err();
        assert_eq!(error, "A score intervals or top-8 invalid at group 0");
    }

    #[test]
    fn native_router_chain_rejects_an_unsupported_cutoff_swap() {
        let (reference, ids, weights) = fixture();
        let a = || routes(&reference.scores, &ids, &weights);
        let mut native_ids = ids.clone();
        native_ids[7] = 119;
        let bad = check_router(
            a(),
            routes(&reference.scores, &native_ids, &weights),
            &reference.sigmoid,
            &reference,
        )
        .unwrap();
        assert!(!bad.passes());
        assert_eq!((bad.invalid_groups, bad.harmless_swaps), (1, 0));

        let mut scores = reference.scores.clone();
        scores.swap(7, 8);
        native_ids[7] = 8;
        let mut native_weights = weights.clone();
        let sum: f32 = reference.sigmoid[..7].iter().sum::<f32>() + reference.sigmoid[8];
        native_weights[7] = reference.sigmoid[8] * (MOE_ROUTE_SCALE / sum);
        let near = check_router(
            a(),
            routes(&scores, &native_ids, &native_weights),
            &reference.sigmoid,
            &reference,
        )
        .unwrap();
        assert_eq!(near.score_consistency_faults, 2, "{near:?}");
        assert!(!near.passes());
    }

    #[test]
    fn native_router_chain_accepts_a_consistent_cutoff_swap() {
        let (reference, ids, weights) = fixture();
        let mut sigmoid = reference.sigmoid.clone();
        sigmoid.swap(7, 8);
        let mut native_ids = ids.clone();
        native_ids[7] = 8;
        let report = check_router(
            routes(&reference.scores, &ids, &weights),
            routes(&sigmoid, &native_ids, &weights),
            &sigmoid,
            &reference,
        )
        .unwrap();
        assert!(report.passes(), "{report:?}");
        assert_eq!((report.invalid_groups, report.harmless_swaps), (0, 1));
    }

    #[test]
    fn native_router_chain_rejects_a_score_one_ulp_off() {
        let (reference, ids, weights) = fixture();
        let mut scores = reference.scores.clone();
        scores[0] = scores[0].next_up();
        let report = check_router(
            routes(&reference.scores, &ids, &weights),
            routes(&scores, &ids, &weights),
            &reference.sigmoid,
            &reference,
        )
        .unwrap();
        assert_eq!(report.score_consistency_faults, 1, "{report:?}");
        assert_eq!(report.outside_score_bounds, 0);
        assert!(!report.passes());
    }

    #[test]
    fn native_router_chain_rejects_two_ids_in_the_wrong_order() {
        let (reference, ids, weights) = fixture();
        let mut native_ids = ids.clone();
        let mut native_weights = weights.clone();
        native_ids.swap(0, 1);
        native_weights.swap(0, 1);
        let report = check_router(
            routes(&reference.scores, &ids, &weights),
            routes(&reference.scores, &native_ids, &native_weights),
            &reference.sigmoid,
            &reference,
        )
        .unwrap();
        assert_eq!(report.invalid_groups, 1, "{report:?}");
        assert_eq!(report.score_consistency_faults, 0);
        assert!(!report.passes());
    }

    #[test]
    fn native_router_chain_rejects_the_higher_id_at_an_exact_tie() {
        let (reference, ids, weights) = fixture();
        let mut sigmoid = reference.sigmoid.clone();
        sigmoid[8] = sigmoid[7];
        let mut native_ids = ids.clone();
        native_ids[7] = 8;
        let report = check_router(
            routes(&reference.scores, &ids, &weights),
            routes(&sigmoid, &native_ids, &weights),
            &sigmoid,
            &reference,
        )
        .unwrap();
        assert_eq!(report.invalid_groups, 1, "{report:?}");
        assert_eq!(report.score_consistency_faults, 0);
        assert!(!report.passes());
    }

    #[test]
    fn native_router_chain_uses_each_heads_bias_on_every_row_and_preserves_subnormals() {
        let (mut reference, mut ids, mut weights) = fixture();
        let e = MOE_EXPERTS_PER_HEAD;
        let width = MOE_NUM_HEADS * e;
        let mut bias = vec![0.0; width];
        for (h, group) in bias.chunks_exact_mut(e).enumerate() {
            group[e - 2] = 0.015625 * (h + 1) as f32;
            group[e - 1] = f32::from_bits(1);
            reference.sigmoid[h * e + e - 1] = 0.0;
        }
        reference.sigmoid.extend_from_within(..);
        reference.radius.extend_from_within(..);
        ids.extend_from_within(..);
        weights.extend_from_within(..);
        reference.scores = reference
            .sigmoid
            .iter()
            .zip(bias.iter().cycle())
            .map(|(&s, &b)| s + b)
            .collect();
        let a = || routes(&reference.scores, &ids, &weights);
        let report = super::check_router(
            a(),
            routes(&reference.scores, &ids, &weights),
            &reference.sigmoid,
            &bias,
            &reference,
        )
        .unwrap();
        assert!(report.passes(), "{report:?}");

        let mut flushed = reference.scores.clone();
        flushed[width + e - 1] = 0.0;
        let report = super::check_router(
            a(),
            routes(&flushed, &ids, &weights),
            &reference.sigmoid,
            &bias,
            &reference,
        )
        .unwrap();
        assert_eq!(report.score_consistency_faults, 1, "{report:?}");
        assert!(!report.passes());
    }

    #[test]
    fn empirical_router_radius_applies_to_scores_and_cutoff() {
        let (reference, ids, weights) = fixture();
        let a = || routes(&reference.scores, &ids, &weights);
        let mut scores = reference.scores.clone();
        scores[MOE_EXPERTS_PER_HEAD - 1] += 0.00001;
        let outside = check_router(
            a(),
            routes(&scores, &ids, &weights),
            &reference.sigmoid,
            &reference,
        )
        .unwrap();
        assert_eq!(outside.outside_score_bounds, 1);
        assert!(!outside.passes());
        let mut sigmoid = reference.sigmoid.clone();
        sigmoid[MOE_EXPERTS_PER_HEAD - 1] += 0.00001;
        let outside = check_router(a(), a(), &sigmoid, &reference).unwrap();
        assert_eq!(outside.outside_sigmoid_bounds, 1);
        assert_eq!(outside.outside_score_bounds, 0);
        assert!(!outside.passes());
    }

    fn check_weight_inflation(count: usize) {
        let (mut reference, ids, mut weights) = fixture();
        reference.sigmoid[..8].fill(0.5);
        reference.scores[..8].fill(0.5);
        weights[..8].fill(0.645);
        let mut inflated = weights.clone();
        for w in &mut inflated[..count] {
            *w *= 1.00001;
        }
        let report = check_router(
            routes(&reference.scores, &ids, &weights),
            routes(&reference.scores, &ids, &inflated),
            &reference.sigmoid,
            &reference,
        )
        .unwrap();
        assert_eq!(report.weight_faults, count, "{report:?}");
        assert!(!report.passes());
        assert!((9.9e-6..1.02e-5).contains(&report.candidate_weight_max_relative_deviation.unwrap()));
        let original = check_original_router(
            routes(&reference.scores, &ids, &inflated),
            &reference,
        )
        .unwrap();
        assert!(original.passes(), "{original:?}");
        assert_eq!(original.candidate_weight_max_relative_deviation, None);
    }

    #[test]
    fn eight_weights_inflated_together_fail() {
        check_weight_inflation(8);
    }

    #[test]
    fn one_weight_inflated_alone_fails() {
        check_weight_inflation(1);
    }

    #[test]
    fn native_fp32_normalization_accepts_both_orders_and_the_floor() {
        let (mut reference, ids, mut weights) = fixture();
        reference.sigmoid[..MOE_EXPERTS_PER_HEAD].fill(0.0);
        reference.sigmoid[..8]
            .copy_from_slice(&[0.75, 4e-8, 4e-8, 4e-8, 4e-8, 4e-8, 4e-8, 4e-8]);
        reference.scores.clone_from(&reference.sigmoid);
        let sum: f32 = reference.sigmoid[..8].iter().sum();
        for (w, &p) in weights.iter_mut().zip(&reference.sigmoid[..8]) {
            *w = p * (MOE_ROUTE_SCALE / sum);
        }
        let a = || routes(&reference.scores, &ids, &weights);
        let mut reversed = weights.clone();
        let sum: f32 = reference.sigmoid[..8].iter().rev().sum();
        for (w, &p) in reversed.iter_mut().zip(&reference.sigmoid[..8]) {
            *w = p * (MOE_ROUTE_SCALE / sum);
        }
        assert_ne!(reversed[0], weights[0]);
        for native in [&weights, &reversed] {
            let report = check_router(
                a(),
                routes(&reference.scores, &ids, native),
                &reference.sigmoid,
                &reference,
            )
            .unwrap();
            assert!(report.passes(), "{report:?}");
        }

        reference.sigmoid[..8]
            .copy_from_slice(&[7e-14, 6e-14, 5e-14, 4e-14, 3e-14, 2e-14, 1e-14, 0.0]);
        reference.scores.clone_from(&reference.sigmoid);
        let mut floored = weights;
        for (w, &p) in floored.iter_mut().zip(&reference.sigmoid[..8]) {
            *w = p * (MOE_ROUTE_SCALE / 1e-12f32);
        }
        let native = || routes(&reference.scores, &ids, &floored);
        let report = check_router(native(), native(), &reference.sigmoid, &reference).unwrap();
        assert!(report.passes(), "{report:?}");
        let mut corrupted = floored.clone();
        corrupted[7] = 0.00001;
        let report = check_router(
            native(),
            routes(&reference.scores, &ids, &corrupted),
            &reference.sigmoid,
            &reference,
        )
        .unwrap();
        assert_eq!(report.weight_faults, 1);
        assert_eq!(report.candidate_weight_max_relative_deviation, Some(f64::INFINITY));
    }

    #[test]
    fn swapping_distinct_weights_without_ids_fails_even_with_same_sum() {
        let (reference, ids, weights) = fixture();
        let mut corrupted = weights.clone();
        corrupted.swap(0, 1);
        let bad = check_router(
            routes(&reference.scores, &ids, &weights),
            routes(&reference.scores, &ids, &corrupted),
            &reference.sigmoid,
            &reference,
        )
        .unwrap();
        assert!(!bad.passes());
        assert_eq!(bad.weight_faults, 2);
    }

    #[test]
    fn row_head_transpose_preserves_expert_weight_slot_alignment() {
        let row_major = [10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33];
        let head_major = transpose_heads(&row_major, 3, 2).collect::<Vec<_>>();
        assert_eq!(head_major, [10, 11, 20, 21, 30, 31, 12, 13, 22, 23, 32, 33]);
        assert_eq!(
            transpose_heads(&head_major, 2, 3).collect::<Vec<_>>(),
            row_major
        );
    }

    #[test]
    fn blind_share_counts_only_reference_rank_eight_nine_intervals() {
        let width = MOE_EXPERTS_PER_HEAD;
        let mut scores = vec![0.0; 2 * MOE_NUM_HEADS * width];
        let mut radii = vec![0.0; scores.len()];
        for group in scores.chunks_exact_mut(width) {
            group[140..147].fill(1.0);
            group[23] = 0.5;
            group[9] = 0.375;
        }
        // Touching intervals on the first row/head, and an exact tie on the second row.
        radii[23] = 1.5625;
        radii[9] = 1.5625;
        scores[MOE_NUM_HEADS * width + 9] = 0.5;
        // A wide interval much farther down the ranking is not the rank-nine interval.
        radii[width + 99] = 1.0;
        assert_eq!(
            router_blind_share(&scores, &radii).unwrap(),
            RouterBlindShare {
                overlapping_groups: 2,
                total_groups: 32,
                share: 0.0625
            },
        );
        radii[0] = -1.0;
        assert!(router_blind_share(&scores, &radii).is_err());
    }
}
