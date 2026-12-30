use super::{Distance, relative};
use crate::{
    check::accuracy::{
        COHORT_FACTOR, COHORT_MIN_ROWS, HEAD_MAX_FACTOR, NORM_FLOOR_FRACTION, REL_L2_FACTOR,
        ROW_MAX_FACTOR, ROW_Q95_FACTOR, qualify_routed_reference,
    },
    config::{MOE_EXPERTS_PER_HEAD, MOE_NUM_HEADS, MOE_SPLIT_DIM, MOE_TOP_K},
};
use serde::Serialize;

const HEAD_WIDTH: usize = MOE_SPLIT_DIM / MOE_NUM_HEADS;

#[derive(Debug, Serialize)]
pub struct ErrorPair {
    pub a: f64,
    pub candidate: f64,
}

impl ErrorPair {
    fn limit(&self, factor: f64) -> Distance {
        Distance::new(self.a, self.candidate, self.a * factor)
    }
}

#[derive(Debug, Serialize)]
pub struct ErrorTail {
    pub q95: ErrorPair,
    pub q999: ErrorPair,
    pub max: Distance,
    pub norm_floor: f64,
    pub floored_groups: usize,
}

#[derive(Debug, Serialize)]
pub struct Cohort {
    pub head: usize,
    pub expert: usize,
    pub rows: usize,
    pub error: ErrorPair,
}

#[derive(Debug, Serialize)]
pub struct Cohorts {
    pub factor: f64,
    pub min_rows: usize,
    pub eligible_groups: usize,
    pub small_groups: usize,
    pub failures: usize,
    pub worst_eligible: Option<Cohort>,
    pub worst_small: Option<Cohort>,
}

#[derive(Debug, Serialize)]
pub struct RoutedReport {
    pub a_max_abs: f64,
    pub rel_l2: Distance,
    pub row_q95: Distance,
    pub rows: ErrorTail,
    pub row_heads: ErrorTail,
    pub cohorts: Cohorts,
}

impl RoutedReport {
    pub fn passes(&self) -> bool {
        self.rel_l2.passes()
            && self.row_q95.passes()
            && self.rows.max.passes()
            && self.row_heads.max.passes()
            && self.cohorts.eligible_groups != 0
            && self.cohorts.failures == 0
    }
}

#[derive(Clone, Copy, Default)]
struct Sums {
    a: f64,
    candidate: f64,
    norm: f64,
}

impl Sums {
    fn add(&mut self, src: Self) {
        self.a += src.a;
        self.candidate += src.candidate;
        self.norm += src.norm;
    }

    fn error(self, floor: f64) -> ErrorPair {
        let denominator = self.norm.max(floor);
        ErrorPair {
            a: relative(self.a, denominator),
            candidate: relative(self.candidate, denominator),
        }
    }
}

fn norm_floor_sq(norms_sq: &mut [f64]) -> f64 {
    let midpoint = norms_sq.len() / 2;
    let even = norms_sq.len().is_multiple_of(2);
    let (lower, upper, _) = norms_sq.select_nth_unstable_by(midpoint, f64::total_cmp);
    let upper = upper.sqrt();
    let median = if even {
        let lower = lower.iter().copied().max_by(f64::total_cmp).unwrap().sqrt();
        (lower + upper) * 0.5
    } else {
        upper
    };
    (median * NORM_FLOOR_FRACTION).powi(2)
}

fn quantile(values: &mut [f64], per_mille: usize) -> f64 {
    // Linear interpolation, as used in the original-only calibration.
    let index = (values.len() - 1) * per_mille;
    let (_, at, hi) = values.select_nth_unstable_by(index / 1000, f64::total_cmp);
    let frac = (index % 1000) as f64 / 1000.0;
    if frac == 0.0 {
        *at
    } else {
        let next = hi.iter().copied().min_by(f64::total_cmp).unwrap();
        *at + (next - *at) * frac
    }
}

fn tail(groups: &[Sums], factor: f64, scratch: &mut Vec<f64>) -> ErrorTail {
    scratch.clear();
    scratch.extend(groups.iter().map(|x| x.norm));
    let floor = norm_floor_sq(scratch);
    let floored_groups = groups.iter().filter(|x| x.norm < floor).count();
    let mut stats = |side: fn(ErrorPair) -> f64| {
        scratch.clear();
        scratch.extend(groups.iter().map(|x| side(x.error(floor))));
        let max = scratch.iter().copied().fold(0.0, f64::max);
        (quantile(scratch, 950), quantile(scratch, 999), max)
    };
    let (a95, a999, amax) = stats(|x| x.a);
    let (c95, c999, cmax) = stats(|x| x.candidate);
    ErrorTail {
        q95: ErrorPair {
            a: a95,
            candidate: c95,
        },
        q999: ErrorPair {
            a: a999,
            candidate: c999,
        },
        max: Distance::new(amax, cmax, factor * amax),
        norm_floor: floor.sqrt(),
        floored_groups,
    }
}

fn summarize_cohorts(heads: &[Sums], ids: &[i32]) -> Cohorts {
    let mut cohorts = vec![(0, Sums::default()); MOE_NUM_HEADS * MOE_EXPERTS_PER_HEAD];
    for (group, (&head, experts)) in heads.iter().zip(ids.chunks_exact(MOE_TOP_K)).enumerate() {
        let head_id = group % MOE_NUM_HEADS;
        for &expert in experts {
            let (rows, sums) = &mut cohorts[head_id * MOE_EXPERTS_PER_HEAD + expert as usize];
            *rows += 1;
            sums.add(head);
        }
    }
    let mut result = Cohorts {
        factor: COHORT_FACTOR,
        min_rows: COHORT_MIN_ROWS,
        eligible_groups: 0,
        small_groups: 0,
        failures: 0,
        worst_eligible: None,
        worst_small: None,
    };
    let mut highest = [-1.0; 2];
    for (id, (rows, sums)) in cohorts
        .into_iter()
        .enumerate()
        .filter(|(_, (n, _))| *n != 0)
    {
        let error = sums.error(0.0);
        let ratio = if error.a == 0.0 && error.candidate == 0.0 {
            0.0
        } else {
            error.candidate / error.a
        };
        let eligible = rows >= COHORT_MIN_ROWS;
        let worst = if eligible {
            result.eligible_groups += 1;
            result.failures += usize::from(!error.limit(COHORT_FACTOR).passes());
            &mut result.worst_eligible
        } else {
            result.small_groups += 1;
            &mut result.worst_small
        };
        let highest = &mut highest[usize::from(eligible)];
        if ratio > *highest {
            *highest = ratio;
            *worst = Some(Cohort {
                head: id / MOE_EXPERTS_PER_HEAD,
                expert: id % MOE_EXPERTS_PER_HEAD,
                rows,
                error,
            });
        }
    }
    result
}

pub fn routed_distance(
    a: &[f32],
    candidate: &[f32],
    reference: &[f32],
    a_ids: &[i32],
) -> Result<RoutedReport, String> {
    if a.is_empty()
        || a.len() != candidate.len()
        || a.len() != reference.len()
        || !a.len().is_multiple_of(MOE_SPLIT_DIM)
        || a_ids.len() != a.len() / HEAD_WIDTH * MOE_TOP_K
    {
        return Err("invalid routed stage shape".into());
    }
    for ids in a_ids.chunks_exact(MOE_TOP_K) {
        let mut seen = [false; MOE_EXPERTS_PER_HEAD];
        for &id in ids {
            if !(0..MOE_EXPERTS_PER_HEAD as i32).contains(&id)
                || std::mem::replace(&mut seen[id as usize], true)
            {
                return Err("invalid expert ID in routed stage cohort".into());
            }
        }
    }
    let mut heads = Vec::with_capacity(a.len() / HEAD_WIDTH);
    let mut maximum_a = 0.0f64;
    for start in (0..a.len()).step_by(HEAD_WIDTH) {
        let mut head = Sums::default();
        for i in start..start + HEAD_WIDTH {
            let (av, cv, rv) = (a[i], candidate[i], reference[i]);
            if !av.is_finite() || !cv.is_finite() || !rv.is_finite() {
                return Err(format!("invalid routed stage value at {i}"));
            }
            let rv = f64::from(rv);
            let da = f64::from(av) - rv;
            let dc = f64::from(cv) - rv;
            maximum_a = maximum_a.max(da.abs());
            head.a += da * da;
            head.candidate += dc * dc;
            head.norm += rv * rv;
        }
        heads.push(head);
    }
    let mut total = Sums::default();
    let mut row_sums = Vec::with_capacity(heads.len() / MOE_NUM_HEADS);
    for heads in heads.chunks_exact(MOE_NUM_HEADS) {
        let mut row = Sums::default();
        heads.iter().for_each(|&head| row.add(head));
        row_sums.push(row);
        total.add(row);
    }
    let error = total.error(0.0);
    qualify_routed_reference("A", error.a, maximum_a)?;
    let mut scratch = Vec::with_capacity(heads.len());
    let rows = tail(&row_sums, ROW_MAX_FACTOR, &mut scratch);
    let row_heads = tail(&heads, HEAD_MAX_FACTOR, &mut scratch);
    let cohorts = summarize_cohorts(&heads, a_ids);
    Ok(RoutedReport {
        a_max_abs: maximum_a,
        rel_l2: error.limit(REL_L2_FACTOR),
        row_q95: rows.q95.limit(ROW_Q95_FACTOR),
        rows,
        row_heads,
        cohorts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bf16_to_f32, f32_to_bf16};

    #[test]
    fn rejects_routed_reference_from_another_input() {
        let n = 8 * MOE_SPLIT_DIM;
        let a = vec![1.0; n];
        let candidate = vec![1.0625; n];
        let ids = (0..8)
            .cycle()
            .take(8 * MOE_NUM_HEADS * MOE_TOP_K)
            .collect::<Vec<_>>();
        let correct = vec![1.0; n];
        assert!(!routed_distance(&a, &candidate, &correct, &ids).unwrap().passes());

        let unrelated = vec![2.0; n];
        let err = routed_distance(&a, &candidate, &unrelated, &ids).unwrap_err();
        assert!(err.starts_with("reference not accepted:"), "{err}");

        // One large error can fail the absolute guard even with small pooled error.
        let mut sparse = vec![1024.0; n];
        let exact = sparse.clone();
        sparse[0] = 900.0;
        let err = routed_distance(&exact, &exact, &sparse, &ids).unwrap_err();
        assert!(err.starts_with("reference not accepted:"), "{err}");
    }

    #[test]
    fn input_one_geometry_routes_sparse_faults_to_the_tail_and_scale_to_the_cohort() {
        let n = 2048 * MOE_SPLIT_DIM;
        let reference = vec![1.0; n];
        let a = vec![1.0 - 0.00390625; n];
        let mut candidate = a.clone();
        let mut ids = Vec::with_capacity(2048 * MOE_NUM_HEADS * MOE_TOP_K);
        for row in 0..2048 {
            for head in 0..MOE_NUM_HEADS {
                ids.extend(0..7);
                ids.push(match (row, head) {
                    (0..1937, 0) => 181,
                    (0..5, 1) => 192,
                    _ => 7,
                });
            }
        }
        let clean = routed_distance(&a, &a, &reference, &ids).unwrap();
        assert!(clean.passes());
        assert_eq!(clean.rel_l2.a, 0.00390625);
        assert_eq!(clean.a_max_abs, 0.00390625);
        assert_eq!(clean.cohorts.eligible_groups, 129);
        assert_eq!(clean.cohorts.small_groups, 1);

        // A replaced expert affects one row/head, not the pooled and p95 gates.
        let start = 41 * MOE_SPLIT_DIM + 14 * HEAD_WIDTH;
        candidate[start..start + HEAD_WIDTH].fill(0.875);
        let wrong = routed_distance(&a, &candidate, &reference, &ids).unwrap();
        assert!(wrong.rel_l2.passes() && wrong.row_q95.passes());
        assert!(!wrong.rows.max.passes() && !wrong.row_heads.max.passes());
        candidate[start..start + HEAD_WIDTH].copy_from_slice(&a[start..start + HEAD_WIDTH]);

        // Scale the contribution of the much-used head-0 expert, not the entire output.
        for row in 0..1937 {
            let start = row * MOE_SPLIT_DIM;
            candidate[start..start + HEAD_WIDTH].fill(1.62109375 - 0.625 * 1.01);
        }
        let scale = routed_distance(&a, &candidate, &reference, &ids).unwrap();
        assert!(!scale.rel_l2.passes());
        assert!(scale.cohorts.failures > 0);
        let cohort = scale.cohorts.worst_eligible.unwrap();
        assert_eq!((cohort.head, cohort.expert, cohort.rows), (0, 181, 1937));
        assert!(cohort.error.candidate > 1.5 * cohort.error.a);
        // At +0.5%, only the eligible cohort needs to fail.
        for row in 0..1937 {
            let start = row * MOE_SPLIT_DIM;
            candidate[start..start + HEAD_WIDTH].fill(1.30859375 - 0.3125 * 1.005);
        }
        let half_scale = routed_distance(&a, &candidate, &reference, &ids).unwrap();
        assert!(half_scale.rel_l2.passes() && half_scale.row_q95.passes());
        assert!(half_scale.rows.max.passes() && half_scale.row_heads.max.passes());
        assert!(!half_scale.passes());

        candidate.copy_from_slice(&a);
        for row in 0..5 {
            let start = row * MOE_SPLIT_DIM + HEAD_WIDTH;
            candidate[start..start + HEAD_WIDTH].fill(1.15234375 - 0.15625 * 1.01);
        }
        let rare = routed_distance(&a, &candidate, &reference, &ids).unwrap();
        assert!(rare.passes());
        let diagnostic = rare.cohorts.worst_small.unwrap();
        assert_eq!(
            (diagnostic.head, diagnostic.expert, diagnostic.rows),
            (1, 192, 5)
        );
        assert!(diagnostic.error.candidate > 1.25 * diagnostic.error.a);
        candidate.copy_from_slice(&a);

        // Swap only two unequal weights while keeping expert outputs attached to their IDs.
        let (x, y) = (0.25f32, 0.75f32);
        candidate[..HEAD_WIDTH].fill(a[0] + (1.25 - 0.75) * (x - y));
        let swapped = routed_distance(&a, &candidate, &reference, &ids).unwrap();
        assert!(!swapped.rows.max.passes() && !swapped.row_heads.max.passes());

        // Omission can improve the endpoint: this is a known blind control, not a detector.
        let cast = |x| bf16_to_f32(f32_to_bf16(x));
        let rounded = cast(1.003) - cast(1.003) + a[0];
        let omitted = 1.003f32 - cast(1.003) + a[0];
        assert_eq!(rounded, a[0]);
        candidate.fill(omitted);
        let better = routed_distance(&a, &candidate, &reference, &ids).unwrap();
        assert!(better.passes());
        assert!(better.rel_l2.candidate < better.rel_l2.a);
    }

    #[test]
    fn exactly_eight_rows_enters_the_cohort_gate() {
        let heads = vec![
            Sums {
                a: 1.0,
                candidate: 2.0,
                norm: 1.0
            };
            8 * MOE_NUM_HEADS
        ];
        let ids = (0..8)
            .cycle()
            .take(heads.len() * MOE_TOP_K)
            .collect::<Vec<_>>();
        let count = 7 * MOE_NUM_HEADS;
        let small = summarize_cohorts(&heads[..count], &ids[..count * MOE_TOP_K]);
        assert_eq!(
            (small.eligible_groups, small.small_groups, small.failures),
            (0, 128, 0)
        );
        let eligible = summarize_cohorts(&heads, &ids);
        assert_eq!(
            (
                eligible.eligible_groups,
                eligible.small_groups,
                eligible.failures
            ),
            (128, 0, 128)
        );
    }

    #[test]
    fn quiet_rows_and_heads_use_separate_median_floors() {
        let mut reference = vec![1.0; 4 * MOE_SPLIT_DIM];
        reference[..MOE_SPLIT_DIM].fill(0.0);
        reference[MOE_SPLIT_DIM..MOE_SPLIT_DIM + HEAD_WIDTH].fill(0.0);
        let mut c = reference.clone();
        c[0] = 0.01;
        let ids = (0..8)
            .cycle()
            .take(4 * MOE_NUM_HEADS * MOE_TOP_K)
            .collect::<Vec<_>>();
        let small = routed_distance(&reference, &reference, &reference, &ids).unwrap();
        assert_eq!(small.cohorts.eligible_groups, 0);
        assert!(!small.passes());
        let result = routed_distance(&reference, &c, &reference, &ids).unwrap();
        assert_eq!(result.rows.floored_groups, 1);
        assert_eq!(result.row_heads.floored_groups, 17);
        assert!((result.rows.norm_floor - 0.8907263859635234).abs() < 1e-14);
        assert!((result.row_heads.norm_floor - 0.22627416997969522).abs() < 1e-14);
        assert!(!result.passes());
        c[0] = f32::NAN;
        assert!(routed_distance(&reference, &c, &reference, &ids).is_err());
    }
}
