use crate::config::MOE_EXPERTS_PER_HEAD;

/// Stable expert buckets. `order` maps sorted rows to original route slots;
/// `inverse` maps original slots back to sorted rows for the weighted reduce.
type ExpertBuckets = ([i32; MOE_EXPERTS_PER_HEAD], [i32; MOE_EXPERTS_PER_HEAD + 1]);

pub(crate) fn expert_order(
    ids: &[i32],
    order: &mut [i32],
    inverse: &mut [i32],
) -> Result<ExpertBuckets, String> {
    let mut counts = [0; MOE_EXPERTS_PER_HEAD];
    for &e in ids {
        let count = counts.get_mut(e as usize).ok_or_else(|| format!("invalid router expert ID {e}"))?;
        *count += 1;
    }
    let mut offsets = [0; MOE_EXPERTS_PER_HEAD + 1];
    for e in 0..MOE_EXPERTS_PER_HEAD {
        offsets[e + 1] = offsets[e] + counts[e];
    }
    let mut cursor = offsets;
    for (slot, &e) in ids.iter().enumerate() {
        let dst = cursor[e as usize];
        cursor[e as usize] = dst + 1;
        order[dst as usize] = slot as i32;
        inverse[slot] = dst;
    }
    Ok((counts, offsets))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{MOE_ROUTE_SCALE, MOE_TOP_K};

    // Scalar oracle for the CUDA router, not a CPU execution of its GPU kernel.
    fn pick(logits: &[f32; 256], bias: &[f32; 256]) -> ([usize; MOE_TOP_K], [f32; MOE_TOP_K]) {
        let sigmoid = logits.map(|v| 1.0 / (1.0 + (-v).exp()));
        let mut scores = std::array::from_fn::<_, 256, _>(|i| sigmoid[i] + bias[i]);
        let mut ids = [0; MOE_TOP_K];
        for id in &mut ids {
            let mut best = 0;
            for i in 1..scores.len() {
                if scores[i] > scores[best] {
                    best = i;
                }
            }
            *id = best;
            scores[best] = f32::NEG_INFINITY;
        }
        let weights = ids.map(|id| sigmoid[id]);
        let factor = MOE_ROUTE_SCALE / weights.iter().sum::<f32>().max(1.0e-12);
        (ids, weights.map(|w| w * factor))
    }

    #[test]
    fn eighth_place_tie_picks_lower_expert_and_bias_does_not_weight() {
        let mut bias = [0.0; 256];
        bias[249..].fill(2.0);
        for id in [5, 20, 100, 200, 247] {
            bias[id] = 1.0;
        }
        let (ids, weights) = pick(&[0.0; 256], &bias);
        assert_eq!(ids, [249, 250, 251, 252, 253, 254, 255, 5]);
        assert_eq!(weights, [0.645; 8]);
        assert_eq!(pick(&[0.0; 256], &[0.0; 256]).0, [0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn stable_bucket_order_and_inverse() {
        let mut order = [-1; 6];
        let mut inverse = [-1; 6];
        let (counts, offsets) = expert_order(&[2, 0, 2, 1, 0, 2], &mut order, &mut inverse).unwrap();
        assert_eq!(order, [1, 4, 3, 0, 2, 5]);
        assert_eq!(inverse, [3, 0, 4, 2, 1, 5]);
        assert_eq!(counts[..4], [2, 1, 3, 0]);
        assert_eq!(offsets[..5], [0, 2, 3, 6, 6]);
    }

    #[test]
    fn invalid_expert_id_returns_an_error_before_permutation() {
        for id in [-1, 256] {
            let mut order = [-1; 2];
            let mut inverse = [-1; 2];
            let error = expert_order(&[255, id], &mut order, &mut inverse).unwrap_err();
            assert_eq!(error, format!("invalid router expert ID {id}"));
            assert_eq!((order, inverse), ([-1; 2], [-1; 2]));
        }
    }

    fn route_rows(rows: usize, assignments: i32, high_bucket: i32) {
        let ids: Vec<_> = (0..rows * MOE_TOP_K).map(|i| (i % 256) as i32).collect();
        let mut order = vec![-1; ids.len()];
        let mut inverse = vec![-1; ids.len()];
        let (counts, offsets) = expert_order(&ids, &mut order, &mut inverse).unwrap();
        assert_eq!(offsets[256], assignments);
        assert_eq!(counts[255], high_bucket);
        assert_eq!(order.last(), Some(&(high_bucket * 256 - 1)));
        for (slot, &sorted) in inverse.iter().enumerate() {
            assert_eq!(order[sorted as usize], slot as i32);
        }
    }

    #[test]
    fn routes_17407_rows_without_losing_slots() {
        route_rows(17_407, 139_256, 543);
    }

    #[test]
    fn routes_53746_rows_without_losing_slots() {
        route_rows(53_746, 429_968, 1_679);
    }
}
