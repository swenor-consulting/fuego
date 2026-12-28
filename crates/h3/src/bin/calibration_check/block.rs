// Copyright Fuego contributors. SPDX-License-Identifier: Apache-2.0
use std::{cmp::Reverse, collections::BinaryHeap};

pub const SEEDS: usize = 5;
pub const BLOCKS: [&str; 2] = ["state.b0.out", "state.b25.out"];
pub const ROWS: [&str; 3] = ["broad_l2", "top100_relative_rms", "full_l2_unbounded"];
const TOP: usize = 100;
const LIMIT: [f64; 2] = [1.10, 1.25];

#[derive(Clone, Copy)]
pub struct Scores {
    pub a: [f64; 3],
    pub b: Option<[f64; 3]>,
    pub candidate: Option<[f64; 3]>,
}

pub fn ratios(x: [f64; 3], a: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| x[i] / a[i])
}

pub fn scores(
    a: &[f32],
    b: Option<&[f32]>,
    candidate: Option<&[f32]>,
    w: &[f32],
) -> Result<Scores, String> {
    if w.len() <= TOP
        || a.len() != w.len()
        || b.is_some_and(|x| x.len() != w.len())
        || candidate.is_some_and(|x| x.len() != w.len())
    {
        return Err("block diagnostics require equal shapes with more than 100 elements".into());
    }
    let mut largest = BinaryHeap::with_capacity(TOP);
    for (i, &v) in w.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("nonfinite block witness at element {i}"));
        }
        // FP32 only; ties prefer the lower flat index.
        let rank = (v.abs().to_bits(), Reverse(i));
        if largest.len() < TOP {
            largest.push(Reverse(rank));
        } else if let Some(mut lower) = largest.peek_mut() {
            if rank > lower.0 {
                *lower = Reverse(rank);
            }
        }
    }
    let mut top: Vec<_> = largest
        .into_iter()
        .map(|Reverse((_, Reverse(i)))| i)
        .collect();
    top.sort_unstable();
    if top.iter().any(|&i| w[i] == 0.0) {
        return Err("zero FP32 denominator in top-100 row".into());
    }
    let measure = |x: &[f32]| -> Result<[f64; 3], String> {
        let (mut broad, mut huge, mut full) = (0.0, 0.0, 0.0);
        let mut top = top.iter().copied().peekable();
        for (i, (&x, &w)) in x.iter().zip(w).enumerate() {
            if !x.is_finite() {
                return Err(format!("nonfinite block observation at element {i}"));
            }
            let delta = f64::from(x) - f64::from(w);
            let square = delta * delta;
            full += square;
            if top.peek() == Some(&i) {
                top.next();
                let scaled = delta / f64::from(w);
                huge += scaled * scaled;
            } else {
                broad += square;
            }
        }
        Ok([broad.sqrt(), (huge / TOP as f64).sqrt(), full.sqrt()])
    };
    Ok(Scores {
        a: measure(a)?,
        b: b.map(measure).transpose()?,
        candidate: candidate.map(measure).transpose()?,
    })
}

pub fn fitness(values: [f64; SEEDS]) -> bool {
    values.iter().all(|v| v.is_finite() && *v >= 0.0)
        && values.iter().copied().fold(0.0, f64::max)
            <= 1.25 * values.iter().copied().fold(f64::INFINITY, f64::min)
}

pub fn geometric_mean(values: [f64; SEEDS]) -> f64 {
    (values.into_iter().map(f64::ln).sum::<f64>() / SEEDS as f64).exp()
}

pub fn row_limit(row: usize, control: f64) -> f64 {
    LIMIT[row] * control.max(1.0)
}

pub fn passes(row: usize, candidate: f64, control: f64) -> bool {
    candidate.is_finite() && control.is_finite() && candidate <= row_limit(row, control)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn altered_huge_element_fails_top_row_even_when_broad_row_passes() {
        let mut w = [1000.0; 120];
        w[TOP..].fill(10.0);
        let a = w.map(|x| x + 1.0);
        let mut f = a;
        f[0] += 100.0;
        let s = scores(&a, Some(&a), Some(&f), &w).unwrap();
        let candidate = ratios(s.candidate.unwrap(), s.a);
        assert_eq!(candidate[0], 1.0);
        assert!(passes(0, geometric_mean([candidate[0]; SEEDS]), 1.0));
        assert!(!passes(1, geometric_mean([candidate[1]; SEEDS]), 1.0));
    }

    #[test]
    fn spread_error_fails_broad_row_even_when_top_row_passes() {
        let mut w = [1000.0; 120];
        w[TOP..].fill(10.0);
        let a = w.map(|x| x + 1.0);
        let mut f = a;
        f[TOP..].fill(12.0);
        let s = scores(&a, None, Some(&f), &w).unwrap();
        let candidate = ratios(s.candidate.unwrap(), s.a);
        assert_eq!(candidate[0], 2.0);
        assert_eq!(candidate[1], 1.0);
        assert!(!passes(0, geometric_mean([candidate[0]; SEEDS]), 1.0));
        assert!(passes(1, candidate[1], 1.0));
    }

    #[test]
    fn unfit_original_ruler_refuses() {
        assert!(fitness([1.0, 1.1, 1.25, 1.0, 1.0]));
        assert!(!fitness([1.0, 1.1, 1.250001, 1.0, 1.0]));
        assert!(!fitness([f64::NAN, 1.0, 1.0, 1.0, 1.0]));
    }
}
