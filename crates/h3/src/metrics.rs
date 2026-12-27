#[derive(Clone, Copy, Debug)]
pub struct Difference {
    pub relative_l2: f64,
    pub max_absolute: f64,
    pub cosine: f64,
    reference_peak: f64,
}

impl Difference {
    pub fn passes_against_baseline(self, baseline: Self) -> bool {
        if baseline.passes_output(0.015, 0.9998) {
            return self.passes_output(0.015, 0.9998);
        }
        baseline.relative_l2.is_finite()
            && self.relative_l2 <= 1.25 * baseline.relative_l2
            && 1.0 - self.cosine <= 1.5625 * (1.0 - baseline.cosine)
            && self.within_peak_limit()
    }

    fn within_peak_limit(self) -> bool {
        self.max_absolute <= 0.05 * self.reference_peak
    }

    pub fn passes_output(self, relative_limit: f64, cosine_floor: f64) -> bool {
        self.relative_l2 <= relative_limit
            && self.cosine >= cosine_floor
            && self.within_peak_limit()
    }

    pub fn passes_update(self, baseline: Self) -> bool {
        baseline.relative_l2.is_finite() && self.relative_l2 <= 1.25 * baseline.relative_l2
    }
}

/// Use an input row stream to compare the block update rather than the full
/// output. Accumulate in f64 so large finite f32 inputs cannot overflow a sum.
pub fn difference(
    actual: &[f32],
    reference: &[f32],
    input: Option<&[f32]>,
) -> Result<Difference, String> {
    if actual.is_empty()
        || actual.len() != reference.len()
        || input.is_some_and(|x| x.len() != actual.len())
    {
        return Err("difference requires equally sized nonempty tensors".into());
    }
    let (mut aa, mut rr, mut ar, mut dd) = (0.0, 0.0, 0.0, 0.0);
    let (mut max_absolute, mut reference_peak) = (0.0f64, 0.0f64);
    for (i, (&a, &r)) in actual.iter().zip(reference).enumerate() {
        let x = f64::from(input.map_or(0.0, |row| row[i]));
        let (a, r) = (f64::from(a) - x, f64::from(r) - x);
        if !a.is_finite() || !r.is_finite() {
            return Err(format!("nonfinite value at element {i}"));
        }
        let err = (a - r).abs();
        aa += a * a;
        rr += r * r;
        ar += a * r;
        dd += err * err;
        max_absolute = max_absolute.max(err);
        reference_peak = reference_peak.max(r.abs());
    }
    Ok(Difference {
        relative_l2: if dd == 0.0 { 0.0 } else { (dd / rr).sqrt() },
        max_absolute,
        cosine: if dd == 0.0 {
            1.0
        } else if aa == 0.0 || rr == 0.0 {
            0.0
        } else {
            (ar / (aa * rr).sqrt()).clamp(-1.0, 1.0)
        },
        reference_peak,
    })
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn original_differences(
    original: &[f32],
    fp32: &[f32],
    input: &[f32],
) -> Result<(Difference, Difference), String> {
    let bad_reference = |detail: &str| format!("invalid H3 reference bundle: {detail}");
    let output = difference(original, fp32, None).map_err(|detail| bad_reference(&detail))?;
    if !output.relative_l2.is_finite() || output.relative_l2 > 0.05 {
        return Err(bad_reference("original BF16 output exceeds 5% relative L2"));
    }
    if !output.within_peak_limit() {
        return Err(bad_reference(
            "original BF16 output exceeds 5% of the FP32 peak",
        ));
    }
    let update =
        difference(original, fp32, Some(input)).map_err(|detail| bad_reference(&detail))?;
    if !update.relative_l2.is_finite() || update.relative_l2 > 0.10 {
        return Err(bad_reference(
            "original BF16 update exceeds 10% relative L2",
        ));
    }
    Ok((output, update))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_can_hide_a_bad_update() {
        let x = [1000.0, -1000.0];
        let truth = [1001.0, -999.0];
        let candidate = [1001.004, -998.996];
        let baseline = [1001.002, -998.998];
        assert!(difference(&candidate, &truth, None)
            .unwrap()
            .passes_output(0.015, 0.9998));
        let update = difference(&candidate, &truth, Some(&x)).unwrap();
        assert!(update.passes_output(0.015, 0.9998));
        let bf16 = difference(&baseline, &truth, Some(&x)).unwrap();
        assert!(!update.passes_update(bf16));
    }

    #[test]
    fn baseline_relaxes_only_the_relative_and_angular_bounds_if_needed() {
        let truth = [1.0, 0.0];
        let metric = |y| difference(&[1.0, y], &truth, None).unwrap();
        assert!(metric(0.014).passes_against_baseline(metric(0.01)));
        assert!(!metric(0.017).passes_against_baseline(metric(0.01)));
        assert!(metric(0.024).passes_against_baseline(metric(0.02)));
        assert!(!metric(0.026).passes_against_baseline(metric(0.02)));
        assert!(!metric(0.051).passes_against_baseline(metric(0.045)));

        let radial_baseline = difference(&[1.02, 0.0], &truth, None).unwrap();
        // An equally small error in the wrong direction breaks the cosine bound.
        assert!(!metric(0.02).passes_against_baseline(radial_baseline));
    }

    #[test]
    fn refuses_original_with_excess_relative_output_error() {
        let err = original_differences(&[1.04, 0.04], &[1.0, 0.0], &[0.0, 0.0]).unwrap_err();
        assert_eq!(
            err,
            "invalid H3 reference bundle: original BF16 output exceeds 5% relative L2"
        );
    }

    #[test]
    fn refuses_original_with_excess_peak_error() {
        let err = original_differences(&[1.06, 1.0], &[1.0, 1.0], &[0.0, 0.0]).unwrap_err();
        assert_eq!(
            err,
            "invalid H3 reference bundle: original BF16 output exceeds 5% of the FP32 peak"
        );
    }

    #[test]
    fn refuses_original_with_excess_relative_update_error() {
        let err = original_differences(&[1.02], &[1.0], &[0.9]).unwrap_err();
        assert_eq!(
            err,
            "invalid H3 reference bundle: original BF16 update exceeds 10% relative L2"
        );
    }

    #[test]
    fn refuses_nonfinite_original_reference() {
        let err = original_differences(&[f32::NAN], &[1.0], &[0.0]).unwrap_err();
        assert!(err.starts_with("invalid H3 reference bundle:"));
    }

    #[test]
    fn zero_reference_accepts_only_zero_and_refuses_nonfinite() {
        assert!(difference(&[0.0], &[0.0], None)
            .unwrap()
            .passes_output(0.015, 0.9998));
        assert!(!difference(&[1.0], &[0.0], None)
            .unwrap()
            .passes_output(0.015, 0.9998));
        assert!(difference(&[f32::INFINITY], &[0.0], None).is_err());
    }
}
