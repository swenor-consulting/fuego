// Singularity dense modulation follows Diffusers' transformer_minimax_h3.py
// at 0fe91f0368fa636e43701120873fd4270a2e0915; see NOTICE.
use crate::block::{linear, silu};

fn project(input: &[f64], projection: &[f64], bias: &[f64], out: &mut [f64]) {
    linear(input, projection, out);
    for (x, b) in out.iter_mut().zip(bias) {
        *x += b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_modulation_activates_before_projection_and_bias() {
        let mut out = [0.0; 2];
        let x = 2.0_f64.ln();
        // Singularity's dense input precedes SiLU.
        project(
            &[silu(x), silu(-x)],
            &[2., -3., 1., 1.],
            &[1., -2.],
            &mut out,
        );
        assert!((out[0] - (1.0 + 7.0 / 3.0 * x)).abs() < 1e-12);
        assert!((out[1] - (-2.0 + x / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn fl2va_projects_the_supplied_post_activation_coordinates() {
        let levels = [[2., -1.], [-3., 4.]];
        let weights = [3., 5., -4., 1., 0., 2.];
        let bias = [1., -2., 4.];
        let mut table = [[0.; 3]; 2];
        for (x, out) in levels.iter().zip(&mut table) {
            project(x, &weights, &bias, out);
        }
        // Different levels and modalities select different affine vectors;
        // applying another SiLU to FL2VA coordinates changes both assertions.
        assert_eq!(table, [[2., -11., 2.], [12., 14., 12.]]);
    }
}
