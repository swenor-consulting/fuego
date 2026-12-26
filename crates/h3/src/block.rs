// Block algebra follows Diffusers' transformer_minimax_h3.py at
// 0fe91f0368fa636e43701120873fd4270a2e0915; see NOTICE.
// This scalar reference is for small, synthetic CPU tests, not the Spark path.

#[derive(Clone, Copy)]
pub(crate) struct Geometry {
    pub width: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ff: usize,
    pub epsilon: f64,
}

#[derive(Clone, Copy)]
pub(crate) enum Matrix<'a> {
    Dense(&'a [f64]),
    #[cfg(feature = "cuda")]
    Sparse(&'a [(usize, usize, f64)]),
}

impl Matrix<'_> {
    pub(crate) fn apply(self, input: &[f64], out: &mut [f64]) {
        match self {
            Self::Dense(values) => linear(input, values, out),
            #[cfg(feature = "cuda")]
            Self::Sparse(entries) => {
                out.fill(0.0);
                for &(row, col, value) in entries {
                    out[row] += value * input[col];
                }
            }
        }
    }
}

pub(crate) struct Weights<'a> {
    pub norm1: &'a [f64],
    pub q: Matrix<'a>,
    pub k: Matrix<'a>,
    pub v: Matrix<'a>,
    pub norm_q: &'a [f64],
    pub norm_k: &'a [f64],
    pub out: Matrix<'a>,
    pub norm2: &'a [f64],
    pub up: Matrix<'a>,
    pub down: Matrix<'a>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(crate) fn linear(a: &[f64], matrix: &[f64], out: &mut [f64]) {
    for (row, value) in matrix.chunks_exact(a.len()).zip(out) {
        *value = dot(a, row);
    }
}

pub(crate) fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn norm(x: &[f64], weight: &[f64], epsilon: f64, out: &mut [f64]) {
    let rms = (dot(x, x) / x.len() as f64 + epsilon).sqrt();
    for ((y, &a), &w) in out.iter_mut().zip(x).zip(weight) {
        *y = a * w / rms;
    }
}

fn affine(x: &mut [f64], shift: &[f64], scale: &[f64]) {
    for ((x, shift), scale) in x.iter_mut().zip(shift).zip(scale) {
        *x = *x * (1.0 + scale) + shift;
    }
}

fn rotary(head: &mut [f64], coefficients: &[[f64; 2]]) {
    let half = coefficients.len();
    for (i, &[cos, sin]) in coefficients.iter().enumerate() {
        let (x, y) = (head[i], head[i + half]);
        head[i] = x * cos - y * sin;
        head[i + half] = y * cos + x * sin;
    }
}

/// Canonical modulation is indexed by the caller's validated row tags; each
/// selected row holds [shift, scale, gate] for attention, then for the FFN.
pub(crate) fn reference(
    g: Geometry,
    w: Weights<'_>,
    input: &[f64],
    coefficients: &[&[[f64; 2]]],
    modulation: &[[&[f64]; 6]],
    // Synthetic equal rows may be represented once, with their multiplicity
    // scaling the same softmax mass they would contribute as separate keys.
    multiplicities: &[usize],
) -> Vec<f64> {
    let rows = input.len() / g.width;
    let a = g.heads * g.head_dim;
    let mut q = vec![0.0; rows * a];
    let mut k = vec![0.0; rows * a];
    let mut v = vec![0.0; rows * a];
    let mut x = vec![0.0; g.width];
    let mut head = vec![0.0; g.head_dim];
    for (r, row) in input.chunks_exact(g.width).enumerate() {
        norm(row, w.norm1, g.epsilon, &mut x);
        affine(&mut x, modulation[r][0], modulation[r][1]);
        for (out, weight, gamma) in [(&mut q, w.q, w.norm_q), (&mut k, w.k, w.norm_k)] {
            let projected = &mut out[r * a..(r + 1) * a];
            weight.apply(&x, projected);
            for projected in projected.chunks_exact_mut(g.head_dim) {
                norm(projected, gamma, g.epsilon, &mut head);
                rotary(&mut head, coefficients[r]);
                projected.copy_from_slice(&head);
            }
        }
        w.v.apply(&x, &mut v[r * a..(r + 1) * a]);
    }

    let mut out = input.to_vec();
    let mut scores = vec![0.0; rows];
    let mut attention = vec![0.0; a];
    let mut delta = vec![0.0; g.width];
    let mut up = vec![0.0; 2 * g.ff];
    for (r, row) in out.chunks_exact_mut(g.width).enumerate() {
        attention.fill(0.0);
        for (h, result) in attention.chunks_exact_mut(g.head_dim).enumerate() {
            let start = h * g.head_dim;
            let query = &q[r * a + start..r * a + start + g.head_dim];
            for (s, keys) in scores.iter_mut().zip(k.chunks_exact(a)) {
                *s = dot(query, &keys[start..start + g.head_dim]) / (g.head_dim as f64).sqrt();
            }
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for (s, &count) in scores.iter_mut().zip(multiplicities) {
                *s = (*s - max).exp() * count as f64;
            }
            let denominator: f64 = scores.iter().sum();
            for (&score, values) in scores.iter().zip(v.chunks_exact(a)) {
                for (sum, &value) in result.iter_mut().zip(&values[start..start + g.head_dim]) {
                    *sum += score / denominator * value;
                }
            }
        }
        w.out.apply(&attention, &mut delta);
        for ((value, d), gate) in row.iter_mut().zip(&delta).zip(modulation[r][2]) {
            *value += gate * d;
        }
        norm(row, w.norm2, g.epsilon, &mut x);
        affine(&mut x, modulation[r][3], modulation[r][4]);
        w.up.apply(&x, &mut up);
        let (gate, value) = up.split_at_mut(g.ff);
        for (a, &b) in value.iter_mut().zip(gate.iter()) {
            *a *= silu(b);
        }
        w.down.apply(value, &mut delta);
        for ((value, d), gate) in row.iter_mut().zip(&delta).zip(modulation[r][5]) {
            *value += gate * d;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noncausal_attention_rotary_and_gated_swiglu() {
        let g = Geometry {
            width: 2,
            heads: 1,
            head_dim: 2,
            ff: 1,
            epsilon: 0.0,
        };
        let i = [1., 0., 0., 1.];
        let bias = [0., 0.];
        let one = [1., 1.];
        let w = Weights {
            norm1: &one,
            q: Matrix::Dense(&i),
            k: Matrix::Dense(&i),
            v: Matrix::Dense(&i),
            norm_q: &one,
            norm_k: &one,
            out: Matrix::Dense(&i),
            norm2: &one,
            up: Matrix::Dense(&[1., 0., 0., 1.]),
            down: Matrix::Dense(&[1., -1.]),
        };
        let got = reference(
            g,
            w,
            &i,
            &[&[[1., 0.]], &[[0., -1.]]],
            &[
                [&bias, &bias, &[0.5, 1.], &bias, &bias, &one],
                [&bias, &bias, &[1., 0.5], &bias, &bias, &bias],
            ],
            &[1, 1],
        );
        // Both Q/K rows become [sqrt(2),0], so each row attends half to
        // each V, irrespective of how large either query is before norm.
        let half = 1.0 / 2.0_f64.sqrt();
        let (a, b) = (1.0 + half / 2.0, half);
        let inv_rms = (2.0 / (a * a + b * b)).sqrt();
        let gate = a * inv_rms;
        let update = b * inv_rms * gate / (1.0 + (-gate).exp());
        for (actual, expected) in
            got.into_iter()
                .zip([a + update, b - update, half, 1.0 + half / 2.0])
        {
            assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
        }
    }
}
