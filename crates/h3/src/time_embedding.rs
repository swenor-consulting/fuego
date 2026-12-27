//! Model time inputs before each block's recipe-specific affine projection.

use crate::layout::{bf16, MAX_TIME_LEVELS};

const TABLE_ROWS: usize = 1025;
const HALF_SINUSOID: usize = 128;
const SINUSOID_WIDTH: usize = HALF_SINUSOID * 2;
const HIDDEN: usize = 5376;
const DENSE_WIDTH: usize = 2688;

pub enum TimeWeights<'a> {
    Fl2va(&'a [[f32; 8]]),
    Singularity {
        in_weight: &'a [f32],
        in_bias: &'a [f32],
        out_weight: &'a [f32],
        out_bias: &'a [f32],
    },
}

impl TimeWeights<'_> {
    /// Encode checked FP32 table coordinates or BF16 dense embeddings. Neither
    /// is the block modulation itself; the per-block projections are separate.
    pub fn encode(&self, times: &[f32]) -> Result<Vec<u8>, String> {
        if !(1..=MAX_TIME_LEVELS).contains(&times.len())
            || times.iter().any(|t| !(0.0..=1.0).contains(t))
        {
            return Err("invalid H3 time levels".into());
        }
        match self {
            Self::Fl2va(table) => {
                if table.len() != TABLE_ROWS {
                    return Err("invalid H3 FL2VA time table shape".into());
                }
                let mut encoded = Vec::with_capacity(times.len() * 8 * 4);
                for &t in times {
                    let coordinate = t * (TABLE_ROWS - 1) as f32;
                    let left = (coordinate as usize).min(TABLE_ROWS - 2);
                    let fraction = coordinate - left as f32;
                    for (&a, &b) in table[left].iter().zip(&table[left + 1]) {
                        let value = (1.0 - fraction) * a + fraction * b;
                        if !value.is_finite() {
                            return Err("nonfinite H3 FL2VA time embedding".into());
                        }
                        encoded.extend_from_slice(&value.to_le_bytes());
                    }
                }
                Ok(encoded)
            }
            Self::Singularity {
                in_weight,
                in_bias,
                out_weight,
                out_bias,
            } => {
                if in_weight.len() != SINUSOID_WIDTH * HIDDEN
                    || in_bias.len() != HIDDEN
                    || out_weight.len() != HIDDEN * DENSE_WIDTH
                    || out_bias.len() != DENSE_WIDTH
                {
                    return Err("invalid H3 Singularity time weight shapes".into());
                }
                let mut encoded = Vec::with_capacity(times.len() * DENSE_WIDTH * 2);
                let mut hidden = vec![0.0; HIDDEN];
                for input in sinusoidal_inputs(times) {
                    for (dst, x) in hidden.iter_mut().zip(project(&input, in_weight, in_bias)) {
                        *dst = x / (1.0 + (-x).exp());
                    }
                    for x in project(&hidden, out_weight, out_bias) {
                        let bits = bf16(x);
                        if bits & 0x7f80 == 0x7f80 {
                            return Err("nonfinite H3 Singularity time embedding".into());
                        }
                        encoded.extend_from_slice(&bits.to_le_bytes());
                    }
                }
                Ok(encoded)
            }
        }
    }
}

pub(crate) fn sinusoidal_inputs(times: &[f32]) -> impl Iterator<Item = [f32; SINUSOID_WIDTH]> + '_ {
    let frequencies =
        std::array::from_fn(|i| (-10000.0_f32.ln() * i as f32 / HALF_SINUSOID as f32).exp());
    times.iter().map(move |&t| sinusoids(t, &frequencies))
}

fn sinusoids(t: f32, frequencies: &[f32; HALF_SINUSOID]) -> [f32; SINUSOID_WIDTH] {
    let mut result = [0.0; SINUSOID_WIDTH];
    let (cosines, sines) = result.split_at_mut(HALF_SINUSOID);
    for ((cosine, sine), &frequency) in cosines.iter_mut().zip(sines).zip(frequencies) {
        (*sine, *cosine) = (t * frequency).sin_cos();
    }
    result
}

fn project<'a>(
    input: &'a [f32],
    weights: &'a [f32],
    bias: &'a [f32],
) -> impl Iterator<Item = f32> + 'a {
    weights
        .chunks_exact(input.len())
        .zip(bias)
        .map(move |(row, &b)| {
            row.iter()
                .zip(input)
                .fold(0.0, |acc, (&w, &x)| w.mul_add(x, acc))
                + b
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fl2va_interpolates_in_fp32_through_both_endpoints() {
        let mut table = [[0.0; 8]; TABLE_ROWS];
        table[0] = [1.0; 8];
        table[1] = [4.0; 8];
        table[1023] = [3.0; 8];
        table[1024] = [-1.0; 8];
        let bytes = TimeWeights::Fl2va(&table)
            .encode(&[0.0, 0.125 / 1024.0, 1023.25 / 1024.0, 1.0])
            .unwrap();
        for (row, want) in bytes.chunks_exact(32).zip([1.0, 1.375, 2.0, -1.0]) {
            assert!(row
                .chunks_exact(4)
                .all(|x| f32::from_le_bytes(x.try_into().unwrap()) == want));
        }
    }

    #[test]
    fn singularity_embeds_unit_interval_without_rescaling_and_rounds_after_biased_mlp() {
        let mut in_weight = vec![0.0; SINUSOID_WIDTH * HIDDEN];
        let mut in_bias = vec![0.0; HIDDEN];
        let mut out_weight = vec![0.0; HIDDEN * DENSE_WIDTH];
        let mut out_bias = vec![0.0; DENSE_WIDTH];
        in_weight[0] = 2.0;
        in_weight[HALF_SINUSOID] = -3.0;
        in_bias[0] = 1.0;
        out_weight[0] = 1.5;
        out_bias[0] = -1.0;
        let weights = TimeWeights::Singularity {
            in_weight: &in_weight,
            in_bias: &in_bias,
            out_weight: &out_weight,
            out_bias: &out_bias,
        };
        let output = weights.encode(&[0.5]).unwrap();
        // 1.5 * SiLU(1 + 2*cos(.5) - 3*sin(.5)) - 1, rounded to BF16.
        assert_eq!(&output[..2], &0x3f0f_u16.to_le_bytes());
        assert!(output[2..].iter().all(|&x| x == 0));
    }
}
