use super::{tensor, AUDIO_ROW, WIDTH};
use fuego_bundle::Dtype;
use fuego_h3::{
    cuda::Denoiser,
    fixture::Fixture,
    layout::{bf16, Times},
    metrics::difference,
};
use std::ops::Range;

pub(super) struct StockAudio {
    pub hidden: Vec<u8>,
    pub post: Vec<f32>,
    pub raw: Vec<f32>,
}

pub(super) fn audio_bytes(rows: &Range<usize>, element_bytes: usize) -> Range<usize> {
    let stride = WIDTH * element_bytes;
    rows.start * stride..rows.end * stride
}

impl StockAudio {
    pub(super) fn load(
        fixture: &mut Fixture,
        rows: usize,
        audio: &Range<usize>,
    ) -> Result<Self, String> {
        Ok(Self {
            hidden: fixture.read_slice(
                "state.b49.out",
                "BF16",
                &[rows, WIDTH],
                audio_bytes(audio, 2),
            )?,
            post: tensor(
                fixture,
                "state.final.post_mod_audio",
                Dtype::F32,
                &[audio.len(), WIDTH],
            )?,
            raw: tensor(
                fixture,
                "output.audio_vel",
                Dtype::F32,
                &[audio.len(), AUDIO_ROW],
            )?,
        })
    }

    pub(super) fn replay(&self, denoiser: &Denoiser<'_>, times: Times) -> Result<(), String> {
        let mut post_replayed = vec![0.0; self.post.len()];
        let mut raw_from_hidden = vec![0.0; self.raw.len()];
        let mut raw_from_post = vec![0.0; self.raw.len()];
        let mut weight = vec![0.0; AUDIO_ROW * WIDTH];
        let mut bias = [0.0; AUDIO_ROW];
        denoiser.replay_audio_head(
            times,
            &self.hidden,
            &self.post,
            &mut post_replayed,
            &mut raw_from_hidden,
            &mut raw_from_post,
            &mut weight,
            &mut bias,
        )?;
        report_audio(
            "replay.stock_b49.post_mod_audio",
            &post_replayed,
            &self.post,
            WIDTH,
        )?;
        report_audio(
            "replay.stock_b49.output_audio_vel",
            &raw_from_hidden,
            &self.raw,
            AUDIO_ROW,
        )?;
        report_audio(
            "replay.stock_post_mod.output_audio_vel",
            &raw_from_post,
            &self.raw,
            AUDIO_ROW,
        )?;
        let ratios = projection_bound(&self.post, &weight, &bias, [&self.raw, &raw_from_post])?;
        println!(
            "audio_diag same_input_projection gamma5380_fraction stock={:.8} fuego={:.8}",
            ratios[0], ratios[1]
        );
        if ratios.into_iter().any(|ratio| ratio > 1.0) {
            return Err(
                "H3 same-input audio projection exceeds the strict FP32 dot-product bound".into(),
            );
        }
        Ok(())
    }
}

pub(super) fn report_audio(
    name: &str,
    actual: &[f32],
    stock: &[f32],
    cols: usize,
) -> Result<(), String> {
    if actual.len() != stock.len() || actual.is_empty() || actual.len() % (2 * cols) != 0 {
        return Err("H3 audio diagnostic stereo shape mismatch".into());
    }
    let side_len = actual.len() / 2;
    for (side, (a, r)) in actual
        .chunks_exact(side_len)
        .zip(stock.chunks_exact(side_len))
        .enumerate()
    {
        let report = difference(a, r, None)?;
        let mut peak = 0.0f64;
        let mut peak_idx = 0;
        let mut signed_sum = 0.0;
        for (i, (&x, &y)) in a.iter().zip(r).enumerate() {
            let delta = f64::from(x) - f64::from(y);
            signed_sum += delta;
            if delta.abs() > peak.abs() {
                peak = delta;
                peak_idx = i;
            }
        }
        println!("audio_diag {name} side={side} relative_l2={:.8} max_abs={:.8} signed_mean={:.8} signed_peak={peak:.8} peak_t={} peak_channel={}", report.relative_l2, report.max_absolute, signed_sum / side_len as f64, peak_idx / cols, peak_idx % cols);
    }
    Ok(())
}

pub(super) fn compare_rounded(actual: &[f32], stock: &[f32]) -> Result<(), String> {
    let rounded = |x: &[f32]| {
        x.iter()
            .map(|&v| f32::from_bits(u32::from(bf16(v)) << 16))
            .collect::<Vec<_>>()
    };
    report_audio(
        "output.audio_vel.bf16_rounded",
        &rounded(actual),
        &rounded(stock),
        AUDIO_ROW,
    )
}

// FP32 unit roundoff. One multiply, at most WIDTH additions, and one bias
// addition per term; extra slack in k also covers the FP64 witness's error.
const GAMMA: f64 = {
    let ku = (WIDTH + 4) as f64 / (1 << 24) as f64;
    ku / (1.0 - ku)
};

fn projection_bound(
    post: &[f32],
    weight: &[f32],
    bias: &[f32],
    out: [&[f32]; 2],
) -> Result<[f64; 2], String> {
    let mut worst = [0.0f64; 2];
    for (r, row) in post.chunks_exact(WIDTH).enumerate() {
        for (c, (w, &b)) in weight.chunks_exact(WIDTH).zip(bias).enumerate() {
            let mut dot = f64::from(b);
            let mut magnitude = dot.abs();
            for (&x, &w) in row.iter().zip(w) {
                let product = f64::from(x) * f64::from(w);
                dot += product;
                magnitude += product.abs();
            }
            // Absolute slack for gradual underflow or flushing FP32 subnormals.
            let bound = GAMMA * magnitude + (WIDTH + 4) as f64 * f64::from(f32::MIN_POSITIVE);
            for (output, worst) in out.iter().zip(&mut worst) {
                let error = (f64::from(output[r * AUDIO_ROW + c]) - dot).abs();
                if !error.is_finite() || !bound.is_finite() {
                    return Err("nonfinite H3 audio projection witness".into());
                }
                *worst = worst.max(error / bound);
            }
        }
    }
    Ok(worst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_input_bound_accepts_fp32_rounding_but_catches_half_percent_gain() {
        let post = vec![1.0 / 3.0; WIDTH];
        let weight = vec![0.25; WIDTH * AUDIO_ROW];
        let bias = [0.25; AUDIO_ROW];
        let valid = [post[0] * (WIDTH as f32 * 0.25) + bias[0]; AUDIO_ROW];
        let bad = valid.map(|value| value * 1.005);
        let [good, wrong] = projection_bound(&post, &weight, &bias, [&valid, &bad]).unwrap();
        assert!(good < 1.0);
        assert!(wrong > 1.0);
    }
}
