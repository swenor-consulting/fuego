//! FP32 latent rows before the H3 input projections.

use crate::{fixture::MAX_ROWS, layout::Video};

pub const VIDEO_CHANNELS: usize = 24;
pub const VIDEO_ROW: usize = VIDEO_CHANNELS * 4;
pub const AUDIO_ROW: usize = 32;

struct Patches {
    ph: usize,
    pw: usize,
    width: usize,
    frame_stride: usize,
    channel_stride: usize,
}

impl Patches {
    fn new(shape: Video, latent_len: usize, patch_len: usize) -> Result<Self, String> {
        let (t, h, w) = (shape.frames, shape.height, shape.width);
        if h % 2 != 0 || w % 2 != 0 {
            return Err("H3 video requires even latent height and width".into());
        }
        let cells = [t, h, w]
            .into_iter()
            .try_fold(VIDEO_CHANNELS, usize::checked_mul)
            .ok_or("H3 video shape is too large")?;
        let (ph, pw) = (h / 2, w / 2);
        let rows = [t, ph, pw]
            .into_iter()
            .try_fold(1, usize::checked_mul)
            .ok_or("H3 video patch grid is too large")?;
        if !(1..=MAX_ROWS).contains(&rows) || latent_len != cells || patch_len != rows * VIDEO_ROW {
            return Err("H3 video latent shape and patch rows disagree".into());
        }
        Ok(Self {
            ph,
            pw,
            width: w,
            frame_stride: h * w,
            channel_stride: t * h * w,
        })
    }

    fn visits(&self, row: usize, mut visit: impl FnMut(usize, usize)) {
        let x = 2 * (row % self.pw);
        let y = 2 * (row / self.pw % self.ph);
        let frame_base = (row / (self.pw * self.ph)) * self.frame_stride;
        let base = frame_base + y * self.width + x;
        for c in 0..VIDEO_CHANNELS {
            let start = c * self.channel_stride + base;
            visit(start, c * 4);
            visit(start + self.width, c * 4 + 2);
        }
    }
}

/// Patch `[1,24,T,H,W]` into `(t, y/2, x/2)` rows. The four pixels of
/// each channel occupy consecutive slots. Odd spatial dimensions are refused.
pub fn video(shape: Video, input: &[f32], output: &mut [f32]) -> Result<(), String> {
    let grid = Patches::new(shape, input.len(), output.len())?;
    for (row, patch) in output.chunks_exact_mut(VIDEO_ROW).enumerate() {
        grid.visits(row, |start, slot| {
            patch[slot..slot + 2].copy_from_slice(&input[start..start + 2]);
        });
    }
    Ok(())
}

/// Unpatch the raw FP32 video velocity into sampler coordinates. Do not
/// negate the model's `x0 - noise` velocity.
pub fn unpatch_video(shape: Video, patches: &[f32], output: &mut [f32]) -> Result<(), String> {
    let grid = Patches::new(shape, output.len(), patches.len())?;
    for (row, patch) in patches.chunks_exact(VIDEO_ROW).enumerate() {
        grid.visits(row, |start, slot| {
            output[start..start + 2].copy_from_slice(&patch[slot..slot + 2]);
        });
    }
    Ok(())
}

/// Pack `[1,32,2,T]` as all timestamps from stereo side 0, then side 1.
pub fn audio(frames: usize, input: &[f32], output: &mut [f32]) -> Result<(), String> {
    let rows = stereo_rows(frames, input.len(), output.len())?;
    for (i, row) in output.chunks_exact_mut(AUDIO_ROW).enumerate() {
        for (c, out) in row.iter_mut().enumerate() {
            *out = input[c * rows + i];
        }
    }
    Ok(())
}

/// Restore raw FP32 audio velocity to `[1,32,2,T]` sampler coordinates.
pub fn unpack_audio(frames: usize, packed: &[f32], output: &mut [f32]) -> Result<(), String> {
    let rows = stereo_rows(frames, packed.len(), output.len())?;
    for (i, row) in packed.chunks_exact(AUDIO_ROW).enumerate() {
        for (c, &value) in row.iter().enumerate() {
            output[c * rows + i] = value;
        }
    }
    Ok(())
}

fn stereo_rows(frames: usize, input: usize, output: usize) -> Result<usize, String> {
    if !(1..=MAX_ROWS / 2).contains(&frames) || input != frames * 2 * AUDIO_ROW || output != input {
        return Err("H3 audio latent shape and stereo rows disagree".into());
    }
    Ok(frames * 2)
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn round_model_boundary(video: &mut [f32], audio: &mut [f32]) {
    for x in video.iter_mut().chain(audio) {
        *x = f32::from_bits(u32::from(crate::layout::bf16(*x)) << 16);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_order_is_frame_then_space_and_requires_even_spatial_dimensions() {
        let shape = Video {
            frames: 2,
            height: 4,
            width: 4,
        };
        let input: Vec<_> = (0..24 * 2 * 4 * 4).map(|i| (i + 1) as f32).collect();
        let mut output = [f32::NAN; 8 * VIDEO_ROW];
        video(shape, &input, &mut output).unwrap();
        let at = |r: usize, c: usize| &output[r * VIDEO_ROW + c * 4..][..4];
        assert_eq!(at(0, 0), [1., 2., 5., 6.]);
        assert_eq!(at(1, 0), [3., 4., 7., 8.]);
        assert_eq!(at(2, 0), [9., 10., 13., 14.]);
        assert_eq!(at(3, 0), [11., 12., 15., 16.]);
        assert_eq!(at(4, 0), [17., 18., 21., 22.]);
        assert_eq!(at(4, 1), [49., 50., 53., 54.]);
        assert_eq!(at(7, 23), [763., 764., 767., 768.]);
        let mut restored = vec![0.0; input.len()];
        unpatch_video(shape, &output, &mut restored).unwrap();
        assert_eq!(restored, input);
        assert!(unpatch_video(shape, &output[..7 * VIDEO_ROW], &mut restored).is_err());
        for (height, width) in [(3, 4), (4, 3)] {
            let odd = Video {
                height,
                width,
                ..shape
            };
            assert!(video(odd, &input, &mut output)
                .unwrap_err()
                .contains("even latent"));
            assert!(unpatch_video(odd, &output, &mut restored)
                .unwrap_err()
                .contains("even latent"));
        }
    }

    #[test]
    fn model_boundary_uses_bf16_ties_to_even_without_changing_velocity_sign() {
        let mut video = [1.0 + 1.0 / 256.0, -1.0 - 3.0 / 256.0];
        let mut audio = [-0.0, 1.0 + 3.0 / 256.0];
        round_model_boundary(&mut video, &mut audio);
        assert_eq!(video, [1.0, -1.0 - 1.0 / 64.0]);
        assert_eq!(audio[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(audio[1], 1.0 + 1.0 / 64.0);
    }

    #[test]
    fn audio_stereo_sides_are_contiguous_not_interleaved() {
        let input: Vec<_> = (0..6 * AUDIO_ROW).map(|i| i as f32).collect();
        let mut output = [0.0; 6 * AUDIO_ROW];
        audio(3, &input, &mut output).unwrap();
        assert_eq!(&output[..4], &[0., 6., 12., 18.]);
        assert_eq!(&output[2 * AUDIO_ROW..][..4], &[2., 8., 14., 20.]);
        assert_eq!(&output[3 * AUDIO_ROW..][..4], &[3., 9., 15., 21.]);
        assert_eq!(output[6 * AUDIO_ROW - 1], 191.0);
        assert!(audio(2, &input, &mut output).is_err());
        let mut stereo = vec![0.0; input.len()];
        unpack_audio(3, &output, &mut stereo).unwrap();
        assert_eq!(stereo, input);
    }
}
