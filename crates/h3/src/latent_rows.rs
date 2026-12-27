//! FP32 latent rows before the H3 input projections.

use crate::{fixture::MAX_ROWS, layout::Video};

pub const VIDEO_CHANNELS: usize = 24;
pub const VIDEO_ROW: usize = VIDEO_CHANNELS * 4;
pub const AUDIO_ROW: usize = 32;

/// Patch `[1,24,T,H,W]` into `(t, y/2, x/2)` rows. The four pixels of
/// each channel occupy consecutive slots; bottom and right padding is zero.
pub fn video(shape: Video, input: &[f32], output: &mut [f32]) -> Result<(), String> {
    let (t, h, w) = (shape.frames, shape.height, shape.width);
    let dims = [t, h, w];
    let cells = dims
        .into_iter()
        .try_fold(VIDEO_CHANNELS, usize::checked_mul)
        .ok_or("H3 video shape is too large")?;
    let (ph, pw) = (h.div_ceil(2), w.div_ceil(2));
    let rows = [t, ph, pw]
        .into_iter()
        .try_fold(1, usize::checked_mul)
        .ok_or("H3 video patch grid is too large")?;
    if !(1..=MAX_ROWS).contains(&rows) || input.len() != cells || output.len() != rows * VIDEO_ROW {
        return Err("H3 video latent shape and patch rows disagree".into());
    }
    let frame_stride = h * w;
    let channel_stride = t * frame_stride;
    for (row, patch) in output.chunks_exact_mut(VIDEO_ROW).enumerate() {
        let x = 2 * (row % pw);
        let y = 2 * (row / pw % ph);
        let frame = row / (pw * ph);
        let frame_base = frame * frame_stride;
        let valid_w = (w - x).min(2);
        for (c, cells) in patch.chunks_exact_mut(4).enumerate() {
            for (dy, dest) in cells.chunks_exact_mut(2).enumerate() {
                if y + dy < h {
                    let start = c * channel_stride + frame_base + (y + dy) * w + x;
                    dest[..valid_w].copy_from_slice(&input[start..start + valid_w]);
                    dest[valid_w..].fill(0.0);
                } else {
                    dest.fill(0.0);
                }
            }
        }
    }
    Ok(())
}

/// Pack `[1,32,2,T]` as all timestamps from stereo side 0, then side 1.
pub fn audio(frames: usize, input: &[f32], output: &mut [f32]) -> Result<(), String> {
    if !(1..=MAX_ROWS / 2).contains(&frames)
        || input.len() != frames * 2 * AUDIO_ROW
        || output.len() != input.len()
    {
        return Err("H3 audio latent shape and stereo rows disagree".into());
    }
    let rows = frames * 2;
    for (i, row) in output.chunks_exact_mut(AUDIO_ROW).enumerate() {
        for (c, out) in row.iter_mut().enumerate() {
            *out = input[c * rows + i];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_order_is_frame_then_space_with_channel_local_padding() {
        let shape = Video {
            frames: 2,
            height: 3,
            width: 3,
        };
        let input: Vec<_> = (0..24 * 2 * 3 * 3).map(|i| (i + 1) as f32).collect();
        let mut output = [f32::NAN; 8 * VIDEO_ROW];
        video(shape, &input, &mut output).unwrap();
        let at = |r: usize, c: usize| &output[r * VIDEO_ROW + c * 4..][..4];
        assert_eq!(at(0, 0), [1., 2., 4., 5.]);
        assert_eq!(at(1, 0), [3., 0., 6., 0.]);
        assert_eq!(at(2, 0), [7., 8., 0., 0.]);
        assert_eq!(at(3, 0), [9., 0., 0., 0.]);
        assert_eq!(at(4, 0), [10., 11., 13., 14.]);
        assert_eq!(at(4, 1), [28., 29., 31., 32.]);
        assert_eq!(at(7, 23), [432., 0., 0., 0.]);
        assert!(video(shape, &input, &mut output[..7 * VIDEO_ROW]).is_err());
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
    }
}
