/// Read the conditioning values from the client's video and audio step grids.
pub(crate) fn step_times(video: &[f32], audio: &[f32], step: usize) -> [f32; 2] {
    [video[step], audio[step]]
}

/// Step sizes for backward Euler sampling, including the final step to zero.
pub(crate) fn step_deltas(video: &[f32], audio: &[f32], step: usize) -> [f32; 2] {
    let [v, a] = step_times(video, audio, step);
    [v - video[step + 1], a - audio[step + 1]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shifted_sixteen_step_grid_uses_each_modality_and_the_zero_endpoint() {
        // Client grid: shift 7 for video, 3 for audio, 17 samples including endpoints.
        let uniform = std::array::from_fn::<_, 17, _>(|i| (16 - i) as f32 / 16.0);
        let video = uniform.map(|s| 7.0 * s / (1.0 + 6.0 * s));
        let audio = uniform.map(|s| 3.0 * s / (1.0 + 2.0 * s));
        assert_eq!(step_times(&video, &audio, 0), [1.0, 1.0]);
        assert_eq!(step_times(&video, &audio, 8), [0.875, 0.75]);
        assert_eq!(step_deltas(&video, &audio, 15), [0.3181818, 0.16666667]);
        assert_eq!(step_times(&video, &audio, 16), [0.0, 0.0]);
        let mut remaining = [1.0, 1.0];
        for i in 0..16 {
            let [v, a] = step_deltas(&video, &audio, i);
            assert!(v > 0.0 && a > 0.0);
            remaining[0] -= v;
            remaining[1] -= a;
        }
        assert_eq!(remaining, [0.0, 0.0]);
    }
}
