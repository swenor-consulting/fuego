/// Read the conditioning values from the client's video and audio step grids.
pub(crate) fn step_times(video: &[f32], audio: &[f32], step: usize) -> [f32; 2] {
    [video[step], audio[step]]
}

/// Step sizes for backward Euler sampling, including the final step to zero.
pub(crate) fn step_deltas(video: &[f32], audio: &[f32], step: usize) -> [f32; 2] {
    let [v, a] = step_times(video, audio, step);
    [v - video[step + 1], a - audio[step + 1]]
}

/// Lagrange weights on one modality's conditioning grid, oldest sample first.
fn weights(times: &[f64], target: f64) -> [f64; 3] {
    match *times {
        [_] => [1.0, 0.0, 0.0],
        [a, b] => {
            if (b - a).abs() < 1e-12 {
                [0.0, 1.0, 0.0]
            } else {
                let w = (target - a) / (b - a);
                [1.0 - w, w, 0.0]
            }
        }
        [a, b, c] => {
            let d = [(a - b) * (a - c), (b - a) * (b - c), (c - a) * (c - b)];
            if d.iter().any(|v| v.abs() < 1e-12) {
                let [wb, wc, _] = weights(&[b, c], target);
                [0.0, wb, wc]
            } else {
                [
                    (target - b) * (target - c) / d[0],
                    (target - a) * (target - c) / d[1],
                    (target - a) * (target - b) / d[2],
                ]
            }
        }
        _ => unreachable!("a skipped step follows one to three computed samples"),
    }
}

pub(crate) struct VelocityHistory {
    max_points: usize,
    samples: std::collections::VecDeque<([f32; 2], Vec<f32>)>,
}

impl VelocityHistory {
    pub(crate) fn new(order: usize) -> Self {
        let max_points = order + 1;
        Self { max_points, samples: std::collections::VecDeque::with_capacity(max_points) }
    }

    pub(crate) fn record(&mut self, times: [f32; 2], velocity: Vec<f32>) {
        if self.samples.len() == self.max_points {
            self.samples.pop_front();
        }
        self.samples.push_back((times, velocity));
    }

    /// Evaluate only the channels consumed by the Euler update; no skipped-step slab.
    pub(crate) fn at(&self, target: [f32; 2]) -> impl Fn(usize, usize) -> f32 + '_ {
        let mut times = [[0.0; 3]; 2];
        for (i, (time, _)) in self.samples.iter().enumerate() {
            times[0][i] = f64::from(time[0]);
            times[1][i] = f64::from(time[1]);
        }
        let weights = std::array::from_fn::<_, 2, _>(|m| {
            weights(&times[m][..self.samples.len()], f64::from(target[m]))
        });
        move |modality, index| {
            self.samples.iter().zip(weights[modality])
                .map(|((_, velocity), w)| f64::from(velocity[index]) * w)
                .sum::<f64>() as f32
        }
    }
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

    #[test]
    fn extrapolates_both_modalities_at_each_order_on_uneven_grids() {
        // Video  t²:       81, 49, 16 at t = 9, 7, 4; extrapolate to 1.
        // Audio (t² + t): 110, 56, 20 at t = 10, 7, 4; extrapolate to 2.
        // With two points the slopes of the newest secants are 11 and 12.
        for (order, expected) in [(0, [16.0, 20.0]), (1, [-17.0, -4.0]), (2, [1.0, 6.0])] {
            let mut history = VelocityHistory::new(order);
            history.record([9.0, 10.0], vec![81.0, 110.0]);
            history.record([7.0, 7.0], vec![49.0, 56.0]);
            history.record([4.0, 4.0], vec![16.0, 20.0]);
            let at = history.at([1.0, 2.0]);
            assert_eq!([at(0, 0), at(1, 1)], expected);
        }
    }

    #[test]
    fn falls_back_per_modality_with_short_or_repeated_history() {
        let mut history = VelocityHistory::new(2);
        history.record([8.0, 9.0], vec![9.0, 90.0]);
        assert_eq!(history.at([7.0, 8.0])(0, 0), 9.0);

        history.record([6.0, 6.0], vec![4.0, 60.0]);
        assert_eq!(history.at([4.0, 3.0])(0, 0), -1.0);

        history.record([6.0, 4.0], vec![5.0, 40.0]);
        let at = history.at([3.0, 1.0]);
        assert_eq!([at(0, 0), at(1, 1)], [5.0, 10.0]);
    }
}
