use super::*;

#[test]
fn pinned_video_and_audio_grids_round_once_and_reject_wrong_input() {
    for (video, audio) in [
        (
            &[1.0, 0.97297297, 0.92307692, 0.8, 0.0][..],
            &[
                f32::from_bits(0x3f800000),
                f32::from_bits(0x3f666667),
                f32::from_bits(0x3f400000),
                f32::from_bits(0x3f000000),
                f32::from_bits(0x00000000),
            ][..],
        ),
        (
            &[
                1.0, 0.98823529, 0.97297297, 0.95238095, 0.92307692, 0.87804878, 0.8, 0.63157895,
                0.0,
            ][..],
            &[
                1.0, 0.95454545, 0.9, 0.83333333, 0.75, 0.64285714, 0.5, 0.3, 0.0,
            ][..],
        ),
    ] {
        let schedule = Schedule::from_video_sigmas(video).unwrap();
        for (i, (&v, &a)) in video.iter().zip(audio).enumerate() {
            assert_eq!(schedule.levels()[i].audio.to_bits(), a.to_bits());
            assert!(schedule.matches_capture_level(i, NoiseLevels { video: v, audio: a }));
        }
        if video.len() == 5 {
            assert!(!schedule.matches_capture_level(
                1,
                NoiseLevels {
                    video: video[1],
                    audio: f32::from_bits(0x3f666666),
                }
            ));
        }
    }
    let bad_grids = [
        [0.9, 0.97297297, 0.92307692, 0.8, 0.0],
        [1.0, f32::NAN, 0.92307692, 0.8, 0.0],
        [1.0, 0.92307692, 0.97297297, 0.8, 0.0],
        [1.0, 0.97297297, 0.97297297, 0.8, 0.0],
        [1.0, 0.97297297, 0.92307692, 0.0, 0.0],
        [1.0, 0.97297297, 0.92307692, 0.8, 0.2],
    ];
    for (bad, index) in bad_grids.iter().zip([0, 1, 1, 2, 3, 4]) {
        let err = Schedule::from_video_sigmas(bad).err().unwrap();
        assert!(err.contains(&format!("index {index}:")), "{err}");
    }
    assert!(Schedule::from_video_sigmas(&[1.0, 0.0]).is_err());
}

struct Constant<'a> {
    original: &'a Streams<Vec<f32>>,
    calls: Vec<NoiseLevels>,
}

impl Step for Constant<'_> {
    type Conditioning = Streams<Vec<f32>>;

    fn predict(
        &mut self,
        latents: Streams<&[f32]>,
        target: &Self::Conditioning,
        noise: NoiseLevels,
        velocities: Streams<&mut [f32]>,
    ) -> Result<(), String> {
        self.calls.push(noise);
        for (sigma, latent, original, target, out) in [
            (
                noise.video,
                latents.video,
                &self.original.video,
                &target.video,
                velocities.video,
            ),
            (
                noise.audio,
                latents.audio,
                &self.original.audio,
                &target.audio,
                velocities.audio,
            ),
        ] {
            for i in 0..latent.len() {
                // The original-coordinate path for a constant denoised
                // estimate is a straight line on that stream's own schedule.
                let expected = sigma * original[i] + (1.0 - sigma) * target[i];
                assert!(
                    (latent[i] - expected).abs() < 2e-6,
                    "sigma {sigma}: model saw {}, expected {expected}",
                    latent[i]
                );
                out[i] = (target[i] - latent[i]) / sigma;
            }
        }
        Ok(())
    }
}

#[test]
fn constant_target_finishes_exactly_with_audio_in_original_coordinates() {
    for passes in [Passes::Four, Passes::Eight] {
        let original = Streams {
            video: vec![1.125, -1.25],
            audio: vec![0.875, -1.25, 2.25],
        };
        let target = Streams {
            video: vec![1.0, -1.0],
            audio: vec![1.0, -1.0, 2.0],
        };
        let schedule = Schedule::new(passes);
        let mut step = Constant {
            original: &original,
            calls: Vec::new(),
        };
        let state = Streams {
            video: original.video.clone(),
            audio: original.audio.clone(),
        };
        let result = sample(&mut step, &target, &schedule, state).unwrap();
        assert_eq!(step.calls, schedule.levels()[..schedule.levels().len() - 1]);
        assert_eq!(result, target);
    }
}

struct Varying(usize);

impl Step for Varying {
    type Conditioning = ();

    fn predict(
        &mut self,
        latents: Streams<&[f32]>,
        _: &(),
        _: NoiseLevels,
        out: Streams<&mut [f32]>,
    ) -> Result<(), String> {
        // Independent FP64 calculation, using rational sigma values and
        // coefficients for the current estimate and the estimate difference.
        let (video, audio) = [
            (1.25, -0.625),
            (1.255405405405, -0.555),
            (1.275209729808, -0.804441002828),
            (0.930382168855, -0.636675886351),
        ][self.0];
        assert!((f64::from(latents.video[0]) - video).abs() < 2e-6);
        assert!((f64::from(latents.audio[0]) - audio).abs() < 2e-6);
        out.video[0] = [0.2, 0.3, -1.0, 0.6][self.0];
        out.audio[0] = [0.7, -0.5, 0.125, -0.75][self.0];
        self.0 += 1;
        Ok(())
    }
}

#[test]
fn consecutive_updates_use_separate_previous_estimates() {
    let output = sample(
        &mut Varying(0),
        &(),
        &Schedule::new(Passes::Four),
        Streams {
            video: vec![1.25],
            audio: vec![-0.625],
        },
    )
    .unwrap();
    assert!((f64::from(output.video[0]) - 1.410382168855).abs() < 2e-6);
    assert!((f64::from(output.audio[0]) - -1.011675886351).abs() < 2e-6);
}

struct Broken;
impl Step for Broken {
    type Conditioning = ();

    fn predict(
        &mut self,
        _: Streams<&[f32]>,
        _: &(),
        _: NoiseLevels,
        out: Streams<&mut [f32]>,
    ) -> Result<(), String> {
        out.video.fill(0.0);
        out.audio.fill(f32::INFINITY);
        Ok(())
    }
}

#[test]
fn nonfinite_velocity_does_not_return_partial_latents() {
    let bad = sample(
        &mut Broken,
        &(),
        &Schedule::new(Passes::Four),
        Streams {
            video: vec![0.0],
            audio: vec![0.0],
        },
    );
    assert_eq!(bad.unwrap_err(), "nonfinite H3 audio estimate in pass 1");
}
