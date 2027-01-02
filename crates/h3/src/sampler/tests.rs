use super::*;

#[test]
fn observed_sampler_and_model_grids_have_distinct_bit_exact_contracts() {
    let measured = [
        (0x3f800000, 0x3f800000, 0x3f800000),
        (0x3f7cfcfd, 0x3f7cfcfe, 0x3f745d1c),
        (0x3f7914c2, 0x3f7914c2, 0x3f666665),
        (0x3f73cf3d, 0x3f73cf3e, 0x3f55555a),
        (0x3f6c4ec5, 0x3f6c4ec5, 0x3f3fffff),
        (0x3f60c7ce, 0x3f60c7cf, 0x3f24924a),
        (0x3f4ccccd, 0x3f4ccccd, 0x3f000001),
        (0x3f21af28, 0x3f21af28, 0x3e999998),
        (0, 0, 0),
    ];
    for (passes, stride) in [(Passes::Four, 2), (Passes::Eight, 1)] {
        let schedule = Schedule::new(passes);
        let mut sigmas = Vec::new();
        for (i, &(sampler, model_video, model_audio)) in measured.iter().step_by(stride).enumerate()
        {
            sigmas.push(f32::from_bits(sampler));
            assert!(schedule.matches_model_noise(i, noise(model_video, model_audio)));
            assert!(!schedule.matches_model_noise(i, noise(model_video, model_audio ^ 1)));
            if sampler != model_video {
                assert!(!schedule.matches_model_noise(i, noise(sampler, model_audio)));
            }
        }
        let accepted = Schedule::from_video_sigmas(&sigmas).unwrap();
        assert_eq!(accepted.sampler_video(), sigmas);
        let zero = sigmas.len() - 1;
        sigmas[zero] = -0.0;
        assert!(Schedule::from_video_sigmas(&sigmas).is_err());
        assert!(!schedule.matches_model_noise(zero, noise(0x80000000, 0)));
        assert!(!schedule.matches_model_noise(zero, noise(0, 0x80000000)));
    }
    let model_video = measured.map(|(_, video, _)| f32::from_bits(video));
    assert!(Schedule::from_video_sigmas(&model_video)
        .err()
        .unwrap()
        .contains("index 1"));
    let bad_grids = [
        [0.9, 0.97297297, 0.92307692, 0.8, 0.0],
        [1.0, f32::NAN, 0.92307692, 0.8, 0.0],
        [1.0, 0.92307692, 0.97297297, 0.8, 0.0],
        [1.0, 0.97297297, 0.97297297, 0.8, 0.0],
        [1.0, 0.97297297, 0.92307692, 0.0, 0.0],
        [1.0, 0.97297297, 0.92307692, 0.8, 0.2],
        [1.0, 0.97297297, 0.92307692, 0.8, -0.0],
    ];
    for (bad, index) in bad_grids.iter().zip([0, 1, 1, 2, 3, 4, 4]) {
        let err = Schedule::from_video_sigmas(bad).err().unwrap();
        assert!(err.contains(&format!("index {index}:")), "{err}");
    }
    assert!(Schedule::from_video_sigmas(&[1.0, 0.0]).is_err());
}

#[test]
fn measured_history_factors_agree_with_independent_fp64_calculation() {
    // Relative to an all-FP64 evaluation rounded only at the end, the
    // observed FP32 tables stay within 1 ULP for state/step and 23/47
    // for the two clean weights. Cancellation in (phi1 - 1) and division
    // by the small step amplify FP32 error: even a one-ULP expm1 change
    // can shift phi2 by 28 ULPs before the weights are formed.
    for passes in [Passes::Four, Passes::Eight] {
        let schedule = Schedule::new(passes);
        let sigmas = schedule.sampler_video();
        for (i, &factors) in schedule.history.iter().enumerate() {
            let time = |j| -f64::from(sigmas[j]).ln();
            let t = time(i + 1);
            let step = time(i + 2) - t;
            let spacing = (time(i) - t) / step;
            let phi1 = (-step).exp_m1() / -step;
            let phi2 = (phi1 - 1.0) / -step;
            let prior = phi2 / spacing;
            for (name, actual, reference, ulps) in [
                ("state weight", factors.state, (-step).exp(), 1),
                ("step", factors.step, step, 1),
                ("current clean weight", factors.current, phi1 - prior, 23),
                ("prior clean weight", factors.prior, prior, 47),
            ] {
                let distance = actual.to_bits().abs_diff((reference as f32).to_bits());
                assert!(
                    distance <= ulps,
                    "{passes:?} pass {} {name}: {distance} ULPs",
                    i + 1
                );
            }
        }
    }
}

#[test]
fn first_history_pass_uses_the_measured_state_weight_not_cpu_exp() {
    let update = Schedule::new(Passes::Four).pass(1).unwrap().update;
    // With only the carried state nonzero, CPU expf yields 0x3f72df2e.
    assert_eq!(update.apply(1.0, 0.0, 0.0).to_bits(), 0x3f72df2d);
}

#[test]
fn history_rounds_correction_before_adding_to_carried_state() {
    let update = Schedule::new(Passes::Four).pass(1).unwrap().update;
    let x = f32::from_bits(0xbf11e4fc);
    let clean = f32::from_bits(0xbf917f9c);
    let prior = f32::from_bits(0x3fd76e69);
    // Fusing the final h * sum + carried changes this result to 0xbf3d35f7.
    assert_eq!(update.apply(x, clean, prior).to_bits(), 0xbf3d35f8);
}

struct Varying(usize);

impl Step for Varying {
    type Conditioning = ();

    fn predict(
        &mut self,
        input: StepInput<'_>,
        _: &(),
        _: NoiseLevels,
        out: Streams<&mut [f32]>,
    ) -> Result<(), String> {
        // Independent FP64 calculation, using rational sigma values and
        // coefficients for the current estimate and the estimate difference.
        let video = [1.25, 1.255405405405, 1.275209729808, 0.930382168855][self.0];
        assert!((f64::from(input.carried.video[0]) - video).abs() < 2e-6);
        out.video[0] = [0.2, 0.3, -1.0, 0.6][self.0];
        out.audio[0] = 0.0;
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
            audio: vec![0.0],
        },
    )
    .unwrap();
    assert!((f64::from(output.video[0]) - 1.410382168855).abs() < 2e-6);
}

#[test]
fn model_audio_rounds_before_scaling_and_uses_the_model_video_level() {
    struct Witness;
    impl Step for Witness {
        type Conditioning = ();

        fn predict(
            &mut self,
            input: StepInput<'_>,
            _: &(),
            _: NoiseLevels,
            out: Streams<&mut [f32]>,
        ) -> Result<(), String> {
            // Expected 1.0234375; multiplying in FP32 before casting or
            // dividing by sampler video produces 1.015625, passing carried
            // audio through a BF16 cast instead produces 1.0078125.
            assert_eq!(input.model_latents().audio[0].to_bits(), 0x3f830000);
            out.video[0] = 0.0;
            out.audio[0] = 0.0;
            Ok(())
        }
    }

    const SAMPLER_VIDEO: [f32; 2] = [f32::from_bits(0x3f800001), 0.0];
    const MODEL_NOISE: [NoiseLevels; 2] = [noise(0x3f800000, 0x3f818000), noise(0, 0)];
    let schedule = Schedule {
        sampler_video: &SAMPLER_VIDEO,
        model_noise: &MODEL_NOISE,
        history: &[],
    };
    sample(
        &mut Witness,
        &(),
        &schedule,
        Streams {
            video: vec![0.0],
            audio: vec![f32::from_bits(0x3f808001)],
        },
    )
    .unwrap();
}

#[test]
fn clean_uses_sampler_sigma_and_bf16_velocity_in_carried_coordinates() {
    let pass = Schedule::new(Passes::Eight).pass(1).unwrap();
    let mut video = [0.0];
    let mut audio = [1.25];
    let mut video_velocity = [1.0];
    let mut audio_velocity = [0.5];
    let mut model_audio = [0.0];
    pass.prepare_audio(&audio, &mut model_audio).unwrap();
    pass.advance(
        Streams {
            video: &mut video,
            audio: &mut audio,
        },
        &model_audio,
        Streams {
            video: &mut video_velocity,
            audio: &mut audio_velocity,
        },
        Streams {
            video: &[0.0],
            audio: &[0.0],
        },
    )
    .unwrap();
    assert_eq!(video_velocity[0].to_bits(), 0x3f7cfcfd);
    assert_eq!(audio_velocity[0].to_bits(), 0x40d6eaeb);
}

#[test]
fn prepare_audio_rejects_mismatched_lengths_before_writing() {
    let pass = Schedule::new(Passes::Four).pass(0).unwrap();
    let mut destination = [-0.0f32, 1.25, -2.0];
    let before = destination.map(f32::to_bits);
    for source in [&[2.0, 3.0][..], &[2.0, 3.0, 4.0, 5.0][..]] {
        assert_eq!(
            pass.prepare_audio(source, &mut destination).unwrap_err(),
            format!(
                "H3 audio source length mismatch: expected 3, found {}",
                source.len()
            )
        );
        assert_eq!(destination.map(f32::to_bits), before);
    }
}

fn assert_shape_error_without_mutation(
    previous_video: &[f32],
    model_audio: &[f32],
    audio_velocity_len: usize,
    expected_error: &str,
) {
    let pass = Schedule::new(Passes::Eight).pass(1).unwrap();
    let mut video = [0.25_f32, -0.0];
    let mut audio = [1.25_f32, -0.5];
    let mut video_velocity = [1.0_f32, -0.125];
    let mut audio_velocity = [0.5_f32, 0.125];
    let before = [
        video.map(f32::to_bits),
        audio.map(f32::to_bits),
        video_velocity.map(f32::to_bits),
        audio_velocity.map(f32::to_bits),
    ];

    let result = pass.advance(
        Streams {
            video: &mut video,
            audio: &mut audio,
        },
        model_audio,
        Streams {
            video: &mut video_velocity,
            audio: &mut audio_velocity[..audio_velocity_len],
        },
        Streams {
            video: previous_video,
            audio: &[0.0, 0.0],
        },
    );
    assert_eq!(result.unwrap_err(), expected_error);
    assert_eq!(
        [
            video.map(f32::to_bits),
            audio.map(f32::to_bits),
            video_velocity.map(f32::to_bits),
            audio_velocity.map(f32::to_bits),
        ],
        before,
    );
}

#[test]
fn rejects_short_previous_estimate_without_mutating_streams() {
    assert_shape_error_without_mutation(
        &[0.125],
        &[1.0, -0.5],
        2,
        "H3 video previous estimate length mismatch: expected 2, found 1",
    );
}

#[test]
fn rejects_short_prepared_audio_without_mutating_streams() {
    assert_shape_error_without_mutation(
        &[0.125, 0.0],
        &[1.0],
        2,
        "H3 prepared audio length mismatch: expected 2, found 1",
    );
}

#[test]
fn rejects_short_velocity_without_mutating_streams() {
    assert_shape_error_without_mutation(
        &[0.125, 0.0],
        &[1.0, -0.5],
        1,
        "H3 audio velocity length mismatch: expected 2, found 1",
    );
}

#[test]
fn final_audio_uses_euler_bits_before_returning_to_its_original_coordinate() {
    struct Terminal;
    impl Step for Terminal {
        type Conditioning = ();

        fn predict(
            &mut self,
            _: StepInput<'_>,
            _: &(),
            _: NoiseLevels,
            out: Streams<&mut [f32]>,
        ) -> Result<(), String> {
            out.video[0] = 0.0;
            out.audio[0] = f32::from_bits(0x3f450000);
            Ok(())
        }
    }

    const SAMPLER_VIDEO: [f32; 2] = [f32::from_bits(0x3f4ccccd), 0.0];
    const MODEL_NOISE: [NoiseLevels; 2] = [noise(0x3f4ccccd, 0x3f000001), noise(0, 0)];
    let schedule = Schedule {
        sampler_video: &SAMPLER_VIDEO,
        model_noise: &MODEL_NOISE,
        history: &[],
    };
    let returned = sample(
        &mut Terminal,
        &(),
        &schedule,
        Streams {
            video: vec![0.0],
            audio: vec![f32::from_bits(0x3fba7063)],
        },
    )
    .unwrap();
    // Direct assignment of clean before scaling would give 0x3fa5027f.
    assert_eq!(returned.audio[0].to_bits(), 0x3fa5027e);
}

struct Broken;
impl Step for Broken {
    type Conditioning = ();

    fn predict(
        &mut self,
        _: StepInput<'_>,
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
