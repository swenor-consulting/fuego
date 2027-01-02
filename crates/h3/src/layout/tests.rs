use super::*;

#[test]
fn bf16_preserves_nans_without_panicking() {
    let inputs = [0x7fff_ffff, 0xffff_ffff, 0x7f80_0001, 0xff80_0001, 0x7fc0_0000];
    let actual = inputs.map(|bits| {
        let rounded = std::panic::catch_unwind(|| bf16(f32::from_bits(bits))).ok();
        println!("{bits:#010x} -> {rounded:04x?}");
        rounded.is_some_and(|x| f32::from_bits(u32::from(x) << 16).is_nan())
    });
    assert_eq!(actual, [true; 5], "each input must round to a BF16 NaN");
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "got {a}, want {b}");
}

#[test]
fn front_requires_matching_recipe_even_for_the_same_row_geometry() {
    let video = Video {
        frames: 1,
        height: 2,
        width: 2,
    };
    let fl2va = Layout::new(
        Recipe::Fl2va,
        vec![TextKind::Text],
        video,
        1,
        Conditioning::Keyframes(&[]),
    )
    .unwrap();
    let singularity = Layout::new(
        Recipe::Singularity,
        vec![TextKind::Text],
        video,
        1,
        Conditioning::References(&[]),
    )
    .unwrap();
    assert_eq!(fl2va.segments(), singularity.segments());
    assert_eq!(fl2va.positions(), singularity.positions());
    fl2va.require_recipe(Recipe::Fl2va).unwrap();
    singularity.require_recipe(Recipe::Singularity).unwrap();
    assert_eq!(
        fl2va.require_recipe(Recipe::Singularity).unwrap_err(),
        "H3 front recipe mismatch: layout fl2va, weights singularity"
    );
    assert_eq!(
        singularity.require_recipe(Recipe::Fl2va).unwrap_err(),
        "H3 front recipe mismatch: layout singularity, weights fl2va"
    );
}

#[test]
fn fl2va_refuses_keyframes_outside_the_target_pixel_timeline() {
    let build = |frames, index| {
        Layout::new(
            Recipe::Fl2va,
            vec![TextKind::Text],
            Video {
                frames,
                height: 2,
                width: 2,
            },
            1,
            Conditioning::Keyframes(&[index]),
        )
    };
    for (frames, pixels) in [(1, 1), (5, 17), (6, 18), (7, 22), (17, 56)] {
        let last = build(frames, pixels - 1).unwrap();
        assert_eq!(
            last.positions()[1][0].to_bits(),
            (1.0 + scaled(pixels - 1)).to_bits()
        );
    }
    let refused = [
        (0, 0),
        (1, 1),
        (5, 17),
        (6, 18),
        (7, 22),
        (17, 56),
        (17, usize::MAX),
    ]
    .map(|(frames, index)| {
        let error = build(frames, index).err();
        println!("{frames} latent frames, keyframe {index}: {error:?}");
        error
    });
    for error in refused {
        assert_eq!(
            error.as_deref(),
            Some("H3 FL2VA keyframe index outside target clip")
        );
    }
}

#[test]
fn matches_reference_geometry_bit_for_bit_for_both_recipes() {
    use sha2::{Digest, Sha256};

    let images = [Reference::Image {
        height: 28,
        width: 16,
    }; 3];
    for (recipe, text, frames, audio, conditioning, expected) in [
        (
            Recipe::Fl2va,
            335,
            17,
            93,
            Conditioning::Keyframes(&[0, 55]),
            "ced6cca823ced7f3380d288b6244f3d2b2aa4c71090191fcb901e6d643c97a9e",
        ),
        (
            Recipe::Singularity,
            844,
            12,
            65,
            Conditioning::References(&images),
            "b67650e91b16b51cf1698396c2abea0b1c487e5147bf057467dd60643aa991f4",
        ),
    ] {
        let layout = Layout::new(
            recipe,
            vec![TextKind::Text; text],
            Video {
                frames,
                height: 28,
                width: 16,
            },
            audio,
            conditioning,
        )
        .unwrap();
        let mut hash = Sha256::new();
        for row in layout.positions() {
            for x in row {
                hash.update(x.to_le_bytes());
            }
        }
        assert_eq!(
            &fuego_bundle::digest_hex(hash.finalize().as_ref()),
            expected.as_bytes()
        );
    }
}

#[test]
fn fl2va_preserves_text_kinds_and_anchors_keyframes_without_advancing_target_origin() {
    let layout = Layout::new(
        Recipe::Fl2va,
        vec![TextKind::Text, TextKind::Visual, TextKind::Text],
        Video {
            frames: 7,
            height: 4,
            width: 6,
        },
        2,
        Conditioning::Keyframes(&[0, 9]),
    )
    .unwrap();
    assert_eq!(
        layout
            .segments()
            .iter()
            .map(|s| (s.source, s.rows.clone()))
            .collect::<Vec<_>>(),
        [
            (Source::Text, 0..3),
            (Source::Keyframe(0), 3..9),
            (Source::Keyframe(1), 9..15),
            (Source::TargetAudio, 15..19),
            (Source::TargetVideo, 19..61),
        ]
    );
    let p = layout.positions();
    assert_eq!(&p[..3], &[[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]);
    near(p[3][0], 3.0);
    near(p[9][0], 18.0);
    near(p[19][1], (1.0 - 4.0 / 24_f64.sqrt()) * 16.0);
    near(p[19][2], (1.0 - 6.0 / 24_f64.sqrt()) * 16.0);
    near(p[21][2], p[19][2] + 64.0 / 24_f64.sqrt() * 2.0);
    near(p[15][2], p[19][2]);
    near(p[17][2], p[21][2]);
    assert_eq!(
        p[15..19].iter().map(|x| x[0]).collect::<Vec<_>>(),
        [3., 4., 3., 4.]
    );
    near(p[25][0], 3.0 + 5.0 / 3.0);
    near(p[49][0], 3.0 + 85.0 / 3.0);
    near(p[55][0], 33.0);

    let routing = layout
        .routing(Times {
            video: 0.01,
            audio: 0.04,
            reference_video: 0.999,
            reference_audio: 1.0,
        })
        .unwrap();
    assert_eq!(routing.levels, [0.01, 0.04, 0.999]);
    assert_eq!(&routing.tags[..3], &[1, 0, 1]);
    assert!(routing.tags[3..15].iter().all(|&x| x == 6));
    assert!(routing.tags[15..19].iter().all(|&x| x == 5));
    assert!(routing.tags[19..61].iter().all(|&x| x == 0));
}

#[test]
fn singularity_groups_clip_audio_before_video_and_advances_by_the_longer_stream() {
    let refs = [
        Reference::Image {
            height: 2,
            width: 2,
        },
        Reference::Clip {
            video: Video {
                frames: 2,
                height: 2,
                width: 4,
            },
            audio_frames: 3,
        },
        Reference::Audio { frames: 4 },
    ];
    let layout = Layout::new(
        Recipe::Singularity,
        vec![TextKind::Text; 2],
        Video {
            frames: 1,
            height: 4,
            width: 4,
        },
        1,
        Conditioning::References(&refs),
    )
    .unwrap();
    assert_eq!(
        layout
            .segments()
            .iter()
            .map(|s| (s.source, s.rows.clone()))
            .collect::<Vec<_>>(),
        [
            (Source::Text, 0..2),
            (Source::ReferenceVideo(0), 2..3),
            (Source::ReferenceAudio(1), 3..9),
            (Source::ReferenceVideo(1), 9..13),
            (Source::ReferenceAudio(2), 13..21),
            (Source::TargetAudio, 21..23),
            (Source::TargetVideo, 23..27),
        ]
    );
    let p = layout.positions();
    assert_eq!(p[2], [2., 0., 0.]);
    near(p[3][0], 3.0);
    near(p[6][0], 3.0);
    near(p[3][2], p[9][2]);
    near(p[6][2], p[10][2]);
    near(p[11][0], 3.0 + 5.0 / 3.0);
    near(p[13][0], 3.0 + 25.0 / 3.0);
    near(p[13][2], p[23][2]);
    near(p[17][2], p[24][2]);
    near(p[21][0], 7.0 + 25.0 / 3.0);
    near(p[23][0], p[21][0]);

    let times = Times::from_noise(NoiseLevels {
        video: 0.875,
        audio: 0.5,
    })
    .unwrap();
    let routing = layout.routing(times).unwrap();
    assert_eq!(routing.levels, [0.125, 0.5, 0.999, 1.0]);
    assert_eq!(
        routing.tags,
        [
            1, 1, 6, 11, 11, 11, 11, 11, 11, 6, 6, 6, 6, 11, 11, 11, 11, 11, 11, 11, 11, 5, 5, 0,
            0, 0, 0
        ]
    );
    let equal = Times::from_noise(NoiseLevels {
        video: 0.0,
        audio: 0.0,
    })
    .unwrap();
    let route = layout.routing(equal).unwrap();
    assert_eq!(route.levels, [1.0]);
    assert_eq!((route.tags[0], route.tags[2], route.tags[3]), (1, 0, 2));
}

#[test]
fn layout_refuses_invalid_shapes_and_accepts_the_maximum_packed_length() {
    let build = |text, video, audio, condition| {
        Layout::new(
            Recipe::Fl2va,
            vec![TextKind::Text; text],
            video,
            audio,
            condition,
        )
    };
    let one = Video {
        frames: 1,
        height: 2,
        width: 2,
    };
    assert!(build(1, one, 1, Conditioning::References(&[])).is_err());
    assert!(build(1, one, 1, Conditioning::Keyframes(&[7, 3])).is_err());
    assert!(build(1, one, 0, Conditioning::Keyframes(&[])).is_err());
    for (height, width) in [(3, 2), (2, 3)] {
        let odd = Video {
            height,
            width,
            ..one
        };
        assert!(build(1, odd, 1, Conditioning::Keyframes(&[]))
            .err()
            .unwrap()
            .contains("even latent height and width"));
    }
    assert!(build(
        1,
        Video {
            width: usize::MAX,
            ..one
        },
        1,
        Conditioning::Keyframes(&[])
    )
    .is_err());
    assert!(build(MAX_ROWS - 2, one, 1, Conditioning::Keyframes(&[])).is_err());
    let max = build(MAX_ROWS - 3, one, 1, Conditioning::Keyframes(&[])).unwrap();
    assert_eq!(max.segments().last().unwrap().rows, MAX_ROWS - 1..MAX_ROWS);
}

#[test]
fn rope_uses_axis_major_frequency_pairs_and_keeps_stereo_sign() {
    let layout = Layout::new(
        Recipe::Fl2va,
        vec![TextKind::Text; 2],
        Video {
            frames: 1,
            height: 4,
            width: 4,
        },
        1,
        Conditioning::Keyframes(&[]),
    )
    .unwrap();
    let mut inv_freq = [0.0; ROPE_FREQUENCIES];
    inv_freq[0] = 0.5;
    inv_freq[1] = 0.25;
    let pairs = layout.rope_pairs(&inv_freq).unwrap();
    let pair = |row: usize, axis: usize, freq: usize| {
        let at = (row * 48 + axis * ROPE_FREQUENCIES + freq) * 4;
        [
            u16::from_le_bytes([pairs[at], pairs[at + 1]]),
            u16::from_le_bytes([pairs[at + 2], pairs[at + 3]]),
        ]
    };
    assert_eq!(pair(1, 0, 0), [0x3f61, 0x3ef5]); // angle 0.5
    assert_eq!(pair(1, 0, 1), [0x3f78, 0x3e7d]); // angle 0.25
    assert_eq!(pair(1, 1, 0), [0x3f80, 0]);
    assert_eq!(pair(2, 1, 0), [0x3f80, 0]);
    assert_eq!(pair(2, 2, 0), [0x3f80, 0]);
    assert_ne!(pair(3, 2, 0), [0x3f80, 0]); // opposite stereo side is at w=16
}
