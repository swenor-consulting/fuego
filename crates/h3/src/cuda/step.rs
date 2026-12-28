use super::{
    check, front::device, fuego_cublaslt_workspace_bytes, h3_workspace_bytes, upload,
    AttentionKind, AttentionPlan, CudaUpload, CudaWeight, Front, FrontData, FrontRows, Recipe,
    StackKernel, WIDTH,
};
use crate::{
    ends::StepBundle,
    latent_rows::{self, AUDIO_ROW, VIDEO_ROW},
    layout::{Conditioning, Layout, Source, TextKind, Times, Video, MAX_TIME_LEVELS},
    sampler::{NoiseLevels, Step, Streams},
    time_embedding::sinusoidal_inputs,
};
use fuego_bundle::{MemoryBudget, Upload, VerifiedBundle};
use fuego_kernels::{spark_cuda_memcpy_d2h, spark_cuda_sync};
use std::{ffi::c_void, ops::Range, ptr, slice};

#[repr(C)]
struct FinalStream {
    weight: *const c_void,
    bias: *const c_void,
    output: *mut c_void,
    start: i32,
    rows: i32,
    cols: i32,
}

extern "C" {
    fn h3_time_workspace_bytes(levels: i32, fl2va: i32) -> usize;
    fn h3_heads_workspace_bytes(rows: i32, levels: i32, fl2va: i32) -> usize;
    fn h3_encode_time(
        levels: i32,
        fl2va: i32,
        input: *const c_void,
        weights: *const *mut c_void,
        output: *mut c_void,
        work: *mut c_void,
    ) -> i32;
    fn h3_heads(
        hidden: *const c_void,
        tags: *const c_void,
        time: *const c_void,
        levels: i32,
        fl2va: i32,
        norm: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        video: *const FinalStream,
        audio: *const FinalStream,
        work: *mut c_void,
    ) -> i32;
}

/// Stable conditioning plus target shapes. The text and reference slices are
/// reused across sampler passes, and references are already prepared/packed.
pub struct StepSpec<'a> {
    pub video: Video,
    pub audio_frames: usize,
    pub text_kinds: Vec<TextKind>,
    pub text: FrontData<'a>,
    pub conditioning: Conditioning<'a>,
    pub reference_rows: &'a [FrontRows<'a>],
}

#[derive(Clone, Copy)]
pub enum Capture {
    Front,
    Time,
    Block(usize),
    VideoVelocity,
    AudioVelocity,
}

/// A transient view of a model stage. The observer must copy any data it
/// needs before returning; the engine reuses the underlying buffers.
pub struct CaptureView<'a> {
    weight: &'a CudaWeight,
    bytes: usize,
}

impl CaptureView<'_> {
    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), String> {
        if offset > self.bytes || output.len() > self.bytes - offset {
            return Err("H3 capture read exceeds its buffer".into());
        }
        let src = self
            .weight
            .as_device_ptr()
            .cast::<u8>()
            .wrapping_add(offset)
            .cast();
        check(
            unsafe { spark_cuda_memcpy_d2h(output.as_mut_ptr().cast(), src, output.len()) },
            "H3 capture readback",
        )
    }
}

pub struct Denoiser<'a> {
    front: Front,
    layout: Layout,
    video: Video,
    audio_frames: usize,
    fixed: Vec<FrontRows<'a>>,
    rope: Vec<u8>,
    work_bytes: usize,
    target_video: Range<usize>,
    target_audio: Range<usize>,
    packed_video: Vec<f32>,
    packed_audio: Vec<f32>,
}

impl<'a> Denoiser<'a> {
    /// Sample `budget` before allocating the caller's inputs. `caller_live_bytes`
    /// covers latents, conditioning and the caller's peak sampler storage.
    pub fn load(
        spec: StepSpec<'a>,
        bundle: StepBundle,
        budget: MemoryBudget,
        caller_live_bytes: u64,
    ) -> Result<Self, String> {
        let recipe = bundle.recipe();
        let layout = Layout::new(
            recipe,
            spec.text_kinds,
            spec.video,
            spec.audio_frames,
            spec.conditioning,
        )?;
        let [.., audio, video] = layout.segments() else {
            unreachable!()
        };
        let (target_video, target_audio) = (video.rows.clone(), audio.rows.clone());
        let (nv, na) = (target_video.len(), target_audio.len());
        let rows = layout.positions().len();
        let levels = MAX_TIME_LEVELS as i32;
        let fl2va = i32::from(recipe == Recipe::Fl2va);
        let work_bytes = unsafe {
            h3_workspace_bytes(rows as i32, levels)
                .max(h3_time_workspace_bytes(levels, fl2va))
                .max(h3_heads_workspace_bytes(nv.max(na) as i32, levels, fl2va))
        };
        let state_bytes = rows * WIDTH * 2;
        let packed_bytes = (nv * VIDEO_ROW + na * AUDIO_ROW) * 4;
        let rope_bytes = rows * 48 * 4;
        let shared = unsafe { fuego_cublaslt_workspace_bytes() };
        let metadata = 2 * rows + rope_bytes + levels as usize * (2688 * 2 + 256 * 4);
        let run = 2 * state_bytes + packed_bytes + work_bytes + shared + metadata;
        let persistent = (packed_bytes + rope_bytes) as u64;
        let budget = MemoryBudget {
            capacity_bytes: budget
                .capacity_bytes
                .saturating_sub(caller_live_bytes)
                .saturating_sub(persistent),
            available_bytes: budget
                .available_bytes
                .saturating_sub(caller_live_bytes)
                .saturating_sub(persistent),
        };
        // Pre-admit the known lower bound before allocating the host staging rows.
        budget.admit(bundle.reservation(run as u64)?)?;
        let packed_video = vec![0.0; nv * VIDEO_ROW];
        let packed_audio = vec![0.0; na * AUDIO_ROW];
        let mut fixed = Vec::with_capacity(spec.reference_rows.len() + 1);
        fixed.push(FrontRows {
            source: Source::Text,
            data: spec.text,
        });
        fixed.extend(spec.reference_rows.iter().map(|r| FrontRows {
            source: r.source,
            data: r.data,
        }));
        let input = inputs(&fixed, &packed_video, &packed_audio);
        let front = Front::load(bundle, &layout, &input, budget, run as u64)?;
        let mut inv_freq = [0.0; 16];
        read_f32(device(&front.weights.ends, "rope.inv_freq"), &mut inv_freq)?;
        let rope = layout.rope_pairs(&inv_freq)?;
        Ok(Self {
            front,
            layout,
            video: spec.video,
            audio_frames: spec.audio_frames,
            fixed,
            rope,
            work_bytes,
            target_video,
            target_audio,
            packed_video,
            packed_audio,
        })
    }
}

impl Denoiser<'_> {
    pub fn geometry(&self) -> (&Layout, &[u8]) {
        (&self.layout, &self.rope)
    }

    /// Proof entry point for captures whose exact per-stream times are known.
    /// The sampler itself always derives the live times from its noise levels.
    pub fn predict_observed(
        &mut self,
        latents: Streams<&[f32]>,
        times: Times,
        velocities: Streams<&mut [f32]>,
        mut observe: impl FnMut(Capture, CaptureView<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        if velocities.video.len() != latents.video.len()
            || velocities.audio.len() != latents.audio.len()
        {
            return Err("H3 velocity buffers do not match the target streams".into());
        }
        let routing = self.layout.routing(times)?;
        latent_rows::video(self.video, latents.video, &mut self.packed_video)?;
        latent_rows::audio(self.audio_frames, latents.audio, &mut self.packed_audio)?;
        // The reference sampler casts target latents at model entry. It does
        // not round the already prepared FP32 visual/audio conditioning again.
        latent_rows::round_model_boundary(&mut self.packed_video, &mut self.packed_audio);
        let input = inputs(&self.fixed, &self.packed_video, &self.packed_audio);
        let packed = self.front.pack(&self.layout, &input)?;
        let mut backend = CudaUpload;
        let recipe = packed.weights.recipe;
        let w = &packed.weights.ends;
        let rows = self.layout.positions().len();
        let state_bytes = rows * WIDTH * 2;
        observe(
            Capture::Front,
            CaptureView {
                weight: packed.hidden,
                bytes: state_bytes,
            },
        )?;
        let other = backend.allocate(state_bytes)?;
        let work = backend.allocate(self.work_bytes)?;
        let modulation = encode_time(&mut backend, w, recipe, &routing.levels, &work)?;
        let (dtype, dim) = recipe.modulation_input();
        let elem = if dtype == fuego_bundle::Dtype::F32 {
            4
        } else {
            2
        };
        observe(
            Capture::Time,
            CaptureView {
                weight: &modulation,
                bytes: routing.levels.len() * dim * elem,
            },
        )?;
        let stack = StackKernel {
            attention: AttentionPlan::new(rows, AttentionKind::Bf16Values)?,
            recipe,
            levels: routing.levels.len() as i32,
            modulation,
            tags: upload(&mut backend, &routing.tags)?,
            rope: upload(&mut backend, &self.rope)?,
            work,
        };
        let slots = [packed.hidden, &other];
        for (i, weights) in packed.weights.blocks.iter().enumerate() {
            stack
                .forward(weights, slots[i & 1], slots[(i & 1) ^ 1])
                .map_err(|e| format!("H3 step b{i:02}: {e}"))?;
            observe(
                Capture::Block(i),
                CaptureView {
                    weight: slots[(i & 1) ^ 1],
                    bytes: state_bytes,
                },
            )?;
        }
        let hidden = slots[packed.weights.blocks.len() % 2];
        let video = backend.allocate(self.packed_video.len() * 4)?;
        let audio = backend.allocate(self.packed_audio.len() * 4)?;
        let video_rows = final_stream(w, &video, self.target_video.clone(), true);
        let audio_rows = final_stream(w, &audio, self.target_audio.clone(), false);
        check(
            unsafe {
                h3_heads(
                    hidden.as_device_ptr(),
                    stack.tags.as_device_ptr(),
                    stack.modulation.as_device_ptr(),
                    stack.levels,
                    i32::from(recipe == Recipe::Fl2va),
                    device(w, "final_layer.norm.weight"),
                    device(w, "final_layer.adaln_proj.linear.weight"),
                    device(w, "final_layer.adaln_proj.linear.bias"),
                    &video_rows,
                    &audio_rows,
                    stack.work.as_device_ptr(),
                )
            },
            "H3 final layer",
        )?;
        check(
            unsafe { spark_cuda_sync() },
            "H3 final layer synchronization",
        )?;
        observe(
            Capture::VideoVelocity,
            CaptureView {
                weight: &video,
                bytes: self.packed_video.len() * 4,
            },
        )?;
        observe(
            Capture::AudioVelocity,
            CaptureView {
                weight: &audio,
                bytes: self.packed_audio.len() * 4,
            },
        )?;
        read_f32(video.as_device_ptr(), &mut self.packed_video)?;
        read_f32(audio.as_device_ptr(), &mut self.packed_audio)?;
        // The reference casts the velocity to the input's BF16 dtype at
        // model exit. The sampler widens it to FP32 without a sign change.
        latent_rows::round_model_boundary(&mut self.packed_video, &mut self.packed_audio);
        latent_rows::unpatch_video(self.video, &self.packed_video, velocities.video)?;
        latent_rows::unpack_audio(self.audio_frames, &self.packed_audio, velocities.audio)
    }
}

impl Step for Denoiser<'_> {
    type Conditioning = ();

    fn predict(
        &mut self,
        latents: Streams<&[f32]>,
        _: &(),
        noise: NoiseLevels,
        velocities: Streams<&mut [f32]>,
    ) -> Result<(), String> {
        self.predict_observed(
            latents,
            Times::from_noise(noise)?,
            velocities,
            |_, _| Ok(()),
        )
    }
}

fn inputs<'a>(fixed: &[FrontRows<'a>], video: &'a [f32], audio: &'a [f32]) -> Vec<FrontRows<'a>> {
    fixed
        .iter()
        .map(|r| FrontRows {
            source: r.source,
            data: r.data,
        })
        .chain([
            FrontRows {
                source: Source::TargetAudio,
                data: FrontData::Audio(audio),
            },
            FrontRows {
                source: Source::TargetVideo,
                data: FrontData::Video(video),
            },
        ])
        .collect()
}

fn final_stream(
    w: &VerifiedBundle<CudaWeight>,
    output: &CudaWeight,
    range: Range<usize>,
    video: bool,
) -> FinalStream {
    let (weight, bias, cols) = if video {
        (
            "final_layer.video_out.weight",
            "final_layer.video_out.bias",
            VIDEO_ROW,
        )
    } else {
        (
            "final_layer.audio_out.weight",
            "final_layer.audio_out.bias",
            AUDIO_ROW,
        )
    };
    FinalStream {
        weight: device(w, weight),
        bias: device(w, bias),
        output: output.as_device_ptr(),
        start: range.start as i32,
        rows: range.len() as i32,
        cols: cols as i32,
    }
}

fn encode_time(
    backend: &mut CudaUpload,
    w: &VerifiedBundle<CudaWeight>,
    recipe: Recipe,
    levels: &[f32],
    work: &CudaWeight,
) -> Result<CudaWeight, String> {
    let (time_input, weights, bytes_per_level) = match recipe {
        Recipe::Fl2va => (
            upload_f32(backend, levels)?,
            [
                device(w, "adaln_t_table"),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ],
            8 * 4,
        ),
        Recipe::Singularity => {
            let mut input = [0.0; MAX_TIME_LEVELS * 256];
            for (dst, row) in input.chunks_exact_mut(256).zip(sinusoidal_inputs(levels)) {
                dst.copy_from_slice(&row);
            }
            (
                upload_f32(backend, &input[..levels.len() * 256])?,
                [
                    "time_embedder.proj_in.weight",
                    "time_embedder.proj_in.bias",
                    "time_embedder.proj_out.weight",
                    "time_embedder.proj_out.bias",
                ]
                .map(|name| device(w, name)),
                2688 * 2,
            )
        }
    };
    let time = backend.allocate(bytes_per_level * levels.len())?;
    check(
        unsafe {
            h3_encode_time(
                levels.len() as i32,
                i32::from(recipe == Recipe::Fl2va),
                time_input.as_device_ptr(),
                weights.as_ptr(),
                time.as_device_ptr(),
                work.as_device_ptr(),
            )
        },
        "H3 time embedding",
    )?;
    check(
        unsafe { spark_cuda_sync() },
        "H3 time embedding synchronization",
    )?;
    Ok(time)
}

fn upload_f32(backend: &mut CudaUpload, input: &[f32]) -> Result<CudaWeight, String> {
    let bytes =
        unsafe { slice::from_raw_parts(input.as_ptr().cast(), std::mem::size_of_val(input)) };
    upload(backend, bytes)
}

fn read_f32(src: *const c_void, dst: &mut [f32]) -> Result<(), String> {
    check(
        unsafe { spark_cuda_memcpy_d2h(dst.as_mut_ptr().cast(), src, std::mem::size_of_val(dst)) },
        "H3 FP32 readback",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires DGX Spark CUDA hardware"]
    fn audio_head_sharpness_fl2va() {
        audio_head_sharpness(Recipe::Fl2va);
    }

    #[test]
    #[ignore = "requires DGX Spark CUDA hardware"]
    fn audio_head_sharpness_singularity() {
        audio_head_sharpness(Recipe::Singularity);
    }

    fn audio_head_sharpness(recipe: Recipe) {
        const FRAMES: usize = 3;
        const ROWS: usize = 2 * FRAMES;
        const SIDE1_MIDDLE: usize = FRAMES + 1;
        const START: usize = 1; // one packed text row, then the audio, then one video row
        const DENSE_TIME: usize = 2688;
        let fl2va = recipe == Recipe::Fl2va;
        let layout = Layout::new(
            recipe,
            vec![TextKind::Text],
            Video {
                frames: 1,
                height: 2,
                width: 2,
            },
            FRAMES,
            if fl2va {
                Conditioning::Keyframes(&[])
            } else {
                Conditioning::References(&[])
            },
        )
        .unwrap();
        let routing = layout
            .routing(Times {
                video: 0.25,
                audio: 0.75,
                reference_video: 1.0,
                reference_audio: 1.0,
            })
            .unwrap();
        assert_eq!(routing.levels, [0.25, 0.75]);
        assert_eq!(routing.tags, [1, 5, 5, 5, 5, 5, 5, 0]);
        let audio_range = layout.segments()[1].rows.clone();
        let video_range = layout.segments()[2].rows.clone();
        assert_eq!(audio_range, START..START + ROWS);
        assert_eq!(video_range, START + ROWS..START + ROWS + 1);

        let mut backend = CudaUpload;
        let mut hidden = vec![32.0; (ROWS + 2) * WIDTH];
        hidden[(START + SIDE1_MIDDLE) * WIDTH + 5] = -32.0;
        if fl2va {
            // 4 × 48² == 9 × 32²: this preserves the exact RMS of 32.
            for row in hidden.chunks_exact_mut(WIDTH) {
                row[6..10].fill(48.0);
                row[10..15].fill(0.0);
            }
        }
        let hidden = upload(&mut backend, &bf16_bytes(&hidden)).unwrap();
        let mut norm = vec![0.0; WIDTH];
        norm[4] = 1.0;
        norm[5] = 1.0;
        norm[6] = 129.0 / 128.0;
        if fl2va {
            norm[7] = 131.0 / 128.0;
            norm[15] = 129.0 / 128.0;
        }
        let norm = upload(&mut backend, &bf16_bytes(&norm)).unwrap();

        // Both recipes give the routing sentinel (feature 0) shifts 1 and 2.
        // Singularity exposes a BF16 multiply-add, FL2VA exposes an FP32 one.
        let (fma_feature, separate_affine) = if fl2va {
            (15, 3.0 / 256.0 + f32::EPSILON)
        } else {
            (6, 1.0 / 64.0)
        };
        let (time, affine, bias) = if fl2va {
            let mut time = [0.0; 16];
            time[0] = 1.0;
            time[8] = 2.0;
            time[1] = 0.5 + f32::EPSILON;
            time[9] = time[1];
            let mut affine = vec![0; 2 * WIDTH * 8 * 2];
            affine[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // FP16 1.0
            let scale = 2 * ((WIDTH + fma_feature) * 8 + 1);
            affine[scale..scale + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
            let mut bias = vec![0; 2 * WIDTH * 2];
            let shift = 2 * fma_feature;
            bias[shift..shift + 2].copy_from_slice(&0xbe00u16.to_le_bytes()); // FP16 -1.5
            (
                upload_f32(&mut backend, &time).unwrap(),
                upload(&mut backend, &affine).unwrap(),
                upload(&mut backend, &bias).unwrap(),
            )
        } else {
            let mut time = vec![0.0; 2 * DENSE_TIME];
            time[DENSE_TIME] = 32.0; // SiLU(32) rounds to 32
            let mut affine = vec![0; 2 * WIDTH * DENSE_TIME * 2];
            affine[..2].copy_from_slice(&crate::layout::bf16(1.0 / 32.0).to_le_bytes());
            let mut bias = vec![0.0; 2 * WIDTH];
            bias[0] = 1.0;
            bias[6] = -1.5;
            bias[WIDTH + 6] = 0.5;
            (
                upload(&mut backend, &bf16_bytes(&time)).unwrap(),
                upload(&mut backend, &affine).unwrap(),
                upload(&mut backend, &bf16_bytes(&bias)).unwrap(),
            )
        };
        let work = backend
            .allocate(unsafe { h3_heads_workspace_bytes(ROWS as i32, 2, i32::from(fl2va)) })
            .unwrap();
        let mut video_weight = vec![0.0; VIDEO_ROW * WIDTH];
        video_weight[0] = 1.0;
        video_weight[WIDTH + fma_feature] = 1.0;
        let video_weight = upload_f32(&mut backend, &video_weight).unwrap();
        let stream_bias = upload_f32(&mut backend, &[0.0; VIDEO_ROW]).unwrap();
        let video = backend.allocate(VIDEO_ROW * 4).unwrap();
        let audio = backend.allocate(ROWS * AUDIO_ROW * 4).unwrap();
        let v = FinalStream {
            weight: video_weight.as_device_ptr(),
            bias: stream_bias.as_device_ptr(),
            output: video.as_device_ptr(),
            start: video_range.start as i32,
            rows: 1,
            cols: VIDEO_ROW as i32,
        };
        let mut run = |tags: &[u8], weights: &[f32]| {
            let tags = upload(&mut backend, tags).unwrap();
            let weights = upload_f32(&mut backend, weights).unwrap();
            let a = FinalStream {
                weight: weights.as_device_ptr(),
                bias: stream_bias.as_device_ptr(),
                output: audio.as_device_ptr(),
                start: audio_range.start as i32,
                rows: ROWS as i32,
                cols: AUDIO_ROW as i32,
            };
            check(
                unsafe {
                    h3_heads(
                        hidden.as_device_ptr(),
                        tags.as_device_ptr(),
                        time.as_device_ptr(),
                        2,
                        i32::from(fl2va),
                        norm.as_device_ptr(),
                        affine.as_device_ptr(),
                        bias.as_device_ptr(),
                        &v,
                        &a,
                        work.as_device_ptr(),
                    )
                },
                "H3 native audio sharpness head",
            )
            .unwrap();
            let mut audio_raw = [[f32::NAN; AUDIO_ROW]; ROWS];
            let mut video_raw = [f32::NAN; VIDEO_ROW];
            read_f32(audio.as_device_ptr(), audio_raw.as_flattened_mut()).unwrap();
            read_f32(video.as_device_ptr(), &mut video_raw).unwrap();
            assert_eq!(video_raw[0], 1.0);
            assert_eq!(video_raw[1], separate_affine, "{recipe:?} video head FMA");
            assert!(video_raw[2..].iter().all(|&x| x == 0.0));
            audio_raw
        };
        let mut weights = vec![0.0; AUDIO_ROW * WIDTH];
        weights[0] = 1.0; // route
        weights[WIDTH + 4] = 0.5;
        weights[WIDTH + 5] = -0.5;
        weights[2 * WIDTH + 4] = -1.0;
        weights[2 * WIDTH + 5] = 1.0;
        weights[3 * WIDTH + 6] = 1.0; // FP32 identities expose the internal casts
        weights[4 * WIDTH + 7] = 1.0;
        if fl2va {
            weights[5 * WIDTH + fma_feature] = 1.0;
        }
        let actual = run(&routing.tags, &weights);
        let rounding = if fl2va {
            [194.0 / 128.0, 196.0 / 128.0]
        } else {
            [1.0 / 64.0, 0.0]
        };
        let omitted = if fl2va {
            [387.0 / 256.0, 393.0 / 256.0]
        } else {
            [3.0 / 256.0, 0.0]
        };
        for (i, row) in actual.iter().enumerate() {
            assert_eq!(
                row[3..5],
                rounding,
                "{recipe:?} internal BF16 rounding at audio row {i}"
            );
            assert_eq!(row[0], 2.0, "{recipe:?} consumed audio time at row {i}");
            let sentinels = if i == SIDE1_MIDDLE {
                [1.0, -2.0]
            } else {
                [0.0; 2]
            };
            assert_eq!(row[1..3], sentinels);
            if fl2va {
                assert_eq!(row[5], separate_affine, "{recipe:?} audio head FMA");
            }
            assert!(row[5 + usize::from(fl2va)..].iter().all(|&x| x == 0.0));
        }

        let mut tags = routing.tags;
        tags[START + SIDE1_MIDDLE] = 2; // keep audio kind, select video level
        let wrong_time = run(&tags, &weights);
        let mut expected = actual;
        expected[SIDE1_MIDDLE][0] = 1.0;
        assert_eq!(wrong_time, expected);
        tags[START + SIDE1_MIDDLE] = 5;

        let (left, right) = weights.split_at_mut(2 * WIDTH);
        left[WIDTH..].swap_with_slice(&mut right[..WIDTH]);
        let swapped = run(&tags, &weights);
        expected = actual;
        expected[SIDE1_MIDDLE].swap(1, 2);
        assert_eq!(swapped, expected);
        for (raw, sentinels) in [(actual, [1.0, -2.0]), (swapped, [-2.0, 1.0])] {
            let mut stereo = [0.0; ROWS * AUDIO_ROW];
            latent_rows::unpack_audio(FRAMES, raw.as_flattened(), &mut stereo).unwrap();
            assert_eq!(
                [stereo[ROWS + SIDE1_MIDDLE], stereo[2 * ROWS + SIDE1_MIDDLE]],
                sentinels
            );
        }

        let (left, right) = weights.split_at_mut(2 * WIDTH);
        left[WIDTH..].swap_with_slice(&mut right[..WIDTH]);
        weights.iter_mut().for_each(|w| *w *= 1.005);
        let gained = run(&tags, &weights);
        // Same input and zero bias: scaled audio GEMM weights inject gain in
        // the product itself. At [side 1, t=1, c=1] the FP64 dot is 1 with
        // no cancellation, so sum(abs(products)) is 1 as well.
        let nu = (WIDTH + 4) as f64 * 2f64.powi(-24);
        let fp32_bound = nu / (1.0 - nu);
        let fraction = |raw: &[[f32; AUDIO_ROW]; ROWS]| {
            (f64::from(raw[SIDE1_MIDDLE][1]) - 1.0).abs() / fp32_bound
        };
        let baseline = fraction(&actual);
        let gain = fraction(&gained);
        assert!(
            baseline <= 1.0 && gain > 15.0 && gain < 16.0,
            "{recipe:?} gain probe: {baseline}, {gain}"
        );
        println!(
            "{recipe:?} side=1 frame=1 tag=5→2 affine=2→1 packed/stereo=[1,-2]→[-2,1] \
             rounding={rounding:?} omitted_or_contracted={omitted:?} gain_bound_fraction={baseline:.4}→{gain:.4}"
        );
    }

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&x| crate::layout::bf16(x).to_le_bytes())
            .collect()
    }

    #[test]
    #[ignore = "requires DGX Spark CUDA hardware"]
    fn final_heads_use_timestep_without_modality_and_keep_positive_raw_velocity() {
        let mut backend = CudaUpload;
        // Two active rows with different timestep and modality tags; the
        // skipped row has unrelated state. A zero norm isolates head routing.
        let hidden = upload(&mut backend, &vec![0; 3 * WIDTH * 2]).unwrap();
        let tags = upload(&mut backend, &[1, 5, 0]).unwrap();
        let time = upload_f32(
            &mut backend,
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
        )
        .unwrap();
        let norm = upload(&mut backend, &vec![0; WIDTH * 2]).unwrap();
        let mut weight = vec![0; 2 * WIDTH * 8 * 2];
        // FP16 1.0 at shift[0], input[0].
        weight[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let weight = upload(&mut backend, &weight).unwrap();
        let bias = upload(&mut backend, &vec![0; 2 * WIDTH * 2]).unwrap();
        let work = backend
            .allocate(unsafe { h3_heads_workspace_bytes(1, 2, 1) })
            .unwrap();
        let mut head_weight = vec![0.0; WIDTH * VIDEO_ROW];
        head_weight[0] = 3.0;
        let v_weight = upload_f32(&mut backend, &head_weight).unwrap();
        head_weight[0] = 5.0;
        let a_weight = upload_f32(&mut backend, &head_weight[..WIDTH * AUDIO_ROW]).unwrap();
        let head_bias = upload_f32(&mut backend, &[0.25; VIDEO_ROW]).unwrap();
        let video = backend.allocate(VIDEO_ROW * 4).unwrap();
        let audio = backend.allocate(AUDIO_ROW * 4).unwrap();
        let v = FinalStream {
            weight: v_weight.as_device_ptr(),
            bias: head_bias.as_device_ptr(),
            output: video.as_device_ptr(),
            start: 2,
            rows: 1,
            cols: VIDEO_ROW as i32,
        };
        let a = FinalStream {
            weight: a_weight.as_device_ptr(),
            bias: head_bias.as_device_ptr(),
            output: audio.as_device_ptr(),
            start: 1,
            rows: 1,
            cols: AUDIO_ROW as i32,
        };
        check(
            unsafe {
                h3_heads(
                    hidden.as_device_ptr(),
                    tags.as_device_ptr(),
                    time.as_device_ptr(),
                    2,
                    1,
                    norm.as_device_ptr(),
                    weight.as_device_ptr(),
                    bias.as_device_ptr(),
                    &v,
                    &a,
                    work.as_device_ptr(),
                )
            },
            "H3 synthetic final heads",
        )
        .unwrap();
        let mut v = [0.0; VIDEO_ROW];
        let mut a = [0.0; AUDIO_ROW];
        read_f32(video.as_device_ptr(), &mut v).unwrap();
        read_f32(audio.as_device_ptr(), &mut a).unwrap();
        assert_eq!(v[0], 3.25);
        assert_eq!(a[0], 10.25);
        assert!(v[1..].iter().chain(&a[1..]).all(|x| *x == 0.25));
    }
}
