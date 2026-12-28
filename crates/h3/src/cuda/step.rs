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
        post_mod_audio: *mut c_void,
        replay_audio: *const c_void,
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
    AudioPostMod,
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
        observe: impl FnMut(Capture, CaptureView<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        self.predict_with_taps(latents, times, velocities, false, observe)
    }

    pub fn predict_with_taps(
        &mut self,
        latents: Streams<&[f32]>,
        times: Times,
        velocities: Streams<&mut [f32]>,
        tap_audio_post_mod: bool,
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
        let post_bytes = self.target_audio.len() * WIDTH * 4;
        let post = tap_audio_post_mod
            .then(|| backend.allocate(post_bytes))
            .transpose()?;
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
                    post.as_ref()
                        .map_or(ptr::null_mut(), CudaWeight::as_device_ptr),
                    ptr::null(),
                )
            },
            "H3 final layer",
        )?;
        check(
            unsafe { spark_cuda_sync() },
            "H3 final layer synchronization",
        )?;
        if let Some(weight) = &post {
            observe(
                Capture::AudioPostMod,
                CaptureView {
                    weight,
                    bytes: post_bytes,
                },
            )?;
        }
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

    /// Replay the same final norm/affine and strict FP32 audio linear on stock
    /// target-audio rows only; no attention or sampler runs here.
    pub fn replay_audio_head(
        &self,
        times: Times,
        hidden: &[u8],
        post_mod: &[f32],
        post_replayed: &mut [f32],
        raw_from_hidden: &mut [f32],
        raw_from_post: &mut [f32],
        linear_weight: &mut [f32],
        linear_bias: &mut [f32],
    ) -> Result<(), String> {
        let n = self.target_audio.len();
        if hidden.len() != n * WIDTH * 2
            || post_mod.len() != n * WIDTH
            || post_replayed.len() != n * WIDTH
            || raw_from_hidden.len() != n * AUDIO_ROW
            || raw_from_post.len() != n * AUDIO_ROW
            || linear_weight.len() != AUDIO_ROW * WIDTH
            || linear_bias.len() != AUDIO_ROW
        {
            return Err("H3 audio head replay shape mismatch".into());
        }
        let routing = self.layout.routing(times)?;
        let mut backend = CudaUpload;
        let w = &self.front.weights.ends;
        let recipe = self.front.weights.recipe;
        let levels = routing.levels.len() as i32;
        let fl2va = i32::from(recipe == Recipe::Fl2va);
        let work_bytes = unsafe {
            h3_time_workspace_bytes(levels, fl2va)
                .max(h3_heads_workspace_bytes(n as i32, levels, fl2va))
        };
        let work = backend.allocate(work_bytes)?;
        let time = encode_time(&mut backend, w, recipe, &routing.levels, &work)?;
        let tags = upload(&mut backend, &routing.tags[self.target_audio.clone()])?;
        let hidden = upload(&mut backend, hidden)?;
        let original_post = upload_f32(&mut backend, post_mod)?;
        let replayed_post = backend.allocate(post_replayed.len() * 4)?;
        let raw = backend.allocate(raw_from_post.len() * 4)?;
        let audio = final_stream(w, &raw, 0..n, false);
        read_f32(audio.weight, linear_weight)?;
        read_f32(audio.bias, linear_bias)?;
        let run = |post_out, post_in| {
            check(
                unsafe {
                    h3_heads(
                        hidden.as_device_ptr(),
                        tags.as_device_ptr(),
                        time.as_device_ptr(),
                        levels,
                        fl2va,
                        device(w, "final_layer.norm.weight"),
                        device(w, "final_layer.adaln_proj.linear.weight"),
                        device(w, "final_layer.adaln_proj.linear.bias"),
                        ptr::null(),
                        &audio,
                        work.as_device_ptr(),
                        post_out,
                        post_in,
                    )
                },
                "H3 audio head replay",
            )?;
            check(
                unsafe { spark_cuda_sync() },
                "H3 audio head replay synchronization",
            )
        };
        run(replayed_post.as_device_ptr(), ptr::null())?;
        read_f32(replayed_post.as_device_ptr(), post_replayed)?;
        read_f32(raw.as_device_ptr(), raw_from_hidden)?;
        run(ptr::null_mut(), original_post.as_device_ptr())?;
        read_f32(raw.as_device_ptr(), raw_from_post)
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
        let post = backend.allocate(WIDTH * 4).unwrap();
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
                    post.as_device_ptr(),
                    ptr::null(),
                )
            },
            "H3 synthetic final heads",
        )
        .unwrap();
        let mut video_values = [0.0; VIDEO_ROW];
        let mut audio_values = [0.0; AUDIO_ROW];
        read_f32(video.as_device_ptr(), &mut video_values).unwrap();
        read_f32(audio.as_device_ptr(), &mut audio_values).unwrap();
        assert_eq!(video_values[0], 3.25);
        assert_eq!(audio_values[0], 10.25);
        assert!(video_values[1..]
            .iter()
            .chain(&audio_values[1..])
            .all(|x| *x == 0.25));
        let mut tapped = [0.0; WIDTH];
        read_f32(post.as_device_ptr(), &mut tapped).unwrap();
        assert_eq!(tapped[0], 2.0);
        tapped[0] = 4.0;
        let stock_post = upload_f32(&mut backend, &tapped).unwrap();
        check(
            unsafe {
                h3_heads(
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    2,
                    1,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    &a,
                    work.as_device_ptr(),
                    ptr::null_mut(),
                    stock_post.as_device_ptr(),
                )
            },
            "H3 synthetic same-input audio projection",
        )
        .unwrap();
        read_f32(audio.as_device_ptr(), &mut audio_values).unwrap();
        assert_eq!(audio_values[0], 20.25);
        assert!(audio_values[1..].iter().all(|x| *x == 0.25));
    }
}
