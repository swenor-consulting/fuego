use super::{
    check, fuego_cublaslt_workspace_bytes, h3_workspace_bytes, AttentionKind, AttentionPlan,
    CudaUpload, CudaWeight,
};
use crate::{
    bundle::WIDTH,
    ends::{LoadedStep, StepBundle},
    latent_rows::{AUDIO_ROW, VIDEO_ROW},
    layout::{Layout, Source},
};
use fuego_bundle::{MemoryBudget, Upload, VerifiedBundle};
use fuego_kernels::{spark_cuda_memcpy_d2h, spark_cuda_sync};
use std::{ffi::c_void, ptr, slice};

const RAW_TEXT: usize = 5120;

extern "C" {
    fn h3_project_workspace_bytes(rows: i32) -> usize;
    fn h3_project_rows(
        rows: i32,
        inner: i32,
        text: i32,
        input: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        out: *mut c_void,
        workspace: *mut c_void,
    ) -> i32;
    fn h3_refine_text(
        plan: *const c_void,
        refiner: *const [*mut c_void; 10],
        final_norm: *const c_void,
        text: *mut c_void,
        workspace: *mut c_void,
    ) -> i32;
}

/// Inputs are already noise-augmented when required. Float rows are produced
/// by the packers in `latent_rows`; text is contiguous row-major BF16.
#[derive(Clone, Copy)]
pub enum FrontData<'a> {
    Text(&'a [u16]),
    EncodedText(&'a [u16]),
    Video(&'a [f32]),
    Audio(&'a [f32]),
}

pub struct FrontRows<'a> {
    pub source: Source,
    pub data: FrontData<'a>,
}

struct Sizes {
    input: usize,
    work: usize,
    hidden: usize,
    projection_global: usize,
}

impl Sizes {
    fn inspect(layout: &Layout, rows: &[FrontRows<'_>]) -> Result<Self, String> {
        let segments = layout.segments();
        if rows.len() != segments.len() {
            return Err("H3 front inputs do not cover the layout".into());
        }
        let mut input = 0;
        let mut project_rows = 0;
        let mut refiner_rows = 0;
        for (segment, provided) in segments.iter().zip(rows) {
            let n = segment.rows.len();
            if segment.source != provided.source {
                return Err("H3 front input order does not match the layout".into());
            }
            let bytes = match (&provided.data, segment.source) {
                (FrontData::EncodedText(x), Source::Text) if x.len() == n * WIDTH => continue,
                (FrontData::Text(x), Source::Text) if x.len() == n * RAW_TEXT => {
                    refiner_rows = n;
                    x.len() * 2
                }
                (FrontData::Audio(x), Source::TargetAudio | Source::ReferenceAudio(_))
                    if x.len() == n * AUDIO_ROW =>
                {
                    x.len() * 4
                }
                (
                    FrontData::Video(x),
                    Source::TargetVideo | Source::ReferenceVideo(_) | Source::Keyframe(_),
                ) if x.len() == n * VIDEO_ROW => x.len() * 4,
                _ => return Err("H3 front input kind or shape does not match the layout".into()),
            };
            input = input.max(bytes);
            project_rows = project_rows.max(n);
        }
        let mut work = unsafe { h3_project_workspace_bytes(project_rows as i32) };
        let projection_global = if refiner_rows != 0 {
            work = work.max(unsafe { h3_workspace_bytes(refiner_rows as i32, 0) });
            unsafe { fuego_cublaslt_workspace_bytes() }
        } else {
            0
        };
        Ok(Self {
            input,
            work,
            hidden: layout.positions().len() * WIDTH * 2,
            projection_global,
        })
    }

    fn bytes(&self) -> u64 {
        (self.input + self.work + self.hidden + self.projection_global) as u64
    }
}

/// Retains the exact stack and ends. Admission includes caller-provided later
/// peak scratch and packed state when they exceed the front pass's working set.
pub struct Front {
    pub(super) weights: LoadedStep<CudaWeight>,
    run_bytes: u64,
    hidden: Option<(usize, CudaWeight)>,
}

impl Front {
    pub fn load(
        bundle: StepBundle,
        layout: &Layout,
        rows: &[FrontRows<'_>],
        budget: MemoryBudget,
        later_run_bytes: u64,
    ) -> Result<Self, String> {
        let run_bytes = Sizes::inspect(layout, rows)?.bytes().max(later_run_bytes);
        let weights = bundle.load(&mut CudaUpload, budget, run_bytes)?;
        Ok(Self {
            weights,
            run_bytes,
            hidden: None,
        })
    }

    /// Compute packed block-0 state. Output stays on the device; staging is
    /// shared by all segments and reused by the text refiner.
    pub fn pack(
        &mut self,
        layout: &Layout,
        rows: &[FrontRows<'_>],
    ) -> Result<PackedFront<'_>, String> {
        let sizes = Sizes::inspect(layout, rows)?;
        if sizes.bytes() > self.run_bytes {
            return Err("H3 front input exceeds admitted scratch and packed state".into());
        }
        let mut backend = CudaUpload;
        if self
            .hidden
            .as_ref()
            .is_none_or(|(bytes, _)| *bytes != sizes.hidden)
        {
            self.hidden = None;
            self.hidden = Some((sizes.hidden, backend.allocate(sizes.hidden)?));
        }
        let (_, hidden) = self.hidden.as_mut().unwrap();
        let mut input = backend.allocate(sizes.input)?;
        let work = backend.allocate(sizes.work)?;
        let w = &self.weights.ends;
        for (segment, input_rows) in layout.segments().iter().zip(rows) {
            let offset = segment.rows.start * WIDTH * 2;
            let n = segment.rows.len();
            let out = hidden
                .as_device_ptr()
                .cast::<u8>()
                .wrapping_add(offset)
                .cast();
            let (src, stem, inner, raw_text) = match input_rows.data {
                FrontData::EncodedText(x) => {
                    backend.copy(hidden, offset, bytes(x))?;
                    continue;
                }
                FrontData::Text(x) => (bytes(x), "condition_proj", RAW_TEXT, true),
                FrontData::Video(x) => (bytes(x), "video_patch_proj", VIDEO_ROW, false),
                FrontData::Audio(x) => (bytes(x), "audio_patch_proj", AUDIO_ROW, false),
            };
            backend.copy(&mut input, 0, src)?;
            let weight = device(w, &format!("{stem}.weight"));
            let bias = device(w, &format!("{stem}.bias"));
            check(
                unsafe {
                    h3_project_rows(
                        n as i32,
                        inner as i32,
                        i32::from(raw_text),
                        input.as_device_ptr(),
                        weight,
                        bias,
                        out,
                        work.as_device_ptr(),
                    )
                },
                "H3 front projection",
            )?;
            if raw_text {
                let plan = AttentionPlan::new(n, AttentionKind::Bf16Values)?;
                let refiner = [refiner_weights(w, 0), refiner_weights(w, 1)];
                check(
                    unsafe {
                        h3_refine_text(
                            plan.0,
                            refiner.as_ptr(),
                            device(w, "token_refiner.final_norm.weight"),
                            out,
                            work.as_device_ptr(),
                        )
                    },
                    "H3 text refinement",
                )?;
                check(
                    unsafe { spark_cuda_sync() },
                    "H3 text refinement synchronization",
                )?;
            }
        }
        check(unsafe { spark_cuda_sync() }, "H3 front synchronization")?;
        Ok(PackedFront {
            hidden,
            weights: &self.weights,
            bytes: sizes.hidden,
        })
    }
}

pub struct PackedFront<'a> {
    pub(super) hidden: &'a CudaWeight,
    pub(super) weights: &'a LoadedStep<CudaWeight>,
    bytes: usize,
}

impl PackedFront<'_> {
    /// Copy the BF16 block-0 state to host storage for local parity checks.
    pub fn capture(&self, dst: &mut [u16]) -> Result<(), String> {
        if std::mem::size_of_val(dst) != self.bytes {
            return Err("invalid H3 packed front capture size".into());
        }
        check(
            unsafe {
                spark_cuda_memcpy_d2h(
                    dst.as_mut_ptr().cast(),
                    self.hidden.as_device_ptr(),
                    self.bytes,
                )
            },
            "H3 front capture",
        )
    }
}

pub(super) fn device(w: &VerifiedBundle<CudaWeight>, name: &str) -> *mut c_void {
    w.weights[name].1.as_device_ptr()
}

fn refiner_weights(w: &VerifiedBundle<CudaWeight>, ordinal: usize) -> [*mut c_void; 10] {
    let names = [
        "norm1.weight",
        "attn.qkv_proj.weight",
        "attn.q_norm.weight",
        "attn.k_norm.weight",
        "attn.out_proj.weight",
        "norm2.weight",
        "mlp.fc1.weight",
        "mlp.fc2.weight",
    ];
    let [a, b, c, d, e, f, g, h] =
        names.map(|name| device(w, &format!("token_refiner.blocks.{ordinal}.{name}")));
    [a, b, c, d, e, f, g, h, ptr::null_mut(), ptr::null_mut()]
}

fn bytes<T: Copy>(values: &[T]) -> &[u8] {
    // Only numeric, padding-free f32/u16 inputs are passed here.
    unsafe { slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::upload;

    #[test]
    #[ignore = "requires DGX Spark CUDA hardware"]
    fn front_projection_accumulates_and_biases_before_rounding_each_row() {
        let mut backend = CudaUpload;
        let rows = 3;
        let out = backend.allocate(rows * WIDTH * 2).unwrap();
        let work = backend
            .allocate(unsafe { h3_project_workspace_bytes(rows as i32) })
            .unwrap();
        for (inner, text) in [(VIDEO_ROW, false), (AUDIO_ROW, false), (RAW_TEXT, true)] {
            let mut input = vec![0.0f32; rows * inner];
            for (r, x) in [1.0, -2.0, 3.0].into_iter().enumerate() {
                input[r * inner] = x;
                input[r * inner + 1] = 1.0;
                input[(r + 1) * inner - 1] = 2.0 * x;
            }
            let mut weight = vec![0.0f32; WIDTH * inner];
            let mut bias = vec![0.0f32; WIDTH];
            weight[0] = 0.5;
            weight[1] = 3.0 / 1024.0;
            weight[inner - 1] = -1.0;
            weight[WIDTH * inner - 1] = 1.0;
            bias[0] = 1.0 / 256.0;
            bias[WIDTH - 1] = -0.5;
            fn operand(backend: &mut CudaUpload, x: &[f32], text: bool) -> CudaWeight {
                if text {
                    let x: Vec<_> = x.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
                    upload(backend, bytes(&x)).unwrap()
                } else {
                    upload(backend, bytes(x)).unwrap()
                }
            }
            let input = operand(&mut backend, &input, text);
            let weight = operand(&mut backend, &weight, text);
            let bias = operand(&mut backend, &bias, text);
            check(
                unsafe {
                    h3_project_rows(
                        rows as i32,
                        inner as i32,
                        i32::from(text),
                        input.as_device_ptr(),
                        weight.as_device_ptr(),
                        bias.as_device_ptr(),
                        out.as_device_ptr(),
                        work.as_device_ptr(),
                    )
                },
                "H3 synthetic front projection",
            )
            .unwrap();
            let mut got = vec![0; rows * WIDTH];
            check(
                unsafe {
                    spark_cuda_memcpy_d2h(
                        got.as_mut_ptr().cast(),
                        out.as_device_ptr(),
                        rows * WIDTH * 2,
                    )
                },
                "H3 synthetic front projection readback",
            )
            .unwrap();
            for (row, x) in got.chunks_exact(WIDTH).zip([1.0f32, -2.0, 3.0]) {
                let to_bf16 = |x: f32| {
                    let bits = x.to_bits();
                    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
                };
                assert_eq!(row[0], to_bf16(-1.5 * x + 7.0 / 1024.0));
                assert_eq!(row[WIDTH - 1], to_bf16(2.0 * x - 0.5));
                assert!(row[1..WIDTH - 1].iter().all(|&x| x & 0x7fff == 0));
            }
        }
    }
}
