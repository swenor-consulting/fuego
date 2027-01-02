use crate::{
    bundle::{self, Recipe, TENSOR_COUNT, WIDTH},
    case::Case,
    fixture::MAX_ROWS,
    metrics::{difference, original_differences, Difference},
};
use fuego_bundle::{Dtype, MemoryBudget, Upload, STAGING_BYTES};
use fuego_kernels::{
    bundle::{CudaUpload, CudaWeight},
    spark_cuda_memcpy_d2h, spark_cuda_sync,
};
use std::{ffi::c_void, path::Path, ptr};

const ROPE_PAIRS: usize = 48;

extern "C" {
    fn h3_workspace_bytes(rows: i32) -> usize;
    fn fuego_cublaslt_workspace_bytes() -> usize;
    #[cfg(any(test, feature = "attention-diagnostic"))]
    fn h3_attention_create(plan: *mut *mut c_void, rows: i32, kind: AttentionKind) -> i32;
    #[cfg(any(test, feature = "attention-diagnostic"))]
    fn h3_attention_destroy(plan: *mut c_void);
    #[cfg(any(test, feature = "attention-diagnostic"))]
    fn h3_attention_workspace_bytes(plan: *const c_void) -> usize;
    #[cfg(any(test, feature = "attention-diagnostic"))]
    fn h3_attention(
        plan: *const c_void,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        work: *mut c_void,
    ) -> i32;
    #[cfg(any(test, feature = "attention-diagnostic"))]
    fn h3_fused_attention(
        rows: i32,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
    ) -> i32;
    fn h3_forward(
        rows: i32,
        weights: *const *mut c_void,
        fl2va: i32,
        input: *mut c_void,
        time: *mut c_void,
        tags: *mut c_void,
        rope: *mut c_void,
        output: *mut c_void,
        work: *mut c_void,
    ) -> i32;
    fn h3_forward_checked(
        rows: i32,
        weights: *const *mut c_void,
        fl2va: i32,
        input: *mut c_void,
        time: *mut c_void,
        tags: *mut c_void,
        rope: *mut c_void,
        output: *mut c_void,
        work: *mut c_void,
    ) -> i32;
    fn cudaEventCreate(event: *mut *mut c_void) -> i32;
    fn cudaEventDestroy(event: *mut c_void) -> i32;
    fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> i32;
    fn cudaEventSynchronize(event: *mut c_void) -> i32;
    fn cudaEventElapsedTime(ms: *mut f32, start: *mut c_void, end: *mut c_void) -> i32;
}

fn check(status: i32, op: &str) -> Result<(), String> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("{op} failed ({status})"))
    }
}

struct Event(*mut c_void);
impl Event {
    fn new() -> Result<Self, String> {
        let mut p = ptr::null_mut();
        check(unsafe { cudaEventCreate(&mut p) }, "cudaEventCreate")?;
        Ok(Self(p))
    }
    fn record(&self) -> Result<(), String> {
        check(
            unsafe { cudaEventRecord(self.0, ptr::null_mut()) },
            "cudaEventRecord",
        )
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        unsafe { cudaEventDestroy(self.0) };
    }
}

pub struct Input<'a> {
    pub hidden: &'a [u8],
    pub modulation: &'a [u8],
    pub tags: &'a [u8],
    pub rope: &'a [u8],
    pub time: f32,
    pub levels: [f32; 2],
}
impl Input<'_> {
    fn check(&self, recipe: Recipe) -> Result<usize, String> {
        let rows = self.tags.len();
        let (dtype, dim) = recipe.modulation_input();
        let bytes = if dtype == Dtype::F32 { 4 } else { 2 };
        if !(1..=MAX_ROWS).contains(&rows) {
            return Err(format!(
                "H3 exact attention supports 1..={MAX_ROWS} rows; got {rows}"
            ));
        }
        if self.hidden.len() != rows * WIDTH * 2
            || self.rope.len() != rows * ROPE_PAIRS * 4
            || self.modulation.len() != 2 * dim * bytes
        {
            return Err("invalid H3 packed input lengths".into());
        }
        if self.tags.iter().any(|&tag| tag >= 6)
            || !self.time.is_finite()
            || self.levels.iter().any(|x| !x.is_finite())
        {
            return Err("invalid H3 row tag, time or level".into());
        }
        for (tensor, f32_bytes) in [
            (self.hidden, false),
            (self.rope, false),
            (self.modulation, bytes == 4),
        ] {
            let finite = if f32_bytes {
                tensor
                    .chunks_exact(4)
                    .all(|x| f32::from_le_bytes(x.try_into().unwrap()).is_finite())
            } else {
                tensor
                    .chunks_exact(2)
                    .all(|x| u16::from_le_bytes([x[0], x[1]]) & 0x7f80 != 0x7f80)
            };
            if !finite {
                return Err("nonfinite H3 input".into());
            }
        }
        Ok(rows)
    }
}

pub struct Parity {
    pub candidate: Difference,
    pub baseline: Difference,
    pub update: Difference,
    pub baseline_update: Difference,
}
impl Parity {
    pub fn passes(&self) -> bool {
        self.candidate.passes_against_baseline(self.baseline)
            && self.update.passes_update(self.baseline_update)
    }
}

pub struct Timing {
    pub median_ms: f32,
    pub min_ms: f32,
    pub max_ms: f32,
    pub runs: usize,
    pub warmups: usize,
}

pub struct Report {
    pub parity: Parity,
    pub timing: Option<Timing>,
    pub peak_buffer_bytes: u64,
}

fn upload(backend: &mut CudaUpload, data: &[u8]) -> Result<CudaWeight, String> {
    let mut dst = backend.allocate(data.len())?;
    backend.copy(&mut dst, 0, data)?;
    Ok(dst)
}

// Same discriminants as AttentionKind in cuda/attention.cuh.
#[cfg(any(test, feature = "attention-diagnostic"))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
enum AttentionKind {
    Bf16Values = 0,
    #[cfg(test)]
    Fp32Values = 1,
    #[cfg(test)]
    DenseWitness = 2,
}

#[cfg(any(test, feature = "attention-diagnostic"))]
struct AttentionPlan(*mut c_void);

#[cfg(any(test, feature = "attention-diagnostic"))]
impl AttentionPlan {
    fn new(rows: usize, kind: AttentionKind) -> Result<Self, String> {
        let mut plan = ptr::null_mut();
        check(
            unsafe { h3_attention_create(&mut plan, rows as i32, kind) },
            "H3 attention GEMM plan",
        )?;
        Ok(Self(plan))
    }
}
#[cfg(any(test, feature = "attention-diagnostic"))]
impl Drop for AttentionPlan {
    fn drop(&mut self) {
        unsafe { h3_attention_destroy(self.0) };
    }
}

struct DeviceSequence {
    rows: i32,
    recipe: Recipe,
    slots: [CudaWeight; 2],
    modulation: CudaWeight,
    tags: CudaWeight,
    rope: CudaWeight,
    work: CudaWeight,
}

impl DeviceSequence {
    fn new(
        backend: &mut CudaUpload,
        recipe: Recipe,
        input: &Input<'_>,
        rows: usize,
        work_bytes: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            rows: rows as i32,
            recipe,
            slots: [
                upload(backend, input.hidden)?,
                backend.allocate(input.hidden.len())?,
            ],
            modulation: upload(backend, input.modulation)?,
            tags: upload(backend, input.tags)?,
            rope: upload(backend, input.rope)?,
            work: backend.allocate(work_bytes)?,
        })
    }

    fn forward<const CHECKED: bool>(
        &self,
        weights: &[CudaWeight; TENSOR_COUNT],
        source: usize,
    ) -> Result<(), String> {
        let weights = weights.each_ref().map(CudaWeight::as_device_ptr);
        let forward = if CHECKED {
            h3_forward_checked
        } else {
            h3_forward
        };
        check(
            unsafe {
                forward(
                    self.rows,
                    weights.as_ptr(),
                    i32::from(self.recipe == Recipe::Fl2va),
                    self.slots[source].as_device_ptr(),
                    self.modulation.as_device_ptr(),
                    self.tags.as_device_ptr(),
                    self.rope.as_device_ptr(),
                    self.slots[source ^ 1].as_device_ptr(),
                    self.work.as_device_ptr(),
                )
            },
            "H3 forward (negative codes indicate GEMM failure)",
        )
    }

    fn read_slot(&self, slot: usize, offset: usize, dst: &mut [u8]) -> Result<(), String> {
        check(
            unsafe {
                spark_cuda_memcpy_d2h(
                    dst.as_mut_ptr().cast(),
                    self.slots[slot]
                        .as_device_ptr()
                        .cast::<u8>()
                        .add(offset)
                        .cast(),
                    dst.len(),
                )
            },
            "H3 output download",
        )
    }

    fn readback(&self, rows: usize) -> Result<Vec<f32>, String> {
        check(unsafe { spark_cuda_sync() }, "H3 forward synchronization")?;
        let mut raw = vec![0u8; rows * WIDTH * 2];
        self.read_slot(1, 0, &mut raw)?;
        Ok(bf16_values(&raw).collect())
    }
}

#[cfg(feature = "attention-diagnostic")]
mod diagnostic;
#[cfg(feature = "attention-diagnostic")]
pub use diagnostic::attention_diagnostic;

mod stack_run;
pub use stack_run::{Checkpoints, StackReport, StackRun};

#[cfg(test)]
mod spark_test;

pub fn bf16_values(data: &[u8]) -> impl Iterator<Item = f32> + '_ {
    data.chunks_exact(2)
        .map(|p| f32::from_bits(u32::from(u16::from_le_bytes([p[0], p[1]])) << 16))
}

/// The two reference streams are independent FP32 and original BF16 (SDPA),
/// on exactly the supplied packed input. Bounds cover caller-owned live host
/// inputs plus the H3/CUDA buffers; OS and driver headroom are operator-owned.
pub struct Job<'a> {
    pub root: &'a Path,
    pub case: &'a Case,
    pub input: Input<'a>,
    pub fp32: &'a [f32],
    pub original_bf16: &'a [f32],
    pub budget: MemoryBudget,
    pub runs: usize,
}

impl Job<'_> {
    pub fn run(self) -> Result<Report, String> {
        let rows = self.input.check(self.case.recipe)?;
        if !(5..=1000).contains(&self.runs)
            || self.fp32.len() != rows * WIDTH
            || self.original_bf16.len() != rows * WIDTH
        {
            return Err("expected 5..=1000 timed runs and two matching reference outputs".into());
        }
        let in_bytes = self.input.hidden.len();
        let fixture_bytes =
            in_bytes + self.input.modulation.len() + self.input.tags.len() + self.input.rope.len();
        // Fused attention needs no score workspace. The projection workspace
        // is separate and remains live alongside the block layout.
        let work_bytes = unsafe { h3_workspace_bytes(rows as i32) };
        let shared_bytes = unsafe { fuego_cublaslt_workspace_bytes() };
        let device_run_bytes = fixture_bytes + in_bytes + work_bytes + shared_bytes;
        // Two decoded references, the decoded block input and output, and a
        // temporary output download. Count live host fixture buffers as well.
        let host_bytes = fixture_bytes + 9 * in_bytes;
        if host_bytes as u64 > self.budget.capacity_bytes {
            return Err("H3 host fixture exceeds memory limit".into());
        }
        // MemAvailable was sampled with the fixture and decoded references already
        // live; charge only additional host buffers to that side of admission.
        let already_live = fixture_bytes + 4 * in_bytes;
        let budget = MemoryBudget {
            capacity_bytes: self.budget.capacity_bytes - already_live as u64,
            available_bytes: self.budget.available_bytes,
        };
        let input: Vec<_> = bf16_values(self.input.hidden).collect();
        let (baseline, baseline_update) =
            original_differences(self.original_bf16, self.fp32, &input)?;
        let mut backend = CudaUpload;
        let weights = bundle::load(
            self.root,
            self.case,
            &mut backend,
            budget,
            (device_run_bytes + host_bytes - already_live) as u64,
        )?;
        let peak_buffer_bytes =
            weights.resident_bytes + (device_run_bytes.max(STAGING_BYTES) + host_bytes) as u64;
        let device =
            DeviceSequence::new(&mut backend, weights.recipe, &self.input, rows, work_bytes)?;
        device.forward::<true>(&weights.weights, 0)?;
        let actual = device.readback(rows)?;
        let parity = Parity {
            candidate: difference(&actual, self.fp32, None)?,
            baseline,
            update: difference(&actual, self.fp32, Some(&input))?,
            baseline_update,
        };
        if !matches!(rows, 384 | 42_837 | MAX_ROWS) || !parity.passes() {
            return Ok(Report {
                parity,
                timing: None,
                peak_buffer_bytes,
            });
        }
        drop((input, actual));
        const WARMUPS: usize = 3;
        for _ in 0..WARMUPS {
            device.forward::<false>(&weights.weights, 0)?;
        }
        check(unsafe { spark_cuda_sync() }, "H3 warmups")?;
        let start = Event::new()?;
        let end = Event::new()?;
        let mut times = Vec::with_capacity(self.runs);
        for _ in 0..self.runs {
            start.record()?;
            device.forward::<false>(&weights.weights, 0)?;
            end.record()?;
            check(unsafe { cudaEventSynchronize(end.0) }, "H3 timed forward")?;
            let mut ms = 0.0;
            check(
                unsafe { cudaEventElapsedTime(&mut ms, start.0, end.0) },
                "H3 CUDA event timing",
            )?;
            times.push(ms);
        }
        times.sort_unstable_by(f32::total_cmp);
        let middle = times.len() / 2;
        let median_ms = (times[middle] + times[(times.len() - 1) / 2]) * 0.5;
        Ok(Report {
            parity,
            timing: Some(Timing {
                median_ms,
                min_ms: times[0],
                max_ms: *times.last().unwrap(),
                warmups: WARMUPS,
                runs: times.len(),
            }),
            peak_buffer_bytes,
        })
    }
}
