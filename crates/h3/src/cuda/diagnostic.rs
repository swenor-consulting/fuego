// Copyright Fuego contributors. SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::bundle::QKV;
use std::fmt;

extern "C" {
    fn h3_diagnostic_prepare(
        plan: *const c_void,
        weights: *const *mut c_void,
        fl2va: i32,
        input: *mut c_void,
        time: *mut c_void,
        tags: *mut c_void,
        rope: *mut c_void,
        work: *mut c_void,
        packed: *mut *mut c_void,
    ) -> i32;
    fn h3_diagnostic_launch(
        variant: Variant,
        rows: i32,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
    ) -> i32;
    fn h3_diagnostic_resources(variant: Variant, info: *mut i32) -> i32;
}

#[derive(Clone, Copy, Debug)]
#[repr(i32)]
pub(super) enum Variant {
    HeadMajor,
    Cohorts,
}

impl Variant {
    pub(super) const ALL: [Self; 2] = [Self::HeadMajor, Self::Cohorts];

    pub(super) fn launch(
        self,
        rows: usize,
        qkv: [*mut c_void; 3],
        out: *mut c_void,
    ) -> Result<(), String> {
        let [q, k, v] = qkv;
        check(
            unsafe { h3_diagnostic_launch(self, rows as i32, q, k, v, out) },
            "H3 fused diagnostic attention",
        )
    }

    fn accepts_resources(self) -> Result<bool, String> {
        let mut info = [0; 4];
        check(
            unsafe { h3_diagnostic_resources(self, info.as_mut_ptr()) },
            "H3 fused diagnostic occupancy",
        )?;
        let [registers, shared, local, ctas] = info;
        let eligible = local == 0 && ctas >= 2;
        println!("resources {self} registers={registers} shared_bytes={shared} local_bytes={local} ctas_per_sm={ctas} eligible={eligible}");
        Ok(eligible)
    }
}

impl fmt::Display for Variant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::HeadMajor => "head-major",
            Self::Cohorts => "cohorts",
        })
    }
}

fn download(src: *mut c_void, offset: usize, dst: &mut [u8]) -> Result<(), String> {
    check(
        unsafe {
            spark_cuda_memcpy_d2h(
                dst.as_mut_ptr().cast(),
                src.cast::<u8>().add(offset).cast(),
                dst.len(),
            )
        },
        "H3 diagnostic attention download",
    )
}

fn compare(src: *mut c_void, reference: &[u8], chunk: &mut [u8]) -> Result<(f64, f64), String> {
    let (mut square, mut norm, mut max) = (0.0, 0.0, 0.0_f64);
    let chunk_size = chunk.len();
    for (i, expected) in reference.chunks(chunk_size).enumerate() {
        let actual = &mut chunk[..expected.len()];
        download(src, i * chunk_size, actual)?;
        for (a, b) in bf16_values(actual).zip(bf16_values(expected)) {
            if !a.is_finite() || !b.is_finite() {
                return Err("nonfinite H3 diagnostic attention output".into());
            }
            let b = f64::from(b);
            let d = f64::from(a) - b;
            square += d * d;
            norm += b * b;
            max = max.max(d.abs());
        }
    }
    Ok((
        if square == 0.0 {
            0.0
        } else {
            (square / norm).sqrt()
        },
        max,
    ))
}

/// Offline A/B replay only: all arms read the same packed operands of this case.
pub fn attention_diagnostic(
    root: &Path,
    case: &Case,
    input: &Input<'_>,
    budget: MemoryBudget,
    runs: usize,
) -> Result<(), String> {
    let rows = input.check(case.recipe)?;
    if rows != 42_837 || !(5..=1000).contains(&runs) {
        return Err("H3 attention replay requires 42,837 rows and 5..=1000 sample pairs".into());
    }
    let mut eligible = [false; 2];
    for (i, variant) in Variant::ALL.into_iter().enumerate() {
        eligible[i] = variant.accepts_resources()?;
    }
    if !eligible.into_iter().any(|ok| ok) {
        return Err("no H3 diagnostic kernel meets the local-memory and occupancy gates".into());
    }

    let input_bytes = input.hidden.len();
    let live_host = input_bytes + input.modulation.len() + input.tags.len() + input.rope.len();
    let work_bytes = unsafe { h3_workspace_bytes(rows as i32) };
    let device = input_bytes + live_host + work_bytes + unsafe { fuego_cublaslt_workspace_bytes() };
    let out_bytes = rows * QKV * 2;
    let chunk_bytes = 32 * QKV * 2;
    let budget = MemoryBudget {
        capacity_bytes: budget
            .capacity_bytes
            .checked_sub(live_host as u64)
            .ok_or("H3 diagnostic case exceeds host memory budget")?,
        available_bytes: budget.available_bytes,
    };
    let mut backend = CudaUpload;
    let weights = bundle::load(
        root,
        case,
        &mut backend,
        budget,
        (device + out_bytes + chunk_bytes) as u64,
    )?;
    let seq = DeviceSequence::new(&mut backend, weights.recipe, input, rows, work_bytes)?;
    let weights = weights.weights.each_ref().map(CudaWeight::as_device_ptr);
    let mut packed = [ptr::null_mut(); 5];
    check(
        unsafe {
            h3_diagnostic_prepare(
                seq.attention.0,
                weights.as_ptr(),
                i32::from(seq.recipe == Recipe::Fl2va),
                seq.slots[0].as_device_ptr(),
                seq.modulation.as_device_ptr(),
                seq.tags.as_device_ptr(),
                seq.rope.as_device_ptr(),
                seq.work.as_device_ptr(),
                packed.as_mut_ptr(),
            )
        },
        "H3 diagnostic pack QKV",
    )?;
    check(
        unsafe { spark_cuda_sync() },
        "H3 diagnostic pack synchronization",
    )?;
    let [q, k, v, out, work] = packed;
    let old = || {
        check(
            unsafe { h3_attention(seq.attention.0, q, k, v, out, work) },
            "H3 stock tiled attention",
        )
    };
    let fused = |variant: Variant| variant.launch(rows, [q, k, v], out);

    old()?;
    check(
        unsafe { spark_cuda_sync() },
        "H3 stock output synchronization",
    )?;
    let mut reference = vec![0; out_bytes];
    let mut chunk = vec![0; chunk_bytes];
    download(out, 0, &mut reference)?;
    for (variant, ok) in Variant::ALL.into_iter().zip(eligible) {
        if !ok {
            continue;
        }
        fused(variant)?;
        check(
            unsafe { spark_cuda_sync() },
            "H3 fused output synchronization",
        )?;
        let (relative_l2, max_abs) = compare(out, &reference, &mut chunk)?;
        println!("legacy_distance {variant} relative_l2={relative_l2:.9} max_abs={max_abs:.9}");
    }
    drop((reference, chunk));

    for _ in 0..2 {
        old()?;
        for (variant, ok) in Variant::ALL.into_iter().zip(eligible) {
            if ok {
                fused(variant)?;
            }
        }
    }
    check(unsafe { spark_cuda_sync() }, "H3 diagnostic warmups")?;
    let start = Event::new()?;
    let end = Event::new()?;
    let time = |variant| -> Result<f32, String> {
        start.record()?;
        match variant {
            Some(variant) => fused(variant)?,
            None => old()?,
        }
        end.record()?;
        check(
            unsafe { cudaEventSynchronize(end.0) },
            "H3 diagnostic timed attention",
        )?;
        let mut ms = 0.0;
        check(
            unsafe { cudaEventElapsedTime(&mut ms, start.0, end.0) },
            "H3 diagnostic event timing",
        )?;
        Ok(ms)
    };
    for run in 0..runs {
        for step in 0..2 {
            let i = (step + run) % 2;
            if !eligible[i] {
                continue;
            }
            let variant = Variant::ALL[i];
            let (stock, candidate, lead) = if run % 2 == 0 {
                (time(None)?, time(Some(variant))?, "stock")
            } else {
                let candidate = time(Some(variant))?;
                (time(None)?, candidate, "fused")
            };
            println!(
                "sample {} {variant} lead={lead} stock_ms={stock:.6} fused_ms={candidate:.6}",
                run + 1
            );
        }
    }
    Ok(())
}
