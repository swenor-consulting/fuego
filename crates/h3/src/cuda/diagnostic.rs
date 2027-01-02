// Copyright Fuego contributors. SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::bundle::{HEADS, HEAD_DIM, QKV};

extern "C" {
    fn h3_diagnostic_prepare(
        rows: i32,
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
        variant: Fault,
        rows: i32,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
    ) -> i32;
    fn h3_diagnostic_resources(info: *mut i32) -> i32;
}

#[derive(Clone, Copy, Debug)]
#[repr(i32)]
pub(super) enum Fault {
    #[cfg(test)]
    OmitLastKey = 1,
    OmitLastQueryTile = 2,
}

impl Fault {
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
}

fn check_resources() -> Result<(), String> {
    let mut info = [0; 4];
    check(
        unsafe { h3_diagnostic_resources(info.as_mut_ptr()) },
        "H3 fused diagnostic occupancy",
    )?;
    let [registers, shared, local, ctas] = info;
    let eligible = local == 0 && ctas >= 2;
    println!("resources head-major registers={registers} shared_bytes={shared} local_bytes={local} ctas_per_sm={ctas} eligible={eligible}");
    if !eligible {
        return Err("H3 fused attention misses the local-memory or occupancy gate".into());
    }
    Ok(())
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

#[derive(Clone, Copy, Default)]
struct Distance {
    square: f64,
    norm: f64,
    max: f64,
}

impl Distance {
    fn add(&mut self, actual: f32, reference: f32) {
        let reference = f64::from(reference);
        let d = f64::from(actual) - reference;
        self.square += d * d;
        self.norm += reference * reference;
        self.max = self.max.max(d.abs());
    }

    fn print(self, group: &str) {
        let l2 = if self.square == 0.0 {
            0.0
        } else {
            (self.square / self.norm).sqrt()
        };
        println!(
            "legacy_distance head-major {group} relative_l2={l2:.9} max_abs={:.9}",
            self.max
        );
    }
}

fn compare(
    rows: usize,
    src: *mut c_void,
    reference: &[u8],
    chunk: &mut [u8],
) -> Result<(), String> {
    let mut whole = Distance::default();
    let mut groups = [[Distance::default(); 4]; 4];
    let chunk_size = chunk.len();
    for (i, expected) in reference.chunks(chunk_size).enumerate() {
        let actual = &mut chunk[..expected.len()];
        download(src, i * chunk_size, actual)?;
        let row_bytes = QKV * 2;
        let head_bytes = HEAD_DIM * 2;
        for (local_row, (a, b)) in actual
            .chunks_exact(row_bytes)
            .zip(expected.chunks_exact(row_bytes))
            .enumerate()
        {
            let row = i * (chunk_size / row_bytes) + local_row;
            for (head, (a, b)) in a
                .chunks_exact(head_bytes)
                .zip(b.chunks_exact(head_bytes))
                .enumerate()
            {
                let group = &mut groups[row * 4 / rows][head * 4 / HEADS];
                for (d, (a, b)) in bf16_values(a).zip(bf16_values(b)).enumerate() {
                    if !b.is_finite() {
                        return Err(format!(
                            "nonfinite stock at query {row}, head {head}, component {d}"
                        ));
                    }
                    if !a.is_finite() {
                        return Err(format!(
                            "nonfinite fused at query {row}, head {head}, component {d}: {a}"
                        ));
                    }
                    whole.add(a, b);
                    group.add(a, b);
                }
            }
        }
    }
    whole.print("all");
    for (q, groups) in groups.into_iter().enumerate() {
        for (h, distance) in groups.into_iter().enumerate() {
            distance.print(&format!("row_quarter={q} head_group={h}"));
        }
    }
    Ok(())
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
    check_resources()?;

    let input_bytes = input.hidden.len();
    let live_host = input_bytes + input.modulation.len() + input.tags.len() + input.rope.len();
    let plan = AttentionPlan::new(rows, AttentionKind::Bf16Values)?;
    let score_bytes = unsafe { h3_attention_workspace_bytes(plan.0) };
    let work_bytes = unsafe { h3_workspace_bytes(rows as i32) };
    let device = input_bytes
        + live_host
        + work_bytes
        + score_bytes
        + unsafe { fuego_cublaslt_workspace_bytes() };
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
    let scores = backend.allocate(score_bytes)?;
    let weights = weights.weights.each_ref().map(CudaWeight::as_device_ptr);
    let mut packed = [ptr::null_mut(); 4];
    check(
        unsafe {
            h3_diagnostic_prepare(
                seq.rows,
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
    let [q, k, v, out] = packed;
    let old = || {
        check(
            unsafe { h3_attention(plan.0, q, k, v, out, scores.as_device_ptr()) },
            "H3 stock tiled attention",
        )
    };
    let fused = || {
        check(
            unsafe { h3_fused_attention(rows as i32, q, k, v, out) },
            "H3 fused attention",
        )
    };
    let poison = || {
        check(
            unsafe { fuego_kernels::spark_cuda_memset(out, 0xff, out_bytes) },
            "H3 diagnostic attention NaN fill",
        )
    };
    let synchronize = || {
        check(
            unsafe { spark_cuda_sync() },
            "H3 attention compare synchronization",
        )
    };

    old()?;
    check(
        unsafe { spark_cuda_sync() },
        "H3 stock output synchronization",
    )?;
    let mut reference = vec![0; out_bytes];
    let mut chunk = vec![0; chunk_bytes];
    download(out, 0, &mut reference)?;
    poison()?;
    Fault::OmitLastQueryTile.launch(rows, [q, k, v], out)?;
    synchronize()?;
    let expected = "nonfinite fused at query 42816, head 0, component 0: NaN";
    match compare(rows, out, &reference, &mut chunk) {
        Err(err) if err == expected => println!("planted last-query-tile fault rejected: {err}"),
        Err(err) => {
            return Err(format!(
                "last-query-tile fault failed for the wrong reason: {err}"
            ))
        }
        Ok(()) => {
            return Err("the replay accepted a fused kernel with an unwritten query tile".into())
        }
    }
    poison()?;
    fused()?;
    synchronize()?;
    compare(rows, out, &reference, &mut chunk)?;
    drop((reference, chunk));

    for _ in 0..2 {
        old()?;
        fused()?;
    }
    check(unsafe { spark_cuda_sync() }, "H3 diagnostic warmups")?;
    let start = Event::new()?;
    let end = Event::new()?;
    let time = |launch: &dyn Fn() -> Result<(), String>| -> Result<f32, String> {
        start.record()?;
        launch()?;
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
        let (stock, candidate, lead) = if run % 2 == 0 {
            (time(&old)?, time(&fused)?, "stock")
        } else {
            let candidate = time(&fused)?;
            (time(&old)?, candidate, "fused")
        };
        println!(
            "sample {} head-major lead={lead} stock_ms={stock:.6} fused_ms={candidate:.6}",
            run + 1
        );
    }
    Ok(())
}
