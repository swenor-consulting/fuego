use super::*;
use crate::attention_probe;
use crate::block::{reference, silu, Geometry, Matrix, Weights};
use crate::bundle::{AFFINE, FF, HEADS, HEAD_DIM, QKV};
use std::time::Instant;

const FIRST_SLAB: usize = 4096;
const ROWS: usize = FIRST_SLAB + 65;
const PATTERNS: usize = 18;
type Entry = (usize, usize, f64);

fn bf16(x: f64) -> u16 {
    let bits = (x as f32).to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn bf16_exact(x: f64) -> f64 {
    f32::from_bits(u32::from(bf16(x)) << 16) as f64
}

fn encode(x: f64, dtype: Dtype) -> u16 {
    if dtype == Dtype::BF16 || x == 0.0 {
        return bf16(x);
    }
    // All synthetic FP16 weights are dyadic and exactly normal in FP16.
    let bits = (x as f32).to_bits();
    ((bits >> 16) & 0x8000) as u16
        | ((((bits >> 23) & 0xff) - 112) as u16) << 10
        | ((bits >> 13) & 1023) as u16
}

fn vector(backend: &mut CudaUpload, values: &[f64], dtype: Dtype) -> CudaWeight {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|&x| encode(x, dtype).to_le_bytes())
        .collect();
    upload(backend, &bytes).unwrap()
}

fn matrix(
    backend: &mut CudaUpload,
    rows: usize,
    cols: usize,
    entries: impl Iterator<Item = Entry>,
    dtype: Dtype,
) -> CudaWeight {
    let mut bytes = vec![0; rows * cols * 2];
    for (row, col, value) in entries {
        let at = 2 * (row * cols + col);
        bytes[at..at + 2].copy_from_slice(&encode(value, dtype).to_le_bytes());
    }
    upload(backend, &bytes).unwrap()
}

fn synthetic(recipe: Recipe) {
    let started = Instant::now();
    let taps = |n, input, step, offset, weight| -> Vec<Entry> {
        (0..n)
            .map(|r| (r, (step * r + offset) % input, weight))
            .collect()
    };
    // WIDTH is 42 * HEAD_DIM. A stride through the projection channels
    // alone repeats heads 0–13 in heads 42–55. Give each head its own phase.
    let head_taps = |step, offset, weight| -> Vec<Entry> {
        (0..QKV)
            .map(|r| (r, (step * r + offset + r / HEAD_DIM) % WIDTH, weight))
            .collect()
    };
    let q = head_taps(1, 0, 0.75);
    let k = head_taps(1, 5, 0.625);
    let v = head_taps(3, 11, 0.5);
    let mut out = taps(WIDTH, QKV, 1, 0, 0.75);
    out.extend(taps(WIDTH, QKV, 1, WIDTH, 0.5));
    let mut up = taps(FF, WIDTH, 1, 29, 1.0);
    up.extend(
        taps(FF, WIDTH, 1, 73, 0.375)
            .into_iter()
            .map(|(r, c, x)| (FF + r, c, x)),
    );
    let mut down = taps(WIDTH, FF, 1, 0, 0.75);
    down.extend(taps(WIDTH, FF, 1, WIDTH, 0.5));
    down.extend(taps(WIDTH, FF, 1, 2 * WIDTH, 0.375));
    // Give the last FFN channel enough fan-out to detect its loss even
    // under the whole-block acceptance threshold.
    down.extend((0..256).map(|r| (r, FF - 1, 1.0)));
    let norm1 = vec![1.0; WIDTH];
    let norm2 = vec![0.875; WIDTH];
    let norm_q: Vec<_> = (0..HEAD_DIM).map(|i| 0.75 + (i % 5) as f64 / 8.0).collect();
    let norm_k: Vec<_> = (0..HEAD_DIM).map(|i| 1.25 - (i % 7) as f64 / 8.0).collect();
    let row_patterns: Vec<_> = (0..ROWS)
        .map(|r| {
            if r < FIRST_SLAB {
                r % 12
            } else {
                12 + (r - FIRST_SLAB) % 6
            }
        })
        .collect();
    let mut multiplicities = [0; PATTERNS];
    for &p in &row_patterns {
        multiplicities[p] += 1;
    }
    let hidden: Vec<_> = (0..PATTERNS * WIDTH)
        .map(|i| (((i.wrapping_mul(2654435761) ^ (i >> 5)) >> 24) % 31) as f64 / 32.0 - 0.375)
        .collect();
    let rotations: Vec<Vec<_>> = (0..PATTERNS)
        .map(|row| {
            (0..ROPE_PAIRS)
                .map(|p| {
                    let angle = row as f64 * (p + 3) as f64 / 29.0;
                    [bf16_exact(angle.cos()), bf16_exact(angle.sin())]
                })
                .collect()
        })
        .collect();
    let tags: Vec<_> = (0..PATTERNS).map(|r| (r % 6) as u8).collect();
    let (_, dim) = recipe.modulation_input();
    let coords: Vec<_> = (0..2 * dim)
        .map(|i| (i / dim) as f64 * 1.5 + (i % 7) as f64 / 8.0 - 0.75)
        .collect();
    let mod_weight = taps(AFFINE, dim, 1, 3, 0.125);
    let bias: Vec<_> = (0..AFFINE)
        .map(|i| {
            let vector = i / WIDTH;
            let shift = (vector / 6) as f64 / 8.0;
            match vector % 6 {
                2 | 5 => 0.75 + shift,
                0 | 3 => -0.125 + shift,
                _ => shift,
            }
        })
        .collect();
    let table: Vec<Vec<_>> = coords
        .chunks_exact(dim)
        .map(|level| {
            let coords: Vec<_> = level
                .iter()
                .copied()
                .map(|x| match recipe {
                    Recipe::Fl2va => x,
                    Recipe::Singularity => silu(x),
                })
                .collect();
            let mut projection = bias.clone();
            for &(row, col, w) in &mod_weight {
                projection[row] += w * coords[col];
            }
            projection
        })
        .collect();
    let mod_rows: Vec<_> = tags
        .iter()
        .map(|&tag| {
            let level = usize::from(tag) / 3;
            let base = (usize::from(tag) % 3) * 6 * WIDTH;
            std::array::from_fn(|i| &table[level][base + i * WIDTH..base + (i + 1) * WIDTH])
        })
        .collect();
    let rotation_refs: Vec<_> = rotations.iter().map(Vec::as_slice).collect();
    let expected: Vec<_> = reference(
        Geometry {
            width: WIDTH,
            heads: HEADS,
            head_dim: HEAD_DIM,
            ff: FF,
            epsilon: 1e-5,
        },
        Weights {
            norm1: &norm1,
            q: Matrix::Sparse(&q),
            k: Matrix::Sparse(&k),
            v: Matrix::Sparse(&v),
            norm_q: &norm_q,
            norm_k: &norm_k,
            out: Matrix::Sparse(&out),
            norm2: &norm2,
            up: Matrix::Sparse(&up),
            down: Matrix::Sparse(&down),
        },
        &hidden,
        &rotation_refs,
        &mod_rows,
        &multiplicities,
    )
    .into_iter()
    .map(|x| x as f32)
    .collect();

    let mut backend = CudaUpload;
    let packed_qkv = [&q, &k, &v]
        .into_iter()
        .enumerate()
        .flat_map(|(i, m)| m.iter().map(move |&(r, c, x)| (i * QKV + r, c, x)));
    let b = Dtype::BF16;
    let mod_dtype = if recipe == Recipe::Fl2va {
        Dtype::F16
    } else {
        b
    };
    let weights = [
        vector(&mut backend, &norm1, b),
        matrix(&mut backend, 3 * QKV, WIDTH, packed_qkv, b),
        vector(&mut backend, &norm_q, b),
        vector(&mut backend, &norm_k, b),
        matrix(&mut backend, WIDTH, QKV, out.iter().copied(), b),
        vector(&mut backend, &norm2, b),
        matrix(&mut backend, 2 * FF, WIDTH, up.iter().copied(), b),
        matrix(&mut backend, WIDTH, FF, down.iter().copied(), b),
        matrix(
            &mut backend,
            AFFINE,
            dim,
            mod_weight.iter().copied(),
            mod_dtype,
        ),
        vector(&mut backend, &bias, mod_dtype),
    ];
    let hidden: Vec<_> = row_patterns
        .iter()
        .flat_map(|&p| &hidden[p * WIDTH..(p + 1) * WIDTH])
        .flat_map(|&x| bf16(x).to_le_bytes())
        .collect();
    let rope: Vec<_> = row_patterns
        .iter()
        .flat_map(|&p| &rotations[p])
        .flat_map(|&pair| pair)
        .flat_map(|x| bf16(x).to_le_bytes())
        .collect();
    let modulation: Vec<_> = match recipe {
        Recipe::Fl2va => coords
            .iter()
            .flat_map(|&x| (x as f32).to_le_bytes())
            .collect(),
        Recipe::Singularity => coords.iter().flat_map(|&x| bf16(x).to_le_bytes()).collect(),
    };
    let tags: Vec<_> = row_patterns.iter().map(|&p| tags[p]).collect();
    let expected: Vec<_> = row_patterns
        .iter()
        .flat_map(|&p| expected[p * WIDTH..(p + 1) * WIDTH].iter().copied())
        .collect();
    let input = Input {
        hidden: &hidden,
        modulation: &modulation,
        tags: &tags,
        rope: &rope,
        time: 0.0,
        levels: [0.0, 1.0],
    };
    let rows = input.check(recipe).unwrap();
    let device = DeviceSequence::new(&mut backend, recipe, &input, rows, unsafe {
        h3_workspace_bytes(rows as i32)
    })
    .unwrap();
    device.forward::<true>(&weights, 0).unwrap();
    let actual = device.readback(rows).unwrap();
    for (name, start) in [("whole block", 0), ("second slab", FIRST_SLAB * WIDTH)] {
        let delta = difference(&actual[start..], &expected[start..], None).unwrap();
        assert!(
            delta.passes_output(0.015, 0.9998),
            "{recipe:?} {name} disagrees with FP64 oracle: {delta:?}"
        );
    }
    eprintln!("{recipe:?} synthetic H3 block: {:.2?}", started.elapsed());
}

#[test]
#[ignore = "requires CUDA 13.0 and an exclusive DGX Spark"]
fn synthetic_block_matches_scalar_oracle() {
    for recipe in [Recipe::Fl2va, Recipe::Singularity] {
        synthetic(recipe);
    }
}

fn attention_sample(component: usize, rows: usize, row: usize, h: usize, d: usize) -> f32 {
    if row >= rows {
        // Padding is deliberately attractive to attention if it leaks in.
        return if component == 2 { -32.0 } else { 64.0 };
    }
    if d == 0 && component < 2 {
        return if component == 0 {
            1.0
        } else {
            // Raise the running max on every key tile and on the final key.
            ((row / 2048) * 2 + usize::from(row + 1 == rows) * 32) as f32
        };
    }
    let seed = (row as u32)
        .wrapping_mul(2654435761)
        .wrapping_add(((h * HEAD_DIM + d) as u32).wrapping_mul(2246822519))
        ^ ((component as u32 + 1).wrapping_mul(3266489917));
    let signal = (seed.rotate_left(13) % 31) as f32 / 32.0 - 0.5;
    if component == 2 {
        signal + 0.25
    } else {
        signal
    }
}

fn attention_operand(
    backend: &mut CudaUpload,
    rows: usize,
    component: usize,
    fp32: bool,
    sample: impl Fn(usize, usize, usize, usize, usize) -> f32,
) -> CudaWeight {
    let padded = rows.div_ceil(64) * 64;
    let mut bytes = Vec::with_capacity(padded * QKV * if fp32 { 4 } else { 2 });
    for h in 0..HEADS {
        for row in 0..padded {
            for d in 0..HEAD_DIM {
                let x = sample(component, rows, row, h, d);
                if fp32 {
                    bytes.extend_from_slice(&x.to_le_bytes());
                } else {
                    bytes.extend_from_slice(&bf16(f64::from(x)).to_le_bytes());
                }
            }
        }
    }
    upload(backend, &bytes).unwrap()
}

type FusedLaunch =
    unsafe extern "C" fn(i32, *const c_void, *const c_void, *const c_void, *mut c_void) -> i32;

extern "C" {
    fn h3_attention_omit_last_key(
        rows: i32,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
    ) -> i32;
    fn h3_attention_omit_last_query_tile(
        rows: i32,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
    ) -> i32;
    fn h3_attention_before_bf16_store(
        rows: i32,
        zero: *const c_void,
        v: *const c_void,
        out: *mut c_void,
    ) -> i32;
}

#[derive(Clone, Copy, Debug)]
enum AttentionCheck {
    Reference(AttentionKind),
    Fused,
    OmitLastKey,
    OmitLastQueryTile,
}

fn run_attention(
    rows: usize,
    path: AttentionCheck,
    sample: impl Fn(usize, usize, usize, usize, usize) -> f32 + Copy,
) -> CudaWeight {
    let mut backend = CudaUpload;
    // The test operands are BF16-exact before they reach either GEMM.
    let witness = matches!(path, AttentionCheck::Reference(AttentionKind::DenseWitness));
    let q = attention_operand(&mut backend, rows, 0, witness, sample);
    let k = attention_operand(&mut backend, rows, 1, witness, sample);
    let v = attention_operand(
        &mut backend,
        rows,
        2,
        matches!(path, AttentionCheck::Reference(AttentionKind::Fp32Values)),
        sample,
    );
    let output_bytes = rows * QKV * 2;
    const GUARD_BYTES: usize = QKV * 2;
    const GUARD_PATTERN: u8 = 0xa5;
    let out = backend.allocate(output_bytes + GUARD_BYTES).unwrap();
    let guard_ptr = unsafe { out.as_device_ptr().cast::<u8>().add(output_bytes).cast() };
    check(
        unsafe {
            fuego_kernels::spark_cuda_memset(guard_ptr, i32::from(GUARD_PATTERN), GUARD_BYTES)
        },
        "H3 attention witness guard fill",
    )
    .unwrap();
    // Require every output row and head to be written even if the device
    // allocation contains values from a previous successful run.
    check(
        unsafe { fuego_kernels::spark_cuda_memset(out.as_device_ptr(), 0xff, output_bytes) },
        "H3 attention witness NaN fill",
    )
    .unwrap();
    let inputs = [q.as_device_ptr(), k.as_device_ptr(), v.as_device_ptr()];
    match path {
        AttentionCheck::Reference(kind) => {
            let plan = AttentionPlan::new(rows, kind).unwrap();
            let work = backend
                .allocate(unsafe { h3_attention_workspace_bytes(plan.0) })
                .unwrap();
            check(
                unsafe {
                    h3_attention(
                        plan.0,
                        inputs[0],
                        inputs[1],
                        inputs[2],
                        out.as_device_ptr(),
                        work.as_device_ptr(),
                    )
                },
                "H3 attention witness forward",
            )
            .unwrap();
            check(unsafe { spark_cuda_sync() }, "H3 attention witness sync").unwrap();
        }
        path => {
            let launch: FusedLaunch = match path {
                AttentionCheck::Fused => h3_fused_attention,
                AttentionCheck::OmitLastKey => h3_attention_omit_last_key,
                AttentionCheck::OmitLastQueryTile => h3_attention_omit_last_query_tile,
                AttentionCheck::Reference(_) => unreachable!(),
            };
            let [q, k, v] = inputs;
            check(
                unsafe { launch(rows as i32, q, k, v, out.as_device_ptr()) },
                "H3 fused attention witness forward",
            )
            .unwrap();
            check(
                unsafe { spark_cuda_sync() },
                "H3 fused attention witness sync",
            )
            .unwrap();
        }
    }
    let mut guard = [0; GUARD_BYTES];
    copy_attention(&out, output_bytes, &mut guard);
    assert!(
        guard.iter().all(|&byte| byte == GUARD_PATTERN),
        "{rows} rows, {path:?}: attention wrote past its output"
    );
    out
}

fn copy_attention(out: &CudaWeight, byte_offset: usize, raw: &mut [u8]) {
    check(
        unsafe {
            spark_cuda_memcpy_d2h(
                raw.as_mut_ptr().cast(),
                out.as_device_ptr().cast::<u8>().add(byte_offset).cast(),
                raw.len(),
            )
        },
        "H3 attention witness download",
    )
    .unwrap();
}

fn read_attention(out: &CudaWeight, offset: usize, count: usize) -> Vec<f32> {
    let mut raw = vec![0; count * 2];
    copy_attention(out, offset * 2, &mut raw);
    bf16_values(&raw).collect()
}

#[test]
#[ignore = "requires CUDA 13.0 and an exclusive DGX Spark"]
fn attention_matches_dense_at_boundaries() {
    for rows in [
        1, 63, 64, 65, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096,
    ] {
        let dense = run_attention(
            rows,
            AttentionCheck::Reference(AttentionKind::DenseWitness),
            attention_sample,
        );
        let expected = read_attention(&dense, 0, rows * QKV);
        drop(dense);
        for (kind, relative_limit) in attention_products() {
            let actual = run_attention(rows, kind, attention_sample);
            let actual = read_attention(&actual, 0, rows * QKV);
            let delta = difference(&actual, &expected, None).unwrap();
            assert!(
                delta.passes_output(relative_limit, 0.99998),
                "{rows} rows, {kind:?}: attention disagrees with dense FP32 scores: {delta:?}"
            );
        }
        eprintln!("{rows} rows: all attention products vs dense attention PASS");
    }
    assert!(AttentionPlan::new(4097, AttentionKind::DenseWitness).is_err());
    check_attention_queries(4097);
}

const BF16_PROBE_LIMIT: f64 = 0.008;

fn bf16_products() -> impl Iterator<Item = (AttentionCheck, f64)> {
    [
        (
            AttentionCheck::Reference(AttentionKind::Bf16Values),
            BF16_PROBE_LIMIT,
        ),
        (AttentionCheck::Fused, BF16_PROBE_LIMIT),
    ]
    .into_iter()
}

fn attention_products() -> impl Iterator<Item = (AttentionCheck, f64)> {
    std::iter::once((AttentionCheck::Reference(AttentionKind::Fp32Values), 0.004))
        .chain(bf16_products())
}

#[derive(Debug)]
struct ProbeMismatch {
    location: (usize, usize, usize),
    actual: f32,
    expected: f64,
    relative_error: f64,
}

struct QueryProbe {
    rows: usize,
    oracles: [Option<[f64; HEAD_DIM]>; attention_probe::QUERY_MARKERS],
    slab: Vec<u8>,
}

impl QueryProbe {
    const READ_ROWS: usize = 32;

    fn new(rows: usize) -> Self {
        let mut oracles = [None; attention_probe::QUERY_MARKERS];
        for query in 0..rows {
            oracles[attention_probe::query_marker(rows, query)].get_or_insert_with(|| {
                attention_probe::oracle(rows, query, 0, (0..rows).map(|key| (key, key)))
            });
        }
        Self {
            rows,
            oracles,
            slab: vec![0; Self::READ_ROWS.min(rows) * QKV * 2],
        }
    }

    fn observe(
        &mut self,
        kind: AttentionCheck,
        limit: f64,
    ) -> Result<[[f64; 4]; 4], ProbeMismatch> {
        let rows = self.rows;
        let out = run_attention(rows, kind, attention_probe::operand);
        let mut groups = [[0.0_f64; 4]; 4];
        for start in (0..rows).step_by(Self::READ_ROWS) {
            let count = Self::READ_ROWS.min(rows - start);
            let raw = &mut self.slab[..count * QKV * 2];
            copy_attention(&out, start * QKV * 2, raw);
            for (local, row) in raw.chunks_exact(QKV * 2).enumerate() {
                let query = start + local;
                let oracle = self.oracles[attention_probe::query_marker(rows, query)]
                    .as_ref()
                    .unwrap();
                for (head, values) in row.chunks_exact(HEAD_DIM * 2).enumerate() {
                    let max = &mut groups[query * 4 / rows][head * 4 / HEADS];
                    for (d, (actual, &reference)) in bf16_values(values).zip(oracle).enumerate() {
                        let reference = attention_probe::for_head(reference, head, d);
                        let err = attention_probe::relative_error(actual, reference);
                        if !err.is_finite() || err > limit {
                            return Err(ProbeMismatch {
                                location: (query, head, d),
                                actual,
                                expected: reference,
                                relative_error: err,
                            });
                        }
                        *max = max.max(err);
                    }
                }
            }
        }
        Ok(groups)
    }
}

fn check_attention_queries(rows: usize) {
    let mut probe = QueryProbe::new(rows);
    for (kind, limit) in attention_products() {
        let groups = probe.observe(kind, limit).unwrap_or_else(|err| {
            panic!("{rows} rows, {kind:?} violates the FP64 limit {limit}: {err:?}")
        });
        let max_error = groups.iter().flatten().copied().fold(0.0_f64, f64::max);
        if matches!(kind, AttentionCheck::Fused) {
            for (q, heads) in groups.into_iter().enumerate() {
                for (h, error) in heads.into_iter().enumerate() {
                    eprintln!(
                        "{rows} rows, {kind:?} vs FP64: row_quarter={q} head_group={h} max component relative error {error:.6}"
                    );
                }
            }
        }
        eprintln!(
            "{rows} rows, all queries and {HEADS} heads, {kind:?} vs FP64: \
             max component relative error {max_error:.6}"
        );
    }
}

#[test]
#[ignore = "requires CUDA 13.0 and an exclusive DGX Spark"]
fn attention_probe_rejects_missing_last_key_in_fused_kernel() {
    let mut probe = QueryProbe::new(4097);
    let error = probe
        .observe(AttentionCheck::OmitLastKey, BF16_PROBE_LIMIT)
        .expect_err("the FP64 probe accepted a fused kernel that dropped the last real key");
    // Component 2 of the first row and head carries the last real key's marker.
    assert_eq!(error.location, (0, 0, 2), "{error:?}");
    assert!(
        error.actual.is_finite()
            && error.expected.is_finite()
            && error.expected > 0.0
            && error.relative_error.is_finite()
            && error.relative_error > BF16_PROBE_LIMIT,
        "{error:?}"
    );
    eprintln!("planted last-key fault rejected: {error:?}");
}

#[test]
#[ignore = "requires CUDA 13.0 and an exclusive DGX Spark"]
fn attention_probe_rejects_unwritten_last_query_tile() {
    let mut probe = QueryProbe::new(4097);
    let error = probe
        .observe(AttentionCheck::OmitLastQueryTile, BF16_PROBE_LIMIT)
        .expect_err("the FP64 probe accepted a fused kernel that left a query tile unwritten");
    assert_eq!(error.location, (4096, 0, 0), "{error:?}");
    assert!(error.actual.is_nan(), "{error:?}");
    eprintln!("planted last-query-tile fault rejected: {error:?}");
}

#[test]
#[ignore = "requires CUDA 13.0 and an exclusive DGX Spark"]
fn attention_matches_all_key_queries_at_full_length() {
    check_attention_queries(MAX_ROWS);
}

#[test]
#[ignore = "requires CUDA 13.0 and an exclusive DGX Spark"]
fn attention_preserves_small_value_products() {
    const ROWS: usize = 42_837;
    const ROW_BYTES: usize = QKV * size_of::<f32>();
    const READ_ROWS: usize = 32;
    // Q=K=0: the FP64 uniform average of 1 and 2,677 terms of 0.75 * 2^-23.
    const EXPECTED: f64 = 2.334_989_243_997_235e-5;
    let mut backend = CudaUpload;
    let padded = ROWS.next_multiple_of(64);
    let input_bytes = padded * QKV * size_of::<u16>();
    let zero = backend.allocate(input_bytes).unwrap();
    let v = attention_operand(&mut backend, ROWS, 2, false, |_, rows, row, _, _| {
        if row == 0 {
            1.0
        } else if row < rows && row % 16 == 0 {
            f32::from_bits(0x33c0_0000)
        } else {
            0.0
        }
    });
    let out = backend.allocate(ROWS * ROW_BYTES).unwrap();
    check(
        unsafe { fuego_kernels::spark_cuda_memset(zero.as_device_ptr(), 0, input_bytes) },
        "H3 small-value witness zero Q/K",
    )
    .unwrap();
    check(
        unsafe { fuego_kernels::spark_cuda_memset(out.as_device_ptr(), 0xff, ROWS * ROW_BYTES) },
        "H3 small-value witness NaN fill",
    )
    .unwrap();
    check(
        unsafe {
            h3_attention_before_bf16_store(
                ROWS as i32,
                zero.as_device_ptr(),
                v.as_device_ptr(),
                out.as_device_ptr(),
            )
        },
        "H3 small-value witness forward",
    )
    .unwrap();
    check(unsafe { spark_cuda_sync() }, "H3 small-value witness sync").unwrap();

    let mut slab = vec![0; READ_ROWS * ROW_BYTES];
    let mut max_gain_error = 0.0_f64;
    for start in (0..ROWS).step_by(READ_ROWS) {
        let bytes = &mut slab[..(ROWS - start).min(READ_ROWS) * ROW_BYTES];
        copy_attention(&out, start * ROW_BYTES, bytes);
        for (i, bits) in bytes.chunks_exact(4).enumerate() {
            let actual = f32::from_le_bytes(bits.try_into().unwrap());
            let gain_error = (f64::from(actual) / EXPECTED - 1.0).abs();
            assert!(
                gain_error <= 2e-6,
                "row {}, head {}, component {}: {actual:e}, expected {EXPECTED:e}, gain error {gain_error:e}",
                start + i / QKV, i % QKV / HEAD_DIM, i % HEAD_DIM,
            );
            max_gain_error = max_gain_error.max(gain_error);
        }
    }
    eprintln!("{ROWS} rows: max pre-BF16 attention gain error {max_gain_error:e}");
}

#[test]
#[ignore = "requires CUDA 13.0 and an exclusive DGX Spark"]
fn attention_bf16_value_product_normalizes_its_rounded_probabilities() {
    let rows = 2049;
    for (path, _) in bf16_products() {
        let out = run_attention(rows, path, |part, _, row, _, d| {
            match (part, d, row) {
                (2, _, _) | (0, 0, _) => 1.0,
                // exp(-12.375/sqrt(128)) rounds downward enough that a
                // denominator using unrounded numerators rounds below one.
                (1, 0, 1..=2047) => -12.375,
                _ => 0.0,
            }
        });
        for (query, head) in [(0, 0), (1024, 42), (rows - 1, HEADS - 1)] {
            let value = read_attention(&out, query * QKV + head * HEAD_DIM, HEAD_DIM);
            assert!(
                value.iter().all(|&x| x == 1.0),
                "{path:?}: constant V changed at query {query}, head {head}"
            );
        }
    }
}
