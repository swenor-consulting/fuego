use super::*;
use crate::block::{reference, silu, Geometry, Matrix, Weights};
use crate::bundle::{AFFINE, FF, HEADS, HEAD_DIM, QKV};
use std::time::Instant;

const FIRST_SLAB: usize = 512;
const ROWS: usize = FIRST_SLAB + 17;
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
    let device = DeviceBlock::new(&mut backend, &weights, recipe, &input, rows, unsafe {
        h3_workspace_bytes(rows as i32)
    })
    .unwrap();
    device.forward().unwrap();
    let actual = device.readback().unwrap();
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
) -> CudaWeight {
    let padded = rows.div_ceil(64) * 64;
    let mut bytes = Vec::with_capacity(padded * QKV * if fp32 { 4 } else { 2 });
    for h in 0..HEADS {
        for row in 0..padded {
            for d in 0..HEAD_DIM {
                let x = attention_sample(component, rows, row, h, d);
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

fn run_attention(rows: usize, witness: bool) -> CudaWeight {
    let plan = AttentionPlan::new(rows, witness).unwrap();
    let mut backend = CudaUpload;
    // The test operands are BF16-exact before they reach either GEMM. Only
    // implementation/layout, not Q/K rounding, differs between these arms.
    let q = attention_operand(&mut backend, rows, 0, witness);
    let k = attention_operand(&mut backend, rows, 1, witness);
    let v = attention_operand(&mut backend, rows, 2, !witness);
    let out = backend.allocate(rows * QKV * 2).unwrap();
    let work = backend
        .allocate(unsafe { h3_attention_workspace_bytes(plan.0) })
        .unwrap();
    check(
        unsafe {
            h3_attention(
                plan.0,
                q.as_device_ptr(),
                k.as_device_ptr(),
                v.as_device_ptr(),
                out.as_device_ptr(),
                work.as_device_ptr(),
            )
        },
        "H3 attention witness forward",
    )
    .unwrap();
    check(unsafe { spark_cuda_sync() }, "H3 attention witness sync").unwrap();
    out
}

fn read_attention(out: &CudaWeight, offset: usize, count: usize) -> Vec<f32> {
    let mut raw = vec![0; count * 2];
    check(
        unsafe {
            spark_cuda_memcpy_d2h(
                raw.as_mut_ptr().cast(),
                out.as_device_ptr().cast::<u8>().add(offset * 2).cast(),
                raw.len(),
            )
        },
        "H3 attention witness download",
    )
    .unwrap();
    bf16_values(&raw).collect()
}

#[test]
#[ignore = "requires CUDA 13.0 and an exclusive DGX Spark"]
fn tiled_attention_matches_dense_at_boundaries() {
    for rows in [
        1, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096,
    ] {
        let expected = read_attention(&run_attention(rows, true), 0, rows * QKV);
        let actual = read_attention(&run_attention(rows, false), 0, rows * QKV);
        let delta = difference(&actual, &expected, None).unwrap();
        assert!(
            delta.passes_output(0.004, 0.99999),
            "{rows} rows: tiled attention disagrees with dense FP32 scores: {delta:?}"
        );
        eprintln!("{rows} rows: tiled vs dense attention PASS");
    }
    assert!(AttentionPlan::new(4097, true).is_err());
    let rows = 4097;
    let tiled = run_attention(rows, false);
    check_attention_queries(&tiled, rows);
    eprintln!("{rows} rows: tiled vs selected all-key queries PASS");
}

fn check_attention_queries(actual: &CudaWeight, rows: usize) {
    for (query, head) in [(0, 0), (1023, 41), (1024, 42), (rows - 1, HEADS - 1)] {
        let q = std::array::from_fn::<_, HEAD_DIM, _>(|d| {
            f64::from(attention_sample(0, rows, query, head, d))
        });
        let scores: Vec<f64> = (0..rows)
            .map(|r| {
                q.iter()
                    .enumerate()
                    .map(|(d, x)| x * f64::from(attention_sample(1, rows, r, head, d)))
                    .sum::<f64>()
                    / (HEAD_DIM as f64).sqrt()
            })
            .collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sums = [0.0; HEAD_DIM];
        let mut total = 0.0;
        for (r, score) in scores.into_iter().enumerate() {
            let weight = (score - max).exp();
            total += weight;
            for (d, sum) in sums.iter_mut().enumerate() {
                *sum += weight * f64::from(attention_sample(2, rows, r, head, d));
            }
        }
        let expected = sums.map(|x| (x / total) as f32);
        let candidate = read_attention(actual, query * QKV + head * HEAD_DIM, HEAD_DIM);
        let delta = difference(&candidate, &expected, None).unwrap();
        assert!(
            delta.passes_output(0.004, 0.99999),
            "{rows} rows, query {query}, head {head}: disagrees with all-key scalar oracle: {delta:?}"
        );
    }
}

#[test]
#[ignore = "requires CUDA 13.0 and an exclusive DGX Spark"]
fn tiled_attention_matches_all_key_queries_at_full_length() {
    let tiled = run_attention(MAX_ROWS, false);
    check_attention_queries(&tiled, MAX_ROWS);
    eprintln!("{MAX_ROWS} rows: tiled vs selected all-key queries PASS");
}
