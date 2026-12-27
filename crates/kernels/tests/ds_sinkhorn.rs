use fuego_kernels::{
    fuego_launch_ds_mhc_mix_sinkhorn, fuego_launch_ds_mhc_mix_sinkhorn_bf16,
    fuego_launch_ds_mhc_post_combine_and_pre_norm_l2tiled, spark_cuda_stream_sync, DeviceBuf,
};
use std::ptr::null_mut;

const TOKENS: usize = 64;
const HIDDEN: usize = 128;
const HC_DIM: usize = 4 * HIDDEN;
const HC_EPS: f32 = 1e-3;
const SCALE: [f32; 3] = [1.0, 0.5, 1.0];
const BASE: [f32; 24] = [
    -1.0, 0.0, 0.5, 1.0, 0.0, -0.5, 0.0, 1.0, 0.0, 0.5, -0.25, 0.0,
    0.5, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, -0.5, 0.0, 0.0, 0.0, -1.0,
];
const DOTS: [f32; 24] = [
    -120.0, -24.0, -3.0, 1.0, -7.0, 8.0, -3.0, 2.0,
    1024.0, 1020.0, -1024.0, -1024.0, 1000.0, 996.0, -1000.0, -992.0,
    -1024.0, -1032.0, -1040.0, -1056.0, 128.0, 0.5, -128.0, 1.0,
];

fn upload<const N: usize>(values: impl IntoIterator<Item = [u8; N]>) -> DeviceBuf {
    let data: Vec<u8> = values.into_iter().flatten().collect();
    let buffer = DeviceBuf::alloc(data.len());
    buffer.copy_from_slice(&data);
    buffer
}

fn bf16_bits(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

fn read_f32(buffer: &DeviceBuf) -> Vec<f32> {
    let mut bytes = vec![0; buffer.bytes];
    buffer.copy_to_slice(&mut bytes);
    bytes
        .chunks_exact(4)
        .map(|value| f32::from_ne_bytes(value.try_into().unwrap()))
        .collect()
}

fn reference(sign: f64, iterations: i32) -> [f64; 24] {
    let eps = f64::from(HC_EPS);
    let logits: [f64; 24] = std::array::from_fn(|i| {
        f64::from(DOTS[i]) * sign * f64::from(SCALE[(i / 4).min(2)]) + f64::from(BASE[i])
    });
    let mut out = [0.0; 24];
    for i in 0..4 {
        out[i] = 1.0 / (1.0 + (-logits[i]).exp()) + eps;
        out[i + 4] = 2.0 / (1.0 + (-logits[i + 4]).exp());
    }
    let matrix = &mut out[8..];
    for (row, logits) in matrix.chunks_exact_mut(4).zip(logits[8..].chunks_exact(4)) {
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for (x, v) in row.iter_mut().zip(logits) {
            *x = (*v - max).exp();
        }
        let sum: f64 = row.iter().sum();
        for x in row {
            *x = *x / sum + eps;
        }
    }
    for it in 0..iterations {
        if it > 0 {
            for row in matrix.chunks_exact_mut(4) {
                let sum = row.iter().sum::<f64>() + eps;
                for x in row {
                    *x /= sum;
                }
            }
        }
        for col in 0..4 {
            let sum = matrix[col..].iter().step_by(4).sum::<f64>() + eps;
            for x in matrix[col..].iter_mut().step_by(4) {
                *x /= sum;
            }
        }
    }
    out
}

#[test]
#[ignore = "requires a DGX Spark"]
fn sinkhorn_finish_paths_match_for_identical_dots_and_extreme_logits() {
    // One exactly representable BF16 weight per dot and unit-magnitude inputs:
    // GEMV, split-K and tensor core accumulation all get identical dots and RMS.
    let mut weights = vec![0.0; 24 * HC_DIM];
    for (row, dot) in DOTS.into_iter().enumerate() {
        weights[row * HC_DIM + (row * 19) % HC_DIM] = dot;
    }
    let weights_f32 = upload(weights.iter().map(|x| x.to_ne_bytes()));
    let weights_bf16 = upload(weights.into_iter().map(|x| bf16_bits(x).to_ne_bytes()));
    let residual = upload((0..TOKENS * HC_DIM).map(|i| {
        bf16_bits(if i / HC_DIM % 2 == 0 { 1.0 } else { -1.0 }).to_ne_bytes()
    }));
    let scale = upload(SCALE.map(f32::to_ne_bytes));
    let base = upload(BASE.map(f32::to_ne_bytes));
    let sub = DeviceBuf::alloc_zeroed(TOKENS * HIDDEN * 2);
    let post = DeviceBuf::alloc_zeroed(TOKENS * 4 * 4);
    let comb = upload((0..TOKENS * 16).map(|i| {
        let v = if (i % 16) % 5 == 0 { 1.0f32 } else { 0.0 };
        v.to_ne_bytes()
    }));
    let next_pre = upload(
        [[1.0f32, 0.0, 0.0, 0.0]; TOKENS]
            .into_iter()
            .flatten()
            .map(f32::to_ne_bytes),
    );
    let norm = upload([bf16_bits(1.0).to_ne_bytes(); HIDDEN]);
    let residual_out = DeviceBuf::alloc(TOKENS * HC_DIM * 2);
    let norm_out = DeviceBuf::alloc(TOKENS * HIDDEN * 2);
    let output = || [4, 4, 16].map(|width| DeviceBuf::alloc(TOKENS * width * 4));
    let ordinary = output();
    let tiled = output();
    let split_k = [4, 4, 16].map(|width| DeviceBuf::alloc(2 * width * 4));

    for iterations in [1, 5, 20] {
        unsafe {
            fuego_launch_ds_mhc_mix_sinkhorn(
                residual.ptr, weights_f32.ptr.cast(), scale.ptr.cast(), base.ptr.cast(),
                ordinary[0].ptr.cast(), ordinary[1].ptr.cast(), ordinary[2].ptr.cast(),
                TOKENS as i32, HC_DIM as i32, iterations, 0.0, HC_EPS, null_mut(),
            );
            fuego_launch_ds_mhc_mix_sinkhorn_bf16(
                residual.ptr, weights_bf16.ptr, scale.ptr.cast(), base.ptr.cast(),
                split_k[0].ptr.cast(), split_k[1].ptr.cast(), split_k[2].ptr.cast(),
                2, HC_DIM as i32, iterations, 0.0, HC_EPS, null_mut(),
            );
            fuego_launch_ds_mhc_post_combine_and_pre_norm_l2tiled(
                sub.ptr, residual.ptr, post.ptr.cast(), comb.ptr.cast(),
                weights_bf16.ptr, scale.ptr.cast(), base.ptr.cast(), next_pre.ptr.cast(),
                norm.ptr, residual_out.ptr, tiled[0].ptr.cast(), tiled[1].ptr.cast(),
                tiled[2].ptr.cast(), norm_out.ptr, TOKENS as i32, HIDDEN as i32, iterations,
                0.0, HC_EPS, null_mut(),
            );
            assert_eq!(spark_cuda_stream_sync(null_mut()), 0);
        }
        let ordinary_values = ordinary.each_ref().map(read_f32);
        let tiled_values = tiled.each_ref().map(read_f32);
        let split_values = split_k.each_ref().map(read_f32);
        let references = [reference(1.0, iterations), reference(-1.0, iterations)];
        assert_eq!(tiled_values[0][0].to_bits(), HC_EPS.to_bits(), "closed pre-gate epsilon");
        for (group, (offset, width)) in [(0, 4), (4, 4), (8, 16)].into_iter().enumerate() {
            for t in 0..TOKENS {
                for j in 0..width {
                    let i = t * width + j;
                    let got = tiled_values[group][i];
                    let want = references[t % 2][offset + j];
                    let location = || format!("iters={iterations}, token={t}, output={}", offset + j);
                    assert!((f64::from(got) - want).abs() < 3e-6, "{}: {got} vs {want}", location());
                    assert_eq!(got.to_bits(), ordinary_values[group][i].to_bits(), "{}", location());
                    if t < 2 {
                        assert_eq!(got.to_bits(), split_values[group][i].to_bits(), "{}", location());
                    }
                }
            }
        }
    }
}
