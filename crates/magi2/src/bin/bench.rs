//! Blackwell SM121a MAGI-2 Kernel Parity & Performance Benchmark Suite.
//! Checks selected kernel outputs against references and benchmarks GB10 throughput
//! at 4-Spark Ulysses + EP4 shapes.

use fuego_magi2::{
    bf16_to_f32, convrot256_ref_f64,
    config::AttentionTier,
    cuda_ffi::*,
    f32_to_bf16, mhc_sinkhorn20_ref_f64, w4_dot_ref,
};
use std::ptr;

fn check(rc: i32, name: &str) {
    assert_eq!(rc, 0, "{name} failed rc={rc}");
}

fn time_gpu<F: FnMut()>(warmups: usize, iters: usize, mut f: F) -> f32 {
    for _ in 0..warmups {
        f();
    }
    check(unsafe { cudaDeviceSynchronize() }, "sync");
    let (mut e0, mut e1) = (ptr::null_mut(), ptr::null_mut());
    check(unsafe { cudaEventCreate(&mut e0) }, "e0");
    check(unsafe { cudaEventCreate(&mut e1) }, "e1");
    check(unsafe { cudaEventRecord(e0, ptr::null_mut()) }, "rec0");
    for _ in 0..iters {
        f();
    }
    check(unsafe { cudaEventRecord(e1, ptr::null_mut()) }, "rec1");
    check(unsafe { cudaEventSynchronize(e1) }, "sync1");
    let mut ms = 0.0f32;
    check(unsafe { cudaEventElapsedTime(&mut ms, e0, e1) }, "elapsed");
    unsafe {
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    let mean_ms = ms / (iters as f32);
    assert!(mean_ms.is_finite(), "nonfinite CUDA timing: {mean_ms}");
    mean_ms
}

fn alloc_filled_bytes(bytes: usize, value: u8) -> DevBuf {
    let buf = DevBuf::alloc(bytes).unwrap();
    check(unsafe { cudaMemset(buf.ptr, i32::from(value), buf.bytes) }, "bench input fill");
    buf
}

// Seed the existing allocation and replicate in place from disjoint, initialized ranges.
fn repeat_device_pattern(buf: &DevBuf, pattern: &[u8]) {
    let mut filled = buf.bytes.min(pattern.len());
    buf.upload(&pattern[..filled]).unwrap();
    while filled < buf.bytes {
        let bytes = filled.min(buf.bytes - filled);
        buf.copy_from(filled, buf, 0, bytes).unwrap();
        filled += bytes;
    }
}

fn bench_activations(elements: usize) -> DevBuf {
    let buf = DevBuf::alloc(elements * 2).unwrap();
    // An odd period shifts the pattern between rows at the benchmark widths.
    let pattern: [u16; 101] = std::array::from_fn(|i| {
        f32_to_bf16((((i * 17) % 101) as f32 - 50.0) * 0.02)
    });
    repeat_device_pattern(&buf, bytemuck_u16(&pattern));
    buf
}

fn bench_int4_weights(channels: usize, k: usize) -> (DevBuf, DevBuf) {
    // Two signed INT4 values per byte: +3 in the low nibble, -2 in the high nibble.
    let weights = alloc_filled_bytes(channels * (k / 2), 0xe3);
    let scales = DevBuf::alloc(channels * 4).unwrap();
    let pattern: [f32; 19] = std::array::from_fn(|i| 0.01 + i as f32 * 0.003);
    repeat_device_pattern(&scales, bytemuck_f32(&pattern));
    (weights, scales)
}

fn test_convrot256() {
    let rows = 64usize;
    let cols = 6144usize;
    let n = rows * cols;
    let mut h_in = vec![0u16; n];
    for i in 0..n {
        h_in[i] = f32_to_bf16(((i as f32) * 0.0173).sin() * 1.5);
    }
    let d_in = DevBuf::alloc(n * 2).unwrap();
    let d_out = DevBuf::alloc(n * 2).unwrap();
    d_in.upload(bytemuck_u16(&h_in)).unwrap();

    check(
        unsafe { magi2_convrot256_bf16(d_in.ptr, d_out.ptr, rows as i32, cols as i32, ptr::null_mut()) },
        "convrot256",
    );
    check(unsafe { cudaDeviceSynchronize() }, "sync");
    let mut h_out = vec![0u16; n];
    d_out.download(bytemuck_u16_mut(&mut h_out)).unwrap();

    let mut max_err = 0.0f64;
    for g in 0..16 {
        let mut x = [0.0f64; 256];
        for i in 0..256 {
            x[i] = bf16_to_f32(h_in[g * 256 + i]) as f64;
        }
        let y_ref = convrot256_ref_f64(&x);
        for i in 0..256 {
            let got = bf16_to_f32(h_out[g * 256 + i]) as f64;
            let expected = y_ref[i];
            assert!(got.is_finite() && expected.is_finite(), "nonfinite ConvRot-256 comparison at group {g}, element {i}");
            let err = (got - expected).abs();
            assert!(err.is_finite(), "nonfinite ConvRot-256 error at group {g}, element {i}");
            max_err = max_err.max(err);
        }
    }
    assert!(max_err < 0.02, "ConvRot-256 parity failed: max_err={max_err}");

    // Benchmark on exact 4-Spark Ulysses slice: [13437, 6144]
    let b_rows = 13437usize;
    let b_in = bench_activations(b_rows * cols);
    let b_out = DevBuf::alloc(b_rows * cols * 2).unwrap();
    let ms = time_gpu(5, 20, || {
        check(
            unsafe { magi2_convrot256_bf16(b_in.ptr, b_out.ptr, b_rows as i32, cols as i32, ptr::null_mut()) },
            "convrot256 bench",
        );
    });
    let bw = (2.0 * (b_rows * cols * 2) as f64) / (ms as f64 * 1e6);
    assert!(bw.is_finite(), "nonfinite ConvRot-256 bandwidth: {bw}");
    println!("[PASS] ConvRot-256 Radix-4: max_err={max_err:.5} | [13437x6144] = {ms:.3} ms ({bw:.1} GB/s)");
}

fn test_mhc_sinkhorn() {
    let rows = 13437usize;
    let mut h_in = vec![0.0f32; rows * 24];
    let mut bias = vec![0.0f32; 24];
    for j in 0..24 {
        bias[j] = ((j as f32) * 0.11).cos() * 0.25;
    }
    for i in 0..h_in.len() {
        h_in[i] = ((i as f32) * 0.031).sin() * 1.2;
    }
    let d_in = DevBuf::alloc(h_in.len() * 4).unwrap();
    let d_bias = DevBuf::alloc(24 * 4).unwrap();
    let d_pre = DevBuf::alloc(rows * 4 * 2).unwrap();
    let d_post = DevBuf::alloc(rows * 4 * 2).unwrap();
    let d_res = DevBuf::alloc(rows * 16 * 2).unwrap();
    d_in.upload(bytemuck_f32(&h_in)).unwrap();
    d_bias.upload(bytemuck_f32(&bias)).unwrap();

    let ms = time_gpu(5, 50, || {
        check(
            unsafe {
                magi2_mhc_sinkhorn20(
                    d_in.ptr.cast(),
                    d_bias.ptr.cast(),
                    d_pre.ptr,
                    d_post.ptr,
                    d_res.ptr,
                    rows as i32,
                    ptr::null_mut(),
                )
            },
            "sinkhorn20",
        );
    });
    let mut h_res = vec![0u16; rows * 16];
    d_res.download(bytemuck_u16_mut(&mut h_res)).unwrap();

    let mut max_err = 0.0f64;
    for r in 0..64 {
        let mut logits = [0.0f64; 16];
        for j in 0..16 {
            logits[j] = (h_in[r * 24 + 8 + j] + bias[8 + j]) as f64;
        }
        let ref_m = mhc_sinkhorn20_ref_f64(&logits);
        for j in 0..16 {
            let got = bf16_to_f32(h_res[r * 16 + j]) as f64;
            let expected = ref_m[j];
            assert!(got.is_finite() && expected.is_finite(), "nonfinite Sinkhorn20 comparison at row {r}, element {j}");
            let err = (got - expected).abs();
            assert!(err.is_finite(), "nonfinite Sinkhorn20 error at row {r}, element {j}");
            max_err = max_err.max(err);
        }
    }
    assert!(max_err < 0.005, "Sinkhorn20 parity failed: max_err={max_err}");
    println!("[PASS] mHC Sinkhorn-20 (16 regs): max_err={max_err:.6} | [13437 rows] = {ms:.3} ms");
}

fn test_w4a16_gemm() {
    // 1. Exact parity test on M=197, N=384, K=512 (exercises edge tiles & exact accumulation!)
    let (m, n, k) = (197usize, 384usize, 512usize);
    let mut h_x = vec![0u16; m * k];
    let mut h_w = vec![0i8; n * (k / 2)];
    let mut h_s = vec![0.0f32; n];
    for i in 0..h_x.len() {
        h_x[i] = f32_to_bf16((((i * 17) % 101) as f32 - 50.0) * 0.02);
    }
    for i in 0..h_w.len() {
        let lo = (((i * 7 + 3) % 15) as i32) - 7; // [-7..7]
        let hi = (((i * 13 + 5) % 15) as i32) - 7;
        h_w[i] = ((lo & 0xF) | ((hi & 0xF) << 4)) as i8;
    }
    for i in 0..n {
        h_s[i] = 0.01 + ((i % 19) as f32) * 0.003;
    }

    let d_x = DevBuf::alloc(m * k * 2).unwrap();
    let d_w = DevBuf::alloc(n * (k / 2)).unwrap();
    let d_s = DevBuf::alloc(n * 4).unwrap();
    let d_y = DevBuf::alloc(m * n * 2).unwrap();
    d_x.upload(bytemuck_u16(&h_x)).unwrap();
    d_w.upload(unsafe { std::slice::from_raw_parts(h_w.as_ptr().cast(), h_w.len()) }).unwrap();
    d_s.upload(bytemuck_f32(&h_s)).unwrap();

    check(
        unsafe {
            magi2_w4a16_gemm(d_x.ptr, d_w.ptr, d_s.ptr.cast(), d_y.ptr, m as i32, n as i32, k as i32, 0, ptr::null_mut())
        },
        "w4a16 parity",
    );
    check(unsafe { cudaDeviceSynchronize() }, "sync");
    let mut h_y = vec![0u16; m * n];
    d_y.download(bytemuck_u16_mut(&mut h_y)).unwrap();

    let mut max_err = 0.0f64;
    for r in 0..m {
        for c in 0..n {
            let expected = w4_dot_ref(&h_x[r * k..(r + 1) * k], &h_w[c * (k / 2)..(c + 1) * (k / 2)], h_s[c]);
            let got = bf16_to_f32(h_y[r * n + c]);
            assert!(got.is_finite() && expected.is_finite(), "nonfinite W4A16 comparison at row {r}, column {c}");
            let err = (got - expected).abs();
            assert!(err.is_finite(), "nonfinite W4A16 error at row {r}, column {c}");
            max_err = max_err.max(err as f64);
        }
    }
    assert!(max_err < 0.05, "W4A16 GEMM parity failed: max_err={max_err}");
    println!("[PASS] W4A16 SM121a Tensor Core GEMM parity: max_err={max_err:.5}");

    // 1b. MXFP8 parity check on exact same (m, n, k) input!
    let d_wfp8 = DevBuf::alloc(n * k).unwrap();
    let d_s1 = alloc_filled_bytes((n / 32) * (k / 32), 127); // UE8M0 scale of 1.0.
    let d_ytmp = DevBuf::alloc(m * n * 2).unwrap();
    let d_ymx = DevBuf::alloc(m * n * 2).unwrap();
    check(
        unsafe {
            magi2_w4_mxfp8_gemm(
                d_x.ptr, d_w.ptr, d_s.ptr.cast(), d_wfp8.ptr, d_s1.ptr.cast(),
                d_ytmp.ptr, d_ymx.ptr, m as i32, n as i32, k as i32, 0, ptr::null_mut(),
            )
        },
        "mxfp8 parity",
    );
    check(unsafe { cudaDeviceSynchronize() }, "sync");
    let mut h_ymx = vec![0u16; m * n];
    d_ymx.download(bytemuck_u16_mut(&mut h_ymx)).unwrap();
    let mut mx_max_err = 0.0f64;
    let mut mx_sum_sq = 0.0f64;
    let mut ref_sum_sq = 0.0f64;
    for i in 0..(m * n) {
        let a = bf16_to_f32(h_ymx[i]) as f64;
        let b = bf16_to_f32(h_y[i]) as f64;
        assert!(a.is_finite() && b.is_finite(), "nonfinite W4-MXFP8 comparison at {i}");
        let delta = a - b;
        assert!(delta.is_finite(), "nonfinite W4-MXFP8 difference at {i}");
        mx_max_err = mx_max_err.max(delta.abs());
        mx_sum_sq += delta * delta;
        ref_sum_sq += b * b;
    }
    assert!(mx_sum_sq.is_finite() && ref_sum_sq.is_finite(), "nonfinite W4-MXFP8 squared sums");
    let rel_l2_pct = (mx_sum_sq / ref_sum_sq.max(1e-12)).sqrt() * 100.0;
    assert!(rel_l2_pct.is_finite(), "nonfinite W4-MXFP8 relative L2 percentage");
    println!("[MEASURE] W4-MXFP8 (approximate, quality not proven) vs W4A16: max_err={mx_max_err:.5}, rel_L2={rel_l2_pct:.4}%");

    // 2. Real MAGI-2 4-Spark Ulysses shapes benchmark!
    for &(bm, bn, bk, label) in &[
        (13437usize, 10240usize, 6144usize, "QKV [13437x10240x6144]"),
        (13437, 8192, 6144, "Split [13437x8192x6144]"),
        (13437, 6144, 8192, "Proj/Merge [13437x6144x8192]"),
        (1680, 4096, 512, "MoE GateUp [1680x4096x512]"),
        (1680, 512, 2048, "MoE Down [1680x512x2048]"),
    ] {
        let bx = bench_activations(bm * bk);
        let (bw, bs) = bench_int4_weights(bn, bk);
        let by = DevBuf::alloc(bm * bn * 2).unwrap();
        let by_tmp = DevBuf::alloc(bm * bn * 2).unwrap();
        let bw_bf16 = DevBuf::alloc(bn * bk * 2).unwrap();
        let bw_fp8 = DevBuf::alloc(bn * bk).unwrap();
        let bs_ones = alloc_filled_bytes((bn / 32) * (bk / 32), 127); // UE8M0 scale of 1.0.
        let ms = time_gpu(3, 10, || {
            check(
                unsafe {
                    magi2_w4a16_gemm(bx.ptr, bw.ptr, bs.ptr.cast(), by.ptr, bm as i32, bn as i32, bk as i32, 0, ptr::null_mut())
                },
                "w4a16 bench",
            );
        });
        let ms_cublas = time_gpu(3, 10, || {
            check(
                unsafe { magi2_unpack_convrot_w4a4_bf16(bw.ptr, bs.ptr.cast(), bw_bf16.ptr, bn as i32, bk as i32, ptr::null_mut()) },
                "unpack",
            );
            check(
                unsafe { magi2_bf16_gemm_nt(bx.ptr, bw_bf16.ptr, by.ptr, bm as i32, bn as i32, bk as i32, 0.0, ptr::null_mut()) },
                "cublas bf16",
            );
        });
        let ms_mxfp8 = time_gpu(3, 10, || {
            check(
                unsafe {
                    magi2_w4_mxfp8_gemm(
                        bx.ptr, bw.ptr, bs.ptr.cast(), bw_fp8.ptr, bs_ones.ptr.cast(),
                        by_tmp.ptr, by.ptr, bm as i32, bn as i32, bk as i32, 0, ptr::null_mut()
                    )
                },
                "mxfp8 bench",
            );
        });
        let tflops = (2.0 * (bm as f64) * (bn as f64) * (bk as f64)) / (ms as f64 * 1e9);
        let tflops_cb = (2.0 * (bm as f64) * (bn as f64) * (bk as f64)) / (ms_cublas as f64 * 1e9);
        let tflops_fp8 = (2.0 * (bm as f64) * (bn as f64) * (bk as f64)) / (ms_mxfp8 as f64 * 1e9);
        assert!(tflops.is_finite() && tflops_cb.is_finite() && tflops_fp8.is_finite(), "nonfinite GEMM throughput for {label}");
        println!("  [BENCH] {label}: W4A16={ms:.2}ms ({tflops:.1} TF) | BF16={ms_cublas:.2}ms ({tflops_cb:.1} TF) | MXFP8 (approximate, quality not proven)={ms_mxfp8:.2}ms ({tflops_fp8:.1} TF)");
    }
}

fn test_flash_attn_exact_and_sol() {
    // 1. Exact parity vs FP64 reference on valid=197, rows=200, H_q=8, H_kv=1 (GQA 8:1!)
    let (rows, valid, h_q, h_kv, d) = (200usize, 197usize, 8usize, 1usize, 128usize);
    let mut hq = vec![0u16; rows * h_q * d];
    let mut hk = vec![0u16; rows * h_kv * d];
    let mut hv = vec![0u16; rows * h_kv * d];
    let mut hs = vec![0.0f32; h_q];
    for i in 0..hq.len() { hq[i] = f32_to_bf16(((i as f32) * 0.013).sin() * 0.7); }
    for i in 0..hk.len() { hk[i] = f32_to_bf16(((i as f32) * 0.019).cos() * 0.7); }
    for i in 0..hv.len() { hv[i] = f32_to_bf16(((i as f32) * 0.023).sin() * 0.9); }
    for h in 0..h_q { hs[h] = -0.5 + (h as f32) * 0.35; }

    let dq = DevBuf::alloc(hq.len() * 2).unwrap();
    let dk = DevBuf::alloc(hk.len() * 2).unwrap();
    let dv = DevBuf::alloc(hv.len() * 2).unwrap();
    let ds = DevBuf::alloc(hs.len() * 4).unwrap();
    let dout = DevBuf::alloc(hq.len() * 2).unwrap();
    dq.upload(bytemuck_u16(&hq)).unwrap();
    dk.upload(bytemuck_u16(&hk)).unwrap();
    dv.upload(bytemuck_u16(&hv)).unwrap();
    ds.upload(bytemuck_f32(&hs)).unwrap();

    check(
        unsafe {
            magi2_flash_attn_exact(
                dq.ptr, dk.ptr, dv.ptr, ds.ptr.cast(), dout.ptr,
                rows as i32, valid as i32, h_q as i32, h_kv as i32, ptr::null_mut(),
            )
        },
        "flash_attn_exact parity",
    );
    check(unsafe { cudaDeviceSynchronize() }, "sync");
    let mut hout = vec![0u16; hq.len()];
    dout.download(bytemuck_u16_mut(&mut hout)).unwrap();

    let scale = 1.0f64 / (d as f64).sqrt();
    let mut max_err = 0.0f64;
    for h in 0..h_q {
        let kh = h / (h_q / h_kv);
        let sink = hs[h] as f64;
        assert!(sink.is_finite(), "nonfinite FlashAttn reference sink at head {h}");
        for q_r in [0usize, 17, 63, 64, 196] {
            let mut m = sink;
            let mut scores = vec![0.0f64; valid];
            for k_r in 0..valid {
                let mut dot = 0.0f64;
                for c in 0..d {
                    let qv = bf16_to_f32(hq[(q_r * h_q + h) * d + c]) as f64;
                    let kv = bf16_to_f32(hk[(k_r * h_kv + kh) * d + c]) as f64;
                    dot += qv * kv;
                }
                let s = dot * scale;
                assert!(s.is_finite(), "nonfinite FlashAttn reference score at head {h}, query {q_r}, key {k_r}");
                scores[k_r] = s;
                m = m.max(s);
            }
            let mut denom = (sink - m).exp();
            let mut out_ref = vec![0.0f64; d];
            for k_r in 0..valid {
                let p = (scores[k_r] - m).exp();
                denom += p;
                for c in 0..d {
                    out_ref[c] += p * (bf16_to_f32(hv[(k_r * h_kv + kh) * d + c]) as f64);
                }
            }
            assert!(denom.is_finite(), "nonfinite FlashAttn reference denominator at head {h}, query {q_r}");
            for c in 0..d {
                let got = bf16_to_f32(hout[(q_r * h_q + h) * d + c]) as f64;
                let expected = out_ref[c] / denom;
                assert!(got.is_finite() && expected.is_finite(), "nonfinite FlashAttn comparison at head {h}, query {q_r}, element {c}");
                let err = (got - expected).abs();
                assert!(err.is_finite(), "nonfinite FlashAttn error at head {h}, query {q_r}, element {c}");
                max_err = max_err.max(err);
            }
        }
    }
    assert!(max_err < 0.015, "FlashAttn Exact+Sink parity failed: max_err={max_err}");
    println!("[PASS] Exact FlashAttn + sink vs FP64 (5 sampled query rows, all 8 heads, 197 valid rows): max_err={max_err:.5}");

    // 2. Benchmark on exact 4-Spark Ulysses per-rank heads (H_q=16, H_kv=2, D=128) at S=17407 and S=53746!
    for &(s_len, tail_blk, label) in &[
        (17407usize, 268usize, "Clip1 12.5fps (17,407 rows, 16Q/2KV)"),
        (53746usize, 707usize, "Clip2 25fps+2ref (53,746 rows, 16Q/2KV)"),
    ] {
        let bq = DevBuf::alloc(s_len * 16 * 128 * 2).unwrap();
        let bk = DevBuf::alloc(s_len * 2 * 128 * 2).unwrap();
        let bv = DevBuf::alloc(s_len * 2 * 128 * 2).unwrap();
        let bs = DevBuf::alloc(16 * 4).unwrap();
        let bo = DevBuf::alloc(s_len * 16 * 128 * 2).unwrap();
        // Structured Q/K give Sol-Attn block score variance; reuse K's staging buffer for V.
        let mut init_kv = vec![0u16; s_len * 2 * 128];
        for r in 0..s_len {
            let blk = (r / 64) as f32;
            for c in 0..256 {
                init_kv[r * 256 + c] = f32_to_bf16((blk * 0.37 + (c as f32) * 0.13).sin() * 0.8);
            }
        }
        bk.upload(bytemuck_u16(&init_kv)).unwrap();
        for (i, v) in init_kv.iter_mut().enumerate() {
            *v = f32_to_bf16(((i as f32) * 0.023).sin() * 0.9);
        }
        bv.upload(bytemuck_u16(&init_kv)).unwrap();
        drop(init_kv);
        let mut init_q = vec![0u16; s_len * 16 * 128];
        for r in 0..s_len {
            let blk = (r / 64) as f32;
            for h in 0..16 {
                for c in 0..128 {
                    init_q[(r * 16 + h) * 128 + c] = f32_to_bf16((blk * 0.37 + (c as f32) * 0.13 + (h as f32) * 0.05).sin() * 0.8);
                }
            }
        }
        bq.upload(bytemuck_u16(&init_q)).unwrap();
        drop(init_q);
        // cuBLAS reads host sinks; Exact and Sol-Attn read the same values on device.
        let sinks_host = [0.0f32; 16];
        bs.upload(bytemuck_f32(&sinks_host)).unwrap();

        let ms_exact = time_gpu(2, 5, || {
            check(
                unsafe {
                    magi2_flash_attn_exact(
                        bq.ptr, bk.ptr, bv.ptr, bs.ptr.cast(), bo.ptr,
                        s_len as i32, s_len as i32, 16, 2, ptr::null_mut(),
                    )
                },
                "fa exact bench",
            );
        });
        let tflops = (4.0 * 16.0 * (s_len as f64) * (s_len as f64) * 128.0) / (ms_exact as f64 * 1e9);
        let exact_secs = ms_exact * 0.04;
        assert!(tflops.is_finite() && exact_secs.is_finite(), "nonfinite exact FlashAttn metric for {label}");
        println!("  [BENCH] Exact FlashAttn (parity checked only in small case above) {label}: {ms_exact:.2} ms ({tflops:.1} TFLOPS -> {exact_secs:.2}s / 40 layers)");

        let cb_ws_bytes = (1024 * 128 + s_len * 128 * 2) * 2 + 1024 * 2048 * 6 + 1024 * 128 * 4 + 1024 * 16 + 4096;
        let cb_ws = DevBuf::alloc(cb_ws_bytes).unwrap();
        let ms_cb = time_gpu(2, 5, || {
            check(
                unsafe {
                    magi2_cublas_attn_exact(
                        bq.ptr, bk.ptr, bv.ptr, sinks_host.as_ptr(), bo.ptr, cb_ws.ptr,
                        s_len as i32, s_len as i32, 16, 2, ptr::null_mut(),
                    )
                },
                "cb attn bench",
            );
        });
        let tf_cb = (4.0 * 16.0 * (s_len as f64) * (s_len as f64) * 128.0) / (ms_cb as f64 * 1e9);
        let cb_secs = ms_cb * 0.04;
        assert!(tf_cb.is_finite() && cb_secs.is_finite(), "nonfinite cuBLAS attention metric for {label}");
        println!("  [BENCH] cuBLAS-Tiled Exact Attn (timed only; no parity check) {label}: {ms_cb:.2} ms ({tf_cb:.1} TFLOPS -> {cb_secs:.2}s / 40 layers)");

        let n_blk = (s_len + 63) / 64;
        let km = DevBuf::alloc(n_blk * 2 * 128 * 4).unwrap();
        let vm = DevBuf::alloc(n_blk * 2 * 128 * 4).unwrap();
        let kv_fp8 = DevBuf::alloc(2 * n_blk * 2 * 64 * 128).unwrap();
        let kv_stats = DevBuf::alloc((n_blk * 2 + 2 * 2 * 128) * 4).unwrap();
        let alpha = 1000;
        let sol = AttentionTier::SolSparse { alpha }.label();
        let alpha = alpha as f32 / 1000.0;
        let ms_sol = time_gpu(2, 5, || {
            check(
                unsafe {
                    magi2_flash_attn_sol(
                        bq.ptr, bk.ptr, bv.ptr, km.ptr.cast(), vm.ptr.cast(),
                        kv_fp8.ptr, kv_stats.ptr.cast(),
                        bs.ptr.cast(), bo.ptr,
                        s_len as i32, s_len as i32, 16, 2, tail_blk as i32, alpha, ptr::null_mut(),
                    )
                },
                "fa sol bench",
            );
        });
        let speedup = ms_exact / ms_sol;
        let sol_secs = ms_sol * 0.04;
        assert!(speedup.is_finite() && sol_secs.is_finite(), "nonfinite Sol-Attn metric for {label}");
        println!("  [BENCH] {sol} (timed only; a={alpha:.1}) {label}: {ms_sol:.2} ms ({speedup:.2}x speedup -> {sol_secs:.2}s / 40 layers)");
    }
}

fn bytemuck_u16(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), s.len() * 2) }
}
fn bytemuck_u16_mut(s: &mut [u16]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), s.len() * 2) }
}
fn bytemuck_f32(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), s.len() * 4) }
}

fn moe_tiles(total_rows: usize, experts: usize, columns: usize) -> Vec<MoeTileDesc> {
    let rows_per_expert = total_rows / experts;
    let extra_rows = total_rows % experts;
    let mut row_offset = 0;
    let mut tiles = Vec::new();
    for expert in 0..experts {
        // Assign the remainder as well: the unfused activation reads every routed row.
        let row_count = rows_per_expert + usize::from(expert < extra_rows);
        for m_local in (0..row_count).step_by(64) {
            for n_base in (0..columns).step_by(256) {
                tiles.push(MoeTileDesc {
                    expert_idx: expert as i32,
                    row_offset: row_offset as i32,
                    row_count: row_count as i32,
                    m_local: m_local as i32,
                    n_base: n_base as i32,
                });
            }
        }
        row_offset += row_count;
    }
    tiles
}

fn test_full_moe_head_bench() {
    // 1. Exact parity check: Fused Gate+Up+SwiGLU7+ConvRot256 vs Unfused W4A16 + swiglu7_convrot256!
    {
        let (rows, d, k) = (97usize, 2048usize, 512usize);
        let mut hx = vec![0u16; rows * k];
        let mut hw = vec![0i8; 2 * d * (k / 2)];
        let mut hs = vec![0.0f32; 2 * d];
        for i in 0..hx.len() { hx[i] = f32_to_bf16((((i * 13) % 97) as f32 - 48.0) * 0.03); }
        for i in 0..hw.len() {
            let lo = (((i * 7 + 1) % 15) as i32) - 7;
            let hi = (((i * 11 + 3) % 15) as i32) - 7;
            hw[i] = ((lo & 0xF) | ((hi & 0xF) << 4)) as i8;
        }
        for i in 0..hs.len() { hs[i] = 0.015 + ((i % 13) as f32) * 0.002; }
        let dx = DevBuf::alloc(hx.len() * 2).unwrap();
        let dw = DevBuf::alloc(hw.len()).unwrap();
        let ds = DevBuf::alloc(hs.len() * 4).unwrap();
        let dpair = DevBuf::alloc(rows * 2 * d * 2).unwrap();
        let dh_unfused = DevBuf::alloc(rows * d * 2).unwrap();
        let dh_fused = DevBuf::alloc(rows * d * 2).unwrap();
        dx.upload(bytemuck_u16(&hx)).unwrap();
        dw.upload(unsafe { std::slice::from_raw_parts(hw.as_ptr().cast(), hw.len()) }).unwrap();
        ds.upload(bytemuck_f32(&hs)).unwrap();

        let mut tu = Vec::new();
        let mut tf = Vec::new();
        for ml in (0..rows as i32).step_by(64) {
            for nb in (0..(2 * d) as i32).step_by(256) {
                tu.push(MoeTileDesc { expert_idx: 0, row_offset: 0, row_count: rows as i32, m_local: ml, n_base: nb });
            }
            for nb in (0..d as i32).step_by(256) {
                tf.push(MoeTileDesc { expert_idx: 0, row_offset: 0, row_count: rows as i32, m_local: ml, n_base: nb });
            }
        }
        let dtu = DevBuf::alloc(tu.len() * std::mem::size_of::<MoeTileDesc>()).unwrap();
        let dtf = DevBuf::alloc(tf.len() * std::mem::size_of::<MoeTileDesc>()).unwrap();
        dtu.upload(unsafe { std::slice::from_raw_parts(tu.as_ptr().cast(), tu.len() * std::mem::size_of::<MoeTileDesc>()) }).unwrap();
        dtf.upload(unsafe { std::slice::from_raw_parts(tf.as_ptr().cast(), tf.len() * std::mem::size_of::<MoeTileDesc>()) }).unwrap();

        check(unsafe { magi2_moe_grouped_w4a16(dx.ptr, dw.ptr, ds.ptr.cast(), dpair.ptr, dtu.ptr.cast(), tu.len() as i32, (2 * d) as i32, k as i32, ptr::null_mut()) }, "unfused up");
        check(unsafe { magi2_swiglu7_convrot256(dpair.ptr, dh_unfused.ptr, rows as i32, d as i32, 1, ptr::null_mut()) }, "unfused act");
        check(unsafe { magi2_moe_grouped_gate_up_swiglu_rot_w4a16(dx.ptr, dw.ptr, ds.ptr.cast(), dh_fused.ptr, dtf.ptr.cast(), tf.len() as i32, d as i32, k as i32, ptr::null_mut()) }, "fused up");
        check(unsafe { cudaDeviceSynchronize() }, "sync fused parity");
        let mut hu = vec![0u16; rows * d];
        let mut hf = vec![0u16; rows * d];
        dh_unfused.download(bytemuck_u16_mut(&mut hu)).unwrap();
        dh_fused.download(bytemuck_u16_mut(&mut hf)).unwrap();
        let mut max_err = 0.0f32;
        for i in 0..hu.len() {
            let a = bf16_to_f32(hu[i]);
            let b = bf16_to_f32(hf[i]);
            assert!(a.is_finite() && b.is_finite(), "nonfinite fused MoE comparison at {i}");
            let err = (a - b).abs();
            assert!(err.is_finite(), "nonfinite fused MoE error at {i}");
            max_err = max_err.max(err);
        }
        assert!(max_err < 1e-4, "Fused MoE Gate+Up+SwiGLU7+ConvRot256 parity failed: max_err={max_err}");
        println!("[PASS] Fused MoE Gate+Up+SwiGLU7+ConvRot256 bit-parity vs Unfused: max_err={max_err:.6}");
    }

    // 2. Full realistic 1-head x 256-expert grouped MoE benchmark at Clip 1 (17,407) & Clip 2 (53,746)!
    // Multiply x4 to get exact 4-head per-Spark MoE layer time (1,024 local experts)!
    let experts = 256;
    let (w_gu, s_gu) = bench_int4_weights(experts * 4096, 512);
    let (w_dn, s_dn) = bench_int4_weights(experts * 512, 2048);

    for &(s_len, label) in &[(17407usize, "Clip1 (17,407)"), (53746usize, "Clip2 (53,746)")] {
        let total_routed = s_len * 8;
        let x_sorted = bench_activations(total_routed * 512);
        let pair_sorted = DevBuf::alloc(total_routed * 4096 * 2).unwrap();
        let h_sorted = DevBuf::alloc(total_routed * 2048 * 2).unwrap();
        let y_sorted = DevBuf::alloc(total_routed * 512 * 2).unwrap();

        let tiles_up = moe_tiles(total_routed, experts, 4096);
        let tiles_dn = moe_tiles(total_routed, experts, 512);
        let d_tup = DevBuf::alloc(tiles_up.len() * std::mem::size_of::<MoeTileDesc>()).unwrap();
        let d_tdn = DevBuf::alloc(tiles_dn.len() * std::mem::size_of::<MoeTileDesc>()).unwrap();
        d_tup.upload(unsafe { std::slice::from_raw_parts(tiles_up.as_ptr().cast(), tiles_up.len() * std::mem::size_of::<MoeTileDesc>()) }).unwrap();
        d_tdn.upload(unsafe { std::slice::from_raw_parts(tiles_dn.as_ptr().cast(), tiles_dn.len() * std::mem::size_of::<MoeTileDesc>()) }).unwrap();

        let ms_up = time_gpu(1, 3, || {
            check(unsafe { magi2_moe_grouped_w4a16(x_sorted.ptr, w_gu.ptr, s_gu.ptr.cast(), pair_sorted.ptr, d_tup.ptr.cast(), tiles_up.len() as i32, 4096, 512, ptr::null_mut()) }, "moe up");
        });
        let ms_act = time_gpu(1, 3, || {
            check(unsafe { magi2_swiglu7_convrot256(pair_sorted.ptr, h_sorted.ptr, total_routed as i32, 2048, 1, ptr::null_mut()) }, "moe act");
        });
        // Benchmark FUSED Gate+Up+SwiGLU7+ConvRot256 (ZERO pair_sorted traffic!)
        let tiles_fused = moe_tiles(total_routed, experts, 2048);
        let d_tfused = DevBuf::alloc(tiles_fused.len() * std::mem::size_of::<MoeTileDesc>()).unwrap();
        d_tfused.upload(unsafe { std::slice::from_raw_parts(tiles_fused.as_ptr().cast(), tiles_fused.len() * std::mem::size_of::<MoeTileDesc>()) }).unwrap();
        let ms_fused = time_gpu(1, 3, || {
            check(unsafe { magi2_moe_grouped_gate_up_swiglu_rot_w4a16(x_sorted.ptr, w_gu.ptr, s_gu.ptr.cast(), h_sorted.ptr, d_tfused.ptr.cast(), tiles_fused.len() as i32, 2048, 512, ptr::null_mut()) }, "moe fused");
        });
        let ms_dn = time_gpu(1, 3, || {
            check(unsafe { magi2_moe_grouped_w4a16(h_sorted.ptr, w_dn.ptr, s_dn.ptr.cast(), y_sorted.ptr, d_tdn.ptr.cast(), tiles_dn.len() as i32, 512, 2048, ptr::null_mut()) }, "moe dn");
        });
        let head_old = ms_up + ms_act + ms_dn;
        let head_new = ms_fused + ms_dn;
        let tf_fused = (2.0 * (total_routed as f64) * 4096.0 * 512.0) / (ms_fused as f64 * 1e9);
        let tf_dn = (2.0 * (total_routed as f64) * 512.0 * 2048.0) / (ms_dn as f64 * 1e9);
        assert!(head_old.is_finite() && head_new.is_finite(), "nonfinite grouped MoE head time for {label}");
        let speedup = head_old / head_new;
        let layer_ms = head_new * 4.0;
        let moe_secs = layer_ms * 0.036;
        assert!(
            tf_fused.is_finite() && tf_dn.is_finite() && speedup.is_finite()
                && layer_ms.is_finite() && moe_secs.is_finite(),
            "nonfinite grouped MoE performance metric for {label}"
        );
        println!(
            "  [BENCH] 256-Expert MoE Head {label}: Unfused={head_old:.1}ms -> FUSED(Up+Act+Rot)={ms_fused:.1}ms ({tf_fused:.1} TF) + Dn={ms_dn:.1}ms ({tf_dn:.1} TF) = {head_new:.1}ms/head ({speedup:.2}x! 4 heads = {layer_ms:.1}ms/layer -> {moe_secs:.2}s / 36 MoE layers)"
        );
    }
}

fn main() {
    println!("=== Fuego Native MAGI-2 SM121a Kernel Parity & Throughput Suite ===");
    test_convrot256();
    test_mhc_sinkhorn();
    test_w4a16_gemm();
    test_full_moe_head_bench();
    test_flash_attn_exact_and_sol();
    println!("=== ALL PERFORMED PARITY CHECKS PASSED ===");
}

#[cfg(test)]
mod tests {
    use super::moe_tiles;

    #[test]
    fn moe_tiles_cover_every_routed_row() {
        for rows in [17_407 * 8, 53_746 * 8] {
            for columns in [4096, 2048, 512] {
                let mut coverage = vec![0u16; rows];
                for tile in moe_tiles(rows, 256, columns) {
                    let start = (tile.row_offset + tile.m_local) as usize;
                    let end = (tile.row_offset + tile.row_count.min(tile.m_local + 64)) as usize;
                    let column_bit = 1u16 << (tile.n_base / 256);
                    for mask in &mut coverage[start..end] {
                        assert_eq!(*mask & column_bit, 0, "overlapping MoE tiles");
                        *mask |= column_bit;
                    }
                }
                let full = u16::MAX >> (16 - columns / 256);
                let missing = coverage.iter().position(|&mask| mask != full);
                assert_eq!(missing, None, "unwritten routed row for {rows} rows, N={columns}");
            }
        }
    }
}
