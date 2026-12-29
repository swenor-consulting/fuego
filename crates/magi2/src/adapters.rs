//! Exact MAGI-2 PreAdapter, PostAdapter, 4-axis FourierRope (dim=96), and Sinusoidal Time Embedding.
//! Matches `magi2.py` and `data_proxy.py` bit-for-bit in FP32.

use crate::{
    config::*,
    cuda_ffi::*,
    weights::AdapterWeights,
};
use std::ptr;

fn check(rc: i32, op: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("{op} failed rc={rc}"))
    }
}

pub(crate) const COORD_CH: usize = 10;
pub(crate) const ROPE_CH: usize = 96;

/// Four-axis FourierRoPE: `[sin(48) | cos(48)]` for each input row
/// `(text_pos, t, h, w, T, H, W, ref_T, ref_H, ref_W)`.
pub(crate) fn compute_fourier_rope_4axis(coords: &[f32], valid: usize) -> Result<Vec<f32>, String> {
    let rows = coords.len() / COORD_CH;
    let num_bands = 12usize; // 96 / 8
    let mut bands = [0.0f32; 12];
    for b in 0..num_bands {
        let exp = (b as f32) / (num_bands as f32);
        bands[b] = 1.0f32 / 10000.0f32.powf(exp);
    }

    let mut out = vec![0.0f32; rows * ROPE_CH];
    for (r, (c, dst)) in coords.chunks_exact(COORD_CH).zip(out.chunks_exact_mut(ROPE_CH)).enumerate() {
        if c.iter().any(|v| !v.is_finite()) {
            return Err(format!("nonfinite coordinates at row {r}"));
        }
        // Padding rows have zero coordinates and are masked by attention.
        if r >= valid {
            dst[ROPE_CH / 2..].fill(1.0);
            continue;
        }
        let text_pos = c[0];
        let thw = [c[1], c[2], c[3]];
        let sizes = [c[4], c[5], c[6]];
        let refs = [c[7], c[8], c[9]];

        let mut pos = [0.0f32; 4];
        pos[0] = text_pos;
        for a in 0..3 {
            if sizes[a] < 1.0 || refs[a] < 1.0 || (sizes[a] == 1.0 && refs[a] != 1.0) {
                return Err(format!("invalid coordinate dimensions at row {r}, axis {a}: size={}, reference={}", sizes[a], refs[a]));
            }
            let scale = if refs[a] == 1.0 && sizes[a] == 1.0 {
                1.0f32
            } else {
                (refs[a] - 1.0) / (sizes[a] - 1.0)
            };
            let center = if a == 0 { 0.0 } else { (sizes[a] - 1.0) / 2.0 };
            pos[a + 1] = (thw[a] - center) * scale;
        }

        // proj shape [4, 12] -> cat([proj.sin(), proj.cos()], dim=1).flatten()
        // Wait: in magi2.py line 400:
        //   proj = pos.unsqueeze(-1) * bands  -> shape [rows, 4, 12]
        //   torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1) -> shape [rows, 8, 12] -> [sin(48) | cos(48)]!
        if pos.iter().any(|v| !v.is_finite()) {
            return Err(format!("nonfinite scaled position at row {r}"));
        }
        for a in 0..4 {
            for b in 0..12 {
                let angle = pos[a] * bands[b];
                dst[a * 12 + b] = angle.sin();
                dst[48 + a * 12 + b] = angle.cos();
            }
        }
    }
    Ok(out)
}

/// Exact `sinusoidal_embedding_1d(dim=64, raw_t)` matching `data_proxy.py`:
/// `position = raw_t * 1000.0`, `freqs = exp(-ln(10000) * arange(32) / 32)`, `[cos(args) | sin(args)]`.
/// Rows `>= valid` are zeroed.
pub fn compute_time_features(raw_t: &[f32], valid_local_limit: usize) -> Vec<f32> {
    let rows = raw_t.len();
    let half = TIME_CH_DIM / 2; // 32
    let mut freqs = [0.0f32; 32];
    let neg_log = -(10000.0f64.ln());
    for i in 0..half {
        freqs[i] = (neg_log * (i as f64) / (half as f64)).exp() as f32;
    }
    let mut out = vec![0.0f32; rows * TIME_CH_DIM];
    for r in 0..rows.min(valid_local_limit) {
        let p = raw_t[r] * 1000.0;
        let dst = &mut out[r * TIME_CH_DIM..(r + 1) * TIME_CH_DIM];
        for i in 0..half {
            let a = p * freqs[i];
            dst[i] = a.cos();
            dst[half + i] = a.sin();
        }
    }
    out
}

/// Run `PreAdapter` on GPU for this rank's local rows (`[local_rows, 64]` FP32 + `text_local [n_txt, 5120]` FP32)
/// -> outputs modality-sorted `hidden_mod [local_rows, 24576]` BF16 with `time_features` written to `[:, :64]`!
pub fn run_pre_adapter(
    adapters: AdapterWeights,
    x_local_f32: &[f32],       // [local_rows, 64]
    text_local_f32: &[f32],    // [n_text_local, 5120]
    modality_local: &[u8],     // [local_rows]
    time_feat_local: &[f32],   // [local_rows, 64]
    perm_dev: *const i32,
    hidden_seq_dev: *mut std::ffi::c_void, // [local_rows, 24576] BF16 scratch
    hidden_mod_dev: *mut std::ffi::c_void, // [local_rows, 24576] BF16 output
) -> Result<(), String> {
    let lr = modality_local.len();
    assert_eq!(x_local_f32.len(), lr * 64);
    assert_eq!(time_feat_local.len(), lr * TIME_CH_DIM);

    // Collect row indices per modality in sequence order
    let mut vid_rows = Vec::new();
    let mut aud_rows = Vec::new();
    let mut txt_rows = Vec::new();
    for (r, &m) in modality_local.iter().enumerate() {
        match m {
            MOD_VIDEO => vid_rows.push(r),
            MOD_AUDIO => aud_rows.push(r),
            MOD_TEXT => txt_rows.push(r),
            _ => return Err(format!("invalid modality {m}")),
        }
    }

    // Zero hidden_seq_dev first
    let zero_buf = vec![0u8; lr * WIDE_HIDDEN * 2];
    check(
        unsafe { cudaMemcpy(hidden_seq_dev, zero_buf.as_ptr().cast(), zero_buf.len(), CUDA_MEMCPY_H2D) },
        "zero hidden_seq",
    )?;

    // Helper: embed a modality subset in slabs of 4096 rows via FP32 GEMM + bias -> BF16 scatter
    let embed_subset = |rows: &[usize], in_ch: usize, src_flat: &[f32], w: *const f32, b: *const f32| -> Result<(), String> {
        if rows.is_empty() {
            return Ok(());
        }
        let slab_max = 4096usize.min(rows.len());
        let d_in = DevBuf::alloc(slab_max * in_ch * 4)?;
        let d_out_f32 = DevBuf::alloc(slab_max * WIDE_HIDDEN * 4)?;
        let d_out_bf16 = DevBuf::alloc(slab_max * WIDE_HIDDEN * 2)?;

        let mut h_in = vec![0.0f32; slab_max * in_ch];
        let mut h_out = vec![0u8; slab_max * WIDE_HIDDEN * 2];

        let mut done = 0usize;
        while done < rows.len() {
            let n = (rows.len() - done).min(slab_max);
            for i in 0..n {
                let r = rows[done + i];
                if in_ch == TEXT_IN_CH {
                    let s = &src_flat[(done + i) * in_ch..(done + i + 1) * in_ch];
                    h_in[i * in_ch..(i + 1) * in_ch].copy_from_slice(s);
                } else {
                    let s = &src_flat[r * 64..r * 64 + in_ch];
                    h_in[i * in_ch..(i + 1) * in_ch].copy_from_slice(s);
                }
            }
            d_in.upload(unsafe { std::slice::from_raw_parts(h_in.as_ptr().cast(), n * in_ch * 4) })?;
            check(
                unsafe {
                    magi2_f32_gemm_nt(
                        d_in.ptr.cast(),
                        w,
                        d_out_f32.ptr.cast(),
                        n as i32,
                        WIDE_HIDDEN as i32,
                        in_ch as i32,
                        0.0,
                        ptr::null_mut(),
                    )
                },
                "pre_adapter gemm",
            )?;
            check(
                unsafe { magi2_add_bias_f32(d_out_f32.ptr.cast(), b, n as i32, WIDE_HIDDEN as i32, ptr::null_mut()) },
                "pre_adapter bias",
            )?;
            check(
                unsafe { magi2_f32_to_bf16(d_out_f32.ptr.cast(), d_out_bf16.ptr, n * WIDE_HIDDEN, ptr::null_mut()) },
                "pre_adapter bf16",
            )?;
            check(unsafe { cudaDeviceSynchronize() }, "pre_adapter sync")?;
            d_out_bf16.download(&mut h_out[..n * WIDE_HIDDEN * 2])?;

            // Scatter back into hidden_seq_dev (contiguous ranges are common so coalesce runs!)
            let mut i = 0usize;
            while i < n {
                let mut run = 1usize;
                while i + run < n && rows[done + i + run] == rows[done + i] + run {
                    run += 1;
                }
                let dst_r = rows[done + i];
                let bytes = run * WIDE_HIDDEN * 2;
                check(
                    unsafe {
                        cudaMemcpy(
                            (hidden_seq_dev as *mut u8).add(dst_r * WIDE_HIDDEN * 2).cast(),
                            h_out.as_ptr().add(i * WIDE_HIDDEN * 2).cast(),
                            bytes,
                            CUDA_MEMCPY_H2D,
                        )
                    },
                    "pre_adapter scatter",
                )?;
                i += run;
            }
            done += n;
        }
        Ok(())
    };

    embed_subset(&vid_rows, VIDEO_IN_CH, x_local_f32, adapters.video_emb_w, adapters.video_emb_b)?;
    embed_subset(&aud_rows, AUDIO_IN_CH, x_local_f32, adapters.audio_emb_w, adapters.audio_emb_b)?;
    embed_subset(&txt_rows, TEXT_IN_CH, text_local_f32, adapters.text_emb_w, adapters.text_emb_b)?;

    // Overwrite first 64 channels with time_features in sequence order
    let d_tf = DevBuf::alloc(time_feat_local.len() * 4)?;
    d_tf.upload(unsafe { std::slice::from_raw_parts(time_feat_local.as_ptr().cast(), time_feat_local.len() * 4) })?;
    check(
        unsafe {
            magi2_write_time_features(
                d_tf.ptr.cast(),
                hidden_seq_dev,
                lr as i32,
                WIDE_HIDDEN as i32,
                TIME_CH_DIM as i32,
                ptr::null_mut(),
            )
        },
        "write time_features",
    )?;

    // Permute sequence order -> modality-sorted order into hidden_mod_dev!
    check(
        unsafe {
            magi2_permute_rows_bf16(
                hidden_seq_dev,
                perm_dev,
                hidden_mod_dev,
                lr as i32,
                WIDE_HIDDEN as i32,
                ptr::null_mut(),
            )
        },
        "permute pre_adapter",
    )?;
    Ok(())
}

/// Run `PostAdapter` on GPU: un-permute `hidden_mod -> hidden_seq`, unscaled FP32 RMSNorm + final linear
/// for VIDEO (48 ch) and AUDIO (64 ch) rows, returning `[local_rows, 64]` FP32!
pub fn run_post_adapter(
    adapters: AdapterWeights,
    modality_local: &[u8],
    inv_perm_dev: *const i32,
    hidden_mod_dev: *const std::ffi::c_void,
    hidden_seq_dev: *mut std::ffi::c_void,
    wide_slab_f32: *mut f32, // [4096, 24576] FP32 scratch
) -> Result<Vec<f32>, String> {
    let lr = modality_local.len();
    check(
        unsafe {
            magi2_permute_rows_bf16(
                hidden_mod_dev,
                inv_perm_dev,
                hidden_seq_dev,
                lr as i32,
                WIDE_HIDDEN as i32,
                ptr::null_mut(),
            )
        },
        "unpermute post_adapter",
    )?;

    let mut out = vec![0.0f32; lr * 64];
    let mut vid_rows = Vec::new();
    let mut aud_rows = Vec::new();
    for (r, &m) in modality_local.iter().enumerate() {
        if m == MOD_VIDEO { vid_rows.push(r); }
        else if m == MOD_AUDIO { aud_rows.push(r); }
    }

    let project_subset = |rows: &[usize], out_ch: usize, w: *const f32, out_slice: &mut [f32]| -> Result<(), String> {
        if rows.is_empty() {
            return Ok(());
        }
        let slab_max = 4096usize.min(rows.len());
        let d_sub = DevBuf::alloc(slab_max * WIDE_HIDDEN * 2)?;
        let d_y = DevBuf::alloc(slab_max * out_ch * 4)?;
        let mut h_y = vec![0.0f32; slab_max * out_ch];

        let mut done = 0usize;
        while done < rows.len() {
            let n = (rows.len() - done).min(slab_max);
            // Gather contiguous runs from hidden_seq_dev -> d_sub
            let mut i = 0usize;
            while i < n {
                let mut run = 1usize;
                while i + run < n && rows[done + i + run] == rows[done + i] + run {
                    run += 1;
                }
                let src_r = rows[done + i];
                check(
                    unsafe {
                        cudaMemcpy(
                            (d_sub.ptr as *mut u8).add(i * WIDE_HIDDEN * 2).cast(),
                            (hidden_seq_dev as *const u8).add(src_r * WIDE_HIDDEN * 2).cast(),
                            run * WIDE_HIDDEN * 2,
                            CUDA_MEMCPY_D2D,
                        )
                    },
                    "post_adapter gather",
                )?;
                i += run;
            }
            check(
                unsafe { magi2_rmsnorm_wide_to_f32(d_sub.ptr, wide_slab_f32, n as i32, WIDE_HIDDEN as i32, ptr::null_mut()) },
                "post_adapter rmsnorm",
            )?;
            check(
                unsafe {
                    magi2_f32_gemm_nt(
                        wide_slab_f32,
                        w,
                        d_y.ptr.cast(),
                        n as i32,
                        out_ch as i32,
                        WIDE_HIDDEN as i32,
                        0.0,
                        ptr::null_mut(),
                    )
                },
                "post_adapter gemm",
            )?;
            check(unsafe { cudaDeviceSynchronize() }, "post_adapter sync")?;
            d_y.download(unsafe { std::slice::from_raw_parts_mut(h_y.as_mut_ptr().cast(), n * out_ch * 4) })?;
            for j in 0..n {
                let r = rows[done + j];
                out_slice[r * 64..r * 64 + out_ch].copy_from_slice(&h_y[j * out_ch..(j + 1) * out_ch]);
            }
            done += n;
        }
        Ok(())
    };

    project_subset(&vid_rows, VIDEO_IN_CH, adapters.final_video_w, &mut out)?;
    project_subset(&aud_rows, AUDIO_IN_CH, adapters.final_audio_w, &mut out)?;
    Ok(out)
}
