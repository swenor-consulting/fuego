//! Persistent 4-Ring-Spark Resident Daemon (`fuego-magi2 serve`)!
//!
//! Keeps all 40 layers (68.87 GB/Spark) 100% resident in GB10 unified memory across shots.
//! Rank 0 accepts binary job requests over TCP on the configured bind endpoint,
//! distributes rank-local slices to ranks 1..3 over TCP, runs all `steps`
//! Euler denoising steps natively in Rust+CUDA+RoCEv2 across all 4 Ring Sparks, and returns
//! the denoised video & audio latents to the client!

use crate::{
    adapters::{compute_fourier_rope_4axis, compute_time_features, run_post_adapter, run_pre_adapter},
    config::*,
    cuda_ffi::DevBuf,
    engine::{Magi2Engine, SeqContext},
    sampler::{step_deltas, step_times},
};
use serde::{Deserialize, Serialize};
use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    time::Instant,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SampleRequest {
    pub total_rows: usize,
    pub valid: usize,
    pub video_rows: usize,       // T * H * W
    pub frame0_rows: usize,      // H * W (for first-frame pinning!)
    pub audio_rows: usize,       // A
    pub text_rows: usize,        // total TEXT rows (including pad)
    pub keep_tail_block: usize,  // first 64-block of non-video tail
    pub steps: usize,            // 16 (or 1 for single-step parity mode!)
    pub single_step_only: bool,  // if true, return raw velocity [total_rows, 64] FP32 from step 0!
    pub has_first_frame: bool,
    pub attn_mode: String,       // "exact" or "sol"
    pub sol_alpha: f32,
    pub vt: Vec<f32>,            // length steps + 1
    pub at: Vec<f32>,            // length steps + 1
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SampleResponse {
    pub ok: bool,
    pub error: Option<String>,
    pub elapsed_s: f64,
    pub step_times_s: Vec<f64>,
    pub out_floats: usize,
}

fn write_msg(stream: &mut TcpStream, bytes: &[u8]) -> Result<(), String> {
    let len = (bytes.len() as u64).to_le_bytes();
    stream.write_all(&len).map_err(|e| e.to_string())?;
    stream.write_all(bytes).map_err(|e| e.to_string())?;
    Ok(())
}

fn read_msg(stream: &mut TcpStream) -> Result<Vec<u8>, String> {
    let mut len_b = [0u8; 8];
    stream.read_exact(&mut len_b).map_err(|e| e.to_string())?;
    let len = u64::from_le_bytes(len_b) as usize;
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

fn f32_to_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len() * 4) }
}

fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    assert_eq!(b.len() % 4, 0);
    let mut out = vec![0.0f32; b.len() / 4];
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), out.as_mut_ptr().cast(), b.len()) };
    out
}

/// Build modality permutation (`perm`, `inv_perm`, `sizes`) for a rank's local rows.
fn build_modality_ctx(
    modality_local: &[u8],
    rope_local: &[f32],
    total_rows: usize,
    valid: usize,
    keep_tail_block: usize,
) -> Result<SeqContext, String> {
    let lr = modality_local.len();
    let mut perm = Vec::with_capacity(lr);
    let mut sizes = [0usize; 3];
    for target_m in 0..3u8 {
        for (r, &m) in modality_local.iter().enumerate() {
            if m == target_m {
                perm.push(r as i32);
                sizes[target_m as usize] += 1;
            }
        }
    }
    let mut inv_perm = vec![0i32; lr];
    for (mod_r, &seq_r) in perm.iter().enumerate() {
        inv_perm[seq_r as usize] = mod_r as i32;
    }

    let perm_dev = DevBuf::alloc(lr * 4)?;
    perm_dev.upload(unsafe { std::slice::from_raw_parts(perm.as_ptr().cast(), lr * 4) })?;
    let inv_perm_dev = DevBuf::alloc(lr * 4)?;
    inv_perm_dev.upload(unsafe { std::slice::from_raw_parts(inv_perm.as_ptr().cast(), lr * 4) })?;
    let rope_dev = DevBuf::alloc(rope_local.len() * 4)?;
    rope_dev.upload(f32_to_bytes(rope_local))?;

    Ok(SeqContext {
        total_rows,
        local_rows: lr,
        valid,
        keep_tail_block,
        sizes,
        perm_dev,
        inv_perm_dev,
        rope_dev,
    })
}

/// Run the persistent daemon on Rank 0 (coordinator) or Ranks 1..W-1 (workers).
/// `worker_addrs`: for Rank 0, list of `ip:port` for ranks 1..W-1; for Workers, their own bind `ip:port`.
pub fn run_daemon(
    engine: &mut Magi2Engine,
    client_bind: &str,
    ctrl_addr: &str,
    worker_addrs: &[String],
) -> Result<(), String> {
    let rank = engine.weights.plan.rank;
    let world = engine.weights.plan.world_size;

    if rank == 0 {
        // Connect persistent TCP control channels to workers 1..world-1
        let mut workers: Vec<TcpStream> = Vec::new();
        for addr in worker_addrs {
            println!("[rank 0] Connecting control channel to worker {addr}...");
            let mut connected = None;
            for _ in 0..120 {
                if let Ok(s) = TcpStream::connect(addr) {
                    let _ = s.set_nodelay(true);
                    connected = Some(s);
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
            workers.push(connected.ok_or_else(|| format!("timeout connecting worker {addr}"))?);
        }
        println!("[rank 0] All {world} ranks ready! Listening for jobs on {client_bind}");
        let listener = TcpListener::bind(client_bind).map_err(|e| e.to_string())?;
        for incoming in listener.incoming() {
            let mut stream = incoming.map_err(|e| e.to_string())?;
            let _ = stream.set_nodelay(true);
            let req_bytes = read_msg(&mut stream)?;
            if req_bytes == b"SHUTDOWN" {
                for w in &mut workers {
                    let _ = write_msg(w, b"SHUTDOWN");
                }
                println!("[rank 0] Shutdown requested. Exiting cleanly.");
                break;
            }
            let req: SampleRequest = serde_json::from_slice(&req_bytes).map_err(|e| e.to_string())?;
            let x_all = bytes_to_f32(&read_msg(&mut stream)?);
            let text_all = bytes_to_f32(&read_msg(&mut stream)?);
            let coords_all = bytes_to_f32(&read_msg(&mut stream)?);
            let mod_all = read_msg(&mut stream)?;

            let t_job = Instant::now();
            engine.attn_tier = match req.attn_mode.as_str() {
                "sol" => AttentionTier::SolSparse {
                    alpha: (req.sol_alpha * 1000.0).round() as u32,
                },
                "fp8" | "exact-fp8" => AttentionTier::ExactFp8,
                _ => AttentionTier::Exact,
            };

            // Broadcast request & rank-local slices to workers 1..world-1
            let lr = req.total_rows / world;
            let mut text_offsets = vec![0usize; world + 1];
            for r in 0..world {
                let cnt = mod_all[r * lr..(r + 1) * lr].iter().filter(|&&m| m == MOD_TEXT).count();
                text_offsets[r + 1] = text_offsets[r] + cnt;
            }

            for (wi, w_stream) in workers.iter_mut().enumerate() {
                let r = wi + 1;
                write_msg(w_stream, &req_bytes)?;
                write_msg(w_stream, f32_to_bytes(&x_all[r * lr * 64..(r + 1) * lr * 64]))?;
                write_msg(
                    w_stream,
                    f32_to_bytes(&text_all[text_offsets[r] * TEXT_IN_CH..text_offsets[r + 1] * TEXT_IN_CH]),
                )?;
                write_msg(w_stream, f32_to_bytes(&coords_all[r * lr * 10..(r + 1) * lr * 10]))?;
                write_msg(w_stream, &mod_all[r * lr..(r + 1) * lr])?;
            }

            // Local Rank 0 slices
            let mut x_local = x_all[0..lr * 64].to_vec();
            let first_frame_backup = if req.has_first_frame && req.frame0_rows <= lr {
                x_local[0..req.frame0_rows * 64].to_vec()
            } else {
                Vec::new()
            };
            let text_local = &text_all[0..text_offsets[1] * TEXT_IN_CH];
            let coords_local = &coords_all[0..lr * 10];
            let mod_local = &mod_all[0..lr];

            let rope_local = compute_fourier_rope_4axis(coords_local, lr);
            let ctx = build_modality_ctx(mod_local, &rope_local, req.total_rows, req.valid, req.keep_tail_block)?;

            let mut step_times = Vec::new();
            let mut last_vel_local = Vec::new();

            for step in 0..req.steps {
                let ts = Instant::now();
                let raw_t = build_local_raw_t(&req, 0, lr, step);
                let valid_lim = req.valid.min(lr);
                let tf = compute_time_features(&raw_t, valid_lim);

                run_pre_adapter(
                    engine.weights.adapters,
                    &x_local,
                    text_local,
                    mod_local,
                    &tf,
                    ctx.perm_dev.ptr.cast(),
                    engine.ws.hidden_b.ptr,
                    engine.ws.hidden_a.ptr,
                )?;
                engine.run_all_layers(&ctx, false)?;
                let vel = run_post_adapter(
                    engine.weights.adapters,
                    mod_local,
                    ctx.inv_perm_dev.ptr.cast(),
                    engine.ws.hidden_a.ptr,
                    engine.ws.hidden_b.ptr,
                    engine.ws.x_wide_slab_f32.ptr.cast(),
                )?;

                if req.single_step_only {
                    last_vel_local = vel;
                    step_times.push(ts.elapsed().as_secs_f64());
                    println!("[rank 0] single_step ({}) done in {:.2}s", engine.attn_tier.label(), step_times[0]);
                    break;
                }

                // Euler update on Rank 0's local video/audio rows
                apply_euler_local(&mut x_local, &vel, &req, 0, lr, step);
                if req.has_first_frame && !first_frame_backup.is_empty() {
                    x_local[0..req.frame0_rows * 64].copy_from_slice(&first_frame_backup);
                }
                let dt = ts.elapsed().as_secs_f64();
                step_times.push(dt);
                println!("[rank 0] step {}/{} ({}) in {:.2}s", step + 1, req.steps, engine.attn_tier.label(), dt);
            }

            // Gather final local outputs from all ranks into [total_rows, 64] FP32
            let mut full_out = vec![0.0f32; req.total_rows * 64];
            if req.single_step_only {
                full_out[0..lr * 64].copy_from_slice(&last_vel_local);
            } else {
                full_out[0..lr * 64].copy_from_slice(&x_local);
            }
            for (wi, w_stream) in workers.iter_mut().enumerate() {
                let r = wi + 1;
                let w_out = bytes_to_f32(&read_msg(w_stream)?);
                full_out[r * lr * 64..(r + 1) * lr * 64].copy_from_slice(&w_out);
            }

            let resp = SampleResponse {
                ok: true,
                error: None,
                elapsed_s: t_job.elapsed().as_secs_f64(),
                step_times_s: step_times,
                out_floats: full_out.len(),
            };
            let resp_json = serde_json::to_vec(&resp).map_err(|e| e.to_string())?;
            write_msg(&mut stream, &resp_json)?;
            write_msg(&mut stream, f32_to_bytes(&full_out))?;
        }
        Ok(())
    } else {
        // Worker ranks 1..world-1
        println!("[rank {rank}] Listening for Rank 0 control channel on {ctrl_addr}...");
        let listener = TcpListener::bind(ctrl_addr).map_err(|e| e.to_string())?;
        let (mut ctrl, _) = listener.accept().map_err(|e| e.to_string())?;
        let _ = ctrl.set_nodelay(true);
        println!("[rank {rank}] Control channel connected! Ready for jobs.");

        loop {
            let req_bytes = read_msg(&mut ctrl)?;
            if req_bytes == b"SHUTDOWN" {
                println!("[rank {rank}] Shutdown received. Exiting cleanly.");
                break;
            }
            let req: SampleRequest = serde_json::from_slice(&req_bytes).map_err(|e| e.to_string())?;
            let mut x_local = bytes_to_f32(&read_msg(&mut ctrl)?);
            let text_local = bytes_to_f32(&read_msg(&mut ctrl)?);
            let coords_local = bytes_to_f32(&read_msg(&mut ctrl)?);
            let mod_local = read_msg(&mut ctrl)?;

            engine.attn_tier = match req.attn_mode.as_str() {
                "sol" => AttentionTier::SolSparse {
                    alpha: (req.sol_alpha * 1000.0).round() as u32,
                },
                "fp8" | "exact-fp8" => AttentionTier::ExactFp8,
                _ => AttentionTier::Exact,
            };

            let lr = req.total_rows / world;
            let row_start = rank * lr;
            let rope_local = compute_fourier_rope_4axis(&coords_local, lr);
            let ctx = build_modality_ctx(&mod_local, &rope_local, req.total_rows, req.valid, req.keep_tail_block)?;

            let mut last_vel_local = Vec::new();
            for step in 0..req.steps {
                let raw_t = build_local_raw_t(&req, row_start, lr, step);
                let valid_lim = req.valid.saturating_sub(row_start).min(lr);
                let tf = compute_time_features(&raw_t, valid_lim);

                run_pre_adapter(
                    engine.weights.adapters,
                    &x_local,
                    &text_local,
                    &mod_local,
                    &tf,
                    ctx.perm_dev.ptr.cast(),
                    engine.ws.hidden_b.ptr,
                    engine.ws.hidden_a.ptr,
                )?;
                engine.run_all_layers(&ctx, false)?;
                let vel = run_post_adapter(
                    engine.weights.adapters,
                    &mod_local,
                    ctx.inv_perm_dev.ptr.cast(),
                    engine.ws.hidden_a.ptr,
                    engine.ws.hidden_b.ptr,
                    engine.ws.x_wide_slab_f32.ptr.cast(),
                )?;

                if req.single_step_only {
                    last_vel_local = vel;
                    break;
                }
                apply_euler_local(&mut x_local, &vel, &req, row_start, lr, step);
            }

            if req.single_step_only {
                write_msg(&mut ctrl, f32_to_bytes(&last_vel_local))?;
            } else {
                write_msg(&mut ctrl, f32_to_bytes(&x_local))?;
            }
        }
        Ok(())
    }
}

fn build_local_raw_t(req: &SampleRequest, row_start: usize, lr: usize, step: usize) -> Vec<f32> {
    let mut raw_t = vec![0.0f32; lr];
    let [vt_i, at_i] = step_times(&req.vt, &req.at, step);
    for local_r in 0..lr {
        let gr = row_start + local_r;
        if gr < req.video_rows {
            raw_t[local_r] = if req.has_first_frame && gr < req.frame0_rows { 0.0 } else { vt_i };
        } else if gr < req.video_rows + req.audio_rows {
            raw_t[local_r] = at_i;
        }
    }
    raw_t
}

fn apply_euler_local(
    x_local: &mut [f32],
    vel_local: &[f32],
    req: &SampleRequest,
    row_start: usize,
    lr: usize,
    step: usize,
) {
    let [dv, da] = step_deltas(&req.vt, &req.at, step);
    for local_r in 0..lr {
        let gr = row_start + local_r;
        if gr < req.video_rows {
            if req.has_first_frame && gr < req.frame0_rows {
                continue;
            }
            for c in 0..VIDEO_IN_CH {
                x_local[local_r * 64 + c] -= vel_local[local_r * 64 + c] * dv;
            }
        } else if gr < req.video_rows + req.audio_rows {
            for c in 0..AUDIO_IN_CH {
                x_local[local_r * 64 + c] -= vel_local[local_r * 64 + c] * da;
            }
        }
    }
}
