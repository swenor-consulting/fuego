//! Persistent 4-Ring-Spark Resident Daemon (`fuego-magi2 serve`)!
//!
//! Keeps all 40 layers (68.87 GB/Spark) 100% resident in GB10 unified memory across shots.
//! Rank 0 accepts binary job requests over TCP on the configured bind endpoint,
//! distributes rank-local slices to ranks 1..3 over TCP, runs all `steps`
//! Euler denoising steps natively in Rust+CUDA+RoCEv2 across all 4 Ring Sparks, and returns
//! the denoised video & audio latents to the client!

use crate::{
    adapters::{COORD_CH, ROPE_CH, compute_fourier_rope_4axis, compute_time_features, run_post_adapter, run_pre_adapter},
    config::*,
    cuda_ffi::DevBuf,
    daemon_watch::{ControlWatch, Phase},
    engine::{Magi2Engine, SeqContext},
    f32_to_bf16,
    frame::{read_frame, read_frame_len, FrameSize},
    ring_a2a::RingAllToAll,
    sampler::{step_deltas, step_times, VelocityHistory},
};
use serde::{Deserialize, Serialize};
use std::{
    io::{self, IoSlice, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    time::{Duration, Instant},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SampleRequest {
    pub total_rows: usize,
    pub valid: usize,
    pub video_rows: usize,       // T * H * W
    pub frame0_rows: usize,      // H * W (for first-frame pinning!)
    pub audio_rows: usize,       // A
    pub text_rows: usize,        // total TEXT rows (including pad)
    pub keep_tail_block: usize,  // requested first protected Sol attention tile
    pub steps: usize,            // 16 (or 1 for single-step parity mode!)
    pub single_step_only: bool,  // if true, return raw velocity [total_rows, 64] FP32 from step 0!
    pub has_first_frame: bool,
    pub attn_mode: String,       // must match the resident server's selected attention mode
    pub sol_alpha: f32,
    pub vt: Vec<f32>,            // length steps + 1
    pub at: Vec<f32>,            // length steps + 1
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_steps: Option<Vec<i64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_order: Option<i64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepCacheReport {
    pub approximate: bool,
    pub compute_steps: Vec<i64>,
    pub cache_order: i64,
}

impl SampleRequest {
    fn into_step_cache_report(self) -> Option<StepCacheReport> {
        self.compute_steps.map(|steps| StepCacheReport {
            approximate: steps.len() < self.steps,
            compute_steps: steps,
            cache_order: self.cache_order.unwrap_or(DEFAULT_CACHE_ORDER),
        })
    }
}

#[derive(Serialize)]
struct SampleResponse {
    ok: bool,
    error: Option<String>,
    elapsed_s: f64,
    step_times_s: Vec<f64>,
    out_floats: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    modes: Option<ExecutedModes>,
    #[serde(skip_serializing_if = "Option::is_none")]
    step_cache: Option<StepCacheReport>,
}

impl SampleResponse {
    fn for_job(
        req: SampleRequest, modes: ExecutionModes, elapsed_s: f64, step_times_s: Vec<f64>,
        out_floats: Option<usize>,
    ) -> Self {
        Self {
            ok: out_floats.is_some(),
            error: out_floats.is_none().then(|| "job produced nonfinite activations".into()),
            elapsed_s,
            step_times_s,
            out_floats: out_floats.unwrap_or(0),
            modes: Some(modes.into()),
            step_cache: req.into_step_cache_report(),
        }
    }
}

#[derive(Serialize)]
struct ExecutedModes {
    attention: &'static str,
    projections: &'static str,
    experts: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    quality: Option<&'static str>,
}

impl From<ExecutionModes> for ExecutedModes {
    fn from(modes: ExecutionModes) -> Self {
        Self {
            attention: modes.attention.name(),
            projections: modes.projections.name(),
            experts: modes.experts.name(),
            quality: modes.quality_label(),
        }
    }
}

// Bound each complete ingress/egress exchange, not just idle time between chunks.
const CLIENT_IO_LIMIT: Duration = Duration::from_secs(60);

struct ClientIo<'a> {
    stream: &'a mut TcpStream,
    deadline: Instant,
}

impl<'a> ClientIo<'a> {
    fn new(stream: &'a mut TcpStream) -> Self {
        Self::with_limit(stream, CLIENT_IO_LIMIT)
    }

    fn with_limit(stream: &'a mut TcpStream, limit: Duration) -> Self {
        Self { stream, deadline: Instant::now() + limit }
    }

    fn remaining(&self) -> io::Result<Duration> {
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            Err(io::Error::new(io::ErrorKind::TimedOut, "client exchange deadline expired"))
        } else {
            Ok(remaining)
        }
    }
}

impl Read for ClientIo<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.stream.set_read_timeout(Some(self.remaining()?))?;
        self.stream.read(buf)
    }
}

impl Write for ClientIo<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.stream.set_write_timeout(Some(self.remaining()?))?;
        self.stream.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}

fn write_msg(stream: &mut impl Write, bytes: &[u8]) -> Result<(), String> {
    let len = (bytes.len() as u64).to_le_bytes();
    stream.write_all(&len).map_err(|e| e.to_string())?;
    stream.write_all(bytes).map_err(|e| e.to_string())?;
    Ok(())
}

fn write_client_response(
    stream: &mut TcpStream, mode: &str, response: &SampleResponse, output: Option<&[u8]>,
) -> Result<(), String> {
    let json = serde_json::to_vec(response).map_err(|e| e.to_string())?;
    let mut client = ClientIo::new(stream);
    let response = write_msg(&mut client, &json).and_then(|()| match output {
        Some(bytes) => write_msg(&mut client, bytes),
        None => Ok(()),
    });
    if let Err(error) = response {
        eprintln!("[rank 0 {mode}] Client response not delivered: {error}");
    }
    Ok(())
}

struct ClientJob {
    bytes: Vec<u8>,
    req: SampleRequest,
    input: SampleInput,
    lowered_cutoff_from: Option<usize>,
}

fn receive_client_job(
    stream: &mut TcpStream, mode: &str, world: usize, max_rows: usize, attn: AttentionTier,
) -> Result<Option<ClientJob>, String> {
    let mut frames = client_frames(ClientIo::new(stream), max_rows);
    match read_client_job(&mut frames, world, max_rows, attn) {
        Ok(job) => Ok(Some(job)),
        Err(error) => {
            // Preserve the original refusal and the ingress deadline. Only
            // discard framing that is still aligned and within its own cap.
            frames.drain();
            let response = SampleResponse {
                ok: false, error: Some(error), elapsed_s: 0.0, step_times_s: Vec::new(),
                out_floats: 0, modes: None, step_cache: None,
            };
            write_client_response(stream, mode, &response, None)?;
            Ok(None)
        }
    }
}

const REQUEST_BYTES: usize = 64 * 1024;
const LATENT_CH: usize = 64;
// Normal denoising uses 16 steps; cap the work admitted for a single job.
const MAX_JOB_STEPS: usize = 64;
const DEFAULT_CACHE_ORDER: i64 = 2;

fn tensor_limits(rows: usize, position_width: usize) -> [usize; 4] {
    [rows * LATENT_CH * 4, rows * TEXT_IN_CH * 4, rows * position_width * 4, rows]
}

fn client_frames<R: Read>(stream: R, max_rows: usize) -> JobFrames<R, 5> {
    let [x, text, coords, tags] = tensor_limits(max_rows, COORD_CH);
    JobFrames::new(stream, [REQUEST_BYTES, x, text, coords, tags])
}

// Track the current body so admission can reject a length or a tensor without
// losing the boundary needed to discard the rest of the same request.
struct JobFrames<R, const N: usize> {
    stream: R,
    limits: [usize; N],
    next: usize,
    remaining: Option<usize>,
}

impl<R: Read, const N: usize> JobFrames<R, N> {
    fn new(stream: R, limits: [usize; N]) -> Self {
        Self { stream, limits, next: 0, remaining: Some(0) }
    }

    fn header(&mut self, label: &str, size: FrameSize) -> Result<usize, String> {
        assert_eq!(self.remaining, Some(0));
        self.remaining = None;
        let len = read_frame_len(&mut self.stream, label, FrameSize::AtMost(self.limits[self.next]))?;
        self.next += 1;
        self.remaining = Some(len);
        size.check(label, len as u64)
    }

    fn bytes(&mut self, label: &str, size: FrameSize) -> Result<Vec<u8>, String> {
        let len = self.header(label, size)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).map_err(|_| format!("{label} cannot reserve frame"))?;
        bytes.resize(len, 0);
        self.read_exact(&mut bytes).map_err(|e| format!("{label} body: {e}"))?;
        Ok(bytes)
    }

    fn floats(&mut self, label: &str, size: FrameSize) -> Result<Vec<f32>, String> {
        let len = self.header(label, size)?;
        if len % 4 != 0 {
            return Err(format!("{label} frame length must be a multiple of 4"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len / 4).map_err(|_| format!("{label} cannot reserve frame"))?;
        out.resize(len / 4, 0.0);
        read_float_body(self, label, &mut out)?;
        Ok(out)
    }

    fn drain(&mut self) {
        let mut scratch = [0; 8192];
        while let Some(left) = self.remaining {
            if left > 0 {
                let chunk = left.min(scratch.len());
                if self.read_exact(&mut scratch[..chunk]).is_err() { break }
            } else if self.next == N
                || self.header("refused request", FrameSize::AtMost(self.limits[self.next])).is_err()
            {
                break;
            }
        }
    }
}

impl<R: Read, const N: usize> Read for JobFrames<R, N> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let left = self.remaining.as_mut().expect("frame header read");
        let chunk = bytes.len().min(*left);
        let got = self.stream.read(&mut bytes[..chunk])?;
        *left -= got;
        Ok(got)
    }
}

fn read_request(
    bytes: &[u8],
    world: usize,
    max_rows: usize,
    attn: AttentionTier,
) -> Result<SampleRequest, String> {
    let req: SampleRequest = serde_json::from_slice(bytes).map_err(|e| format!("request JSON: {e}"))?;
    if req.total_rows < world || req.total_rows > max_rows || req.total_rows % world != 0 {
        return Err(format!("total_rows {} must be in {world}..={max_rows} and divisible by {world}", req.total_rows));
    }
    if req.valid == 0 || req.valid > req.total_rows
        || req.video_rows.checked_add(req.audio_rows).is_none_or(|n| n > req.valid)
        || req.frame0_rows > req.video_rows
        || req.keep_tail_block > req.total_rows.div_ceil(SOL_TILE_ROWS)
    {
        return Err("invalid request row geometry".into());
    }
    let min_text = req.total_rows - req.valid;
    let max_text = req.total_rows - req.video_rows - req.audio_rows;
    if !(min_text..=max_text).contains(&req.text_rows) {
        return Err(format!("text_rows must be in {min_text}..={max_text}"));
    }
    if !(1..=MAX_JOB_STEPS).contains(&req.steps) {
        return Err(format!("steps must be in 1..={MAX_JOB_STEPS}"));
    }
    if req.vt.len() != req.steps + 1 || req.at.len() != req.steps + 1 {
        return Err("expected exactly steps + 1 video and audio times".into());
    }
    for (name, times) in [("video", &req.vt), ("audio", &req.at)] {
        if times.iter().any(|&v| !(v * 1000.0).is_finite())
            || times.windows(2).any(|p| !(p[0] - p[1]).is_finite())
        {
            return Err(format!("{name} times must give finite embeddings and deltas"));
        }
    }
    if let Some(steps) = &req.compute_steps {
        if req.single_step_only {
            return Err("compute_steps cannot be combined with single_step_only".into());
        }
        if steps.first() != Some(&0) {
            return Err("compute_steps must start at 0".into());
        }
        if steps.iter().any(|&s| !(0..req.steps as i64).contains(&s)) {
            return Err("compute_steps indices must be in 0..steps".into());
        }
        if steps.windows(2).any(|p| p[0] >= p[1]) {
            return Err("compute_steps must be strictly increasing".into());
        }
    } else if req.cache_order.is_some() {
        return Err("cache_order requires compute_steps".into());
    }
    if req.cache_order.is_some_and(|order| !(0..=2).contains(&order)) {
        return Err("cache_order must be 0, 1, or 2".into());
    }
    let matches = match attn {
        AttentionTier::Exact => req.attn_mode == "exact",
        AttentionTier::ExactFp8 => req.attn_mode == "fp8",
        AttentionTier::SolSparse { alpha } => {
            req.attn_mode == "sol" && (req.sol_alpha * 1000.0).round() == alpha as f32
        }
        AttentionTier::Snap1 | AttentionTier::Snap1Block => false,
    };
    if !matches {
        return Err(format!("request attention mode must match resident {}", attn.label()));
    }
    Ok(req)
}

struct SampleInput {
    x: Vec<f32>,
    text: Vec<f32>,
    positions: Vec<f32>,
    modality: Vec<u8>,
}

fn require_finite(name: &str, values: &[f32]) -> Result<(), String> {
    if let Some(i) = values.iter().position(|v| !v.is_finite()) {
        return Err(format!("nonfinite {name} at element {i}"));
    }
    Ok(())
}

fn finite_bf16(value: f32) -> bool {
    value.is_finite() && f32_to_bf16(value) & 0x7f80 != 0x7f80
}

fn require_bf16_input(name: &str, values: &[f32]) -> Result<(), String> {
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("nonfinite {name} at element {i}"));
        }
        if f32_to_bf16(v) & 0x7f80 == 0x7f80 {
            return Err(format!("{name} rounds to nonfinite BF16 at element {i}"));
        }
    }
    Ok(())
}

fn read_inputs<const N: usize>(
    stream: &mut JobFrames<impl Read, N>,
    rows: usize,
    text_size: FrameSize,
    (position_name, position_width): (&str, usize),
) -> Result<SampleInput, String> {
    let x = stream.floats("latents", FrameSize::Exactly(rows * LATENT_CH * 4))?;
    require_bf16_input("latents", &x)?;
    let text = stream.floats("text", text_size)?;
    let positions = stream.floats(position_name, FrameSize::Exactly(rows * position_width * 4))?;
    let modality = stream.bytes("modality", FrameSize::Exactly(rows))?;
    if modality.iter().any(|&m| usize::from(m) >= NUM_MODALITY) {
        return Err("modality must be video, audio or text".into());
    }
    let texts = modality.iter().filter(|&&m| m == MOD_TEXT).count();
    let expected = texts * TEXT_IN_CH * 4;
    let actual = text.len() * 4;
    if actual != expected {
        return Err(format!("text frame length {actual} does not match expected {expected}"));
    }
    require_bf16_input("text", &text)?;
    Ok(SampleInput { x, text, positions, modality })
}

fn read_client_job(
    stream: &mut JobFrames<impl Read, 5>, world: usize, max_rows: usize, attn: AttentionTier,
) -> Result<ClientJob, String> {
    let mut bytes = stream.bytes("request", FrameSize::AtMost(REQUEST_BYTES))?;
    let mut req = read_request(&bytes, world, max_rows, attn)?;
    let text_size = FrameSize::Exactly(req.text_rows * TEXT_IN_CH * 4);
    let mut input = read_inputs(stream, req.total_rows, text_size, ("coordinates", COORD_CH))?;
    let audio_end = req.video_rows + req.audio_rows;
    let conditioning = &input.modality[audio_end..req.valid];
    if input.modality[..req.video_rows].iter().any(|&m| m != MOD_VIDEO)
        || input.modality[req.video_rows..audio_end].iter().any(|&m| m != MOD_AUDIO)
        || conditioning.iter().skip_while(|&&m| m == MOD_TEXT).any(|&m| m != MOD_VIDEO)
        || input.modality[req.valid..].iter().any(|&m| m != MOD_TEXT)
    {
        return Err("modality does not match the request's video, audio, text or padding counts".into());
    }
    // Compute once before dispatch so a bad position refuses only this job.
    input.positions = compute_fourier_rope_4axis(&input.positions, req.valid)?;
    let mut lowered_cutoff_from = None;
    if matches!(attn, AttentionTier::SolSparse { .. }) {
        // The layout check above admits clip video first and excludes padding.
        // A tile that straddles the boundary must also be protected.
        let latest = if req.video_rows < req.valid {
            req.video_rows / SOL_TILE_ROWS
        } else {
            req.valid.div_ceil(SOL_TILE_ROWS)
        };
        let requested = req.keep_tail_block;
        if requested > latest {
            req.keep_tail_block = latest;
            // Each worker builds its context from this same admitted cutoff.
            bytes = serde_json::to_vec(&req).map_err(|e| format!("cannot encode admitted Sol request: {e}"))?;
            lowered_cutoff_from = Some(requested);
        }
    }
    Ok(ClientJob { bytes, req, input, lowered_cutoff_from })
}

fn f32_to_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len() * 4) }
}

fn f32_to_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    // All bit patterns are valid f32. Borrow the existing aligned storage.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len() * 4) }
}

fn read_float_body(stream: &mut impl Read, label: &str, out: &mut [f32]) -> Result<(), String> {
    stream.read_exact(f32_to_bytes_mut(out)).map_err(|e| format!("{label} body: {e}"))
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
        rope_dim: ROPE_CH,
    })
}

// Version 5 binds the projection mode in addition to requiring step-plan support.
const CONTROL_VERSION: u8 = 5;
// Rank packs are large; a worker may reach its greeting before other ranks finish loading.
const CONTROL_HELLO_LIMIT: Duration = Duration::from_secs(180);

pub type RingInstance = [u8; 16];

/// Bind the daemon to its RDMA peers before any rank starts loading weights.
pub fn exchange_ring_instance(ring: &mut RingAllToAll, rank: usize) -> Result<RingInstance, String> {
    let mut tag = RingInstance::default();
    if rank == 0 {
        // Send the reserved all-zero tag on RNG failure so peers can also fail
        // startup, rather than leaving them in the first collective.
        if std::fs::File::open("/dev/urandom").and_then(|mut rng| rng.read_exact(&mut tag)).is_err() {
            tag.fill(0);
        }
    }
    let mut received = [RingInstance::default(); 4];
    let [r0, r1, r2, r3] = &mut received;
    ring.all_to_all(&[tag.as_slice(); 4], &mut [r0, r1, r2, r3]);

    let tag = received[0];
    if tag == RingInstance::default() {
        return Err("RDMA ring instance exchange did not receive a rank 0 tag".into());
    }
    Ok(tag)
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ControlHello<'a> {
    version: u8,
    rank: usize,
    world: usize,
    ring_instance: RingInstance,
    source: &'a str,
    attention: &'a str,
    sol_alpha_millis: Option<u32>,
    projections: &'a str,
    experts: &'a str,
    max_rows: usize,
}

impl ControlHello<'_> {
    fn verify(&self, rank: usize, bytes: &[u8]) -> Result<(), String> {
        #[derive(Deserialize)]
        struct GreetingVersion {
            version: u8,
        }

        let invalid = |_| format!("invalid control greeting from expected rank {rank}");
        // Check the version before decoding fields that are absent from older greetings.
        let GreetingVersion { version } = serde_json::from_slice(bytes).map_err(invalid)?;
        if version != self.version {
            return Err(format!("control rank {rank}: protocol version mismatch (expected {}, got {version})", self.version));
        }
        let peer: ControlHello<'_> = serde_json::from_slice(bytes).map_err(invalid)?;
        let difference = if peer.rank != rank {
            return Err(format!("expected control rank {rank}, got rank {}", peer.rank));
        } else if peer.world != self.world {
            "world size"
        } else if peer.ring_instance != self.ring_instance {
            "RDMA ring"
        } else if peer.source != self.source {
            "source checksum list"
        } else if peer.attention != self.attention || peer.sol_alpha_millis != self.sol_alpha_millis {
            "attention mode"
        } else if peer.projections != self.projections {
            "projection mode"
        } else if peer.experts != self.experts {
            "expert mode"
        } else if peer.max_rows != self.max_rows {
            "row limit"
        } else {
            return Ok(());
        };
        Err(format!("control rank {rank}: {difference} mismatch"))
    }
}

fn read_control_hello(stream: &mut TcpStream, local: &ControlHello<'_>, rank: usize) -> Result<(), String> {
    let bytes = read_frame(&mut ClientIo::with_limit(stream, CONTROL_HELLO_LIMIT), "control greeting", FrameSize::AtMost(512))
        .map_err(|error| format!("control rank {rank}: {error}"))?;
    local.verify(rank, &bytes)?;
    stream.set_read_timeout(None).map_err(|error| format!("control rank {rank}: {error}"))
}

fn write_control_hello(stream: &mut TcpStream, hello: &[u8], rank: usize) -> Result<(), String> {
    write_msg(&mut ClientIo::with_limit(stream, CONTROL_HELLO_LIMIT), hello)
        .map_err(|error| format!("control rank {rank}: {error}"))?;
    stream.set_write_timeout(None).map_err(|error| format!("control rank {rank}: {error}"))
}

fn verify_workers(workers: &mut [TcpStream], local: &ControlHello<'_>, hello: &[u8]) -> Result<(), String> {
    // All workers send first; acknowledge none until all match. Closing the
    // sockets on failure wakes every worker waiting for the coordinator.
    for (i, worker) in workers.iter_mut().enumerate() {
        read_control_hello(worker, local, i + 1)?;
    }
    for (i, worker) in workers.iter_mut().enumerate() {
        write_control_hello(worker, hello, i + 1)?;
    }
    Ok(())
}

struct WatchedControl<'a>(&'a mut TcpStream, &'a ControlWatch);

impl Read for WatchedControl<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.0.read(buf)?;
        if n != 0 {
            self.1.transfer_progress();
        }
        Ok(n)
    }
}

impl Write for WatchedControl<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.0.write(&buf[..buf.len().min(CONTROL_CHUNK)])?;
        if n != 0 {
            self.1.transfer_progress();
        }
        Ok(n)
    }

    fn write_vectored(&mut self, bufs: &[IoSlice<'_>]) -> io::Result<usize> {
        debug_assert!(bufs.iter().map(|b| b.len()).sum::<usize>() <= CONTROL_CHUNK);
        let n = self.0.write_vectored(bufs)?;
        if n != 0 {
            self.1.transfer_progress();
        }
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

// One blocking call per rank per turn; even a short call yields to the next
// rank. Requires at least 1 Mbit/s of sustained progress per control connection
// (see README). Proportional stripes keep short and long slices near the same
// fraction instead of sending short slices into the first collective early.
const CONTROL_CHUNK: usize = 16 * 1024;

fn control_stripes(
    streams: &mut [TcpStream], watch: &ControlWatch, largest: usize,
    len: impl Fn(usize) -> usize,
    mut transfer: impl FnMut(usize, &mut WatchedControl<'_>, std::ops::Range<usize>) -> io::Result<usize>,
) -> Result<(), String> {
    let stripes = largest.div_ceil(CONTROL_CHUNK);
    let mut offsets = vec![0; streams.len()];
    for stripe in 0..stripes {
        loop {
            let mut pending = false;
            for (i, (stream, offset)) in streams.iter_mut().zip(&mut offsets).enumerate() {
                let end = len(i) * (stripe + 1) / stripes;
                if *offset == end {
                    continue;
                }
                match transfer(i, &mut WatchedControl(stream, watch), *offset..end) {
                    Ok(0) => return Err(format!("control rank {}: connection stopped transferring job data", i + 1)),
                    Ok(n) => *offset += n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => return Err(format!("control rank {}: {e}", i + 1)),
                }
                pending |= *offset < end;
            }
            if !pending {
                break;
            }
        }
    }
    Ok(())
}

struct DispatchFrames<'a>([&'a [u8]; 5]);

impl DispatchFrames<'_> {
    fn wire_len(&self) -> usize {
        self.0.iter().map(|b| 8 + b.len()).sum()
    }

    fn write_piece(&self, stream: &mut WatchedControl<'_>, range: std::ops::Range<usize>) -> io::Result<usize> {
        let prefixes = self.0.map(|body| (body.len() as u64).to_le_bytes());
        let mut offset = 0;
        // A stripe can span any number of prefixes, empty frames and bodies.
        // Vectored I/O sends their original bytes with one call and no copy.
        let bufs: [IoSlice<'_>; 10] = std::array::from_fn(|i| {
            let bytes = if i % 2 == 0 { prefixes[i / 2].as_slice() } else { self.0[i / 2] };
            let start = range.start.saturating_sub(offset).min(bytes.len());
            let end = range.end.saturating_sub(offset).min(bytes.len());
            offset += bytes.len();
            IoSlice::new(&bytes[start..end])
        });
        stream.write_vectored(&bufs)
    }
}

fn dispatch_job(workers: &mut [TcpStream], watch: &ControlWatch, frames: &[DispatchFrames<'_>]) -> Result<(), String> {
    let largest = frames.iter().map(DispatchFrames::wire_len).max().unwrap_or(0);
    control_stripes(workers, watch, largest, |i| frames[i].wire_len(), |i, stream, range| {
        frames[i].write_piece(stream, range)
    })
}

fn gather_job(workers: &mut [TcpStream], watch: &ControlWatch, local_floats: usize, out: &mut [f32]) -> Result<(), String> {
    let size = local_floats * size_of::<f32>();
    for (i, stream) in workers.iter_mut().enumerate() {
        read_frame_len(&mut WatchedControl(stream, watch), "worker output", FrameSize::Exactly(size))
            .map_err(|e| format!("control rank {}: {e}", i + 1))?;
    }
    let bytes = f32_to_bytes_mut(out);
    control_stripes(workers, watch, size, |_| size, |i, stream, range| {
        let rank_bytes = &mut bytes[i * size..(i + 1) * size];
        stream.read(&mut rank_bytes[range])
    })?;
    require_finite("worker output", out)
}

fn read_worker_request(ctrl: &mut TcpStream, watch: &ControlWatch) -> Result<Vec<u8>, String> {
    let mut first = [0];
    // Only the wait for the first byte is idle; a partial prefix is active.
    ctrl.read_exact(&mut first).map_err(|e| format!("worker request length: {e}"))?;
    watch.enter(Phase::Receive, 0);
    read_frame(&mut first.as_slice().chain(WatchedControl(ctrl, watch)), "worker request", FrameSize::AtMost(REQUEST_BYTES))
}

/// Run the persistent daemon on Rank 0 (coordinator) or Ranks 1..W-1 (workers).
/// The listener accepts jobs on rank 0 and the control connection on workers.
pub fn run_daemon(
    engine: &mut Magi2Engine,
    listener: TcpListener,
    worker_addrs: &[SocketAddr],
    max_rows: usize,
    source: &str,
    ring_instance: RingInstance,
) {
    let rank = engine.weights.plan.rank;
    let watch = ControlWatch::new();
    watch.enter(Phase::Startup, 0);
    if let Err(error) = run_daemon_inner(engine, listener, worker_addrs, max_rows, source, ring_instance, &watch) {
        watch.fail(rank, error);
    }
}

fn run_daemon_inner(
    engine: &mut Magi2Engine,
    listener: TcpListener,
    worker_addrs: &[SocketAddr],
    max_rows: usize,
    source: &str,
    ring_instance: RingInstance,
    watch: &ControlWatch,
) -> Result<(), String> {
    let rank = engine.weights.plan.rank;
    let world = engine.weights.plan.world_size;
    let modes = engine.modes();
    let mode = modes.to_string();
    let local = ControlHello {
        version: CONTROL_VERSION, rank, world, ring_instance, source, max_rows,
        attention: modes.attention.name(),
        projections: modes.projections.name(),
        experts: modes.experts.name(),
        sol_alpha_millis: match modes.attention {
            AttentionTier::SolSparse { alpha } => Some(alpha),
            _ => None,
        },
    };
    let hello = serde_json::to_vec(&local).map_err(|error| format!("encode control greeting: {error}"))?;

    if rank == 0 {
        // Connect persistent TCP control channels to workers 1..world-1
        let mut workers: Vec<TcpStream> = Vec::new();
        for (index, addr) in worker_addrs.iter().enumerate() {
            let worker_rank = index + 1;
            println!("[rank 0 {mode}] Connecting control channel to rank {worker_rank}");
            // The workers reserve their listeners before loading model
            // weights; the kernel can accept one queued connection per worker.
            let stream = TcpStream::connect_timeout(addr, Duration::from_secs(5))
                .map_err(|e| format!("connect control channel to rank {worker_rank}: {e}"))?;
            let _ = stream.set_nodelay(true);
            workers.push(stream);
        }
        verify_workers(&mut workers, &local, &hello)?;
        watch.start(rank, 1, &workers)?;
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        println!("[rank 0 {mode}] All {world} ranks ready; listening for jobs on port {port}");
        watch.enter(Phase::Idle, 0);
        for incoming in listener.incoming() {
            let mut stream = incoming.map_err(|e| e.to_string())?;
            let _ = stream.set_nodelay(true);
            let Some(ClientJob { bytes: req_bytes, req, input, lowered_cutoff_from }) =
                receive_client_job(&mut stream, &mode, world, max_rows, modes.attention)?
            else {
                continue;
            };
            watch.enter(Phase::Dispatch, 0);
            if let Some(requested) = lowered_cutoff_from {
                println!("[rank 0 sol] keep_tail_block requested={requested} used={}", req.keep_tail_block);
            }
            let SampleInput { x: x_all, text: mut text_all, positions: rope_all, modality: mod_all } = input;
            let t_job = Instant::now();

            // Broadcast request & rank-local slices to workers 1..world-1
            let lr = req.total_rows / world;
            let mut text_offsets = vec![0usize; world + 1];
            for r in 0..world {
                let cnt = mod_all[r * lr..(r + 1) * lr].iter().filter(|&&m| m == MOD_TEXT).count();
                text_offsets[r + 1] = text_offsets[r] + cnt;
            }

            let frames: Vec<_> = (1..world).map(|r| DispatchFrames([
                &req_bytes,
                f32_to_bytes(&x_all[r * lr * LATENT_CH..(r + 1) * lr * LATENT_CH]),
                f32_to_bytes(&text_all[text_offsets[r] * TEXT_IN_CH..text_offsets[r + 1] * TEXT_IN_CH]),
                f32_to_bytes(&rope_all[r * lr * ROPE_CH..(r + 1) * lr * ROPE_CH]),
                &mod_all[r * lr..(r + 1) * lr],
            ])).collect();
            dispatch_job(&mut workers, watch, &frames)?;
            drop(frames);

            watch.enter(Phase::Context, 0);
            // Local Rank 0 slices
            let mut x_local = x_all;
            x_local.truncate(lr * LATENT_CH);
            text_all.truncate(text_offsets[1] * TEXT_IN_CH);
            text_all.shrink_to_fit();
            let mod_local = &mod_all[0..lr];
            let ctx = build_modality_ctx(mod_local, &rope_all[..lr * ROPE_CH], req.total_rows, req.valid, req.keep_tail_block)?;
            println!("[rank 0 {mode}] rows(video,audio,text)={:?}; {}", ctx.sizes, engine.projection_report(ctx.sizes));
            drop(rope_all);

            let (output, step_times) = run_local_job(
                engine, &req, &ctx, 0, x_local, &text_all, mod_local, &mode, watch,
            )?;
            watch.within_step(Phase::Cleanup);
            drop(ctx);
            drop(text_all);
            drop(mod_all);
            drop(req_bytes);
            let Some(mut full_out) = output else {
                let response = SampleResponse::for_job(req, modes, t_job.elapsed().as_secs_f64(), step_times, None);
                watch.enter(Phase::Response, 0);
                write_client_response(&mut stream, &mode, &response, None)?;
                drop(stream);
                watch.enter(Phase::Idle, 0);
                continue;
            };

            watch.enter(Phase::Gather, 0);
            // All ranks agreed that the last step succeeded. Only now read
            // worker outputs; on numerical failure workers send no output.
            full_out.resize(req.total_rows * LATENT_CH, 0.0);
            gather_job(&mut workers, watch, lr * LATENT_CH, &mut full_out[lr * LATENT_CH..])?;

            let resp = SampleResponse::for_job(req, modes, t_job.elapsed().as_secs_f64(), step_times, Some(full_out.len()));
            watch.enter(Phase::Response, 0);
            write_client_response(&mut stream, &mode, &resp, Some(f32_to_bytes(&full_out)))?;
            drop(stream);
            drop(full_out);
            watch.enter(Phase::Idle, 0);
        }
        Ok(())
    } else {
        // Worker ranks 1..world-1
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        println!("[rank {rank} {mode}] Listening for rank 0 control channel on port {port}");
        let (mut ctrl, _) = listener.accept().map_err(|e| e.to_string())?;
        let _ = ctrl.set_nodelay(true);
        write_control_hello(&mut ctrl, &hello, 0)?;
        read_control_hello(&mut ctrl, &local, 0)?;
        watch.start(rank, 0, std::slice::from_ref(&ctrl))?;
        println!("[rank {rank} {mode}] Control channel connected; ready for jobs");
        watch.enter(Phase::Idle, 0);
        loop {
            let req_bytes = read_worker_request(&mut ctrl, watch)?;
            let req = read_request(&req_bytes, world, max_rows, modes.attention)?;
            let lr = req.total_rows / world;
            let text_size = FrameSize::AtMost(req.text_rows.min(lr) * TEXT_IN_CH * 4);
            let SampleInput { x: x_local, text: text_local, positions: rope_local, modality: mod_local } =
                read_inputs(&mut JobFrames::new(WatchedControl(&mut ctrl, watch), tensor_limits(lr, ROPE_CH)), lr, text_size, ("RoPE", ROPE_CH))?;
            watch.enter(Phase::Context, 0);
            let row_start = rank * lr;
            let ctx = build_modality_ctx(&mod_local, &rope_local, req.total_rows, req.valid, req.keep_tail_block)?;
            println!("[rank {rank} {mode}] rows(video,audio,text)={:?}; {}", ctx.sizes, engine.projection_report(ctx.sizes));

            drop(rope_local);
            let (output, _) = run_local_job(
                engine, &req, &ctx, row_start, x_local, &text_local, &mod_local, &mode, watch,
            )?;
            watch.within_step(Phase::Cleanup);
            drop(ctx);
            drop(text_local);
            drop(mod_local);
            drop(req_bytes);
            if let Some(output) = output {
                watch.enter(Phase::WorkerOutput, 0);
                write_msg(&mut WatchedControl(&mut ctrl, watch), f32_to_bytes(&output))?;
            }
            watch.enter(Phase::Idle, 0);
        }
    }
}

fn latents_are_valid(x: &[f32], req: &SampleRequest, step: usize) -> bool {
    if step + 1 == req.steps {
        x.iter().all(|v| v.is_finite())
    } else {
        x.iter().copied().all(finite_bf16)
    }
}

type StepWord = [u8; size_of::<u32>()];

fn exchange_step_failure(
    failed: bool, exchange: impl FnOnce(&StepWord, &mut [StepWord; 4]),
) -> bool {
    let word = u32::from(failed).to_le_bytes();
    let mut received = [StepWord::default(); 4];
    exchange(&word, &mut received);
    received.into_iter().any(|status| u32::from_le_bytes(status) != 0)
}

fn run_local_job(
    engine: &mut Magi2Engine, req: &SampleRequest, ctx: &SeqContext,
    row_start: usize, x: Vec<f32>, text: &[f32], modality: &[u8], mode: &str, watch: &ControlWatch,
) -> Result<(Option<Vec<f32>>, Vec<f64>), String> {
    let lr = ctx.local_rows;
    let valid_lim = req.valid.saturating_sub(row_start).min(lr);
    let mut step_times = Vec::new();
    watch.enter(Phase::Update, 1);
    let output = denoise_local(
        req, row_start, x, engine,
        |engine, x, step| {
            watch.within_step(Phase::PreAdapter);
            let tf = compute_time_features(&build_local_raw_t(req, row_start, lr, step), valid_lim);
            run_pre_adapter(
                engine.weights.adapters, x, text, modality, &tf, ctx.perm_dev.ptr.cast(),
                engine.ws.hidden_b.ptr, engine.ws.hidden_a.ptr,
            )?;
            // Even a rank with a bad route executes every collective. Once
            // the layers are done, it may skip purely local output work.
            watch.within_step(Phase::Layers);
            if engine.run_job_layers(ctx, || watch.layer_complete())? {
                return Ok(None);
            }
            watch.within_step(Phase::PostAdapter);
            let output = run_post_adapter(
                engine.weights.adapters, modality, ctx.inv_perm_dev.ptr.cast(),
                engine.ws.hidden_a.ptr, engine.ws.hidden_b.ptr, engine.ws.x_wide_slab_f32.ptr.cast(),
            )?;
            watch.within_step(Phase::Update);
            Ok(Some(output))
        },
        |engine, failed| {
            watch.within_step(Phase::Status);
            exchange_step_failure(failed, |word, received| {
                let [r0, r1, r2, r3] = received;
                engine.ring.all_to_all(&[word.as_slice(); 4], &mut [r0, r1, r2, r3]);
            })
        },
        |step, computed, start, continues| {
            if row_start == 0 {
                let elapsed = start.elapsed().as_secs_f64();
                step_times.push(elapsed);
                let tag = if computed { "" } else { " [approximate]" };
                println!("[rank 0 {mode}] step {}/{} in {elapsed:.2}s{tag}", step + 1,
                    if req.single_step_only { 1 } else { req.steps });
            }
            if continues {
                watch.enter(Phase::Update, step + 2);
            }
        },
    )?;
    Ok((output, step_times))
}

/// The same validated plan drives all ranks. Even skipped steps exchange the
/// numerical status before any rank can enter the next layer collective.
fn denoise_local<T>(
    req: &SampleRequest,
    row_start: usize,
    mut x: Vec<f32>,
    state: &mut T,
    mut compute: impl FnMut(&mut T, &[f32], usize) -> Result<Option<Vec<f32>>, String>,
    mut exchange_failure: impl FnMut(&mut T, bool) -> bool,
    mut observe_step: impl FnMut(usize, bool, Instant, bool),
) -> Result<Option<Vec<f32>>, String> {
    let plan = req.compute_steps.as_deref().filter(|s| s.len() < req.steps);
    let mut history = plan.map(|_| VelocityHistory::new(req.cache_order.unwrap_or(DEFAULT_CACHE_ORDER) as usize));
    let mut next = 0;
    let count = if req.single_step_only { 1 } else { req.steps };
    for step in 0..count {
        let start = Instant::now();
        let computed = plan.is_none_or(|s| s.get(next) == Some(&(step as i64)));
        let failed = if computed {
            match compute(state, &x, step)? {
                Some(vel) if vel.iter().all(|v| v.is_finite()) => {
                    if req.single_step_only {
                        x = vel;
                        false
                    } else {
                        apply_euler_local(&mut x, |_, i| vel[i], req, row_start, step);
                        let valid = latents_are_valid(&x, req, step);
                        if let Some(history) = &mut history {
                            history.record(step_times(&req.vt, &req.at, step), vel);
                            next += 1;
                        }
                        !valid
                    }
                }
                _ => true,
            }
        } else {
            let predict = history.as_ref().unwrap().at(step_times(&req.vt, &req.at, step));
            apply_euler_local(&mut x, predict, req, row_start, step);
            // Any nonfinite prediction also makes its update nonfinite, even for zero delta.
            !latents_are_valid(&x, req, step)
        };
        let failed = exchange_failure(state, failed);
        observe_step(step, computed, start, !failed && step + 1 < count);
        if failed {
            return Ok(None);
        }
    }
    Ok(Some(x))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daemon_watch::poll_control_close;
    use std::{net::{Ipv4Addr, Shutdown}, os::fd::AsRawFd};

    fn listener() -> TcpListener {
        TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap()
    }

    fn connect(listener: &TcpListener) -> TcpStream {
        TcpStream::connect(listener.local_addr().unwrap()).unwrap()
    }

    #[test]
    fn control_monitor_detects_peer_close_without_consuming_buffered_data() {
        let listener = listener();
        let mut peer = connect(&listener);
        let (mut stream, _) = listener.accept().unwrap();
        peer.write_all(b"frame").unwrap();
        let mut fds = [libc::pollfd { fd: stream.as_raw_fd(), events: libc::POLLRDHUP, revents: 0 }];
        assert_eq!(unsafe { libc::poll(fds.as_mut_ptr(), 1, 0) }, 0);
        peer.shutdown(Shutdown::Write).unwrap();
        assert_eq!(poll_control_close(&mut fds, 1500).unwrap(), Some(0));
        let mut data = [0; 5];
        stream.read_exact(&mut data).unwrap();
        assert_eq!(&data, b"frame");
    }

    fn greeting(rank: usize) -> ControlHello<'static> {
        ControlHello {
            version: CONTROL_VERSION, rank, world: 4, ring_instance: [1; 16],
            source: "71c51730a7e9efc0218868cc5175ffbb61921174c916710a51589836726f42c5",
            attention: "exact", sol_alpha_millis: None, projections: "exact", experts: "exact", max_rows: 65_472,
        }
    }

    #[test]
    fn acknowledges_workers_only_when_every_endpoint_matches() {
        for (different_ring, swapped_rank, projections, expected_error) in [
            (false, false, "exact", None),
            (false, true, "exact", Some("expected control rank 2, got rank 3")),
            (true, false, "exact", Some("control rank 2: RDMA ring mismatch")),
            (false, false, "fp8", Some("control rank 2: projection mode mismatch")),
        ] {
            let listener = listener();
            let mut peers = [connect(&listener), connect(&listener), connect(&listener)];
            let mut workers: Vec<_> = (0..3).map(|_| listener.accept().unwrap().0).collect();
            for (i, stream) in peers.iter_mut().enumerate() {
                let mut worker = greeting(i + 1);
                if i == 1 {
                    if different_ring {
                        worker.ring_instance = [2; 16];
                    }
                    worker.projections = projections;
                }
                write_control_hello(stream, &serde_json::to_vec(&worker).unwrap(), 0).unwrap();
            }
            if swapped_rank {
                workers.swap(1, 2);
            }
            let coordinator = greeting(0);
            let hello = serde_json::to_vec(&coordinator).unwrap();
            let result = verify_workers(&mut workers, &coordinator, &hello);
            if let Some(expected_error) = expected_error {
                assert_eq!(result.unwrap_err(), expected_error);
                drop(workers);
                for mut peer in peers {
                    peer.set_read_timeout(Some(TEST_DEADLINE)).unwrap();
                    match peer.read(&mut [0]) {
                        Ok(0) => (),
                        Err(error) if error.kind() == io::ErrorKind::ConnectionReset => (),
                        other => panic!("worker received data or stayed connected on mismatch: {other:?}"),
                    }
                }
            } else {
                result.unwrap();
                for (i, mut peer) in peers.into_iter().enumerate() {
                    read_control_hello(&mut peer, &greeting(i + 1), 0).unwrap();
                }
            }
        }
    }

    #[test]
    fn greeting_from_a_different_ring_is_refused() {
        let local = greeting(0);
        let other_ring_worker = ControlHello { ring_instance: [2; 16], ..greeting(1) };
        let bytes = serde_json::to_vec(&other_ring_worker).unwrap();
        assert_eq!(local.verify(1, &bytes), Err("control rank 1: RDMA ring mismatch".into()));

        let mut missing_tag = serde_json::to_value(greeting(1)).unwrap();
        missing_tag.as_object_mut().unwrap().remove("ring_instance");
        assert_eq!(
            local.verify(1, &serde_json::to_vec(&missing_tag).unwrap()),
            Err("invalid control greeting from expected rank 1".into()),
        );
    }

    #[test]
    fn refuses_legacy_control_greetings_by_version() {
        let v3 = br#"{"version":3,"rank":1,"world":4,"ring_instance":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],"source":"71c51730a7e9efc0218868cc5175ffbb61921174c916710a51589836726f42c5","attention":"exact","sol_alpha_millis":null,"experts":"exact (W4A16)","max_rows":65472}"#;
        let v4 = br#"{"version":4,"rank":1,"world":4,"ring_instance":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],"source":"71c51730a7e9efc0218868cc5175ffbb61921174c916710a51589836726f42c5","attention":"exact","sol_alpha_millis":null,"experts":"exact (W4A16)","max_rows":65472}"#;
        assert_eq!(greeting(0).verify(1, v3), Err("control rank 1: protocol version mismatch (expected 5, got 3)".into()));
        assert_eq!(greeting(0).verify(1, v4), Err("control rank 1: protocol version mismatch (expected 5, got 4)".into()));
    }

    #[test]
    fn greeting_binds_all_deployment_fields() {
        let local = greeting(0);
        let mut received = greeting(1);
        let verify = |peer| local.verify(1, &serde_json::to_vec(&peer).unwrap());
        assert_eq!(verify(received), Ok(()));
        for (field, peer) in [
            ("world size", ControlHello { world: 1, ..received }),
            ("source checksum list", ControlHello { source: "different", ..received }),
            ("attention mode", ControlHello { attention: "fp8", ..received }),
            ("expert mode", ControlHello { experts: "int8", ..received }),
            ("row limit", ControlHello { max_rows: 4, ..received }),
        ] {
            assert_eq!(verify(peer), Err(format!("control rank 1: {field} mismatch")));
        }
        received.attention = "sol";
        received.sol_alpha_millis = Some(900);
        let expected = ControlHello { sol_alpha_millis: Some(1000), ..received };
        assert_eq!(expected.verify(1, &serde_json::to_vec(&received).unwrap()), Err("control rank 1: attention mode mismatch".into()));
    }

    #[test]
    fn response_json_reports_step_plan_and_resident_modes_together() {
        for (modes, expected) in [
            (ExecutionModes::default(), serde_json::json!({
                "attention": "exact", "projections": "exact", "experts": "exact",
            })),
            (ExecutionModes { experts: ExpertTier::Int8, ..ExecutionModes::default() }, serde_json::json!({
                "attention": "exact", "projections": "exact", "experts": "int8",
                "quality": "approximate, quality not proven",
            })),
            (ExecutionModes { attention: AttentionTier::ExactFp8, ..ExecutionModes::default() }, serde_json::json!({
                "attention": "fp8", "projections": "exact", "experts": "exact",
                "quality": "approximate, quality not proven",
            })),
            (ExecutionModes { projections: ProjectionTier::Fp8, ..ExecutionModes::default() }, serde_json::json!({
                "attention": "exact", "projections": "fp8", "experts": "exact",
                "quality": "approximate, quality not proven",
            })),
            (ExecutionModes { attention: AttentionTier::ExactFp8, projections: ProjectionTier::Fp8, ..ExecutionModes::default() }, serde_json::json!({
                "attention": "fp8", "projections": "fp8", "experts": "exact",
                "quality": "approximate, quality not proven",
            })),
        ] {
            let req = SampleRequest {
                attn_mode: expected["attention"].as_str().unwrap().into(),
                compute_steps: Some(vec![0, 2]),
                ..four_step_request()
            };
            let req = read_request(&serde_json::to_vec(&req).unwrap(), 4, 4, modes.attention).unwrap();
            let response = SampleResponse::for_job(req, modes, 4.0, vec![1.0; 4], Some(256));
            let json = serde_json::to_value(response).unwrap();
            assert_eq!(json["modes"], expected);
            assert_eq!(json["step_cache"], serde_json::json!({
                "approximate": true, "compute_steps": [0, 2], "cache_order": 2,
            }));
        }
    }

    #[test]
    fn refuses_different_or_retired_client_attention_before_reading_tensors() {
        for (request_mode, resident, expected) in [
            ("fp8", AttentionTier::Exact, "request attention mode must match resident exact"),
            ("exact-fp8", AttentionTier::ExactFp8, "request attention mode must match resident fp8 (approximate, quality not proven)"),
        ] {
            let mut frames = Vec::new();
            let request = SampleRequest { attn_mode: request_mode.into(), ..sample_request() };
            write_msg(&mut frames, &serde_json::to_vec(&request).unwrap()).unwrap();
            let result = read_client_job(&mut client_frames(frames.as_slice(), 4), 4, 4, resident);
            assert_eq!(result.err().unwrap(), expected);
        }
    }

    #[test]
    fn validates_step_count_before_reading_tensors() {
        for steps in [0, 1, 64, 65] {
            let req = SampleRequest { steps, at: vec![0.0; steps + 1], vt: vec![0.0; steps + 1], ..sample_request() };
            let mut frames = Vec::new();
            write_msg(&mut frames, &serde_json::to_vec(&req).unwrap()).unwrap();
            let error = read_client_job(&mut client_frames(frames.as_slice(), 4), 4, 4, AttentionTier::Exact).err().unwrap();
            if matches!(steps, 0 | 65) {
                assert_eq!(error, "steps must be in 1..=64");
            } else {
                assert!(error.starts_with("latents length: "), "{error}");
            }
        }
    }

    #[test]
    fn client_text_count_is_checked_before_tensor_frames() {
        for (text_rows, admitted) in [(0, false), (1, true), (2, true), (3, false)] {
            let req = SampleRequest { text_rows, ..sample_request() };
            let mut frames = Vec::new();
            write_msg(&mut frames, &serde_json::to_vec(&req).unwrap()).unwrap();
            let error = read_client_job(&mut client_frames(frames.as_slice(), 4), 4, 4, AttentionTier::Exact).err().unwrap();
            if admitted {
                assert!(error.starts_with("latents length:"), "{error}");
            } else {
                assert_eq!(error, "text_rows must be in 1..=2");
            }
        }
    }

    #[test]
    fn client_text_frame_must_match_declared_count_before_body() {
        let req = sample_request();
        for (length, expected) in [
            (40_956u64, "text frame length 40956 does not match expected 40960"),
            (40_960, "text body:"),
            (40_964, "text frame length 40964 does not match expected 40960"),
        ] {
            let mut frames = Vec::new();
            write_msg(&mut frames, &serde_json::to_vec(&req).unwrap()).unwrap();
            write_msg(&mut frames, &[0; 1024]).unwrap();
            frames.extend_from_slice(&length.to_le_bytes());
            let error = read_client_job(&mut client_frames(frames.as_slice(), 4), 4, 4, AttentionTier::Exact).err().unwrap();
            if length == 40_960 {
                assert!(error.starts_with(expected), "{error}");
            } else {
                assert_eq!(error, expected);
            }
        }
    }

    fn assert_write_first_refusal(early: bool, expected_json: &[u8]) {
        let listener = listener();
        std::thread::scope(|scope| {
            let server = scope.spawn(|| {
                let (mut stream, _) = listener.accept().unwrap();
                assert!(receive_client_job(&mut stream, "test", 4, 512, AttentionTier::Exact).unwrap().is_none());
            });
            let mut peer = connect(&listener);
            peer.set_write_timeout(Some(TEST_DEADLINE)).unwrap();
            peer.set_read_timeout(Some(TEST_DEADLINE)).unwrap();
            let req = SampleRequest {
                total_rows: 512, valid: 512, text_rows: 510, steps: if early { 0 } else { 1 },
                ..sample_request()
            };
            write_msg(&mut peer, &serde_json::to_vec(&req).unwrap()).unwrap();
            let mut latents = vec![0.0; 512 * LATENT_CH];
            if !early {
                latents[0] = f32::NAN;
            }
            write_msg(&mut peer, f32_to_bytes(&latents)).unwrap();
            write_msg(&mut peer, &vec![0; 510 * TEXT_IN_CH * 4]).unwrap();
            write_msg(&mut peer, &vec![0; 512 * COORD_CH * 4]).unwrap();
            let mut tags = vec![MOD_TEXT; 512];
            tags[..2].copy_from_slice(&[MOD_VIDEO, MOD_AUDIO]);
            write_msg(&mut peer, &tags).unwrap();

            let json = read_frame(&mut peer, "response", FrameSize::AtMost(1024)).unwrap();
            assert_eq!(json, expected_json);
            assert_eq!(peer.read(&mut [0]).unwrap(), 0, "expected orderly EOF");
            server.join().unwrap();
        });
    }

    #[test]
    fn write_first_client_receives_early_refusal() {
        assert_write_first_refusal(
            true,
            br#"{"ok":false,"error":"steps must be in 1..=64","elapsed_s":0.0,"step_times_s":[],"out_floats":0}"#,
        );
    }

    #[test]
    fn write_first_client_receives_late_refusal() {
        assert_write_first_refusal(
            false,
            br#"{"ok":false,"error":"nonfinite latents at element 0","elapsed_s":0.0,"step_times_s":[],"out_floats":0}"#,
        );
    }

    const STALLED_LIMIT: Duration = Duration::from_millis(600);
    const HEALTHY_LIMIT: Duration = Duration::from_secs(3);
    const TEST_DEADLINE: Duration = Duration::from_secs(20);

    fn watchdog_child(test: &str, variable: &str, case: &str) -> std::process::Output {
        use std::process::{Command, Stdio};
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"])
            .env(variable, case)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn().unwrap();
        let deadline = Instant::now() + TEST_DEADLINE;
        while child.try_wait().unwrap().is_none() {
            if Instant::now() >= deadline {
                child.kill().unwrap();
                let output = child.wait_with_output().unwrap();
                panic!("{case} exceeded test deadline: {}", String::from_utf8_lossy(&output.stderr));
            }
            std::thread::park_timeout(Duration::from_millis(20));
        }
        child.wait_with_output().unwrap()
    }

    // Subprocess: the real monitor uses _exit, including with another thread blocked.
    #[test]
    fn control_watchdog_child() {
        let Ok(case) = std::env::var("FUEGO_TEST_WATCHDOG_CASE") else { return };
        let listener = listener();
        let mut peer = connect(&listener);
        let (mut ctrl, _) = listener.accept().unwrap();
        let watch = ControlWatch::new();
        // Assert diagnostic content separately from the production fallback
        // bound, which the blocked-sink case exercises unchanged.
        let wants_diagnostic = case != "blocked log";
        let limit = match case.as_str() {
            "idle" | "layer progress" => HEALTHY_LIMIT,
            _ => STALLED_LIMIT,
        };
        let observations = watch.start_observed(2, std::slice::from_ref(&ctrl), limit,
            wants_diagnostic.then_some(TEST_DEADLINE / 2)).unwrap();
        let stderr = io::stderr();
        let _held_log = (case == "blocked log").then(|| stderr.lock());
        match case.as_str() {
            "dead" | "blocked log" => {
                watch.enter(Phase::Layers, 3);
                watch.layer_complete();
                drop(peer);
            }
            "idle" => {
                let (_, start) = observations.recv_timeout(TEST_DEADLINE).unwrap();
                while observations.recv_timeout(TEST_DEADLINE).unwrap().1.duration_since(start) < limit {}
                write_msg(&mut peer, b"job").unwrap();
                assert_eq!(read_worker_request(&mut ctrl, &watch).unwrap(), b"job");
                std::process::exit(0);
            }
            "receive" => {
                peer.write_all(&[1]).unwrap();
                let _ = read_worker_request(&mut ctrl, &watch);
                panic!("partial control prefix did not time out through the watchdog");
            }
            "layer progress" => {
                watch.enter(Phase::Layers, 3);
                let start = loop {
                    let (phase, at) = observations.recv_timeout(TEST_DEADLINE).unwrap();
                    if phase == Phase::Layers as u8 {
                        break at;
                    }
                };
                loop {
                    watch.layer_complete();
                    let (_, at) = observations.recv_timeout(TEST_DEADLINE).unwrap();
                    if at.duration_since(start) >= limit {
                        break;
                    }
                }
                std::process::exit(0);
            }
            _ => {
                let phase = match case.as_str() {
                    "dispatch" => Phase::Dispatch,
                    "context setup" => Phase::Context,
                    "pre-adapter" => Phase::PreAdapter,
                    "layer exchange" => Phase::Layers,
                    "post-adapter" => Phase::PostAdapter,
                    "step update" => Phase::Update,
                    "step status exchange" => Phase::Status,
                    "worker output" => Phase::WorkerOutput,
                    "gather" => Phase::Gather,
                    "job cleanup" => Phase::Cleanup,
                    "client response" => Phase::Response,
                    _ => unreachable!(),
                };
                watch.enter(phase, 3);
                if matches!(phase, Phase::Layers) {
                    watch.layer_complete();
                }
                if matches!(phase, Phase::Dispatch | Phase::WorkerOutput) {
                    let _ = write_msg(&mut ctrl, &vec![0; 8 * 1024 * 1024]);
                    panic!("control write did not time out through the watchdog");
                }
            }
        }
        // An open socket stays silent in place of a blocked CUDA/verbs call.
        // Keep both sockets alive; the parent bounds how long the monitor may take.
        loop { std::thread::park(); }
    }

    #[test]
    fn control_watchdog_stops_for_silence_and_death_but_not_idle() {
        std::thread::scope(|scope| {
            for case in ["dispatch", "receive", "context setup", "pre-adapter", "layer exchange",
                         "post-adapter", "step update", "step status exchange", "worker output", "gather",
                         "job cleanup", "client response", "dead", "blocked log", "idle", "layer progress"] {
                scope.spawn(move || {
                    let output = watchdog_child("serve::tests::control_watchdog_child", "FUEGO_TEST_WATCHDOG_CASE", case);
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    if matches!(case, "idle" | "layer progress") {
                        assert!(output.status.success(), "{case}: {stderr}");
                        return;
                    }
                    assert_eq!(output.status.code(), Some(75), "{case}: {stderr}");
                    if case != "blocked log" {
                        let description = match case {
                            "dead" => "Control channel to rank 0 closed in layer exchange, step 3, last completed layer 1",
                            "layer exchange" => "No progress in layer exchange, step 3, last completed layer 1",
                            _ => case,
                        };
                        assert!(stderr.contains("[rank 2]") && stderr.contains(description), "{case}: {stderr}");
                    }
                });
            }
        });
    }

    fn small_tcp_buffer(stream: &impl AsRawFd, option: libc::c_int, size: libc::c_int) {
        assert_eq!(unsafe {
            libc::setsockopt(stream.as_raw_fd(), libc::SOL_SOCKET, option,
                (&size as *const libc::c_int).cast(), size_of::<libc::c_int>() as _)
        }, 0, "{}", io::Error::last_os_error());
    }

    fn control_rotation(direction: &str) -> ! {
        const TURN: usize = 16 * 1024;
        // Dispatch must carry several KiB per round without TCP window-update
        // delays dominating the paced reader. Both windows still fit below an
        // old dispatch turn; gather instead needs tight backpressure.
        let buffer = if direction == "dispatch" { 32 * 1024 } else { 4096 };
        let listener = listener();
        small_tcp_buffer(&listener, libc::SO_RCVBUF, buffer);
        let mut peers = [connect(&listener), connect(&listener)];
        let mut ctrl = [listener.accept().unwrap().0, listener.accept().unwrap().0];
        for stream in peers.iter().chain(&ctrl) {
            small_tcp_buffer(stream, libc::SO_SNDBUF, buffer);
            small_tcp_buffer(stream, libc::SO_RCVBUF, buffer);
            stream.set_nodelay(true).unwrap();
        }

        let watch = ControlWatch::new();
        let observations = watch.start_observed(2, &ctrl, HEALTHY_LIMIT, None).unwrap();
        observations.recv_timeout(TEST_DEADLINE).unwrap();
        let [first, second] = &mut peers;
        let (second_served, permit_first) = std::sync::mpsc::channel();
        if direction == "dispatch" {
            let a = vec![0x21; 36 * TURN];
            let b = vec![0x62; 24 * TURN];
            let frames = [DispatchFrames([b"a", &a, &[], b"c", b"d"]), DispatchFrames([b"ab", &b, b"x", &[], b"zz"])];
            let check_wire = |stream: &mut TcpStream, frames: &DispatchFrames<'_>, slow: bool, served: &dyn Fn()| {
                let mut wire = vec![0; frames.wire_len()];
                // Both read an initial prefix of the first stripe. The slow
                // reader then waits for proof that the ready peer was served.
                // This gate cannot be passed by the old 256 KiB turns.
                let first = 8 * 1024;
                stream.read_exact(&mut wire[..first]).unwrap();
                served();
                for chunk in wire[first..].chunks_mut(TURN) {
                    if slow {
                        // Offer 1.31 Mbit/s for full chunks, not a 120 s silence.
                        std::thread::sleep(Duration::from_millis(100));
                    }
                    stream.read_exact(chunk).unwrap();
                }
                let mut expected = Vec::new();
                for body in frames.0 {
                    write_msg(&mut expected, body).unwrap();
                }
                assert_eq!(wire, expected);
            };
            watch.enter(Phase::Dispatch, 0);
            let start = Instant::now();
            std::thread::scope(|scope| {
                let [a, b] = &frames;
                let check_wire = &check_wire;
                scope.spawn(move || check_wire(first, a, true, &|| permit_first.recv_timeout(TEST_DEADLINE).unwrap()));
                scope.spawn(move || check_wire(second, b, false, &|| second_served.send(()).unwrap()));
                dispatch_job(&mut ctrl, &watch, &frames).unwrap();
            });
            assert!(start.elapsed() > HEALTHY_LIMIT);
        } else {
            let floats = 2 * TURN / size_of::<f32>();
            let a = vec![1.0; floats];
            let b = vec![2.0; floats];
            watch.enter(Phase::Gather, 0);
            std::thread::scope(|scope| {
                let write = |stream: &mut TcpStream, output: &[f32], served: &dyn Fn()| {
                    let bytes = f32_to_bytes(output);
                    stream.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
                    stream.write_all(&bytes[..TURN]).unwrap();
                    served();
                    stream.write_all(&bytes[TURN..]).unwrap();
                };
                let (a, b) = (&a, &b);
                scope.spawn(move || write(first, a, &|| permit_first.recv_timeout(TEST_DEADLINE).unwrap()));
                scope.spawn(move || write(second, b, &|| second_served.send(()).unwrap()));
                let mut out = vec![0.0; 2 * floats];
                gather_job(&mut ctrl, &watch, floats, &mut out).unwrap();
                assert_eq!(&out[..floats], a);
                assert_eq!(&out[floats..], b);
            });
        }
        std::process::exit(0);
    }

    #[test]
    fn control_transfer_child() {
        let Ok(case) = std::env::var("FUEGO_TEST_CONTROL_TRANSFER") else { return };
        let (direction, behavior) = case.split_once(' ').unwrap();
        if behavior == "rotation" {
            control_rotation(direction);
        }
        let moving = behavior == "moving";
        let listener = listener();
        small_tcp_buffer(&listener, libc::SO_RCVBUF, 16 * 1024);
        let mut peer = connect(&listener);
        let (mut ctrl, _) = listener.accept().unwrap();
        small_tcp_buffer(&ctrl, libc::SO_SNDBUF, 16 * 1024);
        peer.set_nodelay(true).unwrap();
        ctrl.set_nodelay(true).unwrap();

        let watch = ControlWatch::new();
        let limit = if moving { HEALTHY_LIMIT } else { STALLED_LIMIT };
        let observations = watch.start_observed(2, std::slice::from_ref(&ctrl), limit, None).unwrap();
        // Start after the monitor is polling. Pacing sets the network load, not
        // the assertion: every turn must actually deliver its bytes.
        observations.recv_timeout(TEST_DEADLINE).unwrap();
        let pause = Duration::from_millis(175);
        let start = Instant::now();
        match direction {
            "dispatch" => {
                let payload = vec![0x4a; 640 * 1024];
                watch.enter(Phase::Dispatch, 0);
                std::thread::scope(|scope| {
                    let reader = moving.then(|| scope.spawn(|| {
                        let mut chunk = [0; 32 * 1024];
                        read_frame_len(&mut peer, "request", FrameSize::Exactly(payload.len())).unwrap();
                        for _ in payload.chunks(chunk.len()) {
                            std::thread::sleep(pause);
                            peer.read_exact(&mut chunk).unwrap();
                            assert!(chunk.iter().all(|&b| b == 0x4a));
                        }
                        for _ in 0..4 {
                            assert_eq!(read_frame_len(&mut peer, "body", FrameSize::Exactly(0)).unwrap(), 0);
                        }
                    }));
                    dispatch_job(std::slice::from_mut(&mut ctrl), &watch,
                        &[DispatchFrames([&payload, &[], &[], &[], &[]])]).unwrap();
                    if let Some(reader) = reader {
                        reader.join().unwrap();
                    }
                });
            }
            "receive" => {
                let payload = [0x51; 40 * 1024];
                // Deliver only the first prefix byte before the receiver starts.
                let prefix = (payload.len() as u64).to_le_bytes();
                peer.write_all(&prefix[..1]).unwrap();
                std::thread::scope(|scope| {
                    let writer = moving.then(|| scope.spawn(|| {
                        peer.write_all(&prefix[1..]).unwrap();
                        for chunk in payload.chunks(2048) {
                            std::thread::sleep(pause);
                            peer.write_all(chunk).unwrap();
                        }
                    }));
                    assert_eq!(read_worker_request(&mut ctrl, &watch).unwrap(), payload);
                    if let Some(writer) = writer {
                        writer.join().unwrap();
                    }
                });
            }
            "gather" => {
                let payload = vec![1.25f32; 80 * 1024];
                peer.write_all(&(f32_to_bytes(&payload).len() as u64).to_le_bytes()).unwrap();
                watch.enter(Phase::Gather, 0);
                std::thread::scope(|scope| {
                    let writer = moving.then(|| scope.spawn(|| {
                        for chunk in f32_to_bytes(&payload).chunks(16 * 1024) {
                            std::thread::sleep(pause);
                            peer.write_all(chunk).unwrap();
                        }
                    }));
                    let mut out = vec![0.0; payload.len()];
                    gather_job(std::slice::from_mut(&mut ctrl), &watch, payload.len(), &mut out).unwrap();
                    assert_eq!(out, payload);
                    if let Some(writer) = writer {
                        writer.join().unwrap();
                    }
                });
            }
            _ => unreachable!(),
        }
        assert!(moving && start.elapsed() > limit);
        std::process::exit(0);
    }

    #[test]
    fn control_transfers_renew_on_partial_io_but_expire_when_stalled() {
        std::thread::scope(|scope| {
            for case in ["dispatch moving", "dispatch stalled", "dispatch rotation", "receive moving", "receive stalled",
                         "gather moving", "gather stalled", "gather rotation"] {
                scope.spawn(move || {
                    let output = watchdog_child("serve::tests::control_transfer_child", "FUEGO_TEST_CONTROL_TRANSFER", case);
                    if !case.ends_with("stalled") {
                        assert!(output.status.success(), "{case}: {}", String::from_utf8_lossy(&output.stderr));
                    } else {
                        assert_eq!(output.status.code(), Some(75), "{case}: {}", String::from_utf8_lossy(&output.stderr));
                    }
                });
            }
        });
    }

    fn sample_request() -> SampleRequest {
        SampleRequest {
            total_rows: 4, valid: 3, video_rows: 1, frame0_rows: 1, audio_rows: 1, text_rows: 2,
            keep_tail_block: 0, steps: 1, single_step_only: false, has_first_frame: true,
            attn_mode: "exact".into(), sol_alpha: 1.0, vt: vec![1.0, 0.0], at: vec![1.0, 0.0],
            compute_steps: None, cache_order: None,
        }
    }

    #[test]
    fn sol_cutoff_cannot_leave_conditioning_tiles_sparse() {
        let cases = [
            // Mixed video/audio tile, first wholly non-video tile, and a partial final tile.
            (63, 1, 193, 4, 0),
            (64, 1, 193, 4, 1),
            (65, 1, 193, 2, 1),
            // Only reference rows behind the video, with no audio or text.
            (65, 0, 193, 4, 1),
            // Earlier opt-in protection remains valid.
            (129, 1, 193, 1, 1),
            // All valid rows are video; padding cannot create a conditioning tile.
            (193, 0, 193, 4, 4),
            (193, 0, 193, 5, 4),
        ];
        for (video_rows, audio_rows, valid, supplied, expected) in cases {
            let mut modality = [MOD_VIDEO; 260];
            modality[video_rows..video_rows + audio_rows].fill(MOD_AUDIO);
            modality[valid..].fill(MOD_TEXT);
            let mut coords = [0.0; 260 * COORD_CH];
            for row in coords.chunks_exact_mut(COORD_CH).take(valid) {
                row[4..].fill(1.0);
            }
            for (tier, expected) in [
                (AttentionTier::SolSparse { alpha: 1000 }, expected),
                (AttentionTier::Exact, supplied),
                (AttentionTier::ExactFp8, supplied),
            ] {
                let req = SampleRequest {
                    total_rows: 260,
                    valid,
                    video_rows,
                    audio_rows,
                    text_rows: 260 - valid,
                    keep_tail_block: supplied,
                    attn_mode: tier.name().into(),
                    ..sample_request()
                };
                let wire = job_wire(&req, &[0.0; 260 * LATENT_CH], &vec![0.0; req.text_rows * TEXT_IN_CH],
                    &coords, &modality);
                let job = read_client_job(&mut client_frames(wire.as_slice(), 260), 4, 260, tier).unwrap();
                let worker = read_request(&job.bytes, 4, 260, tier).unwrap();
                assert_eq!(
                    (job.req.keep_tail_block, worker.keep_tail_block), (expected, expected),
                    "{tier:?} video={video_rows} audio={audio_rows} valid={valid} supplied={supplied}"
                );
            }
        }
    }

    fn four_step_request() -> SampleRequest {
        SampleRequest {
            steps: 4, video_rows: 2, audio_rows: 1, text_rows: 1,
            vt: vec![1.0, 0.75, 0.5, 0.25, 0.0], at: vec![1.0, 0.875, 0.5, 0.125, 0.0],
            ..sample_request()
        }
    }

    #[test]
    fn refuses_bad_plans_before_reading_tensors() {
        for (plan, order, single_step_only, expected) in [
            (Some(vec![]), None, false, "compute_steps must start at 0"),
            (Some(vec![1, 3]), None, false, "compute_steps must start at 0"),
            (Some(vec![0, -1]), None, false, "compute_steps indices must be in 0..steps"),
            (Some(vec![0, 4]), None, false, "compute_steps indices must be in 0..steps"),
            (Some(vec![0, 2, 2]), None, false, "compute_steps must be strictly increasing"),
            (Some(vec![0, 3, 2]), None, false, "compute_steps must be strictly increasing"),
            (Some(vec![0]), None, true, "compute_steps cannot be combined with single_step_only"),
            (None, Some(1), false, "cache_order requires compute_steps"),
            (Some(vec![0]), Some(-1), false, "cache_order must be 0, 1, or 2"),
            (Some(vec![0]), Some(3), false, "cache_order must be 0, 1, or 2"),
        ] {
            let req = SampleRequest {
                compute_steps: plan, cache_order: order, single_step_only, ..four_step_request()
            };
            let mut frames = Vec::new();
            write_msg(&mut frames, &serde_json::to_vec(&req).unwrap()).unwrap();
            let error = read_client_job(&mut client_frames(frames.as_slice(), 4), 4, 4, AttentionTier::Exact).err().unwrap();
            assert_eq!(error, expected);
        }
    }

    #[test]
    fn approximate_request_refuses_nan_in_either_time_grid() {
        let mut req = four_step_request();
        req.compute_steps = Some(vec![0, 2]);
        for grid in ["vt", "at"] {
            let mut json = serde_json::to_value(&req).unwrap();
            json[grid][1] = serde_json::Value::Null;
            // NaN is not a JSON number. Null is also invalid as a grid entry.
            let null = serde_json::to_string(&json).unwrap();
            for body in [&null, &null.replacen("null", "NaN", 1)] {
                assert!(read_request(body.as_bytes(), 4, 4, AttentionTier::Exact)
                    .unwrap_err().starts_with("request JSON:"));
            }
        }
    }

    #[test]
    fn default_request_keeps_full_euler_without_a_step_cache_report() {
        let req = read_request(
            br#"{"total_rows":4,"valid":3,"video_rows":2,"frame0_rows":1,"audio_rows":1,"text_rows":1,"keep_tail_block":0,"steps":4,"single_step_only":false,"has_first_frame":true,"attn_mode":"exact","sol_alpha":1.0,"vt":[1.0,0.75,0.5,0.25,0.0],"at":[1.0,0.875,0.5,0.125,0.0]}"#,
            4, 4, AttentionTier::Exact,
        ).unwrap();
        let mut calls = Vec::new();
        let out = denoise_local(&req, 0, vec![10.0; 4 * LATENT_CH], &mut (), |_, _, step| {
            calls.push(step);
            Ok(Some(vec![2.0 * (step + 1) as f32; 4 * LATENT_CH]))
        }, |_, failed| failed, |_, _, _, _| {}).unwrap().unwrap();
        assert_eq!(calls, [0, 1, 2, 3]);
        let mut expected = [10.0; 256];
        expected[64..112].fill(5.0);
        expected[128..192].fill(5.0);
        assert_eq!(f32_to_bytes(&out), f32_to_bytes(&expected));

        let response = SampleResponse::for_job(req, ExecutionModes::default(), 4.0, vec![1.0; 4], Some(out.len()));
        assert_eq!(serde_json::to_vec(&response).unwrap(),
            br#"{"ok":true,"error":null,"elapsed_s":4.0,"step_times_s":[1.0,1.0,1.0,1.0],"out_floats":256,"modes":{"attention":"exact","projections":"exact","experts":"exact"}}"#);
    }

    #[test]
    fn all_rank_slices_extrapolate_the_unlisted_tail() {
        let req = SampleRequest { compute_steps: Some(vec![0, 2]), ..four_step_request() };
        let req = read_request(&serde_json::to_vec(&req).unwrap(), 4, 4, AttentionTier::Exact).unwrap();
        for row_start in 0..4 {
            let mut calls = Vec::new();
            let out = denoise_local(&req, row_start, vec![10.0; 64], &mut (), |_, x, step| {
                calls.push(step);
                if step == 2 && matches!(row_start, 1 | 2) {
                    assert_eq!(x[0], 9.0);
                }
                Ok(Some(vec![if step == 0 { 2.0 } else { 4.0 }; 64]))
            }, |_, failed| failed, |_, _, _, _| {}).unwrap().unwrap();
            assert_eq!(calls, [0, 2]);
            let mut expected = [10.0; 64];
            match row_start {
                1 => expected[..48].fill(6.75),
                2 => expected.fill(6.8125),
                _ => (),
            }
            assert_eq!(out, expected);
        }
        let report = req.into_step_cache_report().unwrap();
        assert_eq!(serde_json::to_string(&report).unwrap(),
            r#"{"approximate":true,"compute_steps":[0,2],"cache_order":2}"#);
    }

    #[test]
    fn one_step_opt_in_is_computed_and_legacy_single_step_returns_velocity() {
        for (plan, single_step_only, expected) in [(Some(vec![0]), false, 8.0), (None, true, 2.0)] {
            let req = SampleRequest {
                compute_steps: plan, single_step_only, ..sample_request()
            };
            let req = read_request(&serde_json::to_vec(&req).unwrap(), 4, 4, AttentionTier::Exact).unwrap();
            let out = denoise_local(&req, 1, vec![10.0; 64], &mut (), |_, _, step| {
                assert_eq!(step, 0);
                Ok(Some(vec![2.0; 64]))
            }, |_, failed| failed, |_, _, _, _| {}).unwrap().unwrap();
            assert_eq!(out, [expected; 64]);
            if !single_step_only {
                assert_eq!(serde_json::to_string(&req.into_step_cache_report().unwrap()).unwrap(),
                    r#"{"approximate":false,"compute_steps":[0],"cache_order":2}"#);
            }
        }
    }

    #[test]
    fn padded_large_clip_uses_allocated_rows_for_admission() {
        let request = SampleRequest {
            total_rows: 123_864, valid: 123_861, video_rows: 115_200, audio_rows: 218,
            text_rows: 286, frame0_rows: 3600, ..sample_request()
        };
        let mut modality = vec![MOD_VIDEO; 123_864];
        modality[115_200..115_418].fill(MOD_AUDIO);
        modality[115_418..115_701].fill(MOD_TEXT);
        modality[123_861..].fill(MOD_TEXT);
        assert!(admit_modalities(&request, &modality).is_ok());
        let request = serde_json::to_vec(&request).unwrap();
        assert_eq!(read_request(&request, 4, 123_860, AttentionTier::Exact).unwrap_err(),
                   "total_rows 123864 must be in 4..=123860 and divisible by 4");
    }

    const SMALL_MODALITY: [u8; 4] = [MOD_VIDEO, MOD_AUDIO, MOD_TEXT, MOD_TEXT];

    fn job_wire(req: &SampleRequest, x: &[f32], text: &[f32], coords: &[f32], modality: &[u8]) -> Vec<u8> {
        let mut frames = Vec::new();
        write_msg(&mut frames, &serde_json::to_vec(req).unwrap()).unwrap();
        for tensor in [x, text, coords] {
            write_msg(&mut frames, f32_to_bytes(tensor)).unwrap();
        }
        write_msg(&mut frames, modality).unwrap();
        frames
    }

    fn admission(req: &SampleRequest, x: &[f32], text: &[f32], coords: &[f32], modality: &[u8]) -> Result<SampleInput, String> {
        let frames = job_wire(req, x, text, coords, modality);
        read_client_job(&mut client_frames(frames.as_slice(), req.total_rows), 4, req.total_rows, AttentionTier::Exact)
            .map(|job| job.input)
    }

    fn admit_modalities(req: &SampleRequest, modality: &[u8]) -> Result<SampleInput, String> {
        let latents = vec![0.0; req.total_rows * LATENT_CH];
        let texts = modality.iter().filter(|&&m| m == MOD_TEXT).count();
        let text = vec![0.0; texts * TEXT_IN_CH];
        let mut coords = vec![0.0; req.total_rows * COORD_CH];
        for row in coords.chunks_exact_mut(COORD_CH).take(req.valid) {
            row[4..].fill(1.0);
        }
        admission(req, &latents, &text, &coords, modality)
    }

    #[test]
    fn admits_s07_reference_rows_without_padding() {
        let req = SampleRequest {
            total_rows: 53_880, valid: 53_880, video_rows: 45_240, audio_rows: 197,
            text_rows: 283, ..sample_request()
        };
        let mut modality = vec![MOD_VIDEO; 53_880];
        modality[45_240..45_437].fill(MOD_AUDIO);
        modality[45_437..45_720].fill(MOD_TEXT);
        let admitted = admit_modalities(&req, &modality).unwrap();
        assert_eq!(admitted.modality, modality);
    }

    #[test]
    fn admits_reference_rows_before_padding() {
        let req = SampleRequest {
            total_rows: 58_476, valid: 58_473, video_rows: 49_920, audio_rows: 218,
            text_rows: 178, ..sample_request()
        };
        let mut modality = vec![MOD_VIDEO; 58_476];
        modality[49_920..50_138].fill(MOD_AUDIO);
        modality[50_138..50_313].fill(MOD_TEXT);
        modality[58_473..].fill(MOD_TEXT);
        let admitted = admit_modalities(&req, &modality).unwrap();
        assert_eq!(admitted.modality, modality);
    }

    #[test]
    fn former_control_word_is_not_a_job_and_next_job_is_admitted() {
        let mut frames = Vec::new();
        write_msg(&mut frames, b"SHUTDOWN").unwrap();
        assert!(matches!(read_client_job(&mut client_frames(frames.as_slice(), 4), 4, 4, AttentionTier::Exact),
            Err(error) if error.starts_with("request JSON:")));

        let mut coords = [0.0; 4 * COORD_CH];
        for row in coords.chunks_exact_mut(COORD_CH).take(3) {
            row[4..].fill(1.0);
        }
        let input = admission(&sample_request(), &[0.0; 4 * LATENT_CH], &[0.0; 2 * TEXT_IN_CH], &coords, &SMALL_MODALITY).unwrap();
        for row in input.positions.chunks_exact(ROPE_CH) {
            assert_eq!(row[..48], [0.0; 48]);
            assert_eq!(row[48..], [1.0; 48]);
        }
    }

    #[test]
    fn invalid_modality_layout_is_rejected_before_next_job_is_admitted() {
        let req = SampleRequest { valid: 4, text_rows: 1, ..sample_request() };
        let refusal = "modality does not match the request's video, audio, text or padding counts";
        for (request, modality) in [
            (req.clone(), [MOD_VIDEO, MOD_AUDIO, MOD_VIDEO, MOD_TEXT]),
            (req.clone(), [MOD_VIDEO, MOD_AUDIO, MOD_AUDIO, MOD_TEXT]),
            (SampleRequest { text_rows: 1, ..sample_request() }, [MOD_VIDEO, MOD_AUDIO, MOD_TEXT, MOD_VIDEO]),
        ] {
            assert_eq!(admit_modalities(&request, &modality).err().expect("invalid modality admitted"), refusal);
        }
        assert!(admit_modalities(&sample_request(), &SMALL_MODALITY).is_ok());

        let conflict = admission(
            &SampleRequest { text_rows: 2, ..req },
            &[0.0; 4 * LATENT_CH], &[0.0; 2 * TEXT_IN_CH], &[0.0; 4 * COORD_CH],
            &[MOD_VIDEO, MOD_AUDIO, MOD_TEXT, MOD_VIDEO],
        );
        assert_eq!(conflict.err().unwrap(), "text frame length 40960 does not match expected 20480");
    }

    #[test]
    fn ordinary_job_keeps_conditioning_latents_unchanged() {
        let req = SampleRequest {
            total_rows: 8, valid: 7, video_rows: 2, audio_rows: 1, text_rows: 2,
            steps: 2, vt: vec![1.0, 0.5, 0.0], at: vec![0.75, 0.25, 0.0],
            ..sample_request()
        };
        // Rank 2 is all reference rows; rank 3 has one reference row and one pad row.
        let modality = [MOD_VIDEO, MOD_VIDEO, MOD_AUDIO, MOD_TEXT, MOD_VIDEO, MOD_VIDEO, MOD_VIDEO, MOD_TEXT];
        let input = admit_modalities(&req, &modality).unwrap();
        let lr = req.total_rows / 4;
        for (row_start, expected, times) in [
            (0, [4.0f32, 3.0], [[0.0, 1.0], [0.0, 0.5]]),
            (2, [3.25, 4.0], [[0.75, 0.0], [0.25, 0.0]]),
            (4, [-0.0, -0.0], [[0.0, 0.0]; 2]),
            (6, [-0.0, 4.0], [[0.0, 0.0]; 2]),
        ] {
            let mut x = [4.0; 2 * LATENT_CH];
            for (row, &m) in input.modality[row_start..row_start + lr].iter().enumerate() {
                if row_start + row >= 4 && m == MOD_VIDEO {
                    x[row * LATENT_CH..(row + 1) * LATENT_CH].fill(-0.0);
                }
            }
            let initial = x;
            let x = denoise_local(&req, row_start, x.to_vec(), &mut (), |_, _, step| {
                assert_eq!(build_local_raw_t(&req, row_start, lr, step), times[step]);
                Ok(Some(vec![1.0; 2 * LATENT_CH]))
            }, |_, failed| failed, |_, _, _, _| {}).unwrap().unwrap();
            for (row, values) in x.chunks_exact(LATENT_CH).enumerate() {
                assert_eq!(values[0].to_bits(), expected[row].to_bits());
                if row_start + row >= 3 {
                    assert!(values.iter().zip(&initial[row * LATENT_CH..]).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
    }

    #[test]
    fn invalid_numbers_are_refused_before_dispatch() {
        let mut request = sample_request();
        let mut x = [0.0; 4 * LATENT_CH];
        let mut text = [0.0; 2 * TEXT_IN_CH];
        let mut coords = [0.0; 4 * COORD_CH];
        for row in coords.chunks_exact_mut(COORD_CH).take(3) {
            row[4..].fill(1.0);
        }
        let rejection = |req: &_, x: &_, text: &_, coords: &_| {
            admission(req, x, text, coords, &SMALL_MODALITY).err().expect("invalid request admitted")
        };
        request.vt[0] = f32::MAX;
        assert!(rejection(&request, &x[..], &text[..], &coords[..]).starts_with("video times"));
        request = sample_request();
        request.at[0] = -f32::MAX;
        assert!(rejection(&request, &x[..], &text[..], &coords[..]).starts_with("audio times"));
        request = sample_request();
        x[0] = f32::NAN;
        assert_eq!(rejection(&request, &x[..], &text[..], &coords[..]), "nonfinite latents at element 0");
        x[0] = 0.0;
        text[0] = f32::INFINITY;
        assert_eq!(rejection(&request, &x[..], &text[..], &coords[..]), "nonfinite text at element 0");
        text[0] = 0.0;
        coords[0] = f32::NAN;
        assert_eq!(rejection(&request, &x[..], &text[..], &coords[..]), "nonfinite coordinates at row 0");
        coords[0] = 0.0;
        coords[7] = 2.0;
        assert!(rejection(&request, &x[..], &text[..], &coords[..]).starts_with("invalid coordinate dimensions"));
        coords[4] = 2.0;
        coords[7] = f32::MAX;
        coords[1] = 2.0;
        assert_eq!(rejection(&request, &x[..], &text[..], &coords[..]), "nonfinite scaled position at row 0");
    }

    #[test]
    fn admission_requires_finite_bf16_after_rounding() {
        let request = sample_request();
        let mut x = [0.0; 4 * LATENT_CH];
        let mut text = [0.0; 2 * TEXT_IN_CH];
        let mut coords = [0.0; 4 * COORD_CH];
        for row in coords.chunks_exact_mut(COORD_CH).take(3) {
            row[4..].fill(1.0);
        }
        // BF16's largest finite value is 0x7f7f. The halfway tie rounds
        // away from it (odd stored LSB) to infinity, symmetrically by sign.
        x[0] = f32::from_bits(0x7f7f_7fff);
        text[0] = f32::from_bits(0xff7f_7fff);
        assert!(admission(&request, &x, &text, &coords, &SMALL_MODALITY).is_ok());
        x[0] = f32::from_bits(0x7f7f_8000);
        assert_eq!(admission(&request, &x, &text, &coords, &SMALL_MODALITY).err().unwrap(),
                   "latents rounds to nonfinite BF16 at element 0");
        x[0] = 0.0;
        text[0] = f32::from_bits(0xff7f_8000);
        assert_eq!(admission(&request, &x, &text, &coords, &SMALL_MODALITY).err().unwrap(),
                   "text rounds to nonfinite BF16 at element 0");
    }

    #[test]
    fn every_rank_stops_a_bad_job_then_completes_the_next_job() {
        #[derive(Clone, Copy)]
        enum Phase { Router, Output, Extrapolation }
        use std::{sync::mpsc::channel, thread};
        for (rank_with_failure, failed_step, single, phase) in [
            (2, 0, false, Phase::Output),
            (0, 0, false, Phase::Output),
            (1, 1, false, Phase::Router),
            (3, 2, false, Phase::Output),
            (2, 0, true, Phase::Output),
            (1, 2, false, Phase::Extrapolation),
        ] {
            let approximate = matches!(phase, Phase::Extrapolation);
            let request = if approximate {
                SampleRequest {
                    compute_steps: Some(vec![0, 1, 3]), cache_order: Some(1),
                    vt: vec![1.0, 0.99999, 0.5, 0.5, 0.0], ..four_step_request()
                }
            } else {
                SampleRequest {
                    single_step_only: single, steps: 3,
                    vt: vec![3.0, 2.0, 1.0, 0.0], at: vec![3.0, 2.0, 1.0, 0.0],
                    ..sample_request()
                }
            };
            let steps = if single { 1 } else { request.steps };
            let (status_tx, status_rx) = channel();
            thread::scope(|scope| {
                let mut reply = Vec::new();
                for rank in 0..4 {
                    let (tx, rx) = channel();
                    reply.push(tx);
                    let status_tx = status_tx.clone();
                    let req = &request;
                    scope.spawn(move || {
                        let mut announced_steps = [0; 2];
                        for (job, announced) in announced_steps.iter_mut().enumerate() {
                            let mut completed = 0;
                            let mut calls = Vec::new();
                            let output = denoise_local(req, rank, vec![0.0; LATENT_CH], &mut (), |_, _, step| {
                                calls.push(step);
                                let inject = job == 0 && rank == rank_with_failure;
                                let value = match phase {
                                    Phase::Router if inject && step == failed_step => return Ok(None),
                                    Phase::Output if inject && step == failed_step => f32::NAN,
                                    Phase::Extrapolation if inject && step == 1 => f32::MAX,
                                    _ => 0.25,
                                };
                                Ok(Some(vec![value; LATENT_CH]))
                            }, |_, failed| {
                                exchange_step_failure(failed, |word, received| {
                                    status_tx.send((rank, *word)).unwrap();
                                    *received = rx.recv_timeout(TEST_DEADLINE).unwrap();
                                })
                            }, |_, _, _, continues| {
                                completed += 1;
                                *announced += usize::from(continues);
                            }).unwrap();
                            assert_eq!(output.is_some(), job == 1, "rank {rank}, job {job}");
                            assert_eq!(completed, if job == 0 { failed_step + 1 } else { steps });
                            if approximate {
                                let expected: &[usize] = if job == 0 { &[0, 1] } else { &[0, 1, 3] };
                                assert_eq!(calls, expected, "rank {rank}, job {job}");
                            }
                        }
                        assert_eq!(announced_steps, [failed_step, steps - 1], "rank {rank}: next-step announcements");
                    });
                }
                for _ in 0..failed_step + 1 + steps {
                    let mut received = [StepWord::default(); 4];
                    let mut ranks = [false; 4];
                    for _ in 0..4 {
                        let (rank, word): (usize, StepWord) = status_rx.recv_timeout(TEST_DEADLINE).unwrap();
                        assert!(!ranks[rank]);
                        ranks[rank] = true;
                        received[rank] = word;
                    }
                    for tx in &reply {
                        tx.send(received).unwrap();
                    }
                }
            });
        }
    }

    #[test]
    fn refusal_drain_stops_at_the_frame_cap() {
        let mut wire = Vec::new();
        write_msg(&mut wire, b"bad JSON").unwrap();
        wire.extend_from_slice(&1025u64.to_le_bytes()); // four admitted latent rows permit 1024 bytes
        wire.extend_from_slice(b"next body");
        let mut frames = client_frames(wire.as_slice(), 4);
        let reason = read_client_job(&mut frames, 4, 4, AttentionTier::Exact).err().unwrap();
        assert!(reason.starts_with("request JSON:"));
        frames.drain();
        assert_eq!(frames.stream, b"next body");
    }

    #[test]
    fn refusal_drain_uses_the_same_ingress_deadline() {
        let listener = listener();
        let mut peer = connect(&listener);
        write_msg(&mut peer, b"bad JSON").unwrap();
        peer.write_all(&1024u64.to_le_bytes()).unwrap();
        peer.write_all(&[0]).unwrap();
        let (mut stream, _) = listener.accept().unwrap();
        let mut frames = client_frames(ClientIo::with_limit(&mut stream, TEST_DEADLINE), 4);
        let reason = read_client_job(&mut frames, 4, 4, AttentionTier::Exact).err().unwrap();
        assert!(reason.starts_with("request JSON:"));
        // Witness a partial frame before expiring its original ingress budget.
        frames.header("latents", FrameSize::Exactly(1024)).unwrap();
        frames.read_exact(&mut [0]).unwrap();
        frames.stream.deadline = Instant::now();
        frames.drain();
        assert_eq!(frames.remaining, Some(1023));
        assert_eq!(frames.stream.remaining().unwrap_err().kind(), io::ErrorKind::TimedOut);
    }

    #[test]
    fn incomplete_request_expires_while_peer_is_still_connected() {
        let listener = listener();
        let mut peer = connect(&listener);
        peer.write_all(&3u64.to_le_bytes()).unwrap();
        peer.write_all(b"a").unwrap();
        let (mut stream, _) = listener.accept().unwrap();
        let mut client = ClientIo::with_limit(&mut stream, TEST_DEADLINE);
        assert_eq!(read_frame_len(&mut client, "request", FrameSize::AtMost(REQUEST_BYTES)).unwrap(), 3);
        client.read_exact(&mut [0]).unwrap();

        // Start the socket deadline only after witnessing the incomplete body.
        client.deadline = Instant::now() + Duration::from_millis(500);
        client.read_exact(&mut [0; 2]).unwrap_err();
        assert!(Instant::now() >= client.deadline);
        peer.write_all(b"bc").unwrap();
        assert_eq!(client.remaining().unwrap_err().kind(), io::ErrorKind::TimedOut);
    }

    #[test]
    fn response_after_server_write_shutdown() {
        let listener = listener();
        let _first = connect(&listener);
        let (mut closed, _) = listener.accept().unwrap();
        closed.shutdown(Shutdown::Write).unwrap();
        let response = SampleResponse {
            ok: true, error: None, elapsed_s: 1.0, step_times_s: vec![1.0],
            out_floats: 1, modes: Some(ExecutionModes::default().into()), step_cache: None,
        };
        write_client_response(&mut closed, "test", &response, Some(b"skip")).unwrap();

        let mut healthy = connect(&listener);
        healthy.set_read_timeout(Some(TEST_DEADLINE)).unwrap();
        let (mut stream, _) = listener.accept().unwrap();
        write_client_response(&mut stream, "test", &response, Some(b"data")).unwrap();
        let expected = serde_json::to_vec(&response).unwrap();
        assert_eq!(read_frame(&mut healthy, "json", FrameSize::Exactly(expected.len())).unwrap(), expected);
        assert_eq!(read_frame(&mut healthy, "data", FrameSize::Exactly(4)).unwrap(), b"data");
    }
}

fn apply_euler_local(
    x_local: &mut [f32],
    velocity: impl Fn(usize, usize) -> f32,
    req: &SampleRequest,
    row_start: usize,
    step: usize,
) {
    let [dv, da] = step_deltas(&req.vt, &req.at, step);
    for (local_r, row) in x_local.chunks_exact_mut(LATENT_CH).enumerate() {
        let gr = row_start + local_r;
        let base = local_r * LATENT_CH;
        if gr < req.video_rows {
            if req.has_first_frame && gr < req.frame0_rows {
                continue;
            }
            for (c, x) in row[..VIDEO_IN_CH].iter_mut().enumerate() {
                *x -= velocity(0, base + c) * dv;
            }
        } else if gr < req.video_rows + req.audio_rows {
            for (c, x) in row[..AUDIO_IN_CH].iter_mut().enumerate() {
                *x -= velocity(1, base + c) * da;
            }
        }
    }
}
