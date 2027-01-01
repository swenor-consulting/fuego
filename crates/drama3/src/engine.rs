//! Weights, state and forward passes for one Drama 3 sequence.
//!
//! The backbone runs a row as soon as it is known. The tower's cache entry of row p also needs
//! frame p + 1, so it is written either by `advance`, once the next row arrives, or by `sample`,
//! which produces that frame itself. All launches and device copies use the runner's own stream.
//! It is a blocking stream (cudaStreamCreate), so CUDA orders it with the host copies, which use the
//! default stream; those stay outside the backbone and tower passes, so the passes can be captured.

use super::once::Products;
use super::packed::pack;
use super::{ras_window, Drama3Config, Frame, Prompt, SamplerParams, CODEBOOK_SIZE, NUM_CODEBOOKS, RAS_WINDOW};
use fuego_model::safetensors::{SafetensorsStore, TensorMeta};
use crate::spark::{PASS_ROWS, PROMPT_ROWS};
use crate::ffi::*;
use fuego_kernels::*;
use std::collections::BTreeMap;
use std::ffi::c_void;

/// Several lines at once; a child of this module, because it runs on this module's weights.
#[path = "batch.rs"]
pub mod batch;

const H: usize = 2048;
const COLS: usize = NUM_CODEBOOKS + 1;
const EXPERTS: usize = 256;
const TOP_K: usize = 8;
const EXPERT_I: usize = 512;
const TOWER_I: usize = 6144;
const LINEAR_QKV: usize = 8192;
const LINEAR_V: usize = 4096;
const LINEAR_HEADS: usize = 32;
/// Queries and gates (2 * 16 * 256), then keys and values (2 * 2 * 256).
const PROJ: usize = 9216;
const ATTN: usize = 4096;
const KV_ROW: usize = 512 * 2;
const GDN_STATE: usize = LINEAR_HEADS * 128 * 128 * 4;
const CONV_STATE: usize = 3 * LINEAR_QKV * 2;
const SHARED_LAYERS: usize = 4;
const TOWER_LAYERS: usize = SHARED_LAYERS + NUM_CODEBOOKS - 1;
/// Rows of one sequence per prompt pass.
const CHUNK: usize = PROMPT_ROWS;
const CANDIDATES: usize = CODEBOOK_SIZE + 1;

const STEP_AT: usize = std::mem::size_of::<SamplerParams>();
const WINDOW_AT: usize = STEP_AT + 4;

fn at(buf: &DeviceBuf, bytes: usize) -> *mut c_void {
    debug_assert!(bytes <= buf.bytes);
    unsafe { (buf.ptr as *mut u8).add(bytes) as *mut c_void }
}

fn bytes_of(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

/// Distance between queries, offset of a gate from its query, rotary pairs interleaved. The backbone's
/// q_proj interleaves [query, gate] per head; the tower's wqkv holds all queries, then all gates.
const TEXT_LAYOUT: (i32, i32, bool) = (512, 256, false);
const TOWER_LAYOUT: (i32, i32, bool) = (256, ATTN as i32, true);

/// The sampler's input: settings, step and the window of the last main tokens (STEP_AT, WINDOW_AT).
fn control(params: &SamplerParams, step: u32, rows: &[Frame]) -> Vec<u8> {
    let mut control = Vec::with_capacity(WINDOW_AT + RAS_WINDOW * 4);
    control.extend(params.seed.to_ne_bytes());
    control.extend(params.temperature.to_ne_bytes());
    control.extend(params.top_p.to_ne_bytes());
    control.extend(params.top_k.to_ne_bytes());
    control.extend(params.greedy.to_ne_bytes());
    control.extend(step.to_ne_bytes());
    control.extend(bytes_of(&ras_window(rows)));
    control
}

/// Captures `pass` without running it. A pass may depend on nothing but device memory at fixed
/// addresses. During a capture CUDA refuses calls such as cudaMalloc in every thread of the process, so
/// captures belong into loading.
fn capture(stream: CudaStream, pass: impl FnOnce() -> Result<(), String>) -> Result<CudaGraphExec, String> {
    unsafe { fuego_cuda_last_error() }; // of an earlier call; the check below must not see it
    let rc = unsafe { spark_cuda_graph_begin(stream) };
    if rc != 0 {
        return Err(format!("graph capture did not start: CUDA error {rc}"));
    }
    let done = pass();
    let mut exec: CudaGraphExec = std::ptr::null_mut();
    let rc = unsafe { spark_cuda_graph_end_instantiate(stream, &mut exec) };
    // Launches return nothing; a graph that lacks one of them must not be kept.
    let launch = unsafe { fuego_cuda_last_error() };
    if done.is_err() || rc != 0 || launch != 0 {
        if !exec.is_null() {
            unsafe { spark_cuda_graph_destroy(exec) };
        }
        done?;
        return Err(format!("graph capture failed: CUDA error {rc}, launch {launch}"));
    }
    Ok(exec)
}

fn launch(graph: CudaGraphExec, stream: CudaStream) -> Result<(), String> {
    let rc = unsafe { spark_cuda_graph_launch(graph, stream) };
    if rc != 0 { Err(format!("graph launch failed: CUDA error {rc}")) } else { Ok(()) }
}

fn upload(dst: *mut c_void, src: &[u8]) {
    let rc = unsafe { spark_cuda_memcpy_h2d(dst, src.as_ptr() as *const c_void, src.len()) };
    assert_eq!(rc, 0, "cudaMemcpy H2D failed: {rc}");
}

/// Copies back on the default stream, which waits for the runner's stream.
fn host(src: *const c_void, bytes: usize) -> Vec<u8> {
    let mut v = vec![0u8; bytes];
    let rc = unsafe { spark_cuda_memcpy_d2h(v.as_mut_ptr() as *mut c_void, src, bytes) };
    assert_eq!(rc, 0, "cudaMemcpy D2H failed: {rc}");
    v
}

fn bf16(v: &[u8]) -> Vec<f32> {
    v.chunks(2).map(|b| f32::from_bits((u16::from_ne_bytes([b[0], b[1]]) as u32) << 16)).collect()
}

fn f32s(v: &[u8]) -> Vec<f32> {
    v.chunks(4).map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// |a - b| / |b|
fn distance(a: &[f32], b: &[f32]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum();
    (d / b.iter().map(|y| (*y as f64).powi(2)).sum::<f64>().max(1e-30)).sqrt()
}

fn device(host: &[u8]) -> Result<DeviceBuf, String> {
    let b = try_alloc(host.len())?;
    b.copy_from_slice(host);
    Ok(b)
}

fn zeroed(bytes: usize) -> Result<DeviceBuf, String> {
    let b = try_alloc(bytes)?;
    batch::clear(b.ptr, bytes);
    Ok(b)
}

/// The runner's stream. It is closed when this is dropped, after what it still does.
struct Stream(CudaStream);

impl Stream {
    fn open() -> Result<Self, String> {
        let mut stream: CudaStream = std::ptr::null_mut();
        let rc = unsafe { spark_cuda_stream_create(&mut stream) };
        if rc != 0 {
            return Err(format!("cudaStreamCreate failed: {rc}"));
        }
        #[cfg(test)]
        tests::OPEN.set(tests::OPEN.get() + 1);
        Ok(Self(stream))
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let _rc = unsafe { fuego_d3_stream_close(self.0) };
        #[cfg(test)]
        if _rc == 0 { tests::OPEN.set(tests::OPEN.get() - 1) }
    }
}

/// Checks the tensor's header, then uploads it.
fn load(store: &SafetensorsStore, name: &str, shape: &[usize]) -> Result<DeviceBuf, String> {
    device(&read(store, name, "BF16", shape)?)
}

/// The kernels index by shape, so a tensor with fewer bytes than its shape needs must not load.
fn check_meta(name: &str, m: &TensorMeta, dtype: &str, shape: &[usize]) -> Result<(), String> {
    if m.dtype != dtype || m.shape != shape {
        return Err(format!("{name}: expected {dtype} {shape:?}, found {} {:?}", m.dtype, m.shape));
    }
    let width = match dtype { "F8_E4M3" => 1, "BF16" => 2, "F32" => 4, _ => return Err(format!("{name}: unsupported dtype {dtype}")) };
    let (want, got) = (shape.iter().product::<usize>() * width, m.data_offsets[1].checked_sub(m.data_offsets[0]));
    if got != Some(want) {
        return Err(format!("{name}: expected {want} bytes, found offsets {:?}", m.data_offsets));
    }
    Ok(())
}

fn check(store: &SafetensorsStore, name: &str, dtype: &str, shape: &[usize]) -> Result<(), String> {
    check_meta(name, store.meta(name)?, dtype, shape)
}

fn read(store: &SafetensorsStore, name: &str, dtype: &str, shape: &[usize]) -> Result<Vec<u8>, String> {
    check(store, name, dtype, shape)?;
    store.read_bytes(name)
}

/// A matrix for the one-row passes, packed (see `packed`). Passes over more rows use the BF16 copy.
struct Row { w: DeviceBuf, base: DeviceBuf, first: DeviceBuf, escapes: DeviceBuf, m: usize, k: usize }

impl Row {
    fn new(bf16: &[u8], k: usize) -> Result<Self, String> {
        let p = pack(bf16, k);
        Ok(Self {
            w: device(&p.weights)?, base: device(&p.base)?, first: device(&bytes_of(&p.first))?,
            escapes: device(&p.escapes.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<_>>())?, m: p.rows, k,
        })
    }

    /// The BF16 tensor on the device, and its packed form.
    fn load(store: &SafetensorsStore, name: &str, m: usize, k: usize) -> Result<(DeviceBuf, Self), String> {
        let host = read(store, name, "BF16", &[m, k])?;
        Ok((device(&host)?, Self::new(&host, k)?))
    }
}

/// What a one-row product does with its result; the numbers are D3Row in drama3_kernels.cu.
#[derive(Clone, Copy)]
enum Out { Plain = 0, Add = 1, F32 = 2, Glu = 3, Expert = 4 }

struct FullAttention { proj: DeviceBuf, o: DeviceBuf, q_norm: DeviceBuf, k_norm: DeviceBuf, row_proj: Row, row_o: Row }

struct LinearAttention {
    qkv: DeviceBuf, z: DeviceBuf, a: DeviceBuf, b: DeviceBuf, conv: DeviceBuf,
    a_log: DeviceBuf, dt_bias: DeviceBuf, norm: DeviceBuf, o: DeviceBuf,
    /// [qkv | z | a | b]
    row_in: Row, row_o: Row,
}

enum Attention { Linear(LinearAttention), Full(FullAttention) }

struct SwiGlu { gate: DeviceBuf, up: DeviceBuf, down: DeviceBuf, width: usize, row_down: Row }

impl SwiGlu {
    /// Also returns the host bytes of [gate | up], which the owner packs with what it reads beside them.
    fn load(store: &SafetensorsStore, names: [String; 3], width: usize) -> Result<(Self, Vec<u8>), String> {
        let mut gate_up = read(store, &names[0], "BF16", &[width, H])?;
        let gate = device(&gate_up)?;
        let up = read(store, &names[1], "BF16", &[width, H])?;
        gate_up.extend(&up);
        let (down, row_down) = Row::load(store, &names[2], H, width)?;
        Ok((Self { gate, up: device(&up)?, down, width, row_down }, gate_up))
    }
}

/// Routed experts in FP8: gate rows then up rows per expert in `w13`, and one scale per 128x128 block.
struct Experts {
    router: DeviceBuf, w13: DeviceBuf, s13: DeviceBuf, w2: DeviceBuf, s2: DeviceBuf, shared: SwiGlu, shared_gate: DeviceBuf,
    /// [router | shared gate rows | shared up rows | shared_gate]
    row_in: Row,
}

impl Experts {
    fn load(store: &SafetensorsStore, prefix: &str) -> Result<Self, String> {
        const W: usize = EXPERT_I * H;
        const S: usize = (EXPERT_I / 128) * (H / 128) * 4;
        let (mut w13, mut s13) = (vec![0u8; EXPERTS * 2 * W], vec![0u8; EXPERTS * 2 * S]);
        let (mut w2, mut s2) = (vec![0u8; EXPERTS * W], vec![0u8; EXPERTS * S]);
        for e in 0..EXPERTS {
            for (name, slot, down) in [("gate_proj", 2 * e, false), ("up_proj", 2 * e + 1, false), ("down_proj", e, true)] {
                let (w, s) = if down { (&mut w2, &mut s2) } else { (&mut w13, &mut s13) };
                let (rows, cols) = if down { (H, EXPERT_I) } else { (EXPERT_I, H) };
                let name = format!("{prefix}.experts.{e}.{name}.weight");
                check(store, &name, "F8_E4M3", &[rows, cols])?;
                store.read_rows_into(&name, cols, 0, rows, &mut w[slot * W..][..W])?;
                let name = format!("{name}_scale_inv");
                check(store, &name, "F32", &[rows / 128, cols / 128])?;
                store.read_rows_into(&name, S, 0, 1, &mut s[slot * S..][..S])?;
            }
        }
        let names = ["gate_proj", "up_proj", "down_proj"].map(|n| format!("{prefix}.shared_expert.{n}.weight"));
        let (shared, gate_up) = SwiGlu::load(store, names, EXPERT_I)?;
        let mut rows = read(store, &format!("{prefix}.gate.weight"), "BF16", &[EXPERTS, H])?;
        let router = device(&rows)?;
        let gate = read(store, &format!("{prefix}.shared_expert_gate.weight"), "BF16", &[1, H])?;
        rows.extend(gate_up);
        rows.extend(&gate);
        Ok(Self {
            router, w13: device(&w13)?, s13: device(&s13)?, w2: device(&w2)?, s2: device(&s2)?,
            shared, shared_gate: device(&gate)?, row_in: Row::new(&rows, H)?,
        })
    }
}

struct Layer { attn_norm: DeviceBuf, attn: Attention, mlp_norm: DeviceBuf, experts: Experts }

impl Layer {
    fn load(store: &SafetensorsStore, i: usize, is_linear: bool) -> Result<Self, String> {
        let p = format!("model.language_model.layers.{i}");
        let attn = if is_linear {
            let get = |n: &str, shape: &[usize]| load(store, &format!("{p}.linear_attn.{n}"), shape);
            let mut rows = Vec::new();
            let mut part = |n: &str, m: usize| {
                let host = read(store, &format!("{p}.linear_attn.{n}"), "BF16", &[m, H])?;
                rows.extend(&host);
                device(&host)
            };
            let (qkv, z) = (part("in_proj_qkv.weight", LINEAR_QKV)?, part("in_proj_z.weight", LINEAR_V)?);
            let (a, b) = (part("in_proj_a.weight", LINEAR_HEADS)?, part("in_proj_b.weight", LINEAR_HEADS)?);
            let (o, row_o) = Row::load(store, &format!("{p}.linear_attn.out_proj.weight"), H, LINEAR_V)?;
            Attention::Linear(LinearAttention {
                qkv, z, a, b, o, row_o, row_in: Row::new(&rows, H)?,
                conv: get("conv1d.weight", &[LINEAR_QKV, 1, 4])?,
                a_log: get("A_log", &[LINEAR_HEADS])?,
                dt_bias: get("dt_bias", &[LINEAR_HEADS])?,
                norm: get("norm.weight", &[128])?,
            })
        } else {
            let p = format!("{p}.self_attn");
            let mut proj = read(store, &format!("{p}.q_proj.weight"), "BF16", &[2 * ATTN, H])?;
            proj.extend(read(store, &format!("{p}.k_proj.weight"), "BF16", &[512, H])?);
            proj.extend(read(store, &format!("{p}.v_proj.weight"), "BF16", &[512, H])?);
            let (o, row_o) = Row::load(store, &format!("{p}.o_proj.weight"), H, ATTN)?;
            Attention::Full(FullAttention {
                proj: device(&proj)?, row_proj: Row::new(&proj, H)?, o, row_o,
                q_norm: load(store, &format!("{p}.q_norm.weight"), &[256])?,
                k_norm: load(store, &format!("{p}.k_norm.weight"), &[256])?,
            })
        };
        Ok(Self {
            attn_norm: load(store, &format!("{p}.input_layernorm.weight"), &[H])?,
            attn,
            mlp_norm: load(store, &format!("{p}.post_attention_layernorm.weight"), &[H])?,
            experts: Experts::load(store, &format!("{p}.mlp"))?,
        })
    }
}

struct TowerLayer {
    row_mix: Row, row_mlp: Row,
    /// Predicts code i + 1 after residual layer i, always for one row; the shared layers have none.
    row_head: Option<Row>,
    codes: DeviceBuf, code_norm: DeviceBuf, hidden_norm: DeviceBuf, mix: DeviceBuf,
    attn_norm: DeviceBuf, attn: FullAttention, mlp_norm: DeviceBuf, mlp: SwiGlu, out_norm: DeviceBuf,
}

impl TowerLayer {
    fn load(store: &SafetensorsStore, i: usize) -> Result<Self, String> {
        let (p, table) = if i < SHARED_LAYERS {
            (format!("audio_decoder_mtp_shared.layers.{i}"), "semantic_embedding")
        } else {
            (format!("audio_decoder_mtp.layers.{}", i - SHARED_LAYERS), "codebook_embedding")
        };
        let get = |n: &str, shape: &[usize]| load(store, &format!("{p}.{n}.weight"), shape);
        let ffn = ["w1", "w3", "w2"].map(|n| format!("{p}.transformer_layer.feed_forward.{n}.weight"));
        let (mlp, gate_up) = SwiGlu::load(store, ffn, TOWER_I)?;
        let (mix, row_mix) = Row::load(store, &format!("{p}.eh_proj.weight"), H, 2 * H)?;
        let (proj, row_proj) = Row::load(store, &format!("{p}.transformer_layer.attention.wqkv.weight"), PROJ, H)?;
        let (o, row_o) = Row::load(store, &format!("{p}.transformer_layer.attention.wo.weight"), H, ATTN)?;
        let row_head = match i.checked_sub(SHARED_LAYERS) {
            Some(r) => Some(Row::new(&read(store, &format!("audio_decoder_mtp.heads.{r}.weight"), "BF16", &[CODEBOOK_SIZE, H])?, H)?),
            None => None,
        };
        Ok(Self {
            row_mix, row_mlp: Row::new(&gate_up, H)?, row_head, mix, mlp,
            codes: get(table, &[CODEBOOK_SIZE, H])?,
            code_norm: get("enorm", &[H])?,
            hidden_norm: get("hnorm", &[H])?,
            attn_norm: get("transformer_layer.attention_norm", &[H])?,
            attn: FullAttention {
                proj, o, row_proj, row_o,
                q_norm: get("transformer_layer.attention.q_norm", &[256])?,
                k_norm: get("transformer_layer.attention.k_norm", &[256])?,
            },
            mlp_norm: get("transformer_layer.ffn_norm", &[H])?,
            out_norm: get("final_layernorm", &[H])?,
        })
    }
}

/// cos and sin of the 32 rotary frequencies for every position.
fn rope_table(theta: f64, max_seq: usize) -> Result<DeviceBuf, String> {
    let mut t = Vec::with_capacity(max_seq * 64 * 4);
    for pos in 0..max_seq {
        let angle = |i: usize| pos as f64 * theta.powf(-(2.0 * i as f64) / 64.0);
        t.extend((0..32).flat_map(|i| (angle(i).cos() as f32).to_ne_bytes()));
        t.extend((0..32).flat_map(|i| (angle(i).sin() as f32).to_ne_bytes()));
    }
    device(&t)
}

/// Buffers every pass reuses. One sequence has at most CHUNK rows in a pass; a pass over several
/// takes all their rows, at most PASS_ROWS.
struct Scratch {
    normed: DeviceBuf, out: DeviceBuf, wide_a: DeviceBuf, wide_b: DeviceBuf, wide_c: DeviceBuf,
    small_a: DeviceBuf, small_b: DeviceBuf, router: DeviceBuf, ids: DeviceBuf, route: DeviceBuf, perm: DeviceBuf,
    items: DeviceBuf, xq: DeviceBuf, xs: DeviceBuf, act: DeviceBuf, pair_out: DeviceBuf,
    tower_x: DeviceBuf, tower_e: DeviceBuf, tower_extra: DeviceBuf, logits: DeviceBuf, mass: DeviceBuf,
}

impl Scratch {
    fn new() -> Result<Self, String> {
        let all = |bytes: usize| try_alloc(PASS_ROWS * bytes);
        Ok(Self {
            normed: all(H * 2)?, out: all(H * 2)?,
            // wide_c holds values of the linear attention, or the output of the shared expert.
            wide_a: all(PROJ * 2)?, wide_b: all(LINEAR_QKV * 2)?, wide_c: all(LINEAR_V * 2)?,
            small_a: all(LINEAR_HEADS * 2)?, small_b: all(LINEAR_HEADS * 2)?,
            router: all(EXPERTS * 4)?, ids: all(TOP_K * 4)?, route: all(TOP_K * 4)?, perm: all(TOP_K * 4)?,
            items: all(TOP_K * 3 * 4)?, xq: all(TOP_K * EXPERT_I)?, xs: all(TOP_K * 4 * 4)?,
            act: all(TOP_K * EXPERT_I * 2)?, pair_out: all(TOP_K * H * 2)?,
            tower_x: all(H * 2)?, tower_e: all(H * 2)?, tower_extra: all(H * 2)?,
            logits: try_alloc(CANDIDATES * 4)?,
            mass: try_alloc(66 * 8)?,
        })
    }
}

/// Relative differences between the packed one-row products and the plain ones.
#[derive(Debug)]
pub struct RowCheck {
    /// Single matrices, in FP32.
    pub products: Vec<(String, f64)>,
    /// What one block of a layer computes by itself, without the stream it is added to: the difference,
    /// and how far the plain block alone moves when the last bit of every 64th input value changes.
    pub blocks: Vec<(String, f64, f64)>,
    /// Blocks whose packed output is not added exactly to the stream they read.
    pub misplaced: Vec<String>,
}

/// Where the state of one sequence is: the runner's own, or a slot of a batch, in the same layout.
#[derive(Clone, Copy)]
struct Place {
    linear: *mut c_void,
    conv: *mut c_void,
    /// [cache, max_seq, 512] BF16
    kv: *mut c_void,
    /// Position of the first row of a pass, for the backbone and for the tower.
    pos: *const i32,
    tower_pos: *const i32,
}

fn past(ptr: *mut c_void, bytes: usize) -> *mut c_void {
    unsafe { (ptr as *mut u8).add(bytes) as *mut c_void }
}

/// A sampled frame and the two largest logits of each of its ten draws.
#[derive(Clone, Debug, PartialEq)]
pub struct Sampled {
    pub frame: Frame,
    pub top2: [[f32; 2]; NUM_CODEBOOKS],
}

/// Everything needed to continue a sequence, independent of the runner's later use.
pub struct Snapshot {
    rows: Vec<Frame>,
    sampled: Option<Frame>,
    linear: DeviceBuf,
    conv: DeviceBuf,
    kv: DeviceBuf,
    hidden: DeviceBuf,
}

impl Snapshot {
    pub fn rows(&self) -> &[Frame] {
        &self.rows
    }

    pub fn device_bytes(&self) -> usize {
        self.linear.bytes + self.conv.bytes + self.kv.bytes + self.hidden.bytes
    }

    /// Makes the linear attention's state not a number, so that a line gets such numbers in the middle of
    /// its next pass. For checks.
    #[doc(hidden)]
    pub fn spoil(&self) {
        let rc = unsafe { spark_cuda_memset(self.linear.ptr, 0xFF, self.linear.bytes) };
        assert_eq!(rc, 0, "cudaMemset failed: {rc}");
    }

    /// Whether every byte is the same, also those that `same_state` leaves out. For checks.
    #[doc(hidden)]
    pub fn same_bytes(&self, other: &Self) -> bool {
        self.same_state(other) && host(self.kv.ptr, self.kv.bytes) == host(other.kv.ptr, other.kv.bytes)
    }

    /// Whether both continue the same rows from the same bytes. The tower's caches of the last row do not
    /// count unless `sample` wrote them: the next draw does.
    pub fn same_state(&self, other: &Self) -> bool {
        let bytes = |b: &DeviceBuf| host(b.ptr, b.bytes);
        let same = |a: &DeviceBuf, b: &DeviceBuf| a.bytes == b.bytes && bytes(a) == bytes(b);
        if self.rows != other.rows || self.sampled != other.sampled || self.kv.bytes != other.kv.bytes {
            return false;
        }
        let (a, b, used) = (bytes(&self.kv), bytes(&other.kv), self.rows.len() * KV_ROW);
        let backbone = a.len() - 2 * TOWER_LAYERS * used;
        let kv = a.chunks(used.max(1)).zip(b.chunks(used.max(1))).enumerate().all(|(c, (a, b))| {
            let n = if c * used >= backbone && self.sampled.is_none() { used - KV_ROW } else { used };
            a[..n] == b[..n]
        });
        kv && same(&self.linear, &other.linear) && same(&self.conv, &other.conv) && same(&self.hidden, &other.hidden)
    }
}

/// Proof that cuBLASLt has the algorithms of the joined prompt products, see `Drama3Runner::join_prompts`.
pub struct JoinedPrompts(());

/// The BF16 weights of the prompt passes, outputs x inputs, and the number of the algorithm that cuBLASLt 13.1.1 chooses
/// for 512 rows. All bytes of the joined products were compared with these.
const JOINED_PRODUCTS: [(usize, usize, i32); 9] = [
    (LINEAR_QKV, H, 67), (LINEAR_V, H, 67), (LINEAR_HEADS, H, 67), (PROJ, H, 67), (EXPERT_I, H, 67), (TOWER_I, H, 67),
    (H, ATTN, 67), (H, EXPERT_I, 21), (H, TOWER_I, 67),
];
const JOINED_CUBLASLT: i32 = 130_101;

impl JoinedPrompts {
    /// The name in records and in `/health`. Another algorithm needs another name.
    pub const NAME: &str = "joined-512";

    /// Needs no weights, so that a server that cannot join ends its start at once. Nothing falls back to the usual products.
    pub fn prepare() -> Result<Self, String> {
        for (m, k, want) in JOINED_PRODUCTS {
            let (mut version, mut algorithm, mut rows) = (0, 0, 0);
            let rc = unsafe { fuego_d3_join_prepare(m as i32, k as i32, PASS_ROWS as i32, &mut version, &mut algorithm, &mut rows) };
            Self::check((m, k, want), rc, version, algorithm, rows)?;
        }
        Ok(Self(()))
    }

    fn check((m, k, want): (usize, usize, i32), rc: i32, version: i32, algorithm: i32, rows: i32) -> Result<(), String> {
        let what = format!("joined prompt products: weights {m} x {k}");
        if version != JOINED_CUBLASLT {
            return Err(format!("joined prompt products need cuBLASLt {JOINED_CUBLASLT}, and this is {version}"));
        }
        match rc {
            0 if algorithm != want => Err(format!("{what}: cuBLASLt chose algorithm {algorithm} and not {want}, which would give other bytes")),
            0 if rows != 0 => Err(format!("{what}: algorithm {want} does not take {rows} rows")),
            0 => Ok(()),
            _ if rc < 0 => Err(format!("{what}: CUDA error {}", -rc)),
            _ => Err(format!("{what}: cuBLASLt has no algorithm, status {rc}")),
        }
    }
}

/// The model on the GPU with one sequence. Its buffers and captured passes have the size `load` gave them, so
/// `cfg` and `max_seq` can only be read from outside:
/// ```no_run
/// fn rows(runner: &fuego_drama3::Drama3Runner) -> usize { runner.max_seq() + runner.cfg().vocab }
/// ```
/// ```compile_fail
/// fn longer(runner: &mut fuego_drama3::Drama3Runner) { runner.max_seq += 1; }
/// ```
/// ```compile_fail
/// fn wider(runner: &mut fuego_drama3::Drama3Runner) { runner.cfg.vocab += 1; }
/// ```
pub struct Drama3Runner {
    pub(crate) cfg: Drama3Config,
    pub(crate) max_seq: usize,
    /// When set, intermediate results are appended here by name, row after row. For comparison
    /// runs only: every entry is a blocking copy.
    pub trace: Option<BTreeMap<String, Vec<u8>>>,
    embed: DeviceBuf,
    books: DeviceBuf,
    layers: Vec<Layer>,
    norm: DeviceBuf,
    /// lm_head rows of [eos, semantic 0..4095]; no other main token can be drawn.
    lm_head: Row,
    tower: Vec<TowerLayer>,
    text_rope: DeviceBuf,
    tower_rope: DeviceBuf,
    s: Scratch,

    rows: Vec<Frame>,
    /// The frame whose codes the tower cache of the last row was written with.
    sampled: Option<Frame>,
    linear_state: DeviceBuf,
    conv_state: DeviceBuf,
    /// [cache, max_seq, 512] BF16; caches 2l and 2l + 1 are keys and values of full-attention layer l.
    kv: DeviceBuf,
    /// Final hidden rows; row 0 is the last row of the sequence between calls.
    hidden: DeviceBuf,
    /// Input frames, row 0 being the last row of the sequence between calls.
    d_frames: DeviceBuf,
    d_pos: DeviceBuf,
    d_tower_pos: DeviceBuf,
    d_control: DeviceBuf,
    d_sampled: DeviceBuf,
    d_forced: DeviceBuf,
    d_top2: DeviceBuf,
    /// Set by the kernels when router or head logits are not finite; cleared with the state.
    d_fault: DeviceBuf,
    /// `open`'s, for the calls.
    stream: CudaStream,
    products: Products,
    /// `draw_frame` and `append_one`.
    graphs: [CudaGraphExec; 2],
    /// Runs single rows like longer passes, without the packed products; set only by `check_row_products`.
    plain: bool,
    /// The last field, so that it is dropped after all memory that it works on.
    _open: Stream,
}

/// What `Drama3Runner` has beside the weights: its stream, and the memory for one sequence.
struct Room {
    s: Scratch, text_rope: DeviceBuf, tower_rope: DeviceBuf, linear_state: DeviceBuf, conv_state: DeviceBuf, kv: DeviceBuf, hidden: DeviceBuf,
    d_frames: DeviceBuf, d_pos: DeviceBuf, d_tower_pos: DeviceBuf, d_control: DeviceBuf, d_sampled: DeviceBuf, d_forced: DeviceBuf,
    d_top2: DeviceBuf, d_fault: DeviceBuf, products: Products, open: Stream,
}

impl Room {
    fn new(max_seq: usize, (text_theta, tower_theta): (f64, f64), n_linear: usize, n_full: usize) -> Result<Self, String> {
        let open = Stream::open()?; // the first, so that an error below drops it last
        Ok(Self {
            text_rope: rope_table(text_theta, max_seq)?, tower_rope: rope_table(tower_theta, max_seq)?, s: Scratch::new()?,
            linear_state: zeroed(n_linear * GDN_STATE)?, conv_state: zeroed(n_linear * CONV_STATE)?,
            kv: try_alloc(2 * n_full * max_seq * KV_ROW)?, hidden: try_alloc((CHUNK + 1) * H * 2)?,
            d_frames: try_alloc((CHUNK + 1) * COLS * 4)?, d_pos: try_alloc(4)?, d_tower_pos: try_alloc(4)?,
            d_control: try_alloc(WINDOW_AT + RAS_WINDOW * 4)?, d_sampled: try_alloc(COLS * 4)?, d_forced: try_alloc(COLS * 4)?,
            d_top2: try_alloc(NUM_CODEBOOKS * 8)?, d_fault: zeroed(4)?, products: Products::new(open.0)?, open,
        })
    }
}

const DRAW: usize = 0;
const APPEND: usize = 1;

impl Drop for Drama3Runner {
    fn drop(&mut self) {
        for g in self.graphs.into_iter().filter(|g| !g.is_null()) {
            unsafe { spark_cuda_graph_destroy(g) };
        }
    }
}

/// The context is refused before `weights` reads all files of the model.
fn checked_config(cfg: Drama3Config, max_seq: usize, weights: impl FnOnce() -> Result<(), String>) -> Result<Drama3Config, String> {
    cfg.check_context(max_seq)?;
    weights()?;
    Ok(cfg)
}

impl Drama3Runner {
    pub fn load(model_dir: &str, max_seq: usize) -> Result<Self, String> {
        let cfg = checked_config(Drama3Config::load(model_dir)?, max_seq, || crate::files::check_model(model_dir))?;
        let store = SafetensorsStore::open(model_dir)?;
        let layers = cfg.linear_layers.iter().enumerate()
            .map(|(i, &is_linear)| Layer::load(&store, i, is_linear))
            .collect::<Result<Vec<_>, _>>()?;
        let tower = (0..TOWER_LAYERS).map(|i| TowerLayer::load(&store, i)).collect::<Result<Vec<_>, _>>()?;
        check(&store, "lm_head.weight", "BF16", &[cfg.vocab, H])?;
        let mut lm_head = vec![0u8; CANDIDATES * H * 2];
        store.read_rows_into("lm_head.weight", H * 2, cfg.eos as usize, 1, &mut lm_head[..H * 2])?;
        store.read_rows_into("lm_head.weight", H * 2, cfg.semantic_begin as usize, CODEBOOK_SIZE, &mut lm_head[H * 2..])?;
        let n_linear = cfg.linear_layers.iter().filter(|&&l| l).count();
        let n_full = layers.len() - n_linear + TOWER_LAYERS;
        let (embed, books) = (
            load(&store, "model.language_model.embed_tokens.weight", &[cfg.vocab, H])?,
            load(&store, "audio_decoder.codebook_embeddings.weight", &[NUM_CODEBOOKS * CODEBOOK_SIZE, H])?,
        );
        let (norm, lm_head) = (load(&store, "model.language_model.norm.weight", &[H])?, Row::new(&lm_head, H)?);
        let Room {
            s, text_rope, tower_rope, linear_state, conv_state, kv, hidden, d_frames, d_pos, d_tower_pos, d_control, d_sampled, d_forced,
            d_top2, d_fault, products, open,
        } = Room::new(max_seq, (cfg.text_rope_theta, cfg.tower_rope_theta), n_linear, n_full)?;
        let mut runner = Self {
            embed, books, norm, lm_head, text_rope, tower_rope, layers, tower, s, cfg, max_seq, trace: None,
            rows: Vec::with_capacity(max_seq),
            sampled: None,
            linear_state, conv_state, kv, hidden, d_frames, d_pos, d_tower_pos, d_control, d_sampled, d_forced, d_top2, d_fault,
            stream: open.0,
            products,
            graphs: [std::ptr::null_mut(); 2],
            plain: false,
            _open: open,
        };
        runner.graphs[DRAW] = capture(runner.stream, || runner.draw_frame())?;
        runner.graphs[APPEND] = capture(runner.stream, || runner.append_one())?;
        Ok(runner)
    }

    pub fn cfg(&self) -> &Drama3Config {
        &self.cfg
    }

    /// Rows a sequence can have.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn rows(&self) -> &[Frame] {
        &self.rows
    }

    pub fn reset(&mut self) {
        self.rows.clear();
        self.sampled = None;
        for b in [&self.linear_state, &self.conv_state, &self.d_fault] {
            let rc = unsafe { spark_cuda_memset(b.ptr, 0, b.bytes) };
            assert_eq!(rc, 0, "cudaMemset failed: {rc}");
        }
    }

    /// Runs a prompt from an empty state. It is always cut at the end of the reference turn,
    /// because results depend slightly on how rows are cut: `resume` after `voice` then gives
    /// exactly the same numbers.
    pub fn prefill(&mut self, prompt: &Prompt) -> Result<(), String> {
        self.reset();
        self.advance(&prompt.rows[..prompt.reference_rows])?;
        self.advance(&prompt.rows[prompt.reference_rows..])
    }

    /// Runs only the reference turn of a prompt and returns the state after it.
    pub fn voice(&mut self, prompt: &Prompt) -> Result<Snapshot, String> {
        self.reset();
        self.advance(&prompt.rows[..prompt.reference_rows])?;
        self.snapshot()
    }

    /// `prefill` for a prompt whose reference turn `voice` already ran; refuses any other voice.
    pub fn resume(&mut self, voice: &Snapshot, prompt: &Prompt) -> Result<(), String> {
        prompt.check_voice(&voice.rows)?;
        self.restore(voice)?;
        self.advance(&prompt.rows[prompt.reference_rows..])
    }

    /// Appends rows to the current state, normally the frame `sample` returned. Prompts go through
    /// `prefill` or `resume`, which keep the cut that saved voices rely on.
    pub fn advance(&mut self, rows: &[Frame]) -> Result<(), String> {
        if self.rows.len() + rows.len() > self.max_seq {
            return Err(format!("{} rows do not fit the context of {}", self.rows.len() + rows.len(), self.max_seq));
        }
        self.check_tokens(rows)?;
        for chunk in rows.chunks(CHUNK) {
            let (pos, n) = (self.rows.len(), chunk.len());
            upload(at(&self.d_frames, COLS * 4), &bytes_of(chunk.as_flattened()));
            upload(self.d_pos.ptr, &(pos as i32).to_ne_bytes());
            if n == 1 {
                self.replay(APPEND, Self::append_one)?;
            } else {
                self.backbone(n);
            }
            // Rows whose next frame arrived in this chunk; the last earlier row is one of them
            // unless `sample` already wrote it with exactly this frame.
            let first = usize::from(pos == 0 || self.sampled == Some(chunk[0]));
            if first < n {
                upload(self.d_tower_pos.ptr, &((pos + first - 1) as i32).to_ne_bytes());
                self.tower_fill(first, n - first);
            }
            self.rows.extend_from_slice(chunk);
            self.sampled = None;
            self.copy(self.hidden.ptr, at(&self.hidden, n * H * 2), H * 2);
            self.copy(self.d_frames.ptr, at(&self.d_frames, n * COLS * 4), COLS * 4);
        }
        self.finish()
    }

    fn check_tokens(&self, rows: &[Frame]) -> Result<(), String> {
        match rows.iter().find(|r| r[0] < 0 || r[0] as usize >= self.cfg.vocab) {
            Some(row) => Err(format!("token {} is outside the vocabulary", row[0])),
            None => Ok(()),
        }
    }

    fn append_one(&mut self) -> Result<(), String> {
        self.backbone(1);
        Ok(())
    }

    fn draw_frame(&mut self) -> Result<(), String> {
        self.draw_with(self.d_sampled.ptr as *const i32)
    }

    /// Runs a captured pass. While tracing it runs directly, because `tap` copies to the host.
    fn replay(&mut self, graph: usize, pass: fn(&mut Self) -> Result<(), String>) -> Result<(), String> {
        if self.trace.is_some() {
            return pass(self);
        }
        launch(self.graphs[graph], self.stream)
    }

    /// Draws the frame after the last row. `step` selects the random numbers. With `forced`, the
    /// tower follows that frame's codes instead of the drawn ones, as in teacher forcing.
    pub fn sample(&mut self, params: &SamplerParams, step: u32, forced: Option<&Frame>) -> Result<Sampled, String> {
        self.sample_with(params, step, forced, RAS_WINDOW)
    }

    /// `sample` with the repeat rule looking at the last `window` rows only. For checks, which count with 0
    /// where the rule drew again.
    #[doc(hidden)]
    pub fn sample_with(&mut self, params: &SamplerParams, step: u32, forced: Option<&Frame>, window: usize) -> Result<Sampled, String> {
        params.validate()?;
        if self.rows.is_empty() {
            return Err("there is no row to sample from".into());
        }
        upload(self.d_control.ptr, &control(params, step, &self.rows[self.rows.len().saturating_sub(window)..]));
        upload(self.d_tower_pos.ptr, &((self.rows.len() - 1) as i32).to_ne_bytes());
        if let Some(f) = forced {
            upload(self.d_forced.ptr, &bytes_of(f));
        }
        if forced.is_some() {
            self.draw_with(self.d_forced.ptr as *const i32)?;
        } else {
            self.replay(DRAW, Self::draw_frame)?;
        }
        let mut frame_bytes = [0u8; COLS * 4];
        self.d_sampled.copy_to_slice(&mut frame_bytes);
        let mut top_bytes = [0u8; NUM_CODEBOOKS * 8];
        self.d_top2.copy_to_slice(&mut top_bytes);
        self.finish()?;
        let word = |b: &[u8], i: usize| [b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]];
        let frame: Frame = std::array::from_fn(|i| i32::from_ne_bytes(word(&frame_bytes, i)));
        self.sampled = Some(forced.copied().unwrap_or(frame));
        Ok(Sampled {
            frame,
            top2: std::array::from_fn(|c| std::array::from_fn(|j| f32::from_ne_bytes(word(&top_bytes, 2 * c + j)))),
        })
    }

    /// All ten draws of a frame; the tower reads the codes at `labels`.
    fn draw_with(&mut self, labels: *const i32) -> Result<(), String> {
        self.row(&self.lm_head, self.hidden.ptr, Out::F32, self.s.logits.ptr);
        self.tap("logits.0", self.s.logits.ptr, CANDIDATES * 4);
        self.draw(0)?;
        self.tower_begin(0, 1);
        for i in 0..TOWER_LAYERS {
            self.tower_layer(&self.place(), i, labels, 1);
            if let Some(head) = &self.tower[i].row_head {
                let col = i - SHARED_LAYERS + 1;
                self.row(head, self.s.tower_x.ptr, Out::F32, self.s.logits.ptr);
                self.tap(&format!("logits.{col}"), self.s.logits.ptr, CODEBOOK_SIZE * 4);
                self.draw(col)?;
            }
        }
        Ok(())
    }

    /// An error means that GPU memory is short; the state itself stays as it is.
    pub fn snapshot(&self) -> Result<Snapshot, String> {
        self.save(&self.rows, self.sampled, [self.linear_state.ptr, self.conv_state.ptr, self.kv.ptr, self.hidden.ptr])
    }

    /// Keys and values of every full-attention layer, backbone first, then the tower.
    fn caches(&self) -> usize {
        self.kv.bytes / (self.max_seq * KV_ROW)
    }

    /// Copies a state in the runner's layout: linear attention, convolution, caches, hidden row.
    fn save(&self, rows: &[Frame], sampled: Option<Frame>, [linear, conv, all_kv, hidden]: [*mut c_void; 4]) -> Result<Snapshot, String> {
        let snap = self.blank(rows, sampled)?;
        self.copy(snap.linear.ptr, linear, snap.linear.bytes);
        self.copy(snap.conv.ptr, conv, snap.conv.bytes);
        self.copy(snap.hidden.ptr, hidden, H * 2);
        self.save_caches(&snap, all_kv);
        // Another runner may read it from its own stream.
        let rc = unsafe { spark_cuda_stream_sync(self.stream) };
        assert_eq!(rc, 0, "cudaStreamSynchronize failed: {rc}");
        Ok(snap)
    }

    /// A snapshot after these rows, with nothing copied yet.
    fn blank(&self, rows: &[Frame], sampled: Option<Frame>) -> Result<Snapshot, String> {
        Ok(Snapshot {
            rows: rows.to_vec(), sampled, linear: try_alloc(self.linear_state.bytes)?, conv: try_alloc(self.conv_state.bytes)?,
            kv: try_alloc(self.caches() * rows.len() * KV_ROW)?, hidden: try_alloc(H * 2)?,
        })
    }

    /// Copies the keys and values of the snapshot's rows, which later rows leave as they are.
    fn save_caches(&self, snap: &Snapshot, all_kv: *mut c_void) {
        let used = snap.rows.len() * KV_ROW;
        for c in 0..self.caches() {
            self.copy(at(&snap.kv, c * used), past(all_kv, c * self.max_seq * KV_ROW), used);
        }
    }

    /// Continues exactly where the snapshot was taken. For a new prompt use `resume`.
    pub fn restore(&mut self, snap: &Snapshot) -> Result<(), String> {
        if snap.rows.len() > self.max_seq {
            return Err(format!("a snapshot of {} rows does not fit the context of {}", snap.rows.len(), self.max_seq));
        }
        self.copy(self.linear_state.ptr, snap.linear.ptr, snap.linear.bytes);
        self.copy(self.conv_state.ptr, snap.conv.ptr, snap.conv.bytes);
        self.copy(self.hidden.ptr, snap.hidden.ptr, H * 2);
        let used = snap.rows.len() * KV_ROW;
        for c in 0..self.caches() {
            self.copy(at(&self.kv, c * self.max_seq * KV_ROW), at(&snap.kv, c * used), used);
        }
        if let Some(last) = snap.rows.last() {
            upload(self.d_frames.ptr, &bytes_of(last));
        }
        upload(self.d_fault.ptr, &[0; 4]);
        self.rows.clone_from(&snap.rows);
        self.sampled = snap.sampled;
        self.finish()
    }

    fn place(&self) -> Place {
        Place {
            linear: self.linear_state.ptr, conv: self.conv_state.ptr, kv: self.kv.ptr,
            pos: self.d_pos.ptr as *const i32, tower_pos: self.d_tower_pos.ptr as *const i32,
        }
    }

    /// Whether a pass of n rows uses the packed one-row products.
    fn packed(&self, n: usize) -> bool {
        n == 1 && !self.plain
    }

    /// Runs every block of every layer, and every head, on the same row with the packed one-row products
    /// and with the plain ones that longer passes use. A block's own output is compared, because a few
    /// large channels of the stream would hide an error in it. Also compares every packed matrix with its
    /// plain copy before any rounding to BF16. Needs room for one more row. Leaves the current state unusable.
    pub fn check_row_products(&mut self, model_dir: &str) -> Result<RowCheck, String> {
        if self.rows.len() >= self.max_seq {
            return Err(format!("the check needs one more row after {}; the context is {}", self.rows.len(), self.max_seq));
        }
        let store = SafetensorsStore::open(model_dir)?;
        let last = *self.rows.last().ok_or("there is no row to continue from")?;
        upload(at(&self.d_frames, COLS * 4), &bytes_of(&last));
        upload(self.d_pos.ptr, &(self.rows.len() as i32).to_ne_bytes());
        // The tower cache of the last row is written here, as in `sample`.
        upload(self.d_tower_pos.ptr, &((self.rows.len() - 1) as i32).to_ne_bytes());
        // A label with ten different codes.
        let label: Frame = std::array::from_fn(|c| if c == 0 { self.cfg.semantic_begin + 17 } else { 17 + 391 * (c as i32 - 1) });
        upload(self.d_forced.ptr, &bytes_of(&label));
        let mut out = RowCheck { products: Vec::new(), blocks: Vec::new(), misplaced: Vec::new() };
        let h = at(&self.hidden, H * 2);
        // The last hidden row, repeated to the width a matrix needs.
        for i in 0..4 {
            self.copy(at(&self.s.wide_b, i * H * 2), self.hidden.ptr, H * 2);
        }
        let x = self.s.wide_b.ptr as *const c_void;
        let product = |r: &Self, name: String, row: &Row, parts: &[(&DeviceBuf, usize)]| {
            r.row(row, x, Out::F32, r.s.wide_a.ptr);
            let packed = f32s(&host(r.s.wide_a.ptr, row.m * 4));
            let mut plain = Vec::new();
            for &(w, m) in parts {
                r.linear_f32(w, x, r.s.wide_a.ptr, m, row.k, 1);
                plain.extend(f32s(&host(r.s.wide_a.ptr, m * 4)));
            }
            assert_eq!(packed.len(), plain.len());
            (name, distance(&packed, &plain))
        };
        let full = |r: &Self, name: &str, a: &FullAttention| {
            [product(r, format!("{name} qkv"), &a.row_proj, &[(&a.proj, PROJ)]), product(r, format!("{name} o"), &a.row_o, &[(&a.o, H)])]
        };
        for (i, l) in self.layers.iter().enumerate() {
            let name = format!("layer {i}");
            match &l.attn {
                Attention::Linear(a) => {
                    let parts = [(&a.qkv, LINEAR_QKV), (&a.z, LINEAR_V), (&a.a, LINEAR_HEADS), (&a.b, LINEAR_HEADS)];
                    out.products.push(product(self, format!("{name} in"), &a.row_in, &parts));
                    out.products.push(product(self, format!("{name} o"), &a.row_o, &[(&a.o, H)]));
                }
                Attention::Full(a) => out.products.extend(full(self, &name, a)),
            }
            let e = &l.experts;
            let parts = [(&e.router, EXPERTS), (&e.shared.gate, EXPERT_I), (&e.shared.up, EXPERT_I), (&e.shared_gate, 1)];
            out.products.push(product(self, format!("{name} mlp in"), &e.row_in, &parts));
            out.products.push(product(self, format!("{name} mlp down"), &e.shared.row_down, &[(&e.shared.down, H)]));
        }
        for (i, l) in self.tower.iter().enumerate() {
            let name = format!("tower {i}");
            out.products.push(product(self, format!("{name} mix"), &l.row_mix, &[(&l.mix, H)]));
            out.products.extend(full(self, &name, &l.attn));
            out.products.push(product(self, format!("{name} mlp in"), &l.row_mlp, &[(&l.mlp.gate, TOWER_I), (&l.mlp.up, TOWER_I)]));
            out.products.push(product(self, format!("{name} mlp down"), &l.mlp.row_down, &[(&l.mlp.down, H)]));
        }
        self.embed_rows(h, 1);
        let (mut i_linear, mut i_full) = (0, 0);
        for i in 0..self.layers.len() {
            let index = (i_linear, i_full);
            let states = if self.cfg.linear_layers[i] {
                i_linear += 1;
                vec![(at(&self.linear_state, index.0 * GDN_STATE), GDN_STATE), (at(&self.conv_state, index.0 * CONV_STATE), CONV_STATE)]
            } else {
                i_full += 1;
                Vec::new()
            };
            self.compare_block(&mut out, format!("layer {i} attention"), h, &states, true, &|r, from, to| r.attention_block(&r.place(), i, index, from, to, 1));
            self.plain = true;
            self.attention_block(&self.place(), i, index, h, h, 1);
            // The shared expert is most of the output, so the FP8 experts are also compared alone.
            self.compare_block(&mut out, format!("layer {i} FP8 experts"), h, &[], true, &|r, from, to| r.fp8_experts_block(i, from, to));
            self.compare_block(&mut out, format!("layer {i} experts"), h, &[], true, &|r, from, to| r.expert_block(i, from, to, 1));
            self.plain = true;
            self.expert_block(i, h, h, 1);
        }
        let head = |r: &Self, name: String, row: &Row, plain: DeviceBuf, x: *const c_void| {
            r.row(row, x, Out::F32, r.s.logits.ptr);
            let packed = f32s(&host(r.s.logits.ptr, row.m * 4));
            r.linear_f32(&plain, x, r.s.logits.ptr, row.m, H, 1);
            (name, distance(&packed, &f32s(&host(r.s.logits.ptr, row.m * 4))))
        };
        let mut main_head = vec![0u8; CANDIDATES * H * 2];
        store.read_rows_into("lm_head.weight", H * 2, self.cfg.eos as usize, 1, &mut main_head[..H * 2])?;
        store.read_rows_into("lm_head.weight", H * 2, self.cfg.semantic_begin as usize, CODEBOOK_SIZE, &mut main_head[H * 2..])?;
        out.products.push(head(self, "main head".into(), &self.lm_head, device(&main_head)?, self.hidden.ptr));
        self.tower_begin(0, 1);
        let labels = self.d_forced.ptr as *const i32;
        for i in 0..TOWER_LAYERS {
            let x = self.s.tower_x.ptr;
            self.compare_block(&mut out, format!("tower {i} mix"), x, &[], false, &|r, from, to| r.tower_mix(i, labels, from, to, 1));
            self.plain = true;
            self.tower_mix(i, labels, x, x, 1);
            self.compare_block(&mut out, format!("tower {i} attention"), x, &[], true, &|r, from, to| r.tower_attention(&r.place(), i, from, to, 1));
            self.plain = true;
            self.tower_attention(&self.place(), i, x, x, 1);
            self.compare_block(&mut out, format!("tower {i} mlp"), x, &[], true, &|r, from, to| r.tower_mlp(i, from, to, 1));
            self.plain = true;
            self.tower_mlp(i, x, x, 1);
            self.rms_norm(x, &self.tower[i].out_norm, x, 1);
            if let Some(row) = &self.tower[i].row_head {
                let name = format!("audio_decoder_mtp.heads.{}.weight", i - SHARED_LAYERS);
                let plain = load(&store, &name, &[CODEBOOK_SIZE, H])?;
                out.products.push(head(self, format!("code head {}", i - SHARED_LAYERS + 1), row, plain, x));
            }
        }
        self.plain = false;
        self.finish()?;
        Ok(out)
    }

    /// Runs `block` with the packed products, plain from a slightly changed input, and plain, each into a
    /// zeroed row. Then runs it packed in place: a block that `adds` must give exactly the stream plus its
    /// own output. Leaves the stream and `states` as they were.
    fn compare_block(
        &mut self, out: &mut RowCheck, name: String, stream: *mut c_void, states: &[(*mut c_void, usize)], adds: bool,
        block: &dyn Fn(&Self, *const c_void, *mut c_void),
    ) {
        let input = host(stream, H * 2);
        // The last bit of every 64th value: far less than what rounding to BF16 does to all of them.
        let mut nudged = input.clone();
        nudged.iter_mut().step_by(128).for_each(|low| *low ^= 1);
        let kept: Vec<_> = states.iter().map(|&(p, bytes)| (p, host(p, bytes))).collect();
        let own = DeviceBuf::alloc(H * 2);
        let mut run = |plain: bool, x: &[u8], to: *mut c_void| {
            self.plain = plain;
            upload(own.ptr, &[0; H * 2]);
            upload(stream, x);
            kept.iter().for_each(|(p, v)| upload(*p, v));
            block(self, stream, to);
            host(to, H * 2)
        };
        let packed = run(false, &input, own.ptr);
        let moved = run(true, &nudged, own.ptr);
        let plain = run(true, &input, own.ptr);
        let in_place = run(false, &input, stream);
        upload(stream, &input);
        kept.iter().for_each(|(p, v)| upload(*p, v));
        let mut want = packed.clone();
        if adds {
            upload(own.ptr, &input);
            upload(self.s.out.ptr, &packed);
            self.add(own.ptr, &self.s.out, 1);
            want = host(own.ptr, H * 2);
        }
        if bf16(&in_place) != bf16(&want) {
            out.misplaced.push(name.clone());
        }
        let plain = bf16(&plain);
        out.blocks.push((name, distance(&bf16(&packed), &plain), distance(&bf16(&moved), &plain)));
    }

    /// Waits for everything launched so far.
    fn synced(&self) -> Result<(), String> {
        let rc = unsafe { spark_cuda_stream_sync(self.stream) };
        let launch = unsafe { fuego_cuda_last_error() };
        if rc != 0 || launch != 0 {
            return Err(format!("CUDA error: sync {rc}, launch {launch}"));
        }
        Ok(())
    }

    fn finish(&self) -> Result<(), String> {
        self.synced()?;
        let mut fault = [0u8; 4];
        self.d_fault.copy_to_slice(&mut fault);
        if fault != [0; 4] {
            return Err("the model produced logits that are not finite; reset or restore before going on".into());
        }
        Ok(())
    }

    fn copy(&self, dst: *mut c_void, src: *const c_void, bytes: usize) {
        let rc = unsafe { spark_cuda_memcpy_d2d_async(dst, src, bytes, self.stream) };
        assert_eq!(rc, 0, "cudaMemcpyAsync D2D failed: {rc}");
    }

    /// From now on the BF16 products of a prompt pass take the rows of all its pieces at once, and those of a prompt read
    /// alone use the same algorithm, so that a line has the same bytes alone and in any company. They are not the bytes
    /// of the usual products. For the whole life of the runner: a voice read before belongs to the other products.
    pub fn join_prompts(&mut self, _: JoinedPrompts) {
        self.products.joined = true;
    }

    fn row(&self, r: &Row, x: *const c_void, out: Out, y: *mut c_void) {
        self.row_out(r, x, out, y, y as *mut f32, y as *mut f32)
    }

    fn row_out(&self, r: &Row, x: *const c_void, out: Out, y: *mut c_void, y2: *mut f32, y3: *mut f32) {
        unsafe {
            fuego_launch_d3_row(
                r.w.ptr as *const u8, r.base.ptr as *const u8, r.first.ptr as *const i32, r.escapes.ptr as *const u32,
                x, y, y2, y3, r.m as i32, r.k as i32, out as i32, self.stream,
            )
        }
    }

    fn linear_f32(&self, w: &DeviceBuf, x: *const c_void, y: *mut c_void, m: usize, k: usize, t: usize) {
        unsafe { fuego_launch_ds_bf16_linear(w.ptr, x, y as *mut f32, std::ptr::null_mut(), m as i32, k as i32, t as i32, 1.0, self.stream) }
    }

    fn add(&self, dst: *mut c_void, src: &DeviceBuf, t: usize) {
        unsafe { spark_launch_residual_add(dst, src.ptr, (t * H) as i32, self.stream) }
    }

    fn tap(&mut self, name: &str, ptr: *const c_void, bytes: usize) {
        if let Some(trace) = &mut self.trace {
            let out = trace.entry(name.to_string()).or_default();
            let start = out.len();
            out.resize(start + bytes, 0);
            let rc = unsafe { spark_cuda_memcpy_d2h(out[start..].as_mut_ptr() as *mut c_void, ptr, bytes) };
            assert_eq!(rc, 0, "cudaMemcpy D2H failed: {rc}");
        }
    }

    fn draw(&self, col: usize) -> Result<(), String> {
        let rc = unsafe {
            fuego_launch_d3_sample(
                self.s.logits.ptr as *const f32, self.d_control.ptr, at(&self.d_control, STEP_AT) as *const i32,
                at(&self.d_control, WINDOW_AT) as *const i32, self.s.mass.ptr, self.d_sampled.ptr as *mut i32, self.d_top2.ptr as *mut f32,
                self.d_fault.ptr as *mut i32,
                col as i32, self.cfg.eos, self.cfg.semantic_begin, self.stream,
            )
        };
        if rc != 0 { Err(format!("the sampler did not launch: CUDA error {rc}")) } else { Ok(()) }
    }

    fn rms_norm(&self, x: *const c_void, w: &DeviceBuf, y: *mut c_void, t: usize) {
        unsafe { spark_launch_rms_norm(x, w.ptr, y, t as i32, H as i32, self.cfg.eps, 2, self.stream) }
    }

    /// Runs frame rows 1..=n and leaves their final hidden states in hidden rows 1..=n.
    fn backbone(&mut self, n: usize) {
        let h = at(&self.hidden, H * 2);
        self.embed_rows(h, n);
        self.tap("embed", h, n * H * 2);
        let (mut i_linear, mut i_full) = (0, 0);
        for i in 0..self.layers.len() {
            self.backbone_layer(i, (i_linear, i_full), h, n);
            if self.cfg.linear_layers[i] { i_linear += 1 } else { i_full += 1 }
            self.tap(&format!("layer.{i}"), h, n * H * 2);
        }
        // In place: every thread of the norm reads its part of the row before it writes it.
        self.rms_norm(h, &self.norm, h, n);
        self.tap("hidden", h, n * H * 2);
    }

    /// Embeds frame rows 1..=n.
    fn embed_rows(&self, h: *mut c_void, n: usize) {
        unsafe {
            fuego_launch_d3_embed(
                at(&self.d_frames, COLS * 4) as *const i32, self.embed.ptr, self.books.ptr, h, n as i32,
                self.cfg.semantic_begin, self.stream,
            );
        }
    }

    /// h -> h
    fn backbone_layer(&self, i: usize, index: (usize, usize), h: *mut c_void, n: usize) {
        self.attention_block(&self.place(), i, index, h, h, n);
        self.expert_block(i, h, h, n);
    }

    /// to += attention of layer i on the stream `from`, which may be `to`. `index` counts the
    /// linear-attention and full-attention layers before this one.
    fn attention_block(&self, at: &Place, i: usize, index: (usize, usize), from: *const c_void, to: *mut c_void, n: usize) {
        let layer = &self.layers[i];
        self.rms_norm(from, &layer.attn_norm, self.s.normed.ptr, n);
        match &layer.attn {
            Attention::Linear(a) => self.linear_attention(at, a, index.0, to, n),
            Attention::Full(a) => self.full_attention(at.kv, at.pos, a, index.1, &self.text_rope, TEXT_LAYOUT, to, n),
        }
    }

    /// to += experts of layer i on the stream `from`, which may be `to`.
    fn expert_block(&self, i: usize, from: *const c_void, to: *mut c_void, n: usize) {
        let layer = &self.layers[i];
        self.rms_norm(from, &layer.mlp_norm, self.s.normed.ptr, n);
        if self.packed(n) {
            self.expert_row_in(&layer.experts);
            self.expert_row_out(&layer.experts, to);
        } else {
            self.expert_parts(&layer.experts, n);
            self.expert_sum(n);
            self.add(to, &self.s.out, n);
        }
    }

    /// `expert_block` for one row with the shared expert switched off, for `check_row_products`.
    fn fp8_experts_block(&self, i: usize, from: *const c_void, to: *mut c_void) {
        let layer = &self.layers[i];
        // sigmoid(-80) is 2e-35.
        let close = || upload(self.s.small_a.ptr, &(-80.0f32).to_ne_bytes());
        self.rms_norm(from, &layer.mlp_norm, self.s.normed.ptr, 1);
        if self.packed(1) {
            self.expert_row_in(&layer.experts);
            close();
            self.expert_row_out(&layer.experts, to);
        } else {
            self.expert_parts(&layer.experts, 1);
            close();
            self.expert_sum(1);
            self.add(to, &self.s.out, 1);
        }
    }

    /// h += attention(normed)
    fn linear_attention(&self, place: &Place, a: &LinearAttention, index: usize, h: *mut c_void, n: usize) {
        let s = &self.s;
        let x = s.normed.ptr;
        let (mut pa, mut pb, mut z) = (s.small_a.ptr, s.small_b.ptr, s.wide_a.ptr);
        if self.packed(n) {
            self.row(&a.row_in, x, Out::Plain, s.wide_a.ptr);
            z = at(&s.wide_a, LINEAR_QKV * 2);
            pa = at(&s.wide_a, (LINEAR_QKV + LINEAR_V) * 2);
            pb = at(&s.wide_a, (LINEAR_QKV + LINEAR_V + LINEAR_HEADS) * 2);
        } else {
            self.products.linear(&a.qkv, x, s.wide_a.ptr, LINEAR_QKV, H, n);
            self.products.linear(&a.a, x, pa, LINEAR_HEADS, H, n);
            self.products.linear(&a.b, x, pb, LINEAR_HEADS, H, n);
        }
        unsafe {
            fuego_launch_d3_conv(s.wide_a.ptr, a.conv.ptr, past(place.conv, index * CONV_STATE), s.wide_b.ptr, n as i32, self.stream);
            fuego_launch_d3_gdn(
                s.wide_b.ptr, pb, pa, a.a_log.ptr, a.dt_bias.ptr,
                past(place.linear, index * GDN_STATE) as *mut f32, s.wide_c.ptr, n as i32, self.stream,
            );
        }
        if !self.packed(n) {
            self.products.linear(&a.z, x, z, LINEAR_V, H, n);
        }
        unsafe { fuego_launch_d3_gated_norm(s.wide_c.ptr, z, a.norm.ptr, s.wide_b.ptr, n as i32, self.cfg.eps, self.stream) };
        self.project_out(&a.o, &a.row_o, s.wide_b.ptr, h, n);
    }

    /// h += w x
    fn project_out(&self, w: &DeviceBuf, row: &Row, x: *const c_void, h: *mut c_void, n: usize) {
        if self.packed(n) {
            self.row(row, x, Out::Add, h);
        } else {
            self.products.linear(w, x, self.s.out.ptr, H, row.k, n);
            self.add(h, &self.s.out, n);
        }
    }

    /// h += attention(normed)
    #[allow(clippy::too_many_arguments)]
    fn full_attention(
        &self, kv: *mut c_void, d_pos: *const i32, a: &FullAttention, index: usize, rope: &DeviceBuf, layout: (i32, i32, bool), h: *mut c_void, n: usize,
    ) {
        let s = &self.s;
        let cache = self.max_seq * KV_ROW;
        let (k, v) = (past(kv, 2 * index * cache), past(kv, (2 * index + 1) * cache));
        let (stride, gate, interleaved) = layout;
        if self.packed(n) {
            self.row(&a.row_proj, s.normed.ptr, Out::Plain, s.wide_a.ptr);
        } else {
            self.products.linear(&a.proj, s.normed.ptr, s.wide_a.ptr, PROJ, H, n);
        }
        unsafe {
            fuego_launch_d3_qk_norm_rope(
                s.wide_a.ptr, a.q_norm.ptr, a.k_norm.ptr, rope.ptr as *const f32, k, v,
                d_pos, n as i32, stride, interleaved as i32, self.cfg.eps, self.stream,
            );
            fuego_launch_d3_attention(s.wide_a.ptr, k, v, s.wide_b.ptr, d_pos, n as i32, stride, gate, self.stream);
        }
        self.project_out(&a.o, &a.row_o, s.wide_b.ptr, h, n);
    }

    /// x -> y through wide_a, wide_b.
    fn swiglu(&self, m: &SwiGlu, x: *const c_void, y: *mut c_void, n: usize) {
        let s = &self.s;
        self.products.linear(&m.gate, x, s.wide_a.ptr, m.width, H, n);
        self.products.linear(&m.up, x, s.wide_b.ptr, m.width, H, n);
        unsafe { spark_launch_swiglu(s.wide_a.ptr, s.wide_b.ptr, s.wide_a.ptr, (n * m.width) as i32, self.stream) };
        self.products.linear(&m.down, s.wide_a.ptr, y, H, m.width, n);
    }

    /// The router, the shared expert's activations and its gate for one row.
    fn expert_row_in(&self, e: &Experts) {
        let s = &self.s;
        self.row_out(&e.row_in, s.normed.ptr, Out::Expert, s.wide_a.ptr, s.router.ptr as *mut f32, s.small_a.ptr as *mut f32);
    }

    /// h += experts(normed) for one row, after `expert_row_in`.
    fn expert_row_out(&self, e: &Experts, h: *mut c_void) {
        let (s, d) = (&self.s, &e.shared.row_down);
        unsafe {
            fuego_launch_d3_experts_row(
                s.router.ptr as *const f32, s.normed.ptr, e.w13.ptr as *const u8, e.s13.ptr as *const f32,
                e.w2.ptr as *const u8, e.s2.ptr as *const f32, d.w.ptr as *const u8, d.base.ptr as *const u8,
                d.first.ptr as *const i32, d.escapes.ptr as *const u32, s.wide_a.ptr, s.small_a.ptr as *const f32,
                s.ids.ptr as *mut i32, s.route.ptr as *mut f32, s.act.ptr, h, self.d_fault.ptr as *mut i32, self.stream,
            );
        }
    }

    /// normed -> router, pair_out, and the shared expert's output and gate in wide_c and small_a.
    fn expert_parts(&self, e: &Experts, n: usize) {
        let (s, x) = (&self.s, self.s.normed.ptr);
        self.linear_f32(&e.router, x, s.router.ptr, EXPERTS, H, n);
        self.routed_experts(e, n);
        self.swiglu(&e.shared, x, s.wide_c.ptr, n);
        self.linear_f32(&e.shared_gate, x, s.small_a.ptr, 1, H, n);
    }

    /// normed, router -> pair_out for all rows of a pass.
    fn routed_experts(&self, e: &Experts, rows: usize) {
        let s = &self.s;
        assert!(rows <= PASS_ROWS);
        unsafe {
            fuego_launch_d3_experts(
                s.router.ptr as *const f32, s.normed.ptr, e.w13.ptr as *const u8, e.s13.ptr as *const f32,
                e.w2.ptr as *const u8, e.s2.ptr as *const f32, s.ids.ptr as *mut i32, s.route.ptr as *mut f32,
                s.perm.ptr as *mut i32, s.items.ptr as *mut i32, s.xq.ptr as *mut u8, s.xs.ptr as *mut f32,
                s.act.ptr, s.pair_out.ptr, self.d_fault.ptr as *mut i32, rows as i32, self.stream,
            );
        }
    }

    /// Those parts -> out
    fn expert_sum(&self, n: usize) {
        let s = &self.s;
        unsafe { fuego_launch_d3_expert_sum(s.pair_out.ptr, s.wide_c.ptr, s.small_a.ptr as *const f32, s.out.ptr, n as i32, self.stream) };
    }

    /// Writes the tower caches of frame rows first..first + n, each labelled by the row after it.
    fn tower_fill(&mut self, first: usize, n: usize) {
        self.tower_begin(first, n);
        let labels = at(&self.d_frames, (first + 1) * COLS * 4) as *const i32;
        for i in 0..TOWER_LAYERS {
            self.tower_layer(&self.place(), i, labels, n);
            self.tap(&format!("tower.{i}"), self.s.tower_x.ptr, n * H * 2);
        }
    }

    fn tower_begin(&self, first: usize, n: usize) {
        self.copy(self.s.tower_x.ptr, at(&self.hidden, first * H * 2), n * H * 2);
        unsafe {
            fuego_launch_d3_shared_input(
                at(&self.d_frames, first * COLS * 4) as *const i32, self.books.ptr, self.s.tower_extra.ptr, n as i32,
                self.cfg.semantic_begin, self.stream,
            );
        }
    }

    /// tower_x -> tower_x
    fn tower_layer(&self, at: &Place, i: usize, labels: *const i32, n: usize) {
        let x = self.s.tower_x.ptr;
        self.tower_mix(i, labels, x, x, n);
        self.tower_attention(at, i, x, x, n);
        self.tower_mlp(i, x, x, n);
        self.rms_norm(x, &self.tower[i].out_norm, x, n);
    }

    /// to = mix of the label's code and `from`, which may be `to`.
    fn tower_mix(&self, i: usize, labels: *const i32, from: *const c_void, to: *mut c_void, n: usize) {
        let (s, l) = (&self.s, &self.tower[i]);
        // Shared layers read code 0, residual layer r reads code r.
        let col = 1 + i.saturating_sub(SHARED_LAYERS);
        let extra = if i == 0 { s.tower_extra.ptr as *const c_void } else { std::ptr::null() };
        if self.packed(n) {
            unsafe {
                fuego_launch_d3_tower_input(
                    labels, l.codes.ptr, extra, l.code_norm.ptr, from, l.hidden_norm.ptr, s.wide_a.ptr, col as i32,
                    self.cfg.semantic_begin, self.cfg.eps, self.stream,
                );
            }
            self.row(&l.row_mix, s.wide_a.ptr, Out::Plain, to);
        } else {
            unsafe { fuego_launch_d3_tower_embed(labels, l.codes.ptr, extra, s.tower_e.ptr, n as i32, col as i32, self.cfg.semantic_begin, self.stream) };
            self.rms_norm(s.tower_e.ptr, &l.code_norm, s.normed.ptr, n);
            self.rms_norm(from, &l.hidden_norm, s.out.ptr, n);
            unsafe { fuego_launch_d3_concat(s.normed.ptr, s.out.ptr, s.wide_a.ptr, n as i32, self.stream) };
            self.products.linear(&l.mix, s.wide_a.ptr, to, H, 2 * H, n);
        }
    }

    /// to += attention of tower layer i on `from`, which may be `to`.
    fn tower_attention(&self, at: &Place, i: usize, from: *const c_void, to: *mut c_void, n: usize) {
        let l = &self.tower[i];
        self.rms_norm(from, &l.attn_norm, self.s.normed.ptr, n);
        let n_full = self.cfg.linear_layers.iter().filter(|&&l| !l).count();
        self.full_attention(at.kv, at.tower_pos, &l.attn, n_full + i, &self.tower_rope, TOWER_LAYOUT, to, n);
    }

    /// to += SwiGLU of tower layer i on `from`, which may be `to`.
    fn tower_mlp(&self, i: usize, from: *const c_void, to: *mut c_void, n: usize) {
        let (s, l) = (&self.s, &self.tower[i]);
        self.rms_norm(from, &l.mlp_norm, s.normed.ptr, n);
        if self.packed(n) {
            self.row(&l.row_mlp, s.normed.ptr, Out::Glu, s.wide_a.ptr);
            self.row(&l.mlp.row_down, s.wide_a.ptr, Out::Add, to);
        } else {
            self.swiglu(&l.mlp, s.normed.ptr, s.out.ptr, n);
            self.add(to, &s.out, n);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_context_beyond_the_model_is_refused_before_the_weights_are_read() {
        let cfg = Drama3Config::parse(&crate::config::tests::config().to_string()).unwrap();
        let error = checked_config(cfg.clone(), cfg.max_positions + 1, || panic!("the weights are read")).unwrap_err();
        assert!(error.contains("1 to 262144 rows; got 262145"), "{error}");
        assert_eq!(checked_config(cfg.clone(), 4096, || Err("other weights".into())).unwrap_err(), "other weights");
        assert_eq!(checked_config(cfg.clone(), cfg.max_positions, || Ok(())), Ok(cfg));
    }

    thread_local! {
        /// Streams of this thread that are open.
        pub static OPEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn memory_that_is_missing_is_an_error_and_leaves_no_stream_open() {
        let room = || Room::new(64, (1e6, 1e4), 1, 1);
        let mut good = 0;
        loop {
            failing::after(Some(good));
            match room() {
                Err(e) => assert!(e.starts_with("no GPU memory for "), "{e}"),
                Ok(_) => break,
            }
            assert_eq!(OPEN.get(), 0, "after {good} allocations");
            good += 1;
        }
        failing::after(None);
        assert!(good > 30, "only {good} allocations beside the weights");
        let made = room().unwrap();
        assert_eq!(OPEN.get(), 1);
        drop(made);
        assert_eq!(OPEN.get(), 0);
        // Weights: a packed matrix has four parts.
        for good in 0..4 {
            failing::after(Some(good));
            assert!(Row::new(&[0; 2 * 256], 256).is_err_and(|e| e.starts_with("no GPU memory for ")), "{good}");
        }
        failing::after(None);
    }

    #[test]
    fn a_tensor_must_hold_the_bytes_of_its_shape() {
        let meta = |dtype: &str, shape: &[usize], end| TensorMeta { dtype: dtype.into(), shape: shape.into(), data_offsets: [100, end] };
        assert!(check_meta("w", &meta("BF16", &[4, 8], 164), "BF16", &[4, 8]).is_ok());
        assert!(check_meta("w", &meta("F8_E4M3", &[4, 8], 132), "F8_E4M3", &[4, 8]).is_ok());
        for bad in [meta("BF16", &[4, 8], 162), meta("BF16", &[4, 8], 166), meta("BF16", &[4, 8], 90), meta("F32", &[4, 8], 228), meta("BF16", &[8, 4], 164)] {
            assert!(check_meta("w", &bad, "BF16", &[4, 8]).is_err(), "{bad:?}");
        }
    }
}
