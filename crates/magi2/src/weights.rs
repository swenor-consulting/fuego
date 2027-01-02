//! Resident 4-Ring-Spark MAGI-2 weight loader for `magi2_rank{r}_of_{w}.fpack`.
//! Loads all 40 layers' rank-local tensors (68.87 GB for world_size=4) directly into
//! GB10 unified GPU memory (`cudaMalloc`) in streaming 16 MiB chunks so peak staging RAM is tiny.

use crate::{
    config::{is_moe_layer, ShardPlan, NUM_LAYERS},
    cuda_ffi::{cuda_alloc_error, cudaFree, cudaMalloc, cudaMemcpy, CUDA_MEMCPY_H2D},
    pack::RankPackManifest,
};
use std::{
    collections::HashMap,
    ffi::c_void,
    fs::File,
    io::{Read, Seek, SeekFrom},
    os::fd::AsRawFd,
};

#[derive(Clone, Copy, Debug)]
pub struct W4Tensor {
    pub weight: *const c_void, // I8 [N, K/2]
    pub scale: *const f32,     // F32 [N]
    pub n: usize,
    pub k: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct MhcWeights {
    pub proj: *const f32, // F32 [24 * num_mod, 24576]
    pub bias: *const f32, // F32 [24]
}

#[derive(Clone, Copy, Debug)]
pub struct AttentionWeights {
    pub pre_norm: *const f32,   // F32 [6144 * num_mod]
    pub linear_g: *const f32,   // F32 [64 * num_mod, 6144]
    pub linear_qkv: W4Tensor,   // I8 [10240 * num_mod, 3072]
    pub linear_proj: W4Tensor,  // I8 [6144 * num_mod, 4096]
    pub q_norm: *const f32,     // F32 [128 * num_mod]
    pub k_norm: *const f32,     // F32 [128 * num_mod]
    pub sinks_dev: *const f32,  // F32 [64] on device
    pub sinks_host: [f32; 64],  // F32 [64] on host
}

#[derive(Clone, Copy, Debug)]
pub struct DenseMlpWeights {
    pub pre_norm: *const f32, // F32 [6144 * 3]
    pub gate_up: W4Tensor,    // I8 [32768 * 3, 3072]
    pub down: W4Tensor,       // I8 [6144 * 3, 8192]
}

#[derive(Clone, Copy, Debug)]
pub struct MoeMlpWeights {
    pub pre_norm: *const f32,      // F32 [6144 * 3]
    pub split_linear: W4Tensor,    // I8 [8192, 3072]
    pub merge_linear: W4Tensor,    // I8 [6144, 4096]
    pub shared_gate_up: W4Tensor,  // I8 [4096, 3072]
    pub shared_down: W4Tensor,     // I8 [6144, 1024]
    pub mod_gate_up: W4Tensor,     // I8 [12288, 3072]
    pub mod_down: W4Tensor,        // I8 [18432, 1024]
    pub router_weight: *const f32, // F32 [local_experts, 512]
    pub router_bias: *const f32,   // F32 [local_experts]
    pub w_gate_up: *const c_void,  // I8 [local_experts, 4096, 256]
    pub s_gate_up: *const f32,     // F32 [local_experts, 4096]
    pub w_down: *const c_void,     // I8 [local_experts, 512, 1024]
    pub s_down: *const f32,        // F32 [local_experts, 512]
}

#[derive(Clone, Copy, Debug)]
pub enum LayerMlpWeights {
    Dense(DenseMlpWeights),
    Moe(MoeMlpWeights),
}

#[derive(Clone, Copy, Debug)]
pub struct LayerWeights {
    pub layer_idx: usize,
    pub num_mod: usize,
    pub mhc_attn: MhcWeights,
    pub attn: AttentionWeights,
    pub mhc_mlp: MhcWeights,
    pub mlp: LayerMlpWeights,
}

#[derive(Clone, Copy, Debug)]
pub struct AdapterWeights {
    pub video_emb_w: *const f32, // F32 [24576, 48]
    pub video_emb_b: *const f32, // F32 [24576]
    pub audio_emb_w: *const f32, // F32 [24576, 64]
    pub audio_emb_b: *const f32, // F32 [24576]
    pub text_emb_w: *const f32,  // F32 [24576, 5120]
    pub text_emb_b: *const f32,  // F32 [24576]
    pub final_video_w: *const f32, // F32 [48, 24576]
    pub final_audio_w: *const f32, // F32 [64, 24576]
}

pub struct ResidentWeights {
    pub plan: ShardPlan,
    pub adapters: AdapterWeights,
    pub layers: Vec<LayerWeights>,
    pub total_device_bytes: usize,
    /// Single contiguous or per-layer device allocations freed on Drop.
    allocs: Vec<*mut c_void>,
}

impl Drop for ResidentWeights {
    fn drop(&mut self) {
        for ptr in self.allocs.drain(..) {
            if !ptr.is_null() {
                unsafe { cudaFree(ptr) };
            }
        }
    }
}

/// A rank pack and its manifest, bound before CUDA allocation or connection.
pub struct CheckedRankPack {
    file: File,
    manifest: RankPackManifest,
    plan: ShardPlan,
}

impl CheckedRankPack {
    pub fn new(mut file: File, manifest: RankPackManifest) -> Result<Self, String> {
        manifest.verify_pack_header(&mut file)?;
        let plan = ShardPlan::new(manifest.rank, manifest.world_size)?;
        Ok(Self { file, manifest, plan })
    }

    pub fn source_checksums_sha256(&self) -> &str {
        &self.manifest.source_checksums_sha256
    }

    /// Pass `None` for all layers or `Some(layer)` for one layer.
    pub fn load(self, only_layer: Option<usize>) -> Result<ResidentWeights, String> {
        let Self { mut file, manifest, plan } = self;

        // Filter which tensors we load (either all 40 layers or adapters + single target layer)
        let keep_tensor = |name: &str| -> bool {
            match only_layer {
                None => true,
                Some(li) => {
                    name.starts_with("pre_adapter.")
                        || name.starts_with("post_adapter.")
                        || name.starts_with(&format!("block.layers.{li}."))
                }
            }
        };

        let mut total_bytes: usize = 0;
        let mut allocs = Vec::new();
        let mut ptr_map: HashMap<String, (*const c_void, Vec<usize>)> = HashMap::new();
        let mut host_sinks: HashMap<usize, [f32; 64]> = HashMap::new();

        let mut staging = vec![0u8; 32 * 1024 * 1024];
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(1) as u64;
        let page_floor = |offset: u64| offset - offset % page_size;

        for entry in &manifest.tensors {
            if !keep_tensor(&entry.name) {
                continue;
            }
            let nbytes = entry.nbytes as usize;
            let mut dptr = std::ptr::null_mut();
            let rc = unsafe { cudaMalloc(&mut dptr, nbytes.max(16)) };
            if rc != 0 {
                return Err(format!(
                    "{} (loaded so far {:.2} GB)",
                    cuda_alloc_error(
                        format_args!("cudaMalloc({nbytes}) for tensor {}", entry.name),
                        rc,
                    ),
                    total_bytes as f64 / 1e9
                ));
            }
            allocs.push(dptr);
            total_bytes += nbytes;

            file.seek(SeekFrom::Start(entry.offset))
                .map_err(|e| e.to_string())?;
            let mut copied = 0usize;
            let mut advised = page_floor(entry.offset);
            while copied < nbytes {
                let chunk = (nbytes - copied).min(staging.len());
                file.read_exact(&mut staging[..chunk])
                    .map_err(|e| format!("read {}: {e}", entry.name))?;
                let rc = unsafe {
                    cudaMemcpy(
                        (dptr as *mut u8).add(copied).cast(),
                        staging.as_ptr().cast(),
                        chunk,
                        CUDA_MEMCPY_H2D,
                    )
                };
                if rc != 0 {
                    return Err(format!("cudaMemcpy H2D failed for {} rc={rc}", entry.name));
                }
                if entry.name.ends_with(".attention.sinks") && nbytes == 64 * 4 {
                    if let Some(li) = parse_layer_idx(&entry.name) {
                        let mut arr = [0.0f32; 64];
                        for i in 0..64 {
                            arr[i] = f32::from_le_bytes([
                                staging[i * 4],
                                staging[i * 4 + 1],
                                staging[i * 4 + 2],
                                staging[i * 4 + 3],
                            ]);
                        }
                        host_sinks.insert(li, arr);
                    }
                }
                copied += chunk;
                let end = page_floor(entry.offset + copied as u64);
                if end > advised {
                    // Ignore unsupported advice; loading does not depend on eviction.
                    unsafe {
                        libc::posix_fadvise(file.as_raw_fd(), advised as libc::off_t,
                            (end - advised) as libc::off_t, libc::POSIX_FADV_DONTNEED);
                    }
                    advised = end;
                }
            }
            ptr_map.insert(entry.name.clone(), (dptr as *const c_void, entry.shape.clone()));
        }

        let get_f32 = |name: &str| -> Result<*const f32, String> {
            ptr_map
                .get(name)
                .map(|(p, _)| *p as *const f32)
                .ok_or_else(|| format!("missing tensor {name}"))
        };
        let get_w4 = |prefix: &str| -> Result<W4Tensor, String> {
            let (wp, wsh) = ptr_map
                .get(&format!("{prefix}.weight"))
                .ok_or_else(|| format!("missing {prefix}.weight"))?;
            let (sp, _) = ptr_map
                .get(&format!("{prefix}.weight_scale"))
                .ok_or_else(|| format!("missing {prefix}.weight_scale"))?;
            Ok(W4Tensor {
                weight: *wp,
                scale: *sp as *const f32,
                n: wsh[0],
                k: wsh[1] * 2,
            })
        };

        let adapters = AdapterWeights {
            video_emb_w: get_f32("pre_adapter.video_embedder.weight")?,
            video_emb_b: get_f32("pre_adapter.video_embedder.bias")?,
            audio_emb_w: get_f32("pre_adapter.audio_embedder.weight")?,
            audio_emb_b: get_f32("pre_adapter.audio_embedder.bias")?,
            text_emb_w: get_f32("pre_adapter.text_embedder.weight")?,
            text_emb_b: get_f32("pre_adapter.text_embedder.bias")?,
            final_video_w: get_f32("post_adapter.final_linear_video.weight")?,
            final_audio_w: get_f32("post_adapter.final_linear_audio.weight")?,
        };

        let layer_indices: Vec<usize> = match only_layer {
            Some(li) => vec![li],
            None => (0..NUM_LAYERS).collect(),
        };

        let mut layers = Vec::with_capacity(layer_indices.len());
        for li in layer_indices {
            let p = format!("block.layers.{li}");
            let num_mod = if is_moe_layer(li) { 1 } else { 3 };
            let mhc_attn = MhcWeights {
                proj: get_f32(&format!("{p}.mhc_attn.proj.weight"))?,
                bias: get_f32(&format!("{p}.mhc_attn.bias"))?,
            };
            let mhc_mlp = MhcWeights {
                proj: get_f32(&format!("{p}.mhc_mlp.proj.weight"))?,
                bias: get_f32(&format!("{p}.mhc_mlp.bias"))?,
            };
            let attn = AttentionWeights {
                pre_norm: get_f32(&format!("{p}.attention.pre_norm.weight"))?,
                linear_g: get_f32(&format!("{p}.attention.linear_g.weight"))?,
                linear_qkv: get_w4(&format!("{p}.attention.linear_qkv"))?,
                linear_proj: get_w4(&format!("{p}.attention.linear_proj"))?,
                q_norm: get_f32(&format!("{p}.attention.q_norm.weight"))?,
                k_norm: get_f32(&format!("{p}.attention.k_norm.weight"))?,
                sinks_dev: get_f32(&format!("{p}.attention.sinks"))?,
                sinks_host: *host_sinks
                    .get(&li)
                    .ok_or_else(|| format!("missing sinks host copy for layer {li}"))?,
            };
            let mlp = if is_moe_layer(li) {
                let (wgu, _) = ptr_map
                    .get(&format!("{p}.mlp.moe_mlp.W_gate_up.weight"))
                    .ok_or_else(|| format!("missing {p} W_gate_up"))?;
                let (wdn, _) = ptr_map
                    .get(&format!("{p}.mlp.moe_mlp.W_down.weight"))
                    .ok_or_else(|| format!("missing {p} W_down"))?;
                LayerMlpWeights::Moe(MoeMlpWeights {
                    pre_norm: get_f32(&format!("{p}.mlp.pre_norm.weight"))?,
                    split_linear: get_w4(&format!("{p}.mlp.split_linear"))?,
                    merge_linear: get_w4(&format!("{p}.mlp.merge_linear"))?,
                    shared_gate_up: get_w4(&format!("{p}.mlp.shared_gate_up_proj"))?,
                    shared_down: get_w4(&format!("{p}.mlp.shared_down_proj"))?,
                    mod_gate_up: get_w4(&format!("{p}.mlp.modality_gate_up_proj"))?,
                    mod_down: get_w4(&format!("{p}.mlp.modality_down_proj"))?,
                    router_weight: get_f32(&format!("{p}.mlp.moe_mlp.router.weight"))?,
                    router_bias: get_f32(&format!("{p}.mlp.moe_mlp.router.expert_bias"))?,
                    w_gate_up: *wgu,
                    s_gate_up: get_f32(&format!("{p}.mlp.moe_mlp.W_gate_up.weight_scale"))?,
                    w_down: *wdn,
                    s_down: get_f32(&format!("{p}.mlp.moe_mlp.W_down.weight_scale"))?,
                })
            } else {
                LayerMlpWeights::Dense(DenseMlpWeights {
                    pre_norm: get_f32(&format!("{p}.mlp.pre_norm.weight"))?,
                    gate_up: get_w4(&format!("{p}.mlp.gate_up_proj"))?,
                    down: get_w4(&format!("{p}.mlp.down_proj"))?,
                })
            };
            layers.push(LayerWeights {
                layer_idx: li,
                num_mod,
                mhc_attn,
                attn,
                mhc_mlp,
                mlp,
            });
        }

        Ok(ResidentWeights {
            plan,
            adapters,
            layers,
            total_device_bytes: total_bytes,
            allocs,
        })
    }
}

impl ResidentWeights {
    /// Check a local pack and load only from the same open handle.
    pub fn load_pack(file: File, manifest: RankPackManifest, only_layer: Option<usize>) -> Result<Self, String> {
        CheckedRankPack::new(file, manifest)?.load(only_layer)
    }
}

fn parse_layer_idx(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("block.layers.")?;
    let end = rest.find('.')?;
    rest[..end].parse().ok()
}
