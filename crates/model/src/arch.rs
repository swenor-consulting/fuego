//! Pluggable multi-model architecture traits & configs for Fuego.
//!
//! Keeps shared Blackwell sm_121a kernels, zero-NCCL RoCEv2 RDMA fabric, and OpenAI/SpecSched
//! serving 100% unified while letting each model family specialize its forward graph and drafter.

use fuego_kernels::CudaStream;
use serde::Deserialize;
use std::ffi::c_void;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelKind {
    MuseGlimmer,
    DeepSeekV41,
}

impl ModelKind {
    /// Auto-detect model family from `config.json` inside `model_dir`.
    pub fn detect(model_dir: &str) -> Result<Self, String> {
        let cfg_path = Path::new(model_dir).join("config.json");
        let txt = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {}", cfg_path.display(), e))?;
        let v: serde_json::Value =
            serde_json::from_str(&txt).map_err(|e| format!("invalid config.json: {}", e))?;
        let mtype = v
            .get("model_type")
            .and_then(|x| x.as_str())
            .unwrap_or("");
        if mtype.contains("deepseek_v41") || mtype.contains("deepseek_v4") {
            Ok(ModelKind::DeepSeekV41)
        } else {
            Ok(ModelKind::MuseGlimmer)
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct DsYarnRopeScaling {
    #[serde(default = "default_yarn_factor")]
    pub factor: f64,
    #[serde(default = "default_yarn_beta_fast")]
    pub beta_fast: f64,
    #[serde(default = "default_yarn_beta_slow")]
    pub beta_slow: f64,
    #[serde(default = "default_yarn_orig")]
    pub original_max_position_embeddings: usize,
}

fn default_yarn_factor() -> f64 { 16.0 }
fn default_yarn_beta_fast() -> f64 { 32.0 }
fn default_yarn_beta_slow() -> f64 { 1.0 }
fn default_yarn_orig() -> usize { 65536 }

impl Default for DsYarnRopeScaling {
    fn default() -> Self {
        Self {
            factor: 16.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            original_max_position_embeddings: 65536,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct DeepSeekV41TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    #[serde(default = "default_swiglu_limit")]
    pub swiglu_limit: f32,
    #[serde(default = "default_norm_eps")]
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    pub compress_rope_theta: f64,
    #[serde(default)]
    pub rope_scaling: DsYarnRopeScaling,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "default_route_scale")]
    pub routed_scaling_factor: f32,
    pub sliding_window: usize,
    pub compress_ratios: Vec<usize>,
    pub kv_source_layer_ids: Vec<usize>,
    pub index_source_layer_ids: Vec<usize>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    #[serde(default = "default_cand_src")]
    pub candidate_source_layer_id: i32,
    #[serde(default = "default_cand_topk")]
    pub candidate_topk_blocks: usize,
    #[serde(default = "default_cand_blk")]
    pub candidate_block_size: usize,
    #[serde(default = "default_hc_mult")]
    pub hc_mult: usize,
    #[serde(default = "default_hc_iters")]
    pub hc_sinkhorn_iters: usize,
    #[serde(default = "default_hc_eps")]
    pub hc_eps: f32,
    #[serde(default)]
    pub engram_layer_ids: Vec<usize>,
    #[serde(default)]
    pub engram_num_embeddings: Vec<usize>,
    #[serde(default)]
    pub engram_max_ngram_size: usize,
    #[serde(default)]
    pub engram_n_heads: usize,
    #[serde(default)]
    pub engram_head_dim: usize,
    #[serde(default = "default_engram_vocab")]
    pub engram_vocab_size: usize,
    #[serde(default = "default_engram_comp_vocab")]
    pub engram_compressed_vocab_size: usize,
    #[serde(default = "default_engram_pad")]
    pub engram_pad_token_id: u32,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    #[serde(default)]
    pub dspark_block_size: usize,
    #[serde(default)]
    pub dspark_noise_token_id: u32,
    #[serde(default)]
    pub dspark_target_layer_ids: Vec<usize>,
    #[serde(default)]
    pub dspark_markov_rank: usize,
    #[serde(default)]
    pub dspark_n_routed_experts: usize,
    #[serde(default)]
    pub dspark_num_experts_per_tok: usize,
}

fn default_swiglu_limit() -> f32 { 10.0 }
fn default_norm_eps() -> f32 { 1e-20 }
fn default_route_scale() -> f32 { 1.5 }
fn default_cand_src() -> i32 { 20 }
fn default_cand_topk() -> usize { 2048 }
fn default_cand_blk() -> usize { 8 }
fn default_hc_mult() -> usize { 4 }
fn default_hc_iters() -> usize { 20 }
fn default_hc_eps() -> f32 { 1e-6 }
pub(crate) const DS1214_ENGRAM_LAYER_IDS: [usize; 2] = [1, 14];

fn default_engram_vocab() -> usize { 16_000_000 }
fn default_engram_comp_vocab() -> usize { 99_092 }
fn default_engram_pad() -> u32 { 2 }

#[derive(Clone, Debug, Deserialize)]
pub struct DeepSeekV41ConfigFile {
    pub text_config: DeepSeekV41TextConfig,
}

impl DeepSeekV41TextConfig {
    pub fn load(model_dir: &str) -> Result<Self, String> {
        let p = Path::new(model_dir).join("config.json");
        let txt = std::fs::read_to_string(&p)
            .map_err(|e| format!("failed to read {}: {}", p.display(), e))?;
        let parsed: DeepSeekV41ConfigFile =
            serde_json::from_str(&txt).map_err(|e| format!("failed to parse DS1214 config: {}", e))?;
        Ok(parsed.text_config)
    }

    pub fn ds1214_default() -> Self {
        Self {
            vocab_size: 129280,
            hidden_size: 5120,
            moe_intermediate_size: 2304,
            num_hidden_layers: 40,
            num_attention_heads: 64,
            num_key_value_heads: 1,
            head_dim: 512,
            qk_rope_head_dim: 64,
            q_lora_rank: 1280,
            o_lora_rank: 1024,
            o_groups: 8,
            swiglu_limit: 10.0,
            rms_norm_eps: 1e-20,
            max_position_embeddings: 1_048_576,
            rope_theta: 10_000.0,
            compress_rope_theta: 160_000.0,
            rope_scaling: DsYarnRopeScaling::default(),
            n_routed_experts: 384,
            n_shared_experts: 1,
            num_experts_per_tok: 6,
            routed_scaling_factor: 1.5,
            sliding_window: 128,
            compress_ratios: {
                let mut v = vec![0, 0];
                v.extend(std::iter::repeat(2).take(18));
                v.extend(std::iter::repeat(1).take(20));
                v.extend([0, 0, 0]);
                v
            },
            kv_source_layer_ids: vec![2, 8, 14, 20],
            index_source_layer_ids: vec![2, 8, 14, 20, 24, 28, 32, 36],
            index_n_heads: 32,
            index_head_dim: 128,
            index_topk: 512,
            candidate_source_layer_id: 20,
            candidate_topk_blocks: 2048,
            candidate_block_size: 8,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            engram_layer_ids: DS1214_ENGRAM_LAYER_IDS.to_vec(),
            engram_num_embeddings: vec![384_006_168, 384_016_682],
            engram_max_ngram_size: 4,
            engram_n_heads: 8,
            engram_head_dim: 256,
            engram_vocab_size: 16_000_000,
            engram_compressed_vocab_size: 99_092,
            engram_pad_token_id: 2,
            num_nextn_predict_layers: 3,
            dspark_block_size: 5,
            dspark_noise_token_id: 128799,
            dspark_target_layer_ids: vec![37, 38, 39],
            dspark_markov_rank: 256,
            dspark_n_routed_experts: 128,
            dspark_num_experts_per_tok: 3,
        }
    }
}

/// Exact power-of-2 TP shard layout for DeepSeek-V4.1-Flash (TP = 1, 2, 4, 8).
/// Tensor-splits attention heads, o_groups, routed+shared expert intermediate dims, and vocab head
/// so every rank reads 1/TP of every selected expert with zero All-to-All load imbalance!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ds1214TpLayout {
    pub tp_rank: usize,
    pub tp_size: usize,
    pub q_head_start: usize,
    pub n_q_local: usize,
    pub o_group_start: usize,
    pub n_o_groups_local: usize,
    pub inter_start: usize,
    pub inter_local: usize,
    pub vocab_start: usize,
    pub vocab_local: usize,
}

impl Ds1214TpLayout {
    pub fn new(cfg: &DeepSeekV41TextConfig, tp_rank: usize, tp_size: usize) -> Self {
        assert!(matches!(tp_size, 1 | 2 | 4 | 8), "DS1214 TP supports 1, 2, 4, or 8");
        assert!(tp_rank < tp_size);
        assert_eq!(cfg.num_attention_heads % tp_size, 0);
        assert_eq!(cfg.o_groups % tp_size, 0);
        assert_eq!(cfg.moe_intermediate_size % tp_size, 0);
        assert_eq!(cfg.vocab_size % tp_size, 0);

        let n_q_local = cfg.num_attention_heads / tp_size;
        let n_o_groups_local = cfg.o_groups / tp_size;
        let inter_local = cfg.moe_intermediate_size / tp_size;
        let vocab_local = cfg.vocab_size / tp_size;
        assert_eq!(inter_local % 32, 0, "inter_local must align to MXFP4 32-elem blocks");

        Self {
            tp_rank,
            tp_size,
            q_head_start: tp_rank * n_q_local,
            n_q_local,
            o_group_start: tp_rank * n_o_groups_local,
            n_o_groups_local,
            inter_start: tp_rank * inter_local,
            inter_local,
            vocab_start: tp_rank * vocab_local,
            vocab_local,
        }
    }
}

/// Unified causal language model backend trait for Fuego's shared server & scheduler.
pub trait CausalLmRunner {
    fn model_kind(&self) -> ModelKind;
    fn vocab_size(&self) -> usize;
    fn hidden_size(&self) -> usize;
    fn tp_size(&self) -> usize;
    fn max_seq(&self) -> usize;
    fn decode_step_greedy(&mut self, token_id: u32, pos: i32) -> u32;
    fn verify_block_greedy(&mut self, block_tokens: &[u32], start_pos: i32, capture_draft: bool) -> Vec<u32>;
}

/// Unified speculative drafter trait (DFlash-2, DSpark, MTP, Eagle-3).
pub trait SpeculativeDrafter {
    fn block_size(&self) -> usize;
    fn reset_slot(&mut self, slot_id: usize);
    fn ingest_features(
        &mut self,
        slot_id: usize,
        d_feats: *const c_void,
        t_total: usize,
        t_valid: usize,
        kv_start_pos: usize,
        stream: CudaStream,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ds1214_tp_layouts_1_to_8() {
        let cfg = DeepSeekV41TextConfig::ds1214_default();
        for tp in [1usize, 2, 4, 8] {
            let mut sum_q = 0;
            let mut sum_og = 0;
            let mut sum_inter = 0;
            let mut sum_v = 0;
            for r in 0..tp {
                let l = Ds1214TpLayout::new(&cfg, r, tp);
                assert_eq!(l.inter_local % 32, 0);
                sum_q += l.n_q_local;
                sum_og += l.n_o_groups_local;
                sum_inter += l.inter_local;
                sum_v += l.vocab_local;
            }
            assert_eq!(sum_q, 64);
            assert_eq!(sum_og, 8);
            assert_eq!(sum_inter, 2304);
            assert_eq!(sum_v, 129280);
        }
    }
}
