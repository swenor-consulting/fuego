pub mod arch;
mod deepseek_checkpoint;
mod deepseek_graph_cache;
pub mod deepseek_v41;
pub mod dflash2;
pub mod engram;
pub mod muse;
pub mod safetensors;
pub mod tp;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerAttnKind {
    SlidingWindow(usize),
    GlobalNoPE,
}

#[derive(Clone, Debug)]
pub struct MuseGlimmerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub sliding_window: usize,
    pub rope_theta: f64,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcap: f32,
}

impl MuseGlimmerConfig {
    pub fn muse_1_5_30b() -> Self {
        Self {
            hidden_size: 6656,
            intermediate_size: 19968,
            num_layers: 52,
            num_q_heads: 32,
            num_kv_heads: 2,
            head_dim: 128,
            vocab_size: 202048,
            sliding_window: 2048,
            rope_theta: 500_000.0,
            qk_scale_factor: 3.87,
            output_multiplier: 0.19611613513818404,
            final_logit_softcap: 20.0,
        }
    }

    pub fn layer_kind(&self, layer_idx: usize) -> LayerAttnKind {
        if layer_idx % 4 == 3 {
            LayerAttnKind::GlobalNoPE
        } else {
            LayerAttnKind::SlidingWindow(self.sliding_window)
        }
    }
}

#[derive(Clone, Debug)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: [usize; 5],
}

impl DFlash2Config {
    pub fn muse_1_5_assistant() -> Self {
        Self {
            hidden_size: 6656,
            intermediate_size: 19968,
            num_layers: 5,
            block_size: 16,
            mask_token_id: 201818,
            target_layer_ids: [1, 13, 25, 37, 49],
        }
    }
}
