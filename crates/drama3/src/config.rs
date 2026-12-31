use super::{CODEBOOK_SIZE, NUM_CODEBOOKS};
use serde_json::Value;

/// What varies at run time. The kernels fix the geometry, so `parse` rejects any other.
#[derive(Clone, Debug, PartialEq)]
pub struct Drama3Config {
    /// True for gated linear attention, false for full attention, per backbone layer.
    pub linear_layers: Vec<bool>,
    pub vocab: usize,
    pub max_positions: usize,
    pub eos: i32,
    pub semantic_begin: i32,
    pub eps: f32,
    pub text_rope_theta: f64,
    pub tower_rope_theta: f64,
}

impl Drama3Config {
    pub fn load(model_dir: &str) -> Result<Self, String> {
        let bytes = crate::files::read_model_file(model_dir, "config.json")?;
        Self::parse(std::str::from_utf8(&bytes).map_err(|e| format!("config.json: {e}"))?)
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let c: Value = serde_json::from_str(text).map_err(|e| format!("config.json: {e}"))?;
        let at = |path: &str| c.pointer(path).ok_or_else(|| format!("config.json: {path} is missing"));
        let int = |path: &str| at(path)?.as_i64().ok_or_else(|| format!("config.json: {path} is not an integer"));
        let float = |path: &str| at(path)?.as_f64().ok_or_else(|| format!("config.json: {path} is not a number"));
        for (path, want) in [
            ("/text_config/hidden_size", 2048),
            ("/text_config/num_attention_heads", 16),
            ("/text_config/num_key_value_heads", 2),
            ("/text_config/head_dim", 256),
            ("/text_config/linear_conv_kernel_dim", 4),
            ("/text_config/linear_key_head_dim", 128),
            ("/text_config/linear_value_head_dim", 128),
            ("/text_config/linear_num_key_heads", 16),
            ("/text_config/linear_num_value_heads", 32),
            ("/text_config/num_experts", 256),
            ("/text_config/num_experts_per_tok", 8),
            ("/text_config/moe_intermediate_size", 512),
            ("/text_config/shared_expert_intermediate_size", 512),
            ("/audio_decoder_config/dim", 2048),
            ("/audio_decoder_config/n_head", 16),
            ("/audio_decoder_config/n_local_heads", 2),
            ("/audio_decoder_config/head_dim", 256),
            ("/audio_decoder_config/intermediate_size", 6144),
            ("/audio_decoder_config/shared_enrichment_layers", 4),
            ("/audio_decoder_config/vq_backbone_codebooks", 1),
            ("/audio_decoder_config/num_codebooks", NUM_CODEBOOKS as i64),
            ("/audio_decoder_config/vocab_size", CODEBOOK_SIZE as i64),
            ("/quantization_config/weight_block_size/0", 128),
            ("/quantization_config/weight_block_size/1", 128),
        ] {
            let got = int(path)?;
            if got != want {
                return Err(format!("config.json: {path} is {got}, but the Drama 3 kernels need {want}"));
            }
        }
        for (path, want) in [
            ("/text_config/rope_parameters/partial_rotary_factor", 0.25),
            ("/audio_decoder_config/rotary_percent", 0.25),
        ] {
            if float(path)? != want {
                return Err(format!("config.json: {path} must be {want}"));
            }
        }
        let kinds = at("/text_config/layer_types")?.as_array().ok_or("config.json: layer_types is not a list")?;
        let linear_layers = kinds
            .iter()
            .map(|k| match k.as_str() {
                Some("linear_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                _ => Err(format!("config.json: unknown layer type {k}")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if linear_layers.len() as i64 != int("/text_config/num_hidden_layers")? {
            return Err("config.json: layer_types and num_hidden_layers disagree".into());
        }
        let eps = float("/text_config/rms_norm_eps")?;
        if float("/audio_decoder_config/norm_eps")? != eps {
            return Err("config.json: the backbone and the audio decoder must use the same norm epsilon".into());
        }
        let (vocab, eos) = (int("/text_config/vocab_size")?, int("/eos_token_id")?);
        let max_positions = int("/text_config/max_position_embeddings")?;
        let semantic_begin = int("/semantic_start_token_id")?;
        let semantic_end = int("/semantic_end_token_id")?;
        if semantic_begin < 0 || semantic_end >= vocab || !(0..vocab).contains(&eos) {
            return Err(format!("config.json: the end token and the semantic tokens must lie in the vocabulary of {vocab}"));
        }
        if (semantic_begin..=semantic_end).contains(&eos) {
            return Err("config.json: the end token must not be a semantic token".into());
        }
        if semantic_end - semantic_begin + 1 != CODEBOOK_SIZE as i64 {
            return Err(format!("config.json: the semantic token range must hold {CODEBOOK_SIZE} ids"));
        }
        Ok(Self {
            linear_layers,
            vocab: vocab as usize,
            max_positions: max_positions as usize,
            eos: eos as i32,
            semantic_begin: semantic_begin as i32,
            eps: eps as f32,
            text_rope_theta: float("/text_config/rope_parameters/rope_theta")?,
            tower_rope_theta: float("/audio_decoder_config/rope_base")?,
        })
    }

    pub fn check_context(&self, max_seq: usize) -> Result<(), String> {
        if max_seq == 0 || max_seq > self.max_positions {
            return Err(format!("the context must be 1 to {} rows; got {max_seq}", self.max_positions));
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) fn config() -> Value {
        json!({
            "eos_token_id": 248046, "semantic_start_token_id": 248099, "semantic_end_token_id": 252194,
            "text_config": {
                "hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
                "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32, "num_experts": 256,
                "num_experts_per_tok": 8, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
                "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"],
                "vocab_size": 252288, "rms_norm_eps": 1e-6, "max_position_embeddings": 262144,
                "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 1e7},
            },
            "audio_decoder_config": {
                "dim": 2048, "n_head": 16, "n_local_heads": 2, "head_dim": 256, "intermediate_size": 6144,
                "shared_enrichment_layers": 4, "vq_backbone_codebooks": 1, "num_codebooks": 10,
                "vocab_size": 4096, "norm_eps": 1e-6, "rotary_percent": 0.25, "rope_base": 1e7,
            },
            "quantization_config": {"weight_block_size": [128, 128]},
        })
    }

    #[test]
    fn reads_the_layer_plan_and_token_ids() {
        let c = Drama3Config::parse(&config().to_string()).unwrap();
        assert_eq!(c.linear_layers, [true, false]);
        assert_eq!((c.eos, c.semantic_begin, c.vocab), (248046, 248099, 252288));
        assert!(c.check_context(1).is_ok() && c.check_context(262144).is_ok());
        assert!(c.check_context(0).is_err() && c.check_context(262145).is_err());
    }

    #[test]
    fn rejects_a_geometry_the_kernels_do_not_have() {
        for (path, value) in [
            ("/text_config/num_experts", json!(128)),
            ("/quantization_config/weight_block_size/1", json!(32)),
            ("/semantic_end_token_id", json!(252195)),
            ("/text_config/layer_types/0", json!("sliding_attention")),
            ("/text_config/num_hidden_layers", json!(3)),
            ("/audio_decoder_config/rotary_percent", json!(1.0)),
            ("/audio_decoder_config/norm_eps", json!(1e-5)),
            ("/eos_token_id", json!(252288)),
            ("/eos_token_id", json!(248099)),
            ("/text_config/vocab_size", json!(252194)),
        ] {
            let mut c = config();
            *c.pointer_mut(path).unwrap() = value;
            assert!(Drama3Config::parse(&c.to_string()).is_err(), "{path}");
        }
    }
}
