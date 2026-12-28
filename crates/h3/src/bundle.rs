// H3 tensor shapes follow Diffusers' transformer_minimax_h3.py at
// 0fe91f0368fa636e43701120873fd4270a2e0915; see NOTICE. Bundle names and
// packed projection order match the operator's adapter-applied checkpoint.
use fuego_bundle::{Dtype, MemoryBudget, PreparedBundle, Tensor, Upload};
use serde::Deserialize;
use std::path::Path;

pub(crate) const WIDTH: usize = 5376;
pub(crate) const HEADS: usize = 56;
pub(crate) const HEAD_DIM: usize = 128;
pub(crate) const QKV: usize = HEADS * HEAD_DIM;
pub(crate) const FF: usize = 14336;
pub(crate) const AFFINE: usize = 6 * WIDTH * 3;

pub(crate) const MERGE_FORMULA: &str = "bf16_delta_then_bf16_add";

pub(crate) fn require_merge_formula(
    name: &str,
    found: Option<&serde_json::Value>,
) -> Result<(), String> {
    if found.and_then(serde_json::Value::as_str) == Some(MERGE_FORMULA) {
        return Ok(());
    }
    let found = found.map_or_else(|| "<missing>".into(), ToString::to_string);
    Err(format!(
        "{name}: expected merge_formula {MERGE_FORMULA:?}, found {found}; export the bundle anew"
    ))
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Recipe {
    Fl2va,
    Singularity,
}

impl Recipe {
    pub(crate) fn variant(self) -> &'static str {
        match self {
            Self::Fl2va => "fl2va",
            Self::Singularity => "singularity",
        }
    }

    pub fn modulation_input(self) -> (Dtype, usize) {
        match self {
            Self::Fl2va => (Dtype::F32, 8),
            Self::Singularity => (Dtype::BF16, 2688),
        }
    }

    fn modulation_weight(self) -> Dtype {
        match self {
            Self::Fl2va => Dtype::F16,
            Self::Singularity => Dtype::BF16,
        }
    }
}

// Order is also the CUDA ABI (see cuda/block.cu:BlockWeights).
pub(crate) const TENSOR_COUNT: usize = 10;
pub(crate) fn schema(recipe: Recipe) -> [(&'static str, Dtype, &'static [usize]); TENSOR_COUNT] {
    use Dtype::BF16;
    [
        ("norm1.weight", BF16, &[WIDTH]),
        ("attn.qkv_proj.weight", BF16, &[3 * QKV, WIDTH]),
        ("attn.norm_q.weight", BF16, &[HEAD_DIM]),
        ("attn.norm_k.weight", BF16, &[HEAD_DIM]),
        ("attn.out_proj.weight", BF16, &[WIDTH, QKV]),
        ("norm2.weight", BF16, &[WIDTH]),
        ("mlp.fc1.weight", BF16, &[2 * FF, WIDTH]),
        ("mlp.fc2.weight", BF16, &[WIDTH, FF]),
        (
            "adaln_proj.linear.weight",
            recipe.modulation_weight(),
            match recipe {
                Recipe::Fl2va => &[AFFINE, 8],
                Recipe::Singularity => &[AFFINE, 2688],
            },
        ),
        (
            "adaln_proj.linear.bias",
            recipe.modulation_weight(),
            &[AFFINE],
        ),
    ]
}

fn check_tensors<'a>(
    recipe: Recipe,
    tensors: impl Iterator<Item = &'a Tensor>,
) -> Result<(), String> {
    let schema = schema(recipe);
    let mut seen = 0u16;
    for tensor in tensors {
        let i = schema
            .iter()
            .position(|(name, _, _)| *name == tensor.name)
            .ok_or_else(|| format!("unexpected H3 block tensor {:?}", tensor.name))?;
        let (name, dtype, shape) = schema[i];
        if tensor.dtype != dtype
            || !tensor
                .shape
                .iter()
                .copied()
                .eq(shape.iter().map(|&d| d as u64))
        {
            return Err(format!(
                "expected {name} to be {dtype:?} with shape {shape:?}"
            ));
        }
        seen |= 1 << i;
    }
    if let Some((_, (name, _, _))) = schema
        .iter()
        .enumerate()
        .find(|(i, _)| seen & (1 << i) == 0)
    {
        return Err(format!("missing H3 block tensor {name}"));
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    block: u8,
    mode: Option<String>,
    adapter_sha256: Option<String>,
    merge_formula: Option<serde_json::Value>,
}

pub struct LoadedBlock<W> {
    pub index: u8,
    pub recipe: Recipe,
    pub resident_bytes: u64,
    pub weights: [W; TENSOR_COUNT],
}

/// Loads one block of effective weights. Reserve all additional run buffers as
/// `run_bytes` before opening the bundle; the load and run peaks do not overlap.
pub fn load<U: Upload>(
    root: &Path,
    case: &crate::case::Case,
    backend: &mut U,
    budget: MemoryBudget,
    run_bytes: u64,
) -> Result<LoadedBlock<U::Weight>, String> {
    let recipe = case.recipe;
    let prepared = prepare_block(root, recipe, case.block, &case.bundle_sha256, None)?;
    if prepared.identity().upstream_revision != case.source_revision {
        return Err("bundle upstream revision does not match H3 case".into());
    }
    let mut reservation = prepared.reservation(&[])?;
    let resident = reservation.load_peak_bytes - fuego_bundle::STAGING_BYTES as u64;
    reservation.peak_bytes = reservation.peak_bytes.max(
        resident
            .checked_add(run_bytes)
            .ok_or("H3 run reservation overflow")?,
    );
    budget.admit(reservation)?;
    let weights = load_prepared(prepared, recipe, backend, budget)?;
    Ok(LoadedBlock {
        index: case.block,
        recipe,
        resident_bytes: resident,
        weights,
    })
}

pub(crate) fn prepare_block(
    root: &Path,
    recipe: Recipe,
    index: u8,
    digest: &str,
    stack_adapter: Option<&str>,
) -> Result<PreparedBundle, String> {
    let prepared = PreparedBundle::open_pinned(root, "h3", recipe.variant(), digest)?;
    let config: Config = prepared.config("block.json")?;
    check_block(&config, index)?;
    if let Some(expected) = stack_adapter {
        require_merge_formula("block.json", config.merge_formula.as_ref())?;
        let (Some(mode), Some(found)) = (config.mode, config.adapter_sha256) else {
            return Err("block.json lacks mode or adapter_sha256; export the stack anew".into());
        };
        if mode != "merged" || found != expected {
            return Err(format!(
                "expected mode \"merged\" and adapter {expected}, found mode {mode:?} and adapter {found:?}"
            ));
        }
    }
    check_tensors(recipe, prepared.tensors())?;
    Ok(prepared)
}

pub(crate) fn load_prepared<U: Upload>(
    prepared: PreparedBundle,
    recipe: Recipe,
    backend: &mut U,
    budget: MemoryBudget,
) -> Result<[U::Weight; TENSOR_COUNT], String> {
    let mut verified = prepared.load(backend, budget)?;
    // Preflight required every name, and load preserves the checked index.
    Ok(schema(recipe).map(|(name, _, _)| verified.weights.remove(name).unwrap().1))
}

fn check_block(config: &Config, expected_index: u8) -> Result<(), String> {
    if config.block != expected_index {
        return Err(format!(
            "H3 case requests block {expected_index}, bundle contains block {}",
            config.block
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(recipe: Recipe) -> Vec<Tensor> {
        schema(recipe)
            .iter()
            .map(|(name, dtype, shape)| Tensor {
                name: (*name).into(),
                dtype: *dtype,
                shape: shape.iter().map(|&x| x as u64).collect(),
                offset: 0,
                size: shape.iter().product::<usize>() * 2,
            })
            .collect()
    }

    #[test]
    fn refuses_a_bundle_config_for_another_block() {
        let config = serde_json::from_str(r#"{"block":1}"#).unwrap();
        assert_eq!(
            check_block(&config, 0).unwrap_err(),
            "H3 case requests block 0, bundle contains block 1"
        );
    }

    #[test]
    fn checks_one_blocks_index_before_upload() {
        for recipe in [Recipe::Singularity, Recipe::Fl2va] {
            let mut tensors = index(recipe);
            check_tensors(recipe, tensors.iter().rev()).unwrap();
            tensors[1].shape.swap(0, 1);
            assert!(check_tensors(recipe, tensors.iter())
                .unwrap_err()
                .contains("qkv_proj.weight"));
            tensors[1].shape.swap(0, 1);
            tensors[2].dtype = Dtype::F32;
            assert!(check_tensors(recipe, tensors.iter())
                .unwrap_err()
                .contains("norm_q.weight"));
            tensors[2].dtype = Dtype::BF16;
            tensors.pop();
            assert!(check_tensors(recipe, tensors.iter())
                .unwrap_err()
                .contains("missing H3 block tensor adaln_proj.linear.bias"));
        }
        assert!(check_tensors(Recipe::Fl2va, index(Recipe::Singularity).iter()).is_err());
    }
}
