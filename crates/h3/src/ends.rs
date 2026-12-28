//! Jointly pinned H3 block stack and effective front/back weights.

use crate::{
    bundle::{require_merge_formula, Recipe, FF, HEAD_DIM, QKV, TENSOR_COUNT, WIDTH},
    case::{check_digest, lower_hex},
    stack::{read_index, DigestSink, Stack, BLOCKS},
};
use fuego_bundle::{
    Dtype, MemoryBudget, PreparedBundle, Reservation, Tensor, Upload, VerifiedBundle, STAGING_BYTES,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{borrow::Cow, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StepPin {
    version: u32,
    stack_sha256: String,
    ends_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EndsConfig {
    mode: String,
    adapter_sha256: String,
    merge_formula: Option<serde_json::Value>,
}

pub struct StepBundle {
    stack: Stack,
    ends: PreparedBundle,
    resident_bytes: u64,
}

pub struct LoadedStep<W> {
    pub recipe: Recipe,
    pub blocks: [[W; TENSOR_COUNT]; BLOCKS],
    pub ends: VerifiedBundle<W>,
}

impl StepBundle {
    /// Check the joined index, every child index, and their component sizes.
    /// The caller supplies the trusted digest of the exact step.json bytes.
    pub fn open(root: &Path, digest: &str) -> Result<Self, String> {
        let bytes = read_index(root, "step.json")?;
        check_digest(Sha256::new().chain_update(&bytes), digest, "H3 step.json")?;
        let pin: StepPin =
            serde_json::from_slice(&bytes).map_err(|e| format!("H3 step.json: {e}"))?;
        if pin.version != 1 || !lower_hex(&pin.stack_sha256, 64) || !lower_hex(&pin.ends_sha256, 64)
        {
            return Err("invalid H3 step version or bundle pins".into());
        }
        let stack = Stack::open(root, &pin.stack_sha256)?;
        let recipe = stack.recipe();
        let ends = PreparedBundle::open_pinned(
            &root.join("ends"),
            "h3",
            recipe.variant(),
            &pin.ends_sha256,
        )?;
        let config: EndsConfig = ends.config("ends.json")?;
        require_merge_formula("H3 ends.json", config.merge_formula.as_ref())?;
        let identity = ends.identity();
        if config.mode != "merged"
            || !stack.matches_identity(
                &identity.upstream_repository,
                &identity.upstream_revision,
                &config.adapter_sha256,
            )
        {
            return Err("H3 ends model or merged adapter does not match the block stack".into());
        }
        validate_tensors(recipe, ends.tensors())?;
        let ends_resident = ends.reservation(&[])?.load_peak_bytes - STAGING_BYTES as u64;
        let resident_bytes = add(stack.resident_bytes(), ends_resident)?;
        Ok(Self {
            stack,
            ends,
            resident_bytes,
        })
    }

    pub fn recipe(&self) -> Recipe {
        self.stack.recipe()
    }

    pub fn reservation(&self, run_bytes: u64) -> Result<Reservation, String> {
        let load_peak_bytes = add(self.resident_bytes, STAGING_BYTES as u64)?;
        let peak_bytes = load_peak_bytes.max(add(self.resident_bytes, run_bytes)?);
        Ok(Reservation {
            load_peak_bytes,
            peak_bytes,
        })
    }

    /// Check component contents without retaining weight data or using CUDA.
    pub fn verify(self) -> Result<(), String> {
        let peak = self.reservation(0)?.load_peak_bytes;
        let budget = MemoryBudget {
            capacity_bytes: peak,
            available_bytes: peak,
        };
        self.ends.load(&mut DigestSink, budget)?;
        self.stack.verify()
    }

    /// Admit both inventories and the caller's compute buffers before uploading.
    /// Each child is streamed separately; failed loads release all prior buffers.
    pub fn load<U: Upload>(
        self,
        backend: &mut U,
        budget: MemoryBudget,
        run_bytes: u64,
    ) -> Result<LoadedStep<U::Weight>, String> {
        budget.admit(self.reservation(run_bytes)?)?;
        let recipe = self.stack.recipe();
        let ends = self.ends.load(backend, budget)?;
        let blocks = self.stack.load(backend, budget, 0)?;
        Ok(LoadedStep {
            recipe,
            blocks,
            ends,
        })
    }
}

fn add(a: u64, b: u64) -> Result<u64, String> {
    a.checked_add(b)
        .ok_or_else(|| "H3 step memory reservation overflow".into())
}

type Spec = (Cow<'static, str>, Dtype, &'static [usize]);

pub(crate) fn schema(recipe: Recipe) -> Vec<Spec> {
    use Dtype::{BF16, F16, F32};
    let mut specs = Vec::with_capacity(match recipe {
        Recipe::Fl2va => 32,
        Recipe::Singularity => 35,
    });
    let common: [(&str, Dtype, &[usize]); 14] = [
        ("video_patch_proj.weight", F32, &[WIDTH, 96]),
        ("video_patch_proj.bias", F32, &[WIDTH]),
        ("audio_patch_proj.weight", F32, &[WIDTH, 32]),
        ("audio_patch_proj.bias", F32, &[WIDTH]),
        ("condition_proj.weight", BF16, &[WIDTH, 5120]),
        ("condition_proj.bias", BF16, &[WIDTH]),
        ("rope.inv_freq", F32, &[16]),
        ("token_refiner.final_norm.weight", BF16, &[WIDTH]),
        ("final_layer.norm.weight", BF16, &[WIDTH]),
        ("final_layer.video_out.weight", F32, &[96, WIDTH]),
        ("final_layer.video_out.bias", F32, &[96]),
        ("final_layer.audio_out.weight", F32, &[32, WIDTH]),
        ("final_layer.audio_out.bias", F32, &[32]),
        (
            "final_layer.adaln_proj.linear.bias",
            if recipe == Recipe::Fl2va { F16 } else { BF16 },
            &[2 * WIDTH],
        ),
    ];
    specs.extend(common.map(|(name, dtype, shape)| (Cow::Borrowed(name), dtype, shape)));
    let refiner: [(&str, &[usize]); 8] = [
        ("norm1.weight", &[WIDTH]),
        ("attn.qkv_proj.weight", &[3 * QKV, WIDTH]),
        ("attn.q_norm.weight", &[HEAD_DIM]),
        ("attn.k_norm.weight", &[HEAD_DIM]),
        ("attn.out_proj.weight", &[WIDTH, QKV]),
        ("norm2.weight", &[WIDTH]),
        ("mlp.fc1.weight", &[2 * FF, WIDTH]),
        ("mlp.fc2.weight", &[WIDTH, FF]),
    ];
    for ordinal in 0..2 {
        specs.extend(refiner.map(|(name, shape)| {
            (
                Cow::Owned(format!("token_refiner.blocks.{ordinal}.{name}")),
                BF16,
                shape,
            )
        }));
    }
    let recipe_specs: &[(&str, Dtype, &[usize])] = match recipe {
        Recipe::Fl2va => &[
            ("adaln_t_table", F32, &[1025, 8]),
            ("final_layer.adaln_proj.linear.weight", F16, &[2 * WIDTH, 8]),
        ],
        Recipe::Singularity => &[
            ("time_embedder.proj_in.weight", F32, &[WIDTH, 256]),
            ("time_embedder.proj_in.bias", F32, &[WIDTH]),
            ("time_embedder.proj_out.weight", F32, &[2688, WIDTH]),
            ("time_embedder.proj_out.bias", F32, &[2688]),
            (
                "final_layer.adaln_proj.linear.weight",
                BF16,
                &[2 * WIDTH, 2688],
            ),
        ],
    };
    specs.extend(
        recipe_specs
            .iter()
            .map(|&(name, dtype, shape)| (Cow::Borrowed(name), dtype, shape)),
    );
    specs
}

fn validate_tensors<'a>(
    recipe: Recipe,
    tensors: impl Iterator<Item = &'a Tensor>,
) -> Result<(), String> {
    let specs = schema(recipe);
    let mut seen = 0u64;
    for tensor in tensors {
        let i = specs
            .iter()
            .position(|(name, _, _)| name == &tensor.name)
            .ok_or_else(|| format!("unexpected H3 ends tensor {:?}", tensor.name))?;
        let (name, dtype, shape) = &specs[i];
        if tensor.dtype != *dtype
            || !tensor
                .shape
                .iter()
                .copied()
                .eq(shape.iter().map(|&x| x as u64))
        {
            return Err(format!(
                "expected H3 ends tensor {name} to be {dtype:?} {shape:?}"
            ));
        }
        seen |= 1 << i;
    }
    if let Some((_, (name, _, _))) = specs.iter().enumerate().find(|(i, _)| seen & (1 << i) == 0) {
        return Err(format!("missing H3 ends tensor {name}"));
    }
    Ok(())
}
