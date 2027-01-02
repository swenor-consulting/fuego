//! Exact MAGI-2 (482B INT4-ConvRot) architectural constants and 4-Ring-Spark sharding geometry.

pub const NUM_LAYERS: usize = 40;
pub const HIDDEN_SIZE: usize = 6144;
pub const NUM_STREAMS: usize = 4;
pub const WIDE_HIDDEN: usize = HIDDEN_SIZE * NUM_STREAMS; // 24576
// mHC mix/post put the local row count in CUDA grid Y.
pub const MAX_SINGLE_RANK_ROWS: usize = 65_535;
// Both CUDA Sol attention tile dimensions are 64 rows.
pub(crate) const SOL_TILE_ROWS: usize = 64;
// Sol's CUDA score array and mean buffers hold 2048 tiles of valid rows.
pub const SOL_MAX_BLOCKS: usize = 2048;
// One tile below Sol's limit keeps 8 * MAX_RING_ROWS * 2048 below i32::MAX.
pub const MAX_RING_ROWS: usize = (SOL_MAX_BLOCKS - 1) * SOL_TILE_ROWS;
pub const HEAD_DIM: usize = 128;
pub const NUM_HEADS_Q: usize = 64;
pub const NUM_HEADS_KV: usize = 8;
pub const Q_SIZE: usize = NUM_HEADS_Q * HEAD_DIM; // 8192
pub const KV_SIZE: usize = NUM_HEADS_KV * HEAD_DIM; // 1024
pub const QKV_SIZE: usize = Q_SIZE + 2 * KV_SIZE; // 10240

pub const DENSE_INTERMEDIATE: usize = 16384;

pub const MOE_NUM_HEADS: usize = 16;
pub const MOE_EXPERTS_PER_HEAD: usize = 256;
pub const MOE_TOTAL_EXPERTS: usize = MOE_NUM_HEADS * MOE_EXPERTS_PER_HEAD; // 4096
pub const MOE_TOP_K: usize = 8;
pub const MOE_ROUTE_SCALE: f32 = 5.16;
pub const MOE_HEAD_DIM: usize = 512;
pub const MOE_SPLIT_DIM: usize = MOE_NUM_HEADS * MOE_HEAD_DIM; // 8192
pub const MOE_EXPERT_INTER: usize = 2048;
pub const MOE_SHARED_INTER: usize = 2048;
pub const MOE_MODALITY_INTER: usize = 2048;

pub const VIDEO_IN_CH: usize = 48;
pub const AUDIO_IN_CH: usize = 64;
pub const TEXT_IN_CH: usize = 5120;
pub const TIME_CH_DIM: usize = 64;

pub const NUM_MODALITY: usize = 3; // 0=VIDEO, 1=AUDIO, 2=TEXT
pub const MOD_VIDEO: u8 = 0;
pub const MOD_AUDIO: u8 = 1;
pub const MOD_TEXT: u8 = 2;

pub const CONVROT_GROUPSIZE: usize = 256;
pub const RMS_EPS: f32 = 1e-6;
pub const MHC_SINKHORN_ITERS: usize = 20;
pub const MHC_EPS: f32 = 1e-12;
pub const MHC_OUT_DIM: usize = 2 * NUM_STREAMS + NUM_STREAMS * NUM_STREAMS; // 24

pub const EULER_VIDEO_SHIFT: f32 = 7.0;
pub const EULER_AUDIO_SHIFT: f32 = 3.0;

pub fn validate_row_count(rows: usize, world: usize, name: &str) -> Result<(), String> {
    let (min, max, alignment) = match world {
        1 => (1, MAX_SINGLE_RANK_ROWS, ""),
        4 => (4, MAX_RING_ROWS, " and divisible by 4"),
        _ => return Err(format!("unsupported row topology: {world} ranks")),
    };
    if !(min..=max).contains(&rows) || rows % world != 0 {
        return Err(format!("{name} must be in {min}..={max}{alignment}"));
    }
    Ok(())
}

#[inline]
pub const fn is_mm_layer(layer_idx: usize) -> bool {
    matches!(layer_idx, 0 | 1 | 38 | 39)
}

#[inline]
pub const fn is_moe_layer(layer_idx: usize) -> bool {
    layer_idx >= 2 && layer_idx < 38
}

#[inline]
pub const fn num_modalities_for_layer(layer_idx: usize) -> usize {
    if is_mm_layer(layer_idx) { NUM_MODALITY } else { 1 }
}

/// Rank-specific sharding slice for world_size in {1, 2, 4}.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardPlan {
    pub rank: usize,
    pub world_size: usize,
    pub local_heads_q: usize,
    pub local_heads_kv: usize,
    pub q_head_start: usize,
    pub kv_head_start: usize,
    pub local_moe_heads: usize,
    pub moe_head_start: usize,
    pub local_experts: usize,
    pub expert_start: usize,
}

impl ShardPlan {
    pub fn new(rank: usize, world_size: usize) -> Result<Self, String> {
        if !matches!(world_size, 1 | 2 | 4) {
            return Err(format!("world_size must be 1, 2, or 4 (got {world_size})"));
        }
        if rank >= world_size {
            return Err(format!("rank {rank} >= world_size {world_size}"));
        }
        let local_heads_q = NUM_HEADS_Q / world_size;
        let local_heads_kv = NUM_HEADS_KV / world_size;
        let local_moe_heads = MOE_NUM_HEADS / world_size;
        let local_experts = local_moe_heads * MOE_EXPERTS_PER_HEAD;
        Ok(Self {
            rank,
            world_size,
            local_heads_q,
            local_heads_kv,
            q_head_start: rank * local_heads_q,
            kv_head_start: rank * local_heads_kv,
            local_moe_heads,
            moe_head_start: rank * local_moe_heads,
            local_experts,
            expert_start: rank * local_experts,
        })
    }
}

/// Attention execution tier (kept strictly separate per exact-baseline parity discipline).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AttentionTier {
    /// 100% exact BF16 full bidirectional attention over all valid tokens with learned sinks.
    #[default]
    Exact,
    /// Historical BF16 SDPA kernel within the current block (for diagnostics).
    Snap1,
    /// Historical BF16 SDPA, mHC projection and grouped projections (for diagnostics).
    Snap1Block,
    /// Blackwell FP8 E4M3 full bidirectional attention with Smooth-K and learned sinks.
    ExactFp8,
    /// Opt-in 64x64 block-sparse Sol-Attn with coarse mean summary for omitted blocks.
    SolSparse { alpha: u32 }, // alpha stored as fixed-point milli-units (e.g., 1000 = 1.0)
}

impl AttentionTier {
    pub fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Snap1 => "snap1",
            Self::Snap1Block => "snap1-block",
            Self::ExactFp8 => "fp8",
            Self::SolSparse { .. } => "sol",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Snap1 => "snap1 (historical BF16 SDPA only)",
            Self::Snap1Block => "snap1-block (historical SDPA/mHC/grouped projections)",
            Self::ExactFp8 => "fp8 (approximate, quality not proven)",
            Self::SolSparse { .. } => "sol (approximate, quality not proven)",
        }
    }
}

/// Grouped INT4 projection precision, excluding routed experts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProjectionTier {
    #[default]
    Exact,
    Fp8,
}

impl ProjectionTier {
    pub fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Fp8 => "fp8",
        }
    }
}

/// Routed-expert execution tier, independent of SDPA and projection precision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpertTier {
    /// Historical W4A16 kernels with BF16 activations.
    #[default]
    Exact,
    /// W4A8 kernels with quantized activations.
    Int8,
}

impl ExpertTier {
    pub fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Int8 => "int8",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Exact => "exact (W4A16)",
            Self::Int8 => "int8 (W4A8, approximate, quality not proven)",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecutionModes {
    pub attention: AttentionTier,
    pub projections: ProjectionTier,
    pub experts: ExpertTier,
}

impl ExecutionModes {
    pub fn parse(args: &[String]) -> Result<Self, String> {
        let mut modes = Self::default();
        let mut flags = args.chunks_exact(2);
        for flag in &mut flags {
            match (flag[0].as_str(), flag[1].as_str()) {
                ("--attn", "exact") => modes.attention = AttentionTier::Exact,
                ("--attn", "snap1") => modes.attention = AttentionTier::Snap1,
                ("--attn", "snap1-block") => modes.attention = AttentionTier::Snap1Block,
                ("--attn", "fp8") => modes.attention = AttentionTier::ExactFp8,
                ("--attn", "sol") => modes.attention = AttentionTier::SolSparse { alpha: 1000 },
                ("--projections", "exact") => modes.projections = ProjectionTier::Exact,
                ("--projections", "fp8") => modes.projections = ProjectionTier::Fp8,
                ("--experts", "exact") => modes.experts = ExpertTier::Exact,
                ("--experts", "int8") => modes.experts = ExpertTier::Int8,
                (name, value) => return Err(format!("invalid option: {name} {value}")),
            }
        }
        if let [name] = flags.remainder() {
            return Err(format!("missing value for {name}"));
        }
        if modes.attention == AttentionTier::Snap1Block && modes.projections == ProjectionTier::Fp8 {
            return Err("--attn snap1-block requires --projections exact".into());
        }
        Ok(modes)
    }

    pub(crate) fn quality_label(self) -> Option<&'static str> {
        (matches!(self.attention, AttentionTier::ExactFp8 | AttentionTier::SolSparse { .. })
            || self.projections == ProjectionTier::Fp8
            || self.experts == ExpertTier::Int8)
            .then_some("approximate, quality not proven")
    }
}

impl std::fmt::Display for ExecutionModes {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(out, "attn={} projections={} experts={}",
            self.attention.name(), self.projections.name(), self.experts.name())?;
        if let Some(quality) = self.quality_label() {
            write!(out, " ({quality})")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_spark_shard_plan_divides_cleanly() {
        for r in 0..4 {
            let p = ShardPlan::new(r, 4).unwrap();
            assert_eq!(p.local_heads_q, 16);
            assert_eq!(p.local_heads_kv, 2);
            assert_eq!(p.local_moe_heads, 4);
            assert_eq!(p.local_experts, 1024);
            assert_eq!(p.expert_start, r * 1024);
        }
    }

    #[test]
    fn layer_classification_matches_checkpoint() {
        let dense: Vec<usize> = (0..NUM_LAYERS).filter(|&i| !is_moe_layer(i)).collect();
        let moe: Vec<usize> = (0..NUM_LAYERS).filter(|&i| is_moe_layer(i)).collect();
        assert_eq!(dense, vec![0, 1, 38, 39]);
        assert_eq!(moe.len(), 36);
        for i in 0..NUM_LAYERS {
            assert_eq!(is_mm_layer(i), !is_moe_layer(i));
        }
    }
}
