#[derive(Clone, Copy)]
pub(crate) enum WireFormat {
    Bf16,
    Fp8,
}

impl WireFormat {
    pub(crate) fn from_fp8(fp8: bool) -> Self {
        if fp8 { Self::Fp8 } else { Self::Bf16 }
    }

    pub(crate) fn is_fp8(self) -> bool {
        matches!(self, Self::Fp8)
    }
}

/// Separate captures for the same row count and layer. A cache entry's slot
/// is also its wire format, for both the captured reader and captured staging.
#[derive(Clone, Copy)]
pub(crate) struct SplitGraphCache<Exec>([Option<Exec>; 2]);

impl<Exec: Copy> SplitGraphCache<Exec> {
    pub(crate) const EMPTY: Self = Self([None; 2]);

    pub(crate) fn get(&self, wire: WireFormat) -> Option<Exec> {
        self.0[wire as usize]
    }

    pub(crate) fn insert(&mut self, wire: WireFormat, exec: Exec) {
        self.0[wire as usize] = Some(exec);
    }
}

#[cfg(test)]
#[test]
fn bf16_batch_cannot_replay_fp8_warmup() {
    let mut same_width_and_layer = SplitGraphCache::EMPTY;
    same_width_and_layer.insert(WireFormat::Fp8, "FP8 warm-up graph");
    assert_eq!(same_width_and_layer.get(WireFormat::Bf16), None);

    same_width_and_layer.insert(WireFormat::Bf16, "BF16 batch graph");
    assert_eq!(same_width_and_layer.get(WireFormat::Fp8), Some("FP8 warm-up graph"));
    assert_eq!(same_width_and_layer.get(WireFormat::Bf16), Some("BF16 batch graph"));
}
