use fuego_kernels::{fuego_launch_ds_indexer_cand_and_topk_u16, spark_cuda_stream_sync, DeviceBuf};
use std::ptr::null_mut;

const CMP_LEN: usize = 16_385;
const TOPK: usize = 512;
const MASK_WORDS: usize = CMP_LEN.div_ceil(256);

struct CandidateRow {
    scores: DeviceBuf,
    mask: DeviceBuf,
    output: DeviceBuf,
}

impl CandidateRow {
    fn new() -> Self {
        Self {
            scores: DeviceBuf::alloc_zeroed(CMP_LEN * 2),
            mask: DeviceBuf::alloc(MASK_WORDS * 4),
            output: DeviceBuf::alloc(TOPK * 2),
        }
    }

    fn run(&self, visible: usize, mode: i32) {
        unsafe {
            fuego_launch_ds_indexer_cand_and_topk_u16(
                self.scores.ptr,
                self.mask.ptr.cast(),
                self.output.ptr,
                (2 * visible - 1) as i32,
                1,
                2,
                CMP_LEN as i32,
                TOPK as i32,
                mode,
                2048,
                MASK_WORDS as i32,
                null_mut(),
            );
            assert_eq!(spark_cuda_stream_sync(null_mut()), 0);
        }
    }
}

#[test]
#[ignore = "requires a DGX Spark"]
fn full_candidate_mask_keeps_causal_blocks_and_clears_stale_words() {
    let row = CandidateRow::new();
    row.mask.copy_from_slice(&[0x5a; MASK_WORDS * 4]);
    // Reuse the same mask on both sides of a change in causal row length.
    let mut full = [u32::MAX; MASK_WORDS];
    full[64] = 0;
    for (visible, expected) in [(16_384, &full[..]), (513, &[u32::MAX, u32::MAX, 1][..])] {
        row.run(visible, 1);
        let mut bytes = [0; MASK_WORDS * 4];
        row.mask.copy_to_slice(&mut bytes);
        for (i, word) in bytes.chunks_exact(4).enumerate() {
            assert_eq!(
                u32::from_ne_bytes(word.try_into().unwrap()),
                expected.get(i).copied().unwrap_or(0),
                "visible {visible}, mask word {i}"
            );
        }
    }
}

#[test]
#[ignore = "requires a DGX Spark"]
fn sparse_candidate_mask_pads_unfilled_topk_slots() {
    let row = CandidateRow::new();
    let mut mask = [0; MASK_WORDS * 4];
    mask[..4].copy_from_slice(&1u32.to_ne_bytes()); // positions 0..8
    mask[8..12].copy_from_slice(&1u32.to_ne_bytes()); // positions 512..520
    row.mask.copy_from_slice(&mask);
    row.output.copy_from_slice(&[0x5a; TOPK * 2]);
    row.run(515, 2);
    let mut bytes = [0; TOPK * 2];
    row.output.copy_to_slice(&mut bytes);
    let output: Vec<_> = bytes.chunks_exact(2)
        .map(|pair| u16::from_ne_bytes(pair.try_into().unwrap()))
        .collect();
    assert_eq!(&output[..11], &[0, 1, 2, 3, 4, 5, 6, 7, 512, 513, 514]);
    assert_eq!(&output[11..], &[u16::MAX; TOPK - 11]);
}
