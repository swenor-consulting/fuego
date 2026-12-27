use fuego_kernels::{fuego_launch_ds_indexer_cand_and_topk_u16, spark_cuda_stream_sync, DeviceBuf};
use std::ptr::null_mut;

const TOPK: usize = 20;
const CAPACITY: usize = 16_440;
const MASK_WORDS: usize = CAPACITY.div_ceil(256);
const ONE: u16 = 0x3f80;
const TWO: u16 = 0x4000;

struct Indexer {
    rows: usize,
    scores: DeviceBuf,
    mask: DeviceBuf,
    output: DeviceBuf,
}

impl Indexer {
    fn new(rows: usize) -> Self {
        let mask = DeviceBuf::alloc(rows * MASK_WORDS * 4);
        mask.copy_from_slice(&vec![0xff; mask.bytes]);
        Self {
            rows,
            scores: DeviceBuf::alloc_zeroed(rows * CAPACITY * 2),
            mask,
            output: DeviceBuf::alloc(rows * TOPK * 2),
        }
    }

    fn scores(&self, nonzero: &[(usize, u16)]) {
        let mut data = vec![0; self.scores.bytes];
        for row in data.chunks_exact_mut(CAPACITY * 2) {
            for &(pos, value) in nonzero {
                row[pos * 2..pos * 2 + 2].copy_from_slice(&value.to_ne_bytes());
            }
        }
        self.scores.copy_from_slice(&data);
    }

    fn run(&self, first_visible: usize, mode: i32, blocks: i32) -> Vec<u16> {
        // A non-sentinel value exposes any output positions the kernel fails to write.
        self.output.copy_from_slice(&vec![0x5a; self.output.bytes]);
        unsafe {
            fuego_launch_ds_indexer_cand_and_topk_u16(
                self.scores.ptr,
                self.mask.ptr.cast(),
                self.output.ptr,
                first_visible as i32 - 1,
                self.rows as i32,
                1,
                CAPACITY as i32,
                TOPK as i32,
                mode,
                blocks,
                MASK_WORDS as i32,
                null_mut(),
            );
            assert_eq!(spark_cuda_stream_sync(null_mut()), 0);
        }
        let mut output = vec![0; self.output.bytes];
        self.output.copy_to_slice(&mut output);
        output
            .chunks_exact(2)
            .map(|pair| u16::from_ne_bytes(pair.try_into().unwrap()))
            .collect()
    }

    fn assert_mask(&self, expected: impl Fn(usize, usize) -> bool) {
        let mut mask = vec![0; self.mask.bytes];
        self.mask.copy_to_slice(&mut mask);
        for (row, bytes) in mask.chunks_exact(MASK_WORDS * 4).enumerate() {
            for (word, bytes) in bytes.chunks_exact(4).enumerate() {
                let mut want = 0u32;
                for bit in 0..32 {
                    if expected(row, word * 32 + bit) {
                        want |= 1 << bit;
                    }
                }
                assert_eq!(u32::from_ne_bytes(bytes.try_into().unwrap()), want, "row {row}, word {word}");
            }
        }
    }
}

#[test]
#[ignore = "requires a DGX Spark"]
fn full_candidate_masks_clear_stale_words_and_keep_all_visible_blocks() {
    let indexer = Indexer::new(32);
    indexer.scores(&[(256, TWO), (512, ONE)]);
    let expected: Vec<_> = (0..(TOPK as u16 - 2)).chain([256, 512]).collect();
    // Reuse masks across long/short causal prefixes; no intervening host clear.
    for first_visible in [16_353, 513, 8195, 16_353, 513] {
        indexer.run(first_visible, 1, 2048);
        indexer.assert_mask(|row, block| block < (first_visible + row).div_ceil(8));
        let output = indexer.run(first_visible, 2, 2048);
        for row in output.chunks_exact(TOPK) {
            assert_eq!(row, expected.as_slice());
        }
    }
}

#[test]
#[ignore = "requires a DGX Spark"]
fn selects_candidates_across_16384_and_keeps_earliest_ties() {
    let indexer = Indexer::new(1);
    let visible = 16_403;
    indexer.scores(&[(16_387, ONE)]);
    indexer.run(visible, 1, 2048);
    // 2046 tied blocks, the higher-scoring block, and the final causal block.
    indexer.assert_mask(|_, block| block < 2046 || block == 2048 || block == 2050);
    indexer.scores(&[(16_376, TWO), (16_387, ONE), (16_399, TWO), (16_402, ONE)]);
    let expected: Vec<_> = (0..(TOPK as u16 - 2)).chain([16_387, 16_402]).collect();
    assert_eq!(indexer.run(visible, 2, 2048), expected);
}

#[test]
#[ignore = "requires a DGX Spark"]
fn sparse_candidate_masks_pad_every_unfilled_output_slot() {
    let indexer = Indexer::new(1);
    let visible = 515;
    indexer.scores(&[(3, ONE)]);
    indexer.run(visible, 1, 2);
    indexer.assert_mask(|_, block| block == 0 || block == 64);
    let mut expected: Vec<_> = (0..8).chain(512..515).collect();
    expected.resize(TOPK, u16::MAX);
    assert_eq!(indexer.run(visible, 2, 2), expected);

    // At or below the output capacity, the producer allows all visible positions
    // and still clears stale mask bits, including the former block at 512.
    let mut expected: Vec<_> = (0..5).collect();
    expected.resize(TOPK, u16::MAX);
    assert_eq!(indexer.run(5, 1, 2), expected);
    indexer.assert_mask(|_, block| block == 0);
    assert_eq!(indexer.run(5, 2, 2), expected);

    indexer.mask.copy_from_slice(&vec![0; indexer.mask.bytes]);
    assert_eq!(indexer.run(visible, 2, 2), [u16::MAX; TOPK]);
    assert_eq!(indexer.run(5, 2, 2), [u16::MAX; TOPK]);
}
