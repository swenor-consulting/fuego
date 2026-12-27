use crate::bundle::{HEADS, HEAD_DIM};

const QUERY_TILE: usize = 1024;
const KEY_TILE: usize = 2048;
const MAX_KEY_TILES: usize = 28;
const KEY_GROUPS: usize = 32;
const LAST_KEY: usize = MAX_KEY_TILES + KEY_GROUPS;
const HEAD_START: usize = LAST_KEY + 1;
const _: () = assert!(HEAD_START + HEADS <= HEAD_DIM);

pub(crate) fn queries(rows: usize) -> [(usize, usize); 4] {
    [
        (0, 0),
        (QUERY_TILE - 1, 41),
        (QUERY_TILE, 42),
        (rows - 1, HEADS - 1),
    ]
}

fn dominant_keys(rows: usize) -> [usize; 3] {
    // Early, interior, and last keys in different key tiles at both lengths.
    [17, rows / 2 + 17, rows - 1]
}

fn features(rows: usize, key: usize, head: usize) -> [usize; 4] {
    [
        key / KEY_TILE,
        MAX_KEY_TILES + (key % KEY_TILE) / (KEY_TILE / KEY_GROUPS),
        HEAD_START + head,
        if key == rows - 1 { LAST_KEY } else { HEAD_DIM },
    ]
}

pub(crate) fn operand(part: usize, rows: usize, row: usize, head: usize, d: usize) -> f32 {
    if row >= rows {
        return if part == 2 { -32.0 } else { 64.0 };
    }
    match (part, d) {
        (0, 0) => 1.0,
        (0, 1..=3) => f32::from(row == queries(rows)[d].0),
        // Force online rescaling and distinguish equal-size adjacent tiles.
        (1, 0) => (row / KEY_TILE) as f32 * 0.5,
        (1, 1..=3) => 256.0 * f32::from(row == dominant_keys(rows)[d - 1]),
        (2, _) => f32::from(features(rows, row, head).contains(&d)),
        _ => 0.0,
    }
}

pub(crate) fn relative_error(actual: f32, expected: f64) -> f64 {
    let abs = (f64::from(actual) - expected).abs();
    if abs == 0.0 {
        0.0
    } else {
        abs / expected.abs()
    }
}

pub(crate) fn oracle(
    rows: usize,
    query: usize,
    head: usize,
    keys: impl Iterator<Item = (usize, usize)> + Clone,
) -> [f64; HEAD_DIM] {
    // Iterate (key row, value row) in case a faulty path pairs the wrong tiles.
    // The test operands have only four possibly nonzero Q/K components.
    let q: [f64; 4] = std::array::from_fn(|d| f64::from(operand(0, rows, query, head, d)));
    let score = |key| {
        q.iter()
            .enumerate()
            .map(|(d, x)| x * f64::from(operand(1, rows, key, head, d)))
            .sum::<f64>()
            / (HEAD_DIM as f64).sqrt()
    };
    let max = keys
        .clone()
        .map(|(key, _)| score(key))
        .fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    let mut sums = [0.0; HEAD_DIM];
    for (key, value) in keys {
        let weight = (score(key) - max).exp();
        total += weight;
        for d in features(rows, value, head) {
            if d != HEAD_DIM {
                sums[d] += weight;
            }
        }
    }
    sums.map(|x| x / total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_length_witness_rejects_all_tile_omissions_and_neighbor_value_substitutions() {
        for rows in [4097, crate::fixture::MAX_ROWS] {
            let keys = || (0..rows).map(|key| (key, key));
            let expected = oracle(rows, 0, 0, keys());
            let tiles = rows.div_ceil(KEY_TILE);
            for tile in 0..tiles {
                let omitted = oracle(rows, 0, 0, keys().filter(|(k, _)| k / KEY_TILE != tile));
                assert!(relative_error(omitted[tile] as f32, expected[tile]) > 0.008);
                let neighbor = if tile == 0 { 1 } else { tile - 1 };
                let substituted = oracle(
                    rows,
                    0,
                    0,
                    keys().map(|(k, v)| {
                        if v / KEY_TILE == tile {
                            (k, (neighbor * KEY_TILE + v % KEY_TILE).min(rows - 1))
                        } else {
                            (k, v)
                        }
                    }),
                );
                assert!(relative_error(substituted[tile] as f32, expected[tile]) > 0.008);
            }
            let missing_last = oracle(rows, 0, 0, keys().take(rows - 1));
            assert!(relative_error(missing_last[LAST_KEY] as f32, expected[LAST_KEY]) > 0.008);
            for ((query, head), key) in queries(rows).into_iter().skip(1).zip(dominant_keys(rows)) {
                let expected = oracle(rows, query, head, keys());
                assert!(expected[key / KEY_TILE] > 0.99);
            }
        }
    }
}
