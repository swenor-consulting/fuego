use crate::bundle::{HEADS, HEAD_DIM};

const QUERY_TILE: usize = 1024;
const KEY_TILE: usize = 2048;
const MAX_KEY_TILES: usize = 28;
pub(crate) const QUERY_MARKERS: usize = 4 + crate::fixture::MAX_ROWS.div_ceil(QUERY_TILE);
const KEY_GROUPS: usize = 32;
const LAST_KEY: usize = MAX_KEY_TILES + KEY_GROUPS;
const HEAD_START: usize = LAST_KEY + 1;
const _: () = assert!(HEAD_START + HEADS <= HEAD_DIM && QUERY_MARKERS <= HEAD_DIM);

pub(crate) fn query_marker(rows: usize, query: usize) -> usize {
    match query {
        row if row == QUERY_TILE - 1 => 1,
        QUERY_TILE => 2,
        row if row == rows - 1 => 3,
        _ => 4 + query / QUERY_TILE,
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn for_head(reference: f64, head: usize, d: usize) -> f64 {
    if (HEAD_START..HEAD_START + HEADS).contains(&d) {
        f64::from(d == HEAD_START + head)
    } else {
        reference
    }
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
        (0, _) => f32::from(d == query_marker(rows, row)),
        // Force online rescaling and distinguish equal-size adjacent tiles.
        (1, 0) => (row / KEY_TILE) as f32 * 0.5,
        (1, 1..=3) => 256.0 * f32::from(row == dominant_keys(rows)[d - 1]),
        // One distinct key-group signature per ordinary query tile.
        (1, 4..) => 128.0 * f32::from(row == (d - 4) * (KEY_TILE / KEY_GROUPS)),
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
    // Q has exactly two nonzero components, both 1.
    let marker = query_marker(rows, query);
    let scale = (HEAD_DIM as f64).sqrt().recip();
    let score = |key| {
        (f64::from(operand(1, rows, key, head, 0)) + f64::from(operand(1, rows, key, head, marker)))
            * scale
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
    fn full_length_witness_distinguishes_query_tiles_and_rejects_key_tile_mutations() {
        for rows in [4097, crate::fixture::MAX_ROWS] {
            let keys = || (0..rows).map(|key| (key, key));
            let expected = oracle(rows, 0, 0, keys());
            let tiles = rows.div_ceil(KEY_TILE);
            for tile in 0..tiles {
                let omitted = oracle(rows, 0, 0, keys().filter(|(k, _)| k / KEY_TILE != tile));
                let omission_error = relative_error(omitted[tile] as f32, expected[tile]);
                assert!(
                    omission_error > 0.008,
                    "{rows} rows, query 0, omitted key tile {tile}: relative error {omission_error}"
                );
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
            for (query, key) in [QUERY_TILE - 1, QUERY_TILE, rows - 1]
                .into_iter()
                .zip(dominant_keys(rows))
            {
                let expected = oracle(rows, query, 0, keys());
                assert!(expected[key / KEY_TILE] > 0.99);
            }

            // No ordinary query tile can substitute for another.
            let expected_by_tile: Vec<_> = (0..rows.div_ceil(QUERY_TILE))
                .filter_map(|tile| {
                    let start = tile * QUERY_TILE;
                    let row = (start..(start + QUERY_TILE).min(rows))
                        .find(|&row| query_marker(rows, row) >= 4)?;
                    Some(oracle(rows, row, 0, keys()))
                })
                .collect();
            for (i, a) in expected_by_tile.iter().enumerate() {
                for b in &expected_by_tile[i + 1..] {
                    assert!(a.iter().zip(b).any(|(&a, &b)| {
                        relative_error(a as f32, b) > 0.008 && relative_error(b as f32, a) > 0.008
                    }));
                }
            }
        }
    }
}
