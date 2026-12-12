//! Scoring: dense cosine, sparse dot, binary-code Hamming prefilter.

use crate::sketch::Sketch;

#[inline]
pub fn cos_dense(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
pub fn dot_sparse(a: &[(u32, f32)], b: &[(u32, f32)]) -> f32 {
    // two-pointer over bucket-sorted vectors
    let (mut i, mut j) = (0usize, 0usize);
    let mut s = 0f32;
    while i < a.len() && j < b.len() {
        if a[i].0 == b[j].0 {
            s += a[i].1 * b[j].1;
            i += 1;
            j += 1;
        } else if a[i].0 < b[j].0 {
            i += 1;
        } else {
            j += 1;
        }
    }
    s
}

/// 256-bit sign code of a dense sketch (HDC-style binary prefilter).
#[inline]
pub fn binary_code(dense: &[f32]) -> Vec<u64> {
    dense
        .chunks(64)
        .map(|c| {
            c.iter().enumerate().fold(0u64, |acc, (i, v)| {
                if *v >= 0.0 { acc | (1u64 << i) } else { acc }
            })
        })
        .collect()
}

#[inline]
pub fn hamming(a: &[u64], b: &[u64]) -> u32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x ^ y).count_ones()).sum()
}

/// Prefilter: indices of top-`keep` options by Hamming distance to query code.
pub fn prefilter(query_code: &[u64], option_codes: &[Vec<u64>], keep: usize) -> Vec<usize> {
    let mut scored: Vec<(u32, usize)> = option_codes
        .iter()
        .enumerate()
        .map(|(i, c)| (hamming(query_code, c), i))
        .collect();
    scored.sort_unstable();
    scored.truncate(keep.min(scored.len()));
    scored.into_iter().map(|(_, i)| i).collect()
}

/// Full option sketch for (instruction, option name, description).
pub fn option_text(instruction: &str, name: &str, description: &str) -> String {
    format!("{instruction} {name} {description}")
}

/// Dense and sparse scores of a state sketch against option sketches.
pub fn score_options(state: &Sketch, options: &[Sketch]) -> (Vec<f32>, Vec<f32>) {
    let dense: Vec<f32> = options.iter().map(|o| cos_dense(&state.dense, &o.dense)).collect();
    let sparse: Vec<f32> = options.iter().map(|o| dot_sparse(&state.sparse, &o.sparse)).collect();
    (dense, sparse)
}
