//! Sketchers: dense (WordPiece token lookup + mean pool) and sparse
//! (signed hashed word 1-2 grams + char_wb 3-5 grams into 2^15 buckets).
//!
//! HASH SPEC (must match train/reference.py exactly):
//!   h = FNV-1a 64 over the feature string bytes
//!   bucket = ((h ^ (h >> 32)) & 0x7fff) as u32
//!   sign   = -1.0 if (h >> 63) == 1 else +1.0
//!   features: "w:<word>", "b:<w1> <w2>", "c:<gram>" (gram from " <word> ")

use crate::table::Table;
use std::collections::HashMap;

#[allow(dead_code)]
pub const SPARSE_DIM: u32 = 1 << 15;

#[inline]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[inline]
pub fn bucket_sign(feature: &str) -> (u32, f32) {
    let h = fnv1a64(feature.as_bytes());
    let bucket = ((h ^ (h >> 32)) & 0x7fff) as u32;
    let sign = if (h >> 63) == 1 { -1.0 } else { 1.0 };
    (bucket, sign)
}

/// BERT-style basic tokenisation: lowercase, whitespace split,
/// punctuation as single-char tokens. Returns word/punct pieces.
pub fn basic_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars().flat_map(|c| c.to_lowercase()) {
        if ch.is_alphanumeric() {
            cur.push(ch);
        } else {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            if !ch.is_whitespace() {
                out.push(ch.to_string());
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Greedy longest-match WordPiece for one alphanumeric word.
/// Byte-slice lookups (no per-candidate allocation except a reused
/// "##" buffer); whole-word failure -> single [UNK] id.
fn wordpiece_word(table: &Table, piece: &str, unk: u32) -> Vec<u32> {
    let mut bounds: Vec<usize> = piece.char_indices().map(|(i, _)| i).collect();
    bounds.push(piece.len());
    let n_chars = bounds.len() - 1;
    if n_chars > 100 {
        return vec![unk];
    }
    let mut out = Vec::new();
    let mut buf = String::new();
    let mut start = 0usize;
    while start < n_chars {
        let mut end = n_chars;
        let mut found: Option<u32> = None;
        while end > start {
            let sub = &piece[bounds[start]..bounds[end]];
            let cand: &str = if start == 0 {
                sub
            } else {
                buf.clear();
                buf.push_str("##");
                buf.push_str(sub);
                &buf
            };
            if let Some(id) = table.lookup(cand) {
                found = Some(id);
                break;
            }
            end -= 1;
        }
        match found {
            Some(id) => {
                out.push(id);
                start = end;
            }
            None => return vec![unk],
        }
    }
    out
}

/// Greedy longest-match WordPiece over the table vocab (memoised per word).
/// Returns token ids; whole-word failure -> single [UNK] id.
pub fn wordpiece_ids(table: &Table, text: &str) -> Vec<u32> {
    let unk = table.lookup("[UNK]").unwrap_or(1);
    let mut ids = Vec::new();
    for piece in basic_tokens(text) {
        let first = piece.chars().next().unwrap();
        if piece.chars().count() == 1 && !first.is_alphanumeric() {
            match table.lookup(&piece) {
                Some(id) => ids.push(id),
                None => ids.push(unk),
            }
            continue;
        }
        if let Ok(cache) = table.word_cache.lock() {
            if let Some(hit) = cache.get(&piece) {
                ids.extend_from_slice(hit);
                continue;
            }
        }
        let word_ids = wordpiece_word(table, &piece, unk);
        if let Ok(mut cache) = table.word_cache.lock() {
            cache.insert(piece, word_ids.clone());
        }
        ids.extend(word_ids);
    }
    ids
}

/// Dense sketch: L2-normalised mean of (dequantised) token rows.
pub fn dense_sketch(table: &Table, text: &str) -> Vec<f32> {
    let ids = wordpiece_ids(table, text);
    let mut acc = vec![0f32; table.dim];
    let mut n = 0f32;
    for id in &ids {
        let (scale, row) = table.row(*id);
        for d in 0..table.dim {
            acc[d] += scale * row[d] as f32;
        }
        n += 1.0;
    }
    if n > 0.0 {
        for v in &mut acc {
            *v /= n;
        }
    }
    let norm = acc.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in &mut acc {
            *v /= norm;
        }
    }
    acc
}

/// Words for sparse features: lowercase alphanumeric runs.
/// (Numeric bucketing was measured −4pts on typed-decisions zero-shot
/// and reverted 2026-12-11; exact small integers repeat across splits.)
pub fn words_of(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars().flat_map(|c| c.to_lowercase()) {
        if ch.is_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Sparse sketch as sorted-by-bucket (bucket, value) pairs, L2-normalised.
pub fn sparse_sketch(text: &str) -> Vec<(u32, f32)> {
    let words = words_of(text);
    let mut map: HashMap<u32, f32> = HashMap::new();
    let mut add = |feat: String, map: &mut HashMap<u32, f32>| {
        let (b, s) = bucket_sign(&feat);
        *map.entry(b).or_insert(0.0) += s;
    };
    for w in &words {
        add(format!("w:{w}"), &mut map);
        let padded = format!(" {w} ");
        let pc: Vec<char> = padded.chars().collect();
        for len in [3usize, 4, 5] {
            if pc.len() >= len {
                for i in 0..=(pc.len() - len) {
                    let gram: String = pc[i..i + len].iter().collect();
                    add(format!("c:{gram}"), &mut map);
                }
            }
        }
    }
    for pair in words.windows(2) {
        add(format!("b:{} {}", pair[0], pair[1]), &mut map);
    }
    let norm = map.values().map(|v| v * v).sum::<f32>().sqrt();
    let mut out: Vec<(u32, f32)> = map.into_iter().collect();
    out.sort_unstable_by_key(|(b, _)| *b);
    if norm > 0.0 {
        for (_, v) in &mut out {
            *v /= norm;
        }
    }
    out
}

#[derive(Clone, Default)]
pub struct Sketch {
    pub dense: Vec<f32>,
    pub sparse: Vec<(u32, f32)>,
}

pub fn sketch_text(table: &Table, text: &str) -> Sketch {
    Sketch {
        dense: dense_sketch(table, text),
        sparse: sparse_sketch(text),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv_known_vectors() {
        // cross-checked against train/reference.py (same spec)
        assert_eq!(fnv1a64(b"w:card"), 14494795611744635002u64);
        assert_eq!(bucket_sign("w:card"), (21429, -1.0));
        assert_eq!(bucket_sign("b:not charged"), (10290, -1.0));
        assert_eq!(bucket_sign("c: ca"), (31621, 1.0));
    }

    #[test]
    fn sparse_is_normalised_and_deterministic() {
        let a = sparse_sketch("Card not working refund");
        let b = sparse_sketch("Card not working refund");
        assert_eq!(a, b);
        let norm: f32 = a.iter().map(|(_, v)| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");
    }

    #[test]
    fn words_split() {
        assert_eq!(words_of("Hello, WORLD! x2"), vec!["hello", "world", "x2"]);
    }
}
