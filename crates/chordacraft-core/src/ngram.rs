use crate::vocab::vocab;
use std::collections::HashSet;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

fn fnv1a_u16_slice(slice: &[u16]) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    for &x in slice {
        let bytes = x.to_le_bytes();
        h ^= u64::from(bytes[0]);
        h = h.wrapping_mul(FNV_PRIME);
        h ^= u64::from(bytes[1]);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Splits a Harmonia token stream into per-bar note/event slices and hashes each bar.
pub fn extract_bar_hashes(tokens: &[u16]) -> Vec<u64> {
    let bar_id = vocab().harmonia.bar_id;
    let mut hashes = Vec::new();
    let mut current: Option<Vec<u16>> = None;

    for &tok in tokens {
        if tok == bar_id {
            if let Some(buf) = current.take() {
                hashes.push(fnv1a_u16_slice(&buf));
            }
            current = Some(vec![bar_id]);
        } else if let Some(ref mut buf) = current {
            buf.push(tok);
        }
    }
    if let Some(buf) = current {
        hashes.push(fnv1a_u16_slice(&buf));
    }
    hashes
}

/// Computes rolling 4-bar n-gram hashes for anti-memorization filtering (< 1% gate).
pub fn extract_4bar_ngram_hashes(tokens: &[u16]) -> Vec<u64> {
    let bar_hashes = extract_bar_hashes(tokens);
    if bar_hashes.len() < 4 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(bar_hashes.len() - 3);
    for w in bar_hashes.windows(4) {
        let mut h = FNV_OFFSET_BASIS;
        for &bh in w {
            for b in bh.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(FNV_PRIME);
            }
        }
        out.push(h);
    }
    out
}

pub fn check_memorization(generated_tokens: &[u16], train_4bar_index: &HashSet<u64>) -> bool {
    extract_4bar_ngram_hashes(generated_tokens)
        .iter()
        .any(|h| train_4bar_index.contains(h))
}
