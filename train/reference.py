"""Python reference implementation of the TriSketch sketcher/scorer.

Dense sketch: Potion-base-8M static table (float32) mean-pool, L2-normalised
(via model2vec encode + row normalisation).
Sparse sketch: identical algorithm to serve/sketch/src/sketch.rs —
  FNV-1a 64 over feature strings; bucket=((h^(h>>32))&0x7fff); sign from top bit;
  features "w:<word>", "b:<w1> <w2>", "c:<gram>" from " <word> " for len 3,4,5.
Words: lowercase alphanumeric runs.
"""
import numpy as np
from sklearn.preprocessing import normalize

MASK64 = (1 << 64) - 1


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & MASK64
    return h


def bucket_sign(feature: str):
    h = fnv1a64(feature.encode("utf-8"))
    bucket = ((h ^ (h >> 32)) & 0x7FFF)
    sign = -1.0 if (h >> 63) == 1 else 1.0
    return bucket, sign


def words_of(text: str):
    out, cur = [], []
    for ch in text.lower():
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def sparse_sketch(text: str):
    """Returns dict bucket->value, L2-normalised."""
    words = words_of(text)
    acc = {}
    def add(feat):
        b, s = bucket_sign(feat)
        acc[b] = acc.get(b, 0.0) + s
    for w in words:
        add(f"w:{w}")
        padded = f" {w} "
        for ln in (3, 4, 5):
            for i in range(len(padded) - ln + 1):
                add(f"c:{padded[i:i+ln]}")
    for a, b in zip(words, words[1:]):
        add(f"b:{a} {b}")
    norm = np.sqrt(sum(v * v for v in acc.values()))
    if norm > 0:
        acc = {k: v / norm for k, v in acc.items()}
    return acc


def sparse_dot(a: dict, b: dict) -> float:
    if len(a) > len(b):
        a, b = b, a
    return float(sum(v * b.get(k, 0.0) for k, v in a.items()))


class ReferenceSketcher:
    def __init__(self):
        from model2vec import StaticModel
        self.model = StaticModel.from_pretrained("minishlab/potion-base-8M")

    def dense(self, texts):
        e = np.asarray(self.model.encode(list(texts)), dtype=np.float32)
        return normalize(e)

    def dense_one(self, text):
        return self.dense([text])[0]

    def sketch(self, text):
        return self.dense_one(text), sparse_sketch(text)

    def score_options(self, state_text, instruction, options, alpha=0.75, beta=0.25):
        """options: list of (name, description). Returns (dense, sparse, fused)."""
        sd, ss = self.sketch(state_text)
        od = self.dense([f"{instruction} {n} {d}" for n, d in options])
        dense = (od @ sd).astype(float)
        sparse = np.array(
            [sparse_dot(ss, sparse_sketch(f"{instruction} {n} {d}")) for n, d in options]
        )
        return dense, sparse, alpha * dense + beta * sparse
