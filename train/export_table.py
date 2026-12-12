"""Export Potion-base-8M static table to the Rust INT8 binary format.

Format (little-endian):
  magic b"TSK1", u32 vocab, u32 dim, then vocab f32 row scales,
  then vocab*dim i8 values row-major (symmetric per-row quantisation).
tokens.txt: one token string per line, row order.
Licence note: potion-base-8M is MIT (teacher: BGE-base-en-v1.5).
"""
import struct
import numpy as np
from model2vec import StaticModel

OUT_BIN = "serve/assets/potion_int8.bin"
OUT_TOK = "serve/assets/potion_tokens.txt"

m = StaticModel.from_pretrained("minishlab/potion-base-8M")
emb = np.asarray(m.embedding, dtype=np.float32)
tokens = list(m.tokens)
assert emb.shape == (len(tokens), m.dim), (emb.shape, len(tokens))

scales = np.abs(emb).max(axis=1) / 127.0
scales[scales == 0] = 1.0
q = np.round(emb / scales[:, None]).clip(-127, 127).astype(np.int8)

with open(OUT_BIN, "wb") as f:
    f.write(b"TSK1")
    f.write(struct.pack("<II", len(tokens), emb.shape[1]))
    f.write(scales.astype("<f4").tobytes())
    f.write(q.tobytes())
with open(OUT_TOK, "w", encoding="utf-8") as f:
    f.write("\n".join(tokens) + "\n")

# sanity: dequantised cosine vs original on random rows
rng = np.random.default_rng(0)
idx = rng.integers(0, len(tokens), 200)
orig = emb[idx]
dq = q[idx].astype(np.float32) * scales[idx][:, None]
cos = np.einsum("ij,ij->i", orig, dq) / (
    np.linalg.norm(orig, axis=1) * np.linalg.norm(dq, axis=1) + 1e-12
)
print(f"vocab={len(tokens)} dim={emb.shape[1]} mean row cosine(orig,int8)={cos.mean():.5f} min={cos.min():.5f}")
print(f"wrote {OUT_BIN} and {OUT_TOK}")
