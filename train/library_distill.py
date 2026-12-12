"""Library distillation (model2vec[distill]) from a teacher.
Usage: python train/library_distill.py <teacher_name_or_path> <out_prefix>
Writes <out_prefix>_table.npy and <out_prefix>_tokens.txt (rows aligned to
the model's token list).
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
teacher = sys.argv[1]
out_prefix = sys.argv[2]
vocab = [l.strip() for l in open(ROOT / "serve/assets/potion_tokens.txt")]

from model2vec.distill import distill
m = distill(model_name=teacher, vocabulary=vocab, pca_dims=256, device="cpu")
emb = np.asarray(m.embedding, dtype=np.float32)
toks = list(m.tokens)
print("distilled", emb.shape, "tokens", len(toks))
np.save(out_prefix + "_table.npy", emb)
Path(out_prefix + "_tokens.txt").write_text("\n".join(str(t) for t in toks) + "\n")
print("saved", out_prefix)
