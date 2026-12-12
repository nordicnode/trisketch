"""Build Banking77 pack v0 and evaluate scoring modes on the official test split.

Modes:
  desc_dense / desc_sparse / desc_fused   (dynamic-schema behaviour)
  centroid_dense / centroid_fused         (pack prototypes from examples)
  head_dense / head_sparse / head_fused   (compiled linear heads)
  head_fused + exemplar vote (delta sweep)
Accuracy only in v0; calibration fitting is Phase 2 work.
"""
import base64, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch, sparse_dot
from pack_compiler import compile_pack, sparse_matrix
from metrics import accuracy

labels = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
def load(split):
    rows = [json.loads(l) for l in open(ROOT / f"data/banking77_{split}.jsonl")]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])
Xtr, ytr = load("train"); Xte, yte = load("test")
options = [(lab, lab.replace("_", " ")) for lab in labels]
ref = ReferenceSketcher()

pack = compile_pack("banking77-pack-v1", "banking77", "Which banking intent does this express?",
                    options, Xtr, ytr, ref, exemplars_per_option=10, sparse_head_top=1024)
out = ROOT / "data/packs/banking77.pack.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(pack))
print(f"pack written {out} ({out.stat().st_size/1e6:.1f} MB), exemplars={len(pack['exemplars'])}")

# --- score test set ---
Ete = ref.dense(Xte)
Ste_sp = sparse_matrix(Xte)
K = len(options); dim = 256
Ddesc = np.array([o["dense_desc"] for o in pack["options"]], dtype=np.float32)
cent = np.stack([
    np.frombuffer(base64.b64decode(o["dense_centroid_int8_b64"]), dtype=np.int8).astype(np.float32) * o["dense_centroid_scale"]
    for o in pack["options"]])
cent = cent / (np.linalg.norm(cent, axis=1, keepdims=True) + 1e-12)
desc_sparse_maps = [dict((b, v) for b, v in o["sparse_desc"]) for o in pack["options"]]
test_sparse = [sparse_sketch(t) for t in Xte]

def z(S): return (S - S.mean(axis=1, keepdims=True)) / (S.std(axis=1, keepdims=True) + 1e-9)

scores = {}
scores["desc_dense"] = Ete @ Ddesc.T
scores["desc_sparse"] = np.array([[sparse_dot(s, m) for m in desc_sparse_maps] for s in test_sparse])
scores["centroid_dense"] = Ete @ cent.T
scores["desc_fused"] = 0.6 * z(scores["desc_dense"]) + 0.4 * z(scores["desc_sparse"])
scores["centroid_fused"] = 0.6 * z(scores["centroid_dense"]) + 0.4 * z(scores["desc_sparse"])

coef_q = np.frombuffer(base64.b64decode(pack["heads"]["dense_coef_int8_b64"]), dtype=np.int8).reshape(K, dim)
coef = coef_q.astype(np.float32) * np.array(pack["heads"]["dense_coef_scales"], dtype=np.float32)[:, None]
scores["head_dense"] = Ete @ coef.T + np.array(pack["heads"]["dense_intercept"])
# sparse head via top-bucket weights
S_head = np.zeros((len(Xte), K), dtype=np.float64)
for c in range(K):
    wmap = dict(pack["heads"]["sparse_top"][c])
    S_head[:, c] = [sum(v * wmap.get(b, 0.0) for b, v in s.items()) for s in test_sparse]
S_head += np.array(pack["heads"]["sparse_intercept"])
scores["head_sparse"] = S_head
scores["head_fused"] = 0.5 * z(scores["head_dense"]) + 0.5 * z(scores["head_sparse"])

# exemplar vote: cos to nearest exemplars, share among top-10 votes
ex_dense = np.stack([
    np.frombuffer(base64.b64decode(e["dense_int8_b64"]), dtype=np.int8).astype(np.float32) * e["dense_scale"]
    for e in pack["exemplars"]])
ex_dense = ex_dense / (np.linalg.norm(ex_dense, axis=1, keepdims=True) + 1e-12)
ex_opt = np.array([e["option"] for e in pack["exemplars"]])
sim = Ete @ ex_dense.T
vote = np.zeros((len(Xte), K))
top_idx = np.argpartition(-sim, 10, axis=1)[:, :10]
for i in range(len(Xte)):
    for j in top_idx[i]:
        vote[i, ex_opt[j]] += max(float(sim[i, j]), 0.0)
scores["exemplar_vote"] = vote
for delta in (0.25, 0.5, 1.0):
    scores[f"head_fused+ex{delta}"] = z(scores["head_fused"]) + delta * z(vote)

res = {}
for name, S in scores.items():
    a = accuracy(yte, S.argmax(axis=1))
    res[name] = a
    print(f"{name:22s} {a:.4f}")

outj = ROOT / "results/phase0prime/banking77_pack_v0.json"
outj.write_text(json.dumps(res, indent=2))
print("wrote", outj)
