"""Banking77 baselines across spec regimes (public train/test split).

Regime A (fixed schema): all 77 labels in train.
Regime B (novel labels): 20 labels held out entirely; zero-shot prototypes
from label-name descriptions only. Exploratory: fusion sweep reported on test.
All timings Python-level on this machine (upper bounds).
"""
import json, time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, hstack as sp_hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch, sparse_dot
from metrics import accuracy, paired_bootstrap_ci

def load(split):
    rows = [json.loads(l) for l in open(ROOT / f"data/banking77_{split}.jsonl")]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])

labels = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
Xtr, ytr = load("train"); Xte, yte = load("test")
print(f"train={len(Xtr)} test={len(Xte)} labels={len(labels)}")
ref = ReferenceSketcher()
results = {}

# ---------- dense static embeddings (batched) ----------
Etr = ref.dense(Xtr); Ete = ref.dense(Xte)

# ---------- Regime A: fixed schema ----------
print("\n== Regime A: fixed schema (official split) ==")
lr = LogisticRegression(max_iter=500, C=4).fit(Etr, ytr)
results["A_static_lr"] = accuracy(yte, lr.predict(Ete))
print(f"static+LR            {results['A_static_lr']:.4f}")

# our sparse sketch matrix (exact Rust-hash algorithm via reference)
def sparse_matrix(texts):
    rows, cols, vals = [], [], []
    for i, t in enumerate(texts):
        for b, v in sparse_sketch(t).items():
            rows.append(i); cols.append(b); vals.append(v)
    return csr_matrix((vals, (rows, cols)), shape=(len(texts), 1 << 15))

Str = sparse_matrix(Xtr); Ste = sparse_matrix(Xte)
lrs = LogisticRegression(max_iter=500, C=4).fit(Str, ytr)
results["A_sparse_lr"] = accuracy(yte, lrs.predict(Ste))
print(f"sparse-sketch+LR     {results['A_sparse_lr']:.4f}")

wvec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=30000)
cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=30000)
Ttr = sp_hstack([wvec.fit_transform(Xtr), cvec.fit_transform(Xtr)]).tocsr()
Tte = sp_hstack([wvec.transform(Xte), cvec.transform(Xte)]).tocsr()
lrt = LogisticRegression(max_iter=500, C=4).fit(Ttr, ytr)
results["A_tfidf_lr"] = accuracy(yte, lrt.predict(Tte))
print(f"TF-IDF+LR            {results['A_tfidf_lr']:.4f}")

# centroid prototypes (pack-like, no LR)
def centroids_dense(E, y, classes):
    C = np.stack([E[y == c].mean(axis=0) for c in classes])
    return normalize(C)

classes = list(range(77))
Cd = centroids_dense(Etr, ytr, classes)
pred_d = (Ete @ Cd.T).argmax(axis=1)
results["A_dense_centroid"] = accuracy(yte, pred_d)
print(f"dense centroid       {results['A_dense_centroid']:.4f}")

# sparse centroids: mean of per-class sparse dicts
def sparse_centroid_scores(Ste_mat, Str_mat, y, classes):
    cents = []
    for c in classes:
        m = Str_mat[y == c].mean(axis=0)
        cents.append(np.asarray(m).ravel())
    C = normalize(np.stack(cents).astype(np.float32))
    return (Ste_mat @ C.T).toarray() if hasattr(Ste_mat @ C.T, "toarray") else Ste_mat @ C.T

sp_scores = np.asarray(Ste @ normalize(np.stack([
    np.asarray(Str[ytr == c].mean(axis=0)).ravel() for c in classes
]).astype(np.float32)).T)
pred_s = sp_scores.argmax(axis=1)
results["A_sparse_centroid"] = accuracy(yte, pred_s)
print(f"sparse centroid      {results['A_sparse_centroid']:.4f}")

de_scores = Ete @ Cd.T
def z(S): return (S - S.mean(axis=1, keepdims=True)) / (S.std(axis=1, keepdims=True) + 1e-9)
for a in (0.5, 0.65, 0.75, 0.85):
    p = (a * z(de_scores) + (1 - a) * z(sp_scores)).argmax(axis=1)
    results[f"A_fused_centroid_a{a}"] = accuracy(yte, p)
    print(f"fused centroid a={a}   {results[f'A_fused_centroid_a{a}']:.4f}")

# ---------- Regime B: novel labels (20 held out) ----------
print("\n== Regime B: novel labels (zero-shot descriptions) ==")
rng = np.random.default_rng(0)
held = sorted(rng.choice(77, size=20, replace=False).tolist())
known = [c for c in range(77) if c not in held]
print("held-out labels:", [labels[c] for c in held])
ktr = np.isin(ytr, known); kte = np.isin(yte, held)
desc_texts = [labels[c].replace("_", " ") for c in held]
Ddesc = ref.dense(desc_texts)
dense_scores = Ete[kte] @ Ddesc.T
pred = np.array([held[j] for j in dense_scores.argmax(axis=1)])
results["B_dense_proto"] = accuracy(yte[kte], pred); print(f"dense proto      {results['B_dense_proto']:.4f}")
sp_desc = [sparse_sketch(t) for t in desc_texts]
sparse_scores = np.array([[sparse_dot(sparse_sketch(t), d) for d in sp_desc] for t in np.array(Xte)[kte]])
pred = np.array([held[j] for j in sparse_scores.argmax(axis=1)])
results["B_sparse_proto"] = accuracy(yte[kte], pred); print(f"sparse proto     {results['B_sparse_proto']:.4f}")
# TF-IDF proto (fit on known-label train only)
wv2 = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=30000).fit(np.array(Xtr)[ktr])
D_t = normalize(wv2.transform(desc_texts).astype(np.float32))
tf_scores = (wv2.transform(np.array(Xte)[kte]) @ D_t.T).toarray()
pred = np.array([held[j] for j in tf_scores.argmax(axis=1)])
results["B_tfidf_proto"] = accuracy(yte[kte], pred); print(f"TF-IDF proto     {results['B_tfidf_proto']:.4f}")
for a in (0.5, 0.65, 0.75, 0.85):
    f = a * z(dense_scores) + (1 - a) * z(sparse_scores)
    pred = np.array([held[j] for j in f.argmax(axis=1)])
    results[f"B_fused_proto_a{a}"] = accuracy(yte[kte], pred)
    print(f"fused proto a={a}  {results[f'B_fused_proto_a{a}']:.4f}")
# paired CI: fused(0.75) vs dense-only correctness
f75 = (0.75 * z(dense_scores) + 0.25 * z(sparse_scores)).argmax(axis=1)
corr_f = np.array([held[j] for j in f75]) == yte[kte]
corr_d = np.array([held[j] for j in dense_scores.argmax(axis=1)]) == yte[kte]
d, lo, hi = paired_bootstrap_ci(corr_f, corr_d)
results["B_fused075_vs_dense_paired"] = {"delta": d, "ci95": [lo, hi]}
print(f"paired fused0.75-dense delta={d:+.4f} CI95=[{lo:+.4f},{hi:+.4f}]")

# ---------- latency (python, single-doc) ----------
sample = Xte[:200]
t0 = time.perf_counter()
for t in sample: ref.dense([t])
results["lat_static_encode_ms_doc"] = (time.perf_counter() - t0) / len(sample) * 1000
t0 = time.perf_counter()
for t in sample: sparse_sketch(t)
results["lat_sparse_sketch_ms_doc"] = (time.perf_counter() - t0) / len(sample) * 1000
print("latency ms/doc (python): static", round(results["lat_static_encode_ms_doc"], 3),
      "sparse", round(results["lat_sparse_sketch_ms_doc"], 3))

out = ROOT / "results/phase0prime/banking77_baselines.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"held_out_labels": held, "accuracies": results,
                           "n_test": int(len(yte)), "n_test_novel": int(kte.sum())}, indent=2))
print("wrote", out)
