"""Decision Pack compiler v0 (spec §5.6).

A pack compiles a registered schema into runtime artefacts:
- per-option description prototypes (dense + sparse)
- per-option example-centroid prototypes (dense + sparse)
- per-option LINEAR HEADS trained on pack data (dense LR coefs in sketch
  space; sparse LR coefs sparsified to top buckets) — Phase 0' finding:
  centroid prototypes lose ~9 pts to linear heads on fixed schemas, so
  heads are compiled into the pack; runtime stays lookup+dot.
- binary codes of the blended dense prototype (prefilter)
- exemplars (INT8 dense + sparse, capped per option)

Scoring modes are evaluated by eval/pack_eval.py. Python-side v0.
"""
import base64, json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from reference import ReferenceSketcher, sparse_sketch


def sparse_matrix(texts):
    rows, cols, vals = [], [], []
    for i, t in enumerate(texts):
        for b, v in sparse_sketch(t).items():
            rows.append(i); cols.append(b); vals.append(v)
    return csr_matrix((vals, (rows, cols)), shape=(len(texts), 1 << 15))


def binary_hex(vec):
    bits = (np.asarray(vec) >= 0)
    by = np.packbits(bits)
    return by.tobytes().hex()


def quantize_rows(mat):
    scales = np.abs(mat).max(axis=1) / 127.0
    scales[scales == 0] = 1.0
    q = np.round(mat / scales[:, None]).clip(-127, 127).astype(np.int8)
    return q, scales


def compile_pack(pack_id, domain_id, instruction, options, train_texts, train_labels,
                 ref: ReferenceSketcher, exemplars_per_option=10, sparse_head_top=256,
                 blend_desc_centroid=0.3, sparse_head_full=True, sparse_expansion=1.0):
    """options: list of (name, description). train_labels: indices into options."""
    y = np.asarray(train_labels)
    classes = list(range(len(options)))
    E = ref.dense(train_texts)
    S = sparse_matrix(train_texts)
    desc_texts = [f"{instruction} {n} {d}" for n, d in options]
    Ddesc = ref.dense(desc_texts)

    opt_entries = []
    q_cent, cent_scales = quantize_rows(np.stack([
        normalize(E[y == c].mean(axis=0, keepdims=True))[0] if (y == c).any() else Ddesc[c]
        for c in classes
    ]))
    blended = normalize((1 - blend_desc_centroid) * Ddesc +
                        blend_desc_centroid * np.stack([
                            E[y == c].mean(axis=0) if (y == c).any() else Ddesc[c] for c in classes
                        ]))
    # compile-time sparse expansion neighbours (measured +0.7-1.1pt fused
    # zero-shot on Banking77-novel/CLINC, eval/sparse_expansion.py)
    _exp_table = None
    if sparse_expansion and sparse_expansion > 0:
        _emb = np.asarray(ref.model.embedding, dtype=np.float32)
        _exp_table = _emb / (np.linalg.norm(_emb, axis=1, keepdims=True) + 1e-12)
        _exp_tokens = list(ref.model.tokens)
    def _expand_sparse(base_dict, dvec):
        sims = _exp_table @ dvec
        words = []
        for i in np.argsort(-sims):
            t = _exp_tokens[i].replace("##", "")
            if len(t) >= 3 and t.isalpha() and t.islower():
                words.append(t)
            if len(words) >= 20:
                break
        merged = dict(base_dict)
        for b, v in sparse_sketch(" ".join(words)).items():
            merged[b] = merged.get(b, 0.0) + sparse_expansion * v
        n = float(np.sqrt(sum(v * v for v in merged.values()))) or 1.0
        return {b: v / n for b, v in merged.items()}

    for c in classes:
        name, desc = options[c]
        _sp = sparse_sketch(desc_texts[c])
        if _exp_table is not None:
            _sp = _expand_sparse(_sp, Ddesc[c])
        sp_desc = [[int(b), round(float(v), 4)] for b, v in sorted(_sp.items())]
        opt_entries.append({
            "name": name, "description": desc,
            "dense_desc": [round(float(x), 5) for x in Ddesc[c]],
            "dense_centroid_int8_b64": base64.b64encode(q_cent[c].tobytes()).decode(),
            "dense_centroid_scale": float(cent_scales[c]),
            "sparse_desc": sp_desc,
            "binary_hex": binary_hex(blended[c]),
        })

    # linear heads
    lr_d = LogisticRegression(max_iter=500, C=4).fit(E, y)
    lr_s = LogisticRegression(max_iter=500, C=4).fit(S, y)
    # reorder coefs to classes order (sklearn sorts classes_ ascending == our indices if all present)
    assert list(lr_d.classes_) == classes and list(lr_s.classes_) == classes
    dense_head_q, dense_head_scales = quantize_rows(lr_d.coef_.astype(np.float32))
    sparse_head = []
    for c in classes:
        w = lr_s.coef_[c]
        top = np.argpartition(-np.abs(w), sparse_head_top)[:sparse_head_top]
        sparse_head.append([[int(b), round(float(w[b]), 5)] for b in top])
    sparse_full = None
    if sparse_head_full:
        sq, s_scales = quantize_rows(lr_s.coef_.astype(np.float32))
        sparse_full = {
            "coef_int8_b64": base64.b64encode(sq.tobytes()).decode(),
            "scales": [float(x) for x in s_scales],
            "dim": int(lr_s.coef_.shape[1]),
        }

    # exemplars
    exemplars = []
    rng = np.random.default_rng(0)
    E_q, E_scales = quantize_rows(E)
    S_dense = S.toarray() if len(train_texts) <= 20000 else None
    for c in classes:
        idx = np.where(y == c)[0]
        pick = rng.choice(idx, size=min(exemplars_per_option, len(idx)), replace=False) if len(idx) else []
        for i in pick:
            sp = sparse_sketch(train_texts[i])
            exemplars.append({
                "option": int(c),
                "dense_int8_b64": base64.b64encode(E_q[i].tobytes()).decode(),
                "dense_scale": float(E_scales[i]),
                "sparse": [[int(b), round(float(v), 4)] for b, v in sorted(sp.items())],
            })

    pack = {
        "pack_id": pack_id, "domain_id": domain_id, "instruction": instruction,
        "options": opt_entries,
        "heads": {
            "dense_coef_int8_b64": base64.b64encode(dense_head_q.tobytes()).decode(),
            "dense_coef_scales": [float(x) for x in dense_head_scales],
            "dense_intercept": [float(x) for x in lr_d.intercept_],
            "sparse_top": sparse_head,
            "sparse_intercept": [float(x) for x in lr_s.intercept_],
            "sparse_full": sparse_full,
        },
        "exemplars": exemplars,
        "meta": {"n_train": int(len(train_texts)), "blend_desc_centroid": blend_desc_centroid,
                 "exemplars_per_option": exemplars_per_option},
    }
    return pack
