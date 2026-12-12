"""Specialist v3: FIXED ensemble recipe (no per-head selection).
Views per head: denseStruct2 LR, sparse LR, TF-IDF LR, GBM(dense+struct).
Variants: ens_all (4 views), ens_noGBM (3 views), denseStruct-only.
Fit on full train, evaluate test. Also val sanity via subtrain fit for ens_all.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, hstack as sp_hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch
from td_features import load_td, collect_numeric_paths, numeric_matrix
from metrics import accuracy

train_rows = load_td("train"); test_rows = load_td("test")
workflows = sorted(set(r["workflow"] for r in train_rows))
ref = ReferenceSketcher()
def dense_of(rows): return ref.dense([r["flat"] for r in rows])
def sparse_of(rows):
    rr, cc, vv = [], [], []
    for i, r in enumerate(rows):
        for b, v in sparse_sketch(r["flat"]).items():
            rr.append(i); cc.append(b); vv.append(v)
    return csr_matrix((vv, (rr, cc)), shape=(len(rows), 1 << 15))
print("sketching...")
Dtr, Dte = dense_of(train_rows), dense_of(test_rows)
Str, Ste = sparse_of(train_rows), sparse_of(test_rows)

def gold_label(g): return max(g["probabilities"], key=lambda k: g["probabilities"][k])
def zlog(P):
    L = np.log(np.clip(P, 1e-9, 1))
    return (L - L.mean(axis=1, keepdims=True)) / (L.std(axis=1, keepdims=True) + 1e-9)
def fuse(Ps):
    Z = np.mean([zlog(P) for P in Ps], axis=0)
    e = np.exp(Z - Z.max(axis=1, keepdims=True)); return e / e.sum(axis=1, keepdims=True)

struct_train, struct_test = {}, {}
for wf in workflows:
    tr_w = [i for i, r in enumerate(train_rows) if r["workflow"] == wf]
    te_w = [i for i, r in enumerate(test_rows) if r["workflow"] == wf]
    paths = collect_numeric_paths([train_rows[i]["state_obj"] for i in tr_w])
    Mtr, keys = numeric_matrix([train_rows[i]["state_obj"] for i in tr_w], paths)
    Mte, _ = numeric_matrix([test_rows[i]["state_obj"] for i in te_w], paths)
    struct_train[wf] = (tr_w, Mtr); struct_test[wf] = (te_w, Mte)

def get_struct(idxs, wf, which):
    lst, M = (struct_train if which == "train" else struct_test)[wf]
    pos = {g: j for j, g in enumerate(lst)}
    return np.stack([M[pos[i]] for i in idxs])
def stdz(M, mu, sd, scale): return np.nan_to_num((M - mu) / sd) * scale

totals = {v: [0, 0] for v in ["ens_all", "ens_noGBM", "denseStruct", "tfidf_only"]}
per_head = {v: {} for v in totals}
for wf in workflows:
    full_w = [i for i, r in enumerate(train_rows) if r["workflow"] == wf]
    te_w = [i for i, r in enumerate(test_rows) if r["workflow"] == wf]
    wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=20000)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=20000)
    T_full = sp_hstack([wv.fit_transform([train_rows[i]["flat"] for i in full_w]),
                        cv.fit_transform([train_rows[i]["flat"] for i in full_w])]).tocsr()
    T_te = sp_hstack([wv.transform([test_rows[i]["flat"] for i in te_w]),
                      cv.transform([test_rows[i]["flat"] for i in te_w])]).tocsr()
    M_full = get_struct(full_w, wf, "train"); M_te = get_struct(te_w, wf, "test")
    mu = np.nanmean(M_full, axis=0); sd = np.nanstd(M_full, axis=0); sd[sd == 0] = 1
    qids = list(train_rows[full_w[0]]["questions_obj"].keys())
    for qid in qids:
        y_raw = np.array([gold_label(train_rows[i]["gold_obj"][qid]) for i in full_w], dtype=object)
        classes = sorted(set(y_raw)); cmap = {c: j for j, c in enumerate(classes)}
        y = np.array([cmap[v] for v in y_raw])
        golds = np.array([gold_label(test_rows[i]["gold_obj"][qid]) for i in te_w], dtype=object)
        Xd_tr = np.hstack([Dtr[full_w], stdz(M_full, mu, sd, 2.0)])
        Xd_te = np.hstack([Dte[te_w], stdz(M_te, mu, sd, 2.0)])
        Xg_tr = np.hstack([Dtr[full_w], stdz(M_full, mu, sd, 1.0)])
        Xg_te = np.hstack([Dte[te_w], stdz(M_te, mu, sd, 1.0)])
        P_ds = LogisticRegression(max_iter=1000, C=4).fit(Xd_tr, y).predict_proba(Xd_te)
        P_sp = LogisticRegression(max_iter=1000, C=4).fit(Str[full_w], y).predict_proba(Ste[te_w])
        P_tf = LogisticRegression(max_iter=1000, C=4).fit(T_full, y).predict_proba(T_te)
        P_gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_depth=3, random_state=0).fit(Xg_tr, y).predict_proba(Xg_te)
        preds = {
            "ens_all": fuse([P_ds, P_sp, P_tf, P_gb]),
            "ens_noGBM": fuse([P_ds, P_sp, P_tf]),
            "denseStruct": P_ds,
            "tfidf_only": P_tf,
        }
        for v, P in preds.items():
            pl = np.array([classes[j] for j in P.argmax(axis=1)], dtype=object)
            ok = int((pl == golds).sum())
            totals[v][0] += ok; totals[v][1] += len(te_w)
            per_head[v][f"{wf}:{qid}"] = accuracy(golds, pl)
        print(f"{wf}:{qid} ens_all={per_head['ens_all'][f'{wf}:{qid}']:.3f} ens_noGBM={per_head['ens_noGBM'][f'{wf}:{qid}']:.3f} ds={per_head['denseStruct'][f'{wf}:{qid}']:.3f}")

res = {v: {"micro": totals[v][0] / totals[v][1],
           "macro": float(np.mean(list(per_head[v].values())))} for v in totals}
print("RESULTS", json.dumps(res, indent=2))
out = ROOT / "results/phase1server/typed_decisions_v3.json"
out.write_text(json.dumps({"summary": res, "per_head": per_head}, indent=2))
print("wrote", out)
