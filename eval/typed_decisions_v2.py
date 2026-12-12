"""Specialist v2: add TF-IDF view, GBM(dense+struct), struct-scale sweep.
Selection on within-train val; refit full train; test once.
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

rng = np.random.default_rng(0)
val_set = set()
for wf in workflows:
    idx = [i for i, r in enumerate(train_rows) if r["workflow"] == wf]
    rng.shuffle(idx); val_set.update(idx[:int(0.2 * len(idx))])
sub_idx = [i for i in range(len(train_rows)) if i not in val_set]
val_idx = sorted(val_set)

def gold_label(g): return max(g["probabilities"], key=lambda k: g["probabilities"][k])

# structured matrices per workflow (train rows + test rows separately indexed by global pos)
struct_train, struct_test = {}, {}
for wf in workflows:
    tr_w = [i for i, r in enumerate(train_rows) if r["workflow"] == wf]
    te_w = [i for i, r in enumerate(test_rows) if r["workflow"] == wf]
    paths = collect_numeric_paths([train_rows[i]["state_obj"] for i in tr_w])
    Mtr, keys = numeric_matrix([train_rows[i]["state_obj"] for i in tr_w], paths)
    Mte, _ = numeric_matrix([test_rows[i]["state_obj"] for i in te_w], paths)
    struct_train[wf] = (tr_w, Mtr); struct_test[wf] = (te_w, Mte)

def get_struct(idxs, wf, which, mu_sd=None):
    lst, M = (struct_train if which == "train" else struct_test)[wf]
    pos = {g: j for j, g in enumerate(lst)}
    return np.stack([M[pos[i]] for i in idxs])

def stdz(M, mu, sd, scale):
    return np.nan_to_num((M - mu) / sd) * scale

def zlog(P):
    L = np.log(np.clip(P, 1e-9, 1))
    return (L - L.mean(axis=1, keepdims=True)) / (L.std(axis=1, keepdims=True) + 1e-9)

def fuse(P1, P2, w=0.5):
    Z = w * zlog(P1) + (1 - w) * zlog(P2)
    e = np.exp(Z - Z.max(axis=1, keepdims=True)); return e / e.sum(axis=1, keepdims=True)

def align_probs(P, src_classes, dst_classes):
    out = np.full((P.shape[0], len(dst_classes)), 1e-9)
    for j, c in enumerate(src_classes):
        if c in dst_classes: out[:, dst_classes.index(c)] = P[:, j]
    return out / out.sum(axis=1, keepdims=True)

total_correct = 0; total = 0; per_head = {}
for wf in workflows:
    sub_w = [i for i in sub_idx if train_rows[i]["workflow"] == wf]
    val_w = [i for i in val_idx if train_rows[i]["workflow"] == wf]
    full_w = [i for i, r in enumerate(train_rows) if r["workflow"] == wf]
    te_w = [i for i, r in enumerate(test_rows) if r["workflow"] == wf]
    # tfidf fit on subtrain (selection) and full (final)
    def tfidf_mats(fit_idx, idxs_list):
        wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=20000)
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=20000)
        wv.fit([train_rows[i]["flat"] for i in fit_idx]); cv.fit([train_rows[i]["flat"] for i in fit_idx])
        def tr(idxs, rows):
            return sp_hstack([wv.transform([rows[i]["flat"] for i in idxs]),
                              cv.transform([rows[i]["flat"] for i in idxs])]).tocsr()
        return tr
    tr_sub = tfidf_mats(sub_w, None)
    T_sub, T_val = tr_sub(sub_w, train_rows), tr_sub(val_w, train_rows)
    tr_full = tfidf_mats(full_w, None)
    T_full, T_te = tr_full(full_w, train_rows), tr_full(te_w, test_rows)
    # struct stats
    M_sub = get_struct(sub_w, wf, "train")
    mu_s = np.nanmean(M_sub, axis=0); sd_s = np.nanstd(M_sub, axis=0); sd_s[sd_s == 0] = 1
    M_full = get_struct(full_w, wf, "train")
    mu_f = np.nanmean(M_full, axis=0); sd_f = np.nanstd(M_full, axis=0); sd_f[sd_f == 0] = 1

    qids = list(train_rows[sub_w[0]]["questions_obj"].keys())
    for qid in qids:
        def y_of(idxs, rows):
            return np.array([gold_label(rows[i]["gold_obj"][qid]) for i in idxs], dtype=object)
        y_sub_s = y_of(sub_w, train_rows); classes = sorted(set(y_sub_s))
        cmap = {c: j for j, c in enumerate(classes)}
        y_sub = np.array([cmap[v] for v in y_sub_s])
        y_val_s = y_of(val_w, train_rows)
        valid = np.array([v in cmap for v in y_val_s])
        y_val = np.array([cmap.get(v, 0) for v in y_val_s])

        def eval_on_val(make_preds):
            P = make_preds()
            return accuracy(y_val[valid], P[valid].argmax(axis=1))

        cands = {}
        # dense
        hd = LogisticRegression(max_iter=1000, C=4).fit(Dtr[sub_w], y_sub)
        cands["dense"] = ("pred", hd, (Dtr[val_w],), classes)
        # sparse
        hs = LogisticRegression(max_iter=1000, C=4).fit(Str[sub_w], y_sub)
        cands["sparse"] = ("pred", hs, (Str[val_w],), classes)
        # tfidf
        ht = LogisticRegression(max_iter=1000, C=4).fit(T_sub, y_sub)
        cands["tfidf"] = ("pred", ht, (T_val,), classes)
        # dense+struct scales
        best_struct = {}
        for scale in (2.0, 6.0):
            Xsub = np.hstack([Dtr[sub_w], stdz(M_sub, mu_s, sd_s, scale)])
            Xval = np.hstack([Dtr[val_w], stdz(get_struct(val_w, wf, "train"), mu_s, sd_s, scale)])
            h = LogisticRegression(max_iter=1000, C=4).fit(Xsub, y_sub)
            cands[f"denseStruct{scale:g}"] = ("predmat", h.predict_proba(Xval), classes)
            best_struct[scale] = cands[f"denseStruct{scale:g}"]
        # GBM dense+struct(scale1)
        Xsub_g = np.hstack([Dtr[sub_w], stdz(M_sub, mu_s, sd_s, 1.0)])
        Xval_g = np.hstack([Dtr[val_w], stdz(get_struct(val_w, wf, "train"), mu_s, sd_s, 1.0)])
        hg = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_depth=3, random_state=0).fit(Xsub_g, y_sub)
        cands["gbm"] = ("predmat", hg.predict_proba(Xval_g), classes)
        # fused denseStruct2+tfidf and dense+tfidf
        Pd = hd.predict_proba(Dtr[val_w]); Pt = ht.predict_proba(T_val)
        cands["dense+tfidf"] = ("predmat", fuse(Pd, Pt), classes)

        best_name, best_acc, best_P = None, -1, None
        for name, spec in cands.items():
            if spec[0] == "pred":
                _, model_, feats, cls_ = spec
                P = model_.predict_proba(feats[0])
                P = align_probs(P, list(model_.classes_), list(range(len(classes)))) if False else P
                # classes_ are ints 0..K-1 already (y_sub encoded); fine
            else:
                P = spec[1]
            acc = accuracy(y_val[valid], P[valid].argmax(axis=1))
            if acc > best_acc: best_acc, best_name = acc, name
        # refit chosen on full train
        y_full_s = y_of(full_w, train_rows); classes_f = sorted(set(y_full_s))
        cmap_f = {c: j for j, c in enumerate(classes_f)}
        y_full = np.array([cmap_f[v] for v in y_full_s])
        def remap(P, src_classes_sorted, dst_classes):
            # src_classes_sorted are encoded ints referring to `classes` order (sub) or classes_f (full)
            return P  # probs columns already in encoded order of training labels; handled at predict time below
        if best_name == "dense":
            mdl = LogisticRegression(max_iter=1000, C=4).fit(Dtr[full_w], y_full)
            P_te = mdl.predict_proba(Dte[te_w]); src = classes_f
        elif best_name == "sparse":
            mdl = LogisticRegression(max_iter=1000, C=4).fit(Str[full_w], y_full)
            P_te = mdl.predict_proba(Ste[te_w]); src = classes_f
        elif best_name == "tfidf":
            mdl = LogisticRegression(max_iter=1000, C=4).fit(T_full, y_full)
            P_te = mdl.predict_proba(T_te); src = classes_f
        elif best_name.startswith("denseStruct"):
            scale = float(best_name.replace("denseStruct", ""))
            Xf = np.hstack([Dtr[full_w], stdz(M_full, mu_f, sd_f, scale)])
            mdl = LogisticRegression(max_iter=1000, C=4).fit(Xf, y_full)
            Xt = np.hstack([Dte[te_w], stdz(get_struct(te_w, wf, "test"), mu_f, sd_f, scale)])
            P_te = mdl.predict_proba(Xt); src = classes_f
        elif best_name == "gbm":
            Xf = np.hstack([Dtr[full_w], stdz(M_full, mu_f, sd_f, 1.0)])
            mdl = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_depth=3, random_state=0).fit(Xf, y_full)
            Xt = np.hstack([Dte[te_w], stdz(get_struct(te_w, wf, "test"), mu_f, sd_f, 1.0)])
            P_te = mdl.predict_proba(Xt); src = classes_f
        elif best_name == "dense+tfidf":
            md = LogisticRegression(max_iter=1000, C=4).fit(Dtr[full_w], y_full)
            mt = LogisticRegression(max_iter=1000, C=4).fit(T_full, y_full)
            P_te = fuse(md.predict_proba(Dte[te_w]), mt.predict_proba(T_te)); src = classes_f
        else:
            raise RuntimeError(best_name)
        # mdl classes_ are encoded ints sorted = classes_f order
        pred_lab = [src[j] for j in P_te.argmax(axis=1)]
        golds = y_of(te_w, test_rows)
        ah = accuracy(golds, np.array(pred_lab, dtype=object))
        per_head[f"{wf}:{qid}"] = {"acc": ah, "config": best_name, "val_acc": best_acc}
        total_correct += int((np.array(pred_lab, dtype=object) == golds).sum()); total += len(te_w)
        print(f"{wf}:{qid} best={best_name} val={best_acc:.3f} test={ah:.3f}")

res = {"specialist_v2_micro": total_correct / total,
       "specialist_v2_macro": float(np.mean([v["acc"] for v in per_head.values()])),
       "per_head": per_head}
print("RESULTS", res["specialist_v2_micro"], res["specialist_v2_macro"])
out = ROOT / "results/phase1server/typed_decisions_v2.json"
out.write_text(json.dumps(res, indent=2))
print("wrote", out)
