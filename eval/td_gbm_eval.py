"""GBM head validation for TD packs: per-head val selection among
{denseStruct LR, sparse LR, fused LR, GBDT(dense+struct)}; refit full;
test micro for (a) compiler-current modes, (b) selection incl. GBM."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch
from td_features import load_td, collect_numeric_paths, numeric_matrix
from metrics import accuracy

train_rows = load_td("train"); test_rows = load_td("test")
workflows = sorted(set(r["workflow"] for r in train_rows))
ref = ReferenceSketcher()
def gold_label(g): return max(g["probabilities"], key=lambda k: g["probabilities"][k])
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

def zlog(P):
    L = np.log(np.clip(P, 1e-9, 1))
    return (L - L.mean(axis=1, keepdims=True)) / (L.std(axis=1, keepdims=True) + 1e-9)
def fuse(P1, P2):
    Z = 0.5 * zlog(P1) + 0.5 * zlog(P2)
    e = np.exp(Z - Z.max(axis=1, keepdims=True)); return e / e.sum(axis=1, keepdims=True)

results = {"current_modes": [0, 0], "with_gbm": [0, 0]}
per_head = {}
for wf in workflows:
    full_w = [i for i, r in enumerate(train_rows) if r["workflow"] == wf]
    sub_w = [i for i in full_w if i not in val_set]
    val_w = [i for i in full_w if i in val_set]
    te_w = [i for i, r in enumerate(test_rows) if r["workflow"] == wf]
    paths = collect_numeric_paths([train_rows[i]["state_obj"] for i in full_w])
    Mfull, _ = numeric_matrix([train_rows[i]["state_obj"] for i in full_w], paths)
    Mte, _ = numeric_matrix([test_rows[i]["state_obj"] for i in te_w], paths)
    pos = {g: j for j, g in enumerate(full_w)}
    def struct_feats(idxs, fit_idxs, Mall, scale):
        Mfit = np.stack([Mall[pos[i]] for i in fit_idxs])
        mu = np.nanmean(Mfit, axis=0); sd = np.nanstd(Mfit, axis=0); sd[sd == 0] = 1
        M = np.stack([Mall[pos[i]] for i in idxs])
        return np.nan_to_num((M - mu) / sd) * scale
    for qid in train_rows[full_w[0]]["questions_obj"]:
        def labels(idxs, rows):
            out, keep = [], []
            for i in idxs:
                gl = gold_label(rows[i]["gold_obj"][qid])
                out.append(gl); keep.append(i)
            return keep, np.array(out, dtype=object)
        sub_k, y_sub_s = labels(sub_w, train_rows)
        val_k, y_val_s = labels(val_w, train_rows)
        full_k, y_full_s = labels(full_w, train_rows)
        classes = sorted(set(y_full_s.tolist()))
        cmap = {c: j for j, c in enumerate(classes)}
        def enc(y): return np.array([cmap[v] for v in y])
        y_sub, y_val, y_full = enc(y_sub_s), enc(y_val_s), enc(y_full_s)
        # candidate probs on val (subtrain fits)
        Xs2_sub = np.hstack([Dtr[sub_k], struct_feats(sub_k, sub_k, Mfull, 2.0)])
        Xs2_val = np.hstack([Dtr[val_k], struct_feats(val_k, sub_k, Mfull, 2.0)])
        Xs1_sub = np.hstack([Dtr[sub_k], struct_feats(sub_k, sub_k, Mfull, 1.0)])
        Xs1_val = np.hstack([Dtr[val_k], struct_feats(val_k, sub_k, Mfull, 1.0)])
        cand = {}
        hd = LogisticRegression(max_iter=1000, C=4).fit(Xs2_sub, y_sub)
        cand["denseStruct"] = hd.predict_proba(Xs2_val)
        hs = LogisticRegression(max_iter=1000, C=4).fit(Str[sub_k], y_sub)
        cand["sparse"] = hs.predict_proba(Str[val_k])
        cand["fused"] = fuse(hd.predict_proba(Xs2_val), hs.predict_proba(Str[val_k]))
        gb = GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=3, subsample=0.8, random_state=0)
        gb.fit(Xs1_sub, y_sub)
        cand["gbm"] = gb.predict_proba(Xs1_val)
        vacc = {k: accuracy(y_val, P.argmax(axis=1)) for k, P in cand.items()}
        best_cur = max(["denseStruct", "sparse", "fused"], key=lambda k: vacc[k])
        best_all = max(cand.keys(), key=lambda k: vacc[k])
        # refit full for both choices, predict test
        Xf2 = np.hstack([Dtr[full_k], struct_feats(full_k, full_k, Mfull, 2.0)])
        Xt2 = np.hstack([Dte[te_w], struct_feats(te_w, full_k, Mte, 2.0)]) if False else None
        # struct for test uses full mu/sd: recompute properly below per mode
        def struct_test(scale):
            Mfit = np.stack([Mfull[pos[i]] for i in full_k])
            mu = np.nanmean(Mfit, axis=0); sd = np.nanstd(Mfit, axis=0); sd[sd == 0] = 1
            return np.nan_to_num((Mte - mu) / sd) * scale
        Xt2 = np.hstack([Dte[te_w], struct_test(2.0)])
        Xt1 = np.hstack([Dte[te_w], struct_test(1.0)])
        def predict(mode):
            if mode == "denseStruct":
                m = LogisticRegression(max_iter=1000, C=4).fit(Xf2, y_full)
                return m.predict_proba(Xt2)
            if mode == "sparse":
                m = LogisticRegression(max_iter=1000, C=4).fit(Str[full_k], y_full)
                return m.predict_proba(Ste[te_w])
            if mode == "fused":
                md = LogisticRegression(max_iter=1000, C=4).fit(Xf2, y_full)
                ms = LogisticRegression(max_iter=1000, C=4).fit(Str[full_k], y_full)
                return fuse(md.predict_proba(Xt2), ms.predict_proba(Ste[te_w]))
            if mode == "gbm":
                Xf1 = np.hstack([Dtr[full_k], struct_feats(full_k, full_k, Mfull, 1.0)])
                m = GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=3, subsample=0.8, random_state=0).fit(Xf1, y_full)
                return m.predict_proba(Xt1)
        golds = np.array([gold_label(test_rows[i]["gold_obj"][qid]) for i in te_w], dtype=object)
        gold_idx = np.array([cmap[g] for g in golds])
        for tag, mode in [("current_modes", best_cur), ("with_gbm", best_all)]:
            P = predict(mode)
            ok = int((P.argmax(axis=1) == gold_idx).sum())
            results[tag][0] += ok; results[tag][1] += len(te_w)
        per_head[f"{wf}:{qid}"] = {"val": {k: round(float(v), 3) for k, v in vacc.items()},
                                   "chosen_cur": best_cur, "chosen_all": best_all}
        print(f"{wf}:{qid} val={ {k: round(float(v),3) for k,v in vacc.items()} } cur={best_cur} all={best_all}")
for tag, (c, t) in results.items():
    print(tag, round(c / t, 4), f"({c}/{t})")
out = ROOT / "results/phase1server/td_gbm_eval.json"
out.write_text(json.dumps({"micro": {k: v[0]/v[1] for k, v in results.items()}, "per_head": per_head}, indent=2))
print("wrote", out)
