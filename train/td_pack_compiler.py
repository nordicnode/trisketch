"""Compile typed-decisions multi-question packs (format multi-v1).

Per workflow pack: one head set per question, mode selected on a
within-train validation split (denseStruct / sparse / fused), temperature
+ conformal fitted on validation, heads refit on full train split.
Struct features: numeric/bool JSON paths, standardised, scale 2.0.
"""
import base64, json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch
from td_features import load_td, collect_numeric_paths, numeric_matrix
from metrics import accuracy, nll, conformal_quantile

train_rows = load_td("train")
workflows = sorted(set(r["workflow"] for r in train_rows))
ref = ReferenceSketcher()

def gold_label(g): return max(g["probabilities"], key=lambda k: g["probabilities"][k])
def items_of(q, g):
    crit = q.get("criteria", {})
    if isinstance(crit, dict) and crit: return list(crit.items())
    if isinstance(crit, list) and crit: return [(str(i), c) for i, c in enumerate(crit)]
    if q["type"] == "noul": return [("true", q["instructions"]), ("false", f"not {q['instructions']}")]
    return [(k, k) for k in g["probabilities"].keys()]

def dense_of(rows): return ref.dense([r["flat"] for r in rows])
def sparse_of(rows):
    rr, cc, vv = [], [], []
    for i, r in enumerate(rows):
        for b, v in sparse_sketch(r["flat"]).items():
            rr.append(i); cc.append(b); vv.append(v)
    return csr_matrix((vv, (rr, cc)), shape=(len(rows), 1 << 15))

Dall = dense_of(train_rows); Sall = sparse_of(train_rows)
rng = np.random.default_rng(0)
val_set = set()
for wf in workflows:
    idx = [i for i, r in enumerate(train_rows) if r["workflow"] == wf]
    rng.shuffle(idx); val_set.update(idx[:int(0.2 * len(idx))])

def expand_full(coef, intercept, present_idx, K):
    """Expand coef rows (for present encoded classes) to all K options;
    missing classes get zero row + intercept -30 (never predicted)."""
    if coef.shape[0] == K:
        return coef, intercept
    full = np.zeros((K, coef.shape[1]), dtype=np.float32)
    full_int = np.full(K, -30.0, dtype=np.float64)
    for r, c in enumerate(present_idx):
        full[c] = coef[r]
        full_int[c] = float(np.ravel(intercept)[r]) if len(np.ravel(intercept)) > r else 0.0
    return full, full_int

def expand_binary(coef, intercept, K):
    """sklearn binary LR has one coef row (logit for class 1); expand to
    [0-row, coef] so softmax over [0, logit] reproduces predict_proba."""
    if coef.shape[0] == 1 and K == 2:
        coef = np.vstack([np.zeros((1, coef.shape[1])), coef])
        intercept = np.array([0.0, float(np.ravel(intercept)[0])])
    return coef, intercept

def quantize(mat):
    scales = np.abs(mat).max(axis=1) / 127.0; scales[scales == 0] = 1.0
    q = np.round(mat / scales[:, None]).clip(-127, 127).astype(np.int8)
    return base64.b64encode(q.tobytes()).decode(), [float(x) for x in scales]

def softmax(S, T=1.0):
    Z = S / T; Z -= Z.max(axis=1, keepdims=True)
    e = np.exp(Z); return e / e.sum(axis=1, keepdims=True)
def fit_T(scores, y):
    best_T, best = 1.0, np.inf
    for T in np.geomspace(0.05, 20, 160):
        v = nll(softmax(scores, float(T)), y)
        if v < best: best, best_T = v, float(T)
    return best_T
def zlog(P):
    L = np.log(np.clip(P, 1e-9, 1))
    return (L - L.mean(axis=1, keepdims=True)) / (L.std(axis=1, keepdims=True) + 1e-9)

summary = {}
for wf in workflows:
    full_w = [i for i, r in enumerate(train_rows) if r["workflow"] == wf]
    sub_w = [i for i in full_w if i not in val_set]
    val_w = [i for i in full_w if i in val_set]
    paths = collect_numeric_paths([train_rows[i]["state_obj"] for i in full_w])
    keys = sorted(paths.keys())
    Mfull, _ = numeric_matrix([train_rows[i]["state_obj"] for i in full_w], paths)
    pos = {g: j for j, g in enumerate(full_w)}
    struct_paths = [[p for p in k] for k in keys]
    questions = {}
    for qid, q0 in train_rows[full_w[0]]["questions_obj"].items():
        items = items_of(q0, train_rows[full_w[0]]["gold_obj"][qid])
        opt_names = [n for n, _ in items]
        def labels(idxs):
            out, keep = [], []
            for i in idxs:
                gl = gold_label(train_rows[i]["gold_obj"][qid])
                if gl in opt_names:
                    out.append(opt_names.index(gl)); keep.append(i)
            return keep, np.array(out)
        sub_k, y_sub = labels(sub_w)
        val_k, y_val = labels(val_w)
        full_k, y_full = labels(full_w)
        # struct stats subtrain (selection) and full (final)
        def stdz_for(idxs, fit_idxs):
            Mfit = np.stack([Mfull[pos[i]] for i in fit_idxs])
            mu = np.nanmean(Mfit, axis=0); sd = np.nanstd(Mfit, axis=0); sd[sd == 0] = 1
            M = np.stack([Mfull[pos[i]] for i in idxs])
            return np.nan_to_num((M - mu) / sd) * 2.0, mu, sd
        Xs_sub, mu_s, sd_s = stdz_for(sub_k, sub_k)
        Xs_val, _, _ = stdz_for(val_k, sub_k)
        Xd_sub = np.hstack([Dall[sub_k], Xs_sub]); Xd_val = np.hstack([Dall[val_k], Xs_val])
        cands = {}
        hd = LogisticRegression(max_iter=1000, C=4).fit(Xd_sub, y_sub)
        cands["denseStruct"] = np.log(np.clip(hd.predict_proba(Xd_val), 1e-9, 1))
        hs = LogisticRegression(max_iter=1000, C=4).fit(Sall[sub_k], y_sub)
        cands["sparse"] = np.log(np.clip(hs.predict_proba(Sall[val_k]), 1e-9, 1))
        cands["fused"] = 0.5 * zlog(hd.predict_proba(Xd_val)) + 0.5 * zlog(hs.predict_proba(Sall[val_k]))
        present = sorted(set(y_sub.tolist()))
        vmask = np.isin(y_val, present)
        yv = np.searchsorted(np.array(present), y_val[vmask])
        best_mode, best_acc = None, -1
        for mode, sc in cands.items():
            a = accuracy(yv, sc[vmask].argmax(axis=1))
            if a > best_acc: best_acc, best_mode = a, mode
        T = fit_T(cands[best_mode][vmask], yv)
        P_val = softmax(cands[best_mode][vmask], T)
        qhat = conformal_quantile(P_val, yv, 0.10)
        # refit full
        Xs_full, mu_f, sd_f = stdz_for(full_k, full_k)
        Xd_full = np.hstack([Dall[full_k], Xs_full])
        entry = {
            "type": q0["type"], "options": opt_names,
            "instruction": q0.get("instructions", ""),
            "mode": best_mode, "temperature": T, "conformal_qhat_10": float(qhat),
            "val_acc": float(best_acc),
            "struct": {"paths": struct_paths, "mu": [float(x) for x in mu_f],
                       "sd": [float(x) for x in sd_f], "scale": 2.0},
        }
        if best_mode in ("denseStruct", "fused"):
            mdl = LogisticRegression(max_iter=1000, C=4).fit(Xd_full, y_full)
            coef_e, int_e = expand_binary(mdl.coef_.astype(np.float32), mdl.intercept_, len(opt_names))
            coef_e, int_e = expand_full(coef_e, int_e, list(mdl.classes_.astype(int)) if coef_e.shape[0] != 1 else [0, 1], len(opt_names)) if coef_e.shape[0] != len(opt_names) else (coef_e, int_e)
            b64, scales = quantize(coef_e)
            entry["dense_coef_int8_b64"] = b64; entry["dense_coef_scales"] = scales
            entry["dense_intercept"] = [float(x) for x in int_e]
            entry["dense_dim"] = int(coef_e.shape[1])
        if best_mode in ("sparse", "fused"):
            mdl = LogisticRegression(max_iter=1000, C=4).fit(Sall[full_k], y_full)
            coef_e, int_e = expand_binary(mdl.coef_.astype(np.float32), mdl.intercept_, len(opt_names))
            coef_e, int_e = expand_full(coef_e, int_e, list(mdl.classes_.astype(int)) if coef_e.shape[0] != 1 else [0, 1], len(opt_names)) if coef_e.shape[0] != len(opt_names) else (coef_e, int_e)
            b64, scales = quantize(coef_e)
            entry["sparse_coef_int8_b64"] = b64; entry["sparse_coef_scales"] = scales
            entry["sparse_intercept"] = [float(x) for x in int_e]
            entry["sparse_dim"] = int(coef_e.shape[1])
        questions[qid] = entry
        summary[f"{wf}:{qid}"] = {"mode": best_mode, "val_acc": float(best_acc), "T": T}
        print(f"{wf}:{qid} mode={best_mode} val={best_acc:.3f} T={T:.3f}")
    pack = {"format": "multi-v1", "pack_id": f"td-{wf}-pack-v1", "domain_id": wf,
            "questions": questions,
            "meta": {"source": "LocalLLaMA/typed-decisions train split (Laya benchmark mirror)",
                     "protocol": "heads refit full train; mode/temp/conformal from within-train val"}}
    out = ROOT / f"data/packs/td-{wf}.pack.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pack))
    print(f"wrote {out} ({out.stat().st_size/1e6:.2f} MB)")

res = ROOT / "results/phase1server/td_pack_build.json"
res.write_text(json.dumps(summary, indent=2))
print("wrote", res)
