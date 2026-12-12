"""Typed-decisions evaluation: zero-shot dynamic vs specialist pack heads.

Protocol: within-train 80/20 split (by state, stratified workflow) chooses
per-head config (dense / sparse / fused, structured on/off) and temperature;
chosen config refit on full train; reported once on official test.
Primary metric: argmax-of-gold-probabilities accuracy (Metatext method),
micro over 2,000 decisions + macro over 20 workflow-question heads.
Also reports vs gold.label.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, hstack as sp_hstack
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch, sparse_dot
from td_features import load_td, collect_numeric_paths, numeric_matrix
from metrics import accuracy, ece_top_label

train_rows = load_td("train"); test_rows = load_td("test")
workflows = sorted(set(r["workflow"] for r in train_rows))
print("workflows", workflows, "train", len(train_rows), "test", len(test_rows))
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

# structured numeric features per workflow (paths from train)
struct_tr, struct_te = {}, {}
for wf in workflows:
    tr_idx = [i for i, r in enumerate(train_rows) if r["workflow"] == wf]
    te_idx = [i for i, r in enumerate(test_rows) if r["workflow"] == wf]
    paths = collect_numeric_paths([train_rows[i]["state_obj"] for i in tr_idx])
    Mtr, keys = numeric_matrix([train_rows[i]["state_obj"] for i in tr_idx], paths)
    Mte, _ = numeric_matrix([test_rows[i]["state_obj"] for i in te_idx], paths)
    struct_tr[wf] = (tr_idx, Mtr, keys); struct_te[wf] = (te_idx, Mte)

def gold_label(g):
    return max(g["probabilities"], key=lambda k: g["probabilities"][k])

# ---------- zero-shot dynamic ----------
def zs_scores(row, qid, q):
    sd, ss = ref.sketch(row["flat"])
    crit = q.get("criteria", {})
    if q["type"] == "noul":
        opts = [(instr_t := q["instructions"], ""), (f"not {instr_t}", "")]
        # server-style: proposition vs negated proposition
        od = ref.dense([o[0] + " " + o[1] for o in opts])
        dense_s = od @ sd
        sp_s = np.array([sparse_dot(ss, sparse_sketch(o[0] + " " + o[1])) for o in opts])
        return 0.75 * dense_s + 0.25 * sp_s, ["true", "false"]
    if isinstance(crit, dict):
        items = list(crit.items())
    else:
        items = [(str(i), c) for i, c in enumerate(crit)]
    od = ref.dense([f"{q['instructions']} {n} {d}" for n, d in items])
    dense_s = od @ sd
    sp_s = np.array([sparse_dot(ss, sparse_sketch(f"{q['instructions']} {n} {d}")) for n, d in items])
    return 0.75 * dense_s + 0.25 * sp_s, [n for n, _ in items]

zs_correct = zs_correct_goldlabel = zs_total = 0
zs_perhead = {}
for r in test_rows:
    for qid, q in r["questions_obj"].items():
        scores, keys = zs_scores(r, qid, q)
        pred = keys[int(np.argmax(scores))]
        g = r["gold_obj"][qid]
        zs_correct += int(pred == gold_label(g))
        zs_correct_goldlabel += int(pred == g["label"])
        zs_total += 1
        h = (r["workflow"], qid)
        zs_perhead.setdefault(h, []).append(int(pred == gold_label(g)))
print(f"ZERO-SHOT dynamic: micro(argmax gold)={zs_correct/zs_total:.4f} micro(gold.label)={zs_correct_goldlabel/zs_total:.4f} "
      f"macro={np.mean([np.mean(v) for v in zs_perhead.values()]):.4f}")

# ---------- specialist heads ----------
rng = np.random.default_rng(0)
def split_idx(rows):
    val = []
    for wf in workflows:
        idx = [i for i, r in enumerate(rows) if r["workflow"] == wf]
        rng.shuffle(idx)
        val.extend(idx[:int(0.2 * len(idx))])
    val = set(val)
    return [i for i in range(len(rows)) if i not in val], sorted(val)
sub_idx, val_idx = split_idx(train_rows)
sub_set = set(sub_idx)

def head_X(rows_idx, D, S, wf, use_struct, struct_stats=None):
    Xd = D[rows_idx]
    if use_struct:
        tr_idx, Mtr, keys = struct_tr[wf]
        pos = {g: i for i, g in enumerate(tr_idx)}
        M = np.stack([Mtr[pos[i]] if i in pos else np.full(Mtr.shape[1], np.nan) for i in rows_idx]) \
            if struct_stats is None else None
        return Xd, M, keys
    return Xd, None, None

def fit_head(Xd, Xs, y, classes):
    hd = LogisticRegression(max_iter=1000, C=4).fit(Xd, y)
    hs = LogisticRegression(max_iter=1000, C=4).fit(Xs, y)
    return hd, hs

def head_probs(hd, hs, Xd, Xs, w_dense):
    pd_ = hd.predict_proba(Xd); ps_ = hs.predict_proba(Xs)
    # align classes (both trained on same y subset; classes_ should match if all present)
    if w_dense >= 1.0: return pd_
    if w_dense <= 0.0: return ps_
    def z(P): 
        L = np.log(np.clip(P, 1e-9, 1)); return (L - L.mean(axis=1, keepdims=True)) / (L.std(axis=1, keepdims=True) + 1e-9)
    Z = w_dense * z(pd_) + (1 - w_dense) * z(ps_)
    e = np.exp(Z - Z.max(axis=1, keepdims=True)); return e / e.sum(axis=1, keepdims=True)

results = {"zero_shot_micro": zs_correct / zs_total}
per_head_test = {}
all_correct, all_correct_gl, total = 0, 0, 0
head_reports = {}

for wf in workflows:
    tr_w = [i for i in sub_idx if train_rows[i]["workflow"] == wf]
    va_w = [i for i in val_idx if train_rows[i]["workflow"] == wf]
    te_w = [i for i, r in enumerate(test_rows) if r["workflow"] == wf]
    # structured matrices standardised on subtrain
    _, Mtr_all, keys = struct_tr[wf]
    pos_in_wf = {g: i for i, g in enumerate(struct_tr[wf][0])}
    def struct_feats(idxs, rows_list, is_train):
        src = struct_tr if is_train else struct_te
        lst, Mall, _ = src[wf]
        return Mall[[lst.index(i) for i in idxs]] if False else np.stack([Mall[lst.index(i)] for i in idxs])
    # simpler: build via mapping from global train idx
    def get_struct(idxs, source_rows, source_struct):
        lst, Mall = source_struct[wf][0], source_struct[wf][1]
        m = {g: j for j, g in enumerate(lst)}
        return np.stack([Mall[m[i]] for i in idxs])
    M_sub = get_struct(tr_w, train_rows, struct_tr)
    mu = np.nanmean(M_sub, axis=0); sd = np.nanstd(M_sub, axis=0); sd[sd == 0] = 1.0
    def stdz(M):
        X = (M - mu) / sd
        return np.nan_to_num(X) * 2.0
    qids = list(train_rows[tr_w[0]]["questions_obj"].keys())
    for qid in qids:
        q0 = train_rows[tr_w[0]]["questions_obj"][qid]
        qtype = q0["type"]
        def labels_of(idxs, rows):
            out = []
            for i in idxs:
                g = rows[i]["gold_obj"][qid]
                out.append(gold_label(g))
            return out
        y_sub_raw = labels_of(tr_w, train_rows)
        classes = sorted(set(y_sub_raw))
        cmap = {c: j for j, c in enumerate(classes)}
        y_sub = np.array([cmap[v] for v in y_sub_raw])
        y_val = np.array([cmap.get(v, -1) for v in labels_of(va_w, train_rows)])
        valid = y_val >= 0
        # config selection on val: (feat set, w_dense)
        best = None
        for use_struct in (False, True):
            Xd_sub = Dtr[tr_w]
            if use_struct:
                Xd_sub = np.hstack([Xd_sub, stdz(M_sub)])
            # dense head with/without struct handled by feature matrix swap; sparse head separate if fused
            for w_dense in (1.0, 0.5, 0.0):
                if use_struct and w_dense == 0.0: continue
                hd = LogisticRegression(max_iter=1000, C=4).fit(Xd_sub, y_sub)
                if w_dense < 1.0:
                    hs = LogisticRegression(max_iter=1000, C=4).fit(Str[tr_w], y_sub)
                Xd_val = Dtr[va_w]
                if use_struct:
                    Xd_val = np.hstack([Xd_val, stdz(get_struct(va_w, train_rows, struct_tr))])
                P = head_probs(hd, hs if w_dense < 1.0 else None, Xd_val, Str[va_w], w_dense) if w_dense < 1.0 else hd.predict_proba(Xd_val)
                acc = accuracy(y_val[valid], P[valid].argmax(axis=1))
                if best is None or acc > best[0]: best = (acc, use_struct, w_dense)
        _, use_struct, w_dense = best
        # refit on full train workflow rows
        full_w = [i for i, r in enumerate(train_rows) if r["workflow"] == wf]
        y_full_raw = labels_of(full_w, train_rows)
        classes_f = sorted(set(y_full_raw)); cmap_f = {c: j for j, c in enumerate(classes_f)}
        y_full = np.array([cmap_f[v] for v in y_full_raw])
        # struct stats refit on full
        pos_all = {g: i for i, g in enumerate(struct_tr[wf][0])}
        M_full = np.stack([struct_tr[wf][1][pos_all[i]] for i in full_w])
        mu_f = np.nanmean(M_full, axis=0); sd_f = np.nanstd(M_full, axis=0); sd_f[sd_f == 0] = 1.0
        def stdz_f(M): return np.nan_to_num((M - mu_f) / sd_f) * 2.0
        Xd_full = Dtr[full_w]
        if use_struct: Xd_full = np.hstack([Xd_full, stdz_f(M_full)])
        hd = LogisticRegression(max_iter=1000, C=4).fit(Xd_full, y_full)
        hs = LogisticRegression(max_iter=1000, C=4).fit(Str[full_w], y_full) if w_dense < 1.0 else None
        Xd_te = Dte[te_w]
        te_pos = {g: i for i, g in enumerate(struct_te[wf][0])}
        if use_struct:
            M_te = np.stack([struct_te[wf][1][te_pos[i]] for i in te_w])
            Xd_te = np.hstack([Xd_te, stdz_f(M_te)])
        P_te = head_probs(hd, hs, Xd_te, Ste[te_w], w_dense) if w_dense < 1.0 else hd.predict_proba(Xd_te)
        # map predicted class idx -> label string
        pred_lab = [classes_f[j] for j in P_te.argmax(axis=1)]
        golds = [gold_label(test_rows[i]["gold_obj"][qid]) for i in te_w]
        golds_gl = [test_rows[i]["gold_obj"][qid]["label"] for i in te_w]
        ah = accuracy(np.array(golds, dtype=object), np.array(pred_lab, dtype=object))
        ah_gl = accuracy(np.array(golds_gl, dtype=object), np.array(pred_lab, dtype=object))
        per_head_test[f"{wf}:{qid}"] = {"acc_argmax": ah, "acc_goldlabel": ah_gl,
                                        "struct": use_struct, "w_dense": w_dense, "type": qtype}
        all_correct += int((np.array(pred_lab, dtype=object) == np.array(golds, dtype=object)).sum())
        all_correct_gl += int((np.array(pred_lab, dtype=object) == np.array(golds_gl, dtype=object)).sum())
        total += len(te_w)
        print(f"{wf}:{qid} ({qtype}) struct={use_struct} w_dense={w_dense} val={best[0]:.3f} test={ah:.3f}")

results["specialist_micro_argmax"] = all_correct / total
results["specialist_micro_goldlabel"] = all_correct_gl / total
results["specialist_macro_argmax"] = float(np.mean([v["acc_argmax"] for v in per_head_test.values()]))
results["per_head"] = per_head_test
print("\nRESULTS", json.dumps({k: v for k, v in results.items() if k != "per_head"}, indent=2))
out = ROOT / "results/phase1server/typed_decisions_eval.json"
out.write_text(json.dumps(results, indent=2))
print("wrote", out)
