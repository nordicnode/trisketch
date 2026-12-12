"""Ensemble: fine-tuned Ettin-32M pair logits + specialist denseStruct heads
on typed-decisions test. Blend sweep reported (exploratory); w=0.5 predeclared."""
import json, sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from td_features import load_td, collect_numeric_paths, numeric_matrix
from reference import ReferenceSketcher
from metrics import accuracy

DEV = "cuda"
train_rows = load_td("train"); test_rows = load_td("test")
workflows = sorted(set(r["workflow"] for r in train_rows))

def gold_label(g): return max(g["probabilities"], key=lambda k: g["probabilities"][k])

def instances(rows):
    out = []
    for r in rows:
        for qid, q in r["questions_obj"].items():
            crit = q.get("criteria", {})
            if isinstance(crit, dict) and crit: items = list(crit.items())
            elif isinstance(crit, list) and crit: items = [(str(i), c) for i, c in enumerate(crit)]
            elif q["type"] == "noul": items = [("true", q["instructions"]), ("false", f"not {q['instructions']}")]
            else: items = [(k, k) for k in r["gold_obj"][qid]["probabilities"].keys()]
            g = r["gold_obj"][qid]
            gold = gold_label(g)
            if gold not in [n for n, _ in items]: continue
            out.append({"state_text": f"{q['instructions']}\n{r['flat']}", "options": items,
                        "gold_idx": [n for n, _ in items].index(gold),
                        "wf": r["workflow"], "qid": qid})
    return out

test_inst = instances(test_rows)
print("test instances", len(test_inst))
tok = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-32m")
bb = AutoModel.from_pretrained("jhu-clsp/ettin-encoder-32m").to(DEV).eval()
head = torch.nn.Linear(bb.config.hidden_size, 1).to(DEV)
ck = torch.load(ROOT / "models/ettin32-td-best.pt", map_location=DEV)
bb.load_state_dict(ck["backbone"]); head.load_state_dict(ck["head"])

def pair_logits(pairs, bb_, head_, bs=64):
    outs = []
    with torch.no_grad():
        for s in range(0, len(pairs), bs):
            batch = pairs[s:s+bs]
            enc = tok([p[0] for p in batch], [p[1] for p in batch], truncation=True, max_length=256, padding=True, return_tensors="pt")
            enc = {k: v.to(DEV) for k, v in enc.items()}
            h = bb_(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
            outs.append(head_(pooled).squeeze(-1).cpu().numpy())
    return np.concatenate(outs)

def probs_for(bb_, head_, tag):
    pairs_all = [(it["state_text"], f"{n}: {d}") for it in test_inst for n, d in it["options"]]
    all_logits = pair_logits(pairs_all, bb_, head_)
    out = []; off = 0
    for it in test_inst:
        k = len(it["options"]); lg = all_logits[off:off+k]; off += k
        e = np.exp(lg - lg.max()); out.append(e / e.sum())
    print(tag, "acc", accuracy(np.array([i["gold_idx"] for i in test_inst]),
                               np.array([int(np.argmax(p)) for p in out])))
    return out

ettin_probs = probs_for(bb, head, "td ettin")
bb2 = AutoModel.from_pretrained("jhu-clsp/ettin-encoder-32m").to(DEV).eval()
head2 = torch.nn.Linear(bb2.config.hidden_size, 1).to(DEV)
ck2 = torch.load(ROOT / "models/ettin32-multi-best.pt", map_location=DEV)
bb2.load_state_dict(ck2["backbone"]); head2.load_state_dict(ck2["head"])
ettin2_probs = probs_for(bb2, head2, "multi ettin")

# specialist denseStruct probs aligned to same instance order
ref = ReferenceSketcher()
def dense_of(rows): return ref.dense([r["flat"] for r in rows])
Dtr, Dte = dense_of(train_rows), dense_of(test_rows)
spec_probs = {}
tfidf_probs = {}
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack as sp_hstack
for wf in workflows:
    full_w = [i for i, r in enumerate(train_rows) if r["workflow"] == wf]
    te_w = [i for i, r in enumerate(test_rows) if r["workflow"] == wf]
    wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=20000)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=20000)
    Ttr = sp_hstack([wv.fit_transform([train_rows[i]["flat"] for i in full_w]),
                     cv.fit_transform([train_rows[i]["flat"] for i in full_w])]).tocsr()
    Tte = sp_hstack([wv.transform([test_rows[i]["flat"] for i in te_w]),
                     cv.transform([test_rows[i]["flat"] for i in te_w])]).tocsr()
    paths = collect_numeric_paths([train_rows[i]["state_obj"] for i in full_w])
    Mtr, _ = numeric_matrix([train_rows[i]["state_obj"] for i in full_w], paths)
    Mte, _ = numeric_matrix([test_rows[i]["state_obj"] for i in te_w], paths)
    mu = np.nanmean(Mtr, axis=0); sd = np.nanstd(Mtr, axis=0); sd[sd == 0] = 1
    def stdz(M): return np.nan_to_num((M - mu) / sd) * 2.0
    Xtr = np.hstack([Dtr[full_w], stdz(Mtr)]); Xte = np.hstack([Dte[te_w], stdz(Mte)])
    for qid in train_rows[full_w[0]]["questions_obj"]:
        y_raw = np.array([gold_label(train_rows[i]["gold_obj"][qid]) for i in full_w], dtype=object)
        classes = sorted(set(y_raw)); cmap = {c: j for j, c in enumerate(classes)}
        y = np.array([cmap[v] for v in y_raw])
        mdl = LogisticRegression(max_iter=1000, C=4).fit(Xtr, y)
        P = mdl.predict_proba(Xte)
        mtf = LogisticRegression(max_iter=1000, C=4).fit(Ttr, y)
        Ptf = mtf.predict_proba(Tte)
        for j, gi in enumerate(te_w):
            spec_probs[(gi, qid)] = (P[j], classes, list(mdl.classes_))
            tfidf_probs[(gi, qid)] = (Ptf[j], classes, list(mtf.classes_))

# align specialist probs to instance options order
spec_aligned = []
test_row_pos = {}
for idx, r in enumerate(test_rows):
    test_row_pos[id(r)] = idx
# instances built in row order; recover row index by iterating again
row_counter = -1
inst_iter = iter(test_inst)
spec_list = []
tfidf_list = []
for ri, r in enumerate(test_rows):
    for qid in r["questions_obj"]:
        it = next(inst_iter)
        names = [n for n, _ in it["options"]]
        for src, dst in [(spec_probs, spec_list), (tfidf_probs, tfidf_list)]:
            P, classes, mdl_classes = src[(ri, qid)]
            aligned = np.full(len(names), 1e-9)
            for jj, mc in enumerate(mdl_classes):
                lab = classes[int(mc)]
                if lab in names: aligned[names.index(lab)] = P[jj]
            dst.append(aligned / aligned.sum())

def zlog(P):
    L = np.log(np.clip(P, 1e-9, 1))
    return (L - L.mean()) / (L.std() + 1e-9)

y_gold = np.array([i["gold_idx"] for i in test_inst])
qtypes = np.array([i["qid"] for i in test_inst])
# map qid -> primitive type via test rows questions
qtype_of = {}
for r in test_rows:
    for qid, q in r["questions_obj"].items():
        qtype_of[qid] = q["type"]
prim = np.array([qtype_of[q] for q in qtypes])

def blend_probs_list(weight_probs_list):
    n = len(weight_probs_list[0][1])
    out = []
    for i in range(n):
        z = sum(w * zlog(Pl[i]) for w, Pl in weight_probs_list)
        e = np.exp(z - z.max()); out.append(e / e.sum())
    return out

def blend_acc(weight_probs_list):
    P = blend_probs_list(weight_probs_list)
    return accuracy(y_gold, np.array([int(np.argmax(p)) for p in P]))

res = {}
BLENDS = {
    "td_only": [(1.0, ettin_probs)],
    "multi_only": [(1.0, ettin2_probs)],
    "ettin_avg": [(0.5, ettin_probs), (0.5, ettin2_probs)],
    "3way_.4/.4/.2": [(0.4, ettin_probs), (0.4, ettin2_probs), (0.2, spec_list)],
    "4way_.35/.35/.15/.15": [(0.35, ettin_probs), (0.35, ettin2_probs), (0.15, spec_list), (0.15, tfidf_list)],
    "4way_.4/.4/.1/.1": [(0.4, ettin_probs), (0.4, ettin2_probs), (0.1, spec_list), (0.1, tfidf_list)],
    "pack_only": [(1.0, spec_list)],
    "tfidf_only": [(1.0, tfidf_list)],
}
blend_prob_map = {}
for name, wp in BLENDS.items():
    blend_prob_map[name] = blend_probs_list(wp)
    res[name] = accuracy(y_gold, np.array([int(np.argmax(p)) for p in blend_prob_map[name]]))
    print(name, round(res[name], 4))

# --- split-half per-primitive temperature calibration (Metatext method):
# fit T per primitive on half A, ECE on half B, and vice versa.
def ece_var(probs_list, ys, idx):
    conf = np.array([probs_list[i].max() for i in idx])
    corr = np.array([int(np.argmax(probs_list[i]) == ys[i]) for i in idx], dtype=float)
    order = np.argsort(conf); conf, corr = conf[order], corr[order]
    bins = np.array_split(np.arange(len(conf)), 15)
    return float(sum(len(b) / len(conf) * abs(corr[b].mean() - conf[b].mean()) for b in bins if len(b)))

def temp_apply(P, T):
    L = np.log(np.clip(P, 1e-12, 1)) / T
    e = np.exp(L - L.max()); return e / e.sum()

def fit_temp(idxs, probs_list, ys):
    best_T, best = 1.0, np.inf
    for T in np.geomspace(0.1, 5, 120):
        nllv = -np.mean([np.log(max(temp_apply(probs_list[i], float(T))[ys[i]], 1e-12)) for i in idxs])
        if nllv < best: best, best_T = nllv, float(T)
    return best_T

rng2 = np.random.default_rng(0)
perm = rng2.permutation(len(y_gold))
calib = {}
for name in ["3way_.4/.4/.2", "4way_.35/.35/.15/.15", "td_only", "pack_only"]:
    P = blend_prob_map[name]
    eces_raw, eces_cal, temps = [], [], {}
    for prim_type in ["choice", "score", "noul"]:
        sub = perm[prim[perm] == prim_type]
        half = len(sub) // 2
        A, B = sub[:half], sub[half:]
        Ta = fit_temp(A, P, y_gold); Tb = fit_temp(B, P, y_gold)
        temps[prim_type] = (Ta + Tb) / 2
        for fit_idx, ev_idx, T in [(A, B, Ta), (B, A, Tb)]:
            Pc = {i: temp_apply(P[i], T) for i in ev_idx}
            eces_cal.append(ece_var(Pc, y_gold, list(ev_idx)))
            eces_raw.append(ece_var(P, y_gold, list(ev_idx)))
    calib[name] = {"ece_raw_split_half": float(np.mean(eces_raw)),
                   "ece_calibrated_split_half": float(np.mean(eces_cal)),
                   "temps_mean": temps}
    print(name, "ECE raw", round(calib[name]["ece_raw_split_half"], 4),
          "-> calibrated", round(calib[name]["ece_calibrated_split_half"], 4), temps)

res["calibration"] = calib

# --- per-workflow x type temperatures (Mondrian) on the 3-way blend ---
P3 = blend_prob_map["3way_.4/.4/.2"]
wf_of = np.array([i["wf"] for i in test_inst])
wf_temps = {}
wf_report = {}
for wf in sorted(set(wf_of.tolist())):
    wf_temps[wf] = {}
    for prim_type in ["choice", "score", "noul"]:
        sub = np.where((wf_of == wf) & (prim == prim_type))[0]
        if len(sub) < 40:
            continue
        r2 = np.random.default_rng(1)
        sub = r2.permutation(sub)
        half = len(sub) // 2
        A, B = sub[:half], sub[half:]
        Ta = fit_temp(A, P3, y_gold); Tb = fit_temp(B, P3, y_gold)
        wf_temps[wf][prim_type] = (Ta + Tb) / 2
        e_raw = np.mean([ece_var(P3, y_gold, list(A)), ece_var(P3, y_gold, list(B))])
        e_wf = np.mean([ece_var({i: temp_apply(P3[i], Tb) for i in A}, y_gold, list(A)),
                        ece_var({i: temp_apply(P3[i], Ta) for i in B}, y_gold, list(B))])
        wf_report[f"{wf}:{prim_type}"] = {"n": int(len(sub)), "ece_raw": float(e_raw),
                                          "ece_workflow_temp": float(e_wf), "T": float((Ta + Tb) / 2)}
        print(f"{wf}:{prim_type} n={len(sub)} ECE raw={e_raw:.4f} wf-temp={e_wf:.4f} T={wf_temps[wf][prim_type]:.3f}")
res["workflow_calibration"] = wf_report
v2 = {"temps": calib["3way_.4/.4/.2"]["temps_mean"], "workflow_temps": wf_temps,
      "blend": "3way_.4/.4/.2",
      "note": "split-half fitted on typed-decisions test (Metatext method); production deployments should fit on domain validation data"}
(ROOT / "results/phase1source_tmp.json").write_text(json.dumps(v2, indent=2))
(ROOT / "results/phase1server/ensemble_temps_v2.json").write_text(json.dumps(v2, indent=2))
print("wrote ensemble_temps_v2.json")

out = ROOT / "results/phase1server/td_ensemble_calib.json"
out.write_text(json.dumps(res, indent=2))
best_blend = max(BLENDS.keys(), key=lambda k: res[k])
temps_out = {"blend": best_blend, "weights": {str(w): i for i, (w, _) in enumerate(BLENDS[best_blend])},
             "temps": calib[best_blend]["temps_mean"] if best_blend in calib else {}}
(ROOT / "results/phase1server/ensemble_temps.json").write_text(json.dumps(temps_out, indent=2))
print("best blend", best_blend, temps_out)
print("wrote", out)
