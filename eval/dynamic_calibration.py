"""Dynamic-mode calibration: fit per-logk-bucket temperatures for fused
prototype scores on training schemas (Banking subsets, CLINC train, 20NG),
validate ECE transfer on typed-decisions zero-shot (choice+score+noul-as-2class).
Accuracy is temperature-invariant per question; ECE is the metric.
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.datasets import fetch_20newsgroups

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch, sparse_dot
from td_features import load_td
from metrics import ece_top_label, nll

ref = ReferenceSketcher()
rng = np.random.default_rng(0)

def softmax(S, T=1.0):
    Z = np.asarray(S) / T; Z = Z - Z.max(axis=1, keepdims=True)
    e = np.exp(Z); return e / e.sum(axis=1, keepdims=True)

def fit_T(scores_list, labels_list):
    S = np.concatenate(scores_list); y = np.concatenate(labels_list)
    best_T, best = 1.0, np.inf
    for T in np.geomspace(0.02, 5, 200):
        v = nll(softmax(S, float(T)), y)
        if v < best: best, best_T = v, float(T)
    return best_T

# ---- build fit examples: each is (scores_fused_alpha, gold_idx, k) ----
labels77 = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
b_rows = [json.loads(l) for l in open(ROOT / "data/banking77_train.jsonl")]
Bx = [r["text"] for r in b_rows]; By = np.array([r["label"] for r in b_rows])
held_b = set(sorted(np.random.default_rng(0).choice(77, size=20, replace=False).tolist()))
known_b = [c for c in range(77) if c not in held_b]
desc77 = [labels77[c].replace("_", " ") for c in range(77)]

fit = {}  # bucket -> list of (scores, gold)
def add(bucket, scores, gold):
    fit.setdefault(bucket, ([], []))
    fit[bucket][0].append(scores); fit[bucket][1].append(gold)

def fused_scores(texts, opt_texts_list, alpha):
    E = ref.dense(texts)
    res = []
    for opts in opt_texts_list:
        O = ref.dense(opts)
        res.append(E @ O.T if False else None)
    return res

# Banking subsets k=2,4,10
sub = np.where(np.isin(By, known_b))[0]
rng.shuffle(sub); sub = sub[:3000]
Esub = ref.dense([Bx[i] for i in sub])
sp_sub = [sparse_sketch(Bx[i]) for i in sub]
Oall = ref.dense(desc77)
sp_all = [sparse_sketch(d) for d in desc77]
for k, bucket in [(2, "2"), (4, "3-5"), (10, "6-10")]:
    dense_all = Esub @ Oall.T
    sparse_all = np.array([[sparse_dot(s, o) for o in sp_all] for s in sp_sub])
    for row_i, gi in enumerate(sub):
        gold = int(By[gi])
        others = [c for c in known_b if c != gold]
        chosen = [gold] + [int(x) for x in rng.choice(others, size=k-1, replace=False)]
        rng.shuffle(chosen)
        gi_pos = chosen.index(gold)
        for alpha, tag in [(0.75, "a75")]:
            sc = alpha * dense_all[row_i, chosen] + (1-alpha) * sparse_all[row_i, chosen]
            add(bucket, sc, gi_pos)
    print("banking k", k, "done")

# CLINC train full-150 (bucket 21+), 3000 texts
clinc = json.load(open("/tmp/opencode/clinc_data_full.json"))
cl_labels = sorted(set(l for _, l in clinc["train"])); cmap = {l: i for i, l in enumerate(cl_labels)}
Cx = [t for t, _ in clinc["train"]]; Cy = np.array([cmap[l] for _, l in clinc["train"]])
csub = rng.choice(len(Cx), 3000, replace=False)
Ec = ref.dense([Cx[i] for i in csub]); Oc = ref.dense([l.replace("_", " ") for l in cl_labels])
sp_c = [sparse_sketch(Cx[i]) for i in csub]; sp_oc = [sparse_sketch(l.replace("_", " ")) for l in cl_labels]
dense_c = Ec @ Oc.T
sparse_c = np.array([[sparse_dot(s, o) for o in sp_oc] for s in sp_c])
for j, gi in enumerate(csub):
    add("21+", 0.75 * dense_c[j] + 0.25 * sparse_c[j], int(Cy[gi]))
print("clinc done")

temps = {}
for bucket, (scores_list, golds) in fit.items():
    S = np.array(scores_list); y = np.array(golds)
    T = fit_T([S], [y])
    temps[bucket] = T
    print(f"bucket {bucket}: n={len(y)} T={T:.3f} ECE@T1={ece_top_label(softmax(S), y):.4f} ECE@Tfit={ece_top_label(softmax(S, T), y):.4f} acc={float((S.argmax(axis=1)==y).mean()):.4f}")

def bucket_of(k):
    return "2" if k == 2 else "3-5" if k <= 5 else "6-10" if k <= 10 else "11-20" if k <= 20 else "21+"

# ---- validate on TD zero-shot ----
td = load_td("test")
def gold_label(g): return max(g["probabilities"], key=lambda k: g["probabilities"][k])
P_raw, P_cal, Y = [], [], []
correct = 0
for r in td:
    sd, ss = ref.sketch(r["flat"])
    for qid, q in r["questions_obj"].items():
        crit = q.get("criteria", {})
        if q["type"] == "noul":
            items = [("true", q["instructions"]), ("false", f"not {q['instructions']}")] if not crit else list(crit.items())
        elif isinstance(crit, dict) and crit:
            items = list(crit.items())
        elif isinstance(crit, list) and crit:
            items = [(str(i), c) for i, c in enumerate(crit)]
        else:
            items = [(k, k) for k in r["gold_obj"][qid]["probabilities"].keys()]
        od = ref.dense([f"{q['instructions']} {n} {d}" for n, d in items])
        dense_s = od @ sd
        sp_s = np.array([sparse_dot(ss, sparse_sketch(f"{q['instructions']} {n} {d}")) for n, d in items])
        fused = 0.75 * dense_s + 0.25 * sp_s
        names = [n for n, _ in items]
        gl = gold_label(r["gold_obj"][qid])
        if gl not in names: continue
        y = names.index(gl)
        correct += int(int(np.argmax(fused)) == y)
        P_raw.append(softmax(fused[None, :])[0])
        T = temps.get(bucket_of(len(names)), 1.0)
        P_cal.append(softmax(fused[None, :], T)[0] if False else softmax(np.array([fused]), T)[0])
        Y.append(y)
# ECE needs aligned class space per example varying k: compute per-example ECE manually (top-label, bins by conf pooled)
def ece_var(probs_list, ys):
    conf = np.array([p.max() for p in probs_list]); corr = np.array([int(np.argmax(p) == y) for p, y in zip(probs_list, ys)], dtype=float)
    order = np.argsort(conf); conf, corr = conf[order], corr[order]
    bins = np.array_split(np.arange(len(conf)), 15)
    return float(sum(len(b) / len(conf) * abs(corr[b].mean() - conf[b].mean()) for b in bins if len(b)))
print(f"TD zero-shot acc={correct/len(Y):.4f} ECE raw={ece_var(P_raw, Y):.4f} ECE calibrated={ece_var(P_cal, Y):.4f}")
out = ROOT / "results/phase1server/dynamic_calibration.json"
out.write_text(json.dumps({"temperatures": temps, "td_ece_raw": ece_var(P_raw, Y),
                           "td_ece_calibrated": ece_var(P_cal, Y), "td_acc": correct / len(Y)}, indent=2))
print("wrote", out, temps)
