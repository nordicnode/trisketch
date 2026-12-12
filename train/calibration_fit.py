"""Calibration v2: retrain pack on pack-train split (80% of Banking77 train),
fit temperature + conformal quantiles on calibration split (20%), report
ECE/Brier/selective stats on calib and official test. Writes pack v2 JSON
with calibration block consumed by the Rust server.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch
from pack_compiler import compile_pack
from pack_scorer import PackScorer
from metrics import accuracy, ece_top_label, brier_multiclass, nll, conformal_quantile, conformal_sets, selective_curve

labels = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
def load(split):
    rows = [json.loads(l) for l in open(ROOT / f"data/banking77_{split}.jsonl")]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])
Xtr, ytr = load("train"); Xte, yte = load("test")

rng = np.random.default_rng(0)
cal_idx = []
for c in range(77):
    idx = np.where(ytr == c)[0]
    rng.shuffle(idx)
    cal_idx.extend(idx[:max(1, int(0.2 * len(idx)))].tolist())
cal_idx = np.array(sorted(cal_idx))
pack_idx = np.array([i for i in range(len(ytr)) if i not in set(cal_idx.tolist())])
X_pack = [Xtr[i] for i in pack_idx]; y_pack = ytr[pack_idx]
X_cal = [Xtr[i] for i in cal_idx]; y_cal = ytr[cal_idx]
print(f"pack-train={len(X_pack)} calib={len(X_cal)} test={len(Xte)}")

ref = ReferenceSketcher()
options = [(lab, lab.replace("_", " ")) for lab in labels]
pack = compile_pack("banking77-pack-v3", "banking77", "Which banking intent does this express?",
                    options, X_pack, y_pack, ref, exemplars_per_option=10, sparse_head_top=1024,
                    sparse_head_full=True, sparse_expansion=1.0)
scorer = PackScorer(pack)

def get_scores(texts):
    E = ref.dense(texts)
    sp = [sparse_sketch(t) for t in texts]
    return scorer.score(E, sp, "head_fused")

def softmax(S, T=1.0):
    Z = S / T
    Z = Z - Z.max(axis=1, keepdims=True)
    e = np.exp(Z)
    return e / e.sum(axis=1, keepdims=True)

S_cal = get_scores(X_cal); S_te = get_scores(Xte)
# temperature by NLL grid + refine
best_T, best_nll = 1.0, np.inf
for T in np.concatenate([np.geomspace(0.05, 20, 200)]):
    v = nll(softmax(S_cal, T), y_cal)
    if v < best_nll: best_nll, best_T = v, float(T)
print(f"fitted T={best_T:.3f}")

report = {"temperature": best_T, "n_calib": int(len(y_cal))}
for name, S, y in [("calib", S_cal, y_cal), ("test", S_te, yte)]:
    for tag, T in [("T1", 1.0), ("Tfit", best_T)]:
        P = softmax(S, T)
        report[f"{name}_{tag}"] = {
            "acc": accuracy(y, P.argmax(axis=1)),
            "ece": ece_top_label(P, y),
            "brier": brier_multiclass(P, y),
            "nll": nll(P, y),
        }
    print(name, report[f"{name}_T1"], report[f"{name}_Tfit"])

P_cal = softmax(S_cal, best_T)
conf = {}
for alpha in (0.05, 0.10):
    q = conformal_quantile(P_cal, y_cal, alpha)
    conf[str(alpha)] = q
    for name, S, y in [("calib", P_cal, y_cal), ("test", softmax(S_te, best_T), yte)]:
        sets = conformal_sets(S, q)
        cov = float(np.mean([y[i] in sets[i] for i in range(len(y))]))
        sz = float(np.mean([len(s) for s in sets]))
        report[f"conformal_{name}_alpha{alpha}"] = {"qhat": q, "coverage": cov, "mean_set_size": sz}
        print(f"alpha={alpha} {name}: qhat={q:.3f} cov={cov:.3f} mean_size={sz:.2f}")

report["selective_test"] = selective_curve(softmax(S_te, best_T), yte, [0.5, 0.7, 0.85, 0.95])
print("selective(test):", report["selective_test"])

pack["calibration"] = {
    "mode": "head_fused", "temperature": best_T,
    "conformal_qhat": conf, "fitted_on": "banking77 calib 20% split (seed 0)",
    "ece_before": report["calib_T1"]["ece"], "ece_after": report["calib_Tfit"]["ece"],
}
out = ROOT / "data/packs/banking77.pack.json"
out.write_text(json.dumps(pack))
print(f"pack v2 written {out} ({out.stat().st_size/1e6:.1f} MB)")
res = ROOT / "results/phase1server/calibration_v2.json"
res.write_text(json.dumps(report, indent=2))
print("wrote", res)
