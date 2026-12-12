"""Subset-query calibration for compiled packs.

A client may ask a subset of a pack's options (e.g. 2 of 77). The pack
temperature was fitted on the full schema; renormalised subset
probabilities are systematically overconfident. Fit per-subset-size
temperatures on the calibration split (gold + random distractors),
store them in the pack JSON as `subset_temperatures`, applied by the
Rust server when the requested option count matches.
Re-run after any pack rebuild.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch
from pack_scorer import PackScorer
from metrics import nll, ece_top_label

rows = [json.loads(l) for l in open(ROOT / "data/banking77_train.jsonl")]
X = [r["text"] for r in rows]; y = np.array([r["label"] for r in rows])
rng = np.random.default_rng(0); cal = []
for c in range(77):
    idx = np.where(y == c)[0]; rng.shuffle(idx); cal.extend(idx[:max(1, int(.2 * len(idx)))].tolist())
cal = np.array(sorted(cal))
print(f"calib n={len(cal)}")

pack_path = ROOT / "data/packs/banking77.pack.json"
pack = json.loads(pack_path.read_text())
scorer = PackScorer(pack)
T_full = pack["calibration"]["temperature"]
ref = ReferenceSketcher()
Ec = ref.dense([X[i] for i in cal])
sp = [sparse_sketch(X[i]) for i in cal]
S = scorer.score(Ec, sp, "head_fused")
y_cal = y[cal]

def softmax(M, T=1.0):
    Z = M / T; Z -= Z.max(axis=1, keepdims=True)
    e = np.exp(Z); return e / e.sum(axis=1, keepdims=True)

rng2 = np.random.default_rng(1)
temps = {}
report = {}
for k in (2, 3, 5, 10, 20, 40):
    sub_scores, sub_y = [], []
    for i in range(len(cal)):
        gold = int(y_cal[i])
        others = rng2.choice([c for c in range(77) if c != gold], size=k - 1, replace=False)
        chosen = np.concatenate([[gold], others])
        rng2.shuffle(chosen)
        sub_scores.append(S[i, chosen])
        sub_y.append(int(np.where(chosen == gold)[0][0]))
    sub_scores = np.array(sub_scores); sub_y = np.array(sub_y)
    best_T, best = 1.0, np.inf
    for T in np.geomspace(0.05, 3, 160):
        v = nll(softmax(sub_scores, float(T)), sub_y)
        if v < best: best, best_T = v, float(T)
    temps[str(k)] = best_T
    e_full = ece_top_label(softmax(sub_scores, T_full), sub_y)
    e_sub = ece_top_label(softmax(sub_scores, best_T), sub_y)
    acc = float((sub_scores.argmax(axis=1) == sub_y).mean())
    report[str(k)] = {"T_subset": best_T, "ece_fullT": e_full, "ece_subsetT": e_sub, "acc": acc}
    print(f"k={k}: T_subset={best_T:.3f} (full-schema T={T_full:.3f}) ECE {e_full:.4f} -> {e_sub:.4f} acc={acc:.4f}")

pack["subset_temperatures"] = temps
pack_path.write_text(json.dumps(pack))
print("wrote subset_temperatures into pack:", temps)
out = ROOT / "results/phase1server/subset_calibration.json"
out.write_text(json.dumps({"full_temperature": T_full, "subset": report}, indent=2))
print("wrote", out)
