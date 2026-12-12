"""Final hypothesis battery (python-side): H6 degradation + prefilter recall,
H7 incremental segment sketch, CLINC dynamic zero-shot, subgroup coverage.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch, sparse_dot
from pack_scorer import PackScorer
from metrics import accuracy, ece_top_label, conformal_sets

labels = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
def load77(split):
    rows = [json.loads(l) for l in open(ROOT / f"data/banking77_{split}.jsonl")]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])
Xte, yte = load77("test")
pack = json.loads((ROOT / "data/packs/banking77.pack.json").read_text())
scorer = PackScorer(pack); T = pack["calibration"]["temperature"]
ref = ReferenceSketcher()
E = ref.dense(Xte); sp = [sparse_sketch(t) for t in Xte]
S = scorer.score(E, sp, "head_fused")
Z = S / T; Z -= Z.max(axis=1, keepdims=True); P = np.exp(Z); P /= P.sum(axis=1, keepdims=True)
print(f"Banking77 test pack acc={accuracy(yte, P.argmax(axis=1)):.4f} ECE={ece_top_label(P, yte):.4f}")

res = {}
# --- H6: accuracy vs k (true label + distractors ranked by centroid cosine
# to the TRUE label centroid — independent of the pack's own scores) ---
cent_sim = scorer.centroid @ scorer.centroid.T
for k in (2, 5, 20, 77):
    correct = 0
    for i in range(len(yte)):
        dist_order = [c for c in np.argsort(-cent_sim[yte[i]]) if c != yte[i]]
        cand = [yte[i]] + dist_order[:k-1]
        pred = cand[int(np.argmax(S[i, cand]))]
        correct += int(pred == yte[i])
    res[f"H6_acc_k{k}"] = correct / len(yte)
    print(f"H6 k={k}: {res[f'H6_acc_k{k}']:.4f}")

# --- binary prefilter recall (pack blended codes) ---
def bits_from_hex(h):
    by = bytes.fromhex(h)
    return np.unpackbits(np.frombuffer(by, dtype=np.uint8))[:256].astype(np.int8)
codes = np.stack([bits_from_hex(o["binary_hex"]) for o in pack["options"]])  # (77,256) 0/1
qbits = (E >= 0).astype(np.int8)
ham = (qbits[:, None, :] != codes[None, :, :]).sum(axis=2)
for keep in (10, 32, 64):
    topk = np.argpartition(ham, keep, axis=1)[:, :keep]
    rec_true = float(np.mean([yte[i] in topk[i] for i in range(len(yte))]))
    pred = S.argmax(axis=1)
    rec_pred = float(np.mean([pred[i] in topk[i] for i in range(len(yte))]))
    res[f"prefilter_recall@{keep}_true"] = rec_true
    res[f"prefilter_recall@{keep}_pred"] = rec_pred
    print(f"prefilter recall@{keep}: true={rec_true:.4f} packpred={rec_pred:.4f}")

# --- H7: incremental segment-mean sketch vs full sketch on doubled texts ---
# multi-turn proxy: concatenate two same-label Banking texts (turn1+turn2)
rng = np.random.default_rng(2)
pairs_idx = []
for c in range(77):
    idx = np.where(yte == c)[0]
    for _ in range(10):
        if len(idx) >= 2:
            a, b = rng.choice(idx, 2, replace=False)
            pairs_idx.append((int(a), int(b)))
texts2 = [Xte[a] + " " + Xte[b] for a, b in pairs_idx]
y2 = np.array([yte[a] for a, b in pairs_idx])
Efull = ref.dense(texts2)
Sfull = scorer.score(Efull, [sparse_sketch(t) for t in texts2], "head_fused")
acc_full = accuracy(y2, Sfull.argmax(axis=1))
# incremental: dense = mean of normalised per-turn dense sketches (segment-mean)
E1 = ref.dense([Xte[a] for a, b in pairs_idx]); E2 = ref.dense([Xte[b] for a, b in pairs_idx])
Eseg = (E1 + E2) / 2
Eseg = Eseg / (np.linalg.norm(Eseg, axis=1, keepdims=True) + 1e-12)
Sseg = scorer.score(Eseg.astype(np.float32), [sparse_sketch(t) for t in texts2], "head_fused")
acc_seg = accuracy(y2, Sseg.argmax(axis=1))
res["H7_full_acc"] = acc_full; res["H7_segment_acc"] = acc_seg
print(f"H7 doubled-text: full={acc_full:.4f} segment-mean={acc_seg:.4f} delta={acc_seg-acc_full:+.4f} (n={len(y2)})")

# --- CLINC dynamic zero-shot (dense/sparse/fused prototypes, name descriptions) ---
clinc = json.load(open("/tmp/opencode/clinc_data_full.json"))
cl_labels = sorted(set(l for _, l in clinc["train"]))
cl_index = {l: i for i, l in enumerate(cl_labels)}
Cx = [t for t, _ in clinc["test"]]; Cy = np.array([cl_index[l] for _, l in clinc["test"]])
Ec = ref.dense(Cx)
DO = ref.dense([l.replace("_", " ") for l in cl_labels])
dense_scores = Ec @ DO.T
sp_c = [sparse_sketch(t) for t in Cx]
sp_o = [sparse_sketch(l.replace("_", " ")) for l in cl_labels]
sparse_scores = np.array([[sparse_dot(s, o) for o in sp_o] for s in sp_c])
def z(M): return (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-9)
for name, M in [("dense", dense_scores), ("sparse", sparse_scores),
                ("fused.75", 0.75 * z(dense_scores) + 0.25 * z(sparse_scores)),
                ("fused.5", 0.5 * z(dense_scores) + 0.5 * z(sparse_scores))]:
    a = accuracy(Cy, M.argmax(axis=1))
    res[f"CLINC_{name}"] = a
    print(f"CLINC dynamic {name}: {a:.4f}")

# --- subgroup conformal coverage (Banking test, by confidence tercile as proxy subgroup) ---
q = pack["calibration"]["conformal_qhat"]["0.1"]
sets = conformal_sets(P, q)
covered = np.array([yte[i] in sets[i] for i in range(len(yte))])
conf = P.max(axis=1)
qs = np.quantile(conf, [0, 1/3, 2/3, 1.0])
subs = {}
for s in range(3):
    m = (conf >= qs[s]) & (conf <= qs[s+1] if s == 2 else conf < qs[s+1])
    subs[f"conf_tercile{s}"] = float(covered[m].mean())
res["subgroup_coverage"] = subs
print("subgroup coverage by conf tercile:", {k: round(v, 3) for k, v in subs.items()})

out = ROOT / "results/phase1server/final_battery.json"
out.write_text(json.dumps(res, indent=2))
print("wrote", out)
