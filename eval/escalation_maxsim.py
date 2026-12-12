"""Escalation experiment (H8-style): does sequence MaxSim rescoring recover
pack errors on low-margin Banking77 test cases?

Tier-2 candidate: ColBERT-style MaxSim between state token sequences and
option token sequences using the static table (still lookup-only, no
transformer). Evaluated on the top-5 pack candidates.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch
from pack_scorer import PackScorer
from metrics import accuracy

labels = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
rows = [json.loads(l) for l in open(ROOT / "data/banking77_test.jsonl")]
Xte = [r["text"] for r in rows]; yte = np.array([r["label"] for r in rows])
pack = json.loads((ROOT / "data/packs/banking77.pack.json").read_text())
scorer = PackScorer(pack)
T = pack["calibration"]["temperature"]
ref = ReferenceSketcher()
E = ref.dense(Xte)
sp = [sparse_sketch(t) for t in Xte]
S = scorer.score(E, sp, "head_fused")
Z = S / T; Z -= Z.max(axis=1, keepdims=True)
P = np.exp(Z); P /= P.sum(axis=1, keepdims=True)
pred_pack = P.argmax(axis=1)
print(f"pack acc={accuracy(yte, pred_pack):.4f}")

m = ref.model
state_seqs = m.encode_as_sequence(Xte)
desc_texts = [o["description"] for o in pack["options"]]
opt_seqs = m.encode_as_sequence(desc_texts)
# also description token seqs are short; normalise rows
def norm_rows(a):
    a = np.asarray(a, dtype=np.float32)
    n = np.linalg.norm(a, axis=1, keepdims=True); n[n == 0] = 1
    return a / n
state_seqs = [norm_rows(s) for s in state_seqs]
opt_seqs = [norm_rows(s) for s in opt_seqs]

def maxsim(s_seq, o_seq):
    if len(s_seq) == 0 or len(o_seq) == 0: return -1.0
    # mean over option tokens of max cosine to any state token
    return float((o_seq @ s_seq.T).max(axis=1).mean())

# rescore top-5 candidates on a subset: all low-margin + equal-size random confident sample for cost realism
conf = P.max(axis=1)
low_idx = np.where(conf < 0.7)[0]
print(f"low-margin (<0.7) frac={len(low_idx)/len(yte):.3f} pack acc there={accuracy(yte[low_idx], pred_pack[low_idx]):.4f}")
cand_idx = np.argpartition(-S, 5, axis=1)[:, :5]

def rescored_pred(i, blend=0.0):
    cands = cand_idx[i]
    ms = np.array([maxsim(state_seqs[i], opt_seqs[c]) for c in cands])
    if blend > 0:
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
        final = z(ms) + blend * z(S[i, cands])
    else:
        final = ms
    return cands[int(np.argmax(final))]

for blend in (0.0, 0.5, 1.0):
    preds = pred_pack.copy()
    for i in low_idx:
        preds[i] = rescored_pred(int(i), blend)
    fixed = int(((preds[low_idx] == yte[low_idx]) & (pred_pack[low_idx] != yte[low_idx])).sum())
    broken = int(((preds[low_idx] != yte[low_idx]) & (pred_pack[low_idx] == yte[low_idx])).sum())
    print(f"blend={blend}: overall acc={accuracy(yte, preds):.4f} low-margin acc={accuracy(yte[low_idx], preds[low_idx]):.4f} fixed={fixed} broken={broken} net={fixed-broken:+d}")

# latency of maxsim rescore per low-margin doc (python/numpy)
import time
t0 = time.perf_counter()
for i in low_idx[:200]:
    rescored_pred(int(i), 0.5)
print(f"maxsim rescore (top5) python: {(time.perf_counter()-t0)/200*1000:.2f} ms/doc")

out = ROOT / "results/phase1server/escalation_maxsim.json"
out.write_text(json.dumps({"pack_acc": accuracy(yte, pred_pack),
                           "low_margin_frac": float(len(low_idx)/len(yte)),
                           "pack_acc_low": accuracy(yte[low_idx], pred_pack[low_idx])}, indent=2))
print("wrote", out)
