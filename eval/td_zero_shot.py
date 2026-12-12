"""Typed-decisions zero-shot dynamic variants (post numeric-bucketing):
whole-state fused vs structural-segment fused. Primary: argmax gold probs."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch, sparse_dot
from td_features import load_td

test_rows = load_td("test")
ref = ReferenceSketcher()

def items_of(q):
    crit = q.get("criteria", {})
    if isinstance(crit, dict):
        return list(crit.items())
    return [(str(i), c) for i, c in enumerate(crit)]

def gold_label(g):
    return max(g["probabilities"], key=lambda k: g["probabilities"][k])

variants = ["whole_fused", "struct_fused", "dense_only"]
stats = {v: [0, 0] for v in variants}  # correct,total
per_head = {v: {} for v in variants}

for r in test_rows:
    sd, ss = ref.sketch(r["flat"])
    seg_texts = [f"{k}: {v}" if not isinstance(v, (dict, list)) else f"{k}: {json.dumps(v)}"
                 for k, v in r["state_obj"].items()]
    seg_dense = ref.dense(seg_texts) if len(seg_texts) > 1 else None
    for qid, q in r["questions_obj"].items():
        g = r["gold_obj"][qid]
        gl = gold_label(g)
        if q["type"] == "noul" and "criteria" not in q:
            items = [("true", q["instructions"]), ("false", f"not {q['instructions']}")]
            keys = ["true", "false"]
        else:
            items = items_of(q)
            keys = [n for n, _ in items]
        od = ref.dense([f"{q['instructions']} {n} {d}" for n, d in items])
        dense_s = od @ sd
        sp_s = np.array([sparse_dot(ss, sparse_sketch(f"{q['instructions']} {n} {d}")) for n, d in items])
        scores = {
            "whole_fused": 0.75 * dense_s + 0.25 * sp_s,
            "dense_only": dense_s,
        }
        if seg_dense is not None:
            struct_s = (od @ seg_dense.T).max(axis=1)
            scores["struct_fused"] = 0.6 * dense_s + 0.2 * sp_s + 0.2 * struct_s
        else:
            scores["struct_fused"] = scores["whole_fused"]
        for v, sc in scores.items():
            pred = keys[int(np.argmax(sc))]
            ok = int(pred == gl)
            stats[v][0] += ok; stats[v][1] += 1
            per_head[v].setdefault(f"{r['workflow']}:{qid}", []).append(ok)

out = {}
for v in variants:
    c, t = stats[v]
    macro = float(np.mean([np.mean(x) for x in per_head[v].values()]))
    out[v] = {"micro": c / t, "macro": macro}
    print(f"{v}: micro={c/t:.4f} macro={macro:.4f}")
res = ROOT / "results/phase1server/td_zero_shot_v2.json"
res.parent.mkdir(parents=True, exist_ok=True)
res.write_text(json.dumps(out, indent=2))
print("wrote", res)
