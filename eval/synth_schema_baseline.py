"""Sketch zero-shot baseline on held-out synthetic schemas (val split):
dense / sparse / fused prototype scoring with presented option texts."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch, sparse_dot
from metrics import accuracy

rows = [json.loads(l) for l in open(ROOT / "data/synth_schemas_val.jsonl")]
ref = ReferenceSketcher()
# group by (schema, presentation) — presentations vary per row; score per row via its own options
correct = {"dense": 0, "sparse": 0, "fused": 0}
total = 0
type_correct = {}
for r in rows:
    q = r["questions_obj"]["intent"]
    g = r["gold_obj"]["intent"]
    crit = q["criteria"]
    names = list(crit.keys())
    sd, ss = ref.sketch(r["flat"])
    od = ref.dense([f"{q['instructions']} {n} {crit[n]}" for n in names])
    dense_s = od @ sd
    sp_s = np.array([sparse_dot(ss, sparse_sketch(f"{q['instructions']} {n} {crit[n]}")) for n in names])
    def z(v):
        v = np.asarray(v, dtype=float)
        return (v - v.mean()) / (v.std() + 1e-9)
    fused = 0.75 * z(dense_s) + 0.25 * z(sp_s)
    gold = g["label"]
    for tag, sc in [("dense", dense_s), ("sparse", sp_s), ("fused", fused)]:
        ok = int(names[int(np.argmax(sc))] == gold)
        correct[tag] += ok
        type_correct.setdefault((tag, q["type"]), []).append(ok)
    total += 1
for tag in correct:
    print(f"{tag}: {correct[tag]/total:.4f} (n={total})")
    for t in ("choice", "noul"):
        v = type_correct.get((tag, t), [])
        if v: print(f"  {t}: {np.mean(v):.4f} (n={len(v)})")
out = ROOT / "results/phase1server/synth_schema_baseline.json"
out.write_text(json.dumps({"acc": {k: v/total for k, v in correct.items()}, "n": total}, indent=2))
print("wrote", out)
