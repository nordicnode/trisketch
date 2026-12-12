"""Rust pack scoring parity/accuracy on Banking77 official test.

Feeds all test texts through `trisketch pack-score-jsonl` and reports
accuracy per mode. Python reference numbers are in
results/phase0prime/banking77_pack_v0.json.
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from metrics import accuracy

RUST = ROOT / "serve/sketch/target/release/trisketch"
PACK = ROOT / "data/packs/banking77.pack.json"
rows = [json.loads(l) for l in open(ROOT / "data/banking77_test.jsonl")]
texts = [r["text"] for r in rows]
y = np.array([r["label"] for r in rows])
inp = "\n".join(json.dumps({"text": t}) for t in texts) + "\n"

results = {}
for mode in ["desc_dense", "desc_sparse", "desc_fused", "centroid_dense",
             "head_dense", "head_sparse", "head_fused", "head_fused_ex0.25"]:
    out = subprocess.run([str(RUST), "pack-score-jsonl", str(PACK), mode],
                         input=inp, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    lines = out.stdout.strip().split("\n")
    assert len(lines) == len(texts), (len(lines), len(texts))
    scores = np.array([json.loads(l)["scores"] for l in lines])
    results[mode] = accuracy(y, scores.argmax(axis=1))
    print(f"{mode:20s} {results[mode]:.4f}")

outj = ROOT / "results/phase1server/banking77_pack_rust.json"
outj.parent.mkdir(parents=True, exist_ok=True)
outj.write_text(json.dumps(results, indent=2))
print("wrote", outj)
