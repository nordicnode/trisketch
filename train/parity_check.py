"""Parity gate: Rust sketcher/scorer vs Python reference (spec §9.3).
Checks: dense cosine distribution, sparse exactness, option-argmax agreement.
"""
import json
import subprocess
from pathlib import Path
import numpy as np
from reference import ReferenceSketcher, sparse_sketch

ROOT = Path(__file__).resolve().parent.parent
RUST = str(ROOT / "serve/sketch/target/release/trisketch")
ref = ReferenceSketcher()

TEXTS = [
    "I was charged twice for March and want a refund please",
    "my card was lost stolen at the airport yesterday",
    "cannot login password reset not working on mobile app",
    "billing invoice payment failed card declined update method",
    "how do I change my delivery address for an order",
    "the app crashes when I try to transfer money between accounts",
    "I want to cancel my subscription and close my account",
    "interest rate on savings account is too low compared to others",
    "complaint about rude customer service representative on phone",
    "travel notification abroad card usage fees overseas",
    "constraint_violations: 3 steps: 11 duration 32.5 cost $50 temperature 0",
    "order 12345 total 9.99 paid 1 of 2 attempts",
]

# --- dense + sparse parity via sketch-jsonl ---
inp = "\n".join(json.dumps({"text": t}) for t in TEXTS) + "\n"
out = subprocess.run([RUST, "sketch-jsonl"], input=inp, capture_output=True, text=True, cwd=ROOT)
assert out.returncode == 0, out.stderr
rust_rows = [json.loads(l) for l in out.stdout.strip().split("\n")]

py_dense = ref.dense(TEXTS)
cosines, sparse_exact, sparse_cos = [], [], []
for i, t in enumerate(TEXTS):
    rd = np.array(rust_rows[i]["dense"], dtype=np.float32)
    cosines.append(float(rd @ py_dense[i]))
    rs = {int(b): float(v) for b, v in rust_rows[i]["sparse"]}
    ps = sparse_sketch(t)
    same_keys = set(rs) == set(ps)
    sparse_exact.append(same_keys)
    keys = set(rs) | set(ps)
    sparse_cos.append(
        float(sum(rs.get(k, 0) * ps.get(k, 0) for k in keys))
    )
print(f"dense cosine: min={min(cosines):.5f} mean={np.mean(cosines):.5f}")
print(f"sparse exact bucket sets: {sum(sparse_exact)}/{len(TEXTS)}  sparse cosine min={min(sparse_cos):.5f}")

# --- argmax agreement on option scoring tasks ---
TASKS = [
    ("I was billed twice this month, duplicate charge on my card", "Which team should handle this?",
     [("billing", "invoices payments refunds duplicate charges"), ("technical", "bugs outages system errors"), ("account", "login password account access")]),
    ("my debit card was stolen yesterday and used fraudulently", "What is this about?",
     [("lost_card", "lost or stolen card replacement"), ("travel", "travel notifications and overseas card use"), ("interest", "interest rates on accounts")]),
    ("the mobile app crashes when opening my statement", "Classify the issue",
     [("app_bug", "application crashes and bugs"), ("statement_query", "questions about statements"), ("fees", "fees and charges")]),
    ("please update the delivery address on my pending order", "What action is needed?",
     [("address_change", "change delivery or home address"), ("refund", "refunds and money back"), ("complaint", "complaints about service")]),
]
reqs = [
    {"state": s, "instruction": ins, "alpha": 0.75, "beta": 0.25,
     "options": [{"name": n, "description": d} for n, d in opts]}
    for s, ins, opts in TASKS
]
inp = "\n".join(json.dumps(r) for r in reqs) + "\n"
out = subprocess.run([RUST, "score-jsonl"], input=inp, capture_output=True, text=True, cwd=ROOT)
assert out.returncode == 0, out.stderr
agreement = 0
for j, (s, ins, opts) in enumerate(TASKS):
    rrow = json.loads(out.stdout.strip().split("\n")[j])
    _, _, fused = ref.score_options(s, ins, opts)
    ra, pa = int(np.argmax(rrow["fused"])), int(np.argmax(fused))
    agreement += int(ra == pa)
    print(f"task{j}: rust_argmax={ra} python_argmax={pa} fused_py={np.round(fused,3)} fused_rust={np.round(rrow['fused'],3)}")
print(f"argmax agreement: {agreement}/{len(TASKS)}")
assert min(cosines) > 0.99 and all(sparse_exact) and agreement == len(TASKS)
print("PARITY PASS")
