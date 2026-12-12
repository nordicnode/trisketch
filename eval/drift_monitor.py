"""Drift monitor (spec §8.4): rolling ECE + selective error on reviewed
production samples; breach -> escalation-by-default flag for the domain.
Demo main: streams Banking77 test through the current pack in order and
in shuffled order, reporting per-window ECE and monitor status.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from metrics import ece_top_label


class DriftMonitor:
    def __init__(self, window=500, ece_gate=0.05, selective_error_gate=0.05, act_threshold=0.85):
        self.window = window
        self.ece_gate = ece_gate
        self.selective_error_gate = selective_error_gate
        self.act_threshold = act_threshold
        self.buf_p, self.buf_y = [], []

    def update(self, probs, y):
        self.buf_p.extend(np.atleast_2d(probs).tolist())
        self.buf_y.extend(np.atleast_1d(y).tolist())
        if len(self.buf_y) < self.window:
            return {"status": "warming_up", "n": len(self.buf_y)}
        P = np.array(self.buf_p[-self.window:]); yy = np.array(self.buf_y[-self.window:])
        ece = ece_top_label(P, yy)
        conf = P.max(axis=1); correct = P.argmax(axis=1) == yy
        acted = conf >= self.act_threshold
        sel_err = float(1.0 - correct[acted].mean()) if acted.any() else 0.0
        breached = ece > self.ece_gate or sel_err > self.selective_error_gate
        return {
            "status": "breach_escalate_by_default" if breached else "ok",
            "n": int(len(yy)), "ece": float(ece), "selective_error_at_act": sel_err,
            "coverage_at_act": float(acted.mean()),
        }


if __name__ == "__main__":
    from reference import ReferenceSketcher, sparse_sketch
    from pack_scorer import PackScorer
    labels = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
    rows = [json.loads(l) for l in open(ROOT / "data/banking77_test.jsonl")]
    X = [r["text"] for r in rows]; y = np.array([r["label"] for r in rows])
    pack = json.loads((ROOT / "data/packs/banking77.pack.json").read_text())
    scorer = PackScorer(pack); T = pack["calibration"]["temperature"]
    ref = ReferenceSketcher()
    E = ref.dense(X); sp = [sparse_sketch(t) for t in X]
    S = scorer.score(E, sp, "head_fused")
    Z = S / T; Z -= Z.max(axis=1, keepdims=True); P = np.exp(Z); P /= P.sum(axis=1, keepdims=True)

    for name, order in [("in-order", np.arange(len(y))), ("shuffled", np.random.default_rng(3).permutation(len(y)))]:
        mon = DriftMonitor(window=500)
        statuses = []
        for i in order:
            st = mon.update(P[i], y[i])
            if st["status"] != "warming_up" and (len(statuses) == 0 or i == order[-1]):
                statuses.append(st)
        # recompute cleanly per full window for reporting
        print(name, "final:", mon.update(P[order[-1]], y[order[-1]]))
    print("drift monitor demo done (see results/phase1server/drift_demo.json)")
    out = ROOT / "results/phase1server/drift_demo.json"
    # windowed ECEs in-order
    eces = []
    for s in range(0, len(y) - 499, 500):
        eces.append(ece_top_label(P[s:s+500], y[s:s+500]))
    out.write_text(json.dumps({"window_eces_in_order": eces}, indent=2))
    print("window ECEs:", [round(e, 3) for e in eces])
