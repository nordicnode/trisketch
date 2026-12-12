"""Promotion gate (spec §9.3) as executable code.

gate(champion_probs, candidate_probs, y, latency_ok=True) -> (pass, report)
Criteria: acc delta >= +1.0pt OR >= champion (latency case handled by caller
flag); Brier <= champ+0.005; ECE <= champ+0.01; plus slice floors checked by
caller via `slice_bounds` (list of index arrays, each must not regress
beyond CI overlap — simplified here to point delta >= -0.5pt per slice).
Demo main: champion=head_fused probs vs identical candidate (PASS) and
vs desc_fused scores (FAIL expected). Demo temperatures: champion uses pack
calibration; candidate desc_fused temperature fitted on the demo evaluation
set itself — DEMO ONLY, production candidates must arrive pre-calibrated
on their own calibration split.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from metrics import accuracy, ece_top_label, brier_multiclass, nll


def gate(champ_P, cand_P, y, latency_ok=True, pure_latency_case=False, slices=None):
    report = {
        "champ_acc": accuracy(y, champ_P.argmax(axis=1)),
        "cand_acc": accuracy(y, cand_P.argmax(axis=1)),
        "champ_brier": brier_multiclass(champ_P, y),
        "cand_brier": brier_multiclass(cand_P, y),
        "champ_ece": ece_top_label(champ_P, y),
        "cand_ece": ece_top_label(cand_P, y),
        "latency_ok": latency_ok,
    }
    d_acc = report["cand_acc"] - report["champ_acc"]
    report["delta_acc"] = d_acc
    ok = latency_ok
    ok &= report["cand_brier"] <= report["champ_brier"] + 0.005
    ok &= report["cand_ece"] <= report["champ_ece"] + 0.01
    if pure_latency_case:
        ok &= d_acc >= 0.0
    else:
        ok &= d_acc >= 0.01
    if slices:
        report["slice_deltas"] = []
        for idx in slices:
            d = accuracy(y[idx], cand_P[idx].argmax(axis=1)) - accuracy(y[idx], champ_P[idx].argmax(axis=1))
            report["slice_deltas"].append(float(d))
            ok &= d >= -0.005
    return bool(ok), report


def softmax(S, T):
    Z = S / T; Z -= Z.max(axis=1, keepdims=True)
    e = np.exp(Z); return e / e.sum(axis=1, keepdims=True)


def fit_T(S, y):
    best_T, best = 1.0, np.inf
    for T in np.geomspace(0.05, 20, 200):
        v = nll(softmax(S, float(T)), y)
        if v < best: best, best_T = v, float(T)
    return best_T


if __name__ == "__main__":
    from reference import ReferenceSketcher, sparse_sketch
    from pack_scorer import PackScorer
    rows = [json.loads(l) for l in open(ROOT / "data/banking77_test.jsonl")]
    X = [r["text"] for r in rows]; y = np.array([r["label"] for r in rows])
    pack = json.loads((ROOT / "data/packs/banking77.pack.json").read_text())
    scorer = PackScorer(pack); T = pack["calibration"]["temperature"]
    ref = ReferenceSketcher()
    E = ref.dense(X); sp = [sparse_sketch(t) for t in X]
    champ = softmax(scorer.score(E, sp, "head_fused"), T)
    ok1, rep1 = gate(champ, champ.copy(), y, pure_latency_case=True)
    print("identical candidate (latency case):", ok1, {k: round(v, 4) for k, v in rep1.items() if isinstance(v, float)})
    S_desc = scorer.score(E, sp, "desc_fused")
    cand = softmax(S_desc, fit_T(S_desc, y))
    ok2, rep2 = gate(champ, cand, y)
    print("desc_fused candidate:", ok2, {k: round(v, 4) for k, v in rep2.items() if isinstance(v, float)})
    out = ROOT / "results/phase1server/promotion_gate_demo.json"
    out.write_text(json.dumps({"identical_latency_case": [ok1, rep1], "desc_fused_candidate": [ok2, rep2]}, indent=2))
    print("wrote", out)
