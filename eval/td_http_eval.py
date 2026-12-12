"""Typed-decisions test through the Rust HTTP server (multi packs).
400 states x 5 questions = 2,000 decisions. Metrics: micro/macro accuracy
vs argmax(gold probs), per-type accuracy, latency per 5-question request.
"""
import json, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from td_features import load_td

RUST = ROOT / "serve/sketch/target/release/trisketch"
PORT = 8799; BASE = f"http://127.0.0.1:{PORT}"
packs = [str(ROOT / f"data/packs/td-{wf}.pack.json") for wf in
         ["agent_trace_observability", "customer_service", "invoice_processing", "security_incidents"]]
proc = subprocess.Popen([str(RUST), "serve", *packs, f"127.0.0.1:{PORT}"], cwd=ROOT,
                        stderr=subprocess.PIPE, text=True)
try:
    for _ in range(100):
        try:
            with urllib.request.urlopen(BASE + "/healthz", timeout=1) as r:
                if r.status == 200: break
        except Exception: time.sleep(0.05)

    def gold_label(g): return max(g["probabilities"], key=lambda k: g["probabilities"][k])

    rows = load_td("test")
    correct = total = 0
    per_head, per_type = {}, {}
    ece_data = {"choice": [], "score": [], "noul": []}  # (conf, correct)
    times = []
    for r in rows:
        payload = {"domain_id": r["workflow"], "state": r["state_obj"], "questions": r["questions_obj"]}
        req = urllib.request.Request(BASE + "/v1/decide", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read())
        times.append((time.perf_counter() - t0) * 1000)
        for qid, q in r["questions_obj"].items():
            a = body["answers"][qid]
            gl = gold_label(r["gold_obj"][qid])
            if q["type"] == "noul":
                pred = "true" if a["answer"] > 0.5 else "false"
            elif q["type"] == "score":
                pred = a["answer"]
            else:
                pred = a["answer"]
            ok = int(str(pred) == str(gl))
            correct += ok; total += 1
            per_head.setdefault(f"{r['workflow']}:{qid}", []).append(ok)
            per_type.setdefault(q["type"], []).append(ok)
            if q["type"] == "noul":
                p_true = a["answer"]
                ece_data["noul"].append((max(p_true, 1 - p_true), ok))
            else:
                probs = a.get("probabilities", {})
                if probs:
                    ece_data[q["type"]].append((max(probs.values()), ok))
    times = np.array(times)
    macro = float(np.mean([np.mean(v) for v in per_head.values()]))
    print(f"TD HTTP pack: micro={correct/total:.4f} macro={macro:.4f} n={total}")
    print("per type:", {k: round(float(np.mean(v)), 4) for k, v in per_type.items()})
    print(f"latency/request(5Q): p50={np.percentile(times,50):.2f}ms p95={np.percentile(times,95):.2f}ms p99={np.percentile(times,99):.2f}ms")
    def ece_of(pairs, bins=15):
        if not pairs: return None
        conf = np.array([c for c, _ in pairs]); corr = np.array([o for _, o in pairs], dtype=float)
        order = np.argsort(conf); conf, corr = conf[order], corr[order]
        idx = np.array_split(np.arange(len(conf)), bins)
        return float(sum(len(b) / len(conf) * abs(corr[b].mean() - conf[b].mean()) for b in idx if len(b)))
    eces = {k: ece_of(v) for k, v in ece_data.items()}
    print("ECE per type (HTTP probs):", {k: (round(v, 4) if v is not None else None) for k, v in eces.items()},
          "mean", round(float(np.mean([v for v in eces.values() if v is not None])), 4))
    out = ROOT / "results/phase1server/td_http_eval.json"
    out.write_text(json.dumps({
        "micro": correct / total, "macro": macro,
        "per_type": {k: float(np.mean(v)) for k, v in per_type.items()},
        "per_head": {k: float(np.mean(v)) for k, v in per_head.items()},
        "latency_ms": {"p50": float(np.percentile(times, 50)), "p95": float(np.percentile(times, 95)),
                       "p99": float(np.percentile(times, 99))},
        "ece_per_type": eces,
    }, indent=2))
    print("wrote", out)
finally:
    proc.terminate()
    try: proc.wait(timeout=5)
    except Exception: proc.kill()
