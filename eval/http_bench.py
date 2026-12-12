"""End-to-end HTTP latency bench for the trisketch server (localhost).

Starts the server with the Banking77 pack, warms up, then measures
sequential client-perceived latency for 77-option pack decisions and
small dynamic-schema decisions. Also spot-checks pack accuracy over HTTP.
"""
import json, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from metrics import accuracy

RUST = ROOT / "serve/sketch/target/release/trisketch"
PACK = ROOT / "data/packs/banking77.pack.json"
PORT = 8791
BASE = f"http://127.0.0.1:{PORT}"

labels = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
rows = [json.loads(l) for l in open(ROOT / "data/banking77_test.jsonl")][:400]
y = np.array([r["label"] for r in rows])
criteria = {lab: lab.replace("_", " ") for lab in labels}

proc = subprocess.Popen([str(RUST), "serve", str(PACK), f"127.0.0.1:{PORT}"],
                        cwd=ROOT, stderr=subprocess.PIPE, text=True)
try:
    for _ in range(100):
        try:
            with urllib.request.urlopen(BASE + "/healthz", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.05)
    else:
        raise RuntimeError("server did not start: " + proc.stderr.read()[:500])

    def decide(payload):
        req = urllib.request.Request(BASE + "/v1/decide", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=10) as r:
            body = json.loads(r.read())
        return body, (time.perf_counter() - t0) * 1000

    pack_req = lambda text: {"domain_id": "banking77", "state": text,
                             "questions": {"intent": {"type": "choice", "instructions": "Which banking intent?",
                                                      "criteria": criteria}}}
    # warmup
    for r in rows[:10]:
        decide(pack_req(r["text"]))

    times, preds = [], []
    for r in rows:
        body, ms = decide(pack_req(r["text"]))
        times.append(ms)
        ans = body["answers"]["intent"]["answer"]
        preds.append(labels.index(ans))
    times = np.array(times)
    acc = accuracy(y, np.array(preds))
    print(f"pack 77-option HTTP: n={len(rows)} acc={acc:.4f} "
          f"p50={np.percentile(times,50):.2f}ms p95={np.percentile(times,95):.2f}ms p99={np.percentile(times,99):.2f}ms")

    dyn_req = {"domain_id": "unknown-domain",
               "state": {"subject": "Charged twice", "body": "I was billed twice for March"},
               "questions": {
                   "department": {"type": "choice", "instructions": "Which team?",
                                  "criteria": {"billing": "invoices payments refunds", "technical": "bugs outages errors"}},
                   "urgency": {"type": "score", "instructions": "How urgent?",
                               "criteria": {"0_low": "can wait", "1_mid": "soon", "2_high": "blocking"}},
                   "churn": {"type": "noul", "instructions": "Does the user threaten to cancel?"}}}
    body, ms = decide(dyn_req)
    print("dynamic sample:", json.dumps(body["answers"], indent=1)[:400], f"({ms:.2f} ms)")
    times_d = []
    for _ in range(100):
        _, ms = decide(dyn_req); times_d.append(ms)
    times_d = np.array(times_d)
    print(f"dynamic 3-question HTTP: p50={np.percentile(times_d,50):.2f}ms p95={np.percentile(times_d,95):.2f}ms")

    out = {"pack_http": {"n": int(len(rows)), "acc": acc,
                         "p50_ms": float(np.percentile(times, 50)),
                         "p95_ms": float(np.percentile(times, 95)),
                         "p99_ms": float(np.percentile(times, 99))},
           "dynamic_http": {"p50_ms": float(np.percentile(times_d, 50)),
                            "p95_ms": float(np.percentile(times_d, 95))}}
    outp = ROOT / "results/phase1server/http_bench.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2))
    print("wrote", outp)
finally:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
