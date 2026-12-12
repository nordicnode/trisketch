"""H5 HTTP flip test (option-order permutations through the server) + cache-hit check."""
import json, subprocess, time, urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUST = ROOT / "serve/sketch/target/release/trisketch"
PACK = ROOT / "data/packs/banking77.pack.json"
PORT = 8795; BASE = f"http://127.0.0.1:{PORT}"
labels = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
rows = [json.loads(l) for l in open(ROOT / "data/banking77_test.jsonl")][:60]
proc = subprocess.Popen([str(RUST), "serve", str(PACK), f"127.0.0.1:{PORT}"], cwd=ROOT,
                        stderr=subprocess.PIPE, text=True)
try:
    for _ in range(100):
        try:
            with urllib.request.urlopen(BASE + "/healthz", timeout=1) as r:
                if r.status == 200: break
        except Exception: time.sleep(0.05)

    def decide(payload):
        req = urllib.request.Request(BASE + "/v1/decide", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read())

    rng = np.random.default_rng(7)
    flips = 0; total = 0; max_dp = 0.0
    for r in rows:
        base_crit = {lab: lab.replace("_", " ") for lab in labels}
        def ask(crit):
            return decide({"domain_id": "banking77", "state": r["text"],
                           "questions": {"intent": {"type": "choice", "instructions": "Which banking intent?",
                                                    "criteria": crit}}})["answers"]["intent"]
        a0 = ask(base_crit)
        for _ in range(3):
            keys = list(base_crit.keys()); rng.shuffle(keys)
            shuffled = {k: base_crit[k] for k in keys}
            a1 = ask(shuffled)
            total += 1
            flips += int(a1["answer"] != a0["answer"])
            for lab in labels:
                max_dp = max(max_dp, abs(a1["probabilities"][lab] - a0["probabilities"][lab]))
    print(f"H5 flips: {flips}/{total} = {flips/total:.4f}  max|dp|={max_dp:.2e}")

    # cache hit: same request twice
    payload = {"domain_id": "unknown", "state": {"subject": "Charged twice", "body": "duplicate billing"},
               "questions": {"d": {"type": "choice", "instructions": "Which team?",
                                   "criteria": {"billing": "invoices refunds", "technical": "bugs errors"}}}}
    b1 = decide(payload); b2 = decide(payload)
    print(f"cache: first hit={b1.get('cache_hit')} second hit={b2.get('cache_hit')} segments={b2.get('segments')}")
    out = ROOT / "results/phase1server/http_flip_cache.json"
    out.write_text(json.dumps({"flips": flips, "total": total, "max_dp": max_dp,
                               "cache_first": b1.get("cache_hit"), "cache_second": b2.get("cache_hit")}, indent=2))
    print("wrote", out)
finally:
    proc.terminate()
    try: proc.wait(timeout=5)
    except Exception: proc.kill()
