"""Concurrency check: 8 client threads x 100 pack decisions each."""
import json, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUST = ROOT / "serve/sketch/target/release/trisketch"
PACK = ROOT / "data/packs/banking77.pack.json"
PORT = 8797; BASE = f"http://127.0.0.1:{PORT}"
labels = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
rows = [json.loads(l) for l in open(ROOT / "data/banking77_test.jsonl")][:800]
criteria = {lab: lab.replace("_", " ") for lab in labels}
proc = subprocess.Popen([str(RUST), "serve", str(PACK), f"127.0.0.1:{PORT}"], cwd=ROOT,
                        stderr=subprocess.PIPE, text=True)
try:
    for _ in range(100):
        try:
            with urllib.request.urlopen(BASE + "/healthz", timeout=1) as r:
                if r.status == 200: break
        except Exception: time.sleep(0.05)

    def payload(text):
        return {"domain_id": "banking77", "state": text,
                "questions": {"intent": {"type": "choice", "instructions": "Which banking intent?",
                                         "criteria": criteria}}}
    times = [[] for _ in range(8)]
    errors = []
    def worker(w):
        try:
            for i in range(100):
                t = rows[w * 100 + i]["text"]
                req = urllib.request.Request(BASE + "/v1/decide", data=json.dumps(payload(t)).encode(),
                                             headers={"Content-Type": "application/json"}, method="POST")
                t0 = time.perf_counter()
                with urllib.request.urlopen(req, timeout=30) as r:
                    json.loads(r.read())
                times[w].append((time.perf_counter() - t0) * 1000)
        except Exception as e:
            errors.append(str(e))
    t_start = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(w,)) for w in range(8)]
    for th in threads: th.start()
    for th in threads: th.join()
    wall = time.perf_counter() - t_start
    all_t = np.concatenate(times)
    print(f"errors={errors} wall={wall:.2f}s for 800 req ({800/wall:.0f} req/s) "
          f"p50={np.percentile(all_t,50):.2f}ms p95={np.percentile(all_t,95):.2f}ms p99={np.percentile(all_t,99):.2f}ms")
    out = ROOT / "results/phase1server/http_concurrency.json"
    out.write_text(json.dumps({"n": 800, "threads": 8, "errors": errors,
                               "p50_ms": float(np.percentile(all_t, 50)),
                               "p95_ms": float(np.percentile(all_t, 95)),
                               "p99_ms": float(np.percentile(all_t, 99)),
                               "req_per_s": 800 / wall}, indent=2))
    print("wrote", out)
finally:
    proc.terminate()
    try: proc.wait(timeout=5)
    except Exception: proc.kill()
