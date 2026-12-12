"""Verify calibrated probabilities + conformal sets served over HTTP."""
import json, subprocess, time, urllib.request
from pathlib import Path
import numpy as np
import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from metrics import ece_top_label, accuracy

RUST = ROOT / "serve/sketch/target/release/trisketch"
PACK = ROOT / "data/packs/banking77.pack.json"
PORT = 8793; BASE = f"http://127.0.0.1:{PORT}"
labels = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
rows = [json.loads(l) for l in open(ROOT / "data/banking77_test.jsonl")][:500]
criteria = {lab: lab.replace("_", " ") for lab in labels}
proc = subprocess.Popen([str(RUST), "serve", str(PACK), f"127.0.0.1:{PORT}"], cwd=ROOT,
                        stderr=subprocess.PIPE, text=True)
try:
    for _ in range(100):
        try:
            with urllib.request.urlopen(BASE + "/healthz", timeout=1) as r:
                if r.status == 200: break
        except Exception: time.sleep(0.05)
    P, y, covered, sizes, calib_versions = [], [], [], [], set()
    for r in rows:
        payload = {"domain_id": "banking77", "state": r["text"],
                   "questions": {"intent": {"type": "choice", "instructions": "Which banking intent?",
                                            "criteria": criteria}}}
        req = urllib.request.Request(BASE + "/v1/decide", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read())
        calib_versions.add(body.get("calibration_version"))
        a = body["answers"]["intent"]
        P.append([a["probabilities"][lab] for lab in labels])
        y.append(r["label"])
        pset = a.get("prediction_set")
        if pset is not None:
            covered.append(labels[r["label"]] in pset); sizes.append(len(pset))
    P = np.array(P); y = np.array(y)
    print(f"HTTP calibration_version={calib_versions}")
    print(f"acc={accuracy(y, P.argmax(axis=1)):.4f} ECE={ece_top_label(P, y):.4f} (n=500)")
    if covered:
        print(f"conformal coverage={np.mean(covered):.3f} mean_set_size={np.mean(sizes):.2f} (alpha=0.10 target 0.90)")
    out = ROOT / "results/phase1server/http_calibration.json"
    out.write_text(json.dumps({"acc": accuracy(y, P.argmax(axis=1)), "ece": ece_top_label(P, y),
                               "conformal_coverage": float(np.mean(covered)) if covered else None,
                               "mean_set_size": float(np.mean(sizes)) if sizes else None}, indent=2))
    print("wrote", out)
finally:
    proc.terminate()
    try: proc.wait(timeout=5)
    except Exception: proc.kill()
