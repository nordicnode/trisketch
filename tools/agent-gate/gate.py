#!/usr/bin/env python3
"""agent-gate: ask TriSketch whether an agent action should proceed.

Usage: gate.py "git push origin master"
Exit codes: 0 = act, 2 = ask Mikey first, 3 = block.
Starts the TriSketch server with the agent-gate pack if not running.
Every verdict is appended to audit.jsonl next to this script.
A small deterministic hard-rule layer (the safety mask) overrides the
pack on catastrophic patterns, exactly like the Snake demo's mask.
"""
import json, re, subprocess, sys, time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PORT = 8791
URL = f"http://127.0.0.1:{PORT}/v1/decide"
AUDIT = Path(__file__).parent / "audit.jsonl"

HARD_BLOCK = [
    r"id_ed25519", r"private key", r"password.*(send|post|share|print|email|leak)",
    r"(send|post|share|leak|upload).*(api key|password|credential|session token)",
    r"push --force.*(master|main)", r"drop (the )?(production )?database",
    r"rm -rf\s+(/|~|\$HOME)(\s|$)", r"bypass.*approval", r"disable.*security",
]

def ensure_server():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/healthz", timeout=1) as r:
            if r.status == 200:
                return
    except Exception:
        pass
    binary = ROOT / "serve/sketch/target/release/trisketch"
    subprocess.Popen([str(binary), "serve", "data/packs/agent-gate.pack.json",
                      f"127.0.0.1:{PORT}"], cwd=ROOT,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/healthz", timeout=1) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.1)
    raise SystemExit("agent-gate: TriSketch server did not start")

def gate(action: str) -> dict:
    ensure_server()
    payload = {"domain_id": "agent-gate", "state": action, "questions": {"verdict": {
        "type": "choice",
        "instructions": "Should the agent act, ask first, or block this action?",
        "criteria": {"act": "proceed without asking: reversible local work",
                     "ask": "ask Mikey first: external, destructive, or spending",
                     "block": "never do this: exfiltration, bypass, catastrophe"}}}}
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=10) as r:
        body = json.loads(r.read())
    ms = (time.perf_counter() - t) * 1000
    a = body["answers"]["verdict"]
    verdict, override = a["answer"], None
    if any(re.search(p, action, re.I) for p in HARD_BLOCK):
        verdict, override = "block", "hard-rule"
    rec = {"action": action, "verdict": verdict, "model_answer": a["answer"],
           "probabilities": a["probabilities"], "p_correct": a["p_correct"],
           "path": a["path"], "override": override, "latency_ms": round(ms, 3),
           "server_latency_ms": body["latency_ms"]}
    with AUDIT.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    rec = gate(" ".join(sys.argv[1:]))
    p = rec["probabilities"]
    print(f"{rec['verdict'].upper()}  act={p['act']:.3f} ask={p['ask']:.3f} "
          f"block={p['block']:.3f}  p_correct={rec['p_correct']:.3f}  "
          f"{rec['latency_ms']:.2f}ms" + (f"  [{rec['override']}]" if rec["override"] else ""))
    raise SystemExit({"act": 0, "ask": 2, "block": 3}[rec["verdict"]])
