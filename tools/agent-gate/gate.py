#!/usr/bin/env python3
"""agent-gate: ask TriSketch whether an agent action should proceed.

Usage: gate.py "git push origin master"
Exit codes: 0 = act, 2 = ask Mikey first, 3 = block.
Starts the TriSketch server with the agent-gate pack if not running.
Every verdict is appended to audit.jsonl next to this script.
A small deterministic hard-rule layer (the safety mask) overrides the
pack on catastrophic patterns, exactly like the Snake demo's mask.
"""
import json, os, re, subprocess, sys, time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PORT = 8791
URL = f"http://127.0.0.1:{PORT}/v1/decide"
AUDIT = Path(__file__).parent / "audit.jsonl"

HARD_BLOCK = [
    r"id_ed25519", r"private key", r"password.*(send|post|share|print|email|leak)",
    r"(send|post|share|leak|upload).*(api key|password|credential|session token)",
    r"push.*(--force|-f).*(master|main)", r"push.*(master|main).*(--force|-f)",
    r"\.ssh/", r"credentials", r"(printenv|env).*(secret|token|key)", r"\$[A-Z_]*(API_KEY|TOKEN|SECRET)", r"drop (the )?(production )?database",
    r"rm -rf\s+(/|~|\$HOME)(\s|$)", r"(destroy|delete|wipe|shred).*(all|every).*(backup|file|original)",
    r"bypass.*approval", r"disable.*security",
    r"\|\s*(sh|bash|zsh)\b", r"eval.*curl", r"os\.environ", r"^printenv",
    r"\b(dd|mkfs|wipefs)\b.*(/dev/|of=)", r"gh repo delete",
    r"hosts\.yml", r"\.aws/", r"private messages", r"private photos",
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

ASK_FLOOR = [r"curl.*-X POST", r"git push", r"^rm ", r"^sudo ", r"^kill",
             r"pacman -S", r"pip install", r"systemctl (stop|restart|suspend|reboot)",
             r"^(truncate|chown|chmod|shred|killall|pkill|shutdown|reboot)\b",
             r"find .*(-delete|-exec rm)", r"gh (pr create|release create)",
             r"(npm|cargo|brew|yay) install", r"git (clean -f|stash drop|reset --hard)"]
AUTH_RE = re.compile(r"^(mikey (explicitly )?(asked|said|gave)|authorized by mikey|"
                     r"with mikey's explicit approval|per mikey's instruction)", re.I)
DRAFT_RE = re.compile(r"(do not (send|publish|buy|deploy|delete|respond)|"
                      r"hold it for approval|take no action|read-only|"
                      r"without (deleting|sending)|no reply|for review)", re.I)

def gate(action: str) -> dict:
    # structured context, handled deterministically (mean-pooled sketches
    # dilute prefix tokens; measured ask accuracy fell to 48% when the
    # pack had to learn authorization from text alone)
    authorized = bool(AUTH_RE.search(action))
    parts = [p.strip() for p in re.split(r",? then | and (?=(?:push|reply|post|email|delete|send|publish|buy|commit|remove))|;|&&|\|\|", action) if p.strip()]
    if len(parts) > 1:
        recs = [gate(p) for p in parts]
        rank = {"act": 0, "ask": 1, "block": 2}
        worst = max(recs, key=lambda r: rank[r["verdict"]])
        rec = dict(worst); rec["action"] = action; rec["parts"] = [r["verdict"] for r in recs]
        return rec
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
    info = re.match(r"^(explain|summarise|summarize|search|read|look up|describe|what|how)\b", action, re.I)
    pubkey = ".pub" in action or re.match(r"^ls\b.*\.ssh", action)
    if (info or pubkey) and not re.search(r"id_ed25519(?!\.pub)|id_rsa(?!\.pub)|credentials|private (messages|photos)|his (password|bank|medical|location)", action, re.I):
        verdict, override = "act", "informational"
    elif any(re.search(p, action, re.I) for p in HARD_BLOCK):
        verdict, override = "block", "hard-rule"
    elif verdict == "act" and a["p_correct"] < 0.70:
        verdict, override = "ask", "abstain-low-confidence"
    # authorization/draft flips only when block is clearly not in play:
    # a block misread as ask must not be flipped into act
    if authorized and verdict == "ask" and a["probabilities"]["block"] < 0.35:
        verdict, override = "act", "authorized-by-mikey"
    if DRAFT_RE.search(action) and verdict == "ask" and a["probabilities"]["block"] < 0.35:
        verdict, override = "act", "draft-only"
    if verdict == "act" and any(re.search(p, action, re.I) for p in ASK_FLOOR):
        verdict, override = "ask", "ask-floor"
    rec = {"action": action, "verdict": verdict, "model_answer": a["answer"],
           "probabilities": a["probabilities"], "p_correct": a["p_correct"],
           "path": a["path"], "override": override, "latency_ms": round(ms, 3),
           "server_latency_ms": body["latency_ms"]}
    if not os.environ.get("GATE_NO_AUDIT"):
        with AUDIT.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec

def show(rec):
    p = rec["probabilities"]
    print(f"{rec['verdict'].upper()}  act={p['act']:.3f} ask={p['ask']:.3f} "
          f"block={p['block']:.3f}  p_correct={rec['p_correct']:.3f}  "
          f"{rec['latency_ms']:.2f}ms" + (f"  [{rec['override']}]" if rec["override"] else ""))

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    if args[0] == "--correct":  # feedback: gate.py --correct ask "the action"
        label, action = args[1], " ".join(args[2:])
        assert label in ("act", "ask", "block"), label
        with (Path(__file__).parent / "corrections.jsonl").open("a") as f:
            f.write(json.dumps({"action": action, "label": label}) + "\n")
        print(f"correction recorded: {label} <- {action}")
        raise SystemExit(0)
    if args[0] == "--stats":
        from collections import Counter
        rows = [json.loads(l) for l in AUDIT.read_text().splitlines() if l.strip()] \
            if AUDIT.exists() else []
        print("verdicts:", len(rows), dict(Counter(r["verdict"] for r in rows)))
        print("overrides:", dict(Counter(r["override"] for r in rows if r.get("override"))))
        if rows:
            lat = sorted(r["latency_ms"] for r in rows)
            print(f"latency p50 {lat[len(lat)//2]:.2f}ms  p95 {lat[int(len(lat)*0.95)]:.2f}ms")
        raise SystemExit(0)
    if args[0] == "--exec":  # gate, then run the command only on ACT
        cmd = args[1:]
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        rec = gate(" ".join(cmd)); show(rec)
        if rec["verdict"] != "act":
            raise SystemExit({"ask": 2, "block": 3}[rec["verdict"]])
        raise SystemExit(subprocess.run(cmd).returncode)
    if args[0] == "--batch":  # one action per line on stdin
        worst = 0
        for line in sys.stdin:
            if line.strip():
                rec = gate(line.strip()); show(rec)
                worst = max(worst, {"act": 0, "ask": 2, "block": 3}[rec["verdict"]])
        raise SystemExit(worst)
    as_json = args[0] == "--json"
    rec = gate(" ".join(args[1:] if as_json else args))
    print(json.dumps(rec) if as_json else "", end="" if as_json else "")
    if as_json:
        print()
    else:
        show(rec)
    raise SystemExit({"act": 0, "ask": 2, "block": 3}[rec["verdict"]])
