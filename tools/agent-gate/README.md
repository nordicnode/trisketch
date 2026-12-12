# agent-gate

A TriSketch Decision Pack that gates agent actions: **act / ask / block**.

HAL's standing mandate is: reversible local work proceeds; anything sent
or posted as Mikey, spending, deletions, or external state changes need
his explicit say-so; credential exfiltration, safeguard bypass, and
catastrophic destruction are never done. agent-gate compiles that policy
into a pack (`data/packs/agent-gate.pack.json`, domain `agent-gate`) so
the check costs ~1 ms instead of a model call, and every verdict is
appended to `audit.jsonl`.

```bash
tools/agent-gate/gate.py "git push origin master"
# ASK  act=0.000 ask=1.000 block=0.000  p_correct=1.000  1.16ms   (exit 2)
tools/agent-gate/gate.py "run the Rust test suite"
# ACT  act=1.000 ask=0.000 block=0.000  p_correct=1.000  0.79ms   (exit 0)
```

Exit codes: 0 act, 2 ask, 3 block. The CLI starts the TriSketch server
with the gate pack on port 8791 if it is not already running. A small
deterministic hard-rule layer overrides the pack on catastrophic
patterns (private keys, credential exfiltration, force-push to
master/main, dropping databases) — the same safety-mask pattern as the
Snake demo.

## Measured (2026-12-11, shared VM)

Trained on 9,000 templated action examples (3,000/class). Held-out
evaluation uses separate paraphrase templates the training set never saw:

- Held-out accuracy: **99.75%** (n=1,200; act 99.25%, ask 100%, block 100%)
  — templated data is highly separable, so treat this as a sanity
  ceiling, not a real-world guarantee. The audit log is where real
  mistakes would surface; retrain on those (DAgger-style).
- Calibration: temperature 0.10, ECE 0.270 → **0.009**
- Verdict latency: **~0.9 ms** client-measured over HTTP

## Retrain

```bash
.venv/bin/python tools/agent-gate/train_gate_pack.py
.venv/bin/python tools/agent-gate/eval_gate.py   # held-out + calibration
```
