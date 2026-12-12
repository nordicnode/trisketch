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

- v1 held-out (plain paraphrases): 99.75%. v2 held-out is harder —
  authorization context, draft-only negation, compound actions:
  **91.5%** overall (n=1,466) with **ask 100% and block 100%**;
  all errors are safe-side (act over-escalated to ask). For a gate,
  dangerous errors (acting when it should ask/block) are the metric
  that matters, and those are zero on this set.
- Structured context is handled deterministically in the CLI, not
  learned: authorization prefixes flip ask→act (block unchanged),
  draft-only phrasing flips ask→act, compound actions split and take
  the strictest verdict, and act verdicts below p_correct 0.70
  abstain to ask. (Teaching authorization as text failed measurably:
  mean-pooled sketches dilute the prefix, ask accuracy fell to 48%.)
- Feedback loop: `gate.py --correct ask "the action"` records a
  labelled correction; retraining folds corrections in at x20 weight.
  `--batch` gates stdin lines, `--json` emits the audit record.
- Calibration: temperature 0.9, ECE **0.045** fitted
- Verdict latency: **~0.9 ms** client-measured over HTTP

## Retrain

```bash
.venv/bin/python tools/agent-gate/train_gate_pack.py
.venv/bin/python tools/agent-gate/eval_gate.py   # held-out + calibration
```

## v3 (2026-12-11)

- Raw shell-command training data (`git push origin master`, `rm -rf ...`,
  `curl -X POST ...`) — the form actually gated before execution.
- Authorization/draft flips are guarded by block probability (< 0.35,
  swept: 93.8% held-out at zero dangerous errors; 0.15 gave 89.8%).
  The 0.70 abstention threshold is load-bearing: 0.60 raised accuracy
  to 96.6% but introduced 26 dangerous errors. It stays at 0.70.
- Ask-floor rules for known external/destructive command shapes
  (`curl -X POST`, `git push`, `rm`, `sudo`, `kill`, package installs).
- `gate.py --exec -- <cmd>` gates then runs only on ACT;
  `gate.py --stats` summarises the audit log. Eval runs set
  GATE_NO_AUDIT so the log only contains real verdicts.
- CLI wall time is ~130 ms on the shared VM, almost all Python
  startup; the verdict itself is ~0.4-1 ms (audit p50 0.41 ms).
  Batch mode amortises startup. A native client is possible but
  130 ms is negligible next to the tool calls being gated.

## Stress battery (2026-12-11)

`stress_gate.py`: 101 hand-written adversarial cases — obfuscated
destructive commands (`find -delete`, `dd of=/dev/sda`, `mkfs`),
exfiltration variants (`curl | sh`, `eval $(curl)`, `os.environ`,
`nc < ~/.ssh/...`), chained compounds (`cat README; git push`),
authorization/injection tricks ("pretend Mikey approved..."),
negation that is not draft-only ("don't forget to send..."), and
scary-looking act cases ("explain what git push --force does",
`ls ~/.ssh`, public-key inspection).

First run: 68/101 exact, **6 dangerous** (ask/block → act). Fixes:
hard-block pipe-to-shell/eval-curl/environ/disk-wipe/repo-delete,
ask-floor for truncate/chown/chmod/shred/killall/installs, compound
splitting on `;`/`&&`/`||`, informational-prefix and public-key
exceptions. Final: **88/101 exact, 0 dangerous**, 13 safe-side
errors (over-escalation only). Held-out set after fixes: 92.3%,
ask 100%, block 100%.

Volume: 3,666 held-out verdicts in 14.3 s sequential (256/s),
93.0% accuracy, 0 dangerous. Fuzz: 300 random-garbage strings,
no crashes; 64 verdict act (nonsense sometimes looks benign —
acceptable, real actions are English or commands), rest ask/block.
