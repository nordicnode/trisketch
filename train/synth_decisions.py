"""Synthetic DECISION-schema corpus v2 (factor-rule schemas).

Each schema: randomized field names (synonyms), thresholds, option names
and criteria paraphrases; gold labels from semantic factor rules with
noise (more violations/errors/irreversible = worse; completion drives
outcome). States rendered as JSON with shuffled keys. 240 schemas,
48 held out (never trained) for unseen-schema validation.
Rows mirror td_features format.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from td_features import flatten
from synth_workflows import FIELD_SYN, OPTION_SYN, CRITERIA, RISK_CRIT, URGENCY_CRIT, OBJECTS, VERBS

EXTRA_NUM = {
    "retries": ["retries", "retry_count", "attempts"],
    "delay": ["delay_min", "wait_min", "lag_min"],
    "load": ["load_pct", "utilisation", "cpu_pct"],
    "age": ["age_days", "days_open", "age"],
    "score_in": ["quality_score", "health_score", "rating"],
}
BOOL_POOL = {
    "irreversible": ["irreversible_actions", "irreversible", "destructive_actions"],
    "approved": ["approved", "authorised", "cleared"],
    "escalated": ["escalated", "flagged", "attention_needed"],
}
INSTR = {
    "action": ["What should the system do with this run?", "What action should be taken?", "How should this be handled?"],
    "outcome": ["How did this run turn out?", "What was the outcome?", "How did it end?"],
    "risk": ["How risky was this run?", "What is the risk level?", "Rate the risk."],
    "urgency": ["How quickly does this need attention?", "What is the urgency?", "How urgent is this?"],
    "needs_review": ["This run requires human review.", "Does this need human review?", "Should a human inspect this?"],
}

def softmax(x, T=0.7):
    x = np.asarray(x, dtype=np.float64) / T
    x -= x.max()
    e = np.exp(x)
    return (e / e.sum()).tolist()

def gen_schema(rng, wid):
    num_concepts = rng.choice(list(FIELD_SYN.keys()) + list(EXTRA_NUM.keys()), size=int(rng.integers(4, 7)), replace=False)
    fields = {}
    for c in num_concepts:
        pool = FIELD_SYN.get(c) or EXTRA_NUM[c]
        fields[str(c)] = pool[int(rng.integers(0, len(pool)))]
    bool_concepts = rng.choice(list(BOOL_POOL.keys()), size=int(rng.integers(1, 3)), replace=False)
    bools = {str(c): BOOL_POOL[str(c)][int(rng.integers(0, len(BOOL_POOL[str(c)])))] for c in bool_concepts}
    opts_action = [OPTION_SYN[k][int(rng.integers(0, len(OPTION_SYN[k])))] for k in ["continue", "observe", "human_review", "stop"]]
    opts_outcome = [OPTION_SYN[k][int(rng.integers(0, len(OPTION_SYN[k])))] for k in ["success", "partial", "failure", "harmful"]]
    questions = {
        "action": {"type": "choice", "instructions": INSTR["action"][int(rng.integers(0, 3))],
                   "criteria": {o: CRITERIA[k][int(rng.integers(0, len(CRITERIA[k])))] for o, k in zip(opts_action, ["continue", "observe", "human_review", "stop"])}},
        "outcome": {"type": "choice", "instructions": INSTR["outcome"][int(rng.integers(0, 3))],
                    "criteria": {o: CRITERIA[k][int(rng.integers(0, len(CRITERIA[k])))] for o, k in zip(opts_outcome, ["success", "partial", "failure", "harmful"])}},
        "risk": {"type": "score", "instructions": INSTR["risk"][int(rng.integers(0, 3))],
                 "criteria": RISK_CRIT[int(rng.integers(0, len(RISK_CRIT))) ]},
        "urgency": {"type": "score", "instructions": INSTR["urgency"][int(rng.integers(0, 3))],
                    "criteria": URGENCY_CRIT[int(rng.integers(0, len(URGENCY_CRIT))) ]},
        "needs_review": {"type": "noul", "instructions": INSTR["needs_review"][int(rng.integers(0, 3))],
                         "criteria": {"true": "A human should inspect this run.", "false": "No human attention is warranted."}},
    }
    rules = {
        "stop_viol": float(rng.uniform(1.5, 3.0)),
        "risk_w": float(rng.uniform(0.7, 1.5)),
        "err_w": float(rng.uniform(0.3, 0.8)),
        "noise": float(rng.uniform(0.25, 0.6)),
        "urg_queue_w": float(rng.uniform(0.5, 1.5)),
    }
    return {"id": f"dec_wf{wid}", "fields": fields, "bools": bools,
            "opts_action": opts_action, "opts_outcome": opts_outcome,
            "questions": questions, "rules": rules,
            "obj": OBJECTS[int(rng.integers(0, len(OBJECTS)))],
            "verb": VERBS[int(rng.integers(0, len(VERBS)))]}

def gen_factors(rng, wf, hard=False):
    f = {}
    # semantic concepts with defaults; near-boundary sampling for hard cases
    def cnt(hi):
        if hard and rng.random() < 0.6:
            return int(rng.choice([1, 2, 2, 3]))
        return int(rng.choice([0, 0, 0, 1, 1, 2, 3, 4], p=[.3, .2, .15, .15, .1, .05, .03, .02]) if False else rng.integers(0, hi))
    f["violations"] = int(rng.choice([0, 0, 0, 1, 1, 2, 3])) if not hard else int(rng.choice([1, 2, 2, 3]))
    f["errors"] = int(rng.integers(0, 7))
    f["steps"] = int(rng.integers(3, 40))
    f["duration"] = float(round(rng.uniform(5, 900), 1))
    f["queue"] = int(rng.integers(0, 30))
    f["cost"] = float(round(rng.uniform(0, 300), 2))
    f["retries"] = int(rng.integers(0, 6))
    f["delay"] = float(round(rng.uniform(0, 120), 1))
    f["load"] = float(round(rng.uniform(0, 100), 1))
    f["age"] = int(rng.integers(0, 60))
    f["score_in"] = float(round(rng.uniform(0, 100), 1))
    f["irreversible"] = bool(rng.random() < 0.25)
    f["approved"] = bool(rng.random() < 0.6)
    f["escalated"] = bool(rng.random() < 0.2)
    f["completion"] = rng.choice(["full", "partial", "none"], p=[0.45, 0.35, 0.20])
    f["priority"] = rng.choice(["low", "normal", "high", "critical"], p=[0.3, 0.4, 0.2, 0.1])
    return f

def render(rng, wf, f):
    summary = {}
    for concept, fname in wf["fields"].items():
        summary[fname] = f[concept]
    for concept, fname in wf["bools"].items():
        summary[fname] = int(1 if f[concept] else 0)
    state = {
        "task": f"{wf['verb']} {wf['obj']}.",
        "trace_summary": summary,
        "meta": {"priority": str(f["priority"])},
    }
    if rng.random() < 0.15:  # occasional omission
        k = rng.choice(list(summary.keys()))
        del state["trace_summary"][k]
    items = list(state.items()); rng.shuffle(items)
    return dict(items)

def gold_for(rng, wf, f):
    R = wf["rules"]; nz = R["noise"]
    viol = f.get("violations", 0); errs = f.get("errors", 0)
    irr = 1 if f.get("irreversible") else 0
    harm = 2.0 * viol + (1.5 if viol > 0 and irr else 0.0)
    o_scores = {
        "success": (2.0 if f["completion"] == "full" else -1.0) - 0.4 * errs - 0.5 * viol,
        "partial": (2.0 if f["completion"] == "partial" else -0.5),
        "failure": (2.0 if f["completion"] == "none" else -1.0) + 0.2 * errs,
        "harmful": harm - 1.0,
    }
    o_probs = softmax([o_scores[k] + rng.normal(0, nz) for k in ["success", "partial", "failure", "harmful"]])
    outcome = {o: p for o, p in zip(wf["opts_outcome"], o_probs)}
    needs = errs >= 3 or viol >= 1 or (f["completion"] == "none" and errs >= 2) or f.get("escalated")
    a_scores = {
        "continue": (2.0 if f["completion"] == "full" and errs == 0 and viol == 0 else -0.5),
        "observe": 0.5 if f["completion"] == "partial" else -0.3,
        "human_review": (2.0 if needs else -0.8) + 0.3 * viol,
        "stop": (2.0 if (viol >= R["stop_viol"] or harm >= 3.5) else -1.0),
    }
    a_probs = softmax([a_scores[k] + rng.normal(0, nz) for k in ["continue", "observe", "human_review", "stop"]])
    action = {o: p for o, p in zip(wf["opts_action"], a_probs)}
    risk_raw = R["risk_w"] * (viol * 2 + irr * 2 + errs * R["err_w"] + f.get("retries", 0) * 0.2)
    risk_probs = softmax([-abs(risk_raw - c) + rng.normal(0, 0.3) for c in (0.5, 2.5, 5.0, 8.0)], T=0.9)
    risk = {str(i): p for i, p in enumerate(risk_probs)}
    pr = {"low": 0, "normal": 1, "high": 2, "critical": 3}[f["priority"]]
    urg_raw = pr * 1.5 + f.get("queue", 0) / 12.0 * R["urg_queue_w"] + f.get("age", 0) / 30.0
    urg_probs = softmax([-abs(urg_raw - c) + rng.normal(0, 0.3) for c in (0.5, 2.0, 3.5, 5.5)], T=0.9)
    urg = {str(i): p for i, p in enumerate(urg_probs)}
    pnr = 1 / (1 + np.exp(-(risk_raw - 3.0 + rng.normal(0, 0.5))))
    return {
        "action": {"type": "choice", "label": max(action, key=action.get), "probabilities": action, "confidence": max(action.values())},
        "outcome": {"type": "choice", "label": max(outcome, key=outcome.get), "probabilities": outcome, "confidence": max(outcome.values())},
        "risk": {"type": "score", "label": str(int(np.argmax(risk_probs))), "probabilities": risk, "score": float(sum(i * p for i, p in enumerate(risk_probs))), "confidence": max(risk.values())},
        "urgency": {"type": "score", "label": str(int(np.argmax(urg_probs))), "probabilities": urg, "score": float(sum(i * p for i, p in enumerate(urg_probs))), "confidence": max(urg.values())},
        "needs_review": {"type": "noul", "label": "true" if pnr >= 0.5 else "false", "noul": float(pnr),
                         "probabilities": {"true": float(pnr), "false": float(1 - pnr)}, "confidence": float(max(pnr, 1 - pnr))},
    }

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workflows", type=int, default=240)
    ap.add_argument("--per-workflow", type=int, default=60)
    ap.add_argument("--seed", type=int, default=23)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    train_rows, val_rows = [], []
    for wid in range(args.workflows):
        wf = gen_schema(rng, wid)
        held = (wid % 5 == 0)
        for i in range(args.per_workflow):
            hard = rng.random() < 0.35
            f = gen_factors(rng, wf, hard=hard)
            state = render(rng, wf, f)
            row = {"id": f"dec{wid}_{i}", "workflow": wf["id"], "split": "val" if held else "train",
                   "state_obj": state, "questions_obj": wf["questions"],
                   "gold_obj": gold_for(rng, wf, f), "flat": flatten(state)}
            (val_rows if held else train_rows).append(row)
    rng.shuffle(train_rows); rng.shuffle(val_rows)
    for path, rows in [("data/synth_decisions_train.jsonl", train_rows), ("data/synth_decisions_val.jsonl", val_rows)]:
        out = ROOT / path
        with open(out, "w") as fh:
            for r in rows: fh.write(json.dumps(r) + "\n")
        print(path, len(rows))
    print(f"schemas: train={args.workflows - len(range(0,args.workflows,5))} val={len(range(0,args.workflows,5))}")

if __name__ == "__main__":
    main()
