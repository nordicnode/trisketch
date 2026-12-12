"""Dynamic-mode A/B: tune noul logistic + score cue constants on TD train
dynamic scoring, verify once on TD test. Mirrors serve/sketch/src/server.rs
dynamic path (segment-aware fused scores)."""
import json, sys, itertools
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch, sparse_dot, words_of
from td_features import load_td

ref = ReferenceSketcher()
STOP = set("the a an is are was were does do did has have had will would can could should user customer this that it to of in on for and or if then than what which how when where who why be been being am i you he she they we my your their our me him her them us".split())
NEG = {"not", "no", "never", "without", "cannot", "cant", "wont", "didnt", "doesnt", "isnt", "wasnt", "havent", "hasnt", "neither", "nor"}

def gold_label(g): return max(g["probabilities"], key=lambda k: g["probabilities"][k])

def segments_of(state_obj):
    if isinstance(state_obj, dict) and len(state_obj) > 1:
        return [f"{k}: {json.dumps(v) if isinstance(v,(dict,list)) else v}" for k, v in state_obj.items()]
    return [json.dumps(state_obj)]

def prepare(rows):
    """per question: dict with dense_s, sparse_s, struct_s, names, gold, qtype, state_words, prop"""
    out = []
    flats = [r["flat"] for r in rows]
    D = ref.dense(flats)
    segD = [ref.dense(segments_of(r["state_obj"])) for r in rows]
    for ri, r in enumerate(rows):
        sp = sparse_sketch(r["flat"])
        for qid, q in r["questions_obj"].items():
            crit = q.get("criteria", {})
            if q["type"] == "noul":
                if isinstance(crit, dict) and crit:
                    items = list(crit.items())
                else:
                    items = [("true", q["instructions"]), ("false", f"not {q['instructions']}")]
            elif isinstance(crit, dict) and crit:
                items = list(crit.items())
            elif isinstance(crit, list) and crit:
                items = [(str(i), c) for i, c in enumerate(crit)]
            else:
                items = [(k, k) for k in r["gold_obj"][qid]["probabilities"].keys()]
            names = [n for n, _ in items]
            od = ref.dense([f"{q['instructions']} {n} {d}" for n, d in items])
            dense_s = od @ D[ri]
            sp_s = np.array([sparse_dot(sp, sparse_sketch(f"{q['instructions']} {n} {d}")) for n, d in items])
            if len(segD[ri]) > 1:
                struct_s = (od @ segD[ri].T).max(axis=1)
                fused = 0.6 * dense_s + 0.2 * sp_s + 0.2 * struct_s
            else:
                struct_s = dense_s.copy()
                fused = 0.75 * dense_s + 0.25 * sp_s
            out.append({"type": q["type"], "names": names, "dense": dense_s, "sparse": sp_s,
                        "struct": struct_s, "fused": fused,
                        "gold": gold_label(r["gold_obj"][qid]),
                        "state_text": r["flat"], "instr": q["instructions"],
                        "items": items, "state_words": words_of(r["flat"])})
    return out

def content_words(text):
    return [w for w in words_of(text) if len(w) > 2 and w not in STOP]

def noul_p_old(it):
    # proposition vs negated proposition fused scoring (server pre-fix)
    if it["type"] != "noul": return None
    return None  # handled separately below via items order

def noul_features(it):
    """returns (sim_fused_for_true_option, hitrate, negated) aligned to server logic:
    sim = dynamic_scores for single opt (prop, "") with instr prefix ''."""
    # server dynamic_noul_p: prop text, opts=[(prop,"")] scored with instr=""
    return it

HIGH_CUES = {"today", "immediately", "urgent", "asap", "blocking", "blocked", "cancel", "deadline", "emergency", "now", "outage", "down", "cannot", "cant", "stuck"}
LOW_CUES = {"whenever", "eventually", "minor", "rush", "week", "month", "someday"}

def score_level(name, desc):
    t = f"{name.lower()} {desc.lower()}"
    if any(k in t for k in ["high", "blocking", "urgent", "critical", "severe"]): return 2
    if any(k in t for k in ["low", "can wait", "minor", "whenever"]): return 0
    if any(k in t for k in ["mid", "medium", "soon", "moderate"]): return 1
    return None

def cue_adjust(it, scores, w):
    if w == 0: return scores
    levels = [score_level(n, d) for n, d in it["items"]]
    if 2 not in levels or 0 not in levels: return scores
    words = it["state_words"]
    high = min(3, sum(1 for x in words if x in HIGH_CUES))
    low = min(3, sum(1 for x in words if x in LOW_CUES))
    out = np.array(scores, dtype=float)
    for i, l in enumerate(levels):
        if l == 2: out[i] += (w / 0.07) * (0.07 * high - 0.05 * low) if w != 0.07 else 0.07 * high - 0.05 * low
        elif l == 0: out[i] += (w / 0.07) * (0.07 * low - 0.05 * high) if w != 0.07 else 0.07 * low - 0.05 * high
        # w parameterisation: w is multiplier on current constants
        if l == 2: out[i] = out[i]  # placeholder (already applied scaled below)
    # recompute cleanly with multiplier w (w=1 -> current server constants)
    out = np.array(scores, dtype=float)
    for i, l in enumerate(levels):
        if l == 2: out[i] += w * (0.07 * high - 0.05 * low)
        elif l == 0: out[i] += w * (0.07 * low - 0.05 * high)
    return out

def prop_of(it):
    crit = dict(it["items"])
    if "true" in crit and crit["true"].strip():
        return crit["true"]
    return it["instr"].rstrip("?")

def noul_sim(it, ref):
    """fused score of (prop,"") option as server dynamic_noul_p does."""
    sd, ss = ref.sketch(it["state_text"])
    prop = prop_of(it)
    od = ref.dense([prop])
    dense_s = float((od @ sd)[0])
    sp_s = sparse_dot(ss, sparse_sketch(prop))
    # server dynamic_scores with segments if >1 seg: approximate with fused struct if available
    # it['struct'] corresponds to presented true/false options; for single prop recompute:
    return 0.75 * dense_s + 0.25 * sp_s, prop

def eval_noul(data, params, ref):
    A, C, B, P = params
    correct = total = 0
    for it in data:
        if it["type"] != "noul": continue
        sim, prop = noul_sim(it, ref)
        logit = A * (sim - C)
        kws = content_words(prop)
        if kws:
            sw = it["state_words"]
            hits = sum(1 for k in kws if any(w == k or w.startswith(k) or k.startswith(w) for w in sw))
            logit += B * (hits / len(kws) - 0.5)
            neg = any(sw[i] in NEG and any(n == k or n.startswith(k) or k.startswith(n) for n in sw[i+1:i+4] for k in kws) for i in range(len(sw)))
            if neg: logit -= P
        p = 1 / (1 + np.exp(-logit))
        pred = "true" if p > 0.5 else "false"
        correct += int(pred == it["gold"]); total += 1
    return correct / max(total, 1)

def eval_score(data, w):
    correct = total = 0
    for it in data:
        if it["type"] != "score": continue
        sc = cue_adjust(it, it["fused"], w)
        pred = it["names"][int(np.argmax(sc))]
        correct += int(pred == it["gold"]); total += 1
    return correct / max(total, 1)

print("preparing train...")
tr = prepare(load_td("train"))
print("preparing test...")
te = prepare(load_td("test"))

# baselines on train
def acc_fused(data, typ=None):
    c = t = 0
    for it in data:
        if typ and it["type"] != typ: continue
        # for noul, fused over true/false presented options
        pred = it["names"][int(np.argmax(it["fused"]))]
        c += int(pred == it["gold"]); t += 1
    return c / max(t, 1)

print(f"train fused acc: all={acc_fused(tr):.4f} noul={acc_fused(tr,'noul'):.4f} score={acc_fused(tr,'score'):.4f} choice={acc_fused(tr,'choice'):.4f}")
print(f"test  fused acc: all={acc_fused(te):.4f} noul={acc_fused(te,'noul'):.4f} score={acc_fused(te,'score'):.4f} choice={acc_fused(te,'choice'):.4f}")

# grid tune noul on train
best = None
for A in (3, 5, 7):
    for C in (0.25, 0.3, 0.34, 0.4):
        for B in (0.0, 1.5, 3.0):
            for P in (0.0, 2.0, 4.0):
                a = eval_noul(tr, (A, C, B, P), ref)
                if best is None or a > best[0]: best = (a, (A, C, B, P))
print("best noul params on train:", best)
cur = eval_noul(tr, (5.0, 0.34, 1.5, 4.0), ref)
print(f"current server constants train noul={cur:.4f} test noul={eval_noul(te, (5.0,0.34,1.5,4.0), ref):.4f}")
print(f"tuned params test noul={eval_noul(te, best[1], ref):.4f}")

for w in (0.0, 0.5, 1.0, 2.0):
    print(f"score cue w={w}: train={eval_score(tr, w):.4f} test={eval_score(te, w):.4f}")

# --- fused weight sweep (dense/sparse/struct) on train, verify test ---
def sweep_acc(data, wd, ws, wt):
    c = t = 0
    for it in data:
        sc = wd * it["dense"] + ws * it["sparse"] + wt * it["struct"]
        c += int(it["names"][int(np.argmax(sc))] == it["gold"]); t += 1
    return c / max(t, 1)

sweep_results = []
for wt in (0.0, 0.1, 0.2, 0.3):
    for ws in (0.0, 0.15, 0.25, 0.4):
        wd = 1.0 - wt - ws
        if wd < 0.2: continue
        sweep_results.append((sweep_acc(tr, wd, ws, wt), wd, ws, wt))
sweep_results.sort(reverse=True)
print("top dynamic weights (train):")
for a, wd, ws, wt in sweep_results[:5]:
    print(f"  dense={wd:.2f} sparse={ws:.2f} struct={wt:.2f}: train={a:.4f} test={sweep_acc(te, wd, ws, wt):.4f}")
cur_train = sweep_acc(tr, 0.6, 0.2, 0.2); cur_test = sweep_acc(te, 0.6, 0.2, 0.2)
print(f"current server weights (.6/.2/.2 when segmented): train={cur_train:.4f} test={cur_test:.4f}")
bt = sweep_results[0]
print(f"best-on-train weights verify test: {sweep_acc(te, bt[1], bt[2], bt[3]):.4f}")

res = {"noul_best_train_params": best[1], "noul_best_train_acc": best[0],
       "dynamic_weight_sweep_top5": [{"train": a, "dense": wd, "sparse": ws, "struct": wt, "test": sweep_acc(te, wd, ws, wt)} for a, wd, ws, wt in sweep_results[:5]],
       "dynamic_current_weights": {"train": cur_train, "test": cur_test},
       "noul_tuned_test_acc": eval_noul(te, best[1], ref),
       "noul_current_test_acc": eval_noul(te, (5.0, 0.34, 1.5, 4.0), ref),
       "score_cue": {str(w): {"train": eval_score(tr, w), "test": eval_score(te, w)} for w in (0.0, 0.5, 1.0, 2.0)}}
out = ROOT / "results/phase1server/dynamic_ab.json"
out.write_text(json.dumps(res, indent=2))
print("wrote", out)
