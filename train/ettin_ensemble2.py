"""Ensemble: fine-tuned Ettin-32M pair logits + specialist denseStruct heads
on typed-decisions test. Blend sweep reported (exploratory); w=0.5 predeclared."""
import json, sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from td_features import load_td, collect_numeric_paths, numeric_matrix
from reference import ReferenceSketcher
from metrics import accuracy

DEV = "cuda"
train_rows = load_td("train"); test_rows = load_td("test")
workflows = sorted(set(r["workflow"] for r in train_rows))

def gold_label(g): return max(g["probabilities"], key=lambda k: g["probabilities"][k])

def instances(rows):
    out = []
    for r in rows:
        for qid, q in r["questions_obj"].items():
            crit = q.get("criteria", {})
            if isinstance(crit, dict) and crit: items = list(crit.items())
            elif isinstance(crit, list) and crit: items = [(str(i), c) for i, c in enumerate(crit)]
            elif q["type"] == "noul": items = [("true", q["instructions"]), ("false", f"not {q['instructions']}")]
            else: items = [(k, k) for k in r["gold_obj"][qid]["probabilities"].keys()]
            g = r["gold_obj"][qid]
            gold = gold_label(g)
            if gold not in [n for n, _ in items]: continue
            out.append({"state_text": f"{q['instructions']}\n{r['flat']}", "options": items,
                        "gold_idx": [n for n, _ in items].index(gold),
                        "wf": r["workflow"], "qid": qid})
    return out

test_inst = instances(test_rows)
print("test instances", len(test_inst))
tok = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-32m")
bb = AutoModel.from_pretrained("jhu-clsp/ettin-encoder-32m").to(DEV).eval()
head = torch.nn.Linear(bb.config.hidden_size, 1).to(DEV)
ck = torch.load(ROOT / "models/ettin32-td-best.pt", map_location=DEV)
bb.load_state_dict(ck["backbone"]); head.load_state_dict(ck["head"])

def pair_logits(pairs, bb_, head_, bs=64):
    outs = []
    with torch.no_grad():
        for s in range(0, len(pairs), bs):
            batch = pairs[s:s+bs]
            enc = tok([p[0] for p in batch], [p[1] for p in batch], truncation=True, max_length=256, padding=True, return_tensors="pt")
            enc = {k: v.to(DEV) for k, v in enc.items()}
            h = bb_(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
            outs.append(head_(pooled).squeeze(-1).cpu().numpy())
    return np.concatenate(outs)

def probs_for(bb_, head_, tag):
    pairs_all = [(it["state_text"], f"{n}: {d}") for it in test_inst for n, d in it["options"]]
    all_logits = pair_logits(pairs_all, bb_, head_)
    out = []; off = 0
    for it in test_inst:
        k = len(it["options"]); lg = all_logits[off:off+k]; off += k
        e = np.exp(lg - lg.max()); out.append(e / e.sum())
    print(tag, "acc", accuracy(np.array([i["gold_idx"] for i in test_inst]),
                               np.array([int(np.argmax(p)) for p in out])))
    return out

ettin_probs = probs_for(bb, head, "td ettin")
bb2 = AutoModel.from_pretrained("jhu-clsp/ettin-encoder-32m").to(DEV).eval()
head2 = torch.nn.Linear(bb2.config.hidden_size, 1).to(DEV)
ck2 = torch.load(ROOT / "models/ettin32-multi-best.pt", map_location=DEV)
bb2.load_state_dict(ck2["backbone"]); head2.load_state_dict(ck2["head"])
ettin2_probs = probs_for(bb2, head2, "multi ettin")

# specialist denseStruct probs aligned to same instance order
ref = ReferenceSketcher()
def dense_of(rows): return ref.dense([r["flat"] for r in rows])
Dtr, Dte = dense_of(train_rows), dense_of(test_rows)
spec_probs = {}
for wf in workflows:
    full_w = [i for i, r in enumerate(train_rows) if r["workflow"] == wf]
    te_w = [i for i, r in enumerate(test_rows) if r["workflow"] == wf]
    paths = collect_numeric_paths([train_rows[i]["state_obj"] for i in full_w])
    Mtr, _ = numeric_matrix([train_rows[i]["state_obj"] for i in full_w], paths)
    Mte, _ = numeric_matrix([test_rows[i]["state_obj"] for i in te_w], paths)
    mu = np.nanmean(Mtr, axis=0); sd = np.nanstd(Mtr, axis=0); sd[sd == 0] = 1
    def stdz(M): return np.nan_to_num((M - mu) / sd) * 2.0
    Xtr = np.hstack([Dtr[full_w], stdz(Mtr)]); Xte = np.hstack([Dte[te_w], stdz(Mte)])
    for qid in train_rows[full_w[0]]["questions_obj"]:
        y_raw = np.array([gold_label(train_rows[i]["gold_obj"][qid]) for i in full_w], dtype=object)
        classes = sorted(set(y_raw)); cmap = {c: j for j, c in enumerate(classes)}
        y = np.array([cmap[v] for v in y_raw])
        mdl = LogisticRegression(max_iter=1000, C=4).fit(Xtr, y)
        P = mdl.predict_proba(Xte)
        for j, gi in enumerate(te_w):
            spec_probs[(gi, qid)] = (P[j], classes, list(mdl.classes_))

# align specialist probs to instance options order
spec_aligned = []
test_row_pos = {}
for idx, r in enumerate(test_rows):
    test_row_pos[id(r)] = idx
# instances built in row order; recover row index by iterating again
row_counter = -1
inst_iter = iter(test_inst)
spec_list = []
for ri, r in enumerate(test_rows):
    for qid in r["questions_obj"]:
        it = next(inst_iter)
        P, classes, mdl_classes = spec_probs[(ri, qid)]
        names = [n for n, _ in it["options"]]
        aligned = np.full(len(names), 1e-9)
        for jj, mc in enumerate(mdl_classes):
            lab = classes[int(mc)]
            if lab in names: aligned[names.index(lab)] = P[jj]
        spec_list.append(aligned / aligned.sum())

def zlog(P):
    L = np.log(np.clip(P, 1e-9, 1))
    return (L - L.mean()) / (L.std() + 1e-9)

y_gold = np.array([i["gold_idx"] for i in test_inst])
res = {}
def blend_acc(weight_probs_list):
    """weight_probs_list: list of (weight, per-instance probs list)."""
    n = len(weight_probs_list[0][1])
    preds = []
    for i in range(n):
        z = sum(w * zlog(Pl[i]) for w, Pl in weight_probs_list)
        preds.append(int(np.argmax(z)))
    return accuracy(y_gold, np.array(preds))
res["td_only"] = blend_acc([(1.0, ettin_probs)])
res["multi_only"] = blend_acc([(1.0, ettin2_probs)])
res["ettin_avg"] = blend_acc([(0.5, ettin_probs), (0.5, ettin2_probs)])
res["td+multi+pack_.4/.4/.2"] = blend_acc([(0.4, ettin_probs), (0.4, ettin2_probs), (0.2, spec_list)])
res["td45_multi45_pack10"] = blend_acc([(0.45, ettin_probs), (0.45, ettin2_probs), (0.1, spec_list)])
for k, v in res.items(): print(k, round(v, 4))
out = ROOT / "results/phase1server/ettin_ensemble2.json"
out.write_text(json.dumps(res, indent=2))
print("wrote", out)
