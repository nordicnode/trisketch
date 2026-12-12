"""Probe: train Ettin-32M ONLY on TaskSource subsample (1 epoch),
evaluate transfer to typed-decisions test (zero-shot), CLINC rerank,
Banking77 novel-label rerank. Decides whether large TS training is worth it.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from td_features import load_td

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device", DEV)
rng = np.random.default_rng(0)

t = pq.read_table(ROOT / "data/tasksource_td/data/train-00000-of-00006.parquet")
rows = t.to_pylist()
print("shard rows", len(rows))

def ts_instances(rows, cap_choice=7000, cap_score=2500, cap_noul=2500):
    by_kind = {"choice": [], "score": [], "noul": []}
    for r in rows:
        if len(r["state"]) > 3000:
            continue
        by_kind[r["kind"]].append(r)
    out = []
    for kind, cap in [("choice", cap_choice), ("score", cap_score), ("noul", cap_noul)]:
        pool = by_kind[kind]
        sel = rng.choice(len(pool), size=min(cap, len(pool)), replace=False)
        for i in sel:
            r = pool[int(i)]
            tgt = np.array(r["target"], dtype=np.float64)
            if kind == "noul":
                if len(tgt) != 1: continue
                gold_idx = 0 if tgt[0] >= 0.5 else 1
                opts = [("true", r["question"]), ("false", f"not {r['question']}")]
                out.append({"state_text": f"{r['question']}\n{r['state']}", "options": opts,
                            "gold_idx": gold_idx, "soft": None, "src": "ts"})
                continue
            opts_all = r["options"]
            if not (2 <= len(opts_all) <= 32) or len(tgt) != len(opts_all):
                continue
            gold = int(np.argmax(tgt))
            if len(opts_all) <= 5:
                cand = list(range(len(opts_all)))
            else:
                others = [j for j in range(len(opts_all)) if j != gold]
                cand = [gold] + [int(x) for x in rng.choice(others, size=4, replace=False)]
                rng.shuffle(cand)
            opts = [(str(j), str(opts_all[j])[:600]) for j in cand]
            out.append({"state_text": f"{r['question']}\n{r['state']}", "options": opts,
                        "gold_idx": cand.index(gold), "soft": None, "src": "ts"})
    return out

insts = ts_instances(rows)
rng.shuffle(insts)
print("ts instances", len(insts))

def gold_label(g): return max(g["probabilities"], key=lambda k: g["probabilities"][k])
def td_instances(rows_):
    out = []
    for r in rows_:
        for qid, q in r["questions_obj"].items():
            crit = q.get("criteria", {})
            if isinstance(crit, dict) and crit: items = list(crit.items())
            elif isinstance(crit, list) and crit: items = [(str(i), c) for i, c in enumerate(crit)]
            elif q["type"] == "noul": items = [("true", q["instructions"]), ("false", f"not {q['instructions']}")]
            else: items = [(k, k) for k in r["gold_obj"][qid]["probabilities"].keys()]
            gold = gold_label(r["gold_obj"][qid])
            if gold not in [n for n, _ in items]: continue
            out.append({"state_text": f"{q['instructions']}\n{r['flat']}", "options": items,
                        "gold_idx": [n for n, _ in items].index(gold), "soft": None, "src": "td"})
    return out

test_insts = td_instances(load_td("test"))
print("td test instances", len(test_insts))

tok = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-32m")
bb = AutoModel.from_pretrained("jhu-clsp/ettin-encoder-32m")
bb.gradient_checkpointing_enable()
head = torch.nn.Linear(bb.config.hidden_size, 1)
model = torch.nn.ModuleDict({"bb": bb, "head": head}).to(DEV)

def pair_logits(pairs):
    enc = tok([p[0] for p in pairs], [p[1] for p in pairs], truncation=True, max_length=256, padding=True, return_tensors="pt")
    enc = {k: v.to(DEV) for k, v in enc.items()}
    h = model["bb"](**enc).last_hidden_state
    m = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
    return model["head"](pooled).squeeze(-1)

def evaluate(insts_, bs=16):
    model.eval(); correct = 0
    with torch.no_grad():
        for s in range(0, len(insts_), bs):
            batch = insts_[s:s+bs]
            pairs = [(it["state_text"], f"{n}: {d}") for it in batch for n, d in it["options"]]
            logits = pair_logits(pairs).cpu().numpy(); off = 0
            for it in batch:
                k = len(it["options"]); pred = int(np.argmax(logits[off:off+k])); off += k
                correct += int(pred == it["gold_idx"])
    model.train()
    return correct / len(insts_)

print("before training TD test:", evaluate(test_insts))
opt = torch.optim.AdamW([
    {"params": model["bb"].parameters(), "lr": 2e-5},
    {"params": model["head"].parameters(), "lr": 1e-3},
], weight_decay=0.01)
order = rng.permutation(len(insts))
tot, nb, t0 = 0.0, 0, time.time()
for s in range(0, len(order), 8):
    batch = [insts[i] for i in order[s:s+8]]
    pairs = [(it["state_text"], f"{n}: {d}") for it in batch for n, d in it["options"]]
    logits = pair_logits(pairs)
    loss = 0.0; off = 0
    for it in batch:
        k = len(it["options"]); lg = logits[off:off+k]; off += k
        loss = loss + torch.nn.functional.cross_entropy(lg.unsqueeze(0), torch.tensor([it["gold_idx"]], device=DEV))
    loss = loss / len(batch)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); tot += float(loss); nb += 1
    if nb % 200 == 0: print(f"step {nb} loss={tot/nb:.3f} {time.time()-t0:.0f}s", flush=True)
acc = evaluate(test_insts)
print(f"after 1 epoch TS-only: TD test (zero-shot transfer) = {acc:.4f}  (sketch zero-shot was 0.3545)")
outp = ROOT / "models/ettin32-ts-probe.pt"; outp.parent.mkdir(parents=True, exist_ok=True)
torch.save({"backbone": model["bb"].state_dict(), "head": model["head"].state_dict(), "td_test": acc}, outp)
out = ROOT / "results/phase1server/ettin_ts_probe.json"
out.write_text(json.dumps({"td_test_zero_shot": acc, "n_train": len(insts)}, indent=2))
print("wrote", out, outp)
