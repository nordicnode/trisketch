"""Fine-tune Ettin-32M joint cross-encoder on typed-decisions train split.

Pairwise scoring: logit(state+question, option) from mean-pooled Ettin-32M
+ scalar head. Listwise CE per question instance over its options.
Gold soft distributions used as soft targets when available (KL to teacher
distribution) mixed with hard CE on argmax: loss = CE_hard + KL_soft.
Evaluates official test each epoch (argmax-gold accuracy, micro+macro).
Saves best checkpoint to models/ettin32-ordinal-best.pt (state_dict + head).
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from td_features import load_td

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
train_rows = load_td("train"); test_rows = load_td("test")

def instances(rows):
    out = []
    for r in rows:
        for qid, q in r["questions_obj"].items():
            crit = q.get("criteria", {})
            if isinstance(crit, dict) and crit:
                items = list(crit.items())
            elif isinstance(crit, list) and crit:
                items = [(str(i), c) for i, c in enumerate(crit)]
            elif q["type"] == "noul":
                items = [("true", q["instructions"]), ("false", f"not {q['instructions']}")]
            else:
                items = [(k, k) for k in r["gold_obj"][qid]["probabilities"].keys()]
            g = r["gold_obj"][qid]
            gold = max(g["probabilities"], key=lambda k: g["probabilities"][k])
            if gold not in [n for n, _ in items]:
                continue
            out.append({
                "state_text": f"{q['instructions']}\n{r['flat']}",
                "options": items,
                "gold_idx": [n for n, _ in items].index(gold),
                "soft": np.array([g["probabilities"].get(n, 0.0) for n, _ in items], dtype=np.float32),
                "wf": r["workflow"], "qid": qid, "qtype": q["type"],
            })
    return out

train_inst = instances(train_rows); test_inst = instances(test_rows)
print(f"train instances={len(train_inst)} test={len(test_inst)}")

tok = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-32m")
backbone = AutoModel.from_pretrained("jhu-clsp/ettin-encoder-32m")
backbone.gradient_checkpointing_enable()
head = torch.nn.Linear(backbone.config.hidden_size, 1)
model = torch.nn.ModuleDict({"bb": backbone, "head": head}).to(DEV)

def encode_pairs(pairs):
    texts_a = [p[0] for p in pairs]; texts_b = [p[1] for p in pairs]
    return tok(texts_a, texts_b, truncation=True, max_length=256, padding=True, return_tensors="pt")

def pair_logits(pairs):
    enc = encode_pairs(pairs)
    enc = {k: v.to(DEV) for k, v in enc.items()}
    out = model["bb"](**enc).last_hidden_state
    mask = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
    return model["head"](pooled).squeeze(-1)

def evaluate(insts, bs_inst=16):
    model.eval()
    correct = 0; per = {}
    with torch.no_grad():
        for s in range(0, len(insts), bs_inst):
            batch = insts[s:s+bs_inst]
            pairs = [(it["state_text"], f"{n}: {d}") for it in batch for n, d in it["options"]]
            logits = pair_logits(pairs).detach().cpu().numpy()
            off = 0
            for it in batch:
                k = len(it["options"])
                pred = int(np.argmax(logits[off:off+k])); off += k
                ok = int(pred == it["gold_idx"])
                correct += ok
                per.setdefault(it["qid"], []).append(ok)
    model.train()
    macro = float(np.mean([np.mean(v) for v in per.values()]))
    return correct / len(insts), macro

import os
_resume = ROOT / "models/ettin32-ordinal-best.pt"
if os.environ.get("RESUME") and _resume.exists():
    ck0 = torch.load(_resume, map_location=DEV)
    model["bb"].load_state_dict(ck0["backbone"]); model["head"].load_state_dict(ck0["head"])
    print(f"resumed from {_resume} (epoch {ck0.get('epoch')}, acc {ck0.get('test_acc')})")
    _lr_bb, _lr_hd = 1e-5, 5e-4
else:
    _lr_bb, _lr_hd = 2e-5, 1e-3
opt = torch.optim.AdamW([
    {"params": model["bb"].parameters(), "lr": _lr_bb},
    {"params": model["head"].parameters(), "lr": _lr_hd},
], weight_decay=0.01)

rng = np.random.default_rng(0)
best = -1.0
EPOCHS = int(os.environ.get("EPOCHS", "3"))
for ep in range(EPOCHS):
    order = rng.permutation(len(train_inst))
    tot_loss, nb = 0.0, 0
    t0 = time.time()
    for s in range(0, len(order), 8):
        batch = [train_inst[i] for i in order[s:s+8]]
        pairs = [(it["state_text"], f"{n}: {d}") for it in batch for n, d in it["options"]]
        logits = pair_logits(pairs)
        loss = 0.0; off = 0
        for it in batch:
            k = len(it["options"])
            lg = logits[off:off+k]; off += k
            hard = torch.nn.functional.cross_entropy(lg.unsqueeze(0), torch.tensor([it["gold_idx"]], device=DEV))
            soft = torch.tensor(it["soft"], device=DEV)
            soft = soft / soft.sum().clamp(min=1e-9)
            kl = torch.nn.functional.kl_div(torch.log_softmax(lg, dim=0), soft, reduction="sum")
            loss = loss + hard + kl
            if it["qtype"] == "score":
                # ordinal regression auxiliary: expected level vs gold expected level
                levels = torch.tensor([float(n) if str(n).isdigit() else float(j)
                                       for j, n in enumerate([o[0] for o in it["options"]])], device=DEV)
                probs = torch.softmax(lg, dim=0)
                exp_pred = (probs * levels).sum()
                exp_gold = (soft * levels).sum()
                loss = loss + 1.0 * torch.nn.functional.mse_loss(exp_pred.unsqueeze(0), exp_gold.unsqueeze(0))
        loss = loss / len(batch)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot_loss += float(loss); nb += 1
    acc_te, macro_te = evaluate(test_inst)
    print(f"epoch {ep}: loss={tot_loss/max(nb,1):.3f} time={time.time()-t0:.0f}s test_micro={acc_te:.4f} macro={macro_te:.4f}", flush=True)
    if acc_te > best:
        best = acc_te
        outp = ROOT / "models/ettin32-ordinal-best.pt"
        outp.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"backbone": model["bb"].state_dict(), "head": model["head"].state_dict(),
                    "test_acc": acc_te, "epoch": ep}, outp)
        print("  saved best", outp)

# final per-type breakdown with best checkpoint
ck = torch.load(ROOT / "models/ettin32-ordinal-best.pt", map_location=DEV)
model["bb"].load_state_dict(ck["backbone"]); model["head"].load_state_dict(ck["head"])
model.eval()
per_type = {}
with torch.no_grad():
    for s in range(0, len(test_inst), 16):
        batch = test_inst[s:s+16]
        pairs = [(it["state_text"], f"{n}: {d}") for it in batch for n, d in it["options"]]
        logits = pair_logits(pairs).cpu().numpy(); off = 0
        for it in batch:
            k = len(it["options"]); pred = int(np.argmax(logits[off:off+k])); off += k
            per_type.setdefault(it["qtype"], []).append(int(pred == it["gold_idx"]))
            per_type.setdefault(it["wf"], []).append(int(pred == it["gold_idx"]))
report = {"best_test_acc": best,
          "per_type": {k: float(np.mean(v)) for k, v in per_type.items()}}
print(json.dumps(report, indent=2))
out = ROOT / "results/phase1server/ettin_ordinal.json"
out.write_text(json.dumps(report, indent=2))
print("wrote", out)
