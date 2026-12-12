"""Synthetic-workflow Ettin training + transfer evaluation.

Arm A: train on synthetic only (EPOCHS_SYNTH), eval TD test zero-shot.
Then transfer: CLINC rerank@10 + Banking novel-20 rerank@10 (sketch candidates).
Arm B (TRAIN_TD_EPOCHS>0): continue on TD train, eval TD test.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from td_features import load_td
from reference import ReferenceSketcher
from metrics import accuracy

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device", DEV)
rng = np.random.default_rng(0)

def gold_label(g): return max(g["probabilities"], key=lambda k: g["probabilities"][k])

def build_instances(rows, soft=True):
    out = []
    for r in rows:
        for qid, q in r["questions_obj"].items():
            crit = q.get("criteria", {})
            if isinstance(crit, dict) and crit: items = list(crit.items())
            elif isinstance(crit, list) and crit: items = [(str(i), c) for i, c in enumerate(crit)]
            elif q["type"] == "noul": items = [("true", q["instructions"]), ("false", f"not {q['instructions']}")]
            else: items = [(k, k) for k in r["gold_obj"][qid]["probabilities"].keys()]
            gold = gold_label(r["gold_obj"][qid])
            if gold not in [n for n, _ in items]: continue
            out.append({"state_text": f"{q['instructions']}\n{r['flat']}", "options": items,
                        "gold_idx": [n for n, _ in items].index(gold),
                        "soft": np.array([r["gold_obj"][qid]["probabilities"].get(n, 0.0) for n, _ in items], dtype=np.float32) if soft else None,
                        "wf": r["workflow"], "qid": qid})
    return out

synth_rows = [json.loads(l) for l in open(ROOT / "data/synth_decisions_train.jsonl")]
val_rows = [json.loads(l) for l in open(ROOT / "data/synth_decisions_val.jsonl")]
td_train = load_td("train"); td_test = load_td("test")
synth_inst = build_instances(synth_rows)
synth_val_inst = build_instances(val_rows)
print(f"schema val instances={len(synth_val_inst)}")
td_inst = build_instances(td_train)
td_test_inst = build_instances(td_test)
print(f"synth inst={len(synth_inst)} td train={len(td_inst)} td test={len(td_test_inst)}")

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

if os.environ.get("INIT_CKPT"):
    _ck = torch.load(os.environ["INIT_CKPT"], map_location=DEV)
    model["bb"].load_state_dict(_ck["backbone"]); model["head"].load_state_dict(_ck["head"])
    print("init from", os.environ["INIT_CKPT"])

def train_epochs(insts_, epochs, lr_bb, lr_hd, tag):
    if epochs == 0:
        return evaluate(td_test_inst)
    opt = torch.optim.AdamW([
        {"params": model["bb"].parameters(), "lr": lr_bb},
        {"params": model["head"].parameters(), "lr": lr_hd},
    ], weight_decay=0.01)
    for ep in range(epochs):
        order = rng.permutation(len(insts_))
        tot, nb, t0 = 0.0, 0, time.time()
        for s in range(0, len(order), 8):
            batch = [insts_[i] for i in order[s:s+8]]
            pairs = [(it["state_text"], f"{n}: {d}") for it in batch for n, d in it["options"]]
            logits = pair_logits(pairs)
            loss = 0.0; off = 0
            for it in batch:
                k = len(it["options"]); lg = logits[off:off+k]; off += k
                hard = torch.nn.functional.cross_entropy(lg.unsqueeze(0), torch.tensor([it["gold_idx"]], device=DEV))
                if it["soft"] is not None:
                    soft = torch.tensor(it["soft"], device=DEV); soft = soft / soft.sum().clamp(min=1e-9)
                    loss = loss + hard + torch.nn.functional.kl_div(torch.log_softmax(lg, dim=0), soft, reduction="sum")
                else:
                    loss = loss + hard
            loss = loss / len(batch)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += float(loss); nb += 1
        acc = evaluate(td_test_inst)
        vacc = evaluate(synth_val_inst)
        print(f"{tag} epoch {ep}: loss={tot/max(nb,1):.3f} time={time.time()-t0:.0f}s TDtest={acc:.4f} SCHEMA_VAL={vacc:.4f}", flush=True)
    return acc

def transfer_evals(tag):
    ref = ReferenceSketcher()
    def rerank(texts, y, label_names, topk=10):
        E = ref.dense(texts); O = ref.dense([l.replace("_", " ") for l in label_names])
        S = E @ O.T
        cand = np.argpartition(-S, topk, axis=1)[:, :topk]
        pairs = [(f"Intent classification\n{texts[i]}", f"{label_names[c]}: {label_names[c].replace('_',' ')}")
                 for i in range(len(texts)) for c in cand[i]]
        model.eval()
        with torch.no_grad():
            logits = []
            for s in range(0, len(pairs), 64):
                logits.append(pair_logits(pairs[s:s+64]).cpu().numpy())
        logits = np.concatenate(logits)
        preds = [int(cand[i][int(np.argmax(logits[i*topk:(i+1)*topk]))]) for i in range(len(texts))]
        model.train()
        return accuracy(y, np.array(preds))
    clinc = json.load(open("/tmp/opencode/clinc_data_full.json"))
    cl_labels = sorted(set(l for _, l in clinc["train"])); cmap = {l: i for i, l in enumerate(cl_labels)}
    Cx = [t for t, _ in clinc["test"]]; Cy = np.array([cmap[l] for _, l in clinc["test"]])
    cl_acc = rerank(Cx, Cy, cl_labels)
    labels77 = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
    rows77 = [json.loads(l) for l in open(ROOT / "data/banking77_test.jsonl")]
    held = sorted(np.random.default_rng(0).choice(77, size=20, replace=False).tolist())
    mask = np.array([r["label"] in held for r in rows77])
    Bx = [rows77[i]["text"] for i in range(len(rows77)) if mask[i]]
    By = np.array([held.index(rows77[i]["label"]) for i in range(len(rows77)) if mask[i]])
    bk_acc = rerank(Bx, By, [labels77[c] for c in held])
    print(f"{tag} transfer: CLINC rerank={cl_acc:.4f} BankingNovel rerank={bk_acc:.4f}", flush=True)
    return {"clinc_rerank": cl_acc, "banking_novel_rerank": bk_acc}

res = {}
print("pretrained TD test:", evaluate(td_test_inst))
n_synth = int(os.environ.get("EPOCHS_SYNTH", "1"))
acc_a = train_epochs(synth_inst, n_synth, 2e-5, 1e-3, "synth")
res["armA_synth_only_td"] = acc_a
res["armA_schema_val"] = evaluate(synth_val_inst)
res["armA_transfer"] = transfer_evals("armA")
outp = ROOT / "models/ettin32-decpt.pt"; outp.parent.mkdir(parents=True, exist_ok=True)
torch.save({"backbone": model["bb"].state_dict(), "head": model["head"].state_dict(), "td_test": acc_a}, outp)
print("saved", outp)

n_td = int(os.environ.get("TRAIN_TD_EPOCHS", "0"))
if n_td > 0:
    acc_b = train_epochs(td_inst, n_td, 1e-5, 5e-4, "synth+td")
    res["armB_synth_then_td"] = acc_b
    res["armB_transfer"] = transfer_evals("armB")
    outp2 = ROOT / "models/ettin32-synthtd.pt"
    torch.save({"backbone": model["bb"].state_dict(), "head": model["head"].state_dict(), "td_test": acc_b}, outp2)
    print("saved", outp2)

out = ROOT / "results/phase1server/ettin_synth_decisions.json"
out.write_text(json.dumps(res, indent=2))
print("RESULTS", json.dumps(res, indent=2))
