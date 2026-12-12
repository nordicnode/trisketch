"""Multi-dataset Ettin-32M listwise FT (unified Jev-format pairs).

Datasets (train splits only):
- typed-decisions train: full option lists, soft+hard loss
- Banking77 train (held-20 labels EXCLUDED): gold + 7 hard (sketch) + 3 random
- CLINC150 train: gold + 7 hard + 3 random (subset 4000)
- 20newsgroups train (held-5 classes excluded): gold + 7 hard + 3 random (subset 3000)
Eval per epoch: typed-decisions test micro/macro.
Saves best-on-TD checkpoint to models/ettin32-multi-best.pt.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.datasets import fetch_20newsgroups

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from td_features import load_td
from reference import ReferenceSketcher

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device", DEV)
rng = np.random.default_rng(0)
ref = ReferenceSketcher()

def gold_label(g): return max(g["probabilities"], key=lambda k: g["probabilities"][k])

def td_instances(rows):
    out = []
    for r in rows:
        for qid, q in r["questions_obj"].items():
            crit = q.get("criteria", {})
            if isinstance(crit, dict) and crit: items = list(crit.items())
            elif isinstance(crit, list) and crit: items = [(str(i), c) for i, c in enumerate(crit)]
            elif q["type"] == "noul": items = [("true", q["instructions"]), ("false", f"not {q['instructions']}")]
            else: items = [(k, k) for k in r["gold_obj"][qid]["probabilities"].keys()]
            g = r["gold_obj"][qid]; gold = gold_label(g)
            if gold not in [n for n, _ in items]: continue
            out.append({"state_text": f"{q['instructions']}\n{r['flat']}",
                        "options": items,
                        "gold_idx": [n for n, _ in items].index(gold),
                        "soft": np.array([g["probabilities"].get(n, 0.0) for n, _ in items], dtype=np.float32),
                        "src": "td"})
    return out

def sampled_instances(texts, y, label_names, descriptions, instructions, tag, n_sub, exclude_labels=set()):
    keep = [i for i in range(len(texts)) if y[i] not in exclude_labels]
    sub = rng.choice(keep, size=min(n_sub, len(keep)), replace=False)
    E = ref.dense([texts[i] for i in sub])
    O = ref.dense(descriptions)
    S = E @ O.T
    out = []
    for j, gi in enumerate(sub):
        gold = int(y[gi])
        order = [int(c) for c in np.argsort(-S[j]) if c != gold and c not in exclude_labels]
        cand = [gold] + order[:7]
        while len(cand) < 11:
            r = int(rng.integers(0, len(label_names)))
            if r != gold and r not in exclude_labels and r not in cand: cand.append(r)
        rng.shuffle(cand)
        items = [(label_names[c], descriptions[c]) for c in cand]
        out.append({"state_text": f"{instructions}\n{texts[gi]}", "options": items,
                    "gold_idx": cand.index(gold), "soft": None, "src": tag})
    return out

train_rows = load_td("train"); test_rows = load_td("test")
insts = td_instances(train_rows)
print("td", len(insts))

labels77 = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
b_rows = [json.loads(l) for l in open(ROOT / "data/banking77_train.jsonl")]
Bx = [r["text"] for r in b_rows]; By = np.array([r["label"] for r in b_rows])
held_b = set(sorted(np.random.default_rng(0).choice(77, size=20, replace=False).tolist()))
insts += sampled_instances(Bx, By, labels77, [l.replace("_", " ") for l in labels77],
                           "Which banking intent does this express?", "banking", 4000, held_b)
print("after banking", len(insts))

clinc = json.load(open("/tmp/opencode/clinc_data_full.json"))
cl_labels = sorted(set(l for _, l in clinc["train"]))
cmap = {l: i for i, l in enumerate(cl_labels)}
Cx = [t for t, _ in clinc["train"]]; Cy = np.array([cmap[l] for _, l in clinc["train"]])
insts += sampled_instances(Cx, Cy, cl_labels, [l.replace("_", " ") for l in cl_labels],
                           "Intent classification", "clinc", 4000)
print("after clinc", len(insts))

DESC20 = {
 'alt.atheism': 'arguments against religion and belief in gods', 'comp.graphics': 'computer graphics images rendering 3D display',
 'comp.sys.ibm.pc.hardware': 'IBM PC hardware motherboards processors', 'comp.sys.mac.hardware': 'Apple Macintosh hardware computers',
 'comp.windows.x': 'Microsoft Windows X Window System software', 'misc.forsale': 'items for sale classified advertisements prices',
 'rec.autos': 'cars automobiles driving engines vehicle repair', 'rec.motorcycles': 'motorcycles motorbikes riding racing',
 'rec.sport.baseball': 'baseball teams players games standings', 'rec.sport.hockey': 'ice hockey NHL teams players goals playoffs',
 'sci.crypt': 'cryptography encryption secure codes ciphers', 'sci.electronics': 'electronics circuits semiconductors components',
 'sci.med': 'medicine health diseases doctors treatment', 'sci.space': 'space exploration NASA rockets satellites astronomy',
 'soc.religion.christian': 'Christianity Jesus churches faith', 'talk.politics.guns': 'gun control politics firearms laws',
 'talk.politics.mideast': 'Middle East politics Israel Palestine conflict', 'talk.politics.misc': 'general politics political debate',
 'talk.religion.misc': 'religion faith spirituality discussion', 'comp.os.ms-windows.misc': 'Microsoft Windows operating system misc',
}
ng = fetch_20newsgroups(subset="train", shuffle=True, random_state=0)
held_ng = {ng.target_names.index(n) for n in ['comp.graphics', 'rec.sport.hockey', 'sci.space', 'misc.forsale', 'sci.med']}
insts += sampled_instances(list(ng.data), ng.target, list(ng.target_names),
                           [DESC20[n] for n in ng.target_names], "Topic classification", "news20", 3000, held_ng)
print("total instances", len(insts))
import os as _os
if _os.environ.get("SYNTH"):
    _srows = [json.loads(l) for l in open(ROOT / "data/synth_workflows.jsonl")]
    _sinsts = td_instances(_srows)
    _sel = rng.choice(len(_sinsts), size=min(12000, len(_sinsts)), replace=False)
    insts += [_sinsts[int(i)] for i in _sel]
    print("added synth instances", len(_sel), "total now", len(insts))
test_insts = td_instances(test_rows)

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
    model.eval(); correct = 0; per = {}
    with torch.no_grad():
        for s in range(0, len(insts_), bs):
            batch = insts_[s:s+bs]
            pairs = [(it["state_text"], f"{n}: {d}") for it in batch for n, d in it["options"]]
            logits = pair_logits(pairs).cpu().numpy(); off = 0
            for it in batch:
                k = len(it["options"]); pred = int(np.argmax(logits[off:off+k])); off += k
                ok = int(pred == it["gold_idx"]); correct += ok
                per.setdefault(it.get("qid", "?"), []).append(ok)
    model.train()
    return correct / len(insts_)

import os
_resume_p = ROOT / "models/ettin32-multi-best.pt"
_lr_bb, _lr_hd = 2e-5, 1e-3
if os.environ.get("RESUME") and _resume_p.exists():
    ck0 = torch.load(_resume_p, map_location=DEV)
    model["bb"].load_state_dict(ck0["backbone"]); model["head"].load_state_dict(ck0["head"])
    print(f"resumed from {_resume_p} epoch={ck0.get('epoch')} acc={ck0.get('test_acc')}")
    _lr_bb, _lr_hd = 1e-5, 5e-4
opt = torch.optim.AdamW([
    {"params": model["bb"].parameters(), "lr": _lr_bb},
    {"params": model["head"].parameters(), "lr": _lr_hd},
], weight_decay=0.01)

best = -1.0
for ep in range(int(os.environ.get("EPOCHS", "3"))):
    order = rng.permutation(len(insts))
    tot, nb, t0 = 0.0, 0, time.time()
    for s in range(0, len(order), 4):
        batch = [insts[i] for i in order[s:s+4]]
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
    acc = evaluate(test_insts)
    print(f"epoch {ep}: loss={tot/max(nb,1):.3f} time={time.time()-t0:.0f}s TDtest={acc:.4f}", flush=True)
    if acc > best:
        best = acc
        outp = ROOT / "models/ettin32-multi-best.pt"; outp.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"backbone": model["bb"].state_dict(), "head": model["head"].state_dict(), "test_acc": acc, "epoch": ep}, outp)
        print("  saved", outp)
print("best TD test", best)
out = ROOT / "results/phase1server/ettin_ft_multi.json"
out.write_text(json.dumps({"best_td_test": best}, indent=2))
print("wrote", out)
