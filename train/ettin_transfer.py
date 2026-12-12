"""Transfer: TD-trained Ettin-32M reranks sketch top-k on CLINC + Banking77 novel labels.
Format matches training: state=f"{instructions}\\n{text}", option=f"{name}: {desc}".
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher
from metrics import accuracy

DEV = "cuda"
tok = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-32m")
bb = AutoModel.from_pretrained("jhu-clsp/ettin-encoder-32m").to(DEV).eval()
head = torch.nn.Linear(bb.config.hidden_size, 1).to(DEV)
import os
ck = torch.load(os.environ.get("CKPT", str(ROOT / "models/ettin32-td-best.pt")), map_location=DEV)
bb.load_state_dict(ck["backbone"]); head.load_state_dict(ck["head"])
ref = ReferenceSketcher()

def pair_logits(pairs, bs=64):
    outs = []
    with torch.no_grad():
        for s in range(0, len(pairs), bs):
            batch = pairs[s:s+bs]
            enc = tok([p[0] for p in batch], [p[1] for p in batch], truncation=True, max_length=256, padding=True, return_tensors="pt")
            enc = {k: v.to(DEV) for k, v in enc.items()}
            h = bb(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
            outs.append(head(pooled).squeeze(-1).cpu().numpy())
    return np.concatenate(outs) if outs else np.zeros(0)

def rerank_eval(texts, y, label_names, topk, tag):
    E = ref.dense(texts)
    O = ref.dense([l.replace("_", " ") for l in label_names])
    S = E @ O.T
    cand = np.argpartition(-S, topk, axis=1)[:, :topk]
    recall = float(np.mean([y[i] in cand[i] for i in range(len(y))]))
    sketch_acc = accuracy(y, S.argmax(axis=1))
    pairs = [(f"Intent classification\n{texts[i]}", f"{label_names[c]}: {label_names[c].replace('_',' ')}")
             for i in range(len(texts)) for c in cand[i]]
    t0 = time.time()
    logits = pair_logits(pairs)
    dt = time.time() - t0
    preds = []
    for i in range(len(texts)):
        lg = logits[i*topk:(i+1)*topk]
        preds.append(int(cand[i][int(np.argmax(lg))]))
    acc = accuracy(y, np.array(preds))
    print(f"{tag}: sketch_acc={sketch_acc:.4f} recall@{topk}={recall:.4f} ettin_rerank@{topk}={acc:.4f} "
          f"({dt:.1f}s for {len(pairs)} GPU pairs = {dt/len(texts)*1000:.2f} ms/question)")
    return {"sketch_acc": sketch_acc, "recall": recall, "rerank_acc": acc, "topk": topk,
            "gpu_ms_per_question": dt / len(texts) * 1000}

res = {}
# CLINC (sealed slice; this is research eval attempt#2 on clinc_test)
clinc = json.load(open("/tmp/opencode/clinc_data_full.json"))
cl_labels = sorted(set(l for _, l in clinc["train"]))
cl_index = {l: i for i, l in enumerate(cl_labels)}
Cx = [t for t, _ in clinc["test"]]; Cy = np.array([cl_index[l] for _, l in clinc["test"]])
res["clinc_top10"] = rerank_eval(Cx, Cy, cl_labels, 10, "CLINC150")

# Banking77 novel-20 (seed0 split)
labels77 = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
rows = [json.loads(l) for l in open(ROOT / "data/banking77_test.jsonl")]
held = sorted(np.random.default_rng(0).choice(77, size=20, replace=False).tolist())
mask = np.array([r["label"] in held for r in rows])
Bx = [rows[i]["text"] for i in range(len(rows)) if mask[i]]
By_raw = np.array([rows[i]["label"] for i in range(len(rows)) if mask[i]])
remap = {c: j for j, c in enumerate(held)}
By = np.array([remap[v] for v in By_raw])
res["banking_novel_top10"] = rerank_eval(Bx, By, [labels77[c] for c in held], 10, "BankingNovel20")

out = ROOT / ("results/phase1server/ettin_transfer_multi.json" if "multi" in os.environ.get("CKPT", "") else "results/phase1server/ettin_transfer.json")
out.write_text(json.dumps(res, indent=2))
print("wrote", out)
