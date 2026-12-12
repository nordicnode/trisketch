"""Fine-tune BGE-base teacher with decision-relevant contrastive pairs,
then manually distill a static table (vocab pass + PCA-256).

Pairs: Banking/CLINC same-label text pairs + TD (state -> gold option desc).
InfoNCE in-batch negatives, symmetric, temp 0.05. GPU venv.
Output: models/bge-ft/ (teacher), models/bge_distilled_table.npy (29528x256)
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
print("device", DEV)
rng = np.random.default_rng(0)

pairs = []
def add_label_pairs(texts, y, tag, cap):
    by = {}
    for i, l in enumerate(y): by.setdefault(int(l), []).append(i)
    idxs = rng.permutation(len(texts))[:cap]
    for i in idxs:
        same = by[int(y[i])]
        j = int(rng.choice(same))
        if j != i:
            pairs.append((texts[i], texts[j], tag))

b_rows = [json.loads(l) for l in open(ROOT / "data/banking77_train.jsonl")]
add_label_pairs([r["text"] for r in b_rows], [r["label"] for r in b_rows], "banking", 10000)
clinc = json.load(open("/tmp/opencode/clinc_data_full.json"))
cl_labels = sorted(set(l for _, l in clinc["train"])); cmap = {l: i for i, l in enumerate(cl_labels)}
add_label_pairs([t for t, _ in clinc["train"]], [cmap[l] for _, l in clinc["train"]], "clinc", 8000)

def gold_label(g): return max(g["probabilities"], key=lambda k: g["probabilities"][k])
td_rows = load_td("train")
for r in td_rows:
    for qid, q in r["questions_obj"].items():
        crit = q.get("criteria", {})
        if isinstance(crit, dict) and crit: items = list(crit.items())
        elif isinstance(crit, list) and crit: items = [(str(i), c) for i, c in enumerate(crit)]
        elif q["type"] == "noul": items = [("true", q["instructions"]), ("false", f"not {q['instructions']}")]
        else: items = [(k, k) for k in r["gold_obj"][qid]["probabilities"].keys()]
        gl = gold_label(r["gold_obj"][qid])
        desc = dict(items).get(gl, gl)
        pairs.append((r["flat"], f"{gl}: {desc}", "td"))
rng.shuffle(pairs)
print(f"pairs={len(pairs)}")

MID = "BAAI/bge-base-en-v1.5"
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModel.from_pretrained(MID).to(DEV)
model.gradient_checkpointing_enable()
opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
TEMP = 0.05

def encode(texts):
    enc = tok(texts, truncation=True, max_length=96, padding=True, return_tensors="pt")
    enc = {k: v.to(DEV) for k, v in enc.items()}
    h = model(**enc).last_hidden_state
    m = enc["attention_mask"].unsqueeze(-1).float()
    p = (h * m).sum(1) / m.sum(1).clamp(min=1)
    return torch.nn.functional.normalize(p, dim=-1)

for ep in range(2):
    order = rng.permutation(len(pairs))
    tot, nb, t0 = 0.0, 0, time.time()
    for s in range(0, len(order), 8):
        batch = [pairs[i] for i in order[s:s+8]]
        A = encode([b[0] for b in batch]); B = encode([b[1] for b in batch])
        S = A @ B.T / TEMP
        labels_t = torch.arange(len(batch), device=DEV)
        loss = 0.5 * (torch.nn.functional.cross_entropy(S, labels_t) +
                      torch.nn.functional.cross_entropy(S.T, labels_t))
        opt.zero_grad(); loss.backward(); opt.step()
        tot += float(loss); nb += 1
    print(f"epoch {ep} loss={tot/max(nb,1):.3f} time={time.time()-t0:.0f}s", flush=True)

outdir = ROOT / "models/bge-ft"; outdir.mkdir(parents=True, exist_ok=True)
model.save_pretrained(outdir); tok.save_pretrained(outdir)
print("saved teacher", outdir)

# --- manual distillation: vocab pass + PCA ---
tokens = [l.strip() for l in open(ROOT / "serve/assets/potion_tokens.txt")]
print(f"distilling {len(tokens)} tokens...")
model.eval()
vecs = []
with torch.no_grad():
    for s in range(0, len(tokens), 512):
        batch = tokens[s:s+512]
        enc = tok(batch, truncation=True, max_length=8, padding=True, return_tensors="pt")
        enc = {k: v.to(DEV) for k, v in enc.items()}
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        p = (h * m).sum(1) / m.sum(1).clamp(min=1)
        vecs.append(p.cpu().numpy())
        if s % 5120 == 0: print(" ", s)
V = np.concatenate(vecs).astype(np.float64)
mu = V.mean(axis=0, keepdims=True)
U, S, Vt = np.linalg.svd(V - mu, full_matrices=False)
proj = (V - mu) @ Vt[:256].T
np.save(ROOT / "models/bge_distilled_table.npy", proj.astype(np.float32))
print("saved distilled table", proj.shape)
