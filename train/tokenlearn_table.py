"""Tokenlearn-style table training (the Potion recipe step we skipped).

Init: library-distilled table from contrastive-FT BGE teacher.
Train: static token embeddings so mean-pooled sentence embeddings match
the FT teacher's sentence embeddings (cosine loss) on decision corpora
(Banking train + CLINC train subsample + TD train flats).
Saves models/tokenlearn_table.npy (+ tokens copy). Evaluate with
eval/table_eval2.py (add entry) before any adoption decision.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from td_features import load_td

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device", DEV)
rng = np.random.default_rng(0)

# corpus
texts = []
b_rows = [json.loads(l) for l in open(ROOT / "data/banking77_train.jsonl")]
texts += [r["text"] for r in b_rows]
clinc = json.load(open("/tmp/opencode/clinc_data_full.json"))
cidx = rng.choice(len(clinc["train"]), 10000, replace=False)
texts += [clinc["train"][i][0] for i in cidx]
texts += [r["flat"] for r in load_td("train")]
print(f"corpus sentences={len(texts)}")

tok = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
teacher = AutoModel.from_pretrained(ROOT / "models/bge-ft").to(DEV).eval()
for p in teacher.parameters(): p.requires_grad_(False)

def teacher_encode(batch_texts):
    enc = tok(batch_texts, truncation=True, max_length=96, padding=True, return_tensors="pt")
    enc = {k: v.to(DEV) for k, v in enc.items()}
    with torch.no_grad():
        h = teacher(**enc).last_hidden_state
    m = enc["attention_mask"].unsqueeze(-1).float()
    p = (h * m).sum(1) / m.sum(1).clamp(min=1)
    return torch.nn.functional.normalize(p, dim=-1)

# precompute teacher sentence embeddings + student token ids
lib_tokens = [l.strip() for l in open("/tmp/opencode/bgeft_lib_tokens.txt")]
tok2row = {t: i for i, t in enumerate(lib_tokens)}
enc_all = tok(texts, add_special_tokens=True)["input_ids"]
student_ids = []
for ids in enc_all:
    rows = [tok2row[t] for t in (tok.convert_ids_to_tokens(x) for x in ids) if t in tok2row]
    student_ids.append(rows if rows else [0])
print("teacher encoding...")
T_all = []
with torch.no_grad():
    for s in range(0, len(texts), 256):
        T_all.append(teacher_encode(texts[s:s+256]).cpu())
T_all = torch.cat(T_all)
print("teacher done", T_all.shape)

# Init in TEACHER space (768-d): vocab pass of FT teacher over lib tokens.
print("token pass for 768d init...")
tok_vecs = []
with torch.no_grad():
    for s in range(0, len(lib_tokens), 512):
        batch = lib_tokens[s:s+512]
        enc = tok(batch, truncation=True, max_length=8, padding=True, return_tensors="pt")
        enc = {k: v.to(DEV) for k, v in enc.items()}
        h = teacher(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        p = (h * m).sum(1) / m.sum(1).clamp(min=1)
        tok_vecs.append(p.cpu().numpy())
E0 = np.concatenate(tok_vecs).astype(np.float32)
print("init table", E0.shape)
emb = torch.nn.Parameter(torch.tensor(E0).to(DEV))
opt = torch.optim.AdamW([emb], lr=5e-4, weight_decay=0.0)

def student_encode(id_lists):
    maxlen = max(len(x) for x in id_lists)
    arr = np.zeros((len(id_lists), maxlen), dtype=np.int64)
    mask = np.zeros((len(id_lists), maxlen), dtype=np.float32)
    for i, ids in enumerate(id_lists):
        arr[i, :len(ids)] = ids; mask[i, :len(ids)] = 1.0
    ids_t = torch.tensor(arr, device=DEV); mask_t = torch.tensor(mask, device=DEV)
    pooled = (emb[ids_t] * mask_t.unsqueeze(-1)).sum(1) / mask_t.sum(1, keepdim=True).clamp(min=1)
    return torch.nn.functional.normalize(pooled, dim=-1)

for ep in range(3):
    order = rng.permutation(len(texts))
    tot, nb, t0 = 0.0, 0, time.time()
    for s in range(0, len(order), 64):
        idx = order[s:s+64]
        stu = student_encode([student_ids[i] for i in idx])
        tea = T_all[idx].to(DEV)
        loss = (1 - torch.nn.functional.cosine_similarity(stu, tea, dim=-1)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        tot += float(loss); nb += 1
    print(f"epoch {ep} cosloss={tot/max(nb,1):.4f} time={time.time()-t0:.0f}s", flush=True)

# PCA 768 -> 256 after training (same order as distillation)
V = emb.detach().cpu().numpy().astype(np.float64)
mu = V.mean(axis=0, keepdims=True)
U, S, Vt = np.linalg.svd(V - mu, full_matrices=False)
proj = (V - mu) @ Vt[:256].T
out = ROOT / "models/tokenlearn_table.npy"
np.save(out, proj.astype(np.float32))
print("pca projected", proj.shape)
Path(ROOT / "models/tokenlearn_tokens.txt").write_text("\n".join(lib_tokens) + "\n")
print("saved", out)
