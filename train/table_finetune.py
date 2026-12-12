"""Table fine-tuning experiment (spec §7.3 stage 2).

Fine-tune Potion token rows + linear head on Banking77 pack-train split.
Monitor per epoch: fixed-schema test accuracy AND novel-label zero-shot
accuracy (separate run excluding 20 held labels; descriptions = label words).
Adoption rule (pre-registered): adopt FT table only if fixed +>=1pt and
novel >= frozen -1pt.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher
from metrics import accuracy

torch.set_num_threads(6)
labels = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
def load(split):
    rows = [json.loads(l) for l in open(ROOT / f"data/banking77_{split}.jsonl")]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])
Xtr, ytr = load("train"); Xte, yte = load("test")
rng = np.random.default_rng(0); cal_idx = []
for c in range(77):
    idx = np.where(ytr == c)[0]; rng.shuffle(idx)
    cal_idx.extend(idx[:max(1, int(0.2 * len(idx)))].tolist())
pack_idx = np.array([i for i in range(len(ytr)) if i not in set(cal_idx)])
held = sorted(np.random.default_rng(0).choice(77, size=20, replace=False).tolist())

ref = ReferenceSketcher(); m = ref.model
tok2row = {t: i for i, t in enumerate(m.tokens)}
emb0 = np.asarray(m.embedding, dtype=np.float32)
print("tokenizing...")
def to_ids(texts):
    enc = m.tokenizer.encode_batch(list(texts))
    out = []
    for e in enc:
        ids = [tok2row[t] for t in e.tokens if t in tok2row]
        out.append(ids if ids else [tok2row.get("[UNK]", 1)])
    return out
IDtr = to_ids(Xtr); IDte = to_ids(Xte)
IDdesc = to_ids([l.replace("_", " ") for l in labels])
maxlen = max(len(x) for x in IDtr + IDte)
print("maxlen", maxlen)

def pad_batch(idlists, idxs):
    L = max(len(idlists[i]) for i in idxs)
    arr = np.zeros((len(idxs), L), dtype=np.int64)
    mask = np.zeros((len(idxs), L), dtype=np.float32)
    for r, i in enumerate(idxs):
        ids = idlists[i][:L]
        arr[r, :len(ids)] = ids; mask[r, :len(ids)] = 1.0
    return torch.tensor(arr), torch.tensor(mask)

class TableModel(torch.nn.Module):
    def __init__(self, n_classes, class_list):
        super().__init__()
        self.emb = torch.nn.Embedding.from_pretrained(torch.tensor(emb0), freeze=False)
        self.head = torch.nn.Linear(256, n_classes)
        self.class_list = class_list
    def pooled(self, ids, mask):
        e = self.emb(ids)
        p = (e * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return torch.nn.functional.normalize(p, dim=-1)
    def forward(self, ids, mask):
        return self.head(self.pooled(ids, mask))

def run(train_global_idx, classes, epochs=4, ft=True, tag=""):
    remap = {c: j for j, c in enumerate(classes)}
    ymap = np.array([remap[ytr[i]] for i in train_global_idx])
    model = TableModel(len(classes), classes)
    if not ft:
        model.emb.weight.requires_grad_(False)
    params = [
        {"params": model.head.parameters(), "lr": 2e-3},
        {"params": model.emb.parameters(), "lr": 5e-4},
    ]
    opt = torch.optim.AdamW(params, weight_decay=1e-4)
    Xloc = [IDtr[i] for i in train_global_idx]
    hist = []
    def evaluate(ep):
        model.eval()
        with torch.no_grad():
            # fixed test (only labels in classes)
            preds = []
            for s in range(0, len(Xte), 512):
                idxs = list(range(s, min(s + 512, len(Xte))))
                ids, mask = pad_batch(IDte, idxs)
                # pad_batch indexes IDte by position - ok since idxs are positions
                preds.extend(model(ids, mask).argmax(1).tolist())
            pred_lab = np.array([classes[p] for p in preds])
            fixed_mask = np.isin(yte, classes)
            fixed_acc = accuracy(yte[fixed_mask], pred_lab[fixed_mask])
            # zero-shot on held labels via description embeddings (all 77 desc, regardless of train classes)
            dids = torch.tensor([IDdesc[c] + [0] * (maxlen - len(IDdesc[c])) if len(IDdesc[c]) < maxlen else IDdesc[c][:maxlen] for c in range(77)], dtype=torch.long)
            dmask = torch.tensor([[1.0] * len(IDdesc[c]) + [0.0] * (maxlen - len(IDdesc[c])) if len(IDdesc[c]) < maxlen else [1.0] * maxlen for c in range(77)])
            demb = model.pooled(dids, dmask).numpy()
            # text embeddings test
            temb = []
            for s in range(0, len(Xte), 512):
                idxs = list(range(s, min(s + 512, len(Xte))))
                ids, mask = pad_batch(IDte, idxs)
                temb.append(model.pooled(ids, mask).numpy())
            temb = np.concatenate(temb)
            hm = np.isin(yte, held)
            O = demb[held]
            zp = np.array([held[j] for j in (temb[hm] @ O.T).argmax(axis=1)])
            zs_acc = accuracy(yte[hm], zp)
        model.train()
        hist.append({"epoch": ep, "fixed_acc": fixed_acc, "zero_shot_held": zs_acc})
        print(f"{tag} ep{ep}: fixed={fixed_acc:.4f} zero_shot_held={zs_acc}")
        return hist[-1]
    evaluate(0)
    for ep in range(1, epochs + 1):
        perm = np.random.default_rng(ep).permutation(len(train_global_idx))
        for s in range(0, len(perm), 128):
            loc = perm[s:s+128]
            gidx = [train_global_idx[i] for i in loc]
            ids_list = [IDtr[i] for i in gidx]
            L = max(len(x) for x in ids_list)
            arr = np.zeros((len(loc), L), dtype=np.int64); mask = np.zeros((len(loc), L), dtype=np.float32)
            for r, ids0 in enumerate(ids_list):
                arr[r, :len(ids0)] = ids0; mask[r, :len(ids0)] = 1.0
            logits = model(torch.tensor(arr), torch.tensor(mask))
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor(ymap[loc]))
            opt.zero_grad(); loss.backward(); opt.step()
        evaluate(ep)
    return model, hist

known = [c for c in range(77) if c not in held]
known_idx = [i for i in pack_idx if ytr[i] in known]
print("\n=== frozen table, head only (77 classes) ===")
_, hist_frozen = run(pack_idx.tolist(), list(range(77)), epochs=10, ft=False, tag="frozen")
print("\n=== fine-tuned table (77 classes) ===")
model_ft, hist_ft = run(pack_idx.tolist(), list(range(77)), epochs=10, ft=True, tag="ft77")
print("\n=== frozen table, novel-label run (57 known) ===")
_, hist_froz57 = run(known_idx, known, epochs=10, ft=False, tag="frozen57")
print("\n=== fine-tuned table, novel-label run (57 known) ===")
model_ft57, hist_ft57 = run(known_idx, known, epochs=10, ft=True, tag="ft57")

out = ROOT / "results/phase1server/table_finetune.json"
out.write_text(json.dumps({"frozen77": hist_frozen, "ft77": hist_ft,
                           "frozen57": hist_froz57, "ft57": hist_ft57}, indent=2))
print("wrote", out)
# save FT embedding for adoption decision / export
np.save("/tmp/opencode/emb_ft77.npy", model_ft.emb.weight.detach().numpy())
print("saved /tmp/opencode/emb_ft77.npy")
