"""H8 experiment: frozen Ettin-32M pairwise cross-encoder escalation.

For each text, candidate options (pack top-5) are scored by a small MLP on
mean-pooled Ettin embeddings of "[text] [SEP] <option description>".
Trained on pack-train pairs (positive + hard negatives mined from pack
scores + random negative). Evaluated by recovery on low-margin slices of
calibration and official test. Backbone frozen; features computed once.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch
from pack_scorer import PackScorer
from metrics import accuracy

torch.set_num_threads(6)
labels = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
def load(split):
    rows = [json.loads(l) for l in open(ROOT / f"data/banking77_{split}.jsonl")]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])
Xtr, ytr = load("train"); Xte, yte = load("test")
# recreate calibration_fit split (seed0 stratified 80/20)
rng = np.random.default_rng(0); cal_idx = []
for c in range(77):
    idx = np.where(ytr == c)[0]; rng.shuffle(idx)
    cal_idx.extend(idx[:max(1, int(0.2 * len(idx)))].tolist())
cal_set = set(cal_idx)
pack_idx = np.array([i for i in range(len(ytr)) if i not in cal_set])
cal_idx = np.array(sorted(cal_idx))

pack = json.loads((ROOT / "data/packs/banking77.pack.json").read_text())
scorer = PackScorer(pack); T = pack["calibration"]["temperature"]
ref = ReferenceSketcher()

def pack_probs(X):
    E = ref.dense(X); sp = [sparse_sketch(t) for t in X]
    S = scorer.score(E, sp, "head_fused")
    Z = S / T; Z -= Z.max(axis=1, keepdims=True)
    e = np.exp(Z); return e / e.sum(axis=1, keepdims=True), S

tok = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-32m")
model = AutoModel.from_pretrained("jhu-clsp/ettin-encoder-32m").eval()
for p in model.parameters(): p.requires_grad_(False)
desc = [o["description"] for o in pack["options"]]

def pair_features(pairs, bs=32):
    """pairs: list of (text, option_idx). Returns (n,384) mean-pooled features."""
    feats = []
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(pairs), bs):
            batch = pairs[s:s+bs]
            enc = tok([t for t, _ in batch], [desc[o] for _, o in batch],
                      truncation=True, max_length=128, padding=True, return_tensors="pt")
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
            feats.append(pooled.numpy())
            if (s // bs) % 50 == 0:
                print(f"  feats {s}/{len(pairs)} {time.time()-t0:.0f}s", flush=True)
    return np.concatenate(feats)

# ---- training pairs from pack-train subset ----
sub_rng = np.random.default_rng(1)
sub = np.sort(sub_rng.choice(pack_idx, size=3000, replace=False))
Psub, Ssub = pack_probs([Xtr[i] for i in sub])
pairs, pair_y = [], []
for j, gi in enumerate(sub):
    pos = int(ytr[gi])
    order = np.argsort(-Ssub[j])
    hard = [int(c) for c in order if c != pos][:2]
    rand_neg = int(sub_rng.integers(0, 77))
    while rand_neg == pos: rand_neg = int(sub_rng.integers(0, 77))
    for c in [pos] + hard + [rand_neg]:
        pairs.append((Xtr[gi], c)); pair_y.append(1 if c == pos else 0)
print(f"train pairs={len(pairs)}")
F = pair_features(pairs); pair_y = np.array(pair_y, dtype=np.float32)
np.save("/tmp/opencode/ettin_pair_feats.npy", F)

# MLP head
head = torch.nn.Sequential(torch.nn.Linear(F.shape[1], 128), torch.nn.ReLU(),
                           torch.nn.Linear(128, 1))
opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
Xf = torch.tensor(F); yf = torch.tensor(pair_y).unsqueeze(1)
for ep in range(30):
    perm = torch.randperm(len(Xf))
    tot = 0.0
    for s in range(0, len(Xf), 256):
        idx = perm[s:s+256]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(head(Xf[idx]), yf[idx])
        opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
    if ep % 10 == 0: print(f"epoch {ep} loss {tot:.2f}")
torch.save(head.state_dict(), "/tmp/opencode/ettin_pair_head.pt")

def pair_scores(pairs):
    F = pair_features(pairs)
    with torch.no_grad():
        return head(torch.tensor(F)).numpy().ravel()

def evaluate(X, y, name):
    P, S = pack_probs(X)
    pred_pack = P.argmax(axis=1); conf = P.max(axis=1)
    top5 = np.argpartition(-S, 5, axis=1)[:, :5]
    pairs = [(X[i], int(c)) for i in range(len(X)) for c in top5[i]]
    ps = pair_scores(pairs).reshape(len(X), 5)
    pred_esc = np.array([top5[i][int(np.argmax(ps[i]))] for i in range(len(X))])
    for tag, m in [("all", np.ones(len(y), bool)), ("lowconf<0.7", conf < 0.7)]:
        if m.sum() == 0: continue
        fixed = int(((pred_esc[m] == y[m]) & (pred_pack[m] != y[m])).sum())
        broken = int(((pred_esc[m] != y[m]) & (pred_pack[m] == y[m])).sum())
        print(f"{name} {tag}: n={int(m.sum())} pack_acc={accuracy(y[m], pred_pack[m]):.4f} "
              f"esc_acc={accuracy(y[m], pred_esc[m]):.4f} fixed={fixed} broken={broken}")
    # blended: only override when pack conf < 0.7 (escalation policy)
    blend_pred = pred_pack.copy(); m = conf < 0.7
    blend_pred[m] = pred_esc[m]
    print(f"{name} policy(esc@<0.7): acc={accuracy(y, blend_pred):.4f} (pack {accuracy(y, pred_pack):.4f}) "
          f"esc_rate={float(m.mean()):.3f}")
    return {"pack_acc": accuracy(y, pred_pack), "esc_policy_acc": accuracy(y, blend_pred),
            "esc_rate": float(m.mean())}

res_cal = evaluate([Xtr[i] for i in cal_idx], ytr[cal_idx], "calib")
res_test = evaluate(Xte, yte, "test")
out = ROOT / "results/phase1server/escalation_ettin.json"
out.write_text(json.dumps({"calib": res_cal, "test": res_test}, indent=2))
print("wrote", out)
