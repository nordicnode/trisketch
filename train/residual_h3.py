"""H3: identity-anchored low-rank residual over many schemas.

Train options sets: Banking77 known-57 labels + 20newsgroups known-15.
Unseen dev: Banking77 held-20 labels (seed0 split from baselines) +
20newsgroups held-5. Final unseen test: CLINC150 test (150 labels,
label-name descriptions). Compare cosine baseline vs residual/diag at
several identity-decay strengths. torch CPU, embeddings precomputed.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.datasets import fetch_20newsgroups
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher
from metrics import accuracy

torch.set_num_threads(6)
ref = ReferenceSketcher()
labels77 = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
def load77(split):
    rows = [json.loads(l) for l in open(ROOT / f"data/banking77_{split}.jsonl")]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])
Btr_x, Btr_y = load77("train"); Bte_x, Bte_y = load77("test")
rng = np.random.default_rng(0)
held_b = sorted(rng.choice(77, size=20, replace=False).tolist())
known_b = [c for c in range(77) if c not in held_b]

ng_tr = fetch_20newsgroups(subset="train", shuffle=True, random_state=0)
ng_te = fetch_20newsgroups(subset="test", shuffle=True, random_state=0)
ng_names = ng_tr.target_names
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
held_ng_names = ['comp.graphics', 'rec.sport.hockey', 'sci.space', 'misc.forsale', 'sci.med']
held_ng = [ng_names.index(n) for n in held_ng_names]
known_ng = [i for i in range(20) if i not in held_ng]

clinc = json.load(open("/tmp/opencode/clinc_data_full.json"))
cl_labels = sorted(set(l for _, l in clinc["train"]))
cl_index = {l: i for i, l in enumerate(cl_labels)}
Cl_te_x = [t for t, _ in clinc["test"]]; Cl_te_y = np.array([cl_index[l] for _, l in clinc["test"]])

def enc(texts): return ref.dense(texts).astype(np.float32)
print("encoding...")
E = {
 "Btr": enc(Btr_x), "Bte": enc(Bte_x),
 "Ntr": enc(list(ng_tr.data)), "Nte": enc(list(ng_te.data)),
 "Clte": enc(Cl_te_x),
}
O = {
 "B": enc([labels77[c].replace("_", " ") for c in range(77)]),
 "N": enc([DESC20[ng_names[c]] for c in range(20)]),
 "Cl": enc([l.replace("_", " ") for l in cl_labels]),
}

def eval_zero(Emat, y, classes, Omat):
    pred = np.array([classes[j] for j in (Emat @ Omat.T).argmax(axis=1)])
    return accuracy(y, pred)

def eval_model(model_scores):
    out = {}
    out["cos_B_dev"] = eval_zero(E["Bte"][np.isin(Bte_y, held_b)], Bte_y[np.isin(Bte_y, held_b)], held_b, O["B"][held_b])
    out["cos_N_dev"] = eval_zero(E["Nte"][np.isin(ng_te.target, held_ng)], ng_te.target[np.isin(ng_te.target, held_ng)], held_ng, O["N"][held_ng])
    out["cos_CLINC"] = eval_zero(E["Clte"], Cl_te_y, list(range(len(cl_labels))), O["Cl"])
    if model_scores is not None:
        f = model_scores
        def ev(Emat, y, classes, Omat):
            S = f(torch.tensor(Emat), torch.tensor(Omat)).detach().numpy()
            return accuracy(y, np.array([classes[j] for j in S.argmax(axis=1)]))
        out["mod_B_dev"] = ev(E["Bte"][np.isin(Bte_y, held_b)], Bte_y[np.isin(Bte_y, held_b)], held_b, O["B"][held_b])
        out["mod_N_dev"] = ev(E["Nte"][np.isin(ng_te.target, held_ng)], ng_te.target[np.isin(ng_te.target, held_ng)], held_ng, O["N"][held_ng])
        out["mod_CLINC"] = ev(E["Clte"], Cl_te_y, list(range(len(cl_labels))), O["Cl"])
    return out

base = eval_model(None)
print("cosine baseline:", {k: round(v, 4) for k, v in base.items()})

# training data tensors per schema
schemas = []
mb = np.isin(Btr_y, known_b)
remap_b = {c: j for j, c in enumerate(known_b)}
schemas.append((torch.tensor(E["Btr"][mb]), torch.tensor(np.array([remap_b[v] for v in Btr_y[mb]])),
                torch.tensor(O["B"][known_b])))
mn = np.isin(ng_tr.target, known_ng)
remap_n = {c: j for j, c in enumerate(known_ng)}
schemas.append((torch.tensor(E["Ntr"][mn]), torch.tensor(np.array([remap_n[v] for v in ng_tr.target[mn]])),
                torch.tensor(O["N"][known_ng])))

def train(mode, r, wd, epochs=15, lr=5e-3, seed=0):
    g = torch.Generator().manual_seed(seed)
    d = 256
    U = torch.randn(r, d, generator=g) * 0.05 if mode == "resid" else None
    V = torch.zeros(r, d) if mode == "resid" else None
    w = torch.ones(d) if mode == "diag" else None
    params = [p for p in [U, V, w] if p is not None]
    for p in params: p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    def scores_fn(x, o):
        s = (x * w) @ o.T if mode == "diag" else x @ o.T
        if mode == "resid":
            s = s + (x @ U.T) @ (o @ V.T).T
        return s
    for ep in range(epochs):
        for X, y, Om in schemas:
            perm = torch.randperm(len(X), generator=g)
            for st in range(0, len(X), 512):
                idx = perm[st:st+512]
                logits = scores_fn(X[idx], Om)
                loss = torch.nn.functional.cross_entropy(logits, y[idx])
                if mode == "resid":
                    loss = loss + wd * ((U ** 2).sum() + (V ** 2).sum())
                else:
                    loss = loss + wd * ((w - 1) ** 2).sum()
                opt.zero_grad(); loss.backward(); opt.step()
    return scores_fn

results = {"cosine": base}
for mode, r, wd in [("resid", 8, 0.0), ("resid", 8, 0.01), ("resid", 8, 0.1),
                    ("resid", 8, 1.0), ("resid", 8, 10.0), ("resid", 32, 1.0),
                    ("diag", 0, 0.1), ("diag", 0, 1.0), ("diag", 0, 10.0)]:
    f = train(mode, r, wd)
    res = eval_model(f)
    results[f"{mode}_r{r}_wd{wd}"] = res
    print(f"{mode} r={r} wd={wd}: B_dev={res['mod_B_dev']:.4f} (cos {base['cos_B_dev']:.4f}) "
          f"N_dev={res['mod_N_dev']:.4f} (cos {base['cos_N_dev']:.4f}) "
          f"CLINC={res['mod_CLINC']:.4f} (cos {base['cos_CLINC']:.4f})")

out = ROOT / "results/phase1server/residual_h3.json"
out.write_text(json.dumps(results, indent=2))
print("wrote", out)
