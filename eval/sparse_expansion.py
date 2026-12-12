"""Compile-time sparse expansion (spec §5.6 idea, tested):
expand each option's sparse vector with its static-table nearest tokens.
Evaluated zero-shot on Banking77 novel-20 and CLINC test.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch, sparse_dot
from metrics import accuracy

ref = ReferenceSketcher()
table = np.asarray(ref.model.embedding, dtype=np.float32)
tokens = list(ref.model.tokens)
# normalise table rows once
tn = table / (np.linalg.norm(table, axis=1, keepdims=True) + 1e-12)

def expansion_text(desc_dense, topn=20):
    sims = tn @ desc_dense
    order = np.argsort(-sims)
    words = []
    for i in order:
        t = tokens[i].replace("##", "")
        if len(t) >= 3 and t.isalpha() and t.islower():
            words.append(t)
        if len(words) >= topn:
            break
    return " ".join(words)

def eval_task(texts, y, label_names, tag):
    E = ref.dense(texts)
    descs = [l.replace("_", " ") for l in label_names]
    O = ref.dense(descs)
    dense_s = E @ O.T
    sp_state = [sparse_sketch(t) for t in texts]
    sp_opt = [sparse_sketch(d) for d in descs]
    sp_scores = np.array([[sparse_dot(s, o) for o in sp_opt] for s in sp_state])
    def z(M): return (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-9)
    print(f"{tag}: dense={accuracy(y, dense_s.argmax(axis=1)):.4f} sparse={accuracy(y, sp_scores.argmax(axis=1)):.4f} "
          f"fused.75={accuracy(y, (0.75*z(dense_s)+0.25*z(sp_scores)).argmax(axis=1)):.4f}")
    for lam in (0.5, 1.0, 2.0):
        exp_opts = []
        for j, dvec in enumerate(O):
            et = expansion_text(dvec)
            base = dict(sp_opt[j])
            esp = sparse_sketch(et)
            merged = dict(base)
            for b, v in esp.items():
                merged[b] = merged.get(b, 0.0) + lam * v
            n = np.sqrt(sum(v * v for v in merged.values())) or 1.0
            exp_opts.append({b: v / n for b, v in merged.items()})
        sp_exp = np.array([[sparse_dot(s, o) for o in exp_opts] for s in sp_state])
        print(f"  expansion lam={lam}: sparse={accuracy(y, sp_exp.argmax(axis=1)):.4f} "
              f"fused.75={accuracy(y, (0.75*z(dense_s)+0.25*z(sp_exp)).argmax(axis=1)):.4f}")
    return

labels77 = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
rows = [json.loads(l) for l in open(ROOT / "data/banking77_test.jsonl")]
held = sorted(np.random.default_rng(0).choice(77, size=20, replace=False).tolist())
mask = np.array([r["label"] in held for r in rows])
Bx = [rows[i]["text"] for i in range(len(rows)) if mask[i]]
By = np.array([held.index(rows[i]["label"]) for i in range(len(rows)) if mask[i]])
eval_task(Bx, By, [labels77[c] for c in held], "BankingNovel20")

clinc = json.load(open("/tmp/opencode/clinc_data_full.json"))
cl_labels = sorted(set(l for _, l in clinc["train"]))
cmap = {l: i for i, l in enumerate(cl_labels)}
Cx = [t for t, _ in clinc["test"]]; Cy = np.array([cmap[l] for _, l in clinc["test"]])
eval_task(Cx, Cy, cl_labels, "CLINC150")
print("done")
