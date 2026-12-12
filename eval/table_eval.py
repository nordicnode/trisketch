"""Compare static tables: frozen Potion vs BGE-FT distilled.
Metrics: Banking fixed LR (pack-train split), Banking novel-20 zero-shot dense,
CLINC zero-shot dense, TD zero-shot dynamic-fused (dense part + our sparse).
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import sparse_sketch, sparse_dot
from td_features import load_td
from metrics import accuracy

tokens = [l.strip() for l in open(ROOT / "serve/assets/potion_tokens.txt")]
tok2row = {t: i for i, t in enumerate(tokens)}
tok = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")

def encode_with(table, texts):
    enc = tok(list(texts), add_special_tokens=True)["input_ids"]
    out = np.zeros((len(texts), table.shape[1]), dtype=np.float32)
    for i, ids in enumerate(enc):
        rows = []
        for tid in ids:
            t = tok.convert_ids_to_tokens(tid)
            if t in tok2row:
                rows.append(tok2row[t])
        if rows:
            out[i] = table[rows].mean(axis=0)
    return normalize(out)

def load77(split):
    rows = [json.loads(l) for l in open(ROOT / f"data/banking77_{split}.jsonl")]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])
Xtr, ytr = load77("train"); Xte, yte = load77("test")
labels77 = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
rng = np.random.default_rng(0); cal = []
for c in range(77):
    idx = np.where(ytr == c)[0]; rng.shuffle(idx); cal.extend(idx[:max(1, int(.2 * len(idx)))].tolist())
pack_idx = np.array([i for i in range(len(ytr)) if i not in set(cal)])
held = sorted(np.random.default_rng(0).choice(77, size=20, replace=False).tolist())

clinc = json.load(open("/tmp/opencode/clinc_data_full.json"))
cl_labels = sorted(set(l for _, l in clinc["train"])); cmap = {l: i for i, l in enumerate(cl_labels)}
Cx = [t for t, _ in clinc["test"]]; Cy = np.array([cmap[l] for _, l in clinc["test"]])

td_test = load_td("test")

from model2vec import StaticModel
potion = np.asarray(StaticModel.from_pretrained("minishlab/potion-base-8M").embedding, dtype=np.float32)
tables = {"potion": potion, "bge_ft_distilled": np.load(ROOT / "models/bge_distilled_table.npy")}

results = {}
for name, table in tables.items():
    r = {}
    Etr = encode_with(table, [Xtr[i] for i in pack_idx])
    Ete = encode_with(table, Xte)
    lr = LogisticRegression(max_iter=500, C=4).fit(Etr, ytr[pack_idx])
    r["banking_fixed_lr"] = accuracy(yte, lr.predict(Ete))
    # novel zero-shot
    m = np.isin(yte, held)
    O = encode_with(table, [labels77[c].replace("_", " ") for c in held])
    pred = np.array([held[j] for j in (Ete[m] @ O.T).argmax(axis=1)])
    r["banking_novel_dense"] = accuracy(yte[m], pred)
    # CLINC zero-shot dense
    Ec = encode_with(table, Cx)
    Oc = encode_with(table, [l.replace("_", " ") for l in cl_labels])
    r["clinc_dense"] = accuracy(Cy, (Ec @ Oc.T).argmax(axis=1))
    # TD zero-shot dense only (dynamic dense component)
    Etd = encode_with(table, [row["flat"] for row in td_test])
    correct = total = 0
    # pre-encode all options per row-question via encode_with per row is slow; batch by collecting texts
    all_opt_texts, spans = [], []
    for row in td_test:
        for qid, q in row["questions_obj"].items():
            crit = q.get("criteria", {})
            if isinstance(crit, dict) and crit: items = list(crit.items())
            elif isinstance(crit, list) and crit: items = [(str(i), c) for i, c in enumerate(crit)]
            elif q["type"] == "noul": items = [("true", q["instructions"]), ("false", f"not {q['instructions']}")]
            else: items = [(k, k) for k in row["gold_obj"][qid]["probabilities"].keys()]
            start = len(all_opt_texts)
            all_opt_texts += [f"{q['instructions']} {n} {d}" for n, d in items]
            spans.append((start, [n for n, _ in items], row["gold_obj"][qid]))
    Eopts = encode_with(table, all_opt_texts)
    oi = 0
    for ri, row in enumerate(td_test):
        for qid in row["questions_obj"]:
            start, names, g = spans[oi]; oi += 1
            gold = max(g["probabilities"], key=lambda k: g["probabilities"][k])
            pred = names[int(np.argmax(Eopts[start:start+len(names)] @ Etd[ri]))]
            correct += int(pred == gold); total += 1
    r["td_zero_shot_dense"] = correct / total
    results[name] = r
    print(name, {k: round(v, 4) for k, v in r.items()})

out = ROOT / "results/phase1server/table_eval.json"
out.write_text(json.dumps(results, indent=2))
print("wrote", out)
