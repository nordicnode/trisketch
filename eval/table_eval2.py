"""Table comparison v2: potion vs manual-distilled vs library-distilled (FT teacher) vs library-distilled (base BGE control)."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from td_features import load_td
from metrics import accuracy

tok = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
labels77 = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
def load77(split):
    rows = [json.loads(l) for l in open(ROOT / f"data/banking77_{split}.jsonl")]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])
Xtr, ytr = load77("train"); Xte, yte = load77("test")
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
potion_tokens = [l.strip() for l in open(ROOT / "serve/assets/potion_tokens.txt")]
def load_tokens(path): return [l.strip() for l in open(path)]
tables = {
    "potion": (np.asarray(StaticModel.from_pretrained("minishlab/potion-base-8M").embedding, dtype=np.float32), potion_tokens),
    "manual_ft": (np.load(ROOT / "models/bge_distilled_table.npy"), potion_tokens),
    "lib_ft": (np.load("/tmp/opencode/bgeft_lib_table.npy"), load_tokens("/tmp/opencode/bgeft_lib_tokens.txt")),
    "lib_base": (np.load("/tmp/opencode/bgebase_lib_table.npy"), load_tokens("/tmp/opencode/bgebase_lib_tokens.txt")),
}
if (ROOT / "models/tokenlearn_table.npy").exists():
    tables["tokenlearn_ft"] = (np.load(ROOT / "models/tokenlearn_table.npy"),
                               load_tokens(str(ROOT / "models/tokenlearn_tokens.txt")))

def encode_with(table, tokens_list, texts):
    tok2row = {t: i for i, t in enumerate(tokens_list)}
    enc = tok(list(texts), add_special_tokens=True)["input_ids"]
    out = np.zeros((len(texts), table.shape[1]), dtype=np.float32)
    for i, ids in enumerate(enc):
        rows = [tok2row[t] for t in (tok.convert_ids_to_tokens(x) for x in ids) if t in tok2row]
        if rows: out[i] = table[rows].mean(axis=0)
    return normalize(out)

def gold_label(g): return max(g["probabilities"], key=lambda k: g["probabilities"][k])

results = {}
for name, (table, tokens_list) in tables.items():
    r = {}
    Etr = encode_with(table, tokens_list, [Xtr[i] for i in pack_idx])
    Ete = encode_with(table, tokens_list, Xte)
    lr = LogisticRegression(max_iter=500, C=4).fit(Etr, ytr[pack_idx])
    r["banking_fixed_lr"] = accuracy(yte, lr.predict(Ete))
    m = np.isin(yte, held)
    O = encode_with(table, tokens_list, [labels77[c].replace("_", " ") for c in held])
    r["banking_novel_dense"] = accuracy(yte[m], np.array([held[j] for j in (Ete[m] @ O.T).argmax(axis=1)]))
    Ec = encode_with(table, tokens_list, Cx)
    Oc = encode_with(table, tokens_list, [l.replace("_", " ") for l in cl_labels])
    r["clinc_dense"] = accuracy(Cy, (Ec @ Oc.T).argmax(axis=1))
    Etd = encode_with(table, tokens_list, [row["flat"] for row in td_test])
    correct = total = 0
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
    Eopts = encode_with(table, tokens_list, all_opt_texts)
    oi = 0
    for ri, row in enumerate(td_test):
        for qid in row["questions_obj"]:
            start, names, g = spans[oi]; oi += 1
            pred = names[int(np.argmax(Eopts[start:start+len(names)] @ Etd[ri]))]
            correct += int(pred == gold_label(g)); total += 1
    r["td_zero_shot_dense"] = correct / total
    results[name] = r
    print(name, {k: round(v, 4) for k, v in r.items()}, flush=True)

out = ROOT / "results/phase1server/table_eval2.json"
out.write_text(json.dumps(results, indent=2))
print("wrote", out)
