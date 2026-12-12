"""Escalation view 3: TF-IDF+LR (independent view) overriding pack low-conf cases."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack as sp_hstack

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "eval"))
from reference import ReferenceSketcher, sparse_sketch
from pack_scorer import PackScorer
from metrics import accuracy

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
Xp = [Xtr[i] for i in pack_idx]; yp = ytr[pack_idx]

wvec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=30000)
cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=30000)
T_tr = sp_hstack([wvec.fit_transform(Xp), cvec.fit_transform(Xp)]).tocsr()
T_te = sp_hstack([wvec.transform(Xte), cvec.transform(Xte)]).tocsr()
lr = LogisticRegression(max_iter=500, C=4).fit(T_tr, yp)
pred_t = lr.predict(T_te)
print(f"TFIDF(pack-train) test acc={accuracy(yte, pred_t):.4f}")

pack = json.loads((ROOT / "data/packs/banking77.pack.json").read_text())
scorer = PackScorer(pack); T = pack["calibration"]["temperature"]
ref = ReferenceSketcher()
E = ref.dense(Xte); sp = [sparse_sketch(t) for t in Xte]
S = scorer.score(E, sp, "head_fused")
Z = S / T; Z -= Z.max(axis=1, keepdims=True); P = np.exp(Z); P /= P.sum(axis=1, keepdims=True)
pred_pack = P.argmax(axis=1); conf = P.max(axis=1)
print(f"pack acc={accuracy(yte, pred_pack):.4f}")
for thr in (0.5, 0.7, 0.85):
    m = conf < thr
    blended = pred_pack.copy(); blended[m] = pred_t[m]
    fixed = int(((blended[m] == yte[m]) & (pred_pack[m] != yte[m])).sum())
    broken = int(((blended[m] != yte[m]) & (pred_pack[m] == yte[m])).sum())
    print(f"override@{thr}: rate={float(m.mean()):.3f} acc={accuracy(yte, blended):.4f} fixed={fixed} broken={broken} "
          f"(low-slice pack {accuracy(yte[m], pred_pack[m]):.4f} tfidf {accuracy(yte[m], pred_t[m]):.4f})")
# oracle union bound
either = (pred_pack == yte) | (pred_t == yte)
print(f"oracle either-correct={float(either.mean()):.4f}")
out = ROOT / "results/phase1server/escalation_tfidf.json"
out.write_text(json.dumps({"tfidf_acc": accuracy(yte, pred_t), "pack_acc": accuracy(yte, pred_pack),
                           "oracle_union": float(either.mean())}, indent=2))
print("wrote", out)
