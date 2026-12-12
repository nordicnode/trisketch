"""Prototype comparison on this machine (i5-9400). Python-level timings are
upper bounds; a Rust server would be faster. Accuracy comparisons are the point."""
import time, re
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

rng = np.random.default_rng(0)
newsgroups_train = fetch_20newsgroups(subset='train', shuffle=True, random_state=0)
newsgroups_test = fetch_20newsgroups(subset='test', shuffle=True, random_state=0)
names = newsgroups_train.target_names
Xtr, ytr = newsgroups_train.data, newsgroups_train.target
Xte, yte = newsgroups_test.data, newsgroups_test.target
print(f"train {len(Xtr)} test {len(Xte)} classes {len(names)}")

def bench(label, fn, docs):
    fn(docs[:5])  # warm
    t0 = time.perf_counter()
    for d in docs:
        fn([d])
    dt = (time.perf_counter() - t0) / len(docs) * 1000
    print(f"  {label}: {dt:.2f} ms/doc (single-doc python call)")
    return dt

def acc(y, p): return float((y == p).mean())

print("\n== FIXED-SCHEMA (all 20 classes seen in training) ==")
# 1 TF-IDF word+char LR
wvec = TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, max_features=60000)
cvec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), sublinear_tf=True, max_features=60000)
from scipy.sparse import hstack as sp_hstack
Xtr_t = sp_hstack([wvec.fit_transform(Xtr), cvec.fit_transform(Xtr)]).tocsr()
Xte_t = sp_hstack([wvec.transform(Xte), cvec.transform(Xte)]).tocsr()
lr = LogisticRegression(max_iter=1000, C=4).fit(Xtr_t, ytr)
print(f"TF-IDF word+char LR acc {acc(yte, lr.predict(Xte_t)):.4f}")
bench("TF-IDF transform+LR predict", lambda d: lr.predict(sp_hstack([wvec.transform(d), cvec.transform(d)])), list(Xte[:200]))

# 2 Hashed sketch LR (no vocab, signed hashing, word 1-2 + char_wb 3-5)
hvec_w = HashingVectorizer(n_features=2**15, alternate_sign=True, norm='l2', ngram_range=(1,2))
hvec_c = HashingVectorizer(n_features=2**15, alternate_sign=True, norm='l2', analyzer='char_wb', ngram_range=(3,5))
Xtr_h = sp_hstack([hvec_w.transform(Xtr), hvec_c.transform(Xtr)]).tocsr()
Xte_h = sp_hstack([hvec_w.transform(Xte), hvec_c.transform(Xte)]).tocsr()
lrh = LogisticRegression(max_iter=1000, C=4).fit(Xtr_h, ytr)
print(f"Hashed sketch (2x2^15) LR acc {acc(yte, lrh.predict(Xte_h)):.4f}")
bench("Hash sketch transform+LR", lambda d: lrh.predict(sp_hstack([hvec_w.transform(d), hvec_c.transform(d)])), list(Xte[:200]))

# 3 Static embeddings (potion-base-8M, dim256 learned order) + LR, dims sweep
from model2vec import StaticModel
m = StaticModel.from_pretrained('minishlab/potion-base-8M')
Etr = normalize(np.asarray(m.encode(list(Xtr)), dtype=np.float32))
Ete = normalize(np.asarray(m.encode(list(Xte)), dtype=np.float32))
for d in (256, 128, 64):
    lrs = LogisticRegression(max_iter=1000, C=4).fit(Etr[:, :d], ytr)
    print(f"Static dim{d} LR acc {acc(yte, lrs.predict(Ete[:, :d])):.4f}")
# int8-quantized static embeddings, dequant on fly, dim128
Es = Ete[:, :128].copy()
scale = np.abs(Es).max(axis=1, keepdims=True) / 127
Eq = np.round(Es / scale).astype(np.int8)
lrs128 = LogisticRegression(max_iter=1000, C=4).fit(Etr[:, :128], ytr)
print(f"Static dim128 INT8(dequant) LR acc {acc(yte, lrs128.predict(Eq.astype(np.float32)*scale)):.4f}")
bench("Static encode+LR256", lambda d: LogisticRegression().set_params().predict(np.asarray(m.encode(d),dtype=np.float32)) if False else None, list(Xte[:200])) if False else bench("Static encode only", lambda d: m.encode(d), list(Xte[:200]))

print("\n== UNSEEN-LABEL SIMULATION (5 held-out classes, zero-shot via descriptions) ==")
# hand-written option descriptions (this is the 'criteria' the API would carry)
DESC = {
 'alt.atheism': 'arguments against religion and belief in gods, atheists debating theism',
 'comp.graphics': 'computer graphics, images, rendering, 3D and display hardware',
 'comp.sys.ibm.pc.hardware': 'IBM PC hardware, motherboards, processors and peripherals',
 'comp.sys.mac.hardware': 'Apple Macintosh hardware, Mac computers and peripherals',
 'comp.windows.x': 'Microsoft Windows and X Window System software',
 'misc.forsale': 'items for sale, classified advertisements, prices offered',
 'rec.autos': 'cars, automobiles, driving, engines and vehicle repair',
 'rec.motorcycles': 'motorcycles, motorbikes, riding and racing bikes',
 'rec.sport.baseball': 'baseball, teams, players, games and season standings',
 'rec.sport.hockey': 'ice hockey, NHL teams, players, goals and playoffs',
 'sci.crypt': 'cryptography, encryption, secure codes and ciphers',
 'sci.electronics': 'electronics, circuits, semiconductors and electrical components',
 'sci.med': 'medicine, health, diseases, doctors and medical treatment',
 'sci.space': 'space exploration, NASA, rockets, satellites and astronomy',
 'soc.religion.christian': 'Christianity, Jesus, churches and Christian faith',
 'talk.politics.guns': 'gun control politics, firearms rights and weapon laws',
 'talk.politics.mideast': 'Middle East politics, Israel, Palestine and regional conflict',
 'talk.politics.misc': 'general politics and political debate',
 'talk.religion.misc': 'religion, faith, spirituality and religious discussion',
 'talk.religion.misc2': 'religion discussion',
}
heldout_names = ['comp.graphics', 'rec.sport.hockey', 'sci.space', 'misc.forsale', 'sci.med']
held_idx = [names.index(n) for n in heldout_names]
known_idx = [i for i in range(len(names)) if i not in held_idx]
# rename key fix
DESC['talk.religion.misc'] = DESC.pop('talk.religion.misc2') if 'talk.religion.misc2' in DESC else DESC.get('talk.religion.misc','religion')
keymap = {i: names[i] for i in range(len(names))}
desc_emb = {}
for i in range(len(names)):
    txt = DESC.get(names[i], names[i].replace('.', ' ').replace('_',' '))
    desc_emb[i] = normalize(np.asarray(m.encode([txt]), dtype=np.float32))[0]

def eval_zero_shot(score_fn, label):
    idx = np.isin(yte, held_idx)
    S = Ete[idx]; yy = yte[idx]
    remap = {old: j for j, old in enumerate(held_idx)}
    scores = score_fn(S)
    pred = np.array([held_idx[j] for j in scores.argmax(axis=1)])
    print(f"  {label}: acc {acc(yy, pred):.4f} on n={idx.sum()} held-out docs")
    return scores

# zero-shot given ceiling: LR trained on the held-out classes themselves
mask_tr = np.isin(ytr, held_idx)
lr_ceiling = LogisticRegression(max_iter=1000, C=4).fit(Etr[mask_tr], ytr[mask_tr])
idx = np.isin(yte, held_idx)
print(f"  (ceiling) static+LR trained ON held-out classes: {acc(yte[idx], lr_ceiling.predict(Ete[idx])):.4f}")

def proto_static(S):
    O = np.stack([desc_emb[i] for i in held_idx])
    return S @ O.T
eval_zero_shot(proto_static, "static-embedding cosine to option description")

# TF-IDF cosine prototype: class description vectorised in tfidf space
def proto_tfidf(S_unused=None):
    idx = np.isin(yte, held_idx)
    D = sp_hstack([wvec.transform([DESC[names[i]] for i in held_idx]),
                   cvec.transform([DESC[names[i]] for i in held_idx])]).tocsr()
    D = normalize(D.astype(np.float32))
    return (Xte_t[idx] @ D.T).toarray()
eval_zero_shot(proto_tfidf, "TF-IDF cosine to option description")

# Bilinear FM: score(s,o) = (A s).(B o), A,B low-rank r, trained on 15 known classes only
def train_fm(r=32, epochs=60, lr_=0.05, seed=0):
    g = np.random.default_rng(seed)
    d = 256
    A = (g.standard_normal((r, d)) * 0.05).astype(np.float64)
    B = (g.standard_normal((r, d)) * 0.05).astype(np.float64)
    # init B rows near identity-ish: start from desc-embedding projection of known classes? keep random, train both
    mask = np.isin(ytr, known_idx)
    S = Etr[mask].astype(np.float64); yy = ytr[mask]
    remap = {old: j for j, old in enumerate(known_idx)}
    yi = np.array([remap[v] for v in yy])
    O = np.stack([desc_emb[i] for i in known_idx]).astype(np.float64)
    n = len(S)
    for ep in range(epochs):
        order = g.permutation(n)
        for start in range(0, n, 256):
            bidx = order[start:start+256]
            Sb = S[bidx]; yb = yi[bidx]
            Ps = Sb @ A.T            # (B,r)
            Qo = O @ B.T             # (K,r) computed per batch (K=15 cheap)
            logits = Ps @ Qo.T       # (B,K)
            logits -= logits.max(axis=1, keepdims=True)
            ex = np.exp(logits); P = ex / ex.sum(axis=1, keepdims=True)
            G = P.copy(); G[np.arange(len(bidx)), yb] -= 1; G /= len(bidx)   # dlogits
            dPs = G @ Qo             # (B,r)
            dQo = G.T @ Ps           # (K,r)
            gA = dPs.T @ Sb + 1e-4 * A
            gB = dQo.T @ O + 1e-4 * B
            A -= lr_ * gA; B -= lr_ * gB
    return A, B

for r in (16, 32, 64):
    A, B = train_fm(r=r)
    def fm_scores(S, A=A, B=B):
        O = np.stack([desc_emb[i] for i in held_idx]).astype(np.float64)
        return (S.astype(np.float64) @ A.T) @ (O @ B.T).T
    eval_zero_shot(fm_scores, f"factorised bilinear (rank {r}) trained on known classes")

print("\nDONE")
