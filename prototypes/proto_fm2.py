import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.preprocessing import normalize
from model2vec import StaticModel

tr = fetch_20newsgroups(subset='train', shuffle=True, random_state=0)
te = fetch_20newsgroups(subset='test', shuffle=True, random_state=0)
names = tr.target_names
Xtr, ytr, Xte, yte = tr.data, tr.target, te.data, te.target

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
}
heldout_names = ['comp.graphics', 'rec.sport.hockey', 'sci.space', 'misc.forsale', 'sci.med']
held_idx = [names.index(n) for n in heldout_names]
known_idx = [i for i in range(len(names)) if i not in held_idx]

try:
    Etr = np.load('/tmp/opencode/Etr.npy'); Ete = np.load('/tmp/opencode/Ete.npy')
    Demb = np.load('/tmp/opencode/Demb.npy')
except Exception:
    m = StaticModel.from_pretrained('minishlab/potion-base-8M')
    Etr = normalize(np.asarray(m.encode(list(Xtr)), dtype=np.float32))
    Ete = normalize(np.asarray(m.encode(list(Xte)), dtype=np.float32))
    Demb = np.stack([normalize(np.asarray(m.encode([DESC.get(names[i], names[i].replace('.',' ').replace('_',' '))]), dtype=np.float32))[0] for i in range(len(names))])
    np.save('/tmp/opencode/Etr.npy', Etr); np.save('/tmp/opencode/Ete.npy', Ete); np.save('/tmp/opencode/Demb.npy', Demb)

idx_te = np.isin(yte, held_idx)
S_te, y_te = Ete[idx_te], yte[idx_te]
map_te = {old: j for j, old in enumerate(held_idx)}
def report(label, scores):
    pred = np.array([held_idx[j] for j in scores.argmax(axis=1)])
    print(f"{label}: {float((y_te==pred).mean()):.4f}")
    return scores

O_held = Demb[held_idx].astype(np.float64)
report("cosine prototype", S_te.astype(np.float64) @ O_held.T)

mask = np.isin(ytr, known_idx)
S = Etr[mask].astype(np.float64); yy = ytr[mask]
yi = np.array([{o:j for j,o in enumerate(known_idx)}[v] for v in yy])
O = Demb[known_idx].astype(np.float64)
d = S.shape[1]; n = len(S)

def train(mode, r=32, epochs=80, lr_=0.03, seed=0, wd=1e-4):
    g = np.random.default_rng(seed)
    w = np.ones(d)                      # diagonal metric (init = cosine)
    U = g.standard_normal((r, d)) * 0.05; V = np.zeros((r, d))  # residual: one-sided init breaks saddle, starts at cosine
    if mode == 'diag': params = [w]
    elif mode == 'resid': params = [U, V]
    else: params = [w, U, V]
    for ep in range(epochs):
        order = g.permutation(n)
        for st in range(0, n, 256):
            b = order[st:st+256]; Sb = S[b]; yb = yi[b]
            base = (Sb * w) @ O.T
            corr = (Sb @ U.T) @ (O @ V.T).T if mode != 'diag' else 0.0
            logits = base + corr
            logits -= logits.max(axis=1, keepdims=True)
            ex = np.exp(logits); P = ex / ex.sum(axis=1, keepdims=True)
            G = P.copy(); G[np.arange(len(b)), yb] -= 1; G /= len(b)
            gw = (G @ O) * Sb  # d/dw sum_i G_ij * S_i * O_j  -> below corrected
            gw = np.einsum('ij,ij->j', G @ O, Sb) if False else ((G @ O) * Sb).sum(axis=0) * 0 + np.einsum('bk,bd->d', G, Sb * 0 + 0)  # placeholder overwritten
            # correct diagonal grad: dL/dw_d = sum_b sum_k G_bk * S_bd * O_kd
            gw = (Sb.T @ G @ O).diagonal() if False else np.sum((Sb.T @ G) * O.T, axis=1)
            if mode != 'diag':
                Us = Sb @ U.T; Vo = O @ V.T
                gU = (G @ Vo).T @ Sb + wd * U
                gV = (G.T @ Us).T @ O + wd * V
            if mode == 'diag':
                w -= lr_ * (gw + wd * (w - 1))
            elif mode == 'resid':
                U -= lr_ * gU; V -= lr_ * gV
            else:
                w -= lr_ * (gw + wd * (w - 1)); U -= lr_ * gU; V -= lr_ * gV
    return w, U, V

for mode, r, ep, lr_, wd_ in [('resid',8,80,0.03,1e-4),('resid',8,10,0.01,0.05),('resid',8,30,0.01,0.2),('resid',8,10,0.003,0.05),('diag',0,10,0.01,0.2)]:
    w, U, V = train(mode, r=r, epochs=ep, lr_=lr_, wd=wd_)
    mode_label = mode
    scores = (S_te.astype(np.float64) * w) @ O_held.T
    if 'resid' in mode or mode == 'both':
        scores = scores + (S_te.astype(np.float64) @ U.T) @ (O_held @ V.T).T
    report(f"{mode} r={r}", scores)
print("DONE")
