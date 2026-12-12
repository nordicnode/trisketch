import numpy as np
from scipy.sparse import hstack as sp_hstack
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

tr = fetch_20newsgroups(subset='train', shuffle=True, random_state=0)
te = fetch_20newsgroups(subset='test', shuffle=True, random_state=0)
names = tr.target_names
DESC = {
 'comp.graphics': 'computer graphics, images, rendering, 3D and display hardware',
 'rec.sport.hockey': 'ice hockey, NHL teams, players, goals and playoffs',
 'sci.space': 'space exploration, NASA, rockets, satellites and astronomy',
 'misc.forsale': 'items for sale, classified advertisements, prices offered',
 'sci.med': 'medicine, health, diseases, doctors and medical treatment',
}
held = ['comp.graphics','rec.sport.hockey','sci.space','misc.forsale','sci.med']
held_idx = [names.index(n) for n in held]
idx = np.isin(te.target, held_idx); y = te.target[idx]

wvec = TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, max_features=60000)
cvec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), sublinear_tf=True, max_features=60000)
Xtr_t = sp_hstack([wvec.fit_transform(tr.data), cvec.fit_transform(tr.data)]).tocsr()
Xte_t = sp_hstack([wvec.transform(te.data), cvec.transform(te.data)]).tocsr()[idx]
D = normalize(sp_hstack([wvec.transform([DESC[n] for n in held]), cvec.transform([DESC[n] for n in held])]).astype(np.float32))
S_sparse = (Xte_t @ D.T).toarray()

Ete = np.load('/tmp/opencode/Ete.npy')[idx].astype(np.float64)
Demb = np.load('/tmp/opencode/Demb.npy')
S_dense = Ete @ Demb[held_idx].astype(np.float64).T

def rep(label, S):
    pred = np.array([held_idx[j] for j in S.argmax(axis=1)])
    print(f"{label}: {float((y==pred).mean()):.4f}")
rep("sparse tfidf proto", S_sparse)
rep("dense static proto", S_dense)
# z-score fuse per row then combine
def z(S): return (S - S.mean(axis=1, keepdims=True)) / (S.std(axis=1, keepdims=True) + 1e-9)
for a in (0.25, 0.5, 0.75):
    rep(f"fusion dense_weight={a}", a*z(S_dense) + (1-a)*z(S_sparse))
print("DONE")
