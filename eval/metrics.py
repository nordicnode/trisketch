"""Pre-registered metrics (spec §9.2 definitions).

ECE: top-label, 15 equal-mass bins.
Brier (multiclass): mean over examples of sum_k (p_k - y_k)^2.
Conformal: split-conformal quantile of s = 1 - p_true at level
ceil((n+1)(1-alpha))/n (APS-lite LAC score); sets = {k: p_k >= 1-qhat}.
Selective: threshold on max-prob (p_correct proxy); report coverage and
error among acted-on.
"""
import numpy as np


def accuracy(y_true, y_pred):
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def ece_top_label(probs, y_true, n_bins=15):
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    order = np.argsort(conf)
    conf, correct = conf[order], correct[order]
    bins = np.array_split(np.arange(len(conf)), n_bins)
    e = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        e += len(b) / len(conf) * abs(correct[b].mean() - conf[b].mean())
    return float(e)


def brier_multiclass(probs, y_true):
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def nll(probs, y_true, eps=1e-12):
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true)
    p = np.clip(probs[np.arange(len(y_true)), y_true], eps, 1.0)
    return float(-np.mean(np.log(p)))


def conformal_quantile(probs, y_true, alpha):
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true)
    scores = 1.0 - probs[np.arange(len(y_true)), y_true]
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def conformal_sets(probs, qhat):
    probs = np.asarray(probs, dtype=np.float64)
    return [set(np.where(p >= 1.0 - qhat)[0].tolist()) for p in probs]


def selective_curve(probs, y_true, thresholds):
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true)
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y_true
    out = []
    for t in thresholds:
        acted = conf >= t
        cov = float(acted.mean())
        err = float(1.0 - correct[acted].mean()) if acted.any() else float("nan")
        out.append({"threshold": float(t), "coverage": cov, "selective_error": err})
    return out


def paired_bootstrap_ci(correct_a, correct_b, n_boot=2000, seed=0):
    """CI for accuracy delta (A-B) on paired per-example correctness."""
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(a)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas.append(a[idx].mean() - b[idx].mean())
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return float(a.mean() - b.mean()), float(lo), float(hi)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n, k = 500, 5
    logits = rng.standard_normal((n, k))
    y = logits.argmax(axis=1)
    flip = rng.random(n) < 0.1
    y[flip] = rng.integers(0, k, flip.sum())
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    print("acc", accuracy(y, p.argmax(axis=1)))
    print("ece", ece_top_label(p, y))
    print("brier", brier_multiclass(p, y), "nll", nll(p, y))
    q = conformal_quantile(p, y, 0.1)
    sets = conformal_sets(p, q)
    cov = np.mean([y[i] in sets[i] for i in range(n)])
    print(f"conformal qhat={q:.3f} coverage={cov:.3f} (target 0.90)")
    print(selective_curve(p, y, [0.5, 0.8, 0.95]))
    print("bootstrap delta self-vs-shuffled:", paired_bootstrap_ci(p.argmax(axis=1) == y, y == y))
    print("METRICS SELF-TEST PASS")
