"""Evaluate the Snake pack against the live server: held-out move
accuracy, temperature calibration fit on the calib split, then
headless games (engine + safety mask) for score/latency."""
import json, math, random, statistics, subprocess, sys, time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from train_snake_pack import DIRS, W, H, encode, move_head, opposite, inside, place_food

ROOT = Path(__file__).resolve().parent.parent.parent
URL = "http://127.0.0.1:8788/v1/decide"
NAMES = [n for n, _ in DIRS]


def decide(state):
    payload = {"domain_id": "snake", "state": state, "questions": {"move": {
        "type": "choice", "instructions": "Which direction should the snake move?",
        "criteria": {n: f"move {n}" for n in NAMES}}}}
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=10) as r:
        body = json.loads(r.read())
    return body, (time.perf_counter() - t) * 1000


def probs_for(rows):
    out = []
    for text, y in rows:
        body, _ = decide(text)
        p = body["answers"]["move"]["probabilities"]
        out.append(([p[n] for n in NAMES], y))
    return out


def fit_temperature(calib):
    # logits = log p (server temp was 1.0 when these were collected)
    best = (1e9, 1.0)
    for T in [x / 20 for x in range(2, 81)]:
        nll = 0.0
        for p, y in calib:
            logits = [math.log(max(v, 1e-12)) / T for v in p]
            mx = max(logits)
            ex = [math.exp(v - mx) for v in logits]
            nll -= math.log(ex[y] / sum(ex))
        if nll < best[0]:
            best = (nll, T)
    return best[1]


def ece(rows, T=1.0, bins=10):
    buckets = [[] for _ in range(bins)]
    for p, y in rows:
        logits = [math.log(max(v, 1e-12)) / T for v in p]
        mx = max(logits)
        ex = [math.exp(v - mx) for v in logits]
        q = [v / sum(ex) for v in ex]
        conf = max(q)
        buckets[min(int(conf * bins), bins - 1)].append((conf, q.index(conf) == y))
    total = sum(len(b) for b in buckets)
    return sum(len(b) / total * abs(sum(c for c, _ in b) / len(b)
                                     - sum(ok for _, ok in b) / len(b))
               for b in buckets if b)


def play(seed, max_steps=1000):
    rng = random.Random(seed)
    snake = [(W // 2, H // 2), (W // 2 - 1, H // 2), (W // 2 - 2, H // 2)]
    heading, food, score, lat = "right", place_food(rng, snake), 0, []
    for _ in range(max_steps):
        body, ms = decide(encode(snake, food, heading))
        lat.append(ms)
        probs = body["answers"]["move"]["probabilities"]
        ranked = sorted(probs, key=lambda n: -probs[n])
        pick = next((n for n in ranked
                     if n != opposite(heading) and inside(move_head(snake, n))
                     and move_head(snake, n) not in set(snake[:-1])), ranked[0])
        nxt = move_head(snake, pick)
        if not inside(nxt) or nxt in set(snake[:-1]):
            break
        snake.insert(0, nxt)
        heading = pick
        if nxt == food:
            score += 1
            food = place_food(rng, snake)
            if food is None:
                break
        else:
            snake.pop()
    return score, len(snake), lat


def main():
    held = json.loads((Path(__file__).parent / "heldout.json").read_text())
    calib = probs_for(held["calib"][::7])   # ~2.5k queries
    test = probs_for(held["test"][::7])
    acc = sum(max(range(4), key=lambda i: p[i]) == y for p, y in test) / len(test)
    T = fit_temperature(calib)
    print(f"held-out move accuracy {acc:.3f} (n={len(test)})")
    print(f"temperature {T:.2f}  ECE raw {ece(test):.3f} -> fitted {ece(test, T):.3f}")

    # write calibration into the pack (server reads it at load)
    pack_path = ROOT / "data/packs/snake.pack.json"
    pack = json.loads(pack_path.read_text())
    # conformal qhat at alpha=0.1 from calib nonconformity scores
    scores = sorted(1 - p[y] for p, y in calib)
    qhat = scores[min(int(0.9 * len(scores)), len(scores) - 1)]
    pack["calibration"] = {"temperature": T, "conformal_qhat": {"0.1": qhat}}
    pack_path.write_text(json.dumps(pack))
    print(f"calibration written: T={T:.2f} qhat10={qhat:.3f} (restart server to apply)")

    games = [play(5000 + i) for i in range(20)]
    scores = [g[0] for g in games]
    lat = [ms for g in games for ms in g[2]]
    metrics = {
        "heldout_move_accuracy": acc, "temperature": T,
        "ece_raw": ece(test), "ece_fitted": ece(test, T),
        "games": len(games), "score_mean": statistics.mean(scores),
        "score_median": statistics.median(scores), "score_max": max(scores),
        "latency_ms_p50": statistics.median(lat),
        "latency_ms_p95": sorted(lat)[int(0.95 * len(lat))],
        "decisions": len(lat),
    }
    (Path(__file__).parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
