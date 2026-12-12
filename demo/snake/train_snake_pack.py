"""Train the Snake Decision Pack.

Teacher: BFS-to-food with a post-eat tail-reachability safety check,
falling back to tail-chasing, then max-flood-fill-space. States along
teacher trajectories (plus random-move perturbations for off-policy
coverage) are encoded as feature-token text and compiled into a
standard TriSketch pack (domain_id="snake", options up/down/left/right)
with the repo's own pack compiler. The dense sketcher reads the shipped
INT8 table directly, so training needs no model download.
"""
import json, random, struct, sys
from collections import deque
from pathlib import Path

import numpy as np
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "train"))
from pack_compiler import compile_pack  # noqa: E402

W = H = 14
DIRS = [("up", (0, -1)), ("down", (0, 1)), ("left", (-1, 0)), ("right", (1, 0))]
DIRMAP = dict(DIRS)


class AssetSketcher:
    """Dense sketch from serve/assets INT8 table, matching sketch.rs."""

    def __init__(self):
        raw = (ROOT / "serve/assets/potion_int8.bin").read_bytes()
        assert raw[:4] == b"TSK1"
        vocab, dim = struct.unpack_from("<II", raw, 4)
        self.dim = dim
        self.scales = np.frombuffer(raw, dtype="<f4", count=vocab, offset=12)
        data = np.frombuffer(raw, dtype=np.int8, count=vocab * dim,
                             offset=12 + vocab * 4).reshape(vocab, dim)
        self.table = data.astype(np.float32) * self.scales[:, None]
        tokens = (ROOT / "serve/assets/potion_tokens.txt").read_text().splitlines()
        self.index = {t: i for i, t in enumerate(tokens)}
        self.unk = self.index.get("[UNK]", 1)
        self._cache = {}

    def _word_ids(self, word):
        if word in self._cache:
            return self._cache[word]
        ids, start = [], 0
        while start < len(word):
            end, found = len(word), None
            while end > start:
                cand = word[start:end] if start == 0 else "##" + word[start:end]
                if cand in self.index:
                    found = self.index[cand]
                    break
                end -= 1
            if found is None:
                ids = [self.unk]
                break
            ids.append(found)
            start = end
        self._cache[word] = ids
        return ids

    def dense(self, texts):
        uniq = {}
        out = []
        for text in texts:
            if text in uniq:
                out.append(uniq[text])
                continue
            ids = []
            for piece in text.lower().split():
                word = "".join(c for c in piece if c.isalnum())
                if word:
                    ids.extend(self._word_ids(word))
            if not ids:
                ids = [self.unk]
            vec = self.table[ids].mean(axis=0)
            uniq[text] = vec
            out.append(vec)
        return normalize(np.stack(out).astype(np.float32))


def bfs_first_step(start, goal, blocked):
    q = deque([start])
    prev = {start: None}
    while q:
        cur = q.popleft()
        if cur == goal:
            break
        for name, (dx, dy) in DIRS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in prev or nxt in blocked:
                continue
            if not (0 <= nxt[0] < W and 0 <= nxt[1] < H):
                continue
            prev[nxt] = (cur, name)
            q.append(nxt)
    if goal not in prev:
        return None, None
    path, cur = [], goal
    while prev[cur] is not None:
        cur, name = prev[cur][0], prev[cur][1]
        path.append(name)
    path.reverse()
    return path[0], path


def flood(start, blocked, cap=131):
    seen, q = {start}, deque([start])
    while q and len(seen) <= cap:
        cur = q.popleft()
        for _, (dx, dy) in DIRS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in seen or nxt in blocked:
                continue
            if 0 <= nxt[0] < W and 0 <= nxt[1] < H:
                seen.add(nxt)
                q.append(nxt)
    return len(seen)


def simulate(snake, moves, food):
    snake = list(snake)
    for m in moves:
        dx, dy = DIRMAP[m]
        head = (snake[0][0] + dx, snake[0][1] + dy)
        snake.insert(0, head)
        if head != food:
            snake.pop()
    return snake


def teacher(snake, food, heading):
    body = set(snake[:-1])
    step, path = bfs_first_step(snake[0], food, body)
    if step and step != opposite(heading):
        after = simulate(snake, path, food)
        # safe if tail reachable after eating, or plenty of space
        tail_step, _ = bfs_first_step(after[0], after[-1], set(after[1:-1]))
        if tail_step or flood(after[0], set(after[1:])) >= len(after):
            return step
    # chase tail
    step, _ = bfs_first_step(snake[0], snake[-1], set(snake[1:-1]))
    if step and step != opposite(heading):
        nxt = move_head(snake, step)
        if nxt not in set(snake[:-1]):
            return step
    # max space safe move
    best, best_space = None, -1
    for name, _ in DIRS:
        if name == opposite(heading):
            continue
        nxt = move_head(snake, name)
        if not inside(nxt) or nxt in set(snake[:-1]):
            continue
        space = flood(nxt, set(snake[:-1]))
        if space > best_space:
            best, best_space = name, space
    return best or heading


def opposite(d):
    return {"up": "down", "down": "up", "left": "right", "right": "left"}[d]


def inside(p):
    return 0 <= p[0] < W and 0 <= p[1] < H


def move_head(snake, name):
    dx, dy = DIRMAP[name]
    return (snake[0][0] + dx, snake[0][1] + dy)


def bucket(v, cuts=(1, 2, 3, 5, 8, 12)):
    for i, c in enumerate(cuts):
        if v <= c:
            return i
    return len(cuts)


def encode(snake, food, heading):
    """Feature-token text. Must match demo/snake/index.html encode()."""
    hx, hy = snake[0]
    fx, fy = food
    toks = [f"heading{heading}", f"length{bucket(len(snake), (3, 6, 10, 16, 24, 36))}"]
    dx, dy = fx - hx, fy - hy
    if dy < 0: toks.append("foodnorth")
    if dy > 0: toks.append("foodsouth")
    if dx < 0: toks.append("foodwest")
    if dx > 0: toks.append("foodeast")
    if dy == 0: toks.append("foodsamerow")
    if dx == 0: toks.append("foodsamecol")
    toks.append(f"fooddx{bucket(abs(dx))}")
    toks.append(f"fooddy{bucket(abs(dy))}")
    toks.append(f"fooddist{bucket(abs(dx) + abs(dy), (1, 2, 4, 7, 11, 16))}")
    body = set(snake[:-1])
    for name, (ddx, ddy) in DIRS:
        nxt = (hx + ddx, hy + ddy)
        if name == opposite(heading):
            toks.append(f"reverse{name}")
        elif not inside(nxt) or nxt in body:
            toks.append(f"danger{name}")
        else:
            toks.append(f"clear{name}")
            toks.append(f"space{name}{bucket(flood(nxt, body), (2, 5, 12, 30, 70, 130))}")
        # wall distance in that direction
        dist = {"up": hy, "down": H - 1 - hy, "left": hx, "right": W - 1 - hx}[name]
        toks.append(f"wall{name}{bucket(dist, (0, 1, 2, 4, 7))}")
    tx, ty = snake[-1]
    if ty < hy: toks.append("tailnorth")
    if ty > hy: toks.append("tailsouth")
    if tx < hx: toks.append("tailwest")
    if tx > hx: toks.append("taileast")
    # richer encoding v2: 5x5 local occupancy around the head
    # (occ<row a-e><col a-e> for body, wal<row><col> for out of bounds)
    bodyset = set(snake[1:])
    for r, ddy in enumerate(range(-2, 3)):
        for c, ddx in enumerate(range(-2, 3)):
            if ddx == 0 and ddy == 0:
                continue
            cell = (hx + ddx, hy + ddy)
            tag = chr(97 + r) + chr(97 + c)
            if not inside(cell):
                toks.append(f"wal{tag}")
            elif cell in bodyset:
                toks.append(f"occ{tag}")
    # body density per quadrant (relative to head), bucketed
    quad = {"ne": 0, "nw": 0, "se": 0, "sw": 0}
    for (x, y) in snake[1:]:
        quad[("s" if y >= hy else "n") + ("e" if x >= hx else "w")] += 1
    for q, n in quad.items():
        toks.append(f"density{q}{bucket(n, (0, 2, 5, 10, 18))}")
    # nearest body cell distance per direction (ray cast)
    for name, (ddx, ddy) in DIRS:
        d = 1
        while inside((hx + ddx * d, hy + ddy * d)) and (hx + ddx * d, hy + ddy * d) not in bodyset:
            d += 1
        toks.append(f"ray{name}{bucket(d, (1, 2, 3, 5, 8))}")
    return " ".join(toks)


def gen_games(n_games, seed0):
    rows = []  # (text, label_idx, game_id)
    for g in range(n_games):
        rng = random.Random(seed0 + g)
        snake = [(W // 2, H // 2), (W // 2 - 1, H // 2), (W // 2 - 2, H // 2)]
        heading = "right"
        food = place_food(rng, snake)
        for t in range(500):
            label = teacher(snake, food, heading)
            rows.append((encode(snake, food, heading),
                         [n for n, _ in DIRS].index(label), g))
            # mostly follow teacher; sometimes perturb for coverage
            move = label
            if rng.random() < 0.08:
                safe = [n for n, _ in DIRS if n != opposite(heading)
                        and inside(move_head(snake, n))
                        and move_head(snake, n) not in set(snake[:-1])]
                if safe:
                    move = rng.choice(safe)
            nxt = move_head(snake, move)
            if not inside(nxt) or nxt in set(snake[:-1]):
                break
            snake.insert(0, nxt)
            heading = move
            if nxt == food:
                food = place_food(rng, snake)
                if food is None:
                    break
            else:
                snake.pop()
    return rows


def place_food(rng, snake):
    free = [(x, y) for x in range(W) for y in range(H) if (x, y) not in set(snake)]
    return rng.choice(free) if free else None


def main():
    rows = gen_games(250, 1000)
    rng = random.Random(7)
    games = list(range(250))
    rng.shuffle(games)
    split = {g: ("train" if i < 175 else "calib" if i < 212 else "test")
             for i, g in enumerate(games)}
    data = {k: [(t, y) for t, y, g in rows if split[g] == k]
            for k in ("train", "calib", "test")}
    print({k: len(v) for k, v in data.items()},
          "label dist", np.bincount([y for _, y in data["train"]], minlength=4))

    # subsample train: 81k rows is far past diminishing returns for a
    # 4-option pack and makes sparse LR the bottleneck
    rng.shuffle(data["train"])
    data["train"] = data["train"][:15000]
    print("train subsampled to", len(data["train"]))
    if "--dagger" in sys.argv:
        dagger = [tuple(r) for r in json.loads(
            Path(sys.argv[sys.argv.index("--dagger") + 1]).read_text())]
        # weight engine-visited states double: they are the distribution
        # the deployed policy actually creates
        rng.shuffle(dagger)
        dagger = dagger[:15000]
        data["train"] = data["train"] + dagger + dagger
        print(f"aggregated {len(dagger)} DAgger states x2 -> train {len(data['train'])}")
    ref = AssetSketcher()
    options = [(n, f"move {n}") for n, _ in DIRS]
    pack = compile_pack(
        "snake-pack-v1", "snake", "Which direction should the snake move?",
        options, [t for t, _ in data["train"]], [y for _, y in data["train"]],
        ref, exemplars_per_option=5, sparse_expansion=0)

    # calibration + held-out accuracy via pack-score replication:
    # score calib/test with the compiled heads through the Rust binary
    # would be exact; here approximate with LR-free re-derivation is
    # skipped — temperature fitted by eval_snake.py against the server.
    out = ROOT / "data/packs/snake.pack.json"
    out.write_text(json.dumps(pack))
    (Path(__file__).parent / "heldout.json").write_text(json.dumps(
        {k: data[k] for k in ("calib", "test")}))
    print("wrote", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
