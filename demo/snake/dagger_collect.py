"""DAgger round: the current engine pack plays (with safety mask);
every visited state is labelled by the teacher solver. Output rows
are aggregated into training by train_snake_pack.py --dagger."""
import json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from train_snake_pack import DIRS, W, H, encode, move_head, opposite, inside, place_food, teacher
from eval_snake import decide

NAMES = [n for n, _ in DIRS]

def collect(n_games=150, seed0=20000):
    rows, scores = [], []
    for g in range(n_games):
        rng = random.Random(seed0 + g)
        snake = [(W // 2, H // 2), (W // 2 - 1, H // 2), (W // 2 - 2, H // 2)]
        heading, food, score = "right", place_food(rng, snake), 0
        for _ in range(1000):
            state = encode(snake, food, heading)
            rows.append((state, NAMES.index(teacher(snake, food, heading))))
            body, _ = decide(state)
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
        scores.append(score)
    return rows, scores

if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "dagger.json"
    rows, scores = collect()
    out.write_text(json.dumps(rows))
    import statistics
    print(f"collected {len(rows)} states from {len(scores)} games, "
          f"mean score {statistics.mean(scores):.1f} -> {out}")
