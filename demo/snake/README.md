# TriSketch Snake

A Snake agent whose every move is one TriSketch decision. The board is
encoded as feature-token text (heading, food direction/distance buckets,
per-direction danger/clear/space/wall buckets, tail direction) and sent
as a typed `choice` question to the compiled Snake Decision Pack
(`data/packs/snake.pack.json`, `domain_id: "snake"`). A deterministic
safety mask in the client vetoes illegal moves (wall/body/reverse);
the engine ranks, the mask guarantees legality.

## Run it

```bash
cargo build --release --manifest-path serve/sketch/Cargo.toml
./serve/sketch/target/release/trisketch serve data/packs/snake.pack.json 127.0.0.1:8787
# then open demo/snake/index.html in a browser
```

## Measured (2026-12-11, shared 4-vCPU VM)

Pack trained on 25,000 states from teacher-solver games (BFS-to-food
with post-eat tail-reachability safety, tail-chase fallback), 14×14 board,
plus one DAgger round: 25,000 engine-visited states labelled by the
teacher, aggregated at double weight.

- Held-out move accuracy vs teacher: **93.2%** (n=2,554, unseen games)
- Calibration: temperature 0.30 fitted on a separate split,
  ECE **0.349 → 0.022**
- Headless games (engine + safety mask, 20 games): mean score **32.1**,
  median **31**, max **46** (pre-DAgger: 27.5 / 29.5 / 42;
  teacher on same seeds: mean 70.6)
- Decision latency over HTTP: p50 **0.85 ms**, p95 1.95 ms

## Retrain / re-evaluate

```bash
python3 -m venv .venv && .venv/bin/pip install numpy scikit-learn scipy
.venv/bin/python demo/snake/train_snake_pack.py   # writes data/packs/snake.pack.json
./serve/sketch/target/release/trisketch serve data/packs/snake.pack.json 127.0.0.1:8788 &
.venv/bin/python demo/snake/eval_snake.py         # accuracy, calibration, games
.venv/bin/python demo/snake/dagger_collect.py demo/snake/dagger.json  # engine plays, teacher labels
.venv/bin/python demo/snake/train_snake_pack.py --dagger demo/snake/dagger.json
```

`train_snake_pack.py` reads the shipped INT8 table for dense sketches,
so training needs no model download. State encoding in
`train_snake_pack.py:encode()` and `index.html:encode()` must stay in sync.
