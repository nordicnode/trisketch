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

Pack trained on teacher-solver games (BFS-to-food with post-eat
tail-reachability safety, tail-chase fallback), 14×14 board. Encoding v2
adds 5×5 local body occupancy, quadrant body density, and per-direction
ray-cast body distance to the original direction/distance/space buckets.
One DAgger round on top: engine-visited states labelled by the teacher,
aggregated at double weight (45k training rows total).

- Held-out move accuracy vs teacher: **93.5%** (n=2,554, unseen games;
  encoding v1 base 93.0%, v1+DAgger 93.2%, v2 base 93.7%)
- Calibration: temperature 0.30 fitted on a separate split,
  ECE **0.341 → 0.019**
- Headless games (engine + safety mask): 20-game mean score **30.4**,
  median 30.5, max 45; 60-game mean **31.8**, median 32.5
  (v1 base 27.5, v1+DAgger 32.1, v2 base 29.5 on the same 20 seeds;
  teacher mean 70.6 — richer encoding + DAgger is within noise of
  v1+DAgger on score, better on held-out accuracy/calibration)
- Decision latency over HTTP: p50 **1.14 ms**, p95 3.68 ms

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
