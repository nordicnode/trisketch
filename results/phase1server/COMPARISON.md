# Comparison vs Jev / Laya — measured 2026-12-11

Sources for Jev/Laya: Metatext System One benchmark (typed-decisions,
2,000 decisions, Sept 2026 run, fetched 2026-12-11) and Laya model card /
dataset card. Our numbers: this repo's eval scripts on the same
typed-decisions test split (LocalLLaMA mirror of Laya's suite) and
Banking77 official split. Label counts and training regimes differ where
noted — rows are marked comparable or indicative.

## typed-decisions benchmark (2,000 decisions, teacher-argmax gold)

| System | Accuracy | ECE (raw → temp-fitted) | Latency | Regime |
|---|---|---|---|---|
| Jev (hosted) | 0.726 | 0.079 → 0.049 | 405 ms / 3Q case (API) | zero-shot |
| LAYA typed-decisions FT | 0.714–0.762 | 0.161 → 0.016 | 3.5 s / 3Q (their harness) | fine-tuned on suite train |
| LAYA base | 0.343 | 0.196 → 0.020 | 3.2 s / 3Q | zero-shot |
| GLiNER2 large | 0.486 | 0.300 → 0.029 | 3.8 s / 3Q | zero-shot |
| Von | 0.461 | 0.249 → 0.027 | 597 ms / 3Q | zero-shot |
| **TriSketch dynamic (ours)** | **0.355** | uncalibrated (dynamic mode) | ~1 ms / 5Q request | zero-shot |
| **TriSketch packs (ours, CPU)** | **0.682** | per-head temp fitted | 1.1 ms p50 / 5Q request | trained on suite train split |
| **TriSketch + Ettin-32M FT, TD-only (ours)** | **0.744 micro / 0.762 macro** (blend w/ packs: 0.747 Python, 0.742 HTTP) | fitted per pack head (blend uncalibrated) | CPU ONNX ~120 ms/Q (HTTP 5Q req p50 676 ms); GPU serving blocked (see below) | fine-tuned on suite train split |
| **TriSketch + Ettin-32M FT, multi-dataset (ours)** | 0.7445 pure / 0.730 HTTP blend (5 epochs total) | same | same | TD+Banking+CLINC+20news train splits |
| **TriSketch dual-Ettin ensemble (ours)** | **0.753 Python / 0.747 HTTP (ONNX) / 0.750 HTTP (GPU sidecar, batched)** | **ECE 0.043 calibrated** (per-type temps, split-half fitted; raw 0.124) | GPU sidecar p50 118 ms/5Q req; CPU ONNX p50 ~990 ms/5Q | TD + multi Ettins + packs (0.4/0.4/0.2) |

Reading: zero-shot we match Laya base (0.355 vs 0.343) and lose to Jev —
the sketch core cannot reason like a hosted frontier-backed system.
Specialist-regime (trained on the suite's train split, the same regime as
LAYA-FT) our Ettin-32M reaches their band (0.739–0.762 macro vs
0.714–0.762) at 32M params vs their 421M encoder, and our CPU packs do it
in ~1 ms/request where their harness measured seconds. Jev remains the
zero-shot generalist to beat; nothing local at this size touches 0.726
zero-shot on this suite in our tests. Transfer measurements: TD-specialist
Ettin reranking unseen datasets collapsed (CLINC 18%, Banking-novel 25%);
multi-dataset Ettin rerank gives CLINC 80.2% (CLINC train in-domain,
sketch alone 58.4%) but Banking truly-unseen labels 74.5% vs sketch 75.9%
— learned heads specialise; prototypes generalise. Manual BGE-contrastive
distillation of a new static table was worse than Potion on every regime
(CLINC 37% vs 58%) and was rejected.

## Banking77 (fixed-schema, official test)

| System | Accuracy | Latency | Notes |
|---|---|---|---|
| TriSketch pack (ours) | 90.8% (80% split) / 91.5% (full train) | 0.7 ms HTTP p50 | compiled linear heads, calibrated ECE 0.018 |
| TF-IDF+LR baseline | 91.1% | ~1 ms (sklearn, python) | specialist ceiling reference |
| Jev | 87.0% @72 labels | ~240 ms network median (independent) | unmatched label count, indicative |
| Laya classic | 42.5% @77 default budget | 0.2–0.93 s CPU | head-budget collapse; hierarchical recovery ~51% reported |

## Other metrics

| Metric | TriSketch | Jev | Laya classic |
|---|---|---|---|
| Option-order flips | 0.0% (structural) | 2.6–5.4% | 12–34% |
| ECE after fitting | 0.018 (Banking pack) | 0.049 (typed-decisions, fitted) | 0.016–0.081 (fitted, varies) |
| Many-option degradation | −0.3pt k20→77 | handles 255 | collapses >20 default |
| Hardware floor | CPU-only <500 MB (Pi-class simulated) | hosted only | GPU-class for interactive use |
| Marginal cost | ~electricity | $0.042/M tok | self-host compute |

## Improvement round 3 (2026-12-11)

- Ettin-68M TD specialist: 62.3% → 66.2% → 66.9% → **69.7%** over 4 epochs
  (macro 72.4%); training stopped by user decision before completion
  (two shell-timeout kills cost ~40 min; relaunched detached, then
  stopped). Below the pre-set adoption gate (≥75.5% pure) and behind the
  32M trajectory at matched epochs — **not adopted**; best checkpoint
  kept at `models/ettin68-td-best.pt` (gitignored) if resumed later.
- Ordinal-loss variant and Tokenlearn table training: scripts prepared
  (`train/ettin_ordinal.py`, `train/tokenlearn_table.py`,
  `eval/table_eval2.py` tokenlearn entry) but **not run** — stopped
  with the 68M run per user direction.

## Round 3 addendum (2026-12-11)

- **Dynamic weight sweep** (TD-train selected, test-verified): dense .30 /
  sparse .40 / struct .30 → dynamic TD 35.8% (was 32.4% with HAL constants;
  noul subset 50.0%). Ported to Rust.
- **Per-workflow ensemble temperatures**: split-half ECE improves most
  subgroups (e.g. invoice score .266→.100); served via `ETTIN_CALIB`
  v2 file with workflow-keyed lookup falling back to per-type.
- **Subset-query pack temperatures**: fitted ≈ full-schema T (0.34–0.39 vs
  0.343); subset ECE already 0.001–0.014 — wired into pack + server, neutral.
- **GBM pack heads**: val picks GBM for 3 heads but test identical
  (67.95% vs 68.0%) — rejected, no Rust tree exporter built.
- **Tokenlearn table training** (FT-BGE teacher, 3 epochs): worse than
  Potion on all 4 metrics (CLINC 30.9% vs 58.2%) — rejected; matching
  Potion needs C4-scale pretraining.
- **Ordinal-loss Ettin run**: stopped by user direction before first
  checkpoint; no result. Script prepared (`train/ettin_ordinal.py`).

## Honest gaps remaining

1. Zero-shot generalist quality (Jev 0.726) — structural: bag-of-ngrams
   sketches + 32M specialist encoders don't reason like Jev. Measured
   attempts: TaskSource-only Ettin training *hurt* TD transfer (27.8%);
   TD-specialist Ettin transfer to unseen datasets 18–25%; multi-dataset
   Ettin (5 epochs) transfers to in-domain CLINC (81.4% rerank@10,
   sketch 58.4%) but not to truly unseen Banking labels (75.4% vs sketch
   75.9%).
2. Dynamic-mode calibration: temperatures fitted on other schemas made
   TD ECE *worse* (0.087 raw → 0.209 transferred) — dynamic mode ships
   raw (T=1), ECE 0.087 zero-shot on TD (vs Jev raw 0.079, Laya raw 0.196).
6. Large-scale synthetic-schema pretraining (288 schemas: topic schemas
   hit 99.7% held-out but transferred negatively; factor-rule decision
   schemas: held-out 67.4% vs sketch 37.3%, TD zero-shot 45.9% — best
   zero-shot transfer we have, still far from Jev 72.6%; TD fine-tune
   after decision pretraining 67.5% < direct TD training 74.4%).
3. GPU ONNX serving blocked by library versions: current ORT GPU needs
   CUDA 13/cuDNN 9 runtime; torch cu124 provides CUDA 12; pip cu13
   runtime packages fail to build in this environment (evidence in
   session log). CPU ONNX path works (HTTP 5Q p50 ~680 ms); PyTorch GPU
   batch scoring works offline (~4.5 ms/question batched).
4. Long states (>512 tok) semantics, non-English, relational/negation
   beyond bigrams.
5. Library distillation from a contrastive-FT BGE teacher ≈ Potion parity
   (no gain); manual distillation worse. Potion table retained.
