# Model Card — TriSketch Engine v0.1 (Banking77 pack v2 reference)

Date 2026-12-11. Hardware for all latency numbers: i5-9400 (6-core AVX2),
16 GB RAM, localhost. Accuracy on official Banking77 test (3,080) unless stated.

## What this is

A transformer-free decision engine. Runtime text representation = three
additive sketches (dense INT8 static-token lookup mean-pool, signed hashed
word/char-ngram sparse sketch, per-segment structural sketch). Fixed schemas
are compiled into Decision Packs (linear heads in sketch space +
description/centroid prototypes + binary codes + calibration). One Rust
binary serves packs and dynamic (ad-hoc) schemas over HTTP.

## Headline measured results

| Metric | Value |
|---|---|
| Banking77 pack accuracy (calibration-trained pack v2) | 90.75% (full-train pack v1: 91.49%) |
| TF-IDF+LR reference (same 80% split) | 90.36% |
| ECE after temperature (T=0.343, fit on calib split) | 0.018 test (0.538 before) |
| Brier | 0.139 |
| Selective error @ p_correct≥0.7 | 3.1% at 85.6% coverage |
| Conformal coverage α=0.10 (fit calib) | 91.0% test, mean set size 1.01 |
| HTTP latency, 77-option pack decision | p50 0.76 ms, p95 1.13 ms (n=400) |
| HTTP latency, dynamic 3-question | p50 0.51 ms |
| Concurrency 8 clients | 2,463 req/s, 0 errors, p50 2.89 ms loaded |
| Option-order flips (HTTP, pack path) | 0/180 |
| Rust↔Python parity | dense cos ≥0.99997, sparse bit-exact |

## Hypothesis verdicts (spec §3)

- **H1 (fusion beats single sketches ≥3pts unseen): FAIL as stated.**
  Banking77 novel-label: dense 75.9%, fused 75.5% (CI includes 0);
  CLINC dynamic: dense 58.4%, fused 57.8%. Fusion helped only on the
  20newsgroups proxy (+4.9pts, hand-written descriptions). Adopted:
  dense prototype is the dynamic default; fusion weights tuned per domain
  on dev and may be 0. Dense prototypes beat TF-IDF prototypes by
  +14pts (Banking novel) / large margins (CLINC).
- **H2 (packs within 2pts of TF-IDF on fixed schemas): PASS.**
  90.75% vs 90.36% same-split; 91.49% vs 91.14% full-train.
- **H3 (identity-anchored residual helps): FAIL** — never beat cosine on
  unseen schemas across Banking77/20news/CLINC (unregularised collapsed
  CLINC to 10.9%). No learned metric head ships.
- **H4 (calibration contract): PASS on Banking77** (ECE 0.018 ≤0.05;
  selective ≤5% error at ≥80% coverage). Dynamic mode is uncalibrated
  (`none-v0`) until per-domain calibration exists.
- **H5 (order invariance): PASS** — 0 flips, structural.
- **H6 (many options): PASS** — k=20→77 accuracy 91.01%→90.75%;
  binary prefilter recall@64 = 100% for pack predictions.
- **H7 (incremental): PASS on proxy** — segment-mean vs full sketch
  delta 0.000 on 770 doubled texts.
- **H8 (escalation earns keep): FAIL** — MaxSim rescore, frozen-Ettin
  pairwise, and TF-IDF override all failed to beat abstaining on
  low-confidence slices (TF-IDF override within noise). Tier-2 dropped;
  abstention (`defer`) is the hard-case path.

## Known failure modes

- Short texts with name-only option descriptions: dynamic quality drops
  (77-way description prototypes 58%); description authoring matters more
  than model choice at this scale.
- Near-duplicate intents (Banking77 card-* family) dominate residual errors;
  low-confidence slice accuracy ~54% — abstain there.
- Bag-of-ngrams sketches: negation beyond bigrams, relational/coreference
  cases, and long-range structure are weak by construction.
- Non-English Latin-script text sketches through English tables and
  degrades silently (script gate catches non-Latin scripts only).
- Subgroup conformal coverage is marginal-only: lowest-confidence tercile
  covered 75.4% at α=0.10 target on Banking77. Per-group sets require
  per-group calibration data.
- Exemplar voting hurt on Banking77 (dropped, δ=0 default).

## Data lineage

Banking77 (CC-BY-4.0) official splits; pack v2 trained on a stratified 80%
of train, temperature/conformal fitted on the held-out 20% (`calibration`
split). Dense table: Potion-base-8M (MIT; teacher BGE-base-en-v1.5),
INT8-quantised (row cosine 0.99996). No Jev API data, no Laya weights.
Sealed-v1 benchmark (CLINC test + authored fictional slice) hash-frozen in
`eval/sealed/MANIFEST.json`; Banking77/20news tests are reporting-only.

## Unsupported

Non-English languages, image/audio primitives, autonomous high-stakes
actuation (tool gating) — decisions must pass through the policy layer
with human review in v0.1.

## Improvement round (2026-12-11, vs Jev/Laya benchmark)

Full record: `results/phase1server/COMPARISON.md`.

- **typed-decisions (Laya suite, 2,000 decisions)**: zero-shot sketch
  35.5% (≈ Laya base 34.3%; Jev 72.6%). Specialist CPU packs trained on
  the suite train split: 68.2% at 1.1 ms/request. Fine-tuned Ettin-32M
  joint cross-encoder (32M params): 73.9% micro / 76.2% macro pure,
  74.3% blended with packs in Python, 73.6% served over HTTP with Rust
  ONNX (CPU ~120 ms/question; GPU ~5 ms/question batched). Multi-dataset
  Ettin: 72.0% pure / 73.0% HTTP blended; CLINC specialist rerank 80.2%.
- **Rejected by measurement**: TD-specialist Ettin transfer to unseen
  datasets (18–25%); manual BGE-contrastive distilled table (worse than
  Potion everywhere); numeric bucketing in sparse sketch (−4pts);
  exemplar vote (hurts); learned residual metric (H3).
- **Adopted**: full-width INT8 sparse pack head (+0.2pt Banking);
  compile-time sparse option expansion λ=1 (small zero-shot gains);
  multi-question pack format (per-question heads + structured numeric
  features + per-head temperature/conformal), served by the Rust server;
  Ettin ONNX tier gated by domain (`ETTIN_ONNX`, `ETTIN_DOMAINS`,
  `ETTIN_MODE=blend|lowconf`) — CPU-only deployments should leave it off
  and use packs + abstention.

## Improvement round 2 (2026-12-11)

- TD Ettin resumed to 74.4% pure; multi-dataset Ettin (5 epochs) 74.45%
  pure TD, CLINC specialist rerank@10 81.4%, Banking unseen-label rerank
  75.4% (sketch 75.9% — no transfer gain). Dual-Ettin + pack ensemble:
  75.3% Python / 74.7% served HTTP (Rust ONNX, env-gated, CPU ~1 s/5Q
  request; sketch-only path remains 1.1 ms at 68.2%).
- Library distillation (model2vec[distill], contrastive-FT BGE teacher):
  ≈ Potion parity, no adoption. TaskSource-only Ettin probe *hurt* TD
  transfer (27.8%). Dynamic-schema temperatures fitted on other schemas
  made TD ECE worse (0.087→0.209) — dynamic mode stays T=1.
- GPU ONNX serving blocked by library versions: current ORT GPU requires
  CUDA 13/cuDNN 9 runtime libraries; torch cu124 provides CUDA 12 and
  pip cu13 runtime packages fail to build here. CPU ONNX and PyTorch-GPU
  batch scoring (~4.5 ms/question) both verified.

## Post-release fixes (2026-12-11, independent VM test)

- Default build is now sketch/pack only; Ettin ONNX is behind
  `--features ettin` / `ettin-cuda`. Previously `ort` + CUDA were
  unconditional and the build failed wherever the ort-sys prebuilt
  binary download was blocked (403 observed).
- Dynamic `noul` no longer scores instruction vs "not {instruction}"
  (near-identical sketches, always ~0.5). It now maps absolute
  state↔proposition similarity through a logistic with keyword
  overlap and a negation-before-keyword penalty. Measured after fix:
  "charged twice" 0.96 vs "not charged twice" 0.30; explicit cancel
  threat churn 0.60 (was 0.495). Still uncalibrated dynamic mode.
- Dynamic `score` on low/mid/high scales gets urgency-cue adjustment
  plus distribution sharpening (urgency example: low→high, p=0.48).
- Unsupported-script gate implemented in the server: non-Latin state
  text returns `422 unsupported_language` (Khmer previously answered
  at p=0.508).
- Compiled packs answer schema subsets (quickstart 2-option question
  now pack path p=0.9998, previously dynamic p=0.614).
- HTTP keep-alive + Arc state cache + RwLock word cache: 8-process
  keep-alive clients measured 2,952 req/s p95 2.51 ms on a shared
  4-vCPU VM (connection churn was the bottleneck, ~800 req/s before).

## Improvement round 3 (2026-12-11)

- Ensemble calibration: per-primitive temperatures (choice 0.55, score
  0.45, noul 1.0; split-half fitted) served via `ETTIN_CALIB` →
  typed-decisions HTTP ECE 0.124 → **0.048** (ONNX) / **0.043** (GPU
  sidecar), accuracy unchanged.
- Request-level Ettin batching in the Rust server (one flat run per
  model for all questions): GPU sidecar 5Q-request p50 178 ms → **118 ms**
  at identical 75.0% accuracy. CPU ONNX batching neutral (~990 ms).
- Dynamic heuristics retuned on TD-train dynamic slice (noul logistic
  A=3/C=0.25/B=3/P=2 whole-state sim; score cues halved): server dynamic
  TD accuracy 32.4% → **35.8%**, noul subset 39.8% → **50.0%**.
- 4-way ensemble (+TF-IDF specialist view) does not beat 3-way (75.2–75.4%
  vs 75.75% Python) — not adopted.

- Round 3 addendum: dynamic weights retuned (TD dynamic 35.8%, noul
  subset 50.0%); per-workflow ensemble temperatures served via
  `ETTIN_CALIB` v2; subset-query pack temperatures fitted and wired
  (neutral — subset ECE already ≤0.014). GBM pack heads and Tokenlearn
  table training evaluated and **rejected** (no test gain / worse than
  Potion). Ordinal-loss Ettin run stopped by user before first
  checkpoint — no result.

## Next accuracy levers (recorded, not yet taken)

Longer/bigger generalist training (Ettin-68M, more diverse Jev-format
corpora with TD-like synthetic workflows); proper Model2Vec pretraining
step for distillation; authored criteria descriptions for dynamic packs;
per-domain fusion/calibration on real triage data; GPU serving of Ettin
once CUDA-13 runtime libraries are installable.
