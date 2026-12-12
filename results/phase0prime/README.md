# Phase 0′ results — 2026-12-11, i5-9400 target machine

Artefacts: `rust_bench.txt`, `banking77_baselines.json`, `banking77_pack_v0.json`.
Config: `configs/banking77.json`. Code: `serve/sketch/` (Rust),
`train/{reference,export_table,baselines_banking77,pack_compiler,parity_check}.py`,
`eval/{metrics,pack_eval}.py`. Banking77 is CC-BY-4.0; Potion table MIT.

## Rust sketch core (in-process, sketch+score, p50)

| tokens | k=2 | k=20 | k=255 |
|---|---|---|---|
| 32 | 0.094 ms | 0.115 ms | 0.349 ms |
| 128 | 0.314 ms | 0.338 ms | 0.573 ms |
| 512 | 1.202 ms | 1.247 ms | 1.537 ms |

p95 ≤1.84 ms worst cell. Within spec §4 budgets (which are end-to-end incl.
HTTP/JSON — server overhead still to measure, Phase 4). INT8 table export:
7.4 MB, mean row cosine vs FP32 = 0.99996.

## Parity (Rust vs Python reference)

Dense cosine min 0.99997 over 10 texts; sparse sketches bit-exact (same
buckets/values); option argmax agreement 4/4 on sample tasks. `cargo test`
3/3 (hash vectors cross-checked Python↔Rust). Gate: **PASS** (`train/parity_check.py`).

## Banking77 fixed-schema (official split, 3,080 test)

| method | acc |
|---|---|
| TF-IDF(word+char)+LR | 0.9114 |
| sparse-sketch+LR (our hash sketch) | 0.9026 |
| static+LR | 0.8961 |
| dense centroid proto | 0.7964 |
| sparse centroid proto | 0.7838 |
| fused centroids (best α) | 0.8159 |

## Banking77 novel-label zero-shot (20 held-out labels, name-only descriptions)

dense proto 0.7588 · sparse proto 0.6800 · TF-IDF proto 0.6188 ·
fused α=0.75 0.7550 (paired Δ vs dense −0.0038, CI95 [−0.019, +0.011] — **fusion no gain here**).

Contrast Appendix A (20newsgroups, hand-written descriptions): fusion +4.9 pts.
Description quality and text length change the answer; H1 must be tested on
sealed multi-domain data with real criteria descriptions, not name labels.

## Pack v0 modes (77-way, test)

desc_dense 0.5805 · desc_sparse 0.4948 · centroid_dense 0.7968 ·
head_dense (compiled LR) 0.8964 · head_sparse (top-256 buckets) 0.8649 ·
head_fused 0.8971 · exemplar_vote 0.6925 · head+exemplar **hurts at every δ** (0.855 @δ=0.25).

## Conclusions adopted into the design

1. **Packs compile linear heads, not just centroids.** Centroids lose ~9 pts;
   compiled heads recover LR accuracy inside lookup+dot runtime (H2 path).
2. **Exemplar vote default δ=0** until a longer-state task (triage) shows value.
3. **Sparse head needs more buckets** (top-256 → 1024+ or full INT8): 0.865 vs 0.903 full.
4. **Fusion weights are regime/domain-specific** — sweep on dev per pack; no global α.
5. Name-only option descriptions are weak (0.58 @77-way): description authoring
   is a first-class pack input, per spec §6 warnings.

## Not yet done (Phase 0′ remaining, per spec §10)

- Teacher generation throughput/quality gate (local LLM; needs runtime choice).
- Real triage seed data + sealed benchmark authoring (needs Mikey's workflow data/decisions).
- HTTP server + end-to-end latency incl. JSON (Phase 4 in spec; CLI parity done).
- Tier C measurement (no Pi on desk — simulated only).
