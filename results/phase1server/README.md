# Phase 1 increment — Rust pack loader + HTTP server (2026-12-11)

Artefacts: `banking77_pack_rust.json`, `http_bench.json`.
Code: `serve/sketch/src/{pack,server}.rs`, `eval/{pack_rust_eval,http_bench}.py`.
Pack rebuilt as v1 (sparse head 1024 buckets, 3.7 MB; supersedes phase0prime v0).

## Rust pack scoring vs Python (Banking77 official test, 3,080)

| mode | Python | Rust |
|---|---|---|
| desc_dense | 0.5805 | 0.5805 |
| desc_sparse | 0.4948 | 0.4945 |
| centroid_dense | 0.7968 | 0.7958 |
| head_dense | 0.8964 | 0.8968 |
| head_sparse | 0.8990 | 0.8990 |
| **head_fused** | **0.9149** | **0.9156** |
| head_fused_ex0.25 | 0.8662 | 0.8630 |

Compiled-pack head fusion (91.5%) now beats the TF-IDF+LR baseline (91.1%)
at lookup+dot runtime cost. Binary-code decode verified against blended
prototypes (pack test). `cargo test` 4/4.

## HTTP end-to-end (localhost, sequential, pack loaded)

- 77-option pack decision: n=400, acc 0.920 (subset), **p50 0.71 ms, p95 1.06 ms, p99 1.27 ms**
- Dynamic 3-question request (choice+score+noul, unknown domain): **p50 0.54 ms, p95 0.91 ms**
- Server: std-only HTTP/1.1, thread-per-connection, spec §6 response shape
  (`p_correct` = softmax prob, labelled `calibration_version: none-v0`).

Both inside spec §4 budgets (p50 <2 ms Tier B) with headroom for JSON/HTTP.

## Next increments

1. Calibration fitting for packs (temperature on a held-out split; `p_correct` becomes honest).
2. Teacher generation gate (local LLM runtime decision + audited synthetic corpus).
3. Triage seed data + sealed benchmark (needs Mikey's workflow examples).
4. Dynamic-schema quality: real criteria descriptions (name-only labels are a floor, not the product).
