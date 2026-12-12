<div align="center">

# ⚡ TriSketch

### A decision engine that answers in milliseconds — on the hardware you already own.

State + typed questions in, calibrated answers out. No generated text, no GPU required,<br>
no network round-trip, no per-token bill.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/built%20with-Rust-orange.svg)](https://www.rust-lang.org/)
[![Latency](https://img.shields.io/badge/p50%20decision-0.6ms-brightgreen.svg)](#performance)
[![typed-decisions](https://img.shields.io/badge/typed--decisions-75.0%25-brightgreen.svg)](#performance)

</div>

TriSketch is a *System One* decision engine — the category popularised by Jev and Laya:
typed questions (`choice`, `score`, `noul`) answered with full probability distributions
and **no text generation**. Where those systems put a transformer (or a hosted frontier model)
in the hot path, TriSketch deliberately doesn't.

It represents every text as three cheap, additive **sketches** — a dense static-embedding
lookup, a sparse hashed n-gram sketch, and a structural per-field sketch — and answers
questions by fused prototype scoring against compiled per-schema **Decision Packs**.
The hot path is table lookups, dot products and popcounts in Rust: **sub-millisecond
decisions on a modest CPU**, with calibrated probabilities, conformal abstention,
and structurally guaranteed option-order invariance.

An optional fine-tuned Ettin-32M cross-encoder tier (ONNX or GPU sidecar) handles
hard, judgement-heavy cases when you have the hardware for it.

## Head-to-head

Measured on Laya's public **typed-decisions** benchmark (2,000 decisions; Jev/Laya figures
from Metatext's independent harness):

| | TriSketch (sketch packs, CPU) | TriSketch + Ettin ensemble | Jev (hosted) | Laya classic |
|---|---|---|---|---|
| **Accuracy** | 68.2% | **74.7%** | 72.6% zero-shot | 34.3% zero-shot · 71–76% fine-tuned |
| **Latency** | **~1 ms / request** | 178 ms / request (GPU sidecar) | ~405 ms per 3-question case | seconds on CPU |
| **Calibration (ECE)** | 0.018 fitted (Banking77) | per-pack fitted | 0.079 raw → 0.049 fitted | 0.196 raw → 0.020 fitted |
| **Option-order flips** | **0%** (structural) | 0% | 2.6–5.4% | 12–34% |
| **Runs on** | any CPU, offline | + optional GPU | hosted API only | GPU-class for interactive use |
| **Marginal cost** | ~electricity | ~electricity + GPU time | $0.042 / M tokens | self-host compute |

…plus Banking77 at **90.9–91.5%** (TF-IDF+LR reference: 91.1%; Jev 87% at 72 labels;
Laya 42.5% at 77 labels under its default head budget), at **p50 0.6 ms** end-to-end HTTP.

> **Honest caveat:** on *zero-shot* generalist quality Jev still leads (72.6% vs our
> 35–46% depending on path) — bag-of-ngrams sketches don't reason. Where your schemas
> are known — triage, routing, gating, classification — TriSketch matches or beats
> accuracy while being orders of magnitude faster, better calibrated, and free to run.
> Full measured comparison, including every negative result: [`results/phase1server/COMPARISON.md`](results/phase1server/COMPARISON.md).

## How it works

```mermaid
flowchart LR
    subgraph hot["Hot path — Rust, CPU, every tier"]
        S[State] --> SK[Three sketches<br/>dense INT8 lookup · sparse hash · structural]
        Q[Questions] --> SK2[Option sketches<br/>cached per schema]
        SK --> SC{Fused scoring}
        SK2 --> SC
        SC -->|compiled pack| PK[Linear heads in sketch space<br/>+ prototypes + binary prefilter]
        SC -->|ad-hoc schema| DY[Prototype fusion<br/>dense + sparse]
    end
    PK --> CAL[Calibration + policy<br/>temperature · conformal · act/escalate/defer]
    DY --> CAL
    CAL -.->|low confidence, optional| ET[Ettin-32M joint<br/>cross-encoder tier]
    ET --> CAL
```

- **Dense sketch** — distilled static token table (7.4 MB, INT8), mean-pooled. No transformer forward pass, ever.
- **Sparse sketch** — signed hashed word uni/bigrams + char 3–5 grams into 32k buckets (the negation mechanism: "not charged" is a feature).
- **Structural sketch** — per-field segment sketches for JSON/long state; evidence is found by max-pooling over segments. Append-only by construction: new chunks just add.
- **Decision Packs** — per-schema compiled artefacts: linear heads in sketch space, description/centroid prototypes, compile-time-expanded sparse postings, binary codes. Runtime stays lookup + dot + popcount.
- **One calibrated number** — `p_correct`, with per-pack temperature + conformal prediction sets. No second unvalidated "act score" (a lesson learned from Laya's).
- **Order invariance by construction** — options are scored independently, so option order cannot flip answers (0/180 measured flips; Jev: 2.6–5.4%).


## Quickstart

**Requirements:** Rust (stable) for the server; Python 3.12+ only if you want to
retrain packs or run experiments.

```bash
git clone https://github.com/nordicnode/trisketch.git
cd trisketch

# 1. fetch public datasets (Banking77, typed-decisions, CLINC)
python3 -m venv .venv && .venv/bin/pip install huggingface_hub pyarrow
.venv/bin/python data/download_data.py

# 2. build & run (ships with a calibrated Banking77 pack + INT8 table).
#    The default build is sketch/pack only: no ONNX Runtime, no CUDA,
#    nothing downloaded beyond crates.io dependencies.
cargo build --release --manifest-path serve/sketch/Cargo.toml
./serve/sketch/target/release/trisketch serve \
    data/packs/banking77.pack.json 127.0.0.1:8787
```

Then ask it something:

```bash
curl -s -X POST localhost:8787/v1/decide \
  -H 'Content-Type: application/json' \
  -d '{
    "domain_id": "banking77",
    "state": "my card was lost and stolen yesterday, please block it",
    "questions": {
      "intent": {"type": "choice", "instructions": "Which banking intent?",
                 "criteria": {"lost_or_stolen_card": "lost or stolen card",
                              "card_arrival": "waiting for a card to arrive"}}
    }}' | python3 -m json.tool
```

```json
{
  "answers": {
    "intent": {
      "answer": "lost_or_stolen_card",
      "probabilities": { "lost_or_stolen_card": 0.9998, "card_arrival": 0.0002 },
      "p_correct": 0.9998,
      "action": "act",
      "path": "pack",
      "prediction_set": ["lost_or_stolen_card"]
    }
  },
  "model_version": "trisketch-0.1.0",
  "calibration_version": "temp+conformal-v2",
  "pack_version": "banking77-pack-v3",
  "latency_ms": 0.28
}
```

A compiled pack answers any subset of its schema — the 2-option question above
is scored by the 77-option Banking77 pack, restricted to the requested options.
Unknown `domain_id`s work too — the engine falls back to dynamic prototype scoring
(flagged `"path": "dynamic"`, lower confidence by design). Non-Latin-script state
text is refused with `422 {"error": "unsupported_language"}` rather than answered
from English tables.

**Optional accuracy tier (Ettin-32M):** the ONNX tier is opt-in at build time —
`cargo build --release --features ettin` (CPU) or `--features ettin-cuda` (GPU
execution provider) — then set `ETTIN_ONNX=models/ettin32.onnx`. The GPU sidecar
(`train/ettin_sidecar.py`, then `ETTIN_SIDECAR=http://127.0.0.1:8790`) works with
the default build. If the `ort` build script cannot download prebuilt ONNX
Runtime binaries in your environment, supply a system/pip `libonnxruntime` via
`ORT_LIB_LOCATION=<dir> ORT_PREFER_DYNAMIC_LINK=1` and put that dir on
`LD_LIBRARY_PATH` at runtime.
See [`MODEL_CARD.md`](MODEL_CARD.md) for what it does and doesn't buy you.

## Performance (measured on an i5-9400, 6-core AVX2, 16 GB RAM)

| Workload | Accuracy | Latency |
|---|---|---|
| Banking77 pack, 77 options (HTTP, localhost) | 91.3% (400-doc subset) | **p50 0.6 ms**, p95 0.9 ms |
| Dynamic schema, 3 questions (choice+score+noul) | — | **p50 0.5 ms** |
| typed-decisions, sketch packs (5Q/request) | 68.2% | p50 1.1 ms |
| typed-decisions, + dual Ettin ensemble (GPU sidecar, calibrated) | **75.0%** | p50 118 ms, ECE 0.043 |
| typed-decisions, + dual Ettin ensemble (CPU ONNX) | 74.7% | p50 989 ms |
| Concurrency: 8 clients × pack decisions | 0 errors | 2,463 req/s |

Calibration on Banking77 test: **ECE 0.018** after per-pack temperature fitting
(0.53 before — shipped probabilities are meaningless until fitted, so packs carry
their calibration with them). Conformal coverage verified at 91% for a 90% target.

## API

`POST /v1/decide` — deliberately close to the Jev/Laya shape for easy migration,
with two deliberate divergences: `domain_id` selects compiled packs/calibration, and
the confidence field is named **`p_correct`** (a calibrated probability of correctness —
*not* Jev's distribution statistic; a compat adapter must translate, never silently reuse).

```jsonc
{
  "domain_id": "support-triage@v3",          // optional; enables compiled pack mode
  "state": {"subject": "Charged twice", "body": "I was billed twice for March…"},
  "questions": {
    "department": {"type": "choice", "instructions": "Which team should handle this?",
                   "criteria": {"billing": "invoices, payments, refunds",
                                "technical": "bugs, outages, system errors"}},
    "urgency":    {"type": "score",  "instructions": "How urgent is this?",
                   "criteria": {"0_low": "can wait", "1_mid": "soon", "2_high": "blocking"}},
    "churn_risk": {"type": "noul",   "instructions": "Does the user threaten to cancel?"}
  },
  "policy_profile": "triage-default"         // optional, server-registered only
}
```

Every response is auditable on its own: answer, full probabilities, `p_correct`,
`action` (act / escalate / defer), conformal `prediction_set`, which `path` answered
(`pack` / `dynamic` / `pack+ettin`), model + calibration + pack versions, latency.

## Repository map

```
serve/sketch/     Rust server: sketcher, scorer, pack loader, ONNX Ettin tier
serve/assets/     INT8 static table + tokenizers (in-tree, clone-and-run)
train/            Python reference impl, pack compiler, calibration, experiments
eval/             metrics, promotion gate, drift monitor, sealed benchmark tooling
data/packs/       compiled packs (Banking77 + typed-decisions workflows)
results/          every measured result, including the negative ones
prototypes/       early proxy experiments
docs/spec         fast-decision-engine-experiment-spec.md — design + hypotheses H1–H8
```

Key docs: [`MODEL_CARD.md`](MODEL_CARD.md) · [`results/phase1server/COMPARISON.md`](results/phase1server/COMPARISON.md) · [experiment spec](fast-decision-engine-experiment-spec.md)

## Limitations (stated plainly)

- **Zero-shot judgement**: Jev-class hosted models are better at arbitrary novel
  questions. TriSketch's dynamic mode is a bag-of-ngrams prototype scorer — strong
  on topic/intent, weak on reasoning, coreference, and long-range structure.
- **English only** in v0.1 (unsupported scripts error explicitly rather than answering wrong).
- **Calibration is per-pack**: a new domain ships uncalibrated-labelled until it has
  a calibration set. Dynamic mode ships raw (temperature 1).
- **Ettin tier on CPU is slow** (~120 ms/question): GPU sidecar or sketch packs are
  the right defaults on modest hardware.

## Development

```bash
cargo test --release --manifest-path serve/sketch/Cargo.toml   # Rust unit tests (default build)
cargo test --release --features ettin --manifest-path serve/sketch/Cargo.toml  # + Ettin tier
./serve/sketch/target/release/trisketch bench                  # in-process micro-benchmarks
.venv/bin/python train/parity_check.py                         # Rust ↔ Python parity gate
.venv/bin/python eval/http_bench.py                            # end-to-end latency bench
```

Python training/evaluation environments: `.venv` (CPU; numpy/scikit-learn/model2vec),
`.venv-gpu` (PyTorch CUDA for Ettin training — see `train/ettin_ft_*.py`).
Notable experiments in `train/`: sketch ablations, table fine-tuning, residual-metric
collapse (H3), escalation failures (H8), synthetic-schema pretraining — each recorded
in `results/` with its verdict, including the ones that didn't work.

## Licence & data attribution

Code: [Apache-2.0](LICENSE). Bundled static table derived from Potion-base-8M (MIT;
teacher BGE-base-en-v1.5). Datasets (downloaded, not redistributed): Banking77
(CC-BY-4.0), CLINC150, 20newsgroups, typed-decisions (Laya suite mirror).
No Jev or Laya weights are used or shipped; Laya classic appears only as a
benchmark baseline in evaluation scripts.

