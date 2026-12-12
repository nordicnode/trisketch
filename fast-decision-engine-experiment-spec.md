# Fast Decision Engine — Experiment Specification (v2, TriSketch design)

Status: experiment design, ready to build against. Nothing here is a measured
result unless explicitly labelled. Prototype measurements in Appendix A were
run 2026-12-11 on the target machine (i5-9400) and are labelled proxy-task
results, not decision-benchmark results.
Date: 2026-12-11 (v2). Supersedes the v1 transformer-cascade design of the
same date; `SPEC-REVIEW-2026-12-11.md` lists the defects in v1 that this
revision fixes (latency roofline, missing dev split, underpowered gates,
head/cache contradiction, §12 prerequisites). Builds on
`decision-model-design-plan.md` (2026-10-24) and the 2026-12-11 research
report cited in §13 (not yet committed to this repo — see §13 note).
Where this spec and earlier plans disagree, this spec wins.

---

## 1. The experiment in one paragraph

Build and test a local decision engine — state plus typed questions in,
typed answers with calibrated probabilities out, no generated text — that
runs in **low single-digit milliseconds on a CPU-only machine**, by refusing
to run a transformer in the hot path at all. The design under test,
**TriSketch**, replaces per-request neural encoding with three additive,
cacheable text sketches computed by table lookup and hashing: a dense
static-embedding sketch (distilled token vectors, mean-pooled), a sparse
lexical sketch (signed hashed word/character n-grams), and a structural
sketch (segment- and field-bound dense sketches for JSON/long state).
Questions are answered by fused prototype scoring — cosine to compiled
option vectors in dense space plus sparse-space dot products over an
inverted index, optionally corrected by a small identity-anchored learned
residual — not by joint encoding. Per-deployment schemas are *compiled*
offline into Decision Packs (option prototypes, exemplars, binary codes,
calibration) so runtime is adds, dots, and popcounts. A small joint
cross-encoder (Ettin-32M) exists only as an optional escalation tier for
cases the sketches flag as relational/negated/hard. Probabilities are a
contract: per-pack temperature, conformal-style abstention, and published
reliability numbers. Success or failure is decided on sealed benchmarks
and measured latency on the named hardware against pre-registered kill
criteria (§11), not demos.

### 1.1 Why break from the transformer-in-the-loop design

- v1's own arithmetic (review B2): Ettin-68M needs ~10.8 GFLOP at seq 128;
  the target CPU's FP32 roofline makes v1's Tier B/C latency targets
  physically unreachable. A transformer core cannot be "extremely fast" on
  an i5-9400 or a Pi 5 at batch=1, whatever the runtime. The sketch core's
  entire compute for a 512-token state is ~10⁶ elementary ops (§4) —
  three orders of magnitude less.
- Static lookup is measured, not hypothetical: SwiftEmbed (Rust,
  Potion-base-8M) serves embeddings at 1.12 ms p50 end-to-end HTTP and
  50k req/s; Qdrant measured 14 µs p50 for a single in-process query
  embedding with a faster tokenizer. Tokenisation, not pooling, dominates
  static inference — so we either use a fast tokenizer or skip BPE.
- Prototype experiments on this machine (Appendix A, 20newsgroups proxy):
  static-encode ~0.04 ms/doc in Python vs 3.9 ms/doc for sklearn TF-IDF;
  dense+sparse prototype fusion reached 80.8% zero-shot accuracy on unseen
  labels vs 75.9% (dense alone) and 72.8% (sparse alone).
- The honest weakness is inherited and measured, not hidden: sketches are
  bag-like. Negation beyond bigrams, fine relational distinctions, and
  coreference are where they lose to joint encoding. Those cases are
  routed to escalation or abstention (§5.5), and H1/H8 exist to price them.

### 1.2 Non-goals

- Not a chatbot, reasoning model, or text generator.
- Not a replacement for exact rules; deterministic checks stay in code.
- No Jev weights, no distillation from the Jev API, no Laya weights shipped
  as ours. Laya classic is a locally-run benchmark baseline only.
- No image/audio/video primitives in v1.
- No claim of Jev-level zero-shot quality. Positioning: "compiled fast
  specialist with calibrated abstention; dynamic schemas degrade
  gracefully to prototype fusion."

---

## 2. Evidence base (carried from v1, condensed)

### 2.1 Jev (TypeSafe) — quality reference

Hosted only (`POST /v1/systemone`, `jev-1.14.0`, $0.042/M input tokens).
Primitives `choice` (≤255 options), `score`, `noul`, experimental `box`.
Its `confidence` is a distribution statistic, not P(correct) — vendor warns
against acting on it. Independent evaluation: strong ranking, threshold-
shifted probabilities (prompt-injection AUROC 0.978, 73.3% @0.5),
option-order flips 2.6–5.4% (benchmark identity must be pinned before
quoting — ≥5 projects share the JevBench name). Architecture/training
(RLCD) undisclosed.

### 2.2 Laya — architecture reference and cautionary tale

Classic line (ModernBERT-large 421M / mmBERT 322M, Apache-2.0): option-marker
softmax, all questions in one pass but a fixed head token budget collapses
at 77 options (0.425 Banking77 vs Jev 0.870 @72 — unmatched, indicative
only). Ships ECE 0.466→0.081 only after per-(type, k) temperature refit.
`act_probability` is useless (AUROC 0.30 vs confidence 0.77): ship one
calibrated number + policy code, no second head. English checkpoint scores
0.000 @ 0.952 confidence on Khmer — route unsupported scripts explicitly.
Since Nov 2026 the default Laya is "Vega" (head on a frozen 0.8B+ reader):
the open reference left the modest-hardware niche entirely. Base Laya
checkpoints score 0.362 vs 0.461 majority on typed-decisions (metric
identity unverified — do not quote comparatively until pinned).

### 2.3 Landscape lessons adopted

- Hosted System-One models are mostly 4–27B decoder readouts at
  $0.004–0.24/M tokens; local wins on latency/privacy/offline, not cost.
- Public benchmarks in this class are overfit/contaminated; selection uses
  our sealed benchmark (§9), public sets for reporting only.
- RLCD evidence is weak for pure supervised settings: cross-entropy +
  temperature matched/beats RL arms on ECE when full labels exist. v2
  trains supervised proper losses throughout; RLCD is a deferred ablation.
- Boring baselines are strong on fixed labels (TF-IDF+LR 87.8–91.5%
  Banking77). The engine must win on dynamic schemas, multi-question
  amortisation, and calibrated selective accuracy — hence compiled packs
  and prototype fusion, not a bigger encoder.

### 2.4 New evidence behind TriSketch (2025–2026, read 2026-12-11)

- **Static distilled embeddings** (Model2Vec/Potion): token lookup +
  mean pool, tokenizer is the bottleneck (Qdrant: tokenisation 61% of
  wall time pre-fix, 14% after; single-query p50 39 µs→14 µs). Potion-base-8M:
  vocab 29,528 × dim 256 (measured locally), MIT. Truncating dims of a
  PCA-ordered table degrades badly (measured: 256→128 −4 pts, →64 −13 pts
  on the proxy) — ship full dim, INT8-quantised (measured lossless).
- **Hashed features work**: Bloom/hash embeddings match full embeddings at
  1/5 size (sometimes better); byteSteady (byte n-gram hashed embeddings +
  linear head) is competitive with fastText/ConvNets; fastText subwords
  give OOV robustness. Signed hashing + char n-grams are the sparse sketch.
- **Learned sparse retrieval** (SPLADE family): sparse vectors + inverted
  index score in sub-ms; expansion is paid at index/compile time. We borrow
  compile-time expansion (option sparse vectors enriched with static-table
  neighbours), not a neural sparse encoder at runtime.
- **HDC** (bind/bundle/per scarce): reported NLP accuracy ceilings ~75–85%
  make pure HDC a weak core, but its binary-code/popcount scoring and
  field-binding ideas are adopted inside TriSketch (binary prefilters,
  field-bound structural sketch) rather than as the representation.
- **Tensor/polynomial sketches**: degree-2 feature interactions without
  materialising pairs — kept as an *ablation* (pair sketch) for negation,
  not core, because bigrams already capture most local negation cheaply.
- **Prototype fusion measured locally** (Appendix A): dense+sparse fused
  zero-shot 80.8% > either alone; learned metric heads trained on few
  option sets *destroyed* unseen-label accuracy (random bilinear 42%,
  diagonal 68% vs 76% cosine) and only recovered parity under heavy
  identity regularisation. Lesson encoded as H3: learned corrections must
  be identity-anchored and trained over many distinct schemas, or not at
  all.

---

## 3. Hypotheses (falsifiable, with power)

Primary slices, estimators, and n are pre-registered per hypothesis in §9.3.
"Points" = accuracy percentage points on the sealed benchmark unless stated.
Pass/fail uses paired-bootstrap CIs: a claim passes only if its CI excludes
the threshold on the favourable side; otherwise it is a tie (iterate or
widen n), never a silent pass.

- **H1 — Sketch core viability.** Fused TriSketch scoring beats dense-only
  and sparse-only prototype scoring by ≥3 pts on unseen-schema tasks, and
  beats TF-IDF-cosine prototypes by ≥3 pts (same tasks, same descriptions).
  *If false:* drop the losing sketch; if both lose to TF-IDF, the dynamic-
  schema claim is abandoned and v1 becomes fixed-schema packs only.
- **H2 — Compiled packs win fixed schemas.** For registered schemas, pack
  scoring (prototypes blended with seed-example centroids + exemplar vote)
  is within 2 pts of TF-IDF+LR trained on the same seed data, at ≤1/10th
  its single-decision latency in our Rust server. *If false:* packs add
  nothing over a linear gate; ship gate + dynamic prototype path only.
- **H3 — Identity-anchored residual helps only with schema diversity.**
  A low-rank residual correction `score += (Us)·(Vo)` (V init 0, heavy
  decay to identity) trained over ≥300 distinct synthetic schemas improves
  unseen-schema accuracy ≥2 pts over pure prototype fusion; trained over
  <30 schemas it does not (replication of Appendix A failure mode).
  *If false:* ship pure prototype fusion; no learned metric head in v1.
- **H4 — Calibration contract.** Per-(type × log-k bucket × mode)
  temperature + Mondrian conformal abstention achieve, on sealed seed
  domains: ECE ≤0.05 (estimator fixed in §9.3) and selective error ≤5%
  among acted decisions at ≥80% coverage. *If false:* ship labelled
  "uncalibrated — human review required" or not at all. Hard gate.
- **H5 — Structural order invariance.** Because options are scored
  independently, option-order flips on sealed sets ≤0.5% (ties/float
  noise only), without any permutation training. *If false:* a bug or
  hidden order-dependence exists; find and fix before any quality claim.
- **H6 — Many options flat.** With binary prefilter + exact rescoring,
  accuracy at k=77/255 (same target, growing distractor sets) degrades
  ≤5 pts vs k=20; the degradation curve is published either way.
  *If false:* cap v1 at the largest supported k and say so in the API.
- **H7 — Additive incremental state.** Sketch-of-append (add chunk sketch,
  renormalise) loses ≤1 pt vs full-state sketch on multi-turn slices, at
  cost proportional to the new chunk. *If false:* incremental mode is
  removed; packs cache full-state sketches only.
- **H8 — Escalation earns its keep.** Ettin-32M joint cross-encoding on
  sketch-flagged hard cases (low margin, negation/relational stress)
  recovers ≥50% of sketch errors on those slices at ≤20% traffic share.
  *If false:* drop Tier-2; abstention is the only hard-case path in v1.

---

## 4. Hardware tiers and latency budgets (roofline-checked)

Measured target machine (this workstation, 2026-12-11): i5-9400 6-core
AVX2 (no AVX-512/VNNI), 16 GB RAM, GTX 1660 Super 6 GB. Tier definitions:

| Tier | Hardware | Role |
|---|---|---|
| A | i5-9400 + GTX 1660 Super, 16 GB | Training + escalation GPU; sketch path still runs on CPU (GPU launch overhead loses at this op size) |
| B | CPU-only 4–6-core AVX2, 8–16 GB | Primary serving claim |
| C | Raspberry Pi 5 (4× Cortex-A76), 4–8 GB | Stretch; **simulated until a Pi is on the desk — simulated numbers labelled simulated** |

Compute budget for the sketch path (the reason these targets are now
physical): state ≤512 tokens → dense adds 512×256 ≈ 131k FMA; sparse
hashing ≈5k hash+add ops (word uni/bi + char 3–5 grams); scoring k=255
options → dense dots 65k MAC + binary prefilter 255×4 popcounts; optional
exemplar vote over 2,000 exemplars ≈ 512k INT8 MAC. Total ≲1M MAC ≈
sub-millisecond on any tier; tokenisation and JSON/HTTP overhead dominate,
which is why budgets below are end-to-end and still loose.

Latency targets, hot server, batch=1, tokenisation included, p50/p95:

| Case | Tier A/B CPU path | Tier C (Pi 5, INT8) |
|---|---|---|
| Sketch decision, 1 Q, state ≤256 tok, k≤255, compiled pack | p50 <2 ms, p95 <5 ms | p50 <8 ms |
| Sketch decision, 10 Q same state, compiled packs | p50 <3 ms, p95 <8 ms | p50 <15 ms |
| Dynamic schema (options sketched per request, k≤255, 1 Q) | p50 <4 ms | p50 <12 ms |
| Escalation (Ettin-32M joint, 1 Q ≤256 tok) | GPU FP16 p50 <8 ms; CPU opt-in p50 <80 ms | not served |
| Cold start (process → first decision, sketch only) | <1 s | <2 s |
| Memory resident (sketch tables + packs + server) | <500 MB RAM; escalation adds <1 GB VRAM | <500 MB |

Rules: headline = batch=1 end-to-end; batched throughput reported
separately; every number names hardware, precision, seq len, question and
option counts, thread count, runtime version; p95 is a first-class budget
because cascade tails are sums of stages. Sub-millisecond *compute* claims
are fine for sketches; sub-millisecond *end-to-end HTTP* claims must be
measured, not assumed.

---

## 5. Architecture: TriSketch

### 5.1 Overview

```
request (state, questions, domain_id/policy_profile)
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ SKETCHER (Rust, CPU, all tiers)                               │
│  tokenise (fast splitter + char grams; NO BPE in hot path)    │
│  dense sketch  : mean of INT8 token vectors (dim 256)         │
│  sparse sketch : signed hash(word 1–2g, char 3–5g) → 2^15     │
│  structural    : dense sketches per segment/field, bound      │
│                  with field-hash vectors, concatenated        │
│  state sketch is additive → cache by state hash; append = add │
└──────────────┬────────────────────────────────────────────────┘
               ▼
┌───────────────────────────────────────────────────────────────┐
│ SCORER (per question, options independent → order-invariant)  │
│  compiled pack? → pack prototypes/exemplars/binary codes      │
│  dynamic?       → sketch options + instruction on the fly     │
│  score = α·cos_dense + β·dot_sparse + γ·exemplar_vote         │
│        + (optional, H3) identity-anchored low-rank residual   │
│  primitives: choice=softmax(scores); score=ordinal head (§5.4)│
│              noul=proposition sketch logit (§5.4)             │
└──────────────┬────────────────────────────────────────────────┘
               │ margin < threshold / stress flags
               ▼
┌───────────────────────────────────────────────────────────────┐
│ ESCALATION (optional, Tier A GPU / Tier B opt-in CPU)         │
│  Ettin-32M joint cross-encoder (state+question+options)       │
│  still unsure → abstain (conformal/policy layer, §8)          │
└───────────────────────────────────────────────────────────────┘
Calibration + policy wraps every path (§8): temperature per
(type × log-k × mode), Mondrian conformal sets, act/escalate/defer
from a per-domain cost matrix. One calibrated number: `p_correct`.
```

### 5.2 The three sketches

1. **Dense sketch.** Token → 256-d INT8 vector from a static table
   (init: Potion-class distilled table, MIT; then task-fine-tuned, §7.3).
   Sketch = L2-normalised mean. Unknown words fall back to char-gram
   vectors: the table also carries entries for hashed char 3–5-grams
   (Bloom-style shared buckets, 2^14 buckets × 64-d projected up) so OOV
   and typos still contribute. Table size: 29.5k×256 B ≈ 7.5 MB INT8 +
   char table ≈ 2 MB. No transformer tokenizer in the hot path: a Rust
   Unicode-aware splitter (lowercase, split on non-alphanumerics, keep
   field paths as tokens) — tokenisation was the measured bottleneck for
   static models, and our splitter is simpler than WordPiece.
2. **Sparse sketch.** Signed hashing (alternate_sign) of word unigrams,
   word bigrams, char_wb 3–5-grams into 2^15 buckets, L2-normalised.
   Stored sparse (top ~256 buckets by |value| retained, INT8 weights).
   Bigrams are the negation mechanism ("not charged", "never arrived").
   Measured proxy: hashed-sketch LR 80.0% vs TF-IDF-LR 85.2% fixed-schema
   (Appendix A) — the sparse sketch alone is weaker; its job is exact-
   token evidence inside the fusion, where fusion measured +4.9 pts over
   the best single sketch zero-shot.
3. **Structural sketch.** For JSON/long states: split state into segments
   (JSON fields flattened to `path: text` chunks; long text by paragraph/
   message). Each segment gets its own dense+sparse sketch; the state
   representation is the set of segment sketches, scored by max-pooled
   similarity per option (option evidence usually lives in one segment),
   plus a bound whole-state sketch: segment_sketch ⊙ field_hash_vector
   (±1 vectors, HDC-style binding) summed — field provenance survives
   pooling ("subject says X" ≠ "body says X"). Additive by construction:
   appending a segment adds its sketch; no cross-segment attention exists
   to lose. Retrieval is unnecessary at sketch cost — score over *all*
   segments (≤256 segments × 256-d dots is still trivial), which removes
   v1's retrieval-drops-evidence failure mode entirely.

### 5.3 Scoring

Per question, per option o (independent → H5 structural):

```
dense_o  = cos(dense_state,  dense_option_q)
sparse_o = dot(sparse_state, sparse_option_q)      (inverted index over pack postings)
struct_o = max over segments of cos(seg, option_q)  (JSON/long states)
ex_o     = exemplar vote (packs only, §5.6)
score_o  = α·dense_o + β·sparse_o + γ·struct_o + δ·ex_o   (+ residual if H3 passes)
p = softmax(score / T[type, logk-bucket, mode])
```

- `option_q`: option text sketched *with* the question instruction
  available as a separate sketch: `option_q = normalise( [opt; instr] fused )`
  via the same sketchers on `instruction + " " + option_name + " " + description`.
  Cache key is `(instruction_hash, option_hash)` — stated honestly,
  unlike v1: dynamic questions pay option sketching per (instruction,
  option) pair, which is still just lookups over ~10 tokens.
- Fusion weights (α,β,γ,δ): global defaults fitted on dev, optionally
  per-domain in packs. Proxy evidence: dense weight ~0.75 of z-scored
  scores was best of {0.25, 0.5, 0.75} tested; sweep properly in Phase 1.
- Many options (H6): binary codes `sign(dense)` (256 bits = 32 B/option)
  prefilters by Hamming distance (popcount scan; 255 options = 8 KB,
  microseconds), exact fused rescore on top-64. Prefilter recall@64 is a
  published metric with a ≥99.5% gate on seed tasks — a missed prefilter
  is a hard ceiling, so it is measured, not assumed. Hierarchical choice
  is **removed from v1** (v1 §5.5 math was incoherent; flat scoring over
  cached codes is cheap enough to test first).

### 5.4 Primitives

- `choice`: softmax over option scores (above).
- `score` (ordinal 2–10 levels): levels are options scored identically,
  but probabilities come from a **cumulative-link ordinal head** over the
  level scores (learned thresholds), trained with RPS + CE. Expected
  value returned alongside the distribution. (v1's softmax-over-levels
  treated ordinal as nominal; fixed here.)
- `noul`: the instruction is converted to a *proposition sketch* at
  compile/request time (instruction text with interrogative frame
  stripped by template rules + sketch; training data teaches the format —
  synthetic noul items always present proposition form). `p = sigmoid(s)`
  where s is the fused score of (state, proposition) vs a learned null.
  Complement coherence is then measurable and near-structural: sketching
  the negated proposition flips the bigram features ("not" grams), and
  evaluation (§9.2) reports |p(q)+p(¬q)−1| with a ≤0.1 gate.
- `multi`/`rank`: gated extensions, own evaluation required. Abstention
  is policy (§8), never a primitive.

### 5.5 Escalation tier (demoted, optional)

Ettin-32M joint cross-encoder (10 layers, hidden 384 — FLOP-feasible:
~13M non-embedding params → ~6.6 GFLOP @seq256, ~2–6 ms on the 1660 S,
tens of ms CPU). Triggered per-question by low calibrated margin or
stress flags (negation/relational patterns from a small pattern list —
flagged, never silently routed). Served on Tier A GPU by default, opt-in
CPU on Tier B, never on Tier C. If H8 fails, this tier is deleted and
abstention carries hard cases. ModernBERT-base is retained only as a
distillation teacher candidate (§7.4), not a serving tier.

### 5.6 Decision Packs (the compile-time bet)

A pack is the compiled artefact for one registered schema
`(domain_id, question instructions, option set)`:

- **Prototypes**: per option, dense vector = blend of description sketch
  and seed-example centroid sketch (blend weight fitted on dev; pure
  description = dynamic-schema behaviour, pure centroid ≈ fixed-schema
  ceiling — the blend is the dial between them).
- **Sparse postings**: option sparse vectors (inverted index), enriched
  at compile time with expansion terms — top static-table neighbours of
  the option's dense prototype mapped back to sparse buckets
  (SPLADE-style expansion, paid once, offline).
- **Exemplars**: INT8 dense sketches (+ sparse ids) of up to 2,000
  labelled seed examples per pack; runtime vote = margin-weighted kNN
  share among top-10 (δ in §5.3). Pack cap ≈512 KB dense.
- **Binary codes**, per-pack fusion weights, temperature + conformal
  quantiles (§8), hierarchy-free flat option list with hashes.
- Compiler inputs: seed examples or synthetic examples (§7.2), option
  descriptions, teacher soft labels optionally. Compiler is a training-
  pipeline job on Tier A; packs are versioned, signed by manifest hash,
  and hot-swappable. A deployment without a pack uses dynamic scoring
  at lower calibrated confidence — same code path, pack = cache.

### 5.7 Incrementality, caching, JSON

- State sketch cache: `(state_hash, table_version)` → sketch (≈1–3 KB),
  LRU 10k states (≤30 MB — v1's 524 MB token-embedding cache is gone).
- Append-only: sketch is a sum; new chunk adds its sketch (H7 tests the
  accuracy cost against full re-sketch; normalisation effects measured).
- JSON: flatten to field-path segments (§5.2.3); numbers bucketed by
  magnitude into tokens (`amt:<log-bucket>`) — schema-free, no per-field
  statistics to break on unseen fields; key order irrelevant by
  construction (no shuffle augmentation needed, unlike v1).

### 5.8 Language / OOD routing

English-first (adopted default, §12). Script/language heuristic before
sketching: unsupported script → explicit `unsupported_language` error,
never a confident answer (Laya Khmer lesson). Latin-script non-English
will sketch in English tables and degrade — stated limitation; a
language-ID gate is a Phase 3+ candidate measured against false-reject
rate. Multilingual arm deferred post-v1.

### 5.9 Serving stack

Rust server, no per-request Python: fast splitter + hash sketching +
INT8 table lookups + popcount/dot kernels (AVX2 on Tier B, NEON SDOT on
Tier C). Sketch path needs no ONNX at all (pure Rust arithmetic on
tables) — ONNX Runtime is used only for the optional escalation model.
This deletes v1's biggest Phase-4 risk (Rust/ORT/CUDA-graphs) from the
critical path. HTTP: minimal JSON (serde_json, arbitrary_precision for
canonical field flattening). Concurrency: sketch state is immutable
tables + per-request scratch; concurrency tested at 1/8/32 clients.

---

## 6. API specification (v1)

Close to the Jev/Laya wire shape for migration ease, with deliberate
divergences documented. Request carries an explicit **`domain_id`** and
optional **`policy_profile`** (server-side, versioned; client may only
pick among server-registered profiles — no ad-hoc thresholds, which would
break the calibration contract):

```json
{
  "domain_id": "support-triage@v3",
  "state": {"subject": "Charged twice", "body": "I was billed twice for March..."},
  "questions": {
    "department": {"type": "choice", "instructions": "Which team should handle this?",
      "criteria": {"billing": "invoices, payments, refunds",
                   "technical": "bugs, outages, system errors",
                   "other": "everything else"}},
    "urgency": {"type": "score", "instructions": "How urgent is this?",
      "criteria": {"0_not_urgent": "can wait days", "1_soon": "within a day", "2_blocking": "work stopped"}},
    "churn_risk": {"type": "noul", "instructions": "Does the user threaten to cancel or leave?"}
  },
  "policy_profile": "triage-default"
}
```

Constraints: 1–50 questions; `choice` 2–255 options; `score` 2–10 levels
(criteria dict for both — v1's list/dict inconsistency fixed); state text
or JSON ≤8,192 tokens pre-segmentation (sketching is linear-cost, so this
is a sanity cap, not an accuracy cliff). Option descriptions short and
concrete; overlapping descriptions remain the top user-error cause and are
called out in docs. Unknown `domain_id` → dynamic-schema path (valid, lower
confidence, flagged `pack: null`).

Response per question: `answer` (option key | level key | probability for
noul), `probabilities` (full distribution; under binary prefilter the
*exact-rescored* distribution over returned candidates plus `prefilter: true`
and the candidate count — never silently renormalised without saying so),
`p_correct` (calibrated P(answer correct) — **named differently from Jev's
`confidence` on purpose**; a Jev-compat adapter must translate explicitly,
never silently), `action` (act/escalate/defer), `prediction_set` (when
profile enables conformal sets, with the group key), `path`
(`pack`/`dynamic`/`escalated`), flags (`incremental`, `prefiltered`).
Per request: `model_version`, `calibration_version`, `pack_version`,
`latency_ms`, profile id. Every decision auditable from the response alone.

Errors (explicit, never silent): malformed → 422 naming question+field;
options over limit → 422; unsupported language/script → 422
`unsupported_language`; `domain_id` unknown is *not* an error (dynamic
path, flagged).

---

## 7. Training plan

### 7.1 Splits (four-way, frozen before training)

**train / dev / calibration / sealed-test**, group-split by source
ticket/thread/template; every augmentation inherits its source example's
split. Dev absorbs *all* adaptive fitting (checkpoint selection, fusion
weights, thresholds, ablation comparisons). Calibration is touched only
by §8 fitting. Sealed is touched only by the promotion gate (§9.3, with an
attempt budget) and final verification. Contamination-checked (n-gram
overlap) against all training corpora and teacher training data where
known.

### 7.2 Data (costed, owned)

Budget reality from the review: dual-labelled seed domains cost
250–750 annotator-hours. Adopted scope: **one seed domain first**
(support-ticket triage, adopted default §12), 5,000 labelled decisions,
single label + adjudicated disagreement sample (10%) + teacher pre-label
with human audit — hours and owner recorded in the phase plan, not assumed.

- **Seed domain** (triage): written decision spec first (label definitions,
  costs). Converted to pack form; also the Phase 0′ workflow proof.
- **Public** (train splits only): Banking77, CLINC150+OOS — converted to
  decision format (descriptions generated and human-checked for a 200-label
  sample; conversion is itself an audited artefact, since intent datasets
  have no descriptions). MASSIVE only if multilingual arm revives.
- **Synthetic schema corpus** (the generalisation engine): ≥300 distinct
  schemas (H3 threshold) × ~200 decisions each, generated by a locally-run
  open-weight teacher (Apache-2.0 Qwen/Gemma-class) on the 1660 S.
  *Teacher gate before scale-up*: teacher must score ≥80% of its own
  gold-checked sample (500 human-audited rows, rejection halts generation).
  Generation throughput measured in Phase 0′ and the corpus size set from
  measured tokens/sec, not aspiration. Hard negatives mandatory: near-
  neighbour options (embedding-mined, not random — random distractors make
  k=255 artificially easy and miscalibrate), negation, label-wording traps,
  adversarial instructions inside state, contradictory criteria.
- **Calibration**: 1,500–2,500/domain (dev-sized, since §8 groups multiply).
- **Sealed**: §9.3 sizes; created before Phase 1 training, hash-frozen,
  authored independently of the synthetic generators (different templates,
  disjoint fictional domains for unseen slices).

Augmentations (each ablated once, Phase 2): option-description
paraphrase/dropout; distractor-count sampling with hard-negative mix;
state paraphrase; JSON↔text rendering. Option-order permutation training
is **not** needed (H5 structural) — kept only as a regression test.

### 7.3 Model training (sketch-native, GPU-light)

Everything trains in PyTorch on the 1660 S (small models, seq-free):
1. **Head/fusion first** (hours): freeze Potion-init dense table; train
   fusion weights, sparse bucket weights (Bloom-style trainable bucket
   scalars), ordinal thresholds, temperature-ready logits (CE + Brier;
   RPS for `score`).
2. **Task-adapt the tables**: fine-tune dense token rows that occur in
   training (sparse updates) + char-bucket vectors; identity-anchor
   regularisation on any learned metric (H3). Early-stop on *unseen-schema
   dev* accuracy — the Appendix A collapse (learned metric 76%→42% on
   unseen labels) is the monitored failure mode, with cosine-prototype
   accuracy reported per epoch as the floor that must not be crossed.
3. **Pack compiler** consumes trained tables + seed data (§5.6).
Loss: `CE + λ1·Brier + λ2·RPS(score)`. RLCD deferred post-v1 (supervised
proper losses; §2.3 evidence).

### 7.4 Distillation / teachers

Teacher roles, kept separate: (a) synthetic *data* generator (gated per
§7.2); (b) soft-label distiller for public train data (ModernBERT-large /
GLiClass-class open encoder, quality-gated on gold dev before use — a
0.506-typed-decisions teacher caps the student, and that cap is measured
and recorded, not discovered later). Provenance per row: source, licence,
teacher + version.

### 7.5 Incremental learning

Reviewed corrections (consented, redacted; state *hashes* + sketches, not
raw text by default) enter packs as new exemplars — packs update without
retraining tables. Table-level retraining only via the promotion gate.

---

## 8. Calibration and policy layer

- **Temperature** per (type × log-k bucket {2,3–5,6–10,11–20,21–50,51–255}
  × mode {pack,dynamic,escalated}), fitted on calibration split by NLL,
  refit per pack version and per quantised artefact. ECE ladder (single,
  used everywhere): ≤0.05 "calibrated", 0.05–0.10 ship-with-warning label,
  >0.10 kill (H4/§11). ECE estimator pre-registered in §9.3.
- **Conformal abstention**: Mondrian (per type × mode) split-conformal
  prediction sets for coverage claims; abstention for selective risk uses
  a *separately tuned* threshold on dev (risk–coverage), named honestly —
  singleton-set error is not α-controlled by standard conformal, and the
  spec does not claim otherwise. Subgroup coverage reported per slice.
- **Policy**: act/escalate/defer thresholds per domain from a cost matrix,
  versioned config, chosen via server-registered `policy_profile` (§6),
  printed in every response. No second learned "act" head (Laya lesson).
- **Drift**: rolling ECE/selective-error on reviewed samples; breach →
  escalation-by-default for that domain until recalibrated. New packs
  start uncalibrated-labelled until their calibration set exists.

---

## 9. Evaluation

### 9.1 Suites and sealed discipline

- **Sealed** (selection/promotion): hash-frozen before Phase 1; seed-domain
  slices + unseen-schema slices (disjoint fictional domains) + stress
  slices. Rotated on a published schedule; promotion attempts budgeted
  (≤6 per sealed version) to bound adaptive overfitting; a final slice
  never used by any gate.
- **Public** (reporting only): Banking77, CLINC150+OOS, SST-5-style ordinal,
  prompt-injection gating, triage states. Majority baselines in every table.
- **Stress slices**: k ∈ {20,77,150,255} degradation curves (same target,
  growing hard distractors); zero-shot unseen domains/labels (three
  regimes from review B4 — fixed, novel-label, novel-domain — each with a
  baseline that exists in that regime); JSON robustness; adversarial state
  (injection flips measured per class, not just detection AUROC);
  negation/relational sets; non-Latin scripts vs English tables (must
  error); long-state segment-count curve; append-incremental deltas (H7).
- **Baselines in every table**: TF-IDF+LR, hashed-sketch LR, static+LR,
  prototype-cosine variants (dense/sparse/fused), Laya classic local on a
  pre-registered subset (its ~0.93 s/item CPU cost is budgeted, §10),
  Ettin-32M joint ablation (= escalation tier), Jev published numbers only
  (unless a key appears; unmatched labels/network labelled as such).

### 9.2 Metrics (definitions pre-registered)

Accuracy/macro-F1 per (domain × primitive × regime); Brier (multiclass:
mean Σ_k (p_k−y_k)²) and NLL; ECE top-label, 15 equal-mass bins (stated
estimator — all ECE claims use it); score MAE + RPS; order-flip rate over
4 permutations/item (denominator: items, flip = argmax change); complement
coherence |p(q)+p(¬q)−1| (mean + p95); batch independence as max Δp and
argmax agreement alone-vs-in-20 (gate: agreement ≥99.5%, Δp ≤0.02 —
sketch scoring is per-question independent by construction, this tests
implementation leaks); prefilter recall@64; risk–coverage curves + AUC;
conformal coverage/set-size per group; subgroup coverage; safety AUROC
**and** accuracy at profile threshold; latency p50/p95/p99 + cold start per
tier (§4 protocol, ≥1,000 decisions/cell after warmup, rig pinned:
threads, governor, clocks), escalation rate, cache hit rate, resident
memory; cost/1,000 decisions (electricity + amortised hardware at stated
utilisation scenarios, next to hosted $0.004–0.042/M tokens).

### 9.3 Power, gates, promotion

Sizing (paired bootstrap, 80% power, α=0.05): detecting a 2-pt paired
accuracy delta at ~80% base accuracy needs ≈2,000–4,000 items/slice
(discordance-dependent; exact n computed per hypothesis in Phase 0′ from
pilot discordance). Sealed primary slices are sized accordingly
(≥2,500/domain for H1/H2 claims); smaller slices are reported as
exploratory with CIs, never gated on. H4's ECE ≤0.05 at n=2,500 has noise
floor ≈0.02 — falsifiable, unlike v1's n=500.

Promotion gate (candidate → champion), all on sealed primary slices:
accuracy ≥ champion − CI-overlap test with point delta ≥ +1.0 pt *or*
pure-latency case (≥30% faster, all metrics within tolerance, tolerances
stated per metric in config); Brier ≤ champion +0.005; ECE ≤ champion
+0.01 and ≤ ladder gate; order-flip ≤0.5%; per-slice floors (no primary
slice regresses beyond its CI); latency within §4; parity: Rust sketch vs
Python reference implementation agree on argmax ≥99.9% and max Δp <0.01 on
a 1,000-example parity set (sketch arithmetic is exact integer/float —
tolerance is for float order only). Attempts budgeted per sealed version
(§9.1). Gate implemented in scripts, not prose.

---

## 10. Experiment phases (critical path cut to the core bet)

Estimates part-time; labelling/generation own the calendar. Slips reported
with reasons. Off-critical-path (post-v1 candidates): hierarchy, RLCD arm,
multilingual, Tier C hardware validation, HDC pure variant.

| Phase | Work | Exit criteria | Estimate |
|---|---|---|---|
| 0′ — Spikes + data v0 | Rust sketch micro-benchmarks (splitter/lookup/dot/popcount on Tier A/B CPU); INT8 table export of Potion-init; teacher throughput+quality gate (§7.2); corpus v0: triage seed data (5k) + 300-schema synthetic v0 (small); four-way splits frozen; sealed v1 authored+hashed; baselines (TF-IDF/hash/static LR) on triage | Measured §4 sketch numbers; teacher go/no-go with audited accuracy; pilot discordance → final sealed n per §9.3 | Weeks 1–3 |
| 1 — TriSketch core | Rust sketcher+scorer+pack compiler (v0 packs); Python reference impl for parity; fusion-weight sweep on dev; H5/H6 test batteries | H1, H5, H6 verdicts (CIs); parity gate green | Weeks 3–5 |
| 2 — Training | Table fine-tune + residual (H3) with unseen-dev early stopping; pack blend optimisation (H2); calibration fitting | H2, H3, H4 verdicts; recipe frozen | Weeks 5–7 |
| 3 — Hardening | JSON/structural sketch validation; incremental mode (H7); escalation tier + H8; adversarial/negation slices; drift monitors | H7, H8 verdicts; cascade economics measured | Weeks 7–9 |
| 4 — Serving polish | Rust HTTP server hardening, concurrency, pack hot-swap, Pi 5 run *if* hardware exists (else simulated, labelled); cost accounting | §4 budgets met/revised with data; cold-start measured | Weeks 9–10 |
| 5 — Sealed eval + card | Full §9 suite once on final slice; reliability diagrams; model card with failure modes (TypeSafe-jaggedness style); H1–H8 write-up incl. failures | Publishable card; promotion decisions executed | Week 10–11 |

Milestone that matters: a real triage decision in a real workflow, faster
and safer with the engine than the incumbent rule/heuristic it replaces —
named in Phase 0′ exit (adopted default: support-ticket triage).

### 10.1 Repository and reproducibility

`data/` (pipelines + provenance manifests; no raw customer data),
`train/` (Python/PyTorch), `serve/` (Rust sketcher/scorer/server +
escalation ONNX), `eval/` (harness + sealed tooling; sealed data
access-controlled), `prototypes/` (Appendix A scripts + results),
`configs/`, `results/` (per run: config hash, git SHA, data manifest hash,
metrics JSON, latency rig output). Every run records table version, pack
versions, teacher identity, calibration version, quantisation hashes.
Seeds fixed; nondeterminism (GPU atomics in training) listed. Model card
per release; no silent swaps; versions in every response.

---

## 11. Kill criteria, risks, novelty

### 11.1 Kill criteria (pre-registered, cells aligned to §4/§9.3)

- H1 fails: fused sketch does not beat TF-IDF-cosine prototypes on unseen
  schemas (CI excludes +3 pts) → dynamic-schema claim dead; fixed packs only.
- H2 fails at Phase 2: packs >2 pts below TF-IDF+LR on fixed schemas →
  compiled-pack bet dead; ship linear gate + dynamic path, rescope.
- ECE >0.10 on sealed at Phase 5, or >0.05 with CI excluding 0.05 at the
  Phase 2 calibration gate → "calibrated" claim dead (ship labelled or stop).
- Tier B p95 >8 ms for compiled-pack decision (≤256 tok, k≤255) at Phase 4
  → the speed claim that justifies the design is dead.
- Escalation (if shipped) >20% of traffic at target selective accuracy,
  or Tier-0/pack coverage <30% at ≤1% selective error → cascade economics
  fictional; drop the failing tier.
- H5 flips >0.5% → implementation bug hunt; unresolved at Phase 1 gate →
  stop (order-dependence would invalidate the scoring design).
- Teacher audit (§7.2) <80% gold agreement → synthetic corpus halted;
  experiment pauses until a passing teacher/corpus exists. (Data kill —
  v1 lacked one.)
- Timebox: if Phase 1 exit slips >2× estimate, rescope to pack-only v1
  rather than drifting.

### 11.2 Risks and mitigations

| Risk | Mitigation |
|---|---|
| Sketches lose on negation/relational cases (expected) | Bigrams + structural max-pooling; escalation/abstention routing; dedicated slices; H8 priced honestly |
| Learned residual collapses unseen-label accuracy (measured, Appendix A) | Identity anchor + unseen-schema dev early-stop with cosine floor; H3 kill |
| Synthetic teacher bias/weakness caps quality | Teacher quality gate, human audit, gold validation, provenance; cap measured and published |
| Zero-shot dynamic-schema quality too weak at lookup-table scale | Fusion (measured +4.9 pts proxy); packs for anything repeated; abstention; H1 kill |
| Calibration breaks under shift | Per-pack/group calibration, drift monitors, uncalibrated labelling for new packs (§8) |
| Adversarial state flips decisions (esp. tool-gating-like uses) | Injection slices with per-class selective risk; state treated as data in all training; cost-matrix policy — no autonomous high-stakes actuation in v1 |
| Privacy: sketches/exemplars derived from customer text | Exemplar packs stay on-premise; production corrections stored as sketches+hashes by default; retention/redaction policy before any production logging (§7.5) |
| Benchmark overfitting/contamination | Sealed hash-freeze, rotation, attempt budget, group splits, n-gram overlap checks |
| Market: hosted decisions cheap ($0.004–0.042/M tok) | Compete on latency (ms vs ~240 ms network median), privacy, offline; say so plainly |
| Scope creep to generation/reasoning | §1.2 non-goals enforced at API (no free-text answers) |

### 11.3 Novelty statement (honest version)

Ingredients are all known: static embeddings, hashed features, prototype
scoring, inverted indexes, binary codes, HDC-style binding, temperature +
conformal calibration, cascades. The plausibly novel *combination* — no
public system found doing all of these — is: (1) a transformer-free
decision core whose three additive sketches (dense/sparse/structural) are
trained task-end-to-end over ≥300 schemas with an identity-anchored
residual explicitly guarded against the measured unseen-label collapse;
(2) schema compilation into packs (expanded sparse postings + exemplar
memory + binary prefilters + calibration) as the product unit, with
dynamic ad-hoc schemas degrading to the same scoring code; (3) structural
order invariance and append-only incrementality *by construction*, priced
by H5/H7 rather than trained; (4) published batch=1 end-to-end latency on
named modest CPUs (incl. a Pi-class tier when hardware exists). Defensible
asset = compiler + packs + calibration/eval harness + measured numbers,
not architecture secrecy. Apache-2.0 (assumed, §12) with harness-as-product
is the credible small-player play; 9B+ hosted systems keep winning raw
zero-shot quality.

---

## 12. Decisions (adopted defaults in this revision — override explicitly)

v1 left these open; v2 adopts defaults so Phase 0′ can start. Each is
reversible by editing this section, with downstream sections noted.

1. **Seed domain:** support-ticket triage first (1 domain, 5k decisions).
   Others (tool-call gating, Freebuff Helper) wait for H1/H2 evidence.
2. **First workflow:** real ticket triage in an existing workflow, named
   concretely at Phase 0′ exit with an incumbent baseline to beat.
3. **Name/licence:** working name "TriSketch engine"; Apache-2.0 assumed
   for open release (not decided — flag before any public publish).
4. **Language:** English-only v1; multilingual deferred (§5.8).
5. **Tier C:** simulated/throttled until a Pi 5 exists; simulated results
   always labelled, never headline.
6. **Jev API:** published numbers only (no key assumed); baseline tables
   label network latency and unmatched label counts.

---

## 13. Sources and evidence labels

Read 2026-12-11 (v1 §13 carried forward, plus v2 additions). Vendor claims,
independent measurements, and extrapolations are labelled in text; latency
comparisons valid only when hardware/seq/batch/precision/tokenisation
match. **Open item:** the October plan and the 2026-12-11 research report
(`~/workspace/research_notes/fast-decision-engine-experiment-20261211-1743/report.md`)
were not present in this repo at v2 writing — commit them under `docs/`
or fix the paths, since this spec's evidence claims depend on them.

Carried primary/independent sources (v1 §13): TypeSafe docs (models,
primitives, confidence, jaggedness, cookbooks); Laya model card + PyPI;
JevBench preprint + report (pin version before quoting rates); independent
TF-IDF/Banking77 measurements; ONNX Runtime/Intel CPU optimisation notes.

v2 additions: Model2Vec/Potion (HF `minishlab/potion-base-8M`, measured
locally: vocab 29,528 × dim 256); SwiftEmbed paper (arXiv:2510.24793 —
Rust static serving, 1.12 ms p50 HTTP, 50k rps); Qdrant static-embedding
benchmark (tokenisation share, 14 µs single-query p50); byteSteady
(arXiv:2106.13302); Bloom embeddings (Serrà & Karatzoglou) and Hash
Embeddings (Svenstrup et al., 2017); Tensor Sketch (Pham & Pagh);
DecoHD/LogHD (arXiv:2511.03911 — HDC accuracy/memory trade-offs);
SPLADE learned-sparse-retrieval literature (compile-time expansion,
inverted-index scoring); Ettin configs (`jhu-clsp/ettin-encoder-68m` MIT,
19L/512h; `ettin-encoder-32m` 10L/384h — escalation tier sizing).

Could not verify (unchanged): Jev architecture/training; Laya Vega CPU
latency; exact metric behind Laya 0.362-vs-0.461; which JevBench produced
the 2.6–5.4% flip rates; any published decision-model latency on the exact
target tiers for sketch engines (Appendix A is our own proxy measurement).

---

## Appendix A — Prototype measurements (2026-12-11, i5-9400, Python)

Scripts: `prototypes/proto_compare.py`, `proto_fm2.py`, `proto_fusion.py`
(sklearn 1.10 + model2vec in a venv; timings are Python-level upper bounds —
sklearn per-call overhead dominates TF-IDF numbers). Task: 20newsgroups
(11,314 train / 7,532 test, 20 classes) as a *proxy* for fixed-schema and
unseen-label decision tasks. Not a sealed decision benchmark.

Fixed-schema accuracy (all classes trained): TF-IDF(word+char)+LR **85.2%**
(3.87 ms/doc Python); hashed sketch (2×2¹⁵, word1–2 + char3–5)+LR **80.0%**
(2.97 ms/doc); static Potion-256+LR 71.1%; dim128 67.0%; dim64 58.4%
(PCA truncation is lossy — ship full dim); INT8-quantised static = FP32
accuracy. Static encode-only: **0.04 ms/doc** (single-doc Python calls,
long documents).

Zero-shot unseen labels (5 held-out classes, n=1,968; option = hand-written
description): static-embedding cosine **75.9%**; TF-IDF cosine 72.8%;
**dense/sparse z-score fusion (0.75 dense) 80.8%**; ceiling (LR trained on
the held-out classes) 91.2%.

Learned metric heads on 15 known classes → unseen collapse: random-init
bilinear 42%, diagonal metric 68%, identity-anchored residual only reached
parity (75.9%) under heavy regularisation. Zero-init residual is a saddle
point (stays at cosine). → H3's design constraints.

Adopted from these results: three-sketch fusion (H1), full-dim INT8 dense
table, identity anchoring + unseen-dev early stop (H3), Rust serving
(Python overhead dominates every model except static lookup).

## Appendix C — Phase 0′ measurements (2026-12-11, Banking77 + Rust core)

Full record: `results/phase0prime/README.md`. Headlines: Rust sketch+score
in-process p50 0.09–1.54 ms (32–512 tok, k≤255) on the i5-9400; Rust↔Python
parity PASS (dense cosine ≥0.99997, sparse bit-exact, argmax 4/4).
Banking77 fixed-schema: TF-IDF+LR 91.1%, our sparse-sketch+LR 90.3%,
static+LR 89.6%, centroid prototypes ~80%. Novel-label zero-shot (name-only
descriptions): dense 75.9% ≥ fused 75.5% (CI includes 0) — fusion gains are
description/length dependent (cf. Appendix A +4.9 pts). Pack v0: compiled
linear heads 89.7% (centroids 79.7%, descriptions-only 58.1% @77-way);
exemplar vote hurts at every blend — default δ=0 pending longer-state tasks.
Design consequences recorded in the results README (heads compiled into
packs; sparse head needs ≥1024 buckets; fusion weights per-domain on dev).

Phase 1 increment (`results/phase1server/README.md`): Rust pack loader
reproduces Python pack accuracy (head_fused 91.56% vs 91.49% — compiled
heads+sparse-1024 now beat TF-IDF+LR 91.1%); std-only Rust HTTP server
answers 77-option pack decisions end-to-end at p50 0.71 ms / p95 1.06 ms
(localhost sequential, n=400) and dynamic 3-question requests at p50
0.54 ms. Calibration fitting and teacher-generated data are the next
increments; `p_correct` remains labelled uncalibrated (`none-v0`) until then.

## Appendix B — Repository layout

See §10.1. This directory currently holds: this spec, `SPEC-REVIEW-2026-12-11.md`
(v1 defect review), and `prototypes/` (Appendix A). Initialise git at
Phase 0′ start; commit the §13 source documents alongside.

## Appendix D — Implementation status and hypothesis verdicts (2026-12-11)

Implemented, verified end-to-end (Rust `serve/sketch/`, Python `train/`,
`eval/`, results in `results/phase0prime/` + `results/phase1server/`,
model card in `MODEL_CARD.md`): sketcher/scorer/pack loader/HTTP server
with state cache and structural segments; calibrated Banking77 pack v2
(temperature + Mondrian-style conformal in pack, served over HTTP);
promotion gate and drift monitor as executable code; sealed-v1 benchmark
hash-frozen (`eval/sealed/MANIFEST.json`).

Verdicts: **H1 FAIL as stated** (fusion ≤ dense on Banking77-novel and
CLINC; dense prototype adopted as dynamic default, fusion per-domain on
dev). **H2 PASS** (pack 90.75% vs same-split TF-IDF 90.36%). **H3 FAIL**
(residual/diag never beat cosine unseen; CLINC collapse to 10.9%
unregularised — no learned metric head ships). **H4 PASS on Banking77**
(ECE 0.018; selective 3.1% error @85.6% coverage; conformal 91.0% @α=.10;
dynamic mode remains uncalibrated-labelled). **H5 PASS** (0/180 flips).
**H6 PASS** (k20→77: −0.26pt; prefilter recall@64 = 100% pack preds).
**H7 PASS (proxy)** (segment-mean delta 0.000, n=770). **H8 FAIL**
(MaxSim, frozen-Ettin pairwise, TF-IDF override all ≤ abstention;
Tier-2 dropped from serving path).

Recorded negatives adopted: exemplar vote default δ=0 (hurts on
Banking77); CPU 0.5B teacher generation 6.9 tok/s with degenerate output
(synthetic route = authored templates until a GPU teacher exists);
table fine-tuning pilot +0.9pt with converged head and no zero-shot
collapse measured — longer multi-dataset FT is the next accuracy lever,
frozen table remains serving default. Still needs the user: real triage
workflow data for seed/sealed-real slices; a Pi 5 for Tier C; GPU-torch
decision if LLM-teacher corpus is wanted. No §11.1 kill criterion fired.

## Appendix E — Improvement round vs Jev/Laya (2026-12-11)

Benchmark: Laya typed-decisions suite via LocalLLaMA mirror (400 test
states × 5 questions = 2,000 decisions; gold = teacher-argmax).
Published references (Metatext independent harness): Jev 0.726 zero-shot
(ECE 0.079→0.049 fitted, 405 ms/3Q API), LAYA-FT 0.714–0.762
(0.161→0.016, 3.5 s/3Q their harness), LAYA base 0.343 (0.196→0.020).

Ours measured: zero-shot dynamic 0.355 (sketch prototype fusion);
specialist CPU multi-packs 0.682 @1.1 ms/request (HTTP, 5Q);
Ettin-32M fine-tuned listwise on suite train: 0.739 micro / 0.762 macro
pure, 0.743 blended with packs (Python), 0.736 served HTTP-blended from
Rust ONNX (CPU ~120 ms/question, GPU ~5 ms/question batched);
multi-dataset Ettin (TD+Banking+CLINC+20news): 0.720 pure, 0.730 HTTP
blended, CLINC specialist rerank@10 0.802 (sketch alone 0.584),
Banking unseen-label rerank 0.745 (sketch 0.759 — no transfer gain).
Full-width INT8 sparse pack head adopted (+0.2pt Banking77, pack v3
90.94%); compile-time sparse expansion adopted (λ=1, +0.7–1.1pt fused
zero-shot on Banking-novel/CLINC sparse). Rejected by measurement:
numeric bucketing (−4pts TD zero-shot, reverted), manual BGE-contrastive
distilled table (CLINC 37.4% vs Potion 58.2%), TD-specialist Ettin
transfer (18–25%). Comparison table with caveats:
`results/phase1server/COMPARISON.md`. Serving: Ettin tier is env-gated
(`ETTIN_ONNX`, domains, blend/lowconf modes); CPU-only deployments use
packs + abstention per H8's earlier evidence, now reversed for
TD-workflow domains where Ettin FT demonstrably earns its keep on GPU.

## Appendix F — Improvement round 2 (2026-12-11)

TD Ettin resumed (11 epochs total): 0.7440 pure. Multi-dataset Ettin
resumed (5 epochs): 0.7445 pure TD, CLINC rerank@10 0.8144, Banking
unseen-label rerank 0.7538 (sketch 0.7588 — no transfer gain, consistent
with all prior evidence: learned heads specialise, prototypes generalise).
Dual-Ettin + pack ensemble (0.4/0.4/0.2): 0.7530 Python, 0.7470 served
HTTP from Rust ONNX dual-session scorer (`ETTIN_ONNX`+`ETTIN_ONNX2`,
`ETTIN_PACK_BLEND=0.8`). Library distillation (model2vec[distill] from
contrastive-FT BGE and base-BGE control): ≈Potion parity, worse CLINC —
Potion table retained. TaskSource-only Ettin probe: TD transfer 0.2775
(hurts; distribution mismatch). Dynamic temperatures fitted on other
schemas degrade TD ECE (0.087→0.209): dynamic mode ships T=1.
GPU ONNX blocked by library versions (ORT GPU needs CUDA 13/cuDNN 9;
only CUDA 12 runtime available here; pip cu13 runtime fails to build) —
CPU ONNX verified (HTTP 5Q p50 676 ms single / 989 ms dual), PyTorch GPU
batch scoring verified offline. Multi-question packs, dual-Ettin serving,
and all experiments are in `results/phase1server/`; comparison table in
`COMPARISON.md` there.

## Appendix G — Synthetic-schema pretraining experiments (2026-12-11)

Topic schemas (288 archetype×domain, paraphrased options, hard-negative
distractors): held-out schema accuracy 99.7% (sketch 55.9%) but TD
transfer *negative* (28.0%) — keyword-topic skill, wrong lesson.
Factor-rule decision schemas (240 randomized workflows: field synonyms,
thresholds, criteria paraphrases, near-boundary states; 192 train / 48
held-out schemas): sketch baseline on held-out 37.3%; Ettin-32M pretrained
2 epochs → held-out 67.4%, TD zero-shot 45.9% (best zero-shot transfer
measured; sketch 35.5%, topic-synth 43.8% via factor workflows v1 seeds),
CLINC/Banking intent rerank collapses (10.5%/4.6%). Fine-tuning the
decision-pretrained model on TD train (3 ep): 67.5% < direct TD training
74.4%. Conclusion: decision-schema pretraining teaches transferable
field-reading within synthetic distributions but does not close the gap
to Jev's proprietary-scale zero-shot training (72.6%); specialist
training on target-domain data remains the winning recipe, which is what
the shipped packs/Ettin tiers do. GPU sidecar serving (Python torch,
dual Ettin) verified parity with ONNX dual serving: 74.7% TD HTTP at
p50 178 ms/5Q-request (vs 989 ms CPU ONNX dual).

## Appendix H — Calibration, batching, dynamic tuning (2026-12-11)

Ensemble calibration (per-primitive temperatures fitted split-half on
typed-decisions, Metatext method): raw ECE 0.144 → 0.064 (Python);
served HTTP ECE 0.124 → 0.048 (ONNX dual) / 0.043 (GPU sidecar) at
unchanged 74.7–75.0% accuracy. Temperatures shipped via `ETTIN_CALIB`
(choice 0.55, score 0.45, noul 1.0) and applied only when Ettin blending
is active. Request-level Ettin batching in the Rust server (one flat
run per model across all questions): GPU sidecar p50 178→118 ms per
5-question request at identical accuracy; CPU ONNX neutral (~990 ms).
Dynamic heuristics retuned on the TD-train dynamic slice (noul logistic
A=3/C=0.25/B=3/negation=2 on whole-state sim; score cues halved):
server dynamic TD accuracy 32.4%→35.8%, noul subset 39.8%→50.0%.
4-way ensemble with TF-IDF specialist view: no gain over 3-way
(75.2–75.4% vs 75.75% Python) — not adopted. A batching bug found and
fixed during verification: noul cache groups must be [true,false]
ordered (TD criteria JSON lists {false,true}).

## Appendix I — Ettin-68M attempt, stopped (2026-12-11)

Ettin-68M TD fine-tune (batch 4, lr 2e-5→1e-5): epoch accuracies
62.3% → 66.2% → 66.9% → 69.7% (macro 72.4%). Two harness timeout kills
(1800 s shell limit terminates even backgrounded process groups) cost
~40 min; relaunched detached via setsid/nohup, then stopped by user
decision at epoch 4 of 7 planned. Below the pre-registered adoption
gate (≥75.5% pure TD) and behind the 32M trajectory at matched epochs —
not adopted. Checkpoint preserved locally
(`models/ettin68-td-best.pt`, gitignored); resume with
`RESUME=1 EPOCHS=N .venv-gpu/bin/python train/ettin68_td.py` under
setsid/nohup. Ordinal-loss and Tokenlearn variants were prepared but
not run (see MODEL_CARD next levers).

---

*v2 experiment design, 2026-12-11. Latency budgets in §4 are roofline-checked
targets to be replaced by Phase 0′ measurements. Hypotheses H1–H8 and kill
criteria §11.1 are pre-registered: if the experiment fails them, the
write-up says so.*



