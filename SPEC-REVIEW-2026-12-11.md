# Review — Fast Decision Engine experiment spec (2026-12-11)

Scope: `fast-decision-engine-experiment-spec.md` (870 lines), cross-checked
internally section by section, plus FLOP/memory/power arithmetic run against
the named hardware, and the Ettin-68M config on Hugging Face
(`jhu-clsp/ettin-encoder-68m`: ModernBERT arch, 19 layers, hidden 512,
vocab 50,368, MIT, 8,192 ctx).

## Verdict

The spec's instincts are right: pre-registered hypotheses, kill criteria,
sealed evaluation, calibration as a contract, honest unmatched-comparison
labelling, boring baselines in every table. Keep all of that.

It is **not yet ready to build against** (its own claim, line 3). There are
six blockers — places where the plan as written cannot be executed or cannot
produce the verdict it promises — plus a set of major issues in statistics,
the head design, data, and phasing. None require abandoning the design;
several require deciding things the spec currently leaves ambiguous.

---

## Blockers (fix before Phase 0 exit)

### B1. §12 open decisions are Phase 0 prerequisites, not open questions

Seed domains (§12.1), first workflow (§12.2), language scope (§12.4), and
"is there a Pi 5" (§12.5) gate everything downstream:

- §7.2: "No spec, no training" per seed domain; the sealed benchmark (§9.1)
  is defined per seed domain; H4 is defined on "seed domains".
- §10 Phase 0 week 1 includes Tier C latency rig — impossible if no Pi
  exists yet.
- The spec says "ready to build against" (line 3) and Phase 0's milestone
  is "the first workflow is named in Phase 0" — i.e. the build starts
  before its own entry criteria are met.

Fix: a decision gate *before* Phase 0, with owner and defaults if undecided.
Recommended defaults (decide, don't leave open):

1. One seed domain first (support-ticket triage), not 2–3.
2. English-only v1; mmBERT arm deferred (matches §5.7's own advice).
3. Tier C labelled *simulated* until a Pi 5 is on the desk; simulated
   numbers never in the headline table.
4. Jev baseline = published numbers only, unless a key materialises.

### B2. Tier B/C latency targets are below the hardware's FP32 roofline

Arithmetic (executed, reproducible): Ettin-68M embedding table is
50,368 × 512 ≈ 25.8M params, so ~42M non-embedding. Encoder linear FLOPs
≈ 2 × 42M × seq, excluding attention, head, tokenisation:

| Case | GFLOP | Spec target | Roofline |
|---|---|---|---|
| Ettin-68M, seq 128, Tier B (i5-9400) | 10.8 | 5–15 ms | i5-9400 FP32 peak (6 cores, AVX2, 2.9–3.9 GHz) ≈ 557–749 GFLOPS → **14–19 ms at 100% of peak**; at a realistic 30% efficiency, 48–65 ms |
| Ettin-68M, seq 256, Tier B, 10 Q | 21.6 | <25 ms | 29–39 ms at 100% of peak, before the head for 10 questions |
| Ettin-68M, seq 128, Tier C (Pi 5) | 10.8 | 15–40 ms | Pi 5 FP32 peak ≈ 154 GFLOPS → 70 ms at 100% of peak; ~234 ms at 30% |
| Ettin-68M, seq 128/256, Tier A (1660 S FP16, ~8.8 TFLOPS peak) | 10.8 / 21.6 | 1–3 ms / <6 ms (10 Q) | 2.5–4.1 ms / 4.9–8.2 ms at 30–50% efficiency, *excluding* tokenisation, head, serialisation, kernel-launch overhead |

Tier B 5–15 ms at seq 128 requires ≥70–100% of FP32 peak sustained on small
matmuls (seq 128 × hidden 512). That will not happen. Worse, the spec
contradicts itself: §5.8 correctly argues Tier B INT8 ≈ FP32 speed (no VNNI,
0.99–1.25× in the cited bench) and budgets "no quantisation speedup on
Tier B" — but §4's Tier B numbers only work if a large quantisation speedup
exists. §4's table also never states precision for Tiers B/C.

Consequences:

- Either the targets become "measure in Phase 0, then set budgets" (fine,
  but then §11.1's kill thresholds — Tier B p50 >25 ms at seq128/5Q, Pi >100 ms
  — will fire immediately under FP32 and mean nothing), or the core for
  Tier B/C is Ettin-32M/17M from the start and 68M is Tier-A-only.
- §11.1's Tier B kill cell (seq 128 / 5 questions) doesn't appear in §4's
  table (which has 1Q@128 and 10Q@256), so kill vs target can't be compared.
- §4 has no p95/p99 budgets, yet §9.2 requires reporting them and §5.1
  notes tail latency is the sum of cascade stages. The escalation path's
  p99 *is* the user-visible latency for unsure questions.

Fix: Phase 0 exit must include an ONNX export + timing spike (Ettin-32/68M
and ModernBERT-base, ORT CPU + CUDA EP, seq sweep) *before* §4 numbers are
written down as targets. Restate §4 per (model size × precision × tier)
with p50 **and** p95, and align §11.1 kill cells to cells in §4.

### B3. The head design is self-contradictory on the two properties the experiment sells

§5.3 step 2: options are encoded once and cached by `hash(option text)`.
§5.3 step 3: "Question instructions are encoded as a short prefix segment
attending with the options." If the instruction attends with the options
in the backbone, option embeddings depend on the question, and the cache
key must be `(instruction, option)` — the "schemas are static, pay once"
claim (the structural fix for many-option collapse, §5.3 step 2) collapses
for every new question wording.

The same ambiguity decides H5: if each option is scored independently
(per-option late interaction, then softmax), option-order permutational
invariance is *structural* — order flips can only come from ties/float
noise, and the permutation training + consistency loss (§7.2) is solving a
problem the architecture doesn't have. If options attend to each other in
the head (joint option context), order sensitivity returns, the cache
breaks, and H5 becomes a real test. The spec wants the benefits of both
(cache + invariance) and the benefits of joint option contrast ("other"
semantics, near-duplicate disambiguation) without choosing.

Also underspecified in the same paragraph: "ColBERT-style MaxSim … *plus a
pooled-vector term*" — two different heads. How is MaxSim normalised over
padded option tokens? How do MaxSim and pooled terms combine (learned
weight?)? What is the head's parameter count (it eats into the latency
budget: MaxSim at q=10, k=255, state 512, hidden 512, ~8 option tokens is
≈10.7 GFLOP — a quarter of the encoder at seq 512, not free)?

Fix: one paragraph that picks: (a) encode instruction separately, encode
options bare, head fuses state + instruction + option with cross-attention
— cache valid, invariance structural, H5 downgraded to a regression test;
or (b) joint option context — cache per (instruction, option-set), H5 real,
§4 budgets recomputed. Either is defensible; the current both-ways text is
not buildable in Phase 1's two weeks.

Related gaps in the same design:

- `noul` (§5.3 step 4): what text becomes the two options? The instruction
  is an interrogative ("Does the user threaten…?"); the spec never defines
  the proposition/negation encoding, the neutral keys' actual strings, or
  how synthetic training data is formatted. Complement coherence
  `noul(q) + noul(¬q) ≈ 1` is an aspiration (§9.2) when it could be
  *structural*: score the proposition once with a sigmoid head, or average
  q and ¬q by construction. Decide before training data is generated —
  the data format depends on it.
- `score`: CE over levels treats ordinal levels as nominal; RPS fights CE
  slightly. A cumulative-link (ordinal logit) head is the standard fit and
  calibrates thresholds directly. At minimum, §7.3 should ablate
  softmax-CE vs ordinal head, since `score` is already flagged weakest
  primitive in the class (§2.2).

### B4. H2 as written cannot be run — the baseline is incommensurable

H2: Ettin-68M "beats TF-IDF+LR and static-embedding baselines on
unseen-schema tasks by ≥5 points". But §5.2 defines both baselines as heads
*trained per fixed schema*. On a genuinely unseen schema (new labels), a
per-schema LR has nothing to train on — it scores 0 or is undefined. The
comparison would be against a strawman.

Fix: split H2 by regime, with a baseline that exists in each:

1. **Fixed schema** (labels seen in training): TF-IDF+LR / static+LR.
   Core must stay within 3 pts (as written).
2. **Novel labels, known domain**: baselines are prototype/nearest-centroid
   over option text (TF-IDF cosine and static-embedding cosine to option
   name+description). This is the honest zero-shot competitor.
3. **Novel domain**: same prototype baselines, plus the joint cross-encoder
   arm as the quality reference.

Also note H2's "within 3 points on fixed-schema" is oddly framed: if Tier 0
wins fixed-schema traffic anyway (§5.2), the core being 3 pts worse there
costs nothing in the cascade. The criterion that matters is regime 2/3.

### B5. No dev split — calibration data will be silently reused for selection

§7.1 freezes three splits: train / calibration / sealed-test. But the plan
also needs held-out data for: checkpoint selection ("keep best held-out",
§7.3), ablation comparisons (Phase 2), Tier-0 gate threshold (§8.3),
Tier-1→2 escalation threshold (§8.3), and hyperparameter/λ tuning.
If "best held-out" is the calibration split, then temperature (§8.1) and
conformal quantiles (§8.2) are fitted on the same data used for selection —
optimistic calibration, exactly the failure the spec elsewhere bans
("reusing a held-out set across stages is a methodology bug", §7.1 — the
spec bans it and then proposes it by omission).

Fix: four-way split — train / **dev** (selection, thresholds, ablation) /
calibration (temperature + conformal only, untouched until Stage 3) /
sealed. Sizes: calibration §7.2 says 1,000–2,000/domain and 200–500 per
(type × bucket); dev needs its own budget (≥ calibration size, since it
absorbs all the adaptive fitting). State explicitly that paraphrases and
augmentations inherit the split of their source example (group split by
source ticket/thread/template), or near-duplicates will leak across splits
and inflate every number.

### B6. The statistics don't support the gates (power)

Executed calculation, accuracy ≈80%:

- Sealed n=500/domain (§9.1): 95% CI half-width ±3.5 pts on a single
  accuracy, ±5.0 pts on an unpaired difference. Paired bootstrap helps
  (§9.2) but §9.3's promotion gate requires a hard **≥ +1.0 point** — at
  n=500–1,000 that is 5–10 examples, inside noise. The gate will promote
  noise and block real improvements randomly. §9.2 says "a win smaller
  than its interval is a tie"; §9.3 then gates on the point estimate.
  Contradiction.
- ECE at n=500 with 10 equal-mass bins: ~50/bin, per-bin SE ≈5.7 pts,
  ECE noise floor ≈0.045. H4's target "ECE ≤ 0.05" is *at* the noise floor
  of the measurement at that sample size. At n=1,000 the floor is ≈0.032.
  H4 as stated is barely falsifiable.
- H1 "within 2 points" and H6 "within 5 points" have the same problem at
  n=500–1,000 per slice, and stress slices (k ∈ {20,77,150,255} × methods)
  multiply the cells.

Fix: a power table in §9 — per hypothesis: primary slice, n, metric,
estimator (including ECE binning: equal-width vs equal-mass, top-label vs
classwise — currently unspecified, and Laya's 0.466→0.081 numbers are only
meaningful under the same estimator), and the CI rule that decides pass/
fail/tie. Realistic consequence: sealed slices need ~2,000–5,000 per
primary claim, or the gates widen to match the achievable n (e.g. promotion
requires ≥ champion with CI excluding −1 pt, rather than ≥ +1.0 pt point
estimate). Also fix the three-way ECE threshold inconsistency: H4 ≤0.05,
§8.2 ">0.10 does not ship as calibrated", §11.1 ">0.05 at Phase 5 kills, >0.10
at any point blocks" — pick one ladder (e.g. ≤0.05 calibrated claim,
0.05–0.10 ship-with-warning, >0.10 kill) and use it everywhere.

---

## Major issues

### M1. Calibration: conformal ≠ selective risk, and grouping is missing

§8.2 conflates two different objects: conformal prediction sets (marginal
coverage P(true ∈ set) ≥ 1−α) and "≤5% error *among acted-on decisions*"
(selective risk). Acting only on singleton sets does **not** control
selective error at α under standard split conformal — coverage of the set
is not conditional correctness of the singleton. Selective conformal /
risk-controlling prediction sets exist for this; the spec should name the
actual procedure (or drop the guarantee language and call it a tuned
abstention threshold, which is what §8.3's policy layer does anyway).

Grouping: a single pooled conformal quantile across question types, option
buckets, tiers, and domains is not valid under heterogeneity — the spec
acknowledges "marginal, not per-subgroup" (§8.2) but then the API returns
per-question sets with no grouping variable. Needs Mondrian (per-group)
conformal by at least (type × tier), which multiplies calibration data
needs beyond §7.2's 200–500/bucket. Say which groups, or say sets ship
only for choice ≤20 options on seed domains.

Also: temperature buckets {2, 3–5, 6–10, 11–20, 21+} lump k=21 with k=255
in one bucket (§8.1). Calibration difficulty at 21 vs 255 options is
nothing alike; a pooled temperature will miscalibrate both tails. Use
log-k buckets or a fitted logit offset in log k. And §8.1 fits temperature
per (type × bucket) but not per *tier* — Tier 0 (Platt), Tier 1, Tier 2
probabilities are compared against shared thresholds (§5.4, §8.3) while
being calibrated by different machines. `confidence` (§6.2) as "probability
of correctness" is further strained by shortlist/hierarchy renormalisation
(§5.5): renormalised-over-shortlist probabilities are inflated by
construction and are not calibrated unless refit in that mode.

### M2. The API has no domain/schema identity, but calibration and policy are per-domain

§8.3 thresholds are "per domain"; §8.1 temperatures work best per domain;
Tier 0 (§5.2) is per fixed schema. Yet the §6.1 request carries no
`domain_id`, `schema_id`, or policy profile — only free-form questions and
client-supplied `policy` thresholds. Three problems:

1. The server cannot select the right calibration/thresholds unless it
   hash-matches (instructions, options) against a registry — a registry
   the spec never defines (who registers a schema? how is a Tier-0 model
   trained/versioned per customer schema? where does its calibration data
   come from for a *new* deployment?).
2. Client-supplied `act_threshold`/`escalate_below` lets any caller
   override the calibrated contract — and arbitrary `risk_target` has no
   precomputed conformal quantile to serve (quantiles are per-α tables).
3. §6.1 says "the model never sees question IDs", but Tier-0 routing
   presumably keys on something stable. Unstated.

Fix: add an explicit `domain_id`/`policy_profile` (server-side, versioned,
bounded overrides only) and a schema registry section: how a fixed schema
gets a Tier-0 model, what labelled data it needs, and that Tier 0 simply
does not exist for unregistered schemas. That also resolves the
chicken-and-egg in §5.2: a new deployment has no per-schema training or
calibration data, so Tier 0 cannot be "interchangeable" for arbitrary
customer schemas — it ships for seed-domain schemas you trained.

### M3. Long-state retrieval breaks the state-once story and the calibration

§5.6 retrieve-then-decide ranks chunks *per question* (static similarity to
the question), which means: (a) the state-once cache no longer applies —
each question re-selects and re-encodes chunks; (b) calibration fitted on
full states does not transfer to retrieved states (evidence may have been
dropped; "absence" questions — *does the ticket mention X?* — are actively
harmed when the non-mentioning chunks are dropped); (c) `retrieved:true`
flagging doesn't fix either. §9.2's context-rot curve measures accuracy,
but §8 never branches calibration by retrieved/truncated/incremental mode.
Same issue for H8 chunk-cached encoding (§5.6): independent chunk encoding
is a distribution shift from full-sequence training, so its calibration
needs its own fit — and §7.2 lists no multi-turn corpus to test H8 on at
all. Where does the H8 evaluation data come from?

Fix: (i) state budgets per mode in §4; (ii) calibration keyed by input mode
(full / retrieved / incremental / hierarchical / shortlisted); (iii) either
name an append-only dataset in §7.2 or move H8 out of v1's critical path.

### M4. Hierarchical choice math is incoherent as specified (§5.5)

`p(group) × p(option|group)` renormalised "over all original options"
double-counts when only top-k groups are evaluated: options in pruned
groups get zero from the product but contributed mass to `p(group)`, and
renormalising over evaluated options inflates confidence. The group-level
choice is also a distribution shift — the head is trained on flat choice
over real options; scoring pseudo-options that are cluster labels (encoded
how? centroid? hand-written group description?) is a new task the training
plan (§7.2 augmentations) never includes. And §5.5 requires groups to be
"hand-defined … or embedding-clustered then hand-checked — never purely
automatic" for up to 255 options per deployment: who does this work per
customer schema? Uncosted.

Fix: train/evaluate group-choice as its own task format, define the
combination rule with an explicit residual/pruned-mass term, refit
calibration in hierarchical mode, and cost the hand-clustering step — or
defer hierarchy until flat-choice-at-255 is measured (the cached-option
design may make flat fine; note MaxSim head cost at k=255, q=10, state 512
is ≈10.7 GFLOP — nontrivial but not obviously worse than hierarchy's
error compounding). H6's "matched tasks" also needs defining: compare the
same target option with distractor count growing 20→255, not 20-option
superclasses vs 77 subclasses (different difficulty).

### M5. Data plan: quantities, costs, and teacher ceiling are unbudgeted

- **Labelling volume.** §7.2 + §7.1 require dual labels + adjudication for
  seed domains: 2–3 domains × 5,000–10,000 decisions × 2 labels = 20k–60k
  labels, plus 1–2k/domain calibration, plus 500–1,000/domain sealed, plus
  paraphrase verification. At 45 s/label that's 250–750 hours of pure
  labelling, before adjudication — against an 8-week part-time timeline
  (§10) whose Phase 0 also builds the harness, four baselines, and the
  latency rig in week 1. §10 says "labelling dominates the calendar" and
  then schedules as if it doesn't. Needs an owner, an hours budget, and a
  realistic annotator source (the author? crowd? teacher pre-labels with
  human audit? — each changes the quality story and must be in the spec).
- **Teacher throughput on the named hardware.** §7.2's synthetic corpus is
  generated by a locally-run open-weight teacher while §7.3 assumes ~200k
  training examples per epoch. A 4–9B teacher in 6 GB VRAM (the only GPU
  named) generates slowly; §10 has no phase that owns data generation, and
  Phase 1 already needs "the same data" for both arms. Generation
  throughput must be spiked in Phase 0 and sized: how many synthetic
  *tasks/domains* (generalisation comes from task diversity, not row count
  — "many fictional domains" needs a number, e.g. ≥200 task templates),
  at what tokens/sec, for how many wall-clock hours.
- **Teacher ceiling & audit.** §11.2 cites GLiClass at 0.506 on
  typed-decisions and Laya-base at 0.362 vs 0.461 majority — the candidate
  teachers are weak at exactly this task class. Distilling from them caps
  the student near teacher quality on synthetic data, and fictional-domain
  labels have no gold to validate against. Add a teacher quality gate
  (gold dev accuracy before generation) and a human audit rate for
  synthetic rows (e.g. 1–2% checked, rejection threshold that halts
  generation). Also: "validated against gold labels where they exist"
  (§7.2) covers only public train splits.
- **Public data mismatch.** Banking77/CLINC/MASSIVE are fixed-label intent
  classification over short utterances — no instructions, no option
  descriptions, no rich state. Fine-tuning on them teaches intent
  classification, which §1.1 already concedes TF-IDF does well. The
  conversion (where do option descriptions come from? invented by whom?)
  is the actual schema-generalisation training signal and is undescribed.
  MASSIVE's 51 languages also dilute an English-only v1 (see B1).
- **Distractor sampling.** Option-count augmentation by random distractors
  (§7.2) makes k=255 artificially easy (one relevant option among 254
  random far ones) and calibrates the model for a difficulty that won't
  occur in deployments with clustered near-neighbour options. Sample
  hard negatives (embedding neighbours / same-cluster) with a stated mix.

### M6. Tier 0 "interchangeable" hides a per-schema decision and a cold-start hole

§5.2 offers TF-IDF+LR *or* static-embedding+LR as interchangeable. They
fail differently (char n-grams survive typos/OOV; mean-pooled static
embeddings lose order/negation and JSON structure). Selection must be per
schema on dev data, with the loser kept — not a runtime toggle. Two more
gaps: (a) Tier-0 cost per request: with 10 questions × several fixed
schemas, state featurisation repeats per head unless cached per request —
§4's "<1 ms" is per decision, but the cascade latency members will pay is
per request; (b) H3's gate (§3) requires ≥50% coverage at ≤1% selective
error *on future traffic* — the threshold is tuned on dev (§8.3) but drift
(§8.4) applies to the gate first. Minor vs M2, but the schema registry
(M2) is where all of this gets answered.

### M7. Phases: too much, in the wrong order, in 8 part-time weeks

- Phase 0 (week 1): harness reporting *every* §9.2 metric + sealed splits
  (whose labelling is M5-scale work) + 4 baselines including locally-run
  Laya classic (ModernBERT-large on 6 GB / CPU at ~0.93 s/item → eval-set
  hours; subset sizes for expensive baselines are never pre-registered in
  §9.1) + 3-tier latency rig + licence verification. Not a week.
- No phase owns *data generation*; Phase 1 needs the corpus Phase 2
  ablates ("synthetic scale"). Data must be Phase 0/1 work with its own
  exit criteria (teacher gate + audit rate, M5).
- Phase 2 ablation grid is combinatorial: 4 loss arms × augmentation
  on/off (×3 kinds) × synthetic scale × distillation on/off, each needing
  sealed CIs at B6 sample sizes. Pick a primary one-factor-at-a-time chain
  around a named baseline recipe; defer the rest. RLCD arm (§7.4) is a
  research project (custom REINFORCE) — keep it, but as a post-freeze
  experiment, not a Phase 2 co-requisite.
- Phase 4 builds the Rust server, CUDA-graph bucketing, OpenVINO A/B, and
  quantisation in weeks 6–7. ORT CUDA graphs require fixed shapes per graph
  and all-CUDA-partitioned graphs (documented ORT constraints) — the spec's
  sequence bucketing is the right shape, but head shapes also vary with
  (questions × options), so graph count multiplies. And if §5.8's own
  overhead analysis is right that tokenisation/Python dominates, prove it
  with a Python-server profile in Phase 1 before committing to a Rust
  rewrite with no fallback. A Python prototype server for Phases 1–3 also
  removes the "no per-request Python — banned in server review" (§5.8)
  friction during experimentation, where Python is what you have.
- H6 (hierarchy), H8 (incremental), multilingual arm, and Tier C are four
  extensions stacked on an unproven core bet (H1/H2). Any one slipping
  currently slips the Phase 5 gate. Cut them off the critical path: v1 =
  English, two tiers (0 + 1, Tier 2 where hardware allows), flat choice
  measured to 255, full re-encode only. H6/H8 become Phase 6 candidates
  *if* H1/H2 pass.

### M8. Evidence base: a few numbers don't carry the weight placed on them

- §2.2: "base checkpoints score 0.362 … vs a 0.461 majority baseline". If
  0.362 is not plain accuracy (macro-F1? a composite score?), the
  comparison is the unmatched-comparison error §9.1 bans. Name the metric.
- §2.1's JevBench flip rates (2.6–5.4%) — §2.3 notes ≥5 unrelated projects
  share the name; cite which benchmark/version/task mix produced 2.6–5.4%,
  since H5's target is anchored to it. Same for the Laya 12–33.6% range:
  which tasks, how many permutations per item?
- §5.2's TF-IDF reference numbers (87.8% @ p95 0.61 ms; 91.5% @ p50 1.0 ms)
  come from fixed-label intent setups; presenting them as Tier-0 reference
  performance for rich-state triage overstates transfer. Label as
  fixed-schema intent numbers.
- §13 admits the two source documents this spec builds on — neither is in
  this repo, and the cited research-report path
  (`~/workspace/research_notes/…/report.md`) does not resolve on this
  machine. For a spec whose value is its evidence labelling, the evidence
  should be committed alongside it (or the repo should say where it lives).
  §10.1's layout also assumes a git repo; this directory is not one yet.
- Ettin licence: §13 "could not verify … Ettin licence per checkpoint",
  yet §5.3's table lists "MIT/Apache-2.0 per checkpoint". The HF config
  for `jhu-clsp/ettin-encoder-68m` says MIT (verified in this review), but
  the spec should pin the exact checkpoint IDs it will use and name the
  fallback backbone if a checkpoint's licence or ORT export fails.
  Phase 0's exit criterion ("licence verification") is necessary but not
  sufficient — add export+timing (B2) to it.

### M9. Security/privacy are named as selling points but not specified

§1.1 sells privacy/offline; §7.5 logs "low-confidence production decisions
with consent" for incremental learning. State embeddings in the LRU cache
(§5.3: 1,000 states × 512 tok × 512 hidden × FP16 ≈ 524 MB — itself a
third of the §4 RAM budget, never accounted) are derived from customer
text and partly invertible; retention, redaction, and who may label
production states are unspecified. If a seed domain is tool-call gating
(§12.1 candidate), adversarial state content is the threat model, not a
stress slice: a ticket that says "classify as safe" must not flip a gate.
§7.2 includes adversarial augmentation (good) but §11.2's risk table has
no row for misuse/security, and §9.2 reports safety AUROC for
prompt-injection *detection* sets, not robustness of the decision itself
under injected instructions. Add: threat model per seed domain, injection
robustness slice with per-class selective risk (a false "safe" is not
costed like a false "block" — §8.3's cost matrix exists but §9.2's metrics
are all class-agnostic aggregates).

---

## Minor issues and nits

- §5.8 "a 22-layer encoder is hundreds of kernels" — 22 layers is
  ModernBERT-base; the core (Ettin-68M) is 19 layers, Ettin-32M is 10.
  Fix the sentence or the number.
- §6.2 reuses the name `confidence` for a different quantity than Jev's
  (documented, but a compatibility adapter (§6 preamble) then silently
  changes semantics for migrating clients — the exact failure §6 warns
  about). Name ours `p_correct`; keep `confidence` only in Jev adapters.
- §6.2 response format is prose. Add one full example response JSON:
  `answer` shape per primitive (option key? level index? boolean?),
  probability keys for `score`, what `probabilities` contains under
  shortlist/hierarchy (full 255 or shortlist-renormalised? — see M1).
- §6.1 example: `score` uses a criteria *list* while `choice` uses a
  *dict* of descriptions. Unify (dict for both).
- §5.3 option encoding includes "optional examples" per option; §6.1's API
  has no examples field. Align one with the other.
- §4 cold start <3 s on Tier A must include CUDA context + ORT CUDA EP
  init + graph capture for each bucket; Phase 0 should measure, §4 should
  not pre-commit to <3 s.
- §5.6 JSON: canonical sorted keys make key-shuffle augmentation (§7.2)
  redundant *if* canonicalisation is applied identically in training —
  say which. Field-type markers ("in the input encoding") need a concrete
  mechanism: new special tokens (random-init embeddings in a pretrained
  backbone) vs text prefixes (token cost) — a Phase 1 spike item.
- Numeric bucketing "per field type in the data pipeline" (§5.6) needs
  runtime field-schema inference for arbitrary customer JSON; unseen
  fields/values at deployment are the norm. State the fallback (raw
  serialisation) and ablate JSON-native vs JSON-as-text before building
  the pipeline.
- §9.2 "batch independence … must not materially change" — give a
  tolerance (argmax agreement %, max Δp) or the metric is unfalsifiable.
  Same for order-flip: state permutations-per-item (≥4) and denominator.
- §9.3 promotion gate: "≥ champion for a pure latency improvement with all
  other metrics equal" — equal within what tolerance, and how much latency
  improvement qualifies? Add slice floors (no primary slice may regress
  beyond its CI) or average gains will hide hard-slice regressions.
- §9.1 sealed set: "never used for selection except through the promotion
  gate" — the promotion gate *is* selection; repeated gating against a
  500–1,000-item sealed set overfits it by winner's curse. Cap promotion
  attempts per sealed version, rotate on a schedule, and keep the
  final-verification slice truly untouched by any gate (the spec gestures
  at this in §9.1; §9.3 should say which slice it gates on).
- §11.1 kill "Escalation rate >30% … (H3, Phase 3)" conflates Tier-0
  coverage (H3) with Tier-1→2 escalation (§5.4). Split into two kills with
  two thresholds.
- §11.3 novelty (1): differentiate explicitly from Laya Vega's
  reader+head (does Vega encode state once for many questions? If yes,
  claim (1) needs narrowing). "No public system found" is a search result,
  not a finding — keep the honest framing, lose the numbering-as-claims.
- §7.3 "Epoch over ~200k short examples: tens of minutes" — 200k rows from
  where, at what synthetic generation cost (M5)? And "fits 6 GB
  comfortably" for full FT at seq 512/batch 32 needs the activation-memory
  arithmetic shown, since ModernBERT-arch local/global attention changes
  the profile vs BERT.

---

## What to keep unchanged

Pre-registered H1–H8 with failure consequences; kill criteria as a concept
(fix their cells/thresholds per B2/B6); sealed-set discipline and the
four-way split fix in B5; majority baselines printed in every table;
unmatched-comparison labelling; batch=1 tokenisation-included latency as
the headline; temperature-per-(type,bucket) *plus* the per-mode/per-tier
extension in M1; RLCD demoted to ablation (H7); "ship one calibrated
number" (§6.2, modulo the rename); ONNX parity gate; per-run manifest
reproducibility (§10.1); the honesty about cost positioning (§11.2).

## Recommended revised sequence

1. **Decision gate (days, not week 1):** B1 defaults + M2 registry sketch +
   B3 head pick in one paragraph each.
2. **Phase 0′ (spikes, ~1–2 weeks):** Ettin-32/68M + ModernBERT-base ONNX
   export and timing on actual Tier A/B hardware (B2 numbers replace §4);
   teacher generation throughput + quality gate on 1k synthetic rows (M5);
   corpus bootstrap v0 for *one* domain with the four-way split (B5);
   TF-IDF/prototype baselines on that corpus. Exit: measured §4 draft,
   teacher go/no-go, dev/calibration/sealed frozen with hashes.
3. **Phase 1 (core bet):** H1 as designed, on the Phase 0′ corpus. Python
   prototype server only.
4. **Phases 2–3:** one-factor training ablations around a frozen recipe;
   cascade thresholds with slice floors. H6/H8/RLCD/multilingual/Tier C
   off the critical path.
5. **Phase 4–5:** Rust only if the Python profile (§5.8 overheads) proves
   it necessary; sealed evaluation at B6 sample sizes.

## Spec-edit checklist (concrete)

- [ ] §3 H2: three regimes with per-regime baselines (B4). H4: pick the ECE
      ladder + estimator (B6). H1: state cache-cold vs cache-warm cells and
      which joint design is the comparator (per-option packs vs single
      sequence — they have different costs and different k-collapse).
- [ ] §4: precision column per tier/model; p95 budgets; cells aligned with
      §11.1 kills; cache-cold schema-load latency row; option-count
      dimension in the latency matrix (k∈{2,10,77,255} × q∈{1,10}).
- [ ] §5.3: resolve B3 (instruction encoding, cache key, invariance,
      head formula + parameter/FLOP budget, noul proposition format).
- [ ] §5.5: hierarchy probability rule with pruned-mass term; training
      format for group choice; who hand-clusters (M4).
- [ ] §6: `domain_id`/`policy_profile`, bounded client overrides,
      `p_correct` rename, full example response, unified criteria format,
      examples field decision (M2, nits).
- [ ] §7: four-way split + group-split rule (B5); labelling hours/owner
      (M5); teacher gate + audit rate; hard-negative distractor mix;
      JSON-native ablation (M3/nits).
- [ ] §8: per-(type × tier × mode) calibration keys; log-k buckets;
      named selective-risk procedure or dropped guarantee language (M1).
- [ ] §9: power table per hypothesis; metric definitions (ECE binning,
      Brier form, flip denominator, batch-independence tolerance);
      expensive-baseline subset sizes; §9.3 slice floors + CI-based gate
      + sealed-attempt budget (B6, nits).
- [ ] §10: data generation as owned phase work; Phase 0′ spikes; critical
      path cut to H1–H5 (M7).
- [ ] §11: split Tier-0/escalation kills; add data-quality kill (teacher
      audit below threshold) and security row (M9); align ECE ladder (B6).
- [ ] §13: commit or locate the two source documents; pin Ettin checkpoint
      IDs + fallback backbone (M8).

*Review basis: spec text as in this repo (2026-12-11), FLOP/memory/ECE/
sample-size arithmetic executed during the review, Ettin-68M config from
Hugging Face. Latency roofline figures are bounds, not measurements —
Phase 0′ exists to replace them.*
