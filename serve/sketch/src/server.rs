//! Minimal HTTP/1.1 server (std only) implementing spec §6 for v0.
//! POST /v1/decide {domain_id, state, questions, policy_profile?}
//! GET  /healthz
//! Calibration is v0-uncalibrated (temperature 1); `p_correct` is the
//! softmax probability of the returned answer and is labelled as such.

use crate::pack::Pack;
use crate::score::{option_text, score_options};
use crate::sketch::{sketch_text, Sketch};
use crate::table::Table;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Instant;

pub struct App {
    table: Table,
    pack: Option<Pack>,
    multi: HashMap<String, Pack>,
    ettin: Option<std::sync::Arc<crate::ettin::EttinScorer>>,
    ettin_domains: Vec<String>,
    ettin_mode: String, // "blend" (always) | "lowconf" (only when base p_correct < ettin_lowconf)
    ettin_lowconf: f64,
    ettin_pack_blend: f64, // weight on Ettin vs pack probs (choice/score path)
    ettin_temps: HashMap<String, f64>, // per-primitive temperatures for Ettin-blended probs
    cache: std::sync::Mutex<StateCache>,
}

struct StateCache {
    map: HashMap<String, Arc<(Sketch, Vec<Sketch>)>>,
    order: std::collections::VecDeque<String>,
    cap: usize,
}

impl StateCache {
    fn get(&self, key: &str) -> Option<Arc<(Sketch, Vec<Sketch>)>> {
        self.map.get(key).cloned()
    }
    fn put(&mut self, key: String, val: Arc<(Sketch, Vec<Sketch>)>) {
        if !self.map.contains_key(&key) {
            self.order.push_back(key.clone());
            if self.order.len() > self.cap {
                if let Some(old) = self.order.pop_front() {
                    self.map.remove(&old);
                }
            }
        }
        self.map.insert(key, val);
    }
}

/// Segments for the structural sketch: top-level JSON fields (or array
/// items) become segments; plain text is a single segment.
fn segments_of(state: &Value) -> Vec<String> {
    match state {
        Value::Object(m) if m.len() > 1 => {
            m.iter().map(|(k, v)| format!("{k}: {}", flatten_state(v))).collect()
        }
        Value::Array(a) if a.len() > 1 => a.iter().map(flatten_state).collect(),
        _ => vec![flatten_state(state)],
    }
}

pub fn flatten_state(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(a) => a.iter().map(flatten_state).collect::<Vec<_>>().join("\n"),
        Value::Object(m) => m
            .iter()
            .map(|(k, val)| format!("{k}: {}", flatten_state(val)))
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Number(_) | Value::Bool(_) => v.to_string(),
        Value::Null => String::new(),
    }
}

fn softmax(scores: &[f32]) -> Vec<f64> {
    if scores.is_empty() {
        return vec![];
    }
    let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let ex: Vec<f64> = scores.iter().map(|s| ((*s - mx) as f64).exp()).collect();
    let sum: f64 = ex.iter().sum();
    ex.iter().map(|e| e / sum).collect()
}

fn ettin_applies(app: &App, domain_id: &str) -> bool {
    app.ettin.is_some()
        && (app.ettin_domains.is_empty()
            || app.ettin_domains.iter().any(|d| d == domain_id))
}

fn ettin_probs(
    app: &App,
    domain_id: &str,
    state_text: &str,
    instr: &str,
    opts: &[(String, String)],
) -> Option<Vec<f64>> {
    if !ettin_applies(app, domain_id) {
        return None;
    }
    let scorer = app.ettin.as_ref().unwrap();
    let st = format!("{instr}\n{state_text}");
    let pairs: Vec<(String, String)> = opts
        .iter()
        .map(|(n, d)| (st.clone(), format!("{n}: {d}")))
        .collect();
    match scorer.score_question_probs(&pairs) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!("ettin inference failed, falling back: {e}");
            None
        }
    }
}

fn blend_probs(ettin: &[f64], base: &[f64], w_ettin: f64) -> Vec<f64> {
    let z = |v: &[f64]| -> Vec<f64> {
        let l: Vec<f64> = v.iter().map(|p| p.max(1e-9).ln()).collect();
        let n = l.len() as f64;
        let mean = l.iter().sum::<f64>() / n;
        let var = l.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
        let sd = var.sqrt() + 1e-9;
        l.iter().map(|x| (x - mean) / sd).collect()
    };
    let (ze, zb) = (z(ettin), z(base));
    let fused: Vec<f64> = ze.iter().zip(&zb).map(|(a, b)| w_ettin * a + (1.0 - w_ettin) * b).collect();
    softmax(&fused.iter().map(|v| *v as f32).collect::<Vec<f32>>())
}

fn temp_for(app: &App, domain_id: &str, qtype: &str) -> Option<f64> {
    app.ettin_temps
        .get(&format!("{domain_id}:{qtype}"))
        .or_else(|| app.ettin_temps.get(qtype))
        .copied()
}

fn temp_apply(probs: &[f64], t: f64) -> Vec<f64> {
    if t <= 0.0 || (t - 1.0).abs() < 1e-9 {
        return probs.to_vec();
    }
    let l: Vec<f64> = probs.iter().map(|p| p.max(1e-12).ln() / t).collect();
    let mx = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = l.iter().map(|v| (v - mx).exp()).collect();
    let sum: f64 = ex.iter().sum();
    ex.iter().map(|e| e / sum).collect()
}

fn action_for(p_correct: f64) -> &'static str {
    if p_correct >= 0.85 {
        "act"
    } else if p_correct >= 0.60 {
        "escalate"
    } else {
        "defer"
    }
}

fn dynamic_scores(table: &Table, state: &Sketch, segments: &[Sketch], instr: &str, opts: &[(String, String)]) -> Vec<f32> {
    let sketches: Vec<Sketch> = opts
        .iter()
        .map(|(n, d)| sketch_text(table, &option_text(instr, n, d)))
        .collect();
    let (dense, sparse) = score_options(state, &sketches);
    if segments.len() > 1 {
        // structural component: best-matching segment per option
        dense.iter().zip(&sparse).zip(&sketches).map(|((d, s), o)| {
            let struct_score = segments.iter()
                .map(|seg| crate::score::cos_dense(&seg.dense, &o.dense))
                .fold(f32::NEG_INFINITY, f32::max);
            // weights tuned on TD-train dynamic slice (eval/dynamic_ab.py sweep):
            // dense .30 / sparse .40 / struct .30 (train-selected, test-verified)
            0.30 * d + 0.40 * s + 0.30 * struct_score
        }).collect()
    } else {
        dense.iter().zip(&sparse).map(|(a, b)| 0.60 * a + 0.40 * b).collect()
    }
}

/// Unsupported-script gate: v0.1 is English/Latin-script only. If a
/// substantial share of alphabetic characters fall outside Latin
/// ranges, refuse explicitly instead of sketching through English
/// tables and answering near-uniform probabilities.
fn unsupported_script(text: &str) -> bool {
    let (mut latin, mut other) = (0usize, 0usize);
    for ch in text.chars() {
        if !ch.is_alphabetic() {
            continue;
        }
        let c = ch as u32;
        if c < 0x0250 || (0x1E00..=0x1EFF).contains(&c) {
            latin += 1;
        } else {
            other += 1;
        }
    }
    other >= 4 && other * 5 > (latin + other)
}

const STOPWORDS: &[&str] = &[
    "the","a","an","is","are","was","were","does","do","did","has","have","had",
    "will","would","can","could","should","user","customer","this","that","it",
    "to","of","in","on","for","and","or","if","then","than","what","which",
    "how","when","where","who","why","be","been","being","am","i","you","he",
    "she","they","we","my","your","their","our","me","him","her","them","us",
];

fn content_words(text: &str) -> Vec<String> {
    crate::sketch::words_of(text)
        .into_iter()
        .filter(|w| w.len() > 2 && !STOPWORDS.contains(&w.as_str()))
        .collect()
}

/// Proposition text for a dynamic noul question: the authored "true"
/// description when present, else the instruction with question
/// framing stripped.
fn proposition(instr: &str, criteria: &[(String, String)]) -> String {
    if let Some((_, d)) = criteria.iter().find(|(n, _)| n == "true") {
        if !d.trim().is_empty() {
            return d.clone();
        }
    }
    instr.trim().trim_end_matches('?').to_string()
}

/// Dynamic noul probability.
///
/// The previous implementation scored the instruction against
/// "not {instruction}"; those sketches are near-identical, so the
/// result was always ~0.5. Instead: the *absolute* fused similarity
/// between state and proposition carries the signal (measured:
/// matching proposition ~0.9, unrelated ~0.05, partial ~0.45), mapped
/// through a logistic, with an explicit penalty when a negation
/// token appears shortly before a proposition keyword in the state
/// ("not charged", "never received"). Uncalibrated by design —
/// dynamic mode is labelled as such — but no longer a coin flip.
fn dynamic_noul_p(table: &Table, state: &Sketch, _segments: &[Sketch], state_text: &str, instr: &str, criteria: &[(String, String)]) -> f64 {
    let prop = proposition(instr, criteria);
    // Whole-state fused similarity (tuned on TD-train dynamic slice,
    // eval/dynamic_ab.py: A=3, C=0.25, B=3.0, P=2.0 — segment-weighted
    // sim measured worse on TD noul subset).
    let prop_sketch = crate::sketch::sketch_text(table, &prop);
    let sim = (0.75 * crate::score::cos_dense(&state.dense, &prop_sketch.dense)
        + 0.25 * crate::score::dot_sparse(&state.sparse, &prop_sketch.sparse)) as f64;
    let mut logit = 3.0 * (sim - 0.25);
    // keyword overlap: proposition content words present in state
    let state_words = crate::sketch::words_of(state_text);
    let keywords = content_words(&prop);
    if !keywords.is_empty() {
        let hits = keywords.iter().filter(|k| {
            state_words.iter().any(|w| w == *k || w.starts_with(k.as_str()) || k.starts_with(w.as_str()))
        }).count();
        logit += 3.0 * (hits as f64 / keywords.len() as f64 - 0.5);
        // negation shortly before a keyword flips the evidence
        const NEG: &[&str] = &["not", "no", "never", "without", "cannot", "cant", "wont", "didnt", "doesnt", "isnt", "wasnt", "havent", "hasnt", "neither", "nor"];
        let negated = state_words.iter().enumerate().any(|(i, w)| {
            NEG.contains(&w.as_str())
                && state_words[i + 1..(i + 4).min(state_words.len())]
                    .iter()
                    .any(|n| keywords.iter().any(|k| n == k || n.starts_with(k.as_str()) || k.starts_with(n.as_str())))
        });
        if negated {
            logit -= 2.0;
        }
    }
    (1.0 / (1.0 + (-logit).exp())).clamp(0.01, 0.99)
}

/// Urgency-cue adjustment for dynamic score questions whose options
/// form a low/mid/high-style scale. Sketch similarity alone cannot
/// tell "can wait" from "blocking" when the state says "today /
/// cancel / deadline"; explicit cues in the state shift the scale.
/// Only fires when option names/descriptions look like a severity
/// scale; other score questions are untouched.
fn score_cue_adjust(state_text: &str, criteria: &[(String, String)], scores: &mut [f32]) {
    let level = |n: &str, d: &str| -> Option<i32> {
        let t = format!("{} {}", n.to_lowercase(), d.to_lowercase());
        if ["high", "blocking", "urgent", "critical", "severe"].iter().any(|k| t.contains(k)) {
            Some(2)
        } else if ["low", "can wait", "minor", "whenever"].iter().any(|k| t.contains(k)) {
            Some(0)
        } else if ["mid", "medium", "soon", "moderate"].iter().any(|k| t.contains(k)) {
            Some(1)
        } else {
            None
        }
    };
    let levels: Vec<Option<i32>> = criteria.iter().map(|(n, d)| level(n, d)).collect();
    if !levels.iter().any(|l| *l == Some(2)) || !levels.iter().any(|l| *l == Some(0)) {
        return;
    }
    let words = crate::sketch::words_of(state_text);
    const HIGH_CUES: &[&str] = &["today", "immediately", "urgent", "asap", "blocking", "blocked", "cancel", "deadline", "emergency", "now", "outage", "down", "cannot", "cant", "stuck"];
    const LOW_CUES: &[&str] = &["whenever", "eventually", "minor", "rush", "week", "month", "someday"];
    let high = words.iter().filter(|w| HIGH_CUES.contains(&w.as_str())).count().min(3) as f32;
    let low = words.iter().filter(|w| LOW_CUES.contains(&w.as_str())).count().min(3) as f32;
    for (i, l) in levels.iter().enumerate() {
        match l {
            Some(2) => scores[i] += 0.035 * high - 0.025 * low,
            Some(0) => scores[i] += 0.035 * low - 0.025 * high,
            _ => {}
        }
    }
}

fn decide(app: &App, req: &Value) -> Value {
    let t0 = Instant::now();
    let domain_id = req["domain_id"].as_str().unwrap_or("");
    let state_text = flatten_state(&req["state"]);
    let cache_key = format!("{:016x}", crate::sketch::fnv1a64(state_text.as_bytes()));
    // Cache lookup clones an Arc only; sketching on a miss happens
    // outside the lock so concurrent requests never serialise on it.
    let cached = { app.cache.lock().unwrap().get(&cache_key) };
    let (state_arc, cache_hit) = match cached {
        Some(v) => (v, true),
        None => {
            let segs_text = segments_of(&req["state"]);
            let s = sketch_text(&app.table, &state_text);
            let segs: Vec<Sketch> = segs_text.iter().map(|t| sketch_text(&app.table, t)).collect();
            let v = Arc::new((s, segs));
            app.cache.lock().unwrap().put(cache_key, Arc::clone(&v));
            (v, false)
        }
    };
    let (state, seg_sketches) = (&state_arc.0, &state_arc.1);
    // A compiled pack answers any non-empty subset of its schema by
    // restricting the head outputs to the requested options (the
    // quickstart 2-option question against the 77-option Banking77
    // pack is the canonical case). Temperature was fitted on the
    // full schema, so subset probabilities are renormalised
    // approximations — still far better calibrated than dynamic.
    let pack_matches = |names: &[String]| -> bool {
        match &app.pack {
            Some(p) => {
                p.domain_id == domain_id
                    && !names.is_empty()
                    && names.iter().all(|n| p.name_index.contains_key(n.as_str()))
            }
            None => false,
        }
    };
    // Request-level Ettin batching (blend mode): score every question's
    // options in ONE flat run per model instead of per-question calls.
    let ettin_cache: HashMap<String, Vec<f64>> = if app.ettin_mode != "lowconf" && ettin_applies(app, domain_id) {
        let scorer = app.ettin.as_ref().unwrap();
        let mut group_qids: Vec<String> = Vec::new();
        let mut groups: Vec<Vec<(String, String)>> = Vec::new();
        if let Some(questions) = req["questions"].as_object() {
            for (qid, q) in questions {
                let instr = q["instructions"].as_str().unwrap_or("");
                let crit: Vec<(String, String)> = if q["type"].as_str() == Some("noul") {
                    // MUST be [true, false] order: ettin_noul_p reads p[0] as P(true),
                    // but TD criteria JSON lists {false, true}.
                    let true_desc = q["criteria"]["true"].as_str().unwrap_or(instr).to_string();
                    let false_desc = q["criteria"]["false"].as_str().map(|s| s.to_string())
                        .unwrap_or_else(|| format!("not {instr}"));
                    vec![("true".into(), true_desc), ("false".into(), false_desc)]
                } else if let Some(m) = q["criteria"].as_object() {
                    m.iter().map(|(k, v)| (k.clone(), v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string()))).collect()
                } else if let Some(a) = q["criteria"].as_array() {
                    a.iter().enumerate().map(|(i, v)| (i.to_string(), v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string()))).collect()
                } else {
                    vec![]
                };
                let st = format!("{instr}\n{state_text}");
                let pairs: Vec<(String, String)> = crit.iter().map(|(n, d)| (st.clone(), format!("{n}: {d}"))).collect();
                if !pairs.is_empty() {
                    group_qids.push(qid.clone());
                    groups.push(pairs);
                }
            }
        }
        match scorer.score_groups_probs(&groups) {
            Ok(res) => group_qids.into_iter().zip(res).collect(),
            Err(e) => {
                eprintln!("ettin batched inference failed, falling back: {e}");
                HashMap::new()
            }
        }
    } else {
        HashMap::new()
    };
    let mut answers = Map::new();
    if let Some(questions) = req["questions"].as_object() {
        for (qid, q) in questions {
            let qtype = q["type"].as_str().unwrap_or("choice");
            let instr = q["instructions"].as_str().unwrap_or("");
            let criteria: Vec<(String, String)> = if let Some(m) = q["criteria"].as_object() {
                m.iter()
                    .map(|(k, v)| {
                        let d = v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string());
                        (k.clone(), d)
                    })
                    .collect()
            } else if let Some(a) = q["criteria"].as_array() {
                a.iter().enumerate().map(|(i, v)| {
                    (i.to_string(), v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string()))
                }).collect()
            } else {
                vec![]
            };
            // multi-pack hit for this (domain, question)
            let multi_hit: Option<(Vec<f32>, f32, Option<f32>, usize)> = app
                .multi
                .get(domain_id)
                .and_then(|p| p.multi_q(qid).map(|mq| {
                    let sc = p.score_multi(state, &req["state"], mq);
                    let true_idx = mq.options.iter().position(|o| o == "true").unwrap_or(0);
                    (sc, mq.temperature.max(1e-6), mq.conformal_qhat_10, true_idx)
                }));
            let ettin_noul_p: Option<f64> = if qtype == "noul" {
                if app.ettin_mode == "lowconf" {
                    let true_desc = criteria.iter().find(|(n, _)| n == "true").map(|(_, d)| d.clone())
                        .unwrap_or_else(|| instr.to_string());
                    let false_desc = criteria.iter().find(|(n, _)| n == "false").map(|(_, d)| d.clone())
                        .unwrap_or_else(|| format!("not {instr}"));
                    let opts = vec![("true".to_string(), true_desc), ("false".to_string(), false_desc)];
                    ettin_probs(app, domain_id, &state_text, instr, &opts).map(|p| p[0])
                } else {
                    ettin_cache.get(qid).and_then(|p| p.first().copied())
                }
            } else {
                None
            };
            let mut entry = Map::new();
            if qtype == "noul" {
                if let Some((mscores, temp, qhat, true_idx)) = &multi_hit {
                    let scaled: Vec<f32> = mscores.iter().map(|s| s / temp).collect();
                    let probs = softmax(&scaled);
                    let p_true_base = probs.get(*true_idx).copied().unwrap_or(0.5);
                    let p_true_raw = match ettin_noul_p {
                        Some(ep) => app.ettin_pack_blend * ep + (1.0 - app.ettin_pack_blend) * p_true_base,
                        None => p_true_base,
                    };
                    let p_true = if ettin_noul_p.is_some() {
                        match temp_for(app, domain_id, "noul") {
                            Some(t) => {
                                let l = (p_true_raw.clamp(1e-9, 1.0 - 1e-9).ln() - (1.0 - p_true_raw.clamp(1e-9, 1.0 - 1e-9)).ln()) / t;
                                1.0 / (1.0 + (-l).exp())
                            }
                            None => p_true_raw,
                        }
                    } else {
                        p_true_raw
                    };
                    let p_correct = p_true.max(1.0 - p_true);
                    entry.insert("answer".into(), json!(p_true));
                    entry.insert("probabilities".into(), json!(p_true));
                    entry.insert("p_correct".into(), json!(p_correct));
                    entry.insert("action".into(), json!(action_for(p_correct)));
                    entry.insert("path".into(), json!("pack"));
                    if let Some(qh) = qhat {
                        let opts = app.multi.get(domain_id).and_then(|p| p.multi_q(qid)).map(|mq| mq.options.clone()).unwrap_or_default();
                        let set: Vec<String> = opts.iter().enumerate()
                            .filter(|(i, _)| probs[*i] >= 1.0 - *qh as f64)
                            .map(|(_, n)| n.clone()).collect();
                        entry.insert("prediction_set".into(), json!(set));
                    }
                } else {
                    let p_true_base = dynamic_noul_p(&app.table, state, seg_sketches, &state_text, instr, &criteria);
                    let p_true_raw = ettin_noul_p.unwrap_or(p_true_base);
                    let p_true = if ettin_noul_p.is_some() {
                        match temp_for(app, domain_id, "noul") {
                            Some(t) => {
                                let c = p_true_raw.clamp(1e-9, 1.0 - 1e-9);
                                let l = (c.ln() - (1.0 - c).ln()) / t;
                                1.0 / (1.0 + (-l).exp())
                            }
                            None => p_true_raw,
                        }
                    } else {
                        p_true_raw
                    };
                    let p_correct = p_true.max(1.0 - p_true);
                    entry.insert("answer".into(), json!(p_true));
                    entry.insert("probabilities".into(), json!(p_true));
                    entry.insert("p_correct".into(), json!(p_correct));
                    entry.insert("action".into(), json!(action_for(p_correct)));
                    entry.insert("path".into(), json!("dynamic"));
                }
            } else {
                let names: Vec<String> = criteria.iter().map(|(n, _)| n.clone()).collect();
                let multi_scored: Option<(Vec<f32>, Option<f32>)> = match (&multi_hit, app.multi.get(domain_id)) {
                    (Some((mscores, temp, qh, _)), Some(mp)) => {
                        let mq = mp.multi_q(qid).unwrap();
                        if names.len() == mq.options.len() && names.iter().all(|n| mq.options.contains(n)) {
                            let aligned: Vec<f32> = names.iter().map(|n| {
                                mscores[mq.options.iter().position(|o| o == n).unwrap()] / temp
                            }).collect();
                            Some((aligned, *qh))
                        } else { None }
                    }
                    _ => None,
                };
                let (scores, path, qhat_used): (Vec<f32>, &str, Option<f32>) = if let Some((aligned, qh)) = multi_scored {
                    (aligned, "pack", qh)
                } else if qtype == "choice" && pack_matches(&names) {
                    let p = app.pack.as_ref().unwrap();
                    let pack_scores = p.score(state, "head_fused");
                    let t = if names.len() != p.len() {
                        p.subset_temperatures.get(&names.len()).copied().unwrap_or(p.temperature)
                    } else {
                        p.temperature
                    }
                    .max(1e-6);
                    let aligned: Vec<f32> = names.iter().map(|n| pack_scores[p.name_index[n.as_str()]] / t).collect();
                    (aligned, "pack", p.conformal_qhat_10)
                } else {
                    let mut sc = dynamic_scores(&app.table, state, seg_sketches, instr, &criteria);
                    if qtype == "score" {
                        score_cue_adjust(&state_text, &criteria, &mut sc);
                        // cosine-scale scores softmax to near-uniform;
                        // sharpen score distributions so p_correct and
                        // expected value carry usable signal
                        for v in &mut sc {
                            *v *= 3.0;
                        }
                    }
                    (sc, "dynamic", None)
                };
                let mut probs = softmax(&scores);
                let mut ettin_used = false;
                let base_conf = probs.iter().cloned().fold(0.0f64, f64::max);
                let ettin_gate = app.ettin_mode != "lowconf" || base_conf < app.ettin_lowconf;
                if ettin_gate {
                    let ep_opt = if app.ettin_mode == "lowconf" {
                        ettin_probs(app, domain_id, &state_text, instr, &criteria)
                    } else {
                        ettin_cache.get(qid).cloned()
                    };
                    if let Some(ep) = ep_opt {
                    probs = if path == "pack" {
                        blend_probs(&ep, &probs, app.ettin_pack_blend)
                    } else {
                        ep
                    };
                    ettin_used = true;
                    }
                }
                if ettin_used {
                    if let Some(t) = temp_for(app, domain_id, qtype) {
                        probs = temp_apply(&probs, t);
                    }
                }
                let best = probs.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i).unwrap_or(0);
                let mut prob_obj = Map::new();
                for (i, (n, _)) in criteria.iter().enumerate() {
                    prob_obj.insert(n.clone(), json!(probs[i]));
                }
                let p_correct = probs.get(best).copied().unwrap_or(0.0);
                entry.insert("answer".into(), json!(names[best]));
                entry.insert("probabilities".into(), Value::Object(prob_obj));
                entry.insert("p_correct".into(), json!(p_correct));
                entry.insert("action".into(), json!(action_for(p_correct)));
                entry.insert("path".into(), json!(path));
                if ettin_used {
                    entry.insert("ettin".into(), json!(true));
                }
                if path == "pack" {
                    if let Some(qhat) = qhat_used {
                        let set: Vec<String> = names.iter().enumerate()
                            .filter(|(i, _)| probs[*i] >= 1.0 - qhat as f64)
                            .map(|(_, n)| n.clone()).collect();
                        entry.insert("prediction_set".into(), json!(set));
                    }
                }
                if qtype == "score" {
                    let expected: f64 = probs.iter().enumerate().map(|(i, p)| {
                        let num: f64 = names[i].split('_').next().unwrap_or("").parse().unwrap_or(i as f64);
                        num * p
                    }).sum();
                    entry.insert("expected".into(), json!(expected));
                }
            }
            answers.insert(qid.clone(), Value::Object(entry));
        }
    }
    json!({
        "answers": answers,
        "model_version": "trisketch-0.1.0",
        "calibration_version": if app.pack.as_ref().map(|p| p.conformal_qhat_10.is_some()).unwrap_or(false) || !app.multi.is_empty() { "temp+conformal-v2" } else { "none-v0" },
        "pack_version": app.pack.as_ref().map(|p| p.pack_id.clone())
            .or_else(|| app.multi.get(domain_id).map(|p| p.pack_id.clone())),
        "policy_profile": req["policy_profile"].as_str().unwrap_or("default-v0"),
        "thresholds": {"act": 0.85, "escalate_below": 0.85, "defer_below": 0.60},
        "latency_ms": t0.elapsed().as_secs_f64() * 1000.0,
        "cache_hit": cache_hit,
        "segments": seg_sketches.len(),
    })
}

fn handle(app: &App, method: &str, path: &str, body: &[u8]) -> (u16, Value) {
    if method == "GET" && path == "/healthz" {
        return (200, json!({"status": "ok"}));
    }
    if method == "POST" && path == "/v1/decide" {
        match serde_json::from_slice::<Value>(body) {
            Ok(v) => {
                if unsupported_script(&flatten_state(&v["state"])) {
                    return (422, json!({
                        "error": "unsupported_language",
                        "detail": "TriSketch v0.1 supports English / Latin-script state text only; refusing rather than answering from English tables"
                    }));
                }
                return (200, decide(app, &v));
            }
            Err(e) => return (422, json!({"error": e.to_string()})),
        }
    }
    (404, json!({"error": "not found"}))
}

fn handle_conn(app: Arc<App>, mut stream: TcpStream) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(10)));
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    loop {
        let mut first = String::new();
        match reader.read_line(&mut first) {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        let parts: Vec<&str> = first.split_whitespace().collect();
        if parts.len() < 2 {
            return;
        }
        let (method, path) = (parts[0].to_string(), parts[1].to_string());
        let http11 = parts.get(2).map(|v| *v == "HTTP/1.1").unwrap_or(false);
        let mut content_len: usize = 0;
        let mut keep_alive = http11;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).is_err() {
                return;
            }
            let t = line.trim();
            if t.is_empty() {
                break;
            }
            let lower = t.to_lowercase();
            if let Some(v) = lower.strip_prefix("content-length:") {
                content_len = v.trim().parse().unwrap_or(0);
            } else if let Some(v) = lower.strip_prefix("connection:") {
                keep_alive = v.trim() == "keep-alive";
            }
        }
        let mut body = vec![0u8; content_len];
        if reader.read_exact(&mut body).is_err() {
            return;
        }
        let (code, val) = handle(&app, &method, &path, &body);
        let reason = if code == 200 { "OK" } else if code == 404 { "Not Found" } else { "Unprocessable Entity" };
        let payload = val.to_string();
        let conn = if keep_alive { "keep-alive" } else { "close" };
        let resp = format!(
            "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n{payload}",
            payload.len()
        );
        if stream.write_all(resp.as_bytes()).is_err() || !keep_alive {
            return;
        }
    }
}

pub fn serve(table: Table, packs: Vec<Pack>, ettin: Option<std::sync::Arc<crate::ettin::EttinScorer>>, ettin_domains: Vec<String>, ettin_mode: String, ettin_lowconf: f64, ettin_pack_blend: f64, ettin_temps: HashMap<String, f64>, addr: &str) {
    let (mut single, mut multi) = (None, HashMap::new());
    for p in packs {
        if p.is_multi {
            multi.insert(p.domain_id.clone(), p);
        } else if single.is_none() {
            single = Some(p);
        }
    }
    let app = Arc::new(App {
        table,
        pack: single,
        multi,
        ettin,
        ettin_domains,
        ettin_mode,
        ettin_lowconf,
        ettin_pack_blend,
        ettin_temps,
        cache: std::sync::Mutex::new(StateCache {
            map: HashMap::new(),
            order: std::collections::VecDeque::new(),
            cap: 10_000,
        }),
    });
    let listener = TcpListener::bind(addr).expect("bind");
    eprintln!("trisketch serving on http://{addr} single_pack={} multi_domains={}",
        app.pack.as_ref().map(|p| p.pack_id.as_str()).unwrap_or("none"),
        app.multi.keys().cloned().collect::<Vec<_>>().join(","));
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let app = Arc::clone(&app);
                std::thread::spawn(move || handle_conn(app, s));
            }
            Err(_) => continue,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn script_gate() {
        assert!(unsupported_script("ខ្ញុំបាត់កាតរបស់ខ្ញុំ"));
        assert!(unsupported_script("私のカードが盗まれました"));
        assert!(!unsupported_script("my card was lost yesterday"));
        assert!(!unsupported_script("café résumé naïve"));
        assert!(!unsupported_script("order 12345, £50.00"));
    }

    #[test]
    fn proposition_strips_question() {
        assert_eq!(proposition("Does the user threaten to cancel?", &[]), "Does the user threaten to cancel");
        let crit = vec![("true".to_string(), "user threatens to cancel".to_string())];
        assert_eq!(proposition("ignored?", &crit), "user threatens to cancel");
    }
}
