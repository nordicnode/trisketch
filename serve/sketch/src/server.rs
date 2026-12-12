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
    cache: std::sync::Mutex<StateCache>,
}

struct StateCache {
    map: HashMap<String, (Sketch, Vec<Sketch>)>,
    order: std::collections::VecDeque<String>,
    cap: usize,
}

impl StateCache {
    fn get(&mut self, key: &str) -> Option<(Sketch, Vec<Sketch>)> {
        self.map.get(key).cloned()
    }
    fn put(&mut self, key: String, val: (Sketch, Vec<Sketch>)) {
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
            0.60 * d + 0.20 * s + 0.20 * struct_score
        }).collect()
    } else {
        dense.iter().zip(&sparse).map(|(a, b)| 0.75 * a + 0.25 * b).collect()
    }
}

fn decide(app: &App, req: &Value) -> Value {
    let t0 = Instant::now();
    let domain_id = req["domain_id"].as_str().unwrap_or("");
    let state_text = flatten_state(&req["state"]);
    let cache_key = format!("{:016x}", crate::sketch::fnv1a64(state_text.as_bytes()));
    let (state, seg_sketches, cache_hit) = {
        let mut cache = app.cache.lock().unwrap();
        if let Some((s, segs)) = cache.get(&cache_key) {
            (s, segs, true)
        } else {
            let segs_text = segments_of(&req["state"]);
            let s = sketch_text(&app.table, &state_text);
            let segs: Vec<Sketch> = segs_text.iter().map(|t| sketch_text(&app.table, t)).collect();
            cache.put(cache_key, (s.clone(), segs.clone()));
            (s, segs, false)
        }
    };
    let pack_matches = |names: &[String]| -> bool {
        match &app.pack {
            Some(p) => {
                p.domain_id == domain_id
                    && names.len() == p.len()
                    && names.iter().all(|n| p.names.iter().any(|pn| pn == n))
            }
            None => false,
        }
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
                    let sc = p.score_multi(&state, &req["state"], mq);
                    let true_idx = mq.options.iter().position(|o| o == "true").unwrap_or(0);
                    (sc, mq.temperature.max(1e-6), mq.conformal_qhat_10, true_idx)
                }));
            let ettin_noul_p: Option<f64> = if qtype == "noul" {
                let true_desc = criteria.iter().find(|(n, _)| n == "true").map(|(_, d)| d.clone())
                    .unwrap_or_else(|| instr.to_string());
                let false_desc = criteria.iter().find(|(n, _)| n == "false").map(|(_, d)| d.clone())
                    .unwrap_or_else(|| format!("not {instr}"));
                let opts = vec![("true".to_string(), true_desc), ("false".to_string(), false_desc)];
                ettin_probs(app, domain_id, &state_text, instr, &opts).map(|p| p[0])
            } else {
                None
            };
            let mut entry = Map::new();
            if qtype == "noul" {
                if let Some((mscores, temp, qhat, true_idx)) = &multi_hit {
                    let scaled: Vec<f32> = mscores.iter().map(|s| s / temp).collect();
                    let probs = softmax(&scaled);
                    let p_true_base = probs.get(*true_idx).copied().unwrap_or(0.5);
                    let p_true = match ettin_noul_p {
                        Some(ep) => app.ettin_pack_blend * ep + (1.0 - app.ettin_pack_blend) * p_true_base,
                        None => p_true_base,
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
                    let opts = vec![
                        (instr.to_string(), String::new()),
                        (format!("not {instr}"), String::new()),
                    ];
                    let scores = dynamic_scores(&app.table, &state, &seg_sketches, "", &opts);
                    let probs = softmax(&scores);
                    let p_true_base = probs.first().copied().unwrap_or(0.5);
                    let p_true = ettin_noul_p.unwrap_or(p_true_base);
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
                    let pack_scores = p.score(&state, "head_fused");
                    let idx: HashMap<&str, usize> = p.names.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect();
                    let t = p.temperature.max(1e-6);
                    let aligned: Vec<f32> = names.iter().map(|n| pack_scores[idx[n.as_str()]] / t).collect();
                    (aligned, "pack", p.conformal_qhat_10)
                } else {
                    (dynamic_scores(&app.table, &state, &seg_sketches, instr, &criteria), "dynamic", None)
                };
                let mut probs = softmax(&scores);
                let mut ettin_used = false;
                let base_conf = probs.iter().cloned().fold(0.0f64, f64::max);
                let ettin_gate = app.ettin_mode != "lowconf" || base_conf < app.ettin_lowconf;
                if ettin_gate {
                    if let Some(ep) = ettin_probs(app, domain_id, &state_text, instr, &criteria) {
                    probs = if path == "pack" {
                        blend_probs(&ep, &probs, app.ettin_pack_blend)
                    } else {
                        ep
                    };
                    ettin_used = true;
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
            Ok(v) => return (200, decide(app, &v)),
            Err(e) => return (422, json!({"error": e.to_string()})),
        }
    }
    (404, json!({"error": "not found"}))
}

fn handle_conn(app: Arc<App>, mut stream: TcpStream) {
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(10)));
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut first = String::new();
    if reader.read_line(&mut first).is_err() {
        return;
    }
    let parts: Vec<&str> = first.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let (method, path) = (parts[0], parts[1]);
    let mut content_len: usize = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() {
            return;
        }
        let t = line.trim();
        if t.is_empty() {
            break;
        }
        if let Some(v) = t.to_lowercase().strip_prefix("content-length:") {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; content_len];
    let _ = reader.read_exact(&mut body);
    let (code, val) = handle(&app, method, path, &body);
    let reason = if code == 200 { "OK" } else if code == 404 { "Not Found" } else { "Unprocessable Entity" };
    let payload = val.to_string();
    let resp = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    let _ = stream.write_all(resp.as_bytes());
}

pub fn serve(table: Table, packs: Vec<Pack>, ettin: Option<std::sync::Arc<crate::ettin::EttinScorer>>, ettin_domains: Vec<String>, ettin_mode: String, ettin_lowconf: f64, ettin_pack_blend: f64, addr: &str) {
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
