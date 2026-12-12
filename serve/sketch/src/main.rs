mod ettin;
mod pack;
mod score;
mod server;
mod sketch;
mod table;

use score::*;
use sketch::*;
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::path::Path;
use std::time::Instant;

fn pct(sorted_ms: &[f64], p: f64) -> f64 {
    if sorted_ms.is_empty() {
        return 0.0;
    }
    let i = ((p / 100.0) * (sorted_ms.len() - 1) as f64).round() as usize;
    sorted_ms[i.min(sorted_ms.len() - 1)]
}

fn bench(table: &table::Table) {
    let words = [
        "billing", "invoice", "charge", "refund", "card", "lost", "stolen", "ticket",
        "password", "account", "payment", "failed", "error", "support", "customer",
        "order", "delivery", "address", "change", "update", "service", "network",
    ];
    for n_tokens in [32usize, 128, 512] {
        let state: Vec<&str> = (0..n_tokens).map(|i| words[i % words.len()]).collect();
        let state = state.join(" ");
        for k in [2usize, 20, 255] {
            let opts: Vec<Sketch> = (0..k)
                .map(|i| {
                    let t = format!(
                        "which team handles {} {}",
                        words[i % words.len()],
                        words[(i * 7 + 3) % words.len()]
                    );
                    sketch_text(table, &t)
                })
                .collect();
            let codes: Vec<Vec<u64>> = opts.iter().map(|o| binary_code(&o.dense)).collect();
            let iters = 300;
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let s = sketch_text(table, &state);
                if k > 64 {
                    let code = binary_code(&s.dense);
                    let _cand = prefilter(&code, &codes, 64);
                }
                let (d, sp) = score_options(&s, &opts);
                let _fused: Vec<f32> = d.iter().zip(&sp).map(|(a, b)| 0.75 * a + 0.25 * b).collect();
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "tokens={n_tokens:4} k={k:3}  p50={:.3} ms  p95={:.3} ms  (sketch+score, in-process)",
                pct(&times, 50.0),
                pct(&times, 95.0)
            );
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("bench");
    let dir = Path::new("serve/assets");
    let tbl = table::Table::load(dir).expect("load table");
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    match mode {
        "bench" => bench(&tbl),
        "sketch-jsonl" => {
            for line in stdin.lock().lines() {
                let line = line.unwrap();
                if line.trim().is_empty() {
                    continue;
                }
                let v: Value = serde_json::from_str(&line).unwrap();
                let text = v["text"].as_str().unwrap_or("");
                let s = sketch_text(&tbl, text);
                let sparse_json: Vec<Value> = s
                    .sparse
                    .iter()
                    .map(|(b, val)| json!([b, val]))
                    .collect();
                writeln!(
                    out,
                    "{}",
                    json!({"dense": s.dense, "sparse": sparse_json})
                )
                .unwrap();
            }
        }
        "score-jsonl" => {
            for line in stdin.lock().lines() {
                let line = line.unwrap();
                if line.trim().is_empty() {
                    continue;
                }
                let v: Value = serde_json::from_str(&line).unwrap();
                let state = v["state"].as_str().unwrap_or("");
                let instr = v["instruction"].as_str().unwrap_or("");
                let alpha = v["alpha"].as_f64().unwrap_or(0.75) as f32;
                let beta = v["beta"].as_f64().unwrap_or(0.25) as f32;
                let s = sketch_text(&tbl, state);
                let opts: Vec<Sketch> = v["options"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|o| {
                        let name = o["name"].as_str().unwrap_or("");
                        let desc = o["description"].as_str().unwrap_or("");
                        sketch_text(&tbl, &option_text(instr, name, desc))
                    })
                    .collect();
                let (dense, sparse) = score_options(&s, &opts);
                let fused: Vec<f32> = dense
                    .iter()
                    .zip(&sparse)
                    .map(|(d, sp)| alpha * d + beta * sp)
                    .collect();
                writeln!(
                    out,
                    "{}",
                    json!({"dense": dense, "sparse": sparse, "fused": fused})
                )
                .unwrap();
            }
        }
        "pack-score-jsonl" => {
            let pack_path = args.get(2).expect("usage: pack-score-jsonl <pack.json> <mode>");
            let mode_arg = args.get(3).map(|s| s.as_str()).unwrap_or("head_fused");
            let pk = pack::Pack::load(pack_path).expect("load pack");
            for line in stdin.lock().lines() {
                let line = line.unwrap();
                if line.trim().is_empty() {
                    continue;
                }
                let v: Value = serde_json::from_str(&line).unwrap();
                let text = v["text"]
                    .as_str()
                    .or_else(|| v["state"].as_str())
                    .unwrap_or("");
                let s = sketch_text(&tbl, text);
                let scores = pk.score(&s, mode_arg);
                writeln!(out, "{}", json!({"scores": scores})).unwrap();
            }
        }
        "serve" => {
            let pack_paths: Vec<&String> = args.iter().skip(2).filter(|a| a.ends_with(".json")).collect();
            let addr = args
                .iter()
                .find(|a| a.contains(':'))
                .map(|s| s.as_str())
                .unwrap_or("127.0.0.1:8787");
            let packs: Vec<pack::Pack> = pack_paths.iter().map(|p| pack::Pack::load(p).expect("load pack")).collect();
            let ettin_sidecar = std::env::var("ETTIN_SIDECAR").ok();
            let ettin = if ettin_sidecar.is_some() || std::env::var("ETTIN_ONNX").is_ok() {
                let tok_path = std::env::var("ETTIN_TOKENIZER")
                    .unwrap_or_else(|_| "serve/assets/ettin_tokenizer.json".to_string());
                let mut paths = vec![];
                if let Ok(p) = std::env::var("ETTIN_ONNX") { paths.push(p); }
                if let Ok(second) = std::env::var("ETTIN_ONNX2") { paths.push(second); }
                Some(std::sync::Arc::new(
                    ettin::EttinScorer::load_many(&paths, &tok_path, ettin_sidecar.clone())
                        .expect("load ettin scorer"),
                ))
            } else {
                None
            };
            let ettin_domains: Vec<String> = std::env::var("ETTIN_DOMAINS")
                .map(|v| v.split(',').filter(|s| !s.is_empty()).map(|s| s.to_string()).collect())
                .unwrap_or_default();
            let ettin_mode = std::env::var("ETTIN_MODE").unwrap_or_else(|_| "blend".to_string());
            let ettin_lowconf: f64 = std::env::var("ETTIN_LOWCONF").ok().and_then(|v| v.parse().ok()).unwrap_or(0.7);
            let ettin_pack_blend: f64 = std::env::var("ETTIN_PACK_BLEND").ok().and_then(|v| v.parse().ok()).unwrap_or(0.75);
            let ettin_temps: std::collections::HashMap<String, f64> = std::env::var("ETTIN_CALIB")
                .ok()
                .and_then(|p| std::fs::read_to_string(&p).ok())
                .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                .map(|v| {
                    let mut m = std::collections::HashMap::new();
                    if let Some(o) = v.get("temps").and_then(|x| x.as_object()) {
                        for (k, val) in o {
                            if let Some(f) = val.as_f64() {
                                m.insert(k.clone(), f);
                            }
                        }
                    }
                    if let Some(wf) = v.get("workflow_temps").and_then(|x| x.as_object()) {
                        for (domain, inner) in wf {
                            if let Some(o) = inner.as_object() {
                                for (k, val) in o {
                                    if let Some(f) = val.as_f64() {
                                        m.insert(format!("{domain}:{k}"), f);
                                    }
                                }
                            }
                        }
                    }
                    m
                })
                .unwrap_or_default();
            server::serve(tbl, packs, ettin, ettin_domains, ettin_mode, ettin_lowconf, ettin_pack_blend, ettin_temps, addr);
        }
        other => {
            eprintln!("unknown mode {other}; expected bench|sketch-jsonl|score-jsonl|pack-score-jsonl|serve");
            std::process::exit(2);
        }
    }
}
