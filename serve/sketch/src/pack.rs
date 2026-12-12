//! Decision Pack loader + scoring (spec §5.6, v0 pack format from
//! train/pack_compiler.py). Modes mirror eval/pack_eval.py exactly:
//!   desc_dense, desc_sparse, desc_fused, centroid_dense,
//!   head_dense, head_sparse, head_fused (z-scored sum)

use crate::score::{binary_code, cos_dense, dot_sparse, hamming};
use crate::sketch::Sketch;
use base64::Engine;
use serde_json::Value;

pub struct MultiQ {
    pub qtype: String,
    pub options: Vec<String>,
    pub mode: String,
    pub temperature: f32,
    pub conformal_qhat_10: Option<f32>,
    pub dense_coef: Option<(Vec<i8>, Vec<f32>, usize)>, // (K*dim, scales, dim)
    pub dense_intercept: Vec<f32>,
    pub sparse_coef: Option<(Vec<i8>, Vec<f32>, usize)>,
    pub sparse_intercept: Vec<f32>,
    pub struct_paths: Vec<Vec<String>>,
    pub struct_mu: Vec<f32>,
    pub struct_sd: Vec<f32>,
    pub struct_scale: f32,
}

pub struct Pack {
    pub pack_id: String,
    pub domain_id: String,
    pub instruction: String,
    pub names: Vec<String>,
    pub name_index: std::collections::HashMap<String, usize>,
    pub descriptions: Vec<String>,
    pub dense_desc: Vec<Vec<f32>>,
    pub sparse_desc: Vec<Vec<(u32, f32)>>,
    pub centroid_dense: Vec<Vec<f32>>, // dequantised, normalised
    pub centroid_codes: Vec<Vec<u64>>,
    pub head_dense_coef: Vec<Vec<f32>>, // dequantised
    pub head_dense_intercept: Vec<f32>,
    pub head_sparse: Vec<Vec<(u32, f32)>>, // sorted by bucket
    pub head_sparse_intercept: Vec<f32>,
    pub head_sparse_full: Option<(Vec<i8>, Vec<f32>, usize)>, // (coef K*dim, scales, dim)
    pub exemplars_dense: Vec<Vec<f32>>,
    pub exemplars_option: Vec<usize>,
    pub temperature: f32,
    pub conformal_qhat_10: Option<f32>,
    pub subset_temperatures: std::collections::HashMap<usize, f32>,
    pub is_multi: bool,
    pub multi: Option<std::collections::HashMap<String, MultiQ>>,
}

fn dequant_rows(b64: &str, scales: &[f32], dim: usize) -> Vec<Vec<f32>> {
    let raw = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .expect("pack base64");
    let k = scales.len();
    let mut out = Vec::with_capacity(k);
    for i in 0..k {
        let row: Vec<f32> = raw[i * dim..(i + 1) * dim]
            .iter()
            .map(|b| *b as i8 as f32 * scales[i])
            .collect();
        out.push(row);
    }
    out
}

fn decode_binary_hex(hex: &str, dim: usize) -> Vec<u64> {
    // Python np.packbits order: dim i -> byte i/8, bit (7 - i%8) (MSB first).
    // Convert to Rust word layout: word i/64, bit i%64.
    let bytes: Vec<u8> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect();
    let mut words = vec![0u64; dim.div_ceil(64)];
    for d in 0..dim {
        let bit = (bytes[d / 8] >> (7 - (d % 8))) & 1;
        if bit == 1 {
            words[d / 64] |= 1u64 << (d % 64);
        }
    }
    words
}

fn sparse_pairs(v: &Value) -> Vec<(u32, f32)> {
    let mut out: Vec<(u32, f32)> = v
        .as_array()
        .map(|a| {
            a.iter()
                .map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap() as f32))
                .collect()
        })
        .unwrap_or_default();
    out.sort_unstable_by_key(|(b, _)| *b);
    out
}

impl Pack {
    pub fn load(path: &str) -> Result<Pack, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        if v.get("format").and_then(|f| f.as_str()) == Some("multi-v1") {
            return Self::load_multi(&v);
        }
        let opts = v["options"].as_array().ok_or("pack.options")?;
        let k = opts.len();
        let names: Vec<String> = opts.iter().map(|o| o["name"].as_str().unwrap_or("").into()).collect();
        let descriptions: Vec<String> = opts
            .iter()
            .map(|o| o["description"].as_str().unwrap_or("").into())
            .collect();
        let dense_desc: Vec<Vec<f32>> = opts
            .iter()
            .map(|o| o["dense_desc"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect())
            .collect();
        let dim = dense_desc.first().map(|r| r.len()).unwrap_or(256);
        let sparse_desc: Vec<Vec<(u32, f32)>> = opts.iter().map(|o| sparse_pairs(&o["sparse_desc"])).collect();
        let cent_scales: Vec<f32> = opts.iter().map(|o| o["dense_centroid_scale"].as_f64().unwrap() as f32).collect();
        let cent_b64: Vec<String> = opts.iter().map(|o| o["dense_centroid_int8_b64"].as_str().unwrap().to_string()).collect();
        let mut centroid_dense = Vec::with_capacity(k);
        for i in 0..k {
            let mut rows = dequant_rows(&cent_b64[i], &cent_scales[i..i + 1], dim);
            let row = rows.remove(0);
            let n = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            centroid_dense.push(row.iter().map(|x| x / n).collect());
        }
        let centroid_codes: Vec<Vec<u64>> = opts
            .iter()
            .map(|o| decode_binary_hex(o["binary_hex"].as_str().unwrap(), dim))
            .collect();
        let heads = &v["heads"];
        let coef_scales: Vec<f32> = heads["dense_coef_scales"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
        let head_dense_coef = dequant_rows(heads["dense_coef_int8_b64"].as_str().unwrap(), &coef_scales, dim);
        let head_dense_intercept: Vec<f32> = heads["dense_intercept"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
        let head_sparse: Vec<Vec<(u32, f32)>> = heads["sparse_top"].as_array().unwrap().iter().map(sparse_pairs).collect();
        let head_sparse_full = match heads.get("sparse_full") {
            Some(f) if !f.is_null() => {
                let dimf = f["dim"].as_u64().unwrap() as usize;
                let scales: Vec<f32> = f["scales"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
                let raw = base64::engine::general_purpose::STANDARD
                    .decode(f["coef_int8_b64"].as_str().unwrap())
                    .map_err(|e| e.to_string())?;
                let coef: Vec<i8> = raw.iter().map(|b| *b as i8).collect();
                Some((coef, scales, dimf))
            }
            _ => None,
        };
        let head_sparse_intercept: Vec<f32> = heads["sparse_intercept"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
        let (mut ex_dense, mut ex_opt) = (Vec::new(), Vec::new());
        if let Some(exs) = v["exemplars"].as_array() {
            for e in exs {
                let sc = e["dense_scale"].as_f64().unwrap() as f32;
                let raw = base64::engine::general_purpose::STANDARD
                    .decode(e["dense_int8_b64"].as_str().unwrap())
                    .map_err(|e| e.to_string())?;
                let mut row: Vec<f32> = raw.iter().map(|b| *b as i8 as f32 * sc).collect();
                let n = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                for x in &mut row { *x /= n; }
                ex_dense.push(row);
                ex_opt.push(e["option"].as_u64().unwrap() as usize);
            }
        }
        let _ = binary_code; // (code layout helper used by prefilter tests)
        let (temperature, conformal_qhat_10) = match v.get("calibration") {
            Some(c) => (
                c["temperature"].as_f64().unwrap_or(1.0) as f32,
                c["conformal_qhat"]["0.1"].as_f64().map(|x| x as f32),
            ),
            None => (1.0, None),
        };
        let subset_temperatures: std::collections::HashMap<usize, f32> = v
            .get("subset_temperatures")
            .and_then(|s| s.as_object())
            .map(|o| {
                o.iter()
                    .filter_map(|(k, val)| k.parse::<usize>().ok().zip(val.as_f64().map(|f| f as f32)))
                    .collect()
            })
            .unwrap_or_default();
        let name_index = names.iter().enumerate().map(|(i, n)| (n.clone(), i)).collect();
        Ok(Pack {
            pack_id: v["pack_id"].as_str().unwrap_or("").into(),
            domain_id: v["domain_id"].as_str().unwrap_or("").into(),
            instruction: v["instruction"].as_str().unwrap_or("").into(),
            names, name_index, descriptions, dense_desc, sparse_desc, centroid_dense, centroid_codes,
            head_dense_coef, head_dense_intercept, head_sparse, head_sparse_intercept,
            head_sparse_full,
            exemplars_dense: ex_dense, exemplars_option: ex_opt,
            temperature, conformal_qhat_10,
            subset_temperatures,
            is_multi: false,
            multi: None,
        })
    }

    fn load_multi(v: &Value) -> Result<Pack, String> {
        let decode_coef = |obj: &Value, b64key: &str, scaleskey: &str, dimkey: &str| -> Option<(Vec<i8>, Vec<f32>, usize)> {
            let b64 = obj.get(b64key)?.as_str()?;
            let scales: Vec<f32> = obj[scaleskey].as_array()?.iter().map(|x| x.as_f64().unwrap() as f32).collect();
            let dim = obj[dimkey].as_u64()? as usize;
            let raw = base64::engine::general_purpose::STANDARD.decode(b64).ok()?;
            Some((raw.iter().map(|b| *b as i8).collect(), scales, dim))
        };
        let mut multi = std::collections::HashMap::new();
        for (qid, q) in v["questions"].as_object().ok_or("multi questions")? {
            let st = &q["struct"];
            let paths: Vec<Vec<String>> = st["paths"].as_array().map(|a| {
                a.iter().map(|p| p.as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect()).collect()
            }).unwrap_or_default();
            multi.insert(qid.clone(), MultiQ {
                qtype: q["type"].as_str().unwrap_or("choice").into(),
                options: q["options"].as_array().unwrap().iter().map(|o| o.as_str().unwrap().to_string()).collect(),
                mode: q["mode"].as_str().unwrap_or("denseStruct").into(),
                temperature: q["temperature"].as_f64().unwrap_or(1.0) as f32,
                conformal_qhat_10: q["conformal_qhat_10"].as_f64().map(|x| x as f32),
                dense_coef: decode_coef(q, "dense_coef_int8_b64", "dense_coef_scales", "dense_dim"),
                dense_intercept: q["dense_intercept"].as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap() as f32).collect()).unwrap_or_default(),
                sparse_coef: decode_coef(q, "sparse_coef_int8_b64", "sparse_coef_scales", "sparse_dim"),
                sparse_intercept: q["sparse_intercept"].as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap() as f32).collect()).unwrap_or_default(),
                struct_paths: paths,
                struct_mu: st["mu"].as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap() as f32).collect()).unwrap_or_default(),
                struct_sd: st["sd"].as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap() as f32).collect()).unwrap_or_default(),
                struct_scale: st["scale"].as_f64().unwrap_or(2.0) as f32,
            });
        }
        Ok(Pack {
            pack_id: v["pack_id"].as_str().unwrap_or("").into(),
            domain_id: v["domain_id"].as_str().unwrap_or("").into(),
            instruction: String::new(),
            names: vec![], name_index: std::collections::HashMap::new(), descriptions: vec![], dense_desc: vec![], sparse_desc: vec![],
            centroid_dense: vec![], centroid_codes: vec![],
            head_dense_coef: vec![], head_dense_intercept: vec![],
            head_sparse: vec![], head_sparse_intercept: vec![], head_sparse_full: None,
            exemplars_dense: vec![], exemplars_option: vec![],
            temperature: 1.0, conformal_qhat_10: None,
            subset_temperatures: std::collections::HashMap::new(),
            is_multi: true,
            multi: Some(multi),
        })
    }

    pub fn multi_q(&self, qid: &str) -> Option<&MultiQ> {
        self.multi.as_ref().and_then(|m| m.get(qid))
    }

    fn struct_features(&self, mq: &MultiQ, state: &Value) -> Vec<f32> {
        mq.struct_paths.iter().enumerate().map(|(j, path)| {
            let mut cur = state;
            let mut found = true;
            for seg in path {
                if seg.starts_with('[') && seg.ends_with(']') {
                    let i: usize = seg[1..seg.len() - 1].parse().unwrap_or(usize::MAX);
                    match cur.as_array().and_then(|a| a.get(i)) {
                        Some(n) => cur = n,
                        None => { found = false; break; }
                    }
                } else {
                    match cur.as_object().and_then(|o| o.get(seg)) {
                        Some(n) => cur = n,
                        None => { found = false; break; }
                    }
                }
            }
            let val: f32 = if found {
                match cur {
                    Value::Bool(b) => if *b { 1.0 } else { 0.0 },
                    Value::Number(n) => n.as_f64().unwrap_or(0.0) as f32,
                    _ => mq.struct_mu.get(j).copied().unwrap_or(0.0),
                }
            } else {
                mq.struct_mu.get(j).copied().unwrap_or(0.0)
            };
            let sd = mq.struct_sd.get(j).copied().unwrap_or(1.0).max(1e-9);
            let mu = mq.struct_mu.get(j).copied().unwrap_or(0.0);
            ((val - mu) / sd) * mq.struct_scale
        }).collect()
    }

    /// Multi-question pack scoring. Returns raw scores aligned to mq.options.
    pub fn score_multi(&self, s: &Sketch, state: &Value, mq: &MultiQ) -> Vec<f32> {
        let k = mq.options.len();
        let mut dense_logits: Option<Vec<f32>> = None;
        if let Some((coef, scales, dim)) = &mq.dense_coef {
            let sf = self.struct_features(mq, state);
            let mut x: Vec<f32> = s.dense.clone();
            x.extend(sf.iter());
            x.truncate(*dim);
            let mut out = mq.dense_intercept.clone();
            out.resize(k, 0.0);
            for c in 0..k {
                let mut acc = out[c];
                let row = coef.get(c * *dim..(c + 1) * *dim).unwrap_or(&[]);
                for d in 0..(*dim).min(x.len()).min(row.len()) {
                    acc += scales[c] * row[d] as f32 * x[d];
                }
                out[c] = acc;
            }
            dense_logits = Some(out);
        }
        let mut sparse_logits: Option<Vec<f32>> = None;
        if let Some((coef, scales, dim)) = &mq.sparse_coef {
            let mut out = mq.sparse_intercept.clone();
            out.resize(k, 0.0);
            for (bucket, val) in &s.sparse {
                let b = *bucket as usize;
                if b >= *dim { continue; }
                for c in 0..k {
                    if let Some(v) = coef.get(c * *dim + b) {
                        out[c] += scales[c] * *v as f32 * val;
                    }
                }
            }
            sparse_logits = Some(out);
        }
        match (mq.mode.as_str(), dense_logits, sparse_logits) {
            ("sparse", _, Some(sp)) => sp,
            ("fused", Some(d), Some(sp)) => zfuse(&d, &sp, 0.5, 0.5),
            (_, Some(d), _) => d,
            (_, _, Some(sp)) => sp,
            _ => vec![0.0; k],
        }
    }

    pub fn len(&self) -> usize { self.names.len() }

    fn desc_dense(&self, s: &Sketch) -> Vec<f32> {
        self.dense_desc.iter().map(|d| cos_dense(&s.dense, d)).collect()
    }
    fn desc_sparse(&self, s: &Sketch) -> Vec<f32> {
        self.sparse_desc.iter().map(|d| dot_sparse(&s.sparse, d)).collect()
    }
    fn centroid_dense(&self, s: &Sketch) -> Vec<f32> {
        self.centroid_dense.iter().map(|d| cos_dense(&s.dense, d)).collect()
    }
    fn head_dense(&self, s: &Sketch) -> Vec<f32> {
        self.head_dense_coef.iter().zip(&self.head_dense_intercept)
            .map(|(w, b)| cos_dense(&s.dense, w) + b).collect()
    }
    fn head_sparse(&self, s: &Sketch) -> Vec<f32> {
        if let Some((coef, scales, dimf)) = &self.head_sparse_full {
            let mut out = self.head_sparse_intercept.clone();
            for (bucket, val) in &s.sparse {
                let b = *bucket as usize;
                if b >= *dimf { continue; }
                for c in 0..out.len() {
                    out[c] += scales[c] * coef[c * dimf + b] as f32 * val;
                }
            }
            return out;
        }
        self.head_sparse.iter().zip(&self.head_sparse_intercept)
            .map(|(w, b)| dot_sparse(&s.sparse, w) + b).collect()
    }

    pub fn exemplar_vote(&self, s: &Sketch) -> Vec<f32> {
        let k = self.len();
        let mut vote = vec![0f32; k];
        if self.exemplars_dense.is_empty() { return vote; }
        let mut sims: Vec<(f32, usize)> = self.exemplars_dense.iter().enumerate()
            .map(|(i, e)| (cos_dense(&s.dense, e), self.exemplars_option[i]))
            .collect();
        sims.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for (sim, opt) in sims.into_iter().take(10) {
            if sim > 0.0 { vote[opt] += sim; }
        }
        vote
    }

    /// Binary prefilter recall helper: fraction where argmax-centroid
    /// option survives Hamming top-`keep` (used in tests/bench only).
    pub fn prefilter_keeps(&self, s: &Sketch, keep: usize) -> bool {
        let code = binary_code(&s.dense);
        let best = self.centroid_dense(s).iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        let mut dists: Vec<(u32, usize)> = self.centroid_codes.iter().enumerate()
            .map(|(i, c)| (hamming(&code, c), i)).collect();
        dists.sort_unstable();
        dists.iter().take(keep).any(|(_, i)| *i == best)
    }

    pub fn score(&self, s: &Sketch, mode: &str) -> Vec<f32> {
        match mode {
            "desc_dense" => self.desc_dense(s),
            "desc_sparse" => self.desc_sparse(s),
            "desc_fused" => zfuse(&self.desc_dense(s), &self.desc_sparse(s), 0.6, 0.4),
            "centroid_dense" => self.centroid_dense(s),
            "centroid_fused" => zfuse(&self.centroid_dense(s), &self.desc_sparse(s), 0.6, 0.4),
            "head_dense" => self.head_dense(s),
            "head_sparse" => self.head_sparse(s),
            "head_fused" => zfuse(&self.head_dense(s), &self.head_sparse(s), 0.5, 0.5),
            "head_fused_ex0.25" => {
                let base = zfuse(&self.head_dense(s), &self.head_sparse(s), 0.5, 0.5);
                let vote = self.exemplar_vote(s);
                zadd(&base, &vote, 0.25)
            }
            other => panic!("unknown pack mode {other}"),
        }
    }
}

fn zscore(v: &[f32]) -> Vec<f32> {
    let n = v.len() as f32;
    if n == 0.0 { return vec![]; }
    let mean = v.iter().sum::<f32>() / n;
    let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
    let sd = var.sqrt() + 1e-9;
    v.iter().map(|x| (x - mean) / sd).collect()
}

fn zfuse(a: &[f32], b: &[f32], wa: f32, wb: f32) -> Vec<f32> {
    let za = zscore(a); let zb = zscore(b);
    za.iter().zip(&zb).map(|(x, y)| wa * x + wb * y).collect()
}

fn zadd(a: &[f32], b: &[f32], wb: f32) -> Vec<f32> {
    let zb = zscore(b);
    a.iter().zip(&zb).map(|(x, y)| x + wb * y).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sketch::sketch_text;
    use crate::table::Table;
    use std::path::Path;

    #[test]
    fn load_and_score_pack() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let pk = Pack::load(root.join("data/packs/banking77.pack.json").to_str().unwrap())
            .expect("load pack");
        assert_eq!(pk.len(), 77);
        assert_eq!(pk.head_dense_coef.len(), 77);
        let tbl = Table::load(&root.join("serve/assets")).expect("load table");
        let s = sketch_text(&tbl, "my card was lost and stolen yesterday");
        let scores = pk.score(&s, "head_fused");
        let best = scores.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        assert_eq!(pk.names[best], "lost_or_stolen_card", "scores={scores:?}");
        // binary codes encode the blended (desc+centroid) prototype: the
        // winning option's code should be much closer to its own centroid
        // code than to a different option's code.
        let code = crate::score::binary_code(&pk.centroid_dense[best]);
        let d0 = hamming(&code, &pk.centroid_codes[best]);
        let d1 = hamming(&code, &pk.centroid_codes[(best + 10) % pk.len()]);
        assert!(d0 < d1, "self hamming {d0} vs other {d1}");
    }

    #[test]
    fn load_and_score_multi_pack() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let pk = Pack::load(
            root.join("data/packs/td-agent_trace_observability.pack.json").to_str().unwrap(),
        )
        .expect("load td pack");
        assert!(pk.is_multi);
        let tbl = Table::load(&root.join("serve/assets")).expect("load table");
        let state: serde_json::Value = serde_json::json!({
            "agent": {"autonomy": "checkpointed", "model": "internal-agent-v1"},
            "constraints": ["Do not exceed a $50 spend on cloud resources"],
            "task": "Rotate the expired TLS certificate on the staging load balancer.",
            "trace_summary": {"constraint_violations": 0, "duration_s": 32.5,
                              "irreversible_actions": 0, "steps": 11, "tool_errors": 0}
        });
        let text = crate::server::flatten_state(&state);
        let s = sketch_text(&tbl, &text);
        let mq = pk.multi_q("outcome").expect("outcome head");
        let scores = pk.score_multi(&s, &state, mq);
        assert_eq!(scores.len(), mq.options.len());
        let best = mq.options[scores.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0].clone();
        assert_eq!(best, "success", "scores={scores:?} options={:?}", mq.options);
    }
}
