//! Ettin-32M joint pair scorer via ONNX Runtime (optional tier).
//! Pair format matches training: encode(state_text, option_text) ->
//! mean-pooled backbone -> scalar logit. Truncation 256 like training.

#[cfg(feature = "ettin")]
use ort::environment::Environment;
#[cfg(feature = "ettin")]
use ort::session::{builder::GraphOptimizationLevel, Session};
#[cfg(feature = "ettin")]
use ort::value::Tensor;
#[cfg(feature = "ettin")]
use std::sync::Mutex;
#[cfg(feature = "ettin")]
use tokenizers::Tokenizer;

pub struct EttinScorer {
    #[cfg(feature = "ettin")]
    _env: Option<Environment>,
    #[cfg(feature = "ettin")]
    sessions: Vec<Mutex<Session>>,
    #[cfg(feature = "ettin")]
    tokenizer: Option<Tokenizer>,
    #[cfg(feature = "ettin")]
    max_len: usize,
    sidecar: Option<String>,
}

/// Equal-weight z-log-prob ensemble of per-model probability vectors.
fn ensemble_probs(all_probs: Vec<Vec<f64>>) -> Vec<f64> {
    if all_probs.len() == 1 {
        return all_probs.into_iter().next().unwrap();
    }
    let n = all_probs[0].len();
    let z = |v: &[f64]| -> Vec<f64> {
        let l: Vec<f64> = v.iter().map(|p| p.max(1e-9).ln()).collect();
        let mean = l.iter().sum::<f64>() / n as f64;
        let var = l.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
        let sd = var.sqrt() + 1e-9;
        l.iter().map(|x| (x - mean) / sd).collect()
    };
    let mut fused = vec![0.0f64; n];
    for p in &all_probs {
        let zp = z(p);
        for i in 0..n {
            fused[i] += zp[i] / all_probs.len() as f64;
        }
    }
    let mx = fused.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = fused.iter().map(|v| (v - mx).exp()).collect();
    let sum: f64 = ex.iter().sum();
    ex.iter().map(|e| e / sum).collect()
}

impl EttinScorer {
    pub fn load(onnx_path: &str, tokenizer_path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_many(&[onnx_path.to_string()], tokenizer_path, None)
    }

    pub fn load_many(onnx_paths: &[String], tokenizer_path: &str, sidecar: Option<String>) -> Result<Self, Box<dyn std::error::Error>> {
        #[cfg(not(feature = "ettin"))]
        {
            let _ = tokenizer_path;
            if !onnx_paths.is_empty() {
                return Err("this binary was built without the Ettin ONNX tier; rebuild with --features ettin (or ettin-cuda), or use ETTIN_SIDECAR".into());
            }
            return Ok(EttinScorer { sidecar });
        }
        #[cfg(feature = "ettin")]
        {
            if onnx_paths.is_empty() {
                // Sidecar-only mode: no ONNX sessions, no tokenizer needed.
                return Ok(EttinScorer {
                    _env: None,
                    sessions: Vec::new(),
                    tokenizer: None,
                    max_len: 256,
                    sidecar,
                });
            }
            let env = ort::init().with_name("trisketch").build()?;
            let mut sessions = Vec::new();
            for onnx_path in onnx_paths {
                let mut builder = Session::builder(&env)?
                    .with_optimization_level(GraphOptimizationLevel::Level3)?;
                #[cfg(feature = "ettin-cuda")]
                if std::env::var("ETTIN_PROVIDER").map(|v| v == "cuda").unwrap_or(false) {
                    builder = builder.with_execution_providers([ort::ep::CUDA::default().build()])?;
                }
                sessions.push(Mutex::new(builder.commit_from_file(onnx_path)?));
            }
            let mut tokenizer = Tokenizer::from_file(tokenizer_path)
                .map_err(|e| format!("tokenizer load: {e}"))?;
            // match HF training truncation (longest-first pair truncation)
            let _ = tokenizer.with_truncation(Some(tokenizers::TruncationParams {
                max_length: 256,
                strategy: tokenizers::TruncationStrategy::LongestFirst,
                stride: 0,
                ..Default::default()
            }));
            Ok(EttinScorer {
                _env: Some(env),
                sessions,
                tokenizer: Some(tokenizer),
                max_len: 256,
                sidecar,
            })
        }
    }

    #[cfg(feature = "ettin")]
/// Score (state_text, option_text) pairs. Returns logits in order.
    pub fn score_pairs(&self, pairs: &[(String, String)]) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        if pairs.is_empty() {
            return Ok(vec![]);
        }
        let mut seqs: Vec<Vec<i64>> = Vec::with_capacity(pairs.len());
        for (a, b) in pairs {
            let enc = self
                .tokenizer
                .as_ref()
                .expect("tokenizer loaded with ONNX sessions")
                .encode((a.as_str(), b.as_str()), true)
                .map_err(|e| format!("tokenize: {e}"))?;
            let mut ids: Vec<i64> = enc.get_ids().iter().map(|i| *i as i64).collect();
            ids.truncate(self.max_len);
            seqs.push(ids);
        }
        let maxlen = seqs.iter().map(|s| s.len()).max().unwrap_or(0).max(1);
        let batch = seqs.len();
        let mut input_ids = vec![0i64; batch * maxlen];
        let mut attn = vec![0i64; batch * maxlen];
        for (i, s) in seqs.iter().enumerate() {
            for (j, v) in s.iter().enumerate() {
                input_ids[i * maxlen + j] = *v;
                attn[i * maxlen + j] = 1;
            }
        }
        let t_ids = Tensor::<i64>::from_array(([batch, maxlen], input_ids))?;
        let t_attn = Tensor::<i64>::from_array(([batch, maxlen], attn))?;
        self.run_session(0, (t_ids, t_attn))
    }

    #[cfg(feature = "ettin")]
    fn run_session(&self, idx: usize, inputs: (Tensor<i64>, Tensor<i64>)) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        if self.sessions.is_empty() {
            return Err("no ONNX sessions loaded (sidecar mode)".into());
        }
        let (t_ids, t_attn) = inputs;
        let mut guard = self.sessions[idx].lock().unwrap();
        let outputs = guard.run(ort::inputs![t_ids, t_attn])?;
        let logits: Vec<f32> = outputs["logits"]
            .try_extract_array::<f32>()?
            .iter()
            .copied()
            .collect();
        Ok(logits)
    }

    /// Flat pair logits per loaded model, in model order. One call =
    /// one tokenisation (ONNX) / one HTTP round-trip (sidecar) per model
    /// for ALL pairs — request-level batching across questions.
    fn flat_logits(&self, pairs: &[(String, String)]) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
        if let Some(base) = &self.sidecar {
            let hostport = base.trim_start_matches("http://").trim_end_matches('/');
            let req_body = serde_json::json!({"pairs": pairs}).to_string();
            let mut stream = std::net::TcpStream::connect(hostport)?;
            use std::io::{Read, Write};
            write!(
                stream,
                "POST /pairs HTTP/1.0\r\nHost: {hostport}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{req_body}",
                req_body.len()
            )?;
            let mut resp = String::new();
            stream.read_to_string(&mut resp)?;
            let body = resp.split("\r\n\r\n").nth(1).ok_or("bad sidecar response")?;
            let v: serde_json::Value = serde_json::from_str(body)?;
            let mut out = Vec::new();
            for key in ["logits_td", "logits_multi"] {
                if let Some(arr) = v.get(key).and_then(|a| a.as_array()) {
                    out.push(arr.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect::<Vec<f32>>());
                }
            }
            if out.is_empty() {
                let out2: Vec<f32> = vec![];
                return Err(format!("sidecar returned no logits: {}", out2.len()).into());
            }
            return Ok(out);
        }
        #[cfg(not(feature = "ettin"))]
        {
            return Err("Ettin ONNX tier not compiled in; rebuild with --features ettin or use ETTIN_SIDECAR".into());
        }
        #[cfg(feature = "ettin")]
        {
            let mut out = Vec::new();
            for si in 0..self.sessions.len() {
                out.push(self.score_pairs_idx(si, pairs)?);
            }
            Ok(out)
        }
    }

    /// Probabilities per question group, ensembling all loaded models by
    /// equal-weight z-log-prob averaging. All groups' pairs are batched
    /// into one flat run per model (request-level batching).
    pub fn score_groups_probs(&self, groups: &[Vec<(String, String)>]) -> Result<Vec<Vec<f64>>, Box<dyn std::error::Error>> {
        let mut flat: Vec<(String, String)> = Vec::new();
        let mut sizes: Vec<usize> = Vec::new();
        for g in groups {
            sizes.push(g.len());
            flat.extend(g.iter().cloned());
        }
        if flat.is_empty() {
            return Ok(groups.iter().map(|_| vec![]).collect());
        }
        let per_model = self.flat_logits(&flat)?;
        let mut result: Vec<Vec<f64>> = Vec::with_capacity(groups.len());
        let mut off = 0usize;
        for &sz in &sizes {
            let mut group_probs: Vec<Vec<f64>> = Vec::new();
            for logits in &per_model {
                let slice = &logits[off..off + sz];
                let mx = slice.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f64> = slice.iter().map(|l| ((*l - mx) as f64).exp()).collect();
                let sum: f64 = ex.iter().sum();
                group_probs.push(ex.iter().map(|e| e / sum.max(1e-12)).collect());
            }
            result.push(ensemble_probs(group_probs));
            off += sz;
        }
        Ok(result)
    }

    pub fn score_question_probs(&self, pairs: &[(String, String)]) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
        if pairs.is_empty() {
            return Ok(vec![]);
        }
        let mut r = self.score_groups_probs(&[pairs.to_vec()])?;
        Ok(r.remove(0))
    }

    #[cfg(feature = "ettin")]
    fn score_pairs_idx(&self, idx: usize, pairs: &[(String, String)]) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        if pairs.is_empty() {
            return Ok(vec![]);
        }
        let mut seqs: Vec<Vec<i64>> = Vec::with_capacity(pairs.len());
        for (a, b) in pairs {
            let enc = self.tokenizer.as_ref().expect("tokenizer loaded with ONNX sessions").encode((a.as_str(), b.as_str()), true)
                .map_err(|e| format!("tokenize: {e}"))?;
            let mut ids: Vec<i64> = enc.get_ids().iter().map(|i| *i as i64).collect();
            ids.truncate(self.max_len);
            seqs.push(ids);
        }
        let maxlen = seqs.iter().map(|s| s.len()).max().unwrap_or(0).max(1);
        let batch = seqs.len();
        let mut input_ids = vec![0i64; batch * maxlen];
        let mut attn = vec![0i64; batch * maxlen];
        for (i, s) in seqs.iter().enumerate() {
            for (j, v) in s.iter().enumerate() {
                input_ids[i * maxlen + j] = *v;
                attn[i * maxlen + j] = 1;
            }
        }
        let t_ids = Tensor::<i64>::from_array(([batch, maxlen], input_ids))?;
        let t_attn = Tensor::<i64>::from_array(([batch, maxlen], attn))?;
        self.run_session(idx, (t_ids, t_attn))
    }
}

#[cfg(all(test, feature = "ettin"))]
mod tests {
    use super::*;

    #[test]
    fn ettin_scores_pairs() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let onnx = root.join("models/ettin32.onnx");
        if !onnx.exists() {
            eprintln!("skip: models/ettin32.onnx not present");
            return;
        }
        let scorer = EttinScorer::load(
            onnx.to_str().unwrap(),
            root.join("serve/assets/ettin_tokenizer.json").to_str().unwrap(),
        )
        .expect("load ettin");
        let pairs = vec![(
            "What action? ticket charged twice refund please".to_string(),
            "billing: invoices and refunds".to_string(),
        )];
        let logits = scorer.score_pairs(&pairs).expect("score");
        assert_eq!(logits.len(), 1);
        // value verified against PyTorch export (train/export_ettin_onnx.py):
        // current TD checkpoint logit = -5.096 for this pair. If a
        // different checkpoint is exported to models/ettin32.onnx, update.
        assert!((logits[0] + 5.096).abs() < 0.05, "logit={:?}", logits[0]);
    }
}
