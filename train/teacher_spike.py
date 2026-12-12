"""Teacher spike: can a locally-run small open teacher generate usable
synthetic decision data on this machine (CPU torch wheel in venv)?
Generates 6 fictional-schema examples with Qwen2.5-0.5B-Instruct (CPU),
times it, prints raw output for manual audit. Audit result recorded in
results/phase1server/teacher_spike.json (see README interpretation there).
"""
import json, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(6)
MID = "Qwen/Qwen2.5-0.5B-Instruct"
t0 = time.time()
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
print(f"loaded {MID} in {time.time()-t0:.0f}s params={sum(p.numel() for p in model.parameters())/1e6:.0f}M")

PROMPT = """Create synthetic training examples for a text classifier. Topic: bicycle-share operations.
Output ONLY JSON lines, each: {"state": "...", "question": "What action is needed?",
"options": {"lock_bike": "...", "repair_bike": "...", "rebalance_station": "...", "report_theft": "..."},
"answer": "<one option key>"}
Make 6 diverse examples. Each state 1-3 sentences, realistic customer/operator messages."""

msgs = [{"role": "user", "content": PROMPT}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
ids = tok(text, return_tensors="pt")
t0 = time.time()
out = model.generate(**ids, max_new_tokens=220, do_sample=True, temperature=0.7, top_p=0.9)
dt = time.time() - t0
gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
ntok = int(out.shape[1] - ids["input_ids"].shape[1])
print(f"generated {ntok} tokens in {dt:.1f}s ({ntok/dt:.1f} tok/s)")
print("---RAW---")
print(gen)
print("---END---")
lines = [l for l in gen.split("\n") if l.strip().startswith("{")]
valid = 0
for l in lines:
    try:
        json.loads(l); valid += 1
    except Exception:
        pass
res = {"model": MID, "tokens": ntok, "seconds": dt, "tok_per_s": ntok / dt,
       "json_lines": len(lines), "parseable": valid}
Path("/tmp/opencode/teacher_spike_out.txt").write_text(gen)
print(json.dumps(res, indent=2))
(make := Path("results/phase1server/teacher_spike.json")).write_text(json.dumps(res, indent=2))
