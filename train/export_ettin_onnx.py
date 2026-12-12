"""Export fine-tuned Ettin-32M pair scorer to ONNX + verify vs torch (CPU)."""
import os, sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
CKPT = os.environ.get("CKPT", str(ROOT / "models/ettin32-td-best.pt"))
OUT = os.environ.get("OUT", str(ROOT / "models/ettin32.onnx"))

tok = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-32m")
bb = AutoModel.from_pretrained("jhu-clsp/ettin-encoder-32m")
head = torch.nn.Linear(bb.config.hidden_size, 1)
ck = torch.load(CKPT, map_location="cpu")
bb.load_state_dict(ck["backbone"]); head.load_state_dict(ck["head"])
bb.eval(); head.eval()

class Wrapper(torch.nn.Module):
    def __init__(self, bb, head):
        super().__init__(); self.bb = bb; self.head = head
    def forward(self, input_ids, attention_mask):
        h = self.bb(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(pooled).squeeze(-1)

w = Wrapper(bb, head).eval()
# pair encoding like training: tok(text_a, text_b)
enc = tok(["What action? ticket charged twice refund please"],
          ["billing: invoices and refunds"], truncation=True, max_length=256, padding=True, return_tensors="pt")
print("enc keys", list(enc.keys()))
with torch.no_grad():
    ref = w(enc["input_ids"], enc["attention_mask"]).numpy()
print("torch logit", ref)

torch.onnx.export(
    w, (enc["input_ids"], enc["attention_mask"]), OUT,
    input_names=["input_ids", "attention_mask"],
    output_names=["logits"],
    dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
    opset_version=17, dynamo=False,
)
print("exported", OUT)

import onnxruntime as ort
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
feeds = {"input_ids": enc["input_ids"].numpy().astype(np.int64),
         "attention_mask": enc["attention_mask"].numpy().astype(np.int64)}
got = sess.run(None, feeds)[0]
print("onnx logit", got, "max delta", float(np.abs(got - ref).max()))
# batch+seq dynamic check
enc2 = tok(["q1 state one", "q2 state two longer text here"], ["opt a", "opt b"],
           truncation=True, max_length=256, padding=True, return_tensors="pt")
got2 = sess.run(None, {"input_ids": enc2["input_ids"].numpy().astype(np.int64),
                       "attention_mask": enc2["attention_mask"].numpy().astype(np.int64)})[0]
print("dynamic batch ok", got2)
