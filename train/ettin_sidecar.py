"""GPU Ettin sidecar: caches both Ettin-32M checkpoints (TD + multi),
serves pair logits over HTTP for the Rust server (ETTIN_SIDECAR).

POST /pairs {"pairs": [["state_text","option_text"], ...]}
  -> {"logits_td": [...], "logits_multi": [...]}
GET  /healthz -> {"status":"ok","models":[...]}
Run: .venv-gpu/bin/python train/ettin_sidecar.py [port]
"""
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DEV = "cuda" if torch.cuda.is_available() else "cpu"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8790

tok = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-32m")
MODELS = {}
for tag, path in [("td", ROOT / "models/ettin32-td-best.pt"),
                  ("multi", ROOT / "models/ettin32-multi-best.pt")]:
    bb = AutoModel.from_pretrained("jhu-clsp/ettin-encoder-32m").to(DEV).eval()
    head = torch.nn.Linear(bb.config.hidden_size, 1).to(DEV)
    ck = torch.load(path, map_location=DEV)
    bb.load_state_dict(ck["backbone"]); head.load_state_dict(ck["head"])
    MODELS[tag] = (bb, head)
    print(f"loaded {tag} from {path}", flush=True)

LOCK = torch.nn.Lock() if hasattr(torch.nn, "Lock") else None
import threading
LOCK = threading.Lock()

def logits_for(tag, pairs, bs=64):
    bb, head = MODELS[tag]
    outs = []
    with torch.no_grad():
        for s in range(0, len(pairs), bs):
            batch = pairs[s:s+bs]
            enc = tok([p[0] for p in batch], [p[1] for p in batch], truncation=True,
                      max_length=256, padding=True, return_tensors="pt")
            enc = {k: v.to(DEV) for k, v in enc.items()}
            h = bb(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
            outs.append(head(pooled).squeeze(-1).cpu().numpy().tolist())
    return [x for chunk in outs for x in chunk]

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path == "/healthz":
            self._send(200, {"status": "ok", "models": list(MODELS.keys()), "device": DEV})
        else:
            self._send(404, {"error": "not found"})
    def do_POST(self):
        if self.path != "/pairs":
            self._send(404, {"error": "not found"}); return
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        pairs = [(str(a), str(b)) for a, b in req.get("pairs", [])]
        with LOCK:
            out = {f"logits_{tag}": logits_for(tag, pairs) for tag in MODELS}
        self._send(200, out)

if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"ettin sidecar on http://127.0.0.1:{PORT} device={DEV}", flush=True)
    srv.serve_forever()
