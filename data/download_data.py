"""Download public datasets used by this repo (not committed to git).

- Banking77 (CC-BY-4.0)      -> data/banking77_{train,test}.jsonl + labels
- typed-decisions mirror     -> data/typed_decisions/all/*.parquet
                                (LocalLLaMA/typed-decisions, Laya suite mirror)
- CLINC150 full              -> data/clinc_data_full.json (+ /tmp/opencode copy
                                for scripts that read the legacy path)

Requires: huggingface_hub, pyarrow (pip install huggingface_hub pyarrow).
20newsgroups is fetched by sklearn on demand (cached in ~/scikit_learn_data).
"""
import json, re, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

# Banking77
for split in ("train", "test"):
    p = hf_hub_download("banking77", f"data/{split}-00000-of-00001.parquet",
                        repo_type="dataset", local_dir=str(ROOT / "data/banking77"))
    t = pq.read_table(p)
    out = ROOT / f"data/banking77_{split}.jsonl"
    with open(out, "w") as f:
        for row in t.to_pylist():
            f.write(json.dumps(row) + "\n")
    print(split, t.num_rows, "->", out)
readme = Path(hf_hub_download("banking77", "README.md", repo_type="dataset",
                              local_dir=str(ROOT / "data/banking77"))).read_text()
names = {int(m.group(1)): m.group(2).strip() for m in re.finditer(r"'(\d+)':\s*(.+)", readme)}
labels = [names[i] for i in sorted(names)]
(ROOT / "data/banking77_labels.txt").write_text("\n".join(labels) + "\n")
print("labels", len(labels))

# typed-decisions (all split: train 1200 states, test 400)
for split in ("train", "test"):
    p = hf_hub_download("LocalLLaMA/typed-decisions", f"all/{split}-00000-of-00001.parquet",
                        repo_type="dataset", local_dir=str(ROOT / "data/typed_decisions"))
    print(split, pq.read_table(p).num_rows, "->", p)

# CLINC150
import urllib.request
url = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
dest = ROOT / "data/clinc_data_full.json"
urllib.request.urlretrieve(url, dest)
print("clinc ->", dest)
legacy = Path("/tmp/opencode/clinc_data_full.json")
try:
    legacy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(dest, legacy)
    print("also copied to", legacy)
except Exception as e:
    print("legacy copy skipped:", e)
print("done")
