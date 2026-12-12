"""Typed-decisions (Laya benchmark mirror) data + features.

LocalLLaMA/typed-decisions `all` split: train 1200 states, test 400 states,
4 workflows x 5 questions. Gold = teacher distribution; primary label =
argmax of gold probabilities (Metatext methodology), gold.label also kept.
"""
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/typed_decisions"


def flatten(v) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return "\n".join(flatten(x) for x in v)
    if isinstance(v, dict):
        return "\n".join(f"{k}: {flatten(val)}" for k, val in v.items())
    if v is None:
        return ""
    return str(v)


def load_td(split):
    t = pq.read_table(DATA / "all" / f"{split}-00000-of-00001.parquet")
    rows = t.to_pylist()
    for r in rows:
        r["state_obj"] = json.loads(r["state"]) if isinstance(r["state"], str) else r["state"]
        r["questions_obj"] = json.loads(r["questions"])
        r["gold_obj"] = json.loads(r["gold"])
        r["flat"] = flatten(r["state_obj"])
    return rows


def collect_numeric_paths(objs):
    """paths (tuple) -> kind ('num'|'bool') present in any object."""
    paths = {}
    def walk(o, prefix):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, prefix + (k,))
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, prefix + (f"[{i}]",))
        elif isinstance(o, bool):
            paths[prefix] = "bool"
        elif isinstance(o, (int, float)):
            paths[prefix] = "num"
    for o in objs:
        walk(o, ())
    return paths


def numeric_matrix(objs, paths):
    keys = sorted(paths.keys())
    def grab(o, path):
        cur = o
        for p in path:
            if p.startswith("["):
                i = int(p[1:-1])
                if not isinstance(cur, list) or i >= len(cur):
                    return None
                cur = cur[i]
            else:
                if not isinstance(cur, dict) or p not in cur:
                    return None
                cur = cur[p]
        return cur
    M = np.full((len(objs), len(keys)), np.nan, dtype=np.float64)
    for j, p in enumerate(keys):
        for i, o in enumerate(objs):
            v = grab(o, p)
            if isinstance(v, bool):
                M[i, j] = 1.0 if v else 0.0
            elif isinstance(v, (int, float)):
                M[i, j] = float(v)
    return M, keys
