"""Shared Python pack scorer (mirrors serve/sketch/src/pack.rs modes)."""
import base64
import numpy as np


def _z(S):
    return (S - S.mean(axis=1, keepdims=True)) / (S.std(axis=1, keepdims=True) + 1e-9)


class PackScorer:
    def __init__(self, pack: dict):
        self.pack = pack
        self.K = len(pack["options"])
        self.dim = len(pack["options"][0]["dense_desc"])
        self.Ddesc = np.array([o["dense_desc"] for o in pack["options"]], dtype=np.float32)
        cent = np.stack([
            np.frombuffer(base64.b64decode(o["dense_centroid_int8_b64"]), dtype=np.int8).astype(np.float32) * o["dense_centroid_scale"]
            for o in pack["options"]])
        self.centroid = cent / (np.linalg.norm(cent, axis=1, keepdims=True) + 1e-12)
        self.desc_sparse_maps = [dict((b, v) for b, v in o["sparse_desc"]) for o in pack["options"]]
        coef_q = np.frombuffer(base64.b64decode(pack["heads"]["dense_coef_int8_b64"]), dtype=np.int8).reshape(self.K, self.dim)
        self.coef = coef_q.astype(np.float32) * np.array(pack["heads"]["dense_coef_scales"], dtype=np.float32)[:, None]
        self.d_intercept = np.array(pack["heads"]["dense_intercept"], dtype=np.float64)
        self.sparse_head_maps = [dict(p) for p in pack["heads"]["sparse_top"]]
        self.s_intercept = np.array(pack["heads"]["sparse_intercept"], dtype=np.float64)
        full = pack["heads"].get("sparse_full")
        if full:
            q = np.frombuffer(base64.b64decode(full["coef_int8_b64"]), dtype=np.int8).reshape(self.K, full["dim"])
            self.sparse_full_coef = q.astype(np.float32) * np.array(full["scales"], dtype=np.float32)[:, None]
        else:
            self.sparse_full_coef = None
        ex = pack.get("exemplars", [])
        if ex:
            self.ex_dense = np.stack([
                np.frombuffer(base64.b64decode(e["dense_int8_b64"]), dtype=np.int8).astype(np.float32) * e["dense_scale"]
                for e in ex])
            self.ex_dense = self.ex_dense / (np.linalg.norm(self.ex_dense, axis=1, keepdims=True) + 1e-12)
            self.ex_opt = np.array([e["option"] for e in ex])
        else:
            self.ex_dense = np.zeros((0, self.dim), dtype=np.float32)
            self.ex_opt = np.zeros(0, dtype=int)

    def score(self, E, sparse_list, mode):
        """E: (n,dim) normalised dense sketches; sparse_list: list of dicts."""
        if mode == "desc_dense":
            return E @ self.Ddesc.T
        if mode == "centroid_dense":
            return E @ self.centroid.T
        if mode == "desc_sparse":
            return np.array([[sum(v * m.get(b, 0.0) for b, v in s.items()) for m in self.desc_sparse_maps]
                             for s in sparse_list])
        if mode == "desc_fused":
            return 0.6 * _z(self.score(E, sparse_list, "desc_dense")) + 0.4 * _z(self.score(E, sparse_list, "desc_sparse"))
        if mode == "centroid_fused":
            return 0.6 * _z(self.score(E, sparse_list, "centroid_dense")) + 0.4 * _z(self.score(E, sparse_list, "desc_sparse"))
        if mode == "head_dense":
            return E @ self.coef.T.astype(np.float64) + self.d_intercept
        if mode == "head_sparse":
            if self.sparse_full_coef is not None:
                # sparse matrix multiply via per-doc bucket lists
                S = np.zeros((len(sparse_list), self.K), dtype=np.float64)
                for i, s in enumerate(sparse_list):
                    cols = np.fromiter(s.keys(), dtype=int, count=len(s))
                    vals = np.fromiter(s.values(), dtype=np.float64, count=len(s))
                    S[i] = self.sparse_full_coef[:, cols].astype(np.float64) @ vals
                return S + self.s_intercept
            S = np.array([[sum(v * m.get(b, 0.0) for b, v in s.items()) for m in self.sparse_head_maps]
                          for s in sparse_list])
            return S + self.s_intercept
        if mode == "head_fused":
            return 0.5 * _z(self.score(E, sparse_list, "head_dense")) + 0.5 * _z(self.score(E, sparse_list, "head_sparse"))
        if mode == "exemplar_vote":
            if len(self.ex_dense) == 0:
                return np.zeros((len(E), self.K))
            sim = E @ self.ex_dense.T
            vote = np.zeros((len(E), self.K))
            top_idx = np.argpartition(-sim, 10, axis=1)[:, :10]
            for i in range(len(E)):
                for j in top_idx[i]:
                    vote[i, self.ex_opt[j]] += max(float(sim[i, j]), 0.0)
            return vote
        if mode.startswith("head_fused_ex"):
            delta = float(mode.replace("head_fused_ex", ""))
            return _z(self.score(E, sparse_list, "head_fused")) + delta * _z(self.score(E, sparse_list, "exemplar_vote"))
        raise ValueError(mode)
