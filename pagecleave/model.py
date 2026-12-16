"""Gradient-boosted trees from tiny.json, evaluated with numpy. Format: pagecleave/model/FORMAT.md."""
import json
import os

import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "tiny.json")


class Trees:
    def __init__(self, path=MODEL_PATH):
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        if m.get("format") not in ("pagecleave-trees-1", "pagecleave-trees-2"):
            raise ValueError(f"{path}: unknown format {m.get('format')!r}")
        if m.get("pile_adjustment"):
            raise ValueError(f"{path}: a pile adjustment is not supported by this reader")
        self.meta = m
        self.feature_names = m["feature_names"]
        self.baseline = float(m["baseline"])
        self.cut = float(m["decision_cut"])
        feat, thr, mleft, left, right, value, roots = [], [], [], [], [], [], []
        off = 0
        for t in m["trees"]:
            n = len(t["feature"])
            roots.append(off)
            leaf = np.asarray(t["left"]) < 0
            feat.append(np.where(leaf, 0, t["feature"]))
            thr.append(t["threshold"])
            mleft.append(t["missing_left"])
            left.append(np.where(leaf, np.arange(n), t["left"]) + off)
            right.append(np.where(leaf, np.arange(n), t["right"]) + off)
            value.append(t["value"])
            off += n
        self.feature = np.concatenate(feat).astype(np.intp)
        self.threshold = np.concatenate(thr).astype(np.float64)
        self.missing_left = np.concatenate(mleft).astype(bool)
        self.left = np.concatenate(left).astype(np.intp)
        self.right = np.concatenate(right).astype(np.intp)
        self.value = np.concatenate(value).astype(np.float64)
        self.roots = np.asarray(roots, np.intp)
        self.depth = int(m["max_depth"])

    def raw(self, X):
        """Raw scores (log-odds) for rows of X, shape (n, n_features)."""
        X = np.asarray(X, np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f"expected (n, {len(self.feature_names)}) features, got {X.shape}")
        n = len(X)
        if n == 0:
            return np.zeros(0)
        rows = np.arange(n)[:, None]
        node = np.broadcast_to(self.roots, (n, len(self.roots))).copy()
        for _ in range(self.depth):
            x = X[rows, self.feature[node]]
            go_left = np.where(np.isnan(x), self.missing_left[node], x <= self.threshold[node])
            node = np.where(go_left, self.left[node], self.right[node])
        leaves = self.value[node]
        out = np.full(n, self.baseline)
        for t in range(leaves.shape[1]):
            out += leaves[:, t]
        return out

    def predict_proba(self, X):
        """Probability that each join starts a new document."""
        return 1.0 / (1.0 + np.exp(-self.raw(X)))
