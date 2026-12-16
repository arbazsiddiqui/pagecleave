"""Export a fitted scikit-learn HistGradientBoostingClassifier (binary, numeric features) to tiny.json.

  python tools/export_model.py model.pkl pagecleave/model/tiny.json --cut 0.48

Needs scikit-learn (the version the pickle was saved with). The format is described in pagecleave/model/FORMAT.md.
"""
import argparse
import hashlib
import json
import math
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def export(clf, feature_names, cut, extra=None):
    if clf.n_trees_per_iteration_ != 1 or list(clf.classes_) != [0, 1]:
        raise ValueError("expected a binary classifier with classes [0, 1]")
    trees, depth = [], 0
    for it in clf._predictors:
        (p,) = it
        nd = p.nodes
        if nd["is_categorical"].any():
            raise ValueError("categorical splits are not supported")
        leaf = nd["is_leaf"].astype(bool)
        t = {"feature": [], "threshold": [], "missing_left": [], "left": [], "right": [], "value": []}
        for i in range(len(nd)):
            if leaf[i]:
                t["feature"].append(-1)
                t["threshold"].append(0.0)
                t["missing_left"].append(0)
                t["left"].append(-1)
                t["right"].append(-1)
                t["value"].append(float(nd["value"][i]))
            else:
                thr = float(nd["num_threshold"][i])
                if not math.isfinite(thr):
                    raise ValueError(f"non-finite threshold {thr}")
                t["feature"].append(int(nd["feature_idx"][i]))
                t["threshold"].append(thr)
                t["missing_left"].append(int(nd["missing_go_to_left"][i]))
                t["left"].append(int(nd["left"][i]))
                t["right"].append(int(nd["right"][i]))
                t["value"].append(0.0)
        depth = max(depth, int(nd["depth"].max()))
        trees.append(t)
    if len(feature_names) != clf.n_features_in_:
        raise ValueError(f"{len(feature_names)} names for {clf.n_features_in_} features")
    out = {"format": "pagecleave-trees-1", "model": "pagecleave-tiny", "objective": "binary_logistic",
           "n_features": int(clf.n_features_in_), "feature_names": list(feature_names),
           "baseline": float(np.asarray(clf._baseline_prediction).ravel()[0]), "decision_cut": float(cut),
           "n_trees": len(trees), "max_depth": depth}
    out.update(extra or {})
    out["trees"] = trees
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pickle")
    ap.add_argument("out")
    ap.add_argument("--cut", type=float, required=True)
    a = ap.parse_args()
    from pagecleave.features import FEATURE_NAMES
    raw = open(a.pickle, "rb").read()
    clf = pickle.loads(raw)
    m = export(clf, FEATURE_NAMES, a.cut, {"source_sha256": hashlib.sha256(raw).hexdigest()})
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(m, f, separators=(",", ":"))
    print(f"{a.out}: {m['n_trees']} trees, depth {m['max_depth']}, {os.path.getsize(a.out):,} bytes")


if __name__ == "__main__":
    main()
