"""Train the PageCleave trees from labelled piles and export them to tiny.json, as the shipped model was trained
(scripts/stage4/fix2_train.py, candidate B, seed 17).

  python train/train.py piles.jsonl model.json --cut 0.48 --seed 17

piles.jsonl: one pile per line:
  {"texts": [...], "images": ["page1.png", ...], "starts": [1, 4, 9],
   "kind": "fit" | "one_page_heavy" | "augmented", "hard_negative_pages": [7, 12]}
starts and hard_negative_pages are 1-based page numbers. A hard-negative page is a page that does not start a
document but that a model trained without it called a start (see below); its join is weighted 3.

How the rows are made, per kind:
  fit              the training piles of every corpus, plus same-template runs and hard-negative documents. Each
                   pile gives two copies of its rows: one with its OCR text, one with every page's text blank (the
                   images stay), so the model also works when OCR finds nothing.
  one_page_heavy   short documents of one source pile back to back, and single documents with no boundary; in one
                   draw in three each page's text was already blanked at random when the pile was built. Two copies,
                   as for fit.
  augmented        piles damaged by a scanner profile (renderer, grey paper, uneven light, noise, specks, dark edge,
                   skew, JPEG) and then read through this package's own path (paper white point, Tesseract
                   <pack>+eng --dpi 150 --psm 3). One copy only: their text is already what OCR made of the damage.
Each copy gets all 401 features: the pile-context columns are computed on that copy's own rows.

Hard negatives: two out-of-fold models (trained on every fit, one_page_heavy and blank row except one fold of the
OpenPSS SHORT training piles) predicted that fold; non-start joins with probability 0.5 or more were kept (1,270
rows over both copies). Arabic (UN) and PoliTax pages are in no training pile.

The released model: 383,683 rows, 401 features, scikit-learn 1.8.0 HistGradientBoostingClassifier with the TREES
settings below and random_state 17, cut 0.48 chosen on the threshold role.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pagecleave._image import prepare  # noqa: E402
from pagecleave.features import FEATURE_NAMES, pile_features  # noqa: E402

TREES = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=63, l2_regularization=1.0, early_stopping=False)
HARD_NEGATIVE_WEIGHT = 3.0
BLANK_COPY = {"fit": True, "one_page_heavy": True, "augmented": False}


def rows(path):
    Xs, ys, ws = [], [], []
    for line in open(path, encoding="utf-8"):
        p = json.loads(line)
        n = len(p["texts"])
        if n < 2:
            continue
        g = [prepare(im) for im in p["images"]]
        starts = set(p["starts"])
        y = np.array([i + 1 in starts for i in range(1, n)], np.float32)
        w = np.ones(n - 1, np.float32)
        for page in p.get("hard_negative_pages", []):
            w[page - 2] = HARD_NEGATIVE_WEIGHT
        copies = [p["texts"]] + ([[""] * n] if BLANK_COPY[p["kind"]] else [])
        for texts in copies:
            Xs.append(pile_features(texts, g))
            ys.append(y)
            ws.append(w)
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
    from export_model import export
    ap = argparse.ArgumentParser()
    ap.add_argument("piles")
    ap.add_argument("out")
    ap.add_argument("--cut", type=float, default=0.48)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    X, y, w = rows(a.piles)
    clf = HistGradientBoostingClassifier(random_state=a.seed, **TREES).fit(X, y, sample_weight=w)
    m = export(clf, FEATURE_NAMES, a.cut)
    m.update({"format": "pagecleave-trees-2", "pile_adjustment": None})
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(m, f, separators=(",", ":"))
    print(f"{a.out}: {len(y)} rows, {int(y.sum())} starts, {int((w > 1).sum())} weighted, {m['n_trees']} trees")


if __name__ == "__main__":
    main()
