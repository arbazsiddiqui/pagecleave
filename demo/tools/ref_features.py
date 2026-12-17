"""Python reference for the parity test: features and probabilities of PageCleave Tiny v2 for given piles,
computed with the training code itself (scripts/stage4/feats.py, tplfeats.py, fastdecode.py, evidence/*) and the
pickled model. hand() and gbm_x() are frozen.py's functions; they are copied so torch is not needed, and the copy is
checked against frozen.py's source text on every run.

With a second model (fix round 2, 401 columns) the rows are extended with scripts/stage4/fix2_feats.extend and
scored with it too. With PACKAGE_DIR, the package's paper white point (pagecleave/_image.paper_white) is also run
on synthetic grey pages for the browser's port of it.

Input: a pickle list of piles {key, lang, corpus, texts: [str], images: [bytes]}.
Output: a pickle {env, piles: [{key, lang, corpus, n, gray_sha256: [hex], X: float32 bytes, prob: float64 bytes,
        X2, prob2}], paper: [{w, h, gray, out_sha256}]} in the same order.
Usage: python3 ref_features.py PAGECLEAVE_ROOT MODEL.bin IN.pkl OUT.pkl [FIX2_MODEL.bin PACKAGE_DIR]
"""
import ast
import hashlib
import inspect
import os
import pickle
import sys

import numpy as np

ROOT, MODEL, INP, OUT = sys.argv[1:5]
MODEL2, PKG = (sys.argv[5:7] + [None, None])[:2]
os.environ.setdefault("ML_CUES", "1")
sys.path[:0] = [f"{ROOT}/scripts/stage4", f"{ROOT}/scripts"]
import fastdecode  # noqa: E402
import feats  # noqa: E402
import probe  # noqa: E402
import tplfeats  # noqa: E402
import fix2_feats  # noqa: E402


def hand(texts, g224, cues=True):
    recs = [feats.page_record(tx) for tx in texts]
    stats = np.stack([r[0] for r in recs])
    if not cues:
        stats = np.delete(stats, feats.CUE_COLS, axis=1)
    ocrq = np.stack([r[2] for r in recs])
    pair = np.stack([probe.delta((None, recs[j][1]), (None, recs[j + 1][1])) +
                     feats.pair_counter_feats(recs[j][3], recs[j + 1][3]) for j in range(len(recs) - 1)])
    ink = np.stack([feats.ink_profile(x) for x in g224])
    return stats, ocrq, pair, ink


def gbm_x(stats, ocrq, pair, ink):
    m = len(pair)
    r = np.arange(m)
    a, b = r, r + 1
    prev_ov = np.where((r > 0)[:, None], pair[np.maximum(r - 1, 0), :12], -1)
    next_ov = np.where((r < m - 1)[:, None], pair[np.minimum(r + 1, m - 1), :12], -1)
    return np.concatenate([stats[a], stats[b], ocrq[a], ocrq[b], pair, prev_ov, next_ov, ink[a], ink[b]],
                          1).astype(np.float32)


src = open(f"{ROOT}/scripts/stage4/frozen.py").read()
tree = {n.name: ast.dump(n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
for fn in (hand, gbm_x):
    if ast.dump(ast.parse(inspect.getsource(fn)).body[0]) != tree[fn.__name__]:
        raise SystemExit(f"{fn.__name__} differs from frozen.py")
assert feats.N_STATS == 102, "ML_CUES must be 1"
data = open(MODEL, "rb").read()
model = pickle.loads(data)
model2 = pickle.loads(open(MODEL2, "rb").read()) if MODEL2 else None
piles = pickle.load(open(INP, "rb"))
out = []
for i, p in enumerate(piles):
    texts = [t or "" for t in p["texts"]]
    g = [fastdecode.decode_square(b, 224) for b in p["images"]]
    X = np.concatenate([gbm_x(*hand(texts, g)), tplfeats.template_features(texts, g)], 1)
    prob = model.predict_proba(X)[:, 1]
    rec = {k: p[k] for k in ("key", "lang", "corpus")} | {
        "n": len(texts), "gray_sha256": [hashlib.sha256(x.tobytes()).hexdigest() for x in g],
        "X": X.astype(np.float32).tobytes(), "prob": prob.astype(np.float64).tobytes()}
    if model2 is not None:
        X2 = fix2_feats.extend(X, texts)
        rec["X2"] = X2.astype(np.float32).tobytes()
        rec["prob2"] = model2.predict_proba(X2)[:, 1].astype(np.float64).tobytes()
    out.append(rec)
    if i % 25 == 0:
        print(f"ref {i + 1}/{len(piles)} {p['key']}", flush=True)
import platform
import sklearn
env = {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__,
       "model_sha256": hashlib.sha256(data).hexdigest(), "machine": platform.machine()}
try:
    env["cpu"] = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
except OSError:
    env["cpu"] = platform.processor()
try:
    from threadpoolctl import threadpool_info
    env["blas"] = [{k: d.get(k) for k in ("internal_api", "version", "architecture")} for d in threadpool_info()]
except Exception as e:
    env["blas"] = str(e)
paper = []
if PKG:
    sys.path.insert(0, PKG)
    from PIL import Image
    from pagecleave._image import paper_white
    rng = np.random.default_rng(20261216)
    for k in range(60):
        w, h = int(rng.integers(60, 400)), int(rng.integers(60, 400))
        level = int(rng.integers(130, 256))
        a = np.full((h, w), level, np.float64) + rng.normal(0, rng.uniform(0, 12), (h, w))
        a[rng.random((h, w)) < rng.uniform(0.02, 0.3)] = rng.uniform(0, 120)
        gray = np.clip(np.rint(a), 0, 255).astype(np.uint8)
        o = np.asarray(paper_white(Image.fromarray(gray, "L")), np.uint8)
        paper.append({"w": w, "h": h, "gray": gray.tobytes(), "out_sha256": hashlib.sha256(o.tobytes()).hexdigest(),
                      "changed": bool((o != gray).any())})
pickle.dump({"env": env, "piles": out, "paper": paper}, open(OUT, "wb"))
print("REF_DONE", len(out), env, flush=True)
