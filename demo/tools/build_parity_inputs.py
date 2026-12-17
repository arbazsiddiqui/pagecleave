"""Parity inputs: every dev selection pile in the 15 languages (Chinese in both scripts) (never a sealed test file), with the page text and
the page image the training code reads (the 224 benchmark PNG, or the full-resolution degraded raster for Asian
pages as in training), plus blank-text copies of two piles per language (the model's no-OCR path).
Usage: python3 build_parity_inputs.py RASTER_DIR OUT.pkl
"""
import collections
import glob
import hashlib
import json
import pickle
import sys

import pyarrow.parquet as pq

P = "/Users/arbaz/aiResearch/pagecleave"
raster_dir, out = sys.argv[1:3]
idx = {json.loads(l)["key"]: json.loads(l) for l in open(f"{P}/dev4/index_dev.jsonl")}
piles = []


def add(corpus, lang, key, rows, images=None):
    rows.sort(key=lambda r: r["position"])
    piles.append({"key": key, "lang": lang, "corpus": corpus, "texts": [r["text"] or "" for r in rows],
                  "images": images or [r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"] for r in rows]})


rasters = {}
for f in sorted(glob.glob(f"{raster_dir}/raster_selection_*.parquet")):
    for r in pq.read_table(f, columns=["key", "raster_sha256", "png"]).to_pylist():
        assert hashlib.sha256(r["png"]).hexdigest() == r["raster_sha256"]
        rasters[r["key"]] = r["png"]
for corpus in ("asian", "dutch", "openpss_long", "openpss_short", "release", "tabme"):
    t = pq.read_table(f"{P}/dev4/{corpus}/selection.parquet", columns=["key", "position", "text", "image"]).to_pylist()
    by = collections.defaultdict(list)
    for r in t:
        by[r["key"].rsplit("|", 1)[0]].append(r)
    for k, rs in sorted(by.items()):
        s = idx[k]
        assert s["split"] == "selection"
        if corpus == "asian":
            rs.sort(key=lambda r: r["position"])
            add(corpus, s["lang"], k, rs, [rasters[r["key"]] for r in rs])
        else:
            add(corpus, s["lang"], k, rs)
eu = pq.read_table(f"{P}/eu_data/train.parquet", columns=["stream_id", "position", "text", "image", "split"]).to_pylist()
by = collections.defaultdict(list)
for r in eu:
    if r["split"] == "selection":
        by[r["stream_id"]].append(r)
for sid, rs in sorted(by.items()):
    add("eu", sid.split("_")[0], f"eu|selection|{sid}", rs)
seen = collections.Counter()
for p in list(piles):
    if seen[p["lang"]] < 2 and len(p["texts"]) >= 3:
        seen[p["lang"]] += 1
        piles.append({**p, "key": p["key"] + "|blank", "texts": [""] * len(p["texts"])})
pickle.dump(piles, open(out, "wb"))
c = collections.Counter(p["lang"] for p in piles)
print(len(piles), "piles", sum(len(p["texts"]) for p in piles), "pages", dict(sorted(c.items())))
