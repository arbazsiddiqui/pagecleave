"""Parity inputs and Python references as JSON lines for the Node runner (images and arrays base64).
Usage: python3 pkl2jsonl.py IN.pkl REF.pkl OUT.jsonl"""
import base64
import json
import pickle
import sys

inp, ref, out = sys.argv[1:4]
piles = pickle.load(open(inp, "rb"))
r = pickle.load(open(ref, "rb"))
b64 = lambda b: base64.b64encode(b).decode()
with open(out, "w") as f:
    f.write(json.dumps({"env": r["env"]}) + "\n")
    for q in r.get("paper", []):
        f.write(json.dumps({"paper": {"w": q["w"], "h": q["h"], "gray": b64(q["gray"]), "out_sha256": q["out_sha256"],
                                      "changed": q["changed"]}}) + "\n")
    for p, q in zip(piles, r["piles"]):
        assert p["key"] == q["key"]
        f.write(json.dumps({"key": p["key"], "lang": p["lang"], "corpus": p["corpus"], "texts": p["texts"],
                            "images": [b64(x) for x in p["images"]], "gray_sha256": q["gray_sha256"],
                            "X": b64(q["X"]), "prob": b64(q["prob"]),
                            **({"X2": b64(q["X2"]), "prob2": b64(q["prob2"])} if "X2" in q else {})}) + "\n")
