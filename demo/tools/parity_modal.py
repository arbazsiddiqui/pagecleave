"""Python reference features and probabilities for the browser parity test, on Modal CPU (profile mediafootnote).

Same interpreter and pins as the training image in scripts/stage4/tfix_run.py (Python 3.12, numpy 2.3.5,
scikit-learn 1.8.0, Pillow 12.0.0); runs tools/ref_features.py with the training feature code.
  MODAL_PROFILE=mediafootnote modal run release/demo/tools/parity_modal.py --inp parity_in.pkl --out parity_ref.pkl
The input pickle goes to the volume pagecleave-demo-parity first (modal volume put).
"""
import modal

P = "/Users/arbaz/aiResearch/pagecleave"
S4 = f"{P}/scripts/stage4"
img = (modal.Image.debian_slim(python_version="3.12")
       .pip_install("scikit-learn==1.8.0", "numpy==2.3.5", "pillow==12.0.0", "pyarrow==22.0.0", "threadpoolctl")
       .add_local_file(f"{S4}/feats.py", f"{P}/scripts/stage4/feats.py")
       .add_local_file(f"{S4}/tplfeats.py", f"{P}/scripts/stage4/tplfeats.py")
       .add_local_file(f"{S4}/fastdecode.py", f"{P}/scripts/stage4/fastdecode.py")
       .add_local_file(f"{S4}/frozen.py", f"{P}/scripts/stage4/frozen.py")
       .add_local_file(f"{S4}/fix2_feats.py", f"{P}/scripts/stage4/fix2_feats.py")
       .add_local_file(f"{P}/release/model/tiny_fix2_s17.bin", "/model/tiny_fix2_s17.bin")
       .add_local_dir(f"{P}/release/repo/pagecleave", "/pkg/pagecleave", ignore=["__pycache__/**"])
       .add_local_dir(f"{P}/evidence", f"{P}/evidence", ignore=["licenses/**", "nutrient_v1/**", "__pycache__/**"])
       .add_local_file(f"{P}/release/model/tiny_s17.bin", "/model/tiny_s17.bin")
       .add_local_file(f"{P}/release/demo/tools/ref_features.py", "/ref_features.py"))
vol = modal.Volume.from_name("pagecleave-demo-parity", create_if_missing=True)
app = modal.App("pagecleave-demo-parity")


@app.function(image=img, volumes={"/data": vol}, cpu=2.0, memory=8192, timeout=3600)
def ref(inp: str, out: str):
    import subprocess
    r = subprocess.run(["python3", "-u", "/ref_features.py", P, "/model/tiny_s17.bin", f"/data/{inp}", f"/data/{out}",
                        "/model/tiny_fix2_s17.bin", "/pkg"])
    vol.commit()
    return r.returncode


pkg_img = (modal.Image.debian_slim(python_version="3.12")
           .apt_install("tesseract-ocr", "tesseract-ocr-eng", "tesseract-ocr-deu", "tesseract-ocr-fra")
           .pip_install("numpy==2.3.5", "pillow==12.0.0", "pypdfium2", "pytesseract")
           .add_local_dir(f"{P}/release/repo/pagecleave", "/pkg/pagecleave", ignore=["__pycache__/**"])
           .add_local_dir(f"{P}/release/demo/samples", "/samples"))


@app.function(image=pkg_img, cpu=2.0, memory=4096, timeout=1800)
def samples():
    """The Python package's answer for each bundled sample: pages, text, the 224 square and the start
    probabilities, read the way the package reads a PDF (pypdfium2 at 150 dpi, text layer, Tesseract below 20
    characters)."""
    import hashlib
    import json
    import subprocess
    import sys
    sys.path.insert(0, "/pkg")
    import numpy as np
    import pagecleave
    from pagecleave import pages
    from pagecleave._image import prepare
    out = {"tesseract": subprocess.run(["tesseract", "--version"], capture_output=True, text=True).stdout.split("\n")[0]}
    for s in json.load(open("/samples/samples.json")):
        got = pages.read_pdf(f"/samples/{s['file']}", lang=s["lang"])
        texts = [t for _, t in got]
        grays = [prepare(im) for im, _ in got]
        probs = pagecleave.start_probabilities(texts, [im for im, _ in got])
        docs = pagecleave.documents(probs)
        out[s["file"]] = {"texts": texts, "grays": [g.tobytes().hex() for g in grays],
                          "gray_sha256": [hashlib.sha256(g.tobytes()).hexdigest() for g in grays],
                          "probs": probs, "starts": [d.first_page for d in docs]}
        print(s["file"], "package starts", out[s["file"]]["starts"], "truth", s["starts"], flush=True)
    return out


pkg2_img = (modal.Image.debian_slim(python_version="3.12")
            .apt_install("tesseract-ocr", "tesseract-ocr-eng", "tesseract-ocr-deu", "tesseract-ocr-fra",
                         "tesseract-ocr-nld")
            .pip_install("numpy==2.3.5", "pillow==12.0.0", "scikit-learn==1.8.0", "pyarrow==22.0.0", "pymupdf==2.2",
                         "pypdfium2", "pytesseract")
            .add_local_file(f"{S4}/feats.py", f"{P}/scripts/stage4/feats.py")
            .add_local_file(f"{S4}/tplfeats.py", f"{P}/scripts/stage4/tplfeats.py")
            .add_local_file(f"{S4}/fix2_feats.py", f"{P}/scripts/stage4/fix2_feats.py")
            .add_local_dir(f"{P}/evidence", f"{P}/evidence", ignore=["licenses/**", "nutrient_v1/**", "__pycache__/**"])
            .add_local_file(f"{P}/release/model/tiny_fix2_s17.bin", "/model/tiny_fix2_s17.bin")
            .add_local_dir(f"{P}/release/repo/pagecleave", "/pkg/pagecleave", ignore=["__pycache__/**"])
            .add_local_dir(f"{P}/release/demo/samples", "/samples"))


@app.function(image=pkg2_img, cpu=2.0, memory=4096, timeout=1800)
def samples2():
    """Each sample read the way the package (1.0.0) reads a PDF, with PyMuPDF and with pypdfium2: 150 dpi grey
    render, text layer (normalized) or Tesseract <lang>+eng after the paper white point, then prepare(). Scored with
    the training code (feats, tplfeats, fix2_feats.extend) and the shipped model pickle (candidate B, seed 17)."""
    import hashlib
    import json
    import os
    import pickle
    import subprocess
    import sys
    os.environ.setdefault("ML_CUES", "1")
    sys.path[:0] = ["/pkg", f"{P}/scripts/stage4", f"{P}/evidence"]
    import numpy as np
    import feats
    import fix2_feats
    import probe
    import tplfeats
    from pagecleave import pages
    model = pickle.loads(open("/model/tiny_fix2_s17.bin", "rb").read())

    def rows(texts, g):
        recs = [feats.page_record(t) for t in texts]
        stats = np.stack([r[0] for r in recs]); ocrq = np.stack([r[2] for r in recs])
        pair = np.stack([probe.delta((None, recs[j][1]), (None, recs[j + 1][1])) +
                         feats.pair_counter_feats(recs[j][3], recs[j + 1][3]) for j in range(len(recs) - 1)])
        ink = np.stack([feats.ink_profile(x) for x in g])
        m = len(pair); r = np.arange(m)
        prev_ov = np.where((r > 0)[:, None], pair[np.maximum(r - 1, 0), :12], -1)
        next_ov = np.where((r < m - 1)[:, None], pair[np.minimum(r + 1, m - 1), :12], -1)
        X = np.concatenate([stats[r], stats[r + 1], ocrq[r], ocrq[r + 1], pair, prev_ov, next_ov, ink[r], ink[r + 1]],
                           1).astype(np.float32)
        return fix2_feats.extend(np.concatenate([X, tplfeats.template_features(texts, g)], 1), texts)

    out = {"tesseract": subprocess.run(["tesseract", "--version"], capture_output=True, text=True).stdout.split("\n")[0]}
    for s in json.load(open("/samples/samples.json")):
        for engine in ("mupdf", "pdfium"):
            got = pages.read_pdf(f"/samples/{s['file']}", lang=s["lang"], renderer=engine)
            texts = [t or "" for _, t in got]
            grays = [g for g, _ in got]
            probs = [1.0] + model.predict_proba(rows(texts, grays))[:, 1].tolist()
            starts = [i + 1 for i, p in enumerate(probs) if i == 0 or p >= 0.48]
            out[f"{s['file']}|{engine}"] = {"texts": texts, "grays": [g.tobytes().hex() for g in grays],
                                            "probs": probs, "starts": starts}
            print(s["file"], engine, "starts", starts, "truth", s["starts"], flush=True)
    return out


@app.local_entrypoint()
def main(inp: str = "", out: str = "", step: str = "ref", save: str = ""):
    if step == "samples2":
        import json
        json.dump(samples2.remote(), open(save, "w"))
        print("SAMPLES_DONE", save)
        return
    if step == "samples":
        import json
        r = samples.remote()
        json.dump(r, open(save, "w"))
        print("SAMPLES_DONE", save)
    else:
        print("EXIT", ref.remote(inp, out))
