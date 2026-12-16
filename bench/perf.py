"""Speed of the installed package on one CPU core: OCR and features + model, per language.

  taskset -c 0 env OMP_THREAD_LIMIT=1 python bench/perf.py sample.parquet out.json [us-bills-pile.pdf]

sample.parquet: columns lang, source, png (150 dpi grayscale page rasters, consecutive pages of one pile per
language). Per language: Tesseract on every page (`--psm 3 --dpi 150`, the language pack plus English), then the
model on the whole pile (page squares, features, trees), timed REPEATS times; the median is reported.
"""
import io
import json
import os
import platform
import resource
import statistics
import sys
import time

REPEATS = 3
TESS = {"hi": "hin+eng", "id": "ind+eng", "ja": "jpn+eng", "ko": "kor+eng", "th": "tha+eng",
        "vi": "vie+eng", "zh-Hans": "chi_sim+eng", "zh-Hant": "chi_tra+eng", "de": "deu+eng", "fr": "fra+eng",
        "es": "spa+eng", "it": "ita+eng", "pt": "por+eng", "pl": "pol+eng", "nl": "nld+eng", "en": "eng"}


def main(sample, out, pdf=None):
    import pyarrow.parquet as pq
    import pytesseract
    from PIL import Image
    import pagecleave
    from pagecleave import _image, pages
    from pagecleave.features import pile_features
    rows = pq.read_table(sample).to_pylist()
    by = {}
    for r in rows:
        by.setdefault(r["lang"], []).append(Image.open(io.BytesIO(r["png"])).convert("L"))
    if pdf:
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(pdf)
        by["en"] = [doc[i].render(scale=150 / 72, grayscale=True).to_pil().convert("L") for i in range(20)]
    by = {k: v for k, v in by.items() if k in TESS}
    trees = pagecleave._trees()
    res = {}
    for lang, ims in by.items():
        t0 = time.perf_counter()
        texts = [pages.ocr(im, TESS[lang], 150) for im in ims]
        ocr_ms = 1000 * (time.perf_counter() - t0) / len(ims)
        stages = {"image": [], "features": [], "model": [], "total": []}
        for _ in range(REPEATS):
            a = time.perf_counter()
            g = [_image.prepare(im) for im in ims]
            b = time.perf_counter()
            x = pile_features(texts, g)
            c = time.perf_counter()
            trees.predict_proba(x)
            d = time.perf_counter()
            for k, v in (("image", b - a), ("features", c - b), ("model", d - c), ("total", d - a)):
                stages[k].append(1000 * v / len(ims))
        med = {k: round(statistics.median(v), 2) for k, v in stages.items()}
        res[lang] = {"pages": len(ims), "tesseract": TESS[lang], "ocr_ms_per_page": round(ocr_ms, 1),
                     "model_ms_per_page": med["total"], "model_pages_per_second": round(1000 / med["total"], 1),
                     "stages_ms_per_page": {k: med[k] for k in ("image", "features", "model")},
                     "end_to_end_pages_per_second": round(1000 / (ocr_ms + med["total"]), 2)}
        print(lang, json.dumps(res[lang]), flush=True)
    cpu = {}
    for line in open("/proc/cpuinfo"):
        if not line.strip():
            break
        k, _, v = line.partition(":")
        cpu[k.strip()] = v.strip()
    import numpy
    rec = {"what": "pagecleave on one pinned CPU core: Tesseract OCR and features + model per page, per language",
           "per_language": res,
           "peak_rss_mb": {"python": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                           "tesseract": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1)},
           "environment": {"cpu": cpu.get("model name"), "affinity": sorted(os.sched_getaffinity(0)),
                           "OMP_THREAD_LIMIT": os.environ.get("OMP_THREAD_LIMIT"),
                           "python": platform.python_version(), "numpy": numpy.__version__,
                           "pagecleave": pagecleave.__version__,
                           "tesseract": str(pytesseract.get_tesseract_version())}}
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
