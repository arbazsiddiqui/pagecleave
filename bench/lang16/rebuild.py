"""Rebuild the three sets of the 15-language result that PageCleave-Bench does not host (zh-Hans, Dutch, English).

  python rebuild.py zh-Hans  --links links/zh-Hans.jsonl  --out zh-Hans.parquet   # gov.cn PDFs, Tesseract chi_sim+eng
  python rebuild.py politax  --links links/politax.jsonl  --out politax.parquet   # PoliTax-Split PDFs, Tesseract eng
  python rebuild.py tabme    --links links/tabme.jsonl    --out tabme.parquet     # TABME++ test shards
  python rebuild.py openpss  --links links/openpss.jsonl  --out openpss.parquet   # OpenPSS mirror, kept Dutch streams

Each links file has one line per page: where the page comes from, how it was rendered, and our label. The output has
the same columns as the PageCleave-Bench configs. Every page's pixels are checked against `image_pixels_sha256`; the script
prints how many match. OCR text can differ slightly with another Tesseract build, so text is reported, not enforced.

Needs: pip install pymupdf pillow numpy datasets huggingface_hub, and Tesseract with the language packs used
(eng, chi_sim). Checked identical, pixels and text: zh-Hans on Debian 12 with Tesseract 5.3.0, PyMuPDF 1.26.6 and
Pillow 12.0.0; PoliTax on macOS with Tesseract 5.5.3 (Homebrew), PyMuPDF 2.2 and Pillow 12.2.
PoliTax text needs Tesseract 5.5.3: on Debian's 5.3.0 all 419 test images matched but only 64 texts did.
On the test links: zh-Hans 489 of 490 pages identical in pixels and text (Debian); TABME++ 2,708 of 2,708 (macOS).
"""
import argparse
import collections
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import time
import urllib.request

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pages  # noqa: E402
pages_mod = pages

UA = "pagecleave-lang16-rebuild/1.0"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch(url, min_interval=1.0, _last=[0.0]):
    """Polite GET: at most one request per second."""
    wait = _last[0] + min_interval - time.time()
    if wait > 0:
        time.sleep(wait)
    _last[0] = time.time()
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:
            log(f"retry {attempt + 1} {url}: {e}")
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"could not fetch {url}")


def pixels_sha(png_bytes):
    with Image.open(io.BytesIO(png_bytes)) as im:
        return hashlib.sha256(np.asarray(im.convert("L"), np.uint8).tobytes()).hexdigest()


def load_links(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def row(link, text, model_png):
    return {"stream_id": link["stream_id"], "page_index": link["page_index"], "language": link["language"],
            "source": link["source"], "track": link["track"], "is_first_page": link["is_first_page"], "text": text,
            "image": model_png, "license": link["license"], "attribution": link["attribution"]}


def render_gray(page, dpi):
    import pymupdf
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


def zh_hans(links, cache):
    """gov.cn attachments: 150 dpi render, the pile's noise profile with one random stream per document, Tesseract on
    the full degraded page, then the 224 px model input."""
    import pymupdf
    by_doc = collections.defaultdict(list)
    for l in links:
        by_doc[l["doc_url"]].append(l)
    out = []
    for n, (url, ls) in enumerate(sorted(by_doc.items()), 1):
        path = os.path.join(cache, ls[0]["doc_sha256"] + ".pdf")
        if not os.path.exists(path):
            data = fetch(url)
            if hashlib.sha256(data).hexdigest() != ls[0]["doc_sha256"]:
                log(f"SKIP {url}: the file changed since we fetched it (sha256 differs)")
                continue
            open(path, "wb").write(data)
        want = {l["doc_page"]: l for l in ls}
        rng = random.Random(ls[0]["doc_seed"])
        with pymupdf.open(path) as doc:
            for i, page in enumerate(doc, 1):
                img = render_gray(page, 150)
                if ls[0]["noise"]:
                    img = pages.scan_noise(img, ls[0]["noise"], rng)
                if i in want:
                    raster = pages.png(img)
                    out.append(row(want[i], pages.tesseract(raster, "chi_sim+eng", 150), pages.model_input(raster)))
        log(f"zh-Hans document {n}/{len(by_doc)}, {len(out)} pages so far")
    return out


def politax(links, cache):
    """PoliTax-Split PDFs from Hugging Face: 100 dpi render, the stream's noise profile with one random stream per
    12-page chunk, text from the PDF text layer or (under 20 characters) Tesseract on a clean 200 dpi render."""
    import pymupdf
    from huggingface_hub import hf_hub_download
    by_doc = collections.defaultdict(list)
    for l in links:
        by_doc[l["hf_path"]].append(l)
    out = []
    for n, (hf_path, ls) in enumerate(sorted(by_doc.items()), 1):
        path = hf_hub_download("Extend-AI/PoliTax-Split", hf_path, repo_type="dataset", cache_dir=cache)
        chunks = collections.defaultdict(list)
        for l in ls:
            chunks[(l["chunk_start"], l["chunk_seed"])].append(l)
        with pymupdf.open(path) as doc:
            for (start, seed), cl in sorted(chunks.items()):
                rng = random.Random(seed)
                for l in sorted(cl, key=lambda x: x["doc_page"]):
                    page = doc[l["doc_page"] - 1]
                    img = render_gray(page, 100)
                    if l["noise"]:
                        img = pages.scan_noise(img, l["noise"], rng)
                    text = page.get_text("text")
                    if len(text.strip()) < 20:
                        pix = page.get_pixmap(dpi=200, colorspace=pymupdf.csGRAY)
                        text = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "3"], input=pix.tobytes("png"),
                                              capture_output=True, check=True,
                                              env={**os.environ, "OMP_THREAD_LIMIT": "1"}).stdout.decode("utf-8", "replace")
                    out.append(row(l, text, pages.model_input(pages.to_benchmark_png(img))))
        log(f"PoliTax file {n}/{len(by_doc)}, {len(out)} pages so far")
    return out


def tabme(links, cache):
    """TABME++ test pages from Hugging Face, with the Microsoft OCR text TABME++ ships."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    need = {(l["doc_id"], l["pg_id"]) for l in links}
    got = {}
    for shard in ("data/test-00000-of-00002.parquet", "data/test-00001-of-00002.parquet"):
        path = hf_hub_download("bevaya/TABMEpp", shard, repo_type="dataset", cache_dir=cache)
        pf = pq.ParquetFile(path)
        for rg in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(rg, columns=["doc_id", "pg_id", "img", "ocr"])
            for d, p, img, ocr in zip(*(t.column(c).to_pylist() for c in ("doc_id", "pg_id", "img", "ocr"))):
                if (d, p) in need and (d, p) not in got:
                    lines = (json.loads(ocr).get("lines_data") or []) if ocr else []
                    text = "\n".join(x["Word"] for x in lines if x.get("Word"))
                    gray = Image.open(io.BytesIO(img)).convert("L")
                    got[(d, p)] = (text, pages.model_input(pages.to_benchmark_png(gray)))
        log(f"TABME++ {shard}: {len(got)} of {len(need)} pages found")
    return [row(l, *got[(l["doc_id"], l["pg_id"])]) for l in links if (l["doc_id"], l["pg_id"]) in got]


def openpss(links, cache):
    """The kept OpenPSS SHORT and LONG test streams from the Hugging Face mirror, with the mirror's text and labels.
    Positions are ranked from 0, since a few LONG streams start above position 1 in the mirror."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    keep = {(l["config"], l["stream_id"]): l for l in links}
    out = []
    for cfg in ("SHORT", "LONG"):
        path = hf_hub_download("nutrientdocs/openpss-mirror", f"{cfg}/test-00000-of-00001.parquet",
                               repo_type="dataset", cache_dir=cache)
        pf = pq.ParquetFile(path)
        pages = collections.defaultdict(list)
        for rg in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(rg, columns=["stream_id", "position", "image", "text", "label"])
            for sid, pos, img, text, y in zip(*(t.column(c).to_pylist() for c in ("stream_id", "position", "image",
                                                                                     "text", "label"))):
                if (cfg, sid) in keep:
                    pages[sid].append((pos, img["bytes"], text or "", int(y)))
        for sid, ps in pages.items():
            for i, (_, img, text, y) in enumerate(sorted(ps, key=lambda p: p[0])):
                out.append({"stream_id": sid, "page_index": i, "language": "nl", "source": "openpss",
                            "track": "real_scan", "is_first_page": bool(y), "text": text,
                            "image": pages_mod.model_input(img), "license": "other (OpenPSS mirror terms)",
                            "attribution": "OpenPSS (van Heusden, Kamps and Marx, TPDL 2024), nutrientdocs/openpss-mirror"})
        log(f"OpenPSS {cfg}: {len(pages)} streams, {len(out)} pages so far")
    got = {(r["stream_id"]) for r in out}
    for l in links:
        n = sum(1 for r in out if r["stream_id"] == l["stream_id"])
        if n != l["pages"]:
            log(f"MISMATCH {l['config']} {l['stream_id']}: {n} pages, expected {l['pages']}")
    log(f"OpenPSS: {len(got)} of {len(links)} streams")
    return out


def expected_pages(name, links):
    """The (stream_id, page_index) pairs a complete rebuild of this set must contain."""
    if name == "openpss":
        return {(l["stream_id"], i) for l in links for i in range(l["pages"])}
    return {(l["stream_id"], l["page_index"]) for l in links}


def completeness(name, links, keys):
    """Missing and unexpected pages of a rebuild, given the (stream_id, page_index) keys it holds."""
    want = expected_pages(name, links)
    got = collections.Counter(keys)
    return {"set": name, "expected_pages": len(want), "pages": sum(got.values()),
            "missing": sorted(want - set(got)), "unexpected": sorted(set(got) - want),
            "duplicated": sorted(k for k, n in got.items() if n > 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["zh-Hans", "politax", "tabme", "openpss"])
    ap.add_argument("--links", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="rebuild_cache")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="write the output even when pages are missing (score.py will refuse it unless told to)")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    links = load_links(a.links)
    rows = {"zh-Hans": zh_hans, "politax": politax, "tabme": tabme, "openpss": openpss}[a.set](links, a.cache)
    rep = completeness(a.set, links, [(r["stream_id"], r["page_index"]) for r in rows])
    bad = rep["missing"] or rep["unexpected"] or rep["duplicated"]
    if a.set != "openpss":
        check = {(l["stream_id"], l["page_index"]): l for l in links}
        rep["image_mismatch"] = sum(pixels_sha(r["image"]) != check[(r["stream_id"], r["page_index"])]["image_pixels_sha256"]
                                    for r in rows if (r["stream_id"], r["page_index"]) in check)
        rep["text_mismatch"] = sum(hashlib.sha256(r["text"].encode()).hexdigest() !=
                                   check[(r["stream_id"], r["page_index"])]["text_sha256"]
                                   for r in rows if (r["stream_id"], r["page_index"]) in check)
    log(f"{a.set}: {rep['pages']} of {rep['expected_pages']} pages; missing {len(rep['missing'])}, unexpected "
        f"{len(rep['unexpected'])}, duplicated {len(rep['duplicated'])}"
        + (f"; images differing {rep['image_mismatch']}, OCR text differing {rep['text_mismatch']}"
           if "image_mismatch" in rep else ""))
    if bad:
        for k in (rep["missing"] + rep["unexpected"] + rep["duplicated"])[:20]:
            log(f"  incomplete: {k[0]} page {k[1]}")
        if not a.allow_incomplete:
            log("INCOMPLETE: nothing written. Fix the cause, or pass --allow-incomplete to write it anyway.")
            sys.exit(1)
        log("INCOMPLETE, written because --allow-incomplete was passed")
    pages.write_parquet(rows, a.out)
    json.dump({**rep, "complete": not bad, "missing": rep["missing"][:1000]}, open(a.out + ".report.json", "w"), indent=1)
    log(f"wrote {a.out} and {a.out}.report.json")


if __name__ == "__main__":
    main()
