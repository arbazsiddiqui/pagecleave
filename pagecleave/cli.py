"""pagecleave split scan.pdf --out docs/ --lang deu       one PDF per document
pagecleave split scan.pdf --json                         print the documents as JSON"""
import argparse
import json
import os
import sys
import time


def split_cmd(a):
    import pagecleave
    from . import pages
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    import logging
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("%(message)s"))
    logging.getLogger("pagecleave").addHandler(h)
    logging.getLogger("pagecleave").setLevel(logging.INFO)
    if not a.out and not a.json:
        sys.exit("pagecleave split: give --out DIR, --json, or both")
    t0 = time.perf_counter()
    is_pdf = a.input[0].lower().endswith(".pdf") and len(a.input) == 1
    if is_pdf:
        got = pages.read_pdf(a.input[0], a.lang, a.ocr, a.jobs, renderer=a.renderer)
    else:
        got = pages.read_images(a.input, a.lang, "never" if a.ocr == "never" else "always", a.jobs)
    t1 = time.perf_counter()
    docs = pagecleave.split_texts([t for _, t in got], [im for im, _ in got], a.cut)
    t2 = time.perf_counter()
    files = []
    if a.out:
        if is_pdf:
            files = pages.write_pdfs(a.input[0], [(d.first_page, d.last_page) for d in docs], a.out)
        else:
            os.makedirs(a.out, exist_ok=True)
            stem = os.path.splitext(os.path.basename(a.input[0]))[0]
            for j, d in enumerate(docs, 1):
                ims = [got[p - 1][0].convert("RGB") for p in d.pages]
                p = os.path.join(a.out, f"{stem}_{j:03d}_p{d.first_page}-{d.last_page}.pdf")
                ims[0].save(p, save_all=True, append_images=ims[1:], resolution=150.0)
                files.append(p)
    if a.json:
        print(json.dumps({"input": a.input if len(a.input) > 1 else a.input[0], "pages": len(got),
                          "documents": [{"first_page": d.first_page, "last_page": d.last_page,
                                         "start_probability": round(d.start_probability, 6),
                                         **({"file": files[i]} if files else {})} for i, d in enumerate(docs)],
                          "page_start_probabilities": [round(p, 6) for d in docs for p in d.page_probabilities],
                          "seconds": {"read_and_ocr": round(t1 - t0, 3), "model": round(t2 - t1, 3)}}, indent=1))
    else:
        print(f"{len(got)} pages -> {len(docs)} documents in {a.out} "
              f"(read and OCR {t1 - t0:.1f} s, model {t2 - t1:.2f} s)", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pagecleave", description="Split a scanned stack of pages into documents.")
    ap.add_argument("--version", action="version", version=f"pagecleave {__import__('pagecleave').__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split", help="split a PDF (or page images) into one PDF per document")
    s.add_argument("input", nargs="+", help="a PDF, or page images in order (multi-page TIFF works)")
    s.add_argument("--out", help="write one PDF per document into this folder")
    s.add_argument("--json", action="store_true", help="print the documents and page probabilities as JSON")
    s.add_argument("--lang", default="eng",
                   help="Tesseract language pack(s), e.g. deu or jpn; English is always added (default eng)")
    s.add_argument("--ocr", choices=("auto", "always", "never"), default="auto",
                   help="auto: PDF text layer where a page has one, Tesseract elsewhere (default)")
    s.add_argument("--renderer", choices=("auto", "pdfium", "mupdf"), default="auto",
                   help="PDF renderer: auto uses PyMuPDF when installed (AGPL-3.0), else pypdfium2 (default auto)")
    s.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="Tesseract processes in parallel")
    s.add_argument("--cut", type=float, default=None, help="start probability cut (default 0.48)")
    a = ap.parse_args(argv)
    if a.cmd == "split":
        split_cmd(a)


if __name__ == "__main__":
    main()
