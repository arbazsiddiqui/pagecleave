"""Pages in: PDFs (rendered with pypdfium2) and page images. Text from the PDF text layer or Tesseract.

The training pages were rendered at 150 dpi in grayscale and read with Tesseract 5.3 (`-l <pack>+eng --dpi 150
--psm 3`), so that is what a PDF gets here.
"""
import io
import logging
import os
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageSequence

DPI = 150
MIN_TEXT_LAYER_CHARS = 20
THIN_TEXT_LAYER_CHARS = 200     # a scan with less than this may only carry a stamp (Bates number, court header)
SCAN_COVER = 0.3                # a picture over this share of the page makes it a scan; a logo or signature does not


def normalize_layer(text):
    """A PDF text layer in the training format (PyMuPDF's get_text): lines end in a plain newline, a hyphen that
    breaks a word at a line end stays a hyphen plus newline, and the page ends with a newline."""
    t = (text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\x02", "-\n")
    return t + "\n" if t and not t.endswith("\n") else t


def tesseract_lang(lang):
    """The training text was read with the document's language pack plus English (deu+eng, jpn+eng, ...)."""
    parts = [x for x in (lang or "eng").split("+") if x]
    return "+".join(parts + ([] if "eng" in parts else ["eng"]))


def ocr(image, lang="eng", dpi=None):
    """Tesseract as the training text was made: grayscale page with white paper, `-l <lang>+eng --psm 3`, default
    engine, and `--dpi 150` for a 150 dpi render."""
    import pytesseract
    config = "--psm 3" + (f" --dpi {int(dpi)}" if dpi else "")
    from ._image import paper_white
    return pytesseract.image_to_string(paper_white(image.convert("L")), lang=tesseract_lang(lang), config=config)


def _map(fn, items, jobs):
    if jobs <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(jobs) as ex:
        return list(ex.map(fn, items))


log = logging.getLogger("pagecleave")


def pdf_renderer(renderer="auto"):
    """"mupdf" or "pdfium". auto picks PyMuPDF when it is installed (pip install pagecleave[mupdf]; AGPL-3.0), else
    pypdfium2. The training pages were rendered and their text layers read with PyMuPDF; pypdfium2 draws slightly
    different pixels."""
    if renderer not in ("auto", "pdfium", "mupdf"):
        raise ValueError(f"renderer must be auto, pdfium or mupdf, not {renderer!r}")
    if renderer != "auto":
        return renderer
    try:
        import pymupdf  # noqa: F401
        return "mupdf"
    except ImportError:
        return "pdfium"


def _pages_mupdf(path, dpi, want_text):
    import pymupdf
    with pymupdf.open(path) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
            image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            text = page.get_text("text") if want_text else ""
            yield image, text, want_text and _maybe_stamp(text) and _is_scan(
                page.rect, [i["bbox"] for i in page.get_image_info()])


def _pages_pdfium(path, dpi, want_text):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(path)
    try:
        for i in range(len(pdf)):
            page = pdf[i]
            image = page.render(scale=dpi / 72, grayscale=True).to_pil().convert("L")
            text, stamp = "", False
            if want_text:
                tp = page.get_textpage()
                text = normalize_layer(tp.get_text_bounded())
                tp.close()
                stamp = _maybe_stamp(text) and _is_scan(page.get_mediabox(), [
                    _bounds(o) for o in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE])])
            page.close()
            yield image, text, stamp
    finally:
        pdf.close()


def _visible(text):
    return len("".join(text.split()))


def _maybe_stamp(text):
    """A layer this short may be only a stamp. In other scripts it is kept, as OCR in the wrong language would replace
    good text with noise."""
    return _visible(text) < THIN_TEXT_LAYER_CHARS and all(c < "\u0250" for c in text if c.isalpha())


def _is_scan(page, pictures):
    area = lambda box: abs((box[2] - box[0]) * (box[3] - box[1]))
    return sum(map(area, pictures)) >= SCAN_COVER * area(page)


def _bounds(obj):
    from ctypes import byref, c_float
    import pypdfium2.raw as raw
    box = [c_float() for _ in range(4)]
    return [v.value for v in box] if raw.FPDFPageObj_GetBounds(obj.raw, *map(byref, box)) else [0, 0, 0, 0]


def _read(page, lang, dpi):
    """A page's text by OCR. A scan with a thin text layer keeps the layer unless OCR reads far more: then the layer
    was only a stamp. Tesseract may be missing for such a page, as it has a layer to fall back on."""
    image, layer, _ = page
    if len(layer.strip()) < MIN_TEXT_LAYER_CHARS:
        return ocr(image, lang, dpi)
    try:
        text = ocr(image, lang, dpi)
    except Exception as e:
        log.info("pagecleave: kept a short text layer, OCR failed: %s", e)
        return layer
    return text if _visible(text) > 2 * _visible(layer) else layer


def read_pdf(path, lang="eng", ocr_mode="auto", jobs=1, dpi=DPI, renderer="auto"):
    """[(224 x 224 page square, text)] per page. ocr_mode: auto (text layer when a page has one, else Tesseract),
    always, never. A scan whose layer is very short is read too, as the layer may be only a stamp. renderer: auto,
    pdfium or mupdf (see pdf_renderer). Pages are handled a few at a time, so memory stays flat on long scans."""
    from ._image import prepare
    used = pdf_renderer(renderer)
    log.info("pagecleave: rendering PDF pages with %s", "PyMuPDF" if used == "mupdf" else "pypdfium2")
    gen = (_pages_mupdf if used == "mupdf" else _pages_pdfium)(path, dpi, ocr_mode != "always")
    out, step = [], max(1, jobs) * 2
    while True:
        batch = [list(x) for _, x in zip(range(step), gen)]
        if not batch:
            return out
        if ocr_mode != "never":
            todo = [b for b in batch if ocr_mode == "always" or len(b[1].strip()) < MIN_TEXT_LAYER_CHARS
                    or b[2]]
            for b, t in zip(todo, _map(lambda b: _read(b, lang, dpi), todo, jobs)):
                b[1] = t
        out += [(prepare(im), t) for im, t, _ in batch]


def load_images(items):
    """Page images from paths (multi-page TIFFs expand), bytes or PIL images -> [(PIL image, dpi or None)]."""
    out = []
    for it in items:
        if isinstance(it, Image.Image):
            out.append((it, (it.info.get("dpi") or (None,))[0]))
            continue
        f = Image.open(io.BytesIO(it) if isinstance(it, (bytes, bytearray)) else os.fspath(it))
        for frame in ImageSequence.Iterator(f):
            out.append((frame.copy(), (f.info.get("dpi") or (None,))[0]))
    return out


def read_images(items, lang="eng", ocr_mode="always", jobs=1):
    pages = load_images(items)
    if ocr_mode == "never":
        return [(im, "") for im, _ in pages]
    texts = _map(lambda p: ocr(p[0], lang, p[1]), pages, jobs)
    return [(im, t) for (im, _), t in zip(pages, texts)]


def write_pdfs(src_path, ranges, out_dir, stem=None):
    """One PDF per (first, last) 1-based page range. Returns the written paths."""
    import pypdfium2 as pdfium
    os.makedirs(out_dir, exist_ok=True)
    stem = stem or os.path.splitext(os.path.basename(src_path))[0]
    src = pdfium.PdfDocument(src_path)
    paths = []
    try:
        for j, (a, b) in enumerate(ranges, 1):
            dst = pdfium.PdfDocument.new()
            dst.import_pages(src, list(range(a - 1, b)))
            p = os.path.join(out_dir, f"{stem}_{j:03d}_p{a}-{b}.pdf")
            dst.save(p)
            dst.close()
            paths.append(p)
    finally:
        src.close()
    return paths
