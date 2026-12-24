"""PageCleave: split a scanned stack of pages into separate documents.

    import pagecleave
    docs = pagecleave.split("scan.pdf", lang="deu")
    docs = pagecleave.split_texts(["page one text", "page two text"])
"""
import os
from dataclasses import dataclass, field

__version__ = "1.0.3"
__all__ = ["Document", "split", "split_texts", "start_probabilities"]

_TREES = None


@dataclass
class Document:
    first_page: int                     # 1-based, inclusive
    last_page: int                      # 1-based, inclusive
    start_probability: float            # chance that first_page starts a new document (1.0 for page 1)
    page_probabilities: list = field(default_factory=list)  # start probability of every page in this document

    @property
    def pages(self):
        return list(range(self.first_page, self.last_page + 1))


def _trees():
    global _TREES
    if _TREES is None:
        from . import _hub
        from .model import Trees
        _TREES = Trees()
        _hub.count(__version__)
    return _TREES


def start_probabilities(texts, images=None):
    """Probability that each page starts a new document. texts: OCR text per page, in order. images: page images
    (PIL images, paths or bytes), or None for text only, which is much less accurate. Page 1 is always 1.0."""
    import warnings
    import numpy as np
    from ._image import prepare
    from ._stamps import strip_bates
    from .features import pile_features
    if images is not None and len(images) != len(texts):
        raise ValueError(f"{len(texts)} texts but {len(images)} images")
    if images is None and len(texts) > 1:
        warnings.warn("pagecleave: no page images given. The model was trained with them; text only finds far "
                      "fewer starts (dev F1 0.69 against 0.95). Pass images= for the full model.", stacklevel=3)
    grays = None if images is None else [prepare(im) for im in images]
    p = _trees().predict_proba(pile_features(strip_bates(list(texts)), grays))
    return [1.0] * min(1, len(texts)) + [float(x) for x in np.asarray(p)]


def documents(probs, cut=None):
    """Group pages into documents: a page starts one when its probability is at least cut (default 0.48)."""
    cut = _trees().cut if cut is None else cut
    starts = [i for i, p in enumerate(probs) if i == 0 or p >= cut]
    out = []
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else len(probs)
        out.append(Document(s + 1, e, probs[s], list(probs[s:e])))
    return out


def split_texts(texts, images=None, cut=None):
    """Split pages you already have OCR text for, one string per page. Pass the page images too: without them the
    model finds far fewer starts. Returns a list of Document."""
    return documents(start_probabilities(texts, images), cut)


def split(pdf_or_images, lang="eng", cut=None, ocr="auto", jobs=1, renderer="auto"):
    """Split a PDF (path) or a list of page images (paths, bytes or PIL images; multi-page TIFFs expand).

    lang: Tesseract language pack(s), e.g. "deu" or "jpn"; English is always added, as in training. ocr: "auto"
    uses a PDF's text layer where a page has one and Tesseract elsewhere; "always" or "never". jobs: Tesseract
    processes in parallel. renderer: auto (PyMuPDF when installed, else pypdfium2), pdfium or mupdf, for PDFs.
    Returns a list of Document.
    """
    from . import pages
    if isinstance(pdf_or_images, (str, os.PathLike)) and str(pdf_or_images).lower().endswith(".pdf"):
        got = pages.read_pdf(pdf_or_images, lang, ocr, jobs, renderer=renderer)
    else:
        items = [pdf_or_images] if isinstance(pdf_or_images, (str, os.PathLike, bytes)) else list(pdf_or_images)
        got = pages.read_images(items, lang, "never" if ocr == "never" else "always", jobs)
    return split_texts([t for _, t in got], [im for im, _ in got], cut)
