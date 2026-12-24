import io

import pytest
from PIL import Image

from pagecleave import pages
from pagecleave._stamps import strip_bates

pdfium = pytest.importorskip("pypdfium2")


def scan_with_layer(path, layer, picture=(612, 792)):
    """One page: a picture of this size (the full page is a scan) under a PDF text layer."""
    pdf = pdfium.PdfDocument.new()
    page = pdf.new_page(612, 792)
    if picture:
        buf = io.BytesIO()
        Image.new("L", (300, 400), 200).save(buf, "JPEG")
        buf.seek(0)
        img = pdfium.PdfImage.new(pdf)
        img.load_jpeg(buf)
        img.set_matrix(pdfium.PdfMatrix().scale(*picture))
        page.insert_obj(img)
    font = pdfium.raw.FPDFText_LoadStandardFont(pdf, b"Helvetica")
    for k, line in enumerate(layer):
        obj = pdfium.raw.FPDFPageObj_CreateTextObj(pdf, font, 9.0)
        raw = (line + "\0").encode("utf-16-le")
        pdfium.raw.FPDFText_SetText(obj, (pdfium.raw.FPDF_WCHAR * (len(raw) // 2)).from_buffer_copy(raw))
        pdfium.raw.FPDFPageObj_Transform(obj, 1, 0, 0, 1, 60, 700 - 12 * k)
        pdfium.raw.FPDFPage_InsertObject(page, obj)
    page.gen_content()
    pdf.save(path)


STAMP = ["CONFIDENTIAL SMITH_000123"]
CHAT = "Mom\nMar 4, 6:12 PM\nare you coming tonight\nno I have the kids\nwe talked about this already\n"


@pytest.fixture
def reads(monkeypatch):
    seen = []
    monkeypatch.setattr(pages, "ocr", lambda image, lang="eng", dpi=None: seen.append(1) or CHAT)
    return seen


def test_a_scan_with_only_a_stamp_in_its_text_layer_is_read(tmp_path, reads):
    scan_with_layer(tmp_path / "a.pdf", STAMP)
    assert pages.read_pdf(tmp_path / "a.pdf", renderer="pdfium")[0][1] == CHAT


@pytest.mark.parametrize("picture", [None, (150, 60)])
def test_a_page_that_is_no_scan_keeps_its_short_layer(tmp_path, reads, picture):
    scan_with_layer(tmp_path / "a.pdf", STAMP, picture)
    assert "SMITH_000123" in pages.read_pdf(tmp_path / "a.pdf", renderer="pdfium")[0][1] and not reads


def test_a_scan_with_a_real_text_layer_is_not_read_again(tmp_path, reads):
    scan_with_layer(tmp_path / "a.pdf", ["The tenant shall pay the rent on the first day of each month."] * 6)
    assert "tenant" in pages.read_pdf(tmp_path / "a.pdf", renderer="pdfium")[0][1] and not reads


def test_a_short_layer_in_another_script_stays():
    assert pages._maybe_stamp("CONFIDENTIAL SMITH_000123") and pages._maybe_stamp("Vertraulich, Müller 000123")
    assert not pages._maybe_stamp("- 4 - \ubd99\uc7842 \ud3ec\uc2a4\ud130 2026") and not pages._maybe_stamp("word " * 60)


def test_the_layer_stays_when_ocr_reads_little_or_is_missing(tmp_path, monkeypatch):
    scan_with_layer(tmp_path / "a.pdf", STAMP)
    monkeypatch.setattr(pages, "ocr", lambda *a, **k: "~ .")
    assert "SMITH_000123" in pages.read_pdf(tmp_path / "a.pdf", renderer="pdfium")[0][1]

    def missing(*a, **k):
        raise RuntimeError("tesseract is not installed")
    monkeypatch.setattr(pages, "ocr", missing)
    assert "SMITH_000123" in pages.read_pdf(tmp_path / "a.pdf", renderer="pdfium")[0][1]


def test_bates_numbers_and_the_words_with_them_go():
    texts = [f"page body {w}\nCONFIDENTIAL  SMITH_{i:06d}\n" for i, w in enumerate("abcdef", 98)]
    assert strip_bates(texts) == [f"page body {w}\n" for w in "abcdef"]
    texts = [f"DEF 00012{i}\nbody {i}" for i in range(345, 351)]
    assert strip_bates(texts) == [f"body {i}" for i in range(345, 351)]


def test_a_stamp_misread_on_one_page_still_counts():
    texts = [f"body {i}\nABC{i:07d}" for i in range(20, 30)]
    texts[4] = "body 24\nA8C00000Z4"
    assert strip_bates(texts)[3] == "body 23" and strip_bates(texts)[4] == texts[4]


@pytest.mark.parametrize("line", ["Page {0} of 9", "INV-1000{0}", "2024-01-0{0}", "Tel. 0201234{0}", "{0}"])
def test_other_numbers_stay(line):
    texts = [f"body\n{line.format(i)}" for i in range(1, 9)]
    assert strip_bates(texts) == texts


def test_a_number_that_does_not_run_through_the_stack_stays():
    texts = [f"CASE 00{n}\nbody" for n in (4711, 4711, 5200, 5200, 6001, 6002)]
    assert strip_bates(texts) == texts
