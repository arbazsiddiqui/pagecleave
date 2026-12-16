import errno
import os
import shutil

import pypdfium2 as pdfium
import pytest

from pagecleave import paperless

HERE = os.path.dirname(os.path.abspath(__file__))
PILE = os.path.join(HERE, "..", "examples", "us-bills-pile.pdf")


def _pages(p):
    d = pdfium.PdfDocument(p)
    n = len(d)
    d.close()
    return n


def _env(tmp_path, name="scan.pdf"):
    consume, work = tmp_path / "consume", tmp_path / "work"
    consume.mkdir()
    work.mkdir()
    shutil.copy(PILE, work / name)
    return consume, {"DOCUMENT_SOURCE_PATH": str(consume / name), "DOCUMENT_WORKING_PATH": str(work / name),
                     "PAGECLEAVE_CONSUME_DIR": str(consume)}


def test_splits_into_working_copy_and_consume_parts(tmp_path):
    consume, env = _env(tmp_path)
    msg = paperless.run(env)
    assert msg.startswith("split into 6 documents"), msg
    assert _pages(env["DOCUMENT_WORKING_PATH"]) == 3
    parts = sorted(os.listdir(consume))
    assert parts == [f"scan.pagecleave-part{j:02d}.pdf" for j in range(2, 7)]
    assert [_pages(consume / p) for p in parts] == [5, 18, 4, 14, 4]


def test_parts_are_left_alone(tmp_path):
    consume, env = _env(tmp_path, "scan.pagecleave-part02.pdf")
    assert "already a PageCleave part" in paperless.run(env)
    assert _pages(env["DOCUMENT_WORKING_PATH"]) == 48 and os.listdir(consume) == []


def test_non_pdf_is_left_alone(tmp_path):
    consume, env = _env(tmp_path)
    open(env["DOCUMENT_WORKING_PATH"], "wb").write(b"\x89PNG\r\n")
    assert paperless.run(env) == "not a PDF, left as is"


def test_existing_files_in_the_consume_folder_are_never_replaced(tmp_path):
    consume, env = _env(tmp_path)
    taken = consume / "scan.pagecleave-part02.pdf"
    taken.write_bytes(b"someone else's file")
    msg = paperless.run(env)
    assert msg.startswith("split into 6 documents"), msg
    assert taken.read_bytes() == b"someone else's file"
    parts = sorted(p for p in os.listdir(consume) if p != taken.name)
    assert parts == ["scan.pagecleave-part02-2.pdf"] + [f"scan.pagecleave-part{j:02d}.pdf" for j in range(3, 7)]
    assert _pages(consume / "scan.pagecleave-part02-2.pdf") == 5


def test_a_failure_midway_leaves_the_scan_whole(tmp_path, monkeypatch):
    consume, env = _env(tmp_path)
    real, calls = paperless._link, []

    def flaky(staged, final):
        calls.append(final)
        if len(calls) == 3:
            raise OSError("disk full")
        return real(staged, final)
    monkeypatch.setattr(paperless, "_link", flaky)
    with pytest.raises(OSError):
        paperless.run(env)
    assert os.listdir(consume) == []
    assert _pages(env["DOCUMENT_WORKING_PATH"]) == 48
    assert sorted(os.listdir(os.path.dirname(env["DOCUMENT_WORKING_PATH"]))) == ["scan.pdf"]


def test_a_failure_on_the_working_copy_unqueues_the_parts(tmp_path, monkeypatch):
    consume, env = _env(tmp_path)
    real = os.replace

    def fail_on_work(a, b):
        if b == env["DOCUMENT_WORKING_PATH"]:
            raise OSError("read-only")
        return real(a, b)
    monkeypatch.setattr(paperless.os, "replace", fail_on_work)
    with pytest.raises(OSError):
        paperless.run(env)
    assert os.listdir(consume) == []
    assert _pages(env["DOCUMENT_WORKING_PATH"]) == 48


def test_without_hard_links_existing_files_are_still_never_replaced(tmp_path, monkeypatch):
    consume, env = _env(tmp_path)
    taken = consume / "scan.pagecleave-part03.pdf"
    taken.write_bytes(b"someone else's file")

    def no_links(src, dst):
        raise OSError(errno.EPERM, "hard links not supported")
    monkeypatch.setattr(paperless.os, "link", no_links)
    msg = paperless.run(env)
    assert msg.startswith("split into 6 documents"), msg
    assert taken.read_bytes() == b"someone else's file"
    parts = sorted(p for p in os.listdir(consume) if p != taken.name)
    assert parts == ["scan.pagecleave-part02.pdf", "scan.pagecleave-part03-2.pdf"] + \
        [f"scan.pagecleave-part{j:02d}.pdf" for j in range(4, 7)]
    assert [_pages(consume / p) for p in parts] == [5, 18, 4, 14, 4]


def test_a_failed_staging_copy_leaves_no_partial_file(tmp_path, monkeypatch):
    consume, env = _env(tmp_path)
    real, calls = shutil.copyfile, []

    def partial(src, dst):
        calls.append(dst)
        if len(calls) == 3:
            open(dst, "wb").write(b"%PDF-1.7 half a file")
            raise OSError(errno.ENOSPC, "no space left")
        return real(src, dst)
    monkeypatch.setattr(paperless.shutil, "copyfile", partial)
    with pytest.raises(OSError):
        paperless.run(env)
    assert os.listdir(consume) == []
    assert _pages(env["DOCUMENT_WORKING_PATH"]) == 48
    assert sorted(os.listdir(os.path.dirname(env["DOCUMENT_WORKING_PATH"]))) == ["scan.pdf"]
