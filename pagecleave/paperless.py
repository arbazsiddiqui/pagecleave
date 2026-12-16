"""Paperless-ngx pre-consume hook: split an incoming scan into separate documents.

Paperless runs the script set in PAPERLESS_PRE_CONSUME_SCRIPT before it consumes a file, with DOCUMENT_SOURCE_PATH
(the original) and DOCUMENT_WORKING_PATH (the copy it will consume) in the environment. When PageCleave finds more
than one document in a PDF:

- documents 2..N are written to the consumption folder as `<name>.pagecleave-partNN.pdf` (with `-2`, `-3`, ... added
  when that name is taken, so no existing file is ever replaced), and Paperless consumes each as a new document (the
  hook leaves files with that marker alone);
- the working copy is replaced with document 1, which Paperless then consumes as usual.
Everything is staged before anything is queued, and an error removes whatever was queued, so a scan is either split
completely or left whole.

Settings (environment): PAGECLEAVE_LANG (default PAPERLESS_OCR_LANGUAGE, else eng), PAGECLEAVE_CONSUME_DIR (default
PAPERLESS_CONSUMPTION_DIR, else /usr/src/paperless/consume), PAGECLEAVE_CUT (default 0.48), PAGECLEAVE_JOBS (default 1),
PAGECLEAVE_RENDERER (auto, pdfium or mupdf; default auto).
Run as `python -m pagecleave.paperless`; it always exits 0 so a problem never blocks consumption.
"""
import os
import shutil
import sys
import tempfile
import uuid

MARK = ".pagecleave-part"


def run(env=None):
    env = os.environ if env is None else env
    src, work = env.get("DOCUMENT_SOURCE_PATH", ""), env.get("DOCUMENT_WORKING_PATH", "")
    if not work or not os.path.isfile(work):
        return "no DOCUMENT_WORKING_PATH, nothing to do"
    if MARK in os.path.basename(src):
        return f"{os.path.basename(src)} is already a PageCleave part"
    with open(work, "rb") as f:
        if f.read(5) != b"%PDF-":
            return "not a PDF, left as is"
    import pagecleave
    from . import pages
    lang = env.get("PAGECLEAVE_LANG") or env.get("PAPERLESS_OCR_LANGUAGE") or "eng"
    cut = float(env["PAGECLEAVE_CUT"]) if env.get("PAGECLEAVE_CUT") else None
    renderer = env.get("PAGECLEAVE_RENDERER") or "auto"
    docs = pagecleave.split(work, lang=lang, cut=cut, jobs=int(env.get("PAGECLEAVE_JOBS") or 1), renderer=renderer)
    if len(docs) <= 1:
        return f"one document ({docs[0].last_page if docs else 0} pages), left as is"
    consume = env.get("PAGECLEAVE_CONSUME_DIR") or env.get("PAPERLESS_CONSUMPTION_DIR") or "/usr/src/paperless/consume"
    stem = os.path.splitext(os.path.basename(src or work))[0]
    names = queue(work, docs, consume, stem)
    ranges = ", ".join(f"{d.first_page}-{d.last_page}" for d in docs)
    return f"split into {len(docs)} documents (pages {ranges}); kept 1, queued {', '.join(names)} in {consume}"


def _link(staged, final):
    """Give a staged file its final name without ever replacing an existing file. False when the name is taken.
    A hard link fails when the name exists; where hard links are not supported, the name is claimed with an
    exclusive create (O_CREAT | O_EXCL), which also fails when the name exists, and the bytes are copied into it."""
    try:
        os.link(staged, final)
        return True
    except FileExistsError:
        return False
    except OSError:
        pass
    try:
        fd = os.open(final, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    try:
        with os.fdopen(fd, "wb") as dst, open(staged, "rb") as src:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
    except BaseException:
        try:
            os.remove(final)
        except OSError:
            pass
        raise
    return True


def queue(work, docs, consume, stem):
    """All or nothing: every part and the new working copy are written and staged first; parts get free names in the
    consumption folder; the working copy is replaced last. On any error the staged and queued files are removed and
    the scan is left whole."""
    from . import pages
    tmp = tempfile.mkdtemp(prefix="pagecleave-")
    staged, queued, work_part = [], [], work + ".pagecleave.part"
    try:
        files = pages.write_pdfs(work, [(d.first_page, d.last_page) for d in docs], tmp, stem)
        for f in files[1:]:
            st = os.path.join(consume, f".{uuid.uuid4().hex}.pagecleave.part")
            staged.append(st)
            shutil.copyfile(f, st)
        shutil.copyfile(files[0], work_part)
        for j, st in enumerate(staged, 2):
            for k in range(1, 1000):
                final = os.path.join(consume, f"{stem}{MARK}{j:02d}{'' if k == 1 else f'-{k}'}.pdf")
                if _link(st, final):
                    queued.append(final)
                    break
            else:
                raise RuntimeError(f"no free file name for part {j}")
        os.replace(work_part, work)
    except BaseException:
        for f in queued:
            try:
                os.remove(f)
            except OSError:
                pass
        raise
    finally:
        for f in staged + [work_part]:
            try:
                os.remove(f)
            except OSError:
                pass
        shutil.rmtree(tmp, ignore_errors=True)
    return [os.path.basename(f) for f in queued]


def main():
    import logging
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    try:
        print(f"pagecleave: {run()}", flush=True)
    except Exception as e:
        print(f"pagecleave: error, document left as is: {e!r}", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
