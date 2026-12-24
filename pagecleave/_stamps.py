"""Bates stamps: the running number printed on every page of a legal production ("SMITH_000123").

It counts straight through the whole stack, so it says nothing about where a document ends, but it reads like the page
numbers of one long document. strip_bates removes it, and the words that travel with it ("CONFIDENTIAL").
"""
import re

MIN_PAGES = 4
SHARE = 0.8                 # of the pages must carry the running number (OCR misreads a few)
# letters and a zero-padded number: SMITH_000123, ABC-DEF 00012345. Without the padding it could be an invoice number,
# which does tell documents apart
_BATES = re.compile(r"(?<![A-Za-z0-9])[A-Z][A-Z0-9&.]*(?:[ _-][A-Z][A-Z0-9&.]*){0,3}?[ _.-]{0,2}?(0[0-9]{4,9})(?![A-Za-z0-9])")


def _numbers(text):
    return [(m.start(), m.end(), int(m.group(1))) for m in _BATES.finditer(text)]


def strip_bates(texts):
    """The page texts without their Bates stamps, or the same texts when the stack has no running stamp."""
    n = len(texts)
    if n < MIN_PAGES:
        return texts
    found = [_numbers(t or "") for t in texts]
    offsets = {}
    for i, page in enumerate(found):
        for off in {num - i for _, _, num in page}:
            offsets[off] = offsets.get(off, 0) + 1
    off, hits = max(offsets.items(), key=lambda x: (x[1], -x[0]), default=(0, 0))
    if hits < SHARE * n:
        return texts
    cut, rest = [], {}
    for i, (t, page) in enumerate(zip(texts, found)):
        lines = []
        for line in (t or "").split("\n"):
            stamp = next((m for m in _BATES.finditer(line) if int(m.group(1)) == off + i), None)
            if stamp is None:
                lines.append((line, False))
                continue
            left = (line[:stamp.start()] + line[stamp.end():]).strip()
            lines.append((left, True))
        cut.append(lines)
        for key in {s.strip() for s, _ in lines if s.strip()}:
            rest[key] = rest.get(key, 0) + 1
    # what is left of the stamp's own line goes too when it is the same on most pages
    return ["\n".join(s for s, stamped in lines if not (stamped and (not s or rest[s] >= SHARE * n))) for lines in cut]
