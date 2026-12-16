"""Template features for same-template runs (TEMPLATE_FIX_PLAN.md as amended by REVIEW-23), shared by the Tiny GBM,
the GBM part of Base and frozen inference.

Per pile, before any head feature: every line is NFKC-normalized and digit-masked (each digit run becomes one 0) and
keyed by its bag of tokens, so a running header whose left and right halves swap between pages keeps one key. A line
key present on at least half the pile's pages (and on two or more pages) is pile boilerplate and is stripped; head and
body features use the lines that remain (head = the first three).

Per join between pages i-1 and i:
  lag 1       stripped head and body trigram similarity, their difference, first-line equality, top-band similarity
  lag k       stripped head and top-band similarity of page i to pages i-2..i-6 (max and argmax lag), and of page i-1
              to pages i-2..i-6, so the model can compare the two phases of a period
  anchor      similarity of page i to pile page 0 (always a start): stripped head, top band, first line
  header      number groups ("13/2", "16.1.2019", "4711") in the header zone (first three lines) and the footer zone
              (last three), lines of at most 100 characters so body text stays out; OCR splits and reorders header
              lines, so groups are aligned by zone, digit-masked shape and occurrence order, not by line. Emits: any
              group aligned, number of aligned groups, all numbers equal, exactly one number moved by +1 with the rest
              equal, a date-shaped group changed, another number changed (issue, ID), a number reset to 1
  page cues   counter reset to 1, later counter, a "page 1" marker, previous page's counter at its total, case and
              line shape of the stripped head, the tallest of the first text rows against the median row (font-size
              proxy), top-band ink and the stripped share of the page's lines
Text features use character trigrams, so scripts without spaces or case (CJK, Thai) work the same way; -1 marks a
lag past the pile start or a missing image. Kept out of feats.py so the existing cache identities (cachelib.CODE) do
not change.
"""
import math
import re
from collections import Counter

import numpy as np

from . import _text as mlfeat
from ._text import counters

STRIP_SHARE = 0.5
HEAD_LINES, BODY_CHARS, ZONE_LINES, ZONE_MAX_CHARS = 3, 2000, 3, 100
TPL_LAGS = (2, 3, 4, 5, 6)
TPL_BAND = 32
_PAGE_ONE = re.compile(r"(?i)(?:\b(?:page|seite|pagina|página|strona|blatt|feuille|folha|foglio|hoja)\s*1\b(?!\s*[0-9]))"
                       r"|第\s*1\s*[页頁]|หน้า\s*1\b(?!\s*[0-9])|1\s*페이지")
_DATE = re.compile(r"^0[./-]0[./-]0[.,;:]?$")
TPL_NAMES = (
    "head_sim_lag1", "body_sim_lag1", "head_minus_body_lag1", "first_line_eq_lag1", "band_sim_lag1",
    "head_sim_lagk_max", "head_sim_lagk_argmax", "band_sim_lagk_max", "band_sim_lagk_argmax", "lagk_minus_lag1",
    "prev_head_sim_lagk_max", "prev_head_sim_lagk_argmax",
    "head_sim_p0", "band_sim_p0", "first_line_eq_p0", "p0_minus_lag1",
    "hdr_field_matched", "hdr_fields_aligned", "hdr_all_equal", "hdr_one_plus_one", "hdr_date_changed",
    "hdr_other_changed", "hdr_reset_to_one",
    "cur_counter_one", "cur_counter_later", "cur_page_one_marker", "prev_counter_last",
    "cur_upper_ratio", "cur_cased_share", "cur_first_line_len", "cur_head_line_ratio", "cur_head_row_ratio",
    "cur_band_ink", "cur_stripped_share",
)
N_TPL = len(TPL_NAMES)


def mask_digits(text):
    return re.sub(r"[0-9]+", "0", mlfeat._norm(text))


def _lines(text):
    return [re.sub(r"\s+", " ", x).strip() for x in mlfeat._norm(text).splitlines() if x.strip()]


def line_key(line):
    return tuple(sorted(mask_digits(line).lower().split()))


def _jac(a, b):
    if not a or not b:
        return 0.0
    n = len(a & b)
    return n / (len(a) + len(b) - n)


def _band(gray224):
    """Top band of the page (rows 0..31 of the 224 square) pooled to 8 x 28 ink densities, centred."""
    if gray224 is None:
        return None
    x = 1.0 - gray224[:TPL_BAND].astype(np.float32) / 255.0
    v = x.reshape(8, TPL_BAND // 8, 28, 224 // 28).mean((1, 3)).ravel()
    return v - v.mean()


def _cos(a, b):
    if a is None or b is None:
        return -1.0
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / d) if d > 1e-9 else 0.0


def _row_bands(gray224):
    rows = (1.0 - gray224.astype(np.float32) / 255.0).mean(1) > 0.02
    out, run = [], 0
    for r in rows:
        if r:
            run += 1
        elif run:
            out.append(run)
            run = 0
    if run:
        out.append(run)
    return out


def boilerplate(line_lists):
    """Line keys present on at least STRIP_SHARE of the pile's pages and on two or more pages."""
    n = len(line_lists)
    df = Counter(k for ls in line_lists for k in {line_key(x) for x in ls})
    need = max(2, math.ceil(STRIP_SHARE * n))
    return {k for k, c in df.items() if c >= need and k}


_GROUP = re.compile(r"[0-9]+(?:\s?[./-]\s?[0-9]+)*")


def _fields(head_lines, foot_lines):
    """Number groups of the header and footer zones: {(zone, masked shape, occurrence): (ints...)}."""
    out = {}
    for zone, lines in (("h", head_lines), ("f", foot_lines)):
        seen = Counter()
        for m in _GROUP.finditer(" ".join(mlfeat._norm(x) for x in lines if len(x) <= ZONE_MAX_CHARS)):
            g = re.sub(r"\s", "", m.group(0))
            shape = re.sub(r"[0-9]+", "0", g)
            out[(zone, shape, seen[shape])] = tuple(int(x) for x in re.findall(r"[0-9]+", g))
            seen[shape] += 1
    return out


def header_diff(a, b):
    """Header-number diff from page a's to page b's header and footer fields (see TPL_NAMES hdr_*)."""
    fa, fb = a["fields"], b["fields"]
    common = [k for k in fa if k in fb and len(fa[k]) == len(fb[k])]
    if not common:
        return [0.0, 0.0, -1.0, -1.0, -1.0, -1.0, -1.0]
    diffs = [(k, x, y) for k in common for x, y in zip(fa[k], fb[k]) if x != y]
    plus = [d for d in diffs if d[2] == d[1] + 1]
    date = any(_DATE.match(k[1]) for k, _, _ in diffs)
    reset = any(y == 1 and x > 1 and not _DATE.match(k[1]) for k, x, y in diffs)
    other = any(not _DATE.match(k[1]) and y != x + 1 and not (y == 1 and x > 1) for k, x, y in diffs)
    return [1.0, math.log1p(len(common)), float(not diffs), float(len(diffs) == 1 and len(plus) == 1),
            float(date), float(other), float(reset)]


def prep_pile(texts, gray224s=None):
    """Page signatures for one ordered pile, with pile boilerplate stripped."""
    gray224s = gray224s if gray224s is not None else [None] * len(texts)
    raw = [_lines(t) for t in texts]
    boiler = boilerplate(raw)
    pages = []
    for text, ls, g in zip(texts, raw, gray224s):
        kept = [x for x in ls if line_key(x) not in boiler]
        mk = [mask_digits(x) for x in kept]
        pairs, _ = counters(text or "")
        norm = mlfeat._norm(text)
        cased = [c for c in "".join(kept[:HEAD_LINES]) if c.isalpha() and c.lower() != c.upper()]
        letters = [c for c in "".join(kept[:HEAD_LINES]) if c.isalpha()]
        lens = [len(x) for x in kept]
        med = float(np.median(lens)) if lens else 0.0
        if g is not None:
            bands = _row_bands(g)
            row_ratio = max(bands[:3]) / max(float(np.median(bands)), 1.0) if bands else -1.0
            band_ink = float((1.0 - g[:TPL_BAND].astype(np.float32) / 255.0).mean())
        else:
            row_ratio, band_ink = -1.0, -1.0
        pages.append({
            "head": mlfeat._grams(" ".join(mk[:HEAD_LINES])),
            "body": mlfeat._grams(" ".join(mk[HEAD_LINES:])[:BODY_CHARS]),
            "first": mk[0].lower() if mk else "", "band": _band(g),
            "fields": _fields(ls[:ZONE_LINES], ls[ZONE_LINES:][-ZONE_LINES:]),
            "cues": [float(any(a == 1 for a, _ in pairs)), float(any(a > 1 for a, _ in pairs)),
                     float(bool(_PAGE_ONE.search(norm[:mlfeat._EDGE] + " " + norm[-mlfeat._EDGE:]))),
                     float(any(a == b and b > 1 for a, b in pairs))],
            "shape": [sum(c.isupper() for c in cased) / len(cased) if cased else -1.0,
                      len(cased) / len(letters) if letters else -1.0, math.log1p(lens[0]) if lens else 0.0,
                      float(np.mean(lens[:HEAD_LINES])) / med if med else -1.0, row_ratio, band_ink,
                      1.0 - len(kept) / len(ls) if ls else 0.0],
        })
    return pages


def _lagk(pages, i, sim, lags):
    best, arg = -1.0, 0
    for k in lags:
        if i - k < 0:
            break
        s = sim(pages[i], pages[i - k])
        if s > best:
            best, arg = s, k
    return best, (arg if best > 0 else 0)


def template_joins(pages):
    """Per join between pages i-1 and i of one pile, the TPL_NAMES features."""
    hs = lambda a, b: _jac(a["head"], b["head"])
    bs = lambda a, b: _cos(a["band"], b["band"])
    eq = lambda a, b: float(bool(a["first"]) and a["first"] == b["first"])
    out = np.full((max(len(pages) - 1, 0), N_TPL), -1.0, np.float32)
    p0 = pages[0] if pages else None
    for i in range(1, len(pages)):
        c, p = pages[i], pages[i - 1]
        h1, b1 = hs(c, p), _jac(c["body"], p["body"])
        hk, hka = _lagk(pages, i, hs, TPL_LAGS)
        tk, tka = _lagk(pages, i, bs, TPL_LAGS) if c["band"] is not None else (-1.0, 0)
        ph, pha = _lagk(pages, i - 1, hs, tuple(k - 1 for k in TPL_LAGS))
        h0 = hs(c, p0)
        out[i - 1] = [h1, b1, h1 - b1, eq(c, p), bs(c, p), hk, hka, tk, tka, (hk - h1) if hk >= 0 else -1.0,
                      ph, pha, h0, bs(c, p0), eq(c, p0), h0 - h1, *header_diff(p, c),
                      *c["cues"][:3], p["cues"][3], *c["shape"]]
    return out


def template_features(texts, gray224s=None):
    return template_joins(prep_pile(texts, gray224s))
