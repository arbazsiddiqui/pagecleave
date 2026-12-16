"""Per-page text features, copied from the training code without changes to any computation.

Sources: evidence/mlfeat.py (script-agnostic stats), evidence/probe.py (word stats and set overlaps),
evidence/cues.py (page cues), evidence/mlfeat2.py (the combination the model saw, cues on) and
scripts/stage4/feats.py (OCR quality flags, page counters, paired counter features).
"""
import math
import re
import unicodedata

import numpy as np

# ---------------------------------------------------------------- mlfeat

_COUNTER = re.compile(r"(\d{1,4})\s*(?:/|\||of|van|von|sur|de|di|da|z|из|из|के|จาก|trên|dari|من|中|之|から|の)\s*(\d{1,4})", re.I)
_CJK = re.compile(r"第\s*(\d{1,4})\s*[页頁][^\d]{0,6}?共\s*(\d{1,4})\s*[页頁]|(\d{1,4})\s*[页頁]\s*/\s*共?\s*(\d{1,4})")
_EDGE = 160


def _norm(t):
    t = unicodedata.normalize("NFKC", t or "")
    out = []
    for ch in t:
        d = unicodedata.decimal(ch, None)
        out.append(str(d) if d is not None and not ch.isascii() else ch)
    return "".join(out)


def _script(ch):
    o = ord(ch)
    if o < 0x250: return 0
    if 0x370 <= o < 0x530: return 1
    if 0x590 <= o < 0x800: return 2
    if 0x900 <= o < 0xE80: return 3
    if 0x1100 <= o < 0x11FF or 0xAC00 <= o < 0xD7B0: return 4
    if 0x3040 <= o < 0x3100 or 0x3400 <= o < 0xA000 or 0xF900 <= o < 0xFB00: return 5
    return 6


def _grams(s, n=3):
    s = re.sub(r"\s+", "", s.lower())
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def _ints(s):
    return [int(x) for x in re.findall(r"\d{1,4}", s)]


def ml_features(t):
    t = _norm(t)
    s = t.strip()
    lines = [x for x in s.splitlines() if x.strip()]
    n = max(len(s), 1)
    letters = [c for c in s if c.isalpha()]
    nl = max(len(letters), 1)
    scr = [0] * 7
    for c in letters:
        scr[_script(c)] += 1
    head, tail = s[:_EDGE], s[-_EDGE:]
    hi, ti = _ints(head), _ints(tail)
    ctr = _COUNTER.findall(head + " " + tail) + [(m[0] or m[2], m[1] or m[3]) for m in _CJK.findall(head + " " + tail)]
    cur = min((int(a) for a, b in ctr if int(a) <= int(b)), default=-1)
    tot = max((int(b) for a, b in ctr if int(a) <= int(b)), default=-1)
    small_edge = min([x for x in hi + ti if 0 < x < 1000], default=-1)
    stats = [len(s), len(lines), sum(c.isspace() for c in s) / n, sum(c.isdigit() for c in s) / n, len(letters) / n,
             sum(not c.isalnum() and not c.isspace() for c in s) / n,
             *(x / nl for x in scr),
             (sum(map(len, lines)) / max(len(lines), 1)), len(lines[0]) if lines else 0, len(lines[-1]) if lines else 0,
             len(set(s)) / n, cur, tot, int(cur == 1), int(cur > 1), int(cur == tot and cur > 0), small_edge,
             int(small_edge == 1), len(hi), len(ti), float(len(s) < 30)]
    sets = [_grams(s), _grams(head), _grams(tail), set(map(str, hi + ti))]
    return stats, sets


# ---------------------------------------------------------------- probe

def probe_features(t):
    w=re.findall(r'\w+',t.lower())
    lines=t.strip().splitlines()
    stats=[len(t),len(lines),len(w),len(set(w)),len(t.strip()),len(lines[0]) if lines else 0,len(lines[-1]) if lines else 0]
    for s in [t,t[:120],t[-120:]]:
        stats.extend([len(re.findall(p,s)) for p in [r'[A-Z]',r'\d',r'\s',r'[^\w\s]',r'@',r':',r'\b1\b',r'\b\d{1,2}\b']])
    return stats,[set(w),set(w[:20]),set(w[-20:]),set(re.findall(r'\d+',t))]


def delta(a,b):
    out=[]
    for x,y in zip(a[1],b[1]):
        n=len(x&y)
        out.extend((n,n/max(1,len(x)+len(y)-n),n/max(1,min(len(x),len(y)))))
    return out


# ---------------------------------------------------------------- cues

PATS = [r'(?i)\bpagina\s+(\d+)\s+(van|/)\s+(\d+)', r'(?i)\bpage\s+(\d+)\s+of\s+(\d+)', r'(?i)\b(\d+)\s*/\s*(\d+)\s*$',
        r'(?i)\bgeachte\b', r'(?i)\bdear\b', r'(?i)retouradres', r'(?i)\bonderwerp\b', r'(?i)\bkenmerk\b', r'(?i)\bdatum\b',
        r'(?i)\bons kenmerk\b', r'(?i)\buw kenmerk\b', r'(?i)\bbesluit\b', r'(?i)\bbijlage\b', r'(?i)met vriendelijke groet',
        r'(?i)hoogachtend', r'(?i)\bsincerely\b', r'(?i)\bpostbus\b', r'(?i)\bbezoekadres\b', r'(?i)\btelefoon\b', r'(?i)\bform\s+\d{3,4}\b']


def cue(t):
    head, tail = t[:400], t[-300:]
    out = []
    for p in PATS:
        out += [len(re.findall(p, head, re.M)), len(re.findall(p, tail, re.M))]
    m = re.search(r'(?i)\b(?:pagina|page)\s+(\d+)\s+(?:van|of|/)\s+(\d+)', t)
    cur, tot = (int(m.group(1)), int(m.group(2))) if m else (-1, -1)
    out += [cur, tot, int(cur == 1), int(cur > 1)]
    return out


# ---------------------------------------------------------------- mlfeat2 (cues on)

def page_text_features(t):
    t = t or ""
    s_ml, g_ml = ml_features(t)
    s_base, sets_base = probe_features(t)
    stats = s_base + s_ml
    stats += cue(t)
    return stats, [sets_base[0], g_ml[0], g_ml[1], g_ml[2]]


# ---------------------------------------------------------------- feats

def ocr_quality(text):
    """Text-only OCR quality flags, computable at inference from any engine's output."""
    t = unicodedata.normalize("NFKC", text or "")
    s = t.strip()
    n = max(len(s), 1)
    toks = s.split()
    nt = max(len(toks), 1)
    letters = [c for c in s if c.isalpha()]
    scr = [0] * 7
    for c in letters:
        scr[_script(c)] += 1
    dom = max(scr) / max(len(letters), 1)

    def mixed(w):
        kinds = {("a" if c.isalpha() else "d" if c.isdigit() else "p") for c in w}
        return len(w) >= 3 and len(kinds) == 3 or len({_script(c) for c in w if c.isalpha()}) > 1

    runs = [len(m.group(0)) for m in re.finditer(r"(.)\1{3,}", s)]
    lines = [x for x in s.splitlines() if x.strip()]
    return [float(len(s) == 0), math.log1p(len(s)), len(letters) / n, sum(c.isdigit() for c in s) / n,
            sum(not c.isalnum() and not c.isspace() for c in s) / n, sum(c.isspace() for c in t) / max(len(t), 1),
            dom, sum(map(mixed, toks)) / nt, sum(len(w) == 1 for w in toks) / nt,
            sum(c == "�" or unicodedata.category(c) in ("Cc", "Co", "Cn") and c not in "\n\t\r" for c in s) / n,
            sum(map(len, toks)) / nt, sum(runs) / n, math.log1p(len(lines)),
            sum(map(len, lines)) / max(len(lines), 1)]


def counters(text):
    """Page counters as matched (current, total) pairs from one match each, plus edge integers."""
    t = _norm(text)
    s = t.strip()
    head, tail = s[:_EDGE], s[-_EDGE:]
    zone = head + " " + tail
    pairs = set()
    for a, b in _COUNTER.findall(zone):
        a, b = int(a), int(b)
        if 0 < a <= b:
            pairs.add((a, b))
    for m in _CJK.findall(zone):
        a, b = int(m[0] or m[2]), int(m[1] or m[3])
        if 0 < a <= b:
            pairs.add((a, b))
    for m in re.finditer(r"(?i)\b(?:pagina|page|seite|página|pagina|strona)\s+(\d{1,4})\s+(?:van|of|von|de|di|z|/)\s+(\d{1,4})", zone):
        a, b = int(m.group(1)), int(m.group(2))
        if 0 < a <= b:
            pairs.add((a, b))
    edge = sorted({x for x in _ints(head) + _ints(tail) if 0 < x < 1000})
    return pairs, edge


def pair_counter_feats(a, b):
    (pa, ea), (pb, eb) = a, b
    cont = any(y[1] == x[1] and y[0] == x[0] + 1 for x in pa for y in pb)
    shared_total = bool({x[1] for x in pa} & {y[1] for y in pb})
    edge_next = any(y == x + 1 for x in ea for y in eb)
    return [float(bool(pa)), float(bool(pb)), float(cont), float(any(y[0] == 1 for y in pb)),
            float(any(x[0] == x[1] for x in pa)), float(bool(pa) and bool(pb) and not shared_total),
            float(any(y[0] > 1 for y in pb)), float(edge_next), float(1 in eb)]


def page_record(text):
    stats, sets = page_text_features(text or "")
    return np.asarray(stats, np.float32), sets, np.asarray(ocr_quality(text), np.float32), counters(text or "")


N_STATS = 102
N_OCRQ = len(ocr_quality("x"))
N_PAIR = 12 + len(pair_counter_feats((set(), []), (set(), [])))
