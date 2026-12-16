"""32 features added on top of the 369 page-pair columns, copied from the training code (scripts/stage4/fix2_feats.py)
without changes to any computation.

form_features(texts): 10 columns per join from the two page texts (form and schedule identifiers, revision and tax
year, explicit page-one versus absent counter). pile_context(X369, F): 22 columns per join computed from the pile's
own 369-column rows and form columns: pile length, the distribution of adjacent text similarity, counter continuity,
blank-page share, layout variation, and where this join sits inside its pile.
"""
import re

import numpy as np

# columns of the 369-column page-pair matrix (features.BASE_NAMES)
C_PREV_CHARS, C_CUR_CHARS = 0, 102
C_PREV_EMPTY, C_CUR_EMPTY = 204, 218
C_WORDS_J, C_GRAMS_J, C_HEAD_J, C_TAIL_J = 233, 236, 239, 242
C_PREV_HAS_CTR, C_CUR_HAS_CTR, C_CTR_CONT, C_CUR_CTR_ONE = 244, 245, 246, 247
PREV_ROWS = list(range(277, 293))
CUR_ROWS = list(range(306, 322))
C_TPL_HEAD_LAG1, C_TPL_HEAD_P0 = 335, 347

HEAD_LINES = 6
_FORM = re.compile(r"\bform\s+(?:no\.?\s*)?([0-9]{1,5}[0-9a-z\-]*)\b", re.I)
_SCHED = re.compile(r"\bschedule\s+([a-z0-9]{1,3}(?:-[a-z0-9]{1,3})?)\b", re.I)
_OMB = re.compile(r"\bomb\s+no\.?\s*([0-9]{4}\s*-\s*[0-9]{4})", re.I)
_REV = re.compile(r"\brev\.?\s*\(?\s*([0-9]{1,2}\s*[-/]\s*[0-9]{2,4})", re.I)
_YEAR = re.compile(r"(?<![0-9])((?:19|20)[0-9]{2})(?![0-9])")
_PAGE_ONE = re.compile(r"\b(?:page|pag(?:e|ina)?|seite|strona|p\.)\s*1\b(?!\s*[0-9])", re.I)
_PAGE_ANY = re.compile(r"\b(?:page|pag(?:e|ina)?|seite|strona|p\.)\s*[0-9]{1,4}\b", re.I)

FORM_NAMES = ["form_prev_has_id", "form_cur_has_id", "form_id_same", "form_id_changed", "form_schedule_same",
              "form_schedule_changed", "form_omb_changed", "form_rev_or_year_changed", "form_cur_page_one",
              "form_cur_no_page_marker"]
CTX_NAMES = ["ctx_log_pages", "ctx_grams_j_mean", "ctx_grams_j_p10", "ctx_grams_j_p50", "ctx_grams_j_p90",
             "ctx_low_sim_share", "ctx_join_minus_median", "ctx_join_rank", "ctx_words_j_p50", "ctx_head_j_p50",
             "ctx_counter_page_share", "ctx_counter_cont_share", "ctx_counter_one_share", "ctx_blank_share",
             "ctx_short_page_share", "ctx_layout_dist_mean", "ctx_layout_dist_std", "ctx_join_layout_minus_median",
             "ctx_tpl_head_lag1_p50", "ctx_tpl_head_p0_p50", "ctx_form_id_share", "ctx_form_change_share"]
N_FORM, N_CTX = len(FORM_NAMES), len(CTX_NAMES)


def _head(text):
    lines = [x.strip() for x in (text or "").splitlines() if x.strip()]
    return "\n".join(lines[:HEAD_LINES]), "\n".join(lines[-HEAD_LINES:])


def _ids(text):
    head, tail = _head(text)
    zone = head + "\n" + tail
    norm = lambda xs: {re.sub(r"\s+", "", x).lower() for x in xs}
    return {"form": norm(_FORM.findall(zone)), "sched": norm(_SCHED.findall(zone)), "omb": norm(_OMB.findall(zone)),
            "rev": norm(_REV.findall(zone)), "year": set(_YEAR.findall(head)),
            "page_one": bool(_PAGE_ONE.search(zone)), "page_any": bool(_PAGE_ANY.search(zone))}


def _changed(a, b):
    return float(bool(a) and bool(b) and not (a & b))


def _same(a, b):
    return float(bool(a & b))


def form_features(texts):
    """(n - 1, N_FORM) float32 for one ordered pile."""
    ids = [_ids(t) for t in texts]
    out = np.zeros((max(len(texts) - 1, 0), N_FORM), np.float32)
    for j in range(len(texts) - 1):
        a, b = ids[j], ids[j + 1]
        out[j] = [float(bool(a["form"])), float(bool(b["form"])), _same(a["form"], b["form"]),
                  _changed(a["form"], b["form"]), _same(a["sched"], b["sched"]), _changed(a["sched"], b["sched"]),
                  _changed(a["omb"], b["omb"]),
                  max(_changed(a["rev"], b["rev"]), _changed(a["year"], b["year"])),
                  float(b["page_one"]), float(not b["page_any"])]
    return out


def _q(v, q):
    v = v[np.isfinite(v)]
    return float(np.quantile(v, q)) if len(v) else np.nan


def pile_context(X, F):
    """(n - 1, N_CTX) float32. X: the pile's (n - 1, 369) Tiny rows; F: its (n - 1, N_FORM) form rows."""
    m = len(X)
    if m == 0:
        return np.zeros((0, N_CTX), np.float32)
    X = np.asarray(X, np.float64)
    gj = X[:, C_GRAMS_J]
    med = _q(gj, 0.5)
    order = np.argsort(np.argsort(gj, kind="stable"), kind="stable")
    rank = order / max(m - 1, 1)
    has_ctr = np.concatenate([X[:1, C_PREV_HAS_CTR], X[:, C_CUR_HAS_CTR]])
    empty = np.concatenate([X[:1, C_PREV_EMPTY], X[:, C_CUR_EMPTY]])
    chars = np.concatenate([X[:1, C_PREV_CHARS], X[:, C_CUR_CHARS]])
    rows_prev, rows_cur = X[:, PREV_ROWS], X[:, CUR_ROWS]
    lay = np.abs(rows_prev - rows_cur).mean(1)
    lay_ok = np.isfinite(lay)
    lay_med = float(np.median(lay[lay_ok])) if lay_ok.any() else np.nan
    pile = [np.log1p(m + 1), float(np.nanmean(gj)), _q(gj, 0.1), med, _q(gj, 0.9), float(np.mean(gj < 0.05)),
            None, None, _q(X[:, C_WORDS_J], 0.5), _q(X[:, C_HEAD_J], 0.5),
            float(np.mean(has_ctr > 0.5)), float(np.mean(X[:, C_CTR_CONT] > 0.5)),
            float(np.mean(X[:, C_CUR_CTR_ONE] > 0.5)), float(np.mean(empty > 0.5)), float(np.mean(chars < 20)),
            float(np.mean(lay[lay_ok])) if lay_ok.any() else np.nan,
            float(np.std(lay[lay_ok])) if lay_ok.any() else np.nan, None,
            _q(X[:, C_TPL_HEAD_LAG1], 0.5), _q(X[:, C_TPL_HEAD_P0], 0.5),
            float(np.mean(np.maximum(F[:, 0], F[:, 1]) > 0.5)) if len(F) else 0.0,
            float(np.mean(F[:, 3] > 0.5)) if len(F) else 0.0]
    out = np.empty((m, N_CTX), np.float64)
    for k, v in enumerate(pile):
        if v is not None:
            out[:, k] = v
    out[:, 6] = gj - med
    out[:, 7] = rank
    out[:, 17] = lay - lay_med
    return out.astype(np.float32)


def full_row_names(base_names):
    return list(base_names) + FORM_NAMES + CTX_NAMES


def extend(X, texts):
    """The fix2 rows of one pile: 369 Tiny columns, form columns, pile-context columns."""
    F = form_features(texts)
    return np.concatenate([np.asarray(X, np.float32), F, pile_context(X, F)], 1)
