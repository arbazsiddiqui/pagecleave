"""The 401 features per join (page i-1 to page i) of one ordered pile, as the model was trained on them.

335 hand features (scripts/stage4/frozen.py hand + gbm_x): text stats, OCR quality and ink profile of both pages,
set overlaps and page counters of the join and of its two neighbouring joins. 34 template features (_template.py):
header stripping, lag and page-0 similarities, header-number differences and page cues. Then 10 form features and 22
pile-context features (_pile.py), computed from the page texts and the first 369 columns of the same pile.

Without page images (text only), every image-derived column is NaN. The trees then send those rows down the branch
most training rows took.
"""
import numpy as np

from . import _pile, _template
from ._image import N_INK, ink_profile
from ._text import N_OCRQ, N_PAIR, N_STATS, delta, pair_counter_feats, page_record


def hand(texts, g224):
    recs = [page_record(tx) for tx in texts]
    stats = np.stack([r[0] for r in recs])
    ocrq = np.stack([r[2] for r in recs])
    pair = np.stack([delta((None, recs[j][1]), (None, recs[j + 1][1])) +
                     pair_counter_feats(recs[j][3], recs[j + 1][3]) for j in range(len(recs) - 1)])
    ink = np.stack([ink_profile(x) for x in g224])
    return stats, ocrq, pair, ink


def gbm_x(stats, ocrq, pair, ink):
    m = len(pair)
    r = np.arange(m)
    a, b = r, r + 1
    prev_ov = np.where((r > 0)[:, None], pair[np.maximum(r - 1, 0), :12], -1)
    next_ov = np.where((r < m - 1)[:, None], pair[np.minimum(r + 1, m - 1), :12], -1)
    return np.concatenate([stats[a], stats[b], ocrq[a], ocrq[b], pair, prev_ov, next_ov, ink[a], ink[b]],
                          1).astype(np.float32)


def _names():
    probe = ["chars", "lines", "words", "unique_words", "chars_stripped", "first_line_chars", "last_line_chars"]
    for zone in ("all", "head120", "tail120"):
        probe += [f"{zone}_{k}" for k in ("upper", "digit", "space", "punct", "at", "colon", "one", "small_int")]
    ml = ["ml_chars", "ml_lines", "ml_space_ratio", "ml_digit_ratio", "ml_letter_ratio", "ml_punct_ratio"]
    ml += [f"ml_script{i}_ratio" for i in range(7)]
    ml += ["ml_mean_line_chars", "ml_first_line_chars", "ml_last_line_chars", "ml_unique_char_ratio", "ml_counter_cur",
           "ml_counter_total", "ml_counter_is_one", "ml_counter_gt_one", "ml_counter_at_total", "ml_edge_int_min",
           "ml_edge_int_is_one", "ml_head_ints", "ml_tail_ints", "ml_short_page"]
    cues = [f"cue{i:02d}_{zone}" for i in range(20) for zone in ("head", "tail")]
    cues += ["cue_page_cur", "cue_page_total", "cue_page_is_one", "cue_page_gt_one"]
    stats = probe + ml + cues
    ocrq = ["empty", "log_chars", "letter_ratio", "digit_ratio", "punct_ratio", "space_ratio", "dominant_script",
            "mixed_tokens", "single_char_tokens", "bad_chars", "mean_token_chars", "repeat_runs", "log_lines",
            "mean_line_chars"]
    sets = ("words", "grams", "head_grams", "tail_grams")
    pair = [f"{s}_{k}" for s in sets for k in ("common", "jaccard", "overlap")]
    pair += ["prev_has_counter", "cur_has_counter", "counter_continues", "cur_counter_one", "prev_counter_at_total",
             "counter_total_changed", "cur_counter_later", "edge_int_next", "cur_edge_one"]
    ink = [f"ink_row{i:02d}" for i in range(16)] + [f"ink_col{i}" for i in range(8)]
    ink += ["ink_mean", "ink_top12", "ink_bottom12", "ink_row_cover", "ink_dark_share"]
    names = ([f"prev_{x}" for x in stats] + [f"cur_{x}" for x in stats] + [f"prev_ocr_{x}" for x in ocrq] +
             [f"cur_ocr_{x}" for x in ocrq] + [f"join_{x}" for x in pair] + [f"join_before_{x}" for x in pair[:12]] +
             [f"join_after_{x}" for x in pair[:12]] + [f"prev_{x}" for x in ink] + [f"cur_{x}" for x in ink] +
             [f"tpl_{x}" for x in _template.TPL_NAMES])
    assert len(stats) == N_STATS and len(ocrq) == N_OCRQ and len(pair) == N_PAIR and len(ink) == N_INK
    return names


BASE_NAMES = _names()
N_BASE = len(BASE_NAMES)
FEATURE_NAMES = _pile.full_row_names(BASE_NAMES)
N_FEATURES = len(FEATURE_NAMES)
_TPL_IMAGE = ("band_sim_lag1", "band_sim_lagk_max", "band_sim_lagk_argmax", "band_sim_p0", "cur_head_row_ratio",
              "cur_band_ink")
IMAGE_COLUMNS = [i for i, n in enumerate(BASE_NAMES) if n.startswith(("prev_ink", "cur_ink"))] + \
                [BASE_NAMES.index(f"tpl_{n}") for n in _TPL_IMAGE]


def base_features(texts, gray224s=None):
    """The first 369 columns for one ordered pile: (len(texts) - 1, 369) float32."""
    texts = [t or "" for t in texts]
    if len(texts) < 2:
        return np.zeros((0, N_BASE), np.float32)
    if gray224s is None:
        blank = [np.full((224, 224), 255, np.uint8)] * len(texts)
        x = np.concatenate([gbm_x(*hand(texts, blank)), _template.template_features(texts, None)], 1)
        x[:, IMAGE_COLUMNS] = np.nan
        return x
    if len(gray224s) != len(texts):
        raise ValueError(f"{len(texts)} texts but {len(gray224s)} images")
    return np.concatenate([gbm_x(*hand(texts, gray224s)), _template.template_features(texts, gray224s)], 1)


def pile_features(texts, gray224s=None):
    """Feature rows for one ordered pile: (len(texts) - 1, 401) float32. gray224s: the prepared page squares, or
    None for text only."""
    texts = [t or "" for t in texts]
    if len(texts) < 2:
        return np.zeros((0, N_FEATURES), np.float32)
    return _pile.extend(base_features(texts, gray224s), texts)
