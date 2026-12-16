# tiny.json

The PageCleave model as plain JSON: 300 regression trees over 401 numbers per page join. Any language can run it
with a loop and a comparison. `pagecleave/model.py` is the reference reader (numpy, about 60 lines).

## Top level

| Key | Value |
|---|---|
| `format` | `"pagecleave-trees-2"` |
| `model` | `"pagecleave-tiny-fix2"` |
| `objective` | `"binary_logistic"`: the score is log-odds, probability = 1 / (1 + exp(-score)) |
| `n_features` | 401 |
| `feature_names` | 401 names, in column order |
| `baseline` | starting score (float64) |
| `decision_cut` | 0.48: a page starts a new document when its probability is at least this |
| `n_trees` | 300 |
| `max_depth` | 26, the deepest leaf (root is depth 0) |
| `source_sha256` | sha256 of the scikit-learn pickle the trees were exported from |
| `trained_by`, `sklearn_version` | provenance |
| `feature_steps` | three column ranges: [0, 369) page-pair features, [369, 379) form columns, [379, 401) pile columns |
| `pile_adjustment` | `null`: the cut is the same for every pile |
| `trees` | list of 300 trees, in the order they are summed |

## One tree

Six arrays of the same length, one entry per node. Node 0 is the root.

| Array | Meaning |
|---|---|
| `feature` | column index into the 401 features; -1 on a leaf |
| `threshold` | go left when `x[feature] <= threshold` (float64; 0.0 on a leaf) |
| `missing_left` | 1: a missing value (NaN) goes left; 0: it goes right |
| `left`, `right` | child node indexes within this tree; -1 on a leaf |
| `value` | leaf value, added to the score (already scaled by the learning rate); 0.0 on internal nodes |

## Prediction

```
score = baseline
for tree in trees (in order):
    i = 0
    while tree.left[i] != -1:
        x = features[tree.feature[i]]
        if x is NaN:   go_left = tree.missing_left[i] == 1
        else:          go_left = x <= tree.threshold[i]
        i = go_left ? tree.left[i] : tree.right[i]
    score += tree.value[i]
probability = 1 / (1 + exp(-score))
```

Feature values are float32 in the training pipeline. Compare them as float64 (a float32 widens exactly), against the
float64 threshold. Sum in tree order to match scikit-learn bit for bit. On the 17,707 joins of the dev selection set
this reader matches scikit-learn 1.8.0 `predict_proba` exactly (difference 0.0).

## Rows and decisions

A pile of n pages has n - 1 joins. Row j (0-based) describes the join between page j and page j + 1 and answers
"does page j + 1 start a new document?". Page 0 always starts a document (probability 1.0). Page j + 1 starts one
when row j's probability is at least `decision_cut`.

## The 401 features

Built per pile by `pagecleave.features.pile_features(texts, gray224s)`. Columns 0-368, in order:

| Columns | Count | What | Code |
|---|---|---|---|
| 0-101 | 102 | text stats of page j (`prev_*`): 31 word stats, 27 script-agnostic stats, 44 page cues | `_text.page_text_features` |
| 102-203 | 102 | the same for page j + 1 (`cur_*`) | |
| 204-217 | 14 | OCR quality flags of page j (`prev_ocr_*`) | `_text.ocr_quality` |
| 218-231 | 14 | the same for page j + 1 (`cur_ocr_*`) | |
| 232-252 | 21 | the join: overlap of 4 sets (words, character trigrams, head trigrams, tail trigrams) as common count, Jaccard and overlap, then 9 page-counter flags | `_text.delta`, `_text.pair_counter_feats` |
| 253-264 | 12 | the 12 overlaps of the join before (-1 on the first join) | `features.gbm_x` |
| 265-276 | 12 | the 12 overlaps of the join after (-1 on the last join) | |
| 277-305 | 29 | ink profile of page j's 224 x 224 image: 16 row bands, 8 column bands, mean, top 12%, bottom 12%, row coverage, dark share | `_image.ink_profile` |
| 306-334 | 29 | the same for page j + 1 | |
| 335-368 | 34 | template features: pile boilerplate stripped, then lag-1, lag 2-6 and page-0 similarities, header-number differences, page cues, line shape | `_template.template_features` |

The page image is the 224 x 224 grayscale square from `_image.prepare`: grayscale, the paper white point (when the most
common gray from 128 up is below 240 it is stretched to 255, as the training scans were; otherwise unchanged), pad to a centred
white square, bilinear resize to 224 (Pillow), tint to the benchmark thumbnail colours, then a white point (99th
percentile of the histogram maps to 255). OCR runs on the page after the same paper white point. Text only (no images): columns 277-334 and template columns `band_sim_lag1`,
`band_sim_lagk_max`, `band_sim_lagk_argmax`, `band_sim_p0`, `cur_head_row_ratio` and `cur_band_ink` are NaN.

## Columns 369-378: form columns (`_pile.form_features(texts)`)

Per page, from its raw text (the same string the 369 features get, before their NFKC step):
`lines` = `text.splitlines()`, each `strip()`ped, empty ones dropped. `head` = first 6 lines joined by `\n`, `tail` =
last 6 lines joined by `\n`, `zone` = `head + "\n" + tail`. Then, all regexes case-insensitive (Python `re.I`):

| id | regex | searched in | kept as |
|---|---|---|---|
| form | `\bform\s+(?:no\.?\s*)?([0-9]{1,5}[0-9a-z\-]*)\b` | zone | set of group 1, whitespace removed, lowercased |
| sched | `\bschedule\s+([a-z0-9]{1,3}(?:-[a-z0-9]{1,3})?)\b` | zone | same |
| omb | `\bomb\s+no\.?\s*([0-9]{4}\s*-\s*[0-9]{4})` | zone | same |
| rev | `\brev\.?\s*\(?\s*([0-9]{1,2}\s*[-/]\s*[0-9]{2,4})` | zone | same |
| year | `(?<![0-9])((?:19\|20)[0-9]{2})(?![0-9])` | head only | set of matches |
| page_one | `\b(?:page\|pag(?:e\|ina)?\|seite\|strona\|p\.)\s*1\b(?!\s*[0-9])` | zone | true if found |
| page_any | `\b(?:page\|pag(?:e\|ina)?\|seite\|strona\|p\.)\s*[0-9]{1,4}\b` | zone | true if found |

For the join from page a to page b, with same(A, B) = 1 when A and B share an element, changed(A, B) = 1 when both
are non-empty and share none:

| column | name | value |
|---|---|---|
| 369 | form_prev_has_id | form(a) non-empty |
| 370 | form_cur_has_id | form(b) non-empty |
| 371 | form_id_same | same(form) |
| 372 | form_id_changed | changed(form) |
| 373 | form_schedule_same | same(sched) |
| 374 | form_schedule_changed | changed(sched) |
| 375 | form_omb_changed | changed(omb) |
| 376 | form_rev_or_year_changed | max(changed(rev), changed(year)) |
| 377 | form_cur_page_one | page_one(b) |
| 378 | form_cur_no_page_marker | not page_any(b) |

All are 0.0 or 1.0. An empty page gives empty sets, so 0 everywhere except column 378 = 1.

## Columns 379-400: pile columns (`_pile.pile_context(X, F)`)

Computed once per pile from its own rows: X = the pile's (m, 369) matrix from columns 0-368 (with NaN image columns in
text-only mode), F = its (m, 10) form columns, m = number of joins = pages - 1. Work in float64, then round every
value to float32 at the end. Notation: `gj` = column 236 (join_grams_jaccard) over the m rows; q(v, p) = numpy
`quantile` with linear interpolation over the finite values of v (NaN when none); per-page vectors take row 0's
"prev" column for page 0 and every row's "cur" column for pages 1..m.

| column | name | value (same on every row unless marked per row) |
|---|---|---|
| 379 | ctx_log_pages | ln(pages + 1), written `log1p(m + 1)` |
| 380 | ctx_grams_j_mean | nanmean(gj) |
| 381 | ctx_grams_j_p10 | q(gj, .1) |
| 382 | ctx_grams_j_p50 | q(gj, .5), call it med |
| 383 | ctx_grams_j_p90 | q(gj, .9) |
| 384 | ctx_low_sim_share | share of rows with gj < 0.05 |
| 385 | ctx_join_minus_median | per row: gj - med |
| 386 | ctx_join_rank | per row: rank of gj among the pile's rows (0-based, ties broken by row order, a stable sort), divided by max(m - 1, 1) |
| 387 | ctx_words_j_p50 | q(column 233, .5) |
| 388 | ctx_head_j_p50 | q(column 239, .5) |
| 389 | ctx_counter_page_share | share of pages with has_counter > 0.5: [X[0,244]] + X[:,245] |
| 390 | ctx_counter_cont_share | share of rows with column 246 > 0.5 |
| 391 | ctx_counter_one_share | share of rows with column 247 > 0.5 |
| 392 | ctx_blank_share | share of pages with ocr_empty > 0.5: [X[0,204]] + X[:,218] |
| 393 | ctx_short_page_share | share of pages with chars < 20: [X[0,0]] + X[:,102] |
| 394 | ctx_layout_dist_mean | mean over finite rows of lay, lay = per row mean of abs(X[:,277:293] - X[:,306:322]); NaN when no finite row |
| 395 | ctx_layout_dist_std | population std (ddof 0) of the same; NaN when no finite row |
| 396 | ctx_join_layout_minus_median | per row: lay - median(finite lay); NaN in text-only mode |
| 397 | ctx_tpl_head_lag1_p50 | q(column 335, .5) |
| 398 | ctx_tpl_head_p0_p50 | q(column 347, .5) |
| 399 | ctx_form_id_share | share of rows with max(F[:,0], F[:,1]) > 0.5 |
| 400 | ctx_form_change_share | share of rows with F[:,3] > 0.5 |

A one-page pile has no rows.

## Porting the features

The trees are the easy part. Feature parity is where a port can drift. Things that matter:

- Text is NFKC-normalized, and non-ASCII decimal digits are mapped to ASCII by Unicode value (`_text._norm`).
- Python `re` semantics: `\w`, `\d`, `\s` and `\b` are Unicode-aware; `str.isalpha`, `isdigit`, `isspace`,
  `isupper` and `isalnum` follow Python's Unicode tables (Python 3.12 produced the training features).
- Character trigrams are taken after removing all whitespace and lowercasing.
- `np.median`, float32 means of the image arrays, and `np.rint` (round half to even) in the tint table.
- Pillow's bilinear resize filters with a support that grows with the downscale factor; a plain bilinear sample
  gives different pixels.
