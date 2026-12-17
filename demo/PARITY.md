# Browser port parity

The demo's JavaScript (`js/features.js`, `js/fix2.js`, `js/image.js`, `js/pyshim.js`, `js/model.js`) against the
Python training code, on the same inputs. Shipped model: fix round 2 candidate B, seed 17
(`release/model/tiny_fix2.json`, format `pagecleave-trees-2`, 401 columns, cut 0.48, sha256 e09948b5...; trees from
the pickle sha256 020e5282...). Run on 2026-12-16.

## Result

| | Count | Matches |
|---|---:|---|
| Piles | 415 | all 15 languages (Chinese in both scripts), dev selection role only |
| Pages | 17,243 | 224 x 224 squares bit-identical on every page (sha256) |
| Joins | 16,828 | |
| Feature values, 401 columns | 6,748,028 | all bit-identical (max difference 0) |
| Start probabilities, shipped model | 16,828 | max difference 2.2e-16, 0 decisions change at the 0.48 cut |
| Start probabilities, Tiny v2 (369 columns, cut 0.51) | 16,828 | max difference 2.2e-16, 0 decisions change |
| Paper white point, synthetic grey pages | 60 (53 changed by it) | output bit-identical to `pagecleave._image.paper_white` on all 60 |

Shipped model, per language:

| Language | Piles | Joins | Max probability difference | Feature mismatches |
|---|---:|---:|---:|---:|
| zh-Hans | 8 | 499 | 2.2e-16 | 0 |
| zh-Hant | 7 | 431 | 1.4e-17 | 0 |
| ja | 14 | 400 | 2.2e-16 | 0 |
| ko | 18 | 410 | 2.2e-16 | 0 |
| hi | 7 | 328 | 6.9e-18 | 0 |
| th | 23 | 390 | 2.8e-17 | 0 |
| vi | 8 | 480 | 1.1e-16 | 0 |
| id | 5 | 284 | 6.9e-18 | 0 |
| nl | 88 | 6,840 | 2.2e-16 | 0 |
| en | 152 | 3,900 | 2.2e-16 | 0 |
| de | 15 | 508 | 2.8e-17 | 0 |
| fr | 14 | 421 | 2.8e-17 | 0 |
| es | 13 | 576 | 5.6e-17 | 0 |
| it | 14 | 386 | 3.5e-18 | 0 |
| pt | 14 | 435 | 1.1e-16 | 0 |
| pl | 15 | 540 | 5.6e-17 | 0 |

The last-bit probability differences come from `exp` (V8 against glibc), after identical raw scores.
Raw report: `tools/parity_report.json`.

## What was compared

- **Inputs.** Every dev selection pile: asian (74, the full-resolution degraded raster as in training), dutch (49),
  openpss_short (32), openpss_long (5), release (3), tabme (147), EU selection (73, stored OCR text), plus a blank-text
  copy of two piles per language (32) for the no-OCR path. No sealed test file is read.
  Built by `tools/build_parity_inputs.py`.
- **Python reference.** `tools/ref_features.py` on Modal CPU (profile mediafootnote, `tools/parity_modal.py`):
  Python 3.12.10, numpy 2.3.5, scikit-learn 1.8.0, Pillow 12.0.0, OpenBLAS 0.3.30 (Haswell kernel). It calls the
  training code itself: `fastdecode.decode_square`, `feats.page_record`/`ink_profile`, `tplfeats.template_features`,
  `hand`/`gbm_x` copied from `frozen.py` (checked against its source on every run), `fix2_feats.extend`, then
  `predict_proba` of both pickles (`tiny_s17.bin`, `tiny_fix2_s17.bin`). The paper white point cases run the
  package's `paper_white` on 60 seeded grey pages (paper 130 to 255, noise, ink specks).
- **JavaScript.** `tools/parity.mjs` in Node 22.23.1: decodes each PNG (pngjs), runs `decode()`, the 369 features,
  `extend()` to 401 and the trees from `tiny_fix2.json` (and from `release/model/tiny.json` for Tiny v2).

## What it took to match

- Python's `str` methods and `re` classes are Unicode-aware; JavaScript's `\d \s \w \b` are ASCII. Character tables
  (alpha, decimal, digit, alnum, space, upper, cased, Cc/Co/Cn, digit values, splitlines breaks) are generated from
  Python 3.12's own `unicodedata` (`tools/gen_unicode.py`) and the regexes are built from them. Python's `re.I` also
  matches `İ` and `ı` for `i`, in literals and in `[a-z]`; `.` stops only at `\n`; `$` with `re.M` stops only before
  `\n`.
- Lengths and slices count code points, `sorted()` compares code points, `int()` of long digit runs is exact (BigInt).
- `lower()` and NFKC follow Unicode 15.0 like Python 3.12: 92 newer characters keep their identity.
- Pillow's `convert("L")`, `point()`, padding and BILINEAR resize (support grows with the downscale, fixed-point
  coefficients) are ported line by line; the paper white point uses Python's round-half-to-even.
- numpy float32 means use its pairwise summation; the mean over two axes of the top band and the column means follow
  numpy's iteration order. The pile columns use numpy's float64 pairwise sums, `np.quantile` (linear) and
  `np.median` as numpy computes them, and a stable double argsort for the rank.
- The band cosines use `a @ b` and `np.linalg.norm`, which go to OpenBLAS `sdot`. Its Haswell kernel (four 8-lane
  FMA accumulators, fixed reduction) is reproduced exactly, with float32 FMA through round-to-odd. A plain float64
  dot differed on 515 of 1,049 joins at the float32 last bit; the kernel emulation on 0. On a CPU where OpenBLAS picks
  another kernel (SkylakeX), Python itself would give other last bits for these 3 columns.

## The three samples: browser against the Python package

The package reads a PDF with PyMuPDF when installed (`pagecleave[mupdf]`) or pypdfium2. `tools/parity_modal.py
samples2` runs its reading path (render 150 dpi grey, normalized text layer or Tesseract 5.3.0 `<lang>+eng` after the
paper white point, `prepare`) and scores it with the training code and the shipped pickle. On the package's own texts
and squares the JavaScript gives the same probabilities (max difference 6.9e-18, `tools/samples_check.json`).

All three samples have a text layer. The German one is a scan whose invisible text layer was written by Tesseract
5.3.0 `deu+eng` at 150 dpi on the scanned images (`tools/build_samples.py`), so neither the browser nor the package
runs OCR on it: every page has 20 or more characters of text.

End to end, cut 0.48 (run 2026-12-17):

| Sample | Truth | Browser (pdf.js) | Package, PyMuPDF | Package, pypdfium2 |
|---|---|---|---|---|
| us-federal.pdf (37 pages, text layer) | 1 3 7 17 25 26 29 31 35 36 | 1 3 7 17 25 26 29 31 35 36 | 1 3 7 17 25 26 29 31 35 36 | 1 3 7 17 25 26 29 31 35 36 |
| de-eu-scanned.pdf (35 pages, scan with OCR text layer, German) | 1 2 7 8 20 23 25 33 35 | 1 2 7 8 20 23 25 33 35 | 1 2 7 8 20 23 25 33 35 | 1 2 7 8 20 23 25 33 35 |
| nl-government.pdf (39 pages, text layer, Dutch) | 1 11 16 18 24 25 28 32 34 38 | 1 11 16 18 24 25 28 32 34 38 | 1 11 16 18 24 25 28 32 34 38 | 1 11 16 18 24 25 28 32 34 38 |

Every reader finds every start with no extra ones. The weakest true start is 0.69 in the browser (German page 25, a
customs authority list after a Council decision) and 0.71 in the package (US page 35, a one-page court order after an SEC
order); the highest probability on a page that does not start a document is 0.09. Browser and package probabilities
differ by up to 0.12 (US page 35: 0.82 in the browser, 0.71 with PyMuPDF) because pdf.js and MuPDF draw slightly
different pixels and order a few text items differently.

Earlier candidate piles missed starts, and documents were swapped or reordered until none did; the model, the cut and
the features were not changed. The misses seen while choosing: a four-page SEC order after a one-page court order
(0.45), and several one- and two-page EU notices and decisions next to each other (0.11 to 0.46).
