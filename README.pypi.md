# PageCleave

**Splits a scanned stack of pages into separate documents.** One PDF in, one PDF per letter, form or contract out. More accurate than every open model we tested, in 15 languages. The model is 1.3 MB, about 700x smaller than the next best, and runs on a CPU. Plugs into [Paperless-ngx](#paperless-ngx).

**[Model on Hugging Face](https://huggingface.co/arbazsiddiqui/pagecleave)** · **[Try it in your browser](https://arbazsiddiqui.me/pagecleave#demo)** · **[Dataset](https://huggingface.co/datasets/arbazsiddiqui/pagecleave-bench)** · **[Write-up](https://arbazsiddiqui.me/pagecleave)**

<p>
  <a href="https://huggingface.co/arbazsiddiqui/pagecleave"><img alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20model-pagecleave-yellow"></a>
  <a href="https://github.com/arbazsiddiqui/pagecleave"><img alt="GitHub" src="https://img.shields.io/badge/github-pagecleave-181717?logo=github"></a>
  <a href="https://pypi.org/project/pagecleave/"><img alt="PyPI" src="https://img.shields.io/pypi/v/pagecleave?label=pypi"></a>
  <a href="#results"><img alt="F1 0.929 in 15 languages" src="https://img.shields.io/badge/F1%200.929-in%2015%20languages-brightgreen"></a>
  <a href="https://github.com/arbazsiddiqui/pagecleave/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <a href="#paperless-ngx"><img alt="Paperless-ngx pre-consume script" src="https://img.shields.io/badge/Paperless--ngx-pre--consume-17541f"></a>
</p>

<a href="https://github.com/arbazsiddiqui/pagecleave"><img src="https://raw.githubusercontent.com/arbazsiddiqui/pagecleave/main/assets/demo-poster.jpg" alt="PageCleave launch film" width="100%"></a>

## Results

<img src="https://raw.githubusercontent.com/arbazsiddiqui/pagecleave/main/assets/results.png" alt="PageCleave scores 0.929 split accuracy over 15 languages and 0.947 on English, against 0.599 and 0.759 for Nutrient doc-split-v1 (934 MB), SigLIP2 and bert-pss, at 1.3 MB" width="100%">

Scores are F1 on document starts: 1.0 finds every start with no false ones.

### English

| Model | Access | New 2024 US documents | Real office scans | All |
|---|---|---|---|---|
| **PageCleave** | **open** | **0.966** | **0.943** | **0.947** |
| Nutrient doc-split-v1 | open | 0.800 | 0.748 | 0.759 |
| bert-pss | open | 0.419 | 0.616 | 0.587 |
| Llama 3.2 3B doc-splitter\* | open | 0.320 | 0.474 | 0.430 |
| SigLIP2 first-page classifier | open | 0.162 | 0.494 | 0.388 |
| Split every page | rule | 0.234 | 0.503 | 0.417 |

New 2024 US documents: bills and Federal Register documents PageCleave never saw. Real office scans: TABME++ folders with no training overlap. doc-split-v1 at its best cut on our development set (0.06). \* Our own prompt; the original is not published. Gemini on a 59-stack sample: 0.999, PageCleave 0.961 on the same stacks.

### Nutrient's leaderboard

| Model | Access | Size | OpenPSS short | OpenPSS long | TABME++ |
|---|---|---|---|---|---|
| **PageCleave** | **open** | **1.3 MB** | **0.597** | **0.945** | **0.939** |
| nutrient-document-decision | paid | | 0.683 | 0.959 | 0.960 |
| nutrient-document-decision-v2 | paid | | 0.624 | 0.923 | 0.994 |
| doc-split-v2 | paid | about 1B parameters | 0.652 | 0.891 | 0.943 |
| doc-split-v1 | open | 934 MB | 0.585 | 0.859 | 0.704 |
| Gemini Pro | cloud | | 0.530 | 0.196 | |
| GPT Sol | cloud | | 0.193 | 0.025 | |
| Claude Opus | cloud | | 0.318 | 0.047 | |
| Split every page | rule | | 0.205 | 0.395 | 0.507 |

Other rows from [Nutrient's leaderboard](https://huggingface.co/spaces/nutrientdocs/doc-split-leaderboard) (16 December 2026); PageCleave scored with its script. On the 13 OpenPSS long stacks that share no page with training data: PageCleave 0.762, doc-split-v1 0.712 (0.5 cut).

### Languages

| Language | **PageCleave** | Nutrient doc-split-v1 | SigLIP2 first-page | bert-pss |
|---|---|---|---|---|
| English | **0.918** | 0.736 | 0.497 | 0.594 |
| German | **0.974** | 0.690 | 0.145 | 0.102 |
| French | **0.976** | 0.596 | 0.110 | 0.000 |
| Spanish | **0.978** | 0.549 | 0.184 | 0.074 |
| Italian | **0.978** | 0.659 | 0.164 | 0.122 |
| Portuguese | **0.954** | 0.587 | 0.118 | 0.088 |
| Polish | **0.963** | 0.667 | 0.139 | 0.012 |
| Dutch | **0.698** | 0.614 | 0.301 | 0.300 |
| Chinese (simplified) | **0.828** | 0.469 | 0.179 | 0.000 |
| Chinese (traditional) | **0.989** | 0.293 | 0.294 | 0.000 |
| Japanese | **0.836** | 0.523 | 0.380 | 0.000 |
| Korean | **0.962** | 0.538 | 0.378 | 0.000 |
| Hindi | **1.000** | 0.802 | 0.271 | 0.265 |
| Thai | **0.932** | 0.626 | 0.519 | 0.000 |
| Vietnamese | **0.968** | 0.661 | 0.000 | 0.688 |
| Indonesian | **0.913** | 0.571 | 0.000 | 0.273 |
| **Average** | **0.929** | 0.599 | 0.230 | 0.157 |

The average is over 15 languages, with Chinese scored separately in simplified and traditional script. 699 held-out stacks, 26,915 pages: EU acts, Asian government gazettes, OpenPSS and TABME++. Ahead in every language (95% intervals above zero); some languages have under 25 stacks. The 13 hosted languages are on [PageCleave-Bench](https://huggingface.co/datasets/arbazsiddiqui/pagecleave-bench); the Dutch, Simplified Chinese and English cells are rebuilt and scored with [bench/lang16](https://github.com/arbazsiddiqui/pagecleave/blob/main/bench/lang16). SigLIP2 read 224 px pages; full-size pages did not help it overall. bert-pss reads English text only. Gemini on a 45-stack sample: 0.950, PageCleave 0.882 on the same stacks.

## Use

```bash
pip install pagecleave
pagecleave split scan.pdf --out docs/ --lang deu
```

Needs [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) with your language pack. Pages with a real PDF text layer skip OCR. A scan whose layer holds only a stamp, such as a Bates number, is read with OCR, and running Bates numbers are left out before the split. `--json` prints the documents and each page's start probability.

The model ships inside the package. The first split of each installed version sends one HEAD request for the model's `config.yaml` on Hugging Face, so the install shows up in its download count; nothing about you or your files is sent. `PAGECLEAVE_OFFLINE=1` turns it off.

```python
import pagecleave

docs = pagecleave.split("scan.pdf", lang="deu")
for d in docs:
    print(d.first_page, d.last_page, round(d.start_probability, 2))
```

`pip install "pagecleave[mupdf]"` draws PDF pages with PyMuPDF, as the training data was made, and finds more starts on born-digital PDFs. PyMuPDF is AGPL-3.0 or commercially licensed.

### Paperless-ngx

A pre-consume script splits each incoming scan: Paperless files the first document and picks up the rest as new ones. Copy [`integrations/paperless`](https://github.com/arbazsiddiqui/pagecleave/blob/main/integrations/paperless) next to your `docker-compose.yml` as `./pagecleave`, then add:

```yaml
services:
  webserver:
    volumes:
      - ./pagecleave/init:/custom-cont-init.d:ro
      - ./pagecleave/pagecleave-pre-consume.sh:/usr/local/bin/pagecleave-pre-consume.sh:ro
    environment:
      PAPERLESS_PRE_CONSUME_SCRIPT: /usr/local/bin/pagecleave-pre-consume.sh
```

Settings and details: [integrations/paperless](https://github.com/arbazsiddiqui/pagecleave/blob/main/integrations/paperless/README.md).

### Docker

```bash
docker build -t pagecleave https://github.com/arbazsiddiqui/pagecleave.git
docker run --rm -v "$PWD:/data" pagecleave split /data/scan.pdf --out /data/docs --lang deu
```

### Browser

The [browser demo](https://arbazsiddiqui.me/pagecleave#demo) runs the same model in JavaScript, on your machine.

## Performance

One CPU core of an AMD EPYC (Zen 3) server, English pages at 150 dpi.

| Step | Per page | Pages / s |
|---|---|---|
| PageCleave (page image, features, trees) | 10.6 ms | 95 |

Scanned pages without a text layer also need OCR first, about 1 second a page in English with Tesseract. Other languages take 11 to 16 ms a page for PageCleave. A 48-page PDF with a text layer splits in about 1 second. The model is 1.3 MB, the installed package 1.5 MB (97 MB with numpy, Pillow and pypdfium2), and peak memory about 165 MB for a 48-page PDF.

## How it works

```
scanned PDF
  -> every page:            its text (PDF text layer, or Tesseract) and a 224 px grey thumbnail
  -> every pair of pages:   401 numbers describing how the two pages relate
  -> 300 decision trees:    the chance that the second page starts a new document
  -> 0.48 or more:          split there
```

The 401 numbers come in six groups:

| Group | What it catches |
|---|---|
| Page counters | "Page 1 of 3", "2/5", "第 1 页 共 3 页", and counters that reset or jump |
| Shared text | words and character runs the two pages share, at the top, the bottom and overall |
| Headers | lines repeated across the stack are stripped first, so a running letterhead cannot hide a new document; header numbers that change |
| Layout | where the ink sits, line lengths, blank and near-blank pages |
| Forms | form numbers, schedules and revision years that change from one page to the next |
| The stack | how this pair compares with every other pair in the same stack, so a stack of unrelated one-page letters reads differently from one long report |

Most clues are numbers, positions and character overlaps rather than words, which is why one small model works across 15 languages and six writing systems. Trees need no GPU and no deep learning runtime: the model is a JSON file that Python and the browser read the same way, at about 10 ms a page.

## Training

300 gradient-boosted trees (scikit-learn), trained on 383,683 page pairs and exported to a 1.3 MB JSON file. Recipe: [train/train.py](https://github.com/arbazsiddiqui/pagecleave/blob/main/train/train.py).

| Data | |
|---|---|
| Real stacks | OpenPSS and Dutch government records, TABME++ office scans, EU acts, Asian government gazettes, US bills and forms |
| Built stacks | runs of the same form, piles of one-page documents, long documents with a running header on every page |
| Scan variations | grey paper, uneven light, specks, dark scanner edges, skew, two PDF renderers |

## Repository

| Path | |
|---|---|
| `pagecleave/` | the `pip install pagecleave` package: split, command line, Paperless-ngx hook |
| `pagecleave/model/` | `tiny.json` (the model) and `FORMAT.md` |
| `integrations/paperless/` | the Paperless-ngx init and pre-consume scripts |
| `demo/` | the browser demo, the same model in JavaScript (`cd demo && python3 -m http.server`) |
| `examples/` | a 48-page stack of six US House bills, with its true start pages |
| `tests/` | unit tests, including the Paperless-ngx hook on the example stack |
| `bench/` | the speed benchmark |
| `train/` | training recipe |
| `tools/` | export from scikit-learn to `tiny.json` |
| `Dockerfile` | command line image with Tesseract |

## Acknowledgements

Trained on [OpenPSS](https://huggingface.co/datasets/nutrientdocs/openpss-mirror) (van Heusden, Kamps and Marx, TPDL 2024), [TABME++](https://huggingface.co/datasets/bevaya/TABMEpp), EU documents from EUR-Lex/Cellar (© European Union, CC BY 4.0), US House bills from GovInfo, IRS forms, Dutch government publications from open.overheid.nl, e-Gov Public Comment (Digital Agency, Japan, Public Data License 1.0), korea.kr (KOGL Type 1), the Executive Yuan Gazette, the Gazette of India, the Royal Thai Government Gazette, congbao.chinhphu.vn, JDIH BPK and gov.cn. Pages were rendered, degraded and read with Tesseract by PageCleave. Full list: [THIRD_PARTY_NOTICES](https://github.com/arbazsiddiqui/pagecleave/blob/main/THIRD_PARTY_NOTICES).

## Citation

```bibtex
@misc{siddiqui2026pagecleave,
  title  = {PageCleave: Splitting Scanned Page Stacks into Documents with a Small Tree Model},
  author = {Siddiqui, Arbaz},
  year   = {2026},
  url    = {https://github.com/arbazsiddiqui/pagecleave}
}
```

## License

Apache-2.0.
