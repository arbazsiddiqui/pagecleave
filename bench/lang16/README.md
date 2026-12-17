# 15-language result

PageCleave's 15-language score (0.929 F1) is the mean over 16 test sets, with Chinese scored separately in simplified and traditional script. It uses 13 language configs of [PageCleave-Bench](https://huggingface.co/datasets/arbazsiddiqui/pagecleave-bench) plus three sets that dataset cannot host:

- Simplified Chinese: gov.cn ministry documents (8 stacks, 490 pages), fetched and rebuilt by `rebuild.py`.
- Dutch: OpenPSS SHORT and LONG test (107 stacks), from [nutrientdocs/openpss-mirror](https://huggingface.co/datasets/nutrientdocs/openpss-mirror).
- English: TABME++ test folders ([bevaya/TABMEpp](https://huggingface.co/datasets/bevaya/TABMEpp)) plus the PoliTax-Split test returns with no added noise ([Extend-AI/PoliTax-Split](https://huggingface.co/datasets/Extend-AI/PoliTax-Split)).

`links/*.jsonl` lists every page of those sets with its source and label. `predictions/` has PageCleave's predictions on all 16 test sets.

## Score

```bash
pip install datasets huggingface_hub pyarrow
python score.py --lang16 --pred predictions/pagecleave-fix2.lang16.json
```

This prints 0.9290 F1 and 0.9132 kappa, the published result. Labels for the three linked sets come from `links/` and the OpenPSS mirror, so scoring needs no rebuild. `predictions/pagecleave-tiny-v2.lang16.json` is the earlier build (0.9225 F1).

To score your own model, write `preds.json` as `{"<stream_id>": [1, 0, 0, 1, ...]}`, one value per page in page order, 1 where a new document starts.

## Rebuild the pages

Your model needs the pages of the linked sets. Tesseract with `eng` and `chi_sim` is needed for zh-Hans and PoliTax.

```bash
pip install pymupdf pillow numpy
mkdir -p rebuilt
python rebuild.py zh-Hans --links links/zh-Hans.jsonl --out rebuilt/zh-Hans.parquet
python rebuild.py openpss --links links/openpss.jsonl --out rebuilt/openpss.parquet
python rebuild.py tabme   --links links/tabme.jsonl   --out rebuilt/tabme.parquet
python rebuild.py politax --links links/politax.jsonl --out rebuilt/politax.parquet
python score.py --lang16 --pred preds.json --rebuilt rebuilt/
```

The output has the same columns as PageCleave-Bench. If pages are missing, extra or doubled, `rebuild.py` writes nothing and `score.py` refuses the set; `--allow-incomplete` overrides both. Pixel or OCR differences are counted in the `.report.json` next to each output and do not change any score.
