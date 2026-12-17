"""Score the PageCleave 15-language result.

The 16 test sets (15 languages, with Chinese scored separately in simplified and traditional script) are 13 configs of the PageCleave-Bench dataset (arbazsiddiqui/pagecleave-bench on Hugging Face) plus
three sets that cannot be hosted there: Simplified Chinese (gov.cn), Dutch (OpenPSS SHORT and LONG test) and English
(TABME++ test folders plus the PoliTax-Split test returns with no added noise). Their labels are in links/*.jsonl and
the OpenPSS mirror; rebuild.py fetches their pages.

The rule is the one used by the Nutrient doc-split leaderboard:
- A prediction is one 0 or 1 per page, 1 meaning "this page starts a new document".
- The first page of every stream always starts a document, so it is left out of every count.
- True and false positives and negatives are added up over every other page of every stream in a language.
- Boundary F1 and Cohen's kappa come from that one pooled table. The 15-language score is the plain mean over the
  16 test sets.

Usage:
  python score.py --lang16 --pred predictions/pagecleave-fix2.lang16.json
  python score.py --lang16 --pred preds.json --rebuilt rebuilt/   # gold for the linked sets from rebuild.py output
  preds.json = {"<stream_id>": [1, 0, 0, 1, ...], ...}             # one value per page, in page order
"""
import argparse
import json
import os
from collections import Counter, defaultdict

REPO = "arbazsiddiqui/pagecleave-bench"
HERE = os.path.dirname(os.path.abspath(__file__))
LINKS = os.path.join(HERE, "links")
LANG16 = ["zh-Hans", "zh-Hant", "ja", "ko", "hi", "th", "vi", "id", "nl", "en", "de", "fr", "es", "it", "pt", "pl"]
HOSTED = ["zh-Hant", "ja", "ko", "hi", "th", "vi", "id", "de", "fr", "es", "it", "pt", "pl"]
# The track each language counts. Other tracks (real scans in a degraded language, the harsh-noise stress piles) are
# reported on their own.
PRIMARY = {"zh-Hans": {"degraded"}, "zh-Hant": {"degraded"}, "ja": {"degraded"}, "ko": {"degraded"},
           "hi": {"degraded"}, "th": {"degraded"}, "vi": {"degraded"}, "id": {"real_scan"}}


def counts(gold, pred):
    """gold, pred: lists of 0/1 for one stream. Page 1 is skipped; a short prediction counts as 'no start'."""
    pred = list(pred)[: len(gold)] + [0] * max(0, len(gold) - len(pred))
    tp = fp = fn = tn = 0
    for g, p in zip(gold[1:], pred[1:]):
        g, p = int(g), int(bool(p))
        tp += g and p
        fp += p and not g
        fn += g and not p
        tn += not g and not p
    return tp, fp, fn, tn


def summary(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    if n:
        po = (tp + tn) / n
        pe = ((tp + fp) / n) * ((tp + fn) / n) + ((fn + tn) / n) * ((fp + tn) / n)
        kappa = (po - pe) / (1 - pe) if 1 - pe > 1e-12 else 0.0
    else:
        kappa = 0.0
    return {"f1": f1, "kappa": kappa, "precision": precision, "recall": recall, "internal_pages": n}


def score_streams(gold_streams, preds):
    total = [0, 0, 0, 0]
    perfect = 0
    for sid, gold in gold_streams.items():
        c = counts(gold, preds.get(sid, [1]))
        total = [a + b for a, b in zip(total, c)]
        perfect += c[1] == 0 and c[2] == 0
    out = summary(*total)
    out["streams"] = len(gold_streams)
    out["perfect_streams"] = perfect / len(gold_streams) if gold_streams else 0.0
    return out


def _gold(rows, keep):
    pages = defaultdict(list)
    for sid, i, y, track in rows:
        if keep(track):
            pages[sid].append((i, int(y)))
    return {sid: [y for _, y in sorted(v)] for sid, v in pages.items()}


def _keep(lang):
    return lambda t: t != "stress" and (lang not in PRIMARY or t in PRIMARY[lang])


def gold_hosted(config, repo=REPO):
    from datasets import load_dataset
    ds = load_dataset(repo, config, split="test", columns=["stream_id", "page_index", "is_first_page", "track"])
    return _gold(zip(ds["stream_id"], ds["page_index"], ds["is_first_page"], ds["track"]), _keep(config))


def _links(name):
    return [json.loads(l) for l in open(os.path.join(LINKS, f"{name}.jsonl"), encoding="utf-8") if l.strip()]


def _parquet_rows(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["stream_id", "page_index", "is_first_page", "track"])
    return zip(*(t.column(c).to_pylist() for c in ("stream_id", "page_index", "is_first_page", "track")))


def gold_openpss():
    """Dutch: the kept OpenPSS SHORT and LONG test streams, labels read from the mirror, positions ranked from 0."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    keep = {(l["config"], l["stream_id"]) for l in _links("openpss")}
    fs = HfFileSystem()
    pages = defaultdict(list)
    for cfg in ("SHORT", "LONG"):
        with fs.open(f"datasets/nutrientdocs/openpss-mirror/{cfg}/test-00000-of-00001.parquet", "rb") as f:
            t = pq.read_table(f, columns=["stream_id", "position", "label"])
        for sid, pos, y in zip(*(t.column(c).to_pylist() for c in ("stream_id", "position", "label"))):
            if (cfg, sid) in keep:
                pages[sid].append((pos, int(y)))
    return {sid: [y for _, y in sorted(v)] for sid, v in pages.items()}


def check_rebuilt(name, rebuilt, allow_incomplete=False):
    """Missing, unexpected or duplicated pages in a rebuilt parquet stop scoring unless allow_incomplete is set."""
    links = _links(name)
    want = ({(l["stream_id"], i) for l in links for i in range(l["pages"])} if name == "openpss"
            else {(l["stream_id"], l["page_index"]) for l in links})
    got = Counter((sid, i) for sid, i, _, _ in _parquet_rows(os.path.join(rebuilt, f"{name}.parquet")))
    missing, extra = sorted(want - set(got)), sorted(set(got) - want)
    dup = sorted(k for k, n in got.items() if n > 1)
    if missing or extra or dup:
        msg = (f"{name}.parquet is incomplete: {len(missing)} of {len(want)} pages missing, {len(extra)} unexpected, "
               f"{len(dup)} duplicated. First missing: " + ", ".join(f"{s} page {i}" for s, i in missing[:10]))
        if not allow_incomplete:
            raise SystemExit(msg + "\nRebuild it, or pass --allow-incomplete to score what is there.")
        print("WARNING: " + msg)


def gold_linked(lang, rebuilt=None):
    """zh-Hans, nl and en. en = TABME++ plus the PoliTax returns without added noise (track real_scan)."""
    if lang == "nl":
        if rebuilt:
            return _gold(_parquet_rows(os.path.join(rebuilt, "openpss.parquet")), lambda t: True)
        return gold_openpss()
    if lang == "zh-Hans":
        rows = (_parquet_rows(os.path.join(rebuilt, "zh-Hans.parquet")) if rebuilt else
                ((l["stream_id"], l["page_index"], l["is_first_page"], l["track"]) for l in _links("zh-Hans")))
        return _gold(rows, _keep("zh-Hans"))
    if lang == "en":
        gold = {}
        for name, keep in (("tabme", lambda t: True), ("politax", lambda t: t == "real_scan")):
            rows = (_parquet_rows(os.path.join(rebuilt, f"{name}.parquet")) if rebuilt else
                    ((l["stream_id"], l["page_index"], l["is_first_page"], l["track"]) for l in _links(name)))
            gold.update(_gold(rows, keep))
        return gold
    raise ValueError(lang)


def load_preds(path):
    """Accepts plain stream ids or '<cut>:<stream id>' keys."""
    return {k.split(":", 1)[1] if ":" in k else k: v for k, v in json.load(open(path)).items()}


def lang16(preds, repo=REPO, rebuilt=None, allow_incomplete=False):
    if rebuilt:
        for name in ("zh-Hans", "openpss", "tabme", "politax"):
            check_rebuilt(name, rebuilt, allow_incomplete)
    rows = {}
    for lang in LANG16:
        gold = gold_hosted(lang, repo) if lang in HOSTED else gold_linked(lang, rebuilt)
        rows[lang] = score_streams(gold, preds)
    macro = {k: sum(rows[l][k] for l in LANG16) / len(LANG16) for k in ("f1", "kappa", "perfect_streams")}
    return rows, macro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--lang16", action="store_true", help="score all 16 test sets (the only mode; kept for clarity)")
    ap.add_argument("--rebuilt", help="folder with rebuild.py output: zh-Hans, openpss, tabme and politax .parquet")
    ap.add_argument("--repo", default=REPO, help="dataset id, or a local copy of it")
    ap.add_argument("--allow-incomplete", action="store_true", help="score a rebuild that is missing pages")
    a = ap.parse_args()
    rows, macro = lang16(load_preds(a.pred), a.repo, a.rebuilt, a.allow_incomplete)
    for c, r in rows.items():
        print(f"{c:8s} F1 {r['f1']:.4f}  kappa {r['kappa']:.4f}  perfect {r['perfect_streams']:.3f}  "
              f"streams {r['streams']}  internal pages {r['internal_pages']}")
    print(f"15-language mean (16 test sets): F1 {macro['f1']:.4f}  kappa {macro['kappa']:.4f}  perfect {macro['perfect_streams']:.3f}")


if __name__ == "__main__":
    main()
