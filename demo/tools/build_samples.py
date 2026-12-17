"""Bundled sample piles for the demo: real public documents, nearly all from November and December 2026, joined into
one PDF each. None of them is in PageCleave's training, dev or test data: check_fresh below compares every URL, sha256
and document ID with the data manifests.
  us-federal.pdf      10 US federal documents with their text layer (IRS forms, House bills, Federal Register
                      documents, Federal Circuit decisions)
  de-eu-scanned.pdf   9 German EU documents as a scan with the OCR text layer a scanner adds: each page rendered at
                      150 dpi, put through the corpus scanner simulation, then read by Tesseract 5.3.0 deu+eng at
                      150 dpi (the package's OCR), which writes the image and an invisible text layer. Built on
                      Modal CPU.
  nl-government.pdf   10 Dutch government documents with their text layer (letters to parliament, answers to
                      parliamentary questions, a decision memo, municipal and national gazette notices)
Writes release/demo/samples/{*.pdf, samples.json, SOURCES.md}; run tools/sample_thumbs.py after it.
  MODAL_PROFILE=$(modal-budget --pick) modal run release/demo/tools/build_samples.py
"""
import hashlib
import json
import os
import re
import sys
import urllib.request

import modal

P = "/Users/arbaz/aiResearch/pagecleave"
OUT = f"{P}/release/demo/samples"
CACHE = f"{P}/release/demo/tools/cache"
UA = "Mozilla/5.0 (compatible; pagecleave-demo-samples)"

IRS = "IRS forms: Internal Revenue Service"
SAMPLES = [
    {"file": "us-federal.pdf", "title": "US federal paperwork", "lang": "eng", "kind": "text", "label": "English",
     "docs": [
         ("https://www.irs.gov/pub/irs-pdf/fss4.pdf",
          "99ab6c63f717b1b99fa12e40f83b3658516526f2dfaf260304be0484afc4da84",
          "IRS Form SS-4, Application for Employer Identification Number (Rev. December 2026)", "us"),
         ("https://www.govinfo.gov/content/pkg/BILLS-119hr7298ih/pdf/BILLS-119hr7298ih.pdf",
          "aca117492e9eb3d8b26290d07405f34b76d68abb3c6b39911057c356d9845f0b",
          "H.R. 7298, 119th Congress, introduced January 30, 2026", "us"),
         ("https://public-inspection.federalregister.gov/2026-25534.pdf",
          "46dd0fc47367703233d89fdddd2020df7af6d440b182adb96e40090be673998a",
          "HUD notice: Section 8 Housing Assistance Payments Program, Annual Adjustment Factors, Fiscal Year 2027 "
          "(FR Doc. 2026-25534)", "us"),
         ("https://www.cafc.uscourts.gov/opinions-orders/25-1342.OPINION.12-14-2026_2799938.pdf",
          "139de4e1a530465d40ba92b5b37b1517677fef9c894bd1a6fe7a8e30662ab02e",
          "Federal Circuit opinion, University of Massachusetts v. Forte Biosciences, No. 2025-1342, December 14, 2026",
          "us"),
         ("https://www.irs.gov/pub/irs-pdf/f9465.pdf",
          "2c1253f4902d2ae20a3041d04b64e206f618cbd9d4500ae0aa3d859fc063191a",
          "IRS Form 9465, Payment Plan Request (Rev. December 2026)", "us"),
         ("https://public-inspection.federalregister.gov/2026-25614.pdf",
          "d4838699e2092f9bd3c863f7acdcfbb4b366640396bda5965fff3b717b1f8af7",
          "U.S. Commission on Civil Rights: Notice of Public Meeting of the Wisconsin Advisory Committee "
          "(FR Doc. 2026-25614)", "us"),
         ("https://www.govinfo.gov/content/pkg/BILLS-119hr7642ih/pdf/BILLS-119hr7642ih.pdf",
          "0a248259c22beff1485c173101fb28294c28549681775890f3a9b1b9ff4ce782",
          "H.R. 7642, 119th Congress, introduced February 23, 2026", "us"),
         ("https://public-inspection.federalregister.gov/2026-25599.pdf",
          "7118c29b6b4b44a7b3b477e880c1ff658090dafe7617d5d27f16599fdd681cc4",
          "SEC order approving the PCAOB budget and annual accounting support fee for 2027 (FR Doc. 2026-25599)", "us"),
         ("https://www.cafc.uscourts.gov/opinions-orders/26-1223.ORDER.12-15-2026_2800763.pdf",
          "3ca96bcc00d0967a4d9cd0e5ebaf73f98b4b8c6c4ab17408c27d7076b5424635",
          "Federal Circuit order, BTL Industries v. InMode, No. 2026-1223, December 15, 2026", "us"),
         ("https://www.irs.gov/pub/irs-pdf/f56.pdf",
          "ef82ec5a7dc8c11399103a6354820eb9d6fa75a019493a6bbb9a34aea96cd93f",
          "IRS Form 56, Notice Concerning Fiduciary Relationship (Rev. June 2026)", "us"),
     ]},
    {"file": "de-eu-scanned.pdf", "title": "EU documents, scanned", "lang": "deu", "kind": "scan",
     "label": "German · scanned, with OCR text",
     "docs": [
         ("http://publications.europa.eu/resource/cellar/88f40028-e227-11f1-aefc-01aa75ed71a1.0004.01/DOC_1",
          "247e22a752d6fcf0af63ab5dcaa3f3909f1d2671f7f42d40da12d87c472177e4",
          "Europäischer Rechnungshof, Sonderbericht 26/2026 (Bekanntmachung), CELEX 52026SA0026(01)", "eu"),
         ("http://publications.europa.eu/resource/cellar/a74679f2-e4c5-11f1-b745-01aa75ed71a1.0008.02/DOC_1",
          "72beeb326556c2dee8aba885b054ad790dd2b270eec60694463a048960b96223",
          "COM(2026) 642, Vorschlag für einen Durchführungsbeschluss des Rates (Ukraine-Fazilität, zehnte Tranche), "
          "CELEX 52026PC0642", "eu"),
         ("http://publications.europa.eu/resource/cellar/88529ef4-e6de-11f1-b745-01aa75ed71a1.0004.01/DOC_1",
          "b710b4ae231e3abbf8a6779a68d052eab3963b7cc724c38593c87836b1202953",
          "Euro-Wechselkurs, 20. November 2026 (C/2026/5576)", "eu"),
         ("http://publications.europa.eu/resource/cellar/3ebc8812-e3fd-11f1-b745-01aa75ed71a1.0001.04/DOC_1",
          "a30493c320363c540728d34146d60afe342839d420740cb0809ab14d1a4c0e66",
          "Urteil des Gerichtshofs (Vierte Kammer) vom 19. November 2026, LK gegen Firmenauskunft P.U.R. GmbH, "
          "CELEX 62025CJ0528", "eu"),
         ("http://publications.europa.eu/resource/cellar/e56c31d5-ec5e-11f1-b745-01aa75ed71a1.0004.01/DOC_1",
          "82c7f1fe13b38fb61ba687fb689a067671760dd49bdcf056fbf44263b84a1640",
          "Durchführungsverordnung (EU) 2026/2640 der Kommission vom 23. November 2026 zum Verbot der Fischerei auf "
          "Sandrochen, CELEX 32026R2640", "eu"),
         ("http://publications.europa.eu/resource/cellar/63c27b62-ef83-11f1-a9c0-01aa75ed71a1.0004.01/DOC_1",
          "1c8490c762721ce19907623b54d13513d86da909770b662d7ffb0c3cbd199618",
          "Beschluss (EU) 2026/2679 des Rates vom 30. November 2026 (Ausschuss der Regionen, Niederlande), "
          "CELEX 32026D2679", "eu"),
         ("http://publications.europa.eu/resource/cellar/b815f68e-f503-11f1-a9c0-01aa75ed71a1.0004.01/DOC_1",
          "2fce519214e4ee4a6c732fce788ed18a27774c8a885a2d7b0262de69c2bb6f0d",
          "Verbindliche Ursprungsauskunft, Liste der benannten Zollbehörden (C/2026/6511), CELEX 52026XC06511", "eu"),
         ("http://publications.europa.eu/resource/cellar/083ee37b-e93a-11f1-b745-01aa75ed71a1.0004.01/DOC_1",
          "945fb4225990da211efb13d92d3a15167c4e567fa3cd1d105b0a528c19cc2368",
          "Beschluss (EU) 2026/2638 der Europäischen Zentralbank vom 19. November 2026 (EZB/2026/30), "
          "CELEX 32026D2638", "eu"),
         ("http://publications.europa.eu/resource/cellar/ea4be7e8-ec5e-11f1-b745-01aa75ed71a1.0004.01/DOC_1",
          "7931f8920155f68cd24f4547b3f5dc347c7c383c93d28046e9b44f10b031dcd3",
          "Durchführungsverordnung (EU) 2026/2630 der Kommission vom 22. November 2026 zur Eintragung der "
          "geografischen Angabe „Salam Poiana Mărului“ (g.g.A.), CELEX 32026R2630", "eu"),
     ]},
    {"file": "nl-government.pdf", "title": "Dutch government mail", "lang": "nld", "kind": "text", "label": "Dutch",
     "docs": [
         ("https://open.overheid.nl/documenten/4482ae1d-5862-46b1-9916-ec1533da2e10/pdf",
          "908be86aec945feaa9d45fce072d70cadb0288345cf435934b7f4e6b5d93d9bb",
          "Kamerbrief Gezonde academische cultuur, ministerie van Onderwijs, Cultuur en Wetenschap, 16 december 2026",
          "nl"),
         ("https://zoek.officielebekendmakingen.nl/gmb-2026-555518.pdf",
          "e285a3013d36f97e74ed913f3a49646b6650fe4c1de4abddf3b0c8eb2443f063",
          "Gemeenteblad 2026, 555518: Verordening lijkbezorgingsrechten 2027, gemeente Reimerswaal", "nl"),
         ("https://open.overheid.nl/documenten/662b105f-5d2e-44f4-bc2e-1de64b9fc539/pdf",
          "9bbc4391ad9506902ef619ef1be318d99e94bd115c932f95fb78481048dbd722",
          "Kamerbrief Aanbieding Jaarplan 2027 Douane, ministerie van Financiën, 16 december 2026", "nl"),
         ("https://zoek.officielebekendmakingen.nl/ah-tk-20262027-706.pdf",
          "4388be5e6aa6907d9c16712e0610da2e7460855250c6b92f8338e3ead7bb2c8a",
          "Aanhangsel van de Handelingen 2026-2027, 706: antwoord op Kamervragen over smart-tv's", "nl"),
         ("https://open.overheid.nl/documenten/c35cb85e-1340-4943-8f47-3763bad40315/pdf",
          "b4d7c5fef6f72f1b21393d3b8b517b4c2c5861f09071c50230947a75847df5c3",
          "Uitstelbrief antwoorden op Kamervragen over verkeerszaken met fatbikes, ministerie van Infrastructuur en "
          "Waterstaat, 16 december 2026", "nl"),
         ("https://open.overheid.nl/documenten/860a2198-0c33-4194-9b88-bfdfe58207fc/pdf",
          "7c7e2159a52c4450b596f730aa18e69cde44efc2ab6b4941a08c4dbc37a2c07f",
          "Beslisnota bij Voortgangsbrief Toezeggingen 2026, ministerie van Infrastructuur en Waterstaat", "nl"),
         ("https://zoek.officielebekendmakingen.nl/gmb-2026-585663.pdf",
          "6e286b01760a3e37bc1b6cf4ff9415669c8f00c82547184c7aa51c27376dde65",
          "Gemeenteblad 2026, 585663: Verordening op de heffing en de invordering van retributies 2027, gemeente "
          "Loon op Zand", "nl"),
         ("https://open.overheid.nl/documenten/92cf5746-ae7d-4f36-b979-a517f6123aaa/pdf",
          "693a6295c0acac0a6b23e03ed1e32669b44fb2c0adef5d025a687be68fffc71d",
          "Kamerbrief bij KiM-onderzoek spoorgoederenvervoer, ministerie van Infrastructuur en Waterstaat, "
          "16 december 2026", "nl"),
         ("https://zoek.officielebekendmakingen.nl/stcrt-2026-43800.pdf",
          "2c3657ac6bb74be91fb99db168facb039752c9c27b86be7e4fd1e710215ef180",
          "Staatscourant 2026, 43800: Open Oproep Eigentijds Gebruik van Ambachten #5", "nl"),
         ("https://zoek.officielebekendmakingen.nl/ah-tk-20262027-730.pdf",
          "e3675799aa8972aa9614ce9e84d6d79678e78af373f5dc0ca680c99965f4a8fc",
          "Aanhangsel van de Handelingen 2026-2027, 730: antwoord op Kamervragen over cryptoactiva", "nl"),
     ]},
]
LICENCES = {
    "us": "US federal documents (IRS forms, GovInfo House bills, Federal Register public inspection documents, "
          "U.S. Court of Appeals for the Federal Circuit decisions): works of the US Government, public domain "
          "(17 U.S.C. 105).",
    "eu": "EU documents: © European Union, https://eur-lex.europa.eu and the Publications Office of the European "
          "Union. Reuse is authorised under Commission Decision 2011/833/EU. The German sample was turned into a scan "
          "(grey, slightly tilted and blurred, saved as JPEG) with the OCR text layer a scanner adds; the documents "
          "are otherwise unchanged.",
    "nl": "Dutch government documents from open.overheid.nl and officielebekendmakingen.nl: decisions, regulations "
          "and gazette notices carry no copyright (Auteurswet article 11); letters to parliament, answers to "
          "parliamentary questions and memos made public by a public authority may be republished unless copyright "
          "is expressly reserved (article 15b), and none of these ten reserves it.",
}

# the medium profile of the EU corpus scanner simulation (scripts/eu/build.py noise_profile), as the old sample
PROFILE = dict(angle_base=0.6, contrast=1.08, brightness=0.97, blur=0.6, jpeg_q=60)
JPEG_Q = 70

scan_img = (modal.Image.debian_slim(python_version="3.12")
            .apt_install("tesseract-ocr", "tesseract-ocr-eng", "tesseract-ocr-deu")
            .pip_install("pymupdf==2.2", "pillow==12.0.0", "numpy==2.3.5")
            .add_local_file(f"{P}/scripts/release/common.py", "/common/common.py")
            .add_local_dir(f"{P}/release/repo/pagecleave", "/pkg/pagecleave", ignore=["__pycache__/**"]))
app = modal.App("pagecleave-demo-samples")


@app.function(image=scan_img, cpu=8.0, memory=8192, timeout=1800)
def scan(docs: list, lang: str) -> dict:
    """{sha256: PDF bytes}: each document's pages as a grey 150 dpi scan (scripts/release/common.scan_noise, with a
    generator seeded from the document's sha256), then Tesseract `-l <lang>+eng --dpi 150 --psm 3` writes a PDF page
    with that JPEG and an invisible text layer, the way a scanner's searchable PDF is made. The paper is already
    white after scan_noise, so the package's paper white point leaves the image unchanged (asserted) and Tesseract
    reads what the package would read."""
    import io
    import os
    import random
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    sys.path[:0] = ["/common", "/pkg"]
    import pymupdf
    from PIL import Image
    from common import scan_noise
    from pagecleave._image import paper_white
    pages = []
    for sha, data in docs:
        rng = random.Random(int(sha[:8], 16))
        for page in pymupdf.open(stream=data, filetype="pdf"):
            pix = page.get_pixmap(dpi=150, colorspace=pymupdf.csGRAY)
            im = scan_noise(Image.frombytes("L", (pix.width, pix.height), pix.samples), PROFILE, rng)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=JPEG_Q, dpi=(150, 150))
            jpg = buf.getvalue()
            g = Image.open(io.BytesIO(jpg)).convert("L")
            assert paper_white(g).tobytes() == g.tobytes()
            pages.append((sha, jpg))
    print(f"[scan] {len(pages)} pages rendered and scanned", flush=True)
    done = [0]

    def ocr(i):
        with tempfile.TemporaryDirectory() as d:
            open(f"{d}/p.jpg", "wb").write(pages[i][1])
            subprocess.run(["tesseract", f"{d}/p.jpg", f"{d}/out", "-l", f"{lang}+eng", "--dpi", "150", "--psm", "3",
                            "pdf"], check=True, capture_output=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"})
            out = open(f"{d}/out.pdf", "rb").read()
        done[0] += 1
        print(f"[ocr {done[0]}/{len(pages)}]", flush=True)
        return out

    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(ocr, range(len(pages))))
    res = {sha: pymupdf.open() for sha, _ in docs}
    for (sha, _), o in zip(pages, outs):
        res[sha].insert_pdf(pymupdf.open(stream=o, filetype="pdf"))
    version = subprocess.run(["tesseract", "--version"], capture_output=True, text=True).stdout.split("\n")[0]
    return {"tesseract": version, "pdfs": {sha: doc.tobytes(garbage=4, deflate=True) for sha, doc in res.items()}}


def scanned(docs, lang):
    """Scanned copies of [(sha256, bytes)], cached in tools/cache/scan/ (the cache is not needed to rebuild)."""
    os.makedirs(f"{CACHE}/scan", exist_ok=True)
    path = lambda sha: f"{CACHE}/scan/{sha}-{lang}-q{JPEG_Q}.pdf"
    todo = [(sha, d) for sha, d in docs if not os.path.exists(path(sha))]
    if todo:
        r = scan.remote(todo, lang)
        for sha, pdf in r["pdfs"].items():
            open(path(sha), "wb").write(pdf)
        open(f"{CACHE}/scan/tesseract.txt", "w").write(r["tesseract"])
    return [open(path(sha), "rb").read() for sha, _ in docs], open(f"{CACHE}/scan/tesseract.txt").read()


def fetch(url, sha):
    path = f"{CACHE}/{sha}.pdf"
    if not os.path.exists(path):
        data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60).read()
        open(path, "wb").write(data)
    data = open(path, "rb").read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit(f"sha256 mismatch for {url}")
    return data


def check_fresh():
    """No sample document may be in PageCleave's data: compare URL (query string dropped), sha256 and document ID with
    every data manifest, and the Dutch candidate list. Returns the lines for SOURCES.md."""
    def rows(path):
        return [json.loads(l) for l in open(path) if l.strip()]
    seen = {"url": set(), "sha": set(), "id": set()}
    sources = {"release_data/manifest.jsonl": "doc_id", "fresh_data/manifest.jsonl": "doc_id",
               "eu_data/manifest.jsonl": "celex", "asian_data/manifest.jsonl": "doc_key",
               "dutch_data/manifest.jsonl": "id", "dutch_data/candidates.jsonl": "id"}
    count = {}
    for f, key in sources.items():
        rs = rows(f"{P}/{f}")
        count[f] = len(rs)
        for r in rs:
            seen["url"].add((r.get("url") or "").split("?")[0])
            seen["sha"].add(r.get("sha256"))
            i = r.get(key) or ""
            seen["id"] |= {i, i.split("/")[-1], i.split("/")[-1].split("--")[0], re.sub(r"_\d+$", "", i)}
    hits = []
    for s in SAMPLES:
        for url, sha, title, _ in s["docs"]:
            ids = {url.rsplit("/", 1)[-1].removesuffix(".pdf"), url.split("/")[-2] if url.endswith("/pdf") else ""}
            ids |= {w.strip("(),") for w in title.split() if w.startswith(("3", "5", "6")) and len(w) >= 10}
            if url in seen["url"] or sha in seen["sha"] or ids & (seen["id"] - {""}):
                hits.append(url)
    if hits:
        raise SystemExit(f"in PageCleave data: {hits}")
    print("[fresh] no overlap with", ", ".join(f"{f} ({n} rows)" for f, n in count.items()), flush=True)
    return count


@app.local_entrypoint()
def main():
    import pymupdf
    os.makedirs(CACHE, exist_ok=True)
    count = check_fresh()
    meta, tess = [], None
    lines = ["# Sample sources", "",
             "Each sample is a pile of real public documents, nearly all from November and December 2026, joined into "
             "one PDF. "
             "None of them is in PageCleave's training, dev or test data: every URL, sha256 and document ID was "
             "checked against " + ", ".join(f"`{f}`" for f in count) + " (`tools/build_samples.py`, `check_fresh`).",
             ""]
    for s in SAMPLES:
        datas = [fetch(url, sha) for url, sha, _, _ in s["docs"]]
        lens = [len(pymupdf.open(stream=d, filetype="pdf")) for d in datas]
        if s["kind"] == "scan":
            datas, tess = scanned([(sha, d) for (_, sha, _, _), d in zip(s["docs"], datas)], s["lang"])
        pile = pymupdf.open()
        for d in datas:
            pile.insert_pdf(pymupdf.open(stream=d, filetype="pdf"))
        assert len(pile) == sum(lens), (len(pile), lens)
        pile.set_metadata({"title": s["file"], "producer": "PageCleave demo samples"})
        pile.save(f"{OUT}/{s['file']}", garbage=4, deflate=True)
        starts = [1 + sum(lens[:k]) for k in range(len(lens))]
        lines += [f"## {s['file']}", "", "| Pages | Document | Source | sha256 |", "|---|---|---|---|"]
        for (url, sha, title, _), a, n in zip(s["docs"], starts, lens):
            lines.append(f"| {a}-{a + n - 1} | {title} | {url} | `{sha[:16]}` |")
        lines.append("")
        meta.append({"file": s["file"], "title": s["title"], "meta": f"{sum(lens)} pages · {s['label']}",
                     "lang": s["lang"], "pages": sum(lens), "documents": len(lens), "starts": starts})
        print(s["file"], sum(lens), "pages", len(lens), "documents", "starts", starts,
              os.path.getsize(f"{OUT}/{s['file']}") // 1024, "KB", flush=True)
    json.dump(meta, open(f"{OUT}/samples.json", "w"), indent=1, ensure_ascii=False)
    lines += ["The German pile's text layer was written by " + tess + " (`deu+eng`, `--dpi 150 --psm 3`) on the "
              "scanned page images, the same OCR the Python package runs on a page without text, so the demo reads "
              "that layer and does not run OCR in the browser.", "", "## Licences", ""]
    lines += [f"- {LICENCES[k]}" for k in ("us", "eu", "nl")] + [""]
    open(f"{OUT}/SOURCES.md", "w").write("\n".join(lines))
