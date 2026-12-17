"""Card thumbnails for the bundled samples: the first three pages of each sample as small JPEGs, listed in
samples/samples.json under "thumbs". Usage: python3 tools/sample_thumbs.py (from release/demo)."""
import json

import pymupdf

meta = json.load(open("samples/samples.json"))
for s in meta:
    doc = pymupdf.open(f"samples/{s['file']}")
    s["thumbs"] = []
    for i in range(min(3, len(doc))):
        page = doc[i]
        pix = page.get_pixmap(matrix=pymupdf.Matrix(320 / page.rect.width, 320 / page.rect.width), colorspace=pymupdf.csGRAY)
        name = f"{s['file'][:-4]}-p{i + 1}.jpg"
        pix.save(f"samples/{name}", jpg_quality=72)
        s["thumbs"].append(name)
json.dump(meta, open("samples/samples.json", "w"), indent=1, ensure_ascii=False)
print([s["thumbs"] for s in meta])
