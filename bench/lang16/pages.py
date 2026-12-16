"""Page helpers shared by the rebuild scripts. Copied from the PageCleave build so the rebuild needs nothing else.

render -> optional scan noise -> Tesseract on the full page -> 224 x 224 grayscale model input.
"""
import hashlib
import io
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

Image.MAX_IMAGE_PIXELS = None  # one test raster is 14,765 x 22,146 pixels

SCHEMA_COLUMNS = ["stream_id", "page_index", "language", "source", "track", "is_first_page", "text", "image",
                  "license", "attribution"]


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def scan_noise(gray, params, rng):
    """A pile's scanner profile plus per-page jitter. Same code as scripts/release/common.py:scan_noise."""
    angle = params["angle_base"] + rng.uniform(-0.4, 0.4)
    angle = max(-1.5, min(1.5, angle))
    img = gray.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=255)
    img = ImageEnhance.Contrast(img).enhance(params["contrast"] * rng.uniform(0.97, 1.03))
    img = ImageEnhance.Brightness(img).enhance(params["brightness"])
    if params["blur"] > 0:
        img = img.filter(ImageFilter.GaussianBlur(params["blur"]))
    hist = img.histogram()
    paper = max(range(128, 256), key=lambda v: hist[v])
    if paper < 255:
        img = img.point(lambda v: min(255, round(v * 255 / paper)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=params["jpeg_q"])
    buf.seek(0)
    return Image.open(buf).convert("L")


_LUT = None


def to_benchmark_png(gray, size=224):
    """The OpenPSS mirror page format (224 px, blue-gray tint). Same code as scripts/release/common.py."""
    global _LUT
    if _LUT is None:
        v = np.arange(256, dtype=np.float64)
        g = v * 157.0 / 255.0 - 20.0
        _LUT = np.clip(np.rint(np.stack([g - 7.0, g, g + 13.0], axis=1)), 0, 255).astype(np.uint8)
    w, h = gray.size
    m = max(w, h)
    canvas = Image.new("L", (m, m), 255)
    canvas.paste(gray, ((m - w) // 2, (m - h) // 2))
    small = np.asarray(canvas.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(_LUT[small], "RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def model_input(png_bytes, res=224):
    """The 224 x 224 grayscale square the PageCleave model reads (scripts/stage4/fastdecode.py:decode_square)."""
    with Image.open(io.BytesIO(png_bytes)) as im:
        im = im.convert("L")
        c = np.cumsum(im.histogram())
        w = max(int(np.searchsorted(c, 0.99 * c[-1])), 1)
        im = im.point(np.clip(np.arange(256) * (255.0 / w), 0, 255).astype(np.uint8).tolist())
        w, h = im.size
        s = max(w, h)
        canvas = Image.new("L", (s, s), 255)
        canvas.paste(im, ((s - w) // 2, (s - h) // 2))
        if s != res:
            canvas = canvas.resize((res, res), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def png(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def tesseract(png_bytes, langs, dpi, psm="3"):
    """Tesseract on one page image. Raises on a failed run, so a page never gets silent empty text."""
    with tempfile.TemporaryDirectory() as d:
        ip = os.path.join(d, "p.png")
        open(ip, "wb").write(png_bytes)
        subprocess.run(["tesseract", ip, os.path.join(d, "out"), "-l", langs, "--dpi", str(dpi), "--psm", psm, "txt"],
                       check=True, capture_output=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"})
        return open(os.path.join(d, "out.txt"), encoding="utf-8", errors="replace").read()


def write_parquet(rows, path):
    """rows: dicts with SCHEMA_COLUMNS, image as PNG bytes. Writes a parquet that datasets reads as an Image column."""
    import datasets
    feats = datasets.Features({
        "stream_id": datasets.Value("string"), "page_index": datasets.Value("int32"),
        "language": datasets.Value("string"), "source": datasets.Value("string"), "track": datasets.Value("string"),
        "is_first_page": datasets.Value("bool"), "text": datasets.Value("string"), "image": datasets.Image(),
        "license": datasets.Value("string"), "attribution": datasets.Value("string")})
    rows = sorted(rows, key=lambda r: (r["stream_id"], r["page_index"]))
    ds = datasets.Dataset.from_list([{**r, "image": {"bytes": r["image"], "path": None}} for r in rows], features=feats)
    ds.to_parquet(path)
    return len(rows)
