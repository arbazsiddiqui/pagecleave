"""Page image to the 224 x 224 grayscale square the model reads, and its ink profile.

The training pages were stored as 224 x 224 tinted benchmark thumbnails (to_benchmark) and read back with a white point
and padding to a square (decode). Both steps are copied from the training code; prepare() chains them for any page
image, so a rendered PDF page goes through the same two steps the training pages did.
"""
import io

import numpy as np
from PIL import Image

S = 224
INK_ROWS, INK_COLS = 16, 8
N_INK = INK_ROWS + INK_COLS + 5


def _tint_lut():
    v = np.arange(256, dtype=np.float64)
    g = v * 157.0 / 255.0 - 20.0
    lut = np.stack([g - 7.0, g, g + 13.0], axis=1)
    return np.clip(np.rint(lut), 0, 255).astype(np.uint8)


_LUT = _tint_lut()


PAPER_GREY = 240


def paper_white(gray):
    """The training pages' scanner white point: the paper level (the most common gray from 128 up) is stretched to
    255, so a grey or yellowed scan looks like the white pages the model was trained on. Pages with paper at 240 or
    lighter are returned unchanged; that covers 7,242 of the 7,243 dev training-style pages (JPEG leaves their paper
    at 253 to 255), so their OCR text stays identical to the stored training text."""
    hist = gray.histogram()
    paper = max(range(128, 256), key=lambda v: hist[v])
    return gray.point(lambda v: min(255, round(v * 255 / paper))) if paper < PAPER_GREY else gray


def to_benchmark(gray):
    """PIL 'L' page image (any size) -> the 224 x 224 tinted RGB benchmark thumbnail (PIL image)."""
    w, h = gray.size
    m = max(w, h)
    canvas = Image.new("L", (m, m), 255)
    canvas.paste(gray, ((m - w) // 2, (m - h) // 2))
    small = np.asarray(canvas.resize((S, S), Image.Resampling.BILINEAR), dtype=np.uint8)
    return Image.fromarray(_LUT[small], "RGB")


def white_lut(hist):
    c = np.cumsum(hist)
    w = max(int(np.searchsorted(c, 0.99 * c[-1])), 1)
    return np.clip(np.arange(256) * (255.0 / w), 0, 255).astype(np.uint8).tolist()


def decode(im, res=S):
    """PIL image or encoded image bytes -> uint8 res x res array, white-normalized, padded to a centred square."""
    if isinstance(im, (bytes, bytearray)):
        with Image.open(io.BytesIO(im)) as f:
            return decode(f.copy(), res)
    im = im.convert("L")
    im = im.point(white_lut(im.histogram()))
    w, h = im.size
    s = max(w, h)
    canvas = Image.new("L", (s, s), 255)
    canvas.paste(im, ((s - w) // 2, (s - h) // 2))
    if s != res:
        canvas = canvas.resize((res, res), Image.Resampling.BILINEAR)
    return np.asarray(canvas, np.uint8)


def prepare(page):
    """Any page image (PIL image, path or bytes) -> the model's 224 x 224 grayscale square: paper white point, the
    benchmark thumbnail, then the white point decode. A uint8 numpy array of shape (224, 224) is taken as an already
    prepared square."""
    if isinstance(page, np.ndarray) and page.shape == (S, S) and page.dtype == np.uint8:
        return page
    if isinstance(page, (bytes, bytearray)):
        with Image.open(io.BytesIO(page)) as f:
            page = f.copy()
    elif not isinstance(page, Image.Image):
        with Image.open(page) as f:
            page = f.copy()
    return decode(to_benchmark(paper_white(page.convert("L"))))


def ink_profile(gray224):
    """Ink density bands of the white-normalized 224 square page (uint8, 255 = paper)."""
    x = 1.0 - gray224.astype(np.float32) / 255.0
    rows = x.mean(1)
    rb = rows.reshape(INK_ROWS, -1).mean(1)
    cb = x.mean(0).reshape(INK_COLS, -1).mean(1)
    h = x.shape[0]
    return np.concatenate([rb, cb, [x.mean(), x[:int(h * .12)].mean(), x[int(h * .88):].mean(),
                                    float((rows > .02).mean()), float((x > .5).mean())]]).astype(np.float32)
