import io
import time
from pathlib import Path

import numpy as np
from PIL import Image

from algorithms import lzw_decode, lzw_encode, rle_decode, rle_encode

ROOT = Path(__file__).parent


def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def jpeg(img, quality=75):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def compare(path):
    img = Image.open(path).convert("RGB")
    a = np.asarray(img)
    raw = a.transpose(2, 0, 1).tobytes()
    rows = []
    for name, enc, dec in (("RLE", rle_encode, rle_decode), ("LZW", lzw_encode, lzw_decode)):
        t = time.perf_counter()
        code = enc(raw)
        dt = time.perf_counter() - t
        assert dec(code) == raw, name
        rows.append((name, dt * 1000, len(raw), len(code), float("inf")))
    t = time.perf_counter()
    code = jpeg(img)
    dt = time.perf_counter() - t
    rows.append(("JPEG, q=75", dt * 1000, len(raw), len(code), psnr(a, np.asarray(Image.open(io.BytesIO(code))))))
    return rows


if __name__ == "__main__":
    print(f"{'Зображення':<14}{'Метод':<12}{'Час, мс':>9}{'До, КБ':>9}{'Після, КБ':>11}{'Ступінь':>9}{'PSNR, дБ':>10}")
    for f in sorted((ROOT / "images").glob("*.png")):
        for name, ms, before, after, q in compare(f):
            qs = "∞" if q == float("inf") else f"{q:.1f}"
            print(f"{f.stem:<14}{name:<12}{ms:>9.1f}{before / 1024:>9.1f}{after / 1024:>11.1f}{before / after:>9.2f}{qs:>10}")
    photo = Image.open(ROOT / "images" / "photo.png").convert("RGB")
    a = np.asarray(photo)
    print("\nФактор якості JPEG для photo.png")
    for q in (10, 30, 50, 75, 90, 95):
        c = jpeg(photo, q)
        print(f"q={q:<4}{len(c) / 1024:>8.1f} КБ{psnr(a, np.asarray(Image.open(io.BytesIO(c)))):>8.1f} дБ")
