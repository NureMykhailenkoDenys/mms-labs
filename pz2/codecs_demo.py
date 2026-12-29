import sys
import time
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

FRAME = 4096


def rice_encode(values):
    u = np.where(values >= 0, 2 * values, -2 * values - 1).astype(np.int64)
    k = max(0, int(np.ceil(np.log2(u.mean() + 1e-9)))) if u.any() else 0
    k = min(range(max(0, k - 2), k + 2), key=lambda j: int((u >> j).sum()) + len(u) * (1 + j))
    q = u >> k
    length = q + 1 + k
    start = np.r_[0, np.cumsum(length)[:-1]]
    bits = np.ones(int(length.sum()), np.uint8)
    bits[start + q] = 0
    for j in range(k):
        bits[start + q + 1 + j] = (u >> (k - 1 - j)) & 1
    return k, bits


def rice_decode(bits, k, n):
    out = np.empty(n, np.int64)
    zeros = np.flatnonzero(bits == 0)
    pos = 0
    for i in range(n):
        z = int(zeros[np.searchsorted(zeros, pos)])
        rest = 0
        for b in bits[z + 1:z + 1 + k]:
            rest = rest << 1 | int(b)
        out[i] = (z - pos) << k | rest
        pos = z + 1 + k
    return np.where(out % 2 == 0, out // 2, -(out + 1) // 2)


def lossless_encode(x):
    x = x.astype(np.int64)
    if x.shape[1] == 2:
        x = np.column_stack([x[:, 0], x[:, 0] - x[:, 1]])
    blocks = []
    for ch in x.T:
        for s in range(0, len(ch), FRAME):
            block = ch[s:s + FRAME]
            best = min((np.diff(block, n=p, prepend=np.zeros(p, np.int64)) for p in range(4)),
                       key=lambda r: np.abs(r).sum())
            order = next(p for p in range(4)
                         if np.array_equal(np.diff(block, n=p, prepend=np.zeros(p, np.int64)), best))
            k, bits = rice_encode(best)
            blocks.append((order, k, len(block), len(bits), np.packbits(bits).tobytes()))
    return x.shape, blocks


def lossless_decode(shape, blocks):
    data = []
    for order, k, n, nbits, payload in blocks:
        r = rice_decode(np.unpackbits(np.frombuffer(payload, np.uint8))[:nbits], k, n)
        for _ in range(order):
            r = np.cumsum(r)
        data.append(r)
    x = np.concatenate(data).reshape(shape[1], shape[0]).T
    if shape[1] == 2:
        x = np.column_stack([x[:, 0], x[:, 0] - x[:, 1]])
    return x.astype(np.int16)


def lossless_size(blocks):
    return sum(len(b[4]) + 5 for b in blocks)


def mdct_basis(n):
    k, t = np.arange(n)[:, None], np.arange(2 * n)[None, :]
    window = np.sin(np.pi / (2 * n) * (np.arange(2 * n) + 0.5))
    return np.sqrt(2 / n) * np.cos(np.pi / n * (t + 0.5 + n / 2) * (k + 0.5)) * window


def lossy_encode(x, rate, quality=0.1, n=1024):
    basis = mdct_basis(n)
    freq = (np.arange(n) + 0.5) * rate / 2 / n
    edges = np.unique(np.searchsorted(freq, [0, 200, 400, 630, 920, 1270, 1720, 2320, 3150, 4400,
                                             6400, 9500, 12000, 16000]))
    packed = []
    for ch in (x.astype(float) / 32768).T:
        frames = int(np.ceil(len(ch) / n)) + 1
        p = np.zeros((frames + 1) * n)
        p[n:n + len(ch)] = ch
        spec = np.stack([basis @ p[i * n:(i + 2) * n] for i in range(frames)])
        q = np.zeros(spec.shape, np.int16)
        steps = np.zeros((frames, len(edges) - 1), np.float32)
        for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            band = spec[:, lo:hi]
            rms = np.sqrt((band ** 2).mean(1))
            step = np.maximum(rms * quality * 12 ** 0.5, 2e-4)
            steps[:, b] = step
            q[:, lo:hi] = np.rint(band / step[:, None])
        packed.append((q.shape, len(ch), zlib.compress(q.T.tobytes(), 9), zlib.compress(np.float16(steps).tobytes(), 9)))
    return n, edges, packed


def lossy_decode(code):
    n, edges, packed = code
    basis = mdct_basis(n)
    out = []
    for shape, length, qz, sz in packed:
        q = np.frombuffer(zlib.decompress(qz), np.int16).reshape(shape[::-1]).T
        steps = np.frombuffer(zlib.decompress(sz), np.float16).reshape(shape[0], -1).astype(float)
        spec = np.zeros(shape)
        for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            spec[:, lo:hi] = q[:, lo:hi] * steps[:, b:b + 1]
        p = np.zeros((shape[0] + 1) * n)
        for i, row in enumerate(spec @ basis):
            p[i * n:(i + 2) * n] += row
        out.append(p[n:n + length])
    return np.int16(np.clip(np.column_stack(out) * 32768, -32768, 32767))


def lossy_size(code):
    return sum(len(p[2]) + len(p[3]) for p in code[2])


def snr(a, b):
    a, b = a.astype(float), b.astype(float)
    noise = ((a - b) ** 2).sum()
    return float("inf") if noise == 0 else 10 * np.log10((a ** 2).sum() / noise)


if __name__ == "__main__":
    print(f"{'Файл':<16}{'Метод':<24}{'Розмір, КБ':>11}{'Ступінь':>9}{'кбіт/с':>8}{'SNR, дБ':>9}{'Час, с':>8}")
    for f in sys.argv[1:] or sorted((Path(__file__).parent / "audio").glob("*.wav")):
        x, rate = sf.read(f, dtype="int16", always_2d=True)
        sec, raw = len(x) / rate, x.nbytes
        t = time.perf_counter()
        shape, blocks = lossless_encode(x)
        t1 = time.perf_counter() - t
        restored = lossless_decode(shape, blocks)
        t = time.perf_counter()
        code = lossy_encode(x, rate)
        t2 = time.perf_counter() - t
        rows = [("PCM (WAV)", raw, x, 0), ("Райс, без втрат", lossless_size(blocks), restored, t1),
                ("MDCT, із втратами", lossy_size(code), lossy_decode(code), t2)]
        for name, size, y, dt in rows:
            s = snr(x, y)
            print(f"{Path(f).stem:<16}{name:<24}{size / 1024:>11.1f}{raw / size:>9.2f}{size * 8 / sec / 1000:>8.0f}"
                  f"{'∞' if s == float('inf') else format(s, '.1f'):>9}{dt:>8.2f}")
