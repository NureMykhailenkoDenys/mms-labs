import io
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

FORMATS = [("WAV", "WAV", "PCM_16", "без стиснення"), ("AIFF", "AIFF", "PCM_16", "без стиснення"),
           ("FLAC", "FLAC", "PCM_16", "без втрат"), ("MP3", "MP3", "MPEG_LAYER_III", "із втратами"),
           ("Ogg Vorbis", "OGG", "VORBIS", "із втратами"), ("Ogg Opus", "OGG", "OPUS", "із втратами")]


def encode(x, rate, container, subtype):
    buf = io.BytesIO()
    with sf.SoundFile(buf, "w", rate, x.shape[1], format=container, subtype=subtype) as f:
        for i in range(0, len(x), 16384):
            f.write(x[i:i + 16384])
    return buf.getvalue()


def bandwidth(x, rate):
    p = np.abs(np.fft.rfft(x.mean(1).astype(float))) ** 2
    return np.searchsorted(np.cumsum(p), 0.999 * p.sum()) * rate / 2 / len(p)


def compare(path):
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    for name, container, subtype, kind in FORMATS:
        up, down = (160, 147) if subtype == "OPUS" and rate == 44100 else (1, 1)
        src = resample_poly(x, up, down).astype("float32") if up > 1 else x
        data = encode(src, rate * up // down, container, subtype)
        y, _ = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        y = resample_poly(y, down, up) if up > 1 else y
        n = min(len(x), len(y))
        noise = float(((x[:n] - y[:n]) ** 2).sum())
        snr = float("inf") if noise == 0 else 10 * np.log10(float((x[:n] ** 2).sum()) / noise)
        yield name, kind, len(data) * 8 / (len(x) / rate) / 1000, len(data) / 1024, snr, bandwidth(y, rate) / 1000


if __name__ == "__main__":
    for f in (Path(__file__).parent / "audio" / n for n in ("music.wav", "speech.wav")):
        print(f"\n{f.name}")
        print(f"{'Формат':<12}{'Тип':<16}{'кбіт/с':>8}{'КБ':>9}{'SNR, дБ':>9}{'Смуга, кГц':>12}")
        for name, kind, rate, size, snr, bw in compare(f):
            s = "∞" if snr == float("inf") else f"{snr:.1f}"
            print(f"{name:<12}{kind:<16}{rate:>8.0f}{size:>9.1f}{s:>9}{bw:>12.1f}")
