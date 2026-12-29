import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from smart_home import parse
from speech_to_text import google, local_model

AUDIO = Path(__file__).parent / "audio"
DIGITS = {"двадцять два": "22"}


def words(text):
    t = text.lower().replace("’", "'")
    for k, v in DIGITS.items():
        t = t.replace(k, v)
    return re.findall(r"[\w']+", t.replace("°", " градуси"))


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


if __name__ == "__main__":
    reference = json.loads((AUDIO / "reference.json").read_text(encoding="utf-8"))
    for name in sys.argv[1:] or ("whisper", "google"):
        recognize = google if name == "google" else local_model("small")
        stat = defaultdict(lambda: [0, 0, 0, 0, 0.0])
        for file, text in reference.items():
            t = time.perf_counter()
            got = recognize(AUDIO / file)
            level = "10 дБ" if "_n10" in file else "0 дБ" if "_n0" in file else "без шуму"
            s = stat[level]
            s[0] += distance(words(text), words(got))
            s[1] += len(words(text))
            s[2] += parse(got) == parse(text)
            s[3] += 1
            s[4] += time.perf_counter() - t
            print(f"{file:<14}{got}")
        print(f"\n{name}\n{'Шум':<12}{'WER, %':>8}{'Команд':>9}{'с/фразу':>9}")
        for level, (e, n, ok, total, sec) in stat.items():
            print(f"{level:<12}{100 * e / n:>8.1f}{ok:>7}/{total}{sec / total:>9.2f}")
