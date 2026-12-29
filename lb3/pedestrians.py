import argparse
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())


def merge(boxes, weights, overlap=0.5):
    if len(boxes) == 0:
        return []
    keep = cv2.dnn.NMSBoxes([list(map(int, b)) for b in boxes], [float(w) for w in np.ravel(weights)], 0.0, overlap)
    return [boxes[i] for i in np.ravel(keep)]


def detect(frame, threshold=0.5, scale=1.05):
    boxes, weights = hog.detectMultiScale(frame, winStride=(8, 8), padding=(8, 8), scale=scale)
    ok = [i for i, w in enumerate(np.ravel(weights)) if w >= threshold]
    return merge([boxes[i] for i in ok], [np.ravel(weights)[i] for i in ok])


def frames(path, step):
    cap = cv2.VideoCapture(str(path))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        if i % step == 0:
            yield i, frame
        i += 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", default=str(ROOT / "input" / "pedestrians.avi"))
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--shot", type=int, default=0, help="номер кадру для збереження")
    a = ap.parse_args()
    sample = list(frames(a.video, a.step))
    print(f"Кадрів у вибірці: {len(sample)}")
    print(f"{'поріг SVM':>10}{'scale':>8}{'людей на кадр':>15}{'час, мс':>9}")
    for scale in (1.03, 1.05, 1.2):
        for threshold in (0.0, 0.5, 1.0):
            t = time.perf_counter()
            n = [len(detect(f, threshold, scale)) for _, f in sample]
            ms = 1000 * (time.perf_counter() - t) / len(sample)
            print(f"{threshold:>10}{scale:>8}{np.mean(n):>15.2f}{ms:>9.0f}")
    body = cv2.CascadeClassifier(str(ROOT / "xml" / "haarcascade_fullbody.xml"))
    t = time.perf_counter()
    n = [len(body.detectMultiScale(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), 1.05, 3)) for _, f in sample]
    print(f"Каскад Хаара fullbody: {np.mean(n):.2f} людей на кадр, {1000 * (time.perf_counter() - t) / len(sample):.0f} мс")
    for i, f in sample:
        if i == a.shot:
            for x, y, w, h in detect(f):
                cv2.rectangle(f, (x, y), (x + w, y + h), (0, 200, 0), 2)
            cv2.imwrite(str(ROOT / "output" / "pedestrians.jpg"), f)
