import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from faces_image import cascade

ROOT = Path(__file__).resolve().parent
DATA, MODEL, NAMES = ROOT / "dataset", ROOT / "model.yml", ROOT / "names.json"
SIZE = (160, 160)


def faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for x, y, w, h in cascade("frontalface_default").detectMultiScale(gray, 1.2, 6, minSize=(60, 60)):
        yield (x, y, w, h), cv2.equalizeHist(cv2.resize(gray[y:y + h, x:x + w], SIZE))


def collect(name, source, total):
    folder = DATA / name
    folder.mkdir(parents=True, exist_ok=True)
    cap, count, n = cv2.VideoCapture(source), 0, 0
    while count < total:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if n % 3 == 0:
            for (x, y, w, h), face in list(faces(frame))[:1]:
                count += 1
                cv2.imencode(".jpg", face)[1].tofile(folder / f"{count:03}.jpg")
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
        cv2.putText(frame, f"{count}/{total}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 200, 0), 2)
        cv2.imshow("Dataset", frame)
        if cv2.waitKey(30) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f"{name}: збережено {count} зображень")


def dataset():
    names = sorted(p.name for p in DATA.iterdir() if p.is_dir())
    for label, name in enumerate(names):
        for i, f in enumerate(sorted((DATA / name).glob("*.jpg"))):
            yield name, label, i, cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE)


def train():
    items = list(dataset())
    names = {label: name for name, label, _, _ in items}
    fit = [(img, label) for _, label, i, img in items if i % 5]
    test = [(img, label) for _, label, i, img in items if i % 5 == 0]
    model = cv2.face.LBPHFaceRecognizer_create()
    model.train([x for x, _ in fit], np.array([y for _, y in fit]))
    right = sum(model.predict(x)[0] == y for x, y in test)
    model.write(str(MODEL))
    NAMES.write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    print(f"Осіб: {len(names)}, навчальних зображень: {len(fit)}, перевірочних: {len(test)}, правильно: {right}")


def recognize(source, limit):
    model = cv2.face.LBPHFaceRecognizer_create()
    model.read(str(MODEL))
    names = {int(k): v for k, v in json.loads(NAMES.read_text(encoding="utf-8")).items()}
    cap = cv2.VideoCapture(source)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for (x, y, w, h), face in faces(frame):
            label, distance = model.predict(face)
            known = distance < limit
            color = (0, 200, 0) if known else (0, 0, 220)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{names[label] if known else 'Unknown'} {distance:.0f}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("Recognition (S - screenshot, Esc - exit)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            cv2.imwrite(str(ROOT / "output" / "my_face.jpg"), frame)
        if key == 27:
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("collect", "train", "recognize"))
    ap.add_argument("--name", default="Denys", help="ім'я латиницею")
    ap.add_argument("--file", help="відеофайл замість вебкамери")
    ap.add_argument("--count", type=int, default=30)
    ap.add_argument("--limit", type=float, default=80, help="найбільша відстань для відомої особи")
    a = ap.parse_args()
    if a.mode == "collect":
        collect(a.name, a.file or 0, a.count)
    elif a.mode == "train":
        train()
    else:
        recognize(a.file or 0, a.limit)
