import argparse
import time
from pathlib import Path

import cv2

from faces_image import cascade

ROOT = Path(__file__).resolve().parent


def run(source, show=True, save=None):
    face = cascade("frontalface_default")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit("Помилка: не вдалося відкрити камеру або файл.")
    writer, frames, hits, started = None, 0, 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = face.detectMultiScale(gray, 1.2, 6, minSize=(50, 50))
        for x, y, w, h in boxes:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
        frames += 1
        hits += len(boxes) > 0
        if save:
            if writer is None:
                size = frame.shape[1], frame.shape[0]
                writer = cv2.VideoWriter(str(save), cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 25, size)
            writer.write(frame)
        if show:
            cv2.imshow("Video Face Detection", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    dt = time.perf_counter() - started
    print(f"Кадрів: {frames}, з обличчями: {hits} ({100 * hits / max(frames, 1):.1f} %), {frames / dt:.1f} кадр/с")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Без параметрів працює з вебкамерою, вихід – Esc")
    ap.add_argument("--file")
    ap.add_argument("--save")
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args()
    run(a.file or 0, not a.no_window, a.save)
