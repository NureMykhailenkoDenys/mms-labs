import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
from imageai.Detection import VideoObjectDetection

ROOT = Path(__file__).resolve().parent
MODELS = ROOT.parent / "tools" / "models"
totals = Counter()


def per_second(second, frames, counts, average):
    print(f"секунда {second:>2}: " + ", ".join(f"{k} – {v}" for k, v in sorted(average.items())))


def per_frame(number, objects, count):
    totals.update(count)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", default=str(ROOT / "input" / "traffic.mp4"))
    ap.add_argument("--speed", default="normal")
    ap.add_argument("--min", type=int, default=30)
    a = ap.parse_args()
    fps = round(cv2.VideoCapture(a.video).get(cv2.CAP_PROP_FPS))
    detector = VideoObjectDetection()
    detector.setModelTypeAsYOLOv3()
    detector.setModelPath(str(MODELS / "yolo.h5"))
    detector.loadModel(detection_speed=a.speed)
    t = time.perf_counter()
    path = detector.detectObjectsFromVideo(
        input_file_path=a.video, output_file_path=str(ROOT / "output" / (Path(a.video).stem + "_detected")),
        frames_per_second=fps, minimum_percentage_probability=a.min, log_progress=False,
        per_second_function=per_second, per_frame_function=per_frame)
    print(f"Час обробки {time.perf_counter() - t:.1f} с, файл {Path(path).name}")
    print("Виявлень у всіх кадрах:", dict(totals))
