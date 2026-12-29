import argparse
import time
from pathlib import Path

from imageai.Detection import ObjectDetection

ROOT = Path(__file__).resolve().parent
MODELS = ROOT.parent / "tools" / "models"


def load(speed="normal"):
    detector = ObjectDetection()
    detector.setModelTypeAsYOLOv3()
    detector.setModelPath(str(MODELS / "yolo.h5"))
    detector.loadModel(detection_speed=speed)
    return detector


def detect(detector, image, minimum=30, custom=None):
    out = ROOT / "output" / f"{image.stem}_{minimum}.jpg"
    args = dict(input_image=str(image), output_image_path=str(out), minimum_percentage_probability=minimum)
    if custom:
        objects = detector.CustomObjects(**{name: True for name in custom})
        return detector.detectCustomObjectsFromImage(custom_objects=objects, **args)
    return detector.detectObjectsFromImage(**args)


def experiment(image):
    print(f"\nПорівняння параметрів, {image.name}")
    print(f"{'detection_speed':<18}{'поріг, %':>9}{'об’єктів':>10}{'час, с':>9}")
    for speed in ("normal", "fast", "faster", "fastest", "flash"):
        detector = load(speed)
        detect(detector, image)
        for minimum in (10, 30, 50, 70):
            t = time.perf_counter()
            found = detect(detector, image, minimum)
            print(f"{speed:<18}{minimum:>9}{len(found):>10}{time.perf_counter() - t:>9.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", default=str(ROOT / "input" / "street.jpg"))
    ap.add_argument("--min", type=int, default=30)
    ap.add_argument("--only", nargs="*", help="лише ці класи, наприклад person car")
    ap.add_argument("--experiment", action="store_true")
    a = ap.parse_args()
    if a.experiment:
        experiment(Path(a.image))
    else:
        for obj in detect(load(), Path(a.image), a.min, a.only):
            print(f"{obj['name']:<16}{obj['percentage_probability']:6.2f} %  {[int(v) for v in obj['box_points']]}")
