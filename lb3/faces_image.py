import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent


def cascade(name):
    c = cv2.CascadeClassifier(str(ROOT / "xml" / f"haarcascade_{name}.xml"))
    if c.empty():
        raise FileNotFoundError(name)
    return c


def find_faces(img, scale=1.3, neighbors=5):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cascade("frontalface_default").detectMultiScale(gray, scaleFactor=scale, minNeighbors=neighbors)


def draw(img, scale=1.3, neighbors=5):
    out, gray = img.copy(), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = find_faces(img, scale, neighbors)
    for x, y, w, h in faces:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 0), 2)
        for ex, ey, ew, eh in cascade("eye").detectMultiScale(gray[y:y + h * 3 // 5, x:x + w], 1.1, 8):
            cv2.rectangle(out, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 120, 0), 2)
        top = y + h * 3 // 5
        for sx, sy, sw, sh in cascade("smile").detectMultiScale(gray[top:y + h, x:x + w], 1.3, 25):
            cv2.rectangle(out, (x + sx, top + sy), (x + sx + sw, top + sy + sh), (0, 0, 220), 2)
    return out, faces


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "input" / "faces.jpg")
    img = cv2.imread(str(path))
    result, faces = draw(img)
    cv2.imwrite(str(ROOT / "output" / f"{path.stem}_faces.jpg"), result)
    print(f"{path.name}: облич – {len(faces)}")
    print(f"\n{'scaleFactor':>12}{'minNeighbors':>14}{'облич':>8}")
    for scale in (1.05, 1.1, 1.3, 1.5):
        for neighbors in (1, 3, 5, 8):
            print(f"{scale:>12}{neighbors:>14}{len(find_faces(img, scale, neighbors)):>8}")
