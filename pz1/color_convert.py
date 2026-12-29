import sys
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from PIL import Image, ImageTk


def rgb_to_hsv(a):
    a = a.astype(float) / 255
    mx, mn = a.max(-1), a.min(-1)
    d = mx - mn
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    safe = np.where(d == 0, 1, d)
    h = np.select([d == 0, mx == r, mx == g], [0, ((g - b) / safe) % 6, (b - r) / safe + 2], (r - g) / safe + 4) * 60
    s = np.where(mx == 0, 0, d / np.where(mx == 0, 1, mx))
    return np.stack([h, s, mx], -1)


def rgb_to_cmyk(a):
    a = a.astype(float) / 255
    k = 1 - a.max(-1)
    safe = np.where(k == 1, 1, 1 - k)
    return np.dstack([(1 - a - k[..., None]) / safe[..., None] * (k < 1)[..., None], k])


def rgb_to_gray(a):
    return a @ np.array([0.299, 0.587, 0.114])


def channels(a, model):
    if model == "HSV":
        h = rgb_to_hsv(a)
        parts = [("H", h[..., 0] / 360), ("S", h[..., 1]), ("V", h[..., 2])]
    elif model == "CMYK":
        c = rgb_to_cmyk(a)
        parts = [(n, c[..., i]) for i, n in enumerate("CMYK")]
    else:
        parts = [("Y", rgb_to_gray(a) / 255)]
    return [(n, np.uint8(np.rint(p * 255))) for n, p in parts]


class App(tk.Tk):
    def __init__(self, path):
        super().__init__()
        self.title("Перетворення колірних схем – ПЗ №1")
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=10, pady=8)
        ttk.Button(bar, text="Відкрити…", command=self.open).pack(side="left")
        self.model = ttk.Combobox(bar, values=("HSV", "CMYK", "Відтінки сірого"), state="readonly", width=18)
        self.model.current(0)
        self.model.bind("<<ComboboxSelected>>", lambda e: self.show())
        self.model.pack(side="left", padx=8)
        self.panel = ttk.Frame(self)
        self.panel.pack(padx=10, pady=(0, 10))
        self.load(path)

    def open(self):
        p = filedialog.askopenfilename(filetypes=[("Зображення", "*.png *.jpg *.bmp")])
        if p:
            self.load(p)

    def load(self, path):
        img = Image.open(path).convert("RGB")
        img.thumbnail((330, 260))
        self.data = np.asarray(img)
        self.show()

    def show(self):
        for w in self.panel.winfo_children():
            w.destroy()
        items = [("Оригінал (RGB)", self.data)]
        items += [(f"Канал {n}", c) for n, c in channels(self.data, self.model.get())]
        self.photos = []
        for i, (name, arr) in enumerate(items):
            ph = ImageTk.PhotoImage(Image.fromarray(arr))
            self.photos.append(ph)
            f = ttk.Frame(self.panel)
            f.grid(row=i // 3, column=i % 3, padx=5, pady=5)
            ttk.Label(f, text=name).pack()
            ttk.Label(f, image=ph).pack()


if __name__ == "__main__":
    App(sys.argv[1] if len(sys.argv) > 1 else "images/photo.png").mainloop()
