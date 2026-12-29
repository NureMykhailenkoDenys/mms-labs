import colorsys
import tkinter as tk
from tkinter import colorchooser, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from algorithms import (apply, bresenham, bresenham_circle, mandelbrot, rotate, scale, translate)

W, H = 760, 520
FIGURES = ("Пряма", "Коло", "Еліпс", "Крива", "Зірка", "Мандельброт")
STYLES = {"Суцільна": (1, 0), "Штрихова": (12, 8), "Пунктирна": (2, 6)}
FILLS = ("Без заповнення", "Суцільне", "Штрихування", "Текстура «цегла»")


def base_points(name):
    cx, cy = W // 2, H // 2
    t = np.linspace(0, 2 * np.pi, 121)[:-1]
    if name == "Пряма":
        return np.array([[cx - 150, cy + 90], [cx + 150, cy - 90]], float), False
    if name == "Коло":
        pts = np.array(bresenham_circle(cx, cy, 110), float)
        order = np.argsort(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))
        return pts[order], True
    if name == "Еліпс":
        return np.column_stack([cx + 170 * np.cos(t), cy + 90 * np.sin(t)]), True
    if name == "Крива":
        p = np.array([[cx - 200, cy + 60], [cx - 70, cy - 220], [cx + 70, cy + 220], [cx + 200, cy - 60]], float)
        s = np.linspace(0, 1, 60)[:, None]
        return ((1 - s) ** 3 * p[0] + 3 * (1 - s) ** 2 * s * p[1] + 3 * (1 - s) * s ** 2 * p[2] + s ** 3 * p[3]), False
    if name == "Зірка":
        a = -np.pi / 2 + np.arange(10) * np.pi / 5
        r = np.where(np.arange(10) % 2 == 0, 130, 55)
        return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)]), True
    return np.array([[cx - 180, cy - 144], [cx + 180, cy - 144], [cx + 180, cy + 144], [cx - 180, cy + 144]], float), True


def adjust(rgb, light, bright):
    h, l, s = colorsys.rgb_to_hls(*(v / 255 for v in rgb))
    r, g, b = colorsys.hls_to_rgb(h, min(1, max(0, l + light / 100)), s)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return tuple(round(255 * c) for c in colorsys.hsv_to_rgb(h, s, min(1, max(0, v * (1 + bright / 100)))))


def texture(kind, color):
    base = np.zeros((H, W, 3), np.uint8)
    y, x = np.mgrid[0:H, 0:W]
    light = tuple(int(c + (255 - c) * 0.65) for c in color)
    base[:] = light
    if kind == "Суцільне":
        return Image.fromarray(base)
    if kind == "Штрихування":
        mask = (x + y) % 12 < 2
    else:
        shift = (y // 16 % 2) * 16
        mask = (y % 16 < 2) | ((x + shift) % 32 < 2)
    base[mask] = color
    return Image.fromarray(base)


def fractal_image(color, size=(360, 288)):
    k = mandelbrot(*size)
    t = (k / k.max())[..., None]
    img = (1 - t) * 255 + t * np.array(color)
    img[k == k.max()] = (20, 20, 30)
    return Image.fromarray(img.astype(np.uint8))


def render(name, matrix, color=(31, 95, 168), style="Суцільна", fill="Без заповнення", width=3, pivot=None):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    base, closed = base_points(name)
    pts = apply(matrix, base)
    if name == "Мандельброт":
        src = fractal_image(color)
        to_src = np.linalg.inv(matrix @ translate(*base[0]))
        warped = src.transform((W, H), Image.AFFINE, tuple(to_src[:2].ravel()), Image.BILINEAR, fillcolor="white")
        img.paste(warped)
    else:
        if closed and fill != "Без заповнення":
            mask = Image.new("L", (W, H))
            ImageDraw.Draw(mask).polygon([tuple(p) for p in pts], fill=255)
            img.paste(texture(fill, color), mask=mask)
        chain = np.rint(np.vstack([pts, pts[:1]]) if closed else pts).astype(int)
        on, off = STYLES[style]
        n, r = 0, width / 2
        for (x0, y0), (x1, y1) in zip(chain[:-1], chain[1:]):
            for x, y in bresenham(int(x0), int(y0), int(x1), int(y1))[:-1]:
                if n % (on + off) < on:
                    d.ellipse((x - r, y - r, x + r, y + r), fill=color)
                n += 1
    if pivot:
        x, y = pivot
        d.line((x - 9, y, x + 9, y), fill=(200, 30, 30), width=2)
        d.line((x, y - 9, x, y + 9), fill=(200, 30, 30), width=2)
    return img


class Editor(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Графічний редактор – ПЗ №1")
        self.resizable(False, False)
        self.matrix = np.eye(3)
        self.rgb = (31, 95, 168)
        self.pivot = (W // 2, H // 2)
        self.canvas = tk.Canvas(self, width=W, height=H, bg="white", highlightthickness=1,
                                highlightbackground="#999")
        self.canvas.grid(row=0, column=0, padx=10, pady=10)
        self.canvas.bind("<Button-1>", self.set_pivot)
        side = ttk.Frame(self)
        side.grid(row=0, column=1, sticky="n", padx=(0, 10), pady=10)
        self.figure = self.combo(side, "Фігура", FIGURES, 4)
        self.style = self.combo(side, "Стиль лінії", tuple(STYLES), 0)
        self.fill = self.combo(side, "Заповнення", FILLS, 3)
        self.width_var = self.slider(side, "Товщина", 1, 10, 3)
        ttk.Button(side, text="Колір…", command=self.choose_color).pack(fill="x", pady=4)
        self.light = self.slider(side, "Освітленість, %", -50, 50, 0)
        self.bright = self.slider(side, "Яскравість, %", -80, 80, 0)
        box = ttk.LabelFrame(side, text="Афінні перетворення")
        box.pack(fill="x", pady=6)
        for r, row in enumerate((("←", "→", "↑", "↓"), ("Збільшити", "Зменшити"), ("⟲ 15°", "⟳ 15°"))):
            f = ttk.Frame(box)
            f.pack(fill="x")
            for t in row:
                ttk.Button(f, text=t, width=4 if r == 0 else 10,
                           command=lambda t=t: self.transform(t)).pack(side="left", expand=True, fill="x")
        ttk.Button(side, text="Скинути", command=self.reset).pack(fill="x", pady=4)
        ttk.Label(side, text="Клацання по полю задає\nцентр повороту (червоний хрест)").pack()
        self.redraw()

    def combo(self, parent, label, values, index):
        ttk.Label(parent, text=label).pack(anchor="w")
        c = ttk.Combobox(parent, values=values, state="readonly", width=24)
        c.current(index)
        c.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        c.pack(fill="x", pady=(0, 4))
        return c

    def slider(self, parent, label, lo, hi, value):
        ttk.Label(parent, text=label).pack(anchor="w")
        s = tk.Scale(parent, from_=lo, to=hi, orient="horizontal", command=lambda v: self.redraw())
        s.set(value)
        s.pack(fill="x")
        return s

    def set_pivot(self, event):
        self.pivot = (event.x, event.y)
        self.redraw()

    def choose_color(self):
        rgb, _ = colorchooser.askcolor(self.rgb)
        if rgb:
            self.rgb = tuple(int(v) for v in rgb)
            self.redraw()

    def transform(self, t):
        moves = {"←": (-20, 0), "→": (20, 0), "↑": (0, -20), "↓": (0, 20)}
        cx, cy = self.pivot
        if t in moves:
            m = translate(*moves[t])
        elif t in ("Збільшити", "Зменшити"):
            m = scale(1.2 if t == "Збільшити" else 1 / 1.2, cx, cy)
        else:
            m = rotate(-15 if t.startswith("⟲") else 15, cx, cy)
        self.matrix = m @ self.matrix
        self.redraw()

    def reset(self):
        self.matrix = np.eye(3)
        self.pivot = (W // 2, H // 2)
        self.redraw()

    def redraw(self):
        if not hasattr(self, "bright"):
            return
        color = adjust(self.rgb, self.light.get(), self.bright.get())
        img = render(self.figure.get(), self.matrix, color, self.style.get(), self.fill.get(),
                     self.width_var.get(), self.pivot)
        self.photo = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")


if __name__ == "__main__":
    Editor().mainloop()
