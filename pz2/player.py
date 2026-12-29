import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import sounddevice as sd
import soundfile as sf

OUTPUT = {"WAV": ("WAV", ".wav"), "FLAC": ("FLAC", ".flac"), "MP3": ("MP3", ".mp3"),
          "OGG": ("OGG", ".ogg"), "AIFF": ("AIFF", ".aiff")}


def gains(balance):
    return np.array([min(1.0, 1 - balance), min(1.0, 1 + balance)], np.float32)


def flow(start, count, rate, period):
    t = (start + np.arange(count)) / rate
    return -np.cos(2 * np.pi * t / period)


def mix(block, start, rate, volume, balance, period=0):
    out = block * volume
    if period:
        b = flow(start, len(block), rate, period)
        out = out * np.column_stack([np.minimum(1, 1 - b), np.minimum(1, 1 + b)])
    else:
        out = out * gains(balance)
    return np.clip(out, -1, 1).astype(np.float32)


def convert(paths, fmt, folder):
    container, ext = OUTPUT[fmt]
    done = []
    for p in map(Path, paths):
        x, rate = sf.read(p, dtype="float32", always_2d=True)
        target = Path(folder) / (p.stem + ext)
        if target.resolve() == p.resolve():
            target = target.with_stem(p.stem + "_new")
        with sf.SoundFile(target, "w", rate, x.shape[1], format=container) as f:
            for i in range(0, len(x), 65536):
                f.write(x[i:i + 65536])
        done.append(target)
    return done


class Player(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Аудіопрогравач і конвертер – ПЗ №2")
        self.resizable(False, False)
        self.data, self.rate, self.pos, self.stream = None, 44100, 0, None
        self.volume, self.balance = 0.8, 0.0
        self.period = tk.IntVar(value=0)
        top = ttk.Frame(self, padding=12)
        top.pack(fill="x")
        ttk.Button(top, text="Відкрити…", command=self.open).pack(side="left")
        ttk.Button(top, text="▶ / ❚❚", command=self.toggle).pack(side="left", padx=6)
        ttk.Button(top, text="■", width=4, command=self.stop).pack(side="left")
        self.label = ttk.Label(top, text="Файл не обрано")
        self.label.pack(side="left", padx=12)
        self.wave = tk.Canvas(self, width=620, height=150, bg="#10202e", highlightthickness=0)
        self.wave.pack(padx=12)
        box = ttk.Frame(self, padding=12)
        box.pack(fill="x")
        ttk.Label(box, text="Гучність").grid(row=0, column=0, sticky="w")
        self.vol = tk.Scale(box, from_=0, to=100, orient="horizontal", length=420, command=self.set_volume)
        self.vol.set(80)
        self.vol.grid(row=0, column=1)
        ttk.Label(box, text="Баланс Л – П").grid(row=1, column=0, sticky="w")
        self.bal = tk.Scale(box, from_=-100, to=100, orient="horizontal", length=420, command=self.set_balance)
        self.bal.grid(row=1, column=1)
        row = ttk.Frame(self, padding=(12, 0, 12, 12))
        row.pack(fill="x")
        for text, v in (("Лише ліва", -100), ("Обидві", 0), ("Лише права", 100)):
            ttk.Button(row, text=text, command=lambda v=v: self.bal.set(v)).pack(side="left", padx=(0, 6))
        ttk.Checkbutton(row, text="Перетікання Л ↔ П (6 с)", variable=self.period, onvalue=6,
                        offvalue=0).pack(side="left", padx=10)
        conv = ttk.LabelFrame(self, text="Конвертування", padding=10)
        conv.pack(fill="x", padx=12, pady=(0, 12))
        self.fmt = ttk.Combobox(conv, values=tuple(OUTPUT), state="readonly", width=8)
        self.fmt.set("MP3")
        self.fmt.pack(side="left")
        ttk.Button(conv, text="Обрати файли і конвертувати…", command=self.convert).pack(side="left", padx=8)
        self.status = ttk.Label(conv, text="Можна обрати один або кілька файлів")
        self.status.pack(side="left")
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.tick()

    def open(self):
        p = filedialog.askopenfilename(filetypes=[("Аудіо", "*.wav *.flac *.mp3 *.ogg *.aiff")])
        if p:
            self.load(p)

    def load(self, path):
        self.stop()
        x, self.rate = sf.read(path, dtype="float32", always_2d=True)
        self.data = np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]
        self.label["text"] = f"{Path(path).name}   {len(x) / self.rate:.1f} с, {self.rate} Гц"
        self.wave.delete("all")
        for ch, y0, color in ((0, 38, "#58b7e8"), (1, 112, "#f0a35c")):
            step = max(1, len(self.data) // 620)
            peaks = np.abs(self.data[:step * 620, ch][:len(self.data) // step * step]).reshape(-1, step).max(1)
            for i, p in enumerate(peaks[:620]):
                self.wave.create_line(i, y0 - 34 * p, i, y0 + 34 * p + 1, fill=color)
        self.wave.create_line(0, 0, 0, 150, fill="white", tags="cursor")

    def set_volume(self, v):
        self.volume = float(v) / 100

    def set_balance(self, v):
        self.balance = float(v) / 100

    def callback(self, out, frames, time, status):
        block = self.data[self.pos:self.pos + frames]
        out[:] = 0
        out[:len(block)] = mix(block, self.pos, self.rate, self.volume, self.balance, self.period_value)
        self.pos += len(block)
        if len(block) < frames:
            raise sd.CallbackStop

    def toggle(self):
        if self.data is None:
            return
        if self.stream and self.stream.active:
            self.stream.stop()
            return
        if self.pos >= len(self.data):
            self.pos = 0
        if self.stream:
            self.stream.close()
        self.stream = sd.OutputStream(self.rate, channels=2, callback=self.callback)
        self.stream.start()

    def stop(self):
        if self.stream:
            self.stream.close()
        self.stream, self.pos = None, 0

    def tick(self):
        self.period_value = self.period.get()
        if self.data is not None:
            x = 620 * self.pos / len(self.data)
            self.wave.coords("cursor", x, 0, x, 150)
        self.after(50, self.tick)

    def convert(self):
        paths = filedialog.askopenfilenames(filetypes=[("Аудіо", "*.wav *.flac *.mp3 *.ogg *.aiff")])
        folder = filedialog.askdirectory(title="Куди зберегти") if paths else ""
        if folder:
            try:
                done = convert(paths, self.fmt.get(), folder)
                self.status["text"] = f"Готово, файлів: {len(done)}"
            except (sf.LibsndfileError, OSError) as e:
                messagebox.showerror("Помилка", str(e))

    def close(self):
        self.stop()
        self.destroy()


if __name__ == "__main__":
    Player().mainloop()
