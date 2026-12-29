import numpy as np


def bresenham(x0, y0, x1, y1):
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    points = []
    while True:
        points.append((x0, y0))
        if x0 == x1 and y0 == y1:
            return points
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def bresenham_circle(xc, yc, r):
    x, y, d = 0, r, 3 - 2 * r
    points = set()
    while x <= y:
        for a, b in ((x, y), (y, x)):
            points |= {(xc + a, yc + b), (xc - a, yc + b), (xc + a, yc - b), (xc - a, yc - b)}
        if d < 0:
            d += 4 * x + 6
        else:
            d += 4 * (x - y) + 10
            y -= 1
        x += 1
    return sorted(points)


def mandelbrot(width, height, x_min=-2.2, x_max=0.8, y_min=-1.2, y_max=1.2, max_iter=80):
    re = np.linspace(x_min, x_max, width)
    im = np.linspace(y_max, y_min, height)
    c = re[None, :] + 1j * im[:, None]
    z = np.zeros_like(c)
    count = np.full(c.shape, max_iter, dtype=int)
    active = np.ones(c.shape, dtype=bool)
    for k in range(max_iter):
        z[active] = z[active] ** 2 + c[active]
        escaped = active & (np.abs(z) > 2)
        count[escaped] = k
        active &= ~escaped
    return count


def translate(dx, dy):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], float)


def scale(k, cx, cy):
    return translate(cx, cy) @ np.diag([k, k, 1.0]) @ translate(-cx, -cy)


def rotate(deg, cx, cy):
    a = np.radians(deg)
    r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return translate(cx, cy) @ r @ translate(-cx, -cy)


def apply(matrix, points):
    p = np.column_stack([np.asarray(points, float), np.ones(len(points))])
    return (p @ matrix.T)[:, :2]


def rle_encode(data):
    a = np.frombuffer(data, np.uint8)
    if a.size == 0:
        return b""
    starts = np.r_[0, np.flatnonzero(np.diff(a)) + 1]
    lengths = np.diff(np.r_[starts, a.size])
    out = bytearray()
    for value, length in zip(a[starts].tolist(), lengths.tolist()):
        while length > 255:
            out += bytes((255, value))
            length -= 255
        out += bytes((length, value))
    return bytes(out)


def rle_decode(code):
    a = np.frombuffer(code, np.uint8).reshape(-1, 2)
    return np.repeat(a[:, 1], a[:, 0]).tobytes()


def lzw_encode(data):
    table = {bytes((i,)): i for i in range(256)}
    w, codes = b"", []
    for i in range(len(data)):
        wc = w + data[i:i + 1]
        if wc in table:
            w = wc
        else:
            codes.append(table[w])
            if len(table) < 65536:
                table[wc] = len(table)
            w = data[i:i + 1]
    if w:
        codes.append(table[w])
    return np.array(codes, "<u2").tobytes()


def lzw_decode(code):
    codes = np.frombuffer(code, "<u2").tolist()
    if not codes:
        return b""
    table = {i: bytes((i,)) for i in range(256)}
    w = table[codes[0]]
    out = [w]
    for c in codes[1:]:
        entry = table[c] if c in table else w + w[:1]
        out.append(entry)
        if len(table) < 65536:
            table[len(table)] = w + entry[:1]
        w = entry
    return b"".join(out)
