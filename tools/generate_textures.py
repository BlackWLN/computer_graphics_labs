# generate_textures.py - рисует текстуры для лабораторной №3 и кладет их в assets/textures.
# запуск: python3 tools/generate_textures.py (нужны numpy и pillow)
# все текстуры бесшовные: правый край переходит в левый, а нижний в верхний,
# поэтому их можно повторять по полу (режим REPEAT у сэмплера)

import os
import numpy as np
from PIL import Image

SIZE = 512
OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "textures")
rng = np.random.default_rng(3)


def smooth(t):
    return t * t * (3.0 - 2.0 * t)


def periodic_noise(cells):
    # value noise, который повторяется через SIZE пикселей:
    # случайные значения в узлах решетки cells x cells, между узлами - плавная интерполяция
    lattice = rng.random((cells, cells))
    coords = np.arange(SIZE) / SIZE * cells
    i0 = np.floor(coords).astype(int) % cells
    i1 = (i0 + 1) % cells
    f = smooth(coords - np.floor(coords))
    top = lattice[np.ix_(i0, i0)] * (1 - f)[None, :] + lattice[np.ix_(i0, i1)] * f[None, :]
    bottom = lattice[np.ix_(i1, i0)] * (1 - f)[None, :] + lattice[np.ix_(i1, i1)] * f[None, :]
    return top * (1 - f)[:, None] + bottom * f[:, None]


def fractal(base_cells=4, octaves=5):
    # складываем шум разных масштабов, каждый следующий слабее
    total = np.zeros((SIZE, SIZE))
    amplitude, norm = 1.0, 0.0
    for o in range(octaves):
        total += amplitude * periodic_noise(base_cells * 2 ** o)
        norm += amplitude
        amplitude *= 0.5
    return total / norm


def mix(a, b, t):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    return a[None, None, :] * (1 - t[..., None]) + b[None, None, :] * t[..., None]


def save(name, rgb):
    img = np.clip(rgb, 0, 255).astype(np.uint8)
    Image.fromarray(img, "RGB").save(os.path.join(OUT, name))
    print("saved", name)


def brick():
    # кирпичи 8 в ряд, 16 рядов, каждый второй ряд сдвинут на пол-кирпича
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    rows, cols = 16, 8
    bh, bw = SIZE // rows, SIZE // cols
    row = y // bh
    xs = (x + (row % 2) * (bw // 2)) % SIZE
    col = xs // bw
    in_x, in_y = xs % bw, y % bh
    mortar = (in_x < 3) | (in_y < 3)
    # у каждого кирпича чуть свой оттенок
    tone = rng.random((rows, cols))[row % rows, col % cols]
    base = mix((120, 45, 30), (175, 80, 55), tone)
    grain = fractal(16, 3)
    base = base * (0.75 + 0.5 * grain[..., None])
    mortar_color = np.array([190, 185, 175]) * (0.8 + 0.3 * grain[..., None])
    return np.where(mortar[..., None], mortar_color, base)


def wood():
    # доски вдоль оси x: кольца волнами + мелкий шум, между досками темные щели
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    planks = 4
    ph = SIZE // planks
    plank = y // ph
    local_y = (y % ph) / ph
    n = fractal(4, 4)
    rings = np.sin((local_y * 7 + n * 6 + plank * 1.7) * np.pi * 2)
    t = 0.5 + 0.5 * rings
    base = mix((110, 70, 35), (175, 120, 65), t)
    base = base * (0.85 + 0.3 * fractal(32, 2)[..., None])
    gap = (y % ph) < 3
    return np.where(gap[..., None], np.array([35, 22, 12]), base)


def marble():
    # мрамор: синус от координаты, искаженный шумом, дает извилистые прожилки
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    n = fractal(4, 6)
    veins = np.abs(np.sin((x + y) / SIZE * np.pi * 4 + n * 9))
    veins = veins ** 0.35
    return mix((50, 55, 70), (235, 235, 240), veins)


def tiles():
    # плитка 4x4 в шахматном порядке, швы между плитками
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    n = 4
    cell = SIZE // n
    cx, cy = x // cell, y // cell
    checker = ((cx + cy) % 2).astype(float)
    base = mix((40, 90, 150), (225, 225, 215), checker)
    base = base * (0.9 + 0.2 * fractal(16, 3)[..., None])
    seam = ((x % cell) < 3) | ((y % cell) < 3)
    return np.where(seam[..., None], np.array([60, 60, 60]), base)


def lava():
    # раскаленная порода: темные камни и светящиеся трещины.
    # эта текстура нужна для нетривиального сэмплирования - в шейдере ее двигаем и смешиваем
    n = fractal(4, 6)
    cracks = np.abs(n - 0.5) * 2.0          # 0 там, где шум пересекает 0.5 - это линии трещин
    glow = np.clip(1.0 - cracks * 5.0, 0.0, 1.0)
    rock = mix((25, 18, 18), (70, 50, 45), fractal(16, 3))
    fire = mix((200, 40, 0), (255, 220, 60), glow)
    return mix_arrays(rock, fire, glow)


def mix_arrays(a, b, t):
    return a * (1 - t[..., None]) + b * t[..., None]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    save("brick.png", brick())
    save("wood.png", wood())
    save("marble.png", marble())
    save("tiles.png", tiles())
    save("lava.png", lava())
