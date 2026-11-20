# готовит картинки для лр3: переводит исходные webp в png и рисует карты specular и emissive.
# запуск: python3 tools/prepare_pomni_textures.py (нужны numpy и pillow)
from pathlib import Path
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parent
src = root / "source_images"
out = root.parent / "assets" / "textures"
out.mkdir(parents=True, exist_ok=True)

# фон: просто перегоняем в png
Image.open(src / "circus.webp").convert("RGB").save(out / "circus.png")

backdrop = np.array([255, 236, 160], dtype=np.float32)

# персонажи: у картинок прозрачный фон, а шейдер читает только rgb, поэтому подкладываем под них светлый цвет.
# высоту ограничиваем 1024, чтобы текстуры были небольшими
def flatten(name):
    img = Image.open(src / (name + ".webp")).convert("RGBA")
    img = img.resize((round(img.width * 1024 / img.height), 1024), Image.LANCZOS)
    alpha = np.asarray(img.getchannel("A")).astype(np.float32) / 255.0
    rgb = np.asarray(img.convert("RGB")).astype(np.float32)
    flat = rgb * alpha[..., None] + backdrop * (1.0 - alpha[..., None])
    Image.fromarray(flat.astype(np.uint8)).save(out / (name + ".png"))
    return flat, alpha

for character in ["jax", "zooble", "ribbon", "caine"]:
    flatten(character)

flat, alpha = flatten("pomni")
# маска желтого (пуговицы, помпоны, воротник, манжеты, носки): много красного и зеленого, мало синего
r, g, b = flat[..., 0], flat[..., 1], flat[..., 2]
yellow = ((r > 190) & (g > 150) & (b < 130)).astype(np.float32)
# фон тоже желтый, его вырезаем по прозрачности
yellow *= (alpha > 0.9)

def save_gray(name, values):
    img = np.clip(values, 0.0, 1.0)
    Image.fromarray((np.stack([img] * 3, axis=-1) * 255).astype(np.uint8)).save(out / name)

# specular: блестит пластик (желтые детали), костюм тусклее
save_gray("pomni_spec.png", 0.25 + 0.75 * yellow)
# emissive: светятся желтые детали
save_gray("pomni_emissive.png", yellow * 0.9)

# пол в черно-белую клетку: 2 на 2 клетки, одна картинка = 2 единицы длины, то есть клетка = 1 единица
size = 256
cell = size // 2
ys, xs = np.mgrid[0:size, 0:size]
white_cell = ((xs // cell + ys // cell) % 2 == 0)
checker = np.where(white_cell[..., None], np.array([248, 244, 230]), np.array([22, 20, 20])).astype(np.uint8)
Image.fromarray(checker).save(out / "checker.png")
# specular: белые клетки глянцевые, черные матовее
save_gray("checker_spec.png", np.where(white_cell, 1.0, 0.3))

# лава и мрамор: карты строим из самих картинок
lava = np.asarray(Image.open(out / "lava.png").convert("RGB")).astype(np.float32) / 255.0
luma = lava @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
glow = np.clip((luma - 0.35) / 0.4, 0.0, 1.0)
Image.fromarray((lava * glow[..., None] * 255).astype(np.uint8)).save(out / "lava_emissive.png")
save_gray("lava_spec.png", np.full_like(luma, 0.1))

marble = np.asarray(Image.open(out / "marble.png").convert("RGB")).astype(np.float32) / 255.0
mluma = marble @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
save_gray("marble_spec.png", 0.3 + 0.7 * mluma)
print("ok")
