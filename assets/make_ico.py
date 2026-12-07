from pathlib import Path
from PIL import Image, ImageDraw

base = Path(__file__).resolve().parent
src = base / "pytorch.jpg"
out = base / "pytorch.ico"

img = Image.open(src).convert("RGBA")
size = max(img.size)
img = img.resize((size, size), Image.Resampling.LANCZOS)

radius = int(size * 0.18)
mask = Image.new("L", (size, size), 0)
ImageDraw.Draw(mask).rounded_rectangle((0, 0, size - 1, size - 1), radius=radius, fill=255)
img.putalpha(mask)

canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
canvas.alpha_composite(img)
canvas.save(out, format="ICO", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256) if s <= size])
print(out, img.size)
