"""Draw evals/note.png, an invented month of shared costs in a handwriting font.

Run with: uv run --with pillow python evals/make_note.py (needs the Ink Free font from Windows)
"""

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

LINES = [
    ("June 2026, Flat 12  (all in EUR)", 0),
    ("I paid unless it says someone else did", 0),
    ("", 0),
    ("2/6   Groceries 47.30  - me 20, Mia 15.30, Ana 12", 0),
    ("5/6   Pizza 36  - all 3 of us", 0),
    ("9/6   Electricity 84, Mia paid  - all 3", 0),
    ("14/6  Cinema 24  - me + Mia", 1),
    ("18/6  Cleaning stuff 15.60  - only Mia + Ana", 0),
    ("21/6  Internet 30, Ana paid - me half, rest Mia + Ana", 0),
    ("27/6  Mia's birthday cake 22  - me + Ana, not Mia!", 0),
]

rng = random.Random(4)
image = Image.new("RGB", (1180, 800), "#fdf8ea")
draw = ImageDraw.Draw(image)
for y in range(92, 800, 66):
    draw.line([(0, y), (1180, y)], fill="#c9d8ea", width=2)
draw.line([(70, 0), (70, 800)], fill="#eab0a8", width=2)
for row, (text, crossed_out) in enumerate(LINES):
    font = ImageFont.truetype("Inkfree.ttf", 43 if row == 0 else rng.randint(37, 40))
    layer = Image.new("RGBA", (1100, 80), (0, 0, 0, 0))
    pen = ImageDraw.Draw(layer)
    pen.text((4, 12), text, font=font, fill="#24346b", stroke_width=1, stroke_fill="#24346b")
    if crossed_out:
        width = pen.textlength(text, font=font)
        pen.line([(0, 44), (width / 2, 36), (width, 46)], fill="#24346b", width=5)
        pen.line([(10, 32), (width, 38)], fill="#24346b", width=4)
    layer = layer.rotate(rng.uniform(-0.6, 0.6), resample=Image.Resampling.BICUBIC)
    image.paste(layer, (86 + rng.randint(-6, 8), 32 + row * 66), layer)
image.quantize(64).save(Path(__file__).with_name("note.png"), optimize=True)
