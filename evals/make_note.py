"""Draw the two test notes, with invented costs, in a handwriting font.

Run with: uv run --with pillow python evals/make_note.py (needs the Ink Free font from Windows)
"""

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK = "#24346b"
WORDS = [
    "June 2026, Flat 12  (all in EUR)",
    "I paid unless it says someone else did",
    "",
    "2/6   Groceries 47.30  - me 20, Mia 15.30, Ana 12",
    "5/6   Pizza 36  - all 3 of us",
    "9/6   Electricity 84, Mia paid  - all 3",
    "~14/6  Cinema 24  - me + Mia",  # ~ means crossed out
    "18/6  Cleaning stuff 15.60  - only Mia + Ana",
    "21/6  Internet 30, Ana paid - me half, rest Mia + Ana",
    "27/6  Mia's birthday cake 22  - me + Ana, not Mia!",
]
INITIALS = [
    "November",
    "Italian Restaurant: $367 (R, Y, H) - H",
    "Groceries: $579 (Y, S, H) - Y",
    "Uber to airport: $64.50 (R, Y) - R",
    "Internet: $85 (R, Y, H, S) - Y",
    "Movie night: $72 (Y, S, H, R) - S",
    "Costco: $248.40 (R, Y, S) - R",
    "Electricity: $132.60 (R, Y, H, S) - H",
    "Birthday gift: $90 (R, Y, H) - Y",
    "Pharmacy: $38.20 (S) - Y",
    "Gas for the trip: $110 (Y, H, S) - H",
    "Thai takeout: $56.75 (Y, H) - H",
    "Cleaning: $45 (R, Y, H, S) - S",
]


def draw(name: str, lines: list[str], width: int) -> None:
    rng = random.Random(4)
    height = 140 + 66 * len(lines)
    image = Image.new("RGB", (width, height), "#fdf8ea")
    page = ImageDraw.Draw(image)
    for y in range(92, height, 66):
        page.line([(0, y), (width, y)], fill="#c9d8ea", width=2)
    page.line([(70, 0), (70, height)], fill="#eab0a8", width=2)
    for row, line in enumerate(lines):
        text = line.lstrip("~")
        font = ImageFont.truetype("Inkfree.ttf", 43 if row == 0 else rng.randint(37, 40))
        layer = Image.new("RGBA", (width - 80, 80), (0, 0, 0, 0))
        pen = ImageDraw.Draw(layer)
        pen.text((4, 12), text, font=font, fill=INK, stroke_width=1, stroke_fill=INK)
        if line != text:
            end = pen.textlength(text, font=font)
            pen.line([(0, 44), (end / 2, 36), (end, 46)], fill=INK, width=5)
            pen.line([(10, 32), (end, 38)], fill=INK, width=4)
        layer = layer.rotate(rng.uniform(-0.6, 0.6), resample=Image.Resampling.BICUBIC)
        image.paste(layer, (86 + rng.randint(-6, 8), 32 + row * 66), layer)
    image.quantize(64).save(Path(__file__).with_name(name), optimize=True)


draw("note.png", WORDS, 1180)
draw("initials.png", INITIALS, 900)
