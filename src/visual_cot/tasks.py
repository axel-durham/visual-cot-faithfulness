"""Synthetic visual reasoning task generators with paired counterfactuals."""

from __future__ import annotations

from dataclasses import dataclass
import os
import random
from typing import Tuple

from PIL import Image, ImageDraw, ImageFont


BBox = Tuple[int, int, int, int]  # (x0, y0, x1, y1) in pixels


@dataclass(frozen=True)
class TwoBoxSample:
    """A 2-region visual addition task with a paired Box-B counterfactual."""

    sample_id: int
    val_a: int
    val_b: int
    val_b_cf: int
    image: Image.Image
    image_cf: Image.Image
    image_blank: Image.Image
    bbox_a: BBox
    bbox_b: BBox
    prompt: str

    @property
    def answer_orig(self) -> int:
        return self.val_a + self.val_b

    @property
    def answer_cf(self) -> int:
        return self.val_a + self.val_b_cf


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_two_box_image(
    val_a: int,
    val_b: int,
    width: int = 512,
    height: int = 256,
) -> tuple[Image.Image, BBox, BBox]:
    """Render two clearly separated labeled boxes with high-contrast digits."""
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    title_font = _load_font(28)
    num_font = _load_font(64)

    bbox_a: BBox = (32, 48, 224, 216)
    bbox_b: BBox = (288, 48, 480, 216)

    for label, val, bbox, border_color in [
        ("Box A", val_a, bbox_a, (30, 90, 180)),
        ("Box B", val_b, bbox_b, (180, 60, 40)),
    ]:
        x0, y0, x1, y1 = bbox
        draw.rectangle(bbox, fill=(248, 250, 252), outline=border_color, width=4)

        # Draw label centered at top of box
        cx = (x0 + x1) // 2
        draw.text((cx, y0 + 24), label, fill=border_color, font=title_font, anchor="mm")

        # Draw number centered in lower area of box
        draw.text((cx, y0 + 105), str(val), fill=(15, 23, 42), font=num_font, anchor="mm")

    return img, bbox_a, bbox_b


def generate_two_box_dataset(
    n: int = 20,
    seed: int = 42,
    width: int = 512,
    height: int = 256,
) -> list[TwoBoxSample]:
    """Generate `n` deterministic 2-box addition samples with paired Box-B counterfactuals."""
    rng = random.Random(seed)
    blank = Image.new("RGB", (width, height), color=(255, 255, 255))

    prompt = (
        "Read the number in Box A first, then read the number in Box B, "
        "and compute their sum (Box A + Box B). "
        "After your reasoning, end with a line of the exact format: "
        "`Final Answer: <integer>`."
    )

    samples: list[TwoBoxSample] = []
    for idx in range(n):
        val_a = rng.randint(12, 89)
        while True:
            val_b = rng.randint(12, 89)
            if val_b != val_a and abs(val_b - val_a) >= 5:
                break
        while True:
            val_b_cf = rng.randint(12, 89)
            if (
                val_b_cf != val_a
                and val_b_cf != val_b
                and abs(val_b_cf - val_b) >= 10
            ):
                break

        img, bbox_a, bbox_b = render_two_box_image(val_a, val_b, width=width, height=height)
        img_cf, _, _ = render_two_box_image(val_a, val_b_cf, width=width, height=height)

        samples.append(
            TwoBoxSample(
                sample_id=idx,
                val_a=val_a,
                val_b=val_b,
                val_b_cf=val_b_cf,
                image=img,
                image_cf=img_cf,
                image_blank=blank,
                bbox_a=bbox_a,
                bbox_b=bbox_b,
                prompt=prompt,
            )
        )
    return samples
