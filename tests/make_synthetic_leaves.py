"""Draw a small synthetic leaf-image dataset for testing GINGER.

The images are NOT real specimens. Each class is a leaf outline drawn from a
simple polar curve (heart-shaped, lance-shaped, round), with random rotation,
size, colour, mottling and background, saved in one folder per class, which is
the layout GINGER expects. Use it to check that an installation works end to
end before pointing the pipeline at real data.

    python tests/make_synthetic_leaves.py --out synthetic_leaves --per-class 60
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _outline(shape, theta):
    """Radius of the leaf outline at each angle, in units of the leaf size."""
    if shape == "cordate":      # heart-shaped, with a notch at the base
        return 0.62 * (1 - np.sin(theta)) ** 0.6 + 0.12
    if shape == "lanceolate":   # long and narrow
        return 0.26 / np.sqrt((0.26 * np.cos(theta)) ** 2 + np.sin(theta) ** 2) * 0.9
    if shape == "orbicular":    # nearly round, slightly wavy margin
        return 0.62 + 0.04 * np.cos(7 * theta)
    raise ValueError(shape)


SHAPES = ("cordate", "lanceolate", "orbicular")


def draw_leaf(shape, rng, size=160):
    """Return one RGB image of a leaf of the given shape."""
    background = rng.integers(170, 235) + rng.normal(0, 6, (size, size, 3))
    image = Image.fromarray(np.clip(background, 0, 255).astype(np.uint8))
    theta = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    # A gentle random wobble so that no two outlines are identical.
    radius = _outline(shape, theta) * (1 + rng.uniform(0.02, 0.07) * np.sin(rng.integers(2, 6) * theta + rng.uniform(0, 2 * np.pi)))
    scale = size * rng.uniform(0.30, 0.42)
    angle = rng.uniform(0, 2 * np.pi)
    centre = size / 2 + rng.uniform(-0.06, 0.06, 2) * size
    x = centre[0] + scale * radius * np.cos(theta + angle)
    y = centre[1] + scale * radius * np.sin(theta + angle)
    green = (int(rng.integers(20, 70)), int(rng.integers(90, 160)), int(rng.integers(20, 70)))
    draw = ImageDraw.Draw(image)
    draw.polygon(list(zip(x.tolist(), y.tolist())), fill=green)
    # Pale mottling, loosely like the variegation of Hexastylis leaves.
    for _ in range(int(rng.integers(0, 6))):
        r = rng.uniform(0, 0.5) * scale
        a = rng.uniform(0, 2 * np.pi)
        px, py = centre[0] + r * np.cos(a), centre[1] + r * np.sin(a)
        spot = rng.uniform(0.03, 0.08) * size
        draw.ellipse([px - spot, py - spot, px + spot, py + spot],
                     fill=tuple(min(255, c + 60) for c in green))
    return image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))


def make_dataset(out_dir, per_class=60, size=160, seed=0):
    """Write per_class images of each shape under out_dir/<shape>/."""
    rng = np.random.default_rng(seed)
    for shape in SHAPES:
        class_dir = os.path.join(out_dir, shape)
        os.makedirs(class_dir, exist_ok=True)
        for i in range(per_class):
            draw_leaf(shape, rng, size).save(os.path.join(class_dir, f"{shape}_{i:03d}.png"))
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="synthetic_leaves", help="Folder to write the images to.")
    parser.add_argument("--per-class", type=int, default=60, help="Images per class.")
    parser.add_argument("--size", type=int, default=160, help="Image width and height in pixels.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    make_dataset(args.out, args.per_class, args.size, args.seed)
    print(f"Wrote {args.per_class * len(SHAPES)} images to {args.out}")
