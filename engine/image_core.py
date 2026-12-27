"""One image in a dataset, how its edits are applied, and what is measured about it.

Images are not all held in memory: each keeps a list of edits and is decoded when
something needs to look at it. Bounding boxes and masks are moved by the same edits.
"""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image

MAX_IMAGES = 30000


@dataclass(frozen=True)
class Edit:
    """A change to a picture.

    For a geometric edit `function(image)` returns (matrix, apply), where the 3x3
    matrix maps old pixel positions to new ones and `apply(picture, is_mask)` does it
    to the image or to its mask. Otherwise `function(image)` returns the new image.
    """
    function: object
    geometric: bool = False


@dataclass
class Item:
    path: Path
    name: str
    label: str = ""      # one class, or several joined with "|"
    split: str = ""
    edits: tuple = ()
    metrics: dict = field(default=None, repr=False)
    boxes: tuple = ()    # (class, left, top, right, bottom) in the original picture's pixels
    mask: Path = None
    where: str = ""      # path inside the dataset, used to match label files
    augmented: bool = False  # a changed copy added for training

    def render(self, with_mask=False):
        """The edited image; with `with_mask`, also (mask, matrix from original to edited)."""
        with Image.open(self.path) as source:
            image = source.copy()
            image.info = dict(source.info)
        mask = None
        if with_mask and self.mask:
            with Image.open(self.mask) as source:
                mask = source.copy()
            if mask.size != image.size:
                mask = mask.resize(image.size, Image.NEAREST)
        matrix = np.eye(3)
        for edit in self.edits:
            if edit.geometric:
                step, apply = edit.function(image)
                image = apply(image, False)
                mask = apply(mask, True) if mask is not None else None
                matrix = step @ matrix
            else:
                image = edit.function(image)
        return (image, mask, matrix) if with_mask else image


def classes_of(item):
    """Every class an image belongs to: from its boxes, else from its label."""
    if item.boxes:
        return sorted({box[0] for box in item.boxes})
    return item.label.split("|") if item.label else []


def stratum(item):
    """The one class used to keep proportions when splitting or balancing."""
    if item.boxes:
        names = [box[0] for box in item.boxes]
        return max(sorted(set(names)), key=names.count)
    return item.label


def visible_boxes(item):
    """Boxes where they are now, dropping those mostly cut off."""
    if not item.boxes:
        return []
    matrix = np.array(item.metrics["matrix"])
    width, height = item.metrics["width"], item.metrics["height"]
    kept = []
    for name, left, top, right, bottom in item.boxes:
        corners = np.array([[left, top, 1], [right, top, 1], [left, bottom, 1], [right, bottom, 1]]) @ matrix.T
        x0, y0 = corners[:, :2].min(axis=0)
        x1, y1 = corners[:, :2].max(axis=0)
        inside = (max(0, x0), max(0, y0), min(width, x1), min(height, y1))
        area = max(0, inside[2] - inside[0]) * max(0, inside[3] - inside[1])
        if inside[2] - inside[0] >= 1 and inside[3] - inside[1] >= 1 and area >= 0.25 * (x1 - x0) * (y1 - y0):
            kept.append((name, *(round(float(v), 2) for v in inside)))
    return kept


def to_rgb_image(image):
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")  # transparency becomes white, not black
        return Image.alpha_composite(white, rgba).convert("RGB")
    return image.convert("RGB")


def measure(image):
    grey = image.convert("L")
    grey.thumbnail((256, 256))
    pixels = np.asarray(grey, dtype=np.float32)
    edges = (4 * pixels[1:-1, 1:-1] - pixels[:-2, 1:-1] - pixels[2:, 1:-1]
             - pixels[1:-1, :-2] - pixels[1:-1, 2:]) if min(pixels.shape) > 2 else np.zeros(1)
    small = np.asarray(image.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    sample = to_rgb_image(image)
    sample.thumbnail((64, 64))
    channels = np.asarray(sample, dtype=np.int16)
    spread = float((channels.max(axis=2) - channels.min(axis=2)).mean())
    return {
        "width": image.width, "height": image.height, "mode": image.mode,
        "brightness": float(pixels.mean()), "contrast": float(pixels.std()), "sharpness": float(edges.var()),
        "colourful": spread > 4,
        "exact": hashlib.sha1(image.mode.encode() + str(image.size).encode() + image.tobytes()).hexdigest(),
        "look": int("".join("1" if bit else "0" for bit in (small[:, 1:] > small[:, :-1]).ravel()), 2),
    }


def measure_all(items):
    """Fill in metrics where missing. Returns the items that could not be read."""
    def one(item):
        if item.metrics is None:
            try:
                image, _, matrix = item.render(with_mask=True)
                item.metrics = {**measure(image), "matrix": matrix.tolist()}
            except Exception as error:  # Pillow raises many unrelated exception types
                return item, str(error) or type(error).__name__
        return None

    with ThreadPoolExecutor() as pool:
        return [bad for bad in pool.map(one, items) if bad]


def edited(items, function, geometric=False):
    edit = Edit(function, geometric)
    return [replace(i, edits=i.edits + (edit,), metrics=None) for i in items], []
