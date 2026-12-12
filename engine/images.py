"""Clean an image classification dataset and export it ready for training.

Folder names are the labels. Images are not all held in memory: each keeps a list of
edits, and is decoded when something needs to look at it.
"""
import base64
import hashlib
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from ingestion.image_ingestion import IMAGE_EXTENSIONS

MAX_IMAGES = 30000
MAX_ARRAY_BYTES = 1024 ** 3
SPLIT_NAMES = {"train": "train", "training": "train", "test": "test", "testing": "test",
               "val": "validation", "valid": "validation", "validation": "validation"}


@dataclass
class Item:
    path: Path
    name: str
    label: str = ""
    split: str = ""
    edits: tuple = ()
    metrics: dict = field(default=None, repr=False)

    def render(self):
        with Image.open(self.path) as source:
            image = source.copy()
            image.info = dict(source.info)
        for edit in self.edits:
            image = edit(image)
        return image


def _measure(image):
    grey = image.convert("L")
    grey.thumbnail((256, 256))
    pixels = np.asarray(grey, dtype=np.float32)
    edges = (4 * pixels[1:-1, 1:-1] - pixels[:-2, 1:-1] - pixels[2:, 1:-1]
             - pixels[1:-1, :-2] - pixels[1:-1, 2:]) if min(pixels.shape) > 2 else np.zeros(1)
    small = np.asarray(image.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    return {
        "width": image.width, "height": image.height, "mode": image.mode,
        "brightness": float(pixels.mean()), "contrast": float(pixels.std()), "sharpness": float(edges.var()),
        "exact": hashlib.sha1(image.mode.encode() + str(image.size).encode() + image.tobytes()).hexdigest(),
        "look": int("".join("1" if bit else "0" for bit in (small[:, 1:] > small[:, :-1]).ravel()), 2),
    }


def _measure_all(items):
    """Fill in metrics where missing. Returns the items that could not be read."""
    def one(item):
        if item.metrics is None:
            try:
                item.metrics = _measure(item.render())
            except Exception as error:  # Pillow raises many unrelated exception types
                return item, str(error) or type(error).__name__
        return None

    with ThreadPoolExecutor() as pool:
        return [bad for bad in pool.map(one, items) if bad]


def scan(folder):
    """Every image under `folder`, with labels and splits read from the folder names.

    Returns (items, unreadable, warnings).
    """
    folder = Path(folder)
    files = sorted(f for f in folder.rglob("*") if f.is_file() and "__MACOSX" not in f.parts)
    images = [f for f in files if f.suffix.lower() in IMAGE_EXTENSIONS]
    if not images:
        raise ValueError("There are no images here")
    warnings = []
    if len(images) > MAX_IMAGES:
        warnings.append(f"Only the first {MAX_IMAGES} of {len(images)} images were loaded")
    if any(f.suffix.lower() in (".xml", ".json") for f in files) or \
            any(f.suffix.lower() == ".txt" and f.with_suffix(".jpg").exists() for f in files):
        warnings.append("Annotation files were found. Bounding boxes are not updated or exported, "
                        "so use this for classification only.")

    items = []
    for file in images[:MAX_IMAGES]:
        parts = file.relative_to(folder).parts[:-1]
        split = next((SPLIT_NAMES[p.casefold()] for p in parts if p.casefold() in SPLIT_NAMES), "")
        labels = [p for p in parts if p.casefold() not in SPLIT_NAMES]
        items.append(Item(file, file.name, labels[-1] if labels else "", split))

    unreadable = _measure_all(items)
    broken = {id(item) for item, _ in unreadable}
    return [i for i in items if id(i) not in broken], [(i, "Corrupt or unreadable") for i, _ in unreadable], warnings


# ---------- steps ----------
# A step takes the list of items and returns (kept items, [(removed item, reason)]).

def _keep(items, good, reason):
    return [i for i in items if good(i.metrics)], [(i, reason) for i in items if not good(i.metrics)]


def _edit(items, function):
    return [replace(i, edits=i.edits + (function,), metrics=None) for i in items], []


def exact_duplicates(items):
    seen, kept, gone = {}, [], []
    for item in items:
        first = seen.setdefault(item.metrics["exact"], item)
        if first is item:
            kept.append(item)
        else:
            gone.append((item, f"Same image as {first.name}"))
    return kept, gone


def near_duplicates(items, distance=4):
    # Two hashes within `distance` bits must share at least one of distance+1 slices.
    slices = int(distance) + 1
    if not 0 <= distance <= 12:
        raise ValueError("the difference allowed must be between 0 and 12")
    width = 64 // slices
    buckets, kept, gone = [{} for _ in range(slices)], [], []
    for item in items:
        look = item.metrics["look"]
        keys = [(look >> (n * width)) & ((1 << width) - 1) for n in range(slices)]
        match = next((other for n, key in enumerate(keys) for other in buckets[n].get(key, ())
                      if bin(look ^ other.metrics["look"]).count("1") <= distance), None)
        if match is not None:
            gone.append((item, f"Looks like {match.name}"))
            continue
        kept.append(item)
        for n, key in enumerate(keys):
            buckets[n].setdefault(key, []).append(item)
    return kept, gone


def conflicting_labels(items):
    """The same picture filed under two classes: remove every copy."""
    labels = {}
    for item in items:
        labels.setdefault(item.metrics["exact"], set()).add(item.label)
    bad = {key for key, found in labels.items() if len(found) > 1}
    return _keep(items, lambda m: m["exact"] not in bad, "Same image in different classes")


def remove_blurry(items, minimum=60):
    return _keep(items, lambda m: m["sharpness"] >= minimum, "Too blurry")


def remove_dark(items, minimum=30):
    return _keep(items, lambda m: m["brightness"] >= minimum, "Too dark")


def remove_bright(items, maximum=225):
    return _keep(items, lambda m: m["brightness"] <= maximum, "Too bright")


def remove_flat(items, minimum=10):
    return _keep(items, lambda m: m["contrast"] >= minimum, "Almost a single colour")


def remove_small(items, pixels=64):
    return _keep(items, lambda m: min(m["width"], m["height"]) >= pixels, "Too small")


def remove_stretched(items, ratio=3):
    return _keep(items, lambda m: max(m["width"], m["height"]) / min(m["width"], m["height"]) <= ratio,
                 "Extreme shape")


def fix_rotation(items):
    return _edit(items, ImageOps.exif_transpose)


def _to_rgb(image):
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")  # transparency becomes white, not black
        return Image.alpha_composite(white, rgba).convert("RGB")
    return image.convert("RGB")


def to_rgb(items):
    return _edit(items, _to_rgb)


def grayscale(items):
    return _edit(items, lambda image: image.convert("L"))


def resize(items, width=224, height=224, fit="pad"):
    size = (int(width), int(height))
    if not all(8 <= side <= 2048 for side in size):
        raise ValueError("width and height must be between 8 and 2048")

    def change(image):
        image = image.convert("L") if image.mode == "L" else _to_rgb(image)
        if fit == "stretch":
            return image.resize(size, Image.LANCZOS)
        if fit == "crop":
            return ImageOps.fit(image, size, Image.LANCZOS)
        return ImageOps.pad(image, size, Image.LANCZOS, color=0)

    return _edit(items, change)


def _on_rgb(function):
    return lambda image: function(image if image.mode in ("L", "RGB") else _to_rgb(image))


def auto_contrast(items):
    return _edit(items, _on_rgb(lambda image: ImageOps.autocontrast(image, cutoff=1)))


def equalize(items):
    return _edit(items, _on_rgb(ImageOps.equalize))


def denoise(items):
    return _edit(items, _on_rgb(lambda image: image.filter(ImageFilter.MedianFilter(3))))


def sharpen(items):
    return _edit(items, _on_rgb(lambda image: image.filter(ImageFilter.SHARPEN)))


def balance(items):
    """Cut every class down to the size of the smallest."""
    groups = {}
    for item in items:
        groups.setdefault(item.label, []).append(item)
    if len(groups) < 2:
        return items, []
    smallest = min(len(g) for g in groups.values())
    random = np.random.default_rng(0)
    chosen = {id(group[n]) for group in groups.values()
              for n in random.choice(len(group), smallest, replace=False)}
    return [i for i in items if id(i) in chosen], [(i, "Removed to balance classes") for i in items if id(i) not in chosen]


def split(items, validation=15, test=15):
    """Assign train/validation/test within each class, replacing folder splits."""
    if validation < 0 or test < 0 or validation + test >= 100:
        raise ValueError("validation plus test must be below 100")
    groups = {}
    for index, item in enumerate(items):
        groups.setdefault(item.label, []).append(index)
    random = np.random.default_rng(0)
    out = list(items)
    for indexes in groups.values():
        order = random.permutation(indexes)
        held = int(round(len(order) * test / 100))
        checked = int(round(len(order) * validation / 100))
        for position, index in enumerate(order):
            name = "test" if position < held else "validation" if position < held + checked else "train"
            out[index] = replace(items[index], split=name)
    return out, []


def _augmented(items, suffix, function):
    # Only training images are augmented, so evaluation stays honest.
    made = [replace(i, name=f"{Path(i.name).stem}_{suffix}{Path(i.name).suffix}", edits=i.edits + (function,), metrics=None)
            for i in items if i.split in ("", "train")]
    if len(items) + len(made) > MAX_IMAGES * 3:
        raise ValueError("augmentation would create too many images")
    return items + made, []


def augment_flip(items):
    return _augmented(items, "flip", ImageOps.mirror)


def augment_rotate(items, degrees=15):
    return _augmented(items, "rot", lambda image: image.rotate(degrees, resample=Image.BICUBIC))


def augment_brightness(items, percent=25):
    return _augmented(items, "light", _on_rgb(lambda image: ImageEnhance.Brightness(image).enhance(1 + percent / 100)))


def _number(name, label, default):
    return {"name": name, "label": label, "type": "number", "default": default}


# name -> (function, group, label, description, settings), in the order they run
STEPS = {}


def _register(group, name, function, label, description, *params):
    STEPS[name] = (function, group, label, description, list(params))


_register("Fix", "fix_rotation", fix_rotation, "Fix rotation", "Apply the camera's orientation tag")
_register("Fix", "to_rgb", to_rgb, "Convert to RGB", "Three colour channels for every image")
_register("Remove bad images", "conflicting_labels", conflicting_labels, "Remove label conflicts", "One picture in two classes")
_register("Remove bad images", "exact_duplicates", exact_duplicates, "Remove duplicates", "Identical pixels")
_register("Remove bad images", "near_duplicates", near_duplicates, "Remove look-alikes", "Resized or re-saved copies", _number("distance", "Difference allowed (0-12)", 4))
_register("Remove bad images", "remove_small", remove_small, "Remove tiny images", "Shorter side below a limit", _number("pixels", "Minimum pixels", 64))
_register("Remove bad images", "remove_stretched", remove_stretched, "Remove odd shapes", "Very long or very thin", _number("ratio", "Longest to shortest side", 3))
_register("Remove bad images", "remove_blurry", remove_blurry, "Remove blurry", "Low edge detail", _number("minimum", "Minimum sharpness", 60))
_register("Remove bad images", "remove_dark", remove_dark, "Remove too dark", "Average brightness 0-255", _number("minimum", "Minimum brightness", 30))
_register("Remove bad images", "remove_bright", remove_bright, "Remove washed out", "Average brightness 0-255", _number("maximum", "Maximum brightness", 225))
_register("Remove bad images", "remove_flat", remove_flat, "Remove blank", "Almost one colour", _number("minimum", "Minimum contrast", 10))
_register("Enhance", "denoise", denoise, "Reduce noise", "Median filter")
_register("Enhance", "auto_contrast", auto_contrast, "Auto contrast", "Stretch the tonal range")
_register("Enhance", "equalize", equalize, "Equalize", "Spread brightness evenly")
_register("Enhance", "sharpen", sharpen, "Sharpen", "Crisper edges")
_register("Shape for training", "grayscale", grayscale, "Grayscale", "One channel")
_register("Shape for training", "resize", resize, "Resize", "One size for every image; needed for the array file",
          _number("width", "Width", 224), _number("height", "Height", 224),
          {"name": "fit", "label": "How", "type": "choice", "choices": ["pad", "crop", "stretch"], "default": "pad"})
_register("Dataset", "balance", balance, "Balance classes", "Same number of images in each class")
_register("Dataset", "split", split, "Train / validation / test", "Replaces any existing folder split",
          _number("validation", "Validation %", 15), _number("test", "Test %", 15))
_register("Augment (training only)", "augment_flip", augment_flip, "Add mirrored copies", "Skip for text or one-sided objects")
_register("Augment (training only)", "augment_rotate", augment_rotate, "Add rotated copies", "Turn slightly", _number("degrees", "Degrees", 15))
_register("Augment (training only)", "augment_brightness", augment_brightness, "Add brighter copies", "Change the lighting", _number("percent", "Percent", 25))

RECOMMENDED = ["fix_rotation", "to_rgb", "conflicting_labels", "exact_duplicates", "remove_small", "resize", "split"]


def clean(items, steps):
    """Run (name, settings) steps. Returns (items, removed, report)."""
    removed, report = [], []
    for step in steps:
        name, params = (step, {}) if isinstance(step, str) else step
        if name not in STEPS:
            raise ValueError(f"Unknown image step: {name}")
        function, _, label, _, _ = STEPS[name]
        _measure_all(items)
        broken = [i for i in items if i.metrics is None]
        items = [i for i in items if i.metrics is not None]
        removed += [(i, f"Could not be processed before {label}") for i in broken]
        before = len(items)
        try:
            items, gone = function(items, **params)
        except (TypeError, KeyError) as error:
            raise ValueError(f"{label} failed: {error}") from error
        removed += [(i, reason) for i, reason in gone]
        report.append({
            "step": name, "label": label,
            "rows_removed": len(gone), "columns_removed": 0,
            "added": max(0, len(items) + len(gone) - before),
            "cells_changed": 0,
        })
    removed += [(i, "Could not be processed") for i, _ in _measure_all(items)]
    return [i for i in items if i.metrics is not None], removed, report


def summarize(items):
    classes = {}
    for item in items:
        classes[item.label or "(no label)"] = classes.get(item.label or "(no label)", 0) + 1
    sizes = {(i.metrics["width"], i.metrics["height"]) for i in items}
    return {"images": len(items), "classes": dict(sorted(classes.items())), "sizes": len(sizes)}


def thumbnails(entries, limit=12):
    """[(item, caption)] -> small previews, spread across the list."""
    if len(entries) > limit:
        entries = [entries[int(n)] for n in np.linspace(0, len(entries) - 1, limit)]
    out = []
    for item, caption in entries:
        try:
            image = _to_rgb(item.render())
            image.thumbnail((128, 128))
            content = io.BytesIO()
            image.save(content, "JPEG", quality=80)
            source = "data:image/jpeg;base64," + base64.b64encode(content.getvalue()).decode()
        except Exception:  # a corrupt file has no preview
            source = ""
        out.append({"src": source, "name": item.name, "caption": caption})
    return out


def manifest(items, paths=None):
    paths = paths or [i.name for i in items]
    return pd.DataFrame([
        {"file": path, "label": item.label, "split": item.split or "train",
         "width": item.metrics["width"], "height": item.metrics["height"], "mode": item.metrics["mode"],
         "brightness": round(item.metrics["brightness"], 1), "sharpness": round(item.metrics["sharpness"], 1)}
        for item, path in zip(items, paths)
    ], columns=["file", "label", "split", "width", "height", "mode", "brightness", "sharpness"])


HOW_TO = """Cleaned image dataset

images/<split>/<class>/  the pictures
manifest.csv             one row per image: file, label, split and measurements
removed.csv              what was left out, and why
dataset.npz              only when every image has the same size and mode:

    import numpy as np
    data = np.load("dataset.npz")
    X, y = data["images"], data["labels"]          # uint8 images, integer labels
    train = data["splits"] == "train"
    names = data["classes"]                        # names[y[i]] is the class of X[i]
"""


def export(items, removed, target):
    """Write the training-ready zip to `target`. Returns the manifest table."""
    if not items:
        raise ValueError("No images are left to export; loosen the removal limits")
    classes = sorted({i.label for i in items})
    used, paths = set(), []
    for item in items:
        keep_jpeg = item.path.suffix.lower() in (".jpg", ".jpeg")
        parts = ["images", item.split or "train", *([item.label] if item.label else [])]
        stem, suffix, number = Path(item.name).stem, ".jpg" if keep_jpeg else ".png", 2
        path = "/".join(parts + [stem + suffix])
        while path.casefold() in used:
            path, number = "/".join(parts + [f"{stem}_{number}{suffix}"]), number + 1
        used.add(path.casefold())
        paths.append(path)

    shapes = {(i.metrics["width"], i.metrics["height"], i.metrics["mode"] == "L") for i in items}
    arrays = None
    if len(shapes) == 1:
        width, height, grey = next(iter(shapes))
        shape = (len(items), height, width) if grey else (len(items), height, width, 3)
        if np.prod(shape, dtype=np.int64) <= MAX_ARRAY_BYTES:
            arrays = np.empty(shape, dtype=np.uint8)

    with zipfile.ZipFile(target, "w") as archive:
        for index, (item, path) in enumerate(zip(items, paths)):
            image = item.render()
            if image.mode not in ("L", "RGB"):
                image = _to_rgb(image)
            content = io.BytesIO()
            if path.endswith(".jpg"):
                image.save(content, "JPEG", quality=95)
            else:
                image.save(content, "PNG")
            archive.writestr(path, content.getvalue())
            if arrays is not None:
                arrays[index] = np.asarray(image if arrays.ndim == 3 else image.convert("RGB"))

        table = manifest(items, paths)
        archive.writestr("manifest.csv", table.to_csv(index=False))
        archive.writestr("removed.csv", pd.DataFrame(
            [{"file": i.name, "label": i.label, "reason": reason} for i, reason in removed],
            columns=["file", "label", "reason"]).to_csv(index=False))
        archive.writestr("classes.json", json.dumps(classes))
        archive.writestr("README.txt", HOW_TO)
        if arrays is not None:
            content = io.BytesIO()
            np.savez_compressed(content, images=arrays,
                                labels=np.array([classes.index(i.label) for i in items], dtype=np.int64),
                                splits=np.array([i.split or "train" for i in items]),
                                classes=np.array(classes))
            archive.writestr("dataset.npz", content.getvalue())
    return table
