"""Clean an image dataset and export it ready for training.

The pieces: image_core (one image and its edits), image_steps (what can be done),
image_export (writing the result) and ingestion/annotations (labels, boxes, masks).
"""
import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from engine.image_core import MAX_IMAGES, Item, classes_of, measure_all, to_rgb_image, visible_boxes
from engine.image_export import export, manifest
from engine.image_steps import EXPORT_STEPS, NEEDS_METRICS, RECOMMENDED, STEPS
from ingestion import annotations
from ingestion.image_ingestion import IMAGE_EXTENSIONS

SPLIT_NAMES = {"train": "train", "training": "train", "test": "test", "testing": "test",
               "val": "validation", "valid": "validation", "validation": "validation"}
# Folder names that only say "pictures live here", not what they show.
GENERIC_FOLDERS = {"images", "image", "img", "imgs", "jpegimages", "data", "dataset", "photos", "pictures"}
ANNOTATION_EXTENSIONS = (".txt", ".xml", ".json", ".yaml", ".yml", ".csv", ".tsv", ".names", ".labels")


def scan(folder):
    """Every image under `folder`, with its labels, splits, boxes and masks.

    Returns (items, unreadable, warnings).
    """
    folder = Path(folder)
    files = sorted(f for f in folder.rglob("*")
                   if f.is_file() and "__MACOSX" not in f.parts and not f.name.startswith("."))
    pictures = [f for f in files if f.suffix.lower() in IMAGE_EXTENSIONS]
    masks = [f for f in pictures if annotations.is_mask(f.relative_to(folder))]
    images = [f for f in pictures if f not in set(masks)]
    if not images:
        images, masks = pictures, []
    if not images:
        raise ValueError("There are no images here")
    warnings = []
    if len(images) > MAX_IMAGES:
        warnings.append(f"Only the first {MAX_IMAGES} of {len(images)} images were loaded")

    items = []
    for file in images[:MAX_IMAGES]:
        where = file.relative_to(folder)
        parts = where.parts[:-1]
        split = next((SPLIT_NAMES[p.casefold()] for p in parts if p.casefold() in SPLIT_NAMES), "")
        labels = [p for p in parts if p.casefold() not in SPLIT_NAMES and p.casefold() not in GENERIC_FOLDERS]
        items.append(Item(file, file.name, labels[-1] if labels else "", split, where=where.as_posix()))

    unreadable = measure_all(items)
    broken = {id(item) for item, _ in unreadable}
    items = [i for i in items if id(i) not in broken]

    others = [f for f in files if f.suffix.lower() in ANNOTATION_EXTENSIONS]
    items, box_format = annotations.add_boxes(items, others)
    if masks:
        items = annotations.pair_masks(items, masks)
    if box_format or any(i.mask for i in items):
        # With boxes or masks, folder names are organisation rather than classes.
        for item in items:
            item.label = ""
    if box_format:
        warnings.append(f"{box_format} boxes found on {sum(bool(i.boxes) for i in items)} images")
    if any(i.mask for i in items):
        warnings.append(f"Masks found for {sum(bool(i.mask) for i in items)} images")
    return items, [(i, "Corrupt or unreadable") for i, _ in unreadable], warnings


def label_tables(folder, items):
    """Tables in the dataset that name its images: {name: (table, (file column, label columns))}."""
    found = {}
    for file in sorted(Path(folder).rglob("*")):
        if file.suffix.lower() not in (".csv", ".tsv", ".json") or "__MACOSX" in file.parts or len(found) >= 10:
            continue
        table = annotations.read_table(file)
        if table is None or table.empty:
            continue
        guess = annotations.guess_columns(table, items)
        if guess:
            found[file.relative_to(folder).as_posix()] = (table, guess)
    return found


def clean(items, steps, options=None):
    """Run (name, settings) steps. Returns (items, removed, report).

    Export settings chosen by the recipe are written into `options`.
    """
    removed, report = [], []
    options = {} if options is None else options
    for step in steps:
        name, params = (step, {}) if isinstance(step, str) else step[:2]
        if name not in STEPS:
            raise ValueError(f"Unknown image step: {name}")
        function, _, label, _, _ = STEPS[name]
        entry = {"step": name, "label": label, "rows_removed": 0, "columns_removed": 0, "added": 0, "cells_changed": 0}
        report.append(entry)
        try:
            if name in EXPORT_STEPS:
                function(options, **params)
                entry["note"] = "Applies to the download"
                continue
            if name in NEEDS_METRICS:  # decoding every picture is slow, so only when needed
                measure_all(items)
                removed += [(i, f"Could not be processed before {label}") for i in items if i.metrics is None]
                items = [i for i in items if i.metrics is not None]
            before = len(items)
            items, gone = function(items, **params)
        except (ValueError, TypeError, KeyError, ImportError, RuntimeError) as error:
            raise ValueError(f"{label} failed: {error}") from error
        removed += gone
        entry["rows_removed"] = len(gone)
        entry["added"] = max(0, len(items) + len(gone) - before)
    removed += [(i, "Could not be processed") for i, _ in measure_all(items)]
    return [i for i in items if i.metrics is not None], removed, report


def summarize(items):
    classes = {}
    for item in items:
        for name in classes_of(item) or ["(no label)"]:
            classes[name] = classes.get(name, 0) + 1
    sizes = {(i.metrics["width"], i.metrics["height"]) for i in items}
    return {"images": len(items), "classes": dict(sorted(classes.items())), "sizes": len(sizes),
            "boxes": sum(len(visible_boxes(i)) for i in items), "masks": sum(bool(i.mask) for i in items)}


def _preview(item):
    """A small picture with its boxes and mask drawn on."""
    if item.boxes and item.metrics is None:  # removed before it was ever measured
        measure_all([item])
    image, mask, _ = item.render(with_mask=True)
    image = to_rgb_image(image)
    if mask is not None:
        shown = np.asarray(mask.convert("L")) > 0
        pixels = np.asarray(image, dtype=np.float32).copy()
        pixels[shown] = 0.5 * pixels[shown] + 0.5 * np.array([255, 120, 10])
        image = Image.fromarray(pixels.astype(np.uint8))
    scale = min(1.0, 160 / max(image.size))
    image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)
    if item.boxes:
        draw = ImageDraw.Draw(image)
        for _, x0, y0, x1, y1 in visible_boxes(item):
            draw.rectangle([x0 * scale, y0 * scale, max(x0, x1 - 1) * scale, max(y0, y1 - 1) * scale],
                           outline=(255, 122, 10), width=2)
    return image


def thumbnails(entries, limit=12):
    """[(item, caption)] -> small previews, spread across the list."""
    if len(entries) > limit:
        entries = [entries[int(n)] for n in np.linspace(0, len(entries) - 1, limit)]
    out = []
    for item, caption in entries:
        try:
            content = io.BytesIO()
            _preview(item).save(content, "JPEG", quality=85)
            source = "data:image/jpeg;base64," + base64.b64encode(content.getvalue()).decode()
        except Exception:  # a corrupt file has no preview
            source = ""
        out.append({"src": source, "name": item.name, "caption": caption})
    return out
