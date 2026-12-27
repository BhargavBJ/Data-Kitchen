"""Write a cleaned image dataset as a zip that is ready to train on."""
import io
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from engine.image_core import classes_of, to_rgb_image, visible_boxes

PART_BYTES = 1024 * 1024 * 1024  # one array file up to here, unless asked for smaller parts
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

HOW_TO = """Cleaned image dataset

images/<split>/[class/]  the pictures
manifest.csv             one row per image: file, label, split and measurements
removed.csv              what was left out, and why
classes.json             class names, in the order their numbers use
labels/, data.yaml       YOLO boxes (datasets with boxes)
annotations.json         the same boxes in COCO form
masks/<split>/           masks, edited along with their images
dataset.npz or .h5       arrays, only when every image has the same size and mode
                         (several files named dataset_part001... when large)

    import numpy as np
    data = np.load("dataset.npz")
    X, y = data["images"], data["labels"]   # y: class numbers, or one 0/1 column per class
    train = data["splits"] == "train"
    names = data["classes"]
If the arrays were normalised, "mean" and "std" record how.
"""


def _paths(items, by_class):
    used, out = set(), []
    for item in items:
        keep_jpeg = item.path.suffix.lower() in (".jpg", ".jpeg")
        folder = [item.split or "train", *([item.label] if by_class and item.label else [])]
        folder = [part.replace("/", "_").replace("\\", "_") for part in folder]
        folder = [part if part not in (".", "..") else "_" for part in folder]
        stem, suffix, number = Path(item.name).stem, ".jpg" if keep_jpeg else ".png", 2
        unique = stem
        while "/".join(folder + [unique]).casefold() in used:
            unique, number = f"{stem}_{number}", number + 1
        used.add("/".join(folder + [unique]).casefold())
        out.append(("/".join(folder), unique, suffix))
    return out


def manifest(items, files=None):
    files = files or [i.name for i in items]
    rows = [
        {"file": file, "label": item.label if not item.boxes else "|".join(classes_of(item)), "split": item.split or "train",
         "width": item.metrics["width"], "height": item.metrics["height"], "mode": item.metrics["mode"],
         "brightness": round(item.metrics["brightness"], 1), "sharpness": round(item.metrics["sharpness"], 1)}
        for item, file in zip(items, files)
    ]
    table = pd.DataFrame(rows, columns=["file", "label", "split", "width", "height", "mode", "brightness", "sharpness"])
    if any(i.boxes for i in items):
        table["boxes"] = [len(visible_boxes(i)) for i in items]
    return table


def _pixels(image, grey):
    array = np.asarray(image if grey else image.convert("RGB"), dtype=np.uint8)
    return array[..., None] if grey else array


def _statistics(items, grey):
    """Per-channel mean and std of the training images only."""
    train = [i for i in items if i.split in ("", "train")] or items
    total, squares, count = 0.0, 0.0, 0
    for item in train:
        image = item.render()
        values = _pixels(image if image.mode in ("L", "RGB") else to_rgb_image(image), grey) / 255.0
        total = total + values.sum(axis=(0, 1))
        squares = squares + np.square(values).sum(axis=(0, 1))
        count += values.shape[0] * values.shape[1]
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
    return mean, np.where(std < 1e-6, 1, std)


class _Arrays:
    """Collect arrays image by image and write them out whenever a part is full."""

    def __init__(self, archive, items, classes, options):
        self.archive, self.items, self.options = archive, items, options
        first = items[0].metrics
        self.grey = first["mode"] == "L"
        self.shape = (first["height"], first["width"])
        self.classes = classes
        self.method = options.get("normalise")
        self.mean = self.std = None
        if self.method == "training mean and std":
            self.mean, self.std = _statistics(items, self.grey)
        elif self.method == "ImageNet":
            if self.grey:
                raise ValueError("ImageNet scaling needs colour images")
            self.mean, self.std = map(np.array, IMAGENET)
        size = self.shape[0] * self.shape[1] * (1 if self.grey else 3) * (4 if self.method else 1)
        self.per_part = max(1, options.get("part_bytes", PART_BYTES) // size)
        self.parts = (len(items) + self.per_part - 1) // self.per_part
        self.pictures, self.masks, self.rows, self.number = [], [], [], 0

    def add(self, index, item, image, mask, boxes):
        values = _pixels(image, self.grey)
        if self.method:
            values = values.astype(np.float32) / 255.0
            if self.mean is not None:
                values = (values - self.mean.astype(np.float32)) / self.std.astype(np.float32)
        if self.options.get("channels_first"):
            values = values.transpose(2, 0, 1)
        elif self.grey:
            values = values[..., 0]
        self.pictures.append(values)
        if any(i.mask for i in self.items):
            self.masks.append(np.zeros(self.shape, dtype=np.uint8) if mask is None else np.asarray(mask.convert("L"), dtype=np.uint8))
        self.rows.append((index, item, boxes))
        if len(self.pictures) == self.per_part:
            self.write()

    def _contents(self):
        data = {"images": np.stack(self.pictures),
                "splits": np.array([item.split or "train" for _, item, _ in self.rows]),
                "classes": np.array(self.classes or [""])}
        if any(i.boxes for i in self.items):
            # image (within this file), class number, left, top, right, bottom
            data["boxes"] = np.array([[row, self.classes.index(b[0]), *b[1:]] for row, (_, _, boxes) in enumerate(self.rows)
                                      for b in boxes], dtype=np.float32).reshape(-1, 6)
        elif any("|" in i.label for i in self.items):
            data["labels"] = np.array([[int(c in classes_of(item)) for c in self.classes] for _, item, _ in self.rows], dtype=np.uint8)
        else:
            data["labels"] = np.array([self.classes.index(item.label) if item.label else -1 for _, item, _ in self.rows], dtype=np.int64)
        if self.masks:
            data["masks"] = np.stack(self.masks)
        if self.mean is not None:
            data["mean"], data["std"] = self.mean.astype(np.float32), self.std.astype(np.float32)
        return data

    def write(self):
        if not self.pictures:
            return
        self.number += 1
        name = "dataset" if self.parts == 1 else f"dataset_part{self.number:03d}"
        data = self._contents()
        if self.options.get("hdf5"):
            import h5py

            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "part.h5"
                with h5py.File(path, "w") as file:
                    for key, value in data.items():
                        if value.dtype.kind == "U":
                            file.create_dataset(key, data=value.tolist(), dtype=h5py.string_dtype())
                        else:
                            file.create_dataset(key, data=value, compression="gzip" if value.ndim > 1 and value.size else None)
                self.archive.write(path, f"{name}.h5")
        else:
            content = io.BytesIO()
            np.savez_compressed(content, **data)
            self.archive.writestr(f"{name}.npz", content.getvalue())
        self.pictures, self.masks, self.rows = [], [], []


def export(items, removed, target, options=None):
    """Write the training-ready zip to `target`. Returns the manifest table."""
    options = options or {}
    if not items:
        raise ValueError("No images are left to export; loosen the removal limits")
    detection = any(i.boxes for i in items)
    masked = any(i.mask for i in items)
    multiple = any("|" in i.label for i in items)
    classes = sorted({name for i in items for name in classes_of(i)})
    places = _paths(items, by_class=not (detection or masked or multiple))
    files = [f"images/{folder}/{stem}{suffix}" for folder, stem, suffix in places]

    same_shape = len({(i.metrics["width"], i.metrics["height"], i.metrics["mode"] == "L") for i in items}) == 1
    if options.get("normalise") and not same_shape:
        raise ValueError("Normalised arrays need one size for every image: add the Resize step")
    coco = {"images": [], "annotations": [], "categories": [{"id": n + 1, "name": c} for n, c in enumerate(classes)]}

    with zipfile.ZipFile(target, "w") as archive:
        arrays = _Arrays(archive, items, classes, options) if same_shape else None
        for index, (item, (folder, stem, suffix), file) in enumerate(zip(items, places, files)):
            image, mask, _ = item.render(with_mask=True)
            if image.mode not in ("L", "RGB"):
                image = to_rgb_image(image)
            content = io.BytesIO()
            if suffix == ".jpg":
                image.save(content, "JPEG", quality=95)
            else:
                image.save(content, "PNG")
            archive.writestr(file, content.getvalue())
            boxes = visible_boxes(item)
            if mask is not None:
                content = io.BytesIO()
                (mask if mask.mode in ("1", "L", "P", "RGB", "RGBA", "I;16") else mask.convert("L")).save(content, "PNG")
                archive.writestr(f"masks/{folder}/{stem}.png", content.getvalue())
            if detection:
                width, height = image.size
                archive.writestr(f"labels/{folder}/{stem}.txt", "".join(
                    f"{classes.index(n)} {(x0 + x1) / 2 / width:.6f} {(y0 + y1) / 2 / height:.6f} "
                    f"{(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}\n" for n, x0, y0, x1, y1 in boxes))
                coco["images"].append({"id": index + 1, "file_name": file, "width": width, "height": height})
                for name, x0, y0, x1, y1 in boxes:
                    coco["annotations"].append({
                        "id": len(coco["annotations"]) + 1, "image_id": index + 1, "category_id": classes.index(name) + 1,
                        "bbox": [x0, y0, round(x1 - x0, 2), round(y1 - y0, 2)], "area": round((x1 - x0) * (y1 - y0), 2),
                        "iscrowd": 0})
            if arrays is not None:
                arrays.add(index, item, image, mask, boxes)
        if arrays is not None:
            arrays.write()

        table = manifest(items, files)
        archive.writestr("manifest.csv", table.to_csv(index=False))
        archive.writestr("removed.csv", pd.DataFrame(
            [{"file": i.name, "label": "|".join(classes_of(i)), "reason": reason} for i, reason in removed],
            columns=["file", "label", "reason"]).to_csv(index=False))
        archive.writestr("classes.json", json.dumps(classes))
        if detection:
            import yaml

            splits = sorted({i.split or "train" for i in items})
            data = {"path": ".", "train": "images/train", "names": dict(enumerate(classes))}
            data.update({key: f"images/{name}" for key, name in (("val", "validation"), ("test", "test")) if name in splits})
            data.setdefault("val", data["train"])
            archive.writestr("data.yaml", yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
            archive.writestr("annotations.json", json.dumps(coco))
        archive.writestr("README.txt", HOW_TO)
    return table
