"""Find what comes with a set of images: bounding boxes, masks and label tables.

Understands YOLO text files, Pascal VOC XML, COCO JSON, mask images, and CSV or JSON
tables that give each file its class.
"""
import json
import re
import xml.etree.ElementTree as ElementTree
from dataclasses import replace
from pathlib import Path

import pandas as pd
from PIL import Image

from ingestion.image_ingestion import IMAGE_EXTENSIONS

MASK_FOLDERS = {"masks", "mask", "segmentation", "segmentations", "segmentationclass", "gt_masks", "groundtruth", "ground_truth"}
MASK_SUFFIX = re.compile(r"[_-](mask|segmentation|seg|gt)$", re.IGNORECASE)
MAX_TABLE_ROWS = 500_000


def is_mask(relative):
    """True for a picture that is a mask of another one."""
    return any(part.casefold() in MASK_FOLDERS for part in relative.parts[:-1]) or bool(MASK_SUFFIX.search(relative.stem))


def pair_masks(items, masks):
    """Give each item the mask that shares its name (and, if several do, its split folder)."""
    by_stem = {}
    for mask in masks:
        by_stem.setdefault(MASK_SUFFIX.sub("", mask.stem).casefold(), []).append(mask)
    out = []
    for item in items:
        found = by_stem.get(Path(item.where).stem.casefold(), [])
        if len(found) > 1:
            parts = {p.casefold() for p in Path(item.where).parts}
            found = sorted(found, key=lambda m: -len(parts & {p.casefold() for p in m.parts}))
        out.append(replace(item, mask=found[0]) if found else item)
    return out


def _size(path):
    with Image.open(path) as image:
        return image.size


# ---------- YOLO ----------

def _yolo_names(files):
    """Class names from data.yaml or classes.txt, by number."""
    for file in files:
        if file.suffix.lower() in (".yaml", ".yml"):
            import yaml

            try:
                content = yaml.safe_load(file.read_text(encoding="utf-8", errors="replace"))
            except yaml.YAMLError:
                continue
            names = content.get("names") if isinstance(content, dict) else None
            if isinstance(names, list):
                return dict(enumerate(map(str, names)))
            if isinstance(names, dict):
                return {int(k): str(v) for k, v in names.items() if str(k).isdigit()}
    for file in files:
        if file.name.casefold() in ("classes.txt", "obj.names", "_darknet.labels"):
            lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
            return dict(enumerate(line.strip() for line in lines if line.strip()))
    return {}


def _yolo_lines(path):
    """[(class number, x0, y0, x1, y1)] as fractions, or None if this is not a label file."""
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except (UnicodeDecodeError, OSError):
        return None
    boxes = []
    for line in filter(None, (line.strip() for line in lines)):
        parts = line.split()
        try:
            number, values = int(parts[0]), [float(v) for v in parts[1:]]
        except (ValueError, IndexError):
            return None
        if any(not -0.01 <= v <= 1.01 for v in values):
            return None
        if len(values) == 4:
            cx, cy, w, h = values
            boxes.append((number, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        elif len(values) >= 6 and len(values) % 2 == 0:  # an outline: take its bounds
            xs, ys = values[0::2], values[1::2]
            boxes.append((number, min(xs), min(ys), max(xs), max(ys)))
        else:
            return None
    return boxes


def _yolo(items, files):
    texts = {f for f in files if f.suffix.lower() == ".txt"}
    if not texts:
        return {}
    names, found = _yolo_names(files), {}
    for position, item in enumerate(items):
        beside = item.path.with_suffix(".txt")
        parts = list(item.path.with_suffix(".txt").parts)
        swapped = None
        for index in range(len(parts) - 2, -1, -1):
            if parts[index].casefold() == "images":
                swapped = Path(*parts[:index], "labels", *parts[index + 1:])
                break
        label_file = next((c for c in (beside, swapped) if c and c in texts), None)
        lines = _yolo_lines(label_file) if label_file else None
        if lines:
            width, height = _size(item.path)
            found[position] = tuple((names.get(n, f"class{n}"), x0 * width, y0 * height, x1 * width, y1 * height)
                                    for n, x0, y0, x1, y1 in lines)
    return found


# ---------- Pascal VOC ----------

def _voc(items, files):
    by_stem = {}
    for position, item in enumerate(items):
        by_stem.setdefault(Path(item.where).stem.casefold(), []).append(position)
    found = {}
    for file in (f for f in files if f.suffix.lower() == ".xml"):
        try:
            content = file.read_bytes()
            if b"<!DOCTYPE" in content:  # no document types: they can expand without limit
                continue
            root = ElementTree.fromstring(content)
            if root.tag != "annotation":
                continue
            boxes = []
            for thing in root.findall("object"):
                box = thing.find("bndbox")
                values = [float(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax")]
                boxes.append((thing.findtext("name", "object").strip(), *values))
        except (ElementTree.ParseError, AttributeError, TypeError, ValueError, OSError):
            continue
        stem = Path(root.findtext("filename") or file.name).stem.casefold()
        matches = by_stem.get(stem) or by_stem.get(file.stem.casefold()) or []
        if len(matches) > 1:
            parts = {p.casefold() for p in file.parts}
            matches = sorted(matches, key=lambda m: -len(parts & {p.casefold() for p in Path(items[m].where).parts}))
        if matches and boxes:
            found[matches[0]] = tuple(boxes)
    return found


# ---------- COCO ----------

def _read_json(file):
    try:
        return json.loads(file.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, ValueError, OSError):
        return None


def _is_coco(content):
    return isinstance(content, dict) and all(isinstance(content.get(k), list) for k in ("images", "annotations", "categories"))


def _coco(items, files):
    found = {}
    by_name = {}
    for position, item in enumerate(items):
        by_name.setdefault(Path(item.where).name.casefold(), []).append(position)
    for file in (f for f in files if f.suffix.lower() == ".json"):
        content = _read_json(file)
        if not _is_coco(content):
            continue
        try:
            names = {c["id"]: str(c["name"]) for c in content["categories"]}
            positions = {}
            for image in content["images"]:
                matches = by_name.get(Path(image["file_name"]).name.casefold(), [])
                if len(matches) > 1:  # prefer the picture nearest to the annotation file
                    parts = {p.casefold() for p in file.parts} | {p.casefold() for p in Path(file.stem.replace("_", "/")).parts}
                    matches = sorted(matches, key=lambda m: -len(parts & {p.casefold() for p in Path(items[m].where).parts}))
                if matches:
                    positions[image["id"]] = matches[0]
            for note in content["annotations"]:
                if note["image_id"] in positions and len(note.get("bbox", ())) == 4:
                    x, y, w, h = (float(v) for v in note["bbox"])
                    box = (names.get(note["category_id"], str(note["category_id"])), x, y, x + w, y + h)
                    position = positions[note["image_id"]]
                    found[position] = found.get(position, ()) + (box,)
        except (KeyError, TypeError, ValueError):
            continue
    return found


def add_boxes(items, files):
    """Attach bounding boxes to items. Returns (items, format name or "")."""
    for label, reader in (("COCO", _coco), ("Pascal VOC", _voc), ("YOLO", _yolo)):
        found = reader(items, files)
        if found:
            return [replace(item, boxes=found.get(position, ())) for position, item in enumerate(items)], label
    return items, ""


# ---------- label tables ----------

def read_table(file):
    """A CSV, TSV or JSON file as a table, or None if it is not one."""
    suffix = file.suffix.lower()
    try:
        if suffix in (".csv", ".tsv"):
            return pd.read_csv(file, sep="\t" if suffix == ".tsv" else ",", nrows=MAX_TABLE_ROWS)
        content = _read_json(file)
        if content is None or _is_coco(content):
            return None
        if isinstance(content, dict) and content and all(not isinstance(v, (dict, list)) for v in content.values()):
            return pd.DataFrame({"file": list(content), "label": list(content.values())})  # {"a.jpg": "cat"}
        if isinstance(content, dict) and content and all(isinstance(v, str) or isinstance(v, list) for v in content.values()):
            return pd.DataFrame({"file": list(content), "label": ["|".join(map(str, v)) if isinstance(v, list) else v for v in content.values()]})
        table = pd.DataFrame(content)
        return table if len(table.columns) else None
    except (ValueError, TypeError, OSError, pd.errors.ParserError):
        return None


def _keys(where):
    path = Path(str(where).replace("\\", "/"))
    return [path.as_posix().casefold(), path.name.casefold(), path.stem.casefold()]


def _lookup(items):
    """Every way an item might be named in a table -> its position (None if ambiguous)."""
    found = {}
    for position, item in enumerate(items):
        for key in _keys(item.where):
            found[key] = None if key in found and found[key] != position else position
    return found


def _positions(table, column, lookup):
    out = []
    for value in table[column]:
        key = str(value)
        if isinstance(value, float) and value.is_integer():
            key = str(int(value))
        out.append(next((lookup[k] for k in _keys(key) if lookup.get(k) is not None), None))
    return out


def guess_columns(table, items):
    """(file column, label columns) if the table names these images, else None."""
    lookup = _lookup(items)
    sample = table.head(500)
    scores = {c: sum(p is not None for p in _positions(sample, c, lookup)) / max(len(sample), 1) for c in table.columns}
    if not scores:
        return None
    file_column = max(scores, key=scores.get)
    if scores[file_column] < 0.3:
        return None
    # A column of file names (say, the mask for each image) is not a column of classes.
    others = [c for c in table.columns if c != file_column
              and not sample[c].astype(str).str.lower().str.endswith(IMAGE_EXTENSIONS).mean() > 0.5]
    if not others:
        return None
    # Names first, and a numeric id (target) only if nothing describes the class in words.
    kinds = ("label", "labels", "class", "classes", "category", "tags", "target")
    named = sorted((c for c in others if str(c).casefold() in kinds), key=lambda c: kinds.index(str(c).casefold()))
    flags = [c for c in others if set(table[c].dropna().unique()) <= {0, 1}]
    if named:
        labels = named[:1]
    elif len(flags) > 1:
        labels = flags
    else:
        labels = [c for c in others if 1 < table[c].nunique() <= max(2, len(table) / 2)][:1] or others[:1]
    return str(file_column), [str(c) for c in labels]


def _separate(value, separator):
    text = str(value).strip()
    if isinstance(value, float) and value.is_integer():
        text = str(int(value))
    pattern = {"auto": r"[|;]", "space": r"\s+", "comma": r","}[separator]
    return [part.strip() for part in re.split(pattern, text) if part.strip()]


def apply_labels(items, table, file_column, label_columns, separator="auto"):
    """Label items from a table. Returns (items, how many were labelled)."""
    columns = {str(c): c for c in table.columns}
    if file_column not in columns or not label_columns or any(c not in columns for c in label_columns):
        raise ValueError("Choose the file column and at least one label column")
    positions = _positions(table, columns[file_column], _lookup(items))
    split_column = next((c for c in table.columns if str(c).casefold() in ("split", "set", "subset")), None)
    labels, splits = {}, {}
    for row, position in enumerate(positions):
        if position is None:
            continue
        if len(label_columns) == 1:
            value = table[columns[label_columns[0]]].iloc[row]
            found = [] if pd.isna(value) else _separate(value, separator)
        else:  # one 0/1 column per class
            found = [c for c in label_columns if table[columns[c]].iloc[row] in (1, "1", True)]
        labels.setdefault(position, []).extend(found)
        if split_column is not None:
            splits[position] = {"train": "train", "test": "test", "val": "validation", "valid": "validation",
                                "validation": "validation"}.get(str(table[split_column].iloc[row]).casefold(), "")
    if not labels:
        raise ValueError("No row of that file names any of these images; choose a different file column")
    out = [replace(item, label="|".join(dict.fromkeys(labels.get(position, []))),
                   split=splits.get(position) or item.split) for position, item in enumerate(items)]
    return out, sum(bool(v) for v in labels.values())
