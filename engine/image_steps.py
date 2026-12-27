"""The image cleaning steps.

A step takes the list of items and returns (kept items, [(removed item, reason)]).
Export steps instead change how the dataset is written.
"""
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from algortihms.text import parse_mapping
from engine import image_models
from engine.image_core import MAX_IMAGES, Edit, classes_of, edited, stratum, to_rgb_image
from engine.image_geometry import crop, crop_and_restore, resize_to, rotate_by, turn, upright


# ---------- classes and splits ----------

def rename_classes(items, mapping=""):
    """'old => new' per line. Two classes given one name are merged; an empty name removes."""
    changes = parse_mapping(mapping)
    if not changes:
        return items, []

    def new_name(name):
        return changes.get(name.casefold(), name)

    kept, gone = [], []
    for item in items:
        if item.boxes:
            boxes = tuple((new_name(b[0]), *b[1:]) for b in item.boxes if new_name(b[0]) is not None)
            if boxes:
                kept.append(replace(item, boxes=boxes))
            else:
                gone.append((item, "Its class was removed"))
            continue
        names = [new_name(n) for n in classes_of(item)]
        names = list(dict.fromkeys(n for n in names if n is not None))
        if not names and item.label:
            gone.append((item, "Its class was removed"))
        else:
            kept.append(replace(item, label="|".join(names)))
    return kept, gone


def remove_unlabelled(items):
    if not any(classes_of(i) for i in items):
        raise ValueError("no image has a label, so this would remove everything")
    return ([i for i in items if classes_of(i)], [(i, "No label") for i in items if not classes_of(i)])


def drop_small_classes(items, minimum=10):
    counts = {}
    for item in items:
        for name in classes_of(item):
            counts[name] = counts.get(name, 0) + 1
    small = {name for name, count in counts.items() if count < minimum}
    kept, gone = [], []
    for item in items:
        names = classes_of(item)
        if names and all(n in small for n in names):
            gone.append((item, f"Fewer than {int(minimum)} images in its class"))
            continue
        if item.boxes:
            item = replace(item, boxes=tuple(b for b in item.boxes if b[0] not in small))
        elif names:
            item = replace(item, label="|".join(n for n in names if n not in small))
        kept.append(item)
    return kept, gone


def _close(first, second, distance):
    return bin(first ^ second).count("1") <= distance


def _matcher(distance):
    """Find a previously added image within `distance` bits of a picture hash."""
    if not 0 <= distance <= 12:
        raise ValueError("the difference allowed must be between 0 and 12")
    # Two hashes within `distance` bits must share at least one of distance+1 slices.
    slices = int(distance) + 1
    width = 64 // slices
    buckets = [{} for _ in range(slices)]

    def keys(item):
        return [(item.metrics["look"] >> (n * width)) & ((1 << width) - 1) for n in range(slices)]

    def find(item):
        return next((other for n, key in enumerate(keys(item)) for other in buckets[n].get(key, ())
                     if _close(item.metrics["look"], other.metrics["look"], distance)), None)

    def add(item):
        for n, key in enumerate(keys(item)):
            buckets[n].setdefault(key, []).append(item)

    return find, add


def _labelled_first(items):
    """Of two copies, the one that has a label is the one worth keeping."""
    return sorted(items, key=lambda i: not classes_of(i))


def cross_split_duplicates(items, distance=4):
    """An image in both training and test makes the test score meaningless: keep the test copy."""
    order = {"test": 0, "validation": 1, "train": 2, "": 2}
    find, add = _matcher(distance)
    bad = {}
    for item in sorted(_labelled_first(items), key=lambda i: order[i.split]):
        match = find(item)
        if match is not None and order[match.split] < order[item.split]:
            bad[id(item)] = f"Also in {match.split}: {match.name}"
        else:
            add(item)
    return [i for i in items if id(i) not in bad], [(i, bad[id(i)]) for i in items if id(i) in bad]


def balance(items):
    """Cut every class down to the size of the smallest (training images when already split)."""
    pool = [i for i in items if i.split in ("", "train") and classes_of(i)]
    groups = {}
    for item in pool:
        groups.setdefault(stratum(item), []).append(item)
    if len(groups) < 2:
        return items, []
    smallest = min(len(g) for g in groups.values())
    random = np.random.default_rng(0)
    chosen = {id(group[n]) for group in groups.values() for n in random.choice(len(group), smallest, replace=False)}
    chosen |= {id(i) for i in items if i.split not in ("", "train") or not classes_of(i)}
    return ([i for i in items if id(i) in chosen],
            [(i, "Removed to balance classes") for i in items if id(i) not in chosen])


def split(items, validation=15, test=15):
    """Assign train/validation/test within each class, replacing folder splits."""
    if validation < 0 or test < 0 or validation + test >= 100:
        raise ValueError("validation plus test must be below 100")
    groups = {}
    for index, item in enumerate(items):
        groups.setdefault(stratum(item), []).append(index)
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


# ---------- removing bad images ----------

def _keep(items, good, reason):
    return [i for i in items if good(i.metrics)], [(i, reason) for i in items if not good(i.metrics)]


def exact_duplicates(items):
    seen, gone = {}, {}
    for item in _labelled_first(items):
        first = seen.setdefault(item.metrics["exact"], item)
        if first is not item:
            gone[id(item)] = f"Same image as {first.name}"
    return ([i for i in items if id(i) not in gone], [(i, gone[id(i)]) for i in items if id(i) in gone])


def near_duplicates(items, distance=4):
    find, add = _matcher(distance)
    gone = {}
    for item in _labelled_first(items):
        match = find(item)
        if match is None:
            add(item)
        else:
            gone[id(item)] = f"Looks like {match.name}"
    return ([i for i in items if id(i) not in gone], [(i, gone[id(i)]) for i in items if id(i) in gone])


def conflicting_labels(items):
    """The same picture filed under two classes: remove every copy."""
    labels = {}
    for item in items:
        if classes_of(item):
            labels.setdefault(item.metrics["exact"], set()).add(tuple(classes_of(item)))
    bad = {key for key, found in labels.items() if len(found) > 1}
    return _keep(items, lambda m: m["exact"] not in bad, "Same image in different classes")


def unusual_colour(items):
    """A grey picture in a colour dataset, or the reverse."""
    colour = sum(i.metrics["colourful"] for i in items)
    usual = colour * 2 >= len(items)
    return _keep(items, lambda m: m["colourful"] == usual,
                 "Grey in a colour dataset" if usual else "Colour in a grey dataset")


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


# ---------- fixing and shaping ----------

def _on_rgb(function):
    return lambda image: function(image if image.mode in ("L", "RGB") else to_rgb_image(image))


def _array_step(function):
    """A step working on the pixels as a numpy array, keeping grey images grey."""
    return _on_rgb(lambda image: Image.fromarray(function(np.asarray(image)).astype(np.uint8), image.mode))


def fix_rotation(items):
    return edited(items, upright, geometric=True)


def to_rgb(items):
    return edited(items, to_rgb_image)


def grayscale(items):
    return edited(items, lambda image: image.convert("L"))


def resize(items, width=224, height=224, fit="pad"):
    size = (int(width), int(height))
    if not all(8 <= side <= 2048 for side in size):
        raise ValueError("width and height must be between 8 and 2048")
    return edited(items, resize_to(size, fit), geometric=True)


def crop_borders(items, tolerance=12):
    """Cut off plain margins around the picture."""
    def box(image):
        pixels = np.asarray(to_rgb_image(image), dtype=np.int16)
        corners = np.array([pixels[0, 0], pixels[0, -1], pixels[-1, 0], pixels[-1, -1]])
        different = (np.abs(pixels - np.median(corners, axis=0)) > tolerance).any(axis=2)
        rows, columns = np.flatnonzero(different.any(axis=1)), np.flatnonzero(different.any(axis=0))
        if not len(rows) or not len(columns):
            return None
        found = (int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1)
        small = (found[2] - found[0]) < 8 or (found[3] - found[1]) < 8
        return None if small or found == (0, 0, image.width, image.height) else found

    return edited(items, crop(box), geometric=True)


def _skew(image, limit):
    """The angle that makes lines of text most level, or 0 if none stands out."""
    grey = image.convert("L")
    grey.thumbnail((600, 600))
    pixels = np.asarray(grey)
    threshold = (int(pixels.min()) + int(pixels.max())) / 2
    ink = Image.fromarray(((pixels < threshold) * 255).astype(np.uint8))
    if not 0.005 < np.asarray(ink).mean() / 255 < 0.5:
        return 0

    def sharpness(angle):
        rows = np.asarray(ink.rotate(angle, resample=Image.NEAREST), dtype=float).sum(axis=1)
        return float(np.square(np.diff(rows)).sum())

    best = max(np.arange(-limit, limit + 0.25, 0.5), key=sharpness)
    return float(best) if sharpness(best) > 1.3 * sharpness(0) else 0


def deskew(items, limit=15):
    """Straighten scanned pages."""
    if not 1 <= limit <= 45:
        raise ValueError("the largest angle must be between 1 and 45")
    return edited(items, rotate_by(lambda image: _skew(image, limit), fill=255), geometric=True)


def white_balance(items):
    """Remove a colour cast by assuming the average of a scene is grey."""
    def balance_colours(pixels):
        if pixels.ndim < 3:
            return pixels
        means = pixels.reshape(-1, 3).mean(axis=0)
        return np.clip(pixels * (means.mean() / np.maximum(means, 1)), 0, 255)

    return edited(items, _array_step(balance_colours))


def gamma(items, value=1.2):
    """Above 1 lifts the shadows; below 1 deepens them."""
    if not 0.1 <= value <= 5:
        raise ValueError("gamma must be between 0.1 and 5")
    table = np.clip((np.arange(256) / 255) ** (1 / value) * 255, 0, 255).astype(np.uint8)
    return edited(items, _array_step(lambda pixels: table[pixels]))


def clahe(items, strength=2.0):
    """Local contrast, without blowing out bright areas."""
    def enhance(pixels):
        import cv2

        tool = cv2.createCLAHE(clipLimit=float(strength), tileGridSize=(8, 8))
        if pixels.ndim < 3:
            return tool.apply(pixels)
        lab = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = tool.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    return edited(items, _array_step(enhance))


def auto_contrast(items):
    return edited(items, _on_rgb(lambda image: ImageOps.autocontrast(image, cutoff=1)))


def equalize(items):
    return edited(items, _on_rgb(ImageOps.equalize))


def denoise(items):
    return edited(items, _on_rgb(lambda image: image.filter(ImageFilter.MedianFilter(3))))


def sharpen(items):
    return edited(items, _on_rgb(lambda image: image.filter(ImageFilter.SHARPEN)))


# ---------- augmentation (training images only) ----------

def _augmented(items, suffix, make):
    """Add one changed copy of each training image. `make(seed)` -> Edit, fixed per image.

    Copies are made from the originals only, so several of these steps add up rather than multiply.
    """
    made = []
    for item in items:
        if item.augmented or item.split not in ("", "train"):  # so evaluation stays honest
            continue
        seed = int(hashlib.md5(f"{item.where or item.name}|{suffix}".encode()).hexdigest()[:8], 16)
        name = f"{Path(item.name).stem}_{suffix}{Path(item.name).suffix}"
        made.append(replace(item, name=name, edits=item.edits + (make(seed),), metrics=None,
                            augmented=True))
    if len(items) + len(made) > MAX_IMAGES * 3:
        raise ValueError("augmentation would create too many images")
    return items + made, []


def _random(seed):
    return np.random.default_rng(seed)


def augment_flip(items):
    return _augmented(items, "flip", lambda seed: Edit(turn(lambda image: "mirror"), True))


def augment_vflip(items):
    return _augmented(items, "vflip", lambda seed: Edit(turn(lambda image: "flip"), True))


def augment_turn(items):
    def make(seed):
        name = ("rotate 90", "rotate 180", "rotate 270")[seed % 3]
        return Edit(turn(lambda image: name), True)

    return _augmented(items, "turn", make)


def augment_rotate(items, degrees=15):
    def make(seed):
        angle = float(_random(seed).choice([-1, 1])) * degrees
        return Edit(rotate_by(lambda image: angle), True)

    return _augmented(items, "rot", make)


def _window(keep, u, v):
    """A region `keep` of each side, placed at fraction (u, v) of the free space."""
    def box(image):
        width, height = max(1.0, image.width * keep), max(1.0, image.height * keep)
        left, top = (image.width - width) * u, (image.height - height) * v
        return left, top, left + width, top + height

    return box


def augment_crop(items, percent=85):
    if not 30 <= percent < 100:
        raise ValueError("keep between 30 and 99 percent")
    return _augmented(items, "crop",
                      lambda seed: Edit(crop_and_restore(_window(percent / 100, *_random(seed).random(2))), True))


def augment_zoom(items, percent=20):
    if not 1 <= percent <= 200:
        raise ValueError("zoom between 1 and 200 percent")
    return _augmented(items, "zoom",
                      lambda seed: Edit(crop_and_restore(_window(1 / (1 + percent / 100), 0.5, 0.5)), True))


def augment_brightness(items, percent=25):
    change = _on_rgb(lambda image: ImageEnhance.Brightness(image).enhance(1 + percent / 100))
    return _augmented(items, "light", lambda seed: Edit(change))


def augment_contrast(items, percent=30):
    change = _on_rgb(lambda image: ImageEnhance.Contrast(image).enhance(1 + percent / 100))
    return _augmented(items, "contrast", lambda seed: Edit(change))


def augment_color(items, percent=30):
    """Shift saturation and hue a little, differently for each image."""
    def make(seed):
        random = _random(seed)
        saturation = 1 + random.uniform(-percent, percent) / 100
        hue = int(random.uniform(-percent, percent) / 100 * 25)

        def change(image):
            if image.mode == "L":
                return image
            image = ImageEnhance.Color(to_rgb_image(image)).enhance(saturation)
            h, s, v = image.convert("HSV").split()
            h = h.point([(value + hue) % 256 for value in range(256)])
            return Image.merge("HSV", (h, s, v)).convert("RGB")

        return Edit(change)

    return _augmented(items, "colour", make)


def augment_noise(items, percent=5):
    def make(seed):
        return Edit(_array_step(
            lambda pixels: np.clip(pixels + _random(seed).normal(0, percent / 100 * 255, pixels.shape), 0, 255)))

    return _augmented(items, "noise", make)


def augment_blur(items, radius=1.5):
    change = _on_rgb(lambda image: image.filter(ImageFilter.GaussianBlur(radius)))
    return _augmented(items, "blur", lambda seed: Edit(change))


def augment_cutout(items, percent=25):
    """Black out a random square, so a model cannot rely on one detail."""
    def make(seed):
        def change(pixels):
            side = max(1, int(min(pixels.shape[:2]) * percent / 100))
            random = _random(seed)
            top = int(random.integers(0, pixels.shape[0] - side + 1))
            left = int(random.integers(0, pixels.shape[1] - side + 1))
            out = pixels.copy()
            out[top:top + side, left:left + side] = 0
            return out

        return Edit(_array_step(change))

    if not 1 <= percent <= 90:
        raise ValueError("the square must be between 1 and 90 percent")
    return _augmented(items, "cutout", make)


def augment_grayscale(items):
    change = lambda image: image.convert("L").convert("L" if image.mode == "L" else "RGB")
    return _augmented(items, "grey", lambda seed: Edit(change))


# ---------- how the dataset is written ----------

def normalise_arrays(options, method="training mean and std"):
    options["normalise"] = method


def channels_first(options):
    options["channels_first"] = True


def hdf5_file(options):
    try:
        import h5py  # noqa: F401
    except ImportError:
        raise ValueError("HDF5 needs h5py: pip install -r requirements-extra.txt") from None
    options["hdf5"] = True


def split_files(options, megabytes=256):
    if not 1 <= megabytes <= 2048:
        raise ValueError("part size must be between 1 and 2048 MB")
    options["part_bytes"] = int(megabytes * 1024 * 1024)


# ---------- registry ----------

def _number(name, label, default):
    return {"name": name, "label": label, "type": "number", "default": default}


def _choice(name, label, *choices):
    return {"name": name, "label": label, "type": "choice", "choices": list(choices), "default": choices[0]}


# name -> (function, group, label, description, settings), in the order they run
STEPS = {}
EXPORT_STEPS = {"normalise_arrays", "channels_first", "hdf5_file", "split_files"}
# The steps that look at what was measured about each picture.
NEEDS_METRICS = {"conflicting_labels", "cross_split_duplicates", "exact_duplicates", "near_duplicates",
                 "remove_small", "remove_stretched", "unusual_colour", "remove_blurry", "remove_dark",
                 "remove_bright", "remove_flat"}


def _register(group, function, label, description, *params, name=None):
    STEPS[name or function.__name__] = (function, group, label, description, list(params))


G = "Fix"
_register(G, fix_rotation, "Fix rotation", "Apply the camera's orientation tag")
_register(G, to_rgb, "Convert to RGB", "Three colour channels for every image")
_register(G, crop_borders, "Crop plain borders", "Cut off empty margins", _number("tolerance", "Colour tolerance", 12))
_register(G, deskew, "Straighten pages", "For scans and documents", _number("limit", "Largest angle", 15))

G = "Classes"
_register(G, rename_classes, "Rename or merge classes", "old => new, one per line",
          {"name": "mapping", "label": "old => new", "type": "lines", "default": "", "placeholder": "puppy => dog"})
_register(G, remove_unlabelled, "Remove unlabelled", "Images with no class")
_register(G, drop_small_classes, "Drop small classes", "Too few images to learn from", _number("minimum", "Minimum images", 10))

G = "Remove bad images"
_register(G, conflicting_labels, "Remove label conflicts", "One picture in two classes")
_register(G, cross_split_duplicates, "Remove train/test overlap", "Copies on both sides of the split", _number("distance", "Difference allowed (0-12)", 4))
_register(G, exact_duplicates, "Remove duplicates", "Identical pixels")
_register(G, near_duplicates, "Remove look-alikes", "Resized or re-saved copies", _number("distance", "Difference allowed (0-12)", 4))
_register(G, remove_small, "Remove tiny images", "Shorter side below a limit", _number("pixels", "Minimum pixels", 64))
_register(G, remove_stretched, "Remove odd shapes", "Very long or very thin", _number("ratio", "Longest to shortest side", 3))
_register(G, unusual_colour, "Remove odd colour", "Grey among colour, or the reverse")
_register(G, remove_blurry, "Remove blurry", "Low edge detail", _number("minimum", "Minimum sharpness", 60))
_register(G, remove_dark, "Remove too dark", "Average brightness 0-255", _number("minimum", "Minimum brightness", 30))
_register(G, remove_bright, "Remove washed out", "Average brightness 0-255", _number("maximum", "Maximum brightness", 225))
_register(G, remove_flat, "Remove blank", "Almost one colour", _number("minimum", "Minimum contrast", 10))

G = "Model checks (PyTorch)"
_register(G, image_models.model_lookalikes, "Remove near-identical scenes", "Downloads a 45 MB model the first time", _number("similarity", "Similarity %", 97))
_register(G, image_models.mislabelled, "Remove likely mislabelled", "Neighbours belong to another class", _number("neighbors", "Neighbours", 10), _number("agreement", "Own class at most %", 20))
_register(G, image_models.odd_ones_out, "Remove odd ones out", "Unlike the rest of the class", _number("percent", "At most %", 3))

G = "Enhance"
_register(G, denoise, "Reduce noise", "Median filter")
_register(G, white_balance, "White balance", "Remove a colour cast")
_register(G, gamma, "Gamma", "Lift or deepen shadows", _number("value", "Gamma", 1.2))
_register(G, auto_contrast, "Auto contrast", "Stretch the tonal range")
_register(G, equalize, "Equalize", "Spread brightness evenly")
_register(G, clahe, "Local contrast (CLAHE)", "Detail in dark and bright areas", _number("strength", "Strength", 2))
_register(G, sharpen, "Sharpen", "Crisper edges")

G = "Shape for training"
_register(G, grayscale, "Grayscale", "One channel")
_register(G, resize, "Resize", "One size for every image; needed for array files",
          _number("width", "Width", 224), _number("height", "Height", 224), _choice("fit", "How", "pad", "crop", "stretch"))

G = "Dataset"
_register(G, split, "Train / validation / test", "Replaces any existing folder split",
          _number("validation", "Validation %", 15), _number("test", "Test %", 15))
_register(G, balance, "Balance classes", "Same number of training images in each class")

G = "Augment (training only)"
_register(G, augment_flip, "Add mirrored copies", "Skip for text or one-sided objects")
_register(G, augment_vflip, "Add upside-down copies", "For top-down pictures")
_register(G, augment_turn, "Add quarter turns", "90, 180 or 270 degrees")
_register(G, augment_rotate, "Add rotated copies", "Turn slightly", _number("degrees", "Degrees", 15))
_register(G, augment_crop, "Add random crops", "A part of the picture", _number("percent", "Keep %", 85))
_register(G, augment_zoom, "Add zoomed copies", "Closer on the middle", _number("percent", "Zoom %", 20))
_register(G, augment_brightness, "Add brighter copies", "Change the lighting", _number("percent", "Percent", 25))
_register(G, augment_contrast, "Add contrast copies", "Stronger or weaker", _number("percent", "Percent", 30))
_register(G, augment_color, "Add colour-shifted copies", "Saturation and hue", _number("percent", "Percent", 30))
_register(G, augment_noise, "Add noisy copies", "Camera grain", _number("percent", "Noise %", 5))
_register(G, augment_blur, "Add blurred copies", "Soft focus", _number("radius", "Radius", 1.5))
_register(G, augment_cutout, "Add cut-out copies", "A square blacked out", _number("percent", "Square %", 25))
_register(G, augment_grayscale, "Add grey copies", "Without colour")

G = "Export"
_register(G, normalise_arrays, "Normalised arrays", "Decimal pixel values; needs Resize",
          _choice("method", "Scale", "training mean and std", "0 to 1", "ImageNet"))
_register(G, channels_first, "Channels first", "Arrays as (N, C, H, W), for PyTorch")
_register(G, hdf5_file, "HDF5 file", "dataset.h5 instead of .npz")
_register(G, split_files, "Arrays in parts", "For datasets larger than memory", _number("megabytes", "Part size (MB)", 256))

# ---------- the second batch (engine/image_more.py) ----------
from engine import image_more  # noqa: E402

_register("Remove bad images", image_more.remove_by_measure, f"Remove by a quality measure ({len(image_more.MEASURE_NAMES)})", "Noise, JPEG blocks, blown-out or crushed, dull, black bars, file size…",
          _choice("measure", "Measure", *image_more.MEASURE_NAMES), _number("limit", "Limit (0 = standard)", 0))
_register("Remove bad images", image_more.near_duplicates_by, f"Remove look-alikes, other fingerprints ({len(image_more.HASHES)})", "Average, DCT, wavelet, block, colour layout hashes; colour histograms",
          _choice("method", "Fingerprint", *image_more.HASHES), _number("distance", "Difference allowed (bits, or % for histograms)", 6))
_register("Enhance", image_more.enhance_more, f"More filters ({len(image_more.ENHANCE_NAMES)})", "Non-local means, bilateral, retinex, dehaze, colour balance, document black and white…",
          _choice("method", "Filter", *image_more.ENHANCE_NAMES), _number("strength", "Strength", 1))
_register("Shape for training", image_more.reshape_images, f"Crop, pad, scale or turn all ({len(image_more.RESHAPES)})", "Square or 4:3 crops, padding, side lengths, exact angles",
          _choice("method", "Way", *image_more.RESHAPES), _number("size", "Pixels, percent or degrees", 224))
_register("Augment (training only)", image_more.augment_more, f"Add copies, more ways ({len(image_more.AUGMENTS)})", "Shear, elastic, motion blur, JPEG, fog, mixup, cutmix…",
          _choice("method", "Change", *image_more.AUGMENTS), _number("strength", "Strength (1 = moderate)", 1))

RECOMMENDED = ["fix_rotation", "to_rgb", "conflicting_labels", "exact_duplicates", "remove_small", "resize", "split"]
