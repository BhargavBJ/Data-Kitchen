"""More image steps: enhancement filters, quality measures, other look-alike hashes, reshaping and augmentation."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from engine.image_core import MAX_IMAGES, Edit, classes_of, edited, to_rgb_image
from engine.image_geometry import _matrix, _plain, crop, resize_to, rotate_by, turn, unchanged


def _on_rgb(function):
    return lambda image: function(image if image.mode in ("L", "RGB") else to_rgb_image(image))


def _array_step(function):
    return _on_rgb(lambda image: Image.fromarray(np.clip(function(np.asarray(image)), 0, 255).astype(np.uint8), image.mode))


def _rgb_only(function):
    """Colour filters leave grey images as they are."""
    return lambda pixels: function(pixels) if pixels.ndim == 3 else pixels


# ---------- enhancement ----------

def _retinex(pixels, scales):
    import cv2

    data = pixels.astype(np.float32) + 1
    result = np.zeros_like(data)
    for sigma in scales:
        result += np.log(data) - np.log(cv2.GaussianBlur(data, (0, 0), sigma) + 1)
    result /= len(scales)
    low, high = np.percentile(result, (1, 99))
    return (result - low) / max(high - low, 1e-6) * 255


def _dehaze(pixels, strength):
    """Dark channel prior (He et al.), with a box-filtered transmission map."""
    import cv2

    if pixels.ndim < 3:
        return pixels
    image = pixels.astype(np.float32) / 255
    dark = cv2.erode(image.min(axis=2), np.ones((15, 15), np.uint8))
    count = max(1, dark.size // 1000)
    brightest = np.argsort(dark.ravel())[-count:]
    light = image.reshape(-1, 3)[brightest].max(axis=0)
    transmission = 1 - 0.95 * min(strength, 1) * cv2.erode((image / np.maximum(light, 1e-3)).min(axis=2), np.ones((15, 15), np.uint8))
    transmission = cv2.blur(transmission, (31, 31))
    out = (image - light) / np.maximum(transmission, 0.1)[:, :, None] + light
    return out * 255


def _shades_of_grey(pixels, p=6):
    means = np.power(np.power(pixels.reshape(-1, 3).astype(float), p).mean(axis=0), 1 / p)
    return pixels * (means.mean() / np.maximum(means, 1))


def _white_patch(pixels):
    tops = np.percentile(pixels.reshape(-1, 3), 99, axis=0)
    return pixels * (255 / np.maximum(tops, 1))


def _auto_gamma(pixels):
    mean = max(float(pixels.mean()) / 255, 1e-3)
    value = np.log(0.5) / np.log(mean)
    return 255 * (pixels / 255) ** value


def _stretch_channels(pixels):
    out = pixels.astype(float)
    flat = out.reshape(-1, out.shape[-1]) if out.ndim == 3 else out.reshape(-1, 1)
    low, high = np.percentile(flat, 1, axis=0), np.percentile(flat, 99, axis=0)
    return (out - low) / np.maximum(high - low, 1) * 255


def _quantise(pixels, colours):
    image = Image.fromarray(pixels.astype(np.uint8))
    return np.asarray(image.quantize(colors=int(colours), method=Image.Quantize.MEDIANCUT if pixels.ndim == 3 else Image.Quantize.FASTOCTREE).convert(image.mode))


def _cv(name):
    def run(pixels, strength):
        import cv2

        grey = pixels.ndim < 3
        if name == "non-local means denoise":
            h = 3 + 3 * strength
            return cv2.fastNlMeansDenoising(pixels, None, h) if grey else cv2.fastNlMeansDenoisingColored(pixels, None, h, h)
        if name == "bilateral filter":
            return cv2.bilateralFilter(pixels, 9, 25 * strength, 9)
        if name == "edge-preserving smoothing":
            return pixels if grey else cv2.edgePreservingFilter(pixels, flags=1, sigma_s=30 * strength, sigma_r=0.3)
        if name == "detail enhance":
            return pixels if grey else cv2.detailEnhance(pixels, sigma_s=10, sigma_r=0.15)
        if name == "Otsu black and white (documents)":
            gray = pixels if grey else cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
            _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return out if grey else np.repeat(out[:, :, None], 3, axis=2)
        if name == "adaptive black and white (documents)":
            gray = pixels if grey else cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
            out = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)
            return out if grey else np.repeat(out[:, :, None], 3, axis=2)
        kernel = np.ones((3, 3), np.uint8)
        if name == "remove specks (morphological opening)":
            return cv2.morphologyEx(pixels, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(pixels, cv2.MORPH_CLOSE, kernel)  # fill small gaps

    return run


ENHANCERS = {
    "non-local means denoise": _cv("non-local means denoise"),
    "bilateral filter": _cv("bilateral filter"),
    "gaussian blur": lambda p, s: np.asarray(Image.fromarray(p).filter(ImageFilter.GaussianBlur(s))),
    "median filter (5 pixels)": lambda p, s: np.asarray(Image.fromarray(p).filter(ImageFilter.MedianFilter(5))),
    "unsharp mask": lambda p, s: np.asarray(Image.fromarray(p).filter(ImageFilter.UnsharpMask(radius=2, percent=int(100 * s), threshold=3))),
    "edge-preserving smoothing": _cv("edge-preserving smoothing"),
    "detail enhance": _cv("detail enhance"),
    "white patch balance": lambda p, s: _rgb_only(_white_patch)(p),
    "shades-of-grey balance": lambda p, s: _rgb_only(_shades_of_grey)(p),
    "single-scale retinex": lambda p, s: _retinex(p, [80]),
    "multi-scale retinex": lambda p, s: _retinex(p, [15, 80, 250]),
    "dehaze (dark channel)": lambda p, s: _dehaze(p, s),
    "automatic gamma": lambda p, s: _auto_gamma(p),
    "log brightness curve": lambda p, s: 255 * np.log1p(p.astype(float)) / np.log(256),
    "stretch each channel": lambda p, s: _stretch_channels(p),
    "reduce to a few colours": lambda p, s: _quantise(p, max(2, int(8 * s))),
    "invert": lambda p, s: 255 - p.astype(int),
    "swap red and blue (BGR fix)": lambda p, s: p[:, :, ::-1] if p.ndim == 3 else p,
    "grey by averaging channels": lambda p, s: np.repeat(p.mean(axis=2, keepdims=True), 3, axis=2) if p.ndim == 3 else p,
    "Otsu black and white (documents)": _cv("Otsu black and white (documents)"),
    "adaptive black and white (documents)": _cv("adaptive black and white (documents)"),
    "remove specks (morphological opening)": _cv("remove specks (morphological opening)"),
    "fill small gaps (morphological closing)": _cv("fill small gaps (morphological closing)"),
}
ENHANCE_NAMES = tuple(ENHANCERS)


def enhance_more(items, method="non-local means denoise", strength=1.0):
    """Improve every picture with one more filter."""
    if method not in ENHANCERS:
        raise ValueError("unknown filter")
    if not 0 < strength <= 10:
        raise ValueError("strength must be above 0 and at most 10")
    function = ENHANCERS[method]
    return edited(items, _array_step(lambda pixels: function(pixels, float(strength))))


# ---------- quality measures ----------

def _measure(image, name, path):
    if name == "file size (KB)":
        return Path(path).stat().st_size / 1024
    if name.startswith("megapixels"):
        return image.width * image.height / 1e6
    small = to_rgb_image(image)
    small.thumbnail((256, 256))
    rgb = np.asarray(small, dtype=np.float32)
    grey = rgb.mean(axis=2)
    if name == "noise level":  # Immerkaer's fast noise estimate
        if min(grey.shape) < 3:
            return 0.0
        kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
        from scipy.signal import convolve2d

        return float(np.sqrt(np.pi / 2) / (6 * (grey.shape[0] - 2) * (grey.shape[1] - 2)) * np.abs(convolve2d(grey, kernel, mode="valid")).sum())
    if name == "JPEG blockiness":
        g = np.asarray(image.convert("L"), dtype=np.float32)
        if min(g.shape) < 16:
            return 0.0
        across = np.abs(np.diff(g, axis=1))
        at_edges = across[:, 7::8].mean()
        inside = np.delete(across, np.s_[7::8], axis=1).mean()
        return float(at_edges / max(inside, 1e-3))
    if name == "share of blown-out pixels":
        return float((grey >= 250).mean())
    if name == "share of crushed shadows":
        return float((grey <= 5).mean())
    if name == "colourfulness":
        rg, yb = rgb[:, :, 0] - rgb[:, :, 1], 0.5 * (rgb[:, :, 0] + rgb[:, :, 1]) - rgb[:, :, 2]
        return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
    if name == "information (entropy, bits)":
        counts = np.bincount(grey.astype(np.uint8).ravel(), minlength=256) / grey.size
        counts = counts[counts > 0]
        return float(-(counts * np.log2(counts)).sum())
    if name == "saturation":
        return float(np.asarray(small.convert("HSV"), dtype=np.float32)[:, :, 1].mean())
    if name == "share of the most common colour":
        codes = (rgb // 32).astype(np.int32)
        codes = codes[:, :, 0] * 64 + codes[:, :, 1] * 8 + codes[:, :, 2]
        return float(np.bincount(codes.ravel()).max() / codes.size)
    if name == "black bars (share of edge rows and columns)":
        dark_rows, dark_cols = (grey.max(axis=1) < 16), (grey.max(axis=0) < 16)

        def run(flags):
            lead = np.argmax(~flags) if (~flags).any() else len(flags)
            tail = np.argmax(~flags[::-1]) if (~flags).any() else len(flags)
            return lead + tail

        return float(max(run(dark_rows) / len(dark_rows), run(dark_cols) / len(dark_cols)))
    if name == "detail by frequency (share of high frequencies)":
        spectrum = np.abs(np.fft.fftshift(np.fft.fft2(grey - grey.mean())))
        h, w = spectrum.shape
        yy, xx = np.ogrid[:h, :w]
        far = np.hypot(yy - h / 2, xx - w / 2) > min(h, w) / 8
        return float(spectrum[far].sum() / max(spectrum.sum(), 1e-6))
    if name == "edge density":
        gy, gx = np.gradient(grey)
        return float((np.hypot(gx, gy) > 40).mean())
    raise ValueError("unknown measure")


MEASURES = {  # name -> (keep when the value is "below" or "above" the limit... the rule that fails, standard limit)
    "noise level": ("above", 10.0), "JPEG blockiness": ("above", 1.6), "share of blown-out pixels": ("above", 0.3),
    "share of crushed shadows": ("above", 0.3), "colourfulness": ("below", 5.0), "information (entropy, bits)": ("below", 3.0),
    "saturation": ("below", 8.0), "share of the most common colour": ("above", 0.85), "megapixels (too small)": ("below", 0.01),
    "megapixels (too large)": ("above", 60.0), "file size (KB)": ("below", 2.0), "black bars (share of edge rows and columns)": ("above", 0.2),
    "detail by frequency (share of high frequencies)": ("below", 0.05), "edge density": ("above", 0.4),
}
MEASURE_NAMES = tuple(MEASURES)


def remove_by_measure(items, measure="noise level", limit=0.0):
    """Remove pictures that fail a quality measure. Limit 0 uses the standard limit."""
    if measure not in MEASURES:
        raise ValueError("unknown measure")
    rule, standard = MEASURES[measure]
    limit = float(limit) or standard

    def value(item):
        try:
            return _measure(item.render(), measure, item.path)
        except Exception:  # unreadable pictures are dropped later by the loader's own check
            return None

    with ThreadPoolExecutor() as pool:
        values = list(pool.map(value, items))
    kept, gone = [], []
    for item, v in zip(items, values):
        failing = v is not None and (v < limit if rule == "below" else v > limit)
        if failing:
            gone.append((item, f"{measure} {v:.3g} is {'under' if rule == 'below' else 'over'} {limit:g}"))
        else:
            kept.append(item)
    return kept, gone


# ---------- look-alikes by other hashes ----------

def _bits(flags):
    return int("".join("1" if f else "0" for f in np.asarray(flags).ravel()), 2)


def _hash(image, method):
    grey = image.convert("L")
    if method == "average hash":
        small = np.asarray(grey.resize((8, 8), Image.LANCZOS), dtype=np.float32)
        return _bits(small > small.mean())
    if method == "perceptual hash (DCT)":
        from scipy.fft import dctn

        small = np.asarray(grey.resize((32, 32), Image.LANCZOS), dtype=np.float32)
        low = dctn(small, norm="ortho")[:8, :8]
        return _bits(low > np.median(low.ravel()[1:]))
    if method == "wavelet hash (Haar)":
        small = np.asarray(grey.resize((32, 32), Image.LANCZOS), dtype=np.float32)
        for _ in range(2):  # two levels of Haar averaging: 32 -> 8
            small = (small[0::2, 0::2] + small[1::2, 0::2] + small[0::2, 1::2] + small[1::2, 1::2]) / 4
        return _bits(small > np.median(small))
    if method == "block mean hash":
        small = np.asarray(grey.resize((64, 64), Image.BILINEAR), dtype=np.float32).reshape(8, 8, 8, 8).mean(axis=(1, 3))
        return _bits(small > np.median(small))
    if method == "colour layout hash":
        rgb = np.asarray(to_rgb_image(image).resize((4, 4), Image.BILINEAR), dtype=np.float32)
        return _bits(np.concatenate([(rgb[:, :, c] > rgb[:, :, c].mean()).ravel() for c in range(3)] + [(rgb.mean(axis=2) > rgb.mean()).ravel()]))
    raise ValueError("unknown hash")


HASHES = ("average hash", "perceptual hash (DCT)", "wavelet hash (Haar)", "block mean hash", "colour layout hash", "colour histogram")


def near_duplicates_by(items, method="perceptual hash (DCT)", distance=6):
    """Remove look-alikes found by another fingerprint; the labelled, earlier copy is kept."""
    if method not in HASHES:
        raise ValueError("unknown fingerprint")
    if not 0 <= distance <= 20:
        raise ValueError("the difference allowed must be between 0 and 20")

    def fingerprint(item):
        try:
            image = item.render()
        except Exception:
            return None
        if method == "colour histogram":
            small = to_rgb_image(image)
            small.thumbnail((128, 128))
            codes = (np.asarray(small) // 64).astype(int)
            hist = np.bincount((codes[:, :, 0] * 16 + codes[:, :, 1] * 4 + codes[:, :, 2]).ravel(), minlength=64).astype(float)
            return hist / max(np.linalg.norm(hist), 1e-9)
        return _hash(image, method)

    with ThreadPoolExecutor() as pool:
        prints = list(pool.map(fingerprint, items))
    order = sorted(range(len(items)), key=lambda i: not classes_of(items[i]))
    kept_prints, gone = [], {}
    if method == "colour histogram":
        limit = 1 - distance / 100  # distance in percent of similarity lost
        matrix = []
        for i in order:
            if prints[i] is None:
                continue
            if matrix:
                scores = np.array(matrix) @ prints[i]
                best = int(np.argmax(scores))
                if scores[best] >= limit:
                    gone[i] = f"Same colours as {items[kept_prints[best]].name}"
                    continue
            matrix.append(prints[i])
            kept_prints.append(i)
    else:
        for i in order:
            if prints[i] is None:
                continue
            match = next((j for j in kept_prints if bin(prints[i] ^ prints[j]).count("1") <= distance), None)
            if match is not None:
                gone[i] = f"Looks like {items[match].name}"
            else:
                kept_prints.append(i)
    return [it for i, it in enumerate(items) if i not in gone], [(items[i], reason) for i, reason in gone.items()]


# ---------- reshaping every picture ----------

def _affine(matrix_for, fill=0):
    """A geometric edit from a 3x3 matrix that maps old pixel positions to new ones."""
    def plan(image):
        matrix = matrix_for(image)
        if matrix is None:
            return unchanged()
        inverse = np.linalg.inv(matrix)
        data = tuple(inverse[0]) + tuple(inverse[1])

        def apply(picture, is_mask):
            picture = picture if is_mask else _plain(picture)
            colour = 0 if is_mask else (fill if picture.mode == "L" else (fill,) * 3)
            return picture.transform(picture.size, Image.AFFINE, data[:6], resample=Image.NEAREST if is_mask else Image.BICUBIC, fillcolor=colour)

        return matrix, apply

    return plan


def _about_centre(image, inner):
    cx, cy = image.width / 2, image.height / 2
    return _matrix(c=cx, f=cy) @ inner @ _matrix(c=-cx, f=-cy)


def _ratio_box(ratio):
    def box(image):
        w, h = image.size
        if w / h > ratio:
            new = h * ratio
            return ((w - new) / 2, 0, (w + new) / 2, h)
        new = w / ratio
        return (0, (h - new) / 2, w, (h + new) / 2)

    return box


def _scale_to(rule):
    def plan(image):
        target = rule(image)
        if target is None or target == image.size:
            return unchanged()
        return resize_to(target, "stretch")(image)

    return plan


RESHAPES = ("mirror every picture", "flip every picture upside down", "rotate every picture by the angle", "crop the centre (percent kept)",
            "crop to a square", "crop to 4:3", "crop to 16:9", "pad to a square", "shorter side to this many pixels", "longer side to this many pixels",
            "shrink only if larger than this many pixels", "scale by this percent")


def reshape_images(items, method="crop to a square", size=224):
    """Change the shape of every picture; boxes and masks move with it."""
    if method not in RESHAPES:
        raise ValueError("unknown method")
    size = float(size)
    if method == "mirror every picture":
        return edited(items, turn(lambda image: "mirror"), geometric=True)
    if method == "flip every picture upside down":
        return edited(items, turn(lambda image: "flip"), geometric=True)
    if method == "rotate every picture by the angle":
        return edited(items, rotate_by(lambda image: size % 360), geometric=True)
    if method == "crop the centre (percent kept)":
        if not 10 <= size <= 100:
            raise ValueError("keep between 10 and 100 percent")
        keep = size / 100
        return edited(items, crop(lambda image: ((1 - keep) / 2 * image.width, (1 - keep) / 2 * image.height, (1 + keep) / 2 * image.width, (1 + keep) / 2 * image.height)), geometric=True)
    if method in ("crop to a square", "crop to 4:3", "crop to 16:9"):
        ratio = {"crop to a square": 1, "crop to 4:3": 4 / 3, "crop to 16:9": 16 / 9}[method]
        return edited(items, crop(lambda image: tuple(round(v) for v in _ratio_box(ratio)(image))), geometric=True)
    if method == "pad to a square":
        return edited(items, lambda image: resize_to((max(image.size),) * 2, "pad")(image), geometric=True)
    if not 8 <= size <= 8192 and method != "scale by this percent":
        raise ValueError("the size must be between 8 and 8192 pixels")

    def rule(image):
        w, h = image.size
        if method == "shorter side to this many pixels":
            factor = size / min(w, h)
        elif method == "longer side to this many pixels":
            factor = size / max(w, h)
        elif method == "shrink only if larger than this many pixels":
            factor = min(1.0, size / max(w, h))
        else:
            if not 1 <= size <= 400:
                raise ValueError("scale between 1 and 400 percent")
            factor = size / 100
        return (max(1, round(w * factor)), max(1, round(h * factor)))

    return edited(items, _scale_to(rule), geometric=True)


# ---------- more augmentation ----------

def _seeded(item, suffix):
    return int(hashlib.md5(f"{item.where or item.name}|{suffix}".encode()).hexdigest()[:8], 16)


def _copies(items, suffix, make, plain_only=False):
    """One changed copy of each training picture (not of copies). `plain_only` skips pictures with boxes or masks."""
    made = []
    pool = [i for i in items if not i.augmented and i.split in ("", "train")]
    for item in pool:
        if plain_only and (item.boxes or item.mask):
            continue
        edit = make(item, _seeded(item, suffix))  # a seed, not a generator: a picture is drawn again each time it is looked at
        if edit is None:
            continue
        name = f"{Path(item.name).stem}_{suffix}{Path(item.name).suffix}"
        made.append(replace(item, name=name, edits=item.edits + (edit,), metrics=None, augmented=True))
    if len(items) + len(made) > MAX_IMAGES * 3:
        raise ValueError("augmentation would create too many images")
    return items + made, []


def _elastic(pixels, random, alpha, sigma):
    import cv2

    h, w = pixels.shape[:2]
    dx = cv2.GaussianBlur((random.random((h, w)) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur((random.random((h, w)) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(pixels, x + dx, y + dy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _grid(pixels, random, steps=5, limit=0.3):
    import cv2

    h, w = pixels.shape[:2]
    xs = np.linspace(0, w, steps + 1)
    ys = np.linspace(0, h, steps + 1)
    jitter_x = xs + np.r_[0, random.uniform(-limit, limit, steps - 1) * (w / steps), 0]
    jitter_y = ys + np.r_[0, random.uniform(-limit, limit, steps - 1) * (h / steps), 0]
    map_x = np.interp(np.arange(w), xs, jitter_x).astype(np.float32)
    map_y = np.interp(np.arange(h), ys, jitter_y).astype(np.float32)
    x, y = np.meshgrid(map_x, map_y)
    return cv2.remap(pixels, x, y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _motion_blur(pixels, random, size):
    import cv2

    size = max(3, int(size) | 1)
    kernel = np.zeros((size, size), np.float32)
    kernel[size // 2, :] = 1 / size
    angle = float(random.uniform(0, 180))
    rotation = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle, 1)
    kernel = cv2.warpAffine(kernel, rotation, (size, size))
    return cv2.filter2D(pixels, -1, kernel / max(kernel.sum(), 1e-6))


def _jpeg(image, quality):
    import io

    buffer = io.BytesIO()
    to_rgb_image(image).save(buffer, "JPEG", quality=int(quality))
    buffer.seek(0)
    out = Image.open(buffer).convert("RGB")
    return out if image.mode != "L" else out.convert("L")


def _fog(pixels, random, strength):
    import cv2

    h, w = pixels.shape[:2]
    haze = cv2.GaussianBlur(random.random((max(h // 8, 1), max(w // 8, 1))).astype(np.float32), (0, 0), 2)
    haze = cv2.resize(haze, (w, h))
    amount = (0.3 + 0.4 * haze) * min(strength, 1)
    if pixels.ndim == 3:
        amount = amount[:, :, None]
    return pixels * (1 - amount) + 255 * amount


def _blend_with(other, weight, cut):
    """Mix a picture with another of the same class: blended (mixup) or a patch pasted in (cutmix)."""
    def change(image):
        partner = other.render()
        base = image if image.mode in ("L", "RGB") else to_rgb_image(image)
        partner = partner.convert(base.mode).resize(base.size)
        a, b = np.asarray(base, dtype=np.float32), np.asarray(partner, dtype=np.float32)
        if cut is None:
            return Image.fromarray((a * (1 - weight) + b * weight).astype(np.uint8), base.mode)
        top, left, height, width = cut(base.size)
        a[top:top + height, left:left + width] = b[top:top + height, left:left + width]
        return Image.fromarray(a.astype(np.uint8), base.mode)

    return change


AUGMENTS = ("shear sideways", "shear up and down", "shift", "scale in or out", "random affine (turn, shift, scale)", "elastic warp", "grid distortion",
            "motion blur", "JPEG artefacts", "lower resolution", "salt and pepper noise", "speckle noise", "posterise", "solarise", "equalise copies",
            "sharpen copies", "gamma copies", "channel shuffle", "colour channel shift", "fog", "several cut-outs (hide and seek)",
            "mix with another of the same class (mixup)", "paste a patch from another of the same class (cutmix)")


def augment_more(items, method="shear sideways", strength=1.0):
    """Add changed copies of the training pictures. Strength scales how strong the change is (1 = moderate)."""
    if method not in AUGMENTS:
        raise ValueError("unknown change")
    s = float(strength)
    if not 0 < s <= 5:
        raise ValueError("strength must be above 0 and at most 5")
    key = method.split(" (")[0].replace(" ", "-")

    rng = np.random.default_rng

    def pixel(function, plain=False):
        return _copies(items, key, lambda item, seed: Edit(_array_step(lambda p: function(p, rng(seed)))), plain_only=plain)

    def geometric(matrix):
        return _copies(items, key, lambda item, seed: Edit(_affine(lambda image: _about_centre(image, matrix(rng(seed), image))), True))

    if method == "shear sideways":
        return geometric(lambda r, image: _matrix(b=float(r.uniform(-0.2, 0.2)) * s))
    if method == "shear up and down":
        return geometric(lambda r, image: _matrix(d=float(r.uniform(-0.2, 0.2)) * s))
    if method == "shift":
        return geometric(lambda r, image: _matrix(c=float(r.uniform(-0.1, 0.1)) * s * image.width, f=float(r.uniform(-0.1, 0.1)) * s * image.height))
    if method == "scale in or out":
        return geometric(lambda r, image: _matrix(a=(z := 1 + float(r.uniform(-0.2, 0.2)) * s), e=z))
    if method == "random affine (turn, shift, scale)":
        def matrix(r, image):
            angle = np.deg2rad(float(r.uniform(-15, 15)) * s)
            z = 1 + float(r.uniform(-0.1, 0.1)) * s
            turn_ = _matrix(a=z * np.cos(angle), b=z * np.sin(angle), d=-z * np.sin(angle), e=z * np.cos(angle))
            return _matrix(c=float(r.uniform(-0.05, 0.05)) * s * image.width, f=float(r.uniform(-0.05, 0.05)) * s * image.height) @ turn_
        return geometric(matrix)
    if method == "elastic warp":
        return pixel(lambda p, r: _elastic(p, r, 8 * s, 6), plain=True)
    if method == "grid distortion":
        return pixel(lambda p, r: _grid(p, r, 5, min(0.3 * s, 0.45)), plain=True)
    if method == "motion blur":
        return pixel(lambda p, r: _motion_blur(p, r, 7 * s))
    if method == "JPEG artefacts":
        quality = max(5, int(40 / s))
        return _copies(items, key, lambda item, seed: Edit(lambda image: _jpeg(image, quality)))
    if method == "lower resolution":
        factor = min(0.9, 0.35 / s) if s > 0 else 0.35

        def low(image):
            image = image if image.mode in ("L", "RGB") else to_rgb_image(image)
            small = image.resize((max(1, int(image.width * factor)), max(1, int(image.height * factor))), Image.BILINEAR)
            return small.resize(image.size, Image.NEAREST)
        return _copies(items, key, lambda item, seed: Edit(low))
    if method == "salt and pepper noise":
        def salt(p, r):
            out = p.copy()
            spots = r.random(p.shape[:2]) < 0.02 * s
            out[spots] = np.where(r.random(int(spots.sum())) < 0.5, 0, 255)[:, None] if p.ndim == 3 else np.where(r.random(int(spots.sum())) < 0.5, 0, 255)
            return out
        return pixel(salt)
    if method == "speckle noise":
        return pixel(lambda p, r: p * (1 + r.normal(0, 0.1 * s, p.shape)))
    if method == "posterise":
        bits = max(1, 4 - int(s))
        return _copies(items, key, lambda item, seed: Edit(_on_rgb(lambda image: ImageOps.posterize(image, bits))))
    if method == "solarise":
        return _copies(items, key, lambda item, seed: Edit(_on_rgb(lambda image: ImageOps.solarize(image, int(255 - 64 * min(s, 3))))))
    if method == "equalise copies":
        return _copies(items, key, lambda item, seed: Edit(_on_rgb(ImageOps.equalize)))
    if method == "sharpen copies":
        return _copies(items, key, lambda item, seed: Edit(_on_rgb(lambda image: image.filter(ImageFilter.UnsharpMask(2, int(150 * s), 2)))))
    if method == "gamma copies":
        def make(item, seed):
            value = float(np.exp(rng(seed).uniform(-0.4, 0.4) * s))
            table = np.clip((np.arange(256) / 255) ** value * 255, 0, 255).astype(np.uint8)
            return Edit(_array_step(lambda p: table[p]))
        return _copies(items, key, make)
    if method == "channel shuffle":
        return pixel(lambda p, r: p[:, :, r.permutation(3)] if p.ndim == 3 else p)
    if method == "colour channel shift":
        return pixel(lambda p, r: p + r.uniform(-20, 20, 3) * s if p.ndim == 3 else p + r.uniform(-20, 20) * s)
    if method == "fog":
        return pixel(lambda p, r: _fog(p, r, 0.5 * s))
    if method == "several cut-outs (hide and seek)":
        def hide(p, r):
            out = p.copy()
            h, w = p.shape[:2]
            gh, gw = max(h // 4, 1), max(w // 4, 1)
            for y in range(0, h, gh):
                for x in range(0, w, gw):
                    if r.random() < 0.25 * min(s, 3):
                        out[y:y + gh, x:x + gw] = 0
            return out
        return pixel(hide)
    # mixup / cutmix with a partner of the same class
    by_class = {}
    for item in items:
        if not item.augmented and item.split in ("", "train") and item.label and not item.boxes and not item.mask:
            by_class.setdefault(item.label, []).append(item)

    def make(item, seed):
        random = rng(seed)
        partners = [p for p in by_class.get(item.label, []) if p is not item]
        if not partners:
            return None
        other = partners[int(random.integers(len(partners)))]
        if method.startswith("mix"):
            return Edit(_blend_with(other, float(random.uniform(0.2, 0.4)) * min(s, 2), None))
        u, v = float(random.random()), float(random.random())  # where the patch goes, fixed now

        def cut(size):
            w, h = size
            side = max(1, int(min(w, h) * min(0.3 * s, 0.9)))
            return int(u * (h - side)), int(v * (w - side)), side, side
        return Edit(_blend_with(other, 0, cut))

    return _copies(items, key, make, plain_only=True)
