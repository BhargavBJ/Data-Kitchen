"""Edits that move pixels. Each returns (matrix, apply); see image_core.Edit."""
import numpy as np
from PIL import Image

from engine.image_core import to_rgb_image


def _matrix(a=1, b=0, c=0, d=0, e=1, f=0):
    return np.array([[a, b, c], [d, e, f], [0, 0, 1]], dtype=float)


def _plain(image):
    """A mode that can be resampled smoothly."""
    return image if image.mode in ("L", "RGB") else to_rgb_image(image)


def unchanged():
    return np.eye(3), lambda picture, is_mask: picture


def resize_to(size, fit):
    """Resize to exactly `size` by padding, cropping or stretching."""
    def plan(image):
        width, height = size
        w, h = image.size
        if fit == "stretch":
            matrix = _matrix(a=width / w, e=height / h)

            def apply(picture, is_mask):
                picture = picture if is_mask else _plain(picture)
                return picture.resize(size, Image.NEAREST if is_mask else Image.LANCZOS)

        elif fit == "crop":
            scale = max(width / w, height / h)
            left, top = (w - width / scale) / 2, (h - height / scale) / 2
            matrix = _matrix(a=scale, c=-left * scale, e=scale, f=-top * scale)

            def apply(picture, is_mask):
                picture = picture if is_mask else _plain(picture)
                return picture.resize(size, Image.NEAREST if is_mask else Image.LANCZOS,
                                      box=(left, top, left + width / scale, top + height / scale))

        else:  # pad with black, keeping the shape
            scale = min(width / w, height / h)
            inner = (max(1, round(w * scale)), max(1, round(h * scale)))
            offset = ((width - inner[0]) // 2, (height - inner[1]) // 2)
            matrix = _matrix(a=inner[0] / w, c=offset[0], e=inner[1] / h, f=offset[1])

            def apply(picture, is_mask):
                picture = picture if is_mask else _plain(picture)
                canvas = Image.new(picture.mode, size, 0)
                canvas.paste(picture.resize(inner, Image.NEAREST if is_mask else Image.LANCZOS), offset)
                return canvas

        return matrix, apply

    return plan


def crop(box_for):
    """`box_for(image)` -> (left, top, right, bottom) or None to leave it."""
    def plan(image):
        box = box_for(image)
        if box is None:
            return unchanged()
        return _matrix(c=-box[0], f=-box[1]), lambda picture, is_mask: picture.crop(box)

    return plan


def crop_and_restore(box_for):
    """Cut a region out and stretch it back to the original size."""
    def plan(image):
        left, top, right, bottom = box_for(image)
        w, h = image.size
        sx, sy = w / (right - left), h / (bottom - top)

        def apply(picture, is_mask):
            picture = picture if is_mask else _plain(picture)
            return picture.resize((w, h), Image.NEAREST if is_mask else Image.BICUBIC, box=(left, top, right, bottom))

        return _matrix(a=sx, c=-left * sx, e=sy, f=-top * sy), apply

    return plan


# name -> (PIL operation, matrix for a w x h picture)
TURNS = {
    "mirror": (Image.FLIP_LEFT_RIGHT, lambda w, h: _matrix(a=-1, c=w)),
    "flip": (Image.FLIP_TOP_BOTTOM, lambda w, h: _matrix(e=-1, f=h)),
    "rotate 180": (Image.ROTATE_180, lambda w, h: _matrix(a=-1, c=w, e=-1, f=h)),
    "rotate 90": (Image.ROTATE_90, lambda w, h: _matrix(a=0, b=1, d=-1, e=0, f=w)),
    "rotate 270": (Image.ROTATE_270, lambda w, h: _matrix(a=0, b=-1, c=h, d=1, e=0)),
    "transpose": (Image.TRANSPOSE, lambda w, h: _matrix(a=0, b=1, d=1, e=0)),
    "transverse": (Image.TRANSVERSE, lambda w, h: _matrix(a=0, b=-1, c=h, d=-1, e=0, f=w)),
}
# The camera's orientation tag -> the turn that stands the picture up.
ORIENTATIONS = {2: "mirror", 3: "rotate 180", 4: "flip", 5: "transpose", 6: "rotate 270",
                7: "transverse", 8: "rotate 90"}


def turn(name_for):
    """`name_for(image)` -> a key of TURNS, or None."""
    def plan(image):
        name = name_for(image)
        if name is None:
            return unchanged()
        operation, matrix = TURNS[name]
        return matrix(*image.size), lambda picture, is_mask: picture.transpose(operation)

    return plan


def upright(image):
    return turn(lambda picture: ORIENTATIONS.get(picture.getexif().get(0x0112)))(image)


def rotate_by(angle_for, fill=0):
    """Turn anticlockwise by any angle, keeping the size."""
    def plan(image):
        angle = angle_for(image)
        if not angle:
            return unchanged()
        radians = np.deg2rad(angle)
        cos, sin = np.cos(radians), np.sin(radians)
        cx, cy = image.width / 2, image.height / 2
        matrix = _matrix(a=cos, b=sin, c=cx - cos * cx - sin * cy, d=-sin, e=cos, f=cy + sin * cx - cos * cy)

        def apply(picture, is_mask):
            picture = picture if is_mask else _plain(picture)
            colour = 0 if is_mask else (fill if picture.mode == "L" else (fill,) * 3)
            return picture.rotate(angle, resample=Image.NEAREST if is_mask else Image.BICUBIC, fillcolor=colour)

        return matrix, apply

    return plan
