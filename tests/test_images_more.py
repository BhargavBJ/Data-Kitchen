"""The second batch of image steps: filters, quality measures, other fingerprints, reshaping and augmentation."""
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from engine import image_more, images
from engine.image_core import measure_all, visible_boxes
from tests.test_images import SQUARE, bright_bounds, marked


def dataset(folder, pictures):
    for name, picture in pictures:
        path = Path(folder) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".jpg"):
            picture.save(path, quality=10)
        else:
            picture.save(path)
    return images.scan(folder)[0]


def noise(seed, size=(64, 64)):
    blocks = np.random.default_rng(seed).integers(40, 220, (8, 8, 3), dtype=np.uint8)
    return Image.fromarray(blocks).resize(size, Image.NEAREST)


def photo(seed, size=(96, 96)):
    """Smooth gradients with a little texture, more like a photo than blocks."""
    y, x = np.mgrid[0:size[1], 0:size[0]] / max(size)
    random = np.random.default_rng(seed)
    a, b, c = random.uniform(0.5, 2, 3)
    pixels = np.stack([np.sin(a * 6 * x + c), np.cos(b * 5 * y), np.sin(4 * (x + y) * c)], axis=2) * 80 + 128
    return Image.fromarray(np.clip(pixels + random.normal(0, 3, pixels.shape), 0, 255).astype(np.uint8))


def pixels_after(items, step, **settings):
    kept = images.clean(items, [(step, settings)])[0]
    return [np.asarray(i.render()) for i in kept], kept


class BoxesFollowTests(unittest.TestCase):
    def check(self, items, slack=2.0):
        measure_all(items)
        for item in items:
            picture, mask, _ = item.render(with_mask=True)
            expected = bright_bounds(picture)
            (box,) = visible_boxes(item)
            np.testing.assert_allclose(box[1:], expected, atol=slack, err_msg=f"box on {item.name}")
            np.testing.assert_allclose(bright_bounds(mask), expected, atol=slack, err_msg=f"mask on {item.name}")

    def item(self, folder):
        path, mask = marked(folder, box=(40, 25, 70, 45), size=(120, 80))
        mask.save(Path(folder) / "mask.png")
        return images.Item(path, path.name, mask=Path(folder) / "mask.png", boxes=(("thing", 40, 25, 70, 45),), where=path.name)

    def test_every_reshape_moves_boxes_and_masks(self):
        sizes = {"rotate every picture by the angle": 20, "crop the centre (percent kept)": 80, "shorter side to this many pixels": 50,
                 "longer side to this many pixels": 60, "shrink only if larger than this many pixels": 100, "scale by this percent": 150}
        with tempfile.TemporaryDirectory() as folder:
            item = self.item(folder)
            for method in image_more.RESHAPES:
                with self.subTest(method):
                    kept = images.clean([item], [("reshape_images", {"method": method, "size": sizes.get(method, 224)})])[0]
                    self.check(kept, slack=3.0 if "rotate" in method else 2.0)

    def test_sizes(self):
        with tempfile.TemporaryDirectory() as folder:
            item = self.item(folder)
            size = lambda method, n=224: images.clean([item], [("reshape_images", {"method": method, "size": n})])[0][0].render().size
            self.assertEqual(size("crop to a square"), (80, 80))
            self.assertEqual(size("crop to 16:9"), (120, 68))
            self.assertEqual(size("pad to a square"), (120, 120))
            self.assertEqual(size("shorter side to this many pixels", 40), (60, 40))
            self.assertEqual(size("shrink only if larger than this many pixels", 500), (120, 80))

    def test_geometric_augmentation_moves_boxes(self):
        with tempfile.TemporaryDirectory() as folder:
            item = self.item(folder)
            for method in ("shear sideways", "shear up and down", "shift", "scale in or out", "random affine (turn, shift, scale)"):
                with self.subTest(method):
                    kept = images.clean([item], [("augment_more", {"method": method})])[0]
                    self.assertEqual(len(kept), 2)
                    self.check(kept[1:], slack=4.0)


class FilterTests(unittest.TestCase):
    def test_every_filter_runs_on_colour_and_grey(self):
        with tempfile.TemporaryDirectory() as folder:
            items = dataset(folder, [("a/c.png", photo(1)), ("a/g.png", photo(2).convert("L"))])
            for method in image_more.ENHANCE_NAMES:
                with self.subTest(method):
                    arrays, _ = pixels_after(items, "enhance_more", method=method)
                    self.assertEqual(arrays[0].shape, (96, 96, 3))
                    self.assertEqual(arrays[1].shape, (96, 96))

    def test_what_some_filters_do(self):
        with tempfile.TemporaryDirectory() as folder:
            original = photo(3)
            items = dataset(folder, [("a/c.png", original)])
            source = np.asarray(original).astype(int)
            arrays = lambda method: pixels_after(items, "enhance_more", method=method)[0][0].astype(int)
            np.testing.assert_array_equal(arrays("invert"), 255 - source)
            np.testing.assert_array_equal(arrays("swap red and blue (BGR fix)"), source[:, :, ::-1])
            self.assertTrue(set(np.unique(arrays("Otsu black and white (documents)"))) <= {0, 255})
            self.assertLessEqual(len(np.unique(arrays("reduce to a few colours").reshape(-1, 3), axis=0)), 8)
            self.assertLess(np.abs(np.diff(arrays("non-local means denoise"), axis=1)).mean(), np.abs(np.diff(source, axis=1)).mean())
            grey = arrays("grey by averaging channels")
            self.assertTrue((grey[:, :, 0] == grey[:, :, 1]).all())

    def test_colour_balance_removes_a_cast(self):
        with tempfile.TemporaryDirectory() as folder:
            cast = np.asarray(photo(4)).astype(float) * [1.0, 0.8, 0.6]
            items = dataset(folder, [("a/c.png", Image.fromarray(cast.astype(np.uint8)))])
            for method in ("white patch balance", "shades-of-grey balance"):
                with self.subTest(method):
                    out = pixels_after(items, "enhance_more", method=method)[0][0].reshape(-1, 3).mean(axis=0)
                    self.assertLess(out.max() - out.min(), np.ptp(cast.reshape(-1, 3).mean(axis=0)) * 0.6)

    def test_dehaze_adds_contrast_to_a_hazy_picture(self):
        with tempfile.TemporaryDirectory() as folder:
            hazy = (np.asarray(photo(5)).astype(float) * 0.5 + 120).astype(np.uint8)
            items = dataset(folder, [("a/h.png", Image.fromarray(hazy))])
            out = pixels_after(items, "enhance_more", method="dehaze (dark channel)")[0][0]
            self.assertGreater(out.std(), hazy.std())


class MeasureTests(unittest.TestCase):
    def test_each_measure_removes_the_bad_picture_and_keeps_the_good_one(self):
        good = photo(6, (128, 128))
        blown = Image.fromarray(np.full((128, 128, 3), 255, np.uint8))
        bars = np.asarray(photo(7, (128, 128))).copy()
        bars[:30], bars[-30:] = 0, 0
        noisy = np.clip(np.asarray(good).astype(float) + np.random.default_rng(0).normal(0, 40, (128, 128, 3)), 0, 255).astype(np.uint8)
        dull = Image.fromarray(np.full((128, 128, 3), 128, np.uint8))
        cases = {"noise level": Image.fromarray(noisy), "share of blown-out pixels": blown, "share of crushed shadows": Image.fromarray(np.zeros((128, 128, 3), np.uint8)),
                 "colourfulness": dull, "information (entropy, bits)": dull, "saturation": dull, "share of the most common colour": dull,
                 "black bars (share of edge rows and columns)": Image.fromarray(bars), "detail by frequency (share of high frequencies)": dull.resize((128, 128)),
                 "megapixels (too small)": good.resize((20, 20))}
        for measure, bad in cases.items():
            with self.subTest(measure):
                with tempfile.TemporaryDirectory() as folder:
                    items = dataset(folder, [("a/good.png", good), ("a/bad.png", bad)])
                    kept, removed, _ = images.clean(items, [("remove_by_measure", {"measure": measure})])
                    self.assertEqual([i.name for i in kept], ["good.png"], [r for _, r in removed])

    def test_jpeg_blocks_and_file_size(self):
        with tempfile.TemporaryDirectory() as folder:
            items = dataset(folder, [("a/smooth.png", photo(8, (128, 128))), ("a/blocky.jpg", photo(8, (128, 128)))])
            kept = images.clean(items, [("remove_by_measure", {"measure": "JPEG blockiness", "limit": 1.3})])[0]
            self.assertEqual([i.name for i in kept], ["smooth.png"])
            tiny = images.clean(items, [("remove_by_measure", {"measure": "file size (KB)", "limit": 1000})])[0]
            self.assertEqual(tiny, [])


class FingerprintTests(unittest.TestCase):
    def test_each_fingerprint_finds_a_resized_copy_but_not_a_different_picture(self):
        with tempfile.TemporaryDirectory() as folder:
            items = dataset(folder, [("a/one.png", photo(9)), ("a/one_small.png", photo(9).resize((64, 64))), ("b/other.png", photo(10))])
            for method in image_more.HASHES:
                with self.subTest(method):
                    kept, removed, _ = images.clean(items, [("near_duplicates_by", {"method": method, "distance": 6 if method != "colour histogram" else 2})])
                    self.assertEqual(sorted(i.name for i in kept), ["one.png", "other.png"], [r for _, r in removed])


class AugmentTests(unittest.TestCase):
    def test_every_change_is_training_only_repeatable_and_changes_the_picture(self):
        with tempfile.TemporaryDirectory() as folder:
            items = dataset(folder, [("train/cat/a.png", photo(11)), ("train/cat/b.png", photo(12)), ("test/cat/c.png", photo(13))])
            for method in image_more.AUGMENTS:
                with self.subTest(method):
                    first = images.clean(items, [("augment_more", {"method": method})])[0]
                    second = images.clean(items, [("augment_more", {"method": method})])[0]
                    added = [i for i in first if i.augmented]
                    self.assertEqual(len(added), 2)
                    self.assertTrue(all(i.split == "train" for i in added))
                    for a, b, original in zip(added, [i for i in second if i.augmented], items):
                        picture = np.asarray(a.render())
                        np.testing.assert_array_equal(picture, np.asarray(b.render()))
                        np.testing.assert_array_equal(picture, np.asarray(a.render()))  # drawn again, same result
                        self.assertFalse(np.array_equal(picture, np.asarray(original.render())))

    def test_warps_and_mixing_skip_pictures_with_boxes(self):
        with tempfile.TemporaryDirectory() as folder:
            path, mask = marked(folder)
            boxed = images.Item(path, path.name, label="thing", boxes=(("thing", *SQUARE),), where=path.name)
            for method in ("elastic warp", "grid distortion", "mix with another of the same class (mixup)"):
                with self.subTest(method):
                    self.assertEqual(len(images.clean([boxed, boxed], [("augment_more", {"method": method})])[0]), 2)


if __name__ == "__main__":
    unittest.main()
