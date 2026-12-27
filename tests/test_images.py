import io
import json
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from engine import image_models, images
from engine.image_core import measure_all, visible_boxes
from ingestion import annotations
from ui.app import app

SQUARE = (20, 10, 50, 30)  # where the bright rectangle sits in a 100 x 60 picture


def marked(root, name="a.png", box=SQUARE, size=(100, 60), background=0):
    """A picture with one white rectangle, and a matching mask under masks/."""
    path = Path(root) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    picture = Image.new("RGB", size, (background,) * 3)
    ImageDraw.Draw(picture).rectangle([box[0], box[1], box[2] - 1, box[3] - 1], fill="white")
    picture.save(path)
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rectangle([box[0], box[1], box[2] - 1, box[3] - 1], fill=255)
    return path, mask


def bright_bounds(picture):
    pixels = np.asarray(picture.convert("L")) > 127
    rows, columns = np.flatnonzero(pixels.any(axis=1)), np.flatnonzero(pixels.any(axis=0))
    return columns[0], rows[0], columns[-1] + 1, rows[-1] + 1


class AlignmentTests(unittest.TestCase):
    """Boxes and masks must stay on the thing they mark, whatever is done to the picture."""

    def check(self, items, slack=1.6):
        measure_all(items)
        for item in items:
            picture, mask, _ = item.render(with_mask=True)
            expected = bright_bounds(picture)
            (box,) = visible_boxes(item)
            np.testing.assert_allclose(box[1:], expected, atol=slack, err_msg=f"box on {item.name}")
            self.assertEqual(mask.size, picture.size)
            np.testing.assert_allclose(bright_bounds(mask), expected, atol=slack, err_msg=f"mask on {item.name}")

    def item(self, folder, **options):
        path, mask = marked(folder, **options)
        mask.save(Path(folder) / "mask.png")
        box = options.get("box", SQUARE)
        return images.Item(path, path.name, mask=Path(folder) / "mask.png", boxes=(("thing", *box),), where=path.name)

    def test_every_geometric_step(self):
        with tempfile.TemporaryDirectory() as folder:
            steps = [("resize", {"width": 64, "height": 64, "fit": fit}) for fit in ("pad", "crop", "stretch")]
            steps += ["augment_flip", "augment_vflip", "augment_turn", ("augment_rotate", {"degrees": 10}),
                      ("augment_crop", {"percent": 90}), ("augment_zoom", {"percent": 10}), "crop_borders"]
            for step in steps:
                with self.subTest(step=step):
                    item = self.item(folder, box=(30, 15, 70, 40))
                    kept = images.clean([item], [step])[0]
                    # a turned rectangle has a slightly wider upright box than its pixels
                    self.check(kept, slack=4 if "rotate" in str(step) else 1.6)

    def test_steps_compose(self):
        with tempfile.TemporaryDirectory() as folder:
            kept = images.clean([self.item(folder, box=(30, 15, 70, 40))], [
                "crop_borders", ("resize", {"width": 80, "height": 120, "fit": "pad"}), "augment_flip", "augment_turn"])[0]
            self.assertEqual(len(kept), 3)  # copies are made from the original, not from each other
            self.check(kept)

    def test_camera_orientations(self):
        with tempfile.TemporaryDirectory() as folder:
            for orientation in range(1, 9):
                with self.subTest(orientation=orientation):
                    item = self.item(folder)
                    exif = Image.Exif()
                    exif[0x0112] = orientation
                    with Image.open(item.path) as picture:
                        picture.load()
                    picture.save(item.path, exif=exif)
                    self.check(images.clean([item], ["fix_rotation"])[0])

    def test_boxes_cut_off_are_dropped(self):
        with tempfile.TemporaryDirectory() as folder:
            item = self.item(folder, box=(0, 0, 12, 12))
            kept = images.clean([item], [("resize", {"width": 60, "height": 60, "fit": "crop"})])[0]
            self.assertEqual(visible_boxes(kept[0]), [])


class AnnotationTests(unittest.TestCase):
    def scan(self, folder):
        items, unreadable, _ = images.scan(folder)
        self.assertEqual(unreadable, [])
        return items

    def test_yolo(self):
        with tempfile.TemporaryDirectory() as folder:
            marked(folder, "images/train/a.png")
            labels = Path(folder) / "labels/train"
            labels.mkdir(parents=True)
            (labels / "a.txt").write_text("1 0.35 0.3333333 0.3 0.3333333\n")
            (Path(folder) / "data.yaml").write_text("names: [cat, dog]\n")
            (item,) = self.scan(folder)
            self.assertEqual((item.boxes[0][0], item.split, item.label), ("dog", "train", ""))
            np.testing.assert_allclose(item.boxes[0][1:], SQUARE, atol=0.01)

    def test_voc(self):
        with tempfile.TemporaryDirectory() as folder:
            marked(folder, "JPEGImages/a.png")
            xml = Path(folder) / "Annotations"
            xml.mkdir()
            (xml / "a.xml").write_text(
                "<annotation><filename>a.png</filename><object><name>cat</name><bndbox>"
                "<xmin>20</xmin><ymin>10</ymin><xmax>50</xmax><ymax>30</ymax></bndbox></object></annotation>")
            (item,) = self.scan(folder)
            self.assertEqual(item.boxes, (("cat", 20.0, 10.0, 50.0, 30.0),))

    def test_coco(self):
        with tempfile.TemporaryDirectory() as folder:
            marked(folder, "train/a.png")
            (Path(folder) / "instances.json").write_text(json.dumps({
                "images": [{"id": 7, "file_name": "a.png"}], "categories": [{"id": 3, "name": "cat"}],
                "annotations": [{"image_id": 7, "category_id": 3, "bbox": [20, 10, 30, 20]}]}))
            (item,) = self.scan(folder)
            self.assertEqual(item.boxes, (("cat", 20.0, 10.0, 50.0, 30.0),))

    def test_masks_are_paired_not_counted(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("a", "b"):
                _, mask = marked(folder, f"images/{name}.png")
                (Path(folder) / "masks").mkdir(exist_ok=True)
                mask.save(Path(folder) / f"masks/{name}_mask.png")
            items = self.scan(folder)
            self.assertEqual([(i.name, i.mask.name, i.label) for i in items],
                             [("a.png", "a_mask.png", ""), ("b.png", "b_mask.png", "")])

    def test_label_tables(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("a", "b", "c"):
                marked(folder, f"images/{name}.png")
            pd.DataFrame({"image_id": ["a", "b", "c"], "breed": ["pug", "lab", "pug"], "set": ["train", "test", "train"]}
                         ).to_csv(Path(folder) / "labels.csv", index=False)
            items = self.scan(folder)
            self.assertEqual({i.label for i in items}, {""})
            table, (column, found) = images.label_tables(folder, items)["labels.csv"]
            self.assertEqual((column, found), ("image_id", ["breed"]))
            labelled, count = annotations.apply_labels(items, table, column, found)
            self.assertEqual((count, [i.label for i in labelled], [i.split for i in labelled]),
                             (3, ["pug", "lab", "pug"], ["train", "test", "train"]))

            several = pd.DataFrame({"file": ["a.png", "b.png"], "tags": ["sun;sea", "sea"]})
            self.assertEqual([i.label for i in annotations.apply_labels(items, several, "file", ["tags"])[0]],
                             ["sun|sea", "sea", ""])
            flags = pd.DataFrame({"file": ["a.png", "b.png"], "sun": [1, 0], "sea": [1, 1]})
            self.assertEqual(annotations.guess_columns(flags, items), ("file", ["sun", "sea"]))
            self.assertEqual([i.label for i in annotations.apply_labels(items, flags, "file", ["sun", "sea"])[0]],
                             ["sun|sea", "sea", ""])

    def test_a_list_of_masks_is_not_a_label_table(self):
        with tempfile.TemporaryDirectory() as folder:
            marked(folder, "a.png")
            table = pd.DataFrame({"Image": ["a.png"], "Mask": ["a_m.png"]})
            self.assertIsNone(annotations.guess_columns(table, self.scan(folder)))

    def test_unrelated_tables_are_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            marked(folder, "a.png")
            pd.DataFrame({"city": ["Oslo"], "people": [1]}).to_csv(Path(folder) / "other.csv", index=False)
            self.assertEqual(images.label_tables(folder, self.scan(folder)), {})


class StepTests(unittest.TestCase):
    def dataset(self, folder, pictures):
        """[(path, picture)] -> scanned items."""
        for name, picture in pictures:
            path = Path(folder) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            picture.save(path)
        return images.scan(folder)[0]

    def noise(self, seed, size=(64, 64), grey=False):
        random = np.random.default_rng(seed)
        blocks = random.integers(40, 220, (8, 8) if grey else (8, 8, 3), dtype=np.uint8)
        picture = Image.fromarray(blocks).resize(size, Image.NEAREST)
        return picture.convert("RGB") if grey else picture

    def test_classes(self):
        with tempfile.TemporaryDirectory() as folder:
            items = self.dataset(folder, [(f"{label}/{label}{n}.png", self.noise(n + len(label) * 10))
                                          for label, count in (("Dog", 3), ("puppy", 2), ("eel", 1)) for n in range(count)])
            kept, removed, _ = images.clean(items, [("rename_classes", {"mapping": "puppy => dog\nDog => dog"}),
                                                    ("drop_small_classes", {"minimum": 3})])
            self.assertEqual(images.summarize(kept)["classes"], {"dog": 5})
            self.assertEqual([i.label for i, _ in removed], ["eel"])

    def test_train_test_overlap_keeps_the_test_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            items = self.dataset(folder, [("train/cat/a.png", self.noise(1)), ("train/cat/b.png", self.noise(2)),
                                          ("test/cat/c.png", self.noise(1))])
            kept, removed, _ = images.clean(items, ["cross_split_duplicates"])
            self.assertEqual(([i.name for i in kept], [i.name for i, _ in removed]), (["c.png", "b.png"], ["a.png"]))

    def test_an_unlabelled_copy_is_no_conflict(self):
        with tempfile.TemporaryDirectory() as folder:
            items = self.dataset(folder, [("a/1.png", self.noise(1)), ("a/2.png", self.noise(1)), ("a/3.png", self.noise(2))])
            items = [replace(items[0], label=""), replace(items[1], label="cat"), replace(items[2], label="dog")]
            kept, removed, _ = images.clean(items, ["conflicting_labels", "exact_duplicates"])
            self.assertEqual(([i.label for i in kept], [i.name for i, _ in removed]), (["cat", "dog"], ["1.png"]))
            kept = images.clean([replace(items[0], label=""), *items[1:]], ["remove_unlabelled"])[0]
            self.assertEqual([i.label for i in kept], ["cat", "dog"])

    def test_unusual_colour(self):
        with tempfile.TemporaryDirectory() as folder:
            items = self.dataset(folder, [*[(f"x/{n}.png", self.noise(n)) for n in range(4)],
                                          ("x/grey.png", self.noise(9, grey=True))])
            self.assertEqual([i.name for i, _ in images.clean(items, ["unusual_colour"])[1]], ["grey.png"])

    def test_crop_borders(self):
        with tempfile.TemporaryDirectory() as folder:
            framed = Image.new("RGB", (120, 90), "white")
            framed.paste(self.noise(1, (60, 40)), (30, 25))
            items = self.dataset(folder, [("a.png", framed)])
            self.assertEqual(images.clean(items, ["crop_borders"])[0][0].render().size, (60, 40))

    def test_deskew_levels_a_page(self):
        with tempfile.TemporaryDirectory() as folder:
            page = Image.new("L", (400, 400), 255)
            draw = ImageDraw.Draw(page)
            for y in range(60, 340, 30):
                draw.rectangle([60, y, 340, y + 6], fill=0)
            items = self.dataset(folder, [("page.png", page.rotate(7, fillcolor=255)), ("photo.png", self.noise(3))])
            done = images.clean(items, ["deskew"])[0]
            rows = (np.asarray(done[0].render().convert("L")) < 128).sum(axis=1)
            self.assertGreater(rows.max(), 250)  # a level line puts its whole length in one row
            np.testing.assert_array_equal(np.asarray(done[1].render()), np.asarray(self.noise(3)))

    def test_colour_fixes(self):
        with tempfile.TemporaryDirectory() as folder:
            tinted = np.full((64, 64, 3), (160, 100, 60), np.uint8)
            tinted[:32] //= 2
            items = self.dataset(folder, [("a.png", Image.fromarray(tinted))])

            def pixels(step):
                return np.asarray(images.clean(items, [step])[0][0].render(), dtype=float)

            means = pixels("white_balance").reshape(-1, 3).mean(axis=0)
            self.assertLess(means.max() - means.min(), 2)
            self.assertGreater(pixels(("gamma", {"value": 2})).mean(), tinted.mean() + 20)
            self.assertEqual(pixels("clahe").shape, (64, 64, 3))

    def test_augmented_copies_are_training_only_and_repeatable(self):
        with tempfile.TemporaryDirectory() as folder:
            items = self.dataset(folder, [("train/a.png", self.noise(1)), ("test/b.png", self.noise(2))])
            names = [name for name in images.STEPS if name.startswith("augment_")]
            self.assertEqual(len(names), 14)
            for name in names:
                with self.subTest(name):
                    first, second = (images.clean(items, [name])[0] for _ in range(2))
                    self.assertEqual(sorted(i.split for i in first), ["test", "train", "train"])
                    np.testing.assert_array_equal(np.asarray(first[-1].render()), np.asarray(second[-1].render()))

    def test_every_step_runs_on_every_kind_of_picture(self):
        def fake(items):
            random = np.random.default_rng(0)
            values = random.random((len(items), 8))
            return values / np.linalg.norm(values, axis=1, keepdims=True)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(image_models, "embed", fake):
            items = self.dataset(folder, [
                ("a/rgb.png", self.noise(1, (90, 70))), ("a/grey.png", self.noise(2, (70, 90)).convert("L")),
                ("a/alpha.png", self.noise(3).convert("RGBA")), ("b/palette.png", self.noise(4).convert("P")),
                ("b/bits.png", self.noise(5).convert("1")), ("b/thin.png", self.noise(6, (200, 3))),
                ("b/deep.png", Image.fromarray(np.full((40, 40), 3000, np.uint16)))])
            for name, (_, _, _, _, params) in images.STEPS.items():
                with self.subTest(name):
                    kept = images.clean(items, [(name, {p["name"]: p["default"] for p in params})])[0]
                    measure_all(kept)

    def test_model_checks(self):
        vectors = {"cat": [1.0, 0, 0], "dog": [0, 1.0, 0]}
        with tempfile.TemporaryDirectory() as folder:
            items = self.dataset(folder, [(f"{label}/{label}{n:02}.png", self.noise(n + 100 * (label == "dog")))
                                          for label in ("cat", "dog") for n in range(12)])
            planted = [replace(i, label="dog") if i.name == "cat00.png" else i for i in items]

            def fake(found):
                random = np.random.default_rng(0)
                values = np.array([vectors[i.name[:3]] for i in found]) + random.normal(0, 0.01, (len(found), 3))
                values[[i.name == "cat05.png" for i in found]] = [0, 0, 1]
                return values / np.linalg.norm(values, axis=1, keepdims=True)

            with mock.patch.object(image_models, "embed", fake):
                flagged = [i.name for i, _ in images.clean(planted, ["mislabelled"])[1]]
                self.assertIn("cat00.png", flagged)
                self.assertLessEqual(set(flagged), {"cat00.png", "cat05.png"})  # never the ordinary ones
                self.assertIn("cat05.png", [i.name for i, _ in images.clean(items, [("odd_ones_out", {"percent": 10})])[1]])
                self.assertEqual(len(images.clean(items, ["model_lookalikes"])[0]), 3)  # cat, dog and the stray


class ExportTests(unittest.TestCase):
    def build(self, folder, sizes=(64, 64), count=6):
        random = np.random.default_rng(0)
        for n in range(count):
            path = Path(folder) / ("train" if n < count - 2 else "test") / ("a" if n % 2 else "b") / f"{n}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(random.integers(0, 256, (*sizes, 3), dtype=np.uint8)).save(path)
        return images.scan(folder)[0]

    def export(self, items, steps, removed=()):
        options = {}
        kept, gone, report = images.clean(items, steps, options)
        content = io.BytesIO()
        table = images.export(kept, list(removed) + gone, content, options)
        return zipfile.ZipFile(content), table, report

    def arrays(self, archive, name="dataset.npz"):
        return np.load(io.BytesIO(archive.read(name)))

    def test_normalised_channels_first(self):
        with tempfile.TemporaryDirectory() as folder:
            items = self.build(folder)
            archive, _, report = self.export(items, ["normalise_arrays", "channels_first"])
            data = self.arrays(archive)
            self.assertEqual((data["images"].shape, data["images"].dtype), ((6, 3, 64, 64), np.float32))
            train = data["images"][data["splits"] == "train"]
            np.testing.assert_allclose(train.mean(axis=(0, 2, 3)), 0, atol=1e-4)
            np.testing.assert_allclose(train.std(axis=(0, 2, 3)), 1, atol=1e-4)
            self.assertEqual(data["mean"].shape, (3,))
            self.assertEqual(report[0]["note"], "Applies to the download")

            unit = self.arrays(self.export(items, [("normalise_arrays", {"method": "0 to 1"})])[0])["images"]
            self.assertTrue(0 <= unit.min() and unit.max() <= 1)

    def test_normalising_mixed_sizes_is_explained(self):
        with tempfile.TemporaryDirectory() as folder:
            items = self.build(folder)
            marked(folder, "train/a/wide.png")
            with self.assertRaisesRegex(ValueError, "Resize"):
                self.export(images.scan(folder)[0], ["normalise_arrays"])
            self.assertEqual(len(items), 6)

    def test_parts_and_hdf5(self):
        import h5py

        with tempfile.TemporaryDirectory() as folder:
            items = self.build(folder, sizes=(512, 512), count=4)  # 0.75 MB each
            archive = self.export(items, [("split_files", {"megabytes": 2})])[0]
            parts = sorted(n for n in archive.namelist() if n.startswith("dataset"))
            self.assertEqual(parts, ["dataset_part001.npz", "dataset_part002.npz"])
            self.assertEqual(sum(len(self.arrays(archive, p)["images"]) for p in parts), 4)

            archive = self.export(items, ["hdf5_file"])[0]
            with h5py.File(io.BytesIO(archive.read("dataset.h5"))) as file:
                self.assertEqual(file["images"].shape, (4, 512, 512, 3))
                self.assertEqual([c.decode() for c in file["classes"]], ["a", "b"])

    def test_detection_layout(self):
        with tempfile.TemporaryDirectory() as folder:
            path, mask = marked(folder, "train/a.png")
            mask.save(Path(folder) / "mask.png")
            item = images.Item(path, "a.png", split="train", boxes=(("cat", *SQUARE),), mask=Path(folder) / "mask.png")
            measure_all([item])
            archive, table, _ = self.export([item], [("resize", {"width": 100, "height": 100}), "augment_flip"])
            names = set(archive.namelist())
            self.assertTrue({"images/train/a.png", "labels/train/a.txt", "labels/train/a_flip.txt", "data.yaml",
                             "annotations.json", "masks/train/a.png", "dataset.npz"} <= names)
            number, *values = archive.read("labels/train/a.txt").decode().split()
            np.testing.assert_allclose([float(v) for v in values], [0.35, 0.4, 0.3, 0.2], atol=1e-5)
            coco = json.loads(archive.read("annotations.json"))
            self.assertEqual(coco["annotations"][0]["bbox"], [20, 30, 30, 20])
            data = self.arrays(archive)
            self.assertEqual((data["boxes"].shape, data["masks"].shape), ((2, 6), (2, 100, 100)))
            self.assertEqual(list(table["boxes"]), [1, 1])

            # what we write can be read back
            with tempfile.TemporaryDirectory() as again:
                archive.extractall(again)
                items = images.scan(again)[0]
                self.assertEqual([len(i.boxes) for i in items], [1, 1])
                self.assertTrue(all(i.mask for i in items))

    def test_several_labels_per_image(self):
        with tempfile.TemporaryDirectory() as folder:
            items = self.build(folder, count=3)
            items = [replace(items[0], label="sea|sun"), replace(items[1], label="sea"), replace(items[2], label="sun")]
            archive, table, _ = self.export(items, [])
            data = self.arrays(archive)
            self.assertEqual((list(data["classes"]), data["labels"].tolist()), (["sea", "sun"], [[1, 1], [1, 0], [0, 1]]))
            self.assertIn("sea|sun", list(table["label"]))


class ApiTests(unittest.TestCase):
    HEADERS = {"X-Data-Kitchen": "1"}

    def post(self, path, data, status=200):
        response = app.test_client().post(path, data=data, headers=self.HEADERS, content_type="multipart/form-data")
        self.assertEqual(response.status_code, status, response.data[:300])
        return response

    def upload(self, folder):
        files = [(io.BytesIO(f.read_bytes()), f.relative_to(folder).as_posix())
                 for f in sorted(Path(folder).rglob("*")) if f.is_file()]
        return self.post("/api/inspect", {"kind": "images", "file": files}).get_json()

    def pictures(self, folder):
        for n, name in enumerate(("a", "b", "c", "d")):
            marked(folder, f"images/{name}.png", box=(10 + n * 5, 10, 40 + n * 5, 30))

    def test_labels_from_the_datasets_own_table_and_another(self):
        with tempfile.TemporaryDirectory() as folder:
            self.pictures(folder)
            pd.DataFrame({"file": [f"{n}.png" for n in "abcd"], "kind": ["x", "x", "y", "y"], "size": ["s", "l", "s", "l"]}
                         ).to_csv(Path(folder) / "labels.csv", index=False)
            body = self.upload(folder)
        self.assertEqual((body["labels_from"], body["summary"]["classes"]), ("labels.csv", {"x": 2, "y": 2}))

        other = self.post("/api/images/labels", {
            "id": body["id"], "table": "labels.csv", "file_column": "file", "label_columns": '["size"]'}).get_json()
        self.assertEqual(other["summary"]["classes"], {"l": 2, "s": 2})

        sent = self.post("/api/images/labels", {
            "id": body["id"], "file": (io.BytesIO(b'{"a.png": "cat", "b.png": "dog"}'), "mine.json")}).get_json()
        self.assertEqual((sent["labelled"], sent["summary"]["classes"]), (2, {"(no label)": 2, "cat": 1, "dog": 1}))

        self.post("/api/images/labels", {"id": body["id"], "file": (io.BytesIO(b"city\nOslo\n"), "no.csv")}, status=400)

    def test_container_folders_are_not_classes(self):
        with tempfile.TemporaryDirectory() as folder:
            for n, name in enumerate("ab"):
                marked(folder, f"pictures_one/{name}.png", box=(10 + n * 9, 10, 40 + n * 9, 30))
                marked(folder, f"pictures_two/{name}2.png", box=(10 + n * 9, 10, 40 + n * 9, 30))
            (Path(folder) / "labels.csv").write_text("file,label\na.png,x\nb.png,y\n")
            body = self.upload(folder)
        self.assertEqual((body["labels_from"], body["summary"]["classes"]), ("labels.csv", {"(no label)": 2, "x": 1, "y": 1}))

    def test_cook_a_detection_set(self):
        with tempfile.TemporaryDirectory() as folder:
            self.pictures(folder)
            labels = Path(folder) / "labels"
            labels.mkdir()
            for name in "abcd":
                (labels / f"{name}.txt").write_text("0 0.25 0.33 0.3 0.33\n")
            (Path(folder) / "data.yaml").write_text("names: [thing]\n")
            body = self.upload(folder)
        self.assertEqual(body["summary"]["boxes"], 4)

        steps = json.dumps([["resize", {"width": 64, "height": 64}], ["augment_flip", {}], ["channels_first", {}]])
        cooked = self.post("/api/images/process", {"id": body["id"], "steps": steps}).get_json()
        self.assertEqual((cooked["after"]["images"], cooked["after"]["boxes"], cooked["detection"], cooked["arrays"]),
                         (8, 8, True, ["dataset.npz"]))
        recipe = json.loads(self.post("/api/recipe", {"id": body["id"]}).data)
        self.assertEqual((recipe["kind"], [s["name"] for s in recipe["steps"]]),
                         ("images", ["resize", "augment_flip", "channels_first"]))
        archive = zipfile.ZipFile(io.BytesIO(self.post("/api/download", {"id": body["id"]}).data))
        self.assertIn("data.yaml", archive.namelist())


if __name__ == "__main__":
    unittest.main()
