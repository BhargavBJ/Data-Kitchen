import io
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import bson
import numpy as np
import pandas as pd
from PIL import Image

from algortihms import types
from data_store.mongo_connection import MAX_DOCUMENT, has_oversized_row, to_records
from engine import image_models, images
from engine.execute_algorithms import ALGORITHMS, PARAMS, run_steps
from engine.get_dataset import get_dataset
from engine.kind_steps import KIND_STEPS
from engine.profile import profile
from engine.tables import clean_tables, load_tables
from ingestion import kaggle_ingestion as kaggle
from ui.app import app

HEADERS = {"X-Data-Kitchen": "1"}


def frame():
    return pd.DataFrame({
        "a": [1.0, 1.0, None, 3.0],
        "b": ["x", "x", None, None],
        "empty": [None, None, None, None],
    })


REQUIRED = {n for n in ALGORITHMS if any(p.get("placeholder", "").startswith("required") for p in PARAMS[n])}

class AlgorithmTests(unittest.TestCase):
    def shape(self, *steps):
        return run_steps(frame(), steps)[0].shape

    def test_drops(self):
        self.assertEqual(self.shape("drop_columns_all"), (4, 2))
        self.assertEqual(self.shape("drop_rows_all"), (3, 3))
        self.assertEqual(self.shape("remove_duplicates"), (3, 3))
        self.assertEqual(self.shape("drop_rows_any"), (0, 3))
        self.assertEqual(self.shape("drop_columns_any"), (4, 0))
        self.assertEqual(self.shape(("drop_threshold", {"threshold": 0.6})), (2, 3))
        self.assertEqual(self.shape(("drop_threshold", {"axis": "columns"})), (4, 2))

    def test_impute(self):
        for name in ("impute_mean", "impute_median"):
            self.assertEqual(run_steps(frame(), [name])[0]["a"].isna().sum(), 0)

    def test_every_step_runs_with_default_settings(self):
        messy = pd.DataFrame({
            "id": range(20),
            "n": [float(i) if i % 5 else None for i in range(20)],
            "money": [f"${i},000" for i in range(20)],
            "when": ["2024-01-02", "03/04/2024"] * 10,
            "flag": ["yes", "no"] * 10,
            "word": [" A ", "a", None, "N/A"] * 5,
        })
        for name in ALGORITHMS:
            params = {p["name"]: p["default"] for p in PARAMS[name]}
            if name in REQUIRED:
                params["columns"] = "ID"
            if name == "drop_threshold":
                params["threshold"] /= 100  # the UI shows a percentage
            with self.subTest(name):
                run_steps(messy, [(name, params)])
                if "columns" not in params or not params["columns"]:
                    run_steps(pd.DataFrame(), [(name, params)])

    def test_messy_values_are_repaired(self):
        df = pd.DataFrame({"Price ": ["$1,200", "ERROR", "30"], "Zip": ["007", "010", "020"]})
        out = run_steps(df, ["normalize_column_names", "missing_tokens", ("fix_numbers", {"ratio": 80})])[0]
        self.assertEqual(out["price"].dropna().tolist(), [1200, 30])
        self.assertEqual(out["zip"].tolist(), ["007", "010", "020"])
        self.assertEqual(types.fix_booleans(pd.DataFrame({"f": ["Yes", "no", None]}))["f"].sum(), 1)

    def test_recommendations(self):
        df = pd.DataFrame({"n": ["1", "UNKNOWN", "3"], "c": ["a", "a ", "b"]})
        self.assertTrue({"missing_tokens", "trim_whitespace", "fix_numbers"} <= set(profile(df)[1]))

    def test_records_use_null(self):
        self.assertIsNone(to_records(frame())[2]["a"])


class IngestionTests(unittest.TestCase):
    def test_csv(self):
        self.assertEqual(get_dataset("sources/csv/customers.csv").shape[1], 5)

    def test_bad_inputs(self):
        for source in ("sources/csv/example.csv", "sources/xcel/example.xlsx", "x.zip", "kaggle:../etc"):
            with self.assertRaises(ValueError, msg=source):
                get_dataset(source)


class ProfileTests(unittest.TestCase):
    def test_mostly_empty_columns_are_not_filled(self):
        df = pd.DataFrame({"full": ["a", "a", "b", None], "sparse": ["x", None, None, None]})
        self.assertEqual(profile(df)[1]["impute_mode"], {"columns": "full"})


class MultiFileTests(unittest.TestCase):
    def post(self, url, **data):
        return app.test_client().post(url, data=data, headers=HEADERS)

    def inspect(self):
        files = [(io.BytesIO(b"id,a\n1, x \n1, x \n"), "one.csv"), (io.BytesIO(b"id,b\n1,2\n2,\n"), "two.csv")]
        return self.post("/api/inspect", file=files).get_json()

    def cook(self, steps, **fields):
        result_id = self.inspect()["id"]
        return result_id, self.post("/api/process", id=result_id, steps=json.dumps(steps), **fields)

    def test_separate_files_share_a_recipe(self):
        body = self.inspect()
        self.assertEqual(([t["name"] for t in body["tables"]], body["shared_columns"]), (["one.csv", "two.csv"], ["id"]))
        # "b" exists only in the second file, so the step is skipped for the first.
        result_id, response = self.cook(["remove_duplicates", ["impute_mean", {"columns": "b"}]])
        tables = response.get_json()["tables"]
        self.assertEqual([t["after"]["rows"] for t in tables], [1, 2])
        self.assertEqual(len(tables[0]["report"]), 1)
        archive = zipfile.ZipFile(io.BytesIO(self.post("/api/download", id=result_id).data))
        self.assertEqual(sorted(archive.namelist()), ["one-cleaned.csv", "two-cleaned.csv"])

    def test_every_step_works_across_different_files(self):
        tables = [
            ("a.csv", pd.DataFrame({"id": range(12), "price": [f"${i}" for i in range(12)], "n": [1.0, None] * 6})),
            ("b.csv", pd.DataFrame({"id": range(12), "when": ["2024-01-02"] * 12, "word": [" x ", None, "y"] * 4})),
        ]
        for name in ALGORITHMS:
            params = {p["name"]: p["default"] for p in PARAMS[name]}
            if name in REQUIRED:
                params["columns"] = "id"
            if name == "drop_threshold":
                params["threshold"] /= 100
            with self.subTest(name):
                self.assertEqual(len(clean_tables(tables, [(name, params)])), 2)

    def test_unknown_column_is_reported(self):
        response = self.cook([["impute_mean", {"columns": "nope"}]])[1]
        self.assertEqual(response.status_code, 400)

    def test_stack_and_join(self):
        stacked = self.cook([], mode="stack")[1].get_json()["tables"][0]
        self.assertEqual((stacked["after"]["rows"], "source_file" in stacked["cleaned"]["columns"]), (4, True))
        joined = self.cook([], mode="join", key="id", how="inner")[1].get_json()["tables"][0]
        self.assertEqual(joined["cleaned"]["columns"], ["id", "a", "b"])
        self.assertEqual(self.cook([], mode="join", key="a")[1].status_code, 400)
        response = self.cook([], mode="join", key="id", join_files=json.dumps(["one.csv"]))[1]
        self.assertEqual(response.status_code, 400)

    def test_each_table_is_saved_to_its_own_collection(self):
        result_id = self.cook([])[0]
        with mock.patch("ui.app.open_client"), mock.patch("ui.app.save_raw", return_value=1), \
                mock.patch("ui.app.save_processed", return_value=1) as saved:
            self.post("/api/save", id=result_id, collection="shop")
        self.assertEqual([c.args[2] for c in saved.call_args_list], ["shop_one", "shop_two"])

    def test_zip_upload(self):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as content:
            content.writestr("data/x.csv", "a\n1\n")
            content.writestr("data/y.csv", "a\n2\n")
        archive.seek(0)
        body = self.post("/api/inspect", file=(archive, "set.zip")).get_json()
        self.assertEqual(len(body["tables"]), 2)


class CustomStepTests(unittest.TestCase):
    def step(self, code):
        return run_steps(frame(), [("custom", {"title": "Mine", "code": code})])

    def test_custom_step_runs_in_order(self):
        out, report = self.step("def clean(df):\n    return df.head(2)")
        self.assertEqual((len(out), report[0]["label"], report[0]["rows_removed"]), (2, "Mine", 2))

    def test_custom_step_errors_are_reported(self):
        for code in ("def clean(df):\n    return 1", "x = 1", "def clean(df):\n    raise KeyError('z')"):
            with self.assertRaisesRegex(ValueError, "Mine failed"):
                self.step(code)

    def test_custom_code_can_be_switched_off(self):
        with mock.patch.dict("os.environ", {"DATA_KITCHEN_CUSTOM_CODE": "0"}), self.assertRaises(ValueError):
            self.step("def clean(df):\n    return df")


class FakeResponse:
    ok, status_code = True, 200

    def __init__(self, content):
        self.content = content

    def iter_content(self, size):
        yield self.content

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class KaggleTests(unittest.TestCase):
    def test_links(self):
        for value in ("a/b", "https://www.kaggle.com/datasets/a/b?select=x.csv", "kaggle.com/datasets/a/b/data"):
            self.assertEqual(kaggle.parse_handle(value), "a/b")
        for value in ("a", "../x", "https://www.kaggle.com/competitions/titanic"):
            with self.assertRaises(ValueError):
                kaggle.parse_handle(value)

    def test_download_is_loaded_then_deleted(self):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as content:
            content.writestr("x.csv", "a\n1\n")
        folders = []
        real = kaggle.route_folder

        def spy(folder):
            folders.append(folder)
            return real(folder)

        with mock.patch.object(kaggle.requests, "get", return_value=FakeResponse(archive.getvalue())), \
                mock.patch.object(kaggle, "route_folder", spy):
            self.assertEqual(kaggle.load_kaggle("a/b", "x.csv")["a"].tolist(), [1])
        self.assertFalse(Path(folders[0]).exists())


class ApiTests(unittest.TestCase):
    def post(self, url, headers=HEADERS, **data):
        return app.test_client().post(url, data=data, headers=headers)

    def inspect(self):
        upload = (io.BytesIO(b"a,b\n1,\n1,\n,\n"), "t.csv")
        return self.post("/api/inspect", file=upload).get_json()

    def cook(self):
        result_id = self.inspect()["id"]
        body = self.post("/api/process", id=result_id, steps=json.dumps(["drop_rows_all"])).get_json()
        return {"id": result_id, **body["tables"][0]}

    def test_inspect_process_and_download(self):
        result_id = self.inspect()["id"]
        self.assertEqual(self.post("/api/download", id=result_id).status_code, 410)  # not cooked yet
        body = self.cook()
        self.assertEqual(body["after"]["rows"], 2)
        self.assertIsNone(body["cleaned"]["rows"][0][1])
        self.assertEqual(self.post("/api/download", id=body["id"]).data.decode().splitlines()[0], "a,b")
        self.assertEqual(self.post("/api/process", id="gone").status_code, 410)

    def test_save_to_two_servers(self):
        result_id = self.cook()["id"]
        with mock.patch("ui.app.open_client"), mock.patch("ui.app.save_raw", return_value=3), \
                mock.patch("ui.app.save_processed", return_value=2):
            body = self.post("/api/save", id=result_id, local_uri="mongodb://x", cloud_uri="mongodb+srv://y").get_json()
        self.assertEqual([(r["target"], r["raw"], r["cleaned"]) for r in body["results"]],
                         [("Local", 3, 2), ("Cloud", 3, 2)])

    def test_kaggle_raw_data_is_not_saved(self):
        def fake(handle, file, folder, username, key, **options):
            frame().to_csv(f"{folder}/x.csv", index=False)

        with mock.patch("ui.app.fetch", fake):
            result_id = self.post("/api/inspect", kaggle="a/b").get_json()["id"]
        self.post("/api/process", id=result_id, steps="[]")
        with mock.patch("ui.app.open_client"), mock.patch("ui.app.save_raw") as raw, \
                mock.patch("ui.app.save_processed", return_value=4):
            self.post("/api/save", id=result_id)
        raw.assert_not_called()

    def test_bad_link_does_not_echo_it(self):
        body = self.post("/api/mongo/test", cloud_uri="http://user:secret@host").get_data(as_text=True)
        self.assertNotIn("secret", body)

    def test_cross_site_post_is_refused(self):
        self.assertEqual(self.post("/api/save", headers={}).status_code, 403)

    def test_page(self):
        self.assertEqual(app.test_client().get("/").status_code, 200)


class SaveShapeTests(unittest.TestCase):
    """What the data must look like for MongoDB to take it."""

    def test_an_id_column_and_huge_numbers_are_made_storable(self):
        df = pd.DataFrame({"_id": ["a1"], "original_id": ["kept"], "ref": pd.Series([10**30], dtype=object)})
        record = to_records(df)[0]
        self.assertEqual(record, {"original_id_": "a1", "original_id": "kept", "ref": str(10**30)})
        bson.encode(record)

    def test_rows_over_the_document_limit_are_noticed(self):
        self.assertTrue(has_oversized_row(pd.DataFrame({"text": ["x" * MAX_DOCUMENT]})))
        self.assertFalse(has_oversized_row(pd.DataFrame({"text": ["x" * (MAX_DOCUMENT // 2), None], "n": [1, 2]})))
        self.assertFalse(has_oversized_row(pd.DataFrame()))


class KindStepTests(unittest.TestCase):
    def test_every_offered_step_exists_and_runs_on_that_kind(self):
        details = pd.DataFrame({"file_name": ["a.wav", "b.wav", "c.wav", "d.wav"], "format": ["wav"] * 4,
                                "size_bytes": [10, 20, 30, 40], "duration_seconds": [1.0, 2.0, 3.0, None]})
        for kind, offered in KIND_STEPS.items():
            for name, settings in offered.items():
                with self.subTest(kind=kind, step=name):
                    params = {p["name"]: p["default"] for p in PARAMS[name]}
                    if name in ("drop_columns", "keep_columns"):  # the user names these
                        params["columns"] = "format"
                    run_steps(details, [(name, {**params, **settings})])


if __name__ == "__main__":
    unittest.main()


def picture_folder(root):
    """Two classes holding a copy, a relabelled copy, a corrupt file and a dark frame."""
    random = np.random.default_rng(1)
    for label in ("cats", "dogs"):
        folder = Path(root) / label
        folder.mkdir()
        for n in range(6):
            blocks = random.integers(60, 200, (8, 8, 3), dtype=np.uint8)
            Image.fromarray(blocks).resize((80, 64), Image.NEAREST).save(folder / f"{n}.png")
    shutil.copy(Path(root) / "cats/0.png", Path(root) / "cats/copy.png")
    shutil.copy(Path(root) / "cats/1.png", Path(root) / "dogs/stolen.png")
    (Path(root) / "cats/broken.jpg").write_bytes(b"not an image")
    Image.new("RGB", (80, 64), "black").save(Path(root) / "dogs/dark.png")


class ImageTests(unittest.TestCase):
    def test_clean_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            picture_folder(folder)
            items, unreadable, _ = images.scan(folder)
            self.assertEqual((len(items), len(unreadable)), (15, 1))
            steps = ["conflicting_labels", "exact_duplicates", "remove_dark",
                     ("resize", {"width": 32, "height": 32}), "split", "augment_flip"]
            kept, removed, _ = images.clean(items, steps)
            self.assertEqual(sorted(i.name for i, _ in removed), ["1.png", "copy.png", "dark.png", "stolen.png"])
            with tempfile.TemporaryFile() as target:
                table = images.export(kept, removed, target)
                with zipfile.ZipFile(target) as archive:
                    data = np.load(io.BytesIO(archive.read("dataset.npz")))
                    self.assertEqual(data["images"].shape, (len(table), 32, 32, 3))
                    self.assertTrue(set(table["file"]) <= set(archive.namelist()))
            augmented = table[table["file"].str.contains("_flip")]
            self.assertEqual(set(augmented["split"]), {"train"})

    def test_every_image_step_runs(self):
        stand_in = lambda items: np.eye(len(items), 8)  # tests never download the model
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(image_models, "embed", stand_in):
            picture_folder(folder)
            items = images.scan(folder)[0]
            for name in images.STEPS:
                with self.subTest(name):
                    images.clean(items, [(name, {p["name"]: p["default"] for p in images.STEPS[name][4]})])

    def test_api(self):
        client = app.test_client()
        options = {"base_url": "http://localhost", "headers": {"X-Data-Kitchen": "1"}}
        with tempfile.TemporaryDirectory() as folder:
            picture_folder(folder)
            files = [(io.BytesIO(f.read_bytes()), f"pets/{f.relative_to(folder).as_posix()}")
                     for f in sorted(Path(folder).rglob("*")) if f.is_file()]
        found = client.post("/api/inspect", data={"kind": "images", "file": files}, **options).get_json()
        self.assertEqual(found["summary"]["classes"], {"cats": 7, "dogs": 8})
        done = client.post("/api/images/process", data={"id": found["id"], "steps": '[["exact_duplicates", {}]]'}, **options)
        self.assertEqual(done.status_code, 200)
        self.assertEqual(client.post("/api/download", data={"id": found["id"]}, **options).mimetype, "application/zip")
        self.assertEqual(client.post("/api/process", data={"id": found["id"]}, **options).status_code, 410)


class NewStepTests(unittest.TestCase):
    def test_reshape_and_prepare(self):
        df = pd.DataFrame({"city": ["Pune, IN", "Oslo, NO"] * 10, "size": ["low", "high"] * 10,
                           "label": ["a"] * 16 + ["b"] * 4, "n": range(20)})
        out = run_steps(df, [("split_column", {"column": "city", "separator": ", "}),
                             ("ordinal_encode", {"column": "size", "order": "low, high"}),
                             ("filter_rows", {"column": "n", "operator": "less than", "value": "19"}),
                             ("balance_classes", {"target": "label", "method": "smote"}),
                             ("split_data", {"target": "label"})])[0]
        train = out[out["split"] == "train"]["label"].value_counts()
        self.assertEqual(train["a"], train["b"])  # only the training rows are balanced
        self.assertEqual(set(out["city_2"]), {"IN", "NO"})
        self.assertEqual(set(out["size"]), {0, 1})
        self.assertEqual(set(out["split"]), {"train", "validation", "test"})

    def test_every_excel_sheet_is_loaded(self):
        with tempfile.TemporaryDirectory() as folder:
            with pd.ExcelWriter(Path(folder) / "book.xlsx") as writer:
                for name in ("jan", "feb"):
                    frame().to_excel(writer, sheet_name=name, index=False)
            tables, _ = load_tables(folder, "tables")
        self.assertEqual([name for name, _ in tables], ["book - jan.xlsx", "book - feb.xlsx"])
