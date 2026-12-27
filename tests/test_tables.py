"""What each table step actually does."""
import io
import json
import unittest
import zipfile

import bson
import numpy as np
import pandas as pd

from data_store.mongo_connection import to_records
from engine.execute_algorithms import ALGORITHMS, arrange, run_steps
from engine.profile import profile
from engine.tables import clean_tables
from ui.app import app


def run(df, step_name, references=None, **settings):
    return run_steps(df, [(step_name, settings)], references)[0]


def column(df, wanted, step_name, references=None, **settings):
    return run(df, step_name, references, **settings)[wanted].tolist()


def table(**columns):
    return pd.DataFrame(columns)


class SpreadsheetTests(unittest.TestCase):
    def test_header_row_is_found_below_titles(self):
        df = pd.DataFrame([["Sales report", None], [None, None], ["city", "units"], ["Pune", 3], ["Oslo", 4]],
                          columns=["Unnamed: 0", "Unnamed: 1"])
        out = run(df, "promote_header")
        self.assertEqual(list(out.columns), ["city", "units"])
        self.assertEqual(out["units"].tolist(), [3, 4])
        self.assertTrue(pd.api.types.is_numeric_dtype(out["units"]))

    def test_header_over_two_rows(self):
        df = pd.DataFrame([["jan", "feb"], [1, 2]], columns=["sales", "Unnamed: 1"])
        self.assertEqual(list(run(df, "join_header_rows").columns), ["sales jan", "sales feb"])

    def test_layout_rows(self):
        df = table(item=["a", None, "Total"], n=[1, None, 1])
        self.assertEqual(column(df, "item", "drop_total_rows"), ["a"])
        self.assertEqual(run(df, "drop_edges", first=1, last=1)["n"].isna().tolist(), [True])
        self.assertEqual(column(table(k=["a", None, "b", None]), "k", "fill_merged"), ["a", "a", "b", "b"])

    def test_error_codes(self):
        out = run(table(n=["1", "#DIV/0!", "3"]), "excel_errors")
        self.assertEqual(out["n"].isna().sum(), 1)
        self.assertTrue(pd.api.types.is_numeric_dtype(out["n"]))


class TextTests(unittest.TestCase):
    def test_noise_and_accents(self):
        df = table(t=["see https://a.io now @bob #tag \U0001F600"])
        self.assertEqual(column(df, "t", "remove_noise"), ["see now"])
        self.assertEqual(column(table(t=["café"]), "t", "remove_accents"), ["cafe"])

    def test_similar_spellings(self):
        df = table(c=["Bangalore", "Bangalore", "Banglore", "Delhi"])
        self.assertEqual(column(df, "c", "group_similar"), ["Bangalore"] * 3 + ["Delhi"])
        codes = table(c=["item 1", "item 2"])
        self.assertEqual(column(codes, "c", "group_similar"), ["item 1", "item 2"])

    def test_mapping_and_extraction(self):
        df = table(c=["Bengaluru", "x"])
        self.assertEqual(column(df, "c", "map_values", column="c", mapping="bengaluru => Bangalore"), ["Bangalore", "x"])
        out = run(table(c=["id 42 ok"]), "extract_pattern", column="c", pattern=r"(\d+)", name="num")
        self.assertEqual(out["num"].tolist(), ["42"])

    def test_formats(self):
        self.assertEqual(column(table(p=["098765 43210", "123"]), "p", "phone_by_country", columns="p", country="IN")[0], "+919876543210")
        ips = run(table(a=["10.0.0.1", "999.1.1.1"]), "validate_format", columns="a", kind="ip address")["a"]
        self.assertEqual(ips.isna().tolist(), [False, True])
        codes = run(table(z=["560001", "abc"]), "validate_format", columns="z", kind="postcode", country="IN")["z"]
        self.assertEqual(codes.isna().tolist(), [False, True])
        urls = run(table(u=["example.com/x", "not a url"]), "validate_format", columns="u", kind="url")["u"]
        self.assertEqual(urls.isna().tolist(), [False, True])

    def test_indian_scripts_survive_cleaning(self):
        for step in ("remove_punctuation", "remove_accents"):
            self.assertEqual(column(table(t=["हिन्दी में लिखा"]), "t", step), ["हिन्दी में लिखा"])

    def test_reshaping_text(self):
        self.assertEqual(column(table(c=[42]), "c", "pad_text", columns="c", width=5), ["00042"])
        self.assertEqual(column(table(c=["abcdef"]), "c", "cut_text", length=3), ["abc"])
        out = run(table(n=["Dr. Ada M. Lovelace", "Turing, Alan"]), "split_names", column="n")
        self.assertEqual(out["n_first_name"].tolist(), ["Ada", "Alan"])
        self.assertEqual(out["n_last_name"].tolist(), ["Lovelace", "Turing"])
        self.assertEqual(column(table(c=["india", "USA", "Narnia"]), "c", "country_codes", columns="c"), ["IN", "US", "Narnia"])
        self.assertEqual(column(table(t=["teh cat"]), "t", "spell_correct", columns="t"), ["the cat"])

    def test_numbers_in_text(self):
        self.assertEqual(column(table(p=["45%", "5"]), "p", "percentages")[0], 0.45)
        weights = column(table(w=["2 kg", "500g", "1 lb", "far"]), "w", "convert_units", columns="w", to="kg")
        self.assertEqual(weights[:2], [2.0, 0.5])
        self.assertAlmostEqual(weights[2], 0.453592, places=5)
        self.assertTrue(np.isnan(weights[3]))
        self.assertEqual(column(table(t=["212 F"]), "t", "convert_units", columns="t", to="c"), [100.0])


class DateTests(unittest.TestCase):
    def test_numbers_to_dates(self):
        self.assertEqual(str(column(table(d=[44562]), "d", "excel_dates", columns="d")[0].date()), "2022-01-01")
        self.assertEqual(column(table(d=[0]), "d", "unix_dates", columns="d")[0], pd.Timestamp("1970-01-01"))

    def test_zones_and_durations(self):
        df = table(d=pd.to_datetime(["2024-01-01 00:00"]))
        self.assertEqual(column(df, "d", "time_zone")[0], pd.Timestamp("2024-01-01 05:30"))
        self.assertEqual(column(table(t=["2h 30m", "1:15", "1 day"]), "t", "durations", columns="t"), [150.0, 75.0, 1440.0])

    def test_differences(self):
        df = table(a=["2024-01-01"], b=["2024-01-11"], born=["2000-06-15"])
        self.assertEqual(column(df, "difference", "date_difference", start="a", end="b"), [10.0])
        self.assertEqual(column(df, "born_age", "age_from_date", column="born", as_of="2024-06-14"), [23])

    def test_flags(self):
        out = run(table(d=pd.to_datetime(["2024-12-25", "2024-12-28"])), "date_flags", country="US")
        self.assertEqual(out["d_holiday"].tolist(), [1, 0])
        self.assertEqual(out["d_weekend"].tolist(), [0, 1])


class ShapeTests(unittest.TestCase):
    def test_columns(self):
        df = table(a=[1], Unnamed_1=[2], b=[3])
        self.assertEqual(list(run(df, "drop_pattern", pattern="^unnamed").columns), ["a", "b"])
        self.assertEqual(list(run(df, "reorder_columns", columns="b").columns), ["b", "a", "Unnamed_1"])

    def test_wide_and_long(self):
        wide = table(id=[1, 2], jan=[10, 30], feb=[20, 40])
        long = run(wide, "unpivot", columns="jan, feb", name="month", value="sales")
        self.assertEqual(long.shape, (4, 3))
        back = run(long, "pivot", index="id", column="month", value="sales")
        self.assertEqual(back[["sales_jan", "sales_feb"]].values.tolist(), [[10, 20], [30, 40]])

    def test_grouping_and_lists(self):
        df = table(g=["a", "a", "b"], n=[1, 2, 3])
        self.assertEqual(column(df, "n", "summarise", group_by="g"), [3, 3])
        self.assertEqual(column(table(t=["x; y", None]), "t", "explode_column", column="t")[:2], ["x", "y"])
        times = table(when=["2024-01-01 01:00", "2024-01-01 09:00", "2024-01-02 00:00"], n=[1, 2, 3])
        self.assertEqual(column(times, "n", "resample", date_column="when"), [3, 3])

    def test_other_files(self):
        other = {"cities.csv": table(code=[1, 2], name=["Pune", "Oslo"])}
        df = table(code=["1", "2", "3"])
        found = run(df, "lookup", other, table="cities.csv", key="code")
        self.assertEqual(found["name"].tolist()[:2], ["Pune", "Oslo"])
        self.assertEqual(column(df, "code_found", "check_exists", other, table="cities.csv", key="code"), [1, 1, 0])
        with self.assertRaises(ValueError):
            run(df, "lookup", other, table="nope.csv", key="code")


class RowTests(unittest.TestCase):
    def test_conditions(self):
        df = table(age=[10, 20, 30], city=["Pune", "Nagpur", "Oslo"])
        self.assertEqual(column(df, "age", "filter_many", conditions="age >= 20\ncity contains pur"), [20])
        self.assertEqual(column(df, "age", "filter_many", conditions="age < 15\ncity = Oslo", match="any"), [10, 30])

    def test_rules(self):
        df = table(start=[1, 5], end=[2, 4], a=[1, 1], b=[2, 2], total=[3, 9])
        self.assertEqual(column(df, "rule_broken_start", "cross_rule", left="start", operator="<=", right="end"), [0, 1])
        self.assertEqual(len(run(df, "cross_rule", left="a, b", operator="add up to", right="total", action="remove")), 1)

    def test_selection(self):
        df = table(g=list("aabb") * 5, n=range(20))
        self.assertEqual(sorted(column(df, "n", "top_n", order_by="n", group_by="g", count=1)), [17, 19])
        sample = run(df, "stratified_sample", column="g", percent=50)
        self.assertEqual(sample["g"].value_counts().to_dict(), {"a": 5, "b": 5})


class OutlierTests(unittest.TestCase):
    values = [10, 11, 9, 10, 12, 8, 10, 11, 9, 10, 11, 9, 10, 12, 8, 10, 11, 9, 10, 11, 9, 10, 500]

    def test_column_limits(self):
        df = table(n=self.values)
        for step in ("grubbs", "trim_percentile"):
            with self.subTest(step):
                self.assertNotIn(500, column(df, "n", step))
        self.assertEqual(column(df, "n_outlier", "flag_outliers")[-1], 1)

    def test_within_groups(self):
        df = table(g=["low"] * 10 + ["high"] * 10, n=[1, 2, 3, 2, 1, 2, 3, 2, 1, 90] + [90, 91, 92, 91, 90, 91, 92, 91, 90, 91])
        out = run(df, "group_outliers", columns="n", group_by="g")
        self.assertEqual(len(out), 19)
        self.assertEqual(out[out["g"] == "low"]["n"].max(), 3)

    def test_spikes(self):
        self.assertNotIn(99, column(table(n=[1, 2, 3, 99, 5, 6, 7]), "n", "hampel", window=5))

    def test_models(self):
        random = np.random.default_rng(0)
        df = table(a=np.append(random.normal(0, 1, 200), 25), b=np.append(random.normal(0, 1, 200), 25))
        for step in ("isolation_forest", "local_outlier", "mahalanobis", "dbscan", "one_class_svm"):
            with self.subTest(step):
                self.assertEqual(column(df, "is_outlier", step, action="flag")[-1], 1)
                self.assertNotIn(25, column(df, "a", step))


class MissingTests(unittest.TestCase):
    def setUp(self):
        x = np.arange(60, dtype=float)
        self.df = table(x=x, y=2 * x, kind=np.where(x < 30, "small", "big"))
        self.df.loc[10, "y"] = np.nan
        self.df.loc[45, "kind"] = None

    def test_estimates_from_other_columns(self):
        for step in ("regression_impute", "forest_impute", "hot_deck", "knn_impute", "iterative_impute"):
            with self.subTest(step):
                self.assertAlmostEqual(column(self.df, "y", step, columns="y")[10], 20, delta=4)
        for step in ("forest_impute", "regression_impute", "hot_deck", "knn_category"):
            with self.subTest(step):
                self.assertEqual(column(self.df, "kind", step, columns="kind")[45], "big")

    def test_simple_fills(self):
        df = table(n=[1.0, None, 3.0, 5.0], t=["a", None, "a", "b"])
        self.assertEqual(column(df, "n", "fill_extreme")[1], 5)
        self.assertGreater(column(df, "n", "end_of_distribution")[1], 5)
        self.assertEqual(column(df, "t", "missing_category")[1], "Missing")
        self.assertEqual(column(df, "t", "fill_constant", columns="t", value="?")[1], "?")

    def test_fills_in_order(self):
        df = table(g=["a", "a", "b", "b"], n=[1.0, None, None, 8.0])
        self.assertEqual(column(df, "n", "group_fill", columns="n", group_by="g", method="forward")[1], 1)
        self.assertTrue(np.isnan(column(df, "n", "group_fill", columns="n", group_by="g")[2]))
        self.assertEqual(column(table(n=[2.0, 4.0, None]), "n", "rolling_fill")[2], 3)
        self.assertEqual(column(table(n=[1.0, 2.0, None, 4.0]), "n", "seasonal_fill", period=2)[2], 1)

    def test_interpolation_methods(self):
        df = table(when=["2024-01-01", "2024-01-02", "2024-01-05"], n=[0.0, None, 8.0])
        self.assertEqual(column(df, "n", "interpolate", method="time", time_column="when")[1], 2)
        self.assertEqual(column(df, "n", "interpolate")[1], 4)
        squares = table(n=[0.0, 1.0, None, 9.0, 16.0])
        self.assertAlmostEqual(column(squares, "n", "interpolate", method="polynomial")[2], 4, places=6)
        self.assertIn(column(squares, "n", "interpolate", method="nearest")[2], (1, 9))
        self.assertFalse(np.isnan(column(squares, "n", "interpolate", method="spline")[2]))


class FeatureTests(unittest.TestCase):
    def test_new_columns(self):
        df = table(a=[2.0, 3.0], b=[5.0, 0.0])
        self.assertEqual(column(df, "result", "formula", left="a", right="10"), [20, 30])
        self.assertEqual(column(df, "a_per_b", "ratio", top="a", bottom="b")[0], 0.4)
        self.assertEqual(column(df, "a_x_b", "interactions"), [10, 0])
        self.assertEqual(column(df, "a_pow2", "polynomial", columns="a"), [4, 9])
        self.assertEqual(column(table(t=["two words"]), "t_words", "text_length"), [2])

    def test_history_columns(self):
        df = table(day=[3, 1, 2], shop=["x", "x", "x"], n=[30, 10, 20])
        self.assertEqual(column(df, "n_lag1", "lag", columns="n", order_by="day")[0], 20)
        self.assertEqual(column(df, "n_mean2", "rolling", columns="n", window=2, order_by="day", group_by="shop")[0], 25)

    def test_bins_and_words(self):
        self.assertEqual(column(table(age=[5, 30, 70]), "age_range", "custom_bins", column="age", edges="18, 65",
                                labels="child, adult, senior"), ["child", "adult", "senior"])
        out = run(table(t=["red apple", "green apple"]), "tfidf", column="t", words=5)
        self.assertGreater(out["t_tfidf_red"][0], out["t_tfidf_apple"][0])

    def test_shapes(self):
        df = table(n=[1.0, 4.0, 9.0, 100.0])
        self.assertEqual(column(df, "n", "sqrt_transform"), [1, 2, 3, 10])
        self.assertEqual(column(df, "n", "reciprocal")[1], 0.25)
        changed = run(df, "boxcox_transform")["n"]
        self.assertAlmostEqual(changed.mean(), 0, places=6)

    def test_encoders(self):
        df = table(c=["a", "a", "b", "c"], y=[1, 1, 0, 0])
        self.assertEqual(column(df, "c", "count_encode", columns="c"), [2, 2, 1, 1])
        means = column(df, "c", "target_encode", columns="c", target="y", smoothing=0)
        self.assertEqual(means, [1, 1, 0, 0])
        weights = column(df, "c", "woe_encode", columns="c", target="y")
        self.assertGreater(weights[0], 0)
        self.assertLess(weights[2], 0)
        self.assertEqual(run(df, "binary_encode", columns="c").filter(like="c_bit").shape, (4, 2))
        self.assertTrue(all(0 <= v < 4 for v in column(df, "c", "hash_encode", columns="c", buckets=4)))
        self.assertEqual(list(run(df, "one_hot", columns="c", drop_first="yes").columns), ["y", "c_b", "c_c"])

    def test_choosing_columns(self):
        random = np.random.default_rng(0)
        a, b = random.normal(size=200), random.normal(size=200)
        label = (a > 0).astype(int)
        df = table(a=a, b=b, both=a + b, label=label)
        self.assertEqual(run(df.drop(columns="label"), "vif_filter").shape[1], 2)
        chosen = df[["a", "b", "label"]]
        self.assertEqual(list(run(chosen, "mutual_information", target="label", keep=1).columns), ["a", "label"])
        self.assertEqual(list(run(chosen, "chi_square", target="label", keep=1).columns), ["a", "label"])
        leaky = chosen.assign(copy=np.where(label, "yes", "no"))
        self.assertNotIn("copy", run(leaky, "target_leaks", target="label").columns)
        for step, prefix in (("truncated_svd", "svd_"), ("ica", "ica_"), ("pca", "pca_")):
            with self.subTest(step):
                self.assertEqual(run(chosen, step, columns="a, b").filter(like=prefix).shape[1], 2 if step != "truncated_svd" else 1)

    def test_memory(self):
        out, report = run_steps(table(n=np.arange(100), c=["x"] * 100), ["downcast"])
        self.assertEqual(str(out["n"].dtype), "int8")
        self.assertIn("Memory", report[0]["note"])


class SeveralTablesTests(unittest.TestCase):
    def test_later_steps_see_columns_made_by_earlier_ones(self):
        sheet = lambda city: pd.DataFrame([["City", "Weight"], [city, "2 kg"]], columns=["Unnamed: 0", "Unnamed: 1"])
        results = clean_tables([("a", sheet("Pune")), ("b", sheet("Oslo"))],
                               [("promote_header", {}), ("convert_units", {"columns": "Weight", "to": "g"})])
        self.assertEqual([out["Weight"].tolist() for _, out, _ in results], [[2000.0], [2000.0]])
        with self.assertRaises(ValueError):
            clean_tables([("a", sheet("Pune")), ("b", sheet("Oslo"))], [("drop_columns", {"columns": "nope"})])

    def test_nothing_is_suggested_before_the_header_is_found(self):
        df = pd.DataFrame([["City", None], ["Pune", 1]], columns=["Unnamed: 0", "Unnamed: 1"])
        self.assertEqual(list(profile(df)[1]), ["promote_header", "drop_total_rows"])


class TrainingTests(unittest.TestCase):
    def setUp(self):
        random = np.random.default_rng(0)
        self.df = table(n=random.normal(50, 10, 100), k=list("ab") * 50,
                        label=["yes"] * 80 + ["no"] * 20, who=[f"c{i // 5}" for i in range(100)],
                        day=pd.date_range("2024-01-01", periods=100))

    def test_splits(self):
        by_time = run(self.df, "time_split", date_column="day")
        self.assertLess(by_time[by_time["split"] == "train"]["day"].max(), by_time[by_time["split"] == "test"]["day"].min())
        by_group = run(self.df, "group_split", group_column="who")
        self.assertEqual(by_group.groupby("who")["split"].nunique().max(), 1)
        folds = run(self.df, "kfold", folds=5, target="label")
        self.assertEqual(folds.groupby(["fold", "label"]).size().unstack()["no"].tolist(), [4] * 5)

    def test_balancing_touches_only_training_rows(self):
        for method in ("undersample", "oversample", "smote", "smote-nc", "adasyn", "tomek", "enn"):
            with self.subTest(method):
                out = run_steps(self.df[["n", "k", "label"]],
                                [("split_data", {"target": "label"}), ("balance_classes", {"target": "label", "method": method})])[0]
                held = out[out["split"] != "train"]["label"].value_counts()
                self.assertEqual((held["yes"], held["no"]), (24, 6))
                if method in ("undersample", "oversample", "smote", "smote-nc"):
                    train = out[out["split"] == "train"]["label"].value_counts()
                    self.assertEqual(train["yes"], train["no"])

    def test_nothing_is_learned_from_test_rows(self):
        df = table(n=[float(i) for i in range(100)])
        df.loc[::7, "n"] = np.nan
        steps = [("impute_mean", {}), ("standardize", {}), ("split_data", {})]
        self.assertEqual([s[0] for s in arrange(steps)], ["split_data", "impute_mean", "standardize"])
        out, report = run_steps(df, steps)
        train = out[out["split"] == "train"].index
        self.assertAlmostEqual(report[1]["learned"]["values"]["n"], df.loc[train, "n"].mean())
        self.assertAlmostEqual(out.loc[train, "n"].mean(), 0)
        self.assertNotAlmostEqual(out["n"].mean(), 0)

    def test_duplicates_are_removed_before_splitting(self):
        order = [s[0] for s in arrange(["split_data", "remove_duplicates", "drop_constant_columns", "min_max"])]
        self.assertEqual(order, ["remove_duplicates", "drop_constant_columns", "split_data", "min_max"])

    def test_what_was_learned_can_be_applied_to_new_data(self):
        steps = ["impute_median", "impute_mode", "cap_iqr", "standardize", "frequency_encode", "isolation_forest",
                 "knn_impute", "forest_impute", "pca"]
        old = self.df[["n", "k"]].copy()
        old.loc[0, "n"] = np.nan
        out, report = run_steps(old, steps)
        saved = json.loads(json.dumps([[r["step"], {}, r["learned"]] for r in report]))  # as in a recipe file
        again = run_steps(old, saved)[0]
        pd.testing.assert_frame_equal(out.reset_index(drop=True), again.reset_index(drop=True))
        one = run_steps(old.iloc[[1]], [s for s in saved if s[0] != "isolation_forest"])[0]
        self.assertFalse(one.isna().any().any())

    def test_a_step_missing_a_setting_says_so(self):
        out, report = run_steps(self.df, ["group_impute"])
        self.assertIn("Group by", report[0]["note"])


class EveryStepTests(unittest.TestCase):
    def test_count(self):
        self.assertGreaterEqual(len(ALGORITHMS), 166)


class ServerTests(unittest.TestCase):
    options = {"base_url": "http://localhost", "headers": {"X-Data-Kitchen": "1"}}

    def post(self, url, **data):
        return self.client.post(url, data=data, **self.options)

    def setUp(self):
        self.client = app.test_client()
        rows = "city,when,n,label\n" + "".join(
            f"{'Pune' if i % 3 else 'Punee'},2024-01-{i % 27 + 1:02d},{i},{'yes' if i % 2 else 'no'}\n" for i in range(60))
        found = self.post("/api/inspect", kind="tables", file=(io.BytesIO(rows.encode()), "data.csv")).get_json()
        self.id = found["id"]

    def cook(self, steps):
        response = self.post("/api/process", id=self.id, steps=json.dumps(steps))
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        return response.get_json()["tables"][0]

    def test_every_format_opens(self):
        self.cook([["fix_dates", {}], ["split_data", {"target": "label"}], ["downcast", {}]])
        readers = {"csv": pd.read_csv, "xlsx": pd.read_excel, "parquet": pd.read_parquet, "json": pd.read_json,
                   "jsonl": lambda f: pd.read_json(f, lines=True)}
        for kind, read in readers.items():
            with self.subTest(kind):
                response = self.post("/api/download", id=self.id, format=kind)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(len(read(io.BytesIO(response.data))), 60)
        response = self.post("/api/download", id=self.id, format="csv", by_split="yes")
        with zipfile.ZipFile(io.BytesIO(response.data)) as archive:
            sizes = {name: len(pd.read_csv(archive.open(name))) for name in archive.namelist()}
        self.assertEqual(sum(sizes.values()), 60)
        self.assertEqual(set(sizes), {f"data-cleaned-{s}.csv" for s in ("train", "validation", "test")})
        sheets = pd.read_excel(io.BytesIO(self.post("/api/download", id=self.id, format="xlsx", by_split="yes").data), sheet_name=None)
        self.assertEqual(len(sheets), 3)

    def test_recipe_round_trip(self):
        steps = [["split_data", {"target": "label"}], ["standardize", {"columns": "n"}], ["label_encode", {"columns": "city"}]]
        first = self.cook(steps)
        saved = json.loads(self.post("/api/recipe", id=self.id).data)
        self.assertEqual([s["name"] for s in saved["steps"]], ["split_data", "standardize", "label_encode"])
        self.assertIn("data.csv", saved["steps"][1]["learned"])
        again = self.cook([[s["name"], s["params"], s.get("learned")] for s in saved["steps"]])
        self.assertEqual(first["cleaned"], again["cleaned"])

    def test_spellings_and_reference_files(self):
        groups = self.post("/api/spellings", id=self.id, column="city").get_json()["groups"]
        self.assertEqual(groups[0]["to"], "Pune")
        added = self.post("/api/reference", id=self.id, file=(io.BytesIO(b"city,country\nPune,IN\n"), "places.csv"))
        self.assertEqual(added.get_json()["references"][0]["name"], "places.csv")
        out = self.cook([["lookup", {"table": "places.csv", "key": "city"}]])
        self.assertIn("country", out["cleaned"]["columns"])

    def test_cleaned_rows_can_be_stored(self):
        out, _ = run_steps(table(n=range(30), c=["a", "b", None] * 10, d=["2024-01-01"] * 30),
                           ["fix_dates", "downcast", "bin_numbers"])
        for record in to_records(out):
            bson.encode(record)


if __name__ == "__main__":
    unittest.main()
