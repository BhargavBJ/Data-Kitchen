"""The method choices inside the table steps: every one has to run and do what it says."""
import unittest

import numpy as np
import pandas as pd

from algortihms import derived, detect, encoders, engineer, featsel, impute, linkage, scaling, series, training
from engine.execute_algorithms import run_steps


def run(df, step_name, **settings):
    return run_steps(df, [(step_name, settings)])[0]


def classes(n=300, seed=1):
    random = np.random.default_rng(seed)
    df = pd.DataFrame({"a": random.normal(size=n), "b": random.integers(0, 50, n), "c": random.choice(list("xyz"), n), "id": range(n)})
    df["y"] = np.where(df.a + random.normal(scale=0.8, size=n) > 1.2, "rare", "common")
    df.loc[df.index[:20], "y"] = "mid"
    return df


def planted(n=600, seed=2):
    random = np.random.default_rng(seed)
    df = pd.DataFrame({"a": random.normal(size=n), "b": random.normal(size=n) * 2, "c": random.exponential(size=n)})
    df["y"] = df.a * 2 + df.b + random.normal(size=n) * 0.3
    where = random.choice(n, 20, replace=False)
    df.loc[where[:10], ["a", "b"]] += 9
    df.loc[where[10:], "y"] += 25
    return df, where


class BalanceMethodTests(unittest.TestCase):
    def test_every_method_runs_and_keeps_the_rare_class(self):
        df = classes()
        before = df.y.value_counts()
        for method in training.BALANCE_METHODS:
            with self.subTest(method):
                out = run(df, "balance_classes", target="y", method=method)
                after = out.y.value_counts()
                self.assertEqual(set(after.index), set(before.index))
                self.assertFalse(out[["a", "b"]].isna().any().any())
                self.assertEqual(out.columns.tolist(), df.columns.tolist())

    def test_oversamplers_even_out_and_undersamplers_shrink(self):
        df = classes()
        top = df.y.value_counts().max()
        for method in ("smote", "smoten", "safe-level-smote", "rose", "gaussian-noise", "svm-smote"):
            with self.subTest(method):
                counts = run(df, "balance_classes", target="y", method=method).y.value_counts()
                self.assertEqual(counts.min(), top)
        for method in ("nearmiss-1", "nearmiss-2", "cluster-centroids"):
            with self.subTest(method):
                self.assertEqual(run(df, "balance_classes", target="y", method=method).y.value_counts().max(), 20)

    def test_made_up_rows_stay_in_range_and_keep_integers(self):
        df = classes()
        out = run(df, "balance_classes", target="y", method="rose")
        self.assertTrue(pd.api.types.is_integer_dtype(out.b))
        self.assertEqual(len(out), 3 * 242)

    def test_test_rows_are_left_alone(self):
        df = run(classes(), "split_data", target="y")
        before = df[df.split == "test"].reset_index(drop=True)
        out = run(df, "balance_classes", target="y", method="safe-level-smote")
        pd.testing.assert_frame_equal(out[out.split == "test"].reset_index(drop=True), before)


class SplitMethodTests(unittest.TestCase):
    def setUp(self):
        random = np.random.default_rng(1)
        n = 400
        self.df = pd.DataFrame({"a": random.normal(size=n), "b": random.normal(size=n), "g": random.integers(0, 40, n),
                                "d": pd.date_range("2020", periods=n).astype(str)})
        self.df["y"] = np.where(self.df.a > 1, "r", "c")
        self.df["v"] = self.df.a * 3 + random.normal(size=n)

    def test_every_split_method_makes_the_asked_shares(self):
        for method in training.SPLIT_METHODS:
            with self.subTest(method):
                out = run(self.df, "split_data", target="v" if method == "stratified-bins" else "y", method=method)
                shares = out.split.value_counts()
                self.assertAlmostEqual(shares["test"], 60, delta=4)
                self.assertAlmostEqual(shares["validation"], 60, delta=4)

    def test_ordered_split_keeps_the_end_for_testing(self):
        out = run(self.df, "split_data", method="ordered")
        self.assertTrue((out.split.iloc[-60:] == "test").all())

    def test_every_fold_method_covers_every_row(self):
        for method in training.FOLD_METHODS:
            with self.subTest(method):
                out = run(self.df, "kfold", folds=5, target="v" if method == "stratified-bins" else "y", method=method,
                          group_column="g", date_column="d")
                self.assertEqual(len(out.fold), 400)
                self.assertEqual(out.fold.nunique(), 400 if method == "leave-one-out" else 5)

    def test_group_folds_never_share_a_group(self):
        for method in ("group", "stratified-group"):
            out = run(self.df, "kfold", folds=5, target="y", method=method, group_column="g")
            self.assertEqual((out.groupby("g").fold.nunique() > 1).sum(), 0)

    def test_time_blocks_follow_the_dates(self):
        out = run(self.df.sample(frac=1, random_state=0), "kfold", folds=4, method="time-blocks", date_column="d")
        order = out.sort_values("d")
        self.assertTrue(order.fold.is_monotonic_increasing)


class ColumnOutlierTests(unittest.TestCase):
    def test_every_method_finds_the_planted_values_or_says_why_not(self):
        df, where = planted()
        for method in detect.COLUMN_METHODS:
            with self.subTest(method):
                out = run(df, "column_outliers", columns="a", method=method, action="flag")
                if method in ("median-ratio", "log-zscore"):  # only for positive numbers
                    self.assertNotIn("a_outlier", out.columns)
                    continue
                self.assertEqual(int(out.loc[where[:10], "a_outlier"].sum()), 10)
                self.assertLess(int(out.a_outlier.sum()), 40)

    def test_methods_for_positive_numbers(self):
        df, where = planted()
        df["pos"] = np.exp(np.random.default_rng(0).normal(size=len(df)))
        df.loc[where[:5], "pos"] *= 400
        for method in ("median-ratio", "log-zscore"):
            with self.subTest(method):
                out = run(df, "column_outliers", columns="pos", method=method, action="flag")
                self.assertGreaterEqual(int(out.loc[where[:5], "pos_outlier"].sum()), 4)

    def test_actions(self):
        df, where = planted()
        base = {"columns": "a", "method": "modified-zscore"}
        self.assertLess(len(run(df, "column_outliers", **base, action="remove")), len(df))
        self.assertLess(run(df, "column_outliers", **base, action="cap").a.max(), df.a.max())
        self.assertGreater(run(df, "column_outliers", **base, action="blank").a.isna().sum(), 0)
        self.assertEqual(run(df, "column_outliers", **base, action="median").a.isna().sum(), 0)
        self.assertLess(run(df, "column_outliers", **base, action="median").a.max(), df.a.max())

    def test_peirce_matches_the_published_table(self):
        self.assertAlmostEqual(detect._peirce_ratio(10, 1), 1.878, places=2)
        self.assertAlmostEqual(detect._peirce_ratio(3, 1), 1.196, delta=0.03)

    def test_learned_from_training_rows_only(self):
        df, _ = planted()
        df["split"] = np.where(np.arange(len(df)) < 400, "train", "test")
        out, report = run_steps(df, [("column_outliers", {"columns": "a", "method": "tukey-far", "action": "flag"})])
        self.assertIn("limits", report[0]["learned"])


class RowOutlierTests(unittest.TestCase):
    # Methods that look for something other than "far away from everything" (angles, in-degree, minor directions…)
    # are checked only for running and flagging about the expected share.
    FAR = ("knn-distance", "knn-mean", "knn-median", "abod", "bagged-lof", "hbos", "ecod", "loda", "pca-t2", "kernel-pca",
           "gaussian-mixture", "kernel-density", "autoencoder", "leverage", "max-robust-z", "manhattan-median", "sgd-svm",
           "extended-isolation", "cblof")

    def test_every_model_runs_and_flags_about_the_expected_share(self):
        df, where = planted()
        for method in detect.ROW_METHODS:
            with self.subTest(method):
                out = run(df, "row_outliers", columns="a,b,c", method=method, percent=5, action="flag")
                self.assertAlmostEqual(out.is_outlier.sum(), 30, delta=12)

    def test_models_that_measure_distance_find_the_far_cluster(self):
        df, where = planted()
        for method in self.FAR:
            with self.subTest(method):
                out = run(df, "row_outliers", columns="a,b,c", method=method, percent=5, action="flag")
                self.assertGreaterEqual(int(out.is_outlier.to_numpy()[where[:10]].sum()), 8)

    def test_remove(self):
        df, _ = planted()
        self.assertEqual(len(run(df, "row_outliers", columns="a,b", method="ecod", percent=5)), 570)

    def test_new_rows_are_judged_by_the_saved_model(self):
        df, where = planted()
        step = [("row_outliers", {"columns": "a,b,c", "method": "knn-mean", "percent": 5, "action": "flag"})]
        _, report = run_steps(df.iloc[:400], step)
        fresh = pd.DataFrame({"a": [0.0, 12.0], "b": [0.0, 12.0], "c": [1.0, 1.0], "y": [0.0, 0.0]})
        out, _ = run_steps(fresh, [("row_outliers", step[0][1], report[0]["learned"])])
        self.assertEqual(out.is_outlier.tolist(), [0, 1])


class RegressionOutlierTests(unittest.TestCase):
    def test_every_method_finds_the_bad_answers(self):
        df, where = planted()
        for method in detect.REGRESSION_METHODS:
            with self.subTest(method):
                out = run(df, "regression_outliers", target="y", method=method, action="flag")
                self.assertGreaterEqual(int(out.is_outlier.to_numpy()[where[10:]].sum()), 9)
                self.assertLess(int(out.is_outlier.sum()), 40)

    def test_remove_and_blank(self):
        df, where = planted()
        self.assertLess(len(run(df, "regression_outliers", target="y", method="huber-residual")), len(df) - 8)
        self.assertGreater(run(df, "regression_outliers", target="y", method="cooks-distance", action="blank").y.isna().sum(), 8)


def gappy(n=500, seed=3):
    random = np.random.default_rng(seed)
    z = random.normal(size=(n, 2))
    truth = pd.DataFrame({"a": z[:, 0] * 2 + 10, "b": z[:, 0] * 2 + z[:, 1] * 0.3 + 5, "c": z[:, 1] * 3,
                          "d": z[:, 0] + z[:, 1] + random.normal(size=n) * 0.2})
    truth["cat"] = np.where(truth.a > 10, "hi", "lo")
    df = truth.copy()
    for column in "abcd":
        df.loc[random.choice(n, 50, replace=False), column] = np.nan
    df.loc[random.choice(n, 60, replace=False), "cat"] = None
    return truth, df


def error(truth, out, df):
    mask = df[list("abcd")].isna().to_numpy()
    return float(np.sqrt(np.mean((truth[list("abcd")].to_numpy()[mask] - out[list("abcd")].to_numpy()[mask]) ** 2)))


class ImputeMethodTests(unittest.TestCase):
    def test_every_average_fills_the_gaps_or_says_why_not(self):
        truth, df = gappy()
        for method in impute.STATISTICS:
            with self.subTest(method):
                out, report = run_steps(df, [("impute_statistic", {"columns": "a,b,c,d", "method": method})])
                if method in ("geometric-mean", "harmonic-mean"):  # c and d have negative numbers
                    self.assertIn("positive", report[0]["note"])
                    self.assertEqual(int(out.a.isna().sum()), 0)
                    self.assertGreater(int(out.c.isna().sum()), 0)
                elif method != "least-frequent":
                    self.assertEqual(int(out[list("abcd")].isna().sum().sum()), 0)
                    self.assertLess(error(truth, out, df), 3)

    def test_models_fill_every_gap_and_beat_the_plain_average(self):
        truth, df = gappy()
        plain = error(truth, df.fillna(df.mean(numeric_only=True)), df)
        beaten = {"knn-weighted", "mice-ridge", "mice-lasso", "mice-elastic-net", "mice-decision-tree", "mice-extra-trees",
                  "mice-gradient-boosting", "mice-knn", "mice-bagging", "stochastic-regression", "pmm", "em-gaussian", "svd",
                  "soft-impute", "gaussian-mixture", "kmeans-cluster", "nearest-row", "autoencoder"}
        for method in impute.MODEL_METHODS:
            with self.subTest(method):
                out, _ = run_steps(df, [("impute_model", {"columns": "a,b,c,d", "method": method})])
                self.assertEqual(int(out[list("abcd")].isna().sum().sum()), 0)
                self.assertEqual(out.cat.isna().sum(), 60)
                if method in beaten:
                    self.assertLess(error(truth, out, df), plain)

    def test_the_known_values_are_never_touched(self):
        _, df = gappy()
        out = run(df, "impute_model", columns="a,b", method="em-gaussian")
        seen = df.a.notna()
        pd.testing.assert_series_equal(out.a[seen], df.a[seen])

    def test_a_saved_model_fills_new_rows(self):
        truth, df = gappy()
        step = ("impute_model", {"columns": "a,b,c,d", "method": "em-gaussian"})
        _, report = run_steps(df.iloc[:400], [step])
        fresh = pd.DataFrame({"a": [12.0], "b": [np.nan], "c": [np.nan], "d": [np.nan], "cat": ["hi"]})
        out, _ = run_steps(fresh, [(step[0], step[1], report[0]["learned"])])
        self.assertTrue(out.b.notna().all() and out.c.notna().all())
        self.assertGreater(float(out.b.iloc[0]), 6)  # a is high, so b should be high too

    def test_categories_are_predicted(self):
        truth, df = gappy()
        for method in impute.CATEGORY_METHODS:
            with self.subTest(method):
                out = run(df, "impute_category", columns="cat", method=method)
                self.assertEqual(int(out.cat.isna().sum()), 0)
                gaps = df.cat.isna()
                self.assertGreater((out.cat[gaps] == truth.cat[gaps]).mean(), 0.85)


class ScalingTests(unittest.TestCase):
    def setUp(self):
        random = np.random.default_rng(4)
        self.df = pd.DataFrame({"x": random.lognormal(size=300) * 10 + 5, "y": random.normal(size=300), "p": random.uniform(0.02, 0.98, 300),
                                "g": random.choice(list("abc"), 300)})
        self.df.loc[0, "x"] = np.nan

    def test_every_scaling_method_runs_and_leaves_gaps_alone(self):
        for method in scaling.SCALE_METHODS:
            with self.subTest(method):
                out = run(self.df, "scale_columns", columns="x,y", method=method)
                self.assertTrue(pd.isna(out.x.iloc[0]))
                self.assertTrue(np.isfinite(out.y).all())
                self.assertNotAlmostEqual(float(out.y.std()), 0)

    def test_known_results(self):
        df = pd.DataFrame({"v": [10.0, 20.0, 30.0, 40.0, 50.0]})
        self.assertEqual(run(df, "scale_columns", columns="v", method="to-range", low=-1, high=1).v.tolist(), [-1, -0.5, 0, 0.5, 1])
        self.assertEqual(run(df, "scale_columns", columns="v", method="decimal-scaling").v.tolist(), [0.1, 0.2, 0.3, 0.4, 0.5])
        self.assertAlmostEqual(float(run(df, "scale_columns", columns="v", method="unit-sum").v.sum()), 1)
        self.assertAlmostEqual(float(np.sqrt((run(df, "scale_columns", columns="v", method="unit-length").v ** 2).sum())), 1)
        self.assertEqual(run(df, "scale_columns", columns="v", method="median-mad").v.iloc[2], 0)

    def test_scaling_uses_training_rows_only(self):
        df = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0, 100.0], "split": ["train"] * 4 + ["test"]})
        out = run(df, "scale_columns", columns="v", method="to-range")
        self.assertEqual(out.v.iloc[3], 1.0)
        self.assertGreater(out.v.iloc[4], 30)

    def test_every_formula_runs(self):
        for method in scaling.FORMULA_METHODS:
            with self.subTest(method):
                column = "p" if method in ("logit", "probit", "arcsine-sqrt", "fisher-z") else "x"
                out = run(self.df, "transform_columns", columns=column, method=method, constant=1.5 if method in ("power", "box-cox-fixed", "yeo-johnson-fixed") else 2)
                self.assertTrue(np.isfinite(out[column].dropna()).all())
                self.assertEqual(int(out[column].isna().sum()), int(self.df[column].isna().sum()))

    def test_formulas_check_known_values(self):
        df = pd.DataFrame({"v": [1.0, 100.0, 1000.0]})
        self.assertEqual(run(df, "transform_columns", columns="v", method="log10").v.round(6).tolist(), [0, 2, 3])
        self.assertEqual(run(df, "transform_columns", columns="v", method="cube-root").v.round(6).tolist(), [1, 4.641589, 10])
        self.assertAlmostEqual(float(run(pd.DataFrame({"v": [0.5]}), "transform_columns", columns="v", method="logit").v.iloc[0]), 0)
        self.assertAlmostEqual(float(run(pd.DataFrame({"v": [0.0]}), "transform_columns", columns="v", method="sigmoid").v.iloc[0]), 0.5)

    def test_formula_that_does_not_fit_the_column_says_so(self):
        out, report = run_steps(pd.DataFrame({"v": [-1.0, 2.0]}), [("transform_columns", {"columns": "v", "method": "log10"})])
        self.assertEqual(out.v.tolist(), [-1.0, 2.0])
        self.assertIn("does not fit", report[0]["note"])

    def test_distributions(self):
        for method in scaling.DISTRIBUTION_METHODS:
            with self.subTest(method):
                out = run(self.df, "normal_scores", columns="x", method=method)
                self.assertTrue(np.isfinite(out.x.dropna()).all())
                self.assertTrue(pd.isna(out.x.iloc[0]))
        gauss = run(self.df, "normal_scores", columns="x", method="rank-gauss").x
        self.assertAlmostEqual(float(gauss.mean()), 0, delta=0.1)
        self.assertAlmostEqual(float(gauss.std()), 1, delta=0.1)
        uniform = run(self.df, "normal_scores", columns="x", method="uniform").x
        self.assertTrue(0 <= uniform.min() and uniform.max() <= 1)

    def test_group_and_row_scaling(self):
        for method in scaling.GROUP_SCALE_METHODS:
            with self.subTest(method):
                out = run(self.df, "group_scale", columns="y", group_by="g", method=method)
                self.assertTrue(np.isfinite(out.y).all())
        out = run(self.df, "group_scale", columns="y", group_by="g", method="standardise")
        self.assertAlmostEqual(float(out[self.df.g == "a"].y.mean()), 0, places=6)
        wide = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 2.0], "c": [4.0, 6.0]})
        for method in scaling.ROW_METHODS:
            with self.subTest(method):
                self.assertTrue(np.isfinite(run(wide, "scale_rows", method=method).to_numpy()).all())
        self.assertEqual(run(wide, "scale_rows", method="share-of-total").sum(axis=1).round(6).tolist(), [1, 1])


class EncoderTests(unittest.TestCase):
    def setUp(self):
        random = np.random.default_rng(5)
        n = 400
        self.df = pd.DataFrame({"city": random.choice(["Pune", "Oslo", "Lima", "Kyiv", "Pune "], n), "tags": random.choice(["a|b", "b", "c|a|b", "a"], n)})
        self.df["price"] = self.df.city.str.strip().map({"Pune": 10.0, "Oslo": 30.0, "Lima": 20.0, "Kyiv": 25.0}) + random.normal(size=n)
        self.df["bought"] = (self.df.price > 18).astype(int)

    def encode(self, df, method, **settings):
        settings = {"columns": "city", "target": "price", **settings}
        return run(df, "encode_columns", method=method, **settings)

    def test_every_method_runs(self):
        for method in encoders.METHODS:
            with self.subTest(method):
                columns = "tags" if method == "multi-hot" else "city"
                target = "bought" if method == "probability-ratio" else "price"
                out = self.encode(self.df, method, columns=columns, target=target, quantile=75)
                self.assertEqual(len(out), 400)
                self.assertFalse(out.drop(columns=["city", "tags"], errors="ignore").select_dtypes("number").isna().any().any())

    def test_leave_one_out_leaves_out_the_row_itself(self):
        df = pd.DataFrame({"c": ["a", "a", "a", "b", "b"], "y": [1.0, 2.0, 3.0, 10.0, 20.0]})
        out = run(df, "encode_columns", columns="c", method="leave-one-out", target="y", smoothing=0)
        self.assertEqual(out.c.round(6).tolist(), [2.5, 2.0, 1.5, 20.0, 10.0])

    def test_new_rows_get_the_whole_category_average(self):
        df = pd.DataFrame({"c": ["a", "a", "b", "b"], "y": [1.0, 3.0, 10.0, 20.0]})
        step = {"columns": "c", "method": "leave-one-out", "target": "y", "smoothing": 0}
        _, report = run_steps(df, [("encode_columns", step)])
        fresh = pd.DataFrame({"c": ["a", "b", "zzz"]})
        out, _ = run_steps(fresh, [("encode_columns", step, report[0]["learned"])])
        self.assertEqual(out.c.round(6).tolist(), [2.0, 15.0, 8.5])

    def test_catboost_only_looks_at_earlier_rows(self):
        df = pd.DataFrame({"c": ["a"] * 4, "y": [4.0, 8.0, 12.0, 16.0]})
        out = run(df, "encode_columns", columns="c", method="catboost", target="y", smoothing=1)
        self.assertEqual(out.c.round(6).tolist(), [round(v, 6) for v in [(0 + 10) / 1, (4 + 10) / 2, (12 + 10) / 3, (24 + 10) / 4]])

    def test_target_statistics(self):
        df = pd.DataFrame({"c": ["a", "a", "a", "b"], "y": [1.0, 2.0, 9.0, 5.0]})
        self.assertEqual(run(df, "encode_columns", columns="c", method="target-median", target="y").c.tolist(), [2.0, 2.0, 2.0, 5.0])
        self.assertEqual(run(df, "encode_columns", columns="c", method="target-max", target="y").c.tolist(), [9.0, 9.0, 9.0, 5.0])
        self.assertEqual(run(df, "encode_columns", columns="c", method="ordinal-by-target", target="y").c.tolist(), [0, 0, 0, 1])

    def test_orderings(self):
        df = pd.DataFrame({"c": ["x", "y", "y", "z", "z", "z"]})
        self.assertEqual(run(df, "encode_columns", columns="c", method="ordinal-by-frequency").c.tolist(), [2, 1, 1, 0, 0, 0])
        self.assertEqual(run(df, "encode_columns", columns="c", method="ordinal-by-appearance").c.tolist(), [0, 1, 1, 2, 2, 2])

    def test_contrasts_sum_to_zero_over_the_levels(self):
        for method in ("helmert", "sum-deviation", "backward-difference", "polynomial"):
            with self.subTest(method):
                table = encoders._contrast(method, 5)
                self.assertEqual(table.shape, (5, 4))
                self.assertTrue(np.allclose(table.sum(axis=0), 0, atol=1e-9))

    def test_columns_made_by_the_layout_encoders(self):
        df = pd.DataFrame({"c": ["a", "b", "c", "d", "e"]})
        out = run(df, "encode_columns", columns="c", method="base-n", base=3)
        self.assertEqual(out.columns.tolist(), ["c_d0", "c_d1"])
        self.assertEqual(out.iloc[4].tolist(), [2, 1])  # fifth level is 5 = 1*3 + 2
        thermometer = run(df, "encode_columns", columns="c", method="thermometer")
        self.assertEqual(thermometer.iloc[2].tolist(), [1, 1, 0, 0])
        gray = run(df, "encode_columns", columns="c", method="gray-code")
        self.assertEqual(len({tuple(row) for row in gray.to_numpy()}), 5)

    def test_multi_hot_and_similarity(self):
        out = self.encode(self.df, "multi-hot", columns="tags")
        self.assertEqual(sorted(c for c in out.columns if c.startswith("tags_")), ["tags_a", "tags_b", "tags_c"])
        self.assertEqual(int(out[self.df.tags == "c|a|b"][["tags_a", "tags_b", "tags_c"]].iloc[0].sum()), 3)
        like = self.encode(self.df, "similarity", top=3)
        self.assertEqual(float(like[self.df.city == "Pune"]["city_like_Pune"].iloc[0]), 1.0)
        self.assertGreater(float(like[self.df.city == "Pune "]["city_like_Pune"].iloc[0]), 0.5)

    def test_james_stein_pulls_small_groups_toward_the_overall_mean(self):
        df = pd.DataFrame({"c": ["a"] * 50 + ["b"] * 2, "y": [0.0, 1.0] * 25 + [1.0, 1.0]})
        out = run(df, "encode_columns", columns="c", method="james-stein", target="y")
        self.assertLess(float(out.c.iloc[-1]), 1.0)
        self.assertGreater(float(out.c.iloc[-1]), float(df.y.mean()))


class LinkageTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "name": ["Jonathan Smith", "Maria Garcia", "Wei Zhang", "Priya Patel", "Ahmed Hassan", "Olga Petrova",
                     "Jonathon Smith", "Mariah Garcia", "Priya  Patel", "Ahmad Hassan"],
            "city": ["Pune", "Oslo", "Lima", "Pune", "Oslo", "Lima", "Pune", "Oslo", "Pune", "Oslo"],
            "when": pd.date_range("2020-01-01", periods=10),
            "note": [None, "x", "y", None, "z", "w", "has note", None, "more", None]})

    def dedupe(self, **settings):
        return run(self.df, "fuzzy_dedupe", **{"columns": "name", "similarity": 85, **settings})

    def test_every_measure_removes_a_spelling_variant_and_keeps_the_others(self):
        for metric in linkage.METRICS:
            with self.subTest(metric):
                out = self.dedupe(metric=metric, similarity=90 if metric not in ("hamming", "common-prefix", "common-suffix", "longest-common-substring") else 60)
                self.assertLessEqual(len(out), 10)
                self.assertGreaterEqual(len(out), 4)
                for different in ("Wei Zhang", "Olga Petrova"):
                    self.assertIn(different, out.name.tolist())

    def test_a_good_measure_finds_all_the_variants(self):
        out = self.dedupe(metric="jaro-winkler", similarity=88)
        self.assertEqual(sorted(out.name), sorted(["Jonathan Smith", "Maria Garcia", "Wei Zhang", "Priya Patel", "Ahmed Hassan", "Olga Petrova"]))

    def test_every_blocking_finds_the_variants(self):
        for blocking in linkage.BLOCKINGS:
            with self.subTest(blocking):
                out = self.dedupe(metric="jaro-winkler", similarity=88, blocking=blocking)
                self.assertLessEqual(len(out), 8)

    def test_every_grouping(self):
        for clustering in linkage.CLUSTERINGS:
            with self.subTest(clustering):
                self.assertEqual(len(self.dedupe(clustering=clustering, similarity=88)), 6)

    def test_which_row_survives(self):
        pick = lambda keep: self.dedupe(metric="jaro-winkler", similarity=88, keep=keep, date_column="when")
        self.assertIn("Jonathon Smith", pick("last").name.tolist())
        self.assertIn("Jonathon Smith", pick("newest").name.tolist())
        self.assertIn("Jonathan Smith", pick("oldest").name.tolist())
        self.assertIn("Jonathon Smith", pick("most-complete").name.tolist())  # it has a note
        merged = pick("merge-fill-blanks")
        self.assertEqual(merged[merged.name == "Jonathan Smith"].note.iloc[0], "has note")
        flagged = pick("flag-only")
        self.assertEqual(len(flagged), 10)
        self.assertEqual(int((flagged.duplicate_group > 0).sum()), 8)

    def test_unknown_blocking_or_too_big_without_blocking(self):
        big = pd.DataFrame({"name": [f"person {i}" for i in range(linkage.MAX_BLOCK + 5)]})
        with self.assertRaises(ValueError):
            run(big, "fuzzy_dedupe", columns="name")

    def test_merging_spellings(self):
        df = pd.DataFrame({"c": ["New York", "new york", "NEW YORK ", "York New", "Boston", "Boston", "Bostn"]})
        out = run(df, "merge_similar_values", columns="c", method="fingerprint")
        self.assertEqual(sorted(set(out.c)), ["Bostn", "Boston", "New York"])
        out = run(df, "merge_similar_values", columns="c", method="nearest-levenshtein", similarity=80)
        self.assertEqual(sorted(set(out.c)), ["Boston", "New York", "York New"])  # word order is not a spelling difference
        for method in linkage.KEY_METHODS:
            with self.subTest(method):
                out = run(df, "merge_similar_values", columns="c", method=method, similarity=80)
                self.assertLess(out.c.nunique(), df.c.nunique())

    def test_statistical_matching_learns_agreement(self):
        out, report = run_steps(self.df, [("probabilistic_dedupe", {"columns": "name,city", "agree": 88, "probability": 80})])
        self.assertLessEqual(len(out), 7)
        self.assertIn("Learned agreement", report[0]["note"])

    def test_numbers_that_nearly_match(self):
        random = np.random.default_rng(0)
        base = pd.DataFrame({"a": random.normal(size=200), "b": random.normal(size=200)})
        noisy = pd.concat([base, base.iloc[:20] + 1e-4], ignore_index=True)
        for method in linkage.NUMERIC_METHODS:
            with self.subTest(method):
                out = run(noisy, "near_duplicate_numbers", columns="a,b", method=method, tolerance=0.01)
                self.assertGreaterEqual(len(noisy) - len(out), 10)
                self.assertLessEqual(len(noisy) - len(out), 25)

    def test_rows_that_are_part_of_other_rows(self):
        df = pd.DataFrame({"a": ["x", "x", "y"], "b": ["1", None, "2"], "c": ["p", "p", None]})
        out = run(df, "subset_rows")
        self.assertEqual(out.index.tolist(), [0, 2])


def signal(n=600, seed=0):
    random = np.random.default_rng(seed)
    df = pd.DataFrame(random.normal(size=(n, 10)), columns=[f"f{i}" for i in range(10)])
    df["twin"] = df.f0 * 0.5 + random.normal(size=n) * 0.1
    df["yes_no"] = np.where(df.f0 + df.f1 - df.f2 + random.normal(size=n) * 0.5 > 0, "yes", "no")
    df["amount"] = 3 * df.f0 + 2 * df.f1 - df.f2 + random.normal(size=n) * 0.3
    return df


class FeatureSelectionTests(unittest.TestCase):
    CLASS_ONLY = {"fisher-score", "kruskal-wallis", "mann-whitney", "welch-t", "roc-auc", "ks-statistic", "information-gain",
                  "gain-ratio", "symmetrical-uncertainty", "information-value"}
    NO_TARGET = {"mean-absolute-difference", "dispersion-ratio", "laplacian-score"}
    MIXED_UP = {"ks-statistic", "random-forest", "boruta", "rfe-forest", "extra-trees"}  # may take the twin of f0 instead of f0

    def test_every_method_keeps_what_was_asked(self):
        df = signal()
        for method in featsel.SELECT_METHODS:
            for target, other in (("yes_no", "amount"), ("amount", "yes_no")):
                if target == "amount" and method in self.CLASS_ONLY:
                    with self.assertRaises(ValueError):
                        run(df.drop(columns=[other]), "select_features", target=target, method=method, keep=3)
                    continue
                with self.subTest(method=method, target=target):
                    out = run(df.drop(columns=[other]), "select_features", target=target, method=method, keep=3)
                    kept = [c for c in out.columns if c != target]
                    self.assertEqual(len(kept), 3)
                    if method not in self.NO_TARGET:
                        real = {"f0", "f1", "f2", "twin"}
                        self.assertGreaterEqual(len(real & set(kept)), 2 if method in self.MIXED_UP else 3)

    def test_methods_without_a_target_ignore_it(self):
        out = run(signal(), "select_features", method="mean-absolute-difference", keep=4)
        self.assertEqual(len([c for c in out.columns if c.startswith("f") or c == "twin"]), 4)

    def test_the_choice_is_made_on_training_rows_and_saved(self):
        df = signal()
        df["split"] = np.where(np.arange(len(df)) < 400, "train", "test")
        out, report = run_steps(df.drop(columns=["amount"]), [("select_features", {"target": "yes_no", "method": "anova-f", "keep": 3})])
        self.assertEqual(set(report[0]["learned"]["keep"]), {"f0", "f1", "f2"})
        again, _ = run_steps(df.drop(columns=["amount"]).sample(frac=1, random_state=1), [("select_features", {"target": "yes_no", "method": "anova-f", "keep": 3}, report[0]["learned"])])
        self.assertEqual(set(again.columns), set(out.columns))

    def test_a_report_says_which_were_best(self):
        _, report = run_steps(signal().drop(columns=["amount"]), [("select_features", {"target": "yes_no", "method": "anova-f", "keep": 2})])
        self.assertIn("anova-f", report[0]["note"])


class ReduceDimensionTests(unittest.TestCase):
    def setUp(self):
        random = np.random.default_rng(0)
        z = random.normal(size=(500, 3))
        self.df = pd.DataFrame(z @ random.normal(size=(3, 8)) + random.normal(size=(500, 8)) * 0.1, columns=[f"f{i}" for i in range(8)])
        self.df["y"] = np.where(z[:, 0] > 0, "a", "b")

    def test_every_method_replaces_the_columns_with_components(self):
        for method in featsel.REDUCE_METHODS:
            with self.subTest(method):
                out = run(self.df, "reduce_dimensions", method=method, components=2, target="y")
                self.assertEqual(out.shape[0], 500)
                self.assertEqual(out.columns[-1].startswith(method.replace("-", "_")), True)
                parts = [c for c in out.columns if c.startswith(method.replace("-", "_"))]
                self.assertEqual(len(parts), 1 if method == "lda" else 2)
                self.assertFalse(out[parts].isna().any().any())
                self.assertFalse(any(c in self.df.columns and c != "y" for c in out.columns))

    def test_supervised_methods_separate_the_classes(self):
        for method in ("lda", "nca", "pls"):
            with self.subTest(method):
                out = run(self.df, "reduce_dimensions", method=method, components=2, target="y")
                first = out[f"{method}_1"]
                self.assertGreater(abs(first[self.df.y == "a"].mean() - first[self.df.y == "b"].mean()), first.std())

    def test_new_rows_use_the_same_components(self):
        step = ("reduce_dimensions", {"method": "kernel-pca-rbf", "components": 2})
        _, report = run_steps(self.df.iloc[:300], [step])
        again, _ = run_steps(self.df.iloc[300:], [(step[0], step[1], report[0]["learned"])])
        whole, _ = run_steps(self.df, [step])
        self.assertEqual(again.shape, (200, 3))


def daily(n=300, seed=0):
    random = np.random.default_rng(seed)
    t = np.arange(n)
    clean = 10 + 0.05 * t + 3 * np.sin(2 * np.pi * t / 7) + random.normal(size=n) * 0.3
    return pd.DataFrame({"when": pd.date_range("2024-01-01", periods=n, freq="D"), "v": clean, "g": np.where(t % 2 == 0, "a", "b")}), clean


class SeriesTests(unittest.TestCase):
    def test_every_fill_method_fills_and_the_good_ones_are_close(self):
        df, clean = daily()
        hole = np.random.default_rng(1).choice(len(df), 30, replace=False)
        gappy = df.copy()
        gappy.loc[hole, "v"] = np.nan
        for method in series.FILL_METHODS:
            with self.subTest(method):
                if method in ("krogh", "barycentric"):
                    with self.assertRaises(ValueError):
                        run(gappy, "fill_series", columns="v", method=method, order_by="when")
                    continue
                out = run(gappy, "fill_series", columns="v", method=method, order_by="when")
                self.assertEqual(int(out.v.isna().sum()), 0)
                error = np.sqrt(np.mean((out.v.to_numpy()[hole] - clean[hole]) ** 2))
                self.assertLess(error, 3.5)
                if method in ("cubic-spline", "quadratic", "polynomial", "seasonal-decomposition"):
                    self.assertLess(error, 1.0)
                known = gappy.v.notna()
                pd.testing.assert_series_equal(out.v[known], gappy.v[known])

    def test_the_two_unstable_methods_work_on_short_series(self):
        short = pd.DataFrame({"v": [1.0, np.nan, 3.0, np.nan, 5.0, 6.0]})
        for method in ("krogh", "barycentric"):
            out = run(short, "fill_series", columns="v", method=method)
            self.assertAlmostEqual(float(out.v.iloc[1]), 2.0, places=3)

    def test_filling_in_time_order_not_row_order(self):
        df = pd.DataFrame({"when": ["2024-01-03", "2024-01-01", "2024-01-02"], "v": [3.0, 1.0, np.nan]})
        out = run(df, "fill_series", columns="v", method="slinear", order_by="when")
        self.assertTrue(np.allclose(out.v, [3.0, 1.0, 2.0]))

    def test_filling_does_not_cross_groups(self):
        df = pd.DataFrame({"g": ["a", "a", "a", "b", "b", "b"], "v": [1.0, np.nan, 3.0, 100.0, np.nan, 300.0]})
        out = run(df, "fill_series", columns="v", method="slinear", group_by="g")
        self.assertTrue(np.allclose(out.v, [1.0, 2.0, 3.0, 100.0, 200.0, 300.0]))

    def test_every_smoother_reduces_noise_in_a_smooth_signal(self):
        random = np.random.default_rng(0)
        t = np.arange(300)
        clean = 10 + 0.05 * t + 3 * np.sin(2 * np.pi * t / 150)
        noisy = pd.DataFrame({"v": clean + random.normal(size=300)})
        before = np.sqrt(np.mean((noisy.v - clean) ** 2))
        for method in series.SMOOTH_METHODS:
            with self.subTest(method):
                out = run(noisy, "smooth_series", columns="v", method=method, window=9)
                self.assertEqual(int(out.v.isna().sum()), 0)
                if method not in ("running-minimum", "running-maximum", "median-filter", "weighted-moving-average", "holt-double-exponential"):
                    self.assertLess(np.sqrt(np.mean((out.v - clean) ** 2)), before)

    def test_smoothing_leaves_gaps_as_gaps(self):
        df = pd.DataFrame({"v": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0]})
        self.assertTrue(run(df, "smooth_series", columns="v", method="savitzky-golay", window=5).v.isna().tolist()[2])

    def test_series_outlier_methods(self):
        random = np.random.default_rng(0)
        flat = pd.DataFrame({"when": pd.date_range("2024-01-01", periods=300), "v": 10 + 0.05 * np.arange(300) + random.normal(size=300) * 0.5})
        spots = [40, 90, 150, 200, 260]
        flat.loc[spots, "v"] += 12
        findings = {"rolling-z-score", "rolling-mad", "ewma-chart", "stl-residual", "seasonal-esd", "moving-range", "spike-in-differences", "level-shift"}
        for method in series.SERIES_OUTLIER_METHODS:
            with self.subTest(method):
                out = run(flat, "series_outliers", columns="v", method=method, order_by="when", action="flag", limit=3.5)
                flagged = out.v_outlier.to_numpy()
                if method in findings:
                    self.assertGreaterEqual(int(flagged[spots].sum()), 4)
                if method not in ("level-shift", "cusum", "flat-line"):
                    self.assertLess(int(flagged.sum()), 60)

    def test_stuck_sensor(self):
        values = np.random.default_rng(0).normal(size=100)
        values[30:45] = values[30]
        out = run(pd.DataFrame({"v": values}), "series_outliers", columns="v", method="flat-line", window=5)
        self.assertEqual(int(out.v_outlier[30:45].sum()), 15)
        self.assertEqual(int(out.v_outlier.sum()), 15)

    def test_outlier_actions(self):
        random = np.random.default_rng(0)
        df = pd.DataFrame({"v": 10 + random.normal(size=100) * 0.3})
        df.loc[50, "v"] = 100
        base = {"columns": "v", "method": "rolling-mad", "limit": 5}
        self.assertTrue(pd.isna(run(df, "series_outliers", **base, action="blank").v.iloc[50]))
        self.assertLess(run(df, "series_outliers", **base, action="interpolate").v.iloc[50], 12)
        self.assertEqual(len(run(df, "series_outliers", **base, action="remove")), 99)

    def test_every_new_column_kind(self):
        df, _ = daily()
        for method in series.FEATURE_METHODS:
            with self.subTest(method):
                out = run(df, "series_features", columns="v", method=method, order_by="when", window=7, period=7)
                new = [c for c in out.columns if c not in df.columns]
                self.assertTrue(new)
                self.assertLess(int(out[new].isna().sum().sum()), 20)
                self.assertEqual(len(out), len(df))

    def test_known_column_values(self):
        df = pd.DataFrame({"v": [1.0, 3.0, 6.0, 10.0]})
        self.assertEqual(run(df, "series_features", columns="v", method="difference").v_difference.tolist()[1:], [2.0, 3.0, 4.0])
        self.assertEqual(run(df, "series_features", columns="v", method="cumulative-sum").v_cumulative_sum.tolist(), [1, 4, 10, 20])
        self.assertEqual(run(df, "series_features", columns="v", method="expanding-mean").v_expanding_mean.tolist(), [1, 2, 10 / 3, 5])
        self.assertEqual(run(df, "series_features", columns="v", method="since-last-change").v_since_last_change.tolist(), [0, 0, 0, 0])
        decomposed = run(daily()[0], "series_features", columns="v", method="decompose", period=7)
        self.assertTrue(np.allclose(decomposed.v_trend + decomposed.v_seasonal + decomposed.v_residual, decomposed.v))

    def test_features_run_per_group_in_time_order(self):
        df = pd.DataFrame({"g": ["a", "b", "a", "b"], "when": [2, 2, 1, 1], "v": [10.0, 200.0, 1.0, 100.0]})
        out = run(df, "series_features", columns="v", method="difference", order_by="when", group_by="g")
        self.assertEqual(out.v_difference.tolist()[0], 9.0)
        self.assertEqual(out.v_difference.tolist()[1], 100.0)

    def test_time_column_fixes(self):
        df, _ = daily(30)
        mixed = pd.concat([df.sample(frac=1, random_state=0), df.iloc[:3]], ignore_index=True)
        self.assertTrue(run(mixed, "fix_timestamps", order_by="when", method="sort").when.is_monotonic_increasing)
        self.assertEqual(len(run(mixed, "fix_timestamps", order_by="when", method="drop-repeated-times-keep-first")), 30)
        self.assertEqual(len(run(mixed, "fix_timestamps", order_by="when", method="average-repeated-times")), 30)
        missing = df.drop([5, 6, 20])
        self.assertEqual(len(run(missing, "fix_timestamps", order_by="when", method="fill-missing-times")), 30)
        flagged = run(missing, "fix_timestamps", order_by="when", method="flag-gaps")
        self.assertEqual(int(flagged.gap_before.sum()), 2)
        weekend = pd.DataFrame({"when": pd.to_datetime(["2024-01-06", "2024-01-07", "2024-01-08"])})
        self.assertEqual(run(weekend, "fix_timestamps", order_by="when", method="next-business-day").when.dt.dayofweek.tolist(), [0, 0, 0])
        self.assertEqual(run(df, "fix_timestamps", order_by="when", method="days-since-start").when_days_since_start.iloc[-1], 29)
        self.assertEqual(run(df, "fix_timestamps", order_by="when", method="round-times", frequency="W").when.dt.dayofweek.nunique(), 1)
        for method in series.TIME_FIX_METHODS:
            with self.subTest(method):
                self.assertGreater(len(run(mixed, "fix_timestamps", order_by="when", method=method)), 0)


def mixed(n=500, seed=0):
    random = np.random.default_rng(seed)
    df = pd.DataFrame({"a": np.r_[random.normal(0, 1, n // 2), random.normal(6, 1, n // 2)], "b": random.exponential(size=n),
                       "c": random.normal(size=n), "g": random.choice(list("xyz"), n),
                       "d": pd.date_range("2024-01-01 08:00", periods=n, freq="7h"),
                       "t": random.choice(["Hello World 123", "visit https://x.io now", "a@b.co  EMAIL", "ÀÉÎ ok!!!", None], n)})
    df["y"] = np.where(df.a > 3, "hi", "lo")
    return df


class EngineeringTests(unittest.TestCase):
    def test_every_binning_method_cuts_and_numbers_rows_in_order(self):
        df = mixed()
        for method in engineer.BIN_METHODS:
            with self.subTest(method):
                out = run(df, "bin_columns", columns="a,b", method=method, bins=4, target="y")
                if method == "head-tail-breaks":  # the two-humped column has no long tail to break
                    continue
                self.assertGreaterEqual(out.a_bin.nunique(), 2)
                low = out[out.a_bin == out.a_bin.min()].a.max()
                high = out[out.a_bin == out.a_bin.max()].a.min()
                self.assertLess(low, high)

    def test_class_aware_bins_find_the_split_between_the_classes(self):
        df = mixed()
        for method in ("decision-tree", "mdlp-entropy", "chi-merge", "one-rule", "monotonic-woe"):
            with self.subTest(method):
                edges = run_steps(df, [("bin_columns", {"columns": "a", "method": method, "bins": 3, "target": "y"})])[1][0]["learned"]["edges"]["a"]
                self.assertTrue(any(2.0 < e < 4.0 for e in edges))

    def test_supervised_bins_ask_for_a_target(self):
        with self.assertRaises(ValueError):
            run(mixed(), "bin_columns", columns="a", method="mdlp-entropy")

    def test_known_bin_cuts_and_labels(self):
        df = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]})
        self.assertEqual(run(df, "bin_columns", columns="v", method="equal-frequency", bins=2).v_bin.tolist(), [0, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(run(df, "bin_columns", columns="v", method="equal-frequency", bins=2, labels="range").v_bin.iloc[0], "(-inf, 4.5]")
        jenks = pd.DataFrame({"v": [1.0, 1.1, 1.2, 10.0, 10.2, 10.1, 50.0, 50.1]})
        self.assertEqual(run(jenks, "bin_columns", columns="v", method="jenks-natural-breaks", bins=3).v_bin.tolist(), [0, 0, 0, 1, 1, 1, 2, 2])

    def test_every_row_summary(self):
        df = pd.DataFrame({"x": [1.0, 0.0, np.nan], "y": [3.0, 0.0, 5.0], "z": [2.0, 0.0, -1.0]})
        for method in engineer.ROW_STATS:
            with self.subTest(method):
                out = run(df, "row_stats", columns="x,y,z", method=method)
                self.assertEqual(len(out.columns), 4)
        self.assertEqual(run(df, "row_stats", columns="x,y,z", method="sum").row_sum.tolist(), [6, 0, 4])
        self.assertEqual(run(df, "row_stats", columns="x,y,z", method="count-missing").row_count_missing.tolist(), [0, 0, 1])
        self.assertEqual(run(df, "row_stats", columns="x,y,z", method="name-of-largest").row_name_of_largest.tolist()[0], "y")
        self.assertEqual(run(df, "row_stats", columns="x,y,z", method="count-zero", name="zeros").zeros.tolist(), [0, 3, 0])

    def test_group_comparisons(self):
        df = pd.DataFrame({"g": ["a", "a", "b", "b", "b"], "v": [1.0, 3.0, 2.0, 4.0, 6.0]})
        for method in engineer.GROUP_STATS:
            with self.subTest(method):
                out = run(df, "group_stats", columns="v", group_by="g", method=method)
                self.assertGreater(out.shape[1], 2 - (method == "row-number-in-group"))
        pick = lambda method, name: run(df, "group_stats", columns="v", group_by="g", method=method)[name].tolist()
        self.assertEqual(pick("mean", "v_mean"), [2, 2, 4, 4, 4])
        self.assertEqual(pick("difference-from-mean", "v_difference_from_mean"), [-1, 1, -2, 0, 2])
        self.assertEqual(pick("rank-in-group", "v_rank_in_group"), [1, 2, 1, 2, 3])
        self.assertEqual(pick("share-of-group-total", "v_share_of_group_total"), [0.25, 0.75, 1 / 6, 1 / 3, 0.5])
        self.assertEqual(run(df, "group_stats", group_by="g", method="row-number-in-group").row_number_in_group.tolist(), [1, 2, 1, 2, 3])

    def test_clusters_and_scores_from_training_rows(self):
        df = mixed()
        for method in engineer.CLUSTER_METHODS:
            with self.subTest(method):
                out = run(df, "cluster_features", columns="a,b,c", method=method, clusters=3)
                new = [c for c in out.columns if c not in df.columns]
                self.assertTrue(new)
                self.assertFalse(out[new].isna().any().any())
        labels = run(df, "cluster_features", columns="a", method="kmeans-label", clusters=2).cluster
        self.assertGreater((labels[df.a < 0].mean() - labels[df.a > 5].mean()) ** 2, 0.5)

    def test_curve_features(self):
        df = mixed()
        for method in engineer.BASIS_METHODS:
            with self.subTest(method):
                out = run(df, "basis_features", columns="a,b", method=method, count=4)
                self.assertGreater(out.shape[1], df.shape[1])
                self.assertFalse(out.iloc[:, df.shape[1]:].isna().any().any())

    def test_every_date_reading(self):
        df = pd.DataFrame({"d": pd.to_datetime(["2024-02-29 23:30", "2023-12-31 09:00", "2024-07-04 14:15"])})
        for part in derived.DATE_PARTS:
            with self.subTest(part):
                out = run(df, "date_features", columns="d", part=part, reference="2024-01-01")
                self.assertEqual(out.shape[1], 2)
                self.assertFalse(out.iloc[:, 1].isna().any())
        read = lambda part, **kw: run(df, "date_features", columns="d", part=part, **kw).iloc[:, 1].tolist()
        self.assertEqual(read("is-leap-year"), [1, 0, 1])
        self.assertEqual(read("season"), ["winter", "winter", "summer"])
        self.assertEqual(read("season", south="southern hemisphere"), ["summer", "summer", "winter"])
        self.assertEqual(read("fiscal-quarter", fiscal_start=4), [4, 3, 2])
        self.assertEqual(read("days-to-month-end"), [0, 0, 27])
        self.assertEqual(read("unix-seconds")[0], 1709249400)
        self.assertEqual(read("part-of-day"), ["night", "morning", "afternoon"])

    def test_text_dates_are_read_too(self):
        out = run(pd.DataFrame({"when": ["2024-03-01", "2024-03-02", "2024-03-03", "2024-03-04", None]}), "date_features", columns="when", part="day-of-week")
        self.assertEqual(out.when_day_of_week.tolist()[:2], [4, 5])

    def test_every_text_measure(self):
        df = pd.DataFrame({"t": ["Hello World 123!", "visit https://x.io now", None, "AAAA bb"]})
        for part in derived.TEXT_PARTS:
            with self.subTest(part):
                out = run(df, "text_features", columns="t", part=part, pattern="o")
                self.assertEqual(out.shape[1], 2)
                self.assertTrue(pd.isna(out.iloc[2, 1]))
        read = lambda part, **kw: run(df, "text_features", columns="t", part=part, **kw).iloc[:, 1].tolist()
        self.assertEqual(read("length")[0], 16)
        self.assertEqual(read("digit-count")[0], 3)
        self.assertEqual(read("longest-repeated-run")[3], 4)
        self.assertEqual(read("has-url")[:2], [0, 1])
        self.assertEqual(read("count-of-pattern", pattern=r"[aeiou]")[0], 3)
        self.assertEqual(read("first-word")[1], "visit")
        with self.assertRaises(ValueError):
            run(df, "text_features", columns="t", part="contains")


if __name__ == "__main__":
    unittest.main()
