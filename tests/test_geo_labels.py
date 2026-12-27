"""Places and labels: known coordinates give known codes, and planted wrong labels are found."""
import unittest

import numpy as np
import pandas as pd

from algortihms import geo, labels
from engine.execute_algorithms import run_steps


PLACES = pd.DataFrame({"lat": [47.365590, 40.7128, 51.5074, -33.8688], "lon": [8.524997, -74.0060, -0.1278, 151.2093]})


def added(df, method, **kw):
    out = geo.geo_features(df, "lat", "lon", method, **kw)
    return out[[c for c in out.columns if c not in df.columns]]


class GeoCodeTests(unittest.TestCase):
    def test_codes_match_published_values(self):
        self.assertEqual(added(PLACES, "plus code").iloc[0, 0], "8FVC9G8F+6X")
        self.assertEqual(added(PLACES, "geohash", size=5).iloc[:, 0].tolist()[:3], ["u0qj3", "dr5re", "gcpvj"])
        self.assertEqual(added(pd.DataFrame({"lat": [42.6], "lon": [-5.6]}), "geohash", size=5).iloc[0, 0], "ezs42")
        self.assertEqual(added(pd.DataFrame({"lat": [0.0], "lon": [0.0]}), "maidenhead locator").iloc[0, 0], "JJ00aa")
        self.assertEqual(added(pd.DataFrame({"lat": [0.0], "lon": [0.0]}), "plus code").iloc[0, 0], "6FG22222+22")

    def test_utm(self):
        self.assertEqual(added(PLACES, "UTM zone").iloc[:, 0].tolist(), ["32T", "18T", "30U", "56H"])
        east, north = added(PLACES, "UTM easting (metres)").iloc[1, 0], added(PLACES, "UTM northing (metres)").iloc[1, 0]
        self.assertAlmostEqual(east, 583959, delta=5)
        self.assertAlmostEqual(north, 4507351, delta=5)
        self.assertGreater(added(PLACES, "UTM northing (metres)").iloc[3, 0], 6_000_000)  # south: false northing added

    def test_projections_and_shapes(self):
        self.assertAlmostEqual(added(PLACES, "web mercator x (metres)").iloc[1, 0], -8238310, delta=100)
        self.assertAlmostEqual(added(PLACES, "web mercator y (metres)").iloc[1, 0], 4970300, delta=300)
        sphere = added(PLACES, "point on a unit sphere (x, y, z)")
        np.testing.assert_allclose((sphere ** 2).sum(axis=1), 1)
        self.assertEqual(added(PLACES, "hemisphere").iloc[:, 0].tolist(), ["NE", "NW", "NW", "SE"])
        anti = geo.geo_features(PLACES, "lat", "lon", "antipode")
        self.assertAlmostEqual(anti["lon_antipode"][0], 8.524997 - 180)
        self.assertEqual(added(PLACES, "rounded coordinates", size=1).shape, (4, 0))


class GeoDistanceTests(unittest.TestCase):
    def test_distances_and_bearings(self):
        d = added(PLACES, "distance to a point (km)", point_lat=51.5074, point_lon=-0.1278).iloc[:, 0]
        self.assertAlmostEqual(d[1], 5570, delta=15)
        self.assertAlmostEqual(d[2], 0, places=3)
        miles = added(PLACES, "distance to a point (miles)", point_lat=51.5074, point_lon=-0.1278).iloc[:, 0]
        self.assertAlmostEqual(miles[1], d[1] * 0.621371)
        cos = added(PLACES, "distance by the law of cosines (km)", point_lat=51.5074, point_lon=-0.1278).iloc[:, 0]
        self.assertAlmostEqual(cos[1], d[1], delta=1)
        flat = added(PLACES, "distance on a flat map (km)", point_lat=47.0, point_lon=8.0).iloc[:, 0]
        near = geo.geo_features(PLACES, "lat", "lon", "distance to a point (km)", point_lat=47.0, point_lon=8.0).iloc[:, -1]
        self.assertAlmostEqual(flat[0], near[0], delta=1)
        self.assertGreaterEqual(added(PLACES, "distance by city blocks (km)", point_lat=47.0, point_lon=8.0).iloc[0, 0], near[0] - 1e-6)
        self.assertEqual(added(PLACES, "bearing to a point (degrees)", point_lat=90, point_lon=0).iloc[0, 0].round(), 0)
        self.assertEqual(added(PLACES, "compass direction to a point", point_lat=90, point_lon=0).iloc[0, 0], "N")

    def test_two_pairs_and_paths(self):
        df = pd.DataFrame({"lat": [0.0, 0.0], "lon": [0.0, 1.0], "lat2": [0.0, 1.0], "lon2": [1.0, 1.0],
                           "t": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 01:00"])})
        out = geo.geo_features(df, "lat", "lon", "distance to the second pair of columns (km)", lat2="lat2", lon2="lon2")
        self.assertAlmostEqual(out.iloc[0, -1], 111.2, delta=0.3)
        path = geo.geo_features(df, "lat", "lon", "path length so far (km)").iloc[:, -1]
        self.assertAlmostEqual(path[1], 111.2, delta=0.3)
        speed = geo.geo_features(df, "lat", "lon", "speed from the row above (km/h)", time_column="t").iloc[:, -1]
        self.assertAlmostEqual(speed[1], 111.2, delta=0.3)

    def test_neighbours_and_clusters(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"lat": np.r_[rng.normal(12.97, 0.005, 30), rng.normal(28.6, 0.005, 30), [0.0]],
                           "lon": np.r_[rng.normal(77.59, 0.005, 30), rng.normal(77.2, 0.005, 30), [-40.0]]})
        nearest = added(df, "distance to the nearest other row (km)").iloc[:, 0]
        self.assertLess(nearest[:60].max(), 3)
        self.assertGreater(nearest[60], 1000)
        self.assertEqual(added(df, "rows within this distance (km)", size=5).iloc[60, 0], 0)
        clusters = added(df, "cluster of nearby points (DBSCAN)", size=5).iloc[:, 0]
        self.assertEqual(clusters[:30].nunique(), 1)
        self.assertEqual(clusters[30:60].nunique(), 1)
        self.assertNotEqual(clusters[0], clusters[40])
        self.assertEqual(clusters[60], -1)
        self.assertEqual(added(df, "row number of the nearest other row").iloc[:, 0].notna().sum(), 61)
        mid = added(df, "distance to the middle of all points (km)").iloc[:, 0]
        self.assertTrue(mid.notna().all())
        self.assertEqual(added(df, "inside the box (south, north, west, east)", box="12, 13, 77, 78").iloc[:, 0].sum(), 30)

    def test_grid_cells(self):
        out = added(pd.DataFrame({"lat": [10.0, 10.001, 20.0], "lon": [10.0, 10.001, 10.0]}), "grid cell of this size (km)", size=5).iloc[:, 0]
        self.assertEqual(out[0], out[1])
        self.assertNotEqual(out[0], out[2])

    def test_every_way_runs_even_with_bad_rows(self):
        df = pd.DataFrame({"lat": [10.0, 95.0, None, 20.0, 21.0], "lon": [10.0, 10.0, 5.0, None, 22.0], "lat2": [1.0] * 5, "lon2": [2.0] * 5,
                           "t": pd.date_range("2020-01-01", periods=5, freq="h")})
        for method in geo.METHODS:
            with self.subTest(method):
                out = geo.geo_features(df, "lat", "lon", method, "lat2", "lon2", 1, 2, 5, "t", "0, 50, 0, 50")
                self.assertEqual(len(out), 5)


class CoordinateCheckTests(unittest.TestCase):
    df = pd.DataFrame({"lat": [12.9716, 77.59, 0.0, 95.0, 12.9716, None, 12.97], "lon": [77.5946, 12.97, 0.0, 10.0, 77.5946, 10.0, 77.59]})

    def flags(self, problem, **kw):
        out = geo.check_coordinates(self.df, "lat", "lon", problem, "flag", **kw)
        return out["lat_lon_problem"].tolist()

    def test_problems(self):
        self.assertEqual(self.flags("outside the valid range"), [0, 0, 0, 1, 0, 0, 0])
        self.assertEqual(self.flags("exactly 0 and 0"), [0, 0, 1, 0, 0, 0, 0])
        self.assertEqual(self.flags("latitude and longitude look swapped"), [0, 1, 0, 1, 0, 0, 0])
        self.assertEqual(self.flags("outside a box", box="8, 37, 68, 97"), [0, 1, 1, 1, 0, 0, 0])
        self.assertEqual(self.flags("not a number"), [0, 0, 0, 0, 0, 1, 0])
        self.assertEqual(self.flags("has fewer than this many decimals", number=3), [0, 1, 1, 1, 0, 0, 1])
        self.assertEqual(self.flags("repeated exactly many times", number=2)[0], 1)

    def test_actions(self):
        swapped = geo.check_coordinates(self.df, "lat", "lon", "latitude and longitude look swapped", "swap latitude and longitude")
        self.assertEqual(swapped.loc[1, ["lat", "lon"]].tolist(), [12.97, 77.59])
        self.assertEqual(len(geo.check_coordinates(self.df, "lat", "lon", "exactly 0 and 0", "remove")), 6)
        blanked = geo.check_coordinates(self.df, "lat", "lon", "exactly 0 and 0", "blank")
        self.assertTrue(blanked.loc[2, ["lat", "lon"]].isna().all())

    def test_far_and_flipped(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame({"lat": np.r_[rng.normal(12.97, 0.1, 50), [-12.97]], "lon": np.r_[rng.normal(77.59, 0.1, 50), [77.59]]})
        far = geo.check_coordinates(df, "lat", "lon", "far from the middle of the others", "flag")["lat_lon_problem"]
        self.assertEqual(far.tolist()[-1], 1)
        flipped = geo.check_coordinates(df, "lat", "lon", "sign looks flipped", "flag")["lat_lon_problem"]
        self.assertEqual(flipped.sum(), 1)

    def test_every_problem_runs(self):
        for problem in geo.PROBLEMS:
            with self.subTest(problem):
                geo.check_coordinates(self.df, "lat", "lon", problem, "count only", 2, "0, 90, 0, 90")


class LabelTests(unittest.TestCase):
    @staticmethod
    def planted():
        rng = np.random.default_rng(0)
        a = rng.normal(0, 1, (150, 3))
        b = rng.normal(4, 1, (150, 3))
        df = pd.DataFrame(np.vstack([a, b]), columns=["x", "y", "z"])
        df["label"] = ["cat"] * 150 + ["dog"] * 150
        flipped = [3, 40, 77, 160, 200, 250]
        df.loc[flipped, "label"] = ["dog", "dog", "dog", "cat", "cat", "cat"]
        return df, flipped

    def test_model_methods_find_the_flipped_labels(self):
        df, flipped = self.planted()
        for method in ("confident learning (cross-validated)", "low confidence in the given label", "small margin against another label",
                       "neighbours disagree", "several models disagree with the label", "wrong by cross-validation", "gradient boosting disagrees"):
            with self.subTest(method):
                out = labels.label_quality(df, "label", method, "flag")
                found = set(out.index[out["label_suspect"] == 1])
                self.assertGreaterEqual(len(found & set(flipped)), 5, method)
                self.assertLessEqual(len(found - set(flipped)), 4, method)

    def test_relabel_and_remove(self):
        df, flipped = self.planted()
        fixed = labels.label_quality(df, "label", "confident learning (cross-validated)", "relabel")
        self.assertEqual(fixed.loc[3, "label"], "cat")
        self.assertEqual(fixed.loc[200, "label"], "dog")
        self.assertLess(len(labels.label_quality(df, "label", "wrong by cross-validation", "remove")), 300)
        blank = labels.label_quality(df, "label", "wrong by cross-validation", "blank the label")
        self.assertGreaterEqual(blank.label.isna().sum(), 5)

    def test_simple_methods(self):
        df = pd.DataFrame({"a": [1, 1, 2, 3, 4], "label": ["x", "y", "x", "X", "rare"]})
        conflict = labels.label_quality(df, "label", "conflicting duplicates", "flag")
        self.assertEqual(conflict["label_suspect"].tolist(), [1, 1, 0, 0, 0])
        same = pd.DataFrame({"a": [1, 1, 1, 2], "label": ["x", "y", "y", "x"]})
        self.assertEqual(labels.label_quality(same, "label", "conflicting duplicates", "flag")["label_suspect"].tolist(), [1, 1, 1, 0])
        self.assertEqual(labels.label_quality(df, "label", "label spelling variants", "flag")["label_suspect"].tolist(), [0, 0, 0, 1, 0])
        self.assertEqual(labels.label_quality(df, "label", "labels used only once", "flag")["label_suspect"].tolist(), [0, 1, 0, 1, 1])

    def test_number_targets(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(0, 10, 200)
        df = pd.DataFrame({"x": x, "target": 3 * x + rng.normal(0, 0.3, 200)})
        df.loc[[5, 50], "target"] = [200.0, -150.0]
        for method in labels.NUMBER_METHODS:
            with self.subTest(method):
                out = labels.label_quality(df, "target", method, "flag")
                self.assertTrue({5, 50} <= set(out.index[out["target_suspect"] == 1]))

    def test_guards_and_every_method_runs(self):
        df, _ = self.planted()
        numeric = pd.DataFrame({"x": range(40), "t": np.arange(40.0)})
        for method in labels.METHODS:
            with self.subTest(method):
                for frame, target in ((df, "label"), (numeric, "t")):
                    out = labels.label_quality(frame, target, method, "flag")
                    self.assertEqual(len(out), len(frame))
        self.assertIn("Not run", labels.label_quality(numeric, "t", "wrong by cross-validation", "flag").attrs["note"])
        self.assertIn("Not run", labels.label_quality(df, "label", "large cross-validated error", "flag").attrs["note"])

    def test_engine(self):
        df, _ = self.planted()
        out, report = run_steps(df, [("label_quality", {"target": "label", "method": "wrong by cross-validation", "action": "flag"})])
        self.assertIn("labels look wrong", report[0]["note"])
        self.assertIn("label_suspect", out.columns)


if __name__ == "__main__":
    unittest.main()
