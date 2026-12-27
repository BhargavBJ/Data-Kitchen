"""Anonymising: every method hides what it should and keeps what it promises to keep."""
import unittest

import numpy as np
import pandas as pd

from algortihms import anonymise
from algortihms.anonymise import METHODS, anonymise_values, k_anonymity
from engine.execute_algorithms import run_steps


def run(df, column, method, **kw):
    return anonymise_values(df, column, method, **kw)[column]


class TextMethodTests(unittest.TestCase):
    df = pd.DataFrame({"v": ["alice@example.com", "Bob Smith", "alice@example.com", None]})

    def test_masks(self):
        self.assertEqual(run(self.df, "v", "mask-all-characters").tolist()[1], "*********")
        self.assertEqual(run(self.df, "v", "mask-keep-last").tolist()[1], "*****mith")
        self.assertEqual(run(self.df, "v", "mask-keep-first").tolist()[1], "Bo*******")
        self.assertEqual(run(self.df, "v", "mask-keep-ends").tolist()[1], "B*******h")
        self.assertEqual(run(self.df, "v", "redact").tolist()[0], "[REDACTED]")
        self.assertTrue(pd.isna(run(self.df, "v", "redact")[3]))

    def test_short_forms(self):
        self.assertEqual(run(self.df, "v", "first-letter-only")[1], "B")
        self.assertEqual(run(self.df, "v", "initials")[1], "B. S.")
        self.assertEqual(run(self.df, "v", "length-only")[1], "xxxxxxxxx")
        self.assertEqual(run(self.df, "v", "keep-email-domain-only")[0], "@example.com")

    def test_same_value_gets_same_replacement_and_the_secret_matters(self):
        for method in ("hash-hmac-sha256", "hash-hmac-sha1", "hash-hmac-md5", "hash-blake2b", "token-random-number", "token-random-words",
                       "pseudonym-person", "pseudonym-email", "format-preserving-random", "token-in-order-of-appearance"):
            with self.subTest(method):
                a = run(self.df, "v", method, salt="one")
                self.assertEqual(a[0], a[2])
                self.assertNotEqual(a[0], "alice@example.com")
                if method != "token-in-order-of-appearance":
                    self.assertNotEqual(a[0], run(self.df, "v", method, salt="two")[0])

    def test_hash_lengths_and_missing_secret_note(self):
        self.assertEqual(len(run(self.df, "v", "hash-hmac-sha256", salt="s", strength=64)[0]), 64)
        self.assertEqual(len(run(self.df, "v", "hash-hmac-sha256", salt="s")[0]), 16)
        self.assertIn("no secret", anonymise_values(self.df, "v", "hash-hmac-sha256").attrs["note"])

    def test_tokens_in_order(self):
        self.assertEqual(run(self.df, "v", "token-in-order-of-appearance").tolist()[:3], ["ID-000001", "ID-000002", "ID-000001"])

    def test_format_preserving_keeps_the_shape(self):
        out = run(pd.DataFrame({"v": ["AB-1234 xy"]}), "v", "format-preserving-random", salt="k")[0]
        self.assertRegex(out, r"^[A-Z]{2}-\d{4} [a-z]{2}$")
        self.assertNotEqual(out, "AB-1234 xy")

    def test_truncations(self):
        self.assertEqual(run(pd.DataFrame({"v": ["192.168.4.77"]}), "v", "truncate-ip-address")[0], "192.168.4.0")
        self.assertEqual(run(pd.DataFrame({"v": ["560 034"]}), "v", "truncate-postcode")[0], "560***")

    def test_rare_values_and_shuffles(self):
        df = pd.DataFrame({"v": ["a"] * 6 + ["b", "c"], "g": [1, 1, 1, 1, 2, 2, 2, 2]})
        self.assertEqual(run(df, "v", "suppress-rare-values").tolist()[-2:], ["Other", "Other"])
        shuffled = run(df, "v", "shuffle-values", salt="x")
        self.assertEqual(sorted(shuffled), sorted(df.v))
        swapped = run(df, "v", "swap-values-in-group", salt="x", group_by="g")
        self.assertEqual(sorted(swapped[:4]), sorted(df.v[:4]))
        self.assertEqual(sorted(swapped[4:]), sorted(df.v[4:]))


class NumberAndDateTests(unittest.TestCase):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"n": rng.normal(50, 10, 200), "d": pd.date_range("2020-01-01", periods=200, freq="D")})

    def test_rounding_bands_and_coding(self):
        df = pd.DataFrame({"n": [3.0, 14.0, 29.0, 100.0]})
        self.assertEqual(run(df, "n", "round-to-multiple", strength=10).tolist(), [0, 10, 30, 100])
        self.assertEqual(run(df, "n", "age-bands").tolist(), ["0-9", "10-19", "20-29", "100-109"])
        self.assertEqual(run(df, "n", "bands-of-width").tolist()[1], "10-20")
        coded = run(self.df, "n", "top-and-bottom-code", strength=10)
        self.assertLess(coded.max(), self.df.n.max())
        self.assertAlmostEqual(coded.max(), self.df.n.quantile(0.9))

    def test_noise_changes_values_but_not_the_overall_picture(self):
        for method, strength in (("laplace-noise-differential-privacy", 5), ("gaussian-noise", 0.1), ("multiplicative-noise", 0.1)):
            with self.subTest(method):
                out = run(self.df, "n", method, strength=strength, salt="s")
                self.assertFalse(np.allclose(out, self.df.n))
                self.assertLess(abs(out.mean() - self.df.n.mean()), 5)
                np.testing.assert_allclose(out, run(self.df, "n", method, strength=strength, salt="s"))  # repeatable
        tight = run(self.df, "n", "laplace-noise-differential-privacy", strength=100, salt="s")
        loose = run(self.df, "n", "laplace-noise-differential-privacy", strength=0.5, salt="s")
        self.assertLess((tight - self.df.n).abs().mean(), (loose - self.df.n).abs().mean())

    def test_micro_aggregation_makes_groups_of_equal_values(self):
        out = run(self.df, "n", "micro-aggregation", strength=5)
        self.assertGreaterEqual(out.value_counts().min(), 5)
        self.assertAlmostEqual(out.mean(), self.df.n.mean(), places=6)

    def test_rank_swap_keeps_the_same_values(self):
        out = run(self.df, "n", "rank-swap", strength=5, salt="s")
        np.testing.assert_allclose(sorted(out), sorted(self.df.n))
        self.assertFalse(np.allclose(out, self.df.n))

    def test_coordinates(self):
        self.assertEqual(run(pd.DataFrame({"lat": [12.97164]}), "lat", "coarsen-coordinates", strength=2)[0], 12.97)

    def test_date_methods(self):
        together = run(self.df, "d", "shift-dates-together", salt="s")
        self.assertEqual(together.diff().dropna().unique().tolist(), [pd.Timedelta(days=1)])
        self.assertNotEqual(together[0], self.df.d[0])
        apart = run(self.df, "d", "shift-dates-randomly", salt="s", strength=10)
        self.assertLessEqual((apart - self.df.d).abs().max(), pd.Timedelta(days=10))
        self.assertEqual(run(self.df, "d", "dates-to-month")[40], pd.Timestamp("2020-02-01"))
        self.assertEqual(run(self.df, "d", "dates-to-quarter")[100], pd.Timestamp("2020-04-01"))
        self.assertEqual(run(self.df, "d", "dates-to-year")[100], pd.Timestamp("2020-01-01"))
        self.assertEqual(run(self.df, "d", "dates-to-week")[0], pd.Timestamp("2019-12-30"))

    def test_text_dates_are_accepted(self):
        out = run(pd.DataFrame({"d": ["2020-03-15", "2020-04-20"]}), "d", "dates-to-month")
        self.assertEqual(out.tolist(), [pd.Timestamp("2020-03-01"), pd.Timestamp("2020-04-01")])

    def test_a_method_that_does_not_fit_a_column_says_so(self):
        out = anonymise_values(pd.DataFrame({"t": ["a", "b"]}), "t", "gaussian-noise")
        self.assertEqual(out.t.tolist(), ["a", "b"])
        self.assertIn("does not apply to: t", out.attrs["note"])


class EveryMethodTests(unittest.TestCase):
    def test_each_method_runs_on_a_column_it_is_made_for(self):
        samples = {"any": pd.DataFrame({"c": ["a1", "b2", "a1", None], "g": [1, 1, 2, 2]}), "text": pd.DataFrame({"c": ["a@b.co", "10.1.2.3", "x", None], "g": [1, 1, 2, 2]}),
                   "number": pd.DataFrame({"c": [1.0, 2.0, None, 40.0], "g": [1, 1, 2, 2]}), "date": pd.DataFrame({"c": pd.to_datetime(["2020-01-01", None, "2021-05-05", "2022-02-02"]), "g": [1, 1, 2, 2]})}
        for method, (kind, _, _) in METHODS.items():
            with self.subTest(method):
                df = samples[kind]
                out = anonymise_values(df, "c", method, salt="s", group_by="g")
                self.assertEqual(len(out), len(df))
                self.assertNotIn("does not apply", out.attrs.get("note", ""))


class KAnonymityTests(unittest.TestCase):
    df = pd.DataFrame({"age": ["20s"] * 5 + ["30s"] * 2, "zip": ["560"] * 7, "disease": list("abcdeff")})

    def test_small_groups_are_found_and_handled(self):
        removed = k_anonymity(self.df, "age,zip", 3, "remove rows")
        self.assertEqual(len(removed), 5)
        self.assertIn("2 of 7 rows", removed.attrs["note"])
        blanked = k_anonymity(self.df, "age,zip", 3, "blank values")
        self.assertEqual(blanked.age.isna().sum(), 2)
        other = k_anonymity(self.df, "age,zip", 3, "replace with Other")
        self.assertEqual(other.age.tolist()[-2:], ["Other", "Other"])
        self.assertEqual(len(k_anonymity(self.df, "age,zip", 3, "report only")), 7)

    def test_a_group_with_one_sensitive_value_is_not_diverse(self):
        out = k_anonymity(self.df, "age", 2, "remove rows", "disease", 2)
        self.assertEqual(len(out), 5)  # the 30s group has two rows but they share a disease

    def test_engine_runs_the_steps(self):
        out, report = run_steps(self.df.copy(), [("k_anonymity", {"columns": "age", "k": 3, "action": "remove rows"}),
                                                 ("anonymise_values", {"columns": "disease", "method": "mask-all-characters"})])
        self.assertEqual(len(out), 5)
        self.assertEqual(set(out.disease), {"*"})


if __name__ == "__main__":
    unittest.main()
