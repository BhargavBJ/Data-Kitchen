"""Rules and checks: values that break a rule are found, and the checks report without changing data."""
import unittest

import numpy as np
import pandas as pd

from algortihms import validate
from engine.execute_algorithms import run_steps


def count(df, column, rule, value=""):
    return int(validate.check_rule(df, column, rule, value, "flag")[f"{column}_breaks_rule"].sum())


class RuleTests(unittest.TestCase):
    def test_valid_and_invalid_examples_for_the_checksum_rules(self):
        good = pd.DataFrame({"v": ["4111 1111 1111 1111", "4111 1111 1111 1112"]})
        flags = validate.check_rule(good, "v", "fails the card-number check", "", "flag")["v_breaks_rule"].tolist()
        self.assertEqual(flags, [0, 1])
        iban = pd.DataFrame({"v": ["GB82 WEST 1234 5698 7654 32", "GB82 WEST 1234 5698 7654 33"]})
        self.assertEqual(validate.check_rule(iban, "v", "fails the IBAN check", "", "flag")["v_breaks_rule"].tolist(), [0, 1])
        isbn = pd.DataFrame({"v": ["978-0-306-40615-7", "978-0-306-40615-8"]})
        self.assertEqual(validate.check_rule(isbn, "v", "fails the ISBN check", "", "flag")["v_breaks_rule"].tolist(), [0, 1])
        uuid = pd.DataFrame({"v": ["123e4567-e89b-12d3-a456-426614174000", "nope"]})
        self.assertEqual(validate.check_rule(uuid, "v", "is not a valid UUID", "", "flag")["v_breaks_rule"].tolist(), [0, 1])

    def test_number_rules(self):
        df = pd.DataFrame({"a": [1, 2, 2, 5, -3, None, 7.5]})
        self.assertEqual(count(df, "a", "is outside a range", "0, 5"), 2)
        self.assertEqual(count(df, "a", "is negative"), 1)
        self.assertEqual(count(df, "a", "is not above zero"), 1)
        self.assertEqual(count(df, "a", "is not a whole number"), 1)
        self.assertEqual(count(df, "a", "has more decimals than", "0"), 1)
        self.assertEqual(count(df, "a", "is not a multiple of", "2"), 4)

    def test_text_rules(self):
        df = pd.DataFrame({"s": ["x@y.com", "bad", " pad", "test", "aaa", "https://a.org/x", None]})
        self.assertEqual(count(df, "s", "is not a valid email"), 5)
        self.assertEqual(count(df, "s", "is not a valid web address"), 5)
        self.assertEqual(count(df, "s", "has spaces at the ends"), 1)
        self.assertEqual(count(df, "s", "looks like a placeholder"), 1)
        self.assertEqual(count(df, "s", "is one character repeated"), 1)
        self.assertEqual(count(df, "s", "is not in a list", "bad, test"), 4)
        self.assertEqual(count(df, "s", "is shorter than", "4"), 2)

    def test_dates_and_dependencies(self):
        df = pd.DataFrame({"d": pd.to_datetime(["2020-01-01", "2999-01-01", None]), "e": pd.to_datetime(["2019-01-01"] * 3)})
        self.assertEqual(count(df, "d", "is a date in the future"), 1)
        self.assertEqual(count(df, "d", "is a date before a given date", "2020-06-01"), 1)
        self.assertEqual(count(df, "d", "is a date before another column", "e"), 0)
        deps = pd.DataFrame({"zip": ["1", "1", "1", "2"], "city": ["A", "A", "B", "C"]})
        self.assertEqual(count(deps, "city", "breaks a dependency on another column", "zip"), 1)

    def test_actions(self):
        df = pd.DataFrame({"a": [1, -2, 3]})
        self.assertEqual(validate.check_rule(df, "a", "is negative", "", "remove")["a"].tolist(), [1, 3])
        blanked = validate.check_rule(df, "a", "is negative", "", "blank")["a"]
        self.assertTrue(blanked.isna().tolist() == [False, True, False])
        self.assertEqual(validate.check_rule(df, "a", "is negative", "", "count only").shape, df.shape)
        self.assertIn("a 1", validate.check_rule(df, "a", "is negative", "", "flag").attrs["note"])

    def test_a_bad_detail_is_explained(self):
        with self.assertRaises(ValueError):
            validate.check_rule(pd.DataFrame({"a": [1]}), "a", "is outside a range", "five", "flag")
        with self.assertRaises(ValueError):
            validate.check_rule(pd.DataFrame({"a": ["x"]}), "a", "does not match a pattern", "[", "flag")

    def test_every_rule_runs_on_every_kind_of_column(self):
        df = pd.DataFrame({"n": [1.0, None, 3.0], "t": ["a", None, "b"], "d": pd.to_datetime(["2020-01-01", None, "2021-01-01"])})
        for rule in validate.RULES:
            for column in df.columns:
                with self.subTest(rule=rule, column=column):
                    try:
                        validate.check_rule(df, column, rule, "2", "count only")
                    except ValueError:
                        pass  # a rule that needs another kind of detail may refuse, but never crash otherwise


class CheckTests(unittest.TestCase):
    def test_every_check_runs_and_leaves_the_data_alone(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"x": rng.lognormal(size=200), "y": rng.normal(size=200), "k": rng.choice(["a", "b", "c"], 200), "id": range(200),
                           "split": ["train"] * 150 + ["test"] * 50})
        for check in validate.CHECKS:
            with self.subTest(check):
                out = validate.data_check(df, check, "k")
                pd.testing.assert_frame_equal(out, df)
                self.assertTrue(out.attrs["note"].startswith(check))

    def test_findings(self):
        df = pd.DataFrame({"a": ["x"] * 95 + ["y"] * 5, "b": [1] * 100, "c": [str(i) for i in range(100)]})
        self.assertIn("a: 'x' makes up 95%", validate.data_check(df, "dominant value").attrs["note"])
        self.assertIn("b is always 1", validate.data_check(df, "constant columns").attrs["note"])
        self.assertIn("c: 100% of values are numbers stored as text", validate.data_check(df, "text that looks numeric").attrs["note"])
        shifted = pd.DataFrame({"v": list(np.random.default_rng(1).normal(size=100)) + list(np.random.default_rng(2).normal(5, 1, 50)),
                                "split": ["train"] * 100 + ["test"] * 50})
        self.assertIn("large shift", validate.data_check(shifted, "drift between training and test").attrs["note"])

    def test_benford_prefers_natural_numbers(self):
        natural = pd.DataFrame({"v": np.exp(np.random.default_rng(3).uniform(0, 12, 2000))})
        flat = pd.DataFrame({"v": np.random.default_rng(3).uniform(100, 999, 2000)})
        gap = lambda df: validate._benford(df["v"])
        self.assertLess(gap(natural), 0.05)
        self.assertGreater(gap(flat), 0.15)

    def test_steps_run_through_the_engine(self):
        df = pd.DataFrame({"a": [1, -2, 3]})
        out, report = run_steps(df, [("check_rule", {"columns": "a", "rule": "is negative", "action": "flag"}), ("data_check", {"check": "missing values"})])
        self.assertEqual(out["a_breaks_rule"].tolist(), [0, 1, 0])
        self.assertIn("is negative", report[0]["note"])


if __name__ == "__main__":
    unittest.main()
