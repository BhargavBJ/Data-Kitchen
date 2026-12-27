"""Table structure steps: aggregate, number rows, choose and rename columns, split text, combine, reshape."""
import unittest

import numpy as np
import pandas as pd

from algortihms import layout
from engine.execute_algorithms import run_steps


class AggregateTests(unittest.TestCase):
    df = pd.DataFrame({"g": ["a", "a", "b", "b", "b"], "x": [1.0, 3.0, 2.0, 4.0, 9.0], "t": ["p", "q", "r", "r", None], "d": pd.to_datetime(["2020-01-01", "2020-01-11", "2021-01-01", "2021-01-02", None])})

    def test_values(self):
        def one_value(how, column="x"):
            return layout.aggregate_rows(self.df, "g", column, how).set_index("g")[column]
        self.assertEqual(one_value("sum").to_dict(), {"a": 4.0, "b": 15.0})
        self.assertEqual(one_value("median").to_dict(), {"a": 2.0, "b": 4.0})
        self.assertEqual(one_value("range").to_dict(), {"a": 2.0, "b": 7.0})
        self.assertEqual(one_value("count missing", "t").to_dict(), {"a": 0, "b": 1})
        self.assertEqual(one_value("join different values as text", "t").to_dict(), {"a": "p, q", "b": "r"})
        self.assertEqual(one_value("most common", "t")["b"], "r")
        self.assertEqual(one_value("span of dates (days)", "d").to_dict(), {"a": 10, "b": 1})
        self.assertAlmostEqual(one_value("geometric mean")["a"], 3 ** 0.5)
        self.assertAlmostEqual(one_value("share of the most common", "t")["b"], 1.0)

    def test_repeat_on_every_row(self):
        out = layout.aggregate_rows(self.df, "g", "x", "mean", "repeat on every row")
        self.assertEqual(len(out), 5)
        self.assertEqual(out["x_mean"].tolist(), [2.0, 2.0, 5.0, 5.0, 5.0])

    def test_every_summary_runs(self):
        for how in layout.AGGREGATE_NAMES:
            kind = layout.AGGREGATES[how][0]
            column = {"any": "x", "number": "x", "text": "t", "date": "d"}[kind]
            with self.subTest(how):
                out = layout.aggregate_rows(self.df, "g", column, how)
                self.assertEqual(len(out), 2)
                layout.aggregate_rows(self.df, "g", column, how, "repeat on every row")

    def test_wrong_kind_of_column_is_explained(self):
        with self.assertRaises(ValueError):
            layout.aggregate_rows(self.df, "g", "t", "sum")


class NumberingTests(unittest.TestCase):
    df = pd.DataFrame({"g": list("aabbb"), "x": [5, 3, 3, 9, 1]})

    def test_ways(self):
        n = lambda method, **kw: layout.add_numbers(self.df, method, "n", **kw)["n"].tolist()
        self.assertEqual(n("row number"), [1, 2, 3, 4, 5])
        self.assertEqual(n("row number from the bottom"), [5, 4, 3, 2, 1])
        self.assertEqual(n("row number in group", group_by="g"), [1, 2, 1, 2, 3])
        self.assertEqual(n("row number in group from the bottom", group_by="g"), [2, 1, 3, 2, 1])
        self.assertEqual(n("size of group", group_by="g"), [2, 2, 3, 3, 3])
        self.assertEqual(n("group number", group_by="g"), [1, 1, 2, 2, 2])
        self.assertEqual(n("first row of group", group_by="g"), [1, 0, 1, 0, 0])
        self.assertEqual(n("last row of group", group_by="g"), [0, 1, 0, 0, 1])
        self.assertEqual(n("rank (lowest first)", column="x"), [4, 2, 2, 5, 1])
        self.assertEqual(n("rank (highest first)", column="x"), [2, 3, 3, 1, 5])
        self.assertEqual(n("rank without gaps", column="x"), [3, 2, 2, 4, 1])
        self.assertEqual(n("rank (lowest first)", column="x", group_by="g"), [2, 1, 2, 3, 1])
        self.assertEqual(n("times this value has appeared so far", column="x"), [1, 1, 2, 1, 1])
        self.assertEqual(n("times this value appears", column="x"), [1, 2, 2, 1, 1])
        self.assertEqual(n("every n-th row", count=2), [0, 1, 0, 1, 0])
        self.assertEqual(n("odd or even row"), ["odd", "even", "odd", "even", "odd"])
        self.assertEqual(sorted(n("random id (number)")), [1, 2, 3, 4, 5])
        self.assertEqual(n("quartile (1 to 4)", column="x"), [4, 2, 3, 4, 1])

    def test_ids(self):
        out = layout.add_numbers(self.df, "unique id (UUID)", "id")
        self.assertEqual(out.id.nunique(), 5)
        self.assertEqual(layout.add_numbers(self.df, "hash of the row", "h").h.nunique(), 5)

    def test_every_way_runs(self):
        for method in layout.NUMBERING:
            with self.subTest(method):
                out = layout.add_numbers(self.df, method, "n", column="x", group_by="g")
                self.assertEqual(len(out), 5)
                self.assertEqual(out.n.notna().sum(), 5)


class SelectColumnTests(unittest.TestCase):
    df = pd.DataFrame({"a": [1, 2, 3, 4], "const": [1] * 4, "mostly": [None, None, None, 1.0], "Unnamed: 0": range(4), "txt": list("wxyz"), "copy": [1, 2, 3, 4], "zeros": [0, 0, 0, 5]})

    def dropped(self, criterion, **kw):
        return set(self.df.columns) - set(layout.select_columns(self.df, "drop", criterion, **kw).columns)

    def test_descriptions(self):
        self.assertEqual(self.dropped("unnamed"), {"Unnamed: 0"})
        self.assertEqual(self.dropped("only one value"), {"const", "mostly"})
        self.assertEqual(self.dropped("more than this percent missing", number=50), {"mostly"})
        self.assertEqual(self.dropped("text columns"), {"txt"})
        self.assertEqual(self.dropped("is a copy of an earlier column"), {"copy"})
        self.assertEqual(self.dropped("mostly zeros (over this percent)", number=50), {"zeros"})
        self.assertEqual(self.dropped("name matches a pattern", pattern="^c"), {"const", "copy"})
        self.assertEqual(self.dropped("one value fills over this percent of rows", number=90), {"const"})

    def test_keep(self):
        out = layout.select_columns(self.df, "keep", "text columns")
        self.assertEqual(list(out.columns), ["txt"])
        nothing = layout.select_columns(pd.DataFrame({"a": [1]}), "keep", "text columns")
        self.assertEqual(list(nothing.columns), ["a"])
        self.assertIn("every column was kept", nothing.attrs["note"])

    def test_every_description_runs_and_pattern_ones_ask_for_the_pattern(self):
        for criterion in layout.CRITERIA_NAMES:
            with self.subTest(criterion):
                out = layout.select_columns(self.df, "drop", criterion, 50, "a")
                self.assertLessEqual(out.shape[1], self.df.shape[1])
        self.assertIn("Not run", layout.select_columns(self.df, "drop", "name matches a pattern").attrs["note"])


class RenameTests(unittest.TestCase):
    df = pd.DataFrame(columns=["First Name", "dateOfBirth", "Total $ (USD)", "2nd_place", "Café"])

    def names(self, style, **kw):
        return list(layout.rename_style(self.df, None, style, **kw).columns)

    def test_cases(self):
        self.assertEqual(self.names("snake_case")[:2], ["first_name", "date_of_birth"])
        self.assertEqual(self.names("camelCase")[:2], ["firstName", "dateOfBirth"])
        self.assertEqual(self.names("PascalCase")[:2], ["FirstName", "DateOfBirth"])
        self.assertEqual(self.names("kebab-case")[:2], ["first-name", "date-of-birth"])
        self.assertEqual(self.names("UPPER_SNAKE_CASE")[0], "FIRST_NAME")

    def test_cleaning(self):
        self.assertEqual(self.names("remove special characters")[2], "Total  USD")
        self.assertEqual(self.names("remove accents")[4], "Cafe")
        self.assertEqual(self.names("remove leading digits")[3], "nd_place")
        self.assertEqual(self.names("add prefix", text="x_")[0], "x_First Name")
        self.assertEqual(self.names("remove suffix", text="Name")[0], "First ")
        self.assertEqual(self.names("replace text", text="a", replacement="A")[1], "dAteOfBirth")
        self.assertEqual(self.names("shorten to this many characters", count=3)[:2], ["Fir", "dat"])
        self.assertEqual(self.names("name by position (col_1, col_2…)")[2], "col_3")

    def test_repeated_names_become_unique_and_chosen_columns_only_change(self):
        out = layout.rename_style(pd.DataFrame(columns=["A b", "a_b", "Keep Me"]), "A b, a_b", "snake_case")
        self.assertEqual(list(out.columns), ["a_b", "a_b_2", "Keep Me"])

    def test_every_style_runs(self):
        for style in layout.STYLES:
            with self.subTest(style):
                out = layout.rename_style(self.df, None, style, text="a", replacement="b", count=4)
                self.assertEqual(len(out.columns), 5)
                self.assertEqual(len(set(out.columns)), 5)


class SplitTests(unittest.TestCase):
    def split(self, value, method, text="", count=1):
        out = layout.split_text(pd.DataFrame({"v": [value]}), "v", method, text, count)
        return {c[2:]: out[c][0] for c in out.columns if c != "v"}

    def test_ways(self):
        self.assertEqual(self.split("a,b,c", "by a separator", ","), {"1": "a", "2": "b", "3": "c"})
        self.assertEqual(self.split("a=b=c", "at the first separator", "="), {"before": "a", "after": "b=c"})
        self.assertEqual(self.split("a=b=c", "at the last separator", "="), {"before": "a=b", "after": "c"})
        self.assertEqual(self.split("INV-2024-07", "by a pattern with groups", r"(\w+)-(\d+)-(\d+)"), {"1": "INV", "2": "2024", "3": "07"})
        self.assertEqual(self.split("abcdefgh", "at fixed positions", "2, 5"), {"1": "ab", "2": "cde", "3": "fgh"})
        self.assertEqual(self.split("abcdef", "first characters", count=2), {"first": "ab", "rest": "cdef"})
        self.assertEqual(self.split("abcdef", "last characters", count=2), {"rest": "abcd", "last": "ef"})
        self.assertEqual(self.split("Mary Ann Lee", "first word"), {"first_word": "Mary", "rest": "Ann Lee"})
        self.assertEqual(self.split("Mary Ann Lee", "last word"), {"rest": "Mary Ann", "last_word": "Lee"})
        self.assertEqual(self.split("ab12cd3", "letters and digits"), {"letters": "abcd", "digits": "123"})
        self.assertEqual(self.split("kim@mail.example.org", "email parts"), {"name": "kim", "domain": "mail.example.org", "top_level": "org"})
        self.assertEqual(self.split("https://a.org:8080/x/y?q=1#top", "web address parts"),
                         {"scheme": "https", "host": "a.org", "path": "/x/y", "query": "q=1", "fragment": "top", "port": "8080"})
        self.assertEqual(self.split("a=1;b=two", "name=value pairs"), {"a": "1", "b": "two"})
        self.assertEqual(self.split('{"a": 1, "b": {"c": "x"}}', "JSON keys"), {"a": 1, "b_c": "x"})
        self.assertEqual(self.split("[1, 2, 'x']", "list items"), {"1": "1", "2": "2", "3": "x"})
        self.assertEqual(self.split("Paris (France)", "text in brackets"), {"inside": "France", "outside": "Paris"})
        self.assertEqual(self.split("abcdefg", "chunks of a fixed length", count=3), {"1": "abc", "2": "def", "3": "g"})
        self.assertEqual(self.split("someFieldName", "words of a camelCase name"), {"1": "some", "2": "Field", "3": "Name"})
        self.assertEqual(self.split("on 2024-03-09 at", "date parts"), {"year": "2024", "month": "03", "day": "09"})
        self.assertEqual(self.split("9/3/2024", "date parts"), {"day": "9", "month": "3", "year": "2024"})
        self.assertEqual(self.split("07:45:10", "time parts"), {"hour": "07", "minute": "45", "second": "10"})
        self.assertEqual(self.split("10.1.2.3", "IP address parts"), {"octet_1": "10", "octet_2": "1", "octet_3": "2", "octet_4": "3"})
        self.assertEqual(self.split("C:\\data\\file.tar.gz", "file path parts"), {"folder": "C:/data", "file": "file.tar", "extension": "gz"})
        self.assertEqual(self.split("+91 98765 43210", "phone number parts"), {"country": "91", "area": "987", "number": "6543210"})
        self.assertEqual(self.split("12.50", "decimal and whole parts"), {"whole": "12", "decimal": "50"})

    def test_replace_option_missing_values_and_nothing_to_split(self):
        out = layout.split_text(pd.DataFrame({"v": ["a,b", None]}), "v", "by a separator", ",", keep="replace it")
        self.assertEqual(list(out.columns), ["v_1", "v_2"])
        self.assertTrue(pd.isna(out.v_1[1]))
        same = layout.split_text(pd.DataFrame({"v": ["abc"]}), "v", "email parts")
        self.assertIn("could be split", same.attrs["note"])

    def test_every_way_runs(self):
        df = pd.DataFrame({"v": ["a b,c=d (e) 1.5", None, "x"]})
        for method in layout.SPLITS:
            with self.subTest(method):
                layout.split_text(df, "v", method, r"(\w)", 2) if method == "by a pattern with groups" else layout.split_text(df, "v", method, "2", 2)


class CombineTests(unittest.TestCase):
    left = pd.DataFrame({"id": [1, 2, 3, 4], "x": list("abcd")})
    other = pd.DataFrame({"id": [2, 3, 3, 9], "y": [20, 30, 31, 90]})
    refs = {"o.csv": other}

    def combine(self, method, **kw):
        return layout.combine_tables(self.left, "o.csv", method, "id", "id", references=self.refs, **kw)

    def test_joins(self):
        self.assertEqual(len(self.combine("add columns (keep every row)")), 5)
        self.assertEqual(self.combine("add columns (keep only rows found in both)")["y"].tolist(), [20, 30, 31])
        self.assertEqual(len(self.combine("add columns (also keep rows only in the other file)")), 4)
        self.assertEqual(len(self.combine("add columns (keep rows from either file)")), 6)
        self.assertEqual(self.combine("keep rows found in the other file")["id"].tolist(), [2, 3])
        self.assertEqual(self.combine("keep rows not found in the other file")["id"].tolist(), [1, 4])
        self.assertEqual(self.combine("count matches in the other file")["id_matches"].tolist(), [0, 1, 2, 0])

    def test_stacking_and_comparing(self):
        self.assertEqual(len(self.combine("add the other file's rows below")), 8)
        both = layout.combine_tables(self.left, "o.csv", "keep whole rows that are in both files", references={"o.csv": pd.DataFrame({"id": [1, 5], "x": ["a", "z"]})})
        self.assertEqual(both["id"].tolist(), [1])
        gone = layout.combine_tables(self.left, "o.csv", "remove whole rows that are in the other file", references={"o.csv": pd.DataFrame({"id": [1, 5], "x": ["a", "z"]})})
        self.assertEqual(gone["id"].tolist(), [2, 3, 4])
        self.assertEqual(len(layout.combine_tables(self.left, "o.csv", "add every pairing of rows", references=self.refs)), 16)
        self.assertEqual(self.combine("place the files side by side").shape, (4, 4))

    def test_nearest_number(self):
        left = pd.DataFrame({"t": [1, 5, 10]})
        other = pd.DataFrame({"t": [0, 4, 9], "v": ["a", "b", "c"]})
        out = layout.combine_tables(left, "o.csv", "add columns from the nearest earlier number", "t", "t", references={"o.csv": other})
        self.assertEqual(out["v"].tolist(), ["a", "b", "c"])

    def test_engine_passes_the_other_file(self):
        out, _ = run_steps(self.left.copy(), [("combine_tables", {"table": "o.csv", "method": "keep rows found in the other file", "key": "id"})], references=self.refs)
        self.assertEqual(out.id.tolist(), [2, 3])

    def test_every_way_runs(self):
        for method in layout.COMBINES:
            with self.subTest(method):
                self.combine(method)


class ReshapeTests(unittest.TestCase):
    df = pd.DataFrame({"k": ["a", "b", "a"], "x": [1, 2, 3], "y": [10, 20, 30], "sales_2020": [1, 2, 3], "sales_2021": [4, 5, 6]})

    def test_totals(self):
        out = layout.reshape_table(self.df, "add a totals row", "x, y")
        self.assertEqual(out.iloc[-1].tolist()[:3], ["Total", 6, 60])
        self.assertEqual(layout.reshape_table(self.df, "add a totals column", "x, y")["total"].tolist(), [11, 22, 33])
        self.assertAlmostEqual(layout.reshape_table(self.df, "add a share-of-total column per number column", "x")["x_share"].iloc[0], 1 / 6)

    def test_running_and_change(self):
        self.assertEqual(layout.reshape_table(self.df, "cumulative total per column", "x")["x"].tolist(), [1, 3, 6])
        self.assertEqual(layout.reshape_table(self.df, "difference from the row above per column", "x")["x"].tolist()[1:], [1, 1])
        self.assertEqual(layout.reshape_table(self.df, "percent change from the row above", "x")["x"].tolist()[1:], [100.0, 50.0])

    def test_transposes_and_stacking(self):
        out = layout.reshape_table(pd.DataFrame({"name": ["a", "b"], "v": [1, 2]}), "transpose, using the first column as the new header")
        self.assertEqual(list(out.columns), ["column", "a", "b"])
        self.assertEqual(out.shape, (1, 3))
        self.assertEqual(layout.reshape_table(self.df, "transpose").shape, (5, 4))
        stacked = layout.reshape_table(self.df, "stack columns into one column", "x, y", name="v")
        self.assertEqual(stacked.v.tolist(), [1, 2, 3, 10, 20, 30])
        self.assertEqual(stacked.from_column.tolist()[:4], ["x", "x", "x", "y"])

    def test_wide_to_long(self):
        out = layout.reshape_table(self.df, "wide to long by name prefix", "sales_2020, sales_2021")
        self.assertEqual(len(out), 6)
        self.assertEqual(out[out.variant == "2021"]["sales"].tolist(), [4, 5, 6])

    def test_tables_by_two_columns(self):
        df = pd.DataFrame({"r": ["a", "a", "b"], "c": ["x", "y", "x"], "v": [1, 2, 3]})
        counts = layout.reshape_table(df, "count table (rows by columns)", rows_by="r", columns_by="c")
        self.assertEqual(counts["c_x"].tolist(), [1, 1])
        shares = layout.reshape_table(df, "share table (rows by columns)", rows_by="r", columns_by="c")
        self.assertEqual(shares["c_y"].tolist(), [0.5, 0.0])
        sums = layout.reshape_table(df, "sum table (rows by columns)", rows_by="r", columns_by="c", values="v")
        self.assertEqual(sums["c_x"].tolist(), [1, 3])

    def test_every_way_runs(self):
        for method in layout.RESHAPES:
            with self.subTest(method):
                layout.reshape_table(self.df, method, "sales_2020, sales_2021", "k", "x", "y")


if __name__ == "__main__":
    unittest.main()
