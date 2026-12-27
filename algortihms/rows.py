"""Choosing, ordering and checking rows."""
import difflib
import re

import numpy as np
import pandas as pd

from algortihms.common import is_date, is_number, one, pick, required

OPERATORS = ("equals", "not equals", "contains", "does not contain", "greater than", "less than")


def _matches(series, operator, value):
    """True for each row whose value passes the test."""
    if operator in ("greater than", "less than", "at least", "at most"):
        if is_date(series):
            limit = pd.to_datetime(value, errors="coerce")
            values = series
        else:
            limit = pd.to_numeric(value, errors="coerce")
            values = pd.to_numeric(series, errors="coerce")
        if pd.isna(limit):
            raise ValueError(f"'{value}' cannot be compared; use a number or a date")
        compare = {"greater than": values.gt, "less than": values.lt, "at least": values.ge, "at most": values.le}
        return compare[operator](limit).fillna(False).to_numpy(dtype=bool)
    text = series.astype("string").str.strip().str.casefold()
    wanted = str(value).strip().casefold()
    if operator in ("contains", "does not contain"):
        found = text.str.contains(wanted, regex=False)
    else:
        found = text == wanted
        if is_number(series) and pd.notna(pd.to_numeric(value, errors="coerce")):
            found = series == pd.to_numeric(value)
    found = found.fillna(False).to_numpy(dtype=bool)
    return ~found if operator in ("not equals", "does not contain") else found


def filter_rows(df, column="", operator="equals", value=""):
    """Keep the rows that match."""
    if not str(column).strip():
        return df
    return df[_matches(df[one(df, column)], operator, value)]


SYMBOLS = {"==": "equals", "=": "equals", "!=": "not equals", ">=": "at least", "<=": "at most",
           ">": "greater than", "<": "less than", "contains": "contains"}
CONDITION = re.compile(r"^(.*?)\s*(!=|>=|<=|==|=|>|<|\bcontains\b)\s*(.*)$")


def filter_many(df, conditions="", match="all"):
    """One condition per line, e.g. 'age >= 18' or 'city contains pur'."""
    results = []
    for line in filter(None, (line.strip() for line in conditions.splitlines())):
        found = CONDITION.match(line)
        if not found:
            raise ValueError(f"cannot read the condition '{line}'")
        column, symbol, value = found.groups()
        results.append(_matches(df[one(df, column)], SYMBOLS[symbol], value.strip("'\" ")))
    if not results:
        return df
    combine = np.logical_and if match == "all" else np.logical_or
    return df[combine.reduce(results)]


def sort_rows(df, columns=None, order="ascending"):
    return df.sort_values(required(df, columns), ascending=order == "ascending", kind="stable")


def sample_rows(df, rows=1000):
    return df if len(df) <= rows else df.sample(n=int(rows), random_state=0).sort_index()


def stratified_sample(df, column="", percent=50):
    """A smaller table with the same mix of classes."""
    if not str(column).strip():
        return df
    name = one(df, column, "class column")
    if not 0 < percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    random = np.random.default_rng(0)
    keys = df[name].astype(str).reset_index(drop=True)
    keep = np.zeros(len(df), dtype=bool)
    for positions in keys.groupby(keys).groups.values():
        count = max(1, int(round(len(positions) * percent / 100)))
        keep[random.choice(np.asarray(positions), count, replace=False)] = True
    return df[keep]


def drop_edges(df, first=0, last=0):
    """Remove rows from the top or bottom, such as titles and footnotes."""
    if first < 0 or last < 0:
        raise ValueError("give zero or more rows")
    return df.iloc[int(first):max(int(first), len(df) - int(last))]


def top_n(df, group_by="", order_by="", count=3, order="largest"):
    if not str(order_by).strip():
        return df
    key = one(df, order_by, "order-by column")
    ordered = df.sort_values(key, ascending=order == "smallest", kind="stable")
    if str(group_by).strip():
        return ordered.groupby(one(df, group_by, "group-by column"), dropna=False, sort=False).head(int(count))
    return ordered.head(int(count))


def cross_rule(df, left="", operator="<=", right="", action="flag"):
    """A rule across columns: start <= end, or 'a, b' adding up to total."""
    if not str(left).strip() or not str(right).strip():
        return df
    if operator == "add up to":
        parts = pick(df, left)
        total = pd.to_numeric(df[one(df, right)], errors="coerce").astype(float)
        summed = df[parts].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=len(parts))
        broken = ((summed - total).abs() > 1e-6 * total.abs().clip(lower=1)) & summed.notna() & total.notna()
        label = f"{left} add up to {right}"
    else:
        first = df[one(df, left)]
        matches = [c for c in df.columns if str(c) == str(right).strip()]
        other = df[matches[0]] if matches else right
        a, b = first, other
        if not is_date(first):
            a, b = pd.to_numeric(first, errors="coerce"), pd.to_numeric(other, errors="coerce")
        if not isinstance(b, pd.Series):
            b = pd.to_datetime(b, errors="coerce") if is_date(first) else b
            if pd.isna(b):
                raise ValueError(f"'{right}' is not a column, number or date")
        compare = {"<": np.less, "<=": np.less_equal, "=": np.equal, ">=": np.greater_equal, ">": np.greater}[operator]
        known = a.notna() & (b.notna() if isinstance(b, pd.Series) else True)
        broken = pd.Series(False, index=df.index)
        broken[known] = ~compare(a[known], b[known] if isinstance(b, pd.Series) else b)
        label = f"{left} {operator} {right}"
    broken = broken.to_numpy(dtype=bool)
    if action == "remove":
        out = df[~broken]
    else:
        out = df.copy()
        out[f"rule_broken_{left}".replace(", ", "_")] = broken.astype(int)
    out.attrs["note"] = f"{int(broken.sum())} rows break the rule {label}"
    return out


def fuzzy_duplicates(df, columns=None, similarity=90):
    """Drop rows whose key text is nearly the same as an earlier row's."""
    chosen = required(df, columns)
    if len(df) > 20000:
        raise ValueError("near-duplicate search is limited to 20,000 rows")
    seen, keep = {}, []
    for row in df[chosen].itertuples(index=False, name=None):
        key = " ".join(str(v) for v in row if pd.notna(v)).casefold().strip()
        bucket = seen.setdefault(key[:1], [])  # only compare text starting alike
        duplicate = bool(key) and bool(difflib.get_close_matches(key, bucket, n=1, cutoff=similarity / 100))
        keep.append(not duplicate)
        if not duplicate:
            bucket.append(key)
    return df[np.array(keep, dtype=bool)]


def remove_duplicates_by(df, columns=None, keep="first"):
    return df.drop_duplicates(subset=required(df, columns), keep=False if keep == "none" else keep)
