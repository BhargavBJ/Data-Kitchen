"""Rules a value must follow, and checks that report on the state of the data."""
import re
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from algortihms.common import as_key, is_date, is_number, is_text, native, one, pick, required
from algortihms.standardise import KINDS

RULES = ("is missing", "is a repeat of another value", "is outside a range", "is not above zero", "is negative", "is not a whole number",
         "does not match a pattern", "is not in a list", "is shorter than", "is longer than", "is not a valid email", "is not a valid web address",
         "is a date in the future", "is a date before a given date", "is a date before another column", "is lower than the row above",
         "leaves a gap in the sequence", "fails the card-number check", "fails the ISBN check", "fails the IBAN check",
         "has spaces at the ends", "contains digits", "contains letters", "contains non-ASCII characters", "looks like a placeholder",
         "is one character repeated", "is a rare category", "breaks a dependency on another column", "differs from the same value in other cases",
         "is a different type from most values", "is not a multiple of", "has more decimals than", "is not a valid colour",
         "is not a valid time of day", "is not a valid IP address", "is not a valid UUID")
PLACEHOLDERS = {"test", "testing", "asdf", "qwerty", "xxx", "xxxx", "abc", "abcd", "abc123", "foo", "bar", "lorem", "ipsum", "dummy", "sample",
                "temp", "tbd", "tba", "123456", "12345", "1234", "000000", "111111", "none", "n/a", "na", "null", "undefined", "unknown", "todo"}


def _fits(kind, value):
    """True when the value is a valid example of the kind."""
    return isinstance(value, str) and KINDS[kind](value, day_first=False) is not None


def _number(text):
    try:
        return float(str(text).strip())
    except ValueError:
        raise ValueError(f"write a number in the rule detail, not {str(text)!r}") from None


def _numbers_in(text, count=2):
    found = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", str(text))]
    if len(found) != count:
        raise ValueError(f"write {count} numbers, e.g. 0, 100")
    return found


def _violations(df, column, rule, value):
    """True for each row whose value in `column` breaks the rule."""
    series = df[column]
    present = series.notna()
    text = series.astype("string")
    numbers = pd.to_numeric(series, errors="coerce") if not is_date(series) else pd.Series(np.nan, index=series.index)
    items = [i.strip() for i in str(value).split(",") if i.strip()]
    if rule == "is missing":
        bad = ~present
    elif rule == "is a repeat of another value":
        bad = series.duplicated(keep="first") & present
    elif rule == "is outside a range":
        low, high = _numbers_in(value)
        bad = ((numbers < low) | (numbers > high)) & present
    elif rule == "is not above zero":
        bad = (numbers <= 0) & present
    elif rule == "is negative":
        bad = (numbers < 0) & present
    elif rule == "is not a whole number":
        bad = (numbers.notna()) & (numbers % 1 != 0)
    elif rule == "does not match a pattern":
        try:
            pattern = re.compile(str(value))
        except re.error as error:
            raise ValueError(f"the pattern is not valid: {error}") from None
        bad = present & ~text.map(lambda v: bool(pattern.fullmatch(v)) if isinstance(v, str) else False).astype(bool)
    elif rule == "is not in a list":
        allowed = {i.casefold() for i in items}
        bad = present & ~text.str.strip().str.casefold().isin(allowed)
    elif rule == "is shorter than":
        bad = present & (text.str.len() < _number(value))
    elif rule == "is longer than":
        bad = present & (text.str.len() > _number(value))
    elif rule == "is not a valid email":
        bad = present & ~text.map(lambda v: bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", v)) if isinstance(v, str) else False).astype(bool)
    elif rule == "is not a valid web address":
        def good(v):
            try:
                parts = urlsplit(str(v))
            except ValueError:
                return False
            return parts.scheme in ("http", "https", "ftp") and "." in (parts.hostname or "")

        bad = present & ~text.map(good).astype(bool)
    elif rule == "is a date in the future":
        dates = series if is_date(series) else pd.to_datetime(series, errors="coerce", format="mixed")
        bad = dates > pd.Timestamp.now(tz=dates.dt.tz)
    elif rule == "is a date before a given date":
        dates = series if is_date(series) else pd.to_datetime(series, errors="coerce", format="mixed")
        limit = pd.to_datetime(str(value), errors="coerce")
        if pd.isna(limit):
            raise ValueError("write the date, e.g. 2020-01-01")
        bad = dates < limit
    elif rule == "is a date before another column":
        other = df[one(df, str(value), "other column")]
        a = series if is_date(series) else pd.to_datetime(series, errors="coerce", format="mixed")
        b = other if is_date(other) else pd.to_datetime(other, errors="coerce", format="mixed")
        bad = a < b
    elif rule == "is lower than the row above":
        bad = numbers < numbers.cummax().shift(1)
    elif rule == "leaves a gap in the sequence":
        step = numbers.diff()
        bad = step > 1
    elif rule == "fails the card-number check":
        bad = present & ~text.map(lambda v: _fits("credit-card-number", v)).astype(bool)
    elif rule == "fails the ISBN check":
        bad = present & ~text.map(lambda v: _fits("isbn-13", v)).astype(bool)
    elif rule == "fails the IBAN check":
        bad = present & ~text.map(lambda v: _fits("iban", v)).astype(bool)
    elif rule == "has spaces at the ends":
        bad = present & (text != text.str.strip())
    elif rule == "contains digits":
        bad = present & text.str.contains(r"\d", regex=True).fillna(False)
    elif rule == "contains letters":
        bad = present & text.str.contains(r"[^\W\d_]", regex=True).fillna(False)
    elif rule == "contains non-ASCII characters":
        bad = present & text.map(lambda v: not v.isascii() if isinstance(v, str) else False).astype(bool)
    elif rule == "looks like a placeholder":
        bad = present & text.str.strip().str.casefold().isin(PLACEHOLDERS)
    elif rule == "is one character repeated":
        bad = present & text.map(lambda v: len(v) > 2 and len(set(v)) == 1 if isinstance(v, str) else False).astype(bool)
    elif rule == "is a rare category":
        share = as_key(series).map(as_key(series).value_counts(normalize=True))
        bad = present & (share < _number(value or 1) / 100)
    elif rule == "breaks a dependency on another column":
        determinant = df[one(df, str(value), "determinant column")]
        keys = as_key(determinant)
        majority = series.groupby(keys).agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
        expected = keys.map(majority)
        bad = present & keys.notna() & (as_key(series) != as_key(expected))
    elif rule == "differs from the same value in other cases":
        folded = text.str.strip().str.casefold()
        variants = text.groupby(folded).transform("nunique")
        bad = present & (variants > 1)
    elif rule == "is a different type from most values":
        kinds = series.map(lambda v: type(v).__name__ if pd.notna(v) else None)
        bad = present & (kinds != kinds.mode().iloc[0]) if kinds.notna().any() else present & False
    elif rule == "is not a multiple of":
        divisor = _number(value)
        if divisor == 0:
            raise ValueError("enter a number other than zero")
        bad = numbers.notna() & (np.abs(numbers / divisor - np.round(numbers / divisor)) > 1e-9)
    elif rule == "has more decimals than":
        limit = int(_number(value or 2))
        if is_number(series):
            bad = numbers.notna() & ((numbers - numbers.round(limit)).abs() > 1e-9)
        else:
            bad = present & text.map(lambda v: len(v.split(".")[1]) > limit if isinstance(v, str) and "." in v else False).astype(bool)
    elif rule == "is not a valid colour":
        bad = present & ~text.map(lambda v: _fits("colour-hex", v)).astype(bool)
    elif rule == "is not a valid time of day":
        bad = present & ~text.map(lambda v: _fits("time-24-hour", v)).astype(bool)
    elif rule == "is not a valid IP address":
        bad = present & ~text.map(lambda v: _fits("ip-address-short", v)).astype(bool)
    else:  # is not a valid UUID
        bad = present & ~text.map(lambda v: _fits("uuid", v)).astype(bool)
    return np.asarray(bad.fillna(False), dtype=bool)


def check_rule(df, columns=None, rule="is missing", value="", action="flag"):
    """Find the values that break a rule, then flag them, blank them, remove their rows or just count them."""
    if rule not in RULES:
        raise ValueError("unknown rule")
    if action not in ("flag", "blank", "remove", "count only"):
        raise ValueError("unknown action")
    out = df.copy()
    keep = np.ones(len(df), dtype=bool)
    counts = {}
    for column in required(df, columns) if columns else []:
        bad = _violations(df, column, rule, value)
        counts[str(column)] = int(bad.sum())
        if action == "flag":
            out[f"{column}_breaks_rule"] = bad.astype(int)
        elif action == "blank":
            out[column] = out[column].mask(bad)
        elif action == "remove":
            keep &= ~bad
    out = out[keep]
    out.attrs["note"] = f"{rule}: " + ", ".join(f"{name} {count}" for name, count in counts.items()) if counts else ""
    if not counts:
        out.attrs.pop("note", None)
    return out


# ---------- checks that report on the whole table ----------

CHECKS = ("missing values", "constant columns", "columns that look like IDs", "mixed types in a column", "dominant value", "Benford's law",
          "skewed columns", "strongly related column pairs", "class balance", "repeated rows", "date range and gaps", "case and spacing problems",
          "values that are probably typos", "drift between training and test", "columns with negative values", "text that looks numeric",
          "very rare categories", "outlier counts")


def _benford(series):
    values = pd.to_numeric(series, errors="coerce").abs().dropna()
    values = values[values > 0]
    if len(values) < 100:
        return None
    first = values.map(lambda v: int(str(f"{v:.15e}")[0]))
    expected = np.log10(1 + 1 / np.arange(1, 10))
    observed = np.bincount(first, minlength=10)[1:] / len(first)
    return float(np.abs(observed - expected).sum() / 2)


def _psi(a, b, bins=10):
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pa = np.histogram(a, edges)[0] / len(a) + 1e-4
    pb = np.histogram(b, edges)[0] / len(b) + 1e-4
    return float(((pb - pa) * np.log(pb / pa)).sum())


def data_check(df, check="missing values", target="", limit=0.9):
    """Look at the data and say what is wrong with it, without changing anything."""
    if check not in CHECKS:
        raise ValueError("unknown check")
    columns = pick(df)
    lines = []
    if check == "missing values":
        share = df[columns].isna().mean().sort_values(ascending=False)
        lines = [f"{c}: {v:.0%} missing" for c, v in share.items() if v > 0][:15] or ["nothing is missing"]
    elif check == "constant columns":
        lines = [f"{c} is always {native(df[c].dropna().iloc[0])!r}" for c in columns if df[c].nunique(dropna=True) == 1][:15] or ["no constant columns"]
    elif check == "columns that look like IDs":
        lines = [f"{c} (all {len(df)} different)" for c in columns if len(df) > 20 and df[c].nunique() == df[c].notna().sum() and (not is_number(df[c]) or df[c].is_monotonic_increasing or df[c].nunique() > 0.99 * len(df))][:15] or ["no ID-like columns"]
    elif check == "mixed types in a column":
        for c in columns:
            kinds = df[c].dropna().map(lambda v: type(v).__name__).value_counts()
            if len(kinds) > 1:
                lines.append(f"{c}: " + ", ".join(f"{k} {n}" for k, n in kinds.items()))
        lines = lines[:15] or ["each column has one type"]
    elif check == "dominant value":
        for c in columns:
            top = df[c].value_counts(normalize=True, dropna=True)
            if len(top) and top.iloc[0] >= limit and len(df) > 20:
                lines.append(f"{c}: {top.index[0]!r} makes up {top.iloc[0]:.0%}")
        lines = lines[:15] or [f"no value makes up {limit:.0%} of a column"]
    elif check == "Benford's law":
        for c in pick(df, kind="number"):
            gap = _benford(df[c])
            if gap is not None:
                lines.append(f"{c}: {gap:.2f} away from Benford's law" + (" (looks unnatural)" if gap > 0.15 else ""))
        lines = lines[:15] or ["needs a number column with at least 100 positive values"]
    elif check == "skewed columns":
        for c in pick(df, kind="number"):
            skew = df[c].dropna().astype(float).skew()
            if abs(skew) > 1:
                lines.append(f"{c}: skew {skew:.1f}")
        lines = lines[:15] or ["no strongly skewed columns"]
    elif check == "strongly related column pairs":
        numbers = pick(df, kind="number")
        if len(numbers) > 1:
            corr = df[numbers].astype(float).corr().abs()
            for i, a in enumerate(numbers):
                for b in numbers[i + 1:]:
                    if corr.loc[a, b] >= limit:
                        lines.append(f"{a} and {b}: {corr.loc[a, b]:.2f}")
        lines = lines[:15] or [f"no pair is related at {limit:.2f} or more"]
    elif check == "class balance":
        counts = df[one(df, target, "target column")].value_counts(normalize=True)
        lines = [f"{k!r}: {v:.1%}" for k, v in counts.head(12).items()] + ([f"smallest class is {counts.min():.1%}"] if len(counts) > 1 else [])
    elif check == "repeated rows":
        lines = [f"{int(df.duplicated().sum())} rows are exact repeats"]
    elif check == "date range and gaps":
        for c in columns:
            dates = df[c] if is_date(df[c]) else None
            if dates is None and is_text(df[c]):
                parsed = pd.to_datetime(df[c], errors="coerce", format="mixed")
                dates = parsed if parsed.notna().mean() > 0.8 else None
            if dates is not None and dates.notna().any():
                ordered = dates.dropna().sort_values()
                gap = ordered.diff().max()
                lines.append(f"{c}: {ordered.iloc[0].date()} to {ordered.iloc[-1].date()}, biggest gap {gap}")
        lines = lines[:15] or ["no date columns"]
    elif check == "case and spacing problems":
        for c in pick(df, kind="text"):
            text = df[c].dropna().astype(str)
            spaced = int((text != text.str.strip()).sum())
            cased = int(text.groupby(text.str.strip().str.casefold()).nunique().gt(1).sum())
            if spaced or cased:
                lines.append(f"{c}: {spaced} with spaces at the ends, {cased} values written in more than one case")
        lines = lines[:15] or ["no spacing or case problems"]
    elif check == "values that are probably typos":
        from algortihms.text import similar_groups

        for c in pick(df, kind="text"):
            if df[c].nunique() <= 500:
                groups = similar_groups(df[c], 88)
                if groups:
                    lines.append(f"{c}: " + "; ".join(" / ".join(v for v, _ in g["values"][:3]) for g in groups[:3]))
        lines = lines[:15] or ["no look-alike spellings"]
    elif check == "drift between training and test":
        if "split" not in df.columns:
            raise ValueError("add a train / test split first")
        train, test = df[df["split"].astype(str) == "train"], df[df["split"].astype(str) == "test"]
        if not len(test):
            raise ValueError("there are no test rows")
        for c in pick(df, kind="number"):
            a, b = train[c].dropna().astype(float).to_numpy(), test[c].dropna().astype(float).to_numpy()
            if len(a) > 10 and len(b) > 10:
                value = _psi(a, b)
                if value > 0.1:
                    lines.append(f"{c}: PSI {value:.2f}" + (" (large shift)" if value > 0.25 else " (some shift)"))
        lines = lines[:15] or ["train and test look alike (PSI under 0.1 everywhere)"]
    elif check == "columns with negative values":
        lines = [f"{c}: {int((df[c] < 0).sum())} negative" for c in pick(df, kind="number") if (df[c] < 0).any()][:15] or ["no negative numbers"]
    elif check == "text that looks numeric":
        for c in pick(df, kind="text"):
            share = pd.to_numeric(df[c].dropna().astype(str).str.replace(",", ""), errors="coerce").notna().mean() if df[c].notna().any() else 0
            if share >= 0.9:
                lines.append(f"{c}: {share:.0%} of values are numbers stored as text")
        lines = lines[:15] or ["no numbers stored as text"]
    elif check == "very rare categories":
        for c in pick(df, kind="text"):
            if df[c].nunique() <= 200:
                counts = df[c].value_counts()
                rare = int((counts < max(len(df) * 0.005, 2)).sum())
                if rare:
                    lines.append(f"{c}: {rare} categories on fewer than 0.5% of rows")
        lines = lines[:15] or ["no very rare categories"]
    else:  # outlier counts
        for c in pick(df, kind="number"):
            values = df[c].dropna().astype(float)
            if len(values) > 10:
                q1, q3 = values.quantile([0.25, 0.75])
                count = int(((values < q1 - 1.5 * (q3 - q1)) | (values > q3 + 1.5 * (q3 - q1))).sum())
                if count:
                    lines.append(f"{c}: {count} outside 1.5 box-widths")
        lines = lines[:15] or ["no outliers by the box rule"]
    out = df.copy()
    out.attrs["note"] = f"{check}: " + " | ".join(lines)
    return out
