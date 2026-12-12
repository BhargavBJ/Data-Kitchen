import re
import warnings

import pandas as pd

from algortihms.common import pick

DATE_LIKE = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|[A-Za-z]{3,9}\.? \d{1,2},? \d{4}|\d{1,2}[- ][A-Za-z]{3,9}[- ]\d{2,4}")
TRUE_WORDS = {"yes", "true", "y", "t"}
FALSE_WORDS = {"no", "false", "n", "f"}


def _strings(series):
    return series.dropna().astype(str).str.strip()


def parse_numbers(series):
    """'$1,200' -> 1200.0, '45%' -> 45.0. Anything else becomes missing."""
    cleaned = series.astype("string").str.strip().str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    cleaned = cleaned.str.replace(r"[$€£₹¥,%\s]", "", regex=True)
    numbers = pd.to_numeric(cleaned.astype(object).where(cleaned.notna(), None), errors="coerce")
    return numbers


def looks_numeric(series, ratio):
    values = _strings(series)
    if values.empty or values.str.match(r"0\d").any():  # leading zeros: codes, not amounts
        return False
    return parse_numbers(values).notna().mean() >= ratio


def looks_like_dates(series, ratio):
    values = _strings(series)
    return not values.empty and values.str.contains(DATE_LIKE).mean() >= ratio


def looks_boolean(series):
    words = set(_strings(series).str.lower())
    return bool(words) and words <= TRUE_WORDS | FALSE_WORDS


def fix_numbers(df, columns=None, ratio=80):
    out = df.copy()
    for column in pick(out, columns, "text"):
        if looks_numeric(out[column], ratio / 100):
            out[column] = parse_numbers(out[column])
    return out


def fix_dates(df, columns=None, day_first="no", ratio=80):
    out = df.copy()
    for column in pick(out, columns, "text"):
        if not looks_like_dates(out[column], ratio / 100):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[column] = pd.to_datetime(out[column], format="mixed", dayfirst=day_first == "yes", errors="coerce", utc=False)
    return out


def fix_booleans(df, columns=None):
    out = df.copy()
    for column in pick(out, columns, "text"):
        if looks_boolean(out[column]):
            words = out[column].astype("string").str.strip().str.lower()
            out[column] = words.map(lambda w: w in TRUE_WORDS, na_action="ignore").astype("boolean")
    return out


def round_numbers(df, columns=None, decimals=2):
    out = df.copy()
    for column in pick(out, columns, "number"):
        out[column] = out[column].round(int(decimals))
    return out


def date_parts(df, columns=None):
    """Add year, month, day and weekday columns for each date column."""
    out = df.copy()
    for column in pick(out, columns):
        if not pd.api.types.is_datetime64_any_dtype(out[column]):
            continue
        for part in ("year", "month", "day", "dayofweek"):
            out[f"{column}_{part}"] = getattr(out[column].dt, part).astype("Int64")
    return out
