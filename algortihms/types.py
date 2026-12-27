import re
import warnings

import numpy as np
import pandas as pd

from algortihms.common import is_date, is_number, is_text, one, pick, required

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


def convert_type(df, columns=None, to="text"):
    out = df.copy()
    for column in required(out, columns):
        series = out[column]
        if to == "text":
            out[column] = series.astype("string").astype(object).where(series.notna(), None)
        elif to == "category":
            out[column] = series.astype("category")
        elif to == "number":
            out[column] = series.astype(float) if is_number(series) else fix_numbers(out[[column]], ratio=0)[column]
        elif to == "date":
            out[column] = pd.to_datetime(series, errors="coerce", format="mixed")
        elif to == "boolean":
            words = series.astype("string").str.strip().str.lower().str.replace(r"\.0$", "", regex=True)
            out[column] = words.map(lambda w: True if w in TRUE_WORDS | {"1"} else False if w in FALSE_WORDS | {"0"} else pd.NA,
                                    na_action="ignore").astype("boolean")
        else:
            raise ValueError("unknown type")
    return out


def format_dates(df, columns=None, pattern="%Y-%m-%d"):
    out = df.copy()
    for column in pick(out, columns):
        if is_date(out[column]):
            out[column] = out[column].dt.strftime(pattern)
    return out


def _as_dates(series):
    if is_date(series):
        return series
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(series, format="mixed", errors="coerce")


def time_zone(df, columns=None, from_zone="UTC", to_zone="Asia/Kolkata"):
    out = df.copy()
    for column in pick(out, columns):
        if not is_date(out[column]):
            continue
        dates = out[column]
        try:
            if dates.dt.tz is None:
                dates = dates.dt.tz_localize(from_zone.strip(), ambiguous="NaT", nonexistent="NaT")
            out[column] = dates.dt.tz_convert(to_zone.strip()).dt.tz_localize(None)
        except (KeyError, LookupError):
            raise ValueError("unknown time zone; use names such as UTC, Asia/Kolkata, Europe/London") from None
    return out


def unix_dates(df, columns=None, unit="seconds"):
    """1700000000 -> 2023-11-14 22:13:20"""
    out = df.copy()
    code = {"seconds": "s", "milliseconds": "ms"}[unit]
    for column in required(out, columns):
        numbers = pd.to_numeric(out[column], errors="coerce")
        out[column] = pd.to_datetime(numbers, unit=code, errors="coerce")
    return out


def excel_dates(df, columns=None):
    """Spreadsheet day numbers: 44562 -> 2022-01-01."""
    out = df.copy()
    for column in required(out, columns):
        numbers = pd.to_numeric(out[column], errors="coerce")
        numbers = numbers.where((numbers > 0) & (numbers < 200000))
        dates = pd.to_datetime("1899-12-30") + pd.to_timedelta(numbers, unit="D")
        out[column] = dates.dt.round("s")
    return out


DURATION = re.compile(r"(\d+(?:\.\d+)?)\s*(weeks?|w|days?|d|hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\b", re.IGNORECASE)
SECONDS = {"w": 604800, "d": 86400, "h": 3600, "m": 60, "s": 1}


def _seconds(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if re.fullmatch(r"\d+(:\d{1,2}){1,2}(\.\d+)?", text):
        parts = [float(p) for p in text.split(":")]
        parts += [0] * (3 - len(parts))  # 1:30 is an hour and a half
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    found = DURATION.findall(text)
    if not found or DURATION.sub("", text).strip(" ,and"):
        return np.nan
    return sum(float(number) * SECONDS[unit[0]] for number, unit in found)


def durations(df, columns=None, unit="minutes"):
    """'2h 30m' or '1:15:00' -> a number."""
    out = df.copy()
    size = {"seconds": 1, "minutes": 60, "hours": 3600, "days": 86400}[unit]
    for column in required(out, columns):
        out[column] = pd.Series([_seconds(v) / size for v in out[column]], index=out.index, dtype=float)
    return out


def date_difference(df, start="", end="", unit="days", name="difference"):
    if not str(start).strip() or not str(end).strip():
        return df
    gap = _as_dates(df[one(df, end, "end column")]) - _as_dates(df[one(df, start, "start column")])
    size = {"days": 86400, "hours": 3600, "minutes": 60, "years": 86400 * 365.2425}[unit]
    out = df.copy()
    out[name.strip() or "difference"] = gap.dt.total_seconds() / size
    return out


def age_from_date(df, column="", as_of=""):
    """Whole years between a birth date and today (or the date given)."""
    if not str(column).strip():
        return df
    name = one(df, column)
    born = _as_dates(df[name])
    when = pd.to_datetime(as_of) if str(as_of).strip() else pd.Timestamp.today().normalize()
    before = (born.dt.month > when.month) | ((born.dt.month == when.month) & (born.dt.day > when.day))
    out = df.copy()
    out[f"{name}_age"] = (when.year - born.dt.year - before.astype(int)).where(born.notna()).astype("Int64")
    return out


def downcast(df):
    """Use the smallest number types that hold the values, and categories for repeated text."""
    out = df.copy()
    before = df.memory_usage(deep=True).sum()
    for column in out.columns:
        series = out[column]
        if pd.api.types.is_bool_dtype(series):
            continue
        if pd.api.types.is_integer_dtype(series):
            out[column] = pd.to_numeric(series, downcast="integer")
        elif pd.api.types.is_float_dtype(series):
            small = series.astype("float32")
            if np.allclose(small, series, rtol=1e-6, atol=0, equal_nan=True):
                out[column] = small
        elif is_text(series) and len(series) > 20 and series.nunique() < len(series) / 10:
            out[column] = series.astype("category")
    out.attrs["note"] = f"Memory: {before / 1e6:.2f} MB to {out.memory_usage(deep=True).sum() / 1e6:.2f} MB"
    return out
