"""Helpers shared by the cleaning steps."""
import pandas as pd


def _simple(name):
    return "".join(c for c in str(name).casefold() if c.isalnum())


def pick(df, columns=None, kind=None):
    """Columns a step should work on.

    `columns` is a list or comma separated string (empty means all). Names are matched
    exactly, then ignoring case and punctuation. `kind` keeps only "number" or "text" columns.
    """
    if isinstance(columns, str):
        columns = [c.strip() for c in columns.split(",") if c.strip()]
    if columns:
        chosen = []
        for wanted in columns:
            matches = [c for c in df.columns if str(c) == wanted]
            matches = matches or [c for c in df.columns if _simple(c) == _simple(wanted)]
            if not matches:
                raise ValueError(f"No column named '{wanted}'")
            chosen.append(matches[0])
    else:
        chosen = list(df.columns)

    if kind == "number":
        return [c for c in chosen if is_number(df[c])]
    if kind == "text":
        return [c for c in chosen if is_text(df[c])]
    return chosen


def is_number(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def is_text(series):
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def map_text(series, function):
    """Apply a function to the string values only, leaving everything else alone."""
    return series.map(lambda value: function(value) if isinstance(value, str) else value)
