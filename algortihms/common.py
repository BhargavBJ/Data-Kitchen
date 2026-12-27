"""Helpers shared by the cleaning steps."""
import numpy as np
import pandas as pd

# Columns the app adds to organise training. "All columns" never includes them.
PROTECTED = ("split", "fold")
REFERENCE_ROWS = 5000


def _simple(name):
    return "".join(c for c in str(name).casefold() if c.isalnum())


def as_list(columns):
    if isinstance(columns, str):
        return [c.strip() for c in columns.split(",") if c.strip()]
    return list(columns or [])


def pick(df, columns=None, kind=None):
    """Columns a step should work on.

    `columns` is a list or comma separated string (empty means all). Names are matched
    exactly, then ignoring case and punctuation. `kind` keeps only "number" or "text" columns.
    """
    wanted_columns = as_list(columns)
    if wanted_columns:
        chosen = []
        for wanted in wanted_columns:
            matches = [c for c in df.columns if str(c) == wanted]
            matches = matches or [c for c in df.columns if _simple(c) == _simple(wanted)]
            if not matches:
                raise ValueError(f"No column named '{wanted}'")
            chosen.append(matches[0])
    else:
        chosen = [c for c in df.columns if c not in PROTECTED]

    if kind == "number":
        return [c for c in chosen if is_number(df[c])]
    if kind == "text":
        return [c for c in chosen if is_text(df[c])]
    return chosen


def required(df, columns, kind=None):
    if not as_list(columns):
        raise ValueError("enter the column names")
    return pick(df, columns, kind)


def one(df, column, what="column"):
    if not str(column).strip():
        raise ValueError(f"enter the {what} name")
    return pick(df, [str(column).strip()])[0]


def named(df, name):
    """The column saved as `name`, or None if this table does not have it."""
    return next((c for c in df.columns if str(c) == name), None)


def is_number(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def is_date(series):
    return pd.api.types.is_datetime64_any_dtype(series)


def is_text(series):
    if isinstance(series.dtype, pd.CategoricalDtype):
        return False
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def map_text(series, function):
    """Apply a function to the string values only, leaving everything else alone."""
    return series.map(lambda value: function(value) if isinstance(value, str) else value)


def native(value):
    """A value that can be written to JSON."""
    if value is None or (np.isscalar(value) and pd.isna(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        return native(value.item())
    if isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def as_key(series):
    """Values as text, so they match keys saved in a recipe."""
    return series.map(lambda v: str(v) if pd.notna(v) else None)


def training_rows(df):
    """The rows a step may learn from: the training split, if there is one."""
    if "split" in df.columns:
        rows = df[df["split"].astype(str) == "train"]
        if len(rows):
            return rows
    return df


class Learned:
    """A step that learns from the training rows, then applies that to every row.

    `fit(train, **settings)` returns a JSON-friendly state; `apply(df, state)` uses it.
    Keeping the two apart stops test rows leaking into training, and lets a saved
    recipe treat new data exactly as it treated the old.
    """

    def __init__(self, fit, apply):
        self.fit, self.apply = fit, apply

    def __call__(self, df, **settings):
        return self.apply(df, self.fit(training_rows(df), **settings))


def fill_values(df, values):
    """Fill the gaps of each named column with the value given for it."""
    out = df.copy()
    for name, value in values.items():
        column = named(out, name)
        if column is None or value is None or not out[column].isna().any():
            continue
        out[column] = put(out[column], out[column].isna(), value)
    return out


def put(series, mask, values):
    """`series` with `values` (one, or one per True in `mask`) placed where `mask` is True."""
    mask = mask.to_numpy()
    values = list(values) if isinstance(values, (list, np.ndarray, pd.Series, pd.api.extensions.ExtensionArray)) else [values] * int(mask.sum())
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = series.astype(object)
    elif is_date(series):
        values = [pd.to_datetime(v) if v is not None else pd.NaT for v in values]
    elif pd.api.types.is_bool_dtype(series):
        values = [v if v is None or pd.isna(v) else str(v).strip().lower() in ("true", "1", "1.0", "yes") for v in values]
    elif is_number(series):
        numbers = pd.to_numeric(pd.Series(values, dtype=object), errors="coerce")
        if pd.api.types.is_integer_dtype(series) and not (numbers.dropna() % 1 == 0).all():
            series = series.astype(float)
        elif pd.api.types.is_integer_dtype(series):
            numbers = numbers.astype("Int64")
            series = series.astype("Int64")
        values = list(numbers)
    out = series.copy()
    try:
        out.iloc[mask] = values
    except (TypeError, ValueError):  # e.g. a word going into a number column
        out = out.astype(object)
        out.iloc[mask] = values
    return out
