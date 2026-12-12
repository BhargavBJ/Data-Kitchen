"""Find out what a table contains and suggest cleaning steps (name -> settings) for it."""
from algortihms.common import is_number, is_text
from algortihms.text import MISSING_TOKENS
from algortihms.types import looks_boolean, looks_like_dates, looks_numeric

MAX_FILL_SHARE = 0.3


def _clean_strings(series):
    values = series[series.map(lambda v: isinstance(v, str))].astype(str)
    return values, values[~values.str.strip().str.casefold().isin(MISSING_TOKENS)]


def profile(df):
    columns, found = [], set()
    for position, name in enumerate(df.columns):
        series = df.iloc[:, position]
        present = series.dropna()
        if is_number(series):
            kind = "number"
        elif is_text(series):
            values, real = _clean_strings(series)
            if len(real) < len(values):
                found.add("missing_tokens")
            if (values != values.map(lambda v: " ".join(v.split()))).any():
                found.add("trim_whitespace")
            if looks_boolean(real):
                kind, step = "yes/no", "fix_booleans"
            elif looks_like_dates(real, 0.8):
                kind, step = "date", "fix_dates"
            elif looks_numeric(real, 0.8):
                kind, step = "number as text", "fix_numbers"
            else:
                kind, step = ("category" if real.nunique() <= max(20, len(df) * 0.05) else "text"), None
                distinct = real.drop_duplicates()
                if kind == "category" and distinct.map(lambda v: " ".join(v.split()).casefold()).duplicated().any():
                    found.add("unify_categories")
            if step:
                found.add(step)
        else:
            kind = str(series.dtype)
        columns.append({
            "name": str(name),
            "type": kind,
            "missing": int(series.isna().sum()),
            "unique": int(present.astype(str).nunique()),
            "example": str(present.iloc[0])[:60] if len(present) else "",
        })

    if len(df) and df.shape[1]:
        if df.isna().all(axis=1).any():
            found.add("drop_rows_all")
        if df.isna().all(axis=0).any():
            found.add("drop_columns_all")
        if df.duplicated().any():
            found.add("remove_duplicates")
    suggested = {name: {} for name in found}
    for step, kinds in (("impute_median", ("number", "number as text")), ("impute_mode", ("category", "yes/no"))):
        # Only fill columns that are mostly complete: filling a largely empty one invents data.
        fill = []
        for position, column in enumerate(columns):
            if column["type"] not in kinds or "," in column["name"]:
                continue
            series = df.iloc[:, position]
            missing = series.isna()
            if is_text(series):
                missing |= series.map(lambda v: isinstance(v, str) and v.strip().casefold() in MISSING_TOKENS)
            if 0 < missing.mean() <= MAX_FILL_SHARE:
                fill.append(column["name"])
        if fill:
            suggested[step] = {"columns": ", ".join(fill)}
    return columns, suggested
