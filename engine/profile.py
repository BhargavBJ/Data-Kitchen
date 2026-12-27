"""Find out what a table contains and suggest cleaning steps (name -> settings) for it."""
from algortihms.common import is_number, is_text
from algortihms.excel import ERROR_CODES, _unnamed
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
            if values.str.strip().str.casefold().isin(ERROR_CODES - {"#n/a"}).any():
                found.add("excel_errors")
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

    if df.shape[1] > 1 and sum(_unnamed(c) for c in df.columns) >= df.shape[1] / 2:
        # Nothing else is worth suggesting until the columns have their real names.
        return columns, {"promote_header": {}, "drop_total_rows": {}}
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


def missing_together(df, limit=8):
    """Pairs of columns that tend to be empty on the same rows."""
    gaps = df.isna()
    counts = gaps.sum()
    holed = list(counts[(counts > 0) & (counts < len(df))].sort_values(ascending=False).index[:40])
    pairs = []
    for position, first in enumerate(holed):
        for second in holed[position + 1:]:
            both = int((gaps[first] & gaps[second]).sum())
            either = int((gaps[first] | gaps[second]).sum())
            if both >= 2 and both / either >= 0.3:
                pairs.append({"columns": [str(first), str(second)], "rows": both, "overlap": round(100 * both / either)})
    return sorted(pairs, key=lambda p: (-p["overlap"], -p["rows"]))[:limit]
