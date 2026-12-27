"""Untidy spreadsheet layouts and spreadsheet error codes."""
import re

import pandas as pd

from algortihms.common import is_text, map_text, pick

ERROR_CODES = {"#div/0!", "#value!", "#ref!", "#num!", "#name?", "#null!", "#n/a", "#spill!", "#calc!", "#error!"}
TOTAL = re.compile(r"^\s*(grand\s+total|sub[- ]?total|total|totals|sum|average|note|notes|source)\b", re.IGNORECASE)


def excel_errors(df, columns=None):
    """#DIV/0!, #REF! and friends become missing values."""
    out = df.copy()
    for column in pick(out, columns, "text"):
        out[column] = map_text(out[column], lambda v: None if v.strip().casefold() in ERROR_CODES else v)
        present = out[column].dropna()
        numbers = pd.to_numeric(present, errors="coerce")
        if len(present) and numbers.notna().all():  # the errors were all that kept it from being numbers
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def _unnamed(name):
    return str(name).startswith("Unnamed:") or not str(name).strip()


def _names(cells):
    names = []
    for position, cell in enumerate(cells):
        name = str(cell).strip() if pd.notna(cell) and str(cell).strip() else f"column_{position + 1}"
        unique, number = name, 2
        while unique in names:
            unique, number = f"{name}_{number}", number + 1
        names.append(unique)
    return names


def _retype(table):
    """Columns that became text only because the header was in the data."""
    for column in table.columns:
        series = table[column].infer_objects()
        if is_text(series):
            present = series.dropna()
            numbers = pd.to_numeric(present, errors="coerce")
            if len(present) and numbers.notna().all() and not present.astype(str).str.match(r"0\d").any():
                series = pd.to_numeric(series, errors="coerce")
        table[column] = series
    return table


def promote_header(df, row=0):
    """Use a data row as the column names. Row 0 means find it automatically."""
    if row < 0:
        raise ValueError("the row must be 0 or more")
    if row == 0:
        if not df.shape[1] or sum(_unnamed(c) for c in df.columns) < max(1, df.shape[1] / 2):
            return df  # the header looks fine already
        for position in range(min(len(df), 30)):
            cells = df.iloc[position]
            if cells.notna().mean() >= 0.8 and all(isinstance(v, str) for v in cells.dropna()):
                row = position + 1
                break
        else:
            return df
    if row > len(df):
        raise ValueError("there are not that many rows")
    table = df.iloc[int(row):].copy()
    table.columns = _names(df.iloc[int(row) - 1])
    return _retype(table.reset_index(drop=True))


def join_header_rows(df, rows=2):
    """A header spread over several rows (often with merged cells) becomes one."""
    extra = int(rows) - 1
    if extra < 1 or len(df) < extra:
        return df
    levels = [[None if _unnamed(c) else c for c in df.columns]]
    levels += [list(df.iloc[position]) for position in range(extra)]
    for level in levels[:-1]:  # a merged cell covers the blanks to its right
        for position in range(1, len(level)):
            if level[position] is None or pd.isna(level[position]):
                level[position] = level[position - 1]
    names = []
    for parts in zip(*levels):
        words = [str(p).strip() for p in parts if p is not None and pd.notna(p) and str(p).strip()]
        names.append(" ".join(dict.fromkeys(words)) or None)
    table = df.iloc[extra:].copy()
    table.columns = _names(names)
    return _retype(table.reset_index(drop=True))


def fill_merged(df, columns=None):
    """Merged cells arrive as one value followed by blanks: copy the value down."""
    out = df.copy()
    for column in pick(out, columns) if columns else pick(out, kind="text"):
        out[column] = out[column].ffill()
    return out


def drop_total_rows(df):
    """Totals, subtotals and footnotes, which are not records."""
    if df.empty:
        return df
    drop = df.isna().all(axis=1).to_numpy().copy()
    for position, cells in enumerate(df.itertuples(index=False, name=None)):
        first = next((v for v in cells if pd.notna(v)), None)
        if isinstance(first, str) and TOTAL.match(first):
            drop[position] = True
    return df[~drop]
