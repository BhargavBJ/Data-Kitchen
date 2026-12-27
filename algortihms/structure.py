"""Columns and table shape."""
import re

import numpy as np
import pandas as pd

from algortihms.common import PROTECTED, is_number, map_text, one, pick, required
from algortihms.missing import dropped_columns

MAX_CELLS = 30_000_000


def drop_columns(df, columns=None):
    return df.drop(columns=required(df, columns))


def keep_columns(df, columns=None):
    chosen = required(df, columns)
    return df[chosen + [c for c in PROTECTED if c in df.columns and c not in chosen]]


def _constant(df):
    if len(df) < 2:
        return df
    return df.loc[:, [df[c].nunique(dropna=False) > 1 for c in df.columns]]


def _duplicated(df):
    if df.empty:
        return df
    keep, seen = [], []
    for position in range(df.shape[1]):
        series = df.iloc[:, position]
        duplicate = any(series.equals(df.iloc[:, other]) for other in seen)
        keep.append(not duplicate)
        if not duplicate:
            seen.append(position)
    return df.loc[:, keep]


def _identifiers(df):
    """Whole-number or text columns where every value is different."""
    if len(df) < 20:
        return df
    ids = [c for c in df.columns
           if df[c].nunique() == len(df) and not pd.api.types.is_float_dtype(df[c])
           and not pd.api.types.is_datetime64_any_dtype(df[c])]
    return df.drop(columns=ids)


drop_constant_columns = dropped_columns(_constant)
drop_duplicate_columns = dropped_columns(_duplicated)
drop_id_columns = dropped_columns(_identifiers)


def drop_pattern(df, pattern=""):
    """Drop columns whose names match, e.g. ^Unnamed."""
    if not pattern:
        return df
    try:
        compiled = re.compile(pattern, re.IGNORECASE)
    except re.error as error:
        raise ValueError(f"the pattern is not valid: {error}") from None
    return df.drop(columns=[c for c in df.columns if compiled.search(str(c)) and c not in PROTECTED])


def reorder_columns(df, columns=None):
    """The columns you name come first, in that order."""
    first = required(df, columns)
    return df[first + [c for c in df.columns if c not in first]]


def rename_columns(df, changes=""):
    """'old:new, other:better'"""
    mapping = {}
    for pair in filter(None, (p.strip() for p in changes.split(","))):
        old, separator, new = pair.partition(":")
        if not separator or not new.strip():
            raise ValueError("write renames as old:new, other:better")
        mapping[one(df, old)] = new.strip()
    out = df.rename(columns=mapping)
    if out.columns.duplicated().any():
        raise ValueError("two columns would end up with the same name")
    return out


def split_column(df, column="", separator=" "):
    if not str(column).strip() or not separator:
        return df
    name = one(df, column)
    parts = df[name].astype("string").str.split(separator, n=9, expand=True, regex=False)
    out = df.copy()
    for position in parts.columns:
        out[f"{name}_{position + 1}"] = parts[position].astype(object).where(parts[position].notna(), None)
    return out


def merge_columns(df, columns=None, separator=" ", name="merged"):
    chosen = required(df, columns)
    out = df.copy()
    out[name] = [separator.join(str(v) for v in row if pd.notna(v)) or None
                 for row in df[chosen].itertuples(index=False, name=None)]
    return out


def unpivot(df, columns=None, name="variable", value="value"):
    """Wide to long: the named columns become rows."""
    chosen = required(df, columns)
    if name == value or name in df.columns or value in df.columns:
        raise ValueError("choose two new column names that are not already used")
    if len(chosen) * len(df) > 2_000_000:
        raise ValueError("this would create more than 2 million rows")
    return df.melt(id_vars=[c for c in df.columns if c not in chosen], value_vars=chosen, var_name=name, value_name=value)


def pivot(df, index="", column="", value="", how="first"):
    """Long to wide: each value of `column` becomes its own column."""
    if not all(str(x).strip() for x in (index, column, value)):
        return df
    keys = required(df, index)
    spread, held = one(df, column), one(df, value, "value column")
    if spread == held or spread in keys or held in keys:
        raise ValueError("choose different columns for rows, new columns and values")
    if df[spread].nunique() > 500:
        raise ValueError("that column has more than 500 different values")
    table = df.pivot_table(index=keys, columns=spread, values=held, aggfunc=how, sort=False, dropna=False,
                           observed=True).dropna(how="all")
    table.columns = [f"{held}_{level}" for level in table.columns]
    return table.reset_index()


def summarise(df, group_by="", columns=None, how="sum"):
    """One row per group."""
    if not str(group_by).strip():
        return df
    keys = required(df, group_by)
    values = [c for c in pick(df, columns) if c not in keys]
    if how not in ("count", "nunique", "first", "last"):
        values = [c for c in values if is_number(df[c])]
    if not values:
        raise ValueError("there are no suitable columns to summarise")
    return df.groupby(keys, dropna=False, sort=False)[values].agg(how).reset_index()


def explode_column(df, column="", separator=";"):
    """'a; b; c' in one cell becomes three rows."""
    if not str(column).strip() or not separator:
        return df
    name = one(df, column)
    parts = map_text(df[name].astype(object), lambda v: [p.strip() for p in v.split(separator) if p.strip()] or None)
    if parts.map(lambda v: len(v) if isinstance(v, list) else 1).sum() > 2_000_000:
        raise ValueError("this would create more than 2 million rows")
    return df.assign(**{name: parts}).explode(name, ignore_index=True)


# ---------- using another file ----------

def _reference(references, table):
    references = references or {}
    if table not in references:
        raise ValueError("choose the other file: load it with your data, or add it as a reference file")
    return references[table]


def _keys(series):
    """Compare 7, 7.0 and '7' as the same key."""
    return series.map(lambda v: re.sub(r"\.0$", "", str(v).strip()).casefold() if pd.notna(v) else None)


def lookup(df, table="", key="", other_key="", columns=None, references=None):
    """Bring columns across from another file, matching on a key (like VLOOKUP)."""
    if not table or not str(key).strip():
        return df
    other = _reference(references, table)
    name = one(df, key, "key column")
    match = one(other, other_key or key, "key column in the other file")
    wanted = [c for c in pick(other, columns) if c != match]
    first = other.assign(__key=_keys(other[match])).dropna(subset=["__key"]).drop_duplicates("__key").set_index("__key")
    keys = _keys(df[name])
    out = df.copy()
    for column in wanted:
        label = str(column) if column not in out.columns else f"{column}_{str(table).rsplit('.', 1)[0]}"
        out[label] = keys.map(first[column])
    return out


def check_exists(df, table="", key="", other_key="", action="flag", references=None):
    """Are these IDs present in the other file?"""
    if not table or not str(key).strip():
        return df
    other = _reference(references, table)
    name = one(df, key, "key column")
    match = one(other, other_key or key, "key column in the other file")
    found = _keys(df[name]).isin(set(_keys(other[match]).dropna())).to_numpy(dtype=bool)
    df.attrs["note"] = f"{int((~found).sum())} rows have a {name} that is not in {table}"
    if action == "remove":
        out = df[found]
    else:
        out = df.copy()
        out[f"{name}_found"] = found.astype(int)
    out.attrs["note"] = df.attrs.pop("note")
    return out
