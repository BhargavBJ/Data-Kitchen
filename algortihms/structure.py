import numpy as np

from algortihms.common import pick


def remove_duplicates_by(df, columns=None, keep="first"):
    if not columns:
        raise ValueError("Duplicates by key: enter the key column names")
    return df.drop_duplicates(subset=pick(df, columns), keep=False if keep == "none" else keep)


def drop_columns(df, columns=None):
    if not columns:
        raise ValueError("Drop chosen columns: enter the column names")
    return df.drop(columns=pick(df, columns))


def drop_rows_missing_in(df, columns=None):
    if not columns:
        raise ValueError("Require values: enter the column names")
    return df.dropna(subset=pick(df, columns))


def drop_constant_columns(df):
    if len(df) < 2:
        return df
    return df.loc[:, [df[c].nunique(dropna=False) > 1 for c in df.columns]]


def drop_duplicate_columns(df):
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


def drop_correlated_columns(df, threshold=0.95):
    numbers = pick(df, kind="number")
    if len(numbers) < 2:
        return df
    matrix = df[numbers].corr().abs()
    upper = matrix.where(np.triu(np.ones(matrix.shape, dtype=bool), k=1))
    return df.drop(columns=[c for c in upper.columns if (upper[c] > threshold).any()])
