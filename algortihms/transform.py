import numpy as np
import pandas as pd

from algortihms.common import pick


def _scale(df, columns, function):
    out = df.copy()
    for column in pick(out, columns, "number"):
        out[column] = function(out[column].astype(float))
    return out


def min_max(df, columns=None):
    return _scale(df, columns, lambda s: (s - s.min()) / ((s.max() - s.min()) or 1))


def standardize(df, columns=None):
    return _scale(df, columns, lambda s: (s - s.mean()) / (s.std() or 1))


def robust_scale(df, columns=None):
    return _scale(df, columns, lambda s: (s - s.median()) / ((s.quantile(0.75) - s.quantile(0.25)) or 1))


def log_transform(df, columns=None):
    # Columns with negative values are left unchanged: the logarithm is undefined there.
    return _scale(df, columns, lambda s: s if (s < 0).any() else np.log1p(s))


def one_hot(df, columns=None, max_values=20):
    chosen = [c for c in pick(df, columns, "text") if 1 < df[c].nunique() <= max_values]
    return pd.get_dummies(df, columns=chosen, dtype=int) if chosen else df


def label_encode(df, columns=None):
    out = df.copy()
    for column in pick(out, columns, "text"):
        codes, _ = pd.factorize(out[column].astype("string"), sort=True)
        out[column] = pd.Series(codes, index=out.index).mask(codes < 0).astype("Int64")
    return out
