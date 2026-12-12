import pandas as pd

from algortihms.common import pick


def _bounds(series, factor):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    spread = q3 - q1
    return q1 - factor * spread, q3 + factor * spread


def remove_iqr(df, columns=None, factor=1.5):
    keep = pd.Series(True, index=range(len(df)))
    for column in pick(df, columns, "number"):
        low, high = _bounds(df[column], factor)
        values = df[column].reset_index(drop=True)
        keep &= values.between(low, high).fillna(True).astype(bool) | values.isna()
    return df[keep.to_numpy()]


def cap_iqr(df, columns=None, factor=1.5):
    out = df.copy()
    for column in pick(out, columns, "number"):
        if out[column].notna().any():
            out[column] = out[column].clip(*_bounds(out[column], factor))
    return out


def remove_zscore(df, columns=None, limit=3.0):
    keep = pd.Series(True, index=range(len(df)))
    for column in pick(df, columns, "number"):
        values = df[column].astype(float).reset_index(drop=True)
        deviation = values.std()
        if deviation > 0:
            keep &= ((values - values.mean()).abs() / deviation <= limit) | values.isna()
    return df[keep.to_numpy()]


def winsorize(df, columns=None, lower=1, upper=99):
    if not 0 <= lower < upper <= 100:
        raise ValueError("Percentiles must satisfy 0 <= lower < upper <= 100")
    out = df.copy()
    for column in pick(out, columns, "number"):
        if out[column].notna().any():
            out[column] = out[column].clip(out[column].quantile(lower / 100), out[column].quantile(upper / 100))
    return out


def out_of_range(df, columns=None, minimum="0", maximum=""):
    """Turn numbers outside the allowed range into missing values."""
    low = float(minimum) if str(minimum).strip() else None
    high = float(maximum) if str(maximum).strip() else None
    out = df.copy()
    for column in pick(out, columns, "number"):
        bad = pd.Series(False, index=out.index)
        if low is not None:
            bad |= (out[column] < low).fillna(False).astype(bool)
        if high is not None:
            bad |= (out[column] > high).fillna(False).astype(bool)
        out[column] = out[column].mask(bad)
    return out


def isolation_forest(df, columns=None, percent=5):
    numbers = [c for c in pick(df, columns, "number") if df[c].notna().any()]
    if not numbers or len(df) < 10:
        return df
    if not 0 < percent <= 50:
        raise ValueError("percent must be between 0 and 50")
    from sklearn.ensemble import IsolationForest

    values = df[numbers].astype(float)
    values = values.fillna(values.median())
    labels = IsolationForest(contamination=percent / 100, random_state=0).fit_predict(values)
    return df[labels == 1]
