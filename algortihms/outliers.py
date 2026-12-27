"""Steps that find, remove, cap or flag unusual values."""
import numpy as np
import pandas as pd

from algortihms.common import (REFERENCE_ROWS, Learned, as_key, named, native, one, pick)


# ---------- per column limits ----------

def _limits(series, method, factor):
    """(low, high) outside which a value is unusual, or None if that cannot be judged."""
    values = series.dropna().astype(float)
    if len(values) < 2:
        return None
    if method == "iqr":
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        return q1 - factor * (q3 - q1), q3 + factor * (q3 - q1)
    if method == "zscore":
        spread = values.std()
        return (values.mean() - factor * spread, values.mean() + factor * spread) if spread > 0 else None
    if method == "mad":  # based on the median, so less swayed by the outliers themselves
        median = values.median()
        spread = (values - median).abs().median()
        return (median - factor * spread / 0.6745, median + factor * spread / 0.6745) if spread > 0 else None
    raise ValueError("unknown method")


def _outside(series, limits):
    numbers = pd.to_numeric(series, errors="coerce").astype(float)
    return ((numbers < limits[0]) | (numbers > limits[1])).fillna(False).to_numpy(dtype=bool)


def _bounds_fit(method, default_factor):
    def fit(train, columns=None, factor=None, limit=None):
        strength = factor if factor is not None else limit if limit is not None else default_factor
        found = {}
        for column in pick(train, columns, "number"):
            limits = _limits(train[column], method, float(strength))
            if limits:
                found[str(column)] = [native(limits[0]), native(limits[1])]
        return {"limits": found}

    return fit


def _remove_apply(df, state):
    keep = np.ones(len(df), dtype=bool)
    for name, limits in state["limits"].items():
        column = named(df, name)
        if column is not None:
            keep &= ~_outside(df[column], limits)
    return df[keep]


def _cap_apply(df, state):
    out = df.copy()
    for name, limits in state["limits"].items():
        column = named(out, name)
        if column is None or not _outside(out[column], limits).any():
            continue
        values = out[column]
        if pd.api.types.is_integer_dtype(values) and not all(float(x).is_integer() for x in limits):
            values = values.astype(float)
        out[column] = values.clip(limits[0], limits[1])
    return out


remove_iqr = Learned(_bounds_fit("iqr", 1.5), _remove_apply)
cap_iqr = Learned(_bounds_fit("iqr", 1.5), _cap_apply)
remove_zscore = Learned(_bounds_fit("zscore", 3.0), _remove_apply)
remove_mad = Learned(_bounds_fit("mad", 3.5), _remove_apply)


def _percentile_fit(train, columns=None, lower=1, upper=99):
    if not 0 <= lower < upper <= 100:
        raise ValueError("Percentiles must satisfy 0 <= lower < upper <= 100")
    found = {}
    for column in pick(train, columns, "number"):
        values = train[column].dropna().astype(float)
        if len(values):
            found[str(column)] = [native(values.quantile(lower / 100)), native(values.quantile(upper / 100))]
    return {"limits": found}


winsorize = Learned(_percentile_fit, _cap_apply)
trim_percentile = Learned(_percentile_fit, _remove_apply)


def _flag_fit(train, columns=None, method="iqr", factor=1.5):
    return _bounds_fit(method, factor)(train, columns, factor)


def _flag_apply(df, state):
    out = df.copy()
    for name, limits in state["limits"].items():
        column = named(df, name)
        if column is not None:
            out[f"{column}_outlier"] = _outside(df[column], limits).astype(int)
    return out


flag_outliers = Learned(_flag_fit, _flag_apply)


def _grubbs_fit(train, columns=None, significance=0.05):
    """Grubbs' test: take away the most extreme value while it is improbably far out."""
    from scipy import stats

    found = {}
    for column in pick(train, columns, "number"):
        values = np.sort(train[column].dropna().astype(float).to_numpy())
        removed = False
        for _ in range(min(len(values), 500)):
            count, spread = len(values), values.std(ddof=1) if len(values) > 2 else 0
            if count < 7 or spread == 0:
                break
            distances = np.abs(values - values.mean())
            worst = int(distances.argmax())
            t = stats.t.ppf(1 - significance / (2 * count), count - 2)
            critical = (count - 1) / np.sqrt(count) * np.sqrt(t ** 2 / (count - 2 + t ** 2))
            if distances[worst] / spread <= critical:
                break
            values, removed = np.delete(values, worst), True
        if removed:
            found[str(column)] = [native(values.min()), native(values.max())]
    return {"limits": found}


grubbs = Learned(_grubbs_fit, _remove_apply)


def _by_group_fit(train, columns=None, group_by="", method="iqr", factor=1.5, action="remove"):
    group = one(train, group_by, "group-by column")
    keys = as_key(train[group])
    found = {}
    for column in pick(train, columns, "number"):
        if column == group:
            continue
        limits = {key: _limits(part, method, factor) for key, part in train[column].groupby(keys)}
        found[str(column)] = {key: [native(l[0]), native(l[1])] for key, l in limits.items() if l}
    return {"group": str(group), "limits": found, "action": action}


def _by_group_apply(df, state):
    group = named(df, state["group"])
    if group is None:
        return df
    keys = as_key(df[group])
    keep = np.ones(len(df), dtype=bool)
    out = df.copy()
    for name, limits in state["limits"].items():
        column = named(df, name)
        if column is None:
            continue
        low = keys.map(lambda k: limits.get(k, [None, None])[0]).astype(float)
        high = keys.map(lambda k: limits.get(k, [None, None])[1]).astype(float)
        numbers = df[column].astype(float)
        bad = ((numbers < low) | (numbers > high)).fillna(False).to_numpy(dtype=bool)
        if state["action"] == "cap":
            out[column] = np.fmin(np.fmax(numbers, low.fillna(-np.inf)), high.fillna(np.inf)).where(numbers.notna())
        elif state["action"] == "flag":
            out[f"{column}_outlier"] = bad.astype(int)
        else:
            keep &= ~bad
    return out[keep]


group_outliers = Learned(_by_group_fit, _by_group_apply)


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


def hampel(df, columns=None, window=7, limit=3.0):
    """Time series: replace spikes with the median of their neighbours."""
    out = df.copy()
    for column in pick(out, columns, "number"):
        values = out[column].astype(float)
        rolled = values.rolling(int(window), center=True, min_periods=1)
        median = rolled.median()
        spread = (values - median).abs().rolling(int(window), center=True, min_periods=1).median()
        spikes = (values - median).abs() > limit * 1.4826 * spread
        spikes &= spread > 0
        if spikes.any():
            out[column] = values.mask(spikes, median)
    return out


# ---------- whole rows, judged by a model ----------

def _rows_fit(train, columns=None, action="remove", **settings):
    numbers = [c for c in pick(train, columns, "number") if train[c].notna().any()]
    values = train[numbers].astype(float)
    centre = values.median()
    values = values.fillna(centre)
    mean, spread = values.mean(), values.std().replace(0, 1).fillna(1)
    if len(values) > REFERENCE_ROWS:
        values = values.sample(REFERENCE_ROWS, random_state=0)
    return {"columns": [str(c) for c in numbers], "median": [native(v) for v in centre],
            "mean": [native(v) for v in mean], "std": [native(v) for v in spread],
            "reference": [[native(v) for v in row] for row in ((values - mean) / spread).to_numpy()],
            "action": action, **settings}


def _scaled(df, state):
    result = np.empty((len(df), len(state["columns"])))
    for index, name in enumerate(state["columns"]):
        column = named(df, name)
        values = pd.to_numeric(df[column], errors="coerce").astype(float) if column is not None else \
            pd.Series(np.nan, index=df.index)
        result[:, index] = (values.fillna(state["median"][index]) - state["mean"][index]) / state["std"][index]
    return result


def _row_step(judge, minimum_rows=10):
    """judge(reference, rows, state) -> True for each row that is unusual."""
    def apply(df, state):
        reference = np.array(state["reference"], dtype=float)
        if not state["columns"] or len(reference) < minimum_rows or not len(df):
            return df
        bad = judge(reference, _scaled(df, state), state)
        if state["action"] == "flag":
            out = df.copy()
            out["is_outlier"] = bad.astype(int)
            return out
        return df[~bad]

    return apply


def _check_percent(percent):
    if not 0 < percent <= 50:
        raise ValueError("percent must be between 0 and 50")
    return percent


def _isolation(reference, rows, state):
    from sklearn.ensemble import IsolationForest

    model = IsolationForest(contamination=state["percent"] / 100, random_state=0).fit(reference)
    return model.predict(rows) == -1


def _local(reference, rows, state):
    from sklearn.neighbors import LocalOutlierFactor

    neighbors = min(int(state["neighbors"]), len(reference) - 1)
    model = LocalOutlierFactor(n_neighbors=neighbors, novelty=True).fit(reference)
    return model.predict(rows) == -1


def _svm(reference, rows, state):
    from sklearn.svm import OneClassSVM

    model = OneClassSVM(nu=state["percent"] / 100, gamma="scale").fit(reference)
    return model.predict(rows) == -1


def _dbscan(reference, rows, state):
    """Unusual means not close to any point in a dense part of the training data."""
    from sklearn.cluster import DBSCAN
    from sklearn.neighbors import NearestNeighbors

    model = DBSCAN(eps=state["distance"], min_samples=int(state["samples"])).fit(reference)
    core = reference[model.core_sample_indices_]
    if not len(core):
        raise ValueError("no dense areas were found; raise the distance")
    nearest = NearestNeighbors(n_neighbors=1).fit(core).kneighbors(rows)[0][:, 0]
    return nearest > state["distance"]


def _mahalanobis(reference, rows, state):
    """Distance from the centre that allows for columns moving together (robust ellipse)."""
    from scipy import stats
    from sklearn.covariance import EmpiricalCovariance, MinCovDet

    enough = len(reference) > 5 * reference.shape[1]
    try:
        model = (MinCovDet(random_state=0) if enough else EmpiricalCovariance()).fit(reference)
    except ValueError:
        model = EmpiricalCovariance().fit(reference)
    return model.mahalanobis(rows) > stats.chi2.ppf(state["confidence"] / 100, reference.shape[1])


isolation_forest = Learned(
    lambda train, columns=None, percent=5, action="remove": _rows_fit(train, columns, action, percent=_check_percent(percent)),
    _row_step(_isolation))
local_outlier = Learned(
    lambda train, columns=None, neighbors=20, action="remove": _rows_fit(train, columns, action, neighbors=int(neighbors)),
    _row_step(_local, minimum_rows=21))
one_class_svm = Learned(
    lambda train, columns=None, percent=5, action="remove": _rows_fit(train, columns, action, percent=_check_percent(percent)),
    _row_step(_svm))
dbscan = Learned(
    lambda train, columns=None, distance=1.5, samples=5, action="remove":
        _rows_fit(train, columns, action, distance=float(distance), samples=int(samples)),
    _row_step(_dbscan))


def _ellipse_fit(train, columns=None, confidence=99.0, action="remove"):
    if not 50 <= confidence < 100:
        raise ValueError("confidence must be between 50 and 99.999")
    return _rows_fit(train, columns, action, confidence=float(confidence))


mahalanobis = Learned(_ellipse_fit, _row_step(_mahalanobis))
