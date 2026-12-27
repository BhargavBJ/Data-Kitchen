"""Steps for missing values."""
import numpy as np
import pandas as pd

from algortihms import common
from algortihms.common import (REFERENCE_ROWS, Learned, as_key, fill_values, is_date, is_number, is_text,
                               named, native, one, pick, put, required)


# ---------- one value per column ----------

def _statistic(function, numbers_only=False):
    def fit(train, columns=None):
        values = {}
        for column in pick(train, columns, "number" if numbers_only else None):
            present = train[column].dropna()
            if len(present):
                values[str(column)] = native(function(present))
        return {"values": values}

    return Learned(fit, lambda df, state: fill_values(df, state["values"]))


impute_mean = _statistic(lambda s: s.mean(), numbers_only=True)
impute_median = _statistic(lambda s: s.median(), numbers_only=True)
impute_mode = _statistic(lambda s: s.mode().iloc[0])


def _extreme_fit(train, columns=None, end="maximum"):
    values = {str(c): native(train[c].max() if end == "maximum" else train[c].min())
              for c in pick(train, columns, "number")}
    return {"values": values}


fill_extreme = Learned(_extreme_fit, lambda df, state: fill_values(df, state["values"]))


def _end_fit(train, columns=None, side="high", deviations=3.0):
    values = {}
    for column in pick(train, columns, "number"):
        numbers = train[column].astype(float)
        if numbers.notna().sum() > 1:
            sign = 1 if side == "high" else -1
            values[str(column)] = native(numbers.mean() + sign * deviations * numbers.std())
    return {"values": values}


end_of_distribution = Learned(_end_fit, lambda df, state: fill_values(df, state["values"]))


def fill_constant(df, columns=None, value="0"):
    out = df.copy()
    number = pd.to_numeric(value, errors="coerce")
    for column in pick(out, columns):
        if is_number(out[column]):
            if pd.notna(number) and out[column].isna().any():
                out[column] = put(out[column], out[column].isna(), number)
        elif (is_text(out[column]) or isinstance(out[column].dtype, pd.CategoricalDtype)) and out[column].isna().any():
            out[column] = put(out[column], out[column].isna(), value)
    return out


def missing_category(df, columns=None, label="Missing"):
    out = df.copy()
    for column in pick(out, columns):
        series = out[column]
        if (is_text(series) or isinstance(series.dtype, pd.CategoricalDtype)) and series.isna().any():
            out[column] = put(series, series.isna(), label)
    return out


def _group_fit(train, columns=None, group_by="", method="median"):
    group = one(train, group_by, "group-by column")
    keys = as_key(train[group])
    groups, fallback = {}, {}
    for column in pick(train, columns):
        if column == group or (method != "mode" and not is_number(train[column])):
            continue
        summarise = (lambda s: s.mode().iloc[0] if not s.mode().empty else None) if method == "mode" else \
            (lambda s: getattr(s.dropna(), method)() if s.notna().any() else None)
        present = train[column].dropna()
        if not len(present):
            continue
        fallback[str(column)] = native(summarise(present))
        groups[str(column)] = {key: native(summarise(part)) for key, part in train[column].groupby(keys)}
    return {"group": str(group), "groups": groups, "fallback": fallback}


def _group_apply(df, state):
    group = named(df, state["group"])
    if group is None:
        return df
    keys = as_key(df[group])
    out = df.copy()
    for name, found in state["groups"].items():
        column = named(out, name)
        if column is None:
            continue
        gaps = out[column].isna()
        if not gaps.any():
            continue
        values = [found.get(key) if found.get(key) is not None else state["fallback"][name] for key in keys[gaps]]
        out[column] = put(out[column], gaps, values)
    return out


group_impute = Learned(_group_fit, _group_apply)


def _random_fit(train, columns=None):
    random = np.random.default_rng(0)
    pools = {}
    for column in pick(train, columns):
        present = train[column].dropna()
        if len(present):
            take = random.choice(len(present), size=min(len(present), REFERENCE_ROWS), replace=False)
            pools[str(column)] = [native(v) for v in present.iloc[np.sort(take)]]
    return {"pools": pools}


def _random_apply(df, state):
    out = df.copy()
    random = np.random.default_rng(0)
    for name, pool in state["pools"].items():
        column = named(out, name)
        if column is None or not out[column].isna().any():
            continue
        gaps = out[column].isna()
        picks = random.integers(0, len(pool), int(gaps.sum()))
        out[column] = put(out[column], gaps, [pool[i] for i in picks])
    return out


random_impute = Learned(_random_fit, _random_apply)


# ---------- in row order ----------

def _ordered(series, method, order, times):
    numbers = series.astype(float)
    if numbers.notna().sum() < 2:
        return numbers
    if method == "time":
        if times is None:
            raise ValueError("choose a date column for time interpolation")
        indexed = pd.Series(numbers.to_numpy(), index=pd.DatetimeIndex(times))
        known = indexed.index.notna()
        filled = indexed[known].sort_index(kind="stable")
        filled = filled.interpolate(method="time", limit_direction="both")
        result = numbers.copy()
        positions = np.flatnonzero(known)[np.argsort(indexed.index[known].to_numpy(), kind="stable")]
        result.iloc[positions] = filled.to_numpy()
        return result
    plain = numbers.reset_index(drop=True)
    if method in ("spline", "polynomial"):
        if plain.notna().sum() <= int(order):
            return numbers
        filled = plain.interpolate(method=method, order=int(order)).interpolate(limit_direction="both")
    elif method == "nearest":
        filled = plain.interpolate(method="nearest").ffill().bfill()
    else:
        filled = plain.interpolate(limit_direction="both")
    return pd.Series(filled.to_numpy(), index=series.index)


def interpolate(df, columns=None, method="linear", order=2, time_column=""):
    out = df.copy()
    times = None
    if method == "time":
        name = one(out, time_column, "date column")
        times = pd.to_datetime(out[name], errors="coerce", format="mixed")
    for column in pick(out, columns, "number"):
        if out[column].isna().any():
            out[column] = _ordered(out[column], method, order, times)
    return out


def forward_fill(df, columns=None):
    out = df.copy()
    for column in pick(out, columns):
        out[column] = out[column].ffill()
    return out


def backward_fill(df, columns=None):
    out = df.copy()
    for column in pick(out, columns):
        out[column] = out[column].bfill()
    return out


def group_fill(df, columns=None, group_by="", method="forward"):
    """Forward fill, backward fill or interpolate, never crossing from one group to another."""
    group = one(df, group_by, "group-by column")
    out = df.copy()
    keys = df[group]
    for column in pick(out, columns, "number" if method == "interpolate" else None):
        if column == group or not out[column].isna().any():
            continue
        values = out[column].astype(float) if method == "interpolate" else out[column]
        grouped = values.groupby(keys, dropna=False)
        if method == "interpolate":
            out[column] = grouped.transform(lambda s: s.interpolate(limit_direction="both"))
        else:
            out[column] = grouped.ffill() if method == "forward" else grouped.bfill()
    return out


def rolling_fill(df, columns=None, window=5, statistic="mean"):
    """Fill from the values just before each gap."""
    out = df.copy()
    for column in pick(out, columns, "number"):
        if out[column].isna().any():
            numbers = out[column].astype(float)
            rolled = numbers.rolling(int(window), min_periods=1)
            estimate = (rolled.mean() if statistic == "mean" else rolled.median()).ffill()
            out[column] = numbers.fillna(estimate)
    return out


def seasonal_fill(df, columns=None, period=7):
    """Fill from the same point one period earlier (or later)."""
    period = int(period)
    if period < 1:
        raise ValueError("the period must be at least 1")
    out = df.copy()
    season = np.arange(len(out)) % period
    for column in pick(out, columns):
        if out[column].isna().any():
            out[column] = out[column].groupby(season).transform(lambda s: s.ffill().bfill())
    return out


# ---------- estimated from the other columns ----------

def _reference_fit(train, columns=None, numbers_only=False, **settings):
    """What a model needs to estimate gaps: a sample of training rows, as numbers."""
    targets = [c for c in pick(train, columns, "number" if numbers_only else None) if not is_date(train[c])]
    predictors = [c for c in pick(train) if is_number(train[c]) or (not numbers_only and train[c].nunique() <= 50)]
    used = [c for c in dict.fromkeys(predictors + targets)
            if train[c].notna().any() and (is_number(train[c]) or train[c].nunique() <= 200)]
    categories = {str(c): sorted({str(v) for v in train[c].dropna()}) for c in used if not is_number(train[c])}
    state = {"columns": [str(c) for c in used], "targets": [str(c) for c in targets if c in used],
             "categories": categories, **settings}
    sample = train[used]
    if len(sample) > REFERENCE_ROWS:
        sample = sample.sample(REFERENCE_ROWS, random_state=0)
    state["reference"] = [[native(v) for v in row] for row in _matrix(sample, state)]
    return state


def _matrix(df, state):
    result = np.full((len(df), len(state["columns"])), np.nan)
    for index, name in enumerate(state["columns"]):
        column = named(df, name)
        if column is None:
            continue
        if name in state["categories"]:
            codes = {value: code for code, value in enumerate(state["categories"][name])}
            result[:, index] = [codes.get(str(v), np.nan) if pd.notna(v) else np.nan for v in df[column]]
        else:
            result[:, index] = pd.to_numeric(df[column], errors="coerce").astype(float)
    return result


def _write(out, name, state, gaps, estimates):
    column = named(out, name)
    if name in state["categories"]:
        levels = state["categories"][name]
        values = [levels[int(np.clip(round(e), 0, len(levels) - 1))] for e in estimates]
    else:
        values = np.round(estimates, 10)
        if pd.api.types.is_integer_dtype(out[column]):
            values = np.rint(values)
    out[column] = put(out[column], gaps, list(values))


def _model_apply(df, state, regressor, classifier):
    """Estimate each target column from the others with a model trained on the reference rows."""
    if not state["reference"]:
        return df
    reference = np.array(state["reference"], dtype=float)
    medians = np.nan_to_num(np.array([np.median(c[~np.isnan(c)]) if (~np.isnan(c)).any() else 0 for c in reference.T]))
    current = _matrix(df, state)
    out = df.copy()
    for index, name in enumerate(state["columns"]):
        if name not in state["targets"] or named(out, name) is None:
            continue
        gaps = out[named(out, name)].isna()
        known = ~np.isnan(reference[:, index])
        model = classifier if name in state["categories"] else regressor
        others = [i for i in range(len(state["columns"])) if i != index]
        if not gaps.any() or model is None or not known.any() or not others:
            continue
        train_x = np.where(np.isnan(reference[:, others]), medians[others], reference[:, others])
        rows = current[gaps.to_numpy()][:, others]
        rows = np.where(np.isnan(rows), medians[others], rows)
        spread = train_x.std(axis=0)
        spread[spread == 0] = 1
        train_y = reference[known, index]
        if len(np.unique(train_y)) < 2:
            estimates = np.full(len(rows), train_y[0])
        else:
            fitted = model(int(known.sum())).fit(train_x[known] / spread, train_y)
            estimates = fitted.predict(rows / spread)
        _write(out, name, state, gaps, estimates)
    return out


def _regression_apply(df, state):
    from sklearn.linear_model import LinearRegression, LogisticRegression

    return _model_apply(df, state, lambda rows: LinearRegression(), lambda rows: LogisticRegression(max_iter=1000))


def _forest_apply(df, state):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    return _model_apply(df, state,
                        lambda rows: RandomForestRegressor(n_estimators=50, max_depth=12, random_state=0),
                        lambda rows: RandomForestClassifier(n_estimators=50, max_depth=12, random_state=0))


def _knn_category_apply(df, state):
    from sklearn.neighbors import KNeighborsClassifier

    return _model_apply(df, state, None, lambda rows: KNeighborsClassifier(min(int(state["neighbors"]), rows)))


def _hot_deck_apply(df, state):
    """Copy the value from the most similar training row."""
    from sklearn.neighbors import KNeighborsClassifier

    model = lambda rows: KNeighborsClassifier(1)
    reference = np.array(state["reference"], dtype=float)
    if not len(reference):
        return df
    out = df.copy()
    current = _matrix(df, state)
    medians = np.nan_to_num(np.array([np.median(c[~np.isnan(c)]) if (~np.isnan(c)).any() else 0 for c in reference.T]))
    spread = np.nan_to_num(np.nanstd(reference, axis=0))
    spread[spread == 0] = 1
    for index, name in enumerate(state["columns"]):
        if name not in state["targets"] or named(out, name) is None:
            continue
        gaps = out[named(out, name)].isna()
        donors = reference[~np.isnan(reference[:, index])]
        others = [i for i in range(len(state["columns"])) if i != index]
        if not gaps.any() or not len(donors) or not others:
            continue
        donor_x = np.where(np.isnan(donors[:, others]), medians[others], donors[:, others]) / spread[others]
        rows = current[gaps.to_numpy()][:, others]
        rows = np.where(np.isnan(rows), medians[others], rows) / spread[others]
        nearest = model(1).fit(donor_x, np.arange(len(donors))).predict(rows)
        _write(out, name, state, gaps, donors[nearest.astype(int), index])
    return out


def _knn_apply(df, state):
    from sklearn.impute import KNNImputer

    reference = np.array(state["reference"], dtype=float)
    if not len(reference) or not state["targets"]:
        return df
    spread = np.nan_to_num(np.nanstd(reference, axis=0))
    spread[spread == 0] = 1
    imputer = KNNImputer(n_neighbors=int(state["neighbors"]), keep_empty_features=True).fit(reference / spread)
    filled = imputer.transform(_matrix(df, state) / spread) * spread
    return _copy_targets(df, state, filled)


def _iterative_apply(df, state):
    from sklearn.impute import IterativeImputer

    reference = np.array(state["reference"], dtype=float)
    if not len(reference) or not state["targets"] or len(state["columns"]) < 2:
        return df
    imputer = IterativeImputer(random_state=0, max_iter=10, keep_empty_features=True).fit(reference)
    return _copy_targets(df, state, imputer.transform(_matrix(df, state)))


def _copy_targets(df, state, filled):
    out = df.copy()
    for index, name in enumerate(state["columns"]):
        column = named(out, name)
        if name in state["targets"] and column is not None and out[column].isna().any():
            gaps = out[column].isna()
            _write(out, name, state, gaps, filled[gaps.to_numpy(), index])
    return out


def _neighbors_fit(numbers_only):
    def fit(train, columns=None, neighbors=5):
        return _reference_fit(train, columns, numbers_only, neighbors=int(neighbors))

    return fit


knn_impute = Learned(_neighbors_fit(True), _knn_apply)
knn_category = Learned(_neighbors_fit(False), _knn_category_apply)
iterative_impute = Learned(lambda train, columns=None: _reference_fit(train, columns, True), _iterative_apply)
regression_impute = Learned(_reference_fit, _regression_apply)
forest_impute = Learned(_reference_fit, _forest_apply)
hot_deck = Learned(_reference_fit, _hot_deck_apply)


# ---------- marking and dropping ----------

def _flag_fit(train, columns=None):
    return {"columns": [str(c) for c in pick(train, columns) if train[c].isna().any()]}


def _flag_apply(df, state):
    out = df.copy()
    for name in state["columns"]:
        column = named(df, name)
        if column is not None:
            out[f"{column}_was_missing"] = df[column].isna().astype(int)
    return out


# Add a 0/1 column marking where values were missing. Run before imputing.
missing_flags = Learned(_flag_fit, _flag_apply)


def dropped_columns(function):
    """Wrap a step that removes columns, so the choice is made on the training rows."""
    def fit(train, **settings):
        kept = function(train.drop(columns=[c for c in common.PROTECTED if c in train.columns]), **settings)
        return {"drop": [str(c) for c in train.columns if c not in kept.columns and c not in common.PROTECTED]}

    def apply(df, state):
        return df.drop(columns=[c for c in df.columns if str(c) in state["drop"]])

    return Learned(fit, apply)


def drop_rows_missing_in(df, columns=None):
    return df.dropna(subset=required(df, columns))
