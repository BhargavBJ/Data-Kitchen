"""Scaling, reshaping of distributions, and compression of number columns."""
import numpy as np
import pandas as pd

from algortihms.common import Learned, named, native, pick


# ---------- shift and divide ----------

def _linear(statistics):
    """statistics(values) -> (shift, divide by), learned on the training rows."""
    def fit(train, columns=None):
        found = {}
        for column in pick(train, columns, "number"):
            values = train[column].dropna().astype(float)
            if len(values):
                shift, scale = statistics(values)
                found[str(column)] = [native(shift), native(scale) or 1]
        return {"scale": found}

    def apply(df, state):
        out = df.copy()
        for name, (shift, scale) in state["scale"].items():
            column = named(out, name)
            if column is not None:
                out[column] = (out[column].astype(float) - shift) / scale
        return out

    return Learned(fit, apply)


min_max = _linear(lambda s: (s.min(), s.max() - s.min()))
standardize = _linear(lambda s: (s.mean(), s.std() if len(s) > 1 else 1))
robust_scale = _linear(lambda s: (s.median(), s.quantile(0.75) - s.quantile(0.25)))
max_abs = _linear(lambda s: (0.0, s.abs().max()))


def normalize_rows(df, columns=None):
    """Scale each row's numbers to length 1."""
    out = df.copy()
    numbers = pick(out, columns, "number")
    if numbers:
        values = out[numbers].astype(float)
        length = np.sqrt((values ** 2).sum(axis=1)).replace(0, 1)
        out[numbers] = values.div(length, axis=0)
    return out


# ---------- change of shape ----------

def _guarded(allowed, function):
    """Transform the columns whose training values are all `allowed`; others are left alone."""
    def fit(train, columns=None):
        return {"columns": [str(c) for c in pick(train, columns, "number") if allowed(train[c].dropna()).all()]}

    def apply(df, state):
        out = df.copy()
        for name in state["columns"]:
            column = named(out, name)
            if column is not None:
                values = out[column].astype(float)
                out[column] = function(values.where(allowed(values) | values.isna()))
        return out

    return Learned(fit, apply)


log_transform = _guarded(lambda s: s >= 0, np.log1p)
sqrt_transform = _guarded(lambda s: s >= 0, np.sqrt)
reciprocal = _guarded(lambda s: s != 0, lambda s: 1 / s)


def _lambda_fit(method):
    def fit(train, columns=None):
        from scipy import stats

        found = {}
        for column in pick(train, columns, "number"):
            values = train[column].dropna().astype(float).to_numpy()
            if len(np.unique(values)) < 3 or (method == "boxcox" and values.min() <= 0):
                continue
            changed, best = stats.boxcox(values) if method == "boxcox" else stats.yeojohnson(values)
            found[str(column)] = [native(best), native(changed.mean()), native(changed.std()) or 1]
        return {"method": method, "columns": found}

    return fit


def _lambda_apply(df, state):
    from scipy import special, stats

    out = df.copy()
    for name, (best, mean, spread) in state["columns"].items():
        column = named(out, name)
        if column is None:
            continue
        values = out[column].astype(float).to_numpy()
        if state["method"] == "boxcox":
            changed = special.boxcox(np.where(values > 0, values, np.nan), best)
        else:
            changed = np.where(np.isnan(values), np.nan, stats.yeojohnson(np.nan_to_num(values), best))
        out[column] = (changed - mean) / spread
    return out


power_transform = Learned(_lambda_fit("yeojohnson"), _lambda_apply)
boxcox_transform = Learned(_lambda_fit("boxcox"), _lambda_apply)


def _quantile_fit(train, columns=None):
    steps = np.linspace(0, 1, 1001)
    found = {}
    for column in pick(train, columns, "number"):
        values = train[column].dropna().astype(float)
        if values.nunique() > 1:
            found[str(column)] = [native(v) for v in values.quantile(steps)]
    return {"quantiles": found}


def _quantile_apply(df, state):
    from scipy import stats

    out = df.copy()
    for name, quantiles in state["quantiles"].items():
        column = named(out, name)
        if column is None:
            continue
        ranks = np.linspace(0, 1, len(quantiles))
        values = out[column].astype(float).to_numpy()
        # Average the two directions so that repeated values land in the middle of their run.
        up = np.interp(values, quantiles, ranks)
        down = -np.interp(-values, -np.array(quantiles)[::-1], -ranks[::-1])
        position = np.clip((up + down) / 2, 1e-4, 1 - 1e-4)
        out[column] = np.where(np.isnan(values), np.nan, stats.norm.ppf(position))
    return out


quantile_transform = Learned(_quantile_fit, _quantile_apply)


# ---------- many columns into a few ----------

def _components_fit(method):
    def fit(train, columns=None, components=2):
        numbers = [c for c in pick(train, columns, "number") if train[c].nunique() > 1]
        count = min(int(components), len(numbers), len(train))
        if len(numbers) < 2 or count < 1:
            return {"columns": [], "prefix": method}
        values = train[numbers].astype(float)
        centre = values.median()
        values = values.fillna(centre)
        mean, spread = values.mean(), values.std().replace(0, 1).fillna(1)
        scaled = ((values - mean) / spread).to_numpy()
        if method == "ica":
            from sklearn.decomposition import FastICA

            model = FastICA(n_components=count, random_state=0, max_iter=1000).fit(scaled)
            matrix, offset = model.components_, model.mean_
        else:
            from sklearn.decomposition import PCA, TruncatedSVD

            if method == "svd":
                count = min(count, len(numbers) - 1)
                model = TruncatedSVD(n_components=count, random_state=0).fit(scaled)
                matrix, offset = model.components_, np.zeros(len(numbers))
            else:
                model = PCA(n_components=count, random_state=0).fit(scaled)
                matrix, offset = model.components_, model.mean_
        return {"prefix": method, "columns": [str(c) for c in numbers],
                "median": [native(v) for v in centre], "mean": [native(v) for v in mean],
                "std": [native(v) for v in spread], "offset": [native(v) for v in offset],
                "matrix": [[native(v) for v in row] for row in matrix]}

    return fit


def _components_apply(df, state):
    columns = [named(df, name) for name in state["columns"]]
    if not columns or any(c is None for c in columns):
        return df
    values = df[columns].astype(float).fillna(pd.Series(state["median"], index=columns))
    scaled = (values.to_numpy() - state["mean"]) / state["std"]
    parts = (scaled - state["offset"]) @ np.array(state["matrix"]).T
    out = df.drop(columns=columns)
    for index in range(parts.shape[1]):
        out[f"{state['prefix']}_{index + 1}"] = parts[:, index]
    return out


pca = Learned(_components_fit("pca"), _components_apply)
truncated_svd = Learned(_components_fit("svd"), _components_apply)
ica = Learned(_components_fit("ica"), _components_apply)
