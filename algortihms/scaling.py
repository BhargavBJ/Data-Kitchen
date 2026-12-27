"""More ways to rescale and reshape number columns."""
import numpy as np
import pandas as pd

from algortihms.common import Learned, as_key, named, native, one, pick


# ---------- shift and divide, learned from the training rows ----------

def _mad(values):
    return values.sub(values.median()).abs().median() * 1.4826


def _percentile_range(values, low=5, high=95):
    return values.quantile(high / 100) - values.quantile(low / 100)


def _statistics(method, values, low, high):
    """(shift, divide by) for the rescaling methods."""
    if method == "mean-normalisation":
        return values.mean(), values.max() - values.min()
    if method == "median-mad":
        return values.median(), _mad(values)
    if method == "median-only":
        return values.median(), 1.0
    if method == "mean-only":
        return values.mean(), 1.0
    if method == "iqr-only":
        return 0.0, values.quantile(0.75) - values.quantile(0.25)
    if method == "std-only":
        return 0.0, values.std()
    if method == "percentile-range":
        return values.quantile(low / 100), _percentile_range(values, low, high)
    if method == "winsorised-minmax":
        clipped = values.clip(values.quantile(low / 100), values.quantile(high / 100))
        return clipped.min(), clipped.max() - clipped.min()
    if method == "trimmed-standardise":
        inner = values[(values >= values.quantile(0.05)) & (values <= values.quantile(0.95))]
        return inner.mean(), inner.std() / 0.7894
    if method == "qn-scale":
        from algortihms.detect import _qn

        return values.median(), _qn(values.to_numpy())
    if method == "sn-scale":
        from algortihms.detect import _sn

        return values.median(), _sn(values.to_numpy())
    if method == "decimal-scaling":
        biggest = values.abs().max()
        return 0.0, 10.0 ** (int(np.floor(np.log10(biggest))) + 1) if biggest > 0 else 1.0
    if method == "unit-sum":
        return 0.0, values.abs().sum()
    if method == "unit-length":
        return 0.0, float(np.sqrt((values ** 2).sum()))
    if method == "coefficient-of-variation":
        return 0.0, values.mean() if values.mean() else 1.0
    if method == "to-range":  # values mapped onto [low, high]; the range limits are handled in apply
        return values.min(), values.max() - values.min()
    raise ValueError("unknown method")


SCALE_METHODS = ("mean-normalisation", "median-mad", "median-only", "mean-only", "iqr-only", "std-only", "percentile-range",
                 "winsorised-minmax", "trimmed-standardise", "qn-scale", "sn-scale", "decimal-scaling", "unit-sum",
                 "unit-length", "coefficient-of-variation", "to-range")


def _scale_fit(train, columns=None, method="median-mad", low=0, high=1):
    if method not in SCALE_METHODS:
        raise ValueError("unknown method")
    if method in ("percentile-range", "winsorised-minmax"):
        low, high = (5, 95) if (low, high) == (0, 1) else (low, high)
        if not 0 <= low < high <= 100:
            raise ValueError("percentiles must satisfy 0 <= low < high <= 100")
    elif method == "to-range" and not low < high:
        raise ValueError("the lower limit must be below the upper")
    found = {}
    for column in pick(train, columns, "number"):
        values = train[column].dropna().astype(float)
        if len(values) < 2:
            continue
        shift, scale = _statistics(method, values, low, high)
        found[str(column)] = [native(shift), native(scale) if scale and np.isfinite(scale) else 1.0]
    return {"scale": found, "method": method, "low": low, "high": high}


def _scale_apply(df, state):
    out = df.copy()
    for name, (shift, scale) in state["scale"].items():
        column = named(out, name)
        if column is None:
            continue
        values = (out[column].astype(float) - shift) / scale
        if state["method"] == "to-range":
            values = state["low"] + values * (state["high"] - state["low"])
        out[column] = values
    return out


scale_columns = Learned(_scale_fit, _scale_apply)


# ---------- changing the shape with a fixed formula ----------

def _signed_log(x, c):
    return np.sign(x) * np.log1p(np.abs(x) / c)


FORMULAS = {
    "log-shifted": lambda x, c: np.log(x - np.nanmin(x) + 1) if np.isfinite(np.nanmin(x)) else x,
    "log2": lambda x, c: np.log2(x),
    "log10": lambda x, c: np.log10(x),
    "log-base": lambda x, c: np.log(x) / np.log(c),
    "signed-log": _signed_log,
    "cube-root": lambda x, c: np.cbrt(x),
    "square": lambda x, c: x ** 2,
    "cube": lambda x, c: x ** 3,
    "power": lambda x, c: np.sign(x) * np.abs(x) ** c,
    "exp": lambda x, c: np.exp(x),
    "asinh": lambda x, c: np.arcsinh(x / c),
    "sigmoid": lambda x, c: 1 / (1 + np.exp(-x / c)),
    "tanh": lambda x, c: np.tanh(x / c),
    "logit": lambda x, c: np.log(x / (1 - x)),
    "probit": lambda x, c: __import__("scipy.stats", fromlist=["norm"]).norm.ppf(x),
    "arcsine-sqrt": lambda x, c: np.arcsin(np.sqrt(x)),
    "anscombe": lambda x, c: 2 * np.sqrt(x + 3 / 8),
    "freeman-tukey": lambda x, c: np.sqrt(x) + np.sqrt(x + 1),
    "negative-reciprocal": lambda x, c: -1 / x,
    "fisher-z": lambda x, c: np.arctanh(x),
    "reflect-then-log": lambda x, c: np.log(np.nanmax(x) - x + 1),
    "box-cox-fixed": lambda x, c: np.log(x) if abs(c) < 1e-12 else (x ** c - 1) / c,
    "yeo-johnson-fixed": lambda x, c: _yeo_johnson(x, c),
}
NEEDS_POSITIVE = {"log2", "log10", "log-base", "box-cox-fixed"}
NEEDS_UNIT_RANGE = {"logit": (0, 1), "probit": (0, 1), "arcsine-sqrt": (0, 1), "fisher-z": (-1, 1)}
NEEDS_NONNEGATIVE = {"anscombe", "freeman-tukey"}
FORMULA_METHODS = tuple(FORMULAS)


def _yeo_johnson(x, lam):
    out = np.empty_like(x, dtype=float)
    positive = x >= 0
    if abs(lam) < 1e-12:
        out[positive] = np.log1p(x[positive])
    else:
        out[positive] = ((x[positive] + 1) ** lam - 1) / lam
    if abs(lam - 2) < 1e-12:
        out[~positive] = -np.log1p(-x[~positive])
    else:
        out[~positive] = -((1 - x[~positive]) ** (2 - lam) - 1) / (2 - lam)
    return out


def transform_columns(df, columns=None, method="signed-log", constant=1.0):
    """Apply a fixed formula to number columns. A column the formula cannot handle is left alone."""
    if method not in FORMULAS:
        raise ValueError("unknown method")
    constant = float(constant)
    if method in ("log-base", "asinh", "sigmoid", "tanh", "signed-log") and constant <= 0:
        raise ValueError("the constant must be above zero")
    if method == "log-base" and constant == 1:
        raise ValueError("the base cannot be 1")
    out, skipped = df.copy(), []
    for column in pick(out, columns, "number"):
        values = out[column].astype(float)
        present = values.dropna()
        if not len(present):
            continue
        if method in NEEDS_POSITIVE and present.min() <= 0:
            skipped.append(str(column))
            continue
        if method in NEEDS_NONNEGATIVE and present.min() < 0:
            skipped.append(str(column))
            continue
        if method in NEEDS_UNIT_RANGE:
            low, high = NEEDS_UNIT_RANGE[method]
            closed = method == "arcsine-sqrt"  # the end values themselves are fine for this one
            if (present.min() < low or present.max() > high) if closed else (present.min() <= low or present.max() >= high):
                skipped.append(str(column))
                continue
        with np.errstate(all="ignore"):
            result = FORMULAS[method](values.to_numpy(), constant)
        out[column] = pd.Series(result, index=out.index).where(values.notna())
    if skipped:
        out.attrs["note"] = f"{method} does not fit the range of: {', '.join(skipped)}"
    return out


# ---------- to a chosen distribution (learned) ----------

DISTRIBUTION_METHODS = ("rank-gauss", "uniform", "ecdf", "rank", "johnson-su", "logistic", "laplace", "z-then-clip")


def _distribution_fit(train, columns=None, method="rank-gauss", constant=3.0):
    if method not in DISTRIBUTION_METHODS:
        raise ValueError("unknown method")
    found = {}
    for column in pick(train, columns, "number"):
        values = np.sort(train[column].dropna().astype(float).to_numpy())
        if len(values) < 5:
            continue
        if len(values) > 5000:
            values = values[np.linspace(0, len(values) - 1, 5000).astype(int)]
        if method == "johnson-su":
            from scipy import stats

            a, b, loc, scale = stats.johnsonsu.fit(values)
            found[str(column)] = [native(a), native(b), native(loc), native(scale)]
        elif method == "z-then-clip":
            found[str(column)] = [native(values.mean()), native(values.std() or 1.0)]
        else:
            found[str(column)] = [native(v) for v in values]
    return {"found": found, "method": method, "constant": float(constant)}


def _distribution_apply(df, state):
    from scipy import stats

    out, method = df.copy(), state["method"]
    for name, reference in state["found"].items():
        column = named(out, name)
        if column is None:
            continue
        values = out[column].astype(float).to_numpy()
        with np.errstate(all="ignore"):
            if method == "johnson-su":
                a, b, loc, scale = reference
                result = a + b * np.arcsinh((values - loc) / scale)
            elif method == "z-then-clip":
                result = np.clip((values - reference[0]) / reference[1], -state["constant"], state["constant"])
            else:
                ordered = np.array(reference)
                n = len(ordered)
                below, above = np.searchsorted(ordered, values, side="left"), np.searchsorted(ordered, values, side="right")
                share = (below + above) / 2 / n  # a value's place among the training values, ties in the middle
                if method == "rank":
                    result = share
                elif method in ("uniform", "ecdf"):
                    result = np.clip(share, 0, 1)
                else:
                    clipped = np.clip(share, 0.5 / n, 1 - 0.5 / n)
                    result = {"rank-gauss": stats.norm.ppf, "logistic": stats.logistic.ppf, "laplace": stats.laplace.ppf}[method](clipped)
        out[column] = pd.Series(result, index=out.index).where(out[column].notna())
    return out


normal_scores = Learned(_distribution_fit, _distribution_apply)


# ---------- within each group, and within each row ----------

GROUP_SCALE_METHODS = ("standardise", "min-max", "median-mad", "centre-on-mean", "centre-on-median", "rank", "share-of-total", "divide-by-max")


def _scale_group(part, method):
    values = part.astype(float)
    if method == "standardise":
        return (values - values.mean()) / (values.std() or 1)
    if method == "min-max":
        return (values - values.min()) / ((values.max() - values.min()) or 1)
    if method == "median-mad":
        return (values - values.median()) / (_mad(values) or 1)
    if method == "centre-on-mean":
        return values - values.mean()
    if method == "centre-on-median":
        return values - values.median()
    if method == "rank":
        return values.rank(pct=True)
    if method == "share-of-total":
        return values / (values.sum() or 1)
    if method == "divide-by-max":
        return values / (values.abs().max() or 1)
    raise ValueError("unknown method")


def group_scale(df, columns=None, group_by="", method="standardise"):
    """Rescale each group on its own, e.g. salary within each department."""
    if method not in GROUP_SCALE_METHODS:
        raise ValueError("unknown method")
    group = one(df, group_by, "group-by column")
    keys = df[group]
    out = df.copy()
    for column in pick(out, columns, "number"):
        if column != group:
            out[column] = out[column].astype(float).groupby(keys, dropna=False).transform(lambda part: _scale_group(part, method))
    return out


ROW_METHODS = ("length-l2", "length-l1", "largest-value", "standardise", "min-max", "share-of-total", "rank", "centre-on-mean", "centre-on-median")


def scale_rows(df, columns=None, method="length-l2"):
    """Rescale across the chosen columns of each row."""
    if method not in ROW_METHODS:
        raise ValueError("unknown method")
    out = df.copy()
    numbers = pick(out, columns, "number")
    if not numbers:
        return out
    values = out[numbers].astype(float)
    with np.errstate(all="ignore"):
        if method == "length-l2":
            result = values.div(np.sqrt((values ** 2).sum(axis=1)).replace(0, 1), axis=0)
        elif method == "length-l1":
            result = values.div(values.abs().sum(axis=1).replace(0, 1), axis=0)
        elif method == "largest-value":
            result = values.div(values.abs().max(axis=1).replace(0, 1), axis=0)
        elif method == "standardise":
            result = values.sub(values.mean(axis=1), axis=0).div(values.std(axis=1).replace(0, 1), axis=0)
        elif method == "min-max":
            spread = (values.max(axis=1) - values.min(axis=1)).replace(0, 1)
            result = values.sub(values.min(axis=1), axis=0).div(spread, axis=0)
        elif method == "share-of-total":
            result = values.div(values.sum(axis=1).replace(0, 1), axis=0)
        elif method == "rank":
            result = values.rank(axis=1, pct=True)
        elif method == "centre-on-mean":
            result = values.sub(values.mean(axis=1), axis=0)
        else:
            result = values.sub(values.median(axis=1), axis=0)
    out[numbers] = result
    return out
