"""More ways to turn categories into numbers."""
import numpy as np
import pandas as pd

from algortihms.common import Learned, as_key, is_number, named, native, one, pick
from algortihms.encode import _categorical, _levels, _outcome

METHODS = ("ordinal-by-frequency", "ordinal-by-appearance", "helmert", "sum-deviation", "backward-difference", "polynomial", "base-n",
           "gray-code", "thermometer", "multi-hot", "similarity", "leave-one-out", "james-stein", "catboost", "target-median", "target-std",
           "target-min", "target-max", "target-quantile", "probability-ratio", "ordinal-by-target")
NEEDS_TARGET = {"leave-one-out", "james-stein", "catboost", "target-median", "target-std", "target-min", "target-max", "target-quantile",
                "probability-ratio", "ordinal-by-target"}
CONTRAST = {"helmert", "sum-deviation", "backward-difference", "polynomial"}


def _contrast(method, k):
    """The k x (k-1) table of numbers each of k categories gets."""
    if k < 2:
        return np.zeros((k, 0))
    if method == "helmert":  # each level against the average of the levels before it
        table = np.zeros((k, k - 1))
        for j in range(k - 1):
            table[:j + 1, j] = -1
            table[j + 1, j] = j + 1
        return table
    if method == "sum-deviation":  # each level against the grand mean; the last level is -1 everywhere
        table = np.eye(k)[:, :k - 1]
        table[k - 1, :] = -1
        return table
    if method == "backward-difference":  # each level against the one before
        table = np.zeros((k, k - 1))
        for j in range(k - 1):
            table[:j + 1, j] = -(k - j - 1) / k
            table[j + 1:, j] = (j + 1) / k
        return table
    # orthogonal polynomial trends (linear, quadratic, ...) for ordered levels
    points = np.arange(k, dtype=float)
    basis = np.vander(points - points.mean(), k, increasing=True)
    q, _ = np.linalg.qr(basis)
    return q[:, 1:k] * np.sign(q[-1, 1:k] + 1e-12)


def _trigrams(text):
    text = f"  {str(text).casefold()} "
    return {text[i:i + 3] for i in range(len(text) - 2)}


def _similarity(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _fit(train, columns=None, method="leave-one-out", target="", smoothing=10, base=3, separator="|", quantile=50, top=10):
    if method not in METHODS:
        raise ValueError("unknown method")
    outcome_name, outcome = (None, None)
    if method in NEEDS_TARGET:
        outcome_name, outcome = _outcome(train, target)
        if method == "probability-ratio" and set(outcome.dropna()) - {0.0, 1.0}:
            raise ValueError("probability ratio needs a target with two values")
    found = {}
    for column in (_categorical(train, columns) if method != "multi-hot" else pick(train, columns)):
        if column == outcome_name:
            continue
        keys = as_key(train[column])
        entry = {"levels": _levels(train[column])}
        if method == "multi-hot":
            parts = keys.dropna().str.split(separator, regex=False).explode().str.strip()
            entry["levels"] = sorted(set(parts[parts != ""]))
        if method in NEEDS_TARGET and method != "ordinal-by-target":
            usable = outcome.notna() & keys.notna()
            grouped = outcome[usable].groupby(keys[usable])
            overall = float(outcome[usable].mean())
            if method in ("leave-one-out", "catboost"):
                entry["sum"] = {k: native(v) for k, v in grouped.sum().items()}
                entry["count"] = {k: int(v) for k, v in grouped.count().items()}
                entry["overall"] = overall
            elif method == "james-stein":
                variance_within = float(grouped.var(ddof=0).fillna(0).mean())
                variance_between = float(grouped.mean().var(ddof=0)) if grouped.ngroups > 1 else 0.0
                means, counts = grouped.mean(), grouped.count()
                weight = variance_between / (variance_between + variance_within / counts) if variance_between > 0 else pd.Series(0.0, index=means.index)
                entry["map"] = {k: native(overall + weight[k] * (means[k] - overall)) for k in means.index}
                entry["unknown"] = overall
            elif method == "probability-ratio":
                positive = grouped.sum()
                negative = grouped.count() - positive
                share = (positive + 0.5) / (negative + 0.5)
                entry["map"] = {k: native(np.log(v)) for k, v in share.items()}
                entry["unknown"] = 0.0
            else:
                function = {"target-median": lambda g: g.median(), "target-std": lambda g: g.std(ddof=0), "target-min": lambda g: g.min(),
                            "target-max": lambda g: g.max(), "target-quantile": lambda g: g.quantile(quantile / 100)}[method]
                result = function(grouped)
                entry["map"] = {k: native(v) for k, v in result.items()}
                entry["unknown"] = native(function(outcome[usable].groupby(np.zeros(int(usable.sum()))))[0])
        elif method == "ordinal-by-target":
            usable = outcome.notna() & keys.notna()
            order = outcome[usable].groupby(keys[usable]).mean().sort_values(kind="stable").index
            entry["map"] = {k: i for i, k in enumerate(order)}
        elif method == "ordinal-by-frequency":
            order = keys.value_counts().index  # most common = 0
            entry["map"] = {k: i for i, k in enumerate(order)}
        elif method == "ordinal-by-appearance":
            entry["map"] = {k: i for i, k in enumerate(keys.dropna().drop_duplicates())}
        elif method == "similarity":
            entry["top"] = list(keys.value_counts().index[:int(top)])
        found[str(column)] = entry
    return {"found": found, "method": method, "base": int(base), "separator": separator, "smoothing": float(smoothing),
            "target": str(outcome_name) if outcome_name is not None else None}


def _apply(df, state):
    out, method = df.copy(), state["method"]
    outcome = None
    if state.get("target") and named(out, state["target"]) is not None and method in ("leave-one-out", "catboost"):
        outcome = out[named(out, state["target"])]
        outcome = outcome.astype(float) if is_number(outcome) or pd.api.types.is_bool_dtype(outcome) else None
    training = np.ones(len(out), dtype=bool)
    if "split" in out.columns:
        training = (out["split"].astype(str) == "train").to_numpy()
    for name, entry in state["found"].items():
        column = named(out, name)
        if column is None:
            continue
        keys = as_key(out[column])
        levels = entry["levels"]
        if method in ("leave-one-out", "catboost"):
            total, count, overall = keys.map(entry["sum"]).astype(float), keys.map(entry["count"]).astype(float), entry["overall"]
            smoothing = state["smoothing"]
            if outcome is not None:
                own = outcome.to_numpy()
                usable = training & ~np.isnan(own) & keys.notna().to_numpy() & total.notna().to_numpy()
                if method == "leave-one-out":
                    total = np.where(usable, total - np.nan_to_num(own), total)
                    count = np.where(usable, count - 1, count)
                else:  # ordered: a row only sees the rows before it in the same category
                    before = pd.Series(own, index=out.index).where(usable).groupby(keys).cumsum().shift(0)
                    seen = pd.Series(np.where(usable, 1.0, 0.0), index=out.index).groupby(keys).cumsum()
                    total = np.where(usable, (before - np.nan_to_num(own)).to_numpy(), total)
                    count = np.where(usable, seen.to_numpy() - 1, count)
            result = (np.asarray(total, dtype=float) + smoothing * overall) / (np.asarray(count, dtype=float) + smoothing)
            result = np.where(keys.isna().to_numpy(), np.nan, np.where(np.isnan(result), overall, result))
            out[column] = result
        elif "map" in entry:
            unknown = entry.get("unknown", np.nan)
            mapped = keys.map(lambda key: entry["map"].get(key, unknown) if key is not None else np.nan)
            out[column] = mapped.astype(float)
        elif method in CONTRAST:
            table = _contrast(method, len(levels))
            position = keys.map({level: i for i, level in enumerate(levels)})
            rows = np.where(position.notna().to_numpy()[:, None], table[position.fillna(0).astype(int).to_numpy()], 0.0) if table.shape[1] else np.zeros((len(out), 0))
            new = {f"{column}_{method[:4]}{j + 1}": rows[:, j] for j in range(table.shape[1])}
            out = pd.concat([out.drop(columns=[column]), pd.DataFrame(new, index=out.index)], axis=1)
        elif method in ("base-n", "gray-code"):
            codes = keys.map({level: i + 1 for i, level in enumerate(levels)}).fillna(0).astype(int).to_numpy()
            new = {}
            if method == "base-n":
                base = state["base"]
                if base < 2:
                    raise ValueError("the base must be at least 2")
                digits = max(1, int(np.ceil(np.log(len(levels) + 1) / np.log(base))))
                for d in range(digits):
                    new[f"{column}_d{d}"] = (codes // base ** d) % base
            else:
                gray = codes ^ (codes >> 1)
                for d in range(max(1, int(len(levels)).bit_length())):
                    new[f"{column}_g{d}"] = (gray >> d) & 1
            out = pd.concat([out.drop(columns=[column]), pd.DataFrame(new, index=out.index)], axis=1)
        elif method == "thermometer":
            rank = keys.map({level: i for i, level in enumerate(levels)})
            new = {f"{column}_atleast_{level}": (rank >= i).where(rank.notna(), False).astype(int) for i, level in enumerate(levels[1:], 1)}
            out = pd.concat([out.drop(columns=[column]), pd.DataFrame(new, index=out.index)], axis=1)
        elif method == "multi-hot":
            sets = keys.map(lambda v: {part.strip() for part in v.split(state["separator"])} if v is not None else set())
            new = {f"{column}_{level}": sets.map(lambda s: int(level in s)) for level in levels}
            out = pd.concat([out.drop(columns=[column]), pd.DataFrame(new, index=out.index)], axis=1)
        elif method == "similarity":
            grams = {key: _trigrams(key) for key in entry["top"]}
            cache = {}

            def closeness(value, top):
                if value is None:
                    return np.nan
                if value not in cache:
                    cache[value] = _trigrams(value)
                return _similarity(cache[value], grams[top])

            new = {f"{column}_like_{top}": keys.map(lambda v, top=top: closeness(v, top)) for top in entry["top"]}
            out = pd.concat([out.drop(columns=[column]), pd.DataFrame(new, index=out.index)], axis=1)
    return out


encode_columns = Learned(_fit, _apply)
