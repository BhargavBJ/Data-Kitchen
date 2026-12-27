"""Turning categories, text and ranges into numbers."""
import hashlib

import numpy as np
import pandas as pd

from algortihms.common import Learned, as_key, is_number, is_text, named, native, one, pick


def _categorical(df, columns):
    return [c for c in pick(df, columns) if is_text(df[c]) or isinstance(df[c].dtype, pd.CategoricalDtype)]


def _levels(series):
    return sorted({str(v) for v in series.dropna()})


def _level_fit(maximum=None):
    def fit(train, columns=None, max_values=None, drop_first="no"):
        limit = int(max_values) if max_values is not None else maximum
        found = {}
        for column in _categorical(train, columns):
            levels = _levels(train[column])
            if maximum is None or 1 < len(levels) <= limit:
                found[str(column)] = levels
        return {"levels": found, "drop_first": drop_first == "yes"}

    return fit


def _one_hot_apply(df, state):
    out, added = df.copy(), {}
    for name, levels in state["levels"].items():
        column = named(out, name)
        if column is None:
            continue
        keys = as_key(out[column])
        for level in levels[1 if state["drop_first"] else 0:]:
            added[f"{column}_{level}"] = (keys == level).astype(int).to_numpy()
        out = out.drop(columns=[column])
    return pd.concat([out, pd.DataFrame(added, index=out.index)], axis=1) if added else out


one_hot = Learned(_level_fit(maximum=20), _one_hot_apply)


def _codes(series, levels):
    codes = {level: code for code, level in enumerate(levels)}
    return as_key(series).map(lambda key: codes.get(key)).astype("Int64")


def _label_apply(df, state):
    out = df.copy()
    for name, levels in state["levels"].items():
        column = named(out, name)
        if column is not None:
            out[column] = _codes(out[column], levels)
    return out


label_encode = Learned(_level_fit(), _label_apply)


def _binary_apply(df, state):
    """Category number written in bits: far fewer columns than one-hot."""
    out = df.copy()
    for name, levels in state["levels"].items():
        column = named(out, name)
        if column is None:
            continue
        codes = (_codes(out[column], levels) + 1).fillna(0).astype(int)  # 0 means unknown
        for bit in range(max(1, len(levels).bit_length())):
            out[f"{column}_bit{bit}"] = (codes // (2 ** bit)) % 2
        out = out.drop(columns=[column])
    return out


binary_encode = Learned(_level_fit(), _binary_apply)


def _map_apply(df, state):
    out = df.copy()
    for name, mapping in state["maps"].items():
        column = named(out, name)
        if column is None:
            continue
        keys = as_key(out[column])
        values = keys.map(lambda key: mapping.get(key, state["unknown"].get(name)) if key is not None else np.nan)
        out[column] = values.astype(float)
    return out


def _counting_fit(share):
    def fit(train, columns=None):
        maps = {}
        for column in _categorical(train, columns):
            counts = as_key(train[column]).value_counts(normalize=share)
            maps[str(column)] = {key: native(value) for key, value in counts.items()}
        return {"maps": maps, "unknown": {name: 0 for name in maps}}

    return fit


frequency_encode = Learned(_counting_fit(True), _map_apply)
count_encode = Learned(_counting_fit(False), _map_apply)


def _outcome(train, target):
    name = one(train, target, "target column")
    series = train[name]
    if is_number(series) or pd.api.types.is_bool_dtype(series):
        return name, series.astype(float)
    levels = _levels(series)
    if len(levels) != 2:
        raise ValueError("the target must be a number or have exactly two values")
    return name, as_key(series).map({levels[0]: 0.0, levels[1]: 1.0}).astype(float)


def _target_fit(train, columns=None, target="", smoothing=10):
    """Each category becomes the average outcome of its rows, pulled toward the overall average."""
    name, outcome = _outcome(train, target)
    overall = outcome.mean()
    maps = {}
    for column in _categorical(train, columns):
        if column == name:
            continue
        grouped = outcome.groupby(as_key(train[column])).agg(["sum", "count"])
        means = (grouped["sum"] + smoothing * overall) / (grouped["count"] + smoothing)
        maps[str(column)] = {key: native(value) for key, value in means.items()}
    return {"maps": maps, "unknown": {column: native(overall) for column in maps}}


target_encode = Learned(_target_fit, _map_apply)


def _woe_fit(train, columns=None, target=""):
    """Weight of evidence: log of how much more common a category is among the 1s than the 0s."""
    name, outcome = _outcome(train, target)
    if set(outcome.dropna()) - {0.0, 1.0} or outcome.nunique() != 2:
        raise ValueError("weight of evidence needs a target with two values")
    maps = {}
    for column in _categorical(train, columns):
        if column == name:
            continue
        keys = as_key(train[column])
        positive = outcome.groupby(keys).sum()
        negative = outcome.groupby(keys).count() - positive
        woe = np.log(((positive + 0.5) / (positive.sum() + 0.5)) / ((negative + 0.5) / (negative.sum() + 0.5)))
        maps[str(column)] = {key: native(value) for key, value in woe.items()}
    return {"maps": maps, "unknown": {column: 0.0 for column in maps}}


woe_encode = Learned(_woe_fit, _map_apply)


def hash_encode(df, columns=None, buckets=16):
    """Each category goes to one of a fixed number of buckets; no list of categories needed."""
    if not 2 <= buckets <= 100000:
        raise ValueError("buckets must be between 2 and 100000")
    out = df.copy()
    for column in _categorical(out, columns):
        out[column] = as_key(out[column]).map(
            lambda v: int(hashlib.md5(v.encode()).hexdigest(), 16) % int(buckets), na_action="ignore").astype("Int64")
    return out


def ordinal_encode(df, column="", order=""):
    """'low, medium, high' becomes 0, 1, 2."""
    levels = [level.strip().casefold() for level in order.split(",") if level.strip()]
    if not str(column).strip() or not levels:
        return df
    name = one(df, column)
    codes = {level: code for code, level in enumerate(levels)}
    out = df.copy()
    out[name] = out[name].map(lambda v: codes.get(str(v).strip().casefold()) if pd.notna(v) else None).astype("Int64")
    return out


def _rare_fit(train, columns=None, percent=1.0):
    common = {}
    for column in _categorical(train, columns):
        share = as_key(train[column]).value_counts(normalize=True)
        if (share < percent / 100).any():
            common[str(column)] = sorted(share[share >= percent / 100].index)
    return {"common": common}


def _rare_apply(df, state):
    out = df.copy()
    for name, kept in state["common"].items():
        column = named(out, name)
        if column is not None:
            kept = set(kept)
            out[column] = out[column].astype(object).map(lambda v: v if pd.isna(v) or str(v) in kept else "Other")
    return out


group_rare = Learned(_rare_fit, _rare_apply)


# ---------- ranges ----------

def _bin_fit(train, columns=None, bins=5, method="equal width"):
    if not 2 <= bins <= 1000:
        raise ValueError("bins must be between 2 and 1000")
    found = {}
    for column in pick(train, columns, "number"):
        values = train[column].dropna().astype(float).to_numpy()
        distinct = len(np.unique(values))
        if distinct < 2:
            continue
        if method == "equal count":
            edges = np.unique(np.quantile(values, np.linspace(0, 1, int(bins) + 1)))
        elif method == "k-means":
            from sklearn.cluster import KMeans

            centres = np.sort(KMeans(min(int(bins), distinct), n_init=10, random_state=0)
                              .fit(values[:, None]).cluster_centers_[:, 0])
            edges = np.concatenate([[values.min()], (centres[:-1] + centres[1:]) / 2, [values.max()]])
        else:
            edges = np.linspace(values.min(), values.max(), int(bins) + 1)
        found[str(column)] = [native(e) for e in edges[1:-1]]
    return {"edges": found}


def _bin_apply(df, state):
    out = df.copy()
    for name, edges in state["edges"].items():
        column = named(out, name)
        if column is not None:
            values = out[column].astype(float)
            codes = pd.Series(np.searchsorted(edges, values.to_numpy(), side="left"), index=out.index)
            out[f"{column}_bin"] = codes.where(values.notna()).astype("Int64")
    return out


bin_numbers = Learned(_bin_fit, _bin_apply)


def custom_bins(df, column="", edges="", labels=""):
    """Cut at the points you give: '18, 40, 65' makes four ranges."""
    if not str(column).strip() or not edges.strip():
        return df
    name = one(df, column)
    try:
        points = sorted(float(p) for p in edges.split(",") if p.strip())
    except ValueError:
        raise ValueError("write the edges as numbers, e.g. 18, 40, 65") from None
    names = [label.strip() for label in labels.split(",") if label.strip()]
    if names and len(names) != len(points) + 1:
        raise ValueError(f"give {len(points) + 1} labels, one for each range")
    values = pd.to_numeric(df[name], errors="coerce")
    codes = np.searchsorted(points, values.to_numpy(dtype=float), side="right")
    out = df.copy()
    out[f"{name}_range"] = [None if pd.isna(v) else (names[c] if names else int(c)) for v, c in zip(values, codes)]
    return out


# ---------- text ----------

def _tfidf_fit(train, column="", words=50):
    from sklearn.feature_extraction.text import TfidfVectorizer

    if not str(column).strip():
        return {"column": ""}
    name = one(train, column)
    texts = train[name].fillna("").astype(str)
    model = TfidfVectorizer(max_features=int(words), stop_words="english")
    try:
        model.fit(texts)
    except ValueError:
        raise ValueError("there are no words to count in that column") from None
    terms = model.get_feature_names_out()
    return {"column": str(name), "terms": [str(t) for t in terms], "idf": [native(v) for v in model.idf_]}


def _tfidf_apply(df, state):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize

    column = named(df, state["column"])
    if column is None:
        return df
    counts = CountVectorizer(vocabulary=state["terms"], stop_words="english").transform(df[column].fillna("").astype(str))
    weights = normalize(counts.multiply(np.array(state["idf"])).tocsr())
    table = pd.DataFrame(weights.toarray(), index=df.index,
                         columns=[f"{column}_tfidf_{term}" for term in state["terms"]])
    return pd.concat([df, table], axis=1)


tfidf = Learned(_tfidf_fit, _tfidf_apply)
