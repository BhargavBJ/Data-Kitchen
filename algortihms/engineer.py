"""New columns made from ranges, rows, groups, clusters and curves."""
import numpy as np
import pandas as pd

from algortihms.common import Learned, as_key, is_number, named, native, one, pick

# ---------- cutting a number column into ranges ----------

BIN_METHODS = ("freedman-diaconis", "sturges", "scott", "rice", "doane", "square-root", "equal-frequency", "jenks-natural-breaks",
               "geometric-intervals", "log-scale", "standard-deviations", "iqr-based", "gaussian-mixture", "lloyd-max", "head-tail-breaks",
               "decision-tree", "chi-merge", "mdlp-entropy", "one-rule", "monotonic-woe")
BIN_NEEDS_TARGET = {"decision-tree", "chi-merge", "mdlp-entropy", "one-rule", "monotonic-woe"}


def _jenks(values, classes):
    """Fisher-Jenks natural breaks: the cuts that make the groups as tight as possible. Looks at up to 400 evenly spread values."""
    data = np.sort(values)
    if len(data) > 400:
        data = data[np.linspace(0, len(data) - 1, 400).astype(int)]
    n = len(data)
    classes = min(classes, n)
    prefix, prefix_sq = np.concatenate([[0], np.cumsum(data)]), np.concatenate([[0], np.cumsum(data ** 2)])

    def cost(i, j):  # variance cost of data[i:j]
        count = j - i
        return prefix_sq[j] - prefix_sq[i] - (prefix[j] - prefix[i]) ** 2 / count

    best = np.full((classes + 1, n + 1), np.inf)
    cut = np.zeros((classes + 1, n + 1), dtype=int)
    best[0, 0] = 0
    for k in range(1, classes + 1):
        for j in range(k, n + 1):
            options = [(best[k - 1, i] + cost(i, j), i) for i in range(k - 1, j)]
            best[k, j], cut[k, j] = min(options)
    edges, j = [], n
    for k in range(classes, 1, -1):
        j = cut[k, j]
        edges.append((data[j - 1] + data[j]) / 2)
    return sorted(edges)


def _entropy(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def _mdlp(values, labels, depth=0):
    """Fayyad and Irani: keep splitting where the information gained pays for the extra rule."""
    if len(values) < 4 or depth > 6:
        return []
    order = np.argsort(values, kind="stable")
    values, labels = values[order], labels[order]
    base = _entropy(labels)
    best_gain, best_at = 0.0, None
    points = np.flatnonzero((values[1:] != values[:-1]) & (labels[1:] != labels[:-1])) + 1
    for at in points[:: max(len(points) // 200, 1)]:
        left, right = labels[:at], labels[at:]
        gain = base - (len(left) * _entropy(left) + len(right) * _entropy(right)) / len(labels)
        if gain > best_gain:
            best_gain, best_at = gain, at
    if best_at is None:
        return []
    left, right = labels[:best_at], labels[best_at:]
    k, k1, k2 = len(np.unique(labels)), len(np.unique(left)), len(np.unique(right))
    delta = np.log2(3 ** k - 2) - (k * base - k1 * _entropy(left) - k2 * _entropy(right))
    if best_gain <= (np.log2(len(labels) - 1) + delta) / len(labels):
        return []
    edge = (values[best_at - 1] + values[best_at]) / 2
    return _mdlp(values[:best_at], left, depth + 1) + [edge] + _mdlp(values[best_at:], right, depth + 1)


def _chi_merge(values, labels, limit):
    """Start with every value apart, then keep joining the neighbours whose class mix differs least."""
    cuts = np.unique(np.quantile(values, np.linspace(0, 1, 101))[1:-1])
    classes = np.unique(labels)
    edges = list(cuts)

    def counts(low, high):
        inside = (values > low) & (values <= high)
        return np.array([(labels[inside] == c).sum() for c in classes], dtype=float)

    while len(edges) > limit - 1 and len(edges) > 1:
        bounds = [-np.inf] + edges + [np.inf]
        table = np.array([counts(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)])
        scores = []
        for i in range(len(table) - 1):
            pair = table[i:i + 2]
            expected = pair.sum(axis=1, keepdims=True) * pair.sum(axis=0, keepdims=True) / max(pair.sum(), 1)
            scores.append(np.where(expected > 0, (pair - expected) ** 2 / np.maximum(expected, 1e-12), 0).sum())
        edges.pop(int(np.argmin(scores)))
    return edges


def _bin_edges(values, labels, method, bins):
    n = len(values)
    low, high = values.min(), values.max()
    if method in ("freedman-diaconis", "sturges", "scott", "rice", "doane", "square-root"):
        rule = {"freedman-diaconis": "fd", "sturges": "sturges", "scott": "scott", "rice": "rice", "doane": "doane", "square-root": "sqrt"}[method]
        return list(np.histogram_bin_edges(values, bins=rule)[1:-1])
    if method == "equal-frequency":
        return list(np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1])))
    if method == "jenks-natural-breaks":
        return _jenks(np.unique(values), bins)
    if method == "geometric-intervals":
        if low <= 0:
            return list(np.linspace(low, high, bins + 1)[1:-1])
        return list(np.geomspace(low, high, bins + 1)[1:-1])
    if method == "log-scale":
        shifted = values - low + 1
        return list(np.exp(np.linspace(0, np.log(shifted.max()), bins + 1))[1:-1] + low - 1)
    if method == "standard-deviations":
        mean, spread = values.mean(), values.std()
        return [mean + k * spread for k in range(-(bins // 2), bins // 2 + 1) if low < mean + k * spread < high]
    if method == "iqr-based":
        q1, q3 = np.percentile(values, [25, 75])
        return [e for e in (q1 - 1.5 * (q3 - q1), q1, np.median(values), q3, q3 + 1.5 * (q3 - q1)) if low < e < high]
    if method == "gaussian-mixture":
        from sklearn.mixture import GaussianMixture

        model = GaussianMixture(min(bins, len(np.unique(values))), random_state=0).fit(values[:, None])
        order = np.argsort(model.means_[:, 0])
        centres = model.means_[order, 0]
        return list((centres[:-1] + centres[1:]) / 2)
    if method == "lloyd-max":  # cut points that lose the least when each value is replaced by its group's average
        edges = list(np.linspace(low, high, bins + 1)[1:-1])
        for _ in range(50):
            cuts = np.concatenate([[low - 1], edges, [high + 1]])
            centres = [values[(values > cuts[i]) & (values <= cuts[i + 1])].mean() if ((values > cuts[i]) & (values <= cuts[i + 1])).any() else (cuts[i] + cuts[i + 1]) / 2
                       for i in range(len(cuts) - 1)]
            new = [(centres[i] + centres[i + 1]) / 2 for i in range(len(centres) - 1)]
            if np.allclose(new, edges):
                break
            edges = new
        return edges
    if method == "head-tail-breaks":  # for very skewed data: split at the mean while the top part stays a small minority
        edges, part = [], values
        while len(part) > 10 and (part > part.mean()).mean() < 0.4 and len(edges) < bins - 1:
            edges.append(part.mean())
            part = part[part > part.mean()]
        return edges
    if labels is None:
        raise ValueError(f"{method} needs a target column")
    if method == "decision-tree":
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

        model = (DecisionTreeClassifier if len(np.unique(labels)) <= 10 else DecisionTreeRegressor)(
            max_leaf_nodes=bins, min_samples_leaf=max(n // (bins * 4), 5), random_state=0).fit(values[:, None], labels)
        return sorted(model.tree_.threshold[model.tree_.feature >= 0])
    if method == "chi-merge":
        return _chi_merge(values, labels, bins)
    if method == "mdlp-entropy":
        return sorted(_mdlp(values, labels))
    if method == "one-rule":  # 1R: ranges that each predict one class, with at least a few rows in each
        order = np.argsort(values, kind="stable")
        sorted_values, sorted_labels = values[order], labels[order]
        edges, start, minimum = [], 0, max(n // 20, 6)
        while start < n:
            end = min(start + minimum, n)
            part = sorted_labels[start:end]
            majority = np.bincount(part).argmax() if part.min() >= 0 else 0
            while end < n and sorted_labels[end] == majority:
                end += 1
            while end < n and sorted_values[end] == sorted_values[end - 1]:
                end += 1
            if end < n:
                edges.append((sorted_values[end - 1] + sorted_values[end]) / 2)
            start = end
        return edges
    # monotonic-woe: cut where the share of the target rises or falls steadily
    from sklearn.isotonic import IsotonicRegression

    order = np.argsort(values, kind="stable")
    outcome = labels[order].astype(float)
    fitted = IsotonicRegression(increasing="auto", out_of_bounds="clip").fit(values[order], outcome).predict(values[order])
    steps = np.flatnonzero(np.diff(fitted) != 0)
    edges = [(values[order][i] + values[order][i + 1]) / 2 for i in steps]
    return edges if len(edges) < bins else list(np.quantile(edges, np.linspace(0, 1, bins)[1:-1]))


def _bin_fit(train, columns=None, method="freedman-diaconis", bins=5, target="", labels="number"):
    if method not in BIN_METHODS:
        raise ValueError("unknown method")
    if not 2 <= bins <= 200:
        raise ValueError("bins must be between 2 and 200")
    outcome = None
    if method in BIN_NEEDS_TARGET:
        name = one(train, target, "target column")
        rows = train[train[name].notna()]
        outcome = pd.factorize(as_key(rows[name]))[0] if not is_number(rows[name]) or rows[name].nunique() <= 10 else rows[name].astype(float).to_numpy()
        if method in ("chi-merge", "mdlp-entropy", "one-rule", "monotonic-woe") and is_number(rows[name]) and rows[name].nunique() > 10:
            raise ValueError(f"{method} needs a class target (a few different values)")
    else:
        rows = train
    found, skipped = {}, []
    for column in pick(train, columns, "number"):
        if method in BIN_NEEDS_TARGET and column == name:
            continue
        usable = rows[column].notna().to_numpy()
        values = rows[column].astype(float).to_numpy()[usable]
        if len(np.unique(values)) < 2:
            continue
        edges = _bin_edges(values, outcome[usable] if outcome is not None else None, method, int(bins))
        edges = sorted({float(e) for e in edges if np.isfinite(e)})
        if edges:
            found[str(column)] = [native(e) for e in edges]
        else:
            skipped.append(str(column))
    return {"edges": found, "labels": labels, "skipped": skipped, "method": method}


def _bin_apply(df, state):
    out = df.copy()
    if state.get("skipped"):
        out.attrs["note"] = f"{state['method']} found no cut points for: {', '.join(state['skipped'])}"
    for name, edges in state["edges"].items():
        column = named(out, name)
        if column is None:
            continue
        values = out[column].astype(float)
        codes = np.searchsorted(edges, values.to_numpy(), side="left")
        if state["labels"] == "range":
            bounds = [-np.inf] + list(edges) + [np.inf]
            names = [f"({bounds[i]:.6g}, {bounds[i + 1]:.6g}]" for i in range(len(bounds) - 1)]
            out[f"{column}_bin"] = pd.Series([names[c] if pd.notna(v) else None for c, v in zip(codes, values)], index=out.index)
        else:
            out[f"{column}_bin"] = pd.Series(codes, index=out.index).where(values.notna()).astype("Int64")
    return out


bin_columns = Learned(_bin_fit, _bin_apply)


# ---------- across the columns of each row ----------

ROW_STATS = ("sum", "mean", "median", "minimum", "maximum", "std", "variance", "range", "geometric-mean", "count-filled", "count-missing",
             "count-zero", "count-positive", "count-negative", "name-of-largest", "name-of-smallest", "l1-norm", "l2-norm", "entropy",
             "skew", "kurtosis", "median-absolute-deviation", "iqr", "first-filled", "last-filled", "all-equal", "all-missing", "any-missing")


def row_stats(df, columns=None, method="sum", name=""):
    """One new column summarising the chosen columns across each row."""
    if method not in ROW_STATS:
        raise ValueError("unknown method")
    chosen = pick(df, columns)
    numbers = [c for c in chosen if is_number(df[c])]
    out = df.copy()
    if method in ("count-filled", "count-missing", "first-filled", "last-filled", "all-equal", "all-missing", "any-missing"):
        part = df[chosen]
        result = {"count-filled": lambda: part.notna().sum(axis=1), "count-missing": lambda: part.isna().sum(axis=1),
                  "first-filled": lambda: part.bfill(axis=1).iloc[:, 0] if part.shape[1] else pd.Series(np.nan, index=df.index),
                  "last-filled": lambda: part.ffill(axis=1).iloc[:, -1] if part.shape[1] else pd.Series(np.nan, index=df.index),
                  "all-equal": lambda: (part.astype(str).nunique(axis=1) == 1).astype(int),
                  "all-missing": lambda: part.isna().all(axis=1).astype(int), "any-missing": lambda: part.isna().any(axis=1).astype(int)}[method]()
    else:
        if not numbers:  # nothing to summarise
            return out
        values = df[numbers].astype(float)
        with np.errstate(all="ignore"):
            result = {
                "sum": lambda: values.sum(axis=1, min_count=1), "mean": lambda: values.mean(axis=1), "median": lambda: values.median(axis=1),
                "minimum": lambda: values.min(axis=1), "maximum": lambda: values.max(axis=1), "std": lambda: values.std(axis=1),
                "variance": lambda: values.var(axis=1), "range": lambda: values.max(axis=1) - values.min(axis=1),
                "geometric-mean": lambda: np.exp(np.log(values.where(values > 0)).mean(axis=1)),
                "count-zero": lambda: (values == 0).sum(axis=1), "count-positive": lambda: (values > 0).sum(axis=1),
                "count-negative": lambda: (values < 0).sum(axis=1),
                "name-of-largest": lambda: values.idxmax(axis=1).where(values.notna().any(axis=1)),
                "name-of-smallest": lambda: values.idxmin(axis=1).where(values.notna().any(axis=1)),
                "l1-norm": lambda: values.abs().sum(axis=1), "l2-norm": lambda: np.sqrt((values ** 2).sum(axis=1)),
                "entropy": lambda: values.abs().div(values.abs().sum(axis=1).replace(0, np.nan), axis=0).pipe(lambda p: -(p * np.log2(p.where(p > 0))).sum(axis=1)),
                "skew": lambda: values.skew(axis=1), "kurtosis": lambda: values.kurt(axis=1),
                "median-absolute-deviation": lambda: values.sub(values.median(axis=1), axis=0).abs().median(axis=1),
                "iqr": lambda: values.quantile(0.75, axis=1) - values.quantile(0.25, axis=1),
            }[method]()
    out[name.strip() or f"row_{method.replace('-', '_')}"] = result
    return out


# ---------- compared with the rest of the group ----------

GROUP_STATS = ("mean", "median", "std", "minimum", "maximum", "sum", "count", "distinct-count", "most-common", "first", "last", "range",
               "difference-from-mean", "difference-from-median", "z-score-in-group", "rank-in-group", "percent-rank-in-group",
               "share-of-group-total", "ratio-to-group-mean", "is-group-maximum", "is-group-minimum", "running-share", "row-number-in-group")


def group_stats(df, columns=None, group_by="", method="mean"):
    """New columns: a statistic of the group each row belongs to, or how the row compares with its group."""
    if method not in GROUP_STATS:
        raise ValueError("unknown method")
    keys = [one(df, key.strip(), "group-by column") for key in str(group_by).split(",") if key.strip()]
    if not keys:
        raise ValueError("enter the group-by column")
    out = df.copy()
    suffix = method.replace("-", "_")
    targets = [c for c in pick(df, columns) if c not in keys]
    if method == "row-number-in-group":
        out["row_number_in_group"] = df.groupby(keys, dropna=False).cumcount() + 1
        return out
    for column in targets:
        series = df[column]
        grouped = series.groupby([df[k] for k in keys], dropna=False)
        if method in ("mean", "median", "std", "sum", "difference-from-mean", "difference-from-median", "z-score-in-group", "share-of-group-total",
                      "ratio-to-group-mean", "range", "running-share") and not is_number(series):
            continue
        with np.errstate(all="ignore"):
            if method in ("minimum", "maximum"):
                result = grouped.transform("min" if method == "minimum" else "max")
            elif method in ("mean", "median", "std", "sum", "count", "first", "last"):
                result = grouped.transform(method)
            elif method == "distinct-count":
                result = grouped.transform("nunique")
            elif method == "most-common":
                result = grouped.transform(lambda part: part.mode().iloc[0] if part.notna().any() else np.nan)
            elif method == "range":
                result = grouped.transform("max") - grouped.transform("min")
            elif method == "difference-from-mean":
                result = series - grouped.transform("mean")
            elif method == "difference-from-median":
                result = series - grouped.transform("median")
            elif method == "z-score-in-group":
                result = (series - grouped.transform("mean")) / grouped.transform("std").replace(0, np.nan)
            elif method == "rank-in-group":
                result = grouped.rank(method="min")
            elif method == "percent-rank-in-group":
                result = grouped.rank(pct=True)
            elif method == "share-of-group-total":
                result = series / grouped.transform("sum").replace(0, np.nan)
            elif method == "ratio-to-group-mean":
                result = series / grouped.transform("mean").replace(0, np.nan)
            elif method == "is-group-maximum":
                result = (series == grouped.transform("max")).astype(int)
            elif method == "is-group-minimum":
                result = (series == grouped.transform("min")).astype(int)
            else:  # running-share: cumulative total in the group divided by the group total
                result = grouped.cumsum() / grouped.transform("sum").replace(0, np.nan)
        out[f"{column}_{suffix}"] = result
    return out


# ---------- clusters and scores as new columns (learned) ----------

CLUSTER_METHODS = ("kmeans-label", "kmeans-distances", "mini-batch-kmeans-label", "gaussian-mixture-label", "gaussian-mixture-probabilities",
                   "birch-label", "bisecting-kmeans-label", "isolation-score", "local-outlier-score", "distance-to-nearest-neighbour",
                   "mean-distance-to-centre")


def _cluster_fit(train, columns=None, method="kmeans-label", clusters=5, neighbors=10):
    if method not in CLUSTER_METHODS:
        raise ValueError("unknown method")
    numbers = [c for c in pick(train, columns, "number") if train[c].nunique() > 1]
    if len(numbers) < 1:
        return {"columns": []}
    values = train[numbers].astype(float)
    median = values.median()
    values = values.fillna(median)
    mean, spread = values.mean(), values.std().replace(0, 1).fillna(1)
    scaled = ((values - mean) / spread).to_numpy()
    if len(scaled) > 5000:
        scaled = scaled[np.random.default_rng(0).choice(len(scaled), 5000, replace=False)]
    return {"columns": [str(c) for c in numbers], "median": [native(v) for v in median], "mean": [native(v) for v in mean],
            "std": [native(v) for v in spread], "reference": [[native(v) for v in row] for row in scaled], "method": method,
            "clusters": int(clusters), "neighbors": int(neighbors)}


def _cluster_apply(df, state):
    columns = [named(df, name) for name in state["columns"]]
    if not columns or any(c is None for c in columns):
        return df
    reference = np.array(state["reference"], dtype=float)
    method, k = state["method"], min(state["clusters"], len(reference))
    rows = (df[columns].astype(float).fillna(pd.Series(state["median"], index=columns)).to_numpy() - state["mean"]) / state["std"]
    out = df.copy()
    if method in ("kmeans-label", "kmeans-distances", "mean-distance-to-centre"):
        from sklearn.cluster import KMeans

        model = KMeans(n_clusters=k, n_init=3, random_state=0).fit(reference)
        distance = model.transform(rows)
        if method == "kmeans-label":
            out["cluster"] = distance.argmin(axis=1)
        elif method == "kmeans-distances":
            for i in range(distance.shape[1]):
                out[f"distance_to_cluster_{i}"] = distance[:, i]
        else:
            out["distance_to_own_centre"] = distance.min(axis=1)
    elif method == "mini-batch-kmeans-label":
        from sklearn.cluster import MiniBatchKMeans

        out["cluster"] = MiniBatchKMeans(n_clusters=k, n_init=3, random_state=0).fit(reference).predict(rows)
    elif method == "bisecting-kmeans-label":
        from sklearn.cluster import BisectingKMeans

        out["cluster"] = BisectingKMeans(n_clusters=k, random_state=0).fit(reference).predict(rows)
    elif method == "birch-label":
        from sklearn.cluster import Birch

        out["cluster"] = Birch(n_clusters=k).fit(reference).predict(rows)
    elif method in ("gaussian-mixture-label", "gaussian-mixture-probabilities"):
        from sklearn.mixture import GaussianMixture

        model = GaussianMixture(n_components=k, covariance_type="diag", random_state=0).fit(reference)
        if method == "gaussian-mixture-label":
            out["cluster"] = model.predict(rows)
        else:
            for i, column in enumerate(model.predict_proba(rows).T):
                out[f"cluster_{i}_probability"] = column
    elif method == "isolation-score":
        from sklearn.ensemble import IsolationForest

        out["isolation_score"] = -IsolationForest(random_state=0).fit(reference).score_samples(rows)
    elif method == "local-outlier-score":
        from sklearn.neighbors import LocalOutlierFactor

        out["local_outlier_score"] = -LocalOutlierFactor(n_neighbors=min(state["neighbors"], len(reference) - 1), novelty=True).fit(reference).score_samples(rows)
    else:
        from sklearn.neighbors import NearestNeighbors

        distance = NearestNeighbors(n_neighbors=2).fit(reference).kneighbors(rows)[0]
        out["distance_to_nearest_neighbour"] = np.where(distance[:, 0] == 0, distance[:, 1], distance[:, 0])
    return out


cluster_features = Learned(_cluster_fit, _cluster_apply)


# ---------- curves as new columns (learned) ----------

BASIS_METHODS = ("spline", "radial-basis-clusters", "random-fourier", "polynomial-count-sketch", "piecewise-linear-hinges", "step-functions")


def _basis_fit(train, columns=None, method="spline", count=5, degree=3):
    if method not in BASIS_METHODS:
        raise ValueError("unknown method")
    numbers = [c for c in pick(train, columns, "number") if train[c].nunique() > 2]
    if not numbers:
        return {"columns": []}
    values = train[numbers].astype(float)
    median = values.median()
    values = values.fillna(median)
    reference = values.to_numpy()
    if len(reference) > 5000:
        reference = reference[np.random.default_rng(0).choice(len(reference), 5000, replace=False)]
    return {"columns": [str(c) for c in numbers], "median": [native(v) for v in median], "method": method, "count": int(count),
            "degree": int(degree), "reference": [[native(v) for v in row] for row in reference]}


def _basis_apply(df, state):
    columns = [named(df, name) for name in state["columns"]]
    if not columns or any(c is None for c in columns):
        return df
    reference = np.array(state["reference"], dtype=float)
    rows = df[columns].astype(float).fillna(pd.Series(state["median"], index=columns)).to_numpy()
    method, count = state["method"], state["count"]
    out = df.copy()
    made = {}
    if method == "spline":
        from sklearn.preprocessing import SplineTransformer

        model = SplineTransformer(n_knots=max(count, 2), degree=min(state["degree"], 5), extrapolation="constant").fit(reference)
        parts = model.transform(rows)
        names = [f"{c}_spline{i}" for c in columns for i in range(parts.shape[1] // len(columns))]
        names = model.get_feature_names_out([str(c) for c in columns]).tolist()
        made = dict(zip(names, parts.T))
    elif method == "radial-basis-clusters":
        from sklearn.cluster import KMeans

        scale = reference.std(axis=0)
        scale[scale == 0] = 1
        model = KMeans(n_clusters=min(count, len(reference)), n_init=3, random_state=0).fit(reference / scale)
        distance = model.transform(rows / scale)
        width = np.median(model.transform(reference / scale).min(axis=1)) or 1.0
        for i in range(distance.shape[1]):
            made[f"rbf_{i}"] = np.exp(-(distance[:, i] / width) ** 2)
    elif method == "random-fourier":
        from sklearn.kernel_approximation import RBFSampler

        scale = reference.std(axis=0)
        scale[scale == 0] = 1
        parts = RBFSampler(n_components=count, random_state=0).fit(reference / scale).transform(rows / scale)
        made = {f"fourier_{i}": parts[:, i] for i in range(parts.shape[1])}
    elif method == "polynomial-count-sketch":
        from sklearn.kernel_approximation import PolynomialCountSketch

        scale = reference.std(axis=0)
        scale[scale == 0] = 1
        parts = PolynomialCountSketch(n_components=count, degree=2, random_state=0).fit(reference / scale).transform(rows / scale)
        made = {f"sketch_{i}": parts[:, i] for i in range(parts.shape[1])}
    else:  # hinges and steps at evenly spaced quantiles of each column
        for j, column in enumerate(columns):
            cuts = np.unique(np.quantile(reference[:, j], np.linspace(0, 1, count + 2)[1:-1]))
            for cut in cuts:
                made[f"{column}_{'hinge' if method == 'piecewise-linear-hinges' else 'above'}_{cut:.4g}"] = \
                    np.maximum(rows[:, j] - cut, 0) if method == "piecewise-linear-hinges" else (rows[:, j] > cut).astype(int)
    return pd.concat([out, pd.DataFrame(made, index=out.index)], axis=1)


basis_features = Learned(_basis_fit, _basis_apply)
