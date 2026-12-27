"""More ways to find unusual values: per column, across whole rows, and against a target."""
import numpy as np
import pandas as pd

from algortihms.common import Learned, named, native, one, pick
from algortihms.outliers import _outside, _rows_fit, _row_step, _scaled


# ---------- one column at a time: each method gives the (low, high) a normal value stays inside ----------

def _medcouple(values):
    """Robust measure of skew (Brys et al.) on at most 1000 values."""
    values = np.sort(values if len(values) <= 1000 else np.random.default_rng(0).choice(values, 1000, replace=False))
    median = np.median(values)
    upper, lower = values[values >= median], values[values <= median]
    if not len(upper) or not len(lower):
        return 0.0
    a, b = np.meshgrid(upper, lower)
    gap = a - b
    with np.errstate(divide="ignore", invalid="ignore"):
        kernel = np.where(gap != 0, ((a - median) - (median - b)) / gap, 0.0)
    return float(np.median(kernel))


def _qn(values):
    """Rousseeuw-Croux Qn scale: robust and does not assume a symmetric spread."""
    values = values if len(values) <= 800 else np.random.default_rng(0).choice(values, 800, replace=False)
    n = len(values)
    gaps = np.abs(values[:, None] - values[None, :])[np.triu_indices(n, 1)]
    h = n // 2 + 1
    k = h * (h - 1) // 2
    return 2.2219 * np.sort(gaps)[min(max(k - 1, 0), len(gaps) - 1)]


def _sn(values):
    values = values if len(values) <= 1500 else np.random.default_rng(0).choice(values, 1500, replace=False)
    inner = np.array([np.median(np.abs(v - values)) for v in values])
    return 1.1926 * np.median(inner)


def _chauvenet(values, factor):
    from scipy import stats

    keep = np.ones(len(values), dtype=bool)
    mean, spread = values.mean(), values.std(ddof=1) if len(values) > 1 else 0
    if spread == 0:
        return None
    keep = len(values) * 2 * stats.norm.sf(np.abs(values - mean) / spread) >= 0.5 * factor
    return values[keep] if keep.any() else None


def _esd(values, limit):
    """Rosner's generalised ESD: take away the most extreme value while it is improbably far out."""
    from scipy import stats

    kept = values.copy()
    most = max(int(len(values) * 0.1), 1)
    sizes, scores = [], []
    for _ in range(most):
        if len(kept) < 4 or kept.std(ddof=1) == 0:
            break
        distances = np.abs(kept - kept.mean())
        at = int(distances.argmax())
        scores.append(distances[at] / kept.std(ddof=1))
        sizes.append(kept[at])
        kept = np.delete(kept, at)
    n = len(values)
    found = 0
    for i, score in enumerate(scores, 1):
        p = 1 - 0.05 / (2 * (n - i + 1))
        t = stats.t.ppf(p, n - i - 1)
        critical = (n - i) * t / np.sqrt((n - i - 1 + t ** 2) * (n - i + 1))
        if score > critical:
            found = i
    if not found:
        return values
    drop = np.array(sizes[:found])
    mask = np.ones(len(values), dtype=bool)
    for value in drop:
        mask[np.flatnonzero((values == value) & mask)[0]] = False
    return values[mask]


def _peirce_ratio(n, doubtful):
    """Peirce's criterion (Gould's form): how many standard deviations out a value must be to be rejected."""
    from scipy import special

    if n < 3 or doubtful >= n:
        return 0.0
    q = (doubtful ** (doubtful / n) * (n - doubtful) ** ((n - doubtful) / n)) / n
    new, old, x2 = 1.0, 0.0, 0.0
    for _ in range(200):
        if abs(new - old) <= n * 2e-16:
            break
        lam = ((q ** n) / (new ** doubtful if new ** doubtful else 1e-6)) ** (1 / (n - doubtful))
        x2 = 1 + (n - 1 - doubtful) / doubtful * (1 - lam ** 2)
        old = new
        if x2 < 0:
            x2 = 0.0
        else:
            new = np.exp((x2 - 1) / 2) * special.erfc(np.sqrt(x2) / np.sqrt(2))
    return float(np.sqrt(x2))


def _peirce(values, factor):
    """Reject one value, then several, while each is beyond Peirce's limit; uses the mean and spread of the rest."""
    n = len(values)
    spread = values.std(ddof=1) if n > 1 else 0
    if spread == 0:
        return None
    mean = values.mean()
    rejected = 0
    for doubtful in range(1, max(int(n * 0.2), 2)):
        limit = _peirce_ratio(n, doubtful) * spread
        count = int((np.abs(values - mean) > limit).sum())
        if count >= doubtful:
            rejected = doubtful
        else:
            break
    if not rejected:
        return values
    limit = _peirce_ratio(n, rejected) * spread
    return values[np.abs(values - mean) <= limit]


def _clip(values, factor):
    """Sigma clipping: keep removing values far from the mean until none are."""
    kept = values
    for _ in range(25):
        spread = kept.std()
        if spread == 0:
            break
        inside = np.abs(kept - kept.mean()) <= factor * spread
        if inside.all():
            break
        kept = kept[inside]
    return kept


def _largest_gap(values, factor):
    """Break wherever there is a gap wider than 1.5 times the box (the middle half) between neighbouring values."""
    ordered = np.sort(values)
    q1, q3 = np.percentile(ordered, [25, 75])
    width = (q3 - q1) * 1.5 * factor
    if width <= 0:
        return None
    big = np.flatnonzero(np.diff(ordered) > width)
    if not len(big):
        return ordered
    middle = len(ordered) // 2
    low = max([b + 1 for b in big if b < middle], default=0)
    high = min([b + 1 for b in big if b >= middle], default=len(ordered))
    return ordered[low:high]


COLUMN_METHODS = ("tukey-far", "adjusted-boxplot", "modified-zscore", "double-mad", "qn-estimator", "sn-estimator",
                  "sigma-clipping", "median-ratio", "log-zscore", "yeo-johnson-iqr", "trimmed-zscore", "winsorized-zscore",
                  "mean-abs-deviation", "chauvenet", "peirce", "generalized-esd", "skew-adjusted-sigma", "percentile-gap",
                  "largest-gap", "hdr-density")


STANDARD = {"tukey-far": 3, "adjusted-boxplot": 1.5, "modified-zscore": 3.5, "double-mad": 3, "qn-estimator": 3, "sn-estimator": 3,
            "sigma-clipping": 3, "median-ratio": 5, "log-zscore": 3, "yeo-johnson-iqr": 1.5, "trimmed-zscore": 3,
            "winsorized-zscore": 3, "mean-abs-deviation": 3, "chauvenet": 1, "peirce": 1, "generalized-esd": 1,
            "skew-adjusted-sigma": 3, "percentile-gap": 1.5, "largest-gap": 1, "hdr-density": 1}


def _column_limits(series, method, factor):
    values = series.dropna().astype(float).to_numpy()
    if len(values) < 4:
        return None
    mean, spread, median = values.mean(), values.std(), np.median(values)
    q1, q3 = np.percentile(values, [25, 75])
    if method == "tukey-far":  # outside the "far out" fences, three times the box
        return q1 - factor * (q3 - q1), q3 + factor * (q3 - q1)
    if method == "adjusted-boxplot":  # fences bend with the skew (Hubert & Vandervieren)
        mc = _medcouple(values)
        iqr = q3 - q1
        low, high = (-4, 3) if mc >= 0 else (-3, 4)
        return q1 - factor * np.exp(low * mc) * iqr, q3 + factor * np.exp(high * mc) * iqr
    if method == "modified-zscore":
        spread = np.median(np.abs(values - median))
        mean_spread = np.mean(np.abs(values - median))
        scale = spread / 0.6745 if spread > 0 else mean_spread / 0.7979 if mean_spread > 0 else 0
        return (median - factor * scale, median + factor * scale) if scale else None
    if method == "double-mad":  # a spread for each side, so skewed data is judged fairly
        left, right = values[values <= median], values[values >= median]
        low_mad, high_mad = np.median(np.abs(left - median)), np.median(np.abs(right - median))
        if not low_mad or not high_mad:
            return None
        return median - factor * 1.4826 * low_mad, median + factor * 1.4826 * high_mad
    if method in ("qn-estimator", "sn-estimator"):
        scale = _qn(values) if method == "qn-estimator" else _sn(values)
        return (median - factor * scale, median + factor * scale) if scale else None
    if method == "sigma-clipping":
        kept = _clip(values, factor)
        return (kept.min(), kept.max()) if len(kept) else None
    if method == "median-ratio":  # more than `factor` times the median away, for positive data
        return (median / factor, median * factor) if median > 0 and values.min() >= 0 else None
    if method == "log-zscore":
        if values.min() <= 0:
            return None
        logs = np.log(values)
        return (np.exp(logs.mean() - factor * logs.std()), np.exp(logs.mean() + factor * logs.std())) if logs.std() else None
    if method == "yeo-johnson-iqr":  # make the shape more normal first, then use the box
        from sklearn.preprocessing import PowerTransformer

        model = PowerTransformer(method="yeo-johnson").fit(values.reshape(-1, 1))
        moved = model.transform(values.reshape(-1, 1)).ravel()
        a, b = np.percentile(moved, [25, 75])
        edges = np.array([[a - factor * (b - a)], [b + factor * (b - a)]])
        reach = (values.max() - values.min()) * 5 or 1.0
        grid = np.linspace(values.min() - reach, values.max() + reach, 4000)
        mapped = model.transform(grid.reshape(-1, 1)).ravel()  # the shape change only rises, so it can be read backwards
        low, high = np.interp(edges.ravel(), mapped, grid)
        return low, high
    if method in ("trimmed-zscore", "winsorized-zscore"):
        lo, hi = np.percentile(values, [5, 95])
        inner = values[(values >= lo) & (values <= hi)] if method == "trimmed-zscore" else np.clip(values, lo, hi)
        centre, scale = inner.mean(), inner.std() / (0.7894 if method == "trimmed-zscore" else 0.9118)
        return (centre - factor * scale, centre + factor * scale) if scale else None
    if method == "mean-abs-deviation":
        scale = np.mean(np.abs(values - mean))
        return (mean - factor * 1.2533 * scale, mean + factor * 1.2533 * scale) if scale else None
    if method in ("chauvenet", "peirce", "generalized-esd", "largest-gap"):
        kept = {"chauvenet": lambda: _chauvenet(values, factor), "peirce": lambda: _peirce(values, factor),
                "generalized-esd": lambda: _esd(values, factor), "largest-gap": lambda: _largest_gap(values, factor)}[method]()
        return (kept.min(), kept.max()) if kept is not None and len(kept) else None
    if method == "skew-adjusted-sigma":  # separate widths either side, scaled by each side's own spread
        left, right = values[values <= mean], values[values >= mean]
        lo_scale = np.sqrt(np.mean((left - mean) ** 2)) if len(left) else 0
        hi_scale = np.sqrt(np.mean((right - mean) ** 2)) if len(right) else 0
        return (mean - factor * lo_scale, mean + factor * hi_scale) if lo_scale and hi_scale else None
    if method == "percentile-gap":  # beyond the 5-95 range extended by `factor` times its width
        lo, hi = np.percentile(values, [5, 95])
        return lo - factor * (hi - lo) / 2, hi + factor * (hi - lo) / 2
    if method == "hdr-density":  # values in the thinnest-populated stretches of the range
        counts, edges = np.histogram(values, bins=max(int(np.sqrt(len(values))), 5))
        dense = np.flatnonzero(counts >= counts.max() / (factor * 10))
        return (edges[dense.min()], edges[dense.max() + 1]) if len(dense) else None
    raise ValueError("unknown method")


def _column_fit(train, columns=None, method="tukey-far", factor=0, action="remove"):
    if method not in COLUMN_METHODS:
        raise ValueError("unknown method")
    factor = float(factor) if factor else STANDARD[method]
    found, skipped = {}, []
    for column in pick(train, columns, "number"):
        try:
            limits = _column_limits(train[column], method, float(factor))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            limits = None
        if limits and all(l is not None and np.isfinite(l) for l in limits) and limits[0] < limits[1]:
            found[str(column)] = [native(limits[0]), native(limits[1])]
        else:
            skipped.append(str(column))
    return {"limits": found, "action": action, "skipped": skipped, "method": method}


def _column_apply(df, state):
    out = df.copy()
    keep = np.ones(len(df), dtype=bool)
    if state.get("skipped"):
        out.attrs["note"] = f"{state['method']} does not apply to: {', '.join(state['skipped'])}"
    for name, limits in state["limits"].items():
        column = named(out, name)
        if column is None:
            continue
        bad = _outside(out[column], limits)
        if not bad.any() and state["action"] != "flag":
            continue
        if state["action"] == "flag":
            out[f"{column}_outlier"] = bad.astype(int)
        elif state["action"] == "cap":
            values = out[column]
            if pd.api.types.is_integer_dtype(values) and not all(float(x).is_integer() for x in limits):
                values = values.astype(float)
            out[column] = values.clip(limits[0], limits[1])
        elif state["action"] in ("blank", "median"):
            values = out[column]
            if state["action"] == "median":
                inside = pd.to_numeric(values, errors="coerce")[~bad].median()
                replacement = pd.Series(inside, index=values.index)
                out[column] = values.astype(float).where(~bad, replacement)
            else:
                out[column] = values.mask(bad)
        else:
            keep &= ~bad
    return out[keep]


column_outliers = Learned(_column_fit, _column_apply)


# ---------- whole rows: each method gives every row a score, higher = stranger ----------

def _neighbour_distances(reference, rows, k):
    """Distances to the k nearest reference rows. A row that is itself in the reference is not its own neighbour."""
    from sklearn.neighbors import NearestNeighbors

    k = max(min(int(k), len(reference) - 1), 1)
    model = NearestNeighbors(n_neighbors=k + 1).fit(reference)
    distances, indices = model.kneighbors(rows)
    own = distances[:, 0] == 0
    out_d, out_i = np.where(own[:, None], distances[:, 1:], distances[:, :-1]), np.where(own[:, None], indices[:, 1:], indices[:, :-1])
    return out_d, out_i


def _knn_largest(reference, rows, state):
    return _neighbour_distances(reference, rows, state["neighbors"])[0][:, -1]


def _knn_mean(reference, rows, state):
    return _neighbour_distances(reference, rows, state["neighbors"])[0].mean(axis=1)


def _knn_median(reference, rows, state):
    return np.median(_neighbour_distances(reference, rows, state["neighbors"])[0], axis=1)


def _knn_cosine(reference, rows, state):
    from sklearn.neighbors import NearestNeighbors

    k = max(min(int(state["neighbors"]), len(reference) - 1), 1)
    distances = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(reference).kneighbors(rows)[0]
    own = distances[:, 0] < 1e-12
    return np.where(own, distances[:, -1], distances[:, -2]) if k > 1 else distances[:, -1]


def _ldof(reference, rows, state):
    """Local distance-based outlier factor: distance to neighbours compared with how far they are from each other."""
    distances, indices = _neighbour_distances(reference, rows, state["neighbors"])
    outer = distances.mean(axis=1)
    inner = np.zeros(len(rows))
    k = indices.shape[1]
    for i in range(len(rows)):
        pairs = np.linalg.norm(reference[indices[i]][:, None] - reference[indices[i]][None, :], axis=2)
        inner[i] = pairs.sum() / max(k * (k - 1), 1)
    return outer / np.maximum(inner, 1e-12)


def _loop(reference, rows, state):
    """Local outlier probability: how likely a row's neighbourhood is much sparser than its neighbours'."""
    from scipy.special import erf

    d_ref, i_ref = _neighbour_distances(reference, reference, state["neighbors"])
    pdist_ref = 3 * np.sqrt((d_ref ** 2).mean(axis=1))  # a probabilistic distance for each reference row
    plof_ref = pdist_ref / np.maximum(pdist_ref[i_ref].mean(axis=1), 1e-12) - 1
    nplof = 3 * np.sqrt(np.mean(plof_ref ** 2))
    d_row, i_row = _neighbour_distances(reference, rows, state["neighbors"])
    pdist = 3 * np.sqrt((d_row ** 2).mean(axis=1))
    plof = pdist / np.maximum(pdist_ref[i_row].mean(axis=1), 1e-12) - 1
    return np.maximum(0, erf(plof / max(nplof * np.sqrt(2), 1e-12)))


def _odin(reference, rows, state):
    """In-degree: a row that few reference rows count among their nearest neighbours is odd (score is the negative count)."""
    d_ref, _ = _neighbour_distances(reference, reference, state["neighbors"])
    radius = d_ref[:, -1]
    from sklearn.neighbors import NearestNeighbors

    model = NearestNeighbors(radius=float(radius.max())).fit(reference)
    distances, indices = model.radius_neighbors(rows)
    counts = np.array([(d <= radius[i]).sum() for d, i in zip(distances, indices)])
    return -counts.astype(float)


def _abod(reference, rows, state):
    """Angle-based: a row inside the crowd sees others from many directions; an outlier sees them in one."""
    distances, indices = _neighbour_distances(reference, rows, min(int(state["neighbors"]), 30))
    scores = np.zeros(len(rows))
    for i in range(len(rows)):
        vectors = reference[indices[i]] - rows[i]
        norms = np.einsum("ij,ij->i", vectors, vectors)
        norms = np.maximum(norms, 1e-12)
        dots = vectors @ vectors.T / (norms[:, None] * norms[None, :])
        weights = 1 / np.sqrt(norms[:, None] * norms[None, :])
        upper = np.triu_indices(len(vectors), 1)
        w = weights[upper]
        values = dots[upper]
        mean = (values * w).sum() / w.sum()
        scores[i] = -((w * (values - mean) ** 2).sum() / w.sum())
    return scores


def _hbos(reference, rows, state):
    """Histogram-based: how unlikely each value is among its own column's values, added up."""
    bins = max(int(np.sqrt(len(reference))), 5)
    total = np.zeros(len(rows))
    for j in range(reference.shape[1]):
        counts, edges = np.histogram(reference[:, j], bins=bins)
        density = (counts + 1e-3) / (counts.sum() * np.diff(edges))
        density = density / density.max()
        at = np.clip(np.searchsorted(edges, rows[:, j], side="right") - 1, 0, bins - 1)
        outside = (rows[:, j] < edges[0]) | (rows[:, j] > edges[-1])
        total += np.where(outside, -np.log(1e-3), -np.log(density[at]))
    return total


def _tails(reference, rows):
    left, right = np.empty(rows.shape), np.empty(rows.shape)
    for j in range(reference.shape[1]):
        ordered = np.sort(reference[:, j])
        n = len(ordered)
        left[:, j] = (np.searchsorted(ordered, rows[:, j], side="right") + 1) / (n + 2)
        right[:, j] = (n - np.searchsorted(ordered, rows[:, j], side="left") + 1) / (n + 2)
    return -np.log(left), -np.log(right)


def _ecod(reference, rows, state):
    """Empirical cumulative distributions: how far into the tail each column's value is, in either direction."""
    from scipy.stats import skew

    left, right = _tails(reference, rows)
    skewed = np.sign(skew(reference, axis=0))
    auto = np.where(skewed < 0, left, right)
    return np.maximum.reduce([left.sum(axis=1), right.sum(axis=1), auto.sum(axis=1)])


def _loda(reference, rows, state):
    """Lightweight online detector: many one-dimensional histograms on random projections."""
    random = np.random.default_rng(0)
    d = reference.shape[1]
    cuts = max(int(np.sqrt(d)), 1)
    bins = max(int(np.sqrt(len(reference))), 5)
    total = np.zeros(len(rows))
    for _ in range(100):
        direction = np.zeros(d)
        use = random.choice(d, cuts, replace=False)
        direction[use] = random.normal(size=cuts)
        projected = reference @ direction
        counts, edges = np.histogram(projected, bins=bins)
        density = (counts + 1e-3) / (counts.sum() * np.diff(edges))
        mine = rows @ direction
        at = np.clip(np.searchsorted(edges, mine, side="right") - 1, 0, bins - 1)
        outside = (mine < edges[0]) | (mine > edges[-1])
        total += np.where(outside, -np.log(1e-3 / (counts.sum() * np.diff(edges).mean())), -np.log(density[at]))
    return total / 100


def _pca_parts(reference, state, variance=0.9):
    from sklearn.decomposition import PCA

    model = PCA(n_components=min(reference.shape[1], len(reference) - 1), random_state=0).fit(reference)
    return model, int(np.searchsorted(np.cumsum(model.explained_variance_ratio_), variance) + 1)


def _pca_error(reference, rows, state):
    """Reconstruction error: how badly the main directions of the data can rebuild the row."""
    model, keep = _pca_parts(reference, state)
    parts = model.components_[:keep]
    centred = rows - model.mean_
    return ((centred - centred @ parts.T @ parts) ** 2).sum(axis=1)


def _pca_t2(reference, rows, state):
    """Hotelling's T²: how far a row is along the main directions, in units of their spread."""
    model, keep = _pca_parts(reference, state)
    projected = (rows - model.mean_) @ model.components_[:keep].T
    return (projected ** 2 / np.maximum(model.explained_variance_[:keep], 1e-12)).sum(axis=1)


def _pca_minor(reference, rows, state):
    """Distance along the minor directions, which normal rows barely use."""
    model, keep = _pca_parts(reference, state)
    if keep >= len(model.components_):
        keep = max(len(model.components_) - 1, 1)
    projected = (rows - model.mean_) @ model.components_[keep:].T
    return (projected ** 2 / np.maximum(model.explained_variance_[keep:], 1e-12)).sum(axis=1)


def _kernel_pca(reference, rows, state):
    from sklearn.decomposition import KernelPCA

    sample = reference if len(reference) <= 800 else reference[np.random.default_rng(0).choice(len(reference), 800, replace=False)]
    model = KernelPCA(n_components=max(min(reference.shape[1], 5), 1), kernel="rbf", fit_inverse_transform=True, random_state=0).fit(sample)
    return ((rows - model.inverse_transform(model.transform(rows))) ** 2).sum(axis=1)


def _gmm(reference, rows, state):
    from sklearn.mixture import GaussianMixture

    parts = max(min(int(state["neighbors"]) // 5 or 3, len(reference) // 20), 1)
    return -GaussianMixture(n_components=parts, covariance_type="diag", random_state=0).fit(reference).score_samples(rows)


def _kmeans(reference, rows, state):
    from sklearn.cluster import KMeans

    model = KMeans(n_clusters=max(min(8, len(reference) // 10), 1), n_init=1, random_state=0).fit(reference)
    return model.transform(rows).min(axis=1)


def _cblof(reference, rows, state):
    """Cluster-based local outlier factor: rows in small clusters are measured to the nearest big one."""
    from sklearn.cluster import KMeans

    model = KMeans(n_clusters=max(min(8, len(reference) // 10), 2), n_init=1, random_state=0).fit(reference)
    sizes = np.bincount(model.labels_, minlength=len(model.cluster_centers_))
    order = np.argsort(-sizes)
    covered, big = 0, []
    for index in order:
        big.append(index)
        covered += sizes[index]
        if covered >= 0.9 * len(reference):
            break
    to_all = model.transform(rows)
    nearest = to_all.argmin(axis=1)
    to_big = to_all[:, big].min(axis=1)
    mine = to_all[np.arange(len(rows)), nearest]
    in_big = np.isin(nearest, big)
    return np.where(in_big, mine, to_big)


def _density(reference, rows, state):
    from sklearn.neighbors import KernelDensity

    scale = 1.06 * len(reference) ** (-1 / (4 + reference.shape[1]))
    return -KernelDensity(bandwidth=max(scale, 0.05)).fit(reference).score_samples(rows)


def _autoencoder(reference, rows, state):
    """A small neural network learns to copy rows through a narrow middle; rows it copies badly are unusual."""
    from sklearn.neural_network import MLPRegressor

    d = reference.shape[1]
    middle = max(d // 2, 1)
    model = MLPRegressor(hidden_layer_sizes=(max(d, 4), middle, max(d, 4)), max_iter=200, random_state=0, early_stopping=False).fit(reference, reference)
    return ((rows - model.predict(rows)) ** 2).sum(axis=1)


def _leverage(reference, rows, state):
    """Hat-matrix leverage: how much a row pulls on a straight-line fit."""
    centre = reference.mean(axis=0)
    inverse = np.linalg.pinv((reference - centre).T @ (reference - centre))
    moved = rows - centre
    return np.einsum("ij,jk,ik->i", moved, inverse, moved)


def _max_robust_z(reference, rows, state):
    centre = np.median(reference, axis=0)
    spread = np.median(np.abs(reference - centre), axis=0) * 1.4826
    spread = np.where(spread > 0, spread, 1)
    return (np.abs(rows - centre) / spread).max(axis=1)


def _manhattan_centre(reference, rows, state):
    """Distance to the middle row (spatial median), summing the columns."""
    centre = np.median(reference, axis=0)
    return np.abs(rows - centre).sum(axis=1)


def _bagged_lof(reference, rows, state):
    """Feature bagging: local outlier factor on random halves of the columns, averaged."""
    from sklearn.neighbors import LocalOutlierFactor

    random = np.random.default_rng(0)
    d = reference.shape[1]
    total = np.zeros(len(rows))
    rounds = 10
    for _ in range(rounds):
        use = random.choice(d, max(d // 2, 1), replace=False) if d > 1 else np.array([0])
        k = max(min(int(state["neighbors"]), len(reference) - 1), 1)
        model = LocalOutlierFactor(n_neighbors=k, novelty=True).fit(reference[:, use])
        total += -model.score_samples(rows[:, use])
    return total / rounds


def _sgd_svm(reference, rows, state):
    from sklearn.kernel_approximation import Nystroem
    from sklearn.linear_model import SGDOneClassSVM
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(Nystroem(gamma=1 / reference.shape[1], n_components=min(100, len(reference)), random_state=0),
                          SGDOneClassSVM(nu=0.05, random_state=0)).fit(reference)
    return -model.decision_function(rows)


def _extended_forest(reference, rows, state):
    """Isolation forest on randomly rotated columns, so cuts are not stuck to the axes."""
    from sklearn.ensemble import IsolationForest

    random = np.random.default_rng(0)
    d = reference.shape[1]
    total = np.zeros(len(rows))
    for i in range(5):
        rotation, _ = np.linalg.qr(random.normal(size=(d, d)))
        model = IsolationForest(n_estimators=60, random_state=i).fit(reference @ rotation)
        total += -model.score_samples(rows @ rotation)
    return total / 5


SCORERS = {"knn-distance": _knn_largest, "knn-mean": _knn_mean, "knn-median": _knn_median, "knn-cosine": _knn_cosine,
           "ldof": _ldof, "loop": _loop, "odin": _odin, "abod": _abod, "bagged-lof": _bagged_lof, "hbos": _hbos,
           "ecod": _ecod, "loda": _loda, "pca-error": _pca_error, "pca-t2": _pca_t2, "pca-minor": _pca_minor,
           "kernel-pca": _kernel_pca, "gaussian-mixture": _gmm, "kmeans-distance": _kmeans, "cblof": _cblof,
           "kernel-density": _density, "autoencoder": _autoencoder, "leverage": _leverage, "max-robust-z": _max_robust_z,
           "manhattan-median": _manhattan_centre, "sgd-svm": _sgd_svm, "extended-isolation": _extended_forest}
ROW_METHODS = tuple(SCORERS)


def _scored(reference, rows, state):
    scores = SCORERS[state["method"]](reference, rows, state)
    cut = np.quantile(SCORERS[state["method"]](reference, reference, state), 1 - state["percent"] / 100)
    return np.asarray(scores) > cut


def _score_fit(train, columns=None, method="ecod", percent=5, neighbors=20, action="remove"):
    if method not in SCORERS:
        raise ValueError("unknown method")
    if not 0 < percent <= 50:
        raise ValueError("percent must be between 0 and 50")
    return _rows_fit(train, columns, action, method=method, percent=float(percent), neighbors=int(neighbors))


row_outliers = Learned(_score_fit, _row_step(_scored, minimum_rows=30))


# ---------- against a target: rows that a straight-line fit cannot explain ----------

REGRESSION_METHODS = ("studentised-residual", "cooks-distance", "dffits", "huber-residual", "ransac-residual", "theil-sen-residual")


def _design(df, state):
    columns = state["columns"]
    x = np.empty((len(df), len(columns)))
    for i, name in enumerate(columns):
        column = named(df, name)
        values = pd.to_numeric(df[column], errors="coerce") if column is not None else pd.Series(np.nan, index=df.index)
        x[:, i] = values.fillna(state["median"][i]).to_numpy(dtype=float)
    return np.column_stack([np.ones(len(df)), x])


def _regression_fit(train, target="", method="studentised-residual", limit=3.0, action="remove"):
    if method not in REGRESSION_METHODS:
        raise ValueError("unknown method")
    name = one(train, target, "target column")
    columns = [c for c in pick(train, kind="number") if c != name and train[c].notna().any()]
    if not columns:
        raise ValueError("needs at least one number column besides the target")
    y_all = pd.to_numeric(train[name], errors="coerce")
    if y_all.notna().sum() < 0.5 * train[name].notna().sum():
        raise ValueError("the target must be a number column")
    median = [native(train[c].astype(float).median()) for c in columns]
    state = {"target": str(name), "columns": [str(c) for c in columns], "median": median, "method": method, "limit": float(limit), "action": action}
    x = _design(train, state)[y_all.notna().to_numpy()]
    y = y_all.dropna().to_numpy(dtype=float)
    if len(y) < len(columns) + 5:
        raise ValueError("too few rows with a target value")
    x = np.nan_to_num(x)
    if method in ("huber-residual", "ransac-residual", "theil-sen-residual"):
        from sklearn.linear_model import HuberRegressor, RANSACRegressor, TheilSenRegressor

        inner = x[:, 1:]
        model = {"huber-residual": lambda: HuberRegressor(max_iter=500), "ransac-residual": lambda: RANSACRegressor(random_state=0),
                 "theil-sen-residual": lambda: TheilSenRegressor(random_state=0, max_subpopulation=2000)}[method]().fit(inner, y)
        coefficients = np.concatenate([[model.intercept_ if method != "ransac-residual" else model.estimator_.intercept_],
                                       model.coef_ if method != "ransac-residual" else model.estimator_.coef_])
        residuals = y - x @ coefficients
        scale = np.median(np.abs(residuals - np.median(residuals))) * 1.4826 or residuals.std() or 1.0
        state.update(coefficients=[native(c) for c in coefficients], scale=native(scale))
        return state
    coefficients, *_ = np.linalg.lstsq(x, y, rcond=None)
    residuals = y - x @ coefficients
    n, p = x.shape
    sigma2 = (residuals ** 2).sum() / max(n - p, 1)
    state.update(coefficients=[native(c) for c in coefficients], sigma2=native(sigma2) or 1.0, n=n, p=p,
                 inverse=[[native(v) for v in row] for row in np.linalg.pinv(x.T @ x)])
    return state


def _regression_apply(df, state):
    name = named(df, state["target"])
    if name is None:
        return df
    x = np.nan_to_num(_design(df, state))
    y = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
    residuals = y - x @ np.array(state["coefficients"], dtype=float)
    method = state["method"]
    if "scale" in state:
        bad = np.abs(residuals) / state["scale"] > state["limit"]
    else:
        inverse = np.array(state["inverse"], dtype=float)
        h = np.clip(np.einsum("ij,jk,ik->i", x, inverse, x), 0, 0.999999)
        s2, n, p = state["sigma2"], state["n"], state["p"]
        t = residuals / np.sqrt(np.maximum(s2 * (1 - h), 1e-12))
        if method == "studentised-residual":
            bad = np.abs(t) > state["limit"]
        elif method == "cooks-distance":
            bad = t ** 2 / p * h / (1 - h) > 4 / n * (state["limit"] / 3)
        else:  # dffits
            bad = np.abs(t * np.sqrt(h / (1 - h))) > 2 * np.sqrt(p / n) * (state["limit"] / 3)
    bad = np.where(np.isnan(y), False, bad)
    if state["action"] == "flag":
        out = df.copy()
        out["is_outlier"] = bad.astype(int)
        return out
    if state["action"] == "blank":
        out = df.copy()
        out[name] = out[name].mask(bad)
        return out
    return df[~bad]


regression_outliers = Learned(_regression_fit, _regression_apply)
