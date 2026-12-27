"""Choosing which columns to keep, and squeezing many columns into a few."""
import numpy as np
import pandas as pd

from algortihms.common import REFERENCE_ROWS, Learned, as_key, is_number, named, native, one, pick

MAX_ROWS = 3000


# ---------- the data every method works from ----------

def _prepare(train, columns, target, supervised):
    name = one(train, target, "target column") if supervised or str(target).strip() else None
    numbers = [c for c in pick(train, columns, "number") if c != name and train[c].nunique() > 1]
    if len(numbers) < 2:
        return None
    rows = train
    if name is not None:
        rows = train[train[name].notna()]
    if len(rows) > MAX_ROWS:
        rows = rows.sample(MAX_ROWS, random_state=0)
    values = rows[numbers].astype(float)
    values = values.fillna(values.median())
    spread = values.std().replace(0, 1).fillna(1)
    x = ((values - values.mean()) / spread).to_numpy()
    y, task = None, None
    if name is not None:
        outcome = rows[name]
        if is_number(outcome) and outcome.nunique() > 10:
            y, task = outcome.astype(float).to_numpy(), "regression"
        else:
            y, task = pd.factorize(as_key(outcome))[0], "classification"
    return name, numbers, x, y, task


def _classes_need(task, method):
    if task != "classification":
        raise ValueError(f"{method} needs a class target (text, or a number with 10 or fewer different values)")


def _binary(y, method):
    if len(np.unique(y)) != 2:
        raise ValueError(f"{method} needs a target with exactly two values")


# ---------- scores: one number per column, bigger is better ----------

def _anova(x, y, task):
    from sklearn.feature_selection import f_classif, f_regression

    return np.nan_to_num((f_classif if task == "classification" else f_regression)(x, y)[0])


def _pearson(x, y, task):
    return np.abs([np.corrcoef(x[:, j], y)[0, 1] for j in range(x.shape[1])])


def _spearman(x, y, task):
    from scipy.stats import spearmanr

    return np.abs([spearmanr(x[:, j], y)[0] for j in range(x.shape[1])])


def _kendall(x, y, task):
    from scipy.stats import kendalltau

    cut = slice(0, 1500)
    return np.abs([kendalltau(x[cut, j], y[cut])[0] for j in range(x.shape[1])])


def _distance_correlation(x, y, task):
    def centred(a):
        d = np.abs(a[:, None] - a[None, :])
        return d - d.mean(axis=0) - d.mean(axis=1)[:, None] + d.mean()

    cut = slice(0, 800)
    b = centred(y[cut].astype(float))
    out = []
    for j in range(x.shape[1]):
        a = centred(x[cut, j])
        out.append(np.sqrt(max((a * b).mean(), 0) / max(np.sqrt((a * a).mean() * (b * b).mean()), 1e-12)))
    return np.array(out)


def _mutual_information(x, y, task):
    from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

    return (mutual_info_classif if task == "classification" else mutual_info_regression)(x, y, random_state=0)


def _fisher(x, y, task):
    _classes_need(task, "fisher-score")
    overall = x.mean(axis=0)
    between, within = np.zeros(x.shape[1]), np.zeros(x.shape[1])
    for label in np.unique(y):
        part = x[y == label]
        between += len(part) * (part.mean(axis=0) - overall) ** 2
        within += len(part) * part.var(axis=0)
    return between / np.maximum(within, 1e-12)


def _kruskal(x, y, task):
    from scipy.stats import kruskal

    _classes_need(task, "kruskal-wallis")
    groups = [np.flatnonzero(y == label) for label in np.unique(y)]
    return np.nan_to_num([kruskal(*[x[g, j] for g in groups])[0] for j in range(x.shape[1])])


def _mann_whitney(x, y, task):
    from scipy.stats import mannwhitneyu

    _classes_need(task, "mann-whitney")
    _binary(y, "mann-whitney")
    a, b = x[y == 0], x[y == 1]
    return np.abs([mannwhitneyu(a[:, j], b[:, j])[0] / (len(a) * len(b)) - 0.5 for j in range(x.shape[1])])


def _welch(x, y, task):
    from scipy.stats import ttest_ind

    _classes_need(task, "welch-t")
    _binary(y, "welch-t")
    return np.abs(np.nan_to_num([ttest_ind(x[y == 0][:, j], x[y == 1][:, j], equal_var=False)[0] for j in range(x.shape[1])]))


def _auc(x, y, task):
    from sklearn.metrics import roc_auc_score

    _classes_need(task, "roc-auc")
    _binary(y, "roc-auc")
    return np.abs([roc_auc_score(y, x[:, j]) - 0.5 for j in range(x.shape[1])])


def _ks(x, y, task):
    from scipy.stats import ks_2samp

    _classes_need(task, "ks-statistic")
    _binary(y, "ks-statistic")
    return np.array([ks_2samp(x[y == 0][:, j], x[y == 1][:, j])[0] for j in range(x.shape[1])])


def _r_squared(x, y, task):
    return np.array([np.corrcoef(x[:, j], y)[0, 1] ** 2 for j in range(x.shape[1])])


def _binned(column, bins=10):
    return pd.qcut(pd.Series(column).rank(method="first"), bins, labels=False, duplicates="drop").to_numpy()


def _entropy(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def _info_gain_parts(x, y):
    base = _entropy(y)
    gains, splits, entropies = [], [], []
    for j in range(x.shape[1]):
        bins = _binned(x[:, j])
        conditional = sum((bins == b).mean() * _entropy(y[bins == b]) for b in np.unique(bins))
        gains.append(base - conditional)
        splits.append(_entropy(bins))
        entropies.append(_entropy(bins))
    return np.array(gains), np.array(splits), base


def _information_gain(x, y, task):
    _classes_need(task, "information-gain")
    return _info_gain_parts(x, y)[0]


def _gain_ratio(x, y, task):
    _classes_need(task, "gain-ratio")
    gain, split, _ = _info_gain_parts(x, y)
    return gain / np.maximum(split, 1e-12)


def _symmetrical_uncertainty(x, y, task):
    _classes_need(task, "symmetrical-uncertainty")
    gain, split, base = _info_gain_parts(x, y)
    return 2 * gain / np.maximum(split + base, 1e-12)


def _information_value(x, y, task):
    _classes_need(task, "information-value")
    _binary(y, "information-value")
    out = []
    for j in range(x.shape[1]):
        bins = _binned(x[:, j])
        total = 0.0
        for b in np.unique(bins):
            good = ((y == 0) & (bins == b)).sum() + 0.5
            bad = ((y == 1) & (bins == b)).sum() + 0.5
            total += (good / ((y == 0).sum() + 0.5) - bad / ((y == 1).sum() + 0.5)) * np.log((good / ((y == 0).sum() + 0.5)) / (bad / ((y == 1).sum() + 0.5)))
        out.append(total)
    return np.array(out)


def _relief(x, y, task):
    """ReliefF: a good column differs between a row and its nearest rows of another class, not between near rows of its own class."""
    from sklearn.neighbors import NearestNeighbors

    cut = min(len(x), 800)
    x, y = x[:cut], y[:cut]
    k = 5
    weights = np.zeros(x.shape[1])
    ranges = np.maximum(x.max(axis=0) - x.min(axis=0), 1e-12)
    if task == "classification":
        for label in np.unique(y):
            members = np.flatnonzero(y == label)
            others = np.flatnonzero(y != label)
            if len(members) < 2 or not len(others):
                continue
            hit = NearestNeighbors(n_neighbors=min(k + 1, len(members))).fit(x[members]).kneighbors(x[members], return_distance=False)[:, 1:]
            miss = NearestNeighbors(n_neighbors=min(k, len(others))).fit(x[others]).kneighbors(x[members], return_distance=False)
            for row, h, m in zip(members, hit, miss):
                weights += (np.abs(x[row] - x[others[m]]).mean(axis=0) - np.abs(x[row] - x[members[h]]).mean(axis=0)) / ranges
        return weights / len(x)
    near = NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x, return_distance=False)[:, 1:]
    spread = max(y.max() - y.min(), 1e-12)
    n_dc, n_da = 0.0, np.zeros(x.shape[1])
    n_dc_da = np.zeros(x.shape[1])
    for i, neighbours in enumerate(near):
        diff_y = np.abs(y[i] - y[neighbours]) / spread
        n_dc += diff_y.mean()
        diff_x = np.abs(x[i] - x[neighbours]) / ranges
        n_da += diff_x.mean(axis=0)
        n_dc_da += (diff_y[:, None] * diff_x).mean(axis=0)
    m = len(x)
    return n_dc_da / max(n_dc, 1e-12) - (n_da - n_dc_da) / max(m - n_dc, 1e-12)


def _mean_abs_difference(x, y, task):
    return np.abs(x - x.mean(axis=0)).mean(axis=0)


def _dispersion_ratio(x, y, task):
    shifted = x - x.min(axis=0) + 1  # arithmetic mean divided by geometric mean: bigger means more spread
    return shifted.mean(axis=0) / np.exp(np.log(shifted).mean(axis=0))


def _laplacian(x, y, task):
    """Laplacian score: a good column varies smoothly between close rows. Smaller is better, so it is negated."""
    from sklearn.neighbors import kneighbors_graph

    cut = x[:1500]
    graph = kneighbors_graph(cut, 5, mode="connectivity", include_self=False)
    s = 0.5 * (graph + graph.T).toarray()
    s = (s > 0).astype(float)
    d = s.sum(axis=1)
    laplacian = np.diag(d) - s
    out = []
    for j in range(cut.shape[1]):
        f = cut[:, j]
        f = f - (f @ d) / d.sum()
        out.append((f @ laplacian @ f) / max(f @ (d * f), 1e-12))
    return -np.array(out)


def _tree_importance(maker):
    def score(x, y, task):
        return maker(task).fit(x, y).feature_importances_

    return score


def _forest(task):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    return (RandomForestClassifier if task == "classification" else RandomForestRegressor)(n_estimators=100, max_depth=10, random_state=0, n_jobs=1)


def _extra(task):
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
    return (ExtraTreesClassifier if task == "classification" else ExtraTreesRegressor)(n_estimators=100, max_depth=10, random_state=0, n_jobs=1)


def _boosting(task):
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    return (GradientBoostingClassifier if task == "classification" else GradientBoostingRegressor)(n_estimators=60, max_depth=3, random_state=0)


def _gini(task):
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    return (DecisionTreeClassifier if task == "classification" else DecisionTreeRegressor)(max_depth=8, random_state=0)


def _permutation(x, y, task):
    from sklearn.inspection import permutation_importance

    model = _forest(task).fit(x, y)
    return permutation_importance(model, x, y, n_repeats=3, random_state=0).importances_mean


def _coefficients(maker):
    def score(x, y, task):
        model = maker(task).fit(x, y)
        return np.abs(model.coef_).reshape(-1, x.shape[1]).mean(axis=0)

    return score


def _lasso(task):
    from sklearn.linear_model import LassoCV, LogisticRegression
    return LogisticRegression(l1_ratio=1.0, alpha=2.0, max_iter=2000) if task == "classification" else LassoCV(cv=3, random_state=0)


def _elastic(task):
    from sklearn.linear_model import ElasticNetCV, LogisticRegression
    return LogisticRegression(l1_ratio=0.5, alpha=2.0, max_iter=2000) if task == "classification" else ElasticNetCV(cv=3, l1_ratio=0.5, random_state=0)


def _ridge(task):
    from sklearn.linear_model import LogisticRegression, Ridge
    return LogisticRegression(alpha=2.0, max_iter=1000) if task == "classification" else Ridge(alpha=1.0)


def _linear_svm_l1(task):
    from sklearn.svm import LinearSVC, LinearSVR
    return LinearSVC(C=0.1, penalty="l1", dual=False) if task == "classification" else LinearSVR(C=0.1, max_iter=5000, random_state=0)


def _mrmr(x, y, task):
    """Minimum redundancy, maximum relevance: add the column that best explains the target and least repeats those already chosen."""
    relevance = _mutual_information(x, y, task)
    corr = np.abs(np.corrcoef(x, rowvar=False))
    chosen, scores = [], np.zeros(x.shape[1])
    for rank in range(x.shape[1]):
        left = [j for j in range(x.shape[1]) if j not in chosen]
        redundancy = corr[np.ix_(left, chosen)].mean(axis=1) if chosen else np.zeros(len(left))
        best = left[int(np.argmax(relevance[left] - redundancy))]
        chosen.append(best)
        scores[best] = x.shape[1] - rank
    return scores


def _stability(x, y, task):
    """Stability selection: how often a column keeps a non-zero weight when a sparse model is fitted to random halves."""
    random = np.random.default_rng(0)
    counts = np.zeros(x.shape[1])
    for _ in range(20):
        part = random.choice(len(x), len(x) // 2, replace=False)
        counts += np.abs(_coefficients(_lasso)(x[part], y[part], task)) > 1e-8
    return counts / 20


def _boruta(x, y, task):
    """Boruta: a column must beat the best of several shuffled copies of the columns, again and again."""
    random = np.random.default_rng(0)
    hits = np.zeros(x.shape[1])
    for _ in range(10):
        shadows = np.apply_along_axis(random.permutation, 0, x)
        model = _forest(task)
        model.set_params(n_estimators=50).fit(np.hstack([x, shadows]), y)
        importance = model.feature_importances_
        hits += importance[:x.shape[1]] > importance[x.shape[1]:].max()
    return hits / 10 + 1e-6 * _tree_importance(_forest)(x, y, task)


def _rfe(maker):
    def score(x, y, task):
        from sklearn.feature_selection import RFE

        selector = RFE(maker(task), n_features_to_select=1, step=max(x.shape[1] // 10, 1)).fit(x, y)
        return x.shape[1] - selector.ranking_ + 1.0

    return score


def _sequential(direction):
    def score(x, y, task):
        from sklearn.feature_selection import SequentialFeatureSelector
        from sklearn.linear_model import LinearRegression, LogisticRegression

        estimator = LogisticRegression(max_iter=500) if task == "classification" else LinearRegression()
        half = max(x.shape[1] // 2, 1)
        chosen = SequentialFeatureSelector(estimator, n_features_to_select=half, direction=direction, cv=3).fit(x, y).get_support()
        return chosen.astype(float) + 1e-6 * _anova(x, y, task) / max(_anova(x, y, task).max(), 1e-12)

    return score


FILTERS = {  # method: (function, needs a target)
    "anova-f": (_anova, True), "pearson": (_pearson, True), "spearman": (_spearman, True), "kendall": (_kendall, True),
    "distance-correlation": (_distance_correlation, True), "mutual-information": (_mutual_information, True), "fisher-score": (_fisher, True),
    "kruskal-wallis": (_kruskal, True), "mann-whitney": (_mann_whitney, True), "welch-t": (_welch, True), "roc-auc": (_auc, True),
    "ks-statistic": (_ks, True), "r-squared": (_r_squared, True), "information-gain": (_information_gain, True),
    "gain-ratio": (_gain_ratio, True), "symmetrical-uncertainty": (_symmetrical_uncertainty, True), "information-value": (_information_value, True),
    "relief": (_relief, True), "mrmr": (_mrmr, True),
    "mean-absolute-difference": (_mean_abs_difference, False), "dispersion-ratio": (_dispersion_ratio, False), "laplacian-score": (_laplacian, False),
    "lasso": (_coefficients(_lasso), True), "elastic-net": (_coefficients(_elastic), True), "ridge-weights": (_coefficients(_ridge), True),
    "linear-svm-l1": (_coefficients(_linear_svm_l1), True), "random-forest": (_tree_importance(_forest), True),
    "extra-trees": (_tree_importance(_extra), True), "gradient-boosting": (_tree_importance(_boosting), True),
    "decision-tree": (_tree_importance(_gini), True), "permutation": (_permutation, True), "stability-selection": (_stability, True),
    "boruta": (_boruta, True), "rfe-linear": (_rfe(_ridge), True), "rfe-forest": (_rfe(_forest), True),
    "forward-selection": (_sequential("forward"), True), "backward-elimination": (_sequential("backward"), True),
}
SELECT_METHODS = tuple(sorted(FILTERS, key=lambda name: FILTERS[name][1]))  # the ones that need no target come first


def _select_fit(train, columns=None, target="", method="anova-f", keep=10, action="drop"):
    if method not in FILTERS:
        raise ValueError("unknown method")
    function, supervised = FILTERS[method]
    prepared = _prepare(train, columns, target, supervised)
    if prepared is None:
        return {"keep": [], "drop": [], "method": method, "note": "needs at least two number columns"}
    name, numbers, x, y, task = prepared
    keep = max(min(int(keep), len(numbers)), 1)
    scores = np.nan_to_num(np.asarray(function(x, y, task), dtype=float), nan=-1e9, posinf=1e9, neginf=-1e9)
    order = np.argsort(-scores, kind="stable")
    chosen = [numbers[i] for i in order[:keep]]
    return {"keep": [str(c) for c in chosen], "drop": [str(c) for c in numbers if c not in chosen], "method": method,
            "scores": {str(numbers[i]): native(scores[i]) for i in order}, "task": task or "unsupervised"}


def _select_apply(df, state):
    dropped = [named(df, n) for n in state["drop"]]
    out = df.drop(columns=[c for c in dropped if c is not None])
    if state.get("scores"):
        top = ", ".join(list(state["scores"])[:5])
        out.attrs["note"] = f"{state['method']} ({state['task']}): kept {len(state['keep'])}, best {top}"
    return out


select_features = Learned(_select_fit, _select_apply)


# ---------- many columns into a few (learned on a sample of the training rows, refitted when applied) ----------

def _make_reducer(method, count, state):
    from sklearn import decomposition as dec, manifold, random_projection as rp
    from sklearn.kernel_approximation import Nystroem, RBFSampler

    makers = {
        "incremental-pca": lambda: dec.IncrementalPCA(n_components=count),
        "kernel-pca-rbf": lambda: dec.KernelPCA(n_components=count, kernel="rbf", random_state=0),
        "kernel-pca-poly": lambda: dec.KernelPCA(n_components=count, kernel="poly", random_state=0),
        "kernel-pca-cosine": lambda: dec.KernelPCA(n_components=count, kernel="cosine", random_state=0),
        "kernel-pca-sigmoid": lambda: dec.KernelPCA(n_components=count, kernel="sigmoid", random_state=0),
        "sparse-pca": lambda: dec.SparsePCA(n_components=count, random_state=0, max_iter=100),
        "mini-batch-sparse-pca": lambda: dec.MiniBatchSparsePCA(n_components=count, random_state=0, max_iter=50),
        "factor-analysis": lambda: dec.FactorAnalysis(n_components=count, random_state=0),
        "dictionary-learning": lambda: dec.MiniBatchDictionaryLearning(n_components=count, random_state=0, max_iter=50),
        "gaussian-random-projection": lambda: rp.GaussianRandomProjection(n_components=count, random_state=0),
        "sparse-random-projection": lambda: rp.SparseRandomProjection(n_components=count, random_state=0),
        "isomap": lambda: manifold.Isomap(n_components=count, n_neighbors=min(state["neighbors"], 50)),
        "locally-linear-embedding": lambda: manifold.LocallyLinearEmbedding(n_components=count, n_neighbors=state["neighbors"], random_state=0),
        "modified-lle": lambda: manifold.LocallyLinearEmbedding(n_components=count, n_neighbors=max(state["neighbors"], count * (count + 3) // 2 + 1), method="modified", random_state=0),
        "nystroem-rbf": lambda: Nystroem(n_components=count, random_state=0),
        "random-fourier-features": lambda: RBFSampler(n_components=count, random_state=0),
        "feature-agglomeration": lambda: __import__("sklearn.cluster", fromlist=["FeatureAgglomeration"]).FeatureAgglomeration(n_clusters=count),
    }
    return makers[method]()


def _supervised_reducer(method, count, x, y, task):
    if method == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        _classes_need(task, "lda")
        return LinearDiscriminantAnalysis(n_components=min(count, len(np.unique(y)) - 1, x.shape[1])).fit(x, y)
    if method == "nca":
        from sklearn.neighbors import NeighborhoodComponentsAnalysis

        _classes_need(task, "nca")
        return NeighborhoodComponentsAnalysis(n_components=min(count, x.shape[1]), random_state=0, max_iter=50).fit(x, y)
    from sklearn.cross_decomposition import PLSRegression

    values = y if task == "regression" else pd.get_dummies(pd.Series(y)).to_numpy(dtype=float)
    return PLSRegression(n_components=min(count, x.shape[1])).fit(x, values)


REDUCE_METHODS = ("incremental-pca", "kernel-pca-rbf", "kernel-pca-poly", "kernel-pca-cosine", "kernel-pca-sigmoid", "sparse-pca",
                  "mini-batch-sparse-pca", "factor-analysis", "dictionary-learning", "gaussian-random-projection", "sparse-random-projection",
                  "isomap", "locally-linear-embedding", "modified-lle", "nystroem-rbf", "random-fourier-features", "feature-agglomeration",
                  "nmf", "autoencoder", "lda", "nca", "pls")
SUPERVISED_REDUCERS = {"lda", "nca", "pls"}


def _reduce_fit(train, columns=None, method="incremental-pca", components=2, neighbors=10, target=""):
    if method not in REDUCE_METHODS:
        raise ValueError("unknown method")
    supervised = method in SUPERVISED_REDUCERS
    prepared = _prepare(train, columns, target, supervised)
    if prepared is None:
        return {"columns": []}
    name, numbers, x, y, task = prepared
    count = max(min(int(components), len(numbers)), 1)
    values = train[numbers].astype(float)
    median, mean, spread = values.median(), values.fillna(values.median()).mean(), values.fillna(values.median()).std().replace(0, 1).fillna(1)
    reference_rows = train
    if name is not None:
        reference_rows = train[train[name].notna()]
    reference_rows = reference_rows.iloc[:min(len(reference_rows), REFERENCE_ROWS)]
    return {"columns": [str(c) for c in numbers], "method": method, "components": count, "neighbors": int(neighbors),
            "median": [native(v) for v in median], "mean": [native(v) for v in mean], "std": [native(v) for v in spread],
            "target": str(name) if name is not None else "",
            "reference": [[native(v) for v in row] for row in reference_rows[numbers].astype(float).to_numpy()],
            "labels": [native(v) for v in reference_rows[name]] if name is not None else []}


def _fit_model(state, scaled, labels):
    method, count = state["method"], state["components"]
    if method in SUPERVISED_REDUCERS:
        outcome = pd.Series(labels)
        if pd.api.types.is_numeric_dtype(outcome) and outcome.nunique() > 10:
            y, task = outcome.astype(float).to_numpy(), "regression"
        else:
            y, task = pd.factorize(as_key(outcome))[0], "classification"
        return _supervised_reducer(method, count, scaled, y, task)
    if method == "nmf":
        from sklearn.decomposition import NMF

        shift = scaled.min(axis=0)
        model = NMF(n_components=count, init="nndsvda", max_iter=400, random_state=0).fit(scaled - shift)
        model.shift_ = shift
        return model
    if method == "autoencoder":
        from sklearn.neural_network import MLPRegressor

        d = scaled.shape[1]
        net = MLPRegressor(hidden_layer_sizes=(max(d, count + 2), count, max(d, count + 2)), activation="tanh", max_iter=300, random_state=0).fit(scaled, scaled)
        net.bottleneck_ = count
        return net
    model = _make_reducer(method, count, state)
    return model.fit(scaled)


def _transform(model, state, scaled):
    method = state["method"]
    if method == "nmf":
        return model.transform(np.maximum(scaled - model.shift_, 0))
    if method == "autoencoder":
        hidden = scaled
        for weights, bias in list(zip(model.coefs_, model.intercepts_))[:2]:
            hidden = np.tanh(hidden @ weights + bias)
        return hidden
    out = model.transform(scaled)
    return out[0] if isinstance(out, tuple) else out


def _reduce_apply(df, state):
    columns = [named(df, name) for name in state["columns"]]
    if not columns or any(c is None for c in columns):
        return df
    median, mean, spread = (np.array(state[k], dtype=float) for k in ("median", "mean", "std"))

    def scale(values):
        return (np.where(np.isnan(values), median, values) - mean) / spread

    reference = scale(np.array(state["reference"], dtype=float))
    try:
        model = _fit_model(state, reference, state["labels"])
        parts = _transform(model, state, scale(df[columns].astype(float).to_numpy()))
    except (ValueError, np.linalg.LinAlgError) as error:
        raise ValueError(f"{state['method']} could not be fitted to these columns: {error}") from None
    out = df.drop(columns=columns)
    for index in range(parts.shape[1]):
        out[f"{state['method'].replace('-', '_')}_{index + 1}"] = parts[:, index]
    return out


reduce_dimensions = Learned(_reduce_fit, _reduce_apply)
