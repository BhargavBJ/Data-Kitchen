"""More ways to fill missing values: other kinds of average, and models that estimate gaps from the other columns."""
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401

from algortihms.common import Learned, fill_values, is_number, native, pick
from algortihms.missing import _copy_targets, _matrix, _model_apply, _reference_fit


# ---------- one value for every gap in a column ----------

STATISTICS = ("trimmed-mean", "geometric-mean", "harmonic-mean", "midrange", "hodges-lehmann", "huber-mean",
              "interquartile-mean", "quantile", "least-frequent")


def _central(values, method, quantile):
    numbers = values.astype(float).to_numpy()
    if method == "trimmed-mean":
        from scipy import stats

        return stats.trim_mean(numbers, 0.1)
    if method == "geometric-mean":
        return float(np.exp(np.log(numbers).mean())) if (numbers > 0).all() else None
    if method == "harmonic-mean":
        return float(len(numbers) / np.sum(1 / numbers)) if (numbers > 0).all() else None
    if method == "midrange":
        return (numbers.min() + numbers.max()) / 2
    if method == "hodges-lehmann":  # the median of all pairwise averages: robust, and not thrown by outliers
        sample = numbers if len(numbers) <= 1500 else np.random.default_rng(0).choice(numbers, 1500, replace=False)
        pairs = (sample[:, None] + sample[None, :]) / 2
        return float(np.median(pairs[np.triu_indices(len(sample))]))
    if method == "huber-mean":  # an average that gives far-out values less weight, found by repeating
        centre, scale = np.median(numbers), np.median(np.abs(numbers - np.median(numbers))) * 1.4826
        if scale == 0:
            return float(centre)
        for _ in range(50):
            distance = np.abs(numbers - centre) / scale
            weight = np.where(distance <= 1.345, 1.0, 1.345 / np.maximum(distance, 1e-12))
            new = (weight * numbers).sum() / weight.sum()
            if abs(new - centre) < 1e-10 * scale:
                break
            centre = new
        return float(centre)
    if method == "interquartile-mean":
        low, high = np.percentile(numbers, [25, 75])
        return float(numbers[(numbers >= low) & (numbers <= high)].mean())
    if method == "quantile":
        return float(np.percentile(numbers, quantile))
    raise ValueError("unknown method")


def _statistic_fit(train, columns=None, method="trimmed-mean", quantile=25):
    if method not in STATISTICS:
        raise ValueError("unknown method")
    if not 0 <= quantile <= 100:
        raise ValueError("the percentile must be between 0 and 100")
    values, skipped = {}, []
    for column in pick(train, columns):
        present = train[column].dropna()
        if not len(present):
            continue
        if method == "least-frequent":
            counts = present.value_counts()
            found = counts.index[-1]
        elif is_number(present):
            found = _central(present, method, quantile)
        else:
            continue
        if found is not None and not pd.isna(found):
            values[str(column)] = native(found)
        elif train[column].isna().any():
            skipped.append(str(column))
    return {"values": values, "skipped": skipped, "method": method}


def _statistic_apply(df, state):
    out = fill_values(df, state["values"])
    if state.get("skipped"):
        out.attrs["note"] = f"{state['method']} needs positive numbers; left alone: {', '.join(state['skipped'])}"
    return out


impute_statistic = Learned(_statistic_fit, _statistic_apply)


# ---------- estimated from the other columns: each takes training rows with gaps, and rows to fill ----------

def _estimator_imputer(make, rounds=5):
    def impute(reference, rows, state):
        from sklearn.impute import IterativeImputer

        model = IterativeImputer(estimator=make(), max_iter=rounds, random_state=0, keep_empty_features=True,
                                 skip_complete=True).fit(reference)
        return model.transform(rows)

    return impute


def _ridge():
    from sklearn.linear_model import Ridge
    return Ridge(alpha=1.0)


def _lasso():
    from sklearn.linear_model import Lasso
    return Lasso(alpha=0.01)


def _elastic():
    from sklearn.linear_model import ElasticNet
    return ElasticNet(alpha=0.01, l1_ratio=0.5)


def _extra_trees():
    from sklearn.ensemble import ExtraTreesRegressor
    return ExtraTreesRegressor(n_estimators=20, max_depth=10, random_state=0, n_jobs=1)


def _tree():
    from sklearn.tree import DecisionTreeRegressor
    return DecisionTreeRegressor(max_depth=8, random_state=0)


def _boosting():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=60, random_state=0)


def _knn_model():
    from sklearn.neighbors import KNeighborsRegressor
    return KNeighborsRegressor(n_neighbors=5, weights="distance")


def _bagging():
    from sklearn.ensemble import BaggingRegressor
    return BaggingRegressor(n_estimators=15, random_state=0)


def _stochastic(reference, rows, state):
    """Regression imputation with the leftover scatter added back, so the spread of the column is kept."""
    from sklearn.impute import IterativeImputer

    return IterativeImputer(sample_posterior=True, max_iter=5, random_state=0, keep_empty_features=True).fit(reference).transform(rows)


def _weighted_knn(reference, rows, state):
    from sklearn.impute import KNNImputer

    return KNNImputer(n_neighbors=int(state["neighbors"]), weights="distance", keep_empty_features=True).fit(reference).transform(rows)


def _fill_start(reference, rows):
    centre = np.nanmean(np.where(np.isfinite(reference), reference, np.nan), axis=0)
    centre = np.where(np.isnan(centre), 0, centre)
    return np.where(np.isnan(reference), centre, reference), np.where(np.isnan(rows), centre, rows), centre


def _pmm(reference, rows, state):
    """Predictive mean matching: predict, then borrow the real value of a similar-looking row."""
    from sklearn.linear_model import Ridge

    complete_ref = _estimator_imputer(_ridge, 3)(reference, reference, state)
    complete_rows = _estimator_imputer(_ridge, 3)(reference, rows, state)
    random = np.random.default_rng(0)
    out = complete_rows.copy()
    for j in range(reference.shape[1]):
        gaps = np.isnan(rows[:, j])
        known = ~np.isnan(reference[:, j])
        others = [i for i in range(reference.shape[1]) if i != j]
        if not gaps.any() or known.sum() < 5 or not others:
            continue
        model = Ridge(alpha=1.0).fit(complete_ref[known][:, others], reference[known, j])
        donors_pred = model.predict(complete_ref[known][:, others])
        donors_value = reference[known, j]
        wanted = model.predict(complete_rows[gaps][:, others])
        order = np.argsort(donors_pred)
        sorted_pred, sorted_value = donors_pred[order], donors_value[order]
        for position, guess in zip(np.flatnonzero(gaps), wanted):
            at = np.searchsorted(sorted_pred, guess)
            low, high = max(at - 3, 0), min(at + 3, len(sorted_pred))
            out[position, j] = sorted_value[random.integers(low, high)]
    return out


def _em_fit(reference, rounds=40):
    """Expectation-maximisation for a multivariate normal with gaps: the mean and covariance that fit what is seen."""
    n, d = reference.shape
    filled = np.where(np.isnan(reference), np.nanmean(reference, axis=0), reference)
    mean = filled.mean(axis=0)
    cov = np.cov(filled, rowvar=False).reshape(d, d) + np.eye(d) * 1e-6
    patterns = {}
    for i, row in enumerate(np.isnan(reference)):
        patterns.setdefault(row.tobytes(), []).append(i)
    for _ in range(rounds):
        total, total_outer = np.zeros(d), np.zeros((d, d))
        for key, members in patterns.items():
            missing = np.frombuffer(key, dtype=bool)
            observed = ~missing
            block = reference[members]
            filled_block = block.copy()
            extra = np.zeros((d, d))
            if missing.any() and observed.any():
                s_oo = cov[np.ix_(observed, observed)] + np.eye(observed.sum()) * 1e-9
                s_mo = cov[np.ix_(missing, observed)]
                gain = s_mo @ np.linalg.inv(s_oo)
                filled_block[:, missing] = mean[missing] + (block[:, observed] - mean[observed]) @ gain.T
                extra[np.ix_(missing, missing)] = cov[np.ix_(missing, missing)] - gain @ s_mo.T
            elif missing.all():
                filled_block[:] = mean
                extra = cov.copy()
            total += filled_block.sum(axis=0)
            total_outer += filled_block.T @ filled_block + extra * len(members)
        new_mean = total / n
        new_cov = total_outer / n - np.outer(new_mean, new_mean) + np.eye(d) * 1e-6
        done = np.abs(new_mean - mean).max() < 1e-6
        mean, cov = new_mean, new_cov
        if done:
            break
    return mean, cov


def _conditional(rows, mean, cov):
    out = rows.copy()
    patterns = {}
    for i, row in enumerate(np.isnan(rows)):
        patterns.setdefault(row.tobytes(), []).append(i)
    for key, members in patterns.items():
        missing = np.frombuffer(key, dtype=bool)
        observed = ~missing
        if not missing.any():
            continue
        if not observed.any():
            out[np.ix_(members, np.flatnonzero(missing))] = mean[missing]
            continue
        s_oo = cov[np.ix_(observed, observed)] + np.eye(observed.sum()) * 1e-9
        gain = cov[np.ix_(missing, observed)] @ np.linalg.inv(s_oo)
        out[np.ix_(members, np.flatnonzero(missing))] = mean[missing] + (rows[members][:, observed] - mean[observed]) @ gain.T
    return out


def _em(reference, rows, state):
    mean, cov = _em_fit(reference)
    return _conditional(rows, mean, cov)


def _low_rank_basis(reference, rank, shrink=0.0, rounds=60):
    """Repeatedly fill the gaps from a low-rank rebuild of the table (SVD imputation); shrink > 0 is soft-thresholding."""
    filled, _, centre = _fill_start(reference, reference)
    gaps = np.isnan(reference)
    mean = filled.mean(axis=0)
    for _ in range(rounds):
        u, s, vt = np.linalg.svd(filled - mean, full_matrices=False)
        cut = s[0] * shrink if shrink else 0
        kept = np.maximum(s - cut, 0) if shrink else s
        rank_used = min(rank, int((kept > 1e-10).sum())) or 1
        rebuilt = (u[:, :rank_used] * kept[:rank_used]) @ vt[:rank_used] + mean
        change = np.abs(filled[gaps] - rebuilt[gaps]).max() if gaps.any() else 0
        filled[gaps] = rebuilt[gaps]
        mean = filled.mean(axis=0)
        if change < 1e-6:
            break
    u, s, vt = np.linalg.svd(filled - mean, full_matrices=False)
    return mean, vt[:max(min(rank, len(vt)), 1)], s


def _low_rank_fill(rows, mean, basis, ridge=1e-3):
    out = rows.copy()
    for i, row in enumerate(rows):
        gaps = np.isnan(row)
        if not gaps.any():
            continue
        seen = ~gaps
        if not seen.any():
            out[i] = mean
            continue
        part = basis[:, seen]
        z = np.linalg.solve(part @ part.T + ridge * np.eye(len(basis)), part @ (row[seen] - mean[seen]))
        out[i, gaps] = mean[gaps] + z @ basis[:, gaps]
    return out


def _rank(reference, state):
    """The rank asked for, or (0) enough directions to hold 90% of the variation."""
    if int(state["rank"]) > 0:
        return max(min(int(state["rank"]), reference.shape[1] - 1), 1)
    filled, _, _ = _fill_start(reference, reference)
    values = np.linalg.svd(filled - filled.mean(axis=0), compute_uv=False) ** 2
    return max(min(int(np.searchsorted(np.cumsum(values) / values.sum(), 0.9) + 1), reference.shape[1] - 1), 1)


def _svd(reference, rows, state):
    rank = _rank(reference, state)
    mean, basis, _ = _low_rank_basis(reference, rank)
    return _low_rank_fill(rows, mean, basis)


def _soft(reference, rows, state):
    mean, basis, values = _low_rank_basis(reference, reference.shape[1] - 1, shrink=0.25)
    kept = int((values > values[0] * 0.25).sum())  # directions that survive the shrinking
    return _low_rank_fill(rows, mean, basis[:max(kept, 1)], ridge=0.1)


def _pca_em(reference, rows, state):
    """Probabilistic PCA with a ridge, so a row with few seen values leans on the average."""
    rank = _rank(reference, state)
    mean, basis, _ = _low_rank_basis(reference, rank)
    return _low_rank_fill(rows, mean, basis, ridge=0.5)


def _nmf(reference, rows, state):
    """Non-negative matrix factorisation: rebuild the table from additive parts (numbers are shifted to be positive)."""
    from scipy.optimize import nnls
    from sklearn.decomposition import NMF

    shift = np.nanmin(reference, axis=0)
    filled, _, centre = _fill_start(reference - shift, rows - shift)
    rank = _rank(reference, state)
    gaps = np.isnan(reference)
    work = filled.copy()
    for _ in range(15):
        model = NMF(n_components=rank, init="nndsvda", max_iter=300, random_state=0).fit(work)
        rebuilt = model.transform(work) @ model.components_
        work[gaps] = rebuilt[gaps]
    out = rows - shift
    parts = model.components_
    for i, row in enumerate(out):
        missing = np.isnan(row)
        if not missing.any():
            continue
        seen = ~missing
        if not seen.any():
            out[i] = centre
            continue
        weights, _ = nnls(parts[:, seen].T, row[seen])
        out[i, missing] = weights @ parts[:, missing]
    return out + shift


def _kmeans_fill(reference, rows, state):
    """Put each row in the group it resembles on the values it has, then use that group's average."""
    from sklearn.cluster import KMeans

    filled, rows_filled, _ = _fill_start(reference, rows)
    parts = max(min(8, len(reference) // 10), 1)
    model = KMeans(n_clusters=parts, n_init=1, random_state=0).fit(filled)
    means = np.array([np.nanmean(np.where(model.labels_[:, None] == k, reference, np.nan), axis=0) if (model.labels_ == k).any()
                      else np.nanmean(reference, axis=0) for k in range(parts)])
    means = np.where(np.isnan(means), np.nanmean(reference, axis=0), means)
    out = rows.copy()
    for i, row in enumerate(rows):
        gaps = np.isnan(row)
        if not gaps.any():
            continue
        seen = ~gaps
        nearest = np.argmin(((model.cluster_centers_[:, seen] - row[seen]) ** 2).sum(axis=1)) if seen.any() else 0
        out[i, gaps] = means[nearest, gaps]
    return out


def _mixture(reference, rows, state):
    """Fit a mixture of bell curves to the rows, then fill each gap with the expected value given what is seen."""
    from scipy.stats import multivariate_normal
    from sklearn.mixture import GaussianMixture

    filled, _, _ = _fill_start(reference, rows)
    parts = max(min(3, len(reference) // 30), 1)
    model = GaussianMixture(n_components=parts, covariance_type="full", reg_covar=1e-3, random_state=0).fit(filled)
    out = rows.copy()
    for i, row in enumerate(rows):
        gaps = np.isnan(row)
        if not gaps.any():
            continue
        seen = ~gaps
        if not seen.any():
            out[i] = model.weights_ @ model.means_
            continue
        weights, guesses = [], []
        for k in range(parts):
            mean, cov = model.means_[k], model.covariances_[k]
            weights.append(model.weights_[k] * multivariate_normal.pdf(row[seen], mean[seen], cov[np.ix_(seen, seen)], allow_singular=True))
            gain = cov[np.ix_(gaps, seen)] @ np.linalg.pinv(cov[np.ix_(seen, seen)])
            guesses.append(mean[gaps] + gain @ (row[seen] - mean[seen]))
        weights = np.array(weights) + 1e-300
        out[i, gaps] = (weights / weights.sum()) @ np.array(guesses)
    return out


def _autoencoder(reference, rows, state):
    """A small network learns to restore rows after values are hidden from it; it then restores the gaps."""
    from sklearn.neural_network import MLPRegressor

    filled, rows_filled, centre = _fill_start(reference, rows)
    random = np.random.default_rng(0)
    d = reference.shape[1]
    hidden = (max(d * 2, 8), max(d, 4), max(d * 2, 8))
    complete = filled[~np.isnan(reference).any(axis=1)]
    base = complete if len(complete) >= 100 else filled
    masks = random.random(base.shape) < 0.2
    damaged = np.where(masks, centre, base)
    model = MLPRegressor(hidden_layer_sizes=hidden, max_iter=200, random_state=0).fit(np.vstack([damaged, filled]), np.vstack([base, filled]))
    gaps = np.isnan(rows)
    work = rows_filled.copy()
    for _ in range(3):
        work[gaps] = model.predict(work)[gaps]
    return np.where(gaps, work, rows)


def _nearest_row(reference, rows, state):
    """Hot-deck on the rows' own values: copy the whole missing part from the single most similar row."""
    filled, rows_filled, _ = _fill_start(reference, rows)
    out = rows.copy()
    for i, row in enumerate(rows):
        gaps = np.isnan(row)
        if not gaps.any():
            continue
        seen = ~gaps
        usable = ~np.isnan(reference[:, gaps]).any(axis=1)
        if not usable.any():
            out[i, gaps] = rows_filled[i, gaps]
            continue
        spread = np.nanstd(reference[:, seen], axis=0) if seen.any() else 1
        spread = np.where(spread > 0, spread, 1)
        distance = (((np.where(np.isnan(reference[usable][:, seen]), 0, reference[usable][:, seen]) - row[seen]) / spread) ** 2).sum(axis=1)
        out[i, gaps] = reference[usable][np.argmin(distance)][gaps]
    return out


MODELS = {
    "knn-weighted": _weighted_knn, "mice-ridge": _estimator_imputer(_ridge), "mice-lasso": _estimator_imputer(_lasso),
    "mice-elastic-net": _estimator_imputer(_elastic), "mice-decision-tree": _estimator_imputer(_tree, 4),
    "mice-extra-trees": _estimator_imputer(_extra_trees, 3), "mice-gradient-boosting": _estimator_imputer(_boosting, 3),
    "mice-knn": _estimator_imputer(_knn_model, 4), "mice-bagging": _estimator_imputer(_bagging, 3),
    "stochastic-regression": _stochastic, "pmm": _pmm, "em-gaussian": _em, "svd": _svd, "soft-impute": _soft,
    "pca-em": _pca_em, "nmf": _nmf, "kmeans-cluster": _kmeans_fill, "gaussian-mixture": _mixture,
    "autoencoder": _autoencoder, "nearest-row": _nearest_row,
}
MODEL_METHODS = tuple(MODELS)


def _model_fit(train, columns=None, method="em-gaussian", neighbors=5, rank=0):
    if method not in MODELS:
        raise ValueError("unknown method")
    state = _reference_fit(train, columns, True, method=method, neighbors=int(neighbors), rank=int(rank))
    return state


def _model_apply_numbers(df, state):
    reference = np.array(state["reference"], dtype=float)
    if len(reference) < 20 or not state["targets"] or len(state["columns"]) < 2:
        return df
    current = _matrix(df, state)
    if not np.isnan(current).any():
        return df
    spread = np.nan_to_num(np.nanstd(reference, axis=0))
    spread[spread == 0] = 1
    centre = np.nan_to_num(np.nanmean(reference, axis=0))
    scaled_reference, scaled_rows = (reference - centre) / spread, (current - centre) / spread
    try:
        filled = MODELS[state["method"]](scaled_reference, scaled_rows, state) * spread + centre
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{state['method']} could not be solved for these columns: {error}") from None
    return _copy_targets(df, state, np.where(np.isnan(filled), current, filled))


impute_model = Learned(_model_fit, _model_apply_numbers)


# ---------- text and category gaps, predicted from the other columns ----------

def _logistic(rows):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(max_iter=1000)


def _bayes(rows):
    from sklearn.naive_bayes import GaussianNB
    return GaussianNB()


def _tree_class(rows):
    from sklearn.tree import DecisionTreeClassifier
    return DecisionTreeClassifier(max_depth=10, random_state=0)


def _boost_class(rows):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=60, random_state=0)


def _extra_class(rows):
    from sklearn.ensemble import ExtraTreesClassifier
    return ExtraTreesClassifier(n_estimators=50, max_depth=12, random_state=0)


def _svm_class(rows):
    from sklearn.svm import SVC
    return SVC(kernel="rbf")


def _lda(rows):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    return LinearDiscriminantAnalysis()


CLASSIFIERS = {"logistic-regression": _logistic, "naive-bayes": _bayes, "decision-tree": _tree_class,
               "gradient-boosting": _boost_class, "extra-trees": _extra_class, "svm": _svm_class, "discriminant-analysis": _lda}
CATEGORY_METHODS = tuple(CLASSIFIERS)


def _category_fit(train, columns=None, method="logistic-regression"):
    if method not in CLASSIFIERS:
        raise ValueError("unknown method")
    return _reference_fit(train, columns, False, method=method)


def _category_apply(df, state):
    return _model_apply(df, state, None, CLASSIFIERS[state["method"]])


impute_category = Learned(_category_fit, _category_apply)
