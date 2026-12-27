"""Labels that are probably wrong: found from how other rows with similar values are labelled."""
import numpy as np
import pandas as pd

from algortihms.common import PROTECTED, as_key, is_number, one, pick

MAX_ROWS = 20000

CLASS_METHODS = ("conflicting duplicates", "label spelling variants", "labels used only once", "confident learning (cross-validated)",
                 "low confidence in the given label", "small margin against another label", "unsure model (high entropy)", "neighbours disagree",
                 "several models disagree with the label", "wrong by cross-validation", "odd one out inside its label", "gradient boosting disagrees")
NUMBER_METHODS = ("large cross-validated error", "target far from similar rows", "target is an outlier within similar rows")
METHODS = CLASS_METHODS + NUMBER_METHODS


def _features(df, target):
    """Everything except the target as numbers: numeric columns, and one column per value of short text columns."""
    parts = []
    for column in df.columns:
        if column == target or column in PROTECTED:
            continue
        series = df[column]
        if is_number(series):
            filled = series.astype(float).fillna(series.median() if series.notna().any() else 0)
            std = filled.std()
            parts.append(((filled - filled.mean()) / (std if std and np.isfinite(std) else 1)).to_frame(str(column)))
        elif pd.api.types.is_datetime64_any_dtype(series):
            continue
        elif series.nunique() <= 20:
            parts.append(pd.get_dummies(as_key(series).fillna("<missing>"), prefix=str(column), dtype=float))
    if not parts:
        return None
    return pd.concat(parts, axis=1).to_numpy(dtype=float)


def _probabilities(model, X, y, folds=5):
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    counts = np.bincount(y)
    folds = int(min(folds, counts[counts > 0].min()))
    if folds < 2:
        raise ValueError("every label needs at least two rows")
    full = cross_val_predict(model, X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=0), method="predict_proba")
    return full


def _classifier(kind="forest"):
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    if kind == "forest":
        return RandomForestClassifier(100, min_samples_leaf=2, n_jobs=1, random_state=0)
    if kind == "boost":
        return GradientBoostingClassifier(n_estimators=60, max_depth=3, random_state=0)
    return LogisticRegression(max_iter=300)


def label_quality(df, target="", method="conflicting duplicates", action="flag", strength=0.0):
    """Find rows whose label probably is wrong, then flag them, remove them, relabel them or blank the label."""
    if method not in METHODS:
        raise ValueError("unknown method")
    if action not in ("flag", "remove", "relabel", "blank the label"):
        raise ValueError("unknown action")
    if not str(target).strip():
        return df
    name = one(df, target, "target column")
    out = df.copy()
    labels = df[name]
    known = labels.notna().to_numpy()
    numeric_target = method in NUMBER_METHODS
    if numeric_target and not is_number(labels):
        out.attrs["note"] = f"Not run: {method} needs a number target"
        return out
    if not numeric_target and is_number(labels) and labels.nunique() > 30:
        out.attrs["note"] = f"Not run: {method} needs a target with few different values"
        return out

    suspect = np.zeros(len(df), dtype=bool)
    suggestion = labels.astype(object).copy()
    note = ""

    if method == "conflicting duplicates":
        features = df.drop(columns=[name] + [c for c in PROTECTED if c in df.columns])
        key = pd.util.hash_pandas_object(features.astype(str), index=False)
        spread = labels.groupby(key).transform("nunique")
        suspect = (spread > 1).to_numpy() & known
        suggestion = labels.astype(object).copy()
        if suspect.any():  # the most common label among the copies, worked out only where they disagree
            clash = labels[suspect]
            majority = clash.groupby(key[suspect]).transform(lambda s: s.mode().iloc[0])
            suggestion[suspect] = majority.astype(object)
    elif method == "label spelling variants":
        keys = as_key(labels).str.strip().str.casefold()
        variants = labels.astype(str).groupby(keys).transform("nunique")
        common = labels.groupby(keys).transform(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
        suspect = ((variants > 1) & (labels.astype(str) != common.astype(str))).to_numpy() & known
        suggestion = common.astype(object)
    elif method == "labels used only once":
        counts = labels.map(labels.value_counts())
        suspect = (counts <= max(int(strength) or 1, 1)).to_numpy() & known
    elif not numeric_target:
        X = _features(df, name)
        if X is None:
            out.attrs["note"] = "Not run: there are no other columns to learn from"
            return out
        rows = np.flatnonzero(known)
        if len(rows) > MAX_ROWS:
            out.attrs["note"] = f"Not run: this looks at up to {MAX_ROWS:,} rows"
            return out
        codes, levels = pd.factorize(labels.iloc[rows])
        if len(levels) < 2:
            out.attrs["note"] = "Not run: the target has only one value"
            return out
        Xr = X[rows]
        if method == "neighbours disagree":
            from sklearn.neighbors import NearestNeighbors

            k = min(10, len(rows) - 1)
            _, neighbours = NearestNeighbors(n_neighbors=k + 1).fit(Xr).kneighbors(Xr)
            votes = codes[neighbours[:, 1:]]
            share = np.stack([(votes == c).mean(axis=1) for c in range(len(levels))], axis=1)
            predicted = share.argmax(axis=1)
            bad = (share[np.arange(len(rows)), codes] <= (float(strength) or 0.2)) & (predicted != codes)
        elif method == "odd one out inside its label":
            from sklearn.neighbors import LocalOutlierFactor

            bad = np.zeros(len(rows), dtype=bool)
            predicted = codes.copy()
            for c in range(len(levels)):
                members = np.flatnonzero(codes == c)
                if len(members) > 20:
                    flags = LocalOutlierFactor(n_neighbors=min(20, len(members) - 1), contamination=float(strength) / 100 if strength else 0.05).fit_predict(Xr[members])
                    bad[members[flags == -1]] = True
        else:
            if method == "several models disagree with the label":
                votes = np.stack([_probabilities(_classifier(k), Xr, codes).argmax(axis=1) for k in ("forest", "linear", "boost")], axis=1)
                wrong = (votes != codes[:, None]).sum(axis=1)
                bad = wrong >= 2
                predicted = np.array([np.bincount(row, minlength=len(levels)).argmax() for row in votes])
            else:
                probabilities = _probabilities(_classifier("boost" if method == "gradient boosting disagrees" else "forest"), Xr, codes)
                given = probabilities[np.arange(len(rows)), codes]
                predicted = probabilities.argmax(axis=1)
                if method == "confident learning (cross-validated)":
                    thresholds = np.array([probabilities[codes == c, c].mean() if (codes == c).any() else 1.0 for c in range(len(levels))])
                    over = probabilities >= thresholds
                    over_other = over.copy()
                    over_other[np.arange(len(rows)), codes] = False
                    masked = np.where(over_other, probabilities, -1)
                    bad = over_other.any(axis=1) & (masked.argmax(axis=1) != codes)
                    predicted = np.where(bad, masked.argmax(axis=1), codes)
                elif method == "low confidence in the given label":
                    bad = given < (float(strength) or 0.2)
                elif method == "small margin against another label":
                    other = probabilities.copy()
                    other[np.arange(len(rows)), codes] = -1
                    bad = (other.max(axis=1) - given) > (float(strength) or 0.0)
                elif method == "unsure model (high entropy)":
                    entropy = -(probabilities * np.log(probabilities + 1e-12)).sum(axis=1) / np.log(len(levels))
                    bad = entropy > (float(strength) or 0.8)
                else:  # wrong by cross-validation, gradient boosting disagrees
                    bad = predicted != codes
        suspect[rows] = bad
        suggestion = labels.astype(object).copy()
        suggestion.iloc[rows] = np.asarray(levels, dtype=object)[predicted]
    else:  # number targets
        X = _features(df, name)
        if X is None:
            out.attrs["note"] = "Not run: there are no other columns to learn from"
            return out
        rows = np.flatnonzero(known)
        if len(rows) > MAX_ROWS or len(rows) < 20:
            out.attrs["note"] = "Not run: needs between 20 and 20,000 labelled rows"
            return out
        y = labels.iloc[rows].astype(float).to_numpy()
        Xr = X[rows]
        if method == "large cross-validated error":
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.model_selection import cross_val_predict

            guess = cross_val_predict(RandomForestRegressor(100, min_samples_leaf=2, random_state=0), Xr, y, cv=5)
        else:
            from sklearn.neighbors import NearestNeighbors

            k = min(10, len(rows) - 1)
            _, neighbours = NearestNeighbors(n_neighbors=k + 1).fit(Xr).kneighbors(Xr)
            guess = np.median(y[neighbours[:, 1:]], axis=1)
        error = y - guess
        spread = 1.4826 * np.median(np.abs(error - np.median(error))) or error.std() or 1.0
        bad = np.abs(error - np.median(error)) / spread > (float(strength) or 4.0)
        suspect[rows] = bad
        suggestion = labels.astype(object).copy()
        suggestion.iloc[rows] = guess

    suspect = suspect & known
    if action == "flag":
        out[f"{name}_suspect"] = suspect.astype(int)
        out[f"{name}_suggested"] = pd.Series(np.where(suspect, suggestion.to_numpy(dtype=object), None), index=df.index, dtype=object)
    elif action == "remove":
        out = out[~suspect]
    elif action == "relabel":
        from algortihms.common import put

        out[name] = put(out[name].astype(object) if not is_number(out[name]) else out[name], pd.Series(suspect, index=out.index), list(suggestion[suspect]))
    else:
        out[name] = out[name].mask(suspect)
    out.attrs["note"] = f"{int(suspect.sum())} of {int(known.sum())} labels look wrong ({method})"
    return out
