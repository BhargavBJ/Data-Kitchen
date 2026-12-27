"""Splitting into train and test, balancing classes, and catching leaks."""
import numpy as np
import pandas as pd

from algortihms.common import PROTECTED, as_key, is_number, is_text, one, pick, training_rows


SPLIT_METHODS = ("random", "stratified-bins", "systematic", "ordered", "cluster")
FOLD_METHODS = ("random", "stratified-bins", "group", "stratified-group", "time-blocks", "contiguous", "round-robin", "leave-one-out")


def _shares(validation, test):
    if validation < 0 or test < 0 or validation + test >= 100:
        raise ValueError("validation plus test must be below 100")


def _bins(series, count=10):
    """A number column cut into equal-sized groups so it can be balanced like classes."""
    values = pd.to_numeric(series, errors="coerce")
    return pd.qcut(values.rank(method="first"), min(count, max(values.notna().sum(), 1)), labels=False, duplicates="drop").astype("Int64").astype(str)


def split_data(df, target="", validation=15, test=15, method="random"):
    """Add a `split` column: train, validation or test."""
    _shares(validation, test)
    if method not in SPLIT_METHODS:
        raise ValueError("unknown split method")
    size = len(df)
    split = np.full(size, "train", dtype=object)
    random = np.random.default_rng(0)
    held, checked = int(round(size * test / 100)), int(round(size * validation / 100))
    if method == "ordered":  # rows in the order the file has them: first train, last test
        split[size - held:] = "test"
        split[size - held - checked:size - held] = "validation"
    elif method == "systematic":  # every n-th row is held back
        order = np.arange(size)
        for name, share, offset in (("test", test, 0), ("validation", validation, 1)):
            if share > 0:
                step = max(int(round(100 / share)), 2)
                split[(order % step == offset % step) & (split == "train")] = name
    elif method == "cluster":  # similar rows stay together, so the test set is truly different from training
        from sklearn.cluster import KMeans

        numbers = [c for c in pick(df, kind="number") if df[c].notna().any()]
        if not numbers:
            raise ValueError("cluster split needs number columns")
        values = df[numbers].astype(float)
        values = ((values.fillna(values.median()) - values.mean()) / values.std().replace(0, 1).fillna(1)).to_numpy()
        count = max(min(20, size // 5), 3)
        found = KMeans(n_clusters=count, n_init=1, random_state=0).fit_predict(values)
        sizes = np.bincount(found)
        taken = {"test": 0, "validation": 0}
        for cluster in random.permutation(count):
            for name, share in (("test", test), ("validation", validation)):
                if taken[name] + sizes[cluster] / 2 < size * share / 100:
                    split[found == cluster] = name
                    taken[name] += sizes[cluster]
                    break
    else:
        groups = [np.arange(size)]
        if str(target).strip():  # keep class proportions the same in every split
            labels = df[one(df, target, "target column")]
            labels = (_bins(labels) if method == "stratified-bins" else labels.astype(str)).reset_index(drop=True)
            groups = [np.asarray(index) for index in labels.groupby(labels).groups.values()]
        elif method == "stratified-bins":
            raise ValueError("enter the target column")
        for group in groups:
            shuffled = random.permutation(group)
            held = int(round(len(group) * test / 100))
            checked = int(round(len(group) * validation / 100))
            split[shuffled[:held]] = "test"
            split[shuffled[held:held + checked]] = "validation"
    out = df.copy()
    out["split"] = split
    return out


def time_split(df, date_column="", validation=15, test=15):
    """Oldest rows train, newest rows test."""
    _shares(validation, test)
    if not str(date_column).strip():
        return df
    values = df[one(df, date_column, "date column")]
    if is_text(values):
        values = pd.to_datetime(values, errors="coerce", format="mixed")
    order = np.argsort(values.reset_index(drop=True).rank(method="first", na_option="top").to_numpy(), kind="stable")
    held = int(round(len(df) * test / 100))
    checked = int(round(len(df) * validation / 100))
    split = np.full(len(df), "train", dtype=object)
    split[order[len(df) - held:]] = "test"
    split[order[len(df) - held - checked:len(df) - held]] = "validation"
    out = df.copy()
    out["split"] = split
    return out


def group_split(df, group_column="", validation=15, test=15):
    """All rows of one customer (or patient, or device) stay in the same split."""
    _shares(validation, test)
    if not str(group_column).strip():
        return df
    keys = as_key(df[one(df, group_column, "group column")]).fillna("(missing)")
    groups = np.random.default_rng(0).permutation(keys.unique())
    sizes = keys.value_counts()
    assigned, taken = {}, {"test": 0, "validation": 0}
    wanted = {"test": len(df) * test / 100, "validation": len(df) * validation / 100}
    for group in groups:
        for name in ("test", "validation"):
            if taken[name] + sizes[group] / 2 < wanted[name]:
                assigned[group], taken[name] = name, taken[name] + sizes[group]
                break
    out = df.copy()
    out["split"] = keys.map(assigned).fillna("train").astype(object)
    return out


def kfold(df, folds=5, target="", method="random", group_column="", date_column=""):
    """Add a `fold` column for cross-validation."""
    if method not in FOLD_METHODS:
        raise ValueError("unknown fold method")
    if folds < 2 and method != "leave-one-out":
        raise ValueError("there must be at least 2 folds")
    size = len(df)
    folds = min(int(folds), max(size, 1))
    random = np.random.default_rng(0)
    fold = np.empty(size, dtype=int)
    if method == "leave-one-out":
        if size > 5000:
            raise ValueError("leave-one-out would make more than 5000 folds")
        fold = np.arange(size) + 1
    elif method == "round-robin":
        fold = np.arange(size) % folds + 1
    elif method == "contiguous":
        fold = np.minimum(np.arange(size) * folds // max(size, 1), folds - 1) + 1
    elif method == "time-blocks":
        values = df[one(df, date_column, "date column")]
        if is_text(values):
            values = pd.to_datetime(values, errors="coerce", format="mixed")
        order = np.argsort(values.reset_index(drop=True).rank(method="first", na_option="top").to_numpy(), kind="stable")
        fold[order] = np.minimum(np.arange(size) * folds // max(size, 1), folds - 1) + 1
    elif method in ("group", "stratified-group"):
        keys = as_key(df[one(df, group_column, "group column")]).fillna("(missing)").to_numpy()
        if method == "stratified-group":
            from sklearn.model_selection import StratifiedGroupKFold

            labels = as_key(df[one(df, target, "target column")]).fillna("(missing)").to_numpy()
            try:
                for number, (_, held) in enumerate(StratifiedGroupKFold(folds, shuffle=True, random_state=0).split(np.zeros(size), labels, keys), 1):
                    fold[held] = number
            except ValueError as error:
                raise ValueError(f"could not make the folds: {error}") from None
        else:  # biggest groups first, each into the fold that has the fewest rows so far
            sizes = pd.Series(keys).value_counts()
            load = np.zeros(folds)
            place = {}
            for key in sizes.sample(frac=1, random_state=0).sort_values(ascending=False, kind="stable").index:
                least = int(np.argmin(load))
                place[key] = least + 1
                load[least] += sizes[key]
            fold = pd.Series(keys).map(place).to_numpy()
    else:
        order = random.permutation(size)
        if method == "stratified-bins":
            labels = _bins(df[one(df, target, "target column")]).to_numpy()
            order = order[np.argsort(labels[order], kind="stable")]
        elif str(target).strip():
            labels = df[one(df, target, "target column")].astype(str).to_numpy()
            order = order[np.argsort(labels[order], kind="stable")]
        fold[order] = np.arange(size) % folds + 1
    out = df.copy()
    out["fold"] = fold
    return out


SLOW_METHODS = {"cnn": 5000}  # compares each row with the kept set one at a time


def balance_classes(df, target="", method="undersample"):
    """Even out the classes of the training rows. Test and validation rows are left as they are."""
    if not str(target).strip():
        return df
    name = one(df, target, "target column")
    if "split" in df.columns:
        train_mask = (df["split"].astype(str) == "train").to_numpy()
    else:
        train_mask = np.ones(len(df), dtype=bool)
    train, rest = df[train_mask], df[~train_mask]
    labelled, unlabelled = train[train[name].notna()], train[train[name].isna()]
    counts = labelled[name].value_counts()
    if len(counts) < 2:
        return df
    if len(counts) > 100:
        raise ValueError("the target has more than 100 classes")
    if counts.max() * len(counts) > 2_000_000:
        raise ValueError("balancing would create more than 2 million rows")
    if method in SLOW_METHODS and len(labelled) > SLOW_METHODS[method]:
        raise ValueError(f"{method} is slow; use it on at most {SLOW_METHODS[method]:,} training rows, or pick another method")
    labelled = labelled.reset_index(drop=True)
    balanced = _balance(labelled, name, method, counts)
    return pd.concat([balanced, unlabelled, rest], ignore_index=True)


def _balance(train, name, method, counts):
    random = np.random.default_rng(0)
    labels = as_key(train[name]).to_numpy()
    if method in ("undersample", "oversample"):
        goal = counts.min() if method == "undersample" else counts.max()
        keep = []
        for label in np.unique(labels):
            positions = np.flatnonzero(labels == label)
            if len(positions) > goal:
                positions = np.sort(random.choice(positions, goal, replace=False))
            elif len(positions) < goal:
                positions = np.concatenate([positions, random.choice(positions, goal - len(positions))])
            keep.append(positions)
        return train.iloc[np.concatenate(keep)]

    numbers = [c for c in pick(train, kind="number") if c != name and train[c].notna().any()]
    categories = [c for c in pick(train) if c != name and c not in numbers]
    if not numbers and method != "smoten":
        raise ValueError(f"{method} needs at least one number column")
    values = train[numbers].astype(float)
    values = values.fillna(values.median())
    spread = values.std().replace(0, 1).fillna(1)
    scaled = (values - values.mean()) / spread
    smallest = int(counts.min())
    codes = pd.factorize(labels)[0]

    if method in COMBINED:  # make new rows, then clean the mess between the classes
        over = _balance(train, name, "smote", counts)
        scaled_all = over[numbers].astype(float)
        scaled_all = (scaled_all.fillna(values.median()) - values.mean()) / spread
        cleaner = _cleaners()[COMBINED[method]]()
        cleaner.fit_resample(scaled_all, pd.factorize(as_key(over[name]))[0])
        return over.iloc[np.sort(cleaner.sample_indices_)]

    if method == "cluster-centroids":
        return train.iloc[_cluster_centroids(scaled, labels, counts, random)]
    if method in CLEANER_NAMES:  # under-samplers that look at neighbours
        try:
            cleaner = _cleaners()[method]()
            cleaner.fit_resample(scaled, codes)
        except (ValueError, RuntimeError) as error:
            raise ValueError(f"{method} could not balance these classes: {error}") from None
        return train.iloc[np.sort(cleaner.sample_indices_)]

    if method in OWN:
        if smallest < 2:
            raise ValueError(f"{method} needs at least 2 rows in every class")
        new, new_labels = OWN[method](scaled, labels, counts, random)
        new = new * spread + values.mean()
        return _add_rows(train, new, new_labels, numbers, labels, random)

    if method not in OVERSAMPLERS:
        raise ValueError("unknown balancing method")
    if smallest < 2:
        raise ValueError(f"{method} needs at least 2 rows in every class")
    neighbors = min(5, smallest - 1)
    features = values.copy()
    if method in ("smote-nc", "smoten"):
        usable = [c for c in categories if train[c].nunique() <= 100]
        if not usable:
            raise ValueError(f"{method} needs a category column; use smote for numbers only")
        if method == "smoten":
            features, numbers = pd.DataFrame(index=train.index), []
        for column in usable:
            features[column] = as_key(train[column]).fillna("(missing)")
        maker = _maker(method, neighbors, [features.columns.get_loc(c) for c in usable])
    else:
        if method in ("kmeans-smote", "svm-smote"):  # these cluster or fit boundaries, so use equal units
            features = scaled
        maker = _maker(method, neighbors)
    try:
        made, made_labels = maker.fit_resample(features, labels)
    except (ValueError, RuntimeError) as error:
        raise ValueError(f"{method} could not balance these classes: {error}") from None
    new = made.iloc[len(train):].reset_index(drop=True)
    if method in ("kmeans-smote", "svm-smote"):  # back to the real units
        new = new * spread + values.mean()
    return _add_rows(train, new, np.asarray(made_labels)[len(train):], numbers, labels, random)


def _add_rows(train, new, new_labels, numbers, labels, random):
    """Add made-up rows; their other columns (ids, free text) are copied from a real row of the same class."""
    new = new.reset_index(drop=True)
    new_labels = np.asarray(new_labels, dtype=object)
    donors = np.empty(len(new_labels), dtype=int)
    for label in pd.unique(new_labels):  # one look-up per class, not per new row
        wanted = np.flatnonzero(new_labels == label)
        donors[wanted] = random.choice(np.flatnonzero(labels == label), len(wanted))
    extra = train.iloc[donors].copy().reset_index(drop=True)
    for column in new.columns:
        column_values = new[column]
        if column in numbers and pd.api.types.is_integer_dtype(train[column]):
            column_values = column_values.round().astype("int64")
        elif column not in numbers:
            column_values = column_values.astype(object).where(column_values != "(missing)", None)
        extra[column] = column_values.to_numpy()
    return pd.concat([train, extra], ignore_index=True)


def _cluster_centroids(scaled, labels, counts, random):
    """Shrink each big class to as many rows as the smallest, keeping the real row nearest each cluster centre."""
    from sklearn.cluster import KMeans

    goal = int(counts.min())
    keep = []
    for label in np.unique(labels):
        positions = np.flatnonzero(labels == label)
        if len(positions) > goal:
            points = scaled.iloc[positions].to_numpy()
            model = KMeans(n_clusters=goal, n_init=1, random_state=0).fit(points)
            chosen = {int(positions[np.argmin(((points - centre) ** 2).sum(axis=1))]) for centre in model.cluster_centers_}
            positions = np.array(sorted(chosen))
        keep.append(positions)
    return np.sort(np.concatenate(keep))


def _wanted(counts, labels):
    return [(label, int(counts.max() - (labels == label).sum())) for label in np.unique(labels) if (labels == label).sum() < counts.max()]


def _smoothed_bootstrap(scaled, labels, counts, random):
    """ROSE: pick a real row of the class and add a little Gaussian noise sized by the class's spread."""
    return _noisy(scaled, labels, counts, random, lambda points: (4 / ((points.shape[1] + 2) * len(points))) ** (1 / (points.shape[1] + 4)))


def _gaussian_noise(scaled, labels, counts, random):
    return _noisy(scaled, labels, counts, random, lambda points: 0.05)


def _noisy(scaled, labels, counts, random, width):
    rows, names = [], []
    for label, need in _wanted(counts, labels):
        points = scaled.iloc[np.flatnonzero(labels == label)].to_numpy()
        scale = points.std(axis=0)
        scale = np.where(scale > 0, scale, 1.0) * width(points)
        picked = points[random.integers(0, len(points), need)]
        rows.append(picked + random.normal(0, 1, picked.shape) * scale)
        names += [label] * need
    return pd.DataFrame(np.vstack(rows), columns=scaled.columns), np.array(names)


def _safe_level(scaled, labels, counts, random):
    """Safe-Level SMOTE: new rows are made closer to the safer of the two rows they come from."""
    from sklearn.neighbors import NearestNeighbors

    points = scaled.to_numpy()
    rows, names = [], []
    for label, need in _wanted(counts, labels):
        mine = np.flatnonzero(labels == label)
        k = min(5, len(mine) - 1)
        every = NearestNeighbors(n_neighbors=min(k + 1, len(points))).fit(points)
        near_all = every.kneighbors(points[mine], return_distance=False)[:, 1:]
        safe = (labels[near_all] == label).sum(axis=1)  # how many of a row's neighbours are the same class
        close = NearestNeighbors(n_neighbors=k + 1).fit(points[mine]).kneighbors(points[mine], return_distance=False)[:, 1:]
        made = []
        for _ in range(need):
            at = random.integers(0, len(mine))
            other = close[at, random.integers(0, close.shape[1])]
            sp, sn = safe[at], safe[other]
            ratio = np.inf if sn == 0 and sp > 0 else (1.0 if sp == sn == 0 else sp / max(sn, 1e-9))
            if sp == sn == 0:
                gap = None  # both in the middle of another class: do not make a row from them
            elif ratio == np.inf:
                gap = 0.0
            elif ratio == 1:
                gap = random.random()
            elif ratio > 1:
                gap = random.random() * (1 / ratio)
            else:
                gap = 1 - random.random() * ratio
            base = points[mine[at]]
            made.append(base if gap is None else base + gap * (points[mine[other]] - base))
        rows.append(np.vstack(made))
        names += [label] * need
    return pd.DataFrame(np.vstack(rows), columns=scaled.columns), np.array(names)


def _maker(method, neighbors, categorical=None):
    from imblearn import over_sampling as over

    classes = {"smote": over.SMOTE, "borderline-smote": over.BorderlineSMOTE, "borderline-smote-2": over.BorderlineSMOTE,
               "svm-smote": over.SVMSMOTE, "kmeans-smote": over.KMeansSMOTE, "adasyn": over.ADASYN,
               "smote-nc": over.SMOTENC, "smoten": over.SMOTEN, "random-oversample": over.RandomOverSampler}
    settings = {"random_state": 0}
    if method == "adasyn":
        settings["n_neighbors"] = neighbors
    elif method in ("smote", "smote-nc", "smoten", "borderline-smote", "borderline-smote-2", "svm-smote"):
        settings["k_neighbors"] = neighbors
    if method in ("borderline-smote", "borderline-smote-2"):
        settings.update(kind="borderline-1" if method == "borderline-smote" else "borderline-2", m_neighbors=min(10, neighbors * 2))
    if method == "kmeans-smote":
        settings.update(k_neighbors=neighbors, cluster_balance_threshold=0.1)
    if method == "smote-nc":
        settings["categorical_features"] = categorical
    return classes[method](**settings)


def _cleaners():
    from imblearn import under_sampling as under

    return {
        "tomek": under.TomekLinks, "enn": under.EditedNearestNeighbours, "renn": under.RepeatedEditedNearestNeighbours,
        "all-knn": under.AllKNN, "nearmiss-1": lambda: under.NearMiss(version=1), "nearmiss-2": lambda: under.NearMiss(version=2),
        "nearmiss-3": lambda: under.NearMiss(version=3, n_neighbors_ver3=3), "cnn": lambda: under.CondensedNearestNeighbour(random_state=0),
        "one-sided": lambda: under.OneSidedSelection(random_state=0), "neighbourhood-cleaning": under.NeighbourhoodCleaningRule,
        "instance-hardness": lambda: under.InstanceHardnessThreshold(random_state=0, cv=3),
    }


CLEANER_NAMES = ("tomek", "enn", "renn", "all-knn", "nearmiss-1", "nearmiss-2", "nearmiss-3", "cnn", "one-sided",
                 "neighbourhood-cleaning", "instance-hardness")
COMBINED = {"smote-enn": "enn", "smote-tomek": "tomek"}
OWN = {"rose": _smoothed_bootstrap, "gaussian-noise": _gaussian_noise, "safe-level-smote": _safe_level}
OVERSAMPLERS = ("smote", "borderline-smote", "borderline-smote-2", "svm-smote", "kmeans-smote", "adasyn", "smote-nc", "smoten", "random-oversample")
BALANCE_METHODS = ("undersample", "oversample", "smote", "smote-nc", "adasyn", "tomek", "enn", "borderline-smote",
                   "borderline-smote-2", "svm-smote", "kmeans-smote", "smoten", "safe-level-smote", "rose", "gaussian-noise",
                   "smote-enn", "smote-tomek", "renn", "all-knn", "nearmiss-1", "nearmiss-2", "nearmiss-3", "cnn", "one-sided",
                   "neighbourhood-cleaning", "instance-hardness", "cluster-centroids")


def target_leaks(df, target="", threshold=0.98, action="drop"):
    """Columns that give the answer away, which would make a model look better than it is."""
    if not str(target).strip():
        return df
    name = one(df, target, "target column")
    rows = training_rows(df)
    rows = rows[rows[name].notna()]
    outcome = rows[name]
    codes = pd.Series(pd.factorize(as_key(outcome))[0], index=rows.index)
    leaks = []
    for column in df.columns:
        if column == name or column in PROTECTED:
            continue
        series = rows[column]
        if not series.notna().any():
            continue
        copy = as_key(series).eq(as_key(outcome)).mean() >= threshold
        follows = False
        if is_number(series) and is_number(outcome) and series.nunique() > 1 and outcome.nunique() > 1:
            follows = abs(series.astype(float).corr(outcome.astype(float))) >= threshold
        # Each value of the column points to one class, without being different on every row.
        decides = False
        if outcome.nunique() <= 20 and 1 < series.nunique() <= len(rows) / 5:
            best = codes.groupby(as_key(series)).agg(lambda s: s.value_counts().iloc[0]).sum()
            decides = best / series.notna().sum() >= threshold
        if copy or follows or decides:
            leaks.append(column)
    note = f"Columns that give away {name}: {', '.join(map(str, leaks))}" if leaks else f"No column gives away {name}"
    out = df.drop(columns=leaks) if action == "drop" else df.copy()
    out.attrs["note"] = note
    return out
