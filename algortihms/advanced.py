"""Further cleaning and preparation steps for tables."""
import difflib
import re

import numpy as np
import pandas as pd

from algortihms.common import is_number, map_text, pick
from algortihms.types import fix_booleans, fix_numbers

STOPWORDS = set("a an and are as at be but by for from has have he her his i if in is it its of on or our "
                "she so that the their them there they this to was we were will with you your".split())


def _one(df, column, what="column"):
    if not str(column).strip():
        raise ValueError(f"enter the {what} name")
    return pick(df, [str(column).strip()])[0]


def _required(df, columns):
    if not columns:
        raise ValueError("enter the column names")
    return pick(df, columns)


def _each_text(df, columns, function):
    out = df.copy()
    for column in pick(out, columns, "text"):
        out[column] = map_text(out[column], function)
    return out


# ---------- text ----------

def replace_values(df, columns=None, find="", replace=""):
    """Replace whole values; an empty replacement makes them missing."""
    if not str(find):
        return df
    out = df.copy()
    for column in pick(out, columns):
        matches = out[column].astype("string").str.strip().str.casefold() == str(find).strip().casefold()
        matches = matches.fillna(False).astype(bool)
        if not matches.any():
            continue
        value = None if replace == "" else replace
        if value is not None and is_number(out[column]):
            number = pd.to_numeric(value, errors="coerce")
            value = number if pd.notna(number) else value
        if value is not None and not isinstance(value, type(out[column].dropna().iloc[0])):
            out[column] = out[column].astype(object)
        out.loc[matches, column] = value
    return out


def regex_replace(df, columns=None, pattern="", replacement=""):
    if not pattern:
        return df
    try:
        compiled = re.compile(pattern)
        return _each_text(df, columns, lambda v: compiled.sub(replacement, v))
    except re.error as error:
        raise ValueError(f"the pattern is not valid: {error}") from None


def keep_digits(df, columns=None):
    """Strip everything but digits, e.g. from phone numbers or codes."""
    if not columns:
        raise ValueError("enter the column names")
    return _each_text(df, columns, lambda v: re.sub(r"\D", "", v) or None)


def standard_phone(df, columns=None, digits=10):
    out = df.copy()
    for column in _required(out, columns):
        text = out[column].astype("string").str.replace(r"\.0$", "", regex=True).str.replace(r"\D", "", regex=True)
        out[column] = text.str[-int(digits):].where(text.str.len() >= int(digits)).astype(object).where(lambda s: s.notna(), None)
    return out


def remove_stopwords(df, columns=None):
    if not columns:
        raise ValueError("enter the column names")
    return _each_text(df, columns, lambda v: " ".join(w for w in v.split() if w.casefold() not in STOPWORDS))


# ---------- types ----------

def convert_type(df, columns=None, to="text"):
    out = df.copy()
    for column in _required(out, columns):
        series = out[column]
        if to == "text":
            out[column] = series.astype("string").astype(object).where(series.notna(), None)
        elif to == "category":
            out[column] = series.astype("category")
        elif to == "number":
            out[column] = series.astype(float) if is_number(series) else fix_numbers(out[[column]], ratio=0)[column]
        elif to == "date":
            out[column] = pd.to_datetime(series, errors="coerce", format="mixed")
        elif to == "boolean":
            out[column] = fix_booleans(out[[column]].astype(str).where(series.notna(), None))[column]
        else:
            raise ValueError("unknown type")
    return out


def format_dates(df, columns=None, pattern="%Y-%m-%d"):
    out = df.copy()
    for column in pick(out, columns):
        if pd.api.types.is_datetime64_any_dtype(out[column]):
            out[column] = out[column].dt.strftime(pattern)
    return out


# ---------- columns ----------

def rename_columns(df, changes=""):
    """'old:new, other:better'"""
    mapping = {}
    for pair in filter(None, (p.strip() for p in changes.split(","))):
        old, separator, new = pair.partition(":")
        if not separator or not new.strip():
            raise ValueError("write renames as old:new, other:better")
        mapping[_one(df, old)] = new.strip()
    out = df.rename(columns=mapping)
    if out.columns.duplicated().any():
        raise ValueError("two columns would end up with the same name")
    return out


def keep_columns(df, columns=None):
    return df[_required(df, columns)]


def split_column(df, column="", separator=" "):
    if not str(column).strip() or not separator:
        return df
    name = _one(df, column)
    parts = df[name].astype("string").str.split(separator, n=9, expand=True, regex=False)
    out = df.copy()
    for position in parts.columns:
        out[f"{name}_{position + 1}"] = parts[position].astype(object).where(parts[position].notna(), None)
    return out


def merge_columns(df, columns=None, separator=" ", name="merged"):
    chosen = _required(df, columns)
    out = df.copy()
    out[name] = [separator.join(str(v) for v in row if pd.notna(v)) or None
                 for row in df[chosen].itertuples(index=False, name=None)]
    return out


def drop_id_columns(df):
    """Whole-number or text columns where every value is different."""
    if len(df) < 20:
        return df
    ids = [c for c in df.columns
           if df[c].nunique() == len(df) and not pd.api.types.is_float_dtype(df[c])
           and not pd.api.types.is_datetime64_any_dtype(df[c])]
    return df.drop(columns=ids)


# ---------- rows ----------

def filter_rows(df, column="", operator="equals", value=""):
    """Keep the rows that match."""
    if not str(column).strip():
        return df
    name = _one(df, column)
    series = df[name]
    if operator in ("greater than", "less than"):
        number = pd.to_numeric(value, errors="coerce")
        if pd.isna(number):
            raise ValueError("enter a number to compare with")
        numbers = pd.to_numeric(series, errors="coerce")
        keep = numbers > number if operator == "greater than" else numbers < number
    else:
        text = series.astype("string").str.casefold()
        wanted = str(value).casefold()
        keep = text.str.contains(wanted, regex=False) if operator in ("contains", "does not contain") else text == wanted
        if operator in ("not equals", "does not contain"):
            keep = ~keep.fillna(False)
    return df[keep.fillna(False).astype(bool).to_numpy()]


def sort_rows(df, columns=None, order="ascending"):
    return df.sort_values(_required(df, columns), ascending=order == "ascending", kind="stable")


def sample_rows(df, rows=1000):
    return df if len(df) <= rows else df.sample(n=int(rows), random_state=0).sort_index()


def fuzzy_duplicates(df, columns=None, similarity=90):
    """Drop rows whose key text is nearly the same as an earlier row's."""
    chosen = _required(df, columns)
    if len(df) > 20000:
        raise ValueError("near-duplicate search is limited to 20,000 rows")
    seen, keep = {}, []
    for row in df[chosen].itertuples(index=False, name=None):
        key = " ".join(str(v) for v in row if pd.notna(v)).casefold().strip()
        bucket = seen.setdefault(key[:1], [])  # only compare text starting alike
        duplicate = bool(key) and bool(difflib.get_close_matches(key, bucket, n=1, cutoff=similarity / 100))
        keep.append(not duplicate)
        if not duplicate:
            bucket.append(key)
    return df[np.array(keep, dtype=bool)]


# ---------- missing values ----------

def group_impute(df, columns=None, group_by="", method="median"):
    if not str(group_by).strip():
        return df
    group = _one(df, group_by, "group-by column")
    out = df.copy()
    for column in pick(out, columns):
        if column == group or (method != "mode" and not is_number(out[column])):
            continue
        grouped = out.groupby(group, dropna=False)[column]
        if method == "mode":
            common = grouped.agg(lambda s: s.mode().iloc[0] if not s.mode().empty else None)
            fill = out[group].map(common)
        else:
            fill = grouped.transform(method)
        out[column] = out[column].fillna(fill)
    return out


def iterative_impute(df, columns=None):
    """MICE: estimate each column from the others, repeatedly."""
    out = df.copy()
    numbers = [c for c in pick(out, columns, "number") if out[c].notna().any()]
    if len(numbers) < 2 or not out[numbers].isna().any().any():
        return out
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    out[numbers] = IterativeImputer(random_state=0, max_iter=10).fit_transform(out[numbers].astype(float))
    return out


def random_impute(df, columns=None):
    """Fill gaps with values drawn from the same column, keeping its spread."""
    out = df.copy()
    random = np.random.default_rng(0)
    for column in pick(out, columns):
        present, gaps = out[column].dropna(), out[column].isna()
        if len(present) and gaps.any():
            out.loc[gaps, column] = random.choice(present.to_numpy(), size=int(gaps.sum()))
    return out


# ---------- outliers ----------

def remove_mad(df, columns=None, limit=3.5):
    """Modified z-score, based on the median; less swayed by the outliers themselves."""
    keep = np.ones(len(df), dtype=bool)
    for column in pick(df, columns, "number"):
        values = df[column].astype(float).to_numpy()
        median = np.nanmedian(values) if np.isfinite(values).any() else np.nan
        spread = np.nanmedian(np.abs(values - median)) if np.isfinite(median) else 0
        if spread > 0:
            keep &= np.isnan(values) | (0.6745 * np.abs(values - median) / spread <= limit)
    return df[keep]


def local_outlier(df, columns=None, neighbors=20):
    numbers = [c for c in pick(df, columns, "number") if df[c].notna().any()]
    if not numbers or len(df) <= neighbors:
        return df
    if len(df) > 100000:
        raise ValueError("local outlier factor is limited to 100,000 rows")
    from sklearn.neighbors import LocalOutlierFactor

    values = df[numbers].astype(float)
    values = values.fillna(values.median())
    values = (values - values.mean()) / values.std().replace(0, 1)
    return df[LocalOutlierFactor(n_neighbors=int(neighbors)).fit_predict(values) == 1]


# ---------- encoding and features ----------

def group_rare(df, columns=None, percent=1.0):
    out = df.copy()
    for column in pick(out, columns, "text"):
        share = out[column].value_counts(normalize=True)
        rare = set(share[share < percent / 100].index)
        if rare:
            out[column] = out[column].map(lambda v: "Other" if v in rare else v)
    return out


def ordinal_encode(df, column="", order=""):
    """'low, medium, high' becomes 0, 1, 2."""
    levels = [level.strip().casefold() for level in order.split(",") if level.strip()]
    if not str(column).strip() or not levels:
        return df
    name = _one(df, column)
    codes = {level: code for code, level in enumerate(levels)}
    out = df.copy()
    out[name] = out[name].map(lambda v: codes.get(str(v).strip().casefold()) if pd.notna(v) else None).astype("Int64")
    return out


def frequency_encode(df, columns=None):
    out = df.copy()
    for column in pick(out, columns, "text"):
        out[column] = out[column].map(out[column].value_counts(normalize=True)).astype(float)
    return out


def bin_numbers(df, columns=None, bins=5, method="equal width"):
    out = df.copy()
    for column in pick(out, columns, "number"):
        values = out[column].astype(float)
        if values.nunique() < 2:
            continue
        cut = pd.qcut(values, int(bins), labels=False, duplicates="drop") if method == "equal count" \
            else pd.cut(values, int(bins), labels=False)
        out[f"{column}_bin"] = cut.astype("Int64")
    return out


def _sklearn_columns(df, columns, make):
    out = df.copy()
    numbers = [c for c in pick(out, columns, "number") if out[c].nunique() > 1]
    if numbers and len(out) > 1:
        out[numbers] = make(len(out)).fit_transform(out[numbers].astype(float))
    return out


def power_transform(df, columns=None):
    """Yeo-Johnson: makes skewed numbers look more normal."""
    from sklearn.preprocessing import PowerTransformer

    return _sklearn_columns(df, columns, lambda rows: PowerTransformer())


def quantile_transform(df, columns=None):
    from sklearn.preprocessing import QuantileTransformer

    return _sklearn_columns(df, columns, lambda rows: QuantileTransformer(n_quantiles=min(1000, rows), output_distribution="normal"))


def max_abs(df, columns=None):
    out = df.copy()
    for column in pick(out, columns, "number"):
        out[column] = out[column].astype(float) / (out[column].abs().max() or 1)
    return out


def normalize_rows(df, columns=None):
    """Scale each row's numbers to length 1."""
    out = df.copy()
    numbers = pick(out, columns, "number")
    if numbers:
        values = out[numbers].astype(float)
        length = np.sqrt((values ** 2).sum(axis=1)).replace(0, 1)
        out[numbers] = values.div(length, axis=0)
    return out


def cyclical_dates(df, columns=None):
    """Month and weekday as sine/cosine, so December sits next to January."""
    out = df.copy()
    for column in pick(out, columns):
        if pd.api.types.is_datetime64_any_dtype(out[column]):
            for part, value, period in (("month", out[column].dt.month - 1, 12), ("weekday", out[column].dt.dayofweek, 7)):
                out[f"{column}_{part}_sin"] = np.sin(2 * np.pi * value / period)
                out[f"{column}_{part}_cos"] = np.cos(2 * np.pi * value / period)
    return out


def pca(df, columns=None, components=2):
    numbers = [c for c in pick(df, columns, "number") if df[c].notna().any()]
    count = min(int(components), len(numbers), len(df))
    if len(numbers) < 2 or count < 1:
        return df
    from sklearn.decomposition import PCA

    values = df[numbers].astype(float)
    values = values.fillna(values.median())
    values = (values - values.mean()) / values.std().replace(0, 1).fillna(1)
    parts = PCA(n_components=count, random_state=0).fit_transform(values)
    out = df.drop(columns=numbers)
    for index in range(count):
        out[f"pca_{index + 1}"] = parts[:, index]
    return out


def low_variance(df, threshold=0.01):
    flat = [c for c in pick(df, kind="number") if len(df) > 1 and df[c].var() <= threshold]
    return df.drop(columns=flat)


# ---------- ready for training ----------

def balance_classes(df, target="", method="undersample"):
    if not str(target).strip():
        return df
    name = _one(df, target, "target column")
    counts = df[name].value_counts()
    if len(counts) < 2:
        return df
    if len(counts) > 100:
        raise ValueError("the target has more than 100 classes")
    goal = counts.min() if method == "undersample" else counts.max()
    if goal * len(counts) > 2_000_000:
        raise ValueError("balancing would create more than 2 million rows")
    random = np.random.default_rng(0)
    numbers = [c for c in pick(df, kind="number") if c != name]
    parts = []
    for label, count in counts.items():
        group = df[df[name] == label]
        if count > goal:
            parts.append(group.iloc[np.sort(random.choice(count, goal, replace=False))])
            continue
        parts.append(group)
        if count == goal:
            continue
        picks = random.integers(0, count, goal - count)
        extra = group.iloc[picks].copy()
        if method == "smote" and numbers and count > 1:
            # New rows part-way between a row and one of its nearest neighbours.
            from sklearn.neighbors import NearestNeighbors

            values = group[numbers].astype(float)
            values = values.fillna(values.median()).fillna(0).to_numpy()
            near = NearestNeighbors(n_neighbors=min(6, count)).fit(values).kneighbors(values, return_distance=False)
            other = near[picks, random.integers(1, near.shape[1], len(picks))]
            share = random.random(len(picks))[:, None]
            made = values[picks] + share * (values[other] - values[picks])
            for position, column in enumerate(numbers):
                column_values = made[:, position]
                if pd.api.types.is_integer_dtype(df[column]):
                    column_values = np.rint(column_values).astype(int)
                extra[column] = column_values
        parts.append(extra)
    rest = df[df[name].isna()]
    return pd.concat(parts + [rest], ignore_index=True)


def split_data(df, target="", validation=15, test=15):
    """Add a `split` column: train, validation or test."""
    if validation < 0 or test < 0 or validation + test >= 100:
        raise ValueError("validation plus test must be below 100")
    groups = [np.arange(len(df))]
    if str(target).strip():  # keep class proportions the same in every split
        labels = df[_one(df, target, "target column")].astype(str).reset_index(drop=True)
        groups = [np.asarray(index) for index in labels.groupby(labels).groups.values()]
    split = np.full(len(df), "train", dtype=object)
    random = np.random.default_rng(0)
    for group in groups:
        shuffled = random.permutation(group)
        held = int(round(len(group) * test / 100))
        checked = int(round(len(group) * validation / 100))
        split[shuffled[:held]] = "test"
        split[shuffled[held:held + checked]] = "validation"
    out = df.copy()
    out["split"] = split
    return out
