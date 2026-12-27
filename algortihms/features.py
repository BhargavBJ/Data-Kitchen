"""New columns made from existing ones, and choosing which columns to keep."""
from itertools import combinations

import numpy as np
import pandas as pd

from algortihms.common import (Learned, as_key, is_date, is_number, is_text, map_text, named, native, one,
                               pick, required)
from algortihms.missing import dropped_columns


def _operand(df, value):
    """A column name, or a plain number."""
    text = str(value).strip()
    number = pd.to_numeric(text, errors="coerce")
    if pd.notna(number) and named(df, text) is None:
        return float(number)
    return pd.to_numeric(df[one(df, text)], errors="coerce").astype(float)


def formula(df, left="", operator="multiply", right="", name="result"):
    """e.g. price multiply quantity."""
    if not str(left).strip() or not str(right).strip():
        return df
    a, b = _operand(df, left), _operand(df, right)
    functions = {"add": lambda: a + b, "subtract": lambda: a - b, "multiply": lambda: a * b,
                 "divide": lambda: a / (b.replace(0, np.nan) if isinstance(b, pd.Series) else (b or np.nan))}
    out = df.copy()
    out[name.strip() or "result"] = functions[operator]()
    return out


def ratio(df, top="", bottom=""):
    if not str(top).strip() or not str(bottom).strip():
        return df
    return formula(df, top, "divide", bottom, f"{top.strip()}_per_{bottom.strip()}")


def interactions(df, columns=None):
    """Multiply every pair of the chosen number columns."""
    numbers = pick(df, columns, "number")
    if len(numbers) > 20:
        raise ValueError("choose at most 20 columns")
    made = {f"{a}_x_{b}": df[a].astype(float) * df[b].astype(float) for a, b in combinations(numbers, 2)}
    return pd.concat([df, pd.DataFrame(made, index=df.index)], axis=1) if made else df


def polynomial(df, columns=None, degree=2):
    if not 2 <= degree <= 5:
        raise ValueError("degree must be between 2 and 5")
    numbers = pick(df, columns, "number")
    made = {f"{c}_pow{d}": df[c].astype(float) ** d for c in numbers for d in range(2, int(degree) + 1)}
    return pd.concat([df, pd.DataFrame(made, index=df.index)], axis=1) if made else df


def date_flags(df, columns=None, country=""):
    """Quarter, weekend and (for a country code such as US or IN) holiday."""
    calendar = None
    if country.strip():
        import holidays

        try:
            calendar = holidays.country_holidays(country.strip().upper())
        except NotImplementedError:
            raise ValueError(f"no holiday calendar for '{country}'; use a code such as US, IN or GB") from None
    out = df.copy()
    for column in pick(out, columns):
        if not is_date(out[column]):
            continue
        dates = out[column]
        out[f"{column}_quarter"] = dates.dt.quarter.astype("Int64")
        out[f"{column}_weekend"] = (dates.dt.dayofweek >= 5).astype("Int64").where(dates.notna())
        if calendar is not None:
            out[f"{column}_holiday"] = pd.array(
                [pd.NA if pd.isna(d) else int(d.date() in calendar) for d in dates], dtype="Int64")
    return out


def cyclical_dates(df, columns=None):
    """Month and weekday as sine/cosine, so December sits next to January."""
    out = df.copy()
    for column in pick(out, columns):
        if is_date(out[column]):
            for part, value, period in (("month", out[column].dt.month - 1, 12), ("weekday", out[column].dt.dayofweek, 7)):
                out[f"{column}_{part}_sin"] = np.sin(2 * np.pi * value / period)
                out[f"{column}_{part}_cos"] = np.cos(2 * np.pi * value / period)
    return out


def _in_order(df, columns, order_by, group_by, make):
    """Apply `make(series_or_groups)` in date order, within each group."""
    ordered = df
    if str(order_by).strip():
        ordered = df.sort_values(one(df, order_by, "order-by column"), kind="stable")
    keys = ordered[one(df, group_by, "group-by column")] if str(group_by).strip() else None
    out = df.copy()
    for column in pick(df, columns, "number"):
        series = ordered[column].astype(float)
        source = series.groupby(keys, dropna=False) if keys is not None else series
        for name, values in make(column, source, keys):
            out[name] = values.reindex(df.index) if df.index.is_unique else values.sort_index()
    return out


def lag(df, columns=None, periods=1, order_by="", group_by=""):
    """The value from `periods` rows earlier."""
    required(df, columns)
    if periods < 1:
        raise ValueError("periods must be at least 1")
    df = df.reset_index(drop=True)
    return _in_order(df, columns, order_by, group_by,
                     lambda c, source, keys: [(f"{c}_lag{int(periods)}", source.shift(int(periods)))])


def rolling(df, columns=None, window=7, statistic="mean", order_by="", group_by=""):
    """A moving average (or sum, min, max) of the rows up to and including this one."""
    required(df, columns)
    if window < 1:
        raise ValueError("the window must be at least 1")
    df = df.reset_index(drop=True)

    def make(column, source, keys):
        def moving(series):
            return getattr(series.rolling(int(window), min_periods=1), statistic)()

        values = source.transform(moving) if keys is not None else moving(source)
        return [(f"{column}_{statistic}{int(window)}", values)]

    return _in_order(df, columns, order_by, group_by, make)


def resample(df, date_column="", frequency="day", how="sum", group_by=""):
    """One row per hour, day, week or month."""
    if not str(date_column).strip():
        return df
    name = one(df, date_column, "date column")
    times = df[name] if is_date(df[name]) else pd.to_datetime(df[name], errors="coerce", format="mixed")
    rule = {"hour": "h", "day": "D", "week": "W", "month": "MS", "year": "YS"}[frequency]
    keys = [pd.Grouper(key=name, freq=rule)]
    if str(group_by).strip():
        keys.append(one(df, group_by, "group-by column"))
    numbers = [c for c in pick(df, kind="number") if c not in keys]
    if not numbers:
        raise ValueError("there are no number columns to summarise")
    table = df.assign(**{name: times}).dropna(subset=[name])
    return table.groupby(keys, dropna=False)[numbers].agg(how).reset_index()


def text_length(df, columns=None):
    out = df.copy()
    for column in pick(out, columns, "text"):
        out[f"{column}_length"] = map_text(out[column], len).where(out[column].notna()).astype("Int64")
        out[f"{column}_words"] = map_text(out[column], lambda v: len(v.split())).where(out[column].notna()).astype("Int64")
    return out


# ---------- choosing columns ----------

def _correlated(df, threshold=0.95):
    numbers = pick(df, kind="number")
    if len(numbers) < 2:
        return df
    matrix = df[numbers].corr().abs()
    upper = matrix.where(np.triu(np.ones(matrix.shape, dtype=bool), k=1))
    return df.drop(columns=[c for c in upper.columns if (upper[c] > threshold).any()])


def _flat(df, threshold=0.01):
    return df.drop(columns=[c for c in pick(df, kind="number") if len(df) > 1 and df[c].var() <= threshold])


def _vif(df, limit=10):
    """Drop, one at a time, the column best predicted by the other number columns."""
    numbers = [c for c in pick(df, kind="number") if df[c].nunique() > 1]
    values = df[numbers].astype(float)
    values = values.fillna(values.median())
    while len(numbers) > 1:
        correlation = np.corrcoef(values[numbers].to_numpy(), rowvar=False)
        inflation = np.diag(np.linalg.pinv(correlation, rcond=1e-10))
        # An exact combination of other columns shows up as a zero eigenvalue instead.
        eigenvalues, vectors = np.linalg.eigh(correlation)
        if eigenvalues[0] < 1e-8:
            worst = int(np.abs(vectors[:, 0]).argmax())
        elif inflation.max() > limit:
            worst = int(inflation.argmax())
        else:
            break
        df = df.drop(columns=[numbers[worst]])
        numbers = numbers[:worst] + numbers[worst + 1:]
    return df


drop_correlated_columns = dropped_columns(_correlated)
low_variance = dropped_columns(_flat)
vif_filter = dropped_columns(_vif)


def _features(train, target):
    """Every usable column but the target, as numbers."""
    table = pd.DataFrame(index=train.index)
    discrete = []
    for column in pick(train):
        if column == target:
            continue
        series = train[column]
        if is_number(series) or pd.api.types.is_bool_dtype(series):
            numbers = series.astype(float)
            table[str(column)] = numbers.fillna(numbers.median() if numbers.notna().any() else 0)
            discrete.append(False)
        elif is_text(series) or isinstance(series.dtype, pd.CategoricalDtype):
            table[str(column)] = pd.factorize(as_key(series))[0]
            discrete.append(True)
    return table, discrete


def _select_fit(method):
    def fit(train, target="", keep=10):
        if not str(target).strip():
            return {"drop": []}
        name = one(train, target, "target column")
        rows = train[train[name].notna()]
        outcome = rows[name]
        classes = not is_number(outcome) or outcome.nunique() <= 20
        table, discrete = _features(rows, name)
        if not len(table.columns) or keep < 1:
            return {"drop": []}
        if method == "chi-square":
            from sklearn.feature_selection import chi2

            if not classes:
                raise ValueError("chi-square needs a target made of classes")
            positive = table - table.min()
            scores = np.nan_to_num(chi2(positive, pd.factorize(as_key(outcome))[0])[0])
        else:
            from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

            if classes:
                scores = mutual_info_classif(table, pd.factorize(as_key(outcome))[0], discrete_features=discrete, random_state=0)
            else:
                scores = mutual_info_regression(table, outcome.astype(float), discrete_features=discrete, random_state=0)
        order = np.argsort(-scores, kind="stable")
        return {"drop": [table.columns[i] for i in order[int(keep):]]}

    return fit


def _drop_apply(df, state):
    return df.drop(columns=[c for c in df.columns if str(c) in state["drop"]])


mutual_information = Learned(_select_fit("mutual information"), _drop_apply)
chi_square = Learned(_select_fit("chi-square"), _drop_apply)
