import pandas as pd

from algortihms.common import is_number, pick


def impute_mode(df, columns=None):
    out = df.copy()
    for column in pick(out, columns):
        modes = out[column].mode()
        if not modes.empty:
            out[column] = out[column].fillna(modes.iloc[0])
    return out


def fill_constant(df, columns=None, value="0"):
    out = df.copy()
    number = pd.to_numeric(value, errors="coerce")
    for column in pick(out, columns):
        if is_number(out[column]):
            if pd.notna(number):
                out[column] = out[column].fillna(number)
        elif out[column].dtype == object:
            out[column] = out[column].fillna(value)
    return out


def _fill(df, columns, method):
    out = df.copy()
    for column in pick(out, columns):
        out[column] = getattr(out[column], method)()
    return out


def forward_fill(df, columns=None):
    return _fill(df, columns, "ffill")


def backward_fill(df, columns=None):
    return _fill(df, columns, "bfill")


def interpolate(df, columns=None):
    out = df.copy()
    for column in pick(out, columns, "number"):
        out[column] = out[column].astype(float).interpolate(limit_direction="both")
    return out


def knn_impute(df, columns=None, neighbors=5):
    out = df.copy()
    numbers = [c for c in pick(out, columns, "number") if out[c].notna().any()]
    if not numbers or not out[numbers].isna().any().any():
        return out
    if len(out) > 20000:
        raise ValueError("KNN imputation is limited to 20,000 rows; use median instead")
    from sklearn.impute import KNNImputer

    values = out[numbers].astype(float)
    spread = values.std().replace(0, 1).fillna(1)  # scale so large columns do not dominate
    filled = KNNImputer(n_neighbors=int(neighbors)).fit_transform(values / spread)
    out[numbers] = pd.DataFrame(filled, index=out.index, columns=numbers) * spread
    return out


def missing_flags(df, columns=None):
    """Add a 0/1 column marking where values were missing. Run before imputing."""
    out = df.copy()
    for column in pick(df, columns):
        if df[column].isna().any():
            out[f"{column}_was_missing"] = df[column].isna().astype(int)
    return out
