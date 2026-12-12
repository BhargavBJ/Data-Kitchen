import math
import pandas as pd

def execute(df: pd.DataFrame, threshold: float = 0.5, axis: str = "rows") -> pd.DataFrame:
    """Keep rows (or columns) where at least `threshold` of the values are present."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if axis not in ("rows", "columns"):
        raise ValueError("axis must be 'rows' or 'columns'")

    if axis == "rows":
        return df.dropna(axis=0, thresh=math.ceil(threshold * df.shape[1]))
    return df.dropna(axis=1, thresh=math.ceil(threshold * df.shape[0]))
