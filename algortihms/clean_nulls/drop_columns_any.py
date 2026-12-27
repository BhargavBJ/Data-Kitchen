import pandas as pd

def execute(df: pd.DataFrame) -> pd.DataFrame:
    """Drop every column that has at least one missing value."""
    return df.dropna(axis=1, how='any')
