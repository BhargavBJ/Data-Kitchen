import pandas as pd

def execute(df: pd.DataFrame) -> pd.DataFrame:
    """Drop every row that has at least one missing value."""
    return df.dropna(how='any')
