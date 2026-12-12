import pandas as pd

def execute(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that are exact copies of an earlier row."""
    return df.drop_duplicates()
