import pandas as pd

from algortihms.common import pick

def execute(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    cleaned_df = df.copy()

    for column in pick(cleaned_df, columns, "number"):
        cleaned_df[column] = cleaned_df[column].fillna(cleaned_df[column].median())

    return cleaned_df
