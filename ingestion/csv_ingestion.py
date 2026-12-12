import pandas as pd

CSV_EXTENSIONS = (".csv", ".tsv")

def load_csv(file_path):
    separator = "\t" if str(file_path).lower().endswith(".tsv") else ","
    try:
        return pd.read_csv(file_path, sep=separator, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(file_path, sep=separator, encoding="latin-1")
    except pd.errors.EmptyDataError:
        raise ValueError("The file is empty") from None
