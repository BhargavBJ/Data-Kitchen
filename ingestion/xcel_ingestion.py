import zipfile

import pandas as pd

EXCEL_EXTENSIONS = (".xlsx", ".xlsm", ".xls")


def _read(file_path, sheet):
    engine = "xlrd" if str(file_path).lower().endswith(".xls") else "openpyxl"
    try:
        return pd.read_excel(file_path, sheet_name=sheet, engine=engine)
    except zipfile.BadZipFile:
        raise ValueError("Not a valid Excel file (it may be empty or damaged)") from None
    except ImportError:
        raise ValueError("Reading .xls files needs the xlrd package") from None
    except Exception as error:  # xlrd has its own error types
        raise ValueError(f"Could not read the Excel file: {error}") from None


def load_excel(file_path, sheet=0):
    return _read(file_path, sheet)


def load_sheets(file_path):
    """[(sheet name, frame)] for every sheet that has something in it."""
    return [(name, frame) for name, frame in _read(file_path, None).items() if frame.shape[1]]
