"""Write cleaned tables as CSV, Excel, Parquet or JSON, optionally one file per split."""
import io
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

FORMATS = {"csv": "text/csv", "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
           "parquet": "application/vnd.apache.parquet", "json": "application/json", "jsonl": "application/x-ndjson"}
EXCEL_ROWS = 1_048_575
ILLEGAL = re.compile(r"[\000-\010\013\014\016-\037]")


def parts(frames, by_split=False):
    """[(file name without extension, frame)] for the tables, divided by split if asked."""
    out, used = [], set()
    for name, frame in frames:
        stem = f"{Path(name).with_suffix('').as_posix().replace('/', '_')}-cleaned"
        pieces = [(stem, frame)]
        if by_split and "split" in frame.columns:
            pieces = [(f"{stem}-{split}", rows.drop(columns="split"))
                      for split, rows in frame.groupby("split", sort=False)]
        for label, piece in pieces:
            entry, number = label, 2
            while entry.casefold() in used:
                entry, number = f"{label}_{number}", number + 1
            used.add(entry.casefold())
            out.append((entry, piece))
    return out


def _named_uniquely(frame):
    """Text column names that do not repeat, as Parquet and JSON require."""
    names = []
    for column in frame.columns:
        name, number = str(column), 2
        while name in names:
            name, number = f"{column}_{number}", number + 1
        names.append(name)
    return frame.set_axis(names, axis=1)


def _excel_safe(frame):
    if len(frame) > EXCEL_ROWS:
        raise ValueError("Excel holds about a million rows; choose CSV or Parquet")
    out = frame.copy()
    for column in out.columns:
        series = out[column]
        if isinstance(series.dtype, pd.DatetimeTZDtype):
            out[column] = series.dt.tz_localize(None)
        elif pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            out[column] = series.map(lambda v: ILLEGAL.sub("", v) if isinstance(v, str) else v)
    return out


def _parquet(frame):
    frame = _named_uniquely(frame)
    content = io.BytesIO()
    try:
        frame.to_parquet(content, index=False)
    except (TypeError, ValueError):  # a column mixing numbers and text is written as text
        mixed = frame.copy()
        for column in mixed.columns:
            if mixed[column].dtype == object:
                mixed[column] = mixed[column].map(lambda v: None if pd.isna(v) else str(v))
        content = io.BytesIO()
        mixed.to_parquet(content, index=False)
    return content.getvalue()


def to_bytes(frame, kind):
    if kind == "csv":
        return frame.to_csv(index=False).encode("utf-8")
    if kind == "parquet":
        return _parquet(frame)
    if kind in ("json", "jsonl"):
        return _named_uniquely(frame).to_json(orient="records", lines=kind == "jsonl", date_format="iso",
                                              force_ascii=False, default_handler=str).encode("utf-8")
    content = io.BytesIO()
    _excel_safe(frame).to_excel(content, index=False, engine="openpyxl")
    return content.getvalue()


def workbook(pieces):
    """Several tables as the sheets of one Excel file."""
    content, used = io.BytesIO(), set()
    with pd.ExcelWriter(content, engine="openpyxl") as writer:
        for name, frame in pieces:
            base = re.sub(r"[\[\]:*?/\\]", "_", name.replace("-cleaned", ""))[:31] or "sheet"
            sheet, number = base, 2
            while sheet.casefold() in used:
                sheet, number = f"{base[:28]}_{number}", number + 1
            used.add(sheet.casefold())
            _excel_safe(frame).to_excel(writer, sheet_name=sheet, index=False)
    return content.getvalue()


def bundle(frames, kind="csv", by_split=False):
    """(content, file name, mime type) for a download."""
    if kind not in FORMATS:
        raise ValueError("Unknown file format")
    pieces = parts(frames, by_split)
    if len(pieces) == 1:
        name, frame = pieces[0]
        return to_bytes(frame, kind), f"{name}.{kind}", FORMATS[kind]
    if kind == "xlsx":
        return workbook(pieces), "cleaned.xlsx", FORMATS[kind]
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, frame in pieces:
            archive.writestr(f"{name}.{kind}", to_bytes(frame, kind))
    return content.getvalue(), "cleaned.zip", "application/zip"


def recipe(steps, reports, kind="tables"):
    """A recipe file: the steps, and what each learned from each table.

    `reports` is [(table name, report)] where each report entry says which step it came from.
    """
    out = []
    for position, step in enumerate(steps):
        name, params = step[0], step[1]
        learned = {table: entry["learned"] for table, report in reports
                   for entry in report if entry["at"] == position and entry["learned"] is not None}
        out.append({"name": name, "params": params, **({"learned": learned} if learned else {})})
    return json.dumps({"data_kitchen_recipe": 1, "kind": kind, "steps": out}, ensure_ascii=False, indent=1)
