"""Load a text dataset as one table: a `text` column, a `label` column if there is one.

Two shapes are read. Plain files (.txt, .md, .log), where a document is a line, a
paragraph or a whole file and folder names can give the class. And tables (.csv, .tsv,
.json, .jsonl) with a column of text and usually a column of labels.
"""
import json
from pathlib import Path

import pandas as pd

from ingestion.csv_ingestion import CSV_EXTENSIONS, load_csv
from ingestion.text_ingestion import TEXT_EXTENSIONS

JSON_EXTENSIONS = (".json", ".jsonl")
RECORD_EXTENSIONS = CSV_EXTENSIONS + JSON_EXTENSIONS
DOCUMENT_EXTENSIONS = TEXT_EXTENSIONS + RECORD_EXTENSIONS
MAX_DOCUMENTS = 200_000
UNITS = ("auto", "line", "paragraph", "file")

SPLIT_NAMES = {"train": "train", "training": "train", "test": "test", "testing": "test",
               "val": "validation", "valid": "validation", "validation": "validation", "dev": "validation"}
# Folder names that only say "documents live here", not what kind they are.
GENERIC_FOLDERS = {"data", "dataset", "datasets", "text", "texts", "txt", "docs", "documents", "corpus", "files"}
NOT_DATA = {"readme", "license", "licence", "changelog", "notice", "requirements"}
TEXT_NAMES = ("text", "content", "review", "sentence", "message", "body", "tweet", "comment", "document",
              "article", "headline", "description", "prompt", "question", "title")
LABEL_NAMES = ("label", "labels", "class", "category", "sentiment", "target", "rating", "intent", "topic",
               "stars", "score", "toxic", "spam", "is_spam", "v1")
RESERVED = ("text", "label", "doc", "part", "tokens", "token_count", "augmented")


def load(folder, unit="auto"):
    """Everything about the text dataset under `folder`, as a dict (see the end)."""
    if unit not in UNITS:
        raise ValueError("a document must be a line, a paragraph or a file")
    folder = Path(folder)
    files = sorted(f for f in folder.rglob("*")
                   if f.is_file() and f.suffix.lower() in DOCUMENT_EXTENSIONS
                   and "__MACOSX" not in f.parts and not f.name.startswith("."))
    if not files:
        raise ValueError("There are no text files here")
    records = [f for f in files if f.suffix.lower() in RECORD_EXTENSIONS]
    plain = [f for f in files if f.suffix.lower() in TEXT_EXTENSIONS]
    plain = [f for f in plain if f.stem.casefold() not in NOT_DATA] or plain
    warnings = []
    # A dataset is either tables or plain files; the other kind is usually notes about it.
    structured = bool(records) and (len(plain) <= 2 or len(plain) <= len(records))
    ignored = plain if structured else records
    if ignored:
        warnings.append(f"{len(ignored)} other file(s) were not read: {', '.join(f.name for f in ignored[:3])}"
                        + (" …" if len(ignored) > 3 else ""))

    if structured:
        raw = _drop_debris(_records(folder, records, warnings), warnings)
        text_column, label_column = guess_columns(raw)
        used = ""
    else:
        raw, used = _plain(folder, plain, unit, warnings)
        text_column, label_column = "text", "label" if "label" in raw.columns else ""
    if len(raw) > MAX_DOCUMENTS:
        warnings.append(f"Only the first {MAX_DOCUMENTS} of {len(raw)} documents were loaded")
        raw = raw.iloc[:MAX_DOCUMENTS]
    if raw.empty:
        raise ValueError("; ".join(warnings) or "The files have no text in them")
    return {"raw": raw, "frame": standardise(raw, text_column, label_column), "text_column": text_column,
            "label_column": label_column, "structured": structured, "unit": used, "warnings": warnings}


# ---------- plain files ----------

def _read(path):
    content = path.read_bytes()
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("cp1252", errors="replace")


def _place(folder, file):
    """(label, split) as the folders around a file suggest them."""
    parts = file.relative_to(folder).parts[:-1]
    split = next((SPLIT_NAMES[p.casefold()] for p in parts if p.casefold() in SPLIT_NAMES), "")
    named = [p for p in parts if p.casefold() not in SPLIT_NAMES and p.casefold() not in GENERIC_FOLDERS]
    return (named[-1] if named else ""), split


def _plain(folder, files, unit, warnings):
    places = {file: _place(folder, file) for file in files}
    labelled = len({label for label, _ in places.values() if label}) >= 2
    splits = any(split for _, split in places.values())
    if unit == "auto":
        unit = "file" if labelled or sum(f.suffix.lower() != ".log" for f in files) > 5 else "line"

    rows, empty = [], 0
    for file in files:
        content = _read(file).replace("\r\n", "\n").replace("\r", "\n")
        if unit == "line":
            found = [(number, line) for number, line in enumerate(content.split("\n"), start=1) if line.strip()]
        elif unit == "paragraph":
            blocks = [block.strip("\n") for block in content.split("\n\n")]
            found = list(enumerate((b for b in blocks if b.strip()), start=1))
        else:
            found = [(None, content.strip())] if content.strip() else []
        empty += not found
        label, split = places[file]
        for number, value in found:
            row = {"text": value}
            if labelled:
                row["label"] = label or None
            if splits:
                row["split"] = split or "train"
            row["source"] = file.relative_to(folder).as_posix()
            if number is not None:
                row[unit] = number
            rows.append(row)
        if len(rows) > MAX_DOCUMENTS:
            break
    if empty:
        warnings.append(f"{empty} empty file(s) were skipped")
    return pd.DataFrame(rows), unit


# ---------- tables ----------

def _json_rows(path):
    """Records from a JSON array, a JSON object holding one, or one object per line."""
    content = _read(path).strip()
    if not content:
        return []
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        data = []
        for number, line in enumerate(content.split("\n"), start=1):
            if line.strip():
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError:
                    raise ValueError(f"line {number} is not valid JSON") from None
    if isinstance(data, dict):
        inner = next((v for k in ("data", "records", "rows", "examples", "instances", "items")
                      if isinstance(v := data.get(k), list)), None)
        if inner is None:
            inner = next((v for v in data.values() if isinstance(v, list) and v and isinstance(v[0], dict)), None)
        data = inner if inner is not None else [data]
    if not isinstance(data, list):
        raise ValueError("this is not a list of records")
    rows = [row if isinstance(row, dict) else {"text": row} for row in data]
    # Lists and objects inside a record are kept as JSON text.
    return [{str(k): json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()}
            for row in rows]


def _records(folder, files, warnings):
    frames = []
    for file in files:
        name = file.relative_to(folder).as_posix()
        try:
            frame = load_csv(file) if file.suffix.lower() in CSV_EXTENSIONS else pd.DataFrame(_json_rows(file))
        except (ValueError, OSError) as error:  # one bad file should not stop the others
            warnings.append(f"{name}: {error}")
            continue
        if not frame.empty:
            frame.columns = [str(c) for c in frame.columns]
            frames.append((file, frame))
    if not frames:
        return pd.DataFrame()

    # With several files, keep only those that share columns with the first useful one.
    main = max(frames, key=lambda pair: len(pair[1]))[1]
    same = [(f, frame) for f, frame in frames if set(frame.columns) & set(main.columns)]
    others = [f.name for f, frame in frames if not set(frame.columns) & set(main.columns)]
    if others:
        warnings.append(f"Not read, different columns: {', '.join(others[:3])}")
    splits = [SPLIT_NAMES.get(f.stem.casefold(), "") for f, _ in same]
    out = []
    for (file, frame), split in zip(same, splits):
        if len(set(filter(None, splits))) > 1 and "split" not in frame.columns:
            frame = frame.assign(split=split or "train")  # train.csv and test.csv keep their roles
        if len(same) > 1:
            frame = frame.assign(source=file.relative_to(folder).as_posix())
        out.append(frame)
    return pd.concat(out, ignore_index=True, sort=False)


def _drop_debris(frame, warnings):
    """Leave out unnamed columns that are almost entirely empty (stray commas in a CSV)."""
    debris = [c for c in frame.columns if c.startswith("Unnamed:") and frame[c].isna().mean() >= 0.98]
    if debris:
        warnings.append(f"Left out nearly empty columns: {', '.join(debris)}")
    return frame.drop(columns=debris)


def _strings(series):
    return series[series.map(lambda v: isinstance(v, str) and bool(v.strip()))]


def guess_columns(frame):
    """(text column, label column or "") for a table of documents."""
    lengths = {}
    for column in frame.columns:
        values = _strings(frame[column].head(2000))
        if len(values):
            lengths[column] = values.str.len().mean()
    if not lengths:
        raise ValueError("No column holds text")
    by_name = {c.strip().casefold(): c for c in frame.columns}
    longest = max(lengths, key=lengths.get)
    named = [by_name[n] for n in TEXT_NAMES if by_name.get(n) in lengths]
    # A column with a telling name wins unless another holds far longer text.
    text = next((c for c in named if lengths[c] * 4 >= lengths[longest]), longest)

    limit = max(200, len(frame) // 20)

    def usable(column, most):
        return column != text and column not in ("split", "source") and 1 < frame[column].nunique() <= most

    label = next((by_name[n] for n in LABEL_NAMES if n in by_name and usable(by_name[n], limit)), "")
    if not label:
        few = [c for c in frame.columns if usable(c, 20) and frame[c].nunique() <= len(frame) / 2]
        label = few[0] if len(few) == 1 else ""
    return text, label


def _as_label(value):
    if pd.isna(value):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)  # 1.0 is the class "1"
    return str(value).strip() or None


def standardise(raw, text_column, label_column=""):
    """The chosen columns renamed to `text` and `label`, followed by everything else."""
    if text_column not in raw.columns:
        raise ValueError("Choose the column that holds the text")
    if label_column and label_column not in raw.columns:
        raise ValueError(f"No column named '{label_column}'")
    if label_column == text_column:
        raise ValueError("The text and the label must be different columns")

    out = pd.DataFrame(index=range(len(raw)))
    out["text"] = pd.Series([None if pd.isna(v) else str(v) for v in raw[text_column]], dtype=object)
    if label_column:
        out["label"] = pd.Series([_as_label(v) for v in raw[label_column]], dtype=object)
    if "split" in raw.columns and "split" not in (text_column, label_column):
        out["split"] = [SPLIT_NAMES.get(str(v).strip().casefold(), str(v)) for v in raw["split"]]
    for column in raw.columns:
        if column in (text_column, label_column, "split"):
            continue
        name = f"{column}_original" if column in RESERVED else column
        out[name] = raw[column].to_numpy()
    return out
