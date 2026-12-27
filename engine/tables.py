"""Datasets made of several tables: load them, combine them, clean each one."""
import tempfile
from pathlib import Path

import pandas as pd

from algortihms.common import as_list
from engine.execute_algorithms import run_steps
from engine.get_dataset import LOADERS, get_dataset
from ingestion.archive import unzip
from ingestion.audio_ingestion import AUDIO_EXTENSIONS, load_audio
from ingestion.csv_ingestion import CSV_EXTENSIONS
from ingestion.image_ingestion import IMAGE_EXTENSIONS, load_images
from ingestion.text_ingestion import TEXT_EXTENSIONS
from ingestion.video_ingestion import VIDEO_EXTENSIONS, load_video
from ingestion.xcel_ingestion import EXCEL_EXTENSIONS, load_sheets

MAX_TABLES = 50
TABLE_EXTENSIONS = CSV_EXTENSIONS + EXCEL_EXTENSIONS
# What each kind of data chosen in the UI may be loaded from.
KINDS = {
    "tables": TABLE_EXTENSIONS,
    "text": TEXT_EXTENSIONS,
    "images": IMAGE_EXTENSIONS,
    "audio": AUDIO_EXTENSIONS,
    "video": VIDEO_EXTENSIONS,
}
MEDIA = ((IMAGE_EXTENSIONS, load_images, "images"), (AUDIO_EXTENSIONS, load_audio, "audio"),
         (VIDEO_EXTENSIONS, load_video, "video"))


def load_tables(folder, kind=None):
    """Every table under `folder`, as ([(name, frame)], [problems]).

    CSV and Excel files become one table each; if there are none, media files are
    described together in one table per kind, and text files get one table each.
    """
    folder = Path(folder)
    unpack(folder)
    allowed = KINDS[kind] if kind else tuple(LOADERS)
    files = sorted(f for f in folder.rglob("*")
                   if f.is_file() and f.suffix.lower() in allowed and "__MACOSX" not in f.parts)
    chosen = [f for f in files if f.suffix.lower() in TABLE_EXTENSIONS]

    tables, problems = [], []
    if not chosen:
        for extensions, loader, name in MEDIA:
            if any(f.suffix.lower() in extensions for f in files):
                tables.append((name, loader(folder)))
        media = tuple(e for extensions, _, _ in MEDIA for e in extensions)
        chosen = [f for f in files if f.suffix.lower() not in media]

    if len(chosen) > MAX_TABLES:
        problems.append(f"Only the first {MAX_TABLES} of {len(chosen)} files were loaded")
    for file in chosen[:MAX_TABLES]:
        name = file.relative_to(folder).as_posix()
        try:
            if file.suffix.lower() in EXCEL_EXTENSIONS:
                sheets = load_sheets(file)
                if len(sheets) > 1:  # each sheet is its own table
                    stem = Path(name).with_suffix("").as_posix()
                    tables.extend((f"{stem} - {sheet}{file.suffix}", frame) for sheet, frame in sheets)
                    continue
            tables.append((name, get_dataset(file)))
        except (ValueError, OSError) as error:  # one bad file should not stop the others
            problems.append(f"{name}: {error}")
    if not tables:
        raise ValueError("; ".join(problems) or f"There are no {kind or 'supported'} files here")
    return tables, problems


def unpack(folder):
    """Extract any zip files in place."""
    for archive in list(Path(folder).rglob("*.zip")):
        unzip(archive, archive.with_suffix(""))
        archive.unlink()


def shared_columns(tables):
    """Column names every table has, in the first table's order."""
    others = [{str(c) for c in df.columns} for _, df in tables[1:]]
    return [str(c) for c in tables[0][1].columns if all(str(c) in names for names in others)]


def combine(tables, mode="separate", key="", how="left", names=()):
    """`names` picks the files to join, the first one leading; empty means all."""
    if mode == "separate" or len(tables) < 2:
        return tables
    if mode == "stack":
        label = "source_file"
        while any(label in df.columns for _, df in tables):
            label = "_" + label
        frames = [df.assign(**{label: name}) for name, df in tables]
        return [("stacked.csv", pd.concat(frames, ignore_index=True, sort=False))]
    if mode != "join":
        raise ValueError("Unknown way of combining files")
    if how not in ("left", "inner", "outer"):
        raise ValueError("The join must be left, inner or outer")
    if names:
        found = dict(tables)
        tables = [(name, found[name]) for name in names if name in found]
    if len(tables) < 2:
        raise ValueError("Choose at least two files to join")
    if key not in shared_columns(tables):
        raise ValueError("Choose a column that all the chosen files have")

    name, joined = tables[0]
    for other_name, other in tables[1:]:
        # Matching repeated keys on both sides multiplies rows without limit.
        repeats = joined[key].value_counts().mul(other[key].value_counts()).dropna()
        if repeats.sum() > 5_000_000:
            raise ValueError(f"Joining on '{key}' would create millions of rows; choose a more unique column")
        try:
            joined = joined.merge(other, on=key, how=how, suffixes=("", f"_{Path(other_name).stem}"))
        except ValueError as error:
            raise ValueError(f"'{key}' holds different kinds of values in {other_name}: {error}") from None
    return [("joined.csv", joined)]


def clean_tables(tables, steps, references=None, **options):
    """Run the same recipe on each table: [(name, cleaned, report)].

    With several tables, a step naming columns applies to whichever of them a table
    has at that point in the recipe, and is skipped for a table with none of them.
    A name found in no table is an error. A step may carry what it learned before,
    as a dict of table name -> state.
    """
    found = {} if len(tables) > 1 else None
    results = []
    for name, df in tables:
        usable = []
        for step in steps:
            step_name, params, saved = (step, {}, None) if isinstance(step, str) else (step[0], step[1], step[2] if len(step) > 2 else None)
            # Use what was learned from the file of the same name, else from the first one.
            state = (saved.get(name) or next(iter(saved.values()), None)) if saved else None
            usable.append((step_name, params, state))
        # Other loaded files and reference files can be looked things up in.
        others = {other: frame for other, frame in tables if other != name}
        try:
            cleaned, report = run_steps(df, usable, {**others, **(references or {})}, found, **options)
        except ValueError as error:
            raise ValueError(f"{name}: {error}" if len(tables) > 1 else str(error)) from error
        results.append((name, cleaned, report))
    for at, present in (found or {}).items():
        for column in as_list(steps[at][1]["columns"]):
            if column not in present:
                raise ValueError(f"No file has a column named '{column}'")
    return results
