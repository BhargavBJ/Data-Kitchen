import io
import json
import os
import re
import secrets
import shutil
import tempfile
import zipfile
from collections import OrderedDict
from pathlib import Path

import pandas as pd
from flask import Flask, abort, jsonify, render_template, request, send_file
from bson.errors import BSONError
from pymongo.errors import BulkWriteError, OperationFailure, PyMongoError

from algortihms.common import pick
from algortihms.text import similar_groups
from data_store.ingest_raw import save_raw
from data_store.mongo_connection import MONGO_URI, has_oversized_row, open_client
from data_store.save_processed import save_processed
from engine import audio, audio_steps, export, images, text, text_steps
from engine.execute_algorithms import ALGORITHMS, GROUPS, PARAMS
from engine.get_dataset import LOADERS
from engine.kind_steps import KIND_STEPS
from engine.profile import missing_together, profile
from engine.tables import KINDS, MAX_TABLES, clean_tables, combine, load_tables, shared_columns, unpack
from ingestion import annotations, text_documents
from ingestion.kaggle_ingestion import fetch, list_files, parse_handle, verify_key
from ui import auth

PREVIEW_ROWS = 100
KEPT_RESULTS = int(os.getenv("DATA_KITCHEN_KEPT_RESULTS", "5"))
PER_USER_RESULTS = 3   # on a shared server, so one person cannot fill the memory
IMAGE_DOWNLOAD_LIMIT = AUDIO_DOWNLOAD_LIMIT = 1024 * 1024 * 1024
# Files that can come with a set of images: labels, boxes and class names.
SIDE_FILES = (".zip", ".json", ".jsonl", ".xml", ".yaml", ".yml", ".names", ".labels", ".tsv")
RESULTS = OrderedDict()  # id -> cooked dataset, in memory only

app = Flask(__name__)
UPLOAD_MB = 500
app.config["MAX_CONTENT_LENGTH"] = UPLOAD_MB * 1024 * 1024
app.config["MAX_FORM_PARTS"] = 40000
app.config["MAX_FORM_MEMORY_SIZE"] = 50 * 1024 * 1024  # a saved recipe can carry learned values
app.config["TRUSTED_HOSTS"] = ["localhost", "127.0.0.1"]


@app.before_request
def block_cross_site_posts():
    # Browsers will not let another website add this header, so it cannot drive the local API.
    if request.method == "POST" and request.headers.get("X-Data-Kitchen") != "1":
        abort(403)


auth.init_app(app)  # sign-in, only when hosted (DATA_KITCHEN_HOSTED=1); a no-op on your own computer


@app.errorhandler(ValueError)
@app.errorhandler(KeyError)
@app.errorhandler(TypeError)
@app.errorhandler(OSError)
def bad_input(error):
    return jsonify(error=str(error)), 400


@app.errorhandler(413)
def too_large(error):
    return jsonify(error=f"The upload is larger than {app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)} MB"), 413


def field(name):
    return request.form.get(name, "").strip()


def server_key():
    """Whether the Kaggle key in .env may be used. On a hosted server it never is: everyone brings their own."""
    return not auth.hosted()


def save_uploads(folder):
    """Write the uploaded files into `folder`, keeping any sub-folders they came from."""
    uploads = [u for u in request.files.getlist("file") if u.filename]
    for upload in uploads:
        parts = [p for p in upload.filename.replace("\\", "/").split("/") if p not in ("", ".")]
        if not parts or ".." in parts or ":" in parts[0]:
            raise ValueError("Invalid file name")
        path = Path(folder).joinpath(*parts)
        if path.suffix.lower() not in (*LOADERS, *SIDE_FILES):
            if len(parts) > 1:  # stray files inside a chosen folder
                continue
            raise ValueError(f"Unsupported file type: {parts[-1]}")
        path.parent.mkdir(parents=True, exist_ok=True)
        stem, number = path.stem, 2
        while path.exists():
            path, number = path.with_name(f"{stem}_{number}{path.suffix}"), number + 1
        upload.save(path)
    return [u.filename for u in uploads]


def gather(folder, limit=None):
    """Put the uploaded or Kaggle files in `folder`. Returns (title, came_from_upload)."""
    handle = field("kaggle")
    names = save_uploads(folder)
    if names:
        first = names[0].replace("\\", "/")
        if len(names) == 1:
            return Path(first).name, True
        return (first.split("/")[0] if "/" in first else f"{len(names)} files"), True
    if not handle:
        raise ValueError("Choose a file or enter a Kaggle dataset first")
    handle = parse_handle(handle)
    options = {"limit": limit} if limit else {}
    # No files named means the whole dataset.
    for file in json.loads(field("kaggle_files") or "[]")[:MAX_TABLES] or [""]:
        fetch(handle, file, folder, field("username"), field("key"), environment=server_key(), **options)
    return handle.split("/")[1], False


def load_request_tables(kind):
    """Returns (tables, problems, title, keep_raw). Kaggle originals are not kept."""
    with tempfile.TemporaryDirectory() as folder:
        title, uploaded = gather(folder)
        tables, problems = load_tables(folder, kind)
    return tables, problems, title, uploaded


def summarize(df):
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()) if df.shape[1] else 0,
    }


def table(df, limit=PREVIEW_ROWS):
    # to_json turns NaN into null and handles numpy and date types.
    head = df.head(limit)
    return {
        "columns": [str(column) for column in df.columns],
        "rows": json.loads(head.to_json(orient="values", date_format="iso", default_handler=str)),
    }


def owned(result):
    return result is not None and (not auth.hosted() or result.get("owner") == auth.email())


def stored_result(cooked=True, kind="tables"):
    result = RESULTS.get(field("id"))
    if not owned(result) or result["kind"] != kind or (cooked and result["cleaned"] is None):
        abort(app.make_response((jsonify(error="This session has expired. Load your dataset again."), 410)))
    return result


def remember(entry):
    result_id = secrets.token_urlsafe(12)
    entry["owner"] = auth.email()
    RESULTS[result_id] = entry
    while len(RESULTS) > KEPT_RESULTS:
        RESULTS.popitem(last=False)  # its temporary folder is deleted with it
    if auth.hosted():
        mine = [key for key, other in RESULTS.items() if other.get("owner") == entry["owner"]]
        for key in mine[:-PER_USER_RESULTS]:
            del RESULTS[key]
    return result_id


@app.get("/")
def index():
    groups = {}
    for name, (_, label, description) in ALGORITHMS.items():
        groups.setdefault(GROUPS[name], []).append(
            {"name": name, "label": label, "description": description, "params": PARAMS[name]})
    image_groups = {}
    for name, (_, group, label, description, params) in images.STEPS.items():
        image_groups.setdefault(group, []).append(
            {"name": name, "label": label, "description": description, "params": params})
    text_groups = {}
    for name, (_, label, description) in text_steps.ALGORITHMS.items():
        text_groups.setdefault(text_steps.GROUPS[name], []).append(
            {"name": name, "label": label, "description": description, "params": text_steps.PARAMS[name]})
    audio_groups = {}
    for name, (_, group, label, description, params) in audio_steps.STEPS.items():
        audio_groups.setdefault(group, []).append(
            {"name": name, "label": label, "description": description, "params": params})
    accept = {kind: ",".join((*extensions, ".zip")) for kind, extensions in KINDS.items()}
    accept["text"] = ",".join((*text_documents.DOCUMENT_EXTENSIONS, ".zip"))
    accept["images"] += ",.csv,.tsv,.json,.xml,.txt,.yaml,.yml"
    accept["audio"] += ",.csv,.tsv,.json"
    return render_template("index.html", groups=groups, image_groups=image_groups, text_groups=text_groups,
                           audio_groups=audio_groups, accept=accept, count=len(ALGORITHMS),
                           image_count=len(images.STEPS), text_count=len(text_steps.ALGORITHMS),
                           audio_count=len(audio_steps.STEPS),
                           kind_steps=KIND_STEPS, **auth.page_context())


@app.post("/api/kaggle/files")
def kaggle_files():
    handle = parse_handle(field("kaggle"))
    return jsonify(handle=handle, files=list_files(handle, field("username"), field("key"), server_key()))


@app.post("/api/kaggle/verify")
def kaggle_verify():
    verify_key(field("username"), field("key"), server_key())
    return jsonify(ok=True)


@app.post("/api/inspect")
def inspect():
    """Step 1: load the dataset once and describe it."""
    kind = field("kind") or "tables"
    if kind not in KINDS:
        raise ValueError("Unknown kind of data")
    if kind == "images":
        return inspect_images()
    if kind == "text":
        return inspect_text()
    if kind == "audio":
        return inspect_audio()
    tables, problems, title, keep_raw = load_request_tables(kind)

    # One recommendation for all files: every step any file needs, with all their columns.
    suggested = {}
    for _, df in tables:
        for step, params in profile(df)[1].items():
            merged = suggested.setdefault(step, {})
            if "columns" in params:
                columns = [c for c in merged.get("columns", "").split(", ") if c]
                columns += [c for c in params["columns"].split(", ") if c not in columns]
                merged["columns"] = ", ".join(columns)

    if kind in KIND_STEPS:  # recommend only what is offered for this kind of data
        suggested = {step: params for step, params in suggested.items() if step in KIND_STEPS[kind]}

    result_id = remember({"kind": "tables", "tables": tables, "cleaned": None, "name": title, "keep_raw": keep_raw})
    shared = shared_columns(tables)
    return jsonify(
        id=result_id,
        kind="tables",
        name=title,
        keeps_raw=keep_raw,
        problems=problems,
        shared_columns=shared,
        same_columns=all(df.shape[1] == len(shared) for _, df in tables),
        suggested=[[step, suggested[step]] for step in ALGORITHMS if step in suggested],
        tables=[{"name": name, "column_names": [str(c) for c in df.columns], "missing_together": missing_together(df),
                 **summarize(df)} for name, df in tables],
    )


@app.post("/api/reference")
def add_reference():
    """Another file to look things up in. It is not cleaned or saved."""
    result = stored_result(cooked=False)
    with tempfile.TemporaryDirectory() as folder:
        if not save_uploads(folder):
            raise ValueError("Choose a CSV or Excel file")
        found, _ = load_tables(folder, "tables")
    result.setdefault("references", {}).update(found)
    return jsonify(references=[{"name": name, "column_names": [str(c) for c in df.columns]}
                               for name, df in result["references"].items()])


@app.post("/api/spellings")
def spellings():
    """Groups of near-identical values in a column, for the user to check before merging."""
    result = stored_result(cooked=False)
    wanted = field("column")
    if not wanted:
        raise ValueError("Choose a column")
    values = []
    for _, df in result["tables"]:
        try:
            values.append(df[pick(df, [wanted])[0]])
        except ValueError:
            continue
    if not values:
        raise ValueError(f"No file has a column named '{wanted}'")
    merged = pd.concat(values, ignore_index=True)
    return jsonify(groups=similar_groups(merged, float(field("similarity") or 85))[:200])


def inspect_text():
    with tempfile.TemporaryDirectory() as folder:
        title, uploaded = gather(folder)
        unpack(folder)
        loaded = text_documents.load(folder, field("unit") or "auto")
    frame = loaded.pop("frame")
    entry = {"kind": "text", **loaded, "tables": [(text.NAME, frame)], "cleaned": None, "name": title, "keep_raw": uploaded}
    result_id = remember(entry)
    return jsonify(id=result_id, kind="text", name=title, keeps_raw=uploaded, **describe_text(entry))


def short(df, limit=PREVIEW_ROWS):
    """A preview with long documents cut off."""
    head = df.head(limit).copy()
    for column in head.columns:
        head[column] = head[column].map(lambda v: f"{v[:600]}…" if isinstance(v, str) and len(v) > 600 else v)
    return table(head, limit)


def describe_text(entry):
    """What the page shows about a loaded text dataset."""
    frame = entry["tables"][0][1]
    return {
        "problems": entry["warnings"],
        "summary": text.summarize(frame),
        "suggested": [[step, {}] for step in text.suggest(frame)],
        "structured": entry["structured"],
        "unit": entry["unit"],
        "columns": [str(c) for c in entry["raw"].columns],
        "text_column": entry["text_column"],
        "label_column": entry["label_column"],
        "sample": short(frame[[c for c in ("text", "label") if c in frame.columns]], 5),
    }


@app.post("/api/text/columns")
def text_columns():
    """Read the text and the labels from other columns of the same files."""
    result = stored_result(cooked=False, kind="text")
    text_column, label_column = request.form.get("text_column", ""), request.form.get("label_column", "")
    frame = text_documents.standardise(result["raw"], text_column, label_column)
    result.update(tables=[(text.NAME, frame)], text_column=text_column, label_column=label_column, cleaned=None)
    return jsonify(describe_text(result))


@app.post("/api/text/process")
def process_text():
    result = stored_result(cooked=False, kind="text")
    raw = result["tables"][0][1]
    steps = json.loads(field("steps") or "[]")
    cleaned, removed, report = text.clean(raw, steps)
    result["cleaned"] = [(text.NAME, cleaned)]
    result["removed"] = removed
    result["recipe"] = export.recipe(steps, [(text.NAME, report)], "text")
    return jsonify(
        before=text.summarize(raw),
        after=text.summarize(cleaned),
        raw=short(raw),
        cleaned=short(cleaned),
        removed=short(removed),
        removed_count=len(removed),
        report=[{k: v for k, v in entry.items() if k != "learned"} for entry in report],
        splits={str(k): int(v) for k, v in cleaned["split"].value_counts().items()} if "split" in cleaned.columns else {},
    )


def inspect_images():
    session = tempfile.TemporaryDirectory(prefix="data-kitchen-")
    try:
        source = Path(session.name) / "source"
        source.mkdir()
        title, uploaded = gather(source, limit=IMAGE_DOWNLOAD_LIMIT)
        unpack(source)
        items, unreadable, warnings = images.scan(source)
        found = images.label_tables(source, items)
    except BaseException:
        session.cleanup()
        raise
    entry = {"kind": "images", "session": session, "items": items, "unreadable": unreadable,
             "label_tables": {name: table for name, (table, _) in found.items()},
             "guesses": {name: guess for name, (_, guess) in found.items()},
             "labels_from": "", "warnings": warnings, "cleaned": None, "name": title, "keep_raw": uploaded}

    if not any(i.boxes or i.mask for i in items):
        entry["items"], entry["labels_from"] = labels_from_files(items, found)

    result_id = remember(entry)
    return jsonify(id=result_id, kind="images", name=title, keeps_raw=uploaded, **describe_images(entry))


def labels_from_files(items, found):
    """When folders do not tell the classes apart, take them from the label file that names most files.

    Returns (items, name of the file used or "").
    """
    attempts = []
    for name, (table, (file_column, label_columns)) in found.items():
        try:
            labelled, count = annotations.apply_labels(items, table, file_column, label_columns)
        except ValueError:
            continue
        # The folders of the files it names: one at most means they are not classes.
        if len({before.label for before, after in zip(items, labelled) if after.label}) < 2:
            attempts.append((count, name, labelled))
    if not attempts:
        return items, ""
    count, name, labelled = max(attempts, key=lambda attempt: attempt[0])
    return labelled, name


def describe_images(entry):
    """What the page shows about a loaded image dataset."""
    items = entry["items"]
    notes = list(entry["warnings"])
    if entry["unreadable"]:
        notes.append(f"{len(entry['unreadable'])} corrupt files will be left out")
    if entry["labels_from"]:
        notes.append(f"Labels were taken from {entry['labels_from']}")
    unlabelled = sum(not (i.label or i.boxes) for i in items)
    if 0 < unlabelled < len(items):
        notes.append(f"{unlabelled} images have no label (the Remove unlabelled step drops them)")
    suggested = images.RECOMMENDED
    if any(item.split for item in items):  # do not mix a dataset's own test set into training
        suggested = [step for step in suggested if step != "split"]
        notes.append("This dataset has its own train/test split; it is kept unless you add the split step")
    tables = [{"name": name, "columns": [str(c) for c in table.columns],
               "file_column": entry["guesses"].get(name, ("", []))[0],
               "label_columns": entry["guesses"].get(name, ("", []))[1]}
              for name, table in entry["label_tables"].items()]
    return {"problems": notes, "summary": images.summarize(items), "suggested": [[step, {}] for step in suggested],
            "label_tables": tables, "labels_from": entry["labels_from"]}


def originals_of(result):
    if result["items"] is None:
        abort(app.make_response((jsonify(error="The Kaggle originals were deleted. Load the dataset again."), 410)))
    return result["items"]


def relabel(kind, describe):
    """Take classes from a table: one found in the dataset, or one uploaded now."""
    result = stored_result(cooked=False, kind=kind)
    items = originals_of(result)
    with tempfile.TemporaryDirectory() as folder:
        if save_uploads(folder):
            file = next((f for f in Path(folder).rglob("*") if f.is_file()), None)
            table = annotations.read_table(file) if file else None
            if table is None or table.empty:
                raise ValueError("Choose a CSV or JSON file that lists files and their labels")
            guess = annotations.guess_columns(table, items)
            if not guess:
                raise ValueError(f"That file does not name any of these {'clips' if kind == 'audio' else 'images'}")
            result["label_tables"][file.name], result["guesses"][file.name] = table, guess
            name, (file_column, label_columns) = file.name, guess
        else:
            name = field("table")
            table = result["label_tables"].get(name)
            if table is None:
                raise ValueError("Choose a label file")
            file_column, label_columns = field("file_column"), json.loads(field("label_columns") or "[]")
    labelled, count = annotations.apply_labels(items, table, file_column, label_columns, field("separator") or "auto")
    result.update(items=labelled, labels_from=name, cleaned=None)
    result["guesses"][name] = (file_column, label_columns)
    return jsonify(labelled=count, **describe(result))


@app.post("/api/images/labels")
def image_labels():
    return relabel("images", describe_images)


@app.post("/api/audio/labels")
def audio_labels():
    return relabel("audio", describe_audio)


def inspect_audio():
    session = tempfile.TemporaryDirectory(prefix="data-kitchen-")
    try:
        source = Path(session.name) / "source"
        source.mkdir()
        title, uploaded = gather(source, limit=AUDIO_DOWNLOAD_LIMIT)
        unpack(source)
        clips, unreadable, warnings = audio.scan(source)
        found = audio.label_tables(source, clips)
    except BaseException:
        session.cleanup()
        raise
    entry = {"kind": "audio", "session": session, "items": clips, "unreadable": unreadable,
             "label_tables": {name: table for name, (table, _) in found.items()},
             "guesses": {name: guess for name, (_, guess) in found.items()},
             "labels_from": "", "warnings": warnings, "cleaned": None, "name": title, "keep_raw": uploaded}
    entry["items"], entry["labels_from"] = labels_from_files(clips, found)
    result_id = remember(entry)
    return jsonify(id=result_id, kind="audio", name=title, keeps_raw=uploaded, **describe_audio(entry))


def describe_audio(entry):
    """What the page shows about a loaded audio dataset."""
    clips = entry["items"]
    notes = list(entry["warnings"])
    if entry["unreadable"]:
        notes.append(f"{len(entry['unreadable'])} files cannot be read and will be left out")
    if entry["labels_from"]:
        notes.append(f"Labels were taken from {entry['labels_from']}")
    unlabelled = sum(not c.label for c in clips)
    if 0 < unlabelled < len(clips):
        notes.append(f"{unlabelled} clips have no label (the Remove unlabelled step drops them)")
    suggested = audio.suggestions(clips)
    if any(c.split for c in clips):
        notes.append("This dataset has its own train/test split; it is kept unless you add the split step")
    tables = [{"name": name, "columns": [str(c) for c in table.columns],
               "file_column": entry["guesses"].get(name, ("", []))[0],
               "label_columns": entry["guesses"].get(name, ("", []))[1]}
              for name, table in entry["label_tables"].items()]
    return {"problems": notes, "summary": audio.summarize(clips), "suggested": suggested,
            "label_tables": tables, "labels_from": entry["labels_from"]}


@app.post("/api/audio/process")
def process_audio():
    result = stored_result(cooked=False, kind="audio")
    originals = originals_of(result)
    steps = json.loads(field("steps") or "[]")
    options = {}
    clips, removed, report = audio.clean(originals, steps, options)
    removed = result["unreadable"] + removed

    folder = Path(result["session"].name)
    table = audio.export(clips, removed, folder / "cleaned.zip", options)
    result["cleaned"] = [("audio", table)]
    result["recipe"] = json.dumps({"data_kitchen_recipe": 1, "kind": "audio",
                                   "steps": [{"name": s[0], "params": s[1]} for s in steps]}, indent=2)
    with zipfile.ZipFile(folder / "cleaned.zip") as archive:
        names = archive.namelist()
    body = {
        "before": audio.summarize(originals),
        "after": audio.summarize(clips),
        "report": report,
        "removed_count": len(removed),
        "originals": audio.previews([(c, c.label) for c in originals]),
        "cleaned": audio.previews([(c, f"{c.label} {c.split}".strip()) for c in clips]),
        "removed": audio.previews([(c, reason) for c, reason in removed]),
        "arrays": [n for n in names if n.startswith("dataset") and n.endswith((".npz", ".h5"))],
        "format": "FLAC" if options.get("format") == "flac" else "WAV",
    }
    if not result["keep_raw"]:  # Kaggle originals are deleted once cleaned
        shutil.rmtree(folder / "source", ignore_errors=True)
        result["items"] = None
    return jsonify(body)


@app.post("/api/images/process")
def process_images():
    result = stored_result(cooked=False, kind="images")
    originals = originals_of(result)
    steps = json.loads(field("steps") or "[]")
    options = {}
    items, removed, report = images.clean(originals, steps, options)
    removed = result["unreadable"] + removed

    folder = Path(result["session"].name)
    table = images.export(items, removed, folder / "cleaned.zip", options)
    result["cleaned"] = [("images", table)]
    result["recipe"] = json.dumps({"data_kitchen_recipe": 1, "kind": "images",
                                   "steps": [{"name": s[0], "params": s[1]} for s in steps]}, indent=2)
    with zipfile.ZipFile(folder / "cleaned.zip") as archive:
        names = archive.namelist()
    body = {
        "before": images.summarize(originals),
        "after": images.summarize(items),
        "report": report,
        "removed_count": len(removed),
        "originals": images.thumbnails([(i, i.label) for i in originals]),
        "cleaned": images.thumbnails([(i, f"{i.label} {i.split}".strip()) for i in items]),
        "removed": images.thumbnails(removed),
        "arrays": [n for n in names if n.startswith("dataset") and n.endswith((".npz", ".h5"))],
        "detection": "data.yaml" in names,
        "masks": any(n.startswith("masks/") for n in names),
    }
    if not result["keep_raw"]:  # Kaggle originals are deleted once cleaned
        shutil.rmtree(folder / "source", ignore_errors=True)
        result["items"] = None
    return jsonify(body)


@app.post("/api/process")
def process():
    """Step 2: combine the files as asked, then run the recipe on each table."""
    result = stored_result(cooked=False)
    wanted = json.loads(field("use") or "[]")
    chosen = [(name, df) for name, df in result["tables"] if not wanted or name in wanted]
    if not chosen:
        raise ValueError("Choose at least one file to clean")
    sources = combine(chosen, field("mode") or "separate", field("key"), field("how") or "left",
                      json.loads(field("join_files") or "[]"))
    steps = json.loads(field("steps") or "[]")
    # A file left out of the cleaning can still be looked things up in.
    references = {name: df for name, df in result["tables"] if name not in [n for n, _ in chosen]}
    cleaned = clean_tables(sources, steps, {**references, **result.get("references", {})})
    result["cleaned"] = [(name, frame) for name, frame, _ in cleaned]
    result["sources"] = sources
    result["recipe"] = export.recipe(steps, [(name, report) for name, _, report in cleaned])

    limit = PREVIEW_ROWS if len(sources) <= 5 else 25
    return jsonify(tables=[
        {
            "name": name,
            "before": summarize(raw),
            "after": summarize(frame),
            "raw": table(raw, limit),
            "cleaned": table(frame, limit),
            "report": [{k: v for k, v in entry.items() if k != "learned"} for entry in report],
            "splits": {str(k): int(v) for k, v in frame["split"].value_counts().items()} if "split" in frame.columns else {},
            "profile": profile(raw)[0],
        }
        for (name, raw), (_, frame, report) in zip(sources, cleaned)
    ])


def kind_of_result():
    result = RESULTS.get(field("id"))
    return result["kind"] if owned(result) else "tables"


@app.post("/api/recipe")
def download_recipe():
    kind = kind_of_result()
    content = io.BytesIO(stored_result(kind=kind)["recipe"].encode("utf-8"))
    return send_file(content, mimetype="application/json", as_attachment=True, download_name="recipe.json")


@app.post("/api/download")
def download():
    if kind_of_result() in ("images", "audio"):
        kind = kind_of_result()
        result = stored_result(kind=kind)
        return send_file(Path(result["session"].name) / "cleaned.zip", mimetype="application/zip",
                         as_attachment=True, download_name=f"cleaned-{kind}.zip")
    result = stored_result(kind=kind_of_result())
    frames, by_split = result["cleaned"], field("by_split") == "yes"
    if field("what") == "removed" and "removed" in result:
        frames, by_split = [("removed", result["removed"])], False
    content, filename, kind = export.bundle(frames, field("format") or "csv", by_split)
    if field("what") == "removed":
        filename = filename.replace("-cleaned", "")
    return send_file(io.BytesIO(content), mimetype=kind, as_attachment=True, download_name=filename)


def mongo_targets():
    if auth.hosted() and not auth.is_admin():
        # Everyone else saves to their own Atlas database. Only a cloud link: a plain host and port would
        # let this server be pointed at machines on its own network.
        link = field("cloud_uri")
        if field("local_uri"):
            raise ValueError("A local link only works on your own computer. Paste your mongodb+srv:// cloud link instead.")
        if not link:
            raise ValueError("Enter your own MongoDB cloud link (mongodb+srv://...). This server has no database of its own for you.")
        if not link.lower().startswith("mongodb+srv://"):
            raise ValueError("Only mongodb+srv:// cloud links are accepted here")
        return [("Cloud", link)]
    targets = [(label, field(name)) for label, name in (("Local", "local_uri"), ("Cloud", "cloud_uri")) if field(name)]
    return targets or [("Default (.env)", MONGO_URI)]


def on_each_target(action):
    """Run `action(client)` against every chosen server, reporting each one separately.

    Connection links can contain passwords, so they are never logged or echoed back.
    """
    results = []
    for label, uri in mongo_targets():
        client = None
        try:
            client = open_client(uri)
            client.admin.command("ping")
            results.append({"target": label, "ok": True, **action(client)})
        except BulkWriteError:  # must come before OperationFailure, which it is a kind of
            results.append({"target": label, "ok": False, "error": "connected, but the server refused some documents"})
        except BSONError:
            results.append({"target": label, "ok": False, "error": "connected, but some values cannot be stored in MongoDB"})
        except OperationFailure:
            results.append({"target": label, "ok": False, "error": "rejected: check the username, password and permissions"})
        except (PyMongoError, ValueError) as error:
            app.logger.warning("MongoDB %s: %s", label, type(error).__name__)
            results.append({"target": label, "ok": False, "error": "could not connect: check the link and that the server is running and allows your IP"})
        finally:
            if client is not None:
                client.close()
    return jsonify(results=results)


@app.post("/api/mongo/test")
def mongo_test():
    return on_each_target(lambda client: {})


@app.post("/api/save")
def save():
    # For images and audio the table of labels and measurements is stored, not the files.
    pictures = kind_of_result() in ("images", "audio")
    result = stored_result(kind=kind_of_result())
    collection = field("collection") or None
    if collection and (collection.startswith("system.") or any(c in collection for c in "$\0")):
        raise ValueError("That collection name is not allowed")

    frames = result["cleaned"]
    # Raw data is the files as loaded, before any stacking or joining.
    raw = result["tables"] if result["keep_raw"] and not pictures else []

    # Checked before writing anything, so a save is never left half done for this.
    if any(has_oversized_row(df) for _, df in [*raw, *frames]):
        raise ValueError("Nothing was saved: a row is over MongoDB's 16 MB limit. For text, load it with one document "
                         "per line or paragraph, or download the result instead.")

    def target(base, name, many):
        if not many:
            return base
        stem = re.sub(r"[^\w-]+", "_", Path(name).with_suffix("").as_posix())
        return f"{base or 'datasets'}_{stem}"[:120]

    def store(client):
        # Several files go to one collection each, so their rows never mix.
        return {
            "raw": sum(save_raw(df, client, target(collection, name, len(raw) > 1)) for name, df in raw),
            "cleaned": sum(save_processed(df, client, target(collection, name, len(frames) > 1)) for name, df in frames),
            "collections": len(frames),
        }

    return on_each_target(store)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
