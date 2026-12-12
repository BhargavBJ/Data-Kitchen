import io
import json
import re
import secrets
import shutil
import tempfile
import zipfile
from collections import OrderedDict
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file
from pymongo.errors import OperationFailure, PyMongoError

from data_store.ingest_raw import save_raw
from data_store.mongo_connection import MONGO_URI, open_client
from data_store.save_processed import save_processed
from engine import images
from engine.execute_algorithms import ALGORITHMS, GROUPS, PARAMS
from engine.get_dataset import LOADERS
from engine.profile import profile
from engine.tables import KINDS, MAX_TABLES, clean_tables, combine, load_tables, shared_columns, unpack
from ingestion.kaggle_ingestion import fetch, list_files, parse_handle, verify_key

PREVIEW_ROWS = 100
KEPT_RESULTS = 5
IMAGE_DOWNLOAD_LIMIT = 1024 * 1024 * 1024
RESULTS = OrderedDict()  # id -> cooked dataset, in memory only

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024
app.config["MAX_FORM_PARTS"] = 40000
app.config["TRUSTED_HOSTS"] = ["localhost", "127.0.0.1"]


@app.before_request
def block_cross_site_posts():
    # Browsers will not let another website add this header, so it cannot drive the local API.
    if request.method == "POST" and request.headers.get("X-Data-Kitchen") != "1":
        abort(403)


@app.errorhandler(ValueError)
@app.errorhandler(KeyError)
@app.errorhandler(TypeError)
@app.errorhandler(OSError)
def bad_input(error):
    return jsonify(error=str(error)), 400


@app.errorhandler(413)
def too_large(error):
    return jsonify(error="The upload is larger than 500 MB"), 413


def field(name):
    return request.form.get(name, "").strip()


def save_uploads(folder):
    """Write the uploaded files into `folder`, keeping any sub-folders they came from."""
    uploads = [u for u in request.files.getlist("file") if u.filename]
    for upload in uploads:
        parts = [p for p in upload.filename.replace("\\", "/").split("/") if p not in ("", ".")]
        if not parts or ".." in parts or ":" in parts[0]:
            raise ValueError("Invalid file name")
        path = Path(folder).joinpath(*parts)
        if path.suffix.lower() not in (*LOADERS, ".zip", ".json", ".xml"):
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
        fetch(handle, file, folder, field("username"), field("key"), **options)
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


def stored_result(cooked=True, kind="tables"):
    result = RESULTS.get(field("id"))
    if result is None or result["kind"] != kind or (cooked and result["cleaned"] is None):
        abort(app.make_response((jsonify(error="This session has expired. Load your dataset again."), 410)))
    return result


def remember(entry):
    result_id = secrets.token_urlsafe(12)
    RESULTS[result_id] = entry
    while len(RESULTS) > KEPT_RESULTS:
        RESULTS.popitem(last=False)  # its temporary folder is deleted with it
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
    accept = {kind: ",".join((*extensions, ".zip")) for kind, extensions in KINDS.items()}
    return render_template("index.html", groups=groups, image_groups=image_groups, accept=accept,
                           count=len(ALGORITHMS), image_count=len(images.STEPS))


@app.post("/api/kaggle/files")
def kaggle_files():
    handle = parse_handle(field("kaggle"))
    return jsonify(handle=handle, files=list_files(handle, field("username"), field("key")))


@app.post("/api/kaggle/verify")
def kaggle_verify():
    verify_key(field("username"), field("key"))
    return jsonify(ok=True)


@app.post("/api/inspect")
def inspect():
    """Step 1: load the dataset once and describe it."""
    kind = field("kind") or "tables"
    if kind not in KINDS:
        raise ValueError("Unknown kind of data")
    if kind == "images":
        return inspect_images()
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
        tables=[{"name": name, "column_names": [str(c) for c in df.columns], **summarize(df)} for name, df in tables],
    )


def inspect_images():
    session = tempfile.TemporaryDirectory(prefix="data-kitchen-")
    try:
        source = Path(session.name) / "source"
        source.mkdir()
        title, uploaded = gather(source, limit=IMAGE_DOWNLOAD_LIMIT)
        unpack(source)
        items, unreadable, warnings = images.scan(source)
    except BaseException:
        session.cleanup()
        raise
    suggested = images.RECOMMENDED
    if any(item.split for item in items):  # do not mix a dataset's own test set into training
        suggested = [step for step in suggested if step != "split"]
        warnings.append("This dataset has its own train/test folders; they are kept unless you add the split step")
    result_id = remember({"kind": "images", "session": session, "items": items, "unreadable": unreadable,
                          "cleaned": None, "name": title, "keep_raw": uploaded})
    return jsonify(
        id=result_id,
        kind="images",
        name=title,
        keeps_raw=uploaded,
        problems=warnings + ([f"{len(unreadable)} corrupt files will be left out"] if unreadable else []),
        summary=images.summarize(items),
        suggested=[[step, {}] for step in suggested],
    )


@app.post("/api/images/process")
def process_images():
    result = stored_result(cooked=False, kind="images")
    if result["items"] is None:
        abort(app.make_response((jsonify(error="The Kaggle originals were deleted. Load the dataset again."), 410)))
    originals = result["items"]
    items, removed, report = images.clean(originals, json.loads(field("steps") or "[]"))
    removed = result["unreadable"] + removed

    folder = Path(result["session"].name)
    table = images.export(items, removed, folder / "cleaned.zip")
    result["cleaned"] = [("images", table)]
    body = {
        "before": images.summarize(originals),
        "after": images.summarize(items),
        "report": report,
        "removed_count": len(removed),
        "originals": images.thumbnails([(i, i.label) for i in originals]),
        "cleaned": images.thumbnails([(i, f"{i.label} {i.split}".strip()) for i in items]),
        "removed": images.thumbnails(removed),
        "arrays": zipfile.ZipFile(folder / "cleaned.zip").namelist().count("dataset.npz") == 1,
    }
    if not result["keep_raw"]:  # Kaggle originals are deleted once cleaned
        shutil.rmtree(folder / "source", ignore_errors=True)
        result["items"] = None
    return jsonify(body)


@app.post("/api/process")
def process():
    """Step 2: combine the files as asked, then run the recipe on each table."""
    result = stored_result(cooked=False)
    sources = combine(result["tables"], field("mode") or "separate", field("key"), field("how") or "left",
                      json.loads(field("join_files") or "[]"))
    steps = json.loads(field("steps") or "[]")
    cleaned = clean_tables(sources, steps)
    result["cleaned"] = [(name, frame) for name, frame, _ in cleaned]
    result["sources"] = sources

    limit = PREVIEW_ROWS if len(sources) <= 5 else 25
    return jsonify(tables=[
        {
            "name": name,
            "before": summarize(raw),
            "after": summarize(frame),
            "raw": table(raw, limit),
            "cleaned": table(frame, limit),
            "report": report,
            "profile": profile(raw)[0],
        }
        for (name, raw), (_, frame, report) in zip(sources, cleaned)
    ])


def csv_name(name):
    return f"{Path(name).with_suffix('').as_posix().replace('/', '_')}-cleaned.csv"


@app.post("/api/download")
def download():
    if RESULTS.get(field("id"), {}).get("kind") == "images":
        result = stored_result(kind="images")
        return send_file(Path(result["session"].name) / "cleaned.zip", mimetype="application/zip",
                         as_attachment=True, download_name="cleaned-images.zip")
    frames = stored_result()["cleaned"]
    content = io.BytesIO()
    if len(frames) == 1:
        content.write(frames[0][1].to_csv(index=False).encode("utf-8"))
        filename, kind = csv_name(frames[0][0]), "text/csv"
    else:
        with zipfile.ZipFile(content, "w", zipfile.ZIP_DEFLATED) as archive:
            used = set()
            for index, (name, frame) in enumerate(frames):
                entry = csv_name(name)
                if entry in used:
                    entry = f"{index}_{entry}"
                used.add(entry)
                archive.writestr(entry, frame.to_csv(index=False))
        filename, kind = "cleaned.zip", "application/zip"
    content.seek(0)
    return send_file(content, mimetype=kind, as_attachment=True, download_name=filename)


def mongo_targets():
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
    # For images the table of labels and measurements is stored, not the pictures.
    pictures = RESULTS.get(field("id"), {}).get("kind") == "images"
    result = stored_result(kind="images" if pictures else "tables")
    collection = field("collection") or None
    if collection and (collection.startswith("system.") or any(c in collection for c in "$\0")):
        raise ValueError("That collection name is not allowed")

    frames = result["cleaned"]
    # Raw data is the files as loaded, before any stacking or joining.
    raw = result["tables"] if result["keep_raw"] and not pictures else []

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
