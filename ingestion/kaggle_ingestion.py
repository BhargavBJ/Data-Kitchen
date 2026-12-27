# This file downloads the dataset and finds out what the data is about
# Finally this routes that into any of the other ingestion modules so that they can do their part.
"""Downloads go to a temporary folder that is deleted as soon as the table is in memory."""
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import quote, urlparse

import requests

from ingestion.archive import unzip
from ingestion.audio_ingestion import AUDIO_EXTENSIONS, load_audio
from ingestion.csv_ingestion import CSV_EXTENSIONS, load_csv
from ingestion.image_ingestion import IMAGE_EXTENSIONS, load_images
from ingestion.text_documents import JSON_EXTENSIONS
from ingestion.text_ingestion import TEXT_EXTENSIONS, load_text
from ingestion.video_ingestion import VIDEO_EXTENSIONS, load_video
from ingestion.xcel_ingestion import EXCEL_EXTENSIONS, load_excel

API = "https://www.kaggle.com/api/v1"
MAX_BYTES = 500 * 1024 * 1024

# Tried in this order: tables first, then media folders, then loose text.
FILE_LOADERS = ((CSV_EXTENSIONS, load_csv), (EXCEL_EXTENSIONS, load_excel))
FOLDER_LOADERS = ((IMAGE_EXTENSIONS, load_images), (AUDIO_EXTENSIONS, load_audio), (VIDEO_EXTENSIONS, load_video))
TABLE_EXTENSIONS = CSV_EXTENSIONS + EXCEL_EXTENSIONS


def parse_handle(value):
    """Accept `owner/dataset` or a kaggle.com dataset link."""
    value = value.strip()
    if "kaggle.com" in value:
        parts = [p for p in urlparse(value if "://" in value else f"https://{value}").path.split("/") if p]
        if parts[:1] == ["datasets"]:
            value = "/".join(parts[1:3])
        else:
            raise ValueError("Only dataset links (kaggle.com/datasets/owner/name) are supported")
    if not re.fullmatch(r"[\w-]+/[\w.-]+", value) or value.endswith(("/.", "/..")):
        raise ValueError("Kaggle datasets are written as owner/dataset-name or as a dataset link")
    return value


def _auth(username="", key="", environment=True):
    """Credentials from the arguments, else the environment, else none (public data).

    A hosted server passes environment=False for visitors, so they can only use their own key.
    """
    username, key = username.strip(), key.strip()
    if not key and environment:
        username = os.getenv("KAGGLE_USERNAME", "")
        key = os.getenv("KAGGLE_KEY") or os.getenv("KAGGLE_API_TOKEN", "")
    if not key:
        return {}
    if username and not key.startswith("KGAT_"):
        return {"auth": (username, key)}
    return {"headers": {"Authorization": f"Bearer {key}"}}


def _get(path, username="", key="", environment=True, **kwargs):
    try:
        response = requests.get(f"{API}{path}", timeout=60, **_auth(username, key, environment), **kwargs)
    except requests.RequestException as error:
        raise ValueError("Could not reach Kaggle. Check your internet connection.") from error
    if response.status_code in (401, 403):
        raise ValueError("Kaggle refused access. Check your API key; some datasets also need you to accept their terms on kaggle.com.")
    if response.status_code == 404:
        raise ValueError("Kaggle could not find that dataset or file")
    if not response.ok:
        raise ValueError(f"Kaggle returned an error ({response.status_code})")
    return response


def verify_key(username, key, environment=True):
    if not _auth(username, key, environment):
        raise ValueError("Enter a Kaggle API key first")
    _get("/competitions/list", username, key, environment)  # this endpoint always requires a valid key


def list_files(handle, username="", key="", environment=True):
    """Every file in the dataset that can be loaded: [{name, size}]."""
    handle = parse_handle(handle)
    supported = TABLE_EXTENSIONS + TEXT_EXTENSIONS + IMAGE_EXTENSIONS + AUDIO_EXTENSIONS + VIDEO_EXTENSIONS + JSON_EXTENSIONS
    files, token = [], ""
    for _ in range(10):  # pages
        body = _get(f"/datasets/list/{handle}", username, key, environment, params={"pageToken": token} if token else None).json()
        files += [{"name": f["name"], "size": f.get("totalBytes", 0)} for f in body.get("datasetFiles", [])]
        token = body.get("nextPageToken")
        if not token:
            break
    files = [f for f in files if Path(f["name"]).suffix.lower() in supported]
    return sorted(files, key=lambda f: (Path(f["name"]).suffix.lower() not in TABLE_EXTENSIONS, f["name"]))


def _download(path, target, username, key, limit=MAX_BYTES, environment=True):
    size = 0
    with _get(path, username, key, environment, stream=True) as response, open(target, "wb") as output:
        for chunk in response.iter_content(1 << 20):
            size += len(chunk)
            if size > limit:
                raise ValueError(f"The download is larger than {limit // (1024 * 1024)} MB")
            output.write(chunk)


def _is_archive(path):
    # Excel files are zips too; they are the ones containing [Content_Types].xml.
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as content:
        return "[Content_Types].xml" not in content.namelist()


def route_folder(folder):
    """Pick the right loader for a downloaded dataset folder."""
    files = sorted(f for f in Path(folder).rglob("*") if f.is_file())
    for extensions, loader in FILE_LOADERS:
        for file in files:
            if file.suffix.lower() in extensions:
                return loader(file)
    for extensions, loader in FOLDER_LOADERS:
        if any(f.suffix.lower() in extensions for f in files):
            return loader(folder)
    for file in files:
        if file.suffix.lower() in TEXT_EXTENSIONS:
            return load_text(file)
    raise ValueError("The dataset has no supported files")


def fetch(handle, file, folder, username="", key="", limit=MAX_BYTES, environment=True):
    """Download one file, or the whole dataset when `file` is empty, into `folder`."""
    handle = parse_handle(handle)
    with tempfile.TemporaryDirectory() as temporary:
        download = Path(temporary) / "download"
        _download(f"/datasets/download/{handle}" + (f"/{quote(file)}" if file else ""), download, username, key, limit, environment)
        if _is_archive(download):
            unzip(download, folder)
        elif file:
            shutil.move(download, Path(folder) / Path(file).name)
        else:
            raise ValueError("Kaggle sent an unexpected response")


def load_kaggle(handle, file="", username="", key=""):
    """Load one table, deleting the download straight away."""
    handle = parse_handle(handle)
    if not file:
        files = list_files(handle, username, key)
        if files and Path(files[0]["name"]).suffix.lower() in TABLE_EXTENSIONS:
            file = files[0]["name"]
    with tempfile.TemporaryDirectory() as folder:
        fetch(handle, file, folder, username, key)
        return route_folder(folder)
