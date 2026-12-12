# Data Kitchen

Load a dataset, clean it, and store the raw and cleaned versions in MongoDB.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Settings are read from `.env`: `MONGO_URI`, `RAW_DATA`, `RAW_DATA_COLLECTION`,
`CLEANED_DATA`, `CLEANED_DATA_COLLECTION`. MongoDB is only needed for saving.

## Run

```bash
python -m ui.app                                    # web UI at http://127.0.0.1:5050
python -m engine.preview sources/csv/customers.csv  # preview in the terminal
python -m engine.save_dataset sources/csv/customers.csv --steps remove_duplicates impute_median
python -m unittest discover tests
```

The home screen has three sections (Ingredients, Recipe, Serve) around a data cube.
Load a dataset and pick steps, then tap the cube to cook. Press Esc to return.
Animations use [anime.js](https://animejs.com) (MIT), included in `ui/static/vendor/`.

## Supported input

First choose the kind of data in Ingredients.

| Kind | What you get |
| --- | --- |
| Tables (CSV, TSV, Excel) | the tables; every Excel sheet is its own table |
| Images | a cleaned, training-ready dataset (below) |
| Text, Markdown, log | one row per non-blank line |
| Audio, video | one row of details per file; the media itself is not cleaned |

Each comes from your computer or a Kaggle `owner/dataset` name or link.

Video resolution and codec need FFmpeg (`ffprobe`); without it only MP4/MOV durations are read.

## Image datasets

Upload a zip, choose a folder, or name a Kaggle dataset. Folder names are the class
labels; `train`, `valid` and `test` folders are read as splits. Steps cover corrupt,
duplicate, look-alike, mislabelled-copy, blurry, dark, tiny and blank images; rotation,
colour mode, resizing and enhancement; class balancing, splitting and augmentation.

The download is a zip of `images/<split>/<class>/`, `manifest.csv` (one row per image),
`removed.csv` (what was left out and why) and, when all images share a size,
`dataset.npz` with `images`, `labels`, `splits` and `classes` arrays:

```python
import numpy as np
data = np.load("dataset.npz")
train = data["splits"] == "train"
X, y = data["images"][train], data["labels"][train]
```

Limits: classification datasets only (bounding boxes and masks are not carried over),
30,000 images, 500 MB upload, 1 GB Kaggle download. Kaggle originals are deleted after
cooking, so changing the recipe means loading again. MongoDB stores the manifest rows,
not the pictures.

## Several files

Upload many files (or a zip), or pick several from a Kaggle dataset. They can be kept
separate (same recipe on each), stacked into one table, or joined on a shared column.
Separate tables are saved to their own MongoDB collections and downloaded as a zip.

## Your own steps

In Recipe you can add Python that defines `clean(df)` and returns a DataFrame. It runs
in a separate process with a 60 second limit. **It is not a sandbox**: it can do anything
your user account can. Keep the app local, or set `DATA_KITCHEN_CUSTOM_CODE=0` to switch
this off.

## Kaggle

Public datasets need no key. For private ones, create a token at
<https://www.kaggle.com/settings> and enter it in the UI, or set `KAGGLE_API_TOKEN`
(or `KAGGLE_USERNAME` and `KAGGLE_KEY`) in `.env`. Downloads are deleted once loaded,
and only the cleaned data is saved. Competition data is not supported.

Datasets to try:

| Dataset | Good for |
| --- | --- |
| `ahmedmohamed2003/cafe-sales-dirty-data-for-cleaning-training` | ERROR/UNKNOWN placeholders, numbers and dates as text |
| `desolution01/messy-employee-dataset` | missing ages and salaries, dates, negative phone numbers |
| `yasserh/titanic-dataset` | missing values, a mostly empty column |
| `camnugent/california-housing-prices` | outliers, scaling, one missing column |
| `juanmah/world-cities` | a larger file with sparse columns |
| `samuelcortinhas/cats-and-dogs-image-classification` | images: 2 classes, mixed sizes, duplicates |

## MongoDB

Enter a local link, a cloud (Atlas) link, or both in the UI; left empty, `MONGO_URI`
is used. Links are not stored. Saving adds new documents every time.

Loaded datasets are held in memory (the last 5) until the app stops.

## Layout

- `ingestion/`: loaders for each file type and Kaggle
- `algortihms/`: cleaning steps, registered in `engine/execute_algorithms.py`
- `engine/`: load, profile, clean, preview, save
- `data_store/`: MongoDB access
- `ui/`: Flask app; theme colours are at the top of `ui/static/style.css`
