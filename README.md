# Data Kitchen

Load a dataset, clean it, and store the raw and cleaned versions in MongoDB.

## Setup

Python 3.15.

```bash
python3.15 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-extra.txt   # optional: PyTorch checks and HDF5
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
| Text | a cleaned text dataset (below), from TXT, MD, log, CSV, TSV, JSON or JSON Lines |
| Audio | a cleaned, training-ready dataset (below), from WAV, MP3, FLAC, OGG, AIFF and Opus |
| Video | one row of details per file; the media itself is not cleaned |

Each comes from your computer or a Kaggle `owner/dataset` name or link.

Video resolution and codec need FFmpeg (`ffprobe`); without it only MP4/MOV durations are read.
M4A and AAC audio also need FFmpeg (`brew install ffmpeg`); without it those files are left out with a note.

## Cleaning tables

214 steps with about 1,200 selectable methods (see [COVERAGE.md](COVERAGE.md) for every one), grouped in Recipe: spreadsheet layout,
text and format, rules and checks, privacy, finding and checking values, data types and dates, columns, rows and
rules, table shape and joins, places and labels, outliers, missing values, new columns, time series, scaling,
encoding, column selection, training and finishing.
A step can be used more than once. A step with a required setting left blank does not
run, and the report says so.

**Training and test rows.** If the recipe has a split step, it runs just before the first
step that learns from the data (filling, scaling, encoding, outlier limits, PCA and so
on). Those steps learn from the training rows only and then apply to every row. Balancing
changes the training rows only.

**Saved recipes.** Serve can download the recipe with what it learned; Recipe can load it
to treat new data the same way. Model-based steps (KNN, forest, isolation forest and the
like) store a sample of up to 5,000 training rows in the file, so treat it as data. A
recipe with your own Python code shows that code; read it before cooking.

**Downloads.** CSV, Excel, Parquet, JSON or JSON Lines, optionally as separate train,
validation and test files.

## Image datasets

Upload a zip, choose a folder, or name a Kaggle dataset.

**What is read.** Classes from folder names, or from a CSV or JSON table (one class per
image, several in a cell, or one 0/1 column per class); found in the dataset or uploaded
separately. Bounding boxes in YOLO, Pascal VOC or COCO form. Masks from a `masks/` folder
or `_mask` file names. `train`, `valid` and `test` folders are read as splits.

**Steps (54, about 130 methods).** Removing corrupt, duplicate, look-alike, train/test overlap, tiny,
blurry, dark, blank, odd-colour and unlabelled images, plus 14 quality measures (noise,
JPEG blocking, blown-out or crushed light, colourfulness, black bars and more) and 6 kinds
of picture fingerprint; renaming, merging and dropping classes; rotation, border crop, page
straightening, white balance, gamma, contrast, resizing, 23 filters and enhancements
(denoising, retinex, dehazing, thresholds and more) and 12 ways to reshape (letterbox,
square crop, padding); splitting, balancing and 13 + 23 kinds of augmented copy (training
images only). Boxes and masks move with every resize, crop, flip, rotation and warp.

**Model checks** (near-identical scenes, likely mislabelled, odd ones out) need
`pip install -r requirements-extra.txt`. They use a ResNet-18 trained on ImageNet,
downloaded once (45 MB), and run on the CPU. Read them as suggestions: check `removed.csv`.

**Download.** A zip of `images/<split>/<class>/`, `manifest.csv`, `removed.csv` and, when
all images share a size, `dataset.npz` with `images`, `labels`, `splits` and `classes`:

```python
import numpy as np
data = np.load("dataset.npz")
train = data["splits"] == "train"
X, y = data["images"][train], data["labels"][train]
```

With boxes you also get `labels/`, `data.yaml` and `annotations.json`; with masks,
`masks/`. The Export steps give normalised float arrays (mean and std from training
images only), channels-first layout, HDF5, or arrays split into parts (automatic above
1 GB).

Limits: 30,000 images, 500 MB upload, 1 GB Kaggle download. Boxes listed in a CSV are
not read, and segmentation outlines are kept as boxes only. Kaggle originals are deleted
after cooking, so changing the recipe means loading again. MongoDB stores the manifest
rows, not the pictures.

## Text datasets

Upload files or a zip, choose a folder, or name a Kaggle dataset.

**What is read.** From CSV, TSV, JSON or JSON Lines: a text column and a label column,
guessed and changeable in Ingredients. From TXT, MD or log files: one document per line,
paragraph or file, with classes from folder names and splits from `train`, `test` and
`valid` folders.

**Steps (60, about 280 methods).** Fixing garbled characters, HTML, Markdown and spacing, and 23
more normalisations (emojis and slang to words, dates, quoted replies, signatures, leetspeak,
repeated boilerplate lines); masking emails, links, cards, ID numbers, IP addresses, phone
numbers, @mentions and 10 more kinds of identifier; hashtags, emojis, numbers, punctuation,
case, accents, contractions and spelling; filtering by length, pattern, language, label and
23 quality checks; exact and near duplicates (7 measures, among them TF-IDF, simhash and
fuzzy matching); likely wrong labels (7 ways); sentences and chunks, 9 tokenisers (BPE among
them), 20 stemmers, stop words in 29 languages, lemmas; readability scores and 14 kinds of
item to extract; keywords (6 ways); a split that keeps copies and chunks of one document
together, balancing, 9 + 9 kinds of augmentation, and 10 ways to turn text into numbers
(counts, TF-IDF, BM25, hashing, topics).

**Limits to know.** Privacy masking finds patterns, so it misses names and addresses:
check the output before sharing it. Saving to MongoDB stores the raw upload too, unmasked.
Lemmas and spelling are English; stemmers and stop word lists cover other languages.
Language detection is a guess, so short text is always kept. Lemmatising, synonym
augmentation and stop words download NLTK's word lists the first time. Up to 200,000
documents; near-duplicate search up to 50,000 (character TF-IDF up to 10,000, fuzzy
matching up to 5,000).

## Audio datasets

Upload audio files or a zip, choose a folder, or name a Kaggle dataset.

**What is read.** Classes come from sub-folders, or from a CSV or JSON file that lists the
clips (found automatically, or add one). Folders named `train`, `test` and `valid` give the
splits. Up to 10,000 clips; a Kaggle download up to 1 GB.

**Steps (45, about 120 methods).**

- *Classes:* rename or merge, drop unlabelled, drop small classes.
- *Remove bad clips:* the same recording in two classes, copies in both train and test,
  exact duplicates (even across file formats), look-alikes (the same sound re-encoded),
  too short, too long, silent, mostly silence, distorted, and 17 quality measures (too quiet,
  low signal to noise, noise-like, low bandwidth, dropouts, clicks, mains hum, stereo faults,
  little voiced sound, low bit depth, long silences and more).
- *Fix and clean:* mono, resample, remove rumble, remove 50/60 Hz hum, reduce noise,
  trim silence, match loudness (LUFS) or peak level; 13 filters (low/band-pass, telephone
  band, emphasis, boosts, de-essing, A-weighting) and 14 repairs (clicks, clipped peaks,
  dropouts, spectral noise removal, gating, compression, harmonic/percussive separation).
- *Shape:* cut long recordings into pieces, fixed length, split on silences, keep the loudest
  part, loop or pad to a length.
- *Dataset:* a split that keeps all pieces of one recording together, balancing.
- *Augment (training clips only):* noise, time shift, speed, time stretch (pitch kept),
  pitch shift, volume, room echo, and 24 more (coloured noise, filters, codecs and bit
  crushing, time and frequency masking, echo, chorus, mixing with other clips).
- *Export:* waveform arrays, log-mel spectrograms, MFCCs, scaling measured on training clips
  only, FLAC instead of WAV, HDF5, arrays in parts, 11 other features (spectrograms, chroma,
  spectral contrast, PCEN, tempogram, Bark and ERB bands) and a per-clip feature table.

The download is a zip: `audio/<split>/<class>/`, `manifest.csv`, `removed.csv`,
`classes.json`, and `dataset.npz` (or `.h5`) when features were asked for. Serve shows
sample clips you can play, original beside cleaned, with their waveforms.

**Limits to know.** Noise reduction is spectral gating: it removes steady hiss and hum, not
other voices. Silence is judged by loudness, not by a speech model. Look-alike detection
compares the overall sound over time, so it finds re-encoded or re-saved copies, not clips
that were cut differently. Clips are written as 16-bit audio. Transcription, speaker
identification and genre models are not included. Recordings over about 38 minutes
(stereo, 44.1 kHz) are too long to process in one piece.

## Putting it online

Set `DATA_KITCHEN_HOSTED=1` and the app asks everyone to sign in. People ask for access with an email and
password, and the owner approves each one at `/admin`. Visitors use their own Kaggle key and their own MongoDB
Atlas link; the server's keys are never used. Only the owner can run custom Python. With the switch off (the
default, on your own computer) nothing changes: no login, everything allowed.

### Deploy to Hugging Face Spaces

1. **Create a Space** at [huggingface.co/new-space](https://huggingface.co/new-space): SDK **Docker**, template **Blank**.
2. **Add three secrets** (Space → Settings → Variables and secrets → *New secret*):
   - `SECRET_KEY`: a long random string. Make one with
     `python -c "import secrets; print(secrets.token_urlsafe(48))"`
   - `ADMIN_EMAIL`: your email. It is the only owner account.
   - `ADMIN_PASSWORD`: at least 12 characters. It is how you sign in as the owner.

   The app refuses to start if any of these is missing or too short. Do not add any `KAGGLE_*` value; the server ignores it.
   Optionally add `MONGO_URI` (your own database, usable only by you).
3. **Create a Hugging Face access token** with *write* access (Settings → Access Tokens).
4. **Send the code.** Commit your changes, then from the project folder run:

   ```bash
   deploy/huggingface/push.sh https://huggingface.co/spaces/<you>/<space>
   ```

   Git asks for your Hugging Face username and the token as the password. The Space builds the Docker image,
   which takes several minutes the first time.
5. **Open the Space's own address**, `https://<you>-<space>.hf.space`, not the huggingface.co page that frames
   it. Browsers do not keep sign-in cookies for a page shown inside another site.
6. **Sign in** with `ADMIN_EMAIL` and `ADMIN_PASSWORD`. Share the address. When someone asks for access, open
   **People** (top right) and press **Approve**. Nobody is emailed, so tell them yourself.

To update later, commit and run the same `push.sh` command again.

### Things to know

- **The list of people is stored on the Space's disk.** A free Space clears its disk on every restart (it sleeps after
  about two days idle, and every new deploy restarts it). You can always sign in again, because you come from the
  secrets, but approved users must ask again. Hugging Face's paid *persistent storage* is mounted at `/data` and is
  used automatically, which keeps people across restarts.
- Uploads are limited to 200 MB, and each person keeps at most 3 cooked datasets in memory.
- The image "model checks" need PyTorch, which is left out of the image to keep it small; those steps say so.
- Forgotten passwords: **People → New password** makes a temporary one to send to the person.
- After five wrong passwords, an address or email is locked for 15 minutes.

More detail, including what each kind of user can do, is in [DEPLOY.md](DEPLOY.md).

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
| `olgabelitskaya/flower-color-images` | images: classes from a CSV, plus unlabelled extras |
| `andrewmvd/car-plate-detection` | images: Pascal VOC boxes |
| `faizalkarim/flood-area-segmentation` | images: segmentation masks |
| `warcoder/cats-vs-dogs-vs-birds-audio-classification` | audio: classes from folders, 1 s clips, a few silent or duplicated |
| `prvsiyan/esc-50-environmental-sound-classification` | audio: 2,000 clips, 50 classes named in a CSV (about 650 MB) |
| `kinguistics/heartbeat-sounds` | audio: low, sparse sounds, mixed sample rates, real near-duplicates |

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
