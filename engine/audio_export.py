"""Write a cleaned audio dataset as a zip that is ready to train on."""
import io
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile

from engine.audio_core import classes_of, mono
from engine.audio_features import EXTRA_FEATURES, SILENCE, log_mel, mfcc, summary_row

PART_BYTES = 1024 * 1024 * 1024  # one array file up to here, unless asked for smaller parts

HOW_TO = """Cleaned audio dataset

audio/<split>/[class/]   the clips, as 16-bit WAV (or FLAC)
manifest.csv             one row per clip: file, label, split, length, loudness and where it came from
removed.csv              what was left out, and why
classes.json             class names, in the order their numbers use
features.csv             one row of classic features per clip, when asked for
dataset.npz or .h5       arrays, when waveforms, spectrograms, MFCCs or other features were asked for
                         (several files named dataset_part001... when large)

    import numpy as np
    data = np.load("dataset.npz")
    X, y = data["mels"], data["labels"]     # also "waveforms", "mfccs" and "extras", if chosen
    train = data["splits"] == "train"
    names = data["classes"]                 # y indexes into this; -1 means no label
    seconds = data["seconds"]               # real length of each clip; shorter ones are padded at the end
If the features were scaled, "<name>_mean" and "<name>_std" record how.
Mels are natural-log mel energies, shaped (bands, frames); MFCCs are (coefficients, frames).
"extras" holds the other feature that was chosen (named in "extras_name"), shaped (rows, frames).
"""


def _paths(clips, by_class, suffix):
    used, out = set(), []
    for clip in clips:
        folder = [clip.split or "train", *([clip.label] if by_class and clip.label else [])]
        folder = [part.replace("/", "_").replace("\\", "_") for part in folder]
        folder = [part if part not in (".", "..") else "_" for part in folder]
        stem, number = Path(clip.name).stem.replace("/", "_").replace("\\", "_"), 2
        unique = stem
        while "/".join(folder + [unique]).casefold() in used:
            unique, number = f"{stem}_{number}", number + 1
        used.add("/".join(folder + [unique]).casefold())
        out.append(("/".join(folder), unique, suffix))
    return out


def manifest(clips, files):
    rows = [{
        "file": file, "label": "|".join(classes_of(clip)), "split": clip.split or "train",
        "seconds": round(clip.metrics["seconds"], 3), "sample_rate": clip.metrics["sample_rate"],
        "channels": clip.metrics["channels"], "loudness_db": round(clip.metrics["rms_db"], 1),
        "peak_db": round(clip.metrics["peak_db"], 1), "silence_percent": round(100 * clip.metrics["silent_ratio"], 1),
        "augmented": clip.augmented, "source": clip.recording(),
    } for clip, file in zip(clips, files)]
    return pd.DataFrame(rows, columns=["file", "label", "split", "seconds", "sample_rate", "channels", "loudness_db",
                                       "peak_db", "silence_percent", "augmented", "source"])


def encode(samples, rate, format="WAV"):
    content = io.BytesIO()
    try:
        soundfile.write(content, np.clip(samples, -1, 1), rate, format=format, subtype="PCM_16")
    except (soundfile.LibsndfileError, RuntimeError, ValueError) as error:
        raise ValueError(f"A clip could not be written as {format}: {error}") from None
    return content.getvalue()


def _features(options, samples, rate):
    """{name: array} for one clip. Spectrograms are of the mono mixdown."""
    flat = mono(samples)
    shape = options.get("mel") or {"bands": 64, "window": 1024, "hop": 256}
    found = {}
    if options.get("waveform"):
        found["waveforms"] = samples
    if options.get("mel"):
        found["mels"] = log_mel(flat, rate, **shape)
    if options.get("mfcc"):
        found["mfccs"] = mfcc(flat, rate, options["mfcc"]["coefficients"], **shape)
    if options.get("extra"):
        found["extras"] = _extra(options, flat, rate)
    return found


def _extra(options, flat, rate):
    shape = options.get("mel") or {"window": 1024, "hop": 256}
    coefficients = (options.get("mfcc") or {"coefficients": 20})["coefficients"]
    return EXTRA_FEATURES[options["extra"]](flat, rate, shape["window"], shape["hop"], coefficients)


def _frames(options, samples):
    hop = (options.get("mel") or {"hop": 256})["hop"]
    return samples // hop + 1


def _statistics(clips, options):
    """Mean and spread of the training clips only: one number for waveforms, one per band for the rest."""
    totals = {}
    for clip in [c for c in clips if c.split in ("", "train")] or clips:
        samples, rate = clip.render()
        for name, values in _features(options, samples, rate).items():
            values = values.astype(np.float64)
            axis = None if name == "waveforms" else 1
            count = values.size if axis is None else values.shape[1]
            entry = totals.setdefault(name, [0.0, 0.0, 0])
            entry[0] = entry[0] + values.sum(axis=axis)
            entry[1] = entry[1] + np.square(values).sum(axis=axis)
            entry[2] += count
    stats = {}
    for name, (total, squares, count) in totals.items():
        mean = total / count
        std = np.sqrt(np.maximum(squares / count - np.square(mean), 0))
        stats[name] = (np.asarray(mean, dtype=np.float32), np.asarray(np.where(std < 1e-6, 1, std), dtype=np.float32))
    return stats


class _Arrays:
    """Collect arrays clip by clip and write them out whenever a part is full."""

    def __init__(self, archive, clips, classes, options):
        self.archive, self.clips, self.classes, self.options = archive, clips, classes, options
        samples = max(c.metrics["samples"] for c in clips)
        self.rate = clips[0].metrics["sample_rate"]
        self.channels = clips[0].metrics["channels"]
        self.longest = {"waveforms": samples}
        mel = options.get("mel") or {}
        self.longest["mels"] = self.longest["mfccs"] = self.longest["extras"] = _frames(options, samples)
        self.pad = {"mels": SILENCE}
        self.shapes = {}
        if options.get("waveform"):
            self.shapes["waveforms"] = (samples,) if self.channels == 1 else (samples, self.channels)
        if options.get("mel"):
            self.shapes["mels"] = (mel["bands"], self.longest["mels"])
        if options.get("mfcc"):
            self.shapes["mfccs"] = (options["mfcc"]["coefficients"], self.longest["mfccs"])
        if options.get("extra"):  # what silence looks like in this feature is what the padding is
            quiet = _extra(options, np.zeros(max(64, (options.get("mel") or {"window": 1024})["window"]), np.float32), self.rate)
            self.shapes["extras"] = (quiet.shape[0], self.longest["extras"])
            self.pad["extras"] = quiet[:, :1]
        self.stats = _statistics(clips, options) if options.get("scale") else {}
        size = sum(4 * int(np.prod(shape)) for shape in self.shapes.values())
        self.per_part = max(1, options.get("part_bytes", PART_BYTES) // max(size, 1))
        self.parts = (len(clips) + self.per_part - 1) // self.per_part
        self.collected, self.rows, self.number = {name: [] for name in self.shapes}, [], 0

    def add(self, clip, samples, rate):
        for name, values in _features(self.options, samples, rate).items():
            padded = np.zeros(self.shapes[name], dtype=np.float32)
            padded[...] = self.pad.get(name, 0)
            padded[tuple(slice(0, n) for n in values.shape)] = values
            if name in self.stats:
                mean, std = self.stats[name]
                if name != "waveforms":
                    mean, std = mean[:, None], std[:, None]
                padded = (padded - mean) / std
            self.collected[name].append(padded)
        self.rows.append(clip)
        if len(self.rows) == self.per_part:
            self.write()

    def _contents(self):
        data = {name: np.stack(values) for name, values in self.collected.items()}
        data["splits"] = np.array([c.split or "train" for c in self.rows])
        data["classes"] = np.array(self.classes or [""])
        data["seconds"] = np.array([c.metrics["seconds"] for c in self.rows], dtype=np.float32)
        data["sample_rate"] = np.array(self.rate)
        if self.options.get("extra"):
            data["extras_name"] = np.array(self.options["extra"])
        if any("|" in c.label for c in self.clips):
            data["labels"] = np.array([[int(n in classes_of(c)) for n in self.classes] for c in self.rows], dtype=np.uint8)
        else:
            data["labels"] = np.array([self.classes.index(c.label) if c.label else -1 for c in self.rows], dtype=np.int64)
        for name, (mean, std) in self.stats.items():
            data[f"{name}_mean"], data[f"{name}_std"] = mean, std
        return data

    def write(self):
        if not self.rows:
            return
        self.number += 1
        name = "dataset" if self.parts == 1 else f"dataset_part{self.number:03d}"
        data = self._contents()
        if self.options.get("hdf5"):
            import h5py

            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "part.h5"
                with h5py.File(path, "w") as file:
                    for key, value in data.items():
                        if value.dtype.kind == "U":
                            file.create_dataset(key, data=value.tolist(), dtype=h5py.string_dtype())
                        else:
                            file.create_dataset(key, data=value, compression="gzip" if value.ndim > 1 and value.size else None)
                self.archive.write(path, f"{name}.h5")
        else:
            content = io.BytesIO()
            np.savez_compressed(content, **data)
            self.archive.writestr(f"{name}.npz", content.getvalue())
        self.collected, self.rows = {name: [] for name in self.shapes}, []


def export(clips, removed, target, options=None):
    """Write the training-ready zip to `target`. Returns the manifest table."""
    options = options or {}
    if not clips:
        raise ValueError("No clips are left to export; loosen the removal limits")
    wants_arrays = any(options.get(key) for key in ("waveform", "mel", "mfcc", "extra"))
    if options.get("scale") and not wants_arrays:
        raise ValueError("Scale features needs waveform arrays, mel spectrograms, MFCCs or another feature as well")
    if wants_arrays:
        if len({c.metrics["sample_rate"] for c in clips}) > 1:
            raise ValueError("Array files need one sample rate: add the Resample step")
        if options.get("waveform") and len({c.metrics["channels"] for c in clips}) > 1:
            raise ValueError("Waveform arrays need one channel count: add the Convert to mono step")
    multiple = any("|" in c.label for c in clips)
    classes = sorted({name for c in clips for name in classes_of(c)})
    format = "FLAC" if options.get("format") == "flac" else "WAV"
    places = _paths(clips, by_class=not multiple, suffix=".flac" if format == "FLAC" else ".wav")
    files = [f"audio/{folder}/{stem}{suffix}" for folder, stem, suffix in places]

    with zipfile.ZipFile(target, "w") as archive:
        arrays = _Arrays(archive, clips, classes, options) if wants_arrays else None
        shape = options.get("mel") or {"window": 1024, "hop": 256}
        features = []
        for clip, file in zip(clips, files):
            samples, rate = clip.render()
            archive.writestr(file, encode(samples, rate, format))
            if arrays is not None:
                arrays.add(clip, samples, rate)
            if options.get("table"):
                features.append({"file": file, "label": "|".join(classes_of(clip)), "split": clip.split or "train",
                                 **summary_row(mono(samples), rate, shape["window"], shape["hop"])})
        if options.get("table"):
            archive.writestr("features.csv", pd.DataFrame(features).to_csv(index=False))
        if arrays is not None:
            arrays.write()
        table = manifest(clips, files)
        archive.writestr("manifest.csv", table.to_csv(index=False))
        archive.writestr("removed.csv", pd.DataFrame(
            [{"file": c.name, "label": "|".join(classes_of(c)), "reason": reason} for c, reason in removed],
            columns=["file", "label", "reason"]).to_csv(index=False))
        archive.writestr("classes.json", json.dumps(classes))
        archive.writestr("README.txt", HOW_TO)
    return table
