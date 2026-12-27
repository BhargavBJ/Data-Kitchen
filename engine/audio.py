"""Clean an audio dataset and export it ready for training.

The pieces: audio_core (one clip and its edits), audio_steps (what can be done),
audio_features and audio_export (writing the result).
"""
import base64
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from engine.audio_core import MAX_CLIPS, Clip, classes_of, measure_all, mono, probe
from engine.audio_export import encode, export, manifest  # noqa: F401  (export is used by the app)
from engine.audio_steps import EXPORT_STEPS, NEEDS_METRICS, RECOMMENDED, STEPS
from engine.images import GENERIC_FOLDERS, SPLIT_NAMES, label_tables  # noqa: F401  (label_tables is used by the app)
from ingestion.audio_ingestion import AUDIO_EXTENSIONS

# Folder names that only say "sound files live here", not what they contain.
GENERIC_AUDIO_FOLDERS = GENERIC_FOLDERS | {"audio", "audios", "wav", "wavs", "mp3", "flac", "ogg", "clips", "sounds",
                                           "recordings", "samples", "sound", "voice", "speech", "raw"}
# fold-1, split_2, set_b, part3, batch-04: ways of dividing a dataset, not what is in the clips
ORGANISING = re.compile(r"^(audio[-_ ]?)?(fold|split|batch|part|set|chunk|subset|shard)[-_ ]?[a-z]?\d*$", re.IGNORECASE)
PREVIEW_SECONDS, PREVIEW_RATE = 4, 16000


def scan(folder):
    """Every audio file under `folder`, with its folder labels and splits.

    Returns (clips, unreadable, warnings). Only the file headers are read, so this is quick.
    """
    folder = Path(folder)
    files = sorted(f for f in folder.rglob("*")
                   if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS
                   and not any(part == "__MACOSX" or part.startswith(".") for part in f.relative_to(folder).parts))
    if not files:
        raise ValueError("There are no audio files here")
    warnings = []
    if len(files) > MAX_CLIPS:
        warnings.append(f"Only the first {MAX_CLIPS} of {len(files)} files were loaded")

    clips, unreadable = [], []
    for file in files[:MAX_CLIPS]:
        where = file.relative_to(folder)
        parts = where.parts[:-1]
        split = next((SPLIT_NAMES[p.casefold()] for p in parts if p.casefold() in SPLIT_NAMES), "")
        labels = [p for p in parts if p.casefold() not in SPLIT_NAMES and p.casefold() not in GENERIC_AUDIO_FOLDERS
                  and not ORGANISING.match(p)]
        clip = Clip(file, file.name, labels[-1] if labels else "", split, where=where.as_posix())
        try:
            clip.info = probe(file)
            clips.append(clip)
        except ValueError as error:
            unreadable.append((clip, str(error)))
    if len({c.label for c in clips}) == 1:  # one folder holding everything says nothing about classes
        clips = [replace(c, label="") for c in clips]
    if unreadable:
        kinds = {c.path.suffix.lower() for c, _ in unreadable if "FFmpeg" in _}
        if kinds:
            warnings.append(f"{', '.join(sorted(kinds))} files need FFmpeg (brew install ffmpeg) and were left out")
    return clips, unreadable, warnings


def clean(clips, steps, options=None):
    """Run (name, settings) steps. Returns (clips, removed, report).

    Export settings chosen by the recipe are written into `options`.
    """
    removed, report = [], []
    options = {} if options is None else options
    for step in steps:
        name, params = (step, {}) if isinstance(step, str) else step[:2]
        if name not in STEPS:
            raise ValueError(f"Unknown audio step: {name}")
        function, _, label, _, _ = STEPS[name]
        entry = {"step": name, "label": label, "rows_removed": 0, "columns_removed": 0, "added": 0, "cells_changed": 0}
        report.append(entry)
        try:
            if name in EXPORT_STEPS:
                function(options, **params)
                entry["note"] = "Applies to the download"
                continue
            if name in NEEDS_METRICS:  # decoding every clip is slow, so only when needed
                measure_all(clips)
                removed += [(c, f"Could not be processed before {label}") for c in clips if c.metrics is None]
                clips = [c for c in clips if c.metrics is not None]
            before = len(clips)
            clips, gone = function(clips, **params)
        except (ValueError, TypeError, KeyError, ImportError, RuntimeError) as error:
            raise ValueError(f"{label} failed: {error}") from error
        removed += gone
        entry["rows_removed"] = len(gone)
        entry["added"] = max(0, len(clips) + len(gone) - before)
    removed += [(c, f"Could not be processed: {why}") for c, why in measure_all(clips)]
    return [c for c in clips if c.metrics is not None], removed, report


def summarize(clips):
    classes, seconds, rates, channels = {}, [], set(), set()
    for clip in clips:
        for name in classes_of(clip) or ["(no label)"]:
            classes[name] = classes.get(name, 0) + 1
        facts = clip.facts()
        seconds.append(facts.get("seconds", 0))
        rates.add(facts.get("sample_rate"))
        channels.add(facts.get("channels"))
    return {"clips": len(clips), "classes": dict(sorted(classes.items())), "minutes": round(sum(seconds) / 60, 1),
            "rates": len(rates), "channels": len(channels),
            "median_seconds": round(float(np.median(seconds)), 1) if seconds else 0,
            "longest_seconds": round(float(max(seconds)), 1) if seconds else 0}


def suggestions(clips):
    """[(step, settings)] that suit this dataset: lengths come from what is there."""
    median = summarize(clips)["median_seconds"] or 5
    own = {"fix_length": {"seconds": float(min(30, max(1, round(median))))}}
    steps = list(RECOMMENDED)
    if any(c.split for c in clips):  # do not mix a dataset's own test set into training
        steps.remove("split")
    return [[step, own.get(step, {})] for step in steps]


def _peaks(samples, bins=100):
    size = -(-len(samples) // bins)
    padded = np.pad(np.abs(samples), (0, size * bins - len(samples)))
    return [int(round(100 * min(1.0, float(v)))) for v in padded.reshape(bins, size).max(axis=1)]


def previews(entries, limit=6):
    """[(clip, caption)] -> short playable excerpts with their waveform, spread across the list."""
    if len(entries) > limit:
        entries = [entries[int(n)] for n in np.linspace(0, len(entries) - 1, limit)]
    out = []
    for clip, caption in entries:
        try:
            samples, rate = clip.render()
            flat = mono(samples)[: int(rate * PREVIEW_SECONDS)]
            if rate != PREVIEW_RATE:
                divisor = int(np.gcd(PREVIEW_RATE, rate))
                flat = resample_poly(flat, PREVIEW_RATE // divisor, rate // divisor)
            flat = flat[: PREVIEW_RATE * PREVIEW_SECONDS].astype(np.float32)
            source = "data:audio/wav;base64," + base64.b64encode(encode(flat, PREVIEW_RATE)).decode()
            seconds, peaks = round(len(samples) / rate, 2), _peaks(flat)
        except Exception:  # an unreadable clip has no preview
            source, seconds, peaks = "", 0, []
        out.append({"src": source, "peaks": peaks, "name": clip.name, "caption": caption, "seconds": seconds})
    return out
