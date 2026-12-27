"""One audio clip in a dataset, how its edits are applied, and what is measured about it.

Clips are not all held in memory: each keeps a list of edits and is decoded when something
needs to look at it. Samples are float32 between -1 and 1, shaped (n,) for mono or (n, channels).
"""
import hashlib
import math
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import soundfile
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import fftconvolve, resample_poly

MAX_CLIPS = 10000
MAX_SAMPLES = 100_000_000   # all channels together: about 38 minutes of 44.1 kHz stereo
FRAME_SECONDS = 0.025

# What libsndfile reads itself; anything else needs FFmpeg.
NATIVE = (".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif", ".opus")


@dataclass(frozen=True)
class Edit:
    """A change to a clip: `function(samples, rate)` returns (samples, rate)."""
    function: object


@dataclass
class Clip:
    path: Path
    name: str
    label: str = ""      # one class, or several joined with "|"
    split: str = ""
    edits: tuple = ()
    info: dict = field(default=None, repr=False)     # from the file header: seconds, sample_rate, channels
    metrics: dict = field(default=None, repr=False)  # measured on the edited audio
    where: str = ""      # path inside the dataset, used to match label files
    augmented: bool = False  # a changed copy added for training
    group: str = ""      # the recording a piece was cut from; pieces of one recording stay in one split

    def render(self):
        """The edited audio as (samples, sample rate)."""
        samples, rate = read(self.path)
        for edit in self.edits:
            samples, rate = edit.function(samples, rate)
        return samples, rate

    def facts(self):
        return self.metrics or self.info or {}

    def recording(self):
        return self.group or self.where or self.name


def classes_of(clip):
    return clip.label.split("|") if clip.label else []


def stratum(clip):
    return clip.label


def edited(clips, function):
    edit = Edit(function)
    return [replace(c, edits=c.edits + (edit,), metrics=None) for c in clips], []


# ---------- reading ----------

def _reason(error):
    """libsndfile's message without the file path it starts with."""
    return str(error).rsplit(": ", 1)[-1].strip() or "unknown format"


def _ffmpeg(path):
    if not shutil.which("ffmpeg"):
        raise ValueError(f"{Path(path).suffix.lower()} files need FFmpeg to be read. "
                         "Install it (brew install ffmpeg), or convert them to WAV, MP3 or FLAC")
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "decoded.wav"
        done = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(Path(path).resolve()), "-vn",
                               "-acodec", "pcm_f32le", str(target)], capture_output=True, timeout=300)
        if done.returncode or not target.exists():
            raise ValueError("FFmpeg could not read this file")
        return _decode(target)


def _decode(path):
    info = soundfile.info(path)
    if info.frames * info.channels > MAX_SAMPLES:
        raise ValueError("Too long to process in one piece")
    samples, rate = soundfile.read(path, dtype="float32", always_2d=False)
    return np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0), int(rate)


def read(path):
    """Decode a file to (float32 samples, sample rate)."""
    path = Path(path)
    if path.suffix.lower() not in NATIVE:
        return _ffmpeg(path)
    try:
        return _decode(path)
    except soundfile.LibsndfileError as error:
        raise ValueError(f"Cannot be decoded: {_reason(error)}") from None


def probe(path):
    """Seconds, sample rate and channels from the header alone, which is quick."""
    path = Path(path)
    if path.suffix.lower() in NATIVE:
        try:
            info = soundfile.info(path)
        except soundfile.LibsndfileError as error:
            raise ValueError(f"Cannot be decoded: {_reason(error)}") from None
        if info.frames <= 0 or info.samplerate <= 0:
            raise ValueError("Empty or damaged")
        return {"seconds": info.frames / info.samplerate, "sample_rate": info.samplerate, "channels": info.channels}
    samples, rate = _ffmpeg(path)
    return {"seconds": len(samples) / rate, "sample_rate": rate, "channels": 1 if samples.ndim == 1 else samples.shape[1]}


def mono(samples):
    return samples if samples.ndim == 1 else samples.mean(axis=1)


# ---------- measuring ----------

SLICES, BAND_COUNT, FINGERPRINT_RATE = 32, 16, 8000
_EDGES = np.unique(np.round(np.geomspace(6, 250, BAND_COUNT + 1)).astype(int))
assert len(_EDGES) == BAND_COUNT + 1


def frame_levels(samples, rate):
    """Level of each 25 ms frame, in dB below full scale."""
    size = max(1, int(rate * FRAME_SECONDS))
    frames = len(samples) // size
    if frames == 0:
        frames, size = 1, len(samples)
    block = samples[: frames * size].reshape(frames, size)
    return 20 * np.log10(np.sqrt(np.mean(block.astype(np.float64) ** 2, axis=1)) + 1e-10)


def silent_frames(levels, peak_db=None):
    """Frames far below the loudest part (or, for a very quiet clip, below -50 dB)."""
    top = levels.max() if peak_db is None else peak_db
    return levels < max(-50.0, top - 40.0)


def _band_power(samples, rate):
    """Energy of the sound in 16 bands for each short frame, at a low sample rate so only the body of the sound counts."""
    x = samples.astype(np.float32)
    if rate != FINGERPRINT_RATE:
        divisor = math.gcd(FINGERPRINT_RATE, rate)
        x = resample_poly(x, FINGERPRINT_RATE // divisor, rate // divisor).astype(np.float32)
    if len(x) < 1024:
        x = np.pad(x, (0, 1024 - len(x)))
    frames = sliding_window_view(x, 512)[::128] * np.hanning(512).astype(np.float32)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return np.add.reduceat(power, _EDGES[:-1], axis=1)[:, :BAND_COUNT] / np.diff(_EDGES)[:BAND_COUNT]


def _slices(bands, count):
    """Average the frames into `count` equal parts of the clip."""
    cuts = np.linspace(0, len(bands), count + 1)
    grid = np.empty((count, bands.shape[1]))
    for n in range(count):
        low = min(int(cuts[n]), len(bands) - 1)
        grid[n] = bands[low:max(int(cuts[n + 1]), low + 1)].mean(axis=0)
    return grid


def fingerprint(samples, rate):
    """512 bits: is each of 16 bands louder than usual in each of 32 slices of the clip?

    The same sound re-encoded, made louder or slightly trimmed gives nearly the same bits. Different
    sounds can too (a short knock followed by silence), so a match is confirmed on the waveform.
    """
    levels = np.log(_slices(_band_power(samples, rate), SLICES) + 1e-10)
    levels -= levels.mean(axis=1, keepdims=True)  # loudness over time is shared by every band: keep only the shape
    return (levels > levels.mean(axis=0)).ravel()


def low_rate_signal(samples, rate):
    """The sound at 8 kHz without its average level, for comparing waveforms."""
    x = mono(samples).astype(np.float32)
    if rate != FINGERPRINT_RATE:
        divisor = math.gcd(FINGERPRINT_RATE, rate)
        x = resample_poly(x, FINGERPRINT_RATE // divisor, rate // divisor).astype(np.float32)
    return x - x.mean() if len(x) else x


def waveform_similarity(first, second, lag=FINGERPRINT_RATE):
    """Largest normalised cross-correlation of two signals, allowing one to start up to `lag` samples later."""
    norms = np.linalg.norm(first) * np.linalg.norm(second)
    if norms < 1e-6:  # at least one is silent: they match only if both are
        return 1.0 if np.linalg.norm(first) < 1e-3 and np.linalg.norm(second) < 1e-3 else 0.0
    full = fftconvolve(first, second[::-1], mode="full")
    centre = len(second) - 1
    return float(np.abs(full[max(0, centre - lag):centre + lag + 1]).max() / norms)


def measure(samples, rate):
    flat = mono(samples)
    levels = frame_levels(flat, rate)
    peak = float(np.abs(samples).max()) if len(samples) else 0.0
    quantised = np.round(np.clip(samples, -1, 1) * 32767).astype(np.int16)
    return {
        "seconds": len(samples) / rate, "sample_rate": rate, "channels": 1 if samples.ndim == 1 else samples.shape[1],
        "samples": len(samples),
        "peak_db": float(20 * np.log10(peak + 1e-10)),
        "rms_db": float(20 * np.log10(np.sqrt(np.mean(flat.astype(np.float64) ** 2)) + 1e-10)) if len(flat) else -200.0,
        "silent_ratio": float(silent_frames(levels).mean()),
        "clipped_ratio": float(np.mean(np.abs(samples) >= 0.999)) if len(samples) else 0.0,
        "exact": hashlib.sha1(str(rate).encode() + quantised.tobytes()).hexdigest(),
        "bits": fingerprint(flat, rate),
    }


def measure_all(clips):
    """Fill in metrics where missing. Returns [(clip, reason)] for those that could not be read."""
    def one(clip):
        if clip.metrics is None:
            try:
                clip.metrics = measure(*clip.render())
            except Exception as error:  # decoders and filters raise many unrelated exception types
                return clip, str(error) or type(error).__name__
        return None

    with ThreadPoolExecutor() as pool:
        return [bad for bad in pool.map(one, clips) if bad]
