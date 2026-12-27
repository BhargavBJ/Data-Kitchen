"""The audio cleaning steps.

A step takes the list of clips and returns (kept clips, [(removed clip, reason)]).
Export steps instead change how the dataset is written.
"""
import hashlib
import math
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import butter, fftconvolve, iirnotch, filtfilt, istft, resample_poly, sosfiltfilt, stft

from algortihms.text import parse_mapping
from engine.audio_core import (FRAME_SECONDS, MAX_CLIPS, Edit, classes_of, edited, frame_levels, low_rate_signal, mono,
                               stratum, waveform_similarity)

BITS = 512
BANDS, BAND_BITS = 40, 12   # how fingerprints are bucketed to find look-alikes quickly


# ---------- classes and splits ----------

def rename_classes(clips, mapping=""):
    """'old => new' per line. Two classes given one name are merged; an empty name removes."""
    changes = parse_mapping(mapping)
    if not changes:
        return clips, []
    kept, gone = [], []
    for clip in clips:
        names = [changes.get(n.casefold(), n) for n in classes_of(clip)]
        names = list(dict.fromkeys(n for n in names if n is not None))
        if not names and clip.label:
            gone.append((clip, "Its class was removed"))
        else:
            kept.append(replace(clip, label="|".join(names)))
    return kept, gone


def remove_unlabelled(clips):
    if not any(classes_of(c) for c in clips):
        raise ValueError("no clip has a label, so this would remove everything")
    return [c for c in clips if classes_of(c)], [(c, "No label") for c in clips if not classes_of(c)]


def drop_small_classes(clips, minimum=10):
    counts = {}
    for clip in clips:
        for name in classes_of(clip):
            counts[name] = counts.get(name, 0) + 1
    small = {name for name, count in counts.items() if count < minimum}
    kept, gone = [], []
    for clip in clips:
        names = classes_of(clip)
        if names and all(n in small for n in names):
            gone.append((clip, f"Fewer than {int(minimum)} clips in its class"))
        elif names:
            kept.append(replace(clip, label="|".join(n for n in names if n not in small)))
        else:
            kept.append(clip)
    return kept, gone


def balance(clips):
    """Cut every class down to the size of the smallest (training clips when already split)."""
    pool = [c for c in clips if c.split in ("", "train") and classes_of(c)]
    groups = {}
    for clip in pool:
        groups.setdefault(stratum(clip), []).append(clip)
    if len(groups) < 2:
        return clips, []
    smallest = min(len(g) for g in groups.values())
    random = np.random.default_rng(0)
    chosen = {id(group[n]) for group in groups.values() for n in random.choice(len(group), smallest, replace=False)}
    chosen |= {id(c) for c in clips if c.split not in ("", "train") or not classes_of(c)}
    return [c for c in clips if id(c) in chosen], [(c, "Removed to balance classes") for c in clips if id(c) not in chosen]


def split(clips, validation=15, test=15):
    """Assign train/validation/test within each class. Pieces of one recording always stay together."""
    if validation < 0 or test < 0 or validation + test >= 100:
        raise ValueError("validation plus test must be below 100")
    classes = {}
    for index, clip in enumerate(clips):
        classes.setdefault(stratum(clip), {}).setdefault(clip.recording(), []).append(index)
    random = np.random.default_rng(0)
    out = list(clips)
    for recordings in classes.values():
        names = list(recordings)
        total = sum(len(v) for v in recordings.values())
        held, checked, taken = round(total * test / 100), round(total * validation / 100), 0
        for position in random.permutation(len(names)):
            members = recordings[names[position]]
            name = "test" if taken < held else "validation" if taken < held + checked else "train"
            taken += len(members)
            for index in members:
                out[index] = replace(clips[index], split=name)
    return out, []


# ---------- removing bad clips ----------

def _keep(clips, good, reason):
    return [c for c in clips if good(c.metrics)], [(c, reason) for c in clips if not good(c.metrics)]


def _labelled_first(clips):
    """Of two copies, the one that has a label is the one worth keeping."""
    return sorted(clips, key=lambda c: not classes_of(c))


def _packed(clip):
    if "packed" not in clip.metrics:
        clip.metrics["packed"] = int.from_bytes(np.packbits(clip.metrics["bits"]).tobytes(), "big")
    return clip.metrics["packed"]


def _matcher(percent):
    """Find a clip added earlier that sounds like this one.

    Candidates are clips whose fingerprints differ by at most `percent` of their bits; each is then
    confirmed by comparing the waveforms, because a fingerprint alone cannot tell two short knocks apart.
    """
    if not 0 <= percent <= 25:
        raise ValueError("the difference allowed must be between 0 and 25")
    limit = int(BITS * percent / 100)
    agree = min(0.99, 1 - percent / 75)  # a re-encoded copy correlates at about 0.99; different recordings near 0
    # Fingerprints that nearly agree agree completely on some of these small random groups of bits.
    positions = np.random.default_rng(0).permutation(BITS)[:BANDS * BAND_BITS].reshape(BANDS, BAND_BITS)
    buckets = [{} for _ in range(BANDS)]
    signals = {}

    def signal(clip):
        if len(signals) > 200:
            signals.clear()
        if id(clip) not in signals:
            signals[id(clip)] = low_rate_signal(*clip.render())
        return signals[id(clip)]

    def keys(clip):
        return [np.packbits(clip.metrics["bits"][p]).tobytes() for p in positions]

    def find(clip):
        mine, tried = _packed(clip), set()
        for n, key in enumerate(keys(clip)):
            for other in buckets[n].get(key, ())[:50]:
                if id(other) in tried or (mine ^ _packed(other)).bit_count() > limit:
                    continue
                tried.add(id(other))
                if waveform_similarity(signal(clip), signal(other)) >= agree:
                    return other
        return None

    def add(clip):
        for n, key in enumerate(keys(clip)):
            buckets[n].setdefault(key, []).append(clip)

    return find, add


def exact_duplicates(clips):
    seen, gone = {}, {}
    for clip in _labelled_first(clips):
        first = seen.setdefault(clip.metrics["exact"], clip)
        if first is not clip:
            gone[id(clip)] = f"Same audio as {first.name}"
    return [c for c in clips if id(c) not in gone], [(c, gone[id(c)]) for c in clips if id(c) in gone]


def near_duplicates(clips, percent=15):
    find, add = _matcher(percent)
    gone = {}
    for clip in _labelled_first(clips):
        match = find(clip)
        if match is None:
            add(clip)
        else:
            gone[id(clip)] = f"Sounds like {match.name}"
    return [c for c in clips if id(c) not in gone], [(c, gone[id(c)]) for c in clips if id(c) in gone]


def cross_split_duplicates(clips, percent=15):
    """A clip in both training and test makes the test score meaningless: keep the test copy."""
    order = {"test": 0, "validation": 1, "train": 2, "": 2}
    find, add = _matcher(percent)
    bad = {}
    for clip in sorted(_labelled_first(clips), key=lambda c: order[c.split]):
        match = find(clip)
        if match is not None and order[match.split] < order[clip.split]:
            bad[id(clip)] = f"Also in {match.split}: {match.name}"
        else:
            add(clip)
    return [c for c in clips if id(c) not in bad], [(c, bad[id(c)]) for c in clips if id(c) in bad]


def conflicting_labels(clips):
    """The same recording filed under two classes: remove every copy."""
    labels = {}
    for clip in clips:
        if classes_of(clip):
            labels.setdefault(clip.metrics["exact"], set()).add(tuple(classes_of(clip)))
    bad = {key for key, found in labels.items() if len(found) > 1}
    return _keep(clips, lambda m: m["exact"] not in bad, "Same audio in different classes")


def too_short(clips, seconds=0.5):
    return _keep(clips, lambda m: m["seconds"] >= seconds, f"Shorter than {seconds:g} s")


def too_long(clips, seconds=30):
    return _keep(clips, lambda m: m["seconds"] <= seconds, f"Longer than {seconds:g} s")


def remove_silent(clips, level=-60):
    return _keep(clips, lambda m: m["peak_db"] > level, "Silent")


def mostly_silence(clips, percent=80):
    return _keep(clips, lambda m: m["silent_ratio"] * 100 <= percent, f"More than {percent:g}% silence")


def clipped(clips, percent=0.5):
    return _keep(clips, lambda m: m["clipped_ratio"] * 100 <= percent, "Distorted: the signal hits full scale")


# ---------- fixing and shaping ----------

def _channels(samples, function):
    if samples.ndim == 1:
        return function(samples)
    return np.stack([function(samples[:, c]) for c in range(samples.shape[1])], axis=1)


def _positive(value, name):
    if not value > 0:
        raise ValueError(f"{name} must be above zero")


def to_mono(clips):
    return edited(clips, lambda samples, rate: (mono(samples).astype(np.float32), rate))


def resample(clips, rate=16000):
    if not 800 <= rate <= 192000:
        raise ValueError("the sample rate must be between 800 and 192000 Hz")
    rate = int(rate)

    def change(samples, current):
        if current == rate:
            return samples, rate
        divisor = math.gcd(rate, current)
        return _channels(samples, lambda x: resample_poly(x, rate // divisor, current // divisor)).astype(np.float32), rate

    return edited(clips, change)


def highpass(clips, cutoff=80):
    """Remove rumble and handling noise below `cutoff` Hz."""
    _positive(cutoff, "the cutoff")

    def change(samples, rate):
        if cutoff >= rate / 2 * 0.95 or len(samples) < 200:
            return samples, rate
        sos = butter(4, cutoff, "highpass", fs=rate, output="sos")
        return sosfiltfilt(sos, samples, axis=0).astype(np.float32), rate

    return edited(clips, change)


def remove_hum(clips, mains="50"):
    """Notch out mains hum and its first harmonics."""
    base = float(mains)
    if base not in (50.0, 60.0):
        raise ValueError("mains frequency is 50 or 60 Hz")

    def change(samples, rate):
        out = samples.astype(np.float64)
        if len(out) < 200:
            return samples, rate
        for harmonic in range(1, 6):
            if base * harmonic < rate / 2 * 0.95:
                b, a = iirnotch(base * harmonic, 30, fs=rate)
                out = filtfilt(b, a, out, axis=0)
        return out.astype(np.float32), rate

    return edited(clips, change)


def _gate(x, rate, strength):
    """Quieten what is no louder than the clip's quietest moments, frequency by frequency."""
    size = 1024 if len(x) >= 8192 else 256
    if len(x) < size * 4:
        return x
    overlap = size * 3 // 4
    _, _, spectrum = stft(x, rate, nperseg=size, noverlap=overlap)
    magnitude = np.abs(spectrum)
    energy = magnitude.sum(axis=0)
    noise = magnitude[:, energy <= np.percentile(energy, 10)]
    threshold = noise.mean(axis=1) + strength * noise.std(axis=1)
    mask = uniform_filter((magnitude > threshold[:, None]).astype(np.float64), size=(3, 5))
    _, cleaned = istft(spectrum * (0.1 + 0.9 * mask), rate, nperseg=size, noverlap=overlap)
    return np.pad(cleaned, (0, max(0, len(x) - len(cleaned))))[:len(x)].astype(np.float32)


def reduce_noise(clips, strength=1.5):
    """Spectral gating: removes steady hiss and hum, not other voices."""
    if not 0.2 <= strength <= 6:
        raise ValueError("strength must be between 0.2 and 6")
    return edited(clips, lambda samples, rate: (_channels(samples, lambda x: _gate(x, rate, strength)), rate))


def trim_silence(clips, top_db=40, margin_ms=50):
    """Cut the quiet start and end, leaving a short margin."""
    _positive(top_db, "the limit")

    def change(samples, rate):
        size = max(1, int(rate * FRAME_SECONDS))
        if len(samples) < size * 2:
            return samples, rate
        levels = frame_levels(mono(samples), rate)
        if levels.max() < -70:  # nothing but silence: leave it for the silence checks
            return samples, rate
        awake = np.flatnonzero(levels >= levels.max() - top_db)
        margin = int(rate * margin_ms / 1000)
        start = max(0, awake[0] * size - margin)
        end = min(len(samples), (awake[-1] + 1) * size + margin)
        return samples[start:end], rate

    return edited(clips, change)


def normalise_loudness(clips, target=-23):
    """Bring every clip to the same perceived loudness (LUFS). The peak never goes past full scale."""
    if not -50 <= target <= -5:
        raise ValueError("the target must be between -50 and -5 LUFS")

    def change(samples, rate):
        import pyloudnorm

        if len(samples) < 0.5 * rate:  # too short to measure
            return samples, rate
        heard = samples if samples.ndim == 1 or samples.shape[1] <= 2 else mono(samples)
        try:
            loudness = pyloudnorm.Meter(rate).integrated_loudness(heard)
        except ValueError:
            return samples, rate
        peak = float(np.abs(samples).max())
        if not np.isfinite(loudness) or peak == 0:  # silence
            return samples, rate
        gain = min(10 ** ((target - loudness) / 20), 0.99 / peak)
        return (samples * gain).astype(np.float32), rate

    return edited(clips, change)


def normalise_peak(clips, level=-1):
    """Scale each clip so its loudest sample sits at `level` dB below full scale."""
    if not -40 <= level <= 0:
        raise ValueError("the level must be between -40 and 0 dB")

    def change(samples, rate):
        peak = float(np.abs(samples).max()) if len(samples) else 0.0
        return ((samples * (10 ** (level / 20) / peak)).astype(np.float32) if peak > 1e-4 else samples), rate

    return edited(clips, change)


def fix_length(clips, seconds=5, keep="start"):
    """Every clip exactly `seconds` long: longer ones are cut, shorter ones padded with silence."""
    _positive(seconds, "the length")
    if keep not in ("start", "middle"):
        raise ValueError("keep the start or the middle")

    def change(samples, rate):
        wanted = max(1, round(seconds * rate))
        if len(samples) > wanted:
            first = (len(samples) - wanted) // 2 if keep == "middle" else 0
            return samples[first:first + wanted], rate
        pad = [(0, wanted - len(samples))] + [(0, 0)] * (samples.ndim - 1)
        return np.pad(samples, pad), rate

    return edited(clips, change)


def cut_clips(clips, seconds=5, overlap=0, minimum=1):
    """Cut long recordings into pieces. A piece shorter than `minimum` seconds at the end is dropped."""
    _positive(seconds, "the piece length")
    if not 0 <= overlap < seconds or minimum < 0:
        raise ValueError("the overlap must be shorter than the pieces")
    out = []
    for clip in clips:
        total = clip.metrics["seconds"]
        if total <= seconds + 1e-6:
            out.append(clip)
            continue
        pieces, start = [], 0.0
        while True:
            end = min(start + seconds, total)
            if end - start >= minimum or not pieces:
                pieces.append((start, end))
            if end >= total - 1e-9:
                break
            start += seconds - overlap
        for number, (first, last) in enumerate(pieces, 1):
            path = Path(clip.name)

            def cut(samples, rate, first=first, last=last):
                return samples[round(first * rate):round(last * rate)], rate

            out.append(replace(clip, name=f"{path.stem}_part{number:03d}{path.suffix}", group=clip.recording(),
                               edits=clip.edits + (Edit(cut),), metrics=None))
        if len(out) > MAX_CLIPS * 3:
            raise ValueError("cutting would create too many clips")
    return out, []


# ---------- augmentation (training clips only) ----------

def _augmented(clips, suffix, make):
    """Add one changed copy of each training clip. `make(seed)` returns the change, fixed per clip.

    Copies are made from the originals only, so several of these steps add up rather than multiply.
    """
    made = []
    for clip in clips:
        if clip.augmented or clip.split not in ("", "train"):  # so evaluation stays honest
            continue
        seed = int(hashlib.md5(f"{clip.where or clip.name}|{clip.name}|{suffix}".encode()).hexdigest()[:8], 16)
        path = Path(clip.name)
        made.append(replace(clip, name=f"{path.stem}_{suffix}{path.suffix}", edits=clip.edits + (Edit(make(seed)),),
                            metrics=None, augmented=True, group=clip.recording()))
    if len(clips) + len(made) > MAX_CLIPS * 3:
        raise ValueError("augmentation would create too many clips")
    return clips + made, []


def _sign(random):
    return 1 if random.random() < 0.5 else -1


def _exact_length(samples, wanted):
    if len(samples) >= wanted:
        return samples[:wanted]
    return np.pad(samples, [(0, wanted - len(samples))] + [(0, 0)] * (samples.ndim - 1))


def augment_noise(clips, snr=20):
    """Hiss at `snr` dB below the clip's own level."""
    def make(seed):
        def change(samples, rate):
            noise = np.random.default_rng(seed).normal(size=samples.shape)
            scale = math.sqrt(float(np.mean(samples.astype(np.float64) ** 2)) / 10 ** (snr / 10))
            return np.clip(samples + noise * scale, -1, 1).astype(np.float32), rate
        return change
    return _augmented(clips, "noise", make)


def augment_shift(clips, percent=20):
    """Start the sound earlier or later, padding with silence."""
    def make(seed):
        def change(samples, rate):
            random = np.random.default_rng(seed)
            amount = int(len(samples) * random.uniform(percent / 3, percent) / 100) * _sign(random)
            if amount == 0:
                return samples, rate
            pad = [(0, 0)] * (samples.ndim - 1)
            return (np.pad(samples[:-amount], [(amount, 0)] + pad) if amount > 0
                    else np.pad(samples[-amount:], [(0, -amount)] + pad)), rate
        return change
    return _augmented(clips, "shift", make)


def _ratio(random, percent):
    value = 1 + _sign(random) * random.uniform(percent / 2, percent) / 100
    ratio = Fraction(value).limit_denominator(100)
    return ratio.numerator, ratio.denominator


def augment_speed(clips, percent=10):
    """Faster or slower, which also moves the pitch (like a tape)."""
    def make(seed):
        def change(samples, rate):
            up, down = _ratio(np.random.default_rng(seed), percent)
            return _channels(samples, lambda x: resample_poly(x, down, up)).astype(np.float32), rate
        return change
    return _augmented(clips, "speed", make)


def time_stretch(x, factor, size=1024):
    """Change the speed without changing the pitch (phase vocoder). factor > 1 is faster."""
    hop = size // 4
    if len(x) < size * 2 or abs(factor - 1) < 1e-3:
        return x
    _, _, spectrum = stft(x, nperseg=size, noverlap=size - hop)
    advance = 2 * np.pi * hop * np.fft.rfftfreq(size)
    positions = np.arange(0, spectrum.shape[1] - 1, factor)
    padded = np.pad(spectrum, [(0, 0), (0, 2)])
    low = positions.astype(int)
    fraction = positions - low
    first, second = padded[:, low], padded[:, low + 1]
    magnitude = (1 - fraction) * np.abs(first) + fraction * np.abs(second)
    # How far each frequency's phase moved between the two frames, beyond what its own frequency explains.
    drift = np.angle(second) - np.angle(first) - advance[:, None]
    drift -= 2 * np.pi * np.round(drift / (2 * np.pi))
    steps = np.cumsum(advance[:, None] + drift, axis=1)
    phase = np.angle(spectrum[:, :1]) + np.concatenate([np.zeros((len(advance), 1)), steps[:, :-1]], axis=1)
    out = magnitude * np.exp(1j * phase)
    _, stretched = istft(out, nperseg=size, noverlap=size - hop)
    return stretched.astype(np.float32)


def augment_stretch(clips, percent=10):
    """Faster or slower with the pitch kept."""
    def make(seed):
        def change(samples, rate):
            up, down = _ratio(np.random.default_rng(seed), percent)
            return _channels(samples, lambda x: time_stretch(x, up / down)), rate
        return change
    return _augmented(clips, "stretch", make)


def augment_pitch(clips, semitones=2):
    """Higher or lower voice, with the length kept."""
    def make(seed):
        def change(samples, rate):
            random = np.random.default_rng(seed)
            ratio = Fraction(2 ** (_sign(random) * random.uniform(semitones / 2, semitones) / 12)).limit_denominator(200)

            def shift(x):
                slowed = time_stretch(x, float(1 / ratio))
                return _exact_length(resample_poly(slowed, ratio.denominator, ratio.numerator), len(x))

            return _channels(samples, shift).astype(np.float32), rate
        return change
    return _augmented(clips, "pitch", make)


def augment_gain(clips, db=6):
    """Louder or quieter, up to `db` dB."""
    def make(seed):
        def change(samples, rate):
            random = np.random.default_rng(seed)
            gain = 10 ** (_sign(random) * random.uniform(db / 3, db) / 20)
            return np.clip(samples * gain, -1, 1).astype(np.float32), rate
        return change
    return _augmented(clips, "gain", make)


def augment_reverb(clips, amount=30):
    """A little room echo: `amount` percent wet."""
    def make(seed):
        def change(samples, rate):
            random = np.random.default_rng(seed)
            length = int(rate * random.uniform(0.2, 0.6))
            decay = np.exp(-6.9 * np.arange(length) / max(length, 1))
            response = random.normal(size=length) * decay
            response /= np.abs(response).sum() + 1e-9

            def room(x):
                wet = fftconvolve(x, response)[:len(x)]
                wet *= (np.sqrt(np.mean(x ** 2)) + 1e-9) / (np.sqrt(np.mean(wet ** 2)) + 1e-9)
                return (1 - amount / 100) * x + amount / 100 * wet

            return np.clip(_channels(samples, room), -1, 1).astype(np.float32), rate
        return change
    return _augmented(clips, "room", make)


# ---------- how the dataset is written ----------

def waveform_arrays(options):
    options["waveform"] = True


def mel_spectrograms(options, bands=64, window=1024, hop=256):
    options["mel"] = {"bands": int(bands), "window": int(window), "hop": int(hop)}


def mfcc_features(options, coefficients=20):
    options["mfcc"] = {"coefficients": int(coefficients)}


def scale_features(options):
    options["scale"] = True


def flac_files(options):
    options["format"] = "flac"


def hdf5_file(options):
    try:
        import h5py  # noqa: F401
    except ImportError:
        raise ValueError("HDF5 needs h5py: pip install -r requirements-extra.txt") from None
    options["hdf5"] = True


def split_files(options, megabytes=256):
    if not 1 <= megabytes <= 2048:
        raise ValueError("part size must be between 1 and 2048 MB")
    options["part_bytes"] = int(megabytes * 1024 * 1024)


# ---------- registry ----------

def _number(name, label, default):
    return {"name": name, "label": label, "type": "number", "default": default}


def _choice(name, label, *choices):
    return {"name": name, "label": label, "type": "choice", "choices": list(choices), "default": choices[0]}


# name -> (function, group, label, description, settings), in the order they run
STEPS = {}
EXPORT_STEPS = {"waveform_arrays", "mel_spectrograms", "mfcc_features", "scale_features", "flac_files",
                "hdf5_file", "split_files"}
# The steps that look at what was measured about each clip.
NEEDS_METRICS = {"conflicting_labels", "cross_split_duplicates", "exact_duplicates", "near_duplicates", "too_short",
                 "too_long", "remove_silent", "mostly_silence", "clipped", "cut_clips"}


def _register(group, function, label, description, *params, name=None):
    STEPS[name or function.__name__] = (function, group, label, description, list(params))


G = "Classes"
_register(G, rename_classes, "Rename or merge classes", "old => new, one per line",
          {"name": "mapping", "label": "old => new", "type": "lines", "default": "", "placeholder": "dog_bark => dog"})
_register(G, remove_unlabelled, "Remove unlabelled", "Clips with no class")
_register(G, drop_small_classes, "Drop small classes", "Too few clips to learn from", _number("minimum", "Minimum clips", 10))

G = "Remove bad clips"
_register(G, conflicting_labels, "Remove label conflicts", "One recording in two classes")
_register(G, cross_split_duplicates, "Remove train/test overlap", "Copies on both sides of the split",
          _number("percent", "Difference allowed % (0-25)", 15))
_register(G, exact_duplicates, "Remove duplicates", "Identical audio, even in different file formats")
_register(G, near_duplicates, "Remove look-alikes", "The same sound re-encoded or re-saved", _number("percent", "Difference allowed % (0-25)", 15))
_register(G, too_short, "Remove too short", "Shorter than a limit", _number("seconds", "Minimum seconds", 0.5))
_register(G, too_long, "Remove too long", "Longer than a limit; use Cut into pieces to keep long recordings", _number("seconds", "Maximum seconds", 30))
_register(G, remove_silent, "Remove silent", "Nothing audible", _number("level", "Peak below (dB)", -60))
_register(G, mostly_silence, "Remove mostly silence", "Little sound among the quiet", _number("percent", "Silence above %", 80))
_register(G, clipped, "Remove distorted", "Samples stuck at full scale", _number("percent", "Clipped samples above %", 0.5))

G = "Fix and clean"
_register(G, to_mono, "Convert to mono", "One channel for every clip")
_register(G, resample, "Resample", "One sample rate for every clip", _number("rate", "Sample rate (Hz)", 16000))
_register(G, highpass, "Remove rumble", "High-pass filter", _number("cutoff", "Cut below (Hz)", 80))
_register(G, remove_hum, "Remove mains hum", "Notch filters at 50 or 60 Hz and harmonics", _choice("mains", "Mains frequency (Hz)", "50", "60"))
_register(G, reduce_noise, "Reduce noise", "Spectral gating; for steady hiss and hum", _number("strength", "Strength", 1.5))
_register(G, trim_silence, "Trim silence", "Cut the quiet start and end",
          _number("top_db", "Quieter than the loudest part by (dB)", 40), _number("margin_ms", "Keep a margin (ms)", 50))
_register(G, normalise_loudness, "Match loudness", "Same perceived loudness (LUFS) for every clip", _number("target", "Target (LUFS)", -23))
_register(G, normalise_peak, "Match peak level", "Loudest sample at the same level", _number("level", "Peak (dB below full scale)", -1))

G = "Shape for training"
_register(G, cut_clips, "Cut into pieces", "Long recordings become several clips; each recording stays in one split",
          _number("seconds", "Piece length (s)", 5), _number("overlap", "Overlap (s)", 0), _number("minimum", "Drop a final piece shorter than (s)", 1))
_register(G, fix_length, "Fixed length", "Pad or crop every clip; needed for array files",
          _number("seconds", "Length (s)", 5), _choice("keep", "When cutting, keep", "start", "middle"))

G = "Dataset"
_register(G, split, "Train / validation / test", "Replaces any existing folder split; recordings stay together",
          _number("validation", "Validation %", 15), _number("test", "Test %", 15))
_register(G, balance, "Balance classes", "Same number of training clips in each class")

G = "Augment (training only)"
_register(G, augment_noise, "Add noisy copies", "Background hiss", _number("snr", "Signal to noise (dB)", 20))
_register(G, augment_shift, "Add time-shifted copies", "Sound starts earlier or later", _number("percent", "Up to %", 20))
_register(G, augment_speed, "Add speed-changed copies", "Faster or slower, pitch moves too", _number("percent", "Percent", 10))
_register(G, augment_stretch, "Add time-stretched copies", "Faster or slower, pitch kept", _number("percent", "Percent", 10))
_register(G, augment_pitch, "Add pitch-shifted copies", "Higher or lower, length kept", _number("semitones", "Up to (semitones)", 2))
_register(G, augment_gain, "Add louder and quieter copies", "Change the volume", _number("db", "Up to (dB)", 6))
_register(G, augment_reverb, "Add echoey copies", "A little room sound", _number("amount", "Echo %", 30))

G = "Export"
_register(G, waveform_arrays, "Waveform arrays", "The samples as an array; clips are padded to the longest")
_register(G, mel_spectrograms, "Mel spectrograms", "Log-mel arrays for audio models",
          _number("bands", "Mel bands", 64), _number("window", "Window (samples)", 1024), _number("hop", "Hop (samples)", 256))
_register(G, mfcc_features, "MFCCs", "Compact features for classic models", _number("coefficients", "Coefficients", 20))
_register(G, scale_features, "Scale features", "Zero mean, unit spread, measured on training clips only")
_register(G, flac_files, "FLAC files", "Smaller lossless files instead of WAV")
_register(G, hdf5_file, "HDF5 file", "dataset.h5 instead of .npz")
_register(G, split_files, "Arrays in parts", "For datasets larger than memory", _number("megabytes", "Part size (MB)", 256))

from engine import audio_more  # noqa: E402  (it builds on the helpers above)

_register("Remove bad clips", audio_more.remove_by_measure, "Remove by quality measure",
          f"{len(audio_more.MEASURES)} measures: noise, hum, clicks, bandwidth, dropouts, stereo faults and more",
          _choice("measure", "Measure", *audio_more.MEASURES), _number("limit", "Limit (0 = standard)", 0))
_register("Fix and clean", audio_more.filter_more, "Filter",
          f"{len(audio_more.FILTERS)} filters: low/band-pass, telephone band, emphasis, boosts, de-ess, A-weighting",
          _choice("method", "Filter", *audio_more.FILTERS), _number("frequency", "Frequency (Hz), where used", 4000))
_register("Fix and clean", audio_more.repair_audio, "Repair",
          f"{len(audio_more.REPAIR_CHOICES)} repairs: clicks, clipped peaks, dropouts, noise, dynamics, harmonic/percussive",
          _choice("method", "Repair", *audio_more.REPAIR_CHOICES), _number("strength", "Strength (0.2-5)", 1))
_register("Shape for training", audio_more.shape_more, "Split or shape",
          f"{len(audio_more.SHAPES)} ways: split on silences, keep the loudest part, loop or pad to a length",
          _choice("method", "How", *audio_more.SHAPES), _number("seconds", "Seconds (length, or longest piece)", 5))
_register("Augment (training only)", audio_more.augment_more, "Add more changed copies",
          f"{len(audio_more.AUGMENTS)} changes: coloured noise, filters, codecs, masking, echo, chorus, mixing clips",
          _choice("method", "Change", *audio_more.AUGMENTS), _number("strength", "Strength (0.2-4)", 1))
_register("Export", audio_more.extra_features, "Other features",
          f"{len(audio_more.audio_features.EXTRA_FEATURES)} more arrays: spectrograms, chroma, contrast, PCEN, tempogram, bands",
          _choice("feature", "Feature", *audio_more.audio_features.EXTRA_FEATURES))
_register("Export", audio_more.feature_table, "Feature table",
          "features.csv: spectral shape, contrast, chroma, MFCC averages and tempo for each clip, for classic models")
EXPORT_STEPS |= {"extra_features", "feature_table"}

RECOMMENDED = ["conflicting_labels", "to_mono", "resample", "exact_duplicates", "remove_silent", "too_short",
               "trim_silence", "normalise_loudness", "fix_length", "split"]
