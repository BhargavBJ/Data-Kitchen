"""More audio steps, each a family of methods to choose from: filters, repairs, quality measures,
shaping and augmentations.

Edits are re-run whenever a clip is rendered, so anything random takes a fixed seed.
"""
import hashlib
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import bilinear_zpk, butter, istft, lfilter, medfilt, resample_poly, sosfiltfilt, stft, welch, wiener, zpk2sos

from engine import audio_features
from engine.audio_core import FRAME_SECONDS, MAX_CLIPS, Edit, classes_of, edited, frame_levels, mono


def _clean(samples):
    return np.clip(np.nan_to_num(samples), -1, 1).astype(np.float32)


def _sos(kind, frequency, rate, order=4):
    """A Butterworth filter, or None when the frequency does not fit this sample rate."""
    nyquist = rate / 2
    if np.ndim(frequency):
        low, high = max(frequency[0], 1.0), min(frequency[1], nyquist * 0.95)
        if not low < high:
            return None
        return butter(order, [low, high], kind, fs=rate, output="sos")
    if not 1 <= frequency < nyquist * 0.95:
        return None
    return butter(order, frequency, kind, fs=rate, output="sos")


def _filtered(samples, sos):
    if sos is None or len(samples) < 64:
        return samples
    return sosfiltfilt(sos, samples, axis=0)


def _a_weighting(rate):
    """The A-weighting curve (how loud people hear each frequency) as a digital filter."""
    poles = [-2 * np.pi * f for f in (20.598997, 20.598997, 107.65265, 737.86223, 12194.217, 12194.217)]
    zeros, gain = [0, 0, 0, 0], (2 * np.pi * 12194.217) ** 2 * 10 ** (1.9997 / 20)
    z, p, k = bilinear_zpk(zeros, poles, gain, rate)
    return zpk2sos(z, p, k)


def _de_ess(x, rate, frequency):
    sos = _sos("highpass", max(frequency, 3000), rate)
    if sos is None or len(x) < 256:
        return x
    high = sosfiltfilt(sos, x)
    envelope = np.sqrt(uniform_filter1d(high ** 2, max(1, int(rate * 0.01))))
    limit = 2 * np.median(envelope) + 1e-9
    gain = np.minimum(1, limit / (envelope + 1e-12))
    return x - high + high * gain


# name -> function(x, rate, frequency) on one channel
FILTERS = {
    "low-pass (cut above)": lambda x, r, f: _filtered(x, _sos("lowpass", f, r)),
    "band-pass (keep an octave each side)": lambda x, r, f: _filtered(x, _sos("bandpass", (f / 2, f * 2), r)),
    "band-stop (remove a band around)": lambda x, r, f: _filtered(x, _sos("bandstop", (f / 1.2, f * 1.2), r)),
    "telephone band (300-3400 Hz)": lambda x, r, f: _filtered(x, _sos("bandpass", (300, 3400), r)),
    "speech band (80-8000 Hz)": lambda x, r, f: _filtered(x, _sos("bandpass", (80, 8000), r)),
    "remove DC offset": lambda x, r, f: x - x.mean(),
    "pre-emphasis (lift the highs)": lambda x, r, f: lfilter([1, -0.97], [1], x),
    "de-emphasis (undo pre-emphasis)": lambda x, r, f: lfilter([1 - 0.97], [1, -0.97], x),
    "bass boost below (+6 dB)": lambda x, r, f: x + _filtered(x, _sos("lowpass", f, r, 2)) * (10 ** (6 / 20) - 1),
    "treble boost above (+6 dB)": lambda x, r, f: x + _filtered(x, _sos("highpass", f, r, 2)) * (10 ** (6 / 20) - 1),
    "de-ess (tame harsh highs above)": _de_ess,
    "A-weighting (as people hear it)": lambda x, r, f: sosfiltfilt(_a_weighting(r), x) if len(x) > 64 else x,
    "Wiener filter (smooth steady noise)": lambda x, r, f: wiener(x, 5) if len(x) > 10 else x,
}


def filter_more(clips, method="low-pass (cut above)", frequency=4000):
    """One filter for every clip. The frequency is used by the filters that name one."""
    if method not in FILTERS:
        raise ValueError(f"unknown filter: {method}")
    if not 20 <= frequency <= 96000:
        raise ValueError("the frequency must be between 20 and 96000 Hz")
    function = FILTERS[method]
    peak_safe = method in ("bass boost below (+6 dB)", "treble boost above (+6 dB)", "pre-emphasis (lift the highs)",
                           "de-emphasis (undo pre-emphasis)")

    def change(samples, rate):
        out = _channels(samples.astype(np.float64), lambda x: function(x, rate, frequency))
        if peak_safe:  # a boost must not push the loudest sample past full scale
            peak = float(np.abs(out).max()) if len(out) else 0
            if peak > 0.99:
                out = out * 0.99 / peak
        return _clean(out), rate

    return edited(clips, change)


# ---------- repairs ----------

def _click_mask(x, rate, factor):
    """Samples that jump far from their neighbours compared with the sound around them (20 ms)."""
    smooth = medfilt(x, 7)
    residual = np.abs(x - smooth)
    around = uniform_filter1d(residual, max(8, int(rate * 0.02))) + 1e-6
    return smooth, (residual > factor * around) & (residual > 0.02)


def _declick(x, rate, strength):
    if len(x) < 64:
        return x
    _, clicks = _click_mask(x, rate, 10 / strength)
    if not clicks.any():
        return x
    clicks = np.convolve(clicks, np.ones(3), "same") > 0  # and the samples either side
    good = np.flatnonzero(~clicks)
    out = x.copy()
    out[clicks] = np.interp(np.flatnonzero(clicks), good, x[good])
    return out


def _runs(mask):
    """(start, end) of each run of True."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _declip(x, rate, strength):
    peak = float(np.abs(x).max()) if len(x) else 0
    if peak < 1e-4:
        return x
    stuck = np.abs(x) >= peak * 0.995
    if stuck.mean() < 0.0005:  # nothing is clipped
        return x
    out = x.astype(np.float64).copy()
    for start, end in _runs(stuck):
        if end - start > int(rate * 0.01):  # too long to guess what was there
            continue
        before = np.arange(max(0, start - 6), start)
        after = np.arange(end, min(len(x), end + 6))
        known = np.concatenate([before, after])
        if len(before) < 2 or len(after) < 2:
            continue
        out[start:end] = CubicSpline(known, out[known])(np.arange(start, end))
    top = np.abs(out).max()
    return out * (0.99 / top) if top > 0.99 else out


def _fill_gaps(x, rate, strength):
    """Runs of exact zeros between sounds (dropouts) are bridged by a straight line."""
    zero = x == 0
    out = x.astype(np.float64).copy()
    longest = int(rate * 0.05 * strength)
    for start, end in _runs(zero):
        if start == 0 or end == len(x) or end - start < max(4, int(rate * 0.001)) or end - start > longest:
            continue
        out[start:end] = np.linspace(out[start - 1], out[end], end - start + 2)[1:-1]
    return out


def _spectrum(x, rate):
    size = 1024 if len(x) >= 8192 else 256
    return size, stft(x, rate, nperseg=size, noverlap=size * 3 // 4)[2]


def _back(spectrum, x, rate, size):
    _, out = istft(spectrum, rate, nperseg=size, noverlap=size * 3 // 4)
    return np.pad(out, (0, max(0, len(x) - len(out))))[:len(x)]


def _noise_profile(magnitude):
    energy = magnitude.sum(axis=0)
    return magnitude[:, energy <= np.percentile(energy, 10)].mean(axis=1, keepdims=True)


def _subtract(x, rate, strength):
    if len(x) < 2048:
        return x
    size, spectrum = _spectrum(x, rate)
    magnitude = np.abs(spectrum)
    cleaned = np.maximum(magnitude - strength * _noise_profile(magnitude), 0.05 * magnitude)
    return _back(spectrum * cleaned / (magnitude + 1e-12), x, rate, size)


def _wiener_spectral(x, rate, strength):
    if len(x) < 2048:
        return x
    size, spectrum = _spectrum(x, rate)
    power = np.abs(spectrum) ** 2
    noise = _noise_profile(np.abs(spectrum)) ** 2
    gain = np.maximum(1 - strength * noise / (power + 1e-12), 0.1)
    return _back(spectrum * gain, x, rate, size)


def _envelope_db(x, rate, seconds=0.01):
    return 10 * np.log10(uniform_filter1d(x.astype(np.float64) ** 2, max(1, int(rate * seconds))) + 1e-12)


def _gate(x, rate, strength):
    level = _envelope_db(x, rate, 0.02)
    floor = np.percentile(level, 10)
    shut = level < floor + 6 * strength
    gain = uniform_filter1d(np.where(shut, 0.01, 1.0), max(1, int(rate * 0.01)))
    return x * gain


def _compress(x, rate, strength):
    level = _envelope_db(x, rate)
    top = level.max()
    threshold, ratio = top - 20, 1 + 3 * strength
    over = np.maximum(level - threshold, 0)
    out = x * 10 ** (-(over - over / ratio) / 20)
    peak, before = np.abs(out).max(), np.abs(x).max()
    return out * (before / peak) if peak > 0 else out


def _expand(x, rate, strength):
    level = _envelope_db(x, rate)
    threshold = level.max() - 20
    under = np.maximum(threshold - level, 0)
    return x * 10 ** (-under * strength / 20)


def _limit(x, rate, strength):
    ceiling = 10 ** (-3 * strength / 20)
    return np.tanh(x / ceiling) * ceiling


def _separate(x, rate, part):
    if len(x) < 4096:
        return x
    size, spectrum = _spectrum(x, rate)
    magnitude = np.abs(spectrum)
    along_time = median_filter(magnitude, size=(1, 17))
    along_frequency = median_filter(magnitude, size=(17, 1))
    keep = along_time if part == "harmonic" else along_frequency
    mask = keep ** 2 / (along_time ** 2 + along_frequency ** 2 + 1e-12)
    return _back(spectrum * mask, x, rate, size)


def _level_rider(x, rate, strength):
    """Automatic gain: quiet and loud passages are brought towards the same level."""
    level = _envelope_db(x, rate, 0.4)
    target = np.percentile(level, 90)
    change = np.clip((target - level) * min(strength, 1), -20, 20)
    change[level < target - 45] = 0  # do not lift silence
    out = x * 10 ** (change / 20)
    peak = np.abs(out).max()
    return out * 0.99 / peak if peak > 0.99 else out


def _fade(x, rate, strength):
    length = min(len(x) // 2, int(rate * 0.05 * strength))
    if length < 2:
        return x
    ramp = np.linspace(0, 1, length)
    out = x.astype(np.float64).copy()
    out[:length] *= ramp
    out[-length:] *= ramp[::-1]
    return out


# name -> function(x, rate, strength) on one channel
REPAIRS = {
    "remove clicks and pops": _declick,
    "repair clipped peaks": _declip,
    "bridge short dropouts": _fill_gaps,
    "spectral subtraction (steady noise)": _subtract,
    "spectral Wiener filter (steady noise)": _wiener_spectral,
    "noise gate (silence between sounds)": _gate,
    "compress dynamics (even out loud and quiet)": _compress,
    "expand dynamics (push down quiet parts)": _expand,
    "soft limiter (round off peaks)": _limit,
    "keep the tonal part (harmonic)": lambda x, r, s: _separate(x, r, "harmonic"),
    "keep the hits (percussive)": lambda x, r, s: _separate(x, r, "percussive"),
    "automatic level (ride the gain)": _level_rider,
    "fade in and out": _fade,
}


def _remove_centre(samples):
    """Stereo only: what is the same in both channels, usually the voice, cancels out."""
    if samples.ndim == 1 or samples.shape[1] < 2:
        return samples
    side = (samples[:, 0] - samples[:, 1]) / 2
    return np.stack([side, -side], axis=1)


def repair_audio(clips, method="remove clicks and pops", strength=1.0):
    if method not in REPAIRS and method != "remove the centre (stereo vocals)":
        raise ValueError(f"unknown repair: {method}")
    if not 0.2 <= strength <= 5:
        raise ValueError("strength must be between 0.2 and 5")

    def change(samples, rate):
        if method == "remove the centre (stereo vocals)":
            return _clean(_remove_centre(samples.astype(np.float64))), rate
        return _clean(_channels(samples.astype(np.float64), lambda x: REPAIRS[method](x, rate, strength))), rate

    return edited(clips, change)


REPAIR_CHOICES = list(REPAIRS) + ["remove the centre (stereo vocals)"]


# ---------- quality measures ----------

def _levels(samples, rate):
    return frame_levels(mono(samples), rate)


def _crest(samples, rate):
    flat = mono(samples).astype(np.float64)
    rms = np.sqrt(np.mean(flat ** 2)) + 1e-12
    return float(20 * np.log10(np.abs(flat).max() / rms + 1e-12))


def _snr(samples, rate):
    levels = _levels(samples, rate)
    return float(np.percentile(levels, 95) - np.percentile(levels, 10))


def _flatness(samples, rate):
    flat = mono(samples).astype(np.float64)
    if len(flat) < 512:
        return 0.0
    _, power = welch(flat, rate, nperseg=512)
    power = power[1:] + 1e-20
    return float(np.exp(np.mean(np.log(power))) / np.mean(power))


def _bandwidth(samples, rate):
    """Highest frequency (kHz) still within 60 dB of the strongest: a file saved from a low sample rate
    or a phone line has nothing above its old limit."""
    flat = mono(samples).astype(np.float64)
    if len(flat) < 512 or not np.any(flat):
        return rate / 2000
    frequencies, power = welch(flat, rate, nperseg=1024 if len(flat) >= 1024 else 512)
    level = 10 * np.log10(power + 1e-30)
    alive = np.flatnonzero(level > level.max() - 60)
    return float(frequencies[alive[-1]] / 1000)


def _zcr(samples, rate):
    flat = mono(samples)
    return float(np.mean(np.abs(np.diff(np.signbit(flat))))) if len(flat) > 1 else 0.0


def _dropouts(samples, rate):
    flat = mono(samples)
    inside = np.flatnonzero(flat != 0)
    if len(inside) < 2:
        return 0.0
    middle = flat[inside[0]:inside[-1] + 1] == 0
    # A dropout is a short hole (1-200 ms); longer stretches of digital silence are edited pauses.
    gaps = [end - start for start, end in _runs(middle) if max(4, int(rate * 0.001)) <= end - start <= rate * 0.2]
    return 100 * sum(gaps) / len(flat)


def _clicks(samples, rate):
    flat = mono(samples).astype(np.float64)
    if len(flat) < 64:
        return 0.0
    _, found = _click_mask(flat, rate, 12)
    return len(_runs(found)) / (len(flat) / rate)


def _hum(samples, rate):
    flat = mono(samples).astype(np.float64)
    if len(flat) < rate // 2:
        return 0.0
    frequencies, power = welch(flat, rate, nperseg=min(len(flat), rate))
    total = power.sum() + 1e-20
    best = 0.0
    for base in (50, 60):
        near = np.zeros(len(frequencies), bool)
        for harmonic in range(1, 4):
            near |= np.abs(frequencies - base * harmonic) <= 2
        best = max(best, power[near].sum() / total)
    return 100 * best


def _imbalance(samples, rate):
    if samples.ndim == 1 or samples.shape[1] < 2:
        return 0.0
    left, right = (20 * np.log10(np.sqrt(np.mean(samples[:, c].astype(np.float64) ** 2)) + 1e-10) for c in (0, 1))
    return float(abs(left - right))


def _correlation(samples, rate):
    if samples.ndim == 1 or samples.shape[1] < 2 or len(samples) < 2:
        return 1.0
    left, right = samples[:, 0].astype(np.float64), samples[:, 1].astype(np.float64)
    if left.std() < 1e-9 or right.std() < 1e-9:
        return 1.0
    return float(np.corrcoef(left, right)[0, 1])


def _voiced(samples, rate):
    """Percent of 40 ms frames with a clear pitch between 60 and 400 Hz."""
    flat = mono(samples).astype(np.float64)
    size = int(rate * 0.04)
    count = len(flat) // size
    if count == 0:
        return 0.0
    frames = flat[:count * size].reshape(count, size)
    frames = frames - frames.mean(axis=1, keepdims=True)
    loud = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-10) > -45
    spectrum = np.fft.rfft(frames, n=2 * size, axis=1)
    autocorrelation = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, :size]
    low, high = int(rate / 400), min(int(rate / 60), size - 1)
    peaks = autocorrelation[:, low:high + 1].max(axis=1) / (autocorrelation[:, 0] + 1e-12)
    return float(100 * np.mean(loud & (peaks > 0.5)))


def _bits(samples, rate):
    quantised = np.round(np.clip(mono(samples), -1, 1) * 32767).astype(np.int32)
    return float(np.log2(max(len(np.unique(quantised)), 1)))


def _stuck(samples, rate):
    flat = mono(samples)
    if len(flat) < 2:
        return 0.0
    same = (np.diff(flat) == 0) & (flat[1:] != 0)
    return float(100 * same.mean())


def _longest_gap(samples, rate):
    levels = _levels(samples, rate)
    quiet = levels < max(-60.0, levels.max() - 45)
    inside = np.flatnonzero(~quiet)
    if len(inside) < 2:
        return 0.0
    runs = [end - start for start, end in _runs(quiet[inside[0]:inside[-1] + 1])]
    return max(runs, default=0) * FRAME_SECONDS


# name -> (function(samples, rate), "below" or "above", standard limit, what the limit is in)
MEASURES = {
    "too quiet (average level below, dB)": (lambda s, r: float(20 * np.log10(np.sqrt(np.mean(mono(s).astype(np.float64) ** 2)) + 1e-10)), "below", -45, "dB"),
    "flat dynamics (crest factor below, dB)": (_crest, "below", 4, "dB"),
    "low signal to noise (below, dB; steady sounds like rain score low)": (_snr, "below", 6, "dB"),
    "DC offset (above)": (lambda s, r: float(abs(np.mean(mono(s)))), "above", 0.05, ""),
    "noise-like (spectral flatness above; also rain, wind, static)": (_flatness, "above", 0.5, ""),
    "low bandwidth (content stops below, kHz)": (_bandwidth, "below", 5, "kHz"),
    "hiss (zero-crossing rate above)": (_zcr, "above", 0.4, ""),
    "dropouts (short digital gaps above, %)": (_dropouts, "above", 1, "%"),
    "clicks and pops (per second above; also typing, crackling)": (_clicks, "above", 10, "a second"),
    "mains hum (energy at 50/60 Hz above, %)": (_hum, "above", 20, "%"),
    "stereo imbalance (above, dB)": (_imbalance, "above", 6, "dB"),
    "out-of-phase stereo (correlation below)": (_correlation, "below", -0.3, ""),
    "little voiced speech (below, %; for speech datasets)": (_voiced, "below", 5, "%"),
    "low bit depth (bits below)": (_bits, "below", 9, "bits"),
    "stuck samples (repeated values above, %)": (_stuck, "above", 20, "%"),
    "long silence inside (above, seconds)": (_longest_gap, "above", 3, "s"),
    "low sample rate (below, Hz)": (lambda s, r: float(r), "below", 16000, "Hz"),
}


def _render_all(clips, function):
    def one(clip):
        try:
            return function(*clip.render())
        except Exception:  # unreadable clips are reported by the final measuring pass
            return None

    with ThreadPoolExecutor() as pool:
        return list(pool.map(one, clips))


def remove_by_measure(clips, measure="too quiet (average level below, dB)", limit=0):
    """Remove clips past a limit on one measure. A limit of 0 uses the measure's standard limit."""
    if measure not in MEASURES:
        raise ValueError(f"unknown measure: {measure}")
    function, side, standard, unit = MEASURES[measure]
    limit = standard if limit == 0 else limit
    values = _render_all(clips, function)
    bad = [value is not None and (value < limit if side == "below" else value > limit) for value in values]
    if clips and all(bad):
        found = [v for v in values if v is not None]
        raise ValueError(f"every clip is past the limit (they measure {min(found):.3g} to {max(found):.3g} {unit}); "
                         "choose a looser limit")
    kept, gone = [], []
    for clip, value, bad in zip(clips, values, bad):
        if bad:
            gone.append((clip, f"{measure.split(' (')[0].capitalize()}: {value:.3g} {unit}".rstrip()))
        else:
            kept.append(clip)
    return kept, gone


# ---------- shaping ----------

def _quiet_cuts(samples, rate, longest):
    """(start, end) seconds of each stretch of sound between silences of at least 0.3 s."""
    levels = _levels(samples, rate)
    if levels.max() < -70:
        return []
    loud = levels >= max(-60.0, levels.max() - 40)
    pieces, gap = [], int(0.3 / FRAME_SECONDS)
    start = None
    quiet_run = 0
    for n, on in enumerate(loud):
        if on:
            if start is None:
                start = n
            quiet_run = 0
        elif start is not None:
            quiet_run += 1
            if quiet_run >= gap:
                pieces.append((start, n - quiet_run + 1))
                start, quiet_run = None, 0
    if start is not None:
        pieces.append((start, len(loud) - quiet_run))
    out = []
    for first, last in pieces:
        begin, end = max(0, first - 2) * FRAME_SECONDS, min(len(loud), last + 2) * FRAME_SECONDS
        if end - begin < 0.2:
            continue
        while end - begin > longest + 1e-9:
            out.append((begin, begin + longest))
            begin += longest
        if end - begin >= 0.2:
            out.append((begin, end))
    return out


def _loudest_start(samples, rate, wanted):
    energy = np.square(mono(samples).astype(np.float64))
    if len(energy) <= wanted:
        return 0
    running = np.concatenate([[0.0], np.cumsum(energy)])
    windowed = running[wanted:] - running[:-wanted]  # energy of every window of the wanted length
    return int(np.argmax(windowed))


def _pad(samples, before, after, mode="constant"):
    return np.pad(samples, [(before, after)] + [(0, 0)] * (samples.ndim - 1), mode=mode)


def _shaped(method, seconds):
    def change(samples, rate):
        wanted = max(1, round(seconds * rate))
        if method == "keep the loudest part":
            if len(samples) <= wanted:
                return samples, rate
            start = _loudest_start(samples, rate, wanted)
            return samples[start:start + wanted], rate
        if method == "centre on the loudest moment":
            peak = int(np.argmax(np.abs(mono(samples)))) if len(samples) else 0
            start = peak - wanted // 2
            padded = _pad(samples, max(0, -start), max(0, start + wanted - len(samples)))
            start = max(0, start)
            return padded[start:start + wanted], rate
        if method == "loop short clips to length":
            if len(samples) == 0 or len(samples) >= wanted:
                return samples, rate
            repeats = -(-wanted // len(samples))
            return np.concatenate([samples] * repeats)[:wanted], rate
        if method == "pad both sides to length":
            if len(samples) >= wanted:
                return samples, rate
            extra = wanted - len(samples)
            return _pad(samples, extra // 2, extra - extra // 2), rate
        if method == "pad by reflecting to length":
            if len(samples) >= wanted or len(samples) < 2:
                return samples, rate
            out = samples
            while len(out) < wanted:
                out = _pad(out, 0, min(wanted - len(out), len(out) - 1), "reflect")
            return out, rate
        raise ValueError(f"unknown shape: {method}")
    return change


SHAPES = ["split on silences", "keep the loudest part", "centre on the loudest moment", "loop short clips to length",
          "pad both sides to length", "pad by reflecting to length"]


def shape_more(clips, method="split on silences", seconds=5):
    """Seconds is the length to keep or reach; for splitting on silences it is the longest piece."""
    if method not in SHAPES:
        raise ValueError(f"unknown shape: {method}")
    if not 0.1 <= seconds <= 3600:
        raise ValueError("the length must be between 0.1 and 3600 seconds")
    if method != "split on silences":
        return edited(clips, _shaped(method, seconds))
    cuts = _render_all(clips, lambda samples, rate: _quiet_cuts(samples, rate, seconds))
    out = []
    for clip, pieces in zip(clips, cuts):
        if not pieces or len(pieces) == 1 and pieces[0][0] < 0.06 and abs(pieces[0][1] - clip.facts().get("seconds", 0)) < 0.06:
            out.append(clip)
            continue
        path = Path(clip.name)
        for number, (first, last) in enumerate(pieces, 1):
            def cut(samples, rate, first=first, last=last):
                return samples[round(first * rate):round(last * rate)], rate
            out.append(replace(clip, name=f"{path.stem}_part{number:03d}{path.suffix}", group=clip.recording(),
                               edits=clip.edits + (Edit(cut),), metrics=None))
        if len(out) > MAX_CLIPS * 3:
            raise ValueError("splitting would create too many clips")
    return out, []


# ---------- more augmentation (training clips only) ----------

def _copies(clips, suffix, make):
    """Like the other augmentations: one changed copy of each original training clip.

    `make(seed, clip, partners)` returns the change; `partners` are the other original training clips.
    """
    originals = [c for c in clips if not c.augmented and c.split in ("", "train")]
    made = []
    for clip in originals:
        seed = int(hashlib.md5(f"{clip.where or clip.name}|{clip.name}|{suffix}".encode()).hexdigest()[:8], 16)
        change = make(seed, clip, originals)
        if change is None:
            continue
        path = Path(clip.name)
        made.append(replace(clip, name=f"{path.stem}_{suffix}{path.suffix}", edits=clip.edits + (Edit(change),),
                            metrics=None, augmented=True, group=clip.recording()))
    if len(clips) + len(made) > MAX_CLIPS * 3:
        raise ValueError("augmentation would create too many clips")
    return clips + made, []


def _coloured(random, shape, exponent):
    """Noise whose power falls as 1/f^exponent: 1 is pink, 2 is brown."""
    n = shape[0]
    white = random.normal(size=shape)
    spectrum = np.fft.rfft(white, axis=0)
    scale = np.maximum(np.fft.rfftfreq(n), 1 / max(n, 1)) ** (-exponent / 2)
    coloured = np.fft.irfft(spectrum * (scale if white.ndim == 1 else scale[:, None]), n=n, axis=0)
    return coloured / (coloured.std() + 1e-12)


def _with_noise(exponent, snr):
    def make(seed, clip, partners):
        def change(samples, rate):
            noise = _coloured(np.random.default_rng(seed), samples.shape, exponent)
            power = float(np.mean(samples.astype(np.float64) ** 2))
            return _clean(samples + noise * math.sqrt(power / 10 ** (snr / 10))), rate
        return change
    return make


def _per_channel(function):
    """make() for a change that only needs (x, rate, random) on each channel."""
    def make(seed, clip, partners):
        def change(samples, rate):
            random = np.random.default_rng(seed)
            return _clean(_channels(samples.astype(np.float64), lambda x: function(x, rate, random))), rate
        return change
    return make


def _random_eq(x, rate, random, strength):
    n = len(x)
    if n < 64:
        return x
    frequencies = np.fft.rfftfreq(n, 1 / rate)
    gain_db = np.zeros(len(frequencies))
    for _ in range(3):
        centre = np.exp(random.uniform(np.log(100), np.log(rate / 2 * 0.9)))
        width = random.uniform(0.3, 1.0)
        gain_db += random.uniform(-6, 6) * strength * np.exp(-0.5 * (np.log2((frequencies + 1) / centre) / width) ** 2)
    return np.fft.irfft(np.fft.rfft(x) * 10 ** (gain_db / 20), n=n)


def _mask_time(x, rate, random, strength):
    out = x.copy()
    for _ in range(2):
        length = int(len(x) * random.uniform(0.02, 0.1) * strength)
        start = random.integers(0, max(1, len(x) - length))
        out[start:start + length] = 0
    return out


def _mask_frequency(x, rate, random, strength):
    centre = np.exp(random.uniform(np.log(200), np.log(rate / 2 * 0.7)))
    width = 1 + 0.25 * strength
    return _filtered(x, _sos("bandstop", (centre / width, centre * width), rate))


def _dropouts_in(x, rate, random, strength):
    out = x.copy()
    for _ in range(max(1, int(4 * strength))):
        length = int(rate * random.uniform(0.02, 0.05))
        start = random.integers(0, max(1, len(x) - length))
        out[start:start + length] = 0
    return out


def _low_rate(x, rate, random, strength):
    divisor = int(random.choice([2, 3, 4])) if strength >= 1 else 2
    if len(x) < divisor * 16:
        return x
    return _exact_length(resample_poly(resample_poly(x, 1, divisor), divisor, 1), len(x))


def _mu_law(x, rate, random, strength):
    levels = max(4, int(256 / strength))
    mu = levels - 1
    squashed = np.sign(x) * np.log1p(mu * np.abs(np.clip(x, -1, 1))) / np.log1p(mu)
    squashed = np.round((squashed + 1) / 2 * mu) / mu * 2 - 1
    return np.sign(squashed) * ((1 + mu) ** np.abs(squashed) - 1) / mu


def _tremolo(x, rate, random, strength):
    t = np.arange(len(x)) / rate
    depth = min(0.9, 0.3 * strength)
    return x * (1 - depth / 2 + depth / 2 * np.sin(2 * np.pi * random.uniform(4, 8) * t + random.uniform(0, 6)))


def _echo(x, rate, random, strength):
    delay = int(rate * random.uniform(0.08, 0.25))
    out = x.copy()
    if delay < len(x):
        out[delay:] += min(0.8, 0.4 * strength) * x[:-delay]
    return out


def _chorus(x, rate, random, strength):
    t = np.arange(len(x))
    delay = rate * (0.02 + 0.005 * strength * np.sin(2 * np.pi * random.uniform(0.5, 2) * t / rate))
    positions = np.clip(t - delay, 0, len(x) - 1)
    return 0.7 * x + 0.5 * np.interp(positions, t, x)


def _volume_ride(x, rate, random, strength):
    points = max(2, int(len(x) / rate * 2) + 2)
    curve = np.interp(np.arange(len(x)), np.linspace(0, len(x) - 1, points), random.uniform(-6, 6, points) * strength)
    return x * 10 ** (curve / 20)


def _crop_pad(x, rate, random, strength):
    keep = int(len(x) * random.uniform(max(0.5, 1 - 0.2 * strength), 0.95))
    if keep < 2:
        return x
    start = random.integers(0, len(x) - keep + 1)
    before = random.integers(0, len(x) - keep + 1)
    return np.concatenate([np.zeros(before), x[start:start + keep], np.zeros(len(x) - keep - before)])


def _random_fade(x, rate, random, strength):
    out = x.copy()
    length = min(len(x) // 2, int(len(x) * random.uniform(0.05, 0.25) * strength))
    if length > 1:
        out[:length] *= np.linspace(0, 1, length)
        out[-length:] *= np.linspace(1, 0, length)
    return out


def _mixed(same_class, weight):
    """Blend each clip with another training clip, of the same class or of a different one."""
    def make(seed, clip, partners):
        mine = set(classes_of(clip))
        pool = [p for p in partners if p is not clip and (set(classes_of(p)) == mine if same_class else not (set(classes_of(p)) & mine))]
        if not pool or (not mine and not same_class):
            return None
        other = pool[seed % len(pool)]

        def change(samples, rate):
            extra, extra_rate = other.render()
            if extra_rate != rate:
                divisor = math.gcd(rate, extra_rate)
                extra = _channels(extra, lambda x: resample_poly(x, rate // divisor, extra_rate // divisor))
            if samples.ndim == 1:
                extra = mono(extra)
            elif extra.ndim == 1:
                extra = np.repeat(extra[:, None], samples.shape[1], axis=1)
            else:
                extra = extra[:, :samples.shape[1]] if extra.shape[1] >= samples.shape[1] else np.repeat(mono(extra)[:, None], samples.shape[1], axis=1)
            if len(extra) == 0:
                return samples, rate
            extra = np.resize(extra, samples.shape) if len(extra) < len(samples) else extra[:len(samples)]
            mine_level = np.sqrt(np.mean(samples.astype(np.float64) ** 2)) + 1e-9
            other_level = np.sqrt(np.mean(extra.astype(np.float64) ** 2)) + 1e-9
            return _clean((1 - weight) * samples + weight * extra * mine_level / other_level), rate
        return change
    return make


def augment_choices(strength):
    s = strength
    return {
        "pink noise": _with_noise(1, 20 / s),
        "brown noise (rumble)": _with_noise(2, 20 / s),
        "muffled (low-pass)": _per_channel(lambda x, r, g: _filtered(x, _sos("lowpass", g.uniform(1500, 4000) / s, r))),
        "thin (high-pass)": _per_channel(lambda x, r, g: _filtered(x, _sos("highpass", g.uniform(300, 800) * s, r))),
        "telephone band": _per_channel(lambda x, r, g: _filtered(x, _sos("bandpass", (300, 3400), r))),
        "random equaliser": _per_channel(lambda x, r, g: _random_eq(x, r, g, s)),
        "distortion (soft clipping)": _per_channel(lambda x, r, g: np.tanh(x * (2 + 4 * s)) / np.tanh(2 + 4 * s)),
        "bit crushing": _per_channel(lambda x, r, g: np.round(x * 2 ** max(2, 8 - 2 * s)) / 2 ** max(2, 8 - 2 * s)),
        "lower sample rate": _per_channel(lambda x, r, g: _low_rate(x, r, g, s)),
        "mu-law codec artefacts": _per_channel(lambda x, r, g: _mu_law(x, r, g, s)),
        "time masking (silent spans)": _per_channel(lambda x, r, g: _mask_time(x, r, g, s)),
        "frequency masking (missing band)": _per_channel(lambda x, r, g: _mask_frequency(x, r, g, s)),
        "short dropouts": _per_channel(lambda x, r, g: _dropouts_in(x, r, g, s)),
        "reversed": _per_channel(lambda x, r, g: x[::-1]),
        "inverted polarity": _per_channel(lambda x, r, g: -x),
        "tremolo (wobbling volume)": _per_channel(lambda x, r, g: _tremolo(x, r, g, s)),
        "echo": _per_channel(lambda x, r, g: _echo(x, r, g, s)),
        "chorus": _per_channel(lambda x, r, g: _chorus(x, r, g, s)),
        "volume rides": _per_channel(lambda x, r, g: _volume_ride(x, r, g, s)),
        "random crop and pad": _per_channel(lambda x, r, g: _crop_pad(x, r, g, s)),
        "random fades": _per_channel(lambda x, r, g: _random_fade(x, r, g, s)),
        "slowed then sped (pitch wobble)": _per_channel(lambda x, r, g: _exact_length(time_stretch(x, g.uniform(0.9, 1.1)), len(x))),
        "mix with a clip of the same class": _mixed(True, min(0.5, 0.3 * s)),
        "background from another class": _mixed(False, min(0.4, 0.15 * s)),
    }


AUGMENTS = list(augment_choices(1.0))


def augment_more(clips, method="pink noise", strength=1.0):
    if method not in AUGMENTS:
        raise ValueError(f"unknown augmentation: {method}")
    if not 0.2 <= strength <= 4:
        raise ValueError("strength must be between 0.2 and 4")
    suffix = "".join(ch for ch in method.split(" (")[0].lower().replace(" ", "-") if ch.isalnum() or ch == "-")
    return _copies(clips, suffix, augment_choices(strength)[method])


# ---------- more export features ----------

def extra_features(options, feature="chroma (12 pitch classes)"):
    if feature not in audio_features.EXTRA_FEATURES:
        raise ValueError(f"unknown feature: {feature}")
    options["extra"] = feature


def feature_table(options):
    options["table"] = True


# Imported last: audio_steps registers the steps above, so whichever module is imported first, both finish.
from engine.audio_steps import _channels, _exact_length, time_stretch  # noqa: E402
