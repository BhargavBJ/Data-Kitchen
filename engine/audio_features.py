"""Spectrogram features for training: log-mel spectrograms and MFCCs, written with numpy and scipy only."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import dct

SILENCE = float(np.log(1e-6))  # what a silent frame looks like in a log-mel spectrogram
_banks = {}


def _mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(rate, n_fft, bands):
    """Triangular filters, shape (bands, n_fft // 2 + 1)."""
    key = (rate, n_fft, bands)
    if key not in _banks:
        points = _hz(np.linspace(_mel(0), _mel(rate / 2), bands + 2))
        frequencies = np.linspace(0, rate / 2, n_fft // 2 + 1)
        bank = np.zeros((bands, len(frequencies)))
        for n in range(bands):
            low, middle, high = points[n:n + 3]
            rising = (frequencies - low) / max(middle - low, 1e-9)
            falling = (high - frequencies) / max(high - middle, 1e-9)
            bank[n] = np.maximum(0, np.minimum(rising, falling))
        _banks[key] = bank
    return _banks[key]


def log_mel(samples, rate, bands=64, window=1024, hop=256):
    """Natural-log mel energies, shape (bands, frames). A clip shorter than a window is padded."""
    if bands < 1 or window < 64 or hop < 1 or hop > window:
        raise ValueError("choose a window of at least 64 samples and a hop no larger than it")
    x = np.pad(samples.astype(np.float32), (window // 2, window // 2), mode="constant")
    if len(x) < window:
        x = np.pad(x, (0, window - len(x)))
    frames = sliding_window_view(x, window)[::hop] * np.hanning(window).astype(np.float32)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return np.log(mel_filterbank(rate, window, bands) @ power.T + 1e-6).astype(np.float32)


def mfcc(samples, rate, coefficients=20, bands=64, window=1024, hop=256):
    """Mel-frequency cepstral coefficients, shape (coefficients, frames)."""
    if not 1 <= coefficients <= bands:
        raise ValueError("the number of coefficients must be between 1 and the number of mel bands")
    spectrum = 10 * log_mel(samples, rate, bands, window, hop) / np.log(10)  # dB, as MFCCs are usually defined
    return dct(spectrum, type=2, axis=0, norm="ortho")[:coefficients].astype(np.float32)


# ---------- more features: every one is (rows, frames) on the same frames as the log-mel spectrogram ----------

def power_frames(samples, window=1024, hop=256):
    """Power spectrum of each frame, shape (window // 2 + 1, frames)."""
    x = np.pad(samples.astype(np.float32), (window // 2, window // 2), mode="constant")
    if len(x) < window:
        x = np.pad(x, (0, window - len(x)))
    frames = sliding_window_view(x, window)[::hop] * np.hanning(window).astype(np.float32)
    return (np.abs(np.fft.rfft(frames, axis=1)) ** 2).T


def _triangles(points, frequencies):
    bank = np.zeros((len(points) - 2, len(frequencies)))
    for n in range(len(points) - 2):
        low, middle, high = points[n:n + 3]
        rising = (frequencies - low) / max(middle - low, 1e-9)
        falling = (high - frequencies) / max(high - middle, 1e-9)
        bank[n] = np.maximum(0, np.minimum(rising, falling))
    empty = bank.sum(axis=1) == 0  # a band narrower than one frequency bin takes its nearest bin
    for n in np.flatnonzero(empty):
        bank[n, np.abs(frequencies - points[n + 1]).argmin()] = 1
    return bank


def _bank(kind, rate, window):
    key = (kind, rate, window)
    if key not in _banks:
        frequencies = np.linspace(0, rate / 2, window // 2 + 1)
        top = rate / 2
        if kind == "log":      # 12 bands an octave from C1, like a constant-Q transform
            count = max(12, int(12 * np.log2(top / 32.70)))
            points = 32.70 * 2 ** (np.arange(count + 2) / 12)
            points = points[points < top]
        elif kind == "erb":    # equally spaced on the ERB scale of human hearing
            erb = lambda hz: 21.4 * np.log10(1 + 0.00437 * hz)
            hz = lambda e: (10 ** (e / 21.4) - 1) / 0.00437
            points = hz(np.linspace(erb(50), erb(top), 66))
        else:                  # the 24 critical bands (Bark)
            edges = [0, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720, 2000, 2320, 2700, 3150,
                     3700, 4400, 5300, 6400, 7700, 9500, 12000, 15500, 20500]
            edges = [e for e in edges if e < top] + [top]
            bank = np.array([(frequencies >= low) & (frequencies < high) for low, high in zip(edges, edges[1:])], float)
            _banks[key] = bank
            return bank
        _banks[key] = _triangles(points, frequencies)
    return _banks[key]


def _db(power):
    return 10 * np.log10(power + 1e-10)


def chroma(samples, rate, window=1024, hop=256):
    """Energy in each of the 12 pitch classes (C, C#, ... B), each frame scaled to its loudest class."""
    power = power_frames(samples, window, hop)
    frequencies = np.fft.rfftfreq(window, 1 / rate)
    keep = frequencies >= 30
    classes = (np.round(12 * np.log2(frequencies[keep] / 440.0)).astype(int) + 9) % 12  # 0 = C
    out = np.zeros((12, power.shape[1]))
    np.add.at(out, classes, power[keep])
    return (out / (out.max(axis=0, keepdims=True) + 1e-10)).astype(np.float32)


def spectral_contrast(samples, rate, window=1024, hop=256):
    """Peak minus valley level (dB) in octave bands from 200 Hz: 7 rows."""
    power = power_frames(samples, window, hop)
    frequencies = np.fft.rfftfreq(window, 1 / rate)
    edges = [0] + [200 * 2 ** k for k in range(6)] + [rate / 2 + 1]
    rows = []
    for low, high in zip(edges, edges[1:]):
        band = power[(frequencies >= low) & (frequencies < high)]
        if len(band) == 0:
            rows.append(np.zeros(power.shape[1]))
            continue
        ordered = np.sort(band, axis=0)
        share = max(1, int(round(0.2 * len(band))))
        rows.append(_db(ordered[-share:].mean(axis=0)) - _db(ordered[:share].mean(axis=0)))
    return np.array(rows, dtype=np.float32)


def deltas(values):
    """How each row changes from frame to frame."""
    return np.gradient(values, axis=1) if values.shape[1] > 1 else np.zeros_like(values)


def mfcc_deltas(samples, rate, coefficients=20, window=1024, hop=256):
    base = mfcc(samples, rate, coefficients, 64, window, hop)
    first = deltas(base)
    return np.concatenate([base, first, deltas(first)]).astype(np.float32)


def pcen(samples, rate, bands=64, window=1024, hop=256, smooth=0.025, gain=0.98, bias=2.0, power=0.5):
    """Per-channel energy normalisation: a log-mel alternative that evens out loudness and background."""
    energy = np.exp(log_mel(samples, rate, bands, window, hop).astype(np.float64)) * 2 ** 31
    smoothed = np.empty_like(energy)
    smoothed[:, 0] = energy[:, 0]
    for n in range(1, energy.shape[1]):
        smoothed[:, n] = (1 - smooth) * smoothed[:, n - 1] + smooth * energy[:, n]
    return ((energy / (1e-6 + smoothed) ** gain + bias) ** power - bias ** power).astype(np.float32)


def spectral_shape(samples, rate, window=1024, hop=256):
    """Centroid, bandwidth, 85% roll-off (Hz), flatness, zero-crossing rate and RMS level for each frame."""
    power = power_frames(samples, window, hop)
    frequencies = np.fft.rfftfreq(window, 1 / rate)[:, None]
    total = power.sum(axis=0) + 1e-12
    centroid = (frequencies * power).sum(axis=0) / total
    bandwidth = np.sqrt((((frequencies - centroid) ** 2) * power).sum(axis=0) / total)
    rolloff = frequencies[np.minimum((np.cumsum(power, axis=0) < 0.85 * total).sum(axis=0), len(frequencies) - 1), 0]
    flatness = np.exp(np.mean(np.log(power + 1e-12), axis=0)) / (power.mean(axis=0) + 1e-12)
    x = np.pad(samples.astype(np.float32), (window // 2, window // 2))
    if len(x) < window:
        x = np.pad(x, (0, window - len(x)))
    frames = sliding_window_view(x, window)[::hop]
    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    return np.array([centroid, bandwidth, rolloff, flatness, zcr, rms], dtype=np.float32)


def onset_strength(samples, rate, window=1024, hop=256):
    """How sharply the sound gets louder at each frame (sum of rises in the log-mel spectrogram)."""
    mel = 10 * log_mel(samples, rate, 64, window, hop) / np.log(10)
    rises = np.maximum(0, np.diff(mel, axis=1, prepend=mel[:, :1]))
    return rises.mean(axis=0, keepdims=True).astype(np.float32)


def tempogram(samples, rate, window=1024, hop=256, lags=128):
    """Autocorrelation of the onset strength around each frame: shows the beat and its multiples."""
    onsets = onset_strength(samples, rate, window, hop)[0].astype(np.float64)
    padded = np.pad(onsets, (lags // 2, lags - lags // 2 - 1 + lags))
    pieces = sliding_window_view(padded, lags)[:len(onsets)] * np.hanning(lags)
    spectrum = np.fft.rfft(pieces, n=2 * lags, axis=1)
    out = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, :lags]
    return (out / (out[:, :1] + 1e-10)).T.astype(np.float32)


def band_energies(samples, rate, kind, window=1024, hop=256):
    return _db(_bank(kind, rate, window) @ power_frames(samples, window, hop)).astype(np.float32)


# name -> function(samples, rate, window, hop, coefficients)
EXTRA_FEATURES = {
    "linear spectrogram (dB)": lambda s, r, w, h, c: _db(power_frames(s, w, h)).astype(np.float32),
    "log-frequency spectrogram (constant-Q style)": lambda s, r, w, h, c: band_energies(s, r, "log", w, h),
    "chroma (12 pitch classes)": lambda s, r, w, h, c: chroma(s, r, w, h),
    "spectral contrast": lambda s, r, w, h, c: spectral_contrast(s, r, w, h),
    "MFCCs with deltas": lambda s, r, w, h, c: mfcc_deltas(s, r, c, w, h),
    "PCEN mel": lambda s, r, w, h, c: pcen(s, r, 64, w, h),
    "spectral shape (centroid, bandwidth, roll-off, flatness, ZCR, RMS)": lambda s, r, w, h, c: spectral_shape(s, r, w, h),
    "onset strength": lambda s, r, w, h, c: onset_strength(s, r, w, h),
    "tempogram": lambda s, r, w, h, c: tempogram(s, r, w, h),
    "Bark bands (critical bands)": lambda s, r, w, h, c: band_energies(s, r, "bark", w, h),
    "ERB bands (gammatone-style)": lambda s, r, w, h, c: band_energies(s, r, "erb", w, h),
}


def summary_row(samples, rate, window=1024, hop=256):
    """One row of classic features for a clip: averages and spreads over its frames, plus a tempo guess."""
    flat = samples.astype(np.float32)
    row = {}
    shape = spectral_shape(flat, rate, window, hop)
    for name, values in zip(["centroid_hz", "bandwidth_hz", "rolloff_hz", "flatness", "zcr", "rms"], shape):
        row[f"{name}_mean"], row[f"{name}_std"] = float(values.mean()), float(values.std())
    for n, values in enumerate(spectral_contrast(flat, rate, window, hop)):
        row[f"contrast{n}_mean"] = float(values.mean())
    for name, values in zip(["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"], chroma(flat, rate, window, hop)):
        row[f"chroma_{name}"] = float(values.mean())
    coefficients = mfcc(flat, rate, 13, 64, window, hop)
    for n, values in enumerate(coefficients):
        row[f"mfcc{n}_mean"], row[f"mfcc{n}_std"] = float(values.mean()), float(values.std())
    onsets = onset_strength(flat, rate, window, hop)[0]
    row["onset_mean"] = float(onsets.mean())
    row["tempo_bpm"] = tempo(onsets, rate, hop)
    return row


def tempo(onsets, rate, hop):
    """The beat between 40 and 240 per minute that best repeats in the onset strength; 0 when there is none."""
    x = onsets - onsets.mean()
    if len(x) < 8 or not np.any(x):
        return 0.0
    full = np.fft.irfft(np.abs(np.fft.rfft(x, n=2 * len(x))) ** 2)[:len(x)]
    frames_per_second = rate / hop
    low, high = int(frames_per_second * 60 / 240), int(frames_per_second * 60 / 40)
    high = min(high, len(full) - 1)
    if high <= max(low, 1):
        return 0.0
    lag = low + int(np.argmax(full[low:high + 1]))
    if full[lag] < 0.2 * full[0]:  # nothing repeats clearly
        return 0.0
    return round(60 * frames_per_second / max(lag, 1), 1)
