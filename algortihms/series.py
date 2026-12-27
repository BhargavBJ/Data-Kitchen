"""Steps for values that follow each other in time: filling, smoothing, spotting spikes, and new columns."""
import numpy as np
import pandas as pd

from algortihms.common import is_date, is_text, one, pick, required

PERIODIC = ("seasonal-decomposition", "seasonal-difference", "stl-residual", "seasonal-esd", "decompose", "fourier-terms")


# ---------- running a method over each series, in time order ----------

def _times(df, order_by):
    """Where each row sits in time, as numbers (seconds for dates, otherwise the row number)."""
    if not str(order_by).strip():
        return np.arange(len(df), dtype=float), np.arange(len(df))
    values = df[one(df, order_by, "order-by column")]
    if is_text(values):
        values = pd.to_datetime(values, errors="coerce", format="mixed")
    if is_date(values):
        from algortihms.derived import epoch_seconds

        seconds = epoch_seconds(values).to_numpy(dtype=float)
    else:
        seconds = pd.to_numeric(values, errors="coerce").astype(float).to_numpy()
    order = np.argsort(np.where(np.isnan(seconds), np.inf, seconds), kind="stable")
    return seconds, order


def _series_run(df, columns, order_by, group_by, function, names=None):
    """function(values, times) -> an array (or {suffix: array}) the same length as values, applied to each group in time order."""
    df = df.reset_index(drop=True)
    seconds, order = _times(df, order_by)
    groups = [order]
    if str(group_by).strip():
        keys = df[one(df, group_by, "group-by column")].astype(str).to_numpy()
        groups = [order[keys[order] == key] for key in dict.fromkeys(keys[order])]
    out = df.copy()
    created = {}
    for column in pick(df, columns, "number"):
        values = df[column].astype(float).to_numpy()
        for positions in groups:
            result = function(values[positions], seconds[positions])
            if not isinstance(result, dict):
                result = {"": result}
            for suffix, array in result.items():
                target = created.setdefault((column, suffix), np.full(len(df), np.nan))
                target[positions] = array
    for (column, suffix), array in created.items():
        if names is None and suffix == "":
            out[column] = array
        else:
            out[f"{column}_{suffix}" if suffix else f"{column}_{names}"] = array
    return out


def _x(times, count):
    """Positions to interpolate on: real times where there are some, else 0, 1, 2…"""
    if np.isnan(times).any() or np.all(times == times[0]):
        return np.arange(count, dtype=float)
    steps = np.diff(times)
    typical = np.median(steps[steps > 0]) if (steps > 0).any() else 1.0
    return (times - times[0]) / typical  # in units of the usual gap, so regular data is 0, 1, 2…


# ---------- filling gaps ----------

FILL_METHODS = ("pchip", "akima", "cubic-spline", "quadratic", "slinear", "barycentric", "krogh", "from-derivatives", "polynomial",
                "kalman-level", "kalman-trend", "seasonal-decomposition", "moving-average", "weighted-moving-average",
                "exponential-average", "trend-regression", "nearest-both-sides-mean")


def _kalman(values, trend, ratio):
    """A Kalman smoother. A gap simply has no observation to correct the prediction."""
    n = len(values)
    observed = ~np.isnan(values)
    if observed.sum() < 3:
        return values
    spread = np.nanvar(np.diff(values[observed])) / 2 or 1.0
    r = max(spread, 1e-9)
    q = r * ratio
    dim = 2 if trend else 1
    transition = np.array([[1.0, 1.0], [0.0, 1.0]]) if trend else np.array([[1.0]])
    measure = np.array([[1.0, 0.0]]) if trend else np.array([[1.0]])
    noise = np.diag([q, q * 0.1]) if trend else np.array([[q]])
    state = np.zeros(dim)
    state[0] = values[observed][0]
    cov = np.eye(dim) * 1e3
    filtered, predicted, covs, pcovs = [], [], [], []
    for i in range(n):
        state_p = transition @ state
        cov_p = transition @ cov @ transition.T + noise
        predicted.append(state_p)
        pcovs.append(cov_p)
        if observed[i]:
            gain = cov_p @ measure.T / (measure @ cov_p @ measure.T + r)
            state = state_p + (gain * (values[i] - measure @ state_p)).ravel()
            cov = (np.eye(dim) - gain @ measure) @ cov_p
        else:
            state, cov = state_p, cov_p
        filtered.append(state.copy())
        covs.append(cov.copy())
    smooth = [None] * n
    smooth[-1] = filtered[-1]
    for i in range(n - 2, -1, -1):
        gain = covs[i] @ transition.T @ np.linalg.pinv(pcovs[i + 1])
        smooth[i] = filtered[i] + gain @ (smooth[i + 1] - predicted[i + 1])
    return np.array([s[0] for s in smooth])


def _fill_values(values, times, method, order, period, window):
    if np.isnan(values).all() or not np.isnan(values).any():
        return values
    n = len(values)
    x = _x(times, n)
    observed = ~np.isnan(values)
    series = pd.Series(values, index=x)
    if method in ("pchip", "akima", "barycentric", "krogh", "from-derivatives", "quadratic", "slinear", "polynomial"):
        pandas_name = {"from-derivatives": "from_derivatives"}.get(method, method)
        if method in ("krogh", "barycentric") and observed.sum() > 40:
            raise ValueError(f"{method} interpolation is unstable for more than 40 known values; use pchip or akima")
        settings = {"order": int(order)} if method == "polynomial" else {}
        if method in ("akima", "pchip", "from-derivatives", "polynomial", "quadratic") and observed.sum() <= 3:
            return series.interpolate(method="linear", limit_direction="both").to_numpy()
        filled = series.interpolate(method=pandas_name, limit_direction="both", **settings)
    elif method == "cubic-spline":
        if observed.sum() < 4:
            return series.interpolate(method="linear", limit_direction="both").to_numpy()
        from scipy.interpolate import CubicSpline

        filled = pd.Series(np.where(observed, values, CubicSpline(x[observed], values[observed])(x)), index=x)
    elif method in ("kalman-level", "kalman-trend"):
        filled = pd.Series(np.where(observed, values, _kalman(values, method == "kalman-trend", 0.1)), index=x)
    elif method == "seasonal-decomposition":
        period = max(int(period), 2)
        linear = series.interpolate(method="linear", limit_direction="both").to_numpy()
        trend = pd.Series(linear).rolling(period, center=True, min_periods=1).mean().to_numpy()
        detrended = np.where(observed, values - trend, np.nan)
        seasonal = np.array([np.nanmean(detrended[i::period]) if (~np.isnan(detrended[i::period])).any() else 0.0 for i in range(period)])
        seasonal -= seasonal.mean()
        adjusted = pd.Series(np.where(observed, values - seasonal[np.arange(n) % period], np.nan), index=x)
        adjusted = adjusted.interpolate(method="linear", limit_direction="both").to_numpy()
        filled = pd.Series(np.where(observed, values, adjusted + seasonal[np.arange(n) % period]), index=x)
    elif method in ("moving-average", "weighted-moving-average"):
        window = max(int(window), 1)
        guess = np.full(n, np.nan)
        for i in np.flatnonzero(~observed):
            low, high = max(i - window, 0), min(i + window + 1, n)
            around = values[low:high]
            keep = ~np.isnan(around)
            if keep.any():
                weights = (1.0 / (1 + np.abs(np.arange(low, high) - i)))[keep] if method == "weighted-moving-average" else np.ones(keep.sum())
                guess[i] = (around[keep] * weights).sum() / weights.sum()
        filled = pd.Series(np.where(observed, values, guess), index=x).interpolate(limit_direction="both")
    elif method == "exponential-average":
        smooth = pd.Series(values).ewm(alpha=0.3, ignore_na=True).mean().ffill().to_numpy()
        filled = pd.Series(np.where(observed, values, smooth), index=x).bfill()
    elif method == "trend-regression":
        slope, intercept = np.polyfit(x[observed], values[observed], 1)
        filled = pd.Series(np.where(observed, values, slope * x + intercept), index=x)
    else:  # nearest-both-sides-mean
        before = pd.Series(values).ffill().to_numpy()
        after = pd.Series(values).bfill().to_numpy()
        both = np.where(np.isnan(before), after, np.where(np.isnan(after), before, (before + after) / 2))
        filled = pd.Series(np.where(observed, values, both), index=x)
    return filled.to_numpy()


def fill_series(df, columns=None, method="pchip", order_by="", group_by="", order=3, period=7, window=3):
    """Fill gaps in number columns that follow each other in time."""
    if method not in FILL_METHODS:
        raise ValueError("unknown method")
    return _series_run(df, columns, order_by, group_by, lambda v, t: _fill_values(v, t, method, order, period, window))


# ---------- smoothing ----------

SMOOTH_METHODS = ("moving-average", "weighted-moving-average", "exponential", "holt-double-exponential", "savitzky-golay", "gaussian",
                  "median-filter", "butterworth-low-pass", "lowess", "whittaker", "hodrick-prescott", "henderson", "binomial",
                  "triangular", "kolmogorov-zurbenko", "kalman-smoother", "running-minimum", "running-maximum")


def _lowess(values, window):
    n = len(values)
    half = max(int(window) // 2, 2)
    out = np.empty(n)
    for i in range(n):
        low, high = max(i - half, 0), min(i + half + 1, n)
        index = np.arange(low, high)
        weights = (1 - (np.abs(index - i) / (half + 1)) ** 3) ** 3
        design = np.vstack([np.ones(len(index)), index - i]).T
        coefficients = np.linalg.lstsq(design * np.sqrt(weights)[:, None], values[low:high] * np.sqrt(weights), rcond=None)[0]
        out[i] = coefficients[0]
    return out


def _whittaker(values, smooth, difference):
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    n = len(values)
    if n <= difference + 1:
        return values
    d = sparse.eye(n, format="csc")
    for _ in range(difference):
        d = d[1:] - d[:-1]
    return spsolve(sparse.eye(n, format="csc") + smooth * (d.T @ d), values)


STRENGTH = {"exponential": 0.3, "holt-double-exponential": 0.3, "whittaker": 100.0, "hodrick-prescott": 1600.0, "kalman-smoother": 1.0}


def _smooth_values(values, times, method, window, strength):
    strength = strength or STRENGTH.get(method, 1.0)
    filled = pd.Series(values).interpolate(limit_direction="both").to_numpy() if np.isnan(values).any() else values
    if np.isnan(filled).all() or len(filled) < 3:
        return values
    n, window = len(filled), max(int(window), 2)
    series = pd.Series(filled)
    if method == "moving-average":
        out = series.rolling(window, center=True, min_periods=1).mean().to_numpy()
    elif method == "weighted-moving-average":
        weights = np.arange(1, window + 1, dtype=float)
        out = series.rolling(window, min_periods=1).apply(lambda part: np.average(part, weights=weights[-len(part):]), raw=True).to_numpy()
    elif method == "exponential":
        out = series.ewm(alpha=min(max(strength, 0.01), 1.0), adjust=False).mean().to_numpy()
    elif method == "holt-double-exponential":
        alpha, beta = min(max(strength, 0.01), 1.0), 0.1
        level, trend, out = filled[0], filled[1] - filled[0], np.empty(n)
        for i, y in enumerate(filled):
            previous = level
            level = alpha * y + (1 - alpha) * (level + trend)
            trend = beta * (level - previous) + (1 - beta) * trend
            out[i] = level
    elif method == "savitzky-golay":
        from scipy.signal import savgol_filter

        size = min(window if window % 2 else window + 1, n if n % 2 else n - 1)
        out = savgol_filter(filled, size, min(3, size - 1))
    elif method == "gaussian":
        from scipy.ndimage import gaussian_filter1d

        out = gaussian_filter1d(filled, sigma=max(window / 4, 0.5), mode="nearest")
    elif method == "median-filter":
        out = series.rolling(window, center=True, min_periods=1).median().to_numpy()
    elif method == "butterworth-low-pass":
        from scipy.signal import butter, filtfilt

        cutoff = min(max(1 / window, 0.01), 0.99)
        b, a = butter(3, cutoff)
        out = filtfilt(b, a, filled) if n > 12 else filled
    elif method == "lowess":
        out = _lowess(filled, window)
    elif method in ("whittaker", "hodrick-prescott"):
        out = _whittaker(filled, strength, 2)
    elif method == "henderson":
        weights = np.array([-0.019, -0.028, 0.0, 0.066, 0.147, 0.214, 0.240, 0.214, 0.147, 0.066, 0.0, -0.028, -0.019])
        padded = np.pad(filled, len(weights) // 2, mode="edge")
        out = np.convolve(padded, weights / weights.sum(), mode="valid")
    elif method == "binomial":
        from math import comb

        size = window if window % 2 else window + 1  # an odd number of weights keeps the result centred
        weights = np.array([comb(size - 1, k) for k in range(size)], dtype=float)
        out = np.convolve(np.pad(filled, size // 2, mode="edge"), weights / weights.sum(), mode="valid")
    elif method == "triangular":
        half = window // 2 + 1
        weights = np.concatenate([np.arange(1, half + 1), np.arange(half - 1, 0, -1)]).astype(float)
        padded = np.pad(filled, len(weights) // 2, mode="edge")
        out = np.convolve(padded, weights / weights.sum(), mode="valid")[:n]
    elif method == "kolmogorov-zurbenko":
        out = filled
        for _ in range(3):
            out = pd.Series(out).rolling(window, center=True, min_periods=1).mean().to_numpy()
    elif method == "kalman-smoother":
        out = _kalman(filled, False, 0.1 * max(strength, 0.01))
    elif method == "running-minimum":
        out = series.rolling(window, center=True, min_periods=1).min().to_numpy()
    else:
        out = series.rolling(window, center=True, min_periods=1).max().to_numpy()
    return np.where(np.isnan(values), np.nan, out)


def smooth_series(df, columns=None, method="moving-average", window=5, strength=0, order_by="", group_by=""):
    """Take the noise out of number columns that follow each other in time."""
    if method not in SMOOTH_METHODS:
        raise ValueError("unknown method")
    if window < 2:
        raise ValueError("the window must be at least 2")
    return _series_run(df, columns, order_by, group_by, lambda v, t: _smooth_values(v, t, method, window, float(strength)))


# ---------- spikes and stuck values ----------

SERIES_OUTLIER_METHODS = ("rolling-z-score", "rolling-mad", "ewma-chart", "cusum", "stl-residual", "seasonal-esd", "moving-range",
                          "spike-in-differences", "flat-line", "level-shift", "spectral-residual", "isolation-on-windows")


def _decompose(values, period):
    """Classic additive decomposition: moving-average trend, seasonal means, leftover."""
    period = max(int(period), 2)
    filled = pd.Series(values).interpolate(limit_direction="both").to_numpy()
    trend = pd.Series(filled).rolling(period, center=True, min_periods=1).mean().to_numpy()
    seasonal = np.array([np.mean((filled - trend)[i::period]) for i in range(period)])
    seasonal -= seasonal.mean()
    seasonal_part = seasonal[np.arange(len(filled)) % period]
    return trend, seasonal_part, filled - trend - seasonal_part


def _robust_flags(score, limit):
    spread = np.nanmedian(np.abs(score - np.nanmedian(score))) * 1.4826
    return np.abs(score - np.nanmedian(score)) > limit * (spread or np.nanstd(score) or 1)


def _series_outliers(values, times, method, window, limit, period):
    n = len(values)
    if n < 8 or np.isnan(values).all():
        return np.zeros(n, dtype=bool)
    filled = pd.Series(values).interpolate(limit_direction="both").to_numpy()
    series = pd.Series(filled)
    window = max(int(window), 3)
    if method == "rolling-z-score":
        mean, spread = series.shift(1).rolling(window, min_periods=3).mean(), series.shift(1).rolling(window, min_periods=3).std()
        flags = (np.abs(series - mean) / spread.replace(0, np.nan) > limit).fillna(False).to_numpy()
    elif method == "rolling-mad":
        median = series.shift(1).rolling(window, min_periods=3).median()
        mad = (series.shift(1) - median).abs().rolling(window, min_periods=3).median() * 1.4826
        flags = (np.abs(series - median) / mad.replace(0, np.nan) > limit).fillna(False).to_numpy()
    elif method == "ewma-chart":  # control chart on an exponentially weighted average of the distance from the usual level
        lam = 0.4
        level = series.rolling(window * 4 + 1, center=True, min_periods=3).median().to_numpy()
        distance = filled - level
        ewma = pd.Series(distance).ewm(alpha=lam, adjust=False).mean().to_numpy()
        sigma = np.median(np.abs(distance - np.median(distance))) * 1.4826 or distance.std() or 1.0
        width = limit * sigma * np.sqrt(lam / (2 - lam))
        flags = np.abs(ewma - np.median(distance)) > width
    elif method == "cusum":  # sums of small drifts away from the usual level that grow past a limit
        level = series.rolling(window * 4 + 1, center=True, min_periods=3).median().to_numpy()
        distance = filled - level
        sigma = np.median(np.abs(distance - np.median(distance))) * 1.4826 or distance.std() or 1.0
        z = (distance - np.median(distance)) / sigma
        high = low = 0.0
        flags = np.zeros(n, dtype=bool)
        for i, value in enumerate(z):
            high, low = max(0.0, high + value - 0.5), max(0.0, low - value - 0.5)
            if high > limit or low > limit:
                flags[i] = True
                high = low = 0.0
    elif method in ("stl-residual", "seasonal-esd"):
        _, _, residual = _decompose(values, period)
        if method == "stl-residual":
            flags = _robust_flags(residual, limit)
        else:
            from algortihms.detect import _esd

            kept = _esd(residual.copy(), limit)
            flags = ~np.isin(residual, kept) if len(kept) < n else np.zeros(n, dtype=bool)
    elif method == "moving-range":  # the difference between neighbours, against its usual size
        gaps = np.abs(np.diff(filled, prepend=filled[0]))
        flags = gaps > np.mean(gaps) + limit * (np.mean(gaps) / 1.128 * 0.853 or np.std(gaps))
    elif method == "spike-in-differences":
        change = np.diff(filled, prepend=filled[0])
        flags = _robust_flags(change, limit)
        flags &= np.abs(np.diff(filled, append=filled[-1])) > 0  # a real spike moves back, a step does not
    elif method == "flat-line":  # the same reading again and again: a stuck sensor
        same = np.concatenate([[False], np.diff(filled) == 0])
        run = np.zeros(n, dtype=int)
        for i in range(1, n):
            run[i] = run[i - 1] + 1 if same[i] else 0
        stuck = run >= max(window, 3) - 1
        flags = stuck.copy()
        for i in np.flatnonzero(stuck):
            flags[max(i - run[i], 0):i + 1] = True
    elif method == "level-shift":  # the average right after a point is far from the average right before it
        before = series.rolling(window, min_periods=window).mean().shift(1)
        after = series[::-1].rolling(window, min_periods=window).mean()[::-1]
        step = (after - before).to_numpy()
        flags = np.nan_to_num(_robust_flags(np.nan_to_num(step), limit)) > 0
    elif method == "spectral-residual":  # find what stands out of the signal's own spectrum (Hou and Zhang)
        spectrum = np.fft.fft(filled - filled.mean())
        log_amp = np.log(np.abs(spectrum) + 1e-8)
        average = pd.Series(log_amp).rolling(3, center=True, min_periods=1).mean().to_numpy()
        residual = log_amp - average
        saliency = np.abs(np.fft.ifft(np.exp(residual + 1j * np.angle(spectrum))))
        flags = (saliency - np.median(saliency)) > limit * (np.median(np.abs(saliency - np.median(saliency))) * 1.4826 or saliency.std() or 1.0)
    else:  # isolation-on-windows
        from sklearn.ensemble import IsolationForest

        size = max(window, 3)
        level = series.rolling(size * 4 + 1, center=True, min_periods=3).median().to_numpy()
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(filled - level, (size - 1, 0), mode="edge"), size)
        scores = -IsolationForest(random_state=0).fit(frames).score_samples(frames)
        flags = scores > np.quantile(scores, 1 - min(0.5, max(limit / 100, 0.01)))
        flags = flags & (np.abs(filled - level) > 2 * (np.median(np.abs(filled - level)) * 1.4826 or 1.0))
    return np.asarray(flags, dtype=bool) & ~np.isnan(values)


def series_outliers(df, columns=None, method="rolling-mad", window=7, limit=3.5, period=7, order_by="", group_by="", action="flag"):
    """Spikes, drifts and stuck readings in values that follow each other in time."""
    if method not in SERIES_OUTLIER_METHODS:
        raise ValueError("unknown method")
    if action not in ("flag", "blank", "remove", "interpolate"):
        raise ValueError("unknown action")
    marks = _series_run(df, columns, order_by, group_by,
                        lambda v, t: {"flag": _series_outliers(v, t, method, window, float(limit), period).astype(float)}, "flag")
    out = df.reset_index(drop=True).copy()
    for column in pick(out, columns, "number"):
        flag = marks[f"{column}_flag"].fillna(0).to_numpy() > 0
        if action == "flag":
            out[f"{column}_outlier"] = flag.astype(int)
        elif action in ("blank", "interpolate"):
            out[column] = out[column].where(~flag)
    if action == "interpolate":
        out = fill_series(out, columns, "pchip", order_by, group_by)
    if action == "remove":
        keep = np.ones(len(out), dtype=bool)
        for column in pick(out, columns, "number"):
            keep &= ~(marks[f"{column}_flag"].fillna(0).to_numpy() > 0)
        out = out[keep]
    return out


# ---------- new columns from the series ----------

FEATURE_METHODS = ("difference", "seasonal-difference", "log-return", "percent-change", "lead", "cumulative-sum", "cumulative-product",
                   "cumulative-max", "cumulative-min", "expanding-mean", "expanding-std", "expanding-min", "expanding-max", "ewm-mean",
                   "ewm-std", "rolling-skew", "rolling-kurtosis", "rolling-quantile", "rolling-rank", "rolling-z-score", "rolling-slope",
                   "rolling-range", "rolling-missing-count", "since-last-change", "decompose", "fourier-terms", "time-since-start")


def _slope(part):
    if len(part) < 2 or np.isnan(part).any():
        return np.nan
    return np.polyfit(np.arange(len(part)), part, 1)[0]


def _feature_values(values, times, method, window, period, quantile, harmonics):
    series = pd.Series(values)
    window = max(int(window), 2)
    n = len(values)
    if method == "difference":
        return series.diff().to_numpy()
    if method == "seasonal-difference":
        return series.diff(max(int(period), 1)).to_numpy()
    if method == "log-return":
        with np.errstate(all="ignore"):
            return np.log(series).diff().to_numpy()
    if method == "percent-change":
        return series.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).to_numpy()
    if method == "lead":
        return series.shift(-max(int(window) - 1, 1)).to_numpy()
    if method.startswith("cumulative-"):
        return getattr(series, {"sum": "cumsum", "product": "cumprod", "max": "cummax", "min": "cummin"}[method.split("-")[1]])().to_numpy()
    if method.startswith("expanding-"):
        return getattr(series.expanding(min_periods=1), method.split("-")[1])().to_numpy()
    if method == "ewm-mean":
        return series.ewm(span=window, ignore_na=True).mean().to_numpy()
    if method == "ewm-std":
        return series.ewm(span=window, ignore_na=True).std().to_numpy()
    rolled = series.rolling(window, min_periods=max(window // 2, 2))
    if method == "rolling-skew":
        return rolled.skew().to_numpy()
    if method == "rolling-kurtosis":
        return rolled.kurt().to_numpy()
    if method == "rolling-quantile":
        return rolled.quantile(min(max(quantile / 100, 0), 1)).to_numpy()
    if method == "rolling-rank":
        return rolled.apply(lambda part: (part[:-1] < part[-1]).mean() if len(part) > 1 else np.nan, raw=True).to_numpy()
    if method == "rolling-z-score":
        return ((series - rolled.mean()) / rolled.std().replace(0, np.nan)).to_numpy()
    if method == "rolling-slope":
        return rolled.apply(_slope, raw=True).to_numpy()
    if method == "rolling-range":
        return (rolled.max() - rolled.min()).to_numpy()
    if method == "rolling-missing-count":
        return series.isna().astype(float).rolling(window, min_periods=1).sum().to_numpy()
    if method == "since-last-change":
        changed = np.concatenate([[True], np.diff(np.nan_to_num(values, nan=np.inf)) != 0])
        counter, out = 0, np.empty(n)
        for i, c in enumerate(changed):
            counter = 0 if c else counter + 1
            out[i] = counter
        return out
    if method == "decompose":
        trend, seasonal, residual = _decompose(values, period)
        return {"trend": trend, "seasonal": seasonal, "residual": residual}
    if method == "fourier-terms":
        position = np.arange(n) % max(int(period), 2)
        terms = {}
        for k in range(1, max(int(harmonics), 1) + 1):
            terms[f"sin{k}"] = np.sin(2 * np.pi * k * position / period)
            terms[f"cos{k}"] = np.cos(2 * np.pi * k * position / period)
        return terms
    if method == "time-since-start":
        base = times - np.nanmin(times) if not np.isnan(times).all() else np.arange(n, dtype=float)
        return base
    raise ValueError("unknown method")


def series_features(df, columns=None, method="difference", window=7, period=7, quantile=50, harmonics=2, order_by="", group_by=""):
    """Add columns computed along the series: differences, running statistics, decompositions, seasonal terms."""
    if method not in FEATURE_METHODS:
        raise ValueError("unknown method")
    if method in ("time-since-start", "fourier-terms") and not str(columns or "").strip():
        columns = None
    base = _series_run(df, columns, order_by, group_by, lambda v, t: (lambda r: r if isinstance(r, dict) else {method.replace("-", "_"): r})(
        _feature_values(v, t, method, window, period, quantile, harmonics)), "x")
    new = [c for c in base.columns if c not in df.columns]
    out = df.reset_index(drop=True).copy()
    return pd.concat([out, base[new]], axis=1)


# ---------- the time column itself ----------

TIME_FIX_METHODS = ("sort", "drop-repeated-times-keep-first", "drop-repeated-times-keep-last", "average-repeated-times", "fill-missing-times",
                    "flag-gaps", "round-times", "next-business-day", "days-since-start")


def fix_timestamps(df, order_by="", method="sort", frequency="D", group_by=""):
    """Put the time column in order, make it regular, or turn it into numbers."""
    if method not in TIME_FIX_METHODS:
        raise ValueError("unknown method")
    if not str(order_by).strip():
        return df
    name = one(df, order_by, "date column")
    out = df.copy()
    stamps = out[name]
    if is_text(stamps):
        stamps = pd.to_datetime(stamps, errors="coerce", format="mixed")
        out[name] = stamps
    if not is_date(stamps):
        raise ValueError(f"{name} is not a date column; use 'Fix date columns' first")
    keys = [one(df, group_by, "group-by column")] if str(group_by).strip() else []
    if method == "sort":
        return out.sort_values(keys + [name], kind="stable")
    if method in ("drop-repeated-times-keep-first", "drop-repeated-times-keep-last"):
        return out.drop_duplicates(keys + [name], keep="first" if method.endswith("first") else "last")
    if method == "average-repeated-times":
        numbers = [c for c in out.columns if c not in keys + [name] and is_number_series(out[c])]
        others = {c: "first" for c in out.columns if c not in keys + [name] + numbers}
        return out.groupby(keys + [name], sort=True, dropna=False).agg({**{c: "mean" for c in numbers}, **others}).reset_index()[list(out.columns)]
    if method == "fill-missing-times":
        def regular(part):
            grid = pd.date_range(part[name].min(), part[name].max(), freq=frequency)
            return part.drop_duplicates(name).set_index(name).reindex(grid).rename_axis(name).reset_index()

        if keys:
            return pd.concat([regular(part).assign(**{k: key if len(keys) == 1 else key[i] for i, k in enumerate(keys)})
                              for key, part in out.groupby(keys, sort=False)], ignore_index=True)[list(out.columns)]
        return regular(out)[list(out.columns)]
    if method == "flag-gaps":
        ordered = out.sort_values(keys + [name], kind="stable")
        steps = ordered.groupby(keys)[name].diff() if keys else ordered[name].diff()
        typical = steps.median()
        out["gap_before"] = (steps > typical * 1.5).reindex(out.index).fillna(False).astype(int)
        return out
    if method == "round-times":
        try:
            out[name] = stamps.dt.round(frequency)
        except ValueError:  # weeks, months and years have no fixed length: go to the start of the period
            out[name] = stamps.dt.to_period(frequency).dt.start_time
        return out
    if method == "next-business-day":
        from pandas.tseries.offsets import BDay

        out[name] = stamps.map(lambda t: t if pd.isna(t) or t.dayofweek < 5 else t + BDay(1))
        return out
    out[f"{name}_days_since_start"] = (stamps - stamps.min()).dt.total_seconds() / 86400
    return out


def is_number_series(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
