"""Hide who a row is about: masks, hashes, pseudonyms, coarser values, noise, shuffles and k-anonymity."""
import hashlib
import hmac
import re

import numpy as np
import pandas as pd

from algortihms.common import as_key, is_date, is_number, is_text, one, pick, put, required
from algortihms.derived import epoch_seconds

FIRST = ("Alex", "Blake", "Casey", "Drew", "Emery", "Finley", "Gray", "Harper", "Indigo", "Jules", "Kai", "Lane", "Morgan", "Noel", "Oakley", "Parker",
         "Quinn", "Reese", "Sage", "Taylor", "Uma", "Vale", "Wren", "Xen", "Yael", "Zion", "Arden", "Briar", "Corin", "Devon", "Ellis", "Frankie")
LAST = ("Ashford", "Bellamy", "Calloway", "Dunmore", "Eastwood", "Fairbanks", "Garrison", "Hartley", "Ingram", "Jasper", "Kingsley", "Lockhart",
        "Montague", "Northcott", "Oxley", "Pemberton", "Quarles", "Radcliffe", "Sterling", "Thornton", "Underhill", "Vance", "Whitlock", "Yardley")
WORDS = ("amber", "birch", "cedar", "delta", "ember", "fjord", "grove", "harbor", "iris", "juniper", "kelp", "lotus", "maple", "nova", "opal", "pine")

# method -> (what it works on, standard strength, what strength means)
METHODS = {
    "mask-all-characters": ("any", 0, "-"),
    "mask-keep-last": ("any", 4, "characters kept"),
    "mask-keep-first": ("any", 2, "characters kept"),
    "mask-keep-ends": ("any", 1, "characters kept at each end"),
    "redact": ("any", 0, "-"),
    "first-letter-only": ("any", 0, "-"),
    "initials": ("any", 0, "-"),
    "length-only": ("any", 0, "-"),
    "hash-hmac-sha256": ("any", 16, "characters kept (up to 64)"),
    "hash-hmac-sha1": ("any", 16, "characters kept (up to 40)"),
    "hash-hmac-md5": ("any", 16, "characters kept (up to 32)"),
    "hash-blake2b": ("any", 16, "characters kept (up to 128)"),
    "token-in-order-of-appearance": ("any", 0, "-"),
    "token-random-number": ("any", 8, "digits"),
    "token-random-words": ("any", 3, "words"),
    "pseudonym-person": ("any", 0, "-"),
    "pseudonym-email": ("any", 0, "-"),
    "keep-email-domain-only": ("text", 0, "-"),
    "format-preserving-random": ("any", 0, "-"),
    "truncate-ip-address": ("text", 1, "last parts zeroed (IPv4)"),
    "truncate-postcode": ("any", 3, "characters kept"),
    "suppress-rare-values": ("any", 5, "minimum count"),
    "shuffle-values": ("any", 0, "-"),
    "swap-values-in-group": ("any", 0, "-"),
    "round-to-multiple": ("number", 10, "multiple"),
    "bands-of-width": ("number", 10, "band width"),
    "age-bands": ("number", 10, "years per band"),
    "top-and-bottom-code": ("number", 5, "percent at each end"),
    "laplace-noise-differential-privacy": ("number", 1, "epsilon (smaller = more private)"),
    "gaussian-noise": ("number", 0.1, "share of the standard deviation"),
    "multiplicative-noise": ("number", 0.1, "share of the value"),
    "micro-aggregation": ("number", 5, "group size"),
    "rank-swap": ("number", 5, "percent of rank distance"),
    "coarsen-coordinates": ("number", 2, "decimals kept"),
    "shift-dates-together": ("date", 365, "largest shift in days"),
    "shift-dates-randomly": ("date", 30, "largest shift in days"),
    "dates-to-month": ("date", 0, "-"),
    "dates-to-quarter": ("date", 0, "-"),
    "dates-to-year": ("date", 0, "-"),
    "dates-to-week": ("date", 0, "-"),
}
METHOD_NAMES = tuple(METHODS)
KINDS = {"any": "any column", "text": "text columns", "number": "number columns", "date": "date columns"}


def _digest(salt, value, algorithm):
    return hmac.new(salt.encode(), str(value).encode(), algorithm).hexdigest()


def _stream(salt, value):
    """A repeatable run of bytes for a value."""
    out, block = b"", 0
    while len(out) < 64:
        out += hmac.new(salt.encode(), f"{block}|{value}".encode(), "sha256").digest()
        block += 1
    return out


def _text_method(method, strength, salt, series, groups):
    """Return a function from one value to its replacement, for the methods that work on text."""
    n = int(strength)
    if method == "mask-all-characters":
        return lambda v: "*" * len(v)
    if method == "mask-keep-last":
        return lambda v: "*" * max(len(v) - n, 0) + v[max(len(v) - n, 0):]
    if method == "mask-keep-first":
        return lambda v: v[:n] + "*" * max(len(v) - n, 0)
    if method == "mask-keep-ends":
        return lambda v: v if len(v) <= 2 * n else v[:n] + "*" * (len(v) - 2 * n) + v[len(v) - n:]
    if method == "redact":
        return lambda v: "[REDACTED]"
    if method == "first-letter-only":
        return lambda v: v[:1].upper()
    if method == "initials":
        return lambda v: ". ".join(w[0].upper() for w in re.split(r"[\s\-_.]+", v) if w) + ("." if v.strip() else "")
    if method == "length-only":
        return lambda v: "x" * len(v)
    if method.startswith("hash-"):
        algorithm = {"hash-hmac-sha256": "sha256", "hash-hmac-sha1": "sha1", "hash-hmac-md5": "md5"}.get(method)
        if method == "hash-blake2b":
            return lambda v: (hashlib.blake2b(str(v).encode(), key=salt.encode()[:64]).hexdigest())[: n or None]
        return lambda v: _digest(salt, v, algorithm)[: n or None]
    if method == "token-in-order-of-appearance":
        seen = {}
        return lambda v: seen.setdefault(v, f"ID-{len(seen) + 1:06d}")
    if method == "token-random-number":
        return lambda v: str(int.from_bytes(_stream(salt, v), "big") % 10 ** max(n, 1)).zfill(max(n, 1))
    if method == "token-random-words":
        def words(v):
            raw = _stream(salt, v)
            return "-".join(WORDS[raw[i] % len(WORDS)] for i in range(max(n, 1))) + f"-{raw[40] % 100:02d}"
        return words
    if method == "pseudonym-person":
        def person(v):
            raw = _stream(salt, v)
            return f"{FIRST[raw[0] % len(FIRST)]} {LAST[raw[1] % len(LAST)]}"
        return person
    if method == "pseudonym-email":
        return lambda v: f"user{_digest(salt, v, 'sha256')[:10]}@example.com"
    if method == "keep-email-domain-only":
        return lambda v: "@" + v.split("@")[-1] if "@" in v else v
    if method == "format-preserving-random":
        def keep_shape(v):
            raw = _stream(salt, v)
            out = []
            for i, ch in enumerate(v):
                b = raw[i % len(raw)]
                out.append(str(b % 10) if ch.isdigit() else chr(65 + b % 26) if ch.isupper() and ch.isascii() else chr(97 + b % 26) if ch.islower() and ch.isascii() else ch)
            return "".join(out)
        return keep_shape
    if method == "truncate-ip-address":
        def cut(v):
            parts = v.split(".")
            if len(parts) == 4 and all(p.isdigit() for p in parts):
                return ".".join(parts[: 4 - min(n, 4)] + ["0"] * min(n, 4))
            groups_ = v.split(":")
            return ":".join(groups_[:3] + ["0"] * (len(groups_) - 3)) if len(groups_) > 3 else v
        return cut
    if method == "truncate-postcode":
        return lambda v: v.replace(" ", "")[:n] + "*" * max(len(v.replace(" ", "")) - n, 0)
    raise ValueError("unknown method")


def _noise_rng(salt, column):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f"{salt}|{column}".encode()).digest()[:8], "big"))


def _number_method(method, strength, series, rng):
    x = pd.to_numeric(series, errors="coerce").astype(float)
    ok = x.notna()
    if method == "round-to-multiple":
        base = float(strength) or 10.0
        return (x / base).round() * base
    if method == "bands-of-width":
        width = float(strength) or 10.0
        low = np.floor(x / width) * width
        return low.map(lambda v: None if pd.isna(v) else f"{v:g}-{v + width:g}")
    if method == "age-bands":
        width = float(strength) or 10.0
        low = np.floor(x / width) * width
        return low.map(lambda v: None if pd.isna(v) else f"{v:g}-{v + width - 1:g}")
    if method == "top-and-bottom-code":
        share = float(strength) / 100
        if not ok.any():
            return x
        return x.clip(x.quantile(share), x.quantile(1 - share))
    if method == "laplace-noise-differential-privacy":
        epsilon = float(strength) or 1.0
        spread = float(x.max() - x.min()) if ok.any() else 0.0
        return x + rng.laplace(0, spread / epsilon if epsilon > 0 else 0, len(x))
    if method == "gaussian-noise":
        return x + rng.normal(0, float(strength) * (x.std() if ok.sum() > 1 else 0), len(x))
    if method == "multiplicative-noise":
        return x * (1 + rng.uniform(-float(strength), float(strength), len(x)))
    if method == "micro-aggregation":
        size = max(int(strength), 2)
        out = x.copy()
        order = x[ok].sort_values().index
        for start in range(0, len(order), size):
            chunk = order[start:start + size]
            if len(chunk) < size and start:  # a short last group joins the one before it
                chunk = order[start - size:]
            out.loc[chunk] = x.loc[chunk].mean()
        return out
    if method == "rank-swap":
        window = max(int(len(x[ok]) * float(strength) / 100), 1)
        order = x[ok].sort_values().index.to_numpy()
        values = x.loc[order].to_numpy().copy()
        done = np.zeros(len(order), dtype=bool)
        for i in rng.permutation(len(order)):
            if done[i]:
                continue
            options = [j for j in range(max(i - window, 0), min(i + window + 1, len(order))) if j != i and not done[j]]
            if options:
                j = int(rng.choice(options))
                values[i], values[j] = values[j], values[i]
                done[i] = done[j] = True
        out = x.copy()
        out.loc[order] = values
        return out
    if method == "coarsen-coordinates":
        return x.round(int(strength))
    raise ValueError("unknown method")


def _date_method(method, strength, series, rng, parsed):
    if method == "shift-dates-together":
        days = int(rng.integers(-int(strength), int(strength) + 1))
        return parsed + pd.Timedelta(days=days)
    if method == "shift-dates-randomly":
        days = rng.integers(-int(strength), int(strength) + 1, len(parsed))
        return parsed + pd.to_timedelta(days, unit="D")
    if method == "dates-to-month":
        return parsed.dt.to_period("M").dt.start_time
    if method == "dates-to-quarter":
        return parsed.dt.to_period("Q").dt.start_time
    if method == "dates-to-year":
        return parsed.dt.to_period("Y").dt.start_time
    if method == "dates-to-week":
        return parsed.dt.to_period("W").dt.start_time
    raise ValueError("unknown method")


def anonymise_values(df, columns=None, method="redact", strength=0, salt="", group_by=""):
    """Hide the values of the chosen columns. Strength 0 means the standard strength for the method."""
    if method not in METHODS:
        raise ValueError("unknown method")
    kind, standard, _ = METHODS[method]
    strength = strength if strength else standard
    out = df.copy()
    skipped = []
    for column in required(out, columns) if columns else []:
        series = out[column]
        rng = _noise_rng(salt, column)
        if kind == "number":
            if not is_number(series):
                skipped.append(str(column))
                continue
            out[column] = _number_method(method, strength, series, rng)
        elif kind == "date":
            parsed = series if is_date(series) else pd.to_datetime(series, errors="coerce", format="mixed") if is_text(series) else None
            if parsed is None or not parsed.notna().any() or (not is_date(series) and parsed.notna().mean() < 0.8):
                skipped.append(str(column))
                continue
            out[column] = _date_method(method, strength, series, rng, parsed)
        elif method == "suppress-rare-values":
            keys = as_key(series)
            counts = keys.map(keys.value_counts())
            out[column] = put(series.astype(object), counts < strength, "Other")
        elif method == "shuffle-values":
            values = series.to_numpy(copy=True)
            out[column] = pd.Series(values[rng.permutation(len(values))], index=out.index, dtype=series.dtype)
        elif method == "swap-values-in-group":
            by = one(out, group_by, "group column")
            shuffled = series.copy()
            for _, index in out.groupby(by, dropna=False).groups.items():
                positions = out.index.get_indexer(index)
                values = series.to_numpy()[positions]
                shuffled.iloc[positions] = values[rng.permutation(len(values))]
            out[column] = shuffled
        else:
            if kind == "text" and not is_text(series):
                skipped.append(str(column))
                continue
            function = _text_method(method, strength, salt, series, None)
            out[column] = series.map(lambda v: function(str(v)) if pd.notna(v) else v).astype(object)
    notes = []
    if skipped:
        notes.append(f"{method} does not apply to: {', '.join(skipped)}")
    if method.startswith("hash-") and not salt and columns:
        notes.append("no secret was given, so anyone can test guesses against these hashes")
    if notes:
        out.attrs["note"] = "; ".join(notes)
    return out


def k_anonymity(df, columns=None, k=5, action="blank values", sensitive="", different=2):
    """Groups of rows that share the same identifying columns must have at least k rows (and, optionally, several sensitive values)."""
    if action not in ("remove rows", "blank values", "replace with Other", "report only"):
        raise ValueError("unknown action")
    if not columns:
        return df.copy()
    quasi = required(df, columns)
    frame = df[quasi].apply(as_key).fillna("<missing>")
    sizes = frame.groupby(list(frame.columns)).transform("size")
    bad = sizes < int(k)
    if sensitive:
        column = one(df, sensitive, "sensitive column")
        spread = df[column].groupby([frame[c] for c in frame.columns]).transform("nunique")
        bad = bad | (spread < int(different))
    bad = np.asarray(bad, dtype=bool)
    out = df.copy()
    smallest = int(sizes.min()) if len(sizes) else 0
    if action == "remove rows":
        out = out[~bad]
    elif action == "blank values":
        for column in quasi:
            out[column] = out[column].mask(bad)
    elif action == "replace with Other":
        for column in quasi:
            out[column] = put(out[column].astype(object), pd.Series(bad, index=out.index), "Other")
    out.attrs["note"] = f"{int(bad.sum())} of {len(df)} rows were in a group smaller than {int(k)}" + ("" if not sensitive else " or with too few sensitive values") + f" (smallest group {smallest})"
    return out
