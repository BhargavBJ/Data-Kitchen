"""Table structure: aggregate, number rows, choose and rename columns, split text, combine and reshape tables."""
import hashlib
import json
import re
import unicodedata
import uuid
from urllib.parse import parse_qsl, urlsplit

import numpy as np
import pandas as pd

from algortihms.cells import _words
from algortihms.common import PROTECTED, as_key, is_date, is_number, is_text, one, pick, required
from algortihms.structure import _keys, _reference

MAX_ROWS = 2_000_000

# ---------- aggregate ----------


def _entropy(s):
    p = s.value_counts(normalize=True)
    return float(-(p * np.log2(p)).sum()) if len(p) else np.nan


def _join(s, unique):
    values = [str(v) for v in s.dropna()]
    return ", ".join(dict.fromkeys(values) if unique else values) or None


def _mode(s):
    m = s.mode()
    return m.iloc[0] if len(m) else np.nan


AGGREGATES = {  # name -> (works on, function)
    "sum": ("number", "sum"), "mean": ("number", "mean"), "median": ("number", "median"), "min": ("any", "min"), "max": ("any", "max"),
    "count (not missing)": ("any", "count"), "count missing": ("any", lambda s: int(s.isna().sum())), "count different": ("any", "nunique"),
    "first": ("any", "first"), "last": ("any", "last"), "first not missing": ("any", lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan),
    "last not missing": ("any", lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan),
    "most common": ("any", _mode), "share of the most common": ("any", lambda s: float(s.value_counts(normalize=True).iloc[0]) if s.notna().any() else np.nan),
    "entropy": ("any", _entropy), "standard deviation": ("number", "std"), "variance": ("number", "var"), "standard error": ("number", "sem"),
    "range": ("number", lambda s: s.max() - s.min()), "interquartile range": ("number", lambda s: s.quantile(0.75) - s.quantile(0.25)),
    "median absolute deviation": ("number", lambda s: (s - s.median()).abs().median()), "coefficient of variation": ("number", lambda s: s.std() / s.mean() if s.mean() else np.nan),
    "skewness": ("number", "skew"), "kurtosis": ("number", lambda s: s.kurt()), "product": ("number", "prod"), "sum of squares": ("number", lambda s: float((s ** 2).sum())),
    "geometric mean": ("number", lambda s: float(np.exp(np.log(s[s > 0]).mean())) if (s > 0).any() else np.nan),
    "harmonic mean": ("number", lambda s: float(len(s[s > 0]) / (1 / s[s > 0]).sum()) if (s > 0).any() else np.nan),
    "10th percentile": ("number", lambda s: s.quantile(0.1)), "25th percentile": ("number", lambda s: s.quantile(0.25)),
    "75th percentile": ("number", lambda s: s.quantile(0.75)), "90th percentile": ("number", lambda s: s.quantile(0.9)),
    "trimmed mean (10%)": ("number", lambda s: float(s.sort_values().iloc[int(len(s) * 0.1): len(s) - int(len(s) * 0.1) or None].mean()) if len(s) else np.nan),
    "mean of non-zero values": ("number", lambda s: s[s != 0].mean()), "share above zero": ("number", lambda s: float((s > 0).mean()) if len(s) else np.nan),
    "any true (non-zero)": ("any", lambda s: bool(s.fillna(0).astype(bool).any())), "all true (non-zero)": ("any", lambda s: bool(s.fillna(0).astype(bool).all())),
    "join all as text": ("any", lambda s: _join(s, False)), "join different values as text": ("any", lambda s: _join(s, True)),
    "shortest text": ("text", lambda s: min((str(v) for v in s.dropna()), key=len, default=None)), "longest text": ("text", lambda s: max((str(v) for v in s.dropna()), key=len, default=None)),
    "earliest date": ("date", "min"), "latest date": ("date", "max"), "span of dates (days)": ("date", lambda s: (s.max() - s.min()).days if s.notna().any() else np.nan),
}
AGGREGATE_NAMES = tuple(AGGREGATES)


def aggregate_rows(df, group_by="", columns=None, how="sum", result="one row per group"):
    """Summarise columns for each group: one row per group, or the summary written onto every row."""
    if how not in AGGREGATES:
        raise ValueError("unknown summary")
    if not str(group_by).strip():
        return df
    kind, function = AGGREGATES[how]
    keys = required(df, group_by)
    candidates = [c for c in pick(df, columns) if c not in keys]
    fits = {"any": lambda s: True, "number": is_number, "text": is_text, "date": is_date}[kind]
    values = [c for c in candidates if fits(df[c])]
    if not values:
        raise ValueError(f"there are no {kind} columns to summarise" if kind != "any" else "there are no columns to summarise")
    grouped = df.groupby(keys, dropna=False, sort=False)
    if result == "repeat on every row":
        out = df.copy()
        for column in values:
            out[f"{column}_{how.split(' (')[0].replace(' ', '_')}"] = grouped[column].transform(function) if isinstance(function, str) else grouped[column].transform(lambda s: function(s))
        return out
    out = grouped[values].agg(function).reset_index()
    return out


# ---------- numbers for rows ----------

NUMBERING = ("row number", "row number from zero", "row number from the bottom", "row number in group", "row number in group from the bottom",
             "size of group", "group number", "first row of group", "last row of group", "times this value has appeared so far", "times this value appears",
             "rank (lowest first)", "rank (highest first)", "rank with ties shared (lowest)", "rank without gaps", "rank in order of appearance", "share of rows ranked below",
             "quartile (1 to 4)", "decile (1 to 10)", "percentile (1 to 100)", "share of the way through the table", "odd or even row", "every n-th row",
             "random id (number)", "unique id (UUID)", "hash of the row")


def add_numbers(df, method="row number", name="", column="", group_by="", count=2):
    """Add a column that numbers, ranks or labels the rows."""
    if method not in NUMBERING:
        raise ValueError("unknown method")
    out = df.copy()
    name = name.strip() or method.split(" (")[0].replace(" ", "_")
    by = [one(df, group_by, "group column")] if str(group_by).strip() else None
    unit = df.groupby(by, dropna=False, sort=False) if by else None
    n = len(df)
    ranks = {"rank (lowest first)": ("min", True), "rank (highest first)": ("min", False), "rank with ties shared (lowest)": ("average", True),
             "rank without gaps": ("dense", True), "rank in order of appearance": ("first", True), "share of rows ranked below": ("min", True)}
    if method == "row number":
        out[name] = np.arange(1, n + 1)
    elif method == "row number from zero":
        out[name] = np.arange(n)
    elif method == "row number from the bottom":
        out[name] = np.arange(n, 0, -1)
    elif method in ("row number in group", "row number in group from the bottom", "size of group", "group number", "first row of group", "last row of group"):
        if unit is None:
            raise ValueError("choose the group column")
        if method == "row number in group":
            out[name] = unit.cumcount() + 1
        elif method == "row number in group from the bottom":
            out[name] = unit.cumcount(ascending=False) + 1
        elif method == "size of group":
            out[name] = unit[df.columns[0]].transform("size")
        elif method == "group number":
            out[name] = unit.ngroup() + 1
        elif method == "first row of group":
            out[name] = (unit.cumcount() == 0).astype(int)
        else:
            out[name] = (unit.cumcount(ascending=False) == 0).astype(int)
    elif method in ("times this value has appeared so far", "times this value appears"):
        keys = [one(df, column, "column")] + (by or [])
        grouped = df.groupby(keys, dropna=False, sort=False)
        out[name] = grouped.cumcount() + 1 if method.endswith("so far") else grouped[keys[0]].transform("size")
    elif method in ranks:
        source = pd.to_numeric(df[one(df, column, "column to rank by")], errors="coerce") if not is_date(df[one(df, column, "column to rank by")]) else df[one(df, column, "column to rank by")]
        how, ascending = ranks[method]
        unit_rank = series = (source.groupby([df[b] for b in by], dropna=False).rank(method=how, ascending=ascending) if by else source.rank(method=how, ascending=ascending))
        if method == "share of rows ranked below":
            others = (source.groupby([df[b] for b in by], dropna=False).transform("count") - 1).clip(lower=1) if by else max(int(source.count()) - 1, 1)
            series = (unit_rank - 1) / others
        out[name] = series
    elif method in ("quartile (1 to 4)", "decile (1 to 10)", "percentile (1 to 100)"):
        parts = {"quartile (1 to 4)": 4, "decile (1 to 10)": 10, "percentile (1 to 100)": 100}[method]
        source = df[one(df, column, "column")]
        source = source if is_date(source) else pd.to_numeric(source, errors="coerce")
        position = source.rank(method="first", pct=True)
        out[name] = np.ceil(position * parts).clip(1, parts).astype("Int64")
    elif method == "share of the way through the table":
        out[name] = (np.arange(n) + 0.5) / max(n, 1)
    elif method == "odd or even row":
        out[name] = np.where(np.arange(1, n + 1) % 2 == 1, "odd", "even")
    elif method == "every n-th row":
        out[name] = ((np.arange(1, n + 1) % max(int(count), 1)) == 0).astype(int)
    elif method == "random id (number)":
        rng = np.random.default_rng(0)
        out[name] = rng.permutation(n) + 1
    elif method == "unique id (UUID)":
        out[name] = [str(uuid.uuid4()) for _ in range(n)]
    else:  # hash of the row
        out[name] = [hashlib.sha1("|".join(map(str, row)).encode()).hexdigest()[:16] for row in df.itertuples(index=False, name=None)]
    return out


# ---------- choose columns by what they hold ----------

def _share(series, test):
    present = series.dropna()
    return float(test(present).mean()) if len(present) else 0.0


CRITERIA = {  # name -> (does the column match?, what the number means)
    "unnamed": (lambda s, c, t, p: bool(re.fullmatch(r"(unnamed.*|column_?\d*|\d+|)", str(c).strip(), re.I)), ""),
    "all values missing": (lambda s, c, t, p: s.isna().all(), ""),
    "no missing values": (lambda s, c, t, p: not s.isna().any(), ""),
    "more than this percent missing": (lambda s, c, t, p: s.isna().mean() * 100 > t, "percent"),
    "less than this percent missing": (lambda s, c, t, p: s.isna().mean() * 100 < t, "percent"),
    "only one value": (lambda s, c, t, p: s.nunique(dropna=True) <= 1, ""),
    "one value fills over this percent of rows": (lambda s, c, t, p: len(s) > 0 and s.value_counts(dropna=False).iloc[0] / len(s) * 100 > t, "percent"),
    "fewer different values than": (lambda s, c, t, p: s.nunique() < t, "count"),
    "more different values than": (lambda s, c, t, p: s.nunique() > t, "count"),
    "every value different": (lambda s, c, t, p: len(s) > 1 and s.nunique() == s.notna().sum() == len(s), ""),
    "number columns": (lambda s, c, t, p: is_number(s), ""),
    "text columns": (lambda s, c, t, p: is_text(s), ""),
    "date columns": (lambda s, c, t, p: is_date(s), ""),
    "true or false columns": (lambda s, c, t, p: pd.api.types.is_bool_dtype(s), ""),
    "name matches a pattern": (lambda s, c, t, p: bool(re.search(p, str(c), re.I)), "pattern"),
    "name does not match a pattern": (lambda s, c, t, p: not re.search(p, str(c), re.I), "pattern"),
    "name is longer than": (lambda s, c, t, p: len(str(c)) > t, "count"),
    "mostly zeros (over this percent)": (lambda s, c, t, p: is_number(s) and s.notna().any() and (s == 0).sum() / s.notna().sum() * 100 > t, "percent"),
    "mostly empty text (over this percent)": (lambda s, c, t, p: is_text(s) and len(s) > 0 and s.map(lambda v: isinstance(v, str) and not v.strip()).mean() * 100 > t, "percent"),
    "has negative numbers": (lambda s, c, t, p: is_number(s) and bool((s < 0).any()), ""),
    "has decimals": (lambda s, c, t, p: is_number(s) and bool(((s.dropna() % 1) != 0).any()), ""),
    "text longer than (average characters)": (lambda s, c, t, p: is_text(s) and s.dropna().astype(str).str.len().mean() > t, "count"),
    "values contain a pattern": (lambda s, c, t, p: is_text(s) and bool(s.dropna().astype(str).str.contains(p, regex=True).any()), "pattern"),
    "is a copy of an earlier column": (None, ""),
    "range is under this value": (lambda s, c, t, p: is_number(s) and s.notna().any() and float(s.max() - s.min()) < t, "count"),
    "name has special characters": (lambda s, c, t, p: bool(re.search(r"[^\w ]", str(c))), ""),
}
CRITERIA_NAMES = tuple(CRITERIA)


def select_columns(df, action="drop", criterion="unnamed", number=50, pattern=""):
    """Keep or drop every column that matches a description."""
    if criterion not in CRITERIA:
        raise ValueError("unknown description")
    if action not in ("drop", "keep"):
        raise ValueError("unknown action")
    columns = [c for c in df.columns if c not in PROTECTED]
    if "pattern" in CRITERIA[criterion][1] and not pattern:
        out = df.copy()
        out.attrs["note"] = "Not run: write the pattern"
        return out
    if criterion == "is a copy of an earlier column":
        seen, hits = [], []
        for c in columns:
            if any(df[c].equals(df[d]) for d in seen):
                hits.append(c)
            else:
                seen.append(c)
    else:
        function = CRITERIA[criterion][0]
        try:
            hits = [c for c in columns if function(df[c], c, float(number), str(pattern))]
        except re.error as error:
            raise ValueError(f"the pattern is not valid: {error}") from None
    if action == "keep":
        if not hits:
            out = df.copy()
            out.attrs["note"] = "no column matched, so every column was kept"
            return out
        return df[[c for c in df.columns if c in hits or c in PROTECTED]].copy()
    out = df.drop(columns=hits)
    if hits:
        out.attrs["note"] = f"dropped {len(hits)}: " + ", ".join(map(str, hits[:12])) + (" …" if len(hits) > 12 else "")
    return out


# ---------- column names ----------

STYLES = ("snake_case", "camelCase", "PascalCase", "kebab-case", "UPPER_SNAKE_CASE", "lower case words", "Title Case Words", "UPPER CASE", "lower case",
          "spaces to underscores", "remove special characters", "remove accents", "ASCII letters only", "remove digits", "remove leading digits",
          "trim spaces", "add prefix", "add suffix", "remove prefix", "remove suffix", "replace text", "shorten to this many characters",
          "number repeated names", "name by position (col_1, col_2…)", "put the column kind in the name", "add the table position")


def _unique(names):
    seen, out = {}, []
    for name in names:
        if name in seen:
            seen[name] += 1
            candidate = f"{name}_{seen[name]}"
            while candidate in seen:
                seen[name] += 1
                candidate = f"{name}_{seen[name]}"
            out.append(candidate)
            seen[candidate] = 1
        else:
            seen[name] = 1
            out.append(name)
    return out


def rename_style(df, columns=None, style="snake_case", text="", replacement="", count=20):
    """Rename columns to follow a convention."""
    if style not in STYLES:
        raise ValueError("unknown style")
    chosen = set(pick(df, columns)) if columns else set(c for c in df.columns if c not in PROTECTED)
    if style in ("add prefix", "add suffix", "remove prefix", "remove suffix", "replace text") and not text:
        out = df.copy()
        out.attrs["note"] = "Not run: write the text"
        return out
    ascii_only = lambda s: unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    position = {c: i + 1 for i, c in enumerate(df.columns)}
    kinds = {c: ("number" if is_number(df[c]) else "date" if is_date(df[c]) else "text" if is_text(df[c]) else "other") for c in df.columns}
    forms = {
        "snake_case": lambda c: "_".join(w.lower() for w in _words(c)), "camelCase": lambda c: "".join(w.lower() if i == 0 else w.capitalize() for i, w in enumerate(_words(c))),
        "PascalCase": lambda c: "".join(w.capitalize() for w in _words(c)), "kebab-case": lambda c: "-".join(w.lower() for w in _words(c)),
        "UPPER_SNAKE_CASE": lambda c: "_".join(w.upper() for w in _words(c)), "lower case words": lambda c: " ".join(w.lower() for w in _words(c)),
        "Title Case Words": lambda c: " ".join(w.capitalize() for w in _words(c)), "UPPER CASE": lambda c: c.upper(), "lower case": lambda c: c.lower(),
        "spaces to underscores": lambda c: re.sub(r"\s+", "_", c.strip()), "remove special characters": lambda c: re.sub(r"[^\w ]+", "", c).strip(),
        "remove accents": lambda c: "".join(ch for ch in unicodedata.normalize("NFKD", c) if not unicodedata.combining(ch)),
        "ASCII letters only": lambda c: re.sub(r"[^A-Za-z ]+", "", ascii_only(c)).strip(), "remove digits": lambda c: re.sub(r"\d+", "", c).strip(),
        "remove leading digits": lambda c: re.sub(r"^\d+[\s_.\-]*", "", c), "trim spaces": lambda c: re.sub(r"\s+", " ", c).strip(),
        "add prefix": lambda c: text + c, "add suffix": lambda c: c + text, "remove prefix": lambda c: c[len(text):] if c.startswith(text) else c,
        "remove suffix": lambda c: c[: -len(text)] if text and c.endswith(text) else c, "replace text": lambda c: c.replace(text, replacement),
        "shorten to this many characters": lambda c: c[: max(int(count), 1)],
    }
    names = []
    for c in df.columns:
        label = str(c)
        if c in chosen:
            if style in forms:
                label = forms[style](label) or str(c)
            elif style == "name by position (col_1, col_2…)":
                label = f"col_{position[c]}"
            elif style == "put the column kind in the name":
                label = f"{label}_{kinds[c]}"
            elif style == "add the table position":
                label = f"{position[c]:02d}_{label}"
        names.append(label)
    names = _unique(names)
    out = df.copy()
    out.columns = names
    changed = sum(str(a) != b for a, b in zip(df.columns, names))
    if changed:
        out.attrs["note"] = f"{changed} column names changed"
    return out


# ---------- split text into columns ----------

SPLITS = ("by a separator", "at the first separator", "at the last separator", "by a pattern with groups", "at fixed positions", "first characters",
          "last characters", "first word", "last word", "each word", "letters and digits", "before and after a character", "email parts", "web address parts",
          "name=value pairs", "JSON keys", "list items", "text in brackets", "chunks of a fixed length", "words of a camelCase name", "date parts", "time parts",
          "IP address parts", "file path parts", "phone number parts", "decimal and whole parts")


def _parts(method, value, text, count):
    """A dict of part name -> text for one value."""
    n = max(int(count), 1)
    if method == "by a separator":
        return {str(i + 1): p for i, p in enumerate(value.split(text or ",")[:20])}
    if method == "at the first separator":
        head, _, tail = value.partition(text or ",")
        return {"before": head, "after": tail if _ else None}
    if method == "at the last separator":
        head, sep, tail = value.rpartition(text or ",")
        return {"before": head if sep else value, "after": tail if sep else None}
    if method == "by a pattern with groups":
        found = re.search(text, value)
        return {str(i + 1): g for i, g in enumerate(found.groups())} if found else {}
    if method == "at fixed positions":
        cuts = [int(x) for x in re.findall(r"\d+", text)]
        edges = [0] + cuts
        return {str(i + 1): value[a:b] for i, (a, b) in enumerate(zip(edges, edges[1:] + [None]))}
    if method == "first characters":
        return {"first": value[:n], "rest": value[n:]}
    if method == "last characters":
        return {"rest": value[: max(len(value) - n, 0)], "last": value[max(len(value) - n, 0):]}
    if method == "first word":
        words = value.split()
        return {"first_word": words[0] if words else None, "rest": " ".join(words[1:]) or None}
    if method == "last word":
        words = value.split()
        return {"rest": " ".join(words[:-1]) or None, "last_word": words[-1] if words else None}
    if method == "each word":
        return {str(i + 1): w for i, w in enumerate(value.split()[:20])}
    if method == "letters and digits":
        return {"letters": "".join(re.findall(r"[^\W\d_]+", value)) or None, "digits": "".join(re.findall(r"\d+", value)) or None}
    if method == "before and after a character":
        pivot = (text or "@")[0]
        return {"before": value.split(pivot, 1)[0], "after": value.split(pivot, 1)[1] if pivot in value else None}
    if method == "email parts":
        local, at, domain = value.rpartition("@")
        return {"name": local, "domain": domain, "top_level": domain.rsplit(".", 1)[-1] if "." in domain else None} if at else {}
    if method == "web address parts":
        try:
            u = urlsplit(value if "//" in value else "//" + value)
            return {"scheme": u.scheme or None, "host": u.hostname, "path": u.path or None, "query": u.query or None, "fragment": u.fragment or None, "port": str(u.port) if u.port else None}
        except ValueError:
            return {}
    if method == "name=value pairs":
        pairs = re.findall(r"([\w.\-]+)\s*[=:]\s*([^;&,|\n]*)", value)
        return {k: v.strip() for k, v in pairs}
    if method == "JSON keys":
        try:
            data = json.loads(value)
        except ValueError:
            return {}
        flat = {}

        def walk(prefix, item):
            if isinstance(item, dict):
                for k, v in item.items():
                    walk(f"{prefix}_{k}" if prefix else str(k), v)
            else:
                flat[prefix or "value"] = json.dumps(item) if isinstance(item, list) else item
        walk("", data)
        return flat
    if method == "list items":
        inner = value.strip().strip("[](){}")
        return {str(i + 1): p.strip().strip("'\"") for i, p in enumerate(re.split(r"\s*[,;|]\s*", inner)[:20]) if p.strip()}
    if method == "text in brackets":
        return {"inside": (re.findall(r"[\(\[\{<]([^\)\]\}>]*)[\)\]\}>]", value) or [None])[0], "outside": re.sub(r"[\(\[\{<][^\)\]\}>]*[\)\]\}>]", "", value).strip()}
    if method == "chunks of a fixed length":
        return {str(i + 1): value[a:a + n] for i, a in enumerate(range(0, min(len(value), n * 20), n))}
    if method == "words of a camelCase name":
        return {str(i + 1): w for i, w in enumerate(_words(value)[:20])}
    if method == "date parts":
        found = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", value) or None
        if found:
            return dict(zip(("year", "month", "day"), found.groups()))
        found = re.search(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", value)
        return dict(zip(("day", "month", "year"), found.groups())) if found else {}
    if method == "time parts":
        found = re.search(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", value)
        return dict(zip(("hour", "minute", "second"), found.groups())) if found else {}
    if method == "IP address parts":
        parts = value.split(".")
        return {f"octet_{i + 1}": p for i, p in enumerate(parts)} if len(parts) == 4 else {}
    if method == "file path parts":
        path = value.replace("\\", "/")
        folder, _, file = path.rpartition("/")
        stem, dot, ext = file.rpartition(".")
        return {"folder": folder or None, "file": stem if dot else file, "extension": ext if dot else None}
    if method == "phone number parts":
        digits = re.sub(r"\D", "", value)
        return {"country": digits[:-10] or None, "area": digits[-10:-7], "number": digits[-7:]} if len(digits) >= 10 else {}
    if method == "decimal and whole parts":
        whole, _, frac = value.strip().partition(".")
        return {"whole": whole, "decimal": frac or None}
    raise ValueError("unknown method")


def split_text(df, column="", method="by a separator", text="", count=1, keep="keep the original"):
    """Split one column into several, by a separator, pattern, position or meaning."""
    if method not in SPLITS:
        raise ValueError("unknown method")
    if not str(column).strip():
        return df
    if method == "by a pattern with groups":
        try:
            re.compile(text)
        except re.error as error:
            raise ValueError(f"the pattern is not valid: {error}") from None
    name = one(df, column)
    source = df[name]
    if method == "decimal and whole parts" and is_number(source):
        source = source.map(lambda v: repr(float(v)) if pd.notna(v) else v)
    rows = [_parts(method, str(v), text, count) if pd.notna(v) else {} for v in source]
    keys = list(dict.fromkeys(k for row in rows for k in row))
    if not keys:
        out = df.copy()
        out.attrs["note"] = f"nothing in {name} could be split that way"
        return out
    if len(keys) > 60:
        raise ValueError("that would make more than 60 columns")
    out = df.copy()
    for key in keys:
        label = f"{name}_{key}"
        while label in out.columns:
            label += "_new"
        out[label] = pd.Series([row.get(key) for row in rows], index=df.index, dtype=object)
    if keep == "replace it":
        out = out.drop(columns=[name])
    return out


# ---------- combine with another table ----------

COMBINES = ("add columns (keep every row)", "add columns (keep only rows found in both)", "add columns (also keep rows only in the other file)",
            "add columns (keep rows from either file)", "keep rows found in the other file", "keep rows not found in the other file",
            "add the other file's rows below", "add the other file's rows below, without repeats", "keep whole rows that are in both files",
            "remove whole rows that are in the other file", "place the files side by side", "add columns from the nearest earlier number",
            "add columns from the nearest number", "count matches in the other file", "add every pairing of rows")


def combine_tables(df, table="", method="add columns (keep every row)", key="", other_key="", columns=None, references=None):
    """Join, stack or compare with another file."""
    if method not in COMBINES:
        raise ValueError("unknown method")
    if not table:
        return df
    other = _reference(references, table)
    stack = ("add the other file's rows below", "add the other file's rows below, without repeats", "keep whole rows that are in both files",
             "remove whole rows that are in the other file", "place the files side by side", "add every pairing of rows")
    if method not in stack and not str(key).strip():
        return df
    label = str(table).rsplit(".", 1)[0]
    if method == "add the other file's rows below":
        return pd.concat([df, other], ignore_index=True)
    if method == "add the other file's rows below, without repeats":
        return pd.concat([df, other], ignore_index=True).drop_duplicates(ignore_index=True)
    if method in ("keep whole rows that are in both files", "remove whole rows that are in the other file"):
        shared = [c for c in df.columns if c in other.columns and c not in PROTECTED]
        if not shared:
            raise ValueError("the two files have no column names in common")
        left = pd.MultiIndex.from_frame(df[shared].apply(as_key))
        found = left.isin(pd.MultiIndex.from_frame(other[shared].apply(as_key)).unique())
        return df[found] if method.startswith("keep") else df[~found]
    if method == "place the files side by side":
        extra = other.rename(columns=lambda c: f"{c}_{label}" if c in df.columns else c)
        return pd.concat([df.reset_index(drop=True), extra.reset_index(drop=True)], axis=1)
    if method == "add every pairing of rows":
        if len(df) * len(other) > MAX_ROWS:
            raise ValueError("this would create more than 2 million rows")
        extra = other.rename(columns=lambda c: f"{c}_{label}" if c in df.columns else c)
        return df.merge(extra, how="cross")
    name = one(df, key, "key column")
    match = one(other, other_key or key, "key column in the other file")
    wanted = [c for c in pick(other, columns) if c != match]
    if method in ("add columns from the nearest earlier number", "add columns from the nearest number"):
        left = df.assign(__k=pd.to_numeric(df[name], errors="coerce")).dropna(subset=["__k"]).sort_values("__k")
        right = other[[match] + wanted].assign(__k=pd.to_numeric(other[match], errors="coerce")).dropna(subset=["__k"]).sort_values("__k").drop(columns=[match])
        right = right.rename(columns=lambda c: f"{c}_{label}" if c in df.columns and c != "__k" else c)
        merged = pd.merge_asof(left, right, on="__k", direction="backward" if "earlier" in method else "nearest")
        merged.index = left.index
        out = df.join(merged.drop(columns=[c for c in merged.columns if c in df.columns or c == "__k"]))
        return out
    left_keys, right_keys = _keys(df[name]), _keys(other[match])
    if method == "keep rows found in the other file":
        return df[left_keys.isin(set(right_keys.dropna())).to_numpy()]
    if method == "keep rows not found in the other file":
        return df[~left_keys.isin(set(right_keys.dropna())).to_numpy()]
    if method == "count matches in the other file":
        counts = right_keys.value_counts()
        out = df.copy()
        out[f"{name}_matches"] = left_keys.map(counts).fillna(0).astype(int)
        return out
    right = other[[match] + wanted].assign(__key=right_keys).dropna(subset=["__key"])
    right = right.rename(columns={c: f"{c}_{label}" for c in [match] + wanted if c in df.columns})
    how = {"add columns (keep every row)": "left", "add columns (keep only rows found in both)": "inner", "add columns (also keep rows only in the other file)": "right",
           "add columns (keep rows from either file)": "outer"}[method]
    merged = df.assign(__key=left_keys).merge(right, on="__key", how=how, suffixes=("", f"_{label}"))
    if len(merged) > MAX_ROWS:
        raise ValueError("this would create more than 2 million rows")
    return merged.drop(columns="__key").reset_index(drop=True)


# ---------- reshape ----------

RESHAPES = ("add a totals row", "add a totals column", "add a share-of-total column per number column", "transpose", "transpose, using the first column as the new header",
            "stack columns into one column", "wide to long by name prefix", "count table (rows by columns)", "share table (rows by columns)",
            "sum table (rows by columns)", "cumulative total per column", "difference from the row above per column", "percent change from the row above")


def reshape_table(df, method="add a totals row", columns=None, rows_by="", columns_by="", values="", name="stacked"):
    """Change the shape of the table."""
    if method not in RESHAPES:
        raise ValueError("unknown method")
    numbers = pick(df, columns, "number")
    if method == "add a totals row":
        if not numbers:
            return df
        total = {c: df[c].sum() if c in numbers else None for c in df.columns if c not in PROTECTED}
        first = next((c for c in df.columns if c not in numbers and c not in PROTECTED), None)
        if first:
            total[first] = "Total"
        return pd.concat([df, pd.DataFrame([total])], ignore_index=True)
    if method == "add a totals column":
        out = df.copy()
        if numbers:
            out["total"] = df[numbers].sum(axis=1)
        return out
    if method == "add a share-of-total column per number column":
        out = df.copy()
        for c in numbers:
            out[f"{c}_share"] = df[c] / df[c].sum() if df[c].sum() else np.nan
        return out
    if method == "cumulative total per column":
        out = df.copy()
        out[numbers] = df[numbers].cumsum() if numbers else out[numbers]
        return out
    if method == "difference from the row above per column":
        out = df.copy()
        out[numbers] = df[numbers].diff() if numbers else out[numbers]
        return out
    if method == "percent change from the row above":
        out = df.copy()
        out[numbers] = df[numbers].pct_change(fill_method=None) * 100 if numbers else out[numbers]
        return out
    if method == "transpose":
        if df.shape[0] * df.shape[1] > 2_000_000:
            raise ValueError("this table is too large to turn on its side")
        out = df.drop(columns=[c for c in PROTECTED if c in df.columns]).T.reset_index()
        out.columns = ["column"] + [f"row_{i + 1}" for i in range(out.shape[1] - 1)]
        return out
    if method == "transpose, using the first column as the new header":
        base = df.drop(columns=[c for c in PROTECTED if c in df.columns])
        if base.shape[1] < 2:
            return df
        out = base.set_index(base.columns[0]).T.reset_index()
        out.columns = ["column"] + _unique([str(c) for c in out.columns[1:]])
        return out
    if method == "stack columns into one column":
        chosen = required(df, columns)
        if len(chosen) * len(df) > MAX_ROWS:
            raise ValueError("this would create more than 2 million rows")
        stacked = pd.concat([df[c] for c in chosen], ignore_index=True)
        return pd.DataFrame({"from_column": np.repeat([str(c) for c in chosen], len(df)), name or "stacked": stacked})
    if method == "wide to long by name prefix":
        chosen = required(df, columns)
        parts = {}
        for c in chosen:
            m = re.match(r"^(.*?)[_\- ]?(\d{1,4}|[A-Za-z]+)$", str(c))
            if m and m.group(1):
                parts.setdefault(m.group(1), {})[m.group(2)] = c
        if not parts:
            raise ValueError("column names must end in a number or word, like sales_2020")
        ids = [c for c in df.columns if c not in chosen]
        frames = []
        suffixes = list(dict.fromkeys(s for group in parts.values() for s in group))
        for suffix in suffixes:
            frame = df[ids].copy()
            frame["variant"] = suffix
            for stub, group in parts.items():
                frame[stub] = df[group[suffix]] if suffix in group else np.nan
            frames.append(frame)
        out = pd.concat(frames, ignore_index=True)
        if len(out) > MAX_ROWS:
            raise ValueError("this would create more than 2 million rows")
        return out
    # count / share / sum tables
    if not str(rows_by).strip() or not str(columns_by).strip():
        return df
    r, c = one(df, rows_by, "rows column"), one(df, columns_by, "columns column")
    if df[c].nunique() > 200:
        raise ValueError("the columns column has more than 200 different values")
    if method == "sum table (rows by columns)":
        v = one(df, values, "values column")
        table = pd.crosstab(df[r], df[c], values=pd.to_numeric(df[v], errors="coerce"), aggfunc="sum").fillna(0)
    else:
        table = pd.crosstab(df[r], df[c])
        if method == "share table (rows by columns)":
            table = table.div(table.sum(axis=1).replace(0, np.nan), axis=0)
    table.columns = [f"{c}_{col}" for col in table.columns]
    return table.reset_index()
