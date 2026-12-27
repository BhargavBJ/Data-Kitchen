import difflib
import html
import ipaddress
import re
import unicodedata
from urllib.parse import urlsplit

import pandas as pd
import regex

from algortihms.common import is_number, map_text, one, pick, put, required

MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "nil", "missing", "unknown", "error", "?", "-", "--", "#n/a"}
EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


def _each(df, columns, function):
    out = df.copy()
    for column in pick(out, columns, "text"):
        out[column] = map_text(out[column], function)
    return out


def normalize_column_names(df):
    """'First Name ' -> 'first_name', keeping names unique."""
    names = []
    for column in df.columns:
        name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(column).strip())
        name = re.sub(r"[^\w]+", "_", name.lower()).strip("_") or "column"
        unique, number = name, 2
        while unique in names:
            unique, number = f"{name}_{number}", number + 1
        names.append(unique)
    out = df.copy()
    out.columns = names
    return out


def trim_whitespace(df, columns=None):
    return _each(df, columns, lambda v: " ".join(v.split()))


def missing_tokens(df, columns=None, extra=""):
    tokens = MISSING_TOKENS | {t.strip().casefold() for t in extra.split(",") if t.strip()}
    return _each(df, columns, lambda v: None if v.strip().casefold() in tokens else v)


def change_case(df, columns=None, case="lower"):
    functions = {"lower": str.lower, "upper": str.upper, "title": str.title}
    if case not in functions:
        raise ValueError("case must be lower, upper or title")
    return _each(df, columns, functions[case])


def unify_categories(df, columns=None):
    """Merge spellings that differ only in case or spacing into the most common one."""
    out = df.copy()
    for column in pick(out, columns, "text"):
        key = lambda v: " ".join(v.split()).casefold()
        counts = out[column][out[column].map(lambda v: isinstance(v, str))].value_counts()
        best = {}
        for value in counts.index:  # most common first
            best.setdefault(key(value), value)
        out[column] = map_text(out[column], lambda v: best[key(v)])
    return out


# Python's \w leaves out the marks that Hindi, Tamil and others write vowels with.
PUNCTUATION = regex.compile(r"[^\p{L}\p{M}\p{N}_\s\u200c\u200d]")


def remove_punctuation(df, columns=None):
    return _each(df, columns, lambda v: PUNCTUATION.sub("", v))


def remove_html(df, columns=None):
    return _each(df, columns, lambda v: html.unescape(re.sub(r"<[^<>]+>", "", v)))


def fix_unicode(df, columns=None):
    def clean(value):
        value = unicodedata.normalize("NFKC", value)
        return "".join(c for c in value if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cf"))

    return _each(df, columns, clean)


def invalid_emails(df, columns=None):
    out = df.copy()
    chosen = pick(out, columns) if columns else [c for c in out.columns if "mail" in str(c).lower()]
    for column in chosen:
        out[column] = map_text(out[column], lambda v: v if EMAIL.fullmatch(v.strip()) else None)
    return out


# ---------- replacing and reshaping values ----------

STOPWORDS = set("a an and are as at be but by for from has have he her his i if in is it its of on or our "
                "she so that the their them there they this to was we were will with you your".split())
NOISE = {
    "urls": re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE),
    "mentions": re.compile(r"(?<!\w)@\w+"),
    "hashtags": re.compile(r"(?<!\w)#\w+"),
    "emojis": re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF⬀-⯿️‍]+"),
}
UNITS = {  # unit -> (family, size in the family's base unit)
    "mm": ("length", .001), "cm": ("length", .01), "m": ("length", 1), "km": ("length", 1000),
    "in": ("length", .0254), "ft": ("length", .3048), "yd": ("length", .9144), "mi": ("length", 1609.344),
    "mg": ("mass", 1e-6), "g": ("mass", .001), "kg": ("mass", 1), "t": ("mass", 1000),
    "oz": ("mass", .028349523125), "lb": ("mass", .45359237),
    "ml": ("volume", .001), "l": ("volume", 1), "gal": ("volume", 3.785411784),
    "c": ("temperature", 1), "f": ("temperature", 1), "k": ("temperature", 1),
}
SPELLED = {"inch": "in", "inches": "in", "feet": "ft", "foot": "ft", "meter": "m", "meters": "m", "metres": "m",
           "kgs": "kg", "kilograms": "kg", "grams": "g", "gm": "g", "lbs": "lb", "pounds": "lb", "ounces": "oz",
           "litre": "l", "litres": "l", "liter": "l", "liters": "l", "miles": "mi", "kms": "km",
           "celsius": "c", "fahrenheit": "f", "kelvin": "k", "°c": "c", "°f": "f"}
MEASURE = re.compile(r"^\s*(-?\d[\d,]*\.?\d*)\s*([°a-zA-Z]*)\.?\s*$")
POSTCODES = {
    "US": r"\d{5}(-\d{4})?", "IN": r"[1-9]\d{2} ?\d{3}", "GB": r"[A-Z]{1,2}\d[A-Z\d]? ?\d[A-Z]{2}",
    "CA": r"[A-Z]\d[A-Z] ?\d[A-Z]\d", "DE": r"\d{5}", "FR": r"\d{5}", "AU": r"\d{4}", "JP": r"\d{3}-?\d{4}",
    "BR": r"\d{5}-?\d{3}",
}
COUNTRY_ALIASES = {"usa": "US", "u.s.a.": "US", "u.s.": "US", "america": "US", "uk": "GB", "u.k.": "GB",
                   "england": "GB", "scotland": "GB", "wales": "GB", "russia": "RU", "south korea": "KR",
                   "north korea": "KP", "iran": "IR", "vietnam": "VN", "uae": "AE", "ivory coast": "CI",
                   "turkey": "TR", "bolivia": "BO", "venezuela": "VE", "tanzania": "TZ", "syria": "SY",
                   "czech republic": "CZ", "holland": "NL"}


def replace_values(df, columns=None, find="", replace=""):
    """Replace whole values; an empty replacement makes them missing."""
    if not str(find):
        return df
    out = df.copy()
    for column in pick(out, columns):
        matches = out[column].astype("string").str.strip().str.casefold() == str(find).strip().casefold()
        matches = matches.fillna(False).astype(bool)
        if matches.any():
            out[column] = put(out[column], matches, None if replace == "" else replace)
    return out


def parse_mapping(text):
    """Lines of 'old => new' as {old: new}."""
    mapping = {}
    for line in filter(None, (line.strip() for line in str(text).splitlines())):
        old, separator, new = line.partition("=>")
        if not separator:
            raise ValueError(f"write each line as old => new (got '{line}')")
        mapping[old.strip().casefold()] = new.strip() or None
    return mapping


def map_values(df, column="", mapping=""):
    """Change many values at once."""
    found = parse_mapping(mapping)
    if not str(column).strip() or not found:
        return df
    name = one(df, column)
    out = df.copy()
    keys = out[name].astype("string").str.strip().str.casefold()
    hits = keys.isin(found).fillna(False).astype(bool)
    if hits.any():
        out[name] = put(out[name], hits, [found[key] for key in keys[hits]])
    return out


def similar_groups(series, similarity=85):
    """Spellings that look like the same thing: [{to, values: [[spelling, count]]}].

    The most common spelling of each group comes first and is the suggested one.
    """
    counts = series[series.map(lambda v: isinstance(v, str))].value_counts()
    if len(counts) > 3000:
        raise ValueError("this column has too many different values to compare (over 3,000)")
    simple = lambda v: re.sub(r"[^\w]+", "", unicodedata.normalize("NFKD", v).casefold())
    groups = {}  # simplified representative -> [(value, count)]
    for value, count in counts.items():  # most common first
        key = simple(value)
        if not key:
            continue
        match = key if key in groups else next(iter(difflib.get_close_matches(key, groups, n=1, cutoff=similarity / 100)), None)
        # Very short words and differing numbers are usually different things.
        if match is not None and match != key and (len(key) < 4 or re.findall(r"\d+", key) != re.findall(r"\d+", match)):
            match = None
        groups.setdefault(match or key, []).append((value, int(count)))
    return [{"to": found[0][0], "values": [list(v) for v in found]} for found in groups.values() if len(found) > 1]


def group_similar(df, columns=None, similarity=85):
    """Replace near-identical spellings with the most common one."""
    out = df.copy()
    for column in pick(out, columns, "text") if not columns else required(out, columns):
        if not columns and out[column].nunique() > 500:  # free text, not categories
            continue
        best = {value: group["to"] for group in similar_groups(out[column], similarity) for value, _ in group["values"]}
        if best:
            out[column] = map_text(out[column], lambda v: best.get(v, v))
    return out


def regex_replace(df, columns=None, pattern="", replacement=""):
    if not pattern:
        return df
    try:
        compiled = re.compile(pattern)
        return _each(df, columns, lambda v: compiled.sub(replacement, v))
    except re.error as error:
        raise ValueError(f"the pattern is not valid: {error}") from None


def extract_pattern(df, column="", pattern="", name="extracted"):
    """Copy the part of the text that matches into a new column."""
    if not str(column).strip() or not pattern:
        return df
    source = one(df, column)
    try:
        compiled = re.compile(pattern)
    except re.error as error:
        raise ValueError(f"the pattern is not valid: {error}") from None

    def first(value):
        found = compiled.search(value)
        if not found:
            return None
        return found.group(1) if compiled.groups else found.group(0)

    out = df.copy()
    out[name.strip() or "extracted"] = [first(v) if isinstance(v, str) else None for v in out[source]]
    return out


def strip_accents(value, form="NFD"):
    """Drop accents from Latin letters only: marks in other scripts carry meaning."""
    out, latin = [], False
    for character in unicodedata.normalize(form, value):
        if unicodedata.combining(character):
            if latin:
                continue
        else:
            latin = character.isalpha() and unicodedata.name(character, "").startswith("LATIN")
        out.append(character)
    return unicodedata.normalize("NFC", "".join(out))


def remove_accents(df, columns=None):
    return _each(df, columns, lambda v: strip_accents(v, "NFKD"))


def remove_noise(df, columns=None, what="all"):
    """Web addresses, @mentions, #hashtags and emojis."""
    patterns = list(NOISE.values()) if what == "all" else [NOISE[what]]

    def clean(value):
        changed = value
        for pattern in patterns:
            changed = pattern.sub("", changed)
        return value if changed == value else " ".join(changed.split())

    return _each(df, columns, clean)


def pad_text(df, columns=None, width=6, character="0"):
    """'42' -> '000042', for codes that lost their leading zeros."""
    out = df.copy()
    fill = (character or "0")[0]
    for column in required(out, columns):
        text = out[column].astype("string")
        if is_number(out[column]):
            text = text.str.replace(r"\.0$", "", regex=True)
        padded = text.str.rjust(int(width), fill)
        out[column] = padded.astype(object).where(padded.notna(), None)
    return out


def cut_text(df, columns=None, length=100):
    if length < 1:
        raise ValueError("the length must be at least 1")
    return _each(df, columns, lambda v: v[:int(length)])


def keep_digits(df, columns=None):
    """Strip everything but digits, e.g. from phone numbers or codes."""
    required(df, columns)
    return _each(df, columns, lambda v: re.sub(r"\D", "", v) or None)


def standard_phone(df, columns=None, digits=10):
    out = df.copy()
    for column in required(out, columns):
        text = out[column].astype("string").str.replace(r"\.0$", "", regex=True).str.replace(r"\D", "", regex=True)
        tail = text.str[-int(digits):].astype(object)
        out[column] = tail.where((text.str.len() >= int(digits)).fillna(False).astype(bool), None)
    return out


def phone_by_country(df, columns=None, country="IN"):
    """Check against the country's numbering rules and write as +<code><number>."""
    import phonenumbers

    region = country.strip().upper()
    if region not in phonenumbers.SUPPORTED_REGIONS:
        raise ValueError(f"'{country}' is not a country code; use e.g. IN, US, GB")

    def clean(value):
        if pd.isna(value):
            return None
        try:
            number = phonenumbers.parse(re.sub(r"\.0$", "", str(value)), region)
        except phonenumbers.NumberParseException:
            return None
        if not phonenumbers.is_valid_number(number):
            return None
        return phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164)

    out = df.copy()
    for column in required(out, columns):
        out[column] = pd.Series([clean(v) for v in out[column]], index=out.index, dtype=object)
    return out


def remove_stopwords(df, columns=None):
    required(df, columns)
    return _each(df, columns, lambda v: " ".join(w for w in v.split() if w.casefold() not in STOPWORDS))


def spell_correct(df, columns=None):
    """Fix English spelling in the chosen columns. Names and jargon can be changed too."""
    from spellchecker import SpellChecker

    checker = SpellChecker()
    fixes = {}

    def fix(match):
        word = match.group(0)
        if len(word) < 3 or (word[0].isupper() and word[1:].islower()) or word.isupper():
            return word  # likely a name or an abbreviation
        if word not in fixes:
            known = checker.known([word.lower()])
            fixes[word] = word if known else (checker.correction(word.lower()) or word)
        return fixes[word]

    required(df, columns)
    return _each(df, columns, lambda v: re.sub(r"[A-Za-z]+", fix, v))


# ---------- numbers written as text ----------

def percentages(df, columns=None):
    """'45%' -> 0.45"""
    out = df.copy()
    for column in pick(out, columns, "text"):
        text = out[column].astype("string").str.strip()
        marked = text.str.endswith("%").fillna(False).astype(bool)
        if not marked.any():
            continue
        numbers = pd.to_numeric(text.str.rstrip("%").str.replace(",", "", regex=False).astype(object), errors="coerce")
        out[column] = numbers.where(~marked, numbers / 100)
    return out


def _convert(value, unit, target):
    if UNITS[unit][0] == "temperature":
        celsius = value if unit == "c" else (value - 32) * 5 / 9 if unit == "f" else value - 273.15
        return celsius if target == "c" else celsius * 9 / 5 + 32 if target == "f" else celsius + 273.15
    return value * UNITS[unit][1] / UNITS[target][1]


def convert_units(df, columns=None, to="kg", assume=""):
    """'5 lb', '2.3kg' -> numbers in one unit. Bare numbers are read as `assume`."""
    target = to.strip().lower()
    target = SPELLED.get(target, target)
    bare = SPELLED.get(assume.strip().lower(), assume.strip().lower()) or target
    if target not in UNITS or bare not in UNITS:
        raise ValueError(f"known units are: {', '.join(UNITS)}")

    def convert(value):
        if pd.isna(value):
            return None
        found = MEASURE.match(str(value))
        if not found:
            return None
        number = float(found.group(1).replace(",", ""))
        unit = found.group(2).lower()
        unit = SPELLED.get(unit, unit) or bare
        if unit not in UNITS or UNITS[unit][0] != UNITS[target][0]:
            return None
        return round(_convert(number, unit, target), 6)

    out = df.copy()
    for column in required(out, columns):
        out[column] = pd.Series([convert(v) for v in out[column]], index=out.index, dtype=float)
    return out


# ---------- checking formats ----------

def _valid(value, kind, country):
    value = value.strip()
    if kind == "url":
        parts = urlsplit(value if "://" in value else f"http://{value}")
        return bool(parts.scheme in ("http", "https", "ftp") and re.fullmatch(r"[\w.-]+\.[A-Za-z]{2,}(:\d+)?", parts.netloc))
    if kind == "ip address":
        try:
            ipaddress.ip_address(value)
            return True
        except ValueError:
            return False
    return bool(re.fullmatch(POSTCODES[country], value.upper()))


def validate_format(df, columns=None, kind="url", country="US"):
    """Blank values that are not a well formed URL, IP address or postcode."""
    region = country.strip().upper()
    if kind == "postcode" and region not in POSTCODES:
        raise ValueError(f"postcodes can be checked for: {', '.join(POSTCODES)}")
    out = df.copy()
    for column in required(out, columns):
        text = out[column].astype("string")
        if is_number(out[column]):
            text = text.str.replace(r"\.0$", "", regex=True)
        bad = text.map(lambda v: not _valid(v, kind, region), na_action="ignore").fillna(False).astype(bool)
        if bad.any():
            out[column] = put(out[column], bad, None)
    return out


def split_names(df, column="", title="yes"):
    """'Dr. Ada M. Lovelace' or 'Lovelace, Ada' -> first, middle and last name."""
    if not str(column).strip():
        return df
    name = one(df, column)

    def parts(value):
        if not isinstance(value, str) or not value.strip():
            return None, None, None
        text = value.strip()
        if text.count(",") == 1:
            last, rest = text.split(",")
            text = f"{rest.strip()} {last.strip()}"
        words = text.split()
        if words and words[0].rstrip(".").casefold() in {"mr", "mrs", "ms", "miss", "dr", "prof", "sir"}:
            words = words[1:]
        if not words:
            return None, None, None
        return words[0], " ".join(words[1:-1]) or None, words[-1] if len(words) > 1 else None

    found = [parts(v) for v in df[name]]
    out = df.copy()
    for position, label in enumerate(("first_name", "middle_name", "last_name")):
        out[f"{name}_{label}"] = [f[position] for f in found]
    return out


def country_codes(df, columns=None, to="alpha-2"):
    """Country names and spellings -> ISO codes, or one standard name."""
    import pycountry

    cache = {}

    def convert(value):
        key = value.strip()
        if key not in cache:
            alias = COUNTRY_ALIASES.get(key.casefold())
            try:
                found = pycountry.countries.lookup(alias or key)
            except LookupError:
                found = None
            cache[key] = None if found is None else {
                "alpha-2": found.alpha_2, "alpha-3": found.alpha_3,
                "name": getattr(found, "common_name", found.name),
            }[to]
        return cache[key] or value  # unknown names are left as they were

    required(df, columns)
    return _each(df, columns, convert)
