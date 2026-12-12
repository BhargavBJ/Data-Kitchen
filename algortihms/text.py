import html
import re
import unicodedata

from algortihms.common import map_text, pick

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


def remove_punctuation(df, columns=None):
    return _each(df, columns, lambda v: re.sub(r"[^\w\s]", "", v))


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
