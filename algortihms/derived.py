"""New columns read from dates and from text."""
import math
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd

from algortihms.common import is_date, is_text, pick, required

# ---------- from dates ----------

def epoch_seconds(dates):
    """Seconds since 1970 for a date column (whatever its time unit or zone); missing dates give NaN."""
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_convert("UTC").dt.tz_localize(None)
    return (dates - pd.Timestamp("1970-01-01")).dt.total_seconds()


DATE_PARTS = ("year", "quarter", "month", "month-name", "day", "day-of-week", "weekday-name", "day-of-year", "week-of-year", "iso-year",
              "week-of-month", "is-weekend", "is-month-start", "is-month-end", "is-quarter-start", "is-quarter-end", "is-year-start",
              "is-year-end", "is-leap-year", "days-in-month", "days-to-month-end", "season", "hour", "minute", "second", "part-of-day",
              "is-business-hours", "fiscal-quarter", "fiscal-year", "unix-seconds", "days-since-1970", "julian-day", "nth-weekday-of-month",
              "days-since-today", "days-from-reference", "weeks-from-reference", "months-from-reference", "decimal-year", "century")


def _dates(df, columns):
    found = []
    for column in pick(df, columns):
        series = df[column]
        if is_text(series):
            parsed = pd.to_datetime(series, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.8:
                found.append((column, parsed))
        elif is_date(series):
            found.append((column, series))
    return found


def date_features(df, columns=None, part="year", fiscal_start=4, reference="", south="northern hemisphere"):
    """One new column for each date column, read in the way you pick."""
    if part not in DATE_PARTS:
        raise ValueError("unknown part")
    if not 1 <= int(fiscal_start) <= 12:
        raise ValueError("the financial year must start in a month from 1 to 12")
    south = str(south).startswith("south")
    out = df.copy()
    ref = pd.to_datetime(reference, errors="coerce") if str(reference).strip() else None
    if part in ("days-from-reference", "weeks-from-reference", "months-from-reference") and ref is None:
        raise ValueError("enter a reference date")
    name = part.replace("-", "_")
    for column, dates in _dates(df, columns):
        t = dates.dt
        shifted = (t.month - int(fiscal_start)) % 12
        with np.errstate(all="ignore"):
            if part in ("year", "quarter", "month", "day", "hour", "minute", "second", "day_of_year"):
                result = getattr(t, part)
            elif part == "month-name":
                result = t.month_name()
            elif part == "day-of-week":
                result = t.dayofweek
            elif part == "weekday-name":
                result = t.day_name()
            elif part == "day-of-year":
                result = t.dayofyear
            elif part == "week-of-year":
                result = t.isocalendar().week.astype("Int64")
            elif part == "iso-year":
                result = t.isocalendar().year.astype("Int64")
            elif part == "week-of-month":
                result = (t.day - 1) // 7 + 1
            elif part == "is-weekend":
                result = (t.dayofweek >= 5).astype(int)
            elif part in ("is-month-start", "is-month-end", "is-quarter-start", "is-quarter-end", "is-year-start", "is-year-end"):
                result = getattr(t, part.replace("-", "_")).astype(int)
            elif part == "is-leap-year":
                result = t.is_leap_year.astype(int)
            elif part == "days-in-month":
                result = t.days_in_month
            elif part == "days-to-month-end":
                result = t.days_in_month - t.day
            elif part == "season":
                result = ((t.month % 12) // 3).map({0: "winter", 1: "spring", 2: "summer", 3: "autumn"})
                if south:
                    result = result.map({"winter": "summer", "summer": "winter", "spring": "autumn", "autumn": "spring"})
            elif part == "part-of-day":
                result = pd.cut(t.hour, [-1, 5, 11, 17, 21, 24], labels=["night", "morning", "afternoon", "evening", "night "]).astype(str).str.strip().where(dates.notna())
            elif part == "is-business-hours":
                result = ((t.hour >= 9) & (t.hour < 17) & (t.dayofweek < 5)).astype(int)
            elif part == "fiscal-quarter":
                result = shifted // 3 + 1
            elif part == "fiscal-year":
                result = t.year + (t.month >= int(fiscal_start)).astype(int) - (1 if int(fiscal_start) == 1 else 0)
            elif part == "unix-seconds":
                result = epoch_seconds(dates)
            elif part == "days-since-1970":
                result = epoch_seconds(dates) / 86400
            elif part == "julian-day":
                result = epoch_seconds(dates) / 86400 + 2440587.5
            elif part == "nth-weekday-of-month":
                result = (t.day - 1) // 7 + 1
            elif part == "days-since-today":
                result = (pd.Timestamp.today().normalize() - dates).dt.days
            elif part == "days-from-reference":
                result = (dates - ref).dt.total_seconds() / 86400
            elif part == "weeks-from-reference":
                result = (dates - ref).dt.total_seconds() / 604800
            elif part == "months-from-reference":
                result = (t.year - ref.year) * 12 + (t.month - ref.month)
            elif part == "decimal-year":
                start = pd.to_datetime(t.year.astype("Int64").astype(str) + "-01-01", errors="coerce")
                end = pd.to_datetime((t.year.astype("Int64") + 1).astype(str) + "-01-01", errors="coerce")
                result = t.year + (dates - start) / (end - start)
            else:  # century
                result = (t.year - 1) // 100 + 1
        out[f"{column}_{name}"] = result
    return out


# ---------- from text ----------

TEXT_PARTS = ("length", "word-count", "sentence-count", "letter-count", "digit-count", "uppercase-count", "lowercase-count", "space-count",
              "punctuation-count", "special-character-count", "non-ascii-count", "unique-character-count", "average-word-length",
              "longest-word-length", "longest-repeated-run", "vowel-ratio", "uppercase-ratio", "digit-ratio", "shannon-entropy",
              "starts-with-digit", "all-capitals", "title-case", "has-url", "has-email", "has-number", "has-emoji", "count-of-pattern",
              "contains", "starts-with", "ends-with", "first-word", "last-word", "first-character", "last-character", "number-of-lines",
              "has-repeated-words", "compression-ratio", "token-hash-bucket", "syllable-count", "polysyllable-count", "average-sentence-length",
              "type-token-ratio", "flesch-reading-ease", "flesch-kincaid-grade", "gunning-fog", "smog-index", "coleman-liau-index",
              "automated-readability-index", "lix", "rix")
FLOAT_PARTS = {"average-word-length", "vowel-ratio", "uppercase-ratio", "digit-ratio", "shannon-entropy", "compression-ratio", "average-sentence-length",
               "type-token-ratio", "flesch-reading-ease", "flesch-kincaid-grade", "gunning-fog", "smog-index", "coleman-liau-index",
               "automated-readability-index", "lix", "rix"}


def syllables(word):
    """English syllables from vowel groups, with fixes for silent endings and split vowels (a close estimate, not a dictionary)."""
    word = re.sub(r"[^a-z]", "", word.casefold())
    if not word:
        return 0
    if len(word) <= 3:
        return 1
    count = len(re.findall(r"[aeiou]+|(?<=[^aeiou])y", word))
    count += len(re.findall(r"ia|io(?!n)|iu|eo|ua|ii|ea(?=t[^h])", word))  # vowels said apart: radio, idea, create
    if re.search(r"[^aeiou]e$", word) and not re.search(r"[^aeiou]le$", word):
        count -= 1  # silent e: cake
    elif re.search(r"[^aeioutd]ed$", word) or re.search(r"[^aeiouszxhg]es$", word):
        count -= 1  # walked, cakes
    return max(1, count)


def _readability(text, part):
    words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", text)
    sentences = max(1, len([s for s in re.split(r"[.!?]+(?:\s|$)", text) if re.search(r"\w", s)]))
    n = len(words)
    if part == "type-token-ratio":
        return len({w.casefold() for w in words}) / n if n else 0.0
    if part == "average-sentence-length":
        return n / sentences
    if not n:
        return None
    counts = [syllables(w) for w in words]
    total, poly = sum(counts), sum(c >= 3 for c in counts)
    letters = sum(len(w) for w in words)
    long_words = sum(len(w) > 6 for w in words)
    if part == "syllable-count":
        return total
    if part == "polysyllable-count":
        return poly
    if part == "flesch-reading-ease":
        return 206.835 - 1.015 * n / sentences - 84.6 * total / n
    if part == "flesch-kincaid-grade":
        return 0.39 * n / sentences + 11.8 * total / n - 15.59
    if part == "gunning-fog":
        return 0.4 * (n / sentences + 100 * poly / n)
    if part == "smog-index":
        return 1.043 * math.sqrt(poly * 30 / sentences) + 3.1291
    if part == "coleman-liau-index":
        return 0.0588 * (letters / n * 100) - 0.296 * (sentences / n * 100) - 15.8
    if part == "automated-readability-index":
        return 4.71 * letters / n + 0.5 * n / sentences - 21.43
    if part == "lix":
        return n / sentences + 100 * long_words / n
    return long_words / sentences  # rix
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


READABILITY = {"syllable-count", "polysyllable-count", "average-sentence-length", "type-token-ratio", "flesch-reading-ease", "flesch-kincaid-grade",
               "gunning-fog", "smog-index", "coleman-liau-index", "automated-readability-index", "lix", "rix"}


def _text_part(value, part, pattern, compiled):
    text = value if isinstance(value, str) else None
    if text is None:
        return None
    words = re.findall(r"\w+", text)
    if part == "length":
        return len(text)
    if part == "word-count":
        return len(words)
    if part == "sentence-count":
        return len([s for s in re.split(r"[.!?]+", text) if s.strip()])
    if part == "letter-count":
        return sum(c.isalpha() for c in text)
    if part == "digit-count":
        return sum(c.isdigit() for c in text)
    if part == "uppercase-count":
        return sum(c.isupper() for c in text)
    if part == "lowercase-count":
        return sum(c.islower() for c in text)
    if part == "space-count":
        return sum(c.isspace() for c in text)
    if part == "punctuation-count":
        return sum(unicodedata.category(c).startswith("P") for c in text)
    if part == "special-character-count":
        return sum(not (c.isalnum() or c.isspace()) for c in text)
    if part == "non-ascii-count":
        return sum(ord(c) > 127 for c in text)
    if part == "unique-character-count":
        return len(set(text))
    if part == "average-word-length":
        return float(np.mean([len(w) for w in words])) if words else 0.0
    if part == "longest-word-length":
        return max((len(w) for w in words), default=0)
    if part == "longest-repeated-run":
        best = run = 0
        previous = None
        for c in text:
            run = run + 1 if c == previous else 1
            best, previous = max(best, run), c
        return best
    if part == "vowel-ratio":
        letters = [c for c in text.casefold() if c.isalpha()]
        return sum(c in "aeiou" for c in letters) / len(letters) if letters else 0.0
    if part == "uppercase-ratio":
        letters = [c for c in text if c.isalpha()]
        return sum(c.isupper() for c in letters) / len(letters) if letters else 0.0
    if part == "digit-ratio":
        return sum(c.isdigit() for c in text) / len(text) if text else 0.0
    if part == "shannon-entropy":
        counts = Counter(text)
        return -sum(c / len(text) * math.log2(c / len(text)) for c in counts.values()) if text else 0.0
    if part == "starts-with-digit":
        return int(text[:1].isdigit())
    if part == "all-capitals":
        return int(text.isupper())
    if part == "title-case":
        return int(text.istitle())
    if part == "has-url":
        return int(bool(re.search(r"https?://|www\.", text)))
    if part == "has-email":
        return int(bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)))
    if part == "has-number":
        return int(any(c.isdigit() for c in text))
    if part == "has-emoji":
        return int(bool(EMOJI.search(text)))
    if part == "count-of-pattern":
        return len(compiled.findall(text)) if compiled else 0
    if part == "contains":
        return int(pattern.casefold() in text.casefold())
    if part == "starts-with":
        return int(text.casefold().startswith(pattern.casefold()))
    if part == "ends-with":
        return int(text.casefold().endswith(pattern.casefold()))
    if part == "first-word":
        return words[0] if words else None
    if part == "last-word":
        return words[-1] if words else None
    if part == "first-character":
        return text[:1] or None
    if part == "last-character":
        return text[-1:] or None
    if part == "number-of-lines":
        return len(text.splitlines()) or (1 if text else 0)
    if part == "has-repeated-words":
        lowered = [w.casefold() for w in words]
        return int(len(set(lowered)) < len(lowered))
    if part in READABILITY:
        return _readability(text, part)
    if part == "compression-ratio":
        import zlib

        raw = text.encode("utf-8")
        return len(zlib.compress(raw)) / len(raw) if raw else 0.0
    import hashlib

    return int(hashlib.md5(text.casefold().encode()).hexdigest(), 16) % 64  # token-hash-bucket


def text_features(df, columns=None, part="length", pattern=""):
    """One new number (or word) column for each text column, measured the way you pick."""
    if part not in TEXT_PARTS:
        raise ValueError("unknown part")
    if part in ("count-of-pattern", "contains", "starts-with", "ends-with") and not str(pattern):
        raise ValueError("enter the text or pattern to look for")
    compiled = None
    if part == "count-of-pattern":
        try:
            compiled = re.compile(pattern)
        except re.error as error:
            raise ValueError(f"the pattern is not valid: {error}") from None
    out = df.copy()
    name = part.replace("-", "_")
    for column in (required(df, columns) if columns else pick(df, columns, "text")):
        series = df[column]
        if not is_text(series):
            continue
        values = [_text_part(v, part, pattern, compiled) for v in series]
        result = pd.Series(values, index=df.index)
        out[f"{column}_{name}"] = result.astype("Float64") if part in FLOAT_PARTS else \
            result if part in ("first-word", "last-word", "first-character", "last-character") else result.astype("Int64")
    return out
