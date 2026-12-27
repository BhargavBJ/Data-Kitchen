"""Many small changes to the text inside cells."""
import re
import unicodedata

import pandas as pd

from algortihms.common import is_text, map_text, pick, required

CONTRACTIONS = {"can't": "cannot", "won't": "will not", "shan't": "shall not", "n't": " not", "'re": " are", "'ve": " have", "'ll": " will",
                "'d": " would", "'m": " am", "let's": "let us", "it's": "it is", "that's": "that is", "what's": "what is", "he's": "he is",
                "she's": "she is", "there's": "there is", "here's": "here is", "who's": "who is"}
ABBREVIATIONS = {"approx": "approximately", "appt": "appointment", "asap": "as soon as possible", "dept": "department", "govt": "government",
                 "info": "information", "mgmt": "management", "min": "minimum", "max": "maximum", "misc": "miscellaneous", "no": "number",
                 "qty": "quantity", "ref": "reference", "tel": "telephone", "temp": "temperature", "vs": "versus", "w/": "with", "w/o": "without",
                 "e.g": "for example", "i.e": "that is", "etc": "and so on", "mon": "Monday", "tue": "Tuesday", "wed": "Wednesday",
                 "thu": "Thursday", "fri": "Friday", "sat": "Saturday", "sun": "Sunday"}
SMALL = {"a", "an", "and", "as", "at", "but", "by", "for", "in", "nor", "of", "on", "or", "the", "to", "up", "via", "vs"}
TRANSLITERATION = str.maketrans({"ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d",
                                 "Đ": "D", "þ": "th", "Þ": "Th", "ð": "d", "ı": "i", "ħ": "h"})


def _words(text):
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return re.findall(r"[A-Za-z0-9]+|[^\W\d_]+", spaced.replace("_", " ").replace("-", " "))


def _snake(v, **_):
    return "_".join(w.lower() for w in _words(v))


def _camel(v, **_):
    words = [w.lower() for w in _words(v)]
    return (words[0] + "".join(w.capitalize() for w in words[1:])) if words else v


def _pascal(v, **_):
    return "".join(w.capitalize() for w in _words(v))


def _kebab(v, **_):
    return "-".join(w.lower() for w in _words(v))


def _constant(v, **_):
    return "_".join(w.upper() for w in _words(v))


def _sentence(v, **_):
    return re.sub(r"(^\s*|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), v.lower())


def _smart_title(v, **_):
    words = v.lower().split()
    return " ".join(w if 0 < i < len(words) - 1 and w in SMALL else w.capitalize() for i, w in enumerate(words))


def _ascii(v, **_):
    text = unicodedata.normalize("NFKD", v.translate(TRANSLITERATION))
    return "".join(c for c in text if not unicodedata.combining(c) and ord(c) < 128)


def _collapse_characters(v, limit=2, **_):
    return re.sub(r"(.)\1{%d,}" % max(int(limit), 1), lambda m: m.group(1) * int(limit), v)


def _collapse_words(v, **_):
    return re.sub(r"\b(\w+)(\s+\1\b)+", r"\1", v, flags=re.I)


def _dedupe_words(v, **_):
    seen, out = set(), []
    for word in v.split():
        if word.casefold() not in seen:
            seen.add(word.casefold())
            out.append(word)
    return " ".join(out)


def _contractions(v, **_):
    text = v
    for short, long in sorted(CONTRACTIONS.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(re.escape(short), long, text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def _abbreviations(v, **_):
    return " ".join(ABBREVIATIONS.get(w.casefold().rstrip(".,"), w) for w in v.split())


def _spacing(v, **_):
    text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", v)
    text = re.sub(r"([,;:!?])(?=[^\s\d,;:!?\"')\]])", r"\1 ", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _first_words(v, count=1, **_):
    return " ".join(v.split()[:max(int(count), 1)])


def _last_words(v, count=1, **_):
    return " ".join(v.split()[-max(int(count), 1):])


def _cut_at_word(v, count=50, **_):
    limit = max(int(count), 1)
    if len(v) <= limit:
        return v
    cut = v[:limit]
    return (cut.rsplit(" ", 1)[0] if " " in cut and v[limit] != " " else cut).rstrip(" ,;:-")


def _between(v, left="(", right=")", remove=False, **_):
    pattern = re.escape(left) + r"(.*?)" + re.escape(right)
    if remove:
        return re.sub(r"\s{2,}", " ", re.sub(pattern, " ", v)).strip()
    found = re.search(pattern, v)
    return found.group(1) if found else None


def _stemmer(kind):
    def stem(v, **_):
        from nltk.stem import LancasterStemmer, PorterStemmer, SnowballStemmer

        stemmer = {"porter": PorterStemmer, "lancaster": LancasterStemmer, "snowball": lambda: SnowballStemmer("english")}[kind]()
        return " ".join(stemmer.stem(w) for w in re.findall(r"[^\W\d_]+|\d+", v))

    return stem


def _lemma(v, **_):
    from nltk.stem import WordNetLemmatizer

    from algortihms.nlp import nltk_data

    nltk_data("wordnet")
    lemmatizer = WordNetLemmatizer()
    return " ".join(lemmatizer.lemmatize(w.lower()) for w in re.findall(r"[^\W\d_]+|\d+", v))


def _phonetic(kind):
    def code(v, **_):
        import jellyfish

        return " ".join(getattr(jellyfish, kind)(w) for w in re.findall(r"[^\W\d_]+", v))

    return code


def _shape(v, **_):
    """The pattern of a value: letters become a or A, digits become 9. Good for seeing odd formats."""
    return re.sub(r"[a-z]", "a", re.sub(r"[A-Z]", "A", re.sub(r"\d", "9", v)))


def _first_number(v, **_):
    found = re.search(r"[-+]?\d[\d,]*\.?\d*", v)
    return found.group(0).replace(",", "") if found else None


def _all_numbers(v, **_):
    found = re.findall(r"[-+]?\d[\d,]*\.?\d*", v)
    return " ".join(n.replace(",", "") for n in found) or None


def _affix(kind):
    def work(v, text="", **_):
        if not text:
            return v
        return {"strip-prefix": lambda: v.removeprefix(text), "strip-suffix": lambda: v.removesuffix(text),
                "add-prefix": lambda: v if v.startswith(text) else text + v, "add-suffix": lambda: v if v.endswith(text) else v + text}[kind]()

    return work


OPERATIONS = {
    "snake_case": _snake, "camelCase": _camel, "PascalCase": _pascal, "kebab-case": _kebab, "CONSTANT_CASE": _constant, "Sentence case": _sentence,
    "Smart Title Case": _smart_title, "swap case": lambda v, **_: v.swapcase(),
    "remove digits": lambda v, **_: re.sub(r"\d+", "", v), "remove non-ASCII characters": lambda v, **_: v.encode("ascii", "ignore").decode(),
    "transliterate to ASCII": _ascii, "remove control characters": lambda v, **_: "".join(c for c in v if unicodedata.category(c)[0] != "C" or c in "\n\t"),
    "remove text in brackets": lambda v, **_: _between(v, "(", ")", True), "collapse repeated characters": _collapse_characters,
    "collapse repeated words": _collapse_words, "remove duplicate words": _dedupe_words,
    "sort words": lambda v, **_: " ".join(sorted(v.split(), key=str.casefold)),
    "reverse word order": lambda v, **_: " ".join(reversed(v.split())),
    "first words": _first_words, "last words": _last_words, "cut at a word": _cut_at_word,
    "remove leading zeros": lambda v, **_: re.sub(r"^0+(?=\d)", "", v), "strip trailing punctuation": lambda v, **_: v.rstrip(" .,;:!?-_"),
    "newlines to spaces": lambda v, **_: re.sub(r"\s*[\r\n]+\s*", " ", v).strip(),
    "expand contractions": _contractions, "expand abbreviations": _abbreviations, "fix spacing around punctuation": _spacing,
    "stem (Porter)": _stemmer("porter"), "stem (Lancaster)": _stemmer("lancaster"), "stem (Snowball)": _stemmer("snowball"),
    "lemmatise (WordNet)": _lemma, "sound code (Soundex)": _phonetic("soundex"), "sound code (Metaphone)": _phonetic("metaphone"),
    "sound code (NYSIIS)": _phonetic("nysiis"), "pattern shape": _shape, "first number": _first_number, "all numbers": _all_numbers,
    "text between delimiters": lambda v, left="(", right=")", **_: _between(v, left, right, False),
    "remove prefix": _affix("strip-prefix"), "remove suffix": _affix("strip-suffix"), "add prefix": _affix("add-prefix"),
    "add suffix": _affix("add-suffix"), "remove all spaces": lambda v, **_: re.sub(r"\s+", "", v), "tabs to spaces": lambda v, **_: v.replace("\t", " "),
    "keep letters and spaces": lambda v, **_: "".join(c for c in v if c.isalpha() or c.isspace()),
    "keep digits and letters": lambda v, **_: re.sub(r"[^\w]|_", "", v),
}
OPERATION_NAMES = tuple(OPERATIONS)
NEEDS_TEXT = {"remove prefix", "remove suffix", "add prefix", "add suffix"}


def transform_text(df, columns=None, operation="snake_case", count=1, text="", left="(", right=")"):
    """Change every text cell in one way."""
    if operation not in OPERATIONS:
        raise ValueError("unknown operation")
    if operation in NEEDS_TEXT and not text:
        raise ValueError("enter the text to remove or add")
    function = OPERATIONS[operation]
    settings = {"count": count, "limit": count, "text": text, "left": left, "right": right}
    out = df.copy()
    for column in required(out, columns) if columns else pick(out, columns, "text"):
        if is_text(out[column]):
            out[column] = map_text(out[column], lambda v: function(v, **settings))
    return out


def detect_language(df, columns=None, minimum=0.8):
    """Add a column with the language of the text (2-letter code), or blank when unsure."""
    from langdetect import DetectorFactory, detect_langs

    DetectorFactory.seed = 0
    out = df.copy()
    for column in required(out, columns) if columns else []:
        def guess(value):
            if not isinstance(value, str) or len(value.strip()) < 3:
                return None
            try:
                best = detect_langs(value)[0]
            except Exception:  # the library raises its own error for text with no letters
                return None
            return best.lang if best.prob >= float(minimum) else None

        out[f"{column}_language"] = [guess(v) for v in out[column]]
    return out
