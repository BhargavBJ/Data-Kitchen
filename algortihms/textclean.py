"""More text cleaning for text datasets: normalising, quality filters, extra masks, extraction, chunking, tokenisers, stemmers, stop words, augmentation."""
import math
import re
import unicodedata
import zlib
from collections import Counter

import numpy as np
import pandas as pd
import regex

from algortihms.common import Learned, map_text, native, training_rows
from algortihms.nlp import STOPWORDS, WORDS, _append, _explode, _training_mask, require_text, sentences, tidy

# ---------- normalising ----------

EMOTICONS = {":)": "smile", ":-)": "smile", ":D": "laugh", ":-D": "laugh", ";)": "wink", ";-)": "wink", ":(": "sad", ":-(": "sad", ":'(": "crying",
             ":P": "playful", ":-P": "playful", ":p": "playful", ":O": "surprised", ":o": "surprised", ":|": "neutral", ":/": "unsure", ":-/": "unsure",
             "<3": "love", "</3": "heartbroken", "XD": "laugh", "xD": "laugh", "^_^": "happy", "-_-": "annoyed", "T_T": "crying", ":*": "kiss", "B)": "cool"}
SLANG = {"u": "you", "ur": "your", "r": "are", "pls": "please", "plz": "please", "thx": "thanks", "ty": "thank you", "idk": "I do not know",
         "imo": "in my opinion", "imho": "in my humble opinion", "btw": "by the way", "brb": "be right back", "lol": "laughing out loud",
         "lmao": "laughing", "omg": "oh my god", "tbh": "to be honest", "afaik": "as far as I know", "irl": "in real life", "fyi": "for your information",
         "asap": "as soon as possible", "b4": "before", "gr8": "great", "l8r": "later", "2day": "today", "2morrow": "tomorrow", "tmrw": "tomorrow",
         "msg": "message", "ppl": "people", "bc": "because", "cuz": "because", "coz": "because", "w/": "with", "w/o": "without", "wanna": "want to",
         "gonna": "going to", "gotta": "got to", "kinda": "kind of", "sorta": "sort of", "dunno": "do not know", "ya": "you", "yr": "year",
         "abt": "about", "nvm": "never mind", "np": "no problem", "smh": "shaking my head", "rn": "right now", "dm": "direct message",
         "ftw": "for the win", "jk": "just kidding", "ikr": "I know right", "ily": "I love you", "wtf": "what the heck", "bday": "birthday",
         "info": "information", "approx": "approximately", "govt": "government", "dept": "department", "mgmt": "management", "yrs": "years"}
SYMBOLS = {"&": " and ", "@": " at ", "%": " percent", "+": " plus ", "=": " equals ", "#": " number ", "$": " dollars ", "€": " euros ", "£": " pounds ",
           "°": " degrees ", "×": " times ", "÷": " divided by ", "~": " about "}
HOMOGLYPHS = str.maketrans({"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ԁ": "d", "ѕ": "s", "һ": "h",
                            "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X",
                            "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P",
                            "Τ": "T", "Υ": "Y", "Χ": "X", "ο": "o", "ν": "v", "ı": "i", "ℓ": "l", "ｅ": "e", "ａ": "a", "０": "0", "１": "1"})
LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
        "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
MONTHS = {m: i for i, m in enumerate(("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"), 1)}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
MONTHS["sept"] = 9


def number_words(n):
    """An integer in English words (up to the trillions)."""
    if n < 0:
        return "minus " + number_words(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("-" + ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return ONES[n // 100] + " hundred" + (" and " + number_words(n % 100) if n % 100 else "")
    for size, name in ((10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= size:
            rest = n % size
            return number_words(n // size) + " " + name + ((" and " if rest < 100 else " ") + number_words(rest) if rest else "")
    return str(n)


def _iso_dates(value, day_first=False):
    def numeric(m):
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        y = y + (2000 if y < 50 else 1900) if y < 100 else y
        day, month = (a, b) if day_first else (b, a)
        if not (1 <= month <= 12 and 1 <= day <= 31):
            day, month = month, day
        return f"{y:04d}-{month:02d}-{day:02d}" if 1 <= month <= 12 and 1 <= day <= 31 else m[0]

    def worded(m):
        groups = m.groupdict()
        month = MONTHS.get(groups["month"].casefold().rstrip("."))
        return f"{int(groups['year']):04d}-{month:02d}-{int(groups['day']):02d}" if month and 1 <= int(groups["day"]) <= 31 else m[0]

    month = r"(?P<month>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
    value = re.sub(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})\b", numeric, value)
    value = re.sub(rf"\b{month}\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<year>\d{{4}})\b", worded, value, flags=re.I)
    return re.sub(rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{month},?\s+(?P<year>\d{{4}})\b", worded, value, flags=re.I)


def _emoji_words(value):
    out = []
    for ch in value:
        if unicodedata.category(ch) == "So" and ord(ch) > 0x2000:
            out.append(" :" + unicodedata.name(ch, "symbol").lower().replace(" ", "_") + ": ")
        elif ch in "️‍" or 0x1F3FB <= ord(ch) <= 0x1F3FF:
            continue
        else:
            out.append(ch)
    return tidy("".join(out))


def _replace_words(value, table):
    return regex.sub(r"(?<![\w/])[\w/]+(?![\w/])", lambda m: table.get(m[0].casefold(), m[0]), value)


def _leet(value):
    return regex.sub(r"\b(?=\w*[a-zA-Z])(?=\w*\d)[\w@$!]+\b", lambda m: m[0].translate(LEET), value)


NORMALISERS = {
    "emojis to words": _emoji_words,
    "emoticons to words": lambda v: tidy(regex.sub("|".join(re.escape(k) for k in sorted(EMOTICONS, key=len, reverse=True)), lambda m: f" {EMOTICONS[m[0]]} ", v)),
    "expand chat slang and short forms": lambda v: _replace_words(v, SLANG),
    "numbers to words": lambda v: regex.sub(r"(?<![\w.,/:\-])\d{1,15}(?![\w/:]|[.,\-]\d)", lambda m: number_words(int(m[0])), v),
    "spell out symbols": lambda v: tidy("".join(SYMBOLS.get(c, c) for c in v)),
    "dates to ISO (month first)": lambda v: _iso_dates(v, False),
    "dates to ISO (day first)": lambda v: _iso_dates(v, True),
    "remove quoted replies": lambda v: tidy("\n".join(line for line in re.split(r"\n(?:On .{5,80} wrote:|-{2,} ?Original Message ?-{2,})\n", v)[0].split("\n") if not line.lstrip().startswith(">"))),
    "remove email signatures": lambda v: tidy(re.split(r"\n-- ?\n|\n(?:Sent from my \w+|Best regards|Kind regards|Regards|Cheers|Thanks),?\s*\n", v, maxsplit=1, flags=re.I)[0]),
    "remove citations": lambda v: tidy(re.sub(r"\[(?:\d+(?:[,–-]\s*\d+)*|citation needed|note \d+)\]|\((?:[A-Z][\w'-]+(?: et al\.)?(?:,? (?:and|&) [A-Z][\w'-]+)?),? \d{4}[a-z]?\)", "", v)),
    "remove text in brackets": lambda v: tidy(re.sub(r"\([^()]*\)|\[[^\[\]]*\]|\{[^{}]*\}", "", v)),
    "remove timestamps": lambda v: tidy(re.sub(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?\b|\[?\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AaPp][Mm])?\b\]?", "", v)),
    "remove code blocks": lambda v: tidy(re.sub(r"```.*?```|`[^`\n]+`|^(?: {4}|\t).+$", "", v, flags=re.S | re.M)),
    "replace look-alike letters": lambda v: v.translate(HOMOGLYPHS),
    "decode leetspeak": _leet,
    "shorten repeated punctuation": lambda v: regex.sub(r"([!?.,;:])\1+", r"\1", v),
    "remove repeated words": lambda v: regex.sub(r"\b(\w+)(?:\s+\1\b)+", r"\1", v, flags=regex.I),
    "remove lines of only symbols": lambda v: tidy("\n".join(line for line in v.split("\n") if regex.search(r"[\p{L}\p{N}]", line) or not line.strip())),
    "remove page numbers and running headers": lambda v: tidy("\n".join(line for line in v.split("\n") if not re.fullmatch(r"\s*(?:page\s+)?\d{1,4}(?:\s+(?:of|/)\s+\d{1,4})?\s*|\s*-\s*\d{1,4}\s*-\s*", line, re.I))),
    "lower case except acronyms": lambda v: regex.sub(r"\b\w+\b", lambda m: m[0] if (m[0].isupper() and 1 < len(m[0]) <= 5) else m[0].lower(), v),
    "sentence case": lambda v: regex.sub(r"(^|[.!?]\s+)(\p{Ll})", lambda m: m[1] + m[2].upper(), v.lower()),
    "transliterate to ASCII": lambda v: unicodedata.normalize("NFKD", v.translate(str.maketrans({"ß": "ss", "æ": "ae", "Æ": "AE", "ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "þ": "th"}))).encode("ascii", "ignore").decode(),
}
NORMALISE_NAMES = tuple(NORMALISERS) + ("remove lines repeated across many documents",)


def normalise_text(df, operation="emojis to words", share=5):
    """Rewrite each document in a more standard form."""
    require_text(df)
    if operation not in NORMALISE_NAMES:
        raise ValueError("unknown operation")
    out = df.copy()
    if operation == "remove lines repeated across many documents":
        texts = [v for v in df["text"] if isinstance(v, str)]
        seen = Counter(line.strip() for v in texts for line in set(v.split("\n")) if len(line.strip()) > 3)
        limit = max(2, len(texts) * float(share) / 100)
        common = {line for line, count in seen.items() if count >= limit}
        out["text"] = map_text(df["text"], lambda v: tidy("\n".join(line for line in v.split("\n") if line.strip() not in common)))
        out.attrs["note"] = f"{len(common)} lines were in at least {share}% of documents and were removed"
        return out
    out["text"] = map_text(df["text"], NORMALISERS[operation])
    return out


# ---------- quality filters ----------

def _lines(v):
    return [line for line in v.split("\n") if line.strip()]


def _top_ngram_share(words, n):
    if len(words) < n + 1:
        return 0.0
    grams = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    gram, count = grams.most_common(1)[0]
    if count < 2:  # a phrase said once is not repetition
        return 0.0
    return count * sum(len(w) for w in gram) / max(sum(len(w) for w in words), 1)


def _words(v):
    return WORDS.findall(v)


BAD_WORDS = frozenset(("fuck", "fucking", "shit", "bitch", "bastard", "asshole", "cunt", "dick", "piss", "slut", "whore", "porn", "xxx"))
QUALITY = {  # name -> (measure, rule, standard limit, what the limit means)
    "too few words": (lambda v: len(_words(v)), "below", 50, "words"),
    "too many words": (lambda v: len(_words(v)), "above", 100000, "words"),
    "odd average word length": (lambda v: abs(np.mean([len(w) for w in _words(v)]) - 6.5) if _words(v) else 99, "above", 3.5, "letters away from 3-10"),
    "too many symbols per word": (lambda v: (v.count("#") + v.count("...") + v.count("…")) / max(len(_words(v)), 1), "above", 0.1, "share"),
    "too many lines starting with bullets": (lambda v: np.mean([bool(re.match(r"\s*[•*\-–·]", line)) for line in _lines(v)]) if _lines(v) else 0, "above", 0.9, "share"),
    "too many lines ending in ellipsis": (lambda v: np.mean([line.rstrip().endswith(("...", "…")) for line in _lines(v)]) if _lines(v) else 0, "above", 0.3, "share"),
    "too few words with letters": (lambda v: np.mean([bool(regex.search(r"\p{L}", w)) for w in v.split()]) if v.split() else 0, "below", 0.8, "share"),
    "too few stop words": (lambda v: sum(w.casefold() in STOPWORDS for w in _words(v)), "below", 2, "stop words"),
    "repeated lines": (lambda v: 1 - len(set(_lines(v))) / len(_lines(v)) if _lines(v) else 0, "above", 0.3, "share"),
    "repeated paragraphs": (lambda v: 1 - len(set(p.strip() for p in v.split("\n\n") if p.strip())) / max(len([p for p in v.split("\n\n") if p.strip()]), 1), "above", 0.3, "share"),
    "one phrase repeated (top 2-grams)": (lambda v: _top_ngram_share([w.casefold() for w in _words(v)], 2), "above", 0.2, "share of characters"),
    "one phrase repeated (top 4-grams)": (lambda v: _top_ngram_share([w.casefold() for w in _words(v)], 4), "above", 0.16, "share of characters"),
    "too much upper case": (lambda v: sum(c.isupper() for c in v) / max(sum(c.isalpha() for c in v), 1), "above", 0.5, "share of letters"),
    "too many digits": (lambda v: sum(c.isdigit() for c in v) / max(len(v), 1), "above", 0.3, "share of characters"),
    "too many non-ASCII characters": (lambda v: sum(ord(c) > 127 for c in v) / max(len(v), 1), "above", 0.5, "share"),
    "too many links": (lambda v: len(re.findall(r"https?://|www\.", v)) / max(len(_words(v)), 1), "above", 0.1, "links per word"),
    "placeholder text (lorem ipsum)": (lambda v: int(bool(re.search(r"lorem ipsum", v, re.I))), "above", 0.5, "-"),
    "looks like code": (lambda v: (v.count("{") + v.count("}") + v.count(";") + v.count("()")) / max(len(_words(v)), 1), "above", 0.2, "code marks per word"),
    "web page leftovers (cookies, javascript)": (lambda v: len(re.findall(r"\b(?:cookie|javascript|terms of use|privacy policy|all rights reserved|enable js)\b", v, re.I)), "above", 0, "mentions"),
    "repeats too compressible": (lambda v: len(zlib.compress(v.encode())) / max(len(v.encode()), 1) if len(v) > 200 else 1, "below", 0.2, "compressed share"),
    "very hard to read (Flesch below)": (None, "below", 0, "reading ease"),
    "gibberish (few vowels)": (lambda v: sum(c in "aeiouAEIOU" for c in v) / max(sum(c.isascii() and c.isalpha() for c in v), 1) if sum(c.isascii() and c.isalpha() for c in v) > 20 else 0.4, "below", 0.2, "share of letters"),
    "rude words": (lambda v: sum(w.casefold() in BAD_WORDS for w in _words(v)), "above", 0, "rude words"),
}
QUALITY_NAMES = tuple(QUALITY)


def quality_filter(df, check="too few words", limit=0.0, action="remove"):
    """Drop (or flag) documents that fail a quality check used for web-scale text (C4, Gopher, RefinedWeb style)."""
    require_text(df)
    if check not in QUALITY:
        raise ValueError("unknown check")
    if action not in ("remove", "flag"):
        raise ValueError("unknown action")
    measure, rule, standard, _ = QUALITY[check]
    limit = float(limit) if limit else standard
    if check == "very hard to read (Flesch below)":
        from algortihms.derived import _readability

        def measure(v):
            score = _readability(v, "flesch-reading-ease")
            return 100 if score is None else score  # no words to judge
    values = df["text"].map(lambda v: float(measure(v)) if isinstance(v, str) else np.nan)
    failing = (values < limit) if rule == "below" else (values > limit)
    failing = failing.fillna(False).to_numpy(dtype=bool)
    out = df.copy()
    if action == "flag":
        out["quality_" + re.sub(r"\W+", "_", check).strip("_")] = failing.astype(int)
    else:
        out = out[~failing]
    out.attrs["note"] = f"{int(failing.sum())} of {len(df)} documents: {check} ({'under' if rule == 'below' else 'over'} {limit:g})"
    return out


# ---------- more things to mask ----------

MASKS = {
    "dates": (r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.? \d{1,2}(?:st|nd|rd|th)?,? \d{4}\b|\b\d{1,2}(?:st|nd|rd|th)? (?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?,? \d{4}\b", "<DATE>"),
    "street addresses": (r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl|Terrace|Close)\b\.?", "<ADDRESS>"),
    # UK postcodes anywhere; US and Indian ones only after a state code or the word zip / pin, since bare 5-6 digit numbers are often something else
    "postcodes": (r"\b[A-Z]{1,2}\d[A-Z\d]? ?\d[A-Z]{2}\b|(?<=\b[A-Z]{2} )\d{5}(?:-\d{4})?\b|(?:(?<=[Zz][Ii][Pp] )|(?<=[Zz][Ii][Pp]: )|(?<=[Pp][Ii][Nn] )|(?<=[Pp][Ii][Nn]: )|(?<=[Pp][Ii][Nn][Cc][Oo][Dd][Ee] ))[1-9]\d{2} ?\d{2,3}\b", "<POSTCODE>"),
    "secret keys and tokens": (r"\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{36,}\b|\bxox[abprs]-[A-Za-z0-9-]{10,}\b|\bsk-[A-Za-z0-9_-]{20,}\b|\bAIza[0-9A-Za-z_-]{35}\b|\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b|-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", "<SECRET>"),
    "passwords written out": (r"(?i)\b(?:password|passwd|pwd|pass|secret|api[_ ]?key)\s*[:=]\s*\S+", "<PASSWORD>"),
    "crypto wallet addresses": (r"\b(?:bc1[a-z0-9]{25,59}|[13][a-km-zA-HJ-NP-Z1-9]{25,34})\b|\b0x[a-fA-F0-9]{40}\b", "<WALLET>"),
    "MAC addresses": (r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b", "<MAC>"),
    "coordinates": (r"[-+]?\b(?:[1-8]?\d(?:\.\d{3,})|90(?:\.0+)?)\s*,\s*[-+]?(?:180(?:\.0+)?|(?:1[0-7]\d|[1-9]?\d)(?:\.\d{3,}))\b", "<COORDINATES>"),
    "names after a title": (r"\b(?:Mr|Mrs|Ms|Miss|Dr|Prof|Sir|Madam|Mx)\.? (?:[A-Z][a-z'-]+)(?: [A-Z][a-z'-]+)?", "<NAME>"),
    "vehicle registration (UK and India)": (r"\b[A-Z]{2}\d{2} ?[A-Z]{3}\b|\b[A-Z]{2} ?\d{1,2} ?[A-Z]{1,3} ?\d{4}\b", "<PLATE>"),
}
MASK_NAMES = tuple(MASKS)


def mask_more(df, kind="dates", action="replace"):
    """Mask another kind of personal or secret detail."""
    require_text(df)
    if kind not in MASKS:
        raise ValueError("unknown kind")
    pattern, placeholder = MASKS[kind]
    compiled = re.compile(pattern, re.S if kind == "secret keys and tokens" else re.I if kind == "dates" else 0)
    found = 0

    def swap(value):
        nonlocal found
        changed, count = compiled.subn("" if action == "remove" else placeholder, value)
        found += count
        return tidy(changed) if count else value

    out = df.copy()
    out["text"] = map_text(df["text"], swap)
    out.attrs["note"] = f"{found} {kind} {'removed' if action == 'remove' else 'masked'}"
    return out


# ---------- pull things out into a column ----------

ITEMS = {
    "emails": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "web addresses": r"(?:https?://|www\.)[^\s<>\"']+[^\s<>\"'.,;:!?)]",
    "hashtags": r"(?<!\w)#\w*[^\W\d_]\w*", "mentions": r"(?<![\w@])@\w{1,30}", "numbers": r"(?<![\w.])[-+]?\d+(?:[.,]\d+)*(?![\w])",
    "money amounts": r"(?:[$€£¥₹]\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s?(?:USD|EUR|GBP|INR|dollars|euros|pounds|rupees)\b)",
    "percentages": r"[-+]?\d+(?:\.\d+)?\s?%", "dates": MASKS["dates"][0], "times": r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AaPp][Mm])?\b",
    "phone numbers": r"(?<!\w)(?:\+\d{1,3}[\s-]?)?(?:\(\d{2,4}\)[\s-]?)?\d{3,5}[\s-]?\d{3,5}(?:[\s-]?\d{2,4})?(?!\w)",
    "emojis": r"[\U0001F300-\U0001FAFF☀-➿]", "capitalised phrases": r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b",
    "quoted text": r"\"([^\"\n]{2,200})\"|“([^”\n]{2,200})”", "acronyms": r"\b[A-Z]{2,6}s?\b",
}
ITEM_NAMES = tuple(ITEMS)


def extract_items(df, item="emails", keep="all, joined"):
    """Copy what is found in each document into a new column."""
    require_text(df)
    if item not in ITEMS:
        raise ValueError("unknown item")
    compiled = re.compile(ITEMS[item], re.I if item == "dates" else 0)

    def found(value):
        if not isinstance(value, str):
            return None
        hits = [m.group(0) if not m.groups() else next(g for g in m.groups() if g) for m in compiled.finditer(value)]
        if not hits:
            return None if keep != "count" else 0
        return len(hits) if keep == "count" else hits[0] if keep == "first" else " | ".join(dict.fromkeys(hits))

    out = df.copy()
    out[re.sub(r"\W+", "_", item)] = df["text"].map(found)
    return out


# ---------- cutting documents into pieces ----------

PIECES = ("paragraphs", "lines", "groups of sentences", "overlapping groups of sentences", "fixed number of characters", "markdown headings", "a pattern")


def split_documents(df, method="paragraphs", size=3, overlap=1, pattern=""):
    """One row per piece of each document; pieces remember their document."""
    require_text(df)
    if method not in PIECES:
        raise ValueError("unknown method")
    size, overlap = max(int(size), 1), max(int(overlap), 0)
    if method == "paragraphs":
        pieces = lambda v: [p.strip() for p in re.split(r"\n\s*\n", v) if p.strip()]
    elif method == "lines":
        pieces = lambda v: [line.strip() for line in v.split("\n") if line.strip()]
    elif method in ("groups of sentences", "overlapping groups of sentences"):
        step = size if method == "groups of sentences" else max(size - overlap, 1)

        def pieces(v):
            found = sentences(v)
            return [" ".join(found[i:i + size]) for i in range(0, max(len(found) - (size - step) if method != "groups of sentences" else len(found), 1), step)]
    elif method == "fixed number of characters":
        width = max(size, 20) if size > 20 else 500

        def pieces(v):
            out, start = [], 0
            while start < len(v):
                end = min(start + width, len(v))
                if end < len(v) and " " in v[start:end]:
                    end = start + v[start:end].rindex(" ")
                out.append(v[start:end].strip())
                start = end
            return [p for p in out if p]
    elif method == "markdown headings":
        pieces = lambda v: [p.strip() for p in re.split(r"(?m)^(?=#{1,6} )", v) if p.strip()]
    else:
        if not pattern:
            raise ValueError("write the pattern to split on")
        try:
            compiled = re.compile(pattern)
        except re.error as error:
            raise ValueError(f"the pattern is not valid: {error}") from None
        pieces = lambda v: [p.strip() for p in compiled.split(v) if p and p.strip()]
    return _explode(df, pieces)


# ---------- tokenisers ----------

TOKENISERS = ("whitespace", "words and punctuation (WordPunct)", "tweets (keeps emojis, hashtags, mentions)", "Penn Treebank", "syllables",
              "word pairs (bigrams)", "word triples (trigrams)", "character 3-grams", "subwords learned from training (BPE)")


def _bpe_fit(train, merges=200):
    words = Counter(w for v in train["text"] if isinstance(v, str) for w in WORDS.findall(v.casefold()))
    vocab = {tuple(w) + ("</w>",): c for w, c in words.most_common(20000)}
    learned = []
    for _ in range(int(merges)):
        pairs = Counter()
        for symbols, count in vocab.items():
            for pair in zip(symbols, symbols[1:]):
                pairs[pair] += count
        if not pairs:
            break
        best, count = pairs.most_common(1)[0]
        if count < 2:
            break
        learned.append(list(best))
        merged = {}
        for symbols, c in vocab.items():
            out, i = [], 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best:
                    out.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    out.append(symbols[i])
                    i += 1
            merged[tuple(out)] = c
        vocab = merged
    return {"merges": learned}


def _bpe_word(word, ranks):
    symbols = list(word) + ["</w>"]
    while len(symbols) > 1:
        best = min(((ranks.get((a, b), 1e9), i) for i, (a, b) in enumerate(zip(symbols, symbols[1:]))), default=(1e9, -1))
        if best[0] == 1e9:
            break
        i = best[1]
        symbols[i:i + 2] = [symbols[i] + symbols[i + 1]]
    return [s.replace("</w>", "") for s in symbols if s != "</w>"]


def _tokens(method, value, state=None):
    if method == "whitespace":
        return value.split()
    if method == "words and punctuation (WordPunct)":
        return regex.findall(r"\w+|[^\w\s]+", value)
    if method == "tweets (keeps emojis, hashtags, mentions)":
        from nltk.tokenize import TweetTokenizer

        return TweetTokenizer(preserve_case=True, reduce_len=True).tokenize(value)
    if method == "Penn Treebank":
        from nltk.tokenize import TreebankWordTokenizer

        return TreebankWordTokenizer().tokenize(value)
    if method == "syllables":
        from algortihms.derived import syllables

        out = []
        for word in WORDS.findall(value):
            n = max(syllables(word), 1)
            step = max(1, math.ceil(len(word) / n))
            out.extend(word[i:i + step] for i in range(0, len(word), step))
        return out
    if method in ("word pairs (bigrams)", "word triples (trigrams)"):
        n = 2 if "pairs" in method else 3
        words = WORDS.findall(value.casefold())
        return ["_".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    if method == "character 3-grams":
        text = re.sub(r"\s+", " ", value.casefold())
        return [text[i:i + 3] for i in range(len(text) - 2)]
    ranks = {tuple(pair): i for i, pair in enumerate(state["merges"])}
    return [piece for word in WORDS.findall(value.casefold()) for piece in _bpe_word(word, ranks)]


def _tokenise_fit(train, method="whitespace", merges=200):
    if method not in TOKENISERS:
        raise ValueError("unknown tokeniser")
    state = {"method": method}
    if method == "subwords learned from training (BPE)":
        state.update(_bpe_fit(train, merges))
    return state


def _tokenise_apply(df, state):
    require_text(df)
    out = df.copy()
    out["tokens"] = df["text"].map(lambda v: " ".join(_tokens(state["method"], v, state)) if isinstance(v, str) else None)
    return out


tokenise_with = Learned(_tokenise_fit, _tokenise_apply)


# ---------- stemmers and stop words in many languages ----------

STEMMERS = ("porter", "lancaster", "snowball english", "snowball arabic", "snowball danish", "snowball dutch", "snowball finnish", "snowball french",
            "snowball german", "snowball hungarian", "snowball italian", "snowball norwegian", "snowball portuguese", "snowball romanian",
            "snowball russian", "snowball spanish", "snowball swedish", "isri (arabic roots)", "cistem (german)", "plural -s only")


def _stemmer(method):
    from nltk.stem import ISRIStemmer, LancasterStemmer, PorterStemmer, SnowballStemmer
    from nltk.stem.cistem import Cistem

    if method == "porter":
        return PorterStemmer().stem
    if method == "lancaster":
        return LancasterStemmer().stem
    if method.startswith("snowball "):
        return SnowballStemmer(method.split(" ", 1)[1]).stem
    if method == "isri (arabic roots)":
        return ISRIStemmer().stem
    if method == "cistem (german)":
        return Cistem().stem
    return lambda w: re.sub(r"(?<=[^s])(?:ies$|es$|s$)", lambda m: "y" if m[0] == "ies" else "", w) if len(w) > 3 else w


def _keep_case(word, stem):
    """Stemmers return lower case; a word they leave alone keeps its own case."""
    return word if stem == word.lower() else stem


def stem_in_language(df, method="porter"):
    """Cut each word down to its stem, with a stemmer for the language."""
    require_text(df)
    if method not in STEMMERS:
        raise ValueError("unknown stemmer")
    stem = _stemmer(method)
    cache = {}

    def one(word):
        if word not in cache:  # each distinct word is stemmed once
            cache[word] = _keep_case(word, stem(word)) if not word.isupper() or len(word) > 5 else word
        return cache[word]

    def change(value):
        return regex.sub(r"[\p{L}\p{M}]+", lambda m: one(m[0]), value)

    out = df.copy()
    out["text"] = map_text(df["text"], change)
    return out


STOP_LANGUAGES = ("arabic", "azerbaijani", "basque", "bengali", "catalan", "chinese", "danish", "dutch", "english", "finnish", "french", "german",
                  "greek", "hebrew", "hinglish", "hungarian", "indonesian", "italian", "kazakh", "nepali", "norwegian", "portuguese", "romanian",
                  "russian", "slovene", "spanish", "swedish", "tajik", "turkish")


def remove_stopwords_in(df, language="english", keep_negations="yes"):
    """Remove the common words of a language (NLTK's lists; downloaded the first time)."""
    require_text(df)
    if language not in STOP_LANGUAGES:
        raise ValueError("unknown language")
    import nltk

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        if not nltk.download("stopwords", quiet=True):
            raise ValueError("could not download the stop word lists; check your internet connection") from None
    from nltk.corpus import stopwords

    words = set(w.casefold() for w in stopwords.words(language))
    if keep_negations == "yes":
        words -= {"no", "not", "nor", "never", "non", "ne", "pas", "nicht", "kein", "nein", "nunca", "não", "nem", "нет", "не", "لا"}
    out = df.copy()
    out["text"] = map_text(df["text"], lambda v: tidy(regex.sub(r"[\p{L}\p{M}']+", lambda m: "" if m[0].casefold() in words else m[0], v)))
    return out


# ---------- more augmentation ----------

KEYBOARD = {c: n for row in ("qwertyuiop", "asdfghjkl", "zxcvbnm") for i, c in enumerate(row) for n in [row[max(i - 1, 0)] + row[min(i + 1, len(row) - 1)]]}
OCR = {"m": "rn", "rn": "m", "l": "1", "1": "l", "O": "0", "0": "O", "e": "c", "c": "e", "S": "5", "5": "S", "B": "8", "cl": "d", "vv": "w", "h": "b"}
CONTRACT = {"do not": "don't", "does not": "doesn't", "is not": "isn't", "are not": "aren't", "cannot": "can't", "will not": "won't", "I am": "I'm",
            "it is": "it's", "you are": "you're", "they are": "they're", "we are": "we're", "did not": "didn't", "have not": "haven't"}


def _random_insert(words, random):
    from nltk.corpus import wordnet

    usable = [w for w in words if w.isascii() and w.isalpha() and len(w) > 3 and w.casefold() not in STOPWORDS]
    for _ in range(max(1, len(words) // 10)):
        if not usable:
            return
        word = str(random.choice(usable))
        options = sorted({lemma.name().replace("_", " ") for meaning in wordnet.synsets(word.lower())[:2] for lemma in meaning.lemmas() if lemma.name().lower() != word.lower()})
        if options:
            words.insert(int(random.integers(0, len(words) + 1)), str(random.choice(options)))


def _shuffle_sentences(words, random):
    text = " ".join(words)
    found = sentences(text)
    if len(found) > 1:
        words[:] = " ".join(found[i] for i in random.permutation(len(found))).split()


def _punctuation(words, random):  # AEDA: insert punctuation marks at random places
    for _ in range(max(1, len(words) // 6)):
        words.insert(int(random.integers(0, len(words) + 1)), str(random.choice([".", ",", "!", "?", ";", ":"])))


def _keyboard(words, random):
    for n in random.choice(len(words), max(1, len(words) // 10), replace=False):
        word = words[n]
        letters = [i for i, c in enumerate(word) if c.lower() in KEYBOARD]
        if letters:
            i = int(random.choice(letters))
            near = KEYBOARD[word[i].lower()]
            words[n] = word[:i] + str(random.choice(list(near))) + word[i + 1:]


def _ocr(words, random):
    for n in random.choice(len(words), max(1, len(words) // 10), replace=False):
        word = words[n]
        options = [k for k in OCR if k in word]
        if options:
            k = str(random.choice(options))
            words[n] = word.replace(k, OCR[k], 1)


def _drop_letters(words, random):
    for n in random.choice(len(words), max(1, len(words) // 10), replace=False):
        if len(words[n]) > 3:
            i = int(random.integers(1, len(words[n]) - 1))
            words[n] = words[n][:i] + words[n][i + 1:]


def _flip_case(words, random):
    for n in random.choice(len(words), max(1, len(words) // 8), replace=False):
        words[n] = words[n].swapcase()


def _contractions(words, random):
    text = " ".join(words)
    pairs = list(CONTRACT.items())
    if random.random() < 0.5:
        for long, short in pairs:
            text = re.sub(rf"\b{re.escape(long)}\b", short, text)
    else:
        for long, short in pairs:
            text = re.sub(rf"\b{re.escape(short)}\b", long, text)
    words[:] = text.split()


def _eda(words, random):
    from algortihms.nlp import CHANGES

    choice = str(random.choice(["swap words", "delete words", "synonyms", "insert"]))
    (CHANGES[choice] if choice != "insert" else _random_insert)(words, random)


MORE_CHANGES = {"insert synonyms": _random_insert, "shuffle sentences": _shuffle_sentences, "insert punctuation (AEDA)": _punctuation,
                "keyboard slips": _keyboard, "scanning (OCR) mistakes": _ocr, "drop letters": _drop_letters, "flip letter case": _flip_case,
                "contract or expand (don't / do not)": _contractions, "easy data augmentation mix (EDA)": _eda}
AUGMENT_NAMES = tuple(MORE_CHANGES)


def augment_more(df, method="insert synonyms", copies=1):
    """Add changed copies of the training documents, marked in an `augmented` column."""
    require_text(df)
    if method not in MORE_CHANGES:
        raise ValueError("unknown way of changing text")
    if not 1 <= copies <= 10:
        raise ValueError("make 1 to 10 copies")
    if method in ("insert synonyms", "easy data augmentation mix (EDA)"):
        from algortihms.nlp import nltk_data

        nltk_data("wordnet")
    rows = df[_training_mask(df) & df["text"].map(lambda v: isinstance(v, str) and len(v.split()) > 2).to_numpy(dtype=bool)]
    if len(rows) * int(copies) > 500_000:
        raise ValueError("this would add more than 500,000 rows")
    random = np.random.default_rng(0)
    made, sources = [], []
    for position, value in enumerate(rows["text"]):
        for _ in range(int(copies)):
            words = value.split()
            MORE_CHANGES[method](words, random)
            changed = " ".join(words)
            if changed != " ".join(value.split()):
                made.append(changed)
                sources.append(position)
    out = df.copy()
    if "augmented" not in out.columns:
        out["augmented"] = "no"
    extra = out.loc[rows.index[sources]].copy()
    extra["text"], extra["augmented"] = made, "yes"
    return _append(out, extra) if made else out
