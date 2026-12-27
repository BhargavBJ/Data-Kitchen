"""Cleaning steps for text datasets: one document per row, in the `text` column.

`label` (the class) and `split` are used by the steps that need them. Placeholders such
as <EMAIL>, left by privacy masking, pass through the other steps unchanged.
"""
import hashlib
import html
import unicodedata

import numpy as np
import pandas as pd
import regex

from algortihms.common import Learned, map_text
from algortihms.text import parse_mapping, strip_accents

PLACEHOLDERS = ("EMAIL", "PHONE", "IP", "CARD", "ID", "URL", "USER", "NUM")
PLACEHOLDER = regex.compile(rf"(<(?:{'|'.join(PLACEHOLDERS)})>)")
# Letters, the marks that sit on them (needed for Hindi, Tamil and others) and digits.
WORD_PATTERN = r"[\p{L}\p{N}][\p{L}\p{M}\p{N}]*(?:['’][\p{L}\p{M}]+)*"
WORDS = regex.compile(WORD_PATTERN)
TOKEN = regex.compile(rf"{PLACEHOLDER.pattern[1:-1]}|{WORD_PATTERN}")


def require_text(df):
    if "text" not in df.columns:
        raise ValueError("there is no 'text' column")


def require_label(df):
    if "label" not in df.columns:
        raise ValueError("this needs labels; choose a label column in Ingredients")


def each(df, function):
    """Apply `function` to the text of every row."""
    require_text(df)
    out = df.copy()
    out["text"] = map_text(out["text"], function)
    return out


def outside_placeholders(value, function):
    parts = PLACEHOLDER.split(value)
    parts[::2] = [function(part) for part in parts[::2]]
    return "".join(parts)


def tidy(value):
    """Close up the gaps left by removing things, keeping line breaks."""
    value = regex.sub(r"[^\S\n]+", " ", value)
    value = regex.sub(r" ?\n ?", "\n", value)
    return regex.sub(r"\n{3,}", "\n\n", value).strip()


def _removing(value, pattern, replacement=""):
    """Substitute, tidying spaces only if something actually changed."""
    changed = pattern.sub(replacement, value)
    return value if changed == value else tidy(changed)


def each_word(value, function):
    """Replace each word by function(word); placeholders are left alone."""
    changed = TOKEN.sub(lambda m: m[0] if m[0].startswith("<") else function(m[0]), value)
    return value if changed == value else tidy(changed)


# ---------- fixing broken text ----------

NON_ASCII = regex.compile(r"[^\x00-\x7f]+")


def _bytes(run):
    """The bytes a Windows program would have read these characters from."""
    out = bytearray()
    for character in run:
        try:
            out += character.encode("cp1252")
        except UnicodeEncodeError:
            out += character.encode("latin-1")  # the few bytes cp1252 leaves undefined
    return bytes(out)


def _unscramble(match):
    try:
        return _bytes(match[0]).decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return match[0]  # ordinary accented text does not decode, so it is left alone


def fix_encoding(df):
    """'cafÃ©' -> 'café', 'donâ€™t' -> 'don’t': text saved as UTF-8 but read as something else."""
    return each(df, lambda v: NON_ASCII.sub(_unscramble, v))


def fix_unicode(df):
    def clean(value):
        value = unicodedata.normalize("NFKC", value.replace("\r\n", "\n").replace("\r", "\n"))
        # Zero-width joiners stay: Indian scripts and emoji depend on them.
        return "".join(c for c in value if c in "\n\t‌‍" or unicodedata.category(c) not in ("Cc", "Cf"))

    return each(df, clean)


HIDDEN_HTML = regex.compile(r"<(script|style)\b[^>]*>.*?</\1\s*>|<!--.*?-->", regex.S | regex.I)
BLOCK_TAGS = regex.compile(r"</?(?:br|p|div|li|ul|ol|tr|table|h[1-6]|blockquote|section|article)\b[^>]*>", regex.I)
ANY_TAG = regex.compile(r"</?[A-Za-z][^<>]*>|<![^<>]*>")


def strip_html(df):
    def clean(value):
        def markup(part):
            part = HIDDEN_HTML.sub(" ", part)
            part = BLOCK_TAGS.sub("\n", part)
            return ANY_TAG.sub("", part)

        changed = outside_placeholders(value, markup)
        changed = html.unescape(changed)
        return value if changed == value else tidy(changed)

    return each(df, clean)


MARKDOWN = [
    (regex.compile(r"^[ \t]*(?:```|~~~).*$", regex.M), ""),                  # code fences
    (regex.compile(r"!\[([^\]]*)\]\([^)]*\)"), r"\1"),                       # images
    (regex.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),                        # links
    (regex.compile(r"^[ \t]{0,3}#{1,6}[ \t]+", regex.M), ""),                # headings
    (regex.compile(r"^[ \t]{0,3}>[ \t]?", regex.M), ""),                     # quotes
    (regex.compile(r"^[ \t]*(?:[-*+]|\d+\.)[ \t]+", regex.M), ""),           # list markers
    (regex.compile(r"^[ \t]*(?:[-*_][ \t]*){3,}$", regex.M), ""),            # rules
    (regex.compile(r"(?<![\p{L}\p{N}])(\*\*|__|\*|_|~~)(?=\S)(.+?)(?<=\S)\1(?![\p{L}\p{N}])"), r"\2"),
    (regex.compile(r"`([^`\n]*)`"), r"\1"),
]


def remove_markdown(df):
    def clean(value):
        changed = value
        for pattern, replacement in MARKDOWN:
            changed = pattern.sub(replacement, changed)
        return value if changed == value else tidy(changed)

    return each(df, clean)


PLAIN_PUNCTUATION = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
    "–": "-", "—": "-", "―": "-", "−": "-", "…": "...", "•": "-", "·": "-",
})


def standard_punctuation(df):
    return each(df, lambda v: v.translate(PLAIN_PUNCTUATION))


def unwrap_lines(df):
    """Join lines broken by page width, keeping blank lines between paragraphs."""
    def clean(value):
        value = value.replace("\r\n", "\n").replace("\r", "\n")
        value = regex.sub(r"(\p{L})-\n(\p{Ll})", r"\1\2", value)  # exam-\nple
        return regex.sub(r"(?<!\n)[ \t]*\n(?![ \t]*\n)[ \t]*", " ", value)

    return each(df, clean)


def tidy_spaces(df, line_breaks="keep"):
    if line_breaks == "keep":
        return each(df, tidy)
    return each(df, lambda v: " ".join(v.split()))


# ---------- symbols and noise ----------

HASHTAG = regex.compile(r"(?<![\p{L}\p{N}_&])#([\p{L}\p{M}\p{N}_]*\p{L}[\p{L}\p{M}\p{N}_]*)")
CAMEL = regex.compile(r"(?<=\p{Ll})(?=\p{Lu})|(?<=\p{Lu})(?=\p{Lu}\p{Ll})|(?<=\p{L})(?=\p{N})|(?<=\p{N})(?=\p{L})")
EMOJI_PART = r"(?![©®™])\p{Extended_Pictographic}[️\U0001F3FB-\U0001F3FF]*"
EMOJI = regex.compile(rf"\p{{Regional_Indicator}}+|[#*0-9]️?⃣|{EMOJI_PART}(?:‍{EMOJI_PART})*")
NUMBER = regex.compile(r"(?<![\p{L}\p{M}\p{N}_])[+-]?\p{N}+(?:[.,]\p{N}+)*%?(?![\p{L}\p{M}\p{N}_])")


def split_hashtags(df, action="split into words"):
    """'#DataScience' -> 'Data Science', or remove hashtags altogether."""
    if action == "remove":
        return each(df, lambda v: _removing(v, HASHTAG))
    words = lambda m: " ".join(CAMEL.sub(" ", m[1].replace("_", " ")).split())
    return each(df, lambda v: HASHTAG.sub(words, v))


def remove_emojis(df):
    return each(df, lambda v: _removing(v, EMOJI))


def remove_numbers(df, action="remove"):
    replacement = "<NUM>" if action == "replace with <NUM>" else ""
    return each(df, lambda v: _removing(v, NUMBER, replacement))


def remove_punctuation(df):
    def clean(part):
        part = regex.sub(r"(?<=\p{L})['’](?=\p{L})", "", part)  # don't -> dont, not 'don t'
        return regex.sub(r"[^\p{L}\p{M}\p{N}\s‌‍]+", " ", part)

    def run(value):
        changed = outside_placeholders(value, clean)
        return value if changed == value else tidy(changed)

    return each(df, run)


def squeeze_repeats(df, keep=2):
    """'sooooo good!!!!!' -> 'soo good!'"""
    if keep < 1:
        raise ValueError("keep at least 1 letter")

    def clean(value):
        value = regex.sub(r"(\p{L})\1{2,}", lambda m: m[1] * int(keep), value)
        value = regex.sub(r"\.{4,}", "...", value)
        return regex.sub(r"([!?,;:_=*~-])\1+", r"\1", value)

    return each(df, clean)


# ---------- normalising ----------

def change_case(df, case="lower"):
    functions = {"lower": str.lower, "upper": str.upper, "title": str.title}
    if case not in functions:
        raise ValueError("case must be lower, upper or title")
    return each(df, lambda v: outside_placeholders(v, functions[case]))


def remove_accents(df):
    """'café' -> 'cafe'. Only Latin letters are touched."""
    return each(df, strip_accents)


SPECIAL_CONTRACTIONS = {"can't": "cannot", "won't": "will not", "shan't": "shall not", "ain't": "is not",
                        "let's": "let us", "y'all": "you all"}
CONTRACTION = regex.compile(r"\b(\p{L}+)(n['’]t|['’](?:re|ve|ll|m|d|s))\b", regex.I)
ENDINGS = {"n't": " not", "'re": " are", "'ve": " have", "'ll": " will", "'m": " am", "'d": " would", "'s": " is"}
# "'s" usually marks ownership, so only expand it where it can only mean "is".
IS_AFTER = {"it", "that", "what", "there", "here", "he", "she", "who", "where", "how"}


def expand_contractions(df):
    def expand(match):
        word, stem = match[0].replace("’", "'"), match[1]
        ending = match[2].replace("’", "'").lower()
        special = SPECIAL_CONTRACTIONS.get(word.lower())
        if special:
            return special.capitalize() if word[0].isupper() else special
        if ending == "'s" and stem.lower() not in IS_AFTER:
            return match[0]
        full = ENDINGS[ending]
        return stem + (full.upper() if word.isupper() and len(stem) > 1 else full)

    return each(df, lambda v: CONTRACTION.sub(expand, v))


def spell_correct(df):
    """English spelling. Names and jargon can be changed too."""
    from spellchecker import SpellChecker

    # One wrong letter only: looking two letters away takes hours on a large dataset.
    checker, fixes = SpellChecker(distance=1), {}

    def fix(word):
        if len(word) < 3 or not word.isascii() or not word.isalpha() or word[0].isupper():
            return word  # likely a name, an abbreviation or another language
        if word not in fixes:
            fixes[word] = word if checker.known([word]) else (checker.correction(word) or word)
        return fixes[word]

    return each(df, lambda v: each_word(v, fix))


# ---------- filtering ----------

def key_of(value):
    """Text reduced to its words, so that case, spacing and punctuation do not matter."""
    words = WORDS.findall(unicodedata.normalize("NFKC", value).casefold())
    return " ".join(words) or value.strip()


def _texts(df):
    require_text(df)
    return df["text"].map(lambda v: v if isinstance(v, str) else "")


def remove_empty(df):
    """Rows with no text left, or nothing but punctuation and spaces."""
    keep = _texts(df).map(lambda v: bool(WORDS.search(v) or EMOJI.search(v)))
    return df[keep.to_numpy(dtype=bool)]


def filter_length(df, measure="words", minimum=3, maximum=""):
    texts = _texts(df)
    size = texts.map(lambda v: len(TOKEN.findall(v)) if measure == "words" else len(v.strip()))
    keep = size >= minimum
    if str(maximum).strip():
        limit = pd.to_numeric(maximum, errors="coerce")
        if pd.isna(limit):
            raise ValueError("the maximum must be a number")
        keep &= size <= limit
    return df[keep.to_numpy(dtype=bool)]


def filter_pattern(df, pattern="", action="remove matches"):
    """Remove, or keep only, the documents that match a regular expression."""
    if not pattern:
        return df
    try:
        compiled = regex.compile(pattern, regex.I)
        found = _texts(df).map(lambda v: bool(compiled.search(v, timeout=2))).to_numpy(dtype=bool)
    except regex.error as error:
        raise ValueError(f"the pattern is not valid: {error}") from None
    except TimeoutError:
        raise ValueError("the pattern takes too long; make it simpler") from None
    return df[~found if action == "remove matches" else found]


# Scripts written without spaces, where counting words says nothing.
NO_SPACES = regex.compile(r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Thai}]{8}")


def _other_language(value, wanted):
    """The language of a text that is clearly in none of the wanted ones, else None.

    Guesses on short text are often wrong, so anything doubtful is kept.
    """
    from langdetect import LangDetectException, detect_langs

    sample = " ".join(PLACEHOLDER.sub(" ", value).split())[:600]
    if len(sample.split()) < 4 and not NO_SPACES.search(sample):
        return None
    try:
        guesses = detect_langs(sample)
    except LangDetectException:  # nothing but digits or symbols
        return None
    ours = sum(g.prob for g in guesses if g.lang in wanted or g.lang.split("-")[0] in wanted)
    return guesses[0].lang if ours < 0.1 and guesses[0].prob >= 0.9 else None


def keep_languages(df, languages="en"):
    """Remove documents clearly written in another language. Codes such as en, fr, hi."""
    from langdetect import DetectorFactory

    wanted = {code.strip().lower() for code in str(languages).split(",") if code.strip()}
    if not wanted:
        return df
    texts = _texts(df)
    if len(texts) > 100_000:
        raise ValueError("language detection is limited to 100,000 documents")
    DetectorFactory.seed = 0  # the same answer every time
    known = {}
    for value in texts:
        if value not in known:
            known[value] = _other_language(value, wanted)
    found = texts.map(known)
    out = df[found.isna().to_numpy(dtype=bool)]
    others = found.dropna().value_counts().head(5)
    out.attrs["note"] = "Removed languages: " + ", ".join(f"{code} {count}" for code, count in others.items()) if len(others) else ""
    return out


def _best_first(df):
    """Row positions, preferring to keep test copies, then validation, then the earliest."""
    if "split" not in df.columns:
        return range(len(df))
    order = {"test": 0, "validation": 1}
    return sorted(range(len(df)), key=lambda i: order.get(str(df["split"].iloc[i]), 2))


def exact_duplicates(df, ignore="case, spacing and punctuation"):
    texts = _texts(df)
    keys = [key_of(v) for v in texts] if ignore == "case, spacing and punctuation" else list(texts)
    keep, seen = np.ones(len(df), dtype=bool), set()
    for position in _best_first(df):
        if keys[position] in seen:
            keep[position] = False
        seen.add(keys[position])
    return df[keep]


SIGNATURE, BANDS = 64, 16
MIX_A = np.random.default_rng(1).integers(1, 2**31 - 1, SIGNATURE, dtype=np.uint64)
MIX_B = np.random.default_rng(2).integers(0, 2**31 - 1, SIGNATURE, dtype=np.uint64)


def _shingles(value):
    """Overlapping pieces: word triples for long documents, five characters for short ones."""
    words = WORDS.findall(value.casefold())
    if len(words) > 50:
        return {" ".join(words[i:i + 3]) for i in range(len(words) - 2)}
    joined = " ".join(words)
    return {joined[i:i + 5] for i in range(max(1, len(joined) - 4))} if joined else set()


def _signature(pieces):
    hashes = np.fromiter((int.from_bytes(hashlib.blake2b(p.encode(), digest_size=4).digest(), "big") >> 1
                          for p in pieces), dtype=np.uint64, count=len(pieces))
    return ((hashes[:, None] * MIX_A + MIX_B) % np.uint64(2**31 - 1)).min(axis=0)


def near_duplicates(df, similarity=80):
    """Drop documents that are nearly the same as one already kept (MinHash, then an exact check)."""
    if not 50 <= similarity <= 100:
        raise ValueError("similarity must be between 50 and 100")
    texts = list(_texts(df))
    if len(texts) > 50_000:
        raise ValueError("near-duplicate search is limited to 50,000 documents")
    keep = np.ones(len(df), dtype=bool)
    buckets = [{} for _ in range(BANDS)]
    width = SIGNATURE // BANDS
    for position in _best_first(df):
        pieces = _shingles(texts[position])
        if not pieces:
            continue
        signature = _signature(pieces)
        keys = [signature[n * width:(n + 1) * width].tobytes() for n in range(BANDS)]
        candidates = {other for n, key in enumerate(keys) for other in buckets[n].get(key, ())}
        for other in candidates:
            theirs = _shingles(texts[other])
            if len(pieces & theirs) / len(pieces | theirs) >= similarity / 100:
                keep[position] = False
                break
        if keep[position]:
            for n, key in enumerate(keys):
                buckets[n].setdefault(key, []).append(position)
    return df[keep]


def _labels(df):
    require_label(df)
    return df["label"].map(lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else None)


def remove_unlabelled(df):
    keep = _labels(df).notna().to_numpy(dtype=bool)
    if len(df) and not keep.any():
        raise ValueError("no document has a label, so this would remove everything")
    return df[keep]


def conflicting_labels(df):
    """The same text filed under different classes: remove every copy."""
    labels = _labels(df)
    keys = _texts(df).map(key_of)
    found = labels.groupby(keys).nunique()
    return df[~keys.isin(found[found > 1].index).to_numpy(dtype=bool)]


def rename_labels(df, mapping=""):
    """'old => new' per line. An empty new name removes those rows."""
    changes = parse_mapping(mapping)
    if not changes:
        return df
    labels = _labels(df)
    renamed = labels.map(lambda v: changes.get(v.casefold(), v) if isinstance(v, str) else v)
    removed = labels.notna() & renamed.isna()
    out = df[~removed.to_numpy(dtype=bool)].copy()
    out["label"] = renamed[~removed]
    return out


def drop_rare_labels(df, minimum=10):
    labels = _labels(df)
    counts = labels.value_counts()
    rare = set(counts[counts < minimum].index)
    return df[~labels.isin(rare).to_numpy(dtype=bool)]


# ---------- words ----------

NEGATIONS = {"no", "not", "nor", "never", "cannot"}
STOPWORDS = frozenset((
    "a about above after again against all am an and any are as at be because been before being below between both "
    "but by could did do does doing down during each few for from further had has have having he her here hers "
    "herself him himself his how i if in into is it its itself just me more most my myself of off on once only or "
    "other our ours ourselves out over own same she should so some such than that the their theirs them themselves "
    "then there these they this those through to too under until up very was we were what when where which while "
    "who whom why will with would you your yours yourself yourselves").split())


def remove_stopwords(df, extra="", keep_negations="yes"):
    words = set(STOPWORDS) | {w.strip().casefold() for w in str(extra).split(",") if w.strip()}
    if keep_negations != "yes":
        words |= NEGATIONS
    return each(df, lambda v: each_word(v, lambda w: "" if w.casefold() in words else w))


def _rare_fit(train, minimum=2):
    require_text(train)
    counts = {}
    for value in train["text"]:
        if isinstance(value, str):
            for word in WORDS.findall(value):
                counts[word.casefold()] = counts.get(word.casefold(), 0) + 1
    return {"words": sorted(word for word, count in counts.items() if count >= minimum)}


def _rare_apply(df, state):
    known = set(state["words"])
    return each(df, lambda v: each_word(v, lambda w: w if w.casefold() in known else ""))


remove_rare_words = Learned(_rare_fit, _rare_apply)


def stem_words(df):
    """'running', 'runs' -> 'run' (English)."""
    from nltk.stem.snowball import SnowballStemmer

    stemmer, known = SnowballStemmer("english"), {}

    def stem(word):
        if not (word.isascii() and word.isalpha()):
            return word
        if word not in known:
            known[word] = stemmer.stem(word)
        return known[word]

    return each(df, lambda v: each_word(v, stem))


RESOURCES = {"wordnet": "corpora/wordnet.zip", "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng"}


def nltk_data(*names):
    """Fetch NLTK's word lists the first time they are needed."""
    import nltk

    for name in names:
        try:
            nltk.data.find(RESOURCES[name])
        except LookupError:
            if not nltk.download(name, quiet=True):
                raise ValueError("could not download the English word data; check your internet connection") from None


def lemmatise(df):
    """'mice were running' -> 'mouse be run' (English dictionary forms)."""
    nltk_data("wordnet", "averaged_perceptron_tagger_eng")
    from nltk import pos_tag
    from nltk.stem import WordNetLemmatizer

    lemmatizer, known = WordNetLemmatizer(), {}
    kinds = {"N": "n", "V": "v", "J": "a", "R": "r"}

    def lemma(word, tag):
        if tag.startswith("NNP") or not (word.isascii() and word.isalpha()):
            return word  # names stay as they are
        key = (word.lower(), kinds.get(tag[0], "n"))
        if key not in known:
            known[key] = lemmatizer.lemmatize(*key)
        return word if known[key] == word.lower() else known[key]

    def clean(value):
        words = [m for m in TOKEN.findall(value) if not m.startswith("<")]
        forms = iter([lemma(word, tag) for word, tag in pos_tag(words)])
        return each_word(value, lambda word: next(forms))

    return each(df, clean)


PIECES = regex.compile(rf"{PLACEHOLDER.pattern[1:-1]}|{WORD_PATTERN}|[^\s\p{{L}}\p{{M}}\p{{N}}]")


def tokenise(df, keep="words"):
    """Add the tokens (separated by spaces) and how many there are."""
    pattern = TOKEN if keep == "words" else PIECES
    found = [pattern.findall(v) for v in _texts(df)]
    out = df.copy()
    out["tokens"] = [" ".join(tokens) for tokens in found]
    out["token_count"] = [len(tokens) for tokens in found]
    return out


SENTENCE_END = regex.compile(r"(?<=[.!?…।][\"'”’)\]]{0,2})\s+|(?<=[。！？])\s*|\n\s*\n")
ABBREVIATION = regex.compile(r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|e\.g|i\.e|no|fig)|\b\p{Lu})\.$", regex.I)


def sentences(value):
    out = []
    for piece in (p.strip() for p in SENTENCE_END.split(value)):
        if not piece:
            continue
        if out and ABBREVIATION.search(out[-1]):
            out[-1] = f"{out[-1]} {piece}"
        else:
            out.append(piece)
    return out


def _explode(df, pieces_of):
    """One row per piece. `doc` remembers which document each came from."""
    require_text(df)
    documents = df["doc"] if "doc" in df.columns else pd.Series(np.arange(1, len(df) + 1), index=df.index)
    pieces = [(pieces_of(v) or [v]) if isinstance(v, str) else [v] for v in df["text"]]
    counts = [len(p) for p in pieces]
    if sum(counts) > 500_000:
        raise ValueError("this would make more than 500,000 rows")
    out = df.iloc[np.repeat(np.arange(len(df)), counts)].copy()
    out["text"] = [piece for group in pieces for piece in group]
    out["doc"] = np.repeat(documents.to_numpy(), counts)
    out["part"] = out.groupby("doc", sort=False).cumcount() + 1
    return out.reset_index(drop=True)


def split_sentences(df):
    return _explode(df, sentences)


def chunk_text(df, words=200, overlap=20):
    """Cut long documents into pieces of at most `words` words that overlap a little."""
    if words < 1 or not 0 <= overlap < words:
        raise ValueError("the overlap must be smaller than the chunk size")
    size, step = int(words), int(words) - int(overlap)

    def chunks(value):
        spans = [m.span() for m in regex.finditer(r"\S+", value)]
        if len(spans) <= size:
            return [value]
        out = []
        for start in range(0, len(spans), step):
            window = spans[start:start + size]
            out.append(value[window[0][0]:window[-1][1]])
            if start + size >= len(spans):
                break
        return out

    return _explode(df, chunks)


# ---------- preparing for training ----------

def _groups(df):
    """Rows that must stay together: pieces of one document, or copies of one text."""
    keys = df["doc"].astype(str) if "doc" in df.columns else _texts(df).map(key_of)
    codes = pd.factorize(keys)[0]
    order = np.argsort(codes, kind="stable")
    return np.split(order, np.cumsum(np.bincount(codes))[:-1]) if len(df) else []


def _strata(df):
    """Groups by class, so each split gets the same mix."""
    labels = df["label"].astype(str).to_numpy() if "label" in df.columns else np.full(len(df), "")
    out = {}
    for group in _groups(df):
        out.setdefault(labels[group[0]], []).append(group)
    return out


def split_data(df, validation=15, test=15):
    """Add a `split` column. Same class mix in each; copies and chunks of a document stay together."""
    require_text(df)
    if validation < 0 or test < 0 or validation + test >= 100:
        raise ValueError("validation plus test must be below 100")
    random = np.random.default_rng(0)
    split = np.full(len(df), "train", dtype=object)
    for groups in _strata(df).values():
        total = sum(len(g) for g in groups)
        wanted = {"test": total * test / 100, "validation": total * validation / 100}
        taken = {"test": 0, "validation": 0}
        for n in random.permutation(len(groups)):
            for name in ("test", "validation"):
                if taken[name] + len(groups[n]) / 2 < wanted[name]:
                    split[groups[n]] = name
                    taken[name] += len(groups[n])
                    break
    out = df.copy()
    out["split"] = split
    return out


def kfold(df, folds=5):
    require_text(df)
    if folds < 2:
        raise ValueError("there must be at least 2 folds")
    random = np.random.default_rng(0)
    fold, sizes = np.zeros(len(df), dtype=int), np.zeros(int(folds), dtype=int)
    for groups in _strata(df).values():
        inside = np.zeros(int(folds), dtype=int)  # of this class, per fold
        for n in random.permutation(len(groups)):
            chosen = np.lexsort((sizes, inside))[0]
            fold[groups[n]] = chosen + 1
            inside[chosen] += len(groups[n])
            sizes[chosen] += len(groups[n])
    out = df.copy()
    out["fold"] = fold
    return out


def _training_mask(df):
    if "split" in df.columns:
        return (df["split"].astype(str) == "train").to_numpy(dtype=bool)
    return np.ones(len(df), dtype=bool)


def _append(df, rows):
    """Add rows under new index values, so they are not mistaken for the originals."""
    start = int(df.index.max()) + 1 if len(df) else 0
    rows.index = range(start, start + len(rows))
    return pd.concat([df, rows])


def balance_classes(df, method="undersample"):
    """Even out the classes of the training rows; validation and test rows stay as they are."""
    labels = _labels(df)
    training = _training_mask(df) & labels.notna().to_numpy()
    counts = labels[training].value_counts()
    if len(counts) < 2:
        return df
    if len(counts) > 100:
        raise ValueError("there are more than 100 classes")
    goal = int(counts.min() if method == "undersample" else counts.max())
    if goal * len(counts) > 1_000_000:
        raise ValueError("balancing would create more than a million rows")
    random = np.random.default_rng(0)
    drop, extra = [], []
    for label in counts.index:
        positions = np.flatnonzero(training & (labels == label).to_numpy())
        if len(positions) > goal:
            drop.extend(random.choice(positions, len(positions) - goal, replace=False))
        elif len(positions) < goal:
            extra.extend(random.choice(positions, goal - len(positions)))
    keep = np.ones(len(df), dtype=bool)
    keep[drop] = False
    return _append(df[keep], df.iloc[extra].copy()) if extra else df[keep]


def _swap(words, random):
    a, b = random.choice(len(words), 2, replace=False)
    words[a], words[b] = words[b], words[a]


def _delete(words, random):
    for n in sorted(random.choice(len(words), max(1, len(words) // 10), replace=False), reverse=True):
        del words[n]


def _typo(words, random):
    for n in random.choice(len(words), max(1, len(words) // 10), replace=False):
        word = words[n]
        if len(word) > 3 and word.isalpha():
            at = random.integers(1, len(word) - 2)
            words[n] = word[:at] + word[at + 1] + word[at] + word[at + 2:]


def _synonyms(words, random):
    from nltk.corpus import wordnet

    usable = [n for n, w in enumerate(words) if w.isascii() and w.isalpha() and len(w) > 3 and w.casefold() not in STOPWORDS]
    changed, goal = 0, max(1, len(words) // 10)
    for n in random.permutation(usable):
        found = sorted({lemma.name().replace("_", " ") for meaning in wordnet.synsets(words[n].lower())[:2]
                        for lemma in meaning.lemmas() if lemma.name().lower() != words[n].lower()})
        if found:
            words[n] = str(random.choice(found))
            changed += 1
        if changed >= goal:
            break


CHANGES = {"swap words": _swap, "delete words": _delete, "typing mistakes": _typo, "synonyms": _synonyms}


def augment(df, method="swap words", copies=1):
    """Add slightly changed copies of the training documents. An `augmented` column marks them."""
    require_text(df)
    if method not in CHANGES:
        raise ValueError("unknown way of changing text")
    if not 1 <= copies <= 10:
        raise ValueError("make 1 to 10 copies")
    if method == "synonyms":
        nltk_data("wordnet")
    rows = df[_training_mask(df) & df["text"].map(lambda v: isinstance(v, str) and len(v.split()) > 2).to_numpy(dtype=bool)]
    if len(rows) * int(copies) > 500_000:
        raise ValueError("this would add more than 500,000 rows")
    random = np.random.default_rng(0)
    made, sources = [], []
    for position, value in enumerate(rows["text"]):
        for _ in range(int(copies)):
            words = value.split()
            CHANGES[method](words, random)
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
