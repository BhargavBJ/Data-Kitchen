"""Clean a text dataset, keeping track of which documents were removed and why."""
import pandas as pd

from algortihms import privacy
from algortihms.nlp import ANY_TAG, NON_ASCII, PLACEHOLDER, WORDS, _unscramble, key_of, tidy
from engine.tables import clean_tables
from engine.text_steps import FAMILY, RESHAPING

NAME = "dataset"


def clean(frame, steps):
    """Run (name, settings, saved) steps. Returns (cleaned, removed, report).

    `removed` lists the documents that were dropped, with the step that dropped them.
    """
    removed = []

    def observe(name, label, before, after):
        if name in RESHAPING:
            return
        gone = before.loc[before.index.difference(after.index, sort=False)]
        if len(gone):
            columns = [c for c in ("text", "label") if c in gone.columns]
            removed.append(gone[columns].assign(removed_by=label))

    frame = frame.reset_index(drop=True)
    _, cleaned, report = clean_tables([(NAME, frame)], steps, family=FAMILY, observe=observe)[0]
    empty = pd.DataFrame(columns=["text", "removed_by"])
    return cleaned.reset_index(drop=True), (pd.concat(removed, ignore_index=True) if removed else empty), report


def summarize(df):
    texts = [v for v in df["text"] if isinstance(v, str)] if "text" in df.columns else []
    words, vocabulary = 0, set()
    for value in texts:
        found = WORDS.findall(value)
        words += len(found)
        vocabulary.update(word.casefold() for word in found)
    classes = {}
    if "label" in df.columns:
        labels = df["label"].map(lambda v: str(v) if pd.notna(v) and str(v).strip() else "(no label)")
        classes = {str(name): int(count) for name, count in labels.value_counts().sort_index().items()}
    return {"documents": len(df), "words": words, "vocabulary": len(vocabulary),
            "duplicates": int(df["text"].duplicated().sum()) if len(df) else 0,
            "empty": len(df) - sum(bool(v.strip()) for v in texts), "classes": classes}


def suggest(df):
    """Steps worth running on this dataset, in the order the steps are listed."""
    texts = df["text"].map(lambda v: v if isinstance(v, str) else "")
    sample = texts.head(2000)

    def seen(found):
        return bool(sample.map(found).any())

    wanted = {
        "fix_encoding": seen(lambda v: NON_ASCII.sub(_unscramble, v) != v),
        "strip_html": seen(lambda v: bool(ANY_TAG.search(PLACEHOLDER.sub("", v)))),
        "tidy_spaces": seen(lambda v: tidy(v) != v),
        "mask_emails": seen(lambda v: bool(privacy.EMAIL.search(v))),
        "mask_urls": seen(lambda v: bool(privacy.URL.search(v))),
        "mask_cards": seen(lambda v: any(privacy.luhn(m) for m in privacy.CARD.findall(v))),
        "remove_empty": bool(texts.map(lambda v: not v.strip()).any()),
        "exact_duplicates": bool(texts.map(key_of).duplicated().any()),
    }
    if "label" in df.columns:
        labels = df["label"]
        wanted["remove_unlabelled"] = bool(labels.isna().any() and labels.notna().any())
        keys = texts.map(key_of)
        wanted["conflicting_labels"] = bool((labels.groupby(keys).nunique() > 1).any())
    # A dataset that arrives already split keeps its own test set.
    wanted["split_data"] = "split" not in df.columns and len(df) >= 20
    return [name for name in FAMILY.algorithms if wanted.get(name)]
