"""Finding the same thing written twice: string similarity, blocking, clustering and choosing what to keep."""
import re
import unicodedata

import numpy as np
import pandas as pd

from algortihms.common import PROTECTED, as_list, is_date, one, pick, required

MAX_BLOCK = 3000
SLOW_BLOCK = 600  # measures written in Python compare far fewer pairs per second


# ---------- how alike two pieces of text are (each gives 0 to 100) ----------

def _tokens(text):
    return re.findall(r"\w+", text.casefold())


def _grams(text, n=3):
    text = f" {text.casefold()} "
    return {text[i:i + n] for i in range(max(len(text) - n + 1, 1))}


def _jaccard_tokens(a, b):
    x, y = set(_tokens(a)), set(_tokens(b))
    return 100 * len(x & y) / len(x | y) if x | y else 100.0


def _jaccard_grams(a, b):
    x, y = _grams(a), _grams(b)
    return 100 * len(x & y) / len(x | y)


def _dice_bigrams(a, b):
    x, y = _grams(a, 2), _grams(b, 2)
    return 100 * 2 * len(x & y) / (len(x) + len(y))


def _cosine_grams(a, b):
    from collections import Counter

    x, y = Counter(_grams(a)), Counter(_grams(b))
    dot = sum(x[g] * y[g] for g in x)
    norm = (sum(v * v for v in x.values()) * sum(v * v for v in y.values())) ** 0.5
    return 100 * dot / norm if norm else 0.0


def _overlap_tokens(a, b):
    x, y = set(_tokens(a)), set(_tokens(b))
    return 100 * len(x & y) / min(len(x), len(y)) if x and y else 0.0


def _monge_elkan(a, b):
    from rapidfuzz.distance import JaroWinkler

    x, y = _tokens(a), _tokens(b)
    if not x or not y:
        return 0.0
    left = np.mean([max(JaroWinkler.similarity(p, q) for q in y) for p in x])
    right = np.mean([max(JaroWinkler.similarity(p, q) for p in x) for q in y])
    return 100 * (left + right) / 2


def _same_sound(code):
    def score(a, b):
        import jellyfish

        words_a, words_b = _tokens(a), _tokens(b)
        if not words_a or not words_b:
            return 0.0
        return 100.0 if [getattr(jellyfish, code)(w) for w in words_a] == [getattr(jellyfish, code)(w) for w in words_b] else 0.0

    return score


def _longest_common_substring(a, b):
    from difflib import SequenceMatcher

    match = SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
    return 100 * match.size / max(len(a), len(b), 1)


def _smith_waterman(a, b):
    """Best matching stretch inside both texts (local alignment), scaled by the shorter text."""
    from rapidfuzz.distance import LCSseq  # a fast stand-in for the alignment score when texts are long

    if len(a) * len(b) > 40000:
        return 100 * LCSseq.normalized_similarity(a, b)
    previous, best = [0] * (len(b) + 1), 0
    for x in a:
        current = [0]
        for j, y in enumerate(b, 1):
            value = max(0, previous[j - 1] + (2 if x == y else -1), previous[j] - 1, current[j - 1] - 1)
            current.append(value)
            best = max(best, value)
        previous = current
    return 100 * best / (2 * min(len(a), len(b))) if a and b else 0.0


def _library_metrics():
    from rapidfuzz import fuzz
    from rapidfuzz.distance import (DamerauLevenshtein, Hamming, Indel, Jaro, JaroWinkler, LCSseq, Levenshtein, OSA, Postfix, Prefix)

    def normal(module):
        return module.normalized_similarity, 1  # scores 0 to 1

    return {"levenshtein": normal(Levenshtein), "damerau-levenshtein": normal(DamerauLevenshtein), "optimal-string-alignment": normal(OSA),
            "jaro": normal(Jaro), "jaro-winkler": normal(JaroWinkler), "hamming": normal(Hamming),
            "indel": normal(Indel), "longest-common-subsequence": normal(LCSseq), "common-prefix": normal(Prefix), "common-suffix": normal(Postfix),
            "ratio": (fuzz.ratio, 100), "partial-ratio": (fuzz.partial_ratio, 100), "token-sort-ratio": (fuzz.token_sort_ratio, 100),
            "token-set-ratio": (fuzz.token_set_ratio, 100), "token-ratio": (fuzz.token_ratio, 100), "weighted-ratio": (fuzz.WRatio, 100),
            "quick-ratio": (fuzz.QRatio, 100)}


def scorer(metric):
    """(function giving 0-100 for two texts, the library function and its scale if it has one)."""
    library = _library_metrics()
    if metric in library:
        function, scale = library[metric]
        return (lambda a, b: (100 / scale) * function(a, b)), (function, scale)
    return _own_metrics()[metric], None


def _own_metrics():
    found = {}
    found.update({"jaccard-tokens": _jaccard_tokens, "jaccard-3grams": _jaccard_grams, "dice-bigrams": _dice_bigrams,
                  "cosine-3grams": _cosine_grams, "overlap-tokens": _overlap_tokens, "monge-elkan": _monge_elkan,
                  "same-soundex": _same_sound("soundex"), "same-metaphone": _same_sound("metaphone"), "same-nysiis": _same_sound("nysiis"),
                  "longest-common-substring": _longest_common_substring, "smith-waterman": _smith_waterman})
    return found


METRICS = ("levenshtein", "damerau-levenshtein", "optimal-string-alignment", "jaro", "jaro-winkler", "hamming", "indel",
           "longest-common-subsequence", "common-prefix", "common-suffix", "ratio", "partial-ratio", "token-sort-ratio", "token-set-ratio",
           "token-ratio", "weighted-ratio", "quick-ratio", "jaccard-tokens", "jaccard-3grams", "dice-bigrams", "cosine-3grams",
           "overlap-tokens", "monge-elkan", "same-soundex", "same-metaphone", "same-nysiis", "longest-common-substring", "smith-waterman")
BLOCKINGS = ("none", "same-first-letters", "sorted-neighbourhood", "soundex", "metaphone", "shared-rare-word", "minhash-lsh", "canopy")
CLUSTERINGS = ("connected", "leader", "complete-link")
KEEPS = ("first", "last", "most-complete", "longest-text", "newest", "oldest", "merge-fill-blanks", "merge-most-common", "flag-only")


def _normal(value):
    text = unicodedata.normalize("NFKD", str(value)).casefold()
    return re.sub(r"\s+", " ", "".join(c for c in text if not unicodedata.combining(c))).strip()


def _row_keys(df, columns):
    parts = [df[c].map(lambda v: _normal(v) if pd.notna(v) else "") for c in columns]
    keys = parts[0]
    for part in parts[1:]:
        keys = keys + " " + part
    return keys.str.strip()


# ---------- which pairs are worth comparing ----------

def _blocks(keys, blocking, window, original_order):
    """Lists of positions (into `keys`) that should be compared with each other."""
    n = len(keys)
    if blocking == "none":
        if n > MAX_BLOCK:
            raise ValueError(f"{n} different values is too many to compare all pairs; pick a blocking method")
        return [np.arange(n)]
    if blocking == "same-first-letters":
        groups = {}
        for i, key in enumerate(keys):
            groups.setdefault(key[:3], []).append(i)
        return [np.array(g) for g in groups.values() if len(g) > 1]
    if blocking == "sorted-neighbourhood":  # sort by the text, compare each with the next few
        order = np.argsort(np.array(keys, dtype=object), kind="stable")
        reverse = np.argsort(np.array([k[::-1] for k in keys], dtype=object), kind="stable")
        return [("window", order, int(window)), ("window", reverse, int(window))]
    if blocking in ("soundex", "metaphone"):
        import jellyfish

        encode = getattr(jellyfish, blocking)
        groups = {}
        for i, key in enumerate(keys):
            words = _tokens(key)
            code = tuple(sorted(encode(w) for w in words[:3])) if words else ("",)
            groups.setdefault(code, []).append(i)
        return [np.array(g) for g in groups.values() if len(g) > 1]
    if blocking == "shared-rare-word":
        index = {}
        for i, key in enumerate(keys):
            for word in set(_tokens(key)):
                index.setdefault(word, []).append(i)
        limit = max(int(np.sqrt(n)) * 2, 20)
        return [np.array(g) for g in index.values() if 1 < len(g) <= limit]
    if blocking == "minhash-lsh":
        random = np.random.default_rng(0)
        bands, rows = 20, 3
        prime = (1 << 61) - 1
        a, b = random.integers(1, prime, bands * rows, dtype=np.int64), random.integers(0, prime, bands * rows, dtype=np.int64)
        buckets = {}
        for i, key in enumerate(keys):
            shingles = np.array([hash(g) % prime for g in _grams(key)], dtype=object)
            signature = np.array([min(((int(x) * int(p) + int(q)) % prime) for x in shingles) for p, q in zip(a, b)])
            for band in range(bands):
                buckets.setdefault((band, tuple(signature[band * rows:(band + 1) * rows])), []).append(i)
        return [np.array(g) for g in buckets.values() if 1 < len(g) <= MAX_BLOCK]
    if blocking == "canopy":  # cheap overlap of words puts rows in loose neighbourhoods; exact comparisons happen inside them
        index = {}
        for i, key in enumerate(keys):
            for word in set(_tokens(key)):
                index.setdefault(word, set()).add(i)
        remaining, out = set(range(n)), []
        while remaining:
            centre = min(remaining)
            words = set(_tokens(keys[centre]))
            near = set().union(*(index.get(w, set()) for w in words)) if words else {centre}
            near = near if len(near) <= MAX_BLOCK else set(sorted(near)[:MAX_BLOCK])
            out.append(np.array(sorted(near | {centre})))
            tight = {i for i in near if len(words & set(_tokens(keys[i]))) >= max(len(words) * 0.8, 1)}
            remaining -= tight | {centre}
        return out
    raise ValueError("unknown blocking method")


def matching_pairs(keys, metric, similarity, blocking="none", window=5):
    """(i, j, score) for every pair of different keys that look alike."""
    from rapidfuzz import process

    pair_score, native = scorer(metric)
    pairs = {}
    for block in _blocks(keys, blocking, window, None):
        if isinstance(block, tuple):  # sorted neighbourhood
            _, order, width = block
            for at in range(len(order)):
                for other in range(at + 1, min(at + width, len(order))):
                    i, j = sorted((int(order[at]), int(order[other])))
                    if (i, j) not in pairs:
                        score = pair_score(keys[i], keys[j])
                        if score >= similarity:
                            pairs[(i, j)] = score
            continue
        if len(block) < 2:
            continue
        if len(block) > MAX_BLOCK:
            raise ValueError("a group of look-alikes is too large to compare; use a stricter blocking method")
        if not native and len(block) > SLOW_BLOCK:
            raise ValueError(f"this measure is slow, so it compares at most {SLOW_BLOCK} different values at once; pick a blocking method or a faster measure")
        words = [keys[i] for i in block]
        if native:
            function, scale = native
            matrix = process.cdist(words, words, scorer=function, score_cutoff=similarity / 100 * scale, dtype=np.float32, workers=1) * (100 / scale)
        else:
            matrix = process.cdist(words, words, scorer=lambda a, b, **k: pair_score(a, b), dtype=np.float32, workers=1)
        rows, cols = np.nonzero(np.triu(matrix >= similarity, 1))
        for r, c in zip(rows, cols):
            i, j = sorted((int(block[r]), int(block[c])))
            pairs[(i, j)] = float(matrix[r, c])
    return [(i, j, s) for (i, j), s in pairs.items()]


def _cluster(count, pairs, how):
    parent = list(range(count))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if how == "connected":
        for i, j, _ in pairs:
            parent[find(i)] = find(j)
        return [find(i) for i in range(count)]
    near = {}
    for i, j, s in pairs:
        near.setdefault(i, {})[j] = s
        near.setdefault(j, {})[i] = s
    label = list(range(count))
    members = {}
    for i in range(count):  # earlier keys lead
        candidates = sorted(((s, j) for j, s in near.get(i, {}).items() if j < i), reverse=True)
        joined = None
        for _, j in candidates:
            leader = label[j]
            if how == "leader" and leader == j:
                joined = leader
                break
            if how == "complete-link" and all(m in near.get(i, {}) for m in members.get(leader, [leader])):
                joined = leader
                break
        if joined is not None:
            label[i] = joined
            members.setdefault(joined, [joined]).append(i)
    return label


def _completeness(df):
    return df.notna().sum(axis=1).to_numpy()


def _survivors(df, groups, keep, date_column):
    """Choose or build one row for each group of look-alikes."""
    out = df.copy()
    drop = np.zeros(len(df), dtype=bool)
    order = np.arange(len(df))
    ratio = _completeness(df)
    longest = df.astype("string").fillna("").apply(lambda column: column.str.len()).sum(axis=1).to_numpy()
    when = None
    if keep in ("newest", "oldest"):
        when = df[one(df, date_column, "date column")]
        when = (when if is_date(when) else pd.to_datetime(when, errors="coerce", format="mixed")).to_numpy()
    for members in groups:
        members = np.asarray(members)
        if keep == "first" or keep == "merge-fill-blanks" or keep == "merge-most-common":
            chosen = members[0]
        elif keep == "last":
            chosen = members[-1]
        elif keep == "most-complete":
            chosen = members[np.argmax(ratio[members])]
        elif keep == "longest-text":
            chosen = members[np.argmax(longest[members])]
        else:
            stamps = pd.Series(when[members])
            chosen = members[int(stamps.idxmax() if keep == "newest" else stamps.idxmin())] if stamps.notna().any() else members[0]
        if keep in ("merge-fill-blanks", "merge-most-common"):
            part = df.iloc[members]
            for column in df.columns:
                if column in PROTECTED:
                    continue
                if keep == "merge-fill-blanks":
                    present = part[column].dropna()
                    if pd.isna(df.iloc[chosen][column]) and len(present):
                        out.iat[chosen, df.columns.get_loc(column)] = present.iloc[0]
                else:
                    mode = part[column].dropna().mode()
                    if len(mode):
                        out.iat[chosen, df.columns.get_loc(column)] = mode.iloc[0]
        drop[members] = True
        drop[chosen] = False
    return out, drop


def fuzzy_dedupe(df, columns=None, metric="jaro-winkler", similarity=90, blocking="none", window=5, clustering="connected",
                 keep="first", date_column=""):
    """Find rows that describe the same thing written differently, then keep one of each group."""
    if metric not in METRICS or blocking not in BLOCKINGS or clustering not in CLUSTERINGS or keep not in KEEPS:
        raise ValueError("unknown option")
    if not 0 < similarity <= 100:
        raise ValueError("similarity must be between 1 and 100")
    if not as_list(columns):
        return df
    names = required(df, columns)
    rowkeys = _row_keys(df, names)
    unique = rowkeys.drop_duplicates()
    unique = unique[unique.str.len() > 0]
    keys = unique.tolist()
    position = {key: i for i, key in enumerate(keys)}
    pairs = matching_pairs(keys, metric, float(similarity), blocking, window)
    labels = _cluster(len(keys), pairs, clustering)
    # exact copies of one key are always together; look-alike keys join through their label
    by_label = {}
    for i, row_key in enumerate(rowkeys):
        if row_key in position:
            by_label.setdefault(labels[position[row_key]], []).append(i)
    groups = [members for members in by_label.values() if len(members) > 1]
    for members in groups:
        members.sort()
    if keep == "flag-only":
        out = df.copy()
        group_id = np.full(len(df), 0)
        for number, members in enumerate(sorted(groups), 1):
            group_id[members] = number
        out["duplicate_group"] = group_id
        out.attrs["note"] = f"{len(groups)} groups of look-alike rows flagged"
        return out
    out, drop = _survivors(df, groups, keep, date_column)
    out = out[~drop]
    out.attrs["note"] = f"{len(groups)} groups of look-alike rows; {int(drop.sum())} removed" if groups else "No look-alike rows found"
    return out


# ---------- merging spellings of one value (clustering as OpenRefine does it) ----------

KEY_METHODS = ("fingerprint", "ngram-fingerprint", "soundex", "metaphone", "nysiis", "match-rating-codex", "sorted-words", "no-vowels",
               "nearest-levenshtein", "nearest-jaro-winkler", "nearest-token-set")


def _fingerprint(value):
    text = _normal(value)
    return " ".join(sorted(set(re.sub(r"[^\w\s]", "", text).split())))


def _ngram_fingerprint(value, n=2):
    text = re.sub(r"[^\w]", "", _normal(value))
    return "".join(sorted({text[i:i + n] for i in range(max(len(text) - n + 1, 1))}))


def _code(method, value):
    import jellyfish

    text = _normal(value)
    if method == "fingerprint":
        return _fingerprint(value)
    if method == "ngram-fingerprint":
        return _ngram_fingerprint(value)
    if method == "sorted-words":
        return " ".join(sorted(re.sub(r"[^\w\s]", "", text).split()))
    if method == "no-vowels":
        return re.sub(r"[aeiou\W]", "", text)
    words = _tokens(text)
    function = {"soundex": jellyfish.soundex, "metaphone": jellyfish.metaphone, "nysiis": jellyfish.nysiis,
                "match-rating-codex": jellyfish.match_rating_codex}[method]
    return " ".join(function(w) for w in words)


def similar_value_groups(series, method="fingerprint", similarity=85):
    """{value: the spelling it should become}, choosing the most common spelling of each group."""
    counts = series[series.map(lambda v: isinstance(v, str))].value_counts()
    if len(counts) > MAX_BLOCK:
        raise ValueError(f"this column has too many different values to compare (over {MAX_BLOCK})")
    values = list(counts.index)
    if method.startswith("nearest-"):
        metric = {"nearest-levenshtein": "levenshtein", "nearest-jaro-winkler": "jaro-winkler", "nearest-token-set": "token-set-ratio"}[method]
        normal = [_normal(v) for v in values]
        pairs = matching_pairs(normal, metric, float(similarity), "none")
        labels = _cluster(len(values), pairs, "leader")  # most common value leads each group
    else:
        codes = {}
        labels = []
        for i, value in enumerate(values):
            code = _code(method, value)
            labels.append(codes.setdefault(code, i) if code else i)
    target = {}
    for i, label in enumerate(labels):
        if label != i:
            target[values[i]] = values[label]
    return target


def merge_similar_values(df, columns=None, method="fingerprint", similarity=85):
    """Give spellings that mean the same thing one spelling: the most common one."""
    if method not in KEY_METHODS:
        raise ValueError("unknown method")
    out = df.copy()
    merged = 0
    for column in (pick(out, columns, "text") if not as_list(columns) else required(out, columns)):
        if not as_list(columns) and out[column].nunique() > 500:
            continue
        mapping = similar_value_groups(out[column], method, similarity)
        if mapping:
            out[column] = out[column].map(lambda v: mapping.get(v, v) if isinstance(v, str) else v)
            merged += len(mapping)
    out.attrs["note"] = f"{merged} spellings merged" if merged else "No similar spellings found"
    return out


# ---------- statistical matching (Fellegi-Sunter) ----------

def probabilistic_dedupe(df, columns=None, agree=88, blocking_column="", probability=90, keep="first", date_column=""):
    """Learn how much each column's agreement says about being the same entity, then merge pairs that are very probably one."""
    from rapidfuzz.distance import JaroWinkler

    if not as_list(columns):
        return df
    names = required(df, columns)
    if len(names) < 2:  # one column cannot show which columns agree for true matches
        out = df.copy()
        out.attrs["note"] = "Not run: choose at least two columns to compare"
        return out
    normal = {c: df[c].map(lambda v: _normal(v) if pd.notna(v) else "").tolist() for c in names}
    block = one(df, blocking_column, "blocking column") if str(blocking_column).strip() else None
    size = len(df)
    groups = {}
    source = df[block].map(lambda v: _normal(v)[:3] if pd.notna(v) else "").tolist() if block else [""] * size
    for i, key in enumerate(source):
        groups.setdefault(key, []).append(i)
    pair_rows = []
    for members in groups.values():
        if len(members) > 600 and not block:
            raise ValueError("choose a blocking column; comparing every pair of this many rows is too slow")
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                pair_rows.append((members[a], members[b]))
    if not pair_rows:
        return df
    if len(pair_rows) > 400_000:
        raise ValueError("too many pairs to compare; use a more specific blocking column")
    agree_matrix = np.zeros((len(pair_rows), len(names)))
    for k, name in enumerate(names):
        text = normal[name]
        for p, (i, j) in enumerate(pair_rows):
            if text[i] and text[j]:
                agree_matrix[p, k] = 1.0 if text[i] == text[j] else 1.0 if JaroWinkler.similarity(text[i], text[j]) * 100 >= agree else 0.0
    # two-class model, fitted by expectation-maximisation: matches mostly agree, non-matches seldom do
    m = np.full(len(names), 0.9)
    u = np.maximum(agree_matrix.mean(axis=0), 0.01) * 0.5
    prior = 0.05
    for _ in range(100):
        lm = np.prod(np.where(agree_matrix == 1, m, 1 - m), axis=1) * prior
        lu = np.prod(np.where(agree_matrix == 1, u, 1 - u), axis=1) * (1 - prior)
        weight = lm / np.maximum(lm + lu, 1e-300)
        total = weight.sum()
        if total < 1e-9:
            break
        new_m = np.clip((weight[:, None] * agree_matrix).sum(axis=0) / total, 0.01, 0.999)
        new_u = np.clip(((1 - weight)[:, None] * agree_matrix).sum(axis=0) / max(len(weight) - total, 1e-9), 0.001, 0.999)
        new_prior = float(np.clip(total / len(weight), 1e-4, 0.5))
        done = np.abs(new_m - m).max() < 1e-6 and np.abs(new_u - u).max() < 1e-6
        m, u, prior = new_m, new_u, new_prior
        if done:
            break
    lm = np.prod(np.where(agree_matrix == 1, m, 1 - m), axis=1) * prior
    lu = np.prod(np.where(agree_matrix == 1, u, 1 - u), axis=1) * (1 - prior)
    posterior = lm / np.maximum(lm + lu, 1e-300)
    pairs = [(i, j, float(p)) for (i, j), p in zip(pair_rows, posterior) if p * 100 >= probability]
    labels = _cluster(size, pairs, "connected")
    by_label = {}
    for i, label in enumerate(labels):
        by_label.setdefault(label, []).append(i)
    found = [g for g in by_label.values() if len(g) > 1]
    out, drop = _survivors(df, found, keep if keep != "flag-only" else "first", date_column)
    if keep == "flag-only":
        out = df.copy()
        ids = np.zeros(size, dtype=int)
        for number, members in enumerate(found, 1):
            ids[members] = number
        out["duplicate_group"] = ids
        out.attrs["note"] = f"{len(found)} groups flagged"
        return out
    out = out[~drop]
    out.attrs["note"] = f"{len(found)} groups of probable duplicates; {int(drop.sum())} removed. Learned agreement among matches: " + \
        ", ".join(f"{name} {share:.0%}" for name, share in zip(names, m))
    return out


# ---------- numbers that nearly match ----------

NUMERIC_METHODS = ("rounded-key", "grid-cell", "nearest-neighbour")


def near_duplicate_numbers(df, columns=None, method="rounded-key", tolerance=0.01, keep="first"):
    """Rows whose numbers are the same up to a small difference (measurement noise, re-exports)."""
    if method not in NUMERIC_METHODS:
        raise ValueError("unknown method")
    if keep not in ("first", "last", "most-complete"):
        raise ValueError("unknown option")
    numbers = pick(df, columns, "number")
    if not numbers:
        return df
    values = df[numbers].astype(float)
    scale = values.std().replace(0, 1).fillna(1)
    scaled = ((values - values.mean()) / scale).fillna(0).to_numpy()
    if method == "rounded-key":
        grouped = {}
        for i, key in enumerate(map(tuple, np.round(scaled / max(tolerance, 1e-9)).astype(np.int64))):
            grouped.setdefault(key, []).append(i)
        groups = [np.array(v) for v in grouped.values() if len(v) > 1]
    elif method == "grid-cell":  # compare only inside neighbouring grid cells, then by distance
        from scipy.spatial import cKDTree

        tree = cKDTree(scaled)
        pairs = tree.query_pairs(tolerance * np.sqrt(scaled.shape[1]), output_type="ndarray")
        labels = _cluster(len(df), [(int(a), int(b), 1.0) for a, b in pairs], "connected")
        grouped = {}
        for i, label in enumerate(labels):
            grouped.setdefault(label, []).append(i)
        groups = [np.array(v) for v in grouped.values() if len(v) > 1]
    else:
        from sklearn.neighbors import NearestNeighbors

        near = NearestNeighbors(n_neighbors=2).fit(scaled).kneighbors(scaled)
        pairs = [(i, int(j), 1.0) for i, (d, j) in enumerate(zip(near[0][:, 1], near[1][:, 1])) if d <= tolerance * np.sqrt(scaled.shape[1])]
        labels = _cluster(len(df), pairs, "connected")
        grouped = {}
        for i, label in enumerate(labels):
            grouped.setdefault(label, []).append(i)
        groups = [np.array(v) for v in grouped.values() if len(v) > 1]
    out, drop = _survivors(df, [np.sort(g) for g in groups], keep, "")
    out = out[~drop]
    out.attrs["note"] = f"{int(drop.sum())} near-identical rows removed" if drop.any() else "No near-identical rows found"
    return out


def subset_rows(df, columns=None):
    """Remove a row when another row has the same values everywhere it has values, plus more."""
    names = pick(df, columns)
    if len(df) > 5000:
        raise ValueError("this check compares every pair of rows; use it on at most 5,000 rows")
    text = df[names].astype("string")
    rows = [(i, {c: v for c, v in zip(names, row) if pd.notna(v)}) for i, row in enumerate(text.to_numpy())]
    order = sorted(rows, key=lambda r: -len(r[1]))
    kept, drop = [], np.zeros(len(df), dtype=bool)
    for i, row in order:
        if any(all(other.get(k) == v for k, v in row.items()) for _, other in kept):
            drop[i] = True
        else:
            kept.append((i, row))
    out = df[~drop]
    out.attrs["note"] = f"{int(drop.sum())} rows that were contained in another row removed"
    return out
