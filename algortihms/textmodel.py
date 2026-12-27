"""Text steps that compare or model documents: near-duplicates, word vectors and topics, keywords, wrong labels."""
import hashlib
import re
from collections import Counter

import numpy as np
import pandas as pd

from algortihms.common import REFERENCE_ROWS, Learned, training_rows
from algortihms.nlp import STOPWORDS, WORDS, _best_first, _labels, require_label, require_text

MAX_DOCS = 50_000
TAGGED_DOCS = 10_000  # part-of-speech tagging: about 20 s for this many reviews
CHAR_DOCS = 10_000  # character n-grams of long documents: about 25 s at this size, growing with the square
WORD_TOKENS = r"(?u)\b(?=\w*[^\W\d_])\w\w+\b"  # two or more characters with a letter: no bare numbers, no 's or 't

# ---------- near-duplicates, more ways ----------

NEAR_METHODS = ("word TF-IDF cosine", "character TF-IDF cosine", "simhash", "token set ratio", "line overlap", "same first words", "same digits and letters only")


_BITS = {}


def _word_bits(word):
    if word not in _BITS:
        bits = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "big")
        _BITS[word] = np.array([1.0 if bits >> i & 1 else -1.0 for i in range(64)])
        if len(_BITS) > 500_000:
            _BITS.clear()
    return _BITS[word]


def _simhashes(texts):
    """64-bit simhash of each document. Words are weighted by how rare they are across the documents,
    and stop words are left out, so the words every document shares do not make them all look alike."""
    counts = [Counter(w.casefold() for w in WORDS.findall(t) if w.casefold() not in STOPWORDS) for t in texts]
    documents = Counter(word for c in counts for word in c)
    total = len(texts)
    out = []
    for c in counts:
        weights = np.zeros(64)
        for word, count in c.items():
            weights += (1 + np.log(count)) * np.log(total / documents[word] + 1) * _word_bits(word)
        out.append(sum(1 << i for i in range(64) if weights[i] > 0) if c else None)
    return out


def _pairs(df, method, similarity, words):
    texts = df["text"].map(lambda v: v if isinstance(v, str) else "").tolist()
    n = len(texts)
    if n > MAX_DOCS:
        raise ValueError(f"this compares at most {MAX_DOCS:,} documents")
    pairs = []
    if method == "character TF-IDF cosine" and n > CHAR_DOCS:
        raise ValueError(f"character TF-IDF takes at most {CHAR_DOCS:,} documents (it slows down quickly); "
                         "use word TF-IDF or simhash for more")
    if method in ("word TF-IDF cosine", "character TF-IDF cosine"):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.neighbors import NearestNeighbors

        vectoriser = TfidfVectorizer(analyzer="word" if method.startswith("word") else "char_wb", ngram_range=(1, 2) if method.startswith("word") else (3, 5),
                                     min_df=1, max_features=200_000, sublinear_tf=True)
        try:
            matrix = vectoriser.fit_transform(texts)
        except ValueError:
            return []
        model = NearestNeighbors(radius=1 - similarity / 100, metric="cosine").fit(matrix)
        distances, neighbours = model.radius_neighbors(matrix)
        for i, (d, found) in enumerate(zip(distances, neighbours)):
            pairs += [(i, int(j)) for j in found if j > i]
    elif method == "simhash":
        limit = max(0, round(32 * (1 - similarity / 100)))  # 90% allows 3 differing bits of 64, the usual limit
        hashes = _simhashes(texts)
        # Cut the 64 bits into limit + 1 bands: two hashes within `limit` bits then agree on a whole band.
        count = max(4, limit + 1)
        width = 64 // count
        mask = (1 << width) - 1
        bands = {}
        for i, h in enumerate(hashes):
            if h is None:
                continue
            for b in range(count):
                bands.setdefault((b, h >> (width * b) & mask), []).append(i)
        seen = set()
        for members in bands.values():
            if len(members) > 2000:
                continue
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    i, j = members[x], members[y]
                    if (i, j) not in seen and bin(hashes[i] ^ hashes[j]).count("1") <= limit:
                        seen.add((i, j))
                        pairs.append((i, j))
    elif method == "token set ratio":
        if n > 5000:
            raise ValueError("this way compares every pair, so it takes at most 5,000 documents")
        from rapidfuzz import fuzz, process

        matrix = process.cdist(texts, texts, scorer=fuzz.token_set_ratio, score_cutoff=similarity, dtype=np.uint8, workers=1)
        rows, cols = np.nonzero(np.triu(matrix >= similarity, 1))
        pairs = list(zip(rows.tolist(), cols.tolist()))
    elif method == "line overlap":
        sets = [set(line.strip().casefold() for line in t.split("\n") if len(line.strip()) > 10) for t in texts]
        index = {}
        for i, lines in enumerate(sets):
            for line in lines:
                index.setdefault(line, []).append(i)
        shared = Counter()
        for members in index.values():
            if 1 < len(members) <= 500:
                for x in range(len(members)):
                    for y in range(x + 1, len(members)):
                        shared[(members[x], members[y])] += 1
        pairs = [(i, j) for (i, j), c in shared.items() if c / max(min(len(sets[i]), len(sets[j])), 1) * 100 >= similarity]
    else:
        if method == "same first words":
            keys = [" ".join(w.casefold() for w in WORDS.findall(t)[: max(int(words), 1)]) for t in texts]
        else:
            keys = [re.sub(r"[\W_]+", "", t.casefold()) for t in texts]
        groups = {}
        for i, key in enumerate(keys):
            if key:
                groups.setdefault(key, []).append(i)
        pairs = [(g[0], j) for g in groups.values() for j in g[1:]]
    return pairs


def near_duplicates_by(df, method="word TF-IDF cosine", similarity=90, words=20, action="remove"):
    """Find documents that say almost the same thing, by one of several measures; keep the best of each group."""
    require_text(df)
    if method not in NEAR_METHODS:
        raise ValueError("unknown method")
    pairs = _pairs(df, method, float(similarity), words)
    parent = list(range(len(df)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        parent[find(i)] = find(j)
    roots = np.array([find(i) for i in range(len(df))])
    keep_root = {}
    for position in _best_first(df):  # test copies first, then validation, then the earliest
        keep_root.setdefault(roots[position], position)
    duplicate = np.array([keep_root[roots[i]] != i for i in range(len(df))], dtype=bool)
    out = df.copy()
    if action == "flag":
        out["near_duplicate_of"] = [int(keep_root[roots[i]]) + 1 if duplicate[i] else None for i in range(len(df))]
    else:
        out = out[~duplicate]
    out.attrs["note"] = f"{int(duplicate.sum())} documents look like another ({method})"
    return out


# ---------- numbers from text, learned from training ----------

VECTORS = ("word counts", "word present or not", "word TF-IDF with pairs", "character TF-IDF", "hashed words", "BM25 weights",
           "topics by LSA (TF-IDF + SVD)", "topics by NMF", "topics by LDA", "Naive Bayes log-count ratios")


def _vectorise_fit(train, method="word counts", size=50):
    if method not in VECTORS:
        raise ValueError("unknown method")
    texts = [v for v in train["text"] if isinstance(v, str)]
    if len(texts) > REFERENCE_ROWS:
        texts = list(pd.Series(texts).sample(REFERENCE_ROWS, random_state=0))
    state = {"method": method, "size": int(size), "reference": texts}
    if method == "Naive Bayes log-count ratios":
        require_label(train)
        labels = train.loc[train["text"].map(lambda v: isinstance(v, str)), "label"]
        if len(labels) > REFERENCE_ROWS:
            labels = labels.sample(REFERENCE_ROWS, random_state=0)
        state["labels"] = [str(v) if pd.notna(v) else None for v in labels]
    return state


def _vectorise_apply(df, state):
    from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer

    require_text(df)
    method, size = state["method"], max(int(state["size"]), 1)
    texts = df["text"].map(lambda v: v if isinstance(v, str) else "").tolist()
    reference = state["reference"] or [""]
    out = df.copy()
    prefix = re.sub(r"\W+", "_", method.split(" (")[0]).strip("_").lower()
    try:
        if method == "hashed words":
            matrix = HashingVectorizer(n_features=size, alternate_sign=False, norm="l2").transform(texts).toarray()
            names = [f"hash_{i}" for i in range(size)]
        elif method in ("word counts", "word present or not"):
            model = CountVectorizer(max_features=size, binary=method == "word present or not", stop_words=sorted(STOPWORDS), token_pattern=WORD_TOKENS).fit(reference)
            matrix, names = model.transform(texts).toarray(), list(model.get_feature_names_out())
        elif method == "word TF-IDF with pairs":
            model = TfidfVectorizer(max_features=size, ngram_range=(1, 2), sublinear_tf=True, stop_words=sorted(STOPWORDS), token_pattern=WORD_TOKENS).fit(reference)
            matrix, names = model.transform(texts).toarray(), list(model.get_feature_names_out())
        elif method == "character TF-IDF":
            model = TfidfVectorizer(max_features=size, analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True).fit(reference)
            matrix, names = model.transform(texts).toarray(), [g.replace(" ", "_") for g in model.get_feature_names_out()]
        elif method == "BM25 weights":
            model = CountVectorizer(max_features=size, stop_words=sorted(STOPWORDS), token_pattern=WORD_TOKENS).fit(reference)
            ref = model.transform(reference)
            idf = np.log(1 + (ref.shape[0] - (ref > 0).sum(axis=0).A1 + 0.5) / ((ref > 0).sum(axis=0).A1 + 0.5))
            average = max(float(np.mean([len(t.split()) for t in reference])), 1.0)
            tf = model.transform(texts).toarray().astype(float)
            length = np.array([len(t.split()) for t in texts], dtype=float)[:, None]
            k1, b = 1.5, 0.75
            matrix = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average))
            names = list(model.get_feature_names_out())
        elif method == "Naive Bayes log-count ratios":
            labels = state.get("labels") or []
            keep = [i for i, v in enumerate(labels) if v is not None]
            if len({labels[i] for i in keep}) != 2:
                raise ValueError("log-count ratios need exactly two classes")
            model = CountVectorizer(max_features=max(size * 20, 1000), binary=True).fit([reference[i] for i in keep])
            ref = model.transform([reference[i] for i in keep])
            classes = sorted({labels[i] for i in keep})
            y = np.array([labels[i] == classes[1] for i in keep])
            p, q = ref[y].sum(axis=0).A1 + 1, ref[~y].sum(axis=0).A1 + 1
            ratio = np.log((p / p.sum()) / (q / q.sum()))
            top = np.argsort(-np.abs(ratio))[:size]
            matrix = model.transform(texts)[:, top].toarray() * ratio[top]
            names = [f"nb_{w}" for w in np.asarray(model.get_feature_names_out())[top]]
        else:  # topics
            from sklearn.decomposition import NMF, LatentDirichletAllocation, TruncatedSVD

            k = min(size, 50)
            counts = method == "topics by LDA"
            vectoriser = (CountVectorizer if counts else TfidfVectorizer)(max_features=5000, stop_words=sorted(STOPWORDS), min_df=2 if len(reference) > 50 else 1, token_pattern=WORD_TOKENS)
            ref = vectoriser.fit_transform(reference)
            k = max(1, min(k, ref.shape[1] - 1, ref.shape[0] - 1))
            model = (TruncatedSVD(k, random_state=0) if "LSA" in method else NMF(k, init="nndsvda", random_state=0, max_iter=400) if "NMF" in method
                     else LatentDirichletAllocation(k, random_state=0, learning_method="batch")).fit(ref)
            matrix = model.transform(vectoriser.transform(texts))
            words = np.asarray(vectoriser.get_feature_names_out())
            names = ["_".join(words[np.argsort(-row)[:2]]) for row in model.components_]
            out.attrs["note"] = "topics: " + "; ".join(" ".join(words[np.argsort(-row)[:4]]) for row in model.components_[:8])
    except ValueError as error:
        if "empty vocabulary" in str(error) or "no terms remain" in str(error):
            out.attrs["note"] = "Not run: the training documents have no usable words"
            return out
        raise
    seen = set()
    for i, name in enumerate(names):
        label = f"{prefix}_{re.sub(r'\W+', '_', str(name))}"
        while label in seen or label in out.columns:
            label += "_"
        seen.add(label)
        out[label] = np.round(matrix[:, i], 6)
    return out


vectorise_text = Learned(_vectorise_fit, _vectorise_apply)


# ---------- keywords ----------

KEYWORD_METHODS = ("TF-IDF top words", "most frequent words", "RAKE phrases", "YAKE-style words", "TextRank words", "noun phrases")


def _rake(text, k):
    phrases = [p.strip() for p in re.split(r"[^\w\s'-]|\b(?:" + "|".join(sorted(STOPWORDS, key=len, reverse=True)) + r")\b", text.casefold()) if p and p.strip()]
    phrases = [re.sub(r"^(?:\w\b)?[\s'-]*", "", p).strip() for p in phrases if WORDS.search(p)]
    phrases = [p for p in phrases if WORDS.search(p)]
    freq, degree = Counter(), Counter()
    for p in phrases:
        words = WORDS.findall(p)
        for w in words:
            freq[w] += 1
            degree[w] += len(words)
    scored = {p: sum(degree[w] / freq[w] for w in WORDS.findall(p)) for p in phrases}
    return [p for p, _ in sorted(scored.items(), key=lambda kv: -kv[1])[:k]]


def _yake(text, k):
    words = WORDS.findall(text)
    if not words:
        return []
    lowered = [w.casefold() for w in words]
    counts = Counter(lowered)
    first, upper, left = {}, Counter(), {}
    for i, (word, w) in enumerate(zip(words, lowered)):  # one pass for position, capitals and left neighbours
        first.setdefault(w, i)
        if word[:1].isupper():
            upper[w] += 1
        if i:
            left.setdefault(w, set()).add(lowered[i - 1])
    mean, std = np.mean(list(counts.values())), np.std(list(counts.values())) or 1
    scores = {}
    for w, c in counts.items():
        if w in STOPWORDS or len(w) < 3 or w.isdigit():
            continue
        position = np.log(np.log(3 + first[w]))
        frequency = c / (mean + std)
        relatedness = 1 + len(left.get(w, ())) / max(c, 1)
        casing = upper[w] / (1 + np.log(c))
        scores[w] = position * relatedness / (casing + frequency / relatedness + 1e-9)
    return [w for w, _ in sorted(scores.items(), key=lambda kv: kv[1])[:k]]


def _textrank(text, k):
    import networkx as nx

    words = [w.casefold() for w in WORDS.findall(text) if w.casefold() not in STOPWORDS and len(w) > 2 and not w.isdigit()]
    if len(set(words)) < 2:
        return list(dict.fromkeys(words))[:k]
    graph = nx.Graph()
    for i, w in enumerate(words):
        for other in words[i + 1:i + 4]:
            if other != w:
                graph.add_edge(w, other, weight=graph.get_edge_data(w, other, {"weight": 0})["weight"] + 1)
    rank = nx.pagerank(graph, weight="weight")
    return [w for w, _ in sorted(rank.items(), key=lambda kv: -kv[1])[:k]]


def _noun_phrases(text, k):
    from nltk import pos_tag

    from algortihms.nlp import nltk_data

    nltk_data("averaged_perceptron_tagger_eng")
    tagged = pos_tag(WORDS.findall(text))
    phrases, current = Counter(), []
    for word, tag in tagged + [("", "END")]:
        if tag.startswith("JJ") and not any(t.startswith("NN") for _, t in current) or tag.startswith("NN"):
            current.append((word, tag))
        else:
            if any(t.startswith("NN") for _, t in current):
                phrases[" ".join(w.casefold() for w, _ in current)] += 1
            current = []
    return [p for p, _ in phrases.most_common(k)]


def keywords(df, method="TF-IDF top words", count=5):
    """Add a column with the words or phrases that say most about each document."""
    require_text(df)
    if method not in KEYWORD_METHODS:
        raise ValueError("unknown method")
    k = max(int(count), 1)
    if method == "noun phrases" and len(df) > TAGGED_DOCS:
        raise ValueError(f"noun phrases tag every word, so they take at most {TAGGED_DOCS:,} documents; "
                         "RAKE phrases or TF-IDF top words handle more")
    texts = df["text"].map(lambda v: v if isinstance(v, str) else "")
    if method == "TF-IDF top words":
        from sklearn.feature_extraction.text import TfidfVectorizer

        train = [t for t in training_rows(df)["text"] if isinstance(t, str)] or [""]
        try:
            model = TfidfVectorizer(stop_words=sorted(STOPWORDS), max_features=50_000, sublinear_tf=True, token_pattern=WORD_TOKENS).fit(train)
        except ValueError:  # nothing but stop words or numbers
            out = df.copy()
            out.attrs["note"] = "Not run: the documents have no usable words"
            return out
        matrix, vocab = model.transform(texts), np.asarray(model.get_feature_names_out())
        found = []
        for row in matrix:
            order = row.indices[np.argsort(-row.data)][:k]
            found.append(", ".join(vocab[order]) or None)
    else:
        function = {"most frequent words": lambda t, k: [w for w, _ in Counter(w.casefold() for w in WORDS.findall(t) if w.casefold() not in STOPWORDS and len(w) > 2).most_common(k)],
                    "RAKE phrases": _rake, "YAKE-style words": _yake, "TextRank words": _textrank, "noun phrases": _noun_phrases}[method]
        found = [", ".join(function(t, k)) or None for t in texts]
    out = df.copy()
    out["keywords"] = found
    return out


# ---------- labels that look wrong ----------

LABEL_METHODS = ("confident learning (cross-validated)", "low confidence in the given label", "wrong by cross-validation", "neighbours disagree",
                 "Naive Bayes and logistic regression both disagree", "label spelling variants", "labels used only once")


def text_label_quality(df, method="confident learning (cross-validated)", action="flag", strength=0.0):
    """Find documents whose label is probably a mistake, judged from how similar documents are labelled."""
    from algortihms.labels import label_quality

    require_text(df)
    require_label(df)
    if method not in LABEL_METHODS:
        raise ValueError("unknown method")
    if action not in ("flag", "remove", "relabel", "blank the label"):
        raise ValueError("unknown action")
    if method in ("label spelling variants", "labels used only once"):  # these look only at the labels
        return label_quality(df, "label", method, action, strength)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.naive_bayes import ComplementNB

    labels = _labels(df)
    rows = np.flatnonzero(labels.notna().to_numpy() & df["text"].map(lambda v: isinstance(v, str)).to_numpy())
    out = df.copy()
    if len(rows) > 50_000:
        out.attrs["note"] = "Not run: this looks at up to 50,000 labelled documents"
        return out
    codes, levels = pd.factorize(labels.iloc[rows].astype(str))
    counts = np.bincount(codes)
    if len(levels) < 2 or counts.min() < 2:
        out.attrs["note"] = "Not run: needs at least two classes with two documents each"
        return out
    matrix = TfidfVectorizer(sublinear_tf=True, min_df=1, max_features=100_000, ngram_range=(1, 2)).fit_transform(df["text"].iloc[rows])
    folds = StratifiedKFold(int(min(5, counts.min())), shuffle=True, random_state=0)
    if method == "neighbours disagree":
        from sklearn.neighbors import NearestNeighbors

        k = min(10, len(rows) - 1)
        _, neighbours = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(matrix).kneighbors(matrix)
        votes = codes[neighbours[:, 1:]]
        share = np.stack([(votes == c).mean(axis=1) for c in range(len(levels))], axis=1)
        predicted = share.argmax(axis=1)
        bad = (share[np.arange(len(rows)), codes] <= (float(strength) or 0.2)) & (predicted != codes)
    elif method == "Naive Bayes and logistic regression both disagree":
        a = cross_val_predict(ComplementNB(), matrix, codes, cv=folds)
        b = cross_val_predict(LogisticRegression(max_iter=1000), matrix, codes, cv=folds)
        bad = (a != codes) & (b != codes)
        predicted = np.where(a == b, a, codes)
    else:
        probabilities = cross_val_predict(LogisticRegression(max_iter=1000), matrix, codes, cv=folds, method="predict_proba")
        given = probabilities[np.arange(len(rows)), codes]
        predicted = probabilities.argmax(axis=1)
        if method == "confident learning (cross-validated)":
            thresholds = np.array([probabilities[codes == c, c].mean() for c in range(len(levels))])
            over = probabilities >= thresholds
            over[np.arange(len(rows)), codes] = False
            masked = np.where(over, probabilities, -1)
            bad = over.any(axis=1)
            predicted = np.where(bad, masked.argmax(axis=1), codes)
        elif method == "low confidence in the given label":
            bad = given < (float(strength) or 0.2)
        else:
            bad = predicted != codes
    suspect = np.zeros(len(df), dtype=bool)
    suspect[rows] = bad
    suggested = pd.Series([None] * len(df), index=df.index, dtype=object)
    suggested.iloc[rows] = np.where(bad, np.asarray(levels, dtype=object)[predicted], None)
    if action == "flag":
        out["label_suspect"], out["label_suggested"] = suspect.astype(int), suggested
    elif action == "remove":
        out = out[~suspect]
    elif action == "relabel":
        out.loc[suspect, "label"] = suggested[suspect].to_numpy()
    else:
        out.loc[suspect, "label"] = None
    out.attrs["note"] = f"{int(suspect.sum())} of {len(rows)} labels look wrong ({method})"
    return out
