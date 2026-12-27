"""The text cleaning steps: what each is called, what it asks for, and how they run.

They work on a text dataset (one document per row in `text`) and run on the same engine
as the table steps, so splits, learned values and saved recipes behave the same way.
"""
from algortihms import derived, encode, nlp, privacy, text, textclean, textmodel
from algortihms.common import Learned
from engine.execute_algorithms import Family, choice, lines, number, words

ALGORITHMS = {}  # name -> (function, label, description), in the order the UI runs them
PARAMS = {}
GROUPS = {}


def register(group, name, function, label, description, *params):
    ALGORITHMS[name] = (function, label, description)
    PARAMS[name] = list(params)
    GROUPS[name] = group


MASK = choice("action", "Then", "replace", "remove")
WHERE = choice("where", "Look in", "every column", "text only")

G = "Fix broken text"
register(G, "fix_encoding", nlp.fix_encoding, "Fix garbled characters", "'cafÃ©' becomes 'café'")
register(G, "fix_unicode", nlp.fix_unicode, "Fix odd characters", "Normalise unicode and remove invisible characters")
register(G, "strip_html", nlp.strip_html, "Remove HTML", "Strip tags and scripts, decode entities")
register(G, "remove_markdown", nlp.remove_markdown, "Remove Markdown", "Headings, links, emphasis and code marks")
register(G, "unwrap_lines", nlp.unwrap_lines, "Join wrapped lines", "Undo page-width line breaks and hyphenation")
register(G, "standard_punctuation", nlp.standard_punctuation, "Plain quotes and dashes", "Curly quotes, long dashes and … become plain ones")
register(G, "tidy_spaces", nlp.tidy_spaces, "Trim spaces", "Remove repeated spaces and blank lines", choice("line_breaks", "Line breaks", "keep", "remove"))

register(G, "normalise_text", textclean.normalise_text, f"Normalise text ({len(textclean.NORMALISE_NAMES)} ways)", "Emojis and slang to words, ISO dates, quoted replies, citations, look-alike letters…",
         choice("operation", "Way", *textclean.NORMALISE_NAMES), number("share", "Repeated in at least this % of documents", 5))

G = "Privacy"
register(G, "mask_emails", privacy.mask_emails, "Mask emails", "Becomes <EMAIL>", MASK, WHERE)
register(G, "mask_urls", privacy.mask_urls, "Mask links", "Web addresses become <URL>", MASK, WHERE)
register(G, "mask_cards", privacy.mask_cards, "Mask card numbers", "Payment cards, checked by their check digit", MASK, WHERE)
register(G, "mask_ids", privacy.mask_ids, "Mask ID numbers", "US SSN, Aadhaar, PAN, IBAN",
         choice("kind", "Which", "all", "us ssn", "aadhaar", "pan", "iban"), MASK, WHERE)
register(G, "mask_ips", privacy.mask_ips, "Mask IP addresses", "IPv4 and IPv6", MASK, WHERE)
register(G, "mask_phones", privacy.mask_phones, "Mask phone numbers", "By country numbering rules",
         words("country", "Country code", "IN"), choice("find", "Find", "valid numbers", "anything phone-like"), MASK, WHERE)
register(G, "mask_mentions", privacy.mask_mentions, "Mask @mentions", "User names become <USER>", MASK, WHERE)

register(G, "mask_more", textclean.mask_more, f"Mask more details ({len(textclean.MASK_NAMES)} kinds)", "Dates, addresses, postcodes, secret keys, passwords, wallets, names after Mr/Dr…",
         choice("kind", "Kind", *textclean.MASK_NAMES), MASK)

G = "Symbols and noise"
register(G, "split_hashtags", nlp.split_hashtags, "Hashtags", "'#DataScience' becomes 'Data Science'", choice("action", "Then", "split into words", "remove"))
register(G, "remove_emojis", nlp.remove_emojis, "Remove emojis", "Emojis and flags")
register(G, "remove_numbers", nlp.remove_numbers, "Remove numbers", "Whole numbers, not ones inside words", choice("action", "Then", "remove", "replace with <NUM>"))
register(G, "squeeze_repeats", nlp.squeeze_repeats, "Shorten repeats", "'sooooo!!!!' becomes 'soo!'", number("keep", "Letters to keep", 2))

G = "Normalise"
register(G, "expand_contractions", nlp.expand_contractions, "Expand contractions", "\"don't\" becomes 'do not'")
register(G, "change_case", nlp.change_case, "Change letter case", "Lower, upper or title case", choice("case", "Case", "lower", "upper", "title"))
register(G, "remove_accents", nlp.remove_accents, "Remove accents", "'café' becomes 'cafe' (Latin letters only)")
register(G, "spell_correct", nlp.spell_correct, "Correct spelling", "One wrong letter, English words; check the result")
register(G, "regex_replace", lambda df, pattern="", replacement="": text.regex_replace(df, "text", pattern, replacement),
         "Pattern replace", "Regular expression find and replace",
         words("pattern", "Pattern", placeholder=r"e.g. \bRT\b", needed=True), words("replacement", "Replace with"))
register(G, "remove_punctuation", nlp.remove_punctuation, "Remove punctuation", "Keep only letters, digits and spaces")

G = "Filter and deduplicate"
register(G, "quality_filter", textclean.quality_filter, f"Quality filter ({len(textclean.QUALITY_NAMES)} checks)", "Web-text rules: too short, repeated lines, symbols, code, gibberish, boilerplate…",
         choice("check", "Check", *textclean.QUALITY_NAMES), number("limit", "Limit (0 = standard)", 0), choice("action", "Then", "remove", "flag"))
register(G, "remove_empty", nlp.remove_empty, "Remove empty", "Documents with no words")
register(G, "filter_length", nlp.filter_length, "Filter by length", "Too short or too long",
         choice("measure", "Count", "words", "characters"), number("minimum", "Minimum", 3), words("maximum", "Maximum", placeholder="no limit"))
register(G, "filter_pattern", nlp.filter_pattern, "Filter by pattern", "Remove or keep matching documents",
         words("pattern", "Pattern", placeholder="e.g. unsubscribe|click here", needed=True), choice("action", "Then", "remove matches", "keep matches"))
register(G, "keep_languages", nlp.keep_languages, "Keep languages", "Removes text clearly in another language; short text is kept", words("languages", "Language codes", "en"))
register(G, "remove_unlabelled", nlp.remove_unlabelled, "Remove unlabelled", "Documents with no class")
register(G, "rename_labels", nlp.rename_labels, "Rename or merge labels", "An empty new name removes the class", lines("mapping", "old => new, one per line", "positive => pos"))
register(G, "exact_duplicates", nlp.exact_duplicates, "Remove duplicates", "The same text again",
         choice("ignore", "Ignoring", "case, spacing and punctuation", "nothing"))
register(G, "near_duplicates", nlp.near_duplicates, "Remove near-duplicates", "Almost the same text", number("similarity", "Similarity %", 80))
register(G, "near_duplicates_by", textmodel.near_duplicates_by, f"Near-duplicates, other measures ({len(textmodel.NEAR_METHODS)})", "TF-IDF cosine, simhash, token sets, shared lines…",
         choice("method", "Measure", *textmodel.NEAR_METHODS), number("similarity", "Similarity %", 90), number("words", "First words (same first words)", 20), choice("action", "Then", "remove", "flag"))
register(G, "label_quality", textmodel.text_label_quality, f"Find wrong labels ({len(textmodel.LABEL_METHODS)} ways)", "Documents whose class is probably a mistake",
         choice("method", "Way", *textmodel.LABEL_METHODS), choice("action", "Then", "flag", "remove", "relabel", "blank the label"), number("strength", "Strictness (0 = standard)", 0))
register(G, "conflicting_labels", nlp.conflicting_labels, "Conflicting labels", "Same text in different classes")
register(G, "drop_rare_labels", nlp.drop_rare_labels, "Drop rare classes", "Classes with too few documents", number("minimum", "At least", 10))

G = "Words and NLP"
register(G, "split_sentences", nlp.split_sentences, "Split into sentences", "One row per sentence")
register(G, "chunk_text", nlp.chunk_text, "Chunk long text", "Overlapping pieces of N words", number("words", "Words per chunk", 200), number("overlap", "Overlap", 20))
register(G, "remove_stopwords", nlp.remove_stopwords, "Remove stop words", "English: the, and, of …",
         words("extra", "Also remove", placeholder="e.g. rt, via"), choice("keep_negations", "Keep 'not', 'no'", "yes", "no"))
register(G, "lemmatise", nlp.lemmatise, "Lemmatise", "'mice were running' becomes 'mouse be run' (English)")
register(G, "stem_words", nlp.stem_words, "Stem words", "'running' becomes 'run' (English)")
register(G, "remove_rare_words", nlp.remove_rare_words, "Remove rare words", "Seen fewer than N times in training", number("minimum", "Seen at least", 2))
register(G, "tokenise", nlp.tokenise, "Tokenise", "Add a column of tokens", choice("keep", "Tokens", "words", "words and punctuation"))

register(G, "split_documents", textclean.split_documents, f"Cut documents into pieces ({len(textclean.PIECES)} ways)", "Paragraphs, lines, sentence groups, characters, headings, a pattern",
         choice("method", "Pieces", *textclean.PIECES), number("size", "Size (sentences or characters)", 3), number("overlap", "Overlap (sentences)", 1), words("pattern", "Pattern"))
register(G, "tokenise_with", textclean.tokenise_with, f"Tokenise another way ({len(textclean.TOKENISERS)})", "Tweets, Treebank, n-grams, syllables, BPE subwords…",
         choice("method", "Tokeniser", *textclean.TOKENISERS), number("merges", "BPE merges", 200))
register(G, "stem_in_language", textclean.stem_in_language, f"Stem in a language ({len(textclean.STEMMERS)} stemmers)", "Porter, Lancaster, Snowball in 15 languages, Arabic, German",
         choice("method", "Stemmer", *textclean.STEMMERS))
register(G, "remove_stopwords_in", textclean.remove_stopwords_in, f"Remove stop words in a language ({len(textclean.STOP_LANGUAGES)})", "NLTK lists, downloaded the first time",
         choice("language", "Language", *textclean.STOP_LANGUAGES), choice("keep_negations", "Keep not / no", "yes", "no"))
register(G, "text_measures", lambda df, part="length", pattern="": derived.text_features(df, "text", part, pattern), f"Measure the text ({len(derived.TEXT_PARTS)} ways)",
         "Lengths, ratios, readability scores…", choice("part", "Measure", *derived.TEXT_PARTS), words("pattern", "Text or pattern (contains, count)"))
register(G, "extract_items", textclean.extract_items, f"Pull out into a column ({len(textclean.ITEM_NAMES)} kinds)", "Emails, links, hashtags, money, dates, phone numbers, quotes…",
         choice("item", "What", *textclean.ITEM_NAMES), choice("keep", "Keep", "all, joined", "first", "count"))
register(G, "keywords", textmodel.keywords, f"Keywords ({len(textmodel.KEYWORD_METHODS)} ways)", "TF-IDF, RAKE, YAKE-style, TextRank, noun phrases", choice("method", "Way", *textmodel.KEYWORD_METHODS), number("count", "How many", 5))

G = "Ready for training"
register(G, "split_data", nlp.split_data, "Train / validation / test", "Same class mix; copies stay together",
         number("validation", "Validation %", 15), number("test", "Test %", 15))
register(G, "kfold", nlp.kfold, "K-fold column", "For cross-validation", number("folds", "Folds", 5))
register(G, "balance_classes", nlp.balance_classes, "Balance classes", "Training rows only", choice("method", "Method", "undersample", "oversample"))
register(G, "augment", nlp.augment, "Augment", "Changed copies of training text",
         choice("method", "Change", "swap words", "delete words", "typing mistakes", "synonyms"), number("copies", "Copies each", 1))
register(G, "tfidf", Learned(lambda train, words=50: encode.tfidf.fit(train, column="text", words=words), encode.tfidf.apply),
         "TF-IDF", "Word weights as columns, learned from training", number("words", "Words", 50))

register(G, "augment_more", textclean.augment_more, f"Augment, more ways ({len(textclean.AUGMENT_NAMES)})", "Insertions, sentence shuffles, AEDA, keyboard and OCR slips, EDA…",
         choice("method", "Change", *textclean.AUGMENT_NAMES), number("copies", "Copies each", 1))
register(G, "vectorise_text", textmodel.vectorise_text, f"Text to numbers ({len(textmodel.VECTORS)} ways)", "Counts, BM25, hashing, character n-grams, LSA, NMF, LDA topics… learned from training",
         choice("method", "Way", *textmodel.VECTORS), number("size", "Columns (or topics)", 50))

SPLITS = ("split_data",)
# Steps that must come after the split: they learn from the training rows, or add rows to them.
USES_SPLIT = {name for name, (function, _, _) in ALGORITHMS.items() if isinstance(function, Learned)} | {"balance_classes", "augment", "augment_more"}
# Steps that rebuild the rows, so rows cannot be matched up before and after.
RESHAPING = {"split_sentences", "chunk_text", "split_documents", "custom"}
FAMILY = Family(ALGORITHMS, PARAMS, SPLITS, USES_SPLIT)
