"""The second batch of text steps: each with an example and the result it should give."""
import unittest

import numpy as np
import pandas as pd

from algortihms import textclean, textmodel
from algortihms.derived import syllables, text_features
from engine.execute_algorithms import run_steps
from engine.text_steps import FAMILY, PARAMS


def run(df, name, **settings):
    out, report = run_steps(df.copy(), [(name, settings)], family=FAMILY)
    return out, report[0]["note"]


def one(text, name, **settings):
    return run(pd.DataFrame({"text": [text]}), name, **settings)[0]["text"][0]


NORMALISED = {
    "emojis to words": ("nice 👍", "nice :thumbs_up_sign:"),
    "emoticons to words": ("great :) bad :(", "great smile bad sad"),
    "expand chat slang and short forms": ("btw u r gr8", "by the way you are great"),
    "numbers to words": ("I have 3 cats and 1250 fish on 12/25/2023", "I have three cats and one thousand two hundred and fifty fish on 12/25/2023"),
    "spell out symbols": ("salt & pepper", "salt and pepper"),
    "dates to ISO (month first)": ("on 03/04/2021 and March 5, 2021", "on 2021-03-04 and 2021-03-05"),
    "dates to ISO (day first)": ("on 03/04/2021 and 5th of March 2021", "on 2021-04-03 and 2021-03-05"),
    "remove quoted replies": ("Sounds good\n> earlier message\n> more", "Sounds good"),
    "remove email signatures": ("See you then\n-- \nBob\n555 1234", "See you then"),
    "remove citations": ("Water boils at 100 C [1] as shown (Smith, 2019).", "Water boils at 100 C as shown ."),
    "remove text in brackets": ("Paris (France) is big [citation]", "Paris is big"),
    "remove timestamps": ("[10:32] hello at 2021-01-01T10:00:00Z", "hello at"),
    "remove code blocks": ("Run this:\n```\nprint(1)\n```\ndone `x`", "Run this:\n\ndone"),
    "replace look-alike letters": ("pаypаl", "paypal"),  # Cyrillic a
    "decode leetspeak": ("h3ll0 w0rld 2021", "hello world 2021"),
    "shorten repeated punctuation": ("what?!!! no...", "what?! no."),
    "remove repeated words": ("the the cat sat sat", "the cat sat"),
    "remove lines of only symbols": ("Title\n=====\nText", "Title\nText"),
    "remove page numbers and running headers": ("Intro\nPage 3 of 10\nBody\n- 4 -", "Intro\nBody"),
    "lower case except acronyms": ("The NASA Rocket", "the NASA rocket"),
    "sentence case": ("HELLO THERE. HOW ARE YOU", "Hello there. How are you"),
    "transliterate to ASCII": ("Straße café Łódź", "Strasse cafe Lodz"),
}


class NormaliseTests(unittest.TestCase):
    def test_every_operation_has_an_example(self):
        self.assertEqual(set(NORMALISED) | {"remove lines repeated across many documents"}, set(textclean.NORMALISE_NAMES))
        for operation, (given, wanted) in NORMALISED.items():
            with self.subTest(operation):
                self.assertEqual(one(given, "normalise_text", operation=operation), wanted)

    def test_lines_repeated_across_documents(self):
        df = pd.DataFrame({"text": [f"Story {i}\nSubscribe to our newsletter" for i in range(10)]})
        out, note = run(df, "normalise_text", operation="remove lines repeated across many documents", share=50)
        self.assertEqual(out.text[3], "Story 3")
        self.assertIn("1 lines", note)

    def test_number_words(self):
        self.assertEqual(textclean.number_words(0), "zero")
        self.assertEqual(textclean.number_words(1_000_001), "one million and one")
        self.assertEqual(textclean.number_words(-42), "minus forty-two")


class QualityTests(unittest.TestCase):
    def test_checks(self):
        good = "The weather was lovely today and we walked to the park with the children. " * 8
        cases = {"too few words": "Buy now", "too many symbols per word": "### ### wow ### ### ...", "too few stop words": "Cheap watches discount sale offer",
                 "repeated lines": "same line\nsame line\nsame line\nother", "too much upper case": "BUY NOW THIS IS AMAZING",
                 "too many links": "http://a.com http://b.com see", "placeholder text (lorem ipsum)": "Lorem ipsum dolor sit amet, the and of",
                 "looks like code": "function f() { return x; } var y = {};", "web page leftovers (cookies, javascript)": "Please enable JavaScript and accept the cookie policy",
                 "gibberish (few vowels)": "sdfkjh qwrtps zxcvbnm lkjhgf dfghjkl", "rude words": "this is shit", "too many digits": "123 456 789 000 111 a"}
        for check, bad in cases.items():
            with self.subTest(check):
                out, note = run(pd.DataFrame({"text": [good, bad]}), "quality_filter", check=check, limit=10 if check == "too few words" else 0)
                self.assertEqual(out.text.tolist(), [good], note)

    def test_flag_and_every_check_runs(self):
        df = pd.DataFrame({"text": ["Hello there, this is a fine sentence.", "", None, "x" * 300]})
        for check in textclean.QUALITY_NAMES:
            with self.subTest(check):
                out, _ = run(df, "quality_filter", check=check, action="flag")
                self.assertEqual(len(out), 4)


class MaskAndExtractTests(unittest.TestCase):
    def test_masks(self):
        cases = {"dates": ("born 12/03/1990 or March 5, 2021", "born <DATE> or <DATE>"), "street addresses": ("I live at 221 Baker Street now", "I live at <ADDRESS> now"),
                 "postcodes": ("SW1A 1AA, Beverly Hills CA 90210, pin 560034, code 12345", "<POSTCODE>, Beverly Hills CA <POSTCODE>, pin <POSTCODE>, code 12345"), "secret keys and tokens": ("key AKIAABCDEFGHIJKLMNOP ok", "key <SECRET> ok"),
                 "passwords written out": ("login with password: hunter2 please", "login with <PASSWORD> please"),
                 "crypto wallet addresses": ("send to 0x52908400098527886E0F7030069857D2E4169EE7", "send to <WALLET>"),
                 "MAC addresses": ("device 00:1A:2B:3C:4D:5E online", "device <MAC> online"), "coordinates": ("at 12.9716, 77.5946 today", "at <COORDINATES> today"),
                 "names after a title": ("Dr. Jane Doe called", "<NAME> called"), "vehicle registration (UK and India)": ("car KA 01 AB 1234 parked", "car <PLATE> parked")}
        self.assertEqual(set(cases), set(textclean.MASK_NAMES))
        for kind, (given, wanted) in cases.items():
            with self.subTest(kind):
                self.assertEqual(one(given, "mask_more", kind=kind), wanted)
        self.assertEqual(one("call Dr. Who now", "mask_more", kind="names after a title", action="remove"), "call now")

    def test_extract(self):
        text = 'Mail a@b.co or see https://x.org #Sale @bob costs $25.50, 30% off on 12/03/2024 at 10:30 pm. Call +91 98765 43210 😀 "best deal" New York NASA'
        wanted = {"emails": "a@b.co", "web addresses": "https://x.org", "hashtags": "#Sale", "mentions": "@bob", "money amounts": "$25.50", "percentages": "30%",
                  "dates": "12/03/2024", "times": "10:30 pm", "phone numbers": "+91 98765 43210", "emojis": "😀", "quoted text": "best deal", "acronyms": "NASA"}
        df = pd.DataFrame({"text": [text]})
        for item, value in wanted.items():
            with self.subTest(item):
                out, _ = run(df, "extract_items", item=item, keep="first")
                self.assertEqual(out.iloc[0, -1], value)
        self.assertIn("New York", run(df, "extract_items", item="capitalised phrases")[0].iloc[0, -1])
        self.assertEqual(run(df, "extract_items", item="numbers", keep="count")[0].iloc[0, -1], 10)


class PiecesAndTokensTests(unittest.TestCase):
    def test_pieces(self):
        df = pd.DataFrame({"text": ["One. Two. Three. Four.\n\nFive.", "# A\ntext a\n# B\ntext b"]})
        self.assertEqual(run(df, "split_documents", method="paragraphs")[0].text.tolist()[:2], ["One. Two. Three. Four.", "Five."])
        groups = run(df.head(1), "split_documents", method="groups of sentences", size=2)[0].text.tolist()
        self.assertEqual(groups, ["One. Two.", "Three. Four.", "Five."])
        overlapping = run(df.head(1), "split_documents", method="overlapping groups of sentences", size=3, overlap=1)[0].text.tolist()
        self.assertEqual(overlapping[0], "One. Two. Three.")
        self.assertEqual(overlapping[1], "Three. Four. Five.")
        self.assertEqual(run(df.tail(1), "split_documents", method="markdown headings")[0].text.tolist(), ["# A\ntext a", "# B\ntext b"])
        pieces = run(df.head(1), "split_documents", method="a pattern", pattern=r"\.")[0]
        self.assertEqual(pieces.text.tolist()[:2], ["One", "Two"])
        self.assertEqual(set(pieces.doc), {pieces.doc.iloc[0]})

    def test_tokenisers(self):
        df = pd.DataFrame({"text": ["Don't stop @bob #win :) running"]})
        tokens = lambda method: run(df, "tokenise_with", method=method)[0]["tokens"][0].split()
        self.assertIn(":)", tokens("tweets (keeps emojis, hashtags, mentions)"))
        self.assertIn("#win", tokens("tweets (keeps emojis, hashtags, mentions)"))
        self.assertEqual(tokens("Penn Treebank")[:2], ["Do", "n't"])
        self.assertIn("don't_stop", tokens("word pairs (bigrams)"))
        self.assertEqual(tokens("character 3-grams")[0], "don")
        self.assertIn("'", tokens("words and punctuation (WordPunct)"))

    def test_bpe_learns_common_pieces_and_is_saved(self):
        df = pd.DataFrame({"text": ["lower lowest low slower newer newest"] * 20 + ["the lowest point"]})
        out, report = run_steps(df.copy(), [("tokenise_with", {"method": "subwords learned from training (BPE)", "merges": 30})], family=FAMILY)
        merges = report[0]["learned"]["merges"]
        self.assertGreater(len(merges), 5)
        self.assertTrue(all(isinstance(m, list) for m in merges))
        self.assertIn("lowest", out.tokens.iloc[-1].split())  # a common word becomes one piece
        self.assertIn("p", out.tokens.iloc[-1].split())  # an unseen word falls back to smaller pieces


class LanguageTests(unittest.TestCase):
    def test_stemmers(self):
        cases = {"porter": ("running ponies", "run poni"), "lancaster": ("maximum", "maxim"), "snowball spanish": ("corriendo rápidamente", "corr rapid"),
                 "snowball german": ("Häuser laufen", "haus lauf"), "snowball french": ("continuellement", "continuel"), "plural -s only": ("cats ponies glass", "cat pony glass")}
        for method, (given, wanted) in cases.items():
            with self.subTest(method):
                self.assertEqual(one(given, "stem_in_language", method=method), wanted)
        for method in textclean.STEMMERS:
            with self.subTest(method):
                one("Testing the stemmers قالوا Häuser", "stem_in_language", method=method)

    def test_stop_words(self):
        self.assertEqual(one("el gato y el perro no comen", "remove_stopwords_in", language="spanish"), "gato perro no comen")
        self.assertEqual(one("the cat is not here", "remove_stopwords_in", language="english", keep_negations="no"), "cat")
        for language in textclean.STOP_LANGUAGES:
            with self.subTest(language):
                one("a b c", "remove_stopwords_in", language=language)


class MeasureTests(unittest.TestCase):
    def test_syllables_and_readability(self):
        known = {"table": 2, "beautiful": 3, "created": 3, "cake": 1, "walked": 1, "boxes": 2, "radio": 3, "education": 4, "family": 3, "possible": 3}
        self.assertEqual({w: syllables(w) for w in known}, known)
        df = pd.DataFrame({"text": ["The cat sat on the mat.", "Notwithstanding considerable organisational complexity, comprehensive institutional reconfiguration necessitates deliberation."]})
        ease = run(df, "text_measures", part="flesch-reading-ease")[0].iloc[:, -1]
        grade = run(df, "text_measures", part="flesch-kincaid-grade")[0].iloc[:, -1]
        self.assertGreater(ease[0], 100)
        self.assertLess(ease[1], 0)
        self.assertLess(grade[0], grade[1])
        for part in ("gunning-fog", "smog-index", "coleman-liau-index", "automated-readability-index", "lix", "rix"):
            with self.subTest(part):
                values = run(df, "text_measures", part=part)[0].iloc[:, -1]
                self.assertLess(values[0], values[1])

    def test_the_new_parts_work_on_tables_too(self):
        out = text_features(pd.DataFrame({"t": ["A short one.", None]}), "t", "type-token-ratio")
        self.assertEqual(out["t_type_token_ratio"].tolist()[0], 1.0)
        self.assertTrue(pd.isna(out["t_type_token_ratio"][1]))


class KeywordTests(unittest.TestCase):
    df = pd.DataFrame({"text": ["Solar panels convert sunlight into electricity. Solar energy is renewable and solar panels are cheap.",
                                "The football match ended with a late goal. The football fans cheered the goal.",
                                "Bread needs flour, water and yeast. Knead the bread dough and bake the bread."]})

    def test_each_way_finds_the_topic_word(self):
        topic = ["solar", "football", "bread"]
        for method in textmodel.KEYWORD_METHODS:
            with self.subTest(method):
                found = run(self.df, "keywords", method=method, count=3)[0]["keywords"]
                hits = sum(word in str(found[i]) for i, word in enumerate(topic))
                self.assertGreaterEqual(hits, 2, f"{method}: {found.tolist()}")


class NearDuplicateTests(unittest.TestCase):
    df = pd.DataFrame({"text": ["The quick brown fox jumps over the lazy dog near the river bank today",
                                "The quick brown fox jumped over the lazy dog near the river bank today",
                                "Completely different sentence about cooking pasta with garlic and olive oil",
                                "The quick brown fox jumps over the lazy dog near the river bank today!"],
                       "label": ["a", "a", "b", "a"]})

    def test_each_measure_groups_the_fox_sentences(self):
        settings = {"word TF-IDF cosine": 70, "character TF-IDF cosine": 80, "token set ratio": 90, "same first words": 90}
        for method, similarity in settings.items():
            with self.subTest(method):
                out, note = run(self.df, "near_duplicates_by", method=method, similarity=similarity, words=4)
                self.assertIn("cooking pasta", " ".join(out.text))
                self.assertLessEqual(len(out), 2 if method != "same first words" else 2, note)
        # simhash is meant for documents of some length: one word changed in a review is still a copy
        random = np.random.default_rng(0)
        vocabulary = [f"word{n}" for n in range(400)]
        reviews = [" ".join(random.choice(vocabulary, 80)) for _ in range(6)]
        edited = reviews[3].replace(reviews[3].split()[10], "changed", 1)
        found, note = run(pd.DataFrame({"text": reviews + [edited]}), "near_duplicates_by", method="simhash", similarity=85)
        self.assertEqual(len(found), 6, note)
        self.assertNotIn(edited, found.text.tolist())
        exact = run(self.df, "near_duplicates_by", method="same digits and letters only")[0]
        self.assertEqual(len(exact), 3)  # only the copy with "!" goes
        lines = pd.DataFrame({"text": ["header line here\nunique body one is here", "header line here\nunique body one is here\nextra", "something else entirely here"]})
        self.assertEqual(len(run(lines, "near_duplicates_by", method="line overlap", similarity=90)[0]), 2)

    def test_flag_keeps_rows(self):
        out, _ = run(self.df, "near_duplicates_by", method="word TF-IDF cosine", similarity=70, action="flag")
        self.assertEqual(len(out), 4)
        self.assertEqual(out.near_duplicate_of.notna().sum(), 2)


class VectoriseTests(unittest.TestCase):
    df = pd.DataFrame({"text": ["cheap pills buy now", "meeting at noon tomorrow", "buy cheap watches now", "lunch meeting moved to noon"] * 10,
                       "label": ["spam", "ham", "spam", "ham"] * 10})

    def test_each_way_makes_columns_learned_from_training_and_saved(self):
        import json

        for method in textmodel.VECTORS:
            with self.subTest(method):
                out, report = run_steps(self.df.copy(), [("split_data", {}), ("vectorise_text", {"method": method, "size": 4})], family=FAMILY)
                added = [c for c in out.columns if c not in ("text", "label", "split")]
                self.assertGreaterEqual(len(added), 1)
                self.assertLessEqual(len(added), 4 if "topics" not in method else 4)
                self.assertTrue(np.isfinite(out[added].to_numpy(dtype=float)).all())
                json.dumps(report[-1]["learned"])

    def test_counts_and_bm25(self):
        out, _ = run(self.df, "vectorise_text", method="word counts", size=10)
        self.assertEqual(out["word_counts_cheap"].iloc[0], 1)
        self.assertNotIn("word_counts_at", out.columns)  # stop words are left out


class LabelTests(unittest.TestCase):
    def test_flipped_labels_are_found(self):
        rng = np.random.default_rng(0)
        sport = ["football goal match team score win league", "the team won the match with a late goal", "league table football season fans"]
        food = ["bread flour bake oven recipe dough", "cook the pasta with garlic and olive oil", "recipe for cake with sugar and butter"]
        texts = [sport[i % 3] + f" {i}" for i in range(60)] + [food[i % 3] + f" {i}" for i in range(60)]
        labels = ["sport"] * 60 + ["food"] * 60
        flipped = [5, 17, 70, 101]
        for i in flipped:
            labels[i] = "food" if labels[i] == "sport" else "sport"
        df = pd.DataFrame({"text": texts, "label": labels})
        for method in ("confident learning (cross-validated)", "wrong by cross-validation", "neighbours disagree", "Naive Bayes and logistic regression both disagree", "low confidence in the given label"):
            with self.subTest(method):
                out, note = run(df, "label_quality", method=method, strength=0.5 if method.startswith("low") else 0)
                found = set(out.index[out.label_suspect == 1])
                self.assertGreaterEqual(len(set(flipped) & found), 3 if method.startswith("confident") else 4, f"{note}: {sorted(found)}")
                self.assertLessEqual(len(found - set(flipped)), 3)
        fixed, _ = run(df, "label_quality", method="wrong by cross-validation", action="relabel")
        self.assertEqual(fixed.label[5], "sport")

    def test_simple_label_checks(self):
        df = pd.DataFrame({"text": ["a b", "c d", "e f", "g h"], "label": ["Spam", "spam", "spam", "rare"]})
        self.assertEqual(run(df, "label_quality", method="label spelling variants")[0].label_suspect.tolist(), [1, 0, 0, 0])
        self.assertEqual(run(df, "label_quality", method="labels used only once")[0].label_suspect.tolist(), [1, 0, 0, 1])


class AugmentTests(unittest.TestCase):
    def test_each_change_adds_marked_training_copies(self):
        df = pd.DataFrame({"text": ["I do not like the cold weather in winter. It is too dark. We stay inside."] * 4, "label": ["x"] * 4})
        for method in textclean.AUGMENT_NAMES:
            with self.subTest(method):
                out, _ = run(df, "augment_more", method=method)
                self.assertGreater(len(out), 4)
                self.assertEqual(out.augmented.value_counts()["no"], 4)
                self.assertTrue((out[out.augmented == "yes"].text != df.text[0]).all())

    def test_split_keeps_test_rows_untouched(self):
        df = pd.DataFrame({"text": [f"document number {i} has several words in it" for i in range(40)], "label": ["a", "b"] * 20})
        out, _ = run_steps(df, [("split_data", {}), ("augment_more", {"method": "keyboard slips"})], family=FAMILY)
        self.assertTrue((out[out.augmented == "yes"].split == "train").all())


class DefaultsTests(unittest.TestCase):
    def test_every_new_step_runs_with_its_defaults(self):
        df = pd.DataFrame({"text": ["A first document about cats.", "Another one about dogs and cats.", "Third text here, short."] * 4, "label": ["a", "b", "a"] * 4})
        for name in ("normalise_text", "mask_more", "quality_filter", "near_duplicates_by", "label_quality", "split_documents", "tokenise_with", "stem_in_language",
                     "remove_stopwords_in", "text_measures", "extract_items", "keywords", "augment_more", "vectorise_text"):
            with self.subTest(name):
                settings = {p["name"]: p["default"] for p in PARAMS[name]}
                run_steps(df.copy(), [(name, settings)], family=FAMILY)


if __name__ == "__main__":
    unittest.main()
