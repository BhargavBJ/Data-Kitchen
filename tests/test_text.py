import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

from engine import text
from engine.text_steps import ALGORITHMS, PARAMS
from ingestion import text_documents
from ui.app import app

HEADERS = {"X-Data-Kitchen": "1"}


def docs(*texts, **columns):
    return pd.DataFrame({"text": pd.Series(texts, dtype=object), **columns})


def run(value, step, **params):
    """One step on one piece of text."""
    return text.clean(docs(value), [(step, params)])[0]["text"].iloc[0]


def write(folder, files):
    for name, content in files.items():
        path = Path(folder) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))


class FixingTests(unittest.TestCase):
    def test_broken_text(self):
        self.assertEqual(run("cafÃ© donâ€™t", "fix_encoding"), "café don’t")
        self.assertEqual(run("café à Paris", "fix_encoding"), "café à Paris")  # good text is left alone
        self.assertEqual(run("a​b\x00c‍d", "fix_unicode"), "abc‍d")
        self.assertEqual(run("<p>Fish &amp; chips</p><script>x()</script><br>Tea <b>now</b>", "strip_html"),
                         "Fish & chips\n\nTea now")
        self.assertEqual(run("if a < b and c > d", "strip_html"), "if a < b and c > d")
        self.assertEqual(run("# Title\n\n- **bold** [link](http://x.y) `code` snake_case_name", "remove_markdown"),
                         "Title\n\nbold link code snake_case_name")
        self.assertEqual(run("an exam-\nple of\nwrapping\n\nnext", "unwrap_lines"), "an example of wrapping\n\nnext")
        self.assertEqual(run("“Hi” — it’s…", "standard_punctuation"), '"Hi" - it\'s...')
        self.assertEqual(run("  a   b \n\n\n\n c ", "tidy_spaces"), "a b\n\nc")

    def test_symbols(self):
        self.assertEqual(run("Love #DataScience and #big_data", "split_hashtags"), "Love Data Science and big data")
        self.assertEqual(run("hi 👩‍💻 there 🇮🇳 © 2024", "remove_emojis"), "hi there © 2024")
        self.assertEqual(run("I paid 1,200.50 for mp3 files", "remove_numbers"), "I paid for mp3 files")
        self.assertEqual(run("room 12", "remove_numbers", action="replace with <NUM>"), "room <NUM>")
        self.assertEqual(run("soooo goooood!!!!! .....", "squeeze_repeats"), "soo good! ...")
        self.assertEqual(run("don't stop, <EMAIL>!", "remove_punctuation"), "dont stop <EMAIL>")

    def test_indian_scripts_survive(self):
        hindi = "हिन्दी में लिखा"
        for step in ("fix_unicode", "remove_punctuation", "remove_accents", "change_case", "remove_stopwords"):
            with self.subTest(step):
                self.assertEqual(run(hindi, step), hindi)

    def test_normalising(self):
        self.assertEqual(run("Don't go, it's John's and I can't", "expand_contractions"),
                         "Do not go, it is John's and I cannot")
        self.assertEqual(run("Ask <EMAIL> NOW", "change_case"), "ask <EMAIL> now")
        self.assertEqual(run("café naïve", "remove_accents"), "cafe naive")
        self.assertEqual(run("this is speling", "spell_correct"), "this is spelling")


class PrivacyTests(unittest.TestCase):
    def test_masks(self):
        self.assertEqual(run("mail ravi.k@example.co.in now", "mask_emails"), "mail <EMAIL> now")
        self.assertEqual(run("see https://a.com/x?y=1. ok", "mask_urls"), "see <URL>. ok")
        self.assertEqual(run("thanks @ravi_k", "mask_mentions"), "thanks <USER>")
        self.assertEqual(run("card 4111 1111 1111 1111 ok", "mask_cards"), "card <CARD> ok")
        self.assertEqual(run("order 4111 1111 1111 1112", "mask_cards"), "order 4111 1111 1111 1112")  # fails the check
        self.assertEqual(run("from 192.168.1.10 and 2001:db8::1 at 12:30:45", "mask_ips"),
                         "from <IP> and <IP> at 12:30:45")
        self.assertEqual(run("ssn 123-45-6789 pan ABCPE1234F", "mask_ids"), "ssn <ID> pan <ID>")
        self.assertEqual(run("IBAN GB82 WEST 1234 5698 7654 32 done", "mask_ids"), "IBAN <ID> done")
        self.assertEqual(run("aadhaar 2341 2341 2346", "mask_ids"), "aadhaar <ID>")
        self.assertEqual(run("call 98765 43210 today", "mask_phones"), "call <PHONE> today")
        self.assertEqual(run("call 98765 43210 today", "mask_phones", action="remove"), "call today")

    def test_every_column_is_masked_unless_told_otherwise(self):
        data = docs("a@b.com", contact=["c@d.com"])
        everywhere = text.clean(data, [("mask_emails", {})])
        self.assertEqual(everywhere[0].iloc[0].tolist(), ["<EMAIL>", "<EMAIL>"])
        self.assertEqual(everywhere[2][0]["note"], "2 found")
        only = text.clean(data, [("mask_emails", {"where": "text only"})])[0]
        self.assertEqual(only.iloc[0].tolist(), ["<EMAIL>", "c@d.com"])


class FilterTests(unittest.TestCase):
    def test_removed_documents_are_listed_with_the_reason(self):
        data = docs("The cat sat on the mat.", "the cat sat on the mat", "", "ok", label=["a", "a", "b", "b"])
        cleaned, removed, _ = text.clean(data, [("remove_empty", {}), ("filter_length", {"minimum": 2}),
                                                ("exact_duplicates", {})])
        self.assertEqual(cleaned["text"].tolist(), ["The cat sat on the mat."])
        self.assertEqual(removed["removed_by"].tolist(), ["Remove empty", "Filter by length", "Remove duplicates"])

    def test_near_duplicates_and_split_priority(self):
        long = "the quick brown fox jumps over the lazy dog near the river bank today"
        data = docs(long, long + " again", "something completely different is written here", split=["train", "test", "train"])
        cleaned = text.clean(data, [("near_duplicates", {})])[0]
        self.assertEqual(cleaned["split"].tolist(), ["test", "train"])  # the test copy is the one kept

    def test_labels(self):
        data = docs("good", "Good!", "bad", "meh", label=["pos", "neg", "neg", None])
        self.assertEqual(text.clean(data, [("conflicting_labels", {})])[0]["text"].tolist(), ["bad", "meh"])
        self.assertEqual(text.clean(data, [("remove_unlabelled", {})])[0].shape[0], 3)
        renamed = text.clean(data, [("rename_labels", {"mapping": "pos => 1\nneg =>"})])[0]
        self.assertEqual(renamed["text"].tolist(), ["good", "meh"])
        self.assertEqual(text.clean(data, [("drop_rare_labels", {"minimum": 2})])[0]["label"].dropna().tolist(), ["neg", "neg"])
        with self.assertRaisesRegex(ValueError, "label"):
            text.clean(docs("x"), [("remove_unlabelled", {})])

    def test_patterns_and_languages(self):
        data = docs("Click here to unsubscribe", "Ceci est une phrase écrite en français pour le test",
                    "This is a perfectly ordinary sentence written in English")
        self.assertEqual(len(text.clean(data, [("filter_pattern", {"pattern": "unsubscribe"})])[0]), 2)
        kept, removed, report = text.clean(data.iloc[1:], [("keep_languages", {"languages": "en"})])
        self.assertEqual(kept["text"].tolist(), [data["text"].iloc[2]])
        self.assertIn("fr 1", report[0]["note"])
        short = docs("Ok lar... Joking", "see u", "haha", "12345 67890")  # too little to judge, so kept
        self.assertEqual(len(text.clean(short, [("keep_languages", {})])[0]), 4)


class WordTests(unittest.TestCase):
    def test_words(self):
        self.assertEqual(run("This is not the end, my friend", "remove_stopwords"), "not end, friend")
        self.assertEqual(run("running runs <EMAIL>", "stem_words"), "run run <EMAIL>")
        self.assertEqual(run("The mice were running", "lemmatise"), "The mouse be run")
        out = text.clean(docs("Hi there, you!"), [("tokenise", {"keep": "words and punctuation"})])[0]
        self.assertEqual(out["tokens"].iloc[0], "Hi there , you !")
        self.assertEqual(out["token_count"].iloc[0], 5)

    def test_splitting_documents(self):
        out = text.clean(docs("Dr. Rao came. He left!", "One."), [("split_sentences", {})])[0]
        self.assertEqual(out["text"].tolist(), ["Dr. Rao came.", "He left!", "One."])
        self.assertEqual(out["doc"].tolist(), [1, 1, 2])
        out = text.clean(docs("a b c d e f g"), [("chunk_text", {"words": 3, "overlap": 1})])[0]
        self.assertEqual(out["text"].tolist(), ["a b c", "c d e", "e f g"])

    def test_learned_steps_use_training_rows_only(self):
        data = docs("apple apple", "apple zebra", "zebra zebra", split=["train", "train", "test"])
        cleaned = text.clean(data, [("remove_rare_words", {"minimum": 2})])[0]
        self.assertEqual(cleaned["text"].tolist(), ["apple apple", "apple", ""])


class TrainingTests(unittest.TestCase):
    def data(self):
        texts = [f"document number {n} about topic {n % 7} with words {n * 13}" for n in range(100)]
        return docs(*texts, label=["a"] * 80 + ["b"] * 20)

    def test_split_keeps_class_mix_and_documents_together(self):
        out = text.clean(self.data(), [("split_data", {})])[0]
        counts = out.groupby(["label", "split"]).size()
        self.assertEqual(counts["a", "test"], 12)
        self.assertEqual(counts["b", "test"], 3)
        chunked = text.clean(docs(*["one two three four five six"] * 1, "seven eight nine ten eleven twelve"),
                             [("chunk_text", {"words": 2, "overlap": 0}), ("split_data", {"test": 40, "validation": 0})])[0]
        self.assertTrue((chunked.groupby("doc")["split"].nunique() == 1).all())

    def test_split_runs_before_augmenting_and_balancing(self):
        steps = [("balance_classes", {"method": "oversample"}), ("augment", {}), ("split_data", {})]
        cleaned, removed, report = text.clean(self.data(), steps)
        self.assertEqual([entry["step"] for entry in report], ["split_data", "balance_classes", "augment"])
        self.assertEqual(len(removed), 0)
        extra = cleaned[cleaned["augmented"] == "yes"]
        self.assertTrue(len(extra))
        self.assertEqual(set(extra["split"]), {"train"})
        held = set(cleaned.loc[cleaned["split"] != "train", "text"])
        self.assertFalse(held & set(cleaned.loc[cleaned["split"] == "train", "text"]))

    def test_undersampling_lists_nothing_from_the_held_out_rows(self):
        cleaned, removed, _ = text.clean(self.data(), [("split_data", {}), ("balance_classes", {})])
        train = cleaned[cleaned["split"] == "train"]["label"].value_counts()
        self.assertEqual(train["a"], train["b"])
        self.assertEqual(len(cleaned) + len(removed), 100)

    def test_kfold_and_tfidf(self):
        out = text.clean(self.data(), [("kfold", {}), ("tfidf", {"words": 5})])[0]
        self.assertEqual(sorted(out["fold"].unique()), [1, 2, 3, 4, 5])
        self.assertEqual(sum(c.startswith("text_tfidf_") for c in out.columns), 5)

    def test_every_step_runs_with_default_settings(self):
        data = docs("Hello <b>World</b>, mail me@x.com!", "", None, "It's 2024 and we're running...",
                    label=["a", "b", None, "a"])
        for name in ALGORITHMS:
            with self.subTest(name):
                params = {p["name"]: p["default"] for p in PARAMS[name]}
                text.clean(data, [(name, params)])
                if name != "tfidf":  # with no words to count it says so instead
                    text.clean(data.iloc[:0], [(name, params)])

    def test_suggestions(self):
        data = docs("<p>hi</p>", "<p>hi</p>", "a@b.com  ", "", label=["x", "y", "x", "x"])
        self.assertEqual(text.suggest(data), ["strip_html", "tidy_spaces", "mask_emails", "remove_empty",
                                              "exact_duplicates", "conflicting_labels"])


class LoadingTests(unittest.TestCase):
    def load(self, files, unit="auto"):
        with tempfile.TemporaryDirectory() as folder:
            write(folder, files)
            return text_documents.load(folder, unit)

    def test_folder_names_are_labels(self):
        found = self.load({"reviews/train/pos/1.txt": "good\nvery good", "reviews/train/neg/2.txt": "bad",
                           "reviews/test/pos/3.txt": "nice", "reviews/README.txt": "about"})
        self.assertEqual(found["unit"], "file")
        frame = found["frame"]
        self.assertEqual(sorted(frame["label"]), ["neg", "pos", "pos"])
        self.assertEqual(sorted(frame["split"]), ["test", "train", "train"])
        self.assertIn("good\nvery good", frame["text"].tolist())

    def test_units(self):
        files = {"a.txt": "one\ntwo\n\nthree"}
        self.assertEqual(self.load(files)["frame"]["text"].tolist(), ["one", "two", "three"])
        self.assertEqual(self.load(files, "paragraph")["frame"]["text"].tolist(), ["one\ntwo", "three"])
        self.assertEqual(len(self.load(files, "file")["frame"]), 1)
        self.assertEqual(self.load({"w.txt": "caf\xe9".encode("cp1252")})["frame"]["text"].iloc[0], "café")

    def test_tables_of_documents(self):
        found = self.load({"data.csv": "id,sentiment,review\n1,pos,a long review of the film\n2,neg,another long review here\n",
                           "readme.txt": "notes"})
        self.assertEqual((found["text_column"], found["label_column"]), ("review", "sentiment"))
        self.assertEqual(found["frame"].columns.tolist(), ["text", "label", "id"])
        lines = '{"headline": "Cats win again", "category": 1}\n{"headline": "Dogs lose badly", "category": 2}\n'
        for name in ("data.jsonl", "data.json"):  # Kaggle often names JSON Lines .json
            self.assertEqual(self.load({name: lines})["frame"]["label"].tolist(), ["1", "2"])
        wrapped = json.dumps({"version": 1, "data": [{"text": "hi there", "extra": [1, 2]}]})
        self.assertEqual(self.load({"d.json": wrapped})["frame"].iloc[0].tolist(), ["hi there", "[1, 2]"])
        split = self.load({"train.csv": "text,label\nx y,a\n", "test.csv": "text,label\nz w,b\n"})["frame"]
        self.assertEqual(sorted(split["split"]), ["test", "train"])

    def test_stray_columns_are_left_out(self):
        rows = "".join(f"ham,message number {n},,\n" for n in range(60))
        found = self.load({"spam.csv": f"v1,v2,,\n{rows}"})
        self.assertEqual(found["frame"].columns.tolist(), ["text", "label"] if found["label_column"] else ["text", "v1"])
        self.assertIn("Left out nearly empty columns", found["warnings"][0])

    def test_clashing_column_names(self):
        raw = pd.DataFrame({"body": ["hello"], "text": ["other"], "doc": [7]})
        self.assertEqual(text_documents.standardise(raw, "body").columns.tolist(), ["text", "text_original", "doc_original"])


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def post(self, url, **data):
        return self.client.post(url, data=data, headers=HEADERS, content_type="multipart/form-data")

    def test_upload_clean_download(self):
        page = self.client.get("/").get_data(as_text=True)
        self.assertIn('data-family="text"', page)
        content = "title,review,stars\n" + "".join(
            f"t{n},<p>review number {n} mail me@x.com</p>,{n % 2}\n" for n in range(30))
        loaded = self.post("/api/inspect", kind="text", file=(io.BytesIO(content.encode()), "r.csv")).get_json()
        self.assertEqual((loaded["text_column"], loaded["label_column"]), ("review", "stars"))
        self.assertEqual(loaded["summary"]["documents"], 30)
        self.assertIn(["strip_html", {}], loaded["suggested"])

        changed = self.post("/api/text/columns", id=loaded["id"], text_column="title", label_column="").get_json()
        self.assertEqual(changed["summary"]["classes"], {})
        self.assertEqual(self.post("/api/text/columns", id=loaded["id"], text_column="nope").status_code, 400)
        self.post("/api/text/columns", id=loaded["id"], text_column="review", label_column="stars")

        steps = [["strip_html", {}], ["mask_emails", {}], ["filter_pattern", {"pattern": r"\b7\b"}],
                 ["remove_rare_words", {"minimum": 2}], ["split_data", {}]]
        cooked = self.post("/api/text/process", id=loaded["id"], steps=json.dumps(steps)).get_json()
        self.assertEqual(cooked["after"]["documents"], 29)
        self.assertEqual(cooked["removed_count"], 1)
        self.assertIn("<EMAIL>", cooked["cleaned"]["rows"][0][0])

        download = self.post("/api/download", id=loaded["id"], format="jsonl")
        self.assertIn("dataset-cleaned.jsonl", download.headers["Content-Disposition"])
        self.assertEqual(len(download.get_data(as_text=True).strip().split("\n")), 29)
        removed = self.post("/api/download", id=loaded["id"], format="csv", what="removed")
        self.assertIn("removed.csv", removed.headers["Content-Disposition"])
        parts = self.post("/api/download", id=loaded["id"], format="jsonl", by_split="yes")
        self.assertEqual(len(zipfile.ZipFile(io.BytesIO(parts.data)).namelist()), 3)

        recipe = json.loads(self.post("/api/recipe", id=loaded["id"]).data)
        self.assertEqual(recipe["kind"], "text")
        learned = next(step for step in recipe["steps"] if step["name"] == "remove_rare_words")["learned"]
        again = self.post("/api/text/process", id=loaded["id"],
                          steps=json.dumps([["remove_rare_words", {"minimum": 2}, learned]]))
        self.assertEqual(again.status_code, 200, again.get_data(as_text=True))

    def test_zip_of_labelled_folders(self):
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w") as archive:
            for n in range(4):
                archive.writestr(f"set/spam/{n}.txt", f"win money now {n}")
                archive.writestr(f"set/ham/{n}.txt", f"see you at lunch {n}")
        content.seek(0)
        loaded = self.post("/api/inspect", kind="text", file=(content, "set.zip")).get_json()
        self.assertEqual(loaded["summary"]["classes"], {"ham": 4, "spam": 4})
        self.assertFalse(loaded["structured"])


if __name__ == "__main__":
    unittest.main()
