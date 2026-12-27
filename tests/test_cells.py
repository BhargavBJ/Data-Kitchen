"""The text operations: each with an example and the result it should give."""
import unittest

import pandas as pd

from algortihms import cells
from engine.execute_algorithms import run_steps

CASES = {
    "snake_case": ("Hello World-fooBar", "hello_world_foo_bar"),
    "camelCase": ("hello world_foo", "helloWorldFoo"),
    "PascalCase": ("hello world_foo", "HelloWorldFoo"),
    "kebab-case": ("Hello World", "hello-world"),
    "CONSTANT_CASE": ("max retry count", "MAX_RETRY_COUNT"),
    "Sentence case": ("hello there. HOW ARE you? fine", "Hello there. How are you? Fine"),
    "Smart Title Case": ("the lord of the rings", "The Lord of the Rings"),
    "swap case": ("aBc", "AbC"),
    "remove digits": ("a1b22c", "abc"),
    "remove non-ASCII characters": ("café ☕ ok", "caf  ok"),
    "transliterate to ASCII": ("Straße Æon Łódź", "Strasse AEon Lodz"),
    "remove control characters": ("a\x00b\x07c", "abc"),
    "remove text in brackets": ("Paris (France) trip", "Paris trip"),
    "collapse repeated characters": ("soooo goooood", "soo good"),
    "collapse repeated words": ("the the cat cat cat sat", "the cat sat"),
    "remove duplicate words": ("red Green red green blue", "red Green blue"),
    "sort words": ("pear Apple fig", "Apple fig pear"),
    "reverse word order": ("one two three", "three two one"),
    "first words": ("one two three", "one"),
    "last words": ("one two three", "three"),
    "cut at a word": ("one two three four", "one two three four"),
    "remove leading zeros": ("000123", "123"),
    "strip trailing punctuation": ("done...!", "done"),
    "newlines to spaces": ("a\n\nb\r\nc", "a b c"),
    "expand contractions": ("I can't and won't, they're here", "I cannot and will not, they are here"),
    "expand abbreviations": ("dept info qty", "department information quantity"),
    "fix spacing around punctuation": ("hello ,world !ok", "hello, world! ok"),
    "stem (Porter)": ("running quickly", "run quickli"),
    "stem (Lancaster)": ("running", "run"),
    "stem (Snowball)": ("generously", "generous"),
    "lemmatise (WordNet)": ("dogs mice", "dog mouse"),
    "sound code (Soundex)": ("Robert Rupert", "R163 R163"),
    "sound code (Metaphone)": ("Thompson", "0MPSN"),
    "sound code (NYSIIS)": ("Knight", "NAGT"),
    "pattern shape": ("AB-1234 ok", "AA-9999 aa"),
    "first number": ("order 1,234.50 and 7", "1234.50"),
    "all numbers": ("a 12 b 3.5 c -4", "12 3.5 -4"),
    "text between delimiters": ("go (now) please", "now"),
    "remove prefix": ("ID-42", "42"),
    "remove suffix": ("42 kg", "42"),
    "add prefix": ("42", "ID-42"),
    "add suffix": ("42", "42 kg"),
    "remove all spaces": ("a b\tc", "abc"),
    "tabs to spaces": ("a\tb", "a b"),
    "keep letters and spaces": ("a1 b_2!", "a b"),
    "keep digits and letters": ("a-1 b_2!", "a1b2"),
}
SETTINGS = {"first words": {"count": 1}, "last words": {"count": 1}, "cut at a word": {"count": 50}, "collapse repeated characters": {"count": 2},
            "remove prefix": {"text": "ID-"}, "remove suffix": {"text": " kg"}, "add prefix": {"text": "ID-"}, "add suffix": {"text": " kg"}}


class CellTextTests(unittest.TestCase):
    def test_every_operation_has_an_example(self):
        self.assertEqual(set(CASES), set(cells.OPERATION_NAMES))

    def test_each_example(self):
        for operation, (given, wanted) in CASES.items():
            with self.subTest(operation):
                out, _ = run_steps(pd.DataFrame({"t": [given]}), [("transform_text", {"columns": "t", "operation": operation, **SETTINGS.get(operation, {})})])
                self.assertEqual(out.t.iloc[0], wanted)

    def test_missing_and_numbers_are_left_alone(self):
        df = pd.DataFrame({"t": ["a b", None], "n": [1, 2]})
        out, _ = run_steps(df, [("transform_text", {"operation": "sort words"})])
        self.assertTrue(pd.isna(out.t.iloc[1]))
        self.assertEqual(out.n.tolist(), [1, 2])

    def test_cut_at_a_word_keeps_whole_words(self):
        out, _ = run_steps(pd.DataFrame({"t": ["alpha beta gamma delta"]}), [("transform_text", {"columns": "t", "operation": "cut at a word", "count": 13})])
        self.assertEqual(out.t.iloc[0], "alpha beta")

    def test_a_prefix_operation_without_text_is_refused(self):
        with self.assertRaises(ValueError):
            run_steps(pd.DataFrame({"t": ["a"]}), [("transform_text", {"columns": "t", "operation": "add prefix"})])

    def test_language_is_detected(self):
        df = pd.DataFrame({"t": ["The quick brown fox jumps over the lazy dog and runs home", "Le renard brun saute par-dessus le chien paresseux et rentre", "x", None]})
        out, _ = run_steps(df, [("detect_language", {"columns": "t"})])
        self.assertEqual(out.t_language.tolist()[:2], ["en", "fr"])
        self.assertTrue(pd.isna(out.t_language.iloc[2]) and pd.isna(out.t_language.iloc[3]))


if __name__ == "__main__":
    unittest.main()
