"""Every kind of value `standardise_values` knows, with real examples and what each should become."""
import unittest

import pandas as pd

from algortihms.standardise import KIND_NAMES, KINDS
from engine.execute_algorithms import run_steps

CASES = {
    "email": [("  Bob@Example.COM ", "bob@example.com"), ("nope", None)],
    "email-gmail-canonical": [("B.o.b+news@gmail.com", "bob@gmail.com"), ("a.b@work.org", "a.b@work.org")],
    "email-remove-plus-tag": [("bob+tag@x.org", "bob@x.org")],
    "url": [("HTTP://WWW.Example.com/a/?utm_source=x&b=2&a=1#frag", "http://example.com/a?a=1&b=2"), ("not a url", None)],
    "url-domain": [("https://www.sub.example.com:8080/x", "sub.example.com")],
    "url-remove-tracking": [("https://x.io/a?utm_medium=m&id=3", "https://x.io/a?id=3")],
    "ip-address-short": [("2001:0db8:0000:0000:0000:0000:0000:0001", "2001:db8::1"), ("999.1.1.1", None)],
    "ip-address-full": [("::1", "0000:0000:0000:0000:0000:0000:0000:0001")],
    "mac-address": [("AA-BB-CC-DD-EE-FF", "aa:bb:cc:dd:ee:ff")],
    "isbn-13": [("0-306-40615-2", "9780306406157"), ("978-0-306-40615-7", "9780306406157"), ("0-306-40615-3", None)],
    "iban": [("gb82 west 1234 5698 7654 32", "GB82WEST12345698765432"), ("GB82WEST12345698765433", None)],
    "credit-card-number": [("4539 1488 0343 6467", "4539148803436467"), ("1234 5678 9012 3456", None)],
    "uuid": [("{123E4567-E89B-12D3-A456-426614174000}", "123e4567-e89b-12d3-a456-426614174000")],
    "vehicle-vin": [("1hgcm82633a004352", "1HGCM82633A004352"), ("1HGCM82633A00435I", None)],
    "us-ssn": [("123456789", "123-45-6789"), ("000-12-3456", None)],
    "us-zip-code": [("2134", "02134"), ("941051234", "94105-1234")],
    "uk-postcode": [("sw1a1aa", "SW1A 1AA")],
    "canada-postal-code": [("k1a0b1", "K1A 0B1")],
    "india-pin-code": [("560 001", "560001"), ("060001", None)],
    "us-state": [("california", "CA"), ("N.Y.", "NY"), ("xx", None)],
    "gender": [("F", "female"), ("Non Binary", None), ("prefer not to say", "unknown")],
    "currency-code": [("€", "EUR"), ("rupees", "INR")],
    "language-code": [("French", "fr"), ("de-AT", "de")],
    "colour-hex": [("Red", "#FF0000"), ("#abc", "#AABBCC"), ("rgb(255, 128, 0)", "#FF8000")],
    "time-24-hour": [("3:45 PM", "15:45"), ("12 am", "00:00"), ("25:00", None)],
    "date-iso": [("March 3, 2024", "2024-03-03")],
    "date-time-iso-8601": [("2024-03-03 14:05", "2024-03-03T14:05:00")],
    "day-name": [("tue", "Tuesday")],
    "day-number": [("Sun", 6)],
    "month-name": [("sept", "September"), ("3", "March")],
    "month-number": [("Dec", 12)],
    "quarter-label": [("Q3 2024", "2024-Q3"), ("2023 q1", "2023-Q1")],
    "person-name": [("DR. john o'brien jr.", "John O'Brien"), ("ludwig VAN beethoven", "Ludwig van Beethoven")],
    "name-last-first": [("Smith, John", "John Smith")],
    "company-name": [("ACME Widgets, Inc.", "Acme Widgets"), ("Tata Pvt. Ltd", "Tata")],
    "address-abbreviate": [("12 North Main Street, Apartment 4", "12 N Main St, Apt 4")],
    "address-expand": [("12 Main St", "12 Main Street")],
    "number-in-words": [("twenty three", 23), ("one hundred and five", 105), ("two thousand twenty-four", 2024), ("minus five", -5), ("banana", None)],
    "roman-numeral": [("XIV", 14), ("MMXXIV", 2024), ("IIII", None)],
    "ordinal-number": [("3rd", 3), ("21ST", 21)],
    "fraction": [("1 1/2", 1.5), ("½", 0.5), ("2 ¾", 2.75)],
    "number-with-suffix": [("1.2k", 1200.0), ("3M", 3e6), ("2 lakh", 2e5), ("4,500", 4500.0)],
    "accounting-number": [("(1,234.50)", -1234.5), ("$ 99", 99.0), ("45-", -45.0)],
    "european-number": [("1.234,56", 1234.56), ("1,234.56", 1234.56), ("12,5", 12.5)],
    "non-latin-digits": [("१२३", "123"), ("٤٥", "45")],
    "scientific-notation": [("1.5E3", 1500.0), ("2 x 10^3", 2000.0)],
    "byte-size": [("1.5 GB", 1.5e9), ("2 KiB", 2048.0)],
    "range-middle": [("10-20", 15.0), ("5 to 7", 6.0)],
    "range-low": [("10-20", 10.0)],
    "range-high": [("10 – 20", 20.0)],
    "coordinate-degrees-minutes-seconds": [("40°26′46″N", 40.446111111), ("74°0′21″W", -74.005833333)],
    "feet-and-inches-to-cm": [("5'11\"", 180.34), ("6 ft", 182.88)],
    "age-text-to-years": [("34 yrs", 34.0), ("6 months", 0.5), ("18 mos", 1.5)],
    "unicode-nfc": [("é", "é")],
    "unicode-nfkc": [("ﬁ①", "fi1")],
    "fix-mojibake": [("cafÃ©", "café")],
    "html-entities": [("Tom &amp; Jerry", "Tom & Jerry")],
    "smart-punctuation": [("“hi” — ok…", '"hi" - ok...')],
}


class StandardiseTests(unittest.TestCase):
    def test_every_kind_has_examples(self):
        self.assertEqual(set(CASES), set(KIND_NAMES))

    def test_each_example_becomes_what_it_should(self):
        for kind, examples in CASES.items():
            for given, wanted in examples:
                with self.subTest(kind=kind, given=given):
                    got = KINDS[kind](given)
                    if isinstance(wanted, float):
                        self.assertIsNotNone(got)
                        self.assertAlmostEqual(got, wanted, places=4)
                    else:
                        self.assertEqual(got, wanted)

    def test_the_step_blanks_or_keeps_what_does_not_fit_and_says_how_many(self):
        df = pd.DataFrame({"mail": ["A@B.co", "nonsense", None]})
        out, report = run_steps(df, [("standardise_values", {"columns": "mail", "kind": "email"})])
        self.assertEqual(out.mail.tolist(), ["a@b.co", None, None])
        self.assertIn("1 values did not fit", report[0]["note"])
        kept, _ = run_steps(df, [("standardise_values", {"columns": "mail", "kind": "email", "invalid": "keep"})])
        self.assertEqual(kept.mail.tolist(), ["a@b.co", "nonsense", None])

    def test_number_kinds_make_number_columns(self):
        out, _ = run_steps(pd.DataFrame({"n": ["1.2k", "3M", "x"]}), [("standardise_values", {"columns": "n", "kind": "number-with-suffix"})])
        self.assertEqual(out.n.dropna().tolist(), [1200.0, 3e6])
        self.assertTrue(pd.api.types.is_float_dtype(out.n))

    def test_every_kind_runs_through_the_step_on_text_without_failing(self):
        df = pd.DataFrame({"v": ["abc 123", "1/2", None, "x@y.zz", "10-20"]})
        for kind in KIND_NAMES:
            with self.subTest(kind):
                out, _ = run_steps(df, [("standardise_values", {"columns": "v", "kind": kind})])
                self.assertEqual(len(out), 5)


if __name__ == "__main__":
    unittest.main()
