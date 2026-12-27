"""Hide personal details in text.

These are pattern checks: they find things with a recognisable shape (emails, phone,
card and ID numbers). They do not find people's names or street addresses.
"""
import ipaddress

import regex

from algortihms.common import PROTECTED, map_text
from algortihms.nlp import require_text, tidy

EMAIL = regex.compile(r"[\p{L}\p{N}._%+-]+@[\p{L}\p{N}-]+(?:\.[\p{L}\p{N}-]+)*\.\p{L}{2,}")
URL = regex.compile(r"(?:https?://|ftp://|www\.)[^\s<>\"']*[^\s<>\"'.,;:!?)\]}]", regex.I)
MENTION = regex.compile(r"(?<![\p{L}\p{N}_@.])@[A-Za-z0-9_](?:[A-Za-z0-9_.]*[A-Za-z0-9_])?")
CARD = regex.compile(r"(?<![\p{L}\p{N}])\d(?:[ -]?\d){12,18}(?![\p{L}\p{N}])")
OCTET = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
IPV4 = regex.compile(rf"(?<![\p{{L}}\p{{N}}.])(?:{OCTET}\.){{3}}{OCTET}(?![\p{{L}}\p{{N}}]|\.\d)")
IPV6 = regex.compile(r"(?<![\p{L}\p{N}:])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![\p{L}\p{N}:])")

SSN = regex.compile(r"(?<![\p{L}\p{N}-])(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\p{L}\p{N}-])")
AADHAAR = regex.compile(r"(?<![\p{L}\p{N}-])[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?![\p{L}\p{N}-])")
PAN = regex.compile(r"(?<![A-Za-z0-9])[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z](?![A-Za-z0-9])")
IBAN = regex.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?(?![A-Za-z0-9])")


def luhn(value):
    """The check digit every payment card number satisfies."""
    digits = [int(c) for c in value if c.isdigit()][::-1]
    total = sum(digits[0::2]) + sum(sum(divmod(2 * d, 10)) for d in digits[1::2])
    return len(set(digits)) > 1 and total % 10 == 0


# The Verhoeff check used by Aadhaar numbers: the dihedral group of order 10.
TIMES = [[(i + j) % 5 if i < 5 and j < 5 else (i + j - 5) % 5 + 5 if i < 5
          else (i - 5 - j) % 5 + 5 if j < 5 else (i - j) % 5 for j in range(10)] for i in range(10)]
ORDER = [list(range(10)), [1, 5, 7, 6, 2, 8, 3, 0, 9, 4]]
while len(ORDER) < 8:
    ORDER.append([ORDER[-1][n] for n in ORDER[1]])


def verhoeff(value):
    check = 0
    for position, digit in enumerate(reversed([int(c) for c in value if c.isdigit()])):
        check = TIMES[check][ORDER[position % 8][digit]]
    return check == 0


def iban_valid(value):
    value = value.replace(" ", "")
    return 15 <= len(value) <= 34 and int("".join(str(int(c, 36)) for c in value[4:] + value[:4])) % 97 == 1


def _is_ip(value):
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return False
    return any(c.isalnum() for c in value)


def _mask(df, finders, placeholder, action, where):
    """Replace what each (pattern, check) finds, in the text or in every text column."""
    require_text(df)
    replacement = "" if action == "remove" else f"<{placeholder}>"
    hidden = 0

    def clean(value):
        nonlocal hidden
        changed = value
        for pattern, check in finders:
            def swap(match, check=check):
                nonlocal hidden
                if check and not check(match[0]):
                    return match[0]
                hidden += 1
                return replacement

            changed = pattern.sub(swap, changed)
        return value if changed == value else (tidy(changed) if action == "remove" else changed)

    return _apply(df, clean, where, lambda: hidden)


def _apply(df, clean, where, count):
    out = df.copy()
    columns = ["text"] if where == "text only" else [c for c in out.columns if c not in PROTECTED]
    for column in columns:
        if out[column].dtype == object or str(out[column].dtype) in ("str", "string"):
            out[column] = map_text(out[column], clean)
    out.attrs["note"] = f"{count()} found"
    return out


def mask_emails(df, action="replace", where="every column"):
    return _mask(df, [(EMAIL, None)], "EMAIL", action, where)


def mask_urls(df, action="replace", where="every column"):
    return _mask(df, [(URL, None)], "URL", action, where)


def mask_mentions(df, action="replace", where="every column"):
    return _mask(df, [(MENTION, None)], "USER", action, where)


def mask_cards(df, action="replace", where="every column"):
    return _mask(df, [(CARD, luhn)], "CARD", action, where)


def mask_ips(df, action="replace", where="every column"):
    return _mask(df, [(IPV4, None), (IPV6, _is_ip)], "IP", action, where)


ID_KINDS = {"us ssn": [(SSN, None)], "aadhaar": [(AADHAAR, verhoeff)], "pan": [(PAN, None)], "iban": [(IBAN, iban_valid)]}


def mask_ids(df, kind="all", action="replace", where="every column"):
    """US social security, Indian Aadhaar and PAN, and bank account (IBAN) numbers."""
    finders = [finder for name, found in ID_KINDS.items() if kind in ("all", name) for finder in found]
    return _mask(df, finders, "ID", action, where)


def mask_phones(df, country="IN", find="valid numbers", action="replace", where="every column"):
    """Phone numbers. `country` says how to read numbers written without a +code."""
    import phonenumbers

    region = str(country).strip().upper()
    if region not in phonenumbers.SUPPORTED_REGIONS:
        raise ValueError(f"'{country}' is not a country code; use e.g. IN, US, GB")
    leniency = phonenumbers.Leniency.VALID if find == "valid numbers" else phonenumbers.Leniency.POSSIBLE
    replacement = "" if action == "remove" else "<PHONE>"
    hidden = 0

    def clean(value):
        nonlocal hidden
        matches = list(phonenumbers.PhoneNumberMatcher(value, region, leniency=leniency, max_tries=10_000))
        if not matches:
            return value
        changed = value
        for match in reversed(matches):
            changed = changed[:match.start] + replacement + changed[match.end:]
        hidden += len(matches)
        return tidy(changed) if action == "remove" else changed

    return _apply(df, clean, where, lambda: hidden)
