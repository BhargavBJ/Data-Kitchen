"""Writing values of one kind (codes, names, amounts, addresses…) in one standard way."""
import html
import ipaddress
import re
import unicodedata
import uuid
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pandas as pd

from algortihms.common import is_text, pick, required


# ---------- identifiers with a check ----------

def _digits(value):
    return re.sub(r"\D", "", str(value))


def _email(value, **_):
    text = str(value).strip().casefold().removeprefix("mailto:")
    return text if re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", text) else None


def _email_gmail(value, **_):
    text = _email(value)
    if not text:
        return None
    local, domain = text.split("@", 1)
    if domain in ("gmail.com", "googlemail.com"):
        return local.split("+")[0].replace(".", "") + "@gmail.com"
    return text


def _email_tag(value, **_):
    text = _email(value)
    if not text:
        return None
    local, domain = text.split("@", 1)
    return f"{local.split('+')[0]}@{domain}"


TRACKING = re.compile(r"^(utm_|fbclid|gclid|mc_|ref$|igshid)")


def _url(value, strip_tracking=True, **_):
    text = str(value).strip()
    if not re.match(r"^[a-z][a-z0-9+.-]*://", text, re.I):
        text = "http://" + text
    try:
        parts = urlsplit(text)
    except ValueError:
        return None
    host = (parts.hostname or "").casefold().removeprefix("www.")
    if not host or "." not in host:
        return None
    port = f":{parts.port}" if parts.port and parts.port not in (80, 443) else ""
    query = urlencode(sorted((k, v) for k, v in parse_qsl(parts.query) if not (strip_tracking and TRACKING.match(k.casefold()))))
    return urlunsplit((parts.scheme.casefold(), host + port, parts.path.rstrip("/") or "", query, ""))


def _domain(value, **_):
    found = _url(value)
    return urlsplit(found).hostname if found else None


def _url_no_tracking(value, **_):
    text = str(value).strip()
    if not re.match(r"^[a-z][a-z0-9+.-]*://", text, re.I):
        return None
    parts = urlsplit(text)
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if not TRACKING.match(k.casefold())])
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, parts.fragment))


def _ip_short(value, **_):
    try:
        return ipaddress.ip_address(str(value).strip()).compressed
    except ValueError:
        return None


def _ip_long(value, **_):
    try:
        return ipaddress.ip_address(str(value).strip()).exploded
    except ValueError:
        return None


def _mac(value, **_):
    hexes = re.sub(r"[^0-9a-fA-F]", "", str(value))
    return ":".join(hexes[i:i + 2] for i in range(0, 12, 2)).lower() if len(hexes) == 12 else None


def _isbn13(value, **_):
    digits = re.sub(r"[^0-9Xx]", "", str(value)).upper()
    if len(digits) == 10 and re.fullmatch(r"\d{9}[\dX]", digits):
        if sum((10 - i) * (10 if c == "X" else int(c)) for i, c in enumerate(digits)) % 11:
            return None
        digits = "978" + digits[:9]
        digits += str((10 - sum(int(c) * (1 if i % 2 == 0 else 3) for i, c in enumerate(digits)) % 10) % 10)
        return digits
    if len(digits) == 13 and digits.isdigit() and sum(int(c) * (1 if i % 2 == 0 else 3) for i, c in enumerate(digits)) % 10 == 0:
        return digits
    return None


def _iban(value, **_):
    text = re.sub(r"\s+", "", str(value)).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", text):
        return None
    moved = text[4:] + text[:4]
    return text if int("".join(str(int(c, 36)) for c in moved)) % 97 == 1 else None


def _luhn_ok(digits):
    total = 0
    for i, c in enumerate(reversed(digits)):
        n = int(c)
        if i % 2:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


def _card(value, **_):
    digits = _digits(value)
    return digits if 12 <= len(digits) <= 19 and _luhn_ok(digits) else None


def _uuid(value, **_):
    try:
        return str(uuid.UUID(str(value).strip().strip("{}")))
    except ValueError:
        return None


def _vin(value, **_):
    text = re.sub(r"\s+", "", str(value)).upper()
    return text if re.fullmatch(r"[A-HJ-NPR-Z0-9]{17}", text) else None


def _ssn(value, **_):
    digits = _digits(value)
    if len(digits) != 9 or digits[:3] in ("000", "666") or digits[0] == "9" or digits[3:5] == "00" or digits[5:] == "0000":
        return None
    return f"{digits[:3]}-{digits[3:5]}-{digits[5:]}"


def _us_zip(value, **_):
    digits = _digits(value)
    if len(digits) in (3, 4):
        digits = digits.zfill(5)
    if len(digits) == 5:
        return digits
    return f"{digits[:5]}-{digits[5:]}" if len(digits) == 9 else None


def _uk_postcode(value, **_):
    text = re.sub(r"\s+", "", str(value)).upper()
    return f"{text[:-3]} {text[-3:]}" if re.fullmatch(r"[A-Z]{1,2}\d[A-Z\d]?\d[A-Z]{2}", text) else None


def _ca_postcode(value, **_):
    text = re.sub(r"\s+", "", str(value)).upper()
    return f"{text[:3]} {text[3:]}" if re.fullmatch(r"[ABCEGHJ-NPRSTVXY]\d[A-Z]\d[A-Z]\d", text) else None


def _in_pin(value, **_):
    digits = _digits(value)
    return digits if re.fullmatch(r"[1-9]\d{5}", digits) else None


# ---------- words that mean a code ----------

STATES = {"alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR", "california": "CA", "colorado": "CO", "connecticut": "CT",
          "delaware": "DE", "district of columbia": "DC", "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID", "illinois": "IL",
          "indiana": "IN", "iowa": "IA", "kansas": "KS", "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
          "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS", "missouri": "MO", "montana": "MT",
          "nebraska": "NE", "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM", "new york": "NY",
          "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK", "oregon": "OR", "pennsylvania": "PA",
          "rhode island": "RI", "south carolina": "SC", "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
          "vermont": "VT", "virginia": "VA", "washington": "WA", "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY"}
STATE_CODES = set(STATES.values())
GENDERS = {"m": "male", "male": "male", "man": "male", "boy": "male", "f": "female", "female": "female", "woman": "female", "girl": "female",
           "w": "female", "nb": "non-binary", "non-binary": "non-binary", "nonbinary": "non-binary", "enby": "non-binary", "other": "other",
           "o": "other", "x": "other", "unknown": "unknown", "u": "unknown", "prefer not to say": "unknown", "undisclosed": "unknown"}
CURRENCIES = {"$": "USD", "us$": "USD", "usd": "USD", "dollar": "USD", "dollars": "USD", "€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR",
              "£": "GBP", "gbp": "GBP", "pound": "GBP", "pounds": "GBP", "¥": "JPY", "jpy": "JPY", "yen": "JPY", "₹": "INR", "rs": "INR",
              "rs.": "INR", "inr": "INR", "rupee": "INR", "rupees": "INR", "₩": "KRW", "krw": "KRW", "₽": "RUB", "rub": "RUB", "chf": "CHF",
              "cad": "CAD", "c$": "CAD", "aud": "AUD", "a$": "AUD", "cny": "CNY", "rmb": "CNY", "yuan": "CNY", "mxn": "MXN", "brl": "BRL",
              "r$": "BRL", "sgd": "SGD", "hkd": "HKD", "nzd": "NZD", "sek": "SEK", "nok": "NOK", "dkk": "DKK", "zar": "ZAR", "aed": "AED"}
COLORS = {"black": "#000000", "white": "#FFFFFF", "red": "#FF0000", "green": "#008000", "blue": "#0000FF", "yellow": "#FFFF00",
          "orange": "#FFA500", "purple": "#800080", "pink": "#FFC0CB", "brown": "#A52A2A", "gray": "#808080", "grey": "#808080",
          "cyan": "#00FFFF", "magenta": "#FF00FF", "lime": "#00FF00", "navy": "#000080", "teal": "#008080", "maroon": "#800000",
          "olive": "#808000", "silver": "#C0C0C0", "gold": "#FFD700", "beige": "#F5F5DC", "violet": "#EE82EE", "indigo": "#4B0082"}
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


def _state(value, **_):
    text = re.sub(r"\s+", " ", str(value).replace(".", "")).strip().casefold()
    if text in STATES:
        return STATES[text]
    return text.upper() if text.upper() in STATE_CODES else None


def _gender(value, **_):
    return GENDERS.get(re.sub(r"[.\s]+", " ", str(value)).strip().casefold())


def _currency_code(value, **_):
    return CURRENCIES.get(str(value).strip().casefold())


_LANGUAGES = {}


def _language_index():
    """Every language code and name (lower case) -> its two-letter code, or three-letter if it has none. Built once."""
    if not _LANGUAGES:
        import pycountry

        for language in pycountry.languages:
            code = getattr(language, "alpha_2", None) or language.alpha_3
            for field in ("alpha_2", "alpha_3", "bibliographic", "name", "common_name", "inverted_name"):
                value = getattr(language, field, None)
                if value:
                    _LANGUAGES.setdefault(value.casefold(), code)
    return _LANGUAGES


def _language(value, **_):
    index = _language_index()
    text = str(value).strip().casefold()
    return index.get(text) or index.get(text.split("-")[0].split("_")[0])


def _color(value, **_):
    text = str(value).strip().casefold()
    if text in COLORS:
        return COLORS[text]
    hexes = re.fullmatch(r"#?([0-9a-f]{3}|[0-9a-f]{6})", text)
    if hexes:
        code = hexes.group(1)
        return "#" + (("".join(c * 2 for c in code)) if len(code) == 3 else code).upper()
    rgb = re.fullmatch(r"rgb\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)", text)
    if rgb and all(int(v) <= 255 for v in rgb.groups()):
        return "#%02X%02X%02X" % tuple(int(v) for v in rgb.groups())
    return None


# ---------- times and dates as text ----------

def _time24(value, **_):
    found = re.fullmatch(r"\s*(\d{1,2})(?:[:.h](\d{2}))?(?::(\d{2}))?\s*([ap]\.?m\.?)?\s*", str(value), re.I)
    if not found:
        return None
    hour, minute, second, meridian = int(found.group(1)), int(found.group(2) or 0), found.group(3), (found.group(4) or "").replace(".", "").lower()
    if meridian:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if meridian == "pm" else 0)
    if hour > 23 or minute > 59:
        return None
    return f"{hour:02d}:{minute:02d}" + (f":{int(second):02d}" if second else "")


def _iso_datetime(value, day_first=False, **_):
    stamp = pd.to_datetime(str(value), errors="coerce", dayfirst=day_first, format="mixed")
    return None if pd.isna(stamp) else stamp.isoformat()


def _iso_date(value, day_first=False, **_):
    stamp = pd.to_datetime(str(value), errors="coerce", dayfirst=day_first, format="mixed")
    return None if pd.isna(stamp) else stamp.date().isoformat()


def _day_name(value, **_):
    text = str(value).strip().casefold().rstrip(".")
    for day in DAYS:
        if text == day or (len(text) >= 3 and day.startswith(text)):
            return day.title()
    return None


def _day_number(value, **_):
    name = _day_name(value)
    return DAYS.index(name.lower()) if name else None


def _month_name(value, **_):
    text = str(value).strip().casefold().rstrip(".")
    if text.isdigit() and 1 <= int(text) <= 12:
        return MONTHS[int(text) - 1].title()
    for month in MONTHS:
        if text == month or (len(text) >= 3 and month.startswith(text)):
            return month.title()
    return None


def _month_number(value, **_):
    name = _month_name(value)
    return MONTHS.index(name.lower()) + 1 if name else None


def _quarter(value, **_):
    found = re.search(r"(?:q\s*([1-4]))\D*((?:19|20)\d{2})|((?:19|20)\d{2})\D*q\s*([1-4])", str(value), re.I)
    if not found:
        return None
    quarter, year = (found.group(1), found.group(2)) if found.group(1) else (found.group(4), found.group(3))
    return f"{year}-Q{quarter}"


# ---------- names and addresses ----------

HONORIFICS = {"mr", "mrs", "ms", "miss", "dr", "prof", "sir", "madam", "mx", "shri", "smt"}
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "phd", "md", "esq"}
PARTICLES = {"van", "von", "de", "del", "della", "di", "da", "der", "den", "la", "le", "bin", "ibn", "al", "el", "ter", "ten"}


def _title_name(text):
    out = []
    for i, word in enumerate(text.split()):
        low = word.casefold()
        if i and low in PARTICLES:
            out.append(low)
        elif re.match(r"^mc[a-z]", low):
            out.append("Mc" + low[2:].title())
        elif "'" in low:
            out.append("'".join(part.capitalize() for part in low.split("'")))
        else:
            out.append("-".join(part.capitalize() for part in low.split("-")))
    return " ".join(out)


def _person(value, **_):
    text = re.sub(r"\s+", " ", str(value)).strip()
    words = [w for w in text.split() if w.casefold().strip(".,") not in HONORIFICS | SUFFIXES]
    return _title_name(" ".join(words)) or None


def _last_first(value, **_):
    text = re.sub(r"\s+", " ", str(value)).strip()
    if "," in text:
        last, first = (part.strip() for part in text.split(",", 1))
        text = f"{first} {last}"
    return _person(text)


LEGAL = r"(?:incorporated|inc|corporation|corp|company|co|limited|ltd|llc|llp|plc|gmbh|ag|sa|s\.a|bv|nv|pvt|private|pte|oy|ab|as|srl|spa|pty|lp)"


def _company(value, **_):
    text = re.sub(r"[.,]", " ", str(value))
    text = re.sub(rf"\b{LEGAL}\b", " ", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    return text.title() if text else None


STREET = {"street": "St", "st": "St", "avenue": "Ave", "ave": "Ave", "road": "Rd", "rd": "Rd", "boulevard": "Blvd", "blvd": "Blvd",
          "drive": "Dr", "dr": "Dr", "lane": "Ln", "ln": "Ln", "court": "Ct", "ct": "Ct", "place": "Pl", "pl": "Pl", "square": "Sq",
          "highway": "Hwy", "hwy": "Hwy", "parkway": "Pkwy", "terrace": "Ter", "north": "N", "south": "S", "east": "E", "west": "W",
          "apartment": "Apt", "apt": "Apt", "suite": "Ste", "ste": "Ste", "floor": "Fl", "building": "Bldg"}
EXPANDED = {"st": "Street", "ave": "Avenue", "rd": "Road", "blvd": "Boulevard", "dr": "Drive", "ln": "Lane", "ct": "Court", "pl": "Place",
            "sq": "Square", "hwy": "Highway", "pkwy": "Parkway", "ter": "Terrace", "apt": "Apartment", "ste": "Suite", "fl": "Floor", "bldg": "Building"}


def _address_short(value, **_):
    words = re.sub(r"\s+", " ", str(value)).strip().split(" ")
    return " ".join(STREET.get(w.casefold().strip(".,"), w) + ("," if w.endswith(",") else "") for w in words) or None


def _address_long(value, **_):
    words = re.sub(r"\s+", " ", str(value)).strip().split(" ")
    return " ".join(EXPANDED.get(w.casefold().strip(".,"), w) + ("," if w.endswith(",") else "") for w in words) or None


# ---------- amounts and quantities written in words or odd ways ----------

UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
SCALES = {"hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9}


def _number_words(value, **_):
    words = re.sub(r"[-,]|\band\b", " ", str(value).casefold()).split()
    if not words:
        return None
    total = current = 0
    sign = 1
    for word in words:
        if word in ("minus", "negative"):
            sign = -1
        elif word in UNITS:
            current += UNITS[word]
        elif word in TENS:
            current += TENS[word]
        elif word == "hundred":
            current *= 100
        elif word in SCALES:
            total, current = total + max(current, 1) * SCALES[word], 0
        else:
            return None
    return sign * (total + current)


def _roman(value, **_):
    text = str(value).strip().upper()
    if not re.fullmatch(r"M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})", text) or not text:
        return None
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    for i, c in enumerate(text):
        total += -values[c] if i + 1 < len(text) and values[c] < values[text[i + 1]] else values[c]
    return total


def _ordinal(value, **_):
    found = re.fullmatch(r"\s*(\d+)\s*(?:st|nd|rd|th)\s*", str(value), re.I)
    return int(found.group(1)) if found else None


VULGAR = {"½": 0.5, "¼": 0.25, "¾": 0.75, "⅓": 1 / 3, "⅔": 2 / 3, "⅛": 0.125, "⅜": 0.375, "⅝": 0.625, "⅞": 0.875, "⅕": 0.2, "⅖": 0.4}


def _fraction(value, **_):
    text = str(value).strip()
    for symbol, number in VULGAR.items():
        if symbol in text:
            whole = text.replace(symbol, "").strip()
            return (int(whole) if whole.isdigit() else 0) + number
    found = re.fullmatch(r"(?:(\d+)\s+)?(\d+)\s*/\s*(\d+)", text)
    if found and int(found.group(3)):
        return int(found.group(1) or 0) + int(found.group(2)) / int(found.group(3))
    return None


def _suffix_number(value, **_):
    found = re.fullmatch(r"\s*([-+]?[\d,]*\.?\d+)\s*(k|thousand|m|mm|mn|million|b|bn|billion|t|trillion|lakh|lac|crore|cr)?\s*", str(value), re.I)
    if not found:
        return None
    scale = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mm": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9, "t": 1e12,
             "trillion": 1e12, "lakh": 1e5, "lac": 1e5, "crore": 1e7, "cr": 1e7}
    return float(found.group(1).replace(",", "")) * scale.get((found.group(2) or "").casefold(), 1)


def _accounting(value, **_):
    text = re.sub(r"[^\d.,()\-+]", "", str(value))
    negative = text.startswith("(") and text.endswith(")") or text.endswith("-") or text.startswith("-")
    digits = re.sub(r"[^\d.]", "", text.replace(",", ""))
    try:
        number = float(digits)
    except ValueError:
        return None
    return -number if negative else number


def _european(value, **_):
    text = re.sub(r"[^\d.,\-+]", "", str(value))
    if not text:
        return None
    if "," in text and ("." not in text or text.rfind(",") > text.rfind(".")):
        text = text.replace(".", "").replace(",", ".")
    else:
        text = text.replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def _digits_ascii(value, **_):
    text = "".join(str(unicodedata.digit(c)) if c.isdigit() else c for c in str(value))
    return text


def _scientific(value, **_):
    text = str(value).strip().replace("×", "x").replace("−", "-")
    found = re.fullmatch(r"([-+]?\d*\.?\d+)\s*(?:x|\*)\s*10\s*\^?\s*([-+]?\d+)", text, re.I)
    if found:
        return float(found.group(1)) * 10 ** int(found.group(2))
    try:
        return float(text)
    except ValueError:
        return None


def _bytes(value, **_):
    found = re.fullmatch(r"\s*([\d.,]+)\s*([kmgtp]?i?b?)\s*", str(value), re.I)
    if not found:
        return None
    unit = found.group(2).casefold()
    base = 1024 if "i" in unit else 1000
    power = "bkmgtp".index(unit[0]) if unit and unit[0] in "bkmgtp" else 0
    return float(found.group(1).replace(",", "")) * base ** power


def _range(which):
    def parse(value, **_):
        found = re.fullmatch(r"\s*([-+]?\d*\.?\d+)\s*(?:-|–|—|to)\s*([-+]?\d*\.?\d+)\s*", str(value), re.I)
        if not found:
            return None
        low, high = float(found.group(1)), float(found.group(2))
        return {"middle": (low + high) / 2, "low": min(low, high), "high": max(low, high)}[which]

    return parse


def _dms(value, **_):
    found = re.fullmatch(r"\s*(\d{1,3})\s*[°d]\s*(?:(\d{1,2})\s*['′m]\s*)?(?:(\d{1,2}(?:\.\d+)?)\s*[\"″s]\s*)?([NSEW])?\s*", str(value), re.I)
    if not found:
        return None
    degrees = int(found.group(1)) + int(found.group(2) or 0) / 60 + float(found.group(3) or 0) / 3600
    return -degrees if (found.group(4) or "").upper() in ("S", "W") else degrees


def _feet_inches(value, **_):
    found = re.fullmatch(r"\s*(\d+)\s*(?:'|ft|feet|foot)\s*(?:(\d+(?:\.\d+)?)\s*(?:\"|in|inches)?)?\s*", str(value), re.I)
    return round((int(found.group(1)) * 12 + float(found.group(2) or 0)) * 2.54, 2) if found else None


def _age(value, **_):
    found = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(y|yr|yrs|year|years|m|mo|mos|month|months|w|wk|week|weeks|d|day|days)?\s*(?:old)?\s*", str(value), re.I)
    if not found:
        return None
    unit = (found.group(2) or "y").casefold()
    per_year = {"y": 1, "m": 12, "w": 52.1775, "d": 365.25}[unit[0]]
    return round(float(found.group(1)) / per_year, 4)


# ---------- the characters themselves ----------

def _nfc(value, **_):
    return unicodedata.normalize("NFC", str(value))


def _nfkc(value, **_):
    return unicodedata.normalize("NFKC", str(value))


def _mojibake(value, **_):
    text = str(value)
    try:
        fixed = text.encode("cp1252", errors="strict").decode("utf-8")
        return fixed
    except (UnicodeEncodeError, UnicodeDecodeError):
        try:
            return text.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return text


def _entities(value, **_):
    return html.unescape(str(value))


def _smart(value, **_):
    table = {"‘": "'", "’": "'", "‚": ",", "“": '"', "”": '"', "„": '"', "–": "-", "—": "-", "−": "-", "…": "...", " ": " ", "•": "*"}
    return "".join(table.get(c, c) for c in str(value))


KINDS = {
    "email": _email, "email-gmail-canonical": _email_gmail, "email-remove-plus-tag": _email_tag, "url": _url, "url-domain": _domain,
    "url-remove-tracking": _url_no_tracking, "ip-address-short": _ip_short, "ip-address-full": _ip_long, "mac-address": _mac,
    "isbn-13": _isbn13, "iban": _iban, "credit-card-number": _card, "uuid": _uuid, "vehicle-vin": _vin, "us-ssn": _ssn,
    "us-zip-code": _us_zip, "uk-postcode": _uk_postcode, "canada-postal-code": _ca_postcode, "india-pin-code": _in_pin,
    "us-state": _state, "gender": _gender, "currency-code": _currency_code, "language-code": _language, "colour-hex": _color,
    "time-24-hour": _time24, "date-time-iso-8601": _iso_datetime, "date-iso": _iso_date, "day-name": _day_name, "day-number": _day_number,
    "month-name": _month_name, "month-number": _month_number, "quarter-label": _quarter,
    "person-name": _person, "name-last-first": _last_first, "company-name": _company, "address-abbreviate": _address_short,
    "address-expand": _address_long,
    "number-in-words": _number_words, "roman-numeral": _roman, "ordinal-number": _ordinal, "fraction": _fraction, "number-with-suffix": _suffix_number,
    "accounting-number": _accounting, "european-number": _european, "non-latin-digits": _digits_ascii, "scientific-notation": _scientific,
    "byte-size": _bytes, "range-middle": _range("middle"), "range-low": _range("low"), "range-high": _range("high"),
    "coordinate-degrees-minutes-seconds": _dms, "feet-and-inches-to-cm": _feet_inches, "age-text-to-years": _age,
    "unicode-nfc": _nfc, "unicode-nfkc": _nfkc, "fix-mojibake": _mojibake, "html-entities": _entities, "smart-punctuation": _smart,
}
KIND_NAMES = tuple(KINDS)
NUMERIC = {"number-in-words", "roman-numeral", "ordinal-number", "fraction", "number-with-suffix", "accounting-number", "european-number",
           "scientific-notation", "byte-size", "range-middle", "range-low", "range-high", "coordinate-degrees-minutes-seconds",
           "feet-and-inches-to-cm", "age-text-to-years", "day-number", "month-number"}
CANNOT_FAIL = {"unicode-nfc", "unicode-nfkc", "fix-mojibake", "html-entities", "smart-punctuation", "non-latin-digits"}


def standardise_values(df, columns=None, kind="email", invalid="blank", day_first="no"):
    """Write every value of the chosen columns in one standard form. Values that do not fit become missing (or stay)."""
    if kind not in KINDS:
        raise ValueError("unknown kind")
    function = KINDS[kind]
    out = df.copy()
    changed_bad = 0
    for column in required(out, columns) if columns else []:
        series = out[column]
        if kind in NUMERIC and not is_text(series) and not pd.api.types.is_numeric_dtype(series):
            continue

        seen = {}

        def convert(value):
            nonlocal changed_bad
            if value is None or (not isinstance(value, str) and pd.isna(value)):
                return None
            key = (type(value), value)
            if key not in seen:  # each different value is worked out once
                seen[key] = function(value, day_first=day_first == "yes")
            result = seen[key]
            if result is None:
                changed_bad += 1
                return value if invalid == "keep" else None
            return result

        values = [convert(v) for v in series]
        keeps_text = invalid == "keep" and any(isinstance(v, str) for v in values) and kind in NUMERIC
        out[column] = pd.Series(values, index=out.index, dtype=object if keeps_text or kind not in NUMERIC else "Float64")
    if changed_bad:
        out.attrs["note"] = f"{changed_bad} values did not fit {kind} and " + ("were left as they were" if invalid == "keep" else "were blanked")
    return out
