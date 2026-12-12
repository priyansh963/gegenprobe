"""Reading a letter's own date and the patient's birth date, even when the writing order is unclear.

The letters write dates three ways: 25.06.2022 (dots, day first), 25/06/2022 (UK, day first) and
06/25/2022 (US, month first). "07/04/2026" could be 7 April or 4 July. Reading it the wrong way puts
a letter months out of order, which would make a later change look like a conflict. Three pieces of evidence settle it:
1. Dots always mean day first (German style).
2. Any date in the same letter with a number above 12 in one position (14/07/1963) fixes the order for that letter.
3. The patient's birth date is one fixed day. If a letter's reading of it must equal the birth date found
   in the letters that are clear, the order is settled even when the letter's own date is ambiguous.
When nothing settles it, the day-first order is a guess, and the result says so.
"""
import re
from collections import Counter

_NUMBER_DATE = r"(\d{1,2})([/.])(\d{1,2})\2(\d{4})"
DATE_ANY = re.compile(r"(?<![\d/.])" + _NUMBER_DATE + r"(?![\d/])")
DOB = re.compile(r"Date of birth:\s*" + _NUMBER_DATE)
LETTER_DATE = re.compile(r"(?<!of birth)\bDate:\s*" + _NUMBER_DATE)


def to_iso(a: int, b: int, year: int, order: str) -> str | None:
    """'dmy' reads a as the day, 'mdy' reads a as the month. None when the result is not a real calendar day."""
    day, month = (a, b) if order == "dmy" else (b, a)
    days = [31, 29 if year % 4 == 0 and (year % 100 or year % 400 == 0) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    if not 1 <= month <= 12 or not 1 <= day <= days[month - 1]:
        return None
    return f"{year:04}-{month:02}-{day:02}"


def _first(pattern, text):
    match = pattern.search(text)
    return None if not match else (int(match[1]), match[2], int(match[3]), int(match[4]))


def raw_dates(text: str) -> dict:
    """The dates as written: the letter date, the birth date and every other dated number in the text."""
    return {"date": _first(LETTER_DATE, text), "dob": _first(DOB, text),
            "all": [(int(m[1]), m[2], int(m[3]), int(m[4])) for m in DATE_ANY.finditer(text)]}


def _orders_allowed(dates: dict) -> list[str]:
    """Reading orders under which every slash date in the letter is a real day."""
    slashes = [d for d in dates["all"] if d[1] == "/"]
    return [o for o in ("dmy", "mdy") if all(to_iso(a, b, y, o) for a, _, b, y in slashes)]


def resolve_patient(texts: dict[str, str]) -> dict[str, dict]:
    """For every letter of ONE patient: {'date', 'dob', 'order', 'how'}. `texts` maps letter name to its full text."""
    raw = {name: raw_dates(text) for name, text in texts.items()}
    result: dict[str, dict] = {}
    births = Counter()
    for name, dates in raw.items():                      # pass 1: letters the writing itself settles
        slashes = [d for d in dates["all"] if d[1] == "/"]
        if dates["all"] and not slashes:
            order, how = "dmy", "dots mean day first"
        elif len(_orders_allowed(dates)) == 1 and slashes:
            order, how = _orders_allowed(dates)[0], "a date in the letter has a number above 12"
        else:
            continue
        result[name] = {"order": order, "how": how}
        if dates["dob"]:
            iso = to_iso(dates["dob"][0], dates["dob"][2], dates["dob"][3], order)
            births[iso] += iso is not None
    anchor = births.most_common(1)[0][0] if births else None
    for name, dates in raw.items():                      # pass 2: the rest, settled by the birth date
        if name in result:
            continue
        fits = [o for o in _orders_allowed(dates) if dates["dob"] and anchor
                and to_iso(dates["dob"][0], dates["dob"][2], dates["dob"][3], o) == anchor]
        if len(fits) == 1:
            result[name] = {"order": fits[0], "how": "birth date matches the clear letters"}
        else:
            result[name] = {"order": "dmy", "how": "guess"}
    for name, dates in raw.items():
        order = result[name]["order"]
        for field in ("date", "dob"):
            d = dates[field]
            result[name][field] = to_iso(d[0], d[2], d[3], order) if d else None
    return result
