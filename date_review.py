"""Flag dates for review without rewriting historical transcriptions."""
from datetime import date
import unicodedata


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def date_fields(text):
    """Identify trailing day/month/year or year/register-number fields."""
    words = normalize_text(text).casefold().split()
    if len(words) >= 3 and words[-2].isdigit() and len(words[-2]) == 4 and words[-1].isdigit():
        return words[-2], words[-1]
    if len(words) >= 4 and words[-3].isdecimal() and len(words[-3]) <= 2 and 1 <= int(words[-3]) <= 31:
        if any(c.isalpha() for c in words[-2]) and (words[-1].isdecimal() or words[-1] in {"id", "is"}):
            return tuple(words[-3:])
    return ()


_MONTHS = {
    word: number
    for number, aliases in enumerate([
        "janvier janv", "février fevrier fév fèv fev", "mars", "avril avr",
        "mai", "juin", "juillet juil", "août aout", "septembre sept 7bre 7b",
        "octobre oct 8bre 8b", "novembre nov 9bre 9b", "décembre decembre déc xbre 10bre",
    ], 1)
    for word in aliases.split()
}


def comparison_key(fields):
    """Return a conservative comparison key. Do not infer omitted centuries."""
    if len(fields) == 2:
        year, number = fields
        if len(year) == 4 and year.isdecimal() and number.isdecimal():
            return year, number
    if len(fields) == 3:
        day, month, year = fields
        month_id = _MONTHS.get(month.rstrip("."))
        if month_id and year.isdecimal() and len(year) in (2, 4):
            try:
                # A two-digit year has an unknown century. Allow possible leap days.
                date(int(year) if len(year) == 4 else 2000 + int(year), month_id, int(day))
            except ValueError:
                return None
            return int(day), month_id, year
    return None


def date_status(transcription, second):
    """Compare with a second reading: a bare date or a whole row.

    Agreement is a review signal, not proof that a date is correct.
    """
    fields = date_fields(transcription)
    if not fields:
        return "missing_or_incomplete"
    key = comparison_key(fields)
    if key is None:
        return "check_format"
    if second is None:
        return "no_divider"
    other = comparison_key(date_fields(second) or tuple(normalize_text(second).casefold().split()))
    if other is None:
        return "second_reading_unclear"
    return "agree" if other == key else "disagree"


def page_year(text):
    fields = date_fields(text)
    year = fields[0] if len(fields) == 2 else fields[-1] if fields else ""
    return int(year) if len(year) == 4 and year.isdecimal() else None


def page_review(transcriptions, second_readings=None, span=9, minimum=5):
    """Return one status per row of a page.

    A ten-year table spans at most nine years between entries, so a year
    further than that from the page's median is suspect.
    """
    seconds = second_readings or [None] * len(transcriptions)
    statuses = [date_status(text, second) for text, second in zip(transcriptions, seconds)]
    years = [page_year(text) for text in transcriptions]
    known = sorted(year for year in years if year is not None)
    if len(known) >= minimum:
        median = known[len(known) // 2]
        for i, year in enumerate(years):
            if year is not None and abs(year - median) > span and statuses[i] != "check_format":
                statuses[i] = "year_outlier"
    return statuses
