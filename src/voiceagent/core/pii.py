"""PII detection and masking (deterministic): card numbers (Luhn-checked), emails,
phone numbers. Used for transcripts, logs, and anything sent to a model that doesn't
need the raw value. Names are not detected: regexes can't tell a name from a word."""

import re

_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


def _luhn_ok(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    checksum = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        checksum += d
    return checksum % 10 == 0


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Mask card numbers (Luhn-valid), emails and phone numbers. Returns the redacted
    text and the kinds found. Cards first: a card number also looks like a phone."""
    found: list[str] = []

    def card(m: re.Match[str]) -> str:
        if _luhn_ok(m.group()):
            found.append("card")
            return "[CARD]"
        return m.group()

    text = _CARD.sub(card, text)
    if _EMAIL.search(text):
        found.append("email")
        text = _EMAIL.sub("[EMAIL]", text)
    phones = 0

    def phone(m: re.Match[str]) -> str:
        nonlocal phones
        value = m.group()
        if _DATE.fullmatch(value.strip()) or sum(c.isdigit() for c in value) < 9:
            return value  # dates and short numbers are not phone numbers
        phones += 1
        return "[PHONE]"

    text = _PHONE.sub(phone, text)
    if phones:
        found.append("phone")
    return text, found
