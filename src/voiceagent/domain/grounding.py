"""Grounding checks: a value the agent captured must actually appear in what the caller
said. Deterministic, no LLM: this is the last line against invented data being written
to the database.

Found live: LiveKit's GetPhoneNumberTask prompt contains an example number
("555 123 4567"); a small model "confirmed" that example instead of the number the
caller dictated, and the booking was stored with it.
"""

import re

_WORD_DIGITS = {
    "zero": "0", "oh": "0", "o": "0", "nought": "0",
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9",
}  # fmt: skip
_REPEAT = {"double": 2, "triple": 3}


def spoken_digits(text: str) -> str:
    """Digit stream of an utterance: "zero nine seven, double five 12" -> "09755" + "12".
    Only digits are kept, so digits split across words/turns join up."""
    out: list[str] = []
    repeat = 1
    for tok in re.findall(r"[a-z]+|\d+", text.lower()):
        if tok in _REPEAT:
            repeat = _REPEAT[tok]
            continue
        digits = tok if tok.isdigit() else _WORD_DIGITS.get(tok)
        if digits is None:
            repeat = 1
            continue
        out.append(digits[0] * repeat + digits[1:] if repeat > 1 else digits)
        repeat = 1
    return "".join(out)


def phone_is_grounded(phone: str, user_texts: list[str]) -> bool:
    """True if the number's digits were spoken by the caller. A country code the model
    added ("+380...") is tolerated: the last 9 digits must have been said."""
    digits = re.sub(r"\D", "", phone)
    if len(digits) < 7:
        return False
    stream = "".join(spoken_digits(t) for t in user_texts)
    return digits in stream or (len(digits) > 9 and digits[-9:] in stream)


def name_is_grounded(name: str, user_texts: list[str]) -> bool:
    """True if every part of the name was said by the caller (case-insensitive)."""
    said = set(re.findall(r"[a-z']+", " ".join(user_texts).lower()))
    parts = re.findall(r"[a-z']+", name.lower())
    return bool(parts) and all(p in said for p in parts)
