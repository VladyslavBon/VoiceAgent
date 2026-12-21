"""Typography normalization shared by TTS, guardrails and eval checks: models (gpt-oss)
write non-breaking hyphens, special spaces and dot runs; every consumer must see the same
plain text, or e.g. "thirty\u2011five dollars" reads as "five dollars"."""

import re

_CHAR_MAP = str.maketrans(
    {
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u2012": "-",  # figure dash
        "\u2013": ", ",  # en dash: a pause in speech
        "\u2014": ", ",  # em dash
        "\u00a0": " ",  # no-break space
        "\u202f": " ",  # narrow no-break space
        "\u2009": " ",  # thin space
        "\u2026": "...",  # ellipsis (collapsed below)
    }
)
_DOT_RUN = re.compile(r"\.{2,}")


def clean_for_speech(text: str) -> str:
    return _DOT_RUN.sub(".", text.translate(_CHAR_MAP))
