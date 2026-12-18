"""Text normalisation shared by training, evaluation and (mirrored) the browser app.

Bangla text on the web is encoded in several equivalent ways. The Dakshina
lexicons use the decomposed form of the nukta letters (য + ়), so everything
is mapped to that form before training or scoring.
"""

import re
import unicodedata

_BN_FIXES = [
    ("\u09dc", "\u09a1\u09bc"),  # ড় -> ড + ়
    ("\u09dd", "\u09a2\u09bc"),  # ঢ় -> ঢ + ়
    ("\u09df", "\u09af\u09bc"),  # য় -> য + ়
    ("\u09a4\u09cd\u200d", "\u09ce"),  # old khanda ta (ত + ্ + ZWJ) -> ৎ
    ("\u0985\u09be", "\u0986"),  # অ + া typed for আ
    ("\u200c", ""),  # zero width non-joiner
    ("\u200d", ""),  # zero width joiner
]

BN_LETTER = re.compile(r"[\u0980-\u09ff]+")
ROMAN_WORD = re.compile(r"[a-z]+")


def normalize_bangla(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    for old, new in _BN_FIXES:
        text = text.replace(old, new)
    return text


def normalize_roman(text: str) -> str:
    return text.lower()


def bangla_words(text: str) -> list[str]:
    """Bangla-script words of a sentence, punctuation and digits dropped."""
    return [w for w in BN_LETTER.findall(normalize_bangla(text)) if not w.isdigit()]


def roman_words(text: str) -> list[str]:
    return ROMAN_WORD.findall(normalize_roman(text))
