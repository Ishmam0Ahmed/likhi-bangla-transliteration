"""Rule-based baseline in the style of phonetic keyboards such as Avro.

Phonetic keyboards map typed letters to Bangla with fixed rules and expect a
disciplined spelling (for example `amOra` for আমরা, since `amra` gives আম্রা).
People typing everyday Banglish do not follow such conventions, which is the
gap a learned model is meant to close. Only lowercase input is handled because
the evaluation data, like most casual typing, is lowercase.
"""

HASANT = "\u09cd"

CONSONANTS = {
    "kkh": "ক্ষ", "ksh": "ক্ষ", "kh": "খ", "gh": "ঘ", "ng": "ং", "ch": "ছ", "jh": "ঝ",
    "th": "থ", "dh": "ধ", "ph": "ফ", "bh": "ভ", "sh": "শ", "rr": "ড়",
    "k": "ক", "g": "গ", "c": "চ", "j": "জ", "t": "ত", "d": "দ", "n": "ন", "p": "প",
    "f": "ফ", "b": "ব", "v": "ভ", "m": "ম", "z": "য", "r": "র", "l": "ল", "s": "স",
    "h": "হ", "q": "ক", "x": "ক্স",
}

# roman -> (independent vowel, vowel sign after a consonant)
VOWELS = {
    "oi": ("ঐ", "ৈ"), "ou": ("ঔ", "ৌ"), "ee": ("ঈ", "ী"), "oo": ("উ", "ু"),
    "rri": ("ঋ", "ৃ"),
    "a": ("আ", "া"), "i": ("ই", "ি"), "u": ("উ", "ু"), "e": ("এ", "ে"), "o": ("অ", ""),
}

# Characters that end a consonant cluster without taking a hasant.
NO_JOIN = {"ং"}

_PATTERNS = sorted(list(CONSONANTS) + list(VOWELS) + ["y", "w"], key=len, reverse=True)


def _tokens(word: str):
    i = 0
    while i < len(word):
        for p in _PATTERNS:
            if word.startswith(p, i):
                yield p
                i += len(p)
                break
        else:
            yield word[i]
            i += 1


def transliterate(word: str) -> str:
    out = []
    prev = None  # "C" consonant, "V" vowel, None start
    for tok in _tokens(word.lower()):
        if tok in CONSONANTS:
            bn = CONSONANTS[tok]
            if prev == "C" and out and out[-1] not in NO_JOIN:
                out.append(HASANT)
            out.append(bn)
            prev = "C"
        elif tok in VOWELS:
            indep, sign = VOWELS[tok]
            out.append(sign if prev == "C" else indep)
            prev = "V"
        elif tok == "y":
            if prev == "C":
                out.append(HASANT + "য")
            else:
                out.append("য\u09bc")
            prev = "C"
        elif tok == "w":
            out.append("ও" if prev != "C" else "ো")
            prev = "V"
        else:
            out.append(tok)
            prev = None
    return "".join(out)
