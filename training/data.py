"""Loading the Dakshina Bangla lexicons and sentence sets."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from normalize import normalize_bangla, normalize_roman

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "dakshina_dataset_v1.0" / "bn"

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<s>", "</s>", "<unk>"]


@dataclass
class Pair:
    roman: str
    native: str
    count: int


def load_lexicon(split: str) -> list[Pair]:
    path = RAW / "lexicons" / f"bn.translit.sampled.{split}.tsv"
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            native, roman, count = line.rstrip("\n").split("\t")
            pairs.append(Pair(normalize_roman(roman), normalize_bangla(native), int(count)))
    return pairs


def references(pairs: list[Pair]) -> dict[str, set[str]]:
    """Every attested Bangla spelling for each romanisation in a split."""
    refs = defaultdict(set)
    for p in pairs:
        refs[p.roman].add(p.native)
    return dict(refs)


def load_sentences(split: str) -> tuple[list[str], list[str]]:
    base = RAW / "romanized" / f"bn.romanized.rejoined.{split}"
    roman = Path(f"{base}.roman.txt").read_text(encoding="utf-8").splitlines()
    native = Path(f"{base}.native.txt").read_text(encoding="utf-8").splitlines()
    assert len(roman) == len(native)
    return roman, native


class Vocab:
    def __init__(self, symbols: list[str]):
        self.itos = SPECIALS + sorted(set(symbols) - set(SPECIALS))
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, word: str) -> list[int]:
        return [self.stoi.get(c, UNK) for c in word]

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == EOS:
                break
            if i >= len(SPECIALS):
                out.append(self.itos[i])
        return "".join(out)


def build_vocabs(pairs: list[Pair]) -> tuple[Vocab, Vocab]:
    src = Vocab(list("abcdefghijklmnopqrstuvwxyz"))
    tgt = Vocab([c for p in pairs for c in p.native])
    return src, tgt
