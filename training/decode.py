"""Combining the word model with the language model.

Each Banglish word gets a short list of Bangla candidates from beam search.
For a single word, candidates are re-ranked with a unigram prior; for a
sentence, a Viterbi pass over the candidate lattice adds bigram context.
The browser runs the same algorithm (app/js/decoder.js).
"""

import re
from dataclasses import dataclass

import torch

from beam import Trie, beam_search
from data import Vocab
from model import MAX_LEN, Transliterator

TOKEN = re.compile(r"[A-Za-z]+(?:['\-][A-Za-z]+)*|\d+|\s+|.", re.S)
PUNCT = {".": "।", "|": "।"}
SENTENCE_END = {".", "?", "!", "|", "।", "\n"}
BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


@dataclass
class Weights:
    model: float = 1.0  # weight on log P(bangla | banglish) from the transliterator
    lm: float = 1.0  # weight on the language model
    oov: float = 0.0  # penalty subtracted from the LM score of out-of-vocabulary candidates
    rescue: float = 0.0  # subtracted from candidates found only by the vocabulary-constrained beam


def load_model(path):
    ck = torch.load(path, map_location="cpu")
    model = Transliterator(**ck["config"])
    model.load_state_dict(ck["state"])
    model.eval()
    src, tgt = Vocab([]), Vocab([])
    src.itos, tgt.itos = ck["src_vocab"], ck["tgt_vocab"]
    src.stoi = {s: i for i, s in enumerate(src.itos)}
    tgt.stoi = {s: i for i, s in enumerate(tgt.itos)}
    return model, src, tgt


def clean_roman(word: str) -> str:
    return re.sub(r"[^a-z]", "", word.lower())


def vocab_trie(words, tgt: Vocab):
    """Trie over the language model vocabulary, in target token ids."""
    seqs = [tgt.encode(w) for w in words]
    return Trie([s for s in seqs if 3 not in s and len(s) < MAX_LEN - 2])


class Candidates:
    """Beam search results, cached per Banglish word.

    With a vocabulary trie, a second, constrained beam adds in-vocabulary words
    the free beam missed; free-beam candidates come first.
    """

    def __init__(self, model, src, tgt, beam=8, batch=256, trie=None, rescue=0.0):
        self.model, self.src, self.tgt, self.beam, self.batch, self.trie = model, src, tgt, beam, batch, trie
        self.rescue = rescue  # penalty on constrained-only candidates, see Weights.rescue
        self.cache = {}
        self.n_free = {}

    def fill(self, words):
        todo = sorted({w for w in words if w and w not in self.cache})
        for i in range(0, len(todo), self.batch):
            chunk = todo[i : i + self.batch]
            ids = [self.src.encode(w)[:30] for w in chunk]
            out = beam_search(self.model, ids, beam=self.beam)
            extra = beam_search(self.model, ids, beam=self.beam, trie=self.trie) if self.trie else [[]] * len(chunk)
            for w, hyps, more in zip(chunk, out, extra):
                cands = [(self.tgt.decode(h), lp) for h, lp in hyps]
                seen = {c for c, _ in cands}
                cands += [(self.tgt.decode(h), lp) for h, lp in more if self.tgt.decode(h) not in seen]
                self.cache[w] = cands
                self.n_free[w] = len(hyps)

    def __getitem__(self, word):
        if word not in self.cache:
            self.fill([word])
        cands, n = self.cache[word], self.n_free[word]
        if not self.rescue:
            return cands
        return cands[:n] + [(c, lp - self.rescue) for c, lp in cands[n:]]


def rank_word(cands, lm, w: Weights):
    """Re-rank one word's candidates with the unigram prior."""
    def score(c):
        native, lp = c
        lmp = lm.logp_word(native)
        if native not in lm.index:
            lmp -= w.oov
        return w.model * lp + w.lm * lmp
    return sorted(cands, key=score, reverse=True)


def viterbi(lattice, lm, w: Weights):
    """lattice: list (one per word) of [(bangla, model logp)]. Returns best path of strings."""
    if not lattice:
        return []
    # each state: (score, back pointer)
    prev_states = []
    for native, lp in lattice[0]:
        s = w.model * lp + w.lm * (lm.logp(native, None) - (w.oov if native not in lm.index else 0))
        prev_states.append((s, -1))
    back = [prev_states]
    for t in range(1, len(lattice)):
        states = []
        for native, lp in lattice[t]:
            oov = -w.oov if native not in lm.index else 0
            best, arg = float("-inf"), 0
            for j, (ps, _) in enumerate(back[-1]):
                s = ps + w.lm * (lm.logp(native, lattice[t - 1][j][0]) + oov)
                if s > best:
                    best, arg = s, j
            states.append((best + w.model * lp, arg))
        back.append(states)
    j = max(range(len(back[-1])), key=lambda k: back[-1][k][0])
    path = []
    for t in range(len(lattice) - 1, -1, -1):
        path.append(lattice[t][j][0])
        j = back[t][j][1]
    return path[::-1]


def transliterate_sentence(text, cands: Candidates, lm, w: Weights, use_context=True):
    """Full sentence: Banglish words converted, everything else kept."""
    tokens = TOKEN.findall(text)
    words = [clean_roman(t) for t in tokens if t[:1].isalpha()]
    cands.fill(words)
    lattice = [cands[x] for x in words]
    if use_context:
        # context does not cross sentence boundaries
        best, segment = [], []
        for t in tokens:
            if t[:1].isalpha():
                segment.append(lattice[len(best) + len(segment)])
            elif segment and (t in SENTENCE_END or "\n" in t):
                best += viterbi(segment, lm, w)
                segment = []
        best += viterbi(segment, lm, w)
    else:
        best = [c[0][0] if w.lm == 0 else rank_word(c, lm, w)[0][0] for c in lattice]
    out, k = [], 0
    for t in tokens:
        if t[:1].isalpha():
            out.append(best[k])
            k += 1
        else:
            out.append(PUNCT.get(t, t).translate(BN_DIGITS))
    return "".join(out)
