"""Bangla word bigram language model with interpolated Kneser-Ney smoothing.

Counts come from the Dakshina Bangla Wikipedia training text (about 10.8M words).
The model is pruned to a fixed vocabulary and a budget of bigrams so it fits in
a few megabytes for the browser, and written in the compact binary format that
app/js/lm.js reads.

    python training/lm.py --vocab 60000 --bigrams 600000
"""

import argparse
from array import array
import gzip
import json
import math
import struct
from collections import Counter
from pathlib import Path

import numpy as np

from data import RAW, ROOT
from normalize import bangla_words

WIKI = RAW / "native_script_wikipedia" / "bn.wiki-filt.train.text.shuf.txt.gz"
DISCOUNT = 0.75
BOS = "<s>"


def read_sentences(path=WIKI, limit=None):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            words = bangla_words(line)
            if words:
                yield words


class BigramLM:
    """Interpolated Kneser-Ney bigram model over a closed vocabulary plus <unk>."""

    def __init__(self, words, unigram_logp, cont_logp, backoff_logw, bigrams, unk_logp):
        self.words = words
        self.index = {w: i for i, w in enumerate(words)}
        self.unigram_logp = unigram_logp  # log P(w), used for isolated words
        self.cont_logp = cont_logp  # log P_continuation(w)
        self.backoff_logw = backoff_logw  # log lambda(prev); index len(words) is <s>
        self.bigrams = bigrams  # dict (prev, w) -> log of discounted bigram mass
        self.unk_logp = unk_logp

    def logp_word(self, w):
        i = self.index.get(w)
        return self.unk_logp if i is None else float(self.unigram_logp[i])

    def logp(self, w, prev):
        """log P(w | prev); prev may be None (sentence start)."""
        i = self.index.get(w)
        if i is None:
            return self.unk_logp
        p = self.index.get(prev, len(self.words)) if prev is not None else len(self.words)
        if prev is not None and prev not in self.index:
            return float(self.unigram_logp[i])
        lo = math.exp(self.backoff_logw[p] + self.cont_logp[i])
        hi = self.bigrams.get((p, i))
        return math.log(lo + (math.exp(hi) if hi is not None else 0.0))


def build(vocab_size, bigram_budget, limit=None):
    unigrams = Counter()
    for words in read_sentences(limit=limit):
        unigrams.update(words)
    total = sum(unigrams.values())
    words = [w for w, _ in unigrams.most_common(vocab_size)]
    index = {w: i for i, w in enumerate(words)}
    V = len(words)
    unk, start = V, V  # <unk> id for tokens, <s> id for history
    covered = sum(unigrams[w] for w in words) / total
    print(f"{total} tokens, {len(unigrams)} types, top {V} cover {covered:.4f}", flush=True)

    # bigram counts over ids, <s> as history; histories of out-of-vocabulary words are skipped
    keys = array("q")
    for sent in read_sentences(limit=limit):  # second pass, so sentences are never all in memory
        prev = start
        for w in sent:
            i = index.get(w, -1)
            if prev != -1 and i != -1:
                keys.append(prev * (V + 1) + i)
            prev = i
    keys = np.frombuffer(keys, dtype=np.int64)
    uniq, counts = np.unique(keys, return_counts=True)
    prev_ids, cur_ids = uniq // (V + 1), uniq % (V + 1)
    print(f"{len(uniq)} distinct bigrams", flush=True)

    # Kneser-Ney statistics from the full bigram table
    hist_count = np.bincount(prev_ids, weights=counts, minlength=V + 1)
    hist_types = np.bincount(prev_ids, minlength=V + 1)
    cont = np.bincount(cur_ids, minlength=V + 1)[:V].astype(np.float64) + 0.5
    cont_logp = np.log(cont / cont.sum())
    backoff = DISCOUNT * hist_types / np.maximum(hist_count, 1)
    backoff[hist_count == 0] = 1.0
    backoff_logw = np.log(backoff)

    # keep the bigrams that carry the most probability mass
    mass = np.maximum(counts - DISCOUNT, 0) / np.maximum(hist_count[prev_ids], 1)
    keep = np.argsort(-counts * np.log1p(mass * 1000))[:bigram_budget]
    keep = keep[counts[keep] >= 2]
    bigrams = {(int(prev_ids[k]), int(cur_ids[k])): math.log(mass[k]) for k in keep if mass[k] > 0}

    uni = np.array([unigrams[w] for w in words], dtype=np.float64)
    unigram_logp = np.log(uni / total)
    unk_logp = math.log((total - uni.sum()) / total / max(1, len(unigrams) - V))
    print(f"kept {len(bigrams)} bigrams, unk logp {unk_logp:.2f}", flush=True)
    return BigramLM(words, unigram_logp, cont_logp, backoff_logw, bigrams, unk_logp)


# --- binary format -----------------------------------------------------------------
# header: magic "LKLM", version u32, V u32, n_bigrams u32, unk_logp f32, q_min f32, q_step f32
# words: V utf-8 strings joined by "\n" (u32 byte length first)
# unigram_logp, cont_logp: V x u8 quantised
# backoff_logw: (V + 1) x u8 quantised
# bigram offsets: (V + 2) x u32, bigrams sorted by history id
# bigram word ids: n x u16, bigram log mass: n x u8 quantised
Q_MIN, Q_MAX = -25.0, 0.0
Q_STEP = (Q_MAX - Q_MIN) / 255


def quant(x):
    return np.clip(np.round((np.asarray(x) - Q_MIN) / Q_STEP), 0, 255).astype(np.uint8)


def dequant(q):
    return Q_MIN + np.asarray(q, dtype=np.float64) * Q_STEP


def save(lm: BigramLM, path: Path):
    V = len(lm.words)
    assert V < 65536
    items = sorted(lm.bigrams.items())
    offsets = np.zeros(V + 2, dtype=np.uint32)
    for (p, _), _ in items:
        offsets[p + 1] += 1
    offsets = np.cumsum(offsets).astype(np.uint32)
    word_blob = "\n".join(lm.words).encode("utf-8")
    with open(path, "wb") as f:
        f.write(b"LKLM")
        f.write(struct.pack("<IIIfff", 1, V, len(items), lm.unk_logp, Q_MIN, Q_STEP))
        f.write(struct.pack("<I", len(word_blob)))
        f.write(word_blob)
        f.write(quant(lm.unigram_logp).tobytes())
        f.write(quant(lm.cont_logp).tobytes())
        f.write(quant(lm.backoff_logw).tobytes())
        f.write(offsets.tobytes())
        f.write(np.array([w for (_, w), _ in items], dtype=np.uint16).tobytes())
        f.write(quant([v for _, v in items]).tobytes())


def load(path: Path) -> BigramLM:
    """Read the binary file back, with the same quantisation the browser sees."""
    data = Path(path).read_bytes()
    assert data[:4] == b"LKLM"
    _, V, n, unk_logp, q_min, q_step = struct.unpack_from("<IIIfff", data, 4)
    pos = 28
    (blen,) = struct.unpack_from("<I", data, pos)
    pos += 4
    words = data[pos : pos + blen].decode("utf-8").split("\n")
    pos += blen

    def take(count, dtype):
        nonlocal pos
        arr = np.frombuffer(data, dtype=dtype, count=count, offset=pos)
        pos += arr.nbytes
        return arr

    deq = lambda q: q_min + q.astype(np.float64) * q_step
    unigram_logp = deq(take(V, np.uint8))
    cont_logp = deq(take(V, np.uint8))
    backoff_logw = deq(take(V + 1, np.uint8))
    offsets = take(V + 2, np.uint32)
    ids = take(n, np.uint16)
    logm = deq(take(n, np.uint8))
    bigrams = {}
    for p in range(V + 1):
        for k in range(offsets[p], offsets[p + 1]):
            bigrams[(p, int(ids[k]))] = float(logm[k])
    return BigramLM(words, unigram_logp, cont_logp, backoff_logw, bigrams, unk_logp)


def perplexity(lm, sentences):
    lp, n = 0.0, 0
    for sent in sentences:
        prev = None
        for w in sent:
            lp += lm.logp(w, prev)
            prev = w
            n += 1
    return math.exp(-lp / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=60000)
    ap.add_argument("--bigrams", type=int, default=600000)
    ap.add_argument("--limit", type=int, default=None, help="read only the first N lines (for quick tests)")
    ap.add_argument("--out", default=str(ROOT / "app" / "model" / "lm.bin"))
    args = ap.parse_args()
    lm = build(args.vocab, args.bigrams, args.limit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(lm, out)
    valid = list(read_sentences(RAW / "native_script_wikipedia" / "bn.wiki-filt.valid.text.shuf.txt.gz"))
    q = load(out)
    stats = {"vocab": len(lm.words), "bigrams": len(lm.bigrams), "bytes": out.stat().st_size,
             "valid_perplexity": round(perplexity(q, valid), 1)}
    print(json.dumps(stats))
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "models" / "lm_stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
