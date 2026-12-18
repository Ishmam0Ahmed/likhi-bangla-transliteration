"""Evaluate every system on the held-out Dakshina test sets.

Word level: the 9,228-pair test lexicon (its 2,500 Bangla words never occur in
training). A prediction counts as correct if it matches any Bangla spelling
attested for that romanisation.
Sentence level: the 5,000 romanised test sentences, scored by word error rate
(WER) and character error rate (CER) on Bangla words, punctuation ignored.

Weights for the language model are tuned on the dev splits only.

    python training/evaluate.py
"""

import itertools
import json
import pickle
import random
import time
from collections import Counter

from data import ROOT, load_lexicon, load_sentences, references
from decode import TOKEN, Candidates, Weights, clean_roman, load_model, rank_word, transliterate_sentence, vocab_trie
from lm import load as load_lm
from metrics import cer, edit_distance
from normalize import bangla_words
import rules

OUT = ROOT / "models"


def word_metrics(preds: dict, refs: dict, topk: dict | None = None):
    n = len(refs)
    acc = sum(preds[r] in refs[r] for r in refs) / n
    c = sum(cer(preds[r], refs[r]) for r in refs) / n
    res = {"acc@1": round(acc, 4), "cer": round(c, 4)}
    if topk:
        res["acc@5"] = round(sum(any(x in refs[r] for x in topk[r][:5]) for r in refs) / n, 4)
    return res


def sentence_metrics(preds, natives):
    werr = wn = cerr = cn = 0
    for p, ref in zip(preds, natives):
        pw, rw = bangla_words(p), bangla_words(ref)
        werr += edit_distance(pw, rw)
        wn += len(rw)
        ps, rs = " ".join(pw), " ".join(rw)
        cerr += edit_distance(ps, rs)
        cn += len(rs)
    return {"wer": round(werr / wn, 4), "cer": round(cerr / cn, 4)}


def rules_sentence(text):
    out = []
    for t in TOKEN.findall(text):
        out.append(rules.transliterate(clean_roman(t)) if t[:1].isalpha() else t)
    return "".join(out)


def confusions(pairs):
    """Most common single-character substitutions among word errors."""
    counts = Counter()
    for pred, ref in pairs:
        if len(pred) == len(ref):
            diff = [(a, b) for a, b in zip(pred, ref) if a != b]
            if len(diff) == 1:
                counts[diff[0]] += 1
    return counts


def main():
    t0 = time.time()
    model, src, tgt = load_model(OUT / "translit.pt")
    lm = load_lm(ROOT / "app" / "model" / "lm.bin")
    train = load_lexicon("train")
    dev_refs = references(load_lexicon("dev"))
    test_refs = references(load_lexicon("test"))
    cands = Candidates(model, src, tgt, beam=8)
    vcands = Candidates(model, src, tgt, beam=8, trie=vocab_trie(lm.words, tgt))
    # beam search is the slow part: cache candidates on disk, keyed by the checkpoint
    cache_path = OUT / "candidates_cache.pkl"
    stamp = (OUT / "translit.pt").stat().st_mtime
    if cache_path.exists():
        saved = pickle.loads(cache_path.read_bytes())
        if saved["stamp"] == stamp:
            vcands.cache, vcands.n_free = saved["cache"], saved["n_free"]
    vcands.fill(list(dev_refs) + list(test_refs))
    cands.cache = {w: v[: vcands.n_free[w]] for w, v in vcands.cache.items()}  # free-beam part only
    cands.n_free = {w: len(v) for w, v in cands.cache.items()}
    print(f"beam search done in {time.time() - t0:.0f}s", flush=True)

    results = {"word": {}, "sentence": {}}

    # --- word level ------------------------------------------------------------
    lookup = {}
    by_roman = {}
    for p in train:
        by_roman.setdefault(p.roman, Counter())[p.native] += p.count
    for r, c in by_roman.items():
        lookup[r] = c.most_common(1)[0][0]

    results["word"]["rules (Avro-style)"] = word_metrics({r: rules.transliterate(r) for r in test_refs}, test_refs)
    results["word"]["training-lexicon lookup, rules fallback"] = word_metrics(
        {r: lookup.get(r, rules.transliterate(r)) for r in test_refs}, test_refs)
    results["word"]["transformer, beam 8"] = word_metrics(
        {r: cands[r][0][0] for r in test_refs}, test_refs, {r: [c for c, _ in cands[r]] for r in test_refs})

    # tune unigram re-ranking on dev, separately for each candidate set
    def tuned(cs, rescues):
        best, best_acc = None, -1.0
        for m, o, r in itertools.product([0.5, 0.75, 1, 1.5, 2, 3], [0, 1, 2, 3, 4, 6, 8], rescues):
            w = Weights(model=m, lm=1.0, oov=o, rescue=r)
            cs.rescue = r
            acc = sum(rank_word(cs[x], lm, w)[0][0] in dev_refs[x] for x in dev_refs)
            if acc > best_acc:
                best, best_acc = w, acc
        cs.rescue = best.rescue
        return best
    w_free = tuned(cands, [0])
    ranked = {r: [c for c, _ in rank_word(cands[r], lm, w_free)] for r in test_refs}
    results["word"]["transformer + unigram LM"] = word_metrics({r: ranked[r][0] for r in test_refs}, test_refs, ranked)
    best_word = tuned(vcands, [0, 1, 2, 3, 4, 6, 8, 12])
    ranked = {r: [c for c, _ in rank_word(vcands[r], lm, best_word)] for r in test_refs}
    results["word"]["+ vocabulary-constrained candidates"] = word_metrics(
        {r: ranked[r][0] for r in test_refs}, test_refs, ranked)
    results["word_weights"] = best_word.__dict__
    print(json.dumps(results["word"], ensure_ascii=False, indent=1), flush=True)

    # --- sentence level ----------------------------------------------------------
    dev_roman, dev_native = load_sentences("dev")
    test_roman, test_native = load_sentences("test")
    rng = random.Random(0)
    tune_idx = rng.sample(range(len(dev_roman)), 1000)
    vcands.fill([clean_roman(t) for s in dev_roman + test_roman for t in TOKEN.findall(s) if t[:1].isalpha()])
    cache_path.write_bytes(pickle.dumps({"stamp": stamp, "cache": vcands.cache, "n_free": vcands.n_free}))
    cands.cache = {w: v[: vcands.n_free[w]] for w, v in vcands.cache.items()}
    cands.n_free = {w: len(v) for w, v in cands.cache.items()}
    print(f"sentence candidates ready at {time.time() - t0:.0f}s", flush=True)

    def dev_wer(w):
        vcands.rescue = w.rescue
        preds = [transliterate_sentence(dev_roman[i], vcands, lm, w) for i in tune_idx]
        return sentence_metrics(preds, [dev_native[i] for i in tune_idx])["wer"]
    sgrid = [Weights(model=m, lm=1.0, oov=o, rescue=r)
             for m, o, r in itertools.product([0.5, 0.75, 1, 1.5], [0, 1, 2, 3, 4, 6], [0, 2, 4, 8])]
    best_sent = min(sgrid, key=dev_wer)
    results["sentence_weights"] = best_sent.__dict__

    results["sentence"]["rules (Avro-style)"] = sentence_metrics([rules_sentence(s) for s in test_roman], test_native)
    no_lm = Weights(model=1.0, lm=0.0, oov=0.0)
    results["sentence"]["transformer, no LM"] = sentence_metrics(
        [transliterate_sentence(s, cands, lm, no_lm, use_context=False) for s in test_roman], test_native)
    vcands.rescue = best_word.rescue
    uni = [transliterate_sentence(s, vcands, lm, best_word, use_context=False) for s in test_roman]
    vcands.rescue = best_sent.rescue
    results["sentence"]["transformer + unigram LM"] = sentence_metrics(uni, test_native)
    # ablation: the same Viterbi decoder with free-beam candidates only, tuned the same way
    def dev_wer_free(w):
        preds = [transliterate_sentence(dev_roman[i], cands, lm, w) for i in tune_idx]
        return sentence_metrics(preds, [dev_native[i] for i in tune_idx])["wer"]
    free_sent = min([Weights(model=m, lm=1.0, oov=o) for m, o in itertools.product([0.5, 0.75, 1, 1.5], [0, 1, 2, 3, 4, 6])],
                    key=dev_wer_free)
    results["sentence"]["transformer + bigram LM, free beam only"] = sentence_metrics(
        [transliterate_sentence(s, cands, lm, free_sent) for s in test_roman], test_native)
    final = [transliterate_sentence(s, vcands, lm, best_sent) for s in test_roman]
    results["sentence"]["transformer + bigram LM + vocabulary candidates"] = sentence_metrics(final, test_native)

    # what context changed: word positions where the bigram decoder differs from unigram ranking
    fixed = broken = 0
    fixed_examples = []
    for i, (u, f, ref) in enumerate(zip(uni, final, test_native)):
        uw, fw, rw = bangla_words(u), bangla_words(f), bangla_words(ref)
        if not (len(uw) == len(fw) == len(rw)):
            continue
        for a, b, r in zip(uw, fw, rw):
            if a != b:
                fixed += (b == r and a != r)
                broken += (a == r and b != r)
        if any(a != r and b == r for a, b, r in zip(uw, fw, rw)) and len(fixed_examples) < 8 and len(rw) <= 12:
            fixed_examples.append([test_roman[i], u, f, ref])
    results["context_effect"] = {"words_fixed": fixed, "words_broken": broken, "examples": fixed_examples}
    print(json.dumps(results["sentence"], indent=1), flush=True)

    # --- error analysis on the word test set ---------------------------------------
    errors = [(ranked[r][0], sorted(test_refs[r])[0]) for r in test_refs if ranked[r][0] not in test_refs[r]]
    conf = confusions(errors)
    results["top_confusions"] = [[a, b, n] for (a, b), n in conf.most_common(15)]
    results["word_error_examples"] = [
        [r, ranked[r][0], sorted(test_refs[r])[0]] for r in sorted(test_refs) if ranked[r][0] not in test_refs[r]][:40]
    results["sentence_examples"] = [[test_roman[i], final[i], test_native[i]] for i in range(12)]
    results["seconds"] = round(time.time() - t0)
    (OUT / "eval.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print("done", results["seconds"], "s")


if __name__ == "__main__":
    main()
