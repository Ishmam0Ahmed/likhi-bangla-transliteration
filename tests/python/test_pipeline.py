import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import rules  # noqa: E402
from beam import beam_search  # noqa: E402
from decode import Weights, rank_word, viterbi  # noqa: E402
from lm import BigramLM, load, save  # noqa: E402
from metrics import cer, edit_distance  # noqa: E402
from model import Transliterator  # noqa: E402
from normalize import bangla_words, normalize_bangla  # noqa: E402


def test_normalize_decomposes_nukta_letters():
    assert normalize_bangla("\u09df") == "\u09af\u09bc"  # য়
    assert normalize_bangla("অা") == "আ"
    assert normalize_bangla("ক\u200cখ") == "কখ"


def test_bangla_words_drops_punctuation_and_digits():
    assert bangla_words("আমি, তুমি। ১২৩ ok") == ["আমি", "তুমি"]


def test_rules_follow_phonetic_keyboard_conventions():
    assert rules.transliterate("amar") == "আমার"
    assert rules.transliterate("bangla") == "বাংলা"
    assert rules.transliterate("amra") == "আম্রা"  # the strict-spelling quirk a learned model avoids


def test_edit_distance_and_cer():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance(["a", "b"], ["a", "c", "b"]) == 1
    assert cer("আমি", {"আমি"}) == 0
    assert cer("আম", {"আমি", "xyz"}) == pytest.approx(1 / 3)


def toy_lm():
    words = ["ক", "খ"]
    uni = np.log(np.array([0.6, 0.4]))
    cont = np.log(np.array([0.5, 0.5]))
    backoff = np.log(np.array([0.5, 0.5, 0.5]))
    return BigramLM(words, uni, cont, backoff, {(0, 1): math.log(0.4)}, -12.0)


def test_lm_round_trip_through_binary_format(tmp_path):
    lm = toy_lm()
    path = tmp_path / "lm.bin"
    save(lm, path)
    back = load(path)
    assert back.words == lm.words
    for w, p in [("খ", "ক"), ("ক", None), ("গ", "ক"), ("ক", "গ")]:
        assert back.logp(w, p) == pytest.approx(lm.logp(w, p), abs=0.06)  # 8-bit quantisation


def test_lm_bigram_raises_probability_in_context():
    lm = toy_lm()
    assert lm.logp("খ", "ক") > lm.logp("খ", "খ")


def test_rank_word_and_viterbi():
    lm = toy_lm()
    w = Weights(model=1.0, lm=1.0, oov=0.0)
    assert rank_word([("খ", -0.1), ("ক", -0.2)], lm, w)[0][0] == "ক"
    lattice = [[("ক", -0.1)], [("ক", -0.2), ("খ", -0.4)]]
    assert viterbi(lattice, lm, w) == ["ক", "খ"]


def test_beam_search_returns_ranked_unique_hypotheses():
    torch.manual_seed(0)
    model = Transliterator(30, 20, d=32, heads=2, ff=64, enc_layers=1, dec_layers=1, dropout=0.0)
    out = beam_search(model, [[5, 6, 7], [8, 9]], beam=4, max_len=6)
    assert len(out) == 2
    for hyps in out:
        assert 1 <= len(hyps) <= 4
        assert len({tuple(h[0]) for h in hyps}) == len(hyps)
        assert all(math.isfinite(s) for _, s in hyps)


def test_cached_decoding_matches_full_decoding():
    torch.manual_seed(1)
    model = Transliterator(30, 20, d=32, heads=2, ff=64, enc_layers=2, dec_layers=2, dropout=0.0).eval()
    src = torch.tensor([[5, 6, 7, 0], [8, 9, 10, 11]])
    tgt = torch.tensor([[1, 4, 5, 6], [1, 7, 8, 9]])
    with torch.no_grad():
        mem, mask = model.encode(src)
        full = model.decode(tgt, mem, mask)
        cache = model.start_cache(mem)
        for t in range(tgt.shape[1]):
            step, cache = model.decode_step(tgt[:, t], t, cache, mask)
            assert torch.allclose(step, full[:, t], atol=1e-5)
