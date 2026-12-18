"""Export the trained model for the browser and write parity fixtures.

Matrices are stored as int8 with one float scale per row (symmetric
quantisation); biases and LayerNorm parameters stay float32. The exporter then
loads the quantised weights back into PyTorch, so the fixtures (and the
reported accuracy of the browser model) reflect exactly what the app runs.

    python training/export.py
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from beam import beam_search
from data import ROOT, load_lexicon, references
from decode import Candidates, Weights, load_model, transliterate_sentence, vocab_trie
from lm import load as load_lm
from model import MAX_LEN

APP_MODEL = ROOT / "app" / "model"


def quantize_rows(w: np.ndarray):
    scale = np.abs(w).max(axis=1) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.round(w / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def export(model, src, tgt, path: Path):
    tensors, blobs, offset = [], [], 0

    def add(arr: np.ndarray):
        nonlocal offset
        b = arr.tobytes()
        pad = (-len(b)) % 4
        blobs.append(b + b"\0" * pad)
        start = offset
        offset += len(b) + pad
        return start

    quantized = {}
    for name, p in model.state_dict().items():
        a = p.detach().numpy().astype(np.float32)
        if a.ndim == 2:
            q, s = quantize_rows(a)
            tensors.append({"name": name, "shape": list(a.shape), "dtype": "i8", "offset": add(q), "scales": add(s)})
            quantized[name] = torch.from_numpy(q.astype(np.float32) * s[:, None])
        else:
            tensors.append({"name": name, "shape": list(a.shape), "dtype": "f32", "offset": add(a)})
            quantized[name] = torch.from_numpy(a)
    header = {"format": "likhi-translit", "version": 1, "config": model.config, "max_len": MAX_LEN,
              "src_vocab": src.itos, "tgt_vocab": tgt.itos, "tensors": tensors}
    hb = json.dumps(header, ensure_ascii=False).encode("utf-8")
    hb += b" " * ((-len(hb)) % 4)
    with open(path, "wb") as f:
        f.write(b"LKTM")
        f.write(struct.pack("<I", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)
    return quantized


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-eval", action="store_true", help="skip the quantised accuracy check")
    args = ap.parse_args()

    model, src, tgt = load_model(ROOT / "models" / "translit.pt")
    APP_MODEL.mkdir(parents=True, exist_ok=True)
    out = APP_MODEL / "translit.bin"
    qstate = export(model, src, tgt, out)
    model.load_state_dict(qstate)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")

    eval_path = ROOT / "models" / "eval.json"
    ev = json.loads(eval_path.read_text()) if eval_path.exists() else {}
    weights = ev.get("sentence_weights", Weights().__dict__)
    lm_path = APP_MODEL / "lm.bin"
    config = {"beam": 8, "weights": weights, "bytes": out.stat().st_size + lm_path.stat().st_size}
    (APP_MODEL / "config.json").write_text(json.dumps(config, indent=1))
    if ev:
        results = {
            "sentence": [{"name": k, **v} for k, v in ev["sentence"].items()],
            "word": [{"name": k, **v} for k, v in ev["word"].items()],
        }
        (APP_MODEL / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))

    if not args.skip_eval:
        refs = references(load_lexicon("test"))
        romans = sorted(refs)
        correct = 0
        for i in range(0, len(romans), 256):
            chunk = romans[i : i + 256]
            for r, hyps in zip(chunk, beam_search(model, [src.encode(w) for w in chunk], beam=8)):
                correct += tgt.decode(hyps[0][0]) in refs[r]
        acc = correct / len(romans)
        print(f"quantised model test acc@1 (beam 8, no LM): {acc:.4f}")
        (ROOT / "models" / "quantized_eval.json").write_text(json.dumps({"test_acc@1_beam8_no_lm": round(acc, 4)}))

    # parity fixtures for the JavaScript engine
    words = ["ami", "tomake", "bhalobashi", "bangladesh", "shundor", "kemon", "acho", "dhonnobad",
             "prothom", "bishwobidyaloy", "amra", "jibon", "x", "kkkkkkkk"]
    fixtures = []
    for w, hyps in zip(words, beam_search(model, [src.encode(w) for w in words], beam=8)):
        fixtures.append({"input": w, "candidates": [[tgt.decode(ids), round(lp, 5)] for ids, lp in hyps]})
    with torch.no_grad():
        mem, _ = model.encode(torch.tensor([src.encode("ami")]))
        logits = model.decode(torch.tensor([[1]]), mem, torch.ones(1, 1, 1, 3, dtype=torch.bool))[0, -1]

    lm = load_lm(lm_path)
    trie = vocab_trie(lm.words, tgt)
    constrained = []
    for w_, hyps in zip(words, beam_search(model, [src.encode(w) for w in words], beam=8, trie=trie)):
        constrained.append({"input": w_, "candidates": [[tgt.decode(ids), round(lp, 5)] for ids, lp in hyps]})
    lm_pairs = [["আমি", None], ["তোমাকে", "আমি"], ["ভালোবাসি", "তোমাকে"], ["বাংলাদেশ", "আমার"],
                ["ঢাকা", None], ["অজানাশব্দ", "আমি"], ["আমি", "অজানাশব্দ"]]
    lm_fx = [[w, p, lm.logp(w, p), lm.logp_word(w)] for w, p in lm_pairs]

    cands = Candidates(model, src, tgt, beam=8, trie=trie, rescue=weights.get("rescue", 0.0))
    w = Weights(**weights)
    sentences = ["ami tomake onek bhalobashi.", "Ajke brishti hobe mone hoy", "amar sonar bangla, ami tomay bhalobashi!",
                 "Cricket-e tini prothom bowler", "dhaka 2024 shal"]
    sent_fx = [[s, transliterate_sentence(s, cands, lm, w)] for s in sentences]

    parity = {"beam": 8, "weights": weights, "words": fixtures, "encoder_ami_first_row": mem[0, 0, :8].tolist(),
              "first_step_logits_ami": logits[:8].tolist(), "constrained": constrained, "lm": lm_fx, "sentences": sent_fx}
    fx = ROOT / "tests" / "fixtures"
    fx.mkdir(parents=True, exist_ok=True)
    (fx / "parity.json").write_text(json.dumps(parity, ensure_ascii=False, indent=1))
    print("wrote tests/fixtures/parity.json")


if __name__ == "__main__":
    main()
