"""Train the word transliteration model on the Dakshina Bangla lexicon.

    python training/train.py --epochs 40 --out models/translit.pt
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from beam import pad_batch
from data import BOS, EOS, PAD, ROOT, build_vocabs, load_lexicon, references
from model import Transliterator


def make_examples(pairs, src_vocab, tgt_vocab, max_repeat=2):
    """One example per attested pair; pairs given by several annotators repeat (capped)."""
    ex = []
    for p in pairs:
        s = src_vocab.encode(p.roman)
        t = [BOS] + tgt_vocab.encode(p.native) + [EOS]
        ex.extend([(s, t)] * min(p.count, max_repeat))
    return ex


def batches(examples, batch_tokens, shuffle=True):
    """Length-bucketed batches with roughly `batch_tokens` target tokens each."""
    order = sorted(range(len(examples)), key=lambda i: (len(examples[i][1]), random.random()))
    out, cur, longest = [], [], 0
    for i in order:
        longest = max(longest, len(examples[i][1]))
        if cur and longest * (len(cur) + 1) > batch_tokens:
            out.append(cur)
            cur, longest = [], len(examples[i][1])
        cur.append(i)
    if cur:
        out.append(cur)
    if shuffle:
        random.shuffle(out)
    for idx in out:
        yield pad_batch([examples[i][0] for i in idx]), pad_batch([examples[i][1] for i in idx])


@torch.no_grad()
def greedy(model, words, src_vocab, tgt_vocab, max_len=30):
    model.eval()
    src = pad_batch([src_vocab.encode(w) for w in words])
    mem, mask = model.encode(src)
    ys = torch.full((len(words), 1), BOS, dtype=torch.long)
    for _ in range(max_len):
        nxt = model.decode(ys, mem, mask)[:, -1].argmax(-1, keepdim=True)
        ys = torch.cat([ys, nxt], 1)
        if (ys == EOS).any(1).all():
            break
    return [tgt_vocab.decode(row[1:]) for row in ys]


def dev_accuracy(model, refs, src_vocab, tgt_vocab):
    romans = sorted(refs)
    correct = 0
    for i in range(0, len(romans), 512):
        chunk = romans[i : i + 512]
        for r, pred in zip(chunk, greedy(model, chunk, src_vocab, tgt_vocab)):
            correct += pred in refs[r]
    return correct / len(romans)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-tokens", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--warmup", type=int, default=800)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "models" / "translit.pt"))
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    train = load_lexicon("train")
    dev_refs = references(load_lexicon("dev"))
    src_vocab, tgt_vocab = build_vocabs(train)
    examples = make_examples(train, src_vocab, tgt_vocab)
    model = Transliterator(len(src_vocab), len(tgt_vocab))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{len(examples)} examples, {n_params / 1e6:.2f}M parameters", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    steps_per_epoch = sum(1 for _ in batches(examples, args.batch_tokens))
    total = steps_per_epoch * args.epochs

    def lr_at(step):
        if step < args.warmup:
            return args.lr * step / args.warmup
        progress = (step - args.warmup) / max(1, total - args.warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * progress))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = []
    best, step = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum, tok_sum = time.time(), 0.0, 0
        for src, tgt in batches(examples, args.batch_tokens):
            step += 1
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            logits = model(src, tgt[:, :-1])
            gold = tgt[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), gold.reshape(-1),
                                   ignore_index=PAD, label_smoothing=args.smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            n = (gold != PAD).sum().item()
            loss_sum += loss.item() * n
            tok_sum += n
        acc = dev_accuracy(model, dev_refs, src_vocab, tgt_vocab)
        log.append({"epoch": epoch, "train_loss": round(loss_sum / tok_sum, 4), "dev_acc_greedy": round(acc, 4),
                    "seconds": round(time.time() - t0, 1)})
        print(json.dumps(log[-1]), flush=True)
        if acc > best:
            best = acc
            torch.save({"state": model.state_dict(), "config": model.config,
                        "src_vocab": src_vocab.itos, "tgt_vocab": tgt_vocab.itos, "epoch": epoch}, out)
    (out.parent / "train_log.json").write_text(json.dumps(log, indent=1))
    print(f"best dev accuracy (greedy) {best:.4f}")


if __name__ == "__main__":
    main()
