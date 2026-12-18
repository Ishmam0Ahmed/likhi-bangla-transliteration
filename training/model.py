"""Character-level Transformer encoder-decoder.

Written out layer by layer, without nn.Transformer, so that the browser
engine in app/js/model.js can mirror it operation for operation.
Pre-norm residual blocks, learned positions, GELU feed-forward.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_LEN = 32


class Attention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def heads(self, x, proj):
        b, t, d = x.shape
        return proj(x).view(b, t, self.h, d // self.h).transpose(1, 2)

    def forward(self, x, mem, mask):
        return self.attend(self.heads(x, self.q), self.heads(mem, self.k), self.heads(mem, self.v), mask)

    def attend(self, q, k, v, mask):
        b, _, tq, hd = q.shape
        d = hd * self.h
        att = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        att = att.masked_fill(~mask, float("-inf"))
        att = self.drop(att.softmax(-1))
        out = (att @ v).transpose(1, 2).reshape(b, tq, d)
        return self.o(out)


class FeedForward(nn.Module):
    def __init__(self, d, ff, dropout):
        super().__init__()
        self.fc1 = nn.Linear(d, ff)
        self.fc2 = nn.Linear(ff, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.att = Attention(d, heads, dropout)
        self.ln2 = nn.LayerNorm(d)
        self.ff = FeedForward(d, ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.drop(self.att(h, h, mask))
        return x + self.drop(self.ff(self.ln2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.self_att = Attention(d, heads, dropout)
        self.ln2 = nn.LayerNorm(d)
        self.cross_att = Attention(d, heads, dropout)
        self.ln3 = nn.LayerNorm(d)
        self.ff = FeedForward(d, ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, mem, self_mask, cross_mask):
        h = self.ln1(y)
        y = y + self.drop(self.self_att(h, h, self_mask))
        y = y + self.drop(self.cross_att(self.ln2(y), mem, cross_mask))
        return y + self.drop(self.ff(self.ln3(y)))


class Transliterator(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d=160, heads=4, ff=640, enc_layers=3, dec_layers=3, dropout=0.15):
        super().__init__()
        self.config = dict(src_vocab=src_vocab, tgt_vocab=tgt_vocab, d=d, heads=heads, ff=ff,
                           enc_layers=enc_layers, dec_layers=dec_layers, dropout=dropout)
        self.src_emb = nn.Embedding(src_vocab, d)
        self.tgt_emb = nn.Embedding(tgt_vocab, d)
        self.src_pos = nn.Embedding(MAX_LEN, d)
        self.tgt_pos = nn.Embedding(MAX_LEN, d)
        self.enc = nn.ModuleList([EncoderLayer(d, heads, ff, dropout) for _ in range(enc_layers)])
        self.dec = nn.ModuleList([DecoderLayer(d, heads, ff, dropout) for _ in range(dec_layers)])
        self.enc_ln = nn.LayerNorm(d)
        self.dec_ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, tgt_vocab)
        self.drop = nn.Dropout(dropout)
        self.scale = math.sqrt(d)

    def encode(self, src):
        """src: (b, s) token ids, 0 = padding. Returns memory and key mask."""
        pos = torch.arange(src.shape[1], device=src.device)
        x = self.drop(self.src_emb(src) * self.scale + self.src_pos(pos))
        key_mask = (src != 0)[:, None, None, :]
        for layer in self.enc:
            x = layer(x, key_mask)
        return self.enc_ln(x), key_mask

    def decode(self, tgt, mem, src_mask):
        """tgt: (b, t) ids starting with <s>. Returns logits (b, t, vocab)."""
        t = tgt.shape[1]
        pos = torch.arange(t, device=tgt.device)
        y = self.drop(self.tgt_emb(tgt) * self.scale + self.tgt_pos(pos))
        causal = torch.tril(torch.ones(t, t, dtype=torch.bool, device=tgt.device))[None, None]
        for layer in self.dec:
            y = layer(y, mem, causal, src_mask)
        return self.out(self.dec_ln(y))

    # --- incremental decoding (one token per step, cached keys and values) ---------

    def start_cache(self, mem):
        """Cross-attention keys/values per layer, and empty self-attention caches."""
        return [{"ck": l.cross_att.heads(mem, l.cross_att.k), "cv": l.cross_att.heads(mem, l.cross_att.v),
                 "k": None, "v": None} for l in self.dec]

    def reorder_cache(self, cache, index):
        return [{key: (val.index_select(0, index) if val is not None else None) for key, val in c.items()}
                for c in cache]

    def decode_step(self, tok, pos, cache, src_mask):
        """tok: (b,) ids at position `pos`. Returns logits (b, vocab) and the updated cache."""
        y = self.drop(self.tgt_emb(tok)[:, None] * self.scale + self.tgt_pos.weight[pos])
        new = []
        for layer, c in zip(self.dec, cache):
            h = layer.ln1(y)
            att = layer.self_att
            k_new, v_new = att.heads(h, att.k), att.heads(h, att.v)
            k = k_new if c["k"] is None else torch.cat([c["k"], k_new], 2)
            v = v_new if c["v"] is None else torch.cat([c["v"], v_new], 2)
            full = torch.ones(1, 1, 1, k.shape[2], dtype=torch.bool, device=y.device)
            y = y + layer.drop(att.attend(att.heads(h, att.q), k, v, full))
            ca = layer.cross_att
            y = y + layer.drop(ca.attend(ca.heads(layer.ln2(y), ca.q), c["ck"], c["cv"], src_mask))
            y = y + layer.drop(layer.ff(layer.ln3(y)))
            new.append({"ck": c["ck"], "cv": c["cv"], "k": k, "v": v})
        return self.out(self.dec_ln(y))[:, 0], new

    def forward(self, src, tgt_in):
        mem, mask = self.encode(src)
        return self.decode(tgt_in, mem, mask)
