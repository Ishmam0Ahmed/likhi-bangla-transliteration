"""Batched beam search over many words at once."""

import torch

from data import BOS, EOS, PAD
from model import MAX_LEN


def pad_batch(seqs: list[list[int]]) -> torch.Tensor:
    n = max(len(s) for s in seqs)
    out = torch.full((len(seqs), n), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s)
    return out


class Trie:
    """Prefix tree over target-token sequences, for vocabulary-constrained decoding.

    Node 0 is the root. children[node] maps token -> node; terminal marks whole words.
    """

    def __init__(self, sequences):
        self.children = [{}]
        self.terminal = [False]
        for seq in sequences:
            node = 0
            for tok in seq:
                nxt = self.children[node].get(tok)
                if nxt is None:
                    nxt = len(self.children)
                    self.children[node][tok] = nxt
                    self.children.append({})
                    self.terminal.append(False)
                node = nxt
            self.terminal[node] = True

    def allowed(self, node):
        toks = list(self.children[node])
        if self.terminal[node]:
            toks.append(EOS)
        return toks


@torch.no_grad()
def beam_search(model, src_ids: list[list[int]], beam=5, max_len=MAX_LEN - 1, length_alpha=0.6, trie=None):
    """Returns, for each source, a list of (token ids, log prob) sorted best first.

    Scores are length-normalised with the GNMT penalty ((5 + len) / 6) ** alpha
    when ranking finished hypotheses; the raw log probability is returned.
    With a `trie`, every hypothesis must stay a prefix of a vocabulary word.
    """
    model.eval()
    src = pad_batch(src_ids)
    b = src.shape[0]
    mem, mask = model.encode(src)
    mem = mem.repeat_interleave(beam, 0)
    mask = mask.repeat_interleave(beam, 0)

    cache = model.start_cache(mem)
    seqs = torch.full((b * beam, 1), BOS, dtype=torch.long)
    scores = torch.full((b, beam), float("-inf"))
    scores[:, 0] = 0.0
    scores = scores.view(-1)
    alive = torch.ones(b * beam, dtype=torch.bool)
    finished = [[] for _ in range(b)]
    nodes = [0] * (b * beam)

    for step in range(max_len):
        logits, cache = model.decode_step(seqs[:, -1], step, cache, mask)
        logp = logits.log_softmax(-1)
        v = logp.shape[-1]
        logp[~alive] = float("-inf")
        if trie is not None:
            allowed = torch.full_like(logp, float("-inf"))
            for flat, node in enumerate(nodes):
                if node >= 0:
                    allowed[flat, trie.allowed(node)] = 0.0
            logp = logp + allowed
        cand = (scores[:, None] + logp).view(b, beam * v)
        top, idx = cand.topk(beam, dim=-1)
        src_beam = idx // v
        tok = idx % v
        base = (torch.arange(b) * beam)[:, None]
        sel = (base + src_beam).view(-1)
        seqs = torch.cat([seqs[sel], tok.view(-1, 1)], dim=1)
        cache = model.reorder_cache(cache, sel)
        if trie is not None:
            new_nodes = []
            for flat, (parent, t) in enumerate(zip(sel.tolist(), tok.view(-1).tolist())):
                node = nodes[parent]
                new_nodes.append(trie.children[node].get(t, -1) if node >= 0 else -1)
            nodes = new_nodes
        scores = top.view(-1)
        alive = torch.ones_like(alive)
        ended = tok.view(-1) == EOS
        for flat in ended.nonzero().flatten().tolist():
            i = flat // beam
            if torch.isfinite(scores[flat]):
                finished[i].append((seqs[flat, 1:-1].tolist(), scores[flat].item()))
            scores[flat] = float("-inf")
            alive[flat] = False
        # stop once every word has `beam` finished hypotheses better than any live one
        best_live = scores.view(b, beam).max(-1).values
        done = all(
            len(finished[i]) >= beam and min(s for _, s in sorted(finished[i], key=lambda h: -h[1])[:beam]) > best_live[i]
            for i in range(b)
        )
        if done:
            break

    results = []
    for i in range(b):
        hyps = finished[i] or [(seqs[i * beam, 1:].tolist(), scores[i * beam].item())]
        hyps.sort(key=lambda h: -h[1] / (((5 + len(h[0]) + 1) / 6) ** length_alpha))
        seen, uniq = set(), []
        for ids, s in hyps:
            key = tuple(ids)
            if key not in seen:
                seen.add(key)
                uniq.append((ids, s))
        results.append(uniq[:beam])
    return results
