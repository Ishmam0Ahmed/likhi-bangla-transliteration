// Likhi, by Ishmam Ahmed (https://github.com/Ishmam0Ahmed)
//
// Dependency-free inference for the character-level Transformer in
// training/model.py. Weights arrive as int8 rows with one float scale per row
// and are expanded to Float32Array once at load time. The decoder keeps a
// key/value cache per hypothesis, so each beam step only does new work.

const PAD = 0, BOS = 1, EOS = 2, UNK = 3;
const LN_EPS = 1e-5;

export function parseModel(buffer) {
  const view = new DataView(buffer);
  const magic = String.fromCharCode(...new Uint8Array(buffer, 0, 4));
  if (magic !== "LKTM") throw new Error("Not a Likhi model file.");
  const headerLen = view.getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, headerLen)));
  const base = 8 + headerLen;
  const weights = {};
  for (const t of header.tensors) {
    const size = t.shape.reduce((a, b) => a * b, 1);
    if (t.dtype === "f32") {
      weights[t.name] = new Float32Array(buffer.slice(base + t.offset, base + t.offset + size * 4));
    } else {
      const q = new Int8Array(buffer, base + t.offset, size);
      const scales = new Float32Array(buffer.slice(base + t.scales, base + t.scales + t.shape[0] * 4));
      const cols = t.shape[1];
      const w = new Float32Array(size);
      for (let r = 0; r < t.shape[0]; r++) {
        const s = scales[r];
        for (let c = 0; c < cols; c++) w[r * cols + c] = q[r * cols + c] * s;
      }
      weights[t.name] = w;
    }
  }
  return new Model(header, weights);
}

// y = W x + b for a weight stored row-major as (out, in)
function linear(W, b, x, out, inDim) {
  const y = new Float32Array(out);
  for (let o = 0; o < out; o++) {
    let s = b ? b[o] : 0;
    const row = o * inDim;
    for (let i = 0; i < inDim; i++) s += W[row + i] * x[i];
    y[o] = s;
  }
  return y;
}

function layerNorm(x, g, b) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let v = 0;
  for (let i = 0; i < n; i++) v += (x[i] - mean) ** 2;
  const inv = 1 / Math.sqrt(v / n + LN_EPS);
  const y = new Float32Array(n);
  for (let i = 0; i < n; i++) y[i] = (x[i] - mean) * inv * g[i] + b[i];
  return y;
}

// erf with |error| < 1.5e-7 (Abramowitz and Stegun 7.1.26), for exact GELU
function erf(x) {
  const s = Math.sign(x);
  x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}

const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));

function addInPlace(a, b) {
  for (let i = 0; i < a.length; i++) a[i] += b[i];
}

export function logSoftmax(z) {
  let m = -Infinity;
  for (const v of z) if (v > m) m = v;
  let s = 0;
  for (const v of z) s += Math.exp(v - m);
  const lse = m + Math.log(s);
  const out = new Float64Array(z.length);
  for (let i = 0; i < z.length; i++) out[i] = z[i] - lse;
  return out;
}

/**
 * Prefix tree over Bangla words in target-token ids, stored as typed arrays.
 * Children of node n are childTok/childNode[offset[n] .. offset[n + 1]).
 */
export class Trie {
  constructor(sequences) {
    const kids = [new Map()];
    const term = [0];
    for (const seq of sequences) {
      let node = 0;
      for (const t of seq) {
        let next = kids[node].get(t);
        if (next === undefined) {
          next = kids.length;
          kids[node].set(t, next);
          kids.push(new Map());
          term.push(0);
        }
        node = next;
      }
      term[node] = 1;
    }
    const n = kids.length;
    this.offset = new Uint32Array(n + 1);
    let edges = 0;
    for (let i = 0; i < n; i++) {
      this.offset[i] = edges;
      edges += kids[i].size;
    }
    this.offset[n] = edges;
    this.childTok = new Uint16Array(edges);
    this.childNode = new Uint32Array(edges);
    for (let i = 0; i < n; i++) {
      let e = this.offset[i];
      for (const [t, c] of kids[i]) {
        this.childTok[e] = t;
        this.childNode[e++] = c;
      }
    }
    this.terminal = Uint8Array.from(term);
  }

  child(node, tok) {
    for (let e = this.offset[node]; e < this.offset[node + 1]; e++) if (this.childTok[e] === tok) return this.childNode[e];
    return -1;
  }
}

class Model {
  constructor(header, w) {
    this.cfg = header.config;
    this.maxLen = header.max_len;
    this.srcVocab = header.src_vocab;
    this.tgtVocab = header.tgt_vocab;
    this.srcIndex = new Map(this.srcVocab.map((s, i) => [s, i]));
    this.w = w;
    this.d = this.cfg.d;
    this.h = this.cfg.heads;
    this.hd = this.d / this.h;
    this.scale = Math.sqrt(this.d);
  }

  lin(name, x, outDim) {
    return linear(this.w[`${name}.weight`], this.w[`${name}.bias`], x, outDim, x.length);
  }

  ln(name, x) {
    return layerNorm(x, this.w[`${name}.weight`], this.w[`${name}.bias`]);
  }

  embed(table, posTable, id, pos) {
    const d = this.d, e = new Float32Array(d);
    for (let i = 0; i < d; i++) e[i] = table[id * d + i] * this.scale + posTable[pos * d + i];
    return e;
  }

  // attention of one query vector over lists of key and value vectors
  attend(q, keys, values) {
    const { h, hd, d } = this;
    const out = new Float32Array(d);
    const inv = 1 / Math.sqrt(hd);
    const sc = new Float64Array(keys.length);
    for (let head = 0; head < h; head++) {
      const o = head * hd;
      let m = -Infinity;
      for (let j = 0; j < keys.length; j++) {
        let s = 0;
        const k = keys[j];
        for (let i = 0; i < hd; i++) s += q[o + i] * k[o + i];
        sc[j] = s * inv;
        if (sc[j] > m) m = sc[j];
      }
      let z = 0;
      for (let j = 0; j < keys.length; j++) z += (sc[j] = Math.exp(sc[j] - m));
      for (let j = 0; j < keys.length; j++) {
        const p = sc[j] / z, v = values[j];
        for (let i = 0; i < hd; i++) out[o + i] += p * v[o + i];
      }
    }
    return out;
  }

  encodeIds(ids) {
    const d = this.d;
    let xs = ids.map((id, p) => this.embed(this.w["src_emb.weight"], this.w["src_pos.weight"], id, p));
    for (let l = 0; l < this.cfg.enc_layers; l++) {
      const P = `enc.${l}`;
      const hs = xs.map((x) => this.ln(`${P}.ln1`, x));
      const qs = hs.map((x) => this.lin(`${P}.att.q`, x, d));
      const ks = hs.map((x) => this.lin(`${P}.att.k`, x, d));
      const vs = hs.map((x) => this.lin(`${P}.att.v`, x, d));
      xs = xs.map((x, i) => {
        const y = Float32Array.from(x);
        addInPlace(y, this.lin(`${P}.att.o`, this.attend(qs[i], ks, vs), d));
        const f = this.lin(`${P}.ff.fc1`, this.ln(`${P}.ln2`, y), this.cfg.ff).map(gelu);
        addInPlace(y, this.lin(`${P}.ff.fc2`, f, d));
        return y;
      });
    }
    const mem = xs.map((x) => this.ln("enc_ln", x));
    // cross-attention keys and values depend only on the encoder output
    const cross = [];
    for (let l = 0; l < this.cfg.dec_layers; l++) {
      cross.push({
        k: mem.map((x) => this.lin(`dec.${l}.cross_att.k`, x, d)),
        v: mem.map((x) => this.lin(`dec.${l}.cross_att.v`, x, d)),
      });
    }
    return { mem, cross };
  }

  // one decoder step for one hypothesis; cache = per layer {k: [], v: []} (copied, not mutated)
  step(token, pos, enc, cache) {
    const d = this.d;
    let y = this.embed(this.w["tgt_emb.weight"], this.w["tgt_pos.weight"], token, pos);
    const next = [];
    for (let l = 0; l < this.cfg.dec_layers; l++) {
      const P = `dec.${l}`;
      const h = this.ln(`${P}.ln1`, y);
      const keys = cache[l].k.concat([this.lin(`${P}.self_att.k`, h, d)]);
      const values = cache[l].v.concat([this.lin(`${P}.self_att.v`, h, d)]);
      next.push({ k: keys, v: values });
      addInPlace(y, this.lin(`${P}.self_att.o`, this.attend(this.lin(`${P}.self_att.q`, h, d), keys, values), d));
      const q = this.lin(`${P}.cross_att.q`, this.ln(`${P}.ln2`, y), d);
      addInPlace(y, this.lin(`${P}.cross_att.o`, this.attend(q, enc.cross[l].k, enc.cross[l].v), d));
      const f = this.lin(`${P}.ff.fc1`, this.ln(`${P}.ln3`, y), this.cfg.ff).map(gelu);
      addInPlace(y, this.lin(`${P}.ff.fc2`, f, d));
    }
    const logits = this.lin("out", this.ln("dec_ln", y), this.tgtVocab.length);
    return { logits, cache: next };
  }

  encodeWord(word) {
    return [...word].slice(0, this.maxLen - 2).map((c) => this.srcIndex.get(c) ?? UNK);
  }

  /** Trie over a word list (for example the language model vocabulary). */
  buildTrie(words) {
    const index = new Map(this.tgtVocab.map((s, i) => [s, i]));
    const seqs = [];
    for (const w of words) {
      const ids = [...w].map((c) => index.get(c) ?? UNK);
      if (!ids.includes(UNK) && ids.length < this.maxLen - 2) seqs.push(ids);
    }
    return new Trie(seqs);
  }

  decodeIds(ids) {
    let s = "";
    for (const i of ids) {
      if (i === EOS) break;
      if (i > UNK) s += this.tgtVocab[i];
    }
    return s;
  }

  /**
   * Beam search for one word, matching training/beam.py.
   * With a trie, every hypothesis must stay a prefix of a word in it.
   * Returns [{text, logp}] best first (length-normalised ranking).
   */
  beamSearch(word, beam = 8, alpha = 0.6, trie = null) {
    const ids = this.encodeWord(word);
    if (!ids.length) return [];
    const enc = this.encodeIds(ids);
    const emptyCache = Array.from({ length: this.cfg.dec_layers }, () => ({ k: [], v: [] }));
    let hyps = [{ seq: [BOS], score: 0, cache: emptyCache, alive: true, node: 0 }];
    for (let b = 1; b < beam; b++) hyps.push({ seq: [BOS], score: -Infinity, cache: emptyCache, alive: true, node: 0 });
    const finished = [];
    const V = this.tgtVocab.length;

    for (let t = 0; t < this.maxLen - 1; t++) {
      const cand = [];
      const steps = hyps.map((hyp) => {
        if (!hyp.alive || hyp.score === -Infinity) return null;
        const r = this.step(hyp.seq[hyp.seq.length - 1], hyp.seq.length - 1, enc, hyp.cache);
        return { logp: logSoftmax(r.logits), cache: r.cache };
      });
      hyps.forEach((hyp, bi) => {
        if (!steps[bi]) return;
        const lp = steps[bi].logp;
        if (!trie) {
          for (let v = 0; v < V; v++) cand.push([hyp.score + lp[v], bi, v]);
          return;
        }
        if (hyp.node < 0) return;
        for (let e = trie.offset[hyp.node]; e < trie.offset[hyp.node + 1]; e++) {
          const v = trie.childTok[e];
          cand.push([hyp.score + lp[v], bi, v]);
        }
        if (trie.terminal[hyp.node]) cand.push([hyp.score + lp[EOS], bi, EOS]);
      });
      cand.sort((a, b) => b[0] - a[0]);
      const top = cand.slice(0, beam);
      while (top.length < beam) top.push([-Infinity, 0, PAD]);
      hyps = top.map(([score, bi, v]) => {
        const parent = hyps[bi];
        const seq = parent.seq.concat([v]);
        if (v === EOS && Number.isFinite(score)) {
          finished.push({ ids: seq.slice(1, -1), logp: score });
          return { seq, score: -Infinity, cache: null, alive: false };
        }
        const node = trie && parent.node >= 0 ? trie.child(parent.node, v) : -1;
        return { seq, score, cache: steps[bi] ? steps[bi].cache : parent.cache, alive: Number.isFinite(score), node };
      });
      const bestLive = Math.max(...hyps.map((h) => h.score));
      if (finished.length >= beam) {
        const worstKept = finished.map((f) => f.logp).sort((a, b) => b - a)[beam - 1];
        if (worstKept > bestLive) break;
      }
    }
    if (!finished.length) finished.push({ ids: hyps[0].seq.slice(1), logp: hyps[0].score });
    const lp = (n) => ((5 + n + 1) / 6) ** alpha;
    finished.sort((a, b) => b.logp / lp(b.ids.length) - a.logp / lp(a.ids.length));
    const seen = new Set(), out = [];
    for (const f of finished) {
      const text = this.decodeIds(f.ids);
      if (seen.has(text)) continue;
      seen.add(text);
      out.push({ text, logp: f.logp });
      if (out.length === beam) break;
    }
    return out;
  }
}
