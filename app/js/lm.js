// Likhi, by Ishmam Ahmed (https://github.com/Ishmam0Ahmed)
//
// Reader for the bigram language model written by training/lm.py.
// Interpolated Kneser-Ney: P(w | p) = discounted bigram mass + lambda(p) * P_cont(w).

export function parseLM(buffer) {
  const view = new DataView(buffer);
  const magic = String.fromCharCode(...new Uint8Array(buffer, 0, 4));
  if (magic !== "LKLM") throw new Error("Not a Likhi language model file.");
  const V = view.getUint32(8, true);
  const n = view.getUint32(12, true);
  const unkLogp = view.getFloat32(16, true);
  const qMin = view.getFloat32(20, true);
  const qStep = view.getFloat32(24, true);
  let pos = 28;
  const blen = view.getUint32(pos, true);
  pos += 4;
  const words = new TextDecoder().decode(new Uint8Array(buffer, pos, blen)).split("\n");
  pos += blen;
  const deq = (count) => {
    const q = new Uint8Array(buffer, pos, count);
    pos += count;
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) out[i] = qMin + q[i] * qStep;
    return out;
  };
  const unigram = deq(V);
  const cont = deq(V);
  const backoff = deq(V + 1);
  const offsets = new Uint32Array(V + 2);
  for (let i = 0; i < V + 2; i++) offsets[i] = view.getUint32(pos + i * 4, true);
  pos += (V + 2) * 4;
  const ids = new Uint16Array(n);
  for (let i = 0; i < n; i++) ids[i] = view.getUint16(pos + i * 2, true);
  pos += n * 2;
  const mass = deq(n);
  return new BigramLM({ words, unigram, cont, backoff, offsets, ids, mass, unkLogp });
}

export class BigramLM {
  constructor(t) {
    Object.assign(this, t);
    this.index = new Map(this.words.map((w, i) => [w, i]));
    this.start = this.words.length; // history id for sentence start
  }

  has(word) {
    return this.index.has(word);
  }

  logpWord(word) {
    const i = this.index.get(word);
    return i === undefined ? this.unkLogp : this.unigram[i];
  }

  logp(word, prev) {
    const i = this.index.get(word);
    if (i === undefined) return this.unkLogp;
    let p = this.start;
    if (prev != null) {
      const pi = this.index.get(prev);
      if (pi === undefined) return this.unigram[i];
      p = pi;
    }
    const lo = Math.exp(this.backoff[p] + this.cont[i]);
    // binary search for i among the bigrams that follow p
    let a = this.offsets[p], b = this.offsets[p + 1] - 1, hi = 0;
    while (a <= b) {
      const m = (a + b) >> 1;
      if (this.ids[m] === i) {
        hi = Math.exp(this.mass[m]);
        break;
      }
      if (this.ids[m] < i) a = m + 1;
      else b = m - 1;
    }
    return Math.log(lo + hi);
  }
}
