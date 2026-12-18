// Likhi, by Ishmam Ahmed (https://github.com/Ishmam0Ahmed)
//
// Runs the model off the main thread. Loads the transliterator and the
// language model once, then answers conversion requests. Candidates are
// cached per Banglish word (see candidates.js), so retyping a sentence only
// computes new words.

import { parseModel } from "./model.js";
import { parseLM } from "./lm.js";
import { transliterateText } from "./decoder.js";
import { candidateFinder } from "./candidates.js";

let candidatesFor = null, lm = null, weights = null;

async function fetchWithProgress(url, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not load ${url} (HTTP ${res.status}).`);
  if (!res.body) return res.arrayBuffer();
  const reader = res.body.getReader();
  const chunks = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    n += value.length;
    onBytes(value.length);
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const c of chunks) {
    out.set(c, o);
    o += c.length;
  }
  return out.buffer;
}

async function init(base) {
  const cfg = await (await fetch(`${base}config.json`)).json();
  weights = cfg.weights;
  let loaded = 0;
  const total = cfg.bytes;
  const progress = (b) => {
    loaded += b;
    postMessage({ type: "progress", loaded, total });
  };
  const [mb, lb] = await Promise.all([
    fetchWithProgress(`${base}translit.bin`, progress),
    fetchWithProgress(`${base}lm.bin`, progress),
  ]);
  const model = parseModel(mb);
  lm = parseLM(lb);
  candidatesFor = candidateFinder(model, model.buildTrie(lm.words), cfg.beam, weights.rescue ?? 0);
  postMessage({ type: "ready", vocab: lm.words.length, bytes: total });
}

onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === "init") await init(msg.base);
    else if (msg.type === "convert") {
      const t0 = performance.now();
      const result = transliterateText(msg.text, candidatesFor, lm, weights, true);
      postMessage({ type: "result", id: msg.id, ...result, ms: performance.now() - t0 });
    }
  } catch (err) {
    postMessage({ type: "error", message: err.message });
  }
};
