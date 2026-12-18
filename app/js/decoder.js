// Likhi, by Ishmam Ahmed (https://github.com/Ishmam0Ahmed)
//
// Combines word candidates from the Transformer with the language model,
// the same way as training/decode.py: unigram re-ranking for a single word,
// Viterbi over the candidate lattice for a sentence.

export const TOKEN = /[A-Za-z]+(?:['\-][A-Za-z]+)*|\d+|\s+|./gs;
const PUNCT = { ".": "।", "|": "।" };
const SENTENCE_END = new Set([".", "?", "!", "|", "।"]);
const toBanglaDigits = (s) => s.replace(/[0-9]/g, (d) => "০১২৩৪৫৬৭৮৯"[d]);

export const cleanRoman = (w) => w.toLowerCase().replace(/[^a-z]/g, "");

export function tokenize(text) {
  return text.match(TOKEN) ?? [];
}

const isWord = (t) => /^[A-Za-z]/.test(t);

function lmTerm(lm, w, native, prev, usePrev) {
  const base = usePrev ? lm.logp(native, prev) : lm.logpWord(native);
  return w.lm * (base - (lm.has(native) ? 0 : w.oov));
}

export function rankWord(cands, lm, w) {
  return cands
    .map((c) => ({ ...c, score: w.model * c.logp + lmTerm(lm, w, c.text, null, false) }))
    .sort((a, b) => b.score - a.score);
}

export function viterbi(lattice, lm, w) {
  if (!lattice.length) return [];
  let prev = lattice[0].map((c) => ({ score: w.model * c.logp + lmTerm(lm, w, c.text, null, true), back: -1 }));
  const back = [prev];
  for (let t = 1; t < lattice.length; t++) {
    const states = lattice[t].map((c) => {
      let best = -Infinity, arg = 0;
      for (let j = 0; j < prev.length; j++) {
        const s = prev[j].score + lmTerm(lm, w, c.text, lattice[t - 1][j].text, true);
        if (s > best) {
          best = s;
          arg = j;
        }
      }
      return { score: best + w.model * c.logp, back: arg };
    });
    back.push(states);
    prev = states;
  }
  let j = 0;
  for (let k = 1; k < prev.length; k++) if (prev[k].score > prev[j].score) j = k;
  const path = [];
  for (let t = lattice.length - 1; t >= 0; t--) {
    path.push(j);
    j = back[t][j].back;
  }
  return path.reverse();
}

/**
 * Transliterate a whole text. `candidatesFor(word)` returns [{text, logp}].
 * Returns the output string and its parts: plain text, or a word with its
 * ranked alternatives (for the picker in the interface).
 */
export function transliterateText(text, candidatesFor, lm, w, useContext = true) {
  const tokens = tokenize(text);
  const words = tokens.filter(isWord).map(cleanRoman);
  const lattice = words.map((x) => (x ? candidatesFor(x) : [{ text: "", logp: 0 }]));
  let choice;
  if (useContext) {
    // context does not cross sentence boundaries
    choice = [];
    let segment = [];
    for (const t of tokens) {
      if (isWord(t)) segment.push(lattice[choice.length + segment.length]);
      else if (segment.length && (SENTENCE_END.has(t) || t.includes("\n"))) {
        choice.push(...viterbi(segment, lm, w));
        segment = [];
      }
    }
    choice.push(...viterbi(segment, lm, w));
  } else {
    choice = lattice.map((c) => c.indexOf(rankWord(c, lm, w)[0]));
  }
  const parts = [];
  let k = 0;
  for (const t of tokens) {
    if (isWord(t)) {
      const chosen = lattice[k][choice[k]].text;
      const ranked = rankWord(lattice[k], lm, w).map((c) => c.text);
      parts.push({ roman: t, text: chosen, alternatives: [chosen, ...ranked.filter((x) => x !== chosen)] });
      k++;
    } else {
      parts.push({ text: toBanglaDigits(PUNCT[t] ?? t) });
    }
  }
  return { text: parts.map((p) => p.text).join(""), parts };
}
