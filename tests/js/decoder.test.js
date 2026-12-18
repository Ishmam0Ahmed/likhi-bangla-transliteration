import { test } from "node:test";
import assert from "node:assert/strict";
import { tokenize, cleanRoman, viterbi, rankWord, transliterateText } from "../../app/js/decoder.js";

// A toy language model: knows two words, likes "খ" after "ক".
const toyLM = {
  words: ["ক", "খ"],
  has: (w) => w === "ক" || w === "খ",
  logpWord: (w) => (w === "ক" ? -1 : w === "খ" ? -2 : -10),
  logp(w, prev) {
    if (!this.has(w)) return -10;
    if (prev === "ক" && w === "খ") return -0.1;
    return this.logpWord(w);
  },
};
const W = { model: 1, lm: 1, oov: 0 };

test("tokenize keeps words, numbers, spaces and punctuation", () => {
  assert.deepEqual(tokenize("Cricket-e 20 run, ok."), ["Cricket-e", " ", "20", " ", "run", ",", " ", "ok", "."]);
});

test("cleanRoman lowercases and drops non-letters", () => {
  assert.equal(cleanRoman("Cricket-e"), "crickete");
  assert.equal(cleanRoman("O'Neil"), "oneil");
});

test("rankWord uses the unigram prior", () => {
  const ranked = rankWord([{ text: "খ", logp: -0.5 }, { text: "ক", logp: -1.0 }], toyLM, W);
  assert.equal(ranked[0].text, "ক"); // -1 + -1 beats -0.5 + -2
});

test("viterbi uses bigram context", () => {
  const lattice = [
    [{ text: "ক", logp: -0.1 }],
    [{ text: "ক", logp: -0.3 }, { text: "খ", logp: -0.5 }],
  ];
  // alone, the second word would be ক (-0.3 - 1 > -0.5 - 2), but after ক the bigram favours খ
  assert.deepEqual(viterbi(lattice, toyLM, W), [0, 1]);
});

test("transliterateText converts words and keeps everything else", () => {
  const cands = (w) => [{ text: w === "ka" ? "ক" : "খ", logp: 0 }];
  const out = transliterateText("Ka, kha 12.", cands, toyLM, W);
  assert.equal(out.text, "ক, খ ১২।");
  assert.deepEqual(out.parts.filter((p) => p.roman).map((p) => p.roman), ["Ka", "kha"]);
});

test("context does not cross a sentence boundary", () => {
  // after ক the bigram prefers খ; across a full stop it must not apply
  const cands = (w) => (w === "ka" ? [{ text: "ক", logp: -0.1 }] : [{ text: "ক", logp: -0.3 }, { text: "খ", logp: -0.5 }]);
  assert.equal(transliterateText("ka kx", cands, toyLM, W).text, "ক খ");
  assert.equal(transliterateText("ka. kx", cands, toyLM, W).text, "ক। ক");
});
