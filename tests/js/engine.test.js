// Checks that the browser engine reproduces the Python reference exactly.
// Fixtures are written by training/export.py from the quantised PyTorch model.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseModel } from "../../app/js/model.js";
import { parseLM } from "../../app/js/lm.js";
import { transliterateText } from "../../app/js/decoder.js";
import { candidateFinder } from "../../app/js/candidates.js";

const root = new URL("../../", import.meta.url);
const buf = (p) => {
  const b = readFileSync(new URL(p, root));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};
const fx = JSON.parse(readFileSync(new URL("tests/fixtures/parity.json", root), "utf8"));
const model = parseModel(buf("app/model/translit.bin"));
const lm = parseLM(buf("app/model/lm.bin"));

const close = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg}: ${a} vs ${b}`);

test("encoder output matches PyTorch", () => {
  const enc = model.encodeIds(model.encodeWord("ami"));
  fx.encoder_ami_first_row.forEach((v, i) => close(enc.mem[0][i], v, 1e-4, `mem[0][${i}]`));
});

test("first decoder step matches PyTorch", () => {
  const enc = model.encodeIds(model.encodeWord("ami"));
  const empty = Array.from({ length: model.cfg.dec_layers }, () => ({ k: [], v: [] }));
  const { logits } = model.step(1, 0, enc, empty);
  fx.first_step_logits_ami.forEach((v, i) => close(logits[i], v, 1e-3, `logit ${i}`));
});

test("beam search gives the same candidates and scores", () => {
  for (const { input, candidates } of fx.words) {
    const got = model.beamSearch(input, fx.beam);
    assert.equal(got[0]?.text, candidates[0][0], `top candidate for ${input}`);
    const want = new Map(candidates);
    let shared = 0;
    for (const c of got) {
      if (want.has(c.text)) {
        shared++;
        close(c.logp, want.get(c.text), 2e-3, `logp of ${c.text} for ${input}`);
      }
    }
    assert.ok(shared >= Math.min(got.length, candidates.length) - 1, `candidate lists for ${input} differ`);
  }
});

test("vocabulary-constrained beam gives the same in-vocabulary words", () => {
  const trie = model.buildTrie(lm.words);
  for (const { input, candidates } of fx.constrained) {
    const got = model.beamSearch(input, fx.beam, 0.6, trie);
    assert.equal(got[0]?.text, candidates[0]?.[0], `top constrained candidate for ${input}`);
    for (const c of got) assert.ok(lm.has(c.text), `${c.text} should be in the vocabulary`);
  }
});

test("language model scores match Python", () => {
  for (const [w, p, logp, unigram] of fx.lm) {
    close(lm.logp(w, p), logp, 1e-3, `logp(${w} | ${p})`);
    close(lm.logpWord(w), unigram, 1e-3, `logp(${w})`);
  }
});

test("sentences decode to the same text as Python", () => {
  const cands = candidateFinder(model, model.buildTrie(lm.words), fx.beam, fx.weights.rescue ?? 0);
  for (const [input, want] of fx.sentences) {
    assert.equal(transliterateText(input, cands, lm, fx.weights).text, want, input);
  }
});
