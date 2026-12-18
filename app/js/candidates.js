// Likhi, by Ishmam Ahmed (https://github.com/Ishmam0Ahmed)
//
// Candidate spellings for a Banglish word: the free beam first, then
// in-vocabulary words from the constrained beam that the free beam missed.
// Those extra words get a tuned penalty (`rescue`), because the constrained
// beam can stop early at a frequent word (আমি for "aaminake").
// Mirrors Candidates in training/decode.py. Results are cached per word.

export function candidateFinder(model, trie, beam = 8, rescue = 0, cacheMax = 20000) {
  const cache = new Map();
  return (word) => {
    let c = cache.get(word);
    if (c) return c;
    c = model.beamSearch(word, beam);
    if (trie) {
      const seen = new Set(c.map((x) => x.text));
      for (const x of model.beamSearch(word, beam, 0.6, trie)) {
        if (!seen.has(x.text)) c.push({ text: x.text, logp: x.logp - rescue });
      }
    }
    if (!c.length) c = [{ text: word, logp: 0 }];
    if (cache.size >= cacheMax) cache.delete(cache.keys().next().value);
    cache.set(word, c);
    return c;
  };
}
