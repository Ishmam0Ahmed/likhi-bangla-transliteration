# Model card: Likhi Banglish-to-Bangla transliterator

Author: [Ishmam Ahmed](https://github.com/Ishmam0Ahmed). Version 1.0, December 2026.

## What it does

Converts Bangla written in Latin letters ("Banglish") to Bangla script, word by word, then chooses among spellings with a Bangla language model. It is meant for typing assistance: the interface always shows the alternatives, and the user picks.

## Components

| Part | Details |
|---|---|
| Word model | Character-level Transformer encoder-decoder, 3 encoder and 3 decoder layers, width 160, 4 heads, feed-forward 640, pre-norm, GELU, learned positions. 2.2M parameters. |
| Training | 94,546 Dakshina Bangla lexicon pairs (pairs attested by several annotators counted up to twice), AdamW (lr 1.5e-3, 800 warm-up steps, cosine decay), label smoothing 0.1, dropout 0.15, 22 epochs on CPU. The checkpoint with the best dev accuracy is kept. |
| Candidates | Beam search, width 8, GNMT length penalty (alpha 0.6), plus a second beam restricted to the language model vocabulary through a prefix tree. |
| Language model | Interpolated Kneser-Ney bigram (discount 0.75) over 10.8M tokens of Dakshina Bangla Wikipedia text, 60,000-word vocabulary, 486,075 bigrams kept, 8-bit quantised log probabilities. |
| Decoder | Viterbi over the candidate lattice; model weight, out-of-vocabulary penalty and the penalty on constrained-only candidates tuned on 1,000 dev sentences. |
| Browser export | int8 weights with one scale per row (2.3 MB), plain JavaScript inference in a Web Worker. |

## Evaluation data

- Word level: the Dakshina Bangla test lexicon, 9,228 romanisations of 2,500 Bangla words. None of these words appear in the training lexicon.
- Sentence level: the 5,000 Dakshina test sentences, romanised by native speakers. Scored by word and character error rate on Bangla words, punctuation removed.

The dev splits were used for checkpoint selection and all weight tuning. The test splits were only scored, never tuned on; they were scored again after fixing a bug in the tuning grid (see the README's development notes), and the README reports the final configuration.

## Intended use and limits

Good for: everyday typing of Bangla in Latin letters, especially vocabulary common in written Bangla.

Weaker on: chat slang, English words mixed into Bangla, names outside the vocabulary, and romanisations that skip vowels heavily (for example "bhlbsi"). The language model reflects Wikipedia, so it favours formal spellings: it may prefer ভালবাসি where a user wants ভালোবাসি. The word picker exists for these cases.

The model never sees what the user types beyond the current text box, and nothing is sent to a server.

## Licence

Code: MIT. Model files: CC BY-SA 4.0, as derived works of the Dakshina dataset (CC BY-SA 4.0).
