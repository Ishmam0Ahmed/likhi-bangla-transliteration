# Likhi (লিখি): Banglish to Bangla, in the browser

[![Tests](https://github.com/Ishmam0Ahmed/likhi-bangla-transliteration/actions/workflows/ci.yml/badge.svg)](https://github.com/Ishmam0Ahmed/likhi-bangla-transliteration/actions/workflows/ci.yml)

Type Bangla the way people text it, in Latin letters, and get Bangla script: `ami tomake onek bhalobashi` becomes আমি তোমাকে অনেক ভালবাসি.

**[Try it live](https://ishmam0ahmed.github.io/likhi-bangla-transliteration/)**

Built by **[Ishmam Ahmed](https://github.com/Ishmam0Ahmed)**, a Computer Science and Engineering (Data Science) student at East West University, Dhaka.

![Likhi converting a Banglish sentence, with the word picker open](docs/screenshot.png)

## Why

Most Bangla written on phones is typed in Latin letters, and everyone spells it differently: *bhalobashi*, *valobasi*, *bhalobasi*. Phonetic keyboards such as Avro convert with fixed rules and expect a disciplined scheme (`amOra` for আমরা, because `amra` gives আম্রা). Likhi learns the mapping from how native speakers actually romanise Bangla, then uses a Bangla language model to pick the word that fits the sentence.

Everything runs on the user's device. The trained models are 5.6 MB in total, loaded once, and nothing typed is sent anywhere.

## Results

All numbers are on held-out test data from the [Dakshina dataset](https://github.com/google-research-datasets/dakshina) (Google Research). Language model weights were tuned on the dev split only. `python training/evaluate.py` reproduces them and writes [results/eval.json](results/eval.json).

<!-- results:start -->
**Single words** (9,228 test pairs; none of the 2,500 test words occur in training)

| System | Accuracy (top 1) | In top 5 | Character error rate |
|---|---:|---:|---:|
| rules (Avro-style) | 11.7% |  | 36.7% |
| training-lexicon lookup, rules fallback | 10.4% |  | 36.3% |
| transformer, beam 8 | 40.6% | 73.1% | 18.6% |
| transformer + unigram LM | 62.9% | 78.3% | 12.6% |
| + vocabulary-constrained candidates | 65.6% | 87.2% | 12.3% |

**Full sentences** (5,000 test sentences typed by native speakers)

| System | Word error rate | Character error rate |
|---|---:|---:|
| rules (Avro-style) | 62.7% | 20.7% |
| transformer, no LM | 41.2% | 12.4% |
| transformer + unigram LM | 22.8% | 8.4% |
| transformer + bigram LM, free beam only | 22.3% | 7.7% |
| transformer + bigram LM + vocabulary candidates | 19.8% | 7.3% |

Bigram context changed words relative to unigram ranking, fixing 2,129 and breaking 576 on the test sentences.
The int8 browser model scores 40.6% top-1 on the word test set without the language model, against 40.6% for the float32 model.
<!-- results:end -->

For context, the Dakshina paper ([Roark et al., 2020](https://arxiv.org/abs/2007.01176)) reports 50.6% word error rate and 13.2% character error rate for its best single-word Bangla model (a Transformer), and 18.6% word error rate on full sentences for its best system, a pair n-gram model combined with a trigram language model built from the full Wikipedia text. Likhi's sentence error rate is close to that while its models fit in 5.6 MB and run in a browser. The metric definitions are similar but not identical (for single words the paper scores against one reference, here any attested spelling counts), so treat the comparison as approximate.

## How it works

```mermaid
flowchart LR
    A["Banglish text"] --> B["Split into words"]
    B --> C["Transformer, beam search<br/>8 free candidates"]
    B --> D["Same model, beam limited to<br/>60,000 known words"]
    C --> E["Candidate lattice"]
    D --> E
    E --> F["Viterbi search with<br/>Kneser-Ney bigram LM"]
    F --> G["Bangla text"]
```

1. **Word model.** A character-level Transformer encoder-decoder (3 + 3 layers, width 160, 2.2M parameters) trained on 94,546 romanisation pairs written by native speakers. It reads Latin letters and writes Bangla letters.
2. **Candidates.** Beam search keeps the 8 most likely spellings. A second beam search over the same model is restricted, through a prefix tree, to words in the language model's vocabulary, so a common word that falls just outside the free beam can still be chosen. Names and rare words still come from the free beam.
3. **Language model.** An interpolated Kneser-Ney bigram model over 10.8 million words of Bangla Wikipedia, pruned to 60,000 words and 486,000 bigrams and quantised to 8 bits (3.3 MB).
4. **Decoding.** A Viterbi search over the candidate lattice maximises `model weight × log P(Bangla | Banglish) + log P_LM(word | previous word)`, with a penalty for out-of-vocabulary candidates. The weights are tuned on dev sentences.
5. **Browser.** The model is exported with int8 weights (one scale per row, 2.3 MB) and run by a small JavaScript engine written for it, with no libraries: Transformer layers with a key/value cache, beam search, the prefix tree, the language model reader and the Viterbi decoder, all in a Web Worker. Tests check that it reproduces the PyTorch model's outputs and scores.

## Notes from development

- **The vocabulary-constrained beam first made things worse.** It can stop early at a frequent word: *aaminake* (আমিনাকে) came out as আমি, which the language model loves. A tuned penalty on candidates that only the constrained beam found fixed this. On single words it then helps a little (62.9% to 65.6%); on sentences it is the largest single gain after the language model (22.3% to 19.8% word error rate), because context can choose among real words the free beam missed.
- **Wikipedia is a different register from chat.** First-person verbs such as ভালবাসি (I love) are rare in encyclopedia text, so the language model barely preferred them over misspellings it had never seen. An explicit penalty for out-of-vocabulary candidates, tuned on dev sentences, fixed `ami tomake onek bhalobashi` and lowered test error from 20.8% to 19.8%. My first tuning grid only allowed this term to be a bonus, so it could never find the right setting; checking the sign of every tuned weight is now a habit.
- **8-bit weights cost nothing measurable.** The int8 model matches the float32 model on the word test set (40.6% top-1 for both, without the language model), and cuts the download by a factor of four.

## Error analysis

<!-- errors:start -->
The most common single-letter mistakes on the word test set (prediction against reference), counted over errors that differ from the reference in exactly one character:

| Model wrote | Reference had | Count |
|---|---|---:|
| short i sign (ি) | long i sign (ী) | 129 |
| ণ (murdhonyo na) | ন (dontyo na) | 66 |
| long i sign (ী) | short i sign (ি) | 56 |
| ন (dontyo na) | ণ (murdhonyo na) | 52 |
| স (dontyo sa) | শ (talobyo sha) | 39 |
| শ (talobyo sha) | স (dontyo sa) | 35 |
| short u sign (ু) | long u sign (ূ) | 24 |
| ত (ta) | ট (Ta) | 22 |

Most of these are distinctions that Latin spelling does not encode at all: *i* is written the same for ি and ী, and *sh* for শ, ষ and often স. Only the vocabulary and context can resolve them, which is why the language model helps most on exactly these words.

Sentences where bigram context fixed a word that unigram ranking got wrong:

| Typed | Without context | With context |
|---|---|---|
| british amole shan prodesh kichuta swayettoshashon bhog korto. | বৃটিশ আমলে সান প্রদেশ কিছুটা স্বযেত্বশাসন ভোগ করত। | বৃটিশ আমলে শান প্রদেশ কিছুটা স্বায়ত্তশাসন ভোগ করত। |
| Vyasdever kathay Janmejoy samasta boirita tyag korlen. | ব্যাসদেবের কথাই জন্ম সমস্ত বৈরিতা ট্যাগ করলেন। | ব্যাসদেবের কথাই জন্ম সমস্ত বৈরিতা ত্যাগ করলেন। |
| Engreji, Arbi, farshi o Urdhu provriti vhasay tar dakhol chilo. | ইংরেজি, আরবি, ফার্সি ও উর্ধু প্রভৃতি ভাষাই তার দখল ছিল। | ইংরেজি, আরবি, ফার্সি ও উর্দু প্রভৃতি ভাষায় তার দখল ছিল। |
| Tokhon maronponno Bali Ramke prosno korlo je se keno take hotya korlo? | তখন মারণপন্ন বালি রামকে প্রশ্ন করল জি সে কেনো তাকে হত্যা করল? | তখন মারণপন্ন বালি রামকে প্রশ্ন করলো যে সে কেন তাকে হত্যা করল? |
| Jonnager Baire- Thot o Talu, Mukh, Ston ebong Angul. | জন্য বাইরে- ঠোট ও তালু, মুখ, স্টোন এবং আঙুল। | জন্যাগের বাইরে- ঠোঁট ও তালু, মুখ, স্টোন এবং আঙুল। |
<!-- errors:end -->

## Repository layout

```
training/          Python: data loading, model, training, beam search, language model, evaluation, export
app/js/            Browser engine (model.js, lm.js, decoder.js, candidates.js), worker and interface
app/model/         Exported model files used by the site
tests/             pytest for the training code, node:test for the engine (parity with PyTorch)
results/           Training log and evaluation output
scripts/           Data download and README table generation
index.html         The site, served by GitHub Pages
```

## Reproducing

```bash
pip install -r requirements.txt
./scripts/get_data.sh                 # Bangla part of Dakshina into data/raw (about 2 GB download)
python training/train.py --epochs 22  # about 90 minutes on 2 CPU cores
python training/lm.py                 # language model, a few minutes
python training/evaluate.py           # all systems on the test sets
python training/export.py             # int8 model, app config and test fixtures
npm test && pytest tests/python
python3 -m http.server 8000           # then open http://localhost:8000
```

## Limitations

- The training words and the language model come from Wikipedia, which is more formal than chat. Slang and very informal spellings are weaker.
- Words are transliterated independently before the language model looks at context, so a romanisation that maps to a spelling never seen by either model can still come out wrong.
- English words typed inside Banglish (common in real chat) are transliterated too, rather than kept in Latin script.
- The language model knows 60,000 words; anything else depends on the word model alone.

## Acknowledgements and licence

Data: the Dakshina dataset by Brian Roark, Lawrence Wolf-Sonkin, Christo Kirov, Sabrina J. Mielke, Cibu Johny, Işın Demirşahin and Keith Hall (Google Research), released under CC BY-SA 4.0.

Code: MIT License, © 2026 Ishmam Ahmed. The trained model files in `app/model/` are derived from Dakshina and shared under CC BY-SA 4.0 (see [app/model/LICENSE.md](app/model/LICENSE.md)).
