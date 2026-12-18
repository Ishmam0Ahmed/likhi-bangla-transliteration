"""Fill the results section of README.md from results/eval.json.

    python scripts/write_results.py
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ev = json.loads((ROOT / "results" / "eval.json").read_text(encoding="utf-8"))
quant = json.loads((ROOT / "results" / "quantized_eval.json").read_text())

pct = lambda x: f"{100 * x:.1f}%"

lines = ["**Single words** (9,228 test pairs; none of the 2,500 test words occur in training)", "",
         "| System | Accuracy (top 1) | In top 5 | Character error rate |", "|---|---:|---:|---:|"]
for name, m in ev["word"].items():
    top5 = pct(m["acc@5"]) if "acc@5" in m else ""
    lines.append(f"| {name} | {pct(m['acc@1'])} | {top5} | {pct(m['cer'])} |")
lines += ["", "**Full sentences** (5,000 test sentences typed by native speakers)", "",
          "| System | Word error rate | Character error rate |", "|---|---:|---:|"]
for name, m in ev["sentence"].items():
    lines.append(f"| {name} | {pct(m['wer'])} | {pct(m['cer'])} |")
ce = ev["context_effect"]
lines += ["", f"Bigram context changed words relative to unigram ranking, fixing {ce['words_fixed']:,} and "
          f"breaking {ce['words_broken']:,} on the test sentences.",
          f"The int8 browser model scores {pct(quant['test_acc@1_beam8_no_lm'])} top-1 on the word test set "
          f"without the language model, against {pct(ev['word']['transformer, beam 8']['acc@1'])} for the float32 model."]
block = "\n".join(lines)

readme = (ROOT / "README.md").read_text(encoding="utf-8")
readme = re.sub(r"<!-- results:start -->.*<!-- results:end -->",
                f"<!-- results:start -->\n{block}\n<!-- results:end -->", readme, flags=re.S)
(ROOT / "README.md").write_text(readme, encoding="utf-8")
print(block)

# --- error analysis ------------------------------------------------------------------
NAMES = {
    "ি": "short i sign (ি)", "ী": "long i sign (ী)", "ু": "short u sign (ু)", "ূ": "long u sign (ূ)",
    "শ": "শ (talobyo sha)", "ষ": "ষ (murdhonyo sha)", "স": "স (dontyo sa)", "ন": "ন (dontyo na)",
    "ণ": "ণ (murdhonyo na)", "জ": "জ (borgiyo ja)", "য": "য (ontostho ja)", "ো": "o sign (ো)",
    "ে": "e sign (ে)", "া": "a sign (া)", "ত": "ত (ta)", "ট": "ট (Ta)", "দ": "দ (da)", "ড": "ড (Da)",
    "র": "র (ra)", "ই": "ই (i)", "ঈ": "ঈ (long i)", "উ": "উ (u)", "ঊ": "ঊ (long u)", "ও": "ও (o)",
    "অ": "অ (o, inherent)", "এ": "এ (e)", "্": "hasant (্)", "ং": "anusvar (ং)", "ঙ": "ঙ (nga)",
    "চ": "চ (cha)", "ছ": "ছ (chha)", "ব": "ব (ba)", "ভ": "ভ (bha)", "ৈ": "oi sign (ৈ)", "ৌ": "ou sign (ৌ)",
}
name = lambda c: NAMES.get(c, c)
conf = ev["top_confusions"][:8]
err_lines = ["The most common single-letter mistakes on the word test set (prediction against reference), counted "
             "over errors that differ from the reference in exactly one character:", "",
             "| Model wrote | Reference had | Count |", "|---|---|---:|"]
for a, b, n in conf:
    err_lines.append(f"| {name(a)} | {name(b)} | {n} |")
err_lines += ["", "Most of these are distinctions that Latin spelling does not encode at all: *i* is written the same "
              "for ি and ী, and *sh* for শ, ষ and often স. Only the vocabulary and context can resolve them, which is "
              "why the language model helps most on exactly these words.", "",
              "Sentences where bigram context fixed a word that unigram ranking got wrong:", "",
              "| Typed | Without context | With context |", "|---|---|---|"]
for typed, uni, ctx, ref in ev["context_effect"]["examples"][:5]:
    err_lines.append(f"| {typed} | {uni} | {ctx} |")
eblock = "\n".join(err_lines)
readme = (ROOT / "README.md").read_text(encoding="utf-8")
readme = re.sub(r"<!-- errors:start -->.*<!-- errors:end -->",
                f"<!-- errors:start -->\n{eblock}\n<!-- errors:end -->", readme, flags=re.S)
(ROOT / "README.md").write_text(readme, encoding="utf-8")
print(eblock)
