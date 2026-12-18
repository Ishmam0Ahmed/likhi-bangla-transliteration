// Likhi, by Ishmam Ahmed (https://github.com/Ishmam0Ahmed)

const $ = (id) => document.getElementById(id);
const input = $("input");
const output = $("output");
const status = $("status");
const copyBtn = $("copy");
const pop = $("pop");

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const modelBase = new URL("../model/", import.meta.url).href;

let ready = false;
let pending = null;
let busy = false;
let lastId = 0;
let parts = [];
const overrides = new Map(); // "index:roman" -> chosen Bangla spelling
let openIndex = -1;

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "progress") {
    status.textContent = `Loading the model… ${Math.round((100 * m.loaded) / m.total)}%`;
  } else if (m.type === "ready") {
    ready = true;
    status.textContent = `Ready. The ${(m.bytes / 1e6).toFixed(1)} MB model runs in your browser, so it also works offline once loaded.`;
    schedule();
  } else if (m.type === "result") {
    busy = false;
    if (m.id === lastId) {
      parts = m.parts;
      render();
      const n = parts.filter((p) => p.roman).length;
      if (n) status.textContent = `Converted ${n} ${n === 1 ? "word" : "words"} in ${Math.round(m.ms)} ms, on your device.`;
    }
    if (pending !== null) send();
  } else if (m.type === "error") {
    busy = false;
    status.textContent = `Something went wrong: ${m.message} Reload the page to try again.`;
  }
};

worker.postMessage({ type: "init", base: modelBase });

let timer;
function schedule() {
  clearTimeout(timer);
  timer = setTimeout(() => {
    pending = input.value;
    if (!busy && ready) send();
  }, 80);
}

function send() {
  busy = true;
  lastId++;
  worker.postMessage({ type: "convert", id: lastId, text: pending });
  pending = null;
}

function key(i, p) {
  return `${i}:${p.roman.toLowerCase()}`;
}

function currentText() {
  return parts.map((p, i) => (p.roman ? overrides.get(key(i, p)) ?? p.text : p.text)).join("");
}

function render() {
  closePop();
  output.replaceChildren();
  parts.forEach((p, i) => {
    if (!p.roman) {
      output.append(document.createTextNode(p.text));
      return;
    }
    const span = document.createElement("span");
    span.className = "w";
    span.tabIndex = 0;
    span.dataset.i = i;
    const chosen = overrides.get(key(i, p));
    span.textContent = chosen ?? p.text;
    if (chosen && chosen !== p.text) span.classList.add("changed");
    span.setAttribute("aria-label", `${span.textContent}, from ${p.roman}. Press Enter for other spellings.`);
    output.append(span);
  });
  copyBtn.disabled = !currentText().trim();
}

function openPop(span) {
  const i = Number(span.dataset.i);
  const p = parts[i];
  if (!p) return;
  closePop();
  openIndex = i;
  span.classList.add("open");
  pop.replaceChildren();
  const head = document.createElement("div");
  head.className = "pop-roman";
  head.textContent = p.roman;
  pop.append(head);
  const current = overrides.get(key(i, p)) ?? p.text;
  for (const alt of p.alternatives.slice(0, 8)) {
    const b = document.createElement("button");
    b.type = "button";
    b.lang = "bn";
    b.textContent = alt;
    b.setAttribute("role", "option");
    b.setAttribute("aria-selected", String(alt === current));
    b.addEventListener("click", () => choose(i, alt));
    pop.append(b);
  }
  pop.hidden = false;
  const r = span.getBoundingClientRect();
  pop.style.left = `${Math.min(window.scrollX + r.left, window.scrollX + document.documentElement.clientWidth - pop.offsetWidth - 12)}px`;
  pop.style.top = `${window.scrollY + r.bottom + 6}px`;
  pop.querySelector('[aria-selected="true"]')?.focus();
}

function closePop() {
  if (openIndex >= 0) output.querySelector(`.w[data-i="${openIndex}"]`)?.classList.remove("open");
  openIndex = -1;
  pop.hidden = true;
}

function choose(i, alt) {
  const p = parts[i];
  if (alt === p.text) overrides.delete(key(i, p));
  else overrides.set(key(i, p), alt);
  render();
  output.querySelector(`.w[data-i="${i}"]`)?.focus();
}

output.addEventListener("click", (e) => {
  const span = e.target.closest(".w");
  if (span) openPop(span);
});

output.addEventListener("keydown", (e) => {
  const span = e.target.closest(".w");
  if (span && (e.key === "Enter" || e.key === " ")) {
    e.preventDefault();
    openPop(span);
  }
});

pop.addEventListener("keydown", (e) => {
  const items = [...pop.querySelectorAll("button")];
  const at = items.indexOf(document.activeElement);
  if (e.key === "ArrowDown") items[(at + 1) % items.length].focus();
  else if (e.key === "ArrowUp") items[(at - 1 + items.length) % items.length].focus();
  else if (e.key === "Escape") {
    const i = openIndex;
    closePop();
    output.querySelector(`.w[data-i="${i}"]`)?.focus();
  } else return;
  e.preventDefault();
});

document.addEventListener("click", (e) => {
  if (!pop.hidden && !pop.contains(e.target) && !e.target.closest(".w")) closePop();
});

input.addEventListener("input", () => {
  overrides.clear();
  schedule();
});

for (const b of document.querySelectorAll(".try")) {
  b.addEventListener("click", () => {
    input.value = b.textContent;
    overrides.clear();
    schedule();
    input.focus();
  });
}

copyBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(currentText());
    copyBtn.textContent = "Copied";
  } catch {
    copyBtn.textContent = "Copy failed";
  }
  setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
});

// Results table from the evaluation run, with plain labels for visitors
const LABELS = {
  "rules (Avro-style)": "Phonetic keyboard rules (Avro-style)",
  "transformer, no LM": "Neural model alone",
  "transformer + unigram LM": "+ word frequencies",
  "transformer + bigram LM, free beam only": "+ sentence context",
  "transformer + bigram LM + vocabulary candidates": "+ known-word search (Likhi)",
};
fetch(new URL("results.json", modelBase))
  .then((r) => r.json())
  .then((res) => {
    const rows = res.sentence;
    const max = Math.max(...rows.map((r) => r.wer));
    const best = Math.min(...rows.map((r) => r.wer));
    const tbody = document.querySelector("#results tbody");
    for (const r of rows) {
      const tr = document.createElement("tr");
      if (r.wer === best) tr.className = "best";
      tr.innerHTML = `<td class="name"></td><td class="bar"><span></span></td><td class="num"></td>`;
      tr.querySelector(".name").textContent = LABELS[r.name] ?? r.name;
      tr.querySelector(".bar span").style.width = `${(100 * r.wer) / max}%`;
      tr.querySelector(".num").textContent = `${(100 * r.wer).toFixed(1)}%`;
      tbody.append(tr);
    }
  })
  .catch(() => {});
