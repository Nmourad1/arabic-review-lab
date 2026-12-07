"use strict";

const examples = {
  positive: "الغرفة نظيفة والخدمة ممتازة، أنصح بهذا الفندق.",
  negative: "الغرفة متسخة والتكييف لا يعمل. لن أعود لهذا الفندق.",
  mixed: "الموقع ممتاز وقريب من كل شيء، لكن الغرفة ضيقة جداً.",
};
const modelNames = { words: "Words and phrases", characters: "Character fragments", baseline: "Always negative" };
const letterMap = { أ: "ا", إ: "ا", آ: "ا", ٱ: "ا", ى: "ي", ة: "ه" };

// Match the normalization, spelling change, and feature extraction in train.py.
function normalize(text) {
  const normalized = text.replace(/[أإآٱىة]/g, letter => letterMap[letter])
    .replace(/[\u0640\u064b-\u065f\u0670]/g, "");
  return (normalized.match(/[\u0621-\u063a\u0641-\u064a]+/g) || []).join(" ");
}

function stretch(text) {
  let eligible = 0;
  return text.split(" ").map(word => {
    if (word.length < 4 || eligible++ % 3 !== 0) return word;
    const middle = Math.floor(word.length / 2);
    return word.slice(0, middle) + word[middle].repeat(3) + word.slice(middle + 1);
  }).join(" ");
}

function* features(text, kind) {
  const words = text.split(" ");
  if (kind === "words") {
    yield* words;
    for (let index = 1; index < words.length; index++) {
      yield `${words[index - 1]} ${words[index]}`;
    }
    return;
  }

  for (const word of words) {
    const padded = `^${word}$`;
    for (const size of [3, 4]) {
      for (let index = 0; index + size <= padded.length; index++) {
        yield padded.slice(index, index + size);
      }
    }
  }
}

function classify(text, kind, weights) {
  let score = 0;
  const matched = new Set();
  for (const feature of features(text, kind)) {
    if (Object.hasOwn(weights, feature)) {
      matched.add(feature);
      score += weights[feature];
    }
  }
  return { score, matched: matched.size };
}

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function renderResults(results) {
  const { testSize, scores } = results;
  document.querySelector("#test-summary").textContent = `Macro-F1 on ${testSize.toLocaleString("en")} held-out reviews.`;
  const chart = document.querySelector("#chart");
  for (const kind of ["words", "characters", "baseline"]) {
    const group = element("div", "metric-group");
    group.append(element("h3", "", modelNames[kind]));
    for (const condition of ["clean", "stretched"]) {
      const value = scores[kind][condition].macroF1 * 100;
      const row = element("div", "metric-row");
      row.dataset.condition = condition;
      const track = element("span", "track");
      track.setAttribute("aria-hidden", "true");
      const bar = element("span", "bar");
      bar.style.width = `${value}%`;
      track.append(bar);
      row.append(element("span", "", condition === "clean" ? "Clean" : "Stretched"), track,
        element("strong", "", `${value.toFixed(1)}%`));
      group.append(row);
    }
    chart.append(group);
  }

  const drop = kind => 100 * (scores[kind].clean.macroF1 - scores[kind].stretched.macroF1);
  const finding = document.querySelector("#finding");
  finding.textContent = `On stretched reviews, the word model dropped ${drop("words").toFixed(1)} points. The character model dropped ${drop("characters").toFixed(1)} points.`;
  finding.hidden = false;
}

const input = document.querySelector("#review");
const status = document.querySelector("#status");
const stretchControl = document.querySelector("#stretch");
const stretchedPreview = document.querySelector("#stretched-preview");
const predictions = document.querySelector("#predictions");
const exampleButtons = document.querySelectorAll("[data-example]");

function showPredictions() {
  predictions.replaceChildren();
  stretchedPreview.hidden = true;
  if (!window.reviewLab) {
    status.textContent = "The saved model could not be loaded. Keep the files in the docs folder together.";
    return;
  }

  const clean = normalize(input.value);
  if (!clean) {
    status.textContent = "Enter at least one word in Arabic script.";
    return;
  }

  status.textContent = "";
  let text = clean;
  if (stretchControl.checked) {
    text = stretch(clean);
    stretchedPreview.textContent = text;
    stretchedPreview.hidden = false;
    if (text === clean) status.textContent = "Add a word with at least four letters to try stretching.";
  }

  for (const kind of ["words", "characters"]) {
    const result = classify(text, kind, window.reviewLab.models[kind]);
    const tone = result.score > 0 ? "positive" : "negative";
    const label = element("strong", "", result.matched ? (tone === "positive" ? "Positive" : "Negative") : "No match");
    if (result.matched) label.dataset.tone = tone;
    const card = element("article", "prediction");
    const units = result.matched === 1 ? "feature" : "features";
    card.append(element("h3", "", modelNames[kind]), label,
      element("p", "", `${result.matched} distinct ${units} matched`));
    predictions.append(card);
  }
}

function updateExamples() {
  for (const button of exampleButtons) {
    button.setAttribute("aria-pressed", String(input.value === examples[button.dataset.example]));
  }
}

document.querySelector("#review-form").addEventListener("submit", event => {
  event.preventDefault();
  showPredictions();
});
stretchControl.addEventListener("change", showPredictions);
input.addEventListener("input", () => {
  updateExamples();
  status.textContent = "";
  predictions.replaceChildren();
  stretchedPreview.hidden = true;
});

for (const button of exampleButtons) {
  button.addEventListener("click", () => {
    input.value = examples[button.dataset.example];
    updateExamples();
    showPredictions();
  });
}

if (window.reviewLab) renderResults(window.reviewLab.results);
showPredictions();
