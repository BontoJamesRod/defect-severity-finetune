// Runs the fine-tuned model in the browser. No server: typed text stays on the device.
import { AutoModelForSequenceClassification, AutoTokenizer, env }
  from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

env.allowRemoteModels = false;            // only the model files next to this page
env.allowLocalModels = true;
// The library's own cache never expires, so returning visitors would keep an old model.
// The normal browser cache still avoids downloading an unchanged model again.
env.useBrowserCache = false;
// Must be a path, not a full URL: the library skips local files for full URLs.
env.localModelPath = new URL("./", import.meta.url).pathname;

import { mentionsHazard } from "./inspection.js";

export const LABELS = ["critical", "major", "minor", "none"];   // same order as DEMO_LABELS in src/common.py
const CRITICAL = 0, NONE = 3;
const MAX_TOKENS = 64;                                   // same as src/finetune.py
const MAX_EXPLAIN_WORDS = 25;

let tokenizer, model, settings;

export async function load() {
  // no-cache: after an update, never pair new limits with an old model or the reverse.
  const response = await fetch(new URL("settings.json", import.meta.url), { cache: "no-cache" });
  if (!response.ok) throw new Error("settings.json could not be loaded");
  settings = await response.json();
  tokenizer = await AutoTokenizer.from_pretrained("model");
  model = await AutoModelForSequenceClassification.from_pretrained("model", { dtype: "q8", device: "wasm" });
}

async function probabilities(text) {
  const inputs = await tokenizer(text, { truncation: true, max_length: MAX_TOKENS });
  const { logits } = await model(inputs);
  const raw = Array.from(logits.data);
  const top = Math.max(...raw);
  const exp = raw.map((x) => Math.exp(x - top));
  const sum = exp.reduce((a, b) => a + b, 0);
  return exp.map((x) => x / sum);
}

export async function classify(text) {
  const probs = await probabilities(text);
  const best = probs.indexOf(Math.max(...probs));
  let reason = "";
  // One word is too little to judge, however sure the model sounds.
  if (text.trim().split(/\s+/).length < 2) reason = "one word is too little to judge.";
  else if (best === NONE) reason = "this doesn't read like a defect.";
  else if (best !== CRITICAL && mentionsHazard(text, settings.hazard_words)) reason = "it mentions a possible danger.";
  else if (best !== CRITICAL && probs[CRITICAL] >= settings.critical_alarm) reason = "it could be critical.";
  else if (probs[best] < settings.review_threshold) reason = "the model is unsure.";
  return { text, label: LABELS[best], confidence: probs[best], probs, review: reason !== "", reason };
}

// Which words mattered? Remove each word in turn and see how far the answer drops.
// Positive = the word pushed toward this label. Negative = it pushed away.
export async function explain(text, label) {
  const words = text.trim().split(/\s+/);
  if (words.length < 2 || words.length > MAX_EXPLAIN_WORDS) return null;
  const k = LABELS.indexOf(label);
  const base = (await probabilities(text))[k];
  const effects = [];
  for (let i = 0; i < words.length; i++) {
    const without = words.filter((_, j) => j !== i).join(" ");
    effects.push({ word: words[i], effect: base - (await probabilities(without))[k] });
  }
  return effects;
}
