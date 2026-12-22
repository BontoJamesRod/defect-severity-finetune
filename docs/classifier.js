// Runs the fine-tuned model in the browser. No server: typed text stays on the device.
import { AutoModelForSequenceClassification, AutoTokenizer, env }
  from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

env.allowRemoteModels = false;            // only the model files next to this page
env.allowLocalModels = true;
// Must be a path, not a full URL: the library skips local files for full URLs.
env.localModelPath = new URL("./", import.meta.url).pathname;

export const LABELS = ["critical", "major", "minor"];   // same order as src/common.py
const MAX_TOKENS = 64;                                   // same as src/finetune.py

let tokenizer, model, threshold;

export async function load() {
  const settings = await fetch(new URL("settings.json", import.meta.url));
  if (!settings.ok) throw new Error("settings.json could not be loaded");
  threshold = (await settings.json()).review_threshold;
  tokenizer = await AutoTokenizer.from_pretrained("model");
  model = await AutoModelForSequenceClassification.from_pretrained("model", { dtype: "q8", device: "wasm" });
}

export async function classify(text) {
  const inputs = await tokenizer(text, { truncation: true, max_length: MAX_TOKENS });
  const { logits } = await model(inputs);
  const raw = Array.from(logits.data);
  const top = Math.max(...raw);
  const exp = raw.map((x) => Math.exp(x - top));
  const sum = exp.reduce((a, b) => a + b, 0);
  const probs = exp.map((x) => x / sum);
  const best = probs.indexOf(Math.max(...probs));
  // One word is too little to judge, however sure the model sounds.
  const tooShort = text.trim().split(/\s+/).length < 2;
  return { text, label: LABELS[best], confidence: probs[best], probs,
           review: tooShort || probs[best] < threshold, tooShort };
}

// Quote every cell, and defuse cells a spreadsheet would run as a formula.
export function toCsv(results) {
  const cell = (v) => {
    const s = String(v);
    return `"${(/^[=+\-@\t\r]/.test(s) ? "'" + s : s).replaceAll('"', '""')}"`;
  };
  const rows = results.map((r) => [r.text, r.label, r.confidence.toFixed(2), r.review ? "yes" : "no"]);
  return [["defect", "severity", "confidence", "needs_human_check"], ...rows]
    .map((row) => row.map(cell).join(",")).join("\r\n") + "\r\n";
}
