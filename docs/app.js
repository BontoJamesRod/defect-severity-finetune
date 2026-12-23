// Connects the page to the model (classifier.js) and the rules (inspection.js).
import { LEVELS, MAX_COUNT, judge, parseLine, readFile, toCsv } from "./inspection.js";

const $ = (id) => document.getElementById(id);
const MAX_LINES = 200;
const MAX_FILE_BYTES = 1_000_000;
const pct = (x) => `${Math.round(x * 100)}%`;
const NAMES = { critical: "Critical", major: "Major", minor: "Minor", none: "Not a defect" };
const title = (s) => NAMES[s];
const say = (text) => { $("status").textContent = text; };
let model = null, items = [], busy = false;

function element(tag, className, text = "") {   // textContent only: typed text is never run as HTML
  const e = document.createElement(tag);
  e.className = className; e.textContent = text;
  return e;
}

function setBusy(value) {
  busy = value;
  $("go").disabled = busy || !model;
  $("open").disabled = busy;
  $("csv").hidden = $("print").hidden = busy || !items.length;
}

// ---------- shipment result ----------
function showVerdict() {
  const box = $("verdict");
  box.hidden = !items.length;
  if (!items.length) return;
  const result = judge($("lot").valueAsNumber, items);
  if (!result) {
    box.replaceChildren(element("h2", "", "No pass or fail result"),
      element("p", "", "Enter a whole shipment size from 281 to 35,000 units. The sampling table doesn't cover other sizes."));
    return;
  }
  const word = result.pass ? "PASS" : "FAIL";
  const heading = element("h2", result.pass ? "minor" : "critical", result.unchecked ? `${word}, not final yet` : word);
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const h of ["Severity", "Found", "Allowed"]) {
    const th = element("th", "", h); th.scope = "col"; head.append(th);
  }
  const body = table.createTBody();
  for (const l of LEVELS) {
    const row = body.insertRow();
    const over = result.failed.includes(l);
    row.append(element("td", l, title(l)), element("td", "", `${result.counts[l]}${over ? " (too many)" : ""}`),
      element("td", "", result.accept[l]));
  }
  const scroll = element("div", "scroll"); scroll.append(table);
  box.replaceChildren(heading, scroll, element("p", "",
    `Inspect ${result.sample} units from this shipment. These limits only apply to that sample size.`));
  if (result.unchecked) box.append(element("p", "check",
    `${result.unchecked} ${result.unchecked === 1 ? "defect needs" : "defects need"} a human check before this result is final.`));
}

// ---------- one defect ----------
function show(r) {
  const li = document.createElement("li");
  const label = element("div", "label");
  const check = element("p", "check");
  const confirm = element("button", "small", "Label is right");
  confirm.type = "button";

  const select = document.createElement("select");
  for (const l of model.LABELS) select.append(new Option(title(l), l, l === r.final, l === r.final));
  const count = Object.assign(element("input", "count"), { type: "number", min: 1, max: MAX_COUNT, step: 1, value: r.count });

  const refresh = () => {
    label.className = `label ${r.final}`;
    label.textContent = title(r.final) + (r.final !== r.label ? ` (corrected, the model said ${title(r.label).toLowerCase()})` : "");
    check.hidden = !r.review;
    check.textContent = r.checked ? "Checked by a person." : `Needs a human check: ${r.reason}`;
    confirm.hidden = !r.review || r.checked;
    showVerdict();
  };
  select.addEventListener("change", () => { r.final = select.value; r.checked = true; refresh(); });
  confirm.addEventListener("click", () => { r.checked = true; refresh(); select.focus(); });
  count.addEventListener("change", () => {
    const n = count.valueAsNumber;
    r.count = Number.isInteger(n) ? Math.min(MAX_COUNT, Math.max(1, n)) : r.count;
    count.value = r.count; refresh();
  });

  const why = element("p", "why"); why.hidden = true;
  const whyButton = element("button", "small", "Which words mattered?");
  whyButton.type = "button";
  whyButton.addEventListener("click", async () => {
    whyButton.disabled = true;
    try {
      const effects = await model.explain(r.text, r.label);
      const strong = (effects ?? []).filter((e) => e.effect >= 0.03).sort((a, b) => b.effect - a.effect).slice(0, 3);
      why.textContent = !effects ? "This only works for descriptions of 2 to 25 words."
        : !strong.length ? `No single word decided it. Removing any one word barely changes the “${title(r.label)}” score.`
        : `Without this word, the “${title(r.label)}” score drops: `
          + strong.map((e) => `“${e.word}” by ${Math.round(e.effect * 100)} points`).join(", ") + ".";
      whyButton.hidden = true;
    } catch (error) {
      console.error(error);
      why.textContent = "The words couldn't be checked. Try again."; whyButton.disabled = false;
    }
    why.hidden = false;
  });

  const field = (name, input) => { const l = element("label", "", name); l.append(input); return l; };
  const row = element("div", "row");
  row.append(field("Severity", select), field("Pieces", count), confirm, whyButton);
  li.append(element("div", "", r.text), label, check,
    element("p", "probs soft", "Model: " + model.LABELS.map((l, i) => `${title(l).toLowerCase()} ${pct(r.probs[i])}`).join(" · ")), row, why);
  $("results").append(li);
  refresh();
}

// ---------- the form ----------
$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy || !model) return;
  const all = $("input").value.split("\n").filter((s) => s.trim()).filter((s) => parseLine(s).count > 0);
  const lines = all.slice(0, MAX_LINES);
  items = []; $("results").replaceChildren(); showVerdict();
  if (!lines.length) { setBusy(false); say("Type at least one defect."); $("input").focus(); return; }
  setBusy(true);
  try {
    const done = [];
    for (const [i, line] of lines.entries()) {
      say(`Classifying ${i + 1} of ${lines.length}…`);
      const { text, count } = parseLine(line);
      const r = await model.classify(text);
      done.push({ ...r, count, final: r.label, checked: false });
    }
    items = done;                                // the result appears once, when it is complete
    items.forEach(show);
    const flagged = items.filter((r) => r.review).length;
    say(`${items.length} classified, ${flagged} need${flagged === 1 ? "s" : ""} a human check.`
      + (all.length > MAX_LINES ? ` Only the first ${MAX_LINES} lines were used.` : ""));
  } catch (error) {
    console.error(error);
    say("Something went wrong while classifying. Reload the page and try again.");
  } finally { setBusy(false); }
});
$("lot").addEventListener("input", showVerdict);

$("open").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", async () => {
  const file = $("file").files[0];
  $("file").value = "";                          // so the same file can be opened again
  if (!file) return;
  if (file.size > MAX_FILE_BYTES) { say("That file is over 1 MB. Use a smaller one."); return; }
  const { lines, zero, unclear } = readFile(file.name, await file.text());
  if (!lines.length) { say("No defects found in that file."); return; }
  $("input").value = lines.slice(0, MAX_LINES).join("\n");
  say(`${Math.min(lines.length, MAX_LINES)} lines read from the file.`
    + (lines.length > MAX_LINES ? ` The other ${lines.length - MAX_LINES} were left out.` : "")
    + (zero ? ` ${zero} with a count of 0 left out.` : "")
    + (unclear ? ` ${unclear} had no clear count, so they count as 1.` : "") + " Check them, then press Classify.");
});

$("csv").addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob(["\ufeff" + toCsv(items)], { type: "text/csv" }));
  Object.assign(document.createElement("a"), { href: url, download: "defect-severity.csv" }).click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
});

$("print").addEventListener("click", () => {
  $("printed").textContent = `Shipment size: ${$("lot").value || "not given"} units. Printed ${new Date().toLocaleString()}.`;
  window.print();
});

try {
  const lib = await import("./classifier.js");
  for (let attempt = 1; ; attempt++) {           // a dropped connection is common on a 25 MB download
    try { await lib.load(); break; } catch (error) {
      if (attempt === 3) throw error;
      console.warn("Loading failed, trying again.", error);
      say(`The download was interrupted. Trying again (${attempt + 1} of 3)…`);
      await new Promise((done) => setTimeout(done, 1500));
    }
  }
  model = lib;
  say("Ready."); setBusy(false);
} catch (error) {
  console.error(error);
  say("The model couldn't be loaded. Check your connection and reload the page.");
}
