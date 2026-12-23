// Rules and file handling. No page and no model here, so Node can test it.

// General Inspection Level II, default AQLs: critical 0, major 2.5, minor 4.0.
// Same table as src/tools.py in the QC Inspection Assistant. Lots outside it are
// refused, never guessed. [lowest lot, highest lot, sample, major accept, minor accept]
const AQL_TABLE = [
  [281, 500, 50, 3, 5],
  [501, 1200, 80, 5, 7],
  [1201, 3200, 125, 7, 10],
  [3201, 10000, 200, 10, 14],
  [10001, 35000, 315, 14, 21],
];
export const LEVELS = ["critical", "major", "minor"];
export const MAX_COUNT = 9999;

export function samplePlan(lotSize) {
  if (!Number.isInteger(lotSize)) return null;
  const row = AQL_TABLE.find(([low, high]) => lotSize >= low && lotSize <= high);
  return row ? { sample: row[2], accept: { critical: 0, major: row[3], minor: row[4] } } : null;
}

export function countBySeverity(items) {
  const counts = { critical: 0, major: 0, minor: 0 };
  for (const r of items) if (r.final in counts) counts[r.final] += r.count;   // "none" adds nothing
  return counts;
}

// PASS or FAIL, and whether a person still has to look at something first.
export function judge(lotSize, items) {
  const plan = samplePlan(lotSize);
  if (!plan) return null;
  const counts = countBySeverity(items);
  const failed = LEVELS.filter((l) => counts[l] > plan.accept[l]);
  const unchecked = items.filter((r) => r.review && !r.checked).length;
  return { ...plan, counts, failed, unchecked, pass: failed.length === 0 };
}

// Hazard words come from settings.json. A trailing * matches endings: "sharp*" finds "sharply".
export function mentionsHazard(text, words) {
  const pattern = words.map((w) => w.replace(/[.+?^${}()|[\]\\]/g, "\\$&").replace("*", "\\w*")).join("|");
  return new RegExp(`(?<![a-z])(?:${pattern})(?![a-z])`).test(text.toLowerCase());
}

// "x3 loose thread", "loose thread x3", "loose thread (3 pcs)": three pieces with that defect.
// Sizes such as "3 x 5 cm hole" and "10x zoom lens" are left alone. A count of 0 stays 0: none found.
const N = "(\\d{1,4})";
const COUNT_FIRST = new RegExp(`^(?:x\\s?${N}|${N}\\s?x)\\s+(?!\\d|zoom|optical|digital|magnif)(\\S.*)$`, "i");
const COUNT_LAST = new RegExp(`^(.*[^\\d\\s])\\s+(?:x\\s?${N}|${N}\\s?x)$`, "i");
const COUNT_BRACKETS = new RegExp(`^(.*\\S)\\s*(?:\\(\\s*|-\\s+)(?:x\\s?${N}|${N}\\s?(?:x|pcs|pieces|units))\\s*\\)?$`, "i");

export function parseLine(line) {
  const text = line.trim();
  const first = text.match(COUNT_FIRST);
  if (first) return { text: first[3], count: Number(first[1] ?? first[2]) };
  const last = text.match(COUNT_LAST) ?? text.match(COUNT_BRACKETS);
  if (last) return { text: last[1], count: Number(last[2] ?? last[3]) };
  return { text, count: 1 };
}

// Small CSV reader: quoted cells, doubled quotes, commas and line breaks inside quotes.
export function parseCsv(source) {
  const text = source.replace(/^\ufeff/, "");
  const firstLine = text.split(/\r?\n/, 1)[0];
  const separator = [",", ";", "\t"].sort((a, b) => firstLine.split(b).length - firstLine.split(a).length)[0];
  const rows = [];
  let row = [], cell = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c !== '"') cell += c;
      else if (text[i + 1] === '"') { cell += '"'; i++; }
      else quoted = false;
    } else if (c === '"' && cell === "") quoted = true;
    else if (c === separator) { row.push(cell); cell = ""; }
    else if (c === "\n") { row.push(cell.replace(/\r$/, "")); rows.push(row); row = []; cell = ""; }
    else cell += c;
  }
  if (cell || row.length) { row.push(cell.replace(/\r$/, "")); rows.push(row); }
  return rows.filter((r) => r.some((c) => c.trim()));
}

const TEXT_HEADER = /defect|descri|finding|remark|issue|comment|^text$/i;
const NOT_TEXT_HEADER = /code|type|level|severity|class|\bid\b|\bno\b|number|count|qty|quantity/i;
const COUNT_HEADER = /^(count|qty|quantity|pcs|pieces)\b|\b(count|qty|quantity)$/i;

// A file becomes lines for the text box, so the user sees exactly what will be read.
// zero = rows with a count of 0, left out. unclear = rows whose count isn't a whole number, read as 1.
export function readFile(name, source) {
  if (!/\.csv$/i.test(name)) {
    const lines = source.replace(/^\ufeff/, "").split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    return { lines, zero: 0, unclear: 0 };
  }
  const rows = parseCsv(source);
  const header = (rows[0] ?? []).map((h) => h.trim());
  let column = header.findIndex((h) => TEXT_HEADER.test(h) && !NOT_TEXT_HEADER.test(h));
  const hasHeader = column >= 0;
  const countColumn = hasHeader ? header.findIndex((h, i) => i !== column && COUNT_HEADER.test(h)) : -1;
  if (!hasHeader) {                            // no known heading: use the column with the most text
    const size = (i) => rows.reduce((n, r) => n + (r[i] ?? "").replace(/[^\p{L}]/gu, "").length, 0);
    column = header.reduce((best, _, i) => (size(i) > size(best) ? i : best), 0);
  }
  const result = { lines: [], zero: 0, unclear: 0 };
  for (const r of hasHeader ? rows.slice(1) : rows) {
    const text = (r[column] ?? "").replace(/\s+/g, " ").trim();
    if (!text) continue;
    const written = countColumn < 0 ? "" : (r[countColumn] ?? "").trim();
    const count = written === "" ? null : Number(written);
    if (count === 0) { result.zero++; continue; }
    const valid = count !== null && Number.isInteger(count) && count > 0 && count <= MAX_COUNT;
    if (count !== null && !valid) result.unclear++;
    result.lines.push(valid ? `${text} x${count}` : text);
  }
  return result;
}

// Quote every cell, and defuse cells a spreadsheet would run as a formula.
export function toCsv(items) {
  const cell = (v) => {
    const s = String(v);
    return `"${(/^[=+\-@\t\r]/.test(s) ? "'" + s : s).replaceAll('"', '""')}"`;
  };
  const yes = (v) => (v ? "yes" : "no");
  const rows = items.map((r) => [r.text, r.count, r.final, r.label, r.confidence.toFixed(2),
    yes(r.review), yes(r.checked), yes(r.final !== r.label)]);
  return [["defect", "count", "severity", "model_severity", "model_confidence", "needs_human_check",
    "checked_by_person", "corrected"], ...rows].map((row) => row.map(cell).join(",")).join("\r\n") + "\r\n";
}
