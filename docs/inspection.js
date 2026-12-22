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
  for (const r of items) counts[r.final] += r.count;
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

// "x3 loose thread" or "loose thread x3" means three pieces with that defect.
export function parseLine(line) {
  const text = line.trim();
  const m = text.match(/^(?:x\s?(\d{1,4})|(\d{1,4})\s?x)\s+(\S.*)$/i) || null;
  if (m) return withCount(m[3], m[1] ?? m[2]);
  const end = text.match(/^(.*\S)\s+(?:x\s?(\d{1,4})|(\d{1,4})\s?x)$/i);
  if (end) return withCount(end[1], end[2] ?? end[3]);
  return { text, count: 1 };
}
function withCount(text, n) {
  return { text, count: Math.max(1, Number(n)) };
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

const TEXT_HEADERS = ["defect", "description", "defect description", "text", "finding", "remarks"];
const COUNT_HEADERS = ["count", "qty", "quantity", "found"];

// A file becomes lines for the text box, so the user sees exactly what will be read.
export function linesFromFile(name, source) {
  if (!/\.csv$/i.test(name)) {
    return source.replace(/^\ufeff/, "").split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
  }
  const rows = parseCsv(source);
  if (!rows.length) return [];
  const header = rows[0].map((h) => h.trim().toLowerCase());
  const textColumn = header.findIndex((h) => TEXT_HEADERS.includes(h));
  const countColumn = header.findIndex((h) => COUNT_HEADERS.includes(h));
  const body = textColumn >= 0 ? rows.slice(1) : rows;
  return body.map((r) => {
    const text = (r[Math.max(0, textColumn)] ?? "").replace(/\s+/g, " ").trim();
    const count = textColumn >= 0 && countColumn >= 0 ? Number(r[countColumn]) : 1;
    return text && Number.isInteger(count) && count > 1 && count <= MAX_COUNT ? `${text} x${count}` : text;
  }).filter(Boolean);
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
