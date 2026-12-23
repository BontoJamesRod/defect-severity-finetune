// node --test tests/inspection.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { judge, mentionsHazard, parseLine, readFile, samplePlan, toCsv } from "../docs/inspection.js";

const items = (c, ma, mi) => [["critical", c], ["major", ma], ["minor", mi]]
  .filter(([, n]) => n).map(([final, count]) => ({ final, count }));

test("sample sizes at every table boundary", () => {
  for (const [lot, n] of [[281, 50], [500, 50], [501, 80], [1200, 80], [1201, 125], [3200, 125],
    [3201, 200], [10000, 200], [10001, 315], [35000, 315]]) assert.equal(samplePlan(lot).sample, n);
  for (const lot of [280, 35001, 0, -5, 600.5, NaN]) assert.equal(samplePlan(lot), null);
});
test("same verdicts as the QC Inspection Assistant", () => {
  assert.deepEqual(judge(2000, items(0, 6, 11)).failed, ["minor"]);
  assert.equal(judge(2000, items(0, 7, 10)).pass, true);
  assert.deepEqual(judge(2000, items(1, 0, 0)).failed, ["critical"]);
  assert.deepEqual(judge(2000, items(0, 8, 0)).failed, ["major"]);
});
test("non-defects never count", () => {
  assert.equal(judge(2000, [{ final: "none", count: 50 }]).pass, true);
});
test("counts in a line", () => {
  for (const line of ["loose thread x3", "3x loose thread", "x3 loose thread", "loose thread (3x)",
    "loose thread (3 pcs)", "loose thread - 3 pcs"]) assert.deepEqual(parseLine(line), { text: "loose thread", count: 3 }, line);
  assert.equal(parseLine("loose thread x0").count, 0);
});
test("sizes are not counts", () => {
  for (const line of ["3 x 5 cm hole", "hole 2 x 3", "scratch 5 x 5", "hole 3mm front", "10x zoom lens scratched",
    "2x4 stud cracked", "qty short 2 pcs"]) assert.deepEqual(parseLine(line), { text: line, count: 1 }, line);
});
test("csv files", () => {
  assert.deepEqual(readFile("a.csv", '\ufeffid,Defect,Qty\r\n1,"hole, ""big""",2\r\n2,stain,1\r\n').lines,
    ['hole, "big" x2', "stain x1"]);
  assert.deepEqual(readFile("a.csv", "No.,Defect name,Quantity\n1,hole,0\n2,stain,three\n3,tear,2\n"),
    { lines: ["stain", "tear x2"], zero: 1, unclear: 1 });
  assert.deepEqual(readFile("a.csv", "Defect code;Defect description;Severity\nA1;hole;major\n").lines, ["hole"]);
  assert.deepEqual(readFile("a.csv", "1,hole in sleeve\n2,stain\n").lines, ["hole in sleeve", "stain"]);
  assert.deepEqual(readFile("a.txt", "one\n\n two \n").lines, ["one", "two"]);
});
test("hazard words match like the Python version", () => {
  const words = ["needle*", "pin", "hi-pot", "small part*"];
  for (const t of ["Needles found", "a pin", "hi-pot ng", "small parts loose"]) assert.ok(mentionsHazard(t, words), t);
  for (const t of ["spinning", "pink shirt", "small stain"]) assert.ok(!mentionsHazard(t, words), t);
});
test("export defuses spreadsheet formulas", () => {
  assert.match(toCsv([{ text: "=1+1", count: 1, final: "minor", label: "major", confidence: 0.9 }]), /"'=1\+1"/);
});
