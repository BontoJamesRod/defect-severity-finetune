// node --test tests/inspection.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { judge, linesFromFile, parseLine, samplePlan, toCsv } from "../docs/inspection.js";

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
test("counts in a line", () => {
  assert.deepEqual(parseLine("loose thread x3"), { text: "loose thread", count: 3 });
  assert.deepEqual(parseLine("3x loose thread"), { text: "loose thread", count: 3 });
  assert.deepEqual(parseLine("hole 3mm front"), { text: "hole 3mm front", count: 1 });
});
test("csv files", () => {
  assert.deepEqual(linesFromFile("a.csv", '\ufeffid,Defect,Qty\r\n1,"hole, ""big""",2\r\n2,stain,1\r\n'),
    ['hole, "big" x2', "stain"]);
  assert.deepEqual(linesFromFile("a.txt", "one\n\n two \n"), ["one", "two"]);
});
test("export defuses spreadsheet formulas", () => {
  assert.match(toCsv([{ text: "=1+1", count: 1, final: "minor", label: "major", confidence: 0.9 }]), /"'=1\+1"/);
});
