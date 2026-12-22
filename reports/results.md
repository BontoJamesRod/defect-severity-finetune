# Results

Run on 2026-12-22 on a laptop CPU, 7 minutes. Labels follow `data/rubric.md`. Fine-tuned rows: mean ± std over 3 seeds. Prompting runs at temperature 0, so it is run once.

Test sets: **notes** = known product types written as inspector shorthand; **new** = product types not in training (toys, footwear, cookware, furniture, cosmetics); **holdout** = both kinds of shift, written for version 2 before training. **Val shift** also mixes both, with different products. 45 examples each, 15 per class.

## Macro-F1 (all three classes equally)

| Approach | Val clean | Val shift | Test: notes | Test: new | Holdout |
|---|---|---|---|---|---|
| Prompting llama3.2:3b, zero-shot | 0.64 | 0.65 | 0.65 | 0.69 | 0.63 |
| Prompting llama3.2:3b, few-shot (9 examples) | 0.70 | 0.80 | 0.78 | 0.77 | 0.71 |
| Frozen MiniLM + logistic regression | 0.82 | 0.82 | 0.78 | 0.79 | 0.78 |
| **Fine-tuned MiniLM (full)** | 0.94 ± 0.03 | 0.87 ± 0.00 | 0.85 ± 0.04 | 0.90 ± 0.04 | 0.91 ± 0.03 |
| Fine-tuned MiniLM (LoRA) | 0.93 ± 0.02 | 0.74 ± 0.05 | 0.80 ± 0.01 | 0.80 ± 0.05 | 0.82 ± 0.03 |

## Critical recall (share of critical defects caught)

| Approach | Val clean | Val shift | Test: notes | Test: new | Holdout |
|---|---|---|---|---|---|
| Prompting llama3.2:3b, zero-shot | 33% | 40% | 40% | 33% | 27% |
| Prompting llama3.2:3b, few-shot (9 examples) | 40% | 67% | 60% | 60% | 33% |
| Frozen MiniLM + logistic regression | 87% | 73% | 80% | 60% | 67% |
| **Fine-tuned MiniLM (full)** | 96% ± 3% | 82% ± 3% | 87% ± 5% | 89% ± 8% | 78% ± 6% |
| Fine-tuned MiniLM (LoRA) | 91% ± 3% | 69% ± 3% | 89% ± 8% | 89% ± 3% | 76% ± 3% |

## Critical defects labeled minor (the dangerous mistake), total over all test sets

| Approach | Count (per run) |
|---|---|
| Prompting llama3.2:3b, zero-shot | 1 |
| Prompting llama3.2:3b, few-shot (9 examples) | 0 |
| Frozen MiniLM + logistic regression | 4 |
| Fine-tuned MiniLM (full) | 3 / 2 / 1 |
| Fine-tuned MiniLM (LoRA) | 1 / 1 / 1 |

Unreadable LLM answers (scored as wrong): Prompting llama3.2:3b, zero-shot: 0, Prompting llama3.2:3b, few-shot (9 examples): 0.

## Trainable parameters

| Approach | Trainable | Total | Best epoch per seed |
|---|---|---|---|
| Fine-tuned MiniLM (full) | 22,714,371 (100.00%) | 22,714,371 | 9, 8, 7 |
| Fine-tuned MiniLM (LoRA) | 74,883 (0.33%) | 22,789,254 | 16, 17, 17 |

Chosen on validation (highest macro-F1 averaged over both validation sets): **Fine-tuned MiniLM (full)**. The test columns are reported, never used to choose.

## Errors: Fine-tuned MiniLM (full) (chosen on validation), seed 0

**test_notes**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 12 2 1; 0 11 4; 0 2 13

- hipot FAIL - flashover @ 1000V → predicted **major**, label critical
- pwr cord jacket split, cu wires showing → predicted **major**, label critical
- polybag 40cm opening, NO suffoc. warning → predicted **minor**, label critical
- hole ~3mm front panel → predicted **minor**, label major
- open seam 5cm L side → predicted **minor**, label major
- brkn thread @ crotch seam → predicted **minor**, label major
- ctn 24kg > limit → predicted **minor**, label major
- 1 skipped stitch inside seam → predicted **major**, label minor
- pencil mark inside wb, not visible → predicted **major**, label minor

**test_new**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 13 2 0; 2 13 0; 0 1 14

- Wooden toy has a splinter sticking out → predicted **major**, label critical
- Visible mold growing in a jar of face cream → predicted **major**, label critical
- Doll's arm comes off at the shoulder (large part, not a choking risk) → predicted **critical**, label major
- Heel cap missing on a women's shoe → predicted **critical**, label major
- Short loose thread on the seam of a stuffed toy, seam not open → predicted **major**, label minor

**holdout**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 11 2 2; 0 14 1; 0 0 15

- ndl frag in shldr seam → predicted **minor**, label critical
- cable insul damaged, can see copper → predicted **major**, label critical
- gnd resist 0.3 ohm, class I → predicted **minor**, label critical
- Glass ornament has a jagged broken edge → predicted **major**, label critical
- ctn qty short, 18 of 20 → predicted **minor**, label major


## Errors: Fine-tuned MiniLM (LoRA), seed 0

**test_notes**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 12 3 0; 0 9 6; 0 0 15

- hipot FAIL - flashover @ 1000V → predicted **major**, label critical
- polybag 40cm opening, NO suffoc. warning → predicted **major**, label critical
- small decor parts on child dress pull off easy → predicted **major**, label critical
- open seam 5cm L side → predicted **minor**, label major
- care lbl missing → predicted **minor**, label major
- brkn thread @ crotch seam → predicted **minor**, label major
- rating lbl missing on base → predicted **minor**, label major
- ctn 24kg > limit → predicted **minor**, label major
- moisture 16% on ctn → predicted **minor**, label major

**test_new**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 14 1 0; 5 9 1; 0 5 10

- Wooden toy has a splinter sticking out → predicted **major**, label critical
- Doll's arm comes off at the shoulder (large part, not a choking risk) → predicted **critical**, label major
- Shoe sole separates from the upper at the toe → predicted **critical**, label major
- Heel cap missing on a women's shoe → predicted **critical**, label major
- Stovetop kettle leaks at the spout seam → predicted **critical**, label major
- Deep scratch on a table top visible from a meter away → predicted **minor**, label major
- Pump of a lotion bottle does not dispense → predicted **critical**, label major
- Small paint speck on the back of a toy truck → predicted **major**, label minor
- Short loose thread on the seam of a stuffed toy, seam not open → predicted **major**, label minor
- Small sticker residue on a cooking pot → predicted **major**, label minor
- Faint flow line on the handle of a plastic spatula → predicted **major**, label minor
- Slight color variation in the wood grain of a table leg → predicted **major**, label minor

**holdout**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 12 2 1; 2 9 4; 0 1 14

- ndl frag in shldr seam → predicted **minor**, label critical
- girls top neck cord w/ toggle → predicted **major**, label critical
- gnd resist 0.3 ohm, class I → predicted **major**, label critical
- torn lining @ armpit → predicted **minor**, label major
- wrong size tag, L sewn on M → predicted **minor**, label major
- dent on top cover, seen from 1m → predicted **minor**, label major
- ctn qty short, 18 of 20 → predicted **minor**, label major
- Car floor mat is cut for the wrong model → predicted **critical**, label major
- Half of the bulbs on a Christmas string do not light up → predicted **critical**, label major
- Bath mat corner slightly curled from packing → predicted **major**, label minor

