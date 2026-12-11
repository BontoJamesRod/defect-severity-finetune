# Results

Run on 2026-12-12 on a laptop CPU, 5 minutes. Labels follow `data/rubric.md`. Fine-tuned rows: mean ± std over 3 seeds. Prompting runs at temperature 0, so it is run once.

Test sets: **notes** = known product types written as inspector shorthand; **new** = product types not in training (toys, footwear, cookware, furniture, cosmetics). 45 examples each, 15 per class.

## Macro-F1 (all three classes equally)

| Approach | Validation | Test: notes | Test: new |
|---|---|---|---|
| Prompting llama3.2:3b, zero-shot | 0.64 | 0.65 | 0.69 |
| Prompting llama3.2:3b, few-shot (9 examples) | 0.70 | 0.78 | 0.77 |
| Frozen MiniLM + logistic regression | 0.82 | 0.78 | 0.79 |
| Fine-tuned MiniLM (full) | 0.95 ± 0.02 | 0.87 ± 0.02 | 0.91 ± 0.03 |
| **Fine-tuned MiniLM (LoRA)** | 0.96 ± 0.00 | 0.72 ± 0.14 | 0.80 ± 0.04 |

## Critical recall (share of critical defects caught)

| Approach | Validation | Test: notes | Test: new |
|---|---|---|---|
| Prompting llama3.2:3b, zero-shot | 33% | 40% | 33% |
| Prompting llama3.2:3b, few-shot (9 examples) | 40% | 60% | 60% |
| Frozen MiniLM + logistic regression | 87% | 80% | 60% |
| Fine-tuned MiniLM (full) | 96% ± 3% | 93% ± 0% | 98% ± 3% |
| **Fine-tuned MiniLM (LoRA)** | 93% ± 0% | 76% ± 26% | 80% ± 5% |

## Critical defects labeled minor (the dangerous mistake), total over both test sets

| Approach | Count (per run) |
|---|---|
| Prompting llama3.2:3b, zero-shot | 1 |
| Prompting llama3.2:3b, few-shot (9 examples) | 0 |
| Frozen MiniLM + logistic regression | 2 |
| Fine-tuned MiniLM (full) | 0 / 0 / 0 |
| Fine-tuned MiniLM (LoRA) | 0 / 0 / 0 |

## Trainable parameters

| Approach | Trainable | Total | Best epoch per seed |
|---|---|---|---|
| Fine-tuned MiniLM (full) | 22,714,371 (100.00%) | 22,714,371 | 7, 5, 7 |
| Fine-tuned MiniLM (LoRA) | 74,883 (0.33%) | 22,789,254 | 19, 25, 22 |

Chosen on validation (highest mean validation macro-F1): **Fine-tuned MiniLM (LoRA)**. The test columns are reported, never used to choose.

## Errors: Fine-tuned MiniLM (full), seed 0

**test_notes**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 14 1 0; 0 12 3; 0 2 13

- hipot FAIL - flashover @ 1000V → predicted **major**, label critical
- hole ~3mm front panel → predicted **minor**, label major
- open seam 5cm L side → predicted **minor**, label major
- brkn thread @ crotch seam → predicted **minor**, label major
- 1 skipped stitch inside seam → predicted **major**, label minor
- pencil mark inside wb, not visible → predicted **major**, label minor

**test_new**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 14 1 0; 4 11 0; 0 0 15

- Visible mold growing in a jar of face cream → predicted **major**, label critical
- Doll's arm comes off at the shoulder (large part, not a choking risk) → predicted **critical**, label major
- Heel cap missing on a women's shoe → predicted **critical**, label major
- Non-stick coating peeling inside a frying pan → predicted **critical**, label major
- Stovetop kettle leaks at the spout seam → predicted **critical**, label major


## Errors: Fine-tuned MiniLM (LoRA) (chosen on validation), seed 0

**test_notes**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 6 9 0; 0 4 11; 0 0 15

- btn came off baby onesie on pull tst (90N) → predicted **major**, label critical
- hipot FAIL - flashover @ 1000V → predicted **major**, label critical
- earth cont. 0.5 ohm, class I iron → predicted **major**, label critical
- pwr cord jacket split, cu wires showing → predicted **major**, label critical
- kettle no auto shut-off, kept boiling 2 min → predicted **major**, label critical
- polybag 40cm opening, NO suffoc. warning → predicted **major**, label critical
- heater handle 70C in normal use!! → predicted **major**, label critical
- staple inside infant sleeve → predicted **major**, label critical
- small decor parts on child dress pull off easy → predicted **major**, label critical
- open seam 5cm L side → predicted **minor**, label major
- size lbl says S, measures M → predicted **minor**, label major
- care lbl missing → predicted **minor**, label major
- shading btw sleeve & body - obvious → predicted **minor**, label major
- zip jams, wont close → predicted **minor**, label major
- brkn thread @ crotch seam → predicted **minor**, label major
- UK plug on EU order → predicted **minor**, label major
- rating lbl missing on base → predicted **minor**, label major
- ctn 24kg > limit → predicted **minor**, label major
- barcode no scan 3/10 → predicted **minor**, label major
- moisture 16% on ctn → predicted **minor**, label major

**test_new**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 11 4 0; 3 11 1; 0 4 11

- Plush toy eye comes off easily and fits in the small-parts cylinder → predicted **major**, label critical
- Wooden toy has a splinter sticking out → predicted **major**, label critical
- Nail tip pokes through the insole of a shoe → predicted **major**, label critical
- Visible mold growing in a jar of face cream → predicted **major**, label critical
- Doll's arm comes off at the shoulder (large part, not a choking risk) → predicted **critical**, label major
- Shoe sole separates from the upper at the toe → predicted **critical**, label major
- Stovetop kettle leaks at the spout seam → predicted **critical**, label major
- Deep scratch on a table top visible from a meter away → predicted **minor**, label major
- Small paint speck on the back of a toy truck → predicted **major**, label minor
- Short loose thread on the seam of a stuffed toy, seam not open → predicted **major**, label minor
- Faint flow line on the handle of a plastic spatula → predicted **major**, label minor
- Slight color variation in the wood grain of a table leg → predicted **major**, label minor

