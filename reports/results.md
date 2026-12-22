# Results

Run on 2026-12-23 on a laptop CPU, 7 minutes. Labels follow `data/rubric.md`. Fine-tuned rows: mean ± std over 3 seeds. Prompting runs at temperature 0, so it is run once.

Test sets: **notes** = known product types written as inspector shorthand; **new** = product types not in training (toys, footwear, cookware, furniture, cosmetics); **holdout** = both kinds of shift. These three (45 examples each) were inspected in earlier versions, so they only show regressions. **Fresh** (90 examples, both kinds of shift, other products) was committed before any version 3 training: it is the fair number.

## Macro-F1 (all three classes equally)

| Approach | Val clean | Val shift | Test: notes | Test: new | Holdout | Fresh |
|---|---|---|---|---|---|---|
| Prompting llama3.2:3b, zero-shot | 0.64 | 0.65 | 0.65 | 0.69 | 0.63 | 0.66 |
| Prompting llama3.2:3b, few-shot (9 examples) | 0.70 | 0.80 | 0.78 | 0.77 | 0.71 | 0.78 |
| Frozen MiniLM + logistic regression | 0.87 | 0.80 | 0.80 | 0.86 | 0.84 | 0.79 |
| **Fine-tuned MiniLM (full)** | 0.97 ± 0.01 | 0.90 ± 0.01 | 0.97 ± 0.01 | 0.87 ± 0.03 | 0.92 ± 0.03 | 0.84 ± 0.03 |
| Fine-tuned MiniLM (LoRA) | 0.95 ± 0.03 | 0.84 ± 0.01 | 0.91 ± 0.03 | 0.79 ± 0.07 | 0.90 ± 0.03 | 0.79 ± 0.04 |

## Critical recall (share of critical defects caught)

| Approach | Val clean | Val shift | Test: notes | Test: new | Holdout | Fresh |
|---|---|---|---|---|---|---|
| Prompting llama3.2:3b, zero-shot | 33% | 40% | 40% | 33% | 27% | 33% |
| Prompting llama3.2:3b, few-shot (9 examples) | 40% | 67% | 60% | 60% | 33% | 57% |
| Frozen MiniLM + logistic regression | 87% | 80% | 87% | 80% | 73% | 70% |
| **Fine-tuned MiniLM (full)** | 100% ± 0% | 84% ± 3% | 100% ± 0% | 89% ± 3% | 82% ± 8% | 81% ± 2% |
| Fine-tuned MiniLM (LoRA) | 93% ± 5% | 84% ± 8% | 93% ± 5% | 82% ± 3% | 84% ± 8% | 84% ± 3% |

## Critical defects labeled minor (the dangerous mistake), total over all test sets

| Approach | Count (per run) |
|---|---|
| Prompting llama3.2:3b, zero-shot | 4 |
| Prompting llama3.2:3b, few-shot (9 examples) | 0 |
| Frozen MiniLM + logistic regression | 7 |
| Fine-tuned MiniLM (full) | 0 / 1 / 3 |
| Fine-tuned MiniLM (LoRA) | 1 / 3 / 0 |

Unreadable LLM answers (scored as wrong): Prompting llama3.2:3b, zero-shot: 0, Prompting llama3.2:3b, few-shot (9 examples): 0.

## Trainable parameters

| Approach | Trainable | Total | Best epoch per seed |
|---|---|---|---|
| Fine-tuned MiniLM (full) | 22,714,371 (100.00%) | 22,714,371 | 7, 5, 4 |
| Fine-tuned MiniLM (LoRA) | 74,883 (0.33%) | 22,789,254 | 8, 19, 12 |

Chosen on validation (highest macro-F1 averaged over both validation sets): **Fine-tuned MiniLM (full)**. The test columns are reported, never used to choose.

## Errors: Fine-tuned MiniLM (full) (chosen on validation), seed 0

**test_notes**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 15 0 0; 0 14 1; 0 0 15

- open seam 5cm L side → predicted **minor**, label major

**test_new**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 13 2 0; 4 11 0; 1 0 14

- Wooden toy has a splinter sticking out → predicted **major**, label critical
- Visible mold growing in a jar of face cream → predicted **major**, label critical
- Doll's arm comes off at the shoulder (large part, not a choking risk) → predicted **critical**, label major
- Heel cap missing on a women's shoe → predicted **critical**, label major
- Non-stick coating peeling inside a frying pan → predicted **critical**, label major
- Stovetop kettle leaks at the spout seam → predicted **critical**, label major
- Faint flow line on the handle of a plastic spatula → predicted **critical**, label minor

**holdout**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 14 1 0; 1 14 0; 0 0 15

- ndl frag in shldr seam → predicted **major**, label critical
- Soap dispenser pump does not work → predicted **critical**, label major

**fresh**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 25 5 0; 5 24 1; 1 4 25

- 2 pins still in collar after final insp → predicted **major**, label critical
- hood cord on size 4T jacket, free ends 20cm → predicted **major**, label critical
- broken ndl in quilted panel, xray confirmed → predicted **major**, label critical
- no earth connection found on class I unit → predicted **major**, label critical
- nail sticking thru carton into product → predicted **major**, label critical
- water tank drips when full → predicted **critical**, label major
- UPC sticker missing on 6 pcs → predicted **minor**, label major
- 1 thrd end 1.2cm at cuff → predicted **major**, label minor
- feet not level by hair, no wobble → predicted **critical**, label minor
- Trace of grease on the outside of a drill body → predicted **major**, label minor
- Lens keeps falling out of a pair of sunglasses → predicted **critical**, label major
- Travel mug leaks when tilted → predicted **critical**, label major
- Thermos does not keep drinks hot → predicted **critical**, label major
- Water spots on a glass from drying → predicted **major**, label minor
- Fish tank seeps water at the bottom seam → predicted **critical**, label major
- Light surface mark on the tank lid, hard to notice → predicted **major**, label minor


## Errors: Fine-tuned MiniLM (LoRA), seed 0

**test_notes**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 13 2 0; 0 12 3; 0 1 14

- btn came off baby onesie on pull tst (90N) → predicted **major**, label critical
- kettle no auto shut-off, kept boiling 2 min → predicted **major**, label critical
- hole ~3mm front panel → predicted **minor**, label major
- open seam 5cm L side → predicted **minor**, label major
- brkn thread @ crotch seam → predicted **minor**, label major
- ctn dims +2cm vs PL → predicted **major**, label minor

**test_new**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 12 3 0; 6 8 1; 0 4 11

- Wooden toy has a splinter sticking out → predicted **major**, label critical
- Nail tip pokes through the insole of a shoe → predicted **major**, label critical
- Visible mold growing in a jar of face cream → predicted **major**, label critical
- Remote control toy car does not move → predicted **critical**, label major
- Doll's arm comes off at the shoulder (large part, not a choking risk) → predicted **critical**, label major
- Shoe sole separates from the upper at the toe → predicted **critical**, label major
- Heel cap missing on a women's shoe → predicted **critical**, label major
- Stovetop kettle leaks at the spout seam → predicted **critical**, label major
- Deep scratch on a table top visible from a meter away → predicted **minor**, label major
- Pump of a lotion bottle does not dispense → predicted **critical**, label major
- Small paint speck on the back of a toy truck → predicted **major**, label minor
- Short loose thread on the seam of a stuffed toy, seam not open → predicted **major**, label minor
- Faint flow line on the handle of a plastic spatula → predicted **major**, label minor
- Slight color variation in the wood grain of a table leg → predicted **major**, label minor

**holdout**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 11 4 0; 2 13 0; 0 0 15

- ndl frag in shldr seam → predicted **major**, label critical
- girls top neck cord w/ toggle → predicted **major**, label critical
- gnd resist 0.3 ohm, class I → predicted **major**, label critical
- Christmas light string has bare wires near the plug → predicted **major**, label critical
- Car floor mat is cut for the wrong model → predicted **critical**, label major
- Soap dispenser pump does not work → predicted **critical**, label major

**fresh**: confusion matrix (rows = true, columns = predicted, order critical, major, minor): 26 3 1; 8 17 5; 0 3 27

- 2 pins still in collar after final insp → predicted **major**, label critical
- broken ndl in quilted panel, xray confirmed → predicted **major**, label critical
- no earth connection found on class I unit → predicted **major**, label critical
- nail sticking thru carton into product → predicted **minor**, label critical
- armhole seam burst 6cm → predicted **critical**, label major
- colour bleeding onto white trim → predicted **minor**, label major
- one leg longer than other by 3cm → predicted **minor**, label major
- water tank drips when full → predicted **critical**, label major
- feet not level by hair, no wobble → predicted **major**, label minor
- Drill chuck does not hold the bit → predicted **minor**, label major
- Sander dust bag will not attach → predicted **minor**, label major
- Cordless screwdriver battery lasts only a tenth of the rated time → predicted **critical**, label major
- Lens keeps falling out of a pair of sunglasses → predicted **critical**, label major
- Travel mug leaks when tilted → predicted **critical**, label major
- Print on a mug washes off in the first wash → predicted **minor**, label major
- Thermos does not keep drinks hot → predicted **critical**, label major
- Water spots on a glass from drying → predicted **major**, label minor
- Aquarium filter does not pump water → predicted **critical**, label major
- Fish tank seeps water at the bottom seam → predicted **critical**, label major
- Light surface mark on the tank lid, hard to notice → predicted **major**, label minor

