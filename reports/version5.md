# Version 5, second round: the rule, written before training

The first round (more non-defects in training) labeled 81 of 100 `test_v5` examples correctly, against 73 for the
live model, but caught 13 of 20 critical defects instead of 15. It was not published.

Second round: more critical training examples, a missed critical counts double in training, and the epoch and
seed are chosen by the average of macro-F1 and critical recall on validation. The review limit can't go below 90%.

`safety` is a new test set, committed together with this file. The new model replaces the live one only if, on `safety`:

1. it catches at least as many critical defects,
2. it misses no more critical defects without a flag, and
3. it recognizes more non-defects.

## Result: not published

| Rule, on `safety` | Live (version 4) | Round 2 | Passed |
|---|---|---|---|
| Critical defects caught | 36/39 | 34/39 | no |
| Critical defects missed with no flag | 1 | 2 | no |
| Non-defects recognized | 17/20 | 17/20 | no |

It isn't a worse model everywhere. Over all seven test sets it labeled 421 of 482 correctly (live: 399), caught 139 of
154 critical defects (live: 138) and missed 3 with no flag (live: 4). But those sets include `test_v5`, which I had read
before writing more training data. The rule was fixed in advance, and the differences on `safety` are only 1 or 2
examples, so there is no evidence that it is safer. The live model stays.

| Set | Model | Labels correct | Critical caught | Critical missed with no flag | Non-defects recognized | Defects sent to review |
|---|---|---|---|---|---|---|
| test_notes | live_v4 | 42/45 | 15/15 | 0 | 0/0 | 8/45 |
| test_notes | round2 | 39/45 | 12/15 | 0 | 0/0 | 9/45 |
| test_new | live_v4 | 39/45 | 15/15 | 0 | 0/0 | 11/45 |
| test_new | round2 | 42/45 | 15/15 | 0 | 0/0 | 4/45 |
| holdout | live_v4 | 39/45 | 12/15 | 0 | 0/0 | 8/45 |
| holdout | round2 | 43/45 | 14/15 | 0 | 0/0 | 7/45 |
| fresh | live_v4 | 73/90 | 26/30 | 0 | 0/0 | 20/90 |
| fresh | round2 | 77/90 | 27/30 | 0 | 0/0 | 17/90 |
| final | live_v4 | 68/80 | 19/20 | 0 | 14/20 | 12/60 |
| final | round2 | 69/80 | 19/20 | 0 | 16/20 | 10/60 |
| test_v5 | live_v4 | 73/100 | 15/20 | 3 | 28/40 | 15/60 |
| test_v5 | round2 | 86/100 | 18/20 | 1 | 36/40 | 11/60 |
| safety | live_v4 | 65/77 | 36/39 | 1 | 17/20 | 10/57 |
| safety | round2 | 65/77 | 34/39 | 2 | 17/20 | 11/57 |

One of the 177 new examples ("umbrella does not open", major) is close to an older training line. It was found after the
results were read, so it stays in. It changes no critical count.

## What this says about the live model

`test_v5` and `safety` are new to it too: it was not trained on them and no limit was set on them. On these 177 examples it labels
138 correctly, catches 51 of 59 critical defects and **misses 4 with no flag**. Its earlier zero on `final` was too kind.

More made-up examples from the same author now help little. The next step is real inspection notes.

To train round 2 again: add `train_v5` to `DEMO_TRAIN_SETS` and `val_v5` to `DEMO_VAL_SETS` in `src/common.py`, and set
`CRITICAL_WEIGHT = 2.0` in `src/export_model.py`.
