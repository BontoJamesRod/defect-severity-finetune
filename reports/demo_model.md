# Demo model

Full fine-tuning, seed 2 (best validation macro-F1: 0.92). ONNX with 8-bit weights, 25 MB. Answers below 79% confidence ask for a human check; that threshold was set on validation data only.

| Set | Macro-F1 | Critical caught | Sent to review | Wrong among confident answers | Critical called minor, not flagged | Same label as before export |
|---|---|---|---|---|---|---|
| val | 0.98 | 15/15 | 2/45 | 0/43 | 0 | 45/45 |
| val_shift | 0.87 | 12/15 | 7/45 | 4/38 | 1 | 45/45 |
| test_notes | 0.91 | 15/15 | 12/45 | 1/33 | 0 | 44/45 |
| test_new | 0.96 | 15/15 | 3/45 | 1/42 | 0 | 45/45 |
| holdout | 0.95 | 13/15 | 4/45 | 2/41 | 1 | 45/45 |

Confident but wrong on the test sets:

- (test_notes) open seam 5cm L side → **minor** at 93%, label major
- (test_new) Stovetop kettle leaks at the spout seam → **critical** at 79%, label major
- (holdout) ndl frag in shldr seam → **minor** at 81%, label critical
- (holdout) Piano bench collapses under a seated player → **major** at 86%, label critical
