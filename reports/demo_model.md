# Demo model

Full fine-tuning, seed 1 (best validation macro-F1: 0.95). ONNX with 8-bit weights, 25 MB. Answers below 80% confidence ask for a human check, and so do major or minor answers where the chance of critical is 5% or more. Both limits were set on validation data only.

| Set | Macro-F1 | Critical caught | Sent to review | Wrong among confident answers | Critical missed with no flag | Same label as before export |
|---|---|---|---|---|---|---|
| val | 0.98 | 15/15 | 3/45 | 0/42 | 0 | 45/45 |
| val_shift | 0.91 | 13/15 | 9/45 | 3/36 | 1 | 45/45 |
| test_notes | 0.98 | 15/15 | 2/45 | 1/43 | 0 | 45/45 |
| test_new | 0.83 | 13/15 | 10/45 | 2/35 | 1 | 44/45 |
| holdout | 0.93 | 12/15 | 5/45 | 0/40 | 0 | 45/45 |
| fresh | 0.88 | 24/30 | 19/90 | 5/71 | 1 | 90/90 |

Confident but wrong on the test sets:

- (test_notes) open seam 5cm L side → **minor** at 94%, label major
- (test_new) Visible mold growing in a jar of face cream → **major** at 94%, label critical
- (test_new) Short loose thread on the seam of a stuffed toy, seam not open → **major** at 90%, label minor
- (fresh) 2 pins still in collar after final insp → **major** at 95%, label critical
- (fresh) feet not level by hair, no wobble → **critical** at 84%, label minor
- (fresh) Trace of grease on the outside of a drill body → **major** at 91%, label minor
- (fresh) Thermos does not keep drinks hot → **critical** at 97%, label major
- (fresh) Water spots on a glass from drying → **major** at 95%, label minor
