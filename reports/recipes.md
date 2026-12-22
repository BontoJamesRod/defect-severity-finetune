# Which training recipe?

Full fine-tuning, 3 seeds each. The recipe is chosen on the two validation columns only: **+ more examples (366)**. The fresh columns are reported, never used to choose.

| Recipe | Macro-F1: val | Macro-F1: val shift | Macro-F1: fresh | Critical caught: fresh | Critical called minor: fresh (per run, of 30) |
|---|---|---|---|---|---|
| version 2 (210 examples) | 0.94 ± 0.03 | 0.87 ± 0.00 | 0.77 ± 0.01 | 74% ± 6% | 1 / 1 / 2 |
| + random shorthand | 0.96 ± 0.03 | 0.86 ± 0.01 | 0.82 ± 0.01 | 74% ± 4% | 1 / 1 / 1 |
| + more examples (366) | 0.97 ± 0.01 | 0.90 ± 0.01 | 0.84 ± 0.03 | 81% ± 2% | 0 / 0 / 2 |
| + both | 0.94 ± 0.03 | 0.89 ± 0.00 | 0.84 ± 0.02 | 79% ± 8% | 1 / 1 / 0 |
