# Version 5, second round: the rule, written before training

The first round (more non-defects in training) labeled 81 of 100 `test_v5` examples correctly, against 73 for the
live model, but caught 13 of 20 critical defects instead of 15. It was not published.

Second round: more critical training examples, a missed critical counts double in training, and the epoch and
seed are chosen by the average of macro-F1 and critical recall on validation. The review limit can't go below 90%.

`safety` is a new test set, committed together with this file. The new model replaces the live one only if, on `safety`:

1. it catches at least as many critical defects,
2. it misses no more critical defects without a flag, and
3. it recognizes more non-defects.
