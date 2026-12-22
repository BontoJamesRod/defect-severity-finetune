"""Data loading and metrics shared by every approach."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "defects.csv"
RUBRIC = ROOT / "data" / "rubric.md"
LABELS = ["critical", "major", "minor"]
# Choices (epoch, method, seed, review threshold) use VAL_SETS only.
# val = clean wording; val_shift = shorthand + unseen products, like real input.
VAL_SETS = ["val", "val_shift"]
# test_notes/test_new were already inspected in version 1. holdout was written for
# version 2, before any version 2 model was trained, and is only reported.
TEST_SETS = ["test_notes", "test_new", "holdout"]
INVALID = -1   # an answer that is not one of the three labels: always wrong
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_split(*splits: str) -> tuple[list[str], np.ndarray]:
    d = pd.read_csv(DATA)
    d = d[d["split"].isin(splits)]
    return d["text"].tolist(), d["label"].map(LABELS.index).to_numpy()


def metrics(y_true, y_pred) -> dict:
    """macro-F1 treats the three classes equally. Critical recall gets its own
    number: calling a critical defect 'minor' is the one mistake that can hurt someone."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    crit = LABELS.index("critical")
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=range(3)),
        "critical_recall": recall_score(y_true == crit, y_pred == crit),
        "critical_as_minor": int(((y_true == crit) & (y_pred == LABELS.index("minor"))).sum()),
        "confusion": confusion_matrix(y_true, y_pred, labels=range(3)),
    }
