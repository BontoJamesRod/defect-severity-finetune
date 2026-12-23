"""Data loading and metrics shared by every approach."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "defects.csv"
RUBRIC = ROOT / "data" / "rubric.md"
LABELS = ["critical", "major", "minor"]
# The demo model has a fourth answer, for text that describes no defect ("no needle found").
# The comparison of approaches stays on the three severity levels.
DEMO_LABELS = LABELS + ["none"]
# train = version 1 and 2 examples; train_v3 = broader hazards and real shorthand.
TRAIN_SETS = ["train", "train_v3"]
# Choices (epoch, method, seed, review threshold) use VAL_SETS only.
# val = clean wording; val_shift = shorthand + unseen products, like real input.
VAL_SETS = ["val", "val_shift"]
# The first three were inspected in earlier versions, so they only show regressions.
# fresh (90 examples) was committed before any version 3 training: the fair number.
TEST_SETS = ["test_notes", "test_new", "holdout", "fresh"]
# What the demo model adds on top. final (80 examples, 20 of them not defects) was committed
# before any training on non-defects: it is the fair number for the demo.
DEMO_TRAIN_SETS = TRAIN_SETS + ["train_v4"]
DEMO_VAL_SETS = VAL_SETS + ["val_none"]
# test_v5 and safety came later. train_v5 and val_v5 belong to a version that did not pass
# its publish rule, so the live model does not use them: see reports/version5.md.
DEMO_TEST_SETS = ["final", "test_v5", "safety"]
# Hazards named in the "Critical" part of data/rubric.md, with inspector shorthand. If one is
# mentioned and the model doesn't answer critical, a person checks. A trailing * matches endings.
HAZARD_WORDS = ["needle*", "ndl*", "pin", "pins", "staple*", "blade*", "knife", "razor*", "glass", "shard*",
                "sharp*", "jagged", "burr*", "splinter*", "drawstring*", "drawcord*", "cord", "toggle*",
                "chok*", "swallow*", "small part*", "button batter*", "hipot", "hi-pot", "flashover*",
                "breakdown", "earth*", "gnd", "ground*", "insul*", "live", "wire*", "copper", "shock*", "spark*",
                "smok*", "fire*", "burn*", "melt*", "overheat*", "suffoc*", "mold*", "mould*", "toxic*", "lead",
                "collaps*", "injur*", "warning*"]
INVALID = -1   # an answer that is not one of the three labels: always wrong
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_split(*splits: str) -> tuple[list[str], np.ndarray]:
    d = pd.read_csv(DATA)
    d = d[d["split"].isin(splits)]
    return d["text"].tolist(), d["label"].map(DEMO_LABELS.index).to_numpy()


def mentions_hazard(text: str) -> bool:
    words = "|".join(re.escape(w).replace(r"\*", r"\w*") for w in HAZARD_WORDS)
    return re.search(rf"(?<![a-z])(?:{words})(?![a-z])", text.lower()) is not None


def metrics(y_true, y_pred, n_labels: int = 3) -> dict:
    """macro-F1 treats the three classes equally. Critical recall gets its own
    number: calling a critical defect 'minor' is the one mistake that can hurt someone."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    crit = LABELS.index("critical")
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=range(n_labels)),
        "critical_recall": recall_score(y_true == crit, y_pred == crit),
        "critical_as_minor": int(((y_true == crit) & (y_pred == LABELS.index("minor"))).sum()),
        "confusion": confusion_matrix(y_true, y_pred, labels=range(n_labels)),
    }
