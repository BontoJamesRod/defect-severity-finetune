"""Offline checks on the dataset and metrics (no model needed).

    python tests/test_data.py
"""
import difflib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import DATA, LABELS, load_split, metrics  # noqa: E402

d = pd.read_csv(DATA)


def test_only_known_labels_and_splits():
    assert set(d["label"]) == set(LABELS)
    assert set(d["split"]) == {"train", "val", "test_notes", "test_new"}


def test_eval_sets_are_balanced():
    for split in ["val", "test_notes", "test_new"]:
        assert d[d.split == split]["label"].value_counts().tolist() == [15, 15, 15], split


def test_no_duplicate_texts():
    assert not d["text"].str.lower().str.strip().duplicated().any()


def test_test_sets_have_no_near_copies_of_training():
    train = d[d.split == "train"]["text"].str.lower().tolist()
    for split in ["test_notes", "test_new"]:
        for t in d[d.split == split]["text"].str.lower():
            best = max(difflib.SequenceMatcher(None, t, x).ratio() for x in train)
            assert best < 0.85, (split, t)


def test_new_products_never_appear_in_training():
    new = set(d[d.split == "test_new"]["product"])
    assert not new & set(d[d.split.isin(["train", "val"])]["product"])


def test_load_split_maps_labels():
    texts, y = load_split("val")
    assert len(texts) == len(y) == 45 and set(y) == {0, 1, 2}


def test_metrics_flags_critical_called_minor():
    c, ma, mi = (LABELS.index(x) for x in ["critical", "major", "minor"])
    m = metrics([c, c, ma, mi], [mi, c, ma, mi])
    assert m["critical_as_minor"] == 1
    assert m["critical_recall"] == 0.5
    assert m["accuracy"] == 0.75


def test_perfect_predictions():
    y = np.array([0, 1, 2, 0])
    m = metrics(y, y)
    assert m["macro_f1"] == 1.0 and m["critical_recall"] == 1.0


if __name__ == "__main__":
    tests = [f for n, f in dict(globals()).items() if n.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)}/{len(tests)} tests passed")
