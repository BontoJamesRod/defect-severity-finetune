"""Offline checks on the dataset and metrics (no model needed).

    python tests/test_data.py
"""
import difflib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from baselines import parse_label  # noqa: E402
from common import (DATA, DEMO_LABELS, HAZARD_WORDS, INVALID, LABELS, load_split,  # noqa: E402
                    mentions_hazard, metrics)  # noqa: E402

d = pd.read_csv(DATA)
# Found after test_v5 had been read. A frozen test set is not edited, so it is listed instead.
KNOWN_NEAR_COPIES = {"umbrella does not open"}


def test_only_known_labels_and_splits():
    assert set(d["label"]) == set(DEMO_LABELS)
    assert set(d[d.label == "none"]["split"]) == {"train_v4", "val_none", "final", "train_v5", "val_v5",
                                                    "test_v5", "safety"}
    assert set(d["split"]) == {"train", "train_v3", "val", "val_shift", "test_notes", "test_new", "holdout", "fresh",
                               "train_v4", "val_none", "final", "train_v5", "val_v5", "test_v5", "safety"}


def test_eval_sets_are_balanced():
    for split in ["val", "val_shift", "test_notes", "test_new", "holdout"]:
        assert d[d.split == split]["label"].value_counts().tolist() == [15, 15, 15], split
    assert d[d.split == "fresh"]["label"].value_counts().tolist() == [30, 30, 30]
    assert d[d.split == "final"]["label"].value_counts().tolist() == [20, 20, 20, 20]


def test_no_duplicate_texts():
    assert not d["text"].str.lower().str.strip().duplicated().any()


def test_test_sets_have_no_near_copies_of_training():
    train = d[d.split.str.startswith("train")]["text"].str.lower().tolist()
    for split in ["val_shift", "test_notes", "test_new", "holdout", "fresh", "final", "test_v5", "safety"]:
        for t in d[d.split == split]["text"].str.lower():
            best = max(difflib.SequenceMatcher(None, t, x).ratio() for x in train)
            assert best < 0.85 or t in KNOWN_NEAR_COPIES, (split, t)


def test_new_products_never_appear_in_training():
    new = set(d[d.split == "test_new"]["product"])
    assert not new & set(d[d.split.isin(["train", "train_v3", "val"])]["product"])


def test_load_split_maps_labels():
    texts, y = load_split("val")
    assert len(texts) == len(y) == 45 and set(y) == {0, 1, 2}


def test_metrics_flags_critical_called_minor():
    c, ma, mi = (LABELS.index(x) for x in ["critical", "major", "minor"])
    m = metrics([c, c, ma, mi], [mi, c, ma, mi])
    assert m["critical_as_minor"] == 1
    assert m["critical_recall"] == 0.5
    assert m["accuracy"] == 0.75


def test_unseen_products_do_not_overlap_between_sets():
    base = {"garment", "electronics", "packaging", "general"}
    groups = [set(d[d.split == s]["product"]) - base for s in ["val_shift", "test_new", "holdout", "fresh", "final"]]
    assert all(groups) and sum(map(len, groups)) == len(set.union(*groups))


def test_unreadable_answer_is_always_wrong():
    assert parse_label("Severity: Major.") == LABELS.index("major")
    assert parse_label("I cannot say") == INVALID
    for true in range(3):
        assert metrics([true, 0], [INVALID, 0])["accuracy"] == 0.5


def test_demo_files_match_the_python_code():
    docs = DATA.parent.parent / "docs"
    config = json.loads((docs / "model" / "config.json").read_text(encoding="utf-8"))
    assert [config["id2label"][str(i)] for i in range(4)] == DEMO_LABELS
    assert f"const LABELS = {json.dumps(DEMO_LABELS)};" in (docs / "classifier.js").read_text(encoding="utf-8")
    settings = json.loads((docs / "settings.json").read_text())
    assert 0.4 <= settings["review_threshold"] < 1 and 0 < settings["critical_alarm"] <= 0.5
    assert settings["hazard_words"] == HAZARD_WORDS
    for name in ["tokenizer.json", "tokenizer_config.json", "onnx/model_quantized.onnx"]:
        assert (docs / "model" / name).stat().st_size > 0, name


def test_hazard_words():
    for t in ["ndl frag in seam", "Broken needles", "gnd resist 0.3", "sharply bent", "pin left in shirt"]:
        assert mentions_hazard(t), t
    for t in ["spinning fan noisy", "olive shirt", "misleading label", "loose thread", "button missing"]:
        assert not mentions_hazard(t), t


def test_perfect_predictions():
    y = np.array([0, 1, 2, 0])
    m = metrics(y, y)
    assert m["macro_f1"] == 1.0 and m["critical_recall"] == 1.0


if __name__ == "__main__":
    tests = [f for n, f in dict(globals()).items() if n.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)}/{len(tests)} tests passed")
