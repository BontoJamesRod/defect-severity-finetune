"""Runs the model file that the demo ships, so a bad export can't go live unnoticed.

    python tests/test_model.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import (DEMO_LABELS, DEMO_TEST_SETS, DEMO_VAL_SETS, LABELS, TEST_SETS, load_split,  # noqa: E402
                    mentions_hazard, metrics)  # noqa: E402

DOCS = ROOT / "docs"
settings = json.loads((DOCS / "settings.json").read_text())
tokenizer = Tokenizer.from_file(str(DOCS / "model" / "tokenizer.json"))
tokenizer.no_padding()
tokenizer.enable_truncation(64)
session = ort.InferenceSession(str(DOCS / "model" / "onnx" / "model_quantized.onnx"))


def proba(text: str) -> np.ndarray:
    e = tokenizer.encode(text)
    feed = {"input_ids": e.ids, "attention_mask": e.attention_mask, "token_type_ids": e.type_ids}
    logits = session.run(None, {k: np.array([v], dtype=np.int64) for k, v in feed.items()})[0][0]
    p = np.exp(logits - logits.max())
    return p / p.sum()


def flagged(text: str, p: np.ndarray) -> bool:
    """The same rules as classify() in docs/classifier.js."""
    label = DEMO_LABELS[p.argmax()]
    maybe_critical = label != "critical" and (mentions_hazard(text) or p[0] >= settings["critical_alarm"])
    return label == "none" or maybe_critical or p.max() < settings["review_threshold"]


if __name__ == "__main__":
    # Floors sit a little below the measured scores: they catch a broken model, not noise.
    for split in DEMO_VAL_SETS + TEST_SETS + DEMO_TEST_SETS:
        texts, y = load_split(split)
        probs = [proba(t) for t in texts]
        pred = np.array([p.argmax() for p in probs])
        d = y < len(LABELS)
        silent = [t for t, p, true in zip(texts, probs, y) if true == 0 and p.argmax() != 0 and not flagged(t, p)]
        if d.any():
            f1 = metrics(y[d], pred[d])["macro_f1"]
            print(f"{split:11} macro-F1 {f1:.2f}, critical missed with no flag: {len(silent)}")
            if split != "safety":        # it has no minor defects, so macro-F1 means little there
                assert f1 >= 0.76, split
            assert len(silent) <= (3 if split == "test_v5" else 1), (split, silent)
        if (~d).any():
            found = (pred[~d] == DEMO_LABELS.index("none")).mean()
            print(f"{split:11} non-defects recognized {found:.0%}")
            assert found >= 0.6, split
    print("model test passed")
