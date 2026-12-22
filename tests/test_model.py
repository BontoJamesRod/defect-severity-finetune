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
from common import LABELS, TEST_SETS, VAL_SETS, load_split, metrics  # noqa: E402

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


def scores(split: str) -> tuple[dict, int]:
    """Metrics, and how many critical defects got another label with no human check."""
    texts, y = load_split(split)
    p = np.array([proba(t) for t in texts])
    pred, crit = p.argmax(1), LABELS.index("critical")
    flagged = (p.max(1) < settings["review_threshold"]) | (p[:, crit] >= settings["critical_alarm"])
    return metrics(y, pred), int(((y == crit) & (pred != crit) & ~flagged).sum())


if __name__ == "__main__":
    # Floors sit a little below the measured scores: they catch a broken model, not noise.
    for split in VAL_SETS + TEST_SETS:
        m, silent = scores(split)
        print(f"{split:11} macro-F1 {m['macro_f1']:.2f}, critical missed with no flag: {silent}")
        assert m["macro_f1"] >= 0.78, split
        assert silent <= 2, split
    print("model test passed")
