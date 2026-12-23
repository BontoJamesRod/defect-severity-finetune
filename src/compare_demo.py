"""Compare two exported demo models on the same sets, with each one's own review limits.

    python src/compare_demo.py models/live_v4 models/round2
"""
import json
import sys
from pathlib import Path

from common import DEMO_LABELS, DEMO_TEST_SETS, TEST_SETS, load_split
from export_model import Exported, hazards, needs_review

NONE = DEMO_LABELS.index("none")


def counts(model: Exported, limits: dict, split: str) -> list[str]:
    texts, y = load_split(split)
    p = model.proba(texts)
    pred, crit, none = p.argmax(1), y == 0, y == NONE
    flagged = needs_review(p, hazards(texts), limits["review_threshold"], limits["critical_alarm"])
    return [f"{(pred == y).sum()}/{len(y)}", f"{(pred[crit] == 0).sum()}/{crit.sum()}",
            str((crit & (pred != 0) & ~flagged).sum()), f"{(pred[none] == NONE).sum()}/{none.sum()}",
            f"{(flagged & ~none).sum()}/{(~none).sum()}"]


if __name__ == "__main__":
    folders = [Path(a) for a in sys.argv[1:]]
    models = [(f.name, Exported(f / "model"), json.loads((f / "settings.json").read_text())) for f in folders]
    print("| Set | Model | Labels correct | Critical caught | Critical missed with no flag | "
          "Non-defects recognized | Defects sent to review |\n|---|---|---|---|---|---|---|")
    for split in TEST_SETS + DEMO_TEST_SETS:
        for name, model, limits in models:
            print(f"| {split} | {name} | " + " | ".join(counts(model, limits, split)) + " |")
