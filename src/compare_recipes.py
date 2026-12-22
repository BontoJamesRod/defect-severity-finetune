"""Which training recipe is best? Decided on validation data only.

    python src/compare_recipes.py      (4 recipes x 3 seeds, a few minutes)
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from common import ROOT, TEST_SETS, VAL_SETS, load_split, metrics
from finetune import predict, train

RECIPES = {
    "version 2 (210 examples)": (["train"], False),
    "+ random shorthand": (["train"], True),
    "+ more examples (366)": (["train", "train_v3"], False),
    "+ both": (["train", "train_v3"], True),
}
WORKERS = 4


def run(job):
    name, seed = job
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // (2 * WORKERS)))
    r = train("full", seed, 5e-5, *RECIPES[name])
    out = {}
    for s in VAL_SETS + TEST_SETS:
        t, y = load_split(s)
        m = metrics(y, predict(r["model"], r["tokenizer"], t))
        out[s] = [m["macro_f1"], m["critical_recall"], m["critical_as_minor"]]
    return name, seed, out


def main() -> None:
    jobs = [(n, s) for n in RECIPES for s in range(3)]
    with ProcessPoolExecutor(WORKERS) as pool:
        runs = list(pool.map(run, jobs))
    table = {n: {s: np.array([o[s] for m, _, o in runs if m == n]) for s in VAL_SETS + TEST_SETS} for n in RECIPES}
    best = max(table, key=lambda n: np.mean([table[n][s][:, 0].mean() for s in VAL_SETS]))
    lines = ["# Which training recipe?", "",
             "Full fine-tuning, 3 seeds each. The recipe is chosen on the two validation columns "
             f"only: **{best}**. The fresh columns are reported, never used to choose.", "",
             "| Recipe | Macro-F1: val | Macro-F1: val shift | Macro-F1: fresh | Critical caught: fresh | "
             "Critical called minor: fresh (per run, of 30) |", "|---|---|---|---|---|---|"]
    for n, t in table.items():
        f = t["fresh"]
        cells = [f"{t[s][:, 0].mean():.2f} ± {t[s][:, 0].std():.2f}" for s in VAL_SETS + ["fresh"]]
        lines.append(f"| {n} | " + " | ".join(cells) + f" | {f[:, 1].mean():.0%} ± {f[:, 1].std():.0%} | "
                     + " / ".join(str(int(x)) for x in f[:, 2]) + " |")
    (ROOT / "reports" / "recipes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "models" / "recipes.json").write_text(json.dumps(runs))
    print("\n".join(lines))


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    main()
