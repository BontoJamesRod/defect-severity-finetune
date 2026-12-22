"""Run every approach on the same data and write reports/results.md.

    python src/run_all.py      (about 15 minutes on a laptop CPU + Ollama)

Fine-tuned models run with 3 seeds (different random starts and batch order):
with a few hundred training examples one lucky run can mislead, so we report mean ± std.
"""
import time
from datetime import date

import numpy as np

from baselines import LLM, frozen_embeddings, prompt_classify
from common import INVALID, LABELS, ROOT, TEST_SETS, VAL_SETS, load_split, metrics
from finetune import EPOCHS, predict, train

SEEDS = [0, 1, 2]
LR = {"full": 5e-5, "lora": 5e-4}
EVAL_SETS = VAL_SETS + TEST_SETS


def main() -> None:
    sets = {name: load_split(name) for name in EVAL_SETS}
    results = {}      # approach -> set -> list of metric dicts (one per seed)
    preds_seed0 = {}  # approach -> set -> predictions, for error analysis
    info = {}
    start = time.time()

    for shots, name in [(False, f"Prompting {LLM}, zero-shot"), (True, f"Prompting {LLM}, few-shot (9 examples)")]:
        print(name, flush=True)
        p = {s: prompt_classify(t, shots) for s, (t, _) in sets.items()}
        results[name] = {s: [metrics(sets[s][1], p[s])] for s in sets}
        preds_seed0[name] = p

    name = "Frozen MiniLM + logistic regression"
    print(name, flush=True)
    p = frozen_embeddings(sets)
    results[name] = {s: [metrics(sets[s][1], p[s])] for s in sets}
    preds_seed0[name] = p

    for method, name in [("full", "Fine-tuned MiniLM (full)"), ("lora", "Fine-tuned MiniLM (LoRA)")]:
        results[name] = {s: [] for s in sets}
        epochs = []
        for seed in SEEDS:
            print(f"{name}, seed {seed}", flush=True)
            r = train(method, seed, LR[method])
            epochs.append(r["best_epoch"])
            for s, (t, y) in sets.items():
                p = predict(r["model"], r["tokenizer"], t)
                results[name][s].append(metrics(y, p))
                if seed == SEEDS[0]:
                    preds_seed0.setdefault(name, {})[s] = p
        info[name] = {"trainable": r["trainable"], "total": r["total"], "epochs": epochs}

    write_report(results, preds_seed0, info, sets, time.time() - start)


def fmt(runs: list[dict], key: str, pct: bool = True) -> str:
    vals = [r[key] for r in runs]
    m = np.mean(vals)
    if len(vals) == 1:
        return f"{m:.0%}" if pct else f"{m:.2f}"
    return f"{m:.0%} ± {np.std(vals):.0%}" if pct else f"{m:.2f} ± {np.std(vals):.2f}"


def write_report(results, preds, info, sets, seconds) -> None:
    best = max(results, key=lambda n: np.mean([r["macro_f1"] for s in VAL_SETS for r in results[n][s]]))
    lines = ["# Results", "",
             f"Run on {date.today()} on a laptop CPU, {seconds / 60:.0f} minutes. Labels follow "
             "`data/rubric.md`. Fine-tuned rows: mean ± std over 3 seeds. Prompting runs at "
             "temperature 0, so it is run once.", "",
             "Test sets: **notes** = known product types written as inspector shorthand; "
             "**new** = product types not in training (toys, footwear, cookware, furniture, "
             "cosmetics); **holdout** = both kinds of shift. These three (45 examples each) were "
             "inspected in earlier versions, so they only show regressions. **Fresh** (90 "
             "examples, both kinds of shift, other products) was committed before any version 3 "
             "training: it is the fair number.", ""]
    for key, title in [("macro_f1", "Macro-F1 (all three classes equally)"),
                       ("critical_recall", "Critical recall (share of critical defects caught)")]:
        lines += [f"## {title}", "", "| Approach | Val clean | Val shift | Test: notes | Test: new | Holdout | Fresh |",
                  "|---|---|---|---|---|---|---|"]
        for name, by_set in results.items():
            b = "**" if name == best else ""
            lines.append(f"| {b}{name}{b} | " + " | ".join(
                fmt(by_set[s], key, pct=key != "macro_f1") for s in EVAL_SETS) + " |")
        lines.append("")

    lines += ["## Critical defects labeled minor (the dangerous mistake), total over all test sets", "",
              "| Approach | Count (per run) |", "|---|---|"]
    for name, by_set in results.items():
        per_run = [sum(by_set[s][i]["critical_as_minor"] for s in TEST_SETS)
                   for i in range(len(by_set["val"]))]
        lines.append(f"| {name} | {' / '.join(map(str, per_run))} |")

    bad = {n: sum(int((p == INVALID).sum()) for p in preds[n].values()) for n in results}
    lines += ["", f"Unreadable LLM answers (scored as wrong): "
              + ", ".join(f"{n}: {c}" for n, c in bad.items() if n.startswith("Prompting")) + "."]
    lines += ["", "## Trainable parameters", "", "| Approach | Trainable | Total | Best epoch per seed |",
              "|---|---|---|---|"]
    for name, i in info.items():
        lines.append(f"| {name} | {i['trainable']:,} ({i['trainable'] / i['total']:.2%}) | "
                     f"{i['total']:,} | {', '.join(map(str, i['epochs']))} |")

    lines += ["", f"Chosen on validation (highest macro-F1 averaged over both validation sets): **{best}**. "
              "The test columns are reported, never used to choose."]
    for name in info:   # both fine-tuned models, seed 0
        tag = " (chosen on validation)" if name == best else ""
        lines += ["", f"## Errors: {name}{tag}, seed 0", ""]
        for s in TEST_SETS:
            texts, y = sets[s]
            conf = results[name][s][0]["confusion"]
            lines += [f"**{s}**: confusion matrix (rows = true, columns = predicted, order "
                      f"{', '.join(LABELS)}): " + "; ".join(" ".join(map(str, r)) for r in conf), ""]
            for t, true, pred in zip(texts, y, preds[name][s]):
                if true != pred:
                    lines.append(f"- {t} → predicted **{LABELS[pred]}**, label {LABELS[true]}")
            lines.append("")

    path = ROOT / "reports" / "results.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")   # Windows consoles default to cp1252
    main()
