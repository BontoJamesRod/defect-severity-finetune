# Defect Severity: Fine-tuning vs Prompting

An inspector writes "staple inside infant sleeve". Is that a **critical**, **major** or **minor** defect? The answer decides whether a whole shipment fails.

This project compares five ways to classify defect descriptions by severity, on a laptop CPU with no cloud and no API key:
- prompting a local LLM, with and without examples
- a frozen small model with a classifier on top
- a fully fine-tuned small model
- a LoRA fine-tuned small model

It grew out of the [QC Inspection Assistant](https://github.com/BontoJamesRod/qc-inspection-assistant), where the 3B LLM sometimes called a major defect "critical".

**[Try the live demo](https://bontojamesrod.github.io/defect-severity-finetune/)** (about 25 MB to download, then it runs in your browser)

## Results

Full report with the fine-tuned models' errors listed: [`reports/results.md`](reports/results.md). Fine-tuned rows are the mean ± std over 3 seeds. **Fresh** is the fair test: 90 examples committed to git before any version 3 training. The older test sets were already inspected in earlier versions, so they only show that nothing broke.

| Approach | Trainable params | Macro-F1: fresh | Critical caught: fresh |
|---|---|---|---|
| Prompting `llama3.2:3b`, zero-shot | 0 | 0.66 | 33% |
| Prompting `llama3.2:3b`, few-shot (9 examples) | 0 | 0.78 | 57% |
| Frozen MiniLM + logistic regression | 1,155 | 0.79 | 70% |
| **Fine-tuned MiniLM (full)** | 22.7M (100%) | **0.84 ± 0.03** | 81% ± 2% |
| Fine-tuned MiniLM (LoRA) | 75k (0.33%) | 0.79 ± 0.04 | **84% ± 3%** |

- **Full fine-tuning has the best macro-F1**, and validation picked it. LoRA caught slightly more critical defects, by about one example in 30.
- **Few-shot prompting is closer than I expected** on the overall score, but it misses almost half of the critical defects.
- **No model here is safe to use alone.** Even the best ones miss about 1 in 5 or 6 critical defects. That is why the demo has alarms and asks for human checks.

## The demo

`docs/` is a web page that runs the model **in the visitor's browser**. There is no server, and typed text stays on the device.

- **From notes to a shipment result.** Type or open a list of defects (`.txt` or `.csv`), with counts like "loose thread x3". The page labels each one and gives PASS or FAIL from a sampling table (General Inspection Level II). The model only reads the text. Plain code does the counting and the table lookup.
- **A fourth answer: "not a defect".** Inspection notes also say what is fine. Version 3 called "no broken needle found" critical at 95%. The demo model now has its own answer for this, and a person confirms it.
- **Three alarms ask for a human check:** the model is under 90% sure; it gives critical a chance of 5% or more; or it didn't answer critical but the text names a hazard from the rubric, such as a needle or a live wire. The last one is a plain word list, so it works even when the model is confidently wrong.
- **People can correct it.** Changing a label updates the result. The CSV export keeps both labels, and the report can be printed or saved as a PDF.
- **"Which words mattered?"** removes each word in turn and shows how far the score drops.

Measured on `final`: 80 examples committed before any training on non-defects ([`reports/demo_model.md`](reports/demo_model.md)).

| | Version 3 | Version 4 (live) |
|---|---|---|
| Defects labeled correctly | 54 of 60 | 54 of 60 |
| Critical defects caught by the model | 16 of 20 | **19 of 20** |
| Critical defects missed with no warning | 3 | **0** |
| Non-defects recognized | 0 of 20 | **14 of 20** |
| Defects sent to a person | 11 of 60 | 12 of 60 |

Not everything improved: on the older `fresh` set, version 4 labels 73 of 90 correctly, against 79 for version 3, though it catches more critical defects (26 against 24 of 30). The hazard list was added after I had read the `final` results once, so its flag counts may be slightly generous.

**They were.** I then wrote two more test sets, 177 examples the live model had never seen. It labels 138 correctly, catches 51 of 59 critical defects and **misses 4 with no warning**. The zero in the table above was partly luck.

**Version 5 was trained and not published.** It gets more labels right (151 of those 177), but it failed a rule I had committed before training: on the `safety` set it had to catch at least as many critical defects as the live model, and it caught 34 against 36 of 39. The full comparison is in [`reports/version5.md`](reports/version5.md).

**Small without changing the answers.** Weights are stored in 8 bits (91 MB down to 25 MB) but calculated in normal precision. The common shortcut also calculates in 8 bits, and in version 2 it changed 4 of 90 validation labels.

The base model is [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0). The copy in `docs/model` is modified: fine-tuned on this project's data and compressed.

## The data

1,467 made-up defect descriptions, written and labeled with an AI assistant (Claude) following a written rubric ([`data/rubric.md`](data/rubric.md)). The rubric is based on the severity rules in the QC Inspection Assistant's documents.

| Split | Size | What it is for |
|---|---|---|
| train | 210 | Garments, electronics, packaging, general goods; plain wording |
| train_v3 | 156 | Broader hazards and real shorthand, added in version 3 |
| train_v4 | 154 | Demo only: 93 non-defects and 61 short or negated defects |
| val_none | 30 | Demo only: non-defects. Used for choices |
| val | 45 | Same clean style. Used for choices |
| val_shift | 45 | Shorthand and unseen products (pet, jewelry, garden, baby gear). Used for choices |
| test_notes | 45 | Known products in inspector shorthand ("brkn ndl tip in waistbnd") |
| test_new | 45 | Toys, footwear, cookware, furniture, cosmetics |
| holdout | 45 | Shorthand plus instruments, car accessories, holiday decor, bathroom items |
| **fresh** | 90 | Shorthand plus power tools, eyewear, mobility aids, drinkware, aquariums. Committed before any version 3 training |
| **final** | 80 | 60 defects (watches, cameras, bicycles, mattresses, shorthand) and 20 non-defects. Committed before any version 4 training |
| train_v5, val_v5 | 345 | Training and validation for version 5, which was not published |
| **test_v5** | 100 | 60 defects and 40 non-defects. Committed before any version 5 training |
| **safety** | 77 | 39 critical, 18 major, 20 non-defects. Committed before the second round of version 5 |

Every evaluation set has the same number of examples per class. Tests check for duplicates, near-copies of training text and product overlap.

## What I learned

- **A good score can be a lucky test set. It happened to me twice.** Version 1 reported 93–98% of critical defects caught; a fresh holdout said 78%. Version 2 reported 0.91 macro-F1 on that 45-example holdout; 90 new examples said 0.77. Each time I looked at a test set's mistakes, it stopped being a fair test.
- **More varied examples helped more than a clever trick.** I compared four recipes ([`reports/recipes.md`](reports/recipes.md)). 156 more examples raised fresh macro-F1 from 0.77 to 0.84. Randomly shortening words helped the small dataset (0.82) but added nothing on top of the new examples.
- **A model that knows when to ask is safer than a slightly better model.** Across all seven test sets, the demo model alone misses 16 of 154 critical defects. With the alarms, 4 go unnoticed.
- **Write the publish rule before training.** Version 5 had a better average score, and it was tempting to publish it. The rule, written first, said no.
- **Test with input that shouldn't be there.** Every test set held only defects, so for three versions no score showed that the model called good news critical.
- **A validation set has to look like real input.** In version 1, validation used only clean wording and picked the wrong model. Adding `val_shift` fixed that.
- **Fine-tuning beats a frozen model, but not by much.** On `fresh`, the same MiniLM with frozen weights reached 0.79, against 0.84 when all its weights could adapt.
- **LoRA trains 0.33% of the weights** (75k vs 22.7M). It is meant for fine-tuning large models on small GPUs. On a model this small, full training is cheap, so LoRA's advantage doesn't show.
- **Check the model you ship, not only the one you trained.** Compression changed answers until I compared the exported model with the original.

## Limitations

- **The same AI assistant wrote and labeled every example**, including the test sets. The version 3 training examples were also written after seeing the old model's mistakes on `fresh`. They were checked for near-copies, but the score may still be a little generous. Real notes would be messier, and some labels are debatable (is peeling non-stick coating major or critical?). A second labeler is the standard check, and it's missing here.
- **Small test sets.** On `fresh`, one critical example is about 3 percentage points. The next new test set may well give a lower score again.
- **Non-defects are recognized 70% of the time**, not always. The rest get a severity they shouldn't have.
- **The sampling table covers 281 to 35,000 units.** Other sizes are refused, not guessed.
- **The rubric is based on fictional documents.** Real use would need the client's own rules.

## Run it

Requirements: Python 3.12, and [Ollama](https://ollama.com) with `llama3.2:3b` for the prompting baselines.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
ollama pull llama3.2:3b

python tests/test_data.py      # dataset and metric checks
python tests/test_model.py     # the shipped model file still scores as expected
node --test tests/inspection.test.mjs   # sampling rules, file reading, CSV export
python src/compare_recipes.py  # which training recipe? about 10 minutes -> reports/recipes.md
python src/run_all.py          # all approaches, about 8 minutes on a CPU -> reports/results.md
python src/export_model.py     # train and export the demo model -> docs/model, about 3 minutes
python -m http.server 8600 --bind 127.0.0.1 --directory docs   # open http://localhost:8600
```

| File | What it does |
|---|---|
| `data/rubric.md`, `data/defects.csv` | Labeling rules and the 1,467 labeled examples |
| `src/common.py` | Loading splits and metrics (macro-F1, critical recall, critical labeled minor) |
| `src/baselines.py` | Prompting (zero/few-shot) and frozen embeddings + logistic regression |
| `src/finetune.py` | Plain PyTorch training loop for full and LoRA fine-tuning, early stopping on validation |
| `src/run_all.py` | Runs everything with 3 seeds and writes the report |
| `src/shorthand.py`, `src/compare_recipes.py` | The random-shorthand trick, and the recipe comparison |
| `src/export_model.py` | Trains, compresses and checks the demo model |
| `docs/` | The demo page (`app.js`), the model code (`classifier.js`), the rules (`inspection.js`), the model and its settings |
| `.github/workflows/tests.yml` | Runs all three test files on every push |
