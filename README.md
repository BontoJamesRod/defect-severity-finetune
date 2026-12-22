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

Full report with every error listed: [`reports/results.md`](reports/results.md). Fine-tuned rows are the mean ± std over 3 seeds. The **holdout** is the fairest column: 45 examples written before the final models were trained, and never used for a decision.

| Approach | Trainable params | Macro-F1: shorthand | Macro-F1: new products | Macro-F1: holdout | Critical caught, holdout |
|---|---|---|---|---|---|
| Prompting `llama3.2:3b`, zero-shot | 0 | 0.65 | 0.69 | 0.63 | 27% |
| Prompting `llama3.2:3b`, few-shot (9 examples) | 0 | 0.78 | 0.77 | 0.71 | 33% |
| Frozen MiniLM + logistic regression | 1,155 | 0.78 | 0.79 | 0.78 | 67% |
| **Fine-tuned MiniLM (full)** | 22.7M (100%) | **0.85 ± 0.04** | **0.90 ± 0.04** | **0.91 ± 0.03** | **78% ± 6%** |
| Fine-tuned MiniLM (LoRA) | 75k (0.33%) | 0.80 ± 0.01 | 0.80 ± 0.05 | 0.82 ± 0.03 | 76% ± 3% |

- **Full fine-tuning had the best macro-F1 on every test set.** It trains on 210 examples in about a minute on a laptop CPU.
- On the holdout, the 3B LLM, over 100 times larger, missed most critical defects. Mostly it called them "major".
- **It is not safe to use alone.** On the holdout it misses about 1 in 5 critical defects, and each run called 1 to 3 of the 45 critical test defects "minor".

## The demo

`docs/` is a web page that runs the model **in the visitor's browser**. There is no server, and typed text stays on the device. It takes one defect per line, flags answers that need a human check, and exports a CSV.

On the holdout, the demo model labels 43 of 45 correctly and catches 13 of 15 critical defects. Details: [`reports/demo_model.md`](reports/demo_model.md).

- **Human check.** Answers below 79% confidence are flagged. That line was set on validation data, so that at most 5% of the unflagged answers are wrong. It doesn't catch everything: "ndl frag in shldr seam" (a needle fragment) is called minor at 81%.
- **Small without changing the answers.** Weights are stored in 8 bits (91 MB down to 25 MB) but calculated in normal precision. The common shortcut also calculates in 8 bits: it changed 4 of 90 validation labels and gave different confidence scores in Python and the browser. The current version gives the same label and flag in both on all 225 evaluation examples.

The base model is [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0). The copy in `docs/model` is modified: fine-tuned on this project's data and compressed.

## The data

435 defect descriptions, labeled by hand following a written rubric ([`data/rubric.md`](data/rubric.md)). The rubric is based on the severity rules in the QC Inspection Assistant's documents.

| Split | Size | What it is for |
|---|---|---|
| train | 210 | Garments, electronics, packaging, general goods; plain wording |
| val | 45 | Same clean style. Used for choices |
| val_shift | 45 | Shorthand and unseen products (pet, jewelry, garden, baby gear). Used for choices |
| test_notes | 45 | Known products in inspector shorthand ("brkn ndl tip in waistbnd") |
| test_new | 45 | Toys, footwear, cookware, furniture, cosmetics |
| holdout | 45 | Shorthand plus instruments, car accessories, holiday decor, bathroom items |

Each evaluation set has 15 examples per class. Tests check for duplicates, near-copies of training text and product overlap.

## What I learned

- **A validation set has to look like real input.** In version 1, validation used only clean wording. It picked LoRA (0.96 vs 0.95), which then dropped to 0.72 on shorthand. Version 2 adds `val_shift`, and validation now clearly picks full fine-tuning, which also has the best macro-F1 on every test set.
- **A good score can be a lucky test set.** Version 1 reported 93–98% of critical defects caught and none called "minor". The fresh holdout showed 78%, with some called "minor". The earlier claim was too strong.
- **Fine-tuning beats a frozen model.** The same MiniLM with frozen weights reached 0.78–0.79. Letting all its weights adapt added 0.07 to 0.13 macro-F1.
- **LoRA trains 0.33% of the weights** (75k vs 22.7M). It is meant for fine-tuning large models on small GPUs. On a model this small, full training is cheap, so LoRA's advantage doesn't show.
- **Check the model you ship, not only the one you trained.** Compression changed answers until I compared the exported model with the original.

## Limitations

- **One author wrote and labeled every example**, including the test sets. Real notes would be messier, and some labels are debatable (is peeling non-stick coating major or critical?). A second labeler is the standard check, and it's missing here.
- **Small test sets.** One example is about 2 percentage points, and one critical example is about 7.
- **It labels anything**, even text that isn't a defect.
- **The rubric is based on fictional documents.** Real use would need the client's own rules.

## Run it

Requirements: Python 3.12, and [Ollama](https://ollama.com) with `llama3.2:3b` for the prompting baselines.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
ollama pull llama3.2:3b

python tests/test_data.py      # dataset and metric checks
python src/run_all.py          # all approaches, about 8 minutes on a CPU -> reports/results.md
python src/export_model.py     # train and export the demo model -> docs/model, about 3 minutes
python -m http.server 8600 --bind 127.0.0.1 --directory docs   # open http://localhost:8600
```

| File | What it does |
|---|---|
| `data/rubric.md`, `data/defects.csv` | Labeling rules and the 435 labeled examples |
| `src/common.py` | Loading splits and metrics (macro-F1, critical recall, critical labeled minor) |
| `src/baselines.py` | Prompting (zero/few-shot) and frozen embeddings + logistic regression |
| `src/finetune.py` | Plain PyTorch training loop for full and LoRA fine-tuning, early stopping on validation |
| `src/run_all.py` | Runs everything with 3 seeds and writes the report |
| `src/export_model.py` | Trains, compresses and checks the demo model |
| `docs/` | The demo page, its model and settings |
