# Defect Severity: Fine-tuning vs Prompting

An inspector writes "staple inside infant sleeve". Is that a **critical**, **major** or **minor** defect? The answer decides whether a whole shipment fails.

This project compares five ways to classify defect descriptions by severity, on a laptop CPU with no cloud and no API key:
- prompting a local LLM, with and without examples
- a frozen small model with a classifier on top
- a fully fine-tuned small model
- a LoRA fine-tuned small model

It grew out of the [QC Inspection Assistant](https://github.com/BontoJamesRod/qc-inspection-assistant), where the 3B LLM sometimes called a major defect "critical".

## Results

Full report with every error listed: [`reports/results.md`](reports/results.md). Fine-tuned rows are the mean ± std over 3 seeds.

| Approach | Trainable params | Macro-F1: shorthand notes | Macro-F1: new product types | Critical caught (notes / new) |
|---|---|---|---|---|
| Prompting `llama3.2:3b`, zero-shot | 0 | 0.65 | 0.69 | 40% / 33% |
| Prompting `llama3.2:3b`, few-shot (9 examples) | 0 | 0.78 | 0.77 | 60% / 60% |
| Frozen MiniLM + logistic regression | 1,155 | 0.78 | 0.79 | 80% / 60% |
| **Fine-tuned MiniLM (full)** | 22.7M (100%) | **0.87 ± 0.02** | **0.91 ± 0.03** | **93% / 98%** |
| Fine-tuned MiniLM (LoRA) | 75k (0.33%) | 0.72 ± 0.14 | 0.80 ± 0.04 | 76% / 80% |

- **Full fine-tuning was best on both test sets**, and never labeled a critical defect "minor" in any run.
- It fine-tunes a 22.7M-parameter model on 210 examples in **under a minute on a laptop CPU**.
- The 3B LLM, which is over 100 times larger, caught only 33–60% of critical defects. Mostly it called them "major".

## The data

345 defect descriptions, labeled by hand following a written rubric ([`data/rubric.md`](data/rubric.md)). The rubric is based on the severity rules in the QC Inspection Assistant's documents.

| Split | Size | What it tests |
|---|---|---|
| train | 210 | Garments, electronics, packaging, general goods; plain wording |
| val | 45 | Same style. Used to pick the training epoch and the model |
| test_notes | 45 | Same product types, written like real inspector shorthand ("brkn ndl tip in waistbnd") |
| test_new | 45 | Product types never seen in training: toys, footwear, cookware, furniture, cosmetics |

Each evaluation set has 15 examples per class. Tests check that the splits have no duplicates, no near-copies of training text, and no overlap between new and training product types.

## What I learned

- **My validation set didn't predict the test results.** LoRA had the best validation score (0.96 vs 0.95, a difference within noise), so it was the model chosen. On shorthand notes it dropped to 0.72 ± 0.14; in one seed it pushed 9 of 15 critical defects down to "major". Full fine-tuning held up much better. The cause: the validation set uses the same clean wording as training, so it couldn't measure robustness to messy input. **A validation set has to look like the data the model will really see.** I report the choice as made rather than switching after seeing the test results, since switching would turn the test set into a second validation set.
- **Prompting has a low ceiling at 3B.** Adding 9 examples to the prompt raised macro-F1 from 0.65 to 0.78, but the model still under-called critical defects. A small fine-tuned model beat it on every column.
- **Fine-tuning beats a frozen model.** The same MiniLM with frozen weights and only a classifier on top reached 0.78–0.79. Letting all its weights adapt added about 0.10 macro-F1, and critical recall rose from 60–80% to 93–98%.
- **LoRA trains 0.33% of the weights** (75k vs 22.7M). It's the method used for fine-tuning large models on small GPUs. Here it was less stable: the spread across seeds was large, and it needed about 3 times more epochs. On a model this small, full fine-tuning is cheap, so LoRA's advantage doesn't show.
- **Choose a metric for the costly mistake.** Macro-F1 treats all classes equally, but calling a critical defect "minor" is the error that can hurt someone. So the report also counts critical recall and "critical labeled minor".
- **The errors lean in the safe direction.** On new product types, the full model sometimes calls a major defect critical (a leaking kettle, a missing heel cap). On shorthand, it sometimes under-calls a major defect ("hole ~3mm" as minor), which is the case to fix next.

## Limitations

- **One person wrote and labeled every example**, including the test sets. Real inspection notes would be messier, and some labels are debatable (is peeling non-stick coating major or critical?). Agreement between two labelers is the standard check, and it's missing here.
- **Small test sets.** 45 examples per set means one example is about 2 percentage points.
- **The rubric is based on fictional documents.** A real deployment would use the client's own severity rules.

## Run it

Requirements: Python 3.12, and [Ollama](https://ollama.com) with `llama3.2:3b` for the prompting baselines.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
ollama pull llama3.2:3b

python tests/test_data.py      # dataset and metric checks
python src/run_all.py          # all approaches, about 5 minutes on a CPU -> reports/results.md
```

| File | What it does |
|---|---|
| `data/rubric.md`, `data/defects.csv` | Labeling rules and the 345 labeled examples |
| `src/common.py` | Loading splits and metrics (macro-F1, critical recall, critical labeled minor) |
| `src/baselines.py` | Prompting (zero/few-shot) and frozen embeddings + logistic regression |
| `src/finetune.py` | Plain PyTorch training loop for full and LoRA fine-tuning, early stopping on validation |
| `src/run_all.py` | Runs everything with 3 seeds and writes the report |
