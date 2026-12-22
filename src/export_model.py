"""Train the demo model and export it for the browser (docs/).

    python src/export_model.py            train 3 seeds in parallel, then export
    python src/export_model.py --reuse    export again from models/ (no training)

1. Train the chosen method (full fine-tuning) with 3 seeds; keep the best on validation.
2. Convert it to ONNX, a format browsers can run, and shrink the weights to 8 bits.
3. Set two alarms on validation. The page asks for a human check when the model is
   unsure of its answer, or when it answers major/minor but critical is still possible.
4. Report how the EXPORTED model does on the test sets -> reports/demo_model.md
"""
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import LABELS, ROOT, TEST_SETS, VAL_SETS, load_split, metrics
from finetune import MAX_LEN, train

SEEDS = [0, 1, 2]
MODELS = ROOT / "models"
SITE_MODEL = ROOT / "docs" / "model"
MAX_ACCEPTED_ERROR = 0.05   # of the answers shown as confident, at most 5% wrong on validation
MIN_CRITICAL_ALARM = 0.05   # never flag a chance of critical below this: too many false alarms


def train_seed(seed: int) -> tuple[int, float]:
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // (2 * len(SEEDS))))
    r = train("full", seed, 5e-5)
    r["model"].save_pretrained(MODELS / f"seed{seed}")
    r["tokenizer"].save_pretrained(MODELS / f"seed{seed}")
    return seed, r["val_f1"]


class Exported:
    """The ONNX model, run the way the browser runs it."""

    def __init__(self, folder=SITE_MODEL):
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.session = ort.InferenceSession(str(folder / "onnx" / "model_quantized.onnx"))
        self.inputs = [i.name for i in self.session.get_inputs()]

    def proba(self, texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:   # one at a time, like the browser
            enc = self.tokenizer(t, truncation=True, max_length=MAX_LEN, return_tensors="np")
            logits = self.session.run(None, {n: enc[n].astype(np.int64) for n in self.inputs})[0][0]
            e = np.exp(logits - logits.max())
            rows.append(e / e.sum())
        return np.array(rows)


def export(folder) -> None:
    (SITE_MODEL / "onnx").mkdir(parents=True, exist_ok=True)
    model = AutoModelForSequenceClassification.from_pretrained(folder, attn_implementation="eager").eval()
    tokenizer = AutoTokenizer.from_pretrained(folder)
    enc = tokenizer(["loose thread at hem", "broken needle found in the sleeve"],
                    padding=True, return_tensors="pt")

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.model(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids).logits

    names = ["input_ids", "attention_mask", "token_type_ids"]
    full = MODELS / "model.onnx"
    axes = {n: {0: "batch", 1: "tokens"} for n in names}
    torch.onnx.export(Wrapper(), tuple(enc[n] for n in names), str(full), input_names=names,
                      output_names=["logits"], dynamic_axes={**axes, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    shrink(full, SITE_MODEL / "onnx" / "model_quantized.onnx")
    tokenizer.save_pretrained(SITE_MODEL)
    shutil.copy(folder / "config.json", SITE_MODEL / "config.json")


def shrink(full, target) -> None:
    """Store weights in 8 bits but calculate in normal precision.

    The common shortcut (quantize_dynamic on everything) also CALCULATES in 8 bits.
    That changed 4 of 90 validation labels and can overflow on some CPUs, so the
    same text could get a different answer on a different computer.
    """
    step = MODELS / "embeddings8.onnx"
    quantize_dynamic(str(full), str(step), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["Gather"])          # the word table
    q = MatMulNBitsQuantizer(onnx.load(str(step)), bits=8, block_size=32, is_symmetric=False)
    q.process()                                                # everything else
    onnx.save(q.model.model, str(target))


def review_threshold(proba: np.ndarray, y: np.ndarray) -> float:
    """Lowest confidence at which the accepted answers are at most 5% wrong."""
    conf, wrong = proba.max(axis=1), proba.argmax(axis=1) != y
    for t in np.arange(0.40, 1.0, 0.01):
        kept = conf >= t
        if kept.any() and wrong[kept].mean() <= MAX_ACCEPTED_ERROR:
            return round(float(t), 2)
    return 0.99


def critical_alarm(proba: np.ndarray, y: np.ndarray, threshold: float) -> float:
    """Highest chance of "critical" that still catches every validation critical defect.

    Caught = labeled critical, or sent to a human by either alarm."""
    crit = LABELS.index("critical")
    for a in np.arange(0.50, MIN_CRITICAL_ALARM, -0.01):
        missed = (y == crit) & (proba.argmax(axis=1) != crit) & ~needs_review(proba, threshold, a)
        if not missed.any():
            return round(float(a), 2)
    return MIN_CRITICAL_ALARM


def needs_review(proba: np.ndarray, threshold: float, alarm: float) -> np.ndarray:
    crit = LABELS.index("critical")
    return (proba.max(axis=1) < threshold) | ((proba.argmax(axis=1) != crit) & (proba[:, crit] >= alarm))


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    if "--reuse" not in sys.argv:
        with ProcessPoolExecutor(len(SEEDS)) as pool:
            scores = dict(pool.map(train_seed, SEEDS))
        (MODELS / "val_scores.json").write_text(json.dumps(scores))
    scores = {int(k): v for k, v in json.loads((MODELS / "val_scores.json").read_text()).items()}
    seed = max(scores, key=scores.get)
    export(MODELS / f"seed{seed}")

    exported = Exported()
    vt, vy = load_split(*VAL_SETS)
    vp = exported.proba(vt)
    threshold = review_threshold(vp, vy)
    alarm = critical_alarm(vp, vy, threshold)
    (ROOT / "docs" / "settings.json").write_text(json.dumps({"review_threshold": threshold, "critical_alarm": alarm}) + "\n")

    torch_model = AutoModelForSequenceClassification.from_pretrained(MODELS / f"seed{seed}").eval()
    size = (SITE_MODEL / "onnx" / "model_quantized.onnx").stat().st_size / 1e6
    crit = LABELS.index("critical")
    lines = ["# Demo model", "",
             f"Full fine-tuning, seed {seed} (best validation macro-F1: {scores[seed]:.2f}). "
             f"ONNX with 8-bit weights, {size:.0f} MB. Answers below {threshold:.0%} confidence ask for a human "
             f"check, and so do major or minor answers where the chance of critical is {alarm:.0%} or more. "
             "Both limits were set on validation data only.", "",
             "| Set | Macro-F1 | Critical caught | Sent to review | Wrong among confident answers | "
             "Critical missed with no flag | Same label as before export |",
             "|---|---|---|---|---|---|---|"]
    for s in VAL_SETS + TEST_SETS:
        texts, y = load_split(s)
        p = exported.proba(texts)
        pred, sure = p.argmax(1), ~needs_review(p, threshold, alarm)
        with torch.no_grad():
            enc = exported.tokenizer(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            before = torch_model(**enc).logits.argmax(-1).numpy()
        m = metrics(y, pred)
        lines.append(f"| {s} | {m['macro_f1']:.2f} | {((pred == crit) & (y == crit)).sum()}/{(y == crit).sum()} | "
                     f"{(~sure).sum()}/{len(y)} | {((pred != y) & sure).sum()}/{sure.sum()} | "
                     f"{((y == crit) & (pred != crit) & sure).sum()} | {(pred == before).sum()}/{len(y)} |")
    lines += ["", "Confident but wrong on the test sets:", ""]
    for s in TEST_SETS:
        texts, y = load_split(s)
        p = exported.proba(texts)
        for t, true, row in zip(texts, y, p):
            if row.argmax() != true and not needs_review(row[None], threshold, alarm)[0]:
                lines.append(f"- ({s}) {t} → **{LABELS[row.argmax()]}** at {row.max():.0%}, label {LABELS[true]}")
    (ROOT / "reports" / "demo_model.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
