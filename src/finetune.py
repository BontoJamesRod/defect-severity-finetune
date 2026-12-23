"""Fine-tune MiniLM (22.7M parameters) to classify defect severity.

Two ways:
    full   every weight in the model is updated
    LoRA   the original weights are FROZEN; small "adapter" matrices are added to
           the attention layers and only they (plus the new classifier head) learn.
           Far fewer trainable parameters, so it needs less memory and the result
           is a small file you can swap in and out.

A plain PyTorch training loop, so every step is visible:
    for each epoch: for each batch: forward -> loss -> backward -> optimizer step
The epoch count is chosen on both validation sets (early stopping); the test sets
are never looked at during training.
"""
import copy

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import BASE_MODEL, LABELS, TRAIN_SETS, VAL_SETS, load_split, metrics
from shorthand import shorten

MAX_LEN = 64          # longest description is far below this
BATCH = 16
EPOCHS = {"full": 20, "lora": 30}  # LoRA learns slower (few parameters)
SHORTHAND = False     # random shorthand didn't help on validation, see reports/recipes.md
PATIENCE = 5          # stop after 5 epochs without a better validation score


def build(method: str, seed: int, labels=LABELS):
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(labels), id2label=dict(enumerate(labels)),
        label2id={l: i for i, l in enumerate(labels)})
    if method == "lora":
        config = LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16,
                            lora_dropout=0.1, target_modules=["query", "value"])
        model = get_peft_model(model, config)   # also keeps the classifier head trainable
    return model


def count_trainable(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in model.parameters())


@torch.no_grad()
def predict(model, tokenizer, texts: list[str]) -> np.ndarray:
    model.eval()
    batch = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    return model(**batch).logits.argmax(dim=-1).numpy()


def train(method: str, seed: int, lr: float, splits=TRAIN_SETS, shorthand: bool = SHORTHAND,
          val_splits=VAL_SETS, labels=LABELS, critical_weight: float = 1.0) -> dict:
    """critical_weight > 1 makes a mistake on a critical defect cost more, and then critical
    recall counts for half of the score that picks the epoch."""
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = build(method, seed, labels)
    texts, y = load_split(*splits)
    val_texts, val_y = load_split(*val_splits)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=lr, weight_decay=0.01)
    weight = torch.ones(len(labels))
    weight[LABELS.index("critical")] = critical_weight
    rng = np.random.default_rng(seed)
    best = {"f1": -1.0}
    history = []
    for epoch in range(1, EPOCHS[method] + 1):
        model.train()
        order = rng.permutation(len(texts))
        total_loss = 0.0
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH]
            seen = [shorten(texts[i], rng) if shorthand and rng.random() < 0.5 else texts[i] for i in idx]
            batch = tokenizer(seen, padding=True, truncation=True,
                              max_length=MAX_LEN, return_tensors="pt")
            loss = torch.nn.functional.cross_entropy(model(**batch).logits, torch.tensor(y[idx]), weight=weight)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item() * len(idx)
        m = metrics(val_y, predict(model, tokenizer, val_texts), len(labels))
        val_f1 = m["macro_f1"] if critical_weight == 1 else (m["macro_f1"] + m["critical_recall"]) / 2
        history.append((epoch, total_loss / len(texts), val_f1))
        if val_f1 > best["f1"]:
            best = {"f1": val_f1, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        elif epoch - best["epoch"] >= PATIENCE:
            break
    model.load_state_dict(best["state"])
    trainable, total = count_trainable(model)
    return {"model": model, "tokenizer": tokenizer, "best_epoch": best["epoch"],
            "val_f1": best["f1"], "history": history, "trainable": trainable, "total": total}
