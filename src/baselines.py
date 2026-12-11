"""Baselines: the approaches you try BEFORE fine-tuning.

1. Prompting: give llama3.2:3b (local, via Ollama) the rubric and ask for a label.
   Zero-shot = rubric only. Few-shot = rubric + 9 labeled training examples.
2. Frozen embeddings: turn each description into MiniLM's 384 numbers (the same
   model we will fine-tune, but NOT changed), then train logistic regression on top.
   This is "transfer learning without fine-tuning": only the last layer learns.
"""
import re

import numpy as np
import ollama
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from common import BASE_MODEL, LABELS, RUBRIC, load_split

LLM = "llama3.2:3b"


def few_shot_examples(per_class: int = 3) -> str:
    texts, y = load_split("train")
    lines = []
    for c in range(3):
        for i in np.flatnonzero(y == c)[:: max(1, (y == c).sum() // per_class)][:per_class]:
            lines.append(f"Defect: {texts[i]}\nSeverity: {LABELS[c]}")
    return "\n\n".join(lines)


def prompt_classify(texts: list[str], shots: bool) -> np.ndarray:
    system = ("You classify product defects found during quality inspection as critical, "
              "major or minor, following this rubric exactly.\n\n" + RUBRIC.read_text(encoding="utf-8")
              + "\n\nAnswer with one word: critical, major or minor.")
    if shots:
        system += "\n\nExamples:\n\n" + few_shot_examples()
    preds = []
    for t in texts:
        r = ollama.chat(model=LLM, options={"temperature": 0},
                        messages=[{"role": "system", "content": system},
                                  {"role": "user", "content": f"Defect: {t}\nSeverity:"}])
        found = re.findall(r"critical|major|minor", r.message.content.lower())
        # If the model answers something else, count it as "minor" (the least safe
        # guess), so unparseable answers are punished, not hidden.
        preds.append(LABELS.index(found[0]) if found else LABELS.index("minor"))
    return np.array(preds)


def frozen_embeddings(eval_sets: dict) -> dict:
    encoder = SentenceTransformer(BASE_MODEL)
    texts, y = load_split("train")
    clf = LogisticRegression(max_iter=2000).fit(encoder.encode(texts, normalize_embeddings=True), y)
    return {name: clf.predict(encoder.encode(t, normalize_embeddings=True))
            for name, (t, _) in eval_sets.items()}
