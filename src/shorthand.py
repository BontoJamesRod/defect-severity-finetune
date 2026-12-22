"""Turn clean wording into the kind of shorthand inspectors type.

    "Broken needle found in the sleeve"  ->  "brkn needle found in slv"

Used only during training: each time the model sees an example, there is a 50%
chance it sees a randomly shortened copy. The label stays the same, so the model
learns that spelling doesn't change severity. Numbers and negations ("no", "not",
"without") are never touched: dropping those WOULD change the severity.
"""
import re

import numpy as np

ABBREVIATIONS = {
    "about": ["abt"], "above": [">"], "at": ["@"], "back": ["bk"], "barcode": ["bar code", "bc"],
    "battery": ["batt"], "between": ["btw"], "bottom": ["btm", "bott"], "broken": ["brkn", "brk"],
    "button": ["btn"], "carton": ["ctn"], "center": ["ctr"], "children's": ["kids", "childs"],
    "color": ["clr", "colour"], "damaged": ["dmgd"], "degrees": ["deg"], "detaches": ["comes off"],
    "electric": ["elec"], "front": ["frt"], "garment": ["gmt"], "handle": ["hdl"], "inside": ["ins"],
    "inspection": ["insp"], "insulation": ["insul"], "jacket": ["jkt"], "label": ["lbl"], "large": ["lg"],
    "light": ["lt"], "loose": ["lse"], "mark": ["mk"], "measured": ["meas"], "metal": ["mtl"],
    "missing": ["msng"], "needle": ["ndl"], "package": ["pkg"], "packaging": ["pkg"],
    "pocket": ["pkt"], "position": ["pos"], "power": ["pwr"], "product": ["prod"], "quantity": ["qty"],
    "scratch": ["scr"], "shipping": ["ship"], "shoulder": ["shldr"],
    "size": ["sz"], "skipped": ["skip"], "sleeve": ["slv"], "slight": ["slt"], "slightly": ["slt"],
    "small": ["sml"], "stitch": ["st"], "stitches": ["sts"], "stitching": ["stitch"],
    "temperature": ["temp"], "thread": ["thrd"], "threads": ["thrds"], "trousers": ["pants"],
    "very": ["v"], "visible": ["vis"], "warning": ["warn", "wrng"], "waistband": ["wb"], "with": ["w/"],
}
DROP = {"a", "an", "the", "is", "are", "was", "of", "and", "that", "it"}


def shorten(text: str, rng: np.random.Generator) -> str:
    words = []
    for word in text.split():
        core = word.strip(".,()").lower()
        if core in DROP:
            continue
        if core in ABBREVIATIONS and rng.random() < 0.6:
            word = re.sub(re.escape(core), lambda _: str(rng.choice(ABBREVIATIONS[core])), word, flags=re.I)
        words.append(word)
    out = " ".join(words)
    return out.lower() if rng.random() < 0.8 else out
