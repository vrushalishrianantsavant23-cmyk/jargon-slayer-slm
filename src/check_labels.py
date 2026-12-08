#!/usr/bin/env python3
"""Independent check of the 150 synthetic labels.

For every row: (1) schema validity, (2) every non-null value is visible in the message text,
(3) every null field is really absent from the message. Then prints 15 random rows to eyeball.
Writes results/label_check.txt so the README can link to it.
"""
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_data import COLORS, ITEMS, UNITS  # noqa: E402
from schema import validate  # noqa: E402


def has_word(variants, text):
    return any(re.search(r"(?<![a-z])" + re.escape(v) + r"(?![a-z])", text) for v in variants)


def check(row):
    msg, lab = row["message"].lower(), row["label"]
    errs = validate(lab)
    if lab["item"]:
        if not has_word(ITEMS[lab["item"]], msg):
            errs.append("item not found in message")
    elif any(has_word(v, msg) for v in ITEMS.values()):
        errs.append("item is null but message names a fabric")
    if lab["color"]:
        if not has_word(COLORS[lab["color"]], msg):
            errs.append("color not found in message")
    elif any(has_word(v, msg) for v in COLORS.values()):
        errs.append("color is null but message names a colour")
    q = lab["quantity"]
    if q is not None:
        num = re.escape(str(q))
        if not re.search(r"(?<![\d.])" + num + r"(?![\d.])", msg):
            errs.append("quantity not found in message")
        after = re.search(r"(?<![\d.])" + num + r"\s?([a-z]+)", msg)
        written = after.group(1) if after else None
        if lab["unit"]:
            if written not in UNITS[lab["unit"]]:
                errs.append(f"unit {lab['unit']} not written after the number (saw {written!r})")
        elif written in sum(UNITS.values(), []):
            errs.append("unit is null but a unit is written")
    elif re.search(r"\d", msg):
        errs.append("quantity is null but message has a number")
    return errs


def main():
    rows = [json.loads(line) for line in open("data/synthetic_train.jsonl", encoding="utf-8")]
    bad = [(r, check(r)) for r in rows]
    bad = [(r, e) for r, e in bad if e]
    lines = [f"Checked {len(rows)} synthetic rows: {len(bad)} with problems."]
    for r, e in bad:
        lines.append(f"  {r['id']} {r['message']!r} -> {e}")
    lines.append("\n15 random rows to eyeball:")
    for r in random.Random(0).sample(rows, 15):
        lines.append(f"  {r['message']!r}\n     {json.dumps(r['label'], ensure_ascii=False)}")
    text = "\n".join(lines)
    print(text)
    Path("results").mkdir(exist_ok=True)
    Path("results/label_check.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
