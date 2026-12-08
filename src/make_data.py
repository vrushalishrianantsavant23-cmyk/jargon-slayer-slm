#!/usr/bin/env python3
"""Generate 200 synthetic Hinglish textile messages from 14 template families.

Split design (matches the brief):
  * 4 families (F7, F11, F12, F13) are held out for TEST -> 20 messages, all hand-labelled by YOU.
  * 10 families are TRAIN -> 180 messages. 30 of them are hand-labelled by YOU,
    the other 150 keep the generator's label (checked later by check_labels.py).
  * A template family never appears in two splits.

Outputs (in data/):
  generator_master.jsonl   all 200 rows with family, split and the generator's label (used for audit)
  handlabel_todo.csv       the 50 messages YOU must label by hand (labels left blank)
  synthetic_train.jsonl    the 150 synthetic training rows with generator labels

Usage:  python src/make_data.py --seed 42
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

# canonical label first, then spelling variants / Hinglish words / typos
ITEMS = {
    "poly cotton": ["poly cotton", "polycotton", "poly cotten", "poli cotton"],
    "cotton": ["cotton", "cotten", "coton", "cottan"],
    "rayon": ["rayon", "rayan", "raion"],
    "georgette": ["georgette", "georgete", "jorjet", "georget"],
    "polyester": ["polyester", "poliester", "polyster", "poly ester"],
    "denim": ["denim", "denam", "denimm"],
    "linen": ["linen", "linan", "leenen"],
    "silk": ["silk", "sillk", "silkk"],
    "viscose": ["viscose", "viscos", "vicose", "biscose"],
    "satin": ["satin", "sateen", "satn"],
    "crepe": ["crepe", "crape", "creap"],
    "chiffon": ["chiffon", "shifon", "chifon"],
    "velvet": ["velvet", "valvet", "velwet"],
    "corduroy": ["corduroy", "courdroy", "cordroy"],
    "nylon": ["nylon", "nylan", "nylone"],
}
COLORS = {
    "blue": ["blue", "neela", "nila", "bluee"],
    "red": ["red", "laal", "lal", "redd"],
    "black": ["black", "kala", "blck", "kaala"],
    "white": ["white", "safed", "safaid", "whte"],
    "green": ["green", "hara", "grean"],
    "yellow": ["yellow", "peela", "pila", "yelow"],
    "maroon": ["maroon", "marun", "maroonn"],
    "navy blue": ["navy blue", "navy", "navi blue"],
    "grey": ["grey", "gray", "greay"],
    "pink": ["pink", "gulabi", "pinkk"],
    "orange": ["orange", "narangi", "orenge"],
}
UNITS = {
    "m": ["m", "mtr", "meter", "metre", "meters", "mtrs"],
    "kg": ["kg", "kgs", "kilo", "kilos"],
    "pcs": ["pcs", "pc", "piece", "pieces", "nag"],
    "rolls": ["roll", "rolls", "than", "thaan"],
}
QTY = {
    "m": [50, 100, 150, 200, 250, 300, 500, 600, 1000, 1200, 2000],
    "kg": [5, 10, 20, 25, 50, 100, 2.5],
    "pcs": [10, 12, 20, 24, 50, 100],
    "rolls": [1, 2, 3, 5, 10],
}
PREFIXES = ["", "", "", "bhai ", "bhaiya ", "sir ", "boss ", "hello bhai ", "ji "]
SUFFIXES = ["", "", "", " 🙏", " plz", " pls", " ??"]
TAILS = ["", "kal tak", "urgent", "jaldi", "aaj hi"]

# family -> (intent, template, split).  [ ... ] groups vanish if a slot inside them is empty.
FAMILIES = {
    "F1":  ("order",        "[{qu} ]{it}[ {c}] chahiye[ {tail}]", "train"),
    "F2":  ("price_check",  "{it}[ {c}] ka rate kya hai[ {qu} ke liye]", "train"),
    "F3":  ("availability", "{it}[ {c}] stock mein hai kya[ {qu} chahiye]", "train"),
    "F4":  ("order",        "[{qu} ]{it}[ {c}] bhej do[ {tail}]", "train"),
    "F5":  ("price_check",  "{it}[ {c}] ka bhav batao[ {qu}]", "train"),
    "F6":  ("availability", "[{c} ]{it} available hai?[ {qu} chahiye]", "train"),
    "F8":  ("price_check",  "rate? [{qu} ]{it}[ {c}]", "train"),
    "F9":  ("other",        "{other}", "train"),
    "F10": ("order",        "{it}[ {c}][ {qu}] dispatch kar dena please", "train"),
    "F14": ("price_check",  "[{qu} ]{it}[ {c}] chahiye[ {tail}], rate kya hai?", "train"),
    "F7":  ("order",        "order karna hai - {it}[, {c}][, {qu}]", "test"),
    "F11": ("availability", "kya {it} ready hai[ {c} mein][ {qu}]", "test"),
    "F12": ("price_check",  "[{qu} ]{it}[ {c}] kitne ka padega", "test"),
    "F13": ("other",        "{other}", "test"),
}
COUNTS = {"train": 18, "F7": 6, "F11": 5, "F12": 5, "F13": 4}  # train = per family

OTHER_TRAIN = ["payment kab tak karna hai", "delivery kitne din mein hogi", "thank you",
               "GST bill bhej do", "kal shop khuli hai kya", "address bhejo", "maal mil gaya ok",
               "kya aaj holiday hai"]
OTHER_TEST = ["godown kitne baje tak khula hai", "bill ka photo bhej dena",
              "transport ka number do", "ok shukriya"]

P_QTY = {"order": 0.92, "price_check": 0.6, "availability": 0.4}


def pick(rng, variants):
    return variants[0] if rng.random() < 0.55 else rng.choice(variants[1:])


def typo(rng, text):
    """Light typo noise on the fixed (non-slot) words of a template."""
    def fix(m):
        w = m.group(0)
        if rng.random() > 0.2:
            return w
        i = rng.randrange(1, len(w) - 2)
        return w[:i] + w[i + 1] + w[i] + w[i + 2:] if rng.random() < 0.5 else w[:i] + w[i + 1:]
    parts = re.split(r"(\{[a-z]+\})", text)
    return "".join(p if p.startswith("{") else re.sub(r"[a-z]{5,}", fix, p) for p in parts)


def render(rng, template, slots):
    def group(m):
        inner = m.group(1)
        return inner if all(slots.get(n) for n in re.findall(r"\{([a-z]+)\}", inner)) else ""
    t = re.sub(r"\[(.*?)\]", group, template)
    t = typo(rng, t)
    for k, v in slots.items():
        t = t.replace("{" + k + "}", v)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+,", ",", t)
    return t


def make_row(rng, family):
    intent, template, split = FAMILIES[family]
    if intent == "other":
        pool = OTHER_TRAIN if split == "train" else OTHER_TEST
        label = {"item": None, "quantity": None, "unit": None, "color": None, "intent": "other"}
        slots = {"other": rng.choice(pool)}
    else:
        item = rng.choice(list(ITEMS))
        color = rng.choice(list(COLORS)) if rng.random() < 0.75 else None
        qty = unit = None
        qu = ""
        if rng.random() < P_QTY[intent]:
            unit_true = rng.choice(list(UNITS))
            qty = rng.choice(QTY[unit_true])
            unit = None if rng.random() < 0.12 else unit_true  # sometimes the unit is not written
            qu = str(qty) + (rng.choice(["", " "]) + pick(rng, UNITS[unit]) if unit else "")
        label = {"item": item, "quantity": qty, "unit": unit, "color": color, "intent": intent}
        slots = {"it": pick(rng, ITEMS[item]), "c": pick(rng, COLORS[color]) if color else "",
                 "qu": qu, "tail": rng.choice(TAILS)}
    msg = render(rng, template, slots)
    msg = rng.choice(PREFIXES) + msg + rng.choice(SUFFIXES)
    r = rng.random()
    msg = msg.upper() if r < 0.08 else (msg.capitalize() if r < 0.13 else msg)
    return msg.strip(), label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    rows, seen = [], set()
    for fam, (_, _, split) in FAMILIES.items():
        n = COUNTS["train"] if split == "train" else COUNTS[fam]
        got, tries = 0, 0
        while got < n:
            tries += 1
            assert tries < 5000, f"could not make {n} unique messages for {fam}"
            msg, label = make_row(rng, fam)
            if msg.lower() in seen:
                continue
            seen.add(msg.lower())
            rows.append({"family": fam, "split": split, "message": msg, "label": label})
            got += 1

    # hand-label set: ALL test rows + 3 random train rows per train family = 20 + 30 = 50
    hand = set()
    for i, r in enumerate(rows):
        if r["split"] == "test":
            hand.add(i)
    for fam, (_, _, split) in FAMILIES.items():
        if split == "train":
            idx = [i for i, r in enumerate(rows) if r["family"] == fam]
            hand.update(rng.sample(idx, 3))

    order = list(range(len(rows)))
    rng.shuffle(order)  # ids reveal nothing about family/split
    master = []
    for n, i in enumerate(order, 1):
        r = dict(rows[i], id=f"msg_{n:03d}", hand=(i in hand))
        master.append(r)

    with open(out / "generator_master.jsonl", "w", encoding="utf-8") as f:
        for r in master:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "synthetic_train.jsonl", "w", encoding="utf-8") as f:
        for r in master:
            if not r["hand"]:
                f.write(json.dumps({"id": r["id"], "message": r["message"], "label": r["label"],
                                    "source": "synthetic"}, ensure_ascii=False) + "\n")
    with open(out / "handlabel_todo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "message", "item", "quantity", "unit", "color", "intent"])
        for r in master:
            if r["hand"]:
                w.writerow([r["id"], r["message"], "", "", "", "", ""])

    n_test = sum(r["split"] == "test" for r in master)
    n_hand_train = sum(r["hand"] and r["split"] == "train" for r in master)
    n_syn = sum(not r["hand"] for r in master)
    print(f"total={len(master)} test={n_test} hand_train={n_hand_train} synthetic_train={n_syn}")


if __name__ == "__main__":
    main()
