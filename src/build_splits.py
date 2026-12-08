#!/usr/bin/env python3
"""Turn your hand-labelled CSV + the checked synthetic rows into data/train.jsonl and data/test.jsonl.

Run AFTER you have filled data/handlabel_todo.csv by hand.
In the CSV write the word  null  for any field the message does not state (never leave a cell blank).
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from schema import KEYS, validate  # noqa: E402

D = Path("data")


def parse_cell(k, v):
    v = v.strip()
    if v == "":
        raise ValueError(f"blank cell in column {k} (write null if the field is missing)")
    if v.lower() == "null":
        return None
    if k == "quantity":
        x = float(v)
        return int(x) if x == int(x) else x
    return v.lower() if k != "intent" else v.lower()


def main():
    master = {}
    for line in open(D / "generator_master.jsonl", encoding="utf-8"):
        r = json.loads(line)
        master[r["id"]] = r

    hand = {}
    problems = 0
    with open(D / "handlabel_todo.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                lab = {k: parse_cell(k, row[k]) for k in KEYS}
            except ValueError as e:
                print(f"[{row['id']}] {e}")
                problems += 1
                continue
            errs = validate(lab)
            if errs:
                problems += 1
                print(f"[{row['id']}] {row['message']!r}: " + "; ".join(errs))
            hand[row["id"]] = lab
    if problems:
        sys.exit(f"\n{problems} problem(s) in your hand labels. Fix the CSV and run again.")

    want = {i for i, r in master.items() if r["hand"]}
    if set(hand) != want:
        sys.exit(f"CSV must contain exactly the 50 hand-label ids. Missing: {sorted(want - set(hand))}")

    train, test, diffs = [], [], []
    for i, r in master.items():
        if r["hand"]:
            lab = hand[i]
            if lab != r["label"]:
                diffs.append((i, r["message"], lab, r["label"]))
            row = {"id": i, "message": r["message"], "label": lab, "source": "hand"}
        else:
            row = {"id": i, "message": r["message"], "label": r["label"], "source": "synthetic"}
        (test if r["split"] == "test" else train).append((row, r["family"]))

    fam_train = {f for _, f in train}
    fam_test = {f for _, f in test}
    assert not (fam_train & fam_test), f"family leakage: {fam_train & fam_test}"
    assert len(test) == 20 and len(train) == 180, (len(train), len(test))
    assert all(r["source"] == "hand" for r, _ in test)

    for name, data in (("train", train), ("test", test)):
        with open(D / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row, _ in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "train": len(train), "test": len(test),
        "train_hand": sum(r["source"] == "hand" for r, _ in train),
        "train_synthetic": sum(r["source"] == "synthetic" for r, _ in train),
        "train_families": sorted(fam_train), "test_families": sorted(fam_test),
        "test_ids": [r["id"] for r, _ in test],
    }
    json.dump(manifest, open(D / "splits_manifest.json", "w"), indent=2)
    print(json.dumps(manifest, indent=2))

    print(f"\nYour hand labels differ from the generator's label on {len(diffs)} of 50 messages.")
    for i, msg, mine, gen in diffs:
        print(f"\n{i}: {msg!r}\n  yours:     {mine}\n  generator: {gen}")
    if diffs:
        print("\nDecide each one. Your hand label is used. Write what you found in the README log.")


if __name__ == "__main__":
    main()
