#!/usr/bin/env python3
"""Exact-match scoring.  Exact match (%) = 100 * fully correct records / number of tests.

A record is correct only if the output parses as JSON, has exactly the 5 schema keys, and every value
has the right type and value. Invalid JSON or a missing/extra key scores zero. Key order and spacing
do not matter. Numbers compare by value (500 == 500.0); a quantity given as a string "500" is wrong.

Usage:  python src/score.py results/predictions_base.jsonl results/predictions_adapted.jsonl
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import parse_json  # noqa: E402
from schema import KEYS  # noqa: E402


def field_ok(k, p, g):
    if g is None:
        return p is None
    if k == "quantity":
        return isinstance(p, (int, float)) and not isinstance(p, bool) and float(p) == float(g)
    return isinstance(p, str) and p.strip() == g


def grade(raw, gold):
    """-> (correct, reason, per-field dict)"""
    pred = parse_json(raw)
    if pred is None:
        return False, "invalid_json", {k: False for k in KEYS}
    if set(pred) != set(KEYS):
        missing = [k for k in KEYS if k not in pred]
        reason = "missing_field" if missing else "extra_field"
        return False, reason, {k: (k in pred and field_ok(k, pred[k], gold[k])) for k in KEYS}
    fields = {k: field_ok(k, pred[k], gold[k]) for k in KEYS}
    return all(fields.values()), ("ok" if all(fields.values()) else "wrong_value"), fields


def score_file(pred_path, test_path):
    gold = {}
    for line in open(test_path, encoding="utf-8"):
        r = json.loads(line)
        gold[r["id"]] = r
    preds = [json.loads(line) for line in open(pred_path, encoding="utf-8")]
    assert {p["id"] for p in preds} == set(gold), "predictions must cover exactly the test ids"
    correct, reasons, per_field, details = 0, Counter(), Counter(), []
    for p in preds:
        ok, reason, fields = grade(p["raw_output"], gold[p["id"]]["label"])
        correct += ok
        reasons[reason] += 1
        for k, v in fields.items():
            per_field[k] += v
        details.append({"id": p["id"], "message": gold[p["id"]]["message"], "gold": gold[p["id"]]["label"],
                        "raw_output": p["raw_output"], "correct": ok, "reason": reason})
    n = len(preds)
    return {"file": str(pred_path), "n": n, "correct": correct, "exact_match_pct": 100 * correct / n,
            "per_field_pct": {k: 100 * per_field[k] / n for k in KEYS},
            "outcomes": dict(reasons), "details": details}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--out", default="results/scores.json")
    a = ap.parse_args()
    results = [score_file(f, a.test) for f in a.files]
    for r in results:
        print(f"\n{r['file']}: exact match {r['exact_match_pct']:.1f}%  ({r['correct']}/{r['n']})")
        print("  outcomes:", r["outcomes"])
        print("  per-field %:", {k: round(v, 1) for k, v in r["per_field_pct"].items()})
        for d in r["details"]:
            if not d["correct"]:
                print(f"  X {d['id']} [{d['reason']}] {d['message']!r}\n      gold: {json.dumps(d['gold'], ensure_ascii=False)}\n      got:  {d['raw_output']!r}")
    Path(a.out).parent.mkdir(exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=2, ensure_ascii=False)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
