#!/usr/bin/env python3
"""Run the base model and the LoRA-adapted model on the 20 unseen test messages, same prompt and decoding.
Saves raw outputs to results/predictions_*.jsonl, then scores them with score.py."""
import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import GEN_KWARGS, generate, load_adapted, load_base  # noqa: E402


def run(model, tok, rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            raw = generate(model, tok, r["message"])
            f.write(json.dumps({"id": r["id"], "message": r["message"], "raw_output": raw}, ensure_ascii=False) + "\n")
            print(r["message"], "->", raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="adapter")
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _run2")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.test, encoding="utf-8")]
    Path("results").mkdir(exist_ok=True)
    print("decoding settings:", GEN_KWARGS)

    model, tok = load_base()
    run(model, tok, rows, f"results/predictions_base{a.tag}.jsonl")
    del model
    gc.collect()
    torch.cuda.empty_cache()

    model, tok = load_adapted(a.adapter)
    run(model, tok, rows, f"results/predictions_adapted{a.tag}.jsonl")

    subprocess.run([sys.executable, str(Path(__file__).parent / "score.py"),
                    f"results/predictions_base{a.tag}.jsonl", f"results/predictions_adapted{a.tag}.jsonl",
                    "--test", a.test, "--out", f"results/scores{a.tag}.json"], check=True)


if __name__ == "__main__":
    main()
