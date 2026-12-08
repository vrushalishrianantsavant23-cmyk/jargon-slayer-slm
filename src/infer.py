#!/usr/bin/env python3
"""Turn a new WhatsApp message into JSON.

  python src/infer.py "bhai 500m poly cotton blue chahiye kal tak, rate kya hai?"             # adapted model
  python src/infer.py "bhai 500m poly cotton blue chahiye kal tak, rate kya hai?" --compare   # base vs adapted
  python src/infer.py "..." --base-only
"""
import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import generate, load_adapted, load_base, parse_json  # noqa: E402


def show(title, raw):
    print(f"\n=== {title} ===\nraw output : {raw}")
    obj = parse_json(raw)
    print("parsed JSON:", json.dumps(obj, ensure_ascii=False, indent=2) if obj is not None else "INVALID JSON")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("message")
    ap.add_argument("--adapter", default="adapter")
    ap.add_argument("--base-only", action="store_true")
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    print("message:", a.message)
    if a.base_only or a.compare:
        model, tok = load_base()
        show("BASE Qwen2.5-1.5B-Instruct", generate(model, tok, a.message))
        if a.compare:
            del model
            gc.collect()
            import torch
            torch.cuda.empty_cache()
    if not a.base_only:
        model, tok = load_adapted(a.adapter)
        show("ADAPTED (LoRA)", generate(model, tok, a.message))


if __name__ == "__main__":
    main()
