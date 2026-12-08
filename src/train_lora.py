#!/usr/bin/env python3
"""LoRA fine-tune Qwen2.5-1.5B-Instruct on data/train.jsonl (T4-friendly: fp16, no QLoRA needed).

Only the LoRA matrices (q,k,v,o,gate,up,down projections) are trained; the 1.5B base weights are frozen.
Loss is computed only on the JSON answer tokens (the prompt is masked with -100).

Example:  python src/train_lora.py --run-name main --lr 2e-4 --epochs 3
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).parent))
from common import MODEL_ID, build_messages  # noqa: E402
from schema import KEYS  # noqa: E402


def encode(tok, row, max_len):
    prompt = tok.apply_chat_template(build_messages(row["message"]), tokenize=False, add_generation_prompt=True)
    answer = json.dumps({k: row["label"][k] for k in KEYS}, ensure_ascii=False) + tok.eos_token
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(answer, add_special_tokens=False)["input_ids"]
    ids = (p + a)[:max_len]
    labels = ([-100] * len(p) + a)[:max_len]
    return {"input_ids": ids, "labels": labels}


class DS(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collator(pad_id):
    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            lab[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--out", default=None, help="adapter dir (default: adapter/ for 'main', else adapter_<run-name>/)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = a.out or ("adapter" if a.run_name == "main" else f"adapter_{a.run_name}")

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    rows = [json.loads(line) for line in open(a.train, encoding="utf-8")]
    data = [encode(tok, r, a.max_len) for r in rows]
    print(f"{len(data)} training rows, longest = {max(len(d['input_ids']) for d in data)} tokens")

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="cuda")
    cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    for p in model.parameters():  # fp16 AMP needs trainable weights in fp32
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=f"runs/{a.run_name}", per_device_train_batch_size=a.batch, num_train_epochs=a.epochs,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.1, fp16=True, logging_steps=5,
        save_strategy="no", report_to="none", remove_unused_columns=False, seed=a.seed,
    )
    trainer = Trainer(model=model, args=args, train_dataset=DS(data), data_collator=make_collator(tok.pad_token_id))
    trainer.train()

    for p in model.parameters():  # store the adapter in fp16 (~37 MB, fits on GitHub)
        if p.requires_grad:
            p.data = p.data.half()
    model.save_pretrained(out)
    Path("results").mkdir(exist_ok=True)
    log = {"run_name": a.run_name, "config": vars(a), "adapter_dir": out,
           "n_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
           "log_history": trainer.state.log_history}
    json.dump(log, open(f"results/train_log_{a.run_name}.json", "w"), indent=2)
    print(f"saved adapter to {out}/ and results/train_log_{a.run_name}.json")


if __name__ == "__main__":
    main()
